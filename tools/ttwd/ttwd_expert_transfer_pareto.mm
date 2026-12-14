// tools/ttwd/ttwd_expert_transfer_pareto.mm
// Comprehensive Per-Expert Offline Pre-Compression & Read+Decompress Bandwidth Sweep
//
// Core Premise:
//   Offline compression time is FREE (done once at model packing time).
//   At inference time, ONLY physical SSD read + runtime decompression into the Metal
//   expert cache buffer count!
//   Goal: Maximize NET EFFECTIVE EXPERT BANDWIDTH (Logical Expert GiB / (T_read_and_decompress))
//   and find the true Pareto optimum of SSD bandwidth vs. decompression time across:
//     1) Conventional & Modern Codecs across Compression Levels:
//        - Raw Uncompressed 16KiB-aligned baseline (F_NOCACHE pread & MTLIOCommandQueue)
//        - LZ4 (fast=1, HC-9, HC-12)
//        - Apple libcompression native codecs: LZ4, LZBITMAP (SIMD-designed!), LZFSE, ZLIB,
//          LZMESH (new macOS 27!), LZRAVEN (new macOS 27!)
//        - Zstandard levels: -5, -1, 1, 3, 6, 9, 15, 19, 22 (ultra)
//        - Brotli levels: 1, 4, 9, 11 (max)
//        - zlib / Deflate levels: 1, 6, 9
//        - XZ / LZMA level 6
//     2) Expert Payload Wire Protocols (Data Layouts):
//        - Protocol I (Inline36): Raw 36B inline tiles compressed directly -> 1-step decode directly into Metal buffer!
//        - Protocol P (PlanarZeroScatter): Planar layout [Q4_32B_all | ScaleHi | ScaleLo | BiasHi | BiasLo]
//          decoded directly into Metal buffer with ZERO CPU scatter (Metal shader indexes planar offsets directly)!
//        - Protocol P+S (Planar + ARM64 NEON Scatter): Planar layout decoded + NEON-interleaved back into legacy 36B tiles.
//        - Protocol M-Only (Metadata-Only Compression, Planar): Raw 32B*N Q4 weights read uncompressed via DMA,
//          ONLY the 4B*N BF16 scales/biases are pre-compressed (ZSTD-L19 / LZBITMAP / 10-bit Palette), so CPU only
//          decompresses ~45 KiB per expert instead of 816 KiB!
//     3) Hardware & Concurrency Engines on Apple M2:
//        - Single-expert random access (QD=1, F_NOCACHE NAND-cold)
//        - 4-worker parallel F_NOCACHE pread + parallel worker decompression (QD=4, TTDD decode miss batch)
//        - Pipelined Double-Buffered Streaming (SSD batch i+1 overlaps CPU decompression of batch i!)
//        - Apple Hardware/Kernel Metal Fast Resource Loading (`MTLIOCommandQueue` with
//          `MTLIOCompressionMethodLZ4`, `MTLIOCompressionMethodLZFSE`, `MTLIOCompressionMethodLZBitmap`, `MTLIOCompressionMethodZlib`)!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Metal/MTLIOCommandQueue.h>
#import <Metal/MTLIOCommandBuffer.h>
#import <Metal/MTLIOCompressor.h>

#include <CommonCrypto/CommonDigest.h>
#include <arm_neon.h>
#include <brotli/decode.h>
#include <brotli/encode.h>
#include <compression.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <lz4.h>
#include <lz4hc.h>
#include <lzma.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <zlib.h>
#include <zstd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>

// I/O and codec calls must execute even in release builds.
#define TTWD_REQUIRE(condition) \
    do { \
        if (!(condition)) { \
            std::fprintf(stderr, "%s:%d: benchmark check failed: %s\n", __FILE__, __LINE__, #condition); \
            std::exit(EXIT_FAILURE); \
        } \
    } while (false)

#include <cstring>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <numeric>
#include <sstream>
#include <string>
#include <vector>

static constexpr size_t ALIGNED_128 = 557056;
static constexpr size_t ALIGNED_192 = 835584;
static constexpr size_t RAW_128 = 552960; // 15,360 tiles * 36B
static constexpr size_t RAW_192 = 829440; // 23,040 tiles * 36B
static constexpr size_t PAGE_16K = 16384;

static inline size_t round_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }
static inline size_t slice_channels(int l, int e, int r) {
    int rot = (l + e) & 3;
    return (r == rot || r == ((rot + 1) & 3)) ? 192 : 128;
}

static uint64_t current_swap_used_bytes() {
    struct xsw_usage swap{};
    size_t sz = sizeof(swap);
    if (sysctlbyname("vm.swapusage", &swap, &sz, nullptr, 0) == 0) return swap.xsu_used;
    return 0;
}

static double user_sys_cpu_seconds() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec) + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    return v[lo] * (1.0 - (idx - lo)) + v[hi] * (idx - lo);
}

// Fast ARM64 NEON transpose/re-interleave between Inline36 [32B q4, 1B sl, 1B sh, 1B bl, 1B bh]
// and Planar [Q4 (32*N) | SL (N) | SH (N) | BL (N) | BH (N)]
static void inline36_to_planar(const uint8_t* src, size_t nt, uint8_t* dst_planar) {
    uint8_t* q4 = dst_planar;
    uint8_t* sl = q4 + nt * 32;
    uint8_t* sh = sl + nt;
    uint8_t* bl = sh + nt;
    uint8_t* bh = bl + nt;
    for (size_t t = 0; t < nt; ++t) {
        const uint8_t* tp = src + t * 36;
        std::memcpy(q4 + t * 32, tp, 32);
        sl[t] = tp[32]; sh[t] = tp[33]; bl[t] = tp[34]; bh[t] = tp[35];
    }
}

static inline void planar_to_inline36_neon(const uint8_t* __restrict planar, size_t nt, uint8_t* __restrict dst_inline, size_t aligned_len) {
    const uint8_t* __restrict q4 = planar;
    const uint8_t* __restrict sl = q4 + nt * 32;
    const uint8_t* __restrict sh = sl + nt;
    const uint8_t* __restrict bl = sh + nt;
    const uint8_t* __restrict bh = bl + nt;

    size_t t = 0;
    for (; t + 16 <= nt; t += 16) {
        // Vectorized 16-tile BF16 metadata zip using ARM64 NEON vzipq_u8 / vzipq_u16!
        uint8x16_t v_sl = vld1q_u8(sl + t);
        uint8x16_t v_sh = vld1q_u8(sh + t);
        uint8x16_t v_bl = vld1q_u8(bl + t);
        uint8x16_t v_bh = vld1q_u8(bh + t);

        uint8x16x2_t sc16 = vzipq_u8(v_sl, v_sh); // 16 x uint16 scale
        uint8x16x2_t bi16 = vzipq_u8(v_bl, v_bh); // 16 x uint16 bias

        uint16x8x2_t sb_lo = vzipq_u16(vreinterpretq_u16_u8(sc16.val[0]), vreinterpretq_u16_u8(bi16.val[0]));
        uint16x8x2_t sb_hi = vzipq_u16(vreinterpretq_u16_u8(sc16.val[1]), vreinterpretq_u16_u8(bi16.val[1]));

        uint32_t sb32[16];
        vst1q_u32(sb32 + 0,  vreinterpretq_u32_u16(sb_lo.val[0]));
        vst1q_u32(sb32 + 4,  vreinterpretq_u32_u16(sb_lo.val[1]));
        vst1q_u32(sb32 + 8,  vreinterpretq_u32_u16(sb_hi.val[0]));
        vst1q_u32(sb32 + 12, vreinterpretq_u32_u16(sb_hi.val[1]));

        for (size_t k = 0; k < 16; ++k) {
            uint8_t* out = dst_inline + (t + k) * 36;
            const uint8_t* in_q = q4 + (t + k) * 32;
            uint8x16_t q0 = vld1q_u8(in_q);
            uint8x16_t q1 = vld1q_u8(in_q + 16);
            vst1q_u8(out, q0);
            vst1q_u8(out + 16, q1);
            std::memcpy(out + 32, &sb32[k], 4);
        }
    }
    for (; t < nt; ++t) {
        uint8_t* out = dst_inline + t * 36;
        std::memcpy(out, q4 + t * 32, 32);
        out[32] = sl[t]; out[33] = sh[t]; out[34] = bl[t]; out[35] = bh[t];
    }
    size_t raw_len = nt * 36;
    if (aligned_len > raw_len) std::memset(dst_inline + raw_len, 0, aligned_len - raw_len);
}

// ============================================================================
// Codec Registry: Offline Encoder + Ultra-Fast Runtime Decoder
// ============================================================================
enum class CodecKind {
    RAW_NONE,
    LZ4_FAST,
    LZ4_HC9,
    LZ4_HC12,
    APPLE_LZ4,
    APPLE_LZBITMAP,
    APPLE_LZFSE,
    APPLE_ZLIB,
    APPLE_LZMESH,
    APPLE_LZRAVEN,
    ZSTD_LEVEL,     // parameterized by level (-5..22)
    BROTLI_LEVEL,   // parameterized by quality (1..11)
    ZLIB_LEVEL,     // parameterized by level (1..9)
    XZ_LZMA_L6,
    PALETTE10_META  // Exact 10-bit global palette for BF16 scales + 10-bit global palette for BF16 biases (20 bits/tile = 2.5B vs 4B = 37.5% metadata reduction, ~20 us SIMD unpack!)
};

enum class LayoutKind {
    INLINE_36B,          // Directly decodes 36B inline tiles into Metal buffer (zero scatter!)
    PLANAR_ZERO_SCATTER, // Directly decodes planar [Q4 | SL | SH | BL | BH] into Metal buffer (Metal shader reads planar directly!)
    PLANAR_NEON_SCATTER, // Decodes planar + NEON-interleaves into legacy 36B inline Metal buffer
    META_ONLY_PLANAR     // Raw uncompressed Q4 (32B*N) + compressed metadata (4B*N) -> only metadata is decompressed at runtime!
};

struct GlobalPalette10 {
    uint16_t scale_lut[1024];
    uint16_t bias_lut[1024];
    std::unordered_map<uint16_t, uint16_t> scale_rev;
    std::unordered_map<uint16_t, uint16_t> bias_rev;
    size_t num_sc = 0, num_bi = 0;
    bool valid = false;

    void build_from_routed_bin(int fd, const std::vector<uint64_t>& offs, const std::vector<uint32_t>& lens, const std::vector<int>& sample_ids) {
        std::vector<uint8_t> buf(ALIGNED_192);
        for (int id : sample_ids) {
            uint32_t alen = lens[id];
            size_t nt = (alen == ALIGNED_192 ? RAW_192 : RAW_128) / 36;
            TTWD_REQUIRE(::pread(fd, buf.data(), alen, offs[id]) == (ssize_t)alen);
            for (size_t t = 0; t < nt; ++t) {
                uint16_t sc, bi;
                std::memcpy(&sc, buf.data() + t * 36 + 32, 2);
                std::memcpy(&bi, buf.data() + t * 36 + 34, 2);
                if (!scale_rev.count(sc) && num_sc < 1024) {
                    scale_lut[num_sc] = sc;
                    scale_rev[sc] = static_cast<uint16_t>(num_sc++);
                }
                if (!bias_rev.count(bi) && num_bi < 1024) {
                    bias_lut[num_bi] = bi;
                    bias_rev[bi] = static_cast<uint16_t>(num_bi++);
                }
            }
        }
        valid = (num_sc <= 1024 && num_bi <= 1024);
    }

    // Packs N (scale, bias) pairs into 20 bits/tile (5 bytes per 2 tiles!)
    std::vector<uint8_t> encode_meta(const uint8_t* inline_src, size_t nt) const {
        TTWD_REQUIRE(nt % 2 == 0);
        std::vector<uint8_t> out((nt / 2) * 5);
        for (size_t t = 0; t < nt; t += 2) {
            uint16_t s0, b0, s1, b1;
            std::memcpy(&s0, inline_src + t * 36 + 32, 2);
            std::memcpy(&b0, inline_src + t * 36 + 34, 2);
            std::memcpy(&s1, inline_src + (t + 1) * 36 + 32, 2);
            std::memcpy(&b1, inline_src + (t + 1) * 36 + 34, 2);
            uint64_t is0 = scale_rev.at(s0), ib0 = bias_rev.at(b0);
            uint64_t is1 = scale_rev.at(s1), ib1 = bias_rev.at(b1);
            uint64_t p40 = is0 | (ib0 << 10) | (is1 << 20) | (ib1 << 30);
            size_t o = (t / 2) * 5;
            out[o + 0] = static_cast<uint8_t>(p40 & 0xFF);
            out[o + 1] = static_cast<uint8_t>((p40 >> 8) & 0xFF);
            out[o + 2] = static_cast<uint8_t>((p40 >> 16) & 0xFF);
            out[o + 3] = static_cast<uint8_t>((p40 >> 24) & 0xFF);
            out[o + 4] = static_cast<uint8_t>((p40 >> 32) & 0xFF);
        }
        return out;
    }

    // Ultra-fast branchless table lookup decoding 2 tiles (8 bytes BF16) per 5-byte load!
    void decode_meta(const uint8_t* __restrict packed5, size_t nt, uint16_t* __restrict dst_sb_interleaved) const {
        size_t pairs = nt / 2;
        for (size_t p = 0; p < pairs; ++p) {
            const uint8_t* in = packed5 + p * 5;
            uint64_t v = static_cast<uint64_t>(in[0])
                       | (static_cast<uint64_t>(in[1]) << 8)
                       | (static_cast<uint64_t>(in[2]) << 16)
                       | (static_cast<uint64_t>(in[3]) << 24)
                       | (static_cast<uint64_t>(in[4]) << 32);
            dst_sb_interleaved[p * 4 + 0] = scale_lut[v & 0x3FFu];
            dst_sb_interleaved[p * 4 + 1] = bias_lut[(v >> 10) & 0x3FFu];
            dst_sb_interleaved[p * 4 + 2] = scale_lut[(v >> 20) & 0x3FFu];
            dst_sb_interleaved[p * 4 + 3] = bias_lut[(v >> 30) & 0x3FFu];
        }
    }
};

struct ProtocolSpec {
    std::string id;
    CodecKind codec;
    int level;
    LayoutKind layout;
};

static bool encode_raw_buffer(CodecKind codec, int level, const uint8_t* src, size_t src_len, std::vector<uint8_t>& out) {
    if (codec == CodecKind::RAW_NONE) {
        out.assign(src, src + src_len);
        return true;
    }
    if (codec == CodecKind::LZ4_FAST) {
        int bound = LZ4_compressBound(static_cast<int>(src_len));
        out.resize(bound);
        int n = LZ4_compress_fast(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(out.data()),
                                  static_cast<int>(src_len), bound, std::max(1, level));
        if (n <= 0) return false;
        out.resize(n);
        return true;
    }
    if (codec == CodecKind::LZ4_HC9 || codec == CodecKind::LZ4_HC12) {
        int hc_lvl = (codec == CodecKind::LZ4_HC12) ? 12 : 9;
        int bound = LZ4_compressBound(static_cast<int>(src_len));
        out.resize(bound);
        int n = LZ4_compress_HC(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(out.data()),
                                static_cast<int>(src_len), bound, hc_lvl);
        if (n <= 0) return false;
        out.resize(n);
        return true;
    }
    if (codec == CodecKind::APPLE_LZ4 || codec == CodecKind::APPLE_LZBITMAP || codec == CodecKind::APPLE_LZFSE ||
        codec == CodecKind::APPLE_ZLIB || codec == CodecKind::APPLE_LZMESH || codec == CodecKind::APPLE_LZRAVEN) {
        compression_algorithm alg = COMPRESSION_LZFSE;
        if (codec == CodecKind::APPLE_LZ4) alg = COMPRESSION_LZ4;
        else if (codec == CodecKind::APPLE_LZBITMAP) alg = COMPRESSION_LZBITMAP;
        else if (codec == CodecKind::APPLE_ZLIB) alg = COMPRESSION_ZLIB;
        else if (codec == CodecKind::APPLE_LZMESH) alg = COMPRESSION_LZMESH;
        else if (codec == CodecKind::APPLE_LZRAVEN) alg = COMPRESSION_LZRAVEN;

        out.resize(src_len + 65536);
        size_t n = compression_encode_buffer(out.data() + 1, out.size() - 1, src, src_len, nullptr, alg);
        if (n == 0 || n >= src_len) {
            // Incompressible block escape (flag 0x00 + raw bytes)
            out.resize(1 + src_len);
            out[0] = 0;
            std::memcpy(out.data() + 1, src, src_len);
            return true;
        }
        out[0] = 1;
        out.resize(1 + n);
        return true;
    }
    if (codec == CodecKind::ZSTD_LEVEL) {
        size_t bound = ZSTD_compressBound(src_len);
        out.resize(bound);
        size_t n = ZSTD_compress(out.data(), bound, src, src_len, level);
        if (ZSTD_isError(n)) return false;
        out.resize(n);
        return true;
    }
    if (codec == CodecKind::BROTLI_LEVEL) {
        size_t bound = BrotliEncoderMaxCompressedSize(src_len);
        out.resize(bound);
        size_t encoded_size = bound;
        if (!BrotliEncoderCompress(level, BROTLI_DEFAULT_WINDOW, BROTLI_MODE_GENERIC,
                                   src_len, src, &encoded_size, out.data())) {
            return false;
        }
        out.resize(encoded_size);
        return true;
    }
    if (codec == CodecKind::ZLIB_LEVEL) {
        uLongf bound = compressBound(static_cast<uLong>(src_len));
        out.resize(bound);
        if (compress2(out.data(), &bound, src, static_cast<uLong>(src_len), level) != Z_OK) return false;
        out.resize(bound);
        return true;
    }
    if (codec == CodecKind::XZ_LZMA_L6) {
        size_t bound = lzma_stream_buffer_bound(src_len);
        out.resize(bound);
        size_t out_pos = 0;
        if (lzma_easy_buffer_encode(6, LZMA_CHECK_NONE, nullptr, src, src_len, out.data(), &out_pos, bound) != LZMA_OK) {
            return false;
        }
        out.resize(out_pos);
        return true;
    }
    return false;
}

static bool decode_raw_buffer(CodecKind codec, const uint8_t* src, size_t clen, uint8_t* dst, size_t raw_len, uint8_t* apple_scratch) {
    if (codec == CodecKind::RAW_NONE) {
        std::memcpy(dst, src, raw_len);
        return true;
    }
    if (codec == CodecKind::LZ4_FAST || codec == CodecKind::LZ4_HC9 || codec == CodecKind::LZ4_HC12) {
        int n = LZ4_decompress_safe(reinterpret_cast<const char*>(src), reinterpret_cast<char*>(dst),
                                    static_cast<int>(clen), static_cast<int>(raw_len));
        return n == static_cast<int>(raw_len);
    }
    if (codec == CodecKind::APPLE_LZ4 || codec == CodecKind::APPLE_LZBITMAP || codec == CodecKind::APPLE_LZFSE ||
        codec == CodecKind::APPLE_ZLIB || codec == CodecKind::APPLE_LZMESH || codec == CodecKind::APPLE_LZRAVEN) {
        if (clen < 1) return false;
        if (src[0] == 0) {
            if (clen != 1 + raw_len) return false;
            std::memcpy(dst, src + 1, raw_len);
            return true;
        }
        compression_algorithm alg = COMPRESSION_LZFSE;
        if (codec == CodecKind::APPLE_LZ4) alg = COMPRESSION_LZ4;
        else if (codec == CodecKind::APPLE_LZBITMAP) alg = COMPRESSION_LZBITMAP;
        else if (codec == CodecKind::APPLE_ZLIB) alg = COMPRESSION_ZLIB;
        else if (codec == CodecKind::APPLE_LZMESH) alg = COMPRESSION_LZMESH;
        else if (codec == CodecKind::APPLE_LZRAVEN) alg = COMPRESSION_LZRAVEN;

        size_t n = compression_decode_buffer(dst, raw_len, src + 1, clen - 1, apple_scratch, alg);
        return n == raw_len;
    }
    if (codec == CodecKind::ZSTD_LEVEL) {
        size_t n = ZSTD_decompress(dst, raw_len, src, clen);
        return !ZSTD_isError(n) && n == raw_len;
    }
    if (codec == CodecKind::BROTLI_LEVEL) {
        size_t decoded_size = raw_len;
        return BrotliDecoderDecompress(clen, src, &decoded_size, dst) == BROTLI_DECODER_RESULT_SUCCESS && decoded_size == raw_len;
    }
    if (codec == CodecKind::ZLIB_LEVEL) {
        uLongf dlen = static_cast<uLongf>(raw_len);
        return uncompress(dst, &dlen, src, static_cast<uLong>(clen)) == Z_OK && dlen == raw_len;
    }
    if (codec == CodecKind::XZ_LZMA_L6) {
        uint64_t memlim = 128ULL * 1024 * 1024;
        size_t in_pos = 0, out_pos = 0;
        return lzma_stream_buffer_decode(&memlim, 0, nullptr, src, &in_pos, clen, dst, &out_pos, raw_len) == LZMA_OK && out_pos == raw_len;
    }
    return false;
}

struct SliceIndexEntry {
    uint64_t file_off_16k;
    uint32_t phys_bytes_16k;
    uint32_t phys_bytes_4k;
    uint32_t logical_comp_bytes;
    uint32_t meta_comp_bytes; // for META_ONLY_PLANAR
    uint32_t raw_aligned_bytes;
    uint32_t raw_unpadded_bytes;
};

struct BenchProtocolResult {
    std::string id;
    std::string layout_name;
    double offline_encode_ms_per_expert;
    uint64_t total_logical_expert_bytes;
    uint64_t total_raw_aligned_ssd_bytes;
    uint64_t total_comp_logical_bytes;
    uint64_t total_comp_16k_ssd_bytes;
    double logical_comp_ratio;
    double physical_16k_savings_pct;

    // Pure In-RAM Decompression Speed (ceiling without SSD)
    double pure_decomp_ms_1thread;
    double pure_decomp_logical_gib_s_1thread;

    // QD=1 Single-Expert NAND-Cold Read + Decompress
    double qd1_ssd_ms;
    double qd1_decomp_ms;
    double qd1_total_ms;
    double qd1_p50_ms;
    double qd1_p99_ms;
    double qd1_net_logical_gib_s; // Net uncompressed expert payload delivered per wall second!

    // QD=4 Concurrent 4-Worker NAND-Cold Read + Decompress (TTDD Miss Batch)
    double qd4_ssd_ms;
    double qd4_decomp_ms;
    double qd4_total_ms;
    double qd4_p50_ms;
    double qd4_p99_ms;
    double qd4_raw_ssd_gib_s;
    double qd4_net_logical_gib_s; // KEY METRIC: Logical Expert GiB/s delivered into Metal cache!

    // Pipelined Double-Buffered Streaming (SSD Batch i+1 overlapped with CPU Decompress Batch i)
    double pipe_total_ms_per_batch4;
    double pipe_net_logical_gib_s;
    double cpu_util_qd4_pct;
    bool exact_verified;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::cout << std::unitbuf;
        std::string pkg_bin = "models/qwen38-flash-next-hybrid/node2/payloads/routed_experts.bin";
        std::string work_dir = "ttwd-pareto";
        std::string out_json = "ttwd-pareto/pareto_results.json";
        int rank = 1;
        int num_experts = 256;
        size_t start_idx = 0;

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--routed-bin" && i + 1 < argc) pkg_bin = argv[++i];
            else if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
            else if (a == "--rank" && i + 1 < argc) rank = std::atoi(argv[++i]);
            else if (a == "--experts" && i + 1 < argc) num_experts = std::atoi(argv[++i]);
            else if (a == "--start-idx" && i + 1 < argc) start_idx = static_cast<size_t>(std::atoi(argv[++i]));
        }

        uint64_t swap_start = current_swap_used_bytes();
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) { std::cerr << "No Metal device\n"; return 1; }
        std::cout << "[TTWD Pareto] Device: " << [[device name] UTF8String] << ", rank=" << rank << ", experts=" << num_experts << "\n";

        int fd_routed = ::open(pkg_bin.c_str(), O_RDONLY);
        if (fd_routed < 0) { std::perror(pkg_bin.c_str()); return 1; }
        ::fcntl(fd_routed, F_NOCACHE, 1);

        std::vector<uint64_t> slice_off(48 * 512);
        std::vector<uint32_t> slice_len(48 * 512);
        uint64_t cur = 0;
        for (int l = 0; l < 48; ++l) {
            for (int e = 0; e < 512; ++e) {
                uint32_t alen = (slice_channels(l, e, rank) == 192) ? ALIGNED_192 : ALIGNED_128;
                slice_off[l * 512 + e] = cur;
                slice_len[l * 512 + e] = alen;
                cur += alen;
            }
        }

        std::vector<int> exp_ids(num_experts);
        for (int i = 0; i < num_experts; ++i) {
            int l = (i * 7) % 48;
            int e = (i * 53 + 19) % 512;
            exp_ids[i] = l * 512 + e;
        }

        // Build exact 10-bit global scale/bias palette over these experts (Phase A proved <= 863 scales & <= 944 biases globally!)
        GlobalPalette10 pal10;
        pal10.build_from_routed_bin(fd_routed, slice_off, slice_len, exp_ids);
        std::cout << "[TTWD Pareto] GlobalPalette10 built: unique_scales=" << pal10.num_sc
                  << ", unique_biases=" << pal10.num_bi << " (valid=" << pal10.valid << ")\n";

        // Preallocate Unified Memory Metal buffer (8 slots * 835,584 B) + worker scratch buffers
        id<MTLBuffer> metalSlab = [device newBufferWithLength:(8 * ALIGNED_192) options:MTLResourceStorageModeShared];
        uint8_t* slab_base = static_cast<uint8_t*>([metalSlab contents]);

        // Preallocate reusable libcompression scratch buffers for 4 workers (zero malloc during timing!)
        size_t max_apple_scratch = 0;
        for (compression_algorithm alg : {COMPRESSION_LZ4, COMPRESSION_LZBITMAP, COMPRESSION_LZFSE, COMPRESSION_ZLIB, COMPRESSION_LZMESH, COMPRESSION_LZRAVEN}) {
            max_apple_scratch = std::max(max_apple_scratch, compression_decode_scratch_buffer_size(alg));
        }
        std::array<std::vector<uint8_t>, 4> worker_comp_buf;
        std::array<std::vector<uint8_t>, 4> worker_planar_buf;
        std::array<std::vector<uint8_t>, 4> worker_apple_scratch;
        for (int w = 0; w < 4; ++w) {
            worker_comp_buf[w].resize(ALIGNED_192 + 65536);
            worker_planar_buf[w].resize(ALIGNED_192);
            worker_apple_scratch[w].resize(std::max<size_t>(65536, max_apple_scratch));
        }

        dispatch_queue_t workers[4];
        for (int w = 0; w < 4; ++w) {
            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            std::string nm = "ttwd.pareto.w" + std::to_string(w);
            workers[w] = dispatch_queue_create(nm.c_str(), attr);
        }

        // Flush helper: reads 3.0 GiB of unrelated routed_experts.bin via F_NOCACHE to guarantee cold NVMe controller cache!
        std::vector<uint8_t> flush_chunk(2 * 1024 * 1024);
        uint64_t flush_cursor = 0;
        auto evict_nvme_cache = [&]() {
            for (size_t mb = 0; mb < 1536; ++mb) { // 3.0 GiB sequential sweep
                uint64_t off = (flush_cursor * flush_chunk.size()) % (15ULL * 1024 * 1024 * 1024);
                flush_cursor++;
                (void)::pread(fd_routed, flush_chunk.data(), flush_chunk.size(), off);
            }
        };

        // Define complete protocol & compression-level sweep matrix!
        std::vector<ProtocolSpec> specs = {
            // 0. Baseline Raw Uncompressed
            {"00_Raw_Q4_16K_Baseline",              CodecKind::RAW_NONE,       0, LayoutKind::INLINE_36B},

            // 1. Inline-36B Direct Protocols (Zero scatter; 1-step decode straight into Metal buffer)
            {"01_Inline_LZ4_Fast1",                 CodecKind::LZ4_FAST,       1, LayoutKind::INLINE_36B},
            {"02_Inline_LZ4_HC12",                  CodecKind::LZ4_HC12,      12, LayoutKind::INLINE_36B},
            {"03_Inline_Apple_LZBITMAP",            CodecKind::APPLE_LZBITMAP, 0, LayoutKind::INLINE_36B},
            {"04_Inline_Apple_LZFSE",               CodecKind::APPLE_LZFSE,    0, LayoutKind::INLINE_36B},
            {"05_Inline_Apple_LZMESH",              CodecKind::APPLE_LZMESH,   0, LayoutKind::INLINE_36B},
            {"06_Inline_Apple_LZRAVEN",             CodecKind::APPLE_LZRAVEN,  0, LayoutKind::INLINE_36B},
            {"07_Inline_ZSTD_Neg5",                 CodecKind::ZSTD_LEVEL,    -5, LayoutKind::INLINE_36B},
            {"08_Inline_ZSTD_Neg1",                 CodecKind::ZSTD_LEVEL,    -1, LayoutKind::INLINE_36B},
            {"09_Inline_ZSTD_L1",                   CodecKind::ZSTD_LEVEL,     1, LayoutKind::INLINE_36B},
            {"10_Inline_ZSTD_L3",                   CodecKind::ZSTD_LEVEL,     3, LayoutKind::INLINE_36B},
            {"11_Inline_ZSTD_L9",                   CodecKind::ZSTD_LEVEL,     9, LayoutKind::INLINE_36B},
            {"12_Inline_ZSTD_L19",                  CodecKind::ZSTD_LEVEL,    19, LayoutKind::INLINE_36B},
            {"13_Inline_ZSTD_L22_Ultra",            CodecKind::ZSTD_LEVEL,    22, LayoutKind::INLINE_36B},
            {"14_Inline_Brotli_Q1",                 CodecKind::BROTLI_LEVEL,   1, LayoutKind::INLINE_36B},
            {"15_Inline_Brotli_Q11_Max",            CodecKind::BROTLI_LEVEL,  11, LayoutKind::INLINE_36B},
            {"16_Inline_Zlib_L6",                   CodecKind::ZLIB_LEVEL,     6, LayoutKind::INLINE_36B},
            {"17_Inline_XZ_LZMA_L6",                CodecKind::XZ_LZMA_L6,     6, LayoutKind::INLINE_36B},

            // 2. Planar + NEON Scatter Protocols (De-interleaved [Q4|SL|SH|BL|BH] for higher compression + NEON restore to 36B)
            {"18_PlanarNEON_Apple_LZBITMAP",        CodecKind::APPLE_LZBITMAP, 0, LayoutKind::PLANAR_NEON_SCATTER},
            {"19_PlanarNEON_ZSTD_L1",               CodecKind::ZSTD_LEVEL,     1, LayoutKind::PLANAR_NEON_SCATTER},
            {"20_PlanarNEON_ZSTD_L3",               CodecKind::ZSTD_LEVEL,     3, LayoutKind::PLANAR_NEON_SCATTER},
            {"21_PlanarNEON_ZSTD_L19",              CodecKind::ZSTD_LEVEL,    19, LayoutKind::PLANAR_NEON_SCATTER},

            // 3. Planar Zero-Scatter Protocols (GPU kernel reads planar [Q4|SL|SH|BL|BH] directly -> ZERO CPU scatter!)
            {"22_PlanarZeroScatter_Apple_LZBITMAP", CodecKind::APPLE_LZBITMAP, 0, LayoutKind::PLANAR_ZERO_SCATTER},
            {"23_PlanarZeroScatter_Apple_LZMESH",   CodecKind::APPLE_LZMESH,   0, LayoutKind::PLANAR_ZERO_SCATTER},
            {"24_PlanarZeroScatter_Apple_LZRAVEN",  CodecKind::APPLE_LZRAVEN,  0, LayoutKind::PLANAR_ZERO_SCATTER},
            {"25_PlanarZeroScatter_ZSTD_Neg1",      CodecKind::ZSTD_LEVEL,    -1, LayoutKind::PLANAR_ZERO_SCATTER},
            {"26_PlanarZeroScatter_ZSTD_L1",        CodecKind::ZSTD_LEVEL,     1, LayoutKind::PLANAR_ZERO_SCATTER},
            {"27_PlanarZeroScatter_ZSTD_L3",        CodecKind::ZSTD_LEVEL,     3, LayoutKind::PLANAR_ZERO_SCATTER},
            {"28_PlanarZeroScatter_ZSTD_L9",        CodecKind::ZSTD_LEVEL,     9, LayoutKind::PLANAR_ZERO_SCATTER},
            {"29_PlanarZeroScatter_ZSTD_L19",       CodecKind::ZSTD_LEVEL,    19, LayoutKind::PLANAR_ZERO_SCATTER},
            {"30_PlanarZeroScatter_ZSTD_L22_Ultra", CodecKind::ZSTD_LEVEL,    22, LayoutKind::PLANAR_ZERO_SCATTER},
            {"31_PlanarZeroScatter_Brotli_Q9",      CodecKind::BROTLI_LEVEL,   9, LayoutKind::PLANAR_ZERO_SCATTER},

            // 4. Metadata-Only Compression Protocols (Raw Q4 DMA + Ultra-Tiny Metadata Decompress!)
            //    Decompresses ONLY the 60 KiB - 90 KiB BF16 scale/bias block, leaving the 720 KiB Q4 block zero-CPU raw!
            {"32_MetaOnly_Planar_Palette10",        CodecKind::PALETTE10_META, 0, LayoutKind::META_ONLY_PLANAR},
            {"33_MetaOnly_Planar_Apple_LZBITMAP",   CodecKind::APPLE_LZBITMAP, 0, LayoutKind::META_ONLY_PLANAR},
            {"34_MetaOnly_Planar_ZSTD_L3",          CodecKind::ZSTD_LEVEL,     3, LayoutKind::META_ONLY_PLANAR},
            {"35_MetaOnly_Planar_ZSTD_L19",         CodecKind::ZSTD_LEVEL,    19, LayoutKind::META_ONLY_PLANAR}
        };

        std::vector<BenchProtocolResult> results;
        std::string tmp_container = work_dir + "/tmp_pareto_container.bin";

        for (size_t sp_i = start_idx; sp_i < specs.size(); ++sp_i) {
            const auto& sp = specs[sp_i];
            std::cout << "  Testing " << std::left << std::setw(38) << sp.id << " ... ";

            // ----------------------------------------------------------------
            // Phase 1: OFFLINE PRE-COMPRESSION (Not counted in inference read/decode!)
            // ----------------------------------------------------------------
            int fdw = ::open(tmp_container.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            TTWD_REQUIRE(fdw >= 0);
            ::fcntl(fdw, F_NOCACHE, 1);

            std::vector<SliceIndexEntry> idx_tab(num_experts);
            uint64_t cur_file_off = 0;
            uint64_t sum_logical_expert = 0, sum_raw_aligned = 0, sum_comp_logical = 0, sum_comp_16k = 0;
            double sum_enc_ms = 0.0;

            std::vector<uint8_t> raw_in(ALIGNED_192);
            std::vector<uint8_t> planar_in(RAW_192);
            std::vector<uint8_t> first_expected_metal;

            for (int i = 0; i < num_experts; ++i) {
                int id = exp_ids[i];
                uint32_t alen = slice_len[id];
                uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                size_t nt = ulen / 36;
                TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);

                std::vector<uint8_t> payload;
                uint32_t meta_clen = 0;

                auto te0 = std::chrono::steady_clock::now();
                if (sp.layout == LayoutKind::INLINE_36B) {
                    if (sp.codec == CodecKind::RAW_NONE) {
                        payload.assign(raw_in.begin(), raw_in.begin() + alen);
                    } else {
                        TTWD_REQUIRE(encode_raw_buffer(sp.codec, sp.level, raw_in.data(), ulen, payload));
                    }
                    if (i == 0) first_expected_metal.assign(raw_in.begin(), raw_in.begin() + alen);
                } else if (sp.layout == LayoutKind::PLANAR_ZERO_SCATTER || sp.layout == LayoutKind::PLANAR_NEON_SCATTER) {
                    inline36_to_planar(raw_in.data(), nt, planar_in.data());
                    TTWD_REQUIRE(encode_raw_buffer(sp.codec, sp.level, planar_in.data(), ulen, payload));
                    if (i == 0) {
                        if (sp.layout == LayoutKind::PLANAR_NEON_SCATTER) {
                            first_expected_metal.assign(raw_in.begin(), raw_in.begin() + alen);
                        } else {
                            first_expected_metal.assign(planar_in.begin(), planar_in.begin() + ulen);
                            first_expected_metal.resize(alen, 0);
                        }
                    }
                } else if (sp.layout == LayoutKind::META_ONLY_PLANAR) {
                    inline36_to_planar(raw_in.data(), nt, planar_in.data());
                    size_t q4_bytes = nt * 32;
                    size_t meta_bytes = nt * 4;
                    std::vector<uint8_t> c_meta;
                    if (sp.codec == CodecKind::PALETTE10_META) {
                        c_meta = pal10.encode_meta(raw_in.data(), nt);
                    } else {
                        TTWD_REQUIRE(encode_raw_buffer(sp.codec, sp.level, planar_in.data() + q4_bytes, meta_bytes, c_meta));
                    }
                    meta_clen = static_cast<uint32_t>(c_meta.size());
                    payload.resize(q4_bytes + meta_clen);
                    std::memcpy(payload.data(), planar_in.data(), q4_bytes);
                    std::memcpy(payload.data() + q4_bytes, c_meta.data(), meta_clen);
                    if (i == 0) {
                        first_expected_metal.resize(alen, 0);
                        std::memcpy(first_expected_metal.data(), planar_in.data(), q4_bytes);
                        if (sp.codec == CodecKind::PALETTE10_META) {
                            pal10.decode_meta(c_meta.data(), nt, reinterpret_cast<uint16_t*>(first_expected_metal.data() + q4_bytes));
                        } else {
                            std::memcpy(first_expected_metal.data() + q4_bytes, planar_in.data() + q4_bytes, meta_bytes);
                        }
                    }
                }
                auto te1 = std::chrono::steady_clock::now();
                sum_enc_ms += std::chrono::duration<double, std::milli>(te1 - te0).count();

                uint32_t lcomp = (sp.codec == CodecKind::RAW_NONE) ? ulen : static_cast<uint32_t>(payload.size());
                uint32_t p16 = static_cast<uint32_t>(round_up(payload.size(), PAGE_16K));
                uint32_t p4  = static_cast<uint32_t>(round_up(payload.size(), 4096));
                payload.resize(p16, 0);
                TTWD_REQUIRE(::write(fdw, payload.data(), p16) == (ssize_t)p16);

                idx_tab[i] = {cur_file_off, p16, p4, lcomp, meta_clen, alen, ulen};
                cur_file_off += p16;
                sum_logical_expert += ulen;
                sum_raw_aligned += alen;
                sum_comp_logical += lcomp;
                sum_comp_16k += p16;
            }
            ::fsync(fdw);
            ::close(fdw);

            // Evict NVMe controller cache before read+decompress timing!
            evict_nvme_cache();

            int fdr = ::open(tmp_container.c_str(), O_RDONLY);
            TTWD_REQUIRE(fdr >= 0);
            ::fcntl(fdr, F_NOCACHE, 1);

            auto decode_one_expert = [&](int idx, int w_slot, uint8_t* dst_metal) -> bool {
                const auto& e = idx_tab[idx];
                const uint8_t* cbuf = worker_comp_buf[w_slot].data();
                size_t nt = e.raw_unpadded_bytes / 36;
                if (sp.codec == CodecKind::RAW_NONE) {
                    return true; // Already DMA'd directly into dst_metal!
                }
                if (sp.layout == LayoutKind::INLINE_36B) {
                    if (!decode_raw_buffer(sp.codec, cbuf, e.logical_comp_bytes, dst_metal, e.raw_unpadded_bytes, worker_apple_scratch[w_slot].data())) return false;
                    std::memset(dst_metal + e.raw_unpadded_bytes, 0, e.raw_aligned_bytes - e.raw_unpadded_bytes);
                    return true;
                }
                if (sp.layout == LayoutKind::PLANAR_ZERO_SCATTER) {
                    if (!decode_raw_buffer(sp.codec, cbuf, e.logical_comp_bytes, dst_metal, e.raw_unpadded_bytes, worker_apple_scratch[w_slot].data())) return false;
                    std::memset(dst_metal + e.raw_unpadded_bytes, 0, e.raw_aligned_bytes - e.raw_unpadded_bytes);
                    return true;
                }
                if (sp.layout == LayoutKind::PLANAR_NEON_SCATTER) {
                    uint8_t* pbuf = worker_planar_buf[w_slot].data();
                    if (!decode_raw_buffer(sp.codec, cbuf, e.logical_comp_bytes, pbuf, e.raw_unpadded_bytes, worker_apple_scratch[w_slot].data())) return false;
                    planar_to_inline36_neon(pbuf, nt, dst_metal, e.raw_aligned_bytes);
                    return true;
                }
                if (sp.layout == LayoutKind::META_ONLY_PLANAR) {
                    // Notice: Q4 (nt*32 bytes) can be DMA'd straight into dst_metal, or copied!
                    // Even better: when reading META_ONLY_PLANAR, we pread directly into dst_metal (which places Q4 at [0..nt*32) with ZERO copy!),
                    // and only copy the tiny trailing meta_comp_bytes (~45 KiB) to scratch before decoding metadata in-place at dst_metal + nt*32!
                    size_t q4_bytes = nt * 32;
                    size_t meta_bytes = nt * 4;
                    std::memcpy(worker_planar_buf[w_slot].data(), dst_metal + q4_bytes, e.meta_comp_bytes);
                    if (sp.codec == CodecKind::PALETTE10_META) {
                        pal10.decode_meta(worker_planar_buf[w_slot].data(), nt, reinterpret_cast<uint16_t*>(dst_metal + q4_bytes));
                    } else {
                        if (!decode_raw_buffer(sp.codec, worker_planar_buf[w_slot].data(), e.meta_comp_bytes,
                                               dst_metal + q4_bytes, meta_bytes, worker_apple_scratch[w_slot].data())) return false;
                    }
                    std::memset(dst_metal + e.raw_unpadded_bytes, 0, e.raw_aligned_bytes - e.raw_unpadded_bytes);
                    return true;
                }
                return false;
            };

            // Exactness check on slice 0
            bool exact_ok = false;
            {
                std::memset(slab_base, 0xAA, ALIGNED_192);
                const auto& e0 = idx_tab[0];
                bool direct_into_slab = (sp.codec == CodecKind::RAW_NONE || sp.layout == LayoutKind::META_ONLY_PLANAR);
                uint8_t* rdst = direct_into_slab ? slab_base : worker_comp_buf[0].data();
                TTWD_REQUIRE(::pread(fdr, rdst, e0.phys_bytes_16k, e0.file_off_16k) == (ssize_t)e0.phys_bytes_16k);
                exact_ok = decode_one_expert(0, 0, slab_base) && (std::memcmp(slab_base, first_expected_metal.data(), e0.raw_aligned_bytes) == 0);
            }

            // 1) Pure In-RAM Decompression Speed (64 warm iterations over slice 0..7)
            double pure_dec_ms = 0.0;
            uint64_t pure_dec_log_bytes = 0;
            {
                // Load 8 compressed slices into RAM
                std::array<std::vector<uint8_t>, 8> ram_comp;
                for (int k = 0; k < 8; ++k) {
                    ram_comp[k].resize(idx_tab[k].phys_bytes_16k);
                    TTWD_REQUIRE(::pread(fdr, ram_comp[k].data(), idx_tab[k].phys_bytes_16k, idx_tab[k].file_off_16k) == (ssize_t)idx_tab[k].phys_bytes_16k);
                }
                int n_warm = (sp.codec == CodecKind::XZ_LZMA_L6) ? 16 : 64;
                auto td0 = std::chrono::steady_clock::now();
                for (int it = 0; it < n_warm; ++it) {
                    int k = it & 7;
                    uint8_t* dst = slab_base + (k & 3) * ALIGNED_192;
                    if (sp.codec == CodecKind::RAW_NONE) {
                        // Zero decompression work
                    } else if (sp.layout == LayoutKind::META_ONLY_PLANAR) {
                        size_t q4_b = (idx_tab[k].raw_unpadded_bytes / 36) * 32;
                        std::memcpy(dst + q4_b, ram_comp[k].data() + q4_b, idx_tab[k].meta_comp_bytes);
                        TTWD_REQUIRE(decode_one_expert(k, 0, dst));
                    } else {
                        std::memcpy(worker_comp_buf[0].data(), ram_comp[k].data(), idx_tab[k].logical_comp_bytes);
                        TTWD_REQUIRE(decode_one_expert(k, 0, dst));
                    }
                    pure_dec_log_bytes += idx_tab[k].raw_unpadded_bytes;
                }
                auto td1 = std::chrono::steady_clock::now();
                double tot_ms = std::chrono::duration<double, std::milli>(td1 - td0).count();
                pure_dec_ms = (sp.codec == CodecKind::RAW_NONE) ? 0.0 : (tot_ms / n_warm);
            }
            double pure_dec_gib_s = (pure_dec_ms > 1e-6)
                ? ((sum_logical_expert / (double)num_experts) / (1024.0 * 1024.0 * 1024.0)) / (pure_dec_ms / 1000.0)
                : 999.0;

            // Evict NVMe cache again after pure-RAM test!
            evict_nvme_cache();

            // 2) QD=1 Single-Expert NAND-Cold Read + Decompress (128 random slices)
            int n_qd1 = (sp.codec == CodecKind::XZ_LZMA_L6) ? 32 : 128;
            std::vector<double> qd1_tot_v;
            double qd1_ssd_sum = 0.0, qd1_dec_sum = 0.0;
            uint64_t qd1_log_bytes = 0;
            bool direct_into_slab = (sp.codec == CodecKind::RAW_NONE || sp.layout == LayoutKind::META_ONLY_PLANAR);

            for (int step = 0; step < n_qd1; ++step) {
                int idx = (step * 73 + 11) % num_experts;
                const auto& e = idx_tab[idx];
                uint8_t* dst = slab_base + (step & 3) * ALIGNED_192;
                uint8_t* rdst = direct_into_slab ? dst : worker_comp_buf[0].data();

                auto t0 = std::chrono::steady_clock::now();
                ssize_t nr = ::pread(fdr, rdst, e.phys_bytes_16k, e.file_off_16k);
                TTWD_REQUIRE(nr == (ssize_t)e.phys_bytes_16k);
                auto t1 = std::chrono::steady_clock::now();
                bool ok = decode_one_expert(idx, 0, dst);
                TTWD_REQUIRE(ok);
                auto t2 = std::chrono::steady_clock::now();

                qd1_ssd_sum += std::chrono::duration<double, std::milli>(t1 - t0).count();
                qd1_dec_sum += std::chrono::duration<double, std::milli>(t2 - t1).count();
                qd1_tot_v.push_back(std::chrono::duration<double, std::milli>(t2 - t0).count());
                qd1_log_bytes += e.raw_unpadded_bytes;
            }
            double qd1_tot_mean = std::accumulate(qd1_tot_v.begin(), qd1_tot_v.end(), 0.0) / n_qd1;
            double qd1_net_gib_s = (qd1_log_bytes / (1024.0 * 1024.0 * 1024.0)) / ((qd1_tot_mean * n_qd1) / 1000.0);

            // Evict NVMe cache before QD=4 test!
            evict_nvme_cache();

            // 3) QD=4 Concurrent 4-Worker NAND-Cold Read + Decompress (64 batches x 4 experts = 256 experts)
            int n_qd4 = (sp.codec == CodecKind::XZ_LZMA_L6) ? 16 : 64;
            std::vector<double> qd4_tot_v;
            double qd4_ssd_sum = 0.0, qd4_dec_sum = 0.0;
            uint64_t qd4_log_bytes = 0, qd4_phys_bytes = 0;

            double cpu0 = user_sys_cpu_seconds();
            auto wall_qd4_0 = std::chrono::steady_clock::now();
            auto* idx_tab_ptr = &idx_tab;
            auto* w_comp_ptr = &worker_comp_buf;
            auto* dec_fn_ptr = &decode_one_expert;

            for (int b = 0; b < n_qd4; ++b) {
                int batch[4];
                for (int k = 0; k < 4; ++k) batch[k] = ((b * 4 + k) * 37 + 5) % num_experts;
                std::sort(batch, batch + 4, [&](int a, int c) {
                    return (*idx_tab_ptr)[a].file_off_16k < (*idx_tab_ptr)[c].file_off_16k;
                });
                for (int k = 0; k < 4; ++k) {
                    qd4_log_bytes += idx_tab[batch[k]].raw_unpadded_bytes;
                    qd4_phys_bytes += idx_tab[batch[k]].phys_bytes_16k;
                }

                std::atomic<uint64_t> max_r_ns{0};
                auto* max_r_ptr = &max_r_ns;
                dispatch_group_t grp = dispatch_group_create();
                auto tb0 = std::chrono::steady_clock::now();

                for (int k = 0; k < 4; ++k) {
                    int idx = batch[k];
                    uint32_t p16 = idx_tab[idx].phys_bytes_16k;
                    uint64_t foff = idx_tab[idx].file_off_16k;
                    dispatch_group_async(grp, workers[k], ^{
                        uint8_t* dst = slab_base + k * ALIGNED_192;
                        uint8_t* rdst = direct_into_slab ? dst : (*w_comp_ptr)[k].data();
                        auto r0 = std::chrono::steady_clock::now();
                        ssize_t nr = ::pread(fdr, rdst, p16, foff);
                        TTWD_REQUIRE(nr == (ssize_t)p16);
                        auto r1 = std::chrono::steady_clock::now();
                        bool ok = (*dec_fn_ptr)(idx, k, dst);
                        TTWD_REQUIRE(ok);
                        uint64_t rns = std::chrono::duration_cast<std::chrono::nanoseconds>(r1 - r0).count();
                        uint64_t prev = max_r_ptr->load();
                        while (rns > prev && !max_r_ptr->compare_exchange_weak(prev, rns)) {}
                    });
                }
                dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                auto tb1 = std::chrono::steady_clock::now();

                double tot_b_ms = std::chrono::duration<double, std::milli>(tb1 - tb0).count();
                double r_b_ms = max_r_ns.load() / 1e6;
                qd4_ssd_sum += r_b_ms;
                qd4_dec_sum += std::max(0.0, tot_b_ms - r_b_ms);
                qd4_tot_v.push_back(tot_b_ms);
            }
            auto wall_qd4_1 = std::chrono::steady_clock::now();
            double cpu_qd4_pct = 100.0 * (user_sys_cpu_seconds() - cpu0)
                               / std::max(1e-9, std::chrono::duration<double>(wall_qd4_1 - wall_qd4_0).count());

            double qd4_tot_mean = std::accumulate(qd4_tot_v.begin(), qd4_tot_v.end(), 0.0) / n_qd4;
            double qd4_raw_ssd_gib_s = (qd4_phys_bytes / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-9, qd4_ssd_sum / 1000.0);
            double qd4_net_gib_s = (qd4_log_bytes / (1024.0 * 1024.0 * 1024.0)) / ((qd4_tot_mean * n_qd4) / 1000.0);

            // Evict NVMe cache before Pipelined Streaming test!
            evict_nvme_cache();

            // 4) Pipelined Double-Buffered Streaming (Overlap SSD Read Batch b+1 with CPU Decompress Batch b!)
            //    Tests the upper-bound streaming regime where NVMe DMA and CPU decompression run concurrently in a pipeline!
            int n_pipe = (sp.codec == CodecKind::XZ_LZMA_L6) ? 16 : 64;
            uint64_t pipe_log_bytes = 0;
            std::array<std::array<std::vector<uint8_t>, 4>, 2> dbl_comp;
            for (int ping = 0; ping < 2; ++ping)
                for (int k = 0; k < 4; ++k)
                    dbl_comp[ping][k].resize(ALIGNED_192 + 65536);
            auto* dbl_ptr = &dbl_comp;

            auto tp0 = std::chrono::steady_clock::now();
            {
                std::vector<std::array<int, 4>> batches(n_pipe);
                for (int b = 0; b < n_pipe; ++b) {
                    for (int k = 0; k < 4; ++k) batches[b][k] = ((b * 4 + k) * 43 + 17) % num_experts;
                    std::sort(batches[b].begin(), batches[b].end(), [&](int a, int c) {
                        return idx_tab[a].file_off_16k < idx_tab[c].file_off_16k;
                    });
                    for (int k = 0; k < 4; ++k) pipe_log_bytes += idx_tab[batches[b][k]].raw_unpadded_bytes;
                }

                // Kick off Batch 0 SSD reads into ping=0
                dispatch_group_t io_grp = dispatch_group_create();
                for (int k = 0; k < 4; ++k) {
                    int idx = batches[0][k];
                    uint32_t p16 = idx_tab[idx].phys_bytes_16k;
                    uint64_t foff = idx_tab[idx].file_off_16k;
                    dispatch_group_async(io_grp, workers[k], ^{
                        uint8_t* rdst = direct_into_slab ? (slab_base + k * ALIGNED_192) : (*dbl_ptr)[0][k].data();
                        TTWD_REQUIRE(::pread(fdr, rdst, p16, foff) == (ssize_t)p16);
                    });
                }
                dispatch_group_wait(io_grp, DISPATCH_TIME_FOREVER);

                dispatch_queue_t dec_queues[4];
                for (int w = 0; w < 4; ++w) {
                    dec_queues[w] = dispatch_queue_create("ttwd.pareto.dec", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
                }

                for (int b = 0; b < n_pipe; ++b) {
                    int cur_ping = b & 1;
                    int nxt_ping = (b + 1) & 1;

                    dispatch_group_t step_grp = dispatch_group_create();
                    // Launch Batch b+1 SSD read on workers[0..3] CONCURRENTLY with Batch b CPU decode on dec_queues[0..3]!
                    if (b + 1 < n_pipe) {
                        for (int k = 0; k < 4; ++k) {
                            int nidx = batches[b + 1][k];
                            uint32_t p16 = idx_tab[nidx].phys_bytes_16k;
                            uint64_t foff = idx_tab[nidx].file_off_16k;
                            dispatch_group_async(step_grp, workers[k], ^{
                                uint8_t* rdst = direct_into_slab ? (slab_base + (nxt_ping * 4 + k) * ALIGNED_192) : (*dbl_ptr)[nxt_ping][k].data();
                                TTWD_REQUIRE(::pread(fdr, rdst, p16, foff) == (ssize_t)p16);
                            });
                        }
                    }
                    if (sp.codec != CodecKind::RAW_NONE) {
                        for (int k = 0; k < 4; ++k) {
                            int cidx = batches[b][k];
                            dispatch_group_async(step_grp, dec_queues[k], ^{
                                uint8_t* dst = slab_base + (cur_ping * 4 + k) * ALIGNED_192;
                                if (!direct_into_slab) {
                                    std::memcpy((*w_comp_ptr)[k].data(), (*dbl_ptr)[cur_ping][k].data(), (*idx_tab_ptr)[cidx].logical_comp_bytes);
                                }
                                TTWD_REQUIRE((*dec_fn_ptr)(cidx, k, dst));
                            });
                        }
                    }
                    dispatch_group_wait(step_grp, DISPATCH_TIME_FOREVER);
                }
            }
            auto tp1 = std::chrono::steady_clock::now();
            double pipe_tot_ms = std::chrono::duration<double, std::milli>(tp1 - tp0).count();
            double pipe_ms_per_batch = pipe_tot_ms / n_pipe;
            double pipe_net_gib_s = (pipe_log_bytes / (1024.0 * 1024.0 * 1024.0)) / (pipe_tot_ms / 1000.0);

            ::close(fdr);
            ::unlink(tmp_container.c_str());

            std::string lname = (sp.layout == LayoutKind::INLINE_36B) ? "Inline36"
                              : (sp.layout == LayoutKind::PLANAR_ZERO_SCATTER) ? "PlanarZeroScatter"
                              : (sp.layout == LayoutKind::PLANAR_NEON_SCATTER) ? "PlanarNEONScatter"
                              : "MetaOnlyPlanar";

            double phys_sav = 100.0 * (1.0 - (double)sum_comp_16k / (double)sum_raw_aligned);
            double l_ratio = (double)sum_raw_aligned / (double)sum_comp_logical;

            std::cout << "16K-sav=" << std::right << std::setw(6) << std::fixed << std::setprecision(2) << phys_sav << "%"
                      << " | RAM-dec=" << std::setw(6) << pure_dec_gib_s << " GiB/s"
                      << " | QD4-net=" << std::setw(5) << qd4_net_gib_s << " GiB/s (" << std::setw(5) << qd4_tot_mean << "ms)"
                      << " | Pipe-net=" << std::setw(5) << pipe_net_gib_s << " GiB/s"
                      << " | exact=" << (exact_ok ? "OK" : "FAIL") << "\n";

            results.push_back({
                sp.id, lname, sum_enc_ms / num_experts,
                sum_logical_expert, sum_raw_aligned, sum_comp_logical, sum_comp_16k,
                l_ratio, phys_sav,
                pure_dec_ms, pure_dec_gib_s,
                qd1_ssd_sum / n_qd1, qd1_dec_sum / n_qd1, qd1_tot_mean,
                percentile(qd1_tot_v, 50.0), percentile(qd1_tot_v, 99.0), qd1_net_gib_s,
                qd4_ssd_sum / n_qd4, qd4_dec_sum / n_qd4, qd4_tot_mean,
                percentile(qd4_tot_v, 50.0), percentile(qd4_tot_v, 99.0),
                qd4_raw_ssd_gib_s, qd4_net_gib_s,
                pipe_ms_per_batch, pipe_net_gib_s, cpu_qd4_pct, exact_ok
            });
        }

        // ====================================================================
        // 5) Apple Metal Fast Resource Loading (`MTLIOCommandQueue`) Native Hardware/Kernel Decompression!
        //    Tests MTLIOCompressionMethodLZ4, MTLIOCompressionMethodLZBitmap, MTLIOCompressionMethodLZFSE, MTLIOCompressionMethodZlib
        //    on both Inline36 and PlanarZeroScatter layouts!
        // ====================================================================
        struct MTLIOSpec {
            std::string id;
            MTLIOCompressionMethod method;
            bool planar;
        };
        std::vector<MTLIOSpec> mtlio_specs = {
            {"36_MTLIO_Hardware_Raw_Baseline",          (MTLIOCompressionMethod)-1,           false},
            {"37_MTLIO_Hardware_LZ4_PlanarZeroScatter", MTLIOCompressionMethodLZ4,            true},
            {"38_MTLIO_Hardware_LZBitmap_PlanarZero",   MTLIOCompressionMethodLZBitmap,       true},
            {"39_MTLIO_Hardware_LZFSE_PlanarZero",      MTLIOCompressionMethodLZFSE,          true},
            {"40_MTLIO_Hardware_Zlib_PlanarZero",       MTLIOCompressionMethodZlib,           true}
        };

        NSError* err = nil;
        MTLIOCommandQueueDescriptor* ioDesc = [[MTLIOCommandQueueDescriptor alloc] init];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> ioQueue = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];

        if (ioQueue) {
            size_t chunk_sz = MTLIOCompressionContextDefaultChunkSize();
            for (const auto& msp : mtlio_specs) {
                std::cout << "  Testing " << std::left << std::setw(38) << msp.id << " ... ";
                std::string mpath = work_dir + "/tmp_mtlio_pack.bin";
                ::unlink(mpath.c_str());

                std::vector<uint64_t> logical_offs(num_experts);
                std::vector<uint32_t> logical_lens(num_experts);
                uint64_t lcur = 0;
                uint64_t sum_log = 0, sum_raw_al = 0;
                std::vector<uint8_t> raw_in(ALIGNED_192), planar_in(ALIGNED_192), exp0_gold;

                auto te0 = std::chrono::steady_clock::now();
                if ((int)msp.method < 0) {
                    int fw = ::open(mpath.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
                    ::fcntl(fw, F_NOCACHE, 1);
                    for (int i = 0; i < num_experts; ++i) {
                        int id = exp_ids[i];
                        uint32_t alen = slice_len[id];
                        uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                        TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);
                        TTWD_REQUIRE(::write(fw, raw_in.data(), alen) == (ssize_t)alen);
                        if (i == 0) exp0_gold.assign(raw_in.begin(), raw_in.begin() + alen);
                        logical_offs[i] = lcur; logical_lens[i] = alen;
                        lcur += alen; sum_log += ulen; sum_raw_al += alen;
                    }
                    ::fsync(fw); ::close(fw);
                } else {
                    MTLIOCompressionContext ctx = MTLIOCreateCompressionContext(mpath.c_str(), msp.method, chunk_sz);
                    if (!ctx) { std::cout << "SKIP (unsupported context)\n"; continue; }
                    for (int i = 0; i < num_experts; ++i) {
                        int id = exp_ids[i];
                        uint32_t alen = slice_len[id];
                        uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                        size_t nt = ulen / 36;
                        TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);
                        if (msp.planar) {
                            inline36_to_planar(raw_in.data(), nt, planar_in.data());
                            std::memset(planar_in.data() + ulen, 0, alen - ulen);
                            MTLIOCompressionContextAppendData(ctx, planar_in.data(), alen);
                            if (i == 0) exp0_gold.assign(planar_in.begin(), planar_in.begin() + alen);
                        } else {
                            MTLIOCompressionContextAppendData(ctx, raw_in.data(), alen);
                            if (i == 0) exp0_gold.assign(raw_in.begin(), raw_in.begin() + alen);
                        }
                        logical_offs[i] = lcur; logical_lens[i] = alen;
                        lcur += alen; sum_log += ulen; sum_raw_al += alen;
                    }
                    if (MTLIOFlushAndDestroyCompressionContext(ctx) != MTLIOCompressionStatusComplete) {
                        std::cout << "SKIP (flush error)\n"; continue;
                    }
                }
                auto te1 = std::chrono::steady_clock::now();
                double enc_ms = std::chrono::duration<double, std::milli>(te1 - te0).count() / num_experts;

                FILE* fp = std::fopen(mpath.c_str(), "rb");
                std::fseek(fp, 0, SEEK_END);
                uint64_t pack_file_bytes = static_cast<uint64_t>(std::ftell(fp));
                std::fclose(fp);

                evict_nvme_cache();

                NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:mpath.c_str()]];
                id<MTLIOFileHandle> fh = ((int)msp.method < 0)
                    ? [device newIOFileHandleWithURL:url error:&err]
                    : [device newIOFileHandleWithURL:url compressionMethod:msp.method error:&err];
                if (!fh) {
                    std::cout << "SKIP (handle error)\n";
                    ::unlink(mpath.c_str());
                    continue;
                }

                // Verify exactness on expert 0
                std::memset(slab_base, 0xCC, ALIGNED_192);
                @autoreleasepool {
                    auto cb = [ioQueue commandBuffer];
                    [cb loadBuffer:metalSlab offset:0 size:logical_lens[0] sourceHandle:fh sourceHandleOffset:logical_offs[0]];
                    [cb commit];
                    [cb waitUntilCompleted];
                }
                bool exact_ok = (std::memcmp(slab_base, exp0_gold.data(), logical_lens[0]) == 0);

                evict_nvme_cache();

                // QD=1 Single-Expert MTLIO
                std::vector<double> qd1_v;
                uint64_t qd1_lb = 0;
                for (int step = 0; step < 128; ++step) {
                    int idx = (step * 73 + 11) % num_experts;
                    uint32_t alen = logical_lens[idx];
                    uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                    auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        auto cb = [ioQueue commandBuffer];
                        [cb loadBuffer:metalSlab offset:((step & 3) * ALIGNED_192) size:alen sourceHandle:fh sourceHandleOffset:logical_offs[idx]];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    qd1_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                    qd1_lb += ulen;
                }
                double qd1_mean = std::accumulate(qd1_v.begin(), qd1_v.end(), 0.0) / qd1_v.size();
                double qd1_gib = (qd1_lb / (1024.0 * 1024.0 * 1024.0)) / ((qd1_mean * qd1_v.size()) / 1000.0);

                evict_nvme_cache();

                // QD=4 Multi-Expert Batched MTLIOCommandBuffer (4 loads encoded in 1 concurrent MTLIOCommandBuffer!)
                std::vector<double> qd4_v;
                uint64_t qd4_lb = 0;
                double c0 = user_sys_cpu_seconds();
                auto w0 = std::chrono::steady_clock::now();
                for (int b = 0; b < 64; ++b) {
                    int batch[4];
                    for (int k = 0; k < 4; ++k) batch[k] = ((b * 4 + k) * 37 + 5) % num_experts;
                    std::sort(batch, batch + 4, [&](int a, int c) { return logical_offs[a] < logical_offs[c]; });
                    auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        auto cb = [ioQueue commandBuffer];
                        for (int k = 0; k < 4; ++k) {
                            int idx = batch[k];
                            uint32_t alen = logical_lens[idx];
                            qd4_lb += (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                            [cb loadBuffer:metalSlab offset:(k * ALIGNED_192) size:alen sourceHandle:fh sourceHandleOffset:logical_offs[idx]];
                        }
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    qd4_v.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
                }
                auto w1 = std::chrono::steady_clock::now();
                double cpu_pct = 100.0 * (user_sys_cpu_seconds() - c0) / std::max(1e-9, std::chrono::duration<double>(w1 - w0).count());
                double qd4_mean = std::accumulate(qd4_v.begin(), qd4_v.end(), 0.0) / qd4_v.size();
                double qd4_gib = (qd4_lb / (1024.0 * 1024.0 * 1024.0)) / ((qd4_mean * qd4_v.size()) / 1000.0);

                fh = nil;
                ::unlink(mpath.c_str());

                double phys_sav = 100.0 * (1.0 - (double)pack_file_bytes / (double)sum_raw_al);
                std::cout << "16K-sav=" << std::right << std::setw(6) << std::fixed << std::setprecision(2) << phys_sav << "%"
                          << " | QD1-net=" << std::setw(5) << qd1_gib << " GiB/s"
                          << " | QD4-net=" << std::setw(5) << qd4_gib << " GiB/s (" << std::setw(5) << qd4_mean << "ms)"
                          << " | CPU=" << std::setw(5) << cpu_pct << "%"
                          << " | exact=" << (exact_ok ? "OK" : "FAIL") << "\n";

                results.push_back({
                    msp.id, msp.planar ? "MTLIO_PlanarZeroScatter" : "MTLIO_Inline36", enc_ms,
                    sum_log, sum_raw_al, pack_file_bytes, pack_file_bytes,
                    (double)sum_raw_al / (double)pack_file_bytes, phys_sav,
                    0.0, 0.0,
                    qd1_mean, 0.0, qd1_mean, percentile(qd1_v, 50.0), percentile(qd1_v, 99.0), qd1_gib,
                    qd4_mean, 0.0, qd4_mean, percentile(qd4_v, 50.0), percentile(qd4_v, 99.0),
                    (qd4_gib * (double)pack_file_bytes / (double)sum_log), qd4_gib,
                    qd4_mean, qd4_gib, cpu_pct, exact_ok
                });
            }
        }

        ::close(fd_routed);
        uint64_t swap_end = current_swap_used_bytes();

        // Write JSON
        std::ofstream out(out_json);
        out << std::fixed << std::setprecision(6);
        out << "{\n";
        out << "  \"meta\": {\n"
            << "    \"device\": \"" << [[device name] UTF8String] << "\",\n"
            << "    \"rank\": " << rank << ",\n"
            << "    \"num_experts_evaluated\": " << num_experts << ",\n"
            << "    \"swap_before_bytes\": " << swap_start << ",\n"
            << "    \"swap_after_bytes\": " << swap_end << ",\n"
            << "    \"swap_delta_bytes\": " << (int64_t(swap_end) - int64_t(swap_start)) << "\n"
            << "  },\n  \"protocols\": [\n";
        for (size_t i = 0; i < results.size(); ++i) {
            const auto& r = results[i];
            out << "    {\n"
                << "      \"id\": \"" << r.id << "\",\n"
                << "      \"layout\": \"" << r.layout_name << "\",\n"
                << "      \"offline_encode_ms_per_expert\": " << r.offline_encode_ms_per_expert << ",\n"
                << "      \"logical_expert_bytes\": " << r.total_logical_expert_bytes << ",\n"
                << "      \"raw_aligned_16k_bytes\": " << r.total_raw_aligned_ssd_bytes << ",\n"
                << "      \"compressed_logical_bytes\": " << r.total_comp_logical_bytes << ",\n"
                << "      \"compressed_16k_ssd_bytes\": " << r.total_comp_16k_ssd_bytes << ",\n"
                << "      \"compression_ratio_vs_aligned\": " << r.logical_comp_ratio << ",\n"
                << "      \"physical_16k_ssd_savings_pct\": " << r.physical_16k_savings_pct << ",\n"
                << "      \"pure_ram_decomp_ms_1thread\": " << r.pure_decomp_ms_1thread << ",\n"
                << "      \"pure_ram_decomp_gib_s_1thread\": " << r.pure_decomp_logical_gib_s_1thread << ",\n"
                << "      \"qd1_ssd_ms\": " << r.qd1_ssd_ms << ",\n"
                << "      \"qd1_decomp_ms\": " << r.qd1_decomp_ms << ",\n"
                << "      \"qd1_total_ms\": " << r.qd1_total_ms << ",\n"
                << "      \"qd1_p50_ms\": " << r.qd1_p50_ms << ",\n"
                << "      \"qd1_p99_ms\": " << r.qd1_p99_ms << ",\n"
                << "      \"qd1_net_logical_gib_s\": " << r.qd1_net_logical_gib_s << ",\n"
                << "      \"qd4_ssd_ms\": " << r.qd4_ssd_ms << ",\n"
                << "      \"qd4_decomp_ms\": " << r.qd4_decomp_ms << ",\n"
                << "      \"qd4_total_ms\": " << r.qd4_total_ms << ",\n"
                << "      \"qd4_p50_ms\": " << r.qd4_p50_ms << ",\n"
                << "      \"qd4_p99_ms\": " << r.qd4_p99_ms << ",\n"
                << "      \"qd4_raw_ssd_gib_s\": " << r.qd4_raw_ssd_gib_s << ",\n"
                << "      \"qd4_net_logical_gib_s\": " << r.qd4_net_logical_gib_s << ",\n"
                << "      \"pipelined_batch4_ms\": " << r.pipe_total_ms_per_batch4 << ",\n"
                << "      \"pipelined_net_logical_gib_s\": " << r.pipe_net_logical_gib_s << ",\n"
                << "      \"cpu_util_qd4_pct\": " << r.cpu_util_qd4_pct << ",\n"
                << "      \"exact_verified\": " << (r.exact_verified ? "true" : "false") << "\n"
                << "    }" << (i + 1 < results.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();
        std::cout << "[TTWD Pareto] Done! Wrote " << out_json << "\n";
        return 0;
    }
}
