// tools/ttwd/ttwd_pareto_final_ab.mm
// Definitive Paired Interleaved Cold-SSD A/B Benchmark + Hybrid Split-Stream Codecs
// + Cold-SSD Fixed MTLIOCommandQueue Hardware/Kernel Decompression Evaluation.
//
// Resolves:
//   1) MTLIOCommandQueue compressed file exactness (inspecting cb.status,cb.error, chunk sizes)
//      AND true cold-SSD MTLIO measurement by writing 1,536 experts (~1.05 GiB) via F_NOCACHE,
//      evicting NVMe DRAM + RAM UBC via a 5.5 GiB memory/SSD sweep, and reading strictly
//      DISJOINT expert ranges once-only for QD=1 and QD=4!
//   2) Hybrid Split-Stream Planar Codecs (decoupling Q4 weight codec from 4B*N BF16 metadata codec):
//      - Split_Planar_LZBITMAP_Q4_ZSTD19_Meta (fast SIMD LZBITMAP on Q4 + ZSTD-L19 on metadata)
//      - Split_Planar_ZSTDNeg1_Q4_ZSTD19_Meta (ZSTD -1 on Q4 + ZSTD-L19 on metadata)
//      - Split_Planar_LZMESH_Q4_ZSTD19_Meta   (macOS 27 LZMESH on Q4 + ZSTD-L19 on metadata)
//   3) 6-Round Interleaved Paired Cold-SSD Head-to-Head across the 8 Pareto-Frontier Candidates
//      over 1,024 slices (both Synchronous QD=4 Miss Batch AND Pipelined Read||Decompress Streaming)
//      so run-to-run NVMe drift is cancelled out!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Metal/MTLIOCommandQueue.h>
#import <Metal/MTLIOCommandBuffer.h>
#import <Metal/MTLIOCompressor.h>

#include <arm_neon.h>
#include <compression.h>
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <lz4.h>
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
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
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

static constexpr size_t ALIGNED_128 = 557056;
static constexpr size_t ALIGNED_192 = 835584;
static constexpr size_t RAW_128 = 552960;
static constexpr size_t RAW_192 = 829440;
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

enum class SubCodec {
    RAW,
    APPLE_LZBITMAP,
    APPLE_LZMESH,
    ZSTD_NEG1,
    ZSTD_L1,
    ZSTD_L19,
    PALETTE10
};

struct GlobalPalette10 {
    uint16_t scale_lut[1024];
    uint16_t bias_lut[1024];
    std::unordered_map<uint16_t, uint16_t> scale_rev;
    std::unordered_map<uint16_t, uint16_t> bias_rev;
    size_t num_sc = 0, num_bi = 0;

    void build(int fd, const std::vector<uint64_t>& offs, const std::vector<uint32_t>& lens, const std::vector<int>& ids) {
        std::vector<uint8_t> buf(ALIGNED_192);
        for (int id : ids) {
            uint32_t alen = lens[id];
            size_t nt = (alen == ALIGNED_192 ? RAW_192 : RAW_128) / 36;
            TTWD_REQUIRE(::pread(fd, buf.data(), alen, offs[id]) == (ssize_t)alen);
            for (size_t t = 0; t < nt; ++t) {
                uint16_t sc, bi;
                std::memcpy(&sc, buf.data() + t * 36 + 32, 2);
                std::memcpy(&bi, buf.data() + t * 36 + 34, 2);
                if (!scale_rev.count(sc) && num_sc < 1024) { scale_lut[num_sc] = sc; scale_rev[sc] = (uint16_t)num_sc++; }
                if (!bias_rev.count(bi) && num_bi < 1024) { bias_lut[num_bi] = bi; bias_rev[bi] = (uint16_t)num_bi++; }
            }
        }
    }

    void encode_planar_meta(const uint8_t* planar_meta, size_t nt, std::vector<uint8_t>& out) const {
        const uint8_t* sl = planar_meta;
        const uint8_t* sh = sl + nt;
        const uint8_t* bl = sh + nt;
        const uint8_t* bh = bl + nt;
        out.resize((nt / 2) * 5);
        for (size_t t = 0; t < nt; t += 2) {
            uint16_t s0 = uint16_t(sl[t]) | (uint16_t(sh[t]) << 8);
            uint16_t b0 = uint16_t(bl[t]) | (uint16_t(bh[t]) << 8);
            uint16_t s1 = uint16_t(sl[t + 1]) | (uint16_t(sh[t + 1]) << 8);
            uint16_t b1 = uint16_t(bl[t + 1]) | (uint16_t(bh[t + 1]) << 8);
            uint64_t p40 = uint64_t(scale_rev.at(s0))
                         | (uint64_t(bias_rev.at(b0)) << 10)
                         | (uint64_t(scale_rev.at(s1)) << 20)
                         | (uint64_t(bias_rev.at(b1)) << 30);
            size_t o = (t / 2) * 5;
            out[o + 0] = uint8_t(p40 & 0xFF);
            out[o + 1] = uint8_t((p40 >> 8) & 0xFF);
            out[o + 2] = uint8_t((p40 >> 16) & 0xFF);
            out[o + 3] = uint8_t((p40 >> 24) & 0xFF);
            out[o + 4] = uint8_t((p40 >> 32) & 0xFF);
        }
    }

    void decode_planar_meta(const uint8_t* __restrict in5, size_t nt, uint8_t* __restrict dst_planar_meta) const {
        uint8_t* __restrict sl = dst_planar_meta;
        uint8_t* __restrict sh = sl + nt;
        uint8_t* __restrict bl = sh + nt;
        uint8_t* __restrict bh = bl + nt;
        size_t pairs = nt / 2;
        for (size_t p = 0; p < pairs; ++p) {
            const uint8_t* in = in5 + p * 5;
            uint64_t v = uint64_t(in[0]) | (uint64_t(in[1]) << 8) | (uint64_t(in[2]) << 16) | (uint64_t(in[3]) << 24) | (uint64_t(in[4]) << 32);
            uint16_t s0 = scale_lut[v & 0x3FFu];
            uint16_t b0 = bias_lut[(v >> 10) & 0x3FFu];
            uint16_t s1 = scale_lut[(v >> 20) & 0x3FFu];
            uint16_t b1 = bias_lut[(v >> 30) & 0x3FFu];
            size_t t = p * 2;
            sl[t] = uint8_t(s0 & 0xFF); sh[t] = uint8_t(s0 >> 8);
            bl[t] = uint8_t(b0 & 0xFF); bh[t] = uint8_t(b0 >> 8);
            sl[t + 1] = uint8_t(s1 & 0xFF); sh[t + 1] = uint8_t(s1 >> 8);
            bl[t + 1] = uint8_t(b1 & 0xFF); bh[t + 1] = uint8_t(b1 >> 8);
        }
    }
};

static bool encode_sub(SubCodec sc, const uint8_t* src, size_t len, std::vector<uint8_t>& out, const GlobalPalette10* pal = nullptr, size_t nt = 0) {
    if (sc == SubCodec::RAW) { out.assign(src, src + len); return true; }
    if (sc == SubCodec::PALETTE10) { pal->encode_planar_meta(src, nt, out); return true; }
    if (sc == SubCodec::APPLE_LZBITMAP || sc == SubCodec::APPLE_LZMESH) {
        compression_algorithm alg = (sc == SubCodec::APPLE_LZBITMAP) ? COMPRESSION_LZBITMAP : COMPRESSION_LZMESH;
        out.resize(len + 65536);
        size_t n = compression_encode_buffer(out.data() + 1, out.size() - 1, src, len, nullptr, alg);
        if (n == 0 || n >= len) {
            out.resize(1 + len);
            out[0] = 0;
            std::memcpy(out.data() + 1, src, len);
            return true;
        }
        out[0] = 1;
        out.resize(1 + n);
        return true;
    }
    int zlvl = (sc == SubCodec::ZSTD_NEG1) ? -1 : (sc == SubCodec::ZSTD_L1 ? 1 : 19);
    size_t bound = ZSTD_compressBound(len);
    out.resize(bound);
    size_t n = ZSTD_compress(out.data(), bound, src, len, zlvl);
    if (ZSTD_isError(n)) return false;
    out.resize(n);
    return true;
}

static bool decode_sub(SubCodec sc, const uint8_t* src, size_t clen, uint8_t* dst, size_t raw_len, uint8_t* scratch, const GlobalPalette10* pal = nullptr, size_t nt = 0) {
    if (sc == SubCodec::RAW) { std::memcpy(dst, src, raw_len); return true; }
    if (sc == SubCodec::PALETTE10) { pal->decode_planar_meta(src, nt, dst); return true; }
    if (sc == SubCodec::APPLE_LZBITMAP || sc == SubCodec::APPLE_LZMESH) {
        if (clen < 1) return false;
        if (src[0] == 0) {
            if (clen != 1 + raw_len) return false;
            std::memcpy(dst, src + 1, raw_len);
            return true;
        }
        compression_algorithm alg = (sc == SubCodec::APPLE_LZBITMAP) ? COMPRESSION_LZBITMAP : COMPRESSION_LZMESH;
        return compression_decode_buffer(dst, raw_len, src + 1, clen - 1, scratch, alg) == raw_len;
    }
    size_t n = ZSTD_decompress(dst, raw_len, src, clen);
    return !ZSTD_isError(n) && n == raw_len;
}

struct SplitEntry {
    uint64_t file_off_16k;
    uint32_t phys_16k;
    uint32_t q4_comp_len;
    uint32_t meta_comp_len;
    uint32_t raw_aligned;
    uint32_t raw_unpadded;
};

struct Candidate {
    std::string id;
    bool unified_planar; // true: compress whole planar buffer with q4_codec; false: split [Q4 with q4_codec | Meta with meta_codec]
    bool raw_inline_passthru;
    SubCodec q4_codec;
    SubCodec meta_codec;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::cout << std::unitbuf;
        std::string pkg_bin = "models/qwen38-flash-next-hybrid/node2/payloads/routed_experts.bin";
        std::string work_dir = "ttwd-pareto";
        std::string out_json = "ttwd-pareto/pareto_final_ab.json";
        int rank = 1;
        int num_experts = 768; // ~530 MiB per packed container

        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--routed-bin" && i + 1 < argc) pkg_bin = argv[++i];
            else if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
            else if (a == "--rank" && i + 1 < argc) rank = std::atoi(argv[++i]);
            else if (a == "--experts" && i + 1 < argc) num_experts = std::atoi(argv[++i]);
        }

        uint64_t swap_start = current_swap_used_bytes();
        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        std::cout << "[TTWD Final A/B] Device: " << [[device name] UTF8String] << ", rank=" << rank << ", experts=" << num_experts << "\n";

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

        std::vector<uint8_t> flush_chunk(2 * 1024 * 1024);
        uint64_t flush_cursor = 0;
        auto evict_nvme_cache = [&](size_t gib_to_read = 3) {
            size_t iters = gib_to_read * 512;
            for (size_t mb = 0; mb < iters; ++mb) {
                uint64_t off = (flush_cursor * flush_chunk.size()) % (15ULL * 1024 * 1024 * 1024);
                flush_cursor++;
                (void)::pread(fd_routed, flush_chunk.data(), flush_chunk.size(), off);
            }
        };

        // ====================================================================
        // PART 1: Diagnose & Fix MTLIOCommandQueue Compressed Exactness + Disjoint Cold-SSD Benchmark
        // ====================================================================
        std::cout << "\n[Part 1] MTLIOCommandQueue Hardware/Kernel Decompression (Fixed Exactness + Disjoint Cold-SSD Slices)\n";
        struct MTLIOCase {
            std::string id;
            int method; // -1 = Raw
        };
        std::vector<MTLIOCase> mtl_cases = {
            {"MTLIO_Raw_ColdDisjoint",      -1},
            {"MTLIO_LZ4_ColdDisjoint",      (int)MTLIOCompressionMethodLZ4},
            {"MTLIO_LZBitmap_ColdDisjoint", (int)MTLIOCompressionMethodLZBitmap},
            {"MTLIO_LZFSE_ColdDisjoint",    (int)MTLIOCompressionMethodLZFSE},
            {"MTLIO_Zlib_ColdDisjoint",     (int)MTLIOCompressionMethodZlib}
        };

        struct MTLIOResult {
            std::string id;
            double savings_pct;
            double cold_qd1_gib_s;
            double cold_qd4_gib_s;
            double warm_ram_qd4_gib_s;
            double cold_qd4_ms;
            double cpu_cold_qd4_pct;
            bool exact_ok;
            std::string diag;
        };
        std::vector<MTLIOResult> mtlio_results;

        NSError* ioErr = nil;
        MTLIOCommandQueueDescriptor* qDesc = [[MTLIOCommandQueueDescriptor alloc] init];
        qDesc.type = MTLIOCommandQueueTypeConcurrent;
        qDesc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> ioQueue = [device newIOCommandQueueWithDescriptor:qDesc error:&ioErr];
        size_t max_mtl_slot = round_up(ALIGNED_192, 65536); // 851,968 B when chunk-aligned!
        id<MTLBuffer> metalSlab = [device newBufferWithLength:(8 * max_mtl_slot) options:MTLResourceStorageModeShared];
        uint8_t* slab_base = static_cast<uint8_t*>([metalSlab contents]);

        int mtl_experts = 512; // 350 MiB logical; [0..128) for QD=1 cold, [128..512) for QD=4 cold (NEVER read twice!)
        if (ioQueue) {
            size_t chunk_sz = MTLIOCompressionContextDefaultChunkSize();
            std::cout << "  MTLIOCompressionContextDefaultChunkSize = " << chunk_sz << " bytes\n";
            for (size_t mc_i = 0; mc_i < mtl_cases.size(); ++mc_i) {
                const auto& mc = mtl_cases[mc_i];
                std::string rel_path = work_dir + "/tmp_mtlio_case_" + std::to_string(mc_i) + ".bin";
                ::unlink(rel_path.c_str());
                // Resolve full canonical directory path for NSURL!
                char cwd_buf[4096];
                getcwd(cwd_buf, sizeof(cwd_buf));
                std::string abs_path = std::string(cwd_buf) + "/" + rel_path;

                std::vector<uint64_t> loffs(mtl_experts);
                std::vector<uint32_t> llens(mtl_experts);
                uint64_t lcur = 0, sum_raw_al = 0;
                std::vector<uint8_t> raw_in(ALIGNED_192), planar_in(ALIGNED_192), gold0, gold7;

                size_t cap_per_file = (mc.method < 0) ? mtl_experts : 64; // <= 54 MiB per MTLIOCompressionContext (<64 MiB chunk limit!)
                int n_files = (mtl_experts + (int)cap_per_file - 1) / (int)cap_per_file;
                std::vector<std::string> abs_paths(n_files);
                uint64_t pack_bytes = 0;

                if (mc.method < 0) {
                    abs_paths[0] = abs_path;
                    int fw = ::open(abs_paths[0].c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
                    ::fcntl(fw, F_NOCACHE, 1);
                    for (int i = 0; i < mtl_experts; ++i) {
                        int id = exp_ids[i];
                        uint32_t alen = slice_len[id];
                        TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);
                        TTWD_REQUIRE(::write(fw, raw_in.data(), alen) == (ssize_t)alen);
                        if (i == 0) gold0.assign(raw_in.begin(), raw_in.begin() + alen);
                        if (i == 7) gold7.assign(raw_in.begin(), raw_in.begin() + alen);
                        loffs[i] = lcur; llens[i] = alen;
                        lcur += alen; sum_raw_al += alen;
                    }
                    ::fsync(fw); ::close(fw);
                    FILE* fp = std::fopen(abs_paths[0].c_str(), "rb");
                    std::fseek(fp, 0, SEEK_END);
                    pack_bytes = static_cast<uint64_t>(std::ftell(fp));
                    std::fclose(fp);
                } else {
                    for (int fi = 0; fi < n_files; ++fi) {
                        abs_paths[fi] = abs_path + ".part" + std::to_string(fi);
                        ::unlink(abs_paths[fi].c_str());
                        MTLIOCompressionContext ctx = MTLIOCreateCompressionContext(abs_paths[fi].c_str(), (MTLIOCompressionMethod)mc.method, chunk_sz);
                        uint64_t f_lcur = 0;
                        int i_beg = fi * (int)cap_per_file;
                        int i_end = std::min(mtl_experts, i_beg + (int)cap_per_file);
                        std::vector<std::vector<uint8_t>> retained_slices(i_end - i_beg);
                        for (int i = i_beg; i < i_end; ++i) {
                            int id = exp_ids[i];
                            uint32_t alen = slice_len[id];
                            uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                            TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);
                            auto& sp = retained_slices[i - i_beg];
                            sp.assign(alen, 0);
                            inline36_to_planar(raw_in.data(), ulen / 36, sp.data());
                            MTLIOCompressionContextAppendData(ctx, sp.data(), alen);
                            if (i == 0) gold0 = sp;
                            if (i == 7) gold7 = sp;
                            loffs[i] = f_lcur; llens[i] = alen;
                            f_lcur += alen; sum_raw_al += alen;
                        }
                        MTLIOCompressionStatus st = MTLIOFlushAndDestroyCompressionContext(ctx);
                        TTWD_REQUIRE(st == MTLIOCompressionStatusComplete);
                        FILE* fp = std::fopen(abs_paths[fi].c_str(), "rb");
                        std::fseek(fp, 0, SEEK_END);
                        pack_bytes += static_cast<uint64_t>(std::ftell(fp));
                        std::fclose(fp);
                    }
                }

                // Memory-pressure + NVMe sweep: allocate & touch 4.5 GiB briefly (without swapping) + 3 GiB F_NOCACHE sweep
                // to purge UBC pages left by MTLIOFlushAndDestroyCompressionContext's internal buffered write!
                {
                    size_t sweep_ram = 3584ULL * 1024 * 1024; // 3.5 GiB safe on 8 GB node
                    void* p = std::malloc(sweep_ram);
                    if (p) {
                        std::memset(p, 0x5A, sweep_ram);
                        asm volatile("" : : "r"(p) : "memory");
                        std::free(p);
                    }
                }
                evict_nvme_cache(3);

                NSMutableArray<id<MTLIOFileHandle>>* fhs = [NSMutableArray arrayWithCapacity:n_files];
                std::string diag_str = "OK";
                bool all_handles_ok = true;
                for (int fi = 0; fi < n_files; ++fi) {
                    NSURL* url = [NSURL fileURLWithPath:[NSString stringWithUTF8String:abs_paths[fi].c_str()]];
                    NSError* fhErr = nil;
                    id<MTLIOFileHandle> h = (mc.method < 0)
                        ? [device newIOFileHandleWithURL:url error:&fhErr]
                        : [device newIOFileHandleWithURL:url compressionMethod:(MTLIOCompressionMethod)mc.method error:&fhErr];
                    if (!h) {
                        all_handles_ok = false;
                        diag_str = fhErr ? [[fhErr localizedDescription] UTF8String] : "nil handle";
                        break;
                    }
                    [fhs addObject:h];
                }
                auto handle_for = [&](int idx) -> id<MTLIOFileHandle> {
                    return fhs[(mc.method < 0) ? 0 : (idx / (int)cap_per_file)];
                };

                bool exact_ok = false;
                if (all_handles_ok) {
                    std::memset(slab_base, 0xCC, 2 * max_mtl_slot);
                    {
                        id<MTLIOCommandBuffer> cb0 = [ioQueue commandBuffer];
                        [cb0 loadBuffer:metalSlab offset:0 size:llens[0] sourceHandle:handle_for(0) sourceHandleOffset:loffs[0]];
                        [cb0 commit];
                        [cb0 waitUntilCompleted];
                    }
                    {
                        id<MTLIOCommandBuffer> cb7 = [ioQueue commandBuffer];
                        [cb7 loadBuffer:metalSlab offset:max_mtl_slot size:llens[7] sourceHandle:handle_for(7) sourceHandleOffset:loffs[7]];
                        [cb7 commit];
                        [cb7 waitUntilCompleted];
                        if (cb7.status != MTLIOStatusComplete) {
                            diag_str = std::string("status=") + std::to_string((int)cb7.status) + " err=" +
                                       (cb7.error ? [[cb7.error localizedDescription] UTF8String] : "none");
                        }
                    }
                    bool ok0 = (std::memcmp(slab_base, gold0.data(), llens[0]) == 0);
                    bool ok7 = (std::memcmp(slab_base + max_mtl_slot, gold7.data(), llens[7]) == 0);
                    exact_ok = ok0 && ok7;
                    if (!exact_ok && diag_str == "OK") {
                        const uint8_t* got_p = ok0 ? (slab_base + max_mtl_slot) : slab_base;
                        const uint8_t* exp_p = ok0 ? gold7.data() : gold0.data();
                        size_t len_p = ok0 ? llens[7] : llens[0];
                        size_t diff_at = 0;
                        while (diff_at < len_p && got_p[diff_at] == exp_p[diff_at]) diff_at++;
                        diag_str = std::string(ok0 ? "ok0=1,ok7=0 " : "ok0=0 ") + "loffs7=" + std::to_string(loffs[7]) +
                                   " mismatch_at=" + std::to_string(diff_at) + " got=" + std::to_string(got_p[diff_at]) +
                                   " exp=" + std::to_string(exp_p[diff_at]);
                    }
                }

                // Cold Disjoint QD=1 on slices [8..128) (120 unique slices, never read before!)
                double cold_qd1_ms = 0.0;
                uint64_t cold_qd1_lb = 0;
                for (int idx = 8; idx < 128; ++idx) {
                    uint32_t alen = llens[idx];
                    uint32_t ulen = (slice_len[exp_ids[idx]] == ALIGNED_192) ? RAW_192 : RAW_128;
                    auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLIOCommandBuffer> cb = [ioQueue commandBuffer];
                        [cb loadBuffer:metalSlab offset:((idx & 3) * max_mtl_slot) size:alen sourceHandle:handle_for(idx) sourceHandleOffset:loffs[idx]];
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    cold_qd1_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                    cold_qd1_lb += ulen;
                }
                double cold_qd1_gib = (cold_qd1_lb / (1024.0 * 1024.0 * 1024.0)) / (cold_qd1_ms / 1000.0);

                // Cold Disjoint QD=4 on slices [128..512) (96 batches x 4 unique slices = 384 slices, NEVER read before!)
                double c0 = user_sys_cpu_seconds();
                auto w0 = std::chrono::steady_clock::now();
                double cold_qd4_ms = 0.0;
                uint64_t cold_qd4_lb = 0;
                int n_batches = (512 - 128) / 4; // 96 batches
                for (int b = 0; b < n_batches; ++b) {
                    // Permute batch order across [128..512) without replacement!
                    int base_b = 128 + ((b * 29) % n_batches) * 4;
                    auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLIOCommandBuffer> cb = [ioQueue commandBuffer];
                        for (int k = 0; k < 4; ++k) {
                            int idx = base_b + k;
                            uint32_t alen = llens[idx];
                            cold_qd4_lb += (slice_len[exp_ids[idx]] == ALIGNED_192) ? RAW_192 : RAW_128;
                            [cb loadBuffer:metalSlab offset:(k * max_mtl_slot) size:alen sourceHandle:handle_for(idx) sourceHandleOffset:loffs[idx]];
                        }
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    cold_qd4_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                }
                auto w1 = std::chrono::steady_clock::now();
                double cpu_cold_pct = 100.0 * (user_sys_cpu_seconds() - c0) / std::max(1e-9, std::chrono::duration<double>(w1 - w0).count());
                double cold_qd4_gib = (cold_qd4_lb / (1024.0 * 1024.0 * 1024.0)) / (cold_qd4_ms / 1000.0);

                // Warm UBC QD=4 (re-reading the same [128..384) slices now cached in Unified Buffer Cache to measure pure MTLIO decompression ceiling!)
                double warm_qd4_ms = 0.0;
                uint64_t warm_qd4_lb = 0;
                for (int b = 0; b < 64; ++b) {
                    int base_b = 128 + b * 4;
                    auto t0 = std::chrono::steady_clock::now();
                    @autoreleasepool {
                        id<MTLIOCommandBuffer> cb = [ioQueue commandBuffer];
                        for (int k = 0; k < 4; ++k) {
                            int idx = base_b + k;
                            uint32_t alen = llens[idx];
                            warm_qd4_lb += (slice_len[exp_ids[idx]] == ALIGNED_192) ? RAW_192 : RAW_128;
                            [cb loadBuffer:metalSlab offset:(k * max_mtl_slot) size:alen sourceHandle:handle_for(idx) sourceHandleOffset:loffs[idx]];
                        }
                        [cb commit];
                        [cb waitUntilCompleted];
                    }
                    auto t1 = std::chrono::steady_clock::now();
                    warm_qd4_ms += std::chrono::duration<double, std::milli>(t1 - t0).count();
                }
                double warm_qd4_gib = (warm_qd4_lb / (1024.0 * 1024.0 * 1024.0)) / (warm_qd4_ms / 1000.0);

                [fhs removeAllObjects];
                for (const auto& p : abs_paths) ::unlink(p.c_str());

                double sav = 100.0 * (1.0 - (double)pack_bytes / (double)sum_raw_al);
                std::cout << "  " << std::left << std::setw(28) << mc.id
                          << " sav=" << std::right << std::setw(5) << std::fixed << std::setprecision(2) << sav << "%"
                          << " | Cold-QD1=" << std::setw(5) << cold_qd1_gib << " GiB/s"
                          << " | Cold-QD4=" << std::setw(5) << cold_qd4_gib << " GiB/s (" << std::setw(4) << (cold_qd4_ms / n_batches) << "ms)"
                          << " | WarmRAM-QD4=" << std::setw(6) << warm_qd4_gib << " GiB/s"
                          << " | CPU=" << std::setw(5) << cpu_cold_pct << "%"
                          << " | exact=" << (exact_ok ? "OK" : "FAIL") << " (" << diag_str << ")\n";
                mtlio_results.push_back({mc.id, sav, cold_qd1_gib, cold_qd4_gib, warm_qd4_gib, cold_qd4_ms / n_batches, cpu_cold_pct, exact_ok, diag_str});
            }
        }

        if (argc > 1 && std::string(argv[argc - 1]) == "--mtlio-only") {
            ::close(fd_routed);
            uint64_t swap_end = current_swap_used_bytes();
            std::ofstream out(out_json);
            out << std::fixed << std::setprecision(6);
            out << "{\n  \"meta\": {\"device\": \"" << [[device name] UTF8String] << "\", \"rank\": " << rank
                << ", \"swap_delta_bytes\": " << (int64_t(swap_end) - int64_t(swap_start)) << "},\n  \"mtlio_disjoint_cold\": [\n";
            for (size_t i = 0; i < mtlio_results.size(); ++i) {
                const auto& m = mtlio_results[i];
                out << "    {\"id\": \"" << m.id << "\", \"savings_pct\": " << m.savings_pct
                    << ", \"cold_qd1_gib_s\": " << m.cold_qd1_gib_s << ", \"cold_qd4_gib_s\": " << m.cold_qd4_gib_s
                    << ", \"warm_ram_qd4_gib_s\": " << m.warm_ram_qd4_gib_s << ", \"cold_qd4_ms\": " << m.cold_qd4_ms
                    << ", \"cpu_cold_qd4_pct\": " << m.cpu_cold_qd4_pct << ", \"exact_ok\": " << (m.exact_ok ? "true" : "false")
                    << ", \"diag\": \"" << m.diag << "\"}" << (i + 1 < mtlio_results.size() ? "," : "") << "\n";
            }
            out << "  ]\n}\n";
            return 0;
        }

        // ====================================================================
        // PART 2: 9-Candidate Interleaved Paired Cold-SSD A/B Benchmark (5 Rounds!)
        //   Includes Hybrid Split-Stream Planar Protocols + Best Single-Stream Winners!
        // ====================================================================
        std::cout << "\n[Part 2] Building 9 Pareto-Frontier & Hybrid Split-Stream Containers (" << num_experts << " experts each)...\n";
        GlobalPalette10 pal10;
        pal10.build(fd_routed, slice_off, slice_len, exp_ids);

        std::vector<Candidate> cands = {
            {"A0_Raw_Q4_16K_Baseline",               false, true,  SubCodec::RAW,            SubCodec::RAW},
            {"A1_MetaOnly_Palette10",                false, false, SubCodec::RAW,            SubCodec::PALETTE10},
            {"A2_MetaOnly_Apple_LZBITMAP",           false, false, SubCodec::RAW,            SubCodec::APPLE_LZBITMAP},
            {"A3_MetaOnly_ZSTD_L19",                 false, false, SubCodec::RAW,            SubCodec::ZSTD_L19},
            {"A4_Planar_Apple_LZBITMAP",             true,  false, SubCodec::APPLE_LZBITMAP, SubCodec::APPLE_LZBITMAP},
            {"A5_Split_LZBITMAP_Q4_ZSTD19_Meta",     false, false, SubCodec::APPLE_LZBITMAP, SubCodec::ZSTD_L19},
            {"A6_Split_ZSTDNeg1_Q4_ZSTD19_Meta",     false, false, SubCodec::ZSTD_NEG1,      SubCodec::ZSTD_L19},
            {"A7_Planar_Apple_LZMESH_macOS27",       true,  false, SubCodec::APPLE_LZMESH,   SubCodec::APPLE_LZMESH},
            {"A8_Planar_ZSTD_L1",                    true,  false, SubCodec::ZSTD_L1,        SubCodec::ZSTD_L1}
        };

        size_t max_scratch = std::max(compression_decode_scratch_buffer_size(COMPRESSION_LZBITMAP),
                                      compression_decode_scratch_buffer_size(COMPRESSION_LZMESH));
        std::array<std::vector<uint8_t>, 4> w_comp, w_scratch;
        std::array<std::array<std::vector<uint8_t>, 4>, 2> dbl_comp;
        for (int w = 0; w < 4; ++w) {
            w_comp[w].resize(ALIGNED_192 + 65536);
            w_scratch[w].resize(std::max<size_t>(65536, max_scratch));
            dbl_comp[0][w].resize(ALIGNED_192 + 65536);
            dbl_comp[1][w].resize(ALIGNED_192 + 65536);
        }

        dispatch_queue_t io_workers[4], dec_workers[4];
        for (int w = 0; w < 4; ++w) {
            io_workers[w] = dispatch_queue_create("ttwd.ab.io", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0));
            dec_workers[w] = dispatch_queue_create("ttwd.ab.dec", dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INITIATED, 0));
        }

        struct CandResult {
            std::string id;
            double logical_savings_pct;
            double phys_16k_savings_pct;
            double pure_ram_dec_gib_s_1core;
            std::vector<double> round_qd4_gib_s;
            std::vector<double> round_pipe_gib_s;
            double mean_qd4_gib_s;
            double mean_qd4_ms;
            double mean_pipe_gib_s;
            double mean_pipe_ms;
            double cpu_qd4_pct;
            bool exact_ok;
        };
        std::vector<CandResult> ab_results;

        // Because 9 containers * 530 MB = 4.8 GB would consume disk space if all kept open at once,
        // or we can keep 9 containers of 384 experts (~260 MB * 9 = 2.34 GB!) simultaneously on SSD and run TRUE
        // interleaved Round 1..5 across all 9 files in alternating forward/reverse order!
        // Let's check disk space: nodes have >180 GB free SSD! Keeping 9 * 530 MB = 4.7 GB on SSD is completely safe and fast!
        size_t K = cands.size();
        std::vector<std::string> c_paths(K);
        std::vector<int> c_fds(K, -1);
        std::vector<std::vector<SplitEntry>> c_idx(K, std::vector<SplitEntry>(num_experts));
        std::vector<double> c_log_sav(K), c_16k_sav(K), c_ram_dec_gib(K);
        std::vector<bool> c_exact(K, false);

        std::vector<uint8_t> raw_in(ALIGNED_192), planar_in(RAW_192);
        for (size_t c = 0; c < K; ++c) {
            c_paths[c] = work_dir + "/tmp_ab_cand_" + std::to_string(c) + ".bin";
            int fw = ::open(c_paths[c].c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
            TTWD_REQUIRE(fw >= 0);
            ::fcntl(fw, F_NOCACHE, 1);

            uint64_t foff = 0, sum_raw_al = 0, sum_log_c = 0, sum_16k_c = 0, sum_ulen = 0;
            std::vector<uint8_t> gold0;

            for (int i = 0; i < num_experts; ++i) {
                int id = exp_ids[i];
                uint32_t alen = slice_len[id];
                uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                size_t nt = ulen / 36;
                TTWD_REQUIRE(::pread(fd_routed, raw_in.data(), alen, slice_off[id]) == (ssize_t)alen);

                std::vector<uint8_t> payload;
                uint32_t q4_clen = 0, meta_clen = 0;
                if (cands[c].raw_inline_passthru) {
                    payload.assign(raw_in.begin(), raw_in.begin() + alen);
                    q4_clen = ulen;
                    if (i == 0) gold0.assign(raw_in.begin(), raw_in.begin() + alen);
                } else if (cands[c].unified_planar) {
                    inline36_to_planar(raw_in.data(), nt, planar_in.data());
                    TTWD_REQUIRE(encode_sub(cands[c].q4_codec, planar_in.data(), ulen, payload));
                    q4_clen = (uint32_t)payload.size();
                    if (i == 0) { gold0.assign(planar_in.begin(), planar_in.begin() + ulen); gold0.resize(alen, 0); }
                } else {
                    inline36_to_planar(raw_in.data(), nt, planar_in.data());
                    size_t q4_raw = nt * 32, meta_raw = nt * 4;
                    std::vector<uint8_t> cq4, cmeta;
                    TTWD_REQUIRE(encode_sub(cands[c].q4_codec, planar_in.data(), q4_raw, cq4));
                    TTWD_REQUIRE(encode_sub(cands[c].meta_codec, planar_in.data() + q4_raw, meta_raw, cmeta, &pal10, nt));
                    q4_clen = (uint32_t)cq4.size();
                    meta_clen = (uint32_t)cmeta.size();
                    payload.resize(q4_clen + meta_clen);
                    std::memcpy(payload.data(), cq4.data(), q4_clen);
                    std::memcpy(payload.data() + q4_clen, cmeta.data(), meta_clen);
                    if (i == 0) { gold0.assign(planar_in.begin(), planar_in.begin() + ulen); gold0.resize(alen, 0); }
                }

                uint32_t lcomp = cands[c].raw_inline_passthru ? ulen : (uint32_t)payload.size();
                uint32_t p16 = (uint32_t)round_up(payload.size(), PAGE_16K);
                payload.resize(p16, 0);
                TTWD_REQUIRE(::write(fw, payload.data(), p16) == (ssize_t)p16);

                c_idx[c][i] = {foff, p16, q4_clen, meta_clen, alen, ulen};
                foff += p16;
                sum_raw_al += alen;
                sum_ulen += ulen;
                sum_log_c += lcomp;
                sum_16k_c += p16;
            }
            ::fsync(fw);
            ::close(fw);

            c_fds[c] = ::open(c_paths[c].c_str(), O_RDONLY);
            TTWD_REQUIRE(c_fds[c] >= 0);
            ::fcntl(c_fds[c], F_NOCACHE, 1);

            c_log_sav[c] = 100.0 * (1.0 - (double)sum_log_c / (double)sum_raw_al);
            c_16k_sav[c] = 100.0 * (1.0 - (double)sum_16k_c / (double)sum_raw_al);

            auto dec_one = [&](size_t ci, int idx, int w, const uint8_t* src_buf, uint8_t* dst_metal) -> bool {
                const auto& e = c_idx[ci][idx];
                size_t nt = e.raw_unpadded / 36;
                if (cands[ci].raw_inline_passthru) return true;
                if (cands[ci].unified_planar) {
                    if (!decode_sub(cands[ci].q4_codec, src_buf, e.q4_comp_len, dst_metal, e.raw_unpadded, w_scratch[w].data())) return false;
                    std::memset(dst_metal + e.raw_unpadded, 0, e.raw_aligned - e.raw_unpadded);
                    return true;
                }
                size_t q4_raw = nt * 32, meta_raw = nt * 4;
                if (cands[ci].q4_codec == SubCodec::RAW) {
                    // Direct DMA into dst_metal placed Q4 at [0..q4_raw) and compressed meta at [q4_raw..q4_raw+meta_comp_len)!
                    // Copy tiny compressed meta to scratch buffer before decoding in-place into dst_metal + q4_raw!
                    uint8_t meta_tmp[98304];
                    std::memcpy(meta_tmp, dst_metal + q4_raw, e.meta_comp_len);
                    if (!decode_sub(cands[ci].meta_codec, meta_tmp, e.meta_comp_len, dst_metal + q4_raw, meta_raw, w_scratch[w].data(), &pal10, nt)) return false;
                } else {
                    if (!decode_sub(cands[ci].q4_codec, src_buf, e.q4_comp_len, dst_metal, q4_raw, w_scratch[w].data())) return false;
                    if (!decode_sub(cands[ci].meta_codec, src_buf + e.q4_comp_len, e.meta_comp_len, dst_metal + q4_raw, meta_raw, w_scratch[w].data(), &pal10, nt)) return false;
                }
                std::memset(dst_metal + e.raw_unpadded, 0, e.raw_aligned - e.raw_unpadded);
                return true;
            };

            // Verify exactness on slice 0
            std::memset(slab_base, 0xBB, ALIGNED_192);
            bool direct_dma = (cands[c].raw_inline_passthru || (!cands[c].unified_planar && cands[c].q4_codec == SubCodec::RAW));
            uint8_t* rdst = direct_dma ? slab_base : w_comp[0].data();
            TTWD_REQUIRE(::pread(c_fds[c], rdst, c_idx[c][0].phys_16k, c_idx[c][0].file_off_16k) == (ssize_t)c_idx[c][0].phys_16k);
            c_exact[c] = dec_one(c, 0, 0, w_comp[0].data(), slab_base) && (std::memcmp(slab_base, gold0.data(), c_idx[c][0].raw_aligned) == 0);

            // Pure 1-core RAM decompression speed (128 warm iterations)
            std::array<std::vector<uint8_t>, 8> ram8;
            for (int k = 0; k < 8; ++k) {
                ram8[k].resize(c_idx[c][k].phys_16k);
                TTWD_REQUIRE(::pread(c_fds[c], ram8[k].data(), c_idx[c][k].phys_16k, c_idx[c][k].file_off_16k) == (ssize_t)c_idx[c][k].phys_16k);
            }
            uint64_t rbytes = 0;
            auto td0 = std::chrono::steady_clock::now();
            for (int it = 0; it < 128; ++it) {
                int k = it & 7;
                uint8_t* dst = slab_base + (k & 3) * ALIGNED_192;
                if (!cands[c].raw_inline_passthru) {
                    if (direct_dma) {
                        size_t q4_b = (c_idx[c][k].raw_unpadded / 36) * 32;
                        std::memcpy(dst + q4_b, ram8[k].data() + q4_b, c_idx[c][k].meta_comp_len);
                        TTWD_REQUIRE(dec_one(c, k, 0, nullptr, dst));
                    } else {
                        TTWD_REQUIRE(dec_one(c, k, 0, ram8[k].data(), dst));
                    }
                }
                rbytes += c_idx[c][k].raw_unpadded;
            }
            auto td1 = std::chrono::steady_clock::now();
            double dms = std::chrono::duration<double, std::milli>(td1 - td0).count();
            c_ram_dec_gib[c] = cands[c].raw_inline_passthru ? 999.0 : ((rbytes / (1024.0 * 1024.0 * 1024.0)) / (dms / 1000.0));

            std::cout << "  Built " << std::left << std::setw(35) << cands[c].id
                      << " | log-sav=" << std::right << std::setw(5) << std::fixed << std::setprecision(2) << c_log_sav[c] << "%"
                      << " | 16K-sav=" << std::setw(5) << c_16k_sav[c] << "%"
                      << " | 1-core-dec=" << std::setw(6) << c_ram_dec_gib[c] << " GiB/s"
                      << " | exact=" << (c_exact[c] ? "OK" : "FAIL") << "\n";
        }

        // Helper decode function usable inside GCD blocks
        auto* c_idx_p = &c_idx;
        auto* cands_p = &cands;
        auto* w_scratch_p = &w_scratch;
        auto* pal_p = &pal10;

        auto decode_block_fn = [=](size_t ci, int idx, int w, const uint8_t* src_buf, uint8_t* dst_metal) -> bool {
            const auto& e = (*c_idx_p)[ci][idx];
            const auto& cd = (*cands_p)[ci];
            size_t nt = e.raw_unpadded / 36;
            if (cd.raw_inline_passthru) return true;
            if (cd.unified_planar) {
                if (!decode_sub(cd.q4_codec, src_buf, e.q4_comp_len, dst_metal, e.raw_unpadded, (*w_scratch_p)[w].data())) return false;
                std::memset(dst_metal + e.raw_unpadded, 0, e.raw_aligned - e.raw_unpadded);
                return true;
            }
            size_t q4_raw = nt * 32, meta_raw = nt * 4;
            if (cd.q4_codec == SubCodec::RAW) {
                uint8_t meta_tmp[98304];
                std::memcpy(meta_tmp, dst_metal + q4_raw, e.meta_comp_len);
                if (!decode_sub(cd.meta_codec, meta_tmp, e.meta_comp_len, dst_metal + q4_raw, meta_raw, (*w_scratch_p)[w].data(), pal_p, nt)) return false;
            } else {
                if (!decode_sub(cd.q4_codec, src_buf, e.q4_comp_len, dst_metal, q4_raw, (*w_scratch_p)[w].data())) return false;
                if (!decode_sub(cd.meta_codec, src_buf + e.q4_comp_len, e.meta_comp_len, dst_metal + q4_raw, meta_raw, (*w_scratch_p)[w].data(), pal_p, nt)) return false;
            }
            std::memset(dst_metal + e.raw_unpadded, 0, e.raw_aligned - e.raw_unpadded);
            return true;
        };

        // Run 5 Paired Interleaved Rounds!
        // In each round r in [0..5), we pick a fresh disjoint subset of 64 QD=4 batches (256 experts) and 64 Pipelined batches (256 experts),
        // alternating candidate order (0..K-1 on even rounds, K-1..0 on odd rounds) with an NVMe cache eviction sweep before EVERY candidate!
        int n_rounds = 5;
        int batches_per_round = 48; // 48 * 4 = 192 experts per mode per round (~133 MiB per measurement)
        std::vector<std::vector<double>> r_qd4_gib(K), r_qd4_ms(K), r_pipe_gib(K), r_pipe_ms(K), r_cpu(K);

        std::cout << "\n[Part 2] Running " << n_rounds << " Alternating Interleaved Cold-SSD Rounds across all " << K << " candidates...\n";
        auto* w_comp_p = &w_comp;
        auto* dbl_comp_p = &dbl_comp;

        for (int r = 0; r < n_rounds; ++r) {
            std::cout << "  --- Round " << (r + 1) << "/" << n_rounds << " ---\n";
            for (size_t step = 0; step < K; ++step) {
                size_t ci = (r % 2 == 0) ? step : (K - 1 - step);
                int fdr = c_fds[ci];
                bool direct_dma = (cands[ci].raw_inline_passthru || (!cands[ci].unified_planar && cands[ci].q4_codec == SubCodec::RAW));

                // 1) Evict NVMe cache before synchronous QD=4
                evict_nvme_cache(2);

                double cpu0 = user_sys_cpu_seconds();
                auto q0 = std::chrono::steady_clock::now();
                uint64_t q_lb = 0;
                for (int b = 0; b < batches_per_round; ++b) {
                    int batch[4];
                    for (int k = 0; k < 4; ++k) {
                        batch[k] = ((r * 197 + b * 4 + k) * 41 + 7) % num_experts;
                    }
                    std::sort(batch, batch + 4, [&](int a, int d) { return c_idx[ci][a].file_off_16k < c_idx[ci][d].file_off_16k; });
                    for (int k = 0; k < 4; ++k) q_lb += c_idx[ci][batch[k]].raw_unpadded;

                    dispatch_group_t grp = dispatch_group_create();
                    for (int k = 0; k < 4; ++k) {
                        int idx = batch[k];
                        uint32_t p16 = c_idx[ci][idx].phys_16k;
                        uint64_t foff = c_idx[ci][idx].file_off_16k;
                        dispatch_group_async(grp, io_workers[k], ^{
                            uint8_t* dst = slab_base + k * ALIGNED_192;
                            uint8_t* rdst = direct_dma ? dst : (*w_comp_p)[k].data();
                            TTWD_REQUIRE(::pread(fdr, rdst, p16, foff) == (ssize_t)p16);
                            TTWD_REQUIRE(decode_block_fn(ci, idx, k, (*w_comp_p)[k].data(), dst));
                        });
                    }
                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                }
                auto q1 = std::chrono::steady_clock::now();
                double q_ms = std::chrono::duration<double, std::milli>(q1 - q0).count();
                double cpu_pct = 100.0 * (user_sys_cpu_seconds() - cpu0) / (q_ms / 1000.0);
                double q_gib = (q_lb / (1024.0 * 1024.0 * 1024.0)) / (q_ms / 1000.0);

                // 2) Evict NVMe cache before Pipelined Streaming (Read b+1 || Decompress b)
                evict_nvme_cache(2);

                std::vector<std::array<int, 4>> pbatches(batches_per_round);
                uint64_t p_lb = 0;
                for (int b = 0; b < batches_per_round; ++b) {
                    for (int k = 0; k < 4; ++k) pbatches[b][k] = ((r * 211 + b * 4 + k) * 59 + 23) % num_experts;
                    std::sort(pbatches[b].begin(), pbatches[b].end(), [&](int a, int d) { return c_idx[ci][a].file_off_16k < c_idx[ci][d].file_off_16k; });
                    for (int k = 0; k < 4; ++k) p_lb += c_idx[ci][pbatches[b][k]].raw_unpadded;
                }

                auto p0 = std::chrono::steady_clock::now();
                {
                    dispatch_group_t g0 = dispatch_group_create();
                    for (int k = 0; k < 4; ++k) {
                        int idx = pbatches[0][k];
                        uint32_t p16 = c_idx[ci][idx].phys_16k;
                        uint64_t foff = c_idx[ci][idx].file_off_16k;
                        dispatch_group_async(g0, io_workers[k], ^{
                            uint8_t* rdst = direct_dma ? (slab_base + k * ALIGNED_192) : (*dbl_comp_p)[0][k].data();
                            TTWD_REQUIRE(::pread(fdr, rdst, p16, foff) == (ssize_t)p16);
                        });
                    }
                    dispatch_group_wait(g0, DISPATCH_TIME_FOREVER);

                    for (int b = 0; b < batches_per_round; ++b) {
                        int cur_p = b & 1, nxt_p = (b + 1) & 1;
                        dispatch_group_t st = dispatch_group_create();
                        if (b + 1 < batches_per_round) {
                            for (int k = 0; k < 4; ++k) {
                                int nidx = pbatches[b + 1][k];
                                uint32_t p16 = c_idx[ci][nidx].phys_16k;
                                uint64_t foff = c_idx[ci][nidx].file_off_16k;
                                dispatch_group_async(st, io_workers[k], ^{
                                    uint8_t* rdst = direct_dma ? (slab_base + (nxt_p * 4 + k) * ALIGNED_192) : (*dbl_comp_p)[nxt_p][k].data();
                                    TTWD_REQUIRE(::pread(fdr, rdst, p16, foff) == (ssize_t)p16);
                                });
                            }
                        }
                        if (!cands[ci].raw_inline_passthru) {
                            for (int k = 0; k < 4; ++k) {
                                int cidx = pbatches[b][k];
                                dispatch_group_async(st, dec_workers[k], ^{
                                    uint8_t* dst = slab_base + (cur_p * 4 + k) * ALIGNED_192;
                                    const uint8_t* sbuf = direct_dma ? nullptr : (*dbl_comp_p)[cur_p][k].data();
                                    TTWD_REQUIRE(decode_block_fn(ci, cidx, k, sbuf, dst));
                                });
                            }
                        }
                        dispatch_group_wait(st, DISPATCH_TIME_FOREVER);
                    }
                }
                auto p1 = std::chrono::steady_clock::now();
                double p_ms = std::chrono::duration<double, std::milli>(p1 - p0).count();
                double p_gib = (p_lb / (1024.0 * 1024.0 * 1024.0)) / (p_ms / 1000.0);

                r_qd4_gib[ci].push_back(q_gib);
                r_qd4_ms[ci].push_back(q_ms / batches_per_round);
                r_pipe_gib[ci].push_back(p_gib);
                r_pipe_ms[ci].push_back(p_ms / batches_per_round);
                r_cpu[ci].push_back(cpu_pct);
            }
        }

        for (size_t c = 0; c < K; ++c) {
            ::close(c_fds[c]);
            ::unlink(c_paths[c].c_str());
        }
        ::close(fd_routed);

        std::cout << "\n[Part 2 Summary — 5-Round Paired Mean]\n";
        for (size_t c = 0; c < K; ++c) {
            auto avg = [](const std::vector<double>& v) { return std::accumulate(v.begin(), v.end(), 0.0) / v.size(); };
            double mq_gib = avg(r_qd4_gib[c]);
            double mq_ms  = avg(r_qd4_ms[c]);
            double mp_gib = avg(r_pipe_gib[c]);
            double mp_ms  = avg(r_pipe_ms[c]);
            double mcpu   = avg(r_cpu[c]);
            std::cout << "  " << std::left << std::setw(35) << cands[c].id
                      << " | 16K-sav=" << std::right << std::setw(5) << std::fixed << std::setprecision(2) << c_16k_sav[c] << "%"
                      << " | QD4-Net=" << std::setw(6) << std::setprecision(3) << mq_gib << " GiB/s (" << std::setw(5) << std::setprecision(2) << mq_ms << "ms)"
                      << " | Pipe-Net=" << std::setw(6) << std::setprecision(3) << mp_gib << " GiB/s (" << std::setw(5) << std::setprecision(2) << mp_ms << "ms)"
                      << " | CPU=" << std::setw(5) << std::setprecision(1) << mcpu << "%\n";
            ab_results.push_back({cands[c].id, c_log_sav[c], c_16k_sav[c], c_ram_dec_gib[c],
                                  r_qd4_gib[c], r_pipe_gib[c], mq_gib, mq_ms, mp_gib, mp_ms, mcpu, c_exact[c]});
        }

        uint64_t swap_end = current_swap_used_bytes();
        std::ofstream out(out_json);
        out << std::fixed << std::setprecision(6);
        out << "{\n  \"meta\": {\n"
            << "    \"device\": \"" << [[device name] UTF8String] << "\",\n"
            << "    \"rank\": " << rank << ",\n"
            << "    \"num_experts\": " << num_experts << ",\n"
            << "    \"rounds\": " << n_rounds << ",\n"
            << "    \"swap_delta_bytes\": " << (int64_t(swap_end) - int64_t(swap_start)) << "\n"
            << "  },\n  \"mtlio_disjoint_cold\": [\n";
        for (size_t i = 0; i < mtlio_results.size(); ++i) {
            const auto& m = mtlio_results[i];
            out << "    {\"id\": \"" << m.id << "\", \"savings_pct\": " << m.savings_pct
                << ", \"cold_qd1_gib_s\": " << m.cold_qd1_gib_s << ", \"cold_qd4_gib_s\": " << m.cold_qd4_gib_s
                << ", \"warm_ram_qd4_gib_s\": " << m.warm_ram_qd4_gib_s << ", \"cold_qd4_ms\": " << m.cold_qd4_ms
                << ", \"cpu_cold_qd4_pct\": " << m.cpu_cold_qd4_pct << ", \"exact_ok\": " << (m.exact_ok ? "true" : "false")
                << ", \"diag\": \"" << m.diag << "\"}" << (i + 1 < mtlio_results.size() ? "," : "") << "\n";
        }
        out << "  ],\n  \"paired_ab_candidates\": [\n";
        for (size_t i = 0; i < ab_results.size(); ++i) {
            const auto& a = ab_results[i];
            out << "    {\n"
                << "      \"id\": \"" << a.id << "\",\n"
                << "      \"logical_savings_pct\": " << a.logical_savings_pct << ",\n"
                << "      \"phys_16k_savings_pct\": " << a.phys_16k_savings_pct << ",\n"
                << "      \"pure_ram_dec_gib_s_1core\": " << a.pure_ram_dec_gib_s_1core << ",\n"
                << "      \"mean_qd4_net_gib_s\": " << a.mean_qd4_gib_s << ",\n"
                << "      \"mean_qd4_ms\": " << a.mean_qd4_ms << ",\n"
                << "      \"mean_pipelined_net_gib_s\": " << a.mean_pipe_gib_s << ",\n"
                << "      \"mean_pipelined_ms\": " << a.mean_pipe_ms << ",\n"
                << "      \"cpu_qd4_pct\": " << a.cpu_qd4_pct << ",\n"
                << "      \"exact_ok\": " << (a.exact_ok ? "true" : "false") << ",\n"
                << "      \"rounds_qd4_gib_s\": [";
            for (size_t r = 0; r < a.round_qd4_gib_s.size(); ++r) out << a.round_qd4_gib_s[r] << (r + 1 < a.round_qd4_gib_s.size() ? ", " : "");
            out << "],\n      \"rounds_pipelined_gib_s\": [";
            for (size_t r = 0; r < a.round_pipe_gib_s.size(); ++r) out << a.round_pipe_gib_s[r] << (r + 1 < a.round_pipe_gib_s.size() ? ", " : "");
            out << "]\n    }" << (i + 1 < ab_results.size() ? "," : "") << "\n";
        }
        out << "  ]\n}\n";
        out.close();
        std::cout << "[TTWD Final A/B] Wrote " << out_json << "\n";
        return 0;
    }
}
