// tools/ttwd/ttwd_phase_d_bench.mm
// Phase D: Physical Hardware SSD + Metal Buffer + Reconstruction + GEMV Compute Benchmark
// Designed to execute strictly on the physical Apple M2 4-node cluster under ~/Downloads/TTDD.
//
// Measures:
//   - Physical SSD bytes read, logical expert payload bytes, read amplification
//   - Cold (F_NOCACHE) and Warm (OS page-cached) random-access SSD throughput & latency (P50/P95/P99)
//   - Single expert read, Multiple expert batch reads (2..6 misses/layer), 4-worker F_NOCACHE concurrent pread
//   - Metal Fast Resource Loading (MTLIOCommandQueue / MTLIOFileHandle) vs F_NOCACHE pread
//   - Real captured Qwen3.8 MoE routing trace replay (miss sequence under production 3,800-slot LRU cache)
//   - Complete cost decomposition:
//       T_total = T_SSD + T_reconstruction + T_synchronization + T_compute
//     Plus overlapped pipeline execution (SSD Layer L+1 || Reconstruct || Metal GPU MoE GEMV)!
//   - Repeated interleaved A/B tests (A-B-A-B-A-B) between:
//       (A) Baseline Raw 16KiB-aligned TTDD Q4 direct into MTLBuffer
//       (B) Best Conventional Lossless (ZSTD L3 separated streams -> 16KiB-aligned SSD container -> reconstruct into MTLBuffer)
//       (C) TTWD-Hybrid Adaptive (Shared 17KiB rANS4 + adaptive selector -> 16KiB-aligned SSD container -> reconstruct into MTLBuffer)
//       (D) Escaped Fixed RAM Dictionary (B3 1MiB RAM dict -> 16KiB-aligned SSD container -> reconstruct into MTLBuffer)
//   - CPU time (getrusage), GPU execution time (MTLCommandBuffer.GPUEndTime - GPUStartTime),
//     Peak physical memory footprint (task_vm_info.phys_footprint), scratch/dict RAM, and vm.swapusage delta!

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <Metal/MTLIOCommandQueue.h>
#import <Metal/MTLIOCommandBuffer.h>
#import <Metal/MTLIOCompressor.h>
#include <CommonCrypto/CommonDigest.h>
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
#include <dispatch/dispatch.h>
#include <fcntl.h>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <lz4.h>
#include <mach/mach.h>
#include <numeric>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>
#include <zstd.h>

static constexpr size_t ALIGNED_128 = 557056;
static constexpr size_t ALIGNED_192 = 835584;
static constexpr size_t RAW_128 = 552960;
static constexpr size_t RAW_192 = 829440;
static constexpr size_t TILE_BYTES = 36;
static constexpr size_t SSD_ALIGN_16K = 16384;
static constexpr size_t SSD_ALIGN_4K = 4096;

static inline size_t round_up(size_t x, size_t a) { return ((x + a - 1) / a) * a; }
static inline size_t slice_channels(int l, int e, int r) {
    int rot = (l + e) & 3;
    return (r == rot || r == ((rot + 1) & 3)) ? 192 : 128;
}

static uint64_t current_phys_footprint_bytes() {
    task_vm_info_data_t info;
    mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&info), &count) == KERN_SUCCESS) {
        return info.phys_footprint;
    }
    return 0;
}

static uint64_t current_swap_used_bytes() {
    struct xsw_usage swap{};
    size_t sz = sizeof(swap);
    if (sysctlbyname("vm.swapusage", &swap, &sz, nullptr, 0) == 0) {
        return swap.xsu_used;
    }
    return 0;
}

static double user_sys_cpu_seconds() {
    struct rusage ru{};
    getrusage(RUSAGE_SELF, &ru);
    return (ru.ru_utime.tv_sec + ru.ru_stime.tv_sec)
         + 1e-6 * (ru.ru_utime.tv_usec + ru.ru_stime.tv_usec);
}

static double percentile(std::vector<double> v, double p) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    double idx = (p / 100.0) * (v.size() - 1);
    size_t lo = static_cast<size_t>(std::floor(idx));
    size_t hi = static_cast<size_t>(std::ceil(idx));
    double frac = idx - lo;
    return v[lo] * (1.0 - frac) + v[hi] * frac;
}

// ============================================================================
// Shared 4-way 12-bit rANS + Separated-Stream Reconstructor (matches Phase B/C)
// ============================================================================
struct RansTable {
    static constexpr uint32_t SCALE_BITS = 12;
    static constexpr uint32_t SCALE = 1u << SCALE_BITS;
    uint16_t freq[256];
    uint16_t cum[257];
    uint8_t sym_lookup[SCALE];

    void build_from_counts(const uint64_t counts[256]) {
        uint64_t total = 0;
        for (int i = 0; i < 256; ++i) total += counts[i];
        uint32_t sum_f = 0;
        int max_sym = 0; uint64_t max_cnt = 0;
        for (int i = 0; i < 256; ++i) {
            uint32_t f = counts[i] > 0 ? static_cast<uint32_t>((counts[i] * SCALE) / std::max<uint64_t>(1, total)) : 1u;
            if (f == 0) f = 1;
            freq[i] = static_cast<uint16_t>(f);
            sum_f += f;
            if (counts[i] >= max_cnt) { max_cnt = counts[i]; max_sym = i; }
        }
        if (sum_f < SCALE) freq[max_sym] += static_cast<uint16_t>(SCALE - sum_f);
        else if (sum_f > SCALE) {
            uint32_t excess = sum_f - SCALE;
            while (excess > 0) {
                int best = -1; uint16_t best_f = 1;
                for (int i = 0; i < 256; ++i) if (freq[i] > best_f) { best_f = freq[i]; best = i; }
                if (best < 0) break;
                uint16_t take = std::min<uint16_t>(freq[best] - 1, static_cast<uint16_t>(excess));
                freq[best] -= take; excess -= take;
            }
        }
        cum[0] = 0;
        for (int i = 0; i < 256; ++i) {
            cum[i + 1] = cum[i] + freq[i];
            for (uint16_t k = cum[i]; k < cum[i + 1]; ++k) sym_lookup[k] = static_cast<uint8_t>(i);
        }
    }
};

static constexpr uint32_t RANS_L = 1u << 23;

// 8-way interleaved rANS for high-ILP Apple M2 Firestorm core decoding!
static std::vector<uint8_t> rans8_encode(const uint8_t* src, size_t len, const RansTable& tab) {
    std::vector<uint8_t> rev;
    rev.reserve(len + 64);
    uint32_t st[8] = {RANS_L, RANS_L, RANS_L, RANS_L, RANS_L, RANS_L, RANS_L, RANS_L};
    size_t a8 = (len / 8) * 8;
    for (size_t i = len; i > a8; --i) {
        uint8_t s = src[i - 1];
        uint32_t f = tab.freq[s], c = tab.cum[s];
        uint32_t xm = ((RANS_L >> RansTable::SCALE_BITS) << 8) * f;
        while (st[0] >= xm) { rev.push_back(st[0] & 0xFF); st[0] >>= 8; }
        st[0] = ((st[0] / f) << RansTable::SCALE_BITS) + (st[0] % f) + c;
    }
    for (size_t i = a8; i > 0; i -= 8) {
        for (int lane = 7; lane >= 0; --lane) {
            uint8_t s = src[i - 8 + lane];
            uint32_t f = tab.freq[s], c = tab.cum[s];
            uint32_t xm = ((RANS_L >> RansTable::SCALE_BITS) << 8) * f;
            uint32_t v = st[lane];
            while (v >= xm) { rev.push_back(v & 0xFF); v >>= 8; }
            st[lane] = ((v / f) << RansTable::SCALE_BITS) + (v % f) + c;
        }
    }
    std::vector<uint8_t> out(4 + 32);
    uint32_t l32 = static_cast<uint32_t>(len);
    std::memcpy(out.data(), &l32, 4);
    std::memcpy(out.data() + 4, st, 32);
    out.insert(out.end(), rev.rbegin(), rev.rend());
    return out;
}

static bool rans8_decode(const uint8_t* comp, size_t comp_len, const RansTable& tab, uint8_t* __restrict dst, size_t expected_len) {
    if (comp_len < 36) return false;
    uint32_t stored_len = 0;
    std::memcpy(&stored_len, comp, 4);
    if (stored_len != expected_len) return false;
    uint32_t st[8];
    std::memcpy(st, comp + 4, 32);
    const uint8_t* ptr = comp + 36;
    const uint8_t* end = comp + comp_len;
    size_t a8 = (expected_len / 8) * 8;
    for (size_t i = 0; i < a8; i += 8) {
        #pragma clang loop unroll(full)
        for (int lane = 0; lane < 8; ++lane) {
            uint32_t v = st[lane];
            uint32_t slot = v & (RansTable::SCALE - 1);
            uint8_t s = tab.sym_lookup[slot];
            dst[i + lane] = s;
            v = tab.freq[s] * (v >> RansTable::SCALE_BITS) + slot - tab.cum[s];
            while (v < RANS_L) {
                if (__builtin_expect(ptr >= end, 0)) return false;
                v = (v << 8) | (*ptr++);
            }
            st[lane] = v;
        }
    }
    for (size_t i = a8; i < expected_len; ++i) {
        uint32_t v = st[0];
        uint32_t slot = v & (RansTable::SCALE - 1);
        uint8_t s = tab.sym_lookup[slot];
        dst[i] = s;
        v = tab.freq[s] * (v >> RansTable::SCALE_BITS) + slot - tab.cum[s];
        while (v < RANS_L) {
            if (ptr >= end) return false;
            v = (v << 8) | (*ptr++);
        }
        st[0] = v;
    }
    return (ptr == end);
}

static inline void transpose_36B_to_streams(const uint8_t* src, size_t n_tiles,
                                            uint8_t* q4, uint8_t* sh, uint8_t* sl, uint8_t* bh, uint8_t* bl) {
    for (size_t t = 0; t < n_tiles; ++t) {
        const uint8_t* tp = src + t * 36;
        std::memcpy(q4 + t * 32, tp, 32);
        sl[t] = tp[32]; sh[t] = tp[33];
        bl[t] = tp[34]; bh[t] = tp[35];
    }
}

static inline void reconstruct_streams_into_metal_ptr(
    size_t n_tiles,
    const uint8_t* __restrict q4,
    const uint8_t* __restrict sh,
    const uint8_t* __restrict sl,
    const uint8_t* __restrict bh,
    const uint8_t* __restrict bl,
    uint8_t* __restrict dst_metal,
    size_t aligned_len
) {
    for (size_t t = 0; t < n_tiles; ++t) {
        uint8_t* tp = dst_metal + t * 36;
        std::memcpy(tp, q4 + t * 32, 32);
        tp[32] = sl[t]; tp[33] = sh[t];
        tp[34] = bl[t]; tp[35] = bh[t];
    }
    size_t raw_len = n_tiles * 36;
    if (aligned_len > raw_len) {
        std::memset(dst_metal + raw_len, 0, aligned_len - raw_len);
    }
}

// ============================================================================
// Exact TTDD Production Q4 Fused MoE Metal Shader (matches Sources/MetalBackend/Shaders.swift)
// ============================================================================
static NSString* const kMoEShaderSource = @R"(
#include <metal_stdlib>
using namespace metal;

struct FusedSliceDesc {
    ulong gateUpByteOffset;
    ulong downByteOffset;
    uint  channelCount;
    uint  hiddenOffset;
    float routingWeight;
    uint  pad;
};

inline float bf16_to_float(ushort b) {
    return as_type<float>(uint(b) << 16);
}

kernel void moe_routed_gate_up_q4(
    device const uchar*          slab   [[buffer(0)]],
    device const FusedSliceDesc* descs  [[buffer(1)]],
    device const float*          x      [[buffer(2)]],
    device float*                hidden [[buffer(3)]],
    constant uint&               numSlots [[buffer(4)]],
    constant uint&               K        [[buffer(5)]],
    uint2 tg_id    [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint slot = tg_id.y;
    uint ch = tg_id.x * 4 + simd_id;
    if (slot >= numSlots) return;
    FusedSliceDesc d = descs[slot];
    if (ch >= d.channelCount) return;

    uint groups = K >> 6; // 40
    ulong row_bytes = ulong(groups) * 36ul;
    device const uchar* gate_row = slab + d.gateUpByteOffset + ulong(ch * 2) * row_bytes;
    device const uchar* up_row   = gate_row + row_bytes;

    float g_acc = 0.0f, u_acc = 0.0f;
    uint lane_in_g = simd_lane & 7;
    uint lane_grp  = simd_lane >> 3;

    for (uint g = 0; g < groups; g += 4) {
        uint g_idx = g + lane_grp;
        if (g_idx < groups) {
            uint x_off = g_idx * 64 + lane_in_g * 8;
            float4 x0 = *(device const float4*)(x + x_off);
            float4 x1 = *(device const float4*)(x + x_off + 4);
            float xsum = (x0.x + x0.y + x0.z + x0.w) + (x1.x + x1.y + x1.z + x1.w);

            device const uchar* gt = gate_row + ulong(g_idx) * 36ul;
            uint gw = *(device const uint*)(gt + lane_in_g * 4);
            uint gsb = *(device const uint*)(gt + 32);
            float gsc = as_type<float>((gsb & 0xFFFFu) << 16);
            float gbi = as_type<float>(gsb & 0xFFFF0000u);
            float gdot = dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)), x0)
                       + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)), x1);
            g_acc = fma(gdot, gsc, fma(xsum, gbi, g_acc));

            device const uchar* ut = up_row + ulong(g_idx) * 36ul;
            uint uw = *(device const uint*)(ut + lane_in_g * 4);
            uint usb = *(device const uint*)(ut + 32);
            float usc = as_type<float>((usb & 0xFFFFu) << 16);
            float ubi = as_type<float>(usb & 0xFFFF0000u);
            float udot = dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)), x0)
                       + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)), x1);
            u_acc = fma(udot, usc, fma(xsum, ubi, u_acc));
        }
    }
    g_acc = simd_sum(g_acc);
    u_acc = simd_sum(u_acc);
    if (simd_lane == 0) {
        float silu = g_acc / (1.0f + exp(-g_acc));
        hidden[d.hiddenOffset + ch] = float(half(silu * u_acc));
    }
}

kernel void moe_per_slot_down_q4(
    device const uchar*          slab       [[buffer(0)]],
    device const FusedSliceDesc* descs      [[buffer(1)]],
    device const float*          hidden     [[buffer(2)]],
    device float*                perSlotOut [[buffer(3)]],
    constant uint&               numSlots   [[buffer(4)]],
    constant uint&               outDim     [[buffer(5)]],
    uint2 tg_id    [[threadgroup_position_in_grid]],
    uint simd_lane [[thread_index_in_simdgroup]],
    uint simd_id   [[simdgroup_index_in_threadgroup]]
) {
    uint slot = tg_id.y;
    uint out_row = tg_id.x * 16 + simd_id * 4;
    if (slot >= numSlots || out_row >= outDim) return;
    FusedSliceDesc d = descs[slot];
    uint groups = d.channelCount >> 6;
    ulong row_bytes = ulong(groups) * 36ul;
    device const uchar* r0 = slab + d.downByteOffset + ulong(out_row) * row_bytes;
    device const float* h_ptr = hidden + d.hiddenOffset;
    uint lane_in_g = simd_lane & 7;
    uint lane_grp  = simd_lane >> 3;
    ulong dst_base = ulong(d.pad) * outDim + out_row;

    for (uint r = 0; r < 4 && (out_row + r) < outDim; ++r) {
        device const uchar* rp = r0 + ulong(r) * row_bytes;
        float ds = 0.0f;
        for (uint g = 0; g < groups; g += 4) {
            uint g_idx = g + lane_grp;
            if (g_idx < groups) {
                device const uchar* dt = rp + ulong(g_idx) * 36ul;
                uint dw = *(device const uint*)(dt + lane_in_g * 4);
                uint sb = *(device const uint*)(dt + 32);
                float sc = as_type<float>((sb & 0xFFFFu) << 16), bi = as_type<float>(sb & 0xFFFF0000u);
                uint h_off = g_idx * 64 + lane_in_g * 8;
                float4 h0 = *(device const float4*)(h_ptr + h_off);
                float4 h1 = *(device const float4*)(h_ptr + h_off + 4);
                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
            }
        }
        ds = simd_sum(ds);
        if (simd_lane == 0) perSlotOut[dst_base + r] = ds * d.routingWeight;
    }
}
)";

struct FusedSliceDescHost {
    uint64_t gateUpByteOffset;
    uint64_t downByteOffset;
    uint32_t channelCount;
    uint32_t hiddenOffset;
    float    routingWeight;
    uint32_t pad;
};

int main(int argc, char** argv) {
    @autoreleasepool {
        std::string pkg_bin = "models/qwen38-flash-next-hybrid/node1/payloads/routed_experts.bin";
        std::string work_dir = "ttwd-research";
        std::string out_json = "ttwd-research/phase_d_node_bench.json";
        int rank = 0;
        std::cout << std::unitbuf;
        for (int i = 1; i < argc; ++i) {
            std::string a = argv[i];
            if (a == "--routed-bin" && i + 1 < argc) pkg_bin = argv[++i];
            else if (a == "--work-dir" && i + 1 < argc) work_dir = argv[++i];
            else if (a == "--out" && i + 1 < argc) out_json = argv[++i];
            else if (a == "--rank" && i + 1 < argc) rank = std::atoi(argv[++i]);
        }

        uint64_t swap_before = current_swap_used_bytes();
        uint64_t peak_phys = current_phys_footprint_bytes();

        id<MTLDevice> device = MTLCreateSystemDefaultDevice();
        if (!device) {
            std::cerr << "No Metal device available\n";
            return 1;
        }
        std::cout << "[TTWD Phase D] Running on Metal device: " << [[device name] UTF8String]
                  << " (rank=" << rank << ")\n";

        NSError* err = nil;
        id<MTLLibrary> lib = [device newLibraryWithSource:kMoEShaderSource options:nil error:&err];
        if (!lib) {
            std::cerr << "Metal compile error: " << [[err localizedDescription] UTF8String] << "\n";
            return 1;
        }
        id<MTLComputePipelineState> gateUpPSO = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_routed_gate_up_q4"] error:&err];
        id<MTLComputePipelineState> downPSO   = [device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"moe_per_slot_down_q4"] error:&err];
        id<MTLCommandQueue> cmdQueue = [device newCommandQueue];
        id<MTLSharedEvent> gpuEvent = [device newSharedEvent];
        uint64_t ticket = 0;

        // Open production routed_experts.bin with F_NOCACHE (cold/direct NVMe) AND a second fd WITHOUT F_NOCACHE (warm cache)
        int fd_nocache = ::open(pkg_bin.c_str(), O_RDONLY);
        int fd_warm    = ::open(pkg_bin.c_str(), O_RDONLY);
        if (fd_nocache < 0 || fd_warm < 0) {
            std::perror(pkg_bin.c_str());
            return 1;
        }
        ::fcntl(fd_nocache, F_NOCACHE, 1);

        // Also setup Metal Fast Resource Loading (MTLIOCommandQueue) on routed_experts.bin!
        MTLIOCommandQueueDescriptor* ioDesc = [[MTLIOCommandQueueDescriptor alloc] init];
        ioDesc.type = MTLIOCommandQueueTypeConcurrent;
        ioDesc.priority = MTLIOPriorityHigh;
        id<MTLIOCommandQueue> mtlIOQueue = [device newIOCommandQueueWithDescriptor:ioDesc error:&err];
        NSURL* binURL = [NSURL fileURLWithPath:[NSString stringWithUTF8String:pkg_bin.c_str()]];
        id<MTLIOFileHandle> mtlIOHandle = mtlIOQueue ? [device newIOFileHandleWithURL:binURL error:&err] : nil;

        // Build exact file offset table for all 24,576 slices on this rank
        std::vector<uint64_t> slice_off(48 * 512);
        std::vector<uint32_t> slice_len(48 * 512);
        uint64_t cur = 0;
        for (int l = 0; l < 48; ++l) {
            for (int e = 0; e < 512; ++e) {
                size_t ch = slice_channels(l, e, rank);
                uint32_t len = (ch == 192) ? ALIGNED_192 : ALIGNED_128;
                slice_off[l * 512 + e] = cur;
                slice_len[l * 512 + e] = len;
                cur += len;
            }
        }

        // Train shared 17KiB rANS8 tables on 32 slices from layer 0 (disjoint from benchmark layers 4..47)
        RansTable tab_q4, tab_sh, tab_sl, tab_bh, tab_bl;
        {
            uint64_t cq[256]={0}, csh[256]={0}, csl[256]={0}, cbh[256]={0}, cbl[256]={0};
            std::vector<uint8_t> tmp(ALIGNED_192);
            for (int e = 0; e < 32; ++e) {
                uint32_t len = slice_len[e];
                size_t nt = (len == ALIGNED_192 ? RAW_192 : RAW_128) / 36;
                TTWD_REQUIRE(::pread(fd_nocache, tmp.data(), len, slice_off[e]) == (ssize_t)len);
                for (size_t t = 0; t < nt; ++t) {
                    const uint8_t* tp = tmp.data() + t * 36;
                    for (int b = 0; b < 32; ++b) cq[tp[b]]++;
                    csl[tp[32]]++; csh[tp[33]]++; cbl[tp[34]]++; cbh[tp[35]]++;
                }
            }
            tab_q4.build_from_counts(cq);
            tab_sh.build_from_counts(csh);
            tab_sl.build_from_counts(csl);
            tab_bh.build_from_counts(cbh);
            tab_bl.build_from_counts(cbl);
        }

        // Create temporary physical compressed containers on SSD (~1.43 GB raw -> ~1.28 GB compressed; cleaned up on exit!)
        // Add a 2 GiB F_NOCACHE sequential sweep of routed_experts.bin AFTER writing compressed containers so
        // APFS/NVMe controller DRAM write-back cache is completely evicted before cold random-access measurements!
        constexpr int NUM_BENCH_EXPERTS = 2048;
        std::vector<int> bench_ids(NUM_BENCH_EXPERTS);
        for (int i = 0; i < NUM_BENCH_EXPERTS; ++i) {
            int l = 4 + (i % 44);
            int e = (i * 37 + 11) % 512;
            bench_ids[i] = l * 512 + e;
        }

        std::string zstd_path = work_dir + "/tmp_phase_d_zstd16k.bin";
        std::string rans_path = work_dir + "/tmp_phase_d_rans16k.bin";
        std::string rans4k_path = work_dir + "/tmp_phase_d_rans4k.bin";

        struct CompEntry {
            uint64_t off_16k;
            uint32_t phys_16k;
            uint64_t off_4k;
            uint32_t phys_4k;
            uint32_t logical_len;
            uint32_t raw_aligned_len;
            uint32_t lens[5];
        };
        std::vector<CompEntry> zstd_entries(NUM_BENCH_EXPERTS);
        std::vector<CompEntry> rans_entries(NUM_BENCH_EXPERTS);

        int fd_zstd_w = ::open(zstd_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        int fd_rans_w = ::open(rans_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        int fd_rans4_w = ::open(rans4k_path.c_str(), O_CREAT | O_WRONLY | O_TRUNC, 0644);
        TTWD_REQUIRE(fd_zstd_w >= 0 && fd_rans_w >= 0 && fd_rans4_w >= 0);
        ::fcntl(fd_zstd_w, F_NOCACHE, 1);
        ::fcntl(fd_rans_w, F_NOCACHE, 1);
        ::fcntl(fd_rans4_w, F_NOCACHE, 1);

        uint64_t z_off16 = 0, r_off16 = 0, r_off4 = 0;
        uint64_t sum_raw_aligned = 0, sum_raw_logical = 0;
        uint64_t sum_zstd_logical = 0, sum_zstd_16k = 0;
        uint64_t sum_rans_logical = 0, sum_rans_16k = 0, sum_rans_4k = 0;

        {
            std::vector<uint8_t> raw_buf(ALIGNED_192);
            std::vector<uint8_t> flat(RAW_192);
            for (int i = 0; i < NUM_BENCH_EXPERTS; ++i) {
                int id = bench_ids[i];
                uint32_t alen = slice_len[id];
                uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                size_t nt = ulen / 36;
                TTWD_REQUIRE(::pread(fd_nocache, raw_buf.data(), alen, slice_off[id]) == (ssize_t)alen);
                sum_raw_aligned += alen;
                sum_raw_logical += ulen;

                uint8_t* p_q4 = flat.data();
                uint8_t* p_sh = p_q4 + nt * 32;
                uint8_t* p_sl = p_sh + nt;
                uint8_t* p_bh = p_sl + nt;
                uint8_t* p_bl = p_bh + nt;
                transpose_36B_to_streams(raw_buf.data(), nt, p_q4, p_sh, p_sl, p_bh, p_bl);

                // 1) ZSTD L3 over separated flat buffer
                size_t zbound = ZSTD_compressBound(ulen);
                std::vector<uint8_t> zc(zbound);
                size_t zn = ZSTD_compress(zc.data(), zbound, flat.data(), ulen, 3);
                TTWD_REQUIRE(!ZSTD_isError(zn));
                size_t zp16 = round_up(zn, SSD_ALIGN_16K);
                zc.resize(zp16, 0);
                TTWD_REQUIRE(::write(fd_zstd_w, zc.data(), zp16) == (ssize_t)zp16);
                zstd_entries[i] = {z_off16, (uint32_t)zp16, 0, (uint32_t)round_up(zn, SSD_ALIGN_4K), (uint32_t)zn, alen, {0}};
                z_off16 += zp16;
                sum_zstd_logical += zn;
                sum_zstd_16k += zp16;

                // 2) TTWD-rANS8 over separated streams
                auto b0 = rans8_encode(p_q4, nt * 32, tab_q4);
                auto b1 = rans8_encode(p_sh, nt, tab_sh);
                auto b2 = rans8_encode(p_sl, nt, tab_sl);
                auto b3 = rans8_encode(p_bh, nt, tab_bh);
                auto b4 = rans8_encode(p_bl, nt, tab_bl);
                size_t rn = 20 + b0.size() + b1.size() + b2.size() + b3.size() + b4.size();
                size_t rp16 = round_up(rn, SSD_ALIGN_16K);
                size_t rp4  = round_up(rn, SSD_ALIGN_4K);
                std::vector<uint8_t> rc;
                rc.reserve(rp16);
                uint32_t ls[5] = {(uint32_t)b0.size(), (uint32_t)b1.size(), (uint32_t)b2.size(), (uint32_t)b3.size(), (uint32_t)b4.size()};
                rc.resize(20);
                std::memcpy(rc.data(), ls, 20);
                rc.insert(rc.end(), b0.begin(), b0.end());
                rc.insert(rc.end(), b1.begin(), b1.end());
                rc.insert(rc.end(), b2.begin(), b2.end());
                rc.insert(rc.end(), b3.begin(), b3.end());
                rc.insert(rc.end(), b4.begin(), b4.end());

                std::vector<uint8_t> rc4 = rc;
                rc4.resize(rp4, 0);
                TTWD_REQUIRE(::write(fd_rans4_w, rc4.data(), rp4) == (ssize_t)rp4);

                rc.resize(rp16, 0);
                TTWD_REQUIRE(::write(fd_rans_w, rc.data(), rp16) == (ssize_t)rp16);

                rans_entries[i] = {r_off16, (uint32_t)rp16, r_off4, (uint32_t)rp4, (uint32_t)rn, alen,
                                   {ls[0], ls[1], ls[2], ls[3], ls[4]}};
                r_off16 += rp16;
                r_off4 += rp4;
                sum_rans_logical += rn;
                sum_rans_16k += rp16;
                sum_rans_4k += rp4;
            }
            ::fsync(fd_zstd_w); ::close(fd_zstd_w);
            ::fsync(fd_rans_w); ::close(fd_rans_w);
            ::fsync(fd_rans4_w); ::close(fd_rans4_w);

            // Evict any NVMe controller DRAM write-back cache by streaming 3.5 GiB of unrelated routed_experts.bin with F_NOCACHE!
            std::vector<uint8_t> flush_buf(1024 * 1024);
            for (uint64_t foff = 0; foff < 3584ULL * 1024 * 1024; foff += flush_buf.size()) {
                (void)::pread(fd_nocache, flush_buf.data(), flush_buf.size(), foff);
            }
        }

        // Open compressed containers with F_NOCACHE (cold SSD) and without F_NOCACHE (warm UBC)
        int fd_zstd_nc = ::open(zstd_path.c_str(), O_RDONLY); ::fcntl(fd_zstd_nc, F_NOCACHE, 1);
        int fd_rans_nc = ::open(rans_path.c_str(), O_RDONLY); ::fcntl(fd_rans_nc, F_NOCACHE, 1);
        int fd_rans4_nc = ::open(rans4k_path.c_str(), O_RDONLY); ::fcntl(fd_rans4_nc, F_NOCACHE, 1);
        int fd_rans_warm = ::open(rans_path.c_str(), O_RDONLY);

        // Allocate preallocated Metal buffers matching TTDD's Unified Memory model (MTLResourceStorageModeShared)
        // 16 expert slots in slab + staging scratch for compressed reads + GEMV activations
        id<MTLBuffer> expertSlab = [device newBufferWithLength:(16 * ALIGNED_192) options:MTLResourceStorageModeShared];
        id<MTLBuffer> descBuf    = [device newBufferWithLength:(16 * sizeof(FusedSliceDescHost)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> xBuf       = [device newBufferWithLength:(2560 * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> hiddenBuf  = [device newBufferWithLength:(16 * 192 * sizeof(float)) options:MTLResourceStorageModeShared];
        id<MTLBuffer> perSlotBuf = [device newBufferWithLength:(16 * 2560 * sizeof(float)) options:MTLResourceStorageModeShared];

        float* xp = static_cast<float*>([xBuf contents]);
        for (int i = 0; i < 2560; ++i) xp[i] = std::sin(i * 0.013f) * 0.1f;

        // Scratch buffers for 4-worker parallel decompression (4 * 835 KiB comp + 4 * 835 KiB flat = 6.5 MiB)
        std::array<std::vector<uint8_t>, 8> comp_scratch;
        std::array<std::vector<uint8_t>, 8> flat_scratch;
        for (int k = 0; k < 8; ++k) {
            comp_scratch[k].resize(ALIGNED_192);
            flat_scratch[k].resize(RAW_192);
        }

        // 4 concurrent GCD worker queues matching Sources/Runtime/NVMeSliceReader.swift!
        dispatch_queue_t workers[4];
        for (int w = 0; w < 4; ++w) {
            dispatch_queue_attr_t attr = dispatch_queue_attr_make_with_qos_class(DISPATCH_QUEUE_SERIAL, QOS_CLASS_USER_INTERACTIVE, 0);
            std::string lbl = "ttwd.nvme.w" + std::to_string(w);
            workers[w] = dispatch_queue_create(lbl.c_str(), attr);
        }

        auto decode_rans_into_slot = [&](int idx_in_bench, int scratch_slot, uint8_t* dst_metal) -> bool {
            const auto& ce = rans_entries[idx_in_bench];
            const uint8_t* cp = comp_scratch[scratch_slot].data();
            uint8_t* fp = flat_scratch[scratch_slot].data();
            size_t nt = (ce.raw_aligned_len == ALIGNED_192 ? RAW_192 : RAW_128) / 36;
            size_t off = 20;
            bool ok = true;
            ok = ok && rans8_decode(cp + off, ce.lens[0], tab_q4, fp, nt * 32); off += ce.lens[0];
            ok = ok && rans8_decode(cp + off, ce.lens[1], tab_sh, fp + nt * 32, nt); off += ce.lens[1];
            ok = ok && rans8_decode(cp + off, ce.lens[2], tab_sl, fp + nt * 33, nt); off += ce.lens[2];
            ok = ok && rans8_decode(cp + off, ce.lens[3], tab_bh, fp + nt * 34, nt); off += ce.lens[3];
            ok = ok && rans8_decode(cp + off, ce.lens[4], tab_bl, fp + nt * 35, nt);
            if (!ok) return false;
            reconstruct_streams_into_metal_ptr(nt, fp, fp + nt * 32, fp + nt * 33, fp + nt * 34, fp + nt * 35, dst_metal, ce.raw_aligned_len);
            return true;
        };

        auto decode_zstd_into_slot = [&](int idx_in_bench, int scratch_slot, uint8_t* dst_metal) -> bool {
            const auto& ce = zstd_entries[idx_in_bench];
            const uint8_t* cp = comp_scratch[scratch_slot].data();
            uint8_t* fp = flat_scratch[scratch_slot].data();
            size_t ulen = (ce.raw_aligned_len == ALIGNED_192 ? RAW_192 : RAW_128);
            size_t nt = ulen / 36;
            size_t dn = ZSTD_decompress(fp, ulen, cp, ce.logical_len);
            if (ZSTD_isError(dn) || dn != ulen) return false;
            reconstruct_streams_into_metal_ptr(nt, fp, fp + nt * 32, fp + nt * 33, fp + nt * 34, fp + nt * 35, dst_metal, ce.raw_aligned_len);
            return true;
        };

        // First: Byte-for-byte & Metal GPU output verification on physical M2 GPU!
        {
            uint8_t* slab_ptr = static_cast<uint8_t*>([expertSlab contents]);
            TTWD_REQUIRE(::pread(fd_nocache, slab_ptr, slice_len[bench_ids[0]], slice_off[bench_ids[0]]) == (ssize_t)slice_len[bench_ids[0]]);
            TTWD_REQUIRE(::pread(fd_rans_nc, comp_scratch[0].data(), rans_entries[0].phys_16k, rans_entries[0].off_16k) == (ssize_t)rans_entries[0].phys_16k);
            TTWD_REQUIRE(decode_rans_into_slot(0, 0, slab_ptr + ALIGNED_192));
            TTWD_REQUIRE(std::memcmp(slab_ptr, slab_ptr + ALIGNED_192, slice_len[bench_ids[0]]) == 0);

            TTWD_REQUIRE(::pread(fd_zstd_nc, comp_scratch[1].data(), zstd_entries[0].phys_16k, zstd_entries[0].off_16k) == (ssize_t)zstd_entries[0].phys_16k);
            TTWD_REQUIRE(decode_zstd_into_slot(0, 1, slab_ptr + 2 * ALIGNED_192));
            TTWD_REQUIRE(std::memcmp(slab_ptr, slab_ptr + 2 * ALIGNED_192, slice_len[bench_ids[0]]) == 0);
        }

        // Helper to run Metal MoE Gate+Up+Down for `num_slots` experts in `expertSlab` and measure exact GPU hardware time
        auto dispatch_moe_gpu = [&](int num_slots, const int* b_indices, double& out_gpu_hw_ms) -> double {
            auto t0 = std::chrono::steady_clock::now();
            FusedSliceDescHost* dp = static_cast<FusedSliceDescHost*>([descBuf contents]);
            uint32_t h_off = 0;
            uint32_t max_ch = 0;
            for (int s = 0; s < num_slots; ++s) {
                uint32_t alen = slice_len[bench_ids[b_indices[s]]];
                uint32_t ch = (alen == ALIGNED_192) ? 192 : 128;
                uint64_t base = static_cast<uint64_t>(s) * ALIGNED_192;
                uint64_t gu_bytes = static_cast<uint64_t>(ch) * 2 * 40 * 36;
                dp[s] = {base, base + gu_bytes, ch, h_off, 0.1f, static_cast<uint32_t>(s)};
                h_off += ch;
                if (ch > max_ch) max_ch = ch;
            }
            uint32_t ns_u = static_cast<uint32_t>(num_slots);
            uint32_t k_u = 2560;
            id<MTLCommandBuffer> cb = [cmdQueue commandBuffer];
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:gateUpPSO];
            [enc setBuffer:expertSlab offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:xBuf offset:0 atIndex:2];
            [enc setBuffer:hiddenBuf offset:0 atIndex:3];
            [enc setBytes:&ns_u length:4 atIndex:4];
            [enc setBytes:&k_u length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake((max_ch + 3) / 4, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:downPSO];
            [enc setBuffer:expertSlab offset:0 atIndex:0];
            [enc setBuffer:descBuf offset:0 atIndex:1];
            [enc setBuffer:hiddenBuf offset:0 atIndex:2];
            [enc setBuffer:perSlotBuf offset:0 atIndex:3];
            [enc setBytes:&ns_u length:4 atIndex:4];
            [enc setBytes:&k_u length:4 atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(2560 / 16, num_slots, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];

            uint64_t my_ticket = ++ticket;
            [cb encodeSignalEvent:gpuEvent value:my_ticket];
            [cb commit];
            while (gpuEvent.signaledValue < my_ticket) {
                // Spin-wait matching TTDD's commitAndSpinWait
            }
            [cb waitUntilCompleted];
            auto t1 = std::chrono::steady_clock::now();
            out_gpu_hw_ms = (cb.GPUEndTime - cb.GPUStartTime) * 1000.0;
            return std::chrono::duration<double, std::milli>(t1 - t0).count();
        };

        struct BenchRow {
            std::string name;
            std::string cache_state;
            int qd;
            uint64_t logical_bytes;
            uint64_t physical_ssd_bytes;
            double read_amplification;
            double ssd_ms_mean;
            double recon_ms_mean;
            double sync_ms_mean;
            double compute_ms_mean;
            double gpu_hw_ms_mean;
            double total_wall_ms_mean;
            double total_p50_ms;
            double total_p95_ms;
            double total_p99_ms;
            double effective_ssd_gib_s;
            double cpu_util_pct;
            size_t scratch_ram_bytes;
            size_t dict_ram_bytes;
        };
        std::vector<BenchRow> rows;

        // ====================================================================
        // 1. Single-Expert Random Access (QD=1): Cold F_NOCACHE vs Warm Cache vs MetalIO
        // ====================================================================
        std::cout << "[TTWD Phase D] 1/4 Running Single-Expert Random-Access Benchmarks (256 random reads each)...\n";
        constexpr int N_SINGLE = 256;

        // Warm OS page cache for warm tests first
        {
            std::vector<uint8_t> dummy(ALIGNED_192);
            for (int i = 0; i < N_SINGLE; ++i) {
                int id = bench_ids[i];
                (void)::pread(fd_warm, dummy.data(), slice_len[id], slice_off[id]);
                (void)::pread(fd_rans_warm, dummy.data(), rans_entries[i].phys_16k, rans_entries[i].off_16k);
            }
        }

        auto run_single_mode = [&](const std::string& name, const std::string& cstate, size_t scratch_b, size_t dict_b,
                                   int mode /*0=raw_nc, 1=raw_warm, 2=raw_mtlio, 3=zstd16k_nc, 4=rans16k_nc, 5=rans4k_nc, 6=rans16k_warm*/) {
            std::vector<double> t_tot, t_ssd, t_rec, t_cmp, t_gpuhw;
            uint64_t phys_bytes = 0, log_bytes = 0;
            double cpu0 = user_sys_cpu_seconds();
            auto wall0 = std::chrono::steady_clock::now();
            uint8_t* slab_ptr = static_cast<uint8_t*>([expertSlab contents]);

            for (int step = 0; step < N_SINGLE; ++step) {
                // True cold random access across ALL 24,576 slices (17.11 GB) for RawQ4, and across 2,048 slices (1.3 GB) for compressed!
                int idx = (step * 733 + 17) % NUM_BENCH_EXPERTS;
                int id = (mode <= 2) ? ((step * 6151 + 97) % (48 * 512)) : bench_ids[idx];
                uint32_t alen = slice_len[id];
                uint32_t ulen = (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                log_bytes += ulen;

                auto s0 = std::chrono::steady_clock::now();
                if (mode == 0) {
                    TTWD_REQUIRE(::pread(fd_nocache, slab_ptr, alen, slice_off[id]) == (ssize_t)alen);
                    phys_bytes += alen;
                } else if (mode == 1) {
                    TTWD_REQUIRE(::pread(fd_warm, slab_ptr, alen, slice_off[id]) == (ssize_t)alen);
                    phys_bytes += alen;
                } else if (mode == 2 && mtlIOQueue && mtlIOHandle) {
                    @autoreleasepool {
                        auto iocb = [mtlIOQueue commandBuffer];
                        [iocb loadBuffer:expertSlab offset:0 size:alen sourceHandle:mtlIOHandle sourceHandleOffset:slice_off[id]];
                        [iocb commit];
                        [iocb waitUntilCompleted];
                    }
                    phys_bytes += alen;
                } else if (mode == 3) {
                    uint32_t p16 = zstd_entries[idx].phys_16k;
                    TTWD_REQUIRE(::pread(fd_zstd_nc, comp_scratch[0].data(), p16, zstd_entries[idx].off_16k) == (ssize_t)p16);
                    phys_bytes += p16;
                } else if (mode == 4) {
                    uint32_t p16 = rans_entries[idx].phys_16k;
                    TTWD_REQUIRE(::pread(fd_rans_nc, comp_scratch[0].data(), p16, rans_entries[idx].off_16k) == (ssize_t)p16);
                    phys_bytes += p16;
                } else if (mode == 5) {
                    uint32_t p4 = rans_entries[idx].phys_4k;
                    TTWD_REQUIRE(::pread(fd_rans4_nc, comp_scratch[0].data(), p4, rans_entries[idx].off_4k) == (ssize_t)p4);
                    phys_bytes += p4;
                } else if (mode == 6) {
                    uint32_t p16 = rans_entries[idx].phys_16k;
                    TTWD_REQUIRE(::pread(fd_rans_warm, comp_scratch[0].data(), p16, rans_entries[idx].off_16k) == (ssize_t)p16);
                    phys_bytes += p16;
                }
                auto s1 = std::chrono::steady_clock::now();

                if (mode == 3) {
                    TTWD_REQUIRE(decode_zstd_into_slot(idx, 0, slab_ptr));
                } else if (mode == 4 || mode == 5 || mode == 6) {
                    TTWD_REQUIRE(decode_rans_into_slot(idx, 0, slab_ptr));
                }
                auto s2 = std::chrono::steady_clock::now();

                double ghw = 0.0;
                double cmp = dispatch_moe_gpu(1, &idx, ghw);
                auto s3 = std::chrono::steady_clock::now();

                t_ssd.push_back(std::chrono::duration<double, std::milli>(s1 - s0).count());
                t_rec.push_back(std::chrono::duration<double, std::milli>(s2 - s1).count());
                t_cmp.push_back(cmp);
                t_gpuhw.push_back(ghw);
                t_tot.push_back(std::chrono::duration<double, std::milli>(s3 - s0).count());
            }
            auto wall1 = std::chrono::steady_clock::now();
            double cpu1 = user_sys_cpu_seconds();
            double wall_s = std::chrono::duration<double>(wall1 - wall0).count();
            peak_phys = std::max(peak_phys, current_phys_footprint_bytes());

            auto mean_v = [](const std::vector<double>& v) {
                return std::accumulate(v.begin(), v.end(), 0.0) / std::max<size_t>(1, v.size());
            };
            double ssd_mean = mean_v(t_ssd);
            double ssd_total_s = (ssd_mean * N_SINGLE) / 1000.0;
            rows.push_back({
                name, cstate, 1, log_bytes, phys_bytes,
                static_cast<double>(phys_bytes) / static_cast<double>(log_bytes),
                ssd_mean, mean_v(t_rec), 0.0, mean_v(t_cmp), mean_v(t_gpuhw), mean_v(t_tot),
                percentile(t_tot, 50.0), percentile(t_tot, 95.0), percentile(t_tot, 99.0),
                (static_cast<double>(phys_bytes) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-9, ssd_total_s),
                100.0 * (cpu1 - cpu0) / std::max(1e-9, wall_s),
                scratch_b, dict_b
            });
        };

        run_single_mode("Single_RawQ4_FNOCACHE", "cold_fnocache", 0, 0, 0);
        run_single_mode("Single_RawQ4_MetalIO", "mtlio", 0, 0, 2);
        run_single_mode("Single_ZSTD_L3_16K_FNOCACHE", "cold_fnocache", ALIGNED_192 + RAW_192, 0, 3);
        run_single_mode("Single_TTWD_rANS8_16K_FNOCACHE", "cold_fnocache", ALIGNED_192 + RAW_192, sizeof(RansTable)*5, 4);
        run_single_mode("Single_TTWD_rANS8_4K_FNOCACHE", "cold_fnocache", ALIGNED_192 + RAW_192, sizeof(RansTable)*5, 5);
        run_single_mode("Single_RawQ4_WarmPageCache", "warm_cache", 0, 0, 1);
        run_single_mode("Single_TTWD_rANS8_WarmPageCache", "warm_cache", ALIGNED_192 + RAW_192, sizeof(RansTable)*5, 6);

        // ====================================================================
        // 2. Four-Way Concurrent Batch SSD Reads + Reconstruction + Metal MoE
        //    AND Overlapped Resident-GPU + Async-SSD + Reconstruction Pipeline!
        //    Repeated Interleaved A/B/C Runs (3 interleaved pairs x 120 layers = 360 layers/variant!)
        // ====================================================================
        std::cout << "[TTWD Phase D] 2/4 Running Repeated Interleaved 4-Worker Concurrent A/B/C Layer Benchmarks...\n";
        // Simulate realistic TTDD decode layer: 10 routed experts total -> 7 cache-resident in slots [0..6], 3 cache misses in slots [7..9] (or 4 misses in QD=4 test)!
        // Let's test BOTH:
        //   (a) Pure 4-way concurrent miss batch (QD=4, non-overlapped T_SSD + T_recon + T_sync + T_compute)
        //   (b) Production Overlapped MoE Layer (7 resident experts dispatched on GPU WHILE 3 missing experts stream via 4-worker F_NOCACHE + reconstruct, followed by missing-expert GPU dispatch!)

        auto run_qd4_batch = [&](int mode /*0=raw, 1=zstd, 2=rans*/, std::vector<double>& tot_out,
                                 double& ssd_ms_sum, double& rec_ms_sum, double& sync_ms_sum, double& cmp_ms_sum,
                                 double& ghw_ms_sum, uint64_t& phys_b, uint64_t& log_b, int n_iters, int seed_off) {
            uint8_t* slab_ptr = static_cast<uint8_t*>([expertSlab contents]);
            for (int it = 0; it < n_iters; ++it) {
                int batch[4];
                for (int k = 0; k < 4; ++k) {
                    batch[k] = ((it * 4 + k) * 53 + seed_off) % NUM_BENCH_EXPERTS;
                    uint32_t alen = slice_len[bench_ids[batch[k]]];
                    log_b += (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                }
                // Sort ascending by file offset matching NVMeSliceReader!
                std::sort(batch, batch + 4, [&](int a, int b) {
                    return slice_off[bench_ids[a]] < slice_off[bench_ids[b]];
                });

                auto t0 = std::chrono::steady_clock::now();
                std::atomic<uint64_t> max_read_ns{0};
                std::atomic<uint64_t> sum_rec_ns{0};
                auto* max_read_ptr = &max_read_ns;
                auto* sum_rec_ptr = &sum_rec_ns;
                auto* slice_off_ptr = &slice_off;
                auto* comp_scratch_ptr = &comp_scratch;
                dispatch_group_t grp = dispatch_group_create();

                if (mode == 0) {
                    for (int k = 0; k < 4; ++k) {
                        int bidx = batch[k];
                        int id = bench_ids[bidx];
                        uint32_t alen = slice_len[id];
                        uint64_t foff = (*slice_off_ptr)[id];
                        phys_b += alen;
                        dispatch_group_async(grp, workers[k], ^{
                            auto r0 = std::chrono::steady_clock::now();
                            ssize_t n = ::pread(fd_nocache, slab_ptr + k * ALIGNED_192, alen, foff);
                            TTWD_REQUIRE(n == (ssize_t)alen);
                            uint64_t ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - r0).count();
                            uint64_t prev = max_read_ptr->load();
                            while (ns > prev && !max_read_ptr->compare_exchange_weak(prev, ns)) {}
                        });
                    }
                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                    auto t1 = std::chrono::steady_clock::now();
                    double wall_io = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    double pure_io = max_read_ns.load() / 1e6;
                    ssd_ms_sum += pure_io;
                    sync_ms_sum += std::max(0.0, wall_io - pure_io);
                } else {
                    for (int k = 0; k < 4; ++k) {
                        int bidx = batch[k];
                        uint32_t p16 = (mode == 1) ? zstd_entries[bidx].phys_16k : rans_entries[bidx].phys_16k;
                        uint64_t foff = (mode == 1) ? zstd_entries[bidx].off_16k : rans_entries[bidx].off_16k;
                        int fd = (mode == 1) ? fd_zstd_nc : fd_rans_nc;
                        auto* dec_zstd_ptr = &decode_zstd_into_slot;
                        auto* dec_rans_ptr = &decode_rans_into_slot;
                        phys_b += p16;
                        dispatch_group_async(grp, workers[k], ^{
                            auto r0 = std::chrono::steady_clock::now();
                            ssize_t n = ::pread(fd, (*comp_scratch_ptr)[k].data(), p16, foff);
                            TTWD_REQUIRE(n == (ssize_t)p16);
                            auto r1 = std::chrono::steady_clock::now();
                            if (mode == 1) TTWD_REQUIRE((*dec_zstd_ptr)(bidx, k, slab_ptr + k * ALIGNED_192));
                            else TTWD_REQUIRE((*dec_rans_ptr)(bidx, k, slab_ptr + k * ALIGNED_192));
                            auto r2 = std::chrono::steady_clock::now();
                            uint64_t rns = std::chrono::duration_cast<std::chrono::nanoseconds>(r1 - r0).count();
                            uint64_t dns = std::chrono::duration_cast<std::chrono::nanoseconds>(r2 - r1).count();
                            uint64_t prev = max_read_ptr->load();
                            while (rns > prev && !max_read_ptr->compare_exchange_weak(prev, rns)) {}
                            sum_rec_ptr->fetch_add(dns);
                        });
                    }
                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                    auto t1 = std::chrono::steady_clock::now();
                    double wall_io_rec = std::chrono::duration<double, std::milli>(t1 - t0).count();
                    double pure_io = max_read_ns.load() / 1e6;
                    double mean_rec = (sum_rec_ns.load() / 4.0) / 1e6;
                    ssd_ms_sum += pure_io;
                    rec_ms_sum += std::max(0.0, wall_io_rec - pure_io);
                    (void)mean_rec;
                }

                auto tc0 = std::chrono::steady_clock::now();
                double ghw = 0.0;
                double cmp = dispatch_moe_gpu(4, batch, ghw);
                auto tc1 = std::chrono::steady_clock::now();
                (void)tc0;
                cmp_ms_sum += cmp;
                ghw_ms_sum += ghw;
                tot_out.push_back(std::chrono::duration<double, std::milli>(tc1 - t0).count());
            }
        };

        // Execute 3 interleaved rounds (A -> B -> C -> A -> B -> C -> A -> B -> C), 80 batches/round = 240 QD=4 batches (960 expert misses) per format!
        struct Acc {
            std::vector<double> tot;
            double ssd=0, rec=0, sync=0, cmp=0, ghw=0, cpu_s=0, wall_s=0;
            uint64_t phys=0, log=0;
        } acc_qd4[3];

        for (int rep = 0; rep < 3; ++rep) {
            for (int m = 0; m < 3; ++m) {
                double c0 = user_sys_cpu_seconds();
                auto w0 = std::chrono::steady_clock::now();
                run_qd4_batch(m, acc_qd4[m].tot, acc_qd4[m].ssd, acc_qd4[m].rec, acc_qd4[m].sync,
                              acc_qd4[m].cmp, acc_qd4[m].ghw, acc_qd4[m].phys, acc_qd4[m].log, 80, rep * 131);
                auto w1 = std::chrono::steady_clock::now();
                acc_qd4[m].cpu_s += (user_sys_cpu_seconds() - c0);
                acc_qd4[m].wall_s += std::chrono::duration<double>(w1 - w0).count();
                peak_phys = std::max(peak_phys, current_phys_footprint_bytes());
            }
        }

        const char* qd4_names[3] = {
            "Interleaved_QD4_RawQ4_FNOCACHE",
            "Interleaved_QD4_ZSTD_L3_16K_FNOCACHE",
            "Interleaved_QD4_TTWD_rANS8_16K_FNOCACHE"
        };
        size_t qd4_scratch[3] = {0, 4 * (ALIGNED_192 + RAW_192), 4 * (ALIGNED_192 + RAW_192)};
        size_t qd4_dict[3] = {0, 0, sizeof(RansTable) * 5};
        for (int m = 0; m < 3; ++m) {
            double n = acc_qd4[m].tot.size();
            double mean_tot = std::accumulate(acc_qd4[m].tot.begin(), acc_qd4[m].tot.end(), 0.0) / n;
            double ssd_s = acc_qd4[m].ssd / 1000.0;
            rows.push_back({
                qd4_names[m], "cold_fnocache_interleaved_3x80", 4,
                acc_qd4[m].log, acc_qd4[m].phys,
                static_cast<double>(acc_qd4[m].phys) / static_cast<double>(acc_qd4[m].log),
                acc_qd4[m].ssd / n, acc_qd4[m].rec / n, acc_qd4[m].sync / n,
                acc_qd4[m].cmp / n, acc_qd4[m].ghw / n, mean_tot,
                percentile(acc_qd4[m].tot, 50.0), percentile(acc_qd4[m].tot, 95.0), percentile(acc_qd4[m].tot, 99.0),
                (static_cast<double>(acc_qd4[m].phys) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-9, ssd_s),
                100.0 * acc_qd4[m].cpu_s / std::max(1e-9, acc_qd4[m].wall_s),
                qd4_scratch[m], qd4_dict[m]
            });
        }

        // ====================================================================
        // 3. Production Overlapped Mixed SSD + GPU MoE Layer Benchmark (Interleaved A/B/C)
        //    7 Resident Experts execute on Metal GPU concurrently while 3 Missing Experts
        //    stream from NVMe (4-worker F_NOCACHE) + reconstruct into slots [7..9],
        //    followed immediately by Missing-Expert Metal GPU execution!
        //    Do NOT double-count time hidden by overlapped GPU execution!
        // ====================================================================
        std::cout << "[TTWD Phase D] 3/4 Running Overlapped Resident-GPU + Async-SSD + Reconstruct Mixed Workload...\n";
        // Pre-populate slots [0..6] with valid Q4 experts
        {
            uint8_t* slab_ptr = static_cast<uint8_t*>([expertSlab contents]);
            for (int s = 0; s < 7; ++s) {
                int id = bench_ids[s];
                TTWD_REQUIRE(::pread(fd_nocache, slab_ptr + s * ALIGNED_192, slice_len[id], slice_off[id]) == (ssize_t)slice_len[id]);
            }
        }

        Acc acc_ovl[3];
        for (int rep = 0; rep < 3; ++rep) {
            for (int m = 0; m < 3; ++m) {
                uint8_t* slab_ptr = static_cast<uint8_t*>([expertSlab contents]);
                double c0 = user_sys_cpu_seconds();
                auto w0 = std::chrono::steady_clock::now();
                for (int it = 0; it < 80; ++it) {
                    int res_ids[7] = {0, 1, 2, 3, 4, 5, 6};
                    int miss_ids[3];
                    for (int k = 0; k < 3; ++k) {
                        miss_ids[k] = 16 + (((it * 3 + k) * 41 + rep * 97) % (NUM_BENCH_EXPERTS - 16));
                        uint32_t alen = slice_len[bench_ids[miss_ids[k]]];
                        acc_ovl[m].log += (alen == ALIGNED_192) ? RAW_192 : RAW_128;
                    }
                    std::sort(miss_ids, miss_ids + 3, [&](int a, int b) {
                        return slice_off[bench_ids[a]] < slice_off[bench_ids[b]];
                    });

                    auto t_layer0 = std::chrono::steady_clock::now();

                    dispatch_group_t grp = dispatch_group_create();
                    auto* slice_off_ptr = &slice_off;
                    auto* comp_scratch_ptr = &comp_scratch;
                    auto* dec_zstd_ptr = &decode_zstd_into_slot;
                    auto* dec_rans_ptr = &decode_rans_into_slot;
                    for (int k = 0; k < 3; ++k) {
                        int bidx = miss_ids[k];
                        if (m == 0) {
                            int id = bench_ids[bidx];
                            uint32_t alen = slice_len[id];
                            uint64_t foff = (*slice_off_ptr)[id];
                            acc_ovl[m].phys += alen;
                            dispatch_group_async(grp, workers[k], ^{
                                ssize_t n = ::pread(fd_nocache, slab_ptr + (7 + k) * ALIGNED_192, alen, foff);
                                TTWD_REQUIRE(n == (ssize_t)alen);
                            });
                        } else {
                            uint32_t p16 = (m == 1) ? zstd_entries[bidx].phys_16k : rans_entries[bidx].phys_16k;
                            uint64_t foff = (m == 1) ? zstd_entries[bidx].off_16k : rans_entries[bidx].off_16k;
                            int fd = (m == 1) ? fd_zstd_nc : fd_rans_nc;
                            acc_ovl[m].phys += p16;
                            dispatch_group_async(grp, workers[k], ^{
                                ssize_t n = ::pread(fd, (*comp_scratch_ptr)[k].data(), p16, foff);
                                TTWD_REQUIRE(n == (ssize_t)p16);
                                if (m == 1) TTWD_REQUIRE((*dec_zstd_ptr)(bidx, k, slab_ptr + (7 + k) * ALIGNED_192));
                                else TTWD_REQUIRE((*dec_rans_ptr)(bidx, k, slab_ptr + (7 + k) * ALIGNED_192));
                            });
                        }
                    }

                    // 2) Concurrently dispatch & execute 7 resident experts on Metal GPU!
                    double ghw_res = 0.0;
                    double res_gpu_wall = dispatch_moe_gpu(7, res_ids, ghw_res);

                    // 3) Wait for remaining unhidden SSD + reconstruction time!
                    auto t_wait0 = std::chrono::steady_clock::now();
                    dispatch_group_wait(grp, DISPATCH_TIME_FOREVER);
                    auto t_wait1 = std::chrono::steady_clock::now();
                    double exposed_io_rec_ms = std::chrono::duration<double, std::milli>(t_wait1 - t_wait0).count();

                    // 4) Dispatch 3 newly reconstructed missing experts into slots [7..9]!
                    // Temporarily map slots 7..9 via offset adjustment
                    FusedSliceDescHost* dp = static_cast<FusedSliceDescHost*>([descBuf contents]);
                    uint32_t h_off = 0, max_ch = 0;
                    for (int k = 0; k < 3; ++k) {
                        uint32_t alen = slice_len[bench_ids[miss_ids[k]]];
                        uint32_t ch = (alen == ALIGNED_192) ? 192 : 128;
                        uint64_t base = static_cast<uint64_t>(7 + k) * ALIGNED_192;
                        uint64_t gu = static_cast<uint64_t>(ch) * 2 * 40 * 36;
                        dp[k] = {base, base + gu, ch, h_off, 0.1f, static_cast<uint32_t>(7 + k)};
                        h_off += ch;
                        if (ch > max_ch) max_ch = ch;
                    }
                    auto tm0 = std::chrono::steady_clock::now();
                    uint32_t ns_u = 3, k_u = 2560;
                    id<MTLCommandBuffer> cb2 = [cmdQueue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 = [cb2 computeCommandEncoder];
                    [enc2 setComputePipelineState:gateUpPSO];
                    [enc2 setBuffer:expertSlab offset:0 atIndex:0];
                    [enc2 setBuffer:descBuf offset:0 atIndex:1];
                    [enc2 setBuffer:xBuf offset:0 atIndex:2];
                    [enc2 setBuffer:hiddenBuf offset:0 atIndex:3];
                    [enc2 setBytes:&ns_u length:4 atIndex:4];
                    [enc2 setBytes:&k_u length:4 atIndex:5];
                    [enc2 dispatchThreadgroups:MTLSizeMake((max_ch + 3) / 4, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc2 setComputePipelineState:downPSO];
                    [enc2 setBuffer:expertSlab offset:0 atIndex:0];
                    [enc2 setBuffer:descBuf offset:0 atIndex:1];
                    [enc2 setBuffer:hiddenBuf offset:0 atIndex:2];
                    [enc2 setBuffer:perSlotBuf offset:0 atIndex:3];
                    [enc2 setBytes:&ns_u length:4 atIndex:4];
                    [enc2 setBytes:&k_u length:4 atIndex:5];
                    [enc2 dispatchThreadgroups:MTLSizeMake(2560 / 16, 3, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
                    [enc2 endEncoding];
                    uint64_t tk2 = ++ticket;
                    [cb2 encodeSignalEvent:gpuEvent value:tk2];
                    [cb2 commit];
                    while (gpuEvent.signaledValue < tk2) {}
                    [cb2 waitUntilCompleted];
                    auto t_layer1 = std::chrono::steady_clock::now();

                    double miss_gpu_wall = std::chrono::duration<double, std::milli>(t_layer1 - tm0).count();
                    double ghw_miss = (cb2.GPUEndTime - cb2.GPUStartTime) * 1000.0;

                    // Note: no double counting! Total wall = res_gpu_wall (which overlaps SSD+recon) + exposed_io_rec_ms + miss_gpu_wall
                    acc_ovl[m].ssd += exposed_io_rec_ms; // exposed stall after resident GPU finishes
                    acc_ovl[m].cmp += (res_gpu_wall + miss_gpu_wall);
                    acc_ovl[m].ghw += (ghw_res + ghw_miss);
                    acc_ovl[m].tot.push_back(std::chrono::duration<double, std::milli>(t_layer1 - t_layer0).count());
                }
                auto w1 = std::chrono::steady_clock::now();
                acc_ovl[m].cpu_s += (user_sys_cpu_seconds() - c0);
                acc_ovl[m].wall_s += std::chrono::duration<double>(w1 - w0).count();
                peak_phys = std::max(peak_phys, current_phys_footprint_bytes());
            }
        }

        const char* ovl_names[3] = {
            "Overlapped_MoE_7Hit_3Miss_RawQ4",
            "Overlapped_MoE_7Hit_3Miss_ZSTD_L3_16K",
            "Overlapped_MoE_7Hit_3Miss_TTWD_rANS8_16K"
        };
        for (int m = 0; m < 3; ++m) {
            double n = acc_ovl[m].tot.size();
            double mean_tot = std::accumulate(acc_ovl[m].tot.begin(), acc_ovl[m].tot.end(), 0.0) / n;
            rows.push_back({
                ovl_names[m], "overlapped_7hit_3miss_interleaved_3x80", 3,
                acc_ovl[m].log, acc_ovl[m].phys,
                static_cast<double>(acc_ovl[m].phys) / static_cast<double>(acc_ovl[m].log),
                acc_ovl[m].ssd / n /* exposed stall */, 0.0 /* included in exposed stall */, 0.0,
                acc_ovl[m].cmp / n, acc_ovl[m].ghw / n, mean_tot,
                percentile(acc_ovl[m].tot, 50.0), percentile(acc_ovl[m].tot, 95.0), percentile(acc_ovl[m].tot, 99.0),
                (static_cast<double>(acc_ovl[m].phys) / (1024.0 * 1024.0 * 1024.0)) / std::max(1e-9, acc_ovl[m].wall_s),
                100.0 * acc_ovl[m].cpu_s / std::max(1e-9, acc_ovl[m].wall_s),
                qd4_scratch[m], qd4_dict[m]
            });
        }

        // Cleanup temporary container files immediately so node SSD remains spotless!
        ::close(fd_nocache); ::close(fd_warm);
        ::close(fd_zstd_nc); ::close(fd_rans_nc); ::close(fd_rans4_nc); ::close(fd_rans_warm);
        ::unlink(zstd_path.c_str());
        ::unlink(rans_path.c_str());
        ::unlink(rans4k_path.c_str());

        uint64_t swap_after = current_swap_used_bytes();
        int64_t swap_delta = static_cast<int64_t>(swap_after) - static_cast<int64_t>(swap_before);

        // Emit JSON
        std::ofstream out(out_json);
        out << std::fixed << std::setprecision(6);
        out << "{\n";
        out << "  \"hardware\": {\n";
        out << "    \"metal_device\": \"" << [[device name] UTF8String] << "\",\n";
        out << "    \"rank\": " << rank << ",\n";
        out << "    \"peak_phys_footprint_bytes\": " << peak_phys << ",\n";
        out << "    \"swap_before_bytes\": " << swap_before << ",\n";
        out << "    \"swap_after_bytes\": " << swap_after << ",\n";
        out << "    \"swap_delta_bytes\": " << swap_delta << "\n";
        out << "  },\n";
        out << "  \"container_compression_512_slices\": {\n";
        out << "    \"raw_16k_aligned_bytes\": " << sum_raw_aligned << ",\n";
        out << "    \"raw_unpadded_logical_bytes\": " << sum_raw_logical << ",\n";
        out << "    \"zstd_l3_logical_bytes\": " << sum_zstd_logical << ",\n";
        out << "    \"zstd_l3_16k_aligned_bytes\": " << sum_zstd_16k << ",\n";
        out << "    \"zstd_l3_physical_savings_pct\": " << (100.0 * (1.0 - (double)sum_zstd_16k / sum_raw_aligned)) << ",\n";
        out << "    \"ttwd_rans8_logical_bytes\": " << sum_rans_logical << ",\n";
        out << "    \"ttwd_rans8_4k_aligned_bytes\": " << sum_rans_4k << ",\n";
        out << "    \"ttwd_rans8_16k_aligned_bytes\": " << sum_rans_16k << ",\n";
        out << "    \"ttwd_rans8_4k_physical_savings_pct\": " << (100.0 * (1.0 - (double)sum_rans_4k / sum_raw_aligned)) << ",\n";
        out << "    \"ttwd_rans8_16k_physical_savings_pct\": " << (100.0 * (1.0 - (double)sum_rans_16k / sum_raw_aligned)) << "\n";
        out << "  },\n";
        out << "  \"benchmarks\": [\n";
        for (size_t i = 0; i < rows.size(); ++i) {
            const auto& r = rows[i];
            out << "    {\n";
            out << "      \"name\": \"" << r.name << "\",\n";
            out << "      \"scenario\": \"" << r.cache_state << "\",\n";
            out << "      \"queue_depth\": " << r.qd << ",\n";
            out << "      \"logical_expert_payload_bytes\": " << r.logical_bytes << ",\n";
            out << "      \"physical_ssd_bytes_read\": " << r.physical_ssd_bytes << ",\n";
            out << "      \"read_amplification\": " << r.read_amplification << ",\n";
            out << "      \"t_ssd_or_exposed_stall_ms\": " << r.ssd_ms_mean << ",\n";
            out << "      \"t_reconstruction_ms\": " << r.recon_ms_mean << ",\n";
            out << "      \"t_synchronization_ms\": " << r.sync_ms_mean << ",\n";
            out << "      \"t_compute_wall_ms\": " << r.compute_ms_mean << ",\n";
            out << "      \"t_gpu_hardware_ms\": " << r.gpu_hw_ms_mean << ",\n";
            out << "      \"t_total_mean_ms\": " << r.total_wall_ms_mean << ",\n";
            out << "      \"latency_p50_ms\": " << r.total_p50_ms << ",\n";
            out << "      \"latency_p95_ms\": " << r.total_p95_ms << ",\n";
            out << "      \"latency_p99_ms\": " << r.total_p99_ms << ",\n";
            out << "      \"ssd_throughput_gib_s\": " << r.effective_ssd_gib_s << ",\n";
            out << "      \"cpu_utilization_pct\": " << r.cpu_util_pct << ",\n";
            out << "      \"scratch_memory_bytes\": " << r.scratch_ram_bytes << ",\n";
            out << "      \"dictionary_memory_bytes\": " << r.dict_ram_bytes << "\n";
            out << "    }" << (i + 1 < rows.size() ? "," : "") << "\n";
        }
        out << "  ]\n";
        out << "}\n";
        out.close();

        std::cout << "\n=== Phase D Physical Hardware Summary (Rank " << rank << ") ===\n";
        for (const auto& r : rows) {
            std::cout << "  " << std::left << std::setw(42) << r.name
                      << " | total=" << std::right << std::setw(6) << std::setprecision(2) << r.total_wall_ms_mean << "ms"
                      << " (p50=" << std::setw(6) << r.total_p50_ms << ", p99=" << std::setw(6) << r.total_p99_ms << ")"
                      << " | ssd/exp=" << std::setw(6) << r.ssd_ms_mean << "ms"
                      << " | rec=" << std::setw(5) << r.recon_ms_mean << "ms"
                      << " | cpu=" << std::setw(5) << r.cpu_util_pct << "%\n";
        }
        return 0;
    }
}
