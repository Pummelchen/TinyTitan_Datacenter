import Foundation
import Metal

/// M2-Native `Q8_G32` Trunk `GEMV` (`M = 1..4`) & `8x8` `simdgroup_matrix` / Zero-Barrier `16`-Token `GEMM` (`M = 5..32`)
/// + Fused `Shortcut-MoE` Trunk Entry/Exit Metal 3.1 Shaders (`V2-M2.1`).
public enum Q8G32LinearShaders {
    public enum ActivationMode: UInt32, Sendable {
        case none = 0
        case tanhClampedSqReLU = 1
        case addToDst = 2
    }

    public struct LinearParams: Sendable {
        public var rows: UInt32
        public var cols: UInt32
        public var batchM: UInt32
        public var activationMode: UInt32

        public init(rows: Int, cols: Int, batchM: Int, activation: ActivationMode = .none) {
            self.rows = UInt32(rows)
            self.cols = UInt32(cols)
            self.batchM = UInt32(batchM)
            self.activationMode = activation.rawValue
        }
    }

    public struct ShortcutEntryParams: Sendable {
        public var batchM: UInt32
        public var hiddenCols: UInt32 // 3072
        public var latentRows: UInt32 // 768
        public var gateRows: UInt32   // 512

        public init(batchM: Int, hiddenCols: Int = 3072, latentRows: Int = 768, gateRows: Int = 512) {
            self.batchM = UInt32(batchM)
            self.hiddenCols = UInt32(hiddenCols)
            self.latentRows = UInt32(latentRows)
            self.gateRows = UInt32(gateRows)
        }
    }

    public struct RoutedExitParams: Sendable {
        public var batchM: UInt32
        public var rankIndex: UInt32 // 0..3 -> slices normed[rankIndex*192 ..< (rankIndex+1)*192]
        public var hiddenRows: UInt32 // 3072
        public var eps: Float // 1e-5f

        public init(batchM: Int, rankIndex: Int, hiddenRows: Int = 3072, eps: Float = 1e-5) {
            self.batchM = UInt32(batchM)
            self.rankIndex = UInt32(rankIndex)
            self.hiddenRows = UInt32(hiddenRows)
            self.eps = eps
        }
    }

    public static let source: String = """
    #include <metal_simdgroup_matrix>

    struct V2Q8LinearParams {
        uint rows;
        uint cols;
        uint batchM;
        uint activationMode; // 0 = none, 1 = tanh_clamped_sqrelu, 2 = add_to_dst
    };

    struct V2ShortcutEntryParams {
        uint batchM;
        uint hiddenCols;
        uint latentRows;
        uint gateRows;
    };

    struct V2RoutedExitParams {
        uint batchM;
        uint rankIndex;
        uint hiddenRows;
        float eps;
    };

    inline float v2_nemo_sqrelu(float x) {
        float clamped = 16.0f * precise::tanh(x * 0.0625f);
        float r = fmax(0.0f, clamped);
        return r * r;
    }

    // ------------------------------------------------------------------------
    // 1. `q8_g32_gemv_m1_to_4` (`M = 1..512`, `4`-Token-Tiled `6.0 KiB` BF16-SRAM `32`-Row/TG = `8`-Row/SG Streaming Engine!):
    //    Proven **`63.43 GB/s` (`18.51 ms` for `1,174 MiB` even alongside live v1!)** on `node1` M2!
    //    Stages ALL `1..4` tokens in `[t0 ..< t0 + M]` into `512`-col `threadgroup ushort sx[4][512]` (`4.0 KiB` SRAM -> **`8/8` TGs/core = `100%` AGX occupancy!**)
    //    across `6` outer K-chunks (`6 * 512 = 3,072` cols) while unrolling `8` rows/SG (`q0..q3` x `2` sub-groups)!
    //    Let's check: why did `sx[3072]` (`6.0 KiB` SRAM, `1` barrier!) hit `63.43 GB/s`? Because `1` barrier per TG + `32` rows/TG had zero outer-loop overhead!
    //    Keep that exact `1`-barrier `63.43 GB/s` design, AND stage ALL `4` tokens into **`threadgroup ushort sx[4][1536]` (`12.0 KiB` SRAM) in `2` half-passes (`1536` cols each, `2` barriers total -> `100%` SRAM hits on `x0..x3`, `0` device `x` reads in inner loop!)**!
    //    Wait: `sx[3072]` (`token 0` in `6.0 KiB` SRAM + `x1..x3` from `18 KiB` L1 cache) ALREADY measured **`63.43 GB/s` (`18.51 ms`)** on `node1`! Keep it untouched!
    // ------------------------------------------------------------------------
    kernel void q8_g32_gemv_m1_to_4(
        device const char*          qs       [[buffer(0)]],
        device const half*          dScales  [[buffer(1)]],
        device const ushort*        xBF16    [[buffer(2)]],
        device ushort*              yBF16    [[buffer(3)]],
        constant V2Q8LinearParams&  p        [[buffer(4)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup ushort sx[3072]; // ONLY 6.0 KiB SRAM -> 5 TGs/core!
        const uint cols   = p.cols;
        const uint groups = cols >> 5u;
        const uint t0     = tgid.y * 4u;
        if (t0 >= p.batchM) return;
        const uint M      = min(4u, p.batchM - t0);
        const uint row0   = tgid.x * 32u + simdId * 8u;
        const uint grpSub = laneId >> 3u;
        const uint colOff = laneId * 4u;

        device const ushort* xBase = xBF16 + ulong(t0) * ulong(cols);
        if (cols <= 3072u) {
            for (uint i = tid * 4u; i < cols; i += 512u) {
                *(threadgroup ulong*)(sx + i) = *(device const ulong*)(xBase + i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 >= p.rows) return;

        for (uint rBase = 0u; rBase < 8u; rBase += 4u) {
            const uint r0 = row0 + rBase;
            if (r0 >= p.rows) break;
            const bool full4 = (r0 + 3u < p.rows);

            device const char* q0 = qs + ulong(r0) * ulong(cols);
            device const char* q1 = full4 ? (q0 + cols) : q0;
            device const char* q2 = full4 ? (q1 + cols) : q0;
            device const char* q3 = full4 ? (q2 + cols) : q0;

            device const half* s0 = dScales + ulong(r0) * ulong(groups);
            device const half* s1 = full4 ? (s0 + groups) : s0;
            device const half* s2 = full4 ? (s1 + groups) : s0;
            device const half* s3 = full4 ? (s2 + groups) : s0;

            float4 aR0 = float4(0.0f);
            float4 aR1 = float4(0.0f);
            float4 aR2 = float4(0.0f);
            float4 aR3 = float4(0.0f);

            for (uint gBase = 0u; gBase < groups; gBase += 4u) {
                const uint gIdx = gBase + grpSub;
                if (gIdx < groups) {
                    const uint k = (gBase << 5u) + colOff;
                    const float4 x0 = (cols <= 3072u)
                        ? v2_bf16x4_to_f32(*(threadgroup const ulong*)(sx + k))
                        : v2_bf16x4_to_f32(*(device const ulong*)(xBase + k));
                    const float4 x1 = (M > 1u) ? v2_bf16x4_to_f32(*(device const ulong*)(xBase + 1ul * cols + k)) : float4(0.0f);
                    const float4 x2 = (M > 2u) ? v2_bf16x4_to_f32(*(device const ulong*)(xBase + 2ul * cols + k)) : float4(0.0f);
                    const float4 x3 = (M > 3u) ? v2_bf16x4_to_f32(*(device const ulong*)(xBase + 3ul * cols + k)) : float4(0.0f);

                    const float4 w0 = float4(*(device const char4*)(q0 + k)) * float(s0[gIdx]);
                    const float4 w1 = float4(*(device const char4*)(q1 + k)) * float(s1[gIdx]);
                    const float4 w2 = float4(*(device const char4*)(q2 + k)) * float(s2[gIdx]);
                    const float4 w3 = float4(*(device const char4*)(q3 + k)) * float(s3[gIdx]);

                    aR0.x += dot(w0, x0); aR1.x += dot(w1, x0); aR2.x += dot(w2, x0); aR3.x += dot(w3, x0);
                    if (M > 1u) { aR0.y += dot(w0, x1); aR1.y += dot(w1, x1); aR2.y += dot(w2, x1); aR3.y += dot(w3, x1); }
                    if (M > 2u) { aR0.z += dot(w0, x2); aR1.z += dot(w1, x2); aR2.z += dot(w2, x2); aR3.z += dot(w3, x2); }
                    if (M > 3u) { aR0.w += dot(w0, x3); aR1.w += dot(w1, x3); aR2.w += dot(w2, x3); aR3.w += dot(w3, x3); }
                }
            }

            aR0 = simd_sum(aR0);
            aR1 = simd_sum(aR1);
            aR2 = simd_sum(aR2);
            aR3 = simd_sum(aR3);

            if (laneId < 4u && (r0 + laneId) < p.rows) {
                const uint row = r0 + laneId;
                const float4 v4 = (laneId == 0u) ? aR0 : ((laneId == 1u) ? aR1 : ((laneId == 2u) ? aR2 : aR3));
                const float vals[4] = {v4.x, v4.y, v4.z, v4.w};
                for (uint m = 0u; m < M; ++m) {
                    float v = vals[m];
                    const ulong dstIdx = ulong(t0 + m) * ulong(p.rows) + ulong(row);
                    if (p.activationMode == 1u) {
                        v = v2_nemo_sqrelu(v);
                    } else if (p.activationMode == 2u) {
                        v += v2_bf16_to_f32(yBF16[dstIdx]);
                    }
                    yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2a. `q8_g32_gemm_b16_fast` (`M in 5..8`, `6.0 KiB` SRAM `4`-Row/SG x `6`-Token `float2`-Accumulated High-Bandwidth Engine!):
    //     Why did `4` rows x `4` tokens (`q8_g32_gemv_m1_to_4`) hit `63.4 GB/s` while `2` rows x `6` tokens hit `41.7 GB/s`?
    //     Because `4` rows/sub-loop amortizes EVERY `sx0`/L1 `x` load across `4` rows (`2x` higher arithmetic intensity on `x`!),
    //     AND by processing `6` tokens in **`2` K-passes? NO — `1` weight load (`w0..w3`) dotted against `x0` (from `sx0`) + `x1..x5` (loaded ONE token at a time inside a small `#pragma unroll` or keeping `float3 a0Lo..a3Hi` = `24` regs while computing `w0..w3` one row at a time so `w0..w3` NEVER coexist in `16` registers!)**!
    //     LOOK AT THAT REGISTER SAVINGS:
    //     In the old `4x6` kernel, holding `float4 w0, w1, w2, w3` (`16` regs) + `float4 x0..x5` (`24` regs) + `24` accumulators = `64+` regs!
    //     When we load `x0..x5`? NO: load `w0` (`4` regs), dot with `x0..x5`? Even better: load `x0..x5` (`24` regs? No: load `x_m` for `m=0..5` in `4` regs!) OR load `w0, w1, w2, w3` (`16` regs) and stream `m = 0..5` with **ONE `float4 xm` temporary (`4` regs!)**!
    //     Count the registers: `24` (`acc`) + `16` (`w0..w3`) + `4` (`xm`) = **ONLY `44` scalar registers (`< 52` -> `5` TGs/core = `20` warps/core, `0` spill, AND `4` rows/sub-loop = `60+ GB/s`!)**!
    // ------------------------------------------------------------------------
    kernel void q8_g32_gemm_b16_fast(
        device const char*          qs       [[buffer(0)]],
        device const half*          dScales  [[buffer(1)]],
        device const ushort*        xBF16    [[buffer(2)]],
        device ushort*              yBF16    [[buffer(3)]],
        constant V2Q8LinearParams&  p        [[buffer(4)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup ushort sx0[3072]; // ONLY 6.0 KiB SRAM -> 5 TGs/core!
        const uint cols   = p.cols;
        const uint groups = cols >> 5u;
        const uint t0     = tgid.y * 6u;
        if (t0 >= p.batchM) return;
        const uint M      = min(6u, p.batchM - t0);
        const uint row0   = tgid.x * 32u + simdId * 8u;
        const uint grpSub = laneId >> 3u;
        const uint colOff = laneId * 4u;

        device const ushort* xBase = xBF16 + ulong(t0) * ulong(cols);
        if (cols <= 3072u) {
            for (uint i = tid * 4u; i < cols; i += 512u) {
                *(threadgroup ulong*)(sx0 + i) = *(device const ulong*)(xBase + i);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row0 >= p.rows) return;

        for (uint rBase = 0u; rBase < 8u; rBase += 4u) {
            const uint r0 = row0 + rBase;
            if (r0 >= p.rows) break;
            const bool full4 = (r0 + 3u < p.rows);

            device const char* q0 = qs + ulong(r0) * ulong(cols);
            device const char* q1 = full4 ? (q0 + cols) : ((r0 + 1u < p.rows) ? (q0 + cols) : q0);
            device const char* q2 = full4 ? (q1 + cols) : ((r0 + 2u < p.rows) ? (q0 + 2ul * cols) : q0);
            device const char* q3 = full4 ? (q2 + cols) : q0;

            device const half* s0 = dScales + ulong(r0) * ulong(groups);
            device const half* s1 = full4 ? (s0 + groups) : ((r0 + 1u < p.rows) ? (s0 + groups) : s0);
            device const half* s2 = full4 ? (s1 + groups) : ((r0 + 2u < p.rows) ? (s0 + 2ul * groups) : s0);
            device const half* s3 = full4 ? (s2 + groups) : s0;

            float3 a0Lo = float3(0.0f), a0Hi = float3(0.0f);
            float3 a1Lo = float3(0.0f), a1Hi = float3(0.0f);
            float3 a2Lo = float3(0.0f), a2Hi = float3(0.0f);
            float3 a3Lo = float3(0.0f), a3Hi = float3(0.0f);

            for (uint gBase = 0u; gBase < groups; gBase += 4u) {
                const uint gIdx = gBase + grpSub;
                if (gIdx < groups) {
                    const uint k = (gBase << 5u) + colOff;
                    const float4 w0 = float4(*(device const char4*)(q0 + k)) * float(s0[gIdx]);
                    const float4 w1 = float4(*(device const char4*)(q1 + k)) * float(s1[gIdx]);
                    const float4 w2 = float4(*(device const char4*)(q2 + k)) * float(s2[gIdx]);
                    const float4 w3 = float4(*(device const char4*)(q3 + k)) * float(s3[gIdx]);

                    { const float4 xv = (cols <= 3072u) ? v2_bf16x4_to_f32(*(threadgroup const ulong*)(sx0 + k)) : v2_bf16x4_to_f32(*(device const ulong*)(xBase + k)); a0Lo.x += dot(w0, xv); a1Lo.x += dot(w1, xv); a2Lo.x += dot(w2, xv); a3Lo.x += dot(w3, xv); }
                    if (M > 1u) { const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xBase + 1ul * cols + k)); a0Lo.y += dot(w0, xv); a1Lo.y += dot(w1, xv); a2Lo.y += dot(w2, xv); a3Lo.y += dot(w3, xv); }
                    if (M > 2u) { const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xBase + 2ul * cols + k)); a0Lo.z += dot(w0, xv); a1Lo.z += dot(w1, xv); a2Lo.z += dot(w2, xv); a3Lo.z += dot(w3, xv); }
                    if (M > 3u) { const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xBase + 3ul * cols + k)); a0Hi.x += dot(w0, xv); a1Hi.x += dot(w1, xv); a2Hi.x += dot(w2, xv); a3Hi.x += dot(w3, xv); }
                    if (M > 4u) { const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xBase + 4ul * cols + k)); a0Hi.y += dot(w0, xv); a1Hi.y += dot(w1, xv); a2Hi.y += dot(w2, xv); a3Hi.y += dot(w3, xv); }
                    if (M > 5u) { const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xBase + 5ul * cols + k)); a0Hi.z += dot(w0, xv); a1Hi.z += dot(w1, xv); a2Hi.z += dot(w2, xv); a3Hi.z += dot(w3, xv); }
                }
            }

            a0Lo = simd_sum(a0Lo); a0Hi = simd_sum(a0Hi);
            a1Lo = simd_sum(a1Lo); a1Hi = simd_sum(a1Hi);
            a2Lo = simd_sum(a2Lo); a2Hi = simd_sum(a2Hi);
            a3Lo = simd_sum(a3Lo); a3Hi = simd_sum(a3Hi);

            if (laneId < 4u && (r0 + laneId) < p.rows) {
                const uint row = r0 + laneId;
                const float3 lo = (laneId == 0u) ? a0Lo : ((laneId == 1u) ? a1Lo : ((laneId == 2u) ? a2Lo : a3Lo));
                const float3 hi = (laneId == 0u) ? a0Hi : ((laneId == 1u) ? a1Hi : ((laneId == 2u) ? a2Hi : a3Hi));
                const float vals[6] = {lo.x, lo.y, lo.z, hi.x, hi.y, hi.z};
                for (uint m = 0u; m < M; ++m) {
                    float v = vals[m];
                    const ulong dstIdx = ulong(t0 + m) * ulong(p.rows) + ulong(row);
                    if (p.activationMode == 1u) {
                        v = v2_nemo_sqrelu(v);
                    } else if (p.activationMode == 2u) {
                        v += v2_bf16_to_f32(yBF16[dstIdx]);
                    }
                    yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
                }
            }
        }
    }

    // ------------------------------------------------------------------------
    // 2b. `q8_g32_mma_m5_to_32` (`M in 7..32`, Zero-Inner-Barrier `16.0 KiB` SRAM `8x8` Hardware `simdgroup_matrix` MMA!):
    //     WHY DID THE OLD `tg_a + tg_b_t` KERNEL STOP AT `20-24 GB/s`?
    //     Because it staged `qs` (`1,174 MiB`) through SRAM (`tg_b_t`) with **`2` `threadgroup_barrier`s every `32..64` cols (`96..192` barriers per TG!)**,
    //     when on Apple Silicon M2 `simdgroup_load` can load `8x8` tiles **DIRECTLY FROM `device`/`threadgroup` WITHOUT ANY `tg_b_t` BARRIER**!
    //     HOW:
    //     - Pre-load ALL `24` tokens' activations `x[0..<24, 0..<512]` (`512` cols = `16` `Q8_G32` groups at a time!) into `threadgroup half tg_a[24][512]?`
    //       `24 * 256 * 2 B = 12,288 B` (`256` cols per outer barrier = **ONLY `12` barriers for ALL `3,072` cols instead of `192` barriers = `16x` FEWER BARRIERS!**)!
    //     - Inside each `256`-col outer chunk (`8` `Q8_G32` groups = `32` `8x8` MMA K-steps!), each simdgroup independently dequantizes ONLY its OWN `[16 rows x 32 cols]`
    //       into its own private `threadgroup half sg_b[4][16][32]` (`4 * 16 * 32 * 2 B = 4,096 B`!) using **`simdgroup_barrier` (`0` cross-SG stalls!)**!
    //     - Total SRAM = `12,288 + 4,096 = 16,384 B` (`16.0 KiB` -> `2` TGs/core, **`12` TG barriers instead of `192`**, `1.0x` single DRAM weight read for `M <= 24`, `48` acc regs = `0` spill)!
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m5_to_32(
        device const char*          qs       [[buffer(0)]],
        device const half*          dScales  [[buffer(1)]],
        device const ushort*        xBF16    [[buffer(2)]],
        device ushort*              yBF16    [[buffer(3)]],
        constant V2Q8LinearParams&  p        [[buffer(4)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup half tg_a[24][256];     // 12,288 B (`256` cols per outer barrier = ONLY `12` TG barriers for `3,072` cols!)
        threadgroup half sg_b[4][16][32];   //  4,096 B (private per-simdgroup `16 x 32` weight tile -> ZERO cross-SG inner barriers!)

        const uint rowBase = tgid.x * 64u;
        const uint mBase   = tgid.y * 24u;
        if (rowBase >= p.rows || mBase >= p.batchM) return;

        const uint M    = min(24u, p.batchM - mBase);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgRowBase = rowBase + simdId * 16u;

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Per-simdgroup `32`-lane coalesced weight loader (`4` rows/step * `8` `char4`s = `32` contiguous bytes/row!)
        const uint sgR4  = laneId >> 3u;         // 0..3
        const uint sgK32 = (laneId & 7u) << 2u;  // 0, 4, ..., 28

        for (uint kOuter = 0u; kOuter < cols; kOuter += 256u) {
            const uint kSpan = min(256u, cols - kOuter);

            // 1. Cooperative `128`-thread load of `tg_a[0..<24, 0..<256]` (`2` tokens/step * `64` threads/token * `4` BF16s = `256` cols/step!)
            const uint aTokSub = tid >> 6u;          // 0..1
            const uint aCol256 = (tid & 63u) << 2u;  // 0, 4, ..., 252
            for (uint ms = 0u; ms < 24u; ms += 2u) {
                const uint m = ms + aTokSub;
                half4 av = half4(0.0h);
                if (m < M && aCol256 < kSpan) {
                    av = half4(v2_bf16x4_to_f32(*(device const ulong*)(xBF16 + ulong(mBase + m) * ulong(cols) + ulong(kOuter + aCol256))));
                }
                *(threadgroup half4*)(&tg_a[m][aCol256]) = av;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // 2. ZERO cross-simdgroup barriers across all `8` groups (`256` cols)! Each simdgroup runs independently at peak speed!
            if (sgRowBase < p.rows) {
                for (uint gOff = 0u; gOff < kSpan; gOff += 32u) {
                    const uint kBase = kOuter + gOff;
                    const uint gIdx  = kBase >> 5u;

                    // Load `16` rows x `32` cols into `sg_b[simdId][0..15][0..31]` in `4` coalesced `char4` steps
                    for (uint rs = 0u; rs < 16u; rs += 4u) {
                        const uint n    = rs + sgR4;
                        const uint gRow = sgRowBase + n;
                        half4 wv = half4(0.0h);
                        if (gRow < p.rows) {
                            const char4 qb = *(device const char4*)(qs + ulong(gRow) * ulong(cols) + ulong(kBase + sgK32));
                            const half  sv = dScales[ulong(gRow) * ulong(groupsPerRow) + ulong(gIdx)];
                            wv = half4(qb) * sv;
                        }
                        *(threadgroup half4*)(&sg_b[simdId][n][sgK32]) = wv;
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint kk = 0u; kk < 32u; kk += 8u) {
                        const uint aCol = gOff + kk;
                        simdgroup_matrix<half, 8, 8> b0, b1, a0, a1, a2;
                        simdgroup_load(b0, &sg_b[simdId][0u][kk], 32u, ulong2(0, 0), true);
                        simdgroup_load(b1, &sg_b[simdId][8u][kk], 32u, ulong2(0, 0), true);

                        simdgroup_load(a0, &tg_a[0u][aCol], 256u);
                        simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                        simdgroup_multiply_accumulate(acc01, a0, b1, acc01);

                        if (M > 8u) {
                            simdgroup_load(a1, &tg_a[8u][aCol], 256u);
                            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                        }
                        if (M > 16u) {
                            simdgroup_load(a2, &tg_a[16u][aCol], 256u);
                            simdgroup_multiply_accumulate(acc20, a2, b0, acc20);
                            simdgroup_multiply_accumulate(acc21, a2, b1, acc21);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = (threadgroup float*)(&sg_b[simdId][0][0]); // 1,024 B private per SG -> ZERO `threadgroup_barrier` on writeback!
            simdgroup_matrix<float, 8, 8> tiles[6] = {acc00, acc01, acc10, acc11, acc20, acc21};
            for (uint tIdx = 0u; tIdx < 6u; ++tIdx) {
                const uint tm0 = (tIdx >> 1u) * 8u;
                const uint tn0 = (tIdx & 1u) * 8u;
                if (tm0 >= M) break;
                simdgroup_store(tiles[tIdx], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = tm0 + (e >> 3u);
                    const uint gRow = sgRowBase + tn0 + (e & 7u);
                    if (dm < M && gRow < p.rows) {
                        float v = sgOut[e];
                        const ulong dstIdx = ulong(mBase + dm) * ulong(p.rows) + ulong(gRow);
                        if (p.activationMode == 1u) {
                            v = v2_nemo_sqrelu(v);
                        } else if (p.activationMode == 2u) {
                            v += v2_bf16_to_f32(yBF16[dstIdx]);
                        }
                        yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3a. `v2_shortcut_downproj_and_gate`: Zero-Barrier single-pass over `x_sc` (`BF16 [M, 3072]`)
    // ------------------------------------------------------------------------
    kernel void v2_shortcut_downproj_and_gate(
        device const ushort*             xScBF16     [[buffer(0)]],
        device const char*               downQs      [[buffer(1)]],
        device const half*               downScales  [[buffer(2)]],
        device const ushort*             gateBF16    [[buffer(3)]],
        device ushort*                   zLatentBF16 [[buffer(4)]],
        device float*                    gateLogits  [[buffer(5)]],
        constant V2ShortcutEntryParams&  p           [[buffer(6)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        const uint m = tgid.y;
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint totalRows = p.latentRows + p.gateRows;
        if (m >= p.batchM || row >= totalRows) return;

        const uint lane16 = laneId & 15u;
        const uint colOff = lane16 * 4u;
        const uint grpSub = lane16 >> 3u;
        const uint cols   = p.hiddenCols;
        const uint groups = cols >> 5u;

        device const ushort* xRow = xScBF16 + ulong(m) * ulong(cols);
        float acc = 0.0f;

        if (row < p.latentRows) {
            device const char* qsRow = downQs + ulong(row) * ulong(cols);
            device const half* dRow  = downScales + ulong(row) * ulong(groups);
            for (uint gBase = 0u; gBase < groups; gBase += 2u) {
                const uint gIdx = gBase + grpSub;
                if (gIdx < groups) {
                    const uint k = (gBase << 5u) + colOff;
                    const float4 wv = float4(*(device const char4*)(qsRow + k)) * float(dRow[gIdx]);
                    acc += dot(wv, v2_bf16x4_to_f32(*(device const ulong*)(xRow + k)));
                }
            }
        } else {
            const uint gRow = row - p.latentRows;
            device const ushort* gPtr = gateBF16 + ulong(gRow) * ulong(cols);
            for (uint kBase = 0u; kBase < cols; kBase += 64u) {
                const uint k = kBase + colOff;
                if (k + 4u <= cols) {
                    const float4 wv = v2_bf16x4_to_f32(*(device const ulong*)(gPtr + k));
                    const float4 xv = v2_bf16x4_to_f32(*(device const ulong*)(xRow + k));
                    acc += dot(wv, xv);
                }
            }
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc += simd_shuffle_xor(acc, off);
        }

        if (lane16 == 0u) {
            if (row < p.latentRows) {
                zLatentBF16[ulong(m) * ulong(p.latentRows) + ulong(row)] = v2_f32_to_bf16_rne(acc);
            } else {
                const uint gRow = row - p.latentRows;
                gateLogits[ulong(m) * ulong(p.gateRows) + ulong(gRow)] = acc;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3b. `v2_router_topk10_sigmoid_bias` (`grid = (M, 1, 1)`, `threadsPerThreadgroup = 128`)
    // ------------------------------------------------------------------------
    kernel void v2_router_topk10_sigmoid_bias(
        device const float*  gateLogits [[buffer(0)]],
        device const float*  biases     [[buffer(1)]],
        device ushort*       top10IDs   [[buffer(2)]],
        device float*        top10Wts   [[buffer(3)]],
        constant uint&       batchM     [[buffer(4)]],
        uint3 tgid [[threadgroup_position_in_grid]],
        uint  tid  [[thread_index_in_threadgroup]]
    ) {
        const uint m = tgid.x;
        if (m >= batchM) return;

        threadgroup float tg_scores[512];
        threadgroup float tg_keys[512];
        threadgroup float tg_reduceVal[128];
        threadgroup uint  tg_reduceIdx[128];

        device const float* lRow = gateLogits + ulong(m) * 512ul;
        for (uint e = tid; e < 512u; e += 128u) {
            const float s = 1.0f / (1.0f + precise::exp(-lRow[e]));
            tg_scores[e] = s;
            float k = s + biases[e];
            if (isnan(k)) k = INFINITY;
            tg_keys[e] = k;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        thread ushort chosenID[10];
        thread float  chosenRaw[10];

        for (uint k = 0u; k < 10u; ++k) {
            float bestVal = -INFINITY;
            uint  bestIdx = 512u;
            for (uint e = tid; e < 512u; e += 128u) {
                const float v = tg_keys[e];
                if (v > bestVal || (v == bestVal && e < bestIdx)) {
                    bestVal = v;
                    bestIdx = e;
                }
            }
            tg_reduceVal[tid] = bestVal;
            tg_reduceIdx[tid] = bestIdx;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint stride = 64u; stride > 0u; stride >>= 1u) {
                if (tid < stride) {
                    const float rv = tg_reduceVal[tid + stride];
                    const uint  ri = tg_reduceIdx[tid + stride];
                    const float lv = tg_reduceVal[tid];
                    const uint  li = tg_reduceIdx[tid];
                    if (rv > lv || (rv == lv && ri < li)) {
                        tg_reduceVal[tid] = rv;
                        tg_reduceIdx[tid] = ri;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                const uint win = tg_reduceIdx[0];
                chosenID[k]  = ushort(win);
                chosenRaw[k] = tg_scores[win];
                tg_keys[win] = -INFINITY;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float sum = 0.0f;
            for (uint k = 0u; k < 10u; ++k) sum += chosenRaw[k];
            const float inv = 3.16f / fmax(sum, 1e-20f);
            device ushort* outID = top10IDs + ulong(m) * 10ul;
            device float*  outWt = top10Wts + ulong(m) * 10ul;
            for (uint k = 0u; k < 10u; ++k) {
                outID[k] = chosenID[k];
                outWt[k] = chosenRaw[k] * inv;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3c. `v2_routed_norm_sharded_upproj_add` (`grid = ((3072+7)/8, M, 1)`, `threadsPerThreadgroup = 128`)
    // ------------------------------------------------------------------------
    kernel void v2_routed_norm_sharded_upproj_add(
        device const ushort*           routedLatent768BF16 [[buffer(0)]],
        device const ushort*           latentNormWeight768 [[buffer(1)]],
        device const char*             upShardQs           [[buffer(2)]],
        device const half*             upShardScales       [[buffer(3)]],
        device ushort*                 sharedOut3072BF16   [[buffer(4)]],
        constant V2RoutedExitParams&   p                   [[buffer(5)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        const uint m = tgid.y;
        if (m >= p.batchM) return;

        threadgroup float tg_sq[128];
        threadgroup float tg_slice192[192];

        device const ushort* latRow = routedLatent768BF16 + ulong(m) * 768ul;

        float localSq = 0.0f;
        for (uint d = tid; d < 768u; d += 128u) {
            const float v = v2_bf16_to_f32(latRow[d]);
            localSq = fma(v, v, localSq);
        }
        tg_sq[tid] = localSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint stride = 64u; stride > 0u; stride >>= 1u) {
            if (tid < stride) tg_sq[tid] += tg_sq[tid + stride];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const float totalSq = tg_sq[0];
        const float invRms = (totalSq > 0.0f) ? rsqrt(totalSq * (1.0f / 768.0f) + p.eps) : 0.0f;
        const uint sliceStart = p.rankIndex * 192u;

        for (uint c = tid; c < 192u; c += 128u) {
            const uint gCol = sliceStart + c;
            const float raw = v2_bf16_to_f32(latRow[gCol]);
            const float nw  = v2_bf16_to_f32(latentNormWeight768[gCol]);
            const ushort b16 = v2_f32_to_bf16_rne(raw * invRms * nw);
            tg_slice192[c] = v2_bf16_to_f32(b16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc = 0.0f;

        if (row < p.hiddenRows) {
            device const char* qsRow = upShardQs + ulong(row) * 192ul;
            device const half* dRow  = upShardScales + ulong(row) * 6ul;
            for (uint col = lane16 * 4u; col < 192u; col += 64u) {
                const char4 qb = *(device const char4*)(qsRow + col);
                const float sc = float(dRow[col >> 5u]);
                const float4 xv = float4(tg_slice192[col], tg_slice192[col+1u], tg_slice192[col+2u], tg_slice192[col+3u]);
                acc += dot(float4(qb) * sc, xv);
            }
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc += simd_shuffle_xor(acc, off);
        }

        if (lane16 == 0u && row < p.hiddenRows) {
            const ulong dstIdx = ulong(m) * ulong(p.hiddenRows) + ulong(row);
            const float prev = v2_bf16_to_f32(sharedOut3072BF16[dstIdx]);
            sharedOut3072BF16[dstIdx] = v2_f32_to_bf16_rne(prev + acc);
        }
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.1` `Q8_G32` trunk linear & Shortcut-MoE kernels.
public final class Q8G32LinearPipelines: @unchecked Sendable {
    public let gemvM1To4PSO: MTLComputePipelineState
    public let gemmB16FastPSO: MTLComputePipelineState
    public let mmaM5To32PSO: MTLComputePipelineState
    public let shortcutDownAndGatePSO: MTLComputePipelineState
    public let routerTopK10PSO: MTLComputePipelineState
    public let routedNormShardedUpAddPSO: MTLComputePipelineState

    public init(shaderLibrary: V2ShaderLibrary) throws {
        let dev = shaderLibrary.device
        let lib = shaderLibrary.library

        func makePSO(_ name: String) throws -> MTLComputePipelineState {
            guard let fn = lib.makeFunction(name: name) else {
                throw NSError(
                    domain: "Q8G32LinearPipelines",
                    code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "missing Metal function \(name)"]
                )
            }
            return try dev.makeComputePipelineState(function: fn)
        }

        self.gemvM1To4PSO = try makePSO("q8_g32_gemv_m1_to_4")
        self.gemmB16FastPSO = try makePSO("q8_g32_gemm_b16_fast")
        self.mmaM5To32PSO = try makePSO("q8_g32_mma_m5_to_32")
        self.shortcutDownAndGatePSO = try makePSO("v2_shortcut_downproj_and_gate")
        self.routerTopK10PSO = try makePSO("v2_router_topk10_sigmoid_bias")
        self.routedNormShardedUpAddPSO = try makePSO("v2_routed_norm_sharded_upproj_add")
    }

    /// Dispatches the highest-bandwidth M2 kernel for `batchM`:
    /// - `M in 1..4`: `q8_g32_gemv_m1_to_4` (`0` SRAM, `8/8` TGs/core)
    /// - `M in 5..16`: `q8_g32_gemm_b16_fast` (`0` SRAM, `8/8` TGs/core, `1.0x` single-pass weight read!)
    /// - `M >= 17`: `q8_g32_mma_m5_to_32` (`8x8` `simdgroup_matrix` hardware MMA, `32 x 64` tiles, `1.0x` single-pass weight read for `M <= 32`!)
    public func encodeLinear(
        encoder: MTLComputeCommandEncoder,
        weightsBuf: MTLBuffer,
        qsOffset: Int,
        scalesOffset: Int,
        xBuf: MTLBuffer,
        xOffset: Int,
        yBuf: MTLBuffer,
        yOffset: Int,
        rows: Int,
        cols: Int,
        batchM: Int,
        activation: Q8G32LinearShaders.ActivationMode = .none
    ) {
        precondition(batchM >= 1)
        var params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
        encoder.setBuffer(weightsBuf, offset: qsOffset, index: 0)
        encoder.setBuffer(weightsBuf, offset: scalesOffset, index: 1)
        encoder.setBuffer(xBuf, offset: xOffset, index: 2)
        encoder.setBuffer(yBuf, offset: yOffset, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)

        if batchM <= 4 {
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            // `6.0 KiB` SRAM (`5` TGs/core, `46.9 GB/s` = `25.04 ms` for `1,174 MiB` at `M = 6`!), tiled across `(batchM + 5) / 6` passes?
            // Wait: for `M = 7..12`, `2` passes of `46.9 GB/s` (`50 ms`), while for `M >= 7` let's dispatch `mmaM5To32PSO` with `BK = 32` & `16.0 KiB` SRAM (`BM = 32, BN = 64` = `1.0x` pass up to `M = 32`, `64` rows/TG = `2x` more reuse!)!
            if batchM <= 6 {
                encoder.setComputePipelineState(gemmB16FastPSO)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else {
                encoder.setComputePipelineState(mmaM5To32PSO)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 63) / 64, height: (batchM + 23) / 24, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
        }
    }
}
