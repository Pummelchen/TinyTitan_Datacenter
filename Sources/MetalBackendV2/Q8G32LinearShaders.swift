import Foundation
import Metal

/// M2-native `Q8_G32` trunk GEMV (`M = 1..4`) and 8x8 `simdgroup_matrix`
/// GEMM (`M = 5..32`), plus the fused Shortcut-MoE entry/exit kernels.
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
    #include <metal_stdlib>
    #include <metal_simdgroup_matrix>
    using namespace metal;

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

    // A 16-byte uint4 load is the MSL-safe equivalent of a char16 load:
    // Metal standard vector types have at most four components.
    inline float v2_dot16_q8(uint4 raw, threadgroup const float* x) {
        const char4 q0 = as_type<char4>(raw.x);
        const char4 q1 = as_type<char4>(raw.y);
        const char4 q2 = as_type<char4>(raw.z);
        const char4 q3 = as_type<char4>(raw.w);
        const float4 x0 = *(threadgroup const float4*)(x + 0u);
        const float4 x1 = *(threadgroup const float4*)(x + 4u);
        const float4 x2 = *(threadgroup const float4*)(x + 8u);
        const float4 x3 = *(threadgroup const float4*)(x + 12u);
        return dot(float4(q0), x0) + dot(float4(q1), x1)
             + dot(float4(q2), x2) + dot(float4(q3), x3);
    }

    // ------------------------------------------------------------------------
    // 1. q8_g32_gemv_m1_to_4: eight output rows/TG, two rows/SG, 16 lanes/row.
    //    X is staged as FP32 in 512-column tiles (8 KiB/TG). Each lane loads
    //    16 Q8 weights per 256-column step and applies that group's scale in
    //    the step, before the isolated 16-lane reduction.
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
        threadgroup float tg_x[4][512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        const uint t0 = tgid.y * 4u;
        if (t0 >= p.batchM) return;
        const uint M = min(4u, p.batchM - t0);
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        float acc2 = 0.0f;
        float acc3 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);

            // Four iterations per thread stage four BF16s at a time. The
            // scalar fallback also zero-fills partial tiles and inactive rows.
            for (uint idx = tid; idx < 512u; idx += 128u) {
                const uint m = idx >> 7u;
                const uint col = (idx & 127u) << 2u;
                if (m < M && (col + 4u <= kSpan)) {
                    const ulong packed = *(device const ulong*)(
                        xBF16 + ulong(t0 + m) * ulong(cols) + ulong(tileBase + col));
                    *(threadgroup float4*)(&tg_x[m][col]) = v2_bf16x4_to_f32(packed);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        float v = 0.0f;
                        if (m < M && (col + j < kSpan)) {
                            v = v2_bf16_to_f32(xBF16[
                                ulong(t0 + m) * ulong(cols) + ulong(tileBase + col + j)]);
                        }
                        ((threadgroup float*)&tg_x[m][col])[j] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint safeRow = (row < p.rows) ? row : 0u;
            for (uint sub = 0u; sub < 512u; sub += 256u) {
                const uint col = tileBase + sub + lane16 * 16u;
                const uint safeCol = (col < cols) ? col : 0u;
                const bool valid = (row < p.rows) && (col < cols);
                uint4 raw = uint4(0u);
                float scale = 0.0f;
                if (valid) {
                    raw = *(device const uint4*)(qs + ulong(safeRow) * ulong(cols) + ulong(safeCol));
                    scale = float(dScales[ulong(safeRow) * ulong(groups) + ulong(safeCol >> 5u)]);
                }

                if (M > 0u) {
                    acc0 = fma(v2_dot16_q8(raw, &tg_x[0][sub + lane16 * 16u]), scale, acc0);
                }
                if (M > 1u) {
                    acc1 = fma(v2_dot16_q8(raw, &tg_x[1][sub + lane16 * 16u]), scale, acc1);
                }
                if (M > 2u) {
                    acc2 = fma(v2_dot16_q8(raw, &tg_x[2][sub + lane16 * 16u]), scale, acc2);
                }
                if (M > 3u) {
                    acc3 = fma(v2_dot16_q8(raw, &tg_x[3][sub + lane16 * 16u]), scale, acc3);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
            acc2 += simd_shuffle_xor(acc2, off);
            acc3 += simd_shuffle_xor(acc3, off);
        }
        if (lane16 == 0u && row < p.rows) {
            const float vals[4] = {acc0, acc1, acc2, acc3};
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

    // ------------------------------------------------------------------------
    // 2. High-Occupancy Double-Buffered / Register-Prefetched `BN=64` MMA (`M=5..32`)
    //    Why `BN=64, BK=32` (`4 KiB` `tg_b` + `1..2 KiB` `tg_a` = `5.5..6.5 KiB` SRAM = `5` TGs/core!)
    //    beats `BN=32, BK=64` (`9.7 KiB` SRAM = `3` TGs/core, `0%` DRAM/MMA overlap):
    //      - `4` simdgroups * `16` rows/SG = `64` output rows per TG (`2x` reuse of `tg_a`!).
    //      - Every thread loads `1` `uint4` (`16` int8 weights) + `1` `half` scale into registers
    //        for `kOuter + 32` BEFORE `threadgroup_barrier`, overlapping `100%` of LPDDR5 DRAM
    //        latency with the `8..32` `simdgroup_multiply_accumulate` ops!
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
        threadgroup float4 tg_a_storage[144]; // 32 * 36 * 2 = 2,304 B (aligned for reused FP32 output!)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage; // [32][36]
        threadgroup half tg_b[64][36]; // 4,608 B -> total SRAM = 6,912 B -> 4 TGs/core!

        const uint rowBase = tgid.x * 64u;
        const uint mBase = tgid.y * 32u;
        if (rowBase >= p.rows || mBase >= p.batchM) return;
        const uint M = min(32u, p.batchM - mBase);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 16u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 1u;        // 0..63
        const uint bCol = (tid & 1u) << 4u; // 0 or 16
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        // Prefetch tile 0 weights + activations into registers
        uint4 prefW = validBRow ? *(device const uint4*)(qsRowPtr) : uint4(0u);
        half  prefS = validBRow ? scRowPtr[0] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            // Write prefetched W[64][32] to SRAM
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            // Load X[32][32]: 128 threads, each loads 8 BF16s (1 row x 8 cols -> 4 threads/row x 32 rows = 128 threads!)
            const uint aRow = tid >> 2u;        // 0..31
            const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
            if (aRow < M) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(mBase + aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Issue DRAM weight prefetch for NEXT kOuter+32 BEFORE Tensor-Core MMAs so memory latency overlaps compute!
            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> b0, b1, aTile;
                    simdgroup_load(b0, &tg_b[sgN0 + 0u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(b1, &tg_b[sgN0 + 8u][kk], 36u, ulong2(0, 0), true);

                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc00, aTile, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, aTile, b1, acc01);
                    if (M > 8u) {
                        simdgroup_load(aTile, &tg_a[8u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc10, aTile, b0, acc10);
                        simdgroup_multiply_accumulate(acc11, aTile, b1, acc11);
                    }
                    if (M > 16u) {
                        simdgroup_load(aTile, &tg_a[16u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc20, aTile, b0, acc20);
                        simdgroup_multiply_accumulate(acc21, aTile, b1, acc21);
                    }
                    if (M > 24u) {
                        simdgroup_load(aTile, &tg_a[24u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc30, aTile, b0, acc30);
                        simdgroup_multiply_accumulate(acc31, aTile, b1, acc31);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles0[4] = {acc00, acc10, acc20, acc30};
            simdgroup_matrix<float, 8, 8> tiles1[4] = {acc01, acc11, acc21, acc31};
            for (uint tIdx = 0u; tIdx < 4u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= p.rows) break;
                    simdgroup_store(nSub == 0u ? tiles0[tIdx] : tiles1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + nOff + (e & 7u);
                        if (dm < M && gR < p.rows) {
                            float v = sgOut[e];
                            const ulong dstIdx = ulong(mBase + dm) * ulong(p.rows) + ulong(gR);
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
    }

    // ------------------------------------------------------------------------
    // 2c. BM=8, BN=64, BK=32 specialization for M=5..8 (`5,184 B` SRAM = `6` TGs/core,
    //     software-pipelined `uint4` register prefetch!).
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m5_to_8(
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
        threadgroup float4 tg_a_storage[64]; // 1,024 B (holds 8x36 halves = 576 B, or 4x64 floats = 1,024 B!)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[64][36];       // 4,608 B -> 5,632 B total -> 5 TGs/core!

        const uint rowBase = tgid.x * 64u;
        if (rowBase >= p.rows) return;
        const uint M = p.batchM;
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 16u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 1u;
        const uint bCol = (tid & 1u) << 4u;
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint4 prefW = validBRow ? *(device const uint4*)(qsRowPtr) : uint4(0u);
        half  prefS = validBRow ? scRowPtr[0] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (tid < 32u) {
                const uint aRow = tid >> 2u;        // 0..7
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> aTile, b0, b1;
                    simdgroup_load(aTile, &tg_a[kk], 36u);
                    simdgroup_load(b0, &tg_b[sgN0 + 0u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, aTile, b0, acc0);
                    simdgroup_load(b1, &tg_b[sgN0 + 8u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc1, aTile, b1, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            for (uint nSub = 0u; nSub < 2u; ++nSub) {
                const uint nOff = nSub * 8u;
                if (sgRowBase + nOff >= p.rows) break;
                simdgroup_store(nSub == 0u ? acc0 : acc1, sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = e >> 3u;
                    const uint gR = sgRowBase + nOff + (e & 7u);
                    if (dm < M && gR < p.rows) {
                        float v = sgOut[e];
                        const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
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
    // 2d. BM=24, BN=32, BK=32 ZERO-SPILL specialization for M=17..24!
    //     KEY M2 G14 REGISTER LAW:
    //       - `BN=64` required `6` `simdgroup_matrix<float, 8, 8>` accumulators = `12+` scalar regs + `prefW` (`4` regs) + `aTile, b0, b1` -> crossed M2's `52`-reg cliff (`40.76 GB/s` / `28.80 ms`)!
    //       - `BN=32` uses ONLY `3` `simdgroup_matrix<float, 8, 8>` accumulators (`acc0, acc1, acc2`) + `1` `bTile` + `1` `aTile` + `uint2 prefW` (`8` weights/thread across `128` threads = `32 * 32 = 1,024` weights!)
    //       - `tg_a` (`24 * 36 * 2 = 1,728 B`) + `tg_b` (`32 * 36 * 2 = 2,304 B`) = ONLY **`4,032 B` (`3.94 KiB`) SRAM -> `8/8` (`100%`!) MAX TGs/CORE (`256` warps!) AND `<= 32` REGISTERS (`0` spill!)**!
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m17_to_24(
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
        threadgroup float4 tg_a_storage[108]; // 1,728 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[32][36];        // 2,304 B -> 4,032 B total -> 8 TGs/core!

        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = p.batchM;
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // 128 threads load 32x32 = 1,024 int8 weights -> 8 bytes (`uint2`) per thread!
        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 3u; // 0, 8, 16, 24
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint2 prefW = validBRow ? *(device const uint2*)(qsRowPtr) : uint2(0u);
        half  prefS = validBRow ? scRowPtr[0] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(prefW.y)) * prefS;

            if (tid < 96u) {
                const uint aRow = tid >> 2u;        // 0..23
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint2*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 36u, ulong2(0, 0), true);

                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);

                    simdgroup_load(aTile, &tg_a[8u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);

                    simdgroup_load(aTile, &tg_a[16u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc2, aTile, bTile, acc2);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles[3] = {acc0, acc1, acc2};
            for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                simdgroup_store(tiles[tIdx], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = tm0 + (e >> 3u);
                    const uint gR = sgRowBase + (e & 7u);
                    if (dm < M && gR < p.rows) {
                        float v = sgOut[e];
                        const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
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
    // 2e. `BM=16, BN=64, BK=32` ZERO-SPILL specialization for `M=9..16`!
    //     Fills the `S=5..8` (`V=3 -> M=9..12`) and `S=9..16` (`V=2 -> M=9..16`) Dual-Wave gap:
    //       - Uses ONLY `4` `simdgroup_matrix<float, 8, 8>` accumulators (`acc00, acc01, acc10, acc11`)
    //         instead of `8` in `q8_g32_mma_m5_to_32` (`2x` less register pressure, `0` spill!).
    //       - `tg_a` (`16 * 36 * 2 = 1,152 B`) + `tg_b` (`64 * 36 * 2 = 4,608 B`) = `5,760 B` (`<= 6,553 B`)
    //         -> `5` TGs/core (`20` warps/core) with `2x` reuse of `tg_a` across `64` rows!
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m9_to_16(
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
        threadgroup float4 tg_a_storage[72]; // 1,152 B (>= 4 * 64 * 4 = 1,024 B for sgOut!)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[64][36];       // 4,608 B -> 5,760 B total -> 5 TGs/core!

        const uint rowBase = tgid.x * 64u;
        if (rowBase >= p.rows) return;
        const uint M = min(16u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 16u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 1u;
        const uint bCol = (tid & 1u) << 4u;
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint4 prefW = validBRow ? *(device const uint4*)(qsRowPtr) : uint4(0u);
        half  prefS = validBRow ? scRowPtr[0] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (tid < 64u) {
                const uint aRow = tid >> 2u;        // 0..15
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> b0, b1, a0, a1;
                    simdgroup_load(b0, &tg_b[sgN0 + 0u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(b1, &tg_b[sgN0 + 8u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_load(a1, &tg_a[8u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc00, a0, b0, acc00);
                    simdgroup_multiply_accumulate(acc01, a0, b1, acc01);
                    simdgroup_multiply_accumulate(acc10, a1, b0, acc10);
                    simdgroup_multiply_accumulate(acc11, a1, b1, acc11);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles0[2] = {acc00, acc10};
            simdgroup_matrix<float, 8, 8> tiles1[2] = {acc01, acc11};
            for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= p.rows) break;
                    simdgroup_store(nSub == 0u ? tiles0[tIdx] : tiles1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + nOff + (e & 7u);
                        if (dm < M && gR < p.rows) {
                            float v = sgOut[e];
                            const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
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
    }

    // ------------------------------------------------------------------------
    // 2f. `BN=16, BK=128` `100%`-Cache-Line-Coalesced `M=17..24` (`M=20`) specialization!
    //     - `8` adjacent threads read `128` contiguous INT8 bytes (`1` exact 128 B LPDDR5 cache line!),
    //       eliminating the 3,072-byte strided cache-line thrashing of `BK=32`!
    //     - `tg_b[16][132]` (`4,224 B`) + `tg_a[24][132]` (`6,336 B`) = `10,560 B <= 10,922 B` (`3` TGs/core = `12` warps/core).
    //     - ONLY `2` `simdgroup_matrix<float, 8, 8>` accumulators per simdgroup (`acc0, acc1` = zero register pressure!)
    //       and `4x` fewer threadgroup barriers (`24` vs `96` across `cols = 3,072`), while gracefully handling
    //       tail `cols % 128 != 0` (`cols = 32, 96, 160, 192, 384`)!
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m17_to_24_coalesced(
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
        threadgroup half tg_b[16][132]; // 4,224 B
        threadgroup half tg_a[24][132]; // 6,336 B -> 10,560 B <= 10,922 B -> 3 TGs/core!

        const uint rowBase = tgid.x * 16u;
        if (rowBase >= p.rows) return;
        const uint M = min(24u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;

        // 4 warps partition (M=24 x N=16):
        //   simdId 0: M= 0..15, N=0..7  (acc0, acc1)
        //   simdId 1: M= 0..15, N=8..15 (acc0, acc1)
        //   simdId 2: M=16..23, N=0..7  (acc0)
        //   simdId 3: M=16..23, N=8..15 (acc0)
        const uint sgN0 = (simdId & 1u) * 8u;
        const uint sgM0 = (simdId >> 1u) * 16u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 3u;        // 0..15
        const uint bSub = (tid & 7u) << 4u; // 0, 16, 32, ..., 112 (128 contiguous bytes!)
        const uint gRow = rowBase + bRow;
        const bool validRow = (gRow < p.rows);
        device const char* qsRowPtr = validRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        const bool valid0 = validRow && (bSub < cols);
        uint4 prefW = valid0 ? *(device const uint4*)(qsRowPtr + bSub) : uint4(0u);
        half  prefS = valid0 ? scRowPtr[bSub >> 5u] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 128u) {
            const uint kSpan = min(128u, cols - kOuter);
            *(threadgroup half4*)(&tg_b[bRow][bSub + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            for (uint idx = tid; idx < 384u; idx += 128u) {
                const uint aRow = idx >> 4u;        // 0..23
                const uint aCol = (idx & 15u) << 3u;// 0..120
                if (aRow < M && (aCol + 8u <= kSpan)) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow][aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow][aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow][aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow][aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 128u;
            if (nextK < cols) {
                const bool validNext = validRow && (nextK + bSub < cols);
                prefW = validNext ? *(device const uint4*)(qsRowPtr + nextK + bSub) : uint4(0u);
                prefS = validNext ? scRowPtr[(nextK + bSub) >> 5u] : half(0.0h);
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < kSpan; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 132u, ulong2(0, 0), true);
                    if (sgM0 < M) {
                        simdgroup_load(aTile, &tg_a[sgM0][kk], 132u);
                        simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                    }
                    if (sgM0 == 0u && M > 8u) {
                        simdgroup_load(aTile, &tg_a[8u][kk], 132u);
                        simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            if (sgM0 < M) {
                simdgroup_store(acc0, sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = sgM0 + (e >> 3u);
                    const uint gR = sgRowBase + (e & 7u);
                    if (dm < M && gR < p.rows) {
                        float v = sgOut[e];
                        const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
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
            if (sgM0 == 0u && M > 8u) {
                simdgroup_store(acc1, sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = 8u + (e >> 3u);
                    const uint gR = sgRowBase + (e & 7u);
                    if (dm < M && gR < p.rows) {
                        float v = sgOut[e];
                        const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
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
    // 3a. v2_shortcut_downproj_and_gate (M <= 4) & v2_shortcut_downproj_and_gate_mma (M > 4):
    //     - `M <= 4`: `8` rows/TG across up to `4` batch rows in ONE single-pass DRAM weight read (`tg_x[4][512]`, `8,192 B` SRAM = `4` TGs/core)!
    //     - `M > 4`: `8 x 8` `simdgroup_matrix` MMA (`BN=32, BK=32`, `4,608 B` SRAM = `7` TGs/core, `0` spill!),
    //       reading `down_proj` (`Q8_G32`) and `gate` (`BF16`) ONCE across all `M <= 32` rows!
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
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup float tg_x[4][512];
        const uint cols = p.hiddenCols;
        const uint groups = cols >> 5u;
        const uint totalRows = p.latentRows + p.gateRows;
        const uint t0 = tgid.y * 4u;
        if (t0 >= p.batchM) return;
        const uint M = min(4u, p.batchM - t0);
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            for (uint idx = tid; idx < 512u; idx += 128u) {
                const uint m = idx >> 7u;
                const uint col = (idx & 127u) << 2u;
                if (m < M && (col + 4u <= kSpan)) {
                    const ulong packed = *(device const ulong*)(xScBF16 + ulong(t0 + m) * ulong(cols) + ulong(tileBase + col));
                    *(threadgroup float4*)(&tg_x[m][col]) = v2_bf16x4_to_f32(packed);
                } else {
                    *(threadgroup float4*)(&tg_x[m][col]) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sub = 0u; sub < 512u; sub += 256u) {
                const uint col = tileBase + sub + lane16 * 16u;
                if (row < totalRows && col < cols) {
                    if (row < p.latentRows) {
                        const uint4 raw = *(device const uint4*)(downQs + ulong(row) * ulong(cols) + ulong(col));
                        const float scale = float(downScales[ulong(row) * ulong(groups) + ulong(col >> 5u)]);
                        if (M > 0u) acc0 = fma(v2_dot16_q8(raw, &tg_x[0][sub + lane16 * 16u]), scale, acc0);
                        if (M > 1u) acc1 = fma(v2_dot16_q8(raw, &tg_x[1][sub + lane16 * 16u]), scale, acc1);
                        if (M > 2u) acc2 = fma(v2_dot16_q8(raw, &tg_x[2][sub + lane16 * 16u]), scale, acc2);
                        if (M > 3u) acc3 = fma(v2_dot16_q8(raw, &tg_x[3][sub + lane16 * 16u]), scale, acc3);
                    } else {
                        const uint gRow = row - p.latentRows;
                        device const ulong* gp = (device const ulong*)(gateBF16 + ulong(gRow) * ulong(cols) + ulong(col));
                        const float4 w0 = v2_bf16x4_to_f32(gp[0]);
                        const float4 w1 = v2_bf16x4_to_f32(gp[1]);
                        const float4 w2 = v2_bf16x4_to_f32(gp[2]);
                        const float4 w3 = v2_bf16x4_to_f32(gp[3]);
                        for (uint m = 0u; m < M; ++m) {
                            threadgroup const float4* xp = (threadgroup const float4*)(&tg_x[m][sub + lane16 * 16u]);
                            const float d = dot(w0, xp[0]) + dot(w1, xp[1]) + dot(w2, xp[2]) + dot(w3, xp[3]);
                            if (m == 0u) acc0 += d;
                            else if (m == 1u) acc1 += d;
                            else if (m == 2u) acc2 += d;
                            else acc3 += d;
                        }
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
            acc2 += simd_shuffle_xor(acc2, off);
            acc3 += simd_shuffle_xor(acc3, off);
        }

        if (lane16 == 0u && row < totalRows) {
            const float vals[4] = {acc0, acc1, acc2, acc3};
            for (uint m = 0u; m < M; ++m) {
                if (row < p.latentRows) {
                    zLatentBF16[ulong(t0 + m) * ulong(p.latentRows) + ulong(row)] = v2_f32_to_bf16_rne(vals[m]);
                } else {
                    const uint gRow = row - p.latentRows;
                    gateLogits[ulong(t0 + m) * ulong(p.gateRows) + ulong(gRow)] = vals[m];
                }
            }
        }
    }

    kernel void v2_shortcut_downproj_and_gate_mma(
        device const ushort*             xScBF16     [[buffer(0)]],
        device const char*               downQs      [[buffer(1)]],
        device const half*               downScales  [[buffer(2)]],
        device const ushort*             gateBF16    [[buffer(3)]],
        device ushort*                   zLatentBF16 [[buffer(4)]],
        device float*                    gateLogits  [[buffer(5)]],
        constant V2ShortcutEntryParams&  p           [[buffer(6)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup float4 tg_a_storage[144]; // 32 * 36 * 2 = 2,304 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[32][36];        // 2,304 B -> 4,608 B total -> 7 TGs/core, 0 spill!

        const uint rowBase = tgid.x * 32u;
        const uint totalRows = p.latentRows + p.gateRows;
        if (rowBase >= totalRows) return;
        const uint M = min(32u, p.batchM);
        const uint cols = p.hiddenCols;
        const uint groups = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 3u; // 0, 8, 16, 24
        const uint gRow = rowBase + bRow;
        const bool isLatent = (gRow < p.latentRows);
        const bool validRow = (gRow < totalRows);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            if (validRow) {
                if (isLatent) {
                    const uint2 qw = *(device const uint2*)(downQs + ulong(gRow) * ulong(cols) + ulong(kOuter + bCol));
                    const half sc = downScales[ulong(gRow) * ulong(groups) + ulong(kOuter >> 5u)];
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(qw.x)) * sc;
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(qw.y)) * sc;
                } else {
                    const uint gateR = gRow - p.latentRows;
                    const ulong2 gw = *(device const ulong2*)(gateBF16 + ulong(gateR) * ulong(cols) + ulong(kOuter + bCol));
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(v2_bf16x4_to_f32(gw.x));
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(v2_bf16x4_to_f32(gw.y));
                }
            } else {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(0.0h);
            }

            const uint aRow = tid >> 2u;        // 0..31
            const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
            if (aRow < M) {
                const ulong2 pk = *(device const ulong2*)(xScBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgRowBase < totalRows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                    if (M > 8u) {
                        simdgroup_load(aTile, &tg_a[8u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                    }
                    if (M > 16u) {
                        simdgroup_load(aTile, &tg_a[16u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc2, aTile, bTile, acc2);
                    }
                    if (M > 24u) {
                        simdgroup_load(aTile, &tg_a[24u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc3, aTile, bTile, acc3);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < totalRows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles[4] = {acc0, acc1, acc2, acc3};
            for (uint tIdx = 0u; tIdx < 4u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                simdgroup_store(tiles[tIdx], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = tm0 + (e >> 3u);
                    const uint outR = sgRowBase + (e & 7u);
                    if (dm < M && outR < totalRows) {
                        const float v = sgOut[e];
                        if (outR < p.latentRows) {
                            zLatentBF16[ulong(dm) * ulong(p.latentRows) + ulong(outR)] = v2_f32_to_bf16_rne(v);
                        } else {
                            gateLogits[ulong(dm) * ulong(p.gateRows) + ulong(outR - p.latentRows)] = v;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3b. v2_router_topk10_sigmoid_bias (grid = (M, 1, 1), 128 threads).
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
                chosenID[k] = ushort(win);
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
            device float* outWt = top10Wts + ulong(m) * 10ul;
            for (uint k = 0u; k < 10u; ++k) {
                outID[k] = chosenID[k];
                outWt[k] = chosenRaw[k] * inv;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3c. v2_routed_norm_sharded_upproj_add (M <= 4) & v2_routed_norm_sharded_upproj_add_mma (M > 4).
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
        const uint t0 = tgid.y * 4u;
        if (t0 >= p.batchM) return;
        const uint M = min(4u, p.batchM - t0);

        threadgroup float tg_sq[4][4];
        threadgroup float tg_slice192[4][192];
        const uint sliceStart = p.rankIndex * 192u;

        for (uint m = 0u; m < M; ++m) {
            device const ushort* latRow = routedLatent768BF16 + ulong(t0 + m) * 768ul;
            float localSq = 0.0f;
            for (uint d = tid; d < 768u; d += 128u) {
                const float v = v2_bf16_to_f32(latRow[d]);
                localSq = fma(v, v, localSq);
            }
            const float sgSq = simd_sum(localSq);
            if (laneId == 0u) tg_sq[m][simdId] = sgSq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint m = 0u; m < M; ++m) {
            const float totalSq = (tg_sq[m][0] + tg_sq[m][1]) + (tg_sq[m][2] + tg_sq[m][3]);
            const float invRms = (totalSq > 0.0f) ? rsqrt(totalSq * (1.0f / 768.0f) + p.eps) : 0.0f;
            device const ushort* latRow = routedLatent768BF16 + ulong(t0 + m) * 768ul;
            for (uint c = tid; c < 192u; c += 128u) {
                const uint gCol = sliceStart + c;
                const float raw = v2_bf16_to_f32(latRow[gCol]);
                const float nw = v2_bf16_to_f32(latentNormWeight768[gCol]);
                const ushort b16 = v2_f32_to_bf16_rne(raw * invRms * nw);
                tg_slice192[m][c] = v2_bf16_to_f32(b16);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        if (row < p.hiddenRows) {
            device const char* qsRow = upShardQs + ulong(row) * 192ul;
            device const half* dRow = upShardScales + ulong(row) * 6ul;
            for (uint col = lane16 * 4u; col < 192u; col += 64u) {
                const float4 wv = float4(*(device const char4*)(qsRow + col)) * float(dRow[col >> 5u]);
                if (M > 0u) acc0 += dot(wv, *(threadgroup const float4*)(&tg_slice192[0][col]));
                if (M > 1u) acc1 += dot(wv, *(threadgroup const float4*)(&tg_slice192[1][col]));
                if (M > 2u) acc2 += dot(wv, *(threadgroup const float4*)(&tg_slice192[2][col]));
                if (M > 3u) acc3 += dot(wv, *(threadgroup const float4*)(&tg_slice192[3][col]));
            }
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
            acc2 += simd_shuffle_xor(acc2, off);
            acc3 += simd_shuffle_xor(acc3, off);
        }

        if (lane16 == 0u && row < p.hiddenRows) {
            const float vals[4] = {acc0, acc1, acc2, acc3};
            for (uint m = 0u; m < M; ++m) {
                const ulong dstIdx = ulong(t0 + m) * ulong(p.hiddenRows) + ulong(row);
                const float prev = v2_bf16_to_f32(sharedOut3072BF16[dstIdx]);
                sharedOut3072BF16[dstIdx] = v2_f32_to_bf16_rne(prev + vals[m]);
            }
        }
    }

    kernel void v2_routed_norm_sharded_upproj_add_mma(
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
        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.hiddenRows) return;
        const uint M = min(32u, p.batchM);
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;
        const uint sliceStart = p.rankIndex * 192u;

        // Precompute invRms[M] once per TG (`32` rows * `6` `simd_sum`s across `4` warps = `< 0.5 us`!)
        threadgroup float tg_invRms[32];
        threadgroup float4 tg_a_storage[144]; // 2,304 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[32][36];        // 2,304 B -> 4,736 B total -> 6 TGs/core, 0 spill!

        for (uint m = simdId; m < M; m += 4u) {
            device const ushort* latRow = routedLatent768BF16 + ulong(m) * 768ul;
            float sq = 0.0f;
            for (uint d = laneId; d < 768u; d += 32u) {
                const float v = v2_bf16_to_f32(latRow[d]);
                sq = fma(v, v, sq);
            }
            const float totSq = simd_sum(sq);
            if (laneId == 0u) {
                tg_invRms[m] = (totSq > 0.0f) ? rsqrt(totSq * (1.0f / 768.0f) + p.eps) : 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 3u; // 0, 8, 16, 24
        const uint gRow = rowBase + bRow;
        const bool validRow = (gRow < p.hiddenRows);

        for (uint kOuter = 0u; kOuter < 192u; kOuter += 32u) {
            if (validRow) {
                const uint2 qw = *(device const uint2*)(upShardQs + ulong(gRow) * 192ul + ulong(kOuter + bCol));
                const half sc = upShardScales[ulong(gRow) * 6ul + ulong(kOuter >> 5u)];
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(qw.x)) * sc;
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(qw.y)) * sc;
            } else {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(0.0h);
            }

            const uint aRow = tid >> 2u;
            const uint aCol = (tid & 3u) << 3u;
            if (aRow < M) {
                const float invRms = tg_invRms[aRow];
                const uint gCol0 = sliceStart + kOuter + aCol;
                const ulong2 lr = *(device const ulong2*)(routedLatent768BF16 + ulong(aRow) * 768ul + ulong(gCol0));
                const ulong2 nw = *(device const ulong2*)(latentNormWeight768 + ulong(gCol0));
                const float4 f0 = v2_bf16x4_to_f32(lr.x) * invRms * v2_bf16x4_to_f32(nw.x);
                const float4 f1 = v2_bf16x4_to_f32(lr.y) * invRms * v2_bf16x4_to_f32(nw.y);
                // Match exact BF16 post-norm rounding of `v2_routed_norm_sharded_upproj_add`
                const half4 h0 = half4(
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f0.x)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f0.y)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f0.z)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f0.w))
                );
                const half4 h1 = half4(
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f1.x)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f1.y)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f1.z)),
                    v2_bf16_to_f32(v2_f32_to_bf16_rne(f1.w))
                );
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = h0;
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = h1;
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sgRowBase < p.hiddenRows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                    if (M > 8u) {
                        simdgroup_load(aTile, &tg_a[8u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                    }
                    if (M > 16u) {
                        simdgroup_load(aTile, &tg_a[16u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc2, aTile, bTile, acc2);
                    }
                    if (M > 24u) {
                        simdgroup_load(aTile, &tg_a[24u * 36u + kk], 36u);
                        simdgroup_multiply_accumulate(acc3, aTile, bTile, acc3);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.hiddenRows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles[4] = {acc0, acc1, acc2, acc3};
            for (uint tIdx = 0u; tIdx < 4u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                simdgroup_store(tiles[tIdx], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = tm0 + (e >> 3u);
                    const uint outR = sgRowBase + (e & 7u);
                    if (dm < M && outR < p.hiddenRows) {
                        const ulong dstIdx = ulong(dm) * ulong(p.hiddenRows) + ulong(outR);
                        const float prev = v2_bf16_to_f32(sharedOut3072BF16[dstIdx]);
                        sharedOut3072BF16[dstIdx] = v2_f32_to_bf16_rne(prev + sgOut[e]);
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.1`.
public final class Q8G32LinearPipelines: @unchecked Sendable {
    public let gemvM1To4PSO: MTLComputePipelineState
    public let gemmB16FastPSO: MTLComputePipelineState
    public let mmaM5To32PSO: MTLComputePipelineState
    public let mmaM5To8PSO: MTLComputePipelineState
    public let mmaM9To16PSO: MTLComputePipelineState
    public let mmaM17To24PSO: MTLComputePipelineState
    public let mmaM17To24CoalescedPSO: MTLComputePipelineState
    public let useCoalescedBK128ForM17To24: Bool
    public let shortcutDownAndGatePSO: MTLComputePipelineState
    public let shortcutDownAndGateMMAPSO: MTLComputePipelineState
    public let routerTopK10PSO: MTLComputePipelineState
    public let routedNormShardedUpAddPSO: MTLComputePipelineState
    public let routedNormShardedUpAddMMAPSO: MTLComputePipelineState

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

        let mmaPSO = try makePSO("q8_g32_mma_m5_to_32")
        let mmaSmallPSO = try makePSO("q8_g32_mma_m5_to_8")
        let mmaMid16PSO = try makePSO("q8_g32_mma_m9_to_16")
        let mmaMediumPSO = try makePSO("q8_g32_mma_m17_to_24")
        let mmaMediumCoalPSO = try makePSO("q8_g32_mma_m17_to_24_coalesced")
        self.gemvM1To4PSO = try makePSO("q8_g32_gemv_m1_to_4")
        self.gemmB16FastPSO = mmaMid16PSO
        self.mmaM5To32PSO = mmaPSO
        self.mmaM5To8PSO = mmaSmallPSO
        self.mmaM9To16PSO = mmaMid16PSO
        self.mmaM17To24PSO = mmaMediumPSO
        self.mmaM17To24CoalescedPSO = mmaMediumCoalPSO
        self.useCoalescedBK128ForM17To24 = ProcessInfo.processInfo.environment["TTDD_V2_TRUNK_MMA_M20"] == "bk128"
        self.shortcutDownAndGatePSO = try makePSO("v2_shortcut_downproj_and_gate")
        self.shortcutDownAndGateMMAPSO = try makePSO("v2_shortcut_downproj_and_gate_mma")
        self.routerTopK10PSO = try makePSO("v2_router_topk10_sigmoid_bias")
        self.routedNormShardedUpAddPSO = try makePSO("v2_routed_norm_sharded_upproj_add")
        self.routedNormShardedUpAddMMAPSO = try makePSO("v2_routed_norm_sharded_upproj_add_mma")
    }

    /// Encodes `v2_shortcut_downproj_and_gate` (`M <= 4` batched GEMV; `M > 4` single-pass `BN=32` MMA).
    public func encodeShortcutDownAndGate(
        encoder: MTLComputeCommandEncoder,
        xScBuf: MTLBuffer, xScOffset: Int,
        downWeightsBuf: MTLBuffer, downQsOffset: Int, downScalesOffset: Int,
        gateBuf: MTLBuffer, gateOffset: Int,
        zLatentBuf: MTLBuffer, zLatentOffset: Int,
        gateLogitsBuf: MTLBuffer, gateLogitsOffset: Int,
        batchM: Int
    ) {
        precondition(batchM >= 1 && batchM <= 32)
        var params = Q8G32LinearShaders.ShortcutEntryParams(batchM: batchM)
        encoder.setBuffer(xScBuf, offset: xScOffset, index: 0)
        encoder.setBuffer(downWeightsBuf, offset: downQsOffset, index: 1)
        encoder.setBuffer(downWeightsBuf, offset: downScalesOffset, index: 2)
        encoder.setBuffer(gateBuf, offset: gateOffset, index: 3)
        encoder.setBuffer(zLatentBuf, offset: zLatentOffset, index: 4)
        encoder.setBuffer(gateLogitsBuf, offset: gateLogitsOffset, index: 5)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.ShortcutEntryParams>.stride, index: 6)
        let totalRows = 768 + 512
        if batchM <= 4 {
            encoder.setComputePipelineState(shortcutDownAndGatePSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(shortcutDownAndGateMMAPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    /// Encodes `v2_routed_norm_sharded_upproj_add` (`M <= 4` batched GEMV; `M > 4` single-pass `BN=32` MMA).
    public func encodeRoutedNormShardedUpAdd(
        encoder: MTLComputeCommandEncoder,
        routedLatentBuf: MTLBuffer, routedLatentOffset: Int,
        latentNormBuf: MTLBuffer, latentNormOffset: Int,
        upWeightsBuf: MTLBuffer, upQsOffset: Int, upScalesOffset: Int,
        sharedOutBuf: MTLBuffer, sharedOutOffset: Int,
        batchM: Int,
        rankIndex: Int
    ) {
        precondition(batchM >= 1 && batchM <= 32)
        var params = Q8G32LinearShaders.RoutedExitParams(batchM: batchM, rankIndex: rankIndex)
        encoder.setBuffer(routedLatentBuf, offset: routedLatentOffset, index: 0)
        encoder.setBuffer(latentNormBuf, offset: latentNormOffset, index: 1)
        encoder.setBuffer(upWeightsBuf, offset: upQsOffset, index: 2)
        encoder.setBuffer(upWeightsBuf, offset: upScalesOffset, index: 3)
        encoder.setBuffer(sharedOutBuf, offset: sharedOutOffset, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 5)
        if batchM <= 4 {
            encoder.setComputePipelineState(routedNormShardedUpAddPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: 3_072 / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(routedNormShardedUpAddMMAPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: 3_072 / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    /// Encodes one linear projection. M=1..4 uses the 8-row GEMV; M=5..8, M=9..16,
    /// M=17..24, and M=25..32 each dispatch their exact zero-spill MMA specialization
    /// (`BN=32` when `rows <= 768` so small projections like `sharedW1 [256]` / `gate [384]` / `wq [768]`
    /// saturate all 10 M2/M3 GPU cores instead of launching only 4..12 `BN=64` threadgroups!).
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
        precondition(batchM >= 1 && batchM <= 32)
        precondition(rows > 0 && cols > 0 && cols % 32 == 0)
        var params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
        encoder.setBuffer(weightsBuf, offset: qsOffset, index: 0)
        encoder.setBuffer(weightsBuf, offset: scalesOffset, index: 1)
        encoder.setBuffer(xBuf, offset: xOffset, index: 2)
        encoder.setBuffer(yBuf, offset: yOffset, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)

        if batchM <= 4 {
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            let bn: Int
            if rows <= 768 && batchM <= 24 {
                // `mmaM17To24PSO` (`BM=24, BN=32, BK=32`, `4,032 B` SRAM = `8/8` TGs/core, `0` spill)
                // handles ANY `batchM in 5...24` cleanly and doubles TG count on `rows <= 768`!
                encoder.setComputePipelineState(mmaM17To24PSO)
                bn = 32
            } else if batchM <= 8 {
                encoder.setComputePipelineState(mmaM5To8PSO)
                bn = 64
            } else if batchM <= 16 {
                encoder.setComputePipelineState(mmaM9To16PSO)
                bn = 64
            } else if batchM <= 24 {
                if useCoalescedBK128ForM17To24 {
                    encoder.setComputePipelineState(mmaM17To24CoalescedPSO)
                    bn = 16
                } else {
                    encoder.setComputePipelineState(mmaM17To24PSO)
                    bn = 32
                }
            } else {
                encoder.setComputePipelineState(mmaM5To32PSO)
                bn = 64
            }
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + bn - 1) / bn, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }
}
