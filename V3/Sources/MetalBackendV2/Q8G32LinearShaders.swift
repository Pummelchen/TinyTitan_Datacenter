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

    public struct Multi4LinearParams: Sendable {
        public var cols: UInt32
        public var batchM: UInt32
        public var totalRows: UInt32
        public var count: UInt32
        public var rowEnd0: UInt32
        public var rowEnd1: UInt32
        public var rowEnd2: UInt32
        public var rowEnd3: UInt32
        public var bf16Rows0: UInt32
        public var bf16Rows1: UInt32
        public var qsOff0: UInt64
        public var qsOff1: UInt64
        public var qsOff2: UInt64
        public var qsOff3: UInt64
        public var scOff0: UInt64
        public var scOff1: UInt64
        public var scOff2: UInt64
        public var scOff3: UInt64
        public var outOff0: UInt64
        public var outOff1: UInt64
        public var outOff2: UInt64
        public var outOff3: UInt64
        public var bf16WOff0: UInt64
        public var bf16WOff1: UInt64
        public var bf16Out0: UInt64
        public var bf16Out1: UInt64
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

    struct V2Q8Multi4Params {
        uint  cols;
        uint  batchM;
        uint  totalRows;
        uint  count;
        uint  rowEnd0;
        uint  rowEnd1;
        uint  rowEnd2;
        uint  rowEnd3;
        uint  bf16Rows0;
        uint  bf16Rows1;
        ulong qsOff0;
        ulong qsOff1;
        ulong qsOff2;
        ulong qsOff3;
        ulong scOff0;
        ulong scOff1;
        ulong scOff2;
        ulong scOff3;
        ulong outOff0;
        ulong outOff1;
        ulong outOff2;
        ulong outOff3;
        ulong bf16WOff0;
        ulong bf16WOff1;
        ulong bf16Out0;
        ulong bf16Out1;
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

    // Deterministic sequential-FMA reductions for the shortcut kernel so the
    // CPU/NEON shortcut path can be bit-exact with the Metal M<=4 GEMV kernel.
    inline float v2_shortcut_dot16_q8(uint4 raw, threadgroup const float* x) {
        const char4 q0 = as_type<char4>(raw.x);
        const char4 q1 = as_type<char4>(raw.y);
        const char4 q2 = as_type<char4>(raw.z);
        const char4 q3 = as_type<char4>(raw.w);
        const float4 x0 = *(threadgroup const float4*)(x + 0u);
        const float4 x1 = *(threadgroup const float4*)(x + 4u);
        const float4 x2 = *(threadgroup const float4*)(x + 8u);
        const float4 x3 = *(threadgroup const float4*)(x + 12u);
        const float4 p0 = float4(q0) * x0;
        const float4 p1 = float4(q1) * x1;
        const float4 p2 = float4(q2) * x2;
        const float4 p3 = float4(q3) * x3;
        const float s0 = (p0.x + p0.y) + (p0.z + p0.w);
        const float s1 = (p1.x + p1.y) + (p1.z + p1.w);
        const float s2 = (p2.x + p2.y) + (p2.z + p2.w);
        const float s3 = (p3.x + p3.y) + (p3.z + p3.w);
        return (s0 + s1) + (s2 + s3);
    }

    inline float v2_shortcut_dot16_bf16(device const ushort* w, threadgroup const float* x) {
        const float4 w0 = v2_bf16x4_to_f32(*(device const ulong*)(w + 0));
        const float4 w1 = v2_bf16x4_to_f32(*(device const ulong*)(w + 4));
        const float4 w2 = v2_bf16x4_to_f32(*(device const ulong*)(w + 8));
        const float4 w3 = v2_bf16x4_to_f32(*(device const ulong*)(w + 12));
        const float4 x0 = *(threadgroup const float4*)(x + 0u);
        const float4 x1 = *(threadgroup const float4*)(x + 4u);
        const float4 x2 = *(threadgroup const float4*)(x + 8u);
        const float4 x3 = *(threadgroup const float4*)(x + 12u);
        const float4 p0 = w0 * x0;
        const float4 p1 = w1 * x1;
        const float4 p2 = w2 * x2;
        const float4 p3 = w3 * x3;
        const float s0 = (p0.x + p0.y) + (p0.z + p0.w);
        const float s1 = (p1.x + p1.y) + (p1.z + p1.w);
        const float s2 = (p2.x + p2.y) + (p2.z + p2.w);
        const float s3 = (p3.x + p3.y) + (p3.z + p3.w);
        return (s0 + s1) + (s2 + s3);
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
    // 1b. M=1-specialized GEMV: same arithmetic order as q8_g32_gemv_m1_to_4
    //     but 2 KiB `tg_x` (instead of 8 KiB) for higher occupancy.
    // ------------------------------------------------------------------------
    kernel void q8_g32_gemv_m1(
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
        threadgroup float tg_x[512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc0 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            const uint col = tid << 2u;
            if (col + 4u <= kSpan) {
                const ulong packed = *(device const ulong*)(xBF16 + ulong(tileBase + col));
                *(threadgroup float4*)(&tg_x[col]) = v2_bf16x4_to_f32(packed);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    float v = 0.0f;
                    if (col + j < kSpan) v = v2_bf16_to_f32(xBF16[ulong(tileBase + col + j)]);
                    tg_x[col + j] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint safeRow = (row < p.rows) ? row : 0u;
            for (uint sub = 0u; sub < 512u; sub += 256u) {
                const uint qcol = tileBase + sub + lane16 * 16u;
                const uint safeCol = (qcol < cols) ? qcol : 0u;
                const bool valid = (row < p.rows) && (qcol < cols);
                uint4 raw = uint4(0u);
                float scale = 0.0f;
                if (valid) {
                    raw = *(device const uint4*)(qs + ulong(safeRow) * ulong(cols) + ulong(safeCol));
                    scale = float(dScales[ulong(safeRow) * ulong(groups) + ulong(safeCol >> 5u)]);
                }
                acc0 = fma(v2_dot16_q8(raw, &tg_x[sub + lane16 * 16u]), scale, acc0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
        }
        if (lane16 == 0u && row < p.rows) {
            float v = acc0;
            const ulong dstIdx = ulong(row);
            if (p.activationMode == 1u) {
                v = v2_nemo_sqrelu(v);
            } else if (p.activationMode == 2u) {
                v += v2_bf16_to_f32(yBF16[dstIdx]);
            }
            yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
        }
    }

    // ------------------------------------------------------------------------
    // 1d. High-throughput 2-subtile/iter Register-Prefetched M=1 GEMV (`V3-RT-04`):
    //     Same exact `2 KiB` `tg_x` (`8/8` TGs/core!) and identical FP32 addition
    //     tree as `q8_g32_gemv_m1`, while loading BOTH `256`-column `uint4` weight
    //     blocks + scales into registers before issuing `v2_dot16_q8` FMAs so the
    //     2nd global DRAM read overlaps the 1st 16-element dot product!
    // ------------------------------------------------------------------------
    kernel void q8_g32_gemv_m1_fast(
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
        threadgroup float tg_x[512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        const bool validRow = (row < p.rows);
        device const char* qsRow = validRow ? (qs + ulong(row) * ulong(cols)) : qs;
        device const half* scRow = validRow ? (dScales + ulong(row) * ulong(groups)) : dScales;
        float acc0 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            const uint col = tid << 2u;
            if (col + 4u <= kSpan) {
                const ulong packed = *(device const ulong*)(xBF16 + ulong(tileBase + col));
                *(threadgroup float4*)(&tg_x[col]) = v2_bf16x4_to_f32(packed);
            } else {
                for (uint j = 0u; j < 4u; ++j) {
                    float v = 0.0f;
                    if (col + j < kSpan) v = v2_bf16_to_f32(xBF16[ulong(tileBase + col + j)]);
                    tg_x[col + j] = v;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint off0 = lane16 * 16u;
            const uint off1 = 256u + off0;
            const uint qcol0 = tileBase + off0;
            const uint qcol1 = tileBase + off1;
            uint4 raw0 = uint4(0u), raw1 = uint4(0u);
            float sc0 = 0.0f, sc1 = 0.0f;
            if (validRow && qcol0 < cols) {
                raw0 = *(device const uint4*)(qsRow + qcol0);
                sc0  = float(scRow[qcol0 >> 5u]);
            }
            if (validRow && qcol1 < cols) {
                raw1 = *(device const uint4*)(qsRow + qcol1);
                sc1  = float(scRow[qcol1 >> 5u]);
            }
            acc0 = fma(v2_dot16_q8(raw0, &tg_x[off0]), sc0, acc0);
            acc0 = fma(v2_dot16_q8(raw1, &tg_x[off1]), sc1, acc0);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
        }
        if (lane16 == 0u && validRow) {
            float v = acc0;
            const ulong dstIdx = ulong(row);
            if (p.activationMode == 1u) {
                v = v2_nemo_sqrelu(v);
            } else if (p.activationMode == 2u) {
                v += v2_bf16_to_f32(yBF16[dstIdx]);
            }
            yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
        }
    }

    // ------------------------------------------------------------------------
    // 1c. M=2-specialized GEMV (`V3-RT-04` / `V3-IDEA-10`): exact same arithmetic
    //     and reduction order as `q8_g32_gemv_m1_to_4`, using 4 KiB `tg_x[2][512]`
    //     (8/8 = 100% M2 max TGs/core vs 8 KiB = 4/8 TGs/core!) and zero M>2 branches.
    // ------------------------------------------------------------------------
    kernel void q8_g32_gemv_m2(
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
        threadgroup float tg_x[2][512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc0 = 0.0f;
        float acc1 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            for (uint idx = tid; idx < 256u; idx += 128u) {
                const uint m = idx >> 7u;
                const uint col = (idx & 127u) << 2u;
                if (col + 4u <= kSpan) {
                    const ulong packed = *(device const ulong*)(
                        xBF16 + ulong(m) * ulong(cols) + ulong(tileBase + col));
                    *(threadgroup float4*)(&tg_x[m][col]) = v2_bf16x4_to_f32(packed);
                } else {
                    for (uint j = 0u; j < 4u; ++j) {
                        float v = 0.0f;
                        if (col + j < kSpan) {
                            v = v2_bf16_to_f32(xBF16[ulong(m) * ulong(cols) + ulong(tileBase + col + j)]);
                        }
                        tg_x[m][col + j] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const bool validRow = (row < p.rows);
            device const char* qsRow = validRow ? (qs + ulong(row) * ulong(cols)) : qs;
            device const half* scRow = validRow ? (dScales + ulong(row) * ulong(groups)) : dScales;
            const uint off0 = lane16 * 16u;
            const uint off1 = 256u + off0;
            const uint qcol0 = tileBase + off0;
            const uint qcol1 = tileBase + off1;
            uint4 raw0 = uint4(0u), raw1 = uint4(0u);
            float sc0 = 0.0f, sc1 = 0.0f;
            if (validRow && qcol0 < cols) {
                raw0 = *(device const uint4*)(qsRow + qcol0);
                sc0  = float(scRow[qcol0 >> 5u]);
            }
            if (validRow && qcol1 < cols) {
                raw1 = *(device const uint4*)(qsRow + qcol1);
                sc1  = float(scRow[qcol1 >> 5u]);
            }
            acc0 = fma(v2_dot16_q8(raw0, &tg_x[0][off0]), sc0, acc0);
            acc1 = fma(v2_dot16_q8(raw0, &tg_x[1][off0]), sc0, acc1);
            acc0 = fma(v2_dot16_q8(raw1, &tg_x[0][off1]), sc1, acc0);
            acc1 = fma(v2_dot16_q8(raw1, &tg_x[1][off1]), sc1, acc1);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
        }
        if (lane16 == 0u && row < p.rows) {
            const float vals[2] = {acc0, acc1};
            for (uint m = 0u; m < 2u; ++m) {
                float v = vals[m];
                const ulong dstIdx = ulong(m) * ulong(p.rows) + ulong(row);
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
    // 2e. q8_g32_mma_m1_to_4: BM=8 (padded M<=4), BN=32, BK=64, 5,440 B SRAM -> 6 TGs/core.
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4(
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
        threadgroup half tg_b[32][68];        // 4,352 B
        threadgroup float4 tg_a_storage[34];  // 544 B (4x68 half)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 4u; // 0,16,32,48
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint4 prefW = uint4(0u);
        half  prefS = half(0.0h);
        if (validBRow && bCol + 16u <= cols) {
            prefW = *(device const uint4*)(qsRowPtr);
            prefS = scRowPtr[bCol >> 5u];
        }

        const uint aRow = tid >> 4u;         // 0..7
        const uint aCol = (tid & 15u) << 2u; // 0,4,...60

        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (aRow < M && kOuter + aCol + 4u <= cols) {
                const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(v2_bf16x4_to_f32(pk));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 64u;
            if (nextK < cols && validBRow && nextK + bCol + 16u <= cols) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            } else {
                prefW = uint4(0u);
                prefS = half(0.0h);
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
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

    // ------------------------------------------------------------------------
    // 2h. q8_g32_mma_m1_to_4_bk32: BM=8, BN=32, BK=32 (3,328 B SRAM -> 8 TGs/core).
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4_bk32(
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
        threadgroup half tg_b[32][36];         // 2,304 B
        threadgroup float4 tg_a_storage[64];   // 1,024 B (8x36 half = 576 B, reused for 4x64 float output)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 3u; // 0,8,16,24
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint2 prefW = uint2(0u);
        half prefS = half(0.0h);
        if (validBRow) {
            prefW = *(device const uint2*)(qsRowPtr);
            prefS = scRowPtr[0];
        }
        const uint aRow = tid >> 3u;          // 0..15 (first 64 threads load 8 rows)
        const uint aCol = (tid & 7u) << 2u;   // 0,4,8,12,16,20,24,28
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(prefW.y)) * prefS;
            if (tid < 64u) {
                if (aRow < M && kOuter + aCol + 4u <= cols) {
                    const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol]) = half4(v2_bf16x4_to_f32(pk));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint2*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            } else {
                prefW = uint2(0u);
                prefS = half(0.0h);
            }
            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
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

    // ------------------------------------------------------------------------
    // 2h2. q8_g32_mma_m1_to_4_bn64: BM=8, BN=64, BK=32, two accumulators per
    //      warp (N=16 per warp). Halves threadgroup count/barriers vs BN=32
    //      and doubles MMA ILP while keeping 5,184 B SRAM (~6 TGs/core).
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4_bn64(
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
        threadgroup half tg_b[64][36];         // 4,608 B
        threadgroup float4 tg_a_storage[64];   // 1,024 B (8x36 half reused for output)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint rowBase = tgid.x * 64u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 16u;
        const uint sgRowBase = rowBase + sgN0;

        const uint bRow = tid >> 1u;         // 0..63
        const uint bCol = (tid & 1u) << 4u;  // 0 or 16
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint4 prefW = uint4(0u);
        half prefS = half(0.0h);
        if (validBRow && bCol + 16u <= cols) {
            prefW = *(device const uint4*)(qsRowPtr + bCol);
            prefS = scRowPtr[bCol >> 5u];
        }

        const uint aRow = tid >> 3u;          // 0..15 (first 64 threads)
        const uint aCol = (tid & 7u) << 2u;   // 0,4,...28
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;
            if (tid < 64u) {
                if (aRow < M && kOuter + aCol + 4u <= cols) {
                    const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol]) = half4(v2_bf16x4_to_f32(pk));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow && nextK + bCol + 16u <= cols) {
                prefW = *(device const uint4*)(qsRowPtr + nextK + bCol);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            } else {
                prefW = uint4(0u);
                prefS = half(0.0h);
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> aTile, b0, b1;
                    simdgroup_load(aTile, &tg_a[0u * 36u + kk], 36u);
                    simdgroup_load(b0, &tg_b[sgN0][kk], 36u, ulong2(0, 0), true);
                    simdgroup_load(b1, &tg_b[sgN0 + 8u][kk], 36u, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(acc0, aTile, b0, acc0);
                    if (sgRowBase + 8u < p.rows) {
                        simdgroup_multiply_accumulate(acc1, aTile, b1, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = (threadgroup float*)(&tg_b[0][0]) + simdId * 128u;
            simdgroup_store(acc0, sgOut, 8u);
            if (sgRowBase + 8u < p.rows) {
                simdgroup_store(acc1, sgOut + 64u, 8u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 128u; e += 32u) {
                const uint dm = (e & 63u) >> 3u;
                const uint gR = sgRowBase + (e >> 6u) * 8u + (e & 7u);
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
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ------------------------------------------------------------------------
    // 2h3. q8_g32_mma_m1_to_4_bk64_acc2: BK=64 with two independent MMA
    //      accumulators split across K halves (lower/upper 32), summed at exit.
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4_bk64_acc2(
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
        threadgroup half tg_b[32][68];
        threadgroup float4 tg_a_storage[136];
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;
        const uint bRow = tid >> 2u;
        const uint bCol = (tid & 3u) << 4u;
        const uint gRow = rowBase + bRow;
        const bool validBRow = gRow < p.rows;
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;
        uint4 prefW = uint4(0u);
        half prefS = half(0.0h);
        if (validBRow && bCol + 16u <= cols) {
            prefW = *(device const uint4*)(qsRowPtr + bCol);
            prefS = scRowPtr[bCol >> 5u];
        }
        const uint aRow = tid >> 4u;
        const uint aCol = (tid & 15u) << 2u;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;
            if (aRow < M && kOuter + aCol + 4u <= cols) {
                const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(v2_bf16x4_to_f32(pk));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nextK = kOuter + 64u;
            if (nextK < cols && validBRow && nextK + bCol + 16u <= cols) {
                prefW = *(device const uint4*)(qsRowPtr + nextK + bCol);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            } else {
                prefW = uint4(0u);
                prefS = half(0.0h);
            }
            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                }
                for (uint kk = 32u; kk < 64u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)(&tg_b[0][0])) + simdId * 128u;
            simdgroup_store(acc0, sgOut, 8u);
            simdgroup_store(acc1, sgOut + 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
                const uint gR = sgRowBase + (e & 7u);
                if (dm < M && gR < p.rows) {
                    float v = sgOut[e] + sgOut[64u + e];
                    const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
                    if (p.activationMode == 1u) v = v2_nemo_sqrelu(v);
                    else if (p.activationMode == 2u) v += v2_bf16_to_f32(yBF16[dstIdx]);
                    yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ------------------------------------------------------------------------
    // 2h4. q8_g32_mma_m1_to_4_bk64_i2: BK=64, two accumulators interleaved
    //      in pairs (kk / kk+32) to expose independent MMA chains per warp.
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4_bk64_i2(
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
        threadgroup half tg_b[32][68];
        threadgroup float4 tg_a_storage[34];
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;
        const uint bRow = tid >> 2u;
        const uint bCol = (tid & 3u) << 4u;
        const uint gRow = rowBase + bRow;
        const bool validBRow = gRow < p.rows;
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;
        uint4 prefW = uint4(0u);
        half prefS = half(0.0h);
        if (validBRow && bCol + 16u <= cols) {
            prefW = *(device const uint4*)(qsRowPtr + bCol);
            prefS = scRowPtr[bCol >> 5u];
        }
        const uint aRow = tid >> 4u;
        const uint aCol = (tid & 15u) << 2u;
        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;
            if (aRow < M && kOuter + aCol + 4u <= cols) {
                const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(v2_bf16x4_to_f32(pk));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint nextK = kOuter + 64u;
            if (nextK < cols && validBRow && nextK + bCol + 16u <= cols) {
                prefW = *(device const uint4*)(qsRowPtr + nextK + bCol);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            } else {
                prefW = uint4(0u);
                prefS = half(0.0h);
            }
            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 32u; kk += 16u) {
                    simdgroup_matrix<half, 8, 8> b0, a0, b1, a1, b2, a2, b3, a3;
                    simdgroup_load(b0, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_load(b1, &tg_b[sgN0][kk + 32u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a1, &tg_a[0u * 68u + kk + 32u], 68u);
                    simdgroup_multiply_accumulate(acc0, a0, b0, acc0);
                    simdgroup_multiply_accumulate(acc1, a1, b1, acc1);
                    simdgroup_load(b2, &tg_b[sgN0][kk + 8u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a2, &tg_a[0u * 68u + kk + 8u], 68u);
                    simdgroup_load(b3, &tg_b[sgN0][kk + 40u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a3, &tg_a[0u * 68u + kk + 40u], 68u);
                    simdgroup_multiply_accumulate(acc0, a2, b2, acc0);
                    simdgroup_multiply_accumulate(acc1, a3, b3, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 128u;
            simdgroup_store(acc0, sgOut, 8u);
            simdgroup_store(acc1, sgOut + 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
                const uint gR = sgRowBase + (e & 7u);
                if (dm < M && gR < p.rows) {
                    float v = sgOut[e] + sgOut[64u + e];
                    const ulong dstIdx = ulong(dm) * ulong(p.rows) + ulong(gR);
                    if (p.activationMode == 1u) v = v2_nemo_sqrelu(v);
                    else if (p.activationMode == 2u) v += v2_bf16_to_f32(yBF16[dstIdx]);
                    yBF16[dstIdx] = v2_f32_to_bf16_rne(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ------------------------------------------------------------------------
    // 2f. q8_g32_mma_m1_to_4_bk128: BN=32, BK=128 (one full 32-wide group per
    // thread), 10,560 B SRAM -> 3 TGs/core, full 128B row segments per warp.
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_m1_to_4_bk128(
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
        threadgroup half  tg_b[32][132];      // 8,448 B
        threadgroup float4 tg_a_storage[132]; // 2,112 B (8x132 half; reused for output)
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        const uint bRow = tid >> 2u;         // 0..31
        const uint bCol = (tid & 3u) << 5u;  // 0,32,64,96
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols) + ulong(bCol)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint4 prefW0 = uint4(0u);
        uint4 prefW1 = uint4(0u);
        half prefS = half(0.0h);
        if (validBRow && bCol + 32u <= cols) {
            prefW0 = *(device const uint4*)(qsRowPtr);
            prefW1 = *(device const uint4*)(qsRowPtr + 16u);
            prefS = scRowPtr[bCol >> 5u];
        }

        const uint aRow = tid >> 4u;          // 0..7
        const uint aCol = (tid & 15u) << 3u;  // 0,8,...120
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 128u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW0.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW0.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW0.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW0.w)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 16u]) = half4(as_type<char4>(prefW1.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 20u]) = half4(as_type<char4>(prefW1.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 24u]) = half4(as_type<char4>(prefW1.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 28u]) = half4(as_type<char4>(prefW1.w)) * prefS;

            if (aRow < M && kOuter + aCol + 8u <= cols) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 132u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[aRow * 132u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 132u + aCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[aRow * 132u + aCol + 4u]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 128u;
            prefW0 = uint4(0u);
            prefW1 = uint4(0u);
            prefS = half(0.0h);
            if (nextK < cols && validBRow && nextK + bCol + 32u <= cols) {
                prefW0 = *(device const uint4*)(qsRowPtr + nextK);
                prefW1 = *(device const uint4*)(qsRowPtr + nextK + 16u);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            }

            if (sgRowBase < p.rows) {
                for (uint kk = 0u; kk < 128u; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 132u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u * 132u + kk], 132u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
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

    // ------------------------------------------------------------------------
    // 2g. q8_g32_mma_warp_m1_to_4: warp-independent M<=4 BK=32 MMA.
    //     Each warp owns 8 output rows and private 8x36 B/A SRAM (1,152 B per
    //     warp; 4,608 B per 4-warp TG -> 7 TGs/core = 28 warps/core) with
    //     simdgroup-only barriers, so warps stream independently.
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_warp_m1_to_4(
        device const char*          qs       [[buffer(0)]],
        device const half*          dScales  [[buffer(1)]],
        device const ushort*        xBF16    [[buffer(2)]],
        device ushort*              yBF16    [[buffer(3)]],
        constant V2Q8LinearParams&  p        [[buffer(4)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]]
    ) {
        threadgroup half tg_b[4][8][36]; // 2,304 B
        threadgroup half tg_a[4][8][36]; // 2,304 B
        const uint warpId = tid >> 5u;
        const uint lane = tid & 31u;
        const uint rowBase = tgid.x * 32u + warpId * 8u;
        if (rowBase >= p.rows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;

        const uint bRow = lane >> 2u;         // 0..7
        const uint bCol = (lane & 3u) << 3u;  // 0,8,16,24
        const uint gRow = rowBase + bRow;
        const bool validBRow = (gRow < p.rows);
        device const char* qsRowPtr = validBRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validBRow ? (dScales + ulong(gRow) * ulong(groupsPerRow)) : dScales;

        uint2 prefW = uint2(0u);
        half prefS = half(0.0h);
        if (validBRow) {
            prefW = *(device const uint2*)(qsRowPtr + bCol);
            prefS = scRowPtr[0];
        }

        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[warpId][bRow][bCol + 0u]) = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[warpId][bRow][bCol + 4u]) = half4(as_type<char4>(prefW.y)) * prefS;

            if (bRow < M) {
                const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(bRow) * ulong(cols) + ulong(kOuter + bCol));
                *(threadgroup half4*)(&tg_a[warpId][bRow][bCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                *(threadgroup half4*)(&tg_a[warpId][bRow][bCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
            } else {
                *(threadgroup half4*)(&tg_a[warpId][bRow][bCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_a[warpId][bRow][bCol + 4u]) = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validBRow) {
                prefW = *(device const uint2*)(qsRowPtr + nextK + bCol);
                prefS = scRowPtr[nextK >> 5u];
            } else {
                prefW = uint2(0u);
                prefS = half(0.0h);
            }

            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_matrix<half, 8, 8> bTile, aTile;
                simdgroup_load(bTile, &tg_b[warpId][0][kk], 36u, ulong2(0, 0), true);
                simdgroup_load(aTile, &tg_a[warpId][0][kk], 36u);
                simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* sgOut = (threadgroup float*)(&tg_a[warpId][0][0]);
        simdgroup_store(acc, sgOut, 8u);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint e = lane; e < 64u; e += 32u) {
            const uint dm = e >> 3u;
            const uint gR = rowBase + (e & 7u);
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
        // `BN = 64, BM = 24, BK = 32` (`6,336 B <= 6,553 B` SRAM = `5` TGs/core, `35.45 ms` vs `42.57 ms` for `BN = 32`!)
        threadgroup float4 tg_a_storage[108]; // 24 * 36 * 2 = 1,728 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[64][36];        // 4,608 B -> 6,336 B <= 6,553 B -> 5 TGs/core!

        const uint rowBase = tgid.x * 64u;
        if (rowBase >= p.rows) return;
        const uint M = min(24u, p.batchM);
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

        const uint bRow = tid >> 1u;        // 0..63
        const uint bCol = (tid & 1u) << 4u; // 0 or 16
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
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles0[3] = {acc00, acc10, acc20};
            simdgroup_matrix<float, 8, 8> tiles1[3] = {acc01, acc11, acc21};
            for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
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
                        if (M > 0u) acc0 = fma(v2_shortcut_dot16_q8(raw, &tg_x[0][sub + lane16 * 16u]), scale, acc0);
                        if (M > 1u) acc1 = fma(v2_shortcut_dot16_q8(raw, &tg_x[1][sub + lane16 * 16u]), scale, acc1);
                        if (M > 2u) acc2 = fma(v2_shortcut_dot16_q8(raw, &tg_x[2][sub + lane16 * 16u]), scale, acc2);
                        if (M > 3u) acc3 = fma(v2_shortcut_dot16_q8(raw, &tg_x[3][sub + lane16 * 16u]), scale, acc3);
                    } else {
                        const uint gRow = row - p.latentRows;
                        device const ushort* gp = gateBF16 + ulong(gRow) * ulong(cols) + ulong(col);
                        for (uint m = 0u; m < M; ++m) {
                            threadgroup const float* xp = &tg_x[m][sub + lane16 * 16u];
                            const float d = v2_shortcut_dot16_bf16(gp, xp);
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
        // Single-read `BM = 24, BN = 32, BK = 32` (`4,032 B` SRAM = `8/8` (`100%`) TGs/core, `3` accumulators = `0` spill on M2!)
        //   - `p.latentRows = 768` and `p.gateRows = 512` are BOTH exact multiples of `32` (`24` `down_proj` TGs + `16` `gate` TGs = `40` TGs = `4.0` full waves across `10` M2 cores!),
        //     so `isLatent` is UNIFORM across the entire `32`-row threadgroup (`0` warp divergence!) and EVERY thread reads `8` weights (`uint2` / `ulong2`) with register prefetch!
        threadgroup float4 tg_a_storage[108]; // 24 * 36 * 2 = 1,728 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[32][36];        // 2,304 B -> 4,032 B <= 4,096 B -> 8/8 TGs/core!

        const uint mStep   = (p.batchM <= 24u) ? 24u : 16u;
        const uint rowBase = tgid.x * 32u;
        const uint mBase   = tgid.y * mStep;
        const uint totalRows = p.latentRows + p.gateRows;
        if (rowBase >= totalRows || mBase >= p.batchM) return;
        const uint M = min(mStep, p.batchM - mBase);
        const uint cols = p.hiddenCols;
        const uint groups = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 2u;        // 0..31
        const uint bCol = (tid & 3u) << 3u; // 0, 8, 16, 24
        const uint gRow = rowBase + bRow;
        const bool isLatent = (gRow < p.latentRows);
        const bool validRow = (gRow < totalRows);

        uint2  prefQW = uint2(0u);
        half   prefQS = half(0.0h);
        ulong2 prefGW = ulong2(0ul);
        if (validRow) {
            if (isLatent) {
                prefQW = *(device const uint2*)(downQs + ulong(gRow) * ulong(cols) + ulong(bCol));
                prefQS = downScales[ulong(gRow) * ulong(groups)];
            } else {
                const uint gateR = gRow - p.latentRows;
                prefGW = *(device const ulong2*)(gateBF16 + ulong(gateR) * ulong(cols) + ulong(bCol));
            }
        }

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            if (validRow) {
                if (isLatent) {
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(prefQW.x)) * prefQS;
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(prefQW.y)) * prefQS;
                } else {
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(v2_bf16x4_to_f32(prefGW.x));
                    *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(v2_bf16x4_to_f32(prefGW.y));
                }
            } else {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(0.0h);
            }

            if (tid < 96u) {
                const uint aRow = tid >> 2u;        // 0..23
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const ulong2 pk = *(device const ulong2*)(xScBF16 + ulong(mBase + aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validRow) {
                if (isLatent) {
                    prefQW = *(device const uint2*)(downQs + ulong(gRow) * ulong(cols) + ulong(nextK + bCol));
                    prefQS = downScales[ulong(gRow) * ulong(groups) + ulong(nextK >> 5u)];
                } else {
                    const uint gateR = gRow - p.latentRows;
                    prefGW = *(device const ulong2*)(gateBF16 + ulong(gateR) * ulong(cols) + ulong(nextK + bCol));
                }
            }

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
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < totalRows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles[3] = {acc0, acc1, acc2};
            for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                simdgroup_store(tiles[tIdx], sgOut, 8u);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                for (uint e = laneId; e < 64u; e += 32u) {
                    const uint dm = tm0 + (e >> 3u);
                    const uint outR = sgRowBase + (e & 7u);
                    if (dm < M && outR < totalRows) {
                        const float v = sgOut[e];
                        const uint gM = mBase + dm;
                        if (outR < p.latentRows) {
                            zLatentBF16[ulong(gM) * ulong(p.latentRows) + ulong(outR)] = v2_f32_to_bf16_rne(v);
                        } else {
                            gateLogits[ulong(gM) * ulong(p.gateRows) + ulong(outR - p.latentRows)] = v;
                        }
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    kernel void v2_shortcut_downproj_and_gate_mma_m4(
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
        threadgroup half tg_b[32][68];
        threadgroup float4 tg_a_storage[68];
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint totalRows = p.latentRows + p.gateRows;
        const bool isGateTG = (tgid.x >= 24u);
        const uint tgRowLimit = 32u;
        const uint rowBase = isGateTG ? (p.latentRows + (tgid.x - 24u) * 32u) : (tgid.x * 32u);
        if (rowBase >= totalRows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.hiddenCols;
        const uint groups = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;
        const bool activeSG = true;

        const uint bRow = tid >> 2u;
        const uint bCol = (tid & 3u) << 4u;
        const uint gRow = rowBase + bRow;
        const bool validRow = (bRow < tgRowLimit) && (gRow < totalRows);
        const bool isLatent = (gRow < p.latentRows);
        const uint gateR = isLatent ? 0u : (gRow - p.latentRows);
        device const char* qsRowPtr = (validRow && isLatent) ? (downQs + ulong(gRow) * ulong(cols) + ulong(bCol)) : downQs;
        device const half* scRowPtr = (validRow && isLatent) ? (downScales + ulong(gRow) * ulong(groups)) : downScales;
        device const ushort* gateRowPtr = (validRow && !isLatent) ? (gateBF16 + ulong(gateR) * ulong(cols) + ulong(bCol)) : gateBF16;

        uint4 prefQW = uint4(0u);
        half prefQS = half(0.0h);
        ulong2 prefG0 = ulong2(0ul);
        ulong2 prefG1 = ulong2(0ul);
        if (validRow && bCol + 16u <= cols) {
            if (isLatent) {
                prefQW = *(device const uint4*)(qsRowPtr);
                prefQS = scRowPtr[bCol >> 5u];
            } else {
                const device ulong2* gp = (device const ulong2*)gateRowPtr;
                prefG0 = gp[0];
                prefG1 = gp[1];
            }
        }

        const uint aRow = tid >> 4u;
        const uint aCol = (tid & 15u) << 2u;
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            if (isLatent) {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefQW.x)) * prefQS;
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefQW.y)) * prefQS;
                *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefQW.z)) * prefQS;
                *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefQW.w)) * prefQS;
            } else if (validRow) {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(v2_bf16x4_to_f32(prefG0.x));
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(v2_bf16x4_to_f32(prefG0.y));
                *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(v2_bf16x4_to_f32(prefG1.x));
                *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(v2_bf16x4_to_f32(prefG1.y));
            } else {
                *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(0.0h);
                *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(0.0h);
            }

            if (aRow < M && kOuter + aCol + 4u <= cols) {
                const ulong pk = *(device const ulong*)(xScBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(v2_bf16x4_to_f32(pk));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 64u;
            prefQW = uint4(0u);
            prefQS = half(0.0h);
            prefG0 = ulong2(0ul);
            prefG1 = ulong2(0ul);
            if (nextK + bCol + 16u <= cols && validRow) {
                if (isLatent) {
                    prefQW = *(device const uint4*)(qsRowPtr + nextK);
                    prefQS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
                } else {
                    device const ulong2* gp = (device const ulong2*)(gateRowPtr + nextK);
                    prefG0 = gp[0];
                    prefG1 = gp[1];
                }
            }

            if (activeSG && sgRowBase < totalRows) {
                for (uint kk = 0u; kk < 32u; kk += 16u) {
                    simdgroup_matrix<half, 8, 8> b0, a0, b1, a1, b2, a2, b3, a3;
                    simdgroup_load(b0, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_load(b1, &tg_b[sgN0][kk + 32u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a1, &tg_a[0u * 68u + kk + 32u], 68u);
                    simdgroup_multiply_accumulate(acc, a0, b0, acc);
                    simdgroup_multiply_accumulate(acc1, a1, b1, acc1);
                    simdgroup_load(b2, &tg_b[sgN0][kk + 8u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a2, &tg_a[0u * 68u + kk + 8u], 68u);
                    simdgroup_load(b3, &tg_b[sgN0][kk + 40u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a3, &tg_a[0u * 68u + kk + 40u], 68u);
                    simdgroup_multiply_accumulate(acc, a2, b2, acc);
                    simdgroup_multiply_accumulate(acc1, a3, b3, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (activeSG && sgRowBase < totalRows) {
            threadgroup float* sgOut = (threadgroup float*)(&tg_b[0][0]) + simdId * 128u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_store(acc1, sgOut + 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
                const uint outR = sgRowBase + (e & 7u);
                if (dm < M && outR < totalRows && outR < rowBase + tgRowLimit) {
                    const float v = sgOut[e] + sgOut[64u + e];
                    if (outR < p.latentRows) {
                        zLatentBF16[ulong(dm) * ulong(p.latentRows) + ulong(outR)] = v2_f32_to_bf16_rne(v);
                    } else {
                        gateLogits[ulong(dm) * ulong(p.gateRows) + ulong(outR - p.latentRows)] = v;
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // ------------------------------------------------------------------------
    // 2g. `q8_g32_mma_small_n16` (`BN = 16, BK = 64`, `6,528 B` SRAM = `5` TGs/core, `2` accumulators = `0` spill!):
    //     Saturates all 10 M2 GPU cores on `rows <= 512` (`sharedW1 [256]`, `woGate [384]`, `wk/wv [256]`, `indexer [128/512]`).
    // ------------------------------------------------------------------------
    kernel void q8_g32_mma_small_n16(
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
        threadgroup half tg_b[16][68];        // 2,176 B
        threadgroup float4 tg_a_storage[272]; // 4,352 B -> 6,528 B total -> 5 TGs/core!
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        const uint rowBase = tgid.x * 16u;
        if (rowBase >= p.rows) return;
        const uint M = min(32u, p.batchM);
        const uint cols = p.cols;
        const uint groups = cols >> 5u;

        const uint sgN0 = (simdId & 1u) * 8u;
        const uint sgM0 = (simdId >> 1u) * 16u;
        const uint sgRowBase = rowBase + sgN0;

        simdgroup_matrix<float, 8, 8> acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 3u;
        const uint bCol = (tid & 7u) << 3u;
        const uint gRow = rowBase + bRow;
        const bool validRow = (gRow < p.rows);
        device const char* qsRowPtr = validRow ? (qs + ulong(gRow) * ulong(cols)) : qs;
        device const half* scRowPtr = validRow ? (dScales + ulong(gRow) * ulong(groups)) : dScales;

        const bool valid0 = validRow && (bCol < cols);
        uint2 prefW = valid0 ? *(device const uint2*)(qsRowPtr + bCol) : uint2(0u);
        half  prefS = valid0 ? scRowPtr[bCol >> 5u] : half(0.0h);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            const uint kSpan = min(64u, cols - kOuter);
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u]) = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u]) = half4(as_type<char4>(prefW.y)) * prefS;

            const uint activeA = ((M + 7u) & ~7u) * 8u;
            for (uint idx = tid; idx < activeA; idx += 128u) {
                const uint aRow = idx >> 3u;
                const uint aCol = (idx & 7u) << 3u;
                if (aRow < M && (aCol + 8u <= kSpan)) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 68u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 68u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 68u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 68u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 64u;
            if (nextK < cols) {
                const bool validNext = validRow && (nextK + bCol < cols);
                prefW = validNext ? *(device const uint2*)(qsRowPtr + nextK + bCol) : uint2(0u);
                prefS = validNext ? scRowPtr[(nextK + bCol) >> 5u] : half(0.0h);
            }

            if (sgRowBase < p.rows && sgM0 < M) {
                for (uint kk = 0u; kk < kSpan; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 68u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[sgM0 * 68u + kk], 68u);
                    simdgroup_multiply_accumulate(acc0, aTile, bTile, acc0);
                    if (sgM0 + 8u < M) {
                        simdgroup_load(aTile, &tg_a[(sgM0 + 8u) * 68u + kk], 68u);
                        simdgroup_multiply_accumulate(acc1, aTile, bTile, acc1);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.rows && sgM0 < M) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles[2] = {acc0, acc1};
            for (uint tIdx = 0u; tIdx < 2u; ++tIdx) {
                const uint tm0 = sgM0 + tIdx * 8u;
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
    // 4. 4-Way Multi-Matrix Single-Dispatch `Q8_G32` Fusion (`q8_g32_multi4_gemv_m1_to_4` & `q8_g32_multi4_mma`):
    //    Fuses up to 4 projections sharing the exact same `xBF16` (`wq+wk+wv+woGate` in 32 GDP blocks, or
    //    `wq+wk+wv+indexerWK` in 8 Sparse MQA blocks + Block-40 MTP!) into ONE dispatch, eliminating 120+ wave-tail drains!
    // ------------------------------------------------------------------------
    inline void v2_resolve_multi4_row(
        uint vRow,
        constant V2Q8Multi4Params& p,
        thread uint& localRow,
        thread uint& matRows,
        thread ulong& qsOff,
        thread ulong& scOff,
        thread ulong& outOff
    ) {
        if (vRow < p.rowEnd0) {
            localRow = vRow;
            matRows  = p.rowEnd0;
            qsOff    = p.qsOff0;
            scOff    = p.scOff0;
            outOff   = p.outOff0;
        } else if (vRow < p.rowEnd1) {
            localRow = vRow - p.rowEnd0;
            matRows  = p.rowEnd1 - p.rowEnd0;
            qsOff    = p.qsOff1;
            scOff    = p.scOff1;
            outOff   = p.outOff1;
        } else if (vRow < p.rowEnd2) {
            localRow = vRow - p.rowEnd1;
            matRows  = p.rowEnd2 - p.rowEnd1;
            qsOff    = p.qsOff2;
            scOff    = p.scOff2;
            outOff   = p.outOff2;
        } else {
            localRow = vRow - p.rowEnd2;
            matRows  = p.rowEnd3 - p.rowEnd2;
            qsOff    = p.qsOff3;
            scOff    = p.scOff3;
            outOff   = p.outOff3;
        }
    }

    inline void v2_multi4_bf16_tail(
        device const uchar* weightsBase,
        device const ushort* xBF16,
        device uchar* outBase,
        constant V2Q8Multi4Params& p,
        uint q8TgCount,
        uint tgidX,
        uint simdId,
        uint laneId
    ) {
        const uint tailRowIndex = (tgidX - q8TgCount) * 4u + simdId;
        const uint tailRows = p.bf16Rows0 + p.bf16Rows1;
        if (tailRowIndex >= tailRows) return;
        uint localRow = 0u;
        uint rows = 0u;
        ulong wOff = 0ul;
        ulong outOff = 0ul;
        if (tailRowIndex < p.bf16Rows0) {
            localRow = tailRowIndex;
            rows = p.bf16Rows0;
            wOff = p.bf16WOff0;
            outOff = p.bf16Out0;
        } else {
            localRow = tailRowIndex - p.bf16Rows0;
            rows = p.bf16Rows1;
            wOff = p.bf16WOff1;
            outOff = p.bf16Out1;
        }
        device const ushort* wRow = (device const ushort*)(weightsBase + wOff)
            + ulong(localRow) * ulong(p.cols);
        device ushort* yPtr = (device ushort*)(outBase + outOff);
        const uint M = min(4u, p.batchM);
        for (uint m = 0u; m < M; ++m) {
            device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
            float acc = 0.0f;
            for (uint c = laneId * 4u; c + 4u <= p.cols; c += 128u) {
                const float4 w4 = v2_bf16x4_to_f32(*(device const ulong*)(wRow + c));
                const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c));
                acc = fma(w4.x, x4.x, acc);
                acc = fma(w4.y, x4.y, acc);
                acc = fma(w4.z, x4.z, acc);
                acc = fma(w4.w, x4.w, acc);
            }
            acc = simd_sum(acc);
            if (laneId == 0u) {
                yPtr[ulong(m) * ulong(rows) + ulong(localRow)] = v2_f32_to_bf16_rne(acc);
            }
        }
    }

    kernel void q8_g32_multi4_gemv_m1_to_4(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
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
        if (p.bf16Rows0 + p.bf16Rows1 > 0u && tgid.x >= (p.totalRows + 7u) / 8u) {
            v2_multi4_bf16_tail(weightsBase, xBF16, outBase, p, (p.totalRows + 7u) / 8u, tgid.x, simdId, laneId);
            return;
        }
        const uint M = min(4u, p.batchM - t0);
        const uint vRow = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;

        uint localRow = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        const bool validRow = (vRow < p.totalRows);
        if (validRow) {
            v2_resolve_multi4_row(vRow, p, localRow, matRows, qsOff, scOff, outOff);
        }
        device const char* qsRow = (device const char*)(weightsBase + qsOff) + ulong(localRow) * ulong(cols);
        device const half* scRow = (device const half*)(weightsBase + scOff) + ulong(localRow) * ulong(groups);

        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            for (uint idx = tid; idx < 512u; idx += 128u) {
                const uint m = idx >> 7u;
                const uint col = (idx & 127u) << 2u;
                if (m < M && (col + 4u <= kSpan)) {
                    const ulong packed = *(device const ulong*)(xBF16 + ulong(t0 + m) * ulong(cols) + ulong(tileBase + col));
                    *(threadgroup float4*)(&tg_x[m][col]) = v2_bf16x4_to_f32(packed);
                } else {
                    *(threadgroup float4*)(&tg_x[m][col]) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint sub = 0u; sub < 512u; sub += 256u) {
                const uint col = tileBase + sub + lane16 * 16u;
                if (validRow && col < cols) {
                    const uint4 raw = *(device const uint4*)(qsRow + col);
                    const float scale = float(scRow[col >> 5u]);
                    if (M > 0u) acc0 = fma(v2_dot16_q8(raw, &tg_x[0][sub + lane16 * 16u]), scale, acc0);
                    if (M > 1u) acc1 = fma(v2_dot16_q8(raw, &tg_x[1][sub + lane16 * 16u]), scale, acc1);
                    if (M > 2u) acc2 = fma(v2_dot16_q8(raw, &tg_x[2][sub + lane16 * 16u]), scale, acc2);
                    if (M > 3u) acc3 = fma(v2_dot16_q8(raw, &tg_x[3][sub + lane16 * 16u]), scale, acc3);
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

        if (lane16 == 0u && validRow) {
            device ushort* yPtr = (device ushort*)(outBase + outOff);
            const float vals[4] = {acc0, acc1, acc2, acc3};
            for (uint m = 0u; m < M; ++m) {
                yPtr[ulong(t0 + m) * ulong(matRows) + ulong(localRow)] = v2_f32_to_bf16_rne(vals[m]);
            }
        }
    }

    kernel void q8_g32_multi4_gemv_m1(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup float tg_x[512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        if (p.bf16Rows0 + p.bf16Rows1 > 0u && tgid.x >= (p.totalRows + 7u) / 8u) {
            v2_multi4_bf16_tail(weightsBase, xBF16, outBase, p, (p.totalRows + 7u) / 8u, tgid.x, simdId, laneId);
            return;
        }
        const uint vRow = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        uint localRow = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        const bool validRow = (vRow < p.totalRows);
        if (validRow) {
            v2_resolve_multi4_row(vRow, p, localRow, matRows, qsOff, scOff, outOff);
        }
        device const char* qsRow = (device const char*)(weightsBase + qsOff) + ulong(localRow) * ulong(cols);
        device const half* scRow = (device const half*)(weightsBase + scOff) + ulong(localRow) * ulong(groups);
        float acc0 = 0.0f;
        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            const uint col = tid << 2u;
            if (col + 4u <= kSpan) {
                const ulong packed = *(device const ulong*)(xBF16 + ulong(tileBase + col));
                *(threadgroup float4*)(&tg_x[col]) = v2_bf16x4_to_f32(packed);
            } else {
                *(threadgroup float4*)(&tg_x[col]) = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint sub = 0u; sub < 512u; sub += 256u) {
                const uint qcol = tileBase + sub + lane16 * 16u;
                if (validRow && qcol < cols) {
                    const uint4 raw = *(device const uint4*)(qsRow + qcol);
                    const float scale = float(scRow[qcol >> 5u]);
                    acc0 = fma(v2_dot16_q8(raw, &tg_x[sub + lane16 * 16u]), scale, acc0);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
        }
        if (lane16 == 0u && validRow) {
            device ushort* yPtr = (device ushort*)(outBase + outOff);
            yPtr[ulong(localRow)] = v2_f32_to_bf16_rne(acc0);
        }
    }

    kernel void q8_g32_multi4_gemv_m2(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup float tg_x[2][512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        if (p.bf16Rows0 + p.bf16Rows1 > 0u && tgid.x >= (p.totalRows + 7u) / 8u) {
            v2_multi4_bf16_tail(weightsBase, xBF16, outBase, p, (p.totalRows + 7u) / 8u, tgid.x, simdId, laneId);
            return;
        }
        const uint vRow = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        uint localRow = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        const bool validRow = (vRow < p.totalRows);
        if (validRow) {
            v2_resolve_multi4_row(vRow, p, localRow, matRows, qsOff, scOff, outOff);
        }
        device const char* qsRow = (device const char*)(weightsBase + qsOff) + ulong(localRow) * ulong(cols);
        device const half* scRow = (device const half*)(weightsBase + scOff) + ulong(localRow) * ulong(groups);
        float acc0 = 0.0f;
        float acc1 = 0.0f;
        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            for (uint idx = tid; idx < 256u; idx += 128u) {
                const uint m = idx >> 7u;
                const uint col = (idx & 127u) << 2u;
                if (col + 4u <= kSpan) {
                    const ulong packed = *(device const ulong*)(xBF16 + ulong(m) * ulong(cols) + ulong(tileBase + col));
                    *(threadgroup float4*)(&tg_x[m][col]) = v2_bf16x4_to_f32(packed);
                } else {
                    *(threadgroup float4*)(&tg_x[m][col]) = float4(0.0f);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (validRow) {
                const uint off0 = lane16 * 16u;
                const uint off1 = 256u + off0;
                const uint qcol0 = tileBase + off0;
                const uint qcol1 = tileBase + off1;
                uint4 raw0 = uint4(0u), raw1 = uint4(0u);
                float sc0 = 0.0f, sc1 = 0.0f;
                if (qcol0 < cols) {
                    raw0 = *(device const uint4*)(qsRow + qcol0);
                    sc0  = float(scRow[qcol0 >> 5u]);
                }
                if (qcol1 < cols) {
                    raw1 = *(device const uint4*)(qsRow + qcol1);
                    sc1  = float(scRow[qcol1 >> 5u]);
                }
                if (qcol0 < cols) {
                    acc0 = fma(v2_dot16_q8(raw0, &tg_x[0][off0]), sc0, acc0);
                    acc1 = fma(v2_dot16_q8(raw0, &tg_x[1][off0]), sc0, acc1);
                }
                if (qcol1 < cols) {
                    acc0 = fma(v2_dot16_q8(raw1, &tg_x[0][off1]), sc1, acc0);
                    acc1 = fma(v2_dot16_q8(raw1, &tg_x[1][off1]), sc1, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
            acc1 += simd_shuffle_xor(acc1, off);
        }
        if (lane16 == 0u && validRow) {
            device ushort* yPtr = (device ushort*)(outBase + outOff);
            yPtr[ulong(localRow)] = v2_f32_to_bf16_rne(acc0);
            yPtr[ulong(matRows) + ulong(localRow)] = v2_f32_to_bf16_rne(acc1);
        }
    }

    kernel void q8_g32_multi4_gemv_m1_fast(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup float tg_x[512];
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        if (tgid.y != 0u) return;
        if (p.bf16Rows0 + p.bf16Rows1 > 0u && tgid.x >= (p.totalRows + 7u) / 8u) {
            v2_multi4_bf16_tail(weightsBase, xBF16, outBase, p, (p.totalRows + 7u) / 8u, tgid.x, simdId, laneId);
            return;
        }
        const uint vRow = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        uint localRow = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        const bool validRow = (vRow < p.totalRows);
        if (validRow) {
            v2_resolve_multi4_row(vRow, p, localRow, matRows, qsOff, scOff, outOff);
        }
        device const char* qsRow = (device const char*)(weightsBase + qsOff) + ulong(localRow) * ulong(cols);
        device const half* scRow = (device const half*)(weightsBase + scOff) + ulong(localRow) * ulong(groups);
        float acc0 = 0.0f;
        for (uint tileBase = 0u; tileBase < cols; tileBase += 512u) {
            const uint kSpan = min(512u, cols - tileBase);
            const uint col = tid << 2u;
            if (col + 4u <= kSpan) {
                const ulong packed = *(device const ulong*)(xBF16 + ulong(tileBase + col));
                *(threadgroup float4*)(&tg_x[col]) = v2_bf16x4_to_f32(packed);
            } else {
                *(threadgroup float4*)(&tg_x[col]) = float4(0.0f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const uint off0 = lane16 * 16u;
            const uint off1 = 256u + off0;
            const uint qcol0 = tileBase + off0;
            const uint qcol1 = tileBase + off1;
            if (validRow) {
                uint4 raw0 = uint4(0u), raw1 = uint4(0u);
                float sc0 = 0.0f, sc1 = 0.0f;
                if (qcol0 < cols) {
                    raw0 = *(device const uint4*)(qsRow + qcol0);
                    sc0  = float(scRow[qcol0 >> 5u]);
                }
                if (qcol1 < cols) {
                    raw1 = *(device const uint4*)(qsRow + qcol1);
                    sc1  = float(scRow[qcol1 >> 5u]);
                }
                if (qcol0 < cols) acc0 = fma(v2_dot16_q8(raw0, &tg_x[off0]), sc0, acc0);
                if (qcol1 < cols) acc0 = fma(v2_dot16_q8(raw1, &tg_x[off1]), sc1, acc0);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        for (ushort off = 8u; off >= 1u; off >>= 1u) {
            acc0 += simd_shuffle_xor(acc0, off);
        }
        if (lane16 == 0u && validRow) {
            device ushort* yPtr = (device ushort*)(outBase + outOff);
            yPtr[ulong(localRow)] = v2_f32_to_bf16_rne(acc0);
        }
    }

    kernel void q8_g32_multi4_mma_m4(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup half2 tg_b[32][34]; // 32 rows x 68 cols half = 4,352 B
        threadgroup float4 tg_a_storage[34];
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;

        if (p.bf16Rows0 + p.bf16Rows1 > 0u && tgid.x >= (p.totalRows + 31u) / 32u) {
            v2_multi4_bf16_tail(weightsBase, xBF16, outBase, p, (p.totalRows + 31u) / 32u, tgid.x, simdId, laneId);
            return;
        }
        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.totalRows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        uint localRowBase = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        v2_resolve_multi4_row(rowBase, p, localRowBase, matRows, qsOff, scOff, outOff);
        device const char* qsBase = (device const char*)(weightsBase + qsOff);
        device const half* scBase = (device const half*)(weightsBase + scOff);
        device ushort*     yBase  = (device ushort*)(outBase + outOff);

        const uint bRow = tid >> 2u;
        const uint bCol = (tid & 3u) << 4u;
        const uint localRow = localRowBase + bRow;
        const bool validBRow = (localRow < matRows);
        device const char* qsRowPtr = validBRow ? (qsBase + ulong(localRow) * ulong(cols) + ulong(bCol)) : qsBase;
        device const half* scRowPtr = validBRow ? (scBase + ulong(localRow) * ulong(groupsPerRow)) : scBase;

        uint4 prefW = uint4(0u);
        half prefS = half(0.0h);
        if (validBRow && bCol + 16u <= cols) {
            prefW = *(device const uint4*)(qsRowPtr);
            prefS = scRowPtr[bCol >> 5u];
        }
        const uint aRow = tid >> 4u;
        const uint aCol = (tid & 15u) << 2u;
        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 64u) {
            *(threadgroup half4*)(&tg_b[bRow][(bCol >> 1u) + 0u]) = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][(bCol >> 1u) + 2u]) = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][(bCol >> 1u) + 4u]) = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][(bCol >> 1u) + 6u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (aRow < M && kOuter + aCol + 4u <= cols) {
                const ulong pk = *(device const ulong*)(xBF16 + ulong(aRow) * ulong(cols) + ulong(kOuter + aCol));
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(v2_bf16x4_to_f32(pk));
            } else {
                *(threadgroup half4*)(&tg_a[aRow * 68u + aCol]) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 64u;
            prefW = uint4(0u);
            prefS = half(0.0h);
            if (nextK < cols && validBRow && nextK + bCol + 16u <= cols) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[(nextK >> 5u) + (bCol >> 5u)];
            }

            if (sgRowBase < p.totalRows) {
                for (uint kk = 0u; kk < 32u; kk += 16u) {
                    simdgroup_matrix<half, 8, 8> b0, a0, b1, a1, b2, a2, b3, a3;
                    simdgroup_load(b0, (threadgroup const half*)&tg_b[sgN0][kk >> 1u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a0, &tg_a[0u * 68u + kk], 68u);
                    simdgroup_load(b1, (threadgroup const half*)&tg_b[sgN0][(kk + 32u) >> 1u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a1, &tg_a[0u * 68u + kk + 32u], 68u);
                    simdgroup_multiply_accumulate(acc, a0, b0, acc);
                    simdgroup_multiply_accumulate(acc1, a1, b1, acc1);
                    simdgroup_load(b2, (threadgroup const half*)&tg_b[sgN0][(kk + 8u) >> 1u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a2, &tg_a[0u * 68u + kk + 8u], 68u);
                    simdgroup_load(b3, (threadgroup const half*)&tg_b[sgN0][(kk + 40u) >> 1u], 68u, ulong2(0, 0), true);
                    simdgroup_load(a3, &tg_a[0u * 68u + kk + 40u], 68u);
                    simdgroup_multiply_accumulate(acc, a2, b2, acc);
                    simdgroup_multiply_accumulate(acc1, a3, b3, acc1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.totalRows) {
            threadgroup float* sgOut = (threadgroup float*)(&tg_b[0][0]) + simdId * 128u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_store(acc1, sgOut + 64u, 8u);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
                const uint gR = sgRowBase + (e & 7u);
                const uint localOut = localRowBase + sgN0 + (e & 7u);
                if (dm < M && gR < p.totalRows && localOut < matRows) {
                    const float v = sgOut[e] + sgOut[64u + e];
                    yBase[ulong(dm) * ulong(matRows) + ulong(localOut)] = v2_f32_to_bf16_rne(v);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    kernel void q8_g32_multi4_mma_m4_bk128(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        threadgroup half tg_b[32][132]; // 8,448 B (128-contiguous-byte coalesced rows)
        threadgroup half tg_a[8][132];  // 2,112 B -> 10,560 B total -> 3 TGs/core

        const uint rowBase = tgid.x * 32u;
        if (rowBase >= p.totalRows) return;
        const uint M = min(4u, p.batchM);
        const uint cols = p.cols;
        const uint groupsPerRow = cols >> 5u;
        const uint sgN0 = simdId * 8u;
        const uint sgRowBase = rowBase + sgN0;

        uint localRowBase = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        v2_resolve_multi4_row(rowBase, p, localRowBase, matRows, qsOff, scOff, outOff);
        device const char* qsBase = (device const char*)(weightsBase + qsOff);
        device const half* scBase = (device const half*)(weightsBase + scOff);
        device ushort*     yBase  = (device ushort*)(outBase + outOff);

        const uint bRow = tid >> 2u;          // 0..31
        const uint bSub = (tid & 3u) << 5u;   // 0, 32, 64, 96
        const uint localRow = localRowBase + bRow;
        const bool validBRow = (localRow < matRows);
        device const char* qsRowPtr = validBRow ? (qsBase + ulong(localRow) * ulong(cols)) : qsBase;
        device const half* scRowPtr = validBRow ? (scBase + ulong(localRow) * ulong(groupsPerRow)) : scBase;

        const bool valid0 = validBRow && (bSub < cols);
        const bool valid01 = validBRow && (bSub + 16u < cols);
        uint4 prefW0 = valid0 ? *(device const uint4*)(qsRowPtr + bSub) : uint4(0u);
        uint4 prefW1 = valid01 ? *(device const uint4*)(qsRowPtr + bSub + 16u) : uint4(0u);
        half prefS0 = valid0 ? scRowPtr[bSub >> 5u] : half(0.0h);
        half prefS1 = valid01 ? scRowPtr[(bSub + 16u) >> 5u] : half(0.0h);

        simdgroup_matrix<float, 8, 8> acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 128u) {
            const uint kSpan = min(128u, cols - kOuter);
            *(threadgroup half4*)(&tg_b[bRow][bSub + 0u])  = half4(as_type<char4>(prefW0.x)) * prefS0;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 4u])  = half4(as_type<char4>(prefW0.y)) * prefS0;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 8u])  = half4(as_type<char4>(prefW0.z)) * prefS0;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 12u]) = half4(as_type<char4>(prefW0.w)) * prefS0;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 16u]) = half4(as_type<char4>(prefW1.x)) * prefS1;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 20u]) = half4(as_type<char4>(prefW1.y)) * prefS1;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 24u]) = half4(as_type<char4>(prefW1.z)) * prefS1;
            *(threadgroup half4*)(&tg_b[bRow][bSub + 28u]) = half4(as_type<char4>(prefW1.w)) * prefS1;

            if (tid < 64u) {
                const uint aRow = tid >> 4u;
                const uint aCol = (tid & 15u) << 3u;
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
            prefW0 = uint4(0u);
            prefW1 = uint4(0u);
            prefS0 = half(0.0h);
            prefS1 = half(0.0h);
            if (nextK < cols && validBRow) {
                if (nextK + bSub < cols) {
                    prefW0 = *(device const uint4*)(qsRowPtr + nextK + bSub);
                    prefS0 = scRowPtr[(nextK + bSub) >> 5u];
                }
                if (nextK + bSub + 16u < cols) {
                    prefW1 = *(device const uint4*)(qsRowPtr + nextK + bSub + 16u);
                    prefS1 = scRowPtr[(nextK + bSub + 16u) >> 5u];
                }
            }

            if (sgRowBase < p.totalRows) {
                for (uint kk = 0u; kk < kSpan; kk += 8u) {
                    simdgroup_matrix<half, 8, 8> bTile, aTile;
                    simdgroup_load(bTile, &tg_b[sgN0][kk], 132u, ulong2(0, 0), true);
                    simdgroup_load(aTile, &tg_a[0u][kk], 132u);
                    simdgroup_multiply_accumulate(acc, aTile, bTile, acc);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.totalRows) {
            threadgroup float* sgOut = (threadgroup float*)(&tg_b[0][0]) + simdId * 64u;
            simdgroup_store(acc, sgOut, 8u);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint e = laneId; e < 64u; e += 32u) {
                const uint dm = e >> 3u;
                const uint gR = sgRowBase + (e & 7u);
                const uint localOut = localRowBase + sgN0 + (e & 7u);
                if (dm < M && gR < p.totalRows && localOut < matRows) {
                    const float v = sgOut[e];
                    yBase[ulong(dm) * ulong(matRows) + ulong(localOut)] = v2_f32_to_bf16_rne(v);
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    kernel void q8_g32_multi4_mma(
        device const uchar*          weightsBase [[buffer(0)]],
        device const ushort*         xBF16       [[buffer(1)]],
        device uchar*                outBase     [[buffer(2)]],
        constant V2Q8Multi4Params&   p           [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        // Single-read `BM = 24, BN = 64, BK = 32` (`6,336 B <= 6,553 B` SRAM = `5` TGs/core; exact `64`-aligned slice boundaries `[768, 2304, 1152, 384]` & `[1024, 256, 256, 128]`!)
        threadgroup float4 tg_a_storage[108]; // 24 * 36 * 2 = 1,728 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[64][36];        // 4,608 B -> 6,336 B <= 6,553 B -> 5 TGs/core!

        const uint mStep    = (p.batchM <= 24u) ? 24u : 16u;
        const uint vRowBase = tgid.x * 64u;
        const uint mBase    = tgid.y * mStep;
        if (vRowBase >= p.totalRows || mBase >= p.batchM) return;
        const uint M = min(mStep, p.batchM - mBase);
        const uint cols = p.cols;
        const uint groups = cols >> 5u;
        const uint sgN0 = simdId * 16u;

        uint localRowBase = 0u, matRows = 0u;
        ulong qsOff = 0ul, scOff = 0ul, outOff = 0ul;
        v2_resolve_multi4_row(vRowBase, p, localRowBase, matRows, qsOff, scOff, outOff);

        device const char* qsBase = (device const char*)(weightsBase + qsOff);
        device const half* scBase = (device const half*)(weightsBase + scOff);
        device ushort*     yBase  = (device ushort*)(outBase + outOff);

        const uint bRow = tid >> 1u;        // 0..63
        const uint bCol = (tid & 1u) << 4u; // 0 or 16
        const uint gRow = localRowBase + bRow;
        const bool validRow = (gRow < matRows);
        device const char* qsRowPtr = validRow ? (qsBase + ulong(gRow) * ulong(cols) + ulong(bCol)) : qsBase;
        device const half* scRowPtr = validRow ? (scBase + ulong(gRow) * ulong(groups)) : scBase;

        uint4 prefW = validRow ? *(device const uint4*)(qsRowPtr) : uint4(0u);
        half  prefS = validRow ? scRowPtr[0] : half(0.0h);

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint kOuter = 0u; kOuter < cols; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (tid < 96u) {
                const uint aRow = tid >> 2u;        // 0..23
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const ulong2 pk = *(device const ulong2*)(xBF16 + ulong(mBase + aRow) * ulong(cols) + ulong(kOuter + aCol));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(v2_bf16x4_to_f32(pk.x));
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(v2_bf16x4_to_f32(pk.y));
                } else {
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 0u]) = half4(0.0h);
                    *(threadgroup half4*)(&tg_a[aRow * 36u + aCol + 4u]) = half4(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < cols && validRow) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (localRowBase + sgN0 < matRows) {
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
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        const uint sgRowBase = localRowBase + sgN0;
        if (sgRowBase < matRows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles0[3] = {acc00, acc10, acc20};
            simdgroup_matrix<float, 8, 8> tiles1[3] = {acc01, acc11, acc21};
            for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= matRows) break;
                    simdgroup_store(nSub == 0u ? tiles0[tIdx] : tiles1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint gR = sgRowBase + nOff + (e & 7u);
                        if (dm < M && gR < matRows) {
                            yBase[ulong(mBase + dm) * ulong(matRows) + ulong(gR)] = v2_f32_to_bf16_rne(sgOut[e]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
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
        if (m >= batchM || tid >= 32u) return;
        const uint lane = tid;

        device const float* lRow = gateLogits + ulong(m) * 512ul;
        float keys[16];
        for (uint i = 0u; i < 16u; ++i) {
            const uint e = lane + i * 32u;
            const float s = 1.0f / (1.0f + precise::exp(-lRow[e]));
            float k = s + biases[e];
            if (isnan(k)) k = INFINITY;
            keys[i] = k;
        }

        float sum = 0.0f;
        for (uint k = 0u; k < 10u; ++k) {
            float bestVal = -INFINITY;
            uint  bestIdx = 512u;
            for (uint i = 0u; i < 16u; ++i) {
                const float v = keys[i];
                const uint e = lane + i * 32u;
                if (v > bestVal || (v == bestVal && e < bestIdx)) {
                    bestVal = v;
                    bestIdx = e;
                }
            }
            for (ushort off = 16u; off >= 1u; off >>= 1u) {
                const float ov = simd_shuffle_xor(bestVal, off);
                const uint  oi = simd_shuffle_xor(bestIdx, off);
                if (ov > bestVal || (ov == bestVal && oi < bestIdx)) {
                    bestVal = ov;
                    bestIdx = oi;
                }
            }
            for (uint i = 0u; i < 16u; ++i) {
                if (lane + i * 32u == bestIdx) keys[i] = -INFINITY;
            }
            if (lane == 0u) {
                const float raw = 1.0f / (1.0f + precise::exp(-lRow[bestIdx]));
                top10IDs[ulong(m) * 10ul + ulong(k)] = ushort(bestIdx);
                top10Wts[ulong(m) * 10ul + ulong(k)] = raw;
                sum += raw;
            }
        }
        if (lane == 0u) {
            const float inv = 3.16f / fmax(sum, 1e-20f);
            for (uint k = 0u; k < 10u; ++k) {
                device float* outWt = top10Wts + ulong(m) * 10ul + ulong(k);
                *outWt = *outWt * inv;
            }
        }
    }

    // ------------------------------------------------------------------------
    // 3b2. Pre-normalized routed shard variants (`V3-IDEA-38b`): compute the
    // RMSNorm'd 192-column shard once per wave (instead of 384 times inside
    // every up-projection TG), then run the dot/accumulate kernel without
    // threadgroup barriers or repeated norm loads.
    // ------------------------------------------------------------------------
    kernel void v2_routed_norm_preshard_bf16(
        device const ushort*           routedLatent768BF16 [[buffer(0)]],
        device const ushort*           latentNormWeight768 [[buffer(1)]],
        device ushort*                 normShardBF16       [[buffer(2)]],
        constant V2RoutedExitParams&   p                   [[buffer(3)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        const uint m = tgid.x;
        if (m >= p.batchM) return;
        threadgroup float tg_sq[4];
        device const ushort* latRow = routedLatent768BF16 + ulong(m) * 768ul;
        float localSq = 0.0f;
        for (uint d = tid; d < 768u; d += 128u) {
            const float v = v2_bf16_to_f32(latRow[d]);
            localSq = fma(v, v, localSq);
        }
        const float sgSq = simd_sum(localSq);
        if (laneId == 0u) tg_sq[simdId] = sgSq;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float totalSq = (tg_sq[0] + tg_sq[1]) + (tg_sq[2] + tg_sq[3]);
        const float invRms = (totalSq > 0.0f) ? rsqrt(totalSq * (1.0f / 768.0f) + p.eps) : 0.0f;
        const uint sliceStart = p.rankIndex * 192u;
        for (uint c = tid; c < 192u; c += 128u) {
            const uint gCol = sliceStart + c;
            const float raw = v2_bf16_to_f32(latRow[gCol]);
            const float nw = v2_bf16_to_f32(latentNormWeight768[gCol]);
            const ushort b16 = v2_f32_to_bf16_rne(raw * invRms * nw);
            normShardBF16[ulong(m) * 192ul + ulong(c)] = b16;
        }
    }

    kernel void v2_routed_norm_sharded_upproj_add_prenorm(
        device const ushort*           normShardBF16        [[buffer(0)]],
        device const char*             upShardQs            [[buffer(1)]],
        device const half*             upShardScales        [[buffer(2)]],
        device ushort*                 sharedOut3072BF16    [[buffer(3)]],
        constant V2RoutedExitParams&   p                    [[buffer(4)]],
        uint3 tgid   [[threadgroup_position_in_grid]],
        uint  tid    [[thread_index_in_threadgroup]],
        uint  simdId [[simdgroup_index_in_threadgroup]],
        uint  laneId [[thread_index_in_simdgroup]]
    ) {
        (void)tid;
        const uint t0 = tgid.y * 4u;
        if (t0 >= p.batchM) return;
        const uint M = min(4u, p.batchM - t0);
        const uint row = tgid.x * 8u + simdId * 2u + (laneId >> 4u);
        const uint lane16 = laneId & 15u;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (row < p.hiddenRows) {
            device const char* qsRow = upShardQs + ulong(row) * 192ul;
            device const half* dRow = upShardScales + ulong(row) * 6ul;
            for (uint col = lane16 * 4u; col < 192u; col += 64u) {
                const float4 wv = float4(*(device const char4*)(qsRow + col)) * float(dRow[col >> 5u]);
                if (M > 0u) {
                    const float4 x0 = v2_bf16x4_to_f32(*(device const ulong*)(normShardBF16 + ulong(t0 + 0u) * 192ul + col));
                    acc0 += dot(wv, x0);
                }
                if (M > 1u) {
                    const float4 x1 = v2_bf16x4_to_f32(*(device const ulong*)(normShardBF16 + ulong(t0 + 1u) * 192ul + col));
                    acc1 += dot(wv, x1);
                }
                if (M > 2u) {
                    const float4 x2 = v2_bf16x4_to_f32(*(device const ulong*)(normShardBF16 + ulong(t0 + 2u) * 192ul + col));
                    acc2 += dot(wv, x2);
                }
                if (M > 3u) {
                    const float4 x3 = v2_bf16x4_to_f32(*(device const ulong*)(normShardBF16 + ulong(t0 + 3u) * 192ul + col));
                    acc3 += dot(wv, x3);
                }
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
        // Single-read `BM = 24, BN = 64, BK = 32` (`6,432 B <= 6,553 B` SRAM = `5` TGs/core, `0` spill!) for `M <= 24`,
        // falling back to `2` `BM = 16` `tgid.y` tiles ONLY when `M = 25..32`!
        const uint mStep   = (p.batchM <= 24u) ? 24u : 16u;
        const uint rowBase = tgid.x * 64u;
        const uint mBase   = tgid.y * mStep;
        if (rowBase >= p.hiddenRows || mBase >= p.batchM) return;
        const uint M = min(mStep, p.batchM - mBase);
        const uint sgN0 = simdId * 16u;
        const uint sgRowBase = rowBase + sgN0;
        const uint sliceStart = p.rankIndex * 192u;

        threadgroup float tg_invRms[24];      // 96 B
        threadgroup float4 tg_a_storage[108]; // 1,728 B
        threadgroup half* tg_a = (threadgroup half*)tg_a_storage;
        threadgroup half tg_b[64][36];        // 4,608 B -> 6,432 B <= 6,553 B -> 5 TGs/core, 0 spill!

        for (uint m = simdId; m < M; m += 4u) {
            device const ushort* latRow = routedLatent768BF16 + ulong(mBase + m) * 768ul;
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

        simdgroup_matrix<float, 8, 8> acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_matrix<float, 8, 8> acc21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint bRow = tid >> 1u;        // 0..63
        const uint bCol = (tid & 1u) << 4u; // 0 or 16
        const uint gRow = rowBase + bRow;
        const bool validRow = (gRow < p.hiddenRows);
        device const char* qsRowPtr = validRow ? (upShardQs + ulong(gRow) * 192ul + ulong(bCol)) : upShardQs;
        device const half* scRowPtr = validRow ? (upShardScales + ulong(gRow) * 6ul) : upShardScales;

        uint4 prefW = validRow ? *(device const uint4*)(qsRowPtr) : uint4(0u);
        half  prefS = validRow ? scRowPtr[0] : half(0.0h);

        for (uint kOuter = 0u; kOuter < 192u; kOuter += 32u) {
            *(threadgroup half4*)(&tg_b[bRow][bCol + 0u])  = half4(as_type<char4>(prefW.x)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 4u])  = half4(as_type<char4>(prefW.y)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 8u])  = half4(as_type<char4>(prefW.z)) * prefS;
            *(threadgroup half4*)(&tg_b[bRow][bCol + 12u]) = half4(as_type<char4>(prefW.w)) * prefS;

            if (tid < 96u) {
                const uint aRow = tid >> 2u;        // 0..23
                const uint aCol = (tid & 3u) << 3u; // 0, 8, 16, 24
                if (aRow < M) {
                    const float invRms = tg_invRms[aRow];
                    const uint gCol0 = sliceStart + kOuter + aCol;
                    const ulong2 lr = *(device const ulong2*)(routedLatent768BF16 + ulong(mBase + aRow) * 768ul + ulong(gCol0));
                    const ulong2 nw = *(device const ulong2*)(latentNormWeight768 + ulong(gCol0));
                    const float4 f0 = v2_bf16x4_to_f32(lr.x) * invRms * v2_bf16x4_to_f32(nw.x);
                    const float4 f1 = v2_bf16x4_to_f32(lr.y) * invRms * v2_bf16x4_to_f32(nw.y);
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
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint nextK = kOuter + 32u;
            if (nextK < 192u && validRow) {
                prefW = *(device const uint4*)(qsRowPtr + nextK);
                prefS = scRowPtr[nextK >> 5u];
            }

            if (sgRowBase < p.hiddenRows) {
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
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (sgRowBase < p.hiddenRows) {
            threadgroup float* sgOut = ((threadgroup float*)tg_a_storage) + simdId * 64u;
            simdgroup_matrix<float, 8, 8> tiles0[3] = {acc00, acc10, acc20};
            simdgroup_matrix<float, 8, 8> tiles1[3] = {acc01, acc11, acc21};
            for (uint tIdx = 0u; tIdx < 3u; ++tIdx) {
                const uint tm0 = tIdx * 8u;
                if (tm0 >= M) break;
                for (uint nSub = 0u; nSub < 2u; ++nSub) {
                    const uint nOff = nSub * 8u;
                    if (sgRowBase + nOff >= p.hiddenRows) break;
                    simdgroup_store(nSub == 0u ? tiles0[tIdx] : tiles1[tIdx], sgOut, 8u);
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint e = laneId; e < 64u; e += 32u) {
                        const uint dm = tm0 + (e >> 3u);
                        const uint outR = sgRowBase + nOff + (e & 7u);
                        if (dm < M && outR < p.hiddenRows) {
                            const ulong dstIdx = ulong(mBase + dm) * ulong(p.hiddenRows) + ulong(outR);
                            const float prev = v2_bf16_to_f32(sharedOut3072BF16[dstIdx]);
                            sharedOut3072BF16[dstIdx] = v2_f32_to_bf16_rne(prev + sgOut[e]);
                        }
                    }
                    simdgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }
    }
    """
}

/// Precompiled compute pipeline state bundle for `V2-M2.1`.
public final class Q8G32LinearPipelines: @unchecked Sendable {
    public let gemvM1PSO: MTLComputePipelineState
    public let gemvM1FastPSO: MTLComputePipelineState
    public let gemvM2PSO: MTLComputePipelineState
    public let gemvM1To4PSO: MTLComputePipelineState
    public let mmaM1To4PSO: MTLComputePipelineState
    public let mmaM1To4BK128PSO: MTLComputePipelineState
    public let mmaWarpM1To4PSO: MTLComputePipelineState
    public let mmaM1To4BK32PSO: MTLComputePipelineState
    public let mmaM1To4BN64PSO: MTLComputePipelineState
    public let mmaM1To4BK64Acc2PSO: MTLComputePipelineState
    public let mmaM1To4BK64I2PSO: MTLComputePipelineState
    public let gemmB16FastPSO: MTLComputePipelineState
    public let mmaM5To32PSO: MTLComputePipelineState
    public let mmaM5To8PSO: MTLComputePipelineState
    public let mmaM9To16PSO: MTLComputePipelineState
    public let mmaM17To24PSO: MTLComputePipelineState
    public let mmaM17To24CoalescedPSO: MTLComputePipelineState
    public let mmaSmallN16PSO: MTLComputePipelineState
    public let multi4GemvM1PSO: MTLComputePipelineState
    public let multi4GemvM1FastPSO: MTLComputePipelineState
    public let multi4GemvM2PSO: MTLComputePipelineState
    public let multi4GemvPSO: MTLComputePipelineState
    public let multi4MMAPSO: MTLComputePipelineState
    public let multi4MMAM4PSO: MTLComputePipelineState
    public let multi4MMAM4BK128PSO: MTLComputePipelineState
    public let useCoalescedBK128ForM17To24: Bool
    public let useM1To4MMA: Bool
    public let useFusedM4MMA: Bool
    public let useFusedM4MMALe4: Bool
    public let useM4BK128: Bool
    public let useM4Warp: Bool
    public let useM4BK32: Bool
    public let useM4FusedBK128: Bool
    public let useM4GEMV: Bool
    public let useM4GemvSmall: Bool
    public let useM4BN64: Bool
    public let useShortcutGEMV: Bool
    public let useM4BK64Acc2: Bool
    public let useM4BK64I2: Bool
    public let forceGEMVAllM: Bool
    public let useFusedM4GEMV: Bool
    public let useRoutedUpAddGEMV: Bool
    public let useM1SharedTo4: Bool
    public let useNoFusedMulti: Bool
    public let useM2GemvSpec: Bool
    public let useM1GemvFast: Bool
    public let useRoutedNormPrenorm: Bool
    public let useRoutedNormNoBarrier: Bool
    public let shortcutDownAndGatePSO: MTLComputePipelineState
    public let shortcutDownAndGateMMAPSO: MTLComputePipelineState
    public let shortcutDownAndGateMMAM4PSO: MTLComputePipelineState
    public let routerTopK10PSO: MTLComputePipelineState
    public let routedNormShardedUpAddPSO: MTLComputePipelineState
    public let routedNormShardedUpAddMMAPSO: MTLComputePipelineState
    public let routedNormPreshardPSO: MTLComputePipelineState
    public let routedNormShardedUpAddPrenormPSO: MTLComputePipelineState

    public struct FusedProjectionSlice: Sendable {
        public let qsOffset: Int
        public let scalesOffset: Int
        public let yOffset: Int
        public let rows: Int

        public init(qsOffset: Int, scalesOffset: Int, yOffset: Int, rows: Int) {
            self.qsOffset = qsOffset
            self.scalesOffset = scalesOffset
            self.yOffset = yOffset
            self.rows = rows
        }
    }

    /// Optional BF16 tail rows (`w_decay [6,3072]` + `w_beta [18,3072]`) fused
    /// into the same multi4 GEMV dispatch (`V3-IDEA-34` multi5 fusion).
    public struct BF16Tail: Sendable {
        public let w0Offset: Int
        public let rows0: Int
        public let y0Offset: Int
        public let w1Offset: Int
        public let rows1: Int
        public let y1Offset: Int

        public init(
            w0Offset: Int, rows0: Int, y0Offset: Int,
            w1Offset: Int, rows1: Int, y1Offset: Int
        ) {
            self.w0Offset = w0Offset
            self.rows0 = rows0
            self.y0Offset = y0Offset
            self.w1Offset = w1Offset
            self.rows1 = rows1
            self.y1Offset = y1Offset
        }
    }

    public init(shaderLibrary: V2ShaderLibrary, forceGEMVAllM: Bool = false) throws {
        let dev = shaderLibrary.device
        let lib = shaderLibrary.library
        self.forceGEMVAllM = forceGEMVAllM
        self.useFusedM4GEMV = ProcessInfo.processInfo.environment["TTDD_V2_FUSED_M4_GEMV"] == "1"
        self.useRoutedUpAddGEMV = ProcessInfo.processInfo.environment["TTDD_V3_UPADD_GEMV"] == "1"
        self.useM1SharedTo4 = ProcessInfo.processInfo.environment["TTDD_V2_SHARED_M1_TO4"] == "1"
        self.useNoFusedMulti = ProcessInfo.processInfo.environment["TTDD_V2_NO_FUSED_MULTI"] == "1"
        self.useM2GemvSpec = ProcessInfo.processInfo.environment["TTDD_V3_GEMV_M2"] != "0"
        self.useM1GemvFast = ProcessInfo.processInfo.environment["TTDD_V3_GEMV_M1_FAST"] != "0"
        self.useRoutedNormPrenorm = ProcessInfo.processInfo.environment["TTDD_V3_ROUTED_UPADD_PRENORM"] != "0"
        self.useRoutedNormNoBarrier = ProcessInfo.processInfo.environment["TTDD_V3_UPADD_NO_BARRIER"] != "0"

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
        self.gemvM1PSO = try makePSO("q8_g32_gemv_m1")
        self.gemvM1FastPSO = try makePSO("q8_g32_gemv_m1_fast")
        self.gemvM2PSO = try makePSO("q8_g32_gemv_m2")
        self.gemvM1To4PSO = try makePSO("q8_g32_gemv_m1_to_4")
        self.mmaM1To4PSO = try makePSO("q8_g32_mma_m1_to_4")
        self.mmaM1To4BK128PSO = try makePSO("q8_g32_mma_m1_to_4_bk128")
        self.mmaWarpM1To4PSO = try makePSO("q8_g32_mma_warp_m1_to_4")
        self.mmaM1To4BK32PSO = try makePSO("q8_g32_mma_m1_to_4_bk32")
        self.mmaM1To4BN64PSO = try makePSO("q8_g32_mma_m1_to_4_bn64")
        self.mmaM1To4BK64Acc2PSO = try makePSO("q8_g32_mma_m1_to_4_bk64_acc2")
        self.mmaM1To4BK64I2PSO = try makePSO("q8_g32_mma_m1_to_4_bk64_i2")
        self.gemmB16FastPSO = mmaMid16PSO
        self.mmaM5To32PSO = mmaPSO
        self.mmaM5To8PSO = mmaSmallPSO
        self.mmaM9To16PSO = mmaMid16PSO
        self.mmaM17To24PSO = mmaMediumPSO
        self.mmaM17To24CoalescedPSO = mmaMediumCoalPSO
        self.mmaSmallN16PSO = try makePSO("q8_g32_mma_small_n16")
        self.multi4GemvM1PSO = try makePSO("q8_g32_multi4_gemv_m1")
        self.multi4GemvM1FastPSO = try makePSO("q8_g32_multi4_gemv_m1_fast")
        self.multi4GemvM2PSO = try makePSO("q8_g32_multi4_gemv_m2")
        self.multi4GemvPSO = try makePSO("q8_g32_multi4_gemv_m1_to_4")
        self.multi4MMAPSO = try makePSO("q8_g32_multi4_mma")
        self.multi4MMAM4PSO = try makePSO("q8_g32_multi4_mma_m4")
        self.multi4MMAM4BK128PSO = try makePSO("q8_g32_multi4_mma_m4_bk128")
        self.useCoalescedBK128ForM17To24 = ProcessInfo.processInfo.environment["TTDD_V2_TRUNK_MMA_M20"] == "bk128"
        self.useM1To4MMA = ProcessInfo.processInfo.environment["TTDD_V2_M4_MMA"] != "0"
        self.useFusedM4MMA = ProcessInfo.processInfo.environment["TTDD_V2_M4_FUSED_MMA"] != "0"
        self.useFusedM4MMALe4 = ProcessInfo.processInfo.environment["TTDD_V2_M4_FUSED_MMA_LE4"] == "1"
        self.useM4BK128 = ProcessInfo.processInfo.environment["TTDD_V2_M4_BK128"] == "1"
        self.useM4Warp = ProcessInfo.processInfo.environment["TTDD_V2_M4_WARP"] == "1"
        self.useM4BK32 = ProcessInfo.processInfo.environment["TTDD_V2_M4_BK32"] != "0"
        self.useM4FusedBK128 = ProcessInfo.processInfo.environment["TTDD_V2_M4_FUSED_BK128"] == "1"
        self.useM4GEMV = ProcessInfo.processInfo.environment["TTDD_V2_M4_GEMV"] == "1"
        self.useM4GemvSmall = ProcessInfo.processInfo.environment["TTDD_V2_M4_GEMV_SMALL"] == "1"
        self.useM4BN64 = ProcessInfo.processInfo.environment["TTDD_V2_M4_BN64"] == "1"
        self.useShortcutGEMV = ProcessInfo.processInfo.environment["TTDD_V2_SHORTCUT_GEMV"] == "1"
        self.useM4BK64Acc2 = ProcessInfo.processInfo.environment["TTDD_V2_M4_BK64ACC2"] == "1"
        self.useM4BK64I2 = ProcessInfo.processInfo.environment["TTDD_V2_M4_BK64I2"] == "1"
        self.shortcutDownAndGatePSO = try makePSO("v2_shortcut_downproj_and_gate")
        self.shortcutDownAndGateMMAPSO = try makePSO("v2_shortcut_downproj_and_gate_mma")
        self.shortcutDownAndGateMMAM4PSO = try makePSO("v2_shortcut_downproj_and_gate_mma_m4")
        self.routerTopK10PSO = try makePSO("v2_router_topk10_sigmoid_bias")
        self.routedNormShardedUpAddPSO = try makePSO("v2_routed_norm_sharded_upproj_add")
        self.routedNormShardedUpAddMMAPSO = try makePSO("v2_routed_norm_sharded_upproj_add_mma")
        self.routedNormPreshardPSO = try makePSO("v2_routed_norm_preshard_bf16")
        self.routedNormShardedUpAddPrenormPSO = try makePSO("v2_routed_norm_sharded_upproj_add_prenorm")
    }

    /// Encodes `v2_shortcut_downproj_and_gate` (`M <= 4` batched GEMV; `M > 4` single-pass `BN=16, BK=64` coalesced MMA).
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
        if forceGEMVAllM && batchM > 4 {
            encoder.setComputePipelineState(shortcutDownAndGatePSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        if useShortcutGEMV && batchM == 4 {
            encoder.setComputePipelineState(shortcutDownAndGatePSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if batchM == 4 {
            encoder.setComputePipelineState(shortcutDownAndGateMMAM4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (768 + 31) / 32 + (512 + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if batchM <= 4 {
            encoder.setComputePipelineState(shortcutDownAndGatePSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(shortcutDownAndGateMMAPSO)
            let mStep = (batchM <= 24) ? 24 : 16
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalRows + 31) / 32, height: (batchM + mStep - 1) / mStep, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    public static func makeMulti4Params(
        cols: Int,
        batchM: Int,
        slices: [FusedProjectionSlice],
        bf16Tail: BF16Tail? = nil
    ) -> Q8G32LinearShaders.Multi4LinearParams {
        var e0: UInt32 = 0, e1: UInt32 = 0, e2: UInt32 = 0, e3: UInt32 = 0
        var q0: UInt64 = 0, q1: UInt64 = 0, q2: UInt64 = 0, q3: UInt64 = 0
        var s0: UInt64 = 0, s1: UInt64 = 0, s2: UInt64 = 0, s3: UInt64 = 0
        var o0: UInt64 = 0, o1: UInt64 = 0, o2: UInt64 = 0, o3: UInt64 = 0
        var running: UInt32 = 0
        if !slices.isEmpty {
            let v = slices[0]
            running &+= UInt32(v.rows)
            e0 = running; q0 = UInt64(v.qsOffset); s0 = UInt64(v.scalesOffset); o0 = UInt64(v.yOffset)
        }
        if slices.count > 1 {
            let v = slices[1]
            running &+= UInt32(v.rows)
            e1 = running; q1 = UInt64(v.qsOffset); s1 = UInt64(v.scalesOffset); o1 = UInt64(v.yOffset)
        }
        if slices.count > 2 {
            let v = slices[2]
            running &+= UInt32(v.rows)
            e2 = running; q2 = UInt64(v.qsOffset); s2 = UInt64(v.scalesOffset); o2 = UInt64(v.yOffset)
        }
        if slices.count > 3 {
            let v = slices[3]
            running &+= UInt32(v.rows)
            e3 = running; q3 = UInt64(v.qsOffset); s3 = UInt64(v.scalesOffset); o3 = UInt64(v.yOffset)
        }
        let n = slices.count
        if n < 2 { e1 = running }
        if n < 3 { e2 = running }
        if n < 4 { e3 = running }
        var br0: UInt32 = 0, br1: UInt32 = 0
        var bw0: UInt64 = 0, bw1: UInt64 = 0, bo0: UInt64 = 0, bo1: UInt64 = 0
        if let tail = bf16Tail {
            br0 = UInt32(max(0, tail.rows0)); br1 = UInt32(max(0, tail.rows1))
            bw0 = UInt64(max(0, tail.w0Offset)); bw1 = UInt64(max(0, tail.w1Offset))
            bo0 = UInt64(max(0, tail.y0Offset)); bo1 = UInt64(max(0, tail.y1Offset))
        }
        return Q8G32LinearShaders.Multi4LinearParams(
            cols: UInt32(cols), batchM: UInt32(batchM), totalRows: running,
            count: UInt32(n),
            rowEnd0: e0, rowEnd1: e1, rowEnd2: e2, rowEnd3: e3,
            bf16Rows0: br0, bf16Rows1: br1,
            qsOff0: q0, qsOff1: q1, qsOff2: q2, qsOff3: q3,
            scOff0: s0, scOff1: s1, scOff2: s2, scOff3: s3,
            outOff0: o0, outOff1: o1, outOff2: o2, outOff3: o3,
            bf16WOff0: bw0, bf16WOff1: bw1, bf16Out0: bo0, bf16Out1: bo1
        )
    }

    /// Encodes up to 4 `Q8_G32` projections sharing the exact same `xBuf` in ONE kernel dispatch.
    /// Returns `true` when an optional BF16 tail was fused into the same dispatch.
    @discardableResult
    public func encodeFusedMultiLinear(
        encoder: MTLComputeCommandEncoder,
        weightsBuf: MTLBuffer,
        xBuf: MTLBuffer,
        xOffset: Int,
        yBuf: MTLBuffer,
        cols: Int,
        batchM: Int,
        slices: [FusedProjectionSlice],
        bf16Tail: BF16Tail? = nil
    ) -> Bool {
        precondition(!slices.isEmpty && slices.count <= 4)
        precondition(batchM >= 1 && batchM <= 32 && cols > 0 && cols % 32 == 0)
        let tailRows = (bf16Tail?.rows0 ?? 0) + (bf16Tail?.rows1 ?? 0)
        let useTail = tailRows > 0 && batchM <= 4 && !useNoFusedMulti
            && !(useM4FusedBK128 && batchM == 4)
        let tailForParams = useTail ? bf16Tail : nil
        let tailTGCount = useTail ? (tailRows + 3) / 4 : 0
        if slices.count == 1 {
            let s = slices[0]
            encodeLinear(
                encoder: encoder, weightsBuf: weightsBuf, qsOffset: s.qsOffset, scalesOffset: s.scalesOffset,
                xBuf: xBuf, xOffset: xOffset, yBuf: yBuf, yOffset: s.yOffset,
                rows: s.rows, cols: cols, batchM: batchM
            )
            return false
        }
        if useNoFusedMulti {
            for s in slices {
                encodeLinear(
                    encoder: encoder, weightsBuf: weightsBuf, qsOffset: s.qsOffset, scalesOffset: s.scalesOffset,
                    xBuf: xBuf, xOffset: xOffset, yBuf: yBuf, yOffset: s.yOffset,
                    rows: s.rows, cols: cols, batchM: batchM
                )
            }
            return false
        }
        if batchM == 1 || (batchM == 2 && useM2GemvSpec && !(useFusedM4MMA && useFusedM4MMALe4)) {
            var mp = Self.makeMulti4Params(cols: cols, batchM: batchM, slices: slices, bf16Tail: tailForParams)
            let running = mp.totalRows
            encoder.setBuffer(weightsBuf, offset: 0, index: 0)
            encoder.setBuffer(xBuf, offset: xOffset, index: 1)
            encoder.setBuffer(yBuf, offset: 0, index: 2)
            encoder.setBytes(&mp, length: MemoryLayout<Q8G32LinearShaders.Multi4LinearParams>.stride, index: 3)
            encoder.setComputePipelineState(batchM == 1 ? (useM1GemvFast ? multi4GemvM1FastPSO : multi4GemvM1PSO) : multi4GemvM2PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 7) / 8 + tailTGCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        }
        if forceGEMVAllM && batchM > 4 {
            var mp = Self.makeMulti4Params(cols: cols, batchM: batchM, slices: slices)
            let running = mp.totalRows
            encoder.setBuffer(weightsBuf, offset: 0, index: 0)
            encoder.setBuffer(xBuf, offset: xOffset, index: 1)
            encoder.setBuffer(yBuf, offset: 0, index: 2)
            encoder.setBytes(&mp, length: MemoryLayout<Q8G32LinearShaders.Multi4LinearParams>.stride, index: 3)
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        }

        // `q8_g32_multi4_mma` (`BN=64`) requires each slice's rows to be a multiple of 64 when `batchM > 4` (`768, 2304, 1152, 384, 1024, 256, 128` ALL are!)
        if batchM > 4 && slices.contains(where: { $0.rows % 64 != 0 }) {
            for s in slices {
                encodeLinear(
                    encoder: encoder, weightsBuf: weightsBuf, qsOffset: s.qsOffset, scalesOffset: s.scalesOffset,
                    xBuf: xBuf, xOffset: xOffset, yBuf: yBuf, yOffset: s.yOffset,
                    rows: s.rows, cols: cols, batchM: batchM
                )
            }
            return false
        }

        var mp = Self.makeMulti4Params(cols: cols, batchM: batchM, slices: slices, bf16Tail: tailForParams)
        let running = mp.totalRows
        encoder.setBuffer(weightsBuf, offset: 0, index: 0)
        encoder.setBuffer(xBuf, offset: xOffset, index: 1)
        encoder.setBuffer(yBuf, offset: 0, index: 2)
        encoder.setBytes(&mp, length: MemoryLayout<Q8G32LinearShaders.Multi4LinearParams>.stride, index: 3)
        if useFusedM4GEMV && batchM <= 4 {
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 7) / 8 + tailTGCount, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else if useM4FusedBK128 && batchM == 4 && slices.allSatisfy({ $0.rows % 32 == 0 }) {
            encoder.setComputePipelineState(multi4MMAM4BK128PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        } else if useFusedM4MMA && (batchM == 4 || (useFusedM4MMALe4 && batchM <= 4)) && slices.allSatisfy({ $0.rows % 32 == 0 }) {
            encoder.setComputePipelineState(multi4MMAM4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 31) / 32 + tailTGCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else if batchM <= 4 {
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 7) / 8 + tailTGCount, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else {
            encoder.setComputePipelineState(multi4MMAPSO)
            let mStep = (batchM <= 24) ? 24 : 16
            encoder.dispatchThreadgroups(
                MTLSize(width: (Int(running) + 63) / 64, height: (batchM + mStep - 1) / mStep, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        }
    }

    /// Zero-allocation fast path (`V3-IDEA-45d`) using a precomputed `Multi4LinearParams` template
    /// (all 4 slices have `rows % 64 == 0`, e.g. GDP `[768, 2304, 1152, 384]` and Sparse MQA `[1024, 256, 256, 128]`).
    @discardableResult
    public func encodeFusedMultiLinearPrecomputed(
        encoder: MTLComputeCommandEncoder,
        weightsBuf: MTLBuffer,
        xBuf: MTLBuffer,
        xOffset: Int,
        yBuf: MTLBuffer,
        batchM: Int,
        template: Q8G32LinearShaders.Multi4LinearParams,
        allowBF16Tail: Bool
    ) -> Bool {
        precondition(!useNoFusedMulti && batchM >= 1 && batchM <= 32)
        var mp = template
        mp.batchM = UInt32(batchM)
        let tailRows = Int(mp.bf16Rows0 + mp.bf16Rows1)
        let useTail = allowBF16Tail && tailRows > 0 && batchM <= 4
            && !(useM4FusedBK128 && batchM == 4)
        if !useTail {
            mp.bf16Rows0 = 0
            mp.bf16Rows1 = 0
        }
        let tailTGCount = useTail ? (tailRows + 3) / 4 : 0
        let running = Int(mp.totalRows)

        encoder.setBuffer(weightsBuf, offset: 0, index: 0)
        encoder.setBuffer(xBuf, offset: xOffset, index: 1)
        encoder.setBuffer(yBuf, offset: 0, index: 2)
        encoder.setBytes(&mp, length: MemoryLayout<Q8G32LinearShaders.Multi4LinearParams>.stride, index: 3)

        if batchM == 1 || (batchM == 2 && useM2GemvSpec && !(useFusedM4MMA && useFusedM4MMALe4)) {
            encoder.setComputePipelineState(batchM == 1 ? (useM1GemvFast ? multi4GemvM1FastPSO : multi4GemvM1PSO) : multi4GemvM2PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 7) / 8 + tailTGCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        }
        if forceGEMVAllM && batchM > 4 {
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        }
        if useFusedM4GEMV && batchM <= 4 {
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 7) / 8 + tailTGCount, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else if useM4FusedBK128 && batchM == 4 {
            encoder.setComputePipelineState(multi4MMAM4BK128PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        } else if useFusedM4MMA && (batchM == 4 || (useFusedM4MMALe4 && batchM <= 4)) {
            encoder.setComputePipelineState(multi4MMAM4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 31) / 32 + tailTGCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else if batchM <= 4 {
            encoder.setComputePipelineState(multi4GemvPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 7) / 8 + tailTGCount, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return useTail
        } else {
            encoder.setComputePipelineState(multi4MMAPSO)
            let mStep = (batchM <= 24) ? 24 : 16
            encoder.dispatchThreadgroups(
                MTLSize(width: (running + 63) / 64, height: (batchM + mStep - 1) / mStep, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return false
        }
    }

    /// Encodes `v2_routed_norm_sharded_upproj_add` (`M <= 4` batched GEMV; `M > 4` `BN=64, BM=16` `uint4` MMA).
    public func encodeRoutedNormShardedUpAdd(
        encoder: MTLComputeCommandEncoder,
        routedLatentBuf: MTLBuffer, routedLatentOffset: Int,
        latentNormBuf: MTLBuffer, latentNormOffset: Int,
        upWeightsBuf: MTLBuffer, upQsOffset: Int, upScalesOffset: Int,
        sharedOutBuf: MTLBuffer, sharedOutOffset: Int,
        batchM: Int,
        rankIndex: Int,
        normShardBuf: MTLBuffer? = nil,
        normShardOffset: Int = 0
    ) {
        precondition(batchM >= 1 && batchM <= 32)
        var params = Q8G32LinearShaders.RoutedExitParams(batchM: batchM, rankIndex: rankIndex)
        let useGEMVPath = batchM <= 3 || (useRoutedUpAddGEMV && batchM <= 4) || (forceGEMVAllM && batchM > 4)
        if useRoutedNormPrenorm, useGEMVPath, let normShardBuf {
            encoder.setComputePipelineState(routedNormPreshardPSO)
            encoder.setBuffer(routedLatentBuf, offset: routedLatentOffset, index: 0)
            encoder.setBuffer(latentNormBuf, offset: latentNormOffset, index: 1)
            encoder.setBuffer(normShardBuf, offset: normShardOffset, index: 2)
            encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 3)
            encoder.dispatchThreadgroups(
                MTLSize(width: batchM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            if !useRoutedNormNoBarrier {
                encoder.memoryBarrier(scope: .buffers)
            }
            encoder.setComputePipelineState(routedNormShardedUpAddPrenormPSO)
            encoder.setBuffer(normShardBuf, offset: normShardOffset, index: 0)
            encoder.setBuffer(upWeightsBuf, offset: upQsOffset, index: 1)
            encoder.setBuffer(upWeightsBuf, offset: upScalesOffset, index: 2)
            encoder.setBuffer(sharedOutBuf, offset: sharedOutOffset, index: 3)
            encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: 3_072 / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        encoder.setBuffer(routedLatentBuf, offset: routedLatentOffset, index: 0)
        encoder.setBuffer(latentNormBuf, offset: latentNormOffset, index: 1)
        encoder.setBuffer(upWeightsBuf, offset: upQsOffset, index: 2)
        encoder.setBuffer(upWeightsBuf, offset: upScalesOffset, index: 3)
        encoder.setBuffer(sharedOutBuf, offset: sharedOutOffset, index: 4)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.RoutedExitParams>.stride, index: 5)
        if useGEMVPath {
            encoder.setComputePipelineState(routedNormShardedUpAddPSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: 3_072 / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(routedNormShardedUpAddMMAPSO)
            let mStep = (batchM <= 24) ? 24 : 16
            encoder.dispatchThreadgroups(
                MTLSize(width: 3_072 / 64, height: (batchM + mStep - 1) / mStep, depth: 1),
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
        activation: Q8G32LinearShaders.ActivationMode = .none,
        forceGEMV: Bool = false
    ) {
        precondition(batchM >= 1 && batchM <= 32)
        precondition(rows > 0 && cols > 0 && cols % 32 == 0)
        var params = Q8G32LinearShaders.LinearParams(rows: rows, cols: cols, batchM: batchM, activation: activation)
        encoder.setBuffer(weightsBuf, offset: qsOffset, index: 0)
        encoder.setBuffer(weightsBuf, offset: scalesOffset, index: 1)
        encoder.setBuffer(xBuf, offset: xOffset, index: 2)
        encoder.setBuffer(yBuf, offset: yOffset, index: 3)
        encoder.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)

        if batchM == 1 || (batchM == 2 && useM2GemvSpec) || (forceGEMV && batchM <= 4) {
            if batchM == 1 && !(forceGEMV && useM1SharedTo4) {
                encoder.setComputePipelineState(useM1GemvFast ? gemvM1FastPSO : gemvM1PSO)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else if batchM == 2 && useM2GemvSpec {
                encoder.setComputePipelineState(gemvM2PSO)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else {
                encoder.setComputePipelineState(gemvM1To4PSO)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (rows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            return
        }
        if forceGEMVAllM && batchM > 4 {
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        // Measured on M2: for `M = 4` the `mma_m5_to_8` kernel reaches ~60+ GB/s on
        // `rows >= 3072` shapes (`lm_head`, `mtp_linear`, `wo`, `shared_w2`) while the
        // 8-row GEMV remains faster on small-row shapes (`rows <= 2048`, e.g. `sharedW1`)
        // and for `M <= 3`; small-row wide matrices keep GEMV to saturate all GPU cores.
        if useM4GemvSmall && batchM == 4 && rows == 1_024 && cols >= 1_024 {
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4BK64I2 && batchM == 4 && rows >= 1_024 && rows < 3_072 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4BK64I2PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4BK64Acc2 && batchM == 4 && rows >= 8_192 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4BK64Acc2PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4BN64 && batchM == 4 && rows >= 3_072 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4BN64PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4GEMV && batchM == 4 {
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4BK32 && batchM == 4 && rows >= 8_192 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4BK32PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4Warp && batchM == 4 && rows >= 1_024 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaWarpM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM4BK128 && batchM == 4 && rows >= 1_024 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4BK128PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if useM1To4MMA && batchM == 4 && rows >= 1_024 && cols >= 1_024 {
            encoder.setComputePipelineState(mmaM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else if batchM <= 3 || (batchM == 4 && rows <= 2_048) || (rows <= 384 && cols >= 1_024) {
            // For tiny-row wide-col matrices (`sharedW1 [256, 3072]`: `32` `8`-row TGs = `3.2` waves/core!),
            // `gemvM1To4PSO` (`32` TGs x `(batchM + 3)/4` height) saturates ALL 10 M2 GPU cores (`<= 1.1 ms` across 28 layers!)
            // instead of launching only `4` `BN=64` threadgroups where 6 of 10 M2 cores sit 100% idle!
            encoder.setComputePipelineState(gemvM1To4PSO)
            encoder.dispatchThreadgroups(
                MTLSize(width: (rows + 7) / 8, height: (batchM + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            let bn: Int
            if batchM <= 8 {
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
                    bn = 64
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
