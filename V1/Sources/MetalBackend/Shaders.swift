import Foundation

/// Plan V3 Metal Shading Language kernels (M2-1, M2-2, M2-3).
internal enum MetalShaders {
    static let source = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_to_float(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline float silu_f(float x) {
            return x / (1.0f + exp(-x));
        }

        inline float sigmoid_f(float x) {
            return 1.0f / (1.0f + exp(-x));
        }

        inline float gemv_q8_epilogue(float val, uint row, uint mode) {
            if (mode == 0u) return val;
            if ((mode & 0x80000000u) != 0u) {
                float invS = 1.0f / float(mode & 0x7FFFFFFFu);
                float s = float(half(val)) * invS;
                return float(half(s / (1.0f + exp(-s))));
            }
            return (row < mode) ? float(half(val)) : val;
        }

        // -------------------------------------------------------------------------
        // M2-1: Inline Group-64 Q8 GEMV (68 bytes per 64 weights: 16x uint32 + bf16 scale + bf16 bias)
        // 2 output rows per simdgroup (32 threads), 8 rows per threadgroup (128 threads).
        // -------------------------------------------------------------------------
        kernel void gemv_q8_g64_inline(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row0 = tg_id * 8 + simd_id * 2;
            if (row0 >= M) return;
            uint row1 = row0 + 1;
            bool has_r1 = (row1 < M);
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong row0_base = ulong(row0) * row_stride;
            ulong row1_base = row0_base + row_stride;

            float acc0 = 0.0f;
            float acc1 = 0.0f;
            uint lane_in_g = simd_lane & 15;
            uint lane_off = lane_in_g * 4;
            uint lane_hi = simd_lane >> 4;
            if (has_r1) {
                uint g = 0;
                uint g_vec = groups & ~3u;
                for (; g < g_vec; g += 4) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2 + lane_hi;
                    float4 xv0 = *(device const float4*)(X + g0 * 64 + lane_off);
                    float4 xv1 = *(device const float4*)(X + g1 * 64 + lane_off);
                    ulong off0 = ulong(g0) * 68ul;
                    ulong off1 = ulong(g1) * 68ul;

                    device const uchar* t00 = tiles + row0_base + off0;
                    uchar4 b00 = *(device const uchar4*)(t00 + lane_off);
                    uint sb00 = *(device const uint*)(t00 + 64);
                    device const uchar* t10 = tiles + row1_base + off0;
                    uchar4 b10 = *(device const uchar4*)(t10 + lane_off);
                    uint sb10 = *(device const uint*)(t10 + 64);

                    device const uchar* t01 = tiles + row0_base + off1;
                    uchar4 b01 = *(device const uchar4*)(t01 + lane_off);
                    uint sb01 = *(device const uint*)(t01 + 64);
                    device const uchar* t11 = tiles + row1_base + off1;
                    uchar4 b11 = *(device const uchar4*)(t11 + lane_off);
                    uint sb11 = *(device const uint*)(t11 + 64);

                    acc0 += dot(float4(b00) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);
                    acc1 += dot(float4(b10) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);
                    acc0 += dot(float4(b01) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);
                    acc1 += dot(float4(b11) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(device const float4*)(X + g_idx * 64 + lane_off);
                        ulong g_off = ulong(g_idx) * 68ul;

                        device const uchar* tile0 = tiles + row0_base + g_off;
                        uchar4 b0 = *(device const uchar4*)(tile0 + lane_off);
                        uint sb0 = *(device const uint*)(tile0 + 64);
                        acc0 += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                        device const uchar* tile1 = tiles + row1_base + g_off;
                        uchar4 b1 = *(device const uchar4*)(tile1 + lane_off);
                        uint sb1 = *(device const uint*)(tile1 + 64);
                        acc1 += dot(float4(b1) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                if (simd_lane == 0) {
                    Y[row0] = gemv_q8_epilogue(acc0, row0, round_fp16_end);
                    Y[row1] = gemv_q8_epilogue(acc1, row1, round_fp16_end);
                }
            } else {
                for (uint g = 0; g < groups; g += 2) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(device const float4*)(X + g_idx * 64 + lane_off);
                        device const uchar* tile0 = tiles + row0_base + ulong(g_idx) * 68ul;
                        uchar4 b0 = *(device const uchar4*)(tile0 + lane_off);
                        uint sb0 = *(device const uint*)(tile0 + 64);
                        acc0 += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                if (simd_lane == 0) {
                    Y[row0] = gemv_q8_epilogue(acc0, row0, round_fp16_end);
                }
            }
        }

        // 1 output row per simdgroup (4 rows/TG -> 80 TGs for M=320 across 10 M2 GPU cores!) with 4-group unrolling:
        // doubles M2 AGX core occupancy on 143 hcDown (M=320, K=10240) dispatches/token with 0.0-ULP bit-exact parity!
        kernel void gemv_q8_g64_inline_1row(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row = tg_id * 4u + simd_id;
            if (row >= M) return;
            uint groups = K >> 6;
            ulong row_base = ulong(row) * ulong(groups) * 68ul;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;
            float acc = 0.0f;
            uint g = 0u;
            uint g_vec = groups & ~7u;
            for (; g < g_vec; g += 8u) {
                uint g0 = g + lane_hi;
                uint g1 = g + 2u + lane_hi;
                uint g2 = g + 4u + lane_hi;
                uint g3 = g + 6u + lane_hi;
                float4 xv0 = *(device const float4*)(X + g0 * 64u + lane_off);
                float4 xv1 = *(device const float4*)(X + g1 * 64u + lane_off);
                float4 xv2 = *(device const float4*)(X + g2 * 64u + lane_off);
                float4 xv3 = *(device const float4*)(X + g3 * 64u + lane_off);

                device const uchar* t0 = tiles + row_base + ulong(g0) * 68ul;
                uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                uint sb0 = *(device const uint*)(t0 + 64u);
                acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv0);

                device const uchar* t1 = tiles + row_base + ulong(g1) * 68ul;
                uchar4 b1 = *(device const uchar4*)(t1 + lane_off);
                uint sb1 = *(device const uint*)(t1 + 64u);
                acc += dot(float4(b1) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv1);

                device const uchar* t2 = tiles + row_base + ulong(g2) * 68ul;
                uchar4 b2 = *(device const uchar4*)(t2 + lane_off);
                uint sb2 = *(device const uint*)(t2 + 64u);
                acc += dot(float4(b2) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv2);

                device const uchar* t3 = tiles + row_base + ulong(g3) * 68ul;
                uchar4 b3 = *(device const uchar4*)(t3 + lane_off);
                uint sb3 = *(device const uint*)(t3 + 64u);
                acc += dot(float4(b3) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv3);
            }
            for (; g < groups; g += 2u) {
                uint g_idx = g + lane_hi;
                if (g_idx < groups) {
                    float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                    device const uchar* t0 = tiles + row_base + ulong(g_idx) * 68ul;
                    uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                Y[row] = gemv_q8_epilogue(acc, row, round_fp16_end);
            }
        }

        // Dedicated K == 320 (5 groups) Q8 GEMV for hcUp (M = 10240, 501 MB/tok across 144 calls/tok!):
        // uses only 1.25 KiB SRAM (sx[320] -> full 8/8 TGs/core M2 occupancy!), computes 4 contiguous rows per simdgroup,
        // and keeps group 4 on lane_hi == 0 across all 4 rows for 0.0-ULP bit-for-bit parity!
        kernel void gemv_q8_k320_sram(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float sx[320];
            if (tid < 80u) {
                *(threadgroup float4*)(sx + tid * 4u) = *(device const float4*)(X + tid * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row0 = tg_id * 16u + simd_id * 4u;
            if (row0 >= M) return;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;
            ulong r0 = ulong(row0) * 340ul;

            if (row0 + 3u < M) {
                ulong r1 = r0 + 340ul;
                ulong r2 = r1 + 340ul;
                ulong r3 = r2 + 340ul;
                uint g0 = lane_hi;
                uint g1 = 2u + lane_hi;
                float4 xv0 = *(threadgroup const float4*)(sx + g0 * 64u + lane_off);
                float4 xv1 = *(threadgroup const float4*)(sx + g1 * 64u + lane_off);
                ulong off0 = ulong(g0) * 68ul;
                ulong off1 = ulong(g1) * 68ul;

                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

                device const uchar* t00 = tiles + r0 + off0;
                uint sb00 = *(device const uint*)(t00 + 64u);
                acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                device const uchar* t10 = tiles + r1 + off0;
                uint sb10 = *(device const uint*)(t10 + 64u);
                acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                device const uchar* t20 = tiles + r2 + off0;
                uint sb20 = *(device const uint*)(t20 + 64u);
                acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                device const uchar* t30 = tiles + r3 + off0;
                uint sb30 = *(device const uint*)(t30 + 64u);
                acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                device const uchar* t01 = tiles + r0 + off1;
                uint sb01 = *(device const uint*)(t01 + 64u);
                acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                device const uchar* t11 = tiles + r1 + off1;
                uint sb11 = *(device const uint*)(t11 + 64u);
                acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                device const uchar* t21 = tiles + r2 + off1;
                uint sb21 = *(device const uint*)(t21 + 64u);
                acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                device const uchar* t31 = tiles + r3 + off1;
                uint sb31 = *(device const uint*)(t31 + 64u);
                acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);

                if (lane_hi == 0u) {
                    float4 xv4 = *(threadgroup const float4*)(sx + 256u + lane_off);

                    device const uchar* t04 = tiles + r0 + 272ul;
                    uint sb04 = *(device const uint*)(t04 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t04 + lane_off)) * as_type<float>((sb04 & 0xFFFFu) << 16) + as_type<float>(sb04 & 0xFFFF0000u), xv4);

                    device const uchar* t14 = tiles + r1 + 272ul;
                    uint sb14 = *(device const uint*)(t14 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t14 + lane_off)) * as_type<float>((sb14 & 0xFFFFu) << 16) + as_type<float>(sb14 & 0xFFFF0000u), xv4);

                    device const uchar* t24 = tiles + r2 + 272ul;
                    uint sb24 = *(device const uint*)(t24 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t24 + lane_off)) * as_type<float>((sb24 & 0xFFFFu) << 16) + as_type<float>(sb24 & 0xFFFF0000u), xv4);

                    device const uchar* t34 = tiles + r3 + 272ul;
                    uint sb34 = *(device const uint*)(t34 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t34 + lane_off)) * as_type<float>((sb34 & 0xFFFFu) << 16) + as_type<float>(sb34 & 0xFFFF0000u), xv4);
                }

                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    Y[row0]      = gemv_q8_epilogue(acc0, row0,      round_fp16_end);
                    Y[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, round_fp16_end);
                    Y[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, round_fp16_end);
                    Y[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, round_fp16_end);
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    ulong rb = r0 + ulong(r) * 340ul;
                    float acc = 0.0f;
                    for (uint g = 0u; g < 5u; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < 5u) {
                            float4 xv = *(threadgroup const float4*)(sx + g_idx * 64u + lane_off);
                            device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                            uint sb0 = *(device const uint*)(t0 + 64u);
                            acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        uint dst = row0 + r;
                        Y[dst] = gemv_q8_epilogue(acc, dst, round_fp16_end);
                    }
                }
            }
        }

        // Lossless <= 6.0 KiB FP32-SRAM 4-row-per-simdgroup Q8 GEMV for arbitrary FP32 inputs X (K <= 1536, M >= 512):
        // accelerates GDN out_proj (K=1536), QSA wo (K=1024), and Shared-Expert down (K=128/192) = 96 dispatches/tok
        // with 16x fewer global X loads, 5+ TGs/core M2 occupancy, and 0.0-ULP bit-for-bit parity!
        kernel void gemv_q8_k1536_sram(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float sx[1536];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup float4*)(sx + i) = *(device const float4*)(X + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row0 = tg_id * 16u + simd_id * 4u;
            if (row0 >= M) return;
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong r0 = ulong(row0) * row_stride;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;

            if (row0 + 3u < M) {
                ulong r1 = r0 + row_stride;
                ulong r2 = r1 + row_stride;
                ulong r3 = r2 + row_stride;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint g = 0u;
                uint g_vec = groups & ~3u;
                for (; g < g_vec; g += 4u) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2u + lane_hi;
                    float4 xv0 = *(threadgroup const float4*)(sx + g0 * 64u + lane_off);
                    float4 xv1 = *(threadgroup const float4*)(sx + g1 * 64u + lane_off);
                    ulong off0 = ulong(g0) * 68ul;
                    ulong off1 = ulong(g1) * 68ul;

                    device const uchar* t00 = tiles + r0 + off0;
                    uint sb00 = *(device const uint*)(t00 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                    device const uchar* t10 = tiles + r1 + off0;
                    uint sb10 = *(device const uint*)(t10 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                    device const uchar* t20 = tiles + r2 + off0;
                    uint sb20 = *(device const uint*)(t20 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                    device const uchar* t30 = tiles + r3 + off0;
                    uint sb30 = *(device const uint*)(t30 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                    device const uchar* t01 = tiles + r0 + off1;
                    uint sb01 = *(device const uint*)(t01 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                    device const uchar* t11 = tiles + r1 + off1;
                    uint sb11 = *(device const uint*)(t11 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                    device const uchar* t21 = tiles + r2 + off1;
                    uint sb21 = *(device const uint*)(t21 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                    device const uchar* t31 = tiles + r3 + off1;
                    uint sb31 = *(device const uint*)(t31 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2u) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(threadgroup const float4*)(sx + g_idx * 64u + lane_off);
                        ulong g_off = ulong(g_idx) * 68ul;

                        device const uchar* t0 = tiles + r0 + g_off;
                        uint sb0 = *(device const uint*)(t0 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                        device const uchar* t1 = tiles + r1 + g_off;
                        uint sb1 = *(device const uint*)(t1 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);

                        device const uchar* t2 = tiles + r2 + g_off;
                        uint sb2 = *(device const uint*)(t2 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv);

                        device const uchar* t3 = tiles + r3 + g_off;
                        uint sb3 = *(device const uint*)(t3 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    Y[row0]      = gemv_q8_epilogue(acc0, row0,      round_fp16_end);
                    Y[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, round_fp16_end);
                    Y[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, round_fp16_end);
                    Y[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, round_fp16_end);
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    ulong rb = r0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint g = 0u; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = *(threadgroup const float4*)(sx + g_idx * 64u + lane_off);
                            device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                            uint sb0 = *(device const uint*)(t0 + 64u);
                            acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        uint dst = row0 + r;
                        Y[dst] = gemv_q8_epilogue(acc, dst, round_fp16_end);
                    }
                }
            }
        }

        // Lossless 5.0 KiB half-SRAM 4-row-per-simdgroup Q8 GEMV for exact-FP16 inputs X (K <= 2560):
        // doubles M2 TG occupancy (6 TGs/core vs 3 at 10 KiB) and cuts redundant X DRAM/SLC reads by 16x
        // with 0.0-ULP bit-for-bit parity!
        kernel void gemv_q8_sxh_4row(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup half sxh[2560];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup half4*)(sxh + i) = half4(*(device const float4*)(X + i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row0 = tg_id * 16u + simd_id * 4u;
            if (row0 >= M) return;
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong r0 = ulong(row0) * row_stride;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;

            if (row0 + 3u < M) {
                ulong r1 = r0 + row_stride;
                ulong r2 = r1 + row_stride;
                ulong r3 = r2 + row_stride;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint g = 0u;
                uint g_vec = groups & ~3u;
                for (; g < g_vec; g += 4u) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2u + lane_hi;
                    float4 xv0 = float4(*(threadgroup const half4*)(sxh + g0 * 64u + lane_off));
                    float4 xv1 = float4(*(threadgroup const half4*)(sxh + g1 * 64u + lane_off));
                    ulong off0 = ulong(g0) * 68ul;
                    ulong off1 = ulong(g1) * 68ul;

                    device const uchar* t00 = tiles + r0 + off0;
                    uint sb00 = *(device const uint*)(t00 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                    device const uchar* t10 = tiles + r1 + off0;
                    uint sb10 = *(device const uint*)(t10 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                    device const uchar* t20 = tiles + r2 + off0;
                    uint sb20 = *(device const uint*)(t20 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                    device const uchar* t30 = tiles + r3 + off0;
                    uint sb30 = *(device const uint*)(t30 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                    device const uchar* t01 = tiles + r0 + off1;
                    uint sb01 = *(device const uint*)(t01 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                    device const uchar* t11 = tiles + r1 + off1;
                    uint sb11 = *(device const uint*)(t11 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                    device const uchar* t21 = tiles + r2 + off1;
                    uint sb21 = *(device const uint*)(t21 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                    device const uchar* t31 = tiles + r3 + off1;
                    uint sb31 = *(device const uint*)(t31 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2u) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = float4(*(threadgroup const half4*)(sxh + g_idx * 64u + lane_off));
                        ulong g_off = ulong(g_idx) * 68ul;

                        device const uchar* t0 = tiles + r0 + g_off;
                        uint sb0 = *(device const uint*)(t0 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                        device const uchar* t1 = tiles + r1 + g_off;
                        uint sb1 = *(device const uint*)(t1 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);

                        device const uchar* t2 = tiles + r2 + g_off;
                        uint sb2 = *(device const uint*)(t2 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv);

                        device const uchar* t3 = tiles + r3 + g_off;
                        uint sb3 = *(device const uint*)(t3 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    Y[row0]      = gemv_q8_epilogue(acc0, row0,      round_fp16_end);
                    Y[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, round_fp16_end);
                    Y[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, round_fp16_end);
                    Y[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, round_fp16_end);
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    ulong rb = r0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint g = 0u; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = float4(*(threadgroup const half4*)(sxh + g_idx * 64u + lane_off));
                            device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                            uint sb0 = *(device const uint*)(t0 + 64u);
                            acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        uint dst = row0 + r;
                        Y[dst] = gemv_q8_epilogue(acc, dst, round_fp16_end);
                    }
                }
            }
        }

        // 1 output row per 32-thread TG across M GPU cores for small M <= 4 (0.0-ULP identical to gemv_q8_g64_inline!).
        kernel void gemv_q8_g64_inline_smallm(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint row       [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]]
        ) {
            if (row >= M) return;
            uint groups = K >> 6;
            ulong row_base = ulong(row) * ulong(groups) * 68ul;
            float acc = 0.0f;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;
            uint g = 0u;
            uint g_vec = groups & ~3u;
            for (; g < g_vec; g += 4u) {
                uint g0 = g + lane_hi;
                uint g1 = g + 2u + lane_hi;
                float4 xv0 = *(device const float4*)(X + g0 * 64u + lane_off);
                float4 xv1 = *(device const float4*)(X + g1 * 64u + lane_off);
                device const uchar* t0 = tiles + row_base + ulong(g0) * 68ul;
                uint sb0 = *(device const uint*)(t0 + 64u);
                acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv0);
                device const uchar* t1 = tiles + row_base + ulong(g1) * 68ul;
                uint sb1 = *(device const uint*)(t1 + 64u);
                acc += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv1);
            }
            for (; g < groups; g += 2u) {
                uint g_idx = g + lane_hi;
                if (g_idx < groups) {
                    float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                    device const uchar* t0 = tiles + row_base + ulong(g_idx) * 68ul;
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                Y[row] = gemv_q8_epilogue(acc, row, round_fp16_end);
            }
        }

        // Register-only 4-row-per-simdgroup Q8 GEMV (16 rows per 128-thread TG, 0 bytes SRAM, 0 barriers = 100% M2 occupancy!).
        kernel void gemv_q8_g64_inline_reg4(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row0 = tg_id * 16u + simd_id * 4u;
            if (row0 >= M) return;
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong r0 = ulong(row0) * row_stride;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;

            if (row0 + 3u < M) {
                ulong r1 = r0 + row_stride;
                ulong r2 = r1 + row_stride;
                ulong r3 = r2 + row_stride;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint g = 0u;
                uint g_vec = groups & ~3u;
                for (; g < g_vec; g += 4u) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2u + lane_hi;
                    float4 xv0 = *(device const float4*)(X + g0 * 64u + lane_off);
                    float4 xv1 = *(device const float4*)(X + g1 * 64u + lane_off);
                    ulong off0 = ulong(g0) * 68ul;
                    ulong off1 = ulong(g1) * 68ul;

                    device const uchar* t00 = tiles + r0 + off0;
                    uint sb00 = *(device const uint*)(t00 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                    device const uchar* t10 = tiles + r1 + off0;
                    uint sb10 = *(device const uint*)(t10 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                    device const uchar* t20 = tiles + r2 + off0;
                    uint sb20 = *(device const uint*)(t20 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                    device const uchar* t30 = tiles + r3 + off0;
                    uint sb30 = *(device const uint*)(t30 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                    device const uchar* t01 = tiles + r0 + off1;
                    uint sb01 = *(device const uint*)(t01 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                    device const uchar* t11 = tiles + r1 + off1;
                    uint sb11 = *(device const uint*)(t11 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                    device const uchar* t21 = tiles + r2 + off1;
                    uint sb21 = *(device const uint*)(t21 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                    device const uchar* t31 = tiles + r3 + off1;
                    uint sb31 = *(device const uint*)(t31 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2u) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                        ulong g_off = ulong(g_idx) * 68ul;

                        device const uchar* t0 = tiles + r0 + g_off;
                        uint sb0 = *(device const uint*)(t0 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                        device const uchar* t1 = tiles + r1 + g_off;
                        uint sb1 = *(device const uint*)(t1 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);

                        device const uchar* t2 = tiles + r2 + g_off;
                        uint sb2 = *(device const uint*)(t2 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv);

                        device const uchar* t3 = tiles + r3 + g_off;
                        uint sb3 = *(device const uint*)(t3 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    Y[row0]      = gemv_q8_epilogue(acc0, row0,      round_fp16_end);
                    Y[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, round_fp16_end);
                    Y[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, round_fp16_end);
                    Y[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, round_fp16_end);
                }
            } else {
                for (uint r = 0; r < 4u && (row0 + r) < M; ++r) {
                    ulong rb = r0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint g = 0; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                            device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                            uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                            uint sb0 = *(device const uint*)(t0 + 64u);
                            acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        uint dst = row0 + r;
                        Y[dst] = gemv_q8_epilogue(acc, dst, round_fp16_end);
                    }
                }
            }
        }

        // 4 output rows per simdgroup (16 rows per threadgroup) with 10 KiB threadgroup SRAM X-cache + 2x group unroll:
        // cuts global X reads by 16x for K <= 2560 & M >= 512 while preserving 0-ULP bit-identical accumulation order.
        kernel void gemv_q8_g64_inline_4row(
            device const uchar*  tiles          [[buffer(0)]],
            device const float*  X              [[buffer(1)]],
            device float*        Y              [[buffer(2)]],
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float sx[2560];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup float4*)(sx + i) = *(device const float4*)(X + i);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row0 = tg_id * 16u + simd_id * 4u;
            if (row0 >= M) return;
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong r0 = ulong(row0) * row_stride;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;

            if (row0 + 3u < M) {
                ulong r1 = r0 + row_stride;
                ulong r2 = r1 + row_stride;
                ulong r3 = r2 + row_stride;
                float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                uint g = 0u;
                uint g_vec = groups & ~3u;
                for (; g < g_vec; g += 4u) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2u + lane_hi;
                    float4 xv0 = *(threadgroup const float4*)(sx + g0 * 64u + lane_off);
                    float4 xv1 = *(threadgroup const float4*)(sx + g1 * 64u + lane_off);
                    ulong off0 = ulong(g0) * 68ul;
                    ulong off1 = ulong(g1) * 68ul;

                    device const uchar* t00 = tiles + r0 + off0;
                    uint sb00 = *(device const uint*)(t00 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                    device const uchar* t10 = tiles + r1 + off0;
                    uint sb10 = *(device const uint*)(t10 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                    device const uchar* t20 = tiles + r2 + off0;
                    uint sb20 = *(device const uint*)(t20 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                    device const uchar* t30 = tiles + r3 + off0;
                    uint sb30 = *(device const uint*)(t30 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                    device const uchar* t01 = tiles + r0 + off1;
                    uint sb01 = *(device const uint*)(t01 + 64u);
                    acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                    device const uchar* t11 = tiles + r1 + off1;
                    uint sb11 = *(device const uint*)(t11 + 64u);
                    acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                    device const uchar* t21 = tiles + r2 + off1;
                    uint sb21 = *(device const uint*)(t21 + 64u);
                    acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                    device const uchar* t31 = tiles + r3 + off1;
                    uint sb31 = *(device const uint*)(t31 + 64u);
                    acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2u) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(threadgroup const float4*)(sx + g_idx * 64u + lane_off);
                        ulong g_off = ulong(g_idx) * 68ul;

                        device const uchar* t0 = tiles + r0 + g_off;
                        uint sb0 = *(device const uint*)(t0 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                        device const uchar* t1 = tiles + r1 + g_off;
                        uint sb1 = *(device const uint*)(t1 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);

                        device const uchar* t2 = tiles + r2 + g_off;
                        uint sb2 = *(device const uint*)(t2 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv);

                        device const uchar* t3 = tiles + r3 + g_off;
                        uint sb3 = *(device const uint*)(t3 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv);
                    }
                }
                acc0 = simd_sum(acc0);
                acc1 = simd_sum(acc1);
                acc2 = simd_sum(acc2);
                acc3 = simd_sum(acc3);
                if (simd_lane == 0u) {
                    Y[row0]      = (row0      < round_fp16_end) ? float(half(acc0)) : acc0;
                    Y[row0 + 1u] = (row0 + 1u < round_fp16_end) ? float(half(acc1)) : acc1;
                    Y[row0 + 2u] = (row0 + 2u < round_fp16_end) ? float(half(acc2)) : acc2;
                    Y[row0 + 3u] = (row0 + 3u < round_fp16_end) ? float(half(acc3)) : acc3;
                }
            } else {
                for (uint r = 0; r < 4u && (row0 + r) < M; ++r) {
                    ulong rb = r0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint g = 0; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = *(threadgroup const float4*)(sx + g_idx * 64u + lane_off);
                            device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                            uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                            uint sb0 = *(device const uint*)(t0 + 64u);
                            acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        uint dst = row0 + r;
                        Y[dst] = (dst < round_fp16_end) ? float(half(acc)) : acc;
                    }
                }
            }
        }

        // Batched Q8 GEMM (2 rows per simdgroup, 4 tokens): loads X[0..3] ONCE and reuses across 2 rows,
        // branchless fast path when all 4 tokens are valid, native uchar4->float4 unpack, exact FP32 accumulation.
        kernel void gemm_q8_g64_inline(
            device const uchar*  tiles  [[buffer(0)]],
            device const float*  X      [[buffer(1)]],
            device float*        Y      [[buffer(2)]],
            constant uint&       M      [[buffer(3)]],
            constant uint&       K      [[buffer(4)]],
            constant uint&       N      [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row0 = (tg_id.x * 4 + simd_id) * 2;
            uint first_token = tg_id.y * 4;
            if (row0 >= M) return;
            uint row1 = row0 + 1;
            bool has_r1 = (row1 < M);
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            ulong base0 = ulong(row0) * row_stride;
            ulong base1 = ulong(row1) * row_stride;
            uint half_g = simd_lane >> 4;
            uint lane_in_g = simd_lane & 15;
            uint lane_off = lane_in_g * 4;

            float a00 = 0.0f, a01 = 0.0f, a02 = 0.0f, a03 = 0.0f;
            float a10 = 0.0f, a11 = 0.0f, a12 = 0.0f, a13 = 0.0f;

            if (first_token + 3 < N) {
                device const float* x0p = X + ulong(first_token) * K;
                device const float* x1p = x0p + K;
                device const float* x2p = x1p + K;
                device const float* x3p = x2p + K;
                for (uint g = 0; g < groups; g += 2) {
                    uint g_idx = g + half_g;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64 + lane_off;
                        float4 xv0 = *(device const float4*)(x0p + x_off);
                        float4 xv1 = *(device const float4*)(x1p + x_off);
                        float4 xv2 = *(device const float4*)(x2p + x_off);
                        float4 xv3 = *(device const float4*)(x3p + x_off);

                        device const uchar* t0 = tiles + base0 + ulong(g_idx) * 68ul;
                        float4 w0 = float4(*(device const uchar4*)(t0 + lane_off)) * bf16_to_float(*(device const ushort*)(t0 + 64)) + bf16_to_float(*(device const ushort*)(t0 + 66));
                        a00 += dot(w0, xv0);
                        a01 += dot(w0, xv1);
                        a02 += dot(w0, xv2);
                        a03 += dot(w0, xv3);

                        if (has_r1) {
                            device const uchar* t1 = tiles + base1 + ulong(g_idx) * 68ul;
                            float4 w1 = float4(*(device const uchar4*)(t1 + lane_off)) * bf16_to_float(*(device const ushort*)(t1 + 64)) + bf16_to_float(*(device const ushort*)(t1 + 66));
                            a10 += dot(w1, xv0);
                            a11 += dot(w1, xv1);
                            a12 += dot(w1, xv2);
                            a13 += dot(w1, xv3);
                        }
                    }
                }
            } else {
                for (uint g = 0; g < groups; g += 2) {
                    uint g_idx = g + half_g;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64 + lane_off;
                        float4 xv0 = (first_token < N) ? *(device const float4*)(X + ulong(first_token) * K + x_off) : float4(0.0f);
                        float4 xv1 = (first_token + 1 < N) ? *(device const float4*)(X + ulong(first_token + 1) * K + x_off) : float4(0.0f);
                        float4 xv2 = (first_token + 2 < N) ? *(device const float4*)(X + ulong(first_token + 2) * K + x_off) : float4(0.0f);
                        float4 xv3 = (first_token + 3 < N) ? *(device const float4*)(X + ulong(first_token + 3) * K + x_off) : float4(0.0f);

                        device const uchar* t0 = tiles + base0 + ulong(g_idx) * 68ul;
                        float4 w0 = float4(*(device const uchar4*)(t0 + lane_off)) * bf16_to_float(*(device const ushort*)(t0 + 64)) + bf16_to_float(*(device const ushort*)(t0 + 66));
                        a00 += dot(w0, xv0);
                        a01 += dot(w0, xv1);
                        a02 += dot(w0, xv2);
                        a03 += dot(w0, xv3);

                        if (has_r1) {
                            device const uchar* t1 = tiles + base1 + ulong(g_idx) * 68ul;
                            float4 w1 = float4(*(device const uchar4*)(t1 + lane_off)) * bf16_to_float(*(device const ushort*)(t1 + 64)) + bf16_to_float(*(device const ushort*)(t1 + 66));
                            a10 += dot(w1, xv0);
                            a11 += dot(w1, xv1);
                            a12 += dot(w1, xv2);
                            a13 += dot(w1, xv3);
                        }
                    }
                }
            }
            a00 = simd_sum(a00); a01 = simd_sum(a01); a02 = simd_sum(a02); a03 = simd_sum(a03);
            if (has_r1) {
                a10 = simd_sum(a10); a11 = simd_sum(a11); a12 = simd_sum(a12); a13 = simd_sum(a13);
            }
            if (simd_lane == 0) {
                if (first_token < N) {
                    Y[ulong(first_token) * M + row0] = a00;
                    if (has_r1) Y[ulong(first_token) * M + row1] = a10;
                }
                if (first_token + 1 < N) {
                    Y[ulong(first_token + 1) * M + row0] = a01;
                    if (has_r1) Y[ulong(first_token + 1) * M + row1] = a11;
                }
                if (first_token + 2 < N) {
                    Y[ulong(first_token + 2) * M + row0] = a02;
                    if (has_r1) Y[ulong(first_token + 2) * M + row1] = a12;
                }
                if (first_token + 3 < N) {
                    Y[ulong(first_token + 3) * M + row0] = a03;
                    if (has_r1) Y[ulong(first_token + 3) * M + row1] = a13;
                }
            }
        }

        kernel void gemm_q8_g64_inline_b8(
            device const uchar*  tiles  [[buffer(0)]],
            device const float*  X      [[buffer(1)]],
            device float*        Y      [[buffer(2)]],
            constant uint&       M      [[buffer(3)]],
            constant uint&       K      [[buffer(4)]],
            constant uint&       N      [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row = tg_id.x * 4 + simd_id;
            uint first_token = tg_id.y * 8;
            if (row >= M) return;
            uint groups = K >> 6;
            ulong row_base = ulong(row) * ulong(groups) * 68ul;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            bool h0 = first_token < N;
            bool h1 = first_token + 1 < N;
            bool h2 = first_token + 2 < N;
            bool h3 = first_token + 3 < N;
            bool h4 = first_token + 4 < N;
            bool h5 = first_token + 5 < N;
            bool h6 = first_token + 6 < N;
            bool h7 = first_token + 7 < N;
            for (uint g = 0; g < groups; g += 2) {
                uint g_idx = g + (simd_lane >> 4);
                if (g_idx < groups) {
                    uint lane_in_g = simd_lane & 15;
                    device const uchar* tile = tiles + row_base + ulong(g_idx) * 68ul;
                    uint word = *(device const uint*)(tile + lane_in_g * 4);
                    float sc = bf16_to_float(*(device const ushort*)(tile + 64));
                    float bi = bf16_to_float(*(device const ushort*)(tile + 66));
                    float4 wv = float4(
                        float(word & 0xFFu), float((word >> 8) & 0xFFu),
                        float((word >> 16) & 0xFFu), float((word >> 24) & 0xFFu)
                    ) * sc + bi;
                    uint x_off = g_idx * 64 + lane_in_g * 4;
                    if (h0) a0 += dot(wv, *(device const float4*)(X + ulong(first_token) * K + x_off));
                    if (h1) a1 += dot(wv, *(device const float4*)(X + ulong(first_token + 1) * K + x_off));
                    if (h2) a2 += dot(wv, *(device const float4*)(X + ulong(first_token + 2) * K + x_off));
                    if (h3) a3 += dot(wv, *(device const float4*)(X + ulong(first_token + 3) * K + x_off));
                    if (h4) a4 += dot(wv, *(device const float4*)(X + ulong(first_token + 4) * K + x_off));
                    if (h5) a5 += dot(wv, *(device const float4*)(X + ulong(first_token + 5) * K + x_off));
                    if (h6) a6 += dot(wv, *(device const float4*)(X + ulong(first_token + 6) * K + x_off));
                    if (h7) a7 += dot(wv, *(device const float4*)(X + ulong(first_token + 7) * K + x_off));
                }
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
            if (simd_lane == 0) {
                if (h0) Y[ulong(first_token) * M + row] = a0;
                if (h1) Y[ulong(first_token + 1) * M + row] = a1;
                if (h2) Y[ulong(first_token + 2) * M + row] = a2;
                if (h3) Y[ulong(first_token + 3) * M + row] = a3;
                if (h4) Y[ulong(first_token + 4) * M + row] = a4;
                if (h5) Y[ulong(first_token + 5) * M + row] = a5;
                if (h6) Y[ulong(first_token + 6) * M + row] = a6;
                if (h7) Y[ulong(first_token + 7) * M + row] = a7;
            }
        }

        kernel void argmax_rows(
            device const float* logits  [[buffer(0)]],
            device uint*        outIds  [[buffer(1)]],
            constant uint&      V       [[buffer(2)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            threadgroup float bestVal[256];
            threadgroup uint  bestIdx[256];
            device const float* src = logits + ulong(row) * V;
            float bv = -INFINITY;
            uint  bi = 0;
            for (uint i = tid; i < V; i += 256) {
                float v = src[i];
                if (v > bv) { bv = v; bi = i; }
            }
            bestVal[tid] = bv;
            bestIdx[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    float ov = bestVal[tid + s];
                    uint  oi = bestIdx[tid + s];
                    if (ov > bestVal[tid] || (ov == bestVal[tid] && oi < bestIdx[tid])) {
                        bestVal[tid] = ov;
                        bestIdx[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) outIds[row] = bestIdx[0];
        }

        struct ArgmaxPair {
            float value;
            uint  index;
        };

        kernel void argmax_rows_pair(
            device const float* logits   [[buffer(0)]],
            device ArgmaxPair*  outPairs [[buffer(1)]],
            constant uint&      V        [[buffer(2)]],
            constant uint&      idOffset [[buffer(3)]],
            uint row [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            threadgroup float bestVal[256];
            threadgroup uint  bestIdx[256];
            device const float* src = logits + ulong(row) * V;
            float bv = -INFINITY;
            uint  bi = 0;
            for (uint i = tid; i < V; i += 256) {
                float v = src[i];
                if (v > bv) { bv = v; bi = i; }
            }
            bestVal[tid] = bv;
            bestIdx[tid] = bi;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 128; s > 0; s >>= 1) {
                if (tid < s) {
                    float ov = bestVal[tid + s];
                    uint  oi = bestIdx[tid + s];
                    if (ov > bestVal[tid] || (ov == bestVal[tid] && oi < bestIdx[tid])) {
                        bestVal[tid] = ov;
                        bestIdx[tid] = oi;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (tid == 0) {
                outPairs[row].value = bestVal[0];
                outPairs[row].index = idOffset + bestIdx[0];
            }
        }

        kernel void add_round_fp16(
            device const float* a [[buffer(0)]],
            device const float* b [[buffer(1)]],
            device float*       out [[buffer(2)]],
            constant uint&      count [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid < count) {
                out[gid] = float(half(a[gid] + b[gid]));
            }
        }

        struct PrefillSliceDesc {
            ulong gateUpByteOffset;
            ulong downByteOffset;
            uint expertID;
            uint channelCount;
        };

        struct PrefillHit {
            uint tokenIndex;
            uint expertIndex;
            uint hiddenOffset;
            uint pad;
        };

        struct PrefillTokenRoute {
            uint expertIndex;
            float routingWeight;
            uint hiddenOffset;
            uint pad;
        };

        // Unique-expert grid with four-hit register tiles. A weight word is loaded
        // once for as many as four tokens; every hit retains fixed group/SIMD order.
        kernel void prefill_q4_gate_up_swiglu(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              X          [[buffer(2)]],
            device float*                    hidden     [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillHit*         hits       [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint expert = tg_id.y;
            PrefillSliceDesc slice = slices[expert];
            uint row = tg_id.x * 4 + simd_id;
            if (row >= slice.channelCount) return;
            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* gate_base = slab + slice.gateUpByteOffset + ulong(row) * 2ul * row_bytes;
            device const uchar* up_base = gate_base + row_bytes;
            uint begin = offsets[expert];
            uint end = offsets[expert + 1];

            for (uint hit_base = begin; hit_base < end; hit_base += 8) {
                float4 acc_g0 = float4(0.0f), acc_g1 = float4(0.0f);
                float4 acc_u0 = float4(0.0f), acc_u1 = float4(0.0f);
                uint hcnt = min(8u, end - hit_base);
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7;
                        uint x_off = g_idx * 64 + lane_in_g * 8;
                        device const uchar* gt = gate_base + ulong(g_idx) * 36ul;
                        uint gw = *(device const uint*)(gt + lane_in_g * 4);
                        float gsc = bf16_to_float(*(device const ushort*)(gt + 32));
                        float gbi = bf16_to_float(*(device const ushort*)(gt + 34));
                        float4 gw0 = float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi;
                        float4 gw1 = float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi;
                        device const uchar* ut = up_base + ulong(g_idx) * 36ul;
                        uint uw = *(device const uint*)(ut + lane_in_g * 4);
                        float usc = bf16_to_float(*(device const ushort*)(ut + 32));
                        float ubi = bf16_to_float(*(device const ushort*)(ut + 34));
                        float4 uw0 = float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi;
                        float4 uw1 = float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi;
                        for (uint j = 0; j < min(4u, hcnt); ++j) {
                            uint token = hits[hit_base + j].tokenIndex;
                            device const float* x = X + ulong(token) * K + x_off;
                            float4 x0 = *(device const float4*)x;
                            float4 x1 = *(device const float4*)(x + 4);
                            acc_g0[j] += dot(gw0, x0) + dot(gw1, x1);
                            acc_u0[j] += dot(uw0, x0) + dot(uw1, x1);
                        }
                        for (uint j = 4; j < hcnt; ++j) {
                            uint token = hits[hit_base + j].tokenIndex;
                            device const float* x = X + ulong(token) * K + x_off;
                            float4 x0 = *(device const float4*)x;
                            float4 x1 = *(device const float4*)(x + 4);
                            acc_g1[j - 4] += dot(gw0, x0) + dot(gw1, x1);
                            acc_u1[j - 4] += dot(uw0, x0) + dot(uw1, x1);
                        }
                    }
                }
                for (uint j = 0; j < min(4u, hcnt); ++j) {
                    float sg = simd_sum(acc_g0[j]);
                    float su = simd_sum(acc_u0[j]);
                    if (simd_lane == 0) {
                        PrefillHit hit = hits[hit_base + j];
                        hidden[hit.hiddenOffset + row] = silu_f(sg) * su;
                    }
                }
                for (uint j = 4; j < hcnt; ++j) {
                    float sg = simd_sum(acc_g1[j - 4]);
                    float su = simd_sum(acc_u1[j - 4]);
                    if (simd_lane == 0) {
                        PrefillHit hit = hits[hit_base + j];
                        hidden[hit.hiddenOffset + row] = silu_f(sg) * su;
                    }
                }
            }
        }

        // Per-token route order is canonical; misses are skipped and no atomics are used.
        kernel void prefill_q4_down_accum(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              hidden     [[buffer(2)]],
            device float*                    out        [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillTokenRoute*  routes     [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id.x * 4 + simd_id;
            uint token = tg_id.y;
            if (out_row >= K) return;
            float total = 0.0f;
            for (uint route_index = offsets[token]; route_index < offsets[token + 1]; ++route_index) {
                PrefillTokenRoute route = routes[route_index];
                if (route.expertIndex == 0xFFFFFFFFu) continue;
                PrefillSliceDesc slice = slices[route.expertIndex];
                uint groups = slice.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 36ul;
                device const uchar* row_ptr = slab + slice.downByteOffset + ulong(out_row) * row_bytes;
                device const float* h_ptr = hidden + route.hiddenOffset;
                float dot_s = 0.0f;
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7;
                        device const uchar* dt = row_ptr + ulong(g_idx) * 36ul;
                        uint dw = *(device const uint*)(dt + lane_in_g * 4);
                        float dsc = bf16_to_float(*(device const ushort*)(dt + 32));
                        float dbi = bf16_to_float(*(device const ushort*)(dt + 34));
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4);
                        float4 w0 = float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * dsc + dbi;
                        dot_s += dot(w0, h0) + dot(w1, h1);
                    }
                }
                dot_s = simd_sum(dot_s);
                if (simd_lane == 0) total += route.routingWeight * dot_s;
            }
            if (simd_lane == 0) out[ulong(token) * K + out_row] = total;
        }

        // Expert-grouped 8-token tiled Q4 down projection: reads each expert's down weights ONCE per 8 tokens!
        kernel void prefill_q4_down_by_expert(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              hidden     [[buffer(2)]],
            device float*                    hitOut     [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillHit*         hits       [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint expert = tg_id.y;
            PrefillSliceDesc slice = slices[expert];
            uint out_row = tg_id.x * 4 + simd_id;
            if (out_row >= K) return;
            uint groups = slice.channelCount >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* row_ptr = slab + slice.downByteOffset + ulong(out_row) * row_bytes;
            uint begin = offsets[expert];
            uint end = offsets[expert + 1];

            for (uint hit_base = begin; hit_base < end; hit_base += 8) {
                float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
                uint hcnt = min(8u, end - hit_base);
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7;
                        device const uchar* dt = row_ptr + ulong(g_idx) * 36ul;
                        uint dw = *(device const uint*)(dt + lane_in_g * 4);
                        float dsc = bf16_to_float(*(device const ushort*)(dt + 32));
                        float dbi = bf16_to_float(*(device const ushort*)(dt + 34));
                        float4 w0 = float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * dsc + dbi;
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        for (uint j = 0; j < min(4u, hcnt); ++j) {
                            device const float* hp = hidden + hits[hit_base + j].hiddenOffset + h_off;
                            acc0[j] += dot(w0, *(device const float4*)hp) + dot(w1, *(device const float4*)(hp + 4));
                        }
                        for (uint j = 4; j < hcnt; ++j) {
                            device const float* hp = hidden + hits[hit_base + j].hiddenOffset + h_off;
                            acc1[j - 4] += dot(w0, *(device const float4*)hp) + dot(w1, *(device const float4*)(hp + 4));
                        }
                    }
                }
                for (uint j = 0; j < min(4u, hcnt); ++j) {
                    float s = simd_sum(acc0[j]);
                    if (simd_lane == 0) {
                        hitOut[ulong(hits[hit_base + j].pad) * K + out_row] = s;
                    }
                }
                for (uint j = 4; j < hcnt; ++j) {
                    float s = simd_sum(acc1[j - 4]);
                    if (simd_lane == 0) {
                        hitOut[ulong(hits[hit_base + j].pad) * K + out_row] = s;
                    }
                }
            }
        }

        // Canonical-order weighted reduction of hitOut into out[token * K + out_row].
        kernel void prefill_q4_down_reduce(
            device const float*             hitOut  [[buffer(0)]],
            device float*                   out     [[buffer(1)]],
            device const uint*              offsets [[buffer(2)]],
            device const PrefillTokenRoute* routes  [[buffer(3)]],
            constant uint&                  K       [[buffer(4)]],
            uint2 gid [[thread_position_in_grid]]
        ) {
            uint out_row = gid.x;
            uint token = gid.y;
            if (out_row >= K) return;
            float total = 0.0f;
            for (uint r = offsets[token]; r < offsets[token + 1]; ++r) {
                PrefillTokenRoute route = routes[r];
                if (route.expertIndex == 0xFFFFFFFFu) continue;
                total += route.routingWeight * hitOut[ulong(r) * K + out_row];
            }
            out[ulong(token) * K + out_row] = total;
        }

        // -------------------------------------------------------------------------
        // M2-2: Mandatory Fused 10-Expert Sliced Q4 MoE Kernels
        // Each Q4 inline tile is 36 bytes: 8x uint32 packed nibbles + bf16 scale + bf16 bias.
        // Interleaved gate+up row stride = 2 * (K/64) * 36 bytes (gate row immediately followed by up row).
        // -------------------------------------------------------------------------
        struct FusedSliceDesc {
            ulong gateUpByteOffset; // byte offset into slab buffer for this slot's interleaved gate+up
            ulong downByteOffset;   // byte offset into slab buffer for this slot's down_proj
            uint  channelCount;     // 128 or 192
            uint  hiddenOffset;     // offset in floats into flat hidden buffer
            float routingWeight;
            uint  pad;
        };

        kernel void moe_fused10_gate_up_swiglu_q4(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row = tg_id.x * 4 + simd_id;
            if (row >= d.channelCount) return;

            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* gate_base = slab + d.gateUpByteOffset + ulong(row) * 2ul * row_bytes;
            device const uchar* up_base   = gate_base + row_bytes;

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            uint lane_in_g = simd_lane & 7;
            uint lane_grp = simd_lane >> 3;
            for (uint g = 0; g < groups; g += 4) {
                uint g_idx = g + lane_grp;
                if (g_idx < groups) {
                    uint x_off = g_idx * 64 + lane_in_g * 8;
                    float4 x0 = *(device const float4*)(X + x_off);
                    float4 x1 = *(device const float4*)(X + x_off + 4);
                    ulong g_off = ulong(g_idx) * 36ul;

                    device const uchar* gt = gate_base + g_off;
                    uint gw = *(device const uint*)(gt + lane_in_g * 4);
                    uint gsb = *(device const uint*)(gt + 32);
                    float gsc = as_type<float>((gsb & 0xFFFFu) << 16), gbi = as_type<float>(gsb & 0xFFFF0000u);
                    acc_g += dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi, x0)
                           + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi, x1);

                    device const uchar* ut = up_base + g_off;
                    uint uw = *(device const uint*)(ut + lane_in_g * 4);
                    uint usb = *(device const uint*)(ut + 32);
                    float usc = as_type<float>((usb & 0xFFFFu) << 16), ubi = as_type<float>(usb & 0xFFFF0000u);
                    acc_u += dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi, x0)
                           + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi, x1);
                }
            }
            acc_g = simd_sum(acc_g);
            acc_u = simd_sum(acc_u);
            if (simd_lane == 0) {
                hidden[d.hiddenOffset + row] = silu_f(acc_g) * acc_u;
            }
        }

        // 2-row-per-simdgroup (8 rows per 128-thread TG, 0 SRAM, 0 barriers) Q4 MoE gate+up+SwiGLU:
        // halves redundant X reads (-314 MB/tok) and halves TG dispatch overhead (-7,680 TGs/tok) with 0.0-ULP parity!
        kernel void moe_fused10_gate_up_swiglu_q4_2row(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row0 = tg_id.x * 8u + simd_id * 2u;
            if (row0 >= d.channelCount) return;
            uint row1 = row0 + 1u;

            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* gate0 = slab + d.gateUpByteOffset + ulong(row0) * 2ul * row_bytes;
            device const uchar* up0   = gate0 + row_bytes;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;

            if (row1 < d.channelCount) {
                device const uchar* gate1 = up0 + row_bytes;
                device const uchar* up1   = gate1 + row_bytes;
                float acc_g0 = 0.0f, acc_u0 = 0.0f;
                float acc_g1 = 0.0f, acc_u1 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = *(device const float4*)(X + x_off);
                        float4 x1 = *(device const float4*)(X + x_off + 4u);
                        ulong g_off = ulong(g_idx) * 36ul;

                        device const uchar* gt0 = gate0 + g_off;
                        uint gw0 = *(device const uint*)(gt0 + lane_in_g * 4u);
                        uint gsb0 = *(device const uint*)(gt0 + 32u);
                        float gsc0 = as_type<float>((gsb0 & 0xFFFFu) << 16), gbi0 = as_type<float>(gsb0 & 0xFFFF0000u);
                        acc_g0 += dot(float4(float(gw0 & 0xFu), float((gw0 >> 4) & 0xFu), float((gw0 >> 8) & 0xFu), float((gw0 >> 12) & 0xFu)) * gsc0 + gbi0, x0)
                                + dot(float4(float((gw0 >> 16) & 0xFu), float((gw0 >> 20) & 0xFu), float((gw0 >> 24) & 0xFu), float((gw0 >> 28) & 0xFu)) * gsc0 + gbi0, x1);

                        device const uchar* ut0 = up0 + g_off;
                        uint uw0 = *(device const uint*)(ut0 + lane_in_g * 4u);
                        uint usb0 = *(device const uint*)(ut0 + 32u);
                        float usc0 = as_type<float>((usb0 & 0xFFFFu) << 16), ubi0 = as_type<float>(usb0 & 0xFFFF0000u);
                        acc_u0 += dot(float4(float(uw0 & 0xFu), float((uw0 >> 4) & 0xFu), float((uw0 >> 8) & 0xFu), float((uw0 >> 12) & 0xFu)) * usc0 + ubi0, x0)
                                + dot(float4(float((uw0 >> 16) & 0xFu), float((uw0 >> 20) & 0xFu), float((uw0 >> 24) & 0xFu), float((uw0 >> 28) & 0xFu)) * usc0 + ubi0, x1);

                        device const uchar* gt1 = gate1 + g_off;
                        uint gw1 = *(device const uint*)(gt1 + lane_in_g * 4u);
                        uint gsb1 = *(device const uint*)(gt1 + 32u);
                        float gsc1 = as_type<float>((gsb1 & 0xFFFFu) << 16), gbi1 = as_type<float>(gsb1 & 0xFFFF0000u);
                        acc_g1 += dot(float4(float(gw1 & 0xFu), float((gw1 >> 4) & 0xFu), float((gw1 >> 8) & 0xFu), float((gw1 >> 12) & 0xFu)) * gsc1 + gbi1, x0)
                                + dot(float4(float((gw1 >> 16) & 0xFu), float((gw1 >> 20) & 0xFu), float((gw1 >> 24) & 0xFu), float((gw1 >> 28) & 0xFu)) * gsc1 + gbi1, x1);

                        device const uchar* ut1 = up1 + g_off;
                        uint uw1 = *(device const uint*)(ut1 + lane_in_g * 4u);
                        uint usb1 = *(device const uint*)(ut1 + 32u);
                        float usc1 = as_type<float>((usb1 & 0xFFFFu) << 16), ubi1 = as_type<float>(usb1 & 0xFFFF0000u);
                        acc_u1 += dot(float4(float(uw1 & 0xFu), float((uw1 >> 4) & 0xFu), float((uw1 >> 8) & 0xFu), float((uw1 >> 12) & 0xFu)) * usc1 + ubi1, x0)
                                + dot(float4(float((uw1 >> 16) & 0xFu), float((uw1 >> 20) & 0xFu), float((uw1 >> 24) & 0xFu), float((uw1 >> 28) & 0xFu)) * usc1 + ubi1, x1);
                    }
                }
                acc_g0 = simd_sum(acc_g0);
                acc_u0 = simd_sum(acc_u0);
                acc_g1 = simd_sum(acc_g1);
                acc_u1 = simd_sum(acc_u1);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0] = silu_f(acc_g0) * acc_u0;
                    hidden[d.hiddenOffset + row1] = silu_f(acc_g1) * acc_u1;
                }
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = *(device const float4*)(X + x_off);
                        float4 x1 = *(device const float4*)(X + x_off + 4u);
                        ulong g_off = ulong(g_idx) * 36ul;

                        device const uchar* gt = gate0 + g_off;
                        uint gw = *(device const uint*)(gt + lane_in_g * 4u);
                        uint gsb = *(device const uint*)(gt + 32u);
                        float gsc = as_type<float>((gsb & 0xFFFFu) << 16), gbi = as_type<float>(gsb & 0xFFFF0000u);
                        acc_g += dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi, x0)
                               + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi, x1);

                        device const uchar* ut = up0 + g_off;
                        uint uw = *(device const uint*)(ut + lane_in_g * 4u);
                        uint usb = *(device const uint*)(ut + 32u);
                        float usc = as_type<float>((usb & 0xFFFFu) << 16), ubi = as_type<float>(usb & 0xFFFF0000u);
                        acc_u += dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi, x0)
                               + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi, x1);
                    }
                }
                acc_g = simd_sum(acc_g);
                acc_u = simd_sum(acc_u);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0] = silu_f(acc_g) * acc_u;
                }
            }
        }

        // 4 rows per simdgroup (16 rows/TG) + 5.0 KiB half-SRAM X-cache (`scratchHCOut` / `blockIn` are exact FP16):
        // halves MoE gate+up threadgroups (`120` vs `240` TGs) and cuts X global reads by 16x with 0.0-ULP parity!
        kernel void moe_fused10_gate_up_swiglu_q4_4row_sxh(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint  tid      [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            threadgroup half sxh[2560];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup half4*)(sxh + i) = half4(*(device const float4*)(X + i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            FusedSliceDesc d = descs[slot];
            uint row0 = tg_id.x * 16u + simd_id * 4u;
            if (row0 >= d.channelCount) return;

            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* gate0 = slab + d.gateUpByteOffset + ulong(row0) * 2ul * row_bytes;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;

            if (row0 + 3u < d.channelCount) {
                device const uchar* up0   = gate0 + row_bytes;
                device const uchar* gate1 = up0 + row_bytes;
                device const uchar* up1   = gate1 + row_bytes;
                device const uchar* gate2 = up1 + row_bytes;
                device const uchar* up2   = gate2 + row_bytes;
                device const uchar* gate3 = up2 + row_bytes;
                device const uchar* up3   = gate3 + row_bytes;
                float acc_g0 = 0.0f, acc_u0 = 0.0f;
                float acc_g1 = 0.0f, acc_u1 = 0.0f;
                float acc_g2 = 0.0f, acc_u2 = 0.0f;
                float acc_g3 = 0.0f, acc_u3 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = float4(*(threadgroup const half4*)(sxh + x_off));
                        float4 x1 = float4(*(threadgroup const half4*)(sxh + x_off + 4u));
                        ulong g_off = ulong(g_idx) * 36ul;
                        uint w_off = lane_in_g * 4u;

                        device const uchar* gt0 = gate0 + g_off;
                        uint gw0 = *(device const uint*)(gt0 + w_off);
                        uint gsb0 = *(device const uint*)(gt0 + 32u);
                        float gsc0 = as_type<float>((gsb0 & 0xFFFFu) << 16), gbi0 = as_type<float>(gsb0 & 0xFFFF0000u);
                        acc_g0 += dot(float4(float(gw0 & 0xFu), float((gw0 >> 4) & 0xFu), float((gw0 >> 8) & 0xFu), float((gw0 >> 12) & 0xFu)) * gsc0 + gbi0, x0)
                                + dot(float4(float((gw0 >> 16) & 0xFu), float((gw0 >> 20) & 0xFu), float((gw0 >> 24) & 0xFu), float((gw0 >> 28) & 0xFu)) * gsc0 + gbi0, x1);

                        device const uchar* ut0 = up0 + g_off;
                        uint uw0 = *(device const uint*)(ut0 + w_off);
                        uint usb0 = *(device const uint*)(ut0 + 32u);
                        float usc0 = as_type<float>((usb0 & 0xFFFFu) << 16), ubi0 = as_type<float>(usb0 & 0xFFFF0000u);
                        acc_u0 += dot(float4(float(uw0 & 0xFu), float((uw0 >> 4) & 0xFu), float((uw0 >> 8) & 0xFu), float((uw0 >> 12) & 0xFu)) * usc0 + ubi0, x0)
                                + dot(float4(float((uw0 >> 16) & 0xFu), float((uw0 >> 20) & 0xFu), float((uw0 >> 24) & 0xFu), float((uw0 >> 28) & 0xFu)) * usc0 + ubi0, x1);

                        device const uchar* gt1 = gate1 + g_off;
                        uint gw1 = *(device const uint*)(gt1 + w_off);
                        uint gsb1 = *(device const uint*)(gt1 + 32u);
                        float gsc1 = as_type<float>((gsb1 & 0xFFFFu) << 16), gbi1 = as_type<float>(gsb1 & 0xFFFF0000u);
                        acc_g1 += dot(float4(float(gw1 & 0xFu), float((gw1 >> 4) & 0xFu), float((gw1 >> 8) & 0xFu), float((gw1 >> 12) & 0xFu)) * gsc1 + gbi1, x0)
                                + dot(float4(float((gw1 >> 16) & 0xFu), float((gw1 >> 20) & 0xFu), float((gw1 >> 24) & 0xFu), float((gw1 >> 28) & 0xFu)) * gsc1 + gbi1, x1);

                        device const uchar* ut1 = up1 + g_off;
                        uint uw1 = *(device const uint*)(ut1 + w_off);
                        uint usb1 = *(device const uint*)(ut1 + 32u);
                        float usc1 = as_type<float>((usb1 & 0xFFFFu) << 16), ubi1 = as_type<float>(usb1 & 0xFFFF0000u);
                        acc_u1 += dot(float4(float(uw1 & 0xFu), float((uw1 >> 4) & 0xFu), float((uw1 >> 8) & 0xFu), float((uw1 >> 12) & 0xFu)) * usc1 + ubi1, x0)
                                + dot(float4(float((uw1 >> 16) & 0xFu), float((uw1 >> 20) & 0xFu), float((uw1 >> 24) & 0xFu), float((uw1 >> 28) & 0xFu)) * usc1 + ubi1, x1);

                        device const uchar* gt2 = gate2 + g_off;
                        uint gw2 = *(device const uint*)(gt2 + w_off);
                        uint gsb2 = *(device const uint*)(gt2 + 32u);
                        float gsc2 = as_type<float>((gsb2 & 0xFFFFu) << 16), gbi2 = as_type<float>(gsb2 & 0xFFFF0000u);
                        acc_g2 += dot(float4(float(gw2 & 0xFu), float((gw2 >> 4) & 0xFu), float((gw2 >> 8) & 0xFu), float((gw2 >> 12) & 0xFu)) * gsc2 + gbi2, x0)
                                + dot(float4(float((gw2 >> 16) & 0xFu), float((gw2 >> 20) & 0xFu), float((gw2 >> 24) & 0xFu), float((gw2 >> 28) & 0xFu)) * gsc2 + gbi2, x1);

                        device const uchar* ut2 = up2 + g_off;
                        uint uw2 = *(device const uint*)(ut2 + w_off);
                        uint usb2 = *(device const uint*)(ut2 + 32u);
                        float usc2 = as_type<float>((usb2 & 0xFFFFu) << 16), ubi2 = as_type<float>(usb2 & 0xFFFF0000u);
                        acc_u2 += dot(float4(float(uw2 & 0xFu), float((uw2 >> 4) & 0xFu), float((uw2 >> 8) & 0xFu), float((uw2 >> 12) & 0xFu)) * usc2 + ubi2, x0)
                                + dot(float4(float((uw2 >> 16) & 0xFu), float((uw2 >> 20) & 0xFu), float((uw2 >> 24) & 0xFu), float((uw2 >> 28) & 0xFu)) * usc2 + ubi2, x1);

                        device const uchar* gt3 = gate3 + g_off;
                        uint gw3 = *(device const uint*)(gt3 + w_off);
                        uint gsb3 = *(device const uint*)(gt3 + 32u);
                        float gsc3 = as_type<float>((gsb3 & 0xFFFFu) << 16), gbi3 = as_type<float>(gsb3 & 0xFFFF0000u);
                        acc_g3 += dot(float4(float(gw3 & 0xFu), float((gw3 >> 4) & 0xFu), float((gw3 >> 8) & 0xFu), float((gw3 >> 12) & 0xFu)) * gsc3 + gbi3, x0)
                                + dot(float4(float((gw3 >> 16) & 0xFu), float((gw3 >> 20) & 0xFu), float((gw3 >> 24) & 0xFu), float((gw3 >> 28) & 0xFu)) * gsc3 + gbi3, x1);

                        device const uchar* ut3 = up3 + g_off;
                        uint uw3 = *(device const uint*)(ut3 + w_off);
                        uint usb3 = *(device const uint*)(ut3 + 32u);
                        float usc3 = as_type<float>((usb3 & 0xFFFFu) << 16), ubi3 = as_type<float>(usb3 & 0xFFFF0000u);
                        acc_u3 += dot(float4(float(uw3 & 0xFu), float((uw3 >> 4) & 0xFu), float((uw3 >> 8) & 0xFu), float((uw3 >> 12) & 0xFu)) * usc3 + ubi3, x0)
                                + dot(float4(float((uw3 >> 16) & 0xFu), float((uw3 >> 20) & 0xFu), float((uw3 >> 24) & 0xFu), float((uw3 >> 28) & 0xFu)) * usc3 + ubi3, x1);
                    }
                }
                acc_g0 = simd_sum(acc_g0); acc_u0 = simd_sum(acc_u0);
                acc_g1 = simd_sum(acc_g1); acc_u1 = simd_sum(acc_u1);
                acc_g2 = simd_sum(acc_g2); acc_u2 = simd_sum(acc_u2);
                acc_g3 = simd_sum(acc_g3); acc_u3 = simd_sum(acc_u3);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0]      = silu_f(acc_g0) * acc_u0;
                    hidden[d.hiddenOffset + row0 + 1u] = silu_f(acc_g1) * acc_u1;
                    hidden[d.hiddenOffset + row0 + 2u] = silu_f(acc_g2) * acc_u2;
                    hidden[d.hiddenOffset + row0 + 3u] = silu_f(acc_g3) * acc_u3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < d.channelCount; ++r) {
                    device const uchar* gp = gate0 + ulong(r) * 2ul * row_bytes;
                    device const uchar* up = gp + row_bytes;
                    float acc_g = 0.0f, acc_u = 0.0f;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            uint x_off = g_idx * 64u + lane_in_g * 8u;
                            float4 x0 = float4(*(threadgroup const half4*)(sxh + x_off));
                            float4 x1 = float4(*(threadgroup const half4*)(sxh + x_off + 4u));
                            ulong g_off = ulong(g_idx) * 36ul;
                            device const uchar* gt = gp + g_off;
                            uint gw = *(device const uint*)(gt + lane_in_g * 4u);
                            uint gsb = *(device const uint*)(gt + 32u);
                            float gsc = as_type<float>((gsb & 0xFFFFu) << 16), gbi = as_type<float>(gsb & 0xFFFF0000u);
                            acc_g += dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi, x0)
                                   + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi, x1);
                            device const uchar* ut = up + g_off;
                            uint uw = *(device const uint*)(ut + lane_in_g * 4u);
                            uint usb = *(device const uint*)(ut + 32u);
                            float usc = as_type<float>((usb & 0xFFFFu) << 16), ubi = as_type<float>(usb & 0xFFFF0000u);
                            acc_u += dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi, x0)
                                   + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi, x1);
                        }
                    }
                    acc_g = simd_sum(acc_g);
                    acc_u = simd_sum(acc_u);
                    if (simd_lane == 0u) {
                        hidden[d.hiddenOffset + row0 + r] = silu_f(acc_g) * acc_u;
                    }
                }
            }
        }

        // 7.5 KiB FP32 SRAM `hidden[1920]` cache for `moe_fused10_down_accum_q4` (eliminates 640x global hidden re-reads, 0.0-ULP exact!)
        kernel void moe_fused10_down_accum_q4_sram(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float sh[1920];
            if (numSlots > 0u) {
                FusedSliceDesc lastD = descs[numSlots - 1u];
                uint totalH = min(1920u, lastD.hiddenOffset + lastD.channelCount);
                for (uint i = tid * 4u; i < totalH; i += 512u) {
                    *(threadgroup float4*)(sh + i) = *(device const float4*)(hidden + i);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint out_row = tg_id * 16 + simd_id * 4;
            if (out_row >= outDim) return;
            bool full4 = (out_row + 3 < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 36ul;
                device const uchar* r0 = slab + d.downByteOffset + ulong(out_row) * row_bytes;
                threadgroup const float* h_ptr = sh + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    device const uchar* r1 = r0 + row_bytes;
                    device const uchar* r2 = r1 + row_bytes;
                    device const uchar* r3 = r2 + row_bytes;
                    for (uint g = 0; g < groups; g += 4) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            ulong g_off = ulong(g_idx) * 36ul;
                            uint h_off = g_idx * 64 + lane_in_g * 8;
                            float4 h0 = *(threadgroup const float4*)(h_ptr + h_off);
                            float4 h1 = *(threadgroup const float4*)(h_ptr + h_off + 4);

                            device const uchar* dt0 = r0 + g_off;
                            uint dw0 = *(device const uint*)(dt0 + lane_in_g * 4);
                            uint sb0 = *(device const uint*)(dt0 + 32);
                            float sc0 = as_type<float>((sb0 & 0xFFFFu) << 16), bi0 = as_type<float>(sb0 & 0xFFFF0000u);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            device const uchar* dt1 = r1 + g_off;
                            uint dw1 = *(device const uint*)(dt1 + lane_in_g * 4);
                            uint sb1 = *(device const uint*)(dt1 + 32);
                            float sc1 = as_type<float>((sb1 & 0xFFFFu) << 16), bi1 = as_type<float>(sb1 & 0xFFFF0000u);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            device const uchar* dt2 = r2 + g_off;
                            uint dw2 = *(device const uint*)(dt2 + lane_in_g * 4);
                            uint sb2 = *(device const uint*)(dt2 + 32);
                            float sc2 = as_type<float>((sb2 & 0xFFFFu) << 16), bi2 = as_type<float>(sb2 & 0xFFFF0000u);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            device const uchar* dt3 = r3 + g_off;
                            uint dw3 = *(device const uint*)(dt3 + lane_in_g * 4);
                            uint sb3 = *(device const uint*)(dt3 + 32);
                            float sc3 = as_type<float>((sb3 & 0xFFFFu) << 16), bi3 = as_type<float>(sb3 & 0xFFFF0000u);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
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
                                float4 h0 = *(threadgroup const float4*)(h_ptr + h_off);
                                float4 h1 = *(threadgroup const float4*)(h_ptr + h_off + 4);
                                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                            }
                        }
                        ds = simd_sum(ds);
                        if (simd_lane == 0) {
                            if (r == 0) total0 += d.routingWeight * ds;
                            else if (r == 1) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0) {
                outVec[out_row] = total0;
                if (out_row + 1 < outDim) outVec[out_row + 1] = total1;
                if (out_row + 2 < outDim) outVec[out_row + 2] = total2;
                if (out_row + 3 < outDim) outVec[out_row + 3] = total3;
            }
        }

        // 768 B FP32 SRAM `sh[192]` per-slot hidden cache for `moe_per_slot_down_q4` (8/8 TGs/core full occupancy, 0.0-ULP exact!)
        kernel void moe_per_slot_down_q4_sram(
            device const uchar*          slab       [[buffer(0)]],
            device const FusedSliceDesc* descs      [[buffer(1)]],
            device const float*          hidden     [[buffer(2)]],
            device float*                perSlotOut [[buffer(3)]],
            constant uint&               numSlots   [[buffer(4)]],
            constant uint&               outDim     [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint  tid      [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            threadgroup float sh[192];
            device const float* h_src = hidden + d.hiddenOffset;
            if (tid * 4u < d.channelCount) {
                *(threadgroup float4*)(sh + tid * 4u) = *(device const float4*)(h_src + tid * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint out_row = tg_id.x * 16 + simd_id * 4;
            if (out_row >= outDim) return;
            uint groups = d.channelCount >> 6;
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* r0 = slab + d.downByteOffset + ulong(out_row) * row_bytes;
            uint lane_in_g = simd_lane & 7;
            uint lane_grp = simd_lane >> 3;
            ulong dst_base = ulong(d.pad) * outDim + out_row;

            if (out_row + 3 < outDim) {
                device const uchar* r1 = r0 + row_bytes;
                device const uchar* r2 = r1 + row_bytes;
                device const uchar* r3 = r2 + row_bytes;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        ulong g_off = ulong(g_idx) * 36ul;
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        float4 h0 = *(threadgroup const float4*)(sh + h_off);
                        float4 h1 = *(threadgroup const float4*)(sh + h_off + 4);

                        device const uchar* dt0 = r0 + g_off;
                        uint dw0 = *(device const uint*)(dt0 + lane_in_g * 4);
                        uint sb0 = *(device const uint*)(dt0 + 32);
                        float sc0 = as_type<float>((sb0 & 0xFFFFu) << 16), bi0 = as_type<float>(sb0 & 0xFFFF0000u);
                        d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                            + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                        device const uchar* dt1 = r1 + g_off;
                        uint dw1 = *(device const uint*)(dt1 + lane_in_g * 4);
                        uint sb1 = *(device const uint*)(dt1 + 32);
                        float sc1 = as_type<float>((sb1 & 0xFFFFu) << 16), bi1 = as_type<float>(sb1 & 0xFFFF0000u);
                        d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                            + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                        device const uchar* dt2 = r2 + g_off;
                        uint dw2 = *(device const uint*)(dt2 + lane_in_g * 4);
                        uint sb2 = *(device const uint*)(dt2 + 32);
                        float sc2 = as_type<float>((sb2 & 0xFFFFu) << 16), bi2 = as_type<float>(sb2 & 0xFFFF0000u);
                        d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                            + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                        device const uchar* dt3 = r3 + g_off;
                        uint dw3 = *(device const uint*)(dt3 + lane_in_g * 4);
                        uint sb3 = *(device const uint*)(dt3 + 32);
                        float sc3 = as_type<float>((sb3 & 0xFFFFu) << 16), bi3 = as_type<float>(sb3 & 0xFFFF0000u);
                        d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                            + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                    }
                }
                d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                if (simd_lane == 0) {
                    perSlotOut[dst_base]     = d0;
                    perSlotOut[dst_base + 1] = d1;
                    perSlotOut[dst_base + 2] = d2;
                    perSlotOut[dst_base + 3] = d3;
                }
                return;
            }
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
                        float4 h0 = *(threadgroup const float4*)(sh + h_off);
                        float4 h1 = *(threadgroup const float4*)(sh + h_off + 4);
                        ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                            + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                    }
                }
                ds = simd_sum(ds);
                if (simd_lane == 0) perSlotOut[dst_base + r] = ds;
            }
        }

        kernel void moe_fused10_down_accum_q4(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id * 16 + simd_id * 4;
            if (out_row >= outDim) return;
            bool full4 = (out_row + 3 < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 36ul;
                device const uchar* r0 = slab + d.downByteOffset + ulong(out_row) * row_bytes;
                device const float* h_ptr = hidden + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    device const uchar* r1 = r0 + row_bytes;
                    device const uchar* r2 = r1 + row_bytes;
                    device const uchar* r3 = r2 + row_bytes;
                    for (uint g = 0; g < groups; g += 4) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            ulong g_off = ulong(g_idx) * 36ul;
                            uint h_off = g_idx * 64 + lane_in_g * 8;
                            float4 h0 = *(device const float4*)(h_ptr + h_off);
                            float4 h1 = *(device const float4*)(h_ptr + h_off + 4);

                            device const uchar* dt0 = r0 + g_off;
                            uint dw0 = *(device const uint*)(dt0 + lane_in_g * 4);
                            uint sb0 = *(device const uint*)(dt0 + 32);
                            float sc0 = as_type<float>((sb0 & 0xFFFFu) << 16), bi0 = as_type<float>(sb0 & 0xFFFF0000u);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            device const uchar* dt1 = r1 + g_off;
                            uint dw1 = *(device const uint*)(dt1 + lane_in_g * 4);
                            uint sb1 = *(device const uint*)(dt1 + 32);
                            float sc1 = as_type<float>((sb1 & 0xFFFFu) << 16), bi1 = as_type<float>(sb1 & 0xFFFF0000u);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            device const uchar* dt2 = r2 + g_off;
                            uint dw2 = *(device const uint*)(dt2 + lane_in_g * 4);
                            uint sb2 = *(device const uint*)(dt2 + 32);
                            float sc2 = as_type<float>((sb2 & 0xFFFFu) << 16), bi2 = as_type<float>(sb2 & 0xFFFF0000u);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            device const uchar* dt3 = r3 + g_off;
                            uint dw3 = *(device const uint*)(dt3 + lane_in_g * 4);
                            uint sb3 = *(device const uint*)(dt3 + 32);
                            float sc3 = as_type<float>((sb3 & 0xFFFFu) << 16), bi3 = as_type<float>(sb3 & 0xFFFF0000u);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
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
                        if (simd_lane == 0) {
                            if (r == 0) total0 += d.routingWeight * ds;
                            else if (r == 1) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0) {
                outVec[out_row] = total0;
                if (out_row + 1 < outDim) outVec[out_row + 1] = total1;
                if (out_row + 2 < outDim) outVec[out_row + 2] = total2;
                if (out_row + 3 < outDim) outVec[out_row + 3] = total3;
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
            uint lane_grp = simd_lane >> 3;
            ulong dst_base = ulong(d.pad) * outDim + out_row;

            if (out_row + 3 < outDim) {
                device const uchar* r1 = r0 + row_bytes;
                device const uchar* r2 = r1 + row_bytes;
                device const uchar* r3 = r2 + row_bytes;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        ulong g_off = ulong(g_idx) * 36ul;
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4);

                        device const uchar* dt0 = r0 + g_off;
                        uint dw0 = *(device const uint*)(dt0 + lane_in_g * 4);
                        uint sb0 = *(device const uint*)(dt0 + 32);
                        float sc0 = as_type<float>((sb0 & 0xFFFFu) << 16), bi0 = as_type<float>(sb0 & 0xFFFF0000u);
                        d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                            + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                        device const uchar* dt1 = r1 + g_off;
                        uint dw1 = *(device const uint*)(dt1 + lane_in_g * 4);
                        uint sb1 = *(device const uint*)(dt1 + 32);
                        float sc1 = as_type<float>((sb1 & 0xFFFFu) << 16), bi1 = as_type<float>(sb1 & 0xFFFF0000u);
                        d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                            + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                        device const uchar* dt2 = r2 + g_off;
                        uint dw2 = *(device const uint*)(dt2 + lane_in_g * 4);
                        uint sb2 = *(device const uint*)(dt2 + 32);
                        float sc2 = as_type<float>((sb2 & 0xFFFFu) << 16), bi2 = as_type<float>(sb2 & 0xFFFF0000u);
                        d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                            + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                        device const uchar* dt3 = r3 + g_off;
                        uint dw3 = *(device const uint*)(dt3 + lane_in_g * 4);
                        uint sb3 = *(device const uint*)(dt3 + 32);
                        float sc3 = as_type<float>((sb3 & 0xFFFFu) << 16), bi3 = as_type<float>(sb3 & 0xFFFF0000u);
                        d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                            + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                    }
                }
                d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                if (simd_lane == 0) {
                    perSlotOut[dst_base]     = d0;
                    perSlotOut[dst_base + 1] = d1;
                    perSlotOut[dst_base + 2] = d2;
                    perSlotOut[dst_base + 3] = d3;
                }
                return;
            }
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
                if (simd_lane == 0) perSlotOut[dst_base + r] = ds;
            }
        }

        kernel void moe_canonical_reduce_shared(
            device const float* perSlotOut [[buffer(0)]],
            device const float* sharedDown [[buffer(1)]],
            device float*       outVec     [[buffer(2)]],
            constant float*     weights    [[buffer(3)]],
            constant uint&      totalSlots [[buffer(4)]],
            constant uint&      outDim     [[buffer(5)]],
            uint out_row [[thread_position_in_grid]]
        ) {
            if (out_row >= outDim) return;
            float total = 0.0f;
            for (uint slot = 0; slot < totalSlots; ++slot) {
                total += weights[slot] * perSlotOut[ulong(slot) * outDim + out_row];
            }
            outVec[out_row] = total + sharedDown[out_row];
        }

        kernel void add_inplace_f32(
            device float*       dst   [[buffer(0)]],
            device const float* src   [[buffer(1)]],
            constant uint&      count [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid < count) {
                dst[gid] += src[gid];
            }
        }

        // -------------------------------------------------------------------------
        // PlanarZeroScatter Exact Q4 MoE Kernels (LZMESH Zero-Scatter Layout):
        // [ Q4_32B[0..<nt] (nt * 32 B) | ScaleLo[nt] | ScaleHi[nt] | BiasLo[nt] | BiasHi[nt] ]
        // 0.0-ULP bit-identical to inline36 Q4 kernels with zero CPU scatter pass!
        // -------------------------------------------------------------------------
        inline void load_planar_sb(
            device const uchar* meta_ptr, uint nt, uint t,
            thread float& sc, thread float& bi
        ) {
            uint sb = uint(meta_ptr[t])
                    | (uint(meta_ptr[nt + t]) << 8)
                    | (uint(meta_ptr[2u * nt + t]) << 16)
                    | (uint(meta_ptr[3u * nt + t]) << 24);
            sc = as_type<float>((sb & 0xFFFFu) << 16);
            bi = as_type<float>(sb & 0xFFFF0000u);
        }

        inline void load_planar_sb_simd8(
            device const uchar* meta_ptr, uint nt, uint t, uint simd_lane,
            thread float& sc, thread float& bi
        ) {
            uint leader = simd_lane & ~7u;
            uint sb = 0u;
            if (simd_lane == leader) {
                sb = uint(meta_ptr[t])
                   | (uint(meta_ptr[nt + t]) << 8)
                   | (uint(meta_ptr[2u * nt + t]) << 16)
                   | (uint(meta_ptr[3u * nt + t]) << 24);
            }
            sb = simd_shuffle(sb, ushort(leader));
            sc = as_type<float>((sb & 0xFFFFu) << 16);
            bi = as_type<float>(sb & 0xFFFF0000u);
        }

        // 5.0 KiB half-SRAM 4-row-per-simdgroup (16 rows/TG) PlanarZeroScatter Q4 Gate+Up+SwiGLU:
        // halves threadgroup count (240 -> 120 TGs), caches X in sxh[2560], broadcasts planar metadata via
        // simd_shuffle (8x fewer byte loads), and preserves 0.0-ULP bit-for-bit parity!
        kernel void moe_fused10_gate_up_swiglu_q4_4row_sxh_planar(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint  tid      [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup half sxh[2560];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup half4*)(sxh + i) = half4(*(device const float4*)(X + i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row0 = tg_id.x * 16u + simd_id * 4u;
            if (row0 >= d.channelCount) return;

            uint groups = K >> 6;
            uint nt_gu = 2u * d.channelCount * groups;
            uint nt = nt_gu + K * (d.channelCount >> 6);
            device const uchar* base_ptr = slab + d.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            uint w_off = lane_in_g * 4u;

            if (row0 + 3u < d.channelCount) {
                uint tg0_base = (2u * row0) * groups;
                uint tu0_base = tg0_base + groups;
                uint tg1_base = tu0_base + groups;
                uint tu1_base = tg1_base + groups;
                uint tg2_base = tu1_base + groups;
                uint tu2_base = tg2_base + groups;
                uint tg3_base = tu2_base + groups;
                uint tu3_base = tg3_base + groups;
                float acc_g0 = 0.0f, acc_u0 = 0.0f;
                float acc_g1 = 0.0f, acc_u1 = 0.0f;
                float acc_g2 = 0.0f, acc_u2 = 0.0f;
                float acc_g3 = 0.0f, acc_u3 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = float4(*(threadgroup const half4*)(sxh + x_off));
                        float4 x1 = float4(*(threadgroup const half4*)(sxh + x_off + 4u));

                        uint tg0 = tg0_base + g_idx;
                        uint gw0 = *(device const uint*)(base_ptr + (ulong(tg0) << 5) + w_off);
                        float gsc0, gbi0; load_planar_sb_simd8(meta_ptr, nt, tg0, simd_lane, gsc0, gbi0);
                        acc_g0 += dot(float4(float(gw0 & 0xFu), float((gw0 >> 4) & 0xFu), float((gw0 >> 8) & 0xFu), float((gw0 >> 12) & 0xFu)) * gsc0 + gbi0, x0)
                                + dot(float4(float((gw0 >> 16) & 0xFu), float((gw0 >> 20) & 0xFu), float((gw0 >> 24) & 0xFu), float((gw0 >> 28) & 0xFu)) * gsc0 + gbi0, x1);

                        uint tu0 = tu0_base + g_idx;
                        uint uw0 = *(device const uint*)(base_ptr + (ulong(tu0) << 5) + w_off);
                        float usc0, ubi0; load_planar_sb_simd8(meta_ptr, nt, tu0, simd_lane, usc0, ubi0);
                        acc_u0 += dot(float4(float(uw0 & 0xFu), float((uw0 >> 4) & 0xFu), float((uw0 >> 8) & 0xFu), float((uw0 >> 12) & 0xFu)) * usc0 + ubi0, x0)
                                + dot(float4(float((uw0 >> 16) & 0xFu), float((uw0 >> 20) & 0xFu), float((uw0 >> 24) & 0xFu), float((uw0 >> 28) & 0xFu)) * usc0 + ubi0, x1);

                        uint tg1 = tg1_base + g_idx;
                        uint gw1 = *(device const uint*)(base_ptr + (ulong(tg1) << 5) + w_off);
                        float gsc1, gbi1; load_planar_sb_simd8(meta_ptr, nt, tg1, simd_lane, gsc1, gbi1);
                        acc_g1 += dot(float4(float(gw1 & 0xFu), float((gw1 >> 4) & 0xFu), float((gw1 >> 8) & 0xFu), float((gw1 >> 12) & 0xFu)) * gsc1 + gbi1, x0)
                                + dot(float4(float((gw1 >> 16) & 0xFu), float((gw1 >> 20) & 0xFu), float((gw1 >> 24) & 0xFu), float((gw1 >> 28) & 0xFu)) * gsc1 + gbi1, x1);

                        uint tu1 = tu1_base + g_idx;
                        uint uw1 = *(device const uint*)(base_ptr + (ulong(tu1) << 5) + w_off);
                        float usc1, ubi1; load_planar_sb_simd8(meta_ptr, nt, tu1, simd_lane, usc1, ubi1);
                        acc_u1 += dot(float4(float(uw1 & 0xFu), float((uw1 >> 4) & 0xFu), float((uw1 >> 8) & 0xFu), float((uw1 >> 12) & 0xFu)) * usc1 + ubi1, x0)
                                + dot(float4(float((uw1 >> 16) & 0xFu), float((uw1 >> 20) & 0xFu), float((uw1 >> 24) & 0xFu), float((uw1 >> 28) & 0xFu)) * usc1 + ubi1, x1);

                        uint tg2 = tg2_base + g_idx;
                        uint gw2 = *(device const uint*)(base_ptr + (ulong(tg2) << 5) + w_off);
                        float gsc2, gbi2; load_planar_sb_simd8(meta_ptr, nt, tg2, simd_lane, gsc2, gbi2);
                        acc_g2 += dot(float4(float(gw2 & 0xFu), float((gw2 >> 4) & 0xFu), float((gw2 >> 8) & 0xFu), float((gw2 >> 12) & 0xFu)) * gsc2 + gbi2, x0)
                                + dot(float4(float((gw2 >> 16) & 0xFu), float((gw2 >> 20) & 0xFu), float((gw2 >> 24) & 0xFu), float((gw2 >> 28) & 0xFu)) * gsc2 + gbi2, x1);

                        uint tu2 = tu2_base + g_idx;
                        uint uw2 = *(device const uint*)(base_ptr + (ulong(tu2) << 5) + w_off);
                        float usc2, ubi2; load_planar_sb_simd8(meta_ptr, nt, tu2, simd_lane, usc2, ubi2);
                        acc_u2 += dot(float4(float(uw2 & 0xFu), float((uw2 >> 4) & 0xFu), float((uw2 >> 8) & 0xFu), float((uw2 >> 12) & 0xFu)) * usc2 + ubi2, x0)
                                + dot(float4(float((uw2 >> 16) & 0xFu), float((uw2 >> 20) & 0xFu), float((uw2 >> 24) & 0xFu), float((uw2 >> 28) & 0xFu)) * usc2 + ubi2, x1);

                        uint tg3 = tg3_base + g_idx;
                        uint gw3 = *(device const uint*)(base_ptr + (ulong(tg3) << 5) + w_off);
                        float gsc3, gbi3; load_planar_sb_simd8(meta_ptr, nt, tg3, simd_lane, gsc3, gbi3);
                        acc_g3 += dot(float4(float(gw3 & 0xFu), float((gw3 >> 4) & 0xFu), float((gw3 >> 8) & 0xFu), float((gw3 >> 12) & 0xFu)) * gsc3 + gbi3, x0)
                                + dot(float4(float((gw3 >> 16) & 0xFu), float((gw3 >> 20) & 0xFu), float((gw3 >> 24) & 0xFu), float((gw3 >> 28) & 0xFu)) * gsc3 + gbi3, x1);

                        uint tu3 = tu3_base + g_idx;
                        uint uw3 = *(device const uint*)(base_ptr + (ulong(tu3) << 5) + w_off);
                        float usc3, ubi3; load_planar_sb_simd8(meta_ptr, nt, tu3, simd_lane, usc3, ubi3);
                        acc_u3 += dot(float4(float(uw3 & 0xFu), float((uw3 >> 4) & 0xFu), float((uw3 >> 8) & 0xFu), float((uw3 >> 12) & 0xFu)) * usc3 + ubi3, x0)
                                + dot(float4(float((uw3 >> 16) & 0xFu), float((uw3 >> 20) & 0xFu), float((uw3 >> 24) & 0xFu), float((uw3 >> 28) & 0xFu)) * usc3 + ubi3, x1);
                    }
                }
                acc_g0 = simd_sum(acc_g0); acc_u0 = simd_sum(acc_u0);
                acc_g1 = simd_sum(acc_g1); acc_u1 = simd_sum(acc_u1);
                acc_g2 = simd_sum(acc_g2); acc_u2 = simd_sum(acc_u2);
                acc_g3 = simd_sum(acc_g3); acc_u3 = simd_sum(acc_u3);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0]      = silu_f(acc_g0) * acc_u0;
                    hidden[d.hiddenOffset + row0 + 1u] = silu_f(acc_g1) * acc_u1;
                    hidden[d.hiddenOffset + row0 + 2u] = silu_f(acc_g2) * acc_u2;
                    hidden[d.hiddenOffset + row0 + 3u] = silu_f(acc_g3) * acc_u3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < d.channelCount; ++r) {
                    uint tgr_base = (2u * (row0 + r)) * groups;
                    uint tur_base = tgr_base + groups;
                    float acc_g = 0.0f, acc_u = 0.0f;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            uint x_off = g_idx * 64u + lane_in_g * 8u;
                            float4 x0 = float4(*(threadgroup const half4*)(sxh + x_off));
                            float4 x1 = float4(*(threadgroup const half4*)(sxh + x_off + 4u));
                            uint tgr = tgr_base + g_idx;
                            uint gw = *(device const uint*)(base_ptr + (ulong(tgr) << 5) + w_off);
                            float gsc, gbi; load_planar_sb_simd8(meta_ptr, nt, tgr, simd_lane, gsc, gbi);
                            acc_g += dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi, x0)
                                   + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi, x1);
                            uint tur = tur_base + g_idx;
                            uint uw = *(device const uint*)(base_ptr + (ulong(tur) << 5) + w_off);
                            float usc, ubi; load_planar_sb_simd8(meta_ptr, nt, tur, simd_lane, usc, ubi);
                            acc_u += dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi, x0)
                                   + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi, x1);
                        }
                    }
                    acc_g = simd_sum(acc_g);
                    acc_u = simd_sum(acc_u);
                    if (simd_lane == 0u) {
                        hidden[d.hiddenOffset + row0 + r] = silu_f(acc_g) * acc_u;
                    }
                }
            }
        }

        // 7.5 KiB FP32 SRAM `hidden[1920]` cache + simd8 planar metadata broadcast for `moe_fused10_down_accum_q4_planar`
        kernel void moe_fused10_down_accum_q4_planar_sram(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float sh[1920];
            if (numSlots > 0u) {
                FusedSliceDesc lastD = descs[numSlots - 1u];
                uint totalH = min(1920u, lastD.hiddenOffset + lastD.channelCount);
                for (uint i = tid * 4u; i < totalH; i += 512u) {
                    *(threadgroup float4*)(sh + i) = *(device const float4*)(hidden + i);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint out_row = tg_id * 16u + simd_id * 4u;
            if (out_row >= outDim) return;
            bool full4 = (out_row + 3u < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0u; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                uint nt_gu = 2u * d.channelCount * (outDim >> 6);
                uint nt = nt_gu + outDim * groups;
                device const uchar* base_ptr = slab + d.gateUpByteOffset;
                device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
                threadgroup const float* h_ptr = sh + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    uint t0_base = nt_gu + out_row * groups;
                    uint t1_base = t0_base + groups;
                    uint t2_base = t1_base + groups;
                    uint t3_base = t2_base + groups;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            uint h_off = g_idx * 64u + lane_in_g * 8u;
                            float4 h0 = *(threadgroup const float4*)(h_ptr + h_off);
                            float4 h1 = *(threadgroup const float4*)(h_ptr + h_off + 4u);

                            uint td0 = t0_base + g_idx;
                            uint dw0 = *(device const uint*)(base_ptr + (ulong(td0) << 5) + lane_in_g * 4u);
                            float sc0, bi0; load_planar_sb(meta_ptr, nt, td0, sc0, bi0);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            uint td1 = t1_base + g_idx;
                            uint dw1 = *(device const uint*)(base_ptr + (ulong(td1) << 5) + lane_in_g * 4u);
                            float sc1, bi1; load_planar_sb(meta_ptr, nt, td1, sc1, bi1);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            uint td2 = t2_base + g_idx;
                            uint dw2 = *(device const uint*)(base_ptr + (ulong(td2) << 5) + lane_in_g * 4u);
                            float sc2, bi2; load_planar_sb(meta_ptr, nt, td2, sc2, bi2);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            uint td3 = t3_base + g_idx;
                            uint dw3 = *(device const uint*)(base_ptr + (ulong(td3) << 5) + lane_in_g * 4u);
                            float sc3, bi3; load_planar_sb(meta_ptr, nt, td3, sc3, bi3);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0u) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
                    for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                        uint tr_base = nt_gu + (out_row + r) * groups;
                        float ds = 0.0f;
                        for (uint g = 0u; g < groups; g += 4u) {
                            uint g_idx = g + lane_grp;
                            if (g_idx < groups) {
                                uint td = tr_base + g_idx;
                                uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                                float sc, bi; load_planar_sb(meta_ptr, nt, td, sc, bi);
                                uint h_off = g_idx * 64u + lane_in_g * 8u;
                                float4 h0 = *(threadgroup const float4*)(h_ptr + h_off);
                                float4 h1 = *(threadgroup const float4*)(h_ptr + h_off + 4u);
                                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                            }
                        }
                        ds = simd_sum(ds);
                        if (simd_lane == 0u) {
                            if (r == 0u) total0 += d.routingWeight * ds;
                            else if (r == 1u) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0u) {
                outVec[out_row] = total0;
                if (out_row + 1u < outDim) outVec[out_row + 1u] = total1;
                if (out_row + 2u < outDim) outVec[out_row + 2u] = total2;
                if (out_row + 3u < outDim) outVec[out_row + 3u] = total3;
            }
        }

        // 768 B FP32 SRAM `sh[192]` per-slot hidden cache + simd8 planar metadata broadcast (8/8 TGs/core full occupancy!)
        kernel void moe_per_slot_down_q4_planar_sram(
            device const uchar*          slab       [[buffer(0)]],
            device const FusedSliceDesc* descs      [[buffer(1)]],
            device const float*          hidden     [[buffer(2)]],
            device float*                perSlotOut [[buffer(3)]],
            constant uint&               numSlots   [[buffer(4)]],
            constant uint&               outDim     [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint  tid      [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            threadgroup float sh[192];
            device const float* h_src = hidden + d.hiddenOffset;
            if (tid * 4u < d.channelCount) {
                *(threadgroup float4*)(sh + tid * 4u) = *(device const float4*)(h_src + tid * 4u);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint out_row = tg_id.x * 16u + simd_id * 4u;
            if (out_row >= outDim) return;
            uint groups = d.channelCount >> 6;
            uint nt_gu = 2u * d.channelCount * (outDim >> 6);
            uint nt = nt_gu + outDim * groups;
            device const uchar* base_ptr = slab + d.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            ulong dst_base = ulong(d.pad) * outDim + out_row;

            if (out_row + 3u < outDim) {
                uint t0_base = nt_gu + out_row * groups;
                uint t1_base = t0_base + groups;
                uint t2_base = t1_base + groups;
                uint t3_base = t2_base + groups;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        float4 h0 = *(threadgroup const float4*)(sh + h_off);
                        float4 h1 = *(threadgroup const float4*)(sh + h_off + 4u);

                        uint td0 = t0_base + g_idx;
                        uint dw0 = *(device const uint*)(base_ptr + (ulong(td0) << 5) + lane_in_g * 4u);
                        float sc0, bi0; load_planar_sb(meta_ptr, nt, td0, sc0, bi0);
                        d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                            + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                        uint td1 = t1_base + g_idx;
                        uint dw1 = *(device const uint*)(base_ptr + (ulong(td1) << 5) + lane_in_g * 4u);
                        float sc1, bi1; load_planar_sb(meta_ptr, nt, td1, sc1, bi1);
                        d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                            + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                        uint td2 = t2_base + g_idx;
                        uint dw2 = *(device const uint*)(base_ptr + (ulong(td2) << 5) + lane_in_g * 4u);
                        float sc2, bi2; load_planar_sb(meta_ptr, nt, td2, sc2, bi2);
                        d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                            + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                        uint td3 = t3_base + g_idx;
                        uint dw3 = *(device const uint*)(base_ptr + (ulong(td3) << 5) + lane_in_g * 4u);
                        float sc3, bi3; load_planar_sb(meta_ptr, nt, td3, sc3, bi3);
                        d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                            + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                    }
                }
                d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                if (simd_lane == 0u) {
                    perSlotOut[dst_base]      = d0;
                    perSlotOut[dst_base + 1u] = d1;
                    perSlotOut[dst_base + 2u] = d2;
                    perSlotOut[dst_base + 3u] = d3;
                }
                return;
            }
            for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                uint tr_base = nt_gu + (out_row + r) * groups;
                float ds = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint td = tr_base + g_idx;
                        uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                        float sc, bi; load_planar_sb(meta_ptr, nt, td, sc, bi);
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        float4 h0 = *(threadgroup const float4*)(sh + h_off);
                        float4 h1 = *(threadgroup const float4*)(sh + h_off + 4u);
                        ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                            + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                    }
                }
                ds = simd_sum(ds);
                if (simd_lane == 0u) perSlotOut[dst_base + r] = ds;
            }
        }

        kernel void moe_fused10_gate_up_swiglu_q4_2row_planar(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row0 = tg_id.x * 8u + simd_id * 2u;
            if (row0 >= d.channelCount) return;
            uint row1 = row0 + 1u;

            uint groups = K >> 6;
            uint nt_gu = 2u * d.channelCount * groups;
            uint nt = nt_gu + K * (d.channelCount >> 6);
            device const uchar* base_ptr = slab + d.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            uint t_gate0_base = (2u * row0) * groups;
            uint t_up0_base = t_gate0_base + groups;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;

            if (row1 < d.channelCount) {
                uint t_gate1_base = t_up0_base + groups;
                uint t_up1_base = t_gate1_base + groups;
                float acc_g0 = 0.0f, acc_u0 = 0.0f;
                float acc_g1 = 0.0f, acc_u1 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = *(device const float4*)(X + x_off);
                        float4 x1 = *(device const float4*)(X + x_off + 4u);

                        uint tg0 = t_gate0_base + g_idx;
                        uint gw0 = *(device const uint*)(base_ptr + (ulong(tg0) << 5) + lane_in_g * 4u);
                        float gsc0, gbi0;
                        load_planar_sb(meta_ptr, nt, tg0, gsc0, gbi0);
                        acc_g0 += dot(float4(float(gw0 & 0xFu), float((gw0 >> 4) & 0xFu), float((gw0 >> 8) & 0xFu), float((gw0 >> 12) & 0xFu)) * gsc0 + gbi0, x0)
                                + dot(float4(float((gw0 >> 16) & 0xFu), float((gw0 >> 20) & 0xFu), float((gw0 >> 24) & 0xFu), float((gw0 >> 28) & 0xFu)) * gsc0 + gbi0, x1);

                        uint tu0 = t_up0_base + g_idx;
                        uint uw0 = *(device const uint*)(base_ptr + (ulong(tu0) << 5) + lane_in_g * 4u);
                        float usc0, ubi0;
                        load_planar_sb(meta_ptr, nt, tu0, usc0, ubi0);
                        acc_u0 += dot(float4(float(uw0 & 0xFu), float((uw0 >> 4) & 0xFu), float((uw0 >> 8) & 0xFu), float((uw0 >> 12) & 0xFu)) * usc0 + ubi0, x0)
                                + dot(float4(float((uw0 >> 16) & 0xFu), float((uw0 >> 20) & 0xFu), float((uw0 >> 24) & 0xFu), float((uw0 >> 28) & 0xFu)) * usc0 + ubi0, x1);

                        uint tg1 = t_gate1_base + g_idx;
                        uint gw1 = *(device const uint*)(base_ptr + (ulong(tg1) << 5) + lane_in_g * 4u);
                        float gsc1, gbi1;
                        load_planar_sb(meta_ptr, nt, tg1, gsc1, gbi1);
                        acc_g1 += dot(float4(float(gw1 & 0xFu), float((gw1 >> 4) & 0xFu), float((gw1 >> 8) & 0xFu), float((gw1 >> 12) & 0xFu)) * gsc1 + gbi1, x0)
                                + dot(float4(float((gw1 >> 16) & 0xFu), float((gw1 >> 20) & 0xFu), float((gw1 >> 24) & 0xFu), float((gw1 >> 28) & 0xFu)) * gsc1 + gbi1, x1);

                        uint tu1 = t_up1_base + g_idx;
                        uint uw1 = *(device const uint*)(base_ptr + (ulong(tu1) << 5) + lane_in_g * 4u);
                        float usc1, ubi1;
                        load_planar_sb(meta_ptr, nt, tu1, usc1, ubi1);
                        acc_u1 += dot(float4(float(uw1 & 0xFu), float((uw1 >> 4) & 0xFu), float((uw1 >> 8) & 0xFu), float((uw1 >> 12) & 0xFu)) * usc1 + ubi1, x0)
                                + dot(float4(float((uw1 >> 16) & 0xFu), float((uw1 >> 20) & 0xFu), float((uw1 >> 24) & 0xFu), float((uw1 >> 28) & 0xFu)) * usc1 + ubi1, x1);
                    }
                }
                acc_g0 = simd_sum(acc_g0);
                acc_u0 = simd_sum(acc_u0);
                acc_g1 = simd_sum(acc_g1);
                acc_u1 = simd_sum(acc_u1);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0] = silu_f(acc_g0) * acc_u0;
                    hidden[d.hiddenOffset + row1] = silu_f(acc_g1) * acc_u1;
                }
            } else {
                float acc_g = 0.0f, acc_u = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        float4 x0 = *(device const float4*)(X + x_off);
                        float4 x1 = *(device const float4*)(X + x_off + 4u);

                        uint tg0 = t_gate0_base + g_idx;
                        uint gw = *(device const uint*)(base_ptr + (ulong(tg0) << 5) + lane_in_g * 4u);
                        float gsc, gbi;
                        load_planar_sb(meta_ptr, nt, tg0, gsc, gbi);
                        acc_g += dot(float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi, x0)
                               + dot(float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi, x1);

                        uint tu0 = t_up0_base + g_idx;
                        uint uw = *(device const uint*)(base_ptr + (ulong(tu0) << 5) + lane_in_g * 4u);
                        float usc, ubi;
                        load_planar_sb(meta_ptr, nt, tu0, usc, ubi);
                        acc_u += dot(float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi, x0)
                               + dot(float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi, x1);
                    }
                }
                acc_g = simd_sum(acc_g);
                acc_u = simd_sum(acc_u);
                if (simd_lane == 0u) {
                    hidden[d.hiddenOffset + row0] = silu_f(acc_g) * acc_u;
                }
            }
        }

        kernel void moe_fused10_down_accum_q4_planar(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id * 16u + simd_id * 4u;
            if (out_row >= outDim) return;
            bool full4 = (out_row + 3u < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0u; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                uint nt_gu = 2u * d.channelCount * (outDim >> 6);
                uint nt = nt_gu + outDim * groups;
                device const uchar* base_ptr = slab + d.gateUpByteOffset;
                device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
                device const float* h_ptr = hidden + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    uint t0_base = nt_gu + out_row * groups;
                    uint t1_base = t0_base + groups;
                    uint t2_base = t1_base + groups;
                    uint t3_base = t2_base + groups;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            uint h_off = g_idx * 64u + lane_in_g * 8u;
                            float4 h0 = *(device const float4*)(h_ptr + h_off);
                            float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);

                            uint td0 = t0_base + g_idx;
                            uint dw0 = *(device const uint*)(base_ptr + (ulong(td0) << 5) + lane_in_g * 4u);
                            float sc0, bi0; load_planar_sb(meta_ptr, nt, td0, sc0, bi0);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            uint td1 = t1_base + g_idx;
                            uint dw1 = *(device const uint*)(base_ptr + (ulong(td1) << 5) + lane_in_g * 4u);
                            float sc1, bi1; load_planar_sb(meta_ptr, nt, td1, sc1, bi1);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            uint td2 = t2_base + g_idx;
                            uint dw2 = *(device const uint*)(base_ptr + (ulong(td2) << 5) + lane_in_g * 4u);
                            float sc2, bi2; load_planar_sb(meta_ptr, nt, td2, sc2, bi2);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            uint td3 = t3_base + g_idx;
                            uint dw3 = *(device const uint*)(base_ptr + (ulong(td3) << 5) + lane_in_g * 4u);
                            float sc3, bi3; load_planar_sb(meta_ptr, nt, td3, sc3, bi3);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0u) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
                    for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                        uint tr_base = nt_gu + (out_row + r) * groups;
                        float ds = 0.0f;
                        for (uint g = 0u; g < groups; g += 4u) {
                            uint g_idx = g + lane_grp;
                            if (g_idx < groups) {
                                uint td = tr_base + g_idx;
                                uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                                float sc, bi; load_planar_sb(meta_ptr, nt, td, sc, bi);
                                uint h_off = g_idx * 64u + lane_in_g * 8u;
                                float4 h0 = *(device const float4*)(h_ptr + h_off);
                                float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);
                                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                            }
                        }
                        ds = simd_sum(ds);
                        if (simd_lane == 0u) {
                            if (r == 0u) total0 += d.routingWeight * ds;
                            else if (r == 1u) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0u) {
                outVec[out_row] = total0;
                if (out_row + 1u < outDim) outVec[out_row + 1u] = total1;
                if (out_row + 2u < outDim) outVec[out_row + 2u] = total2;
                if (out_row + 3u < outDim) outVec[out_row + 3u] = total3;
            }
        }

        kernel void moe_per_slot_down_q4_planar(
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
            uint out_row = tg_id.x * 16u + simd_id * 4u;
            if (slot >= numSlots || out_row >= outDim) return;
            FusedSliceDesc d = descs[slot];
            uint groups = d.channelCount >> 6;
            uint nt_gu = 2u * d.channelCount * (outDim >> 6);
            uint nt = nt_gu + outDim * groups;
            device const uchar* base_ptr = slab + d.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            device const float* h_ptr = hidden + d.hiddenOffset;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            ulong dst_base = ulong(d.pad) * outDim + out_row;

            if (out_row + 3u < outDim) {
                uint t0_base = nt_gu + out_row * groups;
                uint t1_base = t0_base + groups;
                uint t2_base = t1_base + groups;
                uint t3_base = t2_base + groups;
                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);

                        uint td0 = t0_base + g_idx;
                        uint dw0 = *(device const uint*)(base_ptr + (ulong(td0) << 5) + lane_in_g * 4u);
                        float sc0, bi0; load_planar_sb(meta_ptr, nt, td0, sc0, bi0);
                        d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                            + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                        uint td1 = t1_base + g_idx;
                        uint dw1 = *(device const uint*)(base_ptr + (ulong(td1) << 5) + lane_in_g * 4u);
                        float sc1, bi1; load_planar_sb(meta_ptr, nt, td1, sc1, bi1);
                        d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                            + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                        uint td2 = t2_base + g_idx;
                        uint dw2 = *(device const uint*)(base_ptr + (ulong(td2) << 5) + lane_in_g * 4u);
                        float sc2, bi2; load_planar_sb(meta_ptr, nt, td2, sc2, bi2);
                        d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                            + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                        uint td3 = t3_base + g_idx;
                        uint dw3 = *(device const uint*)(base_ptr + (ulong(td3) << 5) + lane_in_g * 4u);
                        float sc3, bi3; load_planar_sb(meta_ptr, nt, td3, sc3, bi3);
                        d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                            + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                    }
                }
                d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                if (simd_lane == 0u) {
                    perSlotOut[dst_base]      = d0;
                    perSlotOut[dst_base + 1u] = d1;
                    perSlotOut[dst_base + 2u] = d2;
                    perSlotOut[dst_base + 3u] = d3;
                }
                return;
            }
            for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                uint tr_base = nt_gu + (out_row + r) * groups;
                float ds = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + lane_grp;
                    if (g_idx < groups) {
                        uint td = tr_base + g_idx;
                        uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                        float sc, bi; load_planar_sb(meta_ptr, nt, td, sc, bi);
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);
                        ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                            + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                    }
                }
                ds = simd_sum(ds);
                if (simd_lane == 0u) perSlotOut[dst_base + r] = ds;
            }
        }

        kernel void prefill_q4_gate_up_swiglu_planar(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              X          [[buffer(2)]],
            device float*                    hidden     [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillHit*         hits       [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint expert = tg_id.y;
            PrefillSliceDesc slice = slices[expert];
            uint row = tg_id.x * 4u + simd_id;
            if (row >= slice.channelCount) return;
            uint groups = K >> 6;
            uint nt_gu = 2u * slice.channelCount * groups;
            uint nt = nt_gu + K * (slice.channelCount >> 6);
            device const uchar* base_ptr = slab + slice.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            uint t_gate_base = (2u * row) * groups;
            uint t_up_base = t_gate_base + groups;
            uint begin = offsets[expert];
            uint end = offsets[expert + 1];

            for (uint hit_base = begin; hit_base < end; hit_base += 8u) {
                float4 acc_g0 = float4(0.0f), acc_g1 = float4(0.0f);
                float4 acc_u0 = float4(0.0f), acc_u1 = float4(0.0f);
                uint hcnt = min(8u, end - hit_base);
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7u;
                        uint x_off = g_idx * 64u + lane_in_g * 8u;
                        uint tg = t_gate_base + g_idx;
                        uint gw = *(device const uint*)(base_ptr + (ulong(tg) << 5) + lane_in_g * 4u);
                        float gsc, gbi; load_planar_sb(meta_ptr, nt, tg, gsc, gbi);
                        float4 gw0 = float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi;
                        float4 gw1 = float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi;
                        uint tu = t_up_base + g_idx;
                        uint uw = *(device const uint*)(base_ptr + (ulong(tu) << 5) + lane_in_g * 4u);
                        float usc, ubi; load_planar_sb(meta_ptr, nt, tu, usc, ubi);
                        float4 uw0 = float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi;
                        float4 uw1 = float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi;
                        for (uint j = 0u; j < min(4u, hcnt); ++j) {
                            uint token = hits[hit_base + j].tokenIndex;
                            device const float* x = X + ulong(token) * K + x_off;
                            float4 x0 = *(device const float4*)x;
                            float4 x1 = *(device const float4*)(x + 4u);
                            acc_g0[j] += dot(gw0, x0) + dot(gw1, x1);
                            acc_u0[j] += dot(uw0, x0) + dot(uw1, x1);
                        }
                        for (uint j = 4u; j < hcnt; ++j) {
                            uint token = hits[hit_base + j].tokenIndex;
                            device const float* x = X + ulong(token) * K + x_off;
                            float4 x0 = *(device const float4*)x;
                            float4 x1 = *(device const float4*)(x + 4u);
                            acc_g1[j - 4u] += dot(gw0, x0) + dot(gw1, x1);
                            acc_u1[j - 4u] += dot(uw0, x0) + dot(uw1, x1);
                        }
                    }
                }
                for (uint j = 0u; j < min(4u, hcnt); ++j) {
                    float sg = simd_sum(acc_g0[j]);
                    float su = simd_sum(acc_u0[j]);
                    if (simd_lane == 0u) {
                        PrefillHit hit = hits[hit_base + j];
                        hidden[hit.hiddenOffset + row] = silu_f(sg) * su;
                    }
                }
                for (uint j = 4u; j < hcnt; ++j) {
                    float sg = simd_sum(acc_g1[j - 4u]);
                    float su = simd_sum(acc_u1[j - 4u]);
                    if (simd_lane == 0u) {
                        PrefillHit hit = hits[hit_base + j];
                        hidden[hit.hiddenOffset + row] = silu_f(sg) * su;
                    }
                }
            }
        }

        kernel void prefill_q4_down_accum_planar(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              hidden     [[buffer(2)]],
            device float*                    out        [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillTokenRoute*  routes     [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id.x * 4u + simd_id;
            uint token = tg_id.y;
            if (out_row >= K) return;
            float total = 0.0f;
            for (uint route_index = offsets[token]; route_index < offsets[token + 1]; ++route_index) {
                PrefillTokenRoute route = routes[route_index];
                if (route.expertIndex == 0xFFFFFFFFu) continue;
                PrefillSliceDesc slice = slices[route.expertIndex];
                uint groups = slice.channelCount >> 6;
                uint nt_gu = 2u * slice.channelCount * (K >> 6);
                uint nt = nt_gu + K * groups;
                device const uchar* base_ptr = slab + slice.gateUpByteOffset;
                device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
                uint t_down_base = nt_gu + out_row * groups;
                device const float* h_ptr = hidden + route.hiddenOffset;
                float dot_s = 0.0f;
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7u;
                        uint td = t_down_base + g_idx;
                        uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                        float dsc, dbi; load_planar_sb(meta_ptr, nt, td, dsc, dbi);
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);
                        float4 w0 = float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * dsc + dbi;
                        dot_s += dot(w0, h0) + dot(w1, h1);
                    }
                }
                dot_s = simd_sum(dot_s);
                if (simd_lane == 0u) total += route.routingWeight * dot_s;
            }
            if (simd_lane == 0u) out[ulong(token) * K + out_row] = total;
        }

        kernel void prefill_q4_down_by_expert_planar(
            device const uchar*              slab       [[buffer(0)]],
            device const PrefillSliceDesc*   slices     [[buffer(1)]],
            device const float*              hidden     [[buffer(2)]],
            device float*                    hitOut     [[buffer(3)]],
            device const uint*               offsets    [[buffer(4)]],
            device const PrefillHit*         hits       [[buffer(5)]],
            constant uint&                   K          [[buffer(6)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint expert = tg_id.y;
            PrefillSliceDesc slice = slices[expert];
            uint out_row = tg_id.x * 4u + simd_id;
            if (out_row >= K) return;
            uint groups = slice.channelCount >> 6;
            uint nt_gu = 2u * slice.channelCount * (K >> 6);
            uint nt = nt_gu + K * groups;
            device const uchar* base_ptr = slab + slice.gateUpByteOffset;
            device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
            uint t_down_base = nt_gu + out_row * groups;
            uint begin = offsets[expert];
            uint end = offsets[expert + 1];

            for (uint hit_base = begin; hit_base < end; hit_base += 8u) {
                float4 acc0 = float4(0.0f), acc1 = float4(0.0f);
                uint hcnt = min(8u, end - hit_base);
                for (uint g = 0u; g < groups; g += 4u) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7u;
                        uint td = t_down_base + g_idx;
                        uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                        float dsc, dbi; load_planar_sb(meta_ptr, nt, td, dsc, dbi);
                        float4 w0 = float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * dsc + dbi;
                        uint h_off = g_idx * 64u + lane_in_g * 8u;
                        for (uint j = 0u; j < min(4u, hcnt); ++j) {
                            device const float* hp = hidden + hits[hit_base + j].hiddenOffset + h_off;
                            acc0[j] += dot(w0, *(device const float4*)hp) + dot(w1, *(device const float4*)(hp + 4u));
                        }
                        for (uint j = 4u; j < hcnt; ++j) {
                            device const float* hp = hidden + hits[hit_base + j].hiddenOffset + h_off;
                            acc1[j - 4u] += dot(w0, *(device const float4*)hp) + dot(w1, *(device const float4*)(hp + 4u));
                        }
                    }
                }
                for (uint j = 0u; j < min(4u, hcnt); ++j) {
                    float s = simd_sum(acc0[j]);
                    if (simd_lane == 0u) {
                        hitOut[ulong(hits[hit_base + j].pad) * K + out_row] = s;
                    }
                }
                for (uint j = 4u; j < hcnt; ++j) {
                    float s = simd_sum(acc1[j - 4u]);
                    if (simd_lane == 0u) {
                        hitOut[ulong(hits[hit_base + j].pad) * K + out_row] = s;
                    }
                }
            }
        }

        // Group-64 inline Q2 MoE kernels (20 B / 64 weights: 16 B packed 2-bit quants + 2 B BF16 scale + 2 B BF16 bias).
        // 1.80x smaller than Q4 (36 B -> 20 B) for Plan V4 NVMe & cache capacity scaling.
        kernel void moe_fused10_gate_up_swiglu_q2(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row = tg_id.x * 4 + simd_id;
            if (row >= d.channelCount) return;

            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 20ul;
            device const uchar* gate_base = slab + d.gateUpByteOffset + ulong(row) * 2ul * row_bytes;
            device const uchar* up_base   = gate_base + row_bytes;

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint g = 0; g < groups; g += 4) {
                uint g_idx = g + (simd_lane >> 3);
                if (g_idx < groups) {
                    uint lane_in_g = simd_lane & 7;
                    uint x_off = g_idx * 64 + lane_in_g * 8;
                    float4 x0 = *(device const float4*)(X + x_off);
                    float4 x1 = *(device const float4*)(X + x_off + 4);

                    device const uchar* gt = gate_base + ulong(g_idx) * 20ul;
                    ushort gw = *(device const ushort*)(gt + lane_in_g * 2);
                    float gsc = bf16_to_float(*(device const ushort*)(gt + 16));
                    float gbi = bf16_to_float(*(device const ushort*)(gt + 18));
                    float4 gw0 = float4(float(gw & 3u), float((gw >> 2) & 3u), float((gw >> 4) & 3u), float((gw >> 6) & 3u)) * gsc + gbi;
                    float4 gw1 = float4(float((gw >> 8) & 3u), float((gw >> 10) & 3u), float((gw >> 12) & 3u), float((gw >> 14) & 3u)) * gsc + gbi;
                    acc_g += dot(gw0, x0) + dot(gw1, x1);

                    device const uchar* ut = up_base + ulong(g_idx) * 20ul;
                    ushort uw = *(device const ushort*)(ut + lane_in_g * 2);
                    float usc = bf16_to_float(*(device const ushort*)(ut + 16));
                    float ubi = bf16_to_float(*(device const ushort*)(ut + 18));
                    float4 uw0 = float4(float(uw & 3u), float((uw >> 2) & 3u), float((uw >> 4) & 3u), float((uw >> 6) & 3u)) * usc + ubi;
                    float4 uw1 = float4(float((uw >> 8) & 3u), float((uw >> 10) & 3u), float((uw >> 12) & 3u), float((uw >> 14) & 3u)) * usc + ubi;
                    acc_u += dot(uw0, x0) + dot(uw1, x1);
                }
            }
            acc_g = simd_sum(acc_g);
            acc_u = simd_sum(acc_u);
            if (simd_lane == 0) {
                hidden[d.hiddenOffset + row] = silu_f(acc_g) * acc_u;
            }
        }

        kernel void moe_fused10_down_accum_q2(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id * 4 + simd_id;
            if (out_row >= outDim) return;

            float total = 0.0f;
            for (uint slot = 0; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 20ul;
                device const uchar* row_ptr = slab + d.downByteOffset + ulong(out_row) * row_bytes;
                device const float* h_ptr = hidden + d.hiddenOffset;

                float dot_s = 0.0f;
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7;
                        device const uchar* dt = row_ptr + ulong(g_idx) * 20ul;
                        ushort dw = *(device const ushort*)(dt + lane_in_g * 2);
                        float dsc = bf16_to_float(*(device const ushort*)(dt + 16));
                        float dbi = bf16_to_float(*(device const ushort*)(dt + 18));
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4);
                        float4 w0 = float4(float(dw & 3u), float((dw >> 2) & 3u), float((dw >> 4) & 3u), float((dw >> 6) & 3u)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 8) & 3u), float((dw >> 10) & 3u), float((dw >> 12) & 3u), float((dw >> 14) & 3u)) * dsc + dbi;
                        dot_s += dot(w0, h0) + dot(w1, h1);
                    }
                }
                dot_s = simd_sum(dot_s);
                if (simd_lane == 0) {
                    total += d.routingWeight * dot_s;
                }
            }
            if (simd_lane == 0) {
                outVec[out_row] = total;
            }
        }

        // Group-64 inline Q3 MoE kernels (28 B / 64 weights: 24 B packed 3-bit quants + 2 B BF16 scale + 2 B BF16 bias).
        // 8 quantization levels (0..7): avoids Q2 FP16 SwiGLU overflow while cutting expert size 1.29x vs Q4.
        kernel void moe_fused10_gate_up_swiglu_q3(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          X        [[buffer(2)]],
            device float*                hidden   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               K        [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint slot = tg_id.y;
            if (slot >= numSlots) return;
            FusedSliceDesc d = descs[slot];
            uint row = tg_id.x * 4 + simd_id;
            if (row >= d.channelCount) return;

            uint groups = K >> 6;
            ulong row_bytes = ulong(groups) * 28ul;
            device const uchar* gate_base = slab + d.gateUpByteOffset + ulong(row) * 2ul * row_bytes;
            device const uchar* up_base   = gate_base + row_bytes;

            float acc_g = 0.0f;
            float acc_u = 0.0f;
            for (uint g = 0; g < groups; g += 4) {
                uint g_idx = g + (simd_lane >> 3);
                if (g_idx < groups) {
                    uint lane_in_g = simd_lane & 7;
                    uint x_off = g_idx * 64 + lane_in_g * 8;
                    float4 x0 = *(device const float4*)(X + x_off);
                    float4 x1 = *(device const float4*)(X + x_off + 4);

                    device const uchar* gt = gate_base + ulong(g_idx) * 28ul;
                    uint boff = lane_in_g * 3;
                    uint gw = uint(gt[boff]) | (uint(gt[boff + 1]) << 8) | (uint(gt[boff + 2]) << 16);
                    float gsc = bf16_to_float(*(device const ushort*)(gt + 24));
                    float gbi = bf16_to_float(*(device const ushort*)(gt + 26));
                    float4 gw0 = float4(float(gw & 7u), float((gw >> 3) & 7u), float((gw >> 6) & 7u), float((gw >> 9) & 7u)) * gsc + gbi;
                    float4 gw1 = float4(float((gw >> 12) & 7u), float((gw >> 15) & 7u), float((gw >> 18) & 7u), float((gw >> 21) & 7u)) * gsc + gbi;
                    acc_g += dot(gw0, x0) + dot(gw1, x1);

                    device const uchar* ut = up_base + ulong(g_idx) * 28ul;
                    uint uw = uint(ut[boff]) | (uint(ut[boff + 1]) << 8) | (uint(ut[boff + 2]) << 16);
                    float usc = bf16_to_float(*(device const ushort*)(ut + 24));
                    float ubi = bf16_to_float(*(device const ushort*)(ut + 26));
                    float4 uw0 = float4(float(uw & 7u), float((uw >> 3) & 7u), float((uw >> 6) & 7u), float((uw >> 9) & 7u)) * usc + ubi;
                    float4 uw1 = float4(float((uw >> 12) & 7u), float((uw >> 15) & 7u), float((uw >> 18) & 7u), float((uw >> 21) & 7u)) * usc + ubi;
                    acc_u += dot(uw0, x0) + dot(uw1, x1);
                }
            }
            acc_g = simd_sum(acc_g);
            acc_u = simd_sum(acc_u);
            if (simd_lane == 0) {
                hidden[d.hiddenOffset + row] = silu_f(acc_g) * acc_u;
            }
        }

        kernel void moe_fused10_down_accum_q3(
            device const uchar*          slab     [[buffer(0)]],
            device const FusedSliceDesc* descs    [[buffer(1)]],
            device const float*          hidden   [[buffer(2)]],
            device float*                outVec   [[buffer(3)]],
            constant uint&               numSlots [[buffer(4)]],
            constant uint&               outDim   [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint out_row = tg_id * 4 + simd_id;
            if (out_row >= outDim) return;

            float total = 0.0f;
            for (uint slot = 0; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 28ul;
                device const uchar* row_ptr = slab + d.downByteOffset + ulong(out_row) * row_bytes;
                device const float* h_ptr = hidden + d.hiddenOffset;

                float dot_s = 0.0f;
                for (uint g = 0; g < groups; g += 4) {
                    uint g_idx = g + (simd_lane >> 3);
                    if (g_idx < groups) {
                        uint lane_in_g = simd_lane & 7;
                        device const uchar* dt = row_ptr + ulong(g_idx) * 28ul;
                        uint boff = lane_in_g * 3;
                        uint dw = uint(dt[boff]) | (uint(dt[boff + 1]) << 8) | (uint(dt[boff + 2]) << 16);
                        float dsc = bf16_to_float(*(device const ushort*)(dt + 24));
                        float dbi = bf16_to_float(*(device const ushort*)(dt + 26));
                        uint h_off = g_idx * 64 + lane_in_g * 8;
                        float4 h0 = *(device const float4*)(h_ptr + h_off);
                        float4 h1 = *(device const float4*)(h_ptr + h_off + 4);
                        float4 w0 = float4(float(dw & 7u), float((dw >> 3) & 7u), float((dw >> 6) & 7u), float((dw >> 9) & 7u)) * dsc + dbi;
                        float4 w1 = float4(float((dw >> 12) & 7u), float((dw >> 15) & 7u), float((dw >> 18) & 7u), float((dw >> 21) & 7u)) * dsc + dbi;
                        dot_s += dot(w0, h0) + dot(w1, h1);
                    }
                }
                dot_s = simd_sum(dot_s);
                if (simd_lane == 0) {
                    total += d.routingWeight * dot_s;
                }
            }
            if (simd_lane == 0) {
                outVec[out_row] = total;
            }
        }

        // -------------------------------------------------------------------------
        // M2-3: GDN Per-Head Gated RMSNorm (STRICTLY per V-head Dv=128, ZERO cross-node comm!)
        // -------------------------------------------------------------------------
        kernel void gdn_gated_norm(
            device const float*  y      [[buffer(0)]], // [Hv * Dv]
            device const float*  z      [[buffer(1)]], // [Hv * Dv]
            device const ushort* weight [[buffer(2)]], // BF16 [Dv]
            device float*        out    [[buffer(3)]], // [Hv * Dv]
            constant uint&       Hv     [[buffer(4)]],
            constant uint&       Dv     [[buffer(5)]],
            constant float&      eps    [[buffer(6)]],
            constant uint&       roundGateToFP16 [[buffer(7)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            if (tg_id >= Hv) return;
            threadgroup float partial[4];
            uint base = tg_id * Dv;

            float sumsq = 0.0f;
            for (uint i = tid; i < Dv; i += 128) {
                float v = y[base + i];
                sumsq = fma(v, v, sumsq);
            }
            sumsq = simd_sum(sumsq);
            if (simd_lane == 0) partial[simd_id] = sumsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (tid == 0) {
                partial[0] = partial[0] + partial[1] + partial[2] + partial[3];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            float inv_rms = rsqrt(partial[0] / float(Dv) + eps);
            for (uint i = tid; i < Dv; i += 128) {
                float normed = y[base + i] * inv_rms * bf16_to_float(weight[i]);
                float gate = roundGateToFP16 ? float(half(z[base + i])) : z[base + i];
                out[base + i] = normed * sigmoid_f(gate);
            }
        }

        // -------------------------------------------------------------------------
        // M2-3: Hyper-Connection Grouped RMSNorm (HC=4 streams of width D=2560) & Write Inject
        // -------------------------------------------------------------------------
        kernel void hc_grouped_rms_norm(
            device const float*  wide   [[buffer(0)]], // [HC * D]
            device const ushort* gamma  [[buffer(1)]], // BF16 [HC * D]
            device float*        out    [[buffer(2)]], // [HC * D]
            constant uint&       D      [[buffer(3)]],
            constant float&      eps    [[buffer(4)]],
            constant uint&       roundToFP16 [[buffer(5)]],
            uint stream_id [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup float partial[8];
            uint base = stream_id * D;
            float sumsq = 0.0f;
            for (uint i = tid; i < D; i += 256) {
                float v = wide[base + i];
                sumsq = fma(v, v, sumsq);
            }
            sumsq = simd_sum(sumsq);
            if (simd_lane == 0) partial[simd_id] = sumsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float s = 0.0f;
                for (uint k = 0; k < 8; ++k) s += partial[k];
                partial[0] = s;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv_rms = rsqrt(partial[0] / float(D) + eps);
            for (uint i = tid; i < D; i += 256) {
                float value = wide[base + i] * inv_rms * bf16_to_float(gamma[base + i]);
                out[base + i] = roundToFP16 ? float(half(value)) : value;
            }
        }

        // Fused hc_write_inject_logits + hc_grouped_rms_norm (D == 2560, 4 streams = 4 TGs of 256 threads):
        // updates wide[base + i] in-place AND keeps w in registers to compute RMSNorm with 0.0-ULP exactness,
        // eliminating 96 dispatches + 96 barriers + 7.68 MB/tok global round-trips!
        kernel void hc_write_inject_and_rms_norm(
            device float*        wide        [[buffer(0)]], // [S * D] in-place
            device const float*  blockOut    [[buffer(1)]], // [D]
            device const float*  logits      [[buffer(2)]], // [S]
            device const ushort* gamma       [[buffer(3)]], // BF16 [S * D]
            device float*        out         [[buffer(4)]], // [S * D]
            constant uint&       D           [[buffer(5)]],
            constant uint&       streams     [[buffer(6)]],
            constant float&      eps         [[buffer(7)]],
            constant uint&       roundToFP16 [[buffer(8)]],
            uint stream_id [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            if (stream_id >= streams) return;
            threadgroup float partial[8];
            uint base = stream_id * D;
            float v_logit = float(half(logits[stream_id])) / float(streams);
            float inj = float(half(2.0f / (1.0f + exp(-v_logit))));

            float sumsq = 0.0f;
            if (D == 2560u) {
                float w_reg[10];
                for (uint step = 0u; step < 10u; ++step) {
                    uint i = tid + step * 256u;
                    float w = float(half(fma(blockOut[i], inj, wide[base + i])));
                    wide[base + i] = w;
                    w_reg[step] = w;
                    sumsq = fma(w, w, sumsq);
                }
                sumsq = simd_sum(sumsq);
                if (simd_lane == 0u) partial[simd_id] = sumsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float s = 0.0f;
                    for (uint k = 0u; k < 8u; ++k) s += partial[k];
                    partial[0] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_rms = rsqrt(partial[0] / float(D) + eps);
                for (uint step = 0u; step < 10u; ++step) {
                    uint i = tid + step * 256u;
                    float value = w_reg[step] * inv_rms * bf16_to_float(gamma[base + i]);
                    out[base + i] = roundToFP16 ? float(half(value)) : value;
                }
            } else {
                for (uint i = tid; i < D; i += 256u) {
                    float w = float(half(fma(blockOut[i], inj, wide[base + i])));
                    wide[base + i] = w;
                    sumsq = fma(w, w, sumsq);
                }
                sumsq = simd_sum(sumsq);
                if (simd_lane == 0u) partial[simd_id] = sumsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float s = 0.0f;
                    for (uint k = 0u; k < 8u; ++k) s += partial[k];
                    partial[0] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_rms = rsqrt(partial[0] / float(D) + eps);
                for (uint i = tid; i < D; i += 256u) {
                    float value = wide[base + i] * inv_rms * bf16_to_float(gamma[base + i]);
                    out[base + i] = roundToFP16 ? float(half(value)) : value;
                }
            }
        }

        kernel void hc_write_inject(
            device float*       wide     [[buffer(0)]], // [HC * D] in-place
            device const float* blockOut [[buffer(1)]], // [D]
            device const float* inject   [[buffer(2)]], // [HC] already 2*sigmoid(...)
            constant uint&      D        [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            uint stream = gid / D;
            uint col = gid % D;
            if (stream < 4) {
                wide[gid] = fma(blockOut[col], inject[stream], wide[gid]);
            }
        }

        // -------------------------------------------------------------------------
        // M2-3: GDN Depthwise Causal Conv1d (kernel_size = 4, SiLU)
        // state layout: [channels, 3] (oldest -> newest prior inputs)
        // weight layout: BF16 [channels, 4] (w0, w1, w2, w3 where w3 multiplies x_t)
        // -------------------------------------------------------------------------
        kernel void gdn_conv_decode(
            device const float*  x        [[buffer(0)]], // [channels]
            device float*        state    [[buffer(1)]], // [channels * 3] in-place
            device const ushort* weight   [[buffer(2)]], // BF16 [channels * 4]
            device float*        out      [[buffer(3)]], // [channels]
            constant uint&       channels [[buffer(4)]],
            constant uint&       roundToFP16 [[buffer(5)]],
            uint c [[thread_position_in_grid]]
        ) {
            if (c >= channels) return;
            uint s_base = c * 3;
            uint w_base = c * 4;
            float s0 = state[s_base + 0];
            float s1 = state[s_base + 1];
            float s2 = state[s_base + 2];
            float xt = roundToFP16 ? float(half(x[c])) : x[c];
            float acc = s0 * bf16_to_float(weight[w_base + 0])
                      + s1 * bf16_to_float(weight[w_base + 1])
                      + s2 * bf16_to_float(weight[w_base + 2])
                      + xt * bf16_to_float(weight[w_base + 3]);
            state[s_base + 0] = s1;
            state[s_base + 1] = s2;
            state[s_base + 2] = xt;
            float activated = silu_f(acc);
            out[c] = roundToFP16 ? float(half(activated)) : activated;
        }

        // -------------------------------------------------------------------------
        // M2-3: GDN Per-Head Recurrent Delta Rule Decode (Dk=128, Dv=128)
        // state layout: [H_local, Dk, Dv] FP32
        // 1 thread per (head, j in 0..<Dv)
        // -------------------------------------------------------------------------
        kernel void gdn_delta_decode(
            device const float* q      [[buffer(0)]], // [H_local, Dk]
            device const float* k      [[buffer(1)]], // [H_local, Dk]
            device const float* v      [[buffer(2)]], // [H_local, Dv]
            device const float* decay  [[buffer(3)]], // [H_local] exp(g)
            device const float* beta   [[buffer(4)]], // [H_local] sigmoid(b)
            device float*       state  [[buffer(5)]], // [H_local, Dk, Dv] in-place
            device float*       y      [[buffer(6)]], // [H_local, Dv]
            constant uint&      H      [[buffer(7)]],
            constant uint&      Dk     [[buffer(8)]],
            constant uint&      Dv     [[buffer(9)]],
            constant uint&      qkRep  [[buffer(10)]],
            uint2 gid [[thread_position_in_grid]],
            uint  tid [[thread_index_in_threadgroup]]
        ) {
            uint j = gid.x;
            uint h = gid.y;
            if (h >= H) return;

            // 12 KiB threadgroup SRAM + 32 register floats + SIMD broadcast (0 barriers, 0 register spills on M2 AGX!).
            threadgroup float s_lo[96 * 32];
            float s_hi[32];

            uint qk_base = (h / qkRep) * Dk;
            float k_r0 = k[qk_base + tid];
            float k_r1 = k[qk_base + 32 + tid];
            float k_r2 = k[qk_base + 64 + tid];
            float k_r3 = k[qk_base + 96 + tid];
            float q_r0 = q[qk_base + tid];
            float q_r1 = q[qk_base + 32 + tid];
            float q_r2 = q[qk_base + 64 + tid];
            float q_r3 = q[qk_base + 96 + tid];
            if (j >= Dv) return;

            float g = decay[h];
            float b = beta[h];
            uint s_base = (h * Dk) * Dv + j;

            float pred = 0.0f;
            for (ushort l = 0; l < 32; ++l) {
                float kv = simd_broadcast(k_r0, l);
                float sg = state[s_base + uint(l) * Dv] * g;
                s_lo[uint(l) * 32 + tid] = sg;
                pred = fma(sg, kv, pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 32u + uint(l);
                float kv = simd_broadcast(k_r1, l);
                float sg = state[s_base + i * Dv] * g;
                s_lo[i * 32 + tid] = sg;
                pred = fma(sg, kv, pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 64u + uint(l);
                float kv = simd_broadcast(k_r2, l);
                float sg = state[s_base + i * Dv] * g;
                s_lo[i * 32 + tid] = sg;
                pred = fma(sg, kv, pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 96u + uint(l);
                float kv = simd_broadcast(k_r3, l);
                float sg = state[s_base + i * Dv] * g;
                s_hi[l] = sg;
                pred = fma(sg, kv, pred);
            }

            float delta = (v[h * Dv + j] - pred) * b;
            float out_j = 0.0f;
            for (ushort l = 0; l < 32; ++l) {
                uint idx = s_base + uint(l) * Dv;
                float s_ij = fma(simd_broadcast(k_r0, l), delta, s_lo[uint(l) * 32 + tid]);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r0, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 32u + uint(l);
                uint idx = s_base + i * Dv;
                float s_ij = fma(simd_broadcast(k_r1, l), delta, s_lo[i * 32 + tid]);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r1, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 64u + uint(l);
                uint idx = s_base + i * Dv;
                float s_ij = fma(simd_broadcast(k_r2, l), delta, s_lo[i * 32 + tid]);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r2, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint i = 96u + uint(l);
                uint idx = s_base + i * Dv;
                float s_ij = fma(simd_broadcast(k_r3, l), delta, s_hi[l]);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r3, l), out_j);
            }
            y[h * Dv + j] = out_j;
        }

        // Zero-SRAM full-occupancy GDN Recurrent Delta Rule Decode (0 bytes SRAM, 0 register arrays = 100% M2 warp occupancy;
        // 512 KiB state stays hot in M2 GPU L2/SLC between Pass 1 and Pass 2 with 0.0-ULP bit-for-bit identical arithmetic).
        kernel void gdn_delta_decode_nosram(
            device const float* q      [[buffer(0)]],
            device const float* k      [[buffer(1)]],
            device const float* v      [[buffer(2)]],
            device const float* decay  [[buffer(3)]],
            device const float* beta   [[buffer(4)]],
            device float*       state  [[buffer(5)]],
            device float*       y      [[buffer(6)]],
            constant uint&      H      [[buffer(7)]],
            constant uint&      Dk     [[buffer(8)]],
            constant uint&      Dv     [[buffer(9)]],
            constant uint&      qkRep  [[buffer(10)]],
            uint2 gid [[thread_position_in_grid]],
            uint  tid [[thread_index_in_threadgroup]]
        ) {
            uint j = gid.x;
            uint h = gid.y;
            if (h >= H) return;

            uint qk_base = (h / qkRep) * Dk;
            float k_r0 = k[qk_base + tid];
            float k_r1 = k[qk_base + 32u + tid];
            float k_r2 = k[qk_base + 64u + tid];
            float k_r3 = k[qk_base + 96u + tid];
            float q_r0 = q[qk_base + tid];
            float q_r1 = q[qk_base + 32u + tid];
            float q_r2 = q[qk_base + 64u + tid];
            float q_r3 = q[qk_base + 96u + tid];
            if (j >= Dv) return;

            float g = decay[h];
            float b = beta[h];
            uint s_base = (h * Dk) * Dv + j;

            float pred = 0.0f;
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(state[s_base + uint(l) * Dv] * g, simd_broadcast(k_r0, l), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(state[s_base + (32u + uint(l)) * Dv] * g, simd_broadcast(k_r1, l), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(state[s_base + (64u + uint(l)) * Dv] * g, simd_broadcast(k_r2, l), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(state[s_base + (96u + uint(l)) * Dv] * g, simd_broadcast(k_r3, l), pred);
            }

            float delta = (v[h * Dv + j] - pred) * b;
            float out_j = 0.0f;
            for (ushort l = 0; l < 32; ++l) {
                uint idx = s_base + uint(l) * Dv;
                float s_ij = fma(simd_broadcast(k_r0, l), delta, state[idx] * g);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r0, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = s_base + (32u + uint(l)) * Dv;
                float s_ij = fma(simd_broadcast(k_r1, l), delta, state[idx] * g);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r1, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = s_base + (64u + uint(l)) * Dv;
                float s_ij = fma(simd_broadcast(k_r2, l), delta, state[idx] * g);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r2, l), out_j);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = s_base + (96u + uint(l)) * Dv;
                float s_ij = fma(simd_broadcast(k_r3, l), delta, state[idx] * g);
                state[idx] = s_ij;
                out_j = fma(s_ij, simd_broadcast(q_r3, l), out_j);
            }
            y[h * Dv + j] = out_j;
        }

        // Zero-SRAM, float4-vectorized GDN Recurrent Delta Rule Decode (Dk == 128, Dv == 128):
        // 1 simdgroup (32 threads) processes an entire 128x128 head via 16-byte coalesced float4 loads/stores,
        // 4 heads per 128-thread TG (3 TGs total on M2, 0 bytes SRAM, 0 barriers, 4x fewer simd_broadcasts,
        // 100% warp occupancy, and 0.0-ULP bit-for-bit identical arithmetic!).
        kernel void gdn_delta_decode_vec4(
            device const float* q      [[buffer(0)]],
            device const float* k      [[buffer(1)]],
            device const float* v      [[buffer(2)]],
            device const float* decay  [[buffer(3)]],
            device const float* beta   [[buffer(4)]],
            device float*       state  [[buffer(5)]],
            device float*       y      [[buffer(6)]],
            constant uint&      H      [[buffer(7)]],
            constant uint&      qkRep  [[buffer(8)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]]
        ) {
            uint h = tgid * 4u + simd_id;
            if (h >= H) return;

            uint qk_base = (h / qkRep) * 128u;
            float k_r0 = k[qk_base + simd_lane];
            float k_r1 = k[qk_base + 32u + simd_lane];
            float k_r2 = k[qk_base + 64u + simd_lane];
            float k_r3 = k[qk_base + 96u + simd_lane];
            float q_r0 = q[qk_base + simd_lane];
            float q_r1 = q[qk_base + 32u + simd_lane];
            float q_r2 = q[qk_base + 64u + simd_lane];
            float q_r3 = q[qk_base + 96u + simd_lane];

            float g = decay[h];
            float b = beta[h];
            device float4* s4 = (device float4*)(state + h * 16384u) + simd_lane;

            float4 pred = float4(0.0f);
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(s4[uint(l) * 32u] * g, float4(simd_broadcast(k_r0, l)), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(s4[(32u + uint(l)) * 32u] * g, float4(simd_broadcast(k_r1, l)), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(s4[(64u + uint(l)) * 32u] * g, float4(simd_broadcast(k_r2, l)), pred);
            }
            for (ushort l = 0; l < 32; ++l) {
                pred = fma(s4[(96u + uint(l)) * 32u] * g, float4(simd_broadcast(k_r3, l)), pred);
            }

            float4 v4 = *((device const float4*)(v + h * 128u) + simd_lane);
            float4 delta = (v4 - pred) * b;
            float4 out4 = float4(0.0f);
            for (ushort l = 0; l < 32; ++l) {
                uint idx = uint(l) * 32u;
                float4 s_ij = fma(float4(simd_broadcast(k_r0, l)), delta, s4[idx] * g);
                s4[idx] = s_ij;
                out4 = fma(s_ij, float4(simd_broadcast(q_r0, l)), out4);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = (32u + uint(l)) * 32u;
                float4 s_ij = fma(float4(simd_broadcast(k_r1, l)), delta, s4[idx] * g);
                s4[idx] = s_ij;
                out4 = fma(s_ij, float4(simd_broadcast(q_r1, l)), out4);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = (64u + uint(l)) * 32u;
                float4 s_ij = fma(float4(simd_broadcast(k_r2, l)), delta, s4[idx] * g);
                s4[idx] = s_ij;
                out4 = fma(s_ij, float4(simd_broadcast(q_r2, l)), out4);
            }
            for (ushort l = 0; l < 32; ++l) {
                uint idx = (96u + uint(l)) * 32u;
                float4 s_ij = fma(float4(simd_broadcast(k_r3, l)), delta, s4[idx] * g);
                s4[idx] = s_ij;
                out4 = fma(s_ij, float4(simd_broadcast(q_r3, l)), out4);
            }
            *((device float4*)(y + h * 128u) + simd_lane) = out4;
        }

        // Fused GDN Conv1d + Q/K RMSNorm + Decay/Beta (Dk == 128, 128 threads/TG, 512 B SRAM, 0.0-ULP exact!).
        kernel void gdn_conv_and_prep_decode(
            device const float*  x        [[buffer(0)]],
            device float*        state    [[buffer(1)]],
            device const ushort* weight   [[buffer(2)]],
            device float*        convOut  [[buffer(3)]],
            device const float*  a        [[buffer(4)]],
            device const float*  b        [[buffer(5)]],
            device const ushort* aLog     [[buffer(6)]],
            device const ushort* dtBias   [[buffer(7)]],
            device float*        decay    [[buffer(8)]],
            device float*        beta     [[buffer(9)]],
            constant uint&       channels [[buffer(10)]],
            constant uint&       kHeads   [[buffer(11)]],
            constant uint&       vHeads   [[buffer(12)]],
            uint tg_id [[threadgroup_position_in_grid]],
            uint tid   [[thread_index_in_threadgroup]]
        ) {
            threadgroup float s_qk[128];
            threadgroup float s_scale;
            uint c = tg_id * 128u + tid;
            float v = 0.0f;
            if (c < channels) {
                uint s_base = c * 3u;
                uint w_base = c * 4u;
                float s0 = state[s_base + 0u];
                float s1 = state[s_base + 1u];
                float s2 = state[s_base + 2u];
                float xt = float(half(x[c]));
                float acc = s0 * bf16_to_float(weight[w_base + 0u])
                          + s1 * bf16_to_float(weight[w_base + 1u])
                          + s2 * bf16_to_float(weight[w_base + 2u])
                          + xt * bf16_to_float(weight[w_base + 3u]);
                state[s_base + 0u] = s1;
                state[s_base + 1u] = s2;
                state[s_base + 2u] = xt;
                v = float(half(silu_f(acc)));
            }
            if (tg_id < 2u * kHeads) {
                s_qk[tid] = v;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float sum = 0.0f;
                    for (uint d = 0u; d < 128u; ++d) {
                        float val = float(half(s_qk[d]));
                        sum = fma(val, val, sum);
                    }
                    bool isQ = (tg_id < kHeads);
                    float rms = rsqrt(sum / 128.0f + 1e-6f);
                    float scale = isQ ? (1.0f / 128.0f) : rsqrt(128.0f);
                    s_scale = rms * scale;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (c < channels) {
                    convOut[c] = float(half(v * s_scale));
                }
            } else {
                if (c < channels) {
                    convOut[c] = v;
                }
                if (tg_id == 2u * kHeads && tid < vHeads) {
                    float av = float(half(a[tid]));
                    float bv = float(half(b[tid]));
                    float xv = av + bf16_to_float(dtBias[tid]);
                    float sp = xv > 20.0f ? xv : precise::log(1.0f + precise::exp(xv));
                    decay[tid] = precise::exp(-precise::exp(bf16_to_float(aLog[tid])) * sp);
                    beta[tid] = 1.0f / (1.0f + precise::exp(-bv));
                }
            }
        }

        // Weighted per-head Q/K RMSNorm, NeoX half rotation, and affine unsigned KV8.
        kernel void qsa_norm_rope_and_kv8_write(
            device float*       queryGate [[buffer(0)]], // [Hq, 2, headDim], query in-place
            device float*       k         [[buffer(1)]], // [Hkv, headDim], in-place
            device const float* v         [[buffer(2)]], // [Hkv, headDim]
            device const ushort* qNorm    [[buffer(3)]], // BF16 [headDim]
            device const ushort* kNorm    [[buffer(4)]], // BF16 [headDim]
            device uchar*       kCache    [[buffer(5)]], // [maxSeq, Hkv, headDim]
            device half*        kScales   [[buffer(6)]], // [maxSeq, Hkv, ceil(headDim/64)]
            device half*        kBiases   [[buffer(7)]],
            device uchar*       vCache    [[buffer(8)]],
            device half*        vScales   [[buffer(9)]],
            device half*        vBiases   [[buffer(10)]],
            constant uint&      Hq        [[buffer(11)]],
            constant uint&      Hkv       [[buffer(12)]],
            constant uint&      headDim   [[buffer(13)]],
            constant uint&      rotaryDim [[buffer(14)]],
            constant uint&      pos       [[buffer(15)]],
            constant float&     ropeTheta [[buffer(16)]],
            constant float&     eps       [[buffer(17)]],
            uint head [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint simd [[simdgroup_index_in_threadgroup]]
        ) {
            if (head >= Hq + Hkv) return;
            bool isQ = head < Hq;
            uint localHead = isQ ? head : head - Hq;
            uint base = localHead * headDim * (isQ ? 2u : 1u);
            device float* data = isQ ? queryGate : k;
            device const ushort* norm = isQ ? qNorm : kNorm;
            threadgroup float partial[8];
            float sumsq = 0.0f;
            for (uint d = tid; d < headDim; d += 256) {
                float value = data[base + d];
                sumsq = fma(value, value, sumsq);
            }
            sumsq = simd_sum(sumsq);
            if (lane == 0) partial[simd] = sumsq;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float total = 0.0f;
                for (uint s = 0; s < 8; ++s) total += partial[s];
                partial[0] = rsqrt(total / float(headDim) + eps);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float inv = partial[0];
            for (uint d = tid; d < headDim; d += 256) {
                data[base + d] = data[base + d] * inv * bf16_to_float(norm[d]);
            }
            threadgroup_barrier(mem_flags::mem_device);
            uint halfRot = rotaryDim >> 1;
            for (uint pair = tid; pair < halfRot; pair += 256) {
                float angle = float(pos) * pow(ropeTheta, -float(2 * pair) / float(rotaryDim));
                float c = cos(angle), s = sin(angle);
                float lower = data[base + pair];
                float upper = data[base + halfRot + pair];
                data[base + pair] = lower * c - upper * s;
                data[base + halfRot + pair] = lower * s + upper * c;
            }
            if (isQ) return;
            threadgroup_barrier(mem_flags::mem_device);

            uint groups = (headDim + 63u) >> 6;
            if (simd < groups) {
                uint group = simd;
                uint i0 = group * 64u + lane;
                uint i1 = i0 + 32u;
                float kv0 = (i0 < headDim) ? k[base + i0] : INFINITY;
                float kv1 = (i1 < headDim) ? k[base + i1] : INFINITY;
                float vv0 = (i0 < headDim) ? v[base + i0] : INFINITY;
                float vv1 = (i1 < headDim) ? v[base + i1] : INFINITY;
                float kLo = simd_min(min(kv0, kv1));
                float kHi = simd_max(max((i0 < headDim) ? kv0 : -INFINITY, (i1 < headDim) ? kv1 : -INFINITY));
                float vLo = simd_min(min(vv0, vv1));
                float vHi = simd_max(max((i0 < headDim) ? vv0 : -INFINITY, (i1 < headDim) ? vv1 : -INFINITY));
                float ks = float(half(kHi > kLo ? (kHi - kLo) / 255.0f : 0.0f));
                float kb = float(half(kLo));
                float vs = float(half(vHi > vLo ? (vHi - vLo) / 255.0f : 0.0f));
                float vb = float(half(vLo));
                if (lane == 0u) {
                    uint affineIndex = (pos * Hkv + localHead) * groups + group;
                    kScales[affineIndex] = half(ks); kBiases[affineIndex] = half(kb);
                    vScales[affineIndex] = half(vs); vBiases[affineIndex] = half(vb);
                }
                ulong dst = (ulong(pos) * ulong(Hkv) + ulong(localHead)) * ulong(headDim);
                if (i0 < headDim) {
                    kCache[dst + i0] = ks > 0.0f ? uchar(rint(clamp((kv0 - kb) / ks, 0.0f, 255.0f))) : 0u;
                    vCache[dst + i0] = vs > 0.0f ? uchar(rint(clamp((vv0 - vb) / vs, 0.0f, 255.0f))) : 0u;
                }
                if (i1 < headDim) {
                    kCache[dst + i1] = ks > 0.0f ? uchar(rint(clamp((kv1 - kb) / ks, 0.0f, 255.0f))) : 0u;
                    vCache[dst + i1] = vs > 0.0f ? uchar(rint(clamp((vv1 - vb) / vs, 0.0f, 255.0f))) : 0u;
                }
            }
        }

        // Raw indexer keys are pooled in groups of four, then normalized and fully roped.
        kernel void qsa_indexer_pool_score(
            device const float* qIdx   [[buffer(0)]], // [H, D]
            device const float* rawKeys [[buffer(1)]], // [seqLen, D]
            device const ushort* qNorm  [[buffer(2)]], // BF16 [D]
            device const ushort* kNorm  [[buffer(3)]], // BF16 [D]
            device float*       scores  [[buffer(4)]], // [ceil(seqLen/ratio)]
            constant uint&      seqLen  [[buffer(5)]],
            constant uint&      position [[buffer(6)]],
            constant uint&      H       [[buffer(7)]],
            constant uint&      D       [[buffer(8)]],
            constant uint&      ratio   [[buffer(9)]],
            constant float&     theta   [[buffer(10)]],
            constant float&     eps     [[buffer(11)]],
            uint block [[threadgroup_position_in_grid]]
        ) {
            uint blocks = (seqLen + ratio - 1u) / ratio;
            if (block >= blocks) return;
            float q[512];
            for (uint h = 0; h < H; ++h) {
                float sumsq = 0.0f;
                for (uint d = 0; d < D; ++d) {
                    float value = qIdx[h * D + d];
                    sumsq = fma(value, value, sumsq);
                }
                float inv = rsqrt(sumsq / float(D) + eps);
                for (uint d = 0; d < D; ++d) {
                    q[h * D + d] = qIdx[h * D + d] * inv * bf16_to_float(qNorm[d]);
                }
                for (uint pair = 0; pair < D / 2; ++pair) {
                    float angle = float(position) * pow(theta, -float(2 * pair) / float(D));
                    float c = cos(angle), s = sin(angle);
                    float lower = q[h * D + pair];
                    float upper = q[h * D + D / 2 + pair];
                    q[h * D + pair] = lower * c - upper * s;
                    q[h * D + D / 2 + pair] = lower * s + upper * c;
                }
            }
            float pooled[128];
            uint first = block * ratio;
            uint count = min(ratio, seqLen - first);
            float sumsq = 0.0f;
            for (uint d = 0; d < D; ++d) {
                float sum = 0.0f;
                for (uint member = 0; member < count; ++member) {
                    sum += rawKeys[(first + member) * D + d];
                }
                pooled[d] = sum / float(count);
                sumsq = fma(pooled[d], pooled[d], sumsq);
            }
            float inv = rsqrt(sumsq / float(D) + eps);
            for (uint d = 0; d < D; ++d) pooled[d] *= inv * bf16_to_float(kNorm[d]);
            for (uint pair = 0; pair < D / 2; ++pair) {
                float angle = float(first) * pow(theta, -float(2 * pair) / float(D));
                float c = cos(angle), s = sin(angle);
                float lower = pooled[pair];
                float upper = pooled[D / 2 + pair];
                pooled[pair] = lower * c - upper * s;
                pooled[D / 2 + pair] = lower * s + upper * c;
            }
            float total = 0.0f;
            for (uint h = 0; h < H; ++h) {
                float dot = 0.0f;
                for (uint d = 0; d < D; ++d) dot = fma(q[h * D + d], pooled[d], dot);
                total += max(dot, 0.0f);
            }
            scores[block] = total;
        }

        kernel void qsa_indexer_pooled_score(
            device const half*   qIdx      [[buffer(0)]],
            device const half*   pooled    [[buffer(1)]],
            device const half*   raw       [[buffer(2)]],
            device const ushort* qNorm     [[buffer(3)]],
            device const ushort* kNorm     [[buffer(4)]],
            device float*        scores    [[buffer(5)]],
            constant uint&       finalized [[buffer(6)]],
            constant uint&       rawCount  [[buffer(7)]],
            constant uint&       position  [[buffer(8)]],
            constant uint&       H         [[buffer(9)]],
            constant uint&       D         [[buffer(10)]],
            constant uint&       ratio     [[buffer(11)]],
            constant float&      theta     [[buffer(12)]],
            constant float&      eps       [[buffer(13)]],
            uint tg_id [[threadgroup_position_in_grid]],
            uint tid   [[thread_index_in_threadgroup]]
        ) {
            threadgroup float q[512];
            if (tid < H) {
                uint h = tid;
                float sumsq = 0.0f;
                for (uint d = 0; d < D; ++d) {
                    float value = float(qIdx[h * D + d]);
                    sumsq += value * value;
                }
                float inv = 1.0f / sqrt(sumsq / float(D) + eps);
                for (uint d = 0; d < D; ++d) {
                    q[h * D + d] = float(half(float(qIdx[h * D + d]) * inv * bf16_to_float(qNorm[d])));
                }
                for (uint pair = 0; pair < D / 2; ++pair) {
                    float angle = float(position) * pow(theta, -float(2 * pair) / float(D));
                    float c = cos(angle), s = sin(angle);
                    float lower = q[h * D + pair], upper = q[h * D + D / 2 + pair];
                    q[h * D + pair] = float(half(lower * c - upper * s));
                    q[h * D + D / 2 + pair] = float(half(lower * s + upper * c));
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint blocks = finalized + (rawCount > 0u ? 1u : 0u);
            uint block = tg_id * 64u + tid;
            if (block >= blocks) return;
            float key[128];
            float sumsq = 0.0f;
            for (uint d = 0; d < D; ++d) {
                if (block < finalized) {
                    key[d] = float(pooled[block * D + d]);
                } else {
                    float sum = 0.0f;
                    for (uint member = 0; member < rawCount; ++member) sum += float(raw[member * D + d]);
                    key[d] = float(half(sum / float(rawCount)));
                }
                sumsq += key[d] * key[d];
            }
            float inv = 1.0f / sqrt(sumsq / float(D) + eps);
            for (uint d = 0; d < D; ++d) key[d] = float(half(key[d] * inv * bf16_to_float(kNorm[d])));
            for (uint pair = 0; pair < D / 2; ++pair) {
                float angle = float(block * ratio) * pow(theta, -float(2 * pair) / float(D));
                float c = cos(angle), s = sin(angle);
                float lower = key[pair], upper = key[D / 2 + pair];
                key[pair] = float(half(lower * c - upper * s));
                key[D / 2 + pair] = float(half(lower * s + upper * c));
            }
            float total = 0.0f;
            for (uint h = 0; h < H; ++h) {
                float dot = 0.0f;
                for (uint d = 0; d < D; ++d) dot += q[h * D + d] * key[d];
                total += max(dot, 0.0f);
            }
            scores[block] = total;
        }

        static inline uint qsa_orderable(float score) {
            if (score == 0.0f) score = 0.0f;
            uint bits = as_type<uint>(score);
            return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
        }

        static inline ulong qsa_select_key(device const float* scores, uint index) {
            return (ulong(qsa_orderable(scores[index])) << 32) | ulong(0xFFFFFFFFu - index);
        }

        kernel void qsa_select_decode(
            device const float* scores [[buffer(0)]],
            device uchar*       keep   [[buffer(1)]],
            constant uint&      visible [[buffer(2)]],
            constant uint&      ratio  [[buffer(3)]],
            constant uint&      width  [[buffer(4)]],
            uint lid [[thread_index_in_threadgroup]],
            uint lsize [[threads_per_threadgroup]]
        ) {
            if (visible <= width) {
                for (uint cell = lid; cell < visible; cell += lsize) keep[cell] = 1u;
                return;
            }
            threadgroup atomic_uint hist[256];
            threadgroup ulong prefix_tg;
            threadgroup uint rank_tg;
            uint complete = (visible / ratio) * ratio;
            uint tail = visible - complete;
            for (uint cell = complete + lid; cell < visible; cell += lsize) keep[cell] = 1u;
            if (width <= tail) {
                for (uint cell = lid; cell < complete; cell += lsize) keep[cell] = 0u;
                return;
            }
            uint remaining = width - tail;
            uint blocks = complete / ratio;
            uint rankB = remaining / ratio;
            uint partial = remaining - rankB * ratio;
            if (rankB >= blocks) {
                for (uint cell = lid; cell < complete; cell += lsize) keep[cell] = 1u;
                return;
            }
            if (lid == 0) { prefix_tg = 0ul; rank_tg = rankB; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (int pass = 7; pass >= 0; --pass) {
                uint shift = uint(pass) * 8u;
                for (uint h = lid; h < 256u; h += lsize) {
                    atomic_store_explicit(&hist[h], 0u, memory_order_relaxed);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                ulong prefix = prefix_tg;
                ulong mask = pass == 7 ? 0ul : (~0ul << (shift + 8u));
                for (uint block = lid; block < blocks; block += lsize) {
                    ulong key = qsa_select_key(scores, block);
                    if ((key & mask) == prefix) {
                        atomic_fetch_add_explicit(&hist[uint((key >> shift) & 0xFFul)], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (lid == 0) {
                    uint rank = rank_tg;
                    uint digit = 0u;
                    for (int h = 255; h >= 0; --h) {
                        uint n = atomic_load_explicit(&hist[uint(h)], memory_order_relaxed);
                        if (rank < n) { digit = uint(h); break; }
                        rank -= n;
                    }
                    rank_tg = rank;
                    prefix_tg = prefix | (ulong(digit) << shift);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            ulong boundary = prefix_tg;
            for (uint block = lid; block < blocks; block += lsize) {
                ulong key = qsa_select_key(scores, block);
                bool whole = key > boundary;
                bool atRank = key == boundary;
                for (uint cell = 0; cell < ratio; ++cell) {
                    keep[block * ratio + cell] = whole ? 1u : (atRank && cell < partial ? 1u : 0u);
                }
            }
        }

        // Sparse GQA over the exact indexer keep mask, followed by sigmoid output gating.
        // Fast 8-way vectorized path (`headDim == 256` & `use8Way != 0`): all 8 simdgroups score 8 valid
        // KV positions per barrier using vectorized `uchar4` K loads (`4x` fewer K transactions, `2x` fewer
        // threadgroup barriers, and zero `keep[]` reads when `keepAll != 0`) while keeping exact 0.0-ULP
        // bit-for-bit accumulation order with the canonical 2-simdgroup-pair reduction!
        kernel void qsa_sparse_attention_decode(
            device const float* queryGate [[buffer(0)]], // [Hq, 2, headDim]
            device const uchar* kCache    [[buffer(1)]],
            device const half*  kScales   [[buffer(2)]],
            device const half*  kBiases   [[buffer(3)]],
            device const uchar* vCache    [[buffer(4)]],
            device const half*  vScales   [[buffer(5)]],
            device const half*  vBiases   [[buffer(6)]],
            device const uchar* keep      [[buffer(7)]],
            device float*       out       [[buffer(8)]], // [Hq, headDim]
            constant uint&      Hq        [[buffer(9)]],
            constant uint&      Hkv       [[buffer(10)]],
            constant uint&      headDim   [[buffer(11)]],
            constant uint&      visible   [[buffer(12)]],
            constant uint&      keepFlags [[buffer(13)]],
            uint qh   [[threadgroup_position_in_grid]],
            uint tid  [[thread_index_in_threadgroup]],
            uint lane [[thread_index_in_simdgroup]],
            uint sg   [[simdgroup_index_in_threadgroup]]
        ) {
            if (qh >= Hq) return;
            uint kvh = (qh * Hkv) / Hq;
            uint groups = (headDim + 63u) >> 6;
            uint qBase = qh * 2u * headDim;
            float invSqrtD = rsqrt(float(headDim));
            bool keepAll = (keepFlags & 1u) != 0u;
            bool use8Way = ((keepFlags & 2u) != 0u) && (headDim == 256u);

            if (use8Way) {
                threadgroup float sg_scores[8];
                uint grp_in_lane = lane >> 4;        // 0..1 (matches sub_sg in 2-sg pair!)
                uint lane_in_grp = lane & 15u;       // 0..15
                uint d0 = grp_in_lane * 32u + lane_in_grp;
                uint d1 = d0 + 16u;
                // Exact same 4 slots per thread as sub_tid = d0, d0+64, d0+128, d0+192 and d1, d1+64, d1+128, d1+192!
                float q_a0 = queryGate[qBase + d0];
                float q_a1 = queryGate[qBase + d0 + 64u];
                float q_a2 = queryGate[qBase + d0 + 128u];
                float q_a3 = queryGate[qBase + d0 + 192u];
                float q_b0 = queryGate[qBase + d1];
                float q_b1 = queryGate[qBase + d1 + 64u];
                float q_b2 = queryGate[qBase + d1 + 128u];
                float q_b3 = queryGate[qBase + d1 + 192u];

                float m_running = -INFINITY;
                float l_running = 0.0f;
                float acc_d = 0.0f;
                uint affine_slot = tid >> 6; // 0..3 for tid 0..255

                uint cursor = 0u;
                while (cursor < visible) {
                    uint valid_pos[8];
                    uint count = 0u;
                    if (keepAll) {
                        count = min(8u, visible - cursor);
                        for (uint i = 0u; i < count; ++i) {
                            valid_pos[i] = cursor + i;
                        }
                        cursor += count;
                    } else {
                        while (cursor < visible && count < 8u) {
                            if (keep[cursor] != 0u) {
                                valid_pos[count++] = cursor;
                            }
                            ++cursor;
                        }
                        if (count == 0u) break;
                    }

                    if (sg < count) {
                        uint p = valid_pos[sg];
                        ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * 256ul;
                        uint affineBase = (p * Hkv + kvh) * 4u;
                        float ks0 = float(kScales[affineBase + 0u]), kb0 = float(kBiases[affineBase + 0u]);
                        float ks1 = float(kScales[affineBase + 1u]), kb1 = float(kBiases[affineBase + 1u]);
                        float ks2 = float(kScales[affineBase + 2u]), kb2 = float(kBiases[affineBase + 2u]);
                        float ks3 = float(kScales[affineBase + 3u]), kb3 = float(kBiases[affineBase + 3u]);

                        // Preserve exact 0-ULP accumulation order of original 2-simdgroup reduction:
                        // first accumulate the 4 slots of sub_tid = d0, then d1, reduce within the 16-lane half-simd,
                        // and finally sum half0 (sub_sg=0) + half1 (sub_sg=1)!
                        float dot_a = 0.0f;
                        dot_a = fma(q_a0, float(kCache[kvBase + d0])        * ks0 + kb0, dot_a);
                        dot_a = fma(q_a1, float(kCache[kvBase + d0 + 64u])  * ks1 + kb1, dot_a);
                        dot_a = fma(q_a2, float(kCache[kvBase + d0 + 128u]) * ks2 + kb2, dot_a);
                        dot_a = fma(q_a3, float(kCache[kvBase + d0 + 192u]) * ks3 + kb3, dot_a);

                        float dot_b = 0.0f;
                        dot_b = fma(q_b0, float(kCache[kvBase + d1])        * ks0 + kb0, dot_b);
                        dot_b = fma(q_b1, float(kCache[kvBase + d1 + 64u])  * ks1 + kb1, dot_b);
                        dot_b = fma(q_b2, float(kCache[kvBase + d1 + 128u]) * ks2 + kb2, dot_b);
                        dot_b = fma(q_b3, float(kCache[kvBase + d1 + 192u]) * ks3 + kb3, dot_b);

                        // Exact 0-ULP match to original 2-simdgroup reduction:
                        // Original simdgroup had lane 0..15 -> d0 and lane 16..31 -> d1, so Apple AGX's
                        // 32-lane simd_sum reduced each 16-lane half first (xor 1, 2, 4, 8) and then added
                        // half0 + half1 (xor 16), producing sg_partial[sub_sg]; finally (sg_partial[0] + sg_partial[1]) * invSqrtD!
                        dot_a += simd_shuffle_xor(dot_a, 1u);
                        dot_b += simd_shuffle_xor(dot_b, 1u);
                        dot_a += simd_shuffle_xor(dot_a, 2u);
                        dot_b += simd_shuffle_xor(dot_b, 2u);
                        dot_a += simd_shuffle_xor(dot_a, 4u);
                        dot_b += simd_shuffle_xor(dot_b, 4u);
                        dot_a += simd_shuffle_xor(dot_a, 8u);
                        dot_b += simd_shuffle_xor(dot_b, 8u);
                        float sg_sub_sum = dot_a + dot_b;
                        float sg_other_sub = simd_shuffle_xor(sg_sub_sum, 16u);
                        if (lane == 0u) {
                            sg_scores[sg] = (sg_sub_sum + sg_other_sub) * invSqrtD;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    for (uint i = 0u; i < count; ++i) {
                        uint p = valid_pos[i];
                        float score = sg_scores[i];
                        float nextM = max(m_running, score);
                        float rescale_prev = exp(m_running - nextM);
                        float w_cur = exp(score - nextM);
                        l_running = l_running * rescale_prev + w_cur;
                        m_running = nextM;
                        ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * 256ul;
                        uint affine = (p * Hkv + kvh) * 4u + affine_slot;
                        float value = float(vCache[kvBase + tid]) * float(vScales[affine]) + float(vBiases[affine]);
                        acc_d = fma(acc_d, rescale_prev, w_cur * value);
                    }
                    if (cursor < visible) {
                        threadgroup_barrier(mem_flags::mem_threadgroup);
                    }
                }
                float invL = l_running > 0.0f ? 1.0f / l_running : 0.0f;
                float gate = sigmoid_f(queryGate[qBase + 256u + tid]);
                out[qh * 256u + tid] = acc_d * invL * gate;
                return;
            }

            uint pair = sg >> 1;      // 0..3
            uint sub_sg = sg & 1u;    // 0..1
            uint sub_tid = tid & 63u; // 0..63

            threadgroup float sg_partial[4][2];
            float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            for (uint slot = 0, d = sub_tid; d < headDim; d += 64, ++slot) {
                q_reg[slot] = queryGate[qBase + d];
            }

            float m_running = -INFINITY;
            float l_running = 0.0f;
            float acc_d = 0.0f;
            uint affine_slot = tid >> 6;

            uint cursor = 0;
            while (cursor < visible) {
                uint valid_pos[4];
                uint count = 0;
                if (keepAll) {
                    count = min(4u, visible - cursor);
                    for (uint i = 0u; i < count; ++i) {
                        valid_pos[i] = cursor + i;
                    }
                    cursor += count;
                } else {
                    while (cursor < visible && count < 4) {
                        if (keep[cursor] != 0u) {
                            valid_pos[count++] = cursor;
                        }
                        ++cursor;
                    }
                }
                if (count == 0) break;

                if (pair < count) {
                    uint p = valid_pos[pair];
                    ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * ulong(headDim);
                    uint affineBase = (p * Hkv + kvh) * groups;
                    float dot_p = 0.0f;
                    for (uint slot = 0, d = sub_tid; d < headDim; d += 64, ++slot) {
                        uint affine = affineBase + slot;
                        float key = float(kCache[kvBase + d]) * float(kScales[affine]) + float(kBiases[affine]);
                        dot_p = fma(q_reg[slot], key, dot_p);
                    }
                    float sg_sum = simd_sum(dot_p);
                    if (lane == 0) sg_partial[pair][sub_sg] = sg_sum;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < headDim) {
                    for (uint i = 0; i < count; ++i) {
                        uint p = valid_pos[i];
                        float score = (sg_partial[i][0] + sg_partial[i][1]) * invSqrtD;
                        float nextM = max(m_running, score);
                        float rescale_prev = exp(m_running - nextM);
                        float w_cur = exp(score - nextM);
                        l_running = l_running * rescale_prev + w_cur;
                        m_running = nextM;
                        ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * ulong(headDim);
                        uint affine = (p * Hkv + kvh) * groups + affine_slot;
                        float value = float(vCache[kvBase + tid]) * float(vScales[affine]) + float(vBiases[affine]);
                        acc_d = fma(acc_d, rescale_prev, w_cur * value);
                    }
                }
                if (cursor < visible) {
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
            if (tid < headDim) {
                float invL = l_running > 0.0f ? 1.0f / l_running : 0.0f;
                float gate = sigmoid_f(queryGate[qBase + headDim + tid]);
                out[qh * headDim + tid] = acc_d * invL * gate;
            }
        }

        // 24-TG Split-V Keep-All QSA Attention Decode (`headDim == 256`, `keepAll == true`):
        // Grid: `(4, Hq, 1)` threadgroups of `128` threads (`4` simdgroups/TG = `24` TGs across all 10 M2 GPU cores!).
        // Evaluates `2` keys per iteration (`pair = sg >> 1`, `sub_sg = sg & 1`, `sub_tid = tid & 63`) using the
        // EXACT same `simd_sum(dot_p)` instruction and double-buffered SRAM (`1` barrier per `2` keys, zero hazards!)
        // for `0.0-ULP` IEEE bit-identical parity with `qsa_sparse_attention_decode`!
        kernel void qsa_sparse_attention_decode_vtile(
            device const float* queryGate [[buffer(0)]], // [Hq, 2, 256]
            device const uchar* kCache    [[buffer(1)]], // [maxSeq, Hkv, 256]
            device const half*  kScales   [[buffer(2)]], // [maxSeq, Hkv, 4]
            device const half*  kBiases   [[buffer(3)]], // [maxSeq, Hkv, 4]
            device const uchar* vCache    [[buffer(4)]], // [maxSeq, Hkv, 256]
            device const half*  vScales   [[buffer(5)]], // [maxSeq, Hkv, 4]
            device const half*  vBiases   [[buffer(6)]], // [maxSeq, Hkv, 4]
            device float*       out       [[buffer(7)]], // [Hq, 256]
            constant uint&      Hq        [[buffer(8)]],
            constant uint&      Hkv       [[buffer(9)]],
            constant uint&      visible   [[buffer(10)]],
            uint2 tg_id [[threadgroup_position_in_grid]],
            uint  tid   [[thread_index_in_threadgroup]],
            uint  lane  [[thread_index_in_simdgroup]],
            uint  sg    [[simdgroup_index_in_threadgroup]]
        ) {
            uint vTile = tg_id.x; // 0..3
            uint qh    = tg_id.y; // 0..Hq-1
            if (vTile >= 4u || qh >= Hq) return;

            uint kvh = (qh * Hkv) / Hq;
            uint qBase = qh * 512u;
            float invSqrtD = rsqrt(256.0f);

            uint pair    = sg >> 1;      // 0..1 (2 keys in parallel per step!)
            uint sub_sg  = sg & 1u;      // 0..1
            uint sub_tid = tid & 63u;    // 0..63

            float q_reg0 = queryGate[qBase + sub_tid];
            float q_reg1 = queryGate[qBase + sub_tid + 64u];
            float q_reg2 = queryGate[qBase + sub_tid + 128u];
            float q_reg3 = queryGate[qBase + sub_tid + 192u];

            // Double-buffered [2][2][2] SRAM: step `iter & 1` never touches `(iter ^ 1) & 1`, so only ONE barrier per 2 keys!
            threadgroup float sg_partial[2][2][2];

            uint d_out = vTile * 64u + tid;
            float m_running = -INFINITY;
            float l_running = 0.0f;
            float acc_d = 0.0f;

            uint iter = 0u;
            for (uint cursor = 0u; cursor < visible; cursor += 2u, ++iter) {
                uint bufIdx = iter & 1u;
                uint count = min(2u, visible - cursor);
                if (pair < count) {
                    uint p = cursor + pair;
                    ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * 256ul;
                    uint affineBase = (p * Hkv + kvh) * 4u;

                    float dot_p = 0.0f;
                    float key0 = float(kCache[kvBase + sub_tid])        * float(kScales[affineBase + 0u]) + float(kBiases[affineBase + 0u]);
                    dot_p = fma(q_reg0, key0, dot_p);
                    float key1 = float(kCache[kvBase + sub_tid + 64u])  * float(kScales[affineBase + 1u]) + float(kBiases[affineBase + 1u]);
                    dot_p = fma(q_reg1, key1, dot_p);
                    float key2 = float(kCache[kvBase + sub_tid + 128u]) * float(kScales[affineBase + 2u]) + float(kBiases[affineBase + 2u]);
                    dot_p = fma(q_reg2, key2, dot_p);
                    float key3 = float(kCache[kvBase + sub_tid + 192u]) * float(kScales[affineBase + 3u]) + float(kBiases[affineBase + 3u]);
                    dot_p = fma(q_reg3, key3, dot_p);

                    float sg_sum = simd_sum(dot_p);
                    if (lane == 0u) {
                        sg_partial[bufIdx][pair][sub_sg] = sg_sum;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid < 64u) {
                    for (uint i = 0u; i < count; ++i) {
                        uint p = cursor + i;
                        float score = (sg_partial[bufIdx][i][0] + sg_partial[bufIdx][i][1]) * invSqrtD;
                        float nextM = max(m_running, score);
                        float rescale_prev = exp(m_running - nextM);
                        float w_cur = exp(score - nextM);
                        l_running = l_running * rescale_prev + w_cur;
                        m_running = nextM;

                        ulong kvBase = (ulong(p) * ulong(Hkv) + ulong(kvh)) * 256ul;
                        uint vAffine = (p * Hkv + kvh) * 4u + vTile;
                        float value = float(vCache[kvBase + d_out]) * float(vScales[vAffine]) + float(vBiases[vAffine]);
                        acc_d = fma(acc_d, rescale_prev, w_cur * value);
                    }
                }
            }

            if (tid < 64u) {
                float invL = l_running > 0.0f ? 1.0f / l_running : 0.0f;
                float gate = sigmoid_f(queryGate[qBase + 256u + d_out]);
                out[qh * 256u + d_out] = acc_d * invL * gate;
            }
        }

        // PLE gathered FP16 rows flatten to 2560 values before the two projections.
        kernel void ple_fp16_to_float(
            device const half* input  [[buffer(0)]],
            device float*      output [[buffer(1)]],
            constant uint&     count  [[buffer(2)]],
            uint i [[thread_position_in_grid]]
        ) {
            if (i < count) output[i] = float(input[i]);
        }

        // One signed-square-root sigmoid gate per stream from the full 2560-wide dot.
        kernel void ple_gate_value(
            device const float* key     [[buffer(0)]], // grouped-normed [S, D]
            device const float* query   [[buffer(1)]], // grouped-normed wide HC state
            device const float* value   [[buffer(2)]], // [D]
            device float*       gated   [[buffer(3)]], // [S, D], unnormalized
            constant uint&      D       [[buffer(4)]],
            constant uint&      S       [[buffer(5)]],
            uint stream [[thread_position_in_grid]]
        ) {
            if (stream >= S) return;
            float dot = 0.0f;
            uint base = stream * D;
            for (uint d = 0; d < D; ++d) dot = fma(key[base + d], query[base + d], dot);
            float score = dot / sqrt(float(D));
            float root = sqrt(max(fabs(score), 1e-6f));
            float gate = sigmoid_f(score < 0.0f ? -root : root);
            for (uint d = 0; d < D; ++d) gated[base + d] = value[d] * gate;
        }

        // K=4, dilation=3: taps read history rows 0, 3, 6 and the normalized current row.
        kernel void ple_conv_residual(
            device const float*  history    [[buffer(0)]], // [9, C], oldest to newest
            device const float*  normalized [[buffer(1)]], // current grouped-normed gated value
            device const float*  gated      [[buffer(2)]], // current unnormalized gated value
            device const ushort* weight     [[buffer(3)]], // BF16 [C, 4]
            device float*        wide       [[buffer(4)]], // [C], in-place
            device float*        next       [[buffer(5)]], // [9, C]
            constant uint&       C          [[buffer(6)]],
            uint channel [[thread_position_in_grid]]
        ) {
            if (channel >= C) return;
            float acc = bf16_to_float(weight[channel * 4]) * history[channel]
                      + bf16_to_float(weight[channel * 4 + 1]) * history[3 * C + channel]
                      + bf16_to_float(weight[channel * 4 + 2]) * history[6 * C + channel]
                      + bf16_to_float(weight[channel * 4 + 3]) * normalized[channel];
            wide[channel] += gated[channel] + silu_f(acc);
            for (uint row = 0; row < 8; ++row) next[row * C + channel] = history[(row + 1) * C + channel];
            next[8 * C + channel] = normalized[channel];
        }

        kernel void hc_silu_scale_fp16(
            device float*   data       [[buffer(0)]],
            constant uint&  count      [[buffer(1)]],
            constant float& invStreams [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= count) return;
            float s = float(half(data[gid])) * invStreams;
            data[gid] = float(half(s / (1.0f + exp(-s))));
        }

        kernel void hc_read_mix_fp16(
            device float*       normalized [[buffer(0)]],
            device const float* mixed      [[buffer(1)]],
            device float*       out        [[buffer(2)]],
            constant uint&      D          [[buffer(3)]],
            constant uint&      streams    [[buffer(4)]],
            uint col [[thread_position_in_grid]]
        ) {
            if (col >= D) return;
            float acc = 0.0f;
            float invS = 1.0f / float(streams);
            for (uint s = 0; s < streams; ++s) {
                uint idx = s * D + col;
                float m = float(half(mixed[idx]));
                float g = float(half(1.0f / (1.0f + exp(-m))));
                float n = float(half(normalized[idx]));
                normalized[idx] = n;
                acc += g * n * invS;
            }
            out[col] = float(half(acc));
        }

        kernel void hc_write_inject_logits(
            device float*       wide     [[buffer(0)]],
            device const float* blockOut [[buffer(1)]],
            device const float* logits   [[buffer(2)]],
            constant uint&      D        [[buffer(3)]],
            constant uint&      streams  [[buffer(4)]],
            uint gid [[thread_position_in_grid]]
        ) {
            uint stream = gid / D;
            uint col = gid % D;
            if (stream < streams) {
                float v = float(half(logits[stream])) / float(streams);
                float inj = float(half(2.0f / (1.0f + exp(-v))));
                wide[gid] = float(half(fma(blockOut[col], inj, wide[gid])));
            }
        }

        kernel void gemv_q4_g64_inline(
            device const uchar*  tiles  [[buffer(0)]],
            device const float*  X      [[buffer(1)]],
            device float*        Y      [[buffer(2)]],
            constant uint&       M      [[buffer(3)]],
            constant uint&       K      [[buffer(4)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row = tg_id * 4 + simd_id;
            if (row >= M) return;
            uint groups = K >> 6;
            ulong row_base = ulong(row) * ulong(groups) * 36ul;

            float acc = 0.0f;
            for (uint g = 0; g < groups; g += 4) {
                uint g_idx = g + (simd_lane >> 3);
                if (g_idx < groups) {
                    uint lane_in_g = simd_lane & 7;
                    uint x_off = g_idx * 64 + lane_in_g * 8;
                    device const uchar* tile = tiles + row_base + ulong(g_idx) * 36ul;
                    uint w = *(device const uint*)(tile + lane_in_g * 4);
                    float sc = bf16_to_float(*(device const ushort*)(tile + 32));
                    float bi = bf16_to_float(*(device const ushort*)(tile + 34));
                    float dot = 0.0f;
                    float xsum = 0.0f;
                    for (uint j = 0; j < 8; ++j) {
                        float xv = X[x_off + j];
                        dot = fma(float((w >> (j * 4)) & 0xFu), xv, dot);
                        xsum += xv;
                    }
                    acc = fma(dot, sc, fma(xsum, bi, acc));
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0) {
                Y[row] = acc;
            }
        }

        kernel void round_fp16_inplace(
            device float*  buf [[buffer(0)]],
            constant uint& N   [[buffer(1)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid < N) { buf[gid] = float(half(buf[gid])); }
        }

        // Rounds one index-key row out of the fused QSA in-projection output into the
        // raw index-key slot, replacing the per-token CPU loop in the decode path.
        kernel void qsa_ik_copy_fp16(
            device const float* src [[buffer(0)]],
            device half*        dst [[buffer(1)]],
            constant uint&      N   [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid < N) { dst[gid] = half(src[gid]); }
        }

        kernel void shared_swiglu_fp16(
            device const float* gate [[buffer(0)]],
            device const float* up   [[buffer(1)]],
            device float*       out  [[buffer(2)]],
            constant uint&      N    [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= N) return;
            float g = float(half(gate[gid]));
            float u = float(half(up[gid]));
            out[gid] = float(half((g / (1.0f + exp(-g))) * u));
        }

        kernel void shared_scalar_scale(
            device float*       data  [[buffer(0)]],
            device const float* logit [[buffer(1)]],
            constant uint&      N     [[buffer(2)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid >= N) return;
            float l = float(half(logit[0]));
            float s = 1.0f / (1.0f + exp(-l));
            data[gid] = float(half(data[gid])) * s;
        }

        kernel void shared_scale_add_inplace_f32(
            device float*       dst        [[buffer(0)]],
            device const float* sharedDown [[buffer(1)]],
            device const float* logit      [[buffer(2)]],
            constant uint&      N          [[buffer(3)]],
            uint gid [[thread_position_in_grid]]
        ) {
            #pragma clang fp contract(off)
            if (gid >= N) return;
            float l = float(half(logit[0]));
            float s = 1.0f / (1.0f + exp(-l));
            float scaled = float(half(sharedDown[gid])) * s;
            dst[gid] = dst[gid] + scaled;
        }

        kernel void gdn_prep_qk_decay_beta(
            device float*        convOut [[buffer(0)]], // [localQ + localQ + localV] in-place Q/K norm
            device const float*  a       [[buffer(1)]], // [vHeads]
            device const float*  b       [[buffer(2)]], // [vHeads]
            device const ushort* aLog    [[buffer(3)]], // BF16 [vHeads]
            device const ushort* dtBias  [[buffer(4)]], // BF16 [vHeads]
            device float*        decay   [[buffer(5)]], // [vHeads]
            device float*        beta    [[buffer(6)]], // [vHeads]
            constant uint&       kHeads  [[buffer(7)]],
            constant uint&       vHeads  [[buffer(8)]],
            constant uint&       Dk      [[buffer(9)]],
            uint tid [[thread_position_in_grid]]
        ) {
            // First 2 * kHeads threads normalize Q (0..<kHeads) and K (kHeads..<2*kHeads)
            if (tid < 2 * kHeads) {
                bool isQ = tid < kHeads;
                uint head = isQ ? tid : (tid - kHeads);
                uint base = (isQ ? 0 : (kHeads * Dk)) + head * Dk;
                float sum = 0.0f;
                for (uint d = 0; d < Dk; ++d) {
                    float v = float(half(convOut[base + d]));
                    convOut[base + d] = v;
                    sum = fma(v, v, sum);
                }
                float rms = rsqrt(sum / float(Dk) + 1e-6f);
                float scale = isQ ? (1.0f / float(Dk)) : rsqrt(float(Dk));
                for (uint d = 0; d < Dk; ++d) {
                    convOut[base + d] = float(half(convOut[base + d] * rms * scale));
                }
            }
            if (tid < vHeads) {
                float av = float(half(a[tid]));
                float bv = float(half(b[tid]));
                float x = av + bf16_to_float(dtBias[tid]);
                float sp = x > 20.0f ? x : precise::log(1.0f + precise::exp(x));
                decay[tid] = precise::exp(-precise::exp(bf16_to_float(aLog[tid])) * sp);
                beta[tid] = 1.0f / (1.0f + precise::exp(-bv));
            }
        }

        inline float4 bf16x4_to_float4(device const ushort* p) {
            uint2 w = *(device const uint2*)p;
            return float4(
                as_type<float>(w.x << 16),
                as_type<float>(w.x & 0xFFFF0000u),
                as_type<float>(w.y << 16),
                as_type<float>(w.y & 0xFFFF0000u)
            );
        }

        // 4 output rows per simdgroup (16 rows per 128-thread TG) with vectorized 64-bit BF16 loads
        // and register-shared X across 4 rows (cuts X memory traffic 4x and loop count 8x).
        kernel void gemv_bf16(
            device const ushort* W              [[buffer(0)]], // [M, K] BF16
            device const float*  x              [[buffer(1)]], // [K]
            device float*        y              [[buffer(2)]], // [M]
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint simd_id   [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]]
        ) {
            uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            bool vec_ok = ((K & 3u) == 0u)
                && ((ulong(W) & 7ul) == 0ul)
                && ((ulong(x) & 15ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float acc = 0.0f;
                    for (uint k = simd_lane; k < K; k += 32u) {
                        acc = fma(bf16_to_float(wRow[k]), x[k], acc);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        y[row] = (row < round_fp16_end) ? float(half(acc)) : acc;
                    }
                }
                return;
            }
            ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint k = simd_lane * 4u;
                uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    float4 xv0 = *(device const float4*)(x + k);
                    float4 xv1 = *(device const float4*)(x + k + 128u);
                    a0 += dot(bf16x4_to_float4(w0 + k), xv0);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv0);
                    a2 += dot(bf16x4_to_float4(w2 + k), xv0);
                    a3 += dot(bf16x4_to_float4(w3 + k), xv0);
                    a0 += dot(bf16x4_to_float4(w0 + k + 128u), xv1);
                    a1 += dot(bf16x4_to_float4(w1 + k + 128u), xv1);
                    a2 += dot(bf16x4_to_float4(w2 + k + 128u), xv1);
                    a3 += dot(bf16x4_to_float4(w3 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    float4 xv = *(device const float4*)(x + k);
                    a0 += dot(bf16x4_to_float4(w0 + k), xv);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv);
                    a2 += dot(bf16x4_to_float4(w2 + k), xv);
                    a3 += dot(bf16x4_to_float4(w3 + k), xv);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                a2 = simd_sum(a2);
                a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    y[row0]      = (row0      < round_fp16_end) ? float(half(a0)) : a0;
                    y[row0 + 1u] = (row0 + 1u < round_fp16_end) ? float(half(a1)) : a1;
                    y[row0 + 2u] = (row0 + 2u < round_fp16_end) ? float(half(a2)) : a2;
                    y[row0 + 3u] = (row0 + 3u < round_fp16_end) ? float(half(a3)) : a3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        float4 xv = *(device const float4*)(x + k);
                        acc += dot(bf16x4_to_float4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        y[row] = (row < round_fp16_end) ? float(half(acc)) : acc;
                    }
                }
            }
        }

        // Lossless 5.0 KiB half-SRAM 2-row-per-simdgroup BF16 GEMV for exact-FP16 inputs x (K <= 2560, M = 512 router):
        // launches 64 TGs (full 10-core M2 saturation at 6 TGs/core!) and cuts redundant x loads by 8x with 0.0-ULP parity!
        kernel void gemv_bf16_sxh_2row(
            device const ushort* W              [[buffer(0)]], // [M, K] BF16
            device const float*  x              [[buffer(1)]], // [K] exact FP16 values in FP32
            device float*        y              [[buffer(2)]], // [M]
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint tgid      [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup half sxh[2560];
            for (uint i = tid * 4u; i < K; i += 512u) {
                *(threadgroup half4*)(sxh + i) = half4(*(device const float4*)(x + i));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            uint row0 = tgid * 8u + simd_id * 2u;
            if (row0 >= M) return;
            ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 1u < M) {
                device const ushort* w1 = w0 + row_stride;
                float a0 = 0.0f, a1 = 0.0f;
                uint k = simd_lane * 4u;
                uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    float4 xv0 = float4(*(threadgroup const half4*)(sxh + k));
                    float4 xv1 = float4(*(threadgroup const half4*)(sxh + k + 128u));
                    a0 += dot(bf16x4_to_float4(w0 + k), xv0);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv0);
                    a0 += dot(bf16x4_to_float4(w0 + k + 128u), xv1);
                    a1 += dot(bf16x4_to_float4(w1 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    float4 xv = float4(*(threadgroup const half4*)(sxh + k));
                    a0 += dot(bf16x4_to_float4(w0 + k), xv);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                if (simd_lane == 0u) {
                    y[row0]      = (row0      < round_fp16_end) ? float(half(a0)) : a0;
                    y[row0 + 1u] = (row0 + 1u < round_fp16_end) ? float(half(a1)) : a1;
                }
            } else {
                float acc = 0.0f;
                for (uint k = simd_lane * 4u; k < K; k += 128u) {
                    float4 xv = float4(*(threadgroup const half4*)(sxh + k));
                    acc += dot(bf16x4_to_float4(w0 + k), xv);
                }
                acc = simd_sum(acc);
                if (simd_lane == 0u) {
                    y[row0] = (row0 < round_fp16_end) ? float(half(acc)) : acc;
                }
            }
        }

        // 1 output row per 32-thread TG (1 simdgroup/row across M GPU cores) for small M <= 8:
        // spreads M=4, K=10240 across 4 GPU cores (instead of 1 TG on 1 core) with 64-bit uint2 + float4
        // vectorized loads while keeping the 32-lane simd_sum reduction tree 0-ULP bit-exact!
        kernel void gemv_bf16_smallm(
            device const ushort* W              [[buffer(0)]], // [M, K] BF16
            device const float*  x              [[buffer(1)]], // [K]
            device float*        y              [[buffer(2)]], // [M]
            constant uint&       M              [[buffer(3)]],
            constant uint&       K              [[buffer(4)]],
            constant uint&       round_fp16_end [[buffer(5)]],
            uint row       [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]]
        ) {
            if (row >= M) return;
            device const ushort* wRow = W + ulong(row) * ulong(K);
            float acc = 0.0f;
            bool vec_ok = ((K & 3u) == 0u)
                && ((ulong(wRow) & 7ul) == 0ul)
                && ((ulong(x) & 15ul) == 0ul);
            if (vec_ok) {
                uint k = simd_lane * 4u;
                uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    float4 xv0 = *(device const float4*)(x + k);
                    float4 xv1 = *(device const float4*)(x + k + 128u);
                    acc += dot(bf16x4_to_float4(wRow + k), xv0);
                    acc += dot(bf16x4_to_float4(wRow + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    float4 xv = *(device const float4*)(x + k);
                    acc += dot(bf16x4_to_float4(wRow + k), xv);
                }
            } else {
                for (uint k = simd_lane; k < K; k += 32u) {
                    acc = fma(bf16_to_float(wRow[k]), x[k], acc);
                }
            }
            acc = simd_sum(acc);
            if (simd_lane == 0u) {
                y[row] = (row < round_fp16_end) ? float(half(acc)) : acc;
            }
        }

        struct Q8PlusBF16TailParams {
            uint m_q8;
            uint m_bf0;
            uint m_bf1;
            uint k;
            uint y_off_q8;
            uint y_off_bf0;
            uint y_off_bf1;
            uint round_q8;
            uint round_bf0;
            uint round_bf1;
            uint q8_tgs;
            uint bf0_tgs;
            uint use_sxh;
        };

        // Single-dispatch mixed inline-Q8 + up-to-2 BF16 tail projections (128 threads/TG):
        // eliminates 146 serial encoder subpass drains per token across GDN, QSA, Shared Expert, and PLE
        // while keeping Q8 threadgroups 0.0-ULP bit-identical to gemv_q8_g64_inline (and gemv_q8_sxh_4row / gemv_q8_k320_sram)!
        kernel void gemv_q8_g64_inline_bf16_tail(
            device const uchar*           tiles [[buffer(0)]],
            device const ushort*          bf0   [[buffer(1)]],
            device const ushort*          bf1   [[buffer(2)]],
            device const float*           X     [[buffer(3)]],
            device float*                 Y     [[buffer(4)]],
            constant Q8PlusBF16TailParams& p    [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            threadgroup half sxh[2560];
            threadgroup float* sx320 = (threadgroup float*)sxh;
            if (tg_id < p.q8_tgs) {
                uint M = p.m_q8;
                uint K = p.k;
                device float* yOut = Y + p.y_off_q8;
                if (p.use_sxh != 0u) {
                    for (uint i = tid * 4u; i < K; i += 512u) {
                        *(threadgroup half4*)(sxh + i) = half4(*(device const float4*)(X + i));
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    uint row0 = tg_id * 16u + simd_id * 4u;
                    if (row0 >= M) return;
                    uint groups = K >> 6;
                    ulong row_stride = ulong(groups) * 68ul;
                    ulong r0 = ulong(row0) * row_stride;
                    uint lane_in_g = simd_lane & 15u;
                    uint lane_off = lane_in_g * 4u;
                    uint lane_hi = simd_lane >> 4;

                    if (row0 + 3u < M) {
                        ulong r1 = r0 + row_stride;
                        ulong r2 = r1 + row_stride;
                        ulong r3 = r2 + row_stride;
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
                        uint g = 0u;
                        uint g_vec = groups & ~3u;
                        for (; g < g_vec; g += 4u) {
                            uint g0 = g + lane_hi;
                            uint g1 = g + 2u + lane_hi;
                            float4 xv0 = float4(*(threadgroup const half4*)(sxh + g0 * 64u + lane_off));
                            float4 xv1 = float4(*(threadgroup const half4*)(sxh + g1 * 64u + lane_off));
                            ulong off0 = ulong(g0) * 68ul;
                            ulong off1 = ulong(g1) * 68ul;

                            device const uchar* t00 = tiles + r0 + off0;
                            uint sb00 = *(device const uint*)(t00 + 64u);
                            acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);

                            device const uchar* t10 = tiles + r1 + off0;
                            uint sb10 = *(device const uint*)(t10 + 64u);
                            acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);

                            device const uchar* t20 = tiles + r2 + off0;
                            uint sb20 = *(device const uint*)(t20 + 64u);
                            acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);

                            device const uchar* t30 = tiles + r3 + off0;
                            uint sb30 = *(device const uint*)(t30 + 64u);
                            acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                            device const uchar* t01 = tiles + r0 + off1;
                            uint sb01 = *(device const uint*)(t01 + 64u);
                            acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);

                            device const uchar* t11 = tiles + r1 + off1;
                            uint sb11 = *(device const uint*)(t11 + 64u);
                            acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);

                            device const uchar* t21 = tiles + r2 + off1;
                            uint sb21 = *(device const uint*)(t21 + 64u);
                            acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);

                            device const uchar* t31 = tiles + r3 + off1;
                            uint sb31 = *(device const uint*)(t31 + 64u);
                            acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);
                        }
                        for (; g < groups; g += 2u) {
                            uint g_idx = g + lane_hi;
                            if (g_idx < groups) {
                                float4 xv = float4(*(threadgroup const half4*)(sxh + g_idx * 64u + lane_off));
                                ulong g_off = ulong(g_idx) * 68ul;

                                device const uchar* t0 = tiles + r0 + g_off;
                                uint sb0 = *(device const uint*)(t0 + 64u);
                                acc0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                                device const uchar* t1 = tiles + r1 + g_off;
                                uint sb1 = *(device const uint*)(t1 + 64u);
                                acc1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);

                                device const uchar* t2 = tiles + r2 + g_off;
                                uint sb2 = *(device const uint*)(t2 + 64u);
                                acc2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv);

                                device const uchar* t3 = tiles + r3 + g_off;
                                uint sb3 = *(device const uint*)(t3 + 64u);
                                acc3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv);
                            }
                        }
                        acc0 = simd_sum(acc0);
                        acc1 = simd_sum(acc1);
                        acc2 = simd_sum(acc2);
                        acc3 = simd_sum(acc3);
                        if (simd_lane == 0u) {
                            yOut[row0]      = gemv_q8_epilogue(acc0, row0,      p.round_q8);
                            yOut[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, p.round_q8);
                            yOut[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, p.round_q8);
                            yOut[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, p.round_q8);
                        }
                    } else {
                        for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                            ulong rb = r0 + ulong(r) * row_stride;
                            float acc = 0.0f;
                            for (uint g = 0u; g < groups; g += 2u) {
                                uint g_idx = g + lane_hi;
                                if (g_idx < groups) {
                                    float4 xv = float4(*(threadgroup const half4*)(sxh + g_idx * 64u + lane_off));
                                    device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                                    uint sb0 = *(device const uint*)(t0 + 64u);
                                    acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                                }
                            }
                            acc = simd_sum(acc);
                            if (simd_lane == 0u) {
                                uint dst = row0 + r;
                                yOut[dst] = gemv_q8_epilogue(acc, dst, p.round_q8);
                            }
                        }
                    }
                    return;
                }
                if (K == 320u && M >= 1024u) {
                    if (tid < 80u) {
                        *(threadgroup float4*)(sx320 + tid * 4u) = *(device const float4*)(X + tid * 4u);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    uint row0 = tg_id * 16u + simd_id * 4u;
                    if (row0 >= M) return;
                    uint lane_in_g = simd_lane & 15u;
                    uint lane_off = lane_in_g * 4u;
                    uint lane_hi = simd_lane >> 4;
                    ulong r0 = ulong(row0) * 340ul;
                    if (row0 + 3u < M) {
                        ulong r1 = r0 + 340ul;
                        ulong r2 = r1 + 340ul;
                        ulong r3 = r2 + 340ul;
                        uint g0 = lane_hi;
                        uint g1 = 2u + lane_hi;
                        float4 xv0 = *(threadgroup const float4*)(sx320 + g0 * 64u + lane_off);
                        float4 xv1 = *(threadgroup const float4*)(sx320 + g1 * 64u + lane_off);
                        ulong off0 = ulong(g0) * 68ul;
                        ulong off1 = ulong(g1) * 68ul;
                        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

                        device const uchar* t00 = tiles + r0 + off0;
                        uint sb00 = *(device const uint*)(t00 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t00 + lane_off)) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);
                        device const uchar* t10 = tiles + r1 + off0;
                        uint sb10 = *(device const uint*)(t10 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t10 + lane_off)) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);
                        device const uchar* t20 = tiles + r2 + off0;
                        uint sb20 = *(device const uint*)(t20 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t20 + lane_off)) * as_type<float>((sb20 & 0xFFFFu) << 16) + as_type<float>(sb20 & 0xFFFF0000u), xv0);
                        device const uchar* t30 = tiles + r3 + off0;
                        uint sb30 = *(device const uint*)(t30 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t30 + lane_off)) * as_type<float>((sb30 & 0xFFFFu) << 16) + as_type<float>(sb30 & 0xFFFF0000u), xv0);

                        device const uchar* t01 = tiles + r0 + off1;
                        uint sb01 = *(device const uint*)(t01 + 64u);
                        acc0 += dot(float4(*(device const uchar4*)(t01 + lane_off)) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);
                        device const uchar* t11 = tiles + r1 + off1;
                        uint sb11 = *(device const uint*)(t11 + 64u);
                        acc1 += dot(float4(*(device const uchar4*)(t11 + lane_off)) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);
                        device const uchar* t21 = tiles + r2 + off1;
                        uint sb21 = *(device const uint*)(t21 + 64u);
                        acc2 += dot(float4(*(device const uchar4*)(t21 + lane_off)) * as_type<float>((sb21 & 0xFFFFu) << 16) + as_type<float>(sb21 & 0xFFFF0000u), xv1);
                        device const uchar* t31 = tiles + r3 + off1;
                        uint sb31 = *(device const uint*)(t31 + 64u);
                        acc3 += dot(float4(*(device const uchar4*)(t31 + lane_off)) * as_type<float>((sb31 & 0xFFFFu) << 16) + as_type<float>(sb31 & 0xFFFF0000u), xv1);

                        if (lane_hi == 0u) {
                            float4 xv4 = *(threadgroup const float4*)(sx320 + 256u + lane_off);
                            device const uchar* t04 = tiles + r0 + 272ul;
                            uint sb04 = *(device const uint*)(t04 + 64u);
                            acc0 += dot(float4(*(device const uchar4*)(t04 + lane_off)) * as_type<float>((sb04 & 0xFFFFu) << 16) + as_type<float>(sb04 & 0xFFFF0000u), xv4);
                            device const uchar* t14 = tiles + r1 + 272ul;
                            uint sb14 = *(device const uint*)(t14 + 64u);
                            acc1 += dot(float4(*(device const uchar4*)(t14 + lane_off)) * as_type<float>((sb14 & 0xFFFFu) << 16) + as_type<float>(sb14 & 0xFFFF0000u), xv4);
                            device const uchar* t24 = tiles + r2 + 272ul;
                            uint sb24 = *(device const uint*)(t24 + 64u);
                            acc2 += dot(float4(*(device const uchar4*)(t24 + lane_off)) * as_type<float>((sb24 & 0xFFFFu) << 16) + as_type<float>(sb24 & 0xFFFF0000u), xv4);
                            device const uchar* t34 = tiles + r3 + 272ul;
                            uint sb34 = *(device const uint*)(t34 + 64u);
                            acc3 += dot(float4(*(device const uchar4*)(t34 + lane_off)) * as_type<float>((sb34 & 0xFFFFu) << 16) + as_type<float>(sb34 & 0xFFFF0000u), xv4);
                        }
                        acc0 = simd_sum(acc0);
                        acc1 = simd_sum(acc1);
                        acc2 = simd_sum(acc2);
                        acc3 = simd_sum(acc3);
                        if (simd_lane == 0u) {
                            yOut[row0]      = gemv_q8_epilogue(acc0, row0,      p.round_q8);
                            yOut[row0 + 1u] = gemv_q8_epilogue(acc1, row0 + 1u, p.round_q8);
                            yOut[row0 + 2u] = gemv_q8_epilogue(acc2, row0 + 2u, p.round_q8);
                            yOut[row0 + 3u] = gemv_q8_epilogue(acc3, row0 + 3u, p.round_q8);
                        }
                    } else {
                        for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                            ulong rb = r0 + ulong(r) * 340ul;
                            float acc = 0.0f;
                            for (uint g = 0u; g < 5u; g += 2u) {
                                uint g_idx = g + lane_hi;
                                if (g_idx < 5u) {
                                    float4 xv = *(threadgroup const float4*)(sx320 + g_idx * 64u + lane_off);
                                    device const uchar* t0 = tiles + rb + ulong(g_idx) * 68ul;
                                    uint sb0 = *(device const uint*)(t0 + 64u);
                                    acc += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                                }
                            }
                            acc = simd_sum(acc);
                            if (simd_lane == 0u) {
                                uint dst = row0 + r;
                                yOut[dst] = gemv_q8_epilogue(acc, dst, p.round_q8);
                            }
                        }
                    }
                    return;
                }
                uint row0 = tg_id * 8u + simd_id * 2u;
                if (row0 >= M) return;
                uint row1 = row0 + 1u;
                bool has_r1 = (row1 < M);
                uint groups = K >> 6;
                ulong row_stride = ulong(groups) * 68ul;
                ulong row0_base = ulong(row0) * row_stride;
                ulong row1_base = row0_base + row_stride;
                float acc0 = 0.0f;
                float acc1 = 0.0f;
                uint lane_in_g = simd_lane & 15u;
                uint lane_off = lane_in_g * 4u;
                uint lane_hi = simd_lane >> 4;
                if (has_r1) {
                    uint g = 0u;
                    uint g_vec = groups & ~3u;
                    for (; g < g_vec; g += 4u) {
                        uint g0 = g + lane_hi;
                        uint g1 = g + 2u + lane_hi;
                        float4 xv0 = *(device const float4*)(X + g0 * 64u + lane_off);
                        float4 xv1 = *(device const float4*)(X + g1 * 64u + lane_off);
                        ulong off0 = ulong(g0) * 68ul;
                        ulong off1 = ulong(g1) * 68ul;

                        device const uchar* t00 = tiles + row0_base + off0;
                        uchar4 b00 = *(device const uchar4*)(t00 + lane_off);
                        uint sb00 = *(device const uint*)(t00 + 64u);
                        device const uchar* t10 = tiles + row1_base + off0;
                        uchar4 b10 = *(device const uchar4*)(t10 + lane_off);
                        uint sb10 = *(device const uint*)(t10 + 64u);

                        device const uchar* t01 = tiles + row0_base + off1;
                        uchar4 b01 = *(device const uchar4*)(t01 + lane_off);
                        uint sb01 = *(device const uint*)(t01 + 64u);
                        device const uchar* t11 = tiles + row1_base + off1;
                        uchar4 b11 = *(device const uchar4*)(t11 + lane_off);
                        uint sb11 = *(device const uint*)(t11 + 64u);

                        acc0 += dot(float4(b00) * as_type<float>((sb00 & 0xFFFFu) << 16) + as_type<float>(sb00 & 0xFFFF0000u), xv0);
                        acc1 += dot(float4(b10) * as_type<float>((sb10 & 0xFFFFu) << 16) + as_type<float>(sb10 & 0xFFFF0000u), xv0);
                        acc0 += dot(float4(b01) * as_type<float>((sb01 & 0xFFFFu) << 16) + as_type<float>(sb01 & 0xFFFF0000u), xv1);
                        acc1 += dot(float4(b11) * as_type<float>((sb11 & 0xFFFFu) << 16) + as_type<float>(sb11 & 0xFFFF0000u), xv1);
                    }
                    for (; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                            ulong g_off = ulong(g_idx) * 68ul;

                            device const uchar* tile0 = tiles + row0_base + g_off;
                            uchar4 b0 = *(device const uchar4*)(tile0 + lane_off);
                            uint sb0 = *(device const uint*)(tile0 + 64u);
                            acc0 += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);

                            device const uchar* tile1 = tiles + row1_base + g_off;
                            uchar4 b1 = *(device const uchar4*)(tile1 + lane_off);
                            uint sb1 = *(device const uint*)(tile1 + 64u);
                            acc1 += dot(float4(b1) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv);
                        }
                    }
                    acc0 = simd_sum(acc0);
                    acc1 = simd_sum(acc1);
                    if (simd_lane == 0u) {
                        yOut[row0] = gemv_q8_epilogue(acc0, row0, p.round_q8);
                        yOut[row1] = gemv_q8_epilogue(acc1, row1, p.round_q8);
                    }
                } else {
                    for (uint g = 0u; g < groups; g += 2u) {
                        uint g_idx = g + lane_hi;
                        if (g_idx < groups) {
                            float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                            device const uchar* tile0 = tiles + row0_base + ulong(g_idx) * 68ul;
                            uchar4 b0 = *(device const uchar4*)(tile0 + lane_off);
                            uint sb0 = *(device const uint*)(tile0 + 64u);
                            acc0 += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                        }
                    }
                    acc0 = simd_sum(acc0);
                    if (simd_lane == 0u) {
                        yOut[row0] = gemv_q8_epilogue(acc0, row0, p.round_q8);
                    }
                }
                return;
            }

            bool is_bf0 = (tg_id < p.q8_tgs + p.bf0_tgs);
            uint local_tg = is_bf0 ? (tg_id - p.q8_tgs) : (tg_id - p.q8_tgs - p.bf0_tgs);
            device const ushort* W = is_bf0 ? bf0 : bf1;
            uint M = is_bf0 ? p.m_bf0 : p.m_bf1;
            uint K = p.k;
            uint round_end = is_bf0 ? p.round_bf0 : p.round_bf1;
            device float* yOut = Y + (is_bf0 ? p.y_off_bf0 : p.y_off_bf1);

            uint row0 = local_tg * 16u + simd_id * 4u;
            if (row0 >= M) return;
            ulong row_stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * row_stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + row_stride;
                device const ushort* w2 = w1 + row_stride;
                device const ushort* w3 = w2 + row_stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                uint k = simd_lane * 4u;
                uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    float4 xv0 = *(device const float4*)(X + k);
                    float4 xv1 = *(device const float4*)(X + k + 128u);
                    a0 += dot(bf16x4_to_float4(w0 + k), xv0);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv0);
                    a2 += dot(bf16x4_to_float4(w2 + k), xv0);
                    a3 += dot(bf16x4_to_float4(w3 + k), xv0);
                    a0 += dot(bf16x4_to_float4(w0 + k + 128u), xv1);
                    a1 += dot(bf16x4_to_float4(w1 + k + 128u), xv1);
                    a2 += dot(bf16x4_to_float4(w2 + k + 128u), xv1);
                    a3 += dot(bf16x4_to_float4(w3 + k + 128u), xv1);
                }
                for (; k < K; k += 128u) {
                    float4 xv = *(device const float4*)(X + k);
                    a0 += dot(bf16x4_to_float4(w0 + k), xv);
                    a1 += dot(bf16x4_to_float4(w1 + k), xv);
                    a2 += dot(bf16x4_to_float4(w2 + k), xv);
                    a3 += dot(bf16x4_to_float4(w3 + k), xv);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                a2 = simd_sum(a2);
                a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    yOut[row0]      = (row0      < round_end) ? float(half(a0)) : a0;
                    yOut[row0 + 1u] = (row0 + 1u < round_end) ? float(half(a1)) : a1;
                    yOut[row0 + 2u] = (row0 + 2u < round_end) ? float(half(a2)) : a2;
                    yOut[row0 + 3u] = (row0 + 3u < round_end) ? float(half(a3)) : a3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * row_stride;
                    float acc = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        float4 xv = *(device const float4*)(X + k);
                        acc += dot(bf16x4_to_float4(wRow + k), xv);
                    }
                    acc = simd_sum(acc);
                    if (simd_lane == 0u) {
                        yOut[row] = (row < round_end) ? float(half(acc)) : acc;
                    }
                }
            }
        }

        // BF16 GEMM over [M, K] bf16 weights and [N, K] fp32 activations, [N, M] fp32 out.
        // Same 8-token tile shape as gemm_q8_g64_inline_b8, one row per simdgroup.
        kernel void gemm_bf16(
            device const ushort* W [[buffer(0)]], // [M, K] BF16
            device const float*  X [[buffer(1)]], // [N, K]
            device float*        Y [[buffer(2)]], // [N, M]
            constant uint&       M [[buffer(3)]],
            constant uint&       K [[buffer(4)]],
            constant uint&       N [[buffer(5)]],
            uint2 tg_id    [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint row = tg_id.x * 4u + simd_id;
            uint first_token = tg_id.y * 8u;
            if (row >= M) return;
            device const ushort* wRow = W + ulong(row) * ulong(K);
            bool h0 = first_token < N;
            bool h1 = first_token + 1 < N;
            bool h2 = first_token + 2 < N;
            bool h3 = first_token + 3 < N;
            bool h4 = first_token + 4 < N;
            bool h5 = first_token + 5 < N;
            bool h6 = first_token + 6 < N;
            bool h7 = first_token + 7 < N;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            float a4 = 0.0f, a5 = 0.0f, a6 = 0.0f, a7 = 0.0f;
            bool vec_ok = ((K & 3u) == 0u) && ((ulong(wRow) & 7ul) == 0ul) && ((ulong(X) & 15ul) == 0ul);
            for (uint k = simd_lane * 4u; k < K; k += 128u) {
                float4 wv = vec_ok
                    ? bf16x4_to_float4(wRow + k)
                    : float4(
                        bf16_to_float(wRow[k]),
                        (k + 1u < K) ? bf16_to_float(wRow[k + 1u]) : 0.0f,
                        (k + 2u < K) ? bf16_to_float(wRow[k + 2u]) : 0.0f,
                        (k + 3u < K) ? bf16_to_float(wRow[k + 3u]) : 0.0f
                    );
                uint x_off = k;
                if (h0) a0 += dot(wv, *(device const float4*)(X + ulong(first_token) * K + x_off));
                if (h1) a1 += dot(wv, *(device const float4*)(X + ulong(first_token + 1u) * K + x_off));
                if (h2) a2 += dot(wv, *(device const float4*)(X + ulong(first_token + 2u) * K + x_off));
                if (h3) a3 += dot(wv, *(device const float4*)(X + ulong(first_token + 3u) * K + x_off));
                if (h4) a4 += dot(wv, *(device const float4*)(X + ulong(first_token + 4u) * K + x_off));
                if (h5) a5 += dot(wv, *(device const float4*)(X + ulong(first_token + 5u) * K + x_off));
                if (h6) a6 += dot(wv, *(device const float4*)(X + ulong(first_token + 6u) * K + x_off));
                if (h7) a7 += dot(wv, *(device const float4*)(X + ulong(first_token + 7u) * K + x_off));
            }
            a0 = simd_sum(a0); a1 = simd_sum(a1); a2 = simd_sum(a2); a3 = simd_sum(a3);
            a4 = simd_sum(a4); a5 = simd_sum(a5); a6 = simd_sum(a6); a7 = simd_sum(a7);
            if (simd_lane == 0) {
                if (h0) Y[ulong(first_token) * M + row] = a0;
                if (h1) Y[ulong(first_token + 1u) * M + row] = a1;
                if (h2) Y[ulong(first_token + 2u) * M + row] = a2;
                if (h3) Y[ulong(first_token + 3u) * M + row] = a3;
                if (h4) Y[ulong(first_token + 4u) * M + row] = a4;
                if (h5) Y[ulong(first_token + 5u) * M + row] = a5;
                if (h6) Y[ulong(first_token + 6u) * M + row] = a6;
                if (h7) Y[ulong(first_token + 7u) * M + row] = a7;
            }
        }

        // Fused Q8 HC-up projection [streams * D, K] + FP16 sigmoid read-mix across S=4 streams:
        // Exact bit-for-bit accumulation match with gemv_q8_g64_inline + hc_read_mix_fp16,
        // eliminates 40 KiB scratchHCMixed global write/read and 143 kernel dispatches per token.
        kernel void hc_up_and_read_mix_q8(
            device const uchar* tiles      [[buffer(0)]], // [streams * D, K] inline Q8
            device const float* X          [[buffer(1)]], // [K]
            device float*       normalized [[buffer(2)]], // [streams * D] in-place FP16 round
            device float*       out        [[buffer(3)]], // [D]
            constant uint&      D          [[buffer(4)]],
            constant uint&      streams    [[buffer(5)]],
            constant uint&      K          [[buffer(6)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint col = tg_id * 4u + simd_id;
            if (col >= D) return;
            uint groups = K >> 6;
            ulong row_stride = ulong(groups) * 68ul;
            uint lane_in_g = simd_lane & 15u;
            uint lane_off = lane_in_g * 4u;
            uint lane_hi = simd_lane >> 4;
            uint g_vec = groups & ~3u;
            float invS = 1.0f / float(streams);
            float mix_acc = 0.0f;

            if (K == 320u && streams == 4u) {
                // Register-cache all 320 floats of X in 3 float4 registers once per simdgroup,
                // and compute all 4 streams (idx0..idx3) simultaneously with 0 ULP drift!
                float4 xv0 = *(device const float4*)(X + lane_hi * 64u + lane_off);
                float4 xv1 = *(device const float4*)(X + (2u + lane_hi) * 64u + lane_off);
                float4 xv2 = (lane_hi == 0u) ? *(device const float4*)(X + 4u * 64u + lane_off) : float4(0.0f);

                uint idx0 = col;
                uint idx1 = D + col;
                uint idx2 = 2u * D + col;
                uint idx3 = 3u * D + col;
                ulong b0 = ulong(idx0) * 340ul;
                ulong b1 = ulong(idx1) * 340ul;
                ulong b2 = ulong(idx2) * 340ul;
                ulong b3 = ulong(idx3) * 340ul;
                ulong g0_off = ulong(lane_hi) * 68ul;
                ulong g1_off = ulong(2u + lane_hi) * 68ul;

                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                {
                    device const uchar* t0 = tiles + b0 + g0_off;
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    a0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv0);

                    device const uchar* t1 = tiles + b1 + g0_off;
                    uint sb1 = *(device const uint*)(t1 + 64u);
                    a1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv0);

                    device const uchar* t2 = tiles + b2 + g0_off;
                    uint sb2 = *(device const uint*)(t2 + 64u);
                    a2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv0);

                    device const uchar* t3 = tiles + b3 + g0_off;
                    uint sb3 = *(device const uint*)(t3 + 64u);
                    a3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv0);
                }
                {
                    device const uchar* t0 = tiles + b0 + g1_off;
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    a0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv1);

                    device const uchar* t1 = tiles + b1 + g1_off;
                    uint sb1 = *(device const uint*)(t1 + 64u);
                    a1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv1);

                    device const uchar* t2 = tiles + b2 + g1_off;
                    uint sb2 = *(device const uint*)(t2 + 64u);
                    a2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv1);

                    device const uchar* t3 = tiles + b3 + g1_off;
                    uint sb3 = *(device const uint*)(t3 + 64u);
                    a3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv1);
                }
                if (lane_hi == 0u) {
                    device const uchar* t0 = tiles + b0 + 272ul;
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    a0 += dot(float4(*(device const uchar4*)(t0 + lane_off)) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv2);

                    device const uchar* t1 = tiles + b1 + 272ul;
                    uint sb1 = *(device const uint*)(t1 + 64u);
                    a1 += dot(float4(*(device const uchar4*)(t1 + lane_off)) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv2);

                    device const uchar* t2 = tiles + b2 + 272ul;
                    uint sb2 = *(device const uint*)(t2 + 64u);
                    a2 += dot(float4(*(device const uchar4*)(t2 + lane_off)) * as_type<float>((sb2 & 0xFFFFu) << 16) + as_type<float>(sb2 & 0xFFFF0000u), xv2);

                    device const uchar* t3 = tiles + b3 + 272ul;
                    uint sb3 = *(device const uint*)(t3 + 64u);
                    a3 += dot(float4(*(device const uchar4*)(t3 + lane_off)) * as_type<float>((sb3 & 0xFFFFu) << 16) + as_type<float>(sb3 & 0xFFFF0000u), xv2);
                }
                a0 = simd_sum(a0);
                a1 = simd_sum(a1);
                a2 = simd_sum(a2);
                a3 = simd_sum(a3);
                if (simd_lane == 0u) {
                    float accs[4] = {a0, a1, a2, a3};
                    uint idxs[4] = {idx0, idx1, idx2, idx3};
                    for (uint s = 0; s < 4u; ++s) {
                        float m = float(half(accs[s]));
                        float g_val = float(half(1.0f / (1.0f + exp(-m))));
                        float n = float(half(normalized[idxs[s]]));
                        normalized[idxs[s]] = n;
                        mix_acc += g_val * n * invS;
                    }
                    out[col] = float(half(mix_acc));
                }
                return;
            }

            for (uint s = 0; s < streams; ++s) {
                uint idx = s * D + col;
                ulong row_base = ulong(idx) * row_stride;
                float acc = 0.0f;
                uint g = 0;
                for (; g < g_vec; g += 4) {
                    uint g0 = g + lane_hi;
                    uint g1 = g + 2u + lane_hi;
                    float4 xv0 = *(device const float4*)(X + g0 * 64u + lane_off);
                    float4 xv1 = *(device const float4*)(X + g1 * 64u + lane_off);
                    device const uchar* t0 = tiles + row_base + ulong(g0) * 68ul;
                    uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                    uint sb0 = *(device const uint*)(t0 + 64u);
                    device const uchar* t1 = tiles + row_base + ulong(g1) * 68ul;
                    uchar4 b1 = *(device const uchar4*)(t1 + lane_off);
                    uint sb1 = *(device const uint*)(t1 + 64u);
                    acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv0);
                    acc += dot(float4(b1) * as_type<float>((sb1 & 0xFFFFu) << 16) + as_type<float>(sb1 & 0xFFFF0000u), xv1);
                }
                for (; g < groups; g += 2) {
                    uint g_idx = g + lane_hi;
                    if (g_idx < groups) {
                        float4 xv = *(device const float4*)(X + g_idx * 64u + lane_off);
                        device const uchar* t0 = tiles + row_base + ulong(g_idx) * 68ul;
                        uchar4 b0 = *(device const uchar4*)(t0 + lane_off);
                        uint sb0 = *(device const uint*)(t0 + 64u);
                        acc += dot(float4(b0) * as_type<float>((sb0 & 0xFFFFu) << 16) + as_type<float>(sb0 & 0xFFFF0000u), xv);
                    }
                }
                acc = simd_sum(acc);
                if (simd_lane == 0u) {
                    float m = float(half(acc));
                    float g_val = float(half(1.0f / (1.0f + exp(-m))));
                    float n = float(half(normalized[idx]));
                    normalized[idx] = n;
                    mix_acc += g_val * n * invS;
                }
            }
            if (simd_lane == 0u) {
                out[col] = float(half(mix_acc));
            }
        }

        kernel void write_u64_ticket(
            device atomic_uint* dst [[buffer(0)]],
            constant ulong&     val [[buffer(1)]],
            uint gid [[thread_position_in_grid]]
        ) {
            if (gid == 0u) {
                threadgroup_barrier(mem_flags::mem_device);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
                atomic_store_explicit(dst, uint(val & 0xFFFFFFFFul), memory_order_relaxed);
                atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            }
        }

        // 0-ULP IEEE bit-exact single-dispatch PLE decode kernel (4 threadgroups = 4 streams, 256 threads/TG,
        // exact sequential 0..<2560 accumulation + 1.0f/precise::sqrt + precise::exp matching CPU reference).
        kernel void ple_exact_decode_fp16(
            device float*        wide     [[buffer(0)]], // [S * D] in-place
            device const float*  pleOut   [[buffer(1)]], // [S * D + D] (key = [0..S*D], val = [S*D..S*D+D])
            device const ushort* nkBF16   [[buffer(2)]], // [S * D]
            device const ushort* nqBF16   [[buffer(3)]], // [S * D]
            device const ushort* ncBF16   [[buffer(4)]], // [S * D]
            device const ushort* cwBF16   [[buffer(5)]], // [S * D * 4]
            device const float*  hist     [[buffer(6)]], // [9 * S * D]
            device float*        nextHist [[buffer(7)]], // [9 * S * D]
            constant uint&       D        [[buffer(8)]],
            constant uint&       S        [[buffer(9)]],
            uint s   [[threadgroup_position_in_grid]],
            uint tid [[thread_index_in_threadgroup]]
        ) {
            #pragma clang fp contract(off)
            if (s >= S) return;
            uint wideDim = S * D;
            uint base = s * D;
            device const float* keyPtr = pleOut;
            device const float* valPtr = pleOut + wideDim;
            threadgroup float s_buf0[2560];
            threadgroup float s_buf1[2560];
            threadgroup float s_sc0;
            threadgroup float s_sc1;

            for (uint c = tid; c < D; c += 256u) {
                float kv = keyPtr[base + c];
                float qv = float(half(wide[base + c]));
                s_buf0[c] = kv * kv;
                s_buf1[c] = qv * qv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sumK = 0.0f;
                for (uint c = 0u; c < D; ++c) sumK += s_buf0[c];
                s_sc0 = 1.0f / precise::sqrt(sumK / float(D) + 1e-6f);
            } else if (tid == 32u) {
                float sumQ = 0.0f;
                for (uint c = 0u; c < D; ++c) sumQ += s_buf1[c];
                s_sc1 = 1.0f / precise::sqrt(sumQ / float(D) + 1e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scK = s_sc0;
            float scQ = s_sc1;

            for (uint c = tid; c < D; c += 256u) {
                uint idx = base + c;
                float kn = float(half(keyPtr[idx] * scK * bf16_to_float(nkBF16[idx])));
                float qn = float(half(float(half(wide[idx])) * scQ * bf16_to_float(nqBF16[idx])));
                s_buf0[c] = kn * qn;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float dot = 0.0f;
                for (uint c = 0u; c < D; ++c) dot += s_buf0[c];
                float score = float(half(dot / precise::sqrt(float(D))));
                float root = precise::sqrt(max(fabs(score), 1e-6f));
                s_sc0 = float(half(1.0f / (1.0f + precise::exp(-(score < 0.0f ? -root : root)))));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float gate = s_sc0;

            for (uint c = tid; c < D; c += 256u) {
                float gv = float(half(valPtr[c] * gate));
                s_buf0[c] = gv;
                s_buf1[c] = gv * gv;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0u) {
                float sumG = 0.0f;
                for (uint c = 0u; c < D; ++c) sumG += s_buf1[c];
                s_sc0 = 1.0f / precise::sqrt(sumG / float(D) + 1e-6f);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float scG = s_sc0;

            for (uint c = tid; c < D; c += 256u) {
                uint ch = base + c;
                float gv = s_buf0[c];
                float normVal = float(half(gv * scG * bf16_to_float(ncBF16[ch])));
                for (uint r = 0u; r < 8u; ++r) {
                    nextHist[r * wideDim + ch] = hist[(r + 1u) * wideDim + ch];
                }
                nextHist[8u * wideDim + ch] = float(half(normVal));
                float v = bf16_to_float(cwBF16[ch * 4u]) * float(half(hist[ch]));
                v += bf16_to_float(cwBF16[ch * 4u + 1u]) * float(half(hist[3u * wideDim + ch]));
                v += bf16_to_float(cwBF16[ch * 4u + 2u]) * float(half(hist[6u * wideDim + ch]));
                v += bf16_to_float(cwBF16[ch * 4u + 3u]) * normVal;
                half activated = half(v / (1.0f + precise::exp(-v)));
                half first = half(float(half(wide[ch])) + gv);
                wide[ch] = float(half(float(first) + float(activated)));
            }
        }

        // -------------------------------------------------------------------------
        // Indirect / Buffer-Driven MoE & Speculative Lookahead Kernels for Mega-CB Decode
        // -------------------------------------------------------------------------
        // Reads `numSlots` from a device uint buffer (`numSlotsBuf[0]`) instead of `setBytes`
        // so a pre-committed multi-layer Mega-CB can dynamically run Hit (`10` slots) or Miss (`0..9` slots).
        kernel void moe_fused10_down_accum_q4_dyn(
            device const uchar*          slab        [[buffer(0)]],
            device const FusedSliceDesc* descs       [[buffer(1)]],
            device const float*          hidden      [[buffer(2)]],
            device float*                outVec      [[buffer(3)]],
            device const uint*           numSlotsBuf [[buffer(4)]],
            constant uint&               outDim      [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint numSlots = numSlotsBuf[0];
            uint out_row = tg_id * 16u + simd_id * 4u;
            if (numSlots == 0u || out_row >= outDim) return;
            bool full4 = (out_row + 3u < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0u; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                ulong row_bytes = ulong(groups) * 36ul;
                device const uchar* r0 = slab + d.downByteOffset + ulong(out_row) * row_bytes;
                device const float* h_ptr = hidden + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    device const uchar* r1 = r0 + row_bytes;
                    device const uchar* r2 = r1 + row_bytes;
                    device const uchar* r3 = r2 + row_bytes;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            ulong g_off = ulong(g_idx) * 36ul;
                            uint h_off = g_idx * 64u + lane_in_g * 8u;
                            float4 h0 = *(device const float4*)(h_ptr + h_off);
                            float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);

                            device const uchar* dt0 = r0 + g_off;
                            uint dw0 = *(device const uint*)(dt0 + lane_in_g * 4u);
                            uint sb0 = *(device const uint*)(dt0 + 32u);
                            float sc0 = as_type<float>((sb0 & 0xFFFFu) << 16), bi0 = as_type<float>(sb0 & 0xFFFF0000u);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            device const uchar* dt1 = r1 + g_off;
                            uint dw1 = *(device const uint*)(dt1 + lane_in_g * 4u);
                            uint sb1 = *(device const uint*)(dt1 + 32u);
                            float sc1 = as_type<float>((sb1 & 0xFFFFu) << 16), bi1 = as_type<float>(sb1 & 0xFFFF0000u);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            device const uchar* dt2 = r2 + g_off;
                            uint dw2 = *(device const uint*)(dt2 + lane_in_g * 4u);
                            uint sb2 = *(device const uint*)(dt2 + 32u);
                            float sc2 = as_type<float>((sb2 & 0xFFFFu) << 16), bi2 = as_type<float>(sb2 & 0xFFFF0000u);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            device const uchar* dt3 = r3 + g_off;
                            uint dw3 = *(device const uint*)(dt3 + lane_in_g * 4u);
                            uint sb3 = *(device const uint*)(dt3 + 32u);
                            float sc3 = as_type<float>((sb3 & 0xFFFFu) << 16), bi3 = as_type<float>(sb3 & 0xFFFF0000u);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0u) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
                    for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                        device const uchar* rp = r0 + ulong(r) * row_bytes;
                        float ds = 0.0f;
                        for (uint g = 0u; g < groups; g += 4u) {
                            uint g_idx = g + lane_grp;
                            if (g_idx < groups) {
                                device const uchar* dt = rp + ulong(g_idx) * 36ul;
                                uint dw = *(device const uint*)(dt + lane_in_g * 4u);
                                uint sb = *(device const uint*)(dt + 32u);
                                float sc = as_type<float>((sb & 0xFFFFu) << 16), bi = as_type<float>(sb & 0xFFFF0000u);
                                uint h_off = g_idx * 64u + lane_in_g * 8u;
                                float4 h0 = *(device const float4*)(h_ptr + h_off);
                                float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);
                                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                            }
                        }
                        ds = simd_sum(ds);
                        if (simd_lane == 0u) {
                            if (r == 0u) total0 += d.routingWeight * ds;
                            else if (r == 1u) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0u) {
                outVec[out_row] = total0;
                if (out_row + 1u < outDim) outVec[out_row + 1u] = total1;
                if (out_row + 2u < outDim) outVec[out_row + 2u] = total2;
                if (out_row + 3u < outDim) outVec[out_row + 3u] = total3;
            }
        }

        kernel void moe_fused10_down_accum_q4_planar_dyn(
            device const uchar*          slab        [[buffer(0)]],
            device const FusedSliceDesc* descs       [[buffer(1)]],
            device const float*          hidden      [[buffer(2)]],
            device float*                outVec      [[buffer(3)]],
            device const uint*           numSlotsBuf [[buffer(4)]],
            constant uint&               outDim      [[buffer(5)]],
            uint tg_id     [[threadgroup_position_in_grid]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            uint numSlots = numSlotsBuf[0];
            uint out_row = tg_id * 16u + simd_id * 4u;
            if (numSlots == 0u || out_row >= outDim) return;
            bool full4 = (out_row + 3u < outDim);

            float total0 = 0.0f, total1 = 0.0f, total2 = 0.0f, total3 = 0.0f;
            uint lane_in_g = simd_lane & 7u;
            uint lane_grp = simd_lane >> 3;
            for (uint slot = 0u; slot < numSlots; ++slot) {
                FusedSliceDesc d = descs[slot];
                uint groups = d.channelCount >> 6;
                uint nt_gu = 2u * d.channelCount * (outDim >> 6);
                uint nt = nt_gu + outDim * groups;
                device const uchar* base_ptr = slab + d.gateUpByteOffset;
                device const uchar* meta_ptr = base_ptr + (ulong(nt) << 5);
                device const float* h_ptr = hidden + d.hiddenOffset;

                float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
                if (full4) {
                    uint t0_base = nt_gu + out_row * groups;
                    uint t1_base = t0_base + groups;
                    uint t2_base = t1_base + groups;
                    uint t3_base = t2_base + groups;
                    for (uint g = 0u; g < groups; g += 4u) {
                        uint g_idx = g + lane_grp;
                        if (g_idx < groups) {
                            uint h_off = g_idx * 64u + lane_in_g * 8u;
                            float4 h0 = *(device const float4*)(h_ptr + h_off);
                            float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);

                            uint td0 = t0_base + g_idx;
                            uint dw0 = *(device const uint*)(base_ptr + (ulong(td0) << 5) + lane_in_g * 4u);
                            float sc0, bi0; load_planar_sb(meta_ptr, nt, td0, sc0, bi0);
                            d0 += dot(float4(float(dw0 & 0xFu), float((dw0 >> 4) & 0xFu), float((dw0 >> 8) & 0xFu), float((dw0 >> 12) & 0xFu)) * sc0 + bi0, h0)
                                + dot(float4(float((dw0 >> 16) & 0xFu), float((dw0 >> 20) & 0xFu), float((dw0 >> 24) & 0xFu), float((dw0 >> 28) & 0xFu)) * sc0 + bi0, h1);

                            uint td1 = t1_base + g_idx;
                            uint dw1 = *(device const uint*)(base_ptr + (ulong(td1) << 5) + lane_in_g * 4u);
                            float sc1, bi1; load_planar_sb(meta_ptr, nt, td1, sc1, bi1);
                            d1 += dot(float4(float(dw1 & 0xFu), float((dw1 >> 4) & 0xFu), float((dw1 >> 8) & 0xFu), float((dw1 >> 12) & 0xFu)) * sc1 + bi1, h0)
                                + dot(float4(float((dw1 >> 16) & 0xFu), float((dw1 >> 20) & 0xFu), float((dw1 >> 24) & 0xFu), float((dw1 >> 28) & 0xFu)) * sc1 + bi1, h1);

                            uint td2 = t2_base + g_idx;
                            uint dw2 = *(device const uint*)(base_ptr + (ulong(td2) << 5) + lane_in_g * 4u);
                            float sc2, bi2; load_planar_sb(meta_ptr, nt, td2, sc2, bi2);
                            d2 += dot(float4(float(dw2 & 0xFu), float((dw2 >> 4) & 0xFu), float((dw2 >> 8) & 0xFu), float((dw2 >> 12) & 0xFu)) * sc2 + bi2, h0)
                                + dot(float4(float((dw2 >> 16) & 0xFu), float((dw2 >> 20) & 0xFu), float((dw2 >> 24) & 0xFu), float((dw2 >> 28) & 0xFu)) * sc2 + bi2, h1);

                            uint td3 = t3_base + g_idx;
                            uint dw3 = *(device const uint*)(base_ptr + (ulong(td3) << 5) + lane_in_g * 4u);
                            float sc3, bi3; load_planar_sb(meta_ptr, nt, td3, sc3, bi3);
                            d3 += dot(float4(float(dw3 & 0xFu), float((dw3 >> 4) & 0xFu), float((dw3 >> 8) & 0xFu), float((dw3 >> 12) & 0xFu)) * sc3 + bi3, h0)
                                + dot(float4(float((dw3 >> 16) & 0xFu), float((dw3 >> 20) & 0xFu), float((dw3 >> 24) & 0xFu), float((dw3 >> 28) & 0xFu)) * sc3 + bi3, h1);
                        }
                    }
                    d0 = simd_sum(d0); d1 = simd_sum(d1); d2 = simd_sum(d2); d3 = simd_sum(d3);
                    if (simd_lane == 0u) {
                        total0 += d.routingWeight * d0;
                        total1 += d.routingWeight * d1;
                        total2 += d.routingWeight * d2;
                        total3 += d.routingWeight * d3;
                    }
                } else {
                    for (uint r = 0u; r < 4u && (out_row + r) < outDim; ++r) {
                        uint tr_base = nt_gu + (out_row + r) * groups;
                        float ds = 0.0f;
                        for (uint g = 0u; g < groups; g += 4u) {
                            uint g_idx = g + lane_grp;
                            if (g_idx < groups) {
                                uint td = tr_base + g_idx;
                                uint dw = *(device const uint*)(base_ptr + (ulong(td) << 5) + lane_in_g * 4u);
                                float sc, bi; load_planar_sb(meta_ptr, nt, td, sc, bi);
                                uint h_off = g_idx * 64u + lane_in_g * 8u;
                                float4 h0 = *(device const float4*)(h_ptr + h_off);
                                float4 h1 = *(device const float4*)(h_ptr + h_off + 4u);
                                ds += dot(float4(float(dw & 0xFu), float((dw >> 4) & 0xFu), float((dw >> 8) & 0xFu), float((dw >> 12) & 0xFu)) * sc + bi, h0)
                                    + dot(float4(float((dw >> 16) & 0xFu), float((dw >> 20) & 0xFu), float((dw >> 24) & 0xFu), float((dw >> 28) & 0xFu)) * sc + bi, h1);
                            }
                        }
                        ds = simd_sum(ds);
                        if (simd_lane == 0u) {
                            if (r == 0u) total0 += d.routingWeight * ds;
                            else if (r == 1u) total1 += d.routingWeight * ds;
                            else total2 += d.routingWeight * ds;
                        }
                    }
                }
            }
            if (simd_lane == 0u) {
                outVec[out_row] = total0;
                if (out_row + 1u < outDim) outVec[out_row + 1u] = total1;
                if (out_row + 2u < outDim) outVec[out_row + 2u] = total2;
                if (out_row + 3u < outDim) outVec[out_row + 3u] = total3;
            }
        }

        // Reads routing weights from device memory (`weightsBuf`) so `moe_canonical_reduce_shared`
        // can be pre-encoded in a multi-layer Mega-CB and populated dynamically by CPU on miss layers!
        kernel void moe_canonical_reduce_shared_dyn(
            device const float* perSlotOut [[buffer(0)]],
            device const float* sharedDown [[buffer(1)]],
            device float*       outVec     [[buffer(2)]],
            device const float* weightsBuf [[buffer(3)]],
            device const uint*  slotsBuf   [[buffer(4)]],
            constant uint&      outDim     [[buffer(5)]],
            uint out_row [[thread_position_in_grid]]
        ) {
            uint totalSlots = slotsBuf[0];
            if (totalSlots == 0u || out_row >= outDim) return;
            float total = 0.0f;
            for (uint slot = 0u; slot < totalSlots; ++slot) {
                total += weightsBuf[slot] * perSlotOut[ulong(slot) * outDim + out_row];
            }
            outVec[out_row] = total + sharedDown[out_row];
        }

        // Speculative 1-step lookahead Grouped RMSNorm (`spec.router.(L+1)` ONLY — never mutates `wideResidual`!):
        // incorporates Layer L's local TP4 MoE partial (`moePartial` or resident+shared partial) scaled by `alpha`
        // (`w_est = float(half(wide[base+i] + alpha * inj * partial[i]))`) before normalizing with Layer L+1's `mlpNorm`.
        kernel void hc_spec_lookahead_rms_norm(
            device const float*  wide    [[buffer(0)]], // [S * D] read-only!
            device const float*  partial [[buffer(1)]], // [D] Layer L local MoE partial
            device const float*  logits  [[buffer(2)]], // [S] Layer L mlpInjectLogits
            device const ushort* gamma   [[buffer(3)]], // BF16 [S * D] Layer L+1 mlpNorm
            device float*        out     [[buffer(4)]], // [S * D] scratchSpecMLPNorm
            constant uint&       D       [[buffer(5)]],
            constant uint&       streams [[buffer(6)]],
            constant float&      eps     [[buffer(7)]],
            constant float&      alpha   [[buffer(8)]],
            uint stream_id [[threadgroup_position_in_grid]],
            uint tid       [[thread_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]],
            uint simd_id   [[simdgroup_index_in_threadgroup]]
        ) {
            if (stream_id >= streams) return;
            threadgroup float s_part[8];
            uint base = stream_id * D;
            float v_logit = float(half(logits[stream_id])) / float(streams);
            float inj = alpha * float(half(2.0f / (1.0f + exp(-v_logit))));
            float sumsq = 0.0f;
            if (D == 2560u) {
                float w_reg[10];
                for (uint step = 0u; step < 10u; ++step) {
                    uint i = tid + step * 256u;
                    float w = float(half(fma(partial[i], inj, wide[base + i])));
                    w_reg[step] = w;
                    sumsq = fma(w, w, sumsq);
                }
                sumsq = simd_sum(sumsq);
                if (simd_lane == 0u) s_part[simd_id] = sumsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float s = 0.0f;
                    for (uint k = 0u; k < 8u; ++k) s += s_part[k];
                    s_part[0] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_rms = rsqrt(s_part[0] / float(D) + eps);
                for (uint step = 0u; step < 10u; ++step) {
                    uint i = tid + step * 256u;
                    out[base + i] = w_reg[step] * inv_rms * bf16_to_float(gamma[base + i]);
                }
            } else {
                for (uint i = tid; i < D; i += 256u) {
                    float w = float(half(fma(partial[i], inj, wide[base + i])));
                    sumsq = fma(w, w, sumsq);
                }
                sumsq = simd_sum(sumsq);
                if (simd_lane == 0u) s_part[simd_id] = sumsq;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (tid == 0u) {
                    float s = 0.0f;
                    for (uint k = 0u; k < 8u; ++k) s += s_part[k];
                    s_part[0] = s;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                float inv_rms = rsqrt(s_part[0] / float(D) + eps);
                for (uint i = tid; i < D; i += 256u) {
                    float w = float(half(fma(partial[i], inj, wide[base + i])));
                    out[base + i] = w * inv_rms * bf16_to_float(gamma[base + i]);
                }
            }
        }

        // Lightweight resident+shared partial estimator for Hit/Miss lookahead (`spec.router.(L+1)` ONLY):
        // When `numResBuf[0] == 0xFFFFFFFFu` (Hit path), copies `hitPartialOut[out_row]` (already routed + shared);
        // otherwise (Miss Wave 1) sums `numRes` resident `perSlotOut` vectors + `sharedDown`.
        kernel void moe_partial_estimate_for_spec(
            device const FusedSliceDesc* descs         [[buffer(0)]],
            device const float*          perSlotOut    [[buffer(1)]],
            device const float*          sharedDown    [[buffer(2)]],
            device float*                estOut        [[buffer(3)]],
            device const uint*           numResBuf     [[buffer(4)]],
            device const float*          hitPartialOut [[buffer(5)]],
            constant uint&               outDim        [[buffer(6)]],
            uint out_row [[thread_position_in_grid]]
        ) {
            if (out_row >= outDim) return;
            uint n = numResBuf[0];
            if (n == 0xFFFFFFFFu) {
                estOut[out_row] = hitPartialOut[out_row];
                return;
            }
            float total = sharedDown[out_row];
            for (uint s = 0u; s < n; ++s) {
                FusedSliceDesc d = descs[s];
                total = fma(d.routingWeight, perSlotOut[ulong(d.pad) * outDim + out_row], total);
            }
            estOut[out_row] = total;
        }
        """
}
