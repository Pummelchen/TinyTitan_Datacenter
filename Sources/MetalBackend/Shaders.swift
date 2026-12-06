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

    // -------------------------------------------------------------------------
    // M2-1: Inline Group-64 Q8 GEMV (68 bytes per 64 weights: 16x uint32 + bf16 scale + bf16 bias)
    // 2 output rows per simdgroup (32 threads), 8 rows per threadgroup (128 threads).
    // -------------------------------------------------------------------------
    kernel void gemv_q8_g64_inline(
        device const uchar*  tiles  [[buffer(0)]],
        device const float*  X      [[buffer(1)]],
        device float*        Y      [[buffer(2)]],
        constant uint&       M      [[buffer(3)]],
        constant uint&       K      [[buffer(4)]],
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
            for (uint g = 0; g < groups; g += 2) {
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
                Y[row0] = acc0;
                Y[row1] = acc1;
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
            if (simd_lane == 0) Y[row0] = acc0;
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
        for (uint g = 0; g < groups; g += 4) {
            uint g_idx = g + (simd_lane >> 3);
            if (g_idx < groups) {
                uint lane_in_g = simd_lane & 7;
                uint x_off = g_idx * 64 + lane_in_g * 8;
                float4 x0 = *(device const float4*)(X + x_off);
                float4 x1 = *(device const float4*)(X + x_off + 4);

                device const uchar* gt = gate_base + ulong(g_idx) * 36ul;
                uint gw = *(device const uint*)(gt + lane_in_g * 4);
                float gsc = bf16_to_float(*(device const ushort*)(gt + 32));
                float gbi = bf16_to_float(*(device const ushort*)(gt + 34));
                float4 gw0 = float4(float(gw & 0xFu), float((gw >> 4) & 0xFu), float((gw >> 8) & 0xFu), float((gw >> 12) & 0xFu)) * gsc + gbi;
                float4 gw1 = float4(float((gw >> 16) & 0xFu), float((gw >> 20) & 0xFu), float((gw >> 24) & 0xFu), float((gw >> 28) & 0xFu)) * gsc + gbi;
                acc_g += dot(gw0, x0) + dot(gw1, x1);

                device const uchar* ut = up_base + ulong(g_idx) * 36ul;
                uint uw = *(device const uint*)(ut + lane_in_g * 4);
                float usc = bf16_to_float(*(device const ushort*)(ut + 32));
                float ubi = bf16_to_float(*(device const ushort*)(ut + 34));
                float4 uw0 = float4(float(uw & 0xFu), float((uw >> 4) & 0xFu), float((uw >> 8) & 0xFu), float((uw >> 12) & 0xFu)) * usc + ubi;
                float4 uw1 = float4(float((uw >> 16) & 0xFu), float((uw >> 20) & 0xFu), float((uw >> 24) & 0xFu), float((uw >> 28) & 0xFu)) * usc + ubi;
                acc_u += dot(uw0, x0) + dot(uw1, x1);
            }
        }
        acc_g = simd_sum(acc_g);
        acc_u = simd_sum(acc_u);
        if (simd_lane == 0) {
            hidden[d.hiddenOffset + row] = silu_f(acc_g) * acc_u;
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

        threadgroup float s_scaled[128 * 32];
        threadgroup float k_sh[128];
        threadgroup float q_sh[128];

        uint qk_base = (h / qkRep) * Dk;
        for (uint i = tid; i < Dk; i += 32) {
            k_sh[i] = k[qk_base + i];
            q_sh[i] = q[qk_base + i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (j >= Dv) return;

        float g = decay[h];
        float b = beta[h];
        uint s_base = (h * Dk) * Dv + j;

        // Single-DRAM-read pass: cache state*g in bank-conflict-free threadgroup SRAM (16 KiB/TG).
        float pred = 0.0f;
        for (uint i = 0; i < Dk; ++i) {
            float sg = state[s_base + i * Dv] * g;
            s_scaled[i * 32 + tid] = sg;
            pred = fma(sg, k_sh[i], pred);
        }
        float delta = (v[h * Dv + j] - pred) * b;
        float out_j = 0.0f;
        for (uint i = 0; i < Dk; ++i) {
            uint idx = s_base + i * Dv;
            float s_ij = fma(k_sh[i], delta, s_scaled[i * 32 + tid]);
            state[idx] = s_ij;
            out_j = fma(s_ij, q_sh[i], out_j);
        }
        y[h * Dv + j] = out_j;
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

        threadgroup float kMin[8], kMax[8], vMin[8], vMax[8];
        threadgroup float ks, kb, vs, vb;
        uint groups = (headDim + 63u) >> 6;
        for (uint group = 0; group < groups; ++group) {
            float kLo = INFINITY, kHi = -INFINITY, vLo = INFINITY, vHi = -INFINITY;
            for (uint d = tid; d < 64; d += 256) {
                uint i = group * 64 + d;
                if (i < headDim) {
                    float kv = k[base + i];
                    float vv = v[base + i];
                    kLo = min(kLo, kv); kHi = max(kHi, kv);
                    vLo = min(vLo, vv); vHi = max(vHi, vv);
                }
            }
            kLo = simd_min(kLo); kHi = simd_max(kHi);
            vLo = simd_min(vLo); vHi = simd_max(vHi);
            if (lane == 0) {
                kMin[simd] = kLo; kMax[simd] = kHi;
                vMin[simd] = vLo; vMax[simd] = vHi;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            uint affineIndex = (pos * Hkv + localHead) * groups + group;
            if (tid == 0) {
                for (uint s = 1; s < 8; ++s) {
                    kLo = min(kLo, kMin[s]); kHi = max(kHi, kMax[s]);
                    vLo = min(vLo, vMin[s]); vHi = max(vHi, vMax[s]);
                }
                ks = float(half(kHi > kLo ? (kHi - kLo) / 255.0f : 0.0f));
                kb = float(half(kLo));
                vs = float(half(vHi > vLo ? (vHi - vLo) / 255.0f : 0.0f));
                vb = float(half(vLo));
                kScales[affineIndex] = half(ks); kBiases[affineIndex] = half(kb);
                vScales[affineIndex] = half(vs); vBiases[affineIndex] = half(vb);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            ulong dst = (ulong(pos) * ulong(Hkv) + ulong(localHead)) * ulong(headDim);
            for (uint d = tid; d < 64; d += 256) {
                uint i = group * 64 + d;
                if (i < headDim) {
                    kCache[dst + i] = ks > 0.0f ? uchar(rint(clamp((k[base + i] - kb) / ks, 0.0f, 255.0f))) : 0u;
                    vCache[dst + i] = vs > 0.0f ? uchar(rint(clamp((v[base + i] - vb) / vs, 0.0f, 255.0f))) : 0u;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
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
        device const half*  qIdx     [[buffer(0)]],
        device const half*  pooled   [[buffer(1)]],
        device const half*  raw      [[buffer(2)]],
        device const ushort* qNorm   [[buffer(3)]],
        device const ushort* kNorm   [[buffer(4)]],
        device float*       scores   [[buffer(5)]],
        constant uint&      finalized [[buffer(6)]],
        constant uint&      rawCount [[buffer(7)]],
        constant uint&      position [[buffer(8)]],
        constant uint&      H        [[buffer(9)]],
        constant uint&      D        [[buffer(10)]],
        constant uint&      ratio    [[buffer(11)]],
        constant float&     theta    [[buffer(12)]],
        constant float&     eps      [[buffer(13)]],
        uint block [[threadgroup_position_in_grid]]
    ) {
        uint blocks = finalized + (rawCount > 0u ? 1u : 0u);
        if (block >= blocks) return;
        float q[512];
        for (uint h = 0; h < H; ++h) {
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
        uint qh   [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]],
        uint sg   [[simdgroup_index_in_threadgroup]]
    ) {
        if (qh >= Hq) return;
        uint kvh = (qh * Hkv) / Hq;
        uint groups = (headDim + 63u) >> 6;
        uint qBase = qh * 2 * headDim;
        float invSqrtD = rsqrt(float(headDim));
        threadgroup float sg_partial[2];
        threadgroup float m_running, l_running, w_cur, rescale_prev;
        float q_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint slot = 0, d = tid; d < headDim; d += 64, ++slot) {
            q_reg[slot] = queryGate[qBase + d];
        }
        if (tid == 0) { m_running = -INFINITY; l_running = 0.0f; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint pos = 0; pos < visible; ++pos) {
            if (keep[pos] == 0u) continue;
            ulong kvBase = (ulong(pos) * ulong(Hkv) + ulong(kvh)) * ulong(headDim);
            uint affineBase = (pos * Hkv + kvh) * groups;
            float dot_p = 0.0f;
            for (uint slot = 0, d = tid; d < headDim; d += 64, ++slot) {
                uint affine = affineBase + slot;
                float key = float(kCache[kvBase + d]) * float(kScales[affine]) + float(kBiases[affine]);
                dot_p = fma(q_reg[slot], key, dot_p);
            }
            float sg_sum = simd_sum(dot_p);
            if (lane == 0) sg_partial[sg] = sg_sum;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float score = (sg_partial[0] + sg_partial[1]) * invSqrtD;
                float nextM = max(m_running, score);
                rescale_prev = exp(m_running - nextM);
                w_cur = exp(score - nextM);
                l_running = l_running * rescale_prev + w_cur;
                m_running = nextM;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint slot = 0, d = tid; d < headDim; d += 64, ++slot) {
                uint affine = affineBase + slot;
                float value = float(vCache[kvBase + d]) * float(vScales[affine]) + float(vBiases[affine]);
                acc[slot] = fma(acc[slot], rescale_prev, w_cur * value);
            }
        }
        float invL = l_running > 0.0f ? 1.0f / l_running : 0.0f;
        for (uint slot = 0, d = tid; d < headDim; d += 64, ++slot) {
            float gate = sigmoid_f(queryGate[qBase + headDim + d]);
            out[qh * headDim + d] = acc[slot] * invL * gate;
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

    kernel void gemv_bf16(
        device const ushort* W [[buffer(0)]], // [M, K] BF16
        device const float*  x [[buffer(1)]], // [K]
        device float*        y [[buffer(2)]], // [M]
        constant uint&       M [[buffer(3)]],
        constant uint&       K [[buffer(4)]],
        uint tgid      [[threadgroup_position_in_grid]],
        uint simd_id   [[simdgroup_index_in_threadgroup]],
        uint simd_lane [[thread_index_in_simdgroup]]
    ) {
        uint row = tgid * 4 + simd_id;
        if (row >= M) return;
        device const ushort* wRow = W + ulong(row) * ulong(K);
        float acc = 0.0f;
        for (uint k = simd_lane; k < K; k += 32) {
            acc = fma(bf16_to_float(wRow[k]), x[k], acc);
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) y[row] = acc;
    }
    """
}
