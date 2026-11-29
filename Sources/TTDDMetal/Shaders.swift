import Foundation

/// Plan V3 Metal Shading Language kernels (M2-1, M2-2, M2-3).
internal enum TTDDMetalShaders {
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
    // 1 simdgroup (32 threads) per output row, 4 rows per threadgroup (128 threads).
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
        uint row = tg_id * 4 + simd_id;
        if (row >= M) return;
        uint groups = K >> 6;
        ulong row_base = ulong(row) * ulong(groups) * 68ul;

        float acc = 0.0f;
        for (uint g = 0; g < groups; g += 2) {
            uint g_idx = g + (simd_lane >> 4);
            if (g_idx < groups) {
                uint lane_in_g = simd_lane & 15;
                device const uchar* tile = tiles + row_base + ulong(g_idx) * 68ul;
                uint word = *(device const uint*)(tile + lane_in_g * 4);
                float sc = bf16_to_float(*(device const ushort*)(tile + 64));
                float bi = bf16_to_float(*(device const ushort*)(tile + 66));
                uint x_off = g_idx * 64 + lane_in_g * 4;
                float4 xv = *(device const float4*)(X + x_off);
                float4 wv = float4(
                    float(word & 0xFFu),
                    float((word >> 8) & 0xFFu),
                    float((word >> 16) & 0xFFu),
                    float((word >> 24) & 0xFFu)
                ) * sc + bi;
                acc += dot(wv, xv);
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) Y[row] = acc;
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
        uint out_row = tg_id * 4 + simd_id;
        if (out_row >= outDim) return;

        float total = 0.0f;
        // Fixed top-k slot order 0..<numSlots for canonical accumulation
        for (uint slot = 0; slot < numSlots; ++slot) {
            FusedSliceDesc d = descs[slot];
            uint groups = d.channelCount >> 6; // 2 or 3
            ulong row_bytes = ulong(groups) * 36ul;
            device const uchar* row_ptr = slab + d.downByteOffset + ulong(out_row) * row_bytes;
            device const float* h_ptr = hidden + d.hiddenOffset;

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
            out[base + i] = normed * sigmoid_f(z[base + i]);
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
            out[base + i] = wide[base + i] * inv_rms * bf16_to_float(gamma[base + i]);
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
        uint c [[thread_position_in_grid]]
    ) {
        if (c >= channels) return;
        uint s_base = c * 3;
        uint w_base = c * 4;
        float s0 = state[s_base + 0];
        float s1 = state[s_base + 1];
        float s2 = state[s_base + 2];
        float xt = x[c];
        float acc = s0 * bf16_to_float(weight[w_base + 0])
                  + s1 * bf16_to_float(weight[w_base + 1])
                  + s2 * bf16_to_float(weight[w_base + 2])
                  + xt * bf16_to_float(weight[w_base + 3]);
        state[s_base + 0] = s1;
        state[s_base + 1] = s2;
        state[s_base + 2] = xt;
        out[c] = silu_f(acc);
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
        uint2 gid [[thread_position_in_grid]]
    ) {
        uint j = gid.x;
        uint h = gid.y;
        if (h >= H || j >= Dv) return;

        float g = decay[h];
        float b = beta[h];
        uint qk_base = h * Dk;
        uint s_base = (h * Dk) * Dv + j;

        float pred = 0.0f;
        for (uint i = 0; i < Dk; ++i) {
            float s_ij = state[s_base + i * Dv] * g;
            state[s_base + i * Dv] = s_ij;
            pred = fma(s_ij, k[qk_base + i], pred);
        }
        float delta = (v[h * Dv + j] - pred) * b;
        float out_j = 0.0f;
        for (uint i = 0; i < Dk; ++i) {
            float s_ij = fma(k[qk_base + i], delta, state[s_base + i * Dv]);
            state[s_base + i * Dv] = s_ij;
            out_j = fma(s_ij, q[qk_base + i], out_j);
        }
        y[h * Dv + j] = out_j;
    }

    // -------------------------------------------------------------------------
    // M2-3: QSA Partial RoPE + Per-Head Symmetric Int8 KV Cache Write
    // -------------------------------------------------------------------------
    kernel void qsa_rope_and_kv8_write(
        device float*       q          [[buffer(0)]], // [Hq * headDim] in-place RoPE
        device float*       k          [[buffer(1)]], // [Hkv * headDim] in-place RoPE
        device const float* v          [[buffer(2)]], // [Hkv * headDim]
        device char*        kCache     [[buffer(3)]], // [maxSeq, Hkv, headDim] int8
        device half*        kScales    [[buffer(4)]], // [maxSeq, Hkv] fp16
        device char*        vCache     [[buffer(5)]], // [maxSeq, Hkv, headDim] int8
        device half*        vScales    [[buffer(6)]], // [maxSeq, Hkv] fp16
        constant uint&      Hq         [[buffer(7)]],
        constant uint&      Hkv        [[buffer(8)]],
        constant uint&      headDim    [[buffer(9)]],
        constant uint&      rotaryDim  [[buffer(10)]],
        constant uint&      pos        [[buffer(11)]],
        constant float&     ropeTheta  [[buffer(12)]],
        uint head [[threadgroup_position_in_grid]],
        uint tid  [[thread_index_in_threadgroup]]
    ) {
        // Apply RoPE to Q heads (0..<Hq) and K heads (Hq..<Hq+Hkv)
        uint halfRot = rotaryDim >> 1;
        if (head < Hq) {
            uint base = head * headDim;
            for (uint i = tid; i < halfRot; i += 64) {
                float freq = 1.0f / pow(ropeTheta, float(2 * i) / float(rotaryDim));
                float angle = float(pos) * freq;
                float c = cos(angle), s = sin(angle);
                float x0 = q[base + 2 * i];
                float x1 = q[base + 2 * i + 1];
                q[base + 2 * i]     = x0 * c - x1 * s;
                q[base + 2 * i + 1] = x0 * s + x1 * c;
            }
            return;
        }
        uint kvh = head - Hq;
        if (kvh >= Hkv) return;

        uint base = kvh * headDim;
        for (uint i = tid; i < halfRot; i += 64) {
            float freq = 1.0f / pow(ropeTheta, float(2 * i) / float(rotaryDim));
            float angle = float(pos) * freq;
            float c = cos(angle), s = sin(angle);
            float x0 = k[base + 2 * i];
            float x1 = k[base + 2 * i + 1];
            k[base + 2 * i]     = x0 * c - x1 * s;
            k[base + 2 * i + 1] = x0 * s + x1 * c;
        }
        threadgroup_barrier(mem_flags::mem_device);

        // Per-head absmax quantization to int8
        threadgroup float kmax_tg[64];
        threadgroup float vmax_tg[64];
        float km = 0.0f, vm = 0.0f;
        for (uint i = tid; i < headDim; i += 64) {
            km = max(km, fabs(k[base + i]));
            vm = max(vm, fabs(v[base + i]));
        }
        kmax_tg[tid] = km;
        vmax_tg[tid] = vm;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0) {
            float bk = 0.0f, bv = 0.0f;
            for (uint t = 0; t < 64; ++t) {
                bk = max(bk, kmax_tg[t]);
                bv = max(bv, vmax_tg[t]);
            }
            kmax_tg[0] = max(bk / 127.0f, 1e-8f);
            vmax_tg[0] = max(bv / 127.0f, 1e-8f);
            uint scale_idx = pos * Hkv + kvh;
            kScales[scale_idx] = half(kmax_tg[0]);
            vScales[scale_idx] = half(vmax_tg[0]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float invK = 1.0f / float(half(kmax_tg[0]));
        float invV = 1.0f / float(half(vmax_tg[0]));
        ulong dst = (ulong(pos) * ulong(Hkv) + ulong(kvh)) * ulong(headDim);
        for (uint i = tid; i < headDim; i += 64) {
            kCache[dst + i] = char(clamp(rint(k[base + i] * invK), -127.0f, 127.0f));
            vCache[dst + i] = char(clamp(rint(v[base + i] * invV), -127.0f, 127.0f));
        }
    }

    // -------------------------------------------------------------------------
    // M2-3: QSA Sparse Indexer Score (dot product against KV8 keys)
    // -------------------------------------------------------------------------
    kernel void qsa_indexer_pool_score(
        device const float* qIdx      [[buffer(0)]], // [headDim]
        device const char*  kCache    [[buffer(1)]], // [maxSeq, Hkv, headDim]
        device const half*  kScales   [[buffer(2)]], // [maxSeq, Hkv]
        device float*       scores    [[buffer(3)]], // [seqLen]
        constant uint&      seqLen    [[buffer(4)]],
        constant uint&      Hkv       [[buffer(5)]],
        constant uint&      headDim   [[buffer(6)]],
        constant uint&      kvHead    [[buffer(7)]],
        uint t [[thread_position_in_grid]]
    ) {
        if (t >= seqLen) return;
        float sc = float(kScales[t * Hkv + kvHead]);
        ulong base = (ulong(t) * ulong(Hkv) + ulong(kvHead)) * ulong(headDim);
        float acc = 0.0f;
        for (uint i = 0; i < headDim; ++i) {
            acc = fma(qIdx[i], float(kCache[base + i]) * sc, acc);
        }
        scores[t] = acc / sqrt(float(headDim));
    }

    // -------------------------------------------------------------------------
    // M2-3: QSA Sparse GQA Decode over Top-K Selected Token Indices
    // 1 threadgroup (64 threads) per Q head
    // -------------------------------------------------------------------------
    kernel void qsa_sparse_attention_decode(
        device const float* q        [[buffer(0)]], // [Hq, headDim]
        device const char*  kCache   [[buffer(1)]], // [maxSeq, Hkv, headDim]
        device const half*  kScales  [[buffer(2)]], // [maxSeq, Hkv]
        device const char*  vCache   [[buffer(3)]], // [maxSeq, Hkv, headDim]
        device const half*  vScales  [[buffer(4)]], // [maxSeq, Hkv]
        device const uint*  indices  [[buffer(5)]], // [topK]
        device float*       out      [[buffer(6)]], // [Hq, headDim]
        constant uint&      Hq       [[buffer(7)]],
        constant uint&      Hkv      [[buffer(8)]],
        constant uint&      headDim  [[buffer(9)]],
        constant uint&      topK     [[buffer(10)]],
        uint qh  [[threadgroup_position_in_grid]],
        uint tid [[thread_index_in_threadgroup]]
    ) {
        if (qh >= Hq) return;
        uint kvh = (qh * Hkv) / Hq;
        uint qBase = qh * headDim;
        float invSqrtD = rsqrt(float(headDim));

        // Online softmax per Q head: threadgroup computes dot(q, k_t) then updates acc[i]
        threadgroup float partial[64];
        threadgroup float m_running;
        threadgroup float l_running;
        threadgroup float w_cur;
        threadgroup float rescale_prev;

        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f}; // supports headDim up to 256 (4 per thread for 64 threads)
        if (tid == 0) {
            m_running = -INFINITY;
            l_running = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = 0; idx < topK; ++idx) {
            uint pos = indices[idx];
            float ksc = float(kScales[pos * Hkv + kvh]);
            ulong kvBase = (ulong(pos) * ulong(Hkv) + ulong(kvh)) * ulong(headDim);
            float dot_p = 0.0f;
            for (uint i = tid; i < headDim; i += 64) {
                dot_p = fma(q[qBase + i], float(kCache[kvBase + i]) * ksc, dot_p);
            }
            partial[tid] = dot_p;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (tid == 0) {
                float s = 0.0f;
                for (uint t = 0; t < 64; ++t) s += partial[t];
                float score = s * invSqrtD;
                float m_new = max(m_running, score);
                float alpha = exp(m_running - m_new);
                float w = exp(score - m_new);
                l_running = l_running * alpha + w;
                m_running = m_new;
                rescale_prev = alpha;
                w_cur = w;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            float vsc = float(vScales[pos * Hkv + kvh]);
            float alpha = rescale_prev;
            float w = w_cur;
            uint slot = 0;
            for (uint i = tid; i < headDim; i += 64, ++slot) {
                acc[slot] = acc[slot] * alpha + w * (float(vCache[kvBase + i]) * vsc);
            }
        }

        float invL = (l_running > 0.0f) ? (1.0f / l_running) : 0.0f;
        uint slot = 0;
        for (uint i = tid; i < headDim; i += 64, ++slot) {
            out[qBase + i] = acc[slot] * invL;
        }
    }

    // -------------------------------------------------------------------------
    // M2-3: Per-Layer Embedding (PLE) Gate & Residual Add
    // -------------------------------------------------------------------------
    kernel void ple_gate_and_conv(
        device float*       x     [[buffer(0)]], // [D] in-place residual
        device const float* gate  [[buffer(1)]], // [D]
        device const float* ple   [[buffer(2)]], // [D]
        constant uint&      D     [[buffer(3)]],
        uint i [[thread_position_in_grid]]
    ) {
        if (i >= D) return;
        x[i] = fma(silu_f(gate[i]), ple[i], x[i]);
    }
    """
}
