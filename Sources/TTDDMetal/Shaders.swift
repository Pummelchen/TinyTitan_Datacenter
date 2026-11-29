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
    """
}
