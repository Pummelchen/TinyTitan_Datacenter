#include "TTDDMemoryBandwidth.h"

#include <arm_neon.h>
#include <stddef.h>
#include <stdint.h>
#include <math.h>

void ttdd_v2_quantize_bf16_to_q8_rows(
    const uint16_t *src_bf16,
    int32_t rows,
    int32_t cols,
    int8_t *dst_i8,
    float *dst_scale
) {
    if (rows <= 0 || cols <= 0 || (cols & 15) != 0) {
        return;
    }
    const size_t ucols = (size_t)cols;
    for (int32_t r = 0; r < rows; ++r) {
        const uint16_t *s_row = src_bf16 + (size_t)r * ucols;
        int8_t *d_row = dst_i8 + (size_t)r * ucols;
        float32x4_t vmax0 = vdupq_n_f32(0.0f);
        float32x4_t vmax1 = vdupq_n_f32(0.0f);
        for (size_t c = 0; c < ucols; c += 8u) {
            const uint16x8_t w = vld1q_u16(s_row + c);
            const float32x4_t f0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w), 16));
            const float32x4_t f1 = vreinterpretq_f32_u32(vshll_high_n_u16(w, 16));
            vmax0 = vmaxq_f32(vmax0, vabsq_f32(f0));
            vmax1 = vmaxq_f32(vmax1, vabsq_f32(f1));
        }
        const float amax = vmaxvq_f32(vmaxq_f32(vmax0, vmax1));
        const float scale = (amax > 1e-20f) ? (amax / 127.0f) : 0.0f;
        const float inv = (amax > 1e-20f) ? (127.0f / amax) : 0.0f;
        dst_scale[r] = scale;
        const float32x4_t vinv = vdupq_n_f32(inv);
        for (size_t c = 0; c < ucols; c += 16u) {
            const uint16x8_t w0 = vld1q_u16(s_row + c);
            const uint16x8_t w1 = vld1q_u16(s_row + c + 8u);
            const int32x4_t q0 = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w0), 16)), vinv));
            const int32x4_t q1 = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_high_n_u16(w0, 16)), vinv));
            const int32x4_t q2 = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(w1), 16)), vinv));
            const int32x4_t q3 = vcvtnq_s32_f32(vmulq_f32(vreinterpretq_f32_u32(vshll_high_n_u16(w1, 16)), vinv));
            const int16x8_t h0 = vcombine_s16(vqmovn_s32(q0), vqmovn_s32(q1));
            const int16x8_t h1 = vcombine_s16(vqmovn_s32(q2), vqmovn_s32(q3));
            vst1q_s8(d_row + c, vcombine_s8(vqmovn_s16(h0), vqmovn_s16(h1)));
        }
    }
}

static inline float ttdd_v2_gate_score(float raw, float bias) {
    return 1.0f / (1.0f + expf(-raw)) + bias;
}

void ttdd_v2_project_q8_gate_sdot(
    const int8_t *gate_i8,
    const float *gate_scale,
    const float *bias_f32,
    const uint16_t *x_bf16,
    int32_t spine_rows,
    int8_t *x_i8_scratch,
    float *x_scale_scratch,
    float *out_f32
) {
    if (spine_rows <= 0 || spine_rows > 16) {
        return;
    }
    ttdd_v2_quantize_bf16_to_q8_rows(x_bf16, spine_rows, 3072, x_i8_scratch, x_scale_scratch);

    /* Fast zero-spill 2x4 register-tiled path for S = 2..4 (uses 14 of 32 NEON vector registers). */
    if (spine_rows == 4) {
        const int8_t *x0 = x_i8_scratch + 0u * 3072u;
        const int8_t *x1 = x_i8_scratch + 1u * 3072u;
        const int8_t *x2 = x_i8_scratch + 2u * 3072u;
        const int8_t *x3 = x_i8_scratch + 3u * 3072u;
        const float xs0 = x_scale_scratch[0];
        const float xs1 = x_scale_scratch[1];
        const float xs2 = x_scale_scratch[2];
        const float xs3 = x_scale_scratch[3];

        for (size_t r = 0; r < 512u; r += 2u) {
            const int8_t *r0 = gate_i8 + (r + 0u) * 3072u;
            const int8_t *r1 = gate_i8 + (r + 1u) * 3072u;
            int32x4_t a00 = vdupq_n_s32(0);
            int32x4_t a01 = vdupq_n_s32(0);
            int32x4_t a02 = vdupq_n_s32(0);
            int32x4_t a03 = vdupq_n_s32(0);
            int32x4_t a10 = vdupq_n_s32(0);
            int32x4_t a11 = vdupq_n_s32(0);
            int32x4_t a12 = vdupq_n_s32(0);
            int32x4_t a13 = vdupq_n_s32(0);
            for (size_t k = 0; k < 3072u; k += 16u) {
                const int8x16_t w0 = vld1q_s8(r0 + k);
                const int8x16_t w1 = vld1q_s8(r1 + k);
                const int8x16_t xv0 = vld1q_s8(x0 + k);
                const int8x16_t xv1 = vld1q_s8(x1 + k);
                const int8x16_t xv2 = vld1q_s8(x2 + k);
                const int8x16_t xv3 = vld1q_s8(x3 + k);
                a00 = vdotq_s32(a00, w0, xv0);
                a01 = vdotq_s32(a01, w0, xv1);
                a02 = vdotq_s32(a02, w0, xv2);
                a03 = vdotq_s32(a03, w0, xv3);
                a10 = vdotq_s32(a10, w1, xv0);
                a11 = vdotq_s32(a11, w1, xv1);
                a12 = vdotq_s32(a12, w1, xv2);
                a13 = vdotq_s32(a13, w1, xv3);
            }
            const float gs0 = gate_scale[r + 0u];
            const float gs1 = gate_scale[r + 1u];
            const float b0 = bias_f32[r + 0u];
            const float b1 = bias_f32[r + 1u];
            out_f32[0u * 512u + r + 0u] = ttdd_v2_gate_score((float)vaddvq_s32(a00) * (gs0 * xs0), b0);
            out_f32[1u * 512u + r + 0u] = ttdd_v2_gate_score((float)vaddvq_s32(a01) * (gs0 * xs1), b0);
            out_f32[2u * 512u + r + 0u] = ttdd_v2_gate_score((float)vaddvq_s32(a02) * (gs0 * xs2), b0);
            out_f32[3u * 512u + r + 0u] = ttdd_v2_gate_score((float)vaddvq_s32(a03) * (gs0 * xs3), b0);
            out_f32[0u * 512u + r + 1u] = ttdd_v2_gate_score((float)vaddvq_s32(a10) * (gs1 * xs0), b1);
            out_f32[1u * 512u + r + 1u] = ttdd_v2_gate_score((float)vaddvq_s32(a11) * (gs1 * xs1), b1);
            out_f32[2u * 512u + r + 1u] = ttdd_v2_gate_score((float)vaddvq_s32(a12) * (gs1 * xs2), b1);
            out_f32[3u * 512u + r + 1u] = ttdd_v2_gate_score((float)vaddvq_s32(a13) * (gs1 * xs3), b1);
        }
        return;
    }

    const size_t urows = (size_t)spine_rows;
    for (size_t r = 0; r < 512u; r += 4u) {
        const int8_t *r0 = gate_i8 + (r + 0u) * 3072u;
        const int8_t *r1 = gate_i8 + (r + 1u) * 3072u;
        const int8_t *r2 = gate_i8 + (r + 2u) * 3072u;
        const int8_t *r3 = gate_i8 + (r + 3u) * 3072u;
        for (size_t s = 0; s < urows; ++s) {
            const int8_t *xs = x_i8_scratch + s * 3072u;
            const float xs_f = x_scale_scratch[s];
            int32x4_t a0 = vdupq_n_s32(0);
            int32x4_t a1 = vdupq_n_s32(0);
            int32x4_t a2 = vdupq_n_s32(0);
            int32x4_t a3 = vdupq_n_s32(0);
            for (size_t k = 0; k < 3072u; k += 16u) {
                const int8x16_t xv = vld1q_s8(xs + k);
                a0 = vdotq_s32(a0, vld1q_s8(r0 + k), xv);
                a1 = vdotq_s32(a1, vld1q_s8(r1 + k), xv);
                a2 = vdotq_s32(a2, vld1q_s8(r2 + k), xv);
                a3 = vdotq_s32(a3, vld1q_s8(r3 + k), xv);
            }
            out_f32[s * 512u + r + 0u] = ttdd_v2_gate_score((float)vaddvq_s32(a0) * (gate_scale[r + 0u] * xs_f), bias_f32[r + 0u]);
            out_f32[s * 512u + r + 1u] = ttdd_v2_gate_score((float)vaddvq_s32(a1) * (gate_scale[r + 1u] * xs_f), bias_f32[r + 1u]);
            out_f32[s * 512u + r + 2u] = ttdd_v2_gate_score((float)vaddvq_s32(a2) * (gate_scale[r + 2u] * xs_f), bias_f32[r + 2u]);
            out_f32[s * 512u + r + 3u] = ttdd_v2_gate_score((float)vaddvq_s32(a3) * (gate_scale[r + 3u] * xs_f), bias_f32[r + 3u]);
        }
    }
}
