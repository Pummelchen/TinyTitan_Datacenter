#include <stdint.h>
#include <stdlib.h>
#include <float.h>
#include <math.h>
#include <string.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#include <arm_neon.h>
#include "TB4NetMessageChannel.h"

static inline float ttdd_f16_to_f32(uint16_t h) {
  const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
  uint32_t exp = (uint32_t)((h >> 10) & 0x1Fu);
  uint32_t mant = (uint32_t)(h & 0x3FFu);
  uint32_t bits;
  if (exp == 0u) {
    if (mant == 0u) {
      bits = sign;
    } else {
      exp = 1u;
      while ((mant & 0x400u) == 0u) {
        mant <<= 1u;
        exp -= 1u;
      }
      mant &= 0x3FFu;
      bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
  } else if (exp == 31u) {
    bits = sign | 0x7F800000u | (mant << 13);
  } else {
    bits = sign | ((exp + 112u) << 23) | (mant << 13);
  }
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

static inline uint16_t ttdd_f32_to_bf16_rne(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
    return (uint16_t)((bits >> 16) | 0x0040u);
  }
  uint32_t lsb = (bits >> 16) & 1u;
  return (uint16_t)((bits + 0x7FFFu + lsb) >> 16);
}

static inline float ttdd_bf16_to_f32(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  float f;
  memcpy(&f, &bits, sizeof(f));
  return f;
}

/* CPU Q8_G32 GEMV for M<=4 BF16 activations, writing BF16 outputs in the
 * token-major column-strided layout used by the GPU lm_head kernel. */
void ttdd_cpu_q8_gemv_m4_bf16(const char *qs, const uint16_t *scales,
                              const uint16_t *x_bf16, uint16_t *out_bf16,
                              int rows, int cols, int M, int out_stride) {
#if defined(__aarch64__)
  if (qs == NULL || scales == NULL || x_bf16 == NULL || out_bf16 == NULL ||
      rows <= 0 || cols <= 0 || cols > 3072 || (cols & 31) != 0 || M <= 0 || M > 4 ||
      out_stride < rows) {
    return;
  }
  float xf[4][3072];
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_bf16 + (size_t)m * (size_t)cols;
    for (int c = 0; c < cols; ++c) {
      xf[m][c] = ttdd_bf16_to_f32(xr[c]);
    }
  }
  const int groups = cols >> 5;
  for (int r = 0; r < rows; ++r) {
    const int8_t *qr = (const int8_t *)(qs + (size_t)r * (size_t)cols);
    const uint16_t *sr = scales + (size_t)r * (size_t)groups;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int g = 0; g < groups; ++g) {
      const int8_t *qg = qr + (size_t)g * 32u;
      const float sc = ttdd_f16_to_f32(sr[g]);
      int8x16_t wa = vld1q_s8(qg);
      int8x16_t wb = vld1q_s8(qg + 16);
      int16x8_t al = vmovl_s8(vget_low_s8(wa));
      int16x8_t ah = vmovl_s8(vget_high_s8(wa));
      int16x8_t bl = vmovl_s8(vget_low_s8(wb));
      int16x8_t bh = vmovl_s8(vget_high_s8(wb));
      float32x4_t w0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(al)));
      float32x4_t w1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(al)));
      float32x4_t w2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(ah)));
      float32x4_t w3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(ah)));
      float32x4_t w4 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(bl)));
      float32x4_t w5 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(bl)));
      float32x4_t w6 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(bh)));
      float32x4_t w7 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(bh)));
      for (int m = 0; m < M; ++m) {
        const float *xp = &xf[m][g * 32];
        float32x4_t s0 = vmulq_f32(w0, vld1q_f32(xp + 0));
        float32x4_t s1 = vmulq_f32(w1, vld1q_f32(xp + 4));
        float32x4_t s2 = vmulq_f32(w2, vld1q_f32(xp + 8));
        float32x4_t s3 = vmulq_f32(w3, vld1q_f32(xp + 12));
        float32x4_t s4 = vmulq_f32(w4, vld1q_f32(xp + 16));
        float32x4_t s5 = vmulq_f32(w5, vld1q_f32(xp + 20));
        float32x4_t s6 = vmulq_f32(w6, vld1q_f32(xp + 24));
        float32x4_t s7 = vmulq_f32(w7, vld1q_f32(xp + 28));
        float32x4_t sum = vaddq_f32(vaddq_f32(vaddq_f32(s0, s1), vaddq_f32(s2, s3)),
                                    vaddq_f32(vaddq_f32(s4, s5), vaddq_f32(s6, s7)));
        acc[m] += vaddvq_f32(sum) * sc;
      }
    }
    for (int m = 0; m < M; ++m) {
      out_bf16[(size_t)m * (size_t)out_stride + (size_t)r] =
          ttdd_f32_to_bf16_rne(acc[m]);
    }
  }
#else
  (void)qs;
  (void)scales;
  (void)x_bf16;
  (void)out_bf16;
  (void)rows;
  (void)cols;
  (void)M;
  (void)out_stride;
#endif
}

static inline void ttdd_top8_consider(float v, uint32_t gid, float topv[8], uint32_t topi[8]) {
  if (!isfinite(v)) return;
  if (!(v > topv[7] || (v == topv[7] && gid < topi[7]))) return;
  int pos = 7;
  while (pos > 0 && (v > topv[pos - 1] || (v == topv[pos - 1] && gid < topi[pos - 1]))) {
    topv[pos] = topv[pos - 1];
    topi[pos] = topi[pos - 1];
    pos -= 1;
  }
  topv[pos] = v;
  topi[pos] = gid;
}

static void ttdd_top8_scan_segment(const uint16_t *row, int rows, uint32_t base,
                                   float topv[8], uint32_t topi[8]) {
  int i = 0;
#if defined(__aarch64__)
  for (; i + 8 <= rows; i += 8) {
    const uint16x8_t h = vld1q_u16(row + i);
    const float32x4_t v0 = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
    const float32x4_t v1 = vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16));
    const float vmax = fmaxf(vmaxvq_f32(v0), vmaxvq_f32(v1));
    if (vmax >= topv[7]) {
      float lanes[8];
      vst1q_f32(lanes, v0);
      vst1q_f32(lanes + 4, v1);
      for (int j = 0; j < 8; ++j) {
        ttdd_top8_consider(lanes[j], base + (uint32_t)(i + j), topv, topi);
      }
    }
  }
  for (; i + 4 <= rows; i += 4) {
    const uint16x4_t h = vld1_u16(row + i);
    const float32x4_t v = vreinterpretq_f32_u32(vshll_n_u16(h, 16));
    const float vmax = vmaxvq_f32(v);
    if (vmax >= topv[7]) {
      float lanes[4];
      vst1q_f32(lanes, v);
      ttdd_top8_consider(lanes[0], base + (uint32_t)(i + 0), topv, topi);
      ttdd_top8_consider(lanes[1], base + (uint32_t)(i + 1), topv, topi);
      ttdd_top8_consider(lanes[2], base + (uint32_t)(i + 2), topv, topi);
      ttdd_top8_consider(lanes[3], base + (uint32_t)(i + 3), topv, topi);
    }
  }
#endif
  for (; i < rows; ++i) {
    ttdd_top8_consider(ttdd_bf16_to_f32(row[i]), base + (uint32_t)i, topv, topi);
  }
}

void ttdd_cpu_top8_pack_multi_bf16(const uint16_t *seg0, int rows0, uint32_t base0,
                                   const uint16_t *seg1, int rows1, uint32_t base1,
                                   const uint16_t *seg2, int rows2, uint32_t base2,
                                   const uint16_t *seg3, int rows3, uint32_t base3,
                                   int F, uint16_t *outPack) {
  if (outPack == NULL || F <= 0) return;
  const uint16_t *segs[4] = {seg0, seg1, seg2, seg3};
  const int rows[4] = {rows0, rows1, rows2, rows3};
  const uint32_t bases[4] = {base0, base1, base2, base3};
  for (int f = 0; f < F; ++f) {
    float topv[8];
    uint32_t topi[8];
    for (int k = 0; k < 8; ++k) { topv[k] = -INFINITY; topi[k] = 0xFFFFFFFFu; }
    for (int s = 0; s < 4; ++s) {
      if (segs[s] != NULL && rows[s] > 0) {
        ttdd_top8_scan_segment(segs[s] + (size_t)f * (size_t)rows[s], rows[s], bases[s], topv, topi);
      }
    }
    uint32_t *dst = (uint32_t *)(outPack + (size_t)f * 36u);
    for (int k = 0; k < 8; ++k) {
      memcpy(&dst[k * 2], &topv[k], 4);
      dst[k * 2 + 1] = topi[k];
    }
    dst[16] = 0u;
    dst[17] = 0xFFF00000u;
  }
}

void ttdd_cpu_top8_pack_bf16(const uint16_t *seg0, int rows0, uint32_t base0,
                             const uint16_t *seg1, int rows1, uint32_t base1,
                             int F, uint16_t *outPack) {
  ttdd_cpu_top8_pack_multi_bf16(seg0, rows0, base0, seg1, rows1, base1,
                                NULL, 0, 0u, NULL, 0, 0u, F, outPack);
}

void ttdd_cpu_q8_gemv_m4_sdot(const char *qs, const uint16_t *scales,
                              const uint16_t *x_bf16, uint16_t *out_bf16,
                              int rows, int cols, int M, int out_stride) {
#if defined(__aarch64__)
  if (qs == NULL || scales == NULL || x_bf16 == NULL || out_bf16 == NULL ||
      rows <= 0 || cols <= 0 || cols > 3072 || (cols & 31) != 0 ||
      M <= 0 || M > 4 || out_stride < rows) {
    return;
  }
  const int groups = cols >> 5;
  int8_t xq[4][3072];
  float xs[4][96];
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_bf16 + (size_t)m * (size_t)cols;
    for (int g = 0; g < groups; ++g) {
      float tmp[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const float v = ttdd_bf16_to_f32(xr[g * 32 + j]);
        tmp[j] = v;
        const float a = fabsf(v);
        if (a > amax) amax = a;
      }
      const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
      xs[m][g] = sc;
      for (int j = 0; j < 32; ++j) {
        float q = tmp[j] * inv;
        int qi = (int)(q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        xq[m][g * 32 + j] = (int8_t)qi;
      }
    }
  }
  for (int r = 0; r < rows; ++r) {
    const int8_t *qr = (const int8_t *)(qs + (size_t)r * (size_t)cols);
    const uint16_t *sr = scales + (size_t)r * (size_t)groups;
    float32x4_t accv[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                           vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
    for (int g = 0; g < groups; ++g) {
      int8x16_t w0 = vld1q_s8(qr + g * 32);
      int8x16_t w1 = vld1q_s8(qr + g * 32 + 16);
      const float sw = ttdd_f16_to_f32(sr[g]);
      for (int m = 0; m < M; ++m) {
        int8x16_t x0 = vld1q_s8(&xq[m][g * 32]);
        int8x16_t x1 = vld1q_s8(&xq[m][g * 32 + 16]);
        int32x4_t dot = vdotq_s32(vdupq_n_s32(0), w0, x0);
        dot = vdotq_s32(dot, w1, x1);
        accv[m] = vmlaq_n_f32(accv[m], vcvtq_f32_s32(dot), sw * xs[m][g]);
      }
    }
    for (int m = 0; m < M; ++m) {
      const float acc = vaddvq_f32(accv[m]);
      out_bf16[(size_t)m * (size_t)out_stride + (size_t)r] =
          ttdd_f32_to_bf16_rne(acc);
    }
  }
#else
  (void)qs; (void)scales; (void)x_bf16; (void)out_bf16;
  (void)rows; (void)cols; (void)M; (void)out_stride;
#endif
}

#if defined(__aarch64__)
static inline float32x4_t ttdd_bf16x4_to_f32(uint16x4_t v) {
  uint32x4_t u = vshlq_n_u32(vmovl_u16(v), 16);
  return vreinterpretq_f32_u32(u);
}

static inline uint32x4_t ttdd_f32x4_to_bf16_shifted(float32x4_t v) {
  uint32x4_t bits = vreinterpretq_u32_f32(v);
  uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u));
  uint32x4_t rounded = vaddq_u32(vaddq_u32(bits, vdupq_n_u32(0x7FFFu)), lsb);
  return vandq_u32(rounded, vdupq_n_u32(0xFFFF0000u));
}

static inline int32x4_t ttdd_quant4_s8(float32x4_t x, float32x4_t inv) {
  float32x4_t q = vrndaq_f32(vmulq_f32(x, inv));
  int32x4_t qi = vcvtq_s32_f32(q);
  qi = vmaxq_s32(qi, vdupq_n_s32(-127));
  qi = vminq_s32(qi, vdupq_n_s32(127));
  return qi;
}
#endif

void ttdd_cpu_mtp_copy_dual_rmsnorm_bf16(const uint16_t *x_ring,
                                         const uint16_t *w_sc,
                                         const uint16_t *w_attn,
                                         uint16_t *h0_out,
                                         uint16_t *x_sc_out,
                                         uint16_t *x_attn_out,
                                         int M, int cols, float eps) {
  if (x_ring == NULL || w_sc == NULL || w_attn == NULL || h0_out == NULL ||
      x_sc_out == NULL || x_attn_out == NULL || M <= 0 || cols <= 0) {
    return;
  }
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_ring + (size_t)m * (size_t)cols;
    uint16_t *hr = h0_out + (size_t)m * (size_t)cols;
    uint16_t *sr = x_sc_out + (size_t)m * (size_t)cols;
    uint16_t *ar = x_attn_out + (size_t)m * (size_t)cols;
    float sumSq = 0.0f;
    for (int c = 0; c < cols; ++c) {
      const uint16_t b = xr[c];
      hr[c] = b;
      const float v = ttdd_bf16_to_f32(b);
      sumSq = fmaf(v, v, sumSq);
    }
    const float inv = 1.0f / sqrtf(sumSq / (float)cols + eps);
    for (int c = 0; c < cols; ++c) {
      const float v = ttdd_bf16_to_f32(xr[c]);
      const float ws = ttdd_bf16_to_f32(w_sc[c]);
      const float wa = ttdd_bf16_to_f32(w_attn[c]);
      sr[c] = ttdd_f32_to_bf16_rne(v * inv * ws);
      ar[c] = ttdd_f32_to_bf16_rne(v * inv * wa);
    }
  }
}

void ttdd_cpu_mtp_add_rmsnorm_bf16(const uint16_t *a, const uint16_t *b,
                                   const uint16_t *w, uint16_t *normOut,
                                   int M, int cols, float eps) {
  if (a == NULL || b == NULL || w == NULL || normOut == NULL ||
      M <= 0 || cols <= 0) return;
#if defined(__aarch64__)
  if ((cols & 7) == 0) {
    for (int m = 0; m < M; ++m) {
      const uint16_t *ar = a + (size_t)m * (size_t)cols;
      const uint16_t *br = b + (size_t)m * (size_t)cols;
      uint16_t *nr = normOut + (size_t)m * (size_t)cols;
      float32x4_t sum0 = vdupq_n_f32(0.0f);
      float32x4_t sum1 = vdupq_n_f32(0.0f);
      for (int c = 0; c < cols; c += 8) {
        uint16x8_t ah = vld1q_u16(ar + c);
        uint16x8_t bh = vld1q_u16(br + c);
        float32x4_t alo = ttdd_bf16x4_to_f32(vget_low_u16(ah));
        float32x4_t ahi = ttdd_bf16x4_to_f32(vget_high_u16(ah));
        float32x4_t blo = ttdd_bf16x4_to_f32(vget_low_u16(bh));
        float32x4_t bhi = ttdd_bf16x4_to_f32(vget_high_u16(bh));
        uint32x4_t rlo = ttdd_f32x4_to_bf16_shifted(vaddq_f32(alo, blo));
        uint32x4_t rhi = ttdd_f32x4_to_bf16_shifted(vaddq_f32(ahi, bhi));
        uint16x8_t hout = vcombine_u16(vshrn_n_u32(rlo, 16), vshrn_n_u32(rhi, 16));
        vst1q_u16(nr + c, hout);
        float32x4_t vlo = vreinterpretq_f32_u32(rlo);
        float32x4_t vhi = vreinterpretq_f32_u32(rhi);
        sum0 = vfmaq_f32(sum0, vlo, vlo);
        sum1 = vfmaq_f32(sum1, vhi, vhi);
      }
      const float sumSq = vaddvq_f32(vaddq_f32(sum0, sum1));
      const float inv = 1.0f / sqrtf(sumSq / (float)cols + eps);
      const float32x4_t vinv = vdupq_n_f32(inv);
      for (int c = 0; c < cols; c += 8) {
        uint16x8_t hh = vld1q_u16(nr + c);
        uint16x8_t wh = vld1q_u16(w + c);
        float32x4_t vlo = ttdd_bf16x4_to_f32(vget_low_u16(hh));
        float32x4_t vhi = ttdd_bf16x4_to_f32(vget_high_u16(hh));
        float32x4_t wlo = ttdd_bf16x4_to_f32(vget_low_u16(wh));
        float32x4_t whi = ttdd_bf16x4_to_f32(vget_high_u16(wh));
        float32x4_t olo = vmulq_f32(vmulq_f32(vlo, vinv), wlo);
        float32x4_t ohi = vmulq_f32(vmulq_f32(vhi, vinv), whi);
        uint32x4_t rlo = ttdd_f32x4_to_bf16_shifted(olo);
        uint32x4_t rhi = ttdd_f32x4_to_bf16_shifted(ohi);
        vst1q_u16(nr + c, vcombine_u16(vshrn_n_u32(rlo, 16), vshrn_n_u32(rhi, 16)));
      }
    }
    return;
  }
#endif
  for (int m = 0; m < M; ++m) {
    const uint16_t *ar = a + (size_t)m * (size_t)cols;
    const uint16_t *br = b + (size_t)m * (size_t)cols;
    uint16_t *nr = normOut + (size_t)m * (size_t)cols;
    float sumSq = 0.0f;
    for (int c = 0; c < cols; ++c) {
      const uint16_t h = ttdd_f32_to_bf16_rne(ttdd_bf16_to_f32(ar[c]) + ttdd_bf16_to_f32(br[c]));
      const float v = ttdd_bf16_to_f32(h);
      sumSq += v * v;
    }
    const float inv = 1.0f / sqrtf(sumSq / (float)cols + eps);
    for (int c = 0; c < cols; ++c) {
      const uint16_t h = ttdd_f32_to_bf16_rne(ttdd_bf16_to_f32(ar[c]) + ttdd_bf16_to_f32(br[c]));
      const float v = ttdd_bf16_to_f32(h);
      const float wf = ttdd_bf16_to_f32(w[c]);
      nr[c] = ttdd_f32_to_bf16_rne(v * inv * wf);
    }
  }
}

void ttdd_cpu_prequant_x_m4_bf16(const uint16_t *x_bf16, int cols, int M,
                                 int8_t *xq, float *xs) {
  if (x_bf16 == NULL || xq == NULL || xs == NULL ||
      cols <= 0 || cols > 3072 || (cols & 31) != 0 || M <= 0 || M > 4) return;
  const int groups = cols >> 5;
  for (int g = 0; g < groups; ++g) {
    for (int m = 0; m < M; ++m) {
      const uint16_t *xr = x_bf16 + (size_t)m * (size_t)cols + (size_t)g * 32u;
      int8_t *dst = xq + ((size_t)g * 4u + (size_t)m) * 32u;
#if defined(__aarch64__)
      float32x4_t v[8];
      float32x4_t am = vdupq_n_f32(0.0f);
      for (int j = 0; j < 4; ++j) {
        uint16x8_t h = vld1q_u16(xr + j * 8);
        v[2 * j] = ttdd_bf16x4_to_f32(vget_low_u16(h));
        v[2 * j + 1] = ttdd_bf16x4_to_f32(vget_high_u16(h));
        am = vmaxq_f32(am, vmaxq_f32(vabsq_f32(v[2 * j]), vabsq_f32(v[2 * j + 1])));
      }
      const float amax = vmaxvq_f32(am);
      const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
      xs[g * 4 + m] = sc;
      const float32x4_t vinv = vdupq_n_f32(inv);
      int32x4_t q[8];
      for (int j = 0; j < 8; ++j) q[j] = ttdd_quant4_s8(v[j], vinv);
      int16x8_t p0 = vcombine_s16(vmovn_s32(q[0]), vmovn_s32(q[1]));
      int16x8_t p1 = vcombine_s16(vmovn_s32(q[2]), vmovn_s32(q[3]));
      int16x8_t p2 = vcombine_s16(vmovn_s32(q[4]), vmovn_s32(q[5]));
      int16x8_t p3 = vcombine_s16(vmovn_s32(q[6]), vmovn_s32(q[7]));
      vst1q_s8(dst, vcombine_s8(vmovn_s16(p0), vmovn_s16(p1)));
      vst1q_s8(dst + 16, vcombine_s8(vmovn_s16(p2), vmovn_s16(p3)));
#else
      float tmp[32];
      float amax = 0.0f;
      for (int j = 0; j < 32; ++j) {
        const float v = ttdd_bf16_to_f32(xr[j]);
        tmp[j] = v;
        const float a = fabsf(v);
        if (a > amax) amax = a;
      }
      const float sc = amax > 0.0f ? (amax / 127.0f) : 0.0f;
      const float inv = amax > 0.0f ? (127.0f / amax) : 0.0f;
      xs[g * 4 + m] = sc;
      for (int j = 0; j < 32; ++j) {
        float q = tmp[j] * inv;
        int qi = (int)(q >= 0.0f ? (q + 0.5f) : (q - 0.5f));
        if (qi > 127) qi = 127;
        if (qi < -127) qi = -127;
        dst[j] = (int8_t)qi;
      }
#endif
    }
  }
}

void ttdd_cpu_q8_gemv_m4_sdot_pre(const char *qs, const uint16_t *scales,
                                  const int8_t *xq, const float *xs,
                                  uint16_t *out_bf16, int rows, int cols,
                                  int M, int out_stride) {
#if defined(__aarch64__)
  if (qs == NULL || scales == NULL || xq == NULL || xs == NULL ||
      out_bf16 == NULL || rows <= 0 || cols <= 0 || cols > 3072 ||
      (cols & 31) != 0 || M <= 0 || M > 4 || out_stride < rows) {
    return;
  }
  const int groups = cols >> 5;
  if (M == 4) {
    for (int r = 0; r < rows; ++r) {
      const int8_t *qr = (const int8_t *)(qs + (size_t)r * (size_t)cols);
      const uint16_t *sr = scales + (size_t)r * (size_t)groups;
      float32x4_t a0 = vdupq_n_f32(0.0f);
      float32x4_t a1 = vdupq_n_f32(0.0f);
      float32x4_t a2 = vdupq_n_f32(0.0f);
      float32x4_t a3 = vdupq_n_f32(0.0f);
      for (int g = 0; g < groups; ++g) {
        int8x16_t w0 = vld1q_s8(qr + g * 32);
        int8x16_t w1 = vld1q_s8(qr + g * 32 + 16);
        const float sw = ttdd_f16_to_f32(sr[g]);
        const int8_t *xg = xq + (size_t)g * 128u;
        const float *sg = xs + (size_t)g * 4u;
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 0));
        d0 = vdotq_s32(d0, w1, vld1q_s8(xg + 16));
        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), sw * sg[0]);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 32));
        d1 = vdotq_s32(d1, w1, vld1q_s8(xg + 48));
        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(d1), sw * sg[1]);
        int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 64));
        d2 = vdotq_s32(d2, w1, vld1q_s8(xg + 80));
        a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(d2), sw * sg[2]);
        int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 96));
        d3 = vdotq_s32(d3, w1, vld1q_s8(xg + 112));
        a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(d3), sw * sg[3]);
      }
      out_bf16[0 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a0));
      out_bf16[1 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a1));
      out_bf16[2 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a2));
      out_bf16[3 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a3));
    }
  } else {
    for (int r = 0; r < rows; ++r) {
      const int8_t *qr = (const int8_t *)(qs + (size_t)r * (size_t)cols);
      const uint16_t *sr = scales + (size_t)r * (size_t)groups;
      float32x4_t av[4] = {vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                           vdupq_n_f32(0.0f), vdupq_n_f32(0.0f)};
      for (int g = 0; g < groups; ++g) {
        int8x16_t w0 = vld1q_s8(qr + g * 32);
        int8x16_t w1 = vld1q_s8(qr + g * 32 + 16);
        const float sw = ttdd_f16_to_f32(sr[g]);
        const int8_t *xg = xq + (size_t)g * 128u;
        const float *sg = xs + (size_t)g * 4u;
        for (int m = 0; m < M; ++m) {
          const int8_t *xm = xg + m * 32;
          int32x4_t d = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xm));
          d = vdotq_s32(d, w1, vld1q_s8(xm + 16));
          av[m] = vmlaq_n_f32(av[m], vcvtq_f32_s32(d), sw * sg[m]);
        }
      }
      for (int m = 0; m < M; ++m) {
        out_bf16[(size_t)m * (size_t)out_stride + (size_t)r] =
            ttdd_f32_to_bf16_rne(vaddvq_f32(av[m]));
      }
    }
  }
#else
  (void)qs; (void)scales; (void)xq; (void)xs; (void)out_bf16;
  (void)rows; (void)cols; (void)M; (void)out_stride;
#endif
}

void ttdd_cpu_q8_gemv_m4_sdot_pre2(const char *qs, const uint16_t *scales,
                                   const int8_t *xq, const float *xs,
                                   uint16_t *out_bf16, int rows, int cols,
                                   int M, int out_stride) {
#if defined(__aarch64__)
  if (qs == NULL || scales == NULL || xq == NULL || xs == NULL ||
      out_bf16 == NULL || rows <= 0 || cols <= 0 || cols > 3072 ||
      (cols & 31) != 0 || M <= 0 || M > 4 || out_stride < rows) {
    return;
  }
  const int groups = cols >> 5;
  if (M == 4) {
    int r = 0;
    for (; r + 1 < rows; r += 2) {
      const int8_t *qr0 = (const int8_t *)(qs + (size_t)r * (size_t)cols);
      const int8_t *qr1 = qr0 + cols;
      const uint16_t *sr0 = scales + (size_t)r * (size_t)groups;
      const uint16_t *sr1 = sr0 + groups;
      float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
      float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
      for (int g = 0; g < groups; ++g) {
        int8x16_t w00 = vld1q_s8(qr0 + g * 32);
        int8x16_t w01 = vld1q_s8(qr0 + g * 32 + 16);
        int8x16_t w10 = vld1q_s8(qr1 + g * 32);
        int8x16_t w11 = vld1q_s8(qr1 + g * 32 + 16);
        const float sw0 = ttdd_f16_to_f32(sr0[g]);
        const float sw1 = ttdd_f16_to_f32(sr1[g]);
        const int8_t *xg = xq + (size_t)g * 128u;
        const float *sg = xs + (size_t)g * 4u;
        int32x4_t d;
        int8x16_t x0 = vld1q_s8(xg + 0);
        int8x16_t x1 = vld1q_s8(xg + 16);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a00 = vmlaq_n_f32(a00, vcvtq_f32_s32(d), sw0 * sg[0]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a10 = vmlaq_n_f32(a10, vcvtq_f32_s32(d), sw1 * sg[0]);
        x0 = vld1q_s8(xg + 32);
        x1 = vld1q_s8(xg + 48);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a01 = vmlaq_n_f32(a01, vcvtq_f32_s32(d), sw0 * sg[1]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a11 = vmlaq_n_f32(a11, vcvtq_f32_s32(d), sw1 * sg[1]);
        x0 = vld1q_s8(xg + 64);
        x1 = vld1q_s8(xg + 80);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a02 = vmlaq_n_f32(a02, vcvtq_f32_s32(d), sw0 * sg[2]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a12 = vmlaq_n_f32(a12, vcvtq_f32_s32(d), sw1 * sg[2]);
        x0 = vld1q_s8(xg + 96);
        x1 = vld1q_s8(xg + 112);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a03 = vmlaq_n_f32(a03, vcvtq_f32_s32(d), sw0 * sg[3]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a13 = vmlaq_n_f32(a13, vcvtq_f32_s32(d), sw1 * sg[3]);
      }
      out_bf16[0 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a00));
      out_bf16[1 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a01));
      out_bf16[2 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a02));
      out_bf16[3 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a03));
      out_bf16[0 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a10));
      out_bf16[1 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a11));
      out_bf16[2 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a12));
      out_bf16[3 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a13));
    }
    for (; r < rows; ++r) {
      const int8_t *qr = (const int8_t *)(qs + (size_t)r * (size_t)cols);
      const uint16_t *sr = scales + (size_t)r * (size_t)groups;
      float32x4_t a0 = vdupq_n_f32(0.0f), a1 = a0, a2 = a0, a3 = a0;
      for (int g = 0; g < groups; ++g) {
        int8x16_t w0 = vld1q_s8(qr + g * 32);
        int8x16_t w1 = vld1q_s8(qr + g * 32 + 16);
        const float sw = ttdd_f16_to_f32(sr[g]);
        const int8_t *xg = xq + (size_t)g * 128u;
        const float *sg = xs + (size_t)g * 4u;
        int32x4_t d0 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 0));
        d0 = vdotq_s32(d0, w1, vld1q_s8(xg + 16));
        a0 = vmlaq_n_f32(a0, vcvtq_f32_s32(d0), sw * sg[0]);
        int32x4_t d1 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 32));
        d1 = vdotq_s32(d1, w1, vld1q_s8(xg + 48));
        a1 = vmlaq_n_f32(a1, vcvtq_f32_s32(d1), sw * sg[1]);
        int32x4_t d2 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 64));
        d2 = vdotq_s32(d2, w1, vld1q_s8(xg + 80));
        a2 = vmlaq_n_f32(a2, vcvtq_f32_s32(d2), sw * sg[2]);
        int32x4_t d3 = vdotq_s32(vdupq_n_s32(0), w0, vld1q_s8(xg + 96));
        d3 = vdotq_s32(d3, w1, vld1q_s8(xg + 112));
        a3 = vmlaq_n_f32(a3, vcvtq_f32_s32(d3), sw * sg[3]);
      }
      out_bf16[0 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a0));
      out_bf16[1 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a1));
      out_bf16[2 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a2));
      out_bf16[3 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a3));
    }
    return;
  }
  ttdd_cpu_q8_gemv_m4_sdot_pre(qs, scales, xq, xs, out_bf16, rows, cols, M, out_stride);
#else
  (void)qs; (void)scales; (void)xq; (void)xs; (void)out_bf16;
  (void)rows; (void)cols; (void)M; (void)out_stride;
#endif
}

void ttdd_cpu_q8_gemv_m4_sdot_pre3(const char *qs, const uint16_t *scales,
                                   const int8_t *xq, const float *xs,
                                   uint16_t *out_bf16, int rows, int cols,
                                   int M, int out_stride) {
#if defined(__aarch64__)
  if (qs == NULL || scales == NULL || xq == NULL || xs == NULL ||
      out_bf16 == NULL || rows <= 0 || cols <= 0 || cols > 3072 ||
      (cols & 31) != 0 || M <= 0 || M > 4 || out_stride < rows) {
    return;
  }
  const int groups = cols >> 5;
  if (M == 4 && groups <= 96) {
    int r = 0;
    for (; r + 1 < rows; r += 2) {
      const int8_t *qr0 = (const int8_t *)(qs + (size_t)r * (size_t)cols);
      const int8_t *qr1 = qr0 + cols;
      const uint16_t *sr0 = scales + (size_t)r * (size_t)groups;
      const uint16_t *sr1 = sr0 + groups;
      float sw0[96], sw1[96];
      int g0 = 0;
      for (; g0 + 8 <= groups; g0 += 8) {
        uint16x8_t h0 = vld1q_u16(sr0 + g0);
        uint16x8_t h1 = vld1q_u16(sr1 + g0);
        float16x8_t f0 = vreinterpretq_f16_u16(h0);
        float16x8_t f1 = vreinterpretq_f16_u16(h1);
        vst1q_f32(sw0 + g0, vcvt_f32_f16(vget_low_f16(f0)));
        vst1q_f32(sw0 + g0 + 4, vcvt_f32_f16(vget_high_f16(f0)));
        vst1q_f32(sw1 + g0, vcvt_f32_f16(vget_low_f16(f1)));
        vst1q_f32(sw1 + g0 + 4, vcvt_f32_f16(vget_high_f16(f1)));
      }
      for (; g0 < groups; ++g0) {
        sw0[g0] = ttdd_f16_to_f32(sr0[g0]);
        sw1[g0] = ttdd_f16_to_f32(sr1[g0]);
      }
      float32x4_t a00 = vdupq_n_f32(0.0f), a01 = a00, a02 = a00, a03 = a00;
      float32x4_t a10 = a00, a11 = a00, a12 = a00, a13 = a00;
      for (int g = 0; g < groups; ++g) {
        int8x16_t w00 = vld1q_s8(qr0 + g * 32);
        int8x16_t w01 = vld1q_s8(qr0 + g * 32 + 16);
        int8x16_t w10 = vld1q_s8(qr1 + g * 32);
        int8x16_t w11 = vld1q_s8(qr1 + g * 32 + 16);
        const float s0 = sw0[g];
        const float s1 = sw1[g];
        const int8_t *xg = xq + (size_t)g * 128u;
        const float *sg = xs + (size_t)g * 4u;
        int32x4_t d;
        int8x16_t x0 = vld1q_s8(xg + 0);
        int8x16_t x1 = vld1q_s8(xg + 16);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a00 = vmlaq_n_f32(a00, vcvtq_f32_s32(d), s0 * sg[0]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a10 = vmlaq_n_f32(a10, vcvtq_f32_s32(d), s1 * sg[0]);
        x0 = vld1q_s8(xg + 32);
        x1 = vld1q_s8(xg + 48);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a01 = vmlaq_n_f32(a01, vcvtq_f32_s32(d), s0 * sg[1]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a11 = vmlaq_n_f32(a11, vcvtq_f32_s32(d), s1 * sg[1]);
        x0 = vld1q_s8(xg + 64);
        x1 = vld1q_s8(xg + 80);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a02 = vmlaq_n_f32(a02, vcvtq_f32_s32(d), s0 * sg[2]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a12 = vmlaq_n_f32(a12, vcvtq_f32_s32(d), s1 * sg[2]);
        x0 = vld1q_s8(xg + 96);
        x1 = vld1q_s8(xg + 112);
        d = vdotq_s32(vdupq_n_s32(0), w00, x0);
        d = vdotq_s32(d, w01, x1);
        a03 = vmlaq_n_f32(a03, vcvtq_f32_s32(d), s0 * sg[3]);
        d = vdotq_s32(vdupq_n_s32(0), w10, x0);
        d = vdotq_s32(d, w11, x1);
        a13 = vmlaq_n_f32(a13, vcvtq_f32_s32(d), s1 * sg[3]);
      }
      out_bf16[0 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a00));
      out_bf16[1 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a01));
      out_bf16[2 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a02));
      out_bf16[3 * (size_t)out_stride + (size_t)r] = ttdd_f32_to_bf16_rne(vaddvq_f32(a03));
      out_bf16[0 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a10));
      out_bf16[1 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a11));
      out_bf16[2 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a12));
      out_bf16[3 * (size_t)out_stride + (size_t)(r + 1)] = ttdd_f32_to_bf16_rne(vaddvq_f32(a13));
    }
    for (; r < rows; ++r) {
      ttdd_cpu_q8_gemv_m4_sdot_pre(qs + (size_t)r * (size_t)cols,
                                   scales + (size_t)r * (size_t)groups,
                                   xq, xs, out_bf16 + (size_t)r,
                                   1, cols, M, out_stride);
    }
    return;
  }
  ttdd_cpu_q8_gemv_m4_sdot_pre(qs, scales, xq, xs, out_bf16, rows, cols, M, out_stride);
#else
  (void)qs; (void)scales; (void)xq; (void)xs; (void)out_bf16;
  (void)rows; (void)cols; (void)M; (void)out_stride;
#endif
}

/* CPU NEON/vectorized equivalents of V2 wide-residual kernels
 * (`v2_wide_write_inplace_bf16` and `v2_wide_read_norm_bf16`).
 * Bit-exact float operation order matches the Metal kernels (BF16 round-to-
 * nearest-even at the same points, fmaf for the fused multiply-add, and the
 * 32-lane XOR reduction tree for RMSNorm). */
void ttdd_cpu_wide_write_inplace_bf16(
    uint16_t *streams,
    const uint16_t *update,
    const uint16_t *write_logit,
    const uint16_t *retention_logit,
    int tokens,
    float max_forget);
void ttdd_cpu_wide_read_norm_bf16(
    const uint16_t *streams,
    const uint16_t *read_logit,
    const uint16_t *norm_weight,
    uint16_t *output,
    int tokens,
    float eps);

void ttdd_cpu_wide_write_inplace_bf16(
    uint16_t *streams,
    const uint16_t *update,
    const uint16_t *write_logit,
    const uint16_t *retention_logit,
    int tokens,
    float max_forget) {
#if defined(__aarch64__)
  if (streams == NULL || update == NULL || write_logit == NULL ||
      retention_logit == NULL || tokens <= 0) {
    return;
  }
  float wf[3], rf[3];
  for (int s = 0; s < 3; ++s) {
    const float wl = ttdd_bf16_to_f32(write_logit[s]);
    const float rl = ttdd_bf16_to_f32(retention_logit[s]);
    wf[s] = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(2.0f / (1.0f + expf(-wl))));
    rf[s] = ttdd_bf16_to_f32(
        ttdd_f32_to_bf16_rne(1.0f - max_forget / (1.0f + expf(rl))));
  }
  for (int m = 0; m < tokens; ++m) {
    const uint16_t *upd = update + (size_t)m * 3072u;
    uint16_t *base = streams + (size_t)m * 3u * 3072u;
    int col = 0;
    for (; col + 4 <= 3072; col += 4) {
      uint16x4_t vu = vld1_u16(upd + col);
      uint32x4_t ui = vshlq_n_u32(vmovl_u16(vu), 16);
      float32x4_t uf = vreinterpretq_f32_u32(ui);
      for (int s = 0; s < 3; ++s) {
        uint16_t *sp = base + (size_t)s * 3072u + col;
        uint16x4_t vo = vld1_u16(sp);
        uint32x4_t oi = vshlq_n_u32(vmovl_u16(vo), 16);
        float32x4_t of = vreinterpretq_f32_u32(oi);
        float32x4_t term = vmulq_f32(of, vdupq_n_f32(rf[s]));
        float32x4_t res = vfmaq_f32(term, uf, vdupq_n_f32(wf[s]));
        uint32x4_t bits = vreinterpretq_u32_f32(res);
        /* finite BF16 RNE: (bits + 0x7FFF + lsb) >> 16 */
        uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vdupq_n_u32(1u));
        uint32x4_t rounded = vaddq_u32(
            vaddq_u32(bits, vdupq_n_u32(0x7FFFu)), lsb);
        uint16x4_t out = vmovn_u32(vshrq_n_u32(rounded, 16));
        vst1_u16(sp, out);
      }
    }
    for (; col < 3072; ++col) {
      const float uVal = ttdd_bf16_to_f32(upd[col]);
      for (int s = 0; s < 3; ++s) {
        uint16_t *slot = base + (size_t)s * 3072u + col;
        const float oldVal = ttdd_bf16_to_f32(*slot);
        *slot = ttdd_f32_to_bf16_rne(fmaf(uVal, wf[s], oldVal * rf[s]));
      }
    }
  }
#else
  (void)streams; (void)update; (void)write_logit; (void)retention_logit;
  (void)tokens; (void)max_forget;
#endif
}

void ttdd_cpu_wide_read_norm_bf16(
    const uint16_t *streams,
    const uint16_t *read_logit,
    const uint16_t *norm_weight,
    uint16_t *output,
    int tokens,
    float eps) {
#if defined(__aarch64__)
  if (streams == NULL || read_logit == NULL || norm_weight == NULL ||
      output == NULL || tokens <= 0) {
    return;
  }
  float factors[3];
  for (int s = 0; s < 3; ++s) {
    const float logit = ttdd_bf16_to_f32(read_logit[s]);
    factors[s] = ttdd_bf16_to_f32(
        ttdd_f32_to_bf16_rne(1.0f / (1.0f + expf(-logit))));
  }
  float weightF[3072];
  for (int c = 0; c < 3072; c += 8) {
    uint16x8_t h = vld1q_u16(norm_weight + c);
    uint32x4_t lo = vshll_n_u16(vget_low_u16(h), 16);
    uint32x4_t hi = vshll_n_u16(vget_high_u16(h), 16);
    vst1q_f32(weightF + c, vreinterpretq_f32_u32(lo));
    vst1q_f32(weightF + c + 4, vreinterpretq_f32_u32(hi));
  }
  const float32x4_t vf0 = vdupq_n_f32(factors[0]);
  const float32x4_t vf1 = vdupq_n_f32(factors[1]);
  const float32x4_t vf2 = vdupq_n_f32(factors[2]);
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const uint32x4_t vround = vdupq_n_u32(0x7FFFu);
  const uint32x4_t vone = vdupq_n_u32(1u);
  const uint32x4_t vhiMask = vdupq_n_u32(0xFFFF0000u);
  for (int m = 0; m < tokens; ++m) {
    const uint16_t *base = streams + (size_t)m * 3u * 3072u;
    float32x4_t sums[8];
    for (int g = 0; g < 8; ++g) sums[g] = vzero;
    for (int k = 0; k < 96; ++k) {
      const int col = k * 32;
      for (int g = 0; g < 4; ++g) {
        const int off = col + g * 8;
        const uint16x8_t a = vld1q_u16(base + 0 * 3072 + off);
        const uint16x8_t b = vld1q_u16(base + 1 * 3072 + off);
        const uint16x8_t c = vld1q_u16(base + 2 * 3072 + off);
        const uint32x4_t aL = vshll_n_u16(vget_low_u16(a), 16);
        const uint32x4_t aH = vshll_n_u16(vget_high_u16(a), 16);
        const uint32x4_t bL = vshll_n_u16(vget_low_u16(b), 16);
        const uint32x4_t bH = vshll_n_u16(vget_high_u16(b), 16);
        const uint32x4_t cL = vshll_n_u16(vget_low_u16(c), 16);
        const uint32x4_t cH = vshll_n_u16(vget_high_u16(c), 16);
        float32x4_t xL = vmulq_f32(vf0, vreinterpretq_f32_u32(aL));
        xL = vfmaq_f32(xL, vf1, vreinterpretq_f32_u32(bL));
        xL = vfmaq_f32(xL, vf2, vreinterpretq_f32_u32(cL));
        float32x4_t xH = vmulq_f32(vf0, vreinterpretq_f32_u32(aH));
        xH = vfmaq_f32(xH, vf1, vreinterpretq_f32_u32(bH));
        xH = vfmaq_f32(xH, vf2, vreinterpretq_f32_u32(cH));
        const uint32x4_t bitsL = vreinterpretq_u32_f32(xL);
        const uint32x4_t bitsH = vreinterpretq_u32_f32(xH);
        const uint32x4_t lsbL = vandq_u32(vshrq_n_u32(bitsL, 16), vone);
        const uint32x4_t lsbH = vandq_u32(vshrq_n_u32(bitsH, 16), vone);
        const uint32x4_t rndL = vandq_u32(vaddq_u32(vaddq_u32(bitsL, vround), lsbL), vhiMask);
        const uint32x4_t rndH = vandq_u32(vaddq_u32(vaddq_u32(bitsH, vround), lsbH), vhiMask);
        const float32x4_t rL = vreinterpretq_f32_u32(rndL);
        const float32x4_t rH = vreinterpretq_f32_u32(rndH);
        sums[g * 2 + 0] = vfmaq_f32(sums[g * 2 + 0], rL, rL);
        sums[g * 2 + 1] = vfmaq_f32(sums[g * 2 + 1], rH, rH);
      }
    }
    float laneSum[32];
    for (int g = 0; g < 8; ++g) vst1q_f32(laneSum + g * 4, sums[g]);
    for (int off = 16; off >= 1; off >>= 1) {
      for (int i = 0; i < off; ++i) laneSum[i] = laneSum[i] + laneSum[i + off];
    }
    const float inv = 1.0f / sqrtf(laneSum[0] * (1.0f / 3072.0f) + eps);
    const float32x4_t vinv = vdupq_n_f32(inv);
    uint16_t *out = output + (size_t)m * 3072u;
    for (int k = 0; k < 96; ++k) {
      const int col = k * 32;
      for (int g = 0; g < 4; ++g) {
        const int off = col + g * 8;
        const uint16x8_t a = vld1q_u16(base + 0 * 3072 + off);
        const uint16x8_t b = vld1q_u16(base + 1 * 3072 + off);
        const uint16x8_t c = vld1q_u16(base + 2 * 3072 + off);
        const uint32x4_t aL = vshll_n_u16(vget_low_u16(a), 16);
        const uint32x4_t aH = vshll_n_u16(vget_high_u16(a), 16);
        const uint32x4_t bL = vshll_n_u16(vget_low_u16(b), 16);
        const uint32x4_t bH = vshll_n_u16(vget_high_u16(b), 16);
        const uint32x4_t cL = vshll_n_u16(vget_low_u16(c), 16);
        const uint32x4_t cH = vshll_n_u16(vget_high_u16(c), 16);
        float32x4_t xL = vmulq_f32(vf0, vreinterpretq_f32_u32(aL));
        xL = vfmaq_f32(xL, vf1, vreinterpretq_f32_u32(bL));
        xL = vfmaq_f32(xL, vf2, vreinterpretq_f32_u32(cL));
        float32x4_t xH = vmulq_f32(vf0, vreinterpretq_f32_u32(aH));
        xH = vfmaq_f32(xH, vf1, vreinterpretq_f32_u32(bH));
        xH = vfmaq_f32(xH, vf2, vreinterpretq_f32_u32(cH));
        const uint32x4_t bitsL = vreinterpretq_u32_f32(xL);
        const uint32x4_t bitsH = vreinterpretq_u32_f32(xH);
        const uint32x4_t lsbL = vandq_u32(vshrq_n_u32(bitsL, 16), vone);
        const uint32x4_t lsbH = vandq_u32(vshrq_n_u32(bitsH, 16), vone);
        const uint32x4_t rndL = vandq_u32(vaddq_u32(vaddq_u32(bitsL, vround), lsbL), vhiMask);
        const uint32x4_t rndH = vandq_u32(vaddq_u32(vaddq_u32(bitsH, vround), lsbH), vhiMask);
        const float32x4_t rL = vreinterpretq_f32_u32(rndL);
        const float32x4_t rH = vreinterpretq_f32_u32(rndH);
        const float32x4_t yL = vmulq_f32(vmulq_f32(rL, vinv), vld1q_f32(weightF + off));
        const float32x4_t yH = vmulq_f32(vmulq_f32(rH, vinv), vld1q_f32(weightF + off + 4));
        const uint32x4_t ybL = vreinterpretq_u32_f32(yL);
        const uint32x4_t ybH = vreinterpretq_u32_f32(yH);
        const uint32x4_t ylL = vandq_u32(vshrq_n_u32(ybL, 16), vone);
        const uint32x4_t ylH = vandq_u32(vshrq_n_u32(ybH, 16), vone);
        const uint32x4_t yrL = vshrq_n_u32(vaddq_u32(vaddq_u32(ybL, vround), ylL), 16);
        const uint32x4_t yrH = vshrq_n_u32(vaddq_u32(vaddq_u32(ybH, vround), ylH), 16);
        vst1_u16(out + off, vmovn_u32(yrL));
        vst1_u16(out + off + 4, vmovn_u32(yrH));
      }
    }
  }
#else
  (void)streams; (void)read_logit; (void)norm_weight; (void)output;
  (void)tokens; (void)eps;
#endif
}

void ttdd_cpu_shortcut_down_gate_rows(
    const uint16_t *x_sc_bf16,
    const int8_t *down_qs,
    const uint16_t *down_scales_half,
    const uint16_t *gate_bf16,
    uint16_t *z_latent_bf16,
    float *gate_logits,
    int M,
    int latent_rows,
    int gate_rows,
    int cols,
    int row_start,
    int row_end);
void ttdd_cpu_shortcut_prep_x(
    const uint16_t *x_sc_bf16,
    float *xf,
    int M,
    int cols);
void ttdd_cpu_shortcut_down_gate_rows_pre(
    const float *xf,
    const int8_t *down_qs,
    const uint16_t *down_scales_half,
    const uint16_t *gate_bf16,
    uint16_t *z_latent_bf16,
    float *gate_logits,
    int M,
    int latent_rows,
    int gate_rows,
    int cols,
    int row_start,
    int row_end);
void ttdd_cpu_router_topk10(
    const float *gate_logits,
    const float *biases,
    uint16_t *top10_ids,
    float *top10_wts,
    int M);

#if defined(__aarch64__)
static inline void ttdd_shortcut_q8_to_f4(int8x16_t qv, float32x4_t out[4]) {
  int16x8_t qlo = vmovl_s8(vget_low_s8(qv));
  int16x8_t qhi = vmovl_s8(vget_high_s8(qv));
  out[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qlo)));
  out[1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qlo)));
  out[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(qhi)));
  out[3] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(qhi)));
}
static inline void ttdd_shortcut_bf16_to_f4(const uint16_t *w, float32x4_t out[4]) {
  uint16x4_t u0 = vld1_u16(w + 0);
  uint16x4_t u1 = vld1_u16(w + 4);
  uint16x4_t u2 = vld1_u16(w + 8);
  uint16x4_t u3 = vld1_u16(w + 12);
  out[0] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(u0), 16));
  out[1] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(u1), 16));
  out[2] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(u2), 16));
  out[3] = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(u3), 16));
}
static inline float ttdd_shortcut_dotf4(const float32x4_t w[4], const float *x) {
  const float s0 = vaddvq_f32(vmulq_f32(w[0], vld1q_f32(x + 0)));
  const float s1 = vaddvq_f32(vmulq_f32(w[1], vld1q_f32(x + 4)));
  const float s2 = vaddvq_f32(vmulq_f32(w[2], vld1q_f32(x + 8)));
  const float s3 = vaddvq_f32(vmulq_f32(w[3], vld1q_f32(x + 12)));
  return (s0 + s1) + (s2 + s3);
}
/* Pairwise-add formulation with identical rounding tree to `ttdd_shortcut_dotf4`:
 * (p0.x+p0.y)+(p0.z+p0.w) etc., then ((s0+s1)+(s2+s3)). */
static inline float ttdd_shortcut_dotf4_padd(const float32x4_t w[4], const float *x) {
  const float32x4_t p0 = vmulq_f32(w[0], vld1q_f32(x + 0));
  const float32x4_t p1 = vmulq_f32(w[1], vld1q_f32(x + 4));
  const float32x4_t p2 = vmulq_f32(w[2], vld1q_f32(x + 8));
  const float32x4_t p3 = vmulq_f32(w[3], vld1q_f32(x + 12));
  const float32x4_t q01 = vpaddq_f32(p0, p1);
  const float32x4_t q23 = vpaddq_f32(p2, p3);
  const float32x4_t q = vpaddq_f32(q01, q23);
  const float32x2_t a = vpadd_f32(vget_low_f32(q), vget_high_f32(q));
  return vget_lane_f32(a, 0) + vget_lane_f32(a, 1);
}
static inline void ttdd_shortcut_bf16_to_f4_fast(const uint16_t *w, float32x4_t out[4]) {
  const uint16x4_t u0 = vld1_u16(w + 0);
  const uint16x4_t u1 = vld1_u16(w + 4);
  const uint16x4_t u2 = vld1_u16(w + 8);
  const uint16x4_t u3 = vld1_u16(w + 12);
  out[0] = vreinterpretq_f32_u32(vshll_n_u16(u0, 16));
  out[1] = vreinterpretq_f32_u32(vshll_n_u16(u1, 16));
  out[2] = vreinterpretq_f32_u32(vshll_n_u16(u2, 16));
  out[3] = vreinterpretq_f32_u32(vshll_n_u16(u3, 16));
}
#endif

void ttdd_cpu_shortcut_down_gate_rows(
    const uint16_t *x_sc_bf16,
    const int8_t *down_qs,
    const uint16_t *down_scales_half,
    const uint16_t *gate_bf16,
    uint16_t *z_latent_bf16,
    float *gate_logits,
    int M,
    int latent_rows,
    int gate_rows,
    int cols,
    int row_start,
    int row_end) {
#if defined(__aarch64__)
  if (x_sc_bf16 == NULL || down_qs == NULL || down_scales_half == NULL ||
      gate_bf16 == NULL || z_latent_bf16 == NULL || gate_logits == NULL ||
      M <= 0 || M > 4 || latent_rows <= 0 || gate_rows <= 0 ||
      cols <= 0 || cols > 3072 || (cols & 31) != 0 ||
      row_start < 0 || row_end > latent_rows + gate_rows || row_start >= row_end) {
    return;
  }
  const int groups = cols >> 5;
  const int total_rows = latent_rows + gate_rows;
  float xf[4][3072];
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_sc_bf16 + (size_t)m * (size_t)cols;
    for (int c = 0; c < cols; ++c) xf[m][c] = ttdd_bf16_to_f32(xr[c]);
  }
  for (int row = row_start; row < row_end; ++row) {
    if (row >= total_rows) break;
    float acc[4][16] = {{0}};
    if (row < latent_rows) {
      const int8_t *qr = down_qs + (size_t)row * (size_t)cols;
      const uint16_t *sr = down_scales_half + (size_t)row * (size_t)groups;
      for (int tileBase = 0; tileBase < cols; tileBase += 512) {
        for (int sub = 0; sub < 512; sub += 256) {
          const int base = tileBase + sub;
          for (int l = 0; l < 16; ++l) {
            const int col = base + l * 16;
            if (col + 16 <= cols) {
              const float sc = ttdd_f16_to_f32(sr[col >> 5]);
              float32x4_t w[4];
              ttdd_shortcut_q8_to_f4(vld1q_s8(qr + col), w);
              for (int m = 0; m < M; ++m) {
                const float dot = ttdd_shortcut_dotf4(w, &xf[m][col]);
                acc[m][l] = fmaf(dot, sc, acc[m][l]);
              }
            }
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        for (int off = 8; off >= 1; off >>= 1) {
          for (int i = 0; i < off; ++i) acc[m][i] = acc[m][i] + acc[m][i + off];
        }
        z_latent_bf16[(size_t)m * (size_t)latent_rows + (size_t)row] =
            ttdd_f32_to_bf16_rne(acc[m][0]);
      }
    } else {
      const int grow = row - latent_rows;
      const uint16_t *gr = gate_bf16 + (size_t)grow * (size_t)cols;
      for (int tileBase = 0; tileBase < cols; tileBase += 512) {
        for (int sub = 0; sub < 512; sub += 256) {
          const int base = tileBase + sub;
          for (int l = 0; l < 16; ++l) {
            const int col = base + l * 16;
            if (col + 16 <= cols) {
              float32x4_t w[4];
              ttdd_shortcut_bf16_to_f4(gr + col, w);
              for (int m = 0; m < M; ++m) {
                const float dot = ttdd_shortcut_dotf4(w, &xf[m][col]);
                acc[m][l] = acc[m][l] + dot;
              }
            }
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        for (int off = 8; off >= 1; off >>= 1) {
          for (int i = 0; i < off; ++i) acc[m][i] = acc[m][i] + acc[m][i + off];
        }
        gate_logits[(size_t)m * (size_t)gate_rows + (size_t)grow] = acc[m][0];
      }
    }
  }
#else
  (void)x_sc_bf16; (void)down_qs; (void)down_scales_half; (void)gate_bf16;
  (void)z_latent_bf16; (void)gate_logits; (void)M; (void)latent_rows;
  (void)gate_rows; (void)cols; (void)row_start; (void)row_end;
#endif
}

void ttdd_cpu_shortcut_prep_x(
    const uint16_t *x_sc_bf16,
    float *xf,
    int M,
    int cols) {
#if defined(__aarch64__)
  if (x_sc_bf16 == NULL || xf == NULL || M <= 0 || M > 4 ||
      cols <= 0 || cols > 3072) {
    return;
  }
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_sc_bf16 + (size_t)m * (size_t)cols;
    float *dst = xf + (size_t)m * (size_t)cols;
    for (int c = 0; c < cols; ++c) dst[c] = ttdd_bf16_to_f32(xr[c]);
  }
#else
  (void)x_sc_bf16; (void)xf; (void)M; (void)cols;
#endif
}

void ttdd_cpu_shortcut_down_gate_rows_pre(
    const float *xf,
    const int8_t *down_qs,
    const uint16_t *down_scales_half,
    const uint16_t *gate_bf16,
    uint16_t *z_latent_bf16,
    float *gate_logits,
    int M,
    int latent_rows,
    int gate_rows,
    int cols,
    int row_start,
    int row_end) {
#if defined(__aarch64__)
  if (xf == NULL || down_qs == NULL || down_scales_half == NULL ||
      gate_bf16 == NULL || z_latent_bf16 == NULL || gate_logits == NULL ||
      M <= 0 || M > 4 || latent_rows <= 0 || gate_rows <= 0 ||
      cols <= 0 || cols > 3072 || (cols & 31) != 0 ||
      row_start < 0 || row_end > latent_rows + gate_rows || row_start >= row_end) {
    return;
  }
  const int groups = cols >> 5;
  const int total_rows = latent_rows + gate_rows;
  for (int row = row_start; row < row_end; ++row) {
    if (row >= total_rows) break;
    float acc[4][16] = {{0}};
    if (row < latent_rows) {
      const int8_t *qr = down_qs + (size_t)row * (size_t)cols;
      const uint16_t *sr = down_scales_half + (size_t)row * (size_t)groups;
      for (int tileBase = 0; tileBase < cols; tileBase += 512) {
        for (int sub = 0; sub < 512; sub += 256) {
          const int base = tileBase + sub;
          for (int l = 0; l < 16; ++l) {
            const int col = base + l * 16;
            if (col + 16 <= cols) {
              const float sc = ttdd_f16_to_f32(sr[col >> 5]);
              float32x4_t w[4];
              ttdd_shortcut_q8_to_f4(vld1q_s8(qr + col), w);
              for (int m = 0; m < M; ++m) {
                const float dot = ttdd_shortcut_dotf4_padd(w, xf + (size_t)m * (size_t)cols + col);
                acc[m][l] = fmaf(dot, sc, acc[m][l]);
              }
            }
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        for (int off = 8; off >= 1; off >>= 1) {
          for (int i = 0; i < off; ++i) acc[m][i] = acc[m][i] + acc[m][i + off];
        }
        z_latent_bf16[(size_t)m * (size_t)latent_rows + (size_t)row] =
            ttdd_f32_to_bf16_rne(acc[m][0]);
      }
    } else {
      const int grow = row - latent_rows;
      const uint16_t *gr = gate_bf16 + (size_t)grow * (size_t)cols;
      for (int tileBase = 0; tileBase < cols; tileBase += 512) {
        for (int sub = 0; sub < 512; sub += 256) {
          const int base = tileBase + sub;
          for (int l = 0; l < 16; ++l) {
            const int col = base + l * 16;
            if (col + 16 <= cols) {
              float32x4_t w[4];
              ttdd_shortcut_bf16_to_f4_fast(gr + col, w);
              for (int m = 0; m < M; ++m) {
                const float dot = ttdd_shortcut_dotf4_padd(w, xf + (size_t)m * (size_t)cols + col);
                acc[m][l] = acc[m][l] + dot;
              }
            }
          }
        }
      }
      for (int m = 0; m < M; ++m) {
        for (int off = 8; off >= 1; off >>= 1) {
          for (int i = 0; i < off; ++i) acc[m][i] = acc[m][i] + acc[m][i + off];
        }
        gate_logits[(size_t)m * (size_t)gate_rows + (size_t)grow] = acc[m][0];
      }
    }
  }
#else
  (void)xf; (void)down_qs; (void)down_scales_half; (void)gate_bf16;
  (void)z_latent_bf16; (void)gate_logits; (void)M; (void)latent_rows;
  (void)gate_rows; (void)cols; (void)row_start; (void)row_end;
#endif
}

void ttdd_cpu_router_topk10(
    const float *gate_logits,
    const float *biases,
    uint16_t *top10_ids,
    float *top10_wts,
    int M) {
  if (gate_logits == NULL || biases == NULL || top10_ids == NULL ||
      top10_wts == NULL || M <= 0 || M > 4) {
    return;
  }
  for (int m = 0; m < M; ++m) {
    const float *lRow = gate_logits + (size_t)m * 512u;
    float keys[512];
    for (int e = 0; e < 512; ++e) {
      const float s = 1.0f / (1.0f + expf(-lRow[e]));
      float k = s + biases[e];
      if (isnan(k)) k = INFINITY;
      keys[e] = k;
    }
    unsigned char used[512];
    memset(used, 0, sizeof(used));
    float sum = 0.0f;
    for (int k = 0; k < 10; ++k) {
      float bestVal = -INFINITY;
      int bestIdx = 512;
      for (int e = 0; e < 512; ++e) {
        if (used[e]) continue;
        const float v = keys[e];
        if (v > bestVal || (v == bestVal && e < bestIdx)) {
          bestVal = v;
          bestIdx = e;
        }
      }
      used[bestIdx] = 1;
      const float raw = 1.0f / (1.0f + expf(-lRow[bestIdx]));
      top10_ids[(size_t)m * 10u + (size_t)k] = (uint16_t)bestIdx;
      top10_wts[(size_t)m * 10u + (size_t)k] = raw;
      sum += raw;
    }
    const float inv = 3.16f / fmaxf(sum, 1e-20f);
    for (int k = 0; k < 10; ++k) {
      top10_wts[(size_t)m * 10u + (size_t)k] *= inv;
    }
  }
}

void ttdd_cpu_init_wide_streams_bf16(const uint16_t *emb_bf16,
                                     uint16_t *streams_out, int tokens) {
  if (emb_bf16 == NULL || streams_out == NULL || tokens <= 0) return;
  for (int m = 0; m < tokens; ++m) {
    const uint16_t *src = emb_bf16 + (size_t)m * 3072u;
    uint16_t *dst = streams_out + (size_t)m * 3u * 3072u;
    memcpy(dst + 0u * 3072u, src, 3072u * sizeof(uint16_t));
    memcpy(dst + 1u * 3072u, src, 3072u * sizeof(uint16_t));
    memcpy(dst + 2u * 3072u, src, 3072u * sizeof(uint16_t));
  }
}

/* Bit-exact CPU NEON match to Metal `v2_aux_bf16_linear` (`w_decay [6, 3072]`,
 * `w_beta [18, 3072]`, `weights_proj [4, 3072]`): 32 lanes stride by 128 (`lane*4`),
 * 4 sequential FMAs per step, then a 32-lane pairwise SIMD reduction tree. */
void ttdd_cpu_bf16_linear(const uint16_t *weights_bf16, const uint16_t *x_bf16,
                          uint16_t *y_bf16, int rows, int cols, int M) {
#if defined(__aarch64__)
  if (weights_bf16 == NULL || x_bf16 == NULL || y_bf16 == NULL ||
      rows <= 0 || cols <= 0 || (cols & 127) != 0 || M <= 0 || M > 4) {
    return;
  }
  float xf[4][3072];
  if (cols > 3072) return;
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_bf16 + (size_t)m * (size_t)cols;
    for (int c = 0; c < cols; c += 8) {
      uint16x8_t h = vld1q_u16(xr + c);
      vst1q_f32(&xf[m][c], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
      vst1q_f32(&xf[m][c + 4], vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)));
    }
  }
  for (int r = 0; r < rows; ++r) {
    const uint16_t *wr = weights_bf16 + (size_t)r * (size_t)cols;
    float lane_acc[4][32];
    memset(lane_acc, 0, sizeof(lane_acc));
    for (int base = 0; base < cols; base += 128) {
      for (int lane = 0; lane < 32; ++lane) {
        const int c = base + lane * 4;
        uint16x4_t wu = vld1_u16(wr + c);
        float32x4_t wf = vreinterpretq_f32_u32(vshll_n_u16(wu, 16));
        const float w0 = vgetq_lane_f32(wf, 0);
        const float w1 = vgetq_lane_f32(wf, 1);
        const float w2 = vgetq_lane_f32(wf, 2);
        const float w3 = vgetq_lane_f32(wf, 3);
        for (int m = 0; m < M; ++m) {
          const float *xp = &xf[m][c];
          float a = lane_acc[m][lane];
          a = fmaf(w0, xp[0], a);
          a = fmaf(w1, xp[1], a);
          a = fmaf(w2, xp[2], a);
          a = fmaf(w3, xp[3], a);
          lane_acc[m][lane] = a;
        }
      }
    }
    for (int m = 0; m < M; ++m) {
      for (int off = 16; off >= 1; off >>= 1) {
        for (int i = 0; i < off; ++i) {
          lane_acc[m][i] = lane_acc[m][i] + lane_acc[m][i + off];
        }
      }
      y_bf16[(size_t)m * (size_t)rows + (size_t)r] =
          ttdd_f32_to_bf16_rne(lane_acc[m][0]);
    }
  }
#else
  (void)weights_bf16; (void)x_bf16; (void)y_bf16;
  (void)rows; (void)cols; (void)M;
#endif
}

static inline float ttdd_nemo_sqrelu_f32(float x) {
  float clamped = 16.0f * tanhf(x * 0.0625f);
  float r = clamped > 0.0f ? clamped : 0.0f;
  return r * r;
}

/* Bit-exact CPU NEON match to Metal `q8_g32_gemv_m1` / `q8_g32_gemv_m1_to_4`
 * (`sharedW1`, `sharedW2`, etc.) for `M <= 4`. */
void ttdd_cpu_q8_gemv_exact_bf16(const int8_t *qs, const uint16_t *scales_half,
                                 const uint16_t *x_bf16, uint16_t *y_bf16,
                                 int rows, int cols, int M,
                                 int activation_mode, int row_start,
                                 int row_end) {
#if defined(__aarch64__)
  if (qs == NULL || scales_half == NULL || x_bf16 == NULL || y_bf16 == NULL ||
      rows <= 0 || cols <= 0 || cols > 3072 || (cols & 31) != 0 ||
      M <= 0 || M > 4 || row_start < 0 || row_end > rows || row_start >= row_end) {
    return;
  }
  const int groups = cols >> 5;
  float xf[4][3072];
  for (int m = 0; m < M; ++m) {
    const uint16_t *xr = x_bf16 + (size_t)m * (size_t)cols;
    int c = 0;
    for (; c + 8 <= cols; c += 8) {
      uint16x8_t h = vld1q_u16(xr + c);
      vst1q_f32(&xf[m][c], vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16)));
      vst1q_f32(&xf[m][c + 4], vreinterpretq_f32_u32(vshll_n_u16(vget_high_u16(h), 16)));
    }
    for (; c < cols; ++c) xf[m][c] = ttdd_bf16_to_f32(xr[c]);
  }
  for (int r = row_start; r < row_end; ++r) {
    const int8_t *qr = qs + (size_t)r * (size_t)cols;
    const uint16_t *sr = scales_half + (size_t)r * (size_t)groups;
    float acc[4][16];
    memset(acc, 0, sizeof(acc));
    for (int tileBase = 0; tileBase < cols; tileBase += 512) {
      for (int sub = 0; sub < 512; sub += 256) {
        const int base = tileBase + sub;
        for (int l = 0; l < 16; ++l) {
          const int col = base + l * 16;
          if (col + 16 <= cols) {
            const float sc = ttdd_f16_to_f32(sr[col >> 5]);
            float32x4_t w[4];
            ttdd_shortcut_q8_to_f4(vld1q_s8(qr + col), w);
            for (int m = 0; m < M; ++m) {
              const float dot = ttdd_shortcut_dotf4_padd(w, &xf[m][col]);
              acc[m][l] = fmaf(dot, sc, acc[m][l]);
            }
          }
        }
      }
    }
    for (int m = 0; m < M; ++m) {
      for (int off = 8; off >= 1; off >>= 1) {
        for (int i = 0; i < off; ++i) acc[m][i] = acc[m][i] + acc[m][i + off];
      }
      float v = acc[m][0];
      const size_t dst_idx = (size_t)m * (size_t)rows + (size_t)r;
      if (activation_mode == 1) {
        v = ttdd_nemo_sqrelu_f32(v);
      } else if (activation_mode == 2) {
        v += ttdd_bf16_to_f32(y_bf16[dst_idx]);
      }
      y_bf16[dst_idx] = ttdd_f32_to_bf16_rne(v);
    }
  }
#else
  (void)qs; (void)scales_half; (void)x_bf16; (void)y_bf16;
  (void)rows; (void)cols; (void)M; (void)activation_mode;
  (void)row_start; (void)row_end;
#endif
}

struct ttdd_shortcut_pool {
  int num_workers;
  int p_workers;
  int e_workers;
  pthread_t threads[8];
  int worker_is_ecore[8];
  pthread_mutex_t mutex;
  pthread_cond_t cond_work;
  pthread_cond_t cond_done;

  uint64_t generation;
  int stop;
  int active_workers;

  const uint16_t *x_sc_bf16;
  const float *xf_pre;
  const int8_t *down_qs;
  const uint16_t *down_scales_half;
  const uint16_t *gate_bf16;
  uint16_t *z_latent_bf16;
  float *gate_logits;
  int M;
  int latent_rows;
  int gate_rows;
  int cols;
  int row_end;
  int chunk_rows;
  int next_row;
};

struct ttdd_shortcut_worker_arg {
  ttdd_shortcut_pool_t *pool;
  int worker_idx;
};

static inline void ttdd_shortcut_cpu_relax(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#endif
}

static void ttdd_shortcut_execute_job(ttdd_shortcut_pool_t *p) {
  const int end = p->row_end;
  const int chunk = p->chunk_rows > 0 ? p->chunk_rows : 32;
  const uint16_t *x_sc = p->x_sc_bf16;
  const float *xf = p->xf_pre;
  const int8_t *d_qs = p->down_qs;
  const uint16_t *d_sc = p->down_scales_half;
  const uint16_t *gate = p->gate_bf16;
  uint16_t *z = p->z_latent_bf16;
  float *logits = p->gate_logits;
  const int M = p->M;
  const int lrows = p->latent_rows;
  const int grows = p->gate_rows;
  const int cols = p->cols;

  for (;;) {
    const int r0 = __atomic_fetch_add(&p->next_row, chunk, __ATOMIC_RELAXED);
    if (r0 >= end) break;
    const int r1 = (r0 + chunk < end) ? (r0 + chunk) : end;
    if (xf != NULL) {
      ttdd_cpu_shortcut_down_gate_rows_pre(
          xf, d_qs, d_sc, gate, z, logits,
          M, lrows, grows, cols, r0, r1);
    } else {
      ttdd_cpu_shortcut_down_gate_rows(
          x_sc, d_qs, d_sc, gate, z, logits,
          M, lrows, grows, cols, r0, r1);
    }
  }
}

static void *ttdd_shortcut_worker_main(void *raw_arg) {
  struct ttdd_shortcut_worker_arg *arg = (struct ttdd_shortcut_worker_arg *)raw_arg;
  ttdd_shortcut_pool_t *p = arg->pool;
  const int is_ecore = p->worker_is_ecore[arg->worker_idx];
  free(arg);

  if (is_ecore) {
    (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    char c = 'E';
    (void)sysctlbyname("kern.sched_thread_bind_cluster_type", NULL, NULL, &c, 1);
    (void)pthread_setname_np("ttdd.v3.sc.ecore");
  } else {
    (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
    char c = 'P';
    (void)sysctlbyname("kern.sched_thread_bind_cluster_type", NULL, NULL, &c, 1);
    (void)pthread_setname_np("ttdd.v3.sc.pcore");
  }

  uint64_t seen_gen = 0;
  for (;;) {
    uint64_t g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE);
    if (g == seen_gen) {
      int spins = 0;
      while (spins < 256) {
        if (__atomic_load_n(&p->stop, __ATOMIC_RELAXED)) break;
        g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE);
        if (g != seen_gen) break;
        ttdd_shortcut_cpu_relax();
        spins++;
      }
    }
    if (g == seen_gen) {
      pthread_mutex_lock(&p->mutex);
      while (!p->stop &&
             __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE) == seen_gen) {
        pthread_cond_wait(&p->cond_work, &p->mutex);
      }
      if (p->stop) {
        pthread_mutex_unlock(&p->mutex);
        return NULL;
      }
      g = __atomic_load_n(&p->generation, __ATOMIC_ACQUIRE);
      pthread_mutex_unlock(&p->mutex);
    }
    seen_gen = g;
    ttdd_shortcut_execute_job(p);
    if (__atomic_sub_fetch(&p->active_workers, 1, __ATOMIC_RELEASE) == 0) {
      pthread_mutex_lock(&p->mutex);
      pthread_cond_broadcast(&p->cond_done);
      pthread_mutex_unlock(&p->mutex);
    }
  }
}

ttdd_shortcut_pool_t *ttdd_shortcut_pool_create(int p_workers, int e_workers) {
  if (p_workers < 0) p_workers = 0;
  if (e_workers < 0) e_workers = 0;
  if (p_workers + e_workers <= 0 || p_workers + e_workers > 8) return NULL;
  ttdd_shortcut_pool_t *p = (ttdd_shortcut_pool_t *)calloc(1, sizeof(*p));
  if (p == NULL) return NULL;
  p->p_workers = p_workers;
  p->e_workers = e_workers;
  p->num_workers = p_workers + e_workers;
  pthread_mutex_init(&p->mutex, NULL);
  pthread_cond_init(&p->cond_work, NULL);
  pthread_cond_init(&p->cond_done, NULL);

  int spawned = 0;
  for (int i = 0; i < p->num_workers; ++i) {
    p->worker_is_ecore[i] = (i >= p_workers) ? 1 : 0;
    struct ttdd_shortcut_worker_arg *arg =
        (struct ttdd_shortcut_worker_arg *)malloc(sizeof(*arg));
    if (arg == NULL) break;
    arg->pool = p;
    arg->worker_idx = i;
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    pthread_attr_set_qos_class_np(
        &attr,
        p->worker_is_ecore[i] ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INTERACTIVE,
        0);
    const int rc = pthread_create(&p->threads[i], &attr, ttdd_shortcut_worker_main, arg);
    pthread_attr_destroy(&attr);
    if (rc != 0) {
      free(arg);
      break;
    }
    spawned++;
  }
  if (spawned != p->num_workers) {
    pthread_mutex_lock(&p->mutex);
    __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
    pthread_cond_broadcast(&p->cond_work);
    pthread_mutex_unlock(&p->mutex);
    for (int i = 0; i < spawned; ++i) {
      pthread_join(p->threads[i], NULL);
    }
    pthread_cond_destroy(&p->cond_done);
    pthread_cond_destroy(&p->cond_work);
    pthread_mutex_destroy(&p->mutex);
    free(p);
    return NULL;
  }
  return p;
}

void ttdd_shortcut_pool_destroy(ttdd_shortcut_pool_t *p) {
  if (p == NULL) return;
  ttdd_shortcut_pool_wait_async(p);
  pthread_mutex_lock(&p->mutex);
  __atomic_store_n(&p->stop, 1, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&p->cond_work);
  pthread_mutex_unlock(&p->mutex);
  for (int i = 0; i < p->num_workers; ++i) {
    pthread_join(p->threads[i], NULL);
  }
  pthread_cond_destroy(&p->cond_done);
  pthread_cond_destroy(&p->cond_work);
  pthread_mutex_destroy(&p->mutex);
  free(p);
}

static void ttdd_shortcut_pool_publish_job(ttdd_shortcut_pool_t *p,
                                           const uint16_t *x_sc_bf16,
                                           const float *xf_pre,
                                           const int8_t *down_qs,
                                           const uint16_t *down_scales_half,
                                           const uint16_t *gate_bf16,
                                           uint16_t *z_latent_bf16,
                                           float *gate_logits,
                                           int M, int latent_rows, int gate_rows,
                                           int cols, int row_start, int row_end,
                                           int chunk_rows) {
  p->x_sc_bf16 = x_sc_bf16;
  p->xf_pre = xf_pre;
  p->down_qs = down_qs;
  p->down_scales_half = down_scales_half;
  p->gate_bf16 = gate_bf16;
  p->z_latent_bf16 = z_latent_bf16;
  p->gate_logits = gate_logits;
  p->M = M;
  p->latent_rows = latent_rows;
  p->gate_rows = gate_rows;
  p->cols = cols;
  p->row_end = row_end;
  p->chunk_rows = chunk_rows > 0 ? chunk_rows : 32;
  __atomic_store_n(&p->next_row, row_start, __ATOMIC_RELAXED);
  __atomic_store_n(&p->active_workers, p->num_workers, __ATOMIC_RELAXED);

  pthread_mutex_lock(&p->mutex);
  const uint64_t next_gen = p->generation + 1u;
  __atomic_store_n(&p->generation, next_gen, __ATOMIC_RELEASE);
  pthread_cond_broadcast(&p->cond_work);
  pthread_mutex_unlock(&p->mutex);
}

void ttdd_shortcut_pool_wait_async(ttdd_shortcut_pool_t *p) {
  if (p == NULL) return;
  if (__atomic_load_n(&p->active_workers, __ATOMIC_ACQUIRE) == 0) return;
  /* Steal any remaining unstarted row chunks while waiting! */
  ttdd_shortcut_execute_job(p);
  int spins = 0;
  while (__atomic_load_n(&p->active_workers, __ATOMIC_ACQUIRE) > 0) {
    if (spins < 512) {
      ttdd_shortcut_cpu_relax();
      spins++;
    } else {
      pthread_mutex_lock(&p->mutex);
      while (__atomic_load_n(&p->active_workers, __ATOMIC_ACQUIRE) > 0) {
        pthread_cond_wait(&p->cond_done, &p->mutex);
      }
      pthread_mutex_unlock(&p->mutex);
      break;
    }
  }
}

void ttdd_shortcut_pool_submit_async(ttdd_shortcut_pool_t *p,
                                     const uint16_t *x_sc_bf16,
                                     const float *xf_pre,
                                     const int8_t *down_qs,
                                     const uint16_t *down_scales_half,
                                     const uint16_t *gate_bf16,
                                     uint16_t *z_latent_bf16,
                                     float *gate_logits,
                                     int M, int latent_rows, int gate_rows,
                                     int cols, int row_start, int row_end,
                                     int chunk_rows) {
  if (p == NULL || row_start >= row_end) return;
  ttdd_shortcut_pool_wait_async(p);
  ttdd_shortcut_pool_publish_job(
      p, x_sc_bf16, xf_pre, down_qs, down_scales_half, gate_bf16,
      z_latent_bf16, gate_logits, M, latent_rows, gate_rows, cols,
      row_start, row_end, chunk_rows);
}

void ttdd_shortcut_pool_run_sync(ttdd_shortcut_pool_t *p,
                                 const uint16_t *x_sc_bf16,
                                 const float *xf_pre,
                                 const int8_t *down_qs,
                                 const uint16_t *down_scales_half,
                                 const uint16_t *gate_bf16,
                                 uint16_t *z_latent_bf16,
                                 float *gate_logits,
                                 int M, int latent_rows, int gate_rows,
                                 int cols, int row_start, int row_end,
                                 int chunk_rows, int caller_participates) {
  if (p == NULL || row_start >= row_end) return;
  ttdd_shortcut_pool_wait_async(p);
  ttdd_shortcut_pool_publish_job(
      p, x_sc_bf16, xf_pre, down_qs, down_scales_half, gate_bf16,
      z_latent_bf16, gate_logits, M, latent_rows, gate_rows, cols,
      row_start, row_end, chunk_rows);
  if (caller_participates) {
    ttdd_shortcut_execute_job(p);
  }
  int spins = 0;
  while (__atomic_load_n(&p->active_workers, __ATOMIC_ACQUIRE) > 0) {
    if (spins < 512) {
      ttdd_shortcut_cpu_relax();
      spins++;
    } else {
      pthread_mutex_lock(&p->mutex);
      while (__atomic_load_n(&p->active_workers, __ATOMIC_ACQUIRE) > 0) {
        pthread_cond_wait(&p->cond_done, &p->mutex);
      }
      pthread_mutex_unlock(&p->mutex);
      break;
    }
  }
}

/* --- Bit-exact NEON Group-64 `q8 <-> q4` Sparse MQA KV page conversion --- */

static inline uint16_t ttdd_kv_load_bf16_le(const uint8_t *p) {
  return (uint16_t)((uint16_t)p[0] | (uint16_t)((uint16_t)p[1] << 8));
}

static inline void ttdd_kv_store_bf16_le(uint8_t *p, uint16_t v) {
  p[0] = (uint8_t)(v & 0xFFu);
  p[1] = (uint8_t)((v >> 8) & 0xFFu);
}

static inline float ttdd_kv_bf16_to_f32(uint16_t bits) {
  uint32_t u = ((uint32_t)bits) << 16;
  float f;
  memcpy(&f, &u, sizeof(f));
  return f;
}

static inline uint16_t ttdd_kv_f32_to_bf16(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  uint32_t rounding = ((bits >> 16) & 1u) + 0x7FFFu;
  return (uint16_t)((bits + rounding) >> 16);
}

#if !defined(__aarch64__)
static inline uint8_t ttdd_kv_affine_quant_scalar(float value, float bias, float inv_scale, float scale, int max_val) {
  if (!isfinite(value) || !isfinite(bias) || !isfinite(scale) || !(scale > 0.0f)) return 0u;
  float scaled = (value - bias) * inv_scale;
  if (!isfinite(scaled)) return 0u;
  float r = roundf(scaled);
  if (r < 0.0f) r = 0.0f;
  float mf = (float)max_val;
  if (r > mf) r = mf;
  return (uint8_t)((int)r);
}
#endif

#if defined(__aarch64__)
static inline float32x4_t ttdd_kv_round_bf16_vec(float32x4_t x) {
  const uint32x4_t vround = vdupq_n_u32(0x7FFFu);
  const uint32x4_t vone = vdupq_n_u32(1u);
  const uint32x4_t vhi = vdupq_n_u32(0xFFFF0000u);
  const uint32x4_t bits = vreinterpretq_u32_f32(x);
  const uint32x4_t lsb = vandq_u32(vshrq_n_u32(bits, 16), vone);
  const uint32x4_t rnd = vandq_u32(vaddq_u32(vaddq_u32(bits, vround), lsb), vhi);
  return vreinterpretq_f32_u32(rnd);
}

/* Matches `roundf(scaled)` clamped to `[0, max_f]` for finite `scaled`:
 * `vrndaf_f32` (`vrndaq_f32`) is IEEE round-half-away-from-zero, identical to C `roundf` / Swift `.rounded()`. */
static inline uint32x4_t ttdd_kv_quant_vec4(float32x4_t val, float32x4_t vbias, float32x4_t vinv, float max_f) {
  const float32x4_t vzero = vdupq_n_f32(0.0f);
  const float32x4_t vmax = vdupq_n_f32(max_f);
  float32x4_t scaled = vmulq_f32(vsubq_f32(val, vbias), vinv);
  /* Guard against +/-Inf when `inv` overflows (very small positive scale): */
  const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000u);
  const uint32x4_t is_nonfinite = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(scaled), exp_mask), exp_mask);
  float32x4_t r = vrndaq_f32(scaled);
  /* `vmaxnmq_f32` / `vminnmq_f32` cleanly clamp `[0, max_f]` */
  r = vmaxq_f32(vzero, vminq_f32(vmax, r));
  uint32x4_t q = vcvtq_u32_f32(r);
  return vbicq_u32(q, is_nonfinite);
}
#endif

void ttdd_kv_pack_q8_to_q4_groups(const uint8_t *src_q8, uint8_t *dst_q4, int groups) {
  if (src_q8 == NULL || dst_q4 == NULL || groups <= 0) return;
  for (int g = 0; g < groups; ++g) {
    const uint8_t *s_grp = src_q8 + (size_t)g * 68u;
    uint8_t *d_grp = dst_q4 + (size_t)g * 36u;
    const float scale8 = ttdd_kv_bf16_to_f32(ttdd_kv_load_bf16_le(s_grp + 64));
    const float bias8 = ttdd_kv_bf16_to_f32(ttdd_kv_load_bf16_le(s_grp + 66));
    if (!isfinite(scale8) || !isfinite(bias8)) {
      memset(d_grp, 0, 36);
      continue;
    }
#if defined(__aarch64__)
    float vals[64];
    const float32x4_t vscale8 = vdupq_n_f32(scale8);
    const float32x4_t vbias8 = vdupq_n_f32(bias8);
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t any_bad = vdupq_n_u32(0u);
    float32x4_t vmin0 = vdupq_n_f32(FLT_MAX);
    float32x4_t vmax0 = vdupq_n_f32(-FLT_MAX);
    for (int base = 0; base < 64; base += 16) {
      const uint8x16_t raw = vld1q_u8(s_grp + base);
      const uint16x8_t lo16 = vmovl_u8(vget_low_u8(raw));
      const uint16x8_t hi16 = vmovl_u8(vget_high_u8(raw));
      const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
      const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
      const float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
      const float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
      /* Exact non-FMA `Float(code) * scale8 + bias8` + BF16 round-to-nearest-even to match Swift `dequantizeValue` bit-for-bit! */
      const float32x4_t v0 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c0, vscale8), vbias8));
      const float32x4_t v1 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c1, vscale8), vbias8));
      const float32x4_t v2 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c2, vscale8), vbias8));
      const float32x4_t v3 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c3, vscale8), vbias8));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), vexp_mask), vexp_mask));
      vmin0 = vminq_f32(vmin0, vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)));
      vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
      vst1q_f32(vals + base + 0, v0);
      vst1q_f32(vals + base + 4, v1);
      vst1q_f32(vals + base + 8, v2);
      vst1q_f32(vals + base + 12, v3);
    }
    if (vmaxvq_u32(any_bad) != 0u) {
      memset(d_grp, 0, 36);
      continue;
    }
    const float minimum = vminvq_f32(vmin0);
    const float maximum = vmaxvq_f32(vmax0);
    const uint16_t bias4 = ttdd_kv_f32_to_bf16(minimum);
    const float bias4_f = ttdd_kv_bf16_to_f32(bias4);
    uint16_t scale4 = (maximum > bias4_f) ? ttdd_kv_f32_to_bf16((maximum - bias4_f) / 15.0f) : 0u;
    float scale4_f = ttdd_kv_bf16_to_f32(scale4);
    if (!isfinite(scale4_f)) {
      scale4 = 0u;
      scale4_f = 0.0f;
    }
    if (!isfinite(bias4_f) || !(scale4_f > 0.0f)) {
      memset(d_grp, 0, 32);
    } else {
      const float inv4 = 1.0f / scale4_f;
      const float32x4_t vbias4 = vdupq_n_f32(bias4_f);
      const float32x4_t vinv4 = vdupq_n_f32(inv4);
      for (int base = 0; base < 64; base += 16) {
        const uint32x4_t q0 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 0), vbias4, vinv4, 15.0f);
        const uint32x4_t q1 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 4), vbias4, vinv4, 15.0f);
        const uint32x4_t q2 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 8), vbias4, vinv4, 15.0f);
        const uint32x4_t q3 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 12), vbias4, vinv4, 15.0f);
        const uint16x8_t q01 = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
        const uint16x8_t q23 = vcombine_u16(vmovn_u32(q2), vmovn_u32(q3));
        const uint8x16_t qb = vcombine_u8(vmovn_u16(q01), vmovn_u16(q23));
        const uint8x8x2_t uz = vuzp_u8(vget_low_u8(qb), vget_high_u8(qb));
        const uint8x8_t packed = vorr_u8(uz.val[0], vshl_n_u8(uz.val[1], 4));
        vst1_u8(d_grp + (base >> 1), packed);
      }
    }
    ttdd_kv_store_bf16_le(d_grp + 32, scale4);
    ttdd_kv_store_bf16_le(d_grp + 34, bias4);
#else
    float vals[64];
    float minimum = FLT_MAX;
    float maximum = -FLT_MAX;
    int valid = 1;
    for (int i = 0; i < 64; ++i) {
      float v = ttdd_kv_bf16_to_f32(ttdd_kv_f32_to_bf16((float)s_grp[i] * scale8 + bias8));
      if (!isfinite(v)) { valid = 0; break; }
      vals[i] = v;
      if (v < minimum) minimum = v;
      if (v > maximum) maximum = v;
    }
    if (!valid) { memset(d_grp, 0, 36); continue; }
    uint16_t bias4 = ttdd_kv_f32_to_bf16(minimum);
    float bias4_f = ttdd_kv_bf16_to_f32(bias4);
    uint16_t scale4 = (maximum > bias4_f) ? ttdd_kv_f32_to_bf16((maximum - bias4_f) / 15.0f) : 0u;
    float scale4_f = ttdd_kv_bf16_to_f32(scale4);
    if (!isfinite(scale4_f)) { scale4 = 0u; scale4_f = 0.0f; }
    float inv4 = scale4_f > 0.0f ? (1.0f / scale4_f) : 0.0f;
    for (int p = 0; p < 32; ++p) {
      uint8_t q0 = ttdd_kv_affine_quant_scalar(vals[p * 2], bias4_f, inv4, scale4_f, 15);
      uint8_t q1 = ttdd_kv_affine_quant_scalar(vals[p * 2 + 1], bias4_f, inv4, scale4_f, 15);
      d_grp[p] = (uint8_t)(q0 | (q1 << 4));
    }
    ttdd_kv_store_bf16_le(d_grp + 32, scale4);
    ttdd_kv_store_bf16_le(d_grp + 34, bias4);
#endif
  }
}

void ttdd_kv_unpack_q4_to_q8_groups(const uint8_t *src_q4, uint8_t *dst_q8, int groups) {
  if (src_q4 == NULL || dst_q8 == NULL || groups <= 0) return;
  for (int g = 0; g < groups; ++g) {
    const uint8_t *s_grp = src_q4 + (size_t)g * 36u;
    uint8_t *d_grp = dst_q8 + (size_t)g * 68u;
    const float scale4 = ttdd_kv_bf16_to_f32(ttdd_kv_load_bf16_le(s_grp + 32));
    const float bias4 = ttdd_kv_bf16_to_f32(ttdd_kv_load_bf16_le(s_grp + 34));
    if (!isfinite(scale4) || !isfinite(bias4)) {
      memset(d_grp, 0, 68);
      continue;
    }
#if defined(__aarch64__)
    float vals[64];
    const float32x4_t vscale4 = vdupq_n_f32(scale4);
    const float32x4_t vbias4 = vdupq_n_f32(bias4);
    const uint8x8_t vmask0f = vdup_n_u8(0x0Fu);
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    uint32x4_t any_bad = vdupq_n_u32(0u);
    float32x4_t vmin0 = vdupq_n_f32(FLT_MAX);
    float32x4_t vmax0 = vdupq_n_f32(-FLT_MAX);
    for (int pair_base = 0; pair_base < 32; pair_base += 8) {
      const uint8x8_t pk = vld1_u8(s_grp + pair_base);
      const uint8x8_t lo_nib = vand_u8(pk, vmask0f);
      const uint8x8_t hi_nib = vshr_n_u8(pk, 4);
      const uint8x8x2_t zp = vzip_u8(lo_nib, hi_nib);
      const uint8x16_t nib16 = vcombine_u8(zp.val[0], zp.val[1]);
      const uint16x8_t lo16 = vmovl_u8(vget_low_u8(nib16));
      const uint16x8_t hi16 = vmovl_u8(vget_high_u8(nib16));
      const float32x4_t c0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(lo16)));
      const float32x4_t c1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(lo16)));
      const float32x4_t c2 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(hi16)));
      const float32x4_t c3 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(hi16)));
      const float32x4_t v0 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c0, vscale4), vbias4));
      const float32x4_t v1 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c1, vscale4), vbias4));
      const float32x4_t v2 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c2, vscale4), vbias4));
      const float32x4_t v3 = ttdd_kv_round_bf16_vec(vaddq_f32(vmulq_f32(c3, vscale4), vbias4));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), vexp_mask), vexp_mask));
      any_bad = vorrq_u32(any_bad, vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), vexp_mask), vexp_mask));
      vmin0 = vminq_f32(vmin0, vminq_f32(vminq_f32(v0, v1), vminq_f32(v2, v3)));
      vmax0 = vmaxq_f32(vmax0, vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
      const int base = pair_base * 2;
      vst1q_f32(vals + base + 0, v0);
      vst1q_f32(vals + base + 4, v1);
      vst1q_f32(vals + base + 8, v2);
      vst1q_f32(vals + base + 12, v3);
    }
    if (vmaxvq_u32(any_bad) != 0u) {
      memset(d_grp, 0, 68);
      continue;
    }
    const float minimum = vminvq_f32(vmin0);
    const float maximum = vmaxvq_f32(vmax0);
    const uint16_t bias8 = ttdd_kv_f32_to_bf16(minimum);
    const float bias8_f = ttdd_kv_bf16_to_f32(bias8);
    uint16_t scale8 = (maximum > bias8_f) ? ttdd_kv_f32_to_bf16((maximum - bias8_f) / 255.0f) : 0u;
    float scale8_f = ttdd_kv_bf16_to_f32(scale8);
    if (!isfinite(scale8_f)) {
      scale8 = 0u;
      scale8_f = 0.0f;
    }
    if (!isfinite(bias8_f) || !(scale8_f > 0.0f)) {
      memset(d_grp, 0, 64);
    } else {
      const float inv8 = 1.0f / scale8_f;
      const float32x4_t vbias8 = vdupq_n_f32(bias8_f);
      const float32x4_t vinv8 = vdupq_n_f32(inv8);
      for (int base = 0; base < 64; base += 16) {
        const uint32x4_t q0 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 0), vbias8, vinv8, 255.0f);
        const uint32x4_t q1 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 4), vbias8, vinv8, 255.0f);
        const uint32x4_t q2 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 8), vbias8, vinv8, 255.0f);
        const uint32x4_t q3 = ttdd_kv_quant_vec4(vld1q_f32(vals + base + 12), vbias8, vinv8, 255.0f);
        const uint16x8_t q01 = vcombine_u16(vmovn_u32(q0), vmovn_u32(q1));
        const uint16x8_t q23 = vcombine_u16(vmovn_u32(q2), vmovn_u32(q3));
        const uint8x16_t qb = vcombine_u8(vmovn_u16(q01), vmovn_u16(q23));
        vst1q_u8(d_grp + base, qb);
      }
    }
    ttdd_kv_store_bf16_le(d_grp + 64, scale8);
    ttdd_kv_store_bf16_le(d_grp + 66, bias8);
#else
    float vals[64];
    float minimum = FLT_MAX;
    float maximum = -FLT_MAX;
    int valid = 1;
    for (int p = 0; p < 32; ++p) {
      uint8_t pk = s_grp[p];
      float v0 = ttdd_kv_bf16_to_f32(ttdd_kv_f32_to_bf16((float)(pk & 0x0Fu) * scale4 + bias4));
      float v1 = ttdd_kv_bf16_to_f32(ttdd_kv_f32_to_bf16((float)(pk >> 4) * scale4 + bias4));
      if (!isfinite(v0) || !isfinite(v1)) { valid = 0; break; }
      vals[p * 2] = v0;
      vals[p * 2 + 1] = v1;
      if (v0 < minimum) minimum = v0;
      if (v1 < minimum) minimum = v1;
      if (v0 > maximum) maximum = v0;
      if (v1 > maximum) maximum = v1;
    }
    if (!valid) { memset(d_grp, 0, 68); continue; }
    uint16_t bias8 = ttdd_kv_f32_to_bf16(minimum);
    float bias8_f = ttdd_kv_bf16_to_f32(bias8);
    uint16_t scale8 = (maximum > bias8_f) ? ttdd_kv_f32_to_bf16((maximum - bias8_f) / 255.0f) : 0u;
    float scale8_f = ttdd_kv_bf16_to_f32(scale8);
    if (!isfinite(scale8_f)) { scale8 = 0u; scale8_f = 0.0f; }
    float inv8 = scale8_f > 0.0f ? (1.0f / scale8_f) : 0.0f;
    for (int i = 0; i < 64; ++i) {
      d_grp[i] = ttdd_kv_affine_quant_scalar(vals[i], bias8_f, inv8, scale8_f, 255);
    }
    ttdd_kv_store_bf16_le(d_grp + 64, scale8);
    ttdd_kv_store_bf16_le(d_grp + 66, bias8);
#endif
  }
}

float ttdd_dsa_sum_layer_page_max(const float *scores_base, int num_layers,
                                  int clamped_tokens, int tok_start, int tok_end) {
  if (scores_base == NULL || num_layers <= 0 || clamped_tokens <= 0 ||
      tok_start < 0 || tok_end <= tok_start || tok_end > clamped_tokens) {
    return 0.0f;
  }
  float sum_layer_max = 0.0f;
  for (int sp = 0; sp < num_layers; ++sp) {
    const float *lptr = scores_base + (size_t)sp * (size_t)clamped_tokens;
    float best = -INFINITY;
    int t = tok_start;
#if defined(__aarch64__)
    const uint32x4_t vexp_mask = vdupq_n_u32(0x7F800000u);
    const float32x4_t vneg_inf = vdupq_n_f32(-INFINITY);
    float32x4_t vbest = vneg_inf;
    for (; t + 16 <= tok_end; t += 16) {
      float32x4_t v0 = vld1q_f32(lptr + t + 0);
      float32x4_t v1 = vld1q_f32(lptr + t + 4);
      float32x4_t v2 = vld1q_f32(lptr + t + 8);
      float32x4_t v3 = vld1q_f32(lptr + t + 12);
      const uint32x4_t bad0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), vexp_mask), vexp_mask);
      const uint32x4_t bad1 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v1), vexp_mask), vexp_mask);
      const uint32x4_t bad2 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v2), vexp_mask), vexp_mask);
      const uint32x4_t bad3 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v3), vexp_mask), vexp_mask);
      v0 = vbslq_f32(bad0, vneg_inf, v0);
      v1 = vbslq_f32(bad1, vneg_inf, v1);
      v2 = vbslq_f32(bad2, vneg_inf, v2);
      v3 = vbslq_f32(bad3, vneg_inf, v3);
      vbest = vmaxq_f32(vbest, vmaxq_f32(vmaxq_f32(v0, v1), vmaxq_f32(v2, v3)));
    }
    for (; t + 4 <= tok_end; t += 4) {
      float32x4_t v0 = vld1q_f32(lptr + t);
      const uint32x4_t bad0 = vceqq_u32(vandq_u32(vreinterpretq_u32_f32(v0), vexp_mask), vexp_mask);
      v0 = vbslq_f32(bad0, vneg_inf, v0);
      vbest = vmaxq_f32(vbest, v0);
    }
    best = vmaxvq_f32(vbest);
#endif
    for (; t < tok_end; ++t) {
      const float s = lptr[t];
      if (isfinite(s) && s > best) best = s;
    }
    if (isfinite(best)) sum_layer_max += best;
  }
  return sum_layer_max;
}

int32_t ttdd_router_union_bitset512(const int32_t *expert_ids, int32_t count,
                                    int32_t *unique_sorted_out) {
  if (unique_sorted_out == NULL || count <= 0 || expert_ids == NULL) {
    return 0;
  }
  uint64_t bits[8] = {0u, 0u, 0u, 0u, 0u, 0u, 0u, 0u};
  for (int32_t i = 0; i < count; ++i) {
    const int32_t id = expert_ids[i];
    if (id >= 0 && id < 512) {
      const uint32_t uid = (uint32_t)id;
      bits[uid >> 6u] |= ((uint64_t)1u << (uid & 63u));
    }
  }
  int32_t out_count = 0;
  for (uint32_t w = 0u; w < 8u; ++w) {
    uint64_t word = bits[w];
    const int32_t base = (int32_t)(w << 6u);
    while (word != 0u) {
      const int32_t bit = (int32_t)__builtin_ctzll(word);
      unique_sorted_out[out_count] = base + bit;
      out_count += 1;
      word &= (word - 1u);
    }
  }
  return out_count;
}

int32_t ttdd_nano_router_route512(const float *logits, const float *biases,
                                  int32_t top_k_limit, float cumulative_mass_cap,
                                  int32_t *out_ids, float *out_weights) {
  if (logits == NULL || biases == NULL || out_ids == NULL || out_weights == NULL) {
    return 0;
  }
  float scores[512];
  float keys[512];
  for (int32_t e = 0; e < 512; ++e) {
    const float s = 1.0f / (1.0f + expf(-logits[e]));
    scores[e] = s;
    float k = s + biases[e];
    if (isnan(k)) k = INFINITY;
    keys[e] = k;
  }
  int32_t full_ids[10];
  float full_weights[10];
  float sum = 0.0f;
  for (int32_t k = 0; k < 10; ++k) {
    int32_t best_idx = -1;
    float best_key = -INFINITY;
    for (int32_t e = 0; e < 512; ++e) {
      const float kv = keys[e];
      if (best_idx < 0 || kv > best_key || (kv == best_key && e < best_idx)) {
        best_idx = e;
        best_key = kv;
      }
    }
    if (best_idx < 0) return 0;
    full_ids[k] = best_idx;
    const float rw = scores[best_idx];
    full_weights[k] = rw;
    sum += rw;
    keys[best_idx] = -INFINITY;
  }
  const float routed_scale = 3.16f;
  for (int32_t k = 0; k < 10; ++k) {
    full_weights[k] = (full_weights[k] / sum) * routed_scale;
  }
  int32_t cap_k = top_k_limit;
  if (cap_k < 1) cap_k = 1;
  if (cap_k > 10) cap_k = 10;
  if (cap_k >= 10 && cumulative_mass_cap >= 0.9999f) {
    for (int32_t k = 0; k < 10; ++k) {
      out_ids[k] = full_ids[k];
      out_weights[k] = full_weights[k];
    }
    return 10;
  }
  float full_total = 0.0f;
  for (int32_t k = 0; k < 10; ++k) {
    full_total += full_weights[k];
  }
  int32_t kept_count = 1;
  if (cap_k > 1 && full_total > 0.0f) {
    float acc = full_weights[0];
    while (kept_count < cap_k && (acc / full_total) < cumulative_mass_cap) {
      acc += full_weights[kept_count];
      kept_count += 1;
    }
  }
  float sub_sum = 0.0f;
  for (int32_t k = 0; k < kept_count; ++k) {
    out_ids[k] = full_ids[k];
    out_weights[k] = full_weights[k];
    sub_sum += full_weights[k];
  }
  if (sub_sum > 0.0f) {
    const float scale = routed_scale / sub_sum;
    for (int32_t k = 0; k < kept_count; ++k) {
      out_weights[k] *= scale;
    }
  }
  return kept_count;
}

int32_t ttdd_nano_router_top_candidates512(const float *logits, const float *biases,
                                           int32_t count, int32_t *out_ids) {
  if (logits == NULL || biases == NULL || out_ids == NULL || count <= 0) {
    return 0;
  }
  const int32_t target = count > 512 ? 512 : count;
  float keys[512];
  for (int32_t e = 0; e < 512; ++e) {
    const float s = 1.0f / (1.0f + expf(-logits[e]));
    float k = s + biases[e];
    if (isnan(k)) k = INFINITY;
    keys[e] = k;
  }
  for (int32_t k = 0; k < target; ++k) {
    int32_t best_idx = 0;
    float best_key = keys[0];
    for (int32_t e = 1; e < 512; ++e) {
      const float v = keys[e];
      if (v > best_key) {
        best_idx = e;
        best_key = v;
      }
    }
    out_ids[k] = best_idx;
    keys[best_idx] = -INFINITY;
  }
  return target;
}

void ttdd_nano_wide_mix_f32(const uint16_t *wide_bf16,
                            const uint16_t *read_logit_bf16,
                            float *out_f32) {
  if (wide_bf16 == NULL || read_logit_bf16 == NULL || out_f32 == NULL) {
    return;
  }
  const float l0 = ttdd_bf16_to_f32(read_logit_bf16[0]);
  const float l1 = ttdd_bf16_to_f32(read_logit_bf16[1]);
  const float l2 = ttdd_bf16_to_f32(read_logit_bf16[2]);
  const float f0 = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(1.0f / (1.0f + expf(-l0))));
  const float f1 = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(1.0f / (1.0f + expf(-l1))));
  const float f2 = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(1.0f / (1.0f + expf(-l2))));
  const uint16_t *s0 = wide_bf16;
  const uint16_t *s1 = wide_bf16 + 3072u;
  const uint16_t *s2 = wide_bf16 + 6144u;
#if defined(__aarch64__)
  const float32x4_t vf0 = vdupq_n_f32(f0);
  const float32x4_t vf1 = vdupq_n_f32(f1);
  const float32x4_t vf2 = vdupq_n_f32(f2);
  const uint32x4_t vmask_exp = vdupq_n_u32(0x7FFFFFFFu);
  const uint32x4_t vinf_bits = vdupq_n_u32(0x7F800000u);
  for (int c = 0; c < 3072; c += 8) {
    const uint16x8_t h0 = vld1q_u16(s0 + c);
    const uint16x8_t h1 = vld1q_u16(s1 + c);
    const uint16x8_t h2 = vld1q_u16(s2 + c);
    const float32x4_t a0 = ttdd_bf16x4_to_f32(vget_low_u16(h0));
    const float32x4_t a1 = ttdd_bf16x4_to_f32(vget_high_u16(h0));
    const float32x4_t b0 = ttdd_bf16x4_to_f32(vget_low_u16(h1));
    const float32x4_t b1 = ttdd_bf16x4_to_f32(vget_high_u16(h1));
    const float32x4_t d0 = ttdd_bf16x4_to_f32(vget_low_u16(h2));
    const float32x4_t d1 = ttdd_bf16x4_to_f32(vget_high_u16(h2));
    const float32x4_t m0 = vaddq_f32(vaddq_f32(vmulq_f32(vf0, a0), vmulq_f32(vf1, b0)), vmulq_f32(vf2, d0));
    const float32x4_t m1 = vaddq_f32(vaddq_f32(vmulq_f32(vf0, a1), vmulq_f32(vf1, b1)), vmulq_f32(vf2, d1));
    const uint32x4_t nan0 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(m0), vmask_exp), vinf_bits);
    const uint32x4_t nan1 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(m1), vmask_exp), vinf_bits);
    const uint32x4_t qnan0 = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(m0), vdupq_n_u32(0xFFFF0000u)), vdupq_n_u32(0x00400000u));
    const uint32x4_t qnan1 = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(m1), vdupq_n_u32(0xFFFF0000u)), vdupq_n_u32(0x00400000u));
    vst1q_f32(out_f32 + c, vreinterpretq_f32_u32(vbslq_u32(nan0, qnan0, ttdd_f32x4_to_bf16_shifted(m0))));
    vst1q_f32(out_f32 + c + 4, vreinterpretq_f32_u32(vbslq_u32(nan1, qnan1, ttdd_f32x4_to_bf16_shifted(m1))));
  }
#else
  for (int c = 0; c < 3072; ++c) {
    float mix = f0 * ttdd_bf16_to_f32(s0[c]);
    mix += f1 * ttdd_bf16_to_f32(s1[c]);
    mix += f2 * ttdd_bf16_to_f32(s2[c]);
    out_f32[c] = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(mix));
  }
#endif
}

void ttdd_nano_rmsnorm_scale_bf16_inplace(float *inout_f32,
                                          const uint16_t *norm_weight_bf16,
                                          float inv_rms) {
  if (inout_f32 == NULL || norm_weight_bf16 == NULL) {
    return;
  }
#if defined(__aarch64__)
  const float32x4_t vinv = vdupq_n_f32(inv_rms);
  const uint32x4_t vmask_exp = vdupq_n_u32(0x7FFFFFFFu);
  const uint32x4_t vinf_bits = vdupq_n_u32(0x7F800000u);
  for (int c = 0; c < 3072; c += 8) {
    const uint16x8_t hw = vld1q_u16(norm_weight_bf16 + c);
    const float32x4_t w0 = ttdd_bf16x4_to_f32(vget_low_u16(hw));
    const float32x4_t w1 = ttdd_bf16x4_to_f32(vget_high_u16(hw));
    const float32x4_t x0 = vld1q_f32(inout_f32 + c);
    const float32x4_t x1 = vld1q_f32(inout_f32 + c + 4);
    const float32x4_t y0 = vmulq_f32(vmulq_f32(x0, vinv), w0);
    const float32x4_t y1 = vmulq_f32(vmulq_f32(x1, vinv), w1);
    const uint32x4_t nan0 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(y0), vmask_exp), vinf_bits);
    const uint32x4_t nan1 = vcgtq_u32(vandq_u32(vreinterpretq_u32_f32(y1), vmask_exp), vinf_bits);
    const uint32x4_t qnan0 = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(y0), vdupq_n_u32(0xFFFF0000u)), vdupq_n_u32(0x00400000u));
    const uint32x4_t qnan1 = vorrq_u32(vandq_u32(vreinterpretq_u32_f32(y1), vdupq_n_u32(0xFFFF0000u)), vdupq_n_u32(0x00400000u));
    vst1q_f32(inout_f32 + c, vreinterpretq_f32_u32(vbslq_u32(nan0, qnan0, ttdd_f32x4_to_bf16_shifted(y0))));
    vst1q_f32(inout_f32 + c + 4, vreinterpretq_f32_u32(vbslq_u32(nan1, qnan1, ttdd_f32x4_to_bf16_shifted(y1))));
  }
#else
  for (int c = 0; c < 3072; ++c) {
    const float w = ttdd_bf16_to_f32(norm_weight_bf16[c]);
    inout_f32[c] = ttdd_bf16_to_f32(ttdd_f32_to_bf16_rne(inout_f32[c] * inv_rms * w));
  }
#endif
}

void ttdd_nano_wide_read_norm_f32(const uint16_t *wide_bf16,
                                  const uint16_t *read_logit_bf16,
                                  const uint16_t *norm_weight_bf16,
                                  float eps, float *out_f32) {
  if (wide_bf16 == NULL || read_logit_bf16 == NULL ||
      norm_weight_bf16 == NULL || out_f32 == NULL) {
    return;
  }
  ttdd_nano_wide_mix_f32(wide_bf16, read_logit_bf16, out_f32);
  float sum_sq = 0.0f;
#if defined(__aarch64__)
  float32x4_t vsum0 = vdupq_n_f32(0.0f);
  float32x4_t vsum1 = vdupq_n_f32(0.0f);
  for (int c = 0; c < 3072; c += 8) {
    const float32x4_t r0 = vld1q_f32(out_f32 + c);
    const float32x4_t r1 = vld1q_f32(out_f32 + c + 4);
    vsum0 = vaddq_f32(vsum0, vmulq_f32(r0, r0));
    vsum1 = vaddq_f32(vsum1, vmulq_f32(r1, r1));
  }
  sum_sq = vaddvq_f32(vaddq_f32(vsum0, vsum1));
#else
  for (int c = 0; c < 3072; ++c) {
    sum_sq += out_f32[c] * out_f32[c];
  }
#endif
  const float inv = 1.0f / sqrtf(sum_sq / 3072.0f + eps);
  ttdd_nano_rmsnorm_scale_bf16_inplace(out_f32, norm_weight_bf16, inv);
}

void ttdd_nano_bf16_gate512_f32(const uint16_t *gate_bf16,
                                const float *x_f32,
                                float *out_logits) {
  if (gate_bf16 == NULL || x_f32 == NULL || out_logits == NULL) {
    return;
  }
#if defined(__aarch64__)
  for (int row = 0; row < 512; ++row) {
    const uint16_t *wrow = gate_bf16 + (size_t)row * 3072u;
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    for (int c = 0; c < 3072; c += 8) {
      const uint16x8_t hw = vld1q_u16(wrow + c);
      const float32x4_t w0 = ttdd_bf16x4_to_f32(vget_low_u16(hw));
      const float32x4_t w1 = ttdd_bf16x4_to_f32(vget_high_u16(hw));
      acc0 = vfmaq_f32(acc0, w0, vld1q_f32(x_f32 + c));
      acc1 = vfmaq_f32(acc1, w1, vld1q_f32(x_f32 + c + 4));
    }
    const float32x4_t sum4 = vaddq_f32(acc0, acc1);
    float lanes[4];
    vst1q_f32(lanes, sum4);
    out_logits[row] = (lanes[0] + lanes[1]) + (lanes[2] + lanes[3]);
  }
#else
  for (int row = 0; row < 512; ++row) {
    const uint16_t *wrow = gate_bf16 + (size_t)row * 3072u;
    float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    for (int c = 0; c < 3072; c += 4) {
      s0 = fmaf(ttdd_bf16_to_f32(wrow[c + 0]), x_f32[c + 0], s0);
      s1 = fmaf(ttdd_bf16_to_f32(wrow[c + 1]), x_f32[c + 1], s1);
      s2 = fmaf(ttdd_bf16_to_f32(wrow[c + 2]), x_f32[c + 2], s2);
      s3 = fmaf(ttdd_bf16_to_f32(wrow[c + 3]), x_f32[c + 3], s3);
    }
    out_logits[row] = (s0 + s1) + (s2 + s3);
  }
#endif
}
