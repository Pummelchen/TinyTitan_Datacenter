#include <stdint.h>
#include <math.h>
#include <string.h>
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
