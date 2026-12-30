#ifndef TTDDMemoryBandwidth_h
#define TTDDMemoryBandwidth_h

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TTDDBandwidthSampler TTDDBandwidthSampler;

/// Creates a sampler for aggregate UMA DCS read+write bandwidth (AMC Stats).
/// Returns NULL if IOReport is unavailable.
TTDDBandwidthSampler *ttdd_bandwidth_sampler_create(void);

/// Samples bandwidth since the previous call. Returns GB/s (10^9 bytes/s),
/// or a negative value if the counters are unavailable.
double ttdd_bandwidth_sampler_sample_gb_s(TTDDBandwidthSampler *sampler);

void ttdd_bandwidth_sampler_destroy(TTDDBandwidthSampler *sampler);

/// Quantizes `rows x cols` (`cols % 16 == 0`) BF16 rows into per-row-scaled INT8 for `V2-M3.2` lookahead.
void ttdd_v2_quantize_bf16_to_q8_rows(
    const uint16_t *src_bf16,
    int32_t rows,
    int32_t cols,
    int8_t *dst_i8,
    float *dst_scale
);

/// Hardware ARMv8.4 `SDOT` (`vdotq_s32`) `[spine_rows, 3072] x [512, 3072]^T + bias` lookahead projector (`<= 50 us/layer`).
void ttdd_v2_project_q8_gate_sdot(
    const int8_t *gate_i8,
    const float *gate_scale,
    const float *bias_f32,
    const uint16_t *x_bf16,
    int32_t spine_rows,
    int8_t *x_i8_scratch,
    float *x_scale_scratch,
    float *out_f32
);

#ifdef __cplusplus
}
#endif

#endif
