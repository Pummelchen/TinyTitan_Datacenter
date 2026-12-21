#ifndef TTDDMemoryBandwidth_h
#define TTDDMemoryBandwidth_h

#include <stdbool.h>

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

#ifdef __cplusplus
}
#endif

#endif
