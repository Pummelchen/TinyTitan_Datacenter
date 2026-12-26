#ifndef TTDD_MONITOR_NATIVE_H
#define TTDD_MONITOR_NATIVE_H

#include <stdbool.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct TTDMonitorNativeSample {
    double pcpu_usage;
    double ecpu_usage;
    double pcpu_power_w;
    double ecpu_power_w;
    double gpu_power_w;
    double ane_power_w;
    double ane_utilization;
    double ane_bandwidth_gb_s;
    double soc_bandwidth_gb_s;
    double gpu_utilization;
    uint64_t ram_total;
    uint64_t ram_used;
    uint64_t swap_total;
    uint64_t swap_used;
    uint64_t disk_total_bytes;
    uint64_t disk_free_bytes;
    double tb4_rx_bytes_per_sec;
    double tb4_tx_bytes_per_sec;
    double en2_rx_bytes_per_sec;
    double en2_tx_bytes_per_sec;
    double en3_rx_bytes_per_sec;
    double en3_tx_bytes_per_sec;
    double ssd_read_bytes_per_sec;
    double ssd_write_bytes_per_sec;
    bool io_report_available;
    bool ane_utilization_available;
    bool ane_bandwidth_available;
    bool soc_bandwidth_available;
    bool gpu_available;
    bool memory_available;
    bool disk_available;
    bool network_available;
} TTDMonitorNativeSample;

void *ttdd_monitor_native_create(void);
void ttdd_monitor_native_destroy(void *sampler);
bool ttdd_monitor_native_sample(void *sampler, TTDMonitorNativeSample *sample);

#ifdef __cplusplus
}
#endif

#endif
