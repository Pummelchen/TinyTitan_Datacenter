#ifndef WEBTRANSPORT_TB4_BULK_SHIM_H
#define WEBTRANSPORT_TB4_BULK_SHIM_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wt_tb4_shim_stats {
  uint64_t total_bytes;
  uint64_t elapsed_us;
  uint64_t fec_recovered;
  uint64_t retransmits;
  uint32_t packets_total;
  int32_t sha256_ok;
} wt_tb4_shim_stats_t;

int32_t wt_tb4_shim_server_run(const char *bind_host, uint16_t port, const char *output_path,
                               uint32_t max_transfers, uint32_t timeout_ms,
                               wt_tb4_shim_stats_t *out_stats);

int32_t wt_tb4_shim_send_buffer(const char *peer_host, uint16_t peer_port, const char *bind_host,
                                uint32_t chunk_size, uint32_t fec_k, uint32_t lanes,
                                uint32_t timeout_ms, const uint8_t *data, size_t length,
                                wt_tb4_shim_stats_t *out_stats);

int32_t wt_tb4_shim_send_file(const char *peer_host, uint16_t peer_port, const char *bind_host,
                              uint32_t chunk_size, uint32_t fec_k, uint32_t lanes,
                              uint32_t timeout_ms, const char *file_path,
                              wt_tb4_shim_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* WEBTRANSPORT_TB4_BULK_SHIM_H */
