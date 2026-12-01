/* High-throughput Thunderbolt 4 (TB4) UDP bulk transport with XOR FEC,
 * selective ARQ, hardware CRC32C, and end-to-end SHA-256 verification.
 */

#ifndef WEBTRANSPORT_TB4_BULK_H
#define WEBTRANSPORT_TB4_BULK_H

#include <stddef.h>
#include <stdint.h>

#include "webtransport/status.h"

#ifdef __cplusplus
extern "C" {
#endif

#define WT_TB4_DEFAULT_CHUNK_SIZE 8832U
#define WT_TB4_DEFAULT_FEC_K 16U
#define WT_TB4_DEFAULT_LANES 4U
#define WT_TB4_MAX_LANES 8U

typedef struct wt_tb4_bulk_config {
  const char *bind_host;
  uint16_t port;
  const char *peer_host;
  uint16_t peer_port;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t lanes;
  uint32_t timeout_ms;
  const char *output_path;
} wt_tb4_bulk_config_t;

typedef struct wt_tb4_bulk_stats {
  uint64_t total_bytes;
  uint64_t elapsed_us;
  uint64_t fec_recovered;
  uint64_t retransmits;
  uint32_t packets_total;
  int sha256_ok;
} wt_tb4_bulk_stats_t;

wt_tb4_bulk_config_t wt_tb4_bulk_config_default(void);

/* Run a TB4 bulk server handling `max_transfers` (0 = unlimited) on bind_host:port. */
wt_status_t wt_tb4_bulk_server_run(const wt_tb4_bulk_config_t *config, uint32_t max_transfers,
                                   wt_tb4_bulk_stats_t *last_stats);

/* Send an in-memory buffer over TB4 with FEC + ARQ + SHA-256 verification. */
wt_status_t wt_tb4_bulk_send_buffer(const wt_tb4_bulk_config_t *config, const uint8_t *data,
                                    size_t length, wt_tb4_bulk_stats_t *out_stats);

/* Send a file (zero-copy mmap) over TB4 with FEC + ARQ + SHA-256 verification. */
wt_status_t wt_tb4_bulk_send_file(const wt_tb4_bulk_config_t *config, const char *file_path,
                                  wt_tb4_bulk_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* WEBTRANSPORT_TB4_BULK_H */
