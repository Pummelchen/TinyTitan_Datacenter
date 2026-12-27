#ifndef TTDD_TB4NET_MESSAGE_CHANNEL_H
#define TTDD_TB4NET_MESSAGE_CHANNEL_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wt_tb4_message_channel wt_tb4_message_channel_t;

typedef struct wt_tb4_message_channel_stats {
  uint64_t messages_sent;
  uint64_t messages_received;
  uint64_t retransmits;
  uint64_t fec_recovered;
  uint64_t duplicate_packets;
  uint64_t malformed_packets;
  uint64_t wrong_transfer_packets;
  uint64_t flow_control_waits;
  uint64_t window_credits;
  uint64_t last_fin_delay_us;
  uint64_t queue_high_watermark;
  uint32_t last_packets_total;
  int32_t last_sha256_ok;
} wt_tb4_message_channel_stats_t;

#define WT_TB4_FAULT_DROP_DATA 1
#define WT_TB4_FAULT_DROP_PARITY 2
#define WT_TB4_FAULT_HOLD_DATA 3
#define WT_TB4_FAULT_DUPLICATE_DATA 4
#define WT_TB4_FAULT_WRONG_TRANSFER_DATA 5
#define WT_TB4_FAULT_CORRUPT_DATA 6
#define WT_TB4_FAULT_TRUNCATE_DATA 7
#define WT_TB4_FAULT_SEND_ERROR 8
#define WT_TB4_FAULT_SEND_ERROR_PERSISTENT 9
#define WT_TB4_FAULT_DROP_FIN 10
#define WT_TB4_FAULT_DROP_NACK 11
#define WT_TB4_FAULT_DUPLICATE_NACK 12
#define WT_TB4_FAULT_DROP_READY 13
#define WT_TB4_FAULT_DROP_DONE 14
#define WT_TB4_FAULT_SEND_ERROR_REPLAY 16
#define WT_TB4_FAULT_DELAY_FIN 17
#define WT_TB4_FAULT_SEND_ERROR_FIN 18
#define WT_TB4_FAULT_DELAY_DONE 19

int32_t wt_tb4_message_channel_inline_transfer_is_next(uint32_t last_completed_id,
                                                       uint32_t candidate_id);

int32_t wt_tb4_message_channel_open(const char *local_host, uint16_t local_port,
                                    const char *peer_host, uint16_t peer_port, uint32_t chunk_size,
                                    uint32_t fec_k, uint32_t timeout_ms, uint32_t max_message_bytes,
                                    uint32_t max_queued_messages,
                                    wt_tb4_message_channel_t **out_channel);

int32_t wt_tb4_message_channel_open_l2(const char *local_ifname, const uint8_t local_mac[6],
                                       const uint8_t peer_mac[6], uint16_t local_port,
                                       uint16_t peer_port, uint32_t chunk_size, uint32_t fec_k,
                                       uint32_t timeout_ms, uint32_t max_message_bytes,
                                       uint32_t max_queued_messages,
                                       wt_tb4_message_channel_t **out_channel);

int32_t wt_tb4_discover_peers(const char *const *ifnames, uint32_t if_count, uint8_t local_rank,
                              uint8_t *peer_ranks, uint8_t *peer_macs, uint32_t timeout_ms);

int32_t wt_tb4_message_channel_send(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                    const uint8_t *data, size_t length);

int32_t wt_tb4_message_channel_send_parts(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                          const uint8_t *header_bytes, size_t header_length,
                                          const uint8_t *payload, size_t payload_length);

int32_t wt_tb4_message_channel_recv(wt_tb4_message_channel_t *channel, uint8_t *buffer,
                                    size_t capacity, size_t *out_length);

int32_t wt_tb4_message_channel_recv_parts(wt_tb4_message_channel_t *channel, uint8_t *out_header,
                                          size_t header_length, uint8_t *out_payload,
                                          size_t payload_capacity, size_t *out_payload_length);

/* A synchronous validator may inspect the borrowed header and actual payload length.
 * Return nonzero to accept. Do not retain the pointer or re-enter the channel.
 * Rejected messages are consumed without writing to the destination. */
typedef int32_t (*wt_tb4_header_validator_t)(void *context, const uint8_t *header,
                                             size_t payload_length);
int32_t wt_tb4_message_channel_recv_checked_parts(wt_tb4_message_channel_t *channel,
                                                  size_t header_length, uint8_t *payload,
                                                  size_t capacity,
                                                  wt_tb4_header_validator_t validate,
                                                  void *context);

int32_t wt_tb4_message_channel_is_l2_inline_capable(wt_tb4_message_channel_t *channel);

int32_t wt_tb4_message_channel_flush_inline(wt_tb4_message_channel_t *channel);

uint16_t wt_tb4_message_channel_local_port(const wt_tb4_message_channel_t *channel);
uint64_t wt_tb4_message_channel_bpf_spin_us(const wt_tb4_message_channel_t *channel);

int32_t wt_tb4_message_channel_inject_fault(wt_tb4_message_channel_t *channel, int32_t fault,
                                            uint32_t packet_index);

typedef struct wt_tb4_message_channel_diagnostics {
  int32_t terminal_status;
  int32_t terminal_errno;
  uint64_t timeout_poison_events;
  uint64_t io_poison_events;
  uint64_t protocol_poison_events;
  uint64_t overlapping_start_packets;
} wt_tb4_message_channel_diagnostics_t;

int32_t wt_tb4_message_channel_get_stats(wt_tb4_message_channel_t *channel,
                                         wt_tb4_message_channel_stats_t *out_stats);

/* Returns sticky terminal-poisoning state (e.g. WT_ERR_TIMEOUT after inline-TX
 * deadline expiry, fail-closed until reopen) and overlapping-START counters. */
int32_t wt_tb4_message_channel_get_diagnostics(wt_tb4_message_channel_t *channel,
                                               wt_tb4_message_channel_diagnostics_t *out_diag);

/* Calling thread's captured errno for the most recent WT_ERR_IO result. */
int32_t wt_tb4_message_channel_last_error(void);

const char *wt_tb4_message_channel_trace_kind(uint32_t flags);
int32_t wt_tb4_message_channel_trace_address_present(const char *host);

void wt_tb4_pin_current_thread_to_pcore(int32_t affinity_tag);

void wt_tb4_message_channel_close(wt_tb4_message_channel_t *channel);
void wt_tb4_message_channel_destroy(wt_tb4_message_channel_t *channel);

#ifdef __cplusplus
}
#endif

#endif
