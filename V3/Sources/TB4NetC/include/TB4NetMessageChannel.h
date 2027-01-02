#ifndef TTDD_TB4NET_MESSAGE_CHANNEL_H
#define TTDD_TB4NET_MESSAGE_CHANNEL_H

#include <stddef.h>
#include <stdint.h>
#include <stdatomic.h>

#ifdef __cplusplus
extern "C" {
#endif

typedef struct wt_tb4_message_channel wt_tb4_message_channel_t;

/* V2 uses a two-link ring handle.  A single point-to-point channel cannot
 * implement a four-rank ring: each rank sends on its next link and receives
 * on its previous link.  The wrapper owns both channels after a successful
 * tb4_v2_ring_wrap call. */
typedef struct tb4_v2_ring tb4_msg_channel_t;

typedef struct tb4_v2_ring_stats {
  uint64_t allreduces;
  uint64_t broadcasts;
  uint64_t greedy_gathers;
  uint64_t protocol_errors;
} tb4_v2_ring_stats_t;

/* C99 fences and the ARM64 yield hint are kept here, not in Swift.  The
 * tb4_v2_* entry points are external wrappers so Swift can call them without
 * relying on clang's static-inline importer behavior. */
static inline void tb4_arm64_yield(void) {
#if defined(__aarch64__)
  __asm__ volatile("yield" ::: "memory");
#endif
}
static inline void tb4_fence_acquire(void) { atomic_thread_fence(memory_order_acquire); }
static inline void tb4_fence_release(void) { atomic_thread_fence(memory_order_release); }

void tb4_v2_arm64_yield(void);
void tb4_v2_fence_acquire(void);
void tb4_v2_fence_release(void);
uint32_t tb4_v2_flag_load_acquire(const uint32_t *ptr);
uint32_t tb4_v2_flag_load_relaxed(const uint32_t *ptr);
int32_t tb4_v2_wait_ring_publish(const uint32_t *src, uint32_t tag16, size_t count,
                                 uint32_t timeout_ms, uint32_t sleep_us);
int32_t tb4_v2_wait_ring_publish_pump(tb4_msg_channel_t *ring,
                                      const uint32_t *src, uint32_t tag16,
                                      size_t count, uint32_t timeout_ms,
                                      uint32_t sleep_us);
int32_t tb4_v2_try_ring_publish(const uint32_t *src, uint32_t tag16, size_t count);
void tb4_v2_flag_store_release(uint32_t *ptr, uint32_t value);
void tb4_v2_decode_ring_publish(const uint32_t *src, uint16_t *dst, size_t count);

/* Opens a V2 ring from two already-open raw-L2 channels.  `next` connects to
 * rank+1 and `previous` connects to rank-1 (mod 4).  No TCP/UDP/Unix socket
 * channel is accepted. */
int32_t tb4_v2_ring_wrap(wt_tb4_message_channel_t *next,
                         wt_tb4_message_channel_t *previous, uint8_t rank,
                         tb4_msg_channel_t **out_ring);
void tb4_v2_ring_destroy(tb4_msg_channel_t *ring);
void tb4_v2_ring_set_helper_pause(tb4_msg_channel_t *ring, int pause);
int32_t tb4_v2_ring_get_stats(tb4_msg_channel_t *ring,
                              tb4_v2_ring_stats_t *out_stats);

/* All ranks in a four-rank ring call these collectively with the same
 * step_seq.  Buffers contain native little-endian BF16 elements. */
int32_t tb4_v2_allreduce_bf16_chained(tb4_msg_channel_t *ch,
                                      uint16_t *inout_bf16, size_t count,
                                      uint32_t step_seq);
int32_t tb4_v2_allreduce_bf16_pair_chained(tb4_msg_channel_t *ch,
                                           uint16_t *inoutA, size_t countA,
                                           uint16_t *inoutB, size_t countB,
                                           uint32_t step_seq);
int32_t tb4_v2_allreduce_bf16_pipelined_submit(tb4_msg_channel_t *ch,
                                               uint16_t *inout_bf16,
                                               size_t count,
                                               uint32_t step_seq);
int32_t tb4_v2_allreduce_bf16_pipelined_finish(tb4_msg_channel_t *ch,
                                               uint16_t *inout_bf16,
                                               size_t count,
                                               uint32_t step_seq);
int32_t tb4_v2_broadcast_bf16(tb4_msg_channel_t *ch, uint16_t *inout_bf16,
                              size_t count, uint32_t step_seq,
                              uint8_t owner_rank);
/* 2-hop bidirectional full-duplex all-gather: `packets` holds
 * `4 * count_per_rank` UInt16 slots; on entry slot `rank` holds the local
 * packet, on exit every slot holds the packet of that rank.  All four ranks
 * call with the same `count_per_rank` and `step_seq`. */
int32_t tb4_v2_allgather_bf16(tb4_msg_channel_t *ch, uint16_t *packets,
                              size_t count_per_rank, uint32_t step_seq);
int32_t tb4_v2_greedy_argmax(tb4_msg_channel_t *ch, float local_max_logit,
                             uint32_t local_global_argmax, uint32_t step_seq,
                             float *out_max_logit,
                             uint32_t *out_global_argmax);

/* Exposed for deterministic CPU tests and for non-ring users of the same
 * BF16 arithmetic.  dst = RNE_BF16(FP32(dst) + FP32(src)). */
void tb4_v2_bf16_add_inplace(uint16_t *dst, const uint16_t *src, size_t count);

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
int32_t wt_tb4_message_channel_is_l2(const wt_tb4_message_channel_t *channel);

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

void ttdd_cpu_init_wide_streams_bf16(const uint16_t *emb_bf16,
                                     uint16_t *streams_out, int tokens);
void ttdd_cpu_bf16_linear(const uint16_t *weights_bf16, const uint16_t *x_bf16,
                          uint16_t *y_bf16, int rows, int cols, int M);
void ttdd_cpu_q8_gemv_exact_bf16(const int8_t *qs, const uint16_t *scales_half,
                                 const uint16_t *x_bf16, uint16_t *y_bf16,
                                 int rows, int cols, int M,
                                 int activation_mode, int row_start,
                                 int row_end);

void ttdd_cpu_q8_gemv_m4_bf16(const char *qs, const uint16_t *scales,
                              const uint16_t *x_bf16, uint16_t *out_bf16,
                              int rows, int cols, int M, int out_stride);
void ttdd_cpu_top8_pack_bf16(const uint16_t *seg0, int rows0, uint32_t base0,
                             const uint16_t *seg1, int rows1, uint32_t base1,
                             int F, uint16_t *outPack);
void ttdd_cpu_top8_pack_multi_bf16(const uint16_t *seg0, int rows0, uint32_t base0,
                                   const uint16_t *seg1, int rows1, uint32_t base1,
                                   const uint16_t *seg2, int rows2, uint32_t base2,
                                   const uint16_t *seg3, int rows3, uint32_t base3,
                                   int F, uint16_t *outPack);
void ttdd_cpu_q8_gemv_m4_sdot(const char *qs, const uint16_t *scales,
                              const uint16_t *x_bf16, uint16_t *out_bf16,
                              int rows, int cols, int M, int out_stride);
void ttdd_cpu_mtp_copy_dual_rmsnorm_bf16(const uint16_t *x_ring,
                                         const uint16_t *w_sc,
                                         const uint16_t *w_attn,
                                         uint16_t *h0_out,
                                         uint16_t *x_sc_out,
                                         uint16_t *x_attn_out,
                                         int M, int cols, float eps);
void ttdd_cpu_mtp_add_rmsnorm_bf16(const uint16_t *a, const uint16_t *b,
                                   const uint16_t *w, uint16_t *normOut,
                                   int M, int cols, float eps);
void ttdd_cpu_prequant_x_m4_bf16(const uint16_t *x_bf16, int cols, int M,
                                 int8_t *xq, float *xs);
void ttdd_cpu_q8_gemv_m4_sdot_pre(const char *qs, const uint16_t *scales,
                                  const int8_t *xq, const float *xs,
                                  uint16_t *out_bf16, int rows, int cols,
                                  int M, int out_stride);
void ttdd_cpu_q8_gemv_m4_sdot_pre2(const char *qs, const uint16_t *scales,
                                   const int8_t *xq, const float *xs,
                                   uint16_t *out_bf16, int rows, int cols,
                                   int M, int out_stride);
void ttdd_cpu_q8_gemv_m4_sdot_pre3(const char *qs, const uint16_t *scales,
                                   const int8_t *xq, const float *xs,
                                   uint16_t *out_bf16, int rows, int cols,
                                   int M, int out_stride);

/* Persistent lock-free/condvar-parked P+E-core row-stealing worker pool for
 * `CPU_SHORTCUT` (`V3-IDEA-33`: replaces 56x/step GCD `concurrentPerform` +
 * 28x `DispatchGroup` allocations). */
typedef struct ttdd_shortcut_pool ttdd_shortcut_pool_t;
ttdd_shortcut_pool_t *ttdd_shortcut_pool_create(int p_workers, int e_workers);
void ttdd_shortcut_pool_destroy(ttdd_shortcut_pool_t *pool);
void ttdd_shortcut_pool_run_sync(ttdd_shortcut_pool_t *pool,
                                 const uint16_t *x_sc_bf16,
                                 const float *xf_pre,
                                 const int8_t *down_qs,
                                 const uint16_t *down_scales_half,
                                 const uint16_t *gate_bf16,
                                 uint16_t *z_latent_bf16,
                                 float *gate_logits,
                                 int M, int latent_rows, int gate_rows,
                                 int cols, int row_start, int row_end,
                                 int chunk_rows, int caller_participates);
void ttdd_shortcut_pool_submit_async(ttdd_shortcut_pool_t *pool,
                                     const uint16_t *x_sc_bf16,
                                     const float *xf_pre,
                                     const int8_t *down_qs,
                                     const uint16_t *down_scales_half,
                                     const uint16_t *gate_bf16,
                                     uint16_t *z_latent_bf16,
                                     float *gate_logits,
                                     int M, int latent_rows, int gate_rows,
                                     int cols, int row_start, int row_end,
                                     int chunk_rows);
void ttdd_shortcut_pool_wait_async(ttdd_shortcut_pool_t *pool);

/* Bit-exact NEON Group-64 `q8 <-> q4` Sparse MQA KV page pack/unpack
 * (`V3-IDEA-22` / `V3-IDEA-51`: `68 B <-> 36 B` per 64-element half-row group). */
void ttdd_kv_pack_q8_to_q4_groups(const uint8_t *src_q8, uint8_t *dst_q4, int groups);
void ttdd_kv_unpack_q4_to_q8_groups(const uint8_t *src_q4, uint8_t *dst_q8, int groups);
float ttdd_dsa_sum_layer_page_max(const float *scores_base, int num_layers,
                                  int clamped_tokens, int tok_start, int tok_end);

/* Zero-allocation C99 `-O2` Nano router, 512-bit LBA-sorted union bitset, and
 * NEON wide-mix/RMSNorm + `[512 x 3072]` BF16 router gate (`V3-IDEA-69`). */
int32_t ttdd_router_union_bitset512(const int32_t *expert_ids, int32_t count,
                                    int32_t *unique_sorted_out);
int32_t ttdd_nano_router_route512(const float *logits, const float *biases,
                                  int32_t top_k_limit, float cumulative_mass_cap,
                                  int32_t *out_ids, float *out_weights);
int32_t ttdd_nano_router_top_candidates512(const float *logits, const float *biases,
                                           int32_t count, int32_t *out_ids);
void ttdd_nano_wide_mix_f32(const uint16_t *wide_bf16,
                            const uint16_t *read_logit_bf16,
                            float *out_f32);
void ttdd_nano_rmsnorm_scale_bf16_inplace(float *inout_f32,
                                          const uint16_t *norm_weight_bf16,
                                          float inv_rms);
void ttdd_nano_wide_read_norm_f32(const uint16_t *wide_bf16,
                                  const uint16_t *read_logit_bf16,
                                  const uint16_t *norm_weight_bf16,
                                  float eps, float *out_f32);
void ttdd_nano_bf16_gate512_f32(const uint16_t *gate_bf16,
                                const float *x_f32,
                                float *out_logits);

#ifdef __cplusplus
}
#endif

#endif
