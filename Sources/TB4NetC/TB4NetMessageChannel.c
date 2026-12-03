#include "TB4NetMessageChannel.h"

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <CommonCrypto/CommonDigest.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#define WT_OK 0
#define WT_ERR_INVALID_ARGUMENT (-1)
#define WT_ERR_IO (-2)
#define WT_ERR_TIMEOUT (-3)
#define WT_ERR_PROTOCOL (-4)
#define WT_ERR_CLOSED (-5)
#define WT_ERR_MESSAGE_TOO_LARGE (-6)
#define WT_ERR_BUFFER_TOO_SMALL (-7)

#define WTB4_MAGIC 0x34425457U
#define WTB4_HDR_SIZE 32U
#define WTB4_MAX_PKT 9000U
#define WTB4_DEFAULT_CHUNK_SIZE 8832U
#define WTB4_MAX_LANES 8U
#define WTB4_FLAG_DATA 0x01U
#define WTB4_FLAG_PARITY 0x02U
#define WTB4_FLAG_START 0x04U
#define WTB4_FLAG_READY 0x08U
#define WTB4_FLAG_NACK 0x10U
#define WTB4_FLAG_DONE 0x20U
#define WTB4_FLAG_FIN 0x40U
#define WT_NONE_U32 0xFFFFFFFFU
#define WT_MAX_NACKS 2048U

typedef struct wtb4_hdr {
  uint32_t magic;
  uint32_t transfer_id;
  uint32_t packet_index;
  uint32_t stripe_id;
  uint16_t stripe_pos;
  uint16_t payload_len;
  uint32_t flags;
  uint32_t crc32c;
  uint32_t reserved;
} wtb4_hdr_t;

typedef struct wtb4_start_payload {
  uint64_t total_bytes;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t lanes;
  uint32_t reserved;
  uint8_t sha256[32];
} wtb4_start_payload_t;

typedef struct wtb4_ready_payload {
  uint32_t lanes;
  uint16_t lane_ports[WTB4_MAX_LANES];
} wtb4_ready_payload_t;

typedef struct wtb4_done_payload {
  uint64_t received_bytes;
  uint64_t elapsed_us;
  uint64_t fec_recovered;
  uint32_t sha256_ok;
  uint32_t reserved;
} wtb4_done_payload_t;

typedef struct wt_message_faults {
  uint32_t drop_data;
  uint32_t drop_parity;
  uint32_t hold_data;
  uint32_t duplicate_data;
  uint32_t wrong_transfer_data;
  uint32_t corrupt_data;
  uint32_t truncate_data;
  uint32_t send_error;
  uint32_t send_error_persistent;
} wt_message_faults_t;

typedef struct wt_inbound_message {
  int active;
  uint32_t transfer_id;
  uint64_t total_bytes;
  uint64_t started_us;
  uint64_t last_activity_us;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t total_packets;
  uint32_t total_stripes;
  uint32_t received_count;
  uint8_t *buffer;
  uint8_t *received;
  uint8_t *parity;
  uint8_t *parity_received;
  uint32_t *missing_counts;
  uint64_t fec_recovered;
  uint8_t expected_sha256[32];
  int hash_computed;
  int sha256_ok;
} wt_inbound_message_t;

typedef struct wt_queued_message {
  uint8_t *data;
  size_t length;
  uint32_t transfer_id;
  struct wt_queued_message *next;
} wt_queued_message_t;

typedef struct wt_outbound_message {
  int active;
  uint32_t transfer_id;
  const uint8_t *data;
  size_t length;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t total_packets;
  int ready;
  int done;
  wtb4_done_payload_t done_payload;
  uint64_t retransmits;
  wt_message_faults_t faults;
} wt_outbound_message_t;

struct wt_tb4_message_channel {
  int fd;
  int wake_read;
  int wake_write;
  uint16_t local_port;
  struct sockaddr_in peer;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t timeout_ms;
  uint32_t max_message_bytes;
  uint32_t max_queued_messages;
  pthread_t receiver_thread;
  int receiver_started;
  pthread_mutex_t mutex;
  pthread_cond_t condition;
  pthread_mutex_t send_mutex;
  int closed;
  wt_inbound_message_t inbound;
  wt_outbound_message_t outbound;
  wt_queued_message_t *queue_head;
  wt_queued_message_t *queue_tail;
  uint32_t queue_count;
  uint32_t last_completed_id;
  uint64_t last_completed_bytes;
  uint64_t last_completed_fec;
  wt_message_faults_t next_faults;
  wt_tb4_message_channel_stats_t stats;
};

static _Thread_local int32_t wt_last_error;

static int wt_io_failure(int error) {
  wt_last_error = error != 0 ? error : EIO;
  return WT_ERR_IO;
}

static uint64_t wt_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t wt_crc32c(const uint8_t *buf, size_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  size_t i = 0U;
#if defined(__ARM_FEATURE_CRC32)
  while (i + 8U <= len) {
    uint64_t value;
    memcpy(&value, buf + i, sizeof(value));
    crc = __crc32cd(crc, value);
    i += 8U;
  }
  while (i < len) crc = __crc32cb(crc, buf[i++]);
#else
  for (; i < len; i++) {
    crc ^= buf[i];
    for (int bit = 0; bit < 8; bit++) {
      crc = (crc >> 1) ^ (0x82F63B78U & (0U - (crc & 1U)));
    }
  }
#endif
  return ~crc;
}

static void wt_xor(uint8_t *dst, const uint8_t *src, size_t len) {
  size_t i = 0U;
  for (; i + 8U <= len; i += 8U) {
    uint64_t a;
    uint64_t b;
    memcpy(&a, dst + i, 8U);
    memcpy(&b, src + i, 8U);
    a ^= b;
    memcpy(dst + i, &a, 8U);
  }
  for (; i < len; i++) dst[i] ^= src[i];
}

static int wt_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
  CC_SHA256_CTX context;
  CC_SHA256_Init(&context);
  size_t offset = 0U;
  while (offset < len) {
    size_t step = len - offset;
    if (step > 0x40000000U) step = 0x40000000U;
    CC_SHA256_Update(&context, data + offset, (CC_LONG)step);
    offset += step;
  }
  CC_SHA256_Final(out, &context);
  return 1;
}

static void wt_seal_packet(uint8_t *packet, const wtb4_hdr_t *header, size_t payload_len) {
  wtb4_hdr_t copy = *header;
  copy.magic = WTB4_MAGIC;
  copy.payload_len = (uint16_t)payload_len;
  copy.crc32c = 0U;
  memcpy(packet, &copy, WTB4_HDR_SIZE);
  copy.crc32c = wt_crc32c(packet, WTB4_HDR_SIZE + payload_len);
  memcpy(packet + 24U, &copy.crc32c, sizeof(copy.crc32c));
}

static int wt_verify_packet(const uint8_t *packet, size_t length, wtb4_hdr_t *out_header) {
  if (length < WTB4_HDR_SIZE || length > WTB4_MAX_PKT) return 0;
  wtb4_hdr_t header;
  memcpy(&header, packet, WTB4_HDR_SIZE);
  if (header.magic != WTB4_MAGIC) return 0;
  if (WTB4_HDR_SIZE + (size_t)header.payload_len != length) return 0;
  uint8_t copy[WTB4_MAX_PKT];
  memcpy(copy, packet, length);
  memset(copy + 24U, 0, sizeof(uint32_t));
  if (wt_crc32c(copy, length) != header.crc32c) return 0;
  *out_header = header;
  return 1;
}

static int wt_set_nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static void wt_reset_faults(wt_message_faults_t *faults) {
  memset(faults, 0, sizeof(*faults));
  faults->drop_data = WT_NONE_U32;
  faults->drop_parity = WT_NONE_U32;
  faults->hold_data = WT_NONE_U32;
  faults->duplicate_data = WT_NONE_U32;
  faults->wrong_transfer_data = WT_NONE_U32;
  faults->corrupt_data = WT_NONE_U32;
  faults->truncate_data = WT_NONE_U32;
  faults->send_error = WT_NONE_U32;
  faults->send_error_persistent = 0U;
}

const char *wt_tb4_message_channel_trace_kind(uint32_t flags) {
  switch (flags) {
    case WTB4_FLAG_DATA: return "DATA";
    case WTB4_FLAG_PARITY: return "PARITY";
    case WTB4_FLAG_START: return "START";
    case WTB4_FLAG_READY: return "READY";
    case WTB4_FLAG_NACK: return "NACK";
    case WTB4_FLAG_DONE: return "DONE";
    case WTB4_FLAG_FIN: return "FIN";
    default: return "UNKNOWN";
  }
}

int32_t wt_tb4_message_channel_trace_address_present(const char *host) {
  if (host == NULL) return -1;
  struct in_addr expected;
  if (inet_pton(AF_INET, host, &expected) != 1) return -1;
  struct ifaddrs *entries = NULL;
  if (getifaddrs(&entries) != 0) return -1;
  int32_t present = 0;
  for (struct ifaddrs *entry = entries; entry != NULL; entry = entry->ifa_next) {
    if (entry->ifa_addr == NULL || entry->ifa_addr->sa_family != AF_INET) continue;
    const struct sockaddr_in *address = (const struct sockaddr_in *)entry->ifa_addr;
    if (address->sin_addr.s_addr == expected.s_addr) {
      present = 1;
      break;
    }
  }
  freeifaddrs(entries);
  return present;
}

static void wt_trace_source_address(wt_tb4_message_channel_t *channel) {
  struct sockaddr_in local;
  socklen_t local_length = sizeof(local);
  memset(&local, 0, sizeof(local));
  if (getsockname(channel->fd, (struct sockaddr *)&local, &local_length) != 0) {
    int error = errno;
    fprintf(stderr, "TB4IO source getsockname errno=%d\n", error);
    return;
  }
  char local_text[INET_ADDRSTRLEN];
  inet_ntop(AF_INET, &local.sin_addr, local_text, sizeof(local_text));
  fprintf(stderr, "TB4IO source address=%s present=%d\n", local_text,
          wt_tb4_message_channel_trace_address_present(local_text));
}

static int wt_wait(wt_tb4_message_channel_t *channel, uint32_t milliseconds);

static int wt_transient_send_error(int error) {
  return error == EADDRNOTAVAIL || error == EHOSTUNREACH;
}

static int wt_send_datagram(wt_tb4_message_channel_t *channel, const uint8_t *packet, size_t length) {
  if (channel->closed) return WT_ERR_CLOSED;
  uint64_t retry_deadline = 0;
  uint32_t retry_count = 0;
  while (1) {
    ssize_t written;
    if (channel->outbound.faults.send_error_persistent != 0U) {
      written = -1;
      errno = (int)channel->outbound.faults.send_error_persistent;
    } else if (channel->outbound.faults.send_error != WT_NONE_U32) {
      int injected = (int)channel->outbound.faults.send_error;
      channel->outbound.faults.send_error = WT_NONE_U32;
      written = -1;
      errno = injected;
    } else {
      do {
        written = sendto(channel->fd, packet, length, 0, (struct sockaddr *)&channel->peer,
                         sizeof(channel->peer));
      } while (written < 0 && errno == EINTR && !channel->closed);
    }
    if (written >= 0) return (size_t)written == length ? WT_OK : wt_io_failure(EIO);
    int error = errno;
    if (wt_transient_send_error(error) && retry_deadline == 0) {
      retry_deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
    }
    if (getenv("TTDD_TB4_TRACE_IO") != NULL && (!wt_transient_send_error(error) || retry_count == 0)) {
      char peer_text[INET_ADDRSTRLEN];
      inet_ntop(AF_INET, &channel->peer.sin_addr, peer_text, sizeof(peer_text));
      wtb4_hdr_t header;
      memset(&header, 0, sizeof(header));
      if (length >= WTB4_HDR_SIZE) memcpy(&header, packet, WTB4_HDR_SIZE);
      fprintf(stderr,
              "TB4IO sendto errno=%d peer=%s:%u bytes=%zu operation=%s transfer=%u packet=%u\n",
              error, peer_text, (unsigned int)ntohs(channel->peer.sin_port), length,
              wt_tb4_message_channel_trace_kind(header.flags), header.transfer_id,
              header.packet_index);
      wt_trace_source_address(channel);
    }
    if (wt_transient_send_error(error) && !channel->closed) {
      uint64_t now = wt_now_us();
      if (now < retry_deadline) {
        retry_count++;
        if (retry_deadline - now >= 1000ULL) (void)wt_wait(channel, 1U);
        if (channel->closed) return WT_ERR_CLOSED;
        if (wt_now_us() < retry_deadline) continue;
      }
    }
    return error == EAGAIN || error == EWOULDBLOCK ? WT_ERR_TIMEOUT : wt_io_failure(error);
  }
}

static int wt_send_control(wt_tb4_message_channel_t *channel, uint32_t transfer_id, uint32_t flags,
                           const void *payload, size_t payload_len, uint32_t reserved) {
  uint8_t packet[WTB4_MAX_PKT];
  wtb4_hdr_t header;
  memset(&header, 0, sizeof(header));
  header.transfer_id = transfer_id;
  header.flags = flags;
  header.reserved = reserved;
  if (payload_len > 0U) memcpy(packet + WTB4_HDR_SIZE, payload, payload_len);
  wt_seal_packet(packet, &header, payload_len);
  return wt_send_datagram(channel, packet, WTB4_HDR_SIZE + payload_len);
}

static int wt_send_parity(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                          uint32_t stripe, uint32_t fec_k, const uint8_t *payload,
                          size_t payload_len) {
  uint8_t packet[WTB4_MAX_PKT];
  wtb4_hdr_t header;
  memset(&header, 0, sizeof(header));
  header.transfer_id = transfer_id;
  header.packet_index = stripe;
  header.stripe_id = stripe;
  header.stripe_pos = (uint16_t)fec_k;
  header.flags = WTB4_FLAG_PARITY;
  memcpy(packet + WTB4_HDR_SIZE, payload, payload_len);
  wt_seal_packet(packet, &header, payload_len);
  return wt_send_datagram(channel, packet, WTB4_HDR_SIZE + payload_len);
}

static int wt_send_ready(wt_tb4_message_channel_t *channel, uint32_t transfer_id) {
  wtb4_ready_payload_t ready;
  memset(&ready, 0, sizeof(ready));
  ready.lanes = 1U;
  ready.lane_ports[0] = channel->local_port;
  return wt_send_control(channel, transfer_id, WTB4_FLAG_READY, &ready, sizeof(ready), 0U);
}

static int wt_send_done(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                        uint64_t received_bytes, uint64_t elapsed_us, uint64_t fec_recovered,
                        int sha256_ok) {
  wtb4_done_payload_t done;
  memset(&done, 0, sizeof(done));
  done.received_bytes = received_bytes;
  done.elapsed_us = elapsed_us;
  done.fec_recovered = fec_recovered;
  done.sha256_ok = (uint32_t)sha256_ok;
  return wt_send_control(channel, transfer_id, WTB4_FLAG_DONE, &done, sizeof(done), 0U);
}

static void wt_clear_inbound(wt_inbound_message_t *inbound) {
  free(inbound->buffer);
  free(inbound->received);
  free(inbound->parity);
  free(inbound->parity_received);
  free(inbound->missing_counts);
  memset(inbound, 0, sizeof(*inbound));
}

static uint32_t wt_packet_length(const wt_inbound_message_t *inbound, uint32_t packet_index) {
  uint64_t offset = (uint64_t)packet_index * inbound->chunk_size;
  uint64_t remaining = inbound->total_bytes - offset;
  return remaining < inbound->chunk_size ? (uint32_t)remaining : inbound->chunk_size;
}

static void wt_try_recover(wt_tb4_message_channel_t *channel, uint32_t stripe_id) {
  wt_inbound_message_t *inbound = &channel->inbound;
  if (stripe_id >= inbound->total_stripes || inbound->missing_counts[stripe_id] != 1U ||
      !inbound->parity_received[stripe_id]) {
    return;
  }
  uint32_t base = stripe_id * inbound->fec_k;
  uint32_t count = inbound->total_packets - base;
  if (count > inbound->fec_k) count = inbound->fec_k;
  uint32_t missing = WT_NONE_U32;
  for (uint32_t index = base; index < base + count; index++) {
    if (!inbound->received[index]) {
      missing = index;
      break;
    }
  }
  if (missing == WT_NONE_U32) {
    inbound->missing_counts[stripe_id] = 0U;
    return;
  }
  uint8_t recovered[WTB4_DEFAULT_CHUNK_SIZE];
  memcpy(recovered, inbound->parity + (size_t)stripe_id * inbound->chunk_size,
         inbound->chunk_size);
  for (uint32_t index = base; index < base + count; index++) {
    if (index == missing || !inbound->received[index]) continue;
    size_t offset = (size_t)index * inbound->chunk_size;
    wt_xor(recovered, inbound->buffer + offset, wt_packet_length(inbound, index));
  }
  size_t missing_offset = (size_t)missing * inbound->chunk_size;
  uint32_t missing_length = wt_packet_length(inbound, missing);
  memcpy(inbound->buffer + missing_offset, recovered, missing_length);
  inbound->received[missing] = 1U;
  inbound->missing_counts[stripe_id] = 0U;
  inbound->received_count++;
  inbound->fec_recovered++;
  channel->stats.fec_recovered++;
}

static void wt_maybe_finish_inbound(wt_tb4_message_channel_t *channel, int count_flow_wait) {
  wt_inbound_message_t *inbound = &channel->inbound;
  if (!inbound->active || inbound->received_count != inbound->total_packets) return;
  if (!inbound->hash_computed) {
    uint8_t digest[32];
    inbound->sha256_ok = wt_sha256(inbound->buffer, (size_t)inbound->total_bytes, digest) &&
                         memcmp(digest, inbound->expected_sha256, 32U) == 0;
    inbound->hash_computed = 1;
    channel->stats.last_sha256_ok = inbound->sha256_ok;
  }
  uint64_t elapsed = wt_now_us() - inbound->started_us;
  if (!inbound->sha256_ok) {
    uint32_t transfer_id = inbound->transfer_id;
    uint64_t total_bytes = inbound->total_bytes;
    uint64_t fec_recovered = inbound->fec_recovered;
    wt_clear_inbound(inbound);
    (void)wt_send_done(channel, transfer_id, total_bytes, elapsed, fec_recovered, 0);
    return;
  }
  if (channel->queue_count >= channel->max_queued_messages) {
    if (count_flow_wait) channel->stats.flow_control_waits++;
    return;
  }
  wt_queued_message_t *message = calloc(1U, sizeof(*message));
  if (message == NULL) {
    if (count_flow_wait) channel->stats.flow_control_waits++;
    return;
  }
  message->data = inbound->buffer;
  message->length = (size_t)inbound->total_bytes;
  message->transfer_id = inbound->transfer_id;
  inbound->buffer = NULL;
  if (channel->queue_tail != NULL) {
    channel->queue_tail->next = message;
  } else {
    channel->queue_head = message;
  }
  channel->queue_tail = message;
  channel->queue_count++;
  if (channel->queue_count > channel->stats.queue_high_watermark) {
    channel->stats.queue_high_watermark = channel->queue_count;
  }
  channel->last_completed_id = inbound->transfer_id;
  channel->last_completed_bytes = inbound->total_bytes;
  channel->last_completed_fec = inbound->fec_recovered;
  uint32_t transfer_id = inbound->transfer_id;
  uint64_t total_bytes = inbound->total_bytes;
  uint64_t fec_recovered = inbound->fec_recovered;
  wt_clear_inbound(inbound);
  (void)wt_send_done(channel, transfer_id, total_bytes, elapsed, fec_recovered, 1);
  pthread_cond_broadcast(&channel->condition);
}

static int wt_start_inbound(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                            const wtb4_start_payload_t *start) {
  if (start->chunk_size < 64U || start->chunk_size > WTB4_DEFAULT_CHUNK_SIZE ||
      start->fec_k == 0U || start->fec_k > 1024U || start->lanes != 1U ||
      start->total_bytes > channel->max_message_bytes) {
    return 0;
  }
  wt_inbound_message_t inbound;
  memset(&inbound, 0, sizeof(inbound));
  inbound.active = 1;
  inbound.transfer_id = transfer_id;
  inbound.total_bytes = start->total_bytes;
  inbound.started_us = wt_now_us();
  inbound.last_activity_us = inbound.started_us;
  inbound.chunk_size = start->chunk_size;
  inbound.fec_k = start->fec_k;
  memcpy(inbound.expected_sha256, start->sha256, 32U);
  uint64_t packets = (start->total_bytes + start->chunk_size - 1ULL) / start->chunk_size;
  if (packets == 0U) packets = 1U;
  if (packets > UINT32_MAX) return 0;
  inbound.total_packets = (uint32_t)packets;
  inbound.total_stripes = (inbound.total_packets + inbound.fec_k - 1U) / inbound.fec_k;
  size_t allocation = inbound.total_bytes > 0U ? (size_t)inbound.total_bytes : 1U;
  inbound.buffer = calloc(1U, allocation);
  inbound.received = calloc(inbound.total_packets, 1U);
  inbound.parity = calloc((size_t)inbound.total_stripes, inbound.chunk_size);
  inbound.parity_received = calloc(inbound.total_stripes, 1U);
  inbound.missing_counts = calloc(inbound.total_stripes, sizeof(uint32_t));
  if (inbound.buffer == NULL || inbound.received == NULL || inbound.parity == NULL ||
      inbound.parity_received == NULL || inbound.missing_counts == NULL) {
    wt_clear_inbound(&inbound);
    return 0;
  }
  for (uint32_t stripe = 0U; stripe < inbound.total_stripes; stripe++) {
    uint32_t base = stripe * inbound.fec_k;
    uint32_t count = inbound.total_packets - base;
    if (count > inbound.fec_k) count = inbound.fec_k;
    inbound.missing_counts[stripe] = count;
  }
  wt_clear_inbound(&channel->inbound);
  channel->inbound = inbound;
  return 1;
}

static void wt_handle_start(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                            const uint8_t *payload) {
  if (header->transfer_id == 0U) {
    channel->stats.malformed_packets++;
    return;
  }
  if (header->payload_len != sizeof(wtb4_start_payload_t)) {
    channel->stats.malformed_packets++;
    return;
  }
  wtb4_start_payload_t start;
  memcpy(&start, payload, sizeof(start));
  if (channel->inbound.active) {
    if (channel->inbound.transfer_id == header->transfer_id) {
      channel->inbound.last_activity_us = wt_now_us();
      (void)wt_send_ready(channel, header->transfer_id);
    }
    return;
  }
  if (channel->last_completed_id == header->transfer_id) {
    (void)wt_send_done(channel, header->transfer_id, channel->last_completed_bytes, 0U,
                       channel->last_completed_fec, 1);
    return;
  }
  if (!wt_start_inbound(channel, header->transfer_id, &start)) {
    channel->stats.malformed_packets++;
    return;
  }
  (void)wt_send_ready(channel, header->transfer_id);
}

static void wt_handle_data(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                           const uint8_t *payload) {
  wt_inbound_message_t *inbound = &channel->inbound;
  if (header->packet_index >= inbound->total_packets ||
      header->stripe_id != header->packet_index / inbound->fec_k ||
      header->stripe_pos != header->packet_index % inbound->fec_k ||
      header->payload_len != wt_packet_length(inbound, header->packet_index)) {
    channel->stats.malformed_packets++;
    return;
  }
  uint32_t index = header->packet_index;
  inbound->last_activity_us = wt_now_us();
  if (inbound->received[index]) {
    channel->stats.duplicate_packets++;
    return;
  }
  size_t offset = (size_t)index * inbound->chunk_size;
  memcpy(inbound->buffer + offset, payload, header->payload_len);
  inbound->received[index] = 1U;
  inbound->received_count++;
  uint32_t stripe = header->stripe_id;
  if (inbound->missing_counts[stripe] > 0U) inbound->missing_counts[stripe]--;
  wt_try_recover(channel, stripe);
  wt_maybe_finish_inbound(channel, 0);
}

static void wt_handle_parity(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                             const uint8_t *payload) {
  wt_inbound_message_t *inbound = &channel->inbound;
  if (header->stripe_id >= inbound->total_stripes ||
      header->packet_index != header->stripe_id || header->stripe_pos != inbound->fec_k ||
      header->payload_len != inbound->chunk_size) {
    channel->stats.malformed_packets++;
    return;
  }
  uint32_t stripe = header->stripe_id;
  inbound->last_activity_us = wt_now_us();
  if (inbound->parity_received[stripe]) {
    channel->stats.duplicate_packets++;
    return;
  }
  memcpy(inbound->parity + (size_t)stripe * inbound->chunk_size, payload, inbound->chunk_size);
  inbound->parity_received[stripe] = 1U;
  wt_try_recover(channel, stripe);
  wt_maybe_finish_inbound(channel, 0);
}

static void wt_handle_fin(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header) {
  if (header->payload_len != 0U) {
    channel->stats.malformed_packets++;
    return;
  }
  wt_inbound_message_t *inbound = &channel->inbound;
  if (!inbound->active) {
    if (channel->last_completed_id == header->transfer_id) {
      (void)wt_send_done(channel, header->transfer_id, channel->last_completed_bytes, 0U,
                         channel->last_completed_fec, 1);
    }
    return;
  }
  inbound->last_activity_us = wt_now_us();
  if (inbound->received_count == inbound->total_packets) {
    wt_maybe_finish_inbound(channel, 1);
    return;
  }
  uint32_t missing[WT_MAX_NACKS];
  uint32_t count = 0U;
  for (uint32_t index = 0U; index < inbound->total_packets && count < WT_MAX_NACKS; index++) {
    if (!inbound->received[index]) missing[count++] = index;
  }
  if (count > 0U) {
    (void)wt_send_control(channel, header->transfer_id, WTB4_FLAG_NACK, missing,
                          (size_t)count * sizeof(uint32_t), count);
  }
}

static int wt_send_data_packet(wt_tb4_message_channel_t *channel, uint32_t index, int apply_faults,
                               uint8_t *held, size_t *held_length) {
  wt_outbound_message_t *outbound = &channel->outbound;
  size_t offset = (size_t)index * outbound->chunk_size;
  size_t length = outbound->length - offset;
  if (length > outbound->chunk_size) length = outbound->chunk_size;
  uint8_t *packet = held;
  wtb4_hdr_t header;
  memset(&header, 0, sizeof(header));
  header.transfer_id = outbound->transfer_id;
  header.packet_index = index;
  header.stripe_id = index / outbound->fec_k;
  header.stripe_pos = (uint16_t)(index % outbound->fec_k);
  header.flags = WTB4_FLAG_DATA;
  if (length > 0U) memcpy(packet + WTB4_HDR_SIZE, outbound->data + offset, length);
  wt_seal_packet(packet, &header, length);
  size_t packet_length = WTB4_HDR_SIZE + length;
  if (!apply_faults) return wt_send_datagram(channel, packet, packet_length);
  wt_message_faults_t *faults = &outbound->faults;
  if (index == faults->drop_data) return WT_OK;
  if (index == faults->hold_data && held_length != NULL) {
    *held_length = packet_length;
    return WT_OK;
  }
  if (index == faults->wrong_transfer_data) {
    wtb4_hdr_t changed = header;
    changed.transfer_id ^= 0x80000000U;
    wt_seal_packet(packet, &changed, length);
  }
  if (index == faults->corrupt_data && length > 0U) packet[WTB4_HDR_SIZE] ^= 0xFFU;
  if (index == faults->truncate_data && packet_length > WTB4_HDR_SIZE) packet_length--;
  int status = wt_send_datagram(channel, packet, packet_length);
  if (status != WT_OK) return status;
  if (index == faults->duplicate_data) {
    status = wt_send_datagram(channel, packet, packet_length);
  }
  return status;
}

static void wt_handle_nack(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                           const uint8_t *payload) {
  wt_outbound_message_t *outbound = &channel->outbound;
  uint32_t count = header->reserved;
  if (count == 0U || count > WT_MAX_NACKS || header->payload_len != count * sizeof(uint32_t)) {
    channel->stats.malformed_packets++;
    return;
  }
  uint8_t scratch[WTB4_MAX_PKT];
  for (uint32_t position = 0U; position < count; position++) {
    uint32_t index;
    memcpy(&index, payload + (size_t)position * sizeof(index), sizeof(index));
    if (index >= outbound->total_packets) continue;
    if (wt_send_data_packet(channel, index, 0, scratch, NULL) == WT_OK) {
      outbound->retransmits++;
      channel->stats.retransmits++;
    }
  }
}

static int wt_source_is_peer(const wt_tb4_message_channel_t *channel,
                             const struct sockaddr_in *source) {
  return source->sin_family == AF_INET && source->sin_port == channel->peer.sin_port &&
         source->sin_addr.s_addr == channel->peer.sin_addr.s_addr;
}

static void wt_handle_packet(wt_tb4_message_channel_t *channel, const uint8_t *packet,
                             size_t length) {
  wtb4_hdr_t header;
  if (!wt_verify_packet(packet, length, &header)) {
    channel->stats.malformed_packets++;
    return;
  }
  uint32_t flags = header.flags;
  const uint8_t *payload = packet + WTB4_HDR_SIZE;
  if ((flags & WTB4_FLAG_READY) != 0U) {
    if (!channel->outbound.active || channel->outbound.transfer_id != header.transfer_id) return;
    if (header.payload_len != sizeof(wtb4_ready_payload_t)) {
      channel->stats.malformed_packets++;
      return;
    }
    wtb4_ready_payload_t ready;
    memcpy(&ready, payload, sizeof(ready));
    if (ready.lanes != 1U || ready.lane_ports[0] != ntohs(channel->peer.sin_port)) {
      channel->stats.malformed_packets++;
      return;
    }
    channel->outbound.ready = 1;
    pthread_cond_broadcast(&channel->condition);
    return;
  }
  if ((flags & WTB4_FLAG_DONE) != 0U) {
    if (!channel->outbound.active || channel->outbound.transfer_id != header.transfer_id) return;
    if (header.payload_len != sizeof(wtb4_done_payload_t)) {
      channel->stats.malformed_packets++;
      return;
    }
    memcpy(&channel->outbound.done_payload, payload, sizeof(wtb4_done_payload_t));
    channel->outbound.done = 1;
    pthread_cond_broadcast(&channel->condition);
    return;
  }
  if ((flags & WTB4_FLAG_NACK) != 0U) {
    if (!channel->outbound.active || channel->outbound.transfer_id != header.transfer_id) return;
    wt_handle_nack(channel, &header, payload);
    pthread_cond_broadcast(&channel->condition);
    return;
  }
  if ((flags & WTB4_FLAG_START) != 0U) {
    wt_handle_start(channel, &header, payload);
    return;
  }
  if ((flags & WTB4_FLAG_FIN) != 0U) {
    if (channel->inbound.active && channel->inbound.transfer_id != header.transfer_id) {
      channel->stats.wrong_transfer_packets++;
    } else {
      wt_handle_fin(channel, &header);
    }
    return;
  }
  if (!channel->inbound.active) return;
  if (channel->inbound.transfer_id != header.transfer_id) {
    channel->stats.wrong_transfer_packets++;
    return;
  }
  if ((flags & WTB4_FLAG_DATA) != 0U && (flags & WTB4_FLAG_PARITY) == 0U) {
    wt_handle_data(channel, &header, payload);
  } else if ((flags & WTB4_FLAG_PARITY) != 0U && (flags & WTB4_FLAG_DATA) == 0U) {
    wt_handle_parity(channel, &header, payload);
  } else {
    channel->stats.malformed_packets++;
  }
}

static int wt_receiver_poll_timeout(wt_tb4_message_channel_t *channel) {
  int timeout = -1;
  pthread_mutex_lock(&channel->mutex);
  wt_inbound_message_t *inbound = &channel->inbound;
  if (inbound->active && inbound->received_count != inbound->total_packets) {
    uint64_t timeout_us = (uint64_t)channel->timeout_ms * 1000ULL;
    uint64_t deadline = inbound->last_activity_us + timeout_us;
    uint64_t now = wt_now_us();
    if (now >= deadline) {
      timeout = 0;
    } else {
      uint64_t remaining_ms = (deadline - now + 999ULL) / 1000ULL;
      if (remaining_ms > 0x7FFFFFFFULL) remaining_ms = 0x7FFFFFFFULL;
      timeout = (int)remaining_ms;
    }
  }
  pthread_mutex_unlock(&channel->mutex);
  return timeout;
}

static void wt_expire_inbound(wt_tb4_message_channel_t *channel) {
  pthread_mutex_lock(&channel->mutex);
  wt_inbound_message_t *inbound = &channel->inbound;
  if (inbound->active && inbound->received_count != inbound->total_packets) {
    uint64_t timeout_us = (uint64_t)channel->timeout_ms * 1000ULL;
    if (wt_now_us() >= inbound->last_activity_us + timeout_us) wt_clear_inbound(inbound);
  }
  pthread_mutex_unlock(&channel->mutex);
}

static void *wt_receiver_main(void *argument) {
  wt_tb4_message_channel_t *channel = argument;
  uint8_t packet[WTB4_MAX_PKT];
  while (1) {
    int timeout = wt_receiver_poll_timeout(channel);
    struct pollfd descriptors[2];
    descriptors[0].fd = channel->fd;
    descriptors[0].events = POLLIN;
    descriptors[0].revents = 0;
    descriptors[1].fd = channel->wake_read;
    descriptors[1].events = POLLIN;
    descriptors[1].revents = 0;
    int result = poll(descriptors, 2, timeout);
    wt_expire_inbound(channel);
    if (result < 0) {
      if (errno == EINTR) continue;
      break;
    }
    if ((descriptors[1].revents & POLLIN) != 0) break;
    if ((descriptors[0].revents & POLLIN) == 0) continue;
    while (1) {
      struct sockaddr_in source;
      socklen_t source_length = sizeof(source);
      ssize_t length = recvfrom(channel->fd, packet, sizeof(packet), 0,
                                (struct sockaddr *)&source, &source_length);
      if (length < 0) {
        if (errno == EINTR) continue;
        break;
      }
      pthread_mutex_lock(&channel->mutex);
      int closed = channel->closed;
      if (!closed && wt_source_is_peer(channel, &source)) {
        wt_handle_packet(channel, packet, (size_t)length);
      }
      pthread_mutex_unlock(&channel->mutex);
      if (closed) return NULL;
    }
  }
  return NULL;
}

static int wt_wait(wt_tb4_message_channel_t *channel, uint32_t milliseconds) {
  struct timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  uint64_t nanoseconds = (uint64_t)deadline.tv_nsec + (uint64_t)milliseconds * 1000000ULL;
  deadline.tv_sec += (time_t)(nanoseconds / 1000000000ULL);
  deadline.tv_nsec = (long)(nanoseconds % 1000000000ULL);
  return pthread_cond_timedwait(&channel->condition, &channel->mutex, &deadline);
}

static int wt_open_io_failure(wt_tb4_message_channel_t *channel, int error) {
  wt_tb4_message_channel_destroy(channel);
  return wt_io_failure(error);
}

int32_t wt_tb4_message_channel_open(const char *local_host, uint16_t local_port,
                                    const char *peer_host, uint16_t peer_port,
                                    uint32_t chunk_size, uint32_t fec_k,
                                    uint32_t timeout_ms, uint32_t max_message_bytes,
                                    uint32_t max_queued_messages,
                                    wt_tb4_message_channel_t **out_channel) {
  if (local_host == NULL || peer_host == NULL || out_channel == NULL || peer_port == 0U ||
      chunk_size < 64U || chunk_size > WTB4_DEFAULT_CHUNK_SIZE || fec_k == 0U || fec_k > 1024U ||
      timeout_ms == 0U || max_message_bytes < 32U || max_queued_messages == 0U) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  struct in_addr local_address;
  struct in_addr peer_address;
  if (inet_pton(AF_INET, local_host, &local_address) != 1 ||
      inet_pton(AF_INET, peer_host, &peer_address) != 1 ||
      local_address.s_addr == htonl(INADDR_ANY) || peer_address.s_addr == htonl(INADDR_ANY)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  wt_tb4_message_channel_t *channel = calloc(1U, sizeof(*channel));
  if (channel == NULL) return wt_io_failure(ENOMEM);
  channel->fd = -1;
  channel->wake_read = -1;
  channel->wake_write = -1;
  channel->chunk_size = chunk_size;
  channel->fec_k = fec_k;
  channel->timeout_ms = timeout_ms;
  channel->max_message_bytes = max_message_bytes;
  channel->max_queued_messages = max_queued_messages;
  wt_reset_faults(&channel->next_faults);
  wt_reset_faults(&channel->outbound.faults);
  pthread_mutex_init(&channel->mutex, NULL);
  pthread_cond_init(&channel->condition, NULL);
  pthread_mutex_init(&channel->send_mutex, NULL);
  int descriptors[2];
  if (pipe(descriptors) != 0) {
    return wt_open_io_failure(channel, errno);
  }
  channel->wake_read = descriptors[0];
  channel->wake_write = descriptors[1];
  channel->fd = socket(AF_INET, SOCK_DGRAM, 0);
  if (channel->fd < 0 || !wt_set_nonblocking(channel->fd) ||
      !wt_set_nonblocking(channel->wake_read) || !wt_set_nonblocking(channel->wake_write)) {
    return wt_open_io_failure(channel, errno);
  }
  int sizes[] = {16 * 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024, 2 * 1024 * 1024};
  for (size_t index = 0U; index < sizeof(sizes) / sizeof(sizes[0]); index++) {
    if (setsockopt(channel->fd, SOL_SOCKET, SO_RCVBUF, &sizes[index], sizeof(int)) == 0) break;
  }
  for (size_t index = 0U; index < sizeof(sizes) / sizeof(sizes[0]); index++) {
    if (setsockopt(channel->fd, SOL_SOCKET, SO_SNDBUF, &sizes[index], sizeof(int)) == 0) break;
  }
  struct sockaddr_in local;
  memset(&local, 0, sizeof(local));
  local.sin_family = AF_INET;
  local.sin_port = htons(local_port);
  local.sin_addr = local_address;
  if (bind(channel->fd, (struct sockaddr *)&local, sizeof(local)) != 0) {
    return wt_open_io_failure(channel, errno);
  }
  socklen_t local_length = sizeof(local);
  if (getsockname(channel->fd, (struct sockaddr *)&local, &local_length) != 0) {
    return wt_open_io_failure(channel, errno);
  }
  channel->local_port = ntohs(local.sin_port);
  memset(&channel->peer, 0, sizeof(channel->peer));
  channel->peer.sin_family = AF_INET;
  channel->peer.sin_port = htons(peer_port);
  channel->peer.sin_addr = peer_address;
  int receiver_error = pthread_create(&channel->receiver_thread, NULL, wt_receiver_main, channel);
  if (receiver_error != 0) {
    return wt_open_io_failure(channel, receiver_error);
  }
  channel->receiver_started = 1;
  *out_channel = channel;
  return WT_OK;
}

int32_t wt_tb4_message_channel_send(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                    const uint8_t *data, size_t length) {
  if (channel == NULL || transfer_id == 0U || (data == NULL && length > 0U)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  if (length > channel->max_message_bytes) return WT_ERR_MESSAGE_TOO_LARGE;
  pthread_mutex_lock(&channel->send_mutex);
  pthread_mutex_lock(&channel->mutex);
  if (channel->closed) {
    pthread_mutex_unlock(&channel->mutex);
    pthread_mutex_unlock(&channel->send_mutex);
    return WT_ERR_CLOSED;
  }
  wt_outbound_message_t *outbound = &channel->outbound;
  memset(outbound, 0, sizeof(*outbound));
  outbound->active = 1;
  outbound->transfer_id = transfer_id;
  outbound->data = data;
  outbound->length = length;
  outbound->chunk_size = channel->chunk_size;
  outbound->fec_k = channel->fec_k;
  outbound->total_packets = (uint32_t)((length + outbound->chunk_size - 1U) / outbound->chunk_size);
  if (outbound->total_packets == 0U) outbound->total_packets = 1U;
  outbound->faults = channel->next_faults;
  wt_reset_faults(&channel->next_faults);
  channel->stats.last_packets_total = outbound->total_packets;
  channel->stats.last_sha256_ok = 0;
  pthread_mutex_unlock(&channel->mutex);

  uint8_t start_digest[32];
  if (!wt_sha256(data, length, start_digest)) {
    pthread_mutex_lock(&channel->mutex);
    outbound->active = 0;
    pthread_mutex_unlock(&channel->mutex);
    pthread_mutex_unlock(&channel->send_mutex);
    return wt_io_failure(EIO);
  }
  wtb4_start_payload_t start;
  memset(&start, 0, sizeof(start));
  start.total_bytes = length;
  start.chunk_size = outbound->chunk_size;
  start.fec_k = outbound->fec_k;
  start.lanes = 1U;
  memcpy(start.sha256, start_digest, 32U);
  uint64_t deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  int status = WT_OK;
  int ready = 0;
  while (wt_now_us() < deadline) {
    pthread_mutex_lock(&channel->mutex);
    if (channel->closed) {
      status = WT_ERR_CLOSED;
    } else if (outbound->ready) {
      ready = 1;
    } else {
      status = wt_send_control(channel, transfer_id, WTB4_FLAG_START, &start, sizeof(start), 0U);
      if (status == WT_OK) (void)wt_wait(channel, 100U);
    }
    pthread_mutex_unlock(&channel->mutex);
    if (ready || status != WT_OK) break;
  }
  if (!ready && status == WT_OK) status = WT_ERR_TIMEOUT;

  uint8_t scratch[WTB4_MAX_PKT];
  uint8_t held[WTB4_MAX_PKT];
  size_t held_length = 0U;
  if (status == WT_OK) {
    uint32_t total_stripes = (outbound->total_packets + outbound->fec_k - 1U) / outbound->fec_k;
    for (uint32_t stripe = 0U; stripe < total_stripes && status == WT_OK; stripe++) {
      uint8_t parity[WTB4_DEFAULT_CHUNK_SIZE];
      memset(parity, 0, outbound->chunk_size);
      uint32_t base = stripe * outbound->fec_k;
      for (uint32_t index = base;
           index < base + outbound->fec_k && index < outbound->total_packets; index++) {
        size_t offset = (size_t)index * outbound->chunk_size;
        size_t packet_bytes = outbound->length - offset;
        if (packet_bytes > outbound->chunk_size) packet_bytes = outbound->chunk_size;
        if (packet_bytes > 0U) wt_xor(parity, outbound->data + offset, packet_bytes);
        pthread_mutex_lock(&channel->mutex);
        if (channel->closed) {
          status = WT_ERR_CLOSED;
        } else {
          status = wt_send_data_packet(channel, index, 1, scratch, &held_length);
          if (status == WT_OK && index == outbound->faults.hold_data && held_length > 0U) {
            memcpy(held, scratch, held_length);
          }
        }
        pthread_mutex_unlock(&channel->mutex);
        if (status != WT_OK) break;
      }
      if (status != WT_OK) break;
      pthread_mutex_lock(&channel->mutex);
      if (channel->closed) {
        status = WT_ERR_CLOSED;
      } else if (stripe != outbound->faults.drop_parity) {
        status = wt_send_parity(channel, transfer_id, stripe, outbound->fec_k, parity,
                                outbound->chunk_size);
      }
      pthread_mutex_unlock(&channel->mutex);
    }
    if (status == WT_OK && held_length > 0U) {
      pthread_mutex_lock(&channel->mutex);
      status = wt_send_datagram(channel, held, held_length);
      pthread_mutex_unlock(&channel->mutex);
    }
  }

  while (status == WT_OK && wt_now_us() < deadline) {
    pthread_mutex_lock(&channel->mutex);
    if (channel->closed) {
      status = WT_ERR_CLOSED;
    } else if (outbound->done) {
      status = outbound->done_payload.sha256_ok != 0U ? WT_OK : WT_ERR_PROTOCOL;
      if (status == WT_OK) {
        channel->stats.messages_sent++;
        channel->stats.last_sha256_ok = 1;
      }
      pthread_mutex_unlock(&channel->mutex);
      break;
    } else {
      status = wt_send_control(channel, transfer_id, WTB4_FLAG_FIN, NULL, 0U, 0U);
      if (status == WT_OK) (void)wt_wait(channel, 5U);
    }
    pthread_mutex_unlock(&channel->mutex);
  }
  if (status == WT_OK) {
    pthread_mutex_lock(&channel->mutex);
    if (!outbound->done) status = WT_ERR_TIMEOUT;
    outbound->active = 0;
    pthread_cond_broadcast(&channel->condition);
    pthread_mutex_unlock(&channel->mutex);
  } else {
    pthread_mutex_lock(&channel->mutex);
    outbound->active = 0;
    pthread_cond_broadcast(&channel->condition);
    pthread_mutex_unlock(&channel->mutex);
  }
  pthread_mutex_unlock(&channel->send_mutex);
  return status;
}

int32_t wt_tb4_message_channel_recv(wt_tb4_message_channel_t *channel, uint8_t *buffer,
                                    size_t capacity, size_t *out_length) {
  if (channel == NULL || buffer == NULL || out_length == NULL) return WT_ERR_INVALID_ARGUMENT;
  uint64_t deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  pthread_mutex_lock(&channel->mutex);
  while (channel->queue_head == NULL && !channel->closed) {
    uint64_t now = wt_now_us();
    if (now >= deadline) {
      pthread_mutex_unlock(&channel->mutex);
      return WT_ERR_TIMEOUT;
    }
    uint64_t remaining_ms = (deadline - now + 999ULL) / 1000ULL;
    if (remaining_ms > 100U) remaining_ms = 100U;
    (void)wt_wait(channel, (uint32_t)remaining_ms);
  }
  if (channel->closed) {
    pthread_mutex_unlock(&channel->mutex);
    return WT_ERR_CLOSED;
  }
  wt_queued_message_t *message = channel->queue_head;
  if (message->length > capacity) {
    *out_length = message->length;
    pthread_mutex_unlock(&channel->mutex);
    return WT_ERR_BUFFER_TOO_SMALL;
  }
  memcpy(buffer, message->data, message->length);
  *out_length = message->length;
  channel->queue_head = message->next;
  if (channel->queue_head == NULL) channel->queue_tail = NULL;
  channel->queue_count--;
  channel->stats.messages_received++;
  free(message->data);
  free(message);
  pthread_cond_broadcast(&channel->condition);
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

int32_t wt_tb4_message_channel_last_error(void) {
  return wt_last_error;
}

uint16_t wt_tb4_message_channel_local_port(const wt_tb4_message_channel_t *channel) {
  return channel != NULL ? channel->local_port : 0U;
}

int32_t wt_tb4_message_channel_inject_fault(wt_tb4_message_channel_t *channel, int32_t fault,
                                            uint32_t packet_index) {
  if (channel == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&channel->mutex);
  if (channel->closed) {
    pthread_mutex_unlock(&channel->mutex);
    return WT_ERR_CLOSED;
  }
  uint32_t *target = NULL;
  switch (fault) {
    case WT_TB4_FAULT_DROP_DATA: target = &channel->next_faults.drop_data; break;
    case WT_TB4_FAULT_DROP_PARITY: target = &channel->next_faults.drop_parity; break;
    case WT_TB4_FAULT_HOLD_DATA: target = &channel->next_faults.hold_data; break;
    case WT_TB4_FAULT_DUPLICATE_DATA: target = &channel->next_faults.duplicate_data; break;
    case WT_TB4_FAULT_WRONG_TRANSFER_DATA: target = &channel->next_faults.wrong_transfer_data; break;
    case WT_TB4_FAULT_CORRUPT_DATA: target = &channel->next_faults.corrupt_data; break;
    case WT_TB4_FAULT_TRUNCATE_DATA: target = &channel->next_faults.truncate_data; break;
    case WT_TB4_FAULT_SEND_ERROR: target = &channel->next_faults.send_error; break;
    case WT_TB4_FAULT_SEND_ERROR_PERSISTENT: target = &channel->next_faults.send_error_persistent; break;
    default: break;
  }
  if (target == NULL) {
    pthread_mutex_unlock(&channel->mutex);
    return WT_ERR_INVALID_ARGUMENT;
  }
  *target = packet_index;
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

int32_t wt_tb4_message_channel_get_stats(wt_tb4_message_channel_t *channel,
                                         wt_tb4_message_channel_stats_t *out_stats) {
  if (channel == NULL || out_stats == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&channel->mutex);
  *out_stats = channel->stats;
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

void wt_tb4_message_channel_close(wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return;
  pthread_mutex_lock(&channel->mutex);
  if (channel->closed) {
    pthread_mutex_unlock(&channel->mutex);
    return;
  }
  channel->closed = 1;
  if (channel->wake_write >= 0) {
    uint8_t byte = 1U;
    ssize_t ignored = write(channel->wake_write, &byte, 1U);
    (void)ignored;
  }
  pthread_cond_broadcast(&channel->condition);
  pthread_mutex_unlock(&channel->mutex);
  if (channel->receiver_started) {
    pthread_join(channel->receiver_thread, NULL);
    channel->receiver_started = 0;
  }
  pthread_mutex_lock(&channel->mutex);
  wt_clear_inbound(&channel->inbound);
  wt_queued_message_t *message = channel->queue_head;
  while (message != NULL) {
    wt_queued_message_t *next = message->next;
    free(message->data);
    free(message);
    message = next;
  }
  channel->queue_head = NULL;
  channel->queue_tail = NULL;
  channel->queue_count = 0U;
  pthread_mutex_unlock(&channel->mutex);
  if (channel->fd >= 0) {
    close(channel->fd);
    channel->fd = -1;
  }
  if (channel->wake_read >= 0) {
    close(channel->wake_read);
    channel->wake_read = -1;
  }
  if (channel->wake_write >= 0) {
    close(channel->wake_write);
    channel->wake_write = -1;
  }
}

void wt_tb4_message_channel_destroy(wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return;
  wt_tb4_message_channel_close(channel);
  pthread_cond_destroy(&channel->condition);
  pthread_mutex_destroy(&channel->send_mutex);
  pthread_mutex_destroy(&channel->mutex);
  free(channel);
}
