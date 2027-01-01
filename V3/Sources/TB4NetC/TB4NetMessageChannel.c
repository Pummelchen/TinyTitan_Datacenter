#include "TB4NetMessageChannel.h"

#include <CommonCrypto/CommonDigest.h>
#include <CoreFoundation/CoreFoundation.h>
#include <SystemConfiguration/SystemConfiguration.h>
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <ifaddrs.h>
#include <mach/mach.h>
#include <mach/thread_policy.h>
#include <net/bpf.h>
#include <net/ethernet.h>
#include <net/if.h>
#include <net/if_dl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <pthread/qos.h>
#include <sched.h>
#include <stdatomic.h>
#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/sysctl.h>
#include <sys/uio.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__aarch64__)
#include <arm_neon.h>
#endif
#include <math.h>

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
#define WTB4_L2_ETHERTYPE 0x88B5U
#define WTB4_L2_HEADER_SIZE 14U
#define WTB4_L2_READ_BUFFER (512U * 1024U)

/* Permanent per-USB-C-port Thunderbolt hardware identity ("NIC IDs").
 * The ring must never be selected by IP/Wi-Fi/LAN fallback; these MACs are
 * the hardware identity used to validate the selected L2 endpoint. */
typedef struct wt_l2_endpoint {
  const char *ip;
  const char *ifname;
  uint8_t rank;
  uint8_t peer_rank;
  uint8_t mac[6];
} wt_l2_endpoint_t;

static const wt_l2_endpoint_t wt_l2_endpoints[] = {
    {"10.44.12.1", "en2", 0U, 1U, {0x36, 0x8f, 0xa6, 0x58, 0x89, 0x40}}, /* node1 CW -> node2  */
    {"10.44.41.1", "en3", 0U, 3U, {0x36, 0x8f, 0xa6, 0x58, 0x89, 0x44}}, /* node1 CCW -> node4 */
    {"10.44.12.2", "en2", 1U, 0U, {0x36, 0x3d, 0x2f, 0x85, 0x0d, 0x00}}, /* node2 CCW -> node1 */
    {"10.44.23.1", "en3", 1U, 2U, {0x36, 0x3d, 0x2f, 0x85, 0x0d, 0x04}}, /* node2 CW -> node3  */
    {"10.44.23.2", "en2", 2U, 1U, {0x36, 0x48, 0x93, 0xf5, 0xc9, 0x40}}, /* node3 CCW -> node2 */
    {"10.44.34.1", "en3", 2U, 3U, {0x36, 0x48, 0x93, 0xf5, 0xc9, 0x44}}, /* node3 CW -> node4  */
    {"10.44.41.2", "en2", 3U, 0U, {0x36, 0xc7, 0x10, 0xc0, 0x16, 0x00}}, /* node4 CW -> node1  */
    {"10.44.34.2", "en3", 3U, 2U, {0x36, 0xc7, 0x10, 0xc0, 0x16, 0x04}}, /* node4 CCW -> node3 */
};

static const wt_l2_endpoint_t *wt_l2_find(const char *ip) {
  for (size_t i = 0U; i < sizeof(wt_l2_endpoints) / sizeof(wt_l2_endpoints[0]); i++) {
    if (strcmp(wt_l2_endpoints[i].ip, ip) == 0) return &wt_l2_endpoints[i];
  }
  return NULL;
}

static const wt_l2_endpoint_t *wt_l2_find_mac(const uint8_t mac[6]) {
  for (size_t i = 0U; i < sizeof(wt_l2_endpoints) / sizeof(wt_l2_endpoints[0]); i++) {
    if (memcmp(wt_l2_endpoints[i].mac, mac, 6U) == 0) return &wt_l2_endpoints[i];
  }
  return NULL;
}

static int wt_l2_format_frame(uint8_t *frame, size_t capacity, const uint8_t dst[6],
                              const uint8_t src[6], const uint8_t *payload, size_t length) {
  if (frame == NULL || payload == NULL || capacity < WTB4_L2_HEADER_SIZE ||
      length > capacity - WTB4_L2_HEADER_SIZE) {
    return -1;
  }
  memcpy(frame, dst, 6);
  memcpy(frame + 6, src, 6);
  frame[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
  frame[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
  memcpy(frame + WTB4_L2_HEADER_SIZE, payload, length);
  return (int)(WTB4_L2_HEADER_SIZE + length);
}
#define WTB4_DEFAULT_CHUNK_SIZE 8832U
#define WTB4_MAX_LANES 8U
#define WTB4_FLAG_DATA 0x01U
#define WTB4_FLAG_PARITY 0x02U
#define WTB4_FLAG_START 0x04U
#define WTB4_FLAG_READY 0x08U
#define WTB4_FLAG_NACK 0x10U
#define WTB4_FLAG_DONE 0x20U
#define WTB4_FLAG_FIN 0x40U
#define WTB4_FLAG_INLINE 0x80U
#define WT_NONE_U32 0xFFFFFFFFU
#define WT_MAX_NACKS 2048U
#define WT_BULK_WINDOW_PACKETS 32U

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
  uint32_t drop_fin;
  uint32_t drop_nack;
  uint32_t duplicate_nack;
  uint32_t drop_ready;
  uint32_t drop_done;
  uint32_t send_error_replay;
  uint32_t delay_fin;
  uint32_t send_error_fin;
  uint32_t delay_done;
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
  int from_pool;
  struct wt_queued_message *next;
} wt_queued_message_t;

#define WT_INLINE_POOL_SLOTS 32U
#define WT_INLINE_TX_SLOTS 16U
#define WT_INLINE_RETRY_US 2000ULL
#define WT_INLINE_DUP_RING 32U

typedef struct wt_inline_tx_slot {
  int active;
  atomic_uint_least32_t done;
  uint32_t transfer_id;
  size_t frame_len;
  uint64_t sent_us;
  uint64_t deadline_us;
  wtb4_done_payload_t done_payload;
} wt_inline_tx_slot_t;

typedef struct wt_outbound_message {
  int active;
  uint32_t transfer_id;
  const uint8_t *data;
  size_t length;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t total_packets;
  uint32_t window_start;
  uint32_t window_end;
  uint32_t window_serial;
  int window_credit;
  uint64_t last_data_sent_us;
  int ready;
  int done;
  wtb4_done_payload_t done_payload;
  uint64_t retransmits;
  wt_message_faults_t faults;
} wt_outbound_message_t;

enum wt_transport_kind {
  WT_TRANSPORT_L2 = 0,
  WT_TRANSPORT_UNIX = 1,
};

struct wt_tb4_message_channel {
  int fd;
  u_int bpf_buffer_length;
  int wake_read;
  int wake_write;
  uint16_t local_port;
  uint16_t peer_port;
  enum wt_transport_kind transport;
  char ifname[IFNAMSIZ];
  uint8_t local_mac[6];
  uint8_t peer_mac[6];
  char unix_path[108];
  struct sockaddr_un peer_unix;
  socklen_t peer_unix_length;
  char local_ip[INET_ADDRSTRLEN];
  char peer_ip[INET_ADDRSTRLEN];
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t timeout_ms;
  uint32_t max_message_bytes;
  uint32_t max_queued_messages;
  pthread_t receiver_thread;
  int32_t receiver_affinity_tag;
  int receiver_started;
  pthread_mutex_t mutex;
  pthread_cond_t condition;
  pthread_mutex_t send_mutex;
  pthread_mutex_t lifecycle_mutex;
  atomic_int closed;
  int close_completed;
  /* Guarded by mutex. UINT64_MAX denotes an indefinitely sleeping receiver. */
  uint64_t receiver_poll_deadline;
  int terminal_status;
  int terminal_errno;
  uint64_t timeout_poison_events;
  uint64_t io_poison_events;
  uint64_t protocol_poison_events;
  uint64_t overlapping_start_packets;
  wt_inbound_message_t inbound;
  wt_outbound_message_t outbound;
  wt_queued_message_t *queue_head;
  wt_queued_message_t *queue_tail;
  uint32_t queue_count;
  uint32_t cond_waiters;
  uint32_t inline_pool_cursor;
  wt_queued_message_t inline_nodes[WT_INLINE_POOL_SLOTS];
  uint8_t inline_bufs[WT_INLINE_POOL_SLOTS][WTB4_DEFAULT_CHUNK_SIZE];
  uint32_t inline_tx_head;
  uint32_t inline_tx_count;
  wt_inline_tx_slot_t inline_tx_slots[WT_INLINE_TX_SLOTS];
  uint8_t inline_tx_frames[WT_INLINE_TX_SLOTS]
                          [WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE + WTB4_DEFAULT_CHUNK_SIZE];
  uint32_t inline_dup_cursor;
  uint32_t inline_dup_ids[WT_INLINE_DUP_RING];
  uint64_t inline_dup_lens[WT_INLINE_DUP_RING];
  atomic_uint_least32_t rx_queued;
  atomic_uint_least32_t tx_done;
  atomic_uint_least32_t piggyback_ack_id;
  atomic_uint_least32_t unacked_inline_count;
  uint64_t bpf_spin_us;
  uint64_t fg_spin_us;
  int piggyback_enabled;
  int trace_io;
  uint32_t last_completed_id;
  uint64_t last_completed_bytes;
  uint64_t last_completed_fec;
  uint32_t last_contiguous_inline_id;
  wt_message_faults_t next_faults;
  wt_tb4_message_channel_stats_t stats;
};

static pthread_key_t wt_last_error_key;
static int wt_key_status;
static pthread_once_t wt_last_error_once = PTHREAD_ONCE_INIT;

static void wt_init_last_error_key(void) {
  wt_key_status = pthread_key_create(&wt_last_error_key, NULL);
}

static int32_t wt_get_last_error(void) {
  if (pthread_once(&wt_last_error_once, wt_init_last_error_key) != 0 || wt_key_status != 0)
    return EIO;
  return (int32_t)(intptr_t)pthread_getspecific(wt_last_error_key);
}

static void wt_set_last_error(int32_t error) {
  if (pthread_once(&wt_last_error_once, wt_init_last_error_key) != 0 || wt_key_status != 0 ||
      pthread_setspecific(wt_last_error_key, (const void *)(intptr_t)error) != 0) {
    errno = error;
  }
}

static int wt_io_failure(int error) {
  wt_set_last_error(error != 0 ? error : EIO);
  return WT_ERR_IO;
}

static uint64_t wt_now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t wt_crc32c_partial(uint32_t crc, const uint8_t *buf, size_t len) {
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
  return crc;
}

static uint32_t wt_crc32c(const uint8_t *buf, size_t len) {
  return ~wt_crc32c_partial(0xFFFFFFFFU, buf, len);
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
  static const uint8_t zero4[4] = {0, 0, 0, 0};
  uint32_t crc = wt_crc32c_partial(0xFFFFFFFFU, packet, 24U);
  crc = wt_crc32c_partial(crc, zero4, 4U);
  crc = ~wt_crc32c_partial(crc, packet + 28U, length - 28U);
  if (crc != header.crc32c) return 0;
  *out_header = header;
  return 1;
}

static int wt_set_nonblocking(int fd) {
  int flags = fcntl(fd, F_GETFL, 0);
  return flags >= 0 && fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0;
}

static uint32_t wt_bulk_window_packets(uint32_t fec_k) {
  return fec_k <= WT_BULK_WINDOW_PACKETS ? (WT_BULK_WINDOW_PACKETS / fec_k) * fec_k : fec_k;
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
  faults->drop_fin = WT_NONE_U32;
  faults->drop_nack = WT_NONE_U32;
  faults->duplicate_nack = WT_NONE_U32;
  faults->drop_ready = WT_NONE_U32;
  faults->drop_done = WT_NONE_U32;
  faults->send_error_replay = 0U;
  faults->delay_fin = 0U;
  faults->send_error_fin = 0U;
  faults->delay_done = 0U;
}

const char *wt_tb4_message_channel_trace_kind(uint32_t flags) {
  switch (flags) {
    case WTB4_FLAG_DATA:
      return "DATA";
    case WTB4_FLAG_PARITY:
      return "PARITY";
    case WTB4_FLAG_START:
      return "START";
    case WTB4_FLAG_READY:
      return "READY";
    case WTB4_FLAG_NACK:
      return "NACK";
    case WTB4_FLAG_DONE:
      return "DONE";
    case WTB4_FLAG_FIN:
      return "FIN";
    case WTB4_FLAG_INLINE:
      return "INLINE";
    default:
      return "UNKNOWN";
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
  if (channel->transport == WT_TRANSPORT_L2) {
    fprintf(stderr, "TB4IO source l2 ifname=%s ip=%s present=%d\n", channel->ifname,
            channel->local_ip, wt_tb4_message_channel_trace_address_present(channel->local_ip));
    return;
  }
  fprintf(stderr, "TB4IO source unix path=%s\n", channel->unix_path);
}

static int wt_wait(wt_tb4_message_channel_t *channel, uint32_t milliseconds);

static int wt_transient_send_error(int error) {
  return error == EADDRNOTAVAIL || error == EHOSTUNREACH || error == EAGAIN ||
         error == EWOULDBLOCK || error == ENOBUFS || error == ENETDOWN;
}

static int wt_channel_status_locked(wt_tb4_message_channel_t *channel) {
  if (channel->closed) return WT_ERR_CLOSED;
  return channel->terminal_status == WT_ERR_IO ? wt_io_failure(channel->terminal_errno)
                                               : channel->terminal_status;
}

static int wt_send_datagram(wt_tb4_message_channel_t *channel, const uint8_t *packet,
                            size_t length) {
  int status = wt_channel_status_locked(channel);
  if (status != WT_OK) return status;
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
        if (channel->transport == WT_TRANSPORT_L2) {
          uint8_t frame[WTB4_L2_HEADER_SIZE + WTB4_MAX_PKT];
          int frame_length = wt_l2_format_frame(frame, sizeof(frame), channel->peer_mac,
                                                channel->local_mac, packet, length);
          if (frame_length < 0) {
            written = -1;
            errno = EINVAL;
          } else {
            written = write(channel->fd, frame, (size_t)frame_length);
          }
        } else {
          written = sendto(channel->fd, packet, length, 0, (struct sockaddr *)&channel->peer_unix,
                           channel->peer_unix_length);
        }
      } while (written < 0 && errno == EINTR && !channel->closed);
    }
    if (written >= 0) {
      /* BPF reports the padded frame length, which can exceed the bytes we
       * supplied.  A short write, however, is still a failure. */
      if (channel->transport == WT_TRANSPORT_L2) {
        size_t expected = (size_t)WTB4_L2_HEADER_SIZE + length;
        return (size_t)written >= expected ? WT_OK : wt_io_failure(EIO);
      }
      if ((size_t)written != length && getenv("TTDD_TB4_TRACE_IO") != NULL) {
        fprintf(stderr, "TB4IO short write transport=%s ifname=%s requested=%zu written=%zd\n",
                channel->transport == WT_TRANSPORT_L2 ? "l2" : "unix", channel->ifname, length,
                written);
      }
      return (size_t)written == length ? WT_OK : wt_io_failure(EIO);
    }
    int error = errno;
    if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
      fprintf(stderr, "TB4IO write failure transport=%s ifname=%s bytes=%zu errno=%d\n",
              channel->transport == WT_TRANSPORT_L2 ? "l2" : "unix", channel->ifname, length,
              error);
    }
    int transient = wt_transient_send_error(error) ||
                    (channel->transport == WT_TRANSPORT_UNIX && error == ENOENT);
    if (transient && retry_deadline == 0) {
      retry_deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
    }
    if (getenv("TTDD_TB4_TRACE_IO") != NULL && (!transient || retry_count == 0)) {
      wtb4_hdr_t header;
      memset(&header, 0, sizeof(header));
      if (length >= WTB4_HDR_SIZE) memcpy(&header, packet, WTB4_HDR_SIZE);
      fprintf(stderr,
              "TB4IO send errno=%d transport=%s peer=%s:%u bytes=%zu operation=%s transfer=%u "
              "packet=%u\n",
              error, channel->transport == WT_TRANSPORT_L2 ? "l2" : "unix", channel->peer_ip,
              (unsigned int)channel->peer_port, length,
              wt_tb4_message_channel_trace_kind(header.flags), header.transfer_id,
              header.packet_index);
      wt_trace_source_address(channel);
    }
    if (transient && !channel->closed) {
      uint64_t now = wt_now_us();
      if (now < retry_deadline) {
        retry_count++;
        if (retry_deadline - now >= 1000ULL) (void)wt_wait(channel, 1U);
        status = wt_channel_status_locked(channel);
        if (status != WT_OK) return status;
        if (wt_now_us() < retry_deadline) continue;
      }
    }
    return error == EAGAIN || error == EWOULDBLOCK ? WT_ERR_TIMEOUT : wt_io_failure(error);
  }
}

static int wt_send_control_ex(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                              uint32_t flags, const void *payload, size_t payload_len,
                              uint32_t reserved, uint32_t packet_index, uint32_t stripe_id) {
  if (flags == WTB4_FLAG_FIN && channel->outbound.faults.drop_fin == reserved) {
    channel->outbound.faults.drop_fin = WT_NONE_U32;
    return WT_OK;
  }
  if (flags == WTB4_FLAG_FIN && channel->outbound.faults.send_error_fin != 0U) {
    int error = (int)channel->outbound.faults.send_error_fin;
    channel->outbound.faults.send_error_fin = 0U;
    return wt_io_failure(error);
  }
  if (flags == WTB4_FLAG_READY && channel->next_faults.drop_ready != WT_NONE_U32) {
    channel->next_faults.drop_ready = WT_NONE_U32;
    return WT_OK;
  }
  if (flags == WTB4_FLAG_DONE && channel->next_faults.drop_done != WT_NONE_U32) {
    channel->next_faults.drop_done = WT_NONE_U32;
    return WT_OK;
  }
  if (flags == WTB4_FLAG_NACK && channel->next_faults.drop_nack != WT_NONE_U32) {
    channel->next_faults.drop_nack = WT_NONE_U32;
    return WT_OK;
  }
  if (flags == WTB4_FLAG_NACK && channel->next_faults.duplicate_nack != WT_NONE_U32) {
    channel->next_faults.duplicate_nack = WT_NONE_U32;
    int first = wt_send_control_ex(channel, transfer_id, flags, payload, payload_len, reserved,
                                   packet_index, stripe_id);
    if (first != WT_OK) return first;
    return wt_send_control_ex(channel, transfer_id, flags, payload, payload_len, reserved,
                              packet_index, stripe_id);
  }
  if (channel->transport == WT_TRANSPORT_L2 &&
      channel->outbound.faults.send_error_persistent == 0U &&
      channel->outbound.faults.send_error == WT_NONE_U32) {
    uint8_t frame[WTB4_L2_HEADER_SIZE + WTB4_MAX_PKT];
    memcpy(frame, channel->peer_mac, 6U);
    memcpy(frame + 6U, channel->local_mac, 6U);
    frame[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
    frame[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
    uint8_t *packet = frame + WTB4_L2_HEADER_SIZE;
    wtb4_hdr_t header;
    memset(&header, 0, sizeof(header));
    header.transfer_id = transfer_id;
    header.packet_index = packet_index;
    header.stripe_id = stripe_id;
    header.flags = flags;
    header.reserved = reserved;
    if (payload_len > 0U) memcpy(packet + WTB4_HDR_SIZE, payload, payload_len);
    wt_seal_packet(packet, &header, payload_len);
    size_t frame_len = WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE + payload_len;
    ssize_t written;
    do {
      written = write(channel->fd, frame, frame_len);
    } while (written < 0 && errno == EINTR && !channel->closed);
    if (written >= 0) return (size_t)written >= frame_len ? WT_OK : wt_io_failure(EIO);
  }
  uint8_t packet[WTB4_MAX_PKT];
  wtb4_hdr_t header;
  memset(&header, 0, sizeof(header));
  header.transfer_id = transfer_id;
  header.packet_index = packet_index;
  header.stripe_id = stripe_id;
  header.flags = flags;
  header.reserved = reserved;
  if (payload_len > 0U) memcpy(packet + WTB4_HDR_SIZE, payload, payload_len);
  wt_seal_packet(packet, &header, payload_len);
  return wt_send_datagram(channel, packet, WTB4_HDR_SIZE + payload_len);
}

static int wt_send_control(wt_tb4_message_channel_t *channel, uint32_t transfer_id, uint32_t flags,
                           const void *payload, size_t payload_len, uint32_t reserved) {
  return wt_send_control_ex(channel, transfer_id, flags, payload, payload_len, reserved, 0U, 0U);
}

static int wt_send_window_fin(wt_tb4_message_channel_t *channel,
                              const wt_outbound_message_t *outbound) {
  return wt_send_control_ex(channel, outbound->transfer_id, WTB4_FLAG_FIN, NULL, 0U,
                            outbound->window_serial, outbound->window_start, outbound->window_end);
}

static int wt_send_outbound_fin(wt_tb4_message_channel_t *channel, wt_outbound_message_t *outbound,
                                int windowed) {
  int status = wt_channel_status_locked(channel);
  if (status != WT_OK) return status;
  if (outbound->done) return WT_OK;
  status = windowed ? wt_send_window_fin(channel, outbound)
                    : wt_send_control(channel, outbound->transfer_id, WTB4_FLAG_FIN, NULL, 0U, 0U);
  if (status == WT_OK && outbound->last_data_sent_us != 0U) {
    channel->stats.last_fin_delay_us = wt_now_us() - outbound->last_data_sent_us;
  }
  return status;
}

static int wt_send_parity(wt_tb4_message_channel_t *channel, uint32_t transfer_id, uint32_t stripe,
                          uint32_t fec_k, const uint8_t *payload, size_t payload_len) {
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
  if (channel->next_faults.delay_done != 0U) {
    useconds_t delay = (useconds_t)channel->next_faults.delay_done;
    channel->next_faults.delay_done = 0U;
    usleep(delay);
  }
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
  memcpy(recovered, inbound->parity + (size_t)stripe_id * inbound->chunk_size, inbound->chunk_size);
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
  atomic_store_explicit(&channel->rx_queued, channel->queue_count, memory_order_release);
  if (channel->queue_count > channel->stats.queue_high_watermark) {
    channel->stats.queue_high_watermark = channel->queue_count;
  }
  channel->last_completed_id = inbound->transfer_id;
  channel->last_completed_bytes = inbound->total_bytes;
  channel->last_completed_fec = inbound->fec_recovered;
  channel->last_contiguous_inline_id = inbound->transfer_id;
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
    } else {
      channel->overlapping_start_packets++;
      channel->stats.wrong_transfer_packets++;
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
  if (header->stripe_id >= inbound->total_stripes || header->packet_index != header->stripe_id ||
      header->stripe_pos != inbound->fec_k || header->payload_len != inbound->chunk_size) {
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

static void wt_notify_waiters(wt_tb4_message_channel_t *channel) {
  if (channel->cond_waiters > 0U) {
    pthread_cond_broadcast(&channel->condition);
  }
}

static int wt_inline_transfer_is_forward_gap(uint32_t last_completed_id, uint32_t candidate_id) {
  if (candidate_id == 0U || candidate_id == last_completed_id) return 0;
  uint32_t delta = candidate_id - last_completed_id;
  /* Handle wraparound across 0 (which is skipped by transfer_id allocation). */
  if (last_completed_id != 0U && candidate_id < last_completed_id) {
    delta = (UINT32_MAX - last_completed_id) + candidate_id;
  }
  return delta > 1U && delta <= WT_INLINE_TX_SLOTS;
}

static int wt_handle_inline(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                            const uint8_t *payload, uint64_t *out_done_bytes) {
  int is_next = wt_tb4_message_channel_inline_transfer_is_next(channel->last_completed_id,
                                                               header->transfer_id);
  int is_forward_gap = 0;
  if (!is_next) {
    if (header->transfer_id == 0U) return 0;
    if (channel->last_completed_id == header->transfer_id) {
      *out_done_bytes = channel->last_completed_bytes;
      return 1;
    }
    for (uint32_t d = 0; d < WT_INLINE_DUP_RING; d++) {
      if (channel->inline_dup_ids[d] == header->transfer_id) {
        *out_done_bytes = channel->inline_dup_lens[d];
        return 1;
      }
    }
    /* Resynchronize on a small bounded forward gap (e.g. peer aborted a failed
     * inline write after consuming an ID) instead of wedging all future INLINEs. */
    if (!wt_inline_transfer_is_forward_gap(channel->last_completed_id, header->transfer_id)) {
      return 0;
    }
    is_forward_gap = 1;
    channel->stats.wrong_transfer_packets++;
    atomic_store_explicit(&channel->piggyback_ack_id, 0U, memory_order_release);
    atomic_store_explicit(&channel->unacked_inline_count, 0U, memory_order_release);
  }
  size_t length = (size_t)header->payload_len;
  if (length > channel->max_message_bytes) {
    channel->stats.malformed_packets++;
    return 0;
  }
  if (channel->queue_count >= channel->max_queued_messages) {
    return 0;
  }
  wt_queued_message_t *message = NULL;
  if (length <= WTB4_DEFAULT_CHUNK_SIZE && channel->queue_count < WT_INLINE_POOL_SLOTS) {
    for (uint32_t probe = 0U; probe < WT_INLINE_POOL_SLOTS; probe++) {
      uint32_t idx = (channel->inline_pool_cursor + probe) & (WT_INLINE_POOL_SLOTS - 1U);
      if (!channel->inline_nodes[idx].from_pool) {
        channel->inline_pool_cursor = (idx + 1U) & (WT_INLINE_POOL_SLOTS - 1U);
        message = &channel->inline_nodes[idx];
        message->data = channel->inline_bufs[idx];
        message->from_pool = 1;
        message->next = NULL;
        break;
      }
    }
  }
  if (message == NULL) {
    message = (wt_queued_message_t *)calloc(1U, sizeof(*message));
    uint8_t *copy = length > 0U ? (uint8_t *)malloc(length) : NULL;
    if (message == NULL || (length > 0U && copy == NULL)) {
      free(copy);
      free(message);
      return 0;
    }
    message->data = copy;
    message->from_pool = 0;
  }
  if (length > 0U) memcpy(message->data, payload, length);
  message->length = length;
  message->transfer_id = header->transfer_id;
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
  channel->last_completed_id = header->transfer_id;
  channel->last_completed_bytes = (uint64_t)length;
  channel->last_completed_fec = 0U;
  if (is_next && channel->last_contiguous_inline_id + 1U == header->transfer_id) {
    channel->last_contiguous_inline_id = header->transfer_id;
  } else if (is_next && channel->last_contiguous_inline_id == UINT32_MAX &&
             header->transfer_id == 1U) {
    channel->last_contiguous_inline_id = 1U;
  }
  uint32_t dc = channel->inline_dup_cursor & (WT_INLINE_DUP_RING - 1U);
  channel->inline_dup_ids[dc] = header->transfer_id;
  channel->inline_dup_lens[dc] = (uint64_t)length;
  channel->inline_dup_cursor = (dc + 1U) & (WT_INLINE_DUP_RING - 1U);
  channel->stats.last_sha256_ok = 1;
  int emit_standalone_done = 1;
  /* Piggyback cumulative ACKs are emitted ONLY while inline IDs are contiguous
   * from last_contiguous_inline_id; after any forward gap, force exact standalone DONE. */
  if (!is_forward_gap && channel->last_contiguous_inline_id == header->transfer_id &&
      channel->piggyback_enabled && channel->bpf_spin_us && channel->transport == WT_TRANSPORT_L2) {
    atomic_store_explicit(&channel->piggyback_ack_id, header->transfer_id, memory_order_release);
    uint32_t pending =
        atomic_fetch_add_explicit(&channel->unacked_inline_count, 1U, memory_order_acq_rel) + 1U;
    if (pending < 6U) {
      emit_standalone_done = 0;
    } else {
      atomic_store_explicit(&channel->unacked_inline_count, 0U, memory_order_release);
    }
  }
  atomic_store_explicit(&channel->rx_queued, channel->queue_count, memory_order_release);
  wt_notify_waiters(channel);
  *out_done_bytes = (uint64_t)length;
  return emit_standalone_done;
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
  uint32_t start = 0U;
  uint32_t end = inbound->total_packets;
  int windowed = inbound->total_packets > WT_BULK_WINDOW_PACKETS;
  if (windowed) {
    start = header->packet_index;
    end = header->stripe_id;
    uint32_t window_packets = wt_bulk_window_packets(inbound->fec_k);
    uint32_t expected_end = start + window_packets;
    if (expected_end > inbound->total_packets || expected_end < start) {
      expected_end = inbound->total_packets;
    }
    if (start % window_packets != 0U || end != expected_end || start >= end ||
        header->reserved == 0U) {
      channel->stats.malformed_packets++;
      return;
    }
  }
  uint32_t missing[WT_MAX_NACKS];
  uint32_t count = 0U;
  for (uint32_t index = start; index < end && count < WT_MAX_NACKS; index++) {
    if (!inbound->received[index]) missing[count++] = index;
  }
  if (count > 0U || windowed) {
    (void)wt_send_control_ex(channel, header->transfer_id, WTB4_FLAG_NACK, missing,
                             (size_t)count * sizeof(uint32_t), count, start, end);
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
  if (!apply_faults) {
    if (outbound->faults.send_error_replay != 0U) {
      outbound->faults.send_error_persistent = outbound->faults.send_error_replay;
    }
    return wt_send_datagram(channel, packet, packet_length);
  }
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
  int windowed = outbound->total_packets > WT_BULK_WINDOW_PACKETS;
  if (count > WT_MAX_NACKS || header->payload_len != count * sizeof(uint32_t) ||
      (!windowed && count == 0U) || (windowed && count > wt_bulk_window_packets(outbound->fec_k))) {
    channel->stats.malformed_packets++;
    return;
  }
  if (windowed && (header->packet_index != outbound->window_start ||
                   header->stripe_id != outbound->window_end)) {
    return;
  }
  if (windowed && count == 0U) {
    if (!outbound->window_credit) {
      outbound->window_credit = 1;
      channel->stats.window_credits++;
    }
    return;
  }
  uint8_t scratch[WTB4_MAX_PKT];
  uint32_t indices[WT_MAX_NACKS];
  for (uint32_t position = 0U; position < count; position++) {
    uint32_t index;
    memcpy(&index, payload + (size_t)position * sizeof(index), sizeof(index));
    if (index >= outbound->total_packets ||
        (windowed && (index < outbound->window_start || index >= outbound->window_end))) {
      channel->stats.malformed_packets++;
      return;
    }
    indices[position] = index;
  }
  for (uint32_t position = 0U; position < count; position++) {
    int replay_status = wt_send_data_packet(channel, indices[position], 0, scratch, NULL);
    if (replay_status != WT_OK) {
      channel->terminal_status = replay_status;
      channel->terminal_errno = replay_status == WT_ERR_IO ? wt_get_last_error() : 0;
      if (replay_status == WT_ERR_IO) channel->io_poison_events++;
      else if (replay_status == WT_ERR_TIMEOUT) channel->timeout_poison_events++;
      wt_notify_waiters(channel);
      return;
    }
    outbound->retransmits++;
    channel->stats.retransmits++;
  }
}

static int wt_source_is_peer(const wt_tb4_message_channel_t *channel, const uint8_t source_mac[6]) {
  if (channel->transport != WT_TRANSPORT_L2) return 1;
  return memcmp(source_mac, channel->peer_mac, 6U) == 0;
}

static int wt_inline_slots_contiguous_through(const wt_tb4_message_channel_t *channel,
                                              uint32_t ack_id) {
  if (ack_id == 0U || channel->inline_tx_count == 0U) return 0;
  uint32_t prev_id = 0U;
  int saw_target = 0;
  for (uint32_t offset = 0U; offset < channel->inline_tx_count; offset++) {
    uint32_t idx = (channel->inline_tx_head + offset) & (WT_INLINE_TX_SLOTS - 1U);
    const wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[idx];
    if (!slot->active || slot->transfer_id == 0U) return 0;
    if (prev_id != 0U &&
        !wt_tb4_message_channel_inline_transfer_is_next(prev_id, slot->transfer_id)) {
      return 0;
    }
    prev_id = slot->transfer_id;
    if (slot->transfer_id == ack_id) {
      saw_target = 1;
      break;
    }
  }
  return saw_target;
}

static int wt_handle_packet_verified(wt_tb4_message_channel_t *channel, const wtb4_hdr_t *header,
                                     const uint8_t *payload, size_t length,
                                     uint32_t *out_inline_done_id,
                                     uint64_t *out_inline_done_bytes) {
  if (channel->trace_io) {
    fprintf(stderr, "TB4IO recv ifname=%s flags=%s transfer=%u packet=%u len=%zu\n",
            channel->ifname, wt_tb4_message_channel_trace_kind(header->flags), header->transfer_id,
            header->packet_index, length);
  }
  uint32_t flags = header->flags;
  if ((flags & WTB4_FLAG_READY) != 0U) {
    if (!channel->outbound.active || channel->outbound.transfer_id != header->transfer_id) return 0;
    if (header->payload_len != sizeof(wtb4_ready_payload_t)) {
      channel->stats.malformed_packets++;
      return 0;
    }
    wtb4_ready_payload_t ready;
    memcpy(&ready, payload, sizeof(ready));
    if (ready.lanes != 1U || ready.lane_ports[0] != channel->peer_port) {
      channel->stats.malformed_packets++;
      return 0;
    }
    channel->outbound.ready = 1;
    wt_notify_waiters(channel);
    return 0;
  }
  if ((flags & WTB4_FLAG_DONE) != 0U) {
    if (header->payload_len != sizeof(wtb4_done_payload_t)) {
      channel->stats.malformed_packets++;
      return 0;
    }
    int matched_inline = 0;
    int cumulative_ok =
        (header->reserved == 1U) && wt_inline_slots_contiguous_through(channel, header->transfer_id);
    for (uint32_t s = 0U; s < WT_INLINE_TX_SLOTS; s++) {
      wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[s];
      if (!slot->active) continue;
      if (slot->transfer_id == header->transfer_id ||
          (cumulative_ok && slot->transfer_id != 0U &&
           (int32_t)(header->transfer_id - slot->transfer_id) >= 0)) {
        memcpy(&slot->done_payload, payload, sizeof(wtb4_done_payload_t));
        atomic_store_explicit(&slot->done, 1U, memory_order_release);
        matched_inline = 1;
      }
    }
    if (matched_inline) {
      wt_notify_waiters(channel);
      return 0;
    }
    if (!channel->outbound.active || channel->outbound.transfer_id != header->transfer_id) return 0;
    memcpy(&channel->outbound.done_payload, payload, sizeof(wtb4_done_payload_t));
    channel->outbound.done = 1;
    atomic_store_explicit(&channel->tx_done, 1U, memory_order_release);
    wt_notify_waiters(channel);
    return 0;
  }
  if ((flags & WTB4_FLAG_NACK) != 0U) {
    if (!channel->outbound.active || channel->outbound.transfer_id != header->transfer_id) return 0;
    wt_handle_nack(channel, header, payload);
    wt_notify_waiters(channel);
    return 0;
  }
  if ((flags & WTB4_FLAG_INLINE) != 0U) {
    if (header->reserved != 0U) {
      uint32_t ack_id = header->reserved;
      int cumulative_ok = wt_inline_slots_contiguous_through(channel, ack_id);
      int woke = 0;
      for (uint32_t s = 0U; s < WT_INLINE_TX_SLOTS; s++) {
        wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[s];
        if (slot->active && atomic_load_explicit(&slot->done, memory_order_relaxed) == 0U &&
            slot->transfer_id != 0U &&
            (slot->transfer_id == ack_id ||
             (cumulative_ok && (int32_t)(ack_id - slot->transfer_id) >= 0))) {
          slot->done_payload.sha256_ok = 1U;
          atomic_store_explicit(&slot->done, 1U, memory_order_release);
          woke = 1;
        }
      }
      if (woke) wt_notify_waiters(channel);
    }
    if (wt_handle_inline(channel, header, payload, out_inline_done_bytes)) {
      *out_inline_done_id = header->transfer_id;
      return 1;
    }
    return 0;
  }
  if ((flags & WTB4_FLAG_START) != 0U) {
    wt_handle_start(channel, header, payload);
    return 0;
  }
  if ((flags & WTB4_FLAG_FIN) != 0U) {
    if (channel->inbound.active && channel->inbound.transfer_id != header->transfer_id) {
      channel->stats.wrong_transfer_packets++;
    } else {
      wt_handle_fin(channel, header);
    }
    return 0;
  }
  if (!channel->inbound.active) return 0;
  if (channel->inbound.transfer_id != header->transfer_id) {
    channel->stats.wrong_transfer_packets++;
    return 0;
  }
  if ((flags & WTB4_FLAG_DATA) != 0U && (flags & WTB4_FLAG_PARITY) == 0U) {
    wt_handle_data(channel, header, payload);
  } else if ((flags & WTB4_FLAG_PARITY) != 0U && (flags & WTB4_FLAG_DATA) == 0U) {
    wt_handle_parity(channel, header, payload);
  } else {
    channel->stats.malformed_packets++;
  }
  return 0;
}

static void wt_process_packet_unlocked(wt_tb4_message_channel_t *channel, const uint8_t *body,
                                       size_t body_length, int *out_closed,
                                       int *out_was_inbound_data) {
  wtb4_hdr_t header;
  if (!wt_verify_packet(body, body_length, &header)) {
    pthread_mutex_lock(&channel->mutex);
    *out_closed = channel->closed;
    if (!*out_closed) channel->stats.malformed_packets++;
    pthread_mutex_unlock(&channel->mutex);
    return;
  }
  if ((header.flags & (WTB4_FLAG_INLINE | WTB4_FLAG_DATA | WTB4_FLAG_START)) != 0U) {
    *out_was_inbound_data = 1;
  }
  uint32_t inline_done_id = 0U;
  uint64_t inline_done_bytes = 0ULL;
  int send_inline_done = 0;
  int fast_l2_done = 0;
  pthread_mutex_lock(&channel->mutex);
  *out_closed = channel->closed;
  if (!*out_closed) {
    send_inline_done =
        wt_handle_packet_verified(channel, &header, body + WTB4_HDR_SIZE, header.payload_len,
                                  &inline_done_id, &inline_done_bytes);
    if (send_inline_done) {
      fast_l2_done = channel->transport == WT_TRANSPORT_L2 &&
                     channel->outbound.faults.send_error_persistent == 0U &&
                     channel->outbound.faults.send_error == WT_NONE_U32;
    }
  }
  pthread_mutex_unlock(&channel->mutex);
  if (send_inline_done && !*out_closed) {
    wtb4_done_payload_t done;
    done.received_bytes = inline_done_bytes;
    done.elapsed_us = 0U;
    done.fec_recovered = 0U;
    done.sha256_ok = 1U;
    done.reserved = 0U;
    if (fast_l2_done) {
      uint8_t done_frame[WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE + sizeof(wtb4_done_payload_t)];
      memcpy(done_frame, channel->peer_mac, 6U);
      memcpy(done_frame + 6U, channel->local_mac, 6U);
      done_frame[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
      done_frame[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
      wtb4_hdr_t dhdr;
      memset(&dhdr, 0, sizeof(dhdr));
      dhdr.transfer_id = inline_done_id;
      dhdr.flags = WTB4_FLAG_DONE;
      dhdr.reserved =
          (inline_done_id == atomic_load_explicit(&channel->piggyback_ack_id, memory_order_relaxed))
              ? 1U
              : 0U;
      memcpy(done_frame + WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE, &done, sizeof(done));
      wt_seal_packet(done_frame + WTB4_L2_HEADER_SIZE, &dhdr, sizeof(done));
      ssize_t w;
      do {
        w = write(channel->fd, done_frame, sizeof(done_frame));
      } while (w < 0 && errno == EINTR && !channel->closed);
      if (channel->trace_io) {
        fprintf(stderr, "TB4IO inline-done ifname=%s transfer=%u written=%zd errno=%d\n",
                channel->ifname, inline_done_id, w, w < 0 ? errno : 0);
      }
    } else {
      pthread_mutex_lock(&channel->mutex);
      if (!channel->closed) {
        (void)wt_send_control(channel, inline_done_id, WTB4_FLAG_DONE, &done, sizeof(done), 0U);
      }
      pthread_mutex_unlock(&channel->mutex);
    }
  }
}

/* The receiver owns the retry clock. A sender can be waiting on an entirely
 * different channel after its first write (in particular during handshake).
 * Never take send_mutex here: a window-full sender holds it while waiting. */
static int wt_service_receiver_timers(wt_tb4_message_channel_t *channel, int will_poll) {
  uint64_t deadline = UINT64_MAX;
  pthread_mutex_lock(&channel->mutex);
  uint64_t now = wt_now_us();
  wt_inbound_message_t *inbound = &channel->inbound;
  if (inbound->active && inbound->received_count != inbound->total_packets) {
    deadline = inbound->last_activity_us + (uint64_t)channel->timeout_ms * 1000ULL;
  }
  if (channel->transport == WT_TRANSPORT_L2 && wt_channel_status_locked(channel) == WT_OK) {
    for (uint32_t i = 0; i < WT_INLINE_TX_SLOTS; i++) {
      wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[i];
      if (!slot->active || !slot->sent_us ||
          atomic_load_explicit(&slot->done, memory_order_acquire))
        continue;
      if (now >= slot->deadline_us) {
        channel->terminal_status = WT_ERR_TIMEOUT;
        channel->timeout_poison_events++;
      } else if (now >= slot->sent_us + WT_INLINE_RETRY_US) {
        ssize_t written = write(channel->fd, channel->inline_tx_frames[i], slot->frame_len);
        if (written >= 0) {
          channel->stats.retransmits++;
          if (channel->trace_io &&
              (channel->stats.retransmits == 1U || channel->stats.retransmits % 256U == 0U)) {
            fprintf(stderr, "TB4IO inline-retry ifname=%s transfer=%u attempt=%llu written=%zd\n",
                    channel->ifname, slot->transfer_id,
                    (unsigned long long)channel->stats.retransmits, written);
          }
        } else if (errno != EINTR && !wt_transient_send_error(errno)) {
          channel->terminal_errno = errno;
          channel->terminal_status = WT_ERR_IO;
          channel->io_poison_events++;
        }
        slot->sent_us = now;
      }
      if (channel->terminal_status != WT_OK) {
        wt_notify_waiters(channel);
        break;
      }
      uint64_t retry = slot->sent_us + WT_INLINE_RETRY_US;
      if (retry < deadline) deadline = retry;
      if (slot->deadline_us < deadline) deadline = slot->deadline_us;
    }
  }
  channel->receiver_poll_deadline = will_poll ? deadline : 0ULL;
  pthread_mutex_unlock(&channel->mutex);
  if (deadline == UINT64_MAX) return -1;
  if (now >= deadline) return 0;
  uint64_t ms = (deadline - now + 999ULL) / 1000ULL;
  return (int)(ms > INT32_MAX ? INT32_MAX : ms);
}

static void wt_wake_receiver(wt_tb4_message_channel_t *channel) {
  if (channel->wake_write < 0) return;
  uint8_t byte = 1U;
  ssize_t written;
  do {
    written = write(channel->wake_write, &byte, sizeof(byte));
  } while (written < 0 && errno == EINTR);
  /* EAGAIN means the pipe is already readable. */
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

static atomic_int_least32_t g_receiver_affinity_seq = 0;

void wt_tb4_pin_current_thread_to_pcore(int32_t affinity_tag) {
  (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  const char *pin_env = getenv("TTDD_PCORE_PIN");
  if (pin_env != NULL && strcmp(pin_env, "0") == 0) return;
  char cluster = 'P';
  (void)sysctlbyname("kern.sched_thread_bind_cluster_type", NULL, NULL, &cluster, 1);
  if (affinity_tag > 0) {
    thread_affinity_policy_data_t policy;
    policy.affinity_tag = affinity_tag;
    mach_port_t thr = mach_thread_self();
    (void)thread_policy_set(thr, THREAD_AFFINITY_POLICY, (thread_policy_t)&policy,
                            THREAD_AFFINITY_POLICY_COUNT);
    (void)mach_port_deallocate(mach_task_self(), thr);
  }
}

static int wt_retryable_read_error(int error) {
  return error == EINTR || error == EAGAIN || error == EWOULDBLOCK;
}

static void *wt_receiver_main(void *argument) {
  wt_tb4_message_channel_t *channel = argument;
  wt_tb4_pin_current_thread_to_pcore(channel->receiver_affinity_tag);
  uint8_t packet[WTB4_MAX_PKT];
  uint8_t *l2_buffer = NULL;
  int receiver_error = 0;
  if (channel->transport == WT_TRANSPORT_L2) {
    l2_buffer = (uint8_t *)malloc(channel->bpf_buffer_length);
    if (l2_buffer == NULL) {
      receiver_error = ENOMEM;
      goto finished;
    }
  }
  if (channel->trace_io) {
    fprintf(stderr, "TB4IO receiver-start ifname=%s fd=%d buffer=%u\n", channel->ifname,
            channel->fd, channel->bpf_buffer_length);
  }
  uint64_t spin_until_us = 0ULL;
  while (1) {
    struct pollfd descriptors[2];
    descriptors[0].fd = channel->fd;
    descriptors[0].events = POLLIN;
    descriptors[0].revents = 0;
    descriptors[1].fd = channel->wake_read;
    descriptors[1].events = POLLIN;
    descriptors[1].revents = 0;
    int result = 0;
    ssize_t pre_read_len = -1;
    if (spin_until_us != 0ULL && channel->transport == WT_TRANSPORT_L2) {
      uint32_t spin_it = 0U;
      while (1) {
        pre_read_len = read(channel->fd, l2_buffer, channel->bpf_buffer_length);
        if (pre_read_len > 0) {
          result = 1;
          descriptors[0].revents = POLLIN;
          break;
        }
        if (channel->closed) goto finished;
        if (pre_read_len == 0 || !wt_retryable_read_error(errno)) {
          receiver_error = pre_read_len == 0 ? EPIPE : errno;
          goto finished;
        }
#if defined(__aarch64__)
        __asm__ __volatile__("yield");
        __asm__ __volatile__("yield");
        __asm__ __volatile__("yield");
        __asm__ __volatile__("yield");
        __asm__ __volatile__("yield");
        __asm__ __volatile__("yield");
#else
        sched_yield();
#endif
        if ((++spin_it & 15U) == 0U) {
          (void)wt_service_receiver_timers(channel, 0);
          if (wt_now_us() >= spin_until_us) break;
        }
      }
      if (result == 0) {
        spin_until_us = 0ULL;
        if (atomic_exchange_explicit(&channel->unacked_inline_count, 0U, memory_order_acq_rel) >
                0U &&
            !channel->closed) {
          uint32_t ack_id = atomic_load_explicit(&channel->piggyback_ack_id, memory_order_acquire);
          if (ack_id != 0U) {
            wtb4_done_payload_t done;
            memset(&done, 0, sizeof(done));
            done.sha256_ok = 1U;
            uint8_t done_frame[WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE + sizeof(wtb4_done_payload_t)];
            memcpy(done_frame, channel->peer_mac, 6U);
            memcpy(done_frame + 6U, channel->local_mac, 6U);
            done_frame[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
            done_frame[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
            wtb4_hdr_t dhdr;
            memset(&dhdr, 0, sizeof(dhdr));
            dhdr.transfer_id = ack_id;
            dhdr.flags = WTB4_FLAG_DONE;
            dhdr.reserved = 1U;
            memcpy(done_frame + WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE, &done, sizeof(done));
            wt_seal_packet(done_frame + WTB4_L2_HEADER_SIZE, &dhdr, sizeof(done));
            ssize_t w;
            do {
              w = write(channel->fd, done_frame, sizeof(done_frame));
            } while (w < 0 && errno == EINTR && !channel->closed);
          }
        }
      }
    } else if (spin_until_us != 0ULL) {
      while (wt_now_us() < spin_until_us) {
        result = poll(descriptors, 2, 0);
        if (result != 0) break;
        sched_yield();
      }
      if (result == 0) spin_until_us = 0ULL;
    }
    if (result < 0) {
      if (errno == EINTR) continue;
      receiver_error = errno;
      break;
    }
    if (result == 0) {
      int timeout = wt_service_receiver_timers(channel, 1);
      result = poll(descriptors, 2, timeout);
      if (result < 0) {
        if (errno == EINTR) continue;
        receiver_error = errno;
        break;
      }
      wt_expire_inbound(channel);
    } else {
      (void)wt_service_receiver_timers(channel, 0);
    }
    if (channel->closed) break;
    short events = descriptors[0].revents | descriptors[1].revents;
    if (events & (POLLERR | POLLHUP | POLLNVAL)) {
      receiver_error = (events & POLLNVAL) ? EBADF : ((events & POLLHUP) ? EPIPE : EIO);
      break;
    }
    if ((descriptors[1].revents & POLLIN) != 0) {
      uint8_t wake[64];
      while (read(channel->wake_read, wake, sizeof(wake)) > 0) {
      }
    }
    if (channel->closed) break;
    if ((descriptors[0].revents & POLLIN) == 0) continue;
    int saw_inbound_data = 0;
    if (channel->transport == WT_TRANSPORT_L2) {
      ssize_t length = pre_read_len > 0 ? pre_read_len
                                        : read(channel->fd, l2_buffer, channel->bpf_buffer_length);
      if (length <= 0) {
        if (length < 0 && wt_retryable_read_error(errno)) continue;
        receiver_error = length == 0 ? EPIPE : errno;
        break;
      }
      if (channel->trace_io) {
        fprintf(stderr, "TB4IO BPF-read ifname=%s bytes=%zd\n", channel->ifname, length);
      }
      ssize_t offset = 0;
      while (offset + (ssize_t)sizeof(struct bpf_hdr) <= length) {
        if (channel->closed) break;
        const struct bpf_hdr *bpf = (const struct bpf_hdr *)(l2_buffer + offset);
        size_t header_length = bpf->bh_hdrlen;
        size_t captured = bpf->bh_caplen;
        size_t remaining = (size_t)(length - offset);
        if (channel->trace_io) {
          fprintf(stderr,
                  "TB4IO BPF-record ifname=%s offset=%zd length=%zd hdrlen=%zu caplen=%zu\n",
                  channel->ifname, offset, length, header_length, captured);
        }
        size_t minimum_header =
            offsetof(struct bpf_hdr, bh_hdrlen) + sizeof(bpf->bh_hdrlen);
        if (header_length < minimum_header || header_length > remaining ||
            captured > remaining - header_length) {
          receiver_error = EPROTO;
          goto finished;
        }
        size_t record_length = BPF_WORDALIGN(header_length + captured);
        if (record_length == 0) {
          receiver_error = EPROTO;
          goto finished;
        }
        if (captured >= WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE) {
          const uint8_t *frame = l2_buffer + offset + header_length;
          uint16_t ethertype = (uint16_t)(((uint16_t)frame[12] << 8) | frame[13]);
          if (ethertype == WTB4_L2_ETHERTYPE && memcmp(frame, channel->local_mac, 6U) == 0 &&
              wt_source_is_peer(channel, frame + 6)) {
            const uint8_t *body = frame + WTB4_L2_HEADER_SIZE;
            size_t body_length = captured - WTB4_L2_HEADER_SIZE;
            if (body_length >= WTB4_HDR_SIZE) {
              uint16_t payload_length = 0U;
              memcpy(&payload_length, body + 18U, sizeof(payload_length));
              size_t declared = WTB4_HDR_SIZE + (size_t)payload_length;
              if (declared <= body_length) body_length = declared;
            }
            int closed = 0;
            wt_process_packet_unlocked(channel, body, body_length, &closed, &saw_inbound_data);
            if (closed) {
              free(l2_buffer);
              return NULL;
            }
          } else if (channel->trace_io && ethertype == WTB4_L2_ETHERTYPE) {
            fprintf(stderr,
                    "TB4IO BPF-reject ifname=%s destination_match=%d source_match=%d "
                    "source=%02x:%02x:%02x:%02x:%02x:%02x\n",
                    channel->ifname, memcmp(frame, channel->local_mac, 6U) == 0,
                    wt_source_is_peer(channel, frame + 6), frame[6], frame[7], frame[8], frame[9],
                    frame[10], frame[11]);
          }
        }
        offset += (ssize_t)record_length;
      }
      if (saw_inbound_data) {
        spin_until_us = channel->bpf_spin_us ? wt_now_us() + channel->bpf_spin_us : 0ULL;
      }
    } else {
      while (1) {
        struct sockaddr_un source;
        socklen_t source_length = sizeof(source);
        ssize_t length = recvfrom(channel->fd, packet, sizeof(packet), 0,
                                  (struct sockaddr *)&source, &source_length);
        if (length < 0) {
          if (errno == EINTR) continue;
          if (errno == EAGAIN || errno == EWOULDBLOCK) break;
          receiver_error = errno;
          goto finished;
        }
        int closed = 0;
        wt_process_packet_unlocked(channel, packet, (size_t)length, &closed, &saw_inbound_data);
        if (closed) {
          free(l2_buffer);
          return NULL;
        }
      }
    }
  }
finished:
  if (receiver_error != 0) {
    pthread_mutex_lock(&channel->mutex);
    if (!channel->closed && channel->terminal_status == WT_OK) {
      channel->terminal_status = WT_ERR_IO;
      channel->terminal_errno = receiver_error;
      channel->io_poison_events++;
      wt_notify_waiters(channel);
    }
    pthread_mutex_unlock(&channel->mutex);
  }
  free(l2_buffer);
  return NULL;
}

static int wt_wait(wt_tb4_message_channel_t *channel, uint32_t milliseconds) {
  struct timespec deadline;
  clock_gettime(CLOCK_REALTIME, &deadline);
  uint64_t nanoseconds = (uint64_t)deadline.tv_nsec + (uint64_t)milliseconds * 1000000ULL;
  deadline.tv_sec += (time_t)(nanoseconds / 1000000000ULL);
  deadline.tv_nsec = (long)(nanoseconds % 1000000000ULL);
  channel->cond_waiters++;
  int rc = pthread_cond_timedwait(&channel->condition, &channel->mutex, &deadline);
  channel->cond_waiters--;
  return rc;
}

static int wt_open_io_failure(wt_tb4_message_channel_t *channel, int error) {
  wt_tb4_message_channel_destroy(channel);
  return wt_io_failure(error);
}

/// Returns 1 only when SystemConfiguration's trusted hardware-address source
/// matches the permanent table. macOS 27 redacts AF_LINK from getifaddrs for
/// unprivileged processes, so that source cannot establish identity.
static int wt_interface_mac_matches(const char *ifname, const uint8_t expected[6]) {
  CFArrayRef interfaces = SCNetworkInterfaceCopyAll();
  if (interfaces == NULL) return 0;
  int result = 0;
  CFIndex count = CFArrayGetCount(interfaces);
  for (CFIndex interfaceIndex = 0; interfaceIndex < count; interfaceIndex++) {
    SCNetworkInterfaceRef interface =
        (SCNetworkInterfaceRef)CFArrayGetValueAtIndex(interfaces, interfaceIndex);
    CFStringRef bsd_name = SCNetworkInterfaceGetBSDName(interface);
    if (bsd_name == NULL) continue;
    char name[IFNAMSIZ];
    if (!CFStringGetCString(
            bsd_name, name, (CFIndex)sizeof(name), kCFStringEncodingUTF8)) {
      continue;
    }
    if (strcmp(name, ifname) != 0) continue;
    CFStringRef hardware = SCNetworkInterfaceGetHardwareAddressString(interface);
    if (hardware == NULL) break;
    char text[32];
    if (!CFStringGetCString(
            hardware, text, (CFIndex)sizeof(text), kCFStringEncodingUTF8)) {
      break;
    }
    unsigned int octets[6] = {0U, 0U, 0U, 0U, 0U, 0U};
    if (sscanf(text, "%x:%x:%x:%x:%x:%x", &octets[0], &octets[1], &octets[2],
               &octets[3], &octets[4], &octets[5]) != 6) {
      break;
    }
    int matches = 1;
    for (size_t i = 0U; i < 6U; i++) {
      if (octets[i] > 0xFFU || (uint8_t)octets[i] != expected[i]) {
        matches = 0;
        break;
      }
    }
    result = matches;
    break;
  }
  CFRelease(interfaces);
  return result;
}

/* Verify that the endpoint address in the permanent table is actually assigned
 * to the interface named by that table entry.  A renamed NIC or an address
 * moved to another interface must not silently open a production ring link. */
static int wt_interface_ipv4_matches(const char *ifname, const char *expected_ip) {
  struct in_addr expected;
  if (inet_pton(AF_INET, expected_ip, &expected) != 1) return 0;
  struct ifaddrs *entries = NULL;
  if (getifaddrs(&entries) != 0) return 0;
  int result = 0;
  for (struct ifaddrs *entry = entries; entry != NULL; entry = entry->ifa_next) {
    if (entry->ifa_addr == NULL || entry->ifa_addr->sa_family != AF_INET) continue;
    if (strncmp(entry->ifa_name, ifname, IFNAMSIZ) != 0) continue;
    const struct sockaddr_in *address = (const struct sockaddr_in *)entry->ifa_addr;
    if (address->sin_addr.s_addr == expected.s_addr) {
      result = 1;
      break;
    }
  }
  freeifaddrs(entries);
  return result;
}

static int wt_open_l2_fd_filtered(const char *ifname, uint16_t ethertype,
                                  const uint8_t *local_mac_opt, int allow_broadcast,
                                  u_int minimum_length, u_int *actual_length) {
  char device[32];
  int fd = -1;
  int unavailable = EBUSY;
  for (int index = 0; index < 256; index++) {
    snprintf(device, sizeof(device), "/dev/bpf%d", index);
    fd = open(device, O_RDWR);
    if (fd >= 0) break;
    if (errno == EBUSY) continue;
    if (errno == EACCES) {
      unavailable = EACCES;
      continue;
    }
    if (errno == ENOENT && index > 0) break;
    return -1;
  }
  if (fd < 0) {
    errno = unavailable;
    return -1;
  }
  u_int buffer_length = WTB4_L2_READ_BUFFER;
  (void)ioctl(fd, BIOCSBLEN, &buffer_length);
  struct ifreq interface;
  memset(&interface, 0, sizeof(interface));
  strncpy(interface.ifr_name, ifname, sizeof(interface.ifr_name) - 1U);
  if (ioctl(fd, BIOCSETIF, &interface) < 0) {
    int error = errno;
    if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
      fprintf(stderr, "TB4IO BIOCSETIF ifname=%s errno=%d\n", ifname, error);
    }
    close(fd);
    errno = error;
    return -1;
  }
  u_int one = 1U;
  u_int zero = 0U;
  if (ioctl(fd, BIOCGBLEN, actual_length) < 0 || ioctl(fd, BIOCIMMEDIATE, &one) < 0 ||
      ioctl(fd, BIOCSHDRCMPLT, &one) < 0 || ioctl(fd, BIOCSSEESENT, &zero) < 0) {
    int error = errno;
    close(fd);
    errno = error;
    return -1;
  }
  if (*actual_length < minimum_length) {
    close(fd);
    errno = EMSGSIZE;
    return -1;
  }
  struct bpf_insn instructions[12];
  memset(instructions, 0, sizeof(instructions));
  struct bpf_program program;
  memset(&program, 0, sizeof(program));
  if (local_mac_opt != NULL) {
    uint32_t mac_hi = ((uint32_t)local_mac_opt[0] << 24) | ((uint32_t)local_mac_opt[1] << 16) |
                      ((uint32_t)local_mac_opt[2] << 8) | (uint32_t)local_mac_opt[3];
    uint32_t mac_lo = ((uint32_t)local_mac_opt[4] << 8) | (uint32_t)local_mac_opt[5];
    if (allow_broadcast) {
      /* Accept ethertype && (dst == local_mac || dst == ff:ff:ff:ff:ff:ff). */
      instructions[0] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 12U};
      instructions[1] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 8U, ethertype};
      instructions[2] = (struct bpf_insn){BPF_LD | BPF_W | BPF_ABS, 0U, 0U, 0U};
      instructions[3] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 2U, mac_hi};
      instructions[4] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 4U};
      instructions[5] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 3U, 4U, mac_lo};
      instructions[6] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 3U, 0xFFFFFFFFU};
      instructions[7] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 4U};
      instructions[8] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 1U, 0xFFFFU};
      instructions[9] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0xFFFFFFFFU};
      instructions[10] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0U};
      program.bf_len = 11U;
    } else {
      /* Accept ethertype && dst == local_mac. */
      instructions[0] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 12U};
      instructions[1] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 5U, ethertype};
      instructions[2] = (struct bpf_insn){BPF_LD | BPF_W | BPF_ABS, 0U, 0U, 0U};
      instructions[3] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 3U, mac_hi};
      instructions[4] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 4U};
      instructions[5] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 1U, mac_lo};
      instructions[6] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0xFFFFFFFFU};
      instructions[7] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0U};
      program.bf_len = 8U;
    }
  } else {
    instructions[0] = (struct bpf_insn){BPF_LD | BPF_H | BPF_ABS, 0U, 0U, 12U};
    instructions[1] = (struct bpf_insn){BPF_JMP | BPF_JEQ | BPF_K, 0U, 1U, ethertype};
    instructions[2] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0xFFFFFFFFU};
    instructions[3] = (struct bpf_insn){BPF_RET | BPF_K, 0U, 0U, 0U};
    program.bf_len = 4U;
  }
  program.bf_insns = instructions;
  if (ioctl(fd, BIOCSETF, &program) < 0) {
    int error = errno;
    close(fd);
    errno = error;
    return -1;
  }
  if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
    fprintf(stderr, "TB4IO BPF ifname=%s fd=%d buffer=%u\n", ifname, fd, *actual_length);
  }
  return fd;
}

static int wt_open_l2_fd(const char *ifname, const uint8_t local_mac[6], u_int *actual_length) {
  return wt_open_l2_fd_filtered(
      ifname, WTB4_L2_ETHERTYPE, local_mac, 0,
      (u_int)(sizeof(struct bpf_hdr) + WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE +
              WTB4_DEFAULT_CHUNK_SIZE),
      actual_length);
}

static int wt_interface_mac_read(const char *ifname, uint8_t out_mac[6]) {
  CFArrayRef interfaces = SCNetworkInterfaceCopyAll();
  if (interfaces == NULL) return -1;
  int result = -1;
  CFIndex count = CFArrayGetCount(interfaces);
  for (CFIndex interfaceIndex = 0; interfaceIndex < count; interfaceIndex++) {
    SCNetworkInterfaceRef interface =
        (SCNetworkInterfaceRef)CFArrayGetValueAtIndex(interfaces, interfaceIndex);
    CFStringRef bsd_name = SCNetworkInterfaceGetBSDName(interface);
    if (bsd_name == NULL) continue;
    char name[IFNAMSIZ];
    if (!CFStringGetCString(bsd_name, name, (CFIndex)sizeof(name), kCFStringEncodingUTF8)) continue;
    if (strcmp(name, ifname) != 0) continue;
    CFStringRef hardware = SCNetworkInterfaceGetHardwareAddressString(interface);
    if (hardware == NULL) break;
    char text[32];
    if (!CFStringGetCString(hardware, text, (CFIndex)sizeof(text), kCFStringEncodingUTF8)) break;
    unsigned int octets[6] = {0U, 0U, 0U, 0U, 0U, 0U};
    if (sscanf(text, "%x:%x:%x:%x:%x:%x", &octets[0], &octets[1], &octets[2], &octets[3],
               &octets[4], &octets[5]) != 6) break;
    int valid = 1;
    for (size_t i = 0U; i < 6U; i++) {
      if (octets[i] > 0xFFU) valid = 0;
      else out_mac[i] = (uint8_t)octets[i];
    }
    if (valid) result = 0;
    break;
  }
  CFRelease(interfaces);
  return result;
}

#define WTB4_PROBE_ETHERTYPE 0x88B7U
#define WTB4_PROBE_MAGIC_0 0x54U
#define WTB4_PROBE_MAGIC_1 0x42U
#define WTB4_PROBE_MAGIC_2 0x34U
#define WTB4_PROBE_MAGIC_3 0x44U
#define WTB4_PROBE_PAYLOAD_SIZE 8U
#define WTB4_PROBE_FRAME_SIZE 60U
#define WTB4_MAX_DISCOVERY_INTERFACES 4U

static uint64_t wt_monotonic_ms(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000ULL + (uint64_t)ts.tv_nsec / 1000000ULL;
}

int32_t wt_tb4_discover_peers(const char *const *ifnames, uint32_t if_count, uint8_t local_rank,
                              uint8_t *peer_ranks, uint8_t *peer_macs, uint32_t timeout_ms) {
  if (ifnames == NULL || if_count == 0U || if_count > WTB4_MAX_DISCOVERY_INTERFACES ||
      local_rank > 3U || peer_ranks == NULL || peer_macs == NULL || timeout_ms == 0U) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  const int trace_io = getenv("TTDD_TB4_TRACE_IO") != NULL;
  const char *allow_unlisted_env = getenv("TTDD_TB4_ALLOW_UNLISTED_MAC");
  const int require_known_mac =
      !(allow_unlisted_env != NULL && strcmp(allow_unlisted_env, "1") == 0);
  static const uint8_t broadcast_mac[6] = {0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU, 0xFFU};
  int fds[WTB4_MAX_DISCOVERY_INTERFACES] = {-1, -1, -1, -1};
  u_int buffer_lengths[WTB4_MAX_DISCOVERY_INTERFACES] = {0U, 0U, 0U, 0U};
  uint8_t *buffers[WTB4_MAX_DISCOVERY_INTERFACES] = {NULL, NULL, NULL, NULL};
  uint8_t local_macs[WTB4_MAX_DISCOVERY_INTERFACES][6];
  memset(local_macs, 0, sizeof(local_macs));
  int32_t status = WT_OK;
  uint32_t found = 0U;
  for (uint32_t i = 0U; i < if_count; i++) {
    peer_ranks[i] = 0xFFU;
    memset(peer_macs + i * 6U, 0, 6U);
  }
  for (uint32_t i = 0U; i < if_count; i++) {
    if (ifnames[i] == NULL || ifnames[i][0] == 0 ||
        wt_interface_mac_read(ifnames[i], local_macs[i]) != 0) {
      status = WT_ERR_INVALID_ARGUMENT;
      goto cleanup;
    }
    if (require_known_mac) {
      const wt_l2_endpoint_t *local_ep = wt_l2_find_mac(local_macs[i]);
      if (local_ep == NULL || local_ep->rank != local_rank) {
        status = WT_ERR_PROTOCOL;
        goto cleanup;
      }
    }
    fds[i] = wt_open_l2_fd_filtered(
        ifnames[i], WTB4_PROBE_ETHERTYPE, local_macs[i], 1,
        (u_int)(sizeof(struct bpf_hdr) + WTB4_L2_HEADER_SIZE + WTB4_PROBE_PAYLOAD_SIZE + 64U),
        &buffer_lengths[i]);
    if (fds[i] < 0) {
      status = wt_io_failure(errno);
      goto cleanup;
    }
    if (!wt_set_nonblocking(fds[i])) {
      status = wt_io_failure(errno);
      goto cleanup;
    }
    buffers[i] = (uint8_t *)malloc(buffer_lengths[i]);
    if (buffers[i] == NULL) {
      status = wt_io_failure(ENOMEM);
      goto cleanup;
    }
  }
  uint8_t probes[WTB4_MAX_DISCOVERY_INTERFACES][WTB4_PROBE_FRAME_SIZE];
  for (uint32_t i = 0U; i < if_count; i++) {
    memset(probes[i], 0, sizeof(probes[i]));
    memset(probes[i], 0xFF, 6U);
    memcpy(probes[i] + 6U, local_macs[i], 6U);
    probes[i][12] = (uint8_t)(WTB4_PROBE_ETHERTYPE >> 8);
    probes[i][13] = (uint8_t)(WTB4_PROBE_ETHERTYPE & 0xFFU);
    uint8_t *payload = probes[i] + WTB4_L2_HEADER_SIZE;
    payload[0] = WTB4_PROBE_MAGIC_0;
    payload[1] = WTB4_PROBE_MAGIC_1;
    payload[2] = WTB4_PROBE_MAGIC_2;
    payload[3] = WTB4_PROBE_MAGIC_3;
    payload[4] = 1U;
    payload[5] = local_rank;
  }
  uint64_t deadline = wt_monotonic_ms() + (uint64_t)timeout_ms;
  uint64_t last_probe = 0ULL;
  uint64_t complete_at = 0ULL;
  while (1) {
    uint64_t now = wt_monotonic_ms();
    if (complete_at == 0ULL && found >= if_count) complete_at = now;
    if (complete_at != 0ULL) {
      if (now - complete_at >= 1000ULL) break;
    } else if (now >= deadline) {
      status = WT_ERR_TIMEOUT;
      break;
    }
    if (last_probe == 0ULL || now - last_probe >= 50ULL) {
      for (uint32_t i = 0U; i < if_count; i++) {
        ssize_t ignored = write(fds[i], probes[i], sizeof(probes[i]));
        if (ignored < 0 && trace_io) {
          fprintf(stderr, "TB4IO probe write failed ifname=%s errno=%d\n", ifnames[i], errno);
        }
      }
      last_probe = now;
    }
    struct pollfd poll_fds[WTB4_MAX_DISCOVERY_INTERFACES];
    for (uint32_t i = 0U; i < if_count; i++) {
      poll_fds[i].fd = fds[i];
      poll_fds[i].events = POLLIN;
      poll_fds[i].revents = 0;
    }
    uint64_t remaining = deadline > now ? deadline - now : 0ULL;
    int wait_ms = (int)(remaining < 50ULL ? remaining : 50ULL);
    int ready = poll(poll_fds, if_count, wait_ms);
    if (ready <= 0) {
      if (ready < 0 && trace_io) {
        fprintf(stderr, "TB4IO probe poll failed errno=%d\n", errno);
      }
      continue;
    }
    for (uint32_t i = 0U; i < if_count; i++) {
      if ((poll_fds[i].revents & POLLIN) == 0) continue;
      for (;;) {
        ssize_t bytes_read = read(fds[i], buffers[i], buffer_lengths[i]);
        if (bytes_read <= 0) {
          if (bytes_read < 0 && errno != EAGAIN && trace_io) {
            fprintf(stderr, "TB4IO probe read error ifname=%s errno=%d\n", ifnames[i], errno);
          }
          break;
        }
        if (trace_io) {
          fprintf(stderr, "TB4IO probe read ifname=%s bytes=%zd\n", ifnames[i], bytes_read);
        }
        size_t offset = 0U;
        size_t total = (size_t)bytes_read;
        size_t minimum_header =
            offsetof(struct bpf_hdr, bh_hdrlen) + sizeof(((struct bpf_hdr *)0)->bh_hdrlen);
        while (offset + minimum_header <= total) {
          struct bpf_hdr header;
          memcpy(&header, buffers[i] + offset, sizeof(header));
          size_t header_length = header.bh_hdrlen;
          size_t captured = header.bh_caplen;
          size_t record_remaining = total - offset;
          if (header_length < minimum_header || header_length > record_remaining ||
              captured > record_remaining - header_length) {
            break;
          }
          const uint8_t *frame = buffers[i] + offset + header_length;
          if (trace_io) {
            fprintf(stderr, "TB4IO probe frame ifname=%s hdr=%zu cap=%zu bytes=%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x%02x\n",
                    ifnames[i], header_length, captured,
                    captured > 0 ? frame[0] : 0, captured > 1 ? frame[1] : 0,
                    captured > 2 ? frame[2] : 0, captured > 3 ? frame[3] : 0,
                    captured > 4 ? frame[4] : 0, captured > 5 ? frame[5] : 0,
                    captured > 6 ? frame[6] : 0, captured > 7 ? frame[7] : 0,
                    captured > 8 ? frame[8] : 0, captured > 9 ? frame[9] : 0,
                    captured > 10 ? frame[10] : 0, captured > 11 ? frame[11] : 0,
                    captured > 12 ? frame[12] : 0, captured > 13 ? frame[13] : 0);
          }
          int dst_ok = memcmp(frame, local_macs[i], 6U) == 0 ||
                       memcmp(frame, broadcast_mac, 6U) == 0;
          if (captured >= WTB4_L2_HEADER_SIZE + WTB4_PROBE_PAYLOAD_SIZE && dst_ok &&
              frame[12] == (uint8_t)(WTB4_PROBE_ETHERTYPE >> 8) &&
              frame[13] == (uint8_t)(WTB4_PROBE_ETHERTYPE & 0xFFU)) {
            const uint8_t *payload = frame + WTB4_L2_HEADER_SIZE;
            const uint8_t *src_mac = frame + 6U;
            if (payload[0] == WTB4_PROBE_MAGIC_0 && payload[1] == WTB4_PROBE_MAGIC_1 &&
                payload[2] == WTB4_PROBE_MAGIC_2 && payload[3] == WTB4_PROBE_MAGIC_3 &&
                payload[4] == 1U && memcmp(src_mac, local_macs[i], 6U) != 0) {
              uint8_t claimed_rank = payload[5];
              /* Reject out-of-range, self-rank, multicast/zero source MACs, or unlisted peer MACs. */
              if (claimed_rank > 3U || claimed_rank == local_rank || (src_mac[0] & 1U) != 0U) {
                status = WT_ERR_PROTOCOL;
                goto cleanup;
              }
              if (require_known_mac) {
                const wt_l2_endpoint_t *peer_ep = wt_l2_find_mac(src_mac);
                if (peer_ep == NULL || peer_ep->rank != claimed_rank) {
                  status = WT_ERR_PROTOCOL;
                  goto cleanup;
                }
              }
              if (peer_ranks[i] == 0xFFU) {
                peer_ranks[i] = claimed_rank;
                memcpy(peer_macs + i * 6U, src_mac, 6U);
                found += 1U;
              } else if (peer_ranks[i] != claimed_rank ||
                         memcmp(peer_macs + i * 6U, src_mac, 6U) != 0) {
                /* Fail closed deterministically on any conflicting peer claim on the same link. */
                status = WT_ERR_PROTOCOL;
                goto cleanup;
              }
              if (trace_io) {
                fprintf(stderr, "TB4IO probe peer ifname=%s rank=%u\n", ifnames[i],
                        (unsigned)claimed_rank);
              }
            } else if (trace_io) {
              fprintf(stderr, "TB4IO probe ignore ifname=%s captured=%zu type=%02x%02x magic=%02x%02x%02x%02x\n",
                      ifnames[i], captured, frame[12], frame[13], payload[0], payload[1],
                      payload[2], payload[3]);
            }
          }
          size_t step = BPF_WORDALIGN(header_length + captured);
          if (step == 0U) break;
          offset += step;
        }
      }
    }
  }
cleanup:
  for (uint32_t i = 0U; i < if_count; i++) {
    if (fds[i] >= 0) close(fds[i]);
    free(buffers[i]);
  }
  return status;
}

static int wt_unix_address(struct sockaddr_un *address, const char *directory, uint16_t port) {
  memset(address, 0, sizeof(*address));
  address->sun_family = AF_UNIX;
  int length = snprintf(address->sun_path, sizeof(address->sun_path), "%s/ttdd-tb4-%u.sock",
                        directory, (unsigned int)port);
  if (length < 0 || (size_t)length >= sizeof(address->sun_path)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  address->sun_len = (uint8_t)SUN_LEN(address);
  return 0;
}

static int wt_open_unix_fd(wt_tb4_message_channel_t *channel, uint16_t local_port,
                           uint16_t peer_port) {
  const char *home = getenv("HOME");
  if (home == NULL || home[0] != '/') {
    errno = EINVAL;
    return -1;
  }
  char directory[sizeof(channel->peer_unix.sun_path)];
  int length = snprintf(directory, sizeof(directory), "%s/Downloads/TTDD/.runtime", home);
  if (length < 0 || (size_t)length >= sizeof(directory)) {
    errno = ENAMETOOLONG;
    return -1;
  }
  if (mkdir(directory, 0700) < 0 && errno != EEXIST) return -1;
  if (wt_unix_address(&channel->peer_unix, directory, peer_port) < 0) return -1;
  channel->peer_unix_length = channel->peer_unix.sun_len;

  int fd = socket(AF_UNIX, SOCK_DGRAM, 0);
  if (fd < 0) return -1;
  /* Darwin's local datagram sendspace limits a single write. A complete
   * jumbo DATA or PARITY datagram exceeds the kernel's default sendspace. */
  int sendspace = WTB4_MAX_PKT;
  int recvspace = 16 * WTB4_MAX_PKT;
  if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sendspace, sizeof(sendspace)) < 0 ||
      setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &recvspace, sizeof(recvspace)) < 0)
    goto fail;

  const uint32_t first = 49152U;
  const uint32_t count = 65536U - first;
  uint32_t offset = local_port ? 0U : arc4random_uniform(count);
  for (uint32_t i = 0U; i < (local_port ? 1U : count); i++) {
    uint16_t candidate = local_port ? local_port : (uint16_t)(first + (offset + i) % count);
    if (!local_port && candidate == peer_port) continue;
    struct sockaddr_un local;
    if (wt_unix_address(&local, directory, candidate) < 0) goto fail;
    if (bind(fd, (struct sockaddr *)&local, local.sun_len) == 0) {
      channel->local_port = candidate;
      strlcpy(channel->unix_path, local.sun_path, sizeof(channel->unix_path));
      return fd;
    }
    if (errno != EADDRINUSE || local_port) goto fail;
  }
  errno = EADDRINUSE;
fail:
  {
    int error = errno;
    close(fd);
    errno = error;
    return -1;
  }
}

int32_t wt_tb4_message_channel_inline_transfer_is_next(uint32_t last_completed_id,
                                                       uint32_t candidate_id) {
  uint32_t expected = last_completed_id + 1U;
  if (expected == 0U) expected = 1U;
  return candidate_id != 0U && candidate_id == expected;
}

static int32_t wt_tb4_message_channel_open_internal(
    const char *local_host, uint16_t local_port, const char *peer_host, uint16_t peer_port,
    uint32_t chunk_size, uint32_t fec_k, uint32_t timeout_ms, uint32_t max_message_bytes,
    uint32_t max_queued_messages, const char *l2_ifname, const uint8_t *l2_local_mac,
    const uint8_t *l2_peer_mac, wt_tb4_message_channel_t **out_channel) {
  if (out_channel == NULL || peer_port == 0U || (l2_ifname != NULL && local_port == 0U) ||
      chunk_size < 64U || chunk_size > WTB4_DEFAULT_CHUNK_SIZE || fec_k == 0U || fec_k > 1024U ||
      timeout_ms == 0U || max_message_bytes < 32U || max_queued_messages == 0U) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  const int l2_override = l2_ifname != NULL;
  if (l2_override) {
    if (l2_ifname[0] == 0 || l2_local_mac == NULL || l2_peer_mac == NULL) {
      return WT_ERR_INVALID_ARGUMENT;
    }
    uint8_t zero_mac[6] = {0U, 0U, 0U, 0U, 0U, 0U};
    if (memcmp(l2_peer_mac, zero_mac, 6U) == 0) return WT_ERR_INVALID_ARGUMENT;
  } else if (local_host == NULL || peer_host == NULL) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  struct in_addr local_address;
  struct in_addr peer_address;
  memset(&local_address, 0, sizeof(local_address));
  memset(&peer_address, 0, sizeof(peer_address));
  if (!l2_override) {
    if (inet_pton(AF_INET, local_host, &local_address) != 1 ||
        inet_pton(AF_INET, peer_host, &peer_address) != 1 ||
        local_address.s_addr == htonl(INADDR_ANY) ||
        peer_address.s_addr == htonl(INADDR_ANY)) {
      return WT_ERR_INVALID_ARGUMENT;
    }
  }
  wt_tb4_message_channel_t *channel = calloc(1U, sizeof(*channel));
  if (channel == NULL) return wt_io_failure(ENOMEM);
  const char *spin = getenv("TTDD_BPF_SPIN_US");
  int64_t spin_us = spin ? strtoll(spin, NULL, 10) : 2500;
  channel->bpf_spin_us = spin_us > 0 ? (uint64_t)spin_us : 0ULL;
  const char *fg_spin = getenv("TTDD_FG_SPIN_US");
  int64_t fg_us = fg_spin ? strtoll(fg_spin, NULL, 10) : 2500;
  channel->fg_spin_us = fg_us > 0 ? (uint64_t)fg_us : 0ULL;
  const char *piggy = getenv("TTDD_INLINE_PIGGY_ACK");
  channel->piggyback_enabled = piggy && strcmp(piggy, "1") == 0;
  channel->trace_io = getenv("TTDD_TB4_TRACE_IO") != NULL;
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
  pthread_mutex_init(&channel->lifecycle_mutex, NULL);
  int descriptors[2];
  if (pipe(descriptors) != 0) {
    return wt_open_io_failure(channel, errno);
  }
  channel->wake_read = descriptors[0];
  channel->wake_write = descriptors[1];
  snprintf(channel->local_ip, sizeof(channel->local_ip), "%s", l2_override ? "l2" : local_host);
  snprintf(channel->peer_ip, sizeof(channel->peer_ip), "%s", l2_override ? "l2" : peer_host);
  channel->local_port = local_port;
  channel->peer_port = peer_port;
  if (l2_override) {
    const char *allow_unlisted_env = getenv("TTDD_TB4_ALLOW_UNLISTED_MAC");
    if (!(allow_unlisted_env != NULL && strcmp(allow_unlisted_env, "1") == 0)) {
      const wt_l2_endpoint_t *local_ep = wt_l2_find_mac(l2_local_mac);
      const wt_l2_endpoint_t *peer_ep = wt_l2_find_mac(l2_peer_mac);
      if (local_ep == NULL || peer_ep == NULL || local_ep->rank == peer_ep->rank ||
          memcmp(l2_local_mac, l2_peer_mac, 6U) == 0) {
        return wt_open_io_failure(channel, EINVAL);
      }
    }
    if (wt_interface_mac_matches(l2_ifname, l2_local_mac) != 1) {
      if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
        fprintf(stderr, "TB4IO NIC identity unavailable or mismatched ifname=%s\n", l2_ifname);
      }
      return wt_open_io_failure(channel, EINVAL);
    }
    channel->transport = WT_TRANSPORT_L2;
    snprintf(channel->ifname, sizeof(channel->ifname), "%s", l2_ifname);
    memcpy(channel->local_mac, l2_local_mac, 6U);
    memcpy(channel->peer_mac, l2_peer_mac, 6U);
    for (uint32_t s = 0U; s < WT_INLINE_TX_SLOTS; s++) {
      uint8_t *frm = channel->inline_tx_frames[s];
      memcpy(frm, l2_peer_mac, 6U);
      memcpy(frm + 6U, l2_local_mac, 6U);
      frm[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
      frm[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
    }
    channel->fd = wt_open_l2_fd(l2_ifname, l2_local_mac, &channel->bpf_buffer_length);
  } else {
    int loopback = local_address.s_addr == htonl(0x7F000001U) &&
                   peer_address.s_addr == htonl(0x7F000001U);
    if (loopback) {
      channel->transport = WT_TRANSPORT_UNIX;
      channel->fd = wt_open_unix_fd(channel, local_port, peer_port);
    } else {
      const wt_l2_endpoint_t *local_endpoint = wt_l2_find(local_host);
      const wt_l2_endpoint_t *peer_endpoint = wt_l2_find(peer_host);
      if (local_endpoint == NULL || peer_endpoint == NULL) {
        return wt_open_io_failure(channel, EINVAL);
      }
      uint32_t subnet = htonl(0xFFFFFFFCU);
      if ((local_address.s_addr & subnet) != (peer_address.s_addr & subnet)) {
        return wt_open_io_failure(channel, EINVAL);
      }
      int mac_check = wt_interface_mac_matches(local_endpoint->ifname, local_endpoint->mac);
      if (mac_check != 1) {
        if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
          fprintf(stderr, "TB4IO NIC identity unavailable or mismatched ifname=%s ip=%s\n",
                  local_endpoint->ifname, local_host);
        }
        return wt_open_io_failure(channel, EINVAL);
      }
      if (wt_interface_ipv4_matches(local_endpoint->ifname, local_endpoint->ip) != 1) {
        if (getenv("TTDD_TB4_TRACE_IO") != NULL) {
          fprintf(stderr, "TB4IO endpoint address not on interface ifname=%s ip=%s\n",
                  local_endpoint->ifname, local_host);
        }
        return wt_open_io_failure(channel, EINVAL);
      }
      channel->transport = WT_TRANSPORT_L2;
      snprintf(channel->ifname, sizeof(channel->ifname), "%s", local_endpoint->ifname);
      memcpy(channel->local_mac, local_endpoint->mac, 6U);
      memcpy(channel->peer_mac, peer_endpoint->mac, 6U);
      for (uint32_t s = 0U; s < WT_INLINE_TX_SLOTS; s++) {
        uint8_t *frm = channel->inline_tx_frames[s];
        memcpy(frm, peer_endpoint->mac, 6U);
        memcpy(frm + 6U, local_endpoint->mac, 6U);
        frm[12] = (uint8_t)(WTB4_L2_ETHERTYPE >> 8);
        frm[13] = (uint8_t)(WTB4_L2_ETHERTYPE & 0xFFU);
      }
      channel->fd =
          wt_open_l2_fd(local_endpoint->ifname, local_endpoint->mac, &channel->bpf_buffer_length);
    }
  }
  if (channel->fd < 0 || !wt_set_nonblocking(channel->fd) ||
      !wt_set_nonblocking(channel->wake_read) || !wt_set_nonblocking(channel->wake_write)) {
    return wt_open_io_failure(channel, errno);
  }
  channel->receiver_affinity_tag = 2 + (atomic_fetch_add(&g_receiver_affinity_seq, 1) & 1);
  pthread_attr_t attr;
  pthread_attr_init(&attr);
  (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
  int receiver_error = pthread_create(&channel->receiver_thread, &attr, wt_receiver_main, channel);
  pthread_attr_destroy(&attr);
  if (receiver_error != 0) {
    return wt_open_io_failure(channel, receiver_error);
  }
  channel->receiver_started = 1;
  *out_channel = channel;
  return WT_OK;
}

int32_t wt_tb4_message_channel_open(const char *local_host, uint16_t local_port,
                                    const char *peer_host, uint16_t peer_port, uint32_t chunk_size,
                                    uint32_t fec_k, uint32_t timeout_ms, uint32_t max_message_bytes,
                                    uint32_t max_queued_messages,
                                    wt_tb4_message_channel_t **out_channel) {
  return wt_tb4_message_channel_open_internal(
      local_host, local_port, peer_host, peer_port, chunk_size, fec_k, timeout_ms,
      max_message_bytes, max_queued_messages, NULL, NULL, NULL, out_channel);
}

int32_t wt_tb4_message_channel_open_l2(const char *local_ifname, const uint8_t local_mac[6],
                                       const uint8_t peer_mac[6], uint16_t local_port,
                                       uint16_t peer_port, uint32_t chunk_size, uint32_t fec_k,
                                       uint32_t timeout_ms, uint32_t max_message_bytes,
                                       uint32_t max_queued_messages,
                                       wt_tb4_message_channel_t **out_channel) {
  return wt_tb4_message_channel_open_internal(
      "l2", local_port, "l2", peer_port, chunk_size, fec_k, timeout_ms, max_message_bytes,
      max_queued_messages, local_ifname, local_mac, peer_mac, out_channel);
}

static int wt_transmit_packets(wt_tb4_message_channel_t *channel, wt_outbound_message_t *outbound,
                               int apply_faults, uint32_t range_start, uint32_t range_end) {
  uint8_t scratch[WTB4_MAX_PKT];
  uint8_t held[WTB4_MAX_PKT];
  size_t held_length = 0U;
  int status = WT_OK;
  uint32_t total_stripes = (range_end + outbound->fec_k - 1U) / outbound->fec_k;
  /* Two-packet L2 transfers recover with selective replay; no parity frame is emitted. */
  int use_parity = channel->transport != WT_TRANSPORT_L2 || outbound->total_packets > 2U ||
                   outbound->faults.drop_data != WT_NONE_U32;
  for (uint32_t stripe = range_start / outbound->fec_k; stripe < total_stripes && status == WT_OK;
       stripe++) {
    uint8_t parity[WTB4_DEFAULT_CHUNK_SIZE];
    if (use_parity) memset(parity, 0, outbound->chunk_size);
    uint32_t base = stripe * outbound->fec_k;
    uint32_t first = base > range_start ? base : range_start;
    uint32_t end = base + outbound->fec_k;
    if (end > range_end) end = range_end;
    for (uint32_t index = first; index < end; index++) {
      size_t offset = (size_t)index * outbound->chunk_size;
      size_t packet_bytes = outbound->length - offset;
      if (packet_bytes > outbound->chunk_size) packet_bytes = outbound->chunk_size;
      if (use_parity && packet_bytes > 0U) wt_xor(parity, outbound->data + offset, packet_bytes);
      pthread_mutex_lock(&channel->mutex);
      if (channel->closed) {
        status = WT_ERR_CLOSED;
      } else {
        status = wt_send_data_packet(channel, index, apply_faults, scratch, &held_length);
        if (status == WT_OK && apply_faults && index == outbound->faults.hold_data &&
            held_length > 0U) {
          memcpy(held, scratch, held_length);
        }
      }
      pthread_mutex_unlock(&channel->mutex);
      if (status != WT_OK) break;
    }
    if (status != WT_OK) break;
    if (use_parity) {
      pthread_mutex_lock(&channel->mutex);
      if (channel->closed) {
        status = WT_ERR_CLOSED;
      } else if (!apply_faults || stripe != outbound->faults.drop_parity) {
        status = wt_send_parity(channel, outbound->transfer_id, stripe, outbound->fec_k, parity,
                                outbound->chunk_size);
      }
      pthread_mutex_unlock(&channel->mutex);
    }
  }
  if (status == WT_OK && held_length > 0U) {
    pthread_mutex_lock(&channel->mutex);
    status = wt_send_datagram(channel, held, held_length);
    pthread_mutex_unlock(&channel->mutex);
  }
  return status;
}

/* Only the sending side advances the FIFO. Background retries and ACK handling
 * inspect published slots under mutex and never advance the FIFO. */
static int wt_reap_inline_tx_nonblocking(wt_tb4_message_channel_t *channel) {
  if (channel->inline_tx_count == 0U) return WT_OK;
  pthread_mutex_lock(&channel->mutex);
  int status = wt_channel_status_locked(channel);
  while (status == WT_OK && channel->inline_tx_count > 0U) {
    wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[channel->inline_tx_head];
    if (!atomic_load_explicit(&slot->done, memory_order_acquire)) break;
    if (!slot->done_payload.sha256_ok) {
      channel->terminal_status = status = WT_ERR_PROTOCOL;
      channel->protocol_poison_events++;
      wt_notify_waiters(channel);
      break;
    }
    channel->stats.messages_sent++;
    channel->stats.last_sha256_ok = 1;
    slot->active = 0;
    channel->inline_tx_head = (channel->inline_tx_head + 1U) & (WT_INLINE_TX_SLOTS - 1U);
    channel->inline_tx_count--;
  }
  pthread_mutex_unlock(&channel->mutex);
  return status;
}

static int wt_wait_oldest_inline_tx(wt_tb4_message_channel_t *channel, uint64_t max_wait_us) {
  if (channel->inline_tx_count == 0U) return WT_OK;
  wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[channel->inline_tx_head];
  pthread_mutex_lock(&channel->mutex);
  uint64_t deadline = slot->deadline_us;
  if (max_wait_us > 0) {
    uint64_t observation_deadline = wt_now_us() + max_wait_us;
    if (observation_deadline < deadline) deadline = observation_deadline;
  }
  int status = wt_channel_status_locked(channel);
  while (status == WT_OK && !atomic_load_explicit(&slot->done, memory_order_acquire)) {
    uint64_t now = wt_now_us();
    if (now >= deadline) {
      if (now >= slot->deadline_us) {
        channel->terminal_status = WT_ERR_TIMEOUT;
        channel->timeout_poison_events++;
        wt_notify_waiters(channel);
      }
      status = WT_ERR_TIMEOUT;
      break;
    }
    (void)wt_wait(channel, (uint32_t)((deadline - now + 999ULL) / 1000ULL));
    status = wt_channel_status_locked(channel);
  }
  pthread_mutex_unlock(&channel->mutex);
  return status == WT_OK ? wt_reap_inline_tx_nonblocking(channel) : status;
}

static int wt_flush_inline_tx(wt_tb4_message_channel_t *channel, uint64_t max_wait_us) {
  uint64_t deadline = max_wait_us > 0U ? wt_now_us() + max_wait_us : 0U;
  int status = wt_reap_inline_tx_nonblocking(channel);
  if (status != WT_OK) return status;
  while (channel->inline_tx_count > 0U) {
    uint64_t remaining = 0U;
    if (deadline != 0U) {
      uint64_t now = wt_now_us();
      if (now >= deadline) return WT_ERR_TIMEOUT;
      remaining = deadline - now;
    }
    status = wt_wait_oldest_inline_tx(channel, remaining);
    if (status != WT_OK) return status;
  }
  return WT_OK;
}

/* Enqueues and immediately transmits a 1-frame L2 inline message using the 16-slot sliding TX
 * window (caller MUST hold channel->send_mutex). */
static int wt_enqueue_inline_tx_parts(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                      const uint8_t *header_bytes, size_t header_length,
                                      const uint8_t *payload, size_t payload_length) {
  int status = wt_reap_inline_tx_nonblocking(channel);
  if (status != WT_OK) return status;
  if (channel->inline_tx_count >= WT_INLINE_TX_SLOTS) {
    status = wt_wait_oldest_inline_tx(channel, 0ULL);
    if (status != WT_OK) return status;
  }
  uint32_t slot_idx =
      (channel->inline_tx_head + channel->inline_tx_count) & (WT_INLINE_TX_SLOTS - 1U);
  wt_inline_tx_slot_t *slot = &channel->inline_tx_slots[slot_idx];
  size_t total_length = header_length + payload_length;
  uint8_t *frame = channel->inline_tx_frames[slot_idx];
  uint8_t *packet = frame + WTB4_L2_HEADER_SIZE;
  wtb4_hdr_t header;
  memset(&header, 0, sizeof(header));
  header.transfer_id = transfer_id;
  header.flags = WTB4_FLAG_INLINE;
  uint32_t pig_ack = atomic_load_explicit(&channel->piggyback_ack_id, memory_order_acquire);
  if (pig_ack != 0U) {
    header.reserved = pig_ack;
    atomic_store_explicit(&channel->unacked_inline_count, 0U, memory_order_release);
  }
  if (header_length > 0U) memcpy(packet + WTB4_HDR_SIZE, header_bytes, header_length);
  if (payload_length > 0U) memcpy(packet + WTB4_HDR_SIZE + header_length, payload, payload_length);
  wt_seal_packet(packet, &header, total_length);
  size_t frame_len = WTB4_L2_HEADER_SIZE + WTB4_HDR_SIZE + total_length;
  pthread_mutex_lock(&channel->mutex);
  status = wt_channel_status_locked(channel);
  if (status != WT_OK) {
    pthread_mutex_unlock(&channel->mutex);
    return status;
  }
  memset(&slot->done_payload, 0, sizeof(slot->done_payload));
  slot->transfer_id = transfer_id;
  slot->frame_len = frame_len;
  slot->sent_us = 0ULL; /* Publish the retry clock after the initial write. */
  slot->deadline_us = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  atomic_store_explicit(&slot->done, 0U, memory_order_relaxed);
  slot->active = 1;
  wt_reset_faults(&channel->next_faults);
  channel->stats.last_packets_total = 1U;
  channel->stats.last_sha256_ok = 0;

  ssize_t written;
  do {
    written = write(channel->fd, frame, frame_len);
  } while (written < 0 && errno == EINTR && !channel->closed);
  if (channel->trace_io) {
    fprintf(stderr, "TB4IO inline-write ifname=%s transfer=%u written=%zd errno=%d\n",
            channel->ifname, transfer_id, written, written < 0 ? errno : 0);
  }
  if (written < 0) {
    status = wt_send_datagram(channel, packet, WTB4_HDR_SIZE + total_length);
    if (status != WT_OK) {
      slot->active = 0;
      pthread_mutex_unlock(&channel->mutex);
      return status;
    }
  }
  channel->inline_tx_count++;
  slot->sent_us = wt_now_us();
  uint64_t retry = slot->sent_us + WT_INLINE_RETRY_US;
  if (slot->deadline_us < retry) retry = slot->deadline_us;
  if (retry < channel->receiver_poll_deadline) {
    channel->receiver_poll_deadline = 0ULL;
    wt_wake_receiver(channel);
  }
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

int32_t wt_tb4_message_channel_send(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                    const uint8_t *data, size_t length) {
  if (channel == NULL || transfer_id == 0U || (data == NULL && length > 0U)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  if (length > channel->max_message_bytes) return WT_ERR_MESSAGE_TOO_LARGE;
  if (length <= WTB4_DEFAULT_CHUNK_SIZE && wt_tb4_message_channel_is_l2_inline_capable(channel)) {
    pthread_mutex_lock(&channel->send_mutex);
    int rc = wt_enqueue_inline_tx_parts(channel, transfer_id, data, length, NULL, 0U);
    pthread_mutex_unlock(&channel->send_mutex);
    return rc;
  }
  pthread_mutex_lock(&channel->send_mutex);
  int prev_status = wt_flush_inline_tx(channel, 0ULL);
  if (prev_status != WT_OK) {
    pthread_mutex_unlock(&channel->send_mutex);
    return prev_status;
  }
  pthread_mutex_lock(&channel->mutex);
  int status = wt_channel_status_locked(channel);
  if (status != WT_OK) {
    pthread_mutex_unlock(&channel->mutex);
    pthread_mutex_unlock(&channel->send_mutex);
    return status;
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
  outbound->window_start = 0U;
  uint32_t window_packets = wt_bulk_window_packets(outbound->fec_k);
  outbound->window_end =
      outbound->total_packets > window_packets ? window_packets : outbound->total_packets;
  outbound->window_serial = 1U;
  outbound->faults = channel->next_faults;
  wt_reset_faults(&channel->next_faults);
  channel->stats.last_packets_total = outbound->total_packets;
  channel->stats.last_sha256_ok = 0;
  pthread_mutex_unlock(&channel->mutex);

  /* Inline L2 sends were already handled above via wt_enqueue_inline_tx_parts. */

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
  atomic_store_explicit(&channel->tx_done, 0U, memory_order_release);
  uint64_t deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  pthread_mutex_lock(&channel->mutex);
  status = wt_channel_status_locked(channel);
  if (status == WT_OK) {
    status = wt_send_control(channel, transfer_id, WTB4_FLAG_START, &start, sizeof(start), 0U);
  }
  pthread_mutex_unlock(&channel->mutex);
  if (status == WT_OK) {
    status = wt_transmit_packets(channel, outbound, 1, 0U, outbound->window_end);
    if (status == WT_OK) outbound->last_data_sent_us = wt_now_us();
  }

  int windowed = outbound->total_packets > WT_BULK_WINDOW_PACKETS;
  /* Fast user-space spin-poll (~300 us) for DONE before kernel condvar sleep. */
  if (status == WT_OK && !windowed) {
    uint64_t spin_until = wt_now_us() + 300ULL;
    while (wt_now_us() < spin_until) {
      if (atomic_load_explicit(&channel->tx_done, memory_order_acquire) != 0U) break;
#if defined(__aarch64__)
      __asm__ __volatile__("yield");
#else
      sched_yield();
#endif
    }
  }
  if (status == WT_OK &&
      (windowed || atomic_load_explicit(&channel->tx_done, memory_order_acquire) == 0U)) {
    if (outbound->faults.delay_fin != 0U) {
      useconds_t delay = (useconds_t)outbound->faults.delay_fin;
      outbound->faults.delay_fin = 0U;
      usleep(delay);
    }
    pthread_mutex_lock(&channel->mutex);
    status = wt_send_outbound_fin(channel, outbound, windowed);
    pthread_mutex_unlock(&channel->mutex);
  }

  uint64_t last_start = wt_now_us();
  int start_retried = 0;
  int replayed = 0;
  while (status == WT_OK && wt_now_us() < deadline) {
    int need_start = 0;
    int need_data = 0;
    int data_apply_faults = 0;
    uint32_t data_start = 0U;
    uint32_t data_end = 0U;
    pthread_mutex_lock(&channel->mutex);
    status = wt_channel_status_locked(channel);
    if (status != WT_OK) {
      pthread_mutex_unlock(&channel->mutex);
      break;
    }
    if (outbound->done) {
      status = outbound->done_payload.sha256_ok != 0U ? WT_OK : WT_ERR_PROTOCOL;
      if (status == WT_OK) {
        channel->stats.messages_sent++;
        channel->stats.last_sha256_ok = 1;
      }
      pthread_mutex_unlock(&channel->mutex);
      break;
    }
    uint64_t now = wt_now_us();
    if (!outbound->ready) {
      need_start = 1;
    } else if (windowed && outbound->window_credit) {
      outbound->window_credit = 0;
      if (outbound->window_end < outbound->total_packets) {
        outbound->window_start = outbound->window_end;
        outbound->window_end = outbound->window_start + wt_bulk_window_packets(outbound->fec_k);
        if (outbound->window_end > outbound->total_packets) {
          outbound->window_end = outbound->total_packets;
        }
        outbound->window_serial++;
        need_data = 1;
        data_apply_faults = 1;
        data_start = outbound->window_start;
        data_end = outbound->window_end;
        last_start = now;
      }
    } else if (start_retried && !replayed) {
      need_data = 1;
      data_start = outbound->window_start;
      data_end = outbound->window_end;
      replayed = 1;
    } else if (now - last_start >= 500U) {
      status = wt_send_outbound_fin(channel, outbound, windowed);
      last_start = now;
      if (status == WT_OK) (void)wt_wait(channel, 1U);
    } else {
      (void)wt_wait(channel, 1U);
    }
    pthread_mutex_unlock(&channel->mutex);
    now = wt_now_us();
    if (need_start) {
      if (now - last_start >= 2000U) {
        pthread_mutex_lock(&channel->mutex);
        status = wt_channel_status_locked(channel);
        if (status == WT_OK)
          status =
              wt_send_control(channel, transfer_id, WTB4_FLAG_START, &start, sizeof(start), 0U);
        pthread_mutex_unlock(&channel->mutex);
        start_retried = 1;
        last_start = now;
      }
      if (status == WT_OK) {
        pthread_mutex_lock(&channel->mutex);
        if (!channel->closed && !outbound->done && !outbound->ready) {
          (void)wt_wait(channel, 1U);
        }
        pthread_mutex_unlock(&channel->mutex);
      }
    }
    if (need_data && status == WT_OK) {
      status = wt_transmit_packets(channel, outbound, data_apply_faults, data_start, data_end);
      if (status == WT_OK) {
        outbound->last_data_sent_us = wt_now_us();
        if (windowed) {
          pthread_mutex_lock(&channel->mutex);
          status = wt_send_outbound_fin(channel, outbound, 1);
          pthread_mutex_unlock(&channel->mutex);
          last_start = wt_now_us();
        }
      }
    }
  }
  pthread_mutex_lock(&channel->mutex);
  if (status == WT_OK) status = wt_channel_status_locked(channel);
  if (status == WT_OK && !outbound->done) status = WT_ERR_TIMEOUT;
  outbound->active = 0;
  pthread_cond_broadcast(&channel->condition);
  pthread_mutex_unlock(&channel->mutex);
  pthread_mutex_unlock(&channel->send_mutex);
  return status;
}

int32_t wt_tb4_message_channel_recv(wt_tb4_message_channel_t *channel, uint8_t *buffer,
                                    size_t capacity, size_t *out_length) {
  if (channel == NULL || buffer == NULL || out_length == NULL) return WT_ERR_INVALID_ARGUMENT;
  uint64_t deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  /* User-space spin-poll (~2500 us) to avoid kernel condvar wakeup latency across rank skew. */
  if (channel->fg_spin_us > 0ULL &&
      atomic_load_explicit(&channel->rx_queued, memory_order_acquire) == 0U) {
    uint64_t spin_until = wt_now_us() + channel->fg_spin_us;
    uint32_t spin_it = 0U;
    while (atomic_load_explicit(&channel->rx_queued, memory_order_acquire) == 0U) {
#if defined(__aarch64__)
      __asm__ __volatile__("yield");
      __asm__ __volatile__("yield");
#else
      sched_yield();
#endif
      if ((++spin_it & 31U) == 0U && wt_now_us() >= spin_until) break;
    }
  }
  pthread_mutex_lock(&channel->mutex);
  while (channel->queue_head == NULL && wt_channel_status_locked(channel) == WT_OK) {
    uint64_t now = wt_now_us();
    if (now >= deadline) {
      pthread_mutex_unlock(&channel->mutex);
      return WT_ERR_TIMEOUT;
    }
    uint64_t remaining_ms = (deadline - now + 999ULL) / 1000ULL;
    if (remaining_ms > 100U) remaining_ms = 100U;
    (void)wt_wait(channel, (uint32_t)remaining_ms);
  }
  int status = wt_channel_status_locked(channel);
  if (status != WT_OK) {
    pthread_mutex_unlock(&channel->mutex);
    return status;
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
  atomic_store_explicit(&channel->rx_queued, channel->queue_count, memory_order_release);
  channel->stats.messages_received++;
  if (message->from_pool) {
    message->from_pool = 0;
  } else {
    free(message->data);
    free(message);
  }
  if (channel->queue_count >= channel->max_queued_messages - 1U) {
    wt_maybe_finish_inbound(channel, 0);
    wt_notify_waiters(channel);
  }
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

int32_t wt_tb4_message_channel_last_error(void) {
  return wt_get_last_error();
}

uint16_t wt_tb4_message_channel_local_port(const wt_tb4_message_channel_t *channel) {
  return channel != NULL ? channel->local_port : 0U;
}

uint64_t wt_tb4_message_channel_bpf_spin_us(const wt_tb4_message_channel_t *channel) {
  return channel != NULL ? channel->bpf_spin_us : 0U;
}

int32_t wt_tb4_message_channel_is_l2_inline_capable(wt_tb4_message_channel_t *channel) {
  if (channel == NULL || atomic_load_explicit(&channel->closed, memory_order_acquire) ||
      channel->transport != WT_TRANSPORT_L2) {
    return 0;
  }
  pthread_mutex_lock(&channel->mutex);
  const wt_message_faults_t f = channel->next_faults;
  int closed = atomic_load_explicit(&channel->closed, memory_order_acquire);
  pthread_mutex_unlock(&channel->mutex);
  if (closed) return 0;
  return (f.drop_data == WT_NONE_U32 && f.drop_parity == WT_NONE_U32 &&
          f.hold_data == WT_NONE_U32 && f.duplicate_data == WT_NONE_U32 &&
          f.wrong_transfer_data == WT_NONE_U32 && f.corrupt_data == WT_NONE_U32 &&
          f.truncate_data == WT_NONE_U32 && f.send_error == WT_NONE_U32 &&
          f.send_error_persistent == 0U)
             ? 1
             : 0;
}

int32_t wt_tb4_message_channel_send_parts(wt_tb4_message_channel_t *channel, uint32_t transfer_id,
                                          const uint8_t *header_bytes, size_t header_length,
                                          const uint8_t *payload, size_t payload_length) {
  if (channel == NULL || transfer_id == 0U || header_bytes == NULL ||
      (payload == NULL && payload_length > 0U)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  if (header_length > channel->max_message_bytes ||
      payload_length > channel->max_message_bytes - header_length) {
    return WT_ERR_MESSAGE_TOO_LARGE;
  }
  size_t total_length = header_length + payload_length;
  if (total_length <= WTB4_DEFAULT_CHUNK_SIZE &&
      wt_tb4_message_channel_is_l2_inline_capable(channel)) {
    pthread_mutex_lock(&channel->send_mutex);
    int status = wt_enqueue_inline_tx_parts(channel, transfer_id, header_bytes, header_length,
                                            payload, payload_length);
    pthread_mutex_unlock(&channel->send_mutex);
    return status;
  }
  uint8_t *combined = (uint8_t *)malloc(total_length > 0U ? total_length : 1U);
  if (combined == NULL) return wt_io_failure(ENOMEM);
  memcpy(combined, header_bytes, header_length);
  if (payload_length > 0U) memcpy(combined + header_length, payload, payload_length);
  int32_t rc = wt_tb4_message_channel_send(channel, transfer_id, combined, total_length);
  free(combined);
  return rc;
}

static int32_t wt_receive_parts(wt_tb4_message_channel_t *channel, uint8_t *out_header,
                                size_t header_length, uint8_t *out_payload, size_t payload_capacity,
                                size_t *out_payload_length, wt_tb4_header_validator_t validate,
                                void *context) {
  uint64_t deadline = wt_now_us() + (uint64_t)channel->timeout_ms * 1000ULL;
  if (channel->fg_spin_us > 0ULL &&
      atomic_load_explicit(&channel->rx_queued, memory_order_acquire) == 0U) {
    uint64_t spin_until = wt_now_us() + channel->fg_spin_us;
    uint32_t spin_it = 0U;
    while (atomic_load_explicit(&channel->rx_queued, memory_order_acquire) == 0U) {
#if defined(__aarch64__)
      __asm__ __volatile__("yield");
      __asm__ __volatile__("yield");
#else
      sched_yield();
#endif
      if ((++spin_it & 31U) == 0U && wt_now_us() >= spin_until) break;
    }
  }
  pthread_mutex_lock(&channel->mutex);
  while (channel->queue_head == NULL && wt_channel_status_locked(channel) == WT_OK) {
    uint64_t now = wt_now_us();
    if (now >= deadline) {
      pthread_mutex_unlock(&channel->mutex);
      return WT_ERR_TIMEOUT;
    }
    uint64_t remaining_ms = (deadline - now + 999ULL) / 1000ULL;
    if (remaining_ms > 100U) remaining_ms = 100U;
    (void)wt_wait(channel, (uint32_t)remaining_ms);
  }
  int status = wt_channel_status_locked(channel);
  if (status != WT_OK) {
    pthread_mutex_unlock(&channel->mutex);
    return status;
  }
  wt_queued_message_t *message = channel->queue_head;
  uint8_t header_stack[64];
  uint8_t *header_copy = NULL;
  size_t body_len = 0U;
  int needs_external_validation = 0;

  if (message->length < header_length) {
    if (validate == NULL) {
      pthread_mutex_unlock(&channel->mutex);
      return WT_ERR_PROTOCOL;
    }
    status = WT_ERR_PROTOCOL;
  } else {
    body_len = message->length - header_length;
    if (out_header != NULL) memcpy(out_header, message->data, header_length);
    if (out_payload_length != NULL) *out_payload_length = body_len;
    if (validate != NULL) {
      if (header_length <= sizeof(header_stack)) {
        header_copy = header_stack;
      } else {
        header_copy = (uint8_t *)malloc(header_length);
        if (header_copy == NULL) {
          pthread_mutex_unlock(&channel->mutex);
          return wt_io_failure(ENOMEM);
        }
      }
      if (header_length > 0U) memcpy(header_copy, message->data, header_length);
      needs_external_validation = 1;
    } else if (body_len > payload_capacity) {
      status = WT_ERR_BUFFER_TOO_SMALL;
    } else if (body_len != 0U) {
      memcpy(out_payload, message->data + header_length, body_len);
    }
  }

  /* Dequeue the message under mutex, then run any user-supplied validator and
   * payload copy outside channel->mutex so a slow validator or large copy never
   * blocks the receiver thread from processing incoming packets or DONE ACKs. */
  channel->queue_head = message->next;
  if (channel->queue_head == NULL) channel->queue_tail = NULL;
  channel->queue_count--;
  atomic_store_explicit(&channel->rx_queued, channel->queue_count, memory_order_release);
  if (!needs_external_validation) {
    if (status == WT_OK) channel->stats.messages_received++;
    if (message->from_pool) {
      message->from_pool = 0;
    } else {
      free(message->data);
      free(message);
    }
    if (channel->queue_count >= channel->max_queued_messages - 1U) {
      wt_maybe_finish_inbound(channel, 0);
      wt_notify_waiters(channel);
    }
    pthread_mutex_unlock(&channel->mutex);
    return status;
  }
  if (channel->queue_count >= channel->max_queued_messages - 1U) {
    wt_maybe_finish_inbound(channel, 0);
    wt_notify_waiters(channel);
  }
  pthread_mutex_unlock(&channel->mutex);

  if (!validate(context, header_copy, body_len)) {
    status = WT_ERR_PROTOCOL;
  } else if (body_len > payload_capacity) {
    status = WT_ERR_BUFFER_TOO_SMALL;
  } else if (body_len != 0U) {
    memcpy(out_payload, message->data + header_length, body_len);
  }
  if (header_copy != header_stack) free(header_copy);

  pthread_mutex_lock(&channel->mutex);
  if (status == WT_OK) channel->stats.messages_received++;
  if (message->from_pool) {
    message->from_pool = 0;
  } else {
    free(message->data);
    free(message);
  }
  pthread_mutex_unlock(&channel->mutex);
  return status;
}

int32_t wt_tb4_message_channel_recv_parts(wt_tb4_message_channel_t *channel, uint8_t *out_header,
                                          size_t header_length, uint8_t *out_payload,
                                          size_t payload_capacity, size_t *out_payload_length) {
  if (channel == NULL || out_header == NULL || out_payload == NULL || out_payload_length == NULL) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  return wt_receive_parts(channel, out_header, header_length, out_payload, payload_capacity,
                          out_payload_length, NULL, NULL);
}

int32_t wt_tb4_message_channel_recv_checked_parts(wt_tb4_message_channel_t *channel,
                                                  size_t header_length, uint8_t *payload,
                                                  size_t capacity,
                                                  wt_tb4_header_validator_t validate,
                                                  void *context) {
  if (channel == NULL || payload == NULL || validate == NULL) return WT_ERR_INVALID_ARGUMENT;
  return wt_receive_parts(channel, NULL, header_length, payload, capacity, NULL, validate, context);
}

int32_t wt_tb4_message_channel_flush_inline(wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&channel->send_mutex);
  int status = wt_flush_inline_tx(channel, 0ULL);
  pthread_mutex_unlock(&channel->send_mutex);
  return status;
}

int32_t wt_tb4_message_channel_inject_fault(wt_tb4_message_channel_t *channel, int32_t fault,
                                            uint32_t packet_index) {
  if (channel == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&channel->send_mutex);
  (void)wt_flush_inline_tx(channel, 0ULL);
  pthread_mutex_unlock(&channel->send_mutex);
  pthread_mutex_lock(&channel->mutex);
  if (channel->closed) {
    pthread_mutex_unlock(&channel->mutex);
    return WT_ERR_CLOSED;
  }
  uint32_t *target = NULL;
  switch (fault) {
    case WT_TB4_FAULT_DROP_DATA:
      target = &channel->next_faults.drop_data;
      break;
    case WT_TB4_FAULT_DROP_PARITY:
      target = &channel->next_faults.drop_parity;
      break;
    case WT_TB4_FAULT_HOLD_DATA:
      target = &channel->next_faults.hold_data;
      break;
    case WT_TB4_FAULT_DUPLICATE_DATA:
      target = &channel->next_faults.duplicate_data;
      break;
    case WT_TB4_FAULT_WRONG_TRANSFER_DATA:
      target = &channel->next_faults.wrong_transfer_data;
      break;
    case WT_TB4_FAULT_CORRUPT_DATA:
      target = &channel->next_faults.corrupt_data;
      break;
    case WT_TB4_FAULT_TRUNCATE_DATA:
      target = &channel->next_faults.truncate_data;
      break;
    case WT_TB4_FAULT_SEND_ERROR:
      target = &channel->next_faults.send_error;
      break;
    case WT_TB4_FAULT_SEND_ERROR_PERSISTENT:
      target = &channel->next_faults.send_error_persistent;
      break;
    case WT_TB4_FAULT_DROP_FIN:
      target = &channel->next_faults.drop_fin;
      break;
    case WT_TB4_FAULT_DROP_NACK:
      target = &channel->next_faults.drop_nack;
      break;
    case WT_TB4_FAULT_DUPLICATE_NACK:
      target = &channel->next_faults.duplicate_nack;
      break;
    case WT_TB4_FAULT_DROP_READY:
      target = &channel->next_faults.drop_ready;
      break;
    case WT_TB4_FAULT_DROP_DONE:
      target = &channel->next_faults.drop_done;
      break;
    case WT_TB4_FAULT_SEND_ERROR_REPLAY:
      target = &channel->next_faults.send_error_replay;
      break;
    case WT_TB4_FAULT_DELAY_FIN:
      target = &channel->next_faults.delay_fin;
      break;
    case WT_TB4_FAULT_SEND_ERROR_FIN:
      target = &channel->next_faults.send_error_fin;
      break;
    case WT_TB4_FAULT_DELAY_DONE:
      target = &channel->next_faults.delay_done;
      break;
    default:
      break;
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
  /* Reap already-acknowledged inline TX slots without sleeping on unacked slots
   * so monitoring/statistics queries never stall behind peer latency. */
  if (pthread_mutex_trylock(&channel->send_mutex) == 0) {
    (void)wt_reap_inline_tx_nonblocking(channel);
    pthread_mutex_unlock(&channel->send_mutex);
  }
  pthread_mutex_lock(&channel->mutex);
  *out_stats = channel->stats;
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

int32_t wt_tb4_message_channel_get_diagnostics(wt_tb4_message_channel_t *channel,
                                               wt_tb4_message_channel_diagnostics_t *out_diag) {
  if (channel == NULL || out_diag == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&channel->mutex);
  out_diag->terminal_status = channel->terminal_status;
  out_diag->terminal_errno = channel->terminal_errno;
  out_diag->timeout_poison_events = channel->timeout_poison_events;
  out_diag->io_poison_events = channel->io_poison_events;
  out_diag->protocol_poison_events = channel->protocol_poison_events;
  out_diag->overlapping_start_packets = channel->overlapping_start_packets;
  pthread_mutex_unlock(&channel->mutex);
  return WT_OK;
}

void wt_tb4_message_channel_close(wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return;
  /* Serialize concurrent close/destroy callers so a second caller waits until
   * sender drain, receiver pthread_join, queue cleanup, and fd close complete. */
  pthread_mutex_lock(&channel->lifecycle_mutex);
  if (channel->close_completed) {
    pthread_mutex_unlock(&channel->lifecycle_mutex);
    return;
  }
  /* An active sender holds send_mutex even while waiting for the peer. Allow
   * an idle sender's final inline ACK to arrive, but cancel active I/O before
   * joining it. Otherwise shutdown can stall for the full transfer timeout. */
  int have_send_mutex = pthread_mutex_trylock(&channel->send_mutex) == 0;
  if (have_send_mutex) (void)wt_flush_inline_tx(channel, 5000ULL);
  pthread_mutex_lock(&channel->mutex);
  atomic_store_explicit(&channel->closed, 1, memory_order_release);
  wt_wake_receiver(channel);
  pthread_cond_broadcast(&channel->condition);
  pthread_mutex_unlock(&channel->mutex);
  if (!have_send_mutex) pthread_mutex_lock(&channel->send_mutex);
  pthread_mutex_unlock(&channel->send_mutex);
  if (channel->receiver_started) {
    pthread_join(channel->receiver_thread, NULL);
    channel->receiver_started = 0;
  }
  pthread_mutex_lock(&channel->mutex);
  wt_clear_inbound(&channel->inbound);
  wt_queued_message_t *message = channel->queue_head;
  while (message != NULL) {
    wt_queued_message_t *next = message->next;
    if (message->from_pool) {
      message->from_pool = 0;
    } else {
      free(message->data);
      free(message);
    }
    message = next;
  }
  channel->queue_head = NULL;
  channel->queue_tail = NULL;
  channel->queue_count = 0U;
  atomic_store_explicit(&channel->rx_queued, 0U, memory_order_release);
  pthread_mutex_unlock(&channel->mutex);
  if (channel->transport == WT_TRANSPORT_UNIX && channel->unix_path[0] != '\0') {
    (void)unlink(channel->unix_path);
    channel->unix_path[0] = '\0';
  }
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
  channel->close_completed = 1;
  pthread_mutex_unlock(&channel->lifecycle_mutex);
}

void wt_tb4_message_channel_destroy(wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return;
  wt_tb4_message_channel_close(channel);
  pthread_cond_destroy(&channel->condition);
  pthread_mutex_destroy(&channel->lifecycle_mutex);
  pthread_mutex_destroy(&channel->send_mutex);
  pthread_mutex_destroy(&channel->mutex);
  free(channel);
}

/* Detach the redundant 0x88B5 message-channel BPF fd and receiver pthread after
 * a V2 0x88B8 ring wraps the channel (`V3-IDEA-16`).  Preserves `local_mac`,
 * `peer_mac`, `ifname`, and `timeout_ms` on the channel struct while removing
 * the second kernel BPF filter tap and idle receiver thread on the interface. */
static void wt_tb4_message_channel_detach_l2_tap(wt_tb4_message_channel_t *channel) {
  if (channel == NULL || channel->transport != WT_TRANSPORT_L2) return;
  pthread_mutex_lock(&channel->lifecycle_mutex);
  if (channel->close_completed) {
    pthread_mutex_unlock(&channel->lifecycle_mutex);
    return;
  }
  pthread_mutex_lock(&channel->mutex);
  atomic_store_explicit(&channel->closed, 1, memory_order_release);
  wt_wake_receiver(channel);
  pthread_cond_broadcast(&channel->condition);
  pthread_mutex_unlock(&channel->mutex);
  if (channel->receiver_started) {
    pthread_join(channel->receiver_thread, NULL);
    channel->receiver_started = 0;
  }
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
  pthread_mutex_unlock(&channel->lifecycle_mutex);
}

/* ------------------------------------------------------------------------ */
/* V2 four-rank direct-polled raw-L2 ring                                    */
/* ------------------------------------------------------------------------ */

#define TB4_V2_L2_ETHERTYPE 0x88B8U
#define TB4_V2_FRAME_ELEMS 32704U /* 65,408 B + 40 B hdr = 65,448 B <= 65,500 B native AppleThunderboltIP super-jumbo MTU! (`M=6` = 1 frame, `M=20` = 2 frames!) */
#define TB4_V2_FRAME_BYTES (TB4_V2_FRAME_ELEMS * 2U)
#define TB4_V2_RANK_COUNT 4U
#define TB4_V2_GROUP_FRAMES 4U
#define TB4_V2_OP_ALLREDUCE 1U
#define TB4_V2_OP_BROADCAST 2U
#define TB4_V2_OP_GREEDY_GATHER 3U
#define TB4_V2_OP_HELLO 4U
#define TB4_V2_OP_ALLGATHER 5U
#define TB4_V2_HEADER_MAGIC 0x32565241U /* "V2AR" */
#define TB4_V2_HEADER_VERSION 1U

/* The on-wire header is 40 bytes (including trailing CRC32C at offset 36). */
#define TB4_V2_WIRE_HEADER_BYTES 40U
#define TB4_V2_MAX_L2_FRAME_BYTES \
  (WTB4_L2_HEADER_SIZE + TB4_V2_WIRE_HEADER_BYTES + TB4_V2_FRAME_BYTES)
#define TB4_V2_RX_RING_SLOTS 64U

typedef struct tb4_v2_header {
  uint32_t magic;
  uint32_t version;
  uint32_t operation;
  uint32_t step_seq;
  uint32_t group;
  uint32_t hop;
  uint32_t chunk;
  uint32_t sender_rank;
  uint32_t payload_bytes;
} tb4_v2_header_t;

/* Compact stash header + 64-bit occupancy bitmap (`V3-IDEA-17`): keeps all 64
 * headers in ~2.3 KB (vs striding 64 * 65.4 KB = 4.2 MB across 1,000+ pages)
 * while payload slots are touched only when storing an unmatched frame or
 * popping a matched one. */
typedef struct tb4_v2_rx_payload_slot {
  uint8_t payload[TB4_V2_FRAME_BYTES];
} tb4_v2_rx_payload_slot_t;

typedef int (*tb4_v2_rx_direct_fn)(const tb4_v2_header_t *hdr,
                                   const uint8_t *payload,
                                   void *ctx);

struct tb4_v2_ring {
  wt_tb4_message_channel_t *next;
  wt_tb4_message_channel_t *previous;
  int fd_next;
  int fd_prev;
  u_int bpf_len_next;
  u_int bpf_len_prev;
  uint8_t *bpf_buf_next;
  uint8_t *bpf_buf_prev;
  int peer_ready_next;
  int peer_ready_prev;
  int ring_mlocked;
  int bpf_next_mlocked;
  int bpf_prev_mlocked;
  int peer_slices_mlocked[4];
  uint8_t rank;
  pthread_t helper_thread;
  int helper_started;
  int helper_wake_read;
  int helper_wake_write;
  atomic_int helper_parked;
  atomic_int helper_stop;
  atomic_uint_least32_t helper_job_seq;
  atomic_uint_least32_t helper_done_seq;
  atomic_int helper_pause;
  int32_t helper_status;
  int helper_op;
  uint16_t *helper_inout;
  uint16_t *helper_prev_out;
  uint16_t *helper_opp_out;
  size_t helper_count;
  uint32_t helper_step_seq;
  atomic_int helper_prev_ready;
  pthread_mutex_t mutex;
  uint32_t transfer_ids[2];
  uint16_t *work;
  size_t work_elements;
  uint16_t *peer_slices[4];
  size_t slice_elements;
  uint16_t *pipe_slices[2][3];
  int pipe_active[2];
  int pipe_relayed[2];
  uint32_t pipe_seq[2];
  size_t pipe_count[2];
  uint64_t rx_occ_next;
  uint64_t rx_occ_prev;
  tb4_v2_header_t rx_hdr_next[TB4_V2_RX_RING_SLOTS];
  tb4_v2_header_t rx_hdr_prev[TB4_V2_RX_RING_SLOTS];
  tb4_v2_rx_payload_slot_t rx_next[TB4_V2_RX_RING_SLOTS];
  tb4_v2_rx_payload_slot_t rx_prev[TB4_V2_RX_RING_SLOTS];
  uint8_t tx_frame_next[TB4_V2_MAX_L2_FRAME_BYTES];
  uint8_t tx_frame_prev[TB4_V2_MAX_L2_FRAME_BYTES];
  tb4_v2_ring_stats_t stats;
};

static void tb4_v2_wake_helper_if_parked(tb4_msg_channel_t *ring) {
  if (ring == NULL || ring->helper_wake_write < 0) return;
  if (atomic_load_explicit(&ring->helper_parked, memory_order_acquire)) {
    uint8_t byte = 1U;
    (void)write(ring->helper_wake_write, &byte, 1U);
  }
}
void tb4_v2_arm64_yield(void) { tb4_arm64_yield(); }
void tb4_v2_ring_set_helper_pause(tb4_msg_channel_t *ring, int pause) {
  if (ring == NULL) return;
  int want_pause = pause != 0 ? 1 : 0;
  int prev = atomic_exchange_explicit(&ring->helper_pause, want_pause, memory_order_acq_rel);
  if (prev != 0 && want_pause == 0) {
    tb4_v2_wake_helper_if_parked(ring);
  }
}
void tb4_v2_fence_acquire(void) { tb4_fence_acquire(); }
void tb4_v2_fence_release(void) { tb4_fence_release(); }
uint32_t tb4_v2_flag_load_acquire(const uint32_t *ptr) {
  return __atomic_load_n(ptr, __ATOMIC_ACQUIRE);
}
void tb4_v2_flag_store_release(uint32_t *ptr, uint32_t value) {
  __atomic_store_n(ptr, value, __ATOMIC_RELEASE);
}
uint32_t tb4_v2_flag_load_relaxed(const uint32_t *ptr) {
  return __atomic_load_n(ptr, __ATOMIC_RELAXED);
}
int32_t tb4_v2_wait_ring_publish(const uint32_t *src, uint32_t tag16, size_t count,
                                 uint32_t timeout_ms, uint32_t sleep_us) {
  if (src == NULL || count > 131072U) return -1;
  size_t i = 0U;
  uint32_t spins = 0U;
  const uint64_t deadline = wt_now_us() + (uint64_t)timeout_ms * 1000ULL;
  while (i < count) {
    const uint32_t word = __atomic_load_n(src + i, __ATOMIC_RELAXED);
    if ((word >> 16) == tag16) {
      i++;
      continue;
    }
    spins++;
    if (sleep_us > 0U) {
      if ((spins & 15U) == 0U) (void)usleep(sleep_us);
    } else if ((spins & 7U) == 0U) {
      tb4_arm64_yield();
    }
    if ((spins & 0xFFFU) == 0U && wt_now_us() > deadline) return -1;
  }
  return 0;
}
static int32_t tb4_v2_pipeline_pump_locked(tb4_msg_channel_t *ch);

int32_t tb4_v2_wait_ring_publish_pump(tb4_msg_channel_t *ring,
                                      const uint32_t *src, uint32_t tag16,
                                      size_t count, uint32_t timeout_ms,
                                      uint32_t sleep_us) {
  if (src == NULL || count > 131072U) return -1;
  size_t i = 0U;
  uint32_t spins = 0U;
  const uint64_t deadline = wt_now_us() + (uint64_t)timeout_ms * 1000ULL;
  while (i < count) {
    const uint32_t word = __atomic_load_n(src + i, __ATOMIC_RELAXED);
    if ((word >> 16) == tag16) {
      i++;
      continue;
    }
    spins++;
    if (ring != NULL && (spins & 15U) == 0U &&
        (ring->pipe_active[0] || ring->pipe_active[1])) {
      pthread_mutex_lock(&ring->mutex);
      (void)tb4_v2_pipeline_pump_locked(ring);
      pthread_mutex_unlock(&ring->mutex);
    } else if (sleep_us > 0U) {
      if ((spins & 15U) == 0U) (void)usleep(sleep_us);
    } else if ((spins & 7U) == 0U) {
      tb4_arm64_yield();
    }
    if ((spins & 0xFFFU) == 0U && wt_now_us() > deadline) return -1;
  }
  return 0;
}
int32_t tb4_v2_try_ring_publish(const uint32_t *src, uint32_t tag16, size_t count) {
  if (src == NULL || count > 131072U) return 0;
  for (size_t i = 0U; i < count; i++) {
    const uint32_t word = __atomic_load_n(src + i, __ATOMIC_RELAXED);
    if ((word >> 16) != tag16) return 0;
  }
  return 1;
}
void tb4_v2_decode_ring_publish(const uint32_t *src, uint16_t *dst, size_t count) {
  size_t i = 0;
#if defined(__aarch64__)
  for (; i + 8 <= count; i += 8) {
    const uint32x4_t a = vld1q_u32(src + i);
    const uint32x4_t b = vld1q_u32(src + i + 4);
    const uint16x8_t out = vcombine_u16(vmovn_u32(a), vmovn_u32(b));
    vst1q_u16(dst + i, out);
  }
#endif
  for (; i < count; ++i) {
    dst[i] = (uint16_t)src[i];
  }
}

int32_t wt_tb4_message_channel_is_l2(const wt_tb4_message_channel_t *channel) {
  if (channel == NULL) return 0;
  return channel->transport == WT_TRANSPORT_L2 &&
                 atomic_load_explicit(&channel->closed, memory_order_acquire) == 0
             ? 1
             : 0;
}

static void tb4_v2_store_u32(uint8_t *out, uint32_t value) {
  out[0] = (uint8_t)(value & 0xFFU);
  out[1] = (uint8_t)((value >> 8) & 0xFFU);
  out[2] = (uint8_t)((value >> 16) & 0xFFU);
  out[3] = (uint8_t)((value >> 24) & 0xFFU);
}

static uint32_t tb4_v2_load_u32(const uint8_t *in) {
  return (uint32_t)in[0] | ((uint32_t)in[1] << 8) | ((uint32_t)in[2] << 16) |
         ((uint32_t)in[3] << 24);
}

/* Opt-in CRC32C bypass for the raw-L2 v2 ring wire header
 * (TTDD_V2_RING_NO_CRC=1). Default off: CRC is computed on TX and verified on
 * RX for every frame. When enabled, TX writes 0 in the CRC field and RX skips
 * verification. ALL ranks must use the same setting — a CRC-verifying rank
 * rejects zero-CRC frames. Ethernet FCS still validates each hop in NIC
 * hardware. Intended for latency measurement on the measured 0-error TB4
 * link; not recommended as a permanent production default. */
static pthread_once_t tb4_v2_no_crc_once = PTHREAD_ONCE_INIT;
static int tb4_v2_no_crc_flag = 0;
static void tb4_v2_no_crc_init(void) {
  const char *env = getenv("TTDD_V2_RING_NO_CRC");
  tb4_v2_no_crc_flag = (env != NULL && strcmp(env, "1") == 0) ? 1 : 0;
}
static int tb4_v2_no_crc_enabled(void) {
  (void)pthread_once(&tb4_v2_no_crc_once, tb4_v2_no_crc_init);
  return tb4_v2_no_crc_flag;
}

static pthread_once_t tb4_v2_l2_flags_once = PTHREAD_ONCE_INIT;
static int tb4_v2_writev_flag = 1;
static int tb4_v2_mlock_flag = 0;
static int tb4_v2_detach_tap_flag = 1;
static int tb4_v2_bitmap_flag = 1;
static int tb4_v2_direct_rx_flag = 1;
static void tb4_v2_l2_flags_init(void) {
  const char *wv = getenv("TTDD_V2_RING_WRITEV");
  if (wv != NULL) tb4_v2_writev_flag = (strcmp(wv, "0") != 0) ? 1 : 0;
  /* `mlock()` is opt-in (`TTDD_V2_RING_MLOCK=1`): on 8 GB nodes with the
   * 4,032 MiB wired GPU arena, pinning an extra ~10 MiB caused measurable S1/S4
   * regressions (+1.5–12.8 ms), whereas eager allocation + page pre-fault
   * without `mlock()` avoids first-collective page faults safely. */
  const char *ml = getenv("TTDD_V2_RING_MLOCK");
  if (ml != NULL) tb4_v2_mlock_flag = (strcmp(ml, "1") == 0) ? 1 : 0;
  const char *dt = getenv("TTDD_V2_RING_DETACH_TAP");
  if (dt != NULL) tb4_v2_detach_tap_flag = (strcmp(dt, "0") != 0) ? 1 : 0;
  const char *bm = getenv("TTDD_V2_RING_STASH_BITMAP");
  if (bm != NULL) tb4_v2_bitmap_flag = (strcmp(bm, "0") != 0) ? 1 : 0;
  const char *dr = getenv("TTDD_V2_RING_DIRECT_RX");
  if (dr != NULL) tb4_v2_direct_rx_flag = (strcmp(dr, "0") != 0) ? 1 : 0;
}
static inline int tb4_v2_writev_enabled(void) {
  (void)pthread_once(&tb4_v2_l2_flags_once, tb4_v2_l2_flags_init);
  return tb4_v2_writev_flag;
}
static inline int tb4_v2_mlock_enabled(void) {
  (void)pthread_once(&tb4_v2_l2_flags_once, tb4_v2_l2_flags_init);
  return tb4_v2_mlock_flag;
}
static inline int tb4_v2_detach_tap_enabled(void) {
  (void)pthread_once(&tb4_v2_l2_flags_once, tb4_v2_l2_flags_init);
  return tb4_v2_detach_tap_flag;
}
static inline int tb4_v2_bitmap_enabled(void) {
  (void)pthread_once(&tb4_v2_l2_flags_once, tb4_v2_l2_flags_init);
  return tb4_v2_bitmap_flag;
}
static inline int tb4_v2_direct_rx_enabled(void) {
  (void)pthread_once(&tb4_v2_l2_flags_once, tb4_v2_l2_flags_init);
  return tb4_v2_direct_rx_flag;
}

static void tb4_v2_prefault_and_mlock(void *ptr, size_t bytes, int *out_locked) {
  if (out_locked != NULL) *out_locked = 0;
  if (ptr == NULL || bytes == 0U) return;
  volatile uint8_t *p = (volatile uint8_t *)ptr;
  const size_t stride = 4096U;
  for (size_t off = 0U; off < bytes; off += stride) {
    p[off] = p[off];
  }
  p[bytes - 1U] = p[bytes - 1U];
  if (tb4_v2_mlock_enabled()) {
    if (mlock(ptr, bytes) == 0 && out_locked != NULL) {
      *out_locked = 1;
    }
  }
}

static void tb4_v2_encode_wire_header(uint8_t out[TB4_V2_WIRE_HEADER_BYTES],
                                      uint32_t operation, uint32_t step_seq,
                                      uint32_t group, uint32_t hop,
                                      uint32_t chunk, uint8_t sender_rank,
                                      size_t payload_bytes,
                                      const uint8_t *payload) {
  tb4_v2_store_u32(out + 0U, TB4_V2_HEADER_MAGIC);
  tb4_v2_store_u32(out + 4U, TB4_V2_HEADER_VERSION);
  tb4_v2_store_u32(out + 8U, operation);
  tb4_v2_store_u32(out + 12U, step_seq);
  tb4_v2_store_u32(out + 16U, group);
  tb4_v2_store_u32(out + 20U, hop);
  tb4_v2_store_u32(out + 24U, chunk);
  tb4_v2_store_u32(out + 28U, (uint32_t)sender_rank);
  tb4_v2_store_u32(out + 32U, (uint32_t)payload_bytes);
  if (tb4_v2_no_crc_enabled()) {
    tb4_v2_store_u32(out + 36U, 0U);
    return;
  }
  uint32_t crc = wt_crc32c_partial(0xFFFFFFFFU, out, 36U);
  if (payload_bytes > 0U && payload != NULL) {
    crc = wt_crc32c_partial(crc, payload, payload_bytes);
  }
  tb4_v2_store_u32(out + 36U, ~crc);
}

static int tb4_v2_decode_and_verify_frame(const uint8_t *body,
                                          size_t body_bytes,
                                          tb4_v2_header_t *out) {
  if (body_bytes < TB4_V2_WIRE_HEADER_BYTES) return 0;
  out->magic = tb4_v2_load_u32(body + 0U);
  out->version = tb4_v2_load_u32(body + 4U);
  out->operation = tb4_v2_load_u32(body + 8U);
  out->step_seq = tb4_v2_load_u32(body + 12U);
  out->group = tb4_v2_load_u32(body + 16U);
  out->hop = tb4_v2_load_u32(body + 20U);
  out->chunk = tb4_v2_load_u32(body + 24U);
  out->sender_rank = tb4_v2_load_u32(body + 28U);
  out->payload_bytes = tb4_v2_load_u32(body + 32U);
  if (out->magic != TB4_V2_HEADER_MAGIC ||
      out->version != TB4_V2_HEADER_VERSION ||
      out->payload_bytes > TB4_V2_FRAME_BYTES ||
      body_bytes < TB4_V2_WIRE_HEADER_BYTES + (size_t)out->payload_bytes) {
    return 0;
  }
  if (tb4_v2_no_crc_enabled()) return 1;
  uint32_t expected_crc = tb4_v2_load_u32(body + 36U);
  uint32_t crc = wt_crc32c_partial(0xFFFFFFFFU, body, 36U);
  if (out->payload_bytes > 0U) {
    crc = wt_crc32c_partial(crc, body + TB4_V2_WIRE_HEADER_BYTES,
                            (size_t)out->payload_bytes);
  }
  return (~crc) == expected_crc;
}

/* Direct raw-L2 frame write on the caller's dedicated BPF fd (link 0 = next,
 * link 1 = previous). Zero mutexes, zero background ACK round-trips.
 * Uses scatter-gather `writev()` (`V3-IDEA-15`) over the 54 B pre-encoded
 * L2+wire header and in-place payload pointer when `total_len >= 60`, with
 * automatic fallback to the contiguous `write()` path on `EINVAL`. */
static int32_t tb4_v2_send_raw(tb4_msg_channel_t *ring, int link,
                               uint32_t operation, uint32_t step_seq,
                               uint32_t group, uint32_t hop, uint32_t chunk,
                               const uint8_t *payload, size_t payload_bytes) {
  if (payload_bytes > (size_t)TB4_V2_FRAME_BYTES) return WT_ERR_INVALID_ARGUMENT;
  int fd = (link == 0) ? ring->fd_next : ring->fd_prev;
  uint8_t *frame = (link == 0) ? ring->tx_frame_next : ring->tx_frame_prev;
  const size_t hdr_bytes = WTB4_L2_HEADER_SIZE + TB4_V2_WIRE_HEADER_BYTES;
  tb4_v2_encode_wire_header(frame + WTB4_L2_HEADER_SIZE, operation, step_seq,
                            group, hop, chunk, ring->rank, payload_bytes,
                            payload);
  size_t total_len = hdr_bytes + payload_bytes;
  if (payload_bytes >= 60U - hdr_bytes && payload != NULL &&
      tb4_v2_writev_enabled()) {
    struct iovec iov[2];
    uintptr_t payload_addr = (uintptr_t)payload;
    iov[0].iov_base = frame;
    iov[0].iov_len = hdr_bytes;
    iov[1].iov_base = (void *)payload_addr;
    iov[1].iov_len = payload_bytes;
    uint64_t deadline = 0ULL;
    for (;;) {
      ssize_t w = writev(fd, iov, 2);
      if (w == (ssize_t)total_len) return WT_OK;
      if (w < 0 && errno == EINVAL) break;
      if (w < 0 && (errno == EINTR || wt_transient_send_error(errno))) {
        if (deadline == 0ULL) deadline = wt_now_us() + 10000000ULL;
        if (wt_now_us() >= deadline) return WT_ERR_TIMEOUT;
        tb4_arm64_yield();
        continue;
      }
      return wt_io_failure(w < 0 ? errno : EIO);
    }
  }
  if (payload_bytes > 0U && payload != NULL) {
    memcpy(frame + hdr_bytes, payload, payload_bytes);
  }
  if (total_len < 60U) {
    memset(frame + total_len, 0, 60U - total_len);
    total_len = 60U;
  }
  uint64_t deadline = 0ULL;
  for (;;) {
    ssize_t w = write(fd, frame, total_len);
    if (w == (ssize_t)total_len) return WT_OK;
    if (w < 0 && (errno == EINTR || wt_transient_send_error(errno))) {
      if (deadline == 0ULL) deadline = wt_now_us() + 10000000ULL;
      if (wt_now_us() >= deadline) return WT_ERR_TIMEOUT;
      tb4_arm64_yield();
      continue;
    }
    return wt_io_failure(w < 0 ? errno : EIO);
  }
}

/* Direct raw-L2 two-segment scatter-gather write (`V3-IDEA-04`) for paired
 * BF16 allreduce payloads (`payloadA` + `payloadB` in a single Ethernet frame,
 * zero intermediate copy). */
static int32_t tb4_v2_send_raw_pair(tb4_msg_channel_t *ring, int link,
                                    uint32_t operation, uint32_t step_seq,
                                    uint32_t group, uint32_t hop, uint32_t chunk,
                                    const uint8_t *payloadA, size_t bytesA,
                                    const uint8_t *payloadB, size_t bytesB) {
  size_t payload_bytes = bytesA + bytesB;
  if (bytesA > (size_t)TB4_V2_FRAME_BYTES ||
      bytesB > (size_t)TB4_V2_FRAME_BYTES - bytesA ||
      payloadA == NULL || payloadB == NULL) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  int fd = (link == 0) ? ring->fd_next : ring->fd_prev;
  uint8_t *frame = (link == 0) ? ring->tx_frame_next : ring->tx_frame_prev;
  const size_t hdr_bytes = WTB4_L2_HEADER_SIZE + TB4_V2_WIRE_HEADER_BYTES;
  uint8_t *hdr = frame + WTB4_L2_HEADER_SIZE;
  tb4_v2_store_u32(hdr + 0U, TB4_V2_HEADER_MAGIC);
  tb4_v2_store_u32(hdr + 4U, TB4_V2_HEADER_VERSION);
  tb4_v2_store_u32(hdr + 8U, operation);
  tb4_v2_store_u32(hdr + 12U, step_seq);
  tb4_v2_store_u32(hdr + 16U, group);
  tb4_v2_store_u32(hdr + 20U, hop);
  tb4_v2_store_u32(hdr + 24U, chunk);
  tb4_v2_store_u32(hdr + 28U, (uint32_t)ring->rank);
  tb4_v2_store_u32(hdr + 32U, (uint32_t)payload_bytes);
  if (tb4_v2_no_crc_enabled()) {
    tb4_v2_store_u32(hdr + 36U, 0U);
  } else {
    uint32_t crc = wt_crc32c_partial(0xFFFFFFFFU, hdr, 36U);
    if (bytesA > 0U) crc = wt_crc32c_partial(crc, payloadA, bytesA);
    if (bytesB > 0U) crc = wt_crc32c_partial(crc, payloadB, bytesB);
    tb4_v2_store_u32(hdr + 36U, ~crc);
  }
  size_t total_len = hdr_bytes + payload_bytes;
  if (payload_bytes >= 60U - hdr_bytes && tb4_v2_writev_enabled()) {
    struct iovec iov[3];
    uintptr_t addrA = (uintptr_t)payloadA;
    uintptr_t addrB = (uintptr_t)payloadB;
    iov[0].iov_base = frame;
    iov[0].iov_len = hdr_bytes;
    iov[1].iov_base = (void *)addrA;
    iov[1].iov_len = bytesA;
    iov[2].iov_base = (void *)addrB;
    iov[2].iov_len = bytesB;
    uint64_t deadline = 0ULL;
    for (;;) {
      ssize_t w = writev(fd, iov, 3);
      if (w == (ssize_t)total_len) return WT_OK;
      if (w < 0 && errno == EINVAL) break;
      if (w < 0 && (errno == EINTR || wt_transient_send_error(errno))) {
        if (deadline == 0ULL) deadline = wt_now_us() + 10000000ULL;
        if (wt_now_us() >= deadline) return WT_ERR_TIMEOUT;
        tb4_arm64_yield();
        continue;
      }
      return wt_io_failure(w < 0 ? errno : EIO);
    }
  }
  if (bytesA > 0U) memcpy(frame + hdr_bytes, payloadA, bytesA);
  if (bytesB > 0U) memcpy(frame + hdr_bytes + bytesA, payloadB, bytesB);
  if (total_len < 60U) {
    memset(frame + total_len, 0, 60U - total_len);
    total_len = 60U;
  }
  uint64_t deadline = 0ULL;
  for (;;) {
    ssize_t w = write(fd, frame, total_len);
    if (w == (ssize_t)total_len) return WT_OK;
    if (w < 0 && (errno == EINTR || wt_transient_send_error(errno))) {
      if (deadline == 0ULL) deadline = wt_now_us() + 10000000ULL;
      if (wt_now_us() >= deadline) return WT_ERR_TIMEOUT;
      tb4_arm64_yield();
      continue;
    }
    return wt_io_failure(w < 0 ? errno : EIO);
  }
}

static int tb4_v2_match_header(const tb4_v2_header_t *hdr, uint32_t operation,
                               uint32_t step_seq, uint32_t group, uint32_t hop,
                               uint32_t chunk, uint8_t expected_sender,
                               size_t expected_payload_bytes) {
  return hdr->operation == operation && hdr->step_seq == step_seq &&
         hdr->group == group && hdr->hop == hop && hdr->chunk == chunk &&
         hdr->sender_rank == (uint32_t)expected_sender &&
         hdr->payload_bytes == (uint32_t)expected_payload_bytes;
}

/* Drains one non-blocking BPF read from link (0 = next, 1 = previous),
 * delivering an exact match immediately into `out_payload` if `want_match`
 * is non-zero (or via `direct_fn` in pipelined multi-frame loops when
 * `V3-IDEA-17` direct RX is active), and stashing unmatched early frames in
 * the link's compact header+bitmap stash. */
static int32_t tb4_v2_poll_bpf_once_ex(
    tb4_msg_channel_t *ring, int link, int want_match, uint32_t operation,
    uint32_t step_seq, uint32_t group, uint32_t hop, uint32_t chunk,
    uint8_t expected_sender, uint8_t *out_payload,
    size_t expected_payload_bytes, int *out_matched,
    tb4_v2_rx_direct_fn direct_fn, void *direct_ctx) {
  int fd = (link == 0) ? ring->fd_next : ring->fd_prev;
  u_int cap = (link == 0) ? ring->bpf_len_next : ring->bpf_len_prev;
  uint8_t *buf = (link == 0) ? ring->bpf_buf_next : ring->bpf_buf_prev;
  wt_tb4_message_channel_t *ch = (link == 0) ? ring->next : ring->previous;
  uint64_t *occ = (link == 0) ? &ring->rx_occ_next : &ring->rx_occ_prev;
  tb4_v2_header_t *hdrs = (link == 0) ? ring->rx_hdr_next : ring->rx_hdr_prev;
  tb4_v2_rx_payload_slot_t *stash =
      (link == 0) ? ring->rx_next : ring->rx_prev;
  const int use_bitmap = tb4_v2_bitmap_enabled();
  const int use_direct = (direct_fn != NULL) && tb4_v2_direct_rx_enabled();

  ssize_t n = read(fd, buf, cap);
  if (n <= 0) {
    if (n < 0 && wt_retryable_read_error(errno)) return WT_OK;
    return wt_io_failure(n == 0 ? EPIPE : errno);
  }
  size_t minimum_header =
      offsetof(struct bpf_hdr, bh_hdrlen) + sizeof(((struct bpf_hdr *)0)->bh_hdrlen);
  ssize_t offset = 0;
  while (offset + (ssize_t)minimum_header <= n) {
    const struct bpf_hdr *bpf = (const struct bpf_hdr *)(buf + offset);
    size_t hdr_len = bpf->bh_hdrlen;
    size_t cap_len = bpf->bh_caplen;
    size_t rem = (size_t)(n - offset);
    if (hdr_len < minimum_header || hdr_len > rem || cap_len > rem - hdr_len) {
      return WT_ERR_PROTOCOL;
    }
    size_t rec_len = BPF_WORDALIGN(hdr_len + cap_len);
    if (rec_len == 0U) return WT_ERR_PROTOCOL;
    if (cap_len >= WTB4_L2_HEADER_SIZE + TB4_V2_WIRE_HEADER_BYTES) {
      const uint8_t *frame = buf + offset + hdr_len;
      uint16_t et = (uint16_t)(((uint16_t)frame[12] << 8) | frame[13]);
      if (et == TB4_V2_L2_ETHERTYPE &&
          memcmp(frame, ch->local_mac, 6U) == 0 &&
          memcmp(frame + 6U, ch->peer_mac, 6U) == 0) {
        const uint8_t *body = frame + WTB4_L2_HEADER_SIZE;
        size_t body_len = cap_len - WTB4_L2_HEADER_SIZE;
        tb4_v2_header_t decoded;
        if (!tb4_v2_decode_and_verify_frame(body, body_len, &decoded)) {
          return WT_ERR_PROTOCOL;
        }
        if (decoded.operation == TB4_V2_OP_HELLO) {
          if (link == 0) ring->peer_ready_next = 1;
          else ring->peer_ready_prev = 1;
          if (decoded.group == 0U) {
            /* Reply with ACK (`group == 1`) so late-opening peer sees us immediately */
            (void)tb4_v2_send_raw(ring, link, TB4_V2_OP_HELLO, 0U, 1U, 0U, ring->rank, NULL, 0U);
          }
          offset += (ssize_t)rec_len;
          continue;
        }
        const uint8_t *payload_ptr = body + TB4_V2_WIRE_HEADER_BYTES;
        if (want_match && !*out_matched &&
            tb4_v2_match_header(&decoded, operation, step_seq, group, hop,
                                chunk, expected_sender,
                                expected_payload_bytes)) {
          if (expected_payload_bytes > 0U) {
            memcpy(out_payload, payload_ptr, expected_payload_bytes);
          }
          *out_matched = 1;
        } else if (use_direct && direct_fn(&decoded, payload_ptr, direct_ctx)) {
          if (out_matched != NULL) *out_matched = 1;
        } else if (use_bitmap) {
          uint64_t free_mask = ~(*occ);
          if (free_mask == 0ULL) return WT_ERR_PROTOCOL;
          uint32_t s = (uint32_t)__builtin_ctzll(free_mask);
          *occ |= (1ULL << s);
          hdrs[s] = decoded;
          if (decoded.payload_bytes > 0U) {
            memcpy(stash[s].payload, payload_ptr, decoded.payload_bytes);
          }
        } else {
          int stored = 0;
          for (uint32_t s = 0U; s < TB4_V2_RX_RING_SLOTS; s++) {
            uint64_t bit = 1ULL << s;
            if ((*occ & bit) == 0ULL) {
              *occ |= bit;
              hdrs[s] = decoded;
              if (decoded.payload_bytes > 0U) {
                memcpy(stash[s].payload, payload_ptr, decoded.payload_bytes);
              }
              stored = 1;
              break;
            }
          }
          if (!stored) return WT_ERR_PROTOCOL;
        }
      }
    }
    offset += (ssize_t)rec_len;
  }
  return WT_OK;
}

static int32_t tb4_v2_poll_bpf_once(
    tb4_msg_channel_t *ring, int link, int want_match, uint32_t operation,
    uint32_t step_seq, uint32_t group, uint32_t hop, uint32_t chunk,
    uint8_t expected_sender, uint8_t *out_payload,
    size_t expected_payload_bytes, int *out_matched) {
  return tb4_v2_poll_bpf_once_ex(ring, link, want_match, operation, step_seq,
                                 group, hop, chunk, expected_sender,
                                 out_payload, expected_payload_bytes,
                                 out_matched, NULL, NULL);
}

static int tb4_v2_try_pop_stash(tb4_msg_channel_t *ring, int link,
                                uint32_t operation, uint32_t step_seq,
                                uint32_t group, uint32_t hop, uint32_t chunk,
                                uint8_t expected_sender, uint8_t *out_payload,
                                size_t expected_payload_bytes) {
  uint64_t *occ = (link == 0) ? &ring->rx_occ_next : &ring->rx_occ_prev;
  uint64_t mask = *occ;
  if (mask == 0ULL) return 0;
  tb4_v2_header_t *hdrs = (link == 0) ? ring->rx_hdr_next : ring->rx_hdr_prev;
  tb4_v2_rx_payload_slot_t *stash =
      (link == 0) ? ring->rx_next : ring->rx_prev;
  if (tb4_v2_bitmap_enabled()) {
    while (mask != 0ULL) {
      uint32_t s = (uint32_t)__builtin_ctzll(mask);
      uint64_t bit = 1ULL << s;
      if (tb4_v2_match_header(&hdrs[s], operation, step_seq, group, hop,
                              chunk, expected_sender, expected_payload_bytes)) {
        if (expected_payload_bytes > 0U) {
          memcpy(out_payload, stash[s].payload, expected_payload_bytes);
        }
        *occ &= ~bit;
        return 1;
      }
      mask &= ~bit;
    }
    return 0;
  }
  for (uint32_t s = 0U; s < TB4_V2_RX_RING_SLOTS; s++) {
    uint64_t bit = 1ULL << s;
    if ((mask & bit) != 0ULL &&
        tb4_v2_match_header(&hdrs[s], operation, step_seq, group, hop,
                            chunk, expected_sender, expected_payload_bytes)) {
      if (expected_payload_bytes > 0U) {
        memcpy(out_payload, stash[s].payload, expected_payload_bytes);
      }
      *occ &= ~bit;
      return 1;
    }
  }
  return 0;
}

/* Direct userland spin-poll on the dedicated BPF fd (`0` pthreads, `0` condvars).
 * Includes automatic 20 ms link-level retransmit hook (`retransmit_fn`) so a rare
 * Thunderbolt NIC/BPF initial-link frame drop self-heals transparently! */
static int32_t tb4_v2_recv_raw(tb4_msg_channel_t *ring, int link,
                               uint32_t operation, uint32_t step_seq,
                               uint32_t group, uint32_t hop, uint32_t chunk,
                               uint8_t expected_sender, uint8_t *payload,
                               size_t payload_capacity,
                               size_t expected_payload_bytes) {
  if (expected_payload_bytes > payload_capacity) return WT_ERR_BUFFER_TOO_SMALL;
  if (tb4_v2_try_pop_stash(ring, link, operation, step_seq, group, hop, chunk,
                           expected_sender, payload, expected_payload_bytes)) {
    return WT_OK;
  }
  int matched = 0;
  uint32_t spins = 0U;
  uint64_t deadline = 0ULL;
  while (!matched) {
    int32_t rc = tb4_v2_poll_bpf_once(ring, link, 1, operation, step_seq, group,
                                      hop, chunk, expected_sender, payload,
                                      expected_payload_bytes, &matched);
    if (rc != WT_OK) return rc;
    if (matched) return WT_OK;
    if ((++spins & 63U) == 0U) {
      wt_tb4_message_channel_t *ch = (link == 0) ? ring->next : ring->previous;
      if (deadline == 0ULL) {
        deadline = wt_now_us() + (uint64_t)ch->timeout_ms * 1000ULL;
      } else if (wt_now_us() >= deadline) {
        fprintf(stderr,
                "TB4V2-RECV-TIMEOUT rank=%u link=%d op=%u seq=%u grp=%u hop=%u chk=%u exp_snd=%u bytes=%zu\n",
                (unsigned)ring->rank, link, operation, step_seq, group, hop, chunk,
                (unsigned)expected_sender, expected_payload_bytes);
        return WT_ERR_TIMEOUT;
      }
    }
    tb4_arm64_yield();
  }
  return WT_OK;
}

static int tb4_v2_link_rank_matches(
    const wt_tb4_message_channel_t *channel, uint8_t local_rank,
    uint8_t peer_rank) {
  const wt_l2_endpoint_t *local = wt_l2_find_mac(channel->local_mac);
  const wt_l2_endpoint_t *peer = wt_l2_find_mac(channel->peer_mac);
  if (local != NULL && peer != NULL) {
    return local->rank == local_rank && peer->rank == peer_rank;
  }
  const char *allow = getenv("TTDD_TB4_ALLOW_UNLISTED_MAC");
  return allow != NULL && strcmp(allow, "1") == 0;
}

typedef struct tb4_v2_direct_ag_ccw_ctx {
  uint32_t step_seq;
  size_t count;
  size_t frame_count;
  uint8_t next_rank;
  uint8_t opp_rank;
  uint16_t *b_next;
  uint16_t *b_opp;
  uint64_t *got_next;
  uint64_t *got_opp_odd;
  uint64_t *relay_pending;
} tb4_v2_direct_ag_ccw_ctx_t;

static int tb4_v2_direct_ag_ccw_fn(const tb4_v2_header_t *hdr,
                                   const uint8_t *payload, void *raw_ctx) {
  tb4_v2_direct_ag_ccw_ctx_t *ctx = (tb4_v2_direct_ag_ccw_ctx_t *)raw_ctx;
  if (hdr->operation != TB4_V2_OP_ALLREDUCE || hdr->step_seq != ctx->step_seq ||
      hdr->sender_rank != (uint32_t)ctx->next_rank ||
      hdr->group >= ctx->frame_count) {
    return 0;
  }
  size_t f = (size_t)hdr->group;
  uint64_t bit = 1ULL << f;
  size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
  size_t elems = (ctx->count - off < TB4_V2_FRAME_ELEMS)
                     ? (ctx->count - off)
                     : TB4_V2_FRAME_ELEMS;
  size_t bytes = elems * sizeof(uint16_t);
  if (hdr->payload_bytes != (uint32_t)bytes) return 0;
  if (hdr->hop == 0U && hdr->chunk == (uint32_t)ctx->next_rank &&
      ((*ctx->got_next) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_next + off, payload, bytes);
    *ctx->got_next |= bit;
    if ((f & 1U) != 0U) *ctx->relay_pending |= bit;
    return 1;
  }
  if ((f & 1U) != 0U && hdr->hop == 1U &&
      hdr->chunk == (uint32_t)ctx->opp_rank &&
      ((*ctx->got_opp_odd) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_opp + off, payload, bytes);
    *ctx->got_opp_odd |= bit;
    return 1;
  }
  return 0;
}

typedef struct tb4_v2_direct_ag_cw_ctx {
  uint32_t step_seq;
  size_t count;
  size_t frame_count;
  uint8_t prev_rank;
  uint8_t opp_rank;
  uint16_t *b_prev;
  uint16_t *b_opp;
  uint64_t *got_prev;
  uint64_t *got_opp_even;
  uint64_t *relay_pending;
} tb4_v2_direct_ag_cw_ctx_t;

static int tb4_v2_direct_ag_cw_fn(const tb4_v2_header_t *hdr,
                                  const uint8_t *payload, void *raw_ctx) {
  tb4_v2_direct_ag_cw_ctx_t *ctx = (tb4_v2_direct_ag_cw_ctx_t *)raw_ctx;
  if (hdr->operation != TB4_V2_OP_ALLREDUCE || hdr->step_seq != ctx->step_seq ||
      hdr->sender_rank != (uint32_t)ctx->prev_rank ||
      hdr->group >= ctx->frame_count) {
    return 0;
  }
  size_t f = (size_t)hdr->group;
  uint64_t bit = 1ULL << f;
  size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
  size_t elems = (ctx->count - off < TB4_V2_FRAME_ELEMS)
                     ? (ctx->count - off)
                     : TB4_V2_FRAME_ELEMS;
  size_t bytes = elems * sizeof(uint16_t);
  if (hdr->payload_bytes != (uint32_t)bytes) return 0;
  if (hdr->hop == 0U && hdr->chunk == (uint32_t)ctx->prev_rank &&
      ((*ctx->got_prev) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_prev + off, payload, bytes);
    *ctx->got_prev |= bit;
    if ((f & 1U) == 0U) *ctx->relay_pending |= bit;
    return 1;
  }
  if ((f & 1U) == 0U && hdr->hop == 1U &&
      hdr->chunk == (uint32_t)ctx->opp_rank &&
      ((*ctx->got_opp_even) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_opp + off, payload, bytes);
    *ctx->got_opp_even |= bit;
    return 1;
  }
  return 0;
}

typedef struct tb4_v2_direct_rs_ctx {
  uint32_t step_seq;
  uint8_t expected_sender;
  uint16_t *inout_bf16;
  const size_t *sub_starts;
  const size_t *sub_counts;
  const uint32_t *send_idx;
  const uint32_t *recv_idx;
  const size_t *tx_frames;
  const size_t *rx_frames;
  const uint32_t *tx_mask;
  uint32_t *rx_mask;
} tb4_v2_direct_rs_ctx_t;

static int tb4_v2_direct_rs_fn(const tb4_v2_header_t *hdr,
                               const uint8_t *payload, void *raw_ctx) {
  tb4_v2_direct_rs_ctx_t *ctx = (tb4_v2_direct_rs_ctx_t *)raw_ctx;
  if (hdr->operation != TB4_V2_OP_ALLREDUCE || hdr->step_seq != ctx->step_seq ||
      hdr->sender_rank != (uint32_t)ctx->expected_sender || hdr->hop >= 6U) {
    return 0;
  }
  uint32_t ph = hdr->hop;
  size_t pf = (size_t)hdr->group;
  if (pf >= ctx->rx_frames[ph] || hdr->chunk != ctx->recv_idx[ph]) return 0;
  uint32_t bit = 1U << pf;
  if ((ctx->rx_mask[ph] & bit) != 0U) return 0;
  for (uint32_t prev_ph = 0U; prev_ph < ph; prev_ph++) {
    if (ctx->send_idx[prev_ph] == ctx->recv_idx[ph] &&
        pf < ctx->tx_frames[prev_ph] &&
        ((ctx->tx_mask[prev_ph] & bit) == 0U)) {
      return 0;
    }
    if (ctx->recv_idx[prev_ph] == ctx->recv_idx[ph] &&
        pf < ctx->rx_frames[prev_ph] &&
        ((ctx->rx_mask[prev_ph] & bit) == 0U)) {
      return 0;
    }
  }
  size_t off = pf * (size_t)TB4_V2_FRAME_ELEMS;
  size_t cnt = ctx->sub_counts[ctx->recv_idx[ph]];
  size_t n = (cnt - off < TB4_V2_FRAME_ELEMS)
                 ? (cnt - off)
                 : TB4_V2_FRAME_ELEMS;
  size_t bytes = n * sizeof(uint16_t);
  if (hdr->payload_bytes != (uint32_t)bytes) return 0;
  uint16_t *slice = ctx->inout_bf16 + ctx->sub_starts[ctx->recv_idx[ph]] + off;
  if (ph >= 3U) {
    if (bytes > 0U) memcpy(slice, payload, bytes);
  } else if (n > 0U) {
    uint16_t aligned_tmp[TB4_V2_FRAME_ELEMS];
    const uint16_t *src16;
    if (((uintptr_t)payload & 1U) == 0U) {
      src16 = (const uint16_t *)(uintptr_t)payload;
    } else {
      memcpy(aligned_tmp, payload, bytes);
      src16 = aligned_tmp;
    }
    tb4_v2_bf16_add_inplace(slice, src16, n);
  }
  ctx->rx_mask[ph] |= bit;
  return 1;
}

typedef struct tb4_v2_direct_fb_ctx {
  int link;
  uint32_t step_seq;
  size_t count;
  size_t frame_count;
  uint8_t prev_rank;
  uint8_t next_rank;
  uint8_t opp_rank;
  uint16_t *b_prev;
  uint16_t *b_next;
  uint16_t *b_opp;
  uint64_t *got_prev;
  uint64_t *got_next;
  uint64_t *got_opp;
  uint64_t *relay_cw_pending;
  uint64_t *relay_ccw_pending;
} tb4_v2_direct_fb_ctx_t;

static int tb4_v2_direct_fb_fn(const tb4_v2_header_t *hdr,
                               const uint8_t *payload, void *raw_ctx) {
  tb4_v2_direct_fb_ctx_t *ctx = (tb4_v2_direct_fb_ctx_t *)raw_ctx;
  if (hdr->operation != TB4_V2_OP_ALLREDUCE || hdr->step_seq != ctx->step_seq ||
      hdr->group >= ctx->frame_count) {
    return 0;
  }
  size_t f = (size_t)hdr->group;
  uint64_t bit = 1ULL << f;
  size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
  size_t elems = (ctx->count - off < TB4_V2_FRAME_ELEMS)
                     ? (ctx->count - off)
                     : TB4_V2_FRAME_ELEMS;
  size_t bytes = elems * sizeof(uint16_t);
  if (hdr->payload_bytes != (uint32_t)bytes) return 0;
  if (ctx->link == 1) {
    if (hdr->sender_rank != (uint32_t)ctx->prev_rank) return 0;
    if (hdr->hop == 0U && hdr->chunk == (uint32_t)ctx->prev_rank &&
        ((*ctx->got_prev) & bit) == 0ULL) {
      if (bytes > 0U) memcpy(ctx->b_prev + off, payload, bytes);
      *ctx->got_prev |= bit;
      if ((f & 1U) == 0U) *ctx->relay_cw_pending |= bit;
      return 1;
    }
    if ((f & 1U) == 0U && hdr->hop == 1U &&
        hdr->chunk == (uint32_t)ctx->opp_rank &&
        ((*ctx->got_opp) & bit) == 0ULL) {
      if (bytes > 0U) memcpy(ctx->b_opp + off, payload, bytes);
      *ctx->got_opp |= bit;
      return 1;
    }
    return 0;
  }
  if (hdr->sender_rank != (uint32_t)ctx->next_rank) return 0;
  if (hdr->hop == 0U && hdr->chunk == (uint32_t)ctx->next_rank &&
      ((*ctx->got_next) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_next + off, payload, bytes);
    *ctx->got_next |= bit;
    if ((f & 1U) != 0U) *ctx->relay_ccw_pending |= bit;
    return 1;
  }
  if ((f & 1U) != 0U && hdr->hop == 1U &&
      hdr->chunk == (uint32_t)ctx->opp_rank &&
      ((*ctx->got_opp) & bit) == 0ULL) {
    if (bytes > 0U) memcpy(ctx->b_opp + off, payload, bytes);
    *ctx->got_opp |= bit;
    return 1;
  }
  return 0;
}

static void *tb4_v2_ccw_helper_main(void *arg) {
  tb4_msg_channel_t *ch = (tb4_msg_channel_t *)arg;
  wt_tb4_pin_current_thread_to_pcore(4);
  {
    const char *qenv = getenv("TTDD_V2_HELPER_QOS");
    int q = (qenv != NULL) ? atoi(qenv) : 1;
    if (q == 1) {
      (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0);
    } else if (q == 2) {
      (void)pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0);
    } else if (q == 3) {
      (void)pthread_set_qos_class_self_np(QOS_CLASS_BACKGROUND, 0);
    }
    if (q > 0) {
      thread_precedence_policy_data_t pp;
      pp.importance = 1;
      mach_port_t thr = mach_thread_self();
      (void)thread_policy_set(thr, THREAD_PRECEDENCE_POLICY,
                              (thread_policy_t)&pp, THREAD_PRECEDENCE_POLICY_COUNT);
      (void)mach_port_deallocate(mach_task_self(), thr);
    }
  }
  uint32_t last_job = 0U;
  while (!atomic_load_explicit(&ch->helper_stop, memory_order_acquire)) {
    uint32_t job = atomic_load_explicit(&ch->helper_job_seq, memory_order_acquire);
    if (job == last_job) {
      if (atomic_load_explicit(&ch->helper_pause, memory_order_acquire)) {
        if (ch->helper_wake_read >= 0) {
          /* V3-IDEA-07: block cleanly on the wake pipe with 0% CPU and ~3-8 us
           * instant wake latency instead of `usleep(10000)`! */
          atomic_store_explicit(&ch->helper_parked, 1, memory_order_seq_cst);
          if (!atomic_load_explicit(&ch->helper_stop, memory_order_acquire) &&
              atomic_load_explicit(&ch->helper_pause, memory_order_acquire) &&
              atomic_load_explicit(&ch->helper_job_seq, memory_order_acquire) == last_job) {
            struct pollfd pfd;
            pfd.fd = ch->helper_wake_read;
            pfd.events = POLLIN;
            pfd.revents = 0;
            (void)poll(&pfd, 1, 50);
            if ((pfd.revents & POLLIN) != 0) {
              uint8_t drain[32];
              while (read(ch->helper_wake_read, drain, sizeof(drain)) > 0) {}
            }
          }
          atomic_store_explicit(&ch->helper_parked, 0, memory_order_release);
        } else {
          usleep(10000U);
        }
      } else {
        static int idle_sleep_us = -1;
        if (idle_sleep_us < 0) {
          const char *e = getenv("TTDD_V2_HELPER_IDLE_US");
          idle_sleep_us = (e != NULL) ? atoi(e) : 0;
          if (idle_sleep_us < 0) idle_sleep_us = 0;
        }
        if (idle_sleep_us > 0) {
          usleep((useconds_t)idle_sleep_us);
        } else {
          tb4_arm64_yield();
        }
      }
      continue;
    }
    if (atomic_load_explicit(&ch->helper_stop, memory_order_acquire)) break;
    last_job = job;

    int32_t st = WT_OK;
    if (ch->helper_op != 0) {
      const uint8_t hrank = ch->rank;
      const uint8_t hprev = (uint8_t)((hrank + 3U) & 3U);
      const uint8_t hopp = (uint8_t)((hrank + 2U) & 3U);
      const uint32_t hseq = ch->helper_step_seq;
      const size_t hcount = ch->helper_count;
      const size_t hbytes = hcount * sizeof(uint16_t);
      const uint32_t hopcode = (ch->helper_op == 2) ? TB4_V2_OP_ALLGATHER : TB4_V2_OP_ALLREDUCE;
      st = tb4_v2_send_raw(ch, 1, hopcode, hseq, 0U, 0U, hrank,
                           (const uint8_t *)ch->helper_inout, hbytes);
      if (st == WT_OK) {
        st = tb4_v2_recv_raw(ch, 1, hopcode, hseq, 0U, 0U, hprev, hprev,
                             (uint8_t *)ch->helper_prev_out,
                             TB4_V2_FRAME_BYTES, hbytes);
      }
      atomic_store_explicit(&ch->helper_prev_ready, 1, memory_order_release);
      if (st == WT_OK) {
        st = tb4_v2_recv_raw(ch, 1, hopcode, hseq, 0U, 1U, hopp, hprev,
                             (uint8_t *)ch->helper_opp_out,
                             TB4_V2_FRAME_BYTES, hbytes);
      }
      ch->helper_status = st;
      atomic_store_explicit(&ch->helper_done_seq, job, memory_order_release);
      continue;
    }
    uint16_t *inout_bf16 = ch->helper_inout;
    const size_t count = ch->helper_count;
    const uint32_t step_seq = ch->helper_step_seq;
    const uint8_t rank = ch->rank;
    const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);

    if (count <= 8U * (size_t)TB4_V2_FRAME_ELEMS) {
      /* 2-hop pipelined AllGather for small/medium `M = 2..8` (`<= 8` frames) */
      const uint8_t opp_rank = (uint8_t)((rank + 2U) & 3U);
      uint16_t *b_next = ch->peer_slices[1];
      uint16_t *b_opp  = ch->peer_slices[2];
      const size_t frame_count = (count + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
      const uint64_t all_mask = (frame_count == 64U) ? ~0ULL : ((1ULL << frame_count) - 1ULL);
      uint64_t odd_mask = 0ULL;
      for (size_t f = 1U; f < frame_count; f += 2U) odd_mask |= (1ULL << f);

      size_t tx0_cursor = 0U;
      uint64_t got_next = 0ULL;
      uint64_t got_opp_odd = 0ULL;
      uint64_t relay_pending = 0ULL;
      uint32_t spins = 0U;
      uint64_t deadline = 0ULL;
      tb4_v2_direct_ag_ccw_ctx_t dctx = {
          step_seq, count, frame_count, next_rank, opp_rank,
          b_next, b_opp, &got_next, &got_opp_odd, &relay_pending};

      while (tx0_cursor < frame_count || got_next != all_mask || got_opp_odd != odd_mask || relay_pending != 0ULL) {
        int progressed = 0;
        if (tx0_cursor < frame_count) {
          size_t f = tx0_cursor;
          size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
          size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
          st = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, rank,
                               (const uint8_t *)(inout_bf16 + off), elems * sizeof(uint16_t));
          if (st != WT_OK) break;
          tx0_cursor++;
          progressed = 1;
        }
        int direct_hit = 0;
        if (got_next != all_mask || got_opp_odd != odd_mask || relay_pending != 0ULL) {
          st = tb4_v2_poll_bpf_once_ex(ch, 0, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                       &direct_hit, tb4_v2_direct_ag_ccw_fn, &dctx);
          if (st != WT_OK) break;
          if (direct_hit) progressed = 1;
          for (size_t f = 0U; f < frame_count; f++) {
            const uint64_t bit = 1ULL << f;
            const size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
            const size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
            const size_t bytes = elems * sizeof(uint16_t);
            int relay_now = 0;
            if ((relay_pending & bit) != 0ULL) {
              relay_pending &= ~bit;
              relay_now = 1;
            } else if ((got_next & bit) == 0ULL &&
                       tb4_v2_try_pop_stash(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, next_rank,
                                            next_rank, (uint8_t *)(b_next + off), bytes)) {
              got_next |= bit;
              progressed = 1;
              if ((f & 1U) != 0U) relay_now = 1;
            }
            if (relay_now) {
              st = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, next_rank,
                                   (const uint8_t *)(b_next + off), bytes);
              if (st != WT_OK) break;
              progressed = 1;
            }
            if ((f & 1U) != 0U && (got_opp_odd & bit) == 0ULL &&
                tb4_v2_try_pop_stash(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, opp_rank,
                                     next_rank, (uint8_t *)(b_opp + off), bytes)) {
              got_opp_odd |= bit;
              progressed = 1;
            }
          }
          if (st != WT_OK) break;
        }
        if (!progressed) {
          if ((++spins & 63U) == 0U) {
            if (deadline == 0ULL) {
              deadline = wt_now_us() + (uint64_t)ch->next->timeout_ms * 1000ULL;
            } else if (wt_now_us() >= deadline) {
              st = WT_ERR_TIMEOUT;
              break;
            }
          }
          tb4_arm64_yield();
        }
      }
    } else {
      /* Cut-through frame-level pipelined CCW 3+3 Reduce-Scatter + AllGather for `M > 8` (`> 8` frames, e.g. `M = 20`)!
       * All 6 hops (`hop = 0..5`) overlap inside ONE continuous loop: as soon as frame `pf` of hop `h` arrives,
       * frame `pf` of hop `h + 1` becomes immediately eligible to transmit without waiting for frame `pf + 1` of hop `h`! */
      uint16_t *rx_ccw_buf = ch->peer_slices[1];
      size_t sub_starts[8];
      size_t sub_counts[8];
      size_t base_q = (count / 8U) & ~(size_t)7U;
      size_t cursor = 0U;
      for (size_t s = 0U; s < 8U; s++) {
        sub_starts[s] = cursor;
        size_t rem = count - cursor;
        size_t take = (s == 7U) ? rem : (base_q < rem ? base_q : rem);
        sub_counts[s] = take;
        cursor += take;
      }

      uint32_t send_idx[6];
      uint32_t recv_idx[6];
      size_t tx_frames[6];
      size_t rx_frames[6];
      uint32_t tx_mask[6];
      uint32_t rx_mask[6];
      uint32_t full_tx[6];
      uint32_t full_rx[6];
      for (uint32_t ph = 0U; ph < 6U; ph++) {
        int ag = (ph >= 3U);
        uint32_t h = ag ? (ph - 3U) : ph;
        send_idx[ph] = 4U + (ag ? ((rank + 3U + h) & 3U) : ((rank + h) & 3U));
        recv_idx[ph] = 4U + (ag ? ((next_rank + 3U + h) & 3U) : ((next_rank + h) & 3U));
        tx_frames[ph] = (sub_counts[send_idx[ph]] + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
        rx_frames[ph] = (sub_counts[recv_idx[ph]] + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
        tx_mask[ph] = 0U;
        rx_mask[ph] = 0U;
        full_tx[ph] = (tx_frames[ph] == 0U) ? 0U : ((1U << tx_frames[ph]) - 1U);
        full_rx[ph] = (rx_frames[ph] == 0U) ? 0U : ((1U << rx_frames[ph]) - 1U);
      }

      uint32_t spins = 0U;
      uint64_t deadline = 0ULL;
      while (rx_mask[0] != full_rx[0] || rx_mask[1] != full_rx[1] || rx_mask[2] != full_rx[2] ||
             rx_mask[3] != full_rx[3] || rx_mask[4] != full_rx[4] || rx_mask[5] != full_rx[5] ||
             tx_mask[0] != full_tx[0] || tx_mask[1] != full_tx[1] || tx_mask[2] != full_tx[2] ||
             tx_mask[3] != full_tx[3] || tx_mask[4] != full_tx[4] || tx_mask[5] != full_tx[5]) {
        int progressed = 0;

        /* Transmit at most ONE ready frame per poll iteration (lowest hop first) for cut-through pipelining */
        int sent_one = 0;
        for (uint32_t ph = 0U; ph < 6U && !sent_one; ph++) {
          if (tx_mask[ph] == full_tx[ph]) continue;
          for (size_t pf = 0U; pf < tx_frames[ph]; pf++) {
            uint32_t bit = 1U << pf;
            if ((tx_mask[ph] & bit) != 0U) continue;
            /* Hop 0 & Hop 3 (`h == 0`) depend on hop `ph - 1` (`ph == 0` has no dependency; `ph == 3` depends on `rx_mask[2]` having `pf`!) */
            int ready = (ph == 0U) || (pf >= rx_frames[ph - 1U]) || ((rx_mask[ph - 1U] & bit) != 0U);
            if (!ready) continue;
            size_t off = pf * (size_t)TB4_V2_FRAME_ELEMS;
            size_t cnt = sub_counts[send_idx[ph]];
            size_t n = (cnt - off < TB4_V2_FRAME_ELEMS) ? (cnt - off) : TB4_V2_FRAME_ELEMS;
            st = tb4_v2_send_raw(
                ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)pf, ph, send_idx[ph],
                (const uint8_t *)(inout_bf16 + sub_starts[send_idx[ph]] + off), n * sizeof(uint16_t));
            if (st != WT_OK) break;
            tx_mask[ph] |= bit;
            sent_one = 1;
            progressed = 1;
            break;
          }
          if (st != WT_OK) break;
        }
        if (st != WT_OK) break;

        int direct_hit = 0;
        tb4_v2_direct_rs_ctx_t rs_ctx = {
            step_seq, next_rank, inout_bf16, sub_starts, sub_counts,
            send_idx, recv_idx, tx_frames, rx_frames, tx_mask, rx_mask};
        st = tb4_v2_poll_bpf_once_ex(ch, 0, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                     &direct_hit, tb4_v2_direct_rs_fn, &rs_ctx);
        if (st != WT_OK) break;
        if (direct_hit) progressed = 1;

        for (uint32_t ph = 0U; ph < 6U; ph++) {
          if (rx_mask[ph] == full_rx[ph]) continue;
          int ag = (ph >= 3U);
          for (size_t pf = 0U; pf < rx_frames[ph]; pf++) {
            uint32_t bit = 1U << pf;
            if ((rx_mask[ph] & bit) != 0U) continue;
            /* Ensure we don't overwrite or add into `recv_idx[ph]` before an earlier hop reading/writing that same sub-slice finishes */
            if (ph >= 3U && (rx_mask[2] != full_rx[2])) {
              /* Wait: `recv_idx[ph]` for `ph >= 3` is a sub-slice we did NOT own at the end of `ph == 2`! So `rx_mask[2]` doesn't touch `recv_idx[ph]`!
               * Only ensure any earlier hop `pprev < ph` that SENT `recv_idx[ph]` has already transmitted `pf`! */
            }
            int safe = 1;
            for (uint32_t prev_ph = 0U; prev_ph < ph; prev_ph++) {
              if (send_idx[prev_ph] == recv_idx[ph] && pf < tx_frames[prev_ph] && ((tx_mask[prev_ph] & bit) == 0U)) {
                safe = 0;
                break;
              }
              if (recv_idx[prev_ph] == recv_idx[ph] && pf < rx_frames[prev_ph] && ((rx_mask[prev_ph] & bit) == 0U)) {
                safe = 0;
                break;
              }
            }
            if (!safe) continue;

            size_t off = pf * (size_t)TB4_V2_FRAME_ELEMS;
            size_t cnt = sub_counts[recv_idx[ph]];
            size_t n = (cnt - off < TB4_V2_FRAME_ELEMS) ? (cnt - off) : TB4_V2_FRAME_ELEMS;
            uint16_t *dst = ag ? (inout_bf16 + sub_starts[recv_idx[ph]] + off) : (rx_ccw_buf + off);
            if (tb4_v2_try_pop_stash(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)pf,
                                     ph, recv_idx[ph], next_rank, (uint8_t *)dst,
                                     n * sizeof(uint16_t))) {
              if (!ag && n > 0U) {
                tb4_v2_bf16_add_inplace(inout_bf16 + sub_starts[recv_idx[ph]] + off, dst, n);
              }
              rx_mask[ph] |= bit;
              progressed = 1;
            }
          }
        }

        if (!progressed) {
          if ((++spins & 63U) == 0U) {
            if (deadline == 0ULL) {
              deadline = wt_now_us() + (uint64_t)ch->next->timeout_ms * 1000ULL;
            } else if (wt_now_us() >= deadline) {
              st = WT_ERR_TIMEOUT;
              break;
            }
          }
          tb4_arm64_yield();
        }
      }
    }
    ch->helper_status = st;
    atomic_store_explicit(&ch->helper_done_seq, job, memory_order_release);
  }
  return NULL;
}

int32_t tb4_v2_ring_wrap(wt_tb4_message_channel_t *next,
                         wt_tb4_message_channel_t *previous, uint8_t rank,
                         tb4_msg_channel_t **out_ring) {
  if (out_ring == NULL) return WT_ERR_INVALID_ARGUMENT;
  *out_ring = NULL;
  if (next == NULL || previous == NULL || next == previous || rank >= 4U ||
      wt_tb4_message_channel_is_l2(next) != 1 ||
      wt_tb4_message_channel_is_l2(previous) != 1 ||
      tb4_v2_link_rank_matches(next, rank, (uint8_t)((rank + 1U) & 3U)) != 1 ||
      tb4_v2_link_rank_matches(previous, rank, (uint8_t)((rank + 3U) & 3U)) != 1) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  tb4_msg_channel_t *ring = (tb4_msg_channel_t *)calloc(1U, sizeof(*ring));
  if (ring == NULL) return wt_io_failure(ENOMEM);
  ring->next = next;
  ring->previous = previous;
  ring->fd_next = -1;
  ring->fd_prev = -1;
  ring->helper_wake_read = -1;
  ring->helper_wake_write = -1;
  ring->rank = rank;
  {
    int wake_fds[2];
    if (pipe(wake_fds) == 0) {
      if (wt_set_nonblocking(wake_fds[0]) && wt_set_nonblocking(wake_fds[1])) {
        ring->helper_wake_read = wake_fds[0];
        ring->helper_wake_write = wake_fds[1];
      } else {
        close(wake_fds[0]);
        close(wake_fds[1]);
      }
    }
  }
  ring->transfer_ids[0] = 1U;
  ring->transfer_ids[1] = 1U;
  int rc = pthread_mutex_init(&ring->mutex, NULL);
  if (rc != 0) {
    if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
    if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
    free(ring);
    return wt_io_failure(rc);
  }
  u_int min_len = (u_int)(sizeof(struct bpf_hdr) + TB4_V2_MAX_L2_FRAME_BYTES + 64U);
  ring->fd_next = wt_open_l2_fd_filtered(
      next->ifname, TB4_V2_L2_ETHERTYPE, next->local_mac, 0, min_len,
      &ring->bpf_len_next);
  ring->fd_prev = wt_open_l2_fd_filtered(
      previous->ifname, TB4_V2_L2_ETHERTYPE, previous->local_mac, 0, min_len,
      &ring->bpf_len_prev);
  if (ring->fd_next < 0 || ring->fd_prev < 0 ||
      !wt_set_nonblocking(ring->fd_next) ||
      !wt_set_nonblocking(ring->fd_prev)) {
    int err = errno != 0 ? errno : EIO;
    if (ring->fd_next >= 0) close(ring->fd_next);
    if (ring->fd_prev >= 0) close(ring->fd_prev);
    if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
    if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
    pthread_mutex_destroy(&ring->mutex);
    free(ring);
    return wt_io_failure(err);
  }
  ring->bpf_buf_next = (uint8_t *)malloc(ring->bpf_len_next);
  ring->bpf_buf_prev = (uint8_t *)malloc(ring->bpf_len_prev);
  if (ring->bpf_buf_next == NULL || ring->bpf_buf_prev == NULL) {
    free(ring->bpf_buf_next);
    free(ring->bpf_buf_prev);
    close(ring->fd_next);
    close(ring->fd_prev);
    if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
    if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
    pthread_mutex_destroy(&ring->mutex);
    free(ring);
    return wt_io_failure(ENOMEM);
  }
  /* Eagerly allocate `peer_slices` and pre-fault hot ring buffers at wrap time
   * (`V3-IDEA-18`) so timed collectives never page-fault on first touch.
   * `mlock()` itself stays opt-in (`TTDD_V2_RING_MLOCK=1`) because pinning an
   * extra ~10 MiB alongside the 4,032 MiB wired GPU arena regressed full-model
   * decode on the 8 GB nodes. */
  {
    for (size_t r = 0U; r < 4U; r++) {
      uint16_t *buf = (uint16_t *)calloc(TB4_V2_FRAME_ELEMS, sizeof(uint16_t));
      if (buf == NULL) {
        for (size_t k = 0U; k < r; k++) free(ring->peer_slices[k]);
        free(ring->bpf_buf_next);
        free(ring->bpf_buf_prev);
        close(ring->fd_next);
        close(ring->fd_prev);
        if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
        if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
        pthread_mutex_destroy(&ring->mutex);
        free(ring);
        return wt_io_failure(ENOMEM);
      }
      ring->peer_slices[r] = buf;
      tb4_v2_prefault_and_mlock(buf, (size_t)TB4_V2_FRAME_ELEMS * sizeof(uint16_t),
                                &ring->peer_slices_mlocked[r]);
    }
    ring->slice_elements = TB4_V2_FRAME_ELEMS;
    for (size_t s = 0U; s < 2U; s++) {
      for (size_t p = 0U; p < 3U; p++) {
        uint16_t *pbuf = (uint16_t *)calloc(TB4_V2_FRAME_ELEMS, sizeof(uint16_t));
        if (pbuf != NULL) {
          ring->pipe_slices[s][p] = pbuf;
          tb4_v2_prefault_and_mlock(pbuf, (size_t)TB4_V2_FRAME_ELEMS * sizeof(uint16_t), NULL);
        }
      }
    }
    tb4_v2_prefault_and_mlock(ring->bpf_buf_next, ring->bpf_len_next,
                              &ring->bpf_next_mlocked);
    tb4_v2_prefault_and_mlock(ring->bpf_buf_prev, ring->bpf_len_prev,
                              &ring->bpf_prev_mlocked);
    if (tb4_v2_mlock_enabled()) {
      tb4_v2_prefault_and_mlock(ring, sizeof(*ring), &ring->ring_mlocked);
    } else {
      tb4_v2_prefault_and_mlock(ring->rx_hdr_next, sizeof(ring->rx_hdr_next), NULL);
      tb4_v2_prefault_and_mlock(ring->rx_hdr_prev, sizeof(ring->rx_hdr_prev), NULL);
      tb4_v2_prefault_and_mlock(ring->tx_frame_next, sizeof(ring->tx_frame_next), NULL);
      tb4_v2_prefault_and_mlock(ring->tx_frame_prev, sizeof(ring->tx_frame_prev), NULL);
    }
  }
  memcpy(ring->tx_frame_next, next->peer_mac, 6U);
  memcpy(ring->tx_frame_next + 6U, next->local_mac, 6U);
  ring->tx_frame_next[12] = (uint8_t)(TB4_V2_L2_ETHERTYPE >> 8);
  ring->tx_frame_next[13] = (uint8_t)(TB4_V2_L2_ETHERTYPE & 0xFFU);

  memcpy(ring->tx_frame_prev, previous->peer_mac, 6U);
  memcpy(ring->tx_frame_prev + 6U, previous->local_mac, 6U);
  ring->tx_frame_prev[12] = (uint8_t)(TB4_V2_L2_ETHERTYPE >> 8);
  ring->tx_frame_prev[13] = (uint8_t)(TB4_V2_L2_ETHERTYPE & 0xFFU);

  /* Synchronize BPF fd readiness with both immediate neighbors (`next` and `previous`)
   * using periodic 10 ms `TB4_V2_OP_HELLO` probes + 50 ms tail respond window so no
   * rank ever transmits its first `0x88B8` collective frame before the peer's BPF fd
   * is open and attached! */
  {
    uint64_t deadline_us = wt_now_us() + 15000000ULL;
    uint64_t last_probe_us = 0ULL;
    uint64_t both_ready_us = 0ULL;
    int dummy_matched = 0;
    while (1) {
      uint64_t now_us = wt_now_us();
      if (last_probe_us == 0ULL || now_us - last_probe_us >= 10000ULL) {
        (void)tb4_v2_send_raw(ring, 0, TB4_V2_OP_HELLO, 0U, 0U, 0U, rank, NULL, 0U);
        (void)tb4_v2_send_raw(ring, 1, TB4_V2_OP_HELLO, 0U, 0U, 0U, rank, NULL, 0U);
        last_probe_us = now_us;
      }
      (void)tb4_v2_poll_bpf_once(ring, 0, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U, &dummy_matched);
      (void)tb4_v2_poll_bpf_once(ring, 1, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U, &dummy_matched);
      if (ring->peer_ready_next && ring->peer_ready_prev) {
        if (both_ready_us == 0ULL) both_ready_us = now_us;
        if (now_us - both_ready_us >= 80000ULL) break;
      } else if (now_us >= deadline_us) {
        for (size_t r = 0U; r < 4U; r++) {
          if (ring->peer_slices_mlocked[r] && ring->peer_slices[r] != NULL) {
            (void)munlock(ring->peer_slices[r], ring->slice_elements * sizeof(uint16_t));
          }
          free(ring->peer_slices[r]);
        }
        if (ring->bpf_next_mlocked) (void)munlock(ring->bpf_buf_next, ring->bpf_len_next);
        if (ring->bpf_prev_mlocked) (void)munlock(ring->bpf_buf_prev, ring->bpf_len_prev);
        if (ring->ring_mlocked) (void)munlock(ring, sizeof(*ring));
        free(ring->bpf_buf_next);
        free(ring->bpf_buf_prev);
        close(ring->fd_next);
        close(ring->fd_prev);
        if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
        if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
        pthread_mutex_destroy(&ring->mutex);
        free(ring);
        return WT_ERR_TIMEOUT;
      }
      usleep(1000U);
    }
  }

  /* Detach the redundant 0x88B5 message-channel BPF taps and receiver threads
   * now that the 0x88B8 ring is wrapped and verified (`V3-IDEA-16`). */
  if (tb4_v2_detach_tap_enabled()) {
    wt_tb4_message_channel_detach_l2_tap(next);
    wt_tb4_message_channel_detach_l2_tap(previous);
  }

  {
    pthread_attr_t attr;
    pthread_attr_init(&attr);
    (void)pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0);
    if (pthread_create(&ring->helper_thread, &attr, tb4_v2_ccw_helper_main, ring) == 0) {
      ring->helper_started = 1;
    }
    pthread_attr_destroy(&attr);
  }

  *out_ring = ring;
  return WT_OK;
}

void tb4_v2_ring_destroy(tb4_msg_channel_t *ring) {
  if (ring == NULL) return;
  if (ring->helper_started) {
    atomic_store_explicit(&ring->helper_stop, 1, memory_order_release);
    atomic_fetch_add_explicit(&ring->helper_job_seq, 1U, memory_order_acq_rel);
    tb4_v2_wake_helper_if_parked(ring);
    pthread_join(ring->helper_thread, NULL);
    ring->helper_started = 0;
  }
  if (ring->helper_wake_read >= 0) close(ring->helper_wake_read);
  if (ring->helper_wake_write >= 0) close(ring->helper_wake_write);
  if (ring->fd_next >= 0) close(ring->fd_next);
  if (ring->fd_prev >= 0) close(ring->fd_prev);
  if (ring->bpf_next_mlocked && ring->bpf_buf_next != NULL) {
    (void)munlock(ring->bpf_buf_next, ring->bpf_len_next);
  }
  if (ring->bpf_prev_mlocked && ring->bpf_buf_prev != NULL) {
    (void)munlock(ring->bpf_buf_prev, ring->bpf_len_prev);
  }
  free(ring->bpf_buf_next);
  free(ring->bpf_buf_prev);
  for (size_t r = 0U; r < 4U; r++) {
    if (ring->peer_slices_mlocked[r] && ring->peer_slices[r] != NULL) {
      (void)munlock(ring->peer_slices[r], ring->slice_elements * sizeof(uint16_t));
    }
    free(ring->peer_slices[r]);
  }
  for (size_t s = 0U; s < 2U; s++) {
    for (size_t p = 0U; p < 3U; p++) {
      free(ring->pipe_slices[s][p]);
    }
  }
  wt_tb4_message_channel_destroy(ring->next);
  wt_tb4_message_channel_destroy(ring->previous);
  pthread_mutex_destroy(&ring->mutex);
  free(ring->work);
  if (ring->ring_mlocked) (void)munlock(ring, sizeof(*ring));
  free(ring);
}

int32_t tb4_v2_ring_get_stats(tb4_msg_channel_t *ring,
                              tb4_v2_ring_stats_t *out_stats) {
  if (ring == NULL || out_stats == NULL) return WT_ERR_INVALID_ARGUMENT;
  pthread_mutex_lock(&ring->mutex);
  *out_stats = ring->stats;
  pthread_mutex_unlock(&ring->mutex);
  return WT_OK;
}

static float tb4_v2_bf16_to_f32(uint16_t value) {
  uint32_t bits = (uint32_t)value << 16;
  float result;
  memcpy(&result, &bits, sizeof(result));
  return result;
}

static uint16_t tb4_v2_f32_to_bf16_rne(float value) {
  uint32_t bits;
  memcpy(&bits, &value, sizeof(bits));
  if ((bits & 0x7FFFFFFFU) > 0x7F800000U) {
    return (uint16_t)((bits >> 16) | 0x0040U);
  }
  uint32_t lsb = (bits >> 16) & 1U;
  return (uint16_t)((bits + 0x7FFFU + lsb) >> 16);
}

#if defined(__aarch64__)
static inline float32x4_t tb4_v2_bf16x4_to_f32(uint16x4_t value) {
  return vreinterpretq_f32_u32(vshll_n_u16(value, 16));
}
#endif

void tb4_v2_bf16_add_inplace(uint16_t *dst, const uint16_t *src, size_t count) {
  if (dst == NULL || src == NULL) return;
#if defined(__aarch64__)
  size_t i = 0U;
  for (; i + 8U <= count; i += 8U) {
    uint16x8_t a = vld1q_u16(dst + i);
    uint16x8_t b = vld1q_u16(src + i);
    uint16_t original_a[8];
    uint16_t original_b[8];
    vst1q_u16(original_a, a);
    vst1q_u16(original_b, b);
    float32x4_t sum0 = vaddq_f32(tb4_v2_bf16x4_to_f32(vget_low_u16(a)),
                                 tb4_v2_bf16x4_to_f32(vget_low_u16(b)));
    float32x4_t sum1 = vaddq_f32(tb4_v2_bf16x4_to_f32(vget_high_u16(a)),
                                 tb4_v2_bf16x4_to_f32(vget_high_u16(b)));
    uint32x4_t bits0 = vreinterpretq_u32_f32(sum0);
    uint32x4_t bits1 = vreinterpretq_u32_f32(sum1);
    uint32x4_t rounding0 = vaddq_u32(
        vdupq_n_u32(0x7FFFU),
        vandq_u32(vshrq_n_u32(bits0, 16), vdupq_n_u32(1U)));
    uint32x4_t rounding1 = vaddq_u32(
        vdupq_n_u32(0x7FFFU),
        vandq_u32(vshrq_n_u32(bits1, 16), vdupq_n_u32(1U)));
    uint16x4_t out0 = vmovn_u32(vshrq_n_u32(vaddq_u32(bits0, rounding0), 16));
    uint16x4_t out1 = vmovn_u32(vshrq_n_u32(vaddq_u32(bits1, rounding1), 16));
    vst1q_u16(dst + i, vcombine_u16(out0, out1));
    float sums[8];
    vst1q_f32(sums, sum0);
    vst1q_f32(sums + 4, sum1);
    /* Match the Metal shader's canonical NaN payload rule exactly. */
    for (size_t lane = 0U; lane < 8U; lane++) {
      if (!isfinite(sums[lane])) {
        float sum = tb4_v2_bf16_to_f32(original_a[lane]) +
                    tb4_v2_bf16_to_f32(original_b[lane]);
        dst[i + lane] = tb4_v2_f32_to_bf16_rne(sum);
      }
    }
  }
  for (; i < count; i++) {
    float sum = tb4_v2_bf16_to_f32(dst[i]) + tb4_v2_bf16_to_f32(src[i]);
    dst[i] = tb4_v2_f32_to_bf16_rne(sum);
  }
#else
  for (size_t i = 0U; i < count; i++) {
    float sum = tb4_v2_bf16_to_f32(dst[i]) + tb4_v2_bf16_to_f32(src[i]);
    dst[i] = tb4_v2_f32_to_bf16_rne(sum);
  }
#endif
}

/* Canonical rank-0..3 4-way FP32 sum -> single RNE BF16 rounding (identical on all 4 ranks). */
static void tb4_v2_bf16_reduce4(uint16_t *out, const uint16_t *p0,
                                const uint16_t *p1, const uint16_t *p2,
                                const uint16_t *p3, size_t count) {
#if defined(__aarch64__)
  size_t i = 0U;
  const uint32x4_t exp_mask = vdupq_n_u32(0x7F800000U);
  for (; i + 8U <= count; i += 8U) {
    uint16x8_t v0 = vld1q_u16(p0 + i);
    uint16x8_t v1 = vld1q_u16(p1 + i);
    uint16x8_t v2 = vld1q_u16(p2 + i);
    uint16x8_t v3 = vld1q_u16(p3 + i);
    float32x4_t s0 = vaddq_f32(
        vaddq_f32(tb4_v2_bf16x4_to_f32(vget_low_u16(v0)),
                  tb4_v2_bf16x4_to_f32(vget_low_u16(v1))),
        vaddq_f32(tb4_v2_bf16x4_to_f32(vget_low_u16(v2)),
                  tb4_v2_bf16x4_to_f32(vget_low_u16(v3))));
    float32x4_t s1 = vaddq_f32(
        vaddq_f32(tb4_v2_bf16x4_to_f32(vget_high_u16(v0)),
                  tb4_v2_bf16x4_to_f32(vget_high_u16(v1))),
        vaddq_f32(tb4_v2_bf16x4_to_f32(vget_high_u16(v2)),
                  tb4_v2_bf16x4_to_f32(vget_high_u16(v3))));
    uint32x4_t b0 = vreinterpretq_u32_f32(s0);
    uint32x4_t b1 = vreinterpretq_u32_f32(s1);
    uint32x4_t r0 = vaddq_u32(vdupq_n_u32(0x7FFFU),
                              vandq_u32(vshrq_n_u32(b0, 16), vdupq_n_u32(1U)));
    uint32x4_t r1 = vaddq_u32(vdupq_n_u32(0x7FFFU),
                              vandq_u32(vshrq_n_u32(b1, 16), vdupq_n_u32(1U)));
    uint16x4_t o0 = vmovn_u32(vshrq_n_u32(vaddq_u32(b0, r0), 16));
    uint16x4_t o1 = vmovn_u32(vshrq_n_u32(vaddq_u32(b1, r1), 16));
    vst1q_u16(out + i, vcombine_u16(o0, o1));
    uint32x4_t inf0 = vceqq_u32(vandq_u32(b0, exp_mask), exp_mask);
    uint32x4_t inf1 = vceqq_u32(vandq_u32(b1, exp_mask), exp_mask);
    if (vmaxvq_u32(vorrq_u32(inf0, inf1)) != 0U) {
      for (size_t lane = 0U; lane < 8U; lane++) {
        float sum = (tb4_v2_bf16_to_f32(p0[i + lane]) +
                     tb4_v2_bf16_to_f32(p1[i + lane])) +
                    (tb4_v2_bf16_to_f32(p2[i + lane]) +
                     tb4_v2_bf16_to_f32(p3[i + lane]));
        out[i + lane] = tb4_v2_f32_to_bf16_rne(sum);
      }
    }
  }
  for (; i < count; i++) {
    float sum = (tb4_v2_bf16_to_f32(p0[i]) + tb4_v2_bf16_to_f32(p1[i])) +
                (tb4_v2_bf16_to_f32(p2[i]) + tb4_v2_bf16_to_f32(p3[i]));
    out[i] = tb4_v2_f32_to_bf16_rne(sum);
  }
#else
  for (size_t i = 0U; i < count; i++) {
    float sum = (tb4_v2_bf16_to_f32(p0[i]) + tb4_v2_bf16_to_f32(p1[i])) +
                (tb4_v2_bf16_to_f32(p2[i]) + tb4_v2_bf16_to_f32(p3[i]));
    out[i] = tb4_v2_f32_to_bf16_rne(sum);
  }
#endif
}

/* Bidirectional full-duplex 2-hop / pipelined 3+3-hop cut-through raw-L2 BF16 AllReduce:
 * - For `count <= TB4_V2_FRAME_ELEMS` (`M = 1`, `[3072..3840]`): 2-hop bidirectional
 *   full-duplex exchange (`next` + `previous` simultaneously on hop 0, then 1 relay hop
 *   for the opposite rank) = 2 wire latencies total!
 * - For `count > TB4_V2_FRAME_ELEMS` (`M = 2..32`): Dual-direction striped 3+3-hop
 *   chained ring where half the frames flow CW (`link 0`) and half flow CCW (`link 1`)
 *   simultaneously over both 20 Gbit/s TB4 links (`2x` wire bandwidth, pipelined bursts,
 *   zero thread wakeups)! */
static int tb4_v2_ring_parallel_enabled(int is_allgather) {
  const char *env = getenv(is_allgather ? "TTDD_V2_RING_PARALLEL_AG" : "TTDD_V2_RING_PARALLEL");
  return (env != NULL && strcmp(env, "0") != 0) ? 1 : 0;
}

static int32_t tb4_v2_helper_launch_single(tb4_msg_channel_t *ch, int op,
                                           uint16_t *local, size_t count,
                                           uint32_t step_seq,
                                           uint16_t *prev_out, uint16_t *opp_out,
                                           uint32_t *out_job) {
  if (ch == NULL || !ch->helper_started || out_job == NULL) return WT_ERR_INVALID_ARGUMENT;
  ch->helper_op = op;
  ch->helper_inout = local;
  ch->helper_prev_out = prev_out;
  ch->helper_opp_out = opp_out;
  ch->helper_count = count;
  ch->helper_step_seq = step_seq;
  ch->helper_status = WT_OK;
  atomic_store_explicit(&ch->helper_prev_ready, 0, memory_order_relaxed);
  uint32_t job = atomic_load_explicit(&ch->helper_job_seq, memory_order_relaxed) + 1U;
  if (job == 0U) job = 1U;
  atomic_store_explicit(&ch->helper_job_seq, job, memory_order_seq_cst);
  tb4_v2_wake_helper_if_parked(ch);
  *out_job = job;
  return WT_OK;
}

/* Polls both ring links in an interleaved fashion until two expected frames
 * have arrived, keeping already-matched data and stashing unmatched traffic.
 * Avoids head-of-line blocking where waiting on one link delays consuming a
 * frame already present on the other link. */
static int32_t tb4_v2_recv_two_raw(tb4_msg_channel_t *ring,
                                   uint32_t step_seq,
                                   int linkA, uint32_t hopA, uint32_t chunkA,
                                   uint8_t senderA, uint8_t *outA,
                                   int linkB, uint32_t hopB, uint32_t chunkB,
                                   uint8_t senderB, uint8_t *outB,
                                   size_t expected_payload_bytes) {
  int gotA = tb4_v2_try_pop_stash(ring, linkA, TB4_V2_OP_ALLREDUCE, step_seq, 0U,
                                  hopA, chunkA, senderA, outA, expected_payload_bytes);
  int gotB = tb4_v2_try_pop_stash(ring, linkB, TB4_V2_OP_ALLREDUCE, step_seq, 0U,
                                  hopB, chunkB, senderB, outB, expected_payload_bytes);
  if (gotA && gotB) return WT_OK;
  uint32_t spins = 0U;
  uint64_t deadline = 0ULL;
  while (!gotA || !gotB) {
    if (!gotA) {
      int matched = 0;
      int32_t rc = tb4_v2_poll_bpf_once(ring, linkA, 1, TB4_V2_OP_ALLREDUCE,
                                        step_seq, 0U, hopA, chunkA, senderA,
                                        outA, expected_payload_bytes, &matched);
      if (rc != WT_OK) return rc;
      gotA = matched;
    }
    if (!gotB) {
      int matched = 0;
      int32_t rc = tb4_v2_poll_bpf_once(ring, linkB, 1, TB4_V2_OP_ALLREDUCE,
                                        step_seq, 0U, hopB, chunkB, senderB,
                                        outB, expected_payload_bytes, &matched);
      if (rc != WT_OK) return rc;
      gotB = matched;
    }
    if (gotA && gotB) return WT_OK;
    if ((++spins & 63U) == 0U) {
      wt_tb4_message_channel_t *cA = (linkA == 0) ? ring->next : ring->previous;
      if (deadline == 0ULL) {
        deadline = wt_now_us() + (uint64_t)cA->timeout_ms * 1000ULL;
      } else if (wt_now_us() >= deadline) {
        fprintf(stderr,
                "TB4V2-RECV2-TIMEOUT rank=%u seq=%u bytes=%zu\n",
                (unsigned)ring->rank, (unsigned)step_seq, expected_payload_bytes);
        return WT_ERR_TIMEOUT;
      }
    }
    tb4_arm64_yield();
  }
  return WT_OK;
}

int32_t tb4_v2_allreduce_bf16_chained(tb4_msg_channel_t *ch,
                                      uint16_t *inout_bf16, size_t count,
                                      uint32_t step_seq) {
  if (ch == NULL || inout_bf16 == NULL || count == 0U ||
      count > SIZE_MAX / sizeof(uint16_t)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int32_t status = WT_OK;
  const uint8_t rank = ch->rank;
  const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);
  const uint8_t prev_rank = (uint8_t)((rank + 3U) & 3U);

  if (count <= (size_t)TB4_V2_FRAME_ELEMS) {
    /* Fast 2-hop bidirectional full-duplex gather + canonical 4-way FP32->BF16 sum! */
    if (ch->slice_elements < (size_t)TB4_V2_FRAME_ELEMS) {
      size_t prev_elems = ch->slice_elements;
      for (size_t r = 0U; r < 4U; r++) {
        uint16_t *buf = (uint16_t *)calloc(TB4_V2_FRAME_ELEMS, sizeof(uint16_t));
        if (buf == NULL) {
          status = wt_io_failure(ENOMEM);
          goto cleanup;
        }
        if (ch->peer_slices_mlocked[r] && ch->peer_slices[r] != NULL) {
          (void)munlock(ch->peer_slices[r], prev_elems * sizeof(uint16_t));
          ch->peer_slices_mlocked[r] = 0;
        }
        free(ch->peer_slices[r]);
        ch->peer_slices[r] = buf;
        tb4_v2_prefault_and_mlock(buf, (size_t)TB4_V2_FRAME_ELEMS * sizeof(uint16_t),
                                  &ch->peer_slices_mlocked[r]);
      }
      ch->slice_elements = TB4_V2_FRAME_ELEMS;
    }
    const size_t bytes = count * sizeof(uint16_t);
    uint16_t *b_prev = ch->peer_slices[0];
    uint16_t *b_next = ch->peer_slices[1];
    uint16_t *b_opp  = ch->peer_slices[2];

    int ring_trace = 0;
    uint64_t tr0 = 0, tr1 = 0, tr2 = 0, tr3 = 0, tr4 = 0, tr5 = 0, tr6 = 0;
    {
      static int trace_env = -1;
      static int trace_skip = 0;
      static int trace_count = 0;
      static int trace_seen = 0;
      if (trace_env < 0) {
        trace_env = (getenv("TTDD_V2_RING_TRACE") != NULL) ? 1 : 0;
        const char *sk = getenv("TTDD_V2_RING_TRACE_SKIP");
        trace_skip = (sk != NULL) ? atoi(sk) : 0;
      }
      if (trace_env) {
        trace_seen++;
        if (trace_seen > trace_skip && trace_count < 6) { ring_trace = 1; trace_count++; tr0 = wt_now_us(); }
      }
    }
    if (ch->helper_started && tb4_v2_ring_parallel_enabled(0)) {
      uint32_t job = 0U;
      status = tb4_v2_helper_launch_single(ch, 1, inout_bf16, count, step_seq,
                                           b_prev, b_opp, &job);
      if (status != WT_OK) goto cleanup;
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U, rank,
                               (const uint8_t *)inout_bf16, bytes);
      if (status == WT_OK) {
        status = tb4_v2_recv_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                                 next_rank, next_rank, (uint8_t *)b_next,
                                 TB4_V2_FRAME_BYTES, bytes);
      }
      while (atomic_load_explicit(&ch->helper_prev_ready, memory_order_acquire) == 0) {
        tb4_arm64_yield();
      }
      if (status == WT_OK) {
        status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 1U,
                                 prev_rank, (const uint8_t *)b_prev, bytes);
      }
      while (atomic_load_explicit(&ch->helper_done_seq, memory_order_acquire) != job) {
        tb4_arm64_yield();
      }
      if (status == WT_OK && ch->helper_status != WT_OK) status = ch->helper_status;
      if (status != WT_OK) goto cleanup;
      if (ring_trace) { tr1 = tr2 = tr3 = tr4 = tr5 = tr6 = wt_now_us(); }
    } else {
      /* Hop 0: simultaneously transmit local slice on BOTH links (`next` and `previous`) */
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U, rank,
                               (const uint8_t *)inout_bf16, bytes);
      if (status != WT_OK) goto cleanup;
      if (ring_trace) tr1 = wt_now_us();
      status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U, rank,
                               (const uint8_t *)inout_bf16, bytes);
      if (status != WT_OK) goto cleanup;
      if (ring_trace) tr2 = wt_now_us();

      /* Receive `prev_rank` on link 1 and immediately relay it forward on link 0 (Hop 1)! */
      status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                               prev_rank, prev_rank, (uint8_t *)b_prev,
                               TB4_V2_FRAME_BYTES, bytes);
      if (status != WT_OK) goto cleanup;
      if (ring_trace) tr3 = wt_now_us();
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 1U,
                               prev_rank, (const uint8_t *)b_prev, bytes);
      if (status != WT_OK) goto cleanup;
      if (ring_trace) tr4 = wt_now_us();

      /* Receive `next_rank` (Hop 0 on link 0) and `opp_rank` (Hop 1 on link 1) */
      status = tb4_v2_recv_two_raw(
          ch, step_seq,
          0, 0U, (uint32_t)next_rank, next_rank, (uint8_t *)b_next,
          1, 1U, (uint32_t)((rank + 2U) & 3U), prev_rank, (uint8_t *)b_opp,
          bytes);
      if (status != WT_OK) goto cleanup;
      if (ring_trace) { tr5 = wt_now_us(); tr6 = tr5; }
    }

    const uint16_t *p0 = NULL;
    const uint16_t *p1 = NULL;
    const uint16_t *p2 = NULL;
    const uint16_t *p3 = NULL;
    switch (rank) {
      case 0U: p0 = inout_bf16; p1 = b_next; p2 = b_opp; p3 = b_prev; break;
      case 1U: p0 = b_prev; p1 = inout_bf16; p2 = b_next; p3 = b_opp; break;
      case 2U: p0 = b_opp; p1 = b_prev; p2 = inout_bf16; p3 = b_next; break;
      default: p0 = b_next; p1 = b_opp; p2 = b_prev; p3 = inout_bf16; break;
    }
    tb4_v2_bf16_reduce4(inout_bf16, p0, p1, p2, p3, count);
    if (ring_trace) {
      uint64_t tr7 = wt_now_us();
      fprintf(stderr, "RINGTRACE rank=%u seq=%u bytes=%zu send0=%llu send1=%llu recvprev=%llu relay=%llu recvnext=%llu recvopp=%llu reduce=%llu total=%llu\n",
              (unsigned)rank, (unsigned)step_seq, bytes,
              (unsigned long long)(tr1 - tr0), (unsigned long long)(tr2 - tr1),
              (unsigned long long)(tr3 - tr2), (unsigned long long)(tr4 - tr3),
              (unsigned long long)(tr5 - tr4), (unsigned long long)(tr6 - tr5),
              (unsigned long long)(tr7 - tr6), (unsigned long long)(tr7 - tr0));
    }
    ch->stats.allreduces++;
    goto cleanup;
  }

  /* Multi-frame (`M = 2..32`):
   * - When `count <= 8 * TB4_V2_FRAME_ELEMS` (`<= 34,816` elems, e.g. `M = 6` `18,432..23,040` elems = `5..6` frames):
   *   2-hop pipelined full-duplex AllGather + single NEON 4-way FP32->BF16 reduction (`282 us` -> parallelized CW/CCW!).
   * - When `count > 8 * TB4_V2_FRAME_ELEMS` (e.g. `M = 20` `61,440` elems = `122.9 KiB`):
   *   2-Core True Full-Duplex Dual-Ring Reduce-Scatter + AllGather!
   *   Caller (`P-Core 1`) runs the CW ring (`sub 0..3`, `link 0` TX + `link 1` RX) while the dedicated spin-polled
   *   CCW helper (`P-Core 4`) runs the CCW ring (`sub 4..7`, `link 1` TX + `link 0` RX) in parallel with ZERO lock contention! */
  if (ch->slice_elements < count) {
    size_t prev_elems = ch->slice_elements;
    for (size_t r = 0U; r < 4U; r++) {
      uint16_t *buf = (uint16_t *)calloc(count, sizeof(uint16_t));
      if (buf == NULL) {
        status = wt_io_failure(ENOMEM);
        goto cleanup;
      }
      if (ch->peer_slices_mlocked[r] && ch->peer_slices[r] != NULL) {
        (void)munlock(ch->peer_slices[r], prev_elems * sizeof(uint16_t));
        ch->peer_slices_mlocked[r] = 0;
      }
      free(ch->peer_slices[r]);
      ch->peer_slices[r] = buf;
      tb4_v2_prefault_and_mlock(buf, count * sizeof(uint16_t),
                                &ch->peer_slices_mlocked[r]);
    }
    ch->slice_elements = count;
  }

  if (ch->helper_started && count > TB4_V2_FRAME_ELEMS &&
      (count + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS <= 64U) {
    /* Wake spin-polled CCW helper (`P-Core 4`, `< 0.3 us` atomic store, `0` syscalls!) */
    ch->helper_op = 0;
    ch->helper_inout = inout_bf16;
    ch->helper_count = count;
    ch->helper_step_seq = step_seq;
    ch->helper_status = WT_OK;
    uint32_t job = atomic_load_explicit(&ch->helper_job_seq, memory_order_relaxed) + 1U;
    if (job == 0U) job = 1U;
    atomic_store_explicit(&ch->helper_job_seq, job, memory_order_seq_cst);
    tb4_v2_wake_helper_if_parked(ch);

    if (count <= 8U * (size_t)TB4_V2_FRAME_ELEMS) {
      const uint8_t opp_rank = (uint8_t)((rank + 2U) & 3U);
      const size_t frame_count = (count + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
      const uint64_t all_mask = (frame_count == 64U) ? ~0ULL : ((1ULL << frame_count) - 1ULL);
      uint64_t even_mask = 0ULL;
      for (size_t f = 0U; f < frame_count; f += 2U) even_mask |= (1ULL << f);

      uint16_t *b_prev = ch->peer_slices[0];
      uint16_t *b_next = ch->peer_slices[1];
      uint16_t *b_opp  = ch->peer_slices[2];

      size_t tx0_cursor = 0U;
      uint64_t got_prev = 0ULL;
      uint64_t got_opp_even = 0ULL;
      uint64_t relay_pending = 0ULL;
      uint32_t spins = 0U;
      uint64_t deadline = 0ULL;
      tb4_v2_direct_ag_cw_ctx_t dctx = {
          step_seq, count, frame_count, prev_rank, opp_rank,
          b_prev, b_opp, &got_prev, &got_opp_even, &relay_pending};

      while (tx0_cursor < frame_count || got_prev != all_mask || got_opp_even != even_mask || relay_pending != 0ULL) {
        int progressed = 0;

        if (tx0_cursor < frame_count) {
          size_t f = tx0_cursor;
          size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
          size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
          status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, rank,
                                   (const uint8_t *)(inout_bf16 + off), elems * sizeof(uint16_t));
          if (status != WT_OK) break;
          tx0_cursor++;
          progressed = 1;
        }

        int direct_hit = 0;
        if (got_prev != all_mask || got_opp_even != even_mask || relay_pending != 0ULL) {
          status = tb4_v2_poll_bpf_once_ex(ch, 1, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                           &direct_hit, tb4_v2_direct_ag_cw_fn, &dctx);
          if (status != WT_OK) break;
          if (direct_hit) progressed = 1;
          for (size_t f = 0U; f < frame_count; f++) {
            const uint64_t bit = 1ULL << f;
            const size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
            const size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
            const size_t bytes = elems * sizeof(uint16_t);
            int relay_now = 0;
            if ((relay_pending & bit) != 0ULL) {
              relay_pending &= ~bit;
              relay_now = 1;
            } else if ((got_prev & bit) == 0ULL &&
                       tb4_v2_try_pop_stash(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, prev_rank,
                                            prev_rank, (uint8_t *)(b_prev + off), bytes)) {
              got_prev |= bit;
              progressed = 1;
              if ((f & 1U) == 0U) relay_now = 1;
            }
            if (relay_now) {
              status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, prev_rank,
                                       (const uint8_t *)(b_prev + off), bytes);
              if (status != WT_OK) break;
              progressed = 1;
            }
            if ((f & 1U) == 0U && (got_opp_even & bit) == 0ULL &&
                tb4_v2_try_pop_stash(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, opp_rank,
                                     prev_rank, (uint8_t *)(b_opp + off), bytes)) {
              got_opp_even |= bit;
              progressed = 1;
            }
          }
          if (status != WT_OK) break;
        }

        if (!progressed) {
          if ((++spins & 63U) == 0U) {
            if (deadline == 0ULL) {
              deadline = wt_now_us() + (uint64_t)ch->next->timeout_ms * 1000ULL;
            } else if (wt_now_us() >= deadline) {
              status = WT_ERR_TIMEOUT;
              break;
            }
          }
          tb4_arm64_yield();
        }
      }

      while (atomic_load_explicit(&ch->helper_done_seq, memory_order_acquire) != job) {
        tb4_arm64_yield();
      }
      if (status == WT_OK && ch->helper_status != WT_OK) {
        status = ch->helper_status;
      }
      if (status == WT_OK) {
        const uint16_t *p0 = NULL;
        const uint16_t *p1 = NULL;
        const uint16_t *p2 = NULL;
        const uint16_t *p3 = NULL;
        switch (rank) {
          case 0U: p0 = inout_bf16; p1 = b_next; p2 = b_opp; p3 = b_prev; break;
          case 1U: p0 = b_prev; p1 = inout_bf16; p2 = b_next; p3 = b_opp; break;
          case 2U: p0 = b_opp; p1 = b_prev; p2 = inout_bf16; p3 = b_next; break;
          default: p0 = b_next; p1 = b_opp; p2 = b_prev; p3 = inout_bf16; break;
        }
        tb4_v2_bf16_reduce4(inout_bf16, p0, p1, p2, p3, count);
        ch->stats.allreduces++;
      }
    } else {
      /* Cut-through frame-level pipelined CW 3+3 Reduce-Scatter + AllGather (`sub 0..3`, `link 0` TX + `link 1` RX) */
      uint16_t *rx_cw_buf = ch->peer_slices[0];
      size_t sub_starts[8];
      size_t sub_counts[8];
      size_t base_q = (count / 8U) & ~(size_t)7U;
      size_t cursor = 0U;
      for (size_t s = 0U; s < 8U; s++) {
        sub_starts[s] = cursor;
        size_t rem = count - cursor;
        size_t take = (s == 7U) ? rem : (base_q < rem ? base_q : rem);
        sub_counts[s] = take;
        cursor += take;
      }

      uint32_t send_idx[6];
      uint32_t recv_idx[6];
      size_t tx_frames[6];
      size_t rx_frames[6];
      uint32_t tx_mask[6];
      uint32_t rx_mask[6];
      uint32_t full_tx[6];
      uint32_t full_rx[6];
      for (uint32_t ph = 0U; ph < 6U; ph++) {
        int ag = (ph >= 3U);
        uint32_t h = ag ? (ph - 3U) : ph;
        send_idx[ph] = ag ? ((rank + 1U + 4U - h) & 3U) : ((rank + 4U - h) & 3U);
        recv_idx[ph] = ag ? ((rank + 4U - h) & 3U)      : ((rank + 3U + 4U - h) & 3U);
        tx_frames[ph] = (sub_counts[send_idx[ph]] + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
        rx_frames[ph] = (sub_counts[recv_idx[ph]] + TB4_V2_FRAME_ELEMS - 1U) / TB4_V2_FRAME_ELEMS;
        tx_mask[ph] = 0U;
        rx_mask[ph] = 0U;
        full_tx[ph] = (tx_frames[ph] == 0U) ? 0U : ((1U << tx_frames[ph]) - 1U);
        full_rx[ph] = (rx_frames[ph] == 0U) ? 0U : ((1U << rx_frames[ph]) - 1U);
      }

      uint32_t spins = 0U;
      uint64_t deadline = 0ULL;
      while (rx_mask[0] != full_rx[0] || rx_mask[1] != full_rx[1] || rx_mask[2] != full_rx[2] ||
             rx_mask[3] != full_rx[3] || rx_mask[4] != full_rx[4] || rx_mask[5] != full_rx[5] ||
             tx_mask[0] != full_tx[0] || tx_mask[1] != full_tx[1] || tx_mask[2] != full_tx[2] ||
             tx_mask[3] != full_tx[3] || tx_mask[4] != full_tx[4] || tx_mask[5] != full_tx[5]) {
        int progressed = 0;

        int sent_one = 0;
        for (uint32_t ph = 0U; ph < 6U && !sent_one; ph++) {
          if (tx_mask[ph] == full_tx[ph]) continue;
          for (size_t pf = 0U; pf < tx_frames[ph]; pf++) {
            uint32_t bit = 1U << pf;
            if ((tx_mask[ph] & bit) != 0U) continue;
            int ready = (ph == 0U) || (pf >= rx_frames[ph - 1U]) || ((rx_mask[ph - 1U] & bit) != 0U);
            if (!ready) continue;
            size_t off = pf * (size_t)TB4_V2_FRAME_ELEMS;
            size_t cnt = sub_counts[send_idx[ph]];
            size_t n = (cnt - off < TB4_V2_FRAME_ELEMS) ? (cnt - off) : TB4_V2_FRAME_ELEMS;
            status = tb4_v2_send_raw(
                ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)pf, ph, send_idx[ph],
                (const uint8_t *)(inout_bf16 + sub_starts[send_idx[ph]] + off), n * sizeof(uint16_t));
            if (status != WT_OK) break;
            tx_mask[ph] |= bit;
            sent_one = 1;
            progressed = 1;
            break;
          }
          if (status != WT_OK) break;
        }
        if (status != WT_OK) break;

        int direct_hit = 0;
        tb4_v2_direct_rs_ctx_t rs_ctx = {
            step_seq, prev_rank, inout_bf16, sub_starts, sub_counts,
            send_idx, recv_idx, tx_frames, rx_frames, tx_mask, rx_mask};
        status = tb4_v2_poll_bpf_once_ex(ch, 1, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                         &direct_hit, tb4_v2_direct_rs_fn, &rs_ctx);
        if (status != WT_OK) break;
        if (direct_hit) progressed = 1;

        for (uint32_t ph = 0U; ph < 6U; ph++) {
          if (rx_mask[ph] == full_rx[ph]) continue;
          int ag = (ph >= 3U);
          for (size_t pf = 0U; pf < rx_frames[ph]; pf++) {
            uint32_t bit = 1U << pf;
            if ((rx_mask[ph] & bit) != 0U) continue;
            int safe = 1;
            for (uint32_t prev_ph = 0U; prev_ph < ph; prev_ph++) {
              if (send_idx[prev_ph] == recv_idx[ph] && pf < tx_frames[prev_ph] && ((tx_mask[prev_ph] & bit) == 0U)) {
                safe = 0;
                break;
              }
              if (recv_idx[prev_ph] == recv_idx[ph] && pf < rx_frames[prev_ph] && ((rx_mask[prev_ph] & bit) == 0U)) {
                safe = 0;
                break;
              }
            }
            if (!safe) continue;

            size_t off = pf * (size_t)TB4_V2_FRAME_ELEMS;
            size_t cnt = sub_counts[recv_idx[ph]];
            size_t n = (cnt - off < TB4_V2_FRAME_ELEMS) ? (cnt - off) : TB4_V2_FRAME_ELEMS;
            uint16_t *dst = ag ? (inout_bf16 + sub_starts[recv_idx[ph]] + off) : (rx_cw_buf + off);
            if (tb4_v2_try_pop_stash(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)pf,
                                     ph, recv_idx[ph], prev_rank, (uint8_t *)dst,
                                     n * sizeof(uint16_t))) {
              if (!ag && n > 0U) {
                tb4_v2_bf16_add_inplace(inout_bf16 + sub_starts[recv_idx[ph]] + off, dst, n);
              }
              rx_mask[ph] |= bit;
              progressed = 1;
            }
          }
        }

        if (!progressed) {
          if ((++spins & 63U) == 0U) {
            if (deadline == 0ULL) {
              deadline = wt_now_us() + (uint64_t)ch->next->timeout_ms * 1000ULL;
            } else if (wt_now_us() >= deadline) {
              status = WT_ERR_TIMEOUT;
              break;
            }
          }
          tb4_arm64_yield();
        }
      }

      while (atomic_load_explicit(&ch->helper_done_seq, memory_order_acquire) != job) {
        tb4_arm64_yield();
      }
      if (status == WT_OK && ch->helper_status != WT_OK) {
        status = ch->helper_status;
      }
      if (status == WT_OK) ch->stats.allreduces++;
    }
    goto cleanup;
  }

  const uint8_t opp_rank = (uint8_t)((rank + 2U) & 3U);
  const size_t frame_count = (count + (size_t)TB4_V2_FRAME_ELEMS - 1U) / (size_t)TB4_V2_FRAME_ELEMS;
  if (frame_count == 0U || frame_count > 64U) {
    status = WT_ERR_INVALID_ARGUMENT;
    goto cleanup;
  }
  uint16_t *b_prev = ch->peer_slices[0];
  uint16_t *b_next = ch->peer_slices[1];
  uint16_t *b_opp  = ch->peer_slices[2];

  uint64_t got_prev = 0ULL;
  uint64_t got_next = 0ULL;
  uint64_t got_opp  = 0ULL;
  uint64_t relay_cw_pending = 0ULL;
  uint64_t relay_ccw_pending = 0ULL;
  const uint64_t all_mask = (frame_count == 64U) ? ~0ULL : ((1ULL << frame_count) - 1ULL);
  size_t tx0_cursor = 0U;
  uint32_t spins = 0U;
  uint64_t deadline = 0ULL;
  tb4_v2_direct_fb_ctx_t fb_ctx1 = {
      1, step_seq, count, frame_count, prev_rank, next_rank, opp_rank,
      b_prev, b_next, b_opp, &got_prev, &got_next, &got_opp,
      &relay_cw_pending, &relay_ccw_pending};
  tb4_v2_direct_fb_ctx_t fb_ctx0 = {
      0, step_seq, count, frame_count, prev_rank, next_rank, opp_rank,
      b_prev, b_next, b_opp, &got_prev, &got_next, &got_opp,
      &relay_cw_pending, &relay_ccw_pending};

  while ((got_prev & got_next & got_opp) != all_mask || tx0_cursor < frame_count ||
         relay_cw_pending != 0ULL || relay_ccw_pending != 0ULL) {
    int progressed = 0;

    /* Inject at most 1 Hop-0 frame pair per poll cycle so BPF RX queues are drained continuously */
    if (tx0_cursor < frame_count) {
      size_t f = tx0_cursor;
      size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
      size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
      size_t bytes = elems * sizeof(uint16_t);
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, rank,
                               (const uint8_t *)(inout_bf16 + off), bytes);
      if (status != WT_OK) goto cleanup;
      status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, rank,
                               (const uint8_t *)(inout_bf16 + off), bytes);
      if (status != WT_OK) goto cleanup;
      tx0_cursor++;
      progressed = 1;
    }

    int direct1 = 0;
    int direct0 = 0;
    status = tb4_v2_poll_bpf_once_ex(ch, 1, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                     &direct1, tb4_v2_direct_fb_fn, &fb_ctx1);
    if (status != WT_OK) goto cleanup;
    status = tb4_v2_poll_bpf_once_ex(ch, 0, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U,
                                     &direct0, tb4_v2_direct_fb_fn, &fb_ctx0);
    if (status != WT_OK) goto cleanup;
    if (direct1 || direct0) progressed = 1;

    /* Scan stashed frames on link 1 (`prev_rank`) and link 0 (`next_rank`) for ANY ready `step_seq` frame (out-of-order cut-through!) */
    for (size_t f = 0U; f < frame_count; f++) {
      const uint64_t bit = 1ULL << f;
      const size_t off = f * (size_t)TB4_V2_FRAME_ELEMS;
      const size_t elems = (count - off < TB4_V2_FRAME_ELEMS) ? (count - off) : TB4_V2_FRAME_ELEMS;
      const size_t bytes = elems * sizeof(uint16_t);
      int relay_cw = 0;
      if ((relay_cw_pending & bit) != 0ULL) {
        relay_cw_pending &= ~bit;
        relay_cw = 1;
      } else if ((got_prev & bit) == 0ULL &&
                 tb4_v2_try_pop_stash(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, prev_rank,
                                      prev_rank, (uint8_t *)(b_prev + off), bytes)) {
        got_prev |= bit;
        progressed = 1;
        if ((f & 1U) == 0U) relay_cw = 1;
      }
      if (relay_cw) {
        /* Cut-through relay even frame CW on link 0 immediately! */
        status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, prev_rank,
                                 (const uint8_t *)(b_prev + off), bytes);
        if (status != WT_OK) goto cleanup;
        progressed = 1;
      }

      int relay_ccw = 0;
      if ((relay_ccw_pending & bit) != 0ULL) {
        relay_ccw_pending &= ~bit;
        relay_ccw = 1;
      } else if ((got_next & bit) == 0ULL &&
                 tb4_v2_try_pop_stash(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 0U, next_rank,
                                      next_rank, (uint8_t *)(b_next + off), bytes)) {
        got_next |= bit;
        progressed = 1;
        if ((f & 1U) != 0U) relay_ccw = 1;
      }
      if (relay_ccw) {
        /* Cut-through relay odd frame CCW on link 1 immediately! */
        status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U, next_rank,
                                 (const uint8_t *)(b_next + off), bytes);
        if (status != WT_OK) goto cleanup;
        progressed = 1;
      }

      if ((got_opp & bit) == 0ULL) {
        int opp_link = ((f & 1U) == 0U) ? 1 : 0;
        uint8_t opp_via = ((f & 1U) == 0U) ? prev_rank : next_rank;
        if (tb4_v2_try_pop_stash(ch, opp_link, TB4_V2_OP_ALLREDUCE, step_seq, (uint32_t)f, 1U,
                                 opp_rank, opp_via, (uint8_t *)(b_opp + off), bytes)) {
          got_opp |= bit;
          progressed = 1;
        }
      }
    }

    if (!progressed) {
      if ((++spins & 63U) == 0U) {
        if (deadline == 0ULL) {
          deadline = wt_now_us() + (uint64_t)ch->next->timeout_ms * 1000ULL;
        } else if (wt_now_us() >= deadline) {
          status = WT_ERR_TIMEOUT;
          goto cleanup;
        }
      }
      tb4_arm64_yield();
    }
  }

  {
    const uint16_t *p0 = NULL;
    const uint16_t *p1 = NULL;
    const uint16_t *p2 = NULL;
    const uint16_t *p3 = NULL;
    switch (rank) {
      case 0U: p0 = inout_bf16; p1 = b_next; p2 = b_opp; p3 = b_prev; break;
      case 1U: p0 = b_prev; p1 = inout_bf16; p2 = b_next; p3 = b_opp; break;
      case 2U: p0 = b_opp; p1 = b_prev; p2 = inout_bf16; p3 = b_next; break;
      default: p0 = b_next; p1 = b_opp; p2 = b_prev; p3 = inout_bf16; break;
    }
    tb4_v2_bf16_reduce4(inout_bf16, p0, p1, p2, p3, count);
  }
  ch->stats.allreduces++;

cleanup:
  if (status != WT_OK) ch->stats.protocol_errors++;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

int32_t tb4_v2_broadcast_bf16(tb4_msg_channel_t *ch, uint16_t *inout_bf16,
                              size_t count, uint32_t step_seq,
                              uint8_t owner_rank) {
  if (ch == NULL || inout_bf16 == NULL || count == 0U ||
      count > (size_t)TB4_V2_FRAME_ELEMS || owner_rank >= 4U) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int32_t status = WT_OK;
  const size_t payload_bytes = count * sizeof(uint16_t);
  const uint8_t rank = ch->rank;
  const uint8_t next_owner = (uint8_t)((owner_rank + 1U) & 3U);
  const uint8_t prev_owner = (uint8_t)((owner_rank + 3U) & 3U);
  const uint8_t opp_owner  = (uint8_t)((owner_rank + 2U) & 3U);

  /* 2-hop bidirectional broadcast from `owner_rank`:
   * Hop 0: owner sends to both `next_owner` (link 0) and `prev_owner` (link 1).
   * Hop 1: `next_owner` forwards to `opp_owner` (link 0). */
  if (rank == owner_rank) {
    status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             0U, 0U, (const uint8_t *)inout_bf16, payload_bytes);
    if (status != WT_OK) goto cleanup;
    status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             0U, 0U, (const uint8_t *)inout_bf16, payload_bytes);
    if (status != WT_OK) goto cleanup;
  } else if (rank == next_owner) {
    status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             0U, 0U, owner_rank, (uint8_t *)inout_bf16,
                             payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
    status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             1U, 0U, (const uint8_t *)inout_bf16, payload_bytes);
    if (status != WT_OK) goto cleanup;
  } else if (rank == prev_owner) {
    status = tb4_v2_recv_raw(ch, 0, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             0U, 0U, owner_rank, (uint8_t *)inout_bf16,
                             payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
  } else if (rank == opp_owner) {
    status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_BROADCAST, step_seq, owner_rank,
                             1U, 0U, next_owner, (uint8_t *)inout_bf16,
                             payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
  }
  ch->stats.broadcasts++;

cleanup:
  if (status != WT_OK) ch->stats.protocol_errors++;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

/* Paired BF16 AllReduce (`V3-IDEA-04`): fuses two disjoint BF16 tensors
 * (`inoutA[0..countA)` and `inoutB[0..countB)`) into ONE 2-hop raw-L2
 * collective round with 3-element `writev()` scatter-gather TX (`0` intermediate
 * packing copies!) and canonical rank-ordered FP32->BF16 reduction into each
 * destination buffer. Falls back cleanly to two chained calls if
 * `countA + countB > TB4_V2_FRAME_ELEMS`. */
int32_t tb4_v2_allreduce_bf16_pair_chained(tb4_msg_channel_t *ch,
                                           uint16_t *inoutA, size_t countA,
                                           uint16_t *inoutB, size_t countB,
                                           uint32_t step_seq) {
  if (ch == NULL || inoutA == NULL || inoutB == NULL || countA == 0U ||
      countB == 0U || inoutA == inoutB ||
      countA > SIZE_MAX / sizeof(uint16_t) ||
      countB > SIZE_MAX / sizeof(uint16_t) - countA) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  const size_t total_count = countA + countB;
  if (total_count > (size_t)TB4_V2_FRAME_ELEMS) {
    int32_t stA = tb4_v2_allreduce_bf16_chained(ch, inoutA, countA, step_seq);
    if (stA != WT_OK) return stA;
    return tb4_v2_allreduce_bf16_chained(ch, inoutB, countB, step_seq + 1U);
  }
  pthread_mutex_lock(&ch->mutex);
  int32_t status = WT_OK;
  const uint8_t rank = ch->rank;
  const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);
  const uint8_t prev_rank = (uint8_t)((rank + 3U) & 3U);

  if (ch->slice_elements < (size_t)TB4_V2_FRAME_ELEMS) {
    size_t prev_elems = ch->slice_elements;
    for (size_t r = 0U; r < 4U; r++) {
      uint16_t *buf = (uint16_t *)calloc(TB4_V2_FRAME_ELEMS, sizeof(uint16_t));
      if (buf == NULL) {
        status = wt_io_failure(ENOMEM);
        goto cleanup;
      }
      if (ch->peer_slices_mlocked[r] && ch->peer_slices[r] != NULL) {
        (void)munlock(ch->peer_slices[r], prev_elems * sizeof(uint16_t));
        ch->peer_slices_mlocked[r] = 0;
      }
      free(ch->peer_slices[r]);
      ch->peer_slices[r] = buf;
      tb4_v2_prefault_and_mlock(buf, (size_t)TB4_V2_FRAME_ELEMS * sizeof(uint16_t),
                                &ch->peer_slices_mlocked[r]);
    }
    ch->slice_elements = TB4_V2_FRAME_ELEMS;
  }

  const size_t bytesA = countA * sizeof(uint16_t);
  const size_t bytesB = countB * sizeof(uint16_t);
  const size_t total_bytes = bytesA + bytesB;
  uint16_t *b_prev = ch->peer_slices[0];
  uint16_t *b_next = ch->peer_slices[1];
  uint16_t *b_opp  = ch->peer_slices[2];

  status = tb4_v2_send_raw_pair(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U, rank,
                                (const uint8_t *)inoutA, bytesA,
                                (const uint8_t *)inoutB, bytesB);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_send_raw_pair(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U, rank,
                                (const uint8_t *)inoutA, bytesA,
                                (const uint8_t *)inoutB, bytesB);
  if (status != WT_OK) goto cleanup;

  status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                           prev_rank, prev_rank, (uint8_t *)b_prev,
                           TB4_V2_FRAME_BYTES, total_bytes);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 1U,
                           prev_rank, (const uint8_t *)b_prev, total_bytes);
  if (status != WT_OK) goto cleanup;

  status = tb4_v2_recv_two_raw(
      ch, step_seq,
      0, 0U, (uint32_t)next_rank, next_rank, (uint8_t *)b_next,
      1, 1U, (uint32_t)((rank + 2U) & 3U), prev_rank, (uint8_t *)b_opp,
      total_bytes);
  if (status != WT_OK) goto cleanup;

  const uint16_t *p0A = NULL, *p1A = NULL, *p2A = NULL, *p3A = NULL;
  const uint16_t *p0B = NULL, *p1B = NULL, *p2B = NULL, *p3B = NULL;
  switch (rank) {
    case 0U:
      p0A = inoutA; p1A = b_next; p2A = b_opp; p3A = b_prev;
      p0B = inoutB; p1B = b_next + countA; p2B = b_opp + countA; p3B = b_prev + countA;
      break;
    case 1U:
      p0A = b_prev; p1A = inoutA; p2A = b_next; p3A = b_opp;
      p0B = b_prev + countA; p1B = inoutB; p2B = b_next + countA; p3B = b_opp + countA;
      break;
    case 2U:
      p0A = b_opp; p1A = b_prev; p2A = inoutA; p3A = b_next;
      p0B = b_opp + countA; p1B = b_prev + countA; p2B = inoutB; p3B = b_next + countA;
      break;
    default:
      p0A = b_next; p1A = b_opp; p2A = b_prev; p3A = inoutA;
      p0B = b_next + countA; p1B = b_opp + countA; p2B = b_prev + countA; p3B = inoutB;
      break;
  }
  tb4_v2_bf16_reduce4(inoutA, p0A, p1A, p2A, p3A, countA);
  tb4_v2_bf16_reduce4(inoutB, p0B, p1B, p2B, p3B, countB);
  ch->stats.allreduces++;

cleanup:
  if (status != WT_OK) ch->stats.protocol_errors++;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

/* Non-blocking Hop-1 relay & BPF drain for in-flight pipelined single-frame
 * BF16 allreduces (`V3-IDEA-02` / `V3-IDEA-08`). Caller holds `ch->mutex`. */
static int32_t tb4_v2_pipeline_pump_locked(tb4_msg_channel_t *ch) {
  if (!ch->pipe_active[0] && !ch->pipe_active[1]) return WT_OK;
  const uint8_t prev_rank = (uint8_t)((ch->rank + 3U) & 3U);
  int32_t rc0 = tb4_v2_poll_bpf_once(ch, 0, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U, NULL);
  if (rc0 != WT_OK) return rc0;
  int32_t rc1 = tb4_v2_poll_bpf_once(ch, 1, 0, 0U, 0U, 0U, 0U, 0U, 0U, NULL, 0U, NULL);
  if (rc1 != WT_OK) return rc1;
  for (int slot = 0; slot < 2; ++slot) {
    if (!ch->pipe_active[slot] || ch->pipe_relayed[slot]) continue;
    const size_t bytes = ch->pipe_count[slot] * sizeof(uint16_t);
    uint16_t *b_prev = ch->pipe_slices[slot][0];
    if (tb4_v2_try_pop_stash(ch, 1, TB4_V2_OP_ALLREDUCE, ch->pipe_seq[slot],
                             0U, 0U, prev_rank, prev_rank,
                             (uint8_t *)b_prev, bytes)) {
      int32_t st = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, ch->pipe_seq[slot],
                                   0U, 1U, prev_rank, (const uint8_t *)b_prev, bytes);
      if (st != WT_OK) return st;
      ch->pipe_relayed[slot] = 1;
    }
  }
  return WT_OK;
}

int32_t tb4_v2_allreduce_bf16_pipelined_submit(tb4_msg_channel_t *ch,
                                               uint16_t *inout_bf16,
                                               size_t count,
                                               uint32_t step_seq) {
  if (ch == NULL || inout_bf16 == NULL || count == 0U ||
      count > (size_t)TB4_V2_FRAME_ELEMS) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int slot = -1;
  for (int s = 0; s < 2; ++s) {
    if (!ch->pipe_active[s] && ch->pipe_slices[s][0] != NULL &&
        ch->pipe_slices[s][1] != NULL && ch->pipe_slices[s][2] != NULL) {
      slot = s;
      break;
    }
  }
  if (slot < 0) {
    pthread_mutex_unlock(&ch->mutex);
    return WT_ERR_PROTOCOL;
  }
  const size_t bytes = count * sizeof(uint16_t);
  int32_t status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                                   ch->rank, (const uint8_t *)inout_bf16, bytes);
  if (status == WT_OK) {
    status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                             ch->rank, (const uint8_t *)inout_bf16, bytes);
  }
  if (status == WT_OK) {
    ch->pipe_active[slot] = 1;
    ch->pipe_relayed[slot] = 0;
    ch->pipe_seq[slot] = step_seq;
    ch->pipe_count[slot] = count;
    (void)tb4_v2_pipeline_pump_locked(ch);
  } else {
    ch->stats.protocol_errors++;
  }
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

int32_t tb4_v2_allreduce_bf16_pipelined_finish(tb4_msg_channel_t *ch,
                                               uint16_t *inout_bf16,
                                               size_t count,
                                               uint32_t step_seq) {
  if (ch == NULL || inout_bf16 == NULL || count == 0U ||
      count > (size_t)TB4_V2_FRAME_ELEMS) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int slot = -1;
  for (int s = 0; s < 2; ++s) {
    if (ch->pipe_active[s] && ch->pipe_seq[s] == step_seq &&
        ch->pipe_count[s] == count) {
      slot = s;
      break;
    }
  }
  if (slot < 0) {
    pthread_mutex_unlock(&ch->mutex);
    return WT_ERR_PROTOCOL;
  }
  int32_t status = WT_OK;
  const uint8_t rank = ch->rank;
  const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);
  const uint8_t prev_rank = (uint8_t)((rank + 3U) & 3U);
  const size_t bytes = count * sizeof(uint16_t);
  uint16_t *b_prev = ch->pipe_slices[slot][0];
  uint16_t *b_next = ch->pipe_slices[slot][1];
  uint16_t *b_opp  = ch->pipe_slices[slot][2];

  if (!ch->pipe_relayed[slot]) {
    status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 0U,
                             prev_rank, prev_rank, (uint8_t *)b_prev,
                             TB4_V2_FRAME_BYTES, bytes);
    if (status == WT_OK) {
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLREDUCE, step_seq, 0U, 1U,
                               prev_rank, (const uint8_t *)b_prev, bytes);
    }
    if (status == WT_OK) ch->pipe_relayed[slot] = 1;
  }
  /* Also opportunistically relay the other active slot if its Hop-0 arrived! */
  if (status == WT_OK) {
    (void)tb4_v2_pipeline_pump_locked(ch);
    status = tb4_v2_recv_two_raw(
        ch, step_seq,
        0, 0U, (uint32_t)next_rank, next_rank, (uint8_t *)b_next,
        1, 1U, (uint32_t)((rank + 2U) & 3U), prev_rank, (uint8_t *)b_opp,
        bytes);
  }
  if (status == WT_OK) {
    const uint16_t *p0 = NULL, *p1 = NULL, *p2 = NULL, *p3 = NULL;
    switch (rank) {
      case 0U: p0 = inout_bf16; p1 = b_next; p2 = b_opp; p3 = b_prev; break;
      case 1U: p0 = b_prev; p1 = inout_bf16; p2 = b_next; p3 = b_opp; break;
      case 2U: p0 = b_opp; p1 = b_prev; p2 = inout_bf16; p3 = b_next; break;
      default: p0 = b_next; p1 = b_opp; p2 = b_prev; p3 = inout_bf16; break;
    }
    tb4_v2_bf16_reduce4(inout_bf16, p0, p1, p2, p3, count);
    ch->stats.allreduces++;
  } else {
    ch->stats.protocol_errors++;
  }
  ch->pipe_active[slot] = 0;
  ch->pipe_relayed[slot] = 0;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

int32_t tb4_v2_allgather_bf16(tb4_msg_channel_t *ch, uint16_t *packets,
                              size_t count_per_rank, uint32_t step_seq) {
  if (ch == NULL || packets == NULL || count_per_rank == 0U ||
      count_per_rank > (size_t)TB4_V2_FRAME_ELEMS ||
      count_per_rank > SIZE_MAX / (4U * sizeof(uint16_t))) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int32_t status = WT_OK;
  const size_t payload_bytes = count_per_rank * sizeof(uint16_t);
  const uint8_t rank = ch->rank;
  const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);
  const uint8_t prev_rank = (uint8_t)((rank + 3U) & 3U);
  const uint8_t opp_rank  = (uint8_t)((rank + 2U) & 3U);
  uint16_t *local = packets + (size_t)rank * count_per_rank;
  uint16_t *prev_slot = packets + (size_t)prev_rank * count_per_rank;
  uint16_t *next_slot = packets + (size_t)next_rank * count_per_rank;
  uint16_t *opp_slot  = packets + (size_t)opp_rank * count_per_rank;

  int ag_trace = 0;
  uint64_t ag0 = 0, ag1 = 0, ag2 = 0, ag3 = 0, ag4 = 0, ag5 = 0;
  {
    static int ag_env = -1;
    static int ag_count = 0;
    if (ag_env < 0) ag_env = (getenv("TTDD_V2_RING_TRACE") != NULL) ? 1 : 0;
    if (ag_env && ag_count < 6) { ag_trace = 1; ag_count++; ag0 = wt_now_us(); }
  }
  if (ch->helper_started && tb4_v2_ring_parallel_enabled(1)) {
    uint32_t job = 0U;
    status = tb4_v2_helper_launch_single(ch, 2, local, count_per_rank, step_seq,
                                         prev_slot, opp_slot, &job);
    if (status != WT_OK) goto cleanup;
    status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                             (uint32_t)rank, (const uint8_t *)local, payload_bytes);
    if (status == WT_OK) {
      status = tb4_v2_recv_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                               (uint32_t)next_rank, next_rank,
                               (uint8_t *)next_slot, payload_bytes, payload_bytes);
    }
    while (atomic_load_explicit(&ch->helper_prev_ready, memory_order_acquire) == 0) {
      tb4_arm64_yield();
    }
    if (status == WT_OK) {
      status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 1U,
                               (uint32_t)prev_rank, (const uint8_t *)prev_slot,
                               payload_bytes);
    }
    while (atomic_load_explicit(&ch->helper_done_seq, memory_order_acquire) != job) {
      tb4_arm64_yield();
    }
    if (status == WT_OK && ch->helper_status != WT_OK) status = ch->helper_status;
    if (status != WT_OK) goto cleanup;
    if (ag_trace) { ag1 = ag2 = ag3 = ag4 = ag5 = wt_now_us(); }
  } else {
    /* 2-hop bidirectional full-duplex all-gather: every rank sends its local
     * packet to both neighbors on hop 0, relays its previous neighbor's packet
     * on hop 1, and receives next (hop 0), prev (hop 0), and opp (hop 1). */
    status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                             (uint32_t)rank, (const uint8_t *)local, payload_bytes);
    if (status != WT_OK) goto cleanup;
    if (ag_trace) ag1 = wt_now_us();
    status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                             (uint32_t)rank, (const uint8_t *)local, payload_bytes);
    if (status != WT_OK) goto cleanup;
    if (ag_trace) ag2 = wt_now_us();
    status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                             (uint32_t)prev_rank, prev_rank,
                             (uint8_t *)prev_slot, payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
    if (ag_trace) ag3 = wt_now_us();
    status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 1U,
                             (uint32_t)prev_rank, (const uint8_t *)prev_slot,
                             payload_bytes);
    if (status != WT_OK) goto cleanup;
    if (ag_trace) ag4 = wt_now_us();
    status = tb4_v2_recv_raw(ch, 0, TB4_V2_OP_ALLGATHER, step_seq, 0U, 0U,
                             (uint32_t)next_rank, next_rank,
                             (uint8_t *)next_slot, payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
    if (ag_trace) ag5 = wt_now_us();
    status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_ALLGATHER, step_seq, 0U, 1U,
                             (uint32_t)opp_rank, prev_rank,
                             (uint8_t *)opp_slot, payload_bytes, payload_bytes);
    if (status != WT_OK) goto cleanup;
  }
  if (ag_trace) {
    uint64_t ag6 = wt_now_us();
    fprintf(stderr, "AGTTRACE rank=%u seq=%u bytes=%zu send0=%llu send1=%llu recvprev=%llu relay=%llu recvnext=%llu recvopp=%llu total=%llu\n",
            (unsigned)rank, (unsigned)step_seq, payload_bytes,
            (unsigned long long)(ag1 - ag0), (unsigned long long)(ag2 - ag1),
            (unsigned long long)(ag3 - ag2), (unsigned long long)(ag4 - ag3),
            (unsigned long long)(ag5 - ag4), (unsigned long long)(ag6 - ag5),
            (unsigned long long)(ag6 - ag0));
  }
  ch->stats.broadcasts++;

cleanup:
  if (status != WT_OK) ch->stats.protocol_errors++;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}

static void tb4_v2_store_greedy_record(uint8_t out[8], float max_logit,
                                       uint32_t token_id) {
  uint32_t bits;
  memcpy(&bits, &max_logit, sizeof(bits));
  tb4_v2_store_u32(out, bits);
  tb4_v2_store_u32(out + 4U, token_id);
}

static void tb4_v2_load_greedy_record(const uint8_t in[8], float *max_logit,
                                      uint32_t *token_id) {
  uint32_t bits = tb4_v2_load_u32(in);
  memcpy(max_logit, &bits, sizeof(bits));
  *token_id = tb4_v2_load_u32(in + 4U);
}

int32_t tb4_v2_greedy_argmax(tb4_msg_channel_t *ch, float local_max_logit,
                             uint32_t local_global_argmax, uint32_t step_seq,
                             float *out_max_logit,
                             uint32_t *out_global_argmax) {
  if (ch == NULL || out_max_logit == NULL || out_global_argmax == NULL ||
      !isfinite(local_max_logit)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  pthread_mutex_lock(&ch->mutex);
  int32_t status = WT_OK;
  const uint8_t rank = ch->rank;
  const uint8_t next_rank = (uint8_t)((rank + 1U) & 3U);
  const uint8_t prev_rank = (uint8_t)((rank + 3U) & 3U);
  const uint8_t opp_rank  = (uint8_t)((rank + 2U) & 3U);
  uint8_t records[4][8];
  tb4_v2_store_greedy_record(records[rank], local_max_logit,
                             local_global_argmax);

  /* 2-hop bidirectional 8-byte gather across all 4 ranks */
  status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 0U,
                           rank, records[rank], 8U);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_send_raw(ch, 1, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 0U,
                           rank, records[rank], 8U);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 0U,
                           prev_rank, prev_rank, records[prev_rank], 8U, 8U);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_send_raw(ch, 0, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 1U,
                           prev_rank, records[prev_rank], 8U);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_recv_raw(ch, 0, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 0U,
                           next_rank, next_rank, records[next_rank], 8U, 8U);
  if (status != WT_OK) goto cleanup;
  status = tb4_v2_recv_raw(ch, 1, TB4_V2_OP_GREEDY_GATHER, step_seq, 0U, 1U,
                           opp_rank, prev_rank, records[opp_rank], 8U, 8U);
  if (status != WT_OK) goto cleanup;

  float best_logit = 0.0f;
  uint32_t best_id = UINT32_MAX;
  for (uint32_t chunk = 0U; chunk < 4U; chunk++) {
    float logit;
    uint32_t token_id;
    tb4_v2_load_greedy_record(records[chunk], &logit, &token_id);
    if (!isfinite(logit)) {
      status = WT_ERR_PROTOCOL;
      goto cleanup;
    }
    if (chunk == 0U || logit > best_logit ||
        (logit == best_logit && token_id < best_id)) {
      best_logit = logit;
      best_id = token_id;
    }
  }
  *out_max_logit = best_logit;
  *out_global_argmax = best_id;
  ch->stats.greedy_gathers++;

cleanup:
  if (status != WT_OK) ch->stats.protocol_errors++;
  pthread_mutex_unlock(&ch->mutex);
  return status;
}
