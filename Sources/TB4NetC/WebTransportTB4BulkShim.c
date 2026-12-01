#include "WebTransportTB4BulkShim.h"
#define WT_TB4_DEFAULT_CHUNK_SIZE 8832U
#define WT_TB4_DEFAULT_FEC_K 16U
#define WT_TB4_DEFAULT_LANES 4U
#define WT_TB4_MAX_LANES 8U

#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <poll.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

#include <CommonCrypto/CommonDigest.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

typedef int32_t wt_status_t;
#define WT_OK 0
#define WT_ERR_INVALID_ARGUMENT (-1)
#define WT_ERR_IO (-2)
#define WT_ERR_TIMEOUT (-3)
#define WT_ERR_PROTOCOL (-4)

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

typedef wt_tb4_shim_stats_t wt_tb4_bulk_stats_t;
static wt_tb4_bulk_config_t wt_tb4_bulk_config_default(void);
static wt_status_t wt_tb4_bulk_server_run(const wt_tb4_bulk_config_t *config, uint32_t max_transfers, wt_tb4_bulk_stats_t *last_stats);
static wt_status_t wt_tb4_bulk_send_buffer(const wt_tb4_bulk_config_t *config, const uint8_t *data, size_t length, wt_tb4_bulk_stats_t *out_stats);
static wt_status_t wt_tb4_bulk_send_file(const wt_tb4_bulk_config_t *config, const char *file_path, wt_tb4_bulk_stats_t *out_stats);

#define WTB4_MAGIC 0x34425457U
#define WTB4_HDR_SIZE 32U
#define WTB4_MAX_PKT 9000U

#define WTB4_FLAG_DATA 0x01U
#define WTB4_FLAG_PARITY 0x02U
#define WTB4_FLAG_START 0x04U
#define WTB4_FLAG_READY 0x08U
#define WTB4_FLAG_NACK 0x10U
#define WTB4_FLAG_DONE 0x20U
#define WTB4_FLAG_FIN 0x40U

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
  uint16_t lane_ports[WT_TB4_MAX_LANES];
} wtb4_ready_payload_t;

typedef struct wtb4_done_payload {
  uint64_t received_bytes;
  uint64_t elapsed_us;
  uint64_t fec_recovered;
  uint32_t sha256_ok;
  uint32_t reserved;
} wtb4_done_payload_t;

static uint64_t now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static uint32_t crc32c_compute(const uint8_t *buf, size_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  size_t i = 0U;
#if defined(__ARM_FEATURE_CRC32)
  while (i + 8U <= len) {
    uint64_t v;
    memcpy(&v, buf + i, sizeof(v));
    crc = __crc32cd(crc, v);
    i += 8U;
  }
  while (i < len) {
    crc = __crc32cb(crc, buf[i++]);
  }
#else
  for (; i < len; i++) {
    crc ^= buf[i];
    for (int b = 0; b < 8; b++) {
      crc = (crc >> 1) ^ (0x82F63B78U & (0U - (crc & 1U)));
    }
  }
#endif
  return ~crc;
}

static void xor_buf(uint8_t *dst, const uint8_t *src, size_t len) {
  size_t i = 0U;
  for (; i + 8U <= len; i += 8U) {
    uint64_t a, b;
    memcpy(&a, dst + i, 8U);
    memcpy(&b, src + i, 8U);
    a ^= b;
    memcpy(dst + i, &a, 8U);
  }
  for (; i < len; i++) dst[i] ^= src[i];
}

typedef struct sha_slice_ctx {
  const uint8_t *data;
  size_t len;
  uint8_t digest[32];
  int ok;
} sha_slice_ctx_t;

static int cc_sha256_all(const uint8_t *data, size_t len, uint8_t out[32]) {
  CC_SHA256_CTX ctx;
  CC_SHA256_Init(&ctx);
  size_t off = 0;
  while (off < len) {
    size_t step = len - off;
    if (step > 0x40000000U) step = 0x40000000U;
    CC_SHA256_Update(&ctx, data + off, (CC_LONG)step);
    off += step;
  }
  CC_SHA256_Final(out, &ctx);
  return 1;
}

static void *sha_slice_thread(void *arg) {
  sha_slice_ctx_t *c = (sha_slice_ctx_t *)arg;
  c->ok = cc_sha256_all(c->data, c->len, c->digest);
  return NULL;
}

static int compute_sha256(const uint8_t *data, size_t len, uint8_t out[32]) {
  if (len < 4U * 1024U * 1024U) {
    return cc_sha256_all(data, len, out);
  }
  sha_slice_ctx_t slices[4];
  pthread_t th[4];
  size_t step = len / 4U;
  for (int i = 0; i < 4; i++) {
    slices[i].data = data + (size_t)i * step;
    slices[i].len = (i == 3) ? (len - 3U * step) : step;
    slices[i].ok = 0;
    pthread_create(&th[i], NULL, sha_slice_thread, &slices[i]);
  }
  uint8_t combined[128];
  for (int i = 0; i < 4; i++) {
    pthread_join(th[i], NULL);
    if (!slices[i].ok) return 0;
    memcpy(combined + (size_t)i * 32U, slices[i].digest, 32U);
  }
  return cc_sha256_all(combined, sizeof(combined), out);
}

static int open_udp_socket(const char *bind_host, uint16_t port, uint16_t *actual_port) {
  int fd = socket(AF_INET, SOCK_DGRAM, 0);
  if (fd < 0) return -1;
  int one = 1;
  (void)setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  int sizes[] = {16 * 1024 * 1024, 12 * 1024 * 1024, 7 * 1024 * 1024, 4 * 1024 * 1024, 2 * 1024 * 1024};
  for (size_t i = 0; i < 5; i++) {
    if (setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sizes[i], sizeof(int)) == 0) break;
  }
  for (size_t i = 0; i < 5; i++) {
    if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sizes[i], sizeof(int)) == 0) break;
  }
  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  if (bind_host != NULL && bind_host[0] != '\0') {
    if (inet_pton(AF_INET, bind_host, &addr.sin_addr) != 1) {
      close(fd);
      return -1;
    }
  } else {
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
  }
  if (bind(fd, (struct sockaddr *)&addr, sizeof(addr)) != 0) {
    close(fd);
    return -1;
  }
  if (actual_port != NULL) {
    socklen_t slen = sizeof(addr);
    if (getsockname(fd, (struct sockaddr *)&addr, &slen) == 0) {
      *actual_port = ntohs(addr.sin_port);
    }
  }
  return fd;
}

static void seal_packet(uint8_t *pkt, const wtb4_hdr_t *hdr, size_t payload_len) {
  wtb4_hdr_t h = *hdr;
  h.magic = WTB4_MAGIC;
  h.payload_len = (uint16_t)payload_len;
  h.crc32c = 0U;
  memcpy(pkt, &h, WTB4_HDR_SIZE);
  h.crc32c = crc32c_compute(pkt, WTB4_HDR_SIZE + payload_len);
  memcpy(pkt + 24U, &h.crc32c, sizeof(uint32_t));
}

static int verify_packet(const uint8_t *pkt, size_t n, wtb4_hdr_t *out_hdr) {
  if (n < WTB4_HDR_SIZE) return 0;
  wtb4_hdr_t h;
  memcpy(&h, pkt, WTB4_HDR_SIZE);
  if (h.magic != WTB4_MAGIC) return 0;
  if (WTB4_HDR_SIZE + (size_t)h.payload_len != n) return 0;
  uint8_t tmp[WTB4_HDR_SIZE];
  memcpy(tmp, pkt, WTB4_HDR_SIZE);
  memset(tmp + 24U, 0, 4U);
  uint32_t crc = 0xFFFFFFFFU;
#if defined(__ARM_FEATURE_CRC32)
  for (size_t i = 0; i < WTB4_HDR_SIZE; i += 8U) {
    uint64_t v;
    memcpy(&v, tmp + i, 8U);
    crc = __crc32cd(crc, v);
  }
  const uint8_t *p = pkt + WTB4_HDR_SIZE;
  size_t plen = h.payload_len;
  size_t i = 0U;
  while (i + 8U <= plen) {
    uint64_t v;
    memcpy(&v, p + i, 8U);
    crc = __crc32cd(crc, v);
    i += 8U;
  }
  while (i < plen) crc = __crc32cb(crc, p[i++]);
  crc = ~crc;
#else
  uint8_t check[WTB4_MAX_PKT];
  memcpy(check, tmp, WTB4_HDR_SIZE);
  memcpy(check + WTB4_HDR_SIZE, pkt + WTB4_HDR_SIZE, h.payload_len);
  crc = crc32c_compute(check, n);
#endif
  if (crc != h.crc32c) return 0;
  *out_hdr = h;
  return 1;
}

static wt_tb4_bulk_config_t wt_tb4_bulk_config_default(void) {
  wt_tb4_bulk_config_t cfg;
  memset(&cfg, 0, sizeof(cfg));
  cfg.chunk_size = WT_TB4_DEFAULT_CHUNK_SIZE;
  cfg.fec_k = WT_TB4_DEFAULT_FEC_K;
  cfg.lanes = WT_TB4_DEFAULT_LANES;
  cfg.timeout_ms = 15000U;
  return cfg;
}

typedef struct rx_lane_ctx {
  int fd;
  uint32_t lane_id;
  uint32_t lanes;
  uint32_t transfer_id;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t total_packets;
  uint64_t total_bytes;
  uint8_t *buffer;
  uint8_t *received;
  volatile int *stop;
  uint64_t fec_recovered;
} rx_lane_ctx_t;

static void *rx_lane_thread(void *arg) {
  rx_lane_ctx_t *ctx = (rx_lane_ctx_t *)arg;
  uint8_t pkt[WTB4_MAX_PKT];
  uint8_t parity[WTB4_MAX_PKT];
  uint32_t last_stripe = 0xFFFFFFFFU;
  int have_parity = 0;

  while (!(*ctx->stop)) {
    ssize_t n = recv(ctx->fd, pkt, sizeof(pkt), MSG_DONTWAIT);
    if (n < 0) {
      struct pollfd pfd = {.fd = ctx->fd, .events = POLLIN};
      (void)poll(&pfd, 1, 1);
      continue;
    }
    if ((size_t)n < WTB4_HDR_SIZE) continue;
    wtb4_hdr_t h;
    memcpy(&h, pkt, WTB4_HDR_SIZE);
    if (h.magic != WTB4_MAGIC || h.transfer_id != ctx->transfer_id ||
        WTB4_HDR_SIZE + (size_t)h.payload_len != (size_t)n) {
      continue;
    }
    if ((h.flags & WTB4_FLAG_DATA) != 0U) {
      if (h.packet_index < ctx->total_packets && !ctx->received[h.packet_index]) {
        size_t off = (size_t)h.packet_index * (size_t)ctx->chunk_size;
        size_t max_len = (off + ctx->chunk_size <= ctx->total_bytes)
                             ? (size_t)ctx->chunk_size
                             : (size_t)(ctx->total_bytes - off);
        if (h.payload_len <= max_len) {
          memcpy(ctx->buffer + off, pkt + WTB4_HDR_SIZE, h.payload_len);
          ctx->received[h.packet_index] = 1U;
        }
      }
    } else if ((h.flags & WTB4_FLAG_PARITY) != 0U) {
      uint32_t base = h.stripe_id * ctx->fec_k;
      uint32_t count = (base + ctx->fec_k <= ctx->total_packets)
                           ? ctx->fec_k
                           : (ctx->total_packets > base ? ctx->total_packets - base : 0U);
      uint32_t missing = 0U, miss_idx = 0U;
      for (uint32_t k = 0U; k < count; k++) {
        if (!ctx->received[base + k]) {
          missing++;
          miss_idx = base + k;
        }
      }
      if (missing == 1U) {
        memcpy(parity, pkt + WTB4_HDR_SIZE, ctx->chunk_size);
        for (uint32_t k = 0U; k < count; k++) {
          uint32_t idx = base + k;
          if (idx == miss_idx) continue;
          size_t off = (size_t)idx * (size_t)ctx->chunk_size;
          size_t plen = (off + ctx->chunk_size <= ctx->total_bytes)
                            ? (size_t)ctx->chunk_size
                            : (size_t)(ctx->total_bytes - off);
          xor_buf(parity, ctx->buffer + off, plen);
        }
        size_t moff = (size_t)miss_idx * (size_t)ctx->chunk_size;
        size_t mlen = (moff + ctx->chunk_size <= ctx->total_bytes)
                          ? (size_t)ctx->chunk_size
                          : (size_t)(ctx->total_bytes - moff);
        memcpy(ctx->buffer + moff, parity, mlen);
        ctx->received[miss_idx] = 1U;
        ctx->fec_recovered++;
      } else {
        last_stripe = h.stripe_id;
        have_parity = 1;
        (void)last_stripe;
        (void)have_parity;
      }
    }
  }
  return NULL;
}

static wt_status_t wt_tb4_bulk_server_run(const wt_tb4_bulk_config_t *config, uint32_t max_transfers,
                                   wt_tb4_bulk_stats_t *last_stats) {
  if (config == NULL || config->port == 0U) return WT_ERR_INVALID_ARGUMENT;
  int ctrl_fd = open_udp_socket(config->bind_host, config->port, NULL);
  if (ctrl_fd < 0) return WT_ERR_IO;

  uint32_t handled = 0U;
  uint8_t pkt[WTB4_MAX_PKT];
  while (max_transfers == 0U || handled < max_transfers) {
    struct sockaddr_in peer;
    socklen_t plen = sizeof(peer);
    ssize_t n = recvfrom(ctrl_fd, pkt, sizeof(pkt), 0, (struct sockaddr *)&peer, &plen);
    if (n < 0) continue;
    wtb4_hdr_t h;
    if (!verify_packet(pkt, (size_t)n, &h) || (h.flags & WTB4_FLAG_START) == 0U) continue;
    if (h.payload_len != sizeof(wtb4_start_payload_t)) continue;

    wtb4_start_payload_t sp;
    memcpy(&sp, pkt + WTB4_HDR_SIZE, sizeof(sp));
    if (sp.chunk_size == 0U || sp.chunk_size > WT_TB4_DEFAULT_CHUNK_SIZE || sp.fec_k == 0U ||
        sp.lanes == 0U || sp.lanes > WT_TB4_MAX_LANES) {
      continue;
    }

    uint32_t total_pkts =
        (uint32_t)((sp.total_bytes + sp.chunk_size - 1ULL) / (uint64_t)sp.chunk_size);
    if (total_pkts == 0U) total_pkts = 1U;

    int out_fd = -1;
    uint8_t *buf = NULL;
    if (config->output_path != NULL && config->output_path[0] != '\0') {
      out_fd = open(config->output_path, O_RDWR | O_CREAT | O_TRUNC, 0644);
      if (out_fd < 0 || ftruncate(out_fd, (off_t)sp.total_bytes) != 0) {
        if (out_fd >= 0) close(out_fd);
        continue;
      }
      buf = (uint8_t *)mmap(NULL, (size_t)sp.total_bytes, PROT_READ | PROT_WRITE, MAP_SHARED,
                            out_fd, 0);
      if (buf == MAP_FAILED) {
        close(out_fd);
        continue;
      }
    } else {
      buf = (uint8_t *)malloc((size_t)(sp.total_bytes > 0 ? sp.total_bytes : 1));
      if (buf == NULL) continue;
    }
    uint8_t *received = (uint8_t *)calloc(total_pkts, 1U);
    if (received == NULL) {
      if (out_fd >= 0) {
        munmap(buf, (size_t)sp.total_bytes);
        close(out_fd);
      } else {
        free(buf);
      }
      continue;
    }

    wtb4_ready_payload_t rp;
    memset(&rp, 0, sizeof(rp));
    rp.lanes = sp.lanes;
    rx_lane_ctx_t lctx[WT_TB4_MAX_LANES];
    pthread_t threads[WT_TB4_MAX_LANES];
    volatile int stop = 0;

    for (uint32_t l = 0U; l < sp.lanes; l++) {
      lctx[l].fd = open_udp_socket(config->bind_host, 0U, &rp.lane_ports[l]);
      lctx[l].lane_id = l;
      lctx[l].lanes = sp.lanes;
      lctx[l].transfer_id = h.transfer_id;
      lctx[l].chunk_size = sp.chunk_size;
      lctx[l].fec_k = sp.fec_k;
      lctx[l].total_packets = total_pkts;
      lctx[l].total_bytes = sp.total_bytes;
      lctx[l].buffer = buf;
      lctx[l].received = received;
      lctx[l].stop = &stop;
      lctx[l].fec_recovered = 0ULL;
      pthread_create(&threads[l], NULL, rx_lane_thread, &lctx[l]);
    }

    uint64_t t0 = now_us();
    wtb4_hdr_t rh;
    memset(&rh, 0, sizeof(rh));
    rh.transfer_id = h.transfer_id;
    rh.flags = WTB4_FLAG_READY;
    memcpy(pkt + WTB4_HDR_SIZE, &rp, sizeof(rp));
    seal_packet(pkt, &rh, sizeof(rp));
    (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE + sizeof(rp), 0, (struct sockaddr *)&peer, plen);

    uint64_t deadline = t0 + (uint64_t)config->timeout_ms * 1000ULL;
    while (now_us() < deadline) {
      struct pollfd pfd = {.fd = ctrl_fd, .events = POLLIN};
      if (poll(&pfd, 1, 1) > 0) {
        ssize_t cn = recvfrom(ctrl_fd, pkt, sizeof(pkt), 0, (struct sockaddr *)&peer, &plen);
        wtb4_hdr_t ch;
        if (cn > 0 && verify_packet(pkt, (size_t)cn, &ch) && ch.transfer_id == h.transfer_id) {
          if ((ch.flags & WTB4_FLAG_START) != 0U) {
            memcpy(pkt + WTB4_HDR_SIZE, &rp, sizeof(rp));
            seal_packet(pkt, &rh, sizeof(rp));
            (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE + sizeof(rp), 0, (struct sockaddr *)&peer,
                         plen);
          } else if ((ch.flags & WTB4_FLAG_FIN) != 0U) {
            uint32_t nack_list[2048];
            uint32_t missing = 0U;
            for (uint32_t i = 0U; i < total_pkts && missing < 2048U; i++) {
              if (!received[i]) nack_list[missing++] = i;
            }
            if (missing == 0U) break;
            wtb4_hdr_t nh;
            memset(&nh, 0, sizeof(nh));
            nh.transfer_id = h.transfer_id;
            nh.flags = WTB4_FLAG_NACK;
            nh.reserved = missing;
            size_t nbytes = (size_t)missing * sizeof(uint32_t);
            memcpy(pkt + WTB4_HDR_SIZE, nack_list, nbytes);
            seal_packet(pkt, &nh, nbytes);
            (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE + nbytes, 0, (struct sockaddr *)&peer, plen);
          }
        }
      }
    }

    stop = 1;
    uint64_t fec_rec = 0ULL;
    for (uint32_t l = 0U; l < sp.lanes; l++) {
      pthread_join(threads[l], NULL);
      close(lctx[l].fd);
      fec_rec += lctx[l].fec_recovered;
    }

    uint64_t elapsed = now_us() - t0;
    uint8_t rx_sha[32];
    int sha_ok = compute_sha256(buf, (size_t)sp.total_bytes, rx_sha) &&
                 memcmp(rx_sha, sp.sha256, 32U) == 0;

    wtb4_done_payload_t dp;
    memset(&dp, 0, sizeof(dp));
    dp.received_bytes = sp.total_bytes;
    dp.elapsed_us = elapsed;
    dp.fec_recovered = fec_rec;
    dp.sha256_ok = (uint32_t)sha_ok;
    wtb4_hdr_t dh;
    memset(&dh, 0, sizeof(dh));
    dh.transfer_id = h.transfer_id;
    dh.flags = WTB4_FLAG_DONE;
    memcpy(pkt + WTB4_HDR_SIZE, &dp, sizeof(dp));
    seal_packet(pkt, &dh, sizeof(dp));
    for (int r = 0; r < 3; r++) {
      (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE + sizeof(dp), 0, (struct sockaddr *)&peer, plen);
    }

    if (last_stats != NULL) {
      last_stats->total_bytes = sp.total_bytes;
      last_stats->elapsed_us = elapsed;
      last_stats->fec_recovered = dp.fec_recovered;
      last_stats->retransmits = 0U;
      last_stats->packets_total = total_pkts;
      last_stats->sha256_ok = sha_ok;
    }

    free(received);
    if (out_fd >= 0) {
      munmap(buf, (size_t)sp.total_bytes);
      close(out_fd);
    } else {
      free(buf);
    }
    handled++;
  }

  close(ctrl_fd);
  return WT_OK;
}

typedef struct tx_lane_ctx {
  int fd;
  struct sockaddr_in peer;
  uint32_t lane_id;
  uint32_t lanes;
  uint32_t transfer_id;
  uint32_t chunk_size;
  uint32_t fec_k;
  uint32_t total_packets;
  uint64_t total_bytes;
  const uint8_t *data;
} tx_lane_ctx_t;

static void *tx_lane_thread(void *arg) {
  tx_lane_ctx_t *ctx = (tx_lane_ctx_t *)arg;
  uint8_t parity[WTB4_MAX_PKT];
  uint32_t total_stripes = (ctx->total_packets + ctx->fec_k - 1U) / ctx->fec_k;
  const char *pace_env = getenv("WT_TB4_PACE_GBPS");
  double pace_gbps = (pace_env != NULL && pace_env[0] != '\0') ? atof(pace_env) : 26.0;
  double lane_bytes_per_us = (pace_gbps > 0.0) ? (pace_gbps * 125.0 / (double)ctx->lanes) : 0.0;
  uint64_t lane_start = now_us();
  uint64_t lane_bytes = 0ULL;

  (void)connect(ctx->fd, (struct sockaddr *)&ctx->peer, sizeof(ctx->peer));

  for (uint32_t s = ctx->lane_id; s < total_stripes; s += ctx->lanes) {
    memset(parity, 0, ctx->chunk_size);
    uint32_t base = s * ctx->fec_k;
    for (uint32_t k = 0U; k < ctx->fec_k && base + k < ctx->total_packets; k++) {
      uint32_t idx = base + k;
      size_t off = (size_t)idx * (size_t)ctx->chunk_size;
      size_t plen = (off + ctx->chunk_size <= ctx->total_bytes)
                        ? (size_t)ctx->chunk_size
                        : (size_t)(ctx->total_bytes - off);
      const uint8_t *src = ctx->data + off;
      xor_buf(parity, src, plen);
      wtb4_hdr_t h;
      memset(&h, 0, sizeof(h));
      h.magic = WTB4_MAGIC;
      h.transfer_id = ctx->transfer_id;
      h.packet_index = idx;
      h.stripe_id = s;
      h.stripe_pos = (uint16_t)k;
      h.payload_len = (uint16_t)plen;
      h.flags = WTB4_FLAG_DATA;
      uint8_t hbuf[WTB4_HDR_SIZE];
      memcpy(hbuf, &h, WTB4_HDR_SIZE);
      struct iovec iov[2];
      iov[0].iov_base = hbuf;
      iov[0].iov_len = WTB4_HDR_SIZE;
      iov[1].iov_base = (void *)(uintptr_t)src;
      iov[1].iov_len = plen;
      struct msghdr msg;
      memset(&msg, 0, sizeof(msg));
      msg.msg_iov = iov;
      msg.msg_iovlen = 2;
      (void)sendmsg(ctx->fd, &msg, 0);
      lane_bytes += (uint64_t)(WTB4_HDR_SIZE + plen);
    }
    wtb4_hdr_t ph;
    memset(&ph, 0, sizeof(ph));
    ph.magic = WTB4_MAGIC;
    ph.transfer_id = ctx->transfer_id;
    ph.packet_index = s;
    ph.stripe_id = s;
    ph.stripe_pos = (uint16_t)ctx->fec_k;
    ph.payload_len = (uint16_t)ctx->chunk_size;
    ph.flags = WTB4_FLAG_PARITY;
    uint8_t hbuf[WTB4_HDR_SIZE];
    memcpy(hbuf, &ph, WTB4_HDR_SIZE);
    struct iovec iov[2];
    iov[0].iov_base = hbuf;
    iov[0].iov_len = WTB4_HDR_SIZE;
    iov[1].iov_base = parity;
    iov[1].iov_len = ctx->chunk_size;
    struct msghdr msg;
    memset(&msg, 0, sizeof(msg));
    msg.msg_iov = iov;
    msg.msg_iovlen = 2;
    (void)sendmsg(ctx->fd, &msg, 0);
    lane_bytes += (uint64_t)(WTB4_HDR_SIZE + ctx->chunk_size);
    if (lane_bytes_per_us > 0.0) {
      uint64_t target_us = lane_start + (uint64_t)((double)lane_bytes / lane_bytes_per_us);
      while (now_us() < target_us) {
      }
    }
  }
  return NULL;
}

static wt_status_t wt_tb4_bulk_send_buffer(const wt_tb4_bulk_config_t *config, const uint8_t *data,
                                    size_t length, wt_tb4_bulk_stats_t *out_stats) {
  if (config == NULL || config->peer_host == NULL || config->peer_port == 0U ||
      (data == NULL && length > 0U)) {
    return WT_ERR_INVALID_ARGUMENT;
  }
  uint32_t chunk_size = config->chunk_size ? config->chunk_size : WT_TB4_DEFAULT_CHUNK_SIZE;
  uint32_t fec_k = config->fec_k ? config->fec_k : WT_TB4_DEFAULT_FEC_K;
  uint32_t lanes = config->lanes ? config->lanes : WT_TB4_DEFAULT_LANES;
  if (length <= (size_t)chunk_size * 4U) {
    lanes = 1U;
    fec_k = 1U;
  }
  if (lanes > WT_TB4_MAX_LANES) lanes = WT_TB4_MAX_LANES;

  int ctrl_fd = open_udp_socket(config->bind_host, 0U, NULL);
  if (ctrl_fd < 0) return WT_ERR_IO;

  struct sockaddr_in peer;
  memset(&peer, 0, sizeof(peer));
  peer.sin_family = AF_INET;
  peer.sin_port = htons(config->peer_port);
  if (inet_pton(AF_INET, config->peer_host, &peer.sin_addr) != 1) {
    close(ctrl_fd);
    return WT_ERR_INVALID_ARGUMENT;
  }

  uint32_t xfer_id = (uint32_t)(now_us() & 0xFFFFFFFFU);
  wtb4_start_payload_t sp;
  memset(&sp, 0, sizeof(sp));
  sp.total_bytes = (uint64_t)length;
  sp.chunk_size = chunk_size;
  sp.fec_k = fec_k;
  sp.lanes = lanes;
  if (!compute_sha256(data, length, sp.sha256)) {
    close(ctrl_fd);
    return WT_ERR_IO;
  }

  uint8_t pkt[WTB4_MAX_PKT];
  wtb4_hdr_t sh;
  memset(&sh, 0, sizeof(sh));
  sh.transfer_id = xfer_id;
  sh.flags = WTB4_FLAG_START;
  memcpy(pkt + WTB4_HDR_SIZE, &sp, sizeof(sp));
  seal_packet(pkt, &sh, sizeof(sp));

  wtb4_ready_payload_t rp;
  int got_ready = 0;
  for (int attempt = 0; attempt < 20 && !got_ready; attempt++) {
    (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE + sizeof(sp), 0, (struct sockaddr *)&peer,
                 sizeof(peer));
    struct pollfd pfd = {.fd = ctrl_fd, .events = POLLIN};
    if (poll(&pfd, 1, 100) > 0) {
      ssize_t n = recv(ctrl_fd, pkt, sizeof(pkt), 0);
      wtb4_hdr_t rh;
      if (n > 0 && verify_packet(pkt, (size_t)n, &rh) && rh.transfer_id == xfer_id &&
          (rh.flags & WTB4_FLAG_READY) != 0U && rh.payload_len == sizeof(rp)) {
        memcpy(&rp, pkt + WTB4_HDR_SIZE, sizeof(rp));
        got_ready = 1;
      }
    }
  }
  if (!got_ready) {
    close(ctrl_fd);
    return WT_ERR_TIMEOUT;
  }

  uint32_t total_pkts = (uint32_t)((length + chunk_size - 1U) / chunk_size);
  if (total_pkts == 0U) total_pkts = 1U;
  uint64_t t0 = now_us();

  tx_lane_ctx_t lctx[WT_TB4_MAX_LANES];
  pthread_t threads[WT_TB4_MAX_LANES];
  for (uint32_t l = 0U; l < lanes; l++) {
    lctx[l].fd = open_udp_socket(config->bind_host, 0U, NULL);
    lctx[l].peer = peer;
    lctx[l].peer.sin_port = htons(rp.lane_ports[l]);
    lctx[l].lane_id = l;
    lctx[l].lanes = lanes;
    lctx[l].transfer_id = xfer_id;
    lctx[l].chunk_size = chunk_size;
    lctx[l].fec_k = fec_k;
    lctx[l].total_packets = total_pkts;
    lctx[l].total_bytes = (uint64_t)length;
    lctx[l].data = data;
    pthread_create(&threads[l], NULL, tx_lane_thread, &lctx[l]);
  }
  for (uint32_t l = 0U; l < lanes; l++) pthread_join(threads[l], NULL);

  uint64_t retransmits = 0ULL;
  wtb4_done_payload_t dp;
  memset(&dp, 0, sizeof(dp));
  int got_done = 0;
  uint64_t deadline = t0 + (uint64_t)(config->timeout_ms ? config->timeout_ms : 15000U) * 1000ULL;

  while (!got_done && now_us() < deadline) {
    wtb4_hdr_t fh;
    memset(&fh, 0, sizeof(fh));
    fh.transfer_id = xfer_id;
    fh.flags = WTB4_FLAG_FIN;
    seal_packet(pkt, &fh, 0U);
    (void)sendto(ctrl_fd, pkt, WTB4_HDR_SIZE, 0, (struct sockaddr *)&peer, sizeof(peer));

    struct pollfd pfd = {.fd = ctrl_fd, .events = POLLIN};
    if (poll(&pfd, 1, 3) > 0) {
      ssize_t n = recv(ctrl_fd, pkt, sizeof(pkt), 0);
      wtb4_hdr_t ch;
      if (n > 0 && verify_packet(pkt, (size_t)n, &ch) && ch.transfer_id == xfer_id) {
        if ((ch.flags & WTB4_FLAG_DONE) != 0U && ch.payload_len == sizeof(dp)) {
          memcpy(&dp, pkt + WTB4_HDR_SIZE, sizeof(dp));
          got_done = 1;
        } else if ((ch.flags & WTB4_FLAG_NACK) != 0U) {
          uint32_t count = ch.reserved;
          uint32_t indices[2048];
          if (count > 2048U) count = 2048U;
          memcpy(indices, pkt + WTB4_HDR_SIZE, (size_t)count * sizeof(uint32_t));
          for (uint32_t i = 0U; i < count; i++) {
            uint32_t idx = indices[i];
            if (idx >= total_pkts) continue;
            uint32_t s = idx / fec_k;
            uint32_t lane = s % lanes;
            size_t off = (size_t)idx * (size_t)chunk_size;
            size_t plen = (off + chunk_size <= length) ? (size_t)chunk_size : (length - off);
            wtb4_hdr_t dh;
            memset(&dh, 0, sizeof(dh));
            dh.transfer_id = xfer_id;
            dh.packet_index = idx;
            dh.stripe_id = s;
            dh.stripe_pos = (uint16_t)(idx % fec_k);
            dh.flags = WTB4_FLAG_DATA;
            memcpy(pkt + WTB4_HDR_SIZE, data + off, plen);
            seal_packet(pkt, &dh, plen);
            (void)send(lctx[lane].fd, pkt, WTB4_HDR_SIZE + plen, 0);
            retransmits++;
          }
        }
      }
    }
  }

  for (uint32_t l = 0U; l < lanes; l++) close(lctx[l].fd);
  close(ctrl_fd);

  if (!got_done) return WT_ERR_TIMEOUT;
  if (out_stats != NULL) {
    out_stats->total_bytes = (uint64_t)length;
    out_stats->elapsed_us = now_us() - t0;
    out_stats->fec_recovered = dp.fec_recovered;
    out_stats->retransmits = retransmits;
    out_stats->packets_total = total_pkts;
    out_stats->sha256_ok = (int)dp.sha256_ok;
  }
  return dp.sha256_ok ? WT_OK : WT_ERR_PROTOCOL;
}

static wt_status_t wt_tb4_bulk_send_file(const wt_tb4_bulk_config_t *config, const char *file_path,
                                  wt_tb4_bulk_stats_t *out_stats) {
  if (config == NULL || file_path == NULL) return WT_ERR_INVALID_ARGUMENT;
  int fd = open(file_path, O_RDONLY);
  if (fd < 0) return WT_ERR_IO;
  struct stat st;
  if (fstat(fd, &st) != 0) {
    close(fd);
    return WT_ERR_IO;
  }
  size_t len = (size_t)st.st_size;
  void *mapped = mmap(NULL, len > 0 ? len : 1, PROT_READ, MAP_PRIVATE, fd, 0);
  if (mapped == MAP_FAILED) {
    close(fd);
    return WT_ERR_IO;
  }
  wt_status_t status = wt_tb4_bulk_send_buffer(config, (const uint8_t *)mapped, len, out_stats);
  munmap(mapped, len > 0 ? len : 1);
  close(fd);
  return status;
}

int32_t wt_tb4_shim_server_run(const char *bind_host, uint16_t port, const char *output_path,
                               uint32_t max_transfers, uint32_t timeout_ms,
                               wt_tb4_shim_stats_t *out_stats) {
  wt_tb4_bulk_config_t cfg = wt_tb4_bulk_config_default();
  cfg.bind_host = bind_host;
  cfg.port = port;
  cfg.output_path = output_path;
  if (timeout_ms > 0) cfg.timeout_ms = timeout_ms;
  return wt_tb4_bulk_server_run(&cfg, max_transfers, out_stats);
}

int32_t wt_tb4_shim_send_buffer(const char *peer_host, uint16_t peer_port, const char *bind_host,
                                uint32_t chunk_size, uint32_t fec_k, uint32_t lanes,
                                uint32_t timeout_ms, const uint8_t *data, size_t length,
                                wt_tb4_shim_stats_t *out_stats) {
  wt_tb4_bulk_config_t cfg = wt_tb4_bulk_config_default();
  cfg.peer_host = peer_host;
  cfg.peer_port = peer_port;
  cfg.bind_host = bind_host;
  if (chunk_size > 0) cfg.chunk_size = chunk_size;
  if (fec_k > 0) cfg.fec_k = fec_k;
  if (lanes > 0) cfg.lanes = lanes;
  if (timeout_ms > 0) cfg.timeout_ms = timeout_ms;
  return wt_tb4_bulk_send_buffer(&cfg, data, length, out_stats);
}

int32_t wt_tb4_shim_send_file(const char *peer_host, uint16_t peer_port, const char *bind_host,
                              uint32_t chunk_size, uint32_t fec_k, uint32_t lanes,
                              uint32_t timeout_ms, const char *file_path,
                              wt_tb4_shim_stats_t *out_stats) {
  wt_tb4_bulk_config_t cfg = wt_tb4_bulk_config_default();
  cfg.peer_host = peer_host;
  cfg.peer_port = peer_port;
  cfg.bind_host = bind_host;
  if (chunk_size > 0) cfg.chunk_size = chunk_size;
  if (fec_k > 0) cfg.fec_k = fec_k;
  if (lanes > 0) cfg.lanes = lanes;
  if (timeout_ms > 0) cfg.timeout_ms = timeout_ms;
  return wt_tb4_bulk_send_file(&cfg, file_path, out_stats);
}
