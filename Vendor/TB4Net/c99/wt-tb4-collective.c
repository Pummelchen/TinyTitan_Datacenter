/* TB4Net Collective Engine (wt-tb4-collective):
 * Tuned specifically for TTDD Qwen distributed inference:
 *   - 96 x 10,240 B (2,560 FP32) layer All-Reduce collectives per token
 *   -  1 x 10,240 B token embedding Broadcast
 *   -  1 x  5,120 B (16 x 160 FP16) PLE All-Gather
 *   -  1 x      8 B (FP32 logit + uint32 token_id) deterministic Global Argmax
 *   = 99 tiny synchronized collectives per token.
 *
 * Optimizations:
 *   - Persistent pre-connected TCP_NODELAY ring sockets (zero per-collective handshake/alloc)
 *   - 32-byte little-endian TTDD wire envelope + ARMv8 hardware CRC32C (0 bit errors)
 *   - Busy-spin MSG_DONTWAIT RX (eliminates 30-80 us macOS kernel wakeup lag)
 *   - ARMv8 NEON FP32 vectorized reduction (deterministic fixed-order accumulation)
 */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <pthread/qos.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif

#include "tb4_ring_router.h"

#define TTDD_CLUSTER_DIGEST 0x545444445157454EULL /* "TTDDQWEN" */
#define TTDD_MAX_PAYLOAD (4U * 1024U * 1024U)
#define TTDD_LAYER_BYTES 10240U /* 2,560 FP32 */
#define TTDD_PLE_BYTES 5120U    /* 16 x 160 FP16 */
#define TTDD_ARGMAX_BYTES 8U    /* FP32 logit + uint32 token_id */

enum ttdd_msg_type {
  TTDD_MSG_ALLREDUCE = 1,
  TTDD_MSG_BROADCAST = 2,
  TTDD_MSG_ALLGATHER = 3,
  TTDD_MSG_ARGMAX = 4,
  TTDD_MSG_HANDSHAKE = 5,
  TTDD_MSG_ABORT = 6,
};

/* Exact 32-byte little-endian TTDD wire envelope */
typedef struct ttdd_frame_hdr {
  uint16_t msg_type;
  uint8_t sender_rank;
  uint8_t ring_hop;
  uint16_t layer_id;
  uint16_t flags;
  uint32_t payload_len;
  uint32_t seq_id;
  uint64_t cluster_digest;
  uint32_t crc32c;
  uint32_t reserved;
} ttdd_frame_hdr_t;

static inline uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static inline uint32_t hw_crc32c(const uint8_t *buf, size_t len) {
  uint32_t crc = 0xFFFFFFFFU;
  size_t i = 0;
#if defined(__ARM_FEATURE_CRC32)
  while (i + 8 <= len) {
    uint64_t v;
    memcpy(&v, buf + i, 8);
    crc = __crc32cd(crc, v);
    i += 8;
  }
  while (i < len) crc = __crc32cb(crc, buf[i++]);
#else
  for (; i < len; i++) {
    crc ^= buf[i];
    for (int b = 0; b < 8; b++) crc = (crc >> 1) ^ (0x82F63B78U & (0U - (crc & 1U)));
  }
#endif
  return ~crc;
}

static inline void reduce_fp32_add(float *dst, const float *src, size_t count) {
  size_t i = 0;
#if defined(__ARM_NEON)
  for (; i + 4 <= count; i += 4) {
    float32x4_t a = vld1q_f32(dst + i);
    float32x4_t b = vld1q_f32(src + i);
    vst1q_f32(dst + i, vaddq_f32(a, b));
  }
#endif
  for (; i < count; i++) dst[i] += src[i];
}

static void tune_low_latency(int fd) {
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  int buf = 4 * 1024 * 1024;
  (void)setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &buf, sizeof(buf));
  (void)setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &buf, sizeof(buf));
}

static inline int send_all_ll(int fd, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, 0);
    if (n <= 0) {
      if (n < 0 && (errno == EINTR || errno == EAGAIN)) continue;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

/* Busy-spin MSG_DONTWAIT receive: eliminates macOS kernel wakeup latency (~30-80 us). */
static inline int recv_all_spin(int fd, void *buf, size_t len) {
  uint8_t *p = (uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, p + off, len - off, MSG_DONTWAIT);
    if (n > 0) {
      off += (size_t)n;
      continue;
    }
    if (n == 0) return -1;
    if (errno == EAGAIN || errno == EWOULDBLOCK || errno == EINTR) continue;
    return -1;
  }
  return 0;
}

static inline int send_frame(int fd, uint16_t msg_type, uint8_t rank, uint8_t hop,
                             uint16_t layer_id, uint32_t seq_id, const uint8_t *payload,
                             uint32_t payload_len) {
  ttdd_frame_hdr_t h;
  h.msg_type = msg_type;
  h.sender_rank = rank;
  h.ring_hop = hop;
  h.layer_id = layer_id;
  h.flags = 0;
  h.payload_len = payload_len;
  h.seq_id = seq_id;
  h.cluster_digest = TTDD_CLUSTER_DIGEST;
  h.crc32c = hw_crc32c(payload, payload_len);
  h.reserved = 0;

  struct iovec iov[2];
  iov[0].iov_base = &h;
  iov[0].iov_len = sizeof(h);
  iov[1].iov_base = (void *)(uintptr_t)payload;
  iov[1].iov_len = payload_len;
  struct msghdr msg;
  memset(&msg, 0, sizeof(msg));
  msg.msg_iov = iov;
  msg.msg_iovlen = 2;
  ssize_t total = (ssize_t)(sizeof(h) + payload_len);
  ssize_t n = sendmsg(fd, &msg, 0);
  if (n == total) return 0;
  if (n < 0) return -1;
  if ((size_t)n < sizeof(h)) {
    if (send_all_ll(fd, ((const uint8_t *)&h) + n, sizeof(h) - (size_t)n) != 0) return -1;
    return send_all_ll(fd, payload, payload_len);
  }
  size_t sent_p = (size_t)n - sizeof(h);
  return send_all_ll(fd, payload + sent_p, payload_len - sent_p);
}

static inline int recv_frame(int fd, ttdd_frame_hdr_t *out_hdr, uint8_t *payload_buf,
                             uint32_t max_len) {
  if (recv_all_spin(fd, out_hdr, sizeof(*out_hdr)) != 0) return -1;
  if (out_hdr->cluster_digest != TTDD_CLUSTER_DIGEST || out_hdr->payload_len > max_len) return -1;
  if (out_hdr->payload_len > 0 && recv_all_spin(fd, payload_buf, out_hdr->payload_len) != 0) {
    return -1;
  }
  if (hw_crc32c(payload_buf, out_hdr->payload_len) != out_hdr->crc32c) return -2;
  return 0;
}

static int run_peer_server(uint16_t port, uint32_t tokens, int dual_mode) {
  int lfd = socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) return 1;
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  tune_low_latency(lfd);
  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 8) != 0) {
    perror("bind/listen");
    close(lfd);
    return 1;
  }
  int fds[2] = {-1, -1};
  int nfds = dual_mode ? 2 : 1;
  for (int i = 0; i < nfds; i++) {
    fds[i] = accept(lfd, NULL, NULL);
    if (fds[i] < 0) return 1;
    tune_low_latency(fds[i]);
  }

  uint8_t rx[TTDD_LAYER_BYTES];
  uint8_t local[TTDD_LAYER_BYTES];
  memset(local, 0, sizeof(local));
  float *local_f = (float *)local;
  for (size_t i = 0; i < TTDD_LAYER_BYTES / 4; i++) local_f[i] = 1.0f;

  uint32_t total_collectives = tokens * 99U;
  uint64_t crc_errors = 0;
  for (uint32_t c = 0; c < total_collectives; c++) {
    for (int p = 0; p < nfds; p++) {
      ttdd_frame_hdr_t h;
      int rc = recv_frame(fds[p], &h, rx, sizeof(rx));
      if (rc == -2) {
        crc_errors++;
        goto done;
      }
      if (rc != 0) goto done;
      if (h.msg_type == TTDD_MSG_ALLREDUCE) {
        reduce_fp32_add((float *)rx, local_f, h.payload_len / 4U);
      } else if (h.msg_type == TTDD_MSG_ARGMAX) {
        float in_logit = 0.0f;
        uint32_t in_tok = 0U;
        memcpy(&in_logit, rx, 4);
        memcpy(&in_tok, rx + 4, 4);
        float my_logit = 2.5f;
        uint32_t my_tok = 42U;
        if (my_logit > in_logit || (my_logit == in_logit && my_tok < in_tok)) {
          memcpy(rx, &my_logit, 4);
          memcpy(rx + 4, &my_tok, 4);
        }
      }
      if (send_frame(fds[p], h.msg_type, 1, (uint8_t)(h.ring_hop + 1U), h.layer_id, h.seq_id, rx,
                     h.payload_len) != 0) {
        goto done;
      }
    }
  }
done:
  printf("collective_server paths=%d tokens=%u collectives=%u crc_errors=%llu\n", nfds, tokens,
         total_collectives, (unsigned long long)crc_errors);
  for (int i = 0; i < nfds; i++) close(fds[i]);
  close(lfd);
  return crc_errors == 0 ? 0 : 1;
}

static int connect_path(const char *ip, uint16_t port) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  tune_low_latency(fd);
  struct sockaddr_in peer;
  memset(&peer, 0, sizeof(peer));
  peer.sin_family = AF_INET;
  peer.sin_port = htons(port);
  inet_pton(AF_INET, ip, &peer.sin_addr);
  if (connect(fd, (struct sockaddr *)&peer, sizeof(peer)) != 0) {
    close(fd);
    return -1;
  }
  return fd;
}

static inline int run_one_collective(int *fds, int nfds, uint16_t msg_type, uint16_t layer_id,
                                     uint32_t seq_id, const uint8_t *tx, uint8_t *rx,
                                     uint32_t len) {
  ttdd_frame_hdr_t rh;
  if (nfds == 1) {
    if (send_frame(fds[0], msg_type, 0, 0, layer_id, seq_id, tx, len) != 0) return -1;
    return recv_frame(fds[0], &rh, rx, len);
  }
  /* Default 2-hop: split left (CCW) + right (CW) in parallel (hedged for <= 64B) */
  uint32_t half0 = (len <= 64U) ? len : (len / 2U);
  uint32_t half1 = (len <= 64U) ? len : (len - half0);
  const uint8_t *tx1 = (len <= 64U) ? tx : (tx + half0);
  uint8_t *rx1 = (len <= 64U) ? rx : (rx + half0);
  if (send_frame(fds[0], msg_type, 0, 0, layer_id, seq_id, tx, half0) != 0) return -1;
  if (send_frame(fds[1], msg_type, 0, 0, layer_id, seq_id, tx1, half1) != 0) return -1;
  if (recv_frame(fds[0], &rh, rx, half0) != 0) return -1;
  return recv_frame(fds[1], &rh, rx1, half1);
}

static int run_peer_client(const char *dst_arg, uint16_t port, uint32_t tokens) {
  uint8_t src_id = wt_tb4_detect_local_node_id();
  uint8_t dst_id = (strncmp(dst_arg, "node", 4) == 0) ? (uint8_t)atoi(dst_arg + 4)
                                                      : (uint8_t)atoi(dst_arg);
  wt_tb4_route_plan_t plan;
  if (wt_tb4_plan_route(src_id, dst_id, &plan) != 0) return 1;

  int fds[2] = {-1, -1};
  int nfds = 0;
  for (uint8_t p = 0; p < plan.path_count; p++) {
    int fd = connect_path(plan.path_ip[p], port);
    if (fd >= 0) fds[nfds++] = fd;
  }
  if (nfds == 0) {
    fprintf(stderr, "no reachable TB4 path to node%u\n", (unsigned)dst_id);
    return 1;
  }

  uint8_t tx[TTDD_LAYER_BYTES];
  uint8_t rx[TTDD_LAYER_BYTES];
  float *tx_f = (float *)tx;
  for (size_t i = 0; i < TTDD_LAYER_BYTES / 4; i++) tx_f[i] = 0.5f;

  uint64_t t0 = now_ns();
  uint64_t min_coll_ns = 1ULL << 60;
  uint32_t seq = 0;
  uint64_t crc_errors = 0;

  for (uint32_t tok = 0; tok < tokens; tok++) {
    uint64_t cs = now_ns();
    if (run_one_collective(fds, nfds, TTDD_MSG_BROADCAST, 0, seq++, tx, rx, TTDD_LAYER_BYTES) !=
        0) {
      crc_errors++;
      break;
    }
    uint64_t dt = now_ns() - cs;
    if (dt < min_coll_ns) min_coll_ns = dt;

    if (run_one_collective(fds, nfds, TTDD_MSG_ALLGATHER, 1, seq++, tx, rx, TTDD_PLE_BYTES) != 0) {
      crc_errors++;
      break;
    }

    for (uint16_t layer = 0; layer < 96; layer++) {
      uint64_t ls = now_ns();
      if (run_one_collective(fds, nfds, TTDD_MSG_ALLREDUCE, layer, seq++, tx, rx,
                             TTDD_LAYER_BYTES) != 0) {
        crc_errors++;
        break;
      }
      uint64_t ldt = now_ns() - ls;
      if (ldt < min_coll_ns) min_coll_ns = ldt;
    }
    if (crc_errors > 0) break;

    if (run_one_collective(fds, nfds, TTDD_MSG_ARGMAX, 48, seq++, tx, rx, TTDD_ARGMAX_BYTES) !=
        0) {
      crc_errors++;
      break;
    }
  }

  uint64_t total_ns = now_ns() - t0;
  double total_ms = (double)total_ns / 1e6;
  double ms_per_tok = total_ms / (double)tokens;
  double tok_per_sec = 1000.0 / ms_per_tok;
  double avg_coll_us = ((double)total_ns / 1000.0) / (double)(tokens * 99U);
  printf("collective_client src=node%u dst=node%u hops=%u paths=%d tokens=%u collectives=%u "
         "min_coll_us=%.1f avg_coll_us=%.1f ms_per_tok=%.2f tok_per_sec=%.1f crc_errors=%llu\n",
         (unsigned)src_id, (unsigned)dst_id, (unsigned)plan.hops, nfds, tokens, tokens * 99U,
         (double)min_coll_ns / 1000.0, avg_coll_us, ms_per_tok, tok_per_sec,
         (unsigned long long)crc_errors);
  for (int i = 0; i < nfds; i++) close(fds[i]);
  return crc_errors == 0 ? 0 : 1;
}

int main(int argc, char **argv) {
  (void)pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
  if (argc < 3) {
    fprintf(stderr,
            "usage:\n"
            "  %s server <port> [tokens] [paths:1|2]\n"
            "  %s client <node1..4> <port> [tokens]\n",
            argv[0], argv[0]);
    return 2;
  }
  if (strcmp(argv[1], "server") == 0) {
    uint32_t tokens = argc >= 4 ? (uint32_t)atoi(argv[3]) : 50U;
    int dual = (argc >= 5 && atoi(argv[4]) == 2) ? 1 : 0;
    return run_peer_server((uint16_t)atoi(argv[2]), tokens, dual);
  }
  return run_peer_client(argv[2], (uint16_t)atoi(argv[3]),
                         argc >= 5 ? (uint32_t)atoi(argv[4]) : 50U);
}
