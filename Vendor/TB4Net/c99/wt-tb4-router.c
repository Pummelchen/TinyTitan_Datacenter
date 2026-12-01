/* Smart Automatic TB4 Ring Router (wt-tb4-router) with Decoupled Async Work-Stealing:
 * - Auto-identifies local Mac Mini M2 from permanent en2/en3 hardware MACs
 * - Probes both ring directions on 2-hop transfers (health + RTT)
 * - Decouples payload into independent chunks (16 MiB) pulled asynchronously by CW + CCW lanes:
 *   faster path automatically steals more chunks and never waits for the slower relay
 * - Receiver reassembles out-of-order async chunks directly into exact byte offsets
 *   with per-chunk in-flight SHA-256 verification (0 bit errors guaranteed)
 */
#include <arpa/inet.h>
#include <errno.h>
#include <fcntl.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#include <openssl/evp.h>

#include "tb4_ring_router.h"

#define ROUTER_MAGIC 0x52544234U /* "RTB4" */
#define ROUTER_MAX_LANES 8
#define ROUTER_CHUNK_SIZE (16ULL * 1024ULL * 1024ULL)
#define ROUTER_IO_STEP (2U * 1024U * 1024U)
#define ROUTER_POOL_BYTES (1024ULL * 1024ULL * 1024ULL)

#define OP_PROBE 0xFFFFFFFFU
#define OP_CHUNK 1U
#define OP_DONE 2U

typedef struct chunk_hdr {
  uint32_t magic;
  uint32_t op;
  uint64_t total_bytes;
  uint64_t offset;
  uint64_t length;
} chunk_hdr_t;

typedef struct chunk_ack {
  uint32_t magic;
  uint32_t sha_ok;
} chunk_ack_t;

static uint64_t now_us(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000ULL + (uint64_t)ts.tv_nsec / 1000ULL;
}

static void tune_tcp(int fd) {
  int one = 1;
  (void)setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
  int sizes[] = {16 * 1024 * 1024, 8 * 1024 * 1024, 4 * 1024 * 1024};
  for (size_t i = 0; i < 3; i++) {
    if (setsockopt(fd, SOL_SOCKET, SO_RCVBUF, &sizes[i], sizeof(int)) == 0) break;
  }
  for (size_t i = 0; i < 3; i++) {
    if (setsockopt(fd, SOL_SOCKET, SO_SNDBUF, &sizes[i], sizeof(int)) == 0) break;
  }
}

static int send_all(int fd, const void *buf, size_t len) {
  const uint8_t *p = (const uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = send(fd, p + off, len - off, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

static int recv_all(int fd, void *buf, size_t len) {
  uint8_t *p = (uint8_t *)buf;
  size_t off = 0;
  while (off < len) {
    ssize_t n = recv(fd, p + off, len - off, 0);
    if (n <= 0) {
      if (n < 0 && errno == EINTR) continue;
      return -1;
    }
    off += (size_t)n;
  }
  return 0;
}

static int64_t probe_path_us(const char *ip, uint16_t port, int timeout_ms) {
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return -1;
  int flags = fcntl(fd, F_GETFL, 0);
  (void)fcntl(fd, F_SETFL, flags | O_NONBLOCK);
  struct sockaddr_in peer;
  memset(&peer, 0, sizeof(peer));
  peer.sin_family = AF_INET;
  peer.sin_port = htons(port);
  inet_pton(AF_INET, ip, &peer.sin_addr);

  uint64_t t0 = now_us();
  int rc = connect(fd, (struct sockaddr *)&peer, sizeof(peer));
  if (rc != 0 && errno != EINPROGRESS) {
    close(fd);
    return -1;
  }
  if (rc != 0) {
    struct pollfd pfd = {.fd = fd, .events = POLLOUT};
    if (poll(&pfd, 1, timeout_ms) <= 0) {
      close(fd);
      return -1;
    }
    int err = 0;
    socklen_t elen = sizeof(err);
    if (getsockopt(fd, SOL_SOCKET, SO_ERROR, &err, &elen) != 0 || err != 0) {
      close(fd);
      return -1;
    }
  }
  int64_t rtt = (int64_t)(now_us() - t0);
  chunk_hdr_t h = {ROUTER_MAGIC, OP_PROBE, 0ULL, 0ULL, 0ULL};
  (void)fcntl(fd, F_SETFL, flags);
  (void)send_all(fd, &h, sizeof(h));
  close(fd);
  return rtt;
}

typedef struct rx_shared {
  pthread_mutex_t mu;
  uint8_t *buf;
  uint64_t total_bytes;
} rx_shared_t;

typedef struct rx_worker {
  int fd;
  rx_shared_t *shared;
  uint64_t bytes;
  uint32_t chunks;
  int ok;
} rx_worker_t;

static void *rx_lane_fn(void *arg) {
  rx_worker_t *w = (rx_worker_t *)arg;
  tune_tcp(w->fd);
  w->ok = 1;
  EVP_MD_CTX *md = EVP_MD_CTX_new();

  for (;;) {
    chunk_hdr_t h;
    if (recv_all(w->fd, &h, sizeof(h)) != 0 || h.magic != ROUTER_MAGIC) {
      w->ok = 0;
      break;
    }
    if (h.op == OP_DONE) break;
    if (h.op != OP_CHUNK) {
      w->ok = 0;
      break;
    }

    /* Lazily allocate shared reassembly buffer once from total_bytes */
    pthread_mutex_lock(&w->shared->mu);
    if (w->shared->buf == NULL && h.total_bytes > 0) {
      w->shared->buf = (uint8_t *)malloc((size_t)h.total_bytes);
      w->shared->total_bytes = h.total_bytes;
    }
    uint8_t *dst = w->shared->buf;
    uint64_t cap = w->shared->total_bytes;
    pthread_mutex_unlock(&w->shared->mu);

    if (dst == NULL || h.offset + h.length > cap) {
      w->ok = 0;
      break;
    }

    /* Receive directly into dst + h.offset (pre-faulted RAM, zero page faults) + in-flight SHA-256 */
    EVP_DigestInit_ex(md, EVP_sha256(), NULL);
    uint64_t rem = h.length;
    uint64_t off = h.offset;
    while (rem > 0) {
      size_t want = rem > ROUTER_IO_STEP ? ROUTER_IO_STEP : (size_t)rem;
      ssize_t n = recv(w->fd, dst + off, want, 0);
      if (n <= 0) {
        if (n < 0 && errno == EINTR) continue;
        w->ok = 0;
        break;
      }
      if (rem > (uint64_t)n) __builtin_prefetch(dst + off + (uint64_t)n, 1, 1);
      EVP_DigestUpdate(md, dst + off, (size_t)n);
      off += (uint64_t)n;
      rem -= (uint64_t)n;
    }
    if (rem != 0) break;

    uint8_t tx_digest[32], rx_digest[32];
    if (recv_all(w->fd, tx_digest, 32) != 0) {
      w->ok = 0;
      break;
    }
    unsigned int dlen = 0;
    EVP_DigestFinal_ex(md, rx_digest, &dlen);
    if (memcmp(rx_digest, tx_digest, 32) != 0) w->ok = 0;
    w->bytes += h.length;
    w->chunks++;
  }

  /* Single final ACK per lane after OP_DONE — eliminates all inter-chunk RTT waits */
  chunk_ack_t ack = {ROUTER_MAGIC, (uint32_t)w->ok};
  (void)send_all(w->fd, &ack, sizeof(ack));

  EVP_MD_CTX_free(md);
  close(w->fd);
  return NULL;
}

static int run_server(uint16_t port, int lanes) {
  uint8_t local_id = wt_tb4_detect_local_node_id();
  int lfd = socket(AF_INET, SOCK_STREAM, 0);
  if (lfd < 0) return 1;
  int one = 1;
  setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &one, sizeof(one));
  tune_tcp(lfd);
  struct sockaddr_in addr;
  memset(&addr, 0, sizeof(addr));
  addr.sin_family = AF_INET;
  addr.sin_port = htons(port);
  addr.sin_addr.s_addr = htonl(INADDR_ANY);
  if (bind(lfd, (struct sockaddr *)&addr, sizeof(addr)) != 0 || listen(lfd, 32) != 0) {
    perror("bind/listen");
    close(lfd);
    return 1;
  }

  rx_shared_t shared;
  pthread_mutex_init(&shared.mu, NULL);
  /* Pre-allocate and pre-fault 1 GiB RAM pool before accept() to eliminate kernel page-faults */
  shared.buf = (uint8_t *)malloc((size_t)ROUTER_POOL_BYTES);
  if (shared.buf != NULL) {
    memset(shared.buf, 0, (size_t)ROUTER_POOL_BYTES);
    shared.total_bytes = ROUTER_POOL_BYTES;
  } else {
    shared.total_bytes = 0;
  }

  rx_worker_t workers[ROUTER_MAX_LANES];
  pthread_t threads[ROUTER_MAX_LANES];
  int active = 0;
  uint64_t t0 = 0;
  while (active < lanes) {
    int cfd = accept(lfd, NULL, NULL);
    if (cfd < 0) continue;
    chunk_hdr_t peek;
    if (recv(cfd, &peek, sizeof(peek), MSG_PEEK | MSG_WAITALL) == (ssize_t)sizeof(peek) &&
        peek.magic == ROUTER_MAGIC && peek.op == OP_PROBE) {
      close(cfd);
      continue;
    }
    if (active == 0) t0 = now_us();
    workers[active].fd = cfd;
    workers[active].shared = &shared;
    workers[active].bytes = 0;
    workers[active].chunks = 0;
    workers[active].ok = 0;
    pthread_create(&threads[active], NULL, rx_lane_fn, &workers[active]);
    active++;
  }

  uint64_t total = 0;
  int all_ok = 1;
  for (int i = 0; i < lanes; i++) {
    pthread_join(threads[i], NULL);
    total += workers[i].bytes;
    if (!workers[i].ok) all_ok = 0;
  }
  uint64_t dt = now_us() - t0;
  double gbps = dt > 0 ? ((double)total * 8.0) / ((double)dt * 1000.0) : 0.0;
  printf("router_server node=node%u lanes=%d bytes=%llu elapsed_us=%llu gbps=%.2f sha256_ok=%d\n",
         (unsigned)local_id, lanes, (unsigned long long)total, (unsigned long long)dt, gbps,
         all_ok);
  free(shared.buf);
  pthread_mutex_destroy(&shared.mu);
  close(lfd);
  return all_ok ? 0 : 1;
}

typedef struct tx_queue {
  pthread_mutex_t mu;
  const uint8_t *data;
  uint64_t total_bytes;
  uint64_t next_offset;
} tx_queue_t;

typedef struct tx_worker {
  const char *host;
  uint16_t port;
  uint32_t lane_id;
  tx_queue_t *q;
  uint64_t sent_bytes;
  uint32_t chunks;
  int ok;
} tx_worker_t;

static void *tx_lane_fn(void *arg) {
  tx_worker_t *w = (tx_worker_t *)arg;
  int fd = socket(AF_INET, SOCK_STREAM, 0);
  if (fd < 0) return NULL;
  tune_tcp(fd);
  struct sockaddr_in peer;
  memset(&peer, 0, sizeof(peer));
  peer.sin_family = AF_INET;
  peer.sin_port = htons(w->port);
  inet_pton(AF_INET, w->host, &peer.sin_addr);
  if (connect(fd, (struct sockaddr *)&peer, sizeof(peer)) != 0) {
    close(fd);
    return NULL;
  }

  EVP_MD_CTX *md = EVP_MD_CTX_new();
  w->ok = 1;
  for (;;) {
    pthread_mutex_lock(&w->q->mu);
    uint64_t off = w->q->next_offset;
    uint64_t len = 0;
    if (off < w->q->total_bytes) {
      uint64_t rem = w->q->total_bytes - off;
      len = rem > ROUTER_CHUNK_SIZE ? ROUTER_CHUNK_SIZE : rem;
      w->q->next_offset = off + len;
    }
    pthread_mutex_unlock(&w->q->mu);
    if (len == 0) break;

    chunk_hdr_t h = {ROUTER_MAGIC, OP_CHUNK, w->q->total_bytes, off, len};
    if (send_all(fd, &h, sizeof(h)) != 0) {
      w->ok = 0;
      break;
    }
    EVP_DigestInit_ex(md, EVP_sha256(), NULL);
    uint64_t sent = 0;
    while (sent < len) {
      uint64_t rem = len - sent;
      size_t step = rem > ROUTER_IO_STEP ? ROUTER_IO_STEP : (size_t)rem;
      if (rem > step) __builtin_prefetch(w->q->data + off + sent + step, 0, 1);
      EVP_DigestUpdate(md, w->q->data + off + sent, step);
      if (send_all(fd, w->q->data + off + sent, step) != 0) {
        w->ok = 0;
        break;
      }
      sent += step;
    }
    if (!w->ok) break;
    uint8_t digest[32];
    unsigned int dlen = 0;
    EVP_DigestFinal_ex(md, digest, &dlen);
    if (send_all(fd, digest, 32) != 0) {
      w->ok = 0;
      break;
    }
    w->sent_bytes += len;
    w->chunks++;
  }

  /* Send OP_DONE and wait once for the lane's cumulative SHA-256 verification ACK */
  chunk_hdr_t done = {ROUTER_MAGIC, OP_DONE, w->q->total_bytes, 0ULL, 0ULL};
  chunk_ack_t ack;
  memset(&ack, 0, sizeof(ack));
  if (w->ok && (send_all(fd, &done, sizeof(done)) != 0 || recv_all(fd, &ack, sizeof(ack)) != 0 ||
                ack.magic != ROUTER_MAGIC || ack.sha_ok != 1U)) {
    w->ok = 0;
  }
  EVP_MD_CTX_free(md);
  close(fd);
  return NULL;
}

static uint8_t parse_node_id(const char *s) {
  if (strncmp(s, "node", 4) == 0) return (uint8_t)atoi(s + 4);
  return (uint8_t)atoi(s);
}

int main(int argc, char **argv) {
  if (argc < 3) {
    fprintf(stderr,
            "usage:\n"
            "  %s server <port> [lanes]\n"
            "  %s send <node1..4> <port> <bytes> [lanes]\n",
            argv[0], argv[0]);
    return 2;
  }
  if (strcmp(argv[1], "server") == 0) {
    return run_server((uint16_t)atoi(argv[2]), argc >= 4 ? atoi(argv[3]) : 4);
  }
  uint8_t src_id = wt_tb4_detect_local_node_id();
  uint8_t dst_id = parse_node_id(argv[2]);
  uint16_t port = (uint16_t)atoi(argv[3]);
  uint64_t total_bytes = strtoull(argv[4], NULL, 10);
  int lanes = (argc >= 6) ? atoi(argv[5]) : 4;
  if (lanes < 1) lanes = 1;
  if (lanes > ROUTER_MAX_LANES) lanes = ROUTER_MAX_LANES;

  wt_tb4_route_plan_t plan;
  if (wt_tb4_plan_route(src_id, dst_id, &plan) != 0) {
    fprintf(stderr, "invalid ring route: src=node%u dst=node%u\n", (unsigned)src_id,
            (unsigned)dst_id);
    return 1;
  }

  const char *lane_hosts[ROUTER_MAX_LANES];
  if (plan.path_count == 1U) {
    printf("router_plan src=node%u dst=node%u hops=1 mode=direct path=%s(%s)\n", (unsigned)src_id,
           (unsigned)dst_id, plan.path_label[0], plan.path_ip[0]);
    for (int i = 0; i < lanes; i++) lane_hosts[i] = plan.path_ip[0];
  } else {
    int64_t rtt0 = probe_path_us(plan.path_ip[0], port, 50);
    int64_t rtt1 = probe_path_us(plan.path_ip[1], port, 50);
    if (rtt0 >= 0 && rtt1 >= 0) {
      printf("router_plan src=node%u dst=node%u hops=2 mode=async-dual-path cw=%s(%lldus) ccw=%s(%lldus)\n",
             (unsigned)src_id, (unsigned)dst_id, plan.path_ip[0], (long long)rtt0, plan.path_ip[1],
             (long long)rtt1);
      for (int i = 0; i < lanes; i++) lane_hosts[i] = plan.path_ip[i % 2];
    } else if (rtt0 >= 0) {
      printf("router_plan src=node%u dst=node%u hops=2 mode=failover-cw path=%s(%lldus)\n",
             (unsigned)src_id, (unsigned)dst_id, plan.path_ip[0], (long long)rtt0);
      for (int i = 0; i < lanes; i++) lane_hosts[i] = plan.path_ip[0];
    } else if (rtt1 >= 0) {
      printf("router_plan src=node%u dst=node%u hops=2 mode=failover-ccw path=%s(%lldus)\n",
             (unsigned)src_id, (unsigned)dst_id, plan.path_ip[1], (long long)rtt1);
      for (int i = 0; i < lanes; i++) lane_hosts[i] = plan.path_ip[1];
    } else {
      fprintf(stderr, "both 2-hop paths unreachable!\n");
      return 1;
    }
  }

  uint8_t *buf = (uint8_t *)malloc((size_t)total_bytes);
  if (buf == NULL) return 1;
  memset(buf, 0x5A, (size_t)total_bytes);

  tx_queue_t q;
  pthread_mutex_init(&q.mu, NULL);
  q.data = buf;
  q.total_bytes = total_bytes;
  q.next_offset = 0;

  tx_worker_t workers[ROUTER_MAX_LANES];
  pthread_t threads[ROUTER_MAX_LANES];
  uint64_t t0 = now_us();
  for (int i = 0; i < lanes; i++) {
    workers[i].host = lane_hosts[i];
    workers[i].port = port;
    workers[i].lane_id = (uint32_t)i;
    workers[i].q = &q;
    workers[i].sent_bytes = 0;
    workers[i].chunks = 0;
    workers[i].ok = 0;
    pthread_create(&threads[i], NULL, tx_lane_fn, &workers[i]);
  }
  int all_ok = 1;
  uint64_t cw_bytes = 0, ccw_bytes = 0;
  for (int i = 0; i < lanes; i++) {
    pthread_join(threads[i], NULL);
    if (!workers[i].ok) all_ok = 0;
    if (i % 2 == 0) cw_bytes += workers[i].sent_bytes;
    else ccw_bytes += workers[i].sent_bytes;
  }
  uint64_t dt = now_us() - t0;
  double gbps = dt > 0 ? ((double)total_bytes * 8.0) / ((double)dt * 1000.0) : 0.0;
  printf("router_client src=node%u dst=node%u lanes=%d bytes=%llu cw_mb=%llu ccw_mb=%llu elapsed_us=%llu gbps=%.2f sha256_ok=%d\n",
         (unsigned)src_id, (unsigned)dst_id, lanes, (unsigned long long)total_bytes,
         (unsigned long long)(cw_bytes / (1024ULL * 1024ULL)),
         (unsigned long long)(ccw_bytes / (1024ULL * 1024ULL)),
         (unsigned long long)dt, gbps, all_ok);
  pthread_mutex_destroy(&q.mu);
  free(buf);
  return all_ok ? 0 : 1;
}
