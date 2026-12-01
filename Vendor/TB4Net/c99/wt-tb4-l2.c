/* Bare-metal Layer-2 Ethernet (/dev/bpf) micro-benchmark for macOS Thunderbolt 4 ring.
 * Skips IPv4/UDP/TCP completely using EtherType 0x88B5 and 9000-byte jumbo frames.
 */
#include <errno.h>
#include <fcntl.h>
#include <net/bpf.h>
#include <net/ethernet.h>
#include <net/if.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <time.h>
#include <unistd.h>

#if defined(__ARM_FEATURE_CRC32)
#include <arm_acle.h>
#endif

#define L2_ETHERTYPE 0x88B5U
#define L2_HDR_LEN 14U
#define L2_META_LEN 16U
#define L2_PAYLOAD_LEN 8960U
#define L2_FRAME_LEN (L2_HDR_LEN + L2_META_LEN + L2_PAYLOAD_LEN)

#define L2_OP_PING 1U
#define L2_OP_PONG 2U
#define L2_OP_DATA 3U
#define L2_OP_FIN 4U
#define L2_OP_ACK 5U

typedef struct l2_meta {
  uint32_t op;
  uint32_t seq;
  uint32_t len;
  uint32_t crc32c;
} l2_meta_t;

static uint64_t now_ns(void) {
  struct timespec ts;
  clock_gettime(CLOCK_MONOTONIC, &ts);
  return (uint64_t)ts.tv_sec * 1000000000ULL + (uint64_t)ts.tv_nsec;
}

static int parse_mac(const char *s, uint8_t out[6]) {
  unsigned int b[6];
  if (sscanf(s, "%x:%x:%x:%x:%x:%x", &b[0], &b[1], &b[2], &b[3], &b[4], &b[5]) != 6) return -1;
  for (int i = 0; i < 6; i++) out[i] = (uint8_t)b[i];
  return 0;
}

static int open_bpf(const char *ifname, u_int buf_len, u_int *out_blen) {
  int fd = -1;
  char dev[32];
  for (int i = 0; i < 256; i++) {
    snprintf(dev, sizeof(dev), "/dev/bpf%d", i);
    fd = open(dev, O_RDWR);
    if (fd >= 0) break;
  }
  if (fd < 0) {
    perror("open /dev/bpf");
    return -1;
  }
  u_int blen = buf_len;
  (void)ioctl(fd, BIOCSBLEN, &blen);
  struct ifreq ifr;
  memset(&ifr, 0, sizeof(ifr));
  strncpy(ifr.ifr_name, ifname, sizeof(ifr.ifr_name) - 1);
  if (ioctl(fd, BIOCSETIF, &ifr) < 0) {
    perror("BIOCSETIF");
    close(fd);
    return -1;
  }
  u_int one = 1, zero = 0;
  (void)ioctl(fd, BIOCIMMEDIATE, &one);
  (void)ioctl(fd, BIOCSHDRCMPLT, &one);
  (void)ioctl(fd, BIOCSSEESENT, &zero);

  /* Kernel BPF filter: accept only EtherType 0x88B5 */
  struct bpf_insn insns[] = {
      BPF_STMT(BPF_LD + BPF_H + BPF_ABS, 12),
      BPF_JUMP(BPF_JMP + BPF_JEQ + BPF_K, L2_ETHERTYPE, 0, 1),
      BPF_STMT(BPF_RET + BPF_K, 0xFFFF),
      BPF_STMT(BPF_RET + BPF_K, 0),
  };
  struct bpf_program prog = {4, insns};
  if (ioctl(fd, BIOCSETF, &prog) < 0) {
    perror("BIOCSETF");
    close(fd);
    return -1;
  }
  (void)ioctl(fd, BIOCGBLEN, &blen);
  if (out_blen != NULL) *out_blen = blen;
  return fd;
}

static void build_eth(uint8_t *frame, const uint8_t dst[6], const uint8_t src[6]) {
  memcpy(frame, dst, 6);
  memcpy(frame + 6, src, 6);
  frame[12] = (uint8_t)(L2_ETHERTYPE >> 8);
  frame[13] = (uint8_t)(L2_ETHERTYPE & 0xFFU);
}

static int run_server(const char *ifname, const uint8_t my_mac[6], const uint8_t peer_mac[6]) {
  u_int blen = 0;
  int fd = open_bpf(ifname, 4 * 1024 * 1024, &blen);
  if (fd < 0) return 1;
  uint8_t *rbuf = (uint8_t *)malloc(blen);
  uint8_t tx[128];
  build_eth(tx, peer_mac, my_mac);

  uint64_t rx_frames = 0, rx_bytes = 0, t0 = 0;
  for (;;) {
    ssize_t n = read(fd, rbuf, blen);
    if (n <= 0) continue;
    ssize_t off = 0;
    while (off < n) {
      struct bpf_hdr *bh = (struct bpf_hdr *)(rbuf + off);
      const uint8_t *pkt = rbuf + off + bh->bh_hdrlen;
      if (bh->bh_caplen >= L2_HDR_LEN + L2_META_LEN) {
        l2_meta_t m;
        memcpy(&m, pkt + L2_HDR_LEN, sizeof(m));
        if (m.op == L2_OP_PING) {
          m.op = L2_OP_PONG;
          memcpy(tx + L2_HDR_LEN, &m, sizeof(m));
          (void)write(fd, tx, 64);
        } else if (m.op == L2_OP_DATA) {
          if (t0 == 0) t0 = now_ns();
          rx_frames++;
          rx_bytes += m.len;
        } else if (m.op == L2_OP_FIN) {
          uint64_t dt_ns = (t0 > 0) ? (now_ns() - t0) : 1;
          double gbps = ((double)rx_bytes * 8.0) / (double)dt_ns;
          printf("l2_server rx_frames=%llu rx_bytes=%llu elapsed_us=%llu gbps=%.2f\n",
                 (unsigned long long)rx_frames, (unsigned long long)rx_bytes,
                 (unsigned long long)(dt_ns / 1000ULL), gbps);
          fflush(stdout);
          m.op = L2_OP_ACK;
          m.seq = (uint32_t)rx_frames;
          memcpy(tx + L2_HDR_LEN, &m, sizeof(m));
          for (int r = 0; r < 3; r++) (void)write(fd, tx, 64);
          free(rbuf);
          close(fd);
          return 0;
        }
      }
      off += BPF_WORDALIGN(bh->bh_hdrlen + bh->bh_caplen);
    }
  }
}

static int run_client(const char *ifname, const uint8_t my_mac[6], const uint8_t peer_mac[6],
                      uint64_t total_bytes, double pace_gbps) {
  u_int blen = 0;
  int fd = open_bpf(ifname, 1024 * 1024, &blen);
  if (fd < 0) return 1;
  uint8_t *rbuf = (uint8_t *)malloc(blen);
  uint8_t frame[L2_FRAME_LEN];
  memset(frame, 0xA5, sizeof(frame));
  build_eth(frame, peer_mac, my_mac);

  /* Micro-benchmark A: 100x L2 64B ping-pong RTT */
  uint64_t min_ns = 1ULL << 60, sum_ns = 0;
  for (uint32_t i = 0; i < 100; i++) {
    l2_meta_t m = {L2_OP_PING, i, 34, 0};
    memcpy(frame + L2_HDR_LEN, &m, sizeof(m));
    uint64_t ts = now_ns();
    (void)write(fd, frame, 64);
    int got = 0;
    while (!got) {
      ssize_t n = read(fd, rbuf, blen);
      ssize_t off = 0;
      while (off < n) {
        struct bpf_hdr *bh = (struct bpf_hdr *)(rbuf + off);
        const uint8_t *pkt = rbuf + off + bh->bh_hdrlen;
        if (bh->bh_caplen >= L2_HDR_LEN + L2_META_LEN) {
          l2_meta_t rm;
          memcpy(&rm, pkt + L2_HDR_LEN, sizeof(rm));
          if (rm.op == L2_OP_PONG && rm.seq == i) {
            uint64_t rtt = now_ns() - ts;
            if (rtt < min_ns) min_ns = rtt;
            sum_ns += rtt;
            got = 1;
            break;
          }
        }
        off += BPF_WORDALIGN(bh->bh_hdrlen + bh->bh_caplen);
      }
    }
  }
  printf("l2_rtt_64b min_us=%.1f avg_us=%.1f\n", (double)min_ns / 1000.0,
         (double)sum_ns / 100000.0);

  /* Micro-benchmark B: Raw L2 jumbo throughput */
  uint32_t total_frames = (uint32_t)((total_bytes + L2_PAYLOAD_LEN - 1ULL) / L2_PAYLOAD_LEN);
  double bytes_per_ns = (pace_gbps > 0.0) ? (pace_gbps / 8.0) : 0.0;
  uint64_t t0 = now_ns();
  uint64_t sent_bytes = 0;
  for (uint32_t s = 0; s < total_frames; s++) {
    l2_meta_t m = {L2_OP_DATA, s, L2_PAYLOAD_LEN, 0};
    memcpy(frame + L2_HDR_LEN, &m, sizeof(m));
    (void)write(fd, frame, L2_FRAME_LEN);
    sent_bytes += L2_PAYLOAD_LEN;
    if (bytes_per_ns > 0.0 && (s & 15U) == 15U) {
      uint64_t target = t0 + (uint64_t)((double)sent_bytes / bytes_per_ns);
      while (now_ns() < target) {
      }
    }
  }
  uint64_t tx_dt = now_ns() - t0;
  l2_meta_t fin = {L2_OP_FIN, total_frames, 0, 0};
  memcpy(frame + L2_HDR_LEN, &fin, sizeof(fin));
  for (int r = 0; r < 5; r++) {
    (void)write(fd, frame, 64);
    usleep(5000);
  }
  printf("l2_client tx_frames=%u tx_bytes=%llu tx_us=%llu tx_gbps=%.2f\n", total_frames,
         (unsigned long long)sent_bytes, (unsigned long long)(tx_dt / 1000ULL),
         ((double)sent_bytes * 8.0) / (double)tx_dt);
  free(rbuf);
  close(fd);
  return 0;
}

int main(int argc, char **argv) {
  if (argc < 5) {
    fprintf(stderr, "usage: %s server|client <iface> <my_mac> <peer_mac> [bytes] [pace_gbps]\n",
            argv[0]);
    return 2;
  }
  uint8_t my_mac[6], peer_mac[6];
  if (parse_mac(argv[3], my_mac) != 0 || parse_mac(argv[4], peer_mac) != 0) return 2;
  if (strcmp(argv[1], "server") == 0) return run_server(argv[2], my_mac, peer_mac);
  uint64_t bytes = (argc >= 6) ? strtoull(argv[5], NULL, 10) : (1024ULL * 1024ULL * 1024ULL);
  double pace = (argc >= 7) ? atof(argv[6]) : 0.0;
  return run_client(argv[2], my_mac, peer_mac, bytes, pace);
}
