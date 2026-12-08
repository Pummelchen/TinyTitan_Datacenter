#define _POSIX_C_SOURCE 200809L

#include <CommonCrypto/CommonDigest.h>
#include <errno.h>
#include <fcntl.h>
#include <inttypes.h>
#include <stdbool.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "TB4NetMessageChannel.h"

#define TB4NET_PORT 44550
#define TB4NET_WIRE_CHUNK_SIZE 8832
#define TB4NET_FEC_K 16
#define TB4NET_TIMEOUT_MS 30000
#define TB4NET_MAX_QUEUED_MESSAGES 32
#define TB4NET_MAX_MESSAGE_BYTES 131072

static const char *const next_local[] = {
    "10.44.12.1", "10.44.23.1", "10.44.34.1", "10.44.41.2",
};

static const char *const next_peer[] = {
    "10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1",
};

typedef struct probe_config {
  bool sender;
  bool reverse;
  unsigned int link;
  const char *file_path;
  uint64_t bytes;
  uint32_t chunk;
} probe_config_t;

static void print_usage(void) {
  fprintf(stderr,
          "usage: tb4net-saturation sender|receiver --link <0..3> [--reverse] "
          "--file <path> --bytes <positive> --chunk <positive>\n");
}

static int parse_uint64(const char *text, uint64_t minimum, uint64_t maximum,
                        uint64_t *out_value) {
  const unsigned char *cursor;
  char *end = NULL;
  uintmax_t value;

  if (text == NULL || text[0] == '\0') {
    return -1;
  }
  for (cursor = (const unsigned char *)text; *cursor != '\0'; ++cursor) {
    if (*cursor < (unsigned char)'0' || *cursor > (unsigned char)'9') {
      return -1;
    }
  }

  errno = 0;
  value = strtoumax(text, &end, 10);
  if (errno != 0 || end == text || end == NULL || *end != '\0' ||
      value < (uintmax_t)minimum || value > (uintmax_t)maximum) {
    return -1;
  }
  *out_value = (uint64_t)value;
  return 0;
}

static int parse_arguments(int argc, char **argv, probe_config_t *config) {
  bool have_link = false;
  bool have_bytes = false;
  bool have_chunk = false;
  int index;

  memset(config, 0, sizeof(*config));
  if (argc < 2) {
    return -1;
  }
  if (strcmp(argv[1], "sender") == 0) {
    config->sender = true;
  } else if (strcmp(argv[1], "receiver") == 0) {
    config->sender = false;
  } else {
    return -1;
  }

  for (index = 2; index < argc; ++index) {
    uint64_t value;

    if (strcmp(argv[index], "--reverse") == 0) {
      if (config->reverse) {
        return -1;
      }
      config->reverse = true;
      continue;
    }
    if (index + 1 >= argc) {
      return -1;
    }
    if (strcmp(argv[index], "--link") == 0) {
      if (have_link || parse_uint64(argv[index + 1], 0, 3, &value) != 0) {
        return -1;
      }
      config->link = (unsigned int)value;
      have_link = true;
    } else if (strcmp(argv[index], "--file") == 0) {
      if (config->file_path != NULL || argv[index + 1][0] == '\0') {
        return -1;
      }
      config->file_path = argv[index + 1];
    } else if (strcmp(argv[index], "--bytes") == 0) {
      if (have_bytes ||
          parse_uint64(argv[index + 1], 1, (uint64_t)INT64_MAX, &value) != 0) {
        return -1;
      }
      config->bytes = value;
      have_bytes = true;
    } else if (strcmp(argv[index], "--chunk") == 0) {
      if (have_chunk ||
          parse_uint64(argv[index + 1], 1, TB4NET_MAX_MESSAGE_BYTES, &value) != 0) {
        return -1;
      }
      config->chunk = (uint32_t)value;
      have_chunk = true;
    } else {
      return -1;
    }
    ++index;
  }

  if (!have_link || config->file_path == NULL || !have_bytes || !have_chunk) {
    return -1;
  }
  return 0;
}

static int pread_fully(int fd, uint8_t *buffer, size_t length, off_t offset) {
  size_t completed = 0;

  while (completed < length) {
    ssize_t result = pread(fd, buffer + completed, length - completed,
                           offset + (off_t)completed);
    if (result < 0) {
      if (errno == EINTR) {
        continue;
      }
      return -1;
    }
    if (result == 0) {
      errno = EIO;
      return -1;
    }
    completed += (size_t)result;
  }
  return 0;
}

static int write_fully(int fd, const uint8_t *buffer, size_t length) {
  size_t completed = 0;

  while (completed < length) {
    ssize_t result = write(fd, buffer + completed, length - completed);
    if (result < 0) {
      if (errno == EINTR) {
        continue;
      }
      return -1;
    }
    if (result == 0) {
      errno = EIO;
      return -1;
    }
    completed += (size_t)result;
  }
  return 0;
}

static double elapsed_seconds(const struct timespec *start,
                              const struct timespec *end) {
  time_t seconds = end->tv_sec - start->tv_sec;
  long nanoseconds = end->tv_nsec - start->tv_nsec;

  if (nanoseconds < 0) {
    --seconds;
    nanoseconds += 1000000000L;
  }
  return (double)seconds + (double)nanoseconds / 1000000000.0;
}

static void digest_hex(const unsigned char *digest, char *hex) {
  static const char digits[] = "0123456789abcdef";
  size_t index;

  for (index = 0; index < CC_SHA256_DIGEST_LENGTH; ++index) {
    hex[index * 2] = digits[digest[index] >> 4];
    hex[index * 2 + 1] = digits[digest[index] & 0x0f];
  }
  hex[CC_SHA256_DIGEST_LENGTH * 2] = '\0';
}

static int run_probe(const probe_config_t *config) {
  const char *local_host;
  const char *peer_host;
  const char *role = config->sender ? "sender" : "receiver";
  const char *direction = config->reverse ? "reverse" : "forward";
  const size_t chunk = (size_t)config->chunk;
  wt_tb4_message_channel_t *channel = NULL;
  wt_tb4_message_channel_stats_t stats;
  CC_SHA256_CTX hash;
  struct timespec start;
  struct timespec end;
  unsigned char digest[CC_SHA256_DIGEST_LENGTH];
  char hex[CC_SHA256_DIGEST_LENGTH * 2 + 1];
  uint8_t *buffer = NULL;
  uint64_t remaining = config->bytes;
  uint64_t chunks = 0;
  uint64_t offset = 0;
  uint32_t transfer_id = 1;
  double elapsed = 0.0;
  int fd = -1;
  int success = 0;
  int32_t result;

  memset(&stats, 0, sizeof(stats));
  if ((config->sender && !config->reverse) ||
      (!config->sender && config->reverse)) {
    local_host = next_local[config->link];
    peer_host = next_peer[config->link];
  } else {
    local_host = next_peer[config->link];
    peer_host = next_local[config->link];
  }

  if (config->sender) {
    fd = open(config->file_path, O_RDONLY);
  } else {
    fd = open(config->file_path, O_WRONLY | O_CREAT | O_TRUNC, 0666);
  }
  if (fd < 0) {
    fprintf(stderr, "cannot open %s: %s\n", config->file_path, strerror(errno));
    goto cleanup;
  }

  buffer = (uint8_t *)malloc(chunk);
  if (buffer == NULL) {
    fprintf(stderr, "cannot allocate %zu-byte chunk buffer\n", chunk);
    goto cleanup;
  }

  result = wt_tb4_message_channel_open(
      local_host, TB4NET_PORT, peer_host, TB4NET_PORT, TB4NET_WIRE_CHUNK_SIZE,
      TB4NET_FEC_K, TB4NET_TIMEOUT_MS, config->chunk,
      TB4NET_MAX_QUEUED_MESSAGES, &channel);
  if (result != 0) {
    fprintf(stderr, "channel open failed with error %" PRId32 "\n", result);
    goto cleanup;
  }
  if (!config->sender) {
    fprintf(stderr, "TB4NET-SATURATION role=receiver link=%u direction=%s status=ready\n",
            config->link, direction);
  }

  if (CC_SHA256_Init(&hash) != 1) {
    fprintf(stderr, "SHA256 initialization failed\n");
    goto cleanup;
  }
  if (clock_gettime(CLOCK_MONOTONIC, &start) != 0) {
    fprintf(stderr, "cannot read monotonic clock: %s\n", strerror(errno));
    goto cleanup;
  }

  while (remaining != 0) {
    const size_t expected = (size_t)(remaining < (uint64_t)chunk
                                         ? remaining
                                         : (uint64_t)chunk);

    if (config->sender) {
      if (pread_fully(fd, buffer, expected, (off_t)offset) != 0) {
        fprintf(stderr, "cannot read complete chunk at offset %" PRIu64 ": %s\n",
                offset, strerror(errno));
        goto cleanup;
      }
      if (CC_SHA256_Update(&hash, buffer, (CC_LONG)expected) != 1) {
        fprintf(stderr, "SHA256 update failed\n");
        goto cleanup;
      }
      result = wt_tb4_message_channel_send(channel, transfer_id, buffer, expected);
      if (result != 0) {
        fprintf(stderr, "channel send failed for transfer %" PRIu32
                        " with error %" PRId32 "\n",
                transfer_id, result);
        goto cleanup;
      }
      transfer_id = transfer_id == UINT32_MAX ? 1 : transfer_id + 1;
    } else {
      size_t received = 0;

      result = wt_tb4_message_channel_recv(channel, buffer, chunk, &received);
      if (result != 0) {
        fprintf(stderr, "channel receive failed with error %" PRId32 "\n", result);
        goto cleanup;
      }
      if (received != expected) {
        fprintf(stderr, "unexpected chunk length: got %zu, expected %zu\n",
                received, expected);
        goto cleanup;
      }
      if (CC_SHA256_Update(&hash, buffer, (CC_LONG)received) != 1) {
        fprintf(stderr, "SHA256 update failed\n");
        goto cleanup;
      }
      if (write_fully(fd, buffer, received) != 0) {
        fprintf(stderr, "cannot write complete chunk at offset %" PRIu64 ": %s\n",
                offset, strerror(errno));
        goto cleanup;
      }
    }

    remaining -= (uint64_t)expected;
    offset += (uint64_t)expected;
    ++chunks;
  }

  if (clock_gettime(CLOCK_MONOTONIC, &end) != 0) {
    fprintf(stderr, "cannot read monotonic clock: %s\n", strerror(errno));
    goto cleanup;
  }
  elapsed = elapsed_seconds(&start, &end);

  result = wt_tb4_message_channel_get_stats(channel, &stats);
  if (result != 0) {
    fprintf(stderr, "cannot get channel statistics: error %" PRId32 "\n", result);
    goto cleanup;
  }
  if (CC_SHA256_Final(digest, &hash) != 1) {
    fprintf(stderr, "SHA256 finalization failed\n");
    goto cleanup;
  }
  digest_hex(digest, hex);
  success = 1;

cleanup:
  if (channel != NULL) {
    wt_tb4_message_channel_close(channel);
    wt_tb4_message_channel_destroy(channel);
  }
  if (fd >= 0 && close(fd) != 0) {
    if (success) {
      fprintf(stderr, "cannot close %s: %s\n", config->file_path, strerror(errno));
    }
    success = 0;
  }
  free(buffer);

  if (success) {
    if (printf("role=%s link=%u direction=%s bytes=%" PRIu64
               " chunks=%" PRIu64 " elapsed=%.6f sha256=%s sent=%" PRIu64
               " received=%" PRIu64 " retransmits=%" PRIu64 " fec=%" PRIu64
               " malformed=%" PRIu64 " wrong_transfer=%" PRIu64
               " window_credits=%" PRIu64 "\n",
               role, config->link, direction, config->bytes, chunks, elapsed, hex,
               stats.messages_sent, stats.messages_received, stats.retransmits,
               stats.fec_recovered, stats.malformed_packets,
               stats.wrong_transfer_packets, stats.window_credits) < 0 ||
        fflush(stdout) == EOF) {
      fprintf(stderr, "cannot write result: %s\n", strerror(errno));
      success = 0;
    }
  }
  return success ? 0 : -1;
}

int main(int argc, char **argv) {
  probe_config_t config;

  if (parse_arguments(argc, argv, &config) != 0) {
    print_usage();
    return 2;
  }
  return run_probe(&config) == 0 ? 0 : 1;
}
