#include <errno.h>
#include <limits.h>
#include <poll.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

#include "TB4NetMessageChannel.h"

#define PROBE_HEADER_BYTES 32U
#define PROBE_MAX_PAYLOAD_BYTES 16384U
#define PROBE_PORT 44550U

typedef struct {
  int rank;
  uint32_t timeout_ms;
  uint32_t queue_capacity;
  uint32_t next_transfer_id;
  uint32_t previous_transfer_id;
  const char *selected_stage;
  int start_stdin;
  int single_link;
  wt_tb4_message_channel_t *next;
  wt_tb4_message_channel_t *previous;
  uint8_t send_header[PROBE_HEADER_BYTES];
  uint8_t send_payload[PROBE_MAX_PAYLOAD_BYTES];
  uint8_t receive_header[PROBE_HEADER_BYTES];
  uint8_t receive_payload[PROBE_MAX_PAYLOAD_BYTES];
} probe_context_t;

static const char *next_local[4] = {"10.44.12.1", "10.44.23.1", "10.44.34.1", "10.44.41.2"};
static const char *next_peer[4] = {"10.44.12.2", "10.44.23.2", "10.44.34.2", "10.44.41.1"};
static const char *previous_local[4] = {"10.44.41.1", "10.44.12.2", "10.44.23.2", "10.44.34.2"};
static const char *previous_peer[4] = {"10.44.41.2", "10.44.12.1", "10.44.23.1", "10.44.34.1"};

static uint64_t now_us(void) {
  struct timespec value;
  clock_gettime(CLOCK_MONOTONIC, &value);
  return (uint64_t)value.tv_sec * 1000000ULL + (uint64_t)value.tv_nsec / 1000ULL;
}

static int selected_stage_is_valid(const char *stage) {
  if (stage == NULL) return 1;
  const char *names[] = {"inline-next",         "inline-previous", "multiframe-next",
                         "multiframe-previous", "duplex-inline",   "inline-burst",
                         "late-inline-peer"};
  for (size_t index = 0; index < sizeof(names) / sizeof(names[0]); index++) {
    if (strcmp(stage, names[index]) == 0) return 1;
  }
  return 0;
}

static int parse_long_argument(const char *text, long maximum, long *result) {
  if (text == NULL || text[0] == '\0' || text[0] == '-') return 0;
  char *end = NULL;
  errno = 0;
  long value = strtol(text, &end, 10);
  if (errno != 0 || end == text || *end != '\0' || value < 0 || value > maximum) return 0;
  *result = value;
  return 1;
}

static void print_usage(const char *executable) {
  fprintf(stderr,
          "usage: %s --rank <0..3> [--timeout milliseconds] [--queue-capacity messages] [--stage "
          "name] [--single-link] [--start-stdin]\n"
          "stages: inline-next inline-previous multiframe-next multiframe-previous duplex-inline\n"
          "single-link stages: inline-next multiframe-next inline-burst late-inline-peer\n",
          executable);
}

static void fill_bytes(uint8_t *bytes, size_t length, int rank, int stage) {
  for (size_t index = 0; index < length; index++) {
    bytes[index] = (uint8_t)(index * 17U + (uint32_t)rank * 29U + (uint32_t)stage * 31U);
  }
}

static int bytes_match(const uint8_t *actual, size_t length, int rank, int stage) {
  for (size_t index = 0; index < length; index++) {
    uint8_t expected = (uint8_t)(index * 17U + (uint32_t)rank * 29U + (uint32_t)stage * 31U);
    if (actual[index] != expected) {
      fprintf(stderr, "payload mismatch index=%zu expected=%u actual=%u\n", index,
              (unsigned int)expected, (unsigned int)actual[index]);
      return 0;
    }
  }
  return 1;
}

static void print_stats(int rank, const char *stage, const char *channel_name,
                        wt_tb4_message_channel_t *channel) {
  wt_tb4_message_channel_stats_t stats;
  memset(&stats, 0, sizeof(stats));
  if (wt_tb4_message_channel_get_stats(channel, &stats) == 0) {
    printf(
        "TTDD-PROBE rank=%d stage=%s channel=%s sent=%llu received=%llu retransmits=%llu fec=%llu "
        "malformed=%llu wrong_transfer=%llu window_credits=%llu\n",
        rank, stage, channel_name, (unsigned long long)stats.messages_sent,
        (unsigned long long)stats.messages_received, (unsigned long long)stats.retransmits,
        (unsigned long long)stats.fec_recovered, (unsigned long long)stats.malformed_packets,
        (unsigned long long)stats.wrong_transfer_packets, (unsigned long long)stats.window_credits);
  }
}

static int run_stage(probe_context_t *context, const char *name, int stage, int reverse,
                     size_t payload_bytes) {
  wt_tb4_message_channel_t *sender = reverse ? context->previous : context->next;
  wt_tb4_message_channel_t *receiver = reverse ? context->next : context->previous;
  uint32_t *next_transfer_id =
      reverse ? &context->previous_transfer_id : &context->next_transfer_id;
  *next_transfer_id += 1U;
  if (*next_transfer_id == 0U) *next_transfer_id = 1U;
  uint32_t transfer_id = *next_transfer_id;
  if (payload_bytes + PROBE_HEADER_BYTES <= 8832U &&
      wt_tb4_message_channel_is_l2_inline_capable(sender) != 1) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=%s FAILED inline capability is unavailable\n",
            context->rank, name);
    return 1;
  }
  int expected_rank = reverse ? (context->rank + 1) & 3 : (context->rank + 3) & 3;
  fill_bytes(context->send_header, PROBE_HEADER_BYTES, context->rank, stage);
  fill_bytes(context->send_payload, payload_bytes, context->rank, stage + 1);
  memset(context->receive_header, 0, sizeof(context->receive_header));
  memset(context->receive_payload, 0, payload_bytes);

  uint64_t started = now_us();
  int32_t status =
      wt_tb4_message_channel_send_parts(sender, transfer_id, context->send_header,
                                        PROBE_HEADER_BYTES, context->send_payload, payload_bytes);
  if (status != 0) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=%s operation=send FAILED rc=%d errno=%d\n",
            context->rank, name, status, wt_tb4_message_channel_last_error());
    return 1;
  }

  size_t received_payload_bytes = 0;
  status = wt_tb4_message_channel_recv_parts(receiver, context->receive_header, PROBE_HEADER_BYTES,
                                             context->receive_payload, payload_bytes,
                                             &received_payload_bytes);
  if (status != 0) {
    fprintf(
        stderr,
        "TTDD-PROBE rank=%d stage=%s operation=receive FAILED rc=%d errno=%d expected_sender=%d\n",
        context->rank, name, status, wt_tb4_message_channel_last_error(), expected_rank);
    print_stats(context->rank, name, "sender", sender);
    print_stats(context->rank, name, "receiver", receiver);
    return 1;
  }
  if (received_payload_bytes != payload_bytes ||
      !bytes_match(context->receive_header, PROBE_HEADER_BYTES, expected_rank, stage) ||
      !bytes_match(context->receive_payload, payload_bytes, expected_rank, stage + 1)) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=%s operation=verify FAILED\n", context->rank, name);
    print_stats(context->rank, name, "sender", sender);
    print_stats(context->rank, name, "receiver", receiver);
    return 1;
  }

  printf("TTDD-PROBE rank=%d stage=%s status=ok payload=%zu elapsed_us=%llu\n", context->rank, name,
         payload_bytes, (unsigned long long)(now_us() - started));
  print_stats(context->rank, name, "sender", sender);
  print_stats(context->rank, name, "receiver", receiver);
  return 0;
}

static int run_duplex(probe_context_t *context) {
  if (wt_tb4_message_channel_is_l2_inline_capable(context->next) != 1 ||
      wt_tb4_message_channel_is_l2_inline_capable(context->previous) != 1) {
    fprintf(stderr,
            "TTDD-PROBE rank=%d stage=duplex-inline FAILED inline capability is unavailable\n",
            context->rank);
    return 1;
  }
  const int stage = 5;
  const size_t payload_bytes = 64U;
  fill_bytes(context->send_header, PROBE_HEADER_BYTES, context->rank, stage);
  fill_bytes(context->send_payload, payload_bytes, context->rank, stage + 1);
  uint64_t started = now_us();
  context->next_transfer_id += 1U;
  if (context->next_transfer_id == 0U) context->next_transfer_id = 1U;
  context->previous_transfer_id += 1U;
  if (context->previous_transfer_id == 0U) context->previous_transfer_id = 1U;
  int32_t status = wt_tb4_message_channel_send_parts(context->next, context->next_transfer_id,
                                                     context->send_header, PROBE_HEADER_BYTES,
                                                     context->send_payload, payload_bytes);
  if (status == 0) {
    status = wt_tb4_message_channel_send_parts(context->previous, context->previous_transfer_id,
                                               context->send_header, PROBE_HEADER_BYTES,
                                               context->send_payload, payload_bytes);
  }
  if (status == 0) status = wt_tb4_message_channel_flush_inline(context->next);
  if (status == 0) status = wt_tb4_message_channel_flush_inline(context->previous);
  if (status != 0) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=duplex-inline operation=send FAILED rc=%d errno=%d\n",
            context->rank, status, wt_tb4_message_channel_last_error());
    print_stats(context->rank, "duplex-inline", "next", context->next);
    print_stats(context->rank, "duplex-inline", "previous", context->previous);
    return 1;
  }

  wt_tb4_message_channel_t *receivers[2] = {context->previous, context->next};
  int senders[2] = {(context->rank + 3) & 3, (context->rank + 1) & 3};
  for (int index = 0; index < 2; index++) {
    size_t received_payload_bytes = 0;
    status = wt_tb4_message_channel_recv_parts(receivers[index], context->receive_header,
                                               PROBE_HEADER_BYTES, context->receive_payload,
                                               payload_bytes, &received_payload_bytes);
    if (status != 0) {
      fprintf(stderr,
              "TTDD-PROBE rank=%d stage=duplex-inline operation=receive FAILED rc=%d errno=%d "
              "expected_sender=%d\n",
              context->rank, status, wt_tb4_message_channel_last_error(), senders[index]);
    } else if (received_payload_bytes != payload_bytes ||
               !bytes_match(context->receive_header, PROBE_HEADER_BYTES, senders[index], stage) ||
               !bytes_match(context->receive_payload, payload_bytes, senders[index], stage + 1)) {
      fprintf(stderr,
              "TTDD-PROBE rank=%d stage=duplex-inline operation=verify FAILED expected_sender=%d\n",
              context->rank, senders[index]);
    } else {
      continue;
    }
    print_stats(context->rank, "duplex-inline", "next", context->next);
    print_stats(context->rank, "duplex-inline", "previous", context->previous);
    return 1;
  }
  printf("TTDD-PROBE rank=%d stage=duplex-inline status=ok payload=%zu elapsed_us=%llu\n",
         context->rank, payload_bytes, (unsigned long long)(now_us() - started));
  print_stats(context->rank, "duplex-inline", "next", context->next);
  print_stats(context->rank, "duplex-inline", "previous", context->previous);
  return 0;
}

static int run_inline_burst(probe_context_t *context) {
  const int stage = 7;
  const size_t payload_bytes = 64U;
  const uint32_t count = 32U;
  wt_tb4_message_channel_t *channel = context->rank == 0 ? context->next : context->previous;
  if (wt_tb4_message_channel_is_l2_inline_capable(channel) != 1) {
    fprintf(stderr,
            "TTDD-PROBE rank=%d stage=inline-burst FAILED inline capability is unavailable\n",
            context->rank);
    return 1;
  }
  if (context->rank == 1) usleep(200000U);
  for (uint32_t index = 0; index < count; index++) {
    uint32_t transfer_id = index + 1U;
    fill_bytes(context->send_header, PROBE_HEADER_BYTES, 0, stage);
    fill_bytes(context->send_payload, payload_bytes, 0, stage + 1);
    memcpy(context->send_header, &transfer_id, sizeof(transfer_id));
    memcpy(context->send_payload, &transfer_id, sizeof(transfer_id));
    if (context->rank == 0) {
      int32_t status = wt_tb4_message_channel_send_parts(context->next, transfer_id,
                                                         context->send_header, PROBE_HEADER_BYTES,
                                                         context->send_payload, payload_bytes);
      if (status != 0) {
        fprintf(stderr,
                "TTDD-PROBE rank=0 stage=inline-burst operation=send FAILED transfer=%u rc=%d "
                "errno=%d\n",
                transfer_id, status, wt_tb4_message_channel_last_error());
        return 1;
      }
      continue;
    }
    size_t received_payload_bytes = 0;
    int32_t status = wt_tb4_message_channel_recv_parts(context->previous, context->receive_header,
                                                       PROBE_HEADER_BYTES, context->receive_payload,
                                                       payload_bytes, &received_payload_bytes);
    uint32_t received_id = 0U;
    if (received_payload_bytes >= sizeof(received_id)) {
      memcpy(&received_id, context->receive_payload, sizeof(received_id));
    }
    if (status != 0 || received_payload_bytes != payload_bytes || received_id != transfer_id) {
      fprintf(stderr,
              "TTDD-PROBE rank=1 stage=inline-burst operation=receive FAILED expected=%u actual=%u "
              "rc=%d errno=%d\n",
              transfer_id, received_id, status, wt_tb4_message_channel_last_error());
      print_stats(1, "inline-burst", "previous", context->previous);
      return 1;
    }
  }
  printf("TTDD-PROBE rank=%d stage=inline-burst status=ok transfers=%u\n", context->rank, count);
  print_stats(context->rank, "inline-burst", context->rank == 0 ? "next" : "previous", channel);
  return 0;
}

/* Start rank 1 only after rank 0 prints request-written. The reply proves that
 * the peer received and verified the request before sender stats or close can
 * flush outstanding inline transfers. */
static int run_late_inline_peer(probe_context_t *context) {
  const size_t payload_bytes = 64U;
  int rank = context->rank;
  wt_tb4_message_channel_t *channel = rank == 0 ? context->next : context->previous;
  if (wt_tb4_message_channel_is_l2_inline_capable(channel) != 1) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=late-inline-peer FAILED inline unavailable\n", rank);
    return 1;
  }
  for (int sender = 0; sender <= 1; sender++) {
    int stage = 9 + sender;
    if (rank == sender) {
      fill_bytes(context->send_header, PROBE_HEADER_BYTES, sender, stage);
      fill_bytes(context->send_payload, payload_bytes, sender, stage + 1);
      int32_t status =
          wt_tb4_message_channel_send_parts(channel, 1U, context->send_header, PROBE_HEADER_BYTES,
                                            context->send_payload, payload_bytes);
      if (status != 0) {
        fprintf(stderr, "TTDD-PROBE rank=%d stage=late-inline-peer send FAILED rc=%d errno=%d\n",
                rank, status, wt_tb4_message_channel_last_error());
        return 1;
      }
      if (rank == 0) printf("TTDD-PROBE rank=0 stage=late-inline-peer request-written\n");
    } else {
      size_t received = 0U;
      int32_t status =
          wt_tb4_message_channel_recv_parts(channel, context->receive_header, PROBE_HEADER_BYTES,
                                            context->receive_payload, payload_bytes, &received);
      if (status != 0 || received != payload_bytes ||
          !bytes_match(context->receive_header, PROBE_HEADER_BYTES, sender, stage) ||
          !bytes_match(context->receive_payload, payload_bytes, sender, stage + 1)) {
        fprintf(stderr,
                "TTDD-PROBE rank=%d stage=late-inline-peer receive FAILED rc=%d bytes=%zu\n", rank,
                status, received);
        return 1;
      }
    }
  }
  printf("TTDD-PROBE rank=%d stage=late-inline-peer status=ok\n", rank);
  return 0;
}

static int run_single_link(probe_context_t *context) {
  if (context->selected_stage != NULL && strcmp(context->selected_stage, "late-inline-peer") == 0) {
    return run_late_inline_peer(context);
  }
  if (context->selected_stage != NULL && strcmp(context->selected_stage, "inline-burst") == 0) {
    return run_inline_burst(context);
  }
  int stage =
      context->selected_stage != NULL && strcmp(context->selected_stage, "multiframe-next") == 0
          ? 3
          : 1;
  size_t payload_bytes = stage == 3 ? 10240U : 64U;
  wt_tb4_message_channel_t *channel = context->rank == 0 ? context->next : context->previous;
  if (stage == 1 && wt_tb4_message_channel_is_l2_inline_capable(channel) != 1) {
    fprintf(stderr,
            "TTDD-PROBE rank=%d stage=single-link FAILED inline capability is unavailable\n",
            context->rank);
    return 1;
  }
  fill_bytes(context->send_header, PROBE_HEADER_BYTES, 0, stage);
  fill_bytes(context->send_payload, payload_bytes, 0, stage + 1);
  if (context->rank == 0) {
    int32_t status =
        wt_tb4_message_channel_send_parts(context->next, (uint32_t)stage, context->send_header,
                                          PROBE_HEADER_BYTES, context->send_payload, payload_bytes);
    if (status != 0) {
      fprintf(stderr, "TTDD-PROBE rank=0 stage=single-link operation=send FAILED rc=%d errno=%d\n",
              status, wt_tb4_message_channel_last_error());
      return 1;
    }
    printf("TTDD-PROBE rank=0 stage=single-link operation=send status=ok payload=%zu\n",
           payload_bytes);
    usleep(500000U);
    print_stats(0, "single-link", "next", context->next);
    return 0;
  }

  size_t received_payload_bytes = 0;
  int32_t status = wt_tb4_message_channel_recv_parts(context->previous, context->receive_header,
                                                     PROBE_HEADER_BYTES, context->receive_payload,
                                                     payload_bytes, &received_payload_bytes);
  if (status != 0) {
    fprintf(stderr, "TTDD-PROBE rank=1 stage=single-link operation=receive FAILED rc=%d errno=%d\n",
            status, wt_tb4_message_channel_last_error());
  } else if (received_payload_bytes != payload_bytes ||
             !bytes_match(context->receive_header, PROBE_HEADER_BYTES, 0, stage) ||
             !bytes_match(context->receive_payload, payload_bytes, 0, stage + 1)) {
    fprintf(stderr, "TTDD-PROBE rank=1 stage=single-link operation=verify FAILED\n");
  } else {
    printf("TTDD-PROBE rank=1 stage=single-link operation=receive status=ok payload=%zu\n",
           payload_bytes);
    print_stats(1, "single-link", "previous", context->previous);
    return 0;
  }
  print_stats(1, "single-link", "previous", context->previous);
  return 1;
}

static void close_channels(probe_context_t *context) {
  if (context->next != NULL) {
    wt_tb4_message_channel_close(context->next);
    wt_tb4_message_channel_destroy(context->next);
    context->next = NULL;
  }
  if (context->previous != NULL) {
    wt_tb4_message_channel_close(context->previous);
    wt_tb4_message_channel_destroy(context->previous);
    context->previous = NULL;
  }
}

static int await_start_stdin(const probe_context_t *context) {
  if (!context->start_stdin) return 0;
  printf("TTDD-PROBE rank=%d stage=ready status=waiting\n", context->rank);
  struct pollfd input = {.fd = STDIN_FILENO, .events = POLLIN, .revents = 0};
  int ready;
  do {
    ready = poll(&input, 1, 30000);
  } while (ready < 0 && errno == EINTR);
  uint8_t start = 0U;
  ssize_t count = ready == 1 ? read(STDIN_FILENO, &start, 1U) : -1;
  if (ready != 1 || count != 1 || start != (uint8_t)'S') {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=ready FAILED rc=%d errno=%d\n", context->rank,
            ready < 0 ? -2 : -3, errno);
    return 1;
  }
  printf("TTDD-PROBE rank=%d stage=ready status=ok\n", context->rank);
  return 0;
}

int main(int argc, char **argv) {
  probe_context_t context;
  memset(&context, 0, sizeof(context));
  context.rank = -1;
  context.timeout_ms = 3000U;
  context.queue_capacity = 8U;
  for (int index = 1; index < argc; index++) {
    if (strcmp(argv[index], "--rank") == 0 && index + 1 < argc) {
      long value;
      if (!parse_long_argument(argv[++index], 3, &value)) {
        print_usage(argv[0]);
        return 2;
      }
      context.rank = (int)value;
    } else if (strcmp(argv[index], "--timeout") == 0 && index + 1 < argc) {
      long value;
      if (!parse_long_argument(argv[++index], UINT32_MAX, &value)) {
        print_usage(argv[0]);
        return 2;
      }
      context.timeout_ms = (uint32_t)value;
    } else if (strcmp(argv[index], "--queue-capacity") == 0 && index + 1 < argc) {
      long value;
      if (!parse_long_argument(argv[++index], 1024, &value)) {
        print_usage(argv[0]);
        return 2;
      }
      context.queue_capacity = (uint32_t)value;
    } else if (strcmp(argv[index], "--stage") == 0 && index + 1 < argc) {
      context.selected_stage = argv[++index];
    } else if (strcmp(argv[index], "--single-link") == 0) {
      context.single_link = 1;
    } else if (strcmp(argv[index], "--start-stdin") == 0) {
      context.start_stdin = 1;
    } else {
      print_usage(argv[0]);
      return 2;
    }
  }
  if (context.rank < 0 || context.rank > 3 || context.timeout_ms == 0U ||
      context.queue_capacity == 0U || !selected_stage_is_valid(context.selected_stage) ||
      (context.start_stdin && (context.single_link || context.selected_stage == NULL ||
                               strcmp(context.selected_stage, "duplex-inline") != 0)) ||
      (context.selected_stage != NULL && !context.single_link &&
       (strcmp(context.selected_stage, "inline-burst") == 0 ||
        strcmp(context.selected_stage, "late-inline-peer") == 0)) ||
      (context.single_link && context.rank > 1) ||
      (context.single_link && context.selected_stage != NULL &&
       strcmp(context.selected_stage, "inline-next") != 0 &&
       strcmp(context.selected_stage, "multiframe-next") != 0 &&
       strcmp(context.selected_stage, "inline-burst") != 0 &&
       strcmp(context.selected_stage, "late-inline-peer") != 0)) {
    print_usage(argv[0]);
    return 2;
  }
  setvbuf(stdout, NULL, _IOLBF, 0);
  int rank = context.rank;
  uint64_t started = now_us();

  if (context.single_link) {
    int32_t pair_status;
    if (rank == 0) {
      pair_status = wt_tb4_message_channel_open(next_local[0], PROBE_PORT, next_peer[0], PROBE_PORT,
                                                8832U, 16U, context.timeout_ms, 131104U,
                                                context.queue_capacity, &context.next);
    } else {
      pair_status = wt_tb4_message_channel_open(previous_local[1], PROBE_PORT, previous_peer[1],
                                                PROBE_PORT, 8832U, 16U, context.timeout_ms, 131104U,
                                                context.queue_capacity, &context.previous);
    }
    if (pair_status != 0) {
      fprintf(stderr, "TTDD-PROBE rank=%d stage=single-link-open FAILED rc=%d errno=%d\n", rank,
              pair_status, wt_tb4_message_channel_last_error());
      close_channels(&context);
      return 1;
    }
    printf("TTDD-PROBE rank=%d stage=single-link-open status=ok\n", rank);
    int pair_failed = run_single_link(&context);
    close_channels(&context);
    return pair_failed;
  }

  int32_t status = wt_tb4_message_channel_open(next_local[rank], PROBE_PORT, next_peer[rank],
                                               PROBE_PORT, 8832U, 16U, context.timeout_ms, 131104U,
                                               context.queue_capacity, &context.next);
  if (status != 0) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=open-next FAILED rc=%d errno=%d\n", rank, status,
            wt_tb4_message_channel_last_error());
    close_channels(&context);
    return 1;
  }
  status = wt_tb4_message_channel_open(previous_local[rank], PROBE_PORT, previous_peer[rank],
                                       PROBE_PORT, 8832U, 16U, context.timeout_ms, 131104U,
                                       context.queue_capacity, &context.previous);
  if (status != 0) {
    fprintf(stderr, "TTDD-PROBE rank=%d stage=open-previous FAILED rc=%d errno=%d\n", rank, status,
            wt_tb4_message_channel_last_error());
    close_channels(&context);
    return 1;
  }
  printf(
      "TTDD-PROBE rank=%d stage=open status=ok inline_next=%d inline_previous=%d elapsed_us=%llu\n",
      rank, wt_tb4_message_channel_is_l2_inline_capable(context.next),
      wt_tb4_message_channel_is_l2_inline_capable(context.previous),
      (unsigned long long)(now_us() - started));
  if (await_start_stdin(&context) != 0) {
    close_channels(&context);
    return 1;
  }

  const char *selected = context.selected_stage;
  int failed = 0;
  if ((selected == NULL || strcmp(selected, "inline-next") == 0) &&
      run_stage(&context, "inline-next", 1, 0, 64U))
    failed = 1;
  if (!failed && (selected == NULL || strcmp(selected, "inline-previous") == 0) &&
      run_stage(&context, "inline-previous", 2, 1, 64U))
    failed = 1;
  if (!failed && (selected == NULL || strcmp(selected, "multiframe-next") == 0) &&
      run_stage(&context, "multiframe-next", 3, 0, 10240U))
    failed = 1;
  if (!failed && (selected == NULL || strcmp(selected, "multiframe-previous") == 0) &&
      run_stage(&context, "multiframe-previous", 4, 1, 10240U))
    failed = 1;
  if (!failed && (selected == NULL || strcmp(selected, "duplex-inline") == 0) &&
      run_duplex(&context))
    failed = 1;
  close_channels(&context);
  if (!failed) {
    printf("TTDD-PROBE rank=%d stage=complete status=ok\n", rank);
    return 0;
  }
  return 1;
}
