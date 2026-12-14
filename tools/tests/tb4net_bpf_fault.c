/*
 * Link this as a test-only dylib and inject it into one layer probe using
 * DYLD_INSERT_LIBRARIES. Only the first matching syscall on a BPF descriptor
 * is changed. All subsequent calls and all other descriptors pass through.
 *
 * clang -dynamiclib -Wall -Wextra -Werror tools/tests/tb4net_bpf_fault.c \
 *   -o .build/tb4net-bpf-fault.dylib
 * Select one of TTDD_TEST_BPF_READ={EINTR,EAGAIN,ENXIO,EOF} or
 * TTDD_TEST_BPF_POLL={EIO,ERR,HUP,NVAL} for the instrumented process.
 */
#include <errno.h>
#include <net/bpf.h>
#include <poll.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/ioctl.h>
#include <unistd.h>

static atomic_int injected;

static int is_bpf(int fd) {
  unsigned int data_link_type;
  int saved_errno = errno;
  int result = ioctl(fd, BIOCGDLT, &data_link_type);
  errno = saved_errno;
  return result == 0;
}

static int inject_once(int fd, const char *operation, const char *fault) {
  if (!fault || atomic_load(&injected) || !is_bpf(fd) || atomic_exchange(&injected, 1)) return 0;
  fprintf(stderr, "Injected BPF %s %s\n", operation, fault);
  return 1;
}

static ssize_t test_read(int fd, void *data, size_t count) {
  const char *fault = getenv("TTDD_TEST_BPF_READ");
  if (!inject_once(fd, "read", fault)) return read(fd, data, count);
  if (!strcmp(fault, "EOF")) return 0;
  if (!strcmp(fault, "EAGAIN"))
    errno = EAGAIN;
  else if (!strcmp(fault, "EINTR"))
    errno = EINTR;
  else if (!strcmp(fault, "ENXIO"))
    errno = ENXIO;
  else
    abort();
  return -1;
}

static int test_poll(struct pollfd *fds, nfds_t n, int timeout) {
  const char *fault = getenv("TTDD_TEST_BPF_POLL");
  if (!n || !inject_once(fds[0].fd, "poll", fault)) return poll(fds, n, timeout);
  if (!strcmp(fault, "EIO")) {
    errno = EIO;
    return -1;
  }
  for (nfds_t i = 0; i < n; i++) fds[i].revents = 0;
  if (!strcmp(fault, "HUP"))
    fds[0].revents = POLLHUP;
  else if (!strcmp(fault, "NVAL"))
    fds[0].revents = POLLNVAL;
  else if (!strcmp(fault, "ERR"))
    fds[0].revents = POLLERR;
  else
    abort();
  return 1;
}

__attribute__((used, section("__DATA,__interpose"))) static const struct {
  const void *replacement, *original;
} interpose[] = {
    {(const void *)test_read, (const void *)read},
    {(const void *)test_poll, (const void *)poll},
};
