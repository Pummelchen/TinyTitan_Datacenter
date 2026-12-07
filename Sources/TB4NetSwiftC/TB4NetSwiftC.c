#include "TB4NetSwiftC.h"

#include <sys/ioctl.h>

int ttdd_bpf_ioctl(int descriptor, unsigned long request, void *value) {
  return ioctl(descriptor, request, value);
}
