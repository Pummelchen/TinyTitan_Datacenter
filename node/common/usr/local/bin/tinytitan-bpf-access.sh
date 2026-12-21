#!/bin/bash
set -u

# TTDD's raw-L2 transport and ttdd-monitor need to open /dev/bpf* as the node
# user. macOS recreates those device nodes with mode 0600 after a reboot, so
# keep the dedicated nodes' BPF descriptors world-readable.
for dev in /dev/bpf*; do
  if [ -c "$dev" ]; then
    chmod 666 "$dev" 2>/dev/null || true
  fi
done
