#!/bin/bash
# Apply proven macOS TB4 kernel tuning for low-latency collectives and 30+ Gbps bulk transfers.
set -euo pipefail
sudo sysctl -w net.inet.tcp.delayed_ack=0
sudo sysctl -w kern.ipc.maxsockbuf=33554432
sudo sysctl -w debug.bpf_maxbufsize=8388608
