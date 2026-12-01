# TB4Net — High-Throughput Thunderbolt 4 Ring Transport (C99 & Swift)

Self-contained Thunderbolt 4 networking modules for the 4-node Mac Mini M2 ring (`10.44.0.0/16` and raw Layer-2 EtherType `0x88B5`), targeting maximum throughput with **0 bit errors**.

## Contents

- `c99/tb4_ring_topology.h` & `swift/WebTransportTB4RingTopology.swift` — Hardcoded permanent per-USB-C-port hardware MAC topology for `node1`–`node4` (IP-independent).
- `c99/tb4_ring_router.h` & `c99/wt-tb4-router.c` — Automatic ring router with hardware self-ID, decoupled async 16 MiB work-stealing chunks, in-flight SHA-256, and automatic 2-hop CW+CCW dual-path striping (**29.90 Gbps** 1-hop / **29.89 Gbps** 2-hop end-to-end, 0 bit errors).
- `c99/wt-tb4-turbo.c` — Persistent 4-lane TCP (`TCP_NODELAY`, 16 MiB buffers) + in-flight pipelined SHA-256 (**30.48 Gbps** 1-hop end-to-end, 0 bit errors).
- `c99/tb4_bulk.{h,c}` & `swift/WebTransportTB4Bulk*.{swift,h,c}` — 4-lane connected UDP + XOR FEC + selective NACK ARQ + 4-way parallel SHA-256 (**23.86 Gbps** 1-hop / **22.18 Gbps** 2-hop wire, 100% C99 ↔ Swift compatible).
- `c99/wt-tb4-l2.c` — Bare-metal Layer-2 `/dev/bpf*` Ethernet micro-benchmark (**129 µs** min 64 B RTT, **22.36 Gbps** peak RX).

## Build

```bash
make -C TB4Net
```

Produces `TB4Net/build/wt-tb4-router`, `TB4Net/build/wt-tb4-turbo`, and `TB4Net/build/wt-tb4-l2`.
