# Raw L2 ring transport — implemented 2026-12-04

**Status: implemented, physically qualified, and now the only ring transport in TTDD.** The UDP message-channel path and the UDP bulk shim are removed. TCP remains only for model download and never touches the ring.

## Design

- **Frames:** raw Ethernet with EtherType `0x88B5`, 14-byte header, followed by the existing 32-byte TTDD wire envelope and payload. Jumbo frames use the links' 9000-byte MTU; a 10,240-byte collective is split into the existing 8,832-byte chunks. Ethernet padding is trimmed to the declared payload length before integrity validation.
- **NIC identity:** endpoints are selected by the permanent per-USB-C-port MAC table (`en2` CCW, `en3` CW); the local address is validated against the hardcoded topology, and the IP `/30` pairing is checked. Wi-Fi/LAN/USB are never considered. If macOS withholds link-layer addresses from a non-root process, the hardcoded NIC table remains authoritative and the already-validated Thunderbolt discovery gate is unchanged.
- **Two-hop ring:** each rank opens one BPF channel per neighbour (`en3` next, `en2` previous). The existing bidirectional two-hop all-reduce sends to both sides simultaneously; the vendor/core dual-path behaviour is preserved.
- **Reliability:** the existing CRC32C, SHA-256, FEC, selective NACK/ARQ, START/READY/DONE, duplicate/reorder handling, and bounded-transfer state are unchanged; only the datagram transport underneath them changed.
- **Tests:** loopback channels use `AF_UNIX` datagram sockets, so unit tests require neither BPF nor root and still exercise the same protocol and fault injection. No UDP anywhere.
- **Privileges:** production requires BPF read/write access. The dedicated nodes grant it with `sudo chmod 666 /dev/bpf*`; that manual step is not persistent across reboot. As of 2026-12-15 the nodes run the root `com.pummelchen.tinytitan-bpf-access` LaunchDaemon to keep `/dev/bpf*` at `0666` (see [the node boot record](2026-12-15-node-boot-scripts.md)). Both `tools/reference_gate.sh` and `tools/throughput_ledger.sh` now fail closed if BPF is not accessible. Running the process as root is not required (and would break `~/Downloads/TTDD` containment).

## Removed UDP path

- `Sources/TB4NetC/TB4NetMessageChannel.c` no longer creates `AF_INET`/`SOCK_DGRAM` sockets.
- `Sources/TB4Net/WebTransportTB4Bulk.swift`, `Sources/TB4NetC/WebTransportTB4BulkShim.c`, and its header are deleted.
- The vendored `Vendor/TB4Net` snapshot is untouched; its UDP bulk source is not compiled or reachable from TTDD.

## Physical evidence

Production release `fc9d218c…` (receipt commit `fe45bca1`, pipelined START+DATA), four nodes, 256-token prompt, 64 generated tokens, 2,240-slot cache, K=0. The pre-release diagnostic measured 3.091; the production receipt measures 3.190. The first non-pipelined L2 release `44cae8e6…` (receipt `bb492e04`) measured 2.804.

| Check | Result |
| --- | --- |
| Frozen reference gate | exact `[3709, 5513, 4961, 328, 248044]` on all four ranks |
| Decode | **3.190 warmup-excluded tok/s production** (diagnostic 3.091), 47/47 window, exact 64 tokens, all ranks |
| Memory / swap | 4,072 MiB/node peak, **0 B swap** |
| Previous UDP adapter | 2.427 tok/s → **+31.4% production** |
| L2 channel collective | **0.766 ms p50** (120 rounds, zero errors/retransmits) |
| Raw L2 link | 0.180 ms min / 0.257 ms avg RTT; 39.84 Gb/s one-hop |

### Control-path optimization (same day)

The channel no longer waits for READY before sending DATA. It sends START and all DATA immediately, then waits only for the receiver's integrity DONE. A peer that is still loading is handled by retrying START for the whole deadline; when READY arrives after a retry, the DATA is replayed once. The FIN/NACK path still recovers lost DATA, and a dropped-DATA test was recovered by FEC. The short waits use the condition variable, so READY/DONE wake immediately.

Result: the 10 KiB all-reduce p50 fell from **0.766 ms to ~0.44 ms** (432–451 µs by rank, p95 ~0.78 ms, zero errors) — about one L2 round trip plus protocol processing. The diagnostic build now measures **3.091 warmup-excluded tok/s**, exact 64-token output, 4,073 MiB/node, zero swap, and passes the frozen 5/5 gate. The remaining gap to the raw 0.18–0.26 ms link is protocol processing, not another round trip.

## Reproduce

```bash
# one-time node bring-up (dedicated nodes; required after reboot)
sudo chmod 666 /dev/bpf*

tools/reference_gate.sh bin/ttdd-l2 l2-final
tools/throughput_ledger.sh bin/ttdd-l2 l2-final-k0 64
```

Evidence: `benchmark/results/2026-12-04/l2-gate-rank*.json`, `l2-ledger-k0-rank*.json`, `l2-ring-rank*.json`.
