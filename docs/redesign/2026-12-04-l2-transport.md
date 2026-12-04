# Raw L2 ring transport — implemented 2026-12-04

**Status: implemented, physically qualified, and now the only ring transport in TTDD.** The UDP message-channel path and the UDP bulk shim are removed. TCP remains only for model download and never touches the ring.

## Design

- **Frames:** raw Ethernet with EtherType `0x88B5`, 14-byte header, followed by the existing 32-byte TTDD wire envelope and payload. Jumbo frames use the links' 9000-byte MTU; a 10,240-byte collective is split into the existing 8,832-byte chunks. Ethernet padding is trimmed to the declared payload length before integrity validation.
- **NIC identity:** endpoints are selected by the permanent per-USB-C-port MAC table (`en2` CCW, `en3` CW); the local address is validated against the hardcoded topology, and the IP `/30` pairing is checked. Wi-Fi/LAN/USB are never considered. If macOS withholds link-layer addresses from a non-root process, the hardcoded NIC table remains authoritative and the already-validated Thunderbolt discovery gate is unchanged.
- **Two-hop ring:** each rank opens one BPF channel per neighbour (`en3` next, `en2` previous). The existing bidirectional two-hop all-reduce sends to both sides simultaneously; the vendor/core dual-path behaviour is preserved.
- **Reliability:** the existing CRC32C, SHA-256, FEC, selective NACK/ARQ, START/READY/DONE, duplicate/reorder handling, and bounded-transfer state are unchanged; only the datagram transport underneath them changed.
- **Tests:** loopback channels use `AF_UNIX` datagram sockets, so unit tests require neither BPF nor root and still exercise the same protocol and fault injection. No UDP anywhere.
- **Privileges:** production requires BPF read/write access. The dedicated nodes currently grant it with `sudo chmod 666 /dev/bpf*`; this is not persistent across reboot and must be part of node bring-up. Both `tools/reference_gate.sh` and `tools/throughput_ledger.sh` now fail closed if BPF is not accessible. Running the process as root is not required (and would break `~/Downloads/TTDD` containment).

## Removed UDP path

- `Sources/TB4NetC/TB4NetMessageChannel.c` no longer creates `AF_INET`/`SOCK_DGRAM` sockets.
- `Sources/TB4Net/WebTransportTB4Bulk.swift`, `Sources/TB4NetC/WebTransportTB4BulkShim.c`, and its header are deleted.
- The vendored `Vendor/TB4Net` snapshot is untouched; its UDP bulk source is not compiled or reachable from TTDD.

## Physical evidence

Production release `44cae8e6…` (receipt commit `bb492e04`, built from the committed L2 source), four nodes, 256-token prompt, 64 generated tokens, 2,240-slot cache, K=0. The pre-release diagnostic `48bae384…` measured 2.819; the production receipt measures 2.804.

| Check | Result |
| --- | --- |
| Frozen reference gate | exact `[3709, 5513, 4961, 328, 248044]` on all four ranks |
| Decode | **2.804 warmup-excluded tok/s production** (diagnostic 2.819), 47/47 window, exact 64 tokens, all ranks |
| Memory / swap | 4,072 MiB/node peak, **0 B swap** |
| Previous UDP adapter | 2.427 tok/s → **+15.5% production (+16.2% diagnostic)** |
| L2 channel collective | **0.766 ms p50** (120 rounds, zero errors/retransmits) |
| Raw L2 link | 0.180 ms min / 0.257 ms avg RTT; 39.84 Gb/s one-hop |

The L2 channel is still ~3–4× slower than the raw link because it performs two control round trips (START/READY and FIN/DONE) plus condition-variable wakeups. Removing a round trip and busy-spinning the wait is the next transport optimization; it is not a hardware limit.

## Reproduce

```bash
# one-time node bring-up (dedicated nodes; required after reboot)
sudo chmod 666 /dev/bpf*

tools/reference_gate.sh bin/ttdd-l2 l2-final
tools/throughput_ledger.sh bin/ttdd-l2 l2-final-k0 64
```

Evidence: `benchmark/results/2026-12-04/l2-gate-rank*.json`, `l2-ledger-k0-rank*.json`, `l2-ring-rank*.json`.
