# Swift UDP/TCP Thunderbolt diagnostic — 2026-12-07

## Scope

`Sources/SwiftIPProbe/main.swift` is a standalone Swift BSD-socket diagnostic for the four direct Thunderbolt links. It is not connected to TTDD production inference and is not a UDP/TCP transport fallback.

Each link runs 100 request/response exchanges in both directions with exact operation, sequence, length, and payload verification. The runner covers:

| Link | Client → server | Thunderbolt interfaces |
| --- | --- | --- |
| 0 | node1 → node2 | node1 `en3` → node2 `en2` |
| 1 | node2 → node3 | node2 `en3` → node3 `en2` |
| 2 | node3 → node4 | node3 `en3` → node4 `en2` |
| 3 | node4 → node1 | node4 `en3` → node1 `en2` |

## Build and run

Build on the MacBook:

```bash
swiftc -O -warnings-as-errors Sources/SwiftIPProbe/main.swift \
  -o .build/ttdd-swift-ring-ip
```

Deploy to all nodes under `~/Downloads/TTDD/.runtime/ttdd-swift-ring-ip`, then run:

```bash
tools/swift_ip_ring_probe.sh
```

Individual link commands are available for focused reproduction:

```bash
.runtime/ttdd-swift-ring-ip udp-server --link 0
.runtime/ttdd-swift-ring-ip udp-client --link 0
.runtime/ttdd-swift-ring-ip tcp-server --link 0
.runtime/ttdd-swift-ring-ip tcp-client --link 0
```

The runner returns nonzero if any exchange fails. Each socket uses a five-second receive/send deadline; TCP accept is also bounded. This prevents a failed link from hanging the matrix indefinitely.

## Measured matrices

After review, the probe gained bounded UDP retransmission, duplicate-response handling, source-address and exact-length validation, a fresh nonblocking TCP socket per connection attempt, `getpeername` confirmation, `SIGPIPE` suppression, and SSH/server watchdogs. These changes removed startup races and false connection success from earlier development runs.

Two consecutive final matrices then produced:

| Protocol / link | Final matrix 1 | Final matrix 2 |
| --- | --- | --- |
| UDP 0 | 100/100 pass | 100/100 pass |
| UDP 1 | 100/100 pass | 100/100 pass |
| UDP 2 | 100/100 pass | 100/100 pass |
| UDP 3 | 100/100 pass | 100/100 pass |
| TCP 0 | 100/100 pass | 100/100 pass |
| TCP 1 | 100/100 pass | 100/100 pass |
| TCP 2 | 100/100 pass | 100/100 pass |
| TCP 3 | 100/100 pass | 100/100 pass |

Both final runs reported `SWIFT-IP matrix failures=0` and explicit `client=0 server=0` status for every link.

## Interpretation

- Normal UDP and TCP delivery currently work on all four direct Thunderbolt links.
- The probe has repeatable positive controls for every interface and both protocols.
- Earlier startup-related failures must not be attributed to hardware; the final implementation requires bounded readiness/retry and verified connection establishment before declaring failure.
- These results do not qualify or disqualify the separate raw-L2 TB4Net path. They demonstrate that ordinary IP delivery is available while providing an independent comparison for raw-frame failures.

## Small / medium / large payload matrix

`tools/swift_ip_size_matrix.sh` extends the control with configurable payload sizes and rounds. The final matrix uses:

| Protocol | Small | Medium | Big |
| --- | --- | --- | --- |
| UDP | 128 B × 100 | 8 KiB × 10 | 8 KiB × 2,048 = 16 MiB streamed per link |
| TCP | 128 B × 100 | 1 MiB × 5 | 16 MiB × 3 per link |

An initial attempt to send one maximum-size 65,507-byte UDP datagram returned `EMSGSIZE` on every link. Large UDP therefore uses verified 8 KiB chunks rather than relying on IP fragmentation.

The final repeat matrix passed every protocol/profile/link case with explicit `client=0 server=0` status and `SIZE-MATRIX failures=0`. A preceding run had two TCP-big timeouts, so stability should continue to be monitored, but all nodes and links have demonstrated exact 16 MiB TCP transfers and 16 MiB chunked UDP streams. This rules out a general hardware or IP-stack inability to carry the tested traffic.
