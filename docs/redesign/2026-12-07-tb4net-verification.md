# TB4Net ring verification — 2026-12-07

## Scope

Physical four-node verification of the TB4Net raw-L2 message channel and
`BidirectionalRingTransport`, including the residual large-message and
simultaneous-start failures from the original handover. The MacBook only edited
and built artifacts; all tests, probes, and benchmarks ran on `node1`–`node4`
under `~/Downloads/TTDD`.

The current change starts at `63bf93c1` and is published as `50f08e01`. It does not modify `Vendor/TB4Net/`,
use a TCP/UDP fallback, change model tolerances, or run production inference.
The tested executables are diagnostic artifacts, not a replacement of the
installed production `bin/ttdd`.

## Fixed mechanisms

### Bounded bulk sender

Previously, one multi-frame send emitted every DATA/PARITY packet before waiting
for DONE. A 1–4 MiB burst could exceed the receiver's 512 KiB BPF buffer, causing
heavy NACK replay and FEC recovery.

The sender now transmits at most 32 DATA packets per window at the production
`fecK = 16`, with two complete FEC stripes per window. Other FEC sizes use a
whole-stripe-aligned window; non-power-of-two sizes cannot split a stripe across
window boundaries. An indexed FIN carries the window start, exclusive end, and
serial. The receiver scans only that window and returns an indexed NACK carrying
missing packet indices, or a zero-count NACK as window credit. The sender accepts
only the current transfer and range, rejects stale/duplicate advancement, and
selectively replays reported losses. Lost FIN, READY, NACK/credit, and DONE frames
are covered by the existing deadline-bounded retry paths. Final SHA-256/DONE
integrity is unchanged.

Messages of at most 32 packets retain the original wire path. No flush, window
wait, or additional control frame was added to steady-state 10 KiB collectives.
Windowed FIN/NACK requires matching builds on all ranks; it is not a
rolling-upgrade protocol.

### Explicit startup synchronization and acknowledgement

The direct-duplex probe originally sent immediately after local channel creation.
Independent SSH launch skew could leave a peer unopened, and returning after the
first inline write allowed the probe to enter receive without knowing that DONE
had arrived. `TTDD_PROBE_SETTLE_US` masked this with an arbitrary delay.

The probe now supports `--start-stdin`: both channels are opened first, every
rank reports `stage=ready`, and the orchestrator releases all ranks with `S` over
their existing SSH stdin streams. No new connection, sleep, or larger transfer
deadline is used. Both duplex sends then wait for their inline DONE barriers
before receive. Production performs the same flush after the initial handshake
advertisement and after the relay vote, not in steady-state collectives.

## Tested artifacts

| Artifact | SHA-256 |
| --- | --- |
| `ttdd` release CLI | `abb5e581d8cdc6cc08635534c737367b9afe19d55a383ada09979ef14874180a` |
| `ttdd-swift-saturation` | `7d8b31d7e0de53534f524e9445ea689b228a327e88e7226e0efd24dbbb2ed88b` |
| `tb4net-layer-probe` | `69264a0b7d39f408df7eeb921275748884b6764c52a53b11558ba494b6739df7` |
| `tb4net-saturation` | `233efbb22f9ed81d4b624419535aa523475db2f8f9415dc58d0ff93998364a87` |

All four nodes had the expected MTU-9000 direct Thunderbolt endpoints, zero
swap, and no existing transport test processes before deployment.

## Unit and fault-injection suites on node4

| Suite | Result |
| --- | --- |
| `TB4NetTests` | **49 executed, 2 skipped, 0 failures** |
| `TB4NetSwiftTests` | **23 executed, 0 failures** |
| `TransportTests`, default FP16 wire | **21 executed, 0 failures** |
| `TransportTests`, `TTDD_RING_FP32=1` | **21 executed, 0 failures** |

The two skips are source-inventory tests when only a test bundle is present.
New regressions cover exact 32/33-packet boundaries, multi-window lossless
transfer, first/middle/final-window loss, non-power-of-two FEC stripe alignment,
lost FIN/NACK/credit/READY/DONE, duplicate credit, simultaneous opposite-direction
large sends, and timeout/close after a scripted peer sends READY and an indexed
FIN is observed. The non-power-of-two FEC test failed with a digest error before
stripe-aligned windows were implemented.

## Ring benchmark matrix

`ttdd bench-ring` performs a two-hop FP32 all-reduce and two-hop all-gather per
round and verifies every output. Sent/received and recovery counters are summed
across all four ranks and both links.

| Payload | Rounds | Sent / received | Window credits | Retransmits | FEC | Errors | Result |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 B | 200 | 4,920 / 4,920 | 0 | 0 | 0 | 0 | exact |
| 64 B | 200 | 4,920 / 4,920 | 0 | 0 | 0 | 0 | exact |
| 1,280 B | 120 | 3,000 / 3,000 | 0 | 0 | 0 | 0 | exact |
| 8,800 B (inline maximum) | 80 | 2,040 / 2,040 | 0 | 0 | 0 | 0 | exact |
| 8,804 B (first multi-frame) | 80 | 2,720 / 2,720 | 0 | 0 | 0 | 0 | exact |
| 10,240 B pre/post large runs | 200 each | 5,740 / 5,740 each | 0 | 0 | 0 | 0 | exact |
| 65,536 B | 80 | 2,040 / 2,040 | 0 | 0 | 0 | 0 | exact |
| 1 MiB | 40 | 1,080 / 1,080 | 3,240 | **0** | **0** | 0 | exact |
| 4 MiB | 16 | 504 / 504 | 7,056 | **0** | **0** | 0 | exact |
| 10,240 B repeated case | 100 | 2,940 / 2,940 | 0 | 0 | 0 | 0 | exact |

The earlier 1 MiB runs produced 351–474 retransmits and the 4 MiB runs produced
33,079–40,410 retransmits. Both sizes now complete with zero recovery events.
Their current p50 collective times are approximately 15.0 ms at 1 MiB and
61.3–62.1 ms at 4 MiB.

The 10 KiB pre/post medians stayed in the same range: reduce 154.959–161.916 µs
before and 155.250–161.083 µs after; gather 359.000–363.458 µs before and
350.500–356.000 µs after. Window credits remain zero on this path.

Six clean-revision interleaved pairs also compared old `04077be9…` with the new
`abb5e581…` executable on all four nodes. Every arm was exact with zero recovery
and errors. Mean new−old p50 deltas were **+2.385 µs reduce** and **+0.802 µs
gather**, with mixed directions and no material regression:

| Pair | Reduce delta (µs) | Gather delta (µs) |
| ---: | ---: | ---: |
| 1 | +11.125 | −3.750 |
| 2 | +2.865 | +3.948 |
| 3 | +4.218 | +1.740 |
| 4 | +5.354 | −1.156 |
| 5 | −5.896 | −4.864 |
| 6 | −3.354 | +8.896 |

## Direct-duplex startup

The final probe ran **100/100 synchronized four-rank duplex starts**, all four
ranks exact in every run, with **zero retransmissions and zero protocol errors**.
The 3,000 ms transfer deadline remained unchanged and no settle environment
variable was used. Trace records show peer INLINE → local DONE and local INLINE →
peer DONE on both channels.

This replaces the earlier 6/50 no-settle failure result. Failures observed in
intermediate file-barrier harnesses were coordination failures caused by delayed
release connections or shorter local polling bounds; they are not included as
passing evidence and motivated the existing-SSH-stdin barrier.

## Sustained streaming

Both implementations transferred 1 GiB on every directed link, forward and
reverse. An independent parser compared every sender/receiver SHA-256 pair and
byte count. The common source digest was
`49bc20df15e412a64472421e13fe86ff1c5165e18b2afccf160d4dc19fe68a14`.

| Implementation | Directed streams | Exact SHA-256 pairs | Retries | Result |
| --- | ---: | ---: | ---: | --- |
| C, 65,536-byte chunks | 8 × 1 GiB | 8/8 | **0 retransmits, 0 FEC, 0 errors** | pass |
| Swift, 8,000-byte stop-and-wait chunks | 8 × 1 GiB | 8/8 | 132 recovered retries, 0 failures | pass |

The first Swift attempt lost transfer 1 on link 3 because its runner used a
one-second sleep instead of knowing that all receivers had opened BPF. The Swift
receiver now emits `status=ready` after BPF open and `tools/tb4net_saturation.sh`
waits for all four markers without changing transfer deadlines. The complete
rerun passed in both directions. Swift is an independent diagnostic transport;
the production ring uses the C adapter.

## Fresh production ring starts

The controlled fresh-start gate passed **70/70** four-rank starts. Every accepted
start produced four exact reports with zero retransmissions and zero errors.
There were three separately recorded pre-launch SSH retries; no rank process was
started on a partial connection set. This distinction matters: an initial
uncontrolled 70-start run passed 68 and twice lost node2's SSH banner before its
rank launched, leaving the other ranks to expire normally. Those were control
connection failures, not raw-L2 payload failures.

## Reproduction

Build on the MacBook only:

```bash
swift build --build-tests
swift build -c release
clang -O2 -Wall -Wextra -Werror -I Sources/TB4NetC/include \
  tools/tb4net_layer_probe.c Sources/TB4NetC/TB4NetMessageChannel.c \
  -o .build/tb4net-layer-probe
clang -O2 -Wall -Wextra -Werror -I Sources/TB4NetC/include \
  tools/tb4net_saturation.c Sources/TB4NetC/TB4NetMessageChannel.c \
  -o .build/tb4net-saturation
```

Run each duplex rank with `--rank <0..3> --timeout 3000 --stage duplex-inline
--start-stdin`. Wait for every rank's `stage=ready status=waiting`, then write
`S` through the same process's stdin. Do not use `TTDD_PROBE_SETTLE_US`; it has
been removed.

Raw logs are under `benchmark-results/verify-tb4net-reliability-*`. The historical
probe chronology and earlier raw-L2 host-state investigation remain in
[`2026-12-07-tb4net-layer-probe.md`](2026-12-07-tb4net-layer-probe.md).
