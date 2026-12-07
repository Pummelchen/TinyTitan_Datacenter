# TB4Net ring verification — 2026-12-07

## Scope

Physical four-node verification of the TB4Net raw-L2 message channel and the
`BidirectionalRingTransport` at `main` `0e53730a` (the two local transport
commits `e8844da4` and `0e53730a` included). Tests ran only on `node1`–`node4`;
the MacBook built the artifacts and did not execute model or transport tests.

The matrix covers small inline payloads, the inline/multi-frame boundary,
production-size collectives, large single messages, full-duplex traffic, and
1 GiB streaming. It is a functional and transport-statistics check, not a model
correctness run.

## Tested artifacts

| Artifact | SHA-256 |
| --- | --- |
| `ttdd` release CLI | `04077be9596bae6c3b56d846c4f78fae833a1171f91d08ff0c1f5d35f2d2ef56` |
| `ttdd-swift-l2` | `32ebcc7ef9935391cc957fd3837bc0bb9bf9a48fc08abe1db626b78935889f33` |
| `ttdd-swift-saturation` | `9f97a416e440d1c690d1b51340877f83f227b6f3557ebafe6c7ccf33e2d537da` |
| `tb4net-layer-probe` | `0d509f564b5d2d641136c6bc662bc35b1faac7ff1006e030ec829b04c602912d` |
| `tb4net-saturation` | `568599aad6bed23386958bc3dc6503935f182ada89bdb544f98209ddf8777eea` |

All four nodes reported `macOS 27.2.1`, `0.00M` swap, no stray `ttdd`, `xctest`,
or probe process, world-accessible `/dev/bpf*`, and the expected MTU-9000
direct Thunderbolt `/30` endpoints before the matrix.

## Unit suites on node4

| Suite | Result |
| --- | --- |
| `TB4NetTests` | **36 executed, 2 skipped, 0 failures** |
| `TB4NetSwiftTests` | **23 executed, 0 failures** |
| `TransportTests`, default FP16 wire | **21 executed, 0 failures** |
| `TransportTests`, `TTDD_RING_FP32=1` | **21 executed, 0 failures** |

The two skips are the source-inventory tests when only a test bundle is present
on the node. The earlier baseline failures in the C adapter loopback cases are
not present at this revision.

Two test-contract defects were fixed in this change:

- `allReduceFP32` deliberately uses the FP16 fast path for hidden-vector
  multiples. The old test asserted exact FP32 bits for a 2,560-element vector and
  failed by default. It now computes the FP16-quantized expectation when
  `TTDD_RING_FP32` is unset and exact FP32 bits when it is set.
- A new `count = 1001` test exercises the exact FP32 path for a non-vector
  multiple.
- `TB4NetImportTests` now skips when the compile-time `#filePath` source tree is
  not present, instead of failing on a node-side bundle.
- `tb4net_layer_probe` now accepts `TTDD_PROBE_SETTLE_US` for the direct duplex
  startup check.

## Ring benchmark matrix

`ttdd bench-ring` performs a 2-hop FP32 all-reduce followed by a 2-hop
all-gather every round and verifies every payload. `sent`/`received` are summed
across all four ranks and both links. Any mismatch fails the process.

| Payload | Rounds | Sent / received | Retransmits | FEC recovered | Errors | Result |
| ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 8 B | 200 | 4,920 / 4,920 | 0 | 0 | 0 | exact |
| 64 B | 200 | 4,920 / 4,920 | 0 | 0 | 0 | exact |
| 1,280 B | 120 | 3,000 / 3,000 | 0 | 0 | 0 | exact |
| 8,796 B (inline-4) | 80 | 2,040 / 2,040 | 0 | 0 | 0 | exact |
| 8,800 B (inline max) | 80 | 2,040 / 2,040 | 0 | 0 | 0 | exact |
| 8,804 B (first multi-frame) | 80 | 2,720 / 2,720 | 0 | 0 | 0 | exact |
| 8,832 B | 80–120 | 2,720–4,000 | 0 | 0 | 0 | exact |
| 10,240 B (production) | 120 × 4 runs | 3,500 / 3,500 | 0 | 0 | 0 | exact |
| 65,536 B | 80 | 2,040 / 2,040 | 0 | 0 | 0 | exact |
| 1 MiB | 40 × 4 runs | 1,032 / 1,032 | 351 / 399 / 383 / 474 | 8 / 14 / 15 / 24 | 0 | exact |
| 4 MiB | 16 × 3 runs | 432 / 432 | 40,410 / 37,434 / 33,079 | 423 / 374 / 345 | 0 | exact |

All payloads, including the 4 MiB maximum, produced bit-exact output and zero
protocol errors. The inline/multi-frame boundary at 8,800/8,804 bytes is clean.

### Large-message caveat

A 1 MiB or 4 MiB **single** multi-frame message is data-correct but not
retransmission-free. The sender queues the whole message without a per-message
flow-control window; with the 512 KiB BPF receive buffer, large bursts overflow
and the receiver's NACK path recovers them. This is recovery, not corruption,
but it is expensive: 4 MiB produced ~33–40 k retransmits per run. The retained
pre-`0e53730a` `bin/ttdd` timed out at 1 MiB and 4 MiB with a 60 s deadline; the
current HEAD completes exactly. Production payloads are 10 KiB and below, where
the path is clean.

## Streaming and full-duplex saturation

`tb4net-saturation` was run over all eight directed links simultaneously
(four clockwise and four counter-clockwise).

| Implementation / phase | Bytes | Chunks | SHA-256 | Retransmits / retries | Result |
| --- | ---: | ---: | --- | ---: | --- |
| C, 1 MiB per link | 8 MiB total | 8,000 B | `30e14955…` | 64/link at startup | exact |
| Swift, 1 MiB per link | 8 MiB total | 8,000 B | `30e14955…` | 0 | exact |
| C, 1 GiB per link | 8 GiB total | 65,536 B | `49bc20df…` | **0** | exact |

The 1 GiB C stream completed forward and reverse in roughly 4–6 s per link with
zero retransmissions, zero FEC, zero malformed packets, and matching
sender/receiver SHA-256. This is the strongest sustained-traffic result in the
matrix.

## Layer probe

| Stage | Runs | Result |
| --- | ---: | --- |
| `duplex-inline` with 100 ms settle | 5 | all ranks pass |
| `multiframe-next` / `multiframe-previous` (10,240 B) | 3 each | all ranks pass, zero retransmits |
| `inline-next` (64 B) | 3 | pass |
| `inline-burst` (32 frames) | 3 | pass; retransmits expected while receiver starts |
| `late-inline-peer` | 3 | pass; sender survived a 1 s late peer |
| `inline-burst` with receiver already listening | 1 | pass, **0 retransmits** |

### Direct duplex startup race

The standalone duplex probe originally failed intermittently: 6/50 runs (12%)
timed out with roughly 1,180 inline retransmits, while ranks 1–2 links often
completed. Trace logs showed the affected rank received no frames and all
retries were write-side only. Adding `TTDD_PROBE_SETTLE_US=100000` before the
first send gave **50/50 passes**, and the final 5-run probe set passed. With
25 ms or 50 ms settle the failure returned (1/30 at 50 ms), so the probe needs
about 100 ms for all four BPF receivers to be ready.

This race was **not observed in the production ring start path**:
`ttdd bench-ring` at 10,240 B passed **70/70 fresh four-rank starts** (20 runs
with 20 rounds plus 50 runs with 10 rounds), every run with zero errors. The
production handshake therefore masks or avoids the probe's simultaneous-first-
send condition. The residual risk belongs to the diagnostic's direct-inline
startup, not to the verified steady-state production path.

## Resource and hygiene checks

After the matrix, all four nodes reported:

- `procs = 0` for `ttdd|tb4net|xctest`;
- `bpf = 4` standard devices;
- `vm.swapusage total = 0.00M`;
- no node-side process or file was left running beyond the verification output.

## Verdict

**Data integrity is clean.** Every tested payload and every traffic level
produced exact bytes and zero protocol errors. The production-size path
(8 B–64 KiB, including 10,240 B collectives) is retransmission-free, and the
1 GiB streamed workload is retransmission-free in both directions. Unit suites
are green after the two test-contract fixes.

**It is not literally bug-free under every stress condition.** Two residual
limits are recorded:

1. A single 1–4 MiB multi-frame message recovers correctly but pays heavy
   retransmission/FEC cost because the bulk sender has no pacing window against
   the 512 KiB BPF buffer. Production does not use that shape.
2. The standalone direct-duplex probe needs a ~100 ms startup settle; without
   it, simultaneous first sends can be stranded until timeout. The production
   ring start passed 70/70.

No data corruption, state leak, or swap growth was observed. The next
transport-specific work, if desired, is a bounded sender window or pacing rule
for multi-megabyte single messages, and a startup readiness handshake for the
diagnostic probe. A ready-to-use handover brief for those two items is
[`2026-12-07-tb4net-residual-handover-prompt.md`](2026-12-07-tb4net-residual-handover-prompt.md).

## Reproduction

Build on the MacBook only:

```bash
swift build -c release
clang -O2 -Wall -Wextra -Werror -I Sources/TB4NetC/include \
  tools/tb4net_layer_probe.c Sources/TB4NetC/TB4NetMessageChannel.c \
  -o .build/tb4net-layer-probe
clang -O2 -Wall -Wextra -Werror -I Sources/TB4NetC/include \
  tools/tb4net_saturation.c Sources/TB4NetC/TB4NetMessageChannel.c \
  -o .build/tb4net-saturation
```

Deploy the binaries and XCTest bundles under
`~/Downloads/TTDD/.runtime/verify-0e53730a` on the nodes, then run the ring
matrix, the saturation tool, and the probe stages with the commands preserved in
the verification logs. The direct duplex stage should be run as:

```bash
TTDD_PROBE_SETTLE_US=100000 ./tb4net-layer-probe \
  --rank <0..3> --timeout 5000 --stage duplex-inline
```
