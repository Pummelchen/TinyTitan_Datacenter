# Handover prompt — residual TB4Net issues

> **Resolved in `50f08e01`:** the current implementation adds bounded, FEC-stripe-aligned bulk windows with indexed FIN/NACK credit and replaces the duplex sleep with explicit synchronization plus inline DONE barriers. The original handover is retained below as the historical requirement. Current evidence and reproduction commands are in [`2026-12-07-tb4net-verification.md`](2026-12-07-tb4net-verification.md).

You are taking over **TinyTitan Datacenter (TTDD)** at
`/Users/andreborchert/Downloads/TinyTitan_Datacenter`, branch `main`, after
commit `1e93926e` (verification commit `258a17e9`). Read `AGENTS.md`, then
[`2026-12-07-tb4net-verification.md`](2026-12-07-tb4net-verification.md).

## What is already fixed

The production TB4Net raw-L2 data path is qualified:

- exact 8 B–64 KiB ring payloads, including the 8,800/8,804-byte inline
  boundary and the 10,240-byte production collective;
- zero retransmissions, zero FEC, zero protocol errors at production sizes;
- 1 GiB per link over all eight directed TB4Net links, forward and reverse,
  with zero retransmissions and matching sender/receiver SHA-256;
- **70/70 fresh four-rank ring starts** passed;
- unit suites green: TB4Net 36 executed / 2 skipped / 0 failures, Swift 23/23,
  Transport 21/21 default FP16 and 21/21 `TTDD_RING_FP32=1`.

The earlier C-adapter loopback failures are gone.

## What is not fixed

“Fixed” does **not** mean every payload size and every startup pattern is clean.
Two limitations remain.

### A. Single 1–4 MiB multi-frame messages retransmit heavily

A single 1 MiB or 4 MiB message is **data-correct** but not
retransmission-free.

Measured at `0e53730a`:

| Payload | Rounds | Retransmits | FEC recovered | Errors |
| ---: | ---: | ---: | ---: | ---: |
| 1 MiB | 40 × 4 runs | 351 / 399 / 383 / 474 | 8 / 14 / 15 / 24 | 0 |
| 4 MiB | 16 × 3 runs | 40,410 / 37,434 / 33,079 | 423 / 374 / 345 | 0 |

The bulk sender transmits the whole multi-frame message before waiting for DONE.
The receiver's 512 KiB BPF buffer overflows under a 1–4 MiB burst; the receiver
NACKs missing packets and the sender replays them. Recovery works, but the cost
is high. The retained pre-`0e53730a` `bin/ttdd` timed out at 1 MiB and 4 MiB
with a 60 s deadline; the current HEAD completes exactly.

Relevant code:

- `Sources/TB4NetC/TB4NetMessageChannel.c`
  - `wt_transmit_packets` (bulk send loop)
  - `wt_handle_nack` (replay)
  - `WTB4_L2_READ_BUFFER` (512 KiB)
  - `wt_service_receiver_timers`
- `Sources/TB4Net/TB4NetRingBenchmark.swift` (verifies every round)
- `tools/tb4net_saturation.c` (streaming control)

Required decision: either implement a bounded sender window/pacing rule that
keeps a 4 MiB message retransmission-free without hurting the 10 KiB latency
path, or define and document a hard supported single-message size. Do not just
raise the BPF buffer without measuring.

### B. Direct-duplex probe has a startup race

`tb4net_layer_probe --stage duplex-inline`, which starts four ranks
simultaneously and immediately sends one inline message in both directions,
fails intermittently.

Measured:

- without a settle: **6/50 failed** (~12%), each timeout with ~1,180 inline
  retransmits; trace showed the affected rank received no frames and only
  write-side retries;
- `TTDD_PROBE_SETTLE_US=100000`: **50/50 passed**;
- 25 ms/50 ms settle still produced occasional failures;
- production `ttdd bench-ring` startup: **70/70 passed**.

This looks like a startup/readiness race in the diagnostic’s simultaneous
first send, not a production steady-state data failure. It is currently masked
with a test-only environment settle. That is not a root-cause fix.

Relevant code:

- `tools/tb4net_layer_probe.c` (`run_duplex`, `TTDD_PROBE_SETTLE_US`)
- `Sources/TB4NetC/TB4NetMessageChannel.c`
  - `wt_enqueue_inline_tx_parts`
  - `wt_service_receiver_timers`
  - `wt_receiver_main`
  - `wt_handle_inline` / DONE handling

Required outcome: identify whether the failure is BPF open/readiness, inline
ACK/DONE timing, receiver-thread scheduling, or a probe synchronization defect.
Fix the mechanism or add an explicit readiness handshake; do not leave an
unconditional sleep in production and do not hide the race by increasing the
probe timeout.

## Constraints

- Build on the MacBook; run tests, probes, and benchmarks only on `node1`–`node4`
  under `~/Downloads/TTDD`.
- TB4Net raw L2 is the only production transport. No TCP/UDP/Wi-Fi/LAN/USB
  fallback. Do not modify `Vendor/TB4Net/`.
- Preserve exact payloads and frozen model parity. No tolerance changes, no CPU
  compute, no decode/MTP ANE activation.
- Do not regress the production 10 KiB collective latency or the 1 GiB stream
  result.
- Never `pkill` ranks mid-run.
- Commit completed work to `main`, then update the wiki tracker and News.

## Deliverables

1. Root-cause evidence for both limitations (trace, statistics, timing).
2. A proper fix or an explicit, measured supported-size boundary for A.
3. A readiness/synchronization fix for B, with the sleep removed or made
   unnecessary.
4. Red/green regression tests for both.
5. A physical matrix rerun on all four nodes: 8 B, 64 B, 1,280 B, 8,800 B,
   8,804 B, 10,240 B, 65,536 B, 1 MiB, 4 MiB, 1 GiB streaming, plus 70 fresh
   ring starts. Exact bytes, zero errors, zero swap, no BPF/process leaks.
6. Updated verification report, wiki tracker, and News entry.

If a proper fix would add unacceptable production latency or risk, stop and
present the measured trade-off rather than shipping a quick fix.
