# TTDD 12 tok/s decode campaign — 2026-12-08

## Scope and target

The workload is the 13-token prompt `difference swift vs c++ in detail in 10 chapters'`,
128 generated tokens, four M2 nodes, the exact hybrid package, C99 TB4Net raw L2,
LZMESH disabled, and a 3,392-slot cache budget (4,070 dual-stride slots). The target
is at least 12 tok/s, equivalent to at most 83.33 ms/token. Every candidate must
preserve the response SHA-256
`5656152aa06a22eb259937da4cb8d628d2cc50f08e3747aba5bb213f5956ea42` and improve
both order-alternating pairs before adoption.

The starting result was 94.51 ms/token (10.58 tok/s), 2.280 s client TTFT, and no
new swap. Fast-path attribution measured approximately 18.4 ms GDN, 6.6 ms QSA,
13.0 ms router, 8.5 ms hit-path MoE, 22–24 ms miss-path MoE, and 20–21 ms combined
ring collectives per token. A production stack sample confirmed direct NVMe waits
on miss layers and GPU completion waits on GDN. The separate `TTDD_GPU_PROFILE=1`
path changes execution and is not treated as an unmodified fast-path wall profile.

## Rejected or inconclusive candidates

| Candidate | Paired result and decision |
| --- | --- |
| Fused HC up/mix | Slower in both pairs; rejected. |
| Metal command-buffer status spin | Slower in both pairs; rejected. |
| MoE down SRAM | Slower in pair 1 and only 0.04 ms/token faster in pair 2; rejected. |
| GDN Vec4 | Pair 1 lost 2.11 ms/token and pair 2 gained 2.80; GDN itself slowed in both; rejected. |
| User-interactive prefetch QoS | Mixed directions and unchanged counters; rejected. |
| Q8 register-only kernel at K=10,240 | Slower by 6.57 and 3.40 ms/token; rejected. |
| Prefetch depth 6 instead of 4 | Slower by 0.53 and 1.13 ms/token; miss layers stayed near 21/token; rejected. |
| Q8 SRAM four-row kernel | Pair 1 lost 5.54 ms/token and pair 2 gained 0.93; rejected. |
| Eight demand-NVMe workers | Initial two wins reversed under candidate-first order; NVMe timing stayed unchanged; reverted. |
| Independent speculative-router queue (`TTDD_SPEC_QUEUE=1`) | Conclusively rejected: candidate lost 10.24 ms/token in pair 1 (87.32→97.56) and 5.76 in candidate-first pair 2 (96.42→90.66 control). Hit-path MoE rose about 3 ms/token; TTFT was mixed. Exact output and unchanged swap. |
| BPF spin 5,000 µs | Pair 1 gained 1.22 ms/token but pair 2 lost 3.10; rejected. |
| BPF spin 1,000 µs | Won the first ordering, but candidate-first confirmation produced a 1.57 ms/token loss and a 0.86 ms/token gain. Rejected. |
| Piggybacked inline ACKs at 2,500 µs spin | Pair 1 lost 0.75 ms/token and pair 2 gained 1.08; rejected. |
| Fast-path temporal prefetch, one candidate/layer | Lost 7.15 and 4.83 ms/token; hit-path MoE rose from about 7.7–7.9 to 13.1 ms/token. Production and test changes were reverted after a red/green fixture regression proved activation. |
| P-core pinning disabled | Pair 1 was neutral (+0.06 ms/token), but pair 2 lost 4.91 ms/token; rejected. |
| Fused hit-path speculative-router command buffer | The valid pair lost 7.11 ms/token and hit-path MoE rose to 12.47 ms; the other candidate did not start because of an SSH preflight failure. Rejected without adoption. |
| Q8 SXH exact-FP16 projections | Lost 4.81 and 3.53 ms/token; rejected. |
| MoE four-row SXH gate/up | Pair 1 lost 4.46 ms/token and pair 2 gained 0.81; rejected. |
| Full Q8 register-only kernel including LM head | Pair 1 lost 4.08 ms/token and pair 2 lost 0.27; rejected. |
| No-SRAM GDN recurrence | Lost 1.45 and 4.65 ms/token; rejected. |
| Two-layer speculative-router lookahead | Lost 17.04 and 18.81 ms/token; scheduled reads doubled and miss layers increased. Rejected. |
| Fused PLE plus GDN1 | Lost 1.39 and 0.21 ms/token and changed cache-hit behavior; rejected despite matching response bytes. |
| Pre-encode next layer before miss-path NVMe waits | Pair 1 gained 1.11 ms/token but pair 2 lost 1.60; miss-path time was unchanged. Reverted. |
| QSA batch 16 / batch 8 | Batch 16 mixed (+4.41/−2.72 ms/token); batch 8 lost 0.64 and 2.53 ms/token. Both reverted. |
| QSA four-dimension value update | Pair 1 gained 4.77 ms/token but pair 2 was neutral and QSA was not consistently faster; reverted. |
| SRAM+Vec4 GDN hybrid | Passed its CPU oracle after fixing lane-indexed cache storage, but long-window and reverse-order evidence did not establish a durable win; reverted. |
| Event-gated early router commit | Router time improved slightly, but pair 1 was neutral and pair 2 lost 1.62 ms/token. Implementation and regression reverted. |
| Speculative router disabled | Lost 25.52 and 29.76 ms/token; miss layers rose to 31.8/token and miss-path MoE doubled. Rejected; speculation is load-bearing. |
| Prefetch depth 2 instead of 4 | Pair 1 gained 3.38 ms/token but pair 2 lost 0.21; scheduled reads fell to 7,183 while miss layers rose slightly. Rejected under the both-pairs rule. |
| Prefetch depth 3 instead of 4 | Won the first ordering, but candidate-first confirmation produced a 0.02 ms/token tie and a 1.31 ms/token loss. Rejected under the both-pairs rule. |
| Cache budget 3,648 instead of 3,392 | Lost 3.05 and 4.76 ms/token despite 872 fewer rank0 misses; GDN and ring costs rose. TTFT was worse in both pairs. Exact output and unchanged swap; rejected. |
| Asynchronous Metal completion-handler harvest (`TTDD_SYNC_CB_HARVEST=0`) | Pair 1 won 0.26 ms/token (91.12→90.86), but candidate-first pair 2 lost 0.21 (88.53→88.32). TTFT was mixed, counters were unchanged, all outputs matched, and swap stayed unchanged. Rejected. |

The demand-worker experiment completed a red/green unit-test cycle, but its source
and test changes were removed after the reverse-order falsification. No rejected
kernel or prefetch setting became a default.

## Adopted BPF receiver spin

Current stall recovery previously changed the default BPF spin window to zero.
A clean two-pair A/B compared that zero-spin default with
`TTDD_BPF_SPIN_US=2500`, using the same binary on all ranks.

| Pair | Control | 2,500 µs spin | Candidate tok/s |
| --- | ---: | ---: | ---: |
| 1 | 96.08 ms/token | 88.92 ms/token | 11.25 |
| 2 | 96.09 ms/token | 87.88 ms/token | 11.38 |

Attention ring time fell from 9.76 to 6.78 ms/token in pair 1 and from 8.96 to
5.91 ms/token in pair 2. MoE ring time fell from 12.91 to 9.72 and from 12.80 to
9.34 ms/token respectively. Both outputs matched the frozen hash. Client TTFT fell
from 2.2113 to 2.1886 seconds in pair 1 and from 2.2042 to 2.1792 seconds in pair 2;
TTFT remains secondary. After making 2,500 µs the default, two no-override controls
measured 88.42 ms/token (11.31 tok/s) and 87.94 ms/token (11.37 tok/s), confirming the
default rather than relying only on the environment-overridden candidate.

The 2,500 µs window is therefore adopted as the default, retaining
`TTDD_BPF_SPIN_US=0` as an explicit opt-out. Its regression was changed from
expecting zero to requiring 2,500 µs and was red before the C change and green
after it. TB4NetTests passed 55 executed with 2 skipped and no failures;
TransportTests passed 22/22 in both FP16 and FP32 wire modes on node1.

The paired candidates leave 4.55–5.59 ms/token to the 83.33 ms/token target;
the two default-only confirmations leave 4.61 and 5.09 ms/token. Further tuning
and final resource/transport verification remain open until a real four-node run
reaches at least 12 tok/s.

## Metal trace and longer-window evidence

Opt-in `TTDD_METAL_TRACE_LABELS=1` labels the fast-path GDN, QSA, MoE, speculative,
and final command buffers without changing the router label contract. A five-second
attached Metal System Trace on node1 confirmed the command-level distribution,
including approximately 2.03 ms/token for the final LM-head command. The M2 driver
rejected the optional Shader Timeline counter profile as unsupported, so no
instruction-level claim is made. Trace-run wall time is discarded because tracing
slowed execution.

A corrected XML join resolves reused narrative references before matching GPU command
IDs. Over 55 traced tokens, GPU busy time per token is 13.97 ms for GDN (including the
separate layer-0/1 commands), 8.38 ms for router+shared, 5.61 ms for QSA, 4.98 ms for
speculative routers, 2.03 ms for the final LM head, 6.02 ms for hit-path MoE, and
5.27 ms for the two miss-path MoE commands. Submission-to-GPU timestamps include
intentional pre-encoding and are not treated as queue waits. Encoder durations are
only about 15–20 µs/command, ruling out large command-encoding overhead. These are
GPU occupancy measurements, not additive wall-time stages.

The 3,648-slot experiment used the same deployed binary and frozen 128-token request.
Rank0 hits rose from 50,828 to 51,700 out of 60,960 and miss-path MoE fell by about
2.5 ms/token, but paired wall times moved 90.79→93.84 and 93.17→88.41 ms/token when
ordered A/B then B/A. Thus the candidate lost by 3.05 ms/token in pair 1 and 4.76 in
pair 2. Client TTFT moved 2.2384→2.2493 and 2.2810→2.1918 seconds respectively. All
four outputs matched SHA-256 `5656152a…ea42`; swap usage was unchanged on every node.
The 3,392 budget remains the default.

A separate 512-token comparison retained identical output SHA-256
`ec646151f9350fef65b8d506fb078d1f82c8ffdf7662f35c1fb71c723fd52c0a`, but ran at
only 10.21–10.37 tok/s as misses and QSA context work increased. This is additional
negative evidence, not a qualified 12 tok/s result.

## Serving callback exclusion

The OpenAI serving path does not synchronously detokenize or write to the client from
the decode loop. `ServeCommand.executeRequest` calls `onToken`, which performs a lock
check and dispatches detokenization/SSE emission to `ttdd.serve.sse`; socket writes
therefore cannot backpressure individual decode steps. A node1 proxy microbenchmark
of the same lock/check/async-enqueue pattern took 237.708 µs for 128 tokens, or
1.857 µs/token. This is about 0.04% of the remaining 4.61 ms/token target gap, so
serving-callback overhead is excluded as a material decode target. No serving change
is justified by this measurement.

## BPF spin refinement microbenchmark

An interleaved four-rank 10 KiB ring sweep compared 2,000, 2,500, and 3,000 µs in
A/B/C/C/B/A order, with 120 measured rounds per arm and the same
`ttdd-bpf-spin-default` binary (`f2eab63e…`) on every node. Mean rank p50 values were:

| Spin | Round | All-reduce p50 | All-gather p50 | Errors / retransmits / FEC |
| ---: | --- | ---: | ---: | ---: |
| 2,000 µs | A | 179.146 µs | 389.677 µs | 0 / 0 / 0 |
| 2,000 µs | B | 180.083 µs | 397.521 µs | 0 / 0 / 0 |
| 2,500 µs | A | 179.167 µs | 393.760 µs | 0 / 0 / 0 |
| 2,500 µs | B | 183.896 µs | 387.552 µs | 0 / 0 / 0 |
| 3,000 µs | A | 191.260 µs | 390.917 µs | 0 / 0 / 0 |
| 3,000 µs | B | 184.969 µs | 385.219 µs | 0 / 0 / 0 |

The sub-5 µs differences are not a repeatable win in both operations, and 3,000 µs
does not improve all-reduce. The adopted 2,500 µs default stays unchanged; no model
A/B is warranted by this sweep. A latest four-rank fast-audit control also confirmed
balanced ranks at 90.00 ms/token, with no rank straggler to pursue.

## Per-layer miss audit checkpoint

`TTDD_FAST_AUDIT=1` now appends nonzero `layerMiss=layer:count` totals to the existing
fast-audit line. The counters are recorded only in the fast-audit path and do not alter
routing or cache decisions. The new snapshot regression was red before implementation
and green afterward; the release build passes on node1. The full
`DistributedLayerExecutorTests` filter executed 15 tests: the new test and 13 others
passed, while `testFourLoopbackTransportAdaptersReduceDistinctNonassociativeInputs`
and `testRankDivergentMoEOverflowCoordinatesAllReduceFailureTrace` failed in unrelated
loopback/non-finite transport assertions. No physical model run or new decode result
was taken for this diagnostic checkpoint before the owner stopped the session.
