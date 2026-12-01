# TB4Net adapter latency investigation — 2026-12-01

## Finding

The fixed collective latency is dominated by serialized adapter control exchanges. Each two-hop collective performs parallel first-hop sends followed by a dependent second-hop send. Every message-channel send currently pays START/READY and FIN/DONE control sequences. Swift frame processing is not the millisecond-scale bottleneck.

Instrumented per-send averages over 20 measured rounds plus 3 warmups:

| Stage | 8 B, four paired batches | 10 KiB, one batch |
| --- | ---: | ---: |
| Setup/SHA-256 | 5.746 µs | 17.772 µs |
| START/READY wait | 321.408 µs | 369.368 µs |
| DATA/parity sending | 73.689 µs | 132.000 µs |
| FIN/DONE wait | 278.171 µs | 335.322 µs |
| Complete C send | 679.014 µs | 854.462 µs |
| Swift `sendFrame` total | 681.878 µs | 859.923 µs |
| Swift frame-processing increment | 2.864 µs | 5.461 µs |
| Inbound START→READY setup | 28.755 µs | 33.560 µs |

READY and DONE waits accounted for approximately 90% of instrumented 8 B collective latency. Direct-neighbor ICMP averages were 0.655–0.845 ms with zero loss; this supports a fixed stack/link contribution but is not a substitute for UDP control timing.

A queue-timestamp run measured 57.388 µs per actual wakeup sample (526 samples), or 54.685 µs across all 552 receives including already-queued receives. Receive totals elsewhere include collective dependencies and must not be interpreted as pure wakeup cost.

## Rejected condition-variable experiment

Separate inbound/outbound condition variables reduced redundant control packets but did not reproduce a latency win. Mean latency over four ranks and both collectives:

| Pair | Official A | Timing-only B | Split-condition C | C−B |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 1,315.077 µs | 1,363.339 µs | 1,583.303 µs | +219.964 µs |
| 2 | 1,384.761 µs | 1,685.348 µs | 1,401.967 µs | −283.381 µs |
| 3 | 1,532.253 µs | 1,612.778 µs | 1,542.114 µs | −70.664 µs |
| 4 | 1,314.246 µs | 1,402.882 µs | 1,576.321 µs | +173.440 µs |

Mean C−B was **+9.840 µs**, with two positive and two negative pairs. The final official drift check was 1,490.437 µs. Therefore the split-condition change was rejected and removed despite reducing redundant activity.

Across 552 successful sends, timing-only B produced START 668–695, FIN 878–975, READY 666–693, DONE 1,428–1,528; split-condition C produced START 552, FIN 552, READY 549, DONE 1,098–1,099. All runs passed exact all-reduce/all-gather output checks with zero errors, data retransmissions, and NACKs.

## Next experiment

For the current fixed single-lane channel, READY supplies no lane route. Initial DATA may be able to follow START immediately if inbound allocation and duplicate/reordering/loss handling are made explicit. DONE must retain its exact integrity-acknowledgment role. This requires focused fault tests and paired release measurements; it is not an adopted optimization.

No TB4Net core protocol, pacing, FEC, ARQ, or retry algorithm was changed. Temporary instrumentation was removed, and the official node binary remained `a3f1b21c…220db9`. Experimental artifacts stayed under contained node `Downloads/TTDD/latency-investigation-*` directories. Raw results are gitignored under `benchmark-results/latency-investigation/`.

## Rejected early-data prototype

A bounded provisional-inbound implementation accepted DATA/parity before START while retaining DONE integrity acknowledgment. After correcting an ASan-found parity allocation bug, node1 passed 5/5 focused early-data tests, 3/3 recovery tests, and 5/5 ring benchmark tests. However, the existing induced data+parity loss case reported two retransmissions instead of one; interleaved candidate failure rates were 2/5, then 4/10 after a broadcast variant, while baseline remained 0/5 and 0/10.

This exposed a timing-sensitive duplicate-NACK/retransmission interaction. Further repair would require speculative ARQ/retry scheduling changes, which are outside the authorized invariant-preserving experiment. The prototype and its intentionally failing test were removed. No production diff, release performance result, or model workload remains. Failure/ASan logs are contained under node1 `Downloads/TTDD/early-data-*`.
