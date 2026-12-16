# ANE lookahead prefetch — Phase 0 go/no-go report (2026-12-16)

> **Follow-up:** the real GPU L+2 predictor was tested and failed; see the
> [final results](2026-12-16-lookahead-prefetch-results.md). The P2 GO below was
> the true-route oracle ceiling, not a predictor result.

Phase 0 measurements for the lookahead-prefetch plan. No ANE predictor was
built. All new runtime behavior is behind opt-in flags; the oracle modes were
used only for measurement. No Phase 1 production predictor was implemented.

## Decisions

| Phase | Gate | Result | Decision |
| --- | --- | --- | --- |
| P1 prefill | perfect-prediction oracle ≥15% lower prefill | **−5.5% mean** (3 cold pairs: −8.8%, +0.7%, −8.3%) | **NO-GO** |
| P1 predictor recall | ≥85% union recall at ≤30% extra bytes | **85.3%** at top-12, **25.6%** extra | gate passed, but prefill ceiling fails |
| P2 decode | oracle ≥3 ms/token improvement | **−4.30 ms/token mean** (3 pairs: −4.43, −3.75, −4.71) | **GO** |

The P1 result stops further prefill-lookahead work. The P2 result supports an
implementation decision for decode deeper lookahead (GPU predictor first); no
Phase 2 predictor or integration was built in this phase. The owner should
review the P2 GO before Phase 2 code starts.

## T0.1 prefill split

Canonical 64-token ChatML prompt, rank 0, cold (`TTDD_PREWARM_EXPERTS=0`) and
warm (second request) under `TTDD_PREFILL_MOE_PROFILE=1`:

| Phase | Cold total ms | Cold mean ms/layer | Warm total ms | Warm mean ms/layer |
| --- | ---: | ---: | ---: | ---: |
| attn | 714.06 | 14.88 | 612.30 | 12.76 |
| ar1 | 185.02 | 3.85 | 222.23 | 4.63 |
| hcRouter | 325.79 | 6.79 | 262.93 | 5.48 |
| reserve | 4.98 | 0.10 | 3.93 | 0.08 |
| **load** | **3,452.17** | **71.92** | **2,118.48** | **44.13** |
| routed | 589.36 | 12.28 | 608.59 | 12.68 |
| shared | 8.28 | 0.17 | 8.19 | 0.17 |
| ar2 | 373.07 | 7.77 | 485.16 | 10.11 |
| hcWrite | 67.48 | 1.41 | 70.09 | 1.46 |

Prefill wall was **5,916.47 ms cold** and **4,628.57 ms warm**, with the same
output digest `9ca1b2705e9e294e355fba5b03a3d1dd` (cold/warm). Load is the
largest component: 58% of cold prefill and 46% of warm prefill.

Per-layer data: [split-chat64-cold-warm.csv](../../benchmark/results/2026-12-16/lookahead-p0/split-chat64-cold-warm.csv).

## T0.2 route recording

`TTDD_PREFILL_ROUTE_RECORD` produced 48 rank-0 JSONL records for the 64-token
prefill batch, including per-token IDs and routing weights. The file is
[route-chat64.jsonl](../../benchmark/results/2026-12-16/lookahead-p0/route-chat64.jsonl).
The recorder is rank-gated, path-contained, buffered, and flushed at prefill
end.

## T0.3 oracle prefetch (prefill ceiling)

A stager read the **recorded true union of layer L+1** directly into the L2
victim cache after layer L's reservation and before its synchronous load.
Three cold, interleaved pairs on the canonical 64-token chat prompt:

| Pair | Control prefill ms | Oracle prefill ms | Delta |
| --- | ---: | ---: | ---: |
| 1 | 5,945.28 | 5,423.24 | −522.04 (−8.8%) |
| 2 | 5,781.58 | 5,821.84 | +40.26 (+0.7%) |
| 3 | 5,908.24 | 5,418.52 | −489.72 (−8.3%) |
| **Mean** | | | **−323.83 (−5.5%)** |

All six runs produced the identical output digest
`9ca1b2705e9e294e355fba5b03a3d1dd`. The gate required a ≥15% mean prefill
reduction; **P1 is NO-GO**. The measured oracle did not reach the ceiling
needed to justify a production predictor.

The oracle did activate: a profiled run showed 1,044 L2 hits versus 0 in the
cold control, with layer 1 and 2 each hitting nearly all prefetched experts.
The L2 has 760 slots and the 64-token layer unions are about 170–271 experts;
later layers did not retain all prefetched entries before demand. A 4-worker
probe did not improve the result, so the failure is not simply worker count.
Long-prompt and warm oracle arms were not run after the canonical P1 stop
condition was reached.

## T0.4 predictor recall

The GPU R0 predictor (router(L+1) applied to layer L's MLP input) was dumped for
the same cold 64-token route set. The offline analyzer reports per-layer and
overall union metrics:

| Top-k per token | Union recall | Precision | Weighted recall | Predicted-unused / actual union bytes |
| ---: | ---: | ---: | ---: | ---: |
| 10 | 80.3% | 81.4% | 94.1% | 18.3% |
| **12** | **85.3%** | 76.9% | 95.6% | **25.6%** |
| 14 | 88.7% | 72.0% | 96.5% | 34.5% |
| 16 | 91.0% | 67.6% | 97.2% | 43.7% |

Top-12 meets the predictor gate (recall ≥85%, extra bytes ≤30%); top-10 fails
recall and top-14/top-16 exceed the extra-byte budget. Byte ratios use the
rank-0 actual union as the miss denominator; for this cold run the actual union
was 5,236,883,456 bytes and the true demand misses equaled the union. This is a
**gate pass**, but it does not override the P1 oracle NO-GO.

The analyzer is [analyze_lookahead_recall.py](../../tools/analyze_lookahead_recall.py);
the full result is [recall-chat64.json](../../benchmark/results/2026-12-16/lookahead-p0/recall-chat64.json).

## T0.5 decode oracle (P2 ceiling)

True decode routes were recorded for the 512-token canonical ChatML run
(511 decode steps, positions 64–574) using `TTDD_DECODE_ROUTE_RECORD`. The
oracle submitted layer L+2's true expert union to the low-priority stager when
layer L's routes were resolved.

| Pair | Control ms/token | Oracle ms/token | Delta |
| --- | ---: | ---: | ---: |
| 1 | 92.81 | 88.38 | −4.43 |
| 2 | 93.15 | 89.40 | −3.75 |
| 3 | 94.85 | 90.14 | −4.71 |
| **Mean** | **93.60** | **89.31** | **−4.30 (−4.6%)** |

All six runs produced the identical 512-token output digest
`64ce904632a003bf6046b72e943798a9`. The mean improvement clears the **3
ms/token** gate in all three pairs. Mechanism counters support the result:
L2 hits rose from a mean of 16,082 to 35,921 per token, and `moeMiss` fell from
24.4 to 12.0 ms/token. **P2 is GO** for a GPU-first deeper-lookahead
implementation; this phase did not measure a real L+2 predictor or build it.

## Caveats

- T0.3/T0.5 use recorded **true** routes (oracle); no predictor is in the loop.
- The P1 oracle is an implementation ceiling, not an exhaustive theoretical
  bound; it used the stager's current L2 protection and I/O scheduling. Both
  the 2-worker default and a 4-worker probe failed the 15% gate.
- T0.5 uses the default (warm) decode run; cold decode and a full cold/warm
  split were not separately paired in this phase.
- No arm showed a preflight-to-postflight swap increase. Absolute swap usage
  was already present and rose between diagnostic runs; peak memory and new
  swap need explicit verification in the next phase/release gate. Existing
  peak-memory headroom remains the ∼100 MiB/node limit in the plan.
- No ANE predictor was built; the phase measured the GPU R0 predictor and the
  oracle ceilings only.

## Implementation inventory

- `TTDD_PREFILL_MOE_PROFILE=1` → `[PREFILL-LAYER ...]` split and
  `PrefillLoadStats` (L1/L2/pool/disk counts).
- `TTDD_PREFILL_ROUTE_RECORD=<path>` → buffered rank-0 route JSONL with weights.
- `LookaheadStager` + `POSIXExpertVictimCache` direct-write/protection API.
- `TTDD_PREFILL_ORACLE=<route file>` → true L+1 L2 prefetch (T0.3).
- `TTDD_PREFILL_PRED_DUMP=<path>` → GPU R0 logits dump (T0.4).
- `TTDD_DECODE_ROUTE_RECORD=<path>` and
  `TTDD_DECODE_ORACLE_L2=<route file>` → decode route truth and L+2 prefetch
  (T0.5).
- Tests: `LookaheadStagerTests`, `PrefillRouteRecorderTests`,
  `PrefillPredictionRecorderTests`, `DecodeRouteRecorderTests`, and the
  `DistributedBackendTests/testPrefillLoadStatsSeparateL2PoolAndDisk` case.
  The targeted release tests passed; the stager tests also passed under Thread
  Sanitizer. SwiftLint is clean on the changed Swift files; the recall analyzer
  tests and Ruff checks pass.
- Benchmark harness: `tools/serve_ab.sh` now supports `TTDD_AB_TWICE=1` for a
  warm second request, and hashes raw-completion reasoning content.

## Evidence

- [Summary JSON](../../benchmark/results/2026-12-16/lookahead-p0/summary.json)
- [Split CSV](../../benchmark/results/2026-12-16/lookahead-p0/split-chat64-cold-warm.csv)
- [T0.1 cold/warm output](../../benchmark/results/2026-12-16/lookahead-p0/prefill-split.out)
- [T0.3 pairs](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-c1.out), [c2](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-c2.out), [c3](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-c3.out), [o1](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-o1.out), [o2](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-o2.out), [o3](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-o3.out), [profiled oracle run](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-profile.out), [per-layer activation](../../benchmark/results/2026-12-16/lookahead-p0/prefill-oracle-profile-layers.txt)
- [T0.4 recall](../../benchmark/results/2026-12-16/lookahead-p0/recall-chat64.json), [predictor dump](../../benchmark/results/2026-12-16/lookahead-p0/pred-chat64.jsonl.gz), [route record](../../benchmark/results/2026-12-16/lookahead-p0/route-chat64.jsonl)
- [T0.5 pairs](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-c1.out), [c2](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-c2.out), [c3](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-c3.out), [o1](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-o1.out), [o2](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-o2.out), [o3](../../benchmark/results/2026-12-16/lookahead-p0/decode-oracle-o3.out), [decode routes](../../benchmark/results/2026-12-16/lookahead-p0/decode-route-512.jsonl.gz)
