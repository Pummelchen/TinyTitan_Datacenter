# Cache-capacity paired A/B (K=0)

**Verdict: B (3200 slots) INCONCLUSIVE.** required runs 5, 6, and 7 are incomplete after transport failures; the two valid paired deltas reverse direction and their mean is within the 0.119414 tok/s repeat span.

Configuration: attested `9676ca14` binary on all four nodes; 256-token prompt; 64 tokens; warmup 16; 47 measured steps; A=2240 and B=3200 slots in A,B,A,B,A,B,A order. This experiment did not edit tracked source; a tracked `tools/analyze_cache_capacity_ab.py` modification not made by the experiment appeared during the run and is recorded in the JSON.

The primary statistic is the interleaved B−A change in `decodeMeasurement.slowestRankTokensPerSecond`. B is eligible to win only when all three deltas are positive and their mean exceeds 0.119414 tok/s, with exact output invariance and complete zero-swap evidence.

| Run | Arm | Slots | Slowest-rank tok/s | Max wall ms/step | Mean experts.load s | Max footprint bytes | 47/47 | Zero swap/pages |
|---:|:---:|---:|---:|---:|---:|---:|:---:|:---:|
| 1 | A | 2240 | 2.419679 | 413.278 | 15.450319 | 4269592128 | yes | yes |
| 2 | B | 3200 | 2.536118 | 394.303 | 12.251296 | 5069475992 | yes | yes |
| 3 | A | 2240 | 2.455349 | 407.274 | 15.383136 | 4258238040 | yes | yes |
| 4 | B | 3200 | 2.303038 | 434.209 | 12.228405 | 5071687808 | yes | yes |

| Pair | B−A tok/s | B−A % | B−A max wall ms/step | B−A experts.load s | B−A max footprint bytes |
|---|---:|---:|---:|---:|---:|
| 1→2 | +0.116438 | +4.812% | -18.974 | -3.199023 | +799883864 |
| 3→4 | -0.152311 | -6.203% | +26.935 | -3.154730 | +813449768 |

Mean paired delta: **-0.017936 tok/s**.
Observed A repeat span: **0.035669 tok/s**; known decision span: **0.119414 tok/s**.

## Correctness and raw evidence

- Exact within-run rank token match: `True`; exact cross-capacity token match: `True`.
- Validated runs have complete windows, zero initial/final swap, zero `hostPagesSwappedOut`, and footprints ≤ 5368709120 bytes/node: `True`; full seven-run evidence set valid: `False`.
- B adds 802160640 bytes (765 MiB) of expert slots per node before other footprint variation.
- The companion JSON contains the exact 64-token array, footprint, `experts.load`, measured wall time, initial/final swap, `hostPagesSwappedOut`, and runDigest for every run/rank, plus raw JSON/log paths.
- Orchestration logs: `.runtime/agents/cache-capacity-ab/orchestration-attempt1.log`, `orchestration-resume.log`, `orchestration-run3-retry.log`, and `orchestration-run5-retry.log` in the same directory; initial preflight: `.runtime/agents/cache-capacity-ab/preflight-probe.log`.
- Incomplete runs: `[{"run": 5, "arm": "a", "cacheCapacity": 2240, "reason": "missing validated run summary"}, {"run": 6, "arm": "b", "cacheCapacity": 3200, "reason": "missing validated run summary"}, {"run": 7, "arm": "a", "cacheCapacity": 2240, "reason": "missing validated run summary"}]`.
- Incomplete attempts (raw paths are in the companion JSON): `[{"run": 2, "arm": "b", "cacheCapacity": 3200, "attempt": 1, "reason": "transport/execution failure before a valid result JSON; superseded by a separately labeled validated retry"}, {"run": 3, "arm": "a", "cacheCapacity": 2240, "attempt": 1, "reason": "transport/execution failure before a valid result JSON; superseded by a separately labeled validated retry"}, {"run": 5, "arm": "a", "cacheCapacity": 2240, "attempt": 1, "reason": "transport/execution failure before a valid result JSON; required run remains incomplete"}, {"run": 5, "arm": "a", "cacheCapacity": 2240, "attempt": 2, "reason": "transport/execution failure before a valid result JSON; required run remains incomplete"}]`.

Shared exact 64-token array (all validated runs/ranks):

`[5513, 6, 220, 220, 104980, 109120, 112723, 271, 248068, 198, 760, 1156, 369, 9859, 728, 1092, 264, 1248, 886, 314, 7132, 36412, 1414, 3254, 13, 6558, 728, 22903, 411, 1414, 15060, 13, 271, 21765, 506, 279, 1414, 11, 424, 7701, 310, 381, 264, 6379, 4055, 492, 22026, 314, 5587, 494, 5081, 4237, 5757, 321, 15005, 9238, 3658, 440, 15019, 3665, 11, 4055, 4105, 11]`
