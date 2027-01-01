# TTDD V3 Decode Optimizer Leaderboard

_Updated: 2026-12-31 19:05:12 +0100_

| Target | Baseline | Best | Hard target | Gap | Score | Speedup vs baseline | Max abs err / quality | Winning engine / cycle | Status |
|---|---:|---:|---:|---:|---:|---:|---|---|---|
| V3 S1 single-session | 13.905 tok/s | 13.905 tok/s | >=25.0 tok/s | 11.095 | 0.3788 | 1.000x | ppl=True | baseline / cycle 0 | IN_PROGRESS |
| V3 S4-distinct 4-session aggregate | 23.449 tok/s | 23.449 tok/s | >=90.0 tok/s | 66.551 | 0.3788 | 1.000x | quality=True | baseline / cycle 0 | IN_PROGRESS |

Deliverables: `optimized_output/drop_in_files/` and `optimized_output/patches/apply_all_winners.patch`.
