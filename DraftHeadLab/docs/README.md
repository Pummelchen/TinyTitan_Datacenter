# docs/ — design notes and metric definitions

Outputs of the Phase 0 design tasks land here. The wiki page `Draft-Head-Training.md`
remains the plan of record; these files are the working artifacts it references.

- `design/` — **DHT-23 design note** (interface strategy (a)/(b), init strategy PD-13,
  supervision options with measured cost, loss/sampling-mode alignment, tap layers,
  K-cap analysis PD-12, stepTime(K, acceptance) model). Written after DHT-04
  definitions+harness, before any Phase 1 pipeline build (wiki §9 explicit order).
- `metrics.md` (to be created by DHT-04) — pinned metric definitions: per-token p vs
  per-step accept count, bonus-token inclusion, greedy vs stochastic min_p, K vs K+1
  emission convention, cache-state stamping, val/test split policy (anti-Goodhart §19-E).
