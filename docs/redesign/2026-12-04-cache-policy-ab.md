# Expert-cache policy A/B — frequency/aging rejected (2026-12-04)

**Verdict: rejected; LRU remains the production policy.** The candidate improved `experts.load` in both pairs but tok/s improved in only one pair, so it fails the required "both improve in every pair" rule. The candidate code was reverted.

## Candidate

Frequency/aging eviction at the existing 2,240-slot capacity, selected by `TTDD_CACHE_POLICY=frequency`:

- O(1) hit update via a monotonic last-use clock (the LRU path performs an O(n) `lruOrder` search/remove per hit).
- Lowest-frequency victim, tie-broken by oldest last use and then slot index (deterministic across ranks).
- Frequencies halve every 4,096 accesses to age stale popularity.
- Checkpoint state carried optional `policy`/`frequencies`/`lastUsed`/`clock` fields; old LRU checkpoints still decode (recency reconstructed from `lruOrder`).

The default remained LRU, so the A/B ran the **same binary** for both arms.

## Method

- Node binary: candidate build deployed as `bin/ttdd-cache` on node1–node4 (not a release).
- Configuration: 256-token prompt, 64 generated tokens, 16 warmup, 47 measured steps, 2,240 slots, K=0, raw L2 transport.
- Order: A (LRU), B (frequency), A, B. Eight seconds apart per run, same binary.
- Acceptance rule: keep only if **both** slowest-rank tok/s and mean `experts.load` improve in **every** pair, with exact 64-token output and zero swap.

## Results

| Run | Arm | Policy | tok/s | `experts.load` (s, rank mean) | Exact | Swap |
|---:|:---:|:---|---:|---:|:---:|---:|
| 1 | A | LRU | 3.100869 | 5.451110 | yes | 0 |
| 2 | B | frequency | 3.046768 | 5.223048 | yes | 0 |
| 3 | A | LRU | 2.951974 | 5.520544 | yes | 0 |
| 4 | B | frequency | 3.243397 | 5.155404 | yes | 0 |

| Pair | Δ tok/s | Δ `experts.load` |
|---|---:|---:|
| 1→2 | −0.054100 | −0.228063 s |
| 3→4 | +0.291423 | −0.365139 s |

Mean Δ tok/s **+0.118661**, mean Δ `experts.load` **−0.296601 s**. The LRU arm itself moved 3.100869 → 2.951974 (span 0.149), larger than the first pair's effect.

## Interpretation

- The frequency policy consistently reduced expert I/O (−0.23 and −0.37 s per 64 tokens), consistent with better retention at the same capacity.
- The tok/s effect was not reproducible: pair 1 regressed, pair 2 improved. The run-to-run LRU span (0.149 tok/s) exceeds the pair-1 delta, so no throughput claim is permitted under the agreed rule.
- Because the candidate does not improve throughput in every pair, it was **not adopted**. LRU remains the qualified default. The code, env switch, and checkpoint extensions were reverted; the raw evidence remains under `benchmark/results/2026-12-04/ab-cache-r{1,2,3,4}-{a,b}-rank*.json`.

This is a negative result, not a correctness issue: all eight arm-runs produced the exact frozen 64-token sequence, complete 47/47 windows, and zero swap.
