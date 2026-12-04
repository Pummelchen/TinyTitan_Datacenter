# Cache capacity 2,560 vs 2,240 — adopted (2026-12-04)

**Verdict: adopt 2,560 slots.** Both paired runs improve slowest-rank tok/s and mean `experts.load`, with exact 64-token output, complete windows, and zero swap. The default cache capacity is now 2,560.

## Method

- Same deployed release binary `fc9d218c…` (receipt `fe45bca1`) on node1–node4; capacity passed by `--cache-capacity`.
- 256-token prompt, 64 generated tokens, 16 warmup, 47 measured steps, K=0, raw L2 transport.
- Interleaved order A,B,A,B with A=2,240 and B=2,560.
- Acceptance: tok/s and `experts.load` improve in **every** pair; exact frozen 64-token output; zero swap; physical footprint ≤5,120 MiB/node.

## Results

| Run | Arm | Slots | tok/s | `experts.load` (s, rank mean) | Peak MiB | Exact | Swap |
|---:|:---:|---:|---:|---:|---:|:---:|---:|
| 1 | A | 2,240 | 2.906837 | 5.575958 | ~4,064 | yes | 0 |
| 2 | B | 2,560 | 3.156920 | 5.234025 | ~4,327 | yes | 0 |
| 3 | A | 2,240 | 2.893690 | 5.568933 | ~4,061 | yes | 0 |
| 4 | B | 2,560 | 3.200925 | 5.197965 | ~4,324 | yes | 0 |

| Pair | Δ tok/s | Δ `experts.load` |
|---|---:|---:|
| 1→2 | **+0.250083** | **−0.341933 s** |
| 3→4 | **+0.307234** | **−0.370968 s** |

Mean **+0.278659 tok/s (+9.6%)**, mean `experts.load` **−0.356451 s per 64 tokens**. Peak footprint rises from ~4,064 to ~4,324 MiB/node, still below the 5,120 MiB cap, with zero swap and complete windows.

## Change

- `RunModelOptions` default `cacheCapacity`, `ProductionRuntime.loadAndConnect` default, and `DistributedBackend` convenience default are now **2,560**.
- `tools/throughput_ledger.sh` defaults `TTDD_CACHE_CAPACITY` to 2,560.
- The earlier 3,200-slot candidate remains rejected; 2,560 is the measured middle point that improves throughput rather than only `experts.load`.

Evidence: `benchmark/results/2026-12-04/ab-cap-r{1,2,3,4}-{a,b}-{2240,2560}-rank*.json`.
