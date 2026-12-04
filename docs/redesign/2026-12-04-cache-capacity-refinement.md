# Cache-capacity refinement: 2,880 slots adopted (2026-12-04)

Follow-up to the adopted 2,560-slot A/B. Two further same-binary paired A/Bs refined the capacity on the deployed `fc9d218c` release (2,560 was the default at the time). Both candidates were tested with the exact 64-token ledger, zero-swap and 5,120 MiB/node gates.

## 2,720 vs 2,560

| Run | Slots | tok/s | `experts.load` (s/64) | Peak MiB | Exact | Swap |
|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 2,560 | 3.073406 | 5.159079 | 4,327 | yes | 0 |
| 2 | 2,720 | 3.342094 | 4.913500 | 4,455 | yes | 0 |
| 3 | 2,560 | 3.089924 | 5.152059 | 4,328 | yes | 0 |
| 4 | 2,720 | 3.316156 | 4.959512 | 4,455 | yes | 0 |

Pairs: **+0.268688**, **+0.226232** tok/s; `experts.load` **−0.245579 s**, **−0.192547 s**. Mean +0.247460 tok/s. **Adopted 2,720.**

## 2,880 vs 2,720

| Run | Slots | tok/s | `experts.load` (s/64) | Peak MiB | Exact | Swap |
|---:|---:|---:|---:|---:|:---:|---:|
| 1 | 2,720 | 3.344407 | 4.915251 | 4,454 | yes | 0 |
| 2 | 2,880 | 3.439194 | 4.773628 | 4,584 | yes | 0 |
| 3 | 2,720 | 3.299231 | 4.952828 | 4,454 | yes | 0 |
| 4 | 2,880 | 3.391852 | 4.794393 | 4,584 | yes | 0 |

Pairs: **+0.094787**, **+0.092621** tok/s; `experts.load` **−0.141623 s**, **−0.158435 s**. Mean +0.093704 tok/s. The candidate's own span (0.047) is below both deltas. **Adopted 2,880.**

## Result

- Defaults changed from 2,560 to **2,880** slots (`RunModelOptions`, `ProductionRuntime`, `DistributedBackend`, ledger tooling).
- Footprint 4,584 MiB/node (cap 5,120), zero swap, complete windows, exact output.
- Cumulative capacity gain from 2,240: about +0.62 tok/s across the three paired experiments.
- 3,200 slots remains rejected from the earlier experiment; if the trend continues, a 3,040/3,200 retest at the new baseline is a separate measure-first decision because the footprint approaches the cap.

Evidence: `benchmark/results/2026-12-04/ab-cap2-r*-*.json`, `ab-cap3-r*-*.json`.
