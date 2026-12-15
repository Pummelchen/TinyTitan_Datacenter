# ANE/GPU prefill work-sharing experiment — 2026-12-15

Objective: use the Apple Neural Engine during prefill alongside the GPU,
balanced against the shared 100 GB/s memory controller, to raise prefill tok/s.

## Implemented plumbing

- `ttdd serve --ane-prefill-batch off|shared|exact` loads the existing fused
  B=64 HC-MLP-up/router ANE engine. `off` is the default. `shared` uses ANE
  outputs (`TTDD_ANE_PREFILL_EXACT=0`); `exact` keeps GPU outputs while running
  the ANE batch as a parity check.
- Missing models fail closed when the batch mode is requested.
- `TTDDMemoryBandwidth` samples aggregate AMC DCS read+write bandwidth. The
  shared path uses it with `TTDD_ANE_PREFILL_BW_CAP_GBS` (default 90 GB/s) to
  skip ANE offload on layers that would exceed the budget.
- `serve_ab.sh` gained greedy (`TTDD_AB_GREEDY=1`) and reasoning-content hashing
  for deterministic paired tests.

## Measurements

Live GPU-only prefill during a 26k-token request: DCS read+write was
7.5–8.5 GB/s (far below the 100 GB/s spec); GPU 72–84%, ANE 0%.

Interleaved 64-token ChatML prefill, greedy (temperature 0), three pairs:

| Pair | GPU prefill ms | ANE shared prefill ms | Δ ms |
| --- | ---: | ---: | ---: |
| 1 | 5709.43 | 5737.28 | +27.85 |
| 2 | 5363.16 | 5406.34 | +43.18 |
| 3 | 5353.58 | 5707.29 | +353.71 |

Mean paired Δ = **+141.6 ms slower**; no prefill speedup. The ANE shared arm
reported `ane_pf=48` (all layers offloaded).

Output invariance failed:

- GPU baseline hash: `773e45a84abbedea...` (identical in all 3 runs)
- ANE shared hash: `3f3b724ec57593a2...` (identical in all 3 runs but different)

A focused layer-0/layer-3 parity test of the fused batch engine produced
**4634 tolerance failures** in HC input and router logits, with absolute errors
up to about 0.02 against the frozen FP16 tolerance. The fused B=64 batch path
therefore cannot be enabled under the current correctness gates.

## High-precision split follow-up

After the fused shared path diverged, the compact engine was replaced
experimentally by `ANEPrefillSplitRouterEngine`: ANE computes HC-MLP up and the
router, while the GPU computes HC down and the HC read-mix. This removes ANE
from the read-mix dependency. It remains an HC-only path: it does not implement
the complete M5-4 placement set (HC attention-up, shared-expert gate/up,
QSA/GDN projections and the other non-exempt stages are not wired through this
split engine).

The split exports were made in two precision variants: the original terms-2
high+res models (842 MiB/rank) and terms-1 t1 models (422 MiB/rank). The t1
model directories initially kept prefixed model names (`t1-layer_*` on node1,
`t1-rN-layer_*` on nodes 2–4). The split loader looks for plain
`layer_0-up.mlmodelc` / `layer_0-router.mlmodelc`; because the explicit
directory failed that check, it silently fell through to the default
`ane-prefill-b64-split` terms-2 directory. **All measurements originally
labelled t1 therefore measured the terms-2 models.** The loader now fails
closed when an explicit split directory has no plain model files and prints
the selected model path. The t1 files were renamed to the loader names and the
true t1 path was re-measured.

### Terms-2 measurements

The terms-2 model directory was the path actually loaded for the earlier
"t1" runs. Its all-layer B=64 tolerance test reported 12 router-tolerance
failures and no HC-input failures; the full-model output hash matched the
baseline.

| Run | Prefill ms | Output hash |
| --- | ---: | --- |
| GPU baseline (`t1-base2`) | 5527.25 | `773e45a8...` (match) |
| terms-2 split, first request (`t1-shared2`) | 11606.29 | match |
| terms-2 split, first request (`t1-warm3`) | 14607.46 | match |
| terms-2 split, second request (`t1-warm3`) | 6355.39 | match |
| terms-2 split + post-GPU re-prewarm (`t1-reprewarm`) | 14893.54 | match |

Three interleaved pairs of the terms-2 split and the GPU baseline (fresh
service, then two requests) produced:

| Pair | GPU cold ms | terms-2 cold ms | Δ cold ms | GPU warm ms | terms-2 warm ms | Δ warm ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5432.53 | 12256.21 | +6823.68 | 4362.19 | 6100.74 | +1738.55 |
| 2 | 5573.76 | 9986.28 | +4412.52 | 4214.17 | 5919.78 | +1705.61 |
| 3 | 5752.82 | 9786.22 | +4033.40 | 4259.64 | 5832.82 | +1573.18 |
| **Mean** | **5586.37** | **10676.24** | **+5089.87** | **4278.67** | **5951.11** | **+1672.45** |

The terms-2 split was 1.91× slower cold and 1.39× slower warm. Its HC profile
(terms-2 predictions dominate; fill/copy loops total 37 ms) showed ANE
up+router at 429.9 ms first / 1001.7 ms warm versus the entire GPU HC group at
258.8 / 191.1 ms. The GPU HC group is only ~191 ms of the 4.28 s warm prefill
(~4.5%). A 57.6 ms post-GPU ANE re-prewarm did not remove the cold penalty.

### True t1 measurements

After renaming the t1 model directories to the loader names, the engine loaded
the true terms-1 models (422 MiB/rank). The all-layer B=64 tolerance test
reported **7 router-tolerance failures and no HC-input failures**; all paired
first and second responses matched the baseline hash.

| Pair | GPU cold ms | t1 cold ms | Δ cold ms | GPU warm ms | t1 warm ms | Δ warm ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 5417.04 | 5857.30 | +440.26 | 4172.20 | 4403.82 | +231.62 |
| 2 | 5247.89 | 5895.55 | +647.66 | 4154.08 | 4427.71 | +273.63 |
| 3 | 5539.70 | 5664.51 | +124.81 | 4223.89 | 4399.71 | +175.82 |
| **Mean** | **5401.54** | **5805.79** | **+404.25** | **4183.39** | **4410.41** | **+227.02** |

True t1 is **7.5% slower cold and 5.4% slower warm** than GPU-only — far
closer than terms-2, but still not a prefill speedup. The baseline warm spread
across the three rounds was only 70 ms, so the ~227 ms warm gap is real.
The GPU-only path uses about 8 GB/s, far below the 90 GB/s default cap; the
bandwidth cap is not engaged.

### Tiled FP16 layout copies

The t1 engine's token-major<->channel-major FP16 copies were tiled to improve
locality. On a two-request profile run the up copy fell from 25.4 to 24.0 ms
and the router input fill from 7.6 to 5.7 ms across 48 layers; the profile
prefill was 4332 ms warm (the pre-tiling profile run was 4276 ms), i.e. no
material prefill change. The remaining t1 HC cost is MLModel prediction (up
83 ms + router 55 ms) plus GPU down/read-mix (96 + 19 ms), versus the entire
GPU HC group at 191 ms. Output hashes remained identical.

### Fused t1 engine

A terms-1 fused engine (one ANE prediction per layer for up+read-mix+router;
48 models/rank, ~421 MiB) was generated and selectable with
`TTDD_ANE_PREFILL_ENGINE=fused` and
`TTDD_ANE_PREFILL_B64_DIR=/Users/Shared/ttdd-ane-prefill-b64-fused-t1`.
Unlike the earlier stock INT8 fused batch benchmark, the t1 fused model
produced the baseline output hash `773e45a8...` on every run. It reports
`ane_pf=48`.

Three paired batches were taken (two requests per arm):

| Batch | Engine/config | GPU warm ms | Fused warm ms | Δ warm ms | GPU cold ms | Fused cold ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| A | no prewarm, scalar copies | 4303.67 | 4322.83 | +19.16 | 5441.88 | 6694.24 |
| B | init+post-GPU prewarm, tiled copies | 4147.81 | 4361.61 | +213.80 | 5356.66 | 6212.33 |
| C | prewarm off, scalar copies | 4140.61 | 4407.42 | +266.81 | 5670.44 | 6061.38 |

The fused t1 path therefore has output parity but no consistent speedup:
the best warm batch is +0.45%, while the others are +5.2% and +6.4%.
Prewarming the 48 fused models at startup was harmful in batch B; the fused
engine now defaults to no prewarm, while the explicit `TTDD_ANE_REPREWARM=1`
service hook remains opt-in. Fused-model copy tiling was also reverted after
batch B. All-layer strict tolerance for the fused path has not yet been
qualified; the split t1 path had 7 router-only failures.

### Full-M5 all-layer constraints

Filling the current full-M5 registry for all 48 layers needs HC-up artifacts
for every layer (48 MLP + 36 GDN attention = 84 models). In the current
padded high+res scheme each such model is ~80 MiB, i.e. **~6.7 GiB resident
before routers/shared stages**, on 8 GB nodes that also hold the GPU model.
The 15-artifact production sample is 227 MiB/rank (including two 80 MiB HC-up
models). A full-M5 implementation therefore needs a memory-feasible artifact
shape (or on-demand/per-layer loading), plus a router formulation that clears
the frozen tolerance on all layers (7 failures for t1, 12 for terms-2).

## Conclusion

The fused ANE HC/router offload diverges numerically and is slightly slower
than GPU-only. The high-precision split path keeps token-output parity but
does not beat GPU-only: terms-2 is 1.91× slower cold / 1.39× slower warm, and the
correctly loaded terms-1 t1 path is **7.5% slower cold / 5.4% slower warm**
(paired means; 7 router-tolerance failures). The complete GPU HC stage is only
~4.5% of a warm prefill, so HC-only offloading has a small theoretical
ceiling even with zero ANE overhead.

The full-M5 route is the only way to cover more non-exempt stages, but it has
open prerequisites before it can run: all-layer artifacts that fit the 8 GB
node budget (the current padded HC-up shape would be ~6.7 GiB), all-layer
router tolerance (currently 7/12 failures), and still-open composed/32K gates.
After the corrected t1 result the owner selected further compact t1 optimisation. Both split and fused t1 paths preserve the output hash but remain ~5–6% slower warm than GPU-only in the controlled batches; the fused variant is not consistently faster. The HC-only ANE path has now been exercised through split and fused engines and remains below the GPU-only maximum.

The service is stopped. The installed candidate contains the opt-in split and
re-prewarm controls; ANE offload and re-prewarm remain off by default. The
split loader now fails closed on an invalid explicit override instead of
silently selecting a different model directory.
