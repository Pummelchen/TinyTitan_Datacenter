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

## Conclusion

The existing fused ANE HC/router offload is not production-ready: it changes
model output and is slightly slower in paired prefill tests. Memory bandwidth
is not the immediate limiter (about 8 GB/s used, not 100 GB/s). A correct ANE
prefill path requires the qualified per-stage ANE partitions (M5-4 integration)
rather than this fused batch engine; accepting the numeric divergence would be
an owner tolerance/quality decision.

The live service was restored to the original `ttdd` binary; the experimental
serve modes remain off by default.
