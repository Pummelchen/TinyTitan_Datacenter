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
from the read-mix dependency and uses high-precision (`terms`-reduced) models.
It remains an experimental HC-only path: it does not implement the complete
M5-4 placement set (HC attention-up, shared-expert gate/up, QSA/GDN projections
and the other non-exempt stages are not wired through this split engine).

The new split models were deployed for all four ranks. The t1 model directory
reduces each rank from ~842 MiB to ~446 MiB. Its all-layer B=64 tolerance test
reported 12 router-tolerance failures and no HC-input failures; the full-model
output hash in the A/B arm did match the baseline.

Measurements with the optimized candidate (ANE prewarm, direct GPU-buffer
writes, t1 split models; ChatML 64-token greedy prompt, max_tokens 128):

| Run | Prefill ms | Output hash |
| --- | ---: | --- |
| GPU baseline (`t1-base2`) | 5527.25 | `773e45a8...` (match) |
| t1 split, first request (`t1-shared2`) | 11606.29 | match |
| t1 split, first request (`t1-warm3`) | 14607.46 | match |
| t1 split, second request (`t1-warm3`) | 6355.39 | match |
| t1 split + post-GPU re-prewarm (`t1-reprewarm`) | 14893.54 | match |

The second request still took **6355 ms**, about **828 ms (15%) slower** than
the GPU-only baseline. A 57.6 ms re-prewarm after the GPU dense/expert prewarm
did not remove the first-request cold penalty, so ANE model page-in alone is
not the explanation. The split path's additional GPU read-mix command/wait and
second ANE router call remain the likely overhead. The GPU-only path uses
about 8 GB/s in this prefill, far below the 90 GB/s default cap, so the cap is
not being triggered.

## Conclusion

The existing fused ANE HC/router offload is not production-ready: it changes
model output and is slightly slower in paired prefill tests. The high-precision
split path restores full token-output parity but is still slower (about 15% in
the warm second request), has router-only tolerance failures, and does not
cover the complete non-exempt ANE placement set. Memory bandwidth is not the
immediate limiter (about 8 GB/s used, not 100 GB/s). A correct, complete ANE
prefill path requires the qualified per-stage M5-4 integration — including
HC attention-up, shared-expert gate/up, QSA/GDN projections, and the remaining
non-exempt stages — rather than either compact HC-only engine. Accepting the
numeric divergence would be an owner tolerance/quality decision. With the
available HC-only paths, the maximum measured prefill remains GPU-only.

The service is stopped. The installed candidate contains the opt-in split and
re-prewarm controls; ANE offload and re-prewarm remain off by default.
