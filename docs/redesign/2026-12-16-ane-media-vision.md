# ANE vision MLP for image, PDF and video input — experiment (2026-12-16)

> **Default status:** after review, the owner directed ANE MLP blocks to be the
> default for image, PDF and video input. The default now selects ANE when the
> models are installed; `TTDD_VISION_BACKEND=metal` (or the legacy
> `TTDD_VISION_ANE_MLP=0`) restores the all-Metal path. The precision and
> output-invariance results below are unchanged and are the accepted tradeoff.

## Result

Putting the vision tower's **MLP blocks** (`fc1 + tanh-GELU + fc2`) on the ANE
is a real throughput win: on the 74 decodable files of the committed
`media_test` corpus, total media-encode time fell **30.8%** (424.9 s → 294.1 s)
with lower peak footprint. The win appears across all three input kinds.

It is **not output-invariant**. Every one of the 74 hidden-row outputs changed
relative to the Metal tower; the maximum hidden-state difference on a real
photo was **0.0085009** versus the existing GPU/CPU oracle bound of 1e-4. Two of
three sampled end-to-end answers changed (image and video); the sampled PDF
answer was identical.

**Decision:** the owner accepted the approximate vision features for default
use. ANE MLP is the default for image, PDF and video vision encoding; the
all-Metal path remains selectable with `TTDD_VISION_BACKEND=metal` (or
`TTDD_VISION_ANE_MLP=0`). The earlier exact-parity recommendation is retained
for the record: the 1e-4 feature-parity gate is not met.

## What was implemented

- `tools/export_vision_ane_mlp.py` exports one vision block's MLP
  (`fc1 → tanh-GELU → fc2`, fixed 512-row chunk) from the BF16 vision sidecar
  to CoreML; `tools/build_vision_ane_mlp.sh` builds all 27 layers and a
  manifest. Each model is about 18.7 MiB (511 MiB for the set).
- `Sources/Runtime/Vision/VisionANEMLP.swift` loads one layer model at a time,
  pads tokens into 512-row chunks, runs it with `.cpuAndNeuralEngine`, and
  returns the 1152-wide rows. `VisionTower` uses this path for `fc1/GELU/fc2`
  by default when the models are installed. The model directory defaults to
  `ane-mlp` beside the vision sidecar; `TTDD_VISION_ANE_MODEL_DIR` overrides it.
  `TTDD_VISION_BACKEND=metal` restores the all-Metal tower. If models are
  missing, the default silently falls back to Metal; an explicit
  `TTDD_VISION_BACKEND=ane` fails instead.
- `TTDD_VISION_PROFILE=1` now reports per-stage vision timings, including the
  `aneMLP` field. `TTDD_VISION_ANE_LAYER_LIMIT` is an experiment knob for
  partial-layer parity checks.
- `tests/RuntimeTests/VisionANEMLPTests.swift` is an opt-in Metal-vs-ANE parity
  harness; `tools/serve_ab.sh` now accepts `TTDD_AB_BODY_FILE` for arbitrary
  multimodal chat requests. Backend selection precedence and the default
  fallback are unit-tested.
- Runtime validation is fail-closed. `TTDD_VISION_ANE_ROWS` must parse to an
  integer in `1...VisionTower.maximumTokens`; activations outside the finite
  FP16 range and non-finite ANE outputs are rejected; compiled models are
  checked for the configured shape and, when stamped, the layer, row count and
  source-sidecar header SHA-256. `tools/export_vision_ane_mlp.py` stamps those
  bindings into each model and `VisionWeightStore` exposes the sidecar header
  digest. An explicit `TTDD_VISION_BACKEND=ane` request propagates these faults.
  With the default request, a fault switches the remaining vision blocks to
  Metal, increments `aneFallbackBlocks`, and keeps the request alive; the opt-in
  parity harness requires that count to remain zero.

All 27 models passed the strict `MLComputePlan` all-`.neuralEngine` check
(11 executable operations each, zero non-ANE operations). First-load latency
was 118.6–147.6 ms per model; repeated loads are much faster because the
CoreML/ANE compilation cache is warm.

## Baseline: where the vision time goes

Representative image, PDF page and video, Metal tower, `TTDD_VISION_PROFILE=1`:

| Input | Tokens | Total ms | MLP + GELU ms | Attention ms | Other ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Image | 2,040 | 5,379 | 2,543 | 1,859 | 977 |
| PDF page | 2,944 | 9,659 | 4,406 | 3,166 | 2,087 |
| Video | 1,320 | 3,601 | 1,745 | 1,157 | 699 |

The MLP chain (including the CPU tanh-GELU) is **46–48%** of tower time; the
ANE experiment targets exactly that chain. QKV/projection GEMMs, LayerNorm and
attention remain on the Metal/CPU path.

## Full-corpus result on node1

`ttdd media-check --corpus media_test --encode`, 74 decodable files. The
baseline and candidate used the same binary; the candidate set
`TTDD_VISION_ANE_MLP=1` and the model directory.

| Kind | Files | Metal encode s | ANE encode s | Change | Metal peak MiB | ANE peak MiB |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Image | 25 | 121.6 | 82.4 | −32.2% | 476.9 | 362.0 |
| PDF | 25 | 203.5 | 140.1 | −31.1% | 421.0 | 309.1 |
| Video | 24 | 99.8 | 71.6 | −28.3% | 369.1 | 321.3 |
| **Total** | **74** | **424.9** | **294.1** | **−30.8%** | **476.9** | **362.0** |

One of 75 corpus files (`bec11a5c.mp4`) failed to decode in both arms before
the tower with the same AVFoundation/transcode error; it is not an ANE effect.
The earlier four-node qualification used a different transcode setup; this run
is the node1 same-set comparison.

A separate alternating three-file sample (GPU/ANE/ANE/GPU) reproduced the win
outside the long sequential order:

| Kind | Metal mean ms | ANE mean ms | Change |
| --- | ---: | ---: | ---: |
| PDF | 8,633 | 5,801 | −32.8% |
| Image | 5,402 | 3,644 | −32.5% |
| Video | 4,182 | 3,032 | −27.5% |

The first use after a cold CoreML cache can add roughly 3 s of one-time model
compilation (the first profiled PDF had `aneMLP=4.19 s`; the following image
had `aneMLP=0.72 s`). A production path would need startup prewarming or would
have to accept a slower first media request.

Default selection was verified on the installed package models: with no
environment variable the report backend was `metal+ane-mlp` (PDF 5.68 s,
image 3.66 s, video 3.04 s on the sample), while
`TTDD_VISION_BACKEND=metal` reported `metal` and took 8.11 / 5.45 / 4.17 s.

## Correctness and parity

The existing media tower gate compares Metal against the FP32 CPU oracle at
max |diff| < 1e-4; the qualified result was 1.08e-5.

| Comparison | Result |
| --- | --- |
| ANE vs Metal, real 2040-token image | max **0.0085009**, mean 0.0003111 |
| ANE vs Metal, synthetic 256-token input | max **0.0164362**, mean 0.0004997 |
| ANE on 1 of 27 MLP layers only, real image | max **0.0042293** |
| Hidden row SHA-256, full 74-file corpus | **74/74 differ** |
| End-to-end image answer | differs (`sandy and rocky riverbed` → `sandy or gravelly bottom`) |
| End-to-end PDF answer | identical for the sampled page |
| End-to-end video answer | differs (`passing by buildings…` → `passing by a stone embankment…`) |

Even one ANE MLP layer exceeds the 1e-4 feature-parity bound, so a partial-layer
scheme cannot preserve exact parity while recovering a useful speedup. The
difference is expected from FP16 activation/accumulation inside the ANE model;
the BF16→FP16 weight conversion itself is essentially exact for the shipped
weights (only negligible subnormal values underflow).

## Resource notes

- Model artifacts: 27 `.mlmodelc` bundles, **511 MiB per node**. They are
  installed under
  `models/qwen38-flash-next-hybrid-q8/vision/ane-mlp` on all four nodes, with a
  compatibility symlink at `models/vision-ane-mlp`. They are not in the
  repository.
- Runtime loads one model at a time; full-corpus peak footprint was lower than
  Metal. Serving swap was already nonzero and fluctuated across runs; this
  experiment does not claim a zero-swap qualification.
- Media encoding in `ttdd serve` runs on rank 0 only, so a serving deployment
  needs the model directory on rank 0 (a four-node `media_matrix` run would
  need it on all four nodes).
- Default backend is now ANE-MLP when artifacts are present. The GPU path is
  selectable with `TTDD_VISION_BACKEND=metal` or `TTDD_VISION_ANE_MLP=0`.
- The nodes carry a release-mode development build of the default-ANE binary;
  no receipted `tools/build_m2_release.py` release was cut because the source
  is still on `audit/2026-12-14`, not `main`.

## Evidence

- [summary.json](../../benchmark/results/2026-12-16/ane-media/summary.json)
- [Metal corpus JSON](../../benchmark/results/2026-12-16/ane-media/vision-corpus-gpu.json), [ANE corpus JSON](../../benchmark/results/2026-12-16/ane-media/vision-corpus-ane.json)
- [Metal stage profile](../../benchmark/results/2026-12-16/ane-media/vision-profile.json), [ANE stage profile](../../benchmark/results/2026-12-16/ane-media/vision-ane-profile.json)
- [Alternating sample runs](../../benchmark/results/2026-12-16/ane-media/vision-sample-gpu-1.json)
- [Sampled GPU image response](../../benchmark/results/2026-12-16/ane-media/vision-media-gpu-image-response.json), [ANE image response](../../benchmark/results/2026-12-16/ane-media/vision-media-ane-image-response.json), [PDF GPU](../../benchmark/results/2026-12-16/ane-media/vision-media-gpu-pdf-response.json), [PDF ANE](../../benchmark/results/2026-12-16/ane-media/vision-media-ane-pdf-response.json), [video GPU](../../benchmark/results/2026-12-16/ane-media/vision-media-gpu-video-response.json), [video ANE](../../benchmark/results/2026-12-16/ane-media/vision-media-ane-video-response.json)
- [Parity lines](../../benchmark/results/2026-12-16/ane-media/parity-lines.txt)
