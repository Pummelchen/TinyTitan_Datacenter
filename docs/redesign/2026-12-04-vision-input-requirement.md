# Vision input requirement — Qwen 3.8 Flash Next

**Status: implemented and physically qualified on 2026-12-08 — images, PDF, and
video run through the GPU vision tower; see [media input
qualification](2026-12-08-media-input-qualification.md).** Owner direction
(2026-12-04): TTDD must support vision inputs for Qwen 3.8 Flash Next — images
first, and video if the model/checkpoint supports temporal or multi-frame input.

## Scope

1. **Image input**
   - OpenAI-compatible request content parts (`image_url`, base64 and URL forms) on `/v1/chat/completions`, plus the native CLI equivalent.
   - Deterministic preprocessing: decode, color conversion, resize/patch tiling, normalization, and tensor layout matching the verified source model's vision processor.
   - Vision encoder + projector execution and placement that obey the project compute policy; decode remains on Metal, prefill placement follows the owner-approved ANE/Metal boundary.
   - Multi-image ordering and per-image token accounting in usage/limits.

2. **Video input (conditional)**
   - Only if the released Qwen 3.8 Flash Next checkpoint exposes video/temporal support.
   - Frame sampling policy (fps/count), timestamp handling, per-frame preprocessing, and sequence/token budgeting.
   - If the checkpoint has no video path, document the limitation and reject video requests explicitly rather than silently treating them as images.

3. **Distributed behavior**
   - Vision tensors must be included in the package manifest and verified like text weights (source receipt, hashes, rank coverage).
   - Sharding/replication policy for the vision encoder and projector, with memory accounting inside the ≤5,120 MiB/node cap and zero swap.
   - Exact or tolerance-qualified parity across all four ranks for the same image/video prompt.

4. **Serving and failures**
   - Bounded image/video sizes and decode time; clear 4xx errors for unsupported formats/oversized media.
   - No silent fallback to text-only when an image is present.
   - Streaming behavior and cancellation preserved.

## Test fixture corpus

`media_test/` is committed as a future client-side fixture corpus for these
tests: the same twenty-five everyday subjects as a JPEG photo, a one-page PDF,
and a short MP4 clip. It is input data only. No vision path reads it today, and
its presence is not evidence that image or video input is implemented or
qualified. See `media_test/README.md` for format and provenance.

## Open prerequisites

- Confirm whether the verified SSDAI source and MTP-bearing packages include vision encoder/projector tensors and a processor configuration. If not, a new verified source receipt and packing path are required before implementation.
- Identify the model's image/video tokenizer and placeholder/format contract.
- Owner decision on placement if the vision encoder is not ANE-qualified under the frozen tolerance; CPU compute remains forbidden.

## Acceptance gates

| Gate | Evidence required |
| --- | --- |
| Source/weights | Verified vision tensors in the source receipt, package manifests, and four-node deployment |
| Preprocessing parity | Deterministic image/video preprocessing matches the reference processor within the frozen tolerance |
| Encoder parity | Vision encoder + projector outputs match the reference for fixed images; exact discrete decisions where applicable |
| End-to-end | Image prompt produces the reference answer on four ranks; exact cross-rank output; zero swap; ≤5,120 MiB/node |
| API | OpenAI-compatible image content parts, validation, limits, and error paths tested |
| Video | Either qualified end-to-end or explicitly unsupported with a documented rejection path |

No vision capability is claimed until these gates pass on the nodes.
