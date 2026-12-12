# Sister-project media parity, images only (2026-12-12)

Scope: the recent vision work in **TT** (`Pummelchen/TinyTitan`, a fork of
`drumih/turbo-fieldfare`), restricted to **images**. PDF and video changes were
reviewed and deliberately skipped, as instructed.

## What TT changed

| Commit | Date | Image-relevant content |
|---|---|---|
| `ee4fb98a` | 2026-12-08 | Serves media on Metal, adds `benchmark/media_client_matrix.py` (client × fixture matrix), and documents what `/v1/models` advertises so a client does not discover media support by failing: `architecture.input_modalities`, `architecture.modality` (`text+image+video+pdf->text`), `capabilities.vision/.video/.pdf/.tools/.reasoning/.streaming`, `meta.n_ctx/.multimodal`, and a bare top-level `input_modalities`. Also states the decode budget rule (an image is decoded at no more than twice its final target edge). |
| `2b9105ac` | 2026-12-09 | Adds `image/gif` to `imageDataMIMEs` because `CGImageSource` decodes it (first frame) and clients pass GIF through unchanged; a client-valid turn was failing on the server's whitelist. Ships a 1×1-GIF test. |
| `75017c77` | 2026-12-11 | Matrix probes send **thinking off** (`reasoning_effort: "off"` for the API row, `#off` for OpenCode) and raise the per-row timeout to 1800 s: with the card's default thinking on, a 32-token budget is spent entirely on reasoning — `finish=length`, empty `content`, answer stranded in `reasoning_content`. Thinking off answers the same page in 3 tokens. |

## TTDD parity

| Area | TTDD before | Action |
|---|---|---|
| GIF input | Already accepted: the parser classifies anything that is not PDF/video as an image, and `VisionImage.decode` uses ImageIO, so GIF decodes (first frame). No whitelist to update. | **Verified live** — a 390 KB GIF converted from `media_test/photos/03671ed2.jpg` returned HTTP 200 and `House`. Added a regression test pinning `data:image/gif` → `.image`. |
| `/v1/models` discovery | Had `architecture.input_modalities`/`output_modalities`, `capabilities.{vision,video,pdf,tools,reasoning}`, `meta.*`, `context_length`, `max_model_len`. | **Added** `architecture.modality`, `capabilities.streaming`, and top-level `input_modalities`. |
| Thinking-off spelling | `reasoning_effort` accepted only `xhigh`/`medium`/`low`; `"off"` was a 400, so a client following TT's convention failed. | **Added** `off`/`none`/`disabled` as aliases that set `enable_thinking: false` (an explicit `enable_thinking` still wins). |
| Image decode budget | `VisionImage.decode` caps the long edge at 8,192 px through an ImageIO thumbnail — the tower's `2*sqrt(maxPixels)` rule, the same rule TT documents. | No change. |
| Decode-before-resize ordering | `patches` decodes at up to 8,192 px, then bicubic-resizes to the smart size. TT's `ee4fb98a` instead reads the container header (`imageSize`), computes the smart target, and decodes at `min(2 × target, source)` so a huge source never materialises. | **Reviewed, not ported.** TTDD's order decodes the source the way PIL does, which is what the 75/75 qualification (GPU/CPU max |diff| 1.08e-05) was measured against; TT's order changes the resampling source for images above 2× the target. The 8,192 px cap already bounds the transient buffer. Revisit only with a paired media re-qualification. |
| Request body cap | 64 MiB (`OpenAIClusterRouter.maxRequestBytes`) versus TT's 16 MiB default. | No change; permissive, not a correctness gap. |
| Media probe methodology | `ttdd media-check` is a CLI path, unaffected by the chat template. Any HTTP/OpenCode probe must use thinking off. | Recorded here; the OpenCode image check used `#off`. |

## Second pass: PDF and video (2026-12-12)

The PDF and video changes that were explicitly skipped in the first pass are now
ported.

| TT change | TTDD |
|---|---|
| `e1dca016` renders PDF pages at **1024 px**, not 512, with `TINYTITAN_PDF_PAGE_EDGE` (512…2048) as the operator knob. A page whose only answer was 6-point text made the model invent a value at 512 and read it correctly at 1024. | Ported as `TTDD_PDF_PAGE_EDGE` with the same range and the same 1024 default; `PDFPageRenderer.configuredMaxEdge` is the single reader, `pageImages`/`encode(pdf:)` default to it. |
| `ee4fb98a` bounds video frame decoding: `AVAssetImageGenerator.maximumSize` is twice each frame's share of the processor pixel budget (floor 256, ceiling 2048), so a 4K clip is not decoded at 3840×2160 per frame. | Ported as `VideoFrameSampler.boundedFrameEdge` and applied to the generator; `sample(video:…)` takes `maxPixels` (default `VideoPreprocessor.defaultMaxPixels`). |
| `e31d8931` accepts a PDF sent as an `image_url` (LiteLLM/Aider shape) | Already implemented: the parser maps an `image_url` whose MIME contains `pdf` to a PDF attachment. |
| `04000244` TT-specific `ContentPart` type fix | Not applicable. |
| ffmpeg fallback for containers AVFoundation refuses | Already implemented (avconvert first, ffmpeg second). |

Trade recorded with the change: 1024 quadruples a page's visual tokens
(≈176 → ≈700 per page), which is why the knob exists. `TTDD_PDF_PAGE_EDGE=512`
restores the old raster for throughput.

## Verification of the PDF/video port

Binary `e5c9516d`, frozen gate **exact** on the promoted default, all four nodes.

- **The 6-point page, live.** A one-page PDF whose only content is "Verification
  code: WALRUS-7" in 6-point Helvetica answers **`WALRUS-7`** at the 1024 raster —
  829 prompt tokens — through both client shapes (a PDF inside `image_url`, the
  LiteLLM/Aider form, and a `file` part, the AI SDK form). This is TT's motivating
  case reproduced on this cluster.
- **Video, live.** `media_test/videos/04762492.mp4` (a hand holding a smartphone)
  answers **`phone`**, 410 prompt tokens, 44 s — with frames decoded under the new
  bound rather than at source resolution.
- **75/75** on the committed corpus through the Metal tower
  (`ttdd media-check --encode --require-encode`): sidecar present, one PDF page
  costs **736 visual tokens** and 9-12 s of tower time at 1024 (it was ~176-206
  at 512), and the whole matrix peaks at **372.9 MiB**. `TTDD_PDF_PAGE_EDGE=512`
  restores the cheap raster for operators who prefer throughput.

## Not ported

- Everything PDF-specific (`e31d8931` PDF-as-`image_url`, `e1dca016` 1024 px page render, `04000244` `ContentPart` typing).
- Video rows of the client matrix.
- TT's client matrix itself: it is a benchmark harness for TT's plugin/client set.
  TTDD already has `ttdd media-check` and `tools/media_matrix.sh` over the 75-file
  corpus for the API surface; a client-level matrix remains a separate decision.

## Verification

- Live GIF turn: HTTP 200, `House`, thinking off.
- `OpenAIServerTests`: `testGIFContentIsAcceptedAsAnImage`,
  `testModelsEndpointAdvertisesDiscoveryFields`,
  `testReasoningEffortOffIsAcceptedAsThinkingOff`.
- `QwenReasoningSplitTests`: `off`/`none` map to `enable_thinking: false`, and an
  explicit switch wins.
