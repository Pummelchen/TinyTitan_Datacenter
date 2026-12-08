# Media input qualification — images, PDF, and video on the GPU — 2026-12-08

## Scope

The committed `media_test/` corpus is twenty-five subjects, each as a JPEG
photograph, a one-page A4 PDF, and a five-second H.264 clip (75 files). This
record covers decoding every file, running the Qwen 3.8 Flash Next vision tower
on the **GPU**, and serving all three media types through `ttdd serve` on the
four M2 nodes.

Production rule: **media encoding runs on Metal**. The CPU tower is retained only
as the oracle used by the parity check; a node without a Metal device fails
closed rather than silently using the CPU.

## Why the corpus could not be processed before

The text converter drops `model.visual.*`, so the installed
`qwen38-flash-next-hybrid` package had no vision sidecar and `ttdd serve`
rejected every attachment before reading it. Three defects were also latent:

- `GET /v1/models` advertised no input modalities, so clients inferred a
  text-only route (the same class of bug the sister project fixed for issue #37).
- The HTTP reader treated **any** request body over 128 KiB as oversized
  headers (`431`), because its `else if` branch ran even after the header had
  been parsed. Every full-size photograph exceeded that.
- The vision tower ran on the CPU (Accelerate BLAS), and its `TowerCache`
  comment claimed it released the tower while the code created a new one per
  encode. On an 8 GB node that is both slow and memory-hostile.

## Implementation

### Vision sidecar

`tools/extract_qwen38_vision.py` fetches only the byte ranges holding the tower
from the pinned checkpoint (`Qwen/Qwen3.8-Flash-Next`,
`812d96e10a0dd82b69d749e68693698cf6c36daa`), asserts every name and shape
against the checkpoint's own `vision_config`, and writes
`vision_weights.safetensors` plus `vision_manifest.json` atomically.

- 333 BF16 tensors, **897,899,200 bytes**, sha256
  `566e6f84e3cfc8302ea4fd2e2803e62fbcf422531430d789e99f39c8f9d9b5f2`.
- The node1 copy predates this extraction; all 333 tensor payloads were compared
  by SHA-256 and match exactly. Its container is a different serialization:
  sha256 `6eb9e554981f944118b1d8fd4d12ec5213d996a4510ecd21d3398f8f7d775804`,
  897,899,120 bytes. That is the deployed file, and the manifest beside it
  records the deployed hash and the per-tensor comparison.
- Geometry validated: depth 27, hidden 1152, 16 heads, MLP 4304, patch 16,
  temporal 2, merge 2, positions 2304, out 2560.

### GPU tower

`Sources/Runtime/Vision/VisionMetal.swift` ports the sister project's verified
MetalPerformanceShaders path: dense GEMMs (`MPSMatrixMultiplication`), per-head
attention, and softmax run in float32 on the GPU. The tower converts the BF16
sidecar **one block at a time**, so the float32 weight copy never exceeds a
block (~60 MB) and the mapped pages are dropped with `MADV_PAGEOUT` before the
next block.

- `VisionTower` fails closed without a Metal device; `forceCPU` exists only for
  the oracle test.
- Metal objects are autoreleased; each GEMM/attention call runs inside an
  `autoreleasepool`. Without that, completed command buffers accumulated and the
  process footprint grew by ~2.4 GB per image (measured 20,305 MiB after seven
  images). With the pool the peak is **486 MiB** for the whole corpus shard.
- LayerNorm, GELU, RoPE, and the position sampler remain on the CPU, matching
  the sister's verified split; image/PDF/video decode uses ImageIO,
  CoreGraphics, and AVFoundation.

### Serving

- `/v1/models` now reports `context_length`, `max_model_len`,
  `architecture.input_modalities` (`text`, `image`, `pdf`, `video`),
  `capabilities` flags, and `meta.multimodal`, based on the installed sidecar.
- The HTTP reader's 128 KiB body bug is fixed; a 200 KB POST is covered by
  `testLargeBodyIsNotMistakenForHeaders`.
- Images are decoded through a bounded ImageIO thumbnail (2× the processor's
  target edge) instead of materialising an arbitrary RGBA buffer.
- A clip AVFoundation refuses is transcoded once (`avconvert`
  `Preset640x480`, then `ffmpeg` if installed) and retried. `tree.mp4` in the
  corpus is exactly this case.
- Media a client attaches without the template placeholder is appended instead
  of being silently ignored; audio parts and remote `http(s)` media URLs are
  rejected explicitly.

### Diagnostic

`ttdd media-check` decodes/preprocesses a corpus with the server's code and
optionally runs the tower (`--encode`), emits JSON, and supports `--shard i/n`
and `--parity` (GPU vs CPU oracle). `tools/media_matrix.sh` runs the four shards
on the four nodes and summarises them.

## Physical results

This is a **source/candidate** qualification on the nodes as `bin/ttdd-media`;
the deployed production executable remains `bin/ttdd` (`e0782185…`, receipt
`a036d869`) and final current-main attestation is still M5-3.g. Media becomes
live in production only when a current-main build replaces that binary.

Binary `bin/ttdd-media` sha256
`f784b187fb3e2fed8092c805495d27223fe70b04dbb535c020f6d5f255747a3e`
(the GPU/HTTP-fix build). All four nodes ran the same hash with the same
sidecar hash.

| Kind | Files | Encoded | Tokens | Encode time (4 nodes) | Peak footprint |
| --- | ---: | ---: | ---: | ---: | ---: |
| JPEG | 25 | 25 | 11,295 | 119.7 s | 486 MiB |
| PDF | 25 | 25 | 4,400 | 47.0 s | 236 MiB |
| H.264 video | 25 | 25 | 8,479 | 108.0 s | 443 MiB |
| **Total** | **75** | **75** | **24,174** | **274.7 s** | **486 MiB** |

- **75/75 ok**, backend `metal` on every rank; no CPU fallback.
- GPU vs CPU oracle on `photos/cat.jpg`: max |diff| **1.08e-05** (bound 1e-4),
  matching the sister project's 9.9e-06 Metal result.
- Image encode ~4.7–8.0 s each (cold tower read + 27 blocks); the CPU oracle for
  the same image took ~130 s.

### Four-rank serving

`ttdd serve` (TP4) ran on all four nodes with the same binary, cache budget
1,500 (1,800 dual-stride slots), `--max-context 32768`, and the sidecar
installed. Requests were sent from rank 0's loopback; the public Wi-Fi path was
not used because it throttles a 165 KB upload to a few KB/s.

| Turn | Prompt tokens | Wall | Result |
| --- | ---: | ---: | --- |
| `photos/cat.jpg` | 508 (440 media) | 48.5 s | "black and white animal … pointed ears, whiskers … clearly a cat" |
| `pdf/cat.pdf` | 244 | 27.3 s | final answer **Cat** (document title read) |
| `videos/cat.mp4` | 466 (330 media) | 44.1 s | "frames show a black-and-white cat rolling …" final answer **Cat** |

The image answer is reasoning text capped at 64/128 tokens; it states the
subject is a cat but does not reach the one-word line. PDF and video finish with
`Cat`. Media encoding happens only on rank 0; the resulting rows are broadcast
to the other three ranks for prefill. The same binary then passed the frozen
text gate `[3709, 5513, 4961, 328, 248044]` on all four ranks
(`gate-media`), so text-only behaviour is unchanged.



## Limits and follow-ups

- Decoding and preprocessing are system-framework CPU work by design. The model
  compute (GEMMs, attention, softmax) is on the GPU.
- The sidecar is ~898 MB per node and is not part of the signed package
  manifest; its manifest records source revision, hash, and tensor shapes.
- Remote media URLs are not fetched. Clients must send `data:` base64 URLs.
- ffmpeg is optional; `avconvert` is the system fallback that fixed the one
  non-conforming clip.
- Per-stream media latency is dominated by the cold sidecar read and the tower's
  27 blocks; Metal System Trace attribution and a warm sidecar cache are the next
  performance step, not required for correctness.
- This qualifies format handling and GPU execution; it is not a reference-logit
  parity claim for the vision tower against the upstream PyTorch implementation.
  The sister's oracle test covers the shared tuning/math; the port adds only the
  MPS kernels and the lazy-loading lifetime.

## Reproduction

```bash
# one-time sidecar extraction (MacBook, conversion/packing)
tools/extract_qwen38_vision.py --output models/qwen38-flash-next-hybrid/vision

# on each node: sidecar under models/qwen38-flash-next-hybrid/vision/,
# media_test/ under ~/Downloads/TTDD, binary as bin/ttdd-media

# all 75 files, GPU, four shards
TTDD_HOSTS="node1 node2 node3 node4" tools/media_matrix.sh media-gpu

# parity on one image
bin/ttdd-media media-check --corpus media_test/photos/cat.jpg --packages models/qwen38-flash-next-hybrid --encode --require-encode --parity
```

Tests: `MediaInputTests` on node1 — 5 executed, 1 opt-in parity skip, 0
failures (310.6 s, includes all 25 video samples); `OpenAIServerTests` 18/18
including the 200 KB body regression.

Evidence: `benchmark-results/media-media-gpu2/` (rank JSON and logs),
`.runtime/vision-extract.log`, `.runtime/media-matrix-gpu2.log`.
