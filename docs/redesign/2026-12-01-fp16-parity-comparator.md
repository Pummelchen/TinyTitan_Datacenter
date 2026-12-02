# TT ↔ TTDD FP16 parity comparator gate — 2026-12-01

## Purpose

Compare real same-source TinyTitan and TTDD captures without relying on text-level output alone. The comparator, strict TT adapter, normalized capture output, and bounded JSONL streaming are now implemented; real repeated 32K parity is still not established. Read [the current status](2026-12-02-current-status.md) for the latest A/B and reference-artifact state.

## Frozen execution inputs

- Verified SSDAI manifest SHA-256 `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b`.
- Raw token IDs are authoritative; no independently applied chat template, BOS, or special-token insertion.
- Greedy decoding, no sampling, MTP, prompt cache, continuation, or wide verify.
- Record both source revisions, tokenizer/artifact hashes, hardware, complete flags, and capture-run identity.
- Probe positions include 0...5, visible-key boundaries 2050/2051/2052/2053, final prompt, first decode, penultimate, and final positions.
- Main context case uses 32,752 prompt tokens plus 16 generated tokens, reaching position 32767 without overflow. Stop tokens are 248044 and 248046.

## Common comparison surface

- One TT embedding stream against TTDD `embedding.repeated`, after proving all four TT streams are identical.
- Layer-entry, attention input/output, residual, and MLP boundaries for layers 0–3.
- PLE gather/key/value/gated/convolution records and exact row/token IDs.
- FP32 router logits, FP16 weights, and exact ordered top-10 expert IDs.
- QSA FP32 scores and exact ascending selected cell IDs for every QSA layer.
- Final mixer output and complete 248,320-value logits at probe positions.
- Exact generated token IDs and stop behavior.

Missing files, wrong shapes, non-finite values, stale run IDs, or exhausted capture budgets fail the comparison. There is no partial pass.

## Predeclared numerical budgets

For each element, `s = max(abs(expected), abs(actual))` and the accepted error is `abs(expected-actual) <= atol + rtol*s`.

| Quantity | atol | rtol |
| --- | ---: | ---: |
| FP16 activations/residuals/route weights and FP16-produced router logits | 0.000977 (`2^-10`) | 0.003906 (`2^-8`) |
| FP32 QSA block scores | 0.000244 (`2^-12`) | 0.0000153 (`2^-16`) |
| FP32 router logits and raw per-slot gate/up projections | 0.000244 (`2^-12`) | 0.0000153 (`2^-16`) |
| Final vocabulary logits | 0.015625 (`2^-6`) | 0.0078125 (`2^-7`) |

Do not widen these budgets to accommodate a mismatch. Exact routes, QSA selections, PLE rows, and generated tokens never receive a numerical exception. Record router/QSA/top-2 margins for diagnosis, not as exemptions.

## Bounded 32K implementation

- Add a TTDD comparator/parity driver with synthetic tests and a model-free CLI comparison command.
- Process one position at a time; do not retain full logits for every position.
- Probes retain the common tensor set and complete logits. Nonprobes retain only discrete decisions, argmax/top-2 margins, and running hashes.
- Maintain separate running hashes for routes, QSA selections, PLE rows, and generated tokens.
- Impose fail-closed per-position and total capture byte/entry limits.
- Run TT FP16 twice; any reference-to-reference discrete drift makes the comparison not measured.
- Use existing TTDD `UnshardedModelRunner`, `ReferenceTrace`, `UnshardedMath`, and Core SHA-256 primitives rather than duplicating model arithmetic.

### Generating and comparing bounded captures

On a node with the verified source installed, use `ttdd reference --source <verified-source> --token-ids 100 --max-new 2 --chunk-size 1 --trace-mode bounded --trace-positions 0,1 --trace-max-bytes 268435456 --capture-stream captures/short.jsonl`. The output path resolves under `~/Downloads/TTDD`. The writer appends one normalized position at a time and publishes the file after the generation summary passes token-coverage validation. Each position preserves exact PLE, QSA, and router decisions. Selected probes also contain retained tensors and, at eligible head positions, logits. Set the entry, byte, and selection budgets for the intended workload. They apply across the stream. A limit violation fails the capture.

Use `ttdd compare --expected <frozen-TT-directory> --actual <capture.jsonl>` for a position-wise comparison. Normalized JSON remains supported for short captures. A TT directory is verified against its artifact inventory and normalized one position at a time, including selected-row tensors and the final prefill head. The comparison uses the same discrete decisions and numerical tolerances as the existing comparator. Model-level repeatability, long-context parity, and separate KV8 qualification require measured node runs.

On 2026-12-02 node3 passed all 39 focused capture-builder, stream, TT loader and option tests. A process-level comparison of a normalized JSON fixture against its one-position JSONL equivalent also passed. These checks cover serialization, budget failures, probe handling, and exact PLE row identity.

## Separate KV8 gate

Only after FP16 passes, add an explicit TTDD unsigned affine group-64 KV8 state with FP16 scale and bias, FP32 decode/attention, and unchanged residual/GDN/PLE/indexer state. Require exact discrete decisions and zero generated-token divergence against the frozen TTDD FP16 capture. Record reconstruction error and decision margins; near-tie flips fail qualification.

At 32K, expected K/V codes/scales/biases total 408 MiB versus 768 MiB FP16; report all other state separately. No KV8 speed target is invented here.

## Execution order

Build the comparator on the MacBook but execute captures/tests only on nodes under `~/Downloads/TTDD`, then run the real distributed one-layer GDN/QSA gate only after FP16 and KV8 pass. Full-model correctness and throughput remain unclaimed until those real gates complete.

## Frozen capture provenance

The pending real TT capture uses clean TT revision `178ed97afb3f2ff899e5d7e4408fd0b8a470bd10`. Its existing release binary has SHA-256 `10cbb2f5dc0ae6123f9e4dddab99799041c21d3ee2a56547a470dc6368beabe2`; the toolchain is Swift 6.4.2 on `arm64-apple-macosx27.2.0`, running on the 24 GB MacBook Pro M3. These values identify the reference artifact; they are not a real capture or parity result.

## Current implementation evidence

`Sources/Runtime/ReferenceParityComparator.swift` now provides normalized Codable capture records, exact prompt/generated-token and route/QSA/PLE comparisons, per-quantity tolerances, missing/duplicate/shape/non-finite checks, and first-divergence diagnostics. `ttdd compare --expected <capture.json> --actual <capture.json>` compares two normalized JSON captures and fails nonzero on the first divergence.

Nine focused comparator tests and two CLI tests pass, including JSON round-trip, empty-capture rejection, relative/absolute tolerances, and CLI success/mismatch paths. The previous complete serial suite passed **278 tests, 4 skipped, 0 failures, 0 warnings** across all six XCTest bundles.

The capture path now also includes:

- `TinyTitanCaptureLoader`, which validates frozen FP16 manifests, every artifact hash and byte count, complete executed-token coverage, numeric position order, run identity, tensor encoding, and route/QSA/PLE probe consistency. Known TT-only diagnostic tensors are explicitly excluded from the common surface; unknown activation stages fail closed.
- `ReferenceCapture` trace conversion with exact range/integrality checks for routes, QSA selections, and PLE rows. Bounded traces retain PLE row IDs at nonprobe positions and collect complete logits only at selected positions.
- `ttdd reference --capture <capture.json> [--max-new <count>]`, using the existing trace output unchanged. Greedy generation feeds each output into the next position, includes terminal `248044`/`248046`, validates token range and context bounds, and writes the normalized capture atomically under the TTDD root.
- Layer-entry residual records for the common tensor surface.

Fourteen fast capture/decode/option tests and the real synthetic 48-layer forward regression pass. The final complete serial suite on this capture implementation passed **292 tests, 4 skipped, 0 failures, 0 warnings** across all six XCTest bundles. Real one-token TT/TTDD smoke captures now exist and match generated IDs `3709,5513` after the GDN/Q8 corrections, but continuous residual tolerances still fail at layers 37/38. Corrected TT captures now cover the common layer-3 surface. The subsequent raw-projection/provider and TB4Net tree passed **334 tests, 4 skipped, 0 failures, 0 warnings** across seven bundles. See `2026-12-01-real-fp16-parity.md`; neither smoke nor 32K parity is passing.
