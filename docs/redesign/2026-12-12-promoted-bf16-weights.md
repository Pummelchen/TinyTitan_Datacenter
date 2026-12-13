# Promoted bf16 dense weights — storage, dispatch, and the fail-closed boundary

Status: implemented (`332a3df7`…`9fbcd7d7`), patched, resealed, gated, and
adopted as the default node tree (`models/qwen38-flash-next-hybrid`, 289 `BF16`
placements/node, +102.4 MiB/node, peak 4,396–4,401 MiB, zero swap, deterministic
promoted frozen sequence `[3709, 27, 91, 316, 52933, 91, 29, 837, 198, 262, 364, 803]`
across 4/4 ranks; pure Q8 preserved side-by-side as `models/qwen38-flash-next-hybrid-q8`).
In a 3-pair interleaved A/B on the canonical prompt, the promoted BF16 install
measured 107.45 vs 91.26 ms/token (−15% decode throughput vs pure Q8) and was
adopted as the default by owner direction; promoted ANE base + GDN-aux sidecars
were also regenerated and distributed (`93d30b3e`).

## 1. Why these weights

The routed experts stay inline Q4 and the decode path is otherwise inline Q8.
Eight **dense** projections were selected for promotion to a raw `bf16` record
because they are tiny next to the expert set, are on the critical path every
token, and lose accuracy under group-64 Q8:

| Group | Tensor stems |
| --- | --- |
| Router | `.mlp.gate` |
| Shared gate | `.mlp.shared_expert_gate` |
| HC inject | `.block_inject_weight` |
| GDN decay/beta | `.linear_attn.in_proj_a`, `.linear_attn.in_proj_b` |
| PLE key | `.ple.key_proj` |
| QSA indexer | `.self_attn.indexer.index_q_proj`, `.self_attn.indexer.index_k_proj` |

The measured storage cost is **102.4 MiB/node**, which is why the physical
footprint allowance moved from 5,120 MiB to **5,222.4 MiB (5,476,083,302
bytes)**. The expert cache budget is unaffected (3,400 → 4,080 dual-stride
slots, 2,709.4 MiB).

## 2. Format

`TensorPlacement` carries an optional `precision`:

- absent → the slot default (an inline Q8/Q4 tile);
- `"BF16"` → a raw little-endian `bf16` matrix, row-major, sliced exactly like
  the Q8 record it replaces (same `shape`, `logicalRange`, `logicalDimension`),
  padded to the 16 KiB record boundary.

The vocabulary is **closed**: any other marker fails at load with
`PackageError.invalidStoragePrecision`. `TensorPlacement.bf16Precision` and
`.isPromotedBF16` are the only accessors.

Writer: `tools/patch_promoted_bf16.py` rewrites `payloads/dense.bin` record by
record, updates every dense `payloadRange`, adds `precision: "BF16"` to the
promoted placements, and recomputes only the `dense.bin` digest in
`receipt.json`. Untouched payloads are hardlinked. `--dry-run` writes nothing.

## 3. The invariant that makes this safe to stage

Two guards, both fail-closed:

1. **Unknown precision is rejected at load** (`invalidStoragePrecision`).
2. **Every inline-Q8 reader refuses a promoted record**
   (`DistributedBackendError.promotedRecordReadAsQ8`), enforced inside
   `readQ8SliceIntoBuffer` — the single choke point every Q8 tile read funnels
   through, including the fused projections and the CPU dequantizer. The
   precision probe (`isBF16Weight`) is scoped to this rank's placements, so a
   manifest that also lists other ranks' records cannot answer for a record this
   node does not read.

Consequence: an unwired consumer can no longer misinterpret a bf16 record as Q8
tiles and decode silently wrong. It stops. This is what lets the converter and
the patch tool land before every consumer is wired.

## 4. Kernel selection

- `gemv_bf16` / `gemm_bf16`: bf16 weights, **fp32 activations**, fp32 output.
  The GEMM keeps the 8-token tile shape of `gemm_q8_g64_inline_b8`.
- Semantics differ from the Q8 path by design: the inline-Q8 kernels round the
  activation vector to FP16 before the group dot product; the bf16 kernels do
  not. Promoting a weight therefore also removes that activation rounding for
  that projection. Expect small numeric movement, not bit equality, when a
  package is promoted.

## 5. What is wired

Every consumer of the eight stems in the TP decode/prefill runtime branches on
the placement's storage precision:

| Stem | Consumers wired |
| --- | --- |
| Router `.mlp.gate` | handle GEMV/GEMM, single-token local path, batch router, `q8ProjectRaw` |
| HC inject `.block_inject_weight` | `hcWrite`, `hcWriteBatch`, `hcWriteReadRouter(+Batch)`, `flushMLPWriteToGPU`, CPU dequantizer |
| Shared gate | split out of `fusedGateUpScalar`: nine single-token GEMV sites + two batch scalar GEMMs |
| GDN `in_proj_a/b` | fused assembler, single-token, fast path, batch (per-section GEMMs, own output buffers), handle |
| PLE `key_proj` | fused assembler, non-fused path, both fused fast paths, handle |
| QSA `indexer.index_q/k` | fused assembler, single-token, handle, batch (per-token bf16 GEMVs at the unchanged output offsets) |

Design rules that keep an unpromoted package identical:

- the Q8 branch keeps the **same rows, tile offsets, rounding boundary and
  dispatch count** as before the split;
- promoted members are contiguous row blocks of the fused projections
  (a/b at the end of GDN, iq/ik at the end of QSA, key at the front of PLE), so
  the promoted path writes the **same output offsets** and every downstream
  consumer is untouched;
- a package that promotes only half of a pair (`in_proj_a` without
  `in_proj_b`, `index_q` without `index_k`) is rejected with
  `unsupported("mixed precision for …")` rather than composed.

## 6. What is deliberately not wired

| Surface | State | Why |
| --- | --- | --- |
| ANE prefill partitions | **not promoted** | Stage weights are baked into the compiled Core ML artifacts and bound to the package digest. Promotion requires regenerating the affected sidecars, otherwise prefill and decode would compute those projections at different precision. |
| Pipeline `serve-pipeline` stage packs | separate artifact | `PipelineStageFullEngine`/`BatchExecutor` read `qwen38-v4-pp-q3` stage files with their own manifest, not the TP node package. A promoted pipeline needs its own packing path; nothing here changes those artifacts. |
| MTP adapter | not applicable | MTP is dropped as a speed target. |
| Unsharded reference operators | unchanged | They read the source tensors directly and are the parity oracle. |

## 7. Tests

`Tests/RuntimeTests/PromotedBF16WeightsTests.swift`:

- `testPromotedRecordIsRejectedByInlineQ8Reader` — the Q8 reader throws
  `promotedRecordReadAsQ8` for a `BF16` placement.
- `testUnknownPrecisionMarkerIsRejectedAtLoad` — `"F16"` is refused.
- `testGDNRejectsMixedPrecisionPair` — `a` promoted, `b` absent → `unsupported`.
- per stem (`GDN`, `QSA`, `PLE`) a promoted and an unpromoted case, each
  asserting the assembled buffer size and comparing every output row against
  an independent oracle: inline-Q8 sections against
  `DistributedBackendFixture.q8Project`, promoted sections against a
  double-precision bf16 dot product.

These are GPU tests and therefore run on the nodes, not the MacBook.

Run on node1, `swift test -c debug --filter PromotedBF16WeightsTests`, 2026-12-11:
**9 executed, 0 failures** — including both branches of every stem, so the
unpromoted path is proven to produce the documented Q8 result on hardware and
the promoted path to produce the bf16 result.

Regression evidence for the untouched Q8 path: the affected suites
(`DistributedBackendTests`, `DistributedBackendAttentionTests`,
`DistributedBackendLoopbackTests`, `DistributedObservationTests`,
`PackageTests`) plus the new suite were run on node1 at the parent `95f270ef`
and at HEAD. The failure signature set is **identical** (16 assertions, same
tests, same messages): the change adds no failure. Those 16 are a pre-existing
node1 cluster, not a property of `main` — the GDN oracle test alone fails 10 of
them at the pre-promotion commit `e79eb123`, alongside four expert-slab
`shortRead` fixtures and one missing `layers.3` HC placement. They are recorded
as tracker decision D12. The same interrupted run exposed a separate real bug —
capture artifact paths derived by character count instead of canonical
components — which is fixed (`50d514da`, `15b94654`) and takes the two
capture-loader suites to 17/17 on node1.

Writer/loader agreement was audited as well: the tool writes a plain SHA-256 of
`dense.bin`, which is exactly what `StreamingFileSHA256` verifies, and the
receipt's `fileDigests` really is a `{path, digest}` list, which is how the tool
edits it.

## 8. Gate before a promoted package may be used

1. Regenerate the ANE prefill sidecars for the promoted stages and re-bind the
   package digest (`tools/package_ane_prefill.py`, `tools/export_ane_*.py`,
   `tools/stage_ane_source.py`).
2. `tools/patch_promoted_bf16.py --dry-run` against a real node package and
   review the plan (record layout, ranges, digest).
3. Patch one node, run the frozen five-token gate on all four ranks, then a
   paired decode A/B against the Q8 package at the campaign workload.
4. Re-measure the physical footprint: the allowance is 5,222.4 MiB, but the
   promoted path must show the 102.4 MiB it was raised for and still zero swap.
