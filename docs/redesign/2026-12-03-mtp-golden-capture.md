# MTP first-draft golden capture and field diff — 2026-12-03

The decode fix (see [token-3 regression fix](2026-12-03-token3-regression-fix.md))
made a qualified target run available, which is the precondition the previous
session recorded for producing a real TT first-draft golden. This is that
artifact and the field-level comparison against the TTDD production draft.

## Inputs (all on-node)

- Target hidden: `ttdd-e11ecfc1 run --rank 3 --prompt-tokens 100 --max-tokens 12
  --mtp-k 1 --dump-target-hidden tmp/target-<tag>-rank3.f16` on the receipted
  fixed binary. The dumped 20,480-byte FP16 prefill boundary residual is
  identical (`9ee39621cc73a01b…`) across all four ranks.
- TT golden: `TTMTPCapture --model reduced.ssdai --target-hidden <that file>
  --output tt-golden-run` on node4 (reduced install SHA-bound to TT
  `f8c996d8…`; `validate_capture.py` passed the full field/byte/hash manifest).
- TTDD draft: same run also wrote `--dump-mtp-draft-fields`, the production
  first-draft stages via the new `MTPDraftExecutor` stage sink.

## Ordered-field diff (`compare_draft_fields.py`)

`benchmark/results/2026-12-03/draft-field-compare.json`. Frozen field order,
frozen FP16 budget (atol 2⁻¹⁰, rtol 2⁻⁸):

| Field | Status | Note |
| --- | --- | --- |
| target_hidden | **exact** (10240/10240) | shared input, bit-identical |
| **prefc_fused** | overTolerance, max 0.262 | **first unequal field** |
| attention_input … mixer_output | overTolerance | cascade from prefc_fused |
| route_ids | mismatch at index 2 | downstream of MoE input |
| draft token | TT `373` vs TTDD `96081` | both wrong vs target `5513` |

## Interpretation (not yet a fix)

Because `target_hidden` is bit-exact and the FC weights come from the same
base-bound BF16 overlay, the pre-FC fusion structure (grouped norm → mean
collapse → `fc_hidden`; embed → norm → `fc_embedding`; sum) cannot diverge from
the hidden branch alone. The remaining input that differs between the two
engines is the **embedding row feeding the `fc_embedding` branch**: TTDD reads a
Q8-dequantized `model.language_model.embed_tokens.weight` row through
`DistributedBackend.embeddingRow`, whereas the TT capture uses its reduced
model's embedding. A quantized-versus-exact embedding row would shift the
embedding projection, which is added into `prefc_fused`, matching the observed
first-unequal position and magnitude.

This is a measured discriminator, not a proven root cause: confirming it
requires a controlled A/B. The TTDD side now emits the branch decomposition
(`collapsed`, `projected_hidden`, `normalized_embedding`, `projected_embedding`
via `MTPPreFC.combine`'s stage sink, commit `9676ca14`, deployed as
`bin/ttdd` SHA `128f0f2e…`), so the next step is to have the TT capture split
the same two branches (its `encodeResidualAdd` folds them in one command
buffer, so a mid-fusion commit+dump is needed) and re-diff. Whichever branch
first diverges is the convention to fix. No MTP acceptance claim follows from
this document. Both draft tokens here are still wrong against the `5513`
target, so useful acceptance is not yet demonstrated on the fixed decode
either; TT's 86.9% is measured in its full multi-token target context, not from
this isolated single-residual capture, so the golden validates the field
plumbing and the pre-FC input, not an acceptance reference.

## Artifacts

- `benchmark/results/2026-12-03/tt-golden/` — validated golden capture
  (manifest + 12 ordered fields + draft_token.txt).
- `benchmark/results/2026-12-03/ttdd-draft/` — TTDD production first-draft f32
  stage fields + manifest.
- `benchmark/results/2026-12-03/ttdd-draft-<tag>-rank3.json` — the run report.
- `benchmark/results/2026-12-03/draft-field-compare.json` — the diff.

## Branch attribution result (2026-12-03, later)

The TT capture was extended (`collapsed`, `normalized_embedding`,
`projected_embedding` dumps; capture patch hunk `@@ -105,6 +110,20 @@`, validator
and comparator updated) and rerun on node4 against the same bit-exact
`target_hidden`. Attribution with the original `mtp.safetensors` BF16 weights:

| Field | Result |
| --- | --- |
| collapsed (hidden branch, normalized+mean) | matches TT: 0/2560 over tolerance |
| normalized_embedding | **bit-identical 2560/2560** — embedding row source is NOT the issue |
| projected_embedding vs original W·x | **TTDD matches to 0.00048; TT golden differs by 0.058** |

Conclusion: TTDD's pre-FC fusion is faithful to the exact BF16 MTP weights;
the earlier "first unequal field" is a property of the **reduced TT sidecar**
(its dense mtp projections are repacked by the pinned TT pipeline and do not
reproduce the original BF16 matrix-vector exactly). TT's own fusion is, by its
source comments, an inferred convention whose only evidence is acceptance in
TT's full context. Therefore:

- The prefc_fused divergence does **not** demonstrate a TTDD convention bug.
- Draft-acceptance work continues on TTDD's own merits: warm longer-context
  K=1 acceptance (256-token prompt) on the fixed decode measures whether the
  short-gate 0/4 was a cold-start artifact; the reduced golden remains a
  plumbing instrument, not the acceptance oracle.
