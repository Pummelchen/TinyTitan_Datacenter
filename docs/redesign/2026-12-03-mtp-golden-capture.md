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
requires a controlled A/B (feed the exact FP16 embedding row to the TTDD draft
and re-diff, or feed the Q8 row to the TT capture). That experiment is the next
step for M5-3; no MTP acceptance claim follows from this document. Both draft
tokens here are still wrong against the `5513` target, so useful acceptance is
not yet demonstrated on the fixed decode either.

## Artifacts

- `benchmark/results/2026-12-03/tt-golden/` — validated golden capture
  (manifest + 12 ordered fields + draft_token.txt).
- `benchmark/results/2026-12-03/ttdd-draft/` — TTDD production first-draft f32
  stage fields + manifest.
- `benchmark/results/2026-12-03/ttdd-draft-<tag>-rank3.json` — the run report.
- `benchmark/results/2026-12-03/draft-field-compare.json` — the diff.
