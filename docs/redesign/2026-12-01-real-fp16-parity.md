# Real TT ↔ TTDD FP16 parity status — 2026-12-01

## Status

**2026-12-02 update:** the distributed candidate produced `[3709, 1, 248046]`, diverging from the frozen TT second token. Two runs of baseline `0d99dd7b` reproduced `[3709, 5513, 4961, 328, 248044]`; tokens after token 2 are build-repeatability evidence only. B1 failed during execution; B2 and both HEAD runs reproduced `[3709, 1, 248045, 1, 11069, 328, 248044]`, so current physical parity fails. The complete integrated test bundles built; their node execution is in progress. See [the current status](2026-12-02-current-status.md).

The real gate is **not passing yet**. A one-prompt-token smoke capture now produces exact matching generated token IDs `3709,5513`, but continuous residuals still exceed the predeclared FP16 budget at layers 37 and 38. No 32K parity result exists.

## Frozen inputs and execution

- Verified SSDAI install manifest SHA-256: `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b`.
- Initial TT source revision: `178ed97afb3f2ff899e5d7e4408fd0b8a470bd10` (clean). The decode drain reference is TT `545b80ca0c89f9c085b281bc5c5bb5fcfc8dc699`; the row-aligned prefill reference is TT `b416572f982259314f009e3daf781d845095a4c5`. Both change capture instrumentation only, not inference arithmetic.
- Current row-aligned TT release binary SHA-256: `ede5e8ea41c661ccbe570984f36ef51bc5b9185c70609380ebce62883904963b`. The original stale binary rejected raw-ID capture flags and was not used for valid evidence.
- Raw prompt IDs: `[100]`; maximum two generated tokens; greedy, FP16 KV, 32K context, no sampling or MTP.
- TT probe positions `0,1`, layer detail limit 3, QSA budget 2048, 256 MiB capture budget.
- TTDD uses chunk size 1 and the same probe positions and 256 MiB budget. A 64 MiB initial attempt failed closed with `byteLimitExceeded` and was discarded.

## TT reference repeatability

A fresh TT capture at `b416572f` generated the same IDs `3709,5513` with the same frozen inputs. All 492 manifest artifact hashes/counts passed. Against the compatible fixed TT capture, all 491 artifacts excluding `capture-run.json` matched paths; all 489 non-decision artifacts were byte-identical, and both decision records matched after excluding `run_id`. This establishes TT reference repeatability, not TTDD parity.

## Confirmed fixes

1. **GDN output normalization:** TTDD incorrectly divided the gated output by an additional `sqrt(Dv)`. The first mismatch was layer-0 attention output index 0: TT `0.12384033`, TTDD `0.010948181`, approximately the erroneous `sqrt(128)` factor. Removing the division passed the corrected independent operator oracle and the full synthetic 48-layer forward regression.
2. **Q8 GEMV structure:** TTDD now matches TT's `dequant_int8_gemv_simd` structure: two codes per lane, group-factored scale/bias, ordered FMA, and 32-lane reduction. A focused synthetic oracle passes. This resolved the earlier layer-2 HC-read outliers and preserved exact generated IDs after the GDN correction.
3. **Capture semantics:** numeric position ordering, complete executed-token coverage, artifact hashes, exact PLE IDs in bounded mode, per-position bounded logits, common layer retention, TT prefill-head relocation, and direct-logit deduplication are covered by synthetic tests. `ttdd compare` accepts either normalized JSON or a frozen TT directory and names missing/unexpected tensors.

## Rejected experiment

A reconstructed TT Q4 full-block/remainder implementation was tested against the real capture. It moved the first mismatch earlier and changed the second token incorrectly. The experiment was fully reverted, including its helper and test. No Q4 performance or correctness claim is made.

## Remaining mismatch and reference gap

With exact generated IDs `3709,5513`, the first remaining failure in the captured common surface is layer-37 entry index 403: TT `-0.41186523`, TTDD `-0.40820312` (difference `0.00366211`). At index 2311 the difference is `0.00488281`. Three of 10,240 layer-37 values exceed the frozen budget. A diagnostic-only correction of those values advances the comparison to layer-38 entry index 403: TT `-0.38330078`, TTDD `-0.3798828`. These diagnostic copies are not evidence of a pass and are not committed.

TT's original decode capture lacked `L3_mlp_out.f16` because it checked the next loop index rather than the completed layer. TT `545b80ca` corrects that guard and adds final-layer drain records. A fresh capture with this revision now covers the full common surface and directly reaches the layer-37 residual mismatch; no diagnostic tensor removal is used. The earlier diagnostic copies remain non-evidence.

Separate experiments with TT-style gated-shared/MoE combine rounding, GDN reduction ordering, and HC grouped-norm reduction were rejected by real-output gates. They respectively produced second-token `248046`, `248046`, and `1`, with earlier continuous divergence. All three experiments were fully reverted. The verified baseline retains only the GDN output-scaling and Q8 arithmetic corrections.

## Verification

The complete serial suite on the corrected capture/GDN/Q8 implementation passed **298 tests, 4 skipped, 0 failures, 0 warnings** across six XCTest bundles. After raw FP32 gate/up wiring, the explicit unrounded-provider contract, and TB4Net integration, the final suite passed **334 tests, 4 skipped, 0 failures, 0 warnings** across seven bundles. This verifies the implementation and synthetic gates; it does not override the real continuous-parity failures above.

## Per-slot MoE evidence

Instrumentation now exposes TTDD's existing post-SwiGLU activations in route-slot order and maps TT `moe_acts` without changing arithmetic. Across two positions and layers 0–2, 7,457/38,400 activation values are bit-exact; the maximum absolute difference is 0.0009765625. This is not yet proof of a Q4 defect: layer-0 attention and MLP inputs already differ before Q4. All route IDs at layers 0–2 match at both positions. Across all layers, two route-order swaps occur at position 0 (layers 20 and 21), while selected sets remain equal.

TT `f8c996d8` supplies `moe_layer<L>_slot<S>_gate.f32` and `moe_layer<L>_slot<S>_up.f32` before SwiGLU. TTDD now records its existing raw gate/up results in the same router-rank order; normalized captures expose `layer<L>.mlp.routed.gate` and `layer<L>.mlp.routed.up` as FP32 tensors. The loader accepts captures without this opt-in surface and rejects incomplete pairs or inconsistent slot widths. Focused synthetic loader, builder, comparator, and runner tests cover the wiring. No real same-input gate/up capture has been run yet, so there is no raw-projection parity measurement and no new arithmetic conclusion. Raw TT gate/up artifacts are decode-only: the paired diagnostic must select only position `1` in both engines, because prefill position `0` makes TT capture freezing fail and would create asymmetric tensor coverage.

## Router-tie diagnosis for rejected experiments

The rejected arithmetic variants all collapse a real FP32 router margin into an FP16 tie at position 1, layer 5. TT's FP32 logits for experts 288 and 80 are `-4.071483612` and `-4.072058201`, selecting 288; the affected TTDD variants produce equal FP16 values and select lower-index 80. The true margin is only `0.0005746`. TT's active router writes unrounded FP32 SIMD results, while TTDD's Q8 helper currently rounds to FP16 before selection. This artificial route flip prevented the rejected variants from being evaluated as local arithmetic evidence. TTDD now has an explicit unrounded Q8 path for router selection; ordinary projections and FP16 route weights remain unchanged. Focused raw-FP32 and capture tests pass. A fresh real capture preserves generated IDs `3709,5513` and reaches the same layer-37 residual mismatch without the artificial route flip. Previously rejected Q4/HC variants must be reevaluated independently against this corrected router baseline.

## Distributed corrections

The distributed GDN path now also removes the extra `sqrt(Dv)` division. On node2, the old implementation failed the independent oracle by that exact factor and the corrected path passed. Distributed router selection now retains raw FP32 Q8 outputs while ordinary projections retain FP16 rounding. Its node2 near-tie regression changed from rounded logits `[8032, 8032]`/expert 0 to raw `[8032, 8032.5]`/expert 1 as required. These focused results do not complete real layer or 32K parity.

The distributed observation surface now exposes exact layer entry, both HC reads, attention output/residual, MLP output/final residual, routes/raw router logits, real QSA scores/selections, and PLE row IDs without changing execution. The three new observation tests and 18 neighboring executor/attention tests passed on both node2 and node3 from source-free bundles. This enables the CLI parity driver; it is not itself a real model-layer pass.

## Next gate

Investigate the remaining accumulation drift without widening tolerances, then capture both engines twice and require deterministic exact discrete decisions/tokens plus continuous budgets. TT `b416572f` now supplies selected-row prefill probes with canonical decode names. A four-prompt-token pair using TT chunk 32 and TTDD per-position records reaches the same layer-37 residual mismatch with complete coverage. TTDD's head-position policy now excludes final mixer/logits from early prompt probes; its focused tests pass. Before the full 32K case, implement bounded streaming decisions rather than retaining every route/QSA/PLE record in memory. TT rejects prefill chunk size 1; production TT uses chunk 32.


## PLE row identity in reference captures

The TTDD unsharded runner now records PLE row IDs as unsigned 32-bit integers before converting their trace display values to FP32. For prompt token 100 with EOS-padded history, 12 of the 16 global row IDs from the verified install change when converted to FP32 and back. For example, 66,434,789 becomes 66,434,788. This affected trace comparisons after the correct row had already been read from the table. The normalized capture retains exact IDs for probes and nonprobes. Historical float-only traces with IDs at or above 16,777,216 require recapture for an exact comparison. Fresh node captures remain required for the model parity gate.
