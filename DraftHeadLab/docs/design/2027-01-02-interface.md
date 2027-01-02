# DHT-23 — Draft-Head Interface & Fine-Tune Design Note

Date: 2027-01-02 (MacBook-only coding session; node contact prohibited)
Status: Code-verified against committed HEAD (`21039e76`). All line/symbol citations checked via `git show HEAD:...`.

## 0. Headline correction to the plan

The wiki plan's DHT-23 option (a) — "pure token-input head, no trace harvest needed" — is
**factually wrong for the committed production engine**. The production `NanoMTPDraftEngine`
is an **EAGLE-hybrid** head: it consumes `(tokenID, targetHidden[3072])` pairs, not bare
token IDs. Consequence:

- Fine-tuning the **existing** head still requires a **light single-point capture** of
  `(tokenID, finalHidden[3072], target argmax)` from the production path — but only ONE
  tap point (`state.finalHiddenBuf`), not multi-tap EAGLE-3 traces.
- **No engine changes and no re-pack format changes are needed** for option (a): the capture
  is additive logging on the existing fill sites, and the existing `mtp_experts.bin` +
  `mtp_linear` layout is reused as-is for re-pack (DHT-24 stays descoped for option (a)).
- Option (b) (new multi-tap architecture, EAGLE-3-style) is the path that needs heavier
  capture + DHT-24 repack work.

## 1. Interface (code-verified)

`NanoMTPDraftEngine.forwardBatch(tokens:targetHiddensPtr:forPrefill:)`
(`V3/Sources/Mistral5Nano/NanoMTPDraftEngine.swift:385`, HEAD):

```
public func forwardBatch(
    tokens: [Int],                      // 1...Self.maxBatchV (maxBatchV = 4, line 34)
    targetHiddensPtr: UnsafePointer<Float>,  // N * hiddenSize(3072) Float
    forPrefill: Bool = false
) throws -> UnsafePointer<Float>
```

Forward pass structure (lines ~398–430):

1. **Token embedding**: vocab-parallel `embeddings.writeLocalEmbedding(token:into:)` per
   token into `eagleEmbBuf`, then a single batched all-reduce (`[N * 3072]`, layer 252,
   phase `.attention`).
2. **Hidden copy**: `memcpy(eagleHidBuf.contents(), targetHiddensPtr, N * hidden * 4)` —
   the target hidden arrives pre-computed from the caller.
3. **EAGLE Dual-RMSNorm concat**: `eagleDualRMSNormConcatPSO` computes
   `normE(emb) || normH(hid)` into `eagleConcatBuf` (`[N, 6144]`), using `normE`/`normH`
   weights aliased from `trunk.buffer` at `handles.normE.offset` / `handles.normH.offset`.
4. **TP4-sharded `mtp_linear`** `[768, 6144]` (9.0 MiB/rank in `NanoTrunkSlab`) projects
   the concat down to 768, then the MTP expert block (layer 255 in `mtp_experts.bin`,
   ~408 MiB ≈ ~200M params BF16, via `expertSlab` + `POSIXExpertVictimCache`) and a
   shortlist `lm_head` (24.5 MiB; 16,384 rows rank 0 / 4,096 peer ranks) produce
   `DraftCandidate{tokenID, logprob, top1Margin, usedShortlist}`.

**Tap point**: the backend fills `mtpPendingEagleHiddens` from `state.finalHiddenBuf`
(label `"nano.prefix.mtpHidden"` — the target's FINAL-layer hidden, i.e. the output of the
last RMSNorm) at `NanoDistributedBackend.swift` ~lines 1624, 1907, 2097, 2335, 2407–2410,
5753–5758 (queue declared ~line 661). Single tap point, Float, 3072 dims.

**Implication for capture**: a harvest record needs exactly
`(tokenID, finalHidden[3072] Float, targetArgmaxTokenID)`. 3072 Float32 = 12,288 B per
token (12 KiB); at bf16 storage 6 KiB/token. Harvest rate ~0.3–1.0 MB/s at 3 taps was the
old estimate — at ONE tap it is ~0.1–0.35 MB/s, i.e. ~0.4–1.3 GB per 6–8 h night. Very
manageable; compression ( bf16 + optional LZ4) can cut this further.

## 2. Init strategy (PD-13: fine-tune from existing weights)

Fine-tuning starts from the **shipped** head weights:

- `mtp_experts.bin` layer-255 slices (MXFP4-quantized expert records, 816 KiB slices) —
  these must be **dequantized to BF16** by a reverse converter before MLX training
  (DHT-08 repack must include an MXFP4→BF16 decode path; the forward converter
  `tools/convert_mistral5nano.py` shows the exact record layout).
- `mtp_linear` `[768, 6144]` + `normE`/`normH` live inside the trunk slab
  (`NanoTrunkSlab`, BF16) — extractable directly.
- Shortlist `lm_head` rows alias `trunk.buffer` at `trunk.topLevel.lmHead.offset`
  (zero extra RAM) — the full lm_head is in the trunk weights.

So the fine-tune init set = {mtp_linear, normE, normH, layer-255 experts (dequantized),
lm_head rows}. All are present in the deployed artifacts; no retraining from scratch.

## 3. Supervision options (with cost)

| Signal | Capture cost | Training value |
|---|---|---|
| Next-token cross-entropy vs captured target argmax | Free (argmax already computed by target) | Primary loss; directly optimizes top-1 acceptance p |
| Hidden-state regression (draft output hidden vs target finalHidden) | Free (both captured) | Auxiliary loss; stabilizes features, cheap |
| Top-k logits distillation | Costly: needs full lm_head over vocab per token on the node | Optional later; not needed for v1 |

Recommended v1 loss: `L = CE(draftLogits, targetArgmax) + λ * MSE(draftHidden, targetHidden)`
with λ small (0.1–1.0, tunable). Greedy argmax capture is sufficient — see §4.

## 4. Loss vs sampling mode

Production serves BOTH greedy (temperature 0) and stochastic `min_p` sampling. The
draft head's job is to propose tokens the target will ACCEPT. Under greedy, acceptance =
(top-1 match). Under `min_p`, acceptance = sampled token ∈ target's plausible set.

- Train primarily on **greedy argmax** (cheap, deterministic, directly measurable via
  existing backend counters `mtpAcceptedDraftCount` / `mtpProposedDraftCount`).
- The existing `DraftCandidate.logprob` + `top1Margin` support stochastic verification
  already; a head trained on argmax still improves stochastic acceptance because min_p
  sampling concentrates on high-probability tokens.
- Eval must measure BOTH modes (docs/metrics.md pins this); do not tune exclusively to
  greedy if stochastic sessions dominate real usage.

## 5. Tap layers

The engine consumes exactly ONE tap: the **final-layer hidden** (`state.finalHiddenBuf`).
There is no multi-tap input in the committed head. Therefore:

- Option (a) fine-tune: capture final hidden only. Done.
- Option (b) multi-tap (EAGLE-3-style fusing taps {2, 20, 39} like the public
  `eagle3_v10_crown.safetensors` overlay): would need engine changes to expose intermediate
  layer hiddens + a new concat/projection — that is DHT-24 territory and a bigger project.
  Not required for the first fine-tune win.

## 6. K-sizing analysis (code-verified — answers the open buffer question)

**Buffer sizing is K-independent; `TTDD_NANO_MTP_K=3` cannot overflow buffers.**

- Draft-engine scratch buffers are allocated at fixed `V = Self.maxBatchV = 4`
  (`NanoMTPDraftEngine.swift:34,165`): `eagleEmbBuf`, `eagleHidBuf`, `eagleConcatBuf`,
  `eagleLinShardBuf`, `residualBuf`, `outHiddenBuf` — all sized for 4 tokens regardless
  of runtime K.
- Verify-path buffers sized at fixed `V = Self.maxVerifyV = 4`
  (`NanoDistributedBackend.swift:95,222`; `verifyCausalTokens` guards `V in 1...4` at
  line 8998–9000).
- Runtime K resolution (`Mistral5NanoServeCommand.swift:1616–1624`, also :3747):
  `K = min(maxVerifyV - 1, max(1, Int(env["TTDD_NANO_MTP_K"]) ?? profile.mtpMaxDrafts))`
  → K ∈ {1, 2, 3}; profile default `mtpMaxDrafts = 2` (`NanoQualityLossProfile.swift:225,246`),
  3 at higher quality-loss tiers (:265,:284).
- Wire guard accepts `mtpMaxDrafts in 0...8`
  (`Mistral5NanoServeControl.swift:718`) but ServeCommand clamps to ≤ 3 before sending.
- The L1-slot carve-out for MTP (128 slots single-session / 384 multi-session,
  `NanoDistributedBackend.swift:808–821`) is driven by **`enableMTP`** (profile quality
  tier), NOT by K. Changing K at runtime resizes nothing.

**Conclusion**: pinning K via `TTDD_NANO_MTP_K` in evals is memory-safe today. The open
performance question is not buffer safety but the cold-cache regression (static K=2 costs
−4.0% cold decode: 12.14 → 11.65 tok/s because V=3 verification touches ~2.6× more unique
experts, +74.5% cold NVMe reads) — which is why evals must measure cold and warm separately
and why the adaptive-K gate (other AI's uncommitted WIP, NOT in HEAD) matters.

## 7. stepTime(K, acceptance) model

From docs/metrics.md (pinned): `E[A] = 1 + Σ_{i=1..K} p^i` (includes bonus token),
`stepTime(K, acceptance) = draftTime(K) + verifyTime(K+1)`, and
`tok/s = E[A] / stepTime`. True Nano baseline numbers (acceptance 51.7–64.7%, K=2,
12.69 tok/s sustained / 21.7–24.6 peak) come from
`docs/redesign/2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md`.

**Deferred to cluster** (DHT-04): measuring draftTime(K) and verifyTime(V) per K on the
nodes to fit the model constants. MacBook cannot run TTDD binaries (AGENTS.md). The model
shell and metric definitions are ready in `docs/metrics.md`; only the cluster measurement
fills in the constants.

## 8. Decisions recorded

- DHT-23 option (a) corrected: light single-point capture required (not zero capture);
  no engine changes, no re-pack format change; DHT-24 descoped for option (a).
- K-sizing question CLOSED: buffers fixed at V=4; env K ≤ 3 memory-safe; L1 carve-out is
  enableMTP-driven, not K-driven.
- Init = dequantize shipped MXFP4 layer-255 slices + extract trunk-slab mtp_linear/normE/normH.
- v1 loss = argmax CE + small hidden-MSE auxiliary; eval both greedy and min_p.
