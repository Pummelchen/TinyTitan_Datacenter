# Mistral 5 Nano — Clean-Sheet TTDD Drafting Engine Plan (MTP v2: Zero-Replay Speculative Verification on `NanoDistributedBackend`)

> **Status:** Implemented & physically qualified on `node1`–`node4` (`100%` greedy & stochastic `min_p` token parity, `21.7–24.6 tok/s` peak on L1 hits, `12.69 tok/s` sustained, `0` swap; opt-in via `TTDD_NANO_MTP=1`; see **[Consolidated Qualification Report](2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md)**). Supersedes the failed legacy `Mistral5NanoBatch2Model` / `--mtp-speculate` MTP attempt (`3.17–4.65 tok/s` vs `9.16 tok/s` baseline) for Mistral 5 Nano.
>
> **Strategic Role in TTDD Roadmap:**
> - **Phase 1A (`S0`–`S5`):** Push `K = 0` single-token `NanoDistributedBackend` past **`> 15.0 tok/s`** (`≤ 66.6 ms/tok`) with async SSE, CPU AMX lookahead, CB coalescing, non-polluting prefill L1, and overlapped `>16K` DCP.
> - **Phase 1B (`D0`–`D5` — THIS PLAN):** Build the **Clean-Sheet TTDD Drafting Engine (MTP v2)** inside `NanoDistributedBackend` to break through the `~15–16 tok/s` `K = 0` DRAM-bandwidth wall toward **`20–26+ tok/s` single-session decode** (`0` swap)!
> - **Direct Synergy with Phase 2 (4-Session Mode):** MTP v2's `V = K + 1 ∈ {3, 4}` causal verification kernels (`batch3`/`batch4` BF16 trunk GEMM + `uniqueExperts` grouped MXFP4 + single fused multi-token `min_p` gather) share **85% of the exact same Metal kernels** needed for `D = 2..4` 4-session continuous batching — and allow **adaptive batch switching** (`MTP v2 ON` when `1–2` sessions are active for maximum single-user speed; `MTP v2 OFF` when `3–4` sessions already saturate `batch4`!).

---

## 1. Post-Mortem: The 6 Exact Reasons Every Previous TTDD MTP Attempt Failed

Earlier Mistral 5 Nano MTP runs (`2026-12-19-mistral5nano-mtp-acceptance.md`, `2026-12-19-mistral5nano-mtp-speculation-k1.md`, `2026-12-19-mistral5nano-target-overlap-and-mtp-profile.md`) proved that the **trained Mistral 5 Nano Eagle/MTP head itself has strong token quality**:
- Across 61 incremental decode positions: **`62.3%` token match (`114 / 183`)**, **mean accepted prefix `1.754` draft tokens/step** (`E[tokens emitted per step] = 1 + 1.754 = 2.754 tokens/step` at `K = 3`!).

Yet end-to-end throughput collapsed to **`3.17–4.65 tok/s`** (slower than `9.16 tok/s` `K = 0`) because of **six fatal implementation flaws** in the legacy architecture:

1. **Flaw 1 — Ran on the Legacy Pre-Unification Engine, Not `NanoDistributedBackend`:**
   - Legacy `Mistral5NanoBatch2Model` allocated per-tensor `Data` / `MTLBuffer` objects, lacked `NanoTrunkSlab`, lacked `SynchronizedGlobalExpertCache` (`expertSlab`), lacked direct-LUT MXFP4 (`nano_mxfp4_slab_w1/w2_direct_lut`), lacked `6 KiB` SRAM BF16 GEMVs (`nano_gemv_bf16_sx6k_r8`), and lacked dedicated P-core-pinned `pthread` workers.
2. **Flaw 2 — `batch2` Target Verification Was Slower Per Token Than Single-Token (`284 ms/pair` vs `218 ms` for 2 singles!):**
   - For `K = 3`, the old code did **NOT** run a true `4`-token (`V = 4`) forward pass — it ran **two sequential `batch2` passes** (`bonus + draft1`, then `draft2 + draft3`), doubling all 74 ring round-trips, doubling `2.2 GiB` trunk DRAM reads, and paying `20 ×` ungrouped expert dispatches per `batch2` call!
3. **Flaw 3 — Catastrophic "Rollback + Single-Token Replay" Penalty (`2.49 s` wasted in 64 tokens!):**
   - **Biggest bug of all:** When a `V = K + 1` verification batch `[t_0, d_1, ..., d_K]` rejected `d_{m+1}` (accepting `m < K` drafts), the old loop **restored the entire pre-step target snapshot and re-ran a full 40-block forward pass** just to recover valid state after `t_m`!
   - **Why that was completely unnecessary:** Target verification is strictly **causal** (`position i` only attends/convolves over `0..i`). At the end of the `V`-token verification forward pass, the model has **already computed the exact recurrent/KV state AND exact output logits at every prefix `0..m`**! Re-running the target model on rejection threw away `100%` of an already-completed 40-block pass.
4. **Flaw 4 — Unsharded `mtp_linear` (`37.75 MiB/rank` Replicated!) + Full `393 MiB` `lm_head` on Every Draft Step:**
   - Look at `node1/manifest.json`: `mtp_linear.weight` (`[3072, 6144]` BF16 = **`37.75 MiB`**) was **replicated in full on all 4 ranks** instead of column-sharded 4-way (`[3072, 1536]` = **`9.44 MiB/rank`**)!
   - Even worse: generating `K = 3` draft tokens ran the full `393 MiB/rank` `lm_head` **`3` separate times** (`3 × 393 MiB = 1.18 GiB/rank` of DRAM traffic — `~13.5 ms` of pure DRAM read just for draft `lm_head`s!).
5. **Flaw 5 — Uncached `mtp_experts.bin` Reads (`408 MiB/rank`) Outside `expertSlab`:**
   - `Mistral5NanoMTPBlock` read its `10` routed MXFP4 slices per draft token via ad-hoc `Data` callbacks (`30` slices for `K = 3`) instead of mounting `mtp_experts.bin` (`512 × 816 KiB = 408.0 MiB/node`) inside `NanoExpertResidency` (`L1 + L2 + F_NOCACHE`) — or keeping the top-128 Zipfian MTP experts (`102 MiB`) hot in `expertSlab` + `POSIXExpertVictimCache` (`408 MiB` fits **100% in RAM** across `L1 + L2` with **zero SSD reads**!).
6. **Flaw 6 — Extra `Prefix Update` Pass (`0.21–0.30 s`) & Broken `>2,048` Context:**
   - On acceptance, the old loop ran a *separate* MTP prefix-update forward pass instead of batch-updating the 1-layer MTP state during draft Step 1, and `snapshotAllVisibleState` copied the entire `2,048`-row KV buffer on CPU and failed completely above `2,048` tokens.

---

## 2. Clean-Sheet MTP v2 Mathematical Speedup Model on 4× Mac mini M2 (8 GB)

Let us check the exact physics on current `NanoDistributedBackend` (`K = 0` baseline = `66.5 ms/tok` = `15.04 tok/s` after Phase 1A):

- **Target `V = 4` (`1` bonus + `K = 3` drafts) Single-Pass Causal Verification Cost (`T_verify(4)`):**
  - **BF16 Dense Trunk + `lm_head` (`2.20 GiB/node`):** Read **once** for all `4` causal positions via register-tiled `nano_gemv_bf16_batch4` (`~25.5 ms` GPU vs `~23.0 ms` at `V = 1` — only `+2.5 ms`!).
  - **Routed MXFP4 Experts across 4 consecutive same-sentence tokens:** Adjacent tokens in one sentence share **`31.9%` pairwise overlap** (`2026-12-19-mistral5nano-route-overlap.md`), so `4` consecutive tokens activate only **`U ≈ 22–25` unique experts/block** (not `40`!). With `L1` warm (`~91%` hit rate) + CPU-AMX cross-layer lookahead + grouped unique-expert MXFP4 W1/W2, MoE GPU + overlapped NVMe wait costs `~24.0 ms` (vs `~16.2 ms` at `V = 1`).
  - **4-Token Causal GDP & Sparse Attention:**
    - `GDP` (`32` blocks): Fused `[4 × 4,632]` BF16 projection + **4-step in-SRAM recurrent kernel** (`nano_gdp_verify4_checkpointed`, keeping `192 KiB` `S` matrix in registers/SRAM across all 4 steps instead of reading/writing DRAM 4 times, while writing tiny `4 × 192 KiB` rollback checkpoints!) → `+1.2 ms` total across 32 blocks.
    - `Sparse` (`8` blocks): Causal `4`-query attention against history + 4-token lower-triangular self-tile, packed into **one** `allGatherRaw` ring exchange (`≤2K` single-CB all-visible; `>2K` batched 4-query DCP).
  - **74 Raw-L2 Ring Collectives (`4 × 3072` FP16 = `24 KiB` vs `6 KiB`):** Measured raw-L2 ring overhead grows by only `~3.5–4.5 ms` total across the token step, plus **one** `4`-slot `fastRingMinPSample` (`4 × 2,056 B = 8.2 KiB`).
  - **Zero-Replay Rejection Rollback (`0.05 ms`):** O(1) cursor rewind + `memcpy` of the accepted index `m ∈ {0, 1, 2, 3}`'s in-pass GDP checkpoint (`32 × 192 KiB = 6.0 MiB` in unified RAM = **`~0.08 ms`** — **zero target model replay ever!**).
  - **Total `T_verify(4)`:** **`~80–84 ms`** for `4` verified positions (vs `4 × 66.5 = 266 ms` sequential!).

- **Clean-Sheet `K = 3` Draft Proposal Cost (`T_draft(3)`):**
  - The MTP head is **1 block** (`1/40th` of the trunk = `78.82 MiB` BF16; **`50.5 MiB/rank`** once `mtp_linear` is TP4 column-sharded!).
  - **100% RAM-Resident MTP Experts (`0.00 ms` SSD wait!):** `mtp_experts.bin` is only **`408.0 MiB/node`** (`512 × 816 KiB`)! By storing hot MTP experts in `expertSlab` / dedicated `POSIXExpertVictimCache` (or frequency-pruned top-192 MTP experts = `153 MiB` in RAM + `F_NOCACHE` fallback for rare tail), MTP drafting takes **zero blocking SSD I/O**.
  - **Two-Tier Vocabulary Shortlist (`Speculative Fast-LM-Head`) for Draft Steps `1..(K-1)`:**
    - Full `lm_head` is `65,536` rows/rank (`393 MiB/rank`, `~4.2 ms`/call). Running full `lm_head` 3 times during drafting costs `~12.6 ms`.
    - **Breakthrough optimization:** Pre-sort / index a **`4,096`-token per-rank (`16,384` global top-frequency coding/English tokens, covering `>96%` of generated tokens!)** contiguous BF16 `draftShortlistLMHead` view (`24.5 MiB/rank` → **`0.28 ms/draft`** at `90 GB/s`!), OR use `SpecRouter`-style norm-filtered `lm_head` blocks during intermediate drafts `d_1, d_2`! (Target verification still checks against the **100% exact full `262,144` `lm_head`**, so **output distribution and mathematical exactness are 100% preserved — zero approximation ever reaches the user!**)
  - **Batched Prefix Catch-Up in Draft Step 1:** If the previous verify step accepted `m + 1` tokens (`1..4`), Draft Step 1 processes those `m + 1` Eagle `(emb, targetHidden)` pairs in **one single `batch(m+1)` 1-layer MTP pass** (`~3.8 ms`), followed by `K - 1 = 2` single-token MTP draft steps (`2 × 3.2 ms = 6.4 ms`).
  - **Total `T_draft(3)`:** **`~10.5–13.5 ms`** (down from `32.5–56 ms` in legacy MTP!).

- **Resulting Net Single-Session Throughput (`E[tokens] = 2.754` at measured `62.3%` acceptance):**
  $$\text{Wall per speculative cycle} = T_{\text{draft}}(3) + T_{\text{verify}}(4) \approx 12\text{ ms} + 82\text{ ms} = \mathbf{94\text{ ms}}$$
  $$\text{Net Single-Session Decode Speed} = \frac{2.754\text{ tokens}}{0.094\text{ s}} \approx \mathbf{29.3\text{ tok/s}} \quad (\mathbf{22\text{–}26+\text{ tok/s}}\text{ conservative with real ring/cache jitter!})$$
  Even at a conservative `K = 2` (`V = 3`, `E[tokens] ≈ 2.28`, `T_draft(2) ≈ 8.5 ms`, `T_verify(3) ≈ 75 ms` = `83.5 ms`), throughput is **`~27.3 tok/s`** (`+80%` faster than `15 tok/s` `K = 0`!), with **100% lossless target distribution parity** (exact greedy match & exact Levy/rejection-sampling match for `min_p = 0.005, temp = 1.0`).

---

## 3. Six Pillars of the Clean-Sheet TTDD Drafting Engine (MTP v2)

1. **Pillar 1 — Native `NanoDistributedBackend` Residency & TP4-Sharded `mtp_linear` (`0` Swap, `< 4,342 MiB` `IOGPU`):**
   - Load the 25 MTP trunk tensors directly into `NanoTrunkSlab` at startup — **column-sharding `mtp_linear.weight` (`[3072, 6144]` → `[3072, 1536]` per rank = `9.44 MiB` instead of `37.75 MiB`)** and row-sharding `mtp_layers.0.routed_expert_down_proj` (`[192, 3072]` = `1.125 MiB/rank`), so total MTP trunk cost is only **`47.0 MiB/node`**.
   - Mount `mtp_experts.bin` (`512 × 816 KiB = 408.0 MiB/node`) directly into `NanoExpertResidency` using `ExpertKey(layer: 255, expert: eid)` so MTP routed experts use the exact same `expertSlab`, direct-LUT MXFP4 kernels (`nano_mxfp4_slab_w1/w2_direct_lut`), and `F_NOCACHE` `NVMeSliceReader` + `L2` cache!
2. **Pillar 2 — Zero-Replay Checkpointed Causal `V`-Token Target Verifier (`V ∈ {2, 3, 4}`):**
   - During the single `V`-token causal target verification pass (`[t_0, d_1, ..., d_{V-1}]`):
     - **Final pre-`lm_head` hidden states `[V × 3072]`** are captured directly in `verifyHiddenBuf` (needed by Eagle `normH` on the next MTP cycle).
     - **GDP Recurrent Checkpoints (`nano_gdp_verifyV_checkpointed`):** Our custom Metal kernel advances all `V` causal steps inside threadgroup/register SRAM in **one dispatch** and writes out the `[V × 192 KiB]` intermediate recurrent + conv states into a tiny `24.5 MiB` shared ring buffer (`32 blocks × 4 steps × 192 KiB = 24.5 MiB`).
     - **Sparse KV & Indexer Keys:** Appended to `NanoSparseKVStore` and `Mistral5NanoIndexerKeyStorage` for positions `pos ..< pos + V`.
   - **When draft `m + 1` is rejected (`0 ≤ m < K`, emitting `m + 1` accepted tokens + `1` target-sampled bonus/correction token = `m + 2` tokens, or `K + 1` tokens if all `K` accept!):**
     - If `m < K`: simply copy GDP checkpoint `m` back into `gdpRecurrentStates` (`6.0 MiB` GPU/CPU `memcpy`, `< 0.08 ms`) and call `NanoSparseKVStore.rewind(ownedRows: ..., replicatedRows: ...)` + `idxStore.rewind(...)` (`O(1)` integer cursor rewind)!
     - **Zero target model replay ever occurs.** The bonus/replacement token `t_{m+1}` was **already sampled from target `logits[m]`** during the verify pass, and becomes `t_0` of the very next cycle!
3. **Pillar 3 — Exact Lossless Speculative Sampling for Both Greedy (`temp = 0`) and Stochastic (`temp = 1.0, min_p = 0.005`):**
   - **Greedy (`temp == 0` or `XGrammar` deterministic):** Draft `d_i` accepts iff `d_i == argmax(target_logits[i - 1])`; first mismatch emits `argmax(target_logits[m])` immediately. `100%` bit-identical token IDs to `K = 0`!
   - **Stochastic (`temp = 1.0, min_p = 0.005` — production `ttdd serve`):** Standard ** speculative rejection sampling** over the `2 KiB` `min_p` candidate distribution on Rank 0 (`accept with prob min(1, p_target(d_i) / p_draft(d_i))`, else sample replacement from `norm(max(0, p_target - p_draft))`), broadcasted to Ranks 1–3 in the single `16`-byte verify-decision header. **Mathematically proves identical output token distribution to `K = 0` `min_p = 0.005` sampling!**
4. **Pillar 4 — Two-Tier `16,384`-Token Fast Draft Shortlist LM-Head (`24.5 MiB/rank`, `0.28 ms`):**
   - Draft tokens only *propose* candidates (`p_draft`); target verification always runs the **full `262,144`-token `lm_head`** (`p_target`).
   - Using a pre-extracted `4,096`-row/rank (`16,384` global top-prior tokens) BF16 `draftShortlistLMHead` during draft steps cuts draft `lm_head` DRAM traffic by **`16×`** (`393 MiB → 24.5 MiB/rank`, saving `~11 ms` per `K = 3` draft cycle!) while retaining `>95%` draft token coverage (with an automatic switch to full `lm_head` if shortlist max-logit confidence falls below threshold $\tau$).
5. **Pillar 5 — Incremental `O(1)`-Rewind `≤1M` MTP KV/Indexer Store + Batched Catch-Up Step 1:**
   - Replace `Mistral5NanoMTPBlock`'s short-context-only `Mistral5NanoSparseMQADCP` with one additional `NanoSparseKVStore(blockIndex: 40)` + `Mistral5NanoIndexerKeyStorage` (`8 MiB` total RAM/hot-ring!).
   - That gives the MTP layer **O(1) cursor `rewind`** after speculative draft steps `d_2, d_3` AND full **`>2,048` .. `1,048,576` (1M-token) context support** automatically!
   - When the previous cycle emitted `A ∈ {1, 2, 3, 4}` tokens (`t_0 .. t_{A-1}`, whose target pre-norm hidden states `h_0 .. h_{A-1}` were saved during verify, plus the newly sampled token `t_A`), MTP Draft Step 1 processes all `A` `(emb(t_{j+1}), h_j)` Eagle pairs in **one `batch(A)` 1-layer pass**, advancing MTP KV cleanly and immediately emitting `d_1`!
6. **Pillar 6 — Adaptive Confidence Stopping & Dynamic Multi-Session Coordination:**
   - **Confidence-gated variable draft depth (`K_step ∈ {0, 1, 2, 3}`):** If draft `d_1` has high entropy / low top-1 probability `< p_min` (e.g., at creative branching points where acceptance drops), stop drafting early at `K = 1` instead of wasting draft steps `d_2, d_3` and `V = 4` expert union reads on low-probability guesses!
   - **Seamless Phase 2 (4-Session) Integration:**
     - `1` active session (`D = 1`): Run **MTP v2 (`K ≤ 3`, `V ≤ 4`)** → saturates `batch4` trunk GEMMs for a single user (`20–26+ tok/s`).
     - `2` active sessions (`D = 2`): Optional **`2 × (V = 2)` (`4` total lanes)** or switch directly to `K = 0` multi-session batching when `D ≥ 2..4` based on measured per-user vs. aggregate throughput!

---

## 4. Milestones & Concrete Tasks (Phase 1B: Milestones `D0`–`D5`)

### Milestone D0 — MTP v2 Residency & 1-Layer Unified `NanoMTPDraftEngine` (`0` Swap)
- **Task D0.1 — Append TP4-Sharded MTP Trunk (`47.0 MiB/node`) to `NanoTrunkSlab` & Mount `mtp_experts.bin` in `NanoExpertResidency`:**
  - Column-shard `mtp_linear.weight` (`[3072, 1536]` per rank, feeding into the MTP block's opening `allReduce` or fused Eagle projection) and row-shard `mtp_layers.0.routed_expert_down_proj` (`[192, 3072]`).
  - Register `mtp_experts.bin` (`layer = 255`, `512 × 816 KiB`) in `NanoExpertResidency` so MTP routed experts share `expertSlab` + `POSIXExpertVictimCache` + `F_NOCACHE` `NVMeSliceReader`.
  - Verify `IOGPU` increase is `< 58 MiB` (`total IOGPU < 4,300 MiB`, `Swapouts == 0`, `Swapins == 0`).
- **Task D0.2 — Implement 1-CB GPU-Resident `NanoMTPDraftEngine` (`Sources/Mistral5Nano/NanoMTPDraftEngine.swift`):**
  - Replace CPU-array `Mistral5NanoMTPBlock` (`Mistral5NanoMTP.swift`) with 100% GPU-buffer dispatches on `NanoMetalPipelines` (`Eagle normE+normH+linear` → `shortcutMoEPreNorm + down + gate` → `NanoSparseKVStore(blockIndex: 40)` `≤1M` attention → `direct-LUT MXFP4` MoE → `mtp_norm`), supporting `batch(A ∈ 1..4)` catch-up + `O(1)` KV/indexer `rewind`.
- **Task D0.3 — Implement Two-Tier `16,384`-Token Fast Draft Shortlist LM-Head (`24.5 MiB/rank`):**
  - Build rank-local `4,096`-token top-prior vocabulary index from `lm_head` at startup (`0` extra disk files), benchmark draft step latency (`target: ≤ 3.5 ms/draft token`, `≤ 12.5 ms` for full `K = 3` proposal including catch-up), and verify acceptance rate vs full-vocab `lm_head` on the 61-position canonical benchmark (`must retain ≥ 97% of full-head acceptance while saving ~10–11 ms/cycle`).
- **Exit Gate D0:** Unit parity test matching `Mistral5NanoMTPBlock` (`max |diff| < 1e-3` BF16) across both `<2K` and `>4K` DCP positions; `K = 3` 3-token draft proposal measured at **`≤ 13.5 ms`** on 4 nodes with `0` swap.

---

### Milestone D1 — Causal `V`-Token (`V ∈ {2, 3, 4}`) Target Verifier with Zero-Replay Checkpointing
- **Task D1.1 — Register-Tiled `nano_gemv_bf16_batchV` (`V ∈ {2, 3, 4}`) & Causal Multi-Position GDP/Sparse Kernels (`NanoMetalPipelines.swift`):**
  - Implement `nano_gemv_bf16_batchV` (`V ∈ 2..4`, reading `2.20 GiB` BF16 trunk weights once from DRAM across `V` causal tokens).
  - Implement `nano_gdp_verifyV_checkpointed`: advances `V` causal positions of a sequence through `conv1d` + 3-Householder delta recurrence in SRAM in **one kernel launch**, emitting `[V × 384]` normed outputs AND writing `[V × 192 KiB]` recurrent+conv state snapshots into `gdpVerifyCheckpointsBuf` (`24.5 MiB` total across 32 GDP blocks).
  - Implement `V`-position causal SparseMQA (`≤2K` single-CB causal mask + `>2K..1M` `V`-query batched DCP `allGatherRaw`).
- **Task D1.2 — Grouped Unique-Expert MXFP4 Verification (`U ≤ V × 10` Unique Slices):**
  - Deduplicate the `V × 10` routed expert picks across the `V` consecutive tokens (`U ≈ 16.8` at `V = 2`, `~22–25` at `V = 4`), reserve in `l1Cache` atomically, overlap LBA-sorted NVMe misses with causal mixer + `attnAR`, and execute grouped unique-expert MXFP4 W1/W2.
- **Task D1.3 — O(1) Zero-Replay Partial-Acceptance Rollback:**
  - Verify in `NanoDistributedBackendTests` that running `verifyCausalTokens([t_0, d_1, d_2, d_3])`, accepting `m ∈ {0, 1, 2}` tokens, and rewinding via `restoreVerifyCheckpoint(index: m)` (`< 0.10 ms`) leaves **every single GDP buffer, Sparse KV store, Indexer buffer, and next-step logit `100.0%` bit-identical** to having run `[t_0 .. d_m]` sequentially one token at a time!
- **Exit Gate D1:** Physical 4-node `T_verify(4)` measured at **`≤ 84 ms`** (i.e. **`≤ 21 ms/position`**, `3.1×` faster per position than `66.5 ms` `K = 0`!) with exact bit-parity on rollback.

---

### Milestone D2 — Lockstep Distributed Speculative Verify & Lossless Stochastic `min_p` Rejection Sampler
- **Task D2.1 — Single-Hop `V`-Position Ring Verification Collective (`NanoDistributedBackend.swift`):**
  - At the end of `verifyCausalTokens`, batch `lm_head` across all `V` positions (`[V × 65,536]` per rank, reading `393 MiB` `lm_head` **once**!), gather the `V` `2,056 B` `min_p` candidate tables (`V × 2,056 B ≤ 8,224 B`) in **one `allGatherRaw`**, perform greedy or exact speculative rejection sampling on Rank 0, and broadcast `(acceptedCount, bonusTokenID, cancelFlag)` (`16 B`) to Ranks 1–3!
- **Task D2.2 — Adaptive Confidence Gate (`K_max = 3`, Entropy/Margin Early Stop) & CPU-AMX Target Prefetch:**
  - As soon as MTP proposes `d_1..d_K`, start target Block 0..2 expert lookahead on CPU AMX before target `verifyCausalTokens` even launches.
  - Tune adaptive draft depth (`K ∈ 1..3`) on code, technical prose (`"difference swift vs c++ in detail in 10 chapters"`), and tool-call JSON.
- **Task D2.3 — XGrammar & Reasoning (`[THINK]`/`[/THINK]`) Compatibility:**
  - Advance XGrammar's `TokenBitmask` state across accepted draft tokens (rolling back grammar matcher state on rejected drafts or constraining drafts directly with Rank-0 XGrammar bitmasks so structured-JSON / tool-call acceptance hits **`>85–92%`**!).
  - Emit multi-token accepted chunks (`1..4` tokens/cycle) smoothly through Phase 1 `S1.1`'s async SSE emitter, checking stop sequences and `max_tokens` boundaries cleanly at each accepted sub-token.
- **Exit Gate D2:** Exact greedy token-ID match (`512/512` identical token IDs vs `K = 0`) on `"difference swift vs c++ in detail in 10 chapters"`, and valid stochastic `min_p = 0.005` + XGrammar tool-call streaming with `0` ring errors.

---

### Milestone D3 — Paired 4-Node A/B Qualification, Default-On Adoption & Phase 2 Handover
- **Task D3.1 — Strict Paired 4-Node A/B Benchmark (`K = 0` vs `MTP v2 K = 2` vs `MTP v2 K = 3` vs `Adaptive K ≤ 3`):**
  - Benchmark across 4 workloads (`3` paired runs each, live HTTP `ttdd serve` on `:8089`, tracking `Swapouts == 0` and `Swapins == 0`):
    1. **Canonical user prompt:** `"difference swift vs c++ in detail in 10 chapters"` (`512` tokens) — target **`20–26+ tok/s`** (must decisively beat Phase 1A's `>15.0 tok/s` `K = 0` in 3/3 pairs to become default-on!).
    2. **Coding-agent Swift/C++ implementation + `<tool_call>` JSON generation** (where repetitive syntax/JSON typically yields `70–85%` draft acceptance → `25–32+ tok/s`).
    3. **Long-context `11,497`-token & `20,480`-token decode** (`>2K` and `>16K` DCP verification).
    4. **High-entropy creative prompt** (verifying adaptive `K` gate never regresses below `K = 0` even under worst-case low acceptance!).
- **Task D3.2 — Default-On `TTDD_NANO_MTP=1` Promotion & `ttdd-monitor` Scale Check:**
  - Enable `TTDD_NANO_MTP=1` (`adaptive K ≤ 3`) by default in `ttdd serve --engine mistral` (`TTDD_NANO_MTP=0` fallback preserved), deploy the verified binary as `ttdd` across `node1`–`node4` (never auto-promote to `ttdd-test`; explicit user instruction only), and hand off the battle-tested `batch2..4` BF16 GEMM + `uniqueExperts` MXFP4 kernels directly to **Phase 2 (`4-Session Continuous Batching`)**!
