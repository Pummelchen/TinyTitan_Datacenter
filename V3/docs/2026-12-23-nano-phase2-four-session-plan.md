# Mistral 5 Nano — Phase 2 Implementation Plan: 4-Session Continuous Batching (`D ∈ 1..4` on `NanoDistributedBackend`, `0` Swap)

> **Status:** Completed, physically qualified on `node1`–`node4`, and promoted to default `--engine mistral` serving (`continuous-four`, `0` text swapouts, `100%` `D = 1, 2, 4` greedy & disconnect survivor parity; see **[Consolidated Qualification Report](2026-12-25-nano-phase1-mtp-v2-phase2-four-session-results.md)**).
>
> **How Phase 2 Directly Reuses Phase 1A & Phase 1B (MTP v2):**
> - **Adaptive Speculative-to-Batch Scheduling (`MTP v2` ↔ `Multi-Session Batch`):**
>   - **`D = 1` active session:** Dispatches **Phase 1B's MTP v2 (`V ≤ 4` causal verify)** at **`20–26+ tok/s`** single-user speed (`>15.0 tok/s` if `TTDD_NANO_MTP=0`).
>   - **`D = 2` active sessions:** Supports either **`2 × (V = 2)` (`4` total batch lanes, dual-session MTP v2!)** or `D = 2` `K = 0`, chosen by paired A/B measurement.
>   - **`D = 3..4` active sessions:** Automatically switches `K_draft = 0` so all `4` hardware batch lanes serve the `3–4` active user streams directly without multiplying expert union bloat!
> - **Reuses Phase 1B's `nano_gemv_bf16_batchV` (`V ∈ 2..4`), `uniqueExperts` Grouped MXFP4, and Fused Multi-Slot `fastRingMinPSample`:** 85% of the batched trunk/MoE/sampling GPU & ring machinery is already built and battle-tested in Phase 1B (`D0`–`D3`)!
> - **Reuses Phase 1A's Async Rank-0 SSE Emitter (`S1.1`), CPU AMX Lookahead (`S2.1`), Non-Polluting Prefill L1 Admission (`S3.1`), and Overlapped `>2K`/`>16K` Hot/Cold DCP (`S4.1`–`S4.2`).**

---

## 1. Architectural Envelope & Exact 8 GB Per-Node Memory Budget (`0` Swap)

To guarantee **`0` `Swapouts` AND `0` `Swapins`** across all four 8 GB Mac mini M2 nodes (and stay strictly below the **`~4,342 MiB` `IOGPU` wired residency cliff** on `node1`), `NanoDistributedBackend` owns **one shared weight/cache arena** plus **4 lightweight session slots (`NanoSessionSlot[0..3]`)**:

| Component | Per-Node RAM / `IOGPU` | Backing & Lifecycle |
| --- | ---: | --- |
| `NanoTrunkSlab` (BF16 text trunk, TP4 `down_proj` sharded) | `~2,196 MiB` (`IOGPU`) | Shared across all 4 slots, loaded once via `F_NOCACHE` |
| `expertSlab` (L1 `SynchronizedGlobalExpertCache`, `~2,304–2,432` slots + `32` prefetch) | `~1,862–1,964 MiB` (`IOGPU`) | Shared across all 4 slots; deduplicated across active sessions |
| `D_max = 4` Shared Decode/Prefill Scratch Arena (`B_prefill = 64..128`) | `~110 MiB` (`IOGPU`) | Shared across all 4 slots (`0` post-init `makeBuffer` calls) |
| **4 × `NanoSessionSlot` GDP States** (`4 × 32 blocks × 204 KiB` conv + recurrent) | `25.5 MiB` (`IOGPU`) | `6.38 MiB/slot` — independent recurrent state per session |
| **4 × `NanoSessionSlot` Sparse KV Stores** (`4 × 8 blocks`: `1,024`-row/rank hot ring = `4,096` global hot tokens/slot + shared `2,048`-row short-ctx buffer or `1 MiB` per-slot short-ctx ring; full `≤1M` KV on `F_NOCACHE` SSD) | `64–96 MiB` (RAM/`IOGPU`) | `16–24 MiB/slot` in RAM; unlimited `256K..1M` rows spill cleanly to `nano-kv-s<S>-r<R>-b<B>.bin` via `F_NOCACHE`! |
| **4 × `NanoSessionSlot` Growable BF16 Indexer Keys** (`128 × 2 B = 256 B/owned row` = `64 B/global token/block` = `512 B/global token` across 8 sparse blocks) | `~32 MiB` @ `4 × 16K` ctx (`~128 MiB` @ `4 × 64K` ctx) | Demand-grown on active slots only; freed/shrunk back to `4K`-token floor when a giant session closes |
| `POSIXExpertVictimCache` (L2 anonymous `mmap`, tuned in `M1.2` for `Swapins == 0`) | `256–512 MiB` (CPU VM) | Shared victim cache outside `IOGPU` wired limit |
| **Total Wired `IOGPU` Footprint (`4` active sessions)** | **`~4,230–4,290 MiB` (`< 4,342 MiB` cliff)** | **`0` `Swapouts`, `0` `Swapins` on `node1`–`node4`** |

**Why this saturates the 4-node hardware cleanly:**
- **Dense BF16 trunk (`~2.2 GiB/node/step`):** Read **once** per decode step for `D = 4` tokens (`~4×` DRAM bandwidth efficiency on `SOC GB/s`).
- **Sparse MXFP4 experts (`E_unique(4) ≈ 28–36` unique slices/block):** Grouped by unique `expertID` across all `D` slots and fetched in a single LBA-sorted union batch (`QD = 4..10`), driving each node's ANS2 NVMe SSD smoothly toward its **`~1.1–1.3 GiB/s` loaded ceiling** instead of single-stream `QD = 1..2` bursts.
- **TB4 Raw-L2 Ring:** `D` active lanes' activations pack into **one collective frame** per sync boundary (amortizing fixed `~175 µs` ring latency across `D` generated tokens).

---

## 2. Phase 2 Targets & Non-Negotiable Gates

| Active Sessions (`D`) | Target Aggregate Decode `tok/s` | Target Per-Session `tok/s` | Memory & Correctness Gate |
| :---: | --- | --- | --- |
| **`D = 1` (`MTP v2` active / `K = 0` fallback)** | **`20–26+ tok/s`** (`>15.0 tok/s` at `K = 0`) | **`20–26+ tok/s`** (`>15.0 tok/s` at `K = 0`) | `0` `Swapouts`, `0` `Swapins`, bit-exact vs Phase 1A/1B |
| **`D = 2`** | **`≥ 21–25 tok/s`** (`~1.5–1.7×` over `D = 1`) | **`≥ 10.5–12.5 tok/s`** | `0` `Swapouts`, `0` `Swapins`, greedy parity per slot |
| **`D = 4`** | **`≥ 28–36+ tok/s`** (`~2.0–2.5×` over `D = 1`, approaching loaded SSD roof) | **`≥ 7.0–9.0+ tok/s`** | `0` `Swapouts`, `0` `Swapins`, greedy parity per slot across `≤2K` and `>16K` contexts |

---

## 3. Milestones & Concrete Tasks

### Milestone M1 — 4-Slot Session State & Shared Arena Refactor (`NanoSessionSlot[0..3]`)
**Goal:** Separate per-sequence mutable state from shared scratch buffers in `NanoDistributedBackend` without regressing `D = 1` speed by a single tenth of a `tok/s`.

- **Task M1.1 — Extract `NanoSessionSlot` from `NanoSessionState` (`Sources/Mistral5Nano/NanoDistributedBackend.swift`, `NanoSparseKVStore.swift`):**
  - Move per-sequence state into `public final class NanoSessionSlot` (`slotID: Int ∈ 0..<4`):
    - `wideStreamsBuf` (`[3 × 3072]` BF16 decode residual; or `[4 × 3 × 3072]` strided by `slotID`),
    - `gdpQConvStates`, `gdpKConvStates`, `gdpVConvStates`, `gdpRecurrentStates` (`32` blocks),
    - `sparseKVStores` (`8` blocks, `nano-kv-s\(slotID)-r\(rank)-b\(block).bin`, `hotCapacity = 1_024` owned rows/rank = `4,096` global hot rows/slot, configurable via `TTDD_NANO_SLOT_KV_HOT`),
    - `sparseIndexerKeys` (`8` blocks, demand-grown, auto-trimmed to `4,096`-token baseline capacity on slot release),
    - `processedTokens`, `processedTokenHistory`, `samplingState`, `tokenMaskSource` (per-slot XGrammar constraint!), and `deferredFinalTail`.
  - Keep all heavy compute scratch (`embeddingBatchBuf`, `gdpFusedProjBuf`, `moeExpertHiddenBuf`, `moePrefill*Buf`, `sparseGatheredK/V`, ring staging buffers) in the single shared `NanoScratchArena` sized for `max(D_decode = 4, B_prefill = 64..128)`.
- **Task M1.2 — Cross-Slot Prefix-Cache Snapshot Pool:**
  - Generalize `NanoPrefixCacheSnapshot` (`maxPrefixSnapshots = 8`) so **any** slot `s ∈ 0..<4` can restore a matching system/tool-catalog prefix captured by another slot (e.g., 4 parallel OpenCode / subagent sessions sharing the same system prompt get `< 100 ms` prefix-cache hits!).
  - Note: For `NanoSparseKVStore` cross-slot prefix restore, store either immutable shared prefix KV segments or fast file-to-file `clonefile(2)` / slice copy on APFS (`clonefile` on macOS APFS is `O(1)` zero-copy COW on SSD!).
- **Task M1.3 — `IOGPU` & 4-Slot Residency Unit + Physical Gate:**
  - Verify `device.currentAllocatedSize < 4,300 MiB` on `node1` with all 4 slots active at `16K` context each, `0` post-init buffer allocations, and `D = 1` speed identical (`> 15.0 tok/s`) to Phase 1.
- **Exit Gate M1:** `NanoDistributedBackendTests` pass 4-slot isolation/rewind/APFS-clonefile tests; physical `node1`–`node4` `IOGPU` check `< 4,300 MiB`, `0` swap.

---

### Milestone M2 — True Variable-`D` (`D ∈ {1, 2, 3, 4}`) Batched Trunk, GDP & `≤1M` DCP Sparse Kernels
**Goal:** Execute `D ∈ {1, 2, 3, 4}` active decode tokens simultaneously across all 40 blocks with **zero dummy EOS lanes** and full `≤1M` long-context support.

- **Task M2.1 — Exact `D`-Row BF16 GEMV/Small-GEMM Dispatch (`NanoMetalPipelines.swift`):**
  - For `D = 1`: dispatch Phase 1's `nano_gemv_bf16_sx6k_r8`.
  - For `D ∈ {2, 3, 4}`: dispatch a register-tiled **`nano_gemv_bf16_batchD` (`D ∈ 2..4` template specialization)** that loads each BF16 weight row from `NanoTrunkSlab` **once** and accumulates `D` dot products in SIMD registers against `D` input vectors in threadgroup SRAM (`3072 × 2 B × 4 = 24 KiB` ≤ `32 KiB` M2 threadgroup memory!).
  - Covers all dense projections: `gdp.fusedProjection` (`4,632 × 3072`), `gdp.wo` (`3072 × 384`), `sparse.fusedQKVIndexerK` (`1,668 × 3072`), `sparse.wo` (`3072 × 1024`), `denseFFN` (`w1/w3/w2`), `moe.shared`, `moe.down_proj`, `moe.up_proj`, and `lm_head` (`65,536 × 3072` per rank — saving `3 × 393 MiB = 1.18 GiB/node/step` of DRAM reads on `lm_head` alone at `D = 4`!).
- **Task M2.2 — Batched `D`-Slot GDP Conv + Recurrent Kernel:**
  - Extend `gdpConvPrepFusedPSO` and `gdpDeltaRulePSO` with a `grid.z = D` slot dimension indexing `slotPointerTable[0..<D]`, advancing `D` independent recurrent states in **one single command-buffer dispatch** per GDP block.
- **Task M2.3 — Batched `D`-Slot Short-Context (`≤2K`) & Long-Context (`>2K..1M`) DCP Sparse Attention:**
  - Each active slot `s` independently selects its fast path (`pos_s < 2048` replicated vs `pos_s >= 2048` DCP):
  - For all slots with `pos_s >= 2048` (`D_dcp ≤ D`):
    1. Run per-slot indexer scoring in one encoder pass.
    2. Pack all `D_dcp` slots' stage records (`D_dcp × 20,480 B ≤ 81.9 KiB`) into **one single `allGatherRaw` ring call**.
    3. Gather each slot's hot+cold KV rows (using Phase 1 `S4.2`'s overlapped hot-GPU + async cold-NVMe split across all `D_dcp` slots simultaneously!).
    4. Pack all `D_dcp` slots' partial+LSE records (`D_dcp × 16,448 B ≤ 65.8 KiB`) into **one single `allGatherRaw` ring call**, LSE-combine per slot, and run batched `D`-row `wo`!
- **Task M2.4 — Batched `D`-Vector Ring `allReduce` & Single Fused `D`-Slot `fastRingMinPSample`:**
  - Pack `D` active slots' activations (`[D × 3072]` or `[D × 3840]` floats) into a single raw-L2 `allReduceInPlace` per block boundary (preserving exact per-slot IEEE-754 reduction order so output for slot `s` at `D = 4` is bit-identical to `D = 1`!).
  - At token end, pack `D` slots' `min_p` candidate records (`D × 2,056 B ≤ 8,224 B`) + per-slot `cancelBit` mask into **one single `allGatherRaw`**, returning `D` sampled tokens in one ring hop (falling back to masked full-logit gather only for slots with active XGrammar/logprobs).
- **Exit Gate M2:** Deterministic token-exact parity test on `node1`–`node4`: running 4 distinct prompts concurrently at `D = 4` (including mixed `<2K` and `>4K` contexts!) produces the **exact same token IDs** on every slot as running each of the 4 prompts solo at `D = 1`!

---

### Milestone M3 — Expert-Major Grouped Multi-Session MoE (`uniqueExperts` Union) & LBA-Sorted NVMe Pipeline
**Goal:** Defeat `D = 4` MoE "Union Bloat" (`28–39` unique experts/block) and drive ANS2 NVMe cleanly to `~1.1–1.3 GiB/s` with minimal `moeNVMeWaitNs`.

- **Task M3.1 — Multi-Slot Union `prepareTopKMultiSlot` (`Sources/Mistral5Nano/NanoExpertResidency.swift`):**
  - Given `D` active slots' routing results (`D × 10` `(slotIndex, expertID, weight)` tuples):
    1. Deduplicate into `U ≤ D × 10` unique `expertID`s (`U ≈ 10` at `D=1`, `~18` at `D=2`, `~28–36` at `D=4`).
    2. Reserve all `U` unique keys in `l1Cache` in **one atomic batch**, avoiding self-eviction across slots in the same layer!
    3. Sort any cold NVMe demand misses by ascending `fileOffset` (LBA order) and submit them as **one single high-QD (`QD = 4..10`) `NVMeSliceReader` batch**, while Wave-1 GPU immediately computes all L1/L2/Prefetch-ready unique experts.
- **Task M3.2 — Expert-Major Multi-Slot MXFP4 W1/W2 Kernel Dispatch (`NanoMetalPipelines.swift`):**
  - For `D = 1`: keep Phase 1's direct-LUT 10-slice decode kernel.
  - For `D ∈ {2, 3, 4}`: dispatch grouped unique-expert MXFP4 W1/W2 (`NanoPrefillUniqueExpertSlice` + `assignCount ∈ 1..4` slots sharing that expert), so any hot Zipfian expert selected by 2–4 sessions reads its `816 KiB` MXFP4 weights from DRAM **once** instead of `2–4×`.
- **Task M3.3 — Cross-Slot Union `L+1` AMX Lookahead Prefetch:**
  - Run CPU AMX lookahead router across all `D` active slots' residuals, rank predicted `L+1` experts by aggregate probability mass across the `D` sessions, and prefetch the top cold union misses in LBA order.
- **Exit Gate M3:** 4-node micro- & full-model benchmark at `D = 1, 2, 4` confirming `U < D × 10` deduplication, `moeNVMeWaitNs` hidden by Wave-1 + `D = 4` trunk compute, and `Swapouts == 0` / `Swapins == 0`.

---

### Milestone M4 — Continuous Slot Scheduler, Per-Slot Streaming SSE & Interleaved Chunked Prefill
**Goal:** Wire `D ∈ 1..4` continuous batching into `OpenAIURLService` / `Mistral5NanoServeCommand` (`--mistral-serving continuous-four`, promoted to default once qualified; retire legacy `parallel-eight`).

- **Task M4.1 — Rank-0 Lockstep Multi-Slot Control Frame (`Mistral5NanoServeControl.swift`):**
  - Replace the single-request blocking control broadcast with a compact step/epoch control header over the raw-L2 ring (`slotAction[0..3]`: `.idle`, `.decodeStep`, `.prefillChunk(len: Int, allowCache: Bool)`, `.releaseSlot`, `.cancelSlot`), keeping all 4 ranks 100% deterministic and lockstep on every iteration.
- **Task M4.2 — Decode-First Continuous Scheduler & Interleaved Non-Polluting Prefill (`Mistral5NanoServeCommand.swift`):**
  - **Zero artificial batching delay:** When slot `0` arrives alone, it begins immediately at `D = 1` (`>15 tok/s`). When request `2..4` arrives on HTTP:
    1. Rank 0 assigns a free `NanoSessionSlot`, broadcasts its `B = 64` prefill chunk(s) at token boundaries (interleaving `1` `B = 64` prefill chunk every `K` decode steps when other slots are actively decoding so active users' inter-token latency stays smooth and SSE keepalives stay quiet, OR running full-speed back-to-back chunks when `0` decode slots are active), using Phase 1 `S3.1`'s non-polluting L1 admission.
    2. As soon as a slot finishes prefill, it joins the active `D`-way decode batch on the very next token step!
    3. As soon as any slot hits `EOS`, `max_tokens`, stop sequence, or **per-slot client disconnect**, only *that* slot closes/streams `[DONE]` and immediately frees for the next queued HTTP request — the other `D - 1` sessions keep decoding without interruption!
- **Task M4.3 — Independent Concurrent HTTP Connections & Accurate `TTDDLiveMetrics` / `ttdd-monitor` Reporting:**
  - Set `router.serializeGeneration = false` for the 4-slot Mistral adapter (bounded by a 4-slot + bounded wait-queue admission semaphore so memory is strictly capped and `503` / queue backpressure is clean).
  - Report aggregate cluster `prefill_tok_per_sec` and aggregate cluster `decode_tok_per_sec` (plus active session count `1..4`) cleanly into `TTDDLiveMetrics` (noting whether `ttdd-monitor` `tokenRateBarMaximum` should scale or auto-range when `D > 1` exceeds `25 tok/s`!).
- **Exit Gate M4:** Stress test on `node1`–`node4` with 8 staggered coding-agent streaming requests (including mid-prefill and mid-decode client disconnects on 1 of 4 active streams while the other 3 streams continue undisturbed to completion with exact output and `0` ring errors).

---

### Milestone M5 — Controlled `D = 1, 2, 4` Hardware Saturation Qualification & Release Promotion
- **Task M5.1 — Controlled 4-Node Scaling Matrix (Medians of 3, Cold & Warm, Short `≤1K` & Long `11.5K` Contexts):**
  - Record and publish the complete scaling table in `docs/redesign/`:

| Active Sessions (`D`) | Aggregate Decode `tok/s` | Per-Session `tok/s` | Median / p95 ITL (ms) | `SOC` BW (`GB/s`) | `SSD` BW (`GB/s`) | `L1` Hit % | `nvmeWait` (ms) | `IOGPU` Peak (MiB) | `Swapouts` / `Swapins` |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `1` | Measure (`>15`) | Measure (`>15`) | Measure | Measure | Measure | Measure | Measure | `< 4,300` | `0 / 0` |
| `2` | Measure | Measure | Measure | Measure | Measure | Measure | Measure | `< 4,300` | `0 / 0` |
| `4` | Measure | Measure | Measure | Measure | Measure | Measure | Measure | `< 4,300` | `0 / 0` |

- **Task M5.2 — Retire Legacy `Mistral5NanoBatch64Model` / `parallel-eight` Serving Flag:**
  - Alias `--mistral-serving parallel-four` / default serving to the unified 4-slot `NanoDistributedBackend` continuous batcher once `D = 1` matches Phase 1 (`>15.0 tok/s`) and `D = 4` passes zero-swap qualification.
- **Task M5.3 — Release Build, Atomic 4-Node Deployment, Verification & Wiki Sync:**
  - Build native M2 release `ttdd` on `node1` (`TB4NetC` `-O2`), deploy across `node1`–`node4`, verify live 4-stream behavior, and update `AGENTS.md`, `Project-Tracker.md`, and the GitHub Wiki. **Do not promote to `ttdd-test` automatically**; `ttdd-test` is the preserved emergency fallback and may only be promoted/replaced on explicit user instruction.
