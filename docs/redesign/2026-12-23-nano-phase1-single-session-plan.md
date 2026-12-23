# Mistral 5 Nano — Phase 1 Implementation Plan: Single-Session (`>15 tok/s` Decode, Max Prefill & Lower TTFT, `0` Swap)

> **Status:** Approved planning blueprint (Phase 1A of the 3-stage roadmap: **Phase 1A `K=0` Single-Session `>15 tok/s`** → **Phase 1B Clean-Sheet Drafting Engine [MTP v2 `20–26+ tok/s`](2026-12-23-nano-drafting-engine-mtp-v2-plan.md)** → **Phase 2 [4-Session Continuous Batching](2026-12-23-nano-phase2-four-session-plan.md)**).
>
> **Why Phase 1A (`S0`–`S5`) + Phase 1B (`D0`–`D3`, MTP v2) precede and feed Phase 2 (`M1`–`M5`):**
> 1. Every per-token host, ring, command-buffer, and NVMe stall removed in `K = 0` single-session mode (`Phase 1A`, `>15.0 tok/s`) shrinks both `T_draft` and `T_verify` in **Phase 1B (Clean-Sheet MTP v2 Drafting Engine)** AND remains the `K = 0` baseline of Phase 2.
> 2. **Phase 1B ([`2026-12-23-nano-drafting-engine-mtp-v2-plan.md`](2026-12-23-nano-drafting-engine-mtp-v2-plan.md))** builds the register-tiled `batch2..4` BF16 trunk GEMMs, `uniqueExperts` grouped MXFP4 kernels, and single-hop multi-position `fastRingMinPSample` collective for `V = 2..4` zero-replay causal target verification — achieving **`20–26+ tok/s` single-session decode** while delivering **85% of the exact Metal & ring kernels needed by Phase 2 (`4-Session Continuous Batching`)**!
> 3. Phase 1A's **Async Rank-0 SSE Producer/Consumer**, **CPU AMX Lookahead Router**, **Non-Polluting Prefill L1 Admission**, and **Overlapped `>2K` / `>16K` Hot/Cold DCP Sparse Decode** are foundational prerequisites for both MTP v2 and 4-session continuous batching.

---

## 1. Phase 1 Targets & Non-Negotiable Gates

| Metric / Gate | Current Baseline (`main` `a4899810`) | Phase 1 Target | Verification Workload |
| --- | --- | --- | --- |
| **Warm Single-Stream Decode (`K = 0`, Phase 1A)** | `14.00–14.19 tok/s` (`70.47–71.45 ms/tok`) | **`> 15.00 tok/s` (`≤ 66.60 ms/tok`)** | Canonical user prompt: `"difference swift vs c++ in detail in 10 chapters"` (`512` gen tokens) |
| **Warm Single-Stream Decode (`MTP v2`, Phase 1B)** | *Legacy MTP failed (`3.17–4.65 tok/s`)* | **`20.0–26.0+ tok/s` (`≤ 38–50 ms/tok` effective)** | Canonical user prompt + Swift/C++ coding & `<tool_call>` JSON ([MTP v2 Plan](2026-12-23-nano-drafting-engine-mtp-v2-plan.md)) |
| **Cold First-Request Prefill & TTFT** | `2.42–2.46 s` prefill | **Measurably faster cold prefill & lower TTFT** | Canonical user prompt + ~700-token coding-agent cold prompt |
| **Prefix-Cached Warm Prefill & TTFT** | `81.1–83.5 ms` (`311–320 tok/s`) | **`≤ 75 ms` (`≥ 345 tok/s`)** | Canonical user prompt (warm prefix hit) |
| **Long-Context (`11.5K` & `>16K`) Decode** | `5.00 tok/s` (Dec 20 `11,497`-tok baseline) | **`≥ 8.5–10.0 tok/s` at `11.5K`, no cliff at `>16K`** | Exact `11,497`-token owner fixture (`5c362c4f…f7b3`) + `20K` synthetic coding session |
| **Memory & Zero-Swap Envelope** | `0` `Swapouts` | **`0` `Swapouts` AND `0` `Swapins`**, `IOGPU < 4,342 MiB` | `vm_stat` `Swapouts` + `Swapins` delta `== 0` across `node1`–`node4` |
| **Mathematical Exactness** | Exact greedy IDs, `maxDiff == 0` | **Zero quantization degradation**, exact greedy token parity | `NanoDistributedBackendTests` + 4-node greedy token sequence gate |

**Standing constraints (`AGENTS.md`):**
- Never execute builds, tests, or benchmarks on the MacBook; compile on `node1` (`TB4NetC` always `-O2`) and run all benchmarks across `node1`–`node4` after preflighting the full raw-L2 TB4 ring.
- Legacy Qwen MTP and legacy `Mistral5NanoBatch2Model` MTP remain retired, whereas **Mistral 5 Nano Clean-Sheet Drafting Engine (MTP v2 on `NanoDistributedBackend`)** is an active Phase 1B milestone ([`2026-12-23-nano-drafting-engine-mtp-v2-plan.md`](2026-12-23-nano-drafting-engine-mtp-v2-plan.md)).
- Every experimental optimization switch must carry explicit activation counters, unit/regression tests, and paired 4-node A/B evidence.

---

## 2. Milestones & Concrete Tasks

### Milestone S0 — 4-Rank Causal Attribution, `Swapins` Gate & `SOC GB/s` Baseline
**Goal:** Measure the exact `~31.3 ms/tok` non-GPU gap (`70.47 ms` wall minus `39.17 ms` GPU) across **all 4 ranks simultaneously** in both short (`≤1K`) and long (`11.5K` / `20K`) contexts before changing kernels.

- **Task S0.1 — Simultaneous 4-Rank `[NANO-PROF]` + `Swapins` Harness (`tools/` / `NanoDistributedBackend.swift`):**
  - Extend `MISTRAL_SERVE_TRACE_TIMING=1` and `emitProfileIfEnabled` (`Sources/Mistral5Nano/NanoDistributedBackend.swift:973`) to log:
    1. `vm_stat` `pageins`, `swapins`, and `swapouts` deltas per run on every rank (`0..3`), catching silent anonymous-`mmap` L2 (`POSIXExpertVictimCache`) decompression/page-in stalls.
    2. Per-token wall-clock min / median / p95 / max and cross-rank spread (`max_rank(attnAR)` vs `min_rank(attnAR)`, `max_rank(moeAR)` vs `min_rank(moeAR)`, `max_rank(moeNVMeWait)`).
    3. `SpecRouter` timeliness ratio: `servedBeforeWait / scheduled` vs `claimedInFlight / scheduled` vs `cancelled / scheduled`.
- **Task S0.2 — Baseline Capture Across 3 Regimes (Medians of 3 on `node1`–`node4`):**
  - Record clean baseline ledgers for:
    1. **Regime 1 (Canonical User Prompt, `≤1K`):** Cold vs. warm prefix cache, `512` generated tokens via live HTTP `ttdd serve` (`:8089`).
    2. **Regime 2 (`11,497`-token owner fixture, `>2K` DCP in hot ring):** Prefill `tok/s`, TTFT, and `128`-token decode `tok/s`.
    3. **Regime 3 (`20,480`-token prompt, `>16,384` KV hot-ring wrap):** Prefill `tok/s` and `128`-token decode `tok/s` when `NanoSparseKVStore` (`4,096` rows/rank) reads cold SSD KV rows.
- **Exit Gate S0:** Written 4-rank attribution table accounting for `≥95%` of observed ms/token in all 3 regimes.

---

### Milestone S1 — Zero-Skew Rank-0 Serving Loop & Host Critical-Path Deserialization
**Goal:** Eliminate Rank-0 HTTP/SSE/tokenizer/metrics arrival skew and single-P-core host serialization (`target gain: -1.5 to -2.5 ms/tok`).

- **Task S1.1 — Asynchronous Lock-Free/Ring-Buffered SSE Token Emitter (`Sources/CLI/Mistral5NanoServeCommand.swift`, `Sources/CLI/OpenAIServer.swift`):**
  - **Problem:** Today, `generateUnifiedSingle` (`Mistral5NanoServeCommand.swift:999`) invokes `try onToken(generated)` *synchronously* on `PinnedSerialWorker(affinityTag: 1)` between token `step` and `step + 1`'s `advanceSingleToken`. Rank 0 runs Tekken decode, `QwenReasoningSplitter`, `QwenStreamingToolCallParser`, JSON formatting, and `Darwin.write(client, ...)` while Ranks 1–3 are already entering Block 0's collective.
  - **Implementation:** Replace synchronous `onToken` socket emission on `affinityTag: 1` with a bounded single-producer/single-consumer queue drained by a dedicated utility/E-core I/O thread. `affinityTag: 1` simply pushes the integer `tokenID` (`O(1)`, `< 200 ns`) and reads an atomic `cancelFlag` for cooperative lockstep cancellation on the next `sampleNextToken`.
- **Task S1.2 — Overlap Next-Block CPU Route/Cache Bookkeeping with Active GPU Execution (`Sources/Mistral5Nano/NanoDistributedBackend.swift`, `Sources/Mistral5Nano/NanoExpertResidency.swift`):**
  - Eliminate per-layer heap `Array` / `RoutePlan` / `Dictionary` allocations in `NanoExpertResidency.prepareTopK` (`NanoExpertResidency.swift:235–265`): replace `.map(UInt16.init)` and temporary `[NanoMXFP4SliceDescriptor]` / `[SliceReadRequest]` arrays with fixed-capacity inline buffers (`10` elements) inside `NanoSessionState`.
  - Pre-touch / pre-build static descriptor templates so `cpuRoutePrepNs` drops below `0.30 ms/tok`.
- **Task S1.3 — `TTDDLiveMetrics` Non-Blocking Atomic Counter Update:**
  - Ensure `liveMetrics.decodeProgress(generated:)` never performs synchronous file serialization or lock contention on `affinityTag: 1` during decode steps (coalesce file flushes onto `TTDDLiveMetrics`'s background timer).
- **Exit Gate S1:** Unit tests green on `node1`; Rank-0 vs Ranks 1–3 `embAR` / Block-0 `attnAR` skew reduced to `< 0.15 ms/tok`; paired 4-node HTTP `ttdd serve` A/B shows measurable ms/tok reduction with `0` `Swapouts` / `0` `Swapins`.

---

### Milestone S2 — CPU AMX (`Accelerate`) Co-Scheduled `SpecRouter` & Command-Buffer Coalescing
**Goal:** Push short-context single-stream decode past **`15.0 tok/s` (`≤ 66.6 ms/tok`)** by removing secondary GPU queue contention and merging remaining per-block Metal dispatches (`target gain: -2.5 to -4.0 ms/tok`).

- **Task S2.1 — Offload `L+1` / `L+2` `SpecRouter` Projections from `specCommandQueue` to Idle CPU AMX (`Sources/Mistral5Nano/NanoDistributedBackend.swift`):**
  - **Problem:** `SpecRouter` currently submits small `[512 × 3072]` BF16 GEMV + RMSNorm command buffers onto a secondary Metal `specCommandQueue`. On Apple M2 AGX, secondary-queue submissions compete for command-processor scheduling and shared L2/SLC bandwidth with the critical-path decode CB, while 2–3 CPU P-cores and the **Apple M2 AMX BF16/FP32 matrix coprocessor** sit idle during GPU MoE/GDP execution and TB4 ring waits.
  - **Implementation:** Add an AMX-backed (`Accelerate` / `vDSP` / `BNNS` BF16→FP32 matvec on a persistent P-core helper `PinnedSerialWorker(affinityTag: 4)`) speculative router probe reading `wideStreamsBuf` (`storageModeShared`, zero copy) and `trunk.buffer`'s `[512 × 3072]` BF16 `mlp.gate` weights (`3.0 MiB`), immediately enqueuing `NVMeSliceReader` prefetches without touching Metal!
  - Gate behind `TTDD_NANO_AMX_SPEC_ROUTER` (`1` vs `0`) with activation counters and a paired 4-node A/B against `specCommandQueue`.
- **Task S2.2 — `SpecRouter` Precision & Timeliness Tuning (`NanoExpertResidency.swift`):**
  - Sweep `specRouterMaxPrefetch` and probability/logit-margin threshold so `NVMeSliceReader` only prefetches high-confidence cold misses that complete *before* Wave-2 `waitReady`, eliminating wasted speculative SSD reads that delay demand reads.
- **Task S2.3 — Per-Block Metal Command-Buffer & Dispatch Coalescing (`NanoDistributedBackend.swift`, `NanoMetalPipelines.swift`):**
  - Audit all `40` decode blocks for split `commitAndWait` boundaries:
    1. On the **MoE 100%-ready path** (`pendingW1Descriptors.isEmpty`, ~85–92% of blocks when warm), fuse `pendingTail` + shortcut RMSNorm/router/prep + mixer (`GDP` or short-context `Sparse`) or fuse `latentNorm + shardedUp` (`makeLatentNormAndUpCB`, `NanoDistributedBackend.swift:2492`) with adjacent work wherever no cross-rank collective intervenes.
    2. On `executeDecodeSparse` (`>2K` path, `line 3276`), replace `MetalOps.encodeBF16GEMV` (`woCB` separate generic pipeline lookup) with `dispatchNanoBF16GEMV` (`nano_gemv_bf16_sx6k_r8`) and defer `wo` or fuse into the block tail where legal.
- **Task S2.4 — L1 vs Anonymous-`mmap` L2 Residency Split Audit:**
  - Run a paired 256-token + 512-token sweep comparing `(L1=2,432, L2=1,024)` vs `(L1=2,560, L2=512)` vs `(L1=2,592, L2=0)` with `TTDD_NANO_SHARD_DOWN=1` (and test `TTDD_NANO_SHARD_UP=1` parity + speed), checking `IOGPU MiB < 4,342 MiB`, `Swapins == 0`, `Swapouts == 0`, and `moeNVMeWaitNs`.
- **Exit Gate S2:** Canonical user prompt (`"difference swift vs c++ in detail in 10 chapters"`) achieves **`> 15.0 tok/s` sustained single-stream decode** over HTTP `ttdd serve` across `≥3` paired runs with `Swapouts == 0`, `Swapins == 0`, and exact greedy parity.

---

### Milestone S3 — Cold/Warm Prefill Acceleration, Lower TTFT & Non-Polluting L1 Admission
**Goal:** Maximize prefill `tok/s`, reduce cold & cached TTFT, and protect hot decode experts in L1 (`Phase 2 dependency: interleaved prefill in 4-session mode`).

- **Task S3.1 — Non-Polluting Prefill L1 Admission (`Sources/Runtime/GlobalExpertCache.swift`, `Sources/Mistral5Nano/NanoExpertResidency.swift`):**
  - **Problem:** A `B = 64` or `B = 256` prefill chunk activates `~250–420` unique experts per MoE block (`> 7,000` slices across 28 MoE blocks), sweeping `SynchronizedGlobalExpertCache` (`2,432` L1 slots) and evicting the hot Zipfian decode working set.
  - **Implementation:** Add a `prefillStreamingMode` reservation policy:
    1. Hits on already-resident L1 experts still execute zero-copy in place and increment Clock-LFU protection.
    2. Cold prefill misses stream into a bounded **rotating staging window** of L1 (`e.g., 256–384` unshielded slots, or insert at LRU eviction-head with `refBit = 0` without evicting `refBit > 0` shielded decode experts) and bypass L1→L2 `memcpy` archival churn for one-hit prefill experts (`assignCount == 1`).
- **Task S3.2 — Cross-Block LBA-Sorted Async Prefill Prefetch (`NanoDistributedBackend.swift`, `NanoExpertResidency.swift`):**
  - During `advancePrefillChunk` (`B = 64..128`), use block `L`'s pre-MoE chunk hidden states (`[N × 3072]`) to evaluate block `L+1`'s `[512 × 3072]` router (on CPU AMX in parallel with block `L`'s GPU MXFP4 W1/W2!), deduplicating and **LBA-sorting** block `L+1`'s missing expert records so ANS2 streams continuously at `1.3–1.55 GiB/s` (`QD ≥ 8`) while the GPU computes block `L`.
- **Task S3.3 — Verify & Default-Enable Qualified Tiled W2 / Chunk Sizing (`B = 64` vs `B = 128`):**
  - Paired benchmark `TTDD_NANO_FAST_TILED_W2=1` (`nano_mxfp4_prefill_w2_by_expert` + `nano_mxfp4_prefill_w2_reduce_tokens`) and `B = 64` vs `B = 128` chunk size on both the 26-token canonical prompt, a 700-token coding-agent prompt, and the 11,497-token fixture (`maxChunkVsSingle == 0.0` / BF16 tolerance verified, `Swapouts == 0`, `Swapins == 0`).
- **Task S3.4 — Prefix-Cache TTFT Fast Path:**
  - Parallelize multi-block GDP snapshot restore + `NanoSparseKVStore.rewind` across P-cores and eliminate unnecessary barrier round-trips on 100%-prefix-restored (`prompt.count - 1` hit) turns so warm multi-turn agent TTFT drops to **`≤ 75 ms`**.
- **Exit Gate S3:** Cold TTFT / prefill `tok/s` improved in 3/3 paired runs (`26`-tok, `700`-tok, `11.5K`-tok), warm cached TTFT `≤ 75 ms`, hot L1 decode `tok/s` after a `700`-token uncached prefill shows zero cache-wipe regression, `0` swap.

---

### Milestone S4 — Long-Context (`>2,048` & `>16,384`) DCP Sparse Decode Acceleration
**Goal:** Eliminate the `>2K` (`~5.0 tok/s`) and `>16K` long-context decode cliffs for real coding-agent sessions (`Phase 2 dependency: per-slot >2K..1M batched DCP`).

- **Task S4.1 — Zero-Copy & High-Occupancy `wo` on `>2K` DCP Decode (`NanoDistributedBackend.swift:3155–3292`):**
  - Replace `MetalOps.encodeBF16GEMV` on `woCB` (`line 3277`) with `dispatchNanoBF16GEMV` (`nano_gemv_bf16_sx6k_r8`) and fuse `wo` directly into the next block's opening CB (just like `NanoPendingDecodeTail`), eliminating **8 full `commitAndWait(woCB)` round-trips per token** (`8` sparse blocks × `1` CB saved = `8` fewer GPU sync barriers/token!).
  - Overlap MoE shortcut RMSNorm + router (`moePrep`) for the current sparse block **during** the first `allGatherRaw(20,480 B)` ring exchange so CPU/ring wait hides behind GPU/AMX prep.
- **Task S4.2 — Overlapped Hot-Ring GPU Compute + Async Cold-SSD KV `pread` (`>16,384` tokens, `NanoSparseKVStore.swift`):**
  - Partition `state.dcpLocalIndices` into:
    - `hotIndices`: rows currently resident in `NanoSparseKVStore`'s `4,096`-row RAM hot ring (`zero` syscalls).
    - `coldIndices`: older rows requiring `F_NOCACHE` SSD `pread`.
  - When `coldIndices` is non-empty (`context > 16,384`):
    1. Gather `hotIndices` from RAM immediately and dispatch `dcpHotCB` (`sparseScores` + `sparseSoftmax` + `sparseOutput` → `(out_hot, lse_hot)`) asynchronously on the GPU.
    2. Concurrently `pread` `coldIndices` across parallel I/O workers into the tail of `sparseGatheredKBF16Buf` / `sparseGatheredVBF16Buf` (sorted by file offset for ANS2 efficiency).
    3. Dispatch `dcpColdCB` → `(out_cold, lse_cold)` and merge `(out_hot, lse_hot)` + `(out_cold, lse_cold)` into `dcpPartialSendBuf` via exact 2-way LSE combine before the `16,448 B` partial `allGatherRaw`!
- **Exit Gate S4:** Exact mathematical parity (`max |diff| <= 1e-6` vs single-pass `gatherRows` across hot+cold boundaries in `NanoDistributedBackendTests`); `11,497`-token decode rises from `5.00 tok/s` to **`≥ 8.5–10.0 tok/s`** and `20,480`-token decode maintains `0` `Swapouts` / `0` `Swapins`.

---

### Milestone S5 — Phase 1 Production Qualification & Deployment
- **Task S5.1:** Run full `Mistral5NanoTests`, `RuntimeTests`, `TransportTests`, and `CoreTests` + `swiftlint lint --strict` on `node1` (`0` failures, `0` warnings).
- **Task S5.2:** Build deterministic M2 release `ttdd` (`-O -target-cpu apple-m2`, `TB4NetC` `-O2`) + `ttdd.build-receipt.json` on `node1`, deploy atomically across `node1`–`node4`, and verify:
  1. Canonical prompt (`"difference swift vs c++ in detail in 10 chapters"`) over HTTP `ttdd serve` achieves **`> 15.0 tok/s` decode**, improved cold & warm TTFT/prefill, `0` `Swapouts`, `0` `Swapins`.
  2. Long-context `11,497`-token fixture and coding-agent SSE streaming + mid-request disconnect pass cleanly.
- **Task S5.3:** Deploy the verified Phase 1A (`>15.0 tok/s` `K = 0`) release binary as `ttdd` on all 4 nodes, commit/push `main`, and update the GitHub Wiki & `Project-Tracker.md`. **Do not promote to `ttdd-test` automatically**; only replace the preserved emergency fallback `ttdd-test` when the user explicitly instructs it. Then proceed to **Phase 1B: Clean-Sheet TTDD Drafting Engine (MTP v2, Milestones `D0`–`D3`)** in [`2026-12-23-nano-drafting-engine-mtp-v2-plan.md`](2026-12-23-nano-drafting-engine-mtp-v2-plan.md) (`target: 20–26+ tok/s` single-session decode) before starting Phase 2 (`4-Session Continuous Batching`).
