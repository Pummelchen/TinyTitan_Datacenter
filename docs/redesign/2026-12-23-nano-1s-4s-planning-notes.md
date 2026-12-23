# Mistral 5 Nano — 1-Session (`>15 tok/s`) & 4-Session Planning Extraction (2026-12-23)

> **Purpose:** Distill and synthesize the highest-impact, concretely viable ideas from three architectural analyses (`1/3`, `2/3`, `3/3`), reality-checked against TTDD's actual `NanoDistributedBackend` implementation (`Sources/Mistral5Nano/NanoDistributedBackend.swift`) and 4× Mac mini M2 8 GB hardware constraints (`0` swapouts / `0` swapins, `100 GB/s` unified LPDDR5 DRAM, raw-L2 TB4 bidirectional ring, `1.55 GiB/s` / `1.66 GB/s` cold ANS2 NVMe SSD, `~4,342 MiB` `IOGPU` wired residency cliff).
>
> **Current Verified Baseline (`main` `63af691e`, `NanoDistributedBackend`):**
> - **1-Session (`D = 1`) canonical user prompt (`"difference swift vs c++ in detail in 10 chapters"`, `≤2K` short context, `0` swapouts):** `14.00–14.19 tok/s` (`70.47–71.45 ms/tok`) warm TP4 decode (`13.54–13.65 tok/s` cold decode), `81.1–83.5 ms` (`311–320 tok/s`) prefix-cached prefill (`2.42–2.46 s` cold prefill), `39.17 ms/tok` GPU execution time.
> - **Current residency defaults (`TTDD_NANO_SHARD_DOWN` default-on):** `L1 = 2,432` slots (`+32` prefetch = `2,464 × 816 KiB = 1.92 GiB` `expertSlab`) + `L2 = 1,024` anonymous `mmap` victim slots (`~816 MiB`) + `2.29 GiB` `NanoTrunkSlab` + `NanoSparseKVStore` (`4,096`-row/rank hot ring = `16,384` global tokens before SSD KV fallback).
> - **Already implemented (filtered out where redundant):** TP=4 channel-sliced `816 KiB` (`51 × 16 KiB`) `[w1 | w2]` MXFP4 records; `F_NOCACHE` parallel `NVMeSliceReader`; `SpecRouter` cross-layer lookahead (`~91.3%` short-context hit rate); dedicated P-core-pinned `pthread` inference & ring workers (`PinnedSerialWorker`); `2 KiB` `fastRingMinPSample`. **MTP remains dropped** per `AGENTS.md`.

---

## Source 1/3 — Extracted High-Impact Ideas

### 1-Session Mode (`>15 tok/s` decode, faster prefill, lower TTFT, `0` swap)
1. **Replace `IOAccelerator` GPU "busy %" (85%) with achieved `SOC` memory bandwidth (`GB/s` / `100 GB/s`) & exposed stage wall time:**
   - `85%` `Device Utilization %` only means at least one Metal command buffer sits on the AGX scheduler (including small-kernel launch gaps, sequential barriers, or downclocked GPU states). Using `ttdd-monitor v73`'s live `IOReport` AMC/DCS `SOC` bandwidth (`GB/s`) alongside `[NANO-PROF]` and `MISTRAL5NANO_PROFILE_RING=1` across all 4 ranks pinpoints where the ~`31.3 ms` gap between `39.17 ms` GPU kernel time and `70.47 ms` wall time is spent. Crossing `15.0 tok/s` (`66.67 ms/tok`) requires eliminating **`~4.0 ms/tok`**.
2. **Audit single-P-core host serialization on the pinned inference thread (`affinityTag: 1`):**
   - Average P-CPU utilization looks modest (`~25–40%`) because 1 of 4 P-cores runs the serial inference loop while the other P-cores idle between ring/NVMe bursts. Offloading non-dependent per-block CPU preparation off the critical `affinityTag: 1` thread during active GPU/ring windows directly attacks host-side serialization.
3. **Target *exposed* straggler NVMe tail across the 4 ranks rather than raw SSD `GB/s`:**
   - Moderate `0.4–0.6 GB/s` SSD throughput during warm decode reflects ~91% L1+L2+prefetch hits plus duty-cycle averaging (`~29–43 MB/token` vs `234 MB/token` all-miss), not a slow SSD. Single-token latency is governed by whichever rank experiences the slowest *unhidden* NVMe read tail before a collective barrier.

### 4-Session Mode (`0` swap, maximum 4-node throughput)
1. **Build `parallel-four` natively inside `NanoDistributedBackend` (retire `Mistral5NanoBatch64Model` / `parallel-eight`):**
   - Legacy `parallel-eight` bypassed `NanoDistributedBackend`, swapped `~1.1 GB`, fell back to token-by-token serial prefill for `<8` requests, wiped expert cache every block, threw above `2,048` context on sparse decode, and padded inactive lanes with dummy EOS tokens (`~7.8 tok/s` aggregate).
2. **True variable active-lane batching (`D ∈ {1, 2, 3, 4}`) with zero dummy EOS padding:**
   - Dispatch exact `D`-wide kernels so `1` active session runs at full `1-session` speed (`≥15 tok/s`), while `2, 3, 4` sessions amortize every BF16 dense-trunk weight read (`~2.3–2.4 GiB/node/token` read once for `D` tokens).
3. **Lightweight per-session state slots (`4×`) over one shared weight/cache arena:**
   - Each of the 4 slots owns only its independent SSD-backed `NanoSparseKVStore` + bounded hot ring, growable BF16 indexer keys, GDP recurrent/conv buffers (`~3.4 MiB/slot`), token cursor, and sampler/XGrammar state.
4. **Batched ring collectives + cross-session expert deduplication + decode-first continuous batching:**
   - Pack `D` hidden vectors into fused ring collectives, deduplicate overlapping routed experts across active sessions, and refill/chunk-prefill idle slots at token boundaries without stalling active decode lanes.

---

## Source 2/3 — Extracted High-Impact Ideas

### 1-Session Mode (`>15 tok/s` decode, faster prefill, lower TTFT, `0` swap)
1. **CPU AMX (`Accelerate` / `vDSP` / `BNNS`) co-scheduling in parallel with Metal GPU & ANS2 DMA:**
   - M2's CPU AMX matrix coprocessor natively supports BF16/FP32 in unified LPDDR5 DRAM at zero copy cost, yet sits idle during Metal execution and ring collectives. Running **lookahead `L+1`/`L+2` `mlp.gate` router GEMVs (`[512 × 3072]` BF16 = `3.0 MiB` + RMSNorm)** on CPU AMX removes `SpecRouter` command-buffer submission/scheduling contention from Metal's `specCommandQueue` and fires `NVMeSliceReader` prefetches earlier in the layer cycle.
2. **Aggressive Metal command-buffer coalescing & AGX dispatch reduction:**
   - Auditing and fusing remaining split dense-trunk / norm / residual dispatches per block reduces host/AGX dispatch overhead (`~3–5 ms/tok` headroom toward `>15 tok/s`).
3. **ANS2 single-NAND Queue-Depth (`QD`) pipeline depth on cold prefill & cold decode:**
   - Base 256 GB M2 Mac minis (single-NAND die on ANS2) deliver `~0.78–0.97 GiB/s` with 1 reader vs `~1.55 GiB/s` (`~1.22 GiB/s` under concurrent Metal load) with deeper async queues. Keeping `L+1` + `L+2` lookahead prefetches LBA-ordered and overlapped shrinks cold TTFT and cold decode stalls.

### 4-Session Mode (`0` swap, maximum 4-node throughput)
1. **Explicitly engineer around Sparse MoE "Union Bloat" (`E_unique(4) ≈ 28–39` unique experts/layer vs `10` at `D = 1`):**
   - While dense BF16 trunk reads amortize `~4×` across 4 sessions, 4 unrelated prompts activate `~3–3.9×` as many unique experts per layer (`512 × (1 - (502/512)^4) = 38.84` uniform; `~28–34` under Zipfian skew).
   - **Design rules that follow:**
     1. **Protect `L1 + L2` expert cache capacity** by keeping per-session RAM overhead ultra-lean (`≤ 15–25 MiB/slot` in RAM).
     2. **Expert-Major Tiled MXFP4 Decode (`uniqueExperts` grouping for `D = 2..4`):** Group the `D × 10` routes by unique `expertID` (reusing prefill's `NanoPrefillUniqueExpertSlice` concept) so Zipfian hot experts shared by 2+ sessions are read from DRAM once, while cache misses issue as one LBA-sorted union NVMe batch (`QD = 4..10`, driving SSD cleanly toward its `~1.22 GiB/s` loaded ceiling).

---

## Source 3/3 — Extracted High-Impact Ideas (Deep Code-Level Audit)

### 1-Session Mode (`>15 tok/s` short-context decode + massive `>2K` / `>16K` long-context speedup + lower TTFT)
1. **Monitor `vm_stat` `Swapins` (not just `Swapouts`) on `POSIXExpertVictimCache` (`MAP_ANON` L2) + Non-Polluting Prefill L1 Admission:**
   - **Subtle macOS VM trap:** `POSIXExpertVictimCache` (`1,024` slots = `~816 MiB`) uses anonymous `mmap(MAP_ANON)`. Even when `swapouts_delta == 0` during a short window, if macOS previously compressed or paged out older anonymous L2 pages, an apparent "L2 hit" blocks the CPU on a synchronous VM decompress/page-in (`Swapins`), stalling both CPU and GPU!
   - **Actionable fixes:**
     - Always gate benchmarks on **both `Swapouts == 0` AND `Swapins == 0`** across all 4 nodes, and A/B `TTDD_NANO_L1_SLOTS` vs `TTDD_NANO_L2_SLOTS` against `moeNVMeWaitNs`.
     - **Non-polluting prefill L1 admission (stream/bypass mode for `B=64` prefill chunks):** Multi-chunk cold prefill sweeps hundreds of transient experts per block, evicting hot decode experts from L1. Dedicating a small staging window (or LRU-tail insertion without Clock-LFU promotion during prefill) preserves hot decode experts across turns and multi-session interleaved prefills.
2. **Isolate Rank-0 HTTP/SSE/Tokenization from the TP4 Collective Critical Path:**
   - On a lockstep TP4 ring, every microsecond Rank 0 spends formatting SSE JSON chunks, writing sockets, or updating usage/metrics between token steps delays Rank 0's entry into Layer 0's next collective — forcing Ranks 1–3 to spin idle inside `allReduce`! Moving Rank-0 SSE serialization/socket writes onto an asynchronous ring-buffer producer/consumer thread decouples HTTP I/O completely from `PinnedSerialWorker(affinityTag: 1)` (`~0.5–1.5 ms/tok` pure critical-path win for `>15 tok/s`).
3. **Optimize `SpecRouter` by *Precision & Timeliness* (arrived before Wave-2 `waitReady`), NOT prefetch volume:**
   - Over-prefetching low-probability `L+1`/`L+2` candidates inflates SSD `GB/s` while contending with demand `NVMeSliceReader` workers and increasing `moeNVMeWaitNs`. Instrument `served_before_wait / scheduled` and tune `specRouterScanCount` / `specRouterMaxPrefetch` to minimize `moeNVMeWaitNs`.
4. **Fix the `>2,048` and `>16,384` Long-Context Decode Cliff (`NanoDistributedBackend.swift:3153–3265`):**
   - **Huge real-world coding-agent win:** Short context (`≤2,048`) runs at `14.0–14.2 tok/s`, whereas `>2,048` switches to the 2-collective, multi-CB DCP sparse path (`allGatherRaw(20.5 KiB)` → CPU unpack → `kvStore.gatherRows` → `commitAndWait(dcpCB)` → `memcpy` → `allGatherRaw(16.4 KiB)` → separate `woCB`, previously measured at `~5.0 tok/s` at `11.5K` context!).
   - **Two concrete fixes:**
     1. **Streamline `>2K` DCP Sparse Decode:** Fuse `wo` output projection / LSE merge, eliminate redundant CPU `memcpy` bounce buffers, and overlap `MoE` shortcut/spec-router work across the two `allGatherRaw` ring exchanges.
     2. **Async Hot/Cold Split Attention above `16,384` tokens (`4,096` rows/rank hot ring):** When `dcpLocalIndices` includes cold SSD KV rows (`row < total - 4096`), immediately launch GPU partial attention (` partial_hot, LSE_hot `) on the RAM-resident hot-ring rows **while** `NVMeSliceReader` workers `pread` the missing cold KV rows in parallel, then combine `(partial_hot, LSE_hot)` + `(partial_cold, LSE_cold)` via exact online-softmax LSE reduction!
5. **Cross-Rank `TTDD_NANO_PROFILE=1` Straggler Matrix (`rank 0..3` simultaneously):**
   - Capture `[NANO-PROF]` on **all 4 ranks** in the same run (comparing `max_r(gpu) - min_r(gpu)` vs `attnAR`/`moeAR` and `moeNVMeWaitNs`) across both short (`≤1K`) and long (`11.5K` / `>16K`) contexts before and after each optimization.

### 4-Session Mode (`0` swap, maximum 4-node throughput)
1. **Steady-State Aggregate Throughput Law & `IOGPU` `4,342 MiB` Wired Cliff Budget:**
   - Steady-state 4-session throughput is bounded by **both** the SoC trunk roofline and the loaded SSD demand roof:
     $$\text{Aggregate tok/s} \le \frac{\text{Loaded SSD BW per node }(\approx 1.22\text{ GiB/s})}{\text{Avg expert SSD miss bytes per token per node}}$$
   - And per-node wired Metal memory must stay strictly below the **`~4,342 MiB` `IOGPU` cliff** (`node1` also carries HTTP + Tekken tokenizer + Vision weight mappings when active). Every `MTLBuffer` for `D_max = 4` slots must be preallocated once at `init` and accounted against `device.currentAllocatedSize`.
2. **Realistic Ring Scaling (`allReduce` payload scaling vs fixed latency) & Fused Multi-Slot Sampling:**
   - Paired all-reduces (`allReducePair`) previously measured `~18–22%` faster than two singles (not `2×` free, because wire serialization grows with payload bytes). Therefore, keep `FP16` ring payloads compact, fuse `D` slots into one collective header/frame per sync point, and **batch `lm_head` (`[D × VocabShard]`) + one fused `D`-slot `fastRingMinPSample` (`D × 2,056 B ≤ 8.2 KiB`)** instead of `D` full-vocabulary logit gathers!
3. **Full `>2,048` & `>16,384` DCP Sparse Support Across All `D ∈ 1..4` Slots (Non-Negotiable for Coding Agents):**
   - Real coding-agent sessions routinely sit at `8K–64K` tokens (as seen live today with a `46,789`-token prefill!). Unlike legacy `Batch8BlockExecutor` (which crashed at `position > 2048`), every session slot `s ∈ 0..<4` must run independent arbitrary-position (`≤ 1M`) sparse indexer scoring + DCP KV gather, packing `D` slots' `sparseStageRecord` (`D × 20.5 KiB`) and `sparsePartialRecord` (`D × 16.4 KiB`) into **two shared ring `allGatherRaw` calls per sparse layer** regardless of `D`.
4. **Zero-Stall Continuous Slot Scheduler + Non-Polluting Interleaved Chunked Prefill:**
   - No 20 ms artificial decode wait window; a finished session streams `[DONE]` immediately and its slot refills at the very next token boundary.
   - New requests prefill in `B = 64` chunks into their target slot `s` (reusing prefix-cache snapshots across all 4 slots!) using non-polluting L1 expert admission so an incoming prompt prefill never flushes the hot L1 experts of the other 3 decoding sessions.

---

## Unified Synthesis — Prioritized Engineering Roadmap

### Track A: 1-Session Mode (`14.19 → >15.0 tok/s` Short-Context Decode, Faster `>2K`/`>16K` Long-Context, Lower TTFT, `0` Swap)
1. **A0 — 4-Rank `[NANO-PROF]` + `Swapins`/`Swapouts` + `SOC GB/s` Baseline (Short `≤1K` & Long `11.5K`/`20K`):** Establish exact per-rank `gpu`, `attnAR`, `moeAR`, `moeNVMeWait`, `cpuRoutePrep`, and `Swapins` breakdown; target the **`-4.0 ms/tok`** (`70.47 ms → ≤66.5 ms`) needed for `>15.0 tok/s`.
2. **A1 — Async Rank-0 SSE/HTTP Offload + Single-P-Core Host Deserialization:** Decouple Rank-0 socket/JSON/ledger work from `PinnedSerialWorker(affinityTag: 1)` so Rank 0 never arrives late at Layer-0 collectives.
3. **A2 — CPU AMX (`Accelerate`) Offload for `L+1`/`L+2` `SpecRouter` + Timeliness/Precision Tuning:** Run lookahead `[512 × 3072]` BF16 router projections on idle CPU AMX cores in parallel with GPU MoE/Attention, removing `specCommandQueue` contention on AGX and tuning prefetch cutoff for minimum `moeNVMeWaitNs`.
4. **A3 — Per-Block Metal Command-Buffer Coalescing & Non-Polluting Prefill L1 Admission:** Merge remaining split dispatches per block, verify zero anonymous-L2 `Swapins`, and prevent `B=64` prefill chunks from evicting hot decode experts from L1.
5. **A4 — Long-Context (`>2K` & `>16K`) DCP Sparse Acceleration:** Overlap shortcut/spec work with DCP `allGatherRaw` stages, remove CPU bounce copies, and split `>16K` KV attention into overlapped GPU hot-ring compute + async NVMe cold-row `pread` merged via online LSE.

### Track B: 4-Session Mode (`D ∈ 1..4` Continuous Batching on `NanoDistributedBackend`, `0` Swap)
1. **B1 — 4-Slot Zero-Swap State Architecture (`NanoSessionSlot[0..3]` under `4,342 MiB` `IOGPU` Cap):** Split mutable sequence state (`GDP` conv/recurrent `3.4 MiB/slot`, per-slot SSD-backed `NanoSparseKVStore` with bounded hot-ring budget, growable BF16 indexer keys, position, RNG, XGrammar mask) into 4 reusable slots sharing one `NanoTrunkSlab`, one `NanoExpertResidency` (`L1 + L2`), and one `D_max = 4` scratch arena.
2. **B2 — Exact Variable-`D` (`D ∈ {1, 2, 3, 4}`) Batched Trunk, GDP, & Full-1M DCP Sparse Kernels:** Dispatch true `D`-row BF16 GEMMs (`batch2`/`batch3`/`batch4`, zero EOS padding), batched `D`-slot GDP recurrent step, batched `>2K` DCP `allGatherRaw(D × record)` sparse attention, and batched `lm_head` + single fused `D`-slot `fastRingMinPSample` (`≤ 8.2 KiB`).
3. **B3 — Expert-Major Grouped MXFP4 Decode (`uniqueExperts` Union) + LBA-Sorted Cross-Session Prefetch:** Deduplicate `D × 10` active expert routes per MoE block into unique `expertSlab` slices (taming `28–39`-expert union bloat and pushing ANS2 NVMe `QD = 4..10` cleanly toward `~1.22 GiB/s` on misses), with fused `D`-vector FP16 ring `allReduce`s.
4. **B4 — Decode-First Continuous Slot Scheduler & Independent Multi-Stream SSE Router:** Immediate per-session SSE token streaming, token-boundary slot refill + cooperative per-slot disconnect cancellation, cross-slot prefix-cache snapshot sharing, and controlled `D = 1, 2, 4` A/B qualification (aggregate `tok/s`, per-session `tok/s` & ITL, `L1` hit rate, `nvmeWait`, `0` `Swapouts` & `0` `Swapins`).
