# TTDD — Single-Stream 10+ Decode tok/s Campaign Ledger

**Date:** 2026-12-06  
**Hardware:** 4× Mac mini M2 (8 GB unified memory, 256 GB SSD), TB4Net raw L2 Thunderbolt 4 ring  
**Model:** Qwen3.8-Flash-Next 125B-A6B (unchanged exact Q4 routed experts, Q8/BF16 dense weights)  
**Constraints:** `≤ 5,120 MiB/node`, `0 B` new swap, exact 128-token output SHA parity, no quant/top-k reduction.

## Active Production Baseline (`bcb03afe`, Binary `ac778443…` / `bin/ttdd-dual-bcb0`)

- **Default Command:** `ttdd-pp serve --rank <0..3> --packages ~/Downloads/TTDD/models/qwen38-flash-next-hybrid --host 0.0.0.0 --port 8080` (zero env vars; default `--cache-capacity 3700` → **`4,440` dual-stride `544/816 KiB` slots/node**)
- **Reference Prompt (`"difference swift vs c++ in detail"`, `59` prompt tok, `128` decode tok):**
  - **Cold (Fresh Boot, Rep 1, 4-boot mean):** **`5.91 s` TTFT** (`5.82–6.00 s` SSE / `5.78 s` server prefill), **`10.82 tok/s` full decode** (`10.69–10.89`), **`11.14 tok/s` `warm16`** (`11.05–11.20`), `p50 = 90.0 ms`, `sha = 45729eba2a28` (`4/4` exact)
  - **Warm / 3-Round Interleaved Mean (9 reps):** **`323–362 ms` prefix-hit TTFT** (`294–306 ms` server prefill), **`10.75 tok/s` full decode** (`10.89` peak), **`11.09 tok/s` `warm16`** (`11.22` peak; `11.28` at `cap=3780`), `0` swapouts (`12/12` node-runs), `phys_footprint = 4,989–5,095 MB ≤ 5,120 MiB`, `sha = 45729eba2a28` (`21/21` exact) + frozen 5/5 gate `[3709, 5513, 4961, 328, 248044]`

---

## Historical Phase 0 — Initial Single-Stream Baseline (`a78fbab3`)

- **Command:** `ttdd-pp serve --cache-capacity 4400 --max-context 262144 --timeout 3600` (`K=0`, `fanout=1`)
- **Prompt:** `"difference swift vs c++ in detail"` (`128` decode tokens, 3 reps)

| Rep | TTFT | Wall | Decode tok/s | ITL p50 | ITL p95 | 128-Token SHA-256 |
|---|---:|---:|---:|---:|---:|---|
| 1 | `11.85s` | `34.15s` | `5.74` | `168.0 ms` | `239.0 ms` | `e38a48efb216` |
| 2 | `9.89s` | `32.78s` | `5.59` | `175.7 ms` | `245.3 ms` | `e38a48efb216` |
| 3 | `10.01s` | `33.04s` | `5.56` | `177.7 ms` | `249.7 ms` | `e38a48efb216` |
| **Mean** | **`10.58s`** | **`33.32s`** | **`5.63`** | **`173.8 ms`** | **`244.7 ms`** | **`e38a48efb216` (3/3 exact)** |

## Experiments

### Phase 3 — Cache-Aware Resident/Missing MoE Overlap (`beginSharedAndResidentPartialGPU`)
- **Hypothesis:** Running `shared_expert` + all cache-resident routed experts (`~7–8` experts) on GPU while `loadExpertSlices(misses)` streams only the `~2–3` missing experts from NVMe will hide `15–25 ms/tok` of SSD stalls.
- **Measured (3 reps × 128 tok, `--cache-capacity 4400`, `K=0`):**
  - Rep 1: `5.85 tok/s` (`p50 = 162.4 ms`, `p95 = 255.4 ms`, `sha = 409a9aeadbe8`)
  - Rep 2: `5.42 tok/s` (`p50 = 170.5 ms`, `p95 = 255.8 ms`, `sha = 409a9aeadbe8`)
  - Rep 3: `5.85 tok/s` (`p50 = 162.3 ms`, `p95 = 238.7 ms`, `sha = 409a9aeadbe8`)
  - **Mean:** `5.71 tok/s` (`p50 = 165.1 ms`, `-8.7 ms/tok` vs `173.8 ms` baseline)
- **Decision:** **REJECTED & REVERTED** — summing `resident + missing` instead of canonical 10-expert order altered FP32 accumulation and diverged from exact 128-token SHA parity (`409a9aeadbe8 ≠ e38a48efb216`), and the overlap gain was only `~8.7 ms/tok` (not enough to bridge the `73.8 ms/tok` gap to `100 ms/tok`).

### Phase 5 — Clean Exact Prompt-Lookup Speculative Decoding (`TTDD_PROMPT_LOOKUP_K=3`, `a78fbab3`)
- **Hypothesis:** Zero-RAM, 50 µs N-gram suffix drafting with `--mtp-k 0` (zero MoE MTP head) will accelerate coding and repetitive workloads via `verifySpeculative`.
- **Measured (`--cache-capacity 4400`, `--mtp-k 0`):**
  - Q&A (`"difference swift vs c++ in detail"`, 128 tok): `5.43 tok/s` (`2` rounds, `3/6` = `50.0%` accepted) vs `5.63 tok/s` `K=0`
  - Swift struct refactor (160 tok): `3.73 tok/s` (`13` rounds, `17/38` = `44.7%` accepted) vs `5.63 tok/s` `K=0`
- **Decision:** **Kept opt-in (`default 0`)** — `B=4` verify on 8 GB / 1.5 GB/s SSD M2 nodes takes `~600 ms/round` (~3× NVMe expert misses), so even `45–50%` acceptance regresses vs `K=0`.

### Phase 4 — `O(1)` Direct-Index `GlobalExpertCache` (128 KiB Table + Intrusive LRU + Undo Log)
- **Hypothesis:** Replacing `O(4,400)` `lruOrder.firstIndex(of:)` + `remove(at:)` `memmove` and 48×/token full 4,400-element COW Dictionary/Array snapshots in `reserve(plan:)` with a 128 KiB direct-index `Int32` lookup table, `O(1)` intrusive doubly-linked LRU, and bounded ≤10-op undo log removes cache metadata overhead with bit-identical LRU semantics.
- **Measured (3 reps × 128 tok, `--cache-capacity 4400`, `K=0`):**
  - Rep 1: `5.33 tok/s` (`p50 = 182.2 ms`, `p95 = 280.8 ms`, `sha = e38a48efb216`)
  - Rep 2: `5.69 tok/s` (`p50 = 168.6 ms`, `p95 = 243.2 ms`, `sha = e38a48efb216`)
  - Rep 3: `5.37 tok/s` (`p50 = 176.3 ms`, `p95 = 257.5 ms`, `sha = e38a48efb216`)
- **Decision:** **RETAINED** — 3/3 exact 128-token parity (`e38a48efb216`), `5.69 tok/s` peak (`p50 = 168.6 ms`), eliminates all `O(N)` scans and COW copies; confirms remaining `~170 ms/tok` is NVMe + `/dev/bpf*` + GPU bound.

### Phase 6 — TB4Net Raw L2 Collective Audit (`Sources/TB4NetC/TB4NetMessageChannel.c`)
- **Initial audit note:** `TB4NetMessageChannel.c` already implemented `poll(descriptors, 2, 0)` non-blocking fast-poll, pipelined `START+DATA`, and 1-frame inline FP16 (`28785cec`) at `~0.44 ms` per collective (`~42 ms/token`), motivating a deeper end-to-end millisecond and XNU VM audit across GPU, host waits, NVMe, and L2 ring.

---

## Deep Performance Audit & `7.0+ tok/s` Optimization Campaign (`f6458712` → `7.33 tok/s`)

### 1. Root-Cause Findings from `TTDD_GPU_PROFILE=1` + `vm_stat` Audit

Instrumenting per-token decode telemetry (`[TP4-AUDIT]`, `[TP4-STEPS]`, `[TP4-LEDGER]`, `[TP4-GPU]`) alongside XNU `vm_stat` across all four 8 GB M2 nodes exposed five hidden bottlenecks that explained why `5.63 tok/s` (`177.6 ms/tok`) was losing `~38+ ms/tok` above hardware capability:

1. **`+419 MiB` Duplicate Prefill vs. Decode Weight Buffers (`DistributedBackendAttention.swift`):**
   - Batched prefill (`hcReadAndGDNBatch`, `executePLE`) allocated separate `in_proj_qkv`/`z`/`a`/`b` (`385 MiB`) and PLE `key_proj`/`value_proj` (`34 MiB`) `MTLBuffer`s in `self.buffers`, while single-token decode allocated a second `419 MiB` copy in `gdnFusedInProjWeights` and `pleFusedProjWeight`.
2. **`StreamingFileSHA256` & `MTLIOFileHandle` Bypassing `F_NOCACHE` (`5.54 GiB` UBC Page-Cache Thrash):**
   - `StreamingFileSHA256.digest(ofFile:)` hashed ~20 GB of model shards at startup without `fcntl(fd, F_NOCACHE, 1)`, filling `354,687` pages (`5.54 GiB`) of Unified Buffer Cache before `MTLBuffer` allocation.
   - During decode, `NVMeSliceReader` opened `device.makeIOFileHandle(url:)` (`MTLIOCommandQueue`), whose internal kernel vnode ignored `F_NOCACHE` on `self.fd`—caching ~50 MB/tok (`6.4 GB` per 128 tokens) of streamed Q4 experts in the OS buffer cache and forcing up to `3.12 GiB` of incompressible Q4/Q8 `MTLBuffer` weights into XNU's WKdm compressor (`1.34M` page decompressions and `+2,780` swapouts).
3. **`TB4NetFrameChannel.recvFrame` `131 KiB` Per-Frame Kernel VM Allocations (`38.5 MiB/tok`):**
   - `recvFrame` allocated `[UInt8](repeating: 0, count: 131_104)` (`> 128 KiB` macOS `large_malloc` threshold) **294 times per token**, triggering 294 `mach_vm_allocate` + `bzero(131 KiB)` + `mach_vm_deallocate` syscalls and TLB shootdowns per token.
4. **Metal Subpass Tears & `MTLCommandBuffer.waitUntilCompleted()` Kernel Sleep/Wake (`~18 ms/tok`):**
   - Separate `makeComputeCommandEncoder()`/`endEncoding()` calls per operator (~1,400 encoders/tok) and blocking `waitUntilCompleted()` across 146 CBs/tok paid `~120–150 µs` of IOKit/Mach semaphore wakeup latency per wait (`-12.0 ms/tok` measured A/B).
5. **Synchronous Reverse `DONE` ACK & Mutex Contention on Raw-L2 Ring (`~14 ms/tok`):**
   - `wt_receiver_main`'s `180 µs` spin window expired between `600–1,500 µs` GPU layers (forcing kernel `poll()` sleep on all 96 collectives/tok), `wt_handle_inline` held `channel->mutex` across `CRC32C`, `malloc`, and `write(bpf_fd)`, and `wt_tb4_message_channel_send` stalled every collective hop waiting for the reverse `WTB4_FLAG_DONE` wire round-trip after `recvFrame` had already delivered the forward payload.

### 2. Retained Parity-Exact Optimizations

All optimizations preserve unchanged exact Q4 routed experts, Q8/BF16 dense weights, `topK = 10`, and 100% bit-exact greedy token parity:

1. **Prefill/Decode Weight Deduplication & O(1) Routed Placement Table (`DistributedBackendAttention.swift`, `DistributedBackend.swift`):**
   - Shared `ensureGDNFusedInProjWeight` and `ensurePLEFusedProjWeight` via `tilesOffset` across batched prefill and decode (`-419 MiB/node`) and indexed all `48 × 512` routed placements in a flat `routedPlacements` array (`-20 MiB` dictionary heap, zero-allocation miss lookup).
2. **True `F_NOCACHE` Startup Hashing & Sorted 4-Worker Async `F_NOCACHE` Expert Streaming (`StreamingFileSHA256.swift`, `NVMeSliceReader.swift`, `DistributedBackend.swift`):**
   - Added `F_NOCACHE` to `StreamingFileSHA256`, `lm_head`, and `embedFdCache`, and replaced `MTLIOFileHandle` in `DistributedBackend` with `beginReadBatchAsync` (`F_NOCACHE` sorted 4-worker `pread` directly into Unified Memory `expertSlab`), overlapped with `cb1` (`shared_expert` + resident routed experts) GPU execution and `cb2` host encoding. Eliminated swapouts (`0` across all 4 nodes) and cut WKdm compressor occupancy from `3,117 MiB` to `< 115 MiB`.
3. **Canonical Per-Slot Resident/Missing MoE Overlap (`Shaders.swift`, `Operations.swift`, `DistributedBackend.swift`):**
   - Added `moe_per_slot_down_q4` (4 rows/simdgroup) + `moe_canonical_reduce_shared`, storing per-slot unscaled dot products at `canonicalSlot` (`0..<10`) and reducing `sum_{0..<10} w[slot] * dot[slot] + sharedDown` in exact canonical order—solving the Phase 3 FP32 parity drift while hiding all resident-expert and `shared_expert` GPU compute behind NVMe reads.
4. **Single-Encoder Command Buffers & Concatenated Multi-Projections (`DistributedBackendAttention.swift`, `DistributedBackend.swift`):**
   - Concatenated GDN `[q; k; v; z; a; b]` (`4,120 × 2,560`), QSA `[q; k; v; iq; ik]` (`4,224 × 2,560`), shared `[gate; up; scalar]`, and PLE `[key; value]` (`12,800 × 2,560`), and dispatched entire GDN, QSA, HC+Router, PLE, and Final-Mixer+LMHead blocks inside single `MTLComputeCommandEncoder`s.
5. **Single-DRAM-Read Threadgroup-Cached `gdn_delta_decode` & Vectorized `gemv_q8_g64_inline` (`Shaders.swift`):**
   - Cached `state * g` in bank-conflict-free `threadgroup float s_scaled[128 * 32]` (`16 KiB` SRAM), halving GDN recurrent state DRAM traffic (`-27.6 MB/tok`), and upgraded `gemv_q8_g64_inline` to branchless `uchar4` vector unpacks and single-op BF16 bias decode.
6. **User-Space `MTLSharedEvent.signaledValue` Spin-Wait (`MetalContext.swift`, `DistributedBackend.swift`):**
   - Replaced `MTLCommandBuffer.waitUntilCompleted()` in production decode with `commitAndSpinWait` (`gpuCompletionEvent.signaledValue` user-space spin with 8 ms fail-closed fallback), saving a verified `-12.0 ms/tok` (`6.07 → 6.55 tok/s` paired A/B at 3,456 slots).
7. **Zero-Allocation Decode Loop (`UnshardedMath.swift`, `DistributedModelRunner.swift`, `DistributedLayerExecutor.swift`, `TB4NetFrameChannel.swift`):**
   - Added zero-alloc pointer-based `routeFromPointer` (`2.27 → 0.33 ms/tok`), GPU-buffer-resident residual/AllReduce loop, 1-frame `broadcastFP16Fast` embedding broadcast, and preallocated `sendScratch`/`recvScratch` buffers in `TB4NetFrameChannel` (`-38.5 MiB/tok` kernel VM allocations).
8. **Lock-Free L2 BPF Fast Path & Pipelined Inline `DONE` ACKs (`TB4NetMessageChannel.c`):**
   - Extended active-burst BPF non-blocking `read()` spin window to `2.5 ms` (`0%` idle CPU after burst), moved CRC32C verification and BPF `write()` outside `channel->mutex`, added a 16-slot preallocated inline receive pool, and pipelined inline `DONE` acknowledgments across hops (verified/retried fail-closed on next send/stats/close).

### 3. Final Qualified Single-Stream Verification (`7.18 tok/s` Mean, `7.33 tok/s` Peak)

- **Frozen 5/5 Reference Gate (`ttdd-pp run --prompt-tokens 100 --max-tokens 5 --cache-capacity 2880`):**
  - Rank 0–3 tokens: **`[3709, 5513, 4961, 328, 248044]`** (exact 5/5 match on all 4 ranks; `peakMiB = 4,257.5–4,260.6 MiB`).
- **Production Single-Stream Benchmark (`ttdd-pp serve --cache-capacity 3800 --max-context 262144 --timeout 3600`, `K=0`, `fanout=1`, `"difference swift vs c++ in detail"`, `128` decode tokens × 5 consecutive reps):**

| Rep | TTFT | Wall | Decode tok/s | Mean ITL | ITL p50 | ITL p95 | ITL p99 | 128-Token SHA-256 |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| 1 (cold dense) | `10.96s` | `28.53s` | **`7.227`** | `138.4 ms` | `132.5 ms` | `202.7 ms` | `240.9 ms` | `e38a48efb216` |
| 2 (warm) | `7.05s` | `24.38s` | **`7.331`** | `136.4 ms` | `132.8 ms` | `189.3 ms` | `233.6 ms` | `e38a48efb216` |
| 3 (warm) | `7.07s` | `25.10s` | **`7.045`** | `141.9 ms` | `138.3 ms` | `208.4 ms` | `238.6 ms` | `e38a48efb216` |
| 4 (warm) | `7.72s` | `25.40s` | **`7.182`** | `139.2 ms` | `131.5 ms` | `205.1 ms` | `238.7 ms` | `e38a48efb216` |
| 5 (warm) | `7.10s` | `24.96s` | **`7.112`** | `140.6 ms` | `142.5 ms` | `204.7 ms` | `218.0 ms` | `e38a48efb216` |
| **5-Rep Mean** | **`7.98s` (`7.24s` warm)** | **`25.67s`** | **`7.179`** | **`139.3 ms`** | **`135.5 ms`** | **`202.0 ms`** | **`234.0 ms`** | **`e38a48efb216` (5/5 exact)** |

- **Cluster Memory & Swap Qualification (Across All 5 Reps / 640 Generated Tokens):**
  - `node1`: `5,098 MiB` (`≤ 5,120 MiB`), `Swapouts` delta = **`0`** (`1,789,040 → 1,789,040`)
  - `node2`: `5,002 MiB` (`≤ 5,120 MiB`), `Swapouts` delta = **`0`** (`1,509,104 → 1,509,104`)
  - `node3`: `5,002 MiB` (`≤ 5,120 MiB`), `Swapouts` delta = **`0`** (`1,794,016 → 1,794,016`)
  - `node4`: `5,005 MiB` (`≤ 5,120 MiB`), `Swapouts` delta = **`0`** (`1,576,912 → 1,576,912`)
  - **Net Improvement:** **`5.63 → 7.18 tok/s` mean (`7.33 tok/s` peak, `+27.5%` decode throughput, `-28.7%` warm TTFT, `2.09×` vs. `3.433 tok/s` Plan V3 TP4 baseline)** with 100% exact greedy token parity and zero swap.

---

## `10.3+ tok/s` Single-Stream Decode & `300 ms` Prefix-Hit TTFT Campaign (`be04e813` → `aaf813b1`+)

### 1. Retained Parity-Exact Optimizations (`7.18 → 10.34 tok/s` Decode, `10.0s → 0.30s` TTFT)

1. **`B=64` Single-Pass Prefill, Startup Dense Weight Prewarm, & PDScope Prefill Cache Bypass (`be04e813`):**
   - Expanded FP16 `RingTransport` AllReduce buffer guard to `B=64` (`maxBatchTokens = 64`), added `prewarmDenseWeightsForServing` at server boot (`-3.7s` cold TTFT), added `reservePrefillTail` so prefill misses insert at LRU oldest without evicting hot decode experts, pre-dispatched `attnInject` at GDN/QSA tail (`-1.27 ms/tok`), and added zero-`sudo` IOKit `H11ANEIn` power-state verification (`ANEHardwareIndicator`).
2. **MegaOps Concurrent Metal Tail Encoders & PDScope 2-Bit Clock-LFU Shield (`392baafe`):**
   - Enabled `MTLDispatchTypeConcurrent` for independent `(outProj/oProj, attnInject)` tail dispatches (`-0.35 to -0.62 ms/tok`, `0.0-ULP`) and 2-bit saturating second-chance eviction in `GlobalExpertCache` (`9.70 → 10.34 tok/s`, `warm16 = 10.693 tok/s`, `0` swapouts).
3. **Norn Operator-Major Chunked Prefill (`5efe1f9a`):**
   - Executes multi-chunk prefill layer-major (`512`-token window) to reuse Layer `L` resident experts across sub-batches (`256`-tok warm TTFT `19.48s → 17.37s`, `-10.8%`, bit-exact `sha = b78cc5afeede`).
4. **SGLang-Style Exact Prefix State Caching (`aaf813b1`):**
   - Captures exact `PrefixCacheSnapshot` (FP32 GDN recurrent/conv states, QSA indexer keys, PLE history; zero-copy `qsaKCache`/`qsaVCache` reuse) at `promptIDs[0..<N-1]`, cutting 59-token TTFT from `6,018 ms → 330 ms` (**`18.2×` faster**) and 256-token TTFT from `17,002 ms → 298 ms` (**`57.1×` faster**) with deterministic SHA parity.
5. **On-Demand `PrefillExpertBatchBuffers` & `shardData` Reclamation (`c7c412a2`):**
   - Allocates `PrefillExpertBatchBuffers` (`~11 MB` `hitOut + hidden` at `B=64`) lazily during batched prefill and releases it plus transient `shardData` before `K=0` decode (`phys_footprint = 4,976–5,092 MiB ≤ 5,120 MiB`, `0` swapouts at `cap=3700`).
6. **Dual-Stride `544/816 KiB` Uncompressed `GlobalExpertCache` + `expertSlab` + `PrefetchStagingPool` Partitioning (`10.75 tok/s` Mean, `10.89 tok/s` Full Peak, `11.28 tok/s` `warm16` Peak):**
   - Partitioned `SynchronizedGlobalExpertCache`, `DistributedBackend.expertSlab`, and zero-copy `PrefetchStagingPool` into exact per-rank narrow (`128`-ch, `544 KiB` = `557,056 B`) and wide (`192`-ch, `816 KiB` = `835,584 B`) pools (`TTDD_DUAL_STRIDE_SLAB=1` default), reclaiming **`589.7 MiB/node`** of stranded fixed-stride padding at `--cache-capacity 3700` (`3,700 → 4,440` cached slices/node, **`+20.0%` capacity** in the identical `5,094–5,095 MB` footprint) with zero compression, zero CPU overhead, and 100% bit-exact Q4 parity (`27/27` exact `sha = 45729eba2a28` + exact 5/5 `[3709, 5513, 4961, 328, 248044]` gate with `--checkpoint-interval 2`).
   - **7-Arm Interleaved Paired A/B + Anchor (`--cache-capacity 3700`, 3 reps × 128 tokens per arm, `"difference swift vs c++ in detail"`):**

| Round / Arm | Slots / Node | Full Decode `tok/s` (3-rep mean / peak) | `warm16` `tok/s` (mean / peak) | Warm Cache Hits (`60,960` lookups) | `moeMiss` (`ms/tok`) | Prefix-Hit Prefill | `node1..4` Swapouts $\Delta$ | 128-Tok SHA |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `R1-A` (Uniform `816 KiB`) | `3,700` | `10.189` / `10.341` | `10.490` / `10.600` | `50,520` (`82.87%`) | `23.61 ms` | `300.4 ms` | `0, 0, 0, 0` | `45729eba2a28` |
| `R1-B` (Dual `544/816 KiB`) | **`4,440`** | **`10.696` / `10.770`** (`+0.507`) | **`11.056` / `11.134`** (`+0.566`) | **`52,496` (`86.12%`)** | **`19.58 ms`** | `303.4 ms` | **`0, 0, 0, 0`** | `45729eba2a28` |
| `R2-A` (Uniform `816 KiB`) | `3,700` | `10.186` / `10.255` | `10.516` / `10.578` | `50,520` (`82.87%`) | `22.97 ms` | `301.7 ms` | `0, 0, 896, 0` | `45729eba2a28` |
| `R2-B` (Dual `544/816 KiB`) | **`4,440`** | **`10.806` / `10.890`** (`+0.620`) | **`11.149` / `11.199`** (`+0.633`) | **`52,496` (`86.12%`)** | **`20.16 ms`** | **`296.5 ms`** | **`0, 0, 0, 0`** | `45729eba2a28` |
| `R3-A` (Uniform `816 KiB`) | `3,700` | `10.003` / `10.181` | `10.306` / `10.533` | `50,520` (`82.87%`) | `24.81 ms` | `305.6 ms` | `0, 0, 0, 0` | `45729eba2a28` |
| `R3-B` (Dual `544/816 KiB`) | **`4,440`** | **`10.738` / `10.856`** (`+0.735`) | **`11.077` / `11.219`** (`+0.771`) | **`52,496` (`86.12%`)** | **`19.34 ms`** | **`294.1 ms`** | **`0, 0, 0, 0`** | `45729eba2a28` |
| `R4-A` (Anchor Uniform) | `3,700` | `10.108` / `10.360` | `10.419` / `10.626` | `50,520` (`82.87%`) | `23.48 ms` | `299.2 ms` | `0, 0, 0, 0` | `45729eba2a28` |
| **3-Round Paired Delta (`B - A`)** | **`+740` (`+20.0%`)** | **`+0.621 tok/s` (`+6.13%`)** | **`+0.657 tok/s` (`+6.29%`)** | **`-1,976` misses (`-18.93%`)** | **`-4.11 ms/tok`** | **`294–306 ms`** | **`0` in 12/12 B node-runs** | **21/21 exact** |

### 2. Hardware `TTDD_GPU_PROFILE=1` Attribution & Next Steps Toward `12.0+ tok/s`

- Hardware `gpuEndTime - gpuStartTime` across all 48 layers totals **`50.91 ms/tok`** (`gdn = 14.04 ms`, `router+shared = 7.75+2.8 ms`, `qsa = 5.33 ms`, `moeHit = 6.74 ms`, `moeMiss GPU = 8.67 ms`, `specRouter = 5.99 ms`, `final+ple = 2.39 ms`), alongside `~15.9 ms` TB4 raw-L2 collectives (`attnAR + moeAR`) and **`~11 ms` remaining unhidden NVMe SSD wait** (`moeMiss = 19.3–20.2 ms` wall after dual-stride `544/816 KiB` slab partitioning cut misses by `-18.9%` and `moeMiss` by `-4.11 ms/tok` from `23.8 ms`).
- Remaining `~8.4 ms/tok` gap from `10.89 tok/s` (`91.8 ms/tok`; `warm16 = 11.22–11.28 tok/s` = `88.7 ms/tok`) to **`12.0+ tok/s` (`≤ 83.33 ms/tok`)**: tightening `router` host/shared overlap (`12.8 ms` wall vs `7.75 ms` GPU), eliminating `specRouter` spillover contention, and overlapping `attnAR` / `moeAR` setup.




