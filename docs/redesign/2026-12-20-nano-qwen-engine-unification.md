# Mistral 5 Nano on Qwen's TTDD Engine Spine — Zero-Swap & High-Throughput Architecture (2026-12-20)

Status: **implemented, physically qualified, and deployed across `node1`–`node4`** (`ttdd` SHA-256 `dce6f5678b060ccc794d51821d8a261f64b9ca47c01494d3f8f6001cc76001b6`, `ttdd-monitor` `v67` SHA-256 `a46a594055398e139a30a58b435831a8d8f3d7e18edb2a922a0d8054420d1a23`). Replaces the standalone swapping Nano runtime (`Mistral5NanoExpertRecordCache`, per-request dual `Mistral5NanoBatch64Model` + `Mistral5NanoModel` instantiation, heap `[Float]`/`Data` round-trips, and 153 `device.makeBuffer` call sites) with one unified persistent backend (`NanoDistributedBackend`) mounted directly onto Qwen 3.8 Flash Next's proven zero-swap `Runtime` infrastructure.

---

## 1. Root-Cause Findings from Source Audit

1. **IOGPU Residency Cliff & `MTLBuffer` Region Churn:** On 8 GB M2 nodes (`node1` additionally carries GUI + Tekken BPE tokenizer + HTTP server), macOS `IOGPU` and VM compressor page out aggressively when `MTLDevice.currentAllocatedSize` + anonymous heap exceeds the 8 GB physical budget. The legacy Nano runtime loaded/mapped the full 3.60 GiB `trunk.bin` (including 384 MiB `tok_embeddings.weight` and unused vision/MTP tensors) plus duplicated `MTLBuffer` weight caches across 40 block executors and per-call scratch buffers (peaking at 5.7 GB `IOAccelerator` across 255,675 regions and up to 8.7 GB swap).
2. **Per-Request Model Lifecycle Churn:** `Mistral5NanoServeCommand.generateSingleBatched` constructed a new `Mistral5NanoBatch64Model` on every HTTP request, exported all 40 blocks' GDP/KV/indexer states into heap `Data` arrays, destroyed the prefill model, constructed a fresh `Mistral5NanoModel`, and re-imported state.
3. **Heap `Data` Expert Cache & 1-Slot Decode Fallback:** Nano read `816 KiB` MXFP4 expert records into heap `Data` buffers and `memcpy`'d all 10 records (`228 MiB/token`) on the CPU into temporary `MTLBuffer` slots. Shrinking decode cache to 1 slot/block (`~0.4%` hit rate) to avoid heap swap forced ~99.5% cold SSD misses every token.
4. **CPU ↔ GPU Ping-Pong:** Legacy operators converted GPU buffers back and forth to Swift `[Float]` / `Data` arrays with ~200+ synchronous command-buffer waits per token.
5. **Unbounded Heap KV Storage:** `Mistral5NanoSparseMQADCP` kept an unconditional in-memory `replicatedAttention` KV cache and `Mistral5NanoServeCommand` passed `kvCacheDirectory: nil`, holding local + replicated KV rows in heap `Data()`.

---

## 2. Deployed Unified Memory Budget (8 GB Mac mini M2 — 0 Swapouts Across All 4 Nodes)

| Component (Per Node) | Backing | Size | Budget Rule |
|---|---|---:|---|
| **Packed Resident Text Trunk (`NanoTrunkSlab`)** | Single `.storageModeShared` `MTLBuffer` loaded once via `F_NOCACHE` `pread` (40 blocks + `output.weight` + final readout/norm; excludes `tok_embeddings`, `vision_*`, `mtp_*`) | **2,292.5 MiB** | Zero duplicate copies, zero `trunk.bin` UBC page cache |
| **`tok_embeddings.weight`** (`65,536 × 3072` BF16/rank) | `F_NOCACHE` `pread` + 1,024-entry RAM row cache (`NanoEmbeddingStreamer`) | **6.0 MiB** | Saves 378 MiB/node vs resident embedding table |
| **Persistent Session State + Batch Scratch Arena (`NanoSessionState`)** | Preallocated `MTLBuffer`s (32 GDP conv/recurrent states, wide-residual streams, fused GEMV/GEMM, speculative router probe, 2-wave MoE descriptors, and prefill scratch up to `B = 256` chunk) | **102.4 MiB** | **0 bytes** of `device.makeBuffer` after `init` (verified by unit test) |
| **Sparse MQA Indexer + Hot-Row DCP KV Ring (`NanoSparseKVStore`)** | Demand-grown GPU BF16 indexer keys + `F_NOCACHE` `pread`/`pwrite` SSD DCP KV files (`2.3 MiB/block/rank` at 11.5K) + `32 MiB` (`4,096` rows/block) GPU hot-row ring + `16 MiB` `<= 2,048` replicated KV | **64.0 MiB** | Bounded RAM up to 256K context |
| **L1 Expert Slab (`expertSlab`)** (`1,536 + 32` default in `serve`; `1,728–1,984` configurable via `TTDD_NANO_L1_SLOTS`) | Single `.storageModeShared` `MTLBuffer` managed by Qwen's `SynchronizedGlobalExpertCache` + `PrefetchStagingPool` | **1,248.0 MiB** (`1,536` slots) | Direct `F_NOCACHE` `NVMeSliceReader` DMA into slab offsets |
| **Total `MTLDevice.currentAllocatedSize` (`IOGPU`)** | Strictly below M2's `4,342 MiB` `IOGPU` cliff and `node1`'s GUI + Tekken tokenizer margin | **3,642.9 MiB** (`serve` default) / **3,796.9 MiB** (`L1=1,728 + L2=128`) | **0 `vm_stat` Swapouts** during persistent HTTP serving and 11,497-token prefill+decode |
| **Optional L2 Expert Victim Cache (`TTDD_NANO_L2_SLOTS`)** | Qwen's `POSIXExpertVictimCache` (anonymous `mmap` outside `IOGPU`; default `0` in persistent `serve` so `node1` has 0 compressor pressure; `128–512` optional) | **0–408 MiB** | Symmetric across all 4 ranks to preserve lockstep expert residency |

---

## 3. Unified Engine Optimizations Implemented (`Sources/Mistral5Nano/Nano*`)

1. **Qwen Residency Stack Integration ([NanoExpertResidency.swift](../../Sources/Mistral5Nano/NanoExpertResidency.swift)):**
   - `SynchronizedGlobalExpertCache` (O(1) LRU + 2-bit Clock-LFU shield, non-polluting `reservePrefillTail` during batch prefill), `POSIXExpertVictimCache` (`mmap` L2), `PrefetchStagingPool` (32 zero-copy swap slots), and `NVMeSliceReader` (6 `F_NOCACHE` workers with `.userInitiated` P-core prefetch QoS).
2. **Cross-Block Fused Command Buffers & Pre-Attention Shortcut MoE Overlap ([NanoDistributedBackend.swift](../../Sources/Mistral5Nano/NanoDistributedBackend.swift)):**
   - Fuses block `b-1`'s FFN tail (`latentNorm + up + addShared + wideWrite`) with block `b`'s `attentionWide.read` + `shortcutWide.read` + `[down | gate]` (`1,280 × 3072` BF16) GEMV into one opening CB, launching `NVMeSliceReader` demand reads **before** GDP / Sparse MQA attention and the attention ring all-reduce.
   - Combines `[768 routed latent | 3,072 shared expert]` into a single `3,840`-float in-place ring all-reduce (`allReduceInPlace`), cutting MoE FFN ring collectives in half.
   - Eliminated per-token `1.05 MiB` `allGatherLogits` in both greedy (`8 B` `fastRingArgmax`) and default `min_p = 0.005, T = 1.0` serving (`2 KiB` bit-exact `fastRingMinPSample`).
3. **Cross-Layer Speculative Router Lookahead (`specRouter`, default ON) + Readiness-Driven 2-Wave MXFP4 ([NanoDistributedBackend.swift](../../Sources/Mistral5Nano/NanoDistributedBackend.swift), [NanoMetalPipelines.swift](../../Sources/Mistral5Nano/NanoMetalPipelines.swift)):**
   - Exploits Nano's pre-attention shortcut MoE architecture: right after block `b`'s attention update (`encodeWideWrite`), probes the next MoE block's `shortcutWide` + `512 × 3072` `gate.weight` (`3.0 MiB` BF16, `~22 µs` GPU time) inside `hitCB` / `sharedCB` (and at dense Block 2 ahead of first MoE Block 4), cutting NVMe demand misses by **60.8%** (`7,868 → 3,085` misses over 128 tokens, **91.3% expert hit rate**).
   - On any remaining demand miss, Wave 1 (`sharedCB`) immediately executes `nano_mxfp4_slab_w1` for all already-resident `readyW1Descriptors` (`hidden[d.hiddenSlot * 1024 + localRow]`) and harvests next-block `specRouter` prefetches *while* `NVMeSliceReader` finishes the 1–2 missing slices, after which Wave 2 (`routedCB`) computes only `pendingW1Descriptors` + canonical `0..<10` `nano_mxfp4_slab_w2_reduce` (`0.0` ULP difference).
4. **High-Throughput `B = 256` Chunked Prefill + Default-On Prefix Cache:**
   - Launches next-block `beginPrefillUnionLoad` asynchronously *before* GDP / Sparse MQA attention GEMMs, executes 4-token-tiled `nano_mxfp4_prefill_w1` + canonical `nano_mxfp4_prefill_w2_accum`, batches all `N` DCP sparse candidate + partial LSE ring gathers into 2 `allGatherRaw` calls per sparse layer (replacing `2N` ring calls and Swift `Dictionary` allocations), and snapshots GDP + append-only KV cursors (`~3.4 MiB`) for `< 1 s` multi-turn prefix-cache hits (`TTDD_PREFIX_CACHE != "0"`).

---

## 4. Physical Verification & Performance Ledger (`node1`–`node4`)

### 4.1 Unit & 40-Block Reference Parity (`node1`, Release `-O`)
- `NanoDistributedBackendTests` (`5/5` passed, `0` failures in `8.68 s`):
  - `testRealPackageNanoBackendMatchesReferenceAndAllocatesZeroBuffersAfterInit`: **`maxTok0Diff == 0.0`** across all 40 real blocks vs legacy reference, **`maxChunkVsSingle == 0.0`** (chunked BF16 GEMM + 4-token-tiled MXFP4 prefill vs single-token GEMV), **`maxPrefixDiff == 0.0`** (prefix-cache restore vs cold prefill), **`0` bytes** post-init `MTLBuffer` allocation.
  - `testSlabIndexedMXFP4KernelMatchesReferenceExpertKernel`: **`maxDiff == 0.0`** (both single-wave and 2-wave odd/even split execution).
  - `testDistributedMinPLocalFilterMatchesFullVocabMinPSampler`: **200/200 seeds bit-identical** to full-vocab `Mistral5NanoSampler.sample`.

### 4.2 Exact 11,497-Token Owner Fixture (`mistral-owner-prompt-11497.json`, SHA-256 `5c362c4f...f7b3`)
- **Prefill (11,497 tokens, 4-node TP4 raw-L2 ring):** **`475.76 s` (`24.17 tok/s`)** — **4.17× faster** than the legacy zero-swap baseline (`~5.8 tok/s`) and **2.03× faster** than the legacy swapping run (`11.9 tok/s`).
- **Post-11.5K Decode (64 greedy tokens):** **`12.79 s` (`5.00 tok/s`)**, exact 64-token greedy sequence `[34, 1073, 2731, 14852, 1376, 3236, 15804, 1418, 186955, 80276, ...]` across all 4 ranks.
- **Memory & Swap Gate (`vm.swapusage` & `vm_stat Swapouts` before → after):**
  - `node1`: `513.00M → 489.00M` (`-24.00 MiB`), **`Swapouts: 5,844,341 → 5,844,341` (`0` new swapouts)**, `maxResidentBytes = 1,865.0 MiB`, `IOGPU = 3,796.9 MiB`.
  - `node2`: `54.75M → 54.75M` (`0.00 MB`), **`Swapouts: 2,036,733 → 2,036,733` (`0` new swapouts)**.
  - `node3`: `51.19M → 51.19M` (`0.00 MB`), **`Swapouts: 2,006,315 → 2,006,315` (`0` new swapouts)**.
  - `node4`: `71.69M → 71.69M` (`0.00 MB`), **`Swapouts: 2,243,574 → 2,243,574` (`0` new swapouts)**.

### 4.3 Short-Context Canonical Prompt (`"difference swift vs c++ in detail in 10 chapters"`, 26 prompt + 128 greedy decode tokens)
- **Exact 128-token greedy parity:** `[34, 1073, 2731, 14852, 1376, 3236, 1058, 1418, 186955, 80276, ...]` identical across `TTDD_NANO_SPEC_ROUTER=1` and `0` and across all cache sizes.
- **Paired `specRouter` A/B (`128` tokens):** Demand NVMe misses dropped **60.8%** (`7,868 → 3,085`, hit rate `78.1% → 91.3%`); with P-core `.userInitiated` prefetch QoS, single-stream TP4 decode reached **`5.88–5.97 tok/s`** (`167.6 ms/tok` at `L1=1,856 + L2=512`) and **`4.87–5.00 tok/s`** at the strict zero-swapout `node1` budgets (`L1=1,728 + L2=128` / `L1=1,536 + L2=0`).
- **Live Persistent HTTP Serving (`ttdd serve --engine mistral`, port `8089`) & `ttdd-monitor v67`:**
  - Verified live via `com.pummelchen.tinytitan-watchdog` (`http://100.121.201.101:8089/v1/chat/completions`): cold 128-token request (`cache_write_tokens = 25`) + warm prefix-cache hit (`cached_tokens = 25`, `cache_write_tokens = 0`) completed with **`0` new `Swapouts` on all 4 nodes** (`node1`: `5,893,461 → 5,893,461`; `node2`–`node4` unchanged).
  - `ttdd-monitor v67` renders `SERVING Mistral 5 Nano` only when the server process is live, scopes `TOKENS (1 Month)` (`Total`, `Cache Hit %`, `Input`, `Output`, `Cache Read`, `Cache Write`) to the active served LLM, and displays a single **`Cost USD`** line that automatically switches pricing internally between Qwen 3.8 Flash Next and Mistral 5 Nano.
