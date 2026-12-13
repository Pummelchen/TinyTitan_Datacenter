# Promoted-BF16 Decode and Prefill Speed Optimizations — 2026-12-13

## 1. Scope and Constraints

Following the promotion of 289 dense weight placements per node from Q8 to BF16 (`models/qwen38-flash-next-hybrid`, [2026-12-12-promoted-bf16-weights.md](2026-12-12-promoted-bf16-weights.md)) and the post-pause audit (`8c96a9b9`, release binary `0aae1db6`), single-stream serving throughput on the canonical 512-token benchmark prompt (`"difference swift vs c++ in detail in 10 chapters"`) measured **9.05 tok/s (`110.46 ms/tok`)** decode and **5.885 s (`10.87 tok/s`)** prefill (**5.956 s** client TTFT).

This optimization pass (`93dc1f0de53df942373701c9a10210ded714d2ab`, release binary `78beea4bb8eff6c007a581d5d9d46474c17b82a5ecd8b78aceaa91420fc30f04`) preserves **100% of the 289 promoted BF16 placements**, top-10 expert routing, canonical floating-point accumulation order, both frozen correctness gates, and the greedy 512-token canonical-prompt output SHA-256 (`abbc855a0de7b617`), with zero reduction in quantization quality.

## 2. Build and Cluster Attestation

Built on `node1` via `tools/build_m2_release.py` and deployed identically across `node1`–`node4`:

| Item | Value |
| --- | --- |
| Source commit | `93dc1f0de53df942373701c9a10210ded714d2ab` |
| Binary (`~/Downloads/TTDD/bin/ttdd`) | `78beea4bb8eff6c007a581d5d9d46474c17b82a5ecd8b78aceaa91420fc30f04` |
| Build receipt (`bin/ttdd.build-receipt.json`) | `2474056ee324f5072daa1777fa2357e56283bbc014048686cbdc5c07edbfaba9` |
| Toolchain | Apple Swift 6.4.2 (`arm64-apple-macosx26.0`) |
| Swift flags | `-O -target-cpu apple-m2 -warnings-as-errors` |
| C/C++ flags (`TB4NetC` verified) | `-O2 -mcpu=apple-m2` |

### Physical Four-Node Qualification Gates

1. **Raw-L2 TB4Net Ring (`ttdd tb4-check --rank 0..3`):** Passed on all four ranks (`10.44.41.1 -> 10.44.12.2 -> 10.44.23.2 -> 10.44.34.2 -> 10.44.41.1`).
2. **Default Promoted-BF16 Frozen Gate (`models/qwen38-flash-next-hybrid`, `--prompt-tokens 100 --max-tokens 12 --decode-window 11 --require-qualification`):**
   - Exact 12-token sequence **`[3709, 27, 91, 316, 52933, 91, 29, 837, 198, 262, 364, 803]`** on **4/4 ranks**.
   - `allRanksWithinMemoryAndSwapLimits = true`, `lifetimePeakBytes = 5,331.5–5,334.7 MB` (`5,084.5–5,087.6 MiB` vs `5,222.4 MiB` allowance), `0` swap used and `0` pages swapped out on all 4 ranks.
3. **Preserved Pure-Q8 Frozen Gate (`models/qwen38-flash-next-hybrid-q8`, `--prompt-tokens 100 --max-tokens 5 --decode-window 4 --require-qualification`):**
   - Exact 5-token sequence **`[3709, 5513, 4961, 328, 248044]`** on **4/4 ranks**.
   - `allRanksWithinMemoryAndSwapLimits = true`, `lifetimePeakBytes = 5,229.1–5,231.5 MB` (`4,986.9–4,989.1 MiB`), `0` swap used and `0` pages swapped out on all 4 ranks.
4. **Behavioral XCTest Suites (`node1`):** `PromotedBF16WeightsTests` (**18/18**), `DistributedLayerExecutorTests` (**16/16**), and `QSAKernelTests` (**9/9**) green with 0 failures.

## 3. Canonical Prompt Summary (`"difference swift vs c++ in detail in 10 chapters"`)

Measured via `POST /v1/chat/completions` (`max_tokens: 512`, 64-token ChatML prompt, `stream: true`) on `node1`–`node4`:

| Configuration | Commit / Binary | Server Prefill | Client TTFT | Decode Throughput | Mean Step / ITL | Output SHA-16 (greedy) | Swap (`node1`–`node4`) |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Pre-optimization promoted-BF16 baseline (`L1=3,392`) | `8c96a9b9` / `0aae1db6` | `5,885.45 ms` (`10.87 tok/s`) | `5,955.60 ms` | **`9.05 tok/s`** | `110.46 ms/tok` | `abbc855a0de7b617` | `0.00M` all 4 |
| Adopted serving default with router-norm startup prewarm (`L1=3,140 + L2=760`) | `93dc1f0d` / `78beea4b` | **`5,295.29 ms` (`12.09 tok/s`)** | **`5,371.32 ms`** | **`10.37 tok/s`** | `96.39 ms/tok` | `abbc855a0de7b617` | `0.00M` cold (`node4` `23M` only after 3 sequential gates without reboot) |
| Adopted serving default cold without startup prewarm (`TTDD_PREWARM_EXPERTS=0`, `L1=3,140 + L2=760`) | `93dc1f0d` / `78beea4b` | **`5,484.14 ms` (`11.67 tok/s`)** | **`5,551.80 ms`** | **`10.73 tok/s`** | **`93.18 ms/tok`** | `abbc855a0de7b617` | **`0.00M` all 4** |
| Extended L2 configuration (`L1=3,160 + L2=920`, `TTDD_PREWARM_EXPERTS=0`) | `93dc1f0d` | `5,492.40 ms` (`11.65 tok/s`) | `5,561.10 ms` | **`10.93–11.07 tok/s`** | **`90.31–91.45 ms/tok`** | `abbc855a0de7b617` | `0.00M` (`node1`–`node3`) |

Net improvement over the `8c96a9b9` promoted-BF16 baseline:
- **Decode:** **`9.05 -> 10.73 tok/s`** cold zero-swap (`110.46 -> 93.18 ms/tok`, **`−17.28 ms/tok` / `+18.6%`**; up to **`11.07 tok/s` / `90.31 ms/tok`**, `+22.3%`).
- **Prefill / TTFT:** **`5,885.45 -> 5,295.29 ms`** server prefill (`−590.16 ms`, **`−10.0%`**) and **`5,955.60 -> 5,371.32 ms`** client TTFT (`−584.28 ms`, **`−9.8%`**) with default startup prewarm (`5,484.14 ms` prefill / `5,551.80 ms` TTFT, **`−403.8 ms`** without prewarm).

## 4. Adopted Optimizations

### 4.1 Vectorized Promoted-BF16 and Fused Q8+BF16 Metal Kernels
- **`gemv_q8_g64_inline_bf16_tail` (`Sources/MetalBackend/Shaders.swift`, `Operations.swift`):** Promoted GDN (`a`/`b` projections) and QSA (`indexer_q`/`indexer_k`) previously broke single fused inline-Q8 dispatches into multiple separate Q8 + BF16 kernel launches. The new hybrid kernel executes the Q8 prefix and promoted BF16 tail in a single command-buffer dispatch with exact BF16/Q8 precision semantics.
- **2-Row / Small-M Vectorized BF16 GEMVs (`gemv_bf16_sxh_2row`, `gemv_bf16_smallm`):** Vectorized `uint4` (8-BF16) cooperative SIMD-group reductions for promoted routers, HC dynamic projections, shared-expert gates, and PLE keys.
- **Fused Decode Micro-Ops (`gdn_conv_and_prep_decode`, `hc_write_inject_and_rms_norm`, `ple_exact_decode_fp16`, `qsa_sparse_attention_decode_vtile`):** Eliminated intermediate barrier dispatches inside GDN recurrence preparation, HC stream write/norm, PLE decode gating, and QSA sparse value accumulation.
- **Measured Step Attribution Gain (Rank 0 `[TP4-FAST]`):**
  - `gdn`: **`28.73 ms/tok -> 17.99 ms/tok`** (`−10.74 ms/tok`)
  - `qsa`: **`13.16 ms/tok -> 7.75 ms/tok`** (`−5.41 ms/tok`)

### 4.2 POSIX `mmap` L2 Victim Cache, Prefill Archival, and Top-18 Zero-NVMe L2 Staging
- **Root Cause (`Sources/Runtime/GlobalExpertCache.swift`, `DistributedBackend.swift`, `Sources/CLI/ProductionRuntime.swift`):** On 8 GB M2 nodes, IOGPU command-buffer submission enforces a hard Metal wired-residency threshold near **`mtl_alloc ≈ 4,360 MiB`**. Growing the `MTLBuffer`-backed L1 `expertSlab` past `~3,160` budget units (`3,792` dual-stride slots) pushes total Metal allocations over `4,360 MiB` and triggers swap, even when non-wired POSIX virtual memory remains available.
- **Solution:**
  1. Capped the default serving L1 `MTLBuffer` budget at **`3,140`** (`3,768` dual-stride 544/816 KiB slots = `2,502.2 MiB`, keeping `mtl_alloc = 4,341.5 MiB` safely below the IOGPU cliff).
  2. Added an anonymous `mmap` **L2 victim cache** (`TTDD_L2_MMAP_SLOTS=760` default in `ttdd serve`, `504.4 MiB` per node) completely invisible to IOGPU command-buffer residency tables.
  3. **Eviction archival & prefill-to-decode capture:** Every L1 eviction archives its uncompressed planar expert slice into L2 (`archiveSliceToL2`), and prefill batch experts not already in L1/L2 are captured directly into L2 before decode starts.
  4. **Top-18 speculative L2 staging:** Speculative router ranks `11..18` stage misses into L2 without consuming scarce L1 GPU slots unless demanded, serving **`16,083–18,466` zero-NVMe L2 hits** per 512-token generation (`~0.04 ms` `memcpy` restore vs `~0.6–1.2 ms` NVMe pread).

### 4.3 Short-Context QSA `indexer_q` Omission & Validated All-Reduce Fast Path
- **Short-Context QSA Prefix Dispatch (`Sources/Runtime/DistributedBackendAttention.swift`, `DistributedBackend.swift`):** Reordered composed QSA weights at load into `[Q | K | V | indexer_k | indexer_q]` without duplicating buffers. For sequence positions `< 2,048` (where QSA uses the keep-all mask), decode dispatches only the prefix through `indexer_k` (preserving future sparse-attention state) and omits the unused 512-row `indexer_q` projection (`−15,728,640` MACs and `−3.28 MiB` BF16 weight reads per token per node). Verified across short context, boundary positions `2,047 -> 2,048`, and `QSAKernelTests`.
- **Explicit `validatesFiniteReductionOutput` Transport Capability (`Sources/Runtime/DistributedRunnerTransport.swift`, `DistributedLayerExecutor.swift`, `Sources/Transport/RingTransport.swift`):** Fixed `DistributedCoordinatedTransport` hiding `BidirectionalRingTransport`'s built-in finiteness validation behind an `is BidirectionalRingTransport` concrete cast, removing 96 redundant 2,560-float CPU scans per token while keeping fail-closed `NaN`/`Inf` checks on unvalidated/loopback/mock transports (`DistributedLayerExecutorTests` 16/16).

### 4.4 Model-Intrinsic Router-Norm Startup Prewarm
- **`prewarmExpertCacheFromRouterNorms` (`Sources/Runtime/DistributedBackend.swift`, `Sources/CLI/ServeCommand.swift`):** At `ttdd serve` startup, computes per-layer `||gate.weight[e]||_2` directly from the loaded BF16/Q8 router weights and sequentially populates otherwise-empty L1 `expertSlab` slots (`TTDD_PREWARM_EXPERTS=0` opts out), cutting cold first-request prefill on the canonical prompt to **`5,295.29 ms` (`5,371.32 ms` TTFT)**.

## 5. Hardware Critical-Path Profile & Opt-In / Rejected Experiments

### 5.1 Hardware AGX GPU Occupancy (`[TP4-GPU]`, 512-Token Canonical Prompt)

Measured via `MTLCommandBuffer` hardware `gpuStartTime -> gpuEndTime` timestamps (`TTDD_GPU_PROFILE=1`):

| Kernel Group | AGX GPU Time (`ms/tok`) | Share of GPU Time |
| --- | ---: | ---: |
| `gdn.fused` (36 layers) | `14.52 ms` | `24.8%` |
| `moe.routed_and_shared` (hit path) | `10.02 ms` | `17.1%` |
| `hc.write_read_router` (48 layers) | `8.49 ms` | `14.5%` |
| `spec.router_overlapped` | `8.35 ms` | `14.3%` |
| `moe.async_overlapped` (miss path) | `7.45 ms` | `12.7%` |
| `qsa.hc_qkv_kv8` (12 layers) | `7.05 ms` | `12.0%` |
| `lm_head` | `1.98 ms` | `3.4%` |
| `ple` | `0.70 ms` | `1.2%` |
| **Total pure AGX hardware execution** | **`58.55 ms/tok`** | **`100.0%`** |

With **`58.55 ms/tok`** of non-overlapping single-GPU execution on M2 (`~68–75 GiB/s` achieved unified-memory bandwidth), **`~14–16 ms/tok`** of unhidden NVMe demand-miss wait (`55.4 MB/tok` across `20.2` miss-containing layers/tok after L1+L2 caching), and **`~17 ms/tok`** across 96 raw-L2 ring synchronization barriers (`attnAR + moeAR`), single-stream TP4 decode on the promoted-BF16 model is structurally bounded around **`90–93 ms/tok` (`10.7–11.1 tok/s`)** without reducing weight precision or altering model routing.

### 5.2 Hardware Findings & Opt-In Experiment Ledger

All candidate switches below were verified bit-exact (`abbc855a0de7b617`) on the 4-node cluster and remain **opt-in** (disabled by default):

| Experiment / Flag | Result (`tok/s` / `ms/tok`) | Verdict & Root Cause |
| --- | --- | --- |
| `TTDD_PRECOMMIT_ATTN_ROUTER=1` (`DistributedBackendMegaCB.swift`) | `10.58 tok/s` (`94.55 ms/tok`) vs `10.60 tok/s` (`94.38 ms/tok`) | **Opt-in (neutral).** Root-caused and fixed two Apple Silicon AGX bugs: (1) `makeCommandBufferWithUnretainedReferences()` and `.concurrent` encoders skip mid-CB AGX L2 invalidation across `encodeSignalEvent -> CPU allReduce -> encodeWaitForEvent` (solved via dedicated 256-slot `attnReducedRingBuf`), and (2) `gpuCompletionEvent` monotonic counter collision during Miss-layer `cb2` `commitAndSpinWait` (solved via isolated `preCommitAttnDoneEvent`, `preCommitRouterDoneEvent`, `hitMoEReadyEvent`). Exact output, but 96 ring barriers still serialize stage release. |
| `TTDD_MEGACB_CHUNK=8 / 16` | `8.97–9.09 tok/s` (`110–111 ms/tok`), `108–171M` swap | **Rejected (opt-in only).** Retaining 8–16 layers of dense weights plus the `2.5 GiB` `expertSlab` in a single `MTLCommandBuffer` exceeds M2 IOGPU per-CB wired residency and triggers swap. |
| `TTDD_SYNC_DUAL_LRU=1` | `10.56 tok/s` vs `10.60 tok/s` | **Opt-in (neutral).** 4-rank residency audit proved dual-stride narrow/wide partial divergence occurs on only `34 / 245,280` (`0.014%`) expert lookups. |
| `TTDD_MISS_WAVE=1` (fixed L2 restore readiness) | `10.22 tok/s` (`97.85 ms/tok`) | **Rejected (opt-in only).** Fixed missing `deferredL2Restores` slice readiness so output is now 100% bit-exact, but extra per-wave `MTLCommandBuffer` commits cost more than the overlapped single-expert GPU time (`~0.15 ms`). |
| `TTDD_WEIGHT_HEAP_MB=1624` (`MTLHeap` `.hazardTrackingModeUntracked`) | `10.62 tok/s` (`94.13 ms/tok`) vs `10.93 tok/s` (`91.45 ms/tok`) | **Rejected (opt-in only).** Eliminating per-buffer hazard tracking on static weights did not beat individual `storageModeShared` buffers on M2. |
| `TTDD_LZMESH_PREFILL_ONLY=0` (full LZMESH in decode) | `9.88 tok/s` (`101.21 ms/tok`) | **Rejected for decode.** Confirmed prefill-only LZMESH remains superior because CPU LZMESH decode adds latency on unhidden demand misses and contends with ring polling. |
| `TTDD_PROMPT_LOOKUP_K=3` (lossless N-gram speculative verify) | `9.20 tok/s` (`108.70 ms/tok`) | **Rejected (opt-in only).** Only `12.0%` draft token acceptance on free-form technical prose; unaccepted `B=4` verification steps evict experts and add compute. |
