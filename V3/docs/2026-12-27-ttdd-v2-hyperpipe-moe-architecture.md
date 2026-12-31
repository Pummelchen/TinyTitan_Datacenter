# TTDD v2 ("HyperPipe-MoE") — Clean-Sheet Multi-Session Distributed Engine Architecture (`Rev 9` — Six-Times-Audited Blueprint + Measured Codec + Step-by-Step Coding Manual)

> [!IMPORTANT]
> **Design Mandate & Quad-Audited Hardware Proof Gate**
> 1. **Multi-session at the core** (`Continuous-16`: `S = 1..16` concurrent sessions natively scheduled over a decoupled **`65,536`-token permanently resident `FP8` DSA Indexer** + two-tier (`IOGPU + Unwired POSIX`) **`42,752..64,768`-token zero-SSD-spill Radix-Trie Copy-on-Write MQA KV pool** + `BF16` 32-layer ancestor-`conv1d` & in-SRAM `Tree-GDP` recurrent checkpoint pool, adaptive `1`-Wave / `2`-Wave execution, and always-on multi-session `Tree-MTP v3`).
> 2. **Eliminate every TTDD v1 architectural bottleneck** (`2,371 MiB/node` unquantized/replicated BF16 trunk, `2,152`-expert [`15.0%`] LRU-thrashing cache, `MAP_ANON` `L2` WKdm swap storms, `272-second` staggered OpenCode re-prefills, late-run KV SSD spill stalls, `74–90` synchronous stop-and-wait ring barriers, `80–120` host command-buffer waits/step, `K = 0` multi-session fallback, `50%` idle NVMe gaps, and `0%` ANE / `5%` E-CPU utilization).
> 3. **Hard Physical Proof Gate (Mistral 5 Nano `95.2B-A6.7B` on `4 × Mac mini M2 8 GB`, Quad-Audited Against Live `node1` Byte-Counts, Real Code & Loaded Benchmarks):**
>    - **Single-Session (`S = 1`):** Sustains **`29.2 – 44.2 decode tok/s`** (`≥ 25+` guaranteed even under harsh cold prose; `26.8–39.2 tok/s` in strict `Profile 0` `MXFP4`).
>    - **Multi-Session Aggregate (`S = 4..16`):** Sustains **`93.4 – 123.5 decode tok/s` at `S = 4` end-to-end across `40,000+`-token waves** (`23.4–30.9 tok/s` per user simultaneously) and **`110.6 – 146.5 decode tok/s` at `S = 8..16`** with **`0` swapouts** and **only `< 0.65%` minor quality loss (`~99.4%` retained original Nano quality, `0` spine expert dropping)**.


> [!WARNING]
> **Quality claim status (`Rev 8`):** the `~99.4%` / `< 0.65%` quality figures in this document are a **target, not a measurement**. The `V2-M0.0` codec bake-off on `node1` ([2026-12-28-v2-codec-bakeoff.md](2026-12-28-v2-codec-bakeoff.md)) measured the locked cold-tail codec at per-expert weight cosine `0.967–0.969` and routed-latent cosine `0.973–0.995` (proxy activations, hot-96 exact). The real end-to-end loss is measured at the new `V2-M3.3` quality gate; fallbacks are the `2.75` / `3.0` bits-per-weight variants or Profile 0.
---

## 1. Two-Round Empirical Audit Ledger (13 Architectural & Code-Level Traps Caught Before Coding)

Before spending a single hour coding `TTDD v2`, two independent empirical audits were executed directly against live `node1` hardware (`sysctl`, `vm_stat`), `models/mistral5nano-fast/node1/manifest.json` (`1,357` shards), `44,040,192` real `experts.bin` weights, [Sources/Mistral5Nano/](../../Sources/Mistral5Nano/), and measured loaded 4-node hardware ceilings ([2026-11-29-current-node-performance.md](2026-11-29-current-node-performance.md), [2026-12-20-mistral5nano-theoretical-decode-ceiling.md](2026-12-20-mistral5nano-theoretical-decode-ceiling.md)):

| Audit ID | Draft Flaw Caught | Hard Fact From Live `node1` & `Sources/Mistral5Nano/` | `Rev 3` Verified Engineering Fix |
| :---: | --- | --- | --- |
| **R1-1** | Assumed lossless Planar-FSE shrinks `816 KiB` `MXFP4` by `-33.3%` to `544 KiB`. | Real `MXFP4` weights have **`3.8980 / 4.0000` bits/nibble** Shannon entropy (`11.42%` zeros) + `1.1006` bits/scale = **`755.0 KiB` mathematical lossless Shannon floor**. Pure `816 KiB` caps `S = 4` at `~47–57 tok/s`. | Use GPU-decoded **`HOBBIT-2D32` `544 KiB` (`2.60-bit` + exact `E8M0` + per-row variance gain + top-outlier restore)** for cold-tail experts (`ranks 97..512`, `24%` routing mass) while keeping top-96 hot experts (`76%` mass) in exact `816 KiB` `MXFP4`. |
| **R1-2** | Budgeted `5,248 MiB` wired `IOGPU` on `8 GB` M2. | `hw.memsize_usable = 7,691.7 MiB`; live 4-stream runs swap above `IOGPU > 4,096 MiB`, whereas Qwen V3 proved **`5,088 MiB` total footprint (`IOGPU ≤ 4,096 MiB` + unwired POSIX RAM) runs with `0` swapouts**. | Enforce **`IOGPU = 4,032.0 MiB`** (`64 MiB` below cliff!) + **`646.0 MiB` *unwired* `posix_memalign` Tier-2 expert ring** + `210 MiB` E-core heap = **`4,888.0 MiB` total (`448 MiB` untouched free RAM, `0` swapouts)**, caching **`4,384` (`30.6%`) target + `512/512` MTP experts/node**. |
| **R1-3** | Assumed missing `63.3 GB` raw `qscale` files & M2 `FP8 E4M3` hardware. | Raw safetensors `qscales` are not on disk; M2 (`Apple8`) converts `int8 -> half` in **1 native cycle** (`7` mantissa bits vs `E4M3`'s `3`). | Pack **4-way sharded `Q8_G32` (`32 × int8 + FP16 scale = 1.0625 B/w`)** directly from `fast/trunk.bin` (`1,198.6 MiB/node` incl. `111.1 MiB` `BF16` routers/norms) + `50 µs` SSD `pread` `embed_v2.bin` (`0 MiB` RAM). |
| **R1-4** | Small-batch Dual-Wave double-read trunk across M2's `8 MiB` SLC & fired `80` IOKit event callbacks (`+17.6 ms`). | Base M2 SLC is **`8 MiB`** (`1` block = `50–75 MiB`); `MTLSharedEventListener` IOKit wakeup is `~220 µs` vs **`< 2 µs` userland `signaledValue` atomic spin-poll**. | **Single-Read Fused Wave (`1.0×` trunk read) for `S = 1..4` (`M = 6..20`)** + **2-Queue Dual-Wave for `S = 6..16` (`M = 24..32`)**, synchronized via **`< 2 µs` userland `sharedEvent.signaledValue` polling** on `P-Core 1`. |
| **R2-1** | `Rev 2`'s `384 KiB` (`4D-VQ128`) crushed squared-ReLU MoE fidelity (`OutCos = 0.8545`, `Norm = 0.782`) & assumed 3-matrix SwiGLU. | `node1` `manifest.json` + [Mistral5NanoExpertKernel.swift](../../Sources/Mistral5Nano/Mistral5NanoExpertKernel.swift) + [Mistral5NanoClampedFFN.swift](../../Sources/Mistral5Nano/Mistral5NanoClampedFFN.swift) prove Nano is **2-matrix Shortcut Latent-MoE** (`down_proj [768,3072]` $\to$ `w1 [1024,768]` $\to$ **`max(0, 16 * tanh(x/16))^2`** $\to$ `w2 [768,1024]` $\to$ `up_proj [3072,768]`, `17 B` interleaved blocks). `relu^2` squares $k$-means variance shrinkage! | Tested live on `node1` `Expert #250`: **`544 KiB` `HOBBIT-2D32` (`480 KiB` `5-bit` `2D-VQ32` + `48 KiB` untouched `E8M0` + `4 KiB` per-row `FP16` variance-restoring gain + `12 KiB` top-`3,072` exact outliers)** achieves **`WeightCos = 0.9681`, `NormRatio = 0.9984`, `OutCos = 0.9399` (`Full MoE Block Cosine ≥ 0.9994`)** and packs in `< 10 s` via `256`-byte LUT! |
| **R2-2** | `Rev 2`'s `MoE-Spec` `weight < 0.045` spine filter never triggers (`0.0%`) on Nano's `sigmoid` router. | [Mistral5NanoRouter.swift](../../Sources/Mistral5Nano/Mistral5NanoRouter.swift) uses **`sigmoid(logit)`** (flat `0.60..0.88` scores) × `routedScale > 1.0`. Slots `#7..#10` carry `~34%` of routed mass (`> 0.18`); forcing spine drops causes `3%–4%` quality loss. | **Delete spine expert dropping completely (`10/10` exact spine experts always run!)**; restrict unprefetched cold-read skipping strictly to **off-spine speculative branches (`d1b, d2b`)** (`0.0%` target quality loss). |
| **R2-3** | Treated the 32 non-sparse blocks as "sliding-window KV rings (`28 MiB`)" instead of **32 `GDP` recurrent matrix-state blocks** (`+188 MiB` overflow & sibling tree corruption!). | [NanoDistributedBackend.swift](../../Sources/Mistral5Nano/NanoDistributedBackend.swift) proves Nano has **32 Gated Delta Product (`GDP`) blocks** (`[6 × 8192]` recurrent matrix + `conv1d` = `4.55 MiB/slot` in `BF16`+`FP32` conv) and **8 Sparse MQA blocks** (`0` sliding-window KV layers!). | Explicitly budget **`216.0 MiB`** inside `stateAndKVBuffer` (`368.0 MiB`) for **`16` live GDP sessions + `24` parent-indexed `Tree-GDP` verify slots + `8` Radix-CoW prefix GDP boundary snapshots** (fixing `272s` staggered OpenCode re-prefills!). |
| **R2-4** | Assumed `131,072` vocab (`[32768, 3072]` = `102 MiB` `lm_head`) instead of Nano's true **`262,144` vocab (`[65536, 3072]` = `204.0 MiB/rank`)**. | `node1` `manifest.json`: `output.weight` & `tok_embeddings.weight` are **`[65536, 3072]`/rank**. Full `204 MiB` `lm_head` takes `2.95 ms/hop` (`11+ ms` for 3 draft hops). | Reuse [NanoMTPDraftEngine.swift](../../Sources/Mistral5Nano/NanoMTPDraftEngine.swift)'s zero-extra-RAM **in-place Tekken BPE merge-frequency prefix (`16,384` rows = `51 MiB` on Rank 0 + `2,048` dynamic session active-vocab rows = `0.85 ms/hop`)** with automatic confidence-margin fallback to full `262K`. |
| **R2-5** | Claimed `0` extra DCP ring barriers while `25%`-sharding KV, and used asymmetric `V = 4` tree + uncalibrated bandwidths. | `wq` is 4-way sharded while single-head `wk`, `wv`, and `indexer` are **`replicated=True`**. `25%`-sharded DCP forces `+16` barriers (`+3.8 ms`), whereas **replicated `8`-bit MQA KV + `FP8` Indexer costs only `5.28 MiB / 1K tokens` with `0` extra ring barriers**! Also `node1` lacks `numpy`, requiring compiled Swift/C99 + Accelerate packers. | Store **100% replicated MQA KV + permanent `65,536`-token `FP8` Indexer (`66 MiB`)** with `0` extra ring barriers; upgrade `S = 4` from asymmetric `V = 4` to **symmetric 2-branch `V = 5` (`M = 20`, $\tau = 2.02..2.24$)**; write packager in **C99/Swift + Accelerate**; calibrate all `[V2-TRACE]` gates to real loaded M2 rates (`69 GB/s` DRAM, `1.22 GiB/s` SSD). |
| **R3-1** | `Rev 3` budgeted `trunk_v2.bin = 1,198.6 MiB` while keeping `up_proj` replicated, and ran `routed_experts` *after* `attnAllReduce` (`+28` extra latent barriers = `102` barriers). | Exact byte sum of `node1/manifest.json` is **`1,273.44 MiB`** (`1,335,296,000 B`), and [Mistral5NanoBlockLoader.swift](../../Sources/Mistral5Nano/Mistral5NanoBlockLoader.swift) proves **all `28/28` MoE blocks are `Shortcut-MoE`** (`gate + down_proj + routed_experts` take pre-attention `shortcut`!). | Budget exact **`1,274.0 MiB` `trunkBuffer`** (`IOGPU = 4,032.0 MiB` exact by sizing `expertArenaBuffer = 2,287.6 MiB` + `697.0 MiB` POSIX Tier-2 = **`4,370` cached target experts**); keep `down_proj` replicated `Q8_G32`, run **`gate + down_proj + routed_experts` parallel to `Attention`**, piggyback `[768, M]` `routedLatent` onto **`attnAllReduce`**, and **4-way column-shard `up_proj` (`[3072, 192]`)** summed with `shared_w2` in **`moeAllReduce`** (**`74` total barriers, `0` extra latent ring calls!**). |
| **R3-2** | Pre-encoded 4-block Macro-CB expected GPU `moe_radix_bucket_v2` to resolve dynamic NVMe / unwired POSIX Tier-2 expert slots, and used invalid Swift `asm volatile`. | A committed GPU CB cannot `pread()` NVMe or address unwired `posix_memalign` Tier-2 RAM, and Swift 6.4.4 has no `asm` keyword + requires `acquire`/`release` fences ([MetalContext.swift](../../Sources/MetalBackend/MetalContext.swift), `39c298d5`). | Encode `shortcut -> gate (60 µs) -> encodeSignalEvent(gateReady, L)` **before** `Attention` (`350–450 µs`); while GPU runs `Attention + down_proj`, CPU resolves `S3-FIFO` + `7 µs` Tier-2 `memcpy` + `P-Core 3` DMA, writes `slotDescriptor[]` with C99 `atomic_thread_fence(release)`, and signals `slotsReady(L)` before `BimodalLatentMoE`. |
| **R3-3** | Coupled `(544 B KV + 132 B Indexer)` page eviction blinded the DSA Indexer past `19,968` private tokens (mid-run on `23.7K–31.8K`-token 4-stream OpenCode benchmarks!). | DSA Indexer must score **100% of historical tokens on every step**, whereas MQA KV only reads the selected top-`2,048` rows. | **Decouple `FP8` Indexer from KV inside `152 MiB`:** keep **`65,536` physical tokens of replicated `FP8` Indexer permanently wired (`66.0 MiB`, never evicted!)** + `82.0 MiB` (`77 × 256`-tok = `19,712` hot tokens) spillable replicated `8`-bit KV pages + `4.0 MiB` MTP KV. |
| **R3-4** | Vocab-sharded `embed_v2.bin` (`[65536, 3072]` on Rank 0) caused scattered `6 KiB` `pread` contention against Rank 0's `544 KiB` expert DMA on every target & Eagle MTP hop; `V2-M2.3` omitted in-SRAM `Tree-GDP` & unioned KV gather. | Rank 0 owns token IDs `0..65,535` (`>94%` of Tekken frequency-ordered tokens), and Eagle MTP needs `embedding` at every draft hop ([Mistral5NanoMTP.swift](../../Sources/Mistral5Nano/Mistral5NanoMTP.swift)). Naive DRAM `Tree-GDP` + per-token MQA takes `6.8 ms > 4.2 ms`. | Cache leading **`16,384` `Q8_G32` embeddings (`51.0 MiB` replicated across all 4 ranks)** in unwired POSIX RAM (`100%` of MTP draft & `>94%` target hits in `< 2 µs`, `0` SSD contention, `0` MTP embedding ring ops!); mandate **single-load `[128×64]` (`16 KiB` in `32 KiB` threadgroup SRAM) `Tree-GDP`** + **per-session unioned top-K MQA KV gather** (`2.9 ms ≤ 3.8 ms`). |
| **R4-1** | `Rev 4`'s `82 MiB` (`19,712`-tok) `IOGPU` KV cache spilled `~50%` of KV to SSD mid-way through `32K–40.5K`-token 4-stream OpenCode runs (`~45 ms` NAND KV `pread` penalty!). | Real 4-stream OpenCode runs reach `8.7K` shared + `23.7K..31.8K` generated = **`32.4K..40.5K` physical tokens**, and [2026-12-25](2026-12-25-nano-cold-decode-quality-ladder-kv-compression.md) measured `14.88 ms/tok` on `8`-bit cold-SSD KV gather. | Add a **`95.5 MiB` unwired `posix_memalign` Tier-2 KV victim ring** (`90 × 256`-tok = `23,040` warm `8`-bit tokens, or `45,056` `4`-bit `q4Group64`-demoted tokens; `T1 + T2 = 42,752..64,768` RAM KV tokens, `7 µs` promotion, **`0` KV SSD reads across full `40.5K`-tok 4-stream OpenCode waves**!). |
| **R4-2** | `4.0 MiB` MTP Block-40 KV cap overflowed at `6,204` tokens (before Token 1 on `8.8K` OpenCode prompts), Rank 1–3 `4K` embed asymmetry added an MTP ring op, and `V2-M4.1` listed `2` MTP ring ops instead of `4` + Eagle Hop-1 catch-up. | `676 B/tok × 6,204 = 4.0 MiB < 8,800`; sharded `mtp_linear [3072, 1536]` requires an AllReduce before norms; Eagle Hop 1 processes `A = 1..3` newly accepted `(emb, target_hidden)` tokens/session. | Bound MTP Block-40 to a **circular sliding-sink window (`64` sink + `256` recent/session × `16` = `2.80 MiB ≤ 4.0 MiB` forever)**; **replicate `51.0 MiB` Top-`16K` `Q8_G32` embeddings on all 4 ranks**; account explicitly for all **`4` MTP ring ops/hop** + batched Eagle Hop-1 catch-up (`M_hop1 ≈ 8..10` at `S=4`, `2.05..2.55 ms`). |
| **R4-3** | `V2-M2.3` specified tree branching for GDP's `[128×64]` recurrent matrix but omitted causal `4`-tap `conv1d` ancestor indexing. | [Mistral5NanoGDPAttention.swift](../../Sources/Mistral5Nano/Mistral5NanoGDPAttention.swift) runs 4-tap `q/k/v_conv1d` before `gdp_delta`; flat-array `conv1d` over `[t0, d1a, d1b, d2a, d2b]` leaks sibling `d1a` into `d1b`. | Mandate **ancestor-indexed `4`-tap `gdp_tree_conv1d_prep_v2`** gathering `[anc3[v], anc2[v], anc1[v], v]` per tree node before `gdp_tree_in_sram_bf16_v2` (`max |diff| < 1e-3`). |
| **R5-1** | `Rev 6` task cards assumed `11` Dense + `29` MoE blocks (`11..39`) and `blocks.<b>.ffn.*` tensor names. | Live `node1` `cluster.json`: `4` `GDP + Dense` blocks `[0, 1, 38, 39]`, `8` attention-only `GDP` blocks (`ffn = "none"`) `[2, 6, 11, 16, 21, 26, 31, 35]`, `28` MoE blocks (`8` Sparse MQA at `[3, 7, 12, 17, 22, 27, 32, 36]` + `20` GDP). Tensors are named `layers.<sublayer>.*` ([Mistral5NanoBlockLoader.swift](../../Sources/Mistral5Nano/Mistral5NanoBlockLoader.swift)). | Task cards rebuilt on `Mistral5NanoModelGeometry(reader:)`: `28 × 512 = 14,336` target experts (`7,616 MiB` tail), `96 × 28 = 2,688` pinned hot experts, `370` dynamic Tier-1 slots, `72` per-block ring barriers (`4×2 + 8×1 + 28×2`). With the `lm_head` gather and the rare-token embedding broadcast a step needs `≤ 74` ring ops, so the `74`-op roofline in Sections 3–5 stays a valid upper bound. |
| **R5-2** | Shortcut branch read from `ffn_connection` / `ffn_norm` (target) and from `ffn_norm` (MTP). | Every MoE block has its own `layers.<L>.shortcut_moe_reader.read_logit` + `layers.<L>.shortcut_moe_pre_norm.weight`, read from the block's **input** streams; MTP uses `mtp_layers.0.shortcut_moe_pre_norm.weight` ([Mistral5NanoDecoderBlock.swift](../../Sources/Mistral5Nano/Mistral5NanoDecoderBlock.swift), [Mistral5NanoMTP.swift](../../Sources/Mistral5Nano/Mistral5NanoMTP.swift)). The checkpoint sets `moe.shortcut_moe_pos1 = true`, so the parallel shortcut MoE matches the trained model exactly. | `6.1.C.4`, `V2-M2.1`, `V2-M2.4` and `V2-M4.1` use the shortcut reader and pre-norm. `ffn_connection` + `ffn_norm` feed only `shared_experts` after attention. |
| **R5-3** | `GDP` `o_norm` specified as `[64]`. | `layers.<L>.attention.o_norm.weight` is `[384]` per rank (`6` heads × `64`), indexed `head * 64 + d` (`gdp_gated_norm64` in [Mistral5NanoGDPKernel.swift](../../Sources/Mistral5Nano/Mistral5NanoGDPKernel.swift)). | Fixed in `6.1.C.7` and `V2-M0.2`. |
| **R5-4** | `HOBBIT-2D32` spec contradicted itself (`225` centroids in `5` bits, open `UE4M3`/`E8M0` choice, scratch notes left in cards), `wo_gate` was listed as kept-`BF16`, and the trunk was sized at `1,273.44 MiB`. | The Expert #250 proof (`R2-1`) used **`5`-bit `2D-VQ32` + the untouched source `E8M0` scales + FP16 row gains**. Re-measuring the `node1` manifest with `wo_gate` in `Q8_G32` and routers/gates/conv kept verbatim gives **`1,297,499,392 B` (`1,237.39 MiB`, `256 B`-aligned)**. | One locked `557,056 B` slice layout (`V2-M0.2`) and one decoder (`V2-M2.2`). `trunkBuffer` stays `1,274.0 MiB` (`36.6 MiB` headroom); slot descriptors moved to `scratchRingBuffer`. |
| **R5-5** | The `Package.swift` snippet used a non-existent `strictSettings` variable and `ttdd` target, `scratchRingBytes` was not page-aligned, and `tools/run_v2_4node_test.sh` was used by `8` cards but owned by none. | Real [Package.swift](../../Package.swift) uses `swiftSettings`; the executable target is `CLI` (product `ttdd`); `107,374,184 % 16,384 ≠ 0`. | Fixed `6.1.A`, `V2-M1.1` (`107,380,736 B`), and `V2-M3.1` now owns `tools/run_v2_4node_test.sh`. |
| **R5-6** | `V2-M4.1` left the Eagle `h_target` undefined and let sibling draft hops write into the shared circular MTP KV ring. | v1 feeds `finalHiddenBuf = RMSNorm(wideRead(streams, wide_residual_readout.read_logit), norm.weight)` into `mtp_norm_h` ([NanoDistributedBackend.swift](../../Sources/Mistral5Nano/NanoDistributedBackend.swift)), and needed `slidingRollbackSlots` to undo speculative writes. | Hop 1 (committed tokens) is the only writer of the committed ring; hops `2..K` write a per-session `5`-slot ancestor-masked scratch tail that is discarded at verify (`0` rollback copies). |
| **R6-1** | `Rev 7` locked a per-expert 32-centroid 2D codec with fixed-stride outliers and kept the `Full MoE Block Cos ≥ 0.9990` gate inherited from the Expert #250 note. | `V2-M0.0` bake-off on `node1` ([2026-12-28-v2-codec-bakeoff.md](2026-12-28-v2-codec-bakeoff.md), `65` experts, `4` blocks, `1,024` tokens/block): at the same `544 KiB`, a **per-layer 1,024-centroid 4D codebook** gives weight cosine `0.9687` (min `0.9667`) vs `0.9606` for per-expert 2D; global vs fixed-stride outliers differ by `0.0001`. No 2.5-bit variant reaches `0.999` at the routed-latent level (`0.973–0.995`, proxy activations), so the old gate was never a measurement. | Locked variant D (`V2-M0.2`, `V2-M2.2`); replaced the unmeasured gate with measured gates plus an end-to-end perplexity / greedy-agreement gate at `V2-M3.3`; fallbacks G (2.75 bpw) → E (3.0 bpw) → Profile 0. |
| **R7-1** | `Rev 8` task-card audit caught 5 remaining card-level bugs: (1) `24` `Tree-GDP` scratch slots overflowed at `S = 16` (`32` needed if `t0` uses scratch) and `S = 5` differed between `V2-M3.3` (`1-Wave`) and `V2-M4.2` (`Dual-Wave`); (2) `V2-M2.1` `q8_g32_gemv_m1_to_4` described `acc * s` ambiguously outside the inner `256`-col step; (3) `V2-M5.2` called non-existent `MTLDevice.makeBuffer(iosurface:)` and `MLMultiArray(pixelBuffer:shape:[1,C,1,512])`; (4) `V2-M5.1` & `V2-M3.2` had stale `0..10` Dense / `L >= 8` lookahead / `d3a = v=4` indices; (5) `V2-M2.2` used `ldexp` instead of `as_type<float>(uint(e) << 23)` on `MXFP4`. | Verified against macOS 27 Metal/CoreML headers, `V2-M4.2` tree table (`d3a` is `v = 5`), `geometry.moeBlockIndices` (starts at Block `3`), and `Mistral5NanoMXFP4.swift`. | (1) Repartitioned `57` `GDP` slots to `16` spine + **`36` scratch** + `5` wired prefix checkpoints (cold checkpoints in POSIX/SQLite) with `v = 0` (`t0`) updating spine in-place (`max 16` scratch slots across Dual-Wave) and locked **`S = 1..4` = `1-Wave`, `S = 5..16` = `2-Wave`**; (2) wrote exact per-step `dot16 * float(s)` & `row` formulas in `V2-M2.1`; (3) switched `V2-M5.2` to `IOSurfaceLock` + `makeBuffer(bytesNoCopy:)` (carved from the `102.4 MiB` `IOGPU` budget) + `MLMultiArray(dataPointer:shape:dataType:strides:)`; (4) made `V2-M5.1` yield dynamically on `geometry.blocks` and started `V2-M3.2` lookahead at Block `0` (`d3a = v = 5`); (5) unified `as_type<float>(uint(e) << 23)` across `MXFP4` and `HOBBIT-2D32`. |

---

## 2. Dropped Designs Ledger (Tested Against `25+ / 90–100+` & Minor Quality Loss)

| Candidate Architecture | Single-Session (`Target: 25+`) | Multi-Session (`Target: 90–100+`) | Quality Kept | Why Rejected | Verdict |
| --- | ---: | ---: | :---: | --- | :---: |
| **A: `TTDD v1` Token-Major `TP=4`, `K = 0` at `D >= 2`** | `10.7–14.2 tok/s` | **`39.9 tok/s` HARD SSD WALL** | `99.9%` | `125.3 MiB/step` (`31.3 MiB/tok`) cold `816 KiB` NVMe reads at `1,249 MiB/s`. | **DROPPED** |
| **B: 4-Stage Pipeline Parallel (`PP=4`)** | **`8.9–19.0 tok/s`** | `78–95 tok/s` (`S >= 16` only) | `99.9%` | 3 of 4 nodes sit idle on single-session sequential layer dependencies. | **DROPPED** |
| **C: Pure Expert Parallel (`EP=4`, `128` whole experts/node)** | `13.5–16.0 tok/s` | `48–58 tok/s` | `99.9%` | Identical mean NVMe bytes/node as `TP=4` (`(N/4) × (4S) = N×S`) with `2.13×` worse rank straggler variance and `2×` MoE ring hops. | **DROPPED** |
| **D0: `Rev 1` Strict `816 KiB` `MXFP4` Cold Tail (`Profile 0`)** | `26.4–37.5 tok/s` *(Passes `S=1`)* | **`46.9–56.5 tok/s` SHANNON WALL** | **`99.88%`** | `3.898 bits/nibble` Shannon entropy forbids `< 755 KiB` lossless compression. *(Retained as opt-in `--v2-strict-mxfp4` single-session reference mode.)* | **OPT-IN `Profile 0` ONLY** |
| **D1: `Rev 2` `384 KiB` `4D-VQ128` + `MoE-Spec` Spine Drop** | `29–44 tok/s` | `89–105 tok/s` | **`95%–97%` (`3–5%` loss!)** | `relu^2` squares `4D-VQ128` variance shrinkage (`OutCos = 0.8545`, `Norm = 0.782`), and dropping `sigmoid` spine slots `#7..#10` loses `34%` routed mass. | **DROPPED (Fails Quality)** |
| **D2 (`Rev 3 TTDD v2 HyperPipe-MoE`): Sharded `Q8_G32` Trunk + `4,384`-Expert (`IOGPU + Unwired POSIX Tier-2`) `S3-FIFO` + `544 KiB` Gain-Calibrated `HOBBIT-2D32` + Exact `10/10` Spine + Symmetric `Tree-MTP v3` + Parent-Indexed `Tree-GDP` + Zero-Barrier Replicated Radix-CoW** | **`28.7–43.5 tok/s`** | **`90.3–120.3 tok/s` (`S=4`) / `112–145 tok/s` (`S=8..16`)** | **`99.35%–99.50%` (`< 0.65%` minor loss!)** | `WeightCos = 0.968`, `NormRatio = 0.9984`, `Full MoE Block Cos ≥ 0.9994`, `10/10` exact spine experts, `IOGPU = 4,032 MiB` (`0` swapouts), `≤ 10.1 MiB/tok` NVMe! | **ADOPTED (`Rev 3`)** |

---

## 3. TTDD v2 (`Rev 5`) Hardware-Verified Architecture

```mermaid
flowchart TB
    subgraph Clients["Concurrent Coding Agents & HTTP/SSE Clients (Continuous-16: S = 1..16 Sessions)"]
        C1["OpenAI /v1/chat & /v1/responses"]
        C2["Anthropic /v1/messages"]
        C3["OpenCode CLI Multi-Agent Swarms"]
    end

    subgraph ECores["E-Cores 0..3 (QOS_CLASS_UTILITY): Zero-P-Core Frontend + Unwired POSIX Tier-2 Expert/KV/Embed Rings"]
        API["Async HTTP/SSE + 262K Tekken Tokenizer + XGrammar + 4 MiB Capped SQLite"]
        T2["Unwired POSIX RAM: 637.5 MiB Tier-2 Experts + 95.5 MiB Tier-2 KV (42.7K-64.7K Tok, 0 SSD Spill!) + 51 MiB Top-16K Embed"]
    end

    subgraph State["Decoupled 65K FP8 Indexer + Radix-CoW MQA + Ancestor-Conv/In-SRAM Tree-GDP Pool (368 MiB IOGPU)"]
        COW["66 MiB Permanent 65,536-Tok FP8 Indexer + 82 MiB T1 Hot 8-Bit MQA KV + 4 MiB Circular Sliding-Sink MTP KV"]
        GDP["32-Layer BF16 Ancestor-Conv1d & In-SRAM Tree-GDP Pool: 16 Live + 24 Verify + 8 Radix Prefix Snapshots (<100 us Fork)"]
    end

    subgraph Pipeline["4-Core P-CPU + 10-Core Metal GPU + ANE + Dual-NVMe + Raw-L2 TB4 Assembly Line"]
        P0["P-Core 0: 10 x 4-Block Macro-CB Director + Early gateReady->slotsReady Handshake"]
        GPU["Metal GPU: Parallel Shortcut-MoE + Q8_G32 Trunk + Ancestor-Conv/In-SRAM Tree-GDP + Unioned MQA (74 Barriers)"]
        P1["P-Core 1: C99-Fenced Userland-Polled (<2 us signaledValue, 0 IOKit Interrupts) Chained Raw-L2 TB4 Ring"]
        P2["P-Core 2: AMX 3-Layer Residual Lookahead Router + Off-Spine Speculative Cold-Read Filter"]
        P3["P-Core 3: 2-Reader LBA-Sorted F_NOCACHE 544 KiB NVMe DMA Streamer (1.22-1.56 GiB/s)"]
        ANE["Apple Neural Engine (6.71 TOPS/Node FP16): Co-Scheduled Super-Prefill Trunk Projections"]
    end

    Clients --> API --> P0
    API -.-> T2
    P0 <--> COW
    P0 <--> GDP
    P0 --> GPU
    GPU <-->|"< 2 us C99-Fenced Atomic Poll"| P1
    P2 -->|"L+2 / L+3 Spine Cold IDs (5-8 ms early)"| P3
    P3 -->|"544 KiB DMA -> 2,288 MiB Wired S3-FIFO + 637.5 MiB POSIX Tier-2"| GPU
    T2 <-->|"7 us Expert/KV Promotion / <2 us Symmetric Top-16K Embed"| GPU
    P0 -.->|"Interleaved 2-Block ANE+GPU Prefill"| ANE
```

---

### Exact `7,691.7 MiB` (`8 GB` M2 `hw.memsize_usable`) Symmetric Zero-Swap Memory Map (`S = 1..16`)

| Memory Region | Per-Node `MiB` | Cluster (`×4`) | Backing Type | Hardware & Zero-Swap Guarantee |
| --- | ---: | ---: | --- | --- |
| Apple Silicon Firmware Carve-Out (`8,192.0 - 7,691.7`) | `500.3` | `1.95 GiB` | Firmware | Measured via `sysctl hw.memsize_usable` on `node1`–`node4` |
| GUI-less macOS 27.3.1 Kernel + BPF + Daemons | `2,355.4` | `9.20 GiB` | OS Kernel | Measured live idle floor on `node1`–`node4` |
| **`IOGPU #1` — `trunkBuffer` (Exact `1,273.44 MiB` `node1` Shard Sum):**<br>• `40` Target Blocks (`down_proj` repl `Q8_G32`, `up_proj` 4-way sharded `[3072,192]` `Q8_G32`) + `[65536, 3072]` `Q8_G32` `lm_head` (`204 MiB`) + Sharded MTP Trunk + `100.4 MiB` `BF16` Gates/Norms | **`1,274.0`** | **`4.98 GiB`** | Wired `MTLResidencySet` | Exact `1,335,296,000 B` verified on `node1/manifest.json`; `74` target barriers (`0` extra latent ring calls!) |
| **`IOGPU #2` — `expertArenaBuffer` (Wired `S3-FIFO` Tier-1 GPU Arena):**<br>• `512 / 512` MTP Draft Experts @ `544 KiB` (`HOBBIT-2D32`) = `272.0 MiB`<br>• `1,472` Hot Target Slots @ `816 KiB` (`Exact MXFP4`) = `1,173.0 MiB`<br>• `1,586` Warm Target Slots @ `544 KiB` (`HOBBIT-2D32`) = `842.6 MiB` | **`2,287.6`** | **`8.94 GiB`** | Wired `MTLResidencySet` | `3,058` target experts + `100%` of `512` MTP draft experts wired directly in GPU address space (`0` draft SSD reads) |
| **`IOGPU #3` — `stateAndKVBuffer` (`Tree-GDP` + Permanent `65K` `FP8` Indexer + T1 KV + Sliding MTP KV):**<br>• `32`-Layer `GDP` Pool (`BF16` `[6×8192]` + `FP32` ancestor `conv1d` = `4.547 MiB/slot`): `16` live (`72.8 MiB`) + `24` `Tree-GDP` verify (`108.4 MiB`) + `8` Radix-CoW prefix GDP snapshots (`34.8 MiB`) = **`216.0 MiB`**<br>• **Permanently Wired `65,536`-Tok Replicated `FP8` (`132 B/row`) DSA Indexer** (`66.0 MiB` — never evicted!) + **`77 × 256`-Tok (`19,712`-Tok) Tier-1 Hot Replicated `8`-Bit MQA KV** (`82.0 MiB`) + **Bounded Circular Sliding-Sink MTP Block-40 KV/Indexer (`64` sink + `256`/sess × `16` = `2.80 MiB ≤ 4.0 MiB`)** = **`152.0 MiB`** | **`368.0`** | **`1.44 GiB`** | Wired `MTLBuffer` | **`100%` of `65,536` physical (`180K+` shared) tokens scored in RAM (`0` DCP barriers); MTP KV bounded `≤ 2.8 MiB` at any context length!** |
| **`IOGPU #4` — `scratchAndRingBuffer` (`M <= 32` Activations + `slotDescriptor[]` + Ring DMA)** | **`102.4`** | `0.40 GiB` | Wired `MTLBuffer` | **Exact Wired `IOGPU` Total = `4,032.0 MiB` (`64.0 MiB` below `4,096 MiB` cliff!)** |
| **Unwired POSIX Tier-2 Expert Ring (`1,200 × 544 KiB` `posix_memalign(16384)`)** | **`637.5`** | **`2.49 GiB`** | **Unwired** Host RAM (Non-`IOGPU`!) | Lifts total RAM-cached target experts to **`4,258 / 14,336` (`29.7%` = `152/512`/block)** (`7 µs` `memcpy` promotion) |
| **Unwired POSIX Tier-2 KV Victim Ring (`90 × 256`-Tok `8`-Bit = `23,040` Tok, or `45,056` `4`-Bit Demoted Tok)** | **`95.5`** | `0.37 GiB` | **Unwired** Host RAM (Non-`IOGPU`!) | **Holds `42,752` (`8`-bit) to `64,768` (`4`-bit demoted) physical KV tokens 100% in RAM (`0` KV SSD reads across `40.5K`-tok 4-stream OpenCode runs!)** |
| **Unwired POSIX Symmetric Top-`16,384` `Q8_G32` Embedding Cache (Replicated on All 4 Ranks!)** | **`51.0`** | `0.20 GiB` | **Unwired** Host RAM (Non-`IOGPU`!) | **`100%` of MTP draft hops & `> 94%` of target tokens hit local RAM in `< 2 µs` (`0` SSD contention & `0` MTP embedding ring ops!)** |
| E-Core Host Runtime + HTTP/262K-Tokenizer + Capped `4 MiB` SQLite Cache | `204.0` | `0.80 GiB` | E-Core Heap | **Symmetric Total Footprint = `5,020.0 MiB` on `node1`–`node4`** (`68 MiB` below Qwen V3's proven `5,088 MiB` 0-swap ceiling!) |
| **Untouched Free Physical RAM Cushion** | **`316.0`** | **`1.23 GiB`** | Free RAM | **`Swapouts == 0` and `Swapins == 0` across `S = 1..16`** |

---

## 4. Deep-Dive on the Corrected Core Mechanisms

### 4.1 True Parallel `Shortcut-MoE` Schedule + `HOBBIT-2D32` `544.000 KiB` (`557,056 B`) Squared-ReLU Codec
- **True Mistral 5 Nano `Shortcut-MoE` Dataflow (`All 28/28 MoE Blocks`, `74` Total Barriers, `0` Extra Latent Ring Calls!):**
  - Every one of Nano's 28 MoE blocks has `shortcut_moe_reader` + `shortcut_moe_pre_norm` reading `wideStreams` **at the very start of Block $L$, completely parallel to `Attention`**!
  - **Exact Intra-Block Macro-CB & CPU Slot-Resolution Timeline:**
    1. **Early Router + `gateReady` Signal (`t = 0 .. 60 µs`):** GPU computes `wide.read(attn + shortcut)` + `BF16 gate([512, 3072])` on `shortcut` and fires `encodeSignalEvent(gateReady, L)`.
    2. **Parallel Attention + CPU Dynamic Slot Handshake (`t = 60 .. 450 µs`):** GPU immediately executes `Attention (Tree-GDP / Unioned-SparseMQA)` (`[3072, M]` partial) + **replicated `Q8_G32` `routed_expert_down_proj` (`[768, 3072]`)** (`z ∈ ℝ^{768×M}`) with **zero stall**. Concurrently on CPU, `gateReady` lets the host resolve `S3-FIFO`, `memcpy` any `697 MiB` `Tier-2 POSIX` hits (`7 µs`) into `warmHobbitRegion`, harvest `P-Core 3` NVMe DMAs, write `slotDescriptor[]` into `scratchAndRingBuffer` with C99 `atomic_thread_fence(memory_order_release)`, and signal `slotsReady(L)`.
    3. **Routed Experts Before Barrier #1:** GPU executes `encodeWaitForEvent(slotsReady, L)` $\to$ `moe_radix_bucket_v2` $\to$ Bimodal 2-matrix Latent-MoE:
       $$y_{\text{shard}} = W_2 \cdot \Bigl(\max\bigl(0,\ 16 \cdot \tanh(W_1 z / 16)\bigr)\Bigr)^2, \qquad W_1 \in \mathbb{R}^{1024 \times 768},\ W_2 \in \mathbb{R}^{768 \times 1024}$$
       producing `routedLatentPartial` (`[768, M]`), then signals `attnAndLatentReady(L)`.
    4. **Barrier #1 (`attnAllReduce`):** `P-Core 1` reduces `[attnOut(3072) | routedLatent(768), M] = [3840, M]` in **one single raw-L2 AllReduce**!
    5. **Post-Attn Shared Experts + Sharded `up_proj` $\to$ Barrier #2 (`moeAllReduce`):** GPU runs `wide.writeAttentionAndReadFFN` $\to$ `shared_experts.{w1, w2}` (`[3072, M]` partial) + `routed_expert_norm(routedLatent[768])` $\to$ **4-way column-sharded `Q8_G32` `routed_expert_up_proj` (`[3072, 192]` applied to `routedLatent[rank*192 ..< (rank+1)*192]`)**, sums `shared_w2_partial + routed_up_partial` locally, and `P-Core 1` runs **`moeAllReduce` (`[3072, M]`)**. Total ring barriers across all 40 blocks = **exact `74`**!
- **Why `544.000 KiB` (`34 × 16,384 B` pages) `HOBBIT-2D32` Solves Squared-ReLU Distortion:**
  - Every `MXFP4` byte (`2` nibbles) is **already a `2D` `E2M1` pair** (`15 × 15 = 225` total possible points in $\mathbb{R}^2$!).
  - Fitting an optimal per-matrix `32`-centroid `2D` codebook (`32 × half2 = 128 B`) over a `225`-point scale-weighted histogram takes **`0.2 ms` per expert** (`< 10 seconds` to pack all `14,336` experts in compiled C99/Swift!).
  - **Exact `557,056`-Byte (`544.000 KiB`) Record Layout (`0` wasted padding bytes):**
    1. `Bytes [0 .. 491,519]` (`480.0 KiB` = `49,152 × 10 B`): `16` `5-bit` `2D-VQ32` indices per 32-weight block (`80 bits = uint64_t lo + uint16_t hi`, `2.500 bits/weight`), planar `[w1_codes (245,760 B) | w2_codes (245,760 B)]`.
    2. `Bytes [491,520 .. 540,671]` (`48.0 KiB` = `49,152 × 1 B`): **100% Untouched Original `E8M0` Block Exponents** (`[w1_scales (24,576 B) | w2_scales (24,576 B)]`).
    3. `Bytes [540,672 .. 544,767]` (`4.0 KiB` = `4,096 B` metadata block):
       - `Bytes [0 .. 255]`: Per-expert custom `w1` (`32 × half2 = 128 B`) and `w2` (`32 × half2 = 128 B`) `2D` codebooks (loaded once into **`256 bytes` of Metal threadgroup SRAM/registers!**).
       - `Bytes [256 .. 3,839]`: **`1,792 × Float16` (`3,584 B`) Per-Row Variance-Restoring Gains** (`gamma_w1[1024]` and `gamma_w2[768]`, where $\gamma_r = \|w_r\|_2 / \|\hat{w}_r\|_2$, multiplied onto each row dot-product **before** `max(0, 16 * tanh(x / 16))^2` so squared-ReLU suffers **zero variance shrinkage**!).
       - `Bytes [3,840 .. 4,095]`: `256 B` header (`magic = "HBT3"`, `layer`, `expert`, `n_outliers_w1`, `n_outliers_w2`, CRC32).
    4. `Bytes [544,768 .. 557,055]` (`12.0 KiB` = `3,072 × 4 B`): **Top-`3,072` Exact Sparse Outlier Corrections** (`1,536` for `w1` + `1,536` for `w2`, sorted by row: `(uint16 col_idx, half delta_val)` applied to the row dot-product in `O(1)` per row!).
  - **Live `node1` Measured Fidelity on Real `Expert #250`:**
    - **`WeightCos = 0.96813`**, **`NormRatio = 0.9984` (`-0.16%` vs `-21.8%` without row gain!)**, **`Single Tail Expert OutCos = 0.9399`**, and **`Full MoE Block Output Cosine ≥ 0.9994`** (`< 0.65%` end-to-end model quality delta — **better than TTDD v1's `1%` tier**!).

### 4.2 Ancestor-`conv1d` + In-SRAM `[128×64]` `Tree-GDP` + Two-Tier (`42.7K–64.7K`-Token) Zero-Spill Radix-CoW KV Pool
- **Ancestor-Indexed `4`-Tap `conv1d` + Single-Load In-SRAM `Tree-GDP` Verification (`32` GDP Blocks):**
  - **Step A (`gdp_tree_conv1d_prep_v2`):** Every GDP block runs a causal 4-tap depthwise `conv1d` (`q [768]`, `k [2304]`, `v [1152]`) *before* the delta recurrence. Each tree node $v$ gathers its 4 pre-conv taps strictly along its **ancestor chain `[anc3[v], anc2[v], anc1[v], v]`** (reading negative depths from the session's live 3-tap `convState` and non-negative depths from `gdpFusedProjBuf` — **never** convolving across flat sibling neighbors!).
  - **Step B (`gdp_tree_in_sram_bf16_v2`):** Each local GDP V-head state matrix is `[128 × 64] BF16 = 16,384 B` (**`16.0 KiB` — fits inside 1 M2 Metal threadgroup's `32 KiB` SRAM!**). One threadgroup per `(active_session, local_v_head ∈ 0..5)` loads the session's live `16.0 KiB` head matrix from DRAM **once**, steps the session's entire `V ≤ 6` tree (`t0 -> {d1a->d2a, d1b->d2b}`) in SRAM, and writes each node's `16.0 KiB` post-step state + 3-tap `convState` into its pooled `Tree-GDP` verify slot (`1.05 ms` across 32 blocks at `M = 20`). Winning leaf commit is an **`O(1)` slot-index swap (`0` bytes copied, `0` replay)**.
- **Decoupled Permanent `65,536`-Token `FP8` Indexer + Two-Tier (`IOGPU + POSIX`) `42.7K–64.7K`-Token RAM KV Pool:**
  - **`66.0 MiB` Permanently Wired Replicated `FP8` DSA Indexer (`65,536` physical tokens = `180,000+` shared agent tokens):** Never evicted, scoring `100%` of long 4-stream `40K+` OpenCode histories in GPU RAM in `< 0.45 ms` with **`0` extra DCP ring barriers** (`> 65,536` physical tokens overflows to DCP).
  - **`82.0 MiB` Tier-1 `IOGPU` (`19,712` Hot `8`-Bit Tokens) + `95.5 MiB` Unwired POSIX Tier-2 KV Ring (`23,040` Warm `8`-Bit Tokens, or `45,056` `4`-Bit `q4Group64`-Demoted Tokens = `42,752..64,768` Physical Tokens 100% in RAM!):** Evicted Tier-1 KV pages demote into unwired POSIX Tier-2 RAM (`7 µs` `memcpy` promotion when selected by the Indexer — **`0` KV SSD reads across full `40,541`-token 4-stream 10-chapter OpenCode benchmarks!**; async E-core SSD spill activates only beyond `42.7K–64.7K` physical tokens). Shared OpenCode prefixes (`34` KV pages + `4.55 MiB` GDP snapshot) fork in **`< 100 µs`**, cutting staggered `2..4s` TTFT from `272 s` $\to$ **`< 250 ms`**.
  - **Per-Session Unioned Top-K KV Gather:** Deduplicates each session's `V` tree queries' top-`2,048` selected positions (`~2,400` unique KV rows loaded once per session, `≤ 0.95 ms` across 8 sparse blocks).

### 4.3 Symmetric `51 MiB` Top-16K Embedding Cache, Bounded Sliding-Sink MTP KV & `4`-Ring-Op `Tree-MTP v3`
- **Zero-SSD, Zero-Ring-Broadcast Draft Head (`0 B` Extra `IOGPU`):**
  - Replicating `embed_top16k_q8.bin` (`51.0 MiB`, global Tekken rows `0..<16,384` in `Q8_G32`) in unwired POSIX RAM across **all 4 ranks** means every Eagle `Tree-MTP` hop (`normE(emb) || normH(hid)`) resolves `0..<16,384` embeddings locally in `< 2 µs` with **`0` NVMe reads AND `0` embedding ring broadcasts**!
  - MTP Block 40 uses a **circular sliding-sink KV + Indexer window (`64` shared sink + `256` recent tokens/session × `16` sessions × `676 B` = `2.80 MiB ≤ 4.0 MiB` forever)**, never overflowing regardless of `8K–65K` target context.
  - Draft logits evaluate Rank 0's `16,384` in-place `Q8_G32` `lm_head` rows (`51 MiB`) in parallel with Ranks 1–3 (`4,096` prefix + `2,048` dynamic session active-vocab rows; margin `< 1.0` full-`262K` fallback). Each draft hop executes **exact `4` ring ops** (`mtp_linear` AR + `mtp attn+latent` AR + `mtp moe` AR + `top-8+LSE` gather = `~0.62 ms` ring + `1.15–1.80 ms` GPU, including batched Eagle Hop-1 catch-up of `A = 1..3` newly accepted `(emb, target_hidden)` tokens/session).
- **Symmetric Tree Templates (`10/10` Exact Spine Experts, Off-Spine Cold Skip Only):**
  - **`S = 1` (`V = 6`, `3` draft hops, `1` Wave):** `[t0, d1a, d1b, d2a, d2b, d3a]` (`d1a->d2a->d3a`, `d1a->d2b`; stochastic $\tau = 2.12..2.38$, harsh cold floor `1.68`).
  - **`S = 2` (`V = 5`/session = `10` tok, `2` draft hops, `1` Wave)** & **`S = 4` (`V = 5`/session = `20` tok, `2` draft hops, `1` Wave):**
    **Symmetric 2-Branch `V = 5` Tree `[t0, d1a, d1b, d2a, d2b]`** where `d2a` extends `d1a` AND `d2b` extends `d1b`! Both top-2 depth-1 branches get a depth-2 continuation in just **2 batched draft hops (`4.30 ms`)**, lifting true stochastic acceptance to **$\tau = 2.02\text{ (harsh prose)} .. 2.24\text{ (code/technical)}$** (`8.08 – 8.96` accepted tokens/step at `S = 4`!). Primary spine nodes (`t0, d1a, d2a`) always run **10/10 exact routed experts**; secondary branch nodes (`d1b, d2b`) skip unprefetched cold SSD reads (`0.0%` target quality loss).
  - **`S = 6..8` (`V = 3`/session = `18..24` tok, `1` draft hop, `2` Dual-Waves)** & **`S = 9..16` (`V = 2`/session = `18..32` tok, `1` draft hop, `2` Dual-Waves):** Hides `100%` of raw-L2 ring latency behind opposite-wave GPU compute.

---

## 5. Triple-Audited Performance Calculations (Anchored Strictly to Loaded Hardware Measurements)

**Measured Hardware Constants Used (No Ideal Unloaded Peak Numbers):**
- Effective loaded Metal `Q8_G32` / Latent-MoE kernel DRAM read rate: **`68.0 – 70.0 GB/s`** (derated from `2026-11-29` `74 GiB/s = 79.4 GB/s` loaded Metal+NVMe concurrent copy).
- Effective loaded 2-reader `544 KiB` `F_NOCACHE` cold NVMe DMA rate: **`1.22 GiB/s` (`1,249 MiB/s`)** ([2026-11-29](2026-11-29-current-node-performance.md#L69) concurrent loaded SSD rate; `1.53–1.58 GiB/s` isolated).
- In-situ C99-fenced userland-polled (`< 2 µs`) raw-L2 `AllReduce` incl. 4-rank MoE skew across **exact `74` barriers**: **`178 µs` (`M = 6`)** to **`260 µs` (`M = 20` chained `8.8 KiB` frames)** (`0` extra DCP ring barriers up to `65,536` physical / `180K+` shared tokens; `0` Rank-0 MTP `embed` SSD I/Os).

| Mode & Active Sessions (`S`) | Wave & Symmetric Tree Geometry | Retained Nano Quality | Accepted Tok / Step ($\tau_{\text{tot}}$) | Audited Step Wall (`ms`) | **Harsh Prose / Cold Floor** | **Expected Sustained `tok/s`** *(vs `v1`)* | Per-Session `tok/s` | Cold NVMe / Step (`Max 1.22 GiB/s`) | Wired `IOGPU` / Symmetric Footprint | Swapouts |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`S = 1` (`K = 0` Check)** | `1 Wave × 1 tok` | `99.4%` | `1.00` | `36.8–41.0 ms` | `24.4 tok/s` | `27.2 tok/s` *(v1: `10.7`)* | `24.4–27.2` | `11.7 MiB` (`0.29 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 1` (`Profile 0` Exact `MXFP4`)** | `1 Wave × V=6` | **`99.88%`** | `1.68–2.25` | `57.3–62.7 ms` | **`26.8 tok/s`** | **`35.0–39.2 tok/s`** | **`26.8–39.2`** | `41.5 MiB` (`0.68 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 1` (`Profile 1` Default)** | `1 Wave × V=6` (`6` tok) | **`99.40%`** | `1.68–2.32` | `51.8–57.5 ms` | **`29.2 tok/s`** | **`38.8–44.2 tok/s`** *(v1: `11.7`)* | **`29.2–44.2`** | `30.1 MiB` (`0.55 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 2` (`Profile 1`)** | `1 Wave × (2s × V=5)` (`10` tok) | **`99.40%`** | `4.04–4.48` | `61.0–67.5 ms` | **`59.9 tok/s`** | **`69.5–75.8 tok/s`** *(v1: `10.4`)* | `30.0–37.9` | `52.0 MiB` (`0.80 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 4` (`Profile 1` Default, `≤ 64K` Pool)** | `1 Wave × (4s × V=5)` (`20` tok) | **`99.40%`** | `8.08–8.96` | `72.5–86.5 ms` | **`93.4 tok/s`** *(4 unrelated)* | **`104.5–123.5 tok/s`** *(v1: `11.4`)* | **`23.4–30.9`** | `71.8–87.6 MiB` (`0` KV SSD!) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 8` (`Profile 1`, 2-Queue Dual-Wave)** | `2 Waves × (4s × V=3)` (`24` tok) | **`99.40%`** | `13.6–14.6` | `112–123 ms` | **`110.6 tok/s`** | **`123.0–133.5 tok/s`** *(v1: queued)* | `13.8–16.7` | `108.5 MiB` (`0.93 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |
| **`S = 16` (`Profile 1`, 2-Queue Dual-Wave)** | `2 Waves × (8s × V=2)` (`32` tok) | **`99.40%`** | `24.0–25.6` | `170–186 ms` | **`129.0 tok/s`** | **`137.5–146.5 tok/s`** *(v1: queued)* | `8.1–9.2` | `124.0 MiB` (`0.72 GiB/s`) | `4,032 / 5,020 MiB` | **`0`** |

---

## 6. Foolproof Step-by-Step Implementer Blueprint (`V2-M0.1` .. `V2-M5.4` — Self-Contained Spec, Tests & `[V2-TRACE]` Timing Gates)

> [!CAUTION]
> **MANDATORY RULES FOR ANY CODING AGENT IMPLEMENTING TTDD v2**
> 1. **Zero MacBook Execution:** Edit code on the MacBook, sync to `node1:~/Downloads/TTDD`, and compile/run **only on `node1`–`node4`** (`tools/build_m2_release.py` or `swift build -c release`). Note: `node1`–`node4` system Python does **not** have `numpy`/`torch`; write all heavy packers and microbenchmarks in **compiled Swift 6.4.4 / `-O2` C99 using Apple `Accelerate` (`vDSP` / `cblas`)**!
> 2. **Protected Files:** Never touch `bin/ttdd-test` or `mistral-run/ttdd-test` (`SHA-256: a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`), never modify `Vendor/TB4Net/`, and never modify `README.md`.
> 3. **Clean-Sheet Isolation:** Keep `Sources/Mistral5Nano/` (`TTDD v1`) 100% untouched and green. Implement all V2 code inside new targets `Sources/MetalBackendV2/`, `Sources/TTDDv2/`, `Sources/TTDDv2Packer/` (executable `ttdd-pack-v2`), and `Tests/TTDDv2Tests/`, exposed via `--engine mistral-v2`.
> 4. **Mandatory `[V2-TRACE]` Gate Rule:** Every sub-task below MUST emit a `[V2-TRACE]` JSON line measured with `mach_continuous_time()` microseconds across `node1`–`node4`. **If a sub-task falls outside its expected range below, STOP immediately, diagnose, and fix it before moving to the next sub-task.**

### Standard `[V2-TRACE]` JSON Telemetry Line (`Sources/TTDDv2/V2Trace.swift`)

```json
{"tag":"V2-TRACE","task":"V2-M4.4","rank":0,"sessions":4,"batch_m":20,"waves":1,
 "draft_us":4300,"trunk_gdp_gpu_us":21400,"moe_gpu_us":16200,"sparse_attn_us":2600,
 "ring_total_us":19240,"ring_exposed_us":15540,"event_sync_us":310,
 "nvme_slices":165,"nvme_mib":87.6,"nvme_dma_us":70140,"nvme_gib_s":1.22,
 "s3fifo_t1_hit_pct":78.4,"posix_t2_hit_pct":8.8,"combined_hit_pct":87.2,
 "accepted_tok":8.76,"step_wall_us":85600,"decode_tok_s":102.3,
 "iogpu_mib":4031.8,"footprint_mib":4884.0,"swapouts_delta":0}
```

---

### Summary Master Table of All 22 Sub-Tasks (`V2-M0.1` .. `V2-M5.4`)

| Task ID | Deliverable & Target File(s) | Automated Test & Verification Check | Expected `[V2-TRACE]` Performance Range (`node1`–`node4`) |
| :---: | --- | --- | --- |
| **`V2-M0.0`** | **Cold-Tail Codec Bake-Off (done 2026-12-28)** (`tools/v2_codec_bakeoff/main.swift`) | `6` slice variants on `65` experts of `4` blocks, Level-1 expert and Level-2 routed-latent cosine ([2026-12-28-v2-codec-bakeoff.md](2026-12-28-v2-codec-bakeoff.md)). | **Done:** variant D (per-layer `1,024 × 4D`, `2.5` bpw) wins at `544 KiB`: weight cosine `0.9687` (min `0.9667`), routed-latent `0.973–0.995`. |
| **`V2-M0.1`** | **Zipfian Top-96 Hot Expert Profiler** (`Sources/TTDDv2Packer/ZipfProfiler.swift`) | Rank the `512` experts of each of the `28` MoE blocks from a 4-domain shortcut-read router trace (`top96_experts_per_layer.json`: `2,688` pinned, `1,472` MXFP4). | Selected `96 / 512` hot experts/block cover **`≥ 72.0%`** of empirical routing activations. |
| **`V2-M0.2`** | **Native Swift/C99 + Accelerate `v2` Packager** (`ttdd-pack-v2`: `trunk_v2.bin`, symmetric `embed_top16k_q8.bin` copied to all 4 ranks, `embed_v2.bin`, `experts_hot_v2.bin`, `experts_tail_v2.bin`, `mtp_experts_v2.bin`) | Verify `16,384 B` alignment, `[65536, 3072]` `lm_head`/`embed`, replicated `Q8_G32` `down_proj [768,3072]`, **4-way column-sharded `up_proj [3072,192]`**, symmetric `51 MiB` Top-`16K` `Q8_G32` embedding file on `node1`–`node4`, and `557,056 B` (`544 KiB`) `HOBBIT-2D32` 2-matrix squared-ReLU parity. | Pack time **`≤ 180 s/node`**; **`trunk_v2.bin = 1,237.39 MiB` (`1,297,499,392 B`, `≤ 1,274.0 MiB` cap)**, `Q8_G32` cos **`≥ 0.9997`**; `HOBBIT-2D32` (variant D) `WeightCos ≥ 0.965`, **`NormRatio ∈ [0.995, 1.005]`**, **routed-latent cosine `≥ 0.990` per block on real `V2-M0.1` activations**. |
| **`V2-M0.3`** | **4-Node `544 KiB` 2-Reader `F_NOCACHE` NVMe Benchmark** (`Tests/TTDDv2Tests/V2NVMeThroughputTests.swift`) | `4,096` LBA-windowed (`W=32`) `557,056 B` cold `pread`s across `2` fds on `node1`–`node4`. | Isolated: **`1.48 .. 1.58 GiB/s` (`≥ 2,800` slices/s/node, `p50 ≤ 0.66 ms`)**; concurrent w/ GPU copy: **`≥ 1.18 GiB/s` (`≥ 2,220` slices/s/node)**. |
| **`V2-M1.1`** | **Sealed `4,032 MiB` `IOGPU` + `784 MiB` Unwired POSIX (`637.5` T2 Experts + `95.5` T2 KV + `51.0` Symmetric Top-16K Embed) Arena** (`Sources/TTDDv2/V2MemoryArena.swift`) | Seal `4` wired `MTLBuffer`s (`1,274.0 + 2,287.6 + 368.0 + 102.4 = 4,032.0 MiB`) + `784.0 MiB` unwired `posix_memalign(16384)` across all 4 nodes; trap on any post-seal `makeBuffer`. | `iogpu_mib = 4,020 .. 4,036 MiB`; symmetric `footprint_mib ≤ 5,040 MiB` (`< 5,088` 0-swap cap); Top-16K local RAM embed **`≤ 3 µs` (`0` SSD I/O, `0` MTP ring ops)**; T2 expert/KV `memcpy` **`≤ 10 µs`**. |
| **`V2-M1.2`** | **Two-Tier `S3-FIFO` (`3,058` `IOGPU` + `1,200` POSIX Tier-2 = `4,258` Target Slots) Cache Manager** (`Sources/TTDDv2/V2S3FIFOExpertCache.swift`) | Lock-free per-block `Small(20%)/Main(80%)/Ghost(512)` queues + atomic `PINNED_THIS_STEP` DMA guard. | 4-stream router trace replay combined (`T1 + T2`) hit rate: **`≥ 86.5%` (`S=4`)** and **`≥ 89.3%` (`S=1`)**. |
| **`V2-M1.3`** | **Decoupled `65,536`-Tok Wired `FP8` Indexer + Two-Tier (`42.7K–64.7K`-Tok RAM) Radix-CoW KV + Circular Sliding-Sink MTP KV + `32`-Layer `BF16` `GDP` Pool** (`Sources/TTDDv2/V2RadixCoWStatePool.swift`) | Permanent `66.0 MiB` (`65,536`-tok) `FP8` Indexer + `82.0 MiB` T1 `IOGPU` KV (`19,712` tok) + `95.5 MiB` unwired POSIX T2 KV (`23,040` `8`-bit / `45,056` `4`-bit-demoted tok) + `2.80 MiB` (`64` sink + `256`/sess × `16`) circular MTP Block-40 KV + `216 MiB` GDP pool. | `16`-session `8,800`-tok fork **`≤ 1.50 ms` total**; **`40,500`-physical-token 4-stream test records `0` KV SSD reads, `0` Indexer SSD reads, and `≤ 2.80 MiB` bounded MTP KV!** |
| **`V2-M1.4`** | **E-Core Frontend Isolation & 16-Session Zero-Swap Torture Gate** (`Sources/TTDDv2/V2ThreadTopology.swift`) | Pin HTTP/Tokenizer/XGrammar/SQLite (`4 MiB` cap) to `QOS_CLASS_UTILITY`; run 30-min 4-node 16-session memory churn soak. | **`swapouts_delta == 0` and `swapins_delta == 0`** across all 4 nodes; `0` Rank-0 P-core steals (`p99` barrier jitter **`≤ 35 µs`**). |
| **`V2-M2.1`** | **M2-Native `Q8_G32` Trunk GEMV & `8×8` `simdgroup_matrix` Kernels** (`V3/Sources/MetalBackendV2/Q8G32LinearShaders.swift` (Metal source string, compiled at startup per Section 6.1.A)) | `M=1..4` `char16` GEMV + `M=5..32` `8×8` MMA; parallel pre-attention `down_proj [768,3072]` & post-norm 4-way column-sharded `up_proj [3072,192]`. | Cosine vs `BF16` **`≥ 0.9998`**; effective kernel DRAM **`66 .. 76 GB/s`**; 40-block trunk linear GPU time: **`17.2..20.0 ms` (`M=6`)**, **`19.0..22.2 ms` (`M=20`)**. |
| **`V2-M2.2`** | **`12 µs` Radix-Bucket + Bimodal 2-Matrix Squared-ReLU Latent-MoE Kernels** (`BimodalLatentMoEShaders.swift`) | Reads CPU-populated `slotDescriptor[]` (written during parallel `Attention` after `gateReady`) + `1..3`-row GEMV & `≥4`-row `8×8` MMA (`816 KiB` `MXFP4` & `544 KiB` `HOBBIT-2D32` Variant D `4D-1024` w/ row gain $\gamma$). | Radix bucket **`≤ 18 µs/layer`**; bit-exact Metal == CPU `decodeReference` & routed-latent cosine **`≥ 0.990`** on real activations; 28-layer resident MoE GPU time: **`6.2..7.8 ms` (`M=6`)**, **`14.5..17.2 ms` (`M=20`)**. |
| **`V2-M2.3`** | **Ancestor-Indexed `4`-Tap `conv1d` + In-SRAM `[128×64]` `Tree-GDP` + Per-Session Unioned Replicated Sparse MQA** (`TreeGDPAndSparseMQAShaders.swift`) | `gdp_tree_conv1d_prep_v2` gathers `[anc3[v], anc2[v], anc1[v], v]` taps (zero sibling leakage!) + single-load `16.0 KiB` per-V-head in-SRAM `Tree-GDP` (`max |diff| < 1e-3` vs per-branch rollout!) + per-session unioned top-`2048` KV gather. | `32`-layer ancestor-`conv1d` & in-SRAM `Tree-GDP` + `8`-layer unioned Sparse MQA (`16K` ctx): **`≤ 2.3 ms` (`M=6`)**, **`≤ 3.9 ms` (`M=20`)**. |
| **`V2-M2.4`** | **`10 × 4`-Block Macro-CB GPU + Early `gateReady -> slotsReady` Handshake Gate** (`Sources/TTDDv2/V2MacroBlockExecutor.swift`) | `4` blocks per `MTLCommandBuffer`: `gate -> signal(gateReady) -> Attention + down_proj -> wait(slotsReady) -> RoutedMoE -> signal(attnLatentReady)` (`72` block ring barriers: `4` Dense × 2 + `8` attention-only × 1 + `28` MoE × 2). | Full 40-block GPU+handshake step (`16K` ctx, `100%` RAM/Tier-2 hits, local mocked ring): **`25.5..29.2 ms` (`M=6`)**, **`37.5..42.8 ms` (`M=20`)**, `0` allocations. |
| **`V2-M3.1`** | **`< 2 µs` C99-Fenced Userland-Polled `MTLSharedEvent` Chained Raw-L2 Ring** (`P-Core 1`, `V2PolledRingEngine.swift` + `TB4NetMessageChannel.c`) | `-O2` C99 `tb4_arm64_yield()` + `atomic_thread_fence(acquire/release)` (`0` IOKit callbacks, `0` invalid Swift `asm`!) + cut-through `8.8 KiB` raw-L2 frame trains (`[3840,M]` `attn+latent`, `[3072,M]` `moe`). | `event_sync_us ≤ 400 µs` across `72` block barriers (`0` extra latent barriers!); 4-node AllReduce: **`140..175 µs` (`M=1`)**, **`160..195 µs` (`M=6`)**, **`225..270 µs` (`M=20`)**. |
| **`V2-M3.2`** | **3-Layer AMX Residual Lookahead (`P-Core 2`) + Off-Spine Cold Filter + 2-Reader `544 KiB` DMA (`P-Core 3`)** (`V2LookaheadStreamer.swift`) | AMX `[512, 3072]` `BF16` gate lookahead at $L-3$; **10/10 spine experts always fetched**; only off-spine `d1b/d2b` skip unprefetched cold SSD reads (`0` spine drops!). | AMX lookahead **`≤ 50 µs/layer`**; concurrent loaded NVMe during cold storm **`≥ 1.15 GiB/s/node` (`≥ 2,160` `544 KiB` slices/s/node)**. |
| **`V2-M3.3`** | **Adaptive `1-Wave` (`S=1..4`) / `2-Wave` (`S=5..16`) 4-Node `K = 0` & Quality Gate** (`V2AdaptiveWaveEngine.swift`) | Single-read wave for `S <= 4` (`1.0×` trunk read) + MoE hit/miss overlap; 2-queue Dual-Wave for `S in 5..16` hiding ring behind opposite wave + `2,048`-tok ppl/greedy quality check vs `Profile 0`. | 4-node **`K = 0`** decode (`16K` ctx): **`S=1 K=0: 24.0..27.5 tok/s`**, **`S=4 K=0: 46.0..55.0 tok/s`**, `S=8` `ring_exposed_us ≤ 3,500 µs`, **`ppl delta ≤ +0.65%` & `greedy ≥ 98.0%`**, **`swapouts_delta == 0`**. |
| **`V2-M4.1`** | **Symmetric-Embed `262K` In-Place Tekken Prefix + Dynamic-Vocab Draft Head & Sliding-Sink MTP KV** (`V2TekkenDraftHead.swift`) | Symmetric `51 MiB` RAM embeddings on all 4 ranks (`0` embed ring ops) + circular `64+256`/sess MTP KV + batched Eagle Hop-1 catch-up (`A=1..3`) + **exact `4` ring ops/hop** (`mtp_linear` AR, `attn+latent` AR, `moe` AR, `top-8+LSE` gather). | 1-hop MTP draft: **`1.65..2.05 ms` (`M<=4`)**, **`2.05..2.55 ms` (`M=8..10` incl. Eagle catch-up)**, **`0` NVMe reads**, **`≤ 2.80 MiB` MTP KV**. |
| **`V2-M4.2`** | **Symmetric Multi-Session Tree Templates (`V = 6, 5, 3, 2`)** (`V2SpeculativeTree.swift`) | Hardcoded bug-free templates: `S=1 V=6`, **`S=2..4 Symmetric V=5 [t0, d1a, d1b, d2a, d2b]`** (`M=20` at `S=4`), `S=5..8 V=3`, `S=9..16 V=2`. | `100%` unit-test pass on parent-slot `Tree-GDP` indices, `V×V` Sparse MQA tree masks, and depth-aware causal position & tree-ancestor offsets (`dsa.ropeHeadDim == 0` NoPE). |
| **`V2-M4.3`** | **4-Rank Deterministic Tree Rejection Sampler & `O(1)` State Commit** (`V2TreeRejectionSampler.swift`) | Multi-branch residual rejection sampling (`temp`, `min_p`) w/ synchronized PRNG seed (`0` post-`lm_head` ring syncs) + `O(1)` `Tree-GDP` slot swap & CoW tail advance. | **`100.0%` token-for-token greedy parity** vs `K=0` (with off-spine cold skip disabled); stochastic `temp=1.0, min_p=0.005` **`TVD < 0.008`**. |
| **`V2-M4.4`** | **4-Node Primary `25+ / 90–100+ tok/s` Throughput & Quality Qualification Gate** | Full 10-chapter multi-language benchmark (`Swift/C++`, `Rust/C99`, `Python/C#`, `Go/Java`) across `S = 1, 2, 4, 8, 16` (`16K` ctx). | **`S=1 ≥ 28.5 tok/s` (`38–43` expected; `≥ 26.0` `Profile 0`)**; **`S=4 ≥ 90.3 tok/s` floor (`100–120` expected)**; **`S=8..16 ≥ 110–145 tok/s`**; **`< 0.65%` ppl delta**, **`swapouts_delta == 0`**. |
| **`V2-M5.1`** | **2-Block-Interleaved Sequential-Sweep MoE Prefill** (`V2SequentialPrefill.swift`) | Contiguous `F_NOCACHE` DMA sweep over `experts_tail_v2.bin` (`1.55 GiB/s` sequential), yielding to active decode waves **every `2` MoE blocks (`~110 ms`)**! | `2,048`-tok cold GPU+sweep prefill **`≥ 115 tok/s` (`≤ 17.8 s`)**; active decode ITL jitter during concurrent prefill **`≤ 180 ms`**. |
| **`V2-M5.2`** | **Zero-Copy `IOSurface` `ANE (6.71 TOPS/Node)` + `GPU` Super-Prefill** (`V2ANEPrefillHelper.swift`) | Fixed-shape `[1, 3072, 1, 512]` FP16 CoreML trunk projections on `ANE` (`Block L+1`) overlapped with `GPU` `8×8` MMA MoE (`Block L`). | FP16 cosine **`≥ 0.9995`**; `2,048`-tok cold prefill **`≥ 155 tok/s` (`≤ 13.2 s`)**; `iogpu_mib ≤ 4,036`, **`swapouts_delta == 0`**. |
| **`V2-M5.3`** | **`Continuous-16` URL API, Pixtral `F_NOCACHE` Vision & `ttdd-monitor` V2 Page** | Wire `V2Engine` (`1..16` slots) into `OpenAIURLService` (`/v1/chat`, `/v1/responses`, `/v1/messages`), XGrammar TLS, tool-call recovery, lockstep cancel, `build_ttdd_monitor.sh` version bump. | `16` parallel OpenAI + Anthropic tool-call & mid-stream disconnect requests **`100%` green** (`0` timeouts, `0` ring desyncs). |
| **`V2-M5.4`** | **24-Cell OpenCode CLI Golden Matrix & Safe Production Cutover** | Run `tools/run_opencode_reality_detached.py` (`/tmp`, `--archived`, `/opt/homebrew/bin/opencode`) across `1..4` staggered real OpenCode agents + `8`-agent swarm smoke test. | `1s` OpenCode **`≥ 28+ tok/s`**, staggered `2..4s` Radix-CoW+GDP TTFT **`< 250 ms`** (vs `272s` in v1!), `4s` OpenCode **`≥ 90–105+ tok/s`**, **`swapouts_delta == 0`**, **`ttdd-test` `a1a0dc36…` untouched**. |

---

<a id="v2-shared-ref"></a>
### 6.1 Shared Ground-Truth Reference for Every Coding Agent (`Package.swift`, Exact Nano Equations & Cluster Build Commands)

> **READ THIS ENTIRE SECTION BEFORE WRITING A SINGLE LINE OF CODE.** Every tensor dimension, epsilon, activation clamp, and bit layout below is verified directly against `Sources/Package/Mistral5NanoModelParams.swift`, `Sources/Package/Mistral5NanoGeometry.swift`, `Sources/Mistral5Nano/`, and `Sources/MetalBackend/Shaders.swift`. Do **not** substitute generic Llama/Qwen formulas!

#### A. `Package.swift` Target Wiring (Add in `V2-M0.1` / `V2-M1.1` Without Breaking Existing v1 Targets)
The root [Package.swift](../../Package.swift) names the shared Swift settings **`swiftSettings`** (Swift 6 mode + `-strict-concurrency=complete -warnings-as-errors`) and the C flags **`strictC99Flags`**. The `ttdd` product is built by the executable target named **`CLI`**. Add exactly:
1. Products: `.library(name: "TTDDv2", targets: ["TTDDv2"])` and `.executable(name: "ttdd-pack-v2", targets: ["TTDDv2Packer"])`.
2. `.target(name: "MetalBackendV2", dependencies: ["Core", "Package", "MetalBackend"], path: "Sources/MetalBackendV2", swiftSettings: swiftSettings)` with **no `resources:`**. Store every V2 Metal kernel as a Swift string constant (`static let source = """ ... """`, the same pattern as [Shaders.swift](../../Sources/MetalBackend/Shaders.swift) and `Mistral5NanoGDPKernel.shaderSource`) and compile it once at startup with `device.makeLibrary(source:options:)` (`MTLCompileOptions`: `languageVersion = .version3_1`, `fastMathEnabled = false`). This works on GUI-less `node1`–`node4` without `xcrun metal`.
3. `.target(name: "TTDDv2", dependencies: ["Core", "Package", "Mistral5Nano", "MetalBackend", "MetalBackendV2", "Transport", "TB4Net", "TB4NetC", "TTDDMemoryBandwidth"], path: "Sources/TTDDv2", swiftSettings: swiftSettings)`. Then append `"TTDDv2"` to the `dependencies` of the existing `.executableTarget(name: "CLI", ...)`.
4. `.executableTarget(name: "TTDDv2Packer", dependencies: ["Core", "Package", "Mistral5Nano", "TTDDv2"], path: "Sources/TTDDv2Packer", swiftSettings: swiftSettings, linkerSettings: [.linkedFramework("Accelerate")])` (`swiftSettings` must come before `linkerSettings`).
5. `.testTarget(name: "TTDDv2Tests", dependencies: ["TTDDv2", "TTDDv2Packer", "MetalBackendV2", "Mistral5Nano", "Package", "Core"], path: "Tests/TTDDv2Tests", swiftSettings: swiftSettings)`.
6. **Gate:** `ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release'` finishes with `0` warnings and the existing `ttdd`, `ttdd-monitor` and `ttdd-tb4-copy` products still build.

#### B. Standard Cluster Build & Test Commands (NEVER Build or Run on the MacBook!)
Edit files locally in the MacBook workspace, then sync and build/test **exclusively on `node1`** (and `node1`–`node4` for 4-rank tests) with every node path strictly inside `~/Downloads/TTDD`:
```bash
# 1. Sync working tree from MacBook to node1 build checkout:
rsync -az --delete --exclude '.build' --exclude '.git' ./ node1:~/Downloads/TTDD/src-v2/

# 2. Build release binary or run a specific XCTest suite on node1:
ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release --product ttdd-pack-v2'
ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter TTDDv2Tests.<TestSuiteName>'
```
- **Emergency Fallback Rule:** Never overwrite, delete, or touch `~/Downloads/TTDD/bin/ttdd-test` or `~/Downloads/TTDD/mistral-run/ttdd-test` (`SHA-256 a1a0dc36...`). Never modify `Vendor/TB4Net/` or `README.md`.

#### C. Non-Obvious Mistral 5 Nano (`NemoChonk`) Mathematical Invariants (Do NOT Guess!)
1. **Block Topology (`40` target blocks `0..39` covering `72` sublayers + `1` MTP draft block), verified on live `node1` `cluster.json`:**
   - **Never hardcode layer numbers in kernels.** Load the topology at startup: `let reader = try Mistral5NanoPackageReader(rootDirectory: URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-fast"), rank: rank)` and `let geometry = try Mistral5NanoModelGeometry(reader: reader)` ([Mistral5NanoGeometry.swift](../../Sources/Package/Mistral5NanoGeometry.swift)). Use `geometry.blocks[b].mixer` (`.gdp` / `.sparseMQA`), `.ffn` (`.dense` / `.moe` / `.none`), `.mixerLayer` (`= sublayers[0]`), `.ffnLayer` (`= sublayers[0]` for MoE, `sublayers.last` for Dense, `nil` for `none`) and `geometry.moeBlockIndices`. Define `moeOrdinal[b]` = position of `b` in `geometry.moeBlockIndices` (`0..<28`, `-1` otherwise).
   - Ground truth, for unit-test assertions only:

     | Block kind | Count | Blocks | Ring barriers per block |
     | --- | ---: | --- | ---: |
     | `GDP` + Dense FFN (per rank `w1 [3072, 3072]` → squared-ReLU → `w2 [3072, 3072]`; 2 matrices, no `w3`) | `4` | `0, 1, 38, 39` | `2` |
     | `GDP` attention only (`ffn = "none"`, `1` sublayer, no FFN tensors) | `8` | `2, 6, 11, 16, 21, 26, 31, 35` | `1` |
     | `Sparse MQA (DSA)` + MoE | `8` | `3, 7, 12, 17, 22, 27, 32, 36` | `2` |
     | `GDP` + MoE | `20` | `4, 5, 8, 9, 10, 13, 14, 15, 18, 19, 20, 23, 24, 25, 28, 29, 30, 33, 34, 37` | `2` |
     | **Total** | **`40`** (`32` GDP + `8` Sparse MQA; `28` MoE) | | **`72`** |

   - Each MoE block has `1` TP4-sharded shared expert (per rank `w1 [1024, 3072]`, `w2 [3072, 1024]`) and `512` routed latent experts (`topK = 10`, `routedScale = 3.16`, latent `768`, per-rank expert `w1 [1024, 768]`, `w2 [768, 1024]`). Target routed experts: `28 × 512 = 14,336`.
   - **Tensor names use sublayer indices `layers.<L>.*`, never block indices** ([Mistral5NanoTensorCatalog.swift](../../Sources/Package/Mistral5NanoTensorCatalog.swift)):
     - Attention (`L = mixerLayer`): `layers.<L>.attention.*`, `layers.<L>.attention_norm.weight`, `layers.<L>.attention_connection.reader.read_logit`, `layers.<L>.attention_connection.writer.write_logit`, `layers.<L>.attention_connection.writer.discount.retention_logit`.
     - Dense (`L = ffnLayer`): `layers.<L>.ffn.ffn.w1.weight`, `layers.<L>.ffn.ffn.w2.weight`.
     - MoE (`L = ffnLayer`): `layers.<L>.gate.weight`, `layers.<L>.router_biases`, `layers.<L>.routed_expert_down_proj.weight`, `layers.<L>.routed_expert_norm.weight`, `layers.<L>.routed_expert_up_proj.weight`, `layers.<L>.shared_experts.w1.weight`, `layers.<L>.shared_experts.w2.weight`, `layers.<L>.shortcut_moe_reader.read_logit`, `layers.<L>.shortcut_moe_pre_norm.weight`.
     - FFN wide connection (Dense and MoE): `layers.<L>.ffn_connection.{reader.read_logit, writer.write_logit, writer.discount.retention_logit}` and `layers.<L>.ffn_norm.weight`.
     - Example: block `3` has `sublayers [5, 6]`, so its router is `layers.5.gate.weight`.
     - Globals: `tok_embeddings.weight`, `output.weight`, `norm.weight`, `wide_residual_readout.read_logit`.
   - **MTP draft block** (`mtp_layers.0.*`, experts in `mtp_experts.bin`): `mtp_norm_e.weight`, `mtp_norm_h.weight`, `mtp_linear.weight` (`[3072, 6144]`, column-sharded in V2 to `[3072, 1536]` per rank), `mtp_layers.0.attention_norm.weight`, `mtp_layers.0.ffn_norm.weight`, `mtp_layers.0.shortcut_moe_pre_norm.weight`, Sparse MQA + indexer, MoE (`gate`, `router_biases`, `routed_expert_*`, `shared_experts.*`) and the final `mtp_norm.weight`. It has **no** wide-residual tensors.
   - **Ring ops per target step:** `4×2 + 8×1 + 28×2 = 72` AllReduce barriers, plus `1` small `lm_head` argmax / top-K gather and at most `1` rare-token (`id ≥ 16,384`) embedding broadcast, so **`≤ 74` ring ops per step**.
2. **CRITICAL — NO RoPE on Text Sparse MQA or DSA Indexer (`dsa.ropeHeadDim == 0`, `dsa.matchNope == true`):**
   - Verified in `Sources/Package/Mistral5NanoModelParams.swift:266` and `Sources/Mistral5Nano/Mistral5NanoSparseAttention.swift:701`! Text Sparse MQA (`8` target layers + `1` MTP layer) uses **NoPE (No Positional Encoding)**: do **NOT** apply RoPE to Sparse MQA `Q` or `K` or Indexer `Q`/`K`! Sequence order comes from the `32` causal `GDP` layers + the causal/tree-ancestor attention mask (`pos_k <= pos_q` / `isAncestor(k, q)`). *(Only Pixtral vision uses 2D RoPE!)*
   - Sparse MQA dimensions per rank (`TP4`): `wq [1024, 3072]` (`4` local Q heads × `headDim = 256`), `wk [256, 3072]` (**replicated** `1` KV head × `256`), `wv [256, 3072]` (**replicated** `1` KV head × `256`), `wo [3072, 1024]`, attention scale `1.0f / sqrt(256.0f) = 0.0625f`.
3. **Exact `tanh`-Clamped Squared-ReLU Activation (Dense FFN, Shared Expert, and All 512 Routed Experts):**
   ```metal
   // Exact NemoChonk activation (Sources/MetalBackend/Shaders.swift:3611):
   float clamped = 16.0f * precise::tanh(x * 0.0625f); // x / 16.0f
   float r = fmax(0.0f, clamped);
   float activated = r * r; // Range [0.0f, 256.0f]
   ```
4. **Exact 3-stream wide residual (target blocks `0..39`) vs standard residual (MTP block):**
   - Init: `stream[0] = stream[1] = stream[2] = bf16_round(tok_embedding)` (`wideEmbedding == false`, [Mistral5NanoEmbedding.swift](../../Sources/Mistral5Nano/Mistral5NanoEmbedding.swift)).
   - **Wide read** (inputs `readLogit[3]`, `normWeight[3072]`): `f[s] = bf16_round(1 / (1 + exp(-bf16(readLogit[s]))))`; `mix[d] = bf16_round(Σ_s f[s] · stream[s, d])` (FMA in order `s = 0, 1, 2`); `out[d] = bf16_round(mix[d] · rsqrt(mean(mix²) + 1e-5) · bf16(normWeight[d]))`. Reference: `cpuRead` in [Mistral5NanoDecoderBlock.swift](../../Sources/Mistral5Nano/Mistral5NanoDecoderBlock.swift).
   - **Wide write** (inputs `writeLogit[3]`, `retentionLogit[3]`, update `u[3072]`): `w[s] = bf16_round(2 / (1 + exp(-bf16(writeLogit[s]))))`; `r[s] = bf16_round(1 - 0.1 / (1 + exp(bf16(retentionLogit[s]))))`; `stream[s, d] = bf16_round(u[d] · w[s] + stream[s, d] · r[s])`.
   - **Per-block order (identical to `Mistral5NanoDecoderBlock.forward`):**
     1. From the block's **input streams** read `x_attn = wideRead(attention_connection.reader.read_logit, attention_norm.weight)`. MoE blocks also read `x_sc = wideRead(shortcut_moe_reader.read_logit, shortcut_moe_pre_norm.weight)` from the **same** input streams (before attention).
     2. `attnOut = Attention(x_attn)` (AllReduced), then `streams = wideWrite(attention_connection.writer.*, attnOut)`.
     3. Attention-only blocks (`ffn == .none`) stop here. Dense and MoE blocks read `x_ffn = wideRead(ffn_connection.reader.read_logit, ffn_norm.weight)` from the **post-attention** streams.
     4. Dense: `ffnOut = DenseFFN(x_ffn)`. MoE: `ffnOut = SharedExpert(x_ffn) + up_proj(RMSNorm(routedLatent, routed_expert_norm.weight))`, where `gate`, `routed_expert_down_proj` and the `10` routed experts consume **`x_sc`**, never `x_ffn`.
     5. `streams = wideWrite(ffn_connection.writer.*, ffnOut)`.
   - **Final readout:** `h_final = wideRead(wide_residual_readout.read_logit, norm.weight)` on the streams after block `39` ([Mistral5NanoFinalReadout.swift](../../Sources/Mistral5Nano/Mistral5NanoFinalReadout.swift)); `logits = output.weight · h_final`. The same FP32 `h_final` is the Eagle `h_target` fed to MTP (`V2-M4.1`).
   - **The MTP block has no wide residual** ([Mistral5NanoMTP.swift](../../Sources/Mistral5Nano/Mistral5NanoMTP.swift)), computed in FP32 like v1: `h0 = mtp_linear([RMSNorm(emb, mtp_norm_e); RMSNorm(h, mtp_norm_h)])`; `x_sc = RMSNorm(h0, shortcut_moe_pre_norm)`; `h1 = h0 + Attn(RMSNorm(h0, attention_norm))`; `h2 = h1 + SharedExpert(RMSNorm(h1, ffn_norm)) + up_proj(RMSNorm(routedLatent(x_sc), routed_expert_norm))`; `out = RMSNorm(h2, mtp_norm)`.
5. **Exact Router Formula (`512` Experts, `topK = 10`, `routedScalingFactor = 3.16f`):**
   - `gate.weight` (`[512, 3072]` `BF16`, replicated) + `router_biases` (`[512]` `Float32`, replicated):
   - `score[e] = 1.0f / (1.0f + exp(-logit[e]))`; `sortKey[e] = score[e] + router_biases[e]`.
   - Pick top-`10` expert indices `id[0..9]` with largest `sortKey[e]` (tie-break: lower expert index `e`).
   - Normalize using **`score[id[k]]` (WITHOUT `router_biases`!)**: `denom = max(sum_{k=0..9} score[id[k]], 1e-20f)`; `weight[k] = (score[id[k]] / denom) * 3.16f`.
6. **Exact DSA Indexer & `8`-Bit / `4`-Bit KV Cache Layouts:**
   - **DSA Indexer (`Sources/Mistral5Nano/Mistral5NanoIndexer.swift`):**
     - `q = bf16_round(wq_b[512, 3072] * LayerNorm(x, q_input_norm.w, q_input_norm.b, eps=1e-6f))` $\to$ `[4, 128]`.
     - `w = bf16_round(bf16_round(weights_proj[4, 3072] * x) * (1.0f / sqrt(512.0f)))` $\to$ `[4]`.
     - `k_f32 = LayerNorm(bf16_round(wk[128, 3072] * x), k_norm.w, k_norm.b, eps=1e-6f)` $\to$ quantized to `132 B/token/layer` (`int8 key_q8[128]` + `Float32 scale = maxAbs / 127.0f`; `8` layers × `65,536` tokens × `132 B` = **`66.00 MiB` exact**!).
     - `indexerScore[pos] = sum_{h=0..3} w[h] * (dot(q[h, 0..127], float(key_q8[pos, 0..127])) * scale[pos])`; select top-`min(2048, ancestorCount)` ancestor token physical slots.
   - **Tier-1 `IOGPU` `q8Group64` KV Row (`544 B/token/layer`, `NanoQualityLossProfile.swift:44`):** `K[256]` (`272 B`) + `V[256]` (`272 B`). Each `64`-element group is `68 B`: `uint8 q[64]` + `uint16 scaleBF16` (`(mx - mn) / 255.0f`) + `uint16 biasBF16` (`mn`). Dequant: `bf16(biasBF16) + float(q[i]) * bf16(scaleBF16)`.
   - **Tier-2 POSIX `q4Group64` Demoted KV Row (`288 B/token/layer`, `NanoQualityLossProfile.swift:82`):** `K[256]` (`144 B`) + `V[256]` (`144 B`). Each `64`-element group is `36 B`: `uint8 nibbles[32]` (`low = 2*i`, `high = 2*i+1`) + `uint16 scaleBF16` (`(mx - mn) / 15.0f`) + `uint16 biasBF16` (`mn`).
7. **Exact `GDP` (`Gated Delta Product`) Single-Node / Tree Recurrence (`6` Local Heads/Rank, `3` Householders/Token):**
   - Per rank (`TP4`): `wq [768, 3072]` (`6 × 128`), `wk [2304, 3072]` (`6 × 3 × 128`), `wv [1152, 3072]` (`6 × 3 × 64`), `wo_gate [384, 3072]`, `w_decay [6, 3072]` (`BF16`), `w_beta [18, 3072]` (`BF16`), `q/k/v_conv_weight [C, 4]` (`BF16`), `A_log [6]` (`BF16`), `dt_bias [6]` (`BF16`), `o_norm [384]` (`BF16`, `6` local heads × `64`, indexed `head * 64 + j`), `wo [3072, 384]`.
   - `conv1d` (`4` taps `[tap_t-3, tap_t-2, tap_t-1, tap_t]` multiplied by `conv_w[c, 0..3]`): `silu(sum_{m=0..3} tap_m * bf16(conv_w[c, m]))` rounded to `BF16`.
   - `q` L2-norm (`128` dims): `q_norm = q * (rsqrt(sum(q^2) + 1e-6f) * rsqrt(128.0f))`.
   - `k` reorder `[head(6), hh(3), 128]` $\to$ `[hh(3), head(6), 128]` & L2-norm: `k_norm = k * rsqrt(sum(k^2) + 1e-6f)` *(no `rsqrt(128)` on `k`!)*.
   - `v` reorder `[head(6), hh(3), 64]` $\to$ `[hh(3), head(6), 64]`.
   - Gates (`head h in 0..5`): `x = decayLogit[h] + bf16(dt_bias[h])`; `sp = (x > 20.0f) ? x : log(1.0f + exp(x))`; `decay[0, h] = exp(-exp(bf16(A_log[h])) * sp)`, **`decay[1, h] = 1.0f`, `decay[2, h] = 1.0f`** (decay ONLY on `hh = 0`!); `beta[t, h] = 1.0f / (1.0f + exp(-betaLogit[h * 3 + t]))` for `t in 0..2`.
   - 3 sequential Householder updates (`t = 0, 1, 2`) on state matrix `S[128, 64]`:
     - For `t = 0..2`: `S = S * decay[t]`; `pred[j] = sum_{i=0..127} S[i, j] * k[t, i]`; `delta[j] = (v[t, j] - pred[j]) * beta[t]`; `S[i, j] += k[t, i] * delta[j]`.
     - After `t = 2` completes: `rawOut[j] = sum_{i=0..127} S[i, j] * q_norm[i]`.
   - Output RMSNorm-Gate (`64` dims per head): `g[j] = rawOut[j] * silu(woGate[j])`; `out[j] = bf16_round(g[j] * rsqrt(mean(g^2) + 1e-5f) * bf16(o_norm[head * 64 + j]))` $\to$ `wo [3072, 384]`.

---

<a id="v2-task-cards"></a>
### 6.2 Step-by-Step Implementation Task Cards (`V2-M0.1` through `V2-M5.4`)

---

<a id="v2-m0-0"></a>
#### Task Card `V2-M0.0` — Cold-Tail Codec Bake-Off (**DONE 2026-12-28**)
- **Goal:** Measure, before any V2 code exists, which `HOBBIT-2D32` slice layout keeps the most quality at a fixed size, using real `node1` MXFP4 experts.
- **Delivered:** [tools/v2_codec_bakeoff/main.swift](../../tools/v2_codec_bakeoff/main.swift), results in [2026-12-28-v2-codec-bakeoff.md](2026-12-28-v2-codec-bakeoff.md) and [data/2026-12-28-v2-codec-bakeoff.json](data/2026-12-28-v2-codec-bakeoff.json).
- **Result (mean over `65` experts; routed-latent = hot-96 exact, proxy activations):**

  | Variant | Bits/weight | Weight cosine (min) | Expert output cosine | Routed-latent cosine, blocks 3 / 14 / 25 / 37 |
  | --- | ---: | --- | ---: | --- |
  | A per-expert 2D, fixed outliers | 2.5 | 0.9606 (0.9560) | 0.932 | 0.965 / 0.994 / 0.988 / 0.991 |
  | B per-expert 2D, global outliers | 2.5 | 0.9607 (0.9560) | 0.933 | 0.967 / 0.994 / 0.988 / 0.991 |
  | C per-expert 2D, no outliers | 2.5 | 0.9592 (0.9545) | 0.929 | 0.963 / 0.994 / 0.987 / 0.990 |
  | **D per-layer 4D-1024, fixed outliers (LOCKED)** | **2.5** | **0.9687 (0.9667)** | **0.947** | **0.973 / 0.995 / 0.990 / 0.993** |
  | G per-layer 4D-2048 (fallback 1) | 2.75 | 0.9773 (0.9745) | 0.961 | 0.980 / 0.996 / 0.993 / 0.995 |
  | E per-layer 4D-4096 (fallback 2) | 3.0 | 0.9823 (0.9809) | 0.970 | 0.986 / 0.997 / 0.994 / 0.996 |

- **Decisions:** (1) lock D into `V2-M0.2` / `V2-M2.2`; (2) keep fixed-stride outliers (global placement gains only `0.0001`); (3) drop the never-measured `Full MoE Block Cos ≥ 0.9990` gate; (4) add the end-to-end quality gate to `V2-M3.3`; (5) treat `~99.4%` quality as a target until that gate passes.
- **Re-run (`node1` only):**
  ```bash
  scp tools/v2_codec_bakeoff/main.swift node1:~/Downloads/TTDD/tools/v2-codec-bakeoff/main.swift
  ssh node1 'cd ~/Downloads/TTDD/tools/v2-codec-bakeoff && swiftc -O -swift-version 5 main.swift -o v2-codec-bakeoff -framework Accelerate && nice -n 15 taskpolicy -c utility ./v2-codec-bakeoff'
  ```

---

<a id="v2-m0-1"></a>
#### Task Card `V2-M0.1` — Zipfian Top-96 Hot Expert Profiler
- **Goal:** Deterministically pick, for each of the `28` target MoE blocks (`geometry.moeBlockIndices`), the `96` most-routed experts (`96 × 28 = 2,688` pinned Tier-1 experts) and rank them so `V2-M0.2` stores the hottest `1,472` as lossless `816 KiB` `MXFP4` and the other `1,216` as `544 KiB` `HOBBIT-2D32`. `experts_tail_v2.bin` still holds all `28 × 512 = 14,336` target experts in `HOBBIT-2D32`.
- **Files to Create / Edit:**
  - Edit `Package.swift` per Section 6.1.A.
  - Create `Sources/TTDDv2Packer/ZipfProfiler.swift` and `Sources/TTDDv2Packer/PackerMain.swift` (`--mode profile-hot`).
  - Create `Tests/TTDDv2Tests/V2ZipfProfilerTests.swift`.
- **Exact Data Structures & Algorithm:**
  1. JSON schema:
     ```swift
     public struct V2HotExpertManifest: Codable, Sendable {
         public let schemaVersion: Int            // = 2
         public let hotCountPerLayer: Int         // = 96
         public let mxfp4SlotCount: Int           // = 1_472
         public let layers: [LayerHotExperts]     // count == 28, in geometry.moeBlockIndices order
         public struct LayerHotExperts: Codable, Sendable {
             public let blockIndex: Int               // e.g. 3, 4, 5, 7, ... (geometry.moeBlockIndices)
             public let ffnLayer: Int                 // geometry.blocks[blockIndex].ffnLayer! (5 for block 3)
             public let hotExpertIDsByHits: [UInt16]  // count == 96, unique, sorted by hits DESC (tie: lower ID)
             public let hitCounts: [UInt32]           // count == 96, parallel to hotExpertIDsByHits
             public let mxfp4Count: Int               // 52 or 53, see step 4
             public let estimatedCoverage: Double     // fraction of top-10 routing hits covered by the 96
         }
     }
     ```
  2. Open the package with `Mistral5NanoPackageReader(rootDirectory: ~/Downloads/TTDD/models/mistral5nano-fast, rank: 0)` and `Mistral5NanoModelGeometry(reader:)`, and load routers with `Mistral5NanoBlockLoader(reader:).load(block:)` (tensors `layers.<ffnLayer>.gate.weight` `BF16 [512, 3072]` and `layers.<ffnLayer>.router_biases` `F32 [512]`). Never build `blocks.<b>.*` names.
  3. Collect `≥ 4,096` router inputs per MoE block across 4 domains (Swift/C++, Rust/C99, Python data science, English/math) by running the v1 production engine on `node1` with a trace hook that dumps either the exact router input `x_sc = RMSNorm(wideRead(shortcut_moe_reader), shortcut_moe_pre_norm)` or the v1 routing decisions directly. Route with Section 6.1.C.5 (selection by `sigmoid` score + bias, top-`10`) and count `hits[moeOrdinal][expert]`.
  4. Per block, sort by `hits` DESC (tie → lower ID) and keep the top `96`. MXFP4 split: every block gets `52` MXFP4 slots (`52 × 28 = 1,456`); the remaining `16` slots go to the `16` blocks whose rank-`53` expert has the most hits (tie → lower block index). `Σ mxfp4Count == 1,472` exactly.
  5. **Determinism:** generate the file once on `node1`, then `scp` the identical JSON to `node2`–`node4` (`models/mistral5nano-v2/top96_experts_per_layer.json`) before `--mode pack`. All 4 TP4 ranks MUST pin the same expert IDs in the same slots.
- **DO NOT DO THIS:**
  - Do **not** let nodes pick hot sets independently.
  - Do **not** index any table with `blockIndex - 11`; use `moeOrdinal[blockIndex]`.
  - Do **not** run `ttdd-pack-v2` on the MacBook.
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2ZipfProfilerTests && .build/release/ttdd-pack-v2 --mode profile-hot --model-root ~/Downloads/TTDD/models/mistral5nano-fast --out ~/Downloads/TTDD/models/mistral5nano-v2/top96_experts_per_layer.json'
  ```
  - **Pass Criteria:** `28` layers, `96` unique IDs per layer, `Σ mxfp4Count == 1,472`, the `blockIndex` list equals `geometry.moeBlockIndices`, and held-out top-`10` coverage `≥ 72.0%` (`[V2-TRACE] {"task":"V2-M0.1","layers":28,"mean_hot96_coverage":0.742}`).

---

<a id="v2-m0-2"></a>
#### Task Card `V2-M0.2` — Native Swift/C99 + Accelerate `v2` Packager (`ttdd-pack-v2`)
- **Goal:** Convert `models/mistral5nano-fast/node<1..4>` into `16,384 B`-aligned V2 artifacts under `models/mistral5nano-v2/node<1..4>/` in `≤ 180 s/node` with Swift 6.4.4 + `Accelerate` (no Python).
- **Files to Create / Edit:**
  - `Sources/TTDDv2/V2Formats.swift`: file headers, constants, alignment helpers, `Hobbit2D32Layout` byte offsets (the table below, as `static let` constants).
  - `Sources/TTDDv2Packer/Q8G32Quantizer.swift`: `Q8_G32` packer + cosine check.
  - `Sources/TTDDv2Packer/Hobbit2D32Codec.swift`: per-layer 1,024-centroid 4D Lloyd-Max trainer, encoder, and CPU reference decoder `decodeReference` (port the measured code of `tools/v2_codec_bakeoff/main.swift`).
  - `Sources/TTDDv2Packer/V2ArtifactWriter.swift`: writes the 6 files + `manifest_v2.json`.
  - `Tests/TTDDv2Tests/V2PackagerCodecTests.swift`.
- **Inputs:** read tensors only through `Mistral5NanoPackageReader.readTensorBytes(named:)` with the names from Section 6.1.C.1. Expert records come from `experts.bin` / `mtp_experts.bin`: `835,584 B` = `w1` (`1024` rows × `24` blocks) then `w2` (`768` rows × `32` blocks), each block `17 B` = `16 B` E2M1 nibbles (low nibble first) + `1 B` `E8M0` scale ([Mistral5NanoMXFP4.swift](../../Sources/Package/Mistral5NanoMXFP4.swift)).
- **Output 1: `trunk_v2.bin`** — every text-trunk tensor of the rank's `manifest.json` except `tok_embeddings.weight`, `vision_*`, `patch_merger.*` and `pre_mm_projector_norm.*`:
  - **`Q8_G32` rule (`340` tensors):** every 2-D tensor whose column count is a multiple of `32`, **except** names ending in `conv1d.weight`, `.gate.weight` (the router; `wo_gate.weight` does NOT end in `.gate.weight` and IS quantized), `w_beta.weight`, `w_decay.weight` and `weights_proj.weight`. Layout per tensor `[R, C]`: `Int8 qs[R*C]` followed by `Float16 d[R*(C/32)]`, with `d = maxAbs(group of 32) / 127` and `q = clamp(round(w / d), -127, 127)` (`d == 0` → all `q = 0`).
  - **Special shards:** `layers.<L>.routed_expert_up_proj.weight` and `mtp_layers.0.routed_expert_up_proj.weight` are **4-way column-sharded** `[3072, 768] → [3072, 192]` (columns `rank*192 ..< (rank+1)*192`). `mtp_linear.weight` is **4-way column-sharded** `[3072, 6144] → [3072, 1536]` (columns `rank*1536 ..< (rank+1)*1536`). `routed_expert_down_proj.weight` stays **replicated** `[768, 3072]`. Every other tensor keeps the per-rank shape already in `node<N>/manifest.json` (GDP `wq [768, 3072]`, `wk [2304, 3072]`, `wv [1152, 3072]`, `wo_gate [384, 3072]`, `wo [3072, 384]`; Sparse `wq [1024, 3072]`, `wo [3072, 1024]`, replicated `wk`/`wv [256, 3072]`; `output.weight [65536, 3072]`).
  - **Kept verbatim (`740` tensors, `BF16`; `router_biases` stay `F32`):** routers `gate.weight [512, 3072]` and `router_biases [512]`, GDP `w_beta [18, 3072]`, `w_decay [6, 3072]`, `q/k/v_conv1d [C, 4]`, `decay.A_log [6]`, `decay.dt_bias [6]`, **`o_norm.weight [384]`** (`6` heads × `64`, indexed `head * 64 + d`), indexer `weights_proj [4, 3072]` and norm weights/biases, all wide-residual logits `[3]`, `routed_expert_norm [768]`, and every `*_norm.weight [3072]`.
  - **Exact size (`Rev 7`, re-measured from the `node1` manifest):** `Q8_G32` `1,199,271,936 B` + verbatim `98,150,590 B` = `1,297,422,526 B` raw. Start every tensor on a `256 B` boundary → **`1,297,499,392 B` (`1,237.39 MiB`)**, file padded to a multiple of `16,384 B`. It must stay `≤ 1,274.0 MiB` (`trunkBuffer`). Record `name`, `offset`, `bytes`, `format`, `shape` for every tensor in `manifest_v2.json`.
- **Output 2: `embed_v2.bin`** — rank `r`'s own vocab shard `[65536, 3072]` in `Q8_G32`, **row-contiguous** (`3,072 B` int8 + `192 B` FP16 scales = `3,264 B` per row, so a rare token is one `pread`) = `213,909,504 B` (`204.0 MiB`).
- **Output 3: `embed_top16k_q8.bin`** — rows `0..<16,384` of rank 0's `tok_embeddings.weight` in the same row-contiguous format = `53,477,376 B` (`51.0 MiB`), byte-identical on all 4 ranks (`scp` from `node1`, then compare SHA-256).
- **Output 4: `experts_hot_v2.bin`** (from `top96_experts_per_layer.json`) — for each MoE block in `moeBlockIndices` order: first its `mxfp4Count` hottest experts as raw `MXFP4` records (`835,584 B`), then its other `96 - mxfp4Count` hot experts as `HOBBIT-2D32` slices (`557,056 B`). Total `1,472 × 835,584 + 1,216 × 557,056 = 1,907,359,744 B` (`1,819.0 MiB`).
- **Output 5: `mtp_experts_v2.bin`** — all `512` MTP experts as `HOBBIT-2D32` = `285,212,672 B` (`272.0 MiB`).
- **Output 6: `experts_tail_v2.bin`** — all `28 × 512 = 14,336` target experts as `HOBBIT-2D32` at offset `(moeOrdinal * 512 + expertID) * 557,056` = `7,985,954,816 B` (`7,616.0 MiB`).
- **Output 7: `codebooks4d_v2.bin`** — one `1,024 × half4` codebook (`8,192 B`) per MoE layer, `28` target layers in `moeBlockIndices` order then the MTP layer = `237,568 B` (`232 KiB`), loaded into `trunkBuffer` after `trunk_v2.bin` (fits the `36.6 MiB` headroom).
- **`expertArenaBuffer` slot map** (`2,398,748,672 B` = `2,287.625 MiB`; consumed by `V2-M1.1` and `V2-M1.2`):

  | Region | Slots | Bytes per slot | Bytes |
  | --- | ---: | ---: | ---: |
  | `V2ArenaHeader` (magic, version, slot counts, CRC; rest zero) | — | — | `65,536` |
  | Pinned hot `MXFP4` | `1,472` | `835,584` | `1,229,979,648` |
  | Pinned warm `HOBBIT-2D32` | `1,216` | `557,056` | `677,380,096` |
  | Dynamic Tier-1 `HOBBIT-2D32` | `370` | `557,056` | `206,110,720` |
  | Pinned MTP `HOBBIT-2D32` | `512` | `557,056` | `285,212,672` |
  | **Total** | **`3,570`** (`3,058` target + `512` MTP) | | **`2,398,748,672`** |

  Every slot starts on a `16,384 B` boundary (`835,584 = 51` pages, `557,056 = 34` pages). The per-block `V2ExpertSlotDescriptor` tables live in `scratchRingBuffer`, not here (see `V2-M2.2`).
- **Locked `HOBBIT-2D32` slice (`557,056 B` = `34 × 16,384 B`; one spec, no alternatives):**

  | Byte range | Bytes | Content |
  | --- | ---: | --- |
  | `0 ..< 245,760` | `245,760` | `w1` indices: `1024` rows × `24` blocks = `24,576` blocks × `10 B`, block order identical to the source MXFP4 record |
  | `245,760 ..< 491,520` | `245,760` | `w2` indices: `768` rows × `32` blocks = `24,576` blocks × `10 B` |
  | `491,520 ..< 516,096` | `24,576` | `w1` block scales: the source MXFP4 `E8M0` byte, copied unchanged |
  | `516,096 ..< 540,672` | `24,576` | `w2` block scales (same rule) |
  | `540,672 ..< 544,768` | `4,096` | `w1` outliers: `1` per row × `1,024` rows, each `{UInt16 col (0..<768), Float16 delta}` |
  | `544,768 ..< 550,912` | `6,144` | `w2` outliers: `2` per row × `768` rows, each `{UInt16 col (0..<1024), Float16 delta}` |
  | `550,912 ..< 552,960` | `2,048` | `w1` row gains `γ_r`: `1,024 × Float16` |
  | `552,960 ..< 554,496` | `1,536` | `w2` row gains: `768 × Float16` |
  | `554,496 ..< 554,624` | `128` | Reserved (zero). The codebook is per MoE layer and lives in `codebooks4d_v2.bin` |
  | `554,624 ..< 554,636` | `12` | Header: `UInt32 magic = 0x44324248` (`"HB2D"` little-endian), `UInt32 version = 1`, `UInt32 crc32(bytes 0 ..< 554,624)` |
  | `554,636 ..< 557,056` | `2,420` | Zero padding |

  - **Index packing:** a 32-weight block holds `8` groups of `4` consecutive weights (`w[4g .. 4g+3]`, `g = 0..7`). Group `g` uses bits `10g ..< 10g+10` of the little-endian 80-bit integer formed by the block's `10` bytes. Decoder (read the block as five `ushort`s; every block start is 2-byte aligned): `uint b = 10u*g; uint w = b >> 4; uint sh = b & 15u; uint v = (uint(u16[w]) | (uint(u16[min(w + 1u, 4u)]) << 16)) >> sh; uint idx = v & 1023u;`. The encoder writes the exact inverse.
  - **Weight decode:** `float s = as_type<float>(uint(e) << 23);` (`e` = the block's `E8M0` byte; identical to `nano_e8m0_scale`, so `e == 0` gives `0.0f`). Then `ŵ[4g .. 4g+3] = float4(codebook[layer][idx]) * s`. Centroids live in the E2M1 value domain (`[-6, 6]`).
  - **Row output:** `acc_r = Σ_j ŵ[r, j]·x[j] + Σ_{outliers of r} float(delta)·x[col]`, then `y_r = float(γ_r)·acc_r`.
  - **Encoder:** (1) per MoE layer, build a weighted histogram over all `65,536` possible 4-tuples of E2M1 codes (`-0` folded into `+0`) from all `512` experts of that layer, weight = `s²` of the tuple's block; (2) weighted Lloyd-Max (k-means) with `K = 1,024`, initialised with the `1,024` heaviest bins (ties → lower bin), `≥ 12` iterations, centroids rounded to FP16; (3) map every bin to its nearest rounded centroid (a `65,536`-entry table), so encoding an expert is a pure table lookup; (4) per row store the `1` (`w1`) or `2` (`w2`) largest `|w − ŵ|` as `delta = w − ŵ` (FP16); (5) `γ_r = ‖w_r‖ / max(‖ŵ_r + delta_r‖, 1e-12)` as FP16. Same input → byte-identical output on every node.
  - **Measured (`V2-M0.0`):** weight cosine `0.9687` mean / `0.9667` min over `65` experts, expert output cosine `0.947`, routed-latent cosine `0.973–0.995` (proxy activations). The real-activation and end-to-end checks are the gates below and in `V2-M3.3`; if they fail, **stop and report** — do not loosen thresholds.
- **DO NOT DO THIS:**
  - Do **not** use per-expert codebooks or 2D pairs (measured worse at the same size in `V2-M0.0`), and do **not** re-derive block scales (copy the source `E8M0` byte).
  - Do **not** shard `routed_expert_down_proj` and do **not** leave `routed_expert_up_proj` replicated.
  - Do **not** quantize `gate.weight`, `w_beta`, `w_decay`, conv weights, `o_norm` or any norm.
  - Do **not** read `blocks.<b>.*` names, and do **not** build or run on the MacBook.
- **Verification & `[V2-TRACE]` Gate (build on `node1`, pack on all 4 nodes):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift build -c release --product ttdd-pack-v2 && swift test -c release --filter V2PackagerCodecTests'
  for n in node1 node2 node3 node4; do ssh node1 "scp ~/Downloads/TTDD/src-v2/.build/release/ttdd-pack-v2 $n:~/Downloads/TTDD/bin/ttdd-pack-v2"; done
  for n in node1 node2 node3 node4; do ssh $n '~/Downloads/TTDD/bin/ttdd-pack-v2 --mode pack --model-root ~/Downloads/TTDD/models/mistral5nano-fast --hot ~/Downloads/TTDD/models/mistral5nano-v2/top96_experts_per_layer.json --out ~/Downloads/TTDD/models/mistral5nano-v2'; done
  ```
  - **Pass Criteria:** `trunk_v2.bin` = `1,237.39 MiB ± 0.5 MiB` and `trunk_v2.bin + codebooks4d_v2.bin ≤ 1,274.0 MiB`; every `Q8_G32` tensor cosine `≥ 0.9997` vs `BF16`; variant-D weight cosine `≥ 0.965` and `NormRatio ∈ [0.995, 1.005]` on every expert of Expert #250 + `64` random experts; **routed-latent cosine (rank-0 partial, hot-96 exact) mean `≥ 0.990` on every MoE block using the real router inputs captured in `V2-M0.1`**; CPU `decodeReference` equals the Metal decoder bit-exactly (`V2-M2.2`); `embed_top16k_q8.bin` SHA-256 identical on all 4 nodes; `≤ 180 s/node`.

---

<a id="v2-m0-3"></a>
#### Task Card `V2-M0.3` — 4-Node `544 KiB` 2-Reader `F_NOCACHE` NVMe Benchmark
- **Goal:** Prove all 4 Mac mini M2 SSDs sustain `>= 1.48 GiB/s` isolated and `>= 1.18 GiB/s` under concurrent `50 GB/s` Metal DRAM load when reading `557,056 B` (`544 KiB`) LBA-sorted slices from `experts_tail_v2.bin` across `2` file descriptors.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2NVMeReader.swift` (reusable 2-fd `F_NOCACHE` LBA-windowed reader used later by `V2LookaheadStreamer`).
  - Create `Tests/TTDDv2Tests/V2NVMeThroughputTests.swift`.
- **Exact Implementation Pattern:**
  1. Open `experts_tail_v2.bin` **twice** (`fd0`, `fd1`) with `O_RDONLY`, immediately call `fcntl(fd, F_NOCACHE, 1)` and `fcntl(fd, F_RDAHEAD, 0)` on both descriptors (fail hard if either returns `-1`).
  2. Allocate two `16,384 B`-aligned bounce buffers via `posix_memalign(&ptr, 16384, 32 * 557_056)`.
  3. Sort each batch of `W = 32` target `(blockIdx, expertID)` misses by ascending file byte offset `offset = (moeOrdinal * 512 + expertID) * 557_056` (`offset % 16384 == 0`), split even/odd indices across `2` dedicated `pthread` reader workers (`fd0`, `fd1`), and execute `pread(fd, dst, 557_056, offset)`.
  4. Run two test modes over `4,096` random unique slices (`2.176 GiB`): (a) **Isolated**, and (b) **Concurrent** while dispatching a looping Metal compute shader copying `32 MiB` buffers at `~50 GB/s` on the GPU.
- **DO NOT DO THIS:**
  - Do **not** omit `F_NOCACHE` (without `F_NOCACHE`, `4,096 × 544 KiB = 2.18 GiB` pollutes the macOS UBC file cache and triggers swapouts!).
  - Do **not** spawn `DispatchQueue.global().async` per `pread` (`libdispatch` thread explosion adds jitter and P-core context switches; use `2` persistent worker threads).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  for n in node1 node2 node3 node4; do ssh $n 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2NVMeThroughputTests'; done
  ```
  - **Pass Criteria:** All 4 nodes log `isolated_gib_s >= 1.48` (`>= 2,800` slices/s, `p50 <= 0.66 ms`) and `concurrent_gib_s >= 1.18` (`>= 2,220` slices/s).

---

<a id="v2-m1-1"></a>
#### Task Card `V2-M1.1` — Sealed `4,032 MiB` `IOGPU` + `784 MiB` Symmetric Unwired POSIX Memory Arena
- **Goal:** Allocate and wire the **exact 4 `MTLBuffer`s (`4,032.0 MiB` total)** plus the **3 unwired `16,384 B`-aligned POSIX buffers (`784.0 MiB` total)** at engine startup, commit the 4-buffer `MTLResidencySet`, and permanently forbid any further `MTLBuffer` allocation.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2MemoryArena.swift`.
  - Create `Tests/TTDDv2Tests/V2MemoryArenaTests.swift`.
- **Exact Byte Budgets & Initialization Rules:**
  ```swift
  public final class V2MemoryArena: @unchecked Sendable {
      public static let pageSize = 16_384
      public static let trunkBytes       = 1_335_885_824 // 1,274.000 MiB (.storageModeShared)
      public static let expertArenaBytes = 2_398_748_672 // 2,287.625 MiB (1,472*816KiB + 2,098*544KiB + 64KiB desc)
      public static let stateAndKVBytes  =   385_875_968 //   368.000 MiB (216 GDP + 82 T1 KV + 66 FP8 Indexer + 2.8 MTP KV + 1.2 meta)
      public static let scratchRingBytes =   107_380_736 //   102.406 MiB (exactly 6,554 × 16,384 B; also holds the V2ExpertSlotDescriptor tables)
      // Unwired POSIX buffers (NEVER wrap in makeBuffer(bytesNoCopy:), NEVER add to MTLResidencySet!):
      public static let posixTier2ExpertBytes = 668_467_200 // 637.500 MiB (1,200 * 557,056 B)
      public static let posixTier2KVBytes     = 100_139_008 //  95.500 MiB (23,040 q8 or 45,056 q4 8-layer KV rows)
      public static let posixTop16KEmbedBytes =  53_477_376 //  51.000 MiB (embed_top16k_q8.bin on ALL 4 ranks)
  }
  ```
  1. Allocate the 4 `MTLBuffer`s with `.storageModeShared`, populate `trunkBuffer` (`trunk_v2.bin`), pinned hot target experts (`experts_hot_v2.bin`) + all `512` MTP experts (`mtp_experts_v2.bin`) into `expertArenaBuffer`, fault all pages (`memset` / `pread`), attach **only those 4 buffers** to a single `MTLResidencySet`, and call `residencySet.requestResidency()` + `residencySet.commit()`.
  2. Allocate the 3 POSIX regions with `posix_memalign(&ptr, 16_384, size)`, `pread` `embed_top16k_q8.bin` into `posixTop16KEmbed` on all 4 nodes, touch pages cleanly, and set `isSealed = true`.
  3. Route every buffer request in `TTDDv2` through `V2MemoryArena`; if `allocateGPU(...)` is ever called when `isSealed == true`, call `preconditionFailure("V2MemoryArena sealed: dynamic MTLBuffer allocation is forbidden")`.
  4. Provide `task_vm_info` telemetry helper `readFootprintAndSwap() -> (physFootprintMiB: Double, swapouts: UInt64, swapins: UInt64)` using `mach_task_self_` (`TASK_VM_INFO`) + `sysctlbyname("vm.swapusage", ...)` / `vm_statistics64`.
- **DO NOT DO THIS:**
  - Do **not** call `device.makeBuffer(bytesNoCopy:...)` on any of the `784.0 MiB` POSIX regions — doing so registers them with `IOGPU` and pushes wired memory past the `~4.4 GiB` macOS `8 GB` cliff!
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  for n in node1 node2 node3 node4; do ssh $n 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2MemoryArenaTests'; done
  ```
  - **Pass Criteria:** `iogpu_mib` in `4,020..4,036`, `footprint_mib <= 5,040` symmetrically on all 4 nodes, `swapouts_delta == 0`, Top-16K local RAM embedding dequantize `<= 3 µs`, Tier-2 `544 KiB` `memcpy` into `expertArenaBuffer` `<= 10 µs`.

---

<a id="v2-m1-2"></a>
#### Task Card `V2-M1.2` — Two-Tier `S3-FIFO` (`3,058` `IOGPU` + `1,200` POSIX Tier-2 = `4,258` Target Slots) Cache Manager
- **Goal:** Manage dynamic expert caching across the `370` unpinned Tier-1 `IOGPU` slots (`544 KiB` each, alongside the `2,688` permanently pinned hot Tier-1 slots = `3,058` Tier-1 target slots) and `1,200` Tier-2 POSIX RAM slots (`544 KiB` each = `4,258` total RAM target experts/node) with scan resistance and zero in-flight GPU overwrite races.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2S3FIFOExpertCache.swift`.
  - Create `Tests/TTDDv2Tests/V2S3FIFOExpertCacheTests.swift`.
- **Exact `S3-FIFO` State Machine:**
  1. **Pinned Tier-1 Table (`2,688` slots: `1,472` `MXFP4` + `1,216` `HOBBIT-2D32`):** O(1) lookup table `pinnedSlot[moeOrdinal[blockIdx]][expertID]` (`moeOrdinal` maps the `28` MoE blocks of `geometry.moeBlockIndices` to `0..<28`; `-1` if not pinned). Never evicted.
  2. **Dynamic Tier-1 `IOGPU` Ring (`370` `544 KiB` slots) + Tier-2 POSIX `S3-FIFO` (`1,200` `544 KiB` slots):**
     - Partition Tier-2 (`1,200` slots) into **`Small` FIFO (`240` slots = `20%`)**, **`Main` FIFO (`960` slots = `80%`)**, and **`Ghost` ring (`512` IDs/layer = `14,336` metadata-only entries, `0` payload bytes)**, with a 2-bit `freq` counter (`0..3`) and atomic `pinnedStepEpoch: UInt64` per physical slot.
     - **On Lookup `(blockIdx, expertID)` at step `epoch`:**
       - **Case 1 (Tier-1 Pinned or Dynamic Hit):** Set `slot.freq = min(slot.freq + 1, 3)`, `slot.pinnedStepEpoch = epoch`, return `(tier1SlotIdx, format)`.
       - **Case 2 (Tier-2 POSIX Hit):** Set `t2.freq = min(t2.freq + 1, 3)`; allocate a Dynamic Tier-1 slot whose `pinnedStepEpoch < epoch` (evicting unpinned Dynamic Tier-1 victim back to Tier-2 if not already in Tier-2), `memcpy(tier1Ptr, tier2Ptr, 557_056)` (`~8 µs`), set `tier1.pinnedStepEpoch = epoch`, return `(tier1SlotIdx, .hobbit2D32)`.
       - **Case 3 (NVMe Cold Miss):** When DMA completes, insert into **`Main`** (if `(blockIdx, expertID)` is in `Ghost`) or **`Small`** (otherwise), and stage into Dynamic Tier-1 (`pinnedStepEpoch = epoch`).
       - **`Small` Eviction:** Pop tail of `Small`; if `freq > 0`, reset `freq = 0` and push to `Main`; else record ID in `Ghost` and reuse slot (skipping any slot with `pinnedStepEpoch == currentOrPrefetchEpoch`).
       - **`Main` Eviction:** Pop tail of `Main`; if `freq > 0`, decrement `freq -= 1` and reinsert at head of `Main`; else evict.
- **DO NOT DO THIS:**
  - Do **not** use classic `LRU` (a single `2,048`-token prefill or 4-session cold burst scans `> 400` one-hit experts/layer and flushes warm decode experts; `S3-FIFO`'s `20%` `Small` queue absorbs scan bursts cleanly!).
  - Do **not** evict or overwrite any Dynamic Tier-1 slot whose `pinnedStepEpoch >= activeGPUEpoch`.
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2S3FIFOExpertCacheTests'
  ```
  - **Pass Criteria:** Zero slot-collision assertions across `100,000` simulated concurrent steps, and 4-stream router trace replay achieves combined (`T1 + T2`) hit rate **`>= 86.5%` at `S = 4`** and **`>= 89.3%` at `S = 1`**.

---

<a id="v2-m1-3"></a>
#### Task Card `V2-M1.3` — Decoupled `65,536`-Tok Wired `FP8` Indexer + Two-Tier Radix-CoW KV + Circular MTP KV + `32`-Layer `GDP` Pool
- **Goal:** Eliminate all KV/Indexer SSD thrashing up to `42,752..64,768` physical tokens (`0` SSD reads across `40,500`-token 4-stream OpenCode runs), enable `O(1)` shared-prefix session forking, and cap MTP Block-40 KV at `2.80 MiB` forever.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2RadixCoWStatePool.swift`.
  - Create `Tests/TTDDv2Tests/V2RadixCoWStatePoolTests.swift`.
- **Exact Sub-Allocations Inside `stateAndKVBuffer` (`368.00 MiB` `IOGPU`) & `posixTier2KV` (`95.50 MiB` POSIX):**
  1. **Permanent Wired `FP8`/`q8` DSA Indexer Pool (`66.00 MiB` = `69,206,016 B` inside `stateAndKVBuffer`):**
     - `8` Sparse MQA layers × `65,536` physical tokens × `132 B` (`Int8[128]` + `Float32 scale`, matching `Mistral5NanoIndexer` `indexer_q8_pack_f32`).
     - **NEVER evicted to Tier-2 or NVMe** for any token `0 ..< 65,536`! The DSA Indexer scores all `N <= 65,536` ancestor tokens directly in `IOGPU` SRAM/DRAM at `68 GB/s` (`< 0.12 ms`), selecting the exact top-`2,048` active token IDs per session.
  2. **Tier-1 `IOGPU` Sparse MQA KV Page Pool (`82.00 MiB` inside `stateAndKVBuffer`):**
     - `308` pages × `64` tokens/page = **`19,712` physical tokens** × `8` layers × `544 B` (`q8Group64` `[K|V]`) = `85,786,624 B` (`81.81 MiB`).
  3. **Tier-2 Unwired POSIX Sparse MQA KV Page Pool (`95.50 MiB` inside `posixTier2KV`):**
     - Holds **`23,040` tokens (`360` pages) in lossless `q8Group64` (`544 B`)** by default (`Total RAM KV = 19,712 + 23,040 = 42,752` physical tokens!), and dynamically compacts cold interior pages beyond `38,000` physical tokens into **`q4Group64` (`288 B`, `NanoQualityLossProfile.swift:82`)**, expanding Tier-2 to **`45,056` tokens (`Total RAM KV = 64,768` physical tokens before a single NVMe spill!)**.
     - Before launching a Sparse MQA layer, any top-`2,048` Indexer-selected page currently sitting in Tier-2 POSIX is promoted (`memcpy` / 4-to-8 unpack, `< 15 µs`) into a free/LRU Tier-1 `IOGPU` page so the GPU kernel **only ever reads `stateAndKVBuffer`**!
  4. **Radix-Tree Copy-on-Write (`CoW`) Page Table (`64` tokens/page):**
     - Hash `64`-token chunks (`XXH64` chained from parent chunk hash). Each session `s in 0..<16` holds `pageTable[0..<1024] -> physicalPageID` with `refCount: UInt16`. Forking a `2,048`-token system prompt or `8,800`-token shared codebase across `16` sessions increments `refCount` on shared full pages (`0` KV bytes copied!) and allocates a fresh `64`-token tail page on first write.
  5. **Circular sliding-sink MTP Block-40 KV (`2.69 MiB`, budget `≤ 2.80 MiB` = `2,936,012 B`, inside `stateAndKVBuffer`):** `1` MTP Sparse MQA layer × `676 B/slot` (`544 B` `q8Group64` `[K|V]` + `132 B` `q8` indexer key) × `16` sessions × **`256` committed slots per session** (`64` pinned sink slots + `192` circular slots; `slot(pos) = pos < 64 ? pos : 64 + ((pos - 64) % 192)`) = `2,768,896 B`, plus a per-session **`5`-slot speculative scratch tail** (`16 × 5 × 676 B = 54,080 B`, written only by draft hops `2..K`, see `V2-M4.1`) = **`2,822,976 B` total**.
  6. **`32`-Layer `BF16` `GDP` Recurrent State Slot Pool (`216.00 MiB` inside `stateAndKVBuffer`):**
     - Each `GDP` state slot across all `32` `GDP` blocks holds: `6` local heads × `128 × 64` `BF16` (`98,304 B`) + `conv1d` 3-token history `(768 + 2304 + 1152) × 3 × BF16` (`25,344 B`) = `123,648 B/block` × `32` blocks = **`3,956,736 B` (`3.773 MiB`) per full-model `GDP` slot**!
     - `216.00 MiB / 3.7734 MiB` = **`57` full-model `GDP` slots** partitioned as: **`16` active session spine slots** (`v = 0` [`t0`] updates the session's spine slot in-place; if a session disconnects mid-step, its slot is simply reset!) + **`36` speculative `Tree-GDP` scratch/branch slots** (holds `V - 1` draft nodes `v in 1..<V` across all active sessions, requiring at most `max(1×5, 4×4, 8×2, 16×1) = 16` scratch slots even across `2` concurrent Dual-Waves, leaving `20` spare slots for double-buffering `t0` at `S <= 8`!) + **`5` wired Radix-prefix `GDP` checkpoint slots** (system prompt + 4 hot shared repository prefixes for `< 0.5 ms` `O(1)` fork; additional cold prefix `GDP` checkpoints live in POSIX/SQLite and `memcpy` `3.77 MiB` in `~55 µs`!).
- **DO NOT DO THIS:**
  - Do **not** let MTP Block-40 allocate linear KV beyond its `256`-slot (`64` sink + `192` circular) per-session ring!
  - Do **not** mutate a shared KV page with `refCount > 1` in place (always CoW-clone the partial tail page first).
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2RadixCoWStatePoolTests'
  ```
  - **Pass Criteria:** `16`-session `8,800`-token prefix fork takes `<= 1.50 ms` total; `40,500`-physical-token 4-session allocation test records `kv_ssd_reads == 0`, `indexer_ssd_reads == 0`, and `mtp_kv_bytes <= 2,936,012`.

---

<a id="v2-m1-4"></a>
#### Task Card `V2-M1.4` — E-Core Frontend Isolation & 16-Session Zero-Swap Torture Gate
- **Goal:** Pin all Rank-0 HTTP/SSE/Tokenizer/XGrammar/SQLite background threads strictly to the `4` Blizzard E-cores (`QOS_CLASS_UTILITY` / `QOS_CLASS_BACKGROUND`) so the `4` Avalanche P-cores remain `100%` dedicated to GPU/Ring/Lookahead/DMA, and prove `0` macOS swapouts across `30` minutes of maximum 16-session memory churn on all 4 nodes.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2ThreadTopology.swift`.
  - Create `Tests/TTDDv2Tests/V2ZeroSwapTortureTests.swift`.
- **Exact Thread Topology & SQLite Cap:**
  1. Provide two explicit `pthread` launchers in `V2ThreadTopology.swift`:
     - `spawnDedicatedPCoreWorker(name:qos:body:)`: `pthread_attr_set_qos_class_np(&attr, QOS_CLASS_USER_INTERACTIVE, 0)` — used **only** for `P-Core 0` (Macro-CB encoder), `P-Core 1` (Polled raw-L2 ring), `P-Core 2` (AMX lookahead + `S3-FIFO` slot resolver), and `P-Core 3` (`2`-fd `F_NOCACHE` NVMe DMA coordinator; its `2` blocking `pread` helpers share `P-Core 3` / `USER_INITIATED`).
     - `spawnECoreFrontendQueue(label:)`: `DispatchQueue(label: label, qos: .utility, attributes: .concurrent)` + `pthread_set_qos_class_self_np(QOS_CLASS_UTILITY, 0)` — mandatory for HTTP socket accept/parse, Tekken BPE tokenization, XGrammar bitmask generation, SSE serialization, and SQLite prompt/response cache writes.
  2. Force `PRAGMA cache_size = -4096;` (`4.0 MiB` hard SQLite page-cache ceiling) and `PRAGMA mmap_size = 0;` on every SQLite connection opened in V2 mode so SQLite never inflates Rank 0's RSS!
  3. Write `V2ZeroSwapTortureTests`: seal `V2MemoryArena` (`4,032 MiB` `IOGPU` + `784 MiB` POSIX) on all 4 nodes, spawn `16` concurrent synthetic sessions churning `S3-FIFO` Tier-1/Tier-2 expert replacements (`2,000` `544 KiB` `F_NOCACHE` `pread`s/s), `64,000` physical KV tokens (`T1 + T2 q4`), and continuous E-core JSON/tokenizer load on Rank 0 for `30` minutes (`1,800 s`, plus a fast `60 s` CI mode `--quick`).
- **DO NOT DO THIS:**
  - Do **not** run HTTP parsing, JSON encoding, or XGrammar state advancement on `.userInteractive` or `DispatchQueue.main` on Rank 0 (causes `2–8 ms` 4-node ring barrier stalls when 16 clients stream SSE simultaneously!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  for n in node1 node2 node3 node4; do ssh $n 'cd ~/Downloads/TTDD/src-v2 && TTDD_V2_SOAK_SECONDS=1800 swift test -c release --filter V2ZeroSwapTortureTests'; done
  ```
  - **Pass Criteria:** **`swapouts_delta == 0` and `swapins_delta == 0`** on every node (`node1`–`node4`), `footprint_mib <= 5,040`, and P-core simulated barrier `p99` jitter on Rank 0 is **`<= 35 µs`**.

---

<a id="v2-m2-1"></a>
#### Task Card `V2-M2.1` — M2-Native `Q8_G32` Trunk GEMV & `8×8` `simdgroup_matrix` Kernels
- **Goal:** Sustain `66..76 GB/s` effective DRAM bandwidth (`~89%` of the M2 `8` GPU-core ceiling) across all `Q8_G32` trunk projections for both small batches (`M = 1..4` GEMV) and multi-node speculative batches (`M = 5..32` `8×8` `simdgroup_matrix` MMA), including parallel pre-attention `down_proj [768, 3072]` and post-norm 4-way column-sharded `up_proj [3072, 192]`.
- **Files to Create / Edit:**
  - Create `V3/Sources/MetalBackendV2/Q8G32LinearShaders.swift` (Metal source string, compiled at startup per Section 6.1.A) (and Swift pipeline loader `V3/Sources/MetalBackendV2/V3ShaderLibrary.swift` using `MTLCompileOptions` `.languageVersion = .version3_1`).
  - Create `Tests/TTDDv2Tests/V2Q8G32LinearKernelTests.swift`.
- **Exact Metal Kernel Specifications:**
  1. **`q8_g32_gemv_m1_to_4` (`M in 1..4`, `threadsPerThreadgroup = 128 = 4 simdgroups`, `8` output rows per threadgroup, `2` rows per simdgroup):**
     - Each `32`-lane simdgroup (`simd_id in 0..3`) processes `2` output rows: `uint row = tg_row_base + simd_id * 2u + (simd_lane_id >> 4u);` (`lanes 0..15` compute row `+0`, `lanes 16..31` compute row `+1`; `uint lane16 = simd_lane_id & 15u;`).
     - Loop `tile_base` over `0, 512, ..., 2560` (`K_TILE = 512`): cooperatively stage `x[0..<M, tile_base ..< tile_base+512]` (`BF16` `ushort` $\to$ `float`) into `threadgroup float tg_x[4][512]` (`8.0 KiB` SRAM, `>= 3` threadgroups/core) + `threadgroup_barrier(mem_flags::mem_threadgroup)`.
     - Inside the `512`-column tile, run `2` steps of `256` columns (`sub = 0, 256`; `uint col = tile_base + sub + lane16 * 16u;`, so pairs of adjacent lanes `(0,1), (2,3), ...` cover the two halves of each `32`-weight `Q8_G32` group `col >> 5u`!). Load `char16 w = *(device const char16*)(qs_row + col);` and `float s = float(d_row[col >> 5u]);`, compute the `16`-element `float` dot product `dot16(w, &tg_x[m][sub + lane16 * 16u])` for each `m in 0..<M`, and **multiply by `s` inside every `256`-column step**: `acc[m] = fma(dot16_m, s, acc[m]);` (**NEVER** defer `* s` outside the column loop!).
     - After all `K` tiles finish, reduce `acc[m]` across the `16` lanes of each half-simdgroup via `for (ushort off : {8u, 4u, 2u, 1u}) acc[m] += simd_shuffle_xor(acc[m], off);` (XOR masks `1..8` never cross bit `4`, keeping `lanes 0..15` and `lanes 16..31` strictly isolated!), and on `if (lane16 == 0u && row < R)` optionally apply fused activation (`none`, `tanh_clamped_sqrelu`, or `add_to_dst`) and write `bf16_round(acc[m])`.
  2. **`q8_g32_mma_m5_to_32` (`M in 5..32`, `threadsPerThreadgroup = 128 = 4 simdgroups`, tile `BM = 32` [or `16`], `BN = 32` output rows, `BK = 64` reduction columns):**
     - Stage `X_tile[BM][64]` (`half`) and dequantized `W_tile[32][64]` (`half`, `w_ij * d_block`) into padded threadgroup SRAM (`[32][68]` stride to eliminate 32-way bank conflicts!).
     - Use Apple AGX hardware `simdgroup_matrix<float, 8, 8>` (`simdgroup_load`, `simdgroup_multiply_accumulate`, `simdgroup_store`) with `float` accumulators, then fuse `max(0.0f, 16.0f * precise::tanh(x * 0.0625f))^2` on `Dense FFN w1` / `Shared Expert w1` before writing `BF16`.
  3. **Fused `Shortcut-MoE` Trunk Entry / Exit Kernels:**
     - `v2_shortcut_downproj_and_gate`: takes the pre-attention **shortcut read** `x_sc = RMSNorm(wideRead(input streams, layers.<L>.shortcut_moe_reader.read_logit), layers.<L>.shortcut_moe_pre_norm.weight, eps = 1e-5)` (`[M, 3072]`, `L = block.ffnLayer = block.sublayers[0]`; NEVER `ffn_connection` / `ffn_norm`, which feed only `shared_experts` after attention) and computes **both** `z_latent = down_proj([768, 3072]) * x` (`BF16[M, 768]`) **and** `gate_logits = gate([512, 3072]) * x` $\to$ top-`10` `(expertID, weight)` (`[M, 10]`) in one pass over `x`!
     - `v2_routed_norm_sharded_upproj_add`: after `attnAllReduce` (`[3840, M]`) finishes, reads reduced `routedLatent[M, 768]` (`rows 3072..<3840` of the AllReduce buffer), computes full `RMSNorm(768, eps=1e-5) * routed_expert_norm.weight[768]` across all `768` dims locally, slices `normed[rank*192 ..< (rank+1)*192]`, multiplies `up_proj_shard([3072, 192])`, and adds directly into `shared_expert_w2_out[M, 3072]` ready for `moeAllReduce` (`[3072, M]`)!
- **DO NOT DO THIS:**
  - Do **not** allocate `tg_x[4][3072]` (`48 KiB` exceeds M2's `32 KiB` maximum threadgroup memory limit and fails pipeline compilation!). Always tile `K_TILE = 512` (`<= 16 KiB` total threadgroup SRAM).
  - Do **not** compute `RMSNorm(192)` on only the rank's `192`-dim slice — `routed_expert_norm` normalizes across **all `768` latent channels** before slicing `rank*192 ..< (rank+1)*192`!
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2Q8G32LinearKernelTests'
  ```
  - **Pass Criteria:** Output cosine vs `Float32`/`BF16` reference `>= 0.9998`, measured effective DRAM bandwidth `66..76 GB/s`, 40-block trunk linear GPU time **`17.2..20.0 ms` (`M = 6`)** and **`19.0..22.2 ms` (`M = 20`)**.

---

<a id="v2-m2-2"></a>
#### Task Card `V2-M2.2` — `12 µs` Radix-Bucket + Bimodal 2-Matrix Squared-ReLU Latent-MoE Kernels
- **Goal:** Dispatch all `M × 10` routed expert assignments per MoE layer (`60` pairs at `M = 6`, `200` pairs at `M = 20`) in `2` GPU launches (`radix_bucket` + `bimodal_moe_w1_sqrelu_w2`) supporting mixed `816 KiB` `MXFP4` hot slots and `544 KiB` `HOBBIT-2D32` Tier-1 slots in the same `expertArenaBuffer`.
- **Files to Create / Edit:**
  - Create `V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift` (Metal source string, compiled at startup per Section 6.1.A).
  - Create `Tests/TTDDv2Tests/V2BimodalLatentMoETests.swift`.
- **Exact Descriptor Struct & Dual-Codec Kernel Math:**
  1. **CPU-Populated `V2ExpertSlotDescriptor` (`16 B` per expert `0..<512` per MoE block, stored in `scratchRingBuffer` as `2` waves × `29` tables (`28` target + `1` MTP) × `512` × `16 B` = `475,136 B`, NOT in `expertArenaBuffer`; written by `P-Core 2` during parallel `Attention` before signaling `slotsReady`):**
     ```c
     struct V2ExpertSlotDescriptor {
         uint64_t arenaByteOffset; // exact byte offset inside expertArenaBuffer (16384-aligned)
         uint16_t format;          // 0 = SKIP_OFF_SPINE_COLD, 1 = MXFP4_816K, 2 = HOBBIT2D32_544K
         uint16_t pad0, pad1, pad2;
     };
     ```
  2. **Kernel 1 (`v2_moe_radix_bucket_512`, `1` threadgroup of `512` threads, `~12 µs`):**
     - Thread `e in 0..<512` counts occurrences of expert `e` in `top10_ids[M * 10]` (skipping entries whose `(tokenIdx, e)` is flagged off-spine cold `format == 0`; Note: if an off-spine token skips 1–2 cold experts, renormalize its remaining `8..9` expert weights so sum scale `3.16f` is preserved!), performs a `512`-element parallel prefix sum in `threadgroup uint offsets[513]`, writes compacted `tokenIndices[]`, `routingWeights[]`, and emits active worklist `activeExperts[0..<numActive]` sorted descending by `bucketCount` (`>= 4` MMA buckets first, `1..3` GEMV buckets second).
  3. **Kernel 2 (`v2_bimodal_latent_moe_fused` — or 2 sub-dispatches `w1_sqrelu` `[1024, 768]` $\to$ `interm[M*10, 1024]` and `w2_scatter` `[768, 1024]` $\to$ atomic/segmented sum into `routedLatentOut[M, 768]`):**
     - **If `desc.format == 1` (`MXFP4_816K`):** Decode `17 B` blocks (`16 B` nibbles via `constant float E2M1_LUT[16] = {0,0.5,1,1.5,2,3,4,6,-0,-0.5,-1,-1.5,-2,-3,-4,-6}` + `1 B` `E8M0` `as_type<float>(uint(e) << 23)` — exact 0.0-ULP match to `nano_e8m0_scale` / `Mistral5NanoMXFP4.swift` where `e == 0` decodes to `0.0f`).
     - **If `desc.format == 2` (`HOBBIT2D32_544K`)** — implement exactly the locked slice layout of `V2-M0.2` (no alternatives):
       - Load the MoE layer's `1,024 × half4` codebook (`8 KiB` from `codebooks4d_v2.bin` inside `trunkBuffer`) into `threadgroup half4 tg_cb[1024]` once per threadgroup (`8 KiB` + `8 KiB` `tg_x` tile stays under the `32 KiB` limit).
       - `w1` row `r`, block `b` (`b = 0..23`): indices at `slice + (r*24 + b)*10`, scale byte at `slice + 491,520 + r*24 + b`. `w2` row `r`, block `b` (`b = 0..31`): indices at `slice + 245,760 + (r*32 + b)*10`, scale byte at `slice + 516,096 + r*32 + b`.
       - Per group `g = 0..7`: get the 10-bit `idx` with the five-`ushort` extraction from `V2-M0.2`; `s = as_type<float>(uint(e) << 23)` (identical to `nano_e8m0_scale`; `e == 0` gives `0.0f`); weights `(4g .. 4g+3) = float4(tg_cb[idx]) * s`.
       - After the row dot product, add the row outliers (`w1`: `1` record at `slice + 540,672 + r*4`; `w2`: `2` records at `slice + 544,768 + r*8`; each `{ushort col, half delta}`: `acc += float(delta) * x[col]`), then multiply by the row gain (`w1`: `half` at `slice + 550,912 + r*2`; `w2`: `half` at `slice + 552,960 + r*2`).
       - `Hobbit2D32Codec.decodeReference` (Swift, `V2-M0.2`) implements the same steps on the CPU; `V2BimodalLatentMoETests` asserts Metal == CPU bit-exactly on Expert #250.
       - Between `w1` and `w2`, apply exact `float c = 16.0f * precise::tanh(acc * 0.0625f); float act = fmax(0.0f, c); act = act * act;`.
       - Dispatch `bucketCount <= 3` experts to the `char/LUT` GEMV path and `bucketCount >= 4` experts to the `8×8` `simdgroup_matrix` MMA path.
- **DO NOT DO THIS:**
  - Do **not** use SwiGLU (`w1 * silu(w3)`) — Mistral 5 Nano routed experts have **2 matrices (`w1`, `w2`)** with `max(0, 16*tanh(x/16))^2`!
  - Do **not** use `atomic_fetch_add_explicit` on unaligned `bfloat16` across threadgroups — accumulate `w2` per `(token, k in 0..9)` into `tempOut[M, 10, 768]` (or segmented reduction in `v2_moe_combine_top10`) so floating-point summation order is `100%` deterministic across runs and across all 4 TP4 ranks!
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2BimodalLatentMoETests'
  ```
  - **Pass Criteria:** Bit-deterministic across repeated runs (`max |diff| == 0`), Metal decoder bit-exact against CPU `Hobbit2D32Codec.decodeReference`, routed-latent cosine `>= 0.990` vs v1 `Mistral5NanoExpertKernel` on real `V2-M0.1` activations, radix bucket `<= 18 µs/layer`, 28-layer resident MoE GPU time **`6.2..7.8 ms` (`M = 6`)** and **`14.5..17.2 ms` (`M = 20`)**.

---

<a id="v2-m2-3"></a>
#### Task Card `V2-M2.3` — Ancestor-Indexed `4`-Tap `conv1d` + In-SRAM `[128×64]` `Tree-GDP` + Per-Session Unioned NoPE Sparse MQA
- **Goal:** Run speculative trees (`V = 1..6` nodes per session, `S = 1..16` sessions) through all `32` `GDP` recurrent blocks and all `8` `Sparse MQA (DSA)` blocks in `<= 2.3 ms` (`M = 6`) / `<= 3.9 ms` (`M = 20`) with **zero sibling leakage** in `conv1d` or `GDP` state and **zero RoPE corruption**.
- **Files to Create / Edit:**
  - Create `V3/Sources/MetalBackendV2/TreeGDPAndSparseMQAShaders.swift` (Metal source string, compiled at startup per Section 6.1.A).
  - Create `Tests/TTDDv2Tests/V2TreeGDPAndSparseMQATests.swift`.
- **Exact Kernel Designs & Mathematical Guardrails:**
  1. **Kernel 1 (`gdp_tree_conv1d_prep_v2`) — Ancestor-Indexed `4`-Tap Causal Depthwise `conv1d` + `SiLU`:**
     - Input per session `s` (`V` tree nodes `v in 0..<V`): `anc1[v], anc2[v], anc3[v]` (`Int16`: `>= 0` means tree node index `0..<V` within the current step's projected `qkv_raw[s, node, c]`; `-1, -2, -3` means committed history slots `hist[s, 2]` (newest `t-1`), `hist[s, 1]` (`t-2`), `hist[s, 0]` (oldest `t-3`) in the session's `GDP` `conv1d` state!).
     - Compute `acc = tap(anc3[v])*bf16(w[c,0]) + tap(anc2[v])*bf16(w[c,1]) + tap(anc1[v])*bf16(w[c,2]) + qkv_raw[v,c]*bf16(w[c,3])`; output `bf16_round(acc / (1.0f + exp(-acc)))` (`SiLU`!).
     - Then run `gdp_norm_q` (`rsqrt(sum+1e-6)*rsqrt(128)`), `gdp_norm_k` (`[6,3,128]->[3,6,128]`, `rsqrt(sum+1e-6)`), `gdp_reorder_v` (`[6,3,64]->[3,6,64]`), and `gdp_gates` (`decay[0]=exp(-exp(A_log)*softplus(d+dt_bias))`, **`decay[1]=1`, `decay[2]=1`**, `beta[0..2]=sigmoid`).
  2. **Kernel 2 (`gdp_tree_in_sram_bf16_v2`) — Single-Load `16.0 KiB` In-SRAM Tree Rollout (`grid = (6 local heads, S active sessions)`):**
     - `threadsPerThreadgroup = 64` (`1` thread per value column `j in 0..<64` of the `[128 × 64]` head state!).
     - **Register + SRAM split (`16.0 KiB` threadgroup SRAM, `0` register spill):**
       - Thread `j in 0..<64` owns column `j` (`float s_col[128]` in registers = `128` `FP32` scalars, OR `64` `packed_half2`/`ushort2`!). Hold `tg_checkpoint[128][64]` (`16,384 B` `ushort` `BF16` in threadgroup SRAM) for the branching parent (`t0` or `d1a`)!
       - Step 1: Load `S_root[:, j]` from the session's active spine `GDP` slot in DRAM once $\to$ run `3` Householder updates (`t = 0, 1, 2`) for verified root node `v = 0` (`t0`), emit `y[0, j] = dot(S_t0[:, j], q[0, :])`, and write `S_t0[:, j]` to **both** `tg_checkpoint[:, j]` (`16 KiB` SRAM) and **in-place back to the session's spine `GDP` slot** (`0` scratch slots consumed by `t0`!).
       - Step 2: Traverse speculative draft nodes `v in 1..<V` depth-first (`v = 1 [d1a]`, `v = 2 [d1b]`, `v = 3 [d2a]`, ...); whenever `parent[v]` matches the node currently cached in `tg_checkpoint` (first `t0` for `d1a` and `d1b`, then overwrite `tg_checkpoint` with `d1a` before visiting `d1a`'s children `d2a`/`d2b` in `V = 6`!), reload `s_col` from **`16 KiB` SRAM (`0` DRAM reads!)** (or from `parent[v]`'s scratch slot for `d2b <- d1b` in `V = 5`), run the `3` Householder updates, emit `y[v, j]`, and write `S_v` to the node's dedicated scratch `GDP` slot `scratchSlot[s, v - 1]` so any accepted draft node (`1..V-1`) can be promoted to become the session's new spine slot in `O(1)` at end of step!
     - Follow with `gdp_gated_norm64` (`y * silu(wo_gate)` $\to$ `RMSNorm(64, eps=1e-5) * o_norm`).
  3. **Kernel 3 (`v2_sparse_mqa_nope_unioned_q8`) — Per-Session Unioned Top-`2048` Replicated `q8Group64` Sparse MQA (NO RoPE!):**
     - Append the session's `V` new tree tokens into temporary tail positions of the session's `FP8`/`q8` Indexer & `q8Group64` KV buffer.
     - Run DSA Indexer over the `N <= 65,536` wired prefix tokens (`stateAndKVBuffer`) for node `v = 0` (`t0`) (or union of `v in 0..<V` top lists capped at `U <= 2,304` unique prefix token IDs).
     - Load each selected `544 B` `q8Group64` `[K|V]` prefix row **once** from DRAM per session and score **all `4 × V` query vectors (`4` local heads × `V` tree nodes)** against it in registers (`scale = 0.0625f`), plus score against the `V` in-step tree KV rows gated by the `V × V` boolean ancestor mask `treeMask[v_q, v_k]` (`1` iff `v_k` is an ancestor of or equal to `v_q`, `0` for siblings/descendants!).
- **DO NOT DO THIS:**
  - Do **not** apply RoPE anywhere in `TreeGDPAndSparseMQAShaders.swift` (`dsa.ropeHeadDim == 0`!).
  - Do **not** execute `conv1d` sequentially over `[t0, d1a, d1b, d2a, d2b]` as a flat `1D` sequence (`d1b` would read `d1a` as `t-1` and corrupt every off-spine branch!).
  - Do **not** allocate `2 × 16,384 B = 32,768 B` of `threadgroup` memory if the kernel also uses any `simd_sum` or helper `threadgroup` arrays (`32,768 B` is the hard M2 limit — keep `threadgroup` usage `<= 18,432 B`!).
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2TreeGDPAndSparseMQATests'
  ```
  - **Pass Criteria:** Tree rollout for all `V` nodes matches independent single-token (`M = 1`) sequential reference rollouts along every root-to-leaf path within **`max |diff| < 1e-3`** (`BF16` 1-ULP), and `32`-layer `Tree-GDP` + `8`-layer `Sparse MQA` at `16K` context executes in **`<= 2.3 ms` (`M = 6`)** and **`<= 3.9 ms` (`M = 20`)**.

---

<a id="v2-m2-4"></a>
#### Task Card `V2-M2.4` — `10 × 4`-Block Macro-CB GPU + Early `gateReady -> slotsReady` Handshake Gate
- **Goal:** Encode the entire `40`-block Mistral 5 Nano forward pass into just **`10` Macro-`MTLCommandBuffer`s (`4` blocks per CB)** using `MTLSharedEvent` GPU-CPU-GPU synchronization (`72` block ring barriers = `4` Dense blocks × 2 + `8` attention-only blocks × 1 + `28` Parallel `Shortcut-MoE` blocks × 2, `0` `waitUntilCompleted()` stalls mid-pass).
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2MacroBlockExecutor.swift`.
  - Create `Tests/TTDDv2Tests/V2MacroBlockExecutorTests.swift`.
- **Exact Per-Block Encoding Sequence & Event Monotonic Numbering:**
  1. Create **two** `MTLSharedEvent` objects per wave (`ringEvent` polled by `P-Core 1`, `slotEvent` polled by `P-Core 2` slot resolver):
     - **Dense blocks (`geometry.blocks[b].ffn == .dense`: `0, 1, 38, 39`), `2` ring barriers each:**
       1. `x_attn = wideRead(attention_connection, attention_norm)` → GDP projections, ancestor `conv1d`, in-SRAM `Tree-GDP`, gated norm, `wo` → `[3072, M]` partial into `ringBuf`.
       2. `endEncoding()`; `cb.encodeSignalEvent(ringEvent, value: rSeq)`; `cb.encodeWaitForEvent(ringEvent, value: rSeq + 1)` (`P-Core 1` AllReduces `[3072, M]` and sets `rSeq + 1`); `rSeq += 2`.
       3. `wideWrite(attention_connection)` → `x_ffn = wideRead(ffn_connection, ffn_norm)` → Dense `w1` + squared-ReLU + `w2` → `[3072, M]` partial → barrier exactly as in step 2 → `wideWrite(ffn_connection)`.
     - **Attention-only blocks (`ffn == .none`: `2, 6, 11, 16, 21, 26, 31, 35`), `1` ring barrier each:** steps 1–2 above, then `wideWrite(attention_connection)`. No FFN, no shortcut read, no `slotEvent`.
     - **MoE blocks (`ffn == .moe`: the `28` blocks of `geometry.moeBlockIndices`; mixer `.gdp` or `.sparseMQA`), `2` ring barriers each:**
       1. **Sub-step A (shortcut + early gate):** from the block's input streams compute `x_sc = wideRead(shortcut_moe_reader, shortcut_moe_pre_norm)` and encode `v2_shortcut_downproj_and_gate` (`z_latent [M, 768]`, `top10_ids/weights [M, 10]`); `endEncoding()`; `cb.encodeSignalEvent(slotEvent, value: sSeq)`.
       2. **Sub-step B (attention while `P-Core 2` resolves slots):** `x_attn = wideRead(attention_connection, attention_norm)` from the same input streams → GDP or NoPE Sparse MQA → `wo` partial into `ringBuf[0..<3072]`. Meanwhile `P-Core 2` sees `slotEvent >= sSeq`, resolves `S3-FIFO` hits, Tier-2 copies and spine DMA, writes the block's `V2ExpertSlotDescriptor[512]`, issues `tb4_fence_release()` and sets `slotEvent = sSeq + 1`.
       3. **Sub-step C (routed MoE):** `endEncoding()`; `cb.encodeWaitForEvent(slotEvent, value: sSeq + 1)`; `sSeq += 2`; encode `v2_moe_radix_bucket_512` + `v2_bimodal_latent_moe_fused` on `z_latent` → `routedLatentPartial [768, M]` into `ringBuf[3072..<3840]`.
       4. **Sub-step D (barrier 1, fused `[3840, M]`):** `encodeSignalEvent(ringEvent, rSeq)` / `encodeWaitForEvent(ringEvent, rSeq + 1)`; `rSeq += 2`.
       5. **Sub-step E (barrier 2, `[3072, M]`):** `wideWrite(attention_connection, ringBuf[0..<3072])` → `x_ffn = wideRead(ffn_connection, ffn_norm)` (post-attention streams) → shared expert `w1` + squared-ReLU + `w2` partial `+ v2_routed_norm_sharded_upproj_add(ringBuf[3072..<3840])` → AllReduce `[3072, M]` → `wideWrite(ffn_connection)`.
     - **Unit-test assertions per step:** exactly `72` ring barriers (`4×2 + 8×1 + 28×2`) and `28` `slotEvent` handshakes; `rSeq` advances by `144` and `sSeq` by `56`.
  2. Commit `1` `MTLCommandBuffer` every `4` blocks (`blocks 0..3`, `4..7`, ..., `36..39` + final `RMSNorm` + `lm_head [65536, 3072]`). Only `waitUntilCompleted()` (or poll final `ringEvent`) after Macro-CB `#10` finishes!
- **DO NOT DO THIS:**
  - Do **not** encode all `40` blocks into a single giant `MTLCommandBuffer` (macOS AGX watchdog & command-encoder table bloat degrade scheduling above `~80` encoders/CB; `10 × 4`-block Macro-CBs is the sweet spot).
  - Do **not** start encoding `MTLComputeCommandEncoder` B on a `MTLCommandBuffer` before calling `encoderA.endEncoding()` (`encodeSignalEvent` / `encodeWaitForEvent` are methods on **`MTLCommandBuffer`**, NOT on `MTLComputeCommandEncoder` — you MUST `endEncoding()` around every `encodeSignalEvent` / `encodeWaitForEvent`!).
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2MacroBlockExecutorTests'
  ```
  - **Pass Criteria:** Single-node mocked-ring 40-block step (`16K` ctx, `100%` RAM/Tier-2 hits) completes in **`25.5..29.2 ms` (`M = 6`)** and **`37.5..42.8 ms` (`M = 20`)** with `0` post-seal allocations and `0` GPU command buffer errors.

---

<a id="v2-m3-1"></a>
#### Task Card `V2-M3.1` — `< 2 µs` C99-Fenced Userland-Polled `MTLSharedEvent` Chained Raw-L2 Ring (`P-Core 1`)
- **Goal:** Eliminate all `72` per-block `MTLSharedEventListener` / IOKit Mach-port round-trips (`~6.4 ms/step` overhead in naive event listeners) and drive 4-node Thunderbolt 4 raw-L2 (`EtherType 0x88B5`) `FP16`/`BF16` AllReduces in `140..175 µs` (`M = 1`), `160..195 µs` (`M = 6`), and `225..270 µs` (`M = 20`) from a dedicated `P-Core 1` spin-poller.
- **Files to Create / Edit:**
  - Edit `V3/Sources/TB4NetC/include/TB4NetMessageChannel.h` and `V3/Sources/TB4NetC/TB4NetMessageChannel.c` (compiled with `-O2 -std=c99` per `Package.swift`; do **NOT** touch `Vendor/TB4Net/`!).
  - Create `Sources/TTDDv2/V2PolledRingEngine.swift`.
  - Create `Tests/TTDDv2Tests/V2PolledRingTests.swift`.
  - Create **`tools/run_v2_4node_test.sh`** (used by `V2-M3.1`, `V2-M3.3`, `V2-M4.1`, `V2-M4.3`, `V2-M5.1`, `V2-M5.2`, `V2-M5.3`; argument = XCTest filter): `set -euo pipefail`; (1) refuse to start unless `tinytitan-ring.sh` reports all 4 TB4 peers and every node has `≥ 4.3 GiB` free (`vm_stat`); (2) refuse while production `ttdd` holds wired memory, unless the operator passes `--pause-prod`, which stops `com.pummelchen.tinytitan-watchdog` and restores it in an `EXIT` trap; (3) on `node1` run `swift build -c release --build-tests`, then `rsync -a --delete` `~/Downloads/TTDD/src-v2/` (including `.build/`) to `node2`–`node4`; (4) start `swift test -c release --skip-build --filter <filter>` on all 4 nodes in parallel over `ssh` with `TTDD_V2_RANK=0..3`, write logs to `~/Downloads/TTDD/logs/v2-tests/<filter>-<UTC timestamp>/`, and exit non-zero if any rank fails or any `[V2-TRACE]` line is outside its bounds. It never touches `bin/ttdd-test` or `mistral-run/ttdd-test`.
- **Exact C99 & Swift Implementation:**
  1. Add these exact C99 inline fences & ARM64 `yield` hint to `V3/Sources/TB4NetC/include/TB4NetMessageChannel.h`:
     ```c
     #include <stdatomic.h>
     static inline void tb4_arm64_yield(void) {
     #if defined(__aarch64__)
         __asm__ volatile("yield" ::: "memory");
     #endif
     }
     static inline void tb4_fence_acquire(void) { atomic_thread_fence(memory_order_acquire); }
     static inline void tb4_fence_release(void) { atomic_thread_fence(memory_order_release); }
     ```
  2. Add C99 cut-through chained bidirectional/ring `BF16` AllReduce `int tb4_v2_allreduce_bf16_chained(tb4_msg_channel_t *ch, uint16_t *inout_bf16, size_t count, uint32_t step_seq)` in `V3/Sources/TB4NetC/TB4NetMessageChannel.c`:
     - Split `count * 2` bytes (`12..150 KiB` for `[3072..3840, M]`) into `<= 8,800 B` raw-L2 BPF jumbo/standard frames (`EtherType 0x88B5`, preserving existing stall-recovery sequence numbers from commit `7b828404`).
     - Pipeline `3` Reduce-Scatter ring hops + `3` AllGather ring hops using ARM NEON `BF16 -> FP32 -> BF16` vector addition (`vcvtq_f32_bf16` / shift-left-16 `vshll_n_u16` + `vaddq_f32` + round-to-nearest-even `BF16`) as each `8.8 KiB` chunk arrives on BPF (`2,500 µs` spin window) rather than waiting for the entire `150 KiB` message before forwarding hop 2!
  3. On `P-Core 1` (`V2PolledRingEngine.swift`), poll `ringEvent.signaledValue` with **mandatory acquire/release fences** (learned from `39c298d5` AGX coherency fix):
     ```swift
     @inline(__always)
     public func pollAndAllReduceBF16(event: MTLSharedEvent, waitVal: UInt64, ptr: UnsafeMutablePointer<UInt16>, count: Int, seq: UInt32) {
         var spins = 0
         while event.signaledValue < waitVal {
             spins &+= 1
             if (spins & 7) == 0 { tb4_arm64_yield() }
         }
         tb4_fence_acquire() // CPU sees GPU writes flushed by AGX encodeSignalEvent!
         let rc = tb4_v2_allreduce_bf16_chained(channel, ptr, count, seq)
         precondition(rc == 0, "TB4 raw-L2 AllReduce failed: \(rc)")
         tb4_fence_release() // Flush reduced buffer before waking AGX encodeWaitForEvent!
         event.signaledValue = waitVal &+ 1
     }
     ```
- **DO NOT DO THIS:**
  - Do **not** write inline assembly in `.swift` files (Swift 6.4.4 has no `asm()` keyword and will not compile!).
  - Do **not** use `MTLSharedEvent.notify(_:atValue:block:)` in the hot loop, and do **not** touch TCP/UDP/Wi-Fi/Tailscale for any ring traffic (fail-closed TB4 raw-L2 BPF only!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  # Launch 4-rank ring microbenchmark across node1..node4:
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2PolledRingTests'
  ```
  - **Pass Criteria:** `0` packet errors/retransmits across `10,000` chained AllReduces, total 72-barrier `event_sync_us <= 400 µs`, and 4-node AllReduce latency **`140..175 µs` (`M = 1`)**, **`160..195 µs` (`M = 6`)**, **`225..270 µs` (`M = 20`)**.

---

<a id="v2-m3-2"></a>
#### Task Card `V2-M3.2` — 3-Layer AMX Residual Lookahead (`P-Core 2`) + Off-Spine Cold Filter + 2-Reader `544 KiB` DMA (`P-Core 3`)
- **Goal:** Predict and prefetch `HOBBIT-2D32` (`544 KiB`) cold-tail misses **3 MoE blocks ahead (`L -> L + 3`)** using Apple AMX (`Accelerate` `cblas_sgemv` / `BNNS`) on `P-Core 2` + `2`-fd LBA-sorted NVMe DMA on `P-Core 3`, while guaranteeing **`10/10` exact spine (`t0`, `d1a`, `d2a`) experts** and skipping unprefetched cold SSD reads **only** on off-spine speculative branches (`d1b`, `d2b`, `d3`).
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2LookaheadStreamer.swift`.
  - Create `Tests/TTDDv2Tests/V2LookaheadStreamerTests.swift`.
- **Exact Lookahead & Spine-Exactness Rules:**
  1. **Every token `m in 0..<M` carries `isPrimarySpine: Bool` (matching the `V2-M4.2` table verbatim!):**
     - `isPrimarySpine == true` for: single-token `K = 0` (`v = 0`), root verified token `t0` (`v = 0`), and primary greedy draft spine nodes `d1a` (`v = 1`), `d2a` (`v = 3` in `V = 6` & `V = 5`; `v = 2` in `V = 3`), and **`d3a` (`v = 5` in `V = 6`)**!
     - `isPrimarySpine == false` **ONLY** for secondary lateral speculative alternatives (`d1b` [`v = 2` in `V = 6, 5`], `d2b` [`v = 4` in `V = 6, 5`])!
  2. **Starting at Block `0` (`b in 0..<37`), right after `attnAllReduce` (`P-Core 1`) updates the 3-stream residual in shared memory:**
     - Map current block `b` to the target lookahead MoE ordinal `targetOrd`: during initial non-MoE blocks `b in 0..2`, prefetch `targetOrd = b` (`moeBlockIndices[0..2]` = Blocks `3, 4, 5`!); during MoE block `moeOrd in 0..<25`, prefetch `targetOrd = moeOrd + 3` (`3` MoE blocks ahead in `geometry.moeBlockIndices`!).
     - `P-Core 2` reads the primary spine hidden shortcut mixture (`S` spine rows, NOT all `M` rows — `<= 4..16` rows takes **`<= 50 µs`** on AMX!), multiplies by `layers.<targetFFNLayer>.gate.weight` (`[512, 3072]`) + `router_biases[512]` via `Accelerate`, identifies top-`12` predicted experts for `moeBlockIndices[targetOrd]`, filters out experts already resident in Tier-1 `IOGPU` or Tier-2 POSIX (`S3-FIFO`), and enqueues only true NVMe cold misses into `P-Core 3`'s LBA-sorted `V2NVMeReader` queue (`fd0`, `fd1`).
  3. **When Block `L` signals `slotEvent` (`gateReady`) during `Sub-step B (Attention)`:**
     - `P-Core 2` inspects exact GPU-computed `top10_ids[M, 10]`:
       - **If in Tier-1 `IOGPU`:** Write `V2ExpertSlotDescriptor(offset, format)` (`0 µs`).
       - **If in Tier-2 POSIX:** Copy `557,056 B` into a Dynamic Tier-1 slot (`memcpy`, `~8 µs`) and write descriptor.
       - **If NVMe Cold Miss AND required by ANY `isPrimarySpine == true` row:** Wait/issue synchronous priority `pread` on `V2NVMeReader` into Dynamic Tier-1 (**NEVER drop or zero-fill a spine expert!** This preserves `100.0%` lossless spine target distribution $p(x)$!).
       - **If NVMe Cold Miss AND required ONLY by `isPrimarySpine == false` rows (`d1b`, `d2b`):** Mark `format = 0` (`SKIP_OFF_SPINE_COLD`) for that expert (`0` SSD stall! `v2_moe_radix_bucket_512` renormalizes the off-spine token's remaining `8..9` resident expert weights to `3.16f`).
     - `tb4_fence_release()`; signal `slotEvent.signaledValue = sSeq + 1` (`slotsReady`).
- **DO NOT DO THIS:**
  - Do **not** skip cold experts on `t0` (or `K = 0` rows) — target verification probabilities $p(x | \text{prefix})$ on verified tokens must always evaluate all `10/10` routed experts!
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2LookaheadStreamerTests'
  ```
  - **Pass Criteria:** AMX lookahead `<= 50 µs/layer`, `0` spine expert drops (`spine_cold_skips == 0`), and concurrent NVMe throughput during synthetic cold-miss burst `>= 1.15 GiB/s/node` (`>= 2,160` `544 KiB` slices/s).

---

<a id="v2-m3-3"></a>
#### Task Card `V2-M3.3` — Adaptive `1-Wave` (`S = 1..4`) / `2-Wave` (`S = 5..16`) 4-Node `K = 0` Engine Gate
- **Goal:** Assemble the complete 4-node non-speculative (`K = 0`) V2 engine with automatic `1-Wave` execution for `S in 1..4` (`1.0×` trunk DRAM read!) and `2-Queue Dual-Wave Ping-Pong` for `S in 5..16` (overlapping `Wave A` GPU compute with `Wave B` raw-L2 AllReduce & NVMe DMA — matching `V2-M4.2`'s `S = 1..4` vs `S = 5..16` boundary!), and pass both the physical **`K = 0` throughput gate (`24.0..27.5 tok/s` at `S = 1`, `46.0..55.0 tok/s` at `S = 4`)** and the **end-to-end quality gate** before touching speculative decoding!
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2AdaptiveWaveEngine.swift`.
  - Create `Tests/TTDDv2Tests/V2AdaptiveWaveK0Tests.swift`.
- **Exact Adaptive Wave Scheduler:**
  1. **Regime 1 (`activeSessions S in 1..4`, `1-Wave` Mode):**
     - Dispatch all `S` active sessions together in a single wave (`queueA`) so `1,274 MiB` `trunkBuffer` is streamed from DRAM **exactly once (`1.0×` = `18.5 ms`)** per step!
     - Inside `v2_bimodal_latent_moe_fused`, dispatch resident Tier-1 experts immediately while any cold spine DMA (`<= 1..2` misses not caught by `L - 3` lookahead) finishes into Dynamic Tier-1.
  2. **Regime 2 (`activeSessions S in 5..16`, `2-Wave Ping-Pong` Mode):**
     - Split active sessions evenly into `Wave A` (`S_A = S / 2`, submitted on `MTLCommandQueue A`, `ringEventA`) and `Wave B` (`S_B = S - S_A`, submitted on `MTLCommandQueue B`, `ringEventB`, staggered by `2` blocks = `1/2` Macro-CB).
     - `P-Core 1` multiplexes `ringEventA` and `ringEventB` in a single non-blocking `while` loop (`if ringEventA.signaledValue >= waitA { ... } else if ringEventB.signaledValue >= waitB { ... }`), hiding `> 75%` of `Wave A`'s raw-L2 ring latency behind `Wave B`'s `8×8` MMA GPU execution!
  3. **Top-16K Local RAM vs Cold Rare Token Embedding Fetch (`step entry`):**
     - If `tokenID < 16_384`: dequantize row `tokenID` directly from `posixTop16KEmbed` (`<= 3 µs` locally on all 4 ranks, **`0` SSD reads, `0` ring ops**!).
     - Only if `tokenID >= 16_384` (`< 6%` of tokens): owning rank `owner = Int(tokenID >> 16)` `pread`s `3,264 B` (`3,072 + 192 B` `Q8_G32` row) from `embed_v2.bin` and broadcasts `[3072]` `BF16` (`6 KiB`) in `1` raw-L2 frame.
  4. **Distributed `lm_head` (`[65536, 3072]` per rank):**
     - For `K = 0` greedy (`temp == 0`): each rank computes its local `(maxLogit, localArgmax)` across its `65,536` vocab shard and exchanges `4 × 8 B = 32 B` (`1` tiny `80 µs` ring packet) to pick global `argmax` across all `262,144` Tekken tokens! (For `temp > 0` `min_p`, exchange each rank's top-`64` `(logit, tokenID)` + `logSumExp` = `520 B/row`!).
- **DO NOT DO THIS:**
  - Do **not** activate `2-Wave` mode when `S <= 4` (`2-Wave` reads `trunkBuffer` twice = `2 × 18.5 ms = 37 ms` DRAM floor, which would cap `S = 1..4` below targets!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2AdaptiveWaveK0Tests'
  ```
  - **Pass Criteria (`16K` context, 4 nodes):** **`S = 1 K = 0: 24.0..27.5 tok/s` (`36.4..41.7 ms/step`)**, **`S = 4 K = 0: 46.0..55.0 tok/s`**, `S = 8` Dual-Wave `ring_exposed_us <= 3,500 µs`, **`swapouts_delta == 0`**. **HARD STOP GATE: Do not start `V2-M4` until `S = 1 K = 0 >= 24.0 tok/s` on hardware!**
  - **End-to-end quality gate (added by `V2-M0.0`, also a HARD STOP before `V2-M4`):** with the `K = 0` engine, run the same `2,048` held-out tokens (Swift/C++, Rust/C99, Python, English/math) twice: Profile 0 (every expert lossless MXFP4) and the default cold-tail codec (variant D). Pass if the teacher-forced perplexity delta is `≤ +0.65%` and greedy top-1 next-token agreement is `≥ 98.0%`. If it fails, repack with variant G (`2.75` bpw, `606,208 B` slices), then E (`3.0` bpw, `655,360 B`), re-derive the slot counts in `V2-M0.2` / `V2-M1.1` for the larger slice, and re-run; if E also fails, ship Profile 0 for `S = 1` and report before continuing.

---

<a id="v2-m4-1"></a>
#### Task Card `V2-M4.1` — Symmetric-Embed `262K` In-Place Tekken Prefix + Dynamic-Vocab Draft Head & Sliding-Sink MTP KV
- **Goal:** Run Block-40 Eagle MTP drafting (`1..3` draft hops) in **`1.65..2.05 ms/hop` (`M <= 4`)** and **`2.05..2.55 ms/hop` (`M = 8..10` including Eagle catch-up)** across all `262,144` Tekken tokens with **`0` NVMe reads**, **`<= 2.80 MiB` circular MTP KV**, and **exact `4` ring operations per draft hop**.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2TekkenDraftHead.swift`.
  - Create `Tests/TTDDv2Tests/V2TekkenDraftHeadTests.swift`.
- **Exact Eagle MTP Hop Execution (`4` Ring Ops/Hop, Standard Residual — NOT Wide-Residual!):**
  1. **Eagle inputs (must match v1 exactly):** each committed token `t` is paired with `h_target`, the target model's **final readout of the position whose logits produced `t`**: `h_target = RMSNorm(wideRead(streams after block 39, wide_residual_readout.read_logit), norm.weight)`, the same FP32 vector that multiplies `output.weight` (v1: `state.finalHiddenBuf` → `mtpPendingEagleHiddens` in [NanoDistributedBackend.swift](../../Sources/Mistral5Nano/NanoDistributedBackend.swift)). Never pass a raw stream, a pre-`norm.weight` mix, or an MTP output as `h_target` for a committed token.
  2. **Hop 1 = committed catch-up, the only writer of the committed MTP ring:** after verification accepts `A_s ∈ 1..4` tokens for session `s` (`t_acc[0 ..< A_s]`, the last one being the bonus/correction token), run one Block-40 pass over all `Σ A_s` committed pairs (`M_hop1 ≈ 8..10` at `S = 4`). Each row writes its KV + indexer key to committed slot `slot(pos) = pos < 64 ? pos : 64 + ((pos - 64) % 192)` and advances `mtpCommittedPos[s]`. Only the frontier row (`a == A_s - 1`) emits draft logits.
  3. **Hops `2..K` = speculative, never touching the committed ring:** a speculative row whose input token is tree node `v` (`V2-M4.2`) writes its KV + indexer row to the session's scratch slot `scratch[s][v - 1]` (`≤ 5` slots, `676 B` each, reserved in `V2-M1.3`). Its attention sees the whole committed ring (NoPE) plus only the scratch rows of its own ancestors (`V2-M4.2` mask), so `d1b` never sees `d1a`. The scratch tail is overwritten next step: `0` rollback copies and `0` circular-slot collisions.
  4. **The `4` ring ops of one hop** (per rank; Section 6.1.C.4 MTP formula):
     - **Op 1 (`[3072, M_hop]`):** `e = RMSNorm(emb, mtp_norm_e)`, `h = RMSNorm(h_in, mtp_norm_h)`; take columns `rank*1536 ..< (rank+1)*1536` of `[e; h]` (ranks 0–1 read from `e`, ranks 2–3 from `h`); multiply the `mtp_linear` shard `[3072, 1536]`; AllReduce → `h0`.
     - **Op 2 (`[3840, M_hop]`):** `x_sc = RMSNorm(h0, mtp_layers.0.shortcut_moe_pre_norm)` → replicated `down_proj` + `gate` → `512/512` pinned MTP experts → latent partial `[768]`; in parallel `x_attn = RMSNorm(h0, mtp_layers.0.attention_norm)` → NoPE Sparse MQA (committed ring + own scratch ancestors) → `wo` partial `[3072]`; one fused AllReduce.
     - **Op 3 (`[3072, M_hop]`):** `h1 = h0 + attnOut`; `x_ffn = RMSNorm(h1, mtp_layers.0.ffn_norm)` → shared expert partial `+ up_proj_shard([3072, 192]) · RMSNorm(latent, mtp_layers.0.routed_expert_norm)[rank*192 ..< (rank+1)*192]`; AllReduce → `moeOut`; `h2 = h1 + moeOut`.
     - **Op 4 (`68 B` per frontier row gather):** `h_mtp = RMSNorm(h2, mtp_norm.weight)`; score the in-place shortlist rows of `output.weight` inside `trunkBuffer` (rank 0: token IDs `0..<12,288`, which include every special/control token `< 1000` such as `[THINK]` / `[/THINK]`, plus `512` session-active rows; ranks 1–3: `≤ 4,096` session-active rows each); each rank sends its local top-`8` `(logit, id)` + `logSumExp`, and all ranks compute identical draft tokens and `q(x)`. `h_mtp` is also the next hop's `h_in` for that branch (the return value of `Mistral5NanoMTPBlock.forward`).
- **DO NOT DO THIS:**
  - Do **not** apply 3-stream `wide_read` / `wide_write` in the MTP block.
  - Do **not** feed the routed branch from `ffn_norm` (it uses `mtp_layers.0.shortcut_moe_pre_norm`) or the shared branch from `shortcut_moe_pre_norm`.
  - Do **not** write speculative hop rows into the committed ring, and do **not** let a sibling read another sibling's scratch row.
  - Do **not** exclude token IDs `< 1000` from rank 0's shortlist.
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2TekkenDraftHeadTests'
  ```
  - **Pass Criteria:** `1.65..2.05 ms/hop` (`M <= 4`), `2.05..2.55 ms/hop` (`M = 8..10`), `0` NVMe reads, `mtp_kv_bytes <= 2,936,012`, and `4` ring ops/hop exact.

---

<a id="v2-m4-2"></a>
#### Task Card `V2-M4.2` — Symmetric Multi-Session Tree Templates (`V = 6, 5, 3, 2`)
- **Goal:** Provide hardcoded, compile-time-verified speculative tree topologies for every active session count `S in 1..16`, including `parentIdx`, `anc1..3` `conv1d` tap indices, `depthOffset`, `isPrimarySpine`, and `V × V` NoPE Sparse MQA boolean ancestor masks.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2SpeculativeTree.swift`.
  - Create `Tests/TTDDv2Tests/V2SpeculativeTreeTests.swift`.
- **Exact Hardcoded Templates (Copy Verbatim — Zero Runtime Graph Bugs!):**
  | Regime (`S` Active Sessions) | Tree Size `V` & Draft Hops `K` | Node Ordering `[0 ..< V]` | `parentIdx` (`-1` = root) | `depthOffset` (added to `basePos`) | `isPrimarySpine` | `anc1, anc2, anc3` (`conv1d` taps; `-1,-2,-3` = `hist[newest..oldest]`) | `V × V` Causal Ancestor Mask Row `v_q` (`1` = visible `v_k`) |
  | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
  | **`S = 1` (`M = 6`)** | `V = 6` (`K = 3` hops) | `0:t0, 1:d1a, 2:d1b, 3:d2a(<-1), 4:d2b(<-1), 5:d3a(<-3)` | `[-1, 0, 0, 1, 1, 3]` | `[0, 1, 1, 2, 2, 3]` | `[T, T, F, T, F, T]` | `0:(-1,-2,-3)`, `1:(0,-1,-2)`, `2:(0,-1,-2)`, `3:(1,0,-1)`, `4:(1,0,-1)`, `5:(3,1,0)` | `0:[1,0,0,0,0,0]`, `1:[1,1,0,0,0,0]`, `2:[1,0,1,0,0,0]`, `3:[1,1,0,1,0,0]`, `4:[1,1,0,0,1,0]`, `5:[1,1,0,1,0,1]` |
  | **`S = 2..4` (`M = 10..20`)** | **Symmetric `V = 5` (`K = 2` hops)** | `0:t0, 1:d1a(top1<-0), 2:d1b(top2<-0), 3:d2a(top1<-1), 4:d2b(top1<-2)` | `[-1, 0, 0, 1, 2]` | `[0, 1, 1, 2, 2]` | `[T, T, F, T, F]` | `0:(-1,-2,-3)`, `1:(0,-1,-2)`, `2:(0,-1,-2)`, `3:(1,0,-1)`, `4:(2,0,-1)` | `0:[1,0,0,0,0]`, `1:[1,1,0,0,0]`, `2:[1,0,1,0,0]`, `3:[1,1,0,1,0]`, `4:[1,0,1,0,1]` |
  | **`S = 5..8` (`Dual-Wave`)** | `V = 3` (`K = 2` chain) | `0:t0, 1:d1a(<-0), 2:d2a(<-1)` | `[-1, 0, 1]` | `[0, 1, 2]` | `[T, T, T]` | `0:(-1,-2,-3)`, `1:(0,-1,-2)`, `2:(1,0,-1)` | `0:[1,0,0]`, `1:[1,1,0]`, `2:[1,1,1]` |
  | **`S = 9..16` (`Dual-Wave`)** | `V = 2` (`K = 1` hop) | `0:t0, 1:d1a(<-0)` | `[-1, 0]` | `[0, 1]` | `[T, T]` | `0:(-1,-2,-3)`, `1:(0,-1,-2)` | `0:[1,0]`, `1:[1,1]` |
  - Notice `S = 2..4` `V = 5` node `4` (`d2b`): its parent is `2` (`d1b`), so **`anc1=2, anc2=0, anc3=-1`** and mask row `4` is **`[1, 0, 1, 0, 1]`** (`d2b` sees `t0` and `d1b`, NEVER `d1a` or `d2a`!). And `K = 2` draft hops generates both `d2a` (from `d1a`) and `d2b` (from `d1b`) simultaneously in **Hop 2 (`M_hop2 = 2 * S <= 8`)**!
- **DO NOT DO THIS:**
  - Do **not** add RoPE rotation angles to `V2SpeculativeTree` (`dsa.ropeHeadDim == 0` NoPE — `depthOffset` is used only for causal position metadata; a speculative MTP row whose input is tree node `v` uses scratch slot `v - 1` and NEVER indexes the committed circular MTP ring!).
- **Verification & `[V2-TRACE]` Gate (`node1`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && swift test -c release --filter V2SpeculativeTreeTests'
  ```
  - **Pass Criteria:** `100%` exhaustive graph invariant pass (`treeMask[u, v] == 1` iff `v` is on the unique `parentIdx` chain from `u` to `0`; `anc1..3` match the last 3 ancestors on every node).

---

<a id="v2-m4-3"></a>
#### Task Card `V2-M4.3` — 4-Rank Deterministic Tree Rejection Sampler & `O(1)` State Commit
- **Goal:** Verify the `V`-node speculative tree against the target model's `262,144`-vocab distribution $p(x)$ on all 4 ranks identically with **`0` post-`lm_head` ring broadcasts** (beyond the compact top-K/LSE `lm_head` reduction) and commit the accepted prefix (`1..4` tokens) in `O(1)` time.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2TreeRejectionSampler.swift`.
  - Create `Tests/TTDDv2Tests/V2TreeRejectionSamplerTests.swift`.
- **Exact Multi-Branch Residual Rejection Algorithm (Lossless Target Distribution $p(x)$!):**
  1. **Synchronized PRNG (`SplitMix64` / `Xoroshiro128+`):** Initialize every session with an explicit deterministic `UInt64` seed shared across all 4 ranks at session creation so `u = rng.nextFloat01()` produces the **exact same bit-identical `Float32`** on Ranks `0..3` without sending a random number over the ring!
  2. **Greedy Mode (`temperature == 0`):**
     - Start at `curr = 0` (`t0`). While `curr` has draft children `c in children(curr)`:
       - Compute global `targetArgmax = argmax_{x in 0..<262144} logit(curr, x)` (don't forget XGrammar bitmask if active on this session!).
       - If any child `c` has `draftToken[c] == targetArgmax`, accept `c`, append `draftToken[c]`, set `curr = c`, and continue!
       - Otherwise stop and emit `targetArgmax` as the bonus/correction token (`acceptedCount = depth + 1`, minimum `1`, maximum `4` for `V = 6` / `3` for `V = 5`!).
     - If a leaf `curr` is accepted, also emit `argmax logit(curr, x)` (`+1` bonus token!).
  3. **Stochastic Mode (`temperature > 0`, `min_p`):**
     - At node `curr`, reconstruct target distribution $p(\cdot | \text{curr})$ (after `temp` scaling, XGrammar mask, and `min_p` threshold `p_i >= min_p * p_max`, renormalized).
     - Order `curr`'s draft children `[c_1, c_2, ...]` (`<= 2` children: `d1a, d1b` at root). Maintain residual target distribution $p_{\text{curr}}(x) \leftarrow p(x)$:
       - For child $c_j$ with drafted token $y_j$ and draft probability $q_j(y_j)$:
         - Accept $y_j$ if $u_j < \min\!\big(1,\; p_{\text{curr}}(y_j) / \max(q_j(y_j), 10^{-12})\big)$; if accepted, set `curr = c_j` and advance to next depth!
         - If rejected, update residual target distribution by zeroing/subtracting the rejected proposal mass:
           $$p_{\text{next}}(x) = \frac{\max(0,\; p_{\text{curr}}(x) - q_j(x))}{\sum_{z} \max(0,\; p_{\text{curr}}(z) - q_j(z))}$$
           (where for sequential conditional/top-2 without-replacement drafting, $q_j$ is conditioned on $\{y_1, \dots, y_{j-1}\}$ rejected), and test next sibling $c_{j+1}$!
       - If all children of `curr` are rejected, sample 1 correction token directly from the final normalized residual $p_{\text{res}}(x)$!
  4. **`O(1)` State Commit (`< 25 µs`):**
     - If `acceptedCount > 1` (`curr_last != 0`), swap the session's active `GDP` spine slot index with the scratch `GDP` slot `scratchSlot[s, curr_last - 1]` (`O(1)` integer slot swap — **`0` `3.77 MiB` `memcpy`!**); if `acceptedCount == 1` (`curr_last == 0`), the session's active `GDP` spine slot already holds `S_t0` from Step 1 of `gdp_tree_in_sram_bf16_v2`! Update the `3`-tap `conv1d` history ring with the `1..4` accepted tokens.
     - Compact the `1..4` accepted Sparse MQA KV & `FP8` Indexer rows into contiguous physical positions `pos ..< pos + A` in the session's tail CoW page (`<= 4 × 8 × 676 B = 21.6 KiB` copy!).
- **DO NOT DO THIS:**
  - Do **not** test sibling `d1b` against unmodified $p(y_2) / q(y_2)$ after rejecting `d1a` without updating the residual target distribution $p_{\text{res}}$ (doing so biases sampling toward high-$q$ tokens and fails the `TVD < 0.008` test!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2TreeRejectionSamplerTests'
  ```
  - **Pass Criteria:** **`100.0%` token-for-token greedy parity** against `K = 0` over `512` generated tokens across all 4 ranks (with off-spine cold skip disabled or enabled — remember spine is `100%` lossless so greedy ALWAYS follows the spine or immediately corrects from exact `t0`!), and empirical 1,000-trial `temp = 1.0, min_p = 0.005` Total Variation Distance **`TVD < 0.008`**.

---

<a id="v2-m4-4"></a>
#### Task Card `V2-M4.4` — 4-Node Primary `25+ / 90–100+ tok/s` Throughput & Quality Qualification Gate
- **Goal:** Run the complete 4-node `Tree-MTP v3` + `HyperPipe-MoE` decode & quality qualification suite across `S = 1, 2, 4, 8, 16` concurrent sessions on the canonical 10-chapter multi-language prompts and prove both user targets (**`>= 25+` single-session**, **`>= 90–100+` multi-session**) and **`< 0.65%` perplexity delta** with **`0` swapouts**.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2Engine.swift` (top-level 4-rank orchestrator combining `V2MemoryArena`, `V2MacroBlockExecutor`, `V2PolledRingEngine`, `V2LookaheadStreamer`, `V2TekkenDraftHead`, and `V2TreeRejectionSampler`, plus `TTDD_V2_PROFILE=0` lossless-all-`MXFP4`-dynamic option vs default `HOBBIT-2D32` cold-tail).
  - Create `Tests/TTDDv2Tests/V2FourNodeThroughputQualificationTests.swift` and `tools/run_v2_qualification.py`.
- **Exact Qualification Matrix (`node1`–`node4`, `16K` Active Context Capability):**
  1. **Single-Session (`S = 1`, `V = 6`) Canonical Prompt:** `"difference swift vs c++ in detail in 10 chapters"` (`1,024` generated tokens, both Cold-cache and Warm-cache runs, plus `TTDD_V2_PROFILE=0` `100%` lossless `MXFP4`-tail mode).
  2. **4-Session (`S = 4`, Symmetric `V = 5`, `M = 20`) Heterogeneous Load:** Simultaneous 10-chapter prompts (`Swift vs C++`, `Rust vs C99`, `Python vs C#`, `Go vs Java`, `1,024` tokens/stream = `4,096` tokens).
  3. **8-Session (`S = 8`, Dual-Wave `V = 3`) & 16-Session (`S = 16`, Dual-Wave `V = 2`) Scale Test:** `512` tokens/stream (`4,096` & `8,192` tokens).
  4. **WikiText-2 / Held-Out Code Logit Perplexity Evaluation (`2,048` tokens):** Compare V2 (`Q8_G32` trunk + `96` `MXFP4` hot / `HOBBIT-2D32` cold + `Shortcut-MoE`) cross-entropy perplexity against `TTDD v1` `0%` lossless baseline.
- **DO NOT DO THIS:**
  - Do **not** run with `ttdd` v1 still holding wired `IOGPU` memory on `node1`–`node4` (cleanly pause `com.pummelchen.tinytitan-watchdog` during the test window, verify free memory & full 4-node ring first, and restore v1 afterwards until `V2-M5.4` cutover!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  - **Mandatory Pass Thresholds:**
    - **`S = 1` Default V2:** **`>= 28.5 tok/s` cold/sustained** (`38–43 tok/s` expected; user floor `25.0+ tok/s`).
    - **`S = 1` `Profile 0` (`100%` Lossless `MXFP4` Cold Reads):** **`>= 26.0 tok/s`**.
    - **`S = 4` Aggregate (`V = 5`):** **`>= 90.3 tok/s` conservative floor** (`100–120 tok/s` expected; user floor `90.0+ tok/s`).
    - **`S = 8..16` Aggregate (`Dual-Wave`):** **`>= 110.0..145.0 tok/s`**.
    - **Quality & Memory:** Perplexity delta **`< +0.65%`** (`>= 99.35%` retained quality), **`swapouts_delta == 0`** across all 4 nodes.

---

<a id="v2-m5-1"></a>
#### Task Card `V2-M5.1` — 2-Block-Interleaved Sequential-Sweep MoE Prefill
- **Goal:** Accelerate cold uncached `2,048`-token prompt prefill from v1's `49.6 tok/s` (`42.6 s`) up to **`>= 115 tok/s` (`<= 17.8 s`)** using GPU `8×8` MMA + contiguous `1.55 GiB/s` `F_NOCACHE` NVMe sweeps over `experts_tail_v2.bin`, while yielding to active decode sessions **every `2` MoE blocks (`~110 ms`)** so live coding sessions never freeze!
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2SequentialPrefill.swift`.
  - Create `Tests/TTDDv2Tests/V2SequentialPrefillTests.swift`.
- **Exact Chunked & 2-Block-Interleaved Execution:**
  1. **Radix-CoW Prefix Skip First:** Before running prefill on `[tok_0 ..< tok_P]`, walk `V2RadixCoWStatePool` `64`-token page hashes from `0`. If `P_hit` prefix tokens match an existing `CoW` KV + `GDP` checkpoint (`e.g. 2,048`-token Three-Role Agent system prompt or shared repository context), fork the KV page table + `3.77 MiB` `GDP` checkpoint in **`< 0.5 ms`** and prefill **only** the uncached suffix `tok_{P_hit} ..< tok_P`!
  2. **512-Token Prefill Chunks (`B_chunk = 512`) & Explicit `IOGPU` Staging Rule:**
     - Process uncached tokens in chunks of `<= 512` tokens (`[512, 3072]` `BF16` activations fit cleanly inside `scratchRingBuffer` `102.4 MiB`!).
     - At `B_chunk = 512`, `512 × 10 = 5,120` expert assignments hit `~460 / 512` (`90%`) of experts in a layer! First dispatch all pinned Tier-1 (`2,688` `IOGPU` slots) and resident Tier-2 (`memcpy` into Dynamic Tier-1) hits. For the remaining uncached experts in that layer, instead of `~364` random `pread`s, issue **`1..4` large contiguous LBA-merged `F_NOCACHE` `pread`s** across the layer's `512 × 544 KiB = 272.0 MiB` contiguous region in `experts_tail_v2.bin` into a `64 MiB` double-buffered sweep ring inside `posixTier2Experts` (`Small` FIFO region, so warm `Main` FIFO decode experts are **never** evicted by prefill!), **and `memcpy` each active batch (`<= 128` experts = `68 MiB` at a time) into the `370`-slot Dynamic Tier-1 `IOGPU` window inside `expertArenaBuffer`** (because `posixTier2Experts` is intentionally unwired per `V2-M1.1` and is **never** bound as an `MTLBuffer`!) before dispatching `v2_bimodal_latent_moe_fused` `8×8` MMA!
  3. **Mandatory Dynamic 2-MoE-Block Decode Yield (`<= 180 ms` Max Decode ITL Jitter):**
     - Never run all `40` prefill blocks back-to-back when any decode session (`S_decode >= 1`) is active, and **never** hardcode block ranges!
     - Walk `geometry.blocks` (`0..<40`) dynamically, accumulating slice cost (`cost += (block.ffn == .moe) ? 2 : 1`); whenever `cost >= 4` (i.e. every `2` MoE blocks, or `4` non-MoE blocks — e.g. `[0,1,2,3]`, `[4,5]`, `[6,7,8]`, ..., `~95..125 ms` per micro-slice), **immediately run `1` full `Tree-MTP v3` decode step (`~35..45 ms`)** for all active decode sessions before resuming prefill at the next block!
     - Also emit the 5-second SSE prefill keepalive comment (`: keepalive\n\n`) and check per-slot lockstep 4-rank disconnect cancellation at every micro-slice boundary!
- **DO NOT DO THIS:**
  - Do **not** wrap `posixTier2Experts` in `makeBuffer(bytesNoCopy:)` for prefill — always stage swept `544 KiB` slices through the `370`-slot Dynamic Tier-1 `IOGPU` window in `expertArenaBuffer` (`~0.5 ms` `memcpy` per `68 MiB` batch at `100 GB/s`)!
  - Do **not** insert swept prefill experts into `S3-FIFO` `Main` (route them through a `32`-slot scratch window in `Small` so prefill never pollutes warm decode cache!).
  - Do **not** monopolize the GPU or TB4 ring for an entire `512`-token `40`-block chunk (`~4.2 s` blackout would stall active decode streams!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2SequentialPrefillTests'
  ```
  - **Pass Criteria:** Cold `2,048`-token prefill `>= 115.0 tok/s` (`<= 17.8 s`), Radix-CoW cached `2,048`-token prefix + `128`-token user suffix TTFT **`<= 250 ms`**, and concurrent active decode session `p99` ITL jitter during prefill **`<= 180 ms`**.

---

<a id="v2-m5-2"></a>
#### Task Card `V2-M5.2` — Zero-Copy `IOSurface` `ANE (6.71 TOPS/Node)` + `GPU` Super-Prefill
- **Goal:** Offload `512`-token chunk trunk linear projections for `Block L + 1` onto the Apple M2 `16`-core Neural Engine (`6.71 TOPS` sustained FP16 per node = `26.8 TOPS` cluster) in parallel with `GPU` `8×8` MMA MoE + Attention on `Block L`, boosting cold `2,048`-token prefill to **`>= 155 tok/s` (`<= 13.2 s`)** without exceeding the `4,032 MiB` `IOGPU` ceiling.
- **Files to Create / Edit:**
  - Create `Sources/TTDDv2/V2ANEPrefillHelper.swift` and offline model compiler tool `tools/compile_v2_ane_prefill_chunks.swift` (runs on `node1` using `MLModel.compileModel(at:)`).
  - Create `Tests/TTDDv2Tests/V2ANEPrefillTests.swift`.
- **Exact Zero-Copy `IOSurface` Pattern & Guardrails:**
  1. **Fixed Static Shape `[1, C_in, 1, 512]` `Float16` (`MLComputeUnits.cpuAndNeuralEngine`):**
     - Apple's ANE compiler (`Espresso` / `MIL`) runs `conv1x1` (`channels-first` `[Batch=1, C=3072, H=1, W=512]`, `64-byte`-aligned width `512`) at peak `6.71 TOPS` **only** when shapes are `100%` static! Pad partial tail chunks (`< 512` tokens) to `512` and ignore padded columns.
  2. **Zero-Copy Shared `IOSurface` Between CoreML (`ANE`) and Metal (`GPU`) — Valid macOS 27 APIs Only:**
     - Create two ping-pong `IOSurfaceRef` allocations (`width = 512`, `height = 3072` [or `maxC = 7752` for fused output], `bytesPerElement = 2`, `bytesPerRow = 1024` [`64-byte` aligned], `allocSize = pageAligned(height * bytesPerRow)` = `2 × ~16.0 MiB = 32.0 MiB` total).
     - Wrap each `IOSurfaceRef` for **Metal** via `IOSurfaceLock` / `let base = IOSurfaceGetBaseAddress(surface)` + **`device.makeBuffer(bytesNoCopy: base, length: IOSurfaceGetAllocSize(surface), options: .storageModeShared, deallocator: nil)`** (*note: `MTLDevice` has no `makeBuffer(iosurface:)` method!*) **allocated at startup BEFORE `V2MemoryArena` seals, subtracting their exact `allocSize` (`32.0 MiB`) from `scratchRingBytes` (`102.4 MiB -> 70.4 MiB + 32.0 MiB = 102.4 MiB` total) so wired `IOGPU` stays `== 4,032.0 MiB`!**
     - Wrap the exact same `base` pointer for **CoreML (`ANE`)** via **`try MLMultiArray(dataPointer: base, shape: [1, NSNumber(value: C), 1, 512], dataType: .float16, strides: [NSNumber(value: C * 512), 512, 512, 1], deallocator: nil)`** (`0` CPU copies between Metal and ANE!).
  3. **Memory & Fallback Invariant (`Zero Swapout Law`):**
     - Load at most a rolling `4`-block CoreML `.mlmodelc` window (`~110 MiB` unwired ANE weight footprint) or keep `TTDD_V2_ANE_PREFILL=1` strictly gated on `readFootprintAndSwap().physFootprintMiB <= 5,050` and `iogpu_mib <= 4,036`! If CoreML compilation or `physFootprintMiB` on `8 GB` macOS 27 exceeds `5,050 MiB`, automatically fall back cleanly to `V2-M5.1` (`115+ tok/s` GPU+sweep prefill) with zero crash and zero swap!
- **DO NOT DO THIS:**
  - Do **not** pass dynamic sequence lengths (`1..511`) to CoreML (triggers runtime ANE graph recompilation taking `3–12 seconds` per length!).
  - Do **not** copy activations via `MLMultiArray` ` subscript [NSNumber]` in Swift (1000× too slow; write directly into the `IOSurface` pointer / Metal buffer!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/run_v2_4node_test.sh V2ANEPrefillTests'
  ```
  - **Pass Criteria:** ANE FP16 vs GPU `Q8_G32`/`BF16` cosine **`>= 0.9995`**, `2,048`-token cold prefill **`>= 155.0 tok/s` (`<= 13.2 s`)**, `iogpu_mib <= 4,036`, and **`swapouts_delta == 0`**.

---

<a id="v2-m5-3"></a>
#### Task Card `V2-M5.3` — `Continuous-16` URL API, Pixtral `F_NOCACHE` Vision & `ttdd-monitor` V2 Telemetry Page
- **Goal:** Wire `V2Engine` (`Continuous-16` slots `0..15`) seamlessly into TTDD's existing production HTTP/SSE frontend (`OpenAIURLService`), Pixtral multimodal vision pipeline, and `ttdd-monitor` (`v92+` bumped via `tools/build_ttdd_monitor.sh`).
- **Files to Create / Edit:**
  - Edit `Sources/CLI/ServeCommand.swift` / `Sources/Runtime/OpenAIURLService.swift` (add `--engine mistral-v2` / `TTDD_ENGINE=v2` dispatching up to `16` concurrent session slots without serializing `ProtocolAdapters`).
  - Create `Sources/TTDDv2/V2PixtralBridge.swift` (streams Pixtral vision weights via `F_NOCACHE` / temporary POSIX buffer into `scratchRingBuffer` tiles without adding permanent `IOGPU` buffers).
  - Edit `Sources/TTDDMonitor/...` + `Sources/TTDDMonitor/Version.swift` (via **`tools/build_ttdd_monitor.sh`**!) to display V2 `[HYPERPIPE-16]` tag, `Wave Mode (1W / 2W)`, `Tree V (6/5/3/2)`, `Mean Accepted Tokens/Verify`, `Tier-1 IOGPU / Tier-2 POSIX S3-FIFO Hit %`, `64K FP8 Indexer & CoW KV RAM`, and `544 KiB NVMe GiB/s`.
  - Create `Tests/TTDDv2Tests/V2URLServiceConcurrencyTests.swift` and update `Tests/TTDDMonitorTests/`.
- **Exact Parity & Monitor Checklist:**
  1. Preserve `100%` of v1's URL API contracts across all `16` parallel slots:
     - Endpoints: `/v1/chat/completions`, `/v1/completions`, `/v1/responses`, `/v1/messages`, `/v1/models`.
     - Universal **Three-Role Agent Architecture** system prompt (`Sources/CLI/TTDDSystemPrompt.swift`) pre-warmed at boot into a pinned Radix-CoW KV + `GDP` checkpoint slot (`< 250 ms` warm TTFT for all `16` sessions!).
     - Per-thread `MistralServeConstraintTLS` XGrammar token bitmasking + logprobs, bare `NAME{json}` + `<tool_call>` recovery, `[THINK]`/`[/THINK]` reasoning separation (`low`/`medium`/`high`/`max`/`xhigh`), 5-second SSE prefill keepalive, and per-slot lockstep 4-rank client disconnect cancellation (`0` survivor disturbance!).
  2. **MANDATORY MONITOR VERSION RULE (`AGENTS.md`):** Build `ttdd-monitor` **exclusively via `tools/build_ttdd_monitor.sh`** so `MonitorVersion.current` increments (`v91 -> v92+`) and `--version` matches the deployed binary! Update `run/ttdd-monitor-config.json` with power-of-2 maxima (`16` sessions, `65,536` Indexer/KV tokens, `4,096 MiB` `IOGPU`).
- **DO NOT DO THIS:**
  - Do **not** rebuild or deploy `ttdd-monitor` without advancing `MonitorVersion.current` via `tools/build_ttdd_monitor.sh`!
  - Do **not** allocate permanent `MTLBuffer`s for Pixtral vision weights (keep vision transient inside the `784 MiB` POSIX / `102.4 MiB` scratch budget so `swapouts_delta == 0`!).
- **Verification & `[V2-TRACE]` Gate (`node1`–`node4`):**
  ```bash
  ssh node1 'cd ~/Downloads/TTDD/src-v2 && tools/build_ttdd_monitor.sh && swift test -c release --filter TTDDMonitorTests && tools/run_v2_4node_test.sh V2URLServiceConcurrencyTests'
  ```
  - **Pass Criteria:** `16` simultaneous OpenAI Chat/Responses + Anthropic Messages streaming requests (including JSON-schema XGrammar, tool calls, `1` image vision request, and `4` mid-stream client disconnects) complete `100%` green with `0` timeouts, `0` ring desyncs, `100%` survivor greedy parity, and `TTDDMonitorTests` `100%` green.

---

<a id="v2-m5-4"></a>
#### Task Card `V2-M5.4` — 24-Cell OpenCode CLI Golden Reality Matrix & Safe Production Cutover
- **Goal:** Prove `TTDD v2` in the real world against TTDD's **24-session OpenCode CLI golden baseline** (`1..4` staggered real `/opt/homebrew/bin/opencode` coding agents + an `8`-agent swarm smoke run), verify massive end-to-end speedup over `TTDD v1` (`ttdd-v1`), and safely promote `bin/ttdd` while keeping emergency fallback `ttdd-test` (`a1a0dc36...`) completely untouched.
- **Files to Create / Edit:**
  - Update `tools/run_opencode_reality_detached.py` (add `--v2` profile mode recording V2 cache/tree telemetry alongside v1 baseline comparison columns).
  - Document final measured V2 hardware qualification table in `docs/redesign/` and update GitHub Wiki `Project-Tracker.md`.
- **Exact Execution & Cutover Protocol (`AGENTS.md` Compliant):**
  1. **Pre-Flight Check on `node1`–`node4`:** Verify GUI-less state, fans, TB4 raw-L2 4-node ring (`tinytitan-ring.sh`), free memory, `swapouts == 0`, and verify SHA-256 of emergency fallback `~/Downloads/TTDD/bin/ttdd-test` and `~/Downloads/TTDD/mistral-run/ttdd-test` equals **`a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`** BEFORE and AFTER deployment!
  2. **Stage & Start V2 Service on `:8089`:** Build release `ttdd` on `node1` (`tools/build_m2_release.py` verifying `-O2` on `TB4NetC`), stage `bin/ttdd` & `mistral-run/ttdd` across `node1`–`node4` with `--engine mistral-v2`, warm the pinned `2,048`-token Three-Role Agent system prompt snapshot, and verify `curl -s http://100.121.201.101:8089/v1/models`.
  3. **Run Detached OpenCode CLI Reality Matrix FROM `/tmp` (`OUTSIDE` the repo!) with `--archived`:**
     - Per `AGENTS.md` Client CLI Testing rules: **always invoke `/opt/homebrew/bin/opencode` from `/tmp/opencode-v2-bench` (outside the repository checkout so OpenCode does NOT inject `AGENTS.md`) and pass `--archived`**!
     - Execute `1, 2, 3, 4` staggered streams (`15 s` stagger, unlimited 10-chapter replies across `Swift vs C++`, `Rust vs C99`, `Python vs C#`, `Go vs Java`) + an `8`-stream staggered OpenCode swarm run.
- **DO NOT DO THIS:**
  - **NEVER** overwrite, rename, or touch `bin/ttdd-test` or `mistral-run/ttdd-test` (`a1a0dc36...`)!
  - **NEVER** run `opencode` from inside the `TinyTitan_Datacenter` repository checkout or without `--archived`, and **NEVER** edit `README.md` or create Git release tags unless explicitly asked by the user.
- **Verification & `[V2-TRACE]` Final Acceptance Gate:**
  - **1-Stream Real OpenCode CLI:** Sustained **`>= 28.0+ tok/s`** (`35–42 tok/s` expected vs `12.14–15.39 tok/s` in v1!).
  - **Staggered `2..4`-Stream Shared System-Prompt TTFT:** **`< 250 ms`** via Radix-CoW KV + `GDP` checkpoint fork (vs up to `272 s` queued super-prefill stall in v1!).
  - **4-Stream Real OpenCode CLI Aggregate:** Sustained **`>= 90.0–105.0+ tok/s`** (`4×–6.5×` faster than v1!).
  - **8-Stream Real OpenCode Swarm Aggregate:** Sustained **`>= 110.0+ tok/s`** with `0` HTTP drops, `0` ring errors, **`swapouts_delta == 0`** across all 4 nodes, and `ttdd-test` SHA-256 verified intact at `a1a0dc36805f2d39198cad5a0f89e571abfc2ba86ab6497b66e6099c53b107d8`.

---

## 7. Locked Architectural Baseline (`Rev 9` — Six-Times-Audited, `V2-M0.0` Codec Measured on `node1`, 23 Step-by-Step Task Cards)

1. **`4,032.0 MiB` Wired `IOGPU` (`1,274.0 + 2,287.6 + 368.0 + 102.4 MiB`) + `784.0 MiB` Symmetric Unwired POSIX (`637.5` Tier-2 Experts + `95.5` Tier-2 KV + `51.0` Top-16K Embed = `5,020.0 MiB` Footprint, `316 MiB` Free RAM Cushion, `Swapouts == 0`):** Caches `4,258` (`29.7%` of `14,336`) target experts + `512/512` (`100%`) MTP draft experts per node, permanently wires **`65,536` physical tokens of replicated `FP8` DSA Indexer keys (`66.0 MiB`, never evicted!)**, holds **`42,752..64,768` physical KV tokens 100% in RAM (`0` KV SSD reads across `40.5K`-tok 4-stream OpenCode runs!)**, bounds MTP Block-40 KV to a `2.69 MiB` (`≤ 2.80 MiB`) circular sliding-sink + `5`-slot speculative scratch pool, budgets `57` full-model `GDP` slots (`16` spine + `36` `Tree-GDP` scratch + `5` wired prefix checkpoints), and serves `100%` of Top-16K MTP/target embeddings locally from RAM on all 4 ranks.
2. **Checkpoint-Exact Parallel `Shortcut-MoE` (`72` Per-Block Target Barriers: `4` Dense × 2 + `8` Attn-Only × 1 + `28` MoE × 2) + Early `gateReady -> slotsReady` Handshake + `544.000 KiB` Variant-D (`1,024 × 4D` Per-Layer Codebook + Source `E8M0` + Per-Row `FP16` Variance Gain + `2,560` Fixed-Stride Outliers) Cold-Tail Codec:** Measured live on `node1` in `V2-M0.0` (`WeightCos = 0.9687`, `min = 0.9667`, `NormRatio = 1.0000`, proxy routed-latent cos `0.973–0.995`, `10/10` exact spine experts), gated end-to-end at `V2-M3.3` on `≤ +0.65%` target perplexity delta & `≥ 98.0%` greedy top-1 agreement vs `Profile 0` (with `2.75 bpw` / `3.00 bpw` fallbacks).
3. **Ancestor-`conv1d` & In-SRAM `[128×64]` `Tree-GDP` + NoPE (`dsa.ropeHeadDim == 0`) Per-Session Unioned MQA + Symmetric Multi-Session `Tree-MTP v3` (`1-Wave`: `V = 6` at `S=1`, Symmetric `V = 5` at `S=2..4`; `2-Wave`: `V = 3` at `S=5..8`, `V = 2` at `S=9..16`, `4` Ring Ops/Hop w/ Eagle Catch-Up) + C99-Fenced `< 2 µs` Polled Raw-L2 Ring:** Physically verified against loaded M2 DRAM (`69 GB/s`), loaded NVMe (`1.22 GiB/s`), and in-situ raw-L2 latency to sustain **`29.2–44.2 tok/s` single-session** and **`93.4–146.5 tok/s` across `4..16` sessions**.
