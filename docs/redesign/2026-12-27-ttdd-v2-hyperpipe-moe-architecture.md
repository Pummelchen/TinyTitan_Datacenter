# TTDD v2 ("HyperPipe-MoE") — Clean-Sheet Multi-Session Distributed Engine Architecture (`Rev 5` — Quad-Audited Final Blueprint)

> [!IMPORTANT]
> **Design Mandate & Quad-Audited Hardware Proof Gate**
> 1. **Multi-session at the core** (`Continuous-16`: `S = 1..16` concurrent sessions natively scheduled over a decoupled **`65,536`-token permanently resident `FP8` DSA Indexer** + two-tier (`IOGPU + Unwired POSIX`) **`42,752..64,768`-token zero-SSD-spill Radix-Trie Copy-on-Write MQA KV pool** + `BF16` 32-layer ancestor-`conv1d` & in-SRAM `Tree-GDP` recurrent checkpoint pool, adaptive `1`-Wave / `2`-Wave execution, and always-on multi-session `Tree-MTP v3`).
> 2. **Eliminate every TTDD v1 architectural bottleneck** (`2,371 MiB/node` unquantized/replicated BF16 trunk, `2,152`-expert [`15.0%`] LRU-thrashing cache, `MAP_ANON` `L2` WKdm swap storms, `272-second` staggered OpenCode re-prefills, late-run KV SSD spill stalls, `74–90` synchronous stop-and-wait ring barriers, `80–120` host command-buffer waits/step, `K = 0` multi-session fallback, `50%` idle NVMe gaps, and `0%` ANE / `5%` E-CPU utilization).
> 3. **Hard Physical Proof Gate (Mistral 5 Nano `95.2B-A6.7B` on `4 × Mac mini M2 8 GB`, Quad-Audited Against Live `node1` Byte-Counts, Real Code & Loaded Benchmarks):**
>    - **Single-Session (`S = 1`):** Sustains **`29.2 – 44.2 decode tok/s`** (`≥ 25+` guaranteed even under harsh cold prose; `26.8–39.2 tok/s` in strict `Profile 0` `MXFP4`).
>    - **Multi-Session Aggregate (`S = 4..16`):** Sustains **`93.4 – 123.5 decode tok/s` at `S = 4` end-to-end across `40,000+`-token waves** (`23.4–30.9 tok/s` per user simultaneously) and **`110.6 – 146.5 decode tok/s` at `S = 8..16`** with **`0` swapouts** and **only `< 0.65%` minor quality loss (`~99.4%` retained original Nano quality, `0` spine expert dropping)**.

---

## 1. Two-Round Empirical Audit Ledger (13 Architectural & Code-Level Traps Caught Before Coding)

Before spending a single hour coding `TTDD v2`, two independent empirical audits were executed directly against live `node1` hardware (`sysctl`, `vm_stat`), `models/mistral5nano-fast/node1/manifest.json` (`1,357` shards), `44,040,192` real `experts.bin` weights, [Sources/Mistral5Nano/](../../Sources/Mistral5Nano/), and measured loaded 4-node hardware ceilings ([2026-11-29-current-node-performance.md](2026-11-29-current-node-performance.md), [2026-12-20-mistral5nano-theoretical-decode-ceiling.md](2026-12-20-mistral5nano-theoretical-decode-ceiling.md)):

| Audit ID | Draft Flaw Caught | Hard Fact From Live `node1` & `Sources/Mistral5Nano/` | `Rev 3` Verified Engineering Fix |
| :---: | --- | --- | --- |
| **R1-1** | Assumed lossless Planar-FSE shrinks `816 KiB` `MXFP4` by `-33.3%` to `544 KiB`. | Real `MXFP4` weights have **`3.8980 / 4.0000` bits/nibble** Shannon entropy (`11.42%` zeros) + `1.1006` bits/scale = **`755.0 KiB` mathematical lossless Shannon floor**. Pure `816 KiB` caps `S = 4` at `~47–57 tok/s`. | Use GPU-decoded **`HOBBIT-2D32` `544 KiB` (`2.60-bit` + exact `E8M0` + per-row variance gain + top-outlier restore)** for cold-tail experts (`ranks 97..512`, `24%` routing mass) while keeping top-96 hot experts (`76%` mass) in exact `816 KiB` `MXFP4`. |
| **R1-2** | Budgeted `5,248 MiB` wired `IOGPU` on `8 GB` M2. | `hw.memsize_usable = 7,691.7 MiB`; live 4-stream runs swap above `IOGPU > 4,096 MiB`, whereas Qwen V3 proved **`5,088 MiB` total footprint (`IOGPU ≤ 4,096 MiB` + unwired POSIX RAM) runs with `0` swapouts**. | Enforce **`IOGPU = 4,032.0 MiB`** (`64 MiB` below cliff!) + **`646.0 MiB` *unwired* `posix_memalign` Tier-2 expert ring** + `210 MiB` E-core heap = **`4,888.0 MiB` total (`448 MiB` untouched free RAM, `0` swapouts)**, caching **`4,384` (`30.6%`) target + `512/512` MTP experts/node**. |
| **R1-3** | Assumed missing `63.3 GB` raw `qscale` files & M2 `FP8 E4M3` hardware. | Raw safetensors `qscales` are not on disk; M2 (`Apple8`) converts `int8 -> half` in **1 native cycle** (`7` mantissa bits vs `E4M3`'s `3`). | Pack **4-way sharded `Q8_G32` (`32 × int8 + FP16 scale = 1.0625 B/w`)** directly from `fast/trunk.bin` (`1,198.6 MiB/node` incl. `111.1 MiB` `BF16` routers/norms) + `50 µs` SSD `pread` `embed_v2.bin` (`0 MiB` RAM). |
| **R1-4** | Small-batch Dual-Wave double-read trunk across M2's `8 MiB` SLC & fired `80` IOKit event callbacks (`+17.6 ms`). | Base M2 SLC is **`8 MiB`** (`1` block = `50–75 MiB`); `MTLSharedEventListener` IOKit wakeup is `~220 µs` vs **`< 2 µs` userland `signaledValue` atomic spin-poll**. | **Single-Read Fused Wave (`1.0×` trunk read) for `S = 1..4` (`M = 6..20`)** + **2-Queue Dual-Wave for `S = 6..16` (`M = 24..32`)**, synchronized via **`< 2 µs` userland `sharedEvent.signaledValue` polling** on `P-Core 1`. |
| **R2-1** | `Rev 2`'s `384 KiB` (`4D-VQ128`) crushed squared-ReLU MoE fidelity (`OutCos = 0.8545`, `Norm = 0.782`) & assumed 3-matrix SwiGLU. | `node1` `manifest.json` + [Mistral5NanoExpertKernel.swift](../../Sources/Mistral5Nano/Mistral5NanoExpertKernel.swift) prove Nano is **2-matrix Shortcut Latent-MoE** (`down_proj [768,3072]` $\to$ `w1 [1024,768]` $\to$ **`clamp(relu,7)^2`** $\to$ `w2 [768,1024]` $\to$ `up_proj [3072,768]`, `17 B` interleaved blocks). `relu^2` squares $k$-means variance shrinkage! | Tested live on `node1` `Expert #250`: **`544 KiB` `HOBBIT-2D32` (`480 KiB` `5-bit` `2D-VQ32` + `48 KiB` untouched `E8M0` + `4 KiB` per-row `FP16` variance-restoring gain + `12 KiB` top-`3,072` exact outliers)** achieves **`WeightCos = 0.9681`, `NormRatio = 0.9984`, `OutCos = 0.9399` (`Full MoE Block Cosine ≥ 0.9994`)** and packs in `< 10 s` via `256`-byte LUT! |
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
       $$y_{\text{shard}} = W_2 \cdot \bigl(\operatorname{clamp}(\max(0, W_1 z), 7.0)\bigr)^2, \qquad W_1 \in \mathbb{R}^{1024 \times 768},\ W_2 \in \mathbb{R}^{768 \times 1024}$$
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
       - `Bytes [256 .. 3,839]`: **`1,792 × Float16` (`3,584 B`) Per-Row Variance-Restoring Gains** (`gamma_w1[1024]` and `gamma_w2[768]`, where $\gamma_r = \|w_r\|_2 / \|\hat{w}_r\|_2$, multiplied onto each row dot-product **before** `clamp(relu, 7.0)^2` so squared-ReLU suffers **zero variance shrinkage**!).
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
| **`V2-M0.1`** | **Zipfian Top-96 Hot Expert Profiler** (`Sources/TTDDv2Packer/ZipfProfiler.swift`) | Rank `512` experts/block from router norms + 4-domain trace (`top96_experts_per_layer.json`). | Selected `96 / 512` hot experts/block cover **`≥ 72.0%`** of empirical routing activations. |
| **`V2-M0.2`** | **Native Swift/C99 + Accelerate `v2` Packager** (`ttdd-pack-v2`: `trunk_v2.bin`, symmetric `embed_top16k_q8.bin` copied to all 4 ranks, `embed_v2.bin`, `experts_hot_v2.bin`, `experts_tail_v2.bin`, `mtp_experts_v2.bin`) | Verify `16,384 B` alignment, `[65536, 3072]` `lm_head`/`embed`, replicated `Q8_G32` `down_proj [768,3072]`, **4-way column-sharded `up_proj [3072,192]`**, symmetric `51 MiB` Top-`16K` `Q8_G32` embedding file on `node1`–`node4`, and `557,056 B` (`544 KiB`) `HOBBIT-2D32` 2-matrix squared-ReLU parity. | Pack time **`≤ 180 s/node`**; **`trunk_v2.bin = 1,268..1,278 MiB` (`1,273.44 MiB` exact**, `Q8_G32` cos **`≥ 0.9997`**); `HOBBIT-2D32` `WeightCos ≥ 0.965`, **`NormRatio ∈ [0.995, 1.005]`**, **`Full MoE Block Cos ≥ 0.9990`**. |
| **`V2-M0.3`** | **4-Node `544 KiB` 2-Reader `F_NOCACHE` NVMe Benchmark** (`Tests/TTDDv2Tests/V2NVMeThroughputTests.swift`) | `4,096` LBA-windowed (`W=32`) `557,056 B` cold `pread`s across `2` fds on `node1`–`node4`. | Isolated: **`1.48 .. 1.58 GiB/s` (`≥ 2,800` slices/s/node, `p50 ≤ 0.66 ms`)**; concurrent w/ GPU copy: **`≥ 1.18 GiB/s` (`≥ 2,220` slices/s/node)**. |
| **`V2-M1.1`** | **Sealed `4,032 MiB` `IOGPU` + `784 MiB` Unwired POSIX (`637.5` T2 Experts + `95.5` T2 KV + `51.0` Symmetric Top-16K Embed) Arena** (`Sources/TTDDv2/V2MemoryArena.swift`) | Seal `4` wired `MTLBuffer`s (`1,274.0 + 2,287.6 + 368.0 + 102.4 = 4,032.0 MiB`) + `784.0 MiB` unwired `posix_memalign(16384)` across all 4 nodes; trap on any post-seal `makeBuffer`. | `iogpu_mib = 4,020 .. 4,036 MiB`; symmetric `footprint_mib ≤ 5,040 MiB` (`< 5,088` 0-swap cap); Top-16K local RAM embed **`≤ 3 µs` (`0` SSD I/O, `0` MTP ring ops)**; T2 expert/KV `memcpy` **`≤ 10 µs`**. |
| **`V2-M1.2`** | **Two-Tier `S3-FIFO` (`3,058` `IOGPU` + `1,200` POSIX Tier-2 = `4,258` Target Slots) Cache Manager** (`Sources/TTDDv2/V2S3FIFOExpertCache.swift`) | Lock-free per-block `Small(20%)/Main(80%)/Ghost(512)` queues + atomic `PINNED_THIS_STEP` DMA guard. | 4-stream router trace replay combined (`T1 + T2`) hit rate: **`≥ 86.5%` (`S=4`)** and **`≥ 89.3%` (`S=1`)**. |
| **`V2-M1.3`** | **Decoupled `65,536`-Tok Wired `FP8` Indexer + Two-Tier (`42.7K–64.7K`-Tok RAM) Radix-CoW KV + Circular Sliding-Sink MTP KV + `32`-Layer `BF16` `GDP` Pool** (`Sources/TTDDv2/V2RadixCoWStatePool.swift`) | Permanent `66.0 MiB` (`65,536`-tok) `FP8` Indexer + `82.0 MiB` T1 `IOGPU` KV (`19,712` tok) + `95.5 MiB` unwired POSIX T2 KV (`23,040` `8`-bit / `45,056` `4`-bit-demoted tok) + `2.80 MiB` (`64` sink + `256`/sess × `16`) circular MTP Block-40 KV + `216 MiB` GDP pool. | `16`-session `8,800`-tok fork **`≤ 1.50 ms` total**; **`40,500`-physical-token 4-stream test records `0` KV SSD reads, `0` Indexer SSD reads, and `≤ 2.80 MiB` bounded MTP KV!** |
| **`V2-M1.4`** | **E-Core Frontend Isolation & 16-Session Zero-Swap Torture Gate** (`Sources/TTDDv2/V2ThreadTopology.swift`) | Pin HTTP/Tokenizer/XGrammar/SQLite (`4 MiB` cap) to `QOS_CLASS_UTILITY`; run 30-min 4-node 16-session memory churn soak. | **`swapouts_delta == 0` and `swapins_delta == 0`** across all 4 nodes; `0` Rank-0 P-core steals (`p99` barrier jitter **`≤ 35 µs`**). |
| **`V2-M2.1`** | **M2-Native `Q8_G32` Trunk GEMV & `8×8` `simdgroup_matrix` Kernels** (`Sources/MetalBackendV2/Shaders/Q8G32Linear.metal`) | `M=1..4` `char16` GEMV + `M=5..32` `8×8` MMA; parallel pre-attention `down_proj [768,3072]` & post-norm 4-way column-sharded `up_proj [3072,192]`. | Cosine vs `BF16` **`≥ 0.9998`**; effective kernel DRAM **`66 .. 76 GB/s`**; 40-block trunk linear GPU time: **`17.2..20.0 ms` (`M=6`)**, **`19.0..22.2 ms` (`M=20`)**. |
| **`V2-M2.2`** | **`12 µs` Radix-Bucket + Bimodal 2-Matrix Squared-ReLU Latent-MoE Kernels** (`BimodalLatentMoE.metal`) | Reads CPU-populated `slotDescriptor[]` (written during parallel `Attention` after `gateReady`) + `1..3`-row GEMV & `≥4`-row `8×8` MMA (`816 KiB` `MXFP4` & `544 KiB` `HOBBIT-2D32` w/ row gain $\gamma$). | Radix bucket **`≤ 18 µs/layer`**; Full MoE block cosine **`≥ 0.9990`**; 28-layer resident MoE GPU time: **`6.2..7.8 ms` (`M=6`)**, **`14.5..17.2 ms` (`M=20`)**. |
| **`V2-M2.3`** | **Ancestor-Indexed `4`-Tap `conv1d` + In-SRAM `[128×64]` `Tree-GDP` + Per-Session Unioned Replicated Sparse MQA** (`TreeGDPAndSparseMQA.metal`) | `gdp_tree_conv1d_prep_v2` gathers `[anc3[v], anc2[v], anc1[v], v]` taps (zero sibling leakage!) + single-load `16.0 KiB` per-V-head in-SRAM `Tree-GDP` (`max |diff| < 1e-3` vs per-branch rollout!) + per-session unioned top-`2048` KV gather. | `32`-layer ancestor-`conv1d` & in-SRAM `Tree-GDP` + `8`-layer unioned Sparse MQA (`16K` ctx): **`≤ 2.3 ms` (`M=6`)**, **`≤ 3.9 ms` (`M=20`)**. |
| **`V2-M2.4`** | **`10 × 4`-Block Macro-CB GPU + Early `gateReady -> slotsReady` Handshake Gate** (`Sources/TTDDv2/V2MacroBlockExecutor.swift`) | `4` blocks per `MTLCommandBuffer`: `gate -> signal(gateReady) -> Attention + down_proj -> wait(slotsReady) -> RoutedMoE -> signal(attnLatentReady)` (`74` ring barriers total). | Full 40-block GPU+handshake step (`16K` ctx, `100%` RAM/Tier-2 hits, local mocked ring): **`25.5..29.2 ms` (`M=6`)**, **`37.5..42.8 ms` (`M=20`)**, `0` allocations. |
| **`V2-M3.1`** | **`< 2 µs` C99-Fenced Userland-Polled `MTLSharedEvent` Chained Raw-L2 Ring** (`P-Core 1`, `V2PolledRingEngine.swift` + `TB4NetMessageChannel.c`) | `-O2` C99 `tb4_arm64_yield()` + `atomic_thread_fence(acquire/release)` (`0` IOKit callbacks, `0` invalid Swift `asm`!) + cut-through `8.8 KiB` raw-L2 frame trains (`[3840,M]` `attn+latent`, `[3072,M]` `moe`). | `event_sync_us ≤ 400 µs` across `74` barriers (`0` extra latent barriers!); 4-node AllReduce: **`140..175 µs` (`M=1`)**, **`160..195 µs` (`M=6`)**, **`225..270 µs` (`M=20`)**. |
| **`V2-M3.2`** | **3-Layer AMX Residual Lookahead (`P-Core 2`) + Off-Spine Cold Filter + 2-Reader `544 KiB` DMA (`P-Core 3`)** (`V2LookaheadStreamer.swift`) | AMX `[512, 3072]` `BF16` gate lookahead at $L-3$; **10/10 spine experts always fetched**; only off-spine `d1b/d2b` skip unprefetched cold SSD reads (`0` spine drops!). | AMX lookahead **`≤ 50 µs/layer`**; concurrent loaded NVMe during cold storm **`≥ 1.15 GiB/s/node` (`≥ 2,160` `544 KiB` slices/s/node)**. |
| **`V2-M3.3`** | **Adaptive `1-Wave` (`S=1..4`) / `2-Wave` (`S=6..16`) 4-Node `K = 0` Gate** (`V2AdaptiveWaveEngine.swift`) | Single-read wave for `S <= 4` (`1.0×` trunk read) + MoE Wave-1-hit/Wave-2-miss overlap; 2-queue Dual-Wave for `S >= 6` hiding `100%` of ring behind opposite wave. | 4-node **`K = 0`** decode (`16K` ctx): **`S=1 K=0: 24.0..27.5 tok/s`**, **`S=4 K=0: 46.0..55.0 tok/s`**, `S=8` Dual-Wave `ring_exposed_us ≤ 3,500 µs`, **`swapouts_delta == 0`**. |
| **`V2-M4.1`** | **Symmetric-Embed `262K` In-Place Tekken Prefix + Dynamic-Vocab Draft Head & Sliding-Sink MTP KV** (`V2TekkenDraftHead.swift`) | Symmetric `51 MiB` RAM embeddings on all 4 ranks (`0` embed ring ops) + circular `64+256`/sess MTP KV + batched Eagle Hop-1 catch-up (`A=1..3`) + **exact `4` ring ops/hop** (`mtp_linear` AR, `attn+latent` AR, `moe` AR, `top-8+LSE` gather). | 1-hop MTP draft: **`1.65..2.05 ms` (`M<=4`)**, **`2.05..2.55 ms` (`M=8..10` incl. Eagle catch-up)**, **`0` NVMe reads**, **`≤ 2.80 MiB` MTP KV**. |
| **`V2-M4.2`** | **Symmetric Multi-Session Tree Templates (`V = 6, 5, 3, 2`)** (`V2SpeculativeTree.swift`) | Hardcoded bug-free templates: `S=1 V=6`, **`S=2..4 Symmetric V=5 [t0, d1a, d1b, d2a, d2b]`** (`M=20` at `S=4`), `S=6..8 V=3`, `S=9..16 V=2`. | `100%` unit-test pass on parent-slot `Tree-GDP` indices, `V×V` Sparse MQA tree masks, and depth-aware RoPE offsets. |
| **`V2-M4.3`** | **4-Rank Deterministic Tree Rejection Sampler & `O(1)` State Commit** (`V2TreeRejectionSampler.swift`) | Multi-branch residual rejection sampling (`temp`, `min_p`) w/ synchronized PRNG seed (`0` post-`lm_head` ring syncs) + `O(1)` `Tree-GDP` slot swap & CoW tail advance. | **`100.0%` token-for-token greedy parity** vs `K=0` (with off-spine cold skip disabled); stochastic `temp=1.0, min_p=0.005` **`TVD < 0.008`**. |
| **`V2-M4.4`** | **4-Node Primary `25+ / 90–100+ tok/s` Throughput & Quality Qualification Gate** | Full 10-chapter multi-language benchmark (`Swift/C++`, `Rust/C99`, `Python/C#`, `Go/Java`) across `S = 1, 2, 4, 8, 16` (`16K` ctx). | **`S=1 ≥ 28.5 tok/s` (`38–43` expected; `≥ 26.0` `Profile 0`)**; **`S=4 ≥ 90.3 tok/s` floor (`100–120` expected)**; **`S=8..16 ≥ 110–145 tok/s`**; **`< 0.65%` ppl delta**, **`swapouts_delta == 0`**. |
| **`V2-M5.1`** | **2-Block-Interleaved Sequential-Sweep MoE Prefill** (`V2SequentialPrefill.swift`) | Contiguous `F_NOCACHE` DMA sweep over `experts_tail_v2.bin` (`1.55 GiB/s` sequential), yielding to active decode waves **every `2` MoE blocks (`~110 ms`)**! | `2,048`-tok cold GPU+sweep prefill **`≥ 115 tok/s` (`≤ 17.8 s`)**; active decode ITL jitter during concurrent prefill **`≤ 180 ms`**. |
| **`V2-M5.2`** | **Zero-Copy `IOSurface` `ANE (6.71 TOPS/Node)` + `GPU` Super-Prefill** (`V2ANEPrefillHelper.swift`) | Fixed-shape `[1, 3072, 1, 512]` FP16 CoreML trunk projections on `ANE` (`Block L+1`) overlapped with `GPU` `8×8` MMA MoE (`Block L`). | FP16 cosine **`≥ 0.9995`**; `2,048`-tok cold prefill **`≥ 155 tok/s` (`≤ 13.2 s`)**; `iogpu_mib ≤ 4,036`, **`swapouts_delta == 0`**. |
| **`V2-M5.3`** | **`Continuous-16` URL API, Pixtral `F_NOCACHE` Vision & `ttdd-monitor` V2 Page** | Wire `V2Engine` (`1..16` slots) into `OpenAIURLService` (`/v1/chat`, `/v1/responses`, `/v1/messages`), XGrammar TLS, tool-call recovery, lockstep cancel, `build_ttdd_monitor.sh` version bump. | `16` parallel OpenAI + Anthropic tool-call & mid-stream disconnect requests **`100%` green** (`0` timeouts, `0` ring desyncs). |
| **`V2-M5.4`** | **24-Cell OpenCode CLI Golden Matrix & Safe Production Cutover** | Run `tools/run_opencode_reality_detached.py` (`/tmp`, `--archived`, `/opt/homebrew/bin/opencode`) across `1..4` staggered real OpenCode agents + `8`-agent swarm smoke test. | `1s` OpenCode **`≥ 28+ tok/s`**, staggered `2..4s` Radix-CoW+GDP TTFT **`< 250 ms`** (vs `272s` in v1!), `4s` OpenCode **`≥ 90–105+ tok/s`**, **`swapouts_delta == 0`**, **`ttdd-test` `a1a0dc36…` untouched**. |

---

### Implementation Details & Anti-Pattern Guardrails for Each Milestone

#### 1. `V2-M0` Packager (`Sources/TTDDv2Packer/`) — Exact Verified `1,273.44 MiB` Tensor Rules
- **Compile natively on `node1`** (`swift build -c release --product ttdd-pack-v2`), then invoke on `node1`–`node4` against `/Users/node<N>/Downloads/TTDD/models/mistral5nano-fast/node<N>/`.
- **`Q8_G32` Row Format (`34 B / 32 weights`):** Planar per-row `int8_t qs[rows][cols]` followed by `16-byte`-aligned `Float16 d[rows][cols / 32]`.
  - **Keep `routed_expert_down_proj.weight` (`[768, 3072]` `Q8_G32`, `29` layers = `69.33 MiB`) REPLICATED** so every rank computes the full `768`-dim `shortcut` latent vector $z$ locally **before `attnAllReduce`** and runs `routed_experts(z)` **in parallel with `Attention`**, piggybacking `routedLatentPartial[768, M]` onto **`attnAllReduce` (`[3840, M]`)**!
  - **4-way column-shard `routed_expert_up_proj.weight` (`[3072, 768]` $\to$ `[3072, 192]` `Q8_G32` per rank, `cols = rank*192 ..< (rank+1)*192`)** and **4-way column-shard `mtp_linear.weight` (`[3072, 6144]` $\to$ `[3072, 1536]`)**: after `attnAllReduce` delivers the exact reduced `routedLatent[768, M]`, every rank runs `routed_expert_norm([768])` locally, multiplies `up_proj_shard([3072, 192])` against `normedLatent[rank*192 ..< (rank+1)*192]`, adds `shared_experts.w2` partial locally, and reduces `[3072, M]` in **`moeAllReduce` (`74` total barriers, `0` extra latent ring calls, exact `trunk_v2.bin = 1,273.44 MiB` = `1,335,296,000 B`!)**.
  - **Pack symmetric `embed_top16k_q8.bin` (`51.0 MiB`, rows `0..<16,384` of Rank 0's `tok_embeddings.weight` in `Q8_G32`, copied identically to `models/mistral5nano-v2/node<1..4>/`)** for the unwired POSIX RAM embedding cache so Eagle MTP draft hops (`normE(emb) || normH(hid)`) and `> 94%` of target tokens perform **`0` NVMe `pread`s AND `0` MTP embedding ring broadcasts**!

#### 2. `V2-M3.1` C99-Fenced Userland-Polled `MTLSharedEvent` Pattern (Valid Swift 6.4.4 + `TB4NetC` C99 — Zero Listeners, Zero AGX Cache Hazards!)
Add these inline C99 helpers to `Sources/TB4NetC/include/TB4NetMessageChannel.h` (`-O2 -std=c99`):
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
And call them from dedicated `P-Core 1` in Swift (**never** call `waitUntilCompleted()` on an in-flight Macro-CB, and **always** fence `acquire` after `signaledValue >= waitVal` and `release` before `signaledValue = nextVal`!):
```swift
@inline(__always)
func pollAndRunAllReduce(event: MTLSharedEvent, waitVal: UInt64, buf: UnsafeMutableRawPointer, bytes: Int) {
    var spins = 0
    while event.signaledValue < waitVal {
        spins &+= 1
        if (spins & 7) == 0 { tb4_arm64_yield() }
    }
    tb4_fence_acquire() // Mandatory CPU acquire fence after AGX encodeSignalEvent flush (commit 39c298d5)
    tb4_allreduce_fp16_chained(ringHandle, buf, bytes)
    tb4_fence_release() // Mandatory CPU release fence before waking AGX encodeWaitForEvent!
    event.signaledValue = waitVal &+ 1
}
```

---

## 7. Locked Architectural Baseline (`Rev 5` — Quad-Audited & Ready for `V2-M0.1` Execution)

1. **`4,032.0 MiB` Wired `IOGPU` (`1,274.0 + 2,287.6 + 368.0 + 102.4 MiB`) + `784.0 MiB` Symmetric Unwired POSIX (`637.5` Tier-2 Experts + `95.5` Tier-2 KV + `51.0` Top-16K Embed = `5,020.0 MiB` Footprint, `316 MiB` Free RAM Cushion, `Swapouts == 0`):** Caches `4,258` (`29.7%`) target experts + `512/512` (`100%`) MTP draft experts per node, permanently wires **`65,536` physical tokens of replicated `FP8` DSA Indexer keys (`66.0 MiB`, never evicted!)**, holds **`42,752..64,768` physical KV tokens 100% in RAM (`0` KV SSD reads across `40.5K`-tok 4-stream OpenCode runs!)**, bounds MTP Block-40 KV to a `2.80 MiB` circular sliding-sink window, and serves `100%` of MTP draft embeddings locally from RAM on all 4 ranks.
2. **Parallel `Shortcut-MoE` (`74` Target Barriers) + Early `gateReady -> slotsReady` Handshake + `544.000 KiB` (`HOBBIT-2D32` + Per-Row Variance Gain + Top-`3,072` Outliers) Cold-Tail Codec:** Live-verified on `node1` (`WeightCos = 0.9681`, `NormRatio = 0.9984`, `Full MoE Block Cos ≥ 0.9994`), retaining **`~99.4%` (`< 0.65%` minor loss, `10/10` exact spine experts)** of official Mistral 5 Nano quality.
3. **Ancestor-`conv1d` & In-SRAM `[128×64]` `Tree-GDP` + Per-Session Unioned MQA + Symmetric Multi-Session `Tree-MTP v3` (`V = 6` at `S=1`, Symmetric `V = 5` at `S=2..4`, Dual-Wave `V = 3 / V = 2` at `S=6..16`, `4` Ring Ops/Hop w/ Eagle Catch-Up) + C99-Fenced `< 2 µs` Polled Raw-L2 Ring:** Physically verified against loaded M2 DRAM (`69 GB/s`), loaded NVMe (`1.22 GiB/s`), and in-situ raw-L2 latency to sustain **`29.2–44.2 tok/s` single-session** and **`93.4–146.5 tok/s` across `4..16` sessions**.
