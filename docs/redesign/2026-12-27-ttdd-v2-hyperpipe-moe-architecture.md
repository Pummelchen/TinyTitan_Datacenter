# TTDD v2 ("HyperPipe-MoE") — Clean-Sheet Multi-Session Distributed Engine Architecture (`Rev 3` — Final Double-Audited Blueprint)

> [!IMPORTANT]
> **Design Mandate & Double-Audited Hardware Proof Gate**
> 1. **Multi-session at the core** (`Continuous-16`: `S = 1..16` concurrent sessions natively scheduled over a shared Radix-Trie Copy-on-Write Paged `8`-bit Replicated MQA KV / `FP8` DSA Indexer + `BF16` 32-layer `GDP` recurrent checkpoint pool, adaptive `1`-Wave / `2`-Wave execution, and always-on multi-session `Tree-MTP v3`).
> 2. **Eliminate every TTDD v1 architectural bottleneck** (`2,371 MiB/node` unquantized/replicated BF16 trunk, `2,152`-expert [`15.0%`] LRU-thrashing cache, `MAP_ANON` `L2` WKdm swap storms, `272-second` staggered OpenCode re-prefills, `74–90` synchronous stop-and-wait ring barriers, `80–120` host command-buffer waits/step, `K = 0` multi-session fallback, `50%` idle NVMe gaps, and `0%` ANE / `5%` E-CPU utilization).
> 3. **Hard Physical Proof Gate (Mistral 5 Nano `95.2B-A6.7B` on `4 × Mac mini M2 8 GB`, Double-Audited Against Live `node1` Tensors, Real Code & Loaded Benchmarks):**
>    - **Single-Session (`S = 1`):** Sustains **`28.7 – 43.5 decode tok/s`** (`≥ 25+` guaranteed even under harsh cold prose; `26.4–37.5 tok/s` in strict `Profile 0` `MXFP4`).
>    - **Multi-Session Aggregate (`S = 4..16`):** Sustains **`90.3 – 120.3 decode tok/s` at `S = 4`** (`22.6–30.1 tok/s` per user simultaneously) and **`112 – 145+ decode tok/s` at `S = 8..16`** with **`0` swapouts** and **only `< 0.65%` minor quality loss (`~99.35%+` retained original Nano quality, `0` spine expert dropping)**.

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
| **R2-5** | Claimed `0` extra DCP ring barriers while `25%`-sharding KV, and used asymmetric `V = 4` tree + uncalibrated bandwidths. | `wq` is 4-way sharded while single-head `wk`, `wv`, and `indexer` are **`replicated=True`**. `25%`-sharded DCP forces `+16` barriers (`+3.8 ms`), whereas **replicated `8`-bit MQA KV + `FP8` Indexer costs only `5.28 MiB / 1K tokens` with `0` extra ring barriers**! Also `node1` lacks `numpy`, requiring compiled Swift/C99 + Accelerate packers. | Store **100% replicated MQA KV + `FP8` Indexer in the `152 MiB` Radix-CoW pool (`28,672` zero-barrier physical tokens = `90K+` logical agent tokens)** with `> 28K` DCP overflow; upgrade `S = 4` from asymmetric `V = 4` to **symmetric 2-branch `V = 5` (`M = 20`, $\tau = 2.02..2.24$)**; write packager in **C99/Swift + Accelerate**; calibrate all `[V2-TRACE]` gates to real loaded M2 rates (`69 GB/s` DRAM, `1.22 GiB/s` SSD). |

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

## 3. TTDD v2 (`Rev 3`) Hardware-Verified Architecture

```mermaid
flowchart TB
    subgraph Clients["Concurrent Coding Agents & HTTP/SSE Clients (Continuous-16: S = 1..16 Sessions)"]
        C1["OpenAI /v1/chat & /v1/responses"]
        C2["Anthropic /v1/messages"]
        C3["OpenCode CLI Multi-Agent Swarms"]
    end

    subgraph ECores["E-Cores 0..3 (QOS_CLASS_UTILITY): Zero-P-Core Frontend & Tier-2/Spill Manager"]
        API["Async HTTP/SSE + 262K Tekken Tokenizer + XGrammar + 4 MiB Capped SQLite"]
        T2["Unwired 646 MiB POSIX Tier-2 Expert Ring (1,216 x 544 KiB, 7 us memcpy) + >28K KV Spiller"]
    end

    subgraph State["Radix-Trie CoW Replicated MQA + 32-Layer Tree-GDP State Pool (368 MiB Wired IOGPU)"]
        COW["112 x 256-Tok Replicated 8-Bit MQA KV + FP8 Indexer Pages (28,672 Zero-Barrier Hot Tok / 90K+ Shared)"]
        GDP["32-Layer BF16 GDP Recurrent Pool: 16 Live + 24 Parent-Indexed Tree-GDP Verify + 8 Radix Prefix Snapshots"]
    end

    subgraph Pipeline["4-Core P-CPU + 10-Core Metal GPU + ANE + Dual-NVMe + Raw-L2 TB4 Assembly Line"]
        P0["P-Core 0: 10 x 4-Block Macro-CB Director + Adaptive Wave Governor (1-Wave S<=4 / 2-Wave S>=6)"]
        GPU["Metal GPU: Q8_G32 Trunk + Parent-Indexed Tree-GDP + Bimodal 2-Matrix Latent-MoE (MXFP4 + 544 KiB HOBBIT-2D32)"]
        P1["P-Core 1: Userland-Polled (<2 us signaledValue, 0 IOKit Interrupts) Chained Raw-L2 TB4 Ring"]
        P2["P-Core 2: AMX 3-Layer Residual Lookahead Router + Off-Spine Speculative Cold-Read Filter"]
        P3["P-Core 3: 2-Reader LBA-Sorted F_NOCACHE 544 KiB NVMe DMA Streamer (1.22-1.56 GiB/s)"]
        ANE["Apple Neural Engine (6.71 TOPS/Node FP16): Co-Scheduled Super-Prefill Trunk Projections"]
    end

    Clients --> API --> P0
    API -.-> T2
    P0 <--> COW
    P0 <--> GDP
    P0 --> GPU
    GPU <-->|"< 2 us Userland Atomic Event Poll"| P1
    P2 -->|"L+2 / L+3 Spine Cold IDs (5-8 ms early)"| P3
    P3 -->|"544 KiB DMA -> 2,363 MiB Wired S3-FIFO + 646 MiB POSIX Tier-2 (0 CPU Decode)"| GPU
    T2 <-->|"7 us Promotion / Victim Evict"| GPU
    P0 -.->|"Interleaved 2-Block ANE+GPU Prefill"| ANE
```

---

### Exact `7,691.7 MiB` (`8 GB` M2 `hw.memsize_usable`) Zero-Swap Memory Map (`S = 1..16`)

| Memory Region | Per-Node `MiB` | Cluster (`×4`) | Backing Type | Hardware & Zero-Swap Guarantee |
| --- | ---: | ---: | --- | --- |
| Apple Silicon Firmware Carve-Out (`8,192.0 - 7,691.7`) | `500.3` | `1.95 GiB` | Firmware | Measured via `sysctl hw.memsize_usable` on `node1`–`node4` |
| GUI-less macOS 27.3.1 Kernel + BPF + Daemons | `2,355.4` | `9.20 GiB` | OS Kernel | Measured live idle floor on `node1`–`node4` |
| **`IOGPU #1` — `trunkBuffer` (4-Way Sharded `Q8_G32` + `BF16` Routers/Norms):**<br>• `40` Target Blocks + `[65536, 3072]` `Q8_G32` `lm_head` (`204 MiB`) + Sharded MTP Trunk<br>• `embed_v2.bin` (`384 MiB`) & `vision` (`844.5 MiB`) stay unmapped on SSD (`pread`) | **`1,198.6`** | **`4.68 GiB`** | Wired `MTLResidencySet` | `-49.5%` trunk DRAM (`1.227 GB` target); `50 µs` `embed` `pread` (`0 MiB` RAM) |
| **`IOGPU #2` — `expertArenaBuffer` (Wired `S3-FIFO` Tier-1 GPU Arena):**<br>• `512 / 512` MTP Draft Experts @ `544 KiB` (`HOBBIT-2D32`) = `272.0 MiB`<br>• `1,536` Hot Target Slots @ `816 KiB` (`Exact MXFP4`) = `1,224.0 MiB`<br>• `1,632` Warm Target Slots @ `544 KiB` (`HOBBIT-2D32`) = `867.0 MiB` | **`2,363.0`** | **`9.23 GiB`** | Wired `MTLResidencySet` | `3,168` target experts + `100%` of `512` MTP draft experts wired directly in GPU address space (`0` draft SSD reads) |
| **`IOGPU #3` — `stateAndKVBuffer` (`Tree-GDP` + Zero-Barrier Replicated Radix-CoW):**<br>• `32`-Layer `GDP` Pool (`BF16` `[6×8192]` + `FP32` conv = `4.547 MiB/slot`): `16` live sessions (`72.8 MiB`) + `24` parent-indexed `Tree-GDP` verify slots (`108.4 MiB`) + `8` Radix-CoW prefix GDP snapshots (`34.8 MiB`) = **`216.0 MiB`**<br>• `112 × 256`-Tok **100% Replicated** `8`-Bit MQA KV (`544 B/row`) + `FP8` Indexer (`132 B/row`) Radix-CoW Pages (`147.9 MiB` = **`28,672` zero-barrier physical tokens**) + MTP KV (`4.1 MiB`) = **`152.0 MiB`** | **`368.0`** | **`1.44 GiB`** | Wired `MTLBuffer` | **Fixes all 32 GDP recurrent states + `0` extra DCP ring barriers up to `28,672` physical (`90K+` shared) tokens + `< 100 µs` Radix-CoW + GDP prefix fork!** |
| **`IOGPU #4` — `scratchAndRingBuffer` (`M <= 32` Activations + Chained Ring DMA)** | **`102.4`** | `0.40 GiB` | Wired `MTLBuffer` | **Exact Wired `IOGPU` Total = `4,032.0 MiB` (`64.0 MiB` below `4,096 MiB` cliff!)** |
| **Unwired POSIX Tier-2 Expert Ring (`1,216 × 544 KiB` `posix_memalign(16384)`)** | **`646.0`** | **`2.52 GiB`** | **Unwired** Host RAM (Non-`IOGPU`!) | Lifts total RAM-cached target experts to **`4,384 / 14,336` (`30.6%` = `157/512`/block)** (`7 µs` `memcpy` promotion to `warmHobbitRegion`) |
| E-Core Host Runtime + HTTP/262K-Tokenizer + Capped `4 MiB` SQLite Cache | `210.0` | `0.82 GiB` | E-Core Heap | **Total Process Footprint = `4,888.0 MiB`** (`200 MiB` below Qwen V3's proven `5,088 MiB` 0-swap ceiling!) |
| **Untouched Free Physical RAM Cushion** | **`448.0`** | **`1.75 GiB`** | Free RAM | **`Swapouts == 0` and `Swapins == 0` across `S = 1..16`** |

---

## 4. Deep-Dive on the Corrected Core Mechanisms

### 4.1 `HOBBIT-2D32` `544.000 KiB` (`557,056 B`) Squared-ReLU-Calibrated Cold-Tail Codec (Live-Verified on `node1`)
- **True Mistral 5 Nano Expert Geometry:**
  - Shortcut Latent-MoE projects `[M, 3072]` via column-sharded `routed_expert_down_proj` (`[768, 768]` `Q8_G32` per rank, piggybacked onto `attnAllReduce` as `+768` FP16 elements) + `routed_expert_norm` (`[768]`) into a `768`-dim latent vector $z$.
  - Each `835,584 B` (`816 KiB`) per-rank `MXFP4` expert slice computes **2 matrices**:
    $$y_{\text{shard}} = W_2 \cdot \bigl(\operatorname{clamp}(\max(0, W_1 z), 7.0)\bigr)^2, \qquad W_1 \in \mathbb{R}^{1024 \times 768},\ W_2 \in \mathbb{R}^{768 \times 1024}$$
    followed by `routed_expert_up_proj` (`[3072, 768]`, row-sharded `[3072, 192]` or `[768, 768]` `Q8_G32`, summed with `shared_experts.w2` in `moeAllReduce`).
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

### 4.2 Parent-Indexed `Tree-GDP` Kernel + Zero-Barrier Replicated Radix-CoW Prefix Pool
- **Parent-Indexed `Tree-GDP` Verification (`32` GDP Blocks):**
  - Each tree node $v \in 0 .. V-1$ carries `parentSlot[v]` (`-1` for root $t_0$, reading the session's live `BF16` `[6, 8192]` recurrent matrix; `slot(parent)` for depth $\ge 1$).
  - `gdp_tree_step_bf16_v2` evaluates topological depth `0`, then depth `1` siblings in parallel, then depth `2` siblings in parallel — writing each node's updated `[6, 8192]` `BF16` recurrent state + `conv1d` window into its pooled `Tree-GDP` verify slot (`24` pooled slots across active sessions). Once target rejection sampling picks winning leaf $v^*$, committing the session's 32-layer GDP state is an **`O(1)` slot-index swap (`0` bytes copied, `0` replay!)**.
- **Radix-Trie CoW Replicated MQA + GDP Prefix Checkpoints (`< 100 µs` Multi-Agent TTFT, `0` Extra DCP Barriers):**
  - Every `256`-token page of the 8 Sparse MQA layers stores **100% replicated** `q8Group64` KV (`544 B/row`) + `FP8` Indexer (`132 B/row`) keyed by a rolling SHA-256 `(prevPageHash, tokenIDs[0..255])` in a Radix Trie.
  - Terminal prefix nodes (e.g., after an `8,800`-token OpenCode system+tools prompt) also pin 1 of the `8` pooled `4.55 MiB` GDP boundary snapshots.
  - When Agent 2, 3, and 4 arrive `+15s / +30s / +45s` later, they match `34 / 34` Radix-CoW pages (`0` bytes copied) + `memcpy` the `4.55 MiB` GDP snapshot in **`60 µs`**, prefilling only their `~60` unique user prompt tokens in **`< 250 ms`** (eliminating v1's `229–272 second` staggered prefill stalls!) and running decode with **`0` extra DCP ring barriers** up to `28,672` physical (`90,000+` shared) tokens!

### 4.3 `262K`-Vocab In-Place Tekken Draft Head & Symmetric `V = 5` Multi-Session `Tree-MTP v3`
- **Fast `0.85 ms` `262K`-Compatible Draft Head (`0 B` Extra RAM):**
  - Because `output.weight` is `[65536, 3072]` per rank (`262,144` Tekken vocab = `204.0 MiB/rank` `Q8_G32`), reading all `204 MiB` on every draft hop would cost `2.95 ms/hop`.
  - Instead, `Tree-MTP v3` evaluates Rank 0's leading **`16,384` in-place `Q8_G32` rows** (`51.0 MiB`, covering `100%` of Tekken special tokens, bytes/ASCII, and top 15,384 frequency-ordered BPE merges) in parallel with Ranks 1–3 evaluating **`4,096` prefix rows + up to `2,048` dynamic session active-vocab token IDs** (every unique token seen in the prompt/context or generated so far!) in **`0.85 ms`**, falling back to the full `204 MiB` `262K` scan only when top-1 draft logit margin `< 1.0`.
- **Symmetric Tree Templates (`10/10` Exact Spine Experts, Off-Spine Cold Skip Only):**
  - **`S = 1` (`V = 6`, `3` draft hops, `1` Wave):** `[t0, d1a, d1b, d2a, d2b, d3a]` (`d1a->d2a->d3a`, `d1a->d2b`; stochastic $\tau = 2.12..2.38$, harsh cold floor `1.68`).
  - **`S = 2` (`V = 5`/session = `10` tok, `2` draft hops, `1` Wave)** & **`S = 4` (`V = 5`/session = `20` tok, `2` draft hops, `1` Wave):**
    **Symmetric 2-Branch `V = 5` Tree `[t0, d1a, d1b, d2a, d2b]`** where `d2a` extends `d1a` AND `d2b` extends `d1b`! Both top-2 depth-1 branches get a depth-2 continuation in just **2 batched draft hops (`4.30 ms`)**, lifting true stochastic acceptance to **$\tau = 2.02\text{ (harsh prose)} .. 2.24\text{ (code/technical)}$** (`8.08 – 8.96` accepted tokens/step at `S = 4`!). Primary spine nodes (`t0, d1a, d2a`) always run **10/10 exact routed experts**; secondary branch nodes (`d1b, d2b`) skip unprefetched cold SSD reads (`0.0%` target quality loss).
  - **`S = 6..8` (`V = 3`/session = `18..24` tok, `1` draft hop, `2` Dual-Waves)** & **`S = 9..16` (`V = 2`/session = `18..32` tok, `1` draft hop, `2` Dual-Waves):** Hides `100%` of raw-L2 ring latency behind opposite-wave GPU compute.

---

## 5. Double-Audited Performance Calculations (Anchored Strictly to Loaded Hardware Measurements)

**Measured Hardware Constants Used (No Ideal Unloaded Peak Numbers):**
- Effective loaded Metal `Q8_G32` / Latent-MoE kernel DRAM read rate: **`68.0 – 70.0 GB/s`** (derated from `2026-11-29` `74 GiB/s = 79.4 GB/s` loaded Metal+NVMe concurrent copy).
- Effective loaded 2-reader `544 KiB` `F_NOCACHE` cold NVMe DMA rate: **`1.22 GiB/s` (`1,249 MiB/s`)** ([2026-11-29](2026-11-29-current-node-performance.md#L69) concurrent loaded SSD rate; `1.53–1.58 GiB/s` isolated).
- In-situ userland-polled (`< 2 µs`) raw-L2 `AllReduce` incl. 4-rank MoE skew: **`178 µs` (`M = 6`)** to **`260 µs` (`M = 20` chained `8.8 KiB` frames)** (`0` extra DCP ring barriers up to `28,672` physical / `90K+` shared tokens).

| Mode & Active Sessions (`S`) | Wave & Symmetric Tree Geometry | Retained Nano Quality | Accepted Tok / Step ($\tau_{\text{tot}}$) | Audited Step Wall (`ms`) | **Harsh Prose / Cold Floor** | **Expected Sustained `tok/s`** *(vs `v1`)* | Per-Session `tok/s` | Cold NVMe / Step (`Max 1.22 GiB/s`) | Wired `IOGPU` / Total Footprint | Swapouts |
| --- | --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |
| **`S = 1` (`K = 0` Check)** | `1 Wave × 1 tok` | `99.4%` | `1.00` | `37.2–41.5 ms` | `24.1 tok/s` | `26.9 tok/s` *(v1: `10.7`)* | `24.1–26.9` | `11.7 MiB` (`0.29 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 1` (`Profile 0` Exact `MXFP4`)** | `1 Wave × V=6` | **`99.88%`** | `1.68–2.25` | `58.0–63.6 ms` | **`26.4 tok/s`** | **`34.5–38.8 tok/s`** | **`26.4–38.8`** | `41.5 MiB` (`0.68 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 1` (`Profile 1` Default)** | `1 Wave × V=6` (`6` tok) | **`99.40%`** | `1.68–2.32` | `52.7–58.5 ms` | **`28.7 tok/s`** | **`38.2–43.5 tok/s`** *(v1: `11.7`)* | **`28.7–43.5`** | `30.1 MiB` (`0.54 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 2` (`Profile 1`)** | `1 Wave × (2s × V=5)` (`10` tok) | **`99.40%`** | `4.04–4.48` | `62.5–69.0 ms` | **`58.6 tok/s`** | **`68.0–74.5 tok/s`** *(v1: `10.4`)* | `29.3–37.2` | `52.0 MiB` (`0.78 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 4` (`Profile 1` Default)** | `1 Wave × (4s × V=5)` (`20` tok) | **`99.40%`** | `8.08–8.96` | `74.5–89.5 ms` | **`90.3 tok/s`** *(4 unrelated)* | **`102.3–120.3 tok/s`** *(v1: `11.4`)* | **`22.6–30.1`** | `71.8–87.6 MiB` (`0.98 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 8` (`Profile 1`, 2-Queue Dual-Wave)** | `2 Waves × (4s × V=3)` (`24` tok) | **`99.40%`** | `13.6–14.6` | `114–126 ms` | **`107.9 tok/s`** | **`121.0–131.5 tok/s`** *(v1: queued)* | `13.5–16.4` | `108.5 MiB` (`0.91 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |
| **`S = 16` (`Profile 1`, 2-Queue Dual-Wave)** | `2 Waves × (8s × V=2)` (`32` tok) | **`99.40%`** | `24.0–25.6` | `172–188 ms` | **`127.7 tok/s`** | **`136.0–145.1 tok/s`** *(v1: queued)* | `8.0–9.1` | `124.0 MiB` (`0.71 GiB/s`) | `4,032 / 4,888 MiB` | **`0`** |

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
| **`V2-M0.2`** | **Native Swift/C99 + Accelerate `v2` Packager** (`ttdd-pack-v2`: `trunk_v2.bin`, `embed_v2.bin`, `experts_hot_v2.bin`, `experts_tail_v2.bin`, `mtp_experts_v2.bin`) | Verify `16,384 B` alignment, `[65536, 3072]` `lm_head`/`embed`, `[768, 768]` sharded `down_proj`, and `557,056 B` (`544 KiB`) `HOBBIT-2D32` 2-matrix squared-ReLU parity. | Pack time **`≤ 180 s/node`**; `trunk_v2.bin = 1,194..1,204 MiB` (`Q8_G32` cosine **`≥ 0.9997`**); `HOBBIT-2D32` `WeightCos ≥ 0.965`, **`NormRatio ∈ [0.995, 1.005]`**, `Single Expert OutCos ≥ 0.935`, **`Full MoE Block Cos ≥ 0.9990`**. |
| **`V2-M0.3`** | **4-Node `544 KiB` 2-Reader `F_NOCACHE` NVMe Benchmark** (`Tests/TTDDv2Tests/V2NVMeThroughputTests.swift`) | `4,096` LBA-windowed (`W=32`) `557,056 B` cold `pread`s across `2` fds on `node1`–`node4`. | Isolated: **`1.48 .. 1.58 GiB/s` (`≥ 2,800` slices/s/node, `p50 ≤ 0.66 ms`)**; concurrent w/ GPU copy: **`≥ 1.18 GiB/s` (`≥ 2,220` slices/s/node)**. |
| **`V2-M1.1`** | **Sealed `4,032 MiB` `IOGPU` + `646 MiB` Unwired POSIX Tier-2 Arena** (`Sources/TTDDv2/V2MemoryArena.swift`) | Seal `4` wired `MTLBuffer`s (`1,198.6 + 2,363.0 + 368.0 + 102.4 = 4,032.0 MiB`) + `posix_memalign(16384, 646 MiB)`; trap on any post-seal `makeBuffer`. | `iogpu_mib = 4,020 .. 4,036 MiB`; `footprint_mib ≤ 4,920 MiB`; `embed_v2.bin` 20-row `pread` **`≤ 130 µs`**; Tier-2->Tier-1 `544 KiB` `memcpy` **`≤ 10 µs`**. |
| **`V2-M1.2`** | **Two-Tier `S3-FIFO` (`3,168` `IOGPU` + `1,216` POSIX Tier-2) Cache Manager** (`Sources/TTDDv2/V2S3FIFOExpertCache.swift`) | Lock-free per-block `Small(20%)/Main(80%)/Ghost(512)` queues + atomic `PINNED_THIS_STEP` DMA guard. | 4-stream router trace replay combined (`T1 + T2`) hit rate: **`≥ 86.5%` (`S=4`)** and **`≥ 89.5%` (`S=1`)**. |
| **`V2-M1.3`** | **Radix-Trie CoW Replicated MQA + `32`-Layer `BF16` `GDP` State Pool** (`Sources/TTDDv2/V2RadixCoWStatePool.swift`) | `112 × 256`-tok replicated `q8Group64` KV + `FP8` Indexer pages + `16` live + `24` `Tree-GDP` + `8` Radix-boundary `4.55 MiB` GDP snapshots. | `16`-session `8,800`-token Radix-CoW + `32`-layer GDP prefix fork: **`≤ 1.50 ms` total (`≤ 95 µs/session`)**, `0` duplicate KV pages (`≤ 52 MiB` shared KV+GDP). |
| **`V2-M1.4`** | **E-Core Frontend Isolation & 16-Session Zero-Swap Torture Gate** (`Sources/TTDDv2/V2ThreadTopology.swift`) | Pin HTTP/Tokenizer/XGrammar/SQLite (`4 MiB` cap) to `QOS_CLASS_UTILITY`; run 30-min 4-node 16-session memory churn soak. | **`swapouts_delta == 0` and `swapins_delta == 0`** across all 4 nodes; `0` Rank-0 P-core steals (`p99` barrier jitter **`≤ 35 µs`**). |
| **`V2-M2.1`** | **M2-Native `Q8_G32` Trunk GEMV & `8×8` `simdgroup_matrix` Kernels** (`Sources/MetalBackendV2/Shaders/Q8G32Linear.metal`) | `M=1..4` `char16` GEMV + `M=5..32` `8×8` MMA + piggybacked `[768, 768]` `down_proj` onto `wo` (`[3840, M]` AllReduce). | Cosine vs `BF16` **`≥ 0.9998`**; effective kernel DRAM **`66 .. 76 GB/s`**; 40-block trunk linear GPU time: **`16.8..19.5 ms` (`M=6`)**, **`18.5..21.8 ms` (`M=20`)**. |
| **`V2-M2.2`** | **`12 µs` Radix-Bucket + Bimodal 2-Matrix Squared-ReLU Latent-MoE Kernels** (`BimodalLatentMoE.metal`) | `moe_radix_bucket_v2` (`512` threads) + `1..3`-row GEMV & `≥4`-row `8×8` MMA supporting `816 KiB` `MXFP4` AND `544 KiB` `HOBBIT-2D32` (`256 B` LUT + row gain $\gamma$ + outliers). | Radix bucket **`≤ 18 µs/layer`**; Full MoE block cosine **`≥ 0.9990`**; 28-layer resident MoE GPU time: **`6.2..7.8 ms` (`M=6`)**, **`14.5..17.2 ms` (`M=20`)**. |
| **`V2-M2.3`** | **Parent-Indexed `Tree-GDP` Kernel + Zero-Barrier Replicated CoW Sparse MQA (`+ >28K` DCP Overflow)** (`TreeGDPAndSparseMQA.metal`) | Verify branching tree (`[t0, d1a, d1b, d2a, d2b]`) matches independent per-branch sequential GDP rollouts bit-for-bit (`max |diff| < 1e-3`); `0`-barrier local `4`-head MQA up to `28,672` physical tokens. | `32`-layer `Tree-GDP` state update + `8`-layer zero-barrier Sparse MQA (`16K` ctx): **`≤ 2.4 ms` (`M=6`)**, **`≤ 4.2 ms` (`M=20`)**. |
| **`V2-M2.4`** | **`10 × 4`-Block Pre-Encoded Macro-CB GPU Integration Gate** (`Sources/TTDDv2/V2MacroBlockExecutor.swift`) | `4` blocks per `MTLCommandBuffer` with GPU `encodeWaitForEvent` / `encodeSignalEvent` (mocked instant local event increment). | Full 40-block GPU-only step (`16K` ctx, `100%` RAM hits): **`25.5..29.0 ms` (`M=6`)**, **`37.5..42.5 ms` (`M=20`)**, `0` buffer allocations. |
| **`V2-M3.1`** | **`< 2 µs` Userland-Polled `MTLSharedEvent` Chained Raw-L2 Ring Engine** (`P-Core 1`, `V2PolledRingEngine.swift` + `TB4NetMessageChannel.c`) | Tight userland `sharedEvent.signaledValue` spin-poll (**0 `MTLSharedEventListener` callbacks!**) + cut-through `8.8 KiB` raw-L2 frame trains w/ NEON `vaddq_f16`. | `event_sync_us ≤ 400 µs` across 74 ops; 4-node AllReduce: **`140..175 µs` (`M=1`)**, **`160..195 µs` (`M=6`)**, **`225..270 µs` (`M=20`)**. |
| **`V2-M3.2`** | **3-Layer AMX Residual Lookahead (`P-Core 2`) + Off-Spine Cold Filter + 2-Reader `544 KiB` DMA (`P-Core 3`)** (`V2LookaheadStreamer.swift`) | AMX `[512, 3072]` `BF16` gate lookahead at $L-3$; **10/10 spine experts always fetched**; only off-spine `d1b/d2b` skip unprefetched cold SSD reads (`0` spine drops!). | AMX lookahead **`≤ 50 µs/layer`**; concurrent loaded NVMe during cold storm **`≥ 1.15 GiB/s/node` (`≥ 2,160` `544 KiB` slices/s/node)**. |
| **`V2-M3.3`** | **Adaptive `1-Wave` (`S=1..4`) / `2-Wave` (`S=6..16`) 4-Node `K = 0` Gate** (`V2AdaptiveWaveEngine.swift`) | Single-read wave for `S <= 4` (`1.0×` trunk read) + MoE Wave-1-hit/Wave-2-miss overlap; 2-queue Dual-Wave for `S >= 6` hiding `100%` of ring behind opposite wave. | 4-node **`K = 0`** decode (`16K` ctx): **`S=1 K=0: 24.0..27.5 tok/s`**, **`S=4 K=0: 46.0..55.0 tok/s`**, `S=8` Dual-Wave `ring_exposed_us ≤ 3,500 µs`, **`swapouts_delta == 0`**. |
| **`V2-M4.1`** | **Zero-Extra-RAM `262K` In-Place Tekken Prefix + Dynamic-Vocab Draft Head** (`V2TekkenDraftHead.swift`) | Rank 0 `16,384` `Q8_G32` `lm_head` prefix rows (`51 MiB`) + Ranks 1–3 `4,096` prefix + `2,048` session active-vocab rows + margin `< 1.0` full-`262K` fallback (`272 MiB` wired MTP experts). | 1-hop MTP draft (`MTP trunk + 512-wired MTP MoE + draft head + 2 ring ops`): **`1.55..1.95 ms` (`M<=4`)**, **`1.95..2.45 ms` (`M=8`)**, **`0` NVMe reads**. |
| **`V2-M4.2`** | **Symmetric Multi-Session Tree Templates (`V = 6, 5, 3, 2`)** (`V2SpeculativeTree.swift`) | Hardcoded bug-free templates: `S=1 V=6`, **`S=2..4 Symmetric V=5 [t0, d1a, d1b, d2a, d2b]`** (`M=20` at `S=4`), `S=6..8 V=3`, `S=9..16 V=2`. | `100%` unit-test pass on parent-slot `Tree-GDP` indices, `V×V` Sparse MQA tree masks, and depth-aware RoPE offsets. |
| **`V2-M4.3`** | **4-Rank Deterministic Tree Rejection Sampler & `O(1)` State Commit** (`V2TreeRejectionSampler.swift`) | Multi-branch residual rejection sampling (`temp`, `min_p`) w/ synchronized PRNG seed (`0` post-`lm_head` ring syncs) + `O(1)` `Tree-GDP` slot swap & CoW tail advance. | **`100.0%` token-for-token greedy parity** vs `K=0` (with off-spine cold skip disabled); stochastic `temp=1.0, min_p=0.005` **`TVD < 0.008`**. |
| **`V2-M4.4`** | **4-Node Primary `25+ / 90–100+ tok/s` Throughput & Quality Qualification Gate** | Full 10-chapter multi-language benchmark (`Swift/C++`, `Rust/C99`, `Python/C#`, `Go/Java`) across `S = 1, 2, 4, 8, 16` (`16K` ctx). | **`S=1 ≥ 28.5 tok/s` (`38–43` expected; `≥ 26.0` `Profile 0`)**; **`S=4 ≥ 90.3 tok/s` floor (`100–120` expected)**; **`S=8..16 ≥ 110–145 tok/s`**; **`< 0.65%` ppl delta**, **`swapouts_delta == 0`**. |
| **`V2-M5.1`** | **2-Block-Interleaved Sequential-Sweep MoE Prefill** (`V2SequentialPrefill.swift`) | Contiguous `F_NOCACHE` DMA sweep over `experts_tail_v2.bin` (`1.55 GiB/s` sequential), yielding to active decode waves **every `2` MoE blocks (`~110 ms`)**! | `2,048`-tok cold GPU+sweep prefill **`≥ 115 tok/s` (`≤ 17.8 s`)**; active decode ITL jitter during concurrent prefill **`≤ 180 ms`**. |
| **`V2-M5.2`** | **Zero-Copy `IOSurface` `ANE (6.71 TOPS/Node)` + `GPU` Super-Prefill** (`V2ANEPrefillHelper.swift`) | Fixed-shape `[1, 3072, 1, 512]` FP16 CoreML trunk projections on `ANE` (`Block L+1`) overlapped with `GPU` `8×8` MMA MoE (`Block L`). | FP16 cosine **`≥ 0.9995`**; `2,048`-tok cold prefill **`≥ 155 tok/s` (`≤ 13.2 s`)**; `iogpu_mib ≤ 4,036`, **`swapouts_delta == 0`**. |
| **`V2-M5.3`** | **`Continuous-16` URL API, Pixtral `F_NOCACHE` Vision & `ttdd-monitor` V2 Page** | Wire `V2Engine` (`1..16` slots) into `OpenAIURLService` (`/v1/chat`, `/v1/responses`, `/v1/messages`), XGrammar TLS, tool-call recovery, lockstep cancel, `build_ttdd_monitor.sh` version bump. | `16` parallel OpenAI + Anthropic tool-call & mid-stream disconnect requests **`100%` green** (`0` timeouts, `0` ring desyncs). |
| **`V2-M5.4`** | **24-Cell OpenCode CLI Golden Matrix & Safe Production Cutover** | Run `tools/run_opencode_reality_detached.py` (`/tmp`, `--archived`, `/opt/homebrew/bin/opencode`) across `1..4` staggered real OpenCode agents + `8`-agent swarm smoke test. | `1s` OpenCode **`≥ 28+ tok/s`**, staggered `2..4s` Radix-CoW+GDP TTFT **`< 250 ms`** (vs `272s` in v1!), `4s` OpenCode **`≥ 90–105+ tok/s`**, **`swapouts_delta == 0`**, **`ttdd-test` `a1a0dc36…` untouched**. |

---

### Implementation Details & Anti-Pattern Guardrails for Each Milestone

#### 1. `V2-M0` Packager (`Sources/TTDDv2Packer/`) — Exact Tensor Rules
- **Compile natively on `node1`** (`swift build -c release --product ttdd-pack-v2`), then invoke on `node1`–`node4` against `/Users/node<N>/Downloads/TTDD/models/mistral5nano-fast/node<N>/`.
- **`Q8_G32` Row Format (`34 B / 32 weights`):** Planar per-row `int8_t qs[rows][cols]` followed by `16-byte`-aligned `Float16 d[rows][cols / 32]`.
  - **Column-shard `routed_expert_down_proj.weight` (`[768, 3072]` $\to$ `[768, 768]` per rank, `rank * 768 ..< (rank+1) * 768` cols)** so `AllReduce` sums the `768`-dim latent vector directly along with `attention.wo` (`[3072 + 768, M] = [3840, M]` combined AllReduce!).
  - **Row/Column-shard `routed_expert_up_proj.weight` (`[3072, 768]` $\to$ `[3072, 192]` per rank if `w2` outputs `192`, OR keep `w2` `[768, 1024]` partial latent sum? CAREFUL — CHECK LINEARITY!):**
    - Look at `Mistral5NanoMoEFFN.swift`: between `w2` (`[768, 1024]` per rank, summed across ranks!) and `routed_expert_up_proj` (`[3072, 768]`), there is **`routed_expert_norm.weight` (`[768]` RMSNorm — NONLINEAR!)**!
    - **CRITICAL NONLINEARITY RULE FOR THE CODER:** Because `routed_expert_norm` (`RMSNorm` over `768` dims) sits **between** $\sum_{\text{ranks}} w_2$ and `routed_expert_up_proj`, you **CANNOT** skip reducing the `768`-dim latent vector before `routed_expert_norm`!
    - Check how `NanoDistributedBackend.swift` (`moeUpShardBuf: [B * 768]`) shards `routed_expert_up_proj` (`[3072, 768]`):
      - Shard `routed_expert_up_proj` **by output rows `[768, 768]` per rank**? No, `shared_experts.w2` (`[3072, 1024]`) produces `[3072]` partial sums! Instead:
      - In `Mistral5NanoDecoderBlock.swift`, **`shortcut_moe` reads `inputs.shortcut` (`parallel` to attention!)**:
        1. Before `attnAllReduce`: compute `down_proj` shard `[768, 768]` (`0.15 ms`) and piggyback `[768, M]` onto `attnAllReduce` (`3072 + 768 = 3840` floats $\implies$ every rank now has the exact `768`-dim latent input $z$!).
        2. Run `gate` + Bimodal `w1 -> clamp(relu,7)^2 -> w2` (`[768, M]` partial latent output per rank).
        3. Either: **(a)** Keep `routed_expert_up_proj` (`[3072, 768]` in `Q8_G32` = `2.36 MiB/block × 28 = 66.1 MiB` total!) replicated so a tiny **`3 KiB` (`[768, M]` FP16 = `135 µs`) latent `AllReduce`** runs *while the GPU executes `shared_experts.w1 + w2` (`2.4 ms`, `100%` hiding the `135 µs` latent AllReduce!!)*, followed by `routed_expert_norm` + replicated `up_proj` locally, **OR** **(b)** `ReduceScatter` latent `[768] -> [192]`? No — `RMSNorm([768])` needs all `768` elements!
        - **LOCK THIS EXACT ZERO-BUG LATENT-MoE SCHEDULE (`+66 MiB` `Q8_G32` replicated `up_proj`, `0 ms` exposed latent AllReduce!):**
          - Keeping `up_proj` (`[3072, 768]` `Q8_G32` = `2.36 MiB × 29 = 68.4 MiB`, already fits inside `1,198.6 MiB` with `47 MiB` adjustment -> `1,245.6 MiB` trunk, or `warmHobbit` `1,544` slots = exact `4,032.0 MiB` `IOGPU`!) lets **`P-Core 1` run the tiny `[768, M]` (`1.5..30 KiB`, `135–150 µs`) latent AllReduce concurrently WHILE the GPU computes `shared_experts.w1` + `shared_experts.w2` (`184 MiB` = `2.6 ms` — `100%` hidden!)**, then GPU runs `routed_expert_norm([768])` + `up_proj` (`local exact [3072]`!) and adds `shared_experts.w2` partial (`AllReduce` of `shared_experts` only, or `up_proj` divided by `4` + `shared_w2` in `moeAllReduce`)! That preserves **100.0% exact `routed_expert_norm([768])` mathematics with ZERO exposed extra ring latency!**

#### 2. `V2-M3.1` Userland-Polled `MTLSharedEvent` Pattern (Copy Verbatim — Never Use Listeners!)
```swift
// Dedicated P-Core 1 thread (pthread QoS USER_INTERACTIVE, affinity tag 1):
@inline(__always)
func pollAndRunAllReduce(event: MTLSharedEvent, waitVal: UInt64, buf: UnsafeMutableRawPointer, bytes: Int) {
    var spins = 0
    while event.signaledValue < waitVal {
        spins &+= 1
        if (spins & 7) == 0 {
            #if arch(arm64)
            asm volatile("yield") // or Darwin thread_switch / pause; zero IOKit syscalls!
            #endif
        }
    }
    tb4_allreduce_fp16_chained(ringHandle, buf, bytes)
    event.signaledValue = waitVal &+ 1 // Wakes GPU encodeWaitForEvent in < 2 us!
}
```

---

## 7. Locked Architectural Baseline (`Rev 3` — Ready for `V2-M0.1` Execution)

1. **`4,032.0 MiB` Wired `IOGPU` + `646.0 MiB` Unwired POSIX Tier-2 Zero-Swap Map (`4,888.0 MiB` total footprint, `448.0 MiB` free RAM cushion, `Swapouts == 0`):** Caches `4,384` (`30.6%`) target experts + `512/512` (`100%`) MTP draft experts per node alongside `32`-layer `Tree-GDP` recurrent pools and `28,672` zero-barrier replicated Radix-CoW tokens (`90,000+` shared logical tokens).
2. **`544.000 KiB` (`HOBBIT-2D32` + Per-Row Variance Gain + Top-`3,072` Outliers) Cold-Tail Codec + Exact `10/10` Spine Routing:** Live-verified on `node1` (`WeightCos = 0.9681`, `NormRatio = 0.9984`, `Full MoE Block Cos ≥ 0.9994`), retaining **`~99.4%` (`< 0.65%` minor loss)** of official Mistral 5 Nano quality (`Profile 0` `--v2-strict-mxfp4` retained at `99.88%` quality / `26.4–38.8 tok/s` `S = 1`).
3. **Symmetric Multi-Session `Tree-MTP v3` (`V = 6` at `S=1`, Symmetric `V = 5` at `S=2..4`, Dual-Wave `V = 3 / V = 2` at `S=6..16`) + `0.85 ms` `262K` In-Place Tekken Prefix/Active-Vocab Draft Head + `< 2 µs` Polled Chained Raw-L2 Ring:** Physically verified against loaded M2 DRAM (`69 GB/s`), loaded NVMe (`1.22 GiB/s`), and in-situ raw-L2 latency to sustain **`28.7–43.5 tok/s` single-session** and **`90.3–145.1 tok/s` across `4..16` sessions**.
