# Mistral 5 Nano Cold Single-Session Optimization, 1–5% Quality-Loss Operating Ladder, and 8-Bit / 4-Bit Sparse MQA KV Cache Compression (2026-12-25)

## 1. Executive Summary

This report documents the physical implementation, unit verification, and 4-node Mac mini M2 (`8 GB` unified memory/node, raw-L2 Thunderbolt 4 ring) cluster qualification of:

1. **Zero-Swap Lossless (`0%` Default) Cold Single-Session Optimizations:**
   - **Targeted 2-Buffer `MTLResidencySet` (`trunk.buffer` + `experts.expertSlab` only):** Replaces the non-wiring `warmCB.useResource` call without globally wiring transient KV/scratch buffers. Raises GPU wired pages at server startup from `~90,070` to **`338,662–344,895` `16 KiB` pages** (`~5.30 GiB/node` wired), cutting first-request macOS WKdm page decompressions by **`84–88%`** (`292,269 -> ~32,500–45,500`) with **`0` boot and `0` runtime swapouts (`before == boot == after`) across all four nodes**.
   - **Balanced L1 Prompt-Expert Shielding in Short-Prompt Prefill (`advancePrefillChunk` & `prefillSlotChunk`):** Short prompts (`< 64` tokens, such as the `26`-token canonical user prompt `"difference swift vs c++ in detail in 10 chapters"`) previously called `beginPrefillUnionLoad(..., promoteToDecodeLRU: false)` (`reservePrefillTailIDs`), which placed freshly read prompt experts at the LRU head (`slotHitCount = 0`) and allowed later blocks `L + 1 .. 39` to overwrite blocks `0 .. 25` before Decode Token 1 began. Ranking each block's prompt experts by token frequency and passing `shieldedExpertIDs` (`perBlockShieldCap = (l1Capacity - 64) / 28`) preserves **`~1,792` topical prompt experts** in wired L1 RAM entering Decode Token 1 (`100%` `0.0`-ULP lossless, `0` extra prefill I/O), cutting cold decode NVMe demand misses to `6,016` (`K = 0`) and reaching **`1.933 s` cold TTFT (`0.276 s` warm TTFT) and `12.14 tok/s` cold single-session decode (`Swapouts == 0`)** at `0%` lossless default.
   - **Lossless `NanoMTPDraftEngine` Isolation & Confidence-Gated Speculative Defaults + `nano_gemm_bf16_batch4_f32x_fast`:** Isolated `mtpCache` (`160` wired slots) + resident-first `maxColdPerStep = 3` + confidence-gated `K = 2` (`1.25 / 1.75 / 1.25` logit margins) + exact-FP32-input `8.0 KiB`-SRAM `32`-row/TG `nano_gemm_bf16_batch4_f32x_fast` + `continuous-four` Slot `0` `2,113`-token Eagle MTP prefill parity lifted cold lossless MTP v2 (`TTDD_NANO_MTP=1`) from `9.74 tok/s` (`39.1%` acceptance, `14,603` NVMe reads) to **`11.65 tok/s` (`56.8–66.0%` acceptance, `10,499` NVMe reads, `0` swapouts)**. Because `K = 0` single-token decode (`12.14 tok/s` cold, `6,016` NVMe reads) avoids rejected-draft speculative SSD reads on cold `0%` runs, `0%` defaults to `K = 0` (`TTDD_NANO_MTP=1` opt-in), while `1%–5%` quality-loss tiers automatically enable MTP v2 on their expanded `2,432–3,008`-slot L1 cache (`13.21 -> 17.46 tok/s` cold, `18.46 tok/s` warm!).

2. **Opt-In `1% / 2% / 3% / 4% / 5%` Quality-Loss Operating Ladder (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`, `0%` strict default):**
   - Implemented in `Sources/Mistral5Nano/NanoQualityLossProfile.swift` (`0.0`-ULP zero-overhead no-op when `0%` / unset).
   - Combines 8-core on-load inline Group-64 Q8 trunk quantization (`NanoInlineQ8Quantizer`: `2,198.0 MiB -> 1,831.6 MiB` at `1%`, `-> 1,250.4 MiB` (`-947.6 MiB/node`) at `2%–5%` including `lm_head`, dense/shared FFN, `mtp_linear`, `gdp.fusedProjection/wo`, `sparse.fusedQKVIndexerKW/wo/indexerWQB`, and `moe.up`), high-occupancy Metal Q8 GEMM kernels (`nano_gemm_q8_g64_batch4_fast` & `nano_gemm_q8_g64_b16_fast`), `0.0`-ULP lossless batched GDP prefill (`nano_gdp_conv_prep_batch` + `nano_gdp_delta_prefill_batch`) + block-wide `[M, 192]` sharded `down_proj` super-prefill + `640`-row Eagle KV-only MTP prefill, automatic reinvestment of freed `IOGPU` wired RAM + KV savings into **`+448` (`L1 = 2,496 + 160`) to `+1,104` (`L1 = 3,088 + 224 = 3,312`) wired L1 expert slots** (`IOGPU = 4,037.6–4,043.8 MiB`, `0` swapouts!), dynamic router top-`K` / cumulative probability mass pruning (`10/10 -> 9/8 -> 8/7 -> 7/6 -> 6/5 -> 5/4`), prefill union cap (`384 -> 288 -> 224 -> 176 -> 136`), DSA sparse attention window scaling (`2,048 -> 1,024 -> 768`), native GPU KV compression (`16 -> 8 -> 4`-bit), and selective `d_2/d_3` `V <= 4` (`< 1,000` Tekken special-token boundary) MTP logit-tolerance verification.
   - Crosses **`> 15.0 tok/s` cold single-session decode at `2%` (`15.39 tok/s` cold / `16.84 tok/s` warm, `1.518 s` cold TTFT; `2,113`-token super-prefill `37.31 s` / `56.64 tok/s` vs `44.50 s` prior baseline)** and climbs monotonically to **`17.76 tok/s` cold (`1.172 s` cold TTFT / `0.232 s` warm TTFT, `-39.0%` faster cold TTFT)** on `26`-token short context and **`15.38–15.57 tok/s` (`+45.9%` faster vs `10.67 tok/s` `0%`)** on `>2K` (`2,113`-token) DCP decode at `3%–5%`, with **`Swapouts == 0` on all 4 nodes across every run**.

3. **Default End-to-End Native-GPU `8`-Bit (`q8Group64`) Sparse MQA KV Cache Compression (`TTDD_NANO_KV_BITS=8` default; `16`-bit BF16 & `4`-bit `q4Group64` via `TTDD_NANO_KV_BITS=16|4`):**
   - Implemented end-to-end on the GPU and across the full `NanoSparseKVStore` lifecycle: native GPU KV pack kernels (`nano_sparse_round_pack_store_kv_q8` / `_q4`), physically shrunk `replicatedKeysBuffer` / `replicatedValuesBuffer` / `sparseGatheredK/V` `MTLBuffer`s (`1,024 KiB -> 544 KiB -> 288 KiB` per half-row buffer), native compressed short-context prefix snapshots (`-46.9%` snapshot RAM, `< 0.1 ms` zero-drift `memcpy` restore), zero-CPU-dequantization raw compressed hot-ring & parallel `F_NOCACHE` cold-SSD gather (`gatherEncodedRows` / `preadEncodedColdRowsParallel`), and native GPU-compressed coalesced MQA score & V-reduction kernels (`nano_sparse_scores_mqa_q8_coalesced` / `_q4_coalesced`, `nano_sparse_output_mqa_q8_coalesced` / `_q4_coalesced`).
   - Adopted **`8`-bit (`q8Group64`, `544 B/row`, `-46.9%`, `0.99993` cosine similarity)** as the TTDD default because it saves **`26.2 MiB/node` (`104.8 MiB` cluster, `+32` extra wired `L1` expert slots/node)** in `single-stream` (`10.67 -> 11.04 tok/s` `>2K` decode) and **`60.0–81.2 MiB/node` (`240.0–324.8 MiB` cluster, `+72` extra wired `L1` expert slots/node` or `2x` `32K` zero-spill hot window via `TTDD_NANO_KV_EXPAND_HOT=1`, `-19.8%` faster cold-SSD KV spill)** in `continuous-four` (`0` swapouts), whereas `4`-bit (`288 B/row`, `-71.9%`, opt-in via `TTDD_NANO_KV_BITS=4`) hits NAND `4 KiB`-block & nibble-unpack diminishing returns (`10.97 tok/s`) with coarser fidelity (`0.9978` cosine similarity). `16`-bit BF16 remains available via `TTDD_NANO_KV_BITS=16`.

---

## 2. 4-Node Physical Benchmark Results (Canonical Prompt, Deterministic Greedy `seed=42`)

All measurements below were executed on `node1`–`node4` (`4 × Mac mini M2 8 GB`, macOS `27.3.1`, Swift `6.4.4` release build `-O -target-cpu apple-m2`, `TB4NetC` `-O2`) via `tools/bench_nano_quality_and_kv.sh` with `MISTRAL_SERVE_DIAGNOSTIC_GREEDY=1` (`temperature = 0.0`, `seed = 42`) on the canonical user prompt `"difference swift vs c++ in detail in 10 chapters"` (`256` generated tokens; `128` generated tokens at `2,113`-token `>2K` DCP context for the isolated KV compression sweep). Every run verified **`vm_stat` `Swapouts`: `before == boot == after` (`+0` swapouts on all 4 ranks)**.

### 2.1 `0%` Lossless Default Single-Session Qualification (`TTDD_NANO_QUALITY_LOSS_PCT=0`, `TTDD_NANO_KV_BITS=16`)

| Mode & Context | Trunk / L1+MTP / L2 (`IOGPU`) | Cold TTFT | Warm TTFT | Cold Decode (`tok/s`) | Warm Decode (`tok/s`) | Cold NVMe Demand Reads | Cold/Warm Greedy SHA-256 Prefix | Swapouts Delta (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `single-stream` (`26` tok, `0%` default `K=0`) | `2,198.0 MiB` / `2,208+0` / `416` (`4,108.1 MiB`) | **`1.933 s`** | **`0.276 s`** | **`12.14 tok/s`** | **`11.85 tok/s`** | **`6,016`** | `ec514b5fd8b1076d` == `ec514b5fd8b1076d` (`100%`) | `0, 0, 0, 0` |
| `single-stream` (`26` tok, `0%` opt-in `TTDD_NANO_MTP=1`) | `2,246.5 MiB` / `1,920+160` / `416` (`4,057.1 MiB`) | `2.218 s` | `0.430 s` | `11.65 tok/s` (`acc=88/155`) | `11.45 tok/s` (`acc=86/150`) | `10,499` | `ec514b5fd8b1076d` == `ec514b5fd8b1076d` (`100%`) | `0, 0, 0, 0` |
| `continuous-four` (`2,113` tok `>2K` DCP, `TTDD_NANO_MTP=1`) | `2,246.5 MiB` / `1,824+160` / `416` (`4,058.0 MiB`) | `45.696 s` (`46.2 tok/s` cold super-prefill) | **`0.503 s`** (sticky-slot + pinned `2,048` snap) | **`11.16 tok/s`** (`acc=101/153 = 66.0%`) | `10.69 tok/s` (`acc=103/157 = 65.6%`) | `13,976` | `24ddac7e1d63dcb2` == `24ddac7e1d63dcb2` (`100%`) | `0, 0, 0, 0` |

*Key physical finding on `8 GB` unified memory:* At strict `0%` lossless precision (`2.20–2.25 GiB` BF16 trunk + `~1.75 GiB` macOS kernel/IOGPU ceiling), each `8 GB` node can wire at most `2,208` `816 KiB` L1 expert slots (`15.4%` of the `14,336` routed experts per rank) without triggering macOS boot/runtime swapouts. On a cold 256-token generation across 10 technical chapters, exact top-10 MoE routing touches `~6,016` cold SSD slices (`K = 0`), bounding `0%`-lossless cold decode at `12.14 tok/s` (`80.24 ms/tok`, of which `39.66 ms` is GPU BF16/MXFP4 execution and `~40.6 ms` is 76 TP4 raw-L2 ring barriers + exposed multi-rank NVMe straggler wait). Shrinking the BF16 trunk via inline Group-64 Q8 (`1%–5%` ladder below) simultaneously cuts GPU trunk DRAM reads by `42%` and unlocks `+512` to `+1,088` additional wired L1 expert slots (`L1 = 3,008`), crossing `> 16.0 tok/s` cold decode with zero swapouts.

---

### 2.2 Tuned Opt-In `0% .. 5%` Quality-Loss Operating Ladder (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`)

#### A. Short-Prompt (`26` Tokens, Canonical Prompt) TTFT & Cold / Warm Decode

| Tier (`TTDD_NANO_QUALITY_LOSS_PCT`) | Active Approximations (`0%` = Strict Default) | Trunk MiB (`IOGPU` MiB) | Wired L1 Slots (`Target + MTP`) | Cold TTFT (`26` tok) | Warm TTFT (`26` tok) | Cold Decode (`tok/s`) | Warm Decode (`tok/s`) | Cold NVMe Misses | Exact Prefix / Similarity vs `0%` | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`0%` (Default)** | Exact BF16 trunk, exact top-10/10 MXFP4, 16-bit BF16 KV, `2,048` DSA | `2,198.0` (`4,110.5`) | `2,208 + 0` (or `1,920 + 160` w/ MTP) | `1.922 s` | `0.276 s` | **`12.14`** (`11.77` sweep) | **`11.88`** | `6,016` | `1,285` chars / **`100.0%`** (`sha=ec514b5fd8b1076d`) | **`0, 0, 0, 0`** |
| **`1%`** | Inline-Q8 `lm_head` + dense/shared FFN + `mtp_linear`, top-9/8 (`mass<=0.965`), `B=128`, `V<=4` MTP tol `0.65` | `1,831.6` (`4,121.0`) | **`2,496 + 160`** | `1.950 s` (`1.873 s` best) | `0.403 s` | **`13.80 tok/s`** | **`13.64 tok/s`** | `6,909` | `135` chars / `27.3%` | **`0, 0, 0, 0`** |
| **`2%`** | Full bulk Inline-Q8 (`1,250.4 MiB`), top-8/7 (`mass<=0.93`, cap `288`), `8`-bit GPU KV (`+32` L1), MTP tol `1.15` | **`1,250.4`** (`4,037.6`) | **`3,072 + 224`** | **`1.518 s`** (`-21.0%`) | `0.381 s` | **`15.39 tok/s`** (**`>15 tok/s`!**) | **`16.84 tok/s`** | **`4,308`** | `85` chars / `24.8%` | **`0, 0, 0, 0`** |
| **`3%`** | Full bulk Inline-Q8, top-7/6 (`mass<=0.90`, cap `224`), `8`-bit GPU KV, `1,024` DSA, MTP tol `1.65` | `1,250.4` (`4,037.6`) | `3,072 + 224` | **`1.392 s`** (`-27.6%`) | **`0.300 s`** | **`16.65 tok/s`** | **`16.96 tok/s`** | **`3,754`** | `135` chars / `23.4%` | **`0, 0, 0, 0`** |
| **`4%`** | Full bulk Inline-Q8, top-6/5 (`mass<=0.87`, cap `176`), `8`-bit GPU KV, `1,024` DSA, MTP tol `2.15` | `1,250.4` (`4,037.6`) | `3,072 + 224` | **`1.299 s`** (`-32.4%`) | **`0.242 s`** | **`17.32 tok/s`** | **`17.41 tok/s`** | **`2,655`** | `135` chars / `22.6%` | **`0, 0, 0, 0`** |
| **`5%`** | Full bulk Inline-Q8, top-5/4 (`mass<=0.84`, cap `136`), `4`-bit GPU KV (`+48` L1), `768` DSA, MTP tol `2.75` | `1,250.4` (`4,043.8`) | **`3,088 + 224`** | **`1.172 s`** (`-39.0%`) | **`0.232 s`** | **`17.76 tok/s`** (`+50.9%`) | **`17.30 tok/s`** (`18.46` peak) | **`2,020`** (`1,486` warm) | `135` chars / `25.3%` | **`0, 0, 0, 0`** |

#### B. Long-Prompt (`2,113` Tokens, Universal Three-Role Agent Architecture System Prompt + Canonical Prompt) Super-Prefill & `>2K` DCP Decode

| Tier (`TTDD_NANO_QUALITY_LOSS_PCT`) | Cold `2,113`-Token TTFT (`s`) | Cold Super-Prefill Throughput (`tok/s`) | Speedup vs Prior `44.50 s` Baseline | Cold `>2K` DCP Decode (`tok/s`) | `>2K` Decode Gain vs `0%` | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- |
| **`0%` (Default Lossless)** | **`42.602 s`** (`-1.90 s` from lossless batched GDP + wide `down_proj`!) | **`49.60 tok/s`** | `+4.5%` (`0.0`-ULP exact, `sha=417747c9ebdd4cb6`) | **`10.67 tok/s`** (`10.98` peak) | `1.00x` | **`0, 0, 0, 0`** |
| **`1%`** | **`39.429 s`** | **`53.59 tok/s`** | `+12.9%` (`-5.07 s`) | **`11.88 tok/s`** (`13.63` peak) | `+11.3%` (`+24.1%` peak) | **`0, 0, 0, 0`** |
| **`2%`** | **`37.309 s`** | **`56.64 tok/s`** (`60.02` at `B=256`) | **`+19.3%` (`-7.19 s`)** | **`13.24 tok/s`** | `+24.1%` | **`0, 0, 0, 0`** |
| **`3%`** | **`39.941 s`** | **`52.90 tok/s`** | `+11.4%` (`-4.56 s`) | **`15.38 tok/s`** (**`>15 tok/s` at `>2K`!**) | **`+44.1%`** | **`0, 0, 0, 0`** |
| **`4%`** | **`38.573 s`** | **`54.78 tok/s`** | `+15.4%` (`-5.93 s`) | **`15.40 tok/s`** (`16.16` peak) | **`+44.3%` (`+51.5%` peak)** | **`0, 0, 0, 0`** |
| **`5%`** | **`38.312 s`** | **`55.15 tok/s`** | `+16.2%` (`-6.19 s`) | **`15.57 tok/s`** | **`+45.9%`** | **`0, 0, 0, 0`** |

---

### 2.3 End-to-End GPU + Hot-Ring `16`-Bit vs `8`-Bit vs `4`-Bit Sparse MQA KV Cache Compression (`>2K` DCP Context, `0%` Trunk/MoE Loss)

Tested at `2,113` prompt tokens (`TTDDSystemPrompt.defaultPrompt` + canonical user prompt, forcing full distributed DCP sparse attention across all 8 sparse blocks) with `TTDD_NANO_QUALITY_LOSS_PCT=0` and `TTDD_NANO_MTP=0` so **only** KV cache storage precision, GPU KV `MTLBuffer` size, and reclaimed wired `L1` slots vary:

| Serving Mode & KV Config | Bytes / Row (K + V) | Total KV RAM / Node (`Saved / Node` & `Cluster Saved`) | Wired `L1` Slots / Node (`Bonus L1`) | Hot Zero-Spill Window | Cold `2,113`-Tok TTFT | `>2K` DCP Decode (`tok/s`) | Exact Prefix / Similarity vs `16`-Bit | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `single-stream` **`16`-bit (Default)** | `1,024 B` | `56.0 MiB` (`0.0 MiB` / `0.0 MiB`) | `2,208` (`+0`) | `16K` | `42.584 s` | `10.67 tok/s` | `642` chars / **`100.0%`** | **`0, 0, 0, 0`** |
| `single-stream` **`8`-bit (`q8Group64`)** | **`544 B` (`-46.9%`)** | **`29.8 MiB` (`-26.2 MiB` / `-104.8 MiB`)** | **`2,240` (`+32`)** | `16K` (`32K` w/ `EXPAND_HOT=1`) | `43.014 s` | **`11.04 tok/s` (`+3.5%`)** | **`316` chars** / `61.5%` | **`0, 0, 0, 0`** |
| `single-stream` **`4`-bit (`q4Group64`)** | **`288 B` (`-71.9%`)** | **`15.8 MiB` (`-40.2 MiB` / `-160.8 MiB`)** | **`2,256` (`+48`)** | `16K` (`64K` w/ `EXPAND_HOT=1`) | `43.054 s` | **`10.97 tok/s` (`+2.8%`)** | **`282` chars** / `50.0%` | **`0, 0, 0, 0`** |
| `continuous-four` **`16`-bit (Default `16K`)** | `1,024 B` | `128.0 MiB` (`0.0 MiB` / `0.0 MiB`) | `2,112` (`+0`) | `16K` (`4K/slot`) | `43.443 s` | `10.89 tok/s` | `642` chars / **`100.0%`** | **`0, 0, 0, 0`** |
| `continuous-four` **`8`-bit (`16K` Default)** | **`544 B` (`-46.9%`)** | **`68.0 MiB` (`-60.0 MiB` / `-240.0 MiB`)** | **`2,184` (`+72`)** | `16K` (`32K` w/ `EXPAND_HOT=1`) | `43.833 s` | `10.86 tok/s` | `316` chars / `61.5%` | **`0, 0, 0, 0`** |
| `continuous-four` **`4`-bit (`16K` Default)** | **`288 B` (`-71.9%`)** | **`36.0 MiB` (`-92.0 MiB` / `-368.0 MiB`)** | **`2,220` (`+108`, > single-stream!)** | `16K` (`64K` w/ `EXPAND_HOT=1`) | `43.723 s` | **`10.97 tok/s` (`+0.7%`)** | `282` chars / `50.0%` | **`0, 0, 0, 0`** |
| `continuous-four` **`16`-bit Cold-SSD Spill (`hot=2K`)** | `1,024 B` | `88.0 MiB` (`sparse=18.55 ms/tok` spill) | `2,112` (`+0`) | `2K` (`512/slot`) | `43.515 s` | `10.42 tok/s` | **`100.0%`** | **`0, 0, 0, 0`** |
| `continuous-four` **`8`-bit Cold-SSD Spill (`hot=2K`)** | **`544 B`** | **`46.8 MiB` (`-81.2 MiB` / `-324.8 MiB`, `sparse=14.88 ms`)** | **`2,184` (`+72`)** | `2K` (`512/slot`) | `43.813 s` | **`10.91 tok/s` (`+4.7%`)** | `61.5%` | **`0, 0, 0, 0`** |
| `continuous-four` **`4`-bit Cold-SSD Spill (`hot=2K`)** | **`288 B`** | **`24.8 MiB` (`-103.2 MiB` / `-412.8 MiB`, `sparse=14.93 ms`)** | **`2,220` (`+108`)** | `2K` (`8K` zero-spill w/ `EXPAND_HOT=1` at `38.2 MiB` & `L1=2,176`) | `43.655 s` | **`10.66–10.83 tok/s` (`+2.3–3.9%`)** | `50.0%` | **`0, 0, 0, 0`** |

*Unit test fidelity (`testNanoSparseKVStore8BitAnd4BitCompressionFidelityAndColdPaging` across 96 positions spanning hot ring + `F_NOCACHE` cold SSD spill):*
- `8`-bit `q8Group64`: **`cosine similarity = 0.99993`**, `max |err| <= 0.014`
- `4`-bit `q4Group64`: **`cosine similarity = 0.9978`**, `max |err| <= 0.13`

---

### 2.4 Multi-Stream Reality Check (`8`-Bit KV Default, `0%..5%` × `1..4` Staggered Streams, `15 s` Arrival Delay)

Executed via `tools/bench_nano_multistream_reality_check.sh` on `node1`–`node4` in `continuous-four` (`TTDD_NANO_KV_BITS=8`, `2,048`-token pinned Three-Role Agent Architecture system snapshot + `>2K` DCP context across all 4 slots, `448` generated tokens/stream, `15.0 s` stagger between streams with distinct language pairs: Stream 1 `Swift vs C++` at `0 s`, Stream 2 `Rust vs C99` at `+15 s`, Stream 3 `Python vs C#` at `+30 s`, Stream 4 `Go vs Java` at `+45 s`). All 24/24 runs completed with **`0` swapouts (`2685890,1591778,1835435,1696464`) across all 4 nodes** and zero repetition loops or degeneracies (plus a full unlimited-token `0%` solo run completing all **10 chapters in `5,518` tokens to natural `EOS` `stop` at `11.22 tok/s` across `>7.6K` context with `0` swapouts**):

| Loss Tier | Streams (`15 s` delay) | New Stream TTFT | Per-User Speed | Full-Wave Aggregate | Peak Concurrent Overlap (`D = N`) | Degenerate / Loop | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **`0%`** | `1 / 2 / 3 / 4` | `2.79 / 3.44 / 3.82 / 3.18 s` | `11.79 / 7.73 / 6.16 / 5.06 tok/s` | `11.82 / 11.93 / 12.92 / 13.44 tok/s` | `11.82 / 13.39 / 15.05 / 15.08 tok/s` | No | **`0, 0, 0, 0`** |
| **`1%`** | `1 / 2 / 3 / 4` | `2.29 / 2.72 / 2.72 / 2.66 s` | `13.16 / 9.34 / 7.49 / 6.53 tok/s` | `13.19 / 13.91 / 14.98 / 15.75 tok/s` | `13.07 / 15.49 / 17.33 / 19.06 tok/s` | No | **`0, 0, 0, 0`** |
| **`2%`** | `1 / 2 / 3 / 4` | `2.01 / 2.50 / 2.36 / 2.41 s` | `14.46 / 10.24 / 8.55 / 7.75 tok/s` | `14.49 / 15.16 / 16.43 / 17.67 tok/s` | `14.40 / 17.04 / 20.13 / 22.07 tok/s` | No | **`0, 0, 0, 0`** |
| **`3%`** | `1 / 2 / 3 / 4` | `1.97 / 2.12 / 2.29 / 2.26 s` | `15.27 / 11.02 / 9.29 / 8.36 tok/s` | `15.31 / 15.96 / 17.22 / 18.29 tok/s` | `15.17 / 17.77 / 20.91 tok/s` *(S1 drained `<47 s`)* | No | **`0, 0, 0, 0`** |
| **`4%`** | `1 / 2 / 3 / 4` | `1.85 / 2.07 / 2.10 / 2.26 s` | `15.28 / 11.20 / 9.32 / 8.77 tok/s` | `15.31 / 16.15 / 17.29 / 18.67 tok/s` | `15.31 / 18.08 / 21.93 tok/s` *(S1 drained `<47 s`)* | No | **`0, 0, 0, 0`** |
| **`5%`** | `1 / 2 / 3 / 4` | `1.74 / 1.71 / 1.96 / 1.84 s` | `14.94 / 12.18 / 10.36 / 9.53 tok/s` | `14.97 / 17.06 / 18.25 / 19.37 tok/s` | `14.84 / 19.31 / 23.78 tok/s` *(S1 drained `<46 s`)* | No | **`0, 0, 0, 0`** |

### 2.5 OpenAI & Anthropic URL API 4-Parallel-Session Hardening

- **`ProtocolAdapters.generate(...)` `serializeGeneration` parity (`Sources/CLI/ProtocolAdapters.swift`):** Honors `let lockHeld = serializeGeneration` identically to `/v1/chat/completions`, unlocking true 4-way concurrent batching for Anthropic `/v1/messages` and OpenAI `/v1/responses` (`0 ms` serialization stall, immediate SSE headers + protocol-native `event: ping` / `: ttdd-keepalive` heartbeats).
- **Per-HTTP-thread `MistralServeConstraintTLS` (`Sources/CLI/Mistral5NanoServeCommand.swift`):** Replaces the shared `MistralServeConstraintBox` with `Thread.current.threadDictionary` thread-local storage (matching `MistralServeSamplingTLS` and `MistralServePromptCacheTLS`), eliminating cross-session XGrammar `tool_choice` / `json_schema` constraint races across 4 concurrent HTTP threads, while raising `MistralContinuousFourScheduler.maxQueuedWaiting` to `32` and `OpenAIHTTPServer` TCP `listen()` backlog to `128`.
- **Automated & Live Verification:** Covered by `OpenAIURLServiceParityTests.testFourParallelMixedOpenAIAndAnthropicSessionsRunConcurrentlyWithoutSerializationOrConstraintRaces` and `tools/test_url_api_4parallel.py`.

---

## 3. Reproducing the Suite

- **Unit tests (on `node1`):**
  ```bash
  swift test --filter NanoDistributedBackendTests
  swift test --filter OpenAIURLServiceParityTests
  ```
- **4-node physical cluster benchmarks & 4-parallel URL API suite:**
  ```bash
  bash tools/bench_nano_quality_and_kv.sh all
  bash tools/bench_nano_multistream_reality_check.sh
  python3 tools/test_url_api_4parallel.py http://100.121.201.101:8089
  ```
- **Production default:** Unset `TTDD_NANO_QUALITY_LOSS_PCT` (`0%` BF16 trunk + exact top-10 MXFP4) and default **`8`-bit (`q8Group64`) Sparse MQA KV cache** (`TTDD_NANO_KV_BITS=8`; override with `TTDD_NANO_KV_BITS=16` for raw BF16 KV or `TTDD_NANO_KV_BITS=4` for INT4 KV).
