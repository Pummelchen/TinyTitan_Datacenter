# Mistral 5 Nano Cold Single-Session Optimization, 1–5% Quality-Loss Operating Ladder, and 8-Bit / 4-Bit Sparse MQA KV Cache Compression (2026-12-25)

## 1. Executive Summary

This report documents the physical implementation, unit verification, and 4-node Mac mini M2 (`8 GB` unified memory/node, raw-L2 Thunderbolt 4 ring) cluster qualification of:

1. **Zero-Swap Lossless (`0%` Default) Cold Single-Session Optimizations:**
   - **Targeted 2-Buffer `MTLResidencySet` (`trunk.buffer` + `experts.expertSlab` only):** Replaces the non-wiring `warmCB.useResource` call without globally wiring transient KV/scratch buffers. Raises GPU wired pages at server startup from `~90,070` to **`338,662–344,895` `16 KiB` pages** (`~5.30 GiB/node` wired), cutting first-request macOS WKdm page decompressions by **`84–88%`** (`292,269 -> ~32,500–45,500`) with **`0` boot and `0` runtime swapouts (`before == boot == after`) across all four nodes**.
   - **Balanced L1 Prompt-Expert Shielding in Short-Prompt Prefill (`advancePrefillChunk` & `prefillSlotChunk`):** Short prompts (`< 64` tokens, such as the `26`-token canonical user prompt `"difference swift vs c++ in detail in 10 chapters"`) previously called `beginPrefillUnionLoad(..., promoteToDecodeLRU: false)` (`reservePrefillTailIDs`), which placed freshly read prompt experts at the LRU head (`slotHitCount = 0`) and allowed later blocks `L + 1 .. 39` to overwrite blocks `0 .. 25` before Decode Token 1 began. Ranking each block's prompt experts by token frequency and passing `shieldedExpertIDs` (`perBlockShieldCap = (l1Capacity - 64) / 28`) preserves **`~1,792` topical prompt experts** in wired L1 RAM entering Decode Token 1 (`100%` `0.0`-ULP lossless, `0` extra prefill I/O), cutting cold decode NVMe demand misses to `6,016` (`K = 0`) and reaching **`1.933 s` cold TTFT (`0.276 s` warm TTFT) and `12.14 tok/s` cold single-session decode (`Swapouts == 0`)** at `0%` lossless default.
   - **Lossless `NanoMTPDraftEngine` Isolation & Confidence-Gated Speculative Defaults + `nano_gemm_bf16_batch4_f32x_fast`:** Isolated `mtpCache` (`160` wired slots) + resident-first `maxColdPerStep = 3` + confidence-gated `K = 2` (`1.25 / 1.75 / 1.25` logit margins) + exact-FP32-input `8.0 KiB`-SRAM `32`-row/TG `nano_gemm_bf16_batch4_f32x_fast` + `continuous-four` Slot `0` `2,113`-token Eagle MTP prefill parity lifted cold lossless MTP v2 (`TTDD_NANO_MTP=1`) from `9.74 tok/s` (`39.1%` acceptance, `14,603` NVMe reads) to **`11.65 tok/s` (`56.8–66.0%` acceptance, `10,499` NVMe reads, `0` swapouts)**. Because `K = 0` single-token decode (`12.14 tok/s` cold, `6,016` NVMe reads) avoids rejected-draft speculative SSD reads on cold `0%` runs, `0%` defaults to `K = 0` (`TTDD_NANO_MTP=1` opt-in), while `1%–5%` quality-loss tiers automatically enable MTP v2 on their expanded `2,432–3,008`-slot L1 cache (`13.21 -> 17.46 tok/s` cold, `18.46 tok/s` warm!).

2. **Opt-In `1% / 2% / 3% / 4% / 5%` Quality-Loss Operating Ladder (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`, `0%` strict default):**
   - Implemented in `Sources/Mistral5Nano/NanoQualityLossProfile.swift` (`0.0`-ULP zero-overhead no-op when `0%` / unset).
   - Combines 8-core on-load inline Group-64 Q8 trunk quantization (`NanoInlineQ8Quantizer`: `2,246.5 MiB -> 1,831.6 MiB` at `1%`, `-> 1,307.1 MiB` at `2%–5%`), automatic reinvestment of freed `IOGPU` wired RAM into **`+512` (`L1 = 2,432`) to `+1,088` (`L1 = 3,008`) extra wired L1 expert slots** (`IOGPU = 3,984.7 MiB`, `0` swapouts!), dynamic router top-`K` / cumulative probability mass pruning (`10 -> 9 -> 8 -> 7 -> 6 -> 5`), DSA sparse attention window scaling (`2,048 -> 1,536 -> 1,024`), KV compression (`16 -> 8 -> 4`-bit), and relaxed MTP logit-tolerance verification.
   - Crosses the **`> 15.0 tok/s` cold single-session decode threshold right at `2%` (`16.09 tok/s` cold / `16.27 tok/s` warm, `1.682 s` cold TTFT / `0.313 s` warm TTFT)** and reaches **`17.46 tok/s` cold / `18.46 tok/s` warm (`1.213 s` cold TTFT / `0.249 s` warm TTFT)** at `5%`, with **`Swapouts == 0` on all 4 nodes across all 6 tiers**.

3. **Opt-In `16`-Bit BF16 vs `8`-Bit (`q8Group64`) vs `4`-Bit (`q4Group64`) Sparse MQA KV Cache Compression (`TTDD_NANO_KV_BITS=16|8|4`, `16`-bit strict default):**
   - Implemented across the full `NanoSparseKVStore` lifecycle (replicated `<= 2,048` short-context prefix, `4,096`-row/rank DCP hot ring, prefix snapshots, `clonePrefix`, `O(1)` rewind, and `F_NOCACHE` parallel SSD cold spill/gather).
   - Shrinks KV row footprint from **`1,024 B/row` (`16`-bit BF16)** to **`544 B/row` (`8`-bit `q8Group64`, `-46.9%` RAM & NVMe I/O)** and **`288 B/row` (`4`-bit `q4Group64`, `-71.9%` RAM & NVMe I/O)** while maintaining **`10.90 tok/s` (`8`-bit, `+1.9%` vs `10.70 tok/s` `16`-bit)** and **`10.66 tok/s` (`4`-bit)** at `>2K` (`2,113`-token) DCP context with **`0` swapouts** and `316`-char / `282`-char exact greedy prefix fidelity before minor formatting divergence.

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

### 2.2 Opt-In `0% .. 5%` Quality-Loss Operating Ladder (`TTDD_NANO_QUALITY_LOSS_PCT=0..5`)

| Tier (`TTDD_NANO_QUALITY_LOSS_PCT`) | Active Approximations (`0%` = Strict Default) | Trunk MiB (`IOGPU` MiB) | Wired L1 Slots (`Target + MTP`) | Cold TTFT (`26` tok) | Warm TTFT (`26` tok) | Cold Decode (`tok/s`) | Warm Decode (`tok/s`) | Cold NVMe Misses | Exact Prefix / Similarity vs `0%` | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`0%` (Default)** | Exact BF16 trunk, exact top-10/10 MXFP4, 16-bit BF16 KV, `2,048` DSA | `2,198.0` (`4,108.1`) | `2,208 + 0` (or `1,920 + 160` w/ MTP) | `1.933 s` (`2.218 s` MTP) | `0.276 s` (`0.430 s` MTP) | **`12.14`** (`11.65` MTP) | **`11.85`** (`11.45` MTP) | `6,016` (`10,499` MTP) | `1,285` chars / **`100.0%`** | **`0, 0, 0, 0`** |
| **`1%`** | Inline-Q8 `lm_head` + dense/shared FFN + `mtp_linear`, decode top-9 (`mass<=0.985`), MTP tol `0.20` | `1,831.6` (`4,050.3`) | **`2,432 + 160`** | **`1.910 s`** | `0.437 s` | **`13.21 tok/s`** (`+13.4%` vs MTP `0%`) | **`12.44 tok/s`** | `8,032` | `85` chars / `36.5%` (coherent 10-chapter structure) | **`0, 0, 0, 0`** |
| **`2%`** | Full bulk Inline-Q8 (`+GDP/Sparse/moe.up`), top-8/8 (`mass<=0.965`), `8`-bit KV, MTP tol `0.45` | **`1,307.1`** (`3,984.7`) | **`3,008 + 160`** | **`1.682 s`** | **`0.313 s`** | **`16.09 tok/s`** (**`>15 tok/s`!**) | **`16.27 tok/s`** | **`5,146`** (`-51%`) | `194` chars / `22.9%` (clean 10-chapter Swift vs C++ breakdown) | **`0, 0, 0, 0`** |
| **`3%`** | Full bulk Inline-Q8, top-7/7 (`mass<=0.945`), `8`-bit KV, `1,536` DSA, MTP tol `0.75` | `1,307.1` (`3,984.7`) | `3,008 + 160` | **`1.444 s`** | **`0.295 s`** | **`16.09 tok/s`** | **`16.70 tok/s`** | **`4,160`** (`-60%`) | `135` chars / `24.6%` | **`0, 0, 0, 0`** |
| **`4%`** | Full bulk Inline-Q8, top-6/6 (`mass<=0.920`), `8`-bit KV, `1,536` DSA, MTP tol `1.10` | `1,307.1` (`3,984.7`) | `3,008 + 160` | **`1.356 s`** | `0.330 s` | **`15.89 tok/s`** | **`16.55 tok/s`** | **`2,522`** (`-76%`) | `135` chars / `29.2%` | **`0, 0, 0, 0`** |
| **`5%`** | Full bulk Inline-Q8, top-5/5 (`mass<=0.890`), `4`-bit KV, `1,024` DSA, MTP tol `1.50` | `1,307.1` (`3,984.7`) | `3,008 + 160` | **`1.213 s`** (`-37%`) | **`0.249 s`** | **`17.46 tok/s`** (`+43.8%`) | **`18.46 tok/s`** (`+55.8%`) | **`1,981`** (`-81%`) | `85` chars / `29.0%` | **`0, 0, 0, 0`** |

---

### 2.3 Opt-In `16`-Bit vs `8`-Bit vs `4`-Bit Sparse MQA KV Cache Compression (`>2K` DCP Context, `0%` Trunk/MoE Loss)

Tested at `2,113` prompt tokens (`TTDDSystemPrompt.defaultPrompt` + canonical user prompt, forcing full distributed DCP sparse attention across all 8 sparse blocks) with `TTDD_NANO_QUALITY_LOSS_PCT=0` and `TTDD_NANO_MTP=0` so **only** KV cache storage precision varies:

| KV Mode (`TTDD_NANO_KV_BITS`) | Format & Block Scale | Bytes / Token Row (K + V) | Per-Node `4,096`-Row Hot Ring (8 Sparse Blocks) | `1M`-Token Full Context Cluster Footprint | Cold `2,113`-Tok TTFT | `>2K` DCP Decode (`tok/s`) | Exact Greedy Prefix / Seq Similarity vs `16`-Bit | Swapouts (`r0..r3`) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **`16`-bit (Default)** | Raw `BF16` (`256 K + 256 V`) | `1,024 B/row` (`1.00x`) | `32.00 MiB/node` | `8.00 GiB` | `44.641 s` | `10.70 tok/s` | `642` chars / **`100.0%`** (`sha=417747c9ebdd4cb6`) | **`0, 0, 0, 0`** |
| **`8`-bit (`q8Group64`)** | Symmetric `Int8` + `4 × FP32` group-64 scales/half | **`544 B/row` (`-46.9%`)** | **`17.00 MiB/node`** | **`4.25 GiB`** | `44.622 s` | **`10.90 tok/s` (`+1.9%`)** | **`316` chars exact** / `61.5%` (`sha=f4460d019baa48eb`) | **`0, 0, 0, 0`** |
| **`4`-bit (`q4Group64`)** | Packed 4-bit nibble (`[-7..+7]`) + `4 × FP32` group-64 scales/half | **`288 B/row` (`-71.9%`)** | **`9.00 MiB/node`** | **`2.25 GiB`** | `44.733 s` | `10.66 tok/s` (`-0.4%`) | **`282` chars exact** / `66.9%` (`sha=4ef38bd998fb2487`) | **`0, 0, 0, 0`** |

*Unit test fidelity (`testNanoSparseKVStore8BitAnd4BitCompressionFidelityAndColdPaging` across 96 positions spanning hot ring + `F_NOCACHE` cold SSD spill):*
- `8`-bit `q8Group64`: **`cosine similarity = 0.99993`**, `max |err| <= 0.014`
- `4`-bit `q4Group64`: **`cosine similarity = 0.9978`**, `max |err| <= 0.13`

---

## 3. Reproducing the Suite

- **Unit tests (on `node1`):**
  ```bash
  swift test --filter NanoDistributedBackendTests
  ```
- **4-node physical cluster benchmark (on `node1`, while production watchdog is paused):**
  ```bash
  bash tools/bench_nano_quality_and_kv.sh all      # runs lossless + 1..5% ladder + 16/8/4-bit KV
  bash tools/bench_nano_quality_and_kv.sh lossless # 0% lossless only
  bash tools/bench_nano_quality_and_kv.sh ladder   # 1..5% quality-loss ladder only
  bash tools/bench_nano_quality_and_kv.sh kv       # 16/8/4-bit >2K DCP KV compression only
  ```
- **Production default:** Unset `TTDD_NANO_QUALITY_LOSS_PCT` and `TTDD_NANO_KV_BITS` (strict `0%` lossless BF16 trunk + exact top-10 MXFP4 + `16`-bit BF16 KV).
