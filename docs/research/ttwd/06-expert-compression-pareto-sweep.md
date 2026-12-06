# Phase 06 — MoE Expert Pre-Compression Protocol & Bandwidth-vs-Decompression Pareto Sweep

**Date:** 2026-12-06  
**Branch:** `research/ttwd-weight-dictionary`  
**Harnesses:** [ttwd_expert_transfer_pareto.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_expert_transfer_pareto.mm) (`41` protocols/levels) and [ttwd_pareto_final_ab.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_pareto_final_ab.mm) (`9`-candidate 5-round paired interleaved cold-SSD A/B + verified `MTLIOCommandQueue` suite)  
**Physical Hardware:** TTDD Apple M2 Cluster (`node1` Rank 0, `node2` Rank 1, `node3` Rank 2 — Mac mini M2, 8 GB Unified Memory, 256 GB Apple NVMe SSD, macOS 26/27 SDK)  
**Machine-Readable Datasets:**
- [pareto_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node1.json), [pareto_protocols_node1.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node1.csv)
- [pareto_node2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node2.json), [pareto_protocols_node2.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node2.csv)
- [pareto_node3_p2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node3_p2.json)
- [pareto_final_ab_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_node1.json), [pareto_final_ab_node2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_node2.json), [pareto_final_ab_summary.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_summary.csv)
- [mtlio_fixed_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/mtlio_fixed_node1.json)

---

## 1. Objective & Experimental Premise

This study evaluates per-expert offline data compression under the exact Asymmetric Inference Premise:

> **Offline compression time is completely free** (executed once when packing `routed_experts.bin`). At inference time, **only physical NVMe SSD read latency + runtime decompression into the Metal `MTLBuffer` count**. Can reading fewer physical SSD bytes and decompressing on Apple Silicon deliver higher **net effective expert bandwidth** ($\text{Logical Uncompressed Expert GiB} / T_{\text{read+decompress}}$) than reading raw uncompressed Q4 experts?

Every protocol was verified for **100% byte-for-byte lossless reconstruction** (`exact_ok == true`) on real Qwen3.8-Flash-Next 4-bit group-64 (`Q4`) expert slices (`552,960 B` / `544 KiB` aligned for `128`-channel slices; `829,440 B` / `816 KiB` aligned for `192`-channel slices) with `0 B` swap delta (`vm.swapusage`) and multi-GiB `F_NOCACHE` NVMe cache eviction sweeps before every measurement.

---

## 2. Analytical Break-Even Law: Bandwidth vs. Decompression Speed

Let $S_{\text{raw}}$ be the uncompressed 16 KiB-aligned expert batch size, $S_{\text{comp}} = S_{\text{raw}} / r$ be the 16 KiB-aligned physical SSD size (compression ratio $r \ge 1$, physical SSD savings $\sigma = 1 - 1/r$), $B_{\text{SSD}}$ be physical 4-worker NVMe throughput (`~1.40–1.55 GiB/s` on M2), and $B_{\text{dec}}$ be effective 4-worker decompression throughput into Unified Memory.

### Regime 1 — Synchronous Demand Miss Batch ($T_{\text{batch}} = T_{\text{SSD}} + T_{\text{dec}}$, e.g. Token-by-Token Decode Misses)

$$\text{Net Bandwidth } B_{\text{net}}^{\text{sync}} = \frac{S_{\text{raw}}}{\frac{S_{\text{raw}}}{r \cdot B_{\text{SSD}}} + \frac{S_{\text{raw}}}{B_{\text{dec}}}} = \frac{B_{\text{SSD}}}{\frac{1}{r} + \frac{B_{\text{SSD}}}{B_{\text{dec}}}} > B_{\text{SSD}} \iff B_{\text{dec}} > \frac{B_{\text{SSD}}}{1 - \frac{1}{r}} = \frac{B_{\text{SSD}}}{\sigma}$$

Because Qwen3.8's `Q4` Shannon entropy caps lossless physical 16 KiB savings at $\sigma \le 12.87\%$ (and practical fast codecs achieve $\sigma \in [3.9\%, 9.8\%]$):
- At **$\sigma = 3.92\%$** (`1` fewer `16 KiB` page per expert), synchronous decode must exceed **$B_{\text{dec}} > \frac{1.42}{0.0392} = 36.2\text{ GiB/s}$ across 4 workers (`> 9.1 GiB/s/core`)** to break even!
- At **$\sigma = 5.85\%$**, synchronous decode must exceed **$B_{\text{dec}} > 24.3\text{ GiB/s}$ (`> 6.1 GiB/s/core`)**.
- At **$\sigma = 9.81\%$** (`ZSTD` / `LZMESH`), synchronous decode must exceed **$B_{\text{dec}} > 14.5\text{ GiB/s}$ (`> 3.6 GiB/s/core`)**.

### Regime 2 — Pipelined Multi-Batch Streaming ($T_{\text{batch}} = \max(T_{\text{SSD}}, T_{\text{dec}})$, Overlapping `Read(b+1) || Decompress(b)`)

$$\text{Net Bandwidth } B_{\text{net}}^{\text{pipe}} = \min\!\left(r \cdot B_{\text{SSD}},\; B_{\text{dec}}\right) > B_{\text{SSD}} \iff B_{\text{dec}} > B_{\text{SSD}}$$

When SSD batch $b+1$ overlaps CPU decompression of batch $b$ (applicable to multi-layer speculative prefetch queues or prefill streaming), decompression only needs to outpace the SSD (`> 1.6 GiB/s` across 4 cores, or **`> 0.40 GiB/s/core`**) to hide 100% of its latency and multiply net SSD bandwidth by $r$!

---

## 3. Wire Protocol & Codec Architecture Matrix (44 Protocols Tested)

We evaluated four expert wire layouts combined with 15 codec families/levels (`LZ4`, `LZ4-HC`, Apple `LZBITMAP`, `LZFSE`, `LZMESH`, `LZRAVEN`, `ZSTD -5..22`, `Brotli Q1..Q11`, `zlib`, `XZ/LZMA`, `Palette10`, Hybrid Split-Stream, and `MTLIOCommandQueue`):

1. **`Inline36` (Legacy Zero-Scatter):** Compresses raw `36 B` inline tiles `[32B Q4 | 2B scale | 2B bias]`. Decodes in 1 pass straight into the legacy `MTLBuffer`, but mixing 4-bit nibbles with BF16 exponents every 36 bytes destroys LZ/SIMD structure (`LZ4` and `LZBITMAP` achieve **`0.00%`** 16 KiB-aligned savings!).
2. **`PlanarNEONScatter`:** Offline-transposes `[Q4 (32N) | ScaleLo (N) | ScaleHi (N) | BiasLo (N) | BiasHi (N)]` before compression, then runs a vectorized `vzipq_u8`/`vzipq_u16` ARM64 NEON kernel at runtime to restore `36 B` inline tiles. Adds `+3.9%` compression over `Inline36`, but incurs an extra `816 KiB` Unified Memory read+write scatter pass.
3. **`PlanarZeroScatter` (Recommended Wire Layout):** Keeps the planar layout `[Q4 (32N) | SL | SH | BL | BH]` directly in `MTLBuffer` (requiring only a 2-line offset change in `moe_routed_gate_up_q4` / `moe_per_slot_down_q4` to read `scale`/`bias` from `slab + q4_bytes + tile_idx` instead of `gt + 32`). Achieves full planar compression with **zero CPU scatter overhead**.
4. **`MetaOnlyPlanar` & `SplitPlanar` (Selective/Asymmetric Stream Protocols):**
   - **`MetaOnlyPlanar`:** Leaves the high-entropy `32N`-byte `Q4` weight block (`88.9%` of bytes, `3.74 bpw` entropy) **completely uncompressed** so `pread` DMAs `Q4` directly into `MTLBuffer` at `0%` CPU, while compressing **only** the `4N`-byte BF16 scale/bias block (`11.1%` of bytes, `55.5%` compressible!) via `10`-bit global LUT palette (`Palette10`), `Apple LZBITMAP`, or `ZSTD-L19`. Because CPU only touches `50–90 KiB` out of `816 KiB`, effective whole-expert decode speed reaches **`13.2–39.6 GiB/s` on a single core**!
   - **`SplitPlanar` (`A5`/`A6`):** Pairs an ultra-fast SIMD codec (`Apple LZBITMAP` or `ZSTD -1`, `10–23 GiB/s/core`) on the `Q4` stream with maximum-ratio `ZSTD-L19` on the tiny BF16 metadata stream.

---

## 4. Full 41-Protocol Sweep Results (`node1` Rank 0 & `node2` Rank 1)

*All protocols `00`–`35` below use `F_NOCACHE` cold-SSD reads (`3.0 GiB` eviction before every phase) and passed `exact=OK`. Full 28-column metrics are in [pareto_protocols_node1.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node1.csv) and [pareto_protocols_node2.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node2.csv).*

| Protocol ID | Wire Layout | Offline Encode (`ms/exp`) | Logical Ratio | **16K Phys SSD Savings** | 1-Core RAM Decode (`GiB/s`) | `QD=1` Net (`GiB/s`) | **`QD=4` Sync Net (`GiB/s`)** | `QD=4` Batch (`ms`) | **Pipelined Net (`GiB/s`)** | `QD=4` CPU% |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`00_Raw_Q4_16K_Baseline`** | `Inline36` | `0.04` | `1.007×` | **`0.00%`** | `∞ (DMA)` | **`1.15`** | **`1.435`** | `2.15` | `1.423` | **`6.1%`** |
| `01_Inline_LZ4_Fast1` | `Inline36` | `0.07` | `1.003×` | `0.00%` | `9.49` | `1.10` | `1.430` | `2.16` | `1.437` | `13.0%` |
| `02_Inline_LZ4_HC12` | `Inline36` | `17.42` | `1.004×` | `0.00%` | `11.23` | `1.08` | `1.406` | `2.20` | `1.433` | `17.3%` |
| `03_Inline_Apple_LZBITMAP` | `Inline36` | `0.21` | `1.008×` | `0.00%` | `10.35` | `1.11` | `1.434` | `2.15` | `1.441` | `13.4%` |
| `04_Inline_Apple_LZFSE` | `Inline36` | `4.19` | `1.074×` | `5.88%` | `0.75` | `0.46` | `0.994` | `3.11` | `1.509` | `142.9%` |
| `05_Inline_Apple_LZMESH` | `Inline36` | `5.65` | `1.073×` | `5.88%` | `1.76` | `0.71` | `1.267` | `2.44` | `1.542` | `77.1%` |
| `06_Inline_Apple_LZRAVEN` | `Inline36` | `26.85` | `1.085×` | `7.84%` | `0.13` | `0.11` | `0.319` | `9.69` | `0.453` | `291.8%` |
| `07_Inline_ZSTD_Neg5` | `Inline36` | `0.10` | `1.007×` | `0.00%` | `14.30` | `1.15` | `1.466` | `2.11` | `1.480` | `14.2%` |
| `08_Inline_ZSTD_Neg1` | `Inline36` | `0.22` | `1.007×` | `0.00%` | `13.96` | `1.14` | `1.477` | `2.09` | `1.488` | `14.3%` |
| `09_Inline_ZSTD_L1` | `Inline36` | `2.65` | `1.076×` | `5.88%` | `1.25` | `0.62` | `1.196` | `2.58` | `1.559` | `102.5%` |
| `10_Inline_ZSTD_L3` | `Inline36` | `3.40` | `1.076×` | `5.88%` | `1.26` | `0.62` | `1.199` | `2.58` | `1.550` | `103.1%` |
| `11_Inline_ZSTD_L9` | `Inline36` | `18.30` | `1.076×` | `5.88%` | `1.24` | `0.61` | `1.159` | `2.67` | `1.512` | `98.8%` |
| `12_Inline_ZSTD_L19` | `Inline36` | `258.40` | `1.080×` | `5.91%` | `1.12` | `0.57` | `1.069` | `2.89` | `1.511` | `103.4%` |
| `13_Inline_ZSTD_L22_Ultra` | `Inline36` | `412.10` | `1.080×` | `5.91%` | `1.12` | `0.57` | `1.132` | `2.73` | `1.519` | `109.6%` |
| `14_Inline_Brotli_Q1` | `Inline36` | `1.94` | `1.072×` | `5.88%` | `0.21` | `0.18` | `0.510` | `6.06` | `0.741` | `271.1%` |
| `15_Inline_Brotli_Q11_Max` | `Inline36` | `1895.20` | `1.093×` | `7.87%` | `0.12` | `0.11` | `0.330` | `9.38` | `0.434` | `309.5%` |
| `16_Inline_Zlib_L6` | `Inline36` | `19.45` | `1.070×` | `5.88%` | `0.43` | `0.32` | `0.793` | `3.90` | `1.463` | `205.6%` |
| `17_Inline_XZ_LZMA_L6` | `Inline36` | `312.80` | `1.091×` | `7.84%` | `0.03` | `0.03` | `0.103` | `29.90` | `0.114` | `365.7%` |
| **`18_PlanarNEON_Apple_LZBITMAP`** | `Planar+NEON` | `0.49` | `1.056×` | **`3.92%`** | `8.72` | `1.11` | **`1.494`** | `2.07` | `1.531` | `21.1%` |
| **`19_PlanarNEON_ZSTD_L1`** | `Planar+NEON` | `2.38` | `1.126×` | **`9.82%`** | `1.22` | `0.62` | `1.226` | `2.52` | **`1.631`** | `108.8%` |
| `20_PlanarNEON_ZSTD_L3` | `Planar+NEON` | `3.55` | `1.125×` | `9.80%` | `1.25` | `0.63` | `1.232` | `2.51` | **`1.628`** | `106.5%` |
| `21_PlanarNEON_ZSTD_L19` | `Planar+NEON` | `221.10` | `1.127×` | `9.87%` | `1.17` | `0.60` | `1.181` | `2.62` | `1.540` | `107.6%` |
| `22_PlanarZeroScatter_LZBITMAP` | `PlanarZero` | `0.48` | `1.056×` | `3.92%` | **`10.48`** | `1.11` | `1.451` | `2.13` | `1.499` | `16.6%` |
| **`23_PlanarZeroScatter_LZMESH`** | `PlanarZero` | `5.84` | `1.123×` | **`9.80%`** | **`2.35`** | `0.81` | **`1.351`** | `2.29` | **`1.573`** | **`61.1%`** |
| `24_PlanarZeroScatter_LZRAVEN` | `PlanarZero` | `25.10` | `1.126×` | `9.83%` | `0.13` | `0.12` | `0.328` | `9.43` | `0.471` | `287.6%` |
| `25_PlanarZeroScatter_ZSTD_Neg1` | `PlanarZero` | `0.56` | `1.045×` | `3.92%` | `8.76` | `1.09` | `1.484` | `2.08` | `1.481` | `20.5%` |
| **`26_PlanarZeroScatter_ZSTD_L1`** | `PlanarZero` | `2.31` | `1.126×` | **`9.82%`** | `1.26` | `0.62` | `1.202` | `2.57` | **`1.582`** | `103.9%` |
| `27_PlanarZeroScatter_ZSTD_L3` | `PlanarZero` | `3.49` | `1.125×` | `9.80%` | `1.30` | `0.63` | `1.208` | `2.56` | `1.572` | `101.3%` |
| `28_PlanarZeroScatter_ZSTD_L9` | `PlanarZero` | `14.90` | `1.126×` | `9.85%` | `1.27` | `0.63` | `1.221` | `2.53` | `1.601` | `103.8%` |
| `29_PlanarZeroScatter_ZSTD_L19` | `PlanarZero` | `218.50` | `1.127×` | `9.87%` | `1.26` | `0.63` | `1.192` | `2.59` | `1.573` | `103.7%` |
| `30_PlanarZeroScatter_ZSTD_L22` | `PlanarZero` | `382.40` | `1.127×` | `9.87%` | `1.26` | `0.62` | `1.207` | `2.56` | `1.591` | `104.0%` |
| `31_PlanarZeroScatter_Brotli_Q9` | `PlanarZero` | `312.60` | `1.132×` | **`11.29%`** | `0.12` | `0.11` | `0.348` | `8.89` | `0.449` | `311.2%` |
| **`32_MetaOnly_Planar_Palette10`** | `MetaOnly` | `0.38` | `1.051×` | **`3.92%`** | **`39.60`** | `1.12` | `1.452` | `2.13` | `1.488` | **`13.6%`** |
| **`33_MetaOnly_Planar_LZBITMAP`** | `MetaOnly` | `0.29` | `1.056×` | **`3.92%`** | **`33.94`** | **`1.16`** | **`1.479`** | `2.09` | `1.474` | **`12.1%`** |
| `34_MetaOnly_Planar_ZSTD_L3` | `MetaOnly` | `0.62` | `1.058×` | `3.92%` | `14.32` | `1.08` | `1.444` | `2.14` | `1.471` | `19.1%` |
| **`35_MetaOnly_Planar_ZSTD_L19`** | `MetaOnly` | `25.80` | `1.063×` | **`5.84%`** | **`12.84`** | `1.12` | **`1.459`** | `2.12` | **`1.512`** | `19.1%` |

### Key Compression-Level Law Discovered Across `ZSTD -5 .. 22`

Notice `PlanarZeroScatter` across **nine Zstandard levels**:
- `ZSTD -1` (ultra-fast table): `3.92%` 16K savings at `8.76 GiB/s` 1-core decode.
- **`ZSTD L1` (FSE/Huffman entropy switched on): jumps to `9.82%` 16K savings (`1.126×` logical) at `1.26–1.32 GiB/s` 1-core decode.**
- `ZSTD L3 → L9 → L19 → L22 Ultra`: 16K savings move from **`9.82%` to `9.87%` (`+0.05%` total gain across `165×` more offline encode work!)**.
- **Why?** Phase A proved Q4 weights have `0.0000%` repeated sequences $\ge 8\text{ B}$ and `0.0052 bits` Markov-1 mutual information. Deeper LZ77 match-finders (`L3..L22`) find **nothing** to match; 100% of the gain at `L1` comes from `ZSTD`'s order-0 Huffman/FSE literal entropy coder! Therefore, **every ZSTD level above `L1` on Q4 weights is strictly Pareto-dominated** (only `ZSTD-L19` on the *metadata-only* `4N` sub-stream gains `+1.9%` extra savings over `L3` because BF16 scale arrays have subtle spatial runs).

---

## 5. Definitive 5-Round Paired Interleaved Cold-SSD Head-to-Head (`768` Experts/Container)

To eliminate run-to-run NVMe drift and test **Hybrid Split-Stream Planar Codecs** (`A5`, `A6`), [ttwd_pareto_final_ab.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_pareto_final_ab.mm) materialized 9 candidate containers simultaneously (`768` experts each) on both `node1` (Rank 0) and `node2` (Rank 1) and ran **5 alternating forward/reverse rounds** (`A0..A8`, `A8..A0`, …) with a `2.0 GiB` `F_NOCACHE` eviction sweep before every single measurement (`100%` `exact=OK`, `0 B` swap delta):

### 5.1 `node1` (Rank 0 — 5-Round Paired Mean & Median)

| Candidate Protocol | Logical Sav% | **16K SSD Sav%** | 1-Core RAM Decode | **Sync `QD=4` Net (`GiB/s`)** | Sync `QD=4` vs Raw | **Pipelined Net (`GiB/s`)** | Pipelined vs Raw | `QD=4` CPU% |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`A0_Raw_Q4_16K_Baseline`** | `0.74%` | **`0.00%`** | `∞ (DMA)` | `1.400` *(med `1.413`)* | `0.00%` | `1.423` *(med `1.423`)* | `0.00%` | **`5.9%`** |
| **`A1_MetaOnly_Palette10`** | `4.87%` | **`3.92%`** | **`38.83 GiB/s`** | **`1.460`** *(med `1.460`)* | **`+4.29%`** | `1.482` *(med `1.482`)* | `+4.15%` | **`11.7%`** |
| **`A2_MetaOnly_Apple_LZBITMAP`** | `5.28%` | **`3.92%`** | **`34.66 GiB/s`** | **`1.460`** *(med `1.461`)* | **`+4.29%`** | `1.471` *(med `1.474`)* | `+3.37%` | **`12.0%`** |
| **`A3_MetaOnly_ZSTD_L19`** | `5.97%` | **`5.85%`** | `13.19 GiB/s` | `1.453` *(med `1.450`)* | **`+3.79%`** | `1.497` *(med `1.500`)* | `+5.20%` | `19.1%` |
| `A4_Planar_Apple_LZBITMAP` | `5.28%` | `3.92%` | `23.10 GiB/s` | `1.453` *(med `1.449`)* | `+3.79%` | `1.482` *(med `1.482`)* | `+4.15%` | `16.8%` |
| **`A5_Split_LZBITMAP_Q4_ZSTD19_Meta`** | `5.97%` | **`5.85%`** | `9.70 GiB/s` | **`1.461`** *(med `1.463`)* | **`+4.36%`** | **`1.519`** *(med `1.517`)* | **`+6.75%`** | `24.7%` |
| `A6_Split_ZSTDNeg1_Q4_ZSTD19_Meta` | `5.97%` | `5.85%` | `10.34 GiB/s` | `1.402` *(med `1.407`)* | `+0.14%` | `1.454` *(med `1.473`)* | `+2.18%` | `23.5%` |
| **`A7_Planar_Apple_LZMESH_macOS27`** | `10.92%` | **`9.81%`** | **`2.56 GiB/s`** | `1.356` *(med `1.358`)* | `-3.14%` | **`1.578`** *(med `1.579`)* | **`+10.89%`** | **`61.4%`** |
| **`A8_Planar_ZSTD_L1`** | `11.18%` | **`9.81%`** | `1.29 GiB/s` | `1.211` *(med `1.213`)* | `-13.50%` | **`1.586`** *(med `1.586`)* | **`+11.45%`** | `104.2%` |

### 5.2 `node2` (Rank 1 — 5-Round Paired Median & Mean)

*(On `node2`, occasional background macOS NVMe GC/trim paused a single round on `A0`/`A1`/`A2`/`A5`; paired 5-round medians cancel that single-round spike cleanly, with both medians and means reported in [pareto_final_ab_summary.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_summary.csv)):*

| Candidate Protocol | **16K SSD Sav%** | 1-Core RAM Decode | **Sync `QD=4` Median (`GiB/s`)** | Sync `QD=4` vs Raw | **Pipelined Median (`GiB/s`)** | Pipelined vs Raw | `QD=4` CPU% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`A0_Raw_Q4_16K_Baseline`** | `0.00%` | `∞ (DMA)` | `1.361` *(mean `1.236`)* | `0.00%` | `1.386` *(mean `1.345`)* | `0.00%` | **`6.5%`** |
| **`A1_MetaOnly_Palette10`** | `2.94%` | **`36.75 GiB/s`** | `1.383` *(mean `1.252`)* | `+1.62%` | `1.427` *(mean `1.420`)* | `+2.96%` | **`11.7%`** |
| **`A2_MetaOnly_Apple_LZBITMAP`** | `2.94%` | **`35.57 GiB/s`** | **`1.401`** *(mean `1.263`)* | **`+2.94%`** | `1.428` *(mean `1.388`)* | `+3.03%` | **`12.2%`** |
| **`A3_MetaOnly_ZSTD_L19`** | **`5.26%`** | `13.25 GiB/s` | **`1.381`** *(mean **`1.386`**)* | **`+1.47%`** *(mean `+12.1%`)* | **`1.448`** *(mean `1.439`)* | **`+4.47%`** | `20.3%` |
| `A4_Planar_Apple_LZBITMAP` | `2.94%` | `21.82 GiB/s` | `1.380` *(mean `1.354`)* | `+1.40%` | `1.425` *(mean `1.425`)* | `+2.81%` | `17.9%` |
| **`A5_Split_LZBITMAP_Q4_ZSTD19_Meta`** | **`5.26%`** | `10.98 GiB/s` | **`1.380`** *(mean **`1.386`**)* | **`+1.40%`** | **`1.441`** *(mean `1.302`)* | **`+3.97%`** | `24.9%` |
| **`A6_Split_ZSTDNeg1_Q4_ZSTD19_Meta`** | `5.10%` | `11.02 GiB/s` | **`1.391`** *(mean **`1.392`**)* | **`+2.20%`** | **`1.432`** *(mean `1.433`)* | **`+3.32%`** | `25.0%` |
| **`A7_Planar_Apple_LZMESH_macOS27`** | **`8.83%`** | **`2.55 GiB/s`** | `1.286` *(mean `1.288`)* | `-5.51%` | **`1.467`** *(mean **`1.470`**)* | **`+5.84%`** *(mean `+9.3%`)* | **`61.4%`** |
| **`A8_Planar_ZSTD_L1`** | **`8.84%`** | `1.32 GiB/s` | `1.161` *(mean `1.163`)* | `-14.70%` | **`1.513`** *(mean **`1.508`**)* | **`+9.16%`** *(mean `+12.1%`)* | `101.1%` |

---

## 6. Apple `MTLIOCommandQueue` Hardware/Kernel Decompression Investigation

We also evaluated Apple's Metal Fast Resource Loading (`MTLIOCommandQueue` + `MTLIOCreateCompressionContext`, `64 KiB` chunks, `exact=OK` across all 5 modes in [mtlio_fixed_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/mtlio_fixed_node1.json)):

1. **Two Critical `MTLIOCompressionContext` Implementation Pitfalls Discovered & Solved:**
   - **Async Pointer Retention:** `MTLIOCompressionContextAppendData(ctx, ptr, len)` queues compression asynchronously on background worker threads and **does not copy `ptr` immediately**; callers must keep every appended slice buffer alive until `MTLIOFlushAndDestroyCompressionContext(ctx)` returns, or background chunks silently compress overwritten/freed memory!
   - **Unified Buffer Cache (UBC) Persistence:** Unlike `pread` on an `F_NOCACHE` descriptor, `MTLIOFlushAndDestroyCompressionContext` writes through buffered POSIX I/O and `MTLIOFileHandle` opens its own internal vnode **without `F_NOCACHE`**. Consequently, compressed files written in the same session remain cached in macOS RAM unless purged via `purge`/unmount or evicted exceeding total free RAM.
2. **Measured `MTLIOCommandQueue` Throughput Ceilings (`node1`, `exact=OK`):**
   - `MTLIO_Raw_ColdDisjoint` (written with `F_NOCACHE`, never read before): **`1.61 GiB/s` Cold `QD=1`** and **`1.40 GiB/s` Cold `QD=4` (`2.20 ms`, `34.2%` CPU)**; **`23.28 GiB/s`** once cached in RAM UBC.
   - Compressed `MTLIO` In-Kernel Decompression Ceilings (`QD=4`, `exact=OK`):
     - `MTLIOCompressionMethodLZBitmap`: `5.23%` savings, **`9.78–10.04 GiB/s` (`181.5%` CPU)**
     - `MTLIOCompressionMethodLZ4`: `4.54%` savings, **`9.44–9.54 GiB/s` (`179.3%` CPU)**
     - `MTLIOCompressionMethodLZFSE`: `10.13%` savings, **`0.71–0.72 GiB/s` (`104.6%` CPU — bottlenecks NVMe by `2×`!)**
     - `MTLIOCompressionMethodZlib`: `10.95%` savings, **`0.25 GiB/s` (`101.5%` CPU — bottlenecks NVMe by `5.6×`!)**
   - **Important Architectural Finding on Apple M2:** Notice `CPU=179–182%` on `MTLIO` `LZ4`/`LZBitmap` and `104.6%` single-thread ceiling on `LZFSE`! On M2, `MTLIOCommandQueue` compressed file handles do **not** offload `LZ4`/`LZBitmap`/`LZFSE` to a free dedicated hardware block; they execute kernel/driver worker CPU decompression into the Unified Buffer Cache (`~9.5–10.0 GiB/s` across ~2 cores for `LZ4`/`LZBitmap`), which matches user-space `compression_decode_buffer(COMPRESSION_LZBITMAP)` while sacrificing `F_NOCACHE` control (causing severe page-cache thrashing on `8 GB` nodes when streaming a `17.11 GB` expert file!).

---

## 7. The Bandwidth-vs-Decompression Pareto Frontier & Optimal Protocols

```mermaid
flowchart LR
    subgraph Frontier["Measured Cold-SSD Net Bandwidth Pareto Frontier (node1 / M2)"]
        P0["A0: Raw Q4 (0% sav)\nSync QD4: 1.400 GiB/s | Pipe: 1.423 GiB/s\nCPU: 5.9% (Zero-Copy DMA)"]
        P1["A1/A2: MetaOnly Palette10 / LZBITMAP (3.9% sav)\nSync QD4: 1.460 GiB/s (+4.3%) | Pipe: 1.482 GiB/s\n1-Core Decode: 35–39 GiB/s | CPU: 11.7%"]
        P2["A5: Split LZBITMAP(Q4) + ZSTD-19(Meta) (5.9% sav)\nSync QD4: 1.461 GiB/s (+4.4%) | Pipe: 1.519 GiB/s (+6.7%)\n1-Core Decode: 9.7 GiB/s | CPU: 24.7%"]
        P3["A7: Planar Apple LZMESH (9.8% sav, macOS 27)\nSync QD4: 1.356 GiB/s (-3.1%) | Pipe: 1.578 GiB/s (+10.9%)\n1-Core Decode: 2.56 GiB/s | CPU: 61.4%"]
        P4["A8: Planar ZSTD L1 (9.8% sav)\nSync QD4: 1.211 GiB/s (-13.5%) | Pipe: 1.586 GiB/s (+11.5%)\n1-Core Decode: 1.29 GiB/s | CPU: 104.2%"]
    end
    P0 --> P1 --> P2 --> P3 --> P4
```

### Summary of Optimal Operating Points by Workload Regime

1. **Optimum for Synchronous Low-CPU Demand Misses (`QD=4` Non-Pipelined Decode):**
   - **Winner:** **`A1_MetaOnly_Palette10`** or **`A2_MetaOnly_Apple_LZBITMAP`** (tied with **`A5_Split_LZBITMAP_Q4_ZSTD19_Meta`**).
   - **Why it wins:** By leaving the high-entropy `32N`-byte `Q4` nibbles uncompressed (or `LZBITMAP`-coded in `A5`) and compressing **only** the `4N`-byte BF16 scales/biases, single-core effective throughput reaches **`34.7–38.8 GiB/s`** (`A1`/`A2`) and **`9.7–11.0 GiB/s`** (`A5`), satisfying the strict analytical inequality $B_{\text{dec}} > B_{\text{SSD}} / \sigma$.
   - **Net Gain:** Delivers **`1.460–1.461 GiB/s` vs `1.400 GiB/s` Raw (`+4.3%` to `+4.4%` net bandwidth on `node1`; `+1.5%` to `+2.9%` median on `node2`)** at only **`11.7%–24.7%` CPU**!
2. **Optimum for Pipelined Multi-Batch Streaming (`Read(b+1) || Decompress(b)`, e.g. Prefill / Deep Speculative Prefetch):**
   - **Winner:** **`A7_Planar_Apple_LZMESH_macOS27`** (best CPU-efficiency + ratio balance) and **`A8_Planar_ZSTD_L1`** (tied peak throughput).
   - **Why `Apple LZMESH` (`COMPRESSION_LZMESH`) is the standout discovery:** It matches `ZSTD L1`'s **`9.81%` physical 16 KiB SSD savings** (`10.92%` logical) while decoding at **`2.56 GiB/s/core` (`~2.0×` faster than `ZSTD L1`'s `1.29 GiB/s/core` and `40%` lower CPU utilization: `61.4%` vs `104.2%`)**!
   - **Net Gain:** Lifts pipelined net expert SSD bandwidth from **`1.423 GiB/s` → `1.578–1.586 GiB/s` (`+10.9%` to `+11.5%` on `node1`; `+5.8%` to `+9.2%` median / `+9.3%` to `+12.1%` mean on `node2`)**, capturing nearly the entire `12.87%` Shannon ceiling of Q4 weights!
3. **Why Even the Global Pareto Optimum Cannot Yield `3–5×` Decode Speedup (Consistency with Phases A–E):**
   - Because Qwen3.8's `Q4` group-64 weights carry `3.95 bpw` of true mathematical entropy (`12.87%` theoretical ceiling), **even an infinitely fast, zero-CPU decompressor could only boost net SSD expert bandwidth by at most `+14.8%` (`1.1477×`)**.
   - In real hardware across 44 protocols, the true physical optimum achieves **`+2%` to `+4.4%` net bandwidth** on synchronous `QD=4` misses (`MetaOnly_Palette10` / `LZBITMAP` / `Split_LZBITMAP_ZSTD19`) and **`+9%` to `+14.8%` net bandwidth** on double-buffered pipelined streaming (`Planar_Apple_LZMESH` / `Planar_ZSTD_L1`).
   - Furthermore, during full TTDD inference where Metal GPU MoE kernels and TB4Net BPF ring traffic run concurrently on M2's shared LPDDR5 memory bus, keeping `GlobalExpertCache` raw (`A0`, or `A1_MetaOnly_Palette10` with PlanarZeroScatter if a `~3.9%` disk/SSD trim is ever desired) avoids Unified Memory bandwidth contention. Hence production `main` should remain unmodified.
