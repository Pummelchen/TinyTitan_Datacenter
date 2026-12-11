# Phase E — Real Routing-Trace Cache Simulation Report

**Simulator:** [ttwd_phase_e_cache_sim.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_e_cache_sim.cpp) (implements exact `GlobalExpertCache` Clock-LFU shield + Plan V3 4-way rotated `192/192/128/128` slice geometry + per-layer cross-rank barrier straggler accounting)  
**Executed On:** `node2` (`Apple M2`)  
**Traces Replayed (`64,800` total layer-steps):**
1. `trace_v520_521tok` (`route-trace-qwen38-4bit-v520-20261015.txt.gz`, `25,008` layer-steps, `521` tokens, `473` post-warmup decode tokens)
2. `trace_prompt2_416tok` (`route-trace-qwen38-4bit-v520-20261016-prompt2.txt.gz`, `19,968` layer-steps, `416` tokens)
3. `trace_oct11` (`route-trace-qwen38-4bit-20261011.txt.gz`, `19,824` layer-steps, `413` tokens)

**Raw Data:** [phase_e_cache_sim.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_e_cache_sim.json), [phase_e_cache_simulations.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_e_cache_simulations.csv) (`273` simulated scenarios).

---

## 1. Equal-RAM Distributed 4-Node Comparison (`3,027 MiB/node` = Production `3,800`-Slot M2 Budget)

Every byte of dictionary or base-expert RAM is strictly deducted from `avail_cache_bytes` before computing effective cache slots. We also include **Control `1b` (`1b_Uncompressed_SubSlab_DualStride_Control`)**, which uses **zero compression** and simply stores `128`-channel slices in `544 KiB` slots and `192`-channel slices in `816 KiB` slots (average `680 KiB/slot`) instead of padding `128`-channel slices inside `816 KiB` slab slots:

| Configuration (`trace_v520_521tok`, `3,027 MiB/node`) | Dict / Base RAM | Effective Cache Slots | Cache Hit Rate | Misses / Token | Avg-Rank SSD / Tok | Worst-Rank SSD / Tok | Straggler Multiplier | Avg Recon / Tok (`ms`) | Calibrated Decode (`tok/s`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`1_Uncompressed_FixedStride_Baseline`** | `0 B` | `3,798` | `77.83%` | `106.41` | `70.66 MiB` | `79.27 MiB` | `1.122×` | `0.00 ms` | **`8.63`** |
| **`1b_Uncompressed_SubSlab_DualStride` (Control)** | **`0 B`** | **`4,558`** | **`82.32%`** | **`84.88`** | **`56.36 MiB`** | **`63.70 MiB`** | `1.130×` | **`0.00 ms`** | **`9.23` (`+7.0%`)** |
| `2_Compressed_Expert_Cache_RAM` (`1.136×`) | `0 B` | `5,175` | **`85.83%`** | **`67.99`** | `40.90 MiB` | `46.40 MiB` | `1.134×` | **`62.39 ms`** | **`6.15` (`-28.7%`)** |
| `3_SharedDict_16MiB + Uncompressed_Cache` | `16.0 MiB` | `3,778` | `77.66%` | `107.23` | `71.21 MiB` | `79.87 MiB` | `1.122×` | `10.66 ms` | **`7.89` (`-8.6%`)** |
| `4_SharedDict_16MiB + Compressed_Cache` | `16.0 MiB` | `5,148` | `85.70%` | `68.64` | `41.29 MiB` | `46.83 MiB` | `1.134×` | `62.29 ms` | **`6.15` (`-28.7%`)** |
| `5_BaseExpert_56MiB + Delta_Reconstruction` | `56.2 MiB` | `3,728` | `77.28%` | `109.05` | `72.42 MiB` | `81.17 MiB` | `1.121×` | `19.87 ms` | **`7.32` (`-15.2%`)** |
| `6_TTWD_Hybrid_17KiB + Uncompressed_Cache` | `17.0 KiB` | `3,798` | `77.83%` | `106.41` | `64.01 MiB` | `71.61 MiB` | `1.119×` | `17.62 ms` | **`7.71` (`-10.7%`)** |

### Two Decisive Findings from Phase E

1. **Why Compressed RAM Caching (`#2` and `#4`) Fails End-to-End Throughput:**
   - Storing compressed slices in RAM (`1.1355×` compression + dual-size packing) increases capacity to `5,175` slots (`85.83%` hit rate) and cuts worst-rank SSD traffic from `79.27 MiB/tok` to `46.40 MiB/tok` (`-41.5%`, saving `~20 ms/tok` of NVMe time).
   - **However**, two-thirds of that slot gain (`3,798 → 4,558` slots, `82.32%` hit rate, `-20.2%` SSD traffic) comes from **eliminating the fixed `816 KiB` slab stride waste on `544 KiB` `128`-channel slices (`Control 1b`)**—which requires **zero compression** and **zero decompression**!
   - True lossless compression adds only `+617` slots (`4,558 → 5,175`, `+3.5%` hit rate), while forcing the engine to **decompress all `480` active expert slices on every single token** (including cache hits!), adding **`62.39 ms/tok`** of CPU reconstruction or requiring a full entropy-decoding Metal kernel.
2. **Cross-Rank Straggler Effect (`1.10×` – `1.15×`):**
   - Because each layer synchronizes all 4 ranks at the 2-hop raw-L2 all-reduce, the layer's NVMe stall is governed by the rank that drew the most `192`-channel (`816 KiB`) misses among that layer's missed experts. Across all budgets, the **worst-rank SSD load per token is `1.096×` to `1.151×` higher** than the 4-rank average (`79.27 MiB/tok` worst-rank vs `70.66 MiB/tok` mean at `3,027 MiB/node`). Lossless compression does **not** reduce this straggler multiplier (`1.119×`–`1.134×`) because `192`-channel and `128`-channel slices compress by the exact same `~11.7%` ratio.

---

## 2. Single-Device Cache Budget Sweep (`512 MiB` to `32 GiB`, `trace_v520_521tok`)

*(Whole 640-channel Q4 expert = `2,768,896 B` aligned = `2.64 MiB/expert`; full 24,576-expert model = `64.90 GiB`)*

| Total Cache Budget | Config `1`: Uncompressed Baseline (Slots / Hit% / SSD MiB/tok / `tok/s`) | Config `2`: Compressed RAM Cache (Slots / Hit% / SSD MiB/tok / Recon `ms` / `tok/s`) | Config `6`: TTWD-Hybrid SSD + Uncomp Cache (Slots / Hit% / SSD MiB/tok / Recon `ms` / `tok/s`) |
|---:|---|---|---|
| **`512 MiB`** | `193` / `0.00%` / `1,267.5 MiB` / `2.08` | `220` / `0.00%` / `1,125.0 MiB` / `0.0 ms`* / `2.28` | `193` / `0.00%` / `1,125.0 MiB` / `203.5 ms` / `1.56` |
| **`1 GiB`** | `387` / `0.00%` / `1,267.5 MiB` / `2.08` | `440` / `0.00%` / `1,125.0 MiB` / `0.0 ms`* / `2.28` | `387` / `0.00%` / `1,125.0 MiB` / `203.5 ms` / `1.56` |
| **`2 GiB`** | `775` / `42.88%` / `723.9 MiB` / **`3.17`** | `881` / `47.70%` / `588.4 MiB` / `88.3 ms` / `2.76` | `775` / `42.88%` / `642.6 MiB` / `116.2 ms` / `2.45` |
| **`4 GiB`** | `1,551` / `59.80%` / `509.6 MiB` / **`3.99`** | `1,763` / `62.37%` / `423.3 MiB` / `115.4 ms` / `2.94` | `1,551` / `59.80%` / `452.3 MiB` / `81.8 ms` / `3.18` |
| **`8 GiB`** | `3,102` / `73.38%` / `337.4 MiB` / **`5.05`** | `3,527` / `76.22%` / `267.5 MiB` / `141.0 ms` / `3.15` | `3,102` / `73.38%` / `299.5 MiB` / `54.2 ms` / `4.16` |
| **`16 GiB`** | `6,204` / `89.64%` / `131.3 MiB` / **`7.40`** | `7,055` / `91.71%` / `93.3 MiB` / `169.7 ms` / `3.41` | `6,204` / `89.64%` / `116.5 MiB` / `21.1 ms` / `6.59` |
| **`32 GiB`** | `12,409` / `96.48%` / `44.6 MiB` / **`9.21`** | `14,110` / `96.55%` / `38.8 MiB` / `178.6 ms` / `3.50` | `12,409` / `96.48%` / `39.6 MiB` / `7.2 ms` / `8.75` |

*\*Note: At `512 MiB` (`193` slots) and `1 GiB` (`387` slots), total cache capacity is smaller than a single token's `480` active experts (`48 layers × 10 experts`), causing `100%` LRU thrash unless layer-pinned bypass is used; at every practical operating point (`≥ 2 GiB` single-device and `512 MiB–8 GiB/node` distributed), **Uncompressed Cache (`#1` / `#1b`) achieves the highest decode throughput**.*
