# TinyTitan Weight Dictionary (TTWD) — Lossless Weight Reuse Research Overview

**Date:** 2026-12-06  
**Branch:** `research/ttwd-weight-dictionary` (forked from `main` at `aaf813b181d13749a1ca84f80f228ebb5b96a045`)  
**Outcome Classification:** **Negative Result — Hypothesis Disproved (Do Not Integrate into Production)**  
**Target Model:** Qwen3.8-Flash-Next 125B-A6B (`qwen3.8-flash-next-8bitrest`, source manifest SHA-256 `061fbb54ee96024265a5aa820b08add10ff3e0f1281c861ef77258cd7cb5828b`)  
**Cluster Hardware:** 4× Mac mini M2 (`8 GB` unified memory, `256 GB` NVMe SSD, TB4Net raw-L2 Thunderbolt 4 ring)

---

## 1. Executive Summary

This study investigated, implemented, and empirically evaluated whether Qwen3.8-Flash-Next's 4-bit affine group-64 (`Q4`) routed MoE expert weights contain sufficient duplicate patterns, statistical redundancy, metadata repetition, or cross-expert similarity to reduce SSD-to-RAM traffic through a shared RAM-resident weight dictionary and lossless reconstruction—targeting single-stream decode acceleration without speculative decoding, MTP, retraining, or requantization.

Across **all 98,304 routed expert slices** (`68,451,041,280` bytes / `120,795,955,200` weights across all 48 layers, 512 experts/layer, and 4 node packages), **24 lossless compression/dictionary/delta implementations**, **100% byte-for-byte SHA-256 verification of a complete 24,576-expert node package (`17.11 GB`)**, **repeated interleaved physical NVMe + Metal GPU benchmarks across `node2`, `node3`, and `node4`**, and **273 trace-driven cache simulations**:

1. **Information-Theoretic Upper Bound (`12.87%` Ceiling):**
   - Existing TTDD aligned expert slices use **`4.5333` bits/weight** (`4.0000 bpw` packed Q4 codes + `0.5000 bpw` BF16 scale/bias + `0.0333 bpw` 16 KiB record-alignment padding).
   - Across all `120.80 billion` weights, the 16 Q4 weight codes follow a smooth, symmetric, high-entropy bell curve (`p_0 = 2.16%`, `p_7 = 11.76%`, `p_8 = 11.81%`, `p_{15} = 2.16%`) with **global Shannon entropy `3.742503 bpw`** and **first-order Markov conditional entropy `3.737306 bpw`** (mutual information between adjacent weights is only `0.0052 bits`).
   - Including the joint entropy of `(scale_BF16, bias_BF16)` pairs (`13.6134 bits / 64 weights = 0.212710 bpw`), the **strict mathematical lower bound for lossless representation is `3.950016 bpw`**—capping maximum theoretical lossless compression against 16 KiB-aligned records at **`1.1477×` (`12.87%` byte reduction)**. A `3–5×` (`67–80%`) lossless reduction is mathematically impossible on well-calibrated group-64 Q4 weights.
2. **Zero Macro-Block Duplication & Anti-Compression of Fixed Pattern Dictionaries:**
   - For sequences of **≥16 weights (`8 B`) through `16 KiB` chunks**, exact duplicate coverage across the model is **`0.0000%`** (`0` repeated `32 B` raw tiles or `36 B` full tiles across `678.3M` tracked tiles).
   - Fixed RAM-resident weight dictionaries (`64 KiB` to `64 MiB`) either save **`0.00%` physical 16 KiB-aligned SSD bytes** (at `2 B` / 4-weight granularity) or **expand payloads by `+2.35%` to `+3.53%`** (at `4 B` / `8 B` granularities due to escape-flag overhead).
   - Cross-expert XOR deltas **increase** weight entropy from `3.7425 bpw` to **`3.9333 bpw`** (the discrete convolution of two near-independent bell-shaped distributions approaches uniform 4-bit noise, bit Hamming distance `49.93%`), yielding **`0.02%` physical 16 KiB SSD savings** while sacrificing `56.25 MiB` of expert cache RAM.
3. **Stream-Separated Entropy Coding Approaches the Shannon Bound, Not Pattern Dictionaries:**
   - Nearly half of all lossless compressibility (`6.12%` of total expert bytes; `55.50%` of metadata bytes) resides in **de-interleaving the BF16 scale and bias fields** (`863` unique global BF16 scales at `6.88 bits` entropy; `944` unique global BF16 biases at `7.36 bits` entropy) from the 32-byte packed Q4 blocks.
   - Conventional **Zstandard Level 3 on separated streams (`B2_ZSTD_L3_SeparatedStreams`)** achieves **`10.90%` logical / `9.43%` physical 16 KiB SSD savings** at `0.52 ms/slice` decode, outperforming every fixed pattern dictionary (`B3`), sparse-exception dictionary (`B4`), and expert-delta scheme (`B5`).
   - Our best **TTWD-Hybrid Adaptive (`B6`)** format (17 KiB shared rANS tables + stream separation + adaptive mode selection) reaches **`11.93%` logical / `11.75%` physical 16 KiB SSD savings** across the complete 24,576-expert `node1` package (`17.11 GB → 15.10 GB`), capturing **92.7% of the mathematical Shannon limit**, but still falls below the **`15%` Promising Result threshold**.
4. **Physical Hardware Latency Regression on M2 Cluster:**
   - On NAND-cold interleaved 4-worker (`F_NOCACHE`) runs across `node2`, `node3`, and `node4`, Apple M2 NVMe reads `3–4` raw 16 KiB-aligned slices at **`1.60 GiB/s`** (`1.62 ms` for 4 slices), whereas CPU reconstruction + de-transposition into Unified Memory `MTLBuffer` adds **`+0.61 ms` (ZSTD-L3)** to **`+1.70 ms` (TTWD-rANS8)** while spiking host CPU utilization from `21–40%` to `108–195%`.
   - In the production overlapped MoE schedule (`7` resident hits on Metal GPU overlapped with `3` async NVMe misses), total layer wall latency **worsens from `1.61 ms` (Raw Q4) to `2.13 ms` (`+32.4%` slower, ZSTD-L3) and `3.08 ms` (`+91.5%` slower, TTWD-rANS8)**.

---

## 2. Distinction of Evidence Tiers

| Evidence Tier | Key Metric | Measured / Derived Value | Source Artifact |
|---|---|---|---|
| **1. Mathematical Upper Bound** | Lossless Shannon + Markov-1 + Joint `(scale, bias)` floor | `3.9500 bpw` vs `4.5333 bpw` aligned (**max `12.87%` savings**, `1.1477×`) | [phase_a_full.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_a_full.json) |
| **2. Measured Compression** | Full 24,576-expert `node1` conversion (`B6_TTWD_Hybrid_Adaptive`) | **`11.93%` logical** (`15.07 GB`), **`11.75%` physical 16K-aligned** (`15.10 GB`), 100% SHA-256 exact | [phase_bc_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_bc_node1.json) |
| **3. Simulated Cache Impact** | 4-rank distributed at `3,027 MiB/node` (`trace_v520_521tok`) | Compressed RAM cache lifts hit rate `77.83% → 85.83%`, but 480 hit decompressions/tok (`62.4 ms/tok`) drop throughput `8.63 → 6.15 tok/s` (`-28.7%`). Dual-stride *uncompressed* sub-slab reaches `82.32%` hit rate (`9.23 tok/s`, `+7.0%`) with `0 ms` decompression | [phase_e_cache_sim.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_e_cache_sim.json) |
| **4. Physical M2 SSD + Metal** | NAND-cold interleaved 7-hit / 3-miss overlapped MoE layer (`node2`–`node4`) | Raw Q4: **`1.61 ms`** (`p50 1.65 ms`, `0 B` swap) vs ZSTD-L3: **`2.13 ms`** (`+32.4%`) vs TTWD-rANS8: **`3.08 ms`** (`+91.5%`) | [phase_d_node2_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node2_cold2048.json) |
| **5. End-to-End Inference** | Current `main` K=0 TP4 single-stream baseline (`aaf813b1` / `80260487`) | **`7.18 tok/s` mean (`7.33 tok/s` peak)**, `0 B` swap; Phases F/G intentionally not integrated per Section 9 & 11 negative-result gate | [2026-12-06-single-stream-10tok-campaign.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/redesign/2026-12-06-single-stream-10tok-campaign.md) |

---

## 3. Repository & Baseline Verification Summary

- **Base Commit (`main`):** `aaf813b181d13749a1ca84f80f228ebb5b96a045`
- **Latest Qualified K=0 Single-Stream Decode Baselines:**
  - Current `main` (`80260487` / `aaf813b1`, `ttdd-pp serve --cache-capacity 3800`, batch 1, K=0, MTP off): **`7.179 tok/s` 5-rep mean (`7.331 tok/s` peak)**, `135.5 ms` ITL p50, `0 B` swap across all 4 nodes, exact 128-token SHA `e38a48efb216`, frozen 5/5 gate `[3709, 5513, 4961, 328, 248044]`.
  - Earlier attested `bin/ttdd` V3 release (`e0782185…`, receipt `a036d869`, 2,880 slots, K=0): **`3.433 tok/s`** warmup-excluded decode, `4,584 MiB/node`, `0 B` swap.
- **Verified Model Architecture & Layout (`TilePacker.swift`, `Ownership.swift`, `V3Packer.swift`):**
  - `48` layers, `512` routed experts/layer, `topK = 10`, `D = 2,560`, `H_ffn = 640`, 4-bit affine group-64 (`32 B` packed nibbles + `2 B` BF16 scale + `2 B` BF16 bias = `36 B` inline tile).
  - Plan V3 4-way rotated slicing (`192/192/128/128` channels rotated by `(layer + expert) % 4`):
    - `128`-channel slice: `15,360` tiles = `552,960 B` payload → **`557,056 B` (`544 KiB`)** 16 KiB-aligned (`4,096 B` zero pad).
    - `192`-channel slice: `23,040` tiles = `829,440 B` payload → **`835,584 B` (`816 KiB`)** 16 KiB-aligned (`6,144 B` zero pad).
  - Verified `routed_experts.bin` size on each of `node1`–`node4`: exactly `17,112,760,320` bytes (`24,576` slices/node; `node1` SHA-256 `0bec21cb9cd3a7b6816d15fe2c51e268d4fddee2151da443737ecde1a06feca3`).

---

## 4. Directory Index (`docs/research/ttwd/`)

- [README.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/README.md) — Research overview, methodology, and executive summary.
- [01-phase-a-weight-entropy-and-duplication.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/01-phase-a-weight-entropy-and-duplication.md) — Complete Phase A1–A4 entropy, pattern duplication, BF16 metadata, and cross-expert similarity analysis.
- [02-phase-b-c-compression-and-correctness.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/02-phase-b-c-compression-and-correctness.md) — Phase B1–B6 experimental codec comparison and Phase C 24,576-expert SHA-256 verification report.
- [03-phase-d-physical-ssd-and-metal-benchmarks.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/03-phase-d-physical-ssd-and-metal-benchmarks.md) — Phase D M2 cluster NVMe + Metal I/O + overlapped GPU MoE benchmark report.
- [04-phase-e-cache-simulation.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/04-phase-e-cache-simulation.md) — Phase E trace-driven cache simulation report (`512 MiB`–`32 GiB`, single-device & 4-rank distributed).
- [05-final-recommendation-and-answers.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/05-final-recommendation-and-answers.md) — Answers to all 11 research questions, negative-result classification, and highest-potential next directions.
- [06-expert-compression-pareto-sweep.md](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/06-expert-compression-pareto-sweep.md) — Exhaustive 44-protocol offline pre-compression & read+decompress Pareto sweep (`LZ4`, `LZBITMAP`, `LZFSE`, `LZMESH`, `LZRAVEN`, `ZSTD -5..22`, `Brotli`, `zlib`, `LZMA`, `Palette10`, Hybrid Split-Stream, and `MTLIOCommandQueue`).
- **Reproducible Tools (`tools/ttwd/`):**
  - [ttwd_phase_a_analyzer.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_a_analyzer.cpp) — Memory-bounded `F_NOCACHE` offline weight analyzer.
  - [ttwd_phase_bc_codecs.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_bc_codecs.cpp) — B1–B6 codecs (LZ4, LZFSE, ZSTD, ZDICT, 4-way rANS, B3 fixed dicts, B4 sparse exceptions, B5 deltas, B6 TTWD-Hybrid) + Phase C test suite.
  - [ttwd_phase_d_bench.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_d_bench.mm) — Physical Apple Silicon NVMe + `MTLIOCommandQueue` + Metal MoE GEMV interleaved A/B benchmark harness.
  - [ttwd_phase_e_cache_sim.cpp](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_e_cache_sim.cpp) — Clock-LFU-shielded `GlobalExpertCache` trace simulator.
  - [ttwd_expert_transfer_pareto.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_expert_transfer_pareto.mm) — 41-protocol × compression-level offline-packed SSD read + runtime decompression sweep.
  - [ttwd_pareto_final_ab.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_pareto_final_ab.mm) — 9-candidate 5-round paired interleaved cold-SSD A/B benchmark + verified `MTLIOCommandQueue` suite.
- **Machine-Readable Measurements (`docs/research/ttwd/data/`):**
  - [phase_a_full.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_a_full.json), [phase_a_pattern_duplication.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_a_pattern_duplication.csv)
  - [phase_bc_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_bc_node1.json), [phase_b_compression_comparison.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_b_compression_comparison.csv)
  - [phase_d_node2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node2.json), [phase_d_node3.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node3.json), [phase_d_node4.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node4.json), [phase_d_node2_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node2_cold2048.json), [phase_d_node3_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node3_cold2048.json), [phase_d_node4_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node4_cold2048.json), [phase_d_physical_benchmarks.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_physical_benchmarks.csv)
  - [phase_e_cache_sim.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_e_cache_sim.json), [phase_e_cache_simulations.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_e_cache_simulations.csv)
  - [pareto_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node1.json), [pareto_node2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node2.json), [pareto_node3_p2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_node3_p2.json), [pareto_protocols_node1.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node1.csv), [pareto_protocols_node2.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_protocols_node2.csv)
  - [pareto_final_ab_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_node1.json), [pareto_final_ab_node2.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_node2.json), [pareto_final_ab_summary.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/pareto_final_ab_summary.csv), [mtlio_fixed_node1.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/mtlio_fixed_node1.json)
