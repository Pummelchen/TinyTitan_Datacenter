# Phase D — Physical Apple Silicon NVMe + Metal Hardware Benchmark Report

**Harness:** [ttwd_phase_d_bench.mm](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/tools/ttwd/ttwd_phase_d_bench.mm)  
**Hardware:** Physical TTDD M2 Cluster (`node2` Rank 1, `node3` Rank 2, `node4` Rank 3 — Mac mini M2, 8 GB Unified Memory, 256 GB Apple NVMe SSD, Metal GPU)  
**Raw Data:** [phase_d_node2_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node2_cold2048.json), [phase_d_node3_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node3_cold2048.json), [phase_d_node4_cold2048.json](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_node4_cold2048.json), [phase_d_physical_benchmarks.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_physical_benchmarks.csv)

---

## 1. Benchmark Methodology

To avoid synthetic shortcuts or OS/controller cache illusions:
1. **Real Model Data & Production Allocation Model:** Uses each node's deployed `routed_experts.bin` (`17.11 GB`), `MTLResourceStorageModeShared` Unified Memory `expertSlab`, 4 `.userInteractive` GCD `F_NOCACHE` `pread` workers (matching `NVMeSliceReader.swift`), `MTLIOCommandQueue` (`MTLFP` fast resource loading), `gpuEvent.signaledValue` user-space spin-wait (matching `MetalContext.swift`), and the exact `moe_routed_gate_up_q4` + `moe_per_slot_down_q4` Metal kernels.
2. **True NAND-Cold Eviction (`cold2048`):** Writes `2,048` compressed expert slices (`1.43 GB` raw → `1.29 GB` ZSTD-L3 / `1.27 GB` TTWD-rANS8) with `F_NOCACHE`, then streams **`3.5 GiB` of unrelated `routed_experts.bin` sectors via `F_NOCACHE`** before timing so both macOS UBC and the NVMe controller's SRAM write buffer are completely cold.
3. **Repeated Interleaved A/B/C Execution:** Multi-expert `QD=4` and overlapped `7-Hit / 3-Miss` GPU+SSD workloads execute in **3 interleaved rounds (`A → B → C → A → B → C → A → B → C`, `80` layers/round = `240` layers / `720–960` expert misses per variant per node)** across **3 physical M2 nodes (`node2`, `node3`, `node4`)**.
4. **Zero-Swap Verification:** `sysctl vm.swapusage` recorded `0 B` delta (`swap_after - swap_before == 0`) on every node across all runs; peak benchmark footprint was `33.8–34.1 MiB`.

---

## 2. Single-Expert Random Access (`QD=1`, 256 Reads, NAND-Cold vs. Warm UBC)

*Values shown are `node2` (`node3` and `node4` agree within `±3%`; full per-node numbers in [phase_d_physical_benchmarks.csv](file:///Users/andreborchert/Downloads/TinyTitan_Datacenter/docs/research/ttwd/data/phase_d_physical_benchmarks.csv)):*

| Configuration | Read Amp (Phys/Logical) | $T_{\text{SSD}}$ (`ms`) | $T_{\text{recon}}$ (`ms`) | $T_{\text{compute}}$ (`ms` wall / GPU HW) | $T_{\text{total}}$ Mean (`ms`) | P50 / P95 / P99 (`ms`) | Effective SSD (`GiB/s`) | CPU Util |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Single_RawQ4_FNOCACHE` (Baseline)** | `1.007×` | **`0.613`** | `0.000` | `0.293` (`0.031` HW) | **`0.906`** | **`0.895 / 1.057 / 1.128`** | `1.057` | `28.1%` |
| `Single_RawQ4_MetalIO` (`MTLIOCommandQueue`) | `1.007×` | `0.689` | `0.000` | `0.239` (`0.035` HW) | **`0.928`** | `0.929 / 1.031 / 1.151` | `0.940` | `32.0%` |
| `Single_ZSTD_L3_16K_FNOCACHE` | `0.913×` (`-9.4%`) | `0.542` | `+0.528` | `0.236` (`0.035` HW) | **`1.306`** (`+44.1%`) | `1.315 / 1.518 / 1.566` | `1.085` | `56.4%` |
| `Single_TTWD_rANS8_16K_FNOCACHE` | `0.901×` (`-10.7%`) | `0.471` | `+1.393` | `0.304` (`0.036` HW) | **`2.169`** (`+139.4%`) | `1.914 / 2.740 / 2.769` | `1.230` | `77.4%` |
| `Single_TTWD_rANS8_4K_FNOCACHE` | `0.892×` (`-11.5%`) | `0.534` | `+1.392` | `0.317` (`0.036` HW) | **`2.244`** (`+147.7%`) | `2.198 / 2.724 / 2.780` | `1.074` | `75.1%` |
| `Single_RawQ4_WarmPageCache` | `1.007×` | `0.037` | `0.000` | `0.233` (`0.035` HW) | **`0.271`** | `0.270 / 0.292 / 0.339` | `17.42` (RAM) | `81.5%` |

### Critical Physical Storage Insight: 4 KiB vs. 16 KiB Alignment on Apple Silicon

Notice comparing `Single_TTWD_rANS8_16K_FNOCACHE` (`0.471 ms` SSD) vs. `Single_TTWD_rANS8_4K_FNOCACHE` (`0.534 ms` SSD — **slower despite reading 1% fewer bytes!**):
- macOS on Apple Silicon uses **16 KiB VM pages**, and Apple's ANS2 NVMe controller executes unaligned 4 KiB `F_NOCACHE` tail transfers through a slower bounce/read-modify path (`1.074 GiB/s` vs `1.230 GiB/s`).
- Thus **16 KiB physical record alignment is mandatory** for fast `F_NOCACHE` DMA on M2, and at 16 KiB alignment, a `10.7%` byte reduction saves only **`0.071 ms`** (ZSTD-L3) to **`0.141 ms`** (TTWD-rANS8) of single-expert SSD time—whereas CPU decompression + stream re-interleaving into the Metal buffer costs **`0.528 ms`** (ZSTD-L3) to **`1.393 ms`** (TTWD-rANS8), losing **`+0.40 ms` to `+1.26 ms` net per expert**!

---

## 3. Interleaved 4-Worker Concurrent Batch (`QD=4`) & Overlapped GPU+SSD MoE Layer (`node2`–`node4`)

### 3.1 Non-Overlapped 4-Miss Concurrent Batch (`T_total = T_SSD + T_recon + T_sync + T_compute`)

| Node / Rank | Variant (`3 × 80` Interleaved Batches) | Phys SSD Read | $T_{\text{SSD}}$ (`ms`) | $T_{\text{recon}}$ (`ms`) | $T_{\text{compute}}$ (`ms`) | $T_{\text{total}}$ Mean (`ms`) | P50 / P99 (`ms`) | SSD (`GiB/s`) | CPU Util |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`node2` (R1)** | **Raw Q4 (`F_NOCACHE`)** | `668.5 MB` | `1.624` | `0.000` | `0.320` | **`1.965`** | **`2.12 / 3.54`** | **`1.597`** | `21.2%` |
| `node2` (R1) | ZSTD-L3 Sep (`16K`) | `605.5 MB` (`-9.4%`) | `1.609` | `+0.614` | `0.484` | **`2.708`** (`+37.8%`) | `2.71 / 3.27` | `1.460` | `101.8%` |
| `node2` (R1) | TTWD-rANS8 (`16K`) | `596.8 MB` (`-10.7%`) | `1.229` | `+1.697` | `0.476` | **`3.402`** (`+73.1%`) | `3.54 / 4.09` | `1.884` | `195.0%` |
| **`node3` (R2)** | **Raw Q4 (`F_NOCACHE`)** | `668.5 MB` | `1.653` | `0.000` | `0.320` | **`1.994`** | **`2.14 / 3.68`** | **`1.569`** | `21.7%` |
| `node3` (R2) | ZSTD-L3 Sep (`16K`) | `605.5 MB` (`-9.4%`) | `1.612` | `+0.602` | `0.482` | **`2.697`** (`+35.3%`) | `2.70 / 3.39` | `1.458` | `102.3%` |
| `node3` (R2) | TTWD-rANS8 (`16K`) | `594.8 MB` (`-11.0%`) | `1.218` | `+1.692` | `0.468` | **`3.379`** (`+69.5%`) | `3.53 / 4.26` | `1.895` | `194.8%` |
| **`node4` (R3)** | **Raw Q4 (`F_NOCACHE`)** | `668.5 MB` | `1.646` | `0.000` | `0.317` | **`1.984`** | **`2.16 / 3.40`** | **`1.576`** | `21.5%` |
| `node4` (R3) | ZSTD-L3 Sep (`16K`) | `605.5 MB` (`-9.4%`) | `1.614` | `+0.612` | `0.484` | **`2.710`** (`+36.6%`) | `2.71 / 3.88` | `1.456` | `101.6%` |
| `node4` (R3) | TTWD-rANS8 (`16K`) | `593.9 MB` (`-11.2%`) | `1.209` | `+1.688` | `0.471` | **`3.368`** (`+69.8%`) | `3.51 / 4.13` | `1.906` | `194.2%` |

### 3.2 Production Overlapped Mixed MoE Schedule (`7` Resident Hits on GPU $\parallel$ `3` Async NVMe Misses + Reconstruct)

*Time hidden behind resident-expert Metal GPU execution is NOT double-counted; $T_{\text{exposed}}$ measures only the post-GPU wait stall:*

| Node / Rank | Variant (`3 × 80` Interleaved Layers) | Exposed Stall After Resident GPU (`ms`) | Total Compute Dispatch + Spin (`ms`) | GPU Hardware (`ms`) | **Total Layer Wall (`ms`)** | P50 / P99 (`ms`) | Scratch + Dict RAM |
|---|---|---:|---:|---:|---:|---:|---:|
| **`node2` (R1)** | **Raw Q4 Overlapped** | **`0.958`** | `0.647` | `0.234` | **`1.608`** | **`1.65 / 3.12`** | `0 B` |
| `node2` (R1) | ZSTD-L3 Overlapped | `1.464` | `0.662` | `0.247` | **`2.129` (`+32.4%`)** | `2.09 / 3.43` | `6.35 MiB` |
| `node2` (R1) | TTWD-rANS8 Overlapped | `2.283` | `0.793` | `0.247` | **`3.079` (`+91.5%`)** | `3.29 / 4.05` | `6.38 MiB` |
| **`node3` (R2)** | **Raw Q4 Overlapped** | **`0.971`** | `0.643` | `0.235` | **`1.617`** | **`1.66 / 3.10`** | `0 B` |
| `node3` (R2) | ZSTD-L3 Overlapped | `1.458` | `0.659` | `0.248` | **`2.120` (`+31.1%`)** | `2.09 / 3.12` | `6.35 MiB` |
| `node3` (R2) | TTWD-rANS8 Overlapped | `2.275` | `0.789` | `0.247` | **`3.067` (`+89.7%`)** | `3.28 / 3.84` | `6.38 MiB` |
| **`node4` (R3)** | **Raw Q4 Overlapped** | **`0.969`** | `0.635` | `0.236` | **`1.607`** | **`1.64 / 3.03`** | `0 B` |
| `node4` (R3) | ZSTD-L3 Overlapped | `1.465` | `0.655` | `0.249` | **`2.123` (`+32.1%`)** | `2.08 / 3.42` | `6.35 MiB` |
| `node4` (R3) | TTWD-rANS8 Overlapped | `2.285` | `0.785` | `0.248` | **`3.073` (`+91.2%`)** | `3.28 / 4.19` | `6.38 MiB` |

### Why Reconstruction Hurts Even More on Unified Memory Apple Silicon

1. **Unified Memory Bandwidth Contention:** Notice in Section 3.1 that GPU hardware time (`t_gpu_hardware_ms`) rises from `0.095 ms` to `0.116 ms` (`+22%`) and host compute wall rises from `0.320 ms` to `0.484 ms` after 4-core CPU reconstruction. Decompressing + transposing `4 × 816 KiB` writes `~6.5 MiB` through the M2's shared `100 GB/s` LPDDR5 memory controller and pollutes the shared System Level Cache (SLC), directly competing with Metal GPU command encoding, `gpuEvent` spin-polling, and TB4Net BPF packet handling.
2. **Direct DMA vs. Two-Copy Staging:** Baseline `Raw Q4` streams via NVMe DMA **directly into `expertSlab.contents()`** with zero CPU copies (`21%` CPU). Any compressed SSD format must DMA into `comp_scratch`, decompress into stream buffers, and scatter-interleave `36 B` tiles into `expertSlab`—turning a zero-CPU DMA transfer into `2–3` full memory passes per missed expert.
