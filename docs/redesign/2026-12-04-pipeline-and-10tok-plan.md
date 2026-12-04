# Plan V4 — Breaking the 10+ and 20–25+ Decode tok/s Wall on 4× Mac mini M2 8 GB (2026-12-04)

## 1. Why 4-Way Tensor Parallelism + Q4 Cannot Reach 10+ tok/s on 8 GB Nodes

Measured decode-only breakdown of the deployed pipelined-L2 release `e0782185` (**3.440 tok/s** = **290.7 ms/tok**, 2,880 slots, 4,583 MiB/node, `0 B` swap, exact 64-token output):

| Component | ms/tok | Share | Floor / Limit |
| --- | ---: | ---: | --- |
| `experts.load` (NVMe, 72.9% hits, 89 MB/node/tok) | **74.2 ms** | 25.5% | ~59 ms at 1.5 GB/s cold SSD |
| L2 Ring (96 collectives/token in situ) | **~76.0 ms** | 26.1% | ~42 ms wire + ~34 ms scheduling |
| `gdn.fused` (36 layers) | **38.3 ms** | 13.2% | 36 synchronous CBs |
| `qsa.score_select_attn_out` (12 layers) | **33.0 ms** | 11.4% | 12 synchronous CBs |
| `hc.write_read_router` (48 layers) | **27.0 ms** | 9.3% | 48 synchronous CBs |
| `moe.routed_overlapped` (48 layers) | **26.1 ms** | 9.0% | 48 synchronous CBs |
| `qsa.hc_qkv_kv8` (12 layers) | **10.5 ms** | 3.6% | 12 synchronous CBs |
| Other / host | **~5.6 ms** | 1.9% | — |

**Hard ceiling of 4-way TP + Q4 on 8 GB nodes:** `experts.load (74.2 ms) + 96 L2 Rings (76.0 ms) = 150.2 ms/tok` (**6.6 tok/s absolute ceiling** even with 0 ms GPU and 0 ms host).

Additional 2026-12-04 micro-experiments confirmed this ceiling:
- **2-pass parallel QSA (`ttdd-qsa2pass`):** `5.663 tok/s`, passed 5/5 gate, but diverged at token 1 (`12` vs `6`), inflating cache hits (`86.3%` vs `72.9%`). Reverted.
- **Register-cached single-pass QSA (`ttdd-qsareg`):** Exact 64-token parity, `3.469 tok/s` (+0.036 tok/s). Reverted.
- **Cross-layer `PredictivePrefetcher` (`TTDD_PREFETCH_MAX=4`):** Exact 64-token parity, `3.374 tok/s` (−0.066 tok/s due to NVMe contention). Reverted.

## 2. Plan V4 Architecture: 4-Stage Pipeline Parallelism + Optional Q2/Q3 Experts

To cross **10+ tok/s** and **20–25+ tok/s** on the existing **4× Mac mini M2 8 GB** cluster over **TB4Net L2**, TTDD must eliminate the two structural walls (`76 ms` L2 ring + `74 ms` NVMe):

### Stage 1: 4-Stage Pipeline Parallelism (12 Layers / Node, Exact Q4)
- **Partitioning:** `node1` owns Layers 0–11, `node2` owns Layers 12–23, `node3` owns Layers 24–35, `node4` owns Layers 36–47.
- **Network (TB4Net L2):** Drops from **96 AllReduces/token (`76 ms`)** to **4 point-to-point 20 KiB residual hops/token (`~0.8 ms`)** — a **95× reduction** in network latency.
- **Metal CBs:** Eliminates the cross-node barrier between Attention and MoE, allowing Attention + HCWrite + Router to fuse into 1 CB per layer (cutting CB syncs/token by 2×–4×).
- **Disk & RAM:** Each node stores 12 whole layers (~41.5 GiB/node, identical disk footprint) and caches ~720 whole experts across 12 layers (60 experts/layer, identical per-layer hit rate).
- **Projected Throughput (Exact Q4):**
  - Single-stream: **~5.0–5.5 tok/s** (`~185–200 ms/tok`).
  - 4-stream pipelined (all 4 M2 GPUs active simultaneously): **~16–20 tok/s aggregate**.

### Stage 2: 4-Stage Pipeline Parallelism + Q2/Q3 MoE Experts (Single-Stream 10+ tok/s)
- **Quantization:** Pack routed MoE experts at 2.5-bit / Q2–Q3 (~1.37 MB/expert instead of 2.2 MB), keeping dense Attention/GDN/QSA/HC/PLE at Q8/FP16.
- **Cache & NVMe:** ~1,150 whole experts fit per node under the 5,120 MiB cap, lifting cache hit rate from **72.9% → ~90%** and cutting NVMe from **74 ms → ~18–25 ms/tok**.
- **Projected Throughput:**
  - Single-stream: **~10–14 tok/s** (`~70–95 ms/tok`).
  - 4-stream pipelined: **~25–35+ tok/s aggregate**.
