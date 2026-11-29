# TTDD Plan V3 — Lossless SSDAI Reshaping Analysis & Benchmarks (2026-11-29)

## Status

Supplements [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md) with empirical evaluation of **post-SSDAI lossless model reshaping** (zero retraining, zero re-quantization, zero quality loss) for the confirmed Qwen 3.8 Flash Next SSDAI delivery format (`4-bit` group-64 routed experts, `16-bit` FP16 n-gram table, `8-bit` group-64 all other quantized matrices, `BF16` norms/convs).

All hardware numbers below were measured directly on `node1` (`Mac14,3`, Apple M2, 8 GB RAM, `APPLE SSD AP0256Z`, macOS 27.2.1, Swift 6.4.2) and simulated across all three captured Qwen 3.8 routing traces in **TT**.

The V3 architecture and 10+ tok/s target remain proposals to validate, not implemented or achieved engine results.

---

## Core Discovery: 4-Way Group-64 Megatron-Sliced Experts (`192 / 192 / 128 / 128`)

### Why V1/V2 Whole-Expert Ownership Was Suboptimal

V1 and V2 kept each routed expert whole (`640` intermediate channels = `2,768,896 B`) on one node, assuming splitting experts would multiply communication and break the SSD boundary. For Qwen 3.8's SwiGLU experts, **both assumptions are false**:

$$E_e(x) = W_{\text{down}} \cdot \big(\operatorname{SiLU}(W_{\text{gate}} x) \odot (W_{\text{up}} x)\big)$$

Because $\operatorname{SiLU}(\cdot) \odot (\cdot)$ is strictly element-wise, splitting the intermediate width `640` across all 4 nodes (column-parallel `gate_proj` and `up_proj`, row-parallel `down_proj`) requires **zero intermediate communication** and collapses the entire MoE output + shared expert into **one single `10 KiB` FP32 all-reduce** per layer.

### Exact Group-64 Alignment (Bit-Identical Weights, Zero Re-Quantization)

- `gate_proj [640, 2560]` and `up_proj [640, 2560]` have input width `K = 2560` (`40 × 64` groups); slicing rows preserves group-64 boundaries for any split.
- `down_proj [2560, 640]` has input width `K = 640` (`10 × 64` groups). An even `160 × 4` split would bisect group 2 and group 7 (requiring re-quantization).
- Splitting the 10 groups as **`3, 3, 2, 2` (`192, 192, 128, 128` channels)** — rotated across ranks by `rot = (layer + expert) % 4` so ranks `rot` and `(rot + 1) % 4` receive `192` channels while the other two receive `128` channels — cuts **strictly on existing group-64 boundaries**:
  - **Zero re-quantization:** every packed 4-bit weight, BF16 scale, and BF16 bias is copied **bit-for-bit unchanged** from the verified SSDAI source.
  - **Exact 1/4 storage balance:** every node stores `15.84 GiB` of routed expert slices (`41.48 GiB` total package disk — eliminating V2 Phase B's `57.3–89.0 GiB` buddy/full disk replication).
  - **Clean 16 KiB-aligned SSD records:**
    - `128`-channel shard (`gate_r + up_r + down_r`): `552,960 B` → **16 KiB-aligned `557,056 B` (`544 KiB`)**
    - `192`-channel shard (`gate_r + up_r + down_r`): `829,440 B` → **16 KiB-aligned `835,584 B` (`816 KiB`)**
- **Shared expert (`640 × 2560`, 8-bit):** Splits identically (`192/192/128/128`, rotated by `layer % 4`), applies the replicated scalar `sigmoid(shared_gate)` locally, and fuses directly into the same `10 KiB` MoE all-reduce.
- **Numerical semantics:** Every node accumulates its local `k = 0..9` routed partials in fixed top-k order, adds its local gated shared partial, and participates in fixed rank-order (`0, 1, 2, 3`) FP32 all-reduce. This is bit-reproducible across identical distributed runs and uses the exact same cross-rank FP32 inner-product reassociation already qualified for sharded GDN `out_proj` and QSA `o_proj`.

---

## Live Empirical Measurements (`node1` M2)

### 1. Cold `F_NOCACHE` NVMe Read Performance for Sliced Records (`APPLE SSD AP0256Z`)

Measured on `node1` using a 4 GiB non-compressible test file written with `F_NOCACHE` (bypassing UBC) and settled 2 s before reading 300 disjoint records per arm (`150` for whole `2,704 KiB`):

| Record Size | 1 Reader | 2 Readers | **4 Readers** | Single-Miss Latency (`p50` / `p95`) |
| --- | ---: | ---: | ---: | ---: |
| **128 ch (`544 KiB`)** | 0.892 GiB/s (`0.581 ms`) | 1.465 GiB/s (`0.354 ms`) | **1.624 GiB/s (`0.320 ms` interval)** | **0.550 ms / 0.773 ms** |
| **192 ch (`816 KiB`)** | 1.047 GiB/s (`0.743 ms`) | 1.489 GiB/s (`0.523 ms`) | **1.621 GiB/s (`0.480 ms` interval)** | **0.734 ms / 0.840 ms** |
| Whole 640 ch (`2,704 KiB`) | 1.404 GiB/s (`1.836 ms`) | 1.620 GiB/s (`1.592 ms`) | **1.639 GiB/s (`1.573 ms` interval)** | **1.827 ms / 1.911 ms** |

- At queue depth 4, `544–816 KiB` sliced records achieve **98.9% of full NVMe throughput (`1.621 vs 1.639 GiB/s`)**.
- On single-miss layers (where whole-expert ownership leaves 3 SSDs completely idle), reading `816 KiB` across all 4 SSDs in parallel is **2.49× faster** (`0.734 ms` vs `1.827 ms`).

### 2. Real Qwen 3.8 Trace Simulation — Straggler Penalty Reduced from `2.05×` to `1.10×`

Simulated with synchronized global LRU across all 4 nodes (all nodes hold `1/4` of the exact same cached experts) across all three real Qwen 3.8 routing traces (steady-state after token 32):

| Trace | Global Cache Slots (GiB/node) | SS Hit Rate | Avg Misses/tok | Ideal Avg MiB/tok | **Straggler Max MiB/tok** | Straggler Ratio | **Est. Exposed SSD (@ 1.62 GiB/s)** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `20261011` (413 tok) | 1,920 (1.24 GiB) | 62.10% | 181.9 | 120.8 | **133.2** | **1.102×** | **~80.3 ms** |
| `20261011` (413 tok) | 2,240 (1.44 GiB) | 65.35% | 166.3 | 110.4 | **122.1** | **1.106×** | **~73.6 ms** |
| `v520-20261015` (521 tok) | 1,920 (1.24 GiB) | 63.44% | 175.5 | 116.5 | **128.5** | **1.103×** | **~77.5 ms** |
| `v520-20261015` (521 tok) | 2,240 (1.44 GiB) | 66.40% | 161.3 | 107.1 | **118.5** | **1.106×** | **~71.4 ms** |
| `v520-20261016-prompt2` (416 tok) | 1,920 (1.24 GiB) | 61.93% | 182.7 | 121.4 | **133.7** | **1.102×** | **~80.6 ms** |
| `v520-20261016-prompt2` (416 tok) | 2,240 (1.44 GiB) | 65.25% | 166.8 | 110.8 | **122.4** | **1.105×** | **~73.8 ms** |

Compare against V2 Phase A whole-expert ownership on `v520-20261015` at 1.24 GiB/node (`239.4 MiB/tok` straggler = `2.05×`, **`135.8 ms`** exposed SSD): 4-way slicing cuts straggler SSD traffic nearly in half (**−58 ms/token**) with **zero extra disk** and **zero extra RAM**.

### 3. Live M2 Metal Q4 GEMV for Sliced Experts (`node1`)

| Dispatch Pattern | Shape | µs / op | GiB/s | Calls/tok | **ms / tok** |
| --- | --- | ---: | ---: | ---: | ---: |
| Naive separate `Sliced192` (`gate+up` + `down`) | `384×2560`, `2560×192` | 13.2 + 11.9 | 39.1 / 21.6 | 240 each | 6.02 ms |
| Naive separate `Sliced128` (`gate+up` + `down`) | `256×2560`, `2560×128` | 10.3 + 11.0 | 33.4 / 15.6 | 240 each | 5.11 ms |
| *Naive separate subtotal (low GPU occupancy — rejected)* | | | | | *11.13 ms* |
| **Mandatory Fused 10-Expert-in-One-Grid `gate+up`** | **`3200×2560`** | **60.5** | **70.94** | **48** | **2.90 ms** |
| **Fused 10-Expert `down` + weighted sum (projected)** | **`2560×1600`** | **~35** | **~65** | **48** | **~1.70 ms** |
| **Fused 10-Expert Routed GPU Subtotal** | | | | | **~4.60 ms** |

- Naive per-slice dispatches under-occupy the M2 GPU (`11.13 ms/tok`), whereas fusing all 10 active local slices into one Metal grid recovers **`70.94 GiB/s`** and drops routed GPU time from `8.54 ms` (whole-expert straggler) down to **`~4.6 ms/tok`** (**−3.9 ms/tok**).

---

## Other Reshaping Transformations Evaluated

| Transformation | Quality Impact | Retraining? | Verdict & Rationale |
| --- | --- | --- | --- |
| **1. 4-Way Group-64 Sliced Routed + Shared Experts (`192/192/128/128`)** | **Zero** (bit-identical weights) | None | **ADOPTED IN V3:** −58 ms SSD, −3.9 ms GPU, −1.8 ms comm, 41.5 GiB disk, uniform 10 KiB all-reduce |
| **2. Metal-Native Weight Packing & Constant Folding** (row-interleaved `gate`+`up` for register SwiGLU, inline `weight+scale+bias` per 64-group tile, pre-folding `1/HC`, `1/√DV`, `exp(A_log)`) | **Zero** (exact) | None | **ADOPTED IN V3:** ~3–5 ms/tok free GPU efficiency gain and simpler buffer binding |
| **3. On-Disk Co-Activation Ordering** (placing hot/co-activated expert slices adjacent in NVMe files) | **Zero** | None | **Optional polish (Task 7):** minor FTL/locality benefit (~2–4 ms) |
| **4. Re-quantizing `down_proj` to group-32 for `160×4` symmetry** | Near-zero (finer groups) | None | **REJECTED:** +5.5% scale/bias overhead and re-quantization complexity for only 1.10× → 1.00× |
| **5. Sharding or Fusing HC `input_mix` (`644 MiB`, `8.87 ms`)** | Not fusible across `SiLU` | N/A | **REJECTED:** sharding adds 192 ring collectives (~28 ms > 6.6 ms saved); replication remains optimal |
| **6. Lossy structural reshaping** (pruning experts, lowering top-10 → top-6, SVD rank reduction of dense/HC matrices) | **Degrades quality** | Required | **REJECTED:** violates zero-quality-loss contract |

---

## V3 End-to-End Empirical Decode Timing Ledger (4× Mac mini M2 8 GB)

| Configuration (Confirmed SSDAI: 4-bit experts, 16-bit PLE, 8-bit rest) | Loaded GPU | Loaded TB Ring | Exposed SSD | **Total ms/tok** | **Projected tok/s** |
| --- | ---: | ---: | ---: | ---: | ---: |
| V1 Plan (`AUD-011` 84 dense + 110 KiB UNI + Whole Experts) | ~37 ms | 36.9 ms | 135.8 ms *(228.6 @ V1 SSD)* | ~210 ms *(303)* | ~4.8 *(3.3)* |
| V2 Phase A (48 dense BI + 30 KiB Compact BI + Whole Experts, 1.24 GiB) | ~37 ms | 18.6 ms | 135.8 ms | ~191 ms | ~5.2 |
| V2 Phase B (+ On-Disk Buddy/Full Replication, 57–89 GiB disk) | ~35 ms | 18.6 ms | ~63–70 ms | ~117–124 ms | ~8.1–8.5 |
| **V3 Phase A (4-Way Sliced Experts, 1.44 GiB global LRU, 41.5 GiB disk, NO prefetch/MTP)** | **~32 ms** | **16.8 ms** | **~71–74 ms** | **~120–123 ms** | **~8.1–8.3** |
| **V3 Phase B (+ Modest Predictive Prefetch ~35% hidden, OR MTP-2/3)** | **~32 ms** | **16.8 ms** | **~25–47 ms** | **~74–96 ms** | **10.4–13.5+** |
| **V3 Compute + Network Ceiling (100% cache hit / 0 ms exposed SSD)** | **~32 ms** | **16.8 ms** | **0.0 ms** | **~48.8 ms** | **~20.5** |
