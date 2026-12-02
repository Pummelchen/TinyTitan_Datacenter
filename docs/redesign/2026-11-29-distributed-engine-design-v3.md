# TTDD Distributed Qwen 3.8 Engine — Proposed Architecture (V3)

## Status

**Version 3 (2026-11-29).** Supersedes V2 ([2026-11-29-distributed-engine-design-v2.md](2026-11-29-distributed-engine-design-v2.md)) and V1 ([2026-11-28-distributed-engine-design.md](2026-11-28-distributed-engine-design.md)) by incorporating **lossless 4-way group-64 tensor-sliced experts** and **Metal-native weight packing**, validated empirically in [2026-11-29-plan-v3-reshaping-benchmarks.md](2026-11-29-plan-v3-reshaping-benchmarks.md) and [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md).

This is the architectural specification, not proof of a qualified engine. **TT** means single-Mac TinyTitan; **TTDD** means TinyTitan Datacenter. The repository contains `Core`, `Package`, `Transport`, `TB4NetC`, `TB4Net`, `MetalBackend`, `Packer`, `Runtime`, and the `ttdd` CLI. All four base packages and BF16 overlays are deployed and source-hash verified (`41.7092–41.7094 GiB/node` base). A physical 48-layer TB4Net runner exists, but its prompt regression diverges from the frozen TT second token. Real layer/32K parity, zero swap, and sustained ≥10 tok/s remain open. Read [the current status](2026-12-02-current-status.md) for later implementation and A/B evidence.

The M2-3 semantic corrections cover per-head QSA package placement, weighted norm/RoPE, affine KV8, raw-key indexer scoring and exact sparse selection, and complete decode-time PLE composition as independently tested primitives. They do not establish unsharded 32K or distributed model parity. The deployed packages have completed physical startup and execution, but numerical correctness remains separately gated.

**Transport override (2026-12-01):** production collectives use TB4Net's lossless Thunderbolt UDP/FEC/ARQ transport through the adapter specified in [2026-12-01-tb4net-import-design.md](2026-12-01-tb4net-import-design.md). The original TCP transport is removed and is not a fallback. The 32-byte frame contract, two-hop collective semantics, and fail-closed Thunderbolt validation remain authoritative.

---

## Summary of V2 → V3 Changes

1. **4-Way Group-64 Megatron-Sliced Routed & Shared Experts (`192/192/128/128` rotated):** Replaces whole-expert ownership and V2's 57–89 GiB buddy/full on-disk replication with **exact, bit-identical group-64 intermediate-dimension slicing** across all 4 nodes. Every node stores `1/4` of every routed and shared expert (`544 KiB` or `816 KiB` 16 KiB-aligned SSD records, total disk stays at **`41.48 GiB/node`**).
2. **Straggler Penalty Slashed `2.05× → 1.10×` Without Disk Duplication:** All 4 NVMe drives read every cache miss in parallel at **`1.62 GiB/s` (4R)**, cutting real-trace exposed SSD time from `135.8 ms` (V2 Phase A) to **`~71–74 ms`** (`~8.1–8.3 tok/s` demand-only LRU before any prefetch or MTP).
3. **Uniform `10 KiB` Bidirectional 2-Hop Ring Protocol:** Eliminates V2's sparse-slot expert exchange and rotating-reducer machinery completely. Every layer executes exactly **two identical `10 KiB` FP32 bidirectional 2-hop ring all-reduces** (one for GDN/QSA block output, one for fused routed+shared MoE block output), dropping loaded full-token communication to **`~16.8 ms`** (`96 × 10 KiB` + embed/PLE/argmax).
4. **Mandatory Fused 10-Expert Metal Q4 GEMV + Metal-Native Packing:** Evaluates all 10 active local slices in a single Metal grid (`70.94 GiB/s`, `~4.6 ms/tok` vs `8.54 ms` straggler in V2) with row-interleaved `gate`+`up` and inline group-64 `weight+scale+bias` tiles (zero re-quantization, zero quality loss).
5. **Simpler Two-Phase Path to 10+ tok/s:** Zero-SSD compute + network ceiling improves to **`~48.8 ms/token` (~20.5 tok/s)**, leaving **`~51.2 ms/token`** for exposed SSD. Phase A already reaches `~8.1–8.3 tok/s` demand-only; Phase B bridges the remaining `~22 ms` gap with modest (~35%) cross-layer predictive SSD prefetch and/or Qwen 3.8 MTP-2/3 speculative decoding.

---

## Confirmed SSDAI Source Input Contract

The delivered verified SSDAI source install has this exact precision layout (`conversion.json`: `bits: 4, rest_bf16: false, rest_8bit: true`):

- **Routed experts (`switch_mlp.*`):** 4-bit affine group-64 (`512` experts/layer × `48` layers, `640` intermediate channels, `2,768,896 B` whole).
- **PLE n-gram table (`ngram_table.bin`):** original 16-bit FP16 (`16` prime-sized heads, `320,001,446 × 160` = `95.368 GiB`).
- **All other quantized matrices (`embed_tokens`, `lm_head`, GDN, QSA, HC mixers, PLE projections, indexer, router, shared expert):** 8-bit affine group-64.
- **Norms, conv1d, `A_log`, `dt_bias`:** BF16 (`linear_attn.norm.weight` verified `BF16 [128]` per V-head).
- **MTP draft head (`mtp.*`):** Absent from the verified base SSDAI and existing Phase A packages. A separate `models/qwen3.8-flash-next_mtp/mtp.safetensors` artifact now supplies 31 BF16 MTP tensors with recorded hashes. A converter must produce a new verified MTP-bearing SSDAI clone before repacking; execution and `phaseB2Ready` remain disabled.

The TTDD packer consumes this verified SSDAI install directly with **zero re-quantization** in the baseline path.

---

## Four Balanced Node Packages (`41.48 GiB/node`)

All node-side packages live strictly under:

```text
~/Downloads/TTDD/models/qwen38-flash-next-hybrid/<node-id>/
```

| Component | V3 Partitioning & Reshaping Rule | Per-Node Disk | Resident RAM |
| --- | --- | ---: | ---: |
| Routed experts (4-bit) | **4-way group-64 slices** of ALL 512 experts/layer (`192/192/128/128` rotated by `(l+e)%4`), row-interleaved `gate`+`up`, inline group-64 tiles, 16 KiB-aligned (`544` / `816 KiB`) | **15.84 GiB** | Streamed (`1.31–1.51 GiB` cache = 2,035–2,345 global experts) |
| PLE FP16 n-gram table | 4 of 16 prime-sized heads per node | **23.84 GiB** | Streamed (`4` rows = `1,280 B/tok`) |
| `embed_tokens` (8-bit) | Vocabulary-sharded `/4` on SSD, read on demand (`2.72 KiB/tok`) | **0.16 GiB** | **0 MiB** (streamed) |
| Sharded GDN, QSA, Shared Experts, `lm_head` (8-bit) | Head/column/row sharded `/4` (QSA KV pairwise `/2`; shared experts 4-way sliced `192/192/128/128` rotated by `l%4`) | **0.89 GiB** | **0.888 GiB** |
| Replicated HC mixers, routers, PLE proj, QSA indexers (8-bit) | Replicated on all 4 nodes; preserve source constants bit-for-bit and apply `1/HC`, `1/√DV`, `exp(A_log)` in kernels | **0.75 GiB** | **0.749 GiB** |
| **Total per node** | **Symmetric across all 4 nodes (zero buddy duplication needed)** | **41.48 GiB** | **1.637 GiB fixed weights** |

---

## Operator Partitioning & Schedule

### 1. GDN (36 Layers) & QSA (12 Layers)

- **GDN:** Each node owns 4 K-heads and 12 complete V-heads (`48 / 4 = 12`), updates local `conv1d` tail and `[12, 128, 128]` FP32 delta state, computes **local per-head `[128]` RMSNorm** (zero GDN scalar collective; V1 `AUD-011` remains reverted), applies `sigmoid(z)`, and runs row-parallel `out_proj [2560, 1536]`.
- **QSA:** Each node owns 6 complete adjacent query+gate heads (`24 / 4 = 6`; 512 physical `q_proj` rows per head), pairwise KV0 (ranks 0,1) or KV1 (ranks 2,3), and a replicated 4-head indexer with **finalized-block raw key eviction** (drops raw keys once each 4-token block is pooled, saving `96 MiB/node`). Main Q/K use stored weighted per-head RMSNorm followed by 64-of-256 NeoX half RoPE (`theta = 10,000,000`); output gating applies the preserved per-head sigmoid gate. Main KV8 is affine unsigned group-64 with FP16 scale+bias. The indexer instead pools its raw 128-D keys, applies stored norms and full RoPE, sums four per-head `relu(dot)` scores without `1/sqrt(D)`, and selects by descending score/lower block index with a forced ragged tail and exact `budget + 3` width.
- **Block-output collective:** **One `10 KiB` FP32 bidirectional 2-hop ring all-reduce** (fixed rank `0, 1, 2, 3` order), followed by local `attn_hc` write and replicated `mlp_hc` read.

### 2. Routed & Shared MoE (48 Layers) — V3 4-Way Sliced Execution

1. Every node evaluates the identical replicated router (`mlp.gate [512, 2560]`, FP32 logits + ascending-ID tie-break) to produce the identical top-10 expert IDs and normalized weights.
2. Every node consults its **identical synchronized global cache table** (`~2,035–2,345` global experts). Hits are already in local Metal slots on all 4 nodes simultaneously.
3. For any cache misses in the top-10 set, **all 4 nodes issue parallel `F_NOCACHE` preads (up to 4 concurrent readers)** for their local `544 KiB` or `816 KiB` slices into reusable 16 KiB-aligned shared Metal buffers while **overlapping Metal GPU execution of cached hits** on the GPU command queue.
4. **Fused 10-Expert Metal Q4 GEMV:** Executes local slices (`192` or `128` channels) in batched/fused Metal grids (`gate+up` interleaved → register SwiGLU → `down` weighted by `score_k`), summing in fixed top-k order `0..9`.
5. **Fused Shared Expert:** Each node evaluates its local `192`/`128`-channel slice of the 8-bit shared expert, multiplies by the replicated scalar `sigmoid(shared_gate)`, and adds it to the local 2560-wide FP32 MoE partial.
6. **MoE-output collective:** **One `10 KiB` FP32 bidirectional 2-hop ring all-reduce** (identical primitive to dense block output, fixed rank `0, 1, 2, 3` order), followed by local `mlp_hc` write.

### 3. PLE, Embedding, LM Head, and Sampling

- **Embedding:** Owning rank reads 1 row (`2.72 KiB`) from SSD and broadcasts `10 KiB` via bidirectional 2-hop ring.
- **PLE (Layer 1):** Each node reads its 4 local FP16 rows (`1,280 B`) from SSD, all-gathers all 16 rows (`5,120 B`) via bidirectional 2-hop ring, and flattens them to 2,560 values for replicated key/value projections. Grouped key and wide-state norms feed a per-stream signed-sqrt sigmoid gate from the full-width dot. The block adds the unnormalized gated value and, separately, SiLU of a grouped-normed gated-value convolution with four taps, dilation 3, and nine carried rows.
- **LM Head & Sampling:** Replicated final HC mixer → 8-bit `lm_head [248320, 2560]` (`[62080, 2560]` per rank, `1.76 ms`) → deterministic greedy `8 B` `(logit, token_index)` bidirectional 2-hop argmax (or separately qualified sampled decode). Raw stopping must recognize token IDs `248046` and `248044`; PLE EOS `248044` alone is not the complete stopping rule.

---

## Communication Architecture (Uniform `10 KiB` BI 2-Hop Ring)

- **Physical fabric:** TB4Net over the four direct `10.44.x.x` `/30` Thunderbolt 4 links (MTU 9000; isolated historical TCP baseline 35.2 Gb/s). Tailscale is administration/control only; no TCP/Wi-Fi/LAN/USB model-transport fallback.
- **Channel & threading discipline:** Explicitly bound TB4Net UDP channels, bounded message/queue buffers, CRC32C/FEC/selective ARQ/SHA-256, exact frame identity and cluster handshake, and dedicated high-priority POSIX/GCD I/O threads.
- **Single Core Collective — Bidirectional 2-Hop Ring All-Reduce:**
  - Hop 1 (simultaneous full-duplex): send local buffer to `next` and `prev`; receive `prev` and `next`.
  - Hop 2 (simultaneous): forward `prev` to `next`; receive opposite rank `(rank + 2) % 4` from `prev`.
  - Reduce in fixed rank order `((p0 + p1) + (p2 + p3))` (bit-reproducible across identical runs).
- **Per-token collective count:** `48` dense `10 KiB` + `48` MoE `10 KiB` + `1` embed `10 KiB` + `1` PLE `5 KiB` + `1` argmax `8 B` = **99 tiny BI 2-hop collectives** (`~16.8 ms` p50 / `~18 ms` p99 loaded under concurrent SSD + Metal).

---

## Physical Memory Budget (8 GB Mac mini M2, Zero-Swap Target)

| Allocation Class | Exact Measured / Calculated Allowance |
| --- | ---: |
| Sharded dense + sliced shared experts + `lm_head` (`embed_tokens` streamed) | **0.888 GiB** (909 MiB) |
| Replicated HC mixers (Q8), routers, PLE proj, QSA indexers | **0.749 GiB** (767 MiB) |
| 32K sequence state (KV8 pairwise + pooled-only FP16 indexer + sharded FP32 GDN + PLE conv) | **0.250 GiB** (256 MiB) |
| Network frames, Metal scratch, 4R SSD staging buffers, tokenizer | **0.400 GiB** (410 MiB) |
| **Fixed floor before expert cache** | **2.287 GiB** |
| **Synchronized global expert slice cache (remainder)** | **1.31–1.51 GiB/node** (**~2,035–2,345 global experts!**) |
| **Total TTDD Physical Footprint Limit** | **≤ 3.60–3.80 GiB (zero sustained swap)** |

- **SSD Reader Concurrency:** Up to **4 concurrent `F_NOCACHE` pread workers** per node into reusable 16 KiB-aligned Metal staging buffers (`1.62 GiB/s` = `0.32–0.48 ms` completion interval per slice).

---

## Two-Phase Path to 10+ tok/s

Compute (`~32 ms`) + Uniform Ring Comm (`~16.8 ms`) = **`~48.8 ms/token` (~20.5 tok/s zero-SSD ceiling)**, leaving **`~51.2 ms/token`** for exposed SSD:

1. **V3 Phase A — Demand-Only 4-Way Sliced Runtime (Target: correct 32K, `~8.1–8.3 tok/s`):**
   - Synchronized global LRU/S3-FIFO cache (`~2,240` global experts = `1.44 GiB/node`), 4-reader parallel slice streaming (`~71–74 ms` exposed SSD), fused 10-expert Metal Q4 GEMV, uniform `10 KiB` BI 2-hop collectives. Proves full 48-layer parity, 32K prefill/decode, and zero-swap stability on `41.48 GiB/node` disk.
2. **V3 Phase B — Bridging the Final ~22 ms to ≥ 10 tok/s:**
   - **B1 — Cross-Layer Predictive SSD Prefetch:** Predict next-layer top-k misses during layer `l`'s compute/comm and prefetch their `544–816 KiB` slices on idle NVMe queues. Because all 4 nodes prefetch slices in parallel, hiding just **35% of misses** cuts exposed SSD from `~73 ms` to **`~47 ms`** → **`~96 ms/token` (`10.4 tok/s`)**; hiding 55% reaches **`~12.2 tok/s`**.
   - **B2 — Qwen 3.8 MTP Speculative Decoding (Execution Open):** The verified 1,110-tensor BF16 clone and four `present_packed` packages are complete. Implement official draft dataflow with separate state, beginning with `K = 1` before qualifying `K = 2–3` using lossless rejection sampling. `phaseB2Ready` remains false and no MTP throughput is claimed.

---

## Correctness and Acceptance Gates

1. **Package gate:** Verified SSDAI source + all 4 node manifests validate bit-identical group-64 slicing (`192/192/128/128` rotated), complete global coverage of all 10 groups/expert, replica agreement, non-overlapping non-zero 16 KiB-aligned payload ranges, unique top-k route plans, and symlink-safe root containment under `~/Downloads/TTDD`.
2. **Single-reference gate (node-only execution):** TTDD matches approved TT/reference outputs at 32K; KV8 is qualified separately with predeclared tolerances. The MacBook builds reference tools but does not execute capture/inference/test binaries.
3. **Sliced-expert & dense parity gate:** 4-way sliced routed/shared MoE, fused 10-expert Metal Q4 GEMV, GDN (per-head `[128]` RMSNorm), QSA/indexer (pooled-only raw eviction), both HC transitions, PLE, on-demand embedding, and sharded LM head pass predeclared FP32 tolerance and discrete-decision margin gates.
4. **Four-node 32K correctness gate:** Bit-reproducible across identical distributed runs; discrete decisions match reference; stable tie-breaking; clean prefill-to-decode state handoff across 32K.
5. **Zero-swap memory gate:** Every node stays **≤ 4 GiB (4,096 MiB or 4,294,967,296 bytes)** physical footprint in prefill and decode with `vm.swapusage` showing zero sustained paging.
6. **Performance gate:** **≥ 10.0 sustained single-stream decode tok/s** post-warmup at 32K with complete GPU/SSD/network/idle timing ledgers, passing correctness and memory gates in the exact same configuration.
7. **Robustness gate:** Clean abort and full-state checkpoint recovery on disconnect, timeout, corrupt frame, missing shard, or short read; no duplicate recurrent state updates.
