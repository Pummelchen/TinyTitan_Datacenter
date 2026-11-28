# TTDD Distributed Qwen 3.8 Engine — Proposed Architecture (V2)

## Status

**Version 2 (2026-11-29).** Supersedes the V1 design proposal ([2026-11-28-distributed-engine-design.md](2026-11-28-distributed-engine-design.md)) with corrections and empirical findings from [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md).

This remains a **proposed architecture**, not an implemented engine. **TT** means single-Mac TinyTitan; **TTDD** means TinyTitan Datacenter. Source-independent Task 2A manifest/ownership foundations exist in `TTDDCore` and `TTDDPackage`; no packer, transport, Metal backend, or model executor exists yet. Model-dependent execution remains gated on a completed, verified source install.

---

## Summary of V1 → V2 Changes

1. **Revert V1 `AUD-011`:** GDN `linear_attn.norm.weight` is per-head `[128]`, not global `[6144]`. Dense collectives return from 84/token to **48/token** (zero GDN scalar all-reduces).
2. **Bidirectional 2-Hop Compact Ring Collectives:** Replace V1's unidirectional 3-hop dense ring and 110 KiB sparse expert ring with simultaneous bidirectional 2-hop collectives carrying only owned expert slots (`~25–30 KiB/node`), cutting loaded full-token network time from `36.9 ms` (V1) to **`18.6 ms`**.
3. **Symmetric 2-Reader NVMe Streaming:** All four `APPLE SSD AP0256Z` drives are hardware-identical at **`1.78 GiB/s` (`1.45 ms/expert`)** at queue depth 2 (fixing V1's UBC-polluted 1.02 vs 1.75 GiB/s baseline).
4. **On-Disk Multi-Node Routed-Expert Replication + Deterministic Load-Balanced Evaluator Election:** V2 adds a versioned package option (buddy 2-copy or full 4-copy on-disk routed-expert storage across the ~180 GiB free SSD per node) with a deterministic, load-balancing per-layer evaluator election rule to eliminate the **2.05× per-layer synchronous barrier straggler penalty** without increasing RAM usage.
5. **Promoted 10+ tok/s Enablers (Phased):** Because demand-only single-owner streaming is mathematically bounded below 10 tok/s even under Belady OPT (`~6.9 tok/s`), V2 promotes **cross-layer predictive SSD prefetch** and **Qwen 3.8 MTP speculative decoding** (`mtp.*` draft head) from "deferred/non-goal" into explicit gated V2 phases.
6. **Tightened Zero-Swap Physical Memory Limit (`≤ 3.6–3.8 GiB`):** Live 8 GB M2 testing showed macOS swap triggers at 4.5 GiB of incompressible Metal buffers. V2 trims resident RAM by streaming `embed_tokens` on demand (−161 MiB), dropping raw indexer keys for finalized 4-token blocks (−96 MiB), and evaluating 4-bit HC `input_mix` (−303 MiB and −4.3 ms/token).

---

## Objective

Run Qwen 3.8 Flash Next 125B-A6B on four Mac mini M2 8 GB nodes connected as a two-port Thunderbolt 4 ring (`node1 -- node2 -- node3 -- node4 -- node1`), keeping each node's physical memory footprint swap-free at **≤ 3.6–3.8 GiB**, supporting an initial **32K context**, and qualifying **10+ correct single-stream decode tokens/s**.

Correctness and zero-paging memory discipline remain hard gates. A correct lower-throughput Phase A/B milestone is valid progress; an incorrect or swapping run never passes regardless of speed.

## Non-goals for V2 Initial Release

- General model translation or support for multiple model families.
- Multi-user serving, continuous batching, training, vision, or audio.
- Full 262K context before the 32K path passes.
- ANE or CPU co-execution before GPU/SSD/network overlap is proven.
- Dynamic cluster membership. A run starts with four verified nodes and aborts cleanly if any required node or link fails.

---

## Verified Model Geometry (`--bits 4 --rest-8bit`)

Verified directly from Qwen 3.8 Flash Next checkpoint shards, `ple_constants.json`, and TT's reference/Metal kernels:

- **48 layers:** 36 Gated DeltaNet (GDN) and 12 Query-Sparse Attention (QSA, every 4th layer).
- **Hidden width:** `D = 2560`, four hyper-connection (HC) streams (`HC_DIM = 10240`), low-rank HC input mixers `10240 → 320 → 10240` (96 in-layer + 1 final = 97 mixers).
- **MoE:** 512 routed experts per layer, top-10, FFN width 640, one shared expert (`640 × 2560`) with scalar sigmoid gate.
- **GDN:** 16 K-heads, 48 V-heads, `DK = DV = 128`, `conv1d` kernel 4 (`[10240, 1, 4]`), **per-head `linear_attn.norm.weight` of shape `BF16 [128]`**.
- **QSA:** 24 query heads, 2 KV heads, `HEAD_DIM = 256` (`N_ROT = 64`), 4 independent indexer heads (`INDEXER_DIM = 128`, `INDEXER_RATIO = 4`, `INDEXER_BUDGET = 2048`).
- **PLE:** Layer 1 only; 16 n-gram heads (`ple_head_dim = 160`, `320,001,446` FP16 rows = `95.368 GiB` total), `key_proj [10240, 2560]`, `value_proj [2560, 2560]`, dilated `conv1d` (`K = 4, dilation = 3`).
- **Vocabulary:** Untied `embed_tokens` and `lm_head` over `248,320` tokens.
- **Quantization:** Affine group-64: 4-bit routed experts (`2,768,896 B` = 169 × 16 KiB per expert), 8-bit other quantized matrices (with 4-bit HC `input_mix` as a qualified V2 optimization candidate), BF16 norms/convs, FP16 n-gram table, KV8 state (KV4 evaluated only after KV8 parity).
- **MTP draft head:** Present in the official checkpoint (`mtp.hyper_connection_mixer.*` and `mtp.layers.0.*`), retained for V2 Phase C speculative decoding qualification.

The packer derives and validates all shapes from the verified source install's metadata rather than relying on hard-coded constants.

---

## Node Packages and Routed-Expert Placement Modes

All node-side packages live strictly under:

```text
~/Downloads/TTDD/models/qwen38-flash-next-hybrid/<node-id>/
```

Each node has ~180–184 GB free disk on its identical `APPLE SSD AP0256Z`. V2 defines an explicit `ExpertReplicationMode` recorded in the cluster manifest and package format version:

| Component | Phase A (Disjoint / 1-Copy) | Phase B (Buddy 2-Copy / Full 4-Copy) | Per-Node Disk |
| --- | --- | --- | ---: |
| Dense sharded + replicated + embed + LM head | Sharded `/4` (QSA KV `/2`) + replicated small mixers/routers/indexers/PLE proj | Identical | **1.79 GiB** |
| PLE FP16 n-gram table | 4 of 16 prime-sized heads per node | Identical | **23.84 GiB** |
| Routed experts (4-bit, 16 KiB-aligned) | 128 disjoint experts/layer (`15.84 GiB`) | Buddy 2-copy: 256/layer (`31.69 GiB`), or Full 4-copy: 512/layer (`63.38 GiB`) | **15.84 / 31.69 / 63.38 GiB** |
| **Total per-node disk footprint** | **41.48 GiB** | **57.32 GiB (buddy) / 89.01 GiB (full)** | Fits easily in 180 GiB free |

### Deterministic Load-Balanced Evaluator Election (Phase B)

To preserve `AUD-006`'s single-evaluator invariant (zero double-counting, deterministic slot order):
- Every expert still has a primary authoritative owner (`e / 128`) and an explicit list of on-disk replica ranks in the manifest.
- Because the router top-10 output AND each node's **deterministic cache-state summary** (or deterministic resident cache policy) can be tracked identically across all 4 nodes (or synced in 4 bytes/layer), **every node independently runs the exact same deterministic evaluator-assignment algorithm** for the layer's 10 selected experts:
  1. **Cache hits first:** If an expert is already RAM-cached on an eligible holder, assign it to that holder (zero SSD read).
  2. **Balanced miss assignment:** For remaining misses, greedily assign each miss (in fixed top-k slot order) to the eligible on-disk holder with the **lowest current miss count in this layer** (tie-breaking by primary owner, then lowest rank).
- **Result:** Each selected expert has **exactly one elected evaluator** per layer, zero remote activation requests are sent, RAM footprint is unchanged, and per-layer max-node misses drop from `~90.7/token` to `~ceil(misses/4) ≈ 46–52/token` (cutting straggler SSD time from `135.8 ms` to **`~63–70 ms`**).

---

## Dense Operator Partitioning

### GDN (36 Layers) — Corrected in V2

- Replicate the input residual from the previous collective; apply replicated attention HC read locally.
- Column/head-shard `in_proj_qkv`, `in_proj_z`, `in_proj_a`, `in_proj_b` across 4 nodes (each node owns **4 K-heads and 12 complete V-heads**).
- Update local `conv1d` tail and local `[12, 128, 128]` FP32 delta-rule recurrent state.
- **Per-head RMSNorm (local, zero communication):** Normalize each owned V-head independently over its 128 elements using `linear_attn.norm.weight [128]`, apply `sigmoid(z)`, and run the row-parallel `out_proj` (`[2560, 1536]`) to emit a local 2560-wide FP32 partial block output.
- Perform **one** bidirectional 2-hop ring all-reduce for the 2560-wide block output (`10 KiB`).

### QSA (12 Layers)

- Column-shard `q_proj` (6 query heads/node) and row-shard `o_proj` (`[2560, 1536]`).
- Pairwise-replicate the 2 KV heads: KV0 on ranks 0 & 1 (query heads 0–11), KV1 on ranks 2 & 3 (query heads 12–23).
- Replicate the 4-head QSA indexer projections, pooling, scoring, and deterministic selection (`(score desc, block_idx asc)`).
- **Memory optimization:** Once a 4-token indexer block is complete and pooled into `pooled[b]`, its 4 raw indexer keys are no longer needed and are not retained in the 32K state buffer (saving `96 MiB/node`).
- Perform **one** bidirectional 2-hop ring all-reduce for the 2560-wide block output (`10 KiB`).

### Hyper-Connections (96 In-Layer + 1 Final)

- Replicate `hc_norm`, `input_mix_weight_down [320, 10240]`, `input_mix_weight_up [10240, 320]`, and `block_inject_weight [4, 10240]` on every node.
- Every layer executes two explicit HC transitions:
  1. `attn_in = hc_read(attn_hc, wide)` → GDN/QSA + dense collective → `wide = hc_write(attn_hc, wide, attn_out)`
  2. `mlp_in = hc_read(mlp_hc, wide)` → router + MoE + expert exchange → `wide = hc_write(mlp_hc, wide, moe_out)`
- **V2 Optimization Candidate (Quality-Gated):** Measure 4-bit quantization of `input_mix_weight_down/up` against 8-bit in Task 3. If output quality and router parity hold, this recovers **`303 MiB/node` (+115 expert cache slots)** and **`~4.3 ms/token`** of GPU compute.

### PLE, Embedding, LM Head, and Sampling

- **Embedding (`embed_tokens`):** Vocabulary-sharded `/4` on SSD and read on demand (1 row = 2.72 KiB/token, saving `161 MiB/node` RAM). The owning rank broadcasts the 2560-wide embedding via bidirectional 2-hop ring (`10 KiB`).
- **PLE (Layer 1):** Partition the 16 prime-sized n-gram heads (4 heads/node). Immediately after token receipt, each node reads its 4 local FP16 rows (`1,280 B`) and all-gathers all 16 rows (`5,120 B`) via bidirectional 2-hop ring before running replicated `key_proj`, `value_proj`, grouped norms, nonlinear signed-sqrt gate, and dilated `conv1d`.
- **LM Head & Sampling:** Apply replicated final `hyper_connection_mixer` read, compute vocabulary-sharded 8-bit logits (`62,080 × 2560` per node, measured `1.76 ms`), and run deterministic greedy `(logit, token_index)` global argmax (`8 B` bidirectional 2-hop) or qualified sampled decode.

---

## Communication Architecture (V2 Standard)

- **Physical fabric:** Persistent TCP connections over the four direct `10.44.x.x` `/30` Thunderbolt 4 links (MTU 9000, 35.2 Gb/s each). Tailscale is strictly administration/control.
- **Socket discipline:** `TCP_NODELAY`, `SO_NOSIGPIPE`, 4 MiB send/recv buffers, preallocated 64-byte-aligned frame pools, length-bounded framing with `ClusterIdentity` hash handshake, and dedicated high-priority POSIX/GCD I/O threads (never Swift cooperative-pool luck).
- **Mandatory Collective Algorithm — Bidirectional 2-Hop Ring:**
  - **Hop 1 (simultaneous full-duplex):** Send local payload to both `next` and `prev` while receiving `prev` and `next` payloads.
  - **Hop 2 (simultaneous):** Forward `prev`'s payload to `next` while receiving opposite rank `(rank + 2) % 4` from `prev`.
  - **Reduction:** Every node accumulates in fixed deterministic order (rank `0, 1, 2, 3` for dense; original top-k slot `0..9` for routed experts, then `sigmoid(shared_gate) * shared_out` once before MoE HC write).
- **Compact Expert Exchange:** Because routing and evaluator election are replicated, each node transmits **only the slots it evaluated** (`~2.5` routed slots avg = `25 KiB`, plus `10 KiB` shared on 1 node) with zero unowned-slot padding.
- **Measured V2 Full-Token Communication Budget (48 dense + 48 compact expert + embed + PLE + argmax):** **`18.63 ms` p50 / `19.64 ms` p99** under full concurrent SSD + Metal load.

---

## Physical Memory Budget (8 GB Mac mini M2, Zero-Swap Target)

Live probing on `node1` (macOS 27.2.1, `recommendedMaxWorkingSetSize = 5.333 GiB`) showed idle macOS wires `1.58–1.65 GiB` and allocating `4.50 GiB` of incompressible Metal buffers triggers `184.6 MiB` of swap. V2 enforces a **≤ 3.6–3.8 GiB hard zero-swap footprint target**:

| Allocation Class | Exact Measured / Calculated Allowance |
| --- | ---: |
| Sharded dense + LM head (`embed_tokens` streamed from SSD) | **0.888 GiB** (909 MiB) |
| Replicated HC mixers (Q8), routers, PLE proj, QSA indexers | **0.749 GiB** (767 MiB) *(0.453 GiB if HC Q4 passes)* |
| 32K sequence state (KV8 pairwise + pooled-only FP16 indexer + sharded FP32 GDN + PLE conv) | **0.250 GiB** (256 MiB) |
| Network frames, Metal scratch, tokenizer, host buffers | **0.400 GiB** (410 MiB) |
| **Fixed floor before expert cache** | **2.287 GiB** *(1.991 GiB with HC Q4)* |
| **Local routed-expert Metal cache slots (remainder)** | **1.31–1.51 GiB** (~508–585 slots/node; +115 slots with HC Q4) |
| **Total TTDD Physical Footprint Limit** | **≤ 3.60–3.80 GiB (zero sustained swap)** |

- **SSD Reader Concurrency:** **2 concurrent `F_NOCACHE` pread workers** per node reading into reusable 16 KiB-aligned shared Metal staging buffers (`1.78 GiB/s` = `1.45 ms/expert`).

---

## Phased Path to 10+ tok/s

Because compute + V2 communication is **`~54.6 ms/token`**, leaving **`~45.4 ms/token`** for exposed SSD waits, V2 structures throughput progression into three explicit, gated phases:

1. **Phase A — Correctness & Baseline Distributed Runtime (Target: correct 32K, ~5.2 tok/s):**
   - Disjoint 1-copy expert packages, 48 dense + 48 compact BI 2-hop collectives, 2-reader cold NVMe, LRU/S3-FIFO cache (~500 slots/node). Proves full 48-layer numerical parity and zero-swap stability.
2. **Phase B — Straggler Elimination via On-Disk Expert Replication (Target: ~8.1–8.5 tok/s):**
   - Buddy 2-copy or full 4-copy on-disk expert packages + deterministic load-balanced evaluator election. Cuts per-layer straggler SSD waits from `~136 ms` to `~63–70 ms` with zero extra RAM and zero quality impact.
3. **Phase C — SSD Latency Hiding / Amortization (Target: ≥ 10 tok/s gate):**
   - **C1 — Cross-Layer Predictive SSD Prefetch:** Use layer `l`'s hidden state (or lightweight router lookahead) to prefetch top-predicted misses for layer `l + 1` on idle SSD queues during layer `l`'s compute/comm, cutting exposed SSD by 50–70% (`~20–35 ms/token`).
   - **C2 — Qwen 3.8 MTP Speculative Decoding:** Verify `K = 3–4` drafted tokens in one batched pass, amortizing each cold expert SSD load across multiple accepted tokens while preserving exact target distribution (lossless rejection sampling).

---

## Correctness and Acceptance Gates

1. **Package gate:** Source install and all 4 node manifests verify, including replica consistency, non-overlapping payload ranges, non-zero byte ranges, unique top-k route plans, and symlink-safe path containment under `~/Downloads/TTDD`.
2. **Single-node reference gate (24 GB MacBook):** Unsharded FP16-state TTDD executor matches approved TT/reference outputs at 32K; KV8 (and optional HC Q4) qualified separately against FP16 reference with predeclared tolerances.
3. **Dense shard gate:** GDN (with **local per-head `[128]` RMSNorm**), QSA/indexer, both HC transitions, PLE, on-demand embedding, and sharded LM head match reference tolerances independently.
4. **Expert exchange & election gate:** All ownership patterns (including all-local, all-remote, and Phase B load-balanced replica election) preserve exact single-evaluation semantics, top-k slot order, and separate gated shared-expert addition.
5. **Four-node 32K correctness gate:** Bit-reproducible across identical distributed runs; discrete decisions with sufficient margin match reference; stable tie-breaking.
6. **Zero-swap memory gate:** Every node stays **≤ 3.8 GiB** physical footprint in prefill and decode with `vm.swapusage` showing zero sustained paging.
7. **Performance gate:** **≥ 10.0 sustained single-stream decode tok/s** after warm-up at 32K with complete GPU/SSD/network/idle timing ledgers, passing correctness and memory gates in the exact same configuration.
8. **Robustness gate:** Clean abort and checkpoint recovery on disconnect, timeout, corrupt frame, missing shard, or short read; no duplicate recurrent state updates.
