# TTDD Plan V2 — Empirical Audit & Four-Node Benchmark Record (2026-11-29)

## Status

This audit evaluates the V1 distributed engine design ([2026-11-28-distributed-engine-design.md](2026-11-28-distributed-engine-design.md)), V1 implementation plan ([2026-11-28-implementation-plan.md](2026-11-28-implementation-plan.md)), baseline measurements ([2026-11-28-four-node-baseline.md](2026-11-28-four-node-baseline.md)), V1 architecture audit ([2026-11-28-architecture-audit.md](2026-11-28-architecture-audit.md)), and the implemented Task 2A Swift foundations (`TTDDCore`, `TTDDPackage`).

All measurements below were collected directly on the four Mac mini M2 8 GB cluster nodes (`node1`–`node4`) over their direct `10.44.x.x` Thunderbolt 4 ring and cross-checked against the Qwen 3.8 Flash Next checkpoint shards, reference implementation, Metal kernels, and real routing traces in sister project **TT**.

The V2 architecture and 10+ tok/s target remain proposals to validate, not implemented or achieved engine results.

---

## Executive Verdict

1. **The hybrid GPU + Thunderbolt ring architecture is sound on compute and networking (`~54.6 ms/token` zero-SSD ceiling = ~18.3 tok/s)** — once a correctness regression from V1 audit `AUD-011` is reverted and bidirectional 2-hop compact ring collectives replace V1's unidirectional 3-hop schedule.
2. **V1's demand-only, single-owner, layer-synchronous expert streaming cannot reach 10 tok/s on 4× Mac mini M2 8 GB** — not even with a clairvoyant Belady OPT cache (`~146 ms/token` ≈ 6.9 tok/s theoretical floor; realistic LRU is `~191 ms/token` ≈ 5.2 tok/s). The root cause is the **Per-Layer Synchronous Barrier Straggler Penalty (`~2.05×`)**, which V1's token-averaged SSD math omitted.
3. **Reaching 10+ tok/s requires promoting straggler elimination and SSD latency hiding into the V2 core architecture:**
   - **On-disk buddy / multi-node routed-expert replication + deterministic per-layer load-balanced evaluator election** (uses free SSD space without increasing RAM to cut the 2.05× straggler penalty roughly in half), and
   - **Cross-layer predictive SSD prefetch** and/or **Qwen 3.8 MTP speculative decoding** (both previously deferred or listed as non-goals).

---

## Findings

### V2-AUD-001 (Blocker — Correctness & Latency Regression): V1 `AUD-011` Misidentified GDN RMSNorm as Global

- **V1 claim:** `AUD-011` asserted that GDN `linear_attn.norm` normalizes across all 48 V-heads (`6144` elements), adding **36 extra FP32 sum-of-squares all-reduces/token** (raising dense collectives from 48 to 84/token).
- **Verified ground truth:**
  1. Official Qwen 3.8 Flash Next checkpoint (`model-00045-of-00131.safetensors`) and converted shard (`model-00001.safetensors`) carry `model.language_model.layers.*.linear_attn.norm.weight` with shape **`BF16 [128]`** (`DV = 128`, one V-head), not `[6144]`.
  2. `legacy/pre-redesign/tools/qwen38_reference.py` (`gdn`, lines 165–170) applies `rms_norm(y, norm.weight)` to `y` of shape `[48, 128]` over `axis=-1` (`DV = 128`), i.e., **strictly per-head RMSNorm**.
  3. TT's Metal shader (`Sources/TinyTitanCore/Metal/GDN/gdn.metal`, `gdn_gated_norm`, lines 678–723) dispatches one threadgroup per `head` and computes `mean = partial[0] / float(Dv)` over `Dv = 128`.
- **V2 resolution:** **Revert `AUD-011` completely.** Each node owns 12 complete V-heads (`48 / 4 = 12`) and computes exact per-head RMSNorm locally with zero communication. Dense collectives return to **48 per token**.

---

### V2-AUD-002 (Blocker — Feasibility): Per-Layer Synchronous Barrier Creates a 2.05× SSD Straggler Penalty

- **V1 assumption:** `2026-11-28-four-node-baseline.md` divided all-miss routed bytes evenly across 4 nodes (`sum(misses) / 4`), projecting that a 67.0% hit rate keeps SSD service under 100 ms.
- **Why token-averaged math fails:** Every layer synchronizes at the MoE expert exchange before layer `l + 1` can start. Layer `l`'s SSD wait is therefore the **maximum across all 4 nodes**, not the mean:

$$\text{SSD\_time}_{\text{token}} = \sum_{l=0}^{47} \max_{r \in \{0,1,2,3\}} \text{SSD\_time}(l, r)$$

  Even under perfectly balanced uniform routing, throwing $k = 3$ misses into 4 bins yields $\mathbb{E}[\max] \approx 1.56$ vs mean $0.75$ (**2.08×**); $k = 2$ yields $\mathbb{E}[\max] = 1.25$ vs $0.50$ (**2.50×**); $k = 1$ yields $1.00$ vs $0.25$ (**4.00×**).
- **Real Qwen 3.8 trace simulation** across TT's captured traces (`route-trace-qwen38-4bit-v520-20261015.txt.gz`, 521 tokens; `20261011` and `20261016-prompt2` match within ±2%), steady-state after token 32, using true 2-reader NVMe latency (`1.72 ms` for 1 miss, `1.45 ms × k` for $k \ge 2$ misses):

| Cache Policy (slots/node, GiB/node) | SS Hit Rate | Avg Misses/tok | $\sum_{l=0}^{47}\max_r \text{miss}_{l,r}$ | Ideal Avg SSD (1.45 ms) | **Per-Layer Straggler SSD (True 2R)** | Straggler SSD (V1 1.022 GiB/s) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| LRU 384 (0.99 GiB) | 59.35% | 195.1 | 98.9 | 70.7 ms | **147.2 ms** | 249.1 ms |
| LRU 480 (1.24 GiB, V1 cap) | 63.55% | 175.0 | 90.7 | 63.4 ms | **135.8 ms** | 228.6 ms |
| LRU `(e+l)%4` 384 (interleaved) | 59.38% | 195.0 | 98.1 | 70.7 ms | **146.1 ms** | 247.2 ms |
| Static Oracle 480 (1.24 GiB) | 56.01% | 211.2 | — | — | — | 245.8 ms |
| Belady OPT 384 (0.99 GiB) | 76.17% | 114.4 | 65.6 | 41.5 ms | **100.8 ms** | 165.2 ms |
| Belady OPT 480 (1.24 GiB) | 79.75% | 97.2 | 58.1 | 35.2 ms | **90.1 ms** | 146.3 ms |
| Belady OPT 560 (1.44 GiB) | 82.21% | 85.4 | 52.7 | 31.0 ms | **82.6 ms** | 132.9 ms |
| Belady OPT 640 (1.65 GiB) | 84.37% | 75.0 | 47.8 | 27.2 ms | **75.5 ms** | 120.5 ms |

- **V2 resolution:** Single-owner demand-only streaming cannot fit 100 ms/token even under an impossible clairvoyant cache. V2 introduces **on-disk buddy/multi-node routed-expert replication with deterministic per-layer load-balanced evaluator election** (using ~32–63 GiB of the ~180 GiB free SSD per node) plus gated **cross-layer predictive SSD prefetch** and **MTP speculative decoding** phases.

---

### V2-AUD-003 (High — Transport): Native Swift 4-Node Ring Benchmarks Prove Bidirectional 2-Hop Compact Ring Cuts Network Time 2×–5×

Measured with a native Swift 6.4 (`swiftc -O`, `Darwin` TCP sockets, `TCP_NODELAY`, `SO_NOSIGPIPE`, 4 MiB socket buffers, preallocated aligned buffers) benchmark running simultaneously on `node1`–`node4` over the four direct `10.44.x.x` Thunderbolt 4 links (MTU 9000):

- **IDLE mode:** ring collectives only.
- **LOADED mode:** ring collectives running simultaneously with continuous cold `F_NOCACHE` 2,768,896-byte SSD reads AND continuous 64 MiB Metal `float4` copy saturation on all 4 nodes.

| Collective / Full-Token Schedule (4 nodes simultaneously) | IDLE p50 | IDLE p99 | **LOADED p50** | **LOADED p99** |
| --- | ---: | ---: | ---: | ---: |
| Dense 10 KiB — Unidirectional 3-hop ring | 561.7 µs | 838.8 µs | 280.0 µs | 562.1 µs |
| **Dense 10 KiB — Bidirectional 2-hop ring** | 377.0 µs | 521.7 µs | **171.8 µs** | **248.9 µs** |
| GDN scalar 4 B — Bidirectional 2-hop (`AUD-011`, removed in V2) | 161.1 µs | 242.1 µs | 141.1 µs | 208.8 µs |
| Expert 110 KiB — V1 sparse UNI 3-hop ring | 408.0 µs | 530.0 µs | 387.7 µs | 515.9 µs |
| **Expert 30 KiB — Compact owned-slots BI 2-hop ring** | 190.1 µs | 262.9 µs | **202.3 µs** | **292.0 µs** |
| Expert — Rotating Reducer (2+2 hops over ring) | 462.7 µs | 567.0 µs | 347.8 µs | 447.1 µs |
| **Full Token Comm — V1 schedule** (84 dense UNI + 48×110 KiB UNI) | **90.15 ms** | **94.73 ms** | **36.89 ms** | **37.90 ms** |
| **Full Token Comm — V2 schedule** (48 dense BI + 48×30 KiB Compact BI + Embed/PLE/Argmax) | **18.09 ms** | **18.78 ms** | **18.63 ms** | **19.64 ms** |

- **Key takeaways:**
  1. **No Thunderbolt collapse under concurrent SSD + Metal load:** V2 full-token comm degrades by only **+0.54 ms (+3.0%)** under heavy concurrent SSD + Metal saturation (`18.09 ms → 18.63 ms`, p99 `19.64 ms`).
  2. **Bidirectional 2-hop compact ring wins decisively** over both V1 candidates (`202 µs` vs `388 µs` sparse UNI and `348 µs` rotating reducer), uses direct physical links only (no IP forwarding), and preserves fixed deterministic rank-order reduction.
  3. **Unified-memory contention hit on Metal:** concurrent Metal copy bandwidth fell from **85.5 GiB/s** (idle) to **72.6 GiB/s** (loaded, **−15%**). V2 budgets GPU times with loaded contention accounted for.

---

### V2-AUD-004 (High — Baseline Artifact): `benchmark/ssd_bench.py` Distorted All Four SSD Rates via UBC Write Pollution

- **Hardware verification:** All four nodes are hardware-identical `Mac14,3` (M2, 8 GB RAM, 4P+4E CPU, **`APPLE SSD AP0256Z`** 251 GB NVMe, FileVault off, 179.9–184.4 GB free, macOS 27.2.1, Swift 6.4.2).
- **Defect in V1 `ssd_bench.py`:** `create_file()` writes an 8 GiB file **without `F_NOCACHE`** and immediately benchmarks reads. On an 8 GB node, writing 8 GiB floods the Unified Buffer Cache (UBC), triggering reclaim/writeback stalls on `node1`–`node3` (`1.02–1.08 GiB/s`) while leaving warm pages on `node4` (`1.75 GiB/s`). Additionally, Python `os.pread()` allocates a fresh 2.77 MB `bytes` object on every read.
- **Re-measured truly cold NVMe rates** (test files written with `F_NOCACHE` bypassing UBC, 200 disjoint 2,768,896-byte records per arm):

| Queue Depth | node1 | node2 | node3 | node4 | Interval / Latency |
| --- | ---: | ---: | ---: | ---: | --- |
| **1 reader (cold)** | 1.502 GiB/s | 1.520 GiB/s | 1.518 GiB/s | 1.495 GiB/s | **1.70–1.72 ms/expert** (slow p50 = 1.76 ms, p95 = 1.83 ms) |
| **2 readers (cold)** | 1.781 GiB/s | 1.780 GiB/s | 1.774 GiB/s | 1.770 GiB/s | **1.45–1.46 ms/expert** |
| **4 readers (cold)** | 1.780 GiB/s | 1.788 GiB/s | 1.791 GiB/s | 1.780 GiB/s | **1.44–1.45 ms/expert** (no gain over 2R) |

- **V2 resolution:** All four SSDs are symmetric. Queue depth **2** (`1.78 GiB/s`, `1.45 ms/expert`) is the sweet spot (+18% throughput over 1R without 4R tail bloat), and `ssd_bench` must write test files with `F_NOCACHE` and reuse preallocated aligned buffers.

---

### V2-AUD-005 (Medium-High — GPU & Memory): Live M2 Metal Q8/Q4 GEMV Measurements and 8 GB Zero-Swap Ceiling

#### Live M2 Metal Affine Group-64 GEMV Benchmark (`node1`)

Measured on `node1` (`Apple M2`, `recommendedMaxWorkingSetSize = 5.333 GiB`, `maxBufferLength = 4.000 GiB`), rotating over >48 MiB buffer banks to defeat the 8 MiB SLC:

| Operator (Per-Node Sharded Qwen 3.8 `--bits 4 --rest-8bit`) | Shape | Bits | µs / op | GiB/s | Calls/tok | ms / tok |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **HC `input_mix_down` + `input_mix_up` (REPLICATED)** | `320×10240`, `10240×320` | Q8 | 47.3 + 44.1 | 68.6 / 73.5 | 97 | **8.87** |
| Sharded GDN (`qkv` + `z` + `out`, 12 V-heads/node) | `2560²`, `1536×2560`, `2560×1536` | Q8 | 78.7+49.3+49.0 | 78.9–82.4 | 36 | **6.37** |
| Sharded QSA (`q` + `kv_pair` + `o` + rep `indexer`) | `3072×2560`, `512×2560`, `2560×1536`, `640×2560` | Q8 | 92.2+19.2+49.1+23.8 | 67.5–84.4 | 12 | **2.22** |
| Sharded `LM_head` (`248,320 / 4`) | `62080×2560` | Q8 | 1755.5 | 89.6 | 1 | **1.76** |
| Replicated MoE router (`512×2560`) | `512×2560` | Q8 | 18.8 | 69.2 | 48 | **0.90** |
| Shared expert (12L/node) + PLE projections (1×) | `1280×2560`, `2560×640`, `12800×2560` | Q8 | 43.0+21.6, 366.0 | 74.9–88.6 | 12 / 1 | **1.15** |
| **Dense + Replicated + LM_head GEMV Subtotal** | | | | | | **21.25** |
| Routed expert (`gate_up` + `down`) — avg 2.5/L (120/tok) | `1280×2560`, `2560×640` | Q4 | 25.5 + 17.2 | 67.4 / 49.8 | 120 | **5.12** |
| Routed expert — straggler 4.18/L (200/tok) | `1280×2560`, `2560×640` | Q4 | 42.7 total | — | 200 | **8.54** |

- Replicated 8-bit HC `input_mix` is the single largest dense GPU cost (**8.87 ms/token = 41.7%** of dense GEMV) and consumes **644.1 MiB/node** of RAM (= 244 expert slots/node).
- Accounting for ~15% loaded bandwidth contention plus ~4–6 ms for non-GEMV ops (GDN recurrence/conv, QSA 2048-key attention, HC norm/write, CB submits), realistic loaded GPU compute is **`~35–39 ms/token`**.

#### Exact Qwen 3.8 Memory & Disk Inventory and Live 8 GB Swap Probe

Computed from exact checkpoint shapes (`--bits 4 --rest-8bit`, group-64 affine: 0.5625 B/param at Q4, 1.0625 B/param at Q8) and `ple_constants.json` (`320,001,446 × 160 × 2 B = 95.368 GiB` FP16 PLE table):

- **Per-node base disk package:** **41.48 GiB** (`15.84 GiB` routed experts + `23.84 GiB` PLE table + `1.79 GiB` dense/embed/LM head). Adding a 1× buddy replica of routed experts adds `+15.84 GiB` (`57.32 GiB` total out of ~180 GiB free); storing all 512 routed experts per node brings disk usage to `89.01 GiB` (<50% of free space).
- **Per-node resident weights:** **1.794 GiB** (`0.749 GiB` replicated + `1.045 GiB` sharded). Streaming `embed_tokens` (`161.0 MiB/node`, 2.7 KiB/token) from SSD cuts resident weights to **1.637 GiB**.
- **Per-node 32K state (KV8):** **0.344 GiB** (`204 MiB` pairwise KV8 + `96 MiB` raw FP16 indexer + `24 MiB` pooled FP16 indexer + `27.5 MiB` sharded FP32 GDN + `0.35 MiB` PLE conv). Dropping raw indexer keys once 4-token blocks are finalized cuts 32K state to **0.250 GiB** (+36 cache slots/node).
- **Live 8 GB M2 swap probe (`node1`):** Idle macOS 27.2.1 wires **1.58–1.65 GiB** with **1.46–1.81 GiB** active. Allocating and touching **4.50 GiB** of incompressible `storageModeShared` Metal buffers triggered **`184.62 MiB` of macOS swap** (`vm.swapusage: total = 1024.00M, used = 184.62M`).
- **V2 memory ceiling:** Tighten the per-node physical footprint target from 4.0 GiB to **≤ 3.6–3.8 GiB** to preserve zero-swap headroom on 8 GB macOS 27.2.1, leaving **~1.15–1.30 GiB (~445–500 expert slots/node)** after 1.64 GiB weights + 0.25 GiB 32K state + 0.40 GiB scratch.
- **Task 3 host constraint:** Unsharded Task 3 reference (FP16 32K state `1.07 GiB` + unsharded 8-bit dense weights `4.90 GiB` = **5.97 GiB** before expert slots) cannot run swap-free on an 8 GB node; Task 3 must run on the 24 GB MacBook.

---

### V2-AUD-006 (Medium — Code Audit): Five Validation Gaps in Task 2A (`TTDDPackage`)

`swift test` passes under Swift 6.4 strict concurrency, but code inspection of `Sources/TTDDPackage/` identified five gaps to close in Task 2A.1 before Task 2B packing:

1. `NodePackageManifest.validateCluster` (`Manifest.swift`) does not verify that declared `physicalReplicas` actually exist on the replica nodes' manifests or match the authoritative placement's `shape`, `logicalRange`, `authoritativeOwner`, `physicalReplicas`, and `consumers`.
2. `NodePackageManifest.validate` (`Manifest.swift`) does not reject duplicate or overlapping `(payloadPath, payloadRange)` intervals within a single node manifest.
3. `ByteRange.isPayloadAligned` (`Types.swift`) accepts `length == 0` as aligned even though `TensorShape` requires positive dimensions.
4. `RoutePlan.init(layer:expertIDs:)` (`Ownership.swift`) does not reject duplicate `expertID`s in a layer's top-k selection.
5. `PackagePath` (`Types.swift`) rejects empty strings, leading `/`, and `..`, but allows `.` segments, trailing slashes, backslashes, and NUL bytes.

---

## End-to-End Empirical Decode Timing Ledger (4× Mac mini M2 8 GB)

| Configuration (480 cache slots/node = 1.24 GiB/node) | Loaded GPU (Dense + Routed) | Loaded TB Ring Comm | Exposed Straggler SSD | **Total ms/tok** | **Projected tok/s** |
| --- | ---: | ---: | ---: | ---: | ---: |
| **V1 plan as written** (`AUD-011` 84 dense + 110 KiB UNI + LRU) | ~37 ms | 36.9 ms | 135.8 ms *(228.6 @ V1 SSD)* | **~210 ms** *(303)* | **~4.8** *(3.3)* |
| **V2 Phase A — Corrected baseline** (48 dense BI + 30 KiB Compact BI + LRU) | ~37 ms | 18.6 ms | 135.8 ms | **~191 ms** | **~5.2** |
| **V2 Phase A + Clairvoyant Belady OPT** (no replication/prefetch/MTP) | ~37 ms | 18.6 ms | 90.1 ms | **~146 ms** | **~6.9** |
| **V2 Phase B — + On-disk Buddy/Full Expert Replication** (load-balanced election, LRU) | ~35 ms | 18.6 ms | ~63–70 ms | **~117–124 ms** | **~8.1–8.5** |
| **V2 Phase C — + Predictive Next-Layer Prefetch and/or MTP-3 Speculative Decode** | ~35 ms | 18.6 ms | ~20–35 ms | **~74–89 ms** | **11.2–13.5** |
| **Compute + Network Ceiling** (100% cache hit / 0 ms exposed SSD) | ~36 ms | 18.6 ms | 0.0 ms | **~54.6 ms** | **~18.3** |
