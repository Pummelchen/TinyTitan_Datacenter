# TTDD Distributed Engine Implementation Plan (V3)

> **Status:** Version 3 (2026-11-29), superseding V1/V2. M0 foundations and M1 containment/transport/NVMe benchmarks are complete. M2 kernels, M4-1 runtime components, and M5 CLI/prefetch foundations exist with synthetic tests. M3-1 source verification and the TT M3 baseline are complete. **M3-2 local real four-package packing and verification is complete** (`41.7092–41.7094 GiB/node`); distribution remains blocked by maintenance mode. TTDD unsharded 32K parity, the distributed one-layer gate, full 48-layer execution, and Phase B qualification remain open.

**Goal:** Build, verify, and qualify a clean-sheet four-node Qwen 3.8 Flash Next runtime on 4× Mac mini M2 8 GB using **lossless 4-way group-64 tensor-sliced experts**, **uniform `10 KiB` bidirectional 2-hop Thunderbolt ring collectives**, and **fused 10-expert Metal Q4 GEMV**, achieving **≥ 10.0 correct single-stream decode tok/s** within **≤ 3.6–3.8 GiB/node zero-swap RAM** and **`41.48 GiB/node` disk**.

**Architecture Spec:** [2026-11-29-distributed-engine-design-v3.md](2026-11-29-distributed-engine-design-v3.md)

**Delivered Source Format:** Verified SSDAI (`4-bit` group-64 routed experts, `16-bit` FP16 PLE n-gram table, `8-bit` group-64 all other quantized matrices, `BF16` norms/convs). The base has no `mtp.*` tensors. A separate 31-tensor BF16 MTP artifact is now present and hashed at `models/qwen3.8-flash-next_mtp/`; conversion into a new verified SSDAI clone and actual execution remain open.

**Tech Stack:** Swift 6.4 (strict concurrency, `-warnings-as-errors`), Metal, Darwin/POSIX TCP (`TCP_NODELAY`, uniform `10 KiB` BI 2-hop ring), 4-reader `F_NOCACHE` NVMe streaming.

## Global Constraints

- **TT** = single-Mac TinyTitan; **TTDD** = TinyTitan Datacenter.
- Every project path on cluster nodes (`node1`–`node4`) must be contained under `~/Downloads/TTDD`.
- Do not use `legacy/pre-redesign/` as the new runtime base.
- Do not interrupt TT's active `prepare_qwen38.py --bits 4 --rest-8bit` conversion; use only a completed, verified SSDAI source install for model-dependent tasks.
- One model-using process at a time per machine. Check `vm_stat`, `vm.swapusage`, and running processes before every model run.
- Zero quality loss / zero re-quantization in the baseline path; preserve deterministic discrete decisions and never recapture goldens to mask a mismatch.
- Report slowest-node and complete per-token timing (GPU, exposed SSD, ring comm, host planning, idle gaps), memory (`phys_footprint`, `vm.swapusage`), and I/O ledgers.

---

### Task 1: Freeze the Verified SSDAI Source and Routing Evidence

**Files:**
- Create: `docs/redesign/model-source-receipt.md`
- Create: `benchmark/qwen38_routing_trace.py`
- Update: `benchmark/ssd_bench.py` (or replace with native Swift cold NVMe benchmark)

- [x] Confirm TT's `--bits 4 --rest-8bit` conversion completed and produced a verified SSDAI install (`4-bit` experts, `16-bit` FP16 n-gram table, `8-bit` rest, `BF16` norms/convs).
- [x] Record source checkpoint identity, SSDAI receipt, tensor counts, byte counts, quantization recipe, tokenizer hashes, and TT reference commit in `docs/redesign/model-source-receipt.md`.
- [x] Fix `benchmark/ssd_bench.py` (`V2-AUD-004`) with `F_NOCACHE` writes and record symmetric cold NVMe rates across all four nodes, including V3 `544/816 KiB` slices.
- [x] Capture representative TT prompts, reference outputs, top-10 expert traces, and cache/straggler simulations; record the verified 32K KV8 configuration and 50-prompt check.
- [x] Validate synchronized global cache hit curves and the V3 straggler reduction on the captured traces; commit receipts, traces, benchmarks, and reproducibility notes.

---

### Task 2: Upgrade & Harden Package Contracts (2A.1) and Build the V3 Reshaping Packer (2B)

**Files:**
- Update: `Sources/Core/`, `Sources/Package/`, `Tests/PackageTests/`, `docs/redesign/2026-11-29-package-format.md`
- Create: future `Packer` target + CLI + tests

#### Task 2A.1 — Close Validation Gaps & Add V3 Sliced-Expert Contracts (Source-Independent)
- [x] Close all 5 `V2-AUD-006` gaps in `Package`:
  - Verify replica presence and metadata agreement (`shape`, `logicalRange`, `authoritativeOwner`, `physicalReplicas`, `consumers`) in `NodePackageManifest.validateCluster`.
  - Reject duplicate or overlapping `(payloadPath, payloadRange)` intervals in `NodePackageManifest.validate`.
  - Reject zero-length payload ranges (`ByteRange.length == 0`) for tensor placements.
  - Reject duplicate `expertID`s in `RoutePlan.init(layer:expertIDs:)`.
  - Harden `PackagePath` against `.` segments, trailing slashes, backslashes, and NUL bytes; add symlink-safe root-containment helper for the loader.
- [x] Add V3 `SlicedExpertLayout` (`192/192/128/128` group-64 intermediate channels rotated by `(layer + expert) % 4` for routed experts and `layer % 4` for shared experts) with exact group-64 boundary validation (`10` total groups across ranks `0..3` with zero gaps or overlaps) and format version bump (`formatVersion = 2` for V3 sliced packages).

#### Task 2B — Deterministic V3 Reshaping Packer (Local Pack Complete; Distribution Gated)
- [x] Implement a deterministic packer that reads the verified SSDAI source once and emits four locally verified node packages. Actual output is `models/qwen38-flash-next-hybrid/node1..4`, measuring **41.7092–41.7094 GiB/node** including padding and metadata:
  - [x] Slices every routed expert (`512/layer × 48`) and shared expert (`48`) strictly on group-64 boundaries (`192/192/128/128` rotated) with **zero re-quantization**.
  - [x] Packs each expert slice into a single 16 KiB-aligned (`544 KiB` / `816 KiB`) Metal-native record with row-interleaved `gate`+`up` and inline group-64 `weight+scale+bias` tiles.
  - [x] Preserve source constants bit-for-bit and apply `1/HC`, `1/√DV`, and `exp(A_log)` in kernels rather than rewriting values during packing. `embed_tokens` vocabulary shards are implemented for on-demand SSD lookup (`0 MiB` RAM).
  - [x] Partition the 16 prime-sized PLE heads (`4/node`, `23.84 GiB/node`) and pack any present `mtp.*` tensors without claiming Phase B readiness. The verified Phase A source has no MTP tensors; packages record `absent_unavailable` and `phaseB2Ready = false`.
- [x] Verify exact bit-level reconstructibility of every synthetic source tensor (round-trip tests reconstruct original SSDAI matrices from the 4 node packages!), interruption/staging safety, canonical SHA-256 payload receipts, and strict loader rejection of `synthetic`/`unverified`/corrupted packages.
- [ ] Measure ingestion speed (MacBook → `node1` via Tailscale/Ethernet → Thunderbolt ring redistribution) and verify actual per-node disk footprints.

**Local M3-2 status:** **complete**. The real pack passed strict and post-publication verification for all four packages, with common identity, source digest, inventory, capabilities, physical sizes, and no staging residue recorded in `2026-11-29-m3-2-local-pack-report.md`. Node ingestion and distribution remain open until maintenance mode explicitly ends. Real numerical/operator correctness remains Task 3.

---

### Task 3: Build the Unsharded TTDD Correctness Reference & Fused Metal Kernels (24 GB MacBook)

**Node1 reference update (2026-11-30):** BLOCKED. Under the explicit node1 task authorization, strict geometry, direct SSDAI streaming, FP16/FP32 state containers, routing/argmax, trace support, pinned raw tokenization, CLI parsing, and a fail-closed runner skeleton are implemented and tested. Composed model operators and `forward` remain blocked; no model correctness or 32K parity is claimed. See `.superpowers/sdd/2026-11-28-implementation-plan/task-unsharded-reference-report.md`.

**Files:**
- Create: future `MetalBackend` and `TTDDReference` targets + tests

- [ ] Target the **24 GB MacBook** explicitly (unsharded 8-bit dense `4.90 GiB` + 32K FP16 state `1.07 GiB` = `5.97 GiB` exceeds an 8 GB node's zero-swap envelope).
- [ ] Implement Qwen 3.8 geometry, V3 Metal-native weight reader, and Metal kernels:
  - Affine group-64 Q8/Q4 decode GEMV and prefill GEMM (including inline tile layout).
  - **Fused 10-expert-in-one-grid Metal Q4 GEMV** (`gate+up` register SwiGLU + weighted `down` accumulation) validated against un-sliced single-expert reference for both `192`-channel and `128`-channel slices.
  - GDN with **per-head `[128]` RMSNorm**, QSA/indexer with **finalized-block raw key eviction**, both HC read/write transitions, PLE, on-demand embedding, LM head, sampling, and stopping.
- [ ] Match Task 1's frozen FP16-state reference outputs and discrete decisions at 32K with predeclared numerical tolerances and stable tie-breaking.
- [ ] Qualify **KV8** separately against FP16 state (numerical error, router/QSA decision margins, generated quality, state bytes, speed).
- [ ] Stop if the unsharded reference or fused sliced-expert kernel fails parity before moving to multi-node execution.

---

### Task 4: Build and Prove the Uniform `10 KiB` Swift/Darwin Data Plane

**Files:**
- Create: future `Transport` target + tests + loaded cluster microbenchmark

- [ ] Implement persistent TCP connections over the four direct `10.44.x.x` Thunderbolt 4 links (`TCP_NODELAY`, `SO_NOSIGPIPE`, 4 MiB buffers, preallocated 64-byte-aligned frame pools, length-bounded framing, `ClusterIdentity` hash handshake, dedicated high-priority POSIX/GCD I/O threads).
- [ ] Implement the **Uniform Bidirectional 2-Hop Ring Collective** (the only core collective primitive needed in V3):
  - `10 KiB` FP32 dense & MoE block-output all-reduce (fixed rank `0, 1, 2, 3` order).
  - `10 KiB` embedding broadcast, `5 KiB` PLE row all-gather, `8 B` greedy `(logit, token_index)` argmax, and separately tested sampled-decode logits/token broadcast.
- [ ] Test fixed accumulation determinism, malformed frames, duplicate frames, timeout, disconnect, and partial read/write abort handling.
- [ ] Verify production `Transport` achieves **≤ 17–18 ms/token** loaded p99 for `96 × 10 KiB` BI 2-hop all-reduces + embed/PLE/argmax under concurrent 4-reader cold NVMe (`544/816 KiB` slices) + Metal GEMV load across all 4 nodes.

---

### Task 5: Implement and Gate One Real Hybrid Layer (GDN + QSA + 4-Way Sliced MoE)

**Node1 backend review update (2026-11-30):** Synthetic/real-packer tests now cover complete ordered 16-row Q8 assembly, transactional expert-cache bytes through post-load failure, finalized+pooled/ragged QSA indexing with checkpoints, and exact fixed-FP16 multi-step PLE state. These are not real-model layer evidence. Node distribution, Task 3 32K parity, the real GDN/QSA layer comparisons and loaded timing below remain open. See `2026-11-30-node1-distributed-backend-review.md`.

**Files:**
- Create: future `TTDDDistributed` layer-scheduler target + tests

- [ ] Shard one real GDN layer (4 K-heads, 12 V-heads/node, **local per-head `[128]` RMSNorm**, one `10 KiB` BI 2-hop all-reduce) and one real QSA layer (6 Q-heads/node, pairwise KV0/KV1, replicated indexer with finalized-block raw key eviction, one `10 KiB` BI 2-hop all-reduce).
- [ ] Implement both explicit HC read/write transitions (`attn_hc`, `mlp_hc`) and verify layer-1 PLE `5 KiB` row gather + replicated projections/conv.
- [ ] Implement synchronized global cache lookup + **4-reader `F_NOCACHE` NVMe slice streaming** (`544/816 KiB`) overlapped with GPU execution of cached hits, followed by **fused 10-expert Metal Q4 GEMV** + **fused 4-way sliced shared expert** + **one `10 KiB` BI 2-hop MoE all-reduce**.
- [ ] Compare all intermediate tensors, router top-10 (with margin/tie reporting), QSA selections, and outputs against Task 3 across varied seeds and cache states.
- [ ] Measure slowest-node loaded layer time (GPU busy, exposed SSD, ring comm, idle gaps) and verify the 48-layer projection matches the V3 Phase A target (`~120 ms/token` / `~8.2 tok/s` demand-only) before building the full 48-layer stack.

---

### Task 6: Complete 48-Layer V3 Phase A Runtime & Bounded 32K Session State

**Files:**
- Create: future `Runtime` (model runner, synchronized global cache, session-state store, checkpointing, CLI) + tests

- [ ] Compose all 48 layers with demand-grown 32K state (`≤ 256 MiB/node` KV8 + pooled-only indexer + sharded GDN + PLE conv), on-demand SSD `embed_tokens`, final HC mixing, vocabulary-sharded LM head, greedy argmax, and separately qualified sampled decode. Stopping must include both token IDs `248046` and `248044`; PLE EOS alone is insufficient.
- [ ] Implement chunked distributed prefill for GDN/QSA/PLE, per-position sparse selection, batched sliced-expert prefill GEMM, and exact state handoff to decode; validate against sequential Task 3 oracle across 32K and record TTFT and peak memory.
- [ ] Implement cancellation, coordinated teardown, full-state checkpoint/restore (KV + indexer + GDN + HC + PLE), and clean link/node failure abort without duplicate recurrent updates.
- [ ] Verify **every node's physical footprint stays ≤ 3.8 GiB** with **`vm.swapusage` = 0 sustained paging** in both prefill and decode, with `~2,035–2,345` global sliced experts cached (`1.31–1.51 GiB/node`).
- [ ] Benchmark **V3 Phase A** demand-only runtime on frozen prompts (`~8.1–8.3 tok/s` expected) with complete GPU/SSD/network/memory/I/O ledgers.

---

### Task 7: V3 Phase B Latency Hiding / MTP & 10+ tok/s Release Qualification

**Files:**
- Create: predictive prefetch / MTP modules, performance reports, frozen golden results, runbook

- [ ] **Phase B1 — Cross-Layer Predictive SSD Prefetch:** Predict next-layer top-k misses during layer `l`'s compute/comm and prefetch their `544–816 KiB` slices on idle NVMe queues across all 4 nodes in parallel; retain only if it delivers a verified net drop in exposed SSD (target: ≥ 35% hidden → ≥ 10.4 tok/s) under the ≤ 3.8 GiB zero-swap cap with bit-identical outputs.
- [ ] **Phase B2 — Qwen 3.8 MTP Speculative Decoding (Execution Open):** The separate 31-tensor BF16 artifact has been integrated into a verified 1,110-tensor SSDAI clone and four `present_packed` packages. Deterministic MTP-only overlays now bind to the verified base package identities and avoid base payload duplication; see `2026-11-30-mtp-overlay.md`. Existing base packages remain `absent_unavailable`. Implement official draft dataflow and separate draft state, starting with `K = 1` correctness before qualifying `K = 2–3` with lossless rejection sampling. `phaseB2Ready` remains false and no speed claim is allowed.
- [ ] Evaluate **S3-FIFO / TinyLFU** vs **LRU**, **KV4** vs **KV8**, and optional **on-disk co-activation ordering** one variable at a time under alternating A/B runs with identical prompts and thermals.
- [ ] Run full qualification matrix: cold- and warm-cache prompt sets, long prefill, 32K decode, repeated sessions, and single-link/node failure recovery.
- [ ] Accept the **10+ decode tok/s** gate only when sustained post-warmup throughput **≥ 10.0 tok/s** passes **all correctness and ≤ 3.8 GiB zero-swap memory gates in the same configuration**. If any gate falls short, publish the exact measured ceiling and dominant bottleneck rather than weakening any gate.
