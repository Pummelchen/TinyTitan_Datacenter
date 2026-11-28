# TTDD Distributed Engine Implementation Plan (V2)

> **Status:** Version 2 (2026-11-29). Supersedes [2026-11-28-implementation-plan.md](2026-11-28-implementation-plan.md) based on [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md). Engine implementation uses Swift 6.4 strict concurrency; Task 2A source-independent foundations are implemented, while Tasks 1, 2B, and 3–7 remain pending.

**Goal:** Build, verify, and measure a clean-sheet four-node Qwen 3.8 Flash Next runtime on 4× Mac mini M2 8 GB, qualifying **10+ correct single-stream decode tok/s** within a zero-swap **≤ 3.6–3.8 GiB/node** physical memory envelope.

**Architecture Spec:** [docs/redesign/2026-11-29-distributed-engine-design-v2.md](2026-11-29-distributed-engine-design-v2.md)

**Tech Stack:** Swift 6.4, Metal, Darwin/POSIX TCP (`TCP_NODELAY`, bidirectional 2-hop ring), `F_NOCACHE` 2-reader NVMe streaming, SSDAI-compatible verified source installs.

## Global Constraints

- **TT** = single-Mac TinyTitan; **TTDD** = TinyTitan Datacenter.
- Every project path on cluster nodes (`node1`–`node4`) must be contained under `~/Downloads/TTDD`.
- Do not use `legacy/pre-redesign/` as the new runtime base.
- Do not interrupt TT's active `prepare_qwen38.py --bits 4 --rest-8bit` conversion; use only a completed, verified source install for model-dependent tasks.
- One model-using process at a time per machine. Check `vm_stat`, `vm.swapusage`, and running processes before every model run.
- Preserve model quality and deterministic discrete decisions; never recapture goldens to mask a mismatch.
- Report slowest-node and complete per-token timing (GPU, exposed SSD, ring comm, host planning, idle gaps), memory (`phys_footprint`, `vm.swapusage`), and I/O ledgers.

---

### Task 1: Freeze the Verified Source Model and Routing Evidence

**Files:**
- Create: `docs/redesign/model-source-receipt.md`
- Create: `benchmark/qwen38_routing_trace.py`
- Update: `benchmark/ssd_bench.py` (or replace with native Swift cold NVMe benchmark)

- [ ] Confirm TT's `--bits 4 --rest-8bit` conversion completes and repack into a verified SSDAI install.
- [ ] Record checkpoint identity, SSDAI receipt, exact tensor/byte counts, quantization recipe (confirming `linear_attn.norm.weight: BF16 [128]` and `mtp.*` tensors), tokenizer hashes, and TT reference commit.
- [ ] Fix `benchmark/ssd_bench.py` (V2-AUD-004): open test file for writing with `F_NOCACHE` (preventing UBC pollution on 8 GB nodes) and add a native Swift preallocated-buffer 1R/2R benchmark verifying symmetric `~1.78 GiB/s` (2R) across `node1`–`node4`.
- [ ] Capture frozen representative prompts, reference outputs, top-10 expert traces, n-gram row IDs, and QSA sparse-attention selections at 32K (confirming TT's existing traces and adding fresh `--rest-8bit` traces).
- [ ] Measure per-layer straggler misses ($\sum_{l=0}^{47}\max_r \text{miss}_{l,r}$) for Phase A (1-copy disjoint) vs Phase B (2-copy buddy & 4-copy full on-disk replication with deterministic load-balanced election) and cache hit curves at 445–585 slots/node.
- [ ] Commit receipts, traces, and fixed SSD benchmark only after schema and reproducibility checks pass.

---

### Task 2: Harden Contracts (2A.1) and Build the Deterministic Four-Package Packer (2B)

**Files:**
- Update: `Sources/TTDDCore/`, `Sources/TTDDPackage/`, `Tests/TTDDPackageTests/`, `docs/redesign/2026-11-29-package-format.md`
- Create: future `TTDDPacker` target + CLI + tests

#### Task 2A.1 — Close V2-AUD-006 Validation Gaps (Source-Independent)
- [ ] Update `NodePackageManifest.validateCluster` to verify that every declared `physicalReplicas` rank contains a matching placement (`shape`, `logicalRange`, `authoritativeOwner`, `physicalReplicas`, `consumers`).
- [ ] Update `NodePackageManifest.validate` to reject duplicate or overlapping `(payloadPath, payloadRange)` intervals on the same node.
- [ ] Reject zero-length payload ranges (`ByteRange.length == 0`) for tensor placements.
- [ ] Reject duplicate `expertID`s in `RoutePlan.init(layer:expertIDs:)`.
- [ ] Harden `PackagePath` against `.` segments, trailing slashes, backslashes, and NUL bytes; add symlink-safe root-containment helper for the loader.
- [ ] Add `ExpertReplicationMode` (`disjoint`, `buddy2`, `full4`) and deterministic load-balanced evaluator-election unit tests preserving exact single-evaluator authority and original top-k slot order.

#### Task 2B — Deterministic Packer (Gated on Task 1 Source Install)
- [ ] Implement a deterministic packer reading the verified source once and emitting four self-contained node packages under `~/Downloads/TTDD/models/qwen38-flash-next-hybrid/<node-id>/`, supporting both Phase A (`disjoint`, `41.48 GiB/node`) and Phase B (`buddy2` `57.32 GiB/node` / `full4` `89.01 GiB/node`) replication modes.
- [ ] Enforce on-demand `embed_tokens` layout and record exact resident vs streamed byte totals, PLE prime boundaries, and MTP draft-head tensors.
- [ ] Verify exact global coverage, interruption/resume safety, SHA-256 payload receipts, and rejection of `synthetic`/`unverified`/corrupted packages in the loader.
- [ ] Measure ingestion speed (MacBook → `node1` via Tailscale/Ethernet → Thunderbolt ring redistribution) and record actual per-node disk footprints.

---

### Task 3: Build the Unsharded TTDD Correctness Reference (24 GB MacBook)

**Files:**
- Create: future `TTDDMetal` and `TTDDReference` targets + tests

- [ ] Target the **24 GB MacBook** explicitly (unsharded 8-bit dense `4.90 GiB` + 32K FP16 state `1.07 GiB` = `5.97 GiB` exceeds an 8 GB node's zero-swap envelope).
- [ ] Implement Qwen 3.8 geometry, hybrid weight reader, and Metal kernels: affine group-64 Q8/Q4 decode GEMV and prefill GEMM, GDN (with **per-head `[128]` RMSNorm**), QSA/indexer (with finalized-block raw key eviction), both HC read/write transitions, PLE, routed/shared MoE, embedding, LM head, sampling, and stopping.
- [ ] Match Task 1's frozen FP16-state reference outputs and discrete decisions at 32K with predeclared numerical tolerances and stable tie-breaking.
- [ ] Qualify **KV8** separately against FP16 state (error bounds, router/QSA decision margins, generated quality, state bytes, speed).
- [ ] **V2 Qualification Gate:** Qualify **4-bit HC `input_mix_weight_down/up`** vs 8-bit (testing whether the `303 MiB/node` RAM savings and `~4.3 ms/token` GPU savings preserve output quality and router parity).
- [ ] Stop if the unsharded reference does not pass parity before starting distributed execution.

---

### Task 4: Build and Prove the Production Swift/Darwin Data Plane

**Files:**
- Create: future `TTDDTransport` target + tests + loaded cluster microbenchmark

- [ ] Implement persistent point-to-point TCP connections over the four direct `10.44.x.x` Thunderbolt 4 links with `TCP_NODELAY`, `SO_NOSIGPIPE`, 4 MiB socket buffers, preallocated 64-byte-aligned frame pools, length-bounded framing, and `ClusterIdentity` hash handshake.
- [ ] Implement dedicated I/O threads for **Bidirectional 2-Hop Ring** collectives (not Swift cooperative pool):
  - Dense 10 KiB FP32 ring all-reduce (fixed rank `0,1,2,3` accumulation order).
  - Compact owned-slots expert all-gather (`~25–30 KiB/node`, zero unowned-slot padding, original top-k slot placement + separate ungated shared vector).
  - Outside-the-layer exchanges: PLE 5 KiB all-gather, embedding 10 KiB broadcast, greedy 8 B `(logit, token_index)` reduction, and sampled-decode logits/token exchange.
- [ ] Assert **zero remote activation requests** (replicated routing + deterministic evaluator election drive one-way contribution exchange only).
- [ ] Test every top-k ownership pattern (all-local, all-remote, Phase B replica-elected), fixed reduction order, malformed frame, duplicate frame, timeout, disconnect, and partial write/read recovery.
- [ ] Verify production `TTDDTransport` matches or beats the V2 audit benchmark (**≤ 19–20 ms/token** loaded p99 for 48 dense BI + 48 compact expert BI + embed/PLE/argmax under concurrent 2-reader cold NVMe + Metal GEMV load).

---

### Task 5: Implement and Gate One Real Hybrid Layer (GDN + QSA)

**Files:**
- Create: future `TTDDDistributed` layer-scheduler target + tests

- [ ] Shard one real GDN layer (4 K-heads, 12 V-heads/node, **strictly local per-head `[128]` RMSNorm** — zero GDN scalar collective, one 10 KiB BI 2-hop block-output all-reduce) and one real QSA layer (6 Q-heads/node, pairwise KV0/KV1, replicated indexer with finalized-block raw key eviction, one 10 KiB BI 2-hop block-output all-reduce).
- [ ] Implement both explicit HC read/write transitions (`attn_hc` and `mlp_hc`) and verify layer-1 PLE 5 KiB row gather + replicated projections/conv.
- [ ] Implement **2-reader `F_NOCACHE` NVMe streaming** into reusable 16 KiB-aligned Metal cache slots, overlapping cached-hit GPU execution with local miss SSD reads and compact BI 2-hop expert exchange.
- [ ] Verify routed slots reduce in original top-k order first and `sigmoid(shared_gate) * shared_out` is added once before MoE HC write.
- [ ] Implement and test both Phase A (disjoint owner) and Phase B (buddy/full on-disk replication + deterministic load-balanced evaluator election) on real layer weights.
- [ ] Compare all intermediate tensors, router top-10 (with margin/tie reporting), QSA selections, and outputs against Task 3 across varied seeds and cache states.
- [ ] Measure slowest-node loaded layer time (GPU busy, exposed SSD, ring comm, idle gaps) and project the 48-layer schedule before proceeding to Task 6.

---

### Task 6: Complete 48-Layer Runtime, Bounded Session State, and Phase B Straggler Elimination

**Files:**
- Create: future `TTDDRuntime` (model runner, session-state store, checkpointing, CLI) + tests

- [ ] Compose all 48 layers with demand-grown 32K state (`≤ 256 MiB/node` KV8 + pooled-only indexer + sharded GDN + PLE conv), on-demand SSD `embed_tokens`, final HC mixing, vocabulary-sharded LM head, greedy argmax, and separately qualified sampled decode.
- [ ] Implement chunked distributed prefill for GDN/QSA/PLE, per-position sparse selection, routed-expert union/batching, and exact state handoff to decode; validate against sequential Task 3 oracle across 32K and record TTFT and peak memory.
- [ ] Implement cancellation, coordinated teardown, full-state checkpoint/restore (KV + indexer + GDN + HC + PLE), and clean link/node failure abort without double-applying recurrent updates.
- [ ] Verify **every node's physical footprint stays ≤ 3.8 GiB** with **`vm.swapusage` = 0 sustained paging** in both prefill and decode.
- [ ] Benchmark Phase A (`~5.2 tok/s` target) and Phase B (`buddy2`/`full4` on-disk replication + load-balanced election, `~8.1–8.5 tok/s` target) on frozen prompts with complete timing, memory, and I/O ledgers.

---

### Task 7: Phase C Latency Hiding / Amortization and 10+ tok/s Release Qualification

**Files:**
- Create: prefetch / MTP modules, performance reports, frozen golden results, runbook

- [ ] **Phase C1 — Cross-Layer Predictive SSD Prefetch:** Implement next-layer miss prediction/prefetch on idle NVMe queues during layer `l`'s compute/comm; retain only if it produces a measured net reduction in exposed SSD wait under the ≤ 3.8 GiB zero-swap cap without altering outputs.
- [ ] **Phase C2 — Qwen 3.8 MTP Speculative Decoding:** Wire the checkpoint's `mtp.*` draft head to verify `K = 3–4` tokens per streamed-expert pass with lossless target-distribution verification; benchmark net tok/s and verify exact quality parity.
- [ ] Evaluate **KV4** vs **KV8** and **S3-FIFO/TinyLFU** vs **LRU** one variable at a time under alternating A/B runs with identical prompts and thermals.
- [ ] Run full qualification matrix: cold- and warm-cache prompt sets, long prefill, 32K decode, repeated sessions, and single-link/node failure recovery.
- [ ] Accept the **10+ decode tok/s** gate only when sustained post-warmup throughput ≥ 10.0 tok/s passes **all correctness and ≤ 3.8 GiB zero-swap memory gates in the same configuration**. If the ceiling falls short, publish the exact measured ceiling and dominant bottleneck rather than weakening any gate.
