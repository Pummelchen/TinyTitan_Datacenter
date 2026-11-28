# TTDD Distributed Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Build and measure a clean-sheet four-node Qwen 3.8 Flash Next runtime, with 10+ correct single-stream decode tok/s as the performance gate.

**Architecture:** Tensor/head-shard dense operators, assign whole routed experts to local SSDs, partition PLE heads, and use deterministic Thunderbolt ring collectives. Every node participates in every layer; there is no serial layer pipeline.

**Tech Stack:** Swift 6.4, Metal, Darwin/POSIX networking, SSDAI-compatible verified source installs, Python 3 standard-library benchmark tools.

**Spec:** `docs/redesign/2026-11-28-distributed-engine-design.md`

## Global Constraints

- TT is single-Mac TinyTitan; TTDD is TinyTitan Datacenter.
- Engine implementation was authorized on 2026-11-29, beginning with source-independent foundations. The architecture remains proposed; model-dependent work still requires a completed, verified source install.
- Every project path on a node must be contained under `~/Downloads/TTDD`.
- Do not use `legacy/pre-redesign/` as the new runtime base.
- Never download, convert, move, or delete a model merely to make a gate pass.
- Do not interrupt TT's active conversion. Use only a completed, verified source install.
- One model-using process at a time per machine. Check memory pressure and running processes before each model run.
- Preserve model quality and deterministic discrete decisions; do not recapture goldens to hide a mismatch.
- Report the slowest node and complete per-token timing, memory, and I/O ledgers.

## Review Focus

- A package with equal bytes but incompatible tensor ownership: validate global tensor coverage and operator-local shapes in Task 2.
- Tensor-parallel floating-point reassociation: compare numerics and top-k/discrete decisions in Tasks 3 and 5.
- Missing or misordered residual transitions: test both HC read/write pairs and routed-then-shared addition in Task 5.
- An incomplete token loop: test embedding, final HC mixing, logits, sampling, and next-token broadcast in Tasks 4 and 6.
- A fast idle network that collapses under SSD/GPU load: benchmark collectives under concurrent load in Task 4.
- KV-only state migration or recovery: include GDN, QSA, HC, and PLE state in Task 6.
- A throughput win caused by paging or warm-cache contamination: use cold traces and physical-memory checks in Task 7.

---

### Task 1: Freeze the source model and routing evidence

**Files:**
- Create: `docs/redesign/model-source-receipt.md`
- Create: `benchmark/qwen38_routing_trace.py`

- [ ] Confirm the TT conversion has finished and repack it into a completed, verified SSDAI install using TT's operator-approved process.
- [ ] Record source checkpoint identity, SSDAI receipt, tensor counts, byte counts, quantization recipe, tokenizer hashes, and TT reference commit.
- [ ] Confirm the restored TT Qwen route can actually serve the install; if it cannot, use the approved Python/reference runner instead of claiming a TT baseline.
- [ ] Capture frozen representative prompts, reference outputs, top-k expert traces, n-gram row IDs, and sparse-attention decisions at 32K.
- [ ] Measure per-layer expert popularity, owner balance under four disjoint 128-expert ranges, and cache hit curves without changing the model.
- [ ] Commit the receipt, traces, and benchmark only after validating their schemas and reproducibility.

### Task 2: Define and verify the four-package format

**Files:**
- Task 2A created `docs/redesign/2026-11-29-package-format.md`, `Package.swift`, `Sources/TTDDCore/`, `Sources/TTDDPackage/`, and their test targets.
- The deterministic packer, verified source receipt, payload verification, resume behavior, and real package measurements remain future Task 2 work.

- [ ] Specify cluster/node manifests, tensor ownership, range alignment, payload digests, format versions, source receipt, and resume semantics.
- [ ] Implement a deterministic packer that reads the verified source once and emits four node packages under `~/Downloads/TTDD/models/qwen38-flash-next-hybrid/`.
- [ ] Test exact global coverage: every source tensor/table range is accounted for once unless the design explicitly replicates it.
- [ ] Test equal ownership, expert alignment, PLE prime boundaries, shape divisibility, KV-head exceptions, and package hash stability.
- [ ] Test interruption/resume and reject missing, duplicate, overlapping, misplaced, or corrupted payloads.
- [ ] Measure actual per-node package bytes and adjust only the documented balancing policy if packages differ materially.

### Task 3: Build an unsharded TTDD correctness reference

**Files:**
- Create: future `TTDDCore`, `TTDDMetal`, and reference executor targets plus tests.

- [ ] Implement the completed Qwen geometry and hybrid-weight reader with FP16 reference state and without any cluster path.
- [ ] Validate every operator independently: affine 4/8-bit decode GEMV and prefill GEMM, GDN, QSA/indexer, both HC read/write transitions, PLE, routed/shared MoE, embedding, LM head, sampling, and stopping.
- [ ] Match Task 1's fixed FP16-state outputs and discrete decisions at 32K before adding sharding; predeclare numeric tolerances and stable tie behavior.
- [ ] Qualify KV8 separately against the FP16-state reference for operator error, decision margins, generated quality, state bytes, and speed. Do not assume bitwise equality across different formats.
- [ ] Record single-node M2/M3 time and memory ledgers, separating GPU busy, SSD wait, host planning, and idle gaps.
- [ ] Stop if the unsharded executor is not correct; distribution cannot debug an incorrect reference.

### Task 4: Prove the Swift/Metal data plane

**Files:**
- Create: future transport/protocol targets, collective microbenchmarks, and tests.

- [ ] Implement persistent bounded framing on the four direct Thunderbolt links with protocol/model/topology authentication by hash and explicit failure reporting.
- [ ] Reproduce the Python baseline in Swift for 5–100 KiB request/reply payloads; report median, p95, p99, and outliers.
- [ ] Implement deterministic dense ring all-reduce for the 2560-wide block output and both one-way expert-contribution candidates: rotating reducer and sparse ring all-gather.
- [ ] Assert that replicated routing starts owner-local work without remote activation requests; test every top-k ownership pattern, fixed reduction order, malformed geometry, duplicate frames, timeout, disconnect, and partial-write handling.
- [ ] Benchmark 84 dense collectives (48 block outputs plus 36 GDN norm scalars) plus 48 expert exchanges per synthetic token under concurrent expert-sized SSD reads and Metal work. Add the PLE row gather, embedding, logits/sampling, and next-token exchanges to the full token model.
- [ ] Select an exchange only from loaded per-layer results; reject the schedule if nonoverlapped communication leaves no credible 100 ms/token path.

### Task 5: Implement and gate one real hybrid layer

**Files:**
- Create: future distributed operator and layer-scheduler targets plus tests.

- [ ] Shard one GDN and one QSA layer with local state, exact head boundaries, one block-output collective, and explicit attention/MoE HC read/write transitions. GDN must all-reduce its global V-output sum of squares before local RMS normalization and output projection.
- [ ] Test GDN normalization against a full-width oracle; never normalize each local head shard independently. Treat post-projection norm scaling as a separate numerics-qualified optimization, not the baseline.
- [ ] Add disjoint routed experts, local aligned reads, Metal slot ownership, and the selected expert exchange without remote activation requests.
- [ ] Add the partitioned PLE table, its 5 KiB row all-gather, replicated PLE projections, and shared-expert ownership; verify token-derived row IDs and full-input nonlinear gating.
- [ ] Verify routed slots are summed first and the scalar-gated shared output is added exactly once at the reference point before MoE HC write; a shared result must not become an eleventh routed slot.
- [ ] Replicate HC input mixing and QSA indexer work; verify their full-input dependencies occur before the block, not in the later dense collective.
- [ ] Compare all local tensors, router top-k with margin/tie reporting, QSA selections, and output against Task 3 over varied seeds and cache states.
- [ ] Measure loaded layer time on every node, including all exposed waits and the ring hop that finishes last.
- [ ] Extrapolate only with a labeled schedule model. If 48 layers cannot plausibly fit 100 ms, revise the architecture before building the full runtime.

### Task 6: Complete 48 layers and bounded session state

**Files:**
- Create: future model runner, session-state store, checkpointing, and CLI targets plus tests.

- [ ] Compose all 48 layers with per-slot GDN/QSA/HC/PLE state and demand-grown 32K storage.
- [ ] Implement chunked distributed prefill for GDN/QSA/PLE, per-position sparse selection, routed-expert union/batching, and exact state handoff to decode.
- [ ] Compare prefill against the sequential oracle at chunk boundaries and across 32K; record peak memory, time to first token, and a usability limit before final composition is accepted.
- [ ] Add owner-broadcast input embedding, final HC mixing, vocabulary-ranged LM-head logits, greedy global argmax with token-index tie-break, and a separately tested sampled-decode/token-broadcast path.
- [ ] Implement cancellation and coordinated run teardown. Test empty, one-token, 32K-boundary, stop-string, cancellation, and repeated-session cases.
- [ ] Test checkpoint/restore of every state component; a KV-only checkpoint is invalid.
- [ ] Prove clean abort and restart after each link/node failure without applying a recurrent update twice.
- [ ] Verify every node's physical footprint is at most 4 GiB in both prefill and decode, with no sustained paging; tune cache only within that envelope.

### Task 7: Optimize only measured bottlenecks and qualify the release

**Files:**
- Create: performance reports, frozen golden results, release/runbook documentation, and benchmark configurations.

- [ ] Build release once and alternate candidate/default runs under identical prompts and thermal conditions.
- [ ] Tune hot-expert capacity, prefetch, command-buffer grouping, and exchange overlap one variable at a time; retain only quality-preserving measured wins.
- [ ] Test KV4 separately against KV8 for output quality, state bytes, and end-to-end speed.
- [ ] Run cold- and warm-cache prompt sets, long prefill, 32K decode, repeated sessions, and all-node failure cases.
- [ ] Accept the performance target only with at least 10 decode tok/s sustained after warm-up and all correctness/memory gates green.
- [ ] Document exact commands, commit, package hashes, node topology, timings, memory, I/O, and every protocol deviation. If the target is not reached, publish the measured ceiling and remaining bottleneck rather than weaken the gate.

## Task audit

The sequence separates source conversion, package correctness, unsharded numerics, transport, one-layer feasibility, full state, and optimization so a failure identifies the responsible subsystem. No task assumes model availability, TT serving support, a specific expert-exchange winner, or 10 tok/s. Engine implementation was authorized on 2026-11-29; Task 2A supplies only source-independent manifest and ownership foundations. Model distribution is Task 2, and model-dependent correctness remains gated on the completed, verified source install.
