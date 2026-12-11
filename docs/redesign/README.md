# TTDD redesign documents

Current state: `main` is `e79eb123`. Read **[the 2026-12-11 main state reconciliation](2026-12-11-main-state-reconciliation.md)** first — it records the four undocumented 2026-12-09/10 commits, the corrected ticket-sync default, the deployed-binary identity, the CLI cache-capacity defaults, and what is currently unmeasured. The [2026-12-02 status](2026-12-02-current-status.md) remains the qualified-evidence baseline for M0–M4. Its 2.392 tok/s / 4,070 MiB K=0 ledger on `a65d519f` is a historical baseline, not the current result; the current qualified single-stream TP4 decode result is **11.31–11.37 tok/s** (paired candidate peak **11.38**) at the safe 3,392 budget (4,070 dual-stride slots/node) with the 2,500 µs BPF receive-spin default, exact output, and zero new swap; exact five-token reference parity through EOS is separately qualified. Checkpoint/resume, KV8 qualification, persistent OpenAI serving, and Metal I/O are implemented. **MTP is dropped:** every measured K=1/K=2/K=3 configuration was slower than K=0 (matched 2,240-slot sweep: K=0 2.273/2.386, K=1 1.083, K=2 1.055, K=3 0.912 tok/s, all exact and zero-swap); the code and historical measurements remain. The intermittent source-loss START failure is root-caused and physically recovered (`2845feb2`). M5 remains open for complete ANE prefill integration, the 12 / 14 / 20 tok/s single-stream decode targets, and sustained 32K ≥20 tok/s qualification.

## Current (V3 — 2026-11-29)

- **[Main state reconciliation (2026-12-11)](2026-12-11-main-state-reconciliation.md)** — the four undocumented 2026-12-09/10 commits, corrected ticket-sync default, deployed-binary identity, CLI cache-capacity defaults, unmeasured items, and open decisions.
- **[Authoritative current status](2026-12-02-current-status.md)** — published runner, physical A/B evidence, integrated test state, and ordered qualification gates.
- **[Host, kernel, ring, and MTP findings](2026-12-09-host-kernel-ring-findings.md)** — ring p50/p99 and zero errors, GDN/QSA variant results, router/ MoE fusion A/B, MTP dropped decision.
- **[Prompt TTFT, prefill, and decode recording](2026-12-08-prompt-ttft-recording.md)** — receipted node1 release, 64-token prompt: 6.157 s TTFT, 6.085 s prefill (10.52 tok/s), 9.80 tok/s decode at 4,070 slots.
- **[Media input qualification](2026-12-08-media-input-qualification.md)** — 75/75 corpus files (JPEG/PDF/MP4) through the Metal vision tower, GPU/CPU parity 1.08e-5, 486 MiB peak, sidecar extraction and serving fixes.
- **[TB4Net ring verification](2026-12-07-tb4net-verification.md)** — four-node payload, traffic, unit-suite, probe, and 1 GiB saturation matrix at `0e53730a`, including the large-message retransmission and direct-duplex startup limits.
- **[TB4Net raw-L2 regression and layered probe](2026-12-07-tb4net-layer-probe.md)** — current post-reboot handshake failure, C-level staged probe, negative A/B results, and remaining privileged recovery gate.
- **[Swift UDP/TCP Thunderbolt diagnostic](2026-12-07-swift-ip-transport-matrix.md)** — standalone four-link request/response controls, build/run commands, and measured pass/fail matrices.
- **[TB4Net fixed-source saturation verification](2026-12-07-tb4net-saturation-verification.md)** — C/Swift small-message and 1 GiB bidirectional results, exact hashes, recovery counts, and the remaining `bench-ring` failure.
- **[Four-node qualification](2026-12-02-four-node-qualification.md)**, **[decode measurement](2026-12-02-decode-measurement.md)**, and **[ANE prefill](2026-12-02-ane-prefill.md)** — physical prompt regression, 32K measurement contract, and the first rank-local ANE projection.
- **[GDN arithmetic evidence](2026-12-02-gdn-arithmetic.md)** — Q/K exoneration and the RED/GREEN baseline-compatible decay/beta correction.

- **[Current four-node performance report](2026-11-29-current-node-performance.md)** — fresh CPU/RAM/GPU/ANE/SSD/TB4 measurements with repeated rounds, qualified ANE device plans, loaded ring contention, full-duplex throughput, thermals, memory, and accepted raw results.
- **[M3-2 packaging audit](2026-11-29-m3-2-audit.md)** — delivered-SSDAI parsing, lossless slicing, canonical identities, atomic publication, review findings, and real-pack evidence gate.
- **[M3-2 real local package report](2026-11-29-m3-2-local-pack-report.md)** — four verified real packages, inventory, identities, timing, actual physical sizes, and remaining gates.
- **[BF16 MTP integration report](2026-11-30-mtp-integration-report.md)** — verified 1,110-tensor source clone, four MTP-bearing packages, bounded-I/O failure/fix, unchanged inputs, and remaining execution gate.
- **[BF16 MTP-only overlay design and report](2026-11-30-mtp-overlay.md)** — deterministic base-bound overlays, strict cluster validation, CLI usage, exact original-byte coverage, and the unchanged execution gate.
- **[Fail-closed TB4 discovery](2026-12-01-tb4-discovery.md)** — hardware/interface, direct-route, MTU, topology, and peer-rank validation before production collectives.
- **[TB4Net integration design](2026-12-01-tb4net-import-design.md)**, **[implementation plan](2026-12-01-tb4net-import-plan.md)**, **[integration evidence](2026-12-01-tb4net-integration-report.md)**, and **[four-node measurements](2026-12-01-tb4net-cluster-report.md)** — source provenance, immutable TB4Net core, lossless in-memory message channels, production ring wiring, and physical-ring qualification.
- **[TB4Net latency investigation](2026-12-01-tb4net-latency.md)** — measured control-path bottleneck, rejected condition split, and evidence gates for pipelined START/DATA.
- **[Four-node weight integrity](2026-12-01-weight-verification.md)** — complete base/overlay source hashes and the node3 range repair.
- **[FP16 parity comparator gate](2026-12-01-fp16-parity-comparator.md)** — bounded 32K TT↔TTDD comparison surface, fixed tolerances, and separate KV8 qualification.
- **[Distributed one-layer CLI gate](2026-12-01-one-layer-gate.md)** — strict production bootstrap, exact observation mapping, coordinated failure handling, and the remaining real GDN/QSA/PLE gates.
- **[Node1 distributed backend review report](2026-11-30-node1-distributed-backend-review.md)** — real-packer Q8 assembly, transactional expert bytes, pooled/ragged QSA checkpoints, fixed-FP16 PLE, and the unchanged real-layer gates. Synthetic tests are not production-ready evidence.

1. [Plan V3 lossless SSDAI reshaping analysis and benchmarks](2026-11-29-plan-v3-reshaping-benchmarks.md) — 4-way group-64 tensor-sliced routed & shared experts (`192/192/128/128` rotated, zero re-quantization), live `node1` cold NVMe `544/816 KiB` 4R benchmarks (`1.62 GiB/s`), live fused 10-expert Metal Q4 GEMV (`70.94 GiB/s`), real trace straggler reduction (`2.05× → 1.10×`), and Metal-native packing.
2. [Proposed distributed engine architecture (V3)](2026-11-29-distributed-engine-design-v3.md) — 4-way sliced experts on `41.48 GiB/node` disk, uniform `96 × 10 KiB` bidirectional 2-hop ring all-reduces, fused 10-expert Metal Q4 GEMV, synchronized global cache, Phase A demand-only projection, and Phase B prefetch qualification. A separate 31-tensor BF16 MTP artifact and deployed base-bound overlays are verified; GPU draft loading/primitives exist, while real execution and speed qualification remain open.
3. [Staged implementation plan (V3)](2026-11-29-implementation-plan-v3.md) — updated Tasks 1–7 incorporating Task 2A.1 hardening & `SlicedExpertLayout`, deterministic V3 reshaping packer, 24 GB MacBook Task 3 fused-kernel reference, uniform `10 KiB` transport, and Phase B prefetch/MTP qualification.
4. [Detailed coding blueprint (V3)](2026-11-29-coding-plan-v3.md) — step-by-step Swift 6.4 implementation guide with exact `Package.swift` targets, binary tile/record layouts, 32-byte wire header, Metal kernel signatures, per-layer execution loop, trap checklist, and milestone test gates.
5. [Plan V2 empirical audit and four-node benchmarks](2026-11-29-plan-v2-audit-and-benchmarks.md) — foundational four-node measurements carried forward into V3 (reversal of `AUD-011`, loaded Swift BI 2-hop ring, M2 Q8 dense GEMV, symmetric cold NVMe, 8 GB swap probe, and Task 2A validation gaps).
6. [Package format foundations](2026-11-29-package-format.md) — canonical JSON, digest domains, verification states, ownership/replication, deterministic assignments, and path containment (Task 2A / 2A.1).

## Superseded / Historical (V2 & V1)

6. [Proposed distributed engine architecture (V2)](2026-11-29-distributed-engine-design-v2.md) — superseded by V3 (replaced buddy disk replication with 4-way group-64 sliced experts).
7. [Staged implementation plan (V2)](2026-11-29-implementation-plan-v2.md) — superseded by V3.
8. [Four-node measured baseline (V1)](2026-11-28-four-node-baseline.md) — initial Thunderbolt topology/throughput/latency, Python SSD reads (later found affected by UBC write pollution), Metal copy bandwidth, and conversion observation.
9. [Proposed distributed engine architecture (V1)](2026-11-28-distributed-engine-design.md) — superseded by V2/V3.
10. [Staged implementation plan (V1)](2026-11-28-implementation-plan.md) — superseded by V2/V3.
11. [Architecture audit (V1)](2026-11-28-architecture-audit.md) — V1 review corrections (`AUD-011` reverted in V2/V3).
12. [Pre-redesign retirement note](2026-11-28-pre-redesign-retirement.md) — archival record of `legacy/pre-redesign/`.

The current K=0 result is 2.392 warmup-excluded tok/s at a 256-token prompt; the sustained 32K 20+ tok/s target remains unachieved. Exact short-reference parity is complete, while final 32K correctness/performance and complete ANE prefill remain gated. Microbenchmark sources and accepted raw results are under `benchmark/`.
