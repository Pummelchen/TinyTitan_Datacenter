# TTDD redesign documents

Current state: the distributed architecture remains proposed (currently **V2**, 2026-11-29). Source-independent `TTDDCore` and `TTDDPackage` manifest/ownership foundations are implemented; no model packer, transport, Metal backend, executor, or verified model package exists.

## Current (V2 — 2026-11-29)

1. [Plan V2 empirical audit and four-node benchmarks](2026-11-29-plan-v2-audit-and-benchmarks.md) — reversal of V1 `AUD-011` (GDN per-head `[128]` RMSNorm), live M2 Metal Q8/Q4 GEMV timings, loaded native Swift 4-node Thunderbolt ring collectives (bidirectional 2-hop compact ring), corrected symmetric cold NVMe measurements (`1.78 GiB/s` 2R), real Qwen 3.8 trace straggler analysis, 8 GB swap probe, and Task 2A validation gaps.
2. [Proposed distributed engine architecture (V2)](2026-11-29-distributed-engine-design-v2.md) — 48 dense + 48 compact expert bidirectional 2-hop collectives, symmetric 2-reader NVMe, on-disk buddy/full expert replication with deterministic load-balanced evaluator election, phased predictive prefetch / MTP path to 10+ tok/s, and ≤ 3.6–3.8 GiB zero-swap footprint.
3. [Staged implementation plan (V2)](2026-11-29-implementation-plan-v2.md) — updated Tasks 1–7 incorporating Task 2A.1 hardening, 24 GB MacBook Task 3 target, bidirectional 2-hop transport, Phase B straggler elimination, and Phase C latency hiding / MTP qualification.
4. [Package format foundations](2026-11-29-package-format.md) — canonical JSON, digest domains, verification states, ownership/replication, deterministic assignments, and path containment (Task 2A).

## Superseded / Historical (V1 — 2026-11-28)

5. [Four-node measured baseline (V1)](2026-11-28-four-node-baseline.md) — initial Thunderbolt topology/throughput/latency, Python SSD reads (later found affected by UBC write pollution in V2 audit), Metal copy bandwidth, and conversion observation.
6. [Proposed distributed engine architecture (V1)](2026-11-28-distributed-engine-design.md) — superseded by V2.
7. [Staged implementation plan (V1)](2026-11-28-implementation-plan.md) — superseded by V2.
8. [Architecture audit (V1)](2026-11-28-architecture-audit.md) — V1 review corrections (`AUD-011` later reverted in V2 audit).
9. [Pre-redesign retirement note](2026-11-28-pre-redesign-retirement.md) — archival record of `legacy/pre-redesign/`.

The V2 architecture and 10+ tok/s target are proposals to validate, not achieved results. Implementation was authorized on 2026-11-29, but model-dependent execution still requires a completed, verified source install. Microbenchmark sources and accepted raw results are under `benchmark/`.
