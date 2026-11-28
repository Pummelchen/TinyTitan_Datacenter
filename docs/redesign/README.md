# TTDD redesign documents

Current state: planning and hardware characterization only. No replacement engine has been implemented.

1. [Four-node measured baseline](2026-11-28-four-node-baseline.md) — Thunderbolt topology/throughput/latency, cold SSD reads, Metal bandwidth, and model-conversion status.
2. [Proposed distributed engine architecture](2026-11-28-distributed-engine-design.md) — hybrid dense/expert/PLE partitioning, memory and communication schedules, correctness and performance gates.
3. [Staged implementation plan](2026-11-28-implementation-plan.md) — source verification, four-package format, unsharded reference, loaded transport tests, one-layer feasibility, prefill/decode, and release qualification.
4. [Architecture audit](2026-11-28-architecture-audit.md) — dependency, numerics, token-loop, memory, distribution, and evidence-label corrections with remaining blockers.

The architecture and 10+ tok/s target are proposals to validate, not achieved results. Engine implementation requires separate authorization. Microbenchmark sources and accepted raw results are under `benchmark/`.
