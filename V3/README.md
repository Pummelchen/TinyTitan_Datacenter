# TTDD V3

Clean workspace for the V3 Mistral 5 Nano four-node decode plan.

## Purpose

V3 combines the proven parts of the two prior engines:

- **V1 (`Mistral5Nano` runtime)** — rank-channel-sliced (TP4) routed experts, adaptive expert cache, prompt-expert shielding, tested decode/MTP kernels, measured 0% lossless cold decode ~12.14 tok/s (warm ~14–17 tok/s).
- **V2 (`TTDDv2` + `MetalBackendV2` + `TB4NetC`)** — compressed Q8_G32 trunk, HOBBIT-2D32 / Bimodal latent MoE, multi-segment NEON top-8 and CPU Q8 lm_head assist, super-jumbo raw-L2 polled ring, and the measured component benchmarks.

V2's throughput failure was traced to packing/cache policy and per-layer pipeline stalls, not the M2 kernels or SSD itself:

- Expert data is already TP4 rank-sliced (node contents differ), but V2 stores duplicate hot/tail copies (`9.214 GiB/node` vs `7.819 GiB/node` deduplicated) and statically pins 2,688 top-96 slots (66–75% holdout coverage) while leaving only 370 dynamic T1 slots, producing ~80% real hit rate and 47–87 NVMe misses/step.
- V3 keeps rank-sliced experts, deduplicates packing, replaces static pinning with V1-style full adaptive wired/POSIX expert caching, and builds the runtime around the measured V2 kernels/ring with V1-proven scheduling.

## Layout

```text
V1/                         original TTDD (V1) source snapshot and tests
V2/                         failed V2 project source snapshot and tests
V3/                         self-contained V3 Swift package
  Package.swift             V3-only package manifest (V3 engine + packer + V3 tests)
  Package.resolved
  README.md                 this file
  DESIGN.md                 V3 packing/distribution/runtime plan, gates, estimates
  TASK_PLAN.md              detailed phased task plan with timing/quality targets
  MEASUREMENTS.md           fresh 4-node component timings
  RESULTS.md                measured V3 implementation status, passing gates, and gaps
  SOURCES.md                V3 source inventory
  Sources/                  V3 engine, packer, and all V1/V2-derived modules V3 links against
  Tests/TTDDv3Tests/        V3 hardware probes, quality gates, and unit tests
  docs/                     selected source design/reference documents
  tools/                    selected conversion, packing, ring and qualification tools
```

The V1 and V2 snapshots are archived at the repository top level. `V3/` contains
the active, self-contained V3 package; build it from `V3/` with `swift build`.

## Status

V3 implementation work is in `V3/Sources/TTDDv3` + `V3/Sources/TTDDv3Packer` with tests in `V3/Tests/TTDDv3Tests`. The deduplicated packer gate (`V3-T0.1`) passes on all four nodes: 8,395,948,032 B/node, `14,336 × 24 B` directory, exact slice parity, 21.7–29.3 s pack time. Adaptive cache changes are implemented. K0 throughput targets are **not yet met**; see `RESULTS.md` for clean four-node timings and the measured event-serialized kernel-launch bottleneck (40-block compute overlaps to ~45 ms un-evented, but ~300 ms with 100 MTLSharedEvent stage barriers).
