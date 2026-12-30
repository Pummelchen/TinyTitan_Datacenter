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
V3/
  README.md                 this file
  DESIGN.md                 V3 packing/distribution/runtime plan, gates, estimates
  TASK_PLAN.md              detailed phased task plan with timing/quality targets
  MEASUREMENTS.md           fresh 4-node component timings
  V1/Sources/               copied V1 production engine modules
  V1/Tests/                 V1 tests
  V2/Sources/               copied V2 engine/packer/ring/shader modules
  V2/Tests/                 V2 tests
  docs/                     selected source design/reference documents
  tools/                    selected conversion, packing, ring and qualification tools
```

Copied modules keep their original table-of-contents layout so they can be compared directly with the current V1/V2 sources. See `V3/SOURCES.md` for the exact copy list.

## Status

Planning and source consolidation only. No V3 engine is implemented or claimed qualified yet. Phase 0 objectives and go/no-go gates are in `DESIGN.md`.
