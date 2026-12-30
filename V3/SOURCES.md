# V3 copied source inventory

Copied from the current repository at commit `07cca5a2` (plus the existing V1/V2 working files in `Sources/`).

## V1 reference engine

`V3/V1/Sources/`

- `Mistral5Nano/` — proven Mistral 5 Nano runtime: adaptive expert cache/residency, decode/prefill block executors, batch 2/4/8 kernels, MTP, DKV, tokenizer, serving integration.
- `MetalBackend/` — V1 Metal shader backend and pipelines.
- `Package/` — model geometry, `SlicedExpertLayout` / TP4 ownership, MXFP4 codec, manifests.
- `Core/` — shared model/core types.
- `Runtime/` — V1 distributed runtime, expert caches, LZMESH/Q3 stores, speculative tree/MTP helpers.
- `Packer/` — V1 packer and V3 sliced-layout packing reference.
- `CLI/` — V1 serving/CLI integration reference.

`V3/V1/Tests/`

- `Mistral5NanoTests/` — V1 kernel/model/cache/API/MTP/serving tests.

## V2 reference engine

`V3/V2/Sources/`

- `TTDDv2/` — V2 runner, `V2PolledRingEngine`, `V2S3FIFOExpertCache`, `V2LookaheadStreamer`, `V2AdaptiveWaveEngine`, `V2MacroBlockExecutor`, `V2ArtifactLoader`, MTP/Tree execution, and NEON CPU wrapper declarations.
- `MetalBackendV2/` — Q8_G32 linear GEMV/MMA shaders, Bimodal Latent MoE shaders, Tree-GDP/Sparse-MQA shaders, shader library.
- `TTDDv2Packer/` — V2 artifact writer/formats and packer.
- `TB4NetC/` — raw-L2 super-jumbo ring C implementation, header, and `TTDDCPUQ8.c` NEON helpers.
- `TB4NetSwiftC/`, `TB4NetSwift/` — ring Swift/C bridges.
- `TTDDMemoryBandwidth/` — memory bandwidth measurement target.

`V3/V2/Tests/`

- `TTDDv2Tests/` — V2 hardware/kernel/ring/MTP/throughput/quality tests.

## Selected reference docs

`V3/docs/`

- V1 Mistral runtime/design/ceiling/performance/quality-ladder/cache closure docs.
- V2 architecture, M2 calibration/M3 timing, and M4.1 handover docs.

## Selected tools

`V3/tools/`

- Mistral conversion, Nano lockstep/Shared-KV verification, V2 4-node test harness, 24-gate runner, release build helper, router-trace capture, and Nano quality/multistream benchmark scripts.

## V3 implementation (added in this workspace)

- `V3/Sources/TTDDv3/` — V3 engine copy evolved from V2: combined adaptive HOBBIT Tier-1 cache (`V2S3FIFOExpertCache`), Tier-2-only warm preload, separated exact/prefetch DMA windows, V3 arena profile helpers, combined single-wave ring+slot pump, default exact on-demand cold reads, and diagnostic hooks used for the measurements in `RESULTS.md`.
- `V3/Sources/TTDDv3Packer/` — added `V3DedupWriter` (`repack-v2` mode) producing the deduplicated `experts_v3.bin` + `expert_directory_v3.bin` + `manifest_v3.json`.
- `V3/Tests/TTDDv3Tests/` — V3 hardware probes and gates: `V3PackerGateTests`, `V3PerformanceProbeTests`, `V3WideFusionParityTests`, plus the copied/renamed V2 regression tests.
- `V3/RESULTS.md` — measured status (packer gate PASS on all four nodes; K0 performance targets open with measured root cause).
- Shared supporting edits: `Sources/MetalBackendV2/V2ShaderLibrary.swift` (added verified fused wide write/read kernel; not enabled in production path), `Sources/TB4NetC/TB4NetMessageChannel.c` (longer helper pause sleep while parked for single-frame K0 steps).
