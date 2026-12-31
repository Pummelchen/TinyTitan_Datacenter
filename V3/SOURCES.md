# V3 source inventory

The repository is organized into top-level `V1/`, `V2/`, and `V3/` folders:
- `V1/` — original TTDD V1 source/tests snapshot.
- `V2/` — failed V2 project source/tests snapshot.
- `V3/` — self-contained V3 package (`V3/Package.swift`, `V3/Sources/`, `V3/Tests/`).
V3 includes the V1/V2-derived modules it links against directly under `V3/Sources/`.

## V1 reference engine

`V1/Sources/`

- `Mistral5Nano/` — proven Mistral 5 Nano runtime: adaptive expert cache/residency, decode/prefill block executors, batch 2/4/8 kernels, MTP, DKV, tokenizer, serving integration.
- `MetalBackend/` — V1 Metal shader backend and pipelines.
- `Package/` — model geometry, `SlicedExpertLayout` / TP4 ownership, MXFP4 codec, manifests.
- `Core/` — shared model/core types.
- `Runtime/` — V1 distributed runtime, expert caches, LZMESH/Q3 stores, speculative tree/MTP helpers.
- `Packer/` — V1 packer and V3 sliced-layout packing reference.
- `CLI/` — V1 serving/CLI integration reference.

`V1/Tests/`

- `Mistral5NanoTests/` — V1 kernel/model/cache/API/MTP/serving tests.

## V2 reference engine

`V2/Sources/`

- `TTDDv2/` — V2 runner, `V2PolledRingEngine`, `V2S3FIFOExpertCache`, `V2LookaheadStreamer`, `V2AdaptiveWaveEngine`, `V2MacroBlockExecutor`, `V2ArtifactLoader`, MTP/Tree execution, and NEON CPU wrapper declarations.
- `MetalBackendV2/` — Q8_G32 linear GEMV/MMA shaders, Bimodal Latent MoE shaders, Tree-GDP/Sparse-MQA shaders, shader library.
- `TTDDv2Packer/` — V2 artifact writer/formats and packer.
- `TB4NetC/` — raw-L2 super-jumbo ring C implementation, header, and `TTDDCPUQ8.c` NEON helpers.
- `TB4NetSwiftC/`, `TB4NetSwift/` — ring Swift/C bridges.
- `TTDDMemoryBandwidth/` — memory bandwidth measurement target.

`V2/Tests/`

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
- Shared supporting edits: `V3/Sources/MetalBackendV2/V3ShaderLibrary.swift` (added verified fused wide write/read kernel; not enabled in production path), `V3/V3/Sources/TB4NetC/TB4NetMessageChannel.c` (longer helper pause sleep while parked for single-frame K0 steps).

## All-HOBBIT runtime mode (2026-12-30)

- `V2MemoryArena.v3AllHobbit` (`TTDD_V3_ALL_HOBBIT=1`) selects an all-HOBBIT expert arena profile: no pinned MXFP4 region, one adaptive Tier-1 pool of **3,794 HOBBIT slots** (baseline, exact fit with 512 MTP slots in the unchanged `2,287.625 MiB` expert arena; `+241` shifted) plus the unchanged 1,200-slot POSIX Tier-2 warm pool.
- `V2MemoryArena.resolveAllHobbitExpertSource` resolves `models/mistral5nano-v3/nodeN/experts_v3.bin` (fallback `experts_tail_v2.bin`; optional `TTDD_V3_EXPERTS_FILE` override). All HOBBIT warm seeds and NVMe exact/preload reads use this all-HOBBIT source with `key * 557,056` offsets.
- The arena seeds all 2,688 manifest hot experts as canonical HOBBIT slices into adaptive Tier-1 slots `0..<2688`; `V2S3FIFOExpertCache` indexes them adaptively (evictable, no pinned MXFP4 lock) and leaves 1,106 dynamic slots plus 1,200 T2 slots.


## V3 fast path additions (2026-12-30 later session)

- `V3/V3/Sources/MetalBackendV2/Q8G32LinearShaders.swift`: M=1..3 fused-multi Q8 now uses `multi4GemvPSO` (M4 retains `multi4MMAM4PSO`/BK128 path); deterministic pairwise shortcut dot16 helpers for CPU parity.
- `V3/V3/Sources/TB4NetC/TTDDCPUQ8.c`: NEON exact `ttdd_cpu_shortcut_down_gate_rows` (vaddvq pairwise reduction, M-shared weight loads) and `ttdd_cpu_router_topk10`; CPU wide residual write/read kernels.
- `V3/Sources/TTDDv3/V3DistributedModelRunner.swift`: `TTDD_V3_CPU_SHORTCUT`, `TTDD_V3_SPLIT_MOE`, separate CPU reduce buffer at `v3RingPublishOffset + 2 MiB`, dual ring publish buffers (`+0` and `+1 MiB`), per-word tagged ring publish polling, CPU shortcut pump integration for base + split MoE, attention diagnostic mask (`TTDD_V3_ATTN_MASK`, default `0xFF`).
- `V3/Sources/TTDDv3/V3MacroBlockExecutor.swift`: split MoE barrier records (`moeAttnAllReduce3072`, `latentAllReduce768`), split shared/up callback plumbing, split-MoE CPU-shortcut ordering (attention first, slot wait, routed), 100-barrier blocking pump sequence.
- Tests: `V3/Tests/TTDDv3Tests/V3CPUWideParityTests.swift`, `V3/Tests/TTDDv3Tests/V3CPUShortcutParityTests.swift`.
- Prototype report (NO-GO): `V3/prototypes/mxfp4_tile/report.md` and results.


## Quality-policy / fallback additions

- `TTDD_V3_PROFILE0=1` runtime fallback in `V2DistributedModelRunner.stepDecodeK0` routes single-session K0 decode through `V2Profile0MXFP4Streamer` (lossless MXFP4 reference path).
- `V3/Tests/TTDDv3Tests/V3QualityGateTests.swift` runs the four-rank holdout gate (diagnostic subset via `TTDD_V3_QUALITY_DIAG_COUNT`; default 2048); `V3FusedMultiParityTests.swift` verifies M1 fused-multi GEMV bit parity.
- `V2Profile0MXFP4Streamer` now disables manifest pinned-MXFP4 offsets in all-HOBBIT arena mode so Profile 0 streams lossless MXFP4 instead of reading HOBBIT bytes.

## Variant G/E codec foundation (in progress)

- `V3/Sources/TTDDv3/V3Formats.swift`: `HobbitVariantLayout.d/.g/.e` (slice bytes `557,056` / `606,208` / `655,360`, centroids `1,024` / `2,048` / `4,096`, index bits `10` / `11` / `12`, all offsets computed).
- `V3/Sources/TTDDv3/V3Codecs.swift`: generic `pack8Indices` / `unpack8Indices`, parameterized `trainLayerCodebook4D(centroidCount:)`, `encodeExpertSlice(variant:)`, `decodeReference(variant:)`; default remains Variant D.
- `V3/Sources/TTDDv3Packer/Hobbit2D32Codec.swift`: packer entry accepts `variant:` and passes codebook/slice sizes through.
- `V3/Tests/TTDDv3Tests/V3HobbitVariantTests.swift`: layout, pack/unpack, and synthetic G/E encode/decode tests.
- Pending: shader decode, artifact writer/directory for G/E, arena/cache profiles, runtime env selection, quality/timing gates.

- `V3/Sources/TTDDv3Packer/V3VariantWriter.swift` + `PackerMain.swift` (`repack-v2-variant`): emits variant-G/E `experts_v3.bin`, `expert_directory_v3.bin` (format code 2=G, 3=E), `codebooks4d_v3.bin` (`28×variant codebook + 8,192 B MTP D`), and `manifest_v3.json`; optional `--verify-slices` checks real decoded cosine. node1 Variant-G pack succeeded in `94.15 s` (`8,690,597,888 B` experts).

## Variant G/E Metal decode + arena/runtime selection (2026-12-30)

- `V3/V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift`: `BimodalLatentMoEShaders.source(for: HobbitShaderVariant)` specializes the HOBBIT-2D32 shader source for 10/11/12-bit layouts (single-pass offset substitution, generic little-endian bit extraction/4-index unpack helper, centroid-count codebook stride, global codebook reads for all legacy BK32/coalesced/fast kernels so 16 KiB G / 32 KiB E codebooks never need the 8 KiB SRAM copy). `BimodalLatentMoEPipelines` keeps locked Variant-D PSO copies for MTP Block-40 (`layerCodebookIndex == 28`) and adjusts the MTP codebook offset to the appended 29th D layer under G/E.
- `V3/Sources/TTDDv3/V3MacroBlockExecutor.swift`: builds variant Bimodal source + optional dual D shader library at pipeline init.
- `V3/Sources/TTDDv3/V3Formats.swift`: active `V3VariantRuntime` (`TTDD_V3_HOBBIT_VARIANT=D|G|E`) and `V3ExactMXFP4Runtime` (`TTDD_V3_ALL_MXFP4=1`); `V2Constants.hobbitSliceBytes` reflects active target slice while `hobbitDSliceBytes` stays `557,056 B` for MTP/legacy V2 artifacts.
- `V3/Sources/TTDDv3/V3MemoryArena.swift`, `V3ArtifactLoader.swift`, `V3S3FIFOExpertCache.swift`, `V3LookaheadStreamer.swift`, `V3NVMeReader.swift`, `V3SequentialPrefill.swift`, `V3Tier2Promotion.swift`: variant-aware artifact directory (`mistral5nano-v3g|v3e`), codebook loading (`codebooks4d_v3.bin`), slice stride/capacity profiles (G: 3,486 T1 + 1,102 T2; E: 3,224 T1 + 1,020 T2; MTP unchanged D), target format propagation, and `TTDD_V3_ALL_MXFP4=1` exact cache mode (2,529 T1 + 800 T2 exact MXFP4 slices from `mistral5nano-fast/nodeN/experts.bin`, 2,520 balanced hot seeds `90/layer`, target format `.mxfp4`).
- `V3/Sources/TTDDv3/V3DistributedModelRunner.swift`: exact-mode lookahead prefetch default on (`top-10` prediction per row), configurable `TTDD_V2_LOOKAHEAD_DEPTH`/`TOPK`, configurable `TTDD_V3_CPU_SHORTCUT_TASKS`, and opt-in `TTDD_V3_CPU_LMHEAD` partial (75% GPU rows + 25% CPU NEON rows) diagnostic path. `BimodalLatentMoEPipelines(forceGeneralTargetPath:)` routes exact-mode target `M<=4` layers through the general MXFP4-capable coalesced kernels while keeping MTP Block-40 on the HOBBIT c12/c4 path. Exact-mode parity alignment: `Q8G32LinearPipelines(forceGEMVAllM:)` forces GEMV paths for `batchM > 4` (Q8 linear/fused-multi/shortcut/routed-up); `v2_bimodal_moe_w1_sqrelu_coalesced` and `v2_bimodal_moe_w2_per_pair_coalesced` add FP32 pair-loop exact-MXFP4 paths for `p.batchM > 4`. `V2LookaheadStreamer.resolveExactSlots` now requires cold experts for every tree row in exact mode (`requireAllRows`), eliminating off-spine branch-node cold skips/weight renormalization that caused Tree-MTP vs K0 drift. `TreeGDPAndSparseMQAShaders` treats tree/current rows as the tail of the split-K row order and Q8-quantize+BF16-rounds ancestor tree K/V rows like prefix rows (guarded by `needQ8` so K0 `V=1` self-only rows skip the work). Exact-mode 512-token Tree-MTP vs K0 greedy parity PASSES on all four ranks.
- Ring publish fast path: `V3/V3/Sources/TB4NetC/TB4NetMessageChannel.c` adds `tb4_v2_flag_load_relaxed`, `tb4_v2_wait_ring_publish` (single-call monotonic frontier tag scan, relaxed atomic loads, yield/sleep pacing, 5 s timeout) and `tb4_v2_decode_ring_publish` (NEON `vmovn_u32` decode of `tag16|bf16` tagged words into `UInt16`); `V3PolledRingEngine.swift` exposes them and `V2DistributedModelRunner` uses them in the ring-flag branch.
- Exact-mode tuning: `V2MemoryArena.allHobbitSeedEntries` defaults exact T1 to 0 fixed seeds/layer (fully adaptive 2,529 slots; override `TTDD_V3_EXACT_SEEDS_PER_LAYER`); `V2LookaheadStreamer` uses adaptive depth (`M=1 → 2`, `M>1 → 1`; override `TTDD_V2_LOOKAHEAD_DEPTH`) and passes depth through `planLookahead`/`targetMoEOrdinal`; exact mode enables partial CPU lmhead by default (`TTDD_V3_CPU_LMHEAD=0` disables) with GPU rows tuned to **16,384** (`TTDD_V3_CPU_LMHEAD_GPU_ROWS`). `V2DistributedModelRunner` `k0_profile` now also reports `ring_collective_us`, `slot_cpu_shortcut_us`, and `slot_post_signal_us`. CPU shortcut now computes gate/router first, then runs down-projection `zLatent` on a background worker overlapped with cache/DMA slot resolution (`CPUShortcutDownArgs`); `resolveExactSlots` uses fixed small arrays and single `lookupOrPromote` per expert instead of Dictionary/sort + double lock. `TTDD_V2_RING_PARALLEL=1` keeps the ring helper thread active for parallel single-frame allreduce A/B (helper spin measured slower S4; default remains paused).
- `V3/Sources/TTDDv3/V3TreeMTPExecutionEngine.swift`: Profile-0 dynamic MXFP4 cache can reuse the full adaptive Tier-1 region in all-HOBBIT/exact modes (faster reference quality gate) and never overlaps MTP.
- `V3/Tests/TTDDv3Tests/V3HobbitVariantTests.swift`: shader reference decode G/E `maxDiff=0.0`, production MoE decode vs CPU oracle D/G, real artifact weight cosine (G mean `0.9761`, E mean `0.9818`), exact-MXFP4 arena/source slice validation.

## Locked prompt benchmark + fast-M1/cache experiments (2026-12-30)

- `V3/BENCHMARK_PROMPTS.md`: locks the four prompts used for S1/S4 optimization (Swift/C++, Python/C#, Rust/Go, Java/Kotlin).
- `V3/Tests/TTDDv3Tests/V3PerformanceProbeTests.swift`: added `testV3K0FourSessionDistinctPromptsProbe` (`TTDD_V3_PROBE_DISTINCT=1`, independent prefills/per-session sequences, warmup/steps env) and `testV3TreeMTPSingleSessionProbe` (`TTDD_V3_TREE_PROBE=1`).
- `V3/V3/Sources/MetalBackendV2/BimodalLatentMoEShaders.swift`: exact all-MXFP4 `M == 1` target layers use `w1MXFP4OnlyPSO` / `w2MXFP4OnlyPSO` with the existing indirect grid and skip the dead HOBBIT c12 dispatch (`S1 72.6 ms`, `13.77 tok/s`).
- `V3/Sources/TTDDv3/V3LookaheadStreamer.swift`: multi-row exact prefetch uses topK=4 per row (`TTDD_V2_LOOKAHEAD_TOPK_MULTI` override) while single-row keeps topK=10; `resolveExactSlots` uses fixed arrays and single lookup/promote.
- `V3/Sources/TTDDv3/V3NVMeReader.swift`: single-request `pread` fast path (and an opt-in single-slice 2-FD split experiment; reverted).
- `V3/Sources/TTDDv3/V3DistributedModelRunner.swift`: exact mode awaits in-flight prefetch for current MoE ordinal before slot resolve when `waveABatchM > 1`; `TTDD_V3_AWAIT_PREFETCH=0` disables; `TTDD_V3_T1_NEW_FREQ` / `TTDD_V3_FORCE_SPLITK` diagnostics.
- `V3/Sources/TTDDv3/V3ThreadTopology.swift`: `PersistentPCoreWorker.tryDispatchKeepingLatest` keeps newest prefetch job instead of dropping while busy.
- `V3/Sources/TTDDv3/V3S3FIFOExpertCache.swift` / `V3ArtifactLoader.swift`: env-gated T1 new-entry frequency and T2 Main/no-preload experiments (`TTDD_V3_T1_NEW_FREQ`, `TTDD_V3_T2_MAIN_NEW`, `TTDD_V3_NO_T2_PRELOAD`).

## M=1 Q8 GEMV specializations (2026-12-30)

- `V3/V3/Sources/MetalBackendV2/Q8G32LinearShaders.swift`: `q8_g32_gemv_m1` and `q8_g32_multi4_gemv_m1` use 2 KiB `tg_x` SRAM instead of 8 KiB while preserving the exact M=1 dot/reduction order; `encodeLinear` and `encodeFusedMultiLinear` dispatch them for `batchM == 1`.
- `V2DistributedModelRunner`: callback-mask wrapper preserves slot/ring flag callbacks and split-MoE shared/up callbacks for diagnostic stage profiling (default `mask == 0x3f` returns raw callbacks unchanged).

## Cache audit + Tier-3 disk KV cache (2026-12-30)

- `V3/CACHE_AUDIT.md` records the v1 → V3 cache audit (prefix snapshot/trie, expert warm/hotness, tokenization, grammar, weights/response/tool caches, and NVMe reader concurrency) and the Tier-3 SSD KV design.
- `V3/Sources/TTDDv3/V3RadixCoWStatePool.swift`: added `PhysicalKVLocation.tier3Disk(slot:isQ4:)` with a fixed-stride `F_NOCACHE` page file (`v3-kv-pages.bin`, 1,024 q8 slots), `kvDiskDirectory` init parameter, spill of oldest cold Tier-2 q8 page on q8 range exhaustion, `pread` promotion back into Tier-1 in `ensurePagesInTier1IOGPU`, CoW clone/free/invariant accounting, and telemetry `kvSSDSpills`/`kvSSDReads`/`tier3Loads`/`tier3DiskPages`.
- `V2DistributedModelRunner` enables the disk tier by default at `~/Downloads/TTDD/run/v3-kv-rank<rank>` (`TTDD_V3_KV_DISK=0` disables, `TTDD_V3_KV_DISK_DIR` overrides).
- Tests: `V3/Tests/TTDDv3Tests/V3RadixCoWStatePoolTests.swift` adds the 16-session/65,536-token spill-and-promotion unit test and the physical-arena byte-pattern round-trip hardware test.

## Direct Tier-1 cold-miss DMA, deferred T2 staging, and M=1 LM-head default (2026-12-30)

- `V2S3FIFOExpertCache`: cold misses now allocate their Dynamic Tier-1 slot first and defer Tier-2 insertion until T1 victim eviction, removing one 816 KiB copy per cold miss and avoiding T2 churn from one-token experts (`TTDD_V3_DEFER_T2_ON_COLD=0` restores the old copy-into-both behavior).
- `V2LookaheadStreamer` / `V2S3FIFOExpertCache`: opt-out direct NVMe DMA into the reserved Dynamic Tier-1 slot (`reserveColdMiss` / `cancelColdMissReservation`, `TTDD_V3_DIRECT_T1_DMA=0` disables), removing the second host copy from the DMA bounce window into T1 while preserving error rollback, duplicate handling, and active-GPU-epoch protection. `resolve_*_us` phase counters are emitted by `exec_profile`.
- `V2DistributedModelRunner`: the M=1 CPU LM-head split now defaults off (`TTDD_V3_CPU_LMHEAD=1` re-enables) because the specialized M=1 Q8 GEMV full-GPU LM head is faster; `resolve_lookup_us` / `resolve_dma_us` / `resolve_insert_us` / `resolve_total_us` are additive fields in `exec_profile`.

## Expert hotness engine disk cache (2026-12-30)

- `V3/Sources/Core/TTDDExpertHotness.swift`: added `recordFast(block:expertIDs:weight:)` (lock-only update without per-layer Date/decay/metrics overhead); existing `flush` persists decayed counts to `TTDDCacheStore` SQLite and metrics.
- `V2DistributedModelRunner`: configures V3 cache identity from `manifest.sourceManifestDigest` + `ttdd-v3-exact` engine tag, calls `activateSeeds()`, records unique routed experts per MoE block, and flushes at `deinit` (`TTDD_V3_EXPERT_HOTNESS=0` disables).
- `V2LookaheadStreamer`: accepts persisted hotness seeds + recorder callback; `planLookahead` adds up to `TTDD_V3_HOTNESS_EXTRA` (default 4) seeded experts not already predicted (`TTDD_V3_HOTNESS_EXTRA=0` disables the extra prefetch seeds).

## Feature-complete caches baseline (2026-12-31)

- `V3/Sources/TTDDv3/V3PrefixDiskCache.swift`: `TTDV3PX1` checksummed snapshot codec; `.prefixSnapshot` / `.prefixTrie` / `.expertWarm` storage in `TTDDCacheStore`; `maxSnapshotTokens` (default 8,192), `blockCheckpointTokens` (default 2,048), `TTDD_V3_PERSISTENT_PREFIX=0` disable.
- `V2RadixCoWStatePool`: `exportPrefixSnapshot` / `restorePrefixSnapshot` for aligned 64-token prefixes (lossless q8 KV pages across T1/T2/T3, wired q8 indexer rows, full-model GDP slot); `restorePrefixSnapshot` promotes/rewrites each page then retains normal eviction hierarchy.
- `V2DistributedModelRunner`: configures persistent cache identity, persists `.prefixSnapshot` for `pinSystemPrefix` and `.prefixTrie` at aligned block checkpoints, restores persistent prefixes in `prefillSession`, exposes `matchingPersistentPrefixLength` / `restorePersistentPrefix`, and queues `.expertWarm` metadata to background prefetch.
- `V2OpenAIServingAdapter`: new `restorePersistentPrefix` wire opcode/coordinator lockstep path; worker ranks restore from their local SSD cache with identical token prefixes.
- `V2S3FIFOExpertCache.residentExpertIDsByBlock` + `V2LookaheadStreamer.prefetchKnownExperts`: expert-warm capture/restore path.
- `V3/Sources/Core/TTDDCacheStore.swift`: added `longestPrefixTokenCount` metadata-only longest-prefix selection and `hasConfiguredRuntimeIdentity`.
- `V3/Sources/CLI/V2ServeCommand.swift` + `V2ServeCaches.swift`: cache identity configuration, deterministic exact-response cache with single-flight and zero replay billing; shared tokenization/template/grammar/tool-catalog caches now active for V3 serving.
