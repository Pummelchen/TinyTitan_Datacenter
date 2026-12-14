# TTDD Static Review Coverage (2026-12-14)

Reviewed revision: working tree based on `4e8bd301` on local branch `audit/2026-12-14`; untracked `start-ttdd.sh` inspected separately.

This denominator contains the active first-party source tree: 133 `Sources/` files, 90 `Tests/` files, 52 non-test `tools/` files, 16 `tools/tests/` files and 17 benchmark source/config files (308 files). Benchmark result data, model weights, media fixtures, vendored code, documentation prose and the retired `legacy/` tree are catalogued separately below.

Status is **review depth in this static cycle**, not whether a finding was fixed. All reviews were manual source reading plus targeted reference checks; no application, compiler, test, sanitizer, script or repository tool was executed.

## Summary

| Tier | Files |
|---|---:|
| A | 153 |
| C | 155 |

| Status | Files |
|---|---:|
| COMPLETE | 308 |
| NOT REVIEWED | 0 |
| PARTIAL | 0 |

### Files by tier and status

| Tier | Status | Files |
|---|---|---:|
| A | COMPLETE | 153 |
| A | NOT REVIEWED | 0 |
| A | PARTIAL | 0 |
| C | COMPLETE | 155 |
| C | NOT REVIEWED | 0 |
| C | PARTIAL | 0 |

### Complete coverage by directory

| Directory / region | Files | Status | Notes |
|---|---:|---|---|
| `Sources/CLI` | 12 | COMPLETE:12 | |
| `Sources/Core` | 3 | COMPLETE:3 | |
| `Sources/MetalBackend` | 6 | COMPLETE:6 | |
| `Sources/Package` | 4 | COMPLETE:4 | |
| `Sources/Packer` | 15 | COMPLETE:15 | |
| `Sources/Runtime` | 74 | COMPLETE:74 | |
| `Sources/Transport` | 4 | COMPLETE:4 | |
| `Sources/TB4Net` | 4 | COMPLETE:4 | |
| `Sources/TB4NetC` | 2 | COMPLETE:2 | |
| `Sources/TB4NetSwift` | 4 | COMPLETE:4 | |
| `Sources/TB4NetSwiftC` | 2 | COMPLETE:2 | |
| `Sources/SwiftL2Probe` | 1 | COMPLETE:1 | |
| `Sources/SwiftSaturationProbe` | 1 | COMPLETE:1 | |
| `Sources/SwiftIPProbe` | 1 | COMPLETE:1 | |
| `Tests/CoreTests` | 2 | COMPLETE:2 | |
| `Tests/MetalBackendTests` | 6 | COMPLETE:6 | |
| `Tests/PackageTests` | 2 | COMPLETE:2 | |
| `Tests/TB4NetSwiftTests` | 4 | COMPLETE:4 | |
| `Tests/TransportTests` | 5 | COMPLETE:5 | |
| `Tests/TB4NetTests` | 5 | COMPLETE:5 | |
| `Tests/PackerTests` | 18 | COMPLETE:18 | |
| `Tests/RuntimeTests` | 48 | COMPLETE:48 | |
| `tools/tests` | 16 | COMPLETE:16 | |

## Material exclusions and review limitations

| Region | Files | Status | Reason / limitation |
|---|---:|---|---|
| `legacy/pre-redesign/` | 868 | NOT REVIEWED (excluded) | Frozen historical archive; owner policy prohibits maintenance; not part of the active release build. Known `swift-nio 2.99.0` advisories remain tracked in task 0009. This is an unresolved coverage gap. |
| `Vendor/TB4Net/` | 18 | PROVENANCE ONLY | The vendored snapshot is immutable; 17 provenance-listed files were SHA-256 checked against `PROVENANCE.json` (all matched). The vendored implementation was not line-by-line reviewed. |
| `docs/` | 118 | NOT LINE-BY-LINE | Documentation prose; key current-state, design and evidence claims were cross-checked, but not every document/line. Several docs contain stale historical statements intentionally preserved. |
| `benchmark/results/` | data | EXCLUDED AS DATA | Raw captured benchmark/log evidence; not executed. Prior audit recovered one zero-byte result (task 0025). |
| `media_test/` | 75 | EXCLUDED AS DATA | Committed binary media fixtures; safety parsers were reviewed as code, fixtures were not decoded. |
| `AUDIT/` | historical artifacts | READ / UPDATED | Prior runtime-assisted ledger retained; 2026-12-14 static findings appended and ledger.md regenerated without executing repository tools. |
| `README.md` | 1 | READ (owner-owned) | Read for status claims; must not be edited by an AI agent. |
| `Package.swift`, `.swiftlint.yml`, `.swift-format`, `.semgrep.yml`, `ruff.toml`, `.swiftlint.yml` | 6 | READ | Configuration inspected as text; enforcement was NOT RUN. |
| `start-ttdd.sh` (untracked in this branch) | 1 | READ | File is identical to the committed origin/main version; reviewed but not edited because it is user work in this worktree. |
| `.clang-format`, `.gitignore`, `.github/traffic.json`, `LICENSE`, `NOTICE`, `THIRD_PARTY_NOTICES.md` | 6 | NOT REVIEWED | Auxiliary metadata; no code behavior. |
| `.build/`, `.runtime/`, `.superpowers/`, `.qwen/`, `models/`, `logs/` | ignored | NOT REVIEWED | Local build/runtime/private state; not first-party tracked release source. |

## Per-file coverage

| File | Tier | Status | Note |
|---|---|---|---|
| `Sources/CLI/MediaCheckCommand.swift` | A | COMPLETE |  |
| `Sources/CLI/OpenAIServer.swift` | A | COMPLETE |  |
| `Sources/CLI/PipelineFullRunnerCLI.swift` | A | COMPLETE |  |
| `Sources/CLI/PipelineParallelBenchmark.swift` | A | COMPLETE |  |
| `Sources/CLI/PipelineStageAssembler.swift` | A | COMPLETE |  |
| `Sources/CLI/ProductionRuntime.swift` | A | COMPLETE |  |
| `Sources/CLI/ProtocolAdapters.swift` | A | COMPLETE |  |
| `Sources/CLI/RunLayerCapture.swift` | A | COMPLETE |  |
| `Sources/CLI/RunModelCommand.swift` | A | COMPLETE |  |
| `Sources/CLI/ServeCommand.swift` | A | COMPLETE |  |
| `Sources/CLI/ServePipelineCommand.swift` | A | COMPLETE |  |
| `Sources/CLI/main.swift` | A | COMPLETE |  |
| `Sources/Core/AppleSiliconThreading.swift` | A | COMPLETE |  |
| `Sources/Core/CausalProfiler.swift` | A | COMPLETE |  |
| `Sources/Core/Identity.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/MetalContext.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/Operations.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/PLEOperations.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/PrefillExpertBatch.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/PrefillOperations.swift` | A | COMPLETE |  |
| `Sources/MetalBackend/Shaders.swift` | A | COMPLETE |  |
| `Sources/Package/Manifest.swift` | A | COMPLETE |  |
| `Sources/Package/Ownership.swift` | A | COMPLETE |  |
| `Sources/Package/PathContainment.swift` | A | COMPLETE |  |
| `Sources/Package/Types.swift` | A | COMPLETE |  |
| `Sources/Packer/MTPFileIO.swift` | A | COMPLETE |  |
| `Sources/Packer/MTPIntegrationTypes.swift` | A | COMPLETE |  |
| `Sources/Packer/MTPIntegrator.swift` | A | COMPLETE |  |
| `Sources/Packer/MTPOverlay.swift` | A | COMPLETE |  |
| `Sources/Packer/MTPSafetensorsReader.swift` | A | COMPLETE |  |
| `Sources/Packer/PackageLoader.swift` | A | COMPLETE |  |
| `Sources/Packer/PipelineQ3Packer.swift` | A | COMPLETE |  |
| `Sources/Packer/SSDAIModelTypes.swift` | A | COMPLETE |  |
| `Sources/Packer/SSDAIReader.swift` | A | COMPLETE |  |
| `Sources/Packer/StreamingFileSHA256.swift` | A | COMPLETE |  |
| `Sources/Packer/TilePacker.swift` | A | COMPLETE |  |
| `Sources/Packer/V3DensePacker.swift` | A | COMPLETE |  |
| `Sources/Packer/V3PackageIdentity.swift` | A | COMPLETE |  |
| `Sources/Packer/V3PackageWriter.swift` | A | COMPLETE |  |
| `Sources/Packer/V3Packer.swift` | A | COMPLETE |  |
| `Sources/Runtime/ANEHardwareIndicator.swift` | A | COMPLETE |  |
| `Sources/Runtime/ANEPrefillBatchRouterEngine.swift` | A | COMPLETE |  |
| `Sources/Runtime/ANEPrefillEngine.swift` | A | COMPLETE |  |
| `Sources/Runtime/ANEPrefillQSA.swift` | A | COMPLETE |  |
| `Sources/Runtime/ANESpeculativeRouterEngine.swift` | A | COMPLETE |  |
| `Sources/Runtime/BoundedStateJournal.swift` | A | COMPLETE |  |
| `Sources/Runtime/Checkpoint.swift` | A | COMPLETE |  |
| `Sources/Runtime/DecodeMeasurement.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedBackend.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedBackendAttention.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedBackendMegaCB.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedBatchExecutor.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedLayerExecutor.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedModelRunner.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedProductionRunner.swift` | A | COMPLETE |  |
| `Sources/Runtime/DistributedRunnerTransport.swift` | A | COMPLETE |  |
| `Sources/Runtime/ExpertLZMESHStore.swift` | A | COMPLETE |  |
| `Sources/Runtime/ExpertQ3Store.swift` | A | COMPLETE |  |
| `Sources/Runtime/GlobalExpertCache.swift` | A | COMPLETE |  |
| `Sources/Runtime/MTPBF16Adapter.swift` | A | COMPLETE |  |
| `Sources/Runtime/MTPDraftHead.swift` | A | COMPLETE |  |
| `Sources/Runtime/MTPDraftPrimitives.swift` | A | COMPLETE |  |
| `Sources/Runtime/MTPK1Transaction.swift` | A | COMPLETE |  |
| `Sources/Runtime/MTPQ4ExpertStore.swift` | A | COMPLETE |  |
| `Sources/Runtime/NVMeSliceReader.swift` | A | COMPLETE |  |
| `Sources/Runtime/PersistentStateJournal.swift` | A | COMPLETE |  |
| `Sources/Runtime/PipelineParallelStage.swift` | A | COMPLETE |  |
| `Sources/Runtime/PipelineStageBackend.swift` | A | COMPLETE |  |
| `Sources/Runtime/PipelineStageBatchExecutor.swift` | A | COMPLETE |  |
| `Sources/Runtime/PipelineStageFullEngine.swift` | A | COMPLETE |  |
| `Sources/Runtime/PredictivePrefetcher.swift` | A | COMPLETE |  |
| `Sources/Runtime/PrefillExecution.swift` | A | COMPLETE |  |
| `Sources/Runtime/PrefillExecutionMetal.swift` | A | COMPLETE |  |
| `Sources/Runtime/Qwen38Geometry.swift` | A | COMPLETE |  |
| `Sources/Runtime/QwenRawTokenizer.swift` | A | COMPLETE |  |
| `Sources/Runtime/QwenReasoningSplit.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceCaptureBuilder.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceCaptureInput.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceCaptureStream.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceCommandOptions.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceGeneration.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceParityComparator.swift` | A | COMPLETE |  |
| `Sources/Runtime/ReferenceTrace.swift` | A | COMPLETE |  |
| `Sources/Runtime/Sampling.swift` | A | COMPLETE |  |
| `Sources/Runtime/SendableJSON.swift` | A | COMPLETE |  |
| `Sources/Runtime/SessionState.swift` | A | COMPLETE |  |
| `Sources/Runtime/StopSequenceFilter.swift` | A | COMPLETE |  |
| `Sources/Runtime/TinyTitanCaptureLoader.swift` | A | COMPLETE |  |
| `Sources/Runtime/TinyTitanCaptureStreamLoader.swift` | A | COMPLETE |  |
| `Sources/Runtime/ToolCallParser.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedGDNOperator.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedLayerExecutor.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedMath.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedMoEOperator.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedModelRunner.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedOperators.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedPLEOperator.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedQSAOperator.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedSessionState.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedWeightProviding.swift` | A | COMPLETE |  |
| `Sources/Runtime/UnshardedWeightStore.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/PDFPageRenderer.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/Qwen38VisionEncoder.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VideoFrameSampler.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VideoPreprocessor.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionEncoder.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionImage.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionMath.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionMetal.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionPositions.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionPreprocessor.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionTower.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionTowerConfig.swift` | A | COMPLETE |  |
| `Sources/Runtime/Vision/VisionWeightStore.swift` | A | COMPLETE |  |
| `Sources/SwiftIPProbe/main.swift` | A | COMPLETE | Standalone diagnostic; no production target. |
| `Sources/SwiftL2Probe/main.swift` | A | COMPLETE | Diagnostic probe reviewed line by line. |
| `Sources/SwiftSaturationProbe/main.swift` | A | COMPLETE | Diagnostic probe reviewed line by line. |
| `Sources/TB4Net/TB4NetFrameChannel.swift` | A | COMPLETE |  |
| `Sources/TB4Net/TB4NetRingBenchmark.swift` | A | COMPLETE |  |
| `Sources/TB4Net/TB4NetRingTransport.swift` | A | COMPLETE |  |
| `Sources/TB4Net/WebTransportTB4RingTopology.swift` | A | COMPLETE |  |
| `Sources/TB4NetC/TB4NetMessageChannel.c` | A | COMPLETE |  |
| `Sources/TB4NetC/include/TB4NetMessageChannel.h` | A | COMPLETE |  |
| `Sources/TB4NetSwift/BPFChannel.swift` | A | COMPLETE |  |
| `Sources/TB4NetSwift/FrameCodec.swift` | A | COMPLETE |  |
| `Sources/TB4NetSwift/InlineReceiveQueue.swift` | A | COMPLETE |  |
| `Sources/TB4NetSwift/InlineRetry.swift` | A | COMPLETE |  |
| `Sources/TB4NetSwiftC/TB4NetSwiftC.c` | A | COMPLETE |  |
| `Sources/TB4NetSwiftC/include/TB4NetSwiftC.h` | A | COMPLETE |  |
| `Sources/Transport/Frame.swift` | A | COMPLETE |  |
| `Sources/Transport/RingTransport.swift` | A | COMPLETE |  |
| `Sources/Transport/ThunderboltDiscovery.swift` | A | COMPLETE |  |
| `Sources/Transport/Topology.swift` | A | COMPLETE |  |
| `Tests/CoreTests/CausalProfilerTests.swift` | C | COMPLETE |  |
| `Tests/CoreTests/CoreTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/KV8QualificationTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/MetalKernelTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/PLEKernelTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/PrefillGEMMTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/QSAKernelTests.swift` | C | COMPLETE |  |
| `Tests/MetalBackendTests/TicketBufferSyncTests.swift` | C | COMPLETE |  |
| `Tests/PackageTests/PackageTests.swift` | C | COMPLETE |  |
| `Tests/PackageTests/PathContainmentTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/CLIIntegrateMTPTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/CLIPackTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/CLIRunLayerTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/CLIVerifyTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/DenseShardTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/MTPFileIOTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/MTPIntegratorTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/MTPOverlayTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/MTPTestFixture.swift` | C | COMPLETE |  |
| `Tests/PackerTests/PackageWriterTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/PackerTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/RealMTPReadDiagnosticTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/SSDAIReaderTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/SSDAITestFixture.swift` | C | COMPLETE |  |
| `Tests/PackerTests/SharedExpertTileTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/StreamingVerificationTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/UnshardedWeightStoreTests.swift` | C | COMPLETE |  |
| `Tests/PackerTests/V3PackerDriverTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ANEPrefillEngineTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ANEPrefillIntegrationTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ANESharedExpertIntegrationTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/BoundedStateJournalTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/DecodeMeasurementTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ExpertQ3StoreTests.swift` | C | COMPLETE | New regression test authored in this static cycle. |
| `Tests/RuntimeTests/DistributedBackendAttentionTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedBackendLoopbackTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedBackendTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedLayerExecutorTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedModelRunnerTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedObservationTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/DistributedProductionRunnerTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/GDNSnapshotTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/LZMESHSelectionTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/MTPBF16AdapterTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/MTPDraftPrimitiveTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/MTPK1TransactionTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/MTPQ4ExpertStoreTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/MTPVerificationStateTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/MediaInputTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/OpenAIServerTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/OpenAIServiceTransportTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/PersistentStateJournalTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/PipelineStageAssemblerTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/PrefillExecutionTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/PromotedBF16WeightsTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/QwenReasoningSplitTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ReferenceCaptureBuilderTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ReferenceCaptureStreamTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/ReferenceGenerationTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ReferenceParityComparatorTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/RunModelCommandGateTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/RuntimeTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/SamplingTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/ServeCommandTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/TinyTitanCaptureLoaderTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/TinyTitanCaptureStreamLoaderTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/ToolCallParserTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedComposedOperatorTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/UnshardedFP16ReviewTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedGeometryTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedMathTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedPrefillTests.swift` | C | COMPLETE | Gap review completed in follow-up; findings recorded in ledger. |
| `Tests/RuntimeTests/UnshardedRunnerOptionsTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedStateTraceTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/UnshardedTokenizerTests.swift` | C | COMPLETE |  |
| `Tests/RuntimeTests/VisionWeightStoreTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetSwiftTests/BPFChannelTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetSwiftTests/FrameCodecTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetSwiftTests/InlineReceiveQueueTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetSwiftTests/InlineRetryTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetTests/LoopbackTestPeer.swift` | C | COMPLETE |  |
| `Tests/TB4NetTests/TB4NetImportTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetTests/TB4NetMessageChannelTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetTests/TB4NetRecoveryTests.swift` | C | COMPLETE |  |
| `Tests/TB4NetTests/TB4NetRingBenchmarkTests.swift` | C | COMPLETE |  |
| `Tests/TransportTests/RingAbortTests.swift` | C | COMPLETE |  |
| `Tests/TransportTests/RingTransportTests.swift` | C | COMPLETE |  |
| `Tests/TransportTests/TB4NetIntegrationTests.swift` | C | COMPLETE |  |
| `Tests/TransportTests/ThunderboltDiscoveryTests.swift` | C | COMPLETE |  |
| `Tests/TransportTests/TwoHopRelayTests.swift` | C | COMPLETE |  |
| `tools/analyze_cache_capacity_ab.py` | C | COMPLETE |  |
| `tools/analyze_causal_profile.py` | C | COMPLETE |  |
| `tools/ane_add_probe.py` | C | COMPLETE |  |
| `tools/ane_nonlinear_probe.py` | C | COMPLETE |  |
| `tools/ane_silu_scale_probe.py` | C | COMPLETE |  |
| `tools/build_m2_release.py` | A | COMPLETE |  |
| `tools/export_ane_gdn_aux.py` | C | COMPLETE |  |
| `tools/export_ane_qsa.py` | C | COMPLETE |  |
| `tools/export_ane_routed_expert.py` | C | COMPLETE |  |
| `tools/extract_qwen38_vision.py` | A | COMPLETE |  |
| `tools/fetch_promoted_subset.py` | A | COMPLETE |  |
| `tools/hub_transport.py` | C | COMPLETE |  |
| `tools/install_models.sh` | A | COMPLETE |  |
| `tools/lib/progress.py` | C | COMPLETE |  |
| `tools/make_lzmesh_spec.py` | C | COMPLETE |  |
| `tools/media_matrix.sh` | A | COMPLETE |  |
| `tools/mini-swe-agent.yaml` | C | COMPLETE |  |
| `tools/pack_experts_lzmesh.cpp` | A | COMPLETE |  |
| `tools/package_ane_gdn_aux.py` | C | COMPLETE |  |
| `tools/package_ane_prefill.py` | C | COMPLETE |  |
| `tools/patch_promoted_bf16.py` | A | COMPLETE |  |
| `tools/prepare_qwen38.py` | A | COMPLETE |  |
| `tools/reference_gate.sh` | A | COMPLETE |  |
| `tools/render_audit_ledger.py` | C | COMPLETE |  |
| `tools/replay_cache_policies.py` | C | COMPLETE |  |
| `tools/reseal_promoted_packages.py` | A | COMPLETE |  |
| `tools/serve_ab.sh` | A | COMPLETE |  |
| `tools/stage_ane_source.py` | C | COMPLETE |  |
| `tools/swift_ip_ring_probe.sh` | C | COMPLETE |  |
| `tools/swift_ip_size_matrix.sh` | C | COMPLETE |  |
| `tools/tb4net_layer_probe.c` | A | COMPLETE |  |
| `tools/tb4net_saturation.c` | A | COMPLETE |  |
| `tools/tb4net_saturation.sh` | C | COMPLETE |  |
| `tools/throughput_ledger.sh` | A | COMPLETE |  |
| `tools/tt-mtp-capture/build.py` | C | COMPLETE |  |
| `tools/tt-mtp-capture/capture.patch` | C | COMPLETE |  |
| `tools/tt-mtp-capture/compare_draft_fields.py` | C | COMPLETE |  |
| `tools/tt-mtp-capture/conversion_math.py` | C | COMPLETE |  |
| `tools/tt-mtp-capture/reduce_snapshot.py` | C | COMPLETE |  |
| `tools/tt-mtp-capture/swift/TTMTPCapture.swift` | C | COMPLETE |  |
| `tools/tt-mtp-capture/swift/main.swift` | C | COMPLETE |  |
| `tools/tt-mtp-capture/validate_capture.py` | C | COMPLETE |  |
| `tools/tt-node-reference/ResidentBuffer.swift` | C | COMPLETE |  |
| `tools/tt-node-reference/TensorWindow.swift` | C | COMPLETE |  |
| `tools/tt-node-reference/build.sh` | C | COMPLETE |  |
| `tools/tt-node-reference/tensor-windows.patch` | C | COMPLETE |  |
| `tools/ttwd/ttwd_expert_transfer_pareto.mm` | A | COMPLETE |  |
| `tools/ttwd/ttwd_pareto_final_ab.mm` | A | COMPLETE |  |
| `tools/ttwd/ttwd_phase_a_analyzer.cpp` | A | COMPLETE |  |
| `tools/ttwd/ttwd_phase_bc_codecs.cpp` | A | COMPLETE |  |
| `tools/ttwd/ttwd_phase_d_bench.mm` | A | COMPLETE |  |
| `tools/ttwd/ttwd_phase_e_cache_sim.cpp` | A | COMPLETE |  |
| `tools/tests/ResidentBufferTests.swift` | C | COMPLETE |  |
| `tools/tests/TensorWindowTests.swift` | C | COMPLETE |  |
| `tools/tests/TinyTitanCoreWindowStub.swift` | C | COMPLETE |  |
| `tools/tests/tb4net_bpf_fault.c` | C | COMPLETE |  |
| `tools/tests/test_ane_projection_export.py` | C | COMPLETE |  |
| `tools/tests/test_build_m2_release.py` | C | COMPLETE |  |
| `tools/tests/test_hub_transport.py` | C | COMPLETE |  |
| `tools/tests/test_prepare_qwen38_checksums.py` | C | COMPLETE |  |
| `tools/tests/test_render_audit_ledger.py` | C | COMPLETE |  |
| `tools/tests/test_serve_ab.py` | C | COMPLETE |  |
| `tools/tests/test_throughput_ledger.py` | C | COMPLETE |  |
| `tools/tests/test_tt_mtp_capture_compare.py` | C | COMPLETE |  |
| `tools/tests/test_tt_mtp_capture_converter.py` | C | COMPLETE |  |
| `tools/tests/test_tt_mtp_capture_overlay.py` | C | COMPLETE |  |
| `tools/tests/test_tt_node_reference.py` | C | COMPLETE |  |
| `tools/tests/ttdd_checks.py` | C | COMPLETE |  |
| `benchmark/README.md` | C | COMPLETE |  |
| `benchmark/ane_bench.swift` | C | COMPLETE |  |
| `benchmark/ane_gdn_aux.swift` | C | COMPLETE |  |
| `benchmark/ane_qsa.swift` | C | COMPLETE |  |
| `benchmark/ane_registry_load.swift` | C | COMPLETE |  |
| `benchmark/ane_routed_expert.swift` | C | COMPLETE |  |
| `benchmark/ane_shared_down.swift` | C | COMPLETE |  |
| `benchmark/ane_silu_scale_probe.swift` | C | COMPLETE |  |
| `benchmark/cpu_ram_bench.swift` | C | COMPLETE |  |
| `benchmark/direct_transfer_bench.py` | C | COMPLETE |  |
| `benchmark/generate_ane_model.py` | C | COMPLETE |  |
| `benchmark/metal_bandwidth.swift` | C | COMPLETE |  |
| `benchmark/socket_bench.py` | C | COMPLETE |  |
| `benchmark/ssd_bench.py` | C | COMPLETE |  |
| `benchmark/tb4net_ring_bench.sh` | C | COMPLETE |  |
| `benchmark/topology.json` | C | COMPLETE |  |
| `benchmark/v3_metal_gemv.swift` | C | COMPLETE |  |
