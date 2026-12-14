# TTDD Audit Inventory, Dependency Graph, Trust Boundaries, and Risk Tiers (§2)

## §2.1 Projects, Languages, Build Systems, Entry Points, and Host Assignments

TinyTitan Datacenter (**TTDD**) is a single Swift Package Manager (`Package.swift`, `swift-tools-version: 6.4`, `.macOS(.v26)`) repository with embedded C99 networking modules, Metal shader source strings, and Python/POSIX-shell model conversion, packaging, release-build, and benchmark utilities.

| Project / Subtree | Languages | Build / Execution System | Primary Entry Points | Primary Host (§1b) | Independent Verification Host (§1b / Phase E) |
|---|---|---|---|---|---|
| **TTDD Core Swift/C/Metal Package** (`Package.swift`, `Sources/*`, `Tests/*`) | Swift 6.4 (`Swift 6` mode), C99 (`TB4NetC`, `TB4NetSwiftC`), Metal Shading Language (embedded in `Sources/MetalBackend/Shaders.swift`) | Swift Package Manager (`swift build`, `swift test`, `tools/build_m2_release.py`) | Executables: `ttdd` (`Sources/CLI/main.swift`: `serve`, `serve-pipeline`, `run-model`, `pack`, `media-check`, `reference`, `layer-capture`, `ring-bench`, `mtp-*`), `ttdd-swift-l2` (`Sources/SwiftL2Probe/main.swift`), `ttdd-swift-saturation` (`Sources/SwiftSaturationProbe/main.swift`) | `node1` (Mac mini M2, 8 GB unified RAM, macOS 27.2.1) | `node2` (Mac mini M2, 8 GB unified RAM, macOS 27.2.1) |
| **TTDD Tooling & Conversion Suite** (`tools/*`, `benchmark/*`) | Python 3.15, C99 (`tools/*.c`, `tools/tests/*.c`), POSIX/Bash shell (`tools/*.sh`), standalone C++17 utility (`tools/pack_experts_lzmesh.cpp`), standalone Swift microbenchmarks (`benchmark/*.swift`) | Python (`unittest`, `ruff`), `clang` (strict C99), shell invocation | `tools/build_m2_release.py`, `tools/prepare_qwen38.py`, `tools/fetch_promoted_subset.py`, `tools/patch_promoted_bf16.py`, `tools/reseal_promoted_packages.py`, `tools/extract_qwen38_vision.py`, `tools/install_models.sh`, `tools/throughput_ledger.sh`, `tools/media_matrix.sh` | `node1` | `node2` |
| **Immutable Vendored Core** (`Vendor/TB4Net/`) | C | Reference snapshot (not compiled directly by root `Package.swift`; adapted in `Sources/TB4NetC/`) | None (immutable upstream provenance snapshot per `AGENTS.md`) | `node1` (scanner-only) | `node2` (scanner-only) |
| **Retired Historical Archive** (`legacy/pre-redesign/`) | Swift, C, Python, Shell | Frozen historical archive (never built or modified per `AGENTS.md`) | Historical only | `node1` (scanner-only; CVEs tracked in ledger as `BLOCKED(owner)`) | `node2` (scanner-only) |

> **Note on `Sources/SwiftIPProbe/`:** `Sources/SwiftIPProbe/main.swift` exists on disk as a historical IP probe source file but is **not** declared as a target in `Package.swift` (production transport is strictly raw L2 over Thunderbolt BPF).

---

## §2.2 Dependency Graph & Cross-Component Contracts (Depth Cap: 2 Hops)

### Direct SwiftPM Target Dependency Graph
```text
Core ◄── Package ◄──┬── Transport ◄── TB4Net (also depends on TB4NetC)
                    ├── MetalBackend
                    ├── Packer
                    └── Runtime (depends on Core, Package, Transport, MetalBackend, Packer, swift-transformers:Transformers)
                          ▲
CLI (ttdd) ───────────────┴── (depends on Core, Package, Transport, TB4Net, MetalBackend, Packer, Runtime)

TB4NetSwiftC ◄── TB4NetSwift ◄──┬── SwiftL2Probe (ttdd-swift-l2)
                                └── SwiftSaturationProbe (ttdd-swift-saturation)
```

### Cross-Project / Cross-Component Contracts (Depth ≤ 2 Hops → Automatically Tier A)
1. **Swift ↔ C Native Interop Contract #1 (`TB4Net` ↔ `TB4NetC`):**
   - Header: `Sources/TB4NetC/include/TB4NetMessageChannel.h`
   - Consumers (2 hops): `TB4NetFrameChannel`, `TB4NetRingTransport`, `TB4NetRingBenchmark` → `CLI` (`ProductionRuntime`, `ServeCommand`, `RunModelCommand`).
   - Contract: C struct layouts (`wt_tb4_ring_config_t`, `wt_tb4_channel_stats_t`), thread-local error reporting (`wt_tb4_last_error`), ownership/lifetime of `wt_tb4_message_channel_t *`, non-escaping buffer borrows in `send_parts`/`receive_parts`, raw-L2 EtherType `0x88B5`, BPF `/dev/bpf*` descriptors, and hardcoded 4-node ring MAC routing.
2. **Swift ↔ C Native Interop Contract #2 (`TB4NetSwift` ↔ `TB4NetSwiftC`):**
   - Header: `Sources/TB4NetSwiftC/include/TB4NetSwiftC.h`
   - Consumers (2 hops): `BPFChannel` → `SwiftL2Probe`, `SwiftSaturationProbe`, `TB4NetSwiftTests`.
   - Contract: `ioctl` wrappers for `BIOCSETIF`, `BIOCIMMEDIATE`, `BIOCSBLEN`, `BIOCGBLEN`, `BIOCSHDRCMPLT`, `BIOCSSEESENT`, `BIOCSRTIMEOUT`, `SIOCGIFADDR`, and `ifaddrs` link-layer MAC extraction.
3. **Node Package & Manifest Binary/JSON Contract (`Python tools/*` + `Packer` ↔ `Package` + `Runtime`):**
   - Producers: `V3PackageWriter`, `tools/prepare_qwen38.py`, `tools/patch_promoted_bf16.py`, `tools/reseal_promoted_packages.py`, `tools/pack_experts_lzmesh.cpp`, `tools/extract_qwen38_vision.py`.
   - Consumers: `PackageLoader`, `NodePackageManifest`, `DistributedBackend`, `ExpertLZMESHStore`, `VisionWeightStore`.
   - Contract: `manifest.json` schema (`NodePackageManifest`, `ClusterPackageIdentity`, closed `StoragePrecision` vocabulary including `bf16` promoted tensors, SHA-256 file digests), 16 KiB-aligned `routed_experts.bin` Q4/PlanarZeroScatter+LZMESH slices, `dense.bin` inline-Q8 & promoted-BF16 payloads, and `vision_tower.safetensors` sidecar.
4. **4-Rank Wire Protocol & Control-Plane Broadcast Contract (`Transport` + `TB4Net` ↔ `Runtime` + `CLI`):**
   - Consumers: `BidirectionalRingTransport`, `TB4NetRingTransport`, `DistributedLayerExecutor`, `ServeCommand`, `ServePipelineCommand`.
   - Contract: `WireFrameHeader` (magic, version, cluster SHA-256 digest binding, rank, sequence, payload length), FP16/FP32 ring all-reduce, PLE all-gather, `ServeCommand` control-plane token/sampling/media-embedding broadcasts across ranks 0..3.
5. **External HTTP/SSE Serving API Contract (`CLI` ↔ External HTTP Clients / OpenCode CLI):**
   - Producers/Handlers: `OpenAIServer.swift`, `ProtocolAdapters.swift`, `ServeCommand.swift`, `ServePipelineCommand.swift`.
   - Consumers: External OpenAI Chat Completions (`/v1/chat/completions`), OpenAI Responses (`/v1/responses`), Anthropic Messages (`/v1/messages`), `/v1/models`, `/health`, `/ready` clients.
6. **Runtime Environment Variable Contract (`MetalContext`, `DistributedBackend`, `DistributedLayerExecutor`, `TB4NetC`):**
   - Shared `TTDD_*` flags governing sync mode (`TTDD_TICKET_SYNC`), LZMESH (`TTDD_EXPERT_LZMESH`, `TTDD_LZMESH_PREFILL_ONLY`), BPF spin (`TTDD_BPF_SPIN_US`), L1/L2 expert cache budgets (`TTDD_SERVE_SLOTS`, `TTDD_L2_VICTIM_SLOTS`), and causal profiler (`TTDD_CAUSAL_PROFILE`).

---

## §2.3 Trust Boundaries

1. **TB-1: Network-Reachable HTTP/SSE Server (`OpenAIHTTPServer`, `ProtocolAdapters`, `ConcurrentPipelineHTTPServer`):**
   - Accepts untrusted TCP connections, HTTP headers, query strings, JSON request bodies, base64/data-URL media payloads (JPEG/PNG/PDF/MP4), tool schemas, and sampling parameters. Must enforce payload size caps, header/CRLF hygiene, strict JSON type validation, sanitized 500 errors, and bounded token/media dimensions.
2. **TB-2: Raw-L2 Thunderbolt Ring BPF Boundary (`TB4NetMessageChannel.c`, `BPFChannel.swift`, `RingTransport.swift`, `ThunderboltDiscovery.swift`):**
   - Reads raw Ethernet frames (`0x88B5`) directly from `/dev/bpf*` kernel buffers and parses `wt_packet_header_t` / `WireFrameHeader`. Must validate frame bounds, payload lengths, CRC32c, sequence numbers, cluster digest, and arithmetic overflow before allocation or `memcpy`.
3. **TB-3: Filesystem, Package Manifest, Safetensors, & Checkpoint Deserialization (`PathContainment`, `Manifest`, `PackageLoader`, `SSDAIReader`, `VisionWeightStore`, `VisionImage`, `PDFPageRenderer`, `VideoFrameSampler`, `PersistentStateJournal`, `Checkpoint`):**
   - Parses external model manifests, safetensors 8-byte header lengths + JSON `data_offsets`, media files, and state journals; enforces `~/Downloads/TTDD` path containment without symlink escape.
4. **TB-4: Swift ↔ C & Metal/POSIX Unsafe Memory Interop (`TB4NetC` ↔ `TB4Net`, `TB4NetSwiftC` ↔ `TB4NetSwift`, `NVMeSliceReader`, `GlobalExpertCache`, `MetalContext`, `DistributedBackend*`):**
   - Crosses language and hardware DMA boundaries (`pread` with `F_NOCACHE` into `MTLBuffer.contents()`, `mmap` L2 victim cache, `UnsafeRawPointer` alignment/lifetime, `MTLSharedEvent` / atomic ticket buffers, C `<stdatomic.h>` / `pthread_mutex_t` concurrency).
5. **TB-5: Model Conversion & Remote Fetch Scripts (`tools/fetch_promoted_subset.py`, `tools/extract_qwen38_vision.py`, `tools/patch_promoted_bf16.py`, `tools/reseal_promoted_packages.py`, `tools/prepare_qwen38.py`, `tools/build_m2_release.py`, `tools/install_models.sh`):**
   - Downloads model shards over HTTPS, mutates/reseals package manifests and digests, and builds/verifies release binaries.

---

## §2.4 Complete Module & File Risk Tier Classification

Per §2.4:
- **Tier A — Deep Manual + SAST + Sanitizers:** Network-facing endpoints, untrusted-input parsing, path containment, persistent state/package mutation, cross-component contracts (>1 consumer / 2-hop coupling), all C99 native memory modules, all Swift↔C interop boundaries, and unsafe Metal/DMA/pointer memory code.
- **Tier B — Tool-First + Targeted Hotspot/Coverage Review:** Remaining production Swift and operational tooling code.
- **Tier C — Scanner-Only (Formatter, Linter, Secret Scan, CVE Scan):** Unit/integration tests, benchmarks, research probes, documentation, vendored immutable snapshot (`Vendor/TB4Net`), and retired historical archive (`legacy/pre-redesign`).

| Module / Path | Language | Tier | Justification |
|---|---|---|---|
| `Sources/TB4NetC/*` (`TB4NetMessageChannel.c`, `include/TB4NetMessageChannel.h`) | C99 | **Tier A** | Native C99 memory, raw-L2 BPF packet parsing, POSIX threads/atomics, Swift↔C interop seam. |
| `Sources/TB4NetSwiftC/*` (`TB4NetSwiftC.c`, `include/TB4NetSwiftC.h`) | C99 | **Tier A** | Native C99 BPF `ioctl` / `ifaddrs` interop seam. |
| `Sources/TB4Net/*` (`TB4NetFrameChannel.swift`, `TB4NetRingTransport.swift`, `WebTransportTB4RingTopology.swift`, `TB4NetRingBenchmark.swift`) | Swift 6 | **Tier A** | Swift↔C pointer lifetime wrapper, production ring collective transport (2-hop contract). |
| `Sources/TB4NetSwift/*` (`BPFChannel.swift`, `FrameCodec.swift`, `InlineReceiveQueue.swift`, `InlineRetry.swift`) | Swift 6 | **Tier A** | Direct `/dev/bpf*` descriptor management, raw frame codec, Swift↔C interop consumer. |
| `Sources/Transport/*` (`Frame.swift`, `RingTransport.swift`, `ThunderboltDiscovery.swift`, `Topology.swift`) | Swift 6 | **Tier A** | Wire frame parser, fail-closed Thunderbolt discovery, 4-rank collective protocol contract. |
| `Sources/Core/*` (`Identity.swift`, `CausalProfiler.swift`, `AppleSiliconThreading.swift`) | Swift 6 | **Tier A** | 2-hop base dependency for every module; cryptographic SHA-256 identity digests and lock/unsafe ring buffer profiler. |
| `Sources/Package/*` (`Manifest.swift`, `Ownership.swift`, `PathContainment.swift`, `Types.swift`) | Swift 6 | **Tier A** | Security path-containment boundary (`realpath`/symlink defense), closed precision contract, 2-hop schema dependency. |
| `Sources/Packer/*` (`PackageLoader.swift`, `SSDAIReader.swift`, `V3PackageWriter.swift`, `V3Packer.swift`, `V3DensePacker.swift`, `V3PackageIdentity.swift`, `TilePacker.swift`, `StreamingFileSHA256.swift`, `MTPSafetensorsReader.swift`, `MTPFileIO.swift`, `MTPIntegrationTypes.swift`, `MTPIntegrator.swift`, `MTPOverlay.swift`, `PipelineQ3Packer.swift`, `SSDAIModelTypes.swift`) | Swift 6 | **Tier A** | External safetensors/manifest binary parsing, SHA-256 verification, irreversible package writing. |
| `Sources/MetalBackend/*` (`MetalContext.swift`, `Operations.swift`, `PLEOperations.swift`, `PrefillOperations.swift`, `PrefillExpertBatch.swift`, `Shaders.swift`) | Swift 6 / MSL | **Tier A** | GPU command buffer synchronization, shared-memory `MTLBuffer` raw pointer management, shader bounds. |
| `Sources/Runtime/DistributedBackend.swift`, `DistributedBackendAttention.swift`, `DistributedBackendMegaCB.swift`, `DistributedLayerExecutor.swift`, `DistributedRunnerTransport.swift`, `GlobalExpertCache.swift`, `NVMeSliceReader.swift`, `ExpertLZMESHStore.swift`, `ExpertQ3Store.swift`, `PredictivePrefetcher.swift`, `PersistentStateJournal.swift`, `BoundedStateJournal.swift`, `Checkpoint.swift`, `SessionState.swift`, `QwenRawTokenizer.swift`, `SendableJSON.swift`, `ToolCallParser.swift` | Swift 6 | **Tier A** | Core inference hot path, `pread`/`F_NOCACHE` DMA into `MTLBuffer`, `mmap` L2 cache, LZMESH decompression, state journal persistence, untrusted prompt/tool-call parsing. |
| `Sources/Runtime/Vision/*` (`VisionWeightStore.swift`, `VisionImage.swift`, `PDFPageRenderer.swift`, `VideoFrameSampler.swift`, `VisionMetal.swift`, `Qwen38VisionEncoder.swift`, `VisionTower.swift`, `VisionPreprocessor.swift`, `VideoPreprocessor.swift`, `VisionEncoder.swift`, `VisionMath.swift`, `VisionPositions.swift`, `VisionTowerConfig.swift`) | Swift 6 | **Tier A** | Untrusted external media (JPEG/PNG/PDF/MP4) & safetensors binary parsing + raw pointer/MPS buffer handling. |
| `Sources/CLI/main.swift`, `OpenAIServer.swift`, `ProtocolAdapters.swift`, `ServeCommand.swift`, `ServePipelineCommand.swift`, `ProductionRuntime.swift`, `RunModelCommand.swift`, `MediaCheckCommand.swift` | Swift 6 | **Tier A** | Network-facing HTTP/SSE servers, cluster rank coordination, control-plane broadcasts, production runtime lifecycle. |
| `tools/build_m2_release.py`, `tools/prepare_qwen38.py`, `tools/fetch_promoted_subset.py`, `tools/patch_promoted_bf16.py`, `tools/reseal_promoted_packages.py`, `tools/extract_qwen38_vision.py`, `tools/install_models.sh` | Python / Shell | **Tier A** | Release binary build/receipt verification, remote weight fetching, irreversible model package patching/resealing (Tier A by data/artifact mutation per §1 & §2.4). |
| `Sources/Runtime/` remaining production files (`ANEHardwareIndicator.swift`, `ANEPrefillBatchRouterEngine.swift`, `ANEPrefillEngine.swift`, `ANEPrefillQSA.swift`, `ANESpeculativeRouterEngine.swift`, `DecodeMeasurement.swift`, `DistributedBatchExecutor.swift`, `DistributedModelRunner.swift`, `DistributedProductionRunner.swift`, `MTPBF16Adapter.swift`, `MTPDraftHead.swift`, `MTPDraftPrimitives.swift`, `MTPK1Transaction.swift`, `MTPQ4ExpertStore.swift`, `PipelineParallelStage.swift`, `PipelineStageBackend.swift`, `PipelineStageBatchExecutor.swift`, `PipelineStageFullEngine.swift`, `PrefillExecution.swift`, `PrefillExecutionMetal.swift`, `Qwen38Geometry.swift`, `QwenReasoningSplit.swift`, `Reference*.swift`, `Sampling.swift`, `StopSequenceFilter.swift`, `TinyTitanCapture*.swift`, `Unsharded*.swift`) | Swift 6 | **Tier B** | Remaining production/reference Swift modules gated by Swift 6 strict concurrency, `-warnings-as-errors`, `SwiftLint --strict`, coverage, and hotspot review. |
| `Sources/CLI/PipelineFullRunnerCLI.swift`, `PipelineParallelBenchmark.swift`, `PipelineStageAssembler.swift`, `RunLayerCapture.swift`, `Sources/SwiftL2Probe/main.swift`, `Sources/SwiftSaturationProbe/main.swift` | Swift 6 | **Tier B** | CLI diagnostic/benchmark subcommands and standalone ring probe executables compiled by `Package.swift`. |
| `tools/*.c` (`tb4net_layer_probe.c`, `tb4net_saturation.c`) | C99 | **Tier A** | Native C99 BPF diagnostic probes (classified Tier A under §2.4 C99 native memory rule). |
| `tools/` remaining analysis/export scripts (`analyze_*.py`, `ane_*_probe.py`, `export_ane_*.py`, `make_lzmesh_spec.py`, `package_ane_*.py`, `replay_cache_policies.py`, `stage_ane_source.py`, `render_audit_ledger.py`, `*.sh`) | Python / Shell | **Tier C** | Non-production offline analysis, ANE experiment generators, and benchmark harness scripts (Ruff, Semgrep, secret scan). |
| `Tests/*`, `tools/tests/*`, `benchmark/*`, `docs/*`, `Vendor/TB4Net/*`, `legacy/pre-redesign/*` | Swift / C / Python / MD | **Tier C** | Test suites, microbenchmarks, design docs, immutable vendored snapshot, and frozen pre-redesign archive (note: `Tests/*` is also compiled under Swift 6 strict concurrency + `-warnings-as-errors` + `SwiftLint --strict`, and `tools/tests/tb4net_bpf_fault.c` is compiled under strict C99 + ASan/UBSan). |

---

## 2026-12-14 static-review scope and tier reconciliation

The earlier tier table used a runtime/tool-first schema. This cycle is **static only** and treats every active source file as requiring manual reading, regardless of scanner coverage. For this cycle:

- **Tier A:** all 133 `Sources/` files (network, native/interop, GPU/ANE, concurrency, persistence, untrusted-input and LLM-output paths), plus the release/model-fetch/mutation/remote-benchmark tools listed as Tier A in `AUDIT/coverage.md`.
- **Tier B/C:** tests, test helpers, benchmarks, non-mutating analysis tools, configuration and documentation, as recorded per file in `AUDIT/coverage.md`. Tier C still receives manual reading; scanners are not a substitute.
- **Coverage denominator:** 308 active first-party code/config files = 133 Sources + 90 Tests + 52 tools (non-test) + 16 tools/tests + 17 benchmark source/config files. `AUDIT/coverage.md` records all 308 complete after the follow-up test/probe review (the earlier checkpoint had 17 test/probe gaps, now closed).
- **Explicit gaps:** `legacy/pre-redesign/` (868 files, frozen historical archive), `Vendor/TB4Net/` (provenance hash check only), documentation prose, benchmark result data, model files and media fixtures are not line-by-line reviewed. They are coverage limitations, not cleared areas.
- **Reviewed revision:** working tree based on `4e8bd3015f03e5cb6f031b8bcb68e5764a760852` on local branch `audit/2026-12-14`, with the static-review edits and the pre-existing untracked `start-ttdd.sh` noted in `AUDIT/environment.md`.
- **Trust-boundary note:** the HTTP servers intentionally have no authentication (documented in `configs/opencode/README.md`); `start-ttdd.sh` binds `0.0.0.0`. This is recorded as an owner security decision (task 0079), not silently accepted as safe.
