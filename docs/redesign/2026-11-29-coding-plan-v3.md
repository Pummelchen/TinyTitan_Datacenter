# TTDD Plan V3 — Detailed Coding Blueprint (Step-by-Step Implementation Guide)

> **Audience:** Any AI coding agent or engineer implementing TTDD Plan V3 in Swift 6.4. Every module, file path, struct, binary layout, Metal kernel signature, wire protocol header, and test gate is specified explicitly so no design decisions need to be guessed.
>
> **Architecture Spec:** [2026-11-29-distributed-engine-design-v3.md](2026-11-29-distributed-engine-design-v3.md)  
> **High-Level Plan:** [2026-11-29-implementation-plan-v3.md](2026-11-29-implementation-plan-v3.md)  
> **Empirical Benchmarks:** [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md), [2026-11-29-plan-v3-reshaping-benchmarks.md](2026-11-29-plan-v3-reshaping-benchmarks.md)
>
> **Transport override (2026-12-01):** TB4Net replaces the original direct-link TCP implementation. Preserve the 32-byte wire header, sender/cluster/sequence validation, ring collectives, and fail-closed discovery; follow [the TB4Net design](2026-12-01-tb4net-import-design.md) for the native UDP/FEC/ARQ adapter. Legacy TCP is not a fallback.

---

## 0. Hard Rules (Read Before Writing Any Code)

1. **Swift 6.4 strict concurrency & `-warnings-as-errors`:** Every target in `Package.swift` uses `.swiftLanguageMode(.v6)` and `.unsafeFlags(["-warnings-as-errors"])`. Never suppress warnings; fix them.
2. **Never touch `README.md`:** The root `README.md` is human-owned.
3. **Node path containment:** Every file created on `node1`–`node4` MUST live under `~/Downloads/TTDD/`. Never use `/tmp` for persistent artifacts or model files.
4. **Do not touch `legacy/pre-redesign/`:** Reference only. Never import or copy runtime code from it.
5. **Confirmed SSDAI source layout:** `4-bit` group-64 routed experts, `16-bit` FP16 PLE n-gram table, `8-bit` group-64 all other quantized matrices, `BF16` norms/convs/`A_log`/`dt_bias`. **Zero re-quantization in the baseline path.**
6. **Process loop per milestone:** `code → test → audit → document → commit & push main → sync GitHub Wiki & Project Tracker`. Do not move to Milestone N+1 until Milestone N's test gate is 100% green.

### Critical Traps (DO NOT DO THESE)

- **TRAP 1 — GDN RMSNorm:** `linear_attn.norm.weight` has shape `BF16 [128]` (per V-head). **NEVER** add a cross-node sum-of-squares all-reduce for GDN norm. It is strictly local per head.
- **TRAP 2 — Naive per-expert Metal dispatches:** Do **NOT** dispatch 10 sliced experts as 10 separate Metal dispatches (`11.1 ms/tok`). Always use the **fused 10-expert-in-one-grid** kernel (`~4.6 ms/tok`).
- **TRAP 3 — Hot-path Swift actors:** Do **NOT** run Thunderbolt TCP ring sends/receives inside Swift `actor`s on the cooperative pool. Use dedicated POSIX/GCD threads with `qos: .userInteractive` and preallocated aligned buffers.
- **TRAP 4 — Cold NVMe benchmarks:** Always open test files with `fcntl(fd, F_NOCACHE, 1)` for **BOTH writing and reading**; otherwise macOS UBC caches the file and invalidates the measurement.
- **TRAP 5 — Reference execution:** The MacBook is for editing/building only. Produce/run reference captures and tests only on nodes under `~/Downloads/TTDD`; do not recreate the historical local 24 GB execution path.
- **TRAP 6 — Memory ceiling:** Keep per-node physical footprint **≤ 4.0 GiB** with `vm.swapusage` = 0 sustained swap.

---

## 1. Target & File Architecture (`Package.swift`)

Add targets incrementally as you reach each milestone. Final target graph:

```text
Package.swift (swift-tools-version: 6.4, macOS 26, Swift 6, -warnings-as-errors)
├── Core          (DONE)  Sources/Core/Identity.swift
├── Package       (DONE)  Sources/Package/{Types,Manifest,Ownership}.swift
│                     (ADD)   Sources/Package/PathContainment.swift
├── Transport     (M1)    Sources/Transport/{Frame,Topology,DirectSocket,RingTransport}.swift
├── MetalBackend         (M2)    Sources/MetalBackend/{MetalContext,Shaders/*.metal,DenseOps,SlicedMoEOps,GDNOps,QSAOps,HCOps,PLEOps}.swift
├── Packer        (M3)    Sources/Packer/{SSDAIReader,TilePacker,V3Packer,PackageLoader}.swift
├── Runtime       (M4-M5) Sources/Runtime/{GlobalExpertCache,NVMeSliceReader,SessionState,LayerExecutor,ModelRunner,Checkpoint}.swift
└── CLI           (M6)    Sources/CLI/main.swift (pack, bench-ring, bench-nvme, run-layer, run)
```

Dependencies:
- `Package` → `Core`
- `Transport` → `Core`
- `MetalBackend` → `Core`, `Package`
- `Packer` → `Core`, `Package`
- `Runtime` → `Core`, `Package`, `Transport`, `MetalBackend`, `Packer`
- `CLI` → `Runtime`

---

## 2. Exact Binary Formats (Zero Ambiguity)

### 2.1 V3 Metal-Native Inline Group-64 Tile Layout

Instead of storing `weights`, `scales`, and `biases` in 3 separate arrays, pack each **group of 64 weights** contiguously so one cache line / SIMD load fetches everything:

- **Q4 group-64 tile (`36 bytes` per 64 weights):**
  - Bytes `0..31`: `8 × UInt32` packed 4-bit unsigned nibbles (`lanes 0..7`, little-endian, identical bit order to SSDAI).
  - Bytes `32..33`: `UInt16` (`BF16` scale, bit-identical to SSDAI).
  - Bytes `34..35`: `UInt16` (`BF16` bias, bit-identical to SSDAI).
- **Q8 group-64 tile (`68 bytes` per 64 weights):**
  - Bytes `0..63`: `16 × UInt32` packed 8-bit unsigned bytes (`lanes 0..3`, little-endian, identical bit order to SSDAI).
  - Bytes `64..65`: `UInt16` (`BF16` scale).
  - Bytes `66..67`: `UInt16` (`BF16` bias).

### 2.2 V3 Sliced Routed-Expert SSD Record (`544 KiB` or `816 KiB`)

For each `(layer, expert, rank)` with `C = slice.channelCount` (`128` or `192` from `SlicedExpertLayout`), `K = 2560` (`40` groups of 64), and `G = C / 64` (`2` or `3` groups):

| Section | Layout | Exact Bytes (`C = 128`) | Exact Bytes (`C = 192`) |
| --- | --- | ---: | ---: |
| 1. Interleaved `gate` + `up` | For `row` in `0..<C`: `gate[row]` (40 Q4 tiles = 1,440 B) immediately followed by `up[row]` (40 Q4 tiles = 1,440 B) | `368,640 B` | `552,960 B` |
| 2. `down_proj` slice | For `outRow` in `0..<2560`: `G` Q4 tiles (`G × 36 B`) | `184,320 B` | `276,480 B` |
| 3. Zero padding to 16 KiB | `0x00` bytes | `4,096 B` | `6,144 B` |
| **Total 16 KiB-aligned record** | | **`557,056 B` (`544 KiB`)** | **`835,584 B` (`816 KiB`)** |

- **Storage file per node:** `payloads/routed_experts.bin`, ordered by `(layer 0..47, expert 0..511)` with exact offsets recorded in `NodePackageManifest` (every offset is a multiple of `16,384 B`).
- **Source-preserving constants (mandatory):** packing never rewrites quantized scales/biases, norms, or `A_log`; source bytes remain bit-reconstructible. Kernels apply all numeric transforms:
  - `hc_read`: apply `0.25` (`1 / HC`) when evaluating `input_mix_weight_down`.
  - `hc_write`: apply `0.25` when evaluating `block_inject_weight`.
  - `gdn`: apply `1 / sqrt(128.0)` when evaluating `linear_attn.norm.weight` (`BF16 [128]`), and evaluate `exp(A_log)` in FP32 from the preserved source values (sliced to `[12]` per node).

### 2.3 `Transport` Wire Frame Header (32 Bytes, Little-Endian)

Every TTDD message on the direct `10.44.x.x` TB4Net links starts with this exact 32-byte header followed by `payloadLength` raw bytes, encapsulated inside the lossless TB4Net message channel:

```swift
public struct WireFrameHeader: Sendable {
    public static let magic: UInt32 = 0x5454_4433 // "TTD3"
    public static let byteCount = 32

    public var magic: UInt32          // offset 0
    public var protocolVersion: UInt16 // offset 4 (must be 2 for Plan V3)
    public var messageType: UInt16    // offset 6 (1=handshake, 2=allReduce, 3=broadcast, 4=allGather, 5=argmax, 6=abort)
    public var senderRank: UInt8      // offset 8 (0..3)
    public var hopIndex: UInt8        // offset 9 (0 or 1)
    public var layer: UInt8           // offset 10 (0..47, or 0xFF outside layer)
    public var flags: UInt8           // offset 11
    public var payloadLength: UInt32  // offset 12 (max 4 MiB; reject if > 4_194_304)
    public var sequenceID: UInt64     // offset 16 (monotonic per-run collective counter)
    public var clusterDigestPrefix: UInt64 // offset 24 (first 8 bytes of ClusterIdentity.canonicalDigest())
}
```

- **Handshake rule:** On connection open, both peers exchange a `messageType = 1` frame carrying the full 32-byte `ClusterIdentity.canonicalDigest()`. Any mismatch immediately closes the channel and aborts the run.
- **Validation rule:** Every received frame must match magic, protocol version, expected sender, cluster digest prefix, message type, sequence, layer, hop, and exact payload length before its payload is copied to the caller. Any violation throws the corresponding `TransportError` and aborts cleanly (never silent fallback).

---

## 3. Milestone-by-Milestone Coding Plan

### Milestone 0 — Core & Package Foundations (DONE)

#### M0-1: Core Identity & Canonical Digest Primitives (`Core`)
- **Status:** Done (`c355b614`).
- **Files:** `Sources/Core/Identity.swift`, `Tests/CoreTests/CoreTests.swift`.
- **Contract:** `Rank` (`0..3`), `NodeID` (`node1..node4`), `Digest` (SHA-256 + domain separation), `CanonicalJSON`, `ClusterIdentity`, `PackageVerificationState` (`synthetic`/`unverified`/`verified`), `RunID`, `SequenceID`.

#### M0-2: Plan V3 Package Contracts & Validation Hardening (`Package`)
- **Status:** Done (`e61371b8`, 30/30 Swift 6.4 tests green).
- **Files:** `Sources/Package/{Types,Manifest,Ownership}.swift`, `Tests/PackageTests/PackageTests.swift`.
- **Contract:** `formatVersion = 2`, `SlicedExpertLayout` (`192/192/128/128` rotated group-64 slices, `557,056 B` / `835,584 B`), duplicate-free `RoutePlan`, `PLEAssignment`, `QSAPlacement`, non-zero 16 KiB payload alignment, non-overlapping node payload ranges, cluster replica verification, hardened `PackagePath`.

---

### Milestone 1 — Containment, Transport & NVMe Benchmark Fix (Source-Independent)

#### M1-1: Symlink-Safe Path Containment (`Package`)
- **Files:** `Sources/Package/PathContainment.swift`, `Tests/PackageTests/PathContainmentTests.swift`.
- **Spec:** Implement `PathContainment.resolveContainedFile(relativePath: PackagePath, under root: URL) throws -> URL`. Walk every path component under `root`, call `lstat` on each prefix, reject any symlink (`S_ISLNK`), resolve `realpath`, and assert `resolved.hasPrefix(canonicalRoot + "/")`.
- **Gate:** Unit tests prove normal nested files pass and symlinks inside or escaping `root` throw.

#### M1-2: TB4Net Direct-Link Channel & Wire Framing (`Transport`, `TB4Net`)
- **Status:** Complete (`ab8d25e3`); legacy TCP is removed.
- **Files:** `Sources/Transport/{Topology,Frame,RingTransport}.swift`, `Sources/TB4Net/`, `Sources/TB4NetC/`.
- **Spec:** `RingTopology` supplies both production `/30` links and four-rank loopback; `TB4NetRingConnector` validates production discovery before binding explicit addresses and performs the full 32-byte cluster-identity handshake. The adapter supplies bounded bidirectional messages with CRC32C, XOR FEC, selective NACK/ARQ, SHA-256, timeout/close, inbound recovery, and exact sender/digest/type/sequence/layer/hop/length validation. Do not modify the vendored core under `Vendor/TB4Net/`.
- **Required transport gate:** Before production connection, enumerate SystemConfiguration/getifaddrs interfaces and accept only active Thunderbolt `/30` IPv4 links with MTU 9000, expected direct peer, and direct route. Reject Wi-Fi, USB Ethernet, Tailscale, hostname-selected, ambiguous, indirect, down, or changed-topology paths. Validate the expected sender rank on every received frame. See `2026-12-01-tb4-discovery.md`.
- **Gate:** Rejects corrupt magic, wrong digest, truncated payload, wrong sender rank, and peer disconnect with clean abort.

#### M1-3: Uniform Bidirectional 2-Hop Ring Collectives (`Transport`)
- **Files:** `Sources/Transport/RingTransport.swift`, `Tests/TransportTests/RingTransportTests.swift`.
- **Spec:** Dedicated `DispatchQueue`s (`qos: .userInteractive`), preallocated 64-byte-aligned scratch buffers (`bSelf`, `bPrev`, `bNext`, `bOpp`). Implement `allReduceFP32(inPlace:count:layer:)` (Hop 1 full-duplex `next`+`prev`, Hop 2 forward `prev→next` & recv `opp←prev`, fixed rank reduction `(p0+p1)+(p2+p3)`), `broadcast(root:buffer:byteCount:)`, `allGather(local:output:chunkBytes:)`, and `globalArgmax(localLogit:localToken:)` (tie-break by smaller `token`).
- **Gate:** 4-rank loopback test proves bit-identical FP32 all-reduce across all 4 ranks; loaded 4-node Thunderbolt benchmark (`96 × 10 KiB` + embed/PLE/argmax) ≤ `18 ms` p99.

#### M1-4: Fix Cold NVMe Benchmark (`benchmark/ssd_bench.py`)
- **Files:** `benchmark/ssd_bench.py`, `benchmark/results/ssd-v3-node*.json`.
- **Spec:** Call `set_nocache(output.fileno())` in `create_file()` before writing so 8 GB nodes never suffer UBC write pollution; record symmetric 1R/2R/4R cold NVMe rates for `557,056 B` (`544 KiB`) and `835,584 B` (`816 KiB`) across `node1`–`node4`.
- **Gate:** All 4 nodes report symmetric `~1.62 GiB/s` at 4R.

---

### Milestone 2 — Metal Kernels & Unsharded Reference (`MetalBackend`; build on MacBook, execute only on nodes)

#### M2-1: Metal Context & Inline Group-64 Q8 Dense GEMV (`MetalBackend`)
- **Files:** `Sources/MetalBackend/MetalContext.swift`, `Sources/MetalBackend/Shaders/gemv_q8.metal`, `Sources/MetalBackend/DenseOps.swift`.
- **Spec:** `MTLDevice`/`MTLCommandQueue`, `MTLSharedEvent` helpers, 16 KiB-aligned buffer pool, and `gemv_q8_g64_inline` (1 simdgroup/row, 4 rows/TG, reads 68-byte inline Q8 tiles, FP32 accumulation).
- **Gate:** Matches FP64 CPU oracle within `1e-3` max abs error on random inputs.

#### M2-2: Mandatory Fused 10-Expert Sliced Q4 MoE Kernels (`MetalBackend`)
- **Files:** `Sources/MetalBackend/Shaders/moe_sliced_q4.metal`, `Sources/MetalBackend/SlicedMoEOps.swift`.
- **Spec:** Implement `moe_fused10_gate_up_swiglu_q4` (single grid covering all 10 active local `128`/`192`-channel slices, reading interleaved `(gate_row, up_row)` inline 36-byte Q4 tiles and computing register SwiGLU) and `moe_fused10_down_accum_q4` (single grid over `2560` rows accumulating slots `0..9` in fixed top-k order weighted by `routingWeight[slot]`).
- **Gate:** 4-way sliced `moe_fused10_*` summed across ranks `0..3` matches un-sliced whole-expert CPU oracle within `1e-4`; achieves `~70 GiB/s` on M2.

#### M2-3: GDN, QSA, HC, PLE Kernels & Unsharded 32K Parity (`MetalBackend`)
- **Files:** `Sources/MetalBackend/Shaders/{gdn,qsa,hc_ple}.metal`, `Sources/MetalBackend/{GDNOps,QSAOps,HCOps,PLEOps}.swift`, `Tests/MetalBackendTests/`.
- **Spec:** `gdn_conv_decode`, `gdn_delta_decode`, `gdn_gated_norm` (**strictly per-head `Dv = 128`**, zero cross-node reduction), `qsa_norm_rope_and_kv8_write`, `qsa_indexer_pool_score`, `qsa_select_decode`, `qsa_sparse_attention_decode`, `hc_read_norm`, `hc_write_inject`, and the composed PLE decode block with explicit `PLEConvolutionState`.
- **Corrected primitive contracts:** Q/K weighted per-head RMSNorm precedes NeoX half RoPE (`64/256`, `theta = 10,000,000`); query+gate heads stay interleaved and sigmoid-gate attention output. KV8 is unsigned affine group-64 with FP16 scale+bias, not symmetric per-head Int8. The four-head indexer pools raw keys by four, applies stored norms and full 128-D RoPE, sums per-head `relu(dot)` without `1/sqrt(D)`, and implements exact descending-score/lower-index selection with forced ragged tail and `budget + 3` width. PLE flattens 16×160 FP16 gathers, projects key/value, grouped-normalizes key/query/gated state, adds unnormalized gated value plus separate SiLU dilated convolution, and carries exactly nine rows.
- **Gate:** All primitive unit tests pass against independent numerical CPU oracles, including nonzero positions, rotation boundaries, KV8 edge cases, score ties, visible-key `2051/2052`, partial blocks, and nonzero PLE history. The unsharded 48-layer FP16 reference on the 24 GB MacBook, frozen 32K output parity, and separate KV8 qualification remain open; corrected primitives are not a model-correctness claim.

---

### Milestone 3 — Verified SSDAI Source & V3 Reshaping Packer (`Packer`)

#### M3-1: Freeze Verified SSDAI Source Receipt & Routing Traces
- **Files:** `docs/redesign/model-source-receipt.md`, `benchmark/qwen38_routing_trace.py`.
- **Spec:** Verify completed TT `--bits 4 --rest-8bit` SSDAI install (`4-bit` experts, `16-bit` FP16 PLE, `8-bit` rest, `BF16` norms/convs, `linear_attn.norm.weight: BF16 [128]`), record SHA-256 receipts, and capture frozen 32K prompts, reference outputs, and routing traces. Record that the verified source contains no `mtp.*` entries; do not infer MTP capability.
- **Gate:** Receipt and trace schemas validated and reproducible.

#### M3-2: Deterministic V3 Reshaping Packer & Strict Loader (`Packer`)
- **Files:** `Sources/Packer/{SSDAIReader,TilePacker,V3Packer,PackageLoader}.swift`, `Tests/PackerTests/`.
- **Spec:** Read SSDAI once and emit four `41.48 GiB` node packages under `~/Downloads/TTDD/models/qwen38-flash-next-hybrid/node{1..4}/` (`dense.bin`, `embed_tokens.bin`, `routed_experts.bin` with `544/816 KiB` rotated slices, `ple_ngram.bin`, `manifest.json` `formatVersion = 2`, `receipt.json`). `PackageLoader` MUST reject `.synthetic`, `.unverified`, symlink escapes, and SHA-256 mismatches.
- **Gate:** Round-trip test reconstructs every original SSDAI matrix bit-for-bit from the 4 node packages; loader rejects all tampered/unverified fixtures.

---

### Milestone 4 — 4-Node Distributed Runtime & Phase A (`Runtime`, ~8.2 tok/s)

#### M4-1: Synchronized Global Expert Cache & 4-Reader NVMe Streamer (`Runtime`)
- **Files:** `Sources/Runtime/{GlobalExpertCache,NVMeSliceReader,SessionState}.swift`.
- **Spec:** Deterministic synchronized LRU/S3-FIFO cache (`2,035–2,345` global slots = `1.31–1.51 GiB/node`, preallocated `835,584 B` 16 KiB-aligned `MTLBuffer`s), 4-worker `F_NOCACHE` `pread` pool reading directly into cache slot pointers, and demand-grown 32K `SessionState` (`≤ 256 MiB/node`).
- **Gate:** Unit tests verify zero cache drift across 4 ranks and zero-swap `phys_footprint ≤ 4.0 GiB`.

#### M4-2: One-Layer Hybrid Gate (GDN + QSA + 4-Way Sliced MoE) (`Runtime`)
- **Files:** `Sources/Runtime/LayerExecutor.swift`, `Tests/RuntimeTests/LayerExecutorTests.swift`.
- **Spec:** 6-step per-layer loop using 2 Metal CBs (`CB1` attention/GDN → `10 KiB` BI 2-hop all-reduce → `CB2a` HC+router+cached hits overlapped with 4R NVMe misses → `CB2b` fused miss Q4 GEMV + sliced shared → `10 KiB` BI 2-hop all-reduce → `hc_write`).
- **Gate:** Real 1-layer GDN + 1-layer QSA match M2-3 unsharded reference; slowest-node timing projects `~120 ms/tok` (`~8.2 tok/s`).

#### M4-3: Full 48-Layer Phase A Runtime, 32K Prefill & Checkpointing (`Runtime`)
- **Files:** `Sources/Runtime/{ModelRunner,Checkpoint}.swift`.
- **Spec:** Compose all 48 layers (layer-1 PLE `5 KiB` gather, on-demand SSD `embed_tokens` + `10 KiB` broadcast, final HC mix, sharded `lm_head`, `globalArgmax` / sampled decode), chunked 32K prefill, full-state checkpoint/restore (KV8 + pooled indexer + GDN + HC + PLE), and clean abort on link/disk error.
- **Gate:** 4-node 32K prefill+decode matches reference, `phys_footprint ≤ 4.0 GiB`, `vm.swapusage = 0`, Phase A ledger published (`~8.1–8.3 tok/s`).

---

### Milestone 5 — CLI, Phase B Prefetch/MTP & 10+ tok/s Release Qualification (`CLI`)

#### M5-1: Unified CLI & Cluster Diagnostics (`CLI`)
- **Files:** `Sources/CLI/main.swift`.
- **Spec:** Subcommands `pack`, `bench-ring`, `bench-nvme`, `run-layer`, and `run` with structured per-token GPU/SSD/comm/memory/idle ledgers.
- **Gate:** End-to-end CLI smoke test passes on 4-node cluster.

#### M5-2: Phase B1 — Cross-Layer Predictive SSD Prefetch (`Runtime`)
- **Files:** `Sources/Runtime/PredictivePrefetcher.swift`.
- **Spec:** Predict layer `l+1` top-k misses after layer `l`'s `attn_hc` write and prefetch `544/816 KiB` slices on idle NVMe queues during layer `l`'s MoE + comm window.
- **Gate:** Bit-identical outputs, `phys_footprint ≤ 4.0 GiB`, measurable net drop in exposed SSD (target ≥ 35% hidden → ≥ `10.4 tok/s`).

#### M5-3: Phase B2 — Qwen 3.8 MTP Speculative Decoding (Blocked) & 10+ tok/s Gate (`Runtime`)
- **Files:** Future `Sources/Runtime/MTPSpeculativeDecoder.swift`, release qualification report.
- **Spec:** BF16 MTP conversion and four-package packing are complete (`present_packed`; `phaseB2Ready = false`). Implement the official draft dataflow and separate draft state, starting with `K = 1` correctness before `K = 2..3` and lossless rejection sampling. Run the full qualification matrix only after execution exists. No MTP throughput claim is allowed.
- **Gate:** Sustained post-warmup **≥ 10.0 decode tok/s** at 32K with all correctness and ≤ 4.0 GiB zero-swap memory gates green in the same configuration.

#### M5-4: ANE Distributed Prefill (Required)
- **Files:** Future ANE prefill graph/partition runtime under `Sources/Runtime/`, fixed-shape model artifacts generated on the MacBook, and node runtime metadata under `~/Downloads/TTDD`.
- **Requirement:** Distributed prefill computation must execute on the Apple Neural Engine, including the Qwen GDN/QSA/HC/PLE and streamed-MoE layer schedules. Existing Metal prefill primitives are intermediate infrastructure, not satisfaction of this gate.
- **Implementation constraints:** Use fixed-shape ANE graph partitions and chunked execution up to 32K without retaining the full 32K activation trace. Preserve BF16/FP16 source numerics, quantized weight layouts, exact QSA selections/routes/PLE rows, checkpoint semantics, and the ≤ 4.0 GiB/node zero-swap ceiling. Compile/package artifacts on the MacBook; deploy only binaries and required runtime artifacts to M2 nodes. Any C/C++ support code uses `-O2`; Swift products target `apple-m2`.
- **Gate:** Prove ANE assignment for every prefill graph rather than inferring it from CoreML use. Compare against the approved unsharded FP16 reference with predeclared tolerances and exact discrete decisions, repeat for determinism, and measure loaded 32K prefill latency/memory on all four nodes. A CPU/GPU fallback is a failed gate, not an ANE result.

---

### Milestone 6 — Post-Release & Cluster Scaling

#### M6-1: Dedicated Switch LAN Control Plane (Offload Admin Traffic from TB4 Ring)
- **Scope:** Connect the Gigabit Ethernet LAN ports of all 4 Mac minis to a dedicated switch and move all administrative, SSH, deployment, health-check, telemetry, and control-plane traffic onto the LAN interface so the Thunderbolt 4 ring carries exclusively hot-path tensor collectives (`allReduceFP32`, `broadcast`, `allGather`, `globalArgmax`).
- **Gate:** Zero administrative/SSH/telemetry packets on the TB4 ring interfaces during decode; measured jitter and p99 `10 KiB` BI 2-hop all-reduce tail latency documented before vs. after isolation.

#### M6-2: 8-Node Cluster Scaling Investigation (+4 Mac minis)
- **Scope:** Model and benchmark the throughput, memory, NVMe, and ring-latency impact of scaling TTDD from 4 to 8 Mac minis (e.g., 8-way group-64 expert slicing `64/128` channels/node vs. 4-way TP × 2-way pipeline/data-parallel hybrid, `~21 GiB/node` NVMe footprint, 2× aggregate SSD bandwidth & RAM cache capacity, and BI 4-hop vs. 2D torus/mesh collective cost).
- **Gate:** Quantitative scaling report in `docs/redesign/` with measured/projected tok/s, per-node RAM/SSD budget, collective latency model, and a clear go/no-go architecture recommendation for an 8-node TTDD cluster.
