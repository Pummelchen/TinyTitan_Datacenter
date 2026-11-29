# TTDD Plan V3 — Detailed Coding Blueprint (Step-by-Step Implementation Guide)

> **Audience:** Any AI coding agent or engineer implementing TTDD Plan V3 in Swift 6.4. Every module, file path, struct, binary layout, Metal kernel signature, wire protocol header, and test gate is specified explicitly so no design decisions need to be guessed.
>
> **Architecture Spec:** [2026-11-29-distributed-engine-design-v3.md](2026-11-29-distributed-engine-design-v3.md)  
> **High-Level Plan:** [2026-11-29-implementation-plan-v3.md](2026-11-29-implementation-plan-v3.md)  
> **Empirical Benchmarks:** [2026-11-29-plan-v2-audit-and-benchmarks.md](2026-11-29-plan-v2-audit-and-benchmarks.md), [2026-11-29-plan-v3-reshaping-benchmarks.md](2026-11-29-plan-v3-reshaping-benchmarks.md)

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
- **TRAP 5 — Task 3 host:** Unsharded FP16 reference requires `~6 GiB` before expert slots. Run Task 3 on the **24 GB MacBook**, never on an 8 GB Mac mini node.
- **TRAP 6 — Memory ceiling:** Keep per-node physical footprint **≤ 3.6–3.8 GiB** with `vm.swapusage` = 0 sustained swap.

---

## 1. Target & File Architecture (`Package.swift`)

Add targets incrementally as you reach each milestone. Final target graph:

```text
Package.swift (swift-tools-version: 6.4, macOS 26, Swift 6, -warnings-as-errors)
├── TTDDCore          (DONE)  Sources/TTDDCore/Identity.swift
├── TTDDPackage       (DONE)  Sources/TTDDPackage/{Types,Manifest,Ownership}.swift
│                     (ADD)   Sources/TTDDPackage/PathContainment.swift
├── TTDDTransport     (M1)    Sources/TTDDTransport/{Frame,Topology,DirectSocket,RingTransport}.swift
├── TTDDMetal         (M2)    Sources/TTDDMetal/{MetalContext,Shaders/*.metal,DenseOps,SlicedMoEOps,GDNOps,QSAOps,HCOps,PLEOps}.swift
├── TTDDPacker        (M3)    Sources/TTDDPacker/{SSDAIReader,TilePacker,V3Packer,PackageLoader}.swift
├── TTDDRuntime       (M4-M5) Sources/TTDDRuntime/{GlobalExpertCache,NVMeSliceReader,SessionState,LayerExecutor,ModelRunner,Checkpoint}.swift
└── TTDDCLI           (M6)    Sources/TTDDCLI/main.swift (pack, bench-ring, bench-nvme, run-layer, run)
```

Dependencies:
- `TTDDPackage` → `TTDDCore`
- `TTDDTransport` → `TTDDCore`
- `TTDDMetal` → `TTDDCore`, `TTDDPackage`
- `TTDDPacker` → `TTDDCore`, `TTDDPackage`
- `TTDDRuntime` → `TTDDCore`, `TTDDPackage`, `TTDDTransport`, `TTDDMetal`, `TTDDPacker`
- `TTDDCLI` → `TTDDRuntime`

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
- **Pre-folded exact constants (applied once during packing, zero quality loss):**
  - `hc_read`: fold `0.25` (`1 / HC`) into `input_mix_weight_down` scales/biases (or apply in kernel).
  - `hc_write`: fold `0.25` into `block_inject_weight`.
  - `gdn`: fold `1 / sqrt(128.0)` into `linear_attn.norm.weight` (`BF16 [128]`), and store `exp(A_log)` in FP32 `[48]` (sliced to `[12]` per node).

### 2.3 `TTDDTransport` Wire Frame Header (32 Bytes, Little-Endian)

Every message on the direct `10.44.x.x` TCP links starts with this exact 32-byte header followed by `payloadLength` raw bytes:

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

- **Handshake rule:** On connection open, both peers exchange a `messageType = 1` frame carrying the full 32-byte `ClusterIdentity.canonicalDigest()`. Any mismatch immediately closes the socket and aborts the run.
- **Validation rule:** Every received frame must match `magic`, `protocolVersion`, `clusterDigestPrefix`, expected `sequenceID`, and `payloadLength <= 4_194_304`. Any violation throws `TransportError.protocolViolation` and aborts cleanly (never silent retry).

---

## 3. Milestone-by-Milestone Coding Plan

### Milestone 1 — `TTDDTransport` + `PathContainment` + `ssd_bench` Fix (Source-Independent)

**Files to create/edit:**
1. `Sources/TTDDPackage/PathContainment.swift`:
   - `public enum PathContainment { public static func resolveContainedFile(relativePath: PackagePath, under root: URL) throws -> URL }`
   - Walk every path component under `root`, call `lstat` on each prefix, reject any symlink (`S_ISLNK`), resolve `realpath`, and assert `resolved.hasPrefix(canonicalRoot + "/")`.
2. `Sources/TTDDTransport/Topology.swift`:
   - `RingTopology` mapping ranks `0..3` to `(bindPrevIP, connectNextIP, port)` (supports both `10.44.x.x` production ring and `127.0.0.1` local 4-rank loopback for unit tests!).
3. `Sources/TTDDTransport/DirectSocket.swift`:
   - POSIX `socket`, `setsockopt` (`TCP_NODELAY = 1`, `SO_NOSIGPIPE = 1`, `SO_SNDBUF = 4 MiB`, `SO_RCVBUF = 4 MiB`, `SO_REUSEADDR = 1`), `sendAll`, `recvAll` with explicit timeout (`SO_RCVTIMEO` / `SO_SNDTIMEO`).
4. `Sources/TTDDTransport/RingTransport.swift`:
   - Dedicated `DispatchQueue`s (`qos: .userInteractive`) for simultaneous `sendNext`, `sendPrev`, `recvNext`, `recvPrev`.
   - Preallocated 64-byte-aligned scratch buffers (`bSelf`, `bPrev`, `bNext`, `bOpp`).
   - Exact **Bidirectional 2-Hop Ring** methods:
     - `func allReduceFP32(inPlace ptr: UnsafeMutablePointer<Float>, count: Int, layer: UInt8) throws`:
       - Hop 1: simultaneously send `ptr` → `next` & `prev`; recv `bPrev` ← `prev` and `bNext` ← `next`.
       - Hop 2: simultaneously send `bPrev` → `next`; recv `bOpp` ← `prev`.
       - Map `(bSelf, bPrev, bNext, bOpp)` to canonical rank pointers `(p0, p1, p2, p3)` and compute `ptr[i] = (p0[i] + p1[i]) + (p2[i] + p3[i])` for `0..<count` (guaranteed bit-identical across all 4 ranks!).
     - `func broadcast(root: Rank, buffer: UnsafeMutableRawPointer, byteCount: Int) throws` (2-hop BI).
     - `func allGather(local: UnsafeRawPointer, output: UnsafeMutableRawPointer, chunkBytes: Int) throws` (2-hop BI, places rank `r` at `output + r * chunkBytes`).
     - `func globalArgmax(localLogit: Float, localToken: UInt32) throws -> (logit: Float, token: UInt32)` (8-byte BI 2-hop all-gather; tie-break by **smaller `token`**).
5. `benchmark/ssd_bench.py`:
   - Fix `create_file()` to call `set_nocache(output.fileno())` before writing so 8 GB nodes never suffer UBC write pollution.

**Milestone 1 Acceptance Gate:**
- `swift test --filter TTDDPackageTests` (including symlink-escape tests for `PathContainment`).
- `swift test --filter TTDDTransportTests` running a **4-rank in-process loopback ring** verifying:
  - Bit-identical FP32 `allReduceFP32` across all 4 ranks for `2560` floats.
  - Exact `broadcast`, `allGather` (`5120 B`), and `globalArgmax` (including exact tie-break on equal logits).
  - Clean abort on corrupt magic, wrong `clusterDigestPrefix`, truncated payload, and peer disconnect.
- Loaded 4-node Thunderbolt benchmark (`96 × 10 KiB` + embed/PLE/argmax) ≤ `18 ms` p99.

---

### Milestone 2 — `TTDDMetal` Kernels & Unsharded Reference (Task 3, Run on 24 GB MacBook)

**Files to create:**
1. `Sources/TTDDMetal/MetalContext.swift`: `MTLDevice`, `MTLCommandQueue`, compiled shader library, `MTLSharedEvent` helpers, buffer pool with 16 KiB alignment.
2. `Sources/TTDDMetal/Shaders/gemv_q8.metal`:
   - `gemv_q8_g64_inline`: 1 simdgroup (32 threads) per output row, 4 rows/threadgroup (128 threads), reads inline 68-byte Q8 tiles (`16 × UInt32` + `BF16` scale + `BF16` bias), accumulates in FP32.
3. `Sources/TTDDMetal/Shaders/moe_sliced_q4.metal`:
   - **`moe_fused10_gate_up_swiglu_q4`**: Dispatches a single 2D grid covering all 10 active local slices (`C_k ∈ {128, 192}`, total `~1,600` rows per layer). Each simdgroup reads 1 interleaved `(gate_row, up_row)` pair (40 inline Q4 tiles each), computes `silu(gate_dot) * up_dot` in registers, and writes FP32 `hidden[slot][row]`.
   - **`moe_fused10_down_accum_q4`**: Single grid over `2560` output rows. For each output row, loops `slot = 0..9` in **fixed top-k order**, computes `dot(down_slice[slot][row], hidden[slot]) * routingWeight[slot]`, and accumulates into `out[row]`.
4. `Sources/TTDDMetal/Shaders/gdn.metal`:
   - `gdn_conv_decode` (depthwise K=4 + SiLU + tail shift).
   - `gdn_delta_decode` (12 local V-heads, `DK = DV = 128`, FP32 recurrent state `[12, 128, 128]`).
   - `gdn_gated_norm` (**STRICTLY per-head over `Dv = 128`** using `linear_attn.norm.weight [128]` and `sigmoid(z)` — **NO cross-head or cross-node reduction!**).
5. `Sources/TTDDMetal/Shaders/qsa.metal`:
   - `qsa_rope_and_kv8_write` (NeoX RoPE over first 64 dims, group-64 KV8 write).
   - `qsa_indexer_pool_score` (pools every 4th token into `pooled[b]` and drops raw keys for completed blocks; scores `relu(q @ pooled.T).sum(head)` and keeps top `2048 + 3` by `(score desc, block asc)`).
   - `qsa_sparse_attention_decode` (6 local Q-heads attending to 1 local KV8 head over kept indices + `sigmoid(gate)`).
6. `Sources/TTDDMetal/Shaders/hc_ple.metal`:
   - `hc_read_norm`, `hc_write_inject`, `ple_gate_and_conv` (grouped RMSNorm, signed-sqrt gate, dilated conv K=4 dilation=3).

**Milestone 2 Acceptance Gate (24 GB MacBook):**
- `swift test --filter TTDDMetalTests`: every kernel matches a pure-Swift FP64/FP32 CPU oracle within `1e-3` max abs error on random inputs, AND **4-way sliced `moe_fused10_*` summed across ranks `0..3` matches un-sliced whole-expert CPU oracle within `1e-4`**.
- Once Task 1 SSDAI install completes: unsharded 48-layer FP16-state reference matches Task 1 frozen outputs at 32K; KV8 passes separate parity gate.

---

### Milestone 3 — `TTDDPacker` & `PackageLoader` (Task 2B, Gated on Task 1 SSDAI Install)

**Files to create:**
1. `Sources/TTDDPacker/SSDAIReader.swift`: Reads verified SSDAI manifest, safetensors/binary weight tables, `ple_constants.json`, and `ngram_table.bin`. Asserts `linear_attn.norm.weight` shape is `[128]` and routed experts are `4-bit` group-64 `[512, 640, 2560]`.
2. `Sources/TTDDPacker/TilePacker.swift`: Pure functions converting SSDAI `(packed, scales, biases)` into V3 inline Q4/Q8 tiles and building `557,056 B` / `835,584 B` sliced expert records (zero re-quantization!).
3. `Sources/TTDDPacker/V3Packer.swift`:
   - Reads the verified SSDAI source once, writes 4 node packages under `~/Downloads/TTDD/models/qwen38-flash-next-hybrid/node{1..4}/`:
     - `payloads/dense.bin` (sharded GDN/QSA/shared/LM head + replicated HC/router/PLE proj/indexer)
     - `payloads/embed_tokens.bin` (vocabulary-sharded `/4`, on-demand SSD)
     - `payloads/routed_experts.bin` (4-way `192/192/128/128` rotated slices, 16 KiB-aligned)
     - `payloads/ple_ngram.bin` (4 of 16 prime-sized FP16 heads)
     - `manifest.json` (`NodePackageManifest`, `formatVersion = 2`, `verificationState = .verified`) + `receipt.json` (SHA-256 of every payload file + source SSDAI digest).
   - Supports atomic write + resume.
4. `Sources/TTDDPacker/PackageLoader.swift`:
   - **MUST reject `.synthetic` and `.unverified` manifests!**
   - Validates `PathContainment.resolveContainedFile` for every payload path, verifies SHA-256 receipts, and `NodePackageManifest.validateCluster` across all 4 manifests before opening any file.

**Milestone 3 Acceptance Gate:**
- `swift test --filter TTDDPackerTests`: round-trip test packs synthetic SSDAI tensors into 4 node packages and **reconstructs every original matrix bit-for-bit** from the 4 node packages!
- Rejects `.synthetic`, `.unverified`, corrupted payload byte, symlink escape, and missing shard.
- Real SSDAI pack produces `~41.48 GiB/node`.

---

### Milestone 4 — `TTDDRuntime` Core & One-Layer Distributed Gate (Tasks 5–6)

**Files to create:**
1. `Sources/TTDDRuntime/GlobalExpertCache.swift`:
   - Deterministic synchronized LRU (and optional S3-FIFO) keyed by `(layer: UInt8, expert: UInt16)` with capacity `2,035–2,345` slots (`1.31–1.51 GiB/node`).
   - Because every node sees the exact same `RoutePlan` in the exact same order, cache state is **100% identical across all 4 nodes with zero cache-coherence traffic**.
   - Each slot owns a preallocated `835,584 B` (16 KiB-aligned) `MTLBuffer` (`storageModeShared`).
2. `Sources/TTDDRuntime/NVMeSliceReader.swift`:
   - Opens `routed_experts.bin` with `O_RDONLY` + `fcntl(fd, F_NOCACHE, 1)`.
   - Pool of **4 dedicated `DispatchQueue` reader workers** (`qos: .userInteractive`) reading directly into target cache slot `MTLBuffer.contents()` pointers via `pread()`.
   - Exposes `func loadMissingSlices(_ misses: [(layer: UInt8, expert: UInt16, dstBuffer: MTLBuffer)]) throws` returning when all misses finish (or streaming completion events per slice).
3. `Sources/TTDDRuntime/SessionState.swift`:
   - Demand-grown 32K buffers (`≤ 256 MiB/node`): pairwise KV8 (`204 MiB` max), pooled-only FP16 indexer (`24 MiB` max + 4-token active tail), sharded FP32 GDN (`27.5 MiB`), PLE conv (`0.35 MiB`), HC wide stream (`40 KiB`), token history.
4. `Sources/TTDDRuntime/LayerExecutor.swift`:
   - Exact per-layer decode loop (grouping GPU ops into **2 Metal command buffers per layer** — never `waitUntilCompleted` per tiny op!):
     1. **CB1 (Attention/GDN):** `hc_read(attn)` → GDN (with local per-head `[128]` norm) or QSA → `out_proj` partial.
     2. **Comm 1:** `transport.allReduceFP32(attnOut, count: 2560, layer: l)` (`10 KiB` BI 2-hop).
     3. **CB2a (HC + Router + Hit Experts):** `hc_write(attn)` → `hc_read(mlp)` → router top-10 (FP32, ascending tie-break).
     4. **Overlap:** Immediately launch `nvmeReader.loadMissingSlices(misses)` on the 4 NVMe threads **while** GPU executes cached-hit slices + sliced shared expert.
     5. **CB2b (Miss Experts + Combine):** Wait for `nvmeReader`, run fused Q4 GEMV on loaded miss slices, accumulate in fixed top-k order `0..9` + gated shared partial.
     6. **Comm 2:** `transport.allReduceFP32(moeOut, count: 2560, layer: l)` (`10 KiB` BI 2-hop) → `hc_write(mlp)`.
5. `Sources/TTDDRuntime/ModelRunner.swift` & `Checkpoint.swift`:
   - Full 48-layer loop (PLE at layer 1, on-demand SSD `embed_tokens` + `10 KiB` broadcast, final HC read, sharded `lm_head`, `globalArgmax` / sampled decode).
   - Chunked distributed prefill + full-state checkpoint/restore (KV8 + pooled indexer + GDN + HC + PLE) + clean abort on any transport/NVMe error.

**Milestone 4 Acceptance Gate (4× Mac mini M2 8 GB):**
- **Task 5 One-Layer Gate:** 1 real GDN layer + 1 real QSA layer match Task 3 unsharded reference within predeclared tolerances; slowest-node loaded layer time projects `~120 ms/token` (`~8.2 tok/s`).
- **Task 6 Full 48-Layer Phase A Gate:** 32K prefill + decode matches reference; every node `phys_footprint ≤ 3.8 GiB` with `vm.swapusage = 0`; complete GPU/SSD/comm/idle timing ledger published.

---

### Milestone 5 — `TTDDCLI` & Phase B Latency Hiding / MTP (Task 7, 10+ tok/s Gate)

**Files to create:**
1. `Sources/TTDDCLI/main.swift`: Subcommands `pack`, `bench-ring`, `bench-nvme`, `run-layer`, `run`.
2. `Sources/TTDDRuntime/PredictivePrefetcher.swift` (**Phase B1**):
   - After `attn_hc` write in layer `l`, run a lightweight lookahead (layer `l+1` router on current residual or learned/shadow predictor) to prefetch top predicted misses for layer `l+1` on idle NVMe worker slots during layer `l`'s MoE GPU + comm window.
   - Must never alter numerical outputs or exceed `≤ 3.8 GiB` footprint.
3. `Sources/TTDDRuntime/MTPSpeculativeDecoder.swift` (**Phase B2**):
   - Uses the checkpoint's `mtp.*` draft head (`mtp.hyper_connection_mixer.*`, `mtp.layers.0.*`) to draft `K = 2..3` tokens and verify them in a single batched sliced-expert pass with lossless rejection sampling.

**Milestone 5 Acceptance Gate (Final Release Qualification):**
- Sustained post-warmup single-stream decode **≥ 10.0 tok/s** at 32K across all 4 nodes.
- All correctness gates green (greedy & sampled) and **≤ 3.8 GiB zero-swap** memory gate green in the **exact same configuration**.
- Clean failure recovery verified for link disconnect, timeout, corrupt frame, missing shard, and short read.
