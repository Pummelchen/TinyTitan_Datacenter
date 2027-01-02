import Darwin
import Foundation
import Metal
import MetalBackendV2
import Package

/// `10 x 4`-Block Macro-`MTLCommandBuffer` GPU Executor + Early `gateReady -> slotsReady` Handshake (`V2-M2.4`).
///
/// Encodes the entire `40`-block Mistral 5 Nano (`NemoChonk`) forward pass into exactly **`10` Macro-`MTLCommandBuffer`s**
/// (`4` blocks per CB: `0..3`, `4..7`, ..., `36..39` + final readout), synchronized via two monotonic `MTLSharedEvent`s per wave:
/// - `ringEvent` (polled by `P-Core 1`): **exactly `72` block AllReduce barriers** (`4` Dense * `2` + `8` NoFFN * `1` + `28` MoE * `2` = `72`, advancing `rSeq` by `144`!).
/// - `slotEvent` (polled by `P-Core 2`): **exactly `28` early `gateReady -> slotsReady` handshakes** (advancing `sSeq` by `56`!).
/// - Strictly ends every `MTLComputeCommandEncoder` (`enc.endEncoding()`) BEFORE issuing `cb.encodeSignalEvent(...)` / `cb.encodeWaitForEvent(...)`!
public final class V2MacroBlockExecutor: @unchecked Sendable {
    /// `V3-IDEA-25`: macro-CB grouping count (must divide 40).
    /// Default `1` = one 40-block CB (`~73` encoders, under the `~80`/CB
    /// scheduler guideline), which removed `9` inter-CB handoff gaps
    /// (`-1.56 ms` S1, `-1.15 ms` S4, `-1.45 ms` S2-distinct paired A/B, exact
    /// greedy sequences). `TTDD_V3_MACRO_CB_COUNT=10|5|4|2` restores finer
    /// CB splitting for A/B.
    public static let macroCBCount: Int = {
        guard let raw = ProcessInfo.processInfo.environment["TTDD_V3_MACRO_CB_COUNT"],
              let v = Int(raw), v >= 1, v <= 40, 40 % v == 0 else { return 1 }
        return v
    }()
    public struct BlockKindDescriptor: Equatable, Sendable {
        public let blockIndex: Int
        public let mixer: Mistral5NanoModelGeometry.Mixer
        public let ffn: Mistral5NanoModelGeometry.FFN
        public let mixerLayer: Int
        public let ffnLayer: Int?
        public let gdpOrdinal: Int  // 0..<32 if mixer == .gdp, else -1
        public let sparseOrdinal: Int // 0..<8 if mixer == .sparseMQA, else -1
        public let moeOrdinal: Int  // 0..<28 if ffn == .moe, else -1

        public init(
            blockIndex: Int,
            mixer: Mistral5NanoModelGeometry.Mixer,
            ffn: Mistral5NanoModelGeometry.FFN,
            mixerLayer: Int,
            ffnLayer: Int?,
            gdpOrdinal: Int,
            sparseOrdinal: Int,
            moeOrdinal: Int
        ) {
            self.blockIndex = blockIndex
            self.mixer = mixer
            self.ffn = ffn
            self.mixerLayer = mixerLayer
            self.ffnLayer = ffnLayer
            self.gdpOrdinal = gdpOrdinal
            self.sparseOrdinal = sparseOrdinal
            self.moeOrdinal = moeOrdinal
        }
    }

    /// Compact sub-allocation offsets inside `scratchRingBuffer` (`59,441,152 B` = `56.688 MiB`) for Wave `0` and Wave `1`
    /// (`11,649,024 B = 11.109375 MiB` used per wave; packed contiguously to reclaim ~40 MiB/wave for expert cache).
    public struct WaveScratchOffsets: Sendable {
        public static let waveStrideBytes: Int = 11_649_024 // 11.109375 MiB exact used scratch per wave (711 * 16,384 B)

        public let waveIndex: Int
        public let base: Int
        public let endOffset: Int // first byte after the last scratch allocation
        public let slotDescriptorTablesOffset: Int // 29 * 512 * 16 = 237,568 B (`moeOrd * 8192`)
        public let wideStreamsOffset: Int          // [32, 3, 3072] * 2 = 589,824 B
        public let xAttnOffset: Int                // [32, 3072] * 2 = 196,608 B
        public let xShortcutOffset: Int            // [32, 3072] * 2 = 196,608 B
        public let xFFNOffset: Int                 // [32, 3072] * 2 = 196,608 B
        public let zLatentOffset: Int              // [32, 768] * 2 = 49,152 B
        public let gateLogitsOffset: Int           // [32, 512] * 4 = 65,536 B
        public let top10IDsOffset: Int             // [32, 10] * 2 = 640 B (aligned 4096)
        public let top10WeightsOffset: Int         // [32, 10] * 4 = 1,280 B (aligned 4096)
        public let isPrimarySpineOffset: Int       // [32] * 1 B (aligned 4096)
        public let compactedPairsOffset: Int       // [320] * 4 B (aligned 4096)
        public let effectiveWeightsOffset: Int     // [320] * 4 B (aligned 4096)
        public let activeBucketsOffset: Int        // [320] * 24 B (aligned 16384)
        public let numActiveOffset: Int            // [2] UInt32 = 8 B: active count + route error flags
        public let moeIntermOffset: Int            // [320, 1024] * 4 = 1,310,720 B
        public let moePairLatentOffset: Int        // [320, 768] * 4 = 983,040 B
        public let denseOrSharedIntermOffset: Int  // [32, 3072] * 2 = 196,608 B
        public let gdpProjScratchOffset: Int       // q/k/v/gate/decay/beta + qNorm/kNorm = 2,097,152 B
        public let sparseScratchOffset: Int        // Q/K/V/selectedRows/treeMask = 1,048,576 B
        public let ringBufferOffset: Int           // [3840, 32] * 2 = 245,760 B (`0..<3072*M` attn/moe, `3072*M..<3840*M` routedLatent!)
        public let lmHeadLogitsOffset: Int         // [32, 65536] * 2 = 4,194,304 B

        public init(waveIndex: Int) {
            precondition(waveIndex == 0 || waveIndex == 1)
            self.waveIndex = waveIndex
            let b = waveIndex * Self.waveStrideBytes
            self.base = b
            var cur = b
            func alloc(_ bytes: Int, align: Int = 4_096) -> Int {
                cur = V2Constants.alignUp(cur, to: align)
                let out = cur
                cur += bytes
                return out
            }
            self.slotDescriptorTablesOffset = alloc(29 * 512 * 16, align: 16_384)
            self.wideStreamsOffset          = alloc(32 * 3 * 3_072 * 2)
            self.xAttnOffset                = alloc(32 * 3_072 * 2)
            self.xShortcutOffset            = alloc(32 * 3_072 * 2)
            self.xFFNOffset                 = alloc(32 * 3_072 * 2)
            self.zLatentOffset              = alloc(32 * 768 * 2)
            self.gateLogitsOffset           = alloc(32 * 512 * 4)
            self.top10IDsOffset             = alloc(4_096)
            self.top10WeightsOffset         = alloc(4_096)
            self.isPrimarySpineOffset       = alloc(4_096)
            self.compactedPairsOffset       = alloc(4_096)
            self.effectiveWeightsOffset     = alloc(4_096)
            self.activeBucketsOffset        = alloc(16_384)
            self.numActiveOffset            = alloc(4_096)
            self.moeIntermOffset            = alloc(320 * 1_024 * 4, align: 16_384)
            self.moePairLatentOffset        = alloc(320 * 768 * 4, align: 16_384)
            self.denseOrSharedIntermOffset  = alloc(32 * 3_072 * 2)
            self.gdpProjScratchOffset       = alloc(2 * 1_024 * 1_024, align: 16_384)
            self.sparseScratchOffset        = alloc(1 * 1_024 * 1_024, align: 16_384)
            self.ringBufferOffset           = alloc(3_840 * 32 * 2, align: 16_384)
            self.lmHeadLogitsOffset         = alloc(32 * 65_536 * 2, align: 16_384)
            self.endOffset = cur
            precondition(cur - b <= Self.waveStrideBytes, "wave scratch exceeded 51.1875 MiB budget")
        }

        @inline(__always)
        public func slotTableOffset(moeOrdinal: Int) -> Int {
            precondition(moeOrdinal >= 0 && moeOrdinal < 29)
            return slotDescriptorTablesOffset + moeOrdinal * (512 * 16)
        }
    }

    public struct BarrierEventRecord: Equatable, Sendable {
        public enum Kind: String, Equatable, Sendable {
            case attnAllReduce3072
            case fusedAttnAndLatentAllReduce3840
            case ffnOrMoEAllReduce3072
            case moeAttnAllReduce3072
            case latentAllReduce768
        }
        public let blockIndex: Int
        public let kind: Kind
        public let signalValue: UInt64
        public let waitValue: UInt64
        public let bf16ElementCount: Int
    }

    public struct SlotHandshakeRecord: Equatable, Sendable {
        public let blockIndex: Int
        public let moeOrdinal: Int
        public let signalValue: UInt64
        public let waitValue: UInt64
    }

    public struct EncodedPassPlan: @unchecked Sendable {
        public let macroCommandBuffers: [MTLCommandBuffer] // exact count == macroCBCount (`40 / count` blocks per CB)
        public let ringBarriers: [BarrierEventRecord]      // exact count == 72 (`rSeq` advances by 144)
        public let slotHandshakes: [SlotHandshakeRecord]   // exact count == 28 (`sSeq` advances by 56)
        public let ringEvent: MTLSharedEvent               // retained until GPU completion
        public let slotEvent: MTLSharedEvent
        public let nextRingSequence: UInt64
        public let nextSlotSequence: UInt64
    }

    public let device: MTLDevice
    public let blocks: [BlockKindDescriptor] // count == 40
    public let wideReadPSO: MTLComputePipelineState
    public let wideWriteInPlacePSO: MTLComputePipelineState
    public let wideWriteReadPSO: MTLComputePipelineState
    public let linearPipelines: Q8G32LinearPipelines
    public let moePipelines: BimodalLatentMoEPipelines
    public let attnPipelines: TreeGDPAndSparseMQAPipelines
    private static let signalOnlyFlag: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_SIGNAL_ONLY"] == "1"
    private static let noMacroBoundaryWaitFlag: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_NO_MACRO_BOUNDARY_WAIT"] == "1"
    private static let ringEveryValue: Int = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_V3_RING_EVERY"], let v = Int(raw) {
            return max(1, v)
        }
        return 1
    }()

    /// Zero-allocation runtime flag check for `V3-IDEA-64` Lever 1 (`TTDD_V3_BW_LEVER1 != "0"`, default ON; `=0` opts out).
    /// Eliminates `132` redundant explicit intra-encoder `encoder.memoryBarrier(scope: .buffers)` calls/step (`100` before
    /// `v2_aux_publish_ring` in `encodeRingStage` + `32` between `gdp_k0_v1` rollout and norm epilogue).
    /// Uses `Darwin.getenv` directly so per-step / per-layer checks incur zero heap allocation.
    @inline(__always)
    public static func isBandwidthLever1Enabled() -> Bool {
        guard let raw = Darwin.getenv("TTDD_V3_BW_LEVER1") else { return true }
        return !(raw[0] == 48 && raw[1] == 0) // != "0"
    }

    /// Builds the canonical `40`-block topology from `Mistral5NanoModelGeometry` (or verified default Nano block table when unit-testing without model files).
    public static func canonical40BlockTopology(geometry: Mistral5NanoModelGeometry? = nil) -> [BlockKindDescriptor] {
        if let geometry {
            var gdpOrd = 0
            var spOrd = 0
            var moeOrd = 0
            return geometry.blocks.map { blk in
                let g = (blk.mixer == .gdp) ? gdpOrd : -1
                if blk.mixer == .gdp { gdpOrd += 1 }
                let s = (blk.mixer == .sparseMQA) ? spOrd : -1
                if blk.mixer == .sparseMQA { spOrd += 1 }
                let m = (blk.ffn == .moe) ? moeOrd : -1
                if blk.ffn == .moe { moeOrd += 1 }
                return BlockKindDescriptor(
                    blockIndex: blk.block,
                    mixer: blk.mixer,
                    ffn: blk.ffn,
                    mixerLayer: blk.mixerLayer,
                    ffnLayer: blk.ffnLayer,
                    gdpOrdinal: g,
                    sparseOrdinal: s,
                    moeOrdinal: m
                )
            }
        }

        // Exact verified `node1` `cluster.json` 40-block table (`4` Dense, `8` NoFFN, `28` MoE = `72` barriers)
        let denseSet: Set<Int> = [0, 1, 38, 39]
        let noFFNSet: Set<Int> = [2, 6, 11, 16, 21, 26, 31, 35]
        let sparseSet: Set<Int> = [3, 7, 12, 17, 22, 27, 32, 36]

        var list: [BlockKindDescriptor] = []
        list.reserveCapacity(40)
        var subCursor = 0
        var gdpOrd = 0
        var spOrd = 0
        var moeOrd = 0
        for b in 0..<40 {
            let mixer: Mistral5NanoModelGeometry.Mixer = sparseSet.contains(b) ? .sparseMQA : .gdp
            let ffn: Mistral5NanoModelGeometry.FFN = denseSet.contains(b) ? .dense : (noFFNSet.contains(b) ? .none : .moe)
            let mixerLayer = subCursor
            let ffnLayer: Int?
            switch ffn {
            case .none:
                ffnLayer = nil
                subCursor += 1
            case .moe:
                ffnLayer = mixerLayer
                subCursor += 2
            case .dense:
                ffnLayer = mixerLayer + 1
                subCursor += 2
            }
            let g = (mixer == .gdp) ? gdpOrd : -1
            if mixer == .gdp { gdpOrd += 1 }
            let s = (mixer == .sparseMQA) ? spOrd : -1
            if mixer == .sparseMQA { spOrd += 1 }
            let m = (ffn == .moe) ? moeOrd : -1
            if ffn == .moe { moeOrd += 1 }
            list.append(
                BlockKindDescriptor(
                    blockIndex: b,
                    mixer: mixer,
                    ffn: ffn,
                    mixerLayer: mixerLayer,
                    ffnLayer: ffnLayer,
                    gdpOrdinal: g,
                    sparseOrdinal: s,
                    moeOrdinal: m
                )
            )
        }
        precondition(subCursor == 72 && gdpOrd == 32 && spOrd == 8 && moeOrd == 28)
        return list
    }

    public init(device: MTLDevice, geometry: Mistral5NanoModelGeometry? = nil) throws {
        self.device = device
        self.blocks = Self.canonical40BlockTopology(geometry: geometry)
        let variant = V3VariantRuntime.variant
        let shaderVariant: HobbitShaderVariant? = V3VariantRuntime.isVariant
            ? HobbitShaderVariant(
                centroidCount: variant.centroidCount,
                indexBits: variant.indexBits,
                packedBlockBytes: variant.packedBlockBytes,
                w2IndicesOffset: variant.w2IndicesOffset,
                w1ScalesOffset: variant.w1ScalesOffset,
                w2ScalesOffset: variant.w2ScalesOffset,
                w1OutliersOffset: variant.w1OutliersOffset,
                w2OutliersOffset: variant.w2OutliersOffset,
                w1GainsOffset: variant.w1GainsOffset,
                w2GainsOffset: variant.w2GainsOffset
            )
            : nil
        let bimodalSource = shaderVariant.map { BimodalLatentMoEShaders.source(for: $0) } ?? BimodalLatentMoEShaders.source
        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [
                Q8G32LinearShaders.source,
                bimodalSource,
                TreeGDPAndSparseMQAShaders.source
            ]
        )
        let dShaderLib: V2ShaderLibrary? = shaderVariant == nil
            ? nil
            : try V2ShaderLibrary(device: device, extraSources: [BimodalLatentMoEShaders.source])
        guard let rFn = shaderLib.library.makeFunction(name: "v2_wide_read_norm_bf16"),
              let wFn = shaderLib.library.makeFunction(name: "v2_wide_write_inplace_bf16"),
              let wrFn = shaderLib.library.makeFunction(name: "v2_wide_write_read_norm_bf16")
        else {
            throw NSError(domain: "V2MacroBlockExecutor", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing wide residual shader"])
        }
        self.wideReadPSO = try device.makeComputePipelineState(function: rFn)
        self.wideWriteInPlacePSO = try device.makeComputePipelineState(function: wFn)
        self.wideWriteReadPSO = try device.makeComputePipelineState(function: wrFn)
        self.linearPipelines = try Q8G32LinearPipelines(
            shaderLibrary: shaderLib,
            forceGEMVAllM: V3ExactMXFP4Runtime.enabled
        )
        self.moePipelines = try BimodalLatentMoEPipelines(
            shaderLibrary: shaderLib,
            dShaderLibrary: dShaderLib,
            variant: shaderVariant,
            forceGeneralTargetPath: V3ExactMXFP4Runtime.enabled
        )
        self.attnPipelines = try TreeGDPAndSparseMQAPipelines(shaderLibrary: shaderLib)
    }

    /// Per-block compute encoding callbacks so both full packed-trunk inference (`V2-M3.3` / `V2-M4.4`) and
    /// single-node `4,032 MiB`-free synthetic slab benchmarks (`V2MacroBlockExecutorTests`) share the exact
    /// `10 x 4`-block Macro-CB + `72`-barrier `ringEvent` + `28`-handshake `slotEvent` state machine!
    /// Callbacks receive an encoder owned by the executor.  The executor
    /// always calls `endEncoding()` before emitting any signal/wait command;
    /// callbacks must not create a second encoder or encode events themselves.
    public struct BlockComputeCallbacks {
        public let encodeAttention: (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeDenseFFN: (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeMoEShortcutAndGate: (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeMoERoutedExperts: (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeMoESharedAndShardedUp: (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeFinalReadoutAndLMHead: (_ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        public let encodeSlotReadyFlag: ((_ encoder: MTLComputeCommandEncoder, _ block: BlockKindDescriptor, _ slotSignal: UInt64, _ batchM: Int) -> Void)?
        public let encodeRingReadyPublish: ((_ encoder: MTLComputeCommandEncoder, _ srcByteOffset: Int, _ elementCount: Int, _ seq: UInt64) -> Void)?
        public let encodeMoESharedW1W2: ((_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void)?
        public let encodeMoERoutedUpAdd: ((_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void)?
        public let splitMoESync: Bool
        public let cpuShortcut: Bool
        public let sharedBeforeSlot: Bool

        public init(
            encodeAttention: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeDenseFFN: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoEShortcutAndGate: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoERoutedExperts: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoESharedAndShardedUp: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeFinalReadoutAndLMHead: @escaping (_ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeSlotReadyFlag: ((_ encoder: MTLComputeCommandEncoder, _ block: BlockKindDescriptor, _ slotSignal: UInt64, _ batchM: Int) -> Void)? = nil,
            encodeRingReadyPublish: ((_ encoder: MTLComputeCommandEncoder, _ srcByteOffset: Int, _ elementCount: Int, _ seq: UInt64) -> Void)? = nil,
            encodeMoESharedW1W2: ((_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void)? = nil,
            encodeMoERoutedUpAdd: ((_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void)? = nil,
            splitMoESync: Bool = false,
            cpuShortcut: Bool = false,
            sharedBeforeSlot: Bool = false
        ) {
            self.encodeAttention = encodeAttention
            self.encodeDenseFFN = encodeDenseFFN
            self.encodeMoEShortcutAndGate = encodeMoEShortcutAndGate
            self.encodeMoERoutedExperts = encodeMoERoutedExperts
            self.encodeMoESharedAndShardedUp = encodeMoESharedAndShardedUp
            self.encodeFinalReadoutAndLMHead = encodeFinalReadoutAndLMHead
            self.encodeSlotReadyFlag = encodeSlotReadyFlag
            self.encodeRingReadyPublish = encodeRingReadyPublish
            self.encodeMoESharedW1W2 = encodeMoESharedW1W2
            self.encodeMoERoutedUpAdd = encodeMoERoutedUpAdd
            self.splitMoESync = splitMoESync
            self.cpuShortcut = cpuShortcut
            self.sharedBeforeSlot = sharedBeforeSlot
        }
    }

    /// Encodes all `40` blocks into `10` Macro-`MTLCommandBuffer`s (`4` blocks per CB) using monotonic `ringEvent` (`rSeq`)
    /// and `slotEvent` (`sSeq`) signal/wait pairs (`0` `waitUntilCompleted()` calls mid-pass!).
    /// Both events must initially be idle at `initialSequence - 1`; the executor validates this instead of
    /// allowing a stale acknowledgment to satisfy the first wait.  Regular command buffers are used so
    /// callback-captured buffers remain alive until GPU completion.
    public func makeSplitPassController(
        queue: MTLCommandQueue,
        ringEvent: MTLSharedEvent,
        slotEvent: MTLSharedEvent,
        initialRingSeq: UInt64,
        initialSlotSeq: UInt64,
        batchM: Int,
        callbacks: BlockComputeCallbacks
    ) throws -> V2SplitPassController {
        precondition(blocks.count == 40 && batchM >= 1 && batchM <= 32)
        return try V2SplitPassController(
            queue: queue,
            ringEvent: ringEvent,
            slotEvent: slotEvent,
            initialRingSeq: initialRingSeq,
            initialSlotSeq: initialSlotSeq,
            batchM: batchM,
            blocks: blocks,
            callbacks: callbacks
        )
    }

    public func encodeForwardPass40Blocks(
        queue: MTLCommandQueue,
        ringEvent: MTLSharedEvent,
        slotEvent: MTLSharedEvent,
        initialRingSeq: UInt64,
        initialSlotSeq: UInt64,
        batchM: Int,
        commitImmediately: Bool = true,
        ringSync: Bool = true,
        slotSync: Bool = true,
        callbacks: BlockComputeCallbacks
    ) throws -> EncodedPassPlan {
        precondition(blocks.count == 40 && batchM >= 1 && batchM <= 32)
        let signalOnly = Self.signalOnlyFlag
        // Opt-in experiment (V3-RT-01 D3): skip the per-macro-CB boundary wait on
        // `ringEvent` value `rSeq - 1`. Every ring-buffer consume is already ordered
        // by its own per-barrier `encodeWaitForEvent`, so the blanket boundary wait
        // should be redundant; the flag exists to A/B that claim with the four-node
        // determinism gate (token sequences must stay identical). Default off.
        let noMacroBoundaryWait = Self.noMacroBoundaryWaitFlag
        let ringEvery = Self.ringEveryValue
        var ringOrdinal = 0
        var ringSyncGate: Bool { ringSync && (ringOrdinal % ringEvery) == 0 }
        func encodeWait(_ cb: MTLCommandBuffer, _ event: MTLSharedEvent, _ value: UInt64) {
            if !signalOnly { cb.encodeWaitForEvent(event, value: value) }
        }
        let expectedRingValue = initialRingSeq &- 1
        let expectedSlotValue = initialSlotSeq &- 1
        guard ringEvent.signaledValue == expectedRingValue,
              slotEvent.signaledValue == expectedSlotValue
        else {
            throw NSError(
                domain: "V2MacroBlockExecutor",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "events are not idle at initialSequence - 1 (ring \(ringEvent.signaledValue) != \(expectedRingValue), slot \(slotEvent.signaledValue) != \(expectedSlotValue))"]
            )
        }

        func withEncoder(_ cb: MTLCommandBuffer, _ body: (MTLComputeCommandEncoder) -> Void) throws {
            guard let encoder = cb.makeComputeCommandEncoder() else {
                throw NSError(domain: "V2MacroBlockExecutor", code: 4, userInfo: [NSLocalizedDescriptionKey: "failed to create compute encoder"])
            }
            body(encoder)
            encoder.endEncoding()
        }

        let skipIntraEncoderPublishBarrier = Self.isBandwidthLever1Enabled()

        @discardableResult
        func encodeRingStage(
            _ cb: MTLCommandBuffer,
            blockIndex: Int,
            kind: BarrierEventRecord.Kind,
            elementCount: Int,
            srcByteOffset: Int = 0,
            waitNow: Bool = true,
            _ body: (MTLComputeCommandEncoder) -> Void
        ) throws -> UInt64 {
            var waitValue: UInt64 = 0
            if ringSyncGate {
                if let publish = callbacks.encodeRingReadyPublish {
                    try withEncoder(cb) { encoder in
                        body(encoder)
                        if !skipIntraEncoderPublishBarrier {
                            encoder.memoryBarrier(scope: .buffers)
                        }
                        publish(encoder, srcByteOffset, elementCount, rSeq)
                    }
                    waitValue = rSeq &+ 1
                    if waitNow { encodeWait(cb, ringEvent, waitValue) }
                } else {
                    try withEncoder(cb) { encoder in body(encoder) }
                    cb.encodeSignalEvent(ringEvent, value: rSeq)
                    waitValue = rSeq &+ 1
                    if waitNow { encodeWait(cb, ringEvent, waitValue) }
                }
                ringBarriers.append(
                    BarrierEventRecord(
                        blockIndex: blockIndex,
                        kind: kind,
                        signalValue: rSeq,
                        waitValue: waitValue,
                        bf16ElementCount: elementCount
                    )
                )
                rSeq &+= 2
            } else {
                try withEncoder(cb) { encoder in body(encoder) }
            }
            if ringSync { ringOrdinal += 1 }
            return waitValue
        }

        func finishRingBarrier(
            _ cb: MTLCommandBuffer,
            blockIndex: Int,
            kind: BarrierEventRecord.Kind,
            elementCount: Int,
            srcByteOffset: Int = 0,
            _ body: (MTLComputeCommandEncoder) -> Void
        ) throws {
            _ = try encodeRingStage(
                cb, blockIndex: blockIndex, kind: kind,
                elementCount: elementCount, srcByteOffset: srcByteOffset,
                waitNow: true, body
            )
        }

        var rSeq = initialRingSeq
        var sSeq = initialSlotSeq
        let macroCount = Self.macroCBCount
        let blocksPerMacro = 40 / macroCount
        var macroCBs: [MTLCommandBuffer] = []
        macroCBs.reserveCapacity(macroCount)
        var ringBarriers: [BarrierEventRecord] = []
        ringBarriers.reserveCapacity(72)
        var slotHandshakes: [SlotHandshakeRecord] = []
        slotHandshakes.reserveCapacity(28)

        for macroIdx in 0..<macroCount {
            guard let cb = queue.makeCommandBuffer() else {
                throw NSError(domain: "V2MacroBlockExecutor", code: 2, userInfo: [NSLocalizedDescriptionKey: "failed to create Macro-CB #\(macroIdx)"])
            }
            cb.label = "ttdd.v2.macroCB.\(macroIdx)"
            if macroIdx > 0 && ringSync && !signalOnly && !noMacroBoundaryWait {
                // rSeq is the first sequence of this macro.  The preceding
                // macro's final ring acknowledgment is rSeq - 1.  This wait
                // orders macro buffers without adding a ring AllReduce.
                cb.encodeWaitForEvent(ringEvent, value: rSeq &- 1)
            }

            let blockStart = macroIdx * blocksPerMacro
            let blockEnd = blockStart + blocksPerMacro
            for bIdx in blockStart..<blockEnd {
                let blk = blocks[bIdx]
                switch blk.ffn {
                case .dense:
                    // Dense Block (`0, 1, 38, 39`): 2 ring barriers (`[3072, M]` attn + `[3072, M]` dense FFN)
                    try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .attnAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                        callbacks.encodeAttention(blk, encoder, batchM)
                    }
                    try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .ffnOrMoEAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                        callbacks.encodeDenseFFN(blk, encoder, batchM)
                    }

                case .none:
                    // Attention-only Block (`2, 6, 11, 16, 21, 26, 31, 35`): 1 ring barrier (`[3072, M]` attn), 0 FFN, 0 slotEvent!
                    try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .attnAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                        callbacks.encodeAttention(blk, encoder, batchM)
                    }

                case .moe:
                    // Parallel Shortcut-MoE Block (`28` blocks): 1 early `slotEvent` handshake + 2 ring barriers (`[3072, M]` + `[3072, M]`).
                    if slotSync && callbacks.splitMoESync,
                       let sharedOnly = callbacks.encodeMoESharedW1W2,
                       let routedUpAdd = callbacks.encodeMoERoutedUpAdd {
                        // Sub-step A: shortcut+gate -> slot ready flag (CPU shortcut path computes this on CPU
                        // concurrently with GPU attention, so the GPU skips the shortcut kernel entirely).
                        if !callbacks.cpuShortcut {
                            if let encodeFlag = callbacks.encodeSlotReadyFlag {
                                try withEncoder(cb) { encoder in
                                    callbacks.encodeMoEShortcutAndGate(blk, encoder, batchM)
                                    if !skipIntraEncoderPublishBarrier {
                                        encoder.memoryBarrier(scope: .buffers)
                                    }
                                    encodeFlag(encoder, blk, sSeq, batchM)
                                }
                            } else {
                                try withEncoder(cb) { encoder in callbacks.encodeMoEShortcutAndGate(blk, encoder, batchM) }
                                cb.encodeSignalEvent(slotEvent, value: sSeq)
                            }
                        }
                        // Sub-step B: attention -> publish `[3072, M]` attn partial (no wait yet!)
                        let attnWait = try encodeRingStage(
                            cb, blockIndex: blk.blockIndex, kind: .moeAttnAllReduce3072,
                            elementCount: 3_072 * batchM, srcByteOffset: 0, waitNow: false
                        ) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }
                        if callbacks.sharedBeforeSlot {
                            // Overlap shared W1+W2 with CPU shortcut/cache/DMA resolution:
                            // attention allreduce + CPU wide transition -> shared W1+W2
                            // (GPU busy while CPU resolves slots) -> wait slot -> routed.
                            encodeWait(cb, ringEvent, attnWait)
                            try withEncoder(cb) { encoder in sharedOnly(blk, encoder, batchM) }
                            encodeWait(cb, slotEvent, sSeq &+ 1)
                            slotHandshakes.append(
                                SlotHandshakeRecord(
                                    blockIndex: blk.blockIndex,
                                    moeOrdinal: blk.moeOrdinal,
                                    signalValue: sSeq,
                                    waitValue: sSeq &+ 1
                                )
                            )
                            sSeq &+= 2
                            let latentWait = try encodeRingStage(
                                cb, blockIndex: blk.blockIndex, kind: .latentAllReduce768,
                                elementCount: 768 * batchM, srcByteOffset: 3_072 * batchM * 2, waitNow: false
                            ) { encoder in callbacks.encodeMoERoutedExperts(blk, encoder, batchM) }
                            encodeWait(cb, ringEvent, latentWait)
                            try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .ffnOrMoEAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                                routedUpAdd(blk, encoder, batchM)
                            }
                        } else {
                            // Sub-step C: wait slot -> routed experts -> publish `[768, M]` latent partial (no wait yet!)
                            encodeWait(cb, slotEvent, sSeq &+ 1)
                            slotHandshakes.append(
                                SlotHandshakeRecord(
                                    blockIndex: blk.blockIndex,
                                    moeOrdinal: blk.moeOrdinal,
                                    signalValue: sSeq,
                                    waitValue: sSeq &+ 1
                                )
                            )
                            sSeq &+= 2
                            let latentWait = try encodeRingStage(
                                cb, blockIndex: blk.blockIndex, kind: .latentAllReduce768,
                                elementCount: 768 * batchM, srcByteOffset: 3_072 * batchM * 2, waitNow: false
                            ) { encoder in callbacks.encodeMoERoutedExperts(blk, encoder, batchM) }
                            // Sub-step D: wait attention allreduce / CPU wide transition -> shared W1+W2
                            // (latent allreduce overlaps this work) -> wait latent -> up shard add -> barrier2.
                            encodeWait(cb, ringEvent, attnWait)
                            try withEncoder(cb) { encoder in sharedOnly(blk, encoder, batchM) }
                            encodeWait(cb, ringEvent, latentWait)
                            try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .ffnOrMoEAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                                routedUpAdd(blk, encoder, batchM)
                            }
                        }
                    } else if slotSync && callbacks.cpuShortcut {
                        // CPU computes shortcut wideRead/down_proj/gate/routerTopK concurrently with GPU attention.
                        try withEncoder(cb) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }
                        encodeWait(cb, slotEvent, sSeq &+ 1)
                        slotHandshakes.append(
                            SlotHandshakeRecord(
                                blockIndex: blk.blockIndex,
                                moeOrdinal: blk.moeOrdinal,
                                signalValue: sSeq,
                                waitValue: sSeq &+ 1
                            )
                        )
                        sSeq &+= 2
                        try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .fusedAttnAndLatentAllReduce3840, elementCount: 3_840 * batchM) { encoder in
                            callbacks.encodeMoERoutedExperts(blk, encoder, batchM)
                        }
                        try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .ffnOrMoEAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                            callbacks.encodeMoESharedAndShardedUp(blk, encoder, batchM)
                        }
                    } else {
                        // Sub-step A: pre-attention shortcut wideRead + down_proj + gate -> signal `slotEvent = sSeq`
                        if slotSync, let encodeFlag = callbacks.encodeSlotReadyFlag {
                            try withEncoder(cb) { encoder in
                                callbacks.encodeMoEShortcutAndGate(blk, encoder, batchM)
                                if !skipIntraEncoderPublishBarrier {
                                    encoder.memoryBarrier(scope: .buffers)
                                }
                                encodeFlag(encoder, blk, sSeq, batchM)
                            }
                        } else {
                            try withEncoder(cb) { encoder in callbacks.encodeMoEShortcutAndGate(blk, encoder, batchM) }
                            if slotSync {
                                cb.encodeSignalEvent(slotEvent, value: sSeq)
                            }
                        }

                        // Sub-step B: attention runs on GPU while P-Core 2 resolves S3-FIFO / Tier-2 / Spine DMA and signals `sSeq + 1`!
                        try withEncoder(cb) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }

                        // Sub-step C: wait `slotEvent = sSeq + 1` -> radix_bucket + bimodal routed MoE -> `ringBuf[3072..<3840]`
                        if slotSync {
                            encodeWait(cb, slotEvent, sSeq &+ 1)
                            slotHandshakes.append(
                                SlotHandshakeRecord(
                                    blockIndex: blk.blockIndex,
                                    moeOrdinal: blk.moeOrdinal,
                                    signalValue: sSeq,
                                    waitValue: sSeq &+ 1
                                )
                            )
                            sSeq &+= 2
                        }

                        // Sub-step D: Barrier 1 — Fused `[3840, M]` AllReduce (`attnOut [3072, M]` + `routedLatent [768, M]`, `0` extra latent barrier!)
                        try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .fusedAttnAndLatentAllReduce3840, elementCount: 3_840 * batchM) { encoder in
                            callbacks.encodeMoERoutedExperts(blk, encoder, batchM)
                        }

                        // Sub-step E: wideWrite(attn) -> post-attn x_ffn -> Shared Expert + Full-768 RMSNorm Sharded Up-Proj -> Barrier 2 `[3072, M]`!
                        try finishRingBarrier(cb, blockIndex: blk.blockIndex, kind: .ffnOrMoEAllReduce3072, elementCount: 3_072 * batchM) { encoder in
                            callbacks.encodeMoESharedAndShardedUp(blk, encoder, batchM)
                        }
                    }
                }
            }

            if macroIdx == macroCount - 1 {
                try withEncoder(cb) { encoder in callbacks.encodeFinalReadoutAndLMHead(encoder, batchM) }
            }
            if commitImmediately {
                cb.commit()
            }
            macroCBs.append(cb)
        }

        return EncodedPassPlan(
            macroCommandBuffers: macroCBs,
            ringBarriers: ringBarriers,
            slotHandshakes: slotHandshakes,
            ringEvent: ringEvent,
            slotEvent: slotEvent,
            nextRingSequence: rSeq,
            nextSlotSequence: sSeq
        )
    }

    /// Diagnostic only: executes the exact 40-block compute callback stream in
    /// one command buffer with zero ring/slot event waits, to separate pure GPU
    /// kernel time from CPU/event synchronization overhead.
    public func encodeComputeOnly40Blocks(
        queue: MTLCommandQueue,
        batchM: Int,
        stageMask: UInt32 = 0x3f,
        callbacks: BlockComputeCallbacks
    ) throws -> MTLCommandBuffer {
        precondition(blocks.count == 40 && batchM >= 1 && batchM <= 32)
        let signalOnly = Self.signalOnlyFlag
        func encodeWait(_ cb: MTLCommandBuffer, _ event: MTLSharedEvent, _ value: UInt64) {
            if !signalOnly { cb.encodeWaitForEvent(event, value: value) }
        }
        guard let cb = queue.makeCommandBuffer() else {
            throw NSError(domain: "V2MacroBlockExecutor", code: 20, userInfo: [NSLocalizedDescriptionKey: "compute-only CB allocation failed"])
        }
        cb.label = "ttdd.v3.computeOnly40"
        func withEncoder(_ body: (MTLComputeCommandEncoder) -> Void) throws {
            guard let enc = cb.makeComputeCommandEncoder() else {
                throw NSError(domain: "V2MacroBlockExecutor", code: 21, userInfo: [NSLocalizedDescriptionKey: "compute-only encoder allocation failed"])
            }
            body(enc)
            enc.endEncoding()
        }
        let m = stageMask
        for blk in blocks {
            switch blk.ffn {
            case .dense:
                if (m & 0x01) != 0 { try withEncoder { callbacks.encodeAttention(blk, $0, batchM) } }
                if (m & 0x02) != 0 { try withEncoder { callbacks.encodeDenseFFN(blk, $0, batchM) } }
            case .none:
                if (m & 0x01) != 0 { try withEncoder { callbacks.encodeAttention(blk, $0, batchM) } }
            case .moe:
                if (m & 0x04) != 0 { try withEncoder { callbacks.encodeMoEShortcutAndGate(blk, $0, batchM) } }
                if (m & 0x01) != 0 { try withEncoder { callbacks.encodeAttention(blk, $0, batchM) } }
                if (m & 0x08) != 0 { try withEncoder { callbacks.encodeMoERoutedExperts(blk, $0, batchM) } }
                if (m & 0x10) != 0 { try withEncoder { callbacks.encodeMoESharedAndShardedUp(blk, $0, batchM) } }
            }
        }
        if (m & 0x20) != 0 { try withEncoder { callbacks.encodeFinalReadoutAndLMHead($0, batchM) } }
        return cb
    }

}

/// CPU-orchestrated split-command-buffer pass controller (`TTDD_V3_SPLIT_CB=1`).
/// Every segment between synchronization points is encoded into its own
/// command buffer on demand; the GPU never executes `encodeWaitForEvent`.
/// The caller resolves one event (raw-L2 all-reduce or expert slot resolution)
/// and then commits exactly one next segment.
public final class V2SplitPassController: @unchecked Sendable {
    public enum PassEvent: @unchecked Sendable {
        case slot(V2MacroBlockExecutor.SlotHandshakeRecord)
        case ring(V2MacroBlockExecutor.BarrierEventRecord)
    }

    private enum SegmentKind {
        case denseAttn(Int)
        case denseFFN(Int)
        case noneAttn(Int)
        case moeShortcutAttn(Int, slotSignal: UInt64)
        case moeRouted(Int)
        case moeShared(Int)
        case finalReadout
    }

    private struct Segment {
        let kind: SegmentKind
        let eventIndex: Int?
    }

    private let queue: MTLCommandQueue
    private let ringEvent: MTLSharedEvent
    private let slotEvent: MTLSharedEvent
    private let batchM: Int
    private let blocks: [V2MacroBlockExecutor.BlockKindDescriptor]
    private let callbacks: V2MacroBlockExecutor.BlockComputeCallbacks
    private let segments: [Segment]
    public let events: [PassEvent]
    public let ringBarriers: [V2MacroBlockExecutor.BarrierEventRecord]
    public let slotHandshakes: [V2MacroBlockExecutor.SlotHandshakeRecord]
    public let nextRingSequence: UInt64
    public let nextSlotSequence: UInt64
    private var nextSegmentIndex = 0
    private var committed: [MTLCommandBuffer] = []
    public private(set) var wallStartUptime: Double = 0
    public private(set) var wallEndUptime: Double = 0
    public private(set) var encodeCommitSeconds: Double = 0

    public var committedCommandBuffers: [MTLCommandBuffer] { committed }
    public var gpuBusySeconds: Double {
        committed.reduce(0) { $0 + max(0, $1.gpuEndTime - $1.gpuStartTime) }
    }
    public var wallSeconds: Double {
        wallEndUptime > 0 && wallStartUptime > 0 ? wallEndUptime - wallStartUptime : 0
    }

    init(
        queue: MTLCommandQueue,
        ringEvent: MTLSharedEvent,
        slotEvent: MTLSharedEvent,
        initialRingSeq: UInt64,
        initialSlotSeq: UInt64,
        batchM: Int,
        blocks: [V2MacroBlockExecutor.BlockKindDescriptor],
        callbacks: V2MacroBlockExecutor.BlockComputeCallbacks
    ) throws {
        guard ringEvent.signaledValue == initialRingSeq &- 1,
              slotEvent.signaledValue == initialSlotSeq &- 1
        else {
            throw NSError(
                domain: "V2MacroBlockExecutor",
                code: 3,
                userInfo: [NSLocalizedDescriptionKey: "events are not idle at initialSequence - 1"]
            )
        }
        self.queue = queue
        self.ringEvent = ringEvent
        self.slotEvent = slotEvent
        self.batchM = batchM
        self.blocks = blocks
        self.callbacks = callbacks

        var events: [PassEvent] = []
        var ringBarriers: [V2MacroBlockExecutor.BarrierEventRecord] = []
        var slotHandshakes: [V2MacroBlockExecutor.SlotHandshakeRecord] = []
        var segments: [Segment] = []
        var rSeq = initialRingSeq
        var sSeq = initialSlotSeq

        for blk in blocks {
            switch blk.ffn {
            case .dense:
                let rec = V2MacroBlockExecutor.BarrierEventRecord(
                    blockIndex: blk.blockIndex,
                    kind: .attnAllReduce3072,
                    signalValue: rSeq,
                    waitValue: rSeq &+ 1,
                    bf16ElementCount: 3_072 * batchM
                )
                ringBarriers.append(rec)
                events.append(.ring(rec))
                segments.append(Segment(kind: .denseAttn(blk.blockIndex), eventIndex: events.count - 1))
                rSeq &+= 2

                let rec2 = V2MacroBlockExecutor.BarrierEventRecord(
                    blockIndex: blk.blockIndex,
                    kind: .ffnOrMoEAllReduce3072,
                    signalValue: rSeq,
                    waitValue: rSeq &+ 1,
                    bf16ElementCount: 3_072 * batchM
                )
                ringBarriers.append(rec2)
                events.append(.ring(rec2))
                segments.append(Segment(kind: .denseFFN(blk.blockIndex), eventIndex: events.count - 1))
                rSeq &+= 2

            case .none:
                let rec = V2MacroBlockExecutor.BarrierEventRecord(
                    blockIndex: blk.blockIndex,
                    kind: .attnAllReduce3072,
                    signalValue: rSeq,
                    waitValue: rSeq &+ 1,
                    bf16ElementCount: 3_072 * batchM
                )
                ringBarriers.append(rec)
                events.append(.ring(rec))
                segments.append(Segment(kind: .noneAttn(blk.blockIndex), eventIndex: events.count - 1))
                rSeq &+= 2

            case .moe:
                let slotRec = V2MacroBlockExecutor.SlotHandshakeRecord(
                    blockIndex: blk.blockIndex,
                    moeOrdinal: blk.moeOrdinal,
                    signalValue: sSeq,
                    waitValue: sSeq &+ 1
                )
                slotHandshakes.append(slotRec)
                events.append(.slot(slotRec))
                segments.append(Segment(kind: .moeShortcutAttn(blk.blockIndex, slotSignal: sSeq), eventIndex: events.count - 1))
                sSeq &+= 2

                let rec1 = V2MacroBlockExecutor.BarrierEventRecord(
                    blockIndex: blk.blockIndex,
                    kind: .fusedAttnAndLatentAllReduce3840,
                    signalValue: rSeq,
                    waitValue: rSeq &+ 1,
                    bf16ElementCount: 3_840 * batchM
                )
                ringBarriers.append(rec1)
                events.append(.ring(rec1))
                segments.append(Segment(kind: .moeRouted(blk.blockIndex), eventIndex: events.count - 1))
                rSeq &+= 2

                let rec2 = V2MacroBlockExecutor.BarrierEventRecord(
                    blockIndex: blk.blockIndex,
                    kind: .ffnOrMoEAllReduce3072,
                    signalValue: rSeq,
                    waitValue: rSeq &+ 1,
                    bf16ElementCount: 3_072 * batchM
                )
                ringBarriers.append(rec2)
                events.append(.ring(rec2))
                segments.append(Segment(kind: .moeShared(blk.blockIndex), eventIndex: events.count - 1))
                rSeq &+= 2
            }
        }
        segments.append(Segment(kind: .finalReadout, eventIndex: nil))

        self.events = events
        self.ringBarriers = ringBarriers
        self.slotHandshakes = slotHandshakes
        self.segments = segments
        self.nextRingSequence = rSeq
        self.nextSlotSequence = sSeq
    }

    public var segmentCount: Int { segments.count }
    public var nextSegmentToCommit: Int { nextSegmentIndex }

    /// Encodes and commits the next segment command buffer on demand.
    public func commitNextSegment() throws {
        guard nextSegmentIndex < segments.count else { return }
        let tEnc0 = ProcessInfo.processInfo.systemUptime
        let segIdx = nextSegmentIndex
        let seg = segments[segIdx]
        guard let cb = queue.makeCommandBuffer() else {
            throw NSError(
                domain: "V2MacroBlockExecutor",
                code: 30,
                userInfo: [NSLocalizedDescriptionKey: "failed to create split segment CB #\(segIdx)"]
            )
        }
        cb.label = "ttdd.v3.split.\(segIdx)"
        func withEncoder(_ body: (MTLComputeCommandEncoder) -> Void) throws {
            guard let enc = cb.makeComputeCommandEncoder() else {
                throw NSError(
                    domain: "V2MacroBlockExecutor",
                    code: 31,
                    userInfo: [NSLocalizedDescriptionKey: "failed to create split segment encoder #\(segIdx)"]
                )
            }
            body(enc)
            enc.endEncoding()
        }
        func encodeEndRingSignal() {
            if let evIdx = seg.eventIndex, case .ring(let rec) = events[evIdx] {
                cb.encodeSignalEvent(ringEvent, value: rec.signalValue)
            }
        }

        switch seg.kind {
        case .denseAttn(let blockIndex):
            try withEncoder { callbacks.encodeAttention(blocks[blockIndex], $0, batchM) }
            encodeEndRingSignal()
        case .denseFFN(let blockIndex):
            try withEncoder { callbacks.encodeDenseFFN(blocks[blockIndex], $0, batchM) }
            encodeEndRingSignal()
        case .noneAttn(let blockIndex):
            try withEncoder { callbacks.encodeAttention(blocks[blockIndex], $0, batchM) }
            encodeEndRingSignal()
        case .moeShortcutAttn(let blockIndex, let slotSignal):
            try withEncoder { callbacks.encodeMoEShortcutAndGate(blocks[blockIndex], $0, batchM) }
            cb.encodeSignalEvent(slotEvent, value: slotSignal)
            try withEncoder { callbacks.encodeAttention(blocks[blockIndex], $0, batchM) }
        case .moeRouted(let blockIndex):
            try withEncoder { callbacks.encodeMoERoutedExperts(blocks[blockIndex], $0, batchM) }
            encodeEndRingSignal()
        case .moeShared(let blockIndex):
            try withEncoder { callbacks.encodeMoESharedAndShardedUp(blocks[blockIndex], $0, batchM) }
            encodeEndRingSignal()
        case .finalReadout:
            try withEncoder { callbacks.encodeFinalReadoutAndLMHead($0, batchM) }
        }
        cb.commit()
        if wallStartUptime == 0 { wallStartUptime = ProcessInfo.processInfo.systemUptime }
        encodeCommitSeconds += ProcessInfo.processInfo.systemUptime - tEnc0
        committed.append(cb)
        nextSegmentIndex = segIdx + 1
    }

    public func waitForFinalCompletion() {
        committed.last?.waitUntilCompleted()
        wallEndUptime = ProcessInfo.processInfo.systemUptime
    }
}
