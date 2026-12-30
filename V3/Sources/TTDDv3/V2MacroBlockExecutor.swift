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

    /// Fixed sub-allocation offsets inside `scratchRingBuffer` (`107,380,736 B` = `102.406 MiB`) for Wave `0` and Wave `1` (`51.1875 MiB/wave`).
    /// Also holds the `2` waves * `29` tables * `512` * `16 B` = `475,136 B` `V2ExpertSlotDescriptor` tables (`V2-M2.2`).
    public struct WaveScratchOffsets: Sendable {
        public static let waveStrideBytes: Int = 53_687_091 & ~16_383 // 53,673,984 B = 51.1875 MiB (3,276 * 16,384 B; two waves fit)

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
        public let macroCommandBuffers: [MTLCommandBuffer] // exact count == 10 (`4` blocks per CB)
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
        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [
                Q8G32LinearShaders.source,
                BimodalLatentMoEShaders.source,
                TreeGDPAndSparseMQAShaders.source
            ]
        )
        guard let rFn = shaderLib.library.makeFunction(name: "v2_wide_read_norm_bf16"),
              let wFn = shaderLib.library.makeFunction(name: "v2_wide_write_inplace_bf16"),
              let wrFn = shaderLib.library.makeFunction(name: "v2_wide_write_read_norm_bf16")
        else {
            throw NSError(domain: "V2MacroBlockExecutor", code: 1, userInfo: [NSLocalizedDescriptionKey: "missing wide residual shader"])
        }
        self.wideReadPSO = try device.makeComputePipelineState(function: rFn)
        self.wideWriteInPlacePSO = try device.makeComputePipelineState(function: wFn)
        self.wideWriteReadPSO = try device.makeComputePipelineState(function: wrFn)
        self.linearPipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        self.moePipelines = try BimodalLatentMoEPipelines(shaderLibrary: shaderLib)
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

        public init(
            encodeAttention: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeDenseFFN: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoEShortcutAndGate: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoERoutedExperts: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeMoESharedAndShardedUp: @escaping (_ block: BlockKindDescriptor, _ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void,
            encodeFinalReadoutAndLMHead: @escaping (_ encoder: MTLComputeCommandEncoder, _ batchM: Int) -> Void
        ) {
            self.encodeAttention = encodeAttention
            self.encodeDenseFFN = encodeDenseFFN
            self.encodeMoEShortcutAndGate = encodeMoEShortcutAndGate
            self.encodeMoERoutedExperts = encodeMoERoutedExperts
            self.encodeMoESharedAndShardedUp = encodeMoESharedAndShardedUp
            self.encodeFinalReadoutAndLMHead = encodeFinalReadoutAndLMHead
        }
    }

    /// Encodes all `40` blocks into `10` Macro-`MTLCommandBuffer`s (`4` blocks per CB) using monotonic `ringEvent` (`rSeq`)
    /// and `slotEvent` (`sSeq`) signal/wait pairs (`0` `waitUntilCompleted()` calls mid-pass!).
    /// Both events must initially be idle at `initialSequence - 1`; the executor validates this instead of
    /// allowing a stale acknowledgment to satisfy the first wait.  Regular command buffers are used so
    /// callback-captured buffers remain alive until GPU completion.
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

        var rSeq = initialRingSeq
        var sSeq = initialSlotSeq
        var macroCBs: [MTLCommandBuffer] = []
        macroCBs.reserveCapacity(10)
        var ringBarriers: [BarrierEventRecord] = []
        ringBarriers.reserveCapacity(72)
        var slotHandshakes: [SlotHandshakeRecord] = []
        slotHandshakes.reserveCapacity(28)

        for macroIdx in 0..<10 {
            guard let cb = queue.makeCommandBuffer() else {
                throw NSError(domain: "V2MacroBlockExecutor", code: 2, userInfo: [NSLocalizedDescriptionKey: "failed to create Macro-CB #\(macroIdx)"])
            }
            cb.label = "ttdd.v2.macroCB.\(macroIdx)"
            if macroIdx > 0 && ringSync {
                // rSeq is the first sequence of this macro.  The preceding
                // macro's final ring acknowledgment is rSeq - 1.  This wait
                // orders macro buffers without adding a ring AllReduce.
                cb.encodeWaitForEvent(ringEvent, value: rSeq &- 1)
            }

            let blockStart = macroIdx * 4
            let blockEnd = blockStart + 4
            for bIdx in blockStart..<blockEnd {
                let blk = blocks[bIdx]
                switch blk.ffn {
                case .dense:
                    // Dense Block (`0, 1, 38, 39`): 2 ring barriers (`[3072, M]` attn + `[3072, M]` dense FFN)
                    try withEncoder(cb) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }
                    if ringSync {
                        cb.encodeSignalEvent(ringEvent, value: rSeq)
                        cb.encodeWaitForEvent(ringEvent, value: rSeq &+ 1)
                        ringBarriers.append(
                            BarrierEventRecord(
                                blockIndex: blk.blockIndex,
                                kind: .attnAllReduce3072,
                                signalValue: rSeq,
                                waitValue: rSeq &+ 1,
                                bf16ElementCount: 3_072 * batchM
                            )
                        )
                        rSeq &+= 2
                    }

                    try withEncoder(cb) { encoder in callbacks.encodeDenseFFN(blk, encoder, batchM) }
                    if ringSync {
                        cb.encodeSignalEvent(ringEvent, value: rSeq)
                        cb.encodeWaitForEvent(ringEvent, value: rSeq &+ 1)
                        ringBarriers.append(
                            BarrierEventRecord(
                                blockIndex: blk.blockIndex,
                                kind: .ffnOrMoEAllReduce3072,
                                signalValue: rSeq,
                                waitValue: rSeq &+ 1,
                                bf16ElementCount: 3_072 * batchM
                            )
                        )
                        rSeq &+= 2
                    }

                case .none:
                    // Attention-only Block (`2, 6, 11, 16, 21, 26, 31, 35`): 1 ring barrier (`[3072, M]` attn), 0 FFN, 0 slotEvent!
                    try withEncoder(cb) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }
                    if ringSync {
                        cb.encodeSignalEvent(ringEvent, value: rSeq)
                        cb.encodeWaitForEvent(ringEvent, value: rSeq &+ 1)
                        ringBarriers.append(
                            BarrierEventRecord(
                                blockIndex: blk.blockIndex,
                                kind: .attnAllReduce3072,
                                signalValue: rSeq,
                                waitValue: rSeq &+ 1,
                                bf16ElementCount: 3_072 * batchM
                            )
                        )
                        rSeq &+= 2
                    }

                case .moe:
                    // Parallel Shortcut-MoE Block (`28` blocks): 1 early `slotEvent` handshake + 2 ring barriers (`[3840, M]` + `[3072, M]`)!
                    // Sub-step A: pre-attention shortcut wideRead + down_proj + gate -> signal `slotEvent = sSeq`
                    try withEncoder(cb) { encoder in callbacks.encodeMoEShortcutAndGate(blk, encoder, batchM) }
                    if slotSync { cb.encodeSignalEvent(slotEvent, value: sSeq) }

                    // Sub-step B: attention runs on GPU while P-Core 2 resolves S3-FIFO / Tier-2 / Spine DMA and signals `sSeq + 1`!
                    try withEncoder(cb) { encoder in callbacks.encodeAttention(blk, encoder, batchM) }

                    // Sub-step C: wait `slotEvent = sSeq + 1` -> radix_bucket + bimodal routed MoE -> `ringBuf[3072..<3840]`
                    if slotSync {
                        cb.encodeWaitForEvent(slotEvent, value: sSeq &+ 1)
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

                    try withEncoder(cb) { encoder in callbacks.encodeMoERoutedExperts(blk, encoder, batchM) }

                    // Sub-step D: Barrier 1 — Fused `[3840, M]` AllReduce (`attnOut [3072, M]` + `routedLatent [768, M]`, `0` extra latent barrier!)
                    if ringSync {
                        cb.encodeSignalEvent(ringEvent, value: rSeq)
                        cb.encodeWaitForEvent(ringEvent, value: rSeq &+ 1)
                        ringBarriers.append(
                            BarrierEventRecord(
                                blockIndex: blk.blockIndex,
                                kind: .fusedAttnAndLatentAllReduce3840,
                                signalValue: rSeq,
                                waitValue: rSeq &+ 1,
                                bf16ElementCount: 3_840 * batchM
                            )
                        )
                        rSeq &+= 2
                    }

                    // Sub-step E: wideWrite(attn) -> post-attn x_ffn -> Shared Expert + Full-768 RMSNorm Sharded Up-Proj -> Barrier 2 `[3072, M]`!
                    try withEncoder(cb) { encoder in callbacks.encodeMoESharedAndShardedUp(blk, encoder, batchM) }
                    if ringSync {
                        cb.encodeSignalEvent(ringEvent, value: rSeq)
                        cb.encodeWaitForEvent(ringEvent, value: rSeq &+ 1)
                        ringBarriers.append(
                            BarrierEventRecord(
                                blockIndex: blk.blockIndex,
                                kind: .ffnOrMoEAllReduce3072,
                                signalValue: rSeq,
                                waitValue: rSeq &+ 1,
                                bf16ElementCount: 3_072 * batchM
                            )
                        )
                        rSeq &+= 2
                    }
                }
            }

            if macroIdx == 9 {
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
