import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import Runtime
import Transport

/// Lockstep cooperative cancellation signal across all 4 ranks (keeps the raw-L2 ring open and preserves
/// prefix + L1/L2 expert caches across client disconnects).
public enum NanoGenerationControlError: Error, Equatable, Sendable {
    case cancelled
}

/// Bounded prompt-prefix snapshot for `NanoDistributedBackend` (enabling `< 1 s` multi-turn OpenCode/agent
/// cache hits on repeated 11K+ prompts without duplicating SSD KV files: GDP recurrent/conv state + final
/// wide residual are saved (~3.4 MiB/snapshot), while append-only DCP KV/indexer stores simply rewind cursors).
public struct NanoPrefixCacheSnapshot: Sendable {
    public struct ShortContextSparseBlockSnapshot: Sendable {
        public let replicatedK: [UInt16]
        public let replicatedV: [UInt16]
        public let ownedK: [UInt16]
        public let ownedV: [UInt16]
        public let indexerKeys: [UInt16]
    }

    public struct ShortContextMTPSnapshot: Sendable {
        public let cursor: NanoMTPDraftEngine.CursorSnapshot
        public let sparse: ShortContextSparseBlockSnapshot
        public let finalTargetHidden: [Float]
    }

    public let tokenIDs: [Int]
    public let createdAt: Date
    public let ttlSeconds: Double
    public let isPinned: Bool
    public let finalWideStreamsBF16: [UInt16]
    public let gdpSnapshots: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])]
    public let sparseOwnedCounts: [Int]
    public let sparseReplicatedCounts: [Int]
    public let mtpCursor: NanoMTPDraftEngine.CursorSnapshot?
    /// Present for pinned short-context (`<= 2,048` tokens) snapshots (`~21 MiB`), allowing `< 2 ms`
    /// self-contained RAM restore even after `forceResetSequenceState()` or across distinct user prompts!
    public let selfContainedSparse: [ShortContextSparseBlockSnapshot]?
    public let selfContainedMTP: ShortContextMTPSnapshot?
}

/// Persistent GPU-shared state & scratch arena for `NanoDistributedBackend`.
/// Every `MTLBuffer` needed for single-token decode and `maxChunkTokens` (`256`) prefill is allocated
/// once in `init` (zero `device.makeBuffer` calls during inference, except demand-doubling `indexerKeys`
/// up to `contextLimit / 4`).
public final class NanoSessionState: @unchecked Sendable {
    public static let superPrefillTokens = 2_048
    public let maxChunkTokens: Int
    public let contextLimit: Int
    public let kvCompressionMode: NanoKVCompressionMode
    public let kvHotRowsPerRank: Int

    // Persistent sequence state across tokens:
    public let gdpQConvStates: [Int: MTLBuffer]
    public let gdpKConvStates: [Int: MTLBuffer]
    public let gdpVConvStates: [Int: MTLBuffer]
    public let gdpRecurrentStates: [Int: MTLBuffer]
    public let sparseKVStores: [Int: NanoSparseKVStore]
    public let sparseIndexerKeys: [Int: Mistral5NanoIndexerKeyStorage]

    // Fixed activation & scratch buffers (sized for up to `maxChunkTokens` tokens):
    public let embeddingBatchBuf: MTLBuffer      // [B * 3072] Float
    public let wideStreamsBuf: MTLBuffer         // [B * 3 * 3072] UInt16 (BF16)
    public let superWideStreamsBuf: MTLBuffer    // [2048 * 3 * 3072] UInt16 (36.0 MiB block-major super-chunk prefill)
    public let superGateLogitsBuf: MTLBuffer     // [2048 * 512] Float (4.0 MiB per-block union routing)
    public let superDownShardBuf: MTLBuffer      // [2048 * 192] Float (1.5 MiB block-wide sharded down_proj)
    public var superDownFullHostBuf: [Float]     // [2048 * 768] Float (6.0 MiB block-wide gathered down_proj)
    public let mixerNormedBuf: MTLBuffer         // [B * 3072] Float
    public let shortcutNormedBuf: MTLBuffer      // [B * 3072] Float
    public let ffnNormedBuf: MTLBuffer           // [B * 3072] Float
    public let blockUpdateBuf: MTLBuffer         // [B * 3072] Float

    // GDP scratch:
    public let gdpFusedProjBuf: MTLBuffer        // [B * 7752] Float
    public let gdpQConvOutBuf: MTLBuffer         // [768] Float
    public let gdpKConvOutBuf: MTLBuffer         // [2304] Float
    public let gdpVConvOutBuf: MTLBuffer         // [1152] Float
    public let gdpQueryPrepBuf: MTLBuffer        // [4 * 768] Float
    public let gdpKeysPrepBuf: MTLBuffer         // [4 * 2304] Float
    public let gdpValuesPrepBuf: MTLBuffer       // [4 * 1152] Float
    public let gdpDecayBuf: MTLBuffer            // [4 * 18] Float
    public let gdpBetaBuf: MTLBuffer             // [4 * 18] Float
    public let gdpZeroQueryBuf: MTLBuffer        // [768] Float (permanently zeroed)
    public let gdpDeltaYBuf: MTLBuffer           // [384] Float
    public let gdpNormedBatchBuf: MTLBuffer      // [B * 384] Float

    // MTP v2 (`Phase 1B Milestone D1`) Zero-Replay `V <= 4` Causal Verification Checkpoints (`~25.5 MiB` total!):
    public static let maxVerifyV = 4
    public let gdpVerifyQConvCkpt: [Int: MTLBuffer] // [4 * 768 * 3] Float per GDP block
    public let gdpVerifyKConvCkpt: [Int: MTLBuffer] // [4 * 2304 * 3] Float per GDP block
    public let gdpVerifyVConvCkpt: [Int: MTLBuffer] // [4 * 1152 * 3] Float per GDP block
    public let gdpVerifyRecCkpt: [Int: MTLBuffer]   // [4 * 6 * 8192] Float per GDP block
    public var verifySparseOwnedCkpt: [Int: [Int]]  // [block: [ownedCount after step 0..<V]]
    public var verifySparseRepCkpt: [Int: [Int]]    // [block: [repCount after step 0..<V]]
    public var verifyIndexerCkpt: [Int: [Int]]      // [block: [indexerCount after step 0..<V]]
    public var verifyBlockRoutings: [Int: [Mistral5NanoRouterResult]] = [:] // [block: [routing 0..<V]]
    public let verifyWideCkptBuf: MTLBuffer         // [4 * 3 * 3072] UInt16 (BF16)
    public let verifyFinalHiddenBuf: MTLBuffer      // [4 * 3072] Float
    public let verifyLocalLogitsBuf: MTLBuffer      // [4 * 65536] Float
    public var verifyMinPSendBuf: [UInt8]           // [4 * 2056] UInt8
    public var verifyMinPRecvBuf: [UInt8]           // [worldSize * 4 * 2056] UInt8

    // Sparse MQA & DSA Indexer scratch:
    public let sparseFusedProjBuf: MTLBuffer     // [B * 1668] Float
    public let sparseLNOutBuf: MTLBuffer         // [B * 3072] Float
    public let sparseIdxQueryBuf: MTLBuffer      // [B * 512] Float
    public let sparseIdxKeyNormBuf: MTLBuffer    // [B * 128] Float
    public let sparseIdxKeyBF16Buf: MTLBuffer    // [B * 128] UInt16
    public let sparseKVPackBF16Buf: MTLBuffer    // [B * 512] UInt16 (256 K + 256 V per token)
    public let sparseGatheredQBuf: MTLBuffer     // [16 * 256] Float
    public let sparseGatheredKBF16Buf: MTLBuffer // [2048 * 256] UInt16
    public let sparseGatheredVBF16Buf: MTLBuffer // [2048 * 256] UInt16
    public let sparseAttnScoresBuf: MTLBuffer    // [16 * 2048] Float
    public let sparseAttnLSEBuf: MTLBuffer       // [16] Float
    public let sparseAttnColdScoresBuf: MTLBuffer // [16 * 2048] Float (overlapped cold KV pass)
    public let sparseAttnColdLSEBuf: MTLBuffer   // [16] Float
    public let sparseAttnColdOutBuf: MTLBuffer   // [16 * 256] Float
    public let sparseAttnOutBuf: MTLBuffer       // [max(16 * 256, B * 1024)] Float
    public let indexerVisCountsBuf: MTLBuffer    // [B] UInt32
    public var indexerScoresBuf: MTLBuffer       // [ownedKeysCapacity] Float
    public var indexerKeepBuf: MTLBuffer         // [ownedKeysCapacity] UInt8

    // Dense FFN & Shared/Routed MoE scratch:
    public let ffnMidBuf: MTLBuffer              // [B * 3072] Float (covers dense 3072 & shared 1024)
    public let ffnActBuf: MTLBuffer              // [B * 3072] Float
    public let moeDownGateBuf: MTLBuffer         // [B * 1280] Float (768 down + 512 gate)
    public let moeDownShardBuf: MTLBuffer        // [B * 192] Float (TP4 sharded down_proj local slice)
    public var moeDownGatherHostBuf: [Float]     // [4 * B * 192] Float (prefill allGather scratch)
    public let moeUpShardBuf: MTLBuffer          // [B * 768] Float (TP4 sharded up_proj local slice)
    public var moeUpGatherHostBuf: [Float]       // [4 * B * 768] Float (prefill up_proj allGather scratch)
    public let moeRouterIDsBuf: MTLBuffer        // [B * 10] Int32
    public let moeRouterWeightsBuf: MTLBuffer    // [B * 10] Float
    public let moeDescriptorsBuf: MTLBuffer      // [10] NanoMXFP4SliceDescriptor
    public let moeReadyDescriptorsBuf: MTLBuffer // [10] NanoMXFP4SliceDescriptor (wave 1 ready slices)
    public let moePendingDescriptorsBuf: MTLBuffer // [10] NanoMXFP4SliceDescriptor (wave 2 pending slices)
    public let moeExpertHiddenBuf: MTLBuffer     // [B * 10 * 1024] Float
    public let moeLatentPartialBuf: MTLBuffer    // [B * 768] Float
    public let moeLatentNormedBuf: MTLBuffer     // [B * 768] Float
    public let moeSharedOutBuf: MTLBuffer        // [B * 3072] Float
    public let moeCombinedReduceBuf: MTLBuffer   // [B * 3840] Float (768 latent + 3072 shared)
    public let moePrefillAssignsBuf: MTLBuffer   // [B * 10] NanoPrefillExpertAssignment
    public let moePrefillAssignIdxBuf: MTLBuffer // [B * 10] UInt32
    public let moePrefillSlicesBuf: MTLBuffer    // [512] NanoPrefillUniqueExpertSlice
    public let moePrefillAssignLatentBuf: MTLBuffer // [B * 10 * 768] Float
    public let specShortcutNormedBuf: MTLBuffer  // [4 * 4 * 3072] Float (up to 4 lookahead MoE blocks x V=4)
    public let specGateLogitsBuf: MTLBuffer      // [4 * 4 * 512] Float (up to 4 lookahead MoE blocks x V=4)
    public let specShortcutNormed2Buf: MTLBuffer // [3072] Float (L+2 lookahead)
    public let specGateLogits2Buf: MTLBuffer     // [512] Float (L+2 lookahead)

    // Preallocated host ring-gather scratch (eliminating per-layer Data / Dictionary / Array allocations):
    public static let sparseStageRecordBytes = 20_480 // 2,048 * 8 B candidates + 1,024 * 4 B localQuery
    public static let sparsePartialRecordBytes = 16_448 // (16 * 256 + 16) * 4 B
    public static let minPRecordBytes = 2_056 // 4 B count + 4 B localMax + 255 * 8 B (Int32, Float)
    public var dcpStageSendBuf: [UInt8]
    public var dcpStageRecvBuf: [UInt8]
    public var dcpPartialSendBuf: [UInt8]
    public var dcpPartialRecvBuf: [UInt8]
    public var dcpMergedCandidates: [(score: Float, position: Int32)]
    public var dcpGlobalTopK: [Int]
    public var dcpLocalIndices: [Int]
    public var dcpColdIndices: [Int]
    public var minPSendBuf: [UInt8]
    public var minPRecvBuf: [UInt8]

    // Final Readout + LM Head scratch:
    public let finalHiddenBuf: MTLBuffer         // [3072] Float
    public let localLogitsBuf: MTLBuffer         // [65536] Float

    public init(
        device: MTLDevice,
        geometry: Mistral5NanoModelGeometry,
        rank: Int,
        worldSize: Int,
        kvDirectory: URL,
        contextLimit: Int = Mistral5NanoModelGeometry.contextLength,
        maxChunkTokens: Int = 256,
        kvCompressionMode: NanoKVCompressionMode = .q8Group64,
        context: MetalContext? = nil,
        twoSessionHotDefault: Bool = false
    ) throws {
        let B = max(8, maxChunkTokens)
        self.maxChunkTokens = B
        self.contextLimit = contextLimit
        self.kvCompressionMode = kvCompressionMode

        func alloc(_ bytes: Int, label: String) throws -> MTLBuffer {
            let aligned = max(16, (bytes + 15) & ~15)
            let buf: MTLBuffer
            if let context {
                buf = try context.makeSharedBuffer(byteCount: aligned, pinResident: false, allowHeap: false)
            } else {
                guard let raw = device.makeBuffer(length: aligned, options: .storageModeShared) else {
                    throw Mistral5NanoMetalError.invalidBuffer("cannot allocate \(label) (\(bytes) B)")
                }
                buf = raw
            }
            memset(buf.contents(), 0, buf.length)
            return buf
        }

        let maxOwnedRows = NanoSharedKV.localRows(contextLimit: contextLimit, worldSize: worldSize)
        var qConvs: [Int: MTLBuffer] = [:]
        var kConvs: [Int: MTLBuffer] = [:]
        var vConvs: [Int: MTLBuffer] = [:]
        var recs: [Int: MTLBuffer] = [:]
        var qCkpts: [Int: MTLBuffer] = [:]
        var kCkpts: [Int: MTLBuffer] = [:]
        var vCkpts: [Int: MTLBuffer] = [:]
        var rCkpts: [Int: MTLBuffer] = [:]
        var spOwnedCkpt: [Int: [Int]] = [:]
        var spRepCkpt: [Int: [Int]] = [:]
        var idxCkpt: [Int: [Int]] = [:]
        var kvStores: [Int: NanoSparseKVStore] = [:]
        var idxStores: [Int: Mistral5NanoIndexerKeyStorage] = [:]
        let V = Self.maxVerifyV

        let expandHot = NanoQualityLossProfile.shouldExpandKVHotWindow(kvMode: kvCompressionMode)
        // Compressed KV modes (`q8Group64` / `q4Group64`) default to the expanded power-of-2 hot-row ring
        // (`8,192` / `16,384` owned rows/rank = `32,768` / `65,536` global tokens across 4 ranks) so
        // `16K–25K`-token OpenCode coding sessions run with `0` cold KV SSD spill; `TTDD_NANO_KV_EXPAND_HOT=0`
        // restores the compact `4,096`-row (`16,384`-token) hot ring.
        let baseDefaultHotRows = expandHot
            ? (kvCompressionMode == .q4Group64 ? 16_384 : (kvCompressionMode == .q8Group64 ? 8_192 : 4_096))
            : 4_096
        let defaultHotRows = (twoSessionHotDefault && expandHot && kvCompressionMode == .q8Group64)
            ? 16_384 : baseDefaultHotRows
        let diskOnlyKV = ProcessInfo.processInfo.environment["TTDD_NANO_KV_DISK_ONLY"] == "1"
        let envHotRows = Int(ProcessInfo.processInfo.environment["TTDD_NANO_KV_HOT_ROWS"] ?? "") ?? defaultHotRows
        var resolvedHotCap = 512
        if diskOnlyKV {
            resolvedHotCap = 1
        } else {
            while resolvedHotCap < min(65_536, max(512, envHotRows)) {
                resolvedHotCap <<= 1
            }
        }
        self.kvHotRowsPerRank = resolvedHotCap

        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                qConvs[block.block] = try alloc(768 * 3 * 4, label: "gdp.qConv.\(block.block)")
                kConvs[block.block] = try alloc(2_304 * 3 * 4, label: "gdp.kConv.\(block.block)")
                vConvs[block.block] = try alloc(1_152 * 3 * 4, label: "gdp.vConv.\(block.block)")
                recs[block.block] = try alloc(6 * 128 * 64 * 4, label: "gdp.rec.\(block.block)")
                qCkpts[block.block] = try alloc(V * 768 * 3 * 4, label: "gdp.qCkpt.\(block.block)")
                kCkpts[block.block] = try alloc(V * 2_304 * 3 * 4, label: "gdp.kCkpt.\(block.block)")
                vCkpts[block.block] = try alloc(V * 1_152 * 3 * 4, label: "gdp.vCkpt.\(block.block)")
                rCkpts[block.block] = try alloc(V * 6 * 128 * 64 * 4, label: "gdp.rCkpt.\(block.block)")
            case .sparseMQA:
                kvStores[block.block] = try NanoSparseKVStore(
                    device: device,
                    directory: kvDirectory,
                    blockIndex: block.block,
                    rank: rank,
                    maximumOwnedRows: maxOwnedRows,
                    hotCapacity: resolvedHotCap,
                    compressionMode: kvCompressionMode,
                    context: context
                )
                idxStores[block.block] = try Mistral5NanoIndexerKeyStorage(
                    device: device,
                    maximumRows: maxOwnedRows,
                    initialCapacity: 1_024,
                    context: context
                )
                spOwnedCkpt[block.block] = [Int](repeating: 0, count: V)
                spRepCkpt[block.block] = [Int](repeating: 0, count: V)
                idxCkpt[block.block] = [Int](repeating: 0, count: V)
            }
        }

        self.gdpQConvStates = qConvs
        self.gdpKConvStates = kConvs
        self.gdpVConvStates = vConvs
        self.gdpRecurrentStates = recs
        self.gdpVerifyQConvCkpt = qCkpts
        self.gdpVerifyKConvCkpt = kCkpts
        self.gdpVerifyVConvCkpt = vCkpts
        self.gdpVerifyRecCkpt = rCkpts
        self.verifySparseOwnedCkpt = spOwnedCkpt
        self.verifySparseRepCkpt = spRepCkpt
        self.verifyIndexerCkpt = idxCkpt
        self.sparseKVStores = kvStores
        self.sparseIndexerKeys = idxStores

        self.embeddingBatchBuf = try alloc(B * 3_072 * 4, label: "embeddingBatch")
        self.wideStreamsBuf = try alloc(B * 3 * 3_072 * 2, label: "wideStreams")
        self.superWideStreamsBuf = try alloc(Self.superPrefillTokens * 3 * 3_072 * 2, label: "superWideStreams")
        self.superGateLogitsBuf = try alloc(Self.superPrefillTokens * 512 * 4, label: "superGateLogits")
        self.superDownShardBuf = try alloc(Self.superPrefillTokens * 192 * 4, label: "superDownShard")
        self.superDownFullHostBuf = [Float](repeating: 0, count: Self.superPrefillTokens * 768)
        self.mixerNormedBuf = try alloc(B * 3_072 * 4, label: "mixerNormed")
        self.shortcutNormedBuf = try alloc(B * 3_072 * 4, label: "shortcutNormed")
        self.ffnNormedBuf = try alloc(B * 3_072 * 4, label: "ffnNormed")
        self.blockUpdateBuf = try alloc(B * 3_072 * 4, label: "blockUpdate")

        self.gdpFusedProjBuf = try alloc(B * 4_632 * 4, label: "gdpFusedProj")
        self.gdpQConvOutBuf = try alloc(768 * 4, label: "gdpQConvOut")
        self.gdpKConvOutBuf = try alloc(2_304 * 4, label: "gdpKConvOut")
        self.gdpVConvOutBuf = try alloc(1_152 * 4, label: "gdpVConvOut")
        let prepSlots = max(V, B)
        self.gdpQueryPrepBuf = try alloc(prepSlots * 768 * 4, label: "gdpQueryPrep")
        self.gdpKeysPrepBuf = try alloc(prepSlots * 2_304 * 4, label: "gdpKeysPrep")
        self.gdpValuesPrepBuf = try alloc(prepSlots * 1_152 * 4, label: "gdpValuesPrep")
        self.gdpDecayBuf = try alloc(prepSlots * 18 * 4, label: "gdpDecay")
        self.gdpBetaBuf = try alloc(prepSlots * 18 * 4, label: "gdpBeta")
        self.gdpZeroQueryBuf = try alloc(768 * 4, label: "gdpZeroQuery")
        self.gdpDeltaYBuf = try alloc(384 * 4, label: "gdpDeltaY")
        self.gdpNormedBatchBuf = try alloc(B * 384 * 4, label: "gdpNormedBatch")

        self.sparseFusedProjBuf = try alloc(B * 1_668 * 4, label: "sparseFusedProj")
        self.sparseLNOutBuf = try alloc(B * 3_072 * 4, label: "sparseLNOut")
        self.sparseIdxQueryBuf = try alloc(B * 512 * 4, label: "sparseIdxQuery")
        self.sparseIdxKeyNormBuf = try alloc(B * 128 * 4, label: "sparseIdxKeyNorm")
        self.sparseIdxKeyBF16Buf = try alloc(B * 128 * 2, label: "sparseIdxKeyBF16")
        self.sparseKVPackBF16Buf = try alloc(B * 512 * 2, label: "sparseKVPackBF16")
        self.sparseGatheredQBuf = try alloc(V * 16 * 256 * 4, label: "sparseGatheredQ")
        self.sparseGatheredKBF16Buf = try alloc(V * 2_048 * kvCompressionMode.encodedHalfRowBytes, label: "sparseGatheredKV_K")
        self.sparseGatheredVBF16Buf = try alloc(V * 2_048 * kvCompressionMode.encodedHalfRowBytes, label: "sparseGatheredKV_V")
        self.sparseAttnScoresBuf = try alloc(V * 16 * 2_048 * 4, label: "sparseAttnScores")
        self.sparseAttnLSEBuf = try alloc(V * 16 * 4, label: "sparseAttnLSE")
        self.sparseAttnColdScoresBuf = try alloc(16 * 2_048 * 4, label: "sparseAttnColdScores")
        self.sparseAttnColdLSEBuf = try alloc(16 * 4, label: "sparseAttnColdLSE")
        self.sparseAttnColdOutBuf = try alloc(16 * 256 * 4, label: "sparseAttnColdOut")
        self.sparseAttnOutBuf = try alloc(max(V * 16 * 256, B * 1_024) * 4, label: "sparseAttnOut")
        self.indexerVisCountsBuf = try alloc(B * 4, label: "indexerVisCounts")
        self.indexerScoresBuf = try alloc(8_192 * 4, label: "indexerScores")
        self.indexerKeepBuf = try alloc(8_192, label: "indexerKeep")

        self.ffnMidBuf = try alloc(B * 3_072 * 4, label: "ffnMid")
        self.ffnActBuf = try alloc(B * 3_072 * 4, label: "ffnAct")
        self.moeDownGateBuf = try alloc(B * 1_280 * 4, label: "moeDownGate")
        self.moeDownShardBuf = try alloc(B * 192 * 4, label: "moeDownShard")
        self.moeDownGatherHostBuf = [Float](repeating: 0, count: max(4, worldSize) * B * 192)
        self.moeUpShardBuf = try alloc(B * 768 * 4, label: "moeUpShard")
        self.moeUpGatherHostBuf = [Float](repeating: 0, count: max(4, worldSize) * B * 768)
        self.moeRouterIDsBuf = try alloc(B * 10 * 4, label: "moeRouterIDs")
        self.moeRouterWeightsBuf = try alloc(B * 10 * 4, label: "moeRouterWeights")
        self.moeDescriptorsBuf = try alloc(10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, label: "moeDescriptors")
        self.moeReadyDescriptorsBuf = try alloc(
            10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, label: "moeReadyDescriptors")
        self.moePendingDescriptorsBuf = try alloc(
            10 * MemoryLayout<NanoMXFP4SliceDescriptor>.stride, label: "moePendingDescriptors")
        self.moeExpertHiddenBuf = try alloc(B * 10 * 1_024 * 4, label: "moeExpertHidden")
        self.moeLatentPartialBuf = try alloc(B * 768 * 4, label: "moeLatentPartial")
        self.moeLatentNormedBuf = try alloc(B * 768 * 4, label: "moeLatentNormed")
        self.moeSharedOutBuf = try alloc(B * 3_072 * 4, label: "moeSharedOut")
        self.moeCombinedReduceBuf = try alloc(B * 3_840 * 4, label: "moeCombinedReduce")
        self.moePrefillAssignsBuf = try alloc(
            B * 10 * MemoryLayout<NanoPrefillExpertAssignment>.stride, label: "moePrefillAssigns")
        self.moePrefillAssignIdxBuf = try alloc(B * 10 * 4, label: "moePrefillAssignIdx")
        self.moePrefillSlicesBuf = try alloc(
            512 * MemoryLayout<NanoPrefillUniqueExpertSlice>.stride, label: "moePrefillSlices")
        self.moePrefillAssignLatentBuf = try alloc(B * 10 * 768 * 4, label: "moePrefillAssignLatent")
        self.specShortcutNormedBuf = try alloc(4 * V * 3_072 * 4, label: "specShortcutNormed")
        self.specGateLogitsBuf = try alloc(4 * V * 512 * 4, label: "specGateLogits")
        self.specShortcutNormed2Buf = try alloc(3_072 * 4, label: "specShortcutNormed2")
        self.specGateLogits2Buf = try alloc(512 * 4, label: "specGateLogits2")

        self.dcpStageSendBuf = [UInt8](repeating: 0, count: B * Self.sparseStageRecordBytes)
        self.dcpStageRecvBuf = [UInt8](repeating: 0, count: worldSize * B * Self.sparseStageRecordBytes)
        self.dcpPartialSendBuf = [UInt8](repeating: 0, count: B * Self.sparsePartialRecordBytes)
        self.dcpPartialRecvBuf = [UInt8](repeating: 0, count: worldSize * B * Self.sparsePartialRecordBytes)
        self.dcpMergedCandidates = []
        self.dcpMergedCandidates.reserveCapacity(worldSize * 2_048)
        self.dcpGlobalTopK = []
        self.dcpGlobalTopK.reserveCapacity(2_048)
        self.dcpLocalIndices = []
        self.dcpLocalIndices.reserveCapacity(2_048)
        self.dcpColdIndices = []
        self.dcpColdIndices.reserveCapacity(2_048)
        self.minPSendBuf = [UInt8](repeating: 0, count: Self.minPRecordBytes + 8)
        self.minPRecvBuf = [UInt8](repeating: 0, count: worldSize * (Self.minPRecordBytes + 8))

        self.finalHiddenBuf = try alloc(3_072 * 4, label: "finalHidden")
        self.localLogitsBuf = try alloc(65_536 * 4, label: "localLogits")
        self.verifyWideCkptBuf = try alloc(V * 3 * 3_072 * 2, label: "verifyWideCkpt")
        self.verifyFinalHiddenBuf = try alloc(V * 3_072 * 4, label: "verifyFinalHidden")
        self.verifyLocalLogitsBuf = try alloc(V * 65_536 * 4, label: "verifyLocalLogits")
        self.verifyMinPSendBuf = [UInt8](repeating: 0, count: V * Self.minPRecordBytes + 8)
        self.verifyMinPRecvBuf = [UInt8](repeating: 0, count: worldSize * (V * Self.minPRecordBytes + 8))
    }

    public func ensureIndexerScratchCapacity(device: MTLDevice, keyCount: Int, context: MetalContext? = nil) throws {
        let neededFloats = keyCount * 4
        if indexerScoresBuf.length >= neededFloats && indexerKeepBuf.length >= keyCount {
            return
        }
        var nextCap = max(8_192, indexerKeepBuf.length)
        while nextCap < keyCount {
            nextCap *= 2
        }
        if let context {
            let newScores = try context.makeSharedBuffer(byteCount: nextCap * 4, pinResident: false, allowHeap: false)
            let newKeep = try context.makeSharedBuffer(byteCount: nextCap, pinResident: false, allowHeap: false)
            indexerScoresBuf = newScores
            indexerKeepBuf = newKeep
            return
        }
        guard
            let newScores = device.makeBuffer(length: nextCap * 4, options: .storageModeShared),
            let newKeep = device.makeBuffer(length: nextCap, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot grow indexer score scratch to \(nextCap) rows")
        }
        indexerScoresBuf = newScores
        indexerKeepBuf = newKeep
    }

    public func resetSequenceState() {
        for buf in gdpQConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpKConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpVConvStates.values { memset(buf.contents(), 0, buf.length) }
        for buf in gdpRecurrentStates.values { memset(buf.contents(), 0, buf.length) }
        for store in sparseKVStores.values { store.reset() }
        for store in sparseIndexerKeys.values { store.reset() }
    }
}

/// Unified persistent Mistral 5 Nano backend built on Qwen 3.8's TTDD residency and GPU execution spine.
///
/// One instance lives for the lifetime of a `ttdd serve --engine mistral` or `ttdd run-mistral` rank:
/// - `NanoTrunkSlab`: single 2.33 GiB `MTLBuffer` loaded once via `F_NOCACHE`
/// - `NanoEmbeddingStreamer`: `F_NOCACHE` `pread` + 1,024-row cache (`~6 MiB`)
/// - `NanoExpertResidency`: Qwen's `SynchronizedGlobalExpertCache` (`expertSlab`) + `POSIXExpertVictimCache`
///   (`mmap` L2) + `NVMeSliceReader` (`F_NOCACHE`) + `PrefetchStagingPool`
/// - `NanoSessionState`: persistent GPU state + preallocated scratch for both 100% GPU-resident single-token
///   decode (with pre-attention shortcut MoE overlap) and in-place `B=256` chunked GEMM/expert-grouped prefill.
public final class NanoDistributedBackend: @unchecked Sendable {
    public static let defaultL1Slots = 2_192
    public static let defaultL1SlotsShardedDown = 2_208
    public static let defaultL1SlotsShardedDownUp = 2_272
    public static let defaultL2Slots = 416
    public static let defaultL2SlotsShardedDown = 416
    public static let defaultPrefillChunk = 64
    /// Pinned system-prefix milestone (`14 * 64 = 896` tokens inside Mistral 5 Nano's
    /// `~953`-token quant-finance/system prompt), fitting at the exact top of
    /// `NanoSparseKVStore.allVisibleLimit` (`2,048`) so EVERY distinct user request restores the
    /// shared system prefix from unified RAM in `< 2 ms` and prefills only the short user tail.
    /// The exact template-derived system boundary is additionally passed per request as an
    /// authenticated milestone by `Mistral5NanoServeCommand`.
    public static let pinnedSystemPrefixMilestone = 896 // 14 * 64 tokens inside the quant-finance prompt
    /// Extended shared agent-prefix milestone (`8,576` tokens = `134 * 64`, the OpenCode CLI system+tools
    /// prompt shared by every staggered session). Captured once as a self-contained pinned snapshot (hot + cold
    /// owned KV rows), every new session restores it across slots in RAM/SSD and prefills only the ~96-token
    /// user-message tail instead of ~6,620 tokens (`TTDD_NANO_EXTENDED_PREFIX_MILESTONE=0` disables).
    public static let extendedPinnedPrefixMilestoneDefault = 8_576
    private final class PinnedMilestoneRegistry: @unchecked Sendable {
        let lock = NSLock()
        var values: [Int] = []
    }

    private static let dynamicMilestoneRegistry = PinnedMilestoneRegistry()

    private struct PrefixEnvironmentConfig {
        let extendedPinnedPrefixMilestone: Int
        let pinnedPrefixMilestonesBase: [Int]
        let configuredSelfContainedLimit: Int
        let pinnedSnapshotTTL: Double
        let isPrefixCacheEnabled: Bool
        let useSuperChunkPrefill: Bool
        let forcedTestPrefillChunkTokens: Int?
        let traceLockstep: Bool

        static func resolve(
            from env: [String: String] = ProcessInfo.processInfo.environment
        ) -> PrefixEnvironmentConfig {
            let extended: Int
            if let raw = env["TTDD_NANO_EXTENDED_PREFIX_MILESTONE"], let value = Int(raw) {
                extended = max(0, min(16_384, value))
            } else {
                extended = NanoDistributedBackend.extendedPinnedPrefixMilestoneDefault
            }
            var baseMilestones: [Int] = []
            if let raw = env["TTDD_NANO_PREFIX_MILESTONES"], !raw.isEmpty {
                baseMilestones = raw
                    .split(separator: ",")
                    .compactMap { Int($0.trimmingCharacters(in: .whitespaces)) }
                    .filter { $0 >= 64 && $0 <= 32_768 }
            } else {
                baseMilestones = [NanoDistributedBackend.pinnedSystemPrefixMilestone]
                if extended > NanoDistributedBackend.pinnedSystemPrefixMilestone
                    && !baseMilestones.contains(extended)
                {
                    baseMilestones.append(extended)
                }
            }
            let scLimit: Int
            if let raw = env["TTDD_NANO_MAX_SELF_CONTAINED_TOKENS"], let parsed = Int(raw) {
                scLimit = max(64, min(131_072, parsed))
            } else {
                scLimit = 16_384
            }
            let ttl: Double
            if let raw = env["TTDD_NANO_PINNED_SNAPSHOT_TTL"], let val = Double(raw), val > 0 {
                ttl = val
            } else {
                ttl = 86_400 * 365
            }
            let forcedChunk: Int?
            if let rawForced = env["TTDD_NANO_TEST_PREFILL_CHUNK_TOKENS"],
                let parsedForced = Int(rawForced), parsedForced > 0
            {
                forcedChunk = parsedForced
            } else {
                forcedChunk = nil
            }
            return PrefixEnvironmentConfig(
                extendedPinnedPrefixMilestone: extended,
                pinnedPrefixMilestonesBase: baseMilestones,
                configuredSelfContainedLimit: scLimit,
                pinnedSnapshotTTL: ttl,
                isPrefixCacheEnabled: env["TTDD_PREFIX_CACHE"] != "0",
                useSuperChunkPrefill: env["TTDD_NANO_SUPER_PREFILL"] != "0",
                forcedTestPrefillChunkTokens: forcedChunk,
                traceLockstep: env["MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1"
            )
        }
    }

    private final class PrefixConfigBox: @unchecked Sendable {
        let lock = NSLock()
        var snapshot = PrefixEnvironmentConfig.resolve()
    }

    private static let prefixConfigBox = PrefixConfigBox()

    /// Snapshots prefix/chunk scheduling environment variables once at initialization (or test setup)
    /// so lockstep prefill chunking never re-reads `ProcessInfo.processInfo.environment` mid-request.
    public static func refreshPrefixEnvironmentSnapshot(
        from env: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let resolved = PrefixEnvironmentConfig.resolve(from: env)
        prefixConfigBox.lock.lock()
        prefixConfigBox.snapshot = resolved
        prefixConfigBox.lock.unlock()
        NanoPrefixCachePersistence.refreshEnvironmentSnapshot(from: env)
    }

    private static var currentPrefixConfig: PrefixEnvironmentConfig {
        prefixConfigBox.lock.lock()
        let cfg = prefixConfigBox.snapshot
        prefixConfigBox.lock.unlock()
        return cfg
    }

    /// Registers runtime-measured template boundaries (for example the exact end of the
    /// TTDD system prompt) as additional pinned prefix milestones when identical across all ranks.
    /// Callers in distributed serving pass per-request broadcast `extraMilestones` over `Mistral5NanoServeControl`
    /// rather than mutating rank-local static state mid-flight.
    public static func registerDynamicPinnedMilestones(_ values: [Int]) {
        let filtered = values.filter { $0 >= 64 && $0 <= 32_768 }
        guard !filtered.isEmpty else { return }
        dynamicMilestoneRegistry.lock.lock()
        for value in filtered where !dynamicMilestoneRegistry.values.contains(value) {
            dynamicMilestoneRegistry.values.append(value)
        }
        dynamicMilestoneRegistry.lock.unlock()
    }

    public static var extendedPinnedPrefixMilestone: Int {
        currentPrefixConfig.extendedPinnedPrefixMilestone
    }

    public static var pinnedPrefixMilestones: [Int] {
        var milestones = currentPrefixConfig.pinnedPrefixMilestonesBase
        dynamicMilestoneRegistry.lock.lock()
        milestones.append(contentsOf: dynamicMilestoneRegistry.values)
        dynamicMilestoneRegistry.lock.unlock()
        return Array(Set(milestones)).sorted()
    }
    private static func availableUnifiedMemoryBytes() -> UInt64 {
        var vmInfo = vm_statistics64_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<vm_statistics64_data_t>.size / MemoryLayout<integer_t>.size)
        let hostPort = mach_host_self()
        defer { mach_port_deallocate(mach_task_self_, hostPort) }
        let kr = withUnsafeMutablePointer(to: &vmInfo) { ptr in
            ptr.withMemoryRebound(to: integer_t.self, capacity: Int(count)) { intPtr in
                host_statistics64(hostPort, HOST_VM_INFO64, intPtr, &count)
            }
        }
        guard kr == KERN_SUCCESS else { return 0 }
        var pageSize: vm_size_t = 0
        host_page_size(hostPort, &pageSize)
        return (UInt64(vmInfo.free_count) + UInt64(vmInfo.inactive_count)) * UInt64(pageSize)
    }

    private static var configuredSelfContainedLimit: Int {
        currentPrefixConfig.configuredSelfContainedLimit
    }
    public static var maxSelfContainedPinnedTokens: Int { configuredSelfContainedLimit }
    /// Maximum token count for self-contained block checkpoints (extends beyond the
    /// 8,576-token OpenCode milestone so large first-user-prompt templates can checkpoint).
    public static var maxSelfContainedSnapshotTokens: Int { configuredSelfContainedLimit }
    /// Pinned system/client milestone snapshots deliberately ignore short ephemeral client
    /// prompt-cache TTLs; default 365 days, override with `TTDD_NANO_PINNED_SNAPSHOT_TTL`.
    public static var pinnedSnapshotTTL: Double {
        currentPrefixConfig.pinnedSnapshotTTL
    }
    /// Power-of-2 in-RAM slot-cursor snapshot cap (`4` slots; self-contained snapshots persist on SSD).
    private static let maxPrefixSnapshots = 4

    private struct NanoStageProfile {
        var tokens: Int = 0
        var embedAndARNs: UInt64 = 0
        var moePrepWallNs: UInt64 = 0
        var moePrepGPUNs: UInt64 = 0
        var cpuRoutePrepNs: UInt64 = 0
        var gdpWallNs: UInt64 = 0
        var gdpGPUNs: UInt64 = 0
        var sparseWallNs: UInt64 = 0
        var sparseGPUNs: UInt64 = 0
        var attnARNs: UInt64 = 0
        var denseFFNWallNs: UInt64 = 0
        var denseFFNGPUNs: UInt64 = 0
        var denseARNs: UInt64 = 0
        var moeHitWallNs: UInt64 = 0
        var moeHitGPUNs: UInt64 = 0
        var moeHitCount: Int = 0
        var moeWave1WallNs: UInt64 = 0
        var moeWave1GPUNs: UInt64 = 0
        var moeNVMeWaitNs: UInt64 = 0
        var moeWave2WallNs: UInt64 = 0
        var moeWave2GPUNs: UInt64 = 0
        var moeMissCount: Int = 0
        var moeARNs: UInt64 = 0
        var tailFlushWallNs: UInt64 = 0
        var tailFlushGPUNs: UInt64 = 0
        var lmHeadWallNs: UInt64 = 0
        var lmHeadGPUNs: UInt64 = 0
        var sampleARNs: UInt64 = 0
        var mtpDraftWallNs: UInt64 = 0
        var verifyWallNs: UInt64 = 0
        var verifyNVMeWaitNs: UInt64 = 0
    }

    public let rank: Int
    public let worldSize: Int
    public let geometry: Mistral5NanoModelGeometry
    public let qualityProfile: NanoQualityLossProfile
    public let context: MetalContext
    public let pipelines: NanoMetalPipelines
    public let trunk: NanoTrunkSlab
    public let embeddings: NanoEmbeddingStreamer
    public let experts: NanoExpertResidency
    public let state: NanoSessionState
    public let collectives: Mistral5NanoCollectives
    public let mtpDraftEngine: NanoMTPDraftEngine?
    /// Optional rank-0 V2 router trace & `shortcut_samples_f32.bin` recorder (`nil` unless `TTDD_V2_TRACE_OUT_DIR` is set on rank 0).
    public let v2TraceRecorder: V2RouterTraceRecorder?
    /// Queue of Eagle `(tokenID, targetHidden[3072])` pairs awaiting consumption by `NanoMTPDraftEngine` on the next speculative cycle.
    internal var mtpPendingEagleTokens: [Int] = []
    internal var mtpPendingEagleHiddens: [Float] = []
    public private(set) var mtpAcceptedDraftCount: UInt64 = 0
    public private(set) var mtpProposedDraftCount: UInt64 = 0
    public private(set) var mtpVerifySteps: UInt64 = 0
    /// Number of times MTP had to fall back to K=0 because its draft cursor was out of sync.
    public internal(set) var mtpDesyncFallbackCount: UInt64 = 0
    internal let nextMoEBlockIndex: [Int: Int]
    internal let secondMoEBlockIndex: [Int: Int]
    internal let orderedMoEBlockIndices: [Int]
    internal let moeOrdinalByBlockIndex: [Int: Int]
    public let residentExpertMode: Bool
    internal let useSpecRouterLookahead: Bool
    internal let useSpecL2Lookahead: Bool
    internal let specRouterScanCount: Int
    internal let specRouterMaxPrefetch: Int
    internal let useBF16WideK8: Bool
    internal let useFastMXFP4: Bool
    internal let useDirectLUTMXFP4: Bool
    internal let useEarlySpecSignal: Bool
    internal let useSpecDuringAttnAR: Bool
    internal let useAMXSpecRouter: Bool
    internal let amxSpecRouter: NanoAMXSpeculativeRouter?
    internal let useFusedGDPDeltaNorm: Bool
    internal let useOverlapLatentAR: Bool
    internal let useShardedDownProj: Bool
    internal let useUnretainedCB: Bool
    internal let profileEnabled: Bool
    private var stageProfile = NanoStageProfile()
    internal var deferredFinalTail: NanoPendingDecodeTail?

    private struct NanoPreEncodedMoE {
        let cb: MTLCommandBuffer
        let probe: (targetBlockNumber: Int, biases: [Float])?
        let specTicket: UInt64?
    }

    public internal(set) var processedTokens: Int = 0
    internal var processedTokenHistory: [Int] = []
    internal var prefixSnapshots: [NanoPrefixCacheSnapshot] = []
    /// Short-lived single-entry cache for the cross-rank restore agreement handshake
    /// (proposal -> exact availability check -> restore) to avoid decoding the same
    /// 20–30 MiB snapshot three times per request. Cleared after restore.
    internal var stagedExactPrefixSnapshot: NanoPrefixCacheSnapshot?
    internal var stagedExactPrefixKind: TTDDCacheKind?
    public internal(set) var tokenMaskActive = false
    public var tokenMaskSource: (any DistributedTokenMaskSource)?
    public internal(set) var lastTokenLogprob: Double?
    public internal(set) var lastTopLogprobs: [(token: Int, logprob: Double)] = []
    internal var tokenMaskLocalBuf: [UInt8] = []
    internal var tokenMaskRecvBuf: [UInt8] = []
    internal var tokenMaskWords: [UInt32] = []

    internal var sessionSlotsStorage: [NanoSessionSlot]?
    internal let kvDirectoryURL: URL
    private let slabResidencySet: (any MTLResidencySet)?
    private let kvStatsQueue = DispatchQueue(label: "ttdd.nano.kvstats", qos: .utility)
    private var kvStatsTimer: DispatchSourceTimer?

    deinit {
        kvStatsTimer?.cancel()
        if let rs = slabResidencySet {
            context.commandQueue.removeResidencySet(rs)
            context.specCommandQueue.removeResidencySet(rs)
        }
        experts.shutdownAndDrain()
    }

    public init(
        reader: Mistral5NanoPackageReader,
        collectives: Mistral5NanoCollectives,
        context: MetalContext? = nil,
        kvDirectory: URL? = nil,
        contextLimit: Int = Mistral5NanoModelGeometry.contextLength,
        l1Slots: Int? = nil,
        l2Slots: Int? = nil,
        prefillChunkTokens: Int? = nil,
        enableMultiSessionSlots: Bool = false,
        qualityProfile: NanoQualityLossProfile? = nil,
        maxSessionSlots: Int? = nil
    ) throws {
        let resolvedQualityProfile = qualityProfile ?? NanoQualityLossProfile.fromEnvironment()
        let resolvedMaxSessions = enableMultiSessionSlots
            ? NanoSessionSlot.resolvedMaxSessions(override: maxSessionSlots)
            : 1
        let twoSessionDefault = enableMultiSessionSlots && resolvedMaxSessions <= 2
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            if ProcessInfo.processInfo.environment["TTDD_RESIDENCY_SET"] == nil {
                setenv("TTDD_RESIDENCY_SET", "0", 1)
            }
            resolvedContext = try MetalContext()
        }
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let shardDown =
            (collectives is Mistral5NanoRingCollectives)
            && (ProcessInfo.processInfo.environment["TTDD_NANO_SHARD_DOWN"] != "0")
        let shardUp =
            (collectives is Mistral5NanoRingCollectives)
            && (ProcessInfo.processInfo.environment["TTDD_NANO_SHARD_UP"] == "1")
        let envL1 = Int(ProcessInfo.processInfo.environment["TTDD_NANO_L1_SLOTS"] ?? "")
        let envL2 = Int(ProcessInfo.processInfo.environment["TTDD_NANO_L2_SLOTS"] ?? "")
        let sharedKVMode = ProcessInfo.processInfo.environment["TTDD_NANO_SHARED_KV"] == "1"
        let indexerPrecision = Mistral5NanoIndexerKeyStorage.Precision.resolved(
            environment: ProcessInfo.processInfo.environment)
        let envChunk = Int(ProcessInfo.processInfo.environment["TTDD_NANO_PREFILL_CHUNK"] ?? "")
        // Clean-Sheet MTP v2 policy (`TTDD_NANO_MTP`):
        // - At `0%` lossless default (`tierPercent == 0`, exact top-10 routing), non-MTP `K = 0` single-token decode
        //   (`L1 = 2,208` target slots, `1.93 s` cold TTFT, `0.28 s` warm TTFT, `12.14 tok/s` cold decode, `6,016` NVMe reads)
        //   outperforms cold MTP v2 (`11.65 tok/s`, `10,499` NVMe reads) because rejected speculative drafts pull extra cold
        //   top-10 experts from SSD; users can still opt into lossless MTP v2 anytime via `TTDD_NANO_MTP=1`.
        // - At `1%..5%` quality-loss tiers (`tierPercent > 0`, where Q8 trunk compression frees `+512..+1,088` wired L1 slots
        //   up to `3,008` slots and relaxed logit acceptance yields high draft acceptance), MTP v2 turns ON automatically (`16.09..18.46 tok/s`)!
        let mtpEnv = ProcessInfo.processInfo.environment["TTDD_NANO_MTP"]
        let enableMTP: Bool
        if let mtpEnv {
            enableMTP = (mtpEnv != "0" && !mtpEnv.isEmpty)
        } else {
            enableMTP = !sharedKVMode
                && (resolvedQualityProfile.tierPercent > 0)
                && (l1Slots == nil || (l1Slots ?? 0) >= 1_024)
        }
        let isolatedMTPSlotsForMode: Int? = enableMTP
            ? (resolvedQualityProfile.bonusL1SlotsFromQ8Trunk >= 1_000
                ? 224
                : NanoExpertResidency.defaultMTPIsolatedSlots)
            : 0
        let expandKVHot = NanoQualityLossProfile.shouldExpandKVHotWindow(
            kvMode: resolvedQualityProfile.kvMode
        )
        let defaultL1ForMode = Self.resolvedDefaultL1Slots(
            enableMultiSessionSlots: enableMultiSessionSlots,
            maxSessions: resolvedMaxSessions,
            sharedKV: sharedKVMode,
            shardDown: shardDown,
            shardUp: shardUp,
            qualityProfile: resolvedQualityProfile,
            kvMode: resolvedQualityProfile.kvMode,
            expandHotKV: expandKVHot,
            enableMTP: enableMTP
        )
        let defaultL2ForMode = sharedKVMode
            ? 0
            : (twoSessionDefault
                ? 128
                : (enableMultiSessionSlots ? (enableMTP ? 512 : 256) : Self.defaultL2Slots))
        let localRoutedExperts = reader.node.expertBlocks.reduce(0) { $0 + $1.recordCount }
        let localMTPExperts = reader.node.mtpExpertBlocks.reduce(0) { $0 + $1.recordCount }
        let residentMTPTotal = enableMTP ? localMTPExperts : 0
        let residentNeededBytes = Int64(
            localRoutedExperts + residentMTPTotal + NanoExpertResidency.prefetchExtraSlots
        ) * Int64(NanoExpertResidency.recordBytes)
        let physicalMemory = Int64(ProcessInfo.processInfo.physicalMemory)
        let availableMemory = Int64(Self.availableUnifiedMemoryBytes())
        let metalBufferLimit = Int64(resolvedContext.device.maxBufferLength)
        let residentRequest = (ProcessInfo.processInfo.environment[
            "TTDD_NANO_RESIDENT_EXPERTS"] ?? "auto").lowercased()
        let residentMode: Bool
        switch residentRequest {
        case "0", "false", "off":
            residentMode = false
        case "1", "true", "on":
            residentMode = metalBufferLimit >= residentNeededBytes
                && physicalMemory > residentNeededBytes + 1_073_741_824
        default:
            residentMode = metalBufferLimit >= residentNeededBytes
                && physicalMemory > residentNeededBytes + 6 * 1_073_741_824
                && availableMemory > residentNeededBytes + 3 * 1_073_741_824
                && l1Slots == nil && envL1 == nil
        }
        let resolvedL1: Int
        let resolvedL2: Int
        let resolvedMTPSlots: Int?
        if residentMode {
            resolvedL1 = localRoutedExperts + residentMTPTotal
            resolvedL2 = 0
            resolvedMTPSlots = residentMTPTotal
        } else {
            resolvedL1 = l1Slots ?? envL1 ?? defaultL1ForMode
            resolvedL2 = l2Slots ?? envL2 ?? defaultL2ForMode
            resolvedMTPSlots = isolatedMTPSlotsForMode
        }
        self.residentExpertMode = residentMode
        Self.refreshPrefixEnvironmentSnapshot()
        let resolvedChunk = max(
            8,
            ((prefillChunkTokens ?? envChunk ?? resolvedQualityProfile.prefillChunkTokens) / 8) * 8
        )
        TTDDCacheKey.configureRuntimeIdentity(
            modelManifestHash: reader.manifestDigest,
            engineProfileTag: resolvedQualityProfile.canonicalCacheTag(
                shardRoutedDownProj: shardDown,
                shardRoutedUpProj: shardUp,
                enableMTP: enableMTP,
                indexerBits: indexerPrecision.rawValue)
        )

        let resolvedKVDir =
            kvDirectory
            ?? FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run/nano-kv-rank\(collectives.rank)", directoryHint: .isDirectory)
        self.kvDirectoryURL = resolvedKVDir

        self.rank = collectives.rank
        self.worldSize = collectives.worldSize
        self.geometry = geometry
        self.qualityProfile = resolvedQualityProfile
        self.context = resolvedContext
        self.pipelines = try NanoMetalPipelines(device: resolvedContext.device)
        self.trunk = try NanoTrunkSlab(
            reader: reader,
            geometry: geometry,
            device: resolvedContext.device,
            context: resolvedContext,
            shardRoutedDownProj: shardDown,
            shardRoutedUpProj: shardUp,
            loadMTP: enableMTP,
            q8TrunkScope: resolvedQualityProfile.q8TrunkScope
        )
        self.embeddings = try NanoEmbeddingStreamer(reader: reader)
        self.experts = try NanoExpertResidency(
            packageReader: reader,
            geometry: geometry,
            device: resolvedContext.device,
            context: resolvedContext,
            l1Slots: resolvedL1,
            l2Slots: resolvedL2,
            nvmeWorkers: 6,
            mtpDedicatedSlots: resolvedMTPSlots,
            residentPinned: residentMode
        )
        let clampedCtxLimit = min(Mistral5NanoModelGeometry.contextLength, max(2_048, contextLimit))
        self.state = try NanoSessionState(
            device: resolvedContext.device,
            geometry: geometry,
            rank: collectives.rank,
            worldSize: collectives.worldSize,
            kvDirectory: resolvedKVDir,
            contextLimit: clampedCtxLimit,
            maxChunkTokens: resolvedChunk,
            kvCompressionMode: resolvedQualityProfile.kvMode,
            context: resolvedContext,
            twoSessionHotDefault: twoSessionDefault
        )
        if enableMTP, let mtpHandles = self.trunk.mtp {
            self.mtpDraftEngine = try NanoMTPDraftEngine(
                rank: collectives.rank,
                worldSize: collectives.worldSize,
                handles: mtpHandles,
                context: resolvedContext,
                pipelines: self.pipelines,
                trunk: self.trunk,
                embeddings: self.embeddings,
                experts: self.experts,
                state: self.state,
                collectives: collectives,
                kvDirectory: resolvedKVDir,
                contextLimit: clampedCtxLimit,
                qualityProfile: resolvedQualityProfile
            )
        } else {
            self.mtpDraftEngine = nil
        }
        if enableMultiSessionSlots {
            self.sessionSlotsStorage = try NanoSessionSlot.makeFourSlots(
                slot0State: self.state,
                device: resolvedContext.device,
                geometry: geometry,
                rank: collectives.rank,
                worldSize: collectives.worldSize,
                kvDirectory: resolvedKVDir,
                contextLimit: clampedCtxLimit,
                kvCompressionMode: resolvedQualityProfile.kvMode,
                context: resolvedContext,
                maxSessions: resolvedMaxSessions
            )
        } else {
            self.sessionSlotsStorage = nil
        }
        resolvedContext.commitResidencySet()
        self.collectives = collectives
        var nextMoEMap: [Int: Int] = [:]
        var secondMoEMap: [Int: Int] = [:]
        var moeBlockIdxList: [Int] = []
        var moeOrdMap: [Int: Int] = [:]
        for idx in 0..<geometry.blocks.count {
            if case .moe = trunk.blocks[idx].ffn, trunk.blocks[idx].shortcutWide != nil {
                moeOrdMap[idx] = moeBlockIdxList.count
                moeBlockIdxList.append(idx)
            }
            var foundFirst: Int?
            for cand in (idx + 1)..<geometry.blocks.count {
                if case .moe = trunk.blocks[cand].ffn, trunk.blocks[cand].shortcutWide != nil {
                    if foundFirst == nil {
                        nextMoEMap[idx] = cand
                        foundFirst = cand
                    } else {
                        secondMoEMap[idx] = cand
                        break
                    }
                }
            }
        }
        self.nextMoEBlockIndex = nextMoEMap
        self.secondMoEBlockIndex = secondMoEMap
        self.orderedMoEBlockIndices = moeBlockIdxList
        self.moeOrdinalByBlockIndex = moeOrdMap
        self.useSpecRouterLookahead = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_ROUTER"] != "0"
        self.useSpecL2Lookahead = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_L2"] == "1"
        let envSpecScan = Int(ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_SCAN"] ?? "") ?? 12
        let envSpecMax = Int(ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_MAX"] ?? "") ?? 4
        self.specRouterScanCount = min(32, max(10, envSpecScan))
        self.specRouterMaxPrefetch = min(10, max(1, envSpecMax))
        self.useBF16WideK8 = ProcessInfo.processInfo.environment["TTDD_NANO_BF16_WIDEK8"] == "1"
        self.useFastMXFP4 = ProcessInfo.processInfo.environment["TTDD_NANO_FAST_MXFP4"] != "0"
        self.useDirectLUTMXFP4 = ProcessInfo.processInfo.environment["TTDD_NANO_MXFP4_DIRECT_LUT"] != "0"
        self.useEarlySpecSignal = ProcessInfo.processInfo.environment["TTDD_NANO_EARLY_SPEC"] != "0"
        self.useSpecDuringAttnAR = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_DURING_AR"] != "0"
        let wantAMXSpec = ProcessInfo.processInfo.environment["TTDD_NANO_AMX_SPEC_ROUTER"] != "0"
        self.useAMXSpecRouter = wantAMXSpec && self.useSpecRouterLookahead
        self.amxSpecRouter = self.useAMXSpecRouter
            ? NanoAMXSpeculativeRouter(
                rank: collectives.rank,
                trunkBase: UnsafeRawPointer(self.trunk.buffer.contents()),
                experts: self.experts
            )
            : nil
        self.useFusedGDPDeltaNorm = ProcessInfo.processInfo.environment["TTDD_NANO_FUSED_GDP_NORM"] != "0"
        self.useOverlapLatentAR = ProcessInfo.processInfo.environment["TTDD_NANO_OVERLAP_LATENT_AR"] == "1"
        self.useShardedDownProj = shardDown
        self.useUnretainedCB = ProcessInfo.processInfo.environment["TTDD_NANO_UNRETAINED_CB"] != "0"
        self.profileEnabled = ProcessInfo.processInfo.environment["TTDD_NANO_PROFILE"] == "1"
        self.v2TraceRecorder = try V2RouterTraceRecorder.fromEnvironmentIfEnabled(
            rank: collectives.rank,
            geometry: geometry
        )

        let defaultPrewarm = (collectives is Mistral5NanoRingCollectives) && (resolvedL1 >= 1_024)
            ? "pos" : "0"
        let prewarmMode = ProcessInfo.processInfo.environment["TTDD_NANO_PREWARM"] ?? defaultPrewarm
        if prewarmMode != "0" && !prewarmMode.isEmpty {
            let useNegBias = (prewarmMode == "neg_bias")
            let useNormOnly = (prewarmMode == "norm_only")
            // Keep `POSIXExpertVictimCache` (`L2`) lazily populated on L1 evictions (`TTDD_NANO_PREWARM_L2=0` default)
            // so startup allocates `0` dirty anonymous L2 pages (`0` boot swapouts and `0` startup VM compression!).
            let allowL2Prewarm = (ProcessInfo.processInfo.environment["TTDD_NANO_PREWARM_L2"] ?? "0") != "0"
            var blockPriors: [(block: Int, rankedExperts: [Int])] = []
            let trunkPtr = trunk.buffer.contents()
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            let expertCount = Mistral5NanoModelGeometry.routedExperts

            func rankExpertsForLayer(
                gateOffset: Int,
                normOffset: Int?,
                biases: [Float]
            ) -> [Int] {
                let gateBase = trunkPtr.advanced(by: gateOffset).assumingMemoryBound(to: UInt16.self)
                let preNormBase = normOffset.map {
                    trunkPtr.advanced(by: $0).assumingMemoryBound(to: UInt16.self)
                }
                var scored: [(eid: Int, score: Float)] = []
                scored.reserveCapacity(expertCount)
                for eid in 0..<expertCount {
                    let rowPtr = gateBase.advanced(by: eid * hidden)
                    var normSq: Float = 0
                    var col = 0
                    while col < hidden {
                        let w = BF16.toFloat(rowPtr[col])
                        let nw = preNormBase.map { BF16.toFloat($0[col]) } ?? 1.0
                        let v = w * nw
                        normSq += v * v
                        col += 4 // strided L2 sample (768 taps/row -> <2 ms across all 28+1 blocks!)
                    }
                    let rms = (normSq / Float(hidden / 4)).squareRoot()
                    let bias = biases[eid]
                    let priorScore: Float
                    if useNormOnly {
                        priorScore = rms
                    } else if useNegBias {
                        priorScore = rms * 0.05 - bias
                    } else {
                        priorScore = rms * 0.05 + bias
                    }
                    scored.append((eid, priorScore))
                }
                scored.sort {
                    if $0.score != $1.score { return $0.score > $1.score }
                    return $0.eid < $1.eid
                }
                return scored.map(\.eid)
            }

            for (bIdx, block) in geometry.blocks.enumerated() {
                guard case .moe(let moeH) = trunk.blocks[bIdx].ffn else { continue }
                let ranked = rankExpertsForLayer(
                    gateOffset: moeH.gateOffset,
                    normOffset: trunk.blocks[bIdx].shortcutWide?.normWeight.offset,
                    biases: moeH.routerBiasesCPU
                )
                blockPriors.append((block.block, ranked))
            }
            if enableMTP, let mtpH = trunk.mtp {
                let mtpRanked = rankExpertsForLayer(
                    gateOffset: mtpH.moe.gateOffset,
                    normOffset: mtpH.shortcutPreNorm.offset,
                    biases: mtpH.moe.routerBiasesCPU
                )
                blockPriors.append((NanoExpertResidency.mtpBlockLayer, mtpRanked))
            }
            // Load persisted decayed hotness for slot sizing only; never displace router priors
            // with a static historical list (that starved prompt/topic priors in earlier builds).
            _ = TTDDExpertHotness.shared.activateSeeds()
            let allowMTPL2Prewarm = (ProcessInfo.processInfo.environment["TTDD_NANO_PREWARM_MTP_L2"] ?? "0") != "0"
            try? self.experts.prewarmFromRouterPriors(
                blockPriors: blockPriors,
                prewarmL2: allowL2Prewarm,
                prewarmMTPL2: allowMTPL2Prewarm,
                blockSlotWeights: TTDDExpertHotness.shared.blockWeights()
            )
        }

        // Targeted 2-Buffer `MTLResidencySet` (`trunk.buffer` + `experts.expertSlab` ONLY!):
        // Wires ONLY the two immutable-size weight slabs (`~3,853 MiB`) into Apple AGX GPU page tables right at server boot
        // (without wiring transient scratch/KV buffers like global `TTDD_RESIDENCY_SET=1` did!), eliminating `292,000+`
        // first-request WKdm page decompressions (`~3.8 s` CPU/VM penalty!) while preserving `0` swapouts across all 4 nodes!
        if (collectives is Mistral5NanoRingCollectives)
            && ProcessInfo.processInfo.environment["TTDD_NANO_GPU_PREWIRE"] != "0"
        {
            let rsDesc = MTLResidencySetDescriptor()
            rsDesc.label = "ttdd.nano.slabs"
            rsDesc.initialCapacity = 2
            if let rs = try? resolvedContext.device.makeResidencySet(descriptor: rsDesc) {
                resolvedContext.commandQueue.addResidencySet(rs)
                resolvedContext.specCommandQueue.addResidencySet(rs)
                rs.addAllocation(self.trunk.buffer)
                rs.addAllocation(self.experts.expertSlab)
                rs.commit()
                rs.requestResidency()
                self.slabResidencySet = rs
            } else {
                self.slabResidencySet = nil
            }
        } else {
            self.slabResidencySet = nil
        }

        let iogpuMiB = Double(resolvedContext.device.currentAllocatedSize) / 1_048_576.0
        let trunkMiB = Double(trunk.totalBytes) / 1_048_576.0
        let l1MiB = Double(experts.expertSlab.length) / 1_048_576.0
        let l2MiB = Double(experts.l2VictimCache?.totalMappedBytes ?? 0) / 1_048_576.0
        let kvResidentBytes: Int = {
            var sum = self.state.sparseGatheredKBF16Buf.length + self.state.sparseGatheredVBF16Buf.length
            for s in self.state.sparseKVStores.values { sum += s.residentMemoryBytes }
            if let mtp = self.mtpDraftEngine { sum += mtp.kvStore.residentMemoryBytes }
            if let slots = self.sessionSlotsStorage {
                for slot in slots where slot.slotID > 0 {
                    for s in slot.sparseKVStores.values { sum += s.residentMemoryBytes }
                }
            }
            return sum
        }()
        let kvBaselineBF16Bytes: Int = {
            let vSlots = NanoSessionState.maxVerifyV
            var sum = 2 * (vSlots * 2_048 * NanoSparseKVStore.halfRowBytes)
            for s in self.state.sparseKVStores.values { sum += s.bf16BaselineMemoryBytes }
            if let mtp = self.mtpDraftEngine {
                sum += mtp.kvStore.bf16BaselineMemoryBytes
            }
            if let slots = self.sessionSlotsStorage {
                for slot in slots where slot.slotID > 0 {
                    for s in slot.sparseKVStores.values { sum += s.bf16BaselineMemoryBytes }
                }
            }
            return sum
        }()
        let kvMemMiB = Double(kvResidentBytes) / 1_048_576.0
        let kvSavedMiB = Double(kvBaselineBF16Bytes - kvResidentBytes) / 1_048_576.0
        let hotGlobalK = (self.state.kvHotRowsPerRank * collectives.worldSize) / 1_024
        if ProcessInfo.processInfo.environment["TTDD_NANO_INDEXER_PREALLOC"] == "1" {
            for store in self.state.sparseIndexerKeys.values {
                try store.preallocateRows(store.maximumRows)
                store.unbindOwnerThread()
            }
            if let mtp = self.mtpDraftEngine {
                try mtp.indexerKeys.preallocateRows(mtp.indexerKeys.maximumRows)
                mtp.indexerKeys.unbindOwnerThread()
            }
            if let slots = self.sessionSlotsStorage {
                for slot in slots where slot.slotID > 0 {
                    for store in slot.sparseIndexerKeys.values {
                        try store.preallocateRows(store.maximumRows)
                        store.unbindOwnerThread()
                    }
                }
            }
        }
        let sparseBlockCount = max(1, geometry.sparseBlockIndices.count)
        let kvRowBytes = self.state.kvCompressionMode.encodedFullRowBytes
        let kvBytesPerNode4 = 4 * NanoSharedKV.localRows(
            contextLimit: self.state.contextLimit, worldSize: collectives.worldSize)
            * kvRowBytes * sparseBlockCount
        let kvBytesCluster4 = kvBytesPerNode4 * collectives.worldSize
        let indexerBytesPerNode4 = 4 * NanoSharedKV.localRows(
            contextLimit: self.state.contextLimit, worldSize: collectives.worldSize)
            * (indexerPrecision == .q8 ? 132 : 256) * sparseBlockCount
        let indexerAllocatedBytes: Int = {
            var sum = 0
            for store in self.state.sparseIndexerKeys.values { sum += store.allocatedBytes }
            if let mtp = self.mtpDraftEngine { sum += mtp.indexerKeys.allocatedBytes }
            if let slots = self.sessionSlotsStorage {
                for slot in slots where slot.slotID > 0 {
                    for store in slot.sparseIndexerKeys.values { sum += store.allocatedBytes }
                }
            }
            return sum
        }()
        FileHandle.standardError.write(
            Data(
                String(
                    format:
                        "[nano-shared-kv rank=%d shared_kv=%d mode=dcp-local context=%d sessions=%d kv=%dbit kv_node_4s=%.2fMiB kv_cluster_4s=%.2fMiB indexer_bits=%d indexer_node_4s=%.2fMiB indexer_alloc=%.2fMiB l1=%d l2=%d mtp=%d\n",
                    rank, sharedKVMode ? 1 : 0, self.state.contextLimit,
                    sessionSlotsStorage?.count ?? 1,
                    self.state.kvCompressionMode.rawValue,
                    Double(kvBytesPerNode4) / 1_048_576.0,
                    Double(kvBytesCluster4) / 1_048_576.0,
                    indexerPrecision.rawValue,
                    Double(indexerBytesPerNode4) / 1_048_576.0,
                    Double(indexerAllocatedBytes) / 1_048_576.0,
                    experts.l1Capacity, experts.l2Capacity,
                    enableMTP ? 1 : 0
                ).utf8))
        FileHandle.standardError.write(
            Data(
                String(
                    format:
                        "[nano-engine rank=%d] trunk=%.1fMiB(q8=%d) L1=%d+%d(%.1fMiB) L2=%d(%.1fMiB) IOGPU=%.1fMiB chunk=%d ctxLimit=%d qLoss=%d%% kv=%dbit(%.1fMiB,saved=%.1fMiB,hot=%dK) topK=%d/%d\n",
                    rank, trunkMiB, resolvedQualityProfile.q8TrunkScope.rawValue,
                    experts.l1Capacity, experts.mtpCapacity, l1MiB, experts.l2Capacity, l2MiB, iogpuMiB,
                    resolvedChunk, self.state.contextLimit,
                    resolvedQualityProfile.tierPercent, resolvedQualityProfile.kvMode.rawValue,
                    kvMemMiB, kvSavedMiB, hotGlobalK,
                    resolvedQualityProfile.decodeActiveExperts, resolvedQualityProfile.prefillActiveExperts
                ).utf8))
        startKVStatsPublisher()
    }

    /// Snapshot of this rank's KV cache configuration, RAM footprint, and on-disk KV storage
    /// published into `ttdd-cache.metrics.json` for `ttdd-monitor`.
    public func kvStatsSnapshot() -> TTDDKVStatsFile {
        let kvMode = state.kvCompressionMode
        let sessions = sessionSlotsStorage?.count ?? 1
        let contextLimit = state.contextLimit
        let maxContextBytes = Int64(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: contextLimit, sessions: sessions,
                rowBytes: kvMode.encodedFullRowBytes, worldSize: worldSize))
        var hotBytes: Int64 = 0
        var indexerBytes: Int64 = 0
        func addStores(
            _ kvStores: [Int: NanoSparseKVStore],
            _ idxStores: [Int: Mistral5NanoIndexerKeyStorage]
        ) {
            for store in kvStores.values {
                hotBytes += Int64(store.residentMemoryBytes)
            }
            for store in idxStores.values {
                indexerBytes += Int64(store.allocatedBytes)
            }
        }
        addStores(state.sparseKVStores, state.sparseIndexerKeys)
        if let slots = sessionSlotsStorage {
            for slot in slots where slot.slotID > 0 {
                addStores(slot.sparseKVStores, slot.sparseIndexerKeys)
            }
        }
        if let mtp = mtpDraftEngine {
            hotBytes += Int64(mtp.kvStore.residentMemoryBytes)
            indexerBytes += Int64(mtp.indexerKeys.allocatedBytes)
        }
        // Count only backing files owned by the active session slots (and MTP, if
        // enabled); stale files from a previous 4-slot deployment must not inflate
        // the monitor's KV disk/backing telemetry.
        var activeBackingFiles = Set<URL>()
        func collectBackingFiles(_ stores: [Int: NanoSparseKVStore]) {
            for store in stores.values { activeBackingFiles.insert(store.fileURL) }
        }
        collectBackingFiles(state.sparseKVStores)
        if let slots = sessionSlotsStorage {
            for slot in slots where slot.slotID > 0 {
                collectBackingFiles(slot.sparseKVStores)
            }
        }
        if let mtp = mtpDraftEngine { activeBackingFiles.insert(mtp.kvStore.fileURL) }
        var diskBytes: Int64 = 0
        var diskFiles = 0
        for url in activeBackingFiles {
            if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                let size = (attrs[.size] as? NSNumber)?.int64Value
            {
                diskBytes += size
                diskFiles += 1
            }
        }
        let indexerBits = state.sparseIndexerKeys.values.first?.precision.rawValue
            ?? Mistral5NanoIndexerKeyStorage.Precision.resolved().rawValue
        var maxHotRows = state.kvHotRowsPerRank
        if let slots = sessionSlotsStorage {
            for slot in slots {
                if let cap = slot.sparseKVStores.values.first?.hotCapacity {
                    maxHotRows = max(maxHotRows, cap)
                }
            }
        }
        return TTDDKVStatsFile(
            kvBits: kvMode.rawValue,
            indexerBits: indexerBits,
            sessions: sessions,
            contextLimit: contextLimit,
            hotBytes: hotBytes,
            indexerBytes: indexerBytes,
            diskBytes: diskBytes,
            diskFiles: diskFiles,
            maxContextBytes: maxContextBytes,
            sharedMode: ProcessInfo.processInfo.environment["TTDD_NANO_SHARED_KV"] == "1",
            updatedAt: Date().timeIntervalSince1970,
            hotWindowTokens: maxHotRows * worldSize,
            engine: "mistral-5-nano")
    }

    /// Publishes KV stats immediately and then every 2 seconds so the monitor cache page stays
    /// current even while the engine is idle.
    public func publishKVStats() {
        if ProcessInfo.processInfo.environment["TTDD_NANO_KV_STATS_DISABLED"] == "1" { return }
        TTDDCacheStore.shared.updateKVStats(kvStatsSnapshot())
    }

    private func startKVStatsPublisher() {
        let env = ProcessInfo.processInfo.environment
        let isDistributedRing = collectives is Mistral5NanoRingCollectives
        guard isDistributedRing
            || env["TTDD_CACHE_RANK"] != nil
            || env["TTDD_CACHE_DIR"] != nil
            || env["TTDD_CACHE_METRICS_PATH"] != nil
        else { return }
        publishKVStats()
        let timer = DispatchSource.makeTimerSource(queue: kvStatsQueue)
        timer.schedule(deadline: .now() + 2.0, repeating: 2.0)
        timer.setEventHandler { [weak self] in self?.publishKVStats() }
        kvStatsTimer = timer
        timer.resume()
    }

    /// Resets sequence cursors in microseconds while keeping all weights, Metal pipelines,
    /// `expertSlab` L1 cache, and `POSIXExpertVictimCache` L2 warm across requests!
    /// When `clearPrefixCache == false` and active prefix snapshots exist, defers truncating the
    /// append-only KV/indexer history until `prefill()` checks `restoreLongestPrefixIfAvailable`
    /// so repeated-prefix callers (`run-mistral --repeat-requests`, `ttdd serve`) hit the prefix cache in O(1)!
    public func resetSequence(clearPrefixCache: Bool = false) {
        if clearPrefixCache {
            prefixSnapshots.removeAll()
        }
        if !clearPrefixCache && isPrefixCacheEnabled && !prefixSnapshots.isEmpty {
            return
        }
        forceResetSequenceState()
    }

    private func forceResetSequenceState() {
        deferredFinalTail = nil
        processedTokens = 0
        processedTokenHistory.removeAll(keepingCapacity: true)
        mtpPendingEagleTokens.removeAll(keepingCapacity: true)
        mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
        mtpDraftEngine?.reset()
        state.resetSequenceState()
    }

    // MARK: - Prefix Cache (Default-On Multi-Turn Prompt Reuse)

    /// True when a bounded RAM metadata snapshot or persistent snapshot already exists for
    /// `tokenIDs`. Used to skip duplicate mid-chunk capture work; callers that make a
    /// lockstep decision must only consult this on rank 0 and broadcast the result.
    public func hasCachedMetadataSnapshot(tokenIDs: [Int]) -> Bool {
        if prefixSnapshots.contains(where: {
            $0.tokenIDs == tokenIDs && $0.selfContainedSparse == nil
        }) { return true }
        let key = TTDDCacheKey.prefixHash(tokenIDs: tokenIDs)
        return TTDDCacheStore.shared.contains(.prefixTrie, key: key)
            || TTDDCacheStore.shared.contains(.prefixSnapshot, key: key)
    }

    private func hasRAMMetadataSnapshot(tokenIDs: [Int]) -> Bool {
        prefixSnapshots.contains(where: {
            $0.tokenIDs == tokenIDs && $0.selfContainedSparse == nil
        })
    }

    internal var isPrefixCacheEnabled: Bool {
        Self.currentPrefixConfig.isPrefixCacheEnabled
    }

    /// Returns the next uncaptured pinned prefix milestone (`> cursor`) for `promptTokens`, if any.
    /// Used by both single-stream `prefill()` and continuous-four prefill scheduler to split chunks
    /// exactly at `2,048` and `TTDD_NANO_EXTENDED_PREFIX_MILESTONE` (`8,576` default) so the pinned
    /// snapshots can be captured at the exact token boundary on the first request after boot.
    /// Deterministic block-checkpoint boundary for lockstep chunk scheduling.
    public static func nextBlockCheckpointBoundary(after cursor: Int, limit: Int) -> Int? {
        NanoPrefixCachePersistence.nextBlockCheckpointBoundary(after: cursor, limit: limit)
    }

    /// Returns the next deterministic pinned milestone (`> cursor`) for `promptTokens`.
    /// Deliberately does **not** inspect node-local SSD/RAM snapshot contents: every rank must
    /// derive identical collective chunk boundaries in single-stream prefill. Duplicate capture is
    /// prevented inside `capturePrefixSnapshot`, not by skipping the boundary.
    public func nextUncapturedPinnedPrefixMilestone(
        cursor: Int, promptTokens: [Int]
    ) -> Int? {
        guard isPrefixCacheEnabled, promptTokens.count > 16 else { return nil }
        let limit = Self.maxSelfContainedPinnedTokens
        for milestone in Self.pinnedPrefixMilestones
        where milestone > cursor && promptTokens.count > milestone && milestone <= limit {
            return milestone
        }
        return nil
    }

    private func isRestorablePrefixSnapshot(
        _ snap: NanoPrefixCacheSnapshot, promptTokens: [Int], maxRestorable: Int
    ) -> Bool {
        let len = snap.tokenIDs.count
        guard len > 0, len <= maxRestorable,
            Array(promptTokens.prefix(len)) == snap.tokenIDs,
            validateSnapshotShape(snap, includeSelfContained: snap.selfContainedSparse != nil)
        else { return false }
        let canRewindInPlace =
            len <= processedTokenHistory.count
            && Array(processedTokenHistory.prefix(len)) == snap.tokenIDs
        let canRestoreSelfContained =
            snap.selfContainedSparse != nil
            && (mtpDraftEngine == nil || snap.selfContainedMTP != nil)
        if let mtp = mtpDraftEngine {
            if canRewindInPlace, let cur = snap.mtpCursor,
                cur.nextPosition <= mtp.nextPosition, cur.nextPosition == len - 1
            {
                return true
            }
            return snap.selfContainedMTP != nil
        }
        return canRewindInPlace || canRestoreSelfContained
    }

    internal func stagedOrLoadExactPrefixSnapshot(
        promptTokens: [Int], tokenCount: Int
    ) -> NanoPrefixCacheSnapshot? {
        if let staged = stagedExactPrefixSnapshot,
            staged.tokenIDs.count == tokenCount,
            Array(promptTokens.prefix(tokenCount)) == staged.tokenIDs
        {
            return staged
        }
        guard let loaded = NanoPrefixCachePersistence.loadLongestEntry(
            promptTokens: promptTokens, minTokenCount: tokenCount, maxTokenCount: tokenCount),
            loaded.snapshot.tokenIDs.count == tokenCount
        else { return nil }
        stagedExactPrefixSnapshot = loaded.snapshot
        stagedExactPrefixKind = loaded.kind
        return loaded.snapshot
    }

    /// Local proposal for a fail-closed cross-rank prefix restore agreement.
    public func proposeLongestPrefixRestoreLength(promptTokens: [Int]) -> Int {
        stagedExactPrefixSnapshot = nil
        stagedExactPrefixKind = nil
        guard isPrefixCacheEnabled, promptTokens.count >= 16 else { return 0 }
        let maxRestorable = promptTokens.count - 1
        var best = 0
        let now = Date()
        for snap in prefixSnapshots where snap.isPinned || now.timeIntervalSince(snap.createdAt) <= snap.ttlSeconds {
            guard isRestorablePrefixSnapshot(snap, promptTokens: promptTokens, maxRestorable: maxRestorable)
            else { continue }
            best = max(best, snap.tokenIDs.count)
        }
        if let loaded = NanoPrefixCachePersistence.loadLongestEntry(
            promptTokens: promptTokens, maxTokenCount: maxRestorable)
        {
            guard validateSnapshotShape(
                loaded.snapshot, includeSelfContained: loaded.snapshot.selfContainedSparse != nil)
            else {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: loaded.kind, key: loaded.key)
                return best
            }
            if isRestorablePrefixSnapshot(
                loaded.snapshot, promptTokens: promptTokens, maxRestorable: maxRestorable)
            {
                if loaded.snapshot.tokenIDs.count >= best {
                    stagedExactPrefixSnapshot = loaded.snapshot
                    stagedExactPrefixKind = loaded.kind
                }
                best = max(best, loaded.snapshot.tokenIDs.count)
            }
        }
        return best
    }

    /// Verifies this rank can restore exactly `tokenCount` tokens for the prompt.
    public func canRestoreLongestPrefixExact(promptTokens: [Int], tokenCount: Int) -> Bool {
        guard isPrefixCacheEnabled, promptTokens.count >= 16, tokenCount > 0,
            tokenCount <= promptTokens.count - 1
        else { return false }
        let maxRestorable = promptTokens.count - 1
        for snap in prefixSnapshots where snap.tokenIDs.count == tokenCount {
            if isRestorablePrefixSnapshot(snap, promptTokens: promptTokens, maxRestorable: maxRestorable) {
                return true
            }
        }
        guard let persistent = stagedOrLoadExactPrefixSnapshot(
            promptTokens: promptTokens, tokenCount: tokenCount)
        else { return false }
        guard validateSnapshotShape(
            persistent, includeSelfContained: persistent.selfContainedSparse != nil)
        else {
            NanoPrefixCachePersistence.discardInvalidEntry(
                kind: stagedExactPrefixKind ?? .prefixSnapshot,
                key: TTDDCacheKey.prefixHash(tokenIDs: persistent.tokenIDs))
            return false
        }
        return isRestorablePrefixSnapshot(
            persistent, promptTokens: promptTokens, maxRestorable: maxRestorable)
    }

    /// Validates the full geometry/shape of a snapshot before any engine state is mutated.
    /// Prevents malformed or partially corrupted blobs from reaching unchecked indexing or memcpy.
    internal func validateSnapshotShape(
        _ snap: NanoPrefixCacheSnapshot,
        includeSelfContained: Bool
    ) -> Bool {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard snap.finalWideStreamsBF16.count == 3 * hidden else { return false }
        let expectedGDP = geometry.blocks.filter { if case .gdp = $0.mixer { return true }; return false }.count
        let sparseBlocks = geometry.blocks.filter { if case .sparseMQA = $0.mixer { return true }; return false }
        guard snap.gdpSnapshots.count == expectedGDP,
            snap.sparseOwnedCounts.count == sparseBlocks.count,
            snap.sparseReplicatedCounts.count == sparseBlocks.count
        else { return false }
        var gdpCursor = 0
        var sparseCursor = 0
        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                guard let q = state.gdpQConvStates[block.block],
                    let k = state.gdpKConvStates[block.block],
                    let v = state.gdpVConvStates[block.block],
                    let r = state.gdpRecurrentStates[block.block]
                else { return false }
                let g = snap.gdpSnapshots[gdpCursor]
                gdpCursor += 1
                guard g.qConv.count == q.length / 4,
                    g.kConv.count == k.length / 4,
                    g.vConv.count == v.length / 4,
                    g.recurrent.count == r.length / 4
                else { return false }
            case .sparseMQA:
                guard let kv = state.sparseKVStores[block.block],
                    let idx = state.sparseIndexerKeys[block.block]
                else { return false }
                let own = snap.sparseOwnedCounts[sparseCursor]
                let rep = snap.sparseReplicatedCounts[sparseCursor]
                guard own >= 0, own <= kv.maximumOwnedRows,
                    rep >= 0, rep <= NanoSparseKVStore.allVisibleLimit
                else { return false }
                if includeSelfContained, let sc = snap.selfContainedSparse {
                    guard sparseCursor < sc.count else { return false }
                    let s = sc[sparseCursor]
                    let halfWords = kv.compressionMode.encodedHalfRowBytes / 2
                    let native = s.replicatedK.count == rep * halfWords
                        && s.replicatedV.count == rep * halfWords
                        && s.ownedK.count == own * halfWords
                        && s.ownedV.count == own * halfWords
                    let legacy = kv.compressionMode != .bf16
                        && s.replicatedK.count == rep * NanoSparseKVStore.headDim
                        && s.replicatedV.count == rep * NanoSparseKVStore.headDim
                        && s.ownedK.count == own * NanoSparseKVStore.headDim
                        && s.ownedV.count == own * NanoSparseKVStore.headDim
                    guard native || legacy, s.indexerKeys.count == own * 128 else { return false }
                }
                _ = idx
                sparseCursor += 1
            }
        }
        if includeSelfContained {
            if snap.selfContainedSparse != nil,
                snap.selfContainedSparse?.count != sparseBlocks.count { return false }
            if let mtpSnap = snap.selfContainedMTP {
                let cursor = mtpSnap.cursor
                guard cursor.nextPosition >= 0, cursor.ownedKVRows >= 0,
                    cursor.replicatedKVRows >= 0, cursor.indexerRows >= 0
                else { return false }
                let halfWords = state.kvCompressionMode.encodedHalfRowBytes / 2
                let s = mtpSnap.sparse
                guard s.replicatedK.count == cursor.replicatedKVRows * halfWords,
                    s.replicatedV.count == cursor.replicatedKVRows * halfWords,
                    s.ownedK.count == cursor.ownedKVRows * halfWords,
                    s.ownedV.count == cursor.ownedKVRows * halfWords,
                    s.indexerKeys.count == cursor.indexerRows * 128,
                    mtpSnap.finalTargetHidden.count == hidden
                else { return false }
            } else if let mtp = mtpDraftEngine, snap.tokenIDs.count == 1 {
                _ = mtp
            }
        }
        if let cursor = snap.mtpCursor {
            guard cursor.nextPosition >= 0, cursor.ownedKVRows >= 0,
                cursor.replicatedKVRows >= 0, cursor.indexerRows >= 0
            else { return false }
        }
        return true
    }

    /// Keeps slot-0 MTP synchronized across a `D >= 2` multi-slot decode step by draining any
    /// pending accepted-draft pairs plus the just-processed slot-0 token through the draft model,
    /// then leaving the new target hidden queued for the next token. All ranks execute this with
    /// identical inputs because the active slot set and input tokens are broadcast.
    internal func advanceSlot0MTPAfterMultiSessionStep(
        inputToken: Int,
        hidden: [Float],
        previousProcessedTokens: Int
    ) throws {
        guard let mtp = mtpDraftEngine else { return }
        let hiddenSize = Mistral5NanoModelGeometry.hiddenSize
        guard hidden.count == hiddenSize,
            mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hiddenSize,
            mtp.nextPosition + mtpPendingEagleTokens.count == max(0, previousProcessedTokens - 1)
        else {
            mtpDesyncFallbackCount &+= 1
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            return
        }
        var catchupTokens = mtpPendingEagleTokens
        catchupTokens.append(inputToken)
        try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
            guard let hBase = hBuf.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("empty MTP catch-up hidden buffer")
            }
            _ = try mtp.forwardBatch(tokens: catchupTokens, targetHiddensPtr: hBase)
        }
        mtpPendingEagleTokens.removeAll(keepingCapacity: true)
        mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
        mtpPendingEagleHiddens.append(contentsOf: hidden)
    }

    internal func resetSequenceAfterFailedRestore() {
        stagedExactPrefixSnapshot = nil
        stagedExactPrefixKind = nil
        forceResetSequenceState()
    }

    /// Restores the longest valid prefix snapshot matching `promptTokens` (leaving at least 1 token
    /// to prefill so final logits are computed cleanly) and returns the number of restored tokens.
    /// When `agreedTokenCount` is supplied by the rank-0 cross-rank agreement protocol, every rank
    /// restores exactly that length (0 = fail-closed no restore).
    public func restoreLongestPrefixIfAvailable(
        promptTokens: [Int], agreedTokenCount: Int? = nil
    ) throws -> Int {
        guard isPrefixCacheEnabled, promptTokens.count >= 16 else { return 0 }
        if let agreedTokenCount, agreedTokenCount <= 0 {
            stagedExactPrefixSnapshot = nil
            stagedExactPrefixKind = nil
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            forceResetSequenceState()
            return 0
        }
        var loadedPersistentIDs: [Int]?
        var loadedPersistentKind: TTDDCacheKind?
        var loadedPersistentKey: String?
        defer {
            // Drop loaded self-contained SSD blobs from RAM after restore; keep bounded RAM metadata
            // snapshots (they are the fast in-place rewind/repeat-prompt path).
            prefixSnapshots.removeAll { snap in
                if let loadedPersistentIDs, snap.tokenIDs == loadedPersistentIDs,
                    snap.selfContainedSparse != nil
                {
                    return true
                }
                return false
            }
            stagedExactPrefixSnapshot = nil
            stagedExactPrefixKind = nil
        }
        let now = Date()
        prefixSnapshots.removeAll { !$0.isPinned && now.timeIntervalSince($0.createdAt) > $0.ttlSeconds }
        let maxRestorable = promptTokens.count - 1
        if let agreedTokenCount {
            if let persistent = stagedOrLoadExactPrefixSnapshot(
                promptTokens: promptTokens, tokenCount: agreedTokenCount)
            {
                loadedPersistentIDs = persistent.tokenIDs
                loadedPersistentKind = stagedExactPrefixKind
                loadedPersistentKey = TTDDCacheKey.prefixHash(tokenIDs: persistent.tokenIDs)
                insertPrefixSnapshot(persistent, persist: false)
            }
        } else {
            let inMemoryBest = prefixSnapshots.reduce(into: 0) { best, snap in
                let len = snap.tokenIDs.count
                guard len > best, len <= maxRestorable,
                    Array(promptTokens.prefix(len)) == snap.tokenIDs
                else { return }
                best = len
            }
            if inMemoryBest < maxRestorable,
                let loaded = NanoPrefixCachePersistence.loadLongestEntry(
                    promptTokens: promptTokens, minTokenCount: inMemoryBest + 1,
                    maxTokenCount: maxRestorable)
            {
                loadedPersistentIDs = loaded.snapshot.tokenIDs
                loadedPersistentKind = loaded.kind
                loadedPersistentKey = loaded.key
                insertPrefixSnapshot(loaded.snapshot, persist: false)
            }
        }
        var bestIdx: Int?
        var bestLen = 0
        for (idx, snap) in prefixSnapshots.enumerated() {
            let len = snap.tokenIDs.count
            if let agreedTokenCount, len != agreedTokenCount { continue }
            guard len > bestLen, len <= maxRestorable else { continue }
            guard Array(promptTokens.prefix(len)) == snap.tokenIDs else { continue }
            guard validateSnapshotShape(snap, includeSelfContained: snap.selfContainedSparse != nil)
            else { continue }
            let canRewindInPlace =
                len <= processedTokenHistory.count
                && Array(processedTokenHistory.prefix(len)) == snap.tokenIDs
            let canRestoreSelfContained =
                snap.selfContainedSparse != nil
                && (mtpDraftEngine == nil || snap.selfContainedMTP != nil)
            guard canRewindInPlace || canRestoreSelfContained else { continue }
            if let mtp = mtpDraftEngine {
                let mtpRewindOK = canRewindInPlace && snap.mtpCursor != nil
                    && (snap.mtpCursor?.nextPosition ?? -1) <= mtp.nextPosition
                    && snap.mtpCursor?.nextPosition == len - 1
                guard mtpRewindOK || snap.selfContainedMTP != nil else { continue }
            }
            bestLen = len
            bestIdx = idx
        }
        guard let matchIdx = bestIdx else {
            if let key = loadedPersistentKey, let kind = loadedPersistentKind {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
            }
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetSequenceAfterFailedRestore()
            return 0
        }

        let snap = prefixSnapshots[matchIdx]
        let snapKind: TTDDCacheKind =
            (loadedPersistentIDs == snap.tokenIDs ? loadedPersistentKind : nil)
            ?? (snap.isPinned ? .prefixSnapshot : .prefixTrie)
        let useInPlaceRewind =
            snap.tokenIDs.count <= processedTokenHistory.count
            && Array(processedTokenHistory.prefix(snap.tokenIDs.count)) == snap.tokenIDs
        // Refresh TTL on hit only for RAM-retained snapshots.
        if snap.selfContainedSparse == nil || !TTDDCacheStore.shared.enabled {
            prefixSnapshots[matchIdx] = NanoPrefixCacheSnapshot(
                tokenIDs: snap.tokenIDs,
                createdAt: now,
                ttlSeconds: snap.ttlSeconds,
                isPinned: snap.isPinned,
                finalWideStreamsBF16: snap.finalWideStreamsBF16,
                gdpSnapshots: snap.gdpSnapshots,
                sparseOwnedCounts: snap.sparseOwnedCounts,
                sparseReplicatedCounts: snap.sparseReplicatedCounts,
                mtpCursor: snap.mtpCursor,
                selfContainedSparse: snap.selfContainedSparse,
                selfContainedMTP: snap.selfContainedMTP
            )
        }

        struct RestoreItem: Sendable {
            let blockNumber: Int
            let isGDP: Bool
            let cursor: Int
        }
        var items: [RestoreItem] = []
        items.reserveCapacity(geometry.blocks.count)
        var gdpCursor = 0
        var sparseCursor = 0
        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                items.append(RestoreItem(blockNumber: block.block, isGDP: true, cursor: gdpCursor))
                gdpCursor += 1
            case .sparseMQA:
                items.append(RestoreItem(blockNumber: block.block, isGDP: false, cursor: sparseCursor))
                sparseCursor += 1
            }
        }
        let restoreItems = items
        let localState = self.state
        nonisolated(unsafe) let okFlags = UnsafeMutablePointer<UInt8>.allocate(capacity: max(1, restoreItems.count))
        defer { okFlags.deallocate() }
        for i in 0..<max(1, restoreItems.count) { okFlags[i] = 1 }
        @Sendable func restoreItemBody(_ idx: Int) {
            let item = restoreItems[idx]
            if item.isGDP {
                let g = snap.gdpSnapshots[item.cursor]
                guard let q = localState.gdpQConvStates[item.blockNumber],
                    let k = localState.gdpKConvStates[item.blockNumber],
                    let v = localState.gdpVConvStates[item.blockNumber],
                    let r = localState.gdpRecurrentStates[item.blockNumber],
                    g.qConv.count * 4 == q.length, g.kConv.count * 4 == k.length,
                    g.vConv.count * 4 == v.length, g.recurrent.count * 4 == r.length
                else {
                    okFlags[idx] = 0
                    return
                }
                g.qConv.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { memcpy(q.contents(), base, q.length) }
                }
                g.kConv.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { memcpy(k.contents(), base, k.length) }
                }
                g.vConv.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { memcpy(v.contents(), base, v.length) }
                }
                g.recurrent.withUnsafeBytes { raw in
                    if let base = raw.baseAddress { memcpy(r.contents(), base, r.length) }
                }
            } else {
                let owned = snap.sparseOwnedCounts[item.cursor]
                let rep = snap.sparseReplicatedCounts[item.cursor]
                let kv = localState.sparseKVStores[item.blockNumber]
                let idxStore = localState.sparseIndexerKeys[item.blockNumber]
                kv?.unbindOwnerThread()
                idxStore?.unbindOwnerThread()
                defer {
                    kv?.unbindOwnerThread()
                    idxStore?.unbindOwnerThread()
                }
                do {
                    if useInPlaceRewind {
                        if let kv {
                            try kv.rewind(ownedRows: owned, replicatedRows: rep)
                        }
                        if let idxStore, idxStore.count != owned {
                            try idxStore.rewind(to: owned)
                        }
                    } else if let scList = snap.selfContainedSparse, item.cursor < scList.count {
                        let sc = scList[item.cursor]
                        if let kv {
                            try kv.restoreShortContextSnapshot(
                                ownedRows: owned,
                                replicatedRows: rep,
                                replicatedK: sc.replicatedK,
                                replicatedV: sc.replicatedV,
                                ownedK: sc.ownedK,
                                ownedV: sc.ownedV
                            )
                        }
                        if let idxStore {
                            try idxStore.restoreFirstRows(sc.indexerKeys, rowCount: owned)
                        }
                    } else {
                        okFlags[idx] = 0
                    }
                } catch {
                    okFlags[idx] = 0
                }
            }
        }
        DispatchQueue.concurrentPerform(iterations: restoreItems.count, execute: restoreItemBody)
        var anyFailed = false
        for i in 0..<restoreItems.count where okFlags[i] == 0 {
            anyFailed = true
            break
        }
        if anyFailed {
            if let key = loadedPersistentKey, let kind = loadedPersistentKind {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
            }
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetSequenceAfterFailedRestore()
            return 0
        }
        do {
            let singleTokenWideBytes = 3 * Mistral5NanoModelGeometry.hiddenSize * MemoryLayout<UInt16>.stride
            guard snap.finalWideStreamsBF16.count * MemoryLayout<UInt16>.stride == singleTokenWideBytes,
                state.wideStreamsBuf.length >= singleTokenWideBytes
            else {
                if let key = loadedPersistentKey, let kind = loadedPersistentKind {
                    NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
                }
                NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
                resetSequenceAfterFailedRestore()
                return 0
            }
            snap.finalWideStreamsBF16.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(state.wideStreamsBuf.contents(), base, singleTokenWideBytes)
                }
            }
            deferredFinalTail = nil
            processedTokens = snap.tokenIDs.count
            processedTokenHistory = snap.tokenIDs
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            if let mtp = mtpDraftEngine {
                if useInPlaceRewind, let mtpCur = snap.mtpCursor,
                    mtpCur.nextPosition <= mtp.nextPosition,
                    mtpCur.nextPosition == snap.tokenIDs.count - 1
                {
                    try mtp.rewind(to: mtpCur)
                    let hidden = Mistral5NanoModelGeometry.hiddenSize
                    if let cb = try? makeCommandBuffer(),
                        let enc = context.makeDecodeComputeEncoder(cb)
                    {
                        encodeWideRead(
                            encoder: enc,
                            streamsOffset: 0,
                            readHandles: trunk.topLevel.finalReadLogitAndNorm,
                            output: state.finalHiddenBuf,
                            tokens: 1,
                            eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                        )
                        enc.endEncoding()
                        try commitAndWait(cb, label: "nano.prefix.mtpHidden")
                        let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                        mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
                    }
                } else if let scMTP = snap.selfContainedMTP {
                    try mtp.restoreShortContextSnapshot(
                        cursor: scMTP.cursor,
                        replicatedK: scMTP.sparse.replicatedK,
                        replicatedV: scMTP.sparse.replicatedV,
                        ownedK: scMTP.sparse.ownedK,
                        ownedV: scMTP.sparse.ownedV,
                        indexerKeysData: scMTP.sparse.indexerKeys
                    )
                    mtpPendingEagleHiddens = scMTP.finalTargetHidden
                } else {
                    resetSequenceAfterFailedRestore()
                    NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
                    return 0
                }
            }
        } catch {
            if let key = loadedPersistentKey, let kind = loadedPersistentKind {
                NanoPrefixCachePersistence.discardInvalidEntry(kind: kind, key: key)
            }
            NanoPrefixCachePersistence.recordRestoreMetric(for: nil)
            resetSequenceAfterFailedRestore()
            return 0
        }
        NanoPrefixCachePersistence.recordRestoreMetric(for: snap, kind: snapKind)
        NanoPrefixCachePersistence.restoreWarmExperts(for: snap, experts: experts)
        return snap.tokenIDs.count
    }

    internal func insertPrefixSnapshot(_ snap: NanoPrefixCacheSnapshot, persist: Bool = true) {
        let cache = TTDDCacheStore.shared
        let storeAvailable = cache.enabled && cache.operational
        if persist, snap.selfContainedSparse != nil, storeAvailable {
            var warmByBlock: [Int: [Int]] = [:]
            for key in experts.l1Cache.residentKeys() where key.layer < 64 {
                warmByBlock[Int(key.layer), default: []].append(Int(key.expert))
            }
            for (block, ids) in warmByBlock {
                warmByBlock[block] = Array(ids.prefix(64))
            }
            NanoPrefixCachePersistence.store(snap, expertWarmByBlock: warmByBlock)
        }
        // Self-contained KV blobs live on SSD when the store is operational (reloaded on demand)
        // so multiple ~20-60 MiB copies never push the 8 GB nodes into swap. Bounded metadata-only
        // snapshots (GDP/wide/cursors, ~7.56 MiB each) stay in RAM for fast O(1) in-place rewind and
        // repeated-prompt/turn reuse even while the SQLite store is enabled.
        if persist, snap.selfContainedSparse != nil, storeAvailable { return }
        prefixSnapshots.removeAll { $0.tokenIDs == snap.tokenIDs }
        prefixSnapshots.append(snap)
        while prefixSnapshots.count > Self.maxPrefixSnapshots {
            if let evictIdx = prefixSnapshots.firstIndex(where: { !$0.isPinned }) {
                prefixSnapshots.remove(at: evictIdx)
            } else {
                prefixSnapshots.removeFirst()
            }
        }
    }

    private func capturePrefixSnapshot(
        ttlSeconds: Double? = nil,
        isPinned: Bool = false,
        allowExtendedSelfContained: Bool = false
    ) {
        guard isPrefixCacheEnabled, processedTokens >= 15 else { return }
        let cache = TTDDCacheStore.shared
        let storeAvailable = cache.enabled && cache.operational
        let wantsSelfContained = isPinned || allowExtendedSelfContained
        if wantsSelfContained && !isPinned && !storeAvailable { return }
        let selfContainedLimit = isPinned
            ? Self.maxSelfContainedPinnedTokens
            : (allowExtendedSelfContained ? Self.maxSelfContainedSnapshotTokens : 2_048)
        if wantsSelfContained && storeAvailable && processedTokens > selfContainedLimit {
            return
        }
        if wantsSelfContained && storeAvailable {
            let key = TTDDCacheKey.prefixHash(tokenIDs: processedTokenHistory)
            let kind: TTDDCacheKind = isPinned ? .prefixSnapshot : .prefixTrie
            if cache.contains(kind, key: key) { return }
        }
        if prefixSnapshots.contains(where: {
            $0.tokenIDs == processedTokenHistory && $0.isPinned == isPinned
                && (($0.selfContainedSparse != nil) == wantsSelfContained)
        }) { return }
        try? flushDeferredFinalTailIfNeeded()
        var gdpSnaps: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = []
        var sparseOwned: [Int] = []
        var sparseRep: [Int] = []
        var scSparse: [NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot]? =
            (wantsSelfContained && processedTokens <= selfContainedLimit) ? [] : nil
        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                guard
                    let q = state.gdpQConvStates[block.block],
                    let k = state.gdpKConvStates[block.block],
                    let v = state.gdpVConvStates[block.block],
                    let r = state.gdpRecurrentStates[block.block]
                else {
                    return
                }
                gdpSnaps.append((
                    qConv: Self.copyFloats(q, count: q.length / 4),
                    kConv: Self.copyFloats(k, count: k.length / 4),
                    vConv: Self.copyFloats(v, count: v.length / 4),
                    recurrent: Self.copyFloats(r, count: r.length / 4)
                ))
            case .sparseMQA:
                guard let kv = state.sparseKVStores[block.block],
                    let idxStore = state.sparseIndexerKeys[block.block]
                else { return }
                let own = kv.localCount
                let rep = kv.allVisibleCount
                sparseOwned.append(own)
                sparseRep.append(rep)
                if scSparse != nil {
                    if let kvSnap = kv.captureShortContextSnapshot(ownedRows: own, replicatedRows: rep),
                        let idxSnap = idxStore.captureFirstRows(own)
                    {
                        scSparse?.append(
                            NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                                replicatedK: kvSnap.replicatedK,
                                replicatedV: kvSnap.replicatedV,
                                ownedK: kvSnap.ownedK,
                                ownedV: kvSnap.ownedV,
                                indexerKeys: idxSnap
                            ))
                    } else {
                        scSparse = nil
                    }
                }
            }
        }
        var scMTP: NanoPrefixCacheSnapshot.ShortContextMTPSnapshot?
        if scSparse != nil, let mtp = mtpDraftEngine, let mtpSnap = mtp.captureShortContextSnapshot() {
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            let finalHidden: [Float]
            if mtpPendingEagleHiddens.count == hidden && mtpPendingEagleTokens.isEmpty {
                finalHidden = mtpPendingEagleHiddens
            } else if let cb = try? makeCommandBuffer(), let enc = context.makeDecodeComputeEncoder(cb) {
                encodeWideRead(
                    encoder: enc,
                    streamsOffset: 0,
                    readHandles: trunk.topLevel.finalReadLogitAndNorm,
                    output: state.finalHiddenBuf,
                    tokens: 1,
                    eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                )
                enc.endEncoding()
                try? commitAndWait(cb, label: "nano.prefix.captureMTPHidden")
                let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                finalHidden = Array(UnsafeBufferPointer(start: hPtr, count: hidden))
            } else {
                finalHidden = []
            }
            if finalHidden.count == hidden {
                scMTP = NanoPrefixCacheSnapshot.ShortContextMTPSnapshot(
                    cursor: mtpSnap.cursor,
                    sparse: NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
                        replicatedK: mtpSnap.replicatedK,
                        replicatedV: mtpSnap.replicatedV,
                        ownedK: mtpSnap.ownedK,
                        ownedV: mtpSnap.ownedV,
                        indexerKeys: mtpSnap.indexerKeys
                    ),
                    finalTargetHidden: finalHidden
                )
            }
        } else if let mtp = mtpDraftEngine,
            mtp.nextPosition == processedTokens - 1,
            mtpPendingEagleTokens.isEmpty,
            mtpPendingEagleHiddens.isEmpty
        {
            // CRITICAL (`chunkCount == 1` prefill tail fix): when `capturePrefixSnapshot()` runs at `snapshotBoundary == tokens.count - 1`
            // (`cursor == 2,112` on `2,113` tokens!) right after `advancePrefillChunk(2048..<2112)` or `advanceSingleToken`,
            // make sure `mtpPendingEagleHiddens` ALWAYS holds `[h_{processedTokens - 1}]` BEFORE `advanceSingleToken(tokens[2112])` runs!
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            if let cb = try? makeCommandBuffer(), let enc = context.makeDecodeComputeEncoder(cb) {
                encodeWideRead(
                    encoder: enc,
                    streamsOffset: 0,
                    readHandles: trunk.topLevel.finalReadLogitAndNorm,
                    output: state.finalHiddenBuf,
                    tokens: 1,
                    eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                )
                enc.endEncoding()
                try? commitAndWait(cb, label: "nano.prefix.primeMTPHidden")
                let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
            }
        }
        let wideCount = 3 * Mistral5NanoModelGeometry.hiddenSize
        let widePtr = state.wideStreamsBuf.contents().bindMemory(to: UInt16.self, capacity: wideCount)
        let wideCopy = Array(UnsafeBufferPointer(start: widePtr, count: wideCount))
        let resolvedTTL = isPinned ? Self.pinnedSnapshotTTL : (ttlSeconds ?? 7 * 24 * 3600)
        let snap = NanoPrefixCacheSnapshot(
            tokenIDs: processedTokenHistory,
            createdAt: Date(),
            ttlSeconds: resolvedTTL,
            isPinned: isPinned,
            finalWideStreamsBF16: wideCopy,
            gdpSnapshots: gdpSnaps,
            sparseOwnedCounts: sparseOwned,
            sparseReplicatedCounts: sparseRep,
            mtpCursor: mtpDraftEngine?.captureCursorSnapshot(),
            selfContainedSparse: scSparse,
            selfContainedMTP: scMTP
        )
        insertPrefixSnapshot(snap)
    }

    // MARK: - Public Prefill & Decode Entry Points

    /// Prefills `tokens` using in-place chunked BF16 GEMM + offset-sorted `F_NOCACHE` expert-grouped MXFP4
    /// (with prefix-cache reuse when enabled), leaving `state.wideStreamsBuf` at the final prompt token
    /// ready to compute local LM-head logits.
    @discardableResult
    public func prefill(
        tokens: [Int],
        allowPrefixCache: Bool = true,
        mediaRows: [Float]? = nil,
        extraMilestones: [MistralServePrefixMilestone] = [],
        agreedRestoreTokenCount: Int? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onProgress: ((Int) -> Void)? = nil
    ) throws -> Int {
        guard !tokens.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("prefill requires at least one token")
        }
        v2TraceRecorder?.pollControlIfNeeded(force: true)
        mtpDraftEngine?.recordActiveCandidateTokens(tokens)
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let mediaTokenCount = tokens.reduce(0) {
            $0 + ($1 == Mistral5NanoVisionEncoder.imageTokenID ? 1 : 0)
        }
        if let mediaRows, mediaRows.count != mediaTokenCount * hidden {
            throw Mistral5NanoMetalError.invalidBuffer(
                "media rows \(mediaRows.count) do not match \(mediaTokenCount) image placeholders")
        }
        let prefixCacheAllowed = allowPrefixCache && mediaTokenCount == 0
        let restored: Int
        if prefixCacheAllowed {
            restored = try restoreLongestPrefixIfAvailable(
                promptTokens: tokens, agreedTokenCount: agreedRestoreTokenCount)
        } else {
            forceResetSequenceState()
            restored = 0
        }
        let remaining = tokens.count - restored
        guard processedTokens + remaining <= state.contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill (\(tokens.count)) exceeds context limit (\(state.contextLimit))")
        }
        // Always notify `onProgress?(0)` AFTER any prefix-cache restore and BEFORE actual prefill compute begins
        // (even when `restored == 0`!), so `TTDDLiveMetrics.beginAttempt` starts the prefill stopwatch at the
        // start of chunk 0 rather than at the end of chunk 0 (which previously divided 26 tokens by ~5.6 ms -> 4,601 tok/s).
        onProgress?(0)

        // Capture a prefix snapshot at `tokens.count - 1` inside `advancePrefillChunk` without splitting off
        // the final token into a second 40-block pass!
        // CRITICAL (`NB-110`): Derive `snapshotBoundary` strictly from shared deterministic configuration
        // (`prefixCacheAllowed && isPrefixCacheEnabled && tokens.count > 16`), NEVER from node-local
        // `hasRAMMetadataSnapshot`, so all four ranks always schedule identical collective prefill chunk
        // splits even if a local RAM snapshot list ever differed; `capturePrefixSnapshot()` already deduplicates.
        let snapshotCfg = Self.currentPrefixConfig
        let snapshotBoundary = (prefixCacheAllowed && snapshotCfg.isPrefixCacheEnabled && tokens.count > 16)
            ? (tokens.count - 1) : -1
        let useSuperChunkPrefill = snapshotCfg.useSuperChunkPrefill && state.maxChunkTokens >= 16

        var mediaCursor = 0
        if restored > 0 {
            for index in 0..<restored where tokens[index] == Mistral5NanoVisionEncoder.imageTokenID {
                mediaCursor += 1
            }
        }
        let extraMilestoneSpecs = extraMilestones
            .filter {
                $0.position > 0 && $0.position < tokens.count
                    && $0.position <= Self.maxSelfContainedSnapshotTokens
            }
            .sorted { $0.position < $1.position }
        var capturedExtraMilestones: Set<Int> = []
        // Derive block-checkpoint stop boundaries purely from shared config (`TTDD_CACHE_DISABLED != "1"`),
        // while still gating local SSD capture on `cacheAvailable` (`operational`), so rank-local SQLite I/O
        // faults can never desynchronize lockstep prefill chunk sizes across ranks!
        let cacheScheduleEnabled = ProcessInfo.processInfo.environment["TTDD_CACHE_DISABLED"] != "1"
        let cacheAvailable = TTDDCacheStore.shared.enabled && TTDDCacheStore.shared.operational
        var cursor = restored
        let traceLockstep = snapshotCfg.traceLockstep
        while cursor < tokens.count {
            let chunkStartCursor = cursor
            // Stop cleanly at the next uncaptured pinned prefix milestone (`2,048` universal Three-Role
            // prompt + `8,576` extended OpenCode system+tools prefix, plus exact template/client
            // breakpoint boundaries) so we capture self-contained snapshots shared by later sessions.
            let staticMilestone: Int? =
                (prefixCacheAllowed && snapshotCfg.isPrefixCacheEnabled)
                ? nextUncapturedPinnedPrefixMilestone(cursor: cursor, promptTokens: tokens)
                : nil
            let extraMilestone: Int? = (prefixCacheAllowed && snapshotCfg.isPrefixCacheEnabled)
                ? extraMilestoneSpecs.first {
                    $0.position > cursor && $0.position < tokens.count
                        && !capturedExtraMilestones.contains($0.position)
                }?.position
                : nil
            let pendingPinnedMilestone: Int? =
                [staticMilestone, extraMilestone].compactMap { $0 }.min()
            let blockCheckpointBoundary: Int? =
                (prefixCacheAllowed && snapshotCfg.isPrefixCacheEnabled && cacheScheduleEnabled)
                ? NanoPrefixCachePersistence.nextBlockCheckpointBoundary(
                    after: cursor, limit: tokens.count)
                : nil
            let pendingStop: Int? = [
                pendingPinnedMilestone, blockCheckpointBoundary,
            ].compactMap { $0 }.filter { $0 > cursor }.min()
            var nextStop: Int = {
                if let milestone = pendingStop, cursor < milestone {
                    return milestone
                }
                if snapshotBoundary > cursor && (snapshotBoundary - cursor) >= state.maxChunkTokens * 2 {
                    // Leave the final `<= maxChunkTokens` tail to `advancePrefillChunk` so `inPlaceSnapshotCount`
                    // captures the exact `tokens.count - 1` snapshot with zero extra pass!
                    let tailAligned = snapshotBoundary - (snapshotBoundary % state.maxChunkTokens)
                    if tailAligned > cursor {
                        return min(tokens.count, tailAligned)
                    }
                }
                return tokens.count
            }()
            // Coalesce a 1-token milestone tail into the following token so a prefill pass is
            // never scheduled for a single token when more prompt tokens remain.
            if nextStop - cursor == 1, cursor + 2 <= tokens.count,
                state.maxChunkTokens >= 2
            {
                nextStop = cursor + 2
            }
            if let forced = snapshotCfg.forcedTestPrefillChunkTokens {
                nextStop = min(tokens.count, cursor + forced)
            }
            let spanRemaining = nextStop - cursor

            if useSuperChunkPrefill
                && spanRemaining > state.maxChunkTokens
                && !(snapshotBoundary > cursor && snapshotBoundary < min(nextStop, cursor + NanoSessionState.superPrefillTokens))
            {
                let superCap = (NanoSessionState.superPrefillTokens / state.maxChunkTokens) * state.maxChunkTokens
                let superCount = min(spanRemaining, max(state.maxChunkTokens, superCap))
                let superTokens = Array(tokens[cursor..<(cursor + superCount)])
                try advancePrefillSuperChunk(
                    tokens: superTokens,
                    mediaRows: mediaRows,
                    mediaStartIndex: mediaCursor,
                    allowMTP: mediaTokenCount == 0
                )
                mediaCursor += superTokens.reduce(0) {
                    $0 + ($1 == Mistral5NanoVisionEncoder.imageTokenID ? 1 : 0)
                }
                cursor += superCount
            } else {
                let limitForChunk = min(nextStop, cursor + state.maxChunkTokens)
                let chunkCount = limitForChunk - cursor
                if chunkCount == 1 {
                    if cursor == snapshotBoundary {
                        capturePrefixSnapshot()
                    }
                    var mediaEmbedding: [Float]?
                    if tokens[cursor] == Mistral5NanoVisionEncoder.imageTokenID {
                        mediaEmbedding = try mediaEmbeddingRow(
                            mediaRows, index: mediaCursor, hidden: hidden)
                        mediaCursor += 1
                    }
                    try advanceSingleToken(
                        token: tokens[cursor], mediaEmbedding: mediaEmbedding)
                } else {
                    let snapOffsetInChunk = (snapshotBoundary > cursor && snapshotBoundary < limitForChunk)
                        ? (snapshotBoundary - cursor) : nil
                    let chunk = Array(tokens[cursor..<limitForChunk])
                    try advancePrefillChunk(
                        tokens: chunk,
                        inPlaceSnapshotCount: snapOffsetInChunk,
                        mediaRows: mediaRows,
                        mediaStartIndex: mediaCursor,
                        allowMTP: mediaTokenCount == 0
                    )
                    mediaCursor += chunk.reduce(0) {
                        $0 + ($1 == Mistral5NanoVisionEncoder.imageTokenID ? 1 : 0)
                    }
                }
                cursor = limitForChunk
            }

            if let milestone = pendingPinnedMilestone, cursor == milestone {
                if let extra = extraMilestoneSpecs.first(where: { $0.position == milestone }) {
                    capturedExtraMilestones.insert(milestone)
                    capturePrefixSnapshot(ttlSeconds: extra.ttlSeconds, isPinned: true)
                } else {
                    capturePrefixSnapshot(isPinned: true)
                }
            }
            if prefixCacheAllowed, snapshotCfg.isPrefixCacheEnabled, cacheAvailable, cursor > 0,
                NanoPrefixCachePersistence.isBlockCheckpointTokenCount(cursor)
            {
                capturePrefixSnapshot(allowExtendedSelfContained: true)
            }
            if cursor == tokens.count && snapshotBoundary == tokens.count - 1 {
                // Ensure `chunkCount == 1` (`advanceSingleToken` on the final token) leaves `mtp.nextPosition == tokens.count - 1`
                // and `mtpPendingEagleHiddens` holding `[h_{tokens.count - 1}]` even when `capturePrefixSnapshot()` occurred one
                // token earlier at `snapshotBoundary == tokens.count - 1`!
                if let mtp = mtpDraftEngine,
                    mtp.nextPosition == processedTokens - 1,
                    mtpPendingEagleTokens.isEmpty,
                    mtpPendingEagleHiddens.isEmpty
                {
                    try flushDeferredFinalTailIfNeeded()
                    let primeCB = try makeCommandBuffer()
                    if let pEnc = context.makeDecodeComputeEncoder(primeCB) {
                        encodeWideRead(
                            encoder: pEnc,
                            streamsOffset: 0,
                            readHandles: trunk.topLevel.finalReadLogitAndNorm,
                            output: state.finalHiddenBuf,
                            tokens: 1,
                            eps: Float(Mistral5NanoModelGeometry.rmsNormEps)
                        )
                        pEnc.endEncoding()
                        try commitAndWait(primeCB, label: "nano.prefill.primeMTPTail")
                        let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                        mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
                    }
                }
            }
            if traceLockstep {
                FileHandle.standardError.write(Data(
                    "MISTRAL_LOCKSTEP role=single rank=\(rank) action=prefill cursor=\(chunkStartCursor) n=\(cursor - chunkStartCursor) media=\(mediaTokenCount > 0 ? 1 : 0)\n".utf8))
            }
            onProgress?(cursor - restored)
            if cursor < tokens.count {
                if let ringColl = collectives as? Mistral5NanoRingCollectives {
                    var localCancel: UInt32 = (rank == 0 && shouldCancel?() == true) ? 1 : 0
                    var gatheredCancel = [UInt32](repeating: 0, count: worldSize)
                    try withUnsafeBytes(of: &localCancel) { sendRaw in
                        try gatheredCancel.withUnsafeMutableBytes { recvRaw in
                            guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                            try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: 4, layer: 0xFC)
                        }
                    }
                    if gatheredCancel[0] != 0 {
                        if allowPrefixCache && isPrefixCacheEnabled && cursor > 16 {
                            capturePrefixSnapshot()
                        }
                        throw NanoGenerationControlError.cancelled
                    }
                } else if shouldCancel?() == true {
                    throw NanoGenerationControlError.cancelled
                }
            }
        }
        return restored
    }

    internal struct NanoPendingDecodeTail {
        let kind: Kind

        enum Kind {
            case wideWrite(conn: NanoWideConnectionHandles)
            case moeFinish(moeH: NanoMoEFFNHandles, ffnWide: NanoWideConnectionHandles)
            case moeWideAddSharedOnly(ffnWide: NanoWideConnectionHandles)
        }
    }

    private func mediaEmbeddingRow(
        _ mediaRows: [Float]?, index: Int, hidden: Int
    ) throws -> [Float] {
        guard rank == 0 else {
            return [Float](repeating: 0, count: hidden)
        }
        guard let mediaRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "media placeholder without media embeddings on rank 0")
        }
        let start = index * hidden
        guard start >= 0, start + hidden <= mediaRows.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "media embedding index \(index) out of range")
        }
        return Array(mediaRows[start..<(start + hidden)])
    }

    /// Advances one decode token (`100%` GPU-resident across all 40 blocks, cross-block fused CBs + pre-attention MoE overlap).
    public func advanceSingleToken(
        token: Int, mediaEmbedding: [Float]? = nil
    ) throws {
        guard processedTokens < state.contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer("Nano context limit (\(state.contextLimit)) exceeded")
        }
        try flushDeferredFinalTailIfNeeded()
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        if let mtp = mtpDraftEngine, mediaEmbedding == nil {
            if mtpPendingEagleHiddens.count == hidden && mtpPendingEagleTokens.isEmpty {
                mtpPendingEagleTokens.append(token)
                try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
                    guard let hBase = hBuf.baseAddress else { return }
                    _ = try mtp.forwardBatch(tokens: [token], targetHiddensPtr: hBase)
                }
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            }
        }
        let tEmb0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: hidden)
        if let mediaEmbedding {
            guard mediaEmbedding.count == hidden else {
                throw Mistral5NanoMetalError.invalidBuffer("invalid media embedding width")
            }
            mediaEmbedding.withUnsafeBufferPointer { source in
                guard let base = source.baseAddress else { return }
                embPtr.update(from: base, count: hidden)
            }
        } else {
            try embeddings.writeLocalEmbedding(token: token, into: embPtr)
        }
        try allReduceInPlace(buffer: state.embeddingBatchBuf, count: hidden, layer: 0xFF, phase: .attention)
        if profileEnabled {
            stageProfile.embedAndARNs &+= DispatchTime.now().uptimeNanoseconds &- tEmb0
        }

        let position = processedTokens
        var pendingTail: NanoPendingDecodeTail?
        var needWideInit = true
        for index in geometry.blocks.indices {
            pendingTail = try executeDecodeBlock(
                blockIndex: index,
                block: geometry.blocks[index],
                handles: trunk.blocks[index],
                position: position,
                prependWideInit: needWideInit,
                pendingTail: pendingTail
            )
            needWideInit = false
        }
        // Defer Block 39's final tail write directly into `computeLocalLogitsPointer()` (saving 1 CB commit+wait per token!).
        deferredFinalTail = pendingTail
        if profileEnabled {
            stageProfile.tokens += 1
        }
        processedTokens += 1
        processedTokenHistory.append(token)
    }

    internal func flushDeferredFinalTailIfNeeded() throws {
        guard let tail = deferredFinalTail else { return }
        deferredFinalTail = nil
        let t0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        let flushCB = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(flushCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create final decode tail encoder")
        }
        encodePendingDecodeTail(
            tail,
            encoder: enc,
            eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
            maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        )
        enc.endEncoding()
        try commitAndWait(flushCB, label: "nano.decode.tailFlush")
        if profileEnabled {
            stageProfile.tailFlushWallNs &+= DispatchTime.now().uptimeNanoseconds &- t0
            stageProfile.tailFlushGPUNs &+= Self.gpuDurationNs(flushCB)
        }
    }

    public func resetProfile() {
        stageProfile = NanoStageProfile()
        amxSpecRouter?.resetTelemetry()
        mtpAcceptedDraftCount = 0
        mtpProposedDraftCount = 0
        mtpVerifySteps = 0
        mtpDraftEngine?.resetTelemetry()
    }

    public func emitProfileIfEnabled(label: String = "decode") {
        guard profileEnabled, stageProfile.tokens > 0 else { return }
        let n = Double(stageProfile.tokens)
        func ms(_ ns: UInt64) -> Double { Double(ns) / (1_000_000.0 * n) }
        let p = stageProfile
        let gpuTotal = ms(
            p.moePrepGPUNs + p.gdpGPUNs + p.sparseGPUNs + p.denseFFNGPUNs
                + p.moeHitGPUNs + p.moeWave1GPUNs + p.moeWave2GPUNs
                + p.tailFlushGPUNs + p.lmHeadGPUNs
        )
        let wallTotal = ms(
            p.embedAndARNs + p.moePrepWallNs + p.cpuRoutePrepNs + p.gdpWallNs + p.sparseWallNs
                + p.attnARNs + p.denseFFNWallNs + p.denseARNs + p.moeHitWallNs
                + p.moeWave1WallNs + p.moeNVMeWaitNs + p.moeWave2WallNs + p.moeARNs
                + p.tailFlushWallNs + p.lmHeadWallNs + p.sampleARNs
                + p.mtpDraftWallNs + p.verifyWallNs
        )
        let amxDec = amxSpecRouter?.decodeDispatches ?? 0
        let amxPf = amxSpecRouter?.prefillDispatches ?? 0
        let amxBusy = amxSpecRouter?.skippedBusy ?? 0
        let mtpSL = mtpDraftEngine?.shortlistDraftSteps ?? 0
        let mtpFB = mtpDraftEngine?.fullHeadFallbackSteps ?? 0
        let msg = String(
            format:
                "[NANO-PROF rank=%d %@ tok=%d] wall=%.2fms gpu=%.2fms | mtpDraft=%.2f verify=%.2f(nvme %.2f) | embAR=%.2f prep=%.2f(gpu %.2f) route=%.2f gdp=%.2f(gpu %.2f) sparse=%.2f(gpu %.2f) attnAR=%.2f dense=%.2f(gpu %.2f)+AR=%.2f moeHit=%.2f(gpu %.2f, %.1f/tok) wave1=%.2f(gpu %.2f) nvmeWait=%.2f wave2=%.2f(gpu %.2f, %.1f/tok) moeAR=%.2f tail=%.2f lmHead=%.2f(gpu %.2f) sampAR=%.2f | L1=%llu L2=%llu PF=%llu(ready=%llu inflight=%llu sched=%d serv=%d canc=%d) NVMe=%llu AMXSpec=%llu(pf=%llu,busy=%llu) MTP[steps=%llu acc=%llu/%llu sl=%llu fb=%llu]\n",
            rank, label, p.tokens, wallTotal, gpuTotal,
            ms(p.mtpDraftWallNs), ms(p.verifyWallNs), ms(p.verifyNVMeWaitNs),
            ms(p.embedAndARNs),
            ms(p.moePrepWallNs), ms(p.moePrepGPUNs),
            ms(p.cpuRoutePrepNs),
            ms(p.gdpWallNs), ms(p.gdpGPUNs),
            ms(p.sparseWallNs), ms(p.sparseGPUNs),
            ms(p.attnARNs),
            ms(p.denseFFNWallNs), ms(p.denseFFNGPUNs), ms(p.denseARNs),
            ms(p.moeHitWallNs), ms(p.moeHitGPUNs), Double(p.moeHitCount) / n,
            ms(p.moeWave1WallNs), ms(p.moeWave1GPUNs),
            ms(p.moeNVMeWaitNs),
            ms(p.moeWave2WallNs), ms(p.moeWave2GPUNs), Double(p.moeMissCount) / n,
            ms(p.moeARNs),
            ms(p.tailFlushWallNs),
            ms(p.lmHeadWallNs), ms(p.lmHeadGPUNs),
            ms(p.sampleARNs),
            experts.l1HitCount, experts.l2HitCount, experts.prefetchHitCount,
            experts.prefetchReadyBeforeWaitCount, experts.prefetchClaimedInFlightCount,
            experts.prefetchPool.scheduledCount, experts.prefetchPool.servedCount,
            experts.prefetchPool.cancelledCount,
            experts.nvmeDemandCount,
            amxDec, amxPf, amxBusy,
            mtpVerifySteps, mtpAcceptedDraftCount, mtpProposedDraftCount, mtpSL, mtpFB
        )
        FileHandle.standardError.write(Data(msg.utf8))
    }

    @inline(__always)
    private static func gpuDurationNs(_ cb: MTLCommandBuffer) -> UInt64 {
        let s = cb.gpuStartTime
        let e = cb.gpuEndTime
        guard e > s, s > 0 else { return 0 }
        return UInt64((e - s) * 1_000_000_000.0)
    }

    internal func debugExecuteSingleDecodeBlockForTest(blockIndex: Int, position: Int) throws {
        let tail = try executeDecodeBlock(
            blockIndex: blockIndex,
            block: geometry.blocks[blockIndex],
            handles: trunk.blocks[blockIndex],
            position: position,
            prependWideInit: false,
            pendingTail: nil
        )
        if let tail {
            let flushCB = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(flushCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create debug decode tail encoder")
            }
            encodePendingDecodeTail(
                tail,
                encoder: enc,
                eps: Float(Mistral5NanoModelGeometry.rmsNormEps),
                maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
            )
            enc.endEncoding()
            try commitAndWait(flushCB, label: "nano.decode.debugTail")
        }
    }

    private func encodePendingDecodeTail(
        _ tail: NanoPendingDecodeTail,
        encoder: MTLComputeCommandEncoder,
        eps: Float,
        maxForget: Float
    ) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        switch tail.kind {
        case .wideWrite(let conn):
            encodeWideWrite(
                encoder: encoder,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: conn,
                tokens: 1,
                maxForget: maxForget
            )
        case .moeFinish(let moeH, let ffnWide):
            var dim768: UInt32 = 768
            var tok1: UInt32 = 1
            var epsVal = eps
            encoder.setComputePipelineState(pipelines.rmsNormBatchPSO)
            encoder.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
            encoder.setBuffer(trunk.buffer, offset: moeH.latentNorm.offset, index: 1)
            encoder.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
            encoder.setBytes(&dim768, length: 4, index: 3)
            encoder.setBytes(&tok1, length: 4, index: 4)
            encoder.setBytes(&epsVal, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            dispatchNanoBF16GEMV(
                encoder: encoder,
                weightsOffset: moeH.up.offset,
                x: state.moeLatentNormedBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 768
            )
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: encoder,
                dst: state.blockUpdateBuf,
                src: state.moeCombinedReduceBuf,
                srcOffset: 768 * 4,
                count: hidden
            )
            encodeWideWrite(
                encoder: encoder,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: ffnWide,
                tokens: 1,
                maxForget: maxForget
            )
        case .moeWideAddSharedOnly(let ffnWide):
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: encoder,
                dst: state.blockUpdateBuf,
                src: state.moeCombinedReduceBuf,
                srcOffset: 768 * 4,
                count: hidden
            )
            encodeWideWrite(
                encoder: encoder,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: ffnWide,
                tokens: 1,
                maxForget: maxForget
            )
        }
    }

    /// Computes rank-local LM-head logits (`65,536` FP32 values) from slot `0` of `state.wideStreamsBuf`
    /// inside `state.localLogitsBuf` in a single command buffer.
    public func computeLocalLogitsPointer(tokenSlot: Int = 0) throws -> UnsafePointer<Float> {
        if tokenSlot != 0 {
            try flushDeferredFinalTailIfNeeded()
        }
        let t0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let wideBytesPerToken = 3 * hidden * 2
        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create final readout encoder")
        }
        var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
        if tokenSlot == 0, let tail = deferredFinalTail {
            deferredFinalTail = nil
            encodePendingDecodeTail(
                tail,
                encoder: enc,
                eps: epsVal,
                maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
            )
        }
        var tokensVal: UInt32 = 1
        enc.setComputePipelineState(pipelines.wideReadNormF32PSO)
        enc.setBuffer(state.wideStreamsBuf, offset: tokenSlot * wideBytesPerToken, index: 0)
        enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalReadLogit.offset, index: 1)
        enc.setBuffer(trunk.buffer, offset: trunk.topLevel.finalNorm.offset, index: 2)
        enc.setBuffer(state.finalHiddenBuf, offset: 0, index: 3)
        enc.setBytes(&tokensVal, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: trunk.topLevel.lmHead.offset,
            x: state.finalHiddenBuf,
            xOffset: 0,
            y: state.localLogitsBuf,
            yOffset: 0,
            rows: trunk.topLevel.lmHeadLocalRows,
            cols: hidden
        )
        enc.endEncoding()
        try commitAndWait(cb, label: "nano.final.lmhead")
        if profileEnabled && stageProfile.tokens > 0 {
            stageProfile.lmHeadWallNs &+= DispatchTime.now().uptimeNanoseconds &- t0
            stageProfile.lmHeadGPUNs &+= Self.gpuDurationNs(cb)
        }
        if tokenSlot == 0,
            let mtp = mtpDraftEngine,
            mtp.nextPosition == max(0, processedTokens - 1),
            mtpPendingEagleTokens.isEmpty,
            mtpPendingEagleHiddens.isEmpty
        {
            let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
            mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
        }
        return UnsafePointer(
            state.localLogitsBuf.contents().bindMemory(
                to: Float.self, capacity: trunk.topLevel.lmHeadLocalRows))
    }

    /// Arm or clear token-level grammar masking for the next request. Rank 0
    /// owns the grammar source; worker ranks only set `active` and receive the
    /// same per-token bitmask from rank 0 before sampling.
    public func beginTokenMasking(
        active: Bool, source: (any DistributedTokenMaskSource)? = nil
    ) {
        tokenMaskActive = active
        tokenMaskSource = active ? source : nil
    }

    private func nextTokenMaskWords() throws -> [UInt32] {
        guard tokenMaskActive else { return [] }
        guard let ringColl = collectives as? Mistral5NanoRingCollectives else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "token masking requires ring collectives")
        }
        let vocabularySize = trunk.topLevel.lmHeadLocalRows * worldSize
        let wordCount = (vocabularySize + 31) / 32
        let maskBytes = wordCount * MemoryLayout<UInt32>.stride
        if tokenMaskLocalBuf.count != maskBytes {
            tokenMaskLocalBuf = [UInt8](repeating: 0, count: maskBytes)
            tokenMaskRecvBuf = []
            tokenMaskWords = [UInt32](repeating: 0, count: wordCount)
        }
        tokenMaskLocalBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, maskBytes)
            guard rank == 0, let source = tokenMaskSource else { return }
            let words = source.nextTokenMask()
            guard words.count == wordCount else { return }
            words.withUnsafeBufferPointer { src in
                if let srcBase = src.baseAddress {
                    memcpy(base, srcBase, maskBytes)
                }
            }
        }
        try tokenMaskLocalBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            try ringColl.broadcastRaw(buffer: base, byteCount: maskBytes, layer: 0xFB)
        }
        tokenMaskLocalBuf.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            tokenMaskWords.withUnsafeMutableBytes { dst in
                if let dstBase = dst.baseAddress {
                    memcpy(dstBase, base, maskBytes)
                }
            }
        }
        return tokenMaskWords
    }

    public func sampleNextToken(
        sampling: Mistral5NanoServeSampling,
        tokenSlot: Int = 0,
        cancelRequested: Bool = false
    ) throws -> Int {
        let localPtr = try computeLocalLogitsPointer(tokenSlot: tokenSlot)
        let tS0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        defer {
            if profileEnabled && stageProfile.tokens > 0 {
                stageProfile.sampleARNs &+= DispatchTime.now().uptimeNanoseconds &- tS0
            }
        }
        lastTokenLogprob = nil
        lastTopLogprobs = []
        let localCount = trunk.topLevel.lmHeadLocalRows
        let localCancel = (rank == 0 && cancelRequested)
        let needsMask = tokenMaskActive
        let captureLogprobs = sampling.captureLogprobs
        if !needsMask && !captureLogprobs {
            if sampling.temperature == 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
                return try Self.fastRingArgmax(
                    localPtr: localPtr,
                    localCount: localCount,
                    ringColl: ringColl,
                    cancelRequested: localCancel
                )
            }
            if sampling.temperature > 0,
                sampling.topK == nil,
                sampling.topP == 1,
                sampling.minP > 0,
                let ringColl = collectives as? Mistral5NanoRingCollectives,
                let token = try fastRingMinPSample(
                    localPtr: localPtr,
                    localCount: localCount,
                    sampling: sampling,
                    ringColl: ringColl,
                    cancelRequested: localCancel
                )
            {
                return token
            }
        }
        if cancelRequested && !(collectives is Mistral5NanoRingCollectives) {
            throw NanoGenerationControlError.cancelled
        }
        if needsMask && !(collectives is Mistral5NanoRingCollectives) {
            throw Mistral5NanoMetalError.invalidBuffer(
                "token masking requires ring collectives")
        }
        let localSlice = Array(UnsafeBufferPointer(start: localPtr, count: localCount))
        if !needsMask, !captureLogprobs, sampling.temperature == 0 {
            return try collectives.globalArgmax(localLogits: localSlice)
        }
        var logits = try collectives.allGatherLogits(localSlice)
        if needsMask {
            let words = try nextTokenMaskWords()
            Mistral5NanoSampler.applyMask(words, to: &logits)
        }
        let token: Int
        if sampling.temperature == 0 {
            token = try Mistral5NanoSampler.greedy(logits: logits)
        } else {
            token = try Mistral5NanoSampler.sample(
                logits: logits,
                temperature: sampling.temperature,
                topK: sampling.topK,
                topP: sampling.topP,
                minP: sampling.minP,
                seed: sampling.seed
            )
        }
        if needsMask, rank == 0, let source = tokenMaskSource {
            source.acceptToken(token)
        }
        if captureLogprobs, rank == 0,
            let info = Mistral5NanoSampler.logprobs(
                logits: logits, for: token, topK: sampling.topLogprobs)
        {
            lastTokenLogprob = info.logprob
            lastTopLogprobs = info.top
        }
        return token
    }

    internal static let cancelWireBit: UInt32 = 0x8000_0000

    private static func fastRingArgmax(
        localPtr: UnsafePointer<Float>,
        localCount: Int,
        ringColl: Mistral5NanoRingCollectives,
        cancelRequested: Bool = false
    ) throws -> Int {
        var localBestValue = -Float.infinity
        var localBestIndex = 0
        for idx in 0..<localCount {
            let v = localPtr[idx].isNaN ? -Float.infinity : localPtr[idx]
            if v > localBestValue {
                localBestValue = v
                localBestIndex = idx
            }
        }
        let encodedIndex = UInt32(localBestIndex) | (cancelRequested ? cancelWireBit : 0)
        var packet = (localBestValue.bitPattern, encodedIndex)
        var gathered = [(UInt32, UInt32)](repeating: (0, 0), count: ringColl.worldSize)
        try withUnsafeBytes(of: &packet) { sendRaw in
            try gathered.withUnsafeMutableBytes { recvRaw in
                guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: 8, layer: 0xFE)
            }
        }
        if (gathered[0].1 & cancelWireBit) != 0 {
            throw NanoGenerationControlError.cancelled
        }
        var bestValue = -Float.infinity
        var bestGlobal = Int.max
        for r in 0..<ringColl.worldSize {
            let val = Float(bitPattern: gathered[r].0)
            let globalIdx = r * localCount + Int(gathered[r].1 & ~cancelWireBit)
            if val > bestValue || (val == bestValue && globalIdx < bestGlobal) {
                bestValue = val
                bestGlobal = globalIdx
            }
        }
        guard bestValue.isFinite else {
            throw Mistral5NanoMetalError.invalidBuffer("distributed argmax found no finite logits")
        }
        return bestGlobal
    }

    /// Zero-copy `2 KiB` distributed `min_p` sampler (`~500x` smaller ring gather than `1.05 MiB` `allGatherLogits`),
    /// mathematically bit-identical to `Mistral5NanoSampler.sample` (returning `nil` to fall back if any rank
    /// retains `> 255` local candidates).
    private func fastRingMinPSample(
        localPtr: UnsafePointer<Float>,
        localCount: Int,
        sampling: Mistral5NanoServeSampling,
        ringColl: Mistral5NanoRingCollectives,
        cancelRequested: Bool = false
    ) throws -> Int? {
        guard sampling.temperature.isFinite, sampling.minP.isFinite, sampling.minP > 0, sampling.minP <= 1 else {
            return nil
        }
        var localMax = -Float.infinity
        for idx in 0..<localCount {
            let v = localPtr[idx]
            if v.isFinite && v > localMax {
                localMax = v
            }
        }
        let logMinP = log(Double(sampling.minP))
        let localCutoff = localMax.isFinite
            ? (Double(localMax) + Double(sampling.temperature) * logMinP - 1e-4)
            : Double.infinity

        var candCount: UInt32 = 0
        state.minPSendBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            base.storeBytes(of: localMax.bitPattern, toByteOffset: 4, as: UInt32.self)
            if localMax.isFinite {
                let globalBase = rank * localCount
                for idx in 0..<localCount {
                    let v = localPtr[idx]
                    guard v.isFinite, Double(v) >= localCutoff else { continue }
                    if candCount < 255 {
                        let off = 8 + Int(candCount) * 8
                        base.storeBytes(of: Int32(globalBase + idx), toByteOffset: off, as: Int32.self)
                        base.storeBytes(of: v.bitPattern, toByteOffset: off + 4, as: UInt32.self)
                    }
                    candCount += 1
                    if candCount > 255 { break }
                }
            }
            let encodedCount = candCount | (cancelRequested ? Self.cancelWireBit : 0)
            base.storeBytes(of: encodedCount, toByteOffset: 0, as: UInt32.self)
        }

        let recBytes = NanoSessionState.minPRecordBytes
        try state.minPSendBuf.withUnsafeBytes { sendRaw in
            try state.minPRecvBuf.withUnsafeMutableBytes { recvRaw in
                guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: recBytes, layer: 0xFE)
            }
        }

        return try state.minPRecvBuf.withUnsafeBytes { raw -> Int? in
            guard let base = raw.baseAddress else { return nil }
            if (base.loadUnaligned(fromByteOffset: 0, as: UInt32.self) & Self.cancelWireBit) != 0 {
                throw NanoGenerationControlError.cancelled
            }
            var globalMax = -Float.infinity
            for r in 0..<worldSize {
                let rOff = r * recBytes
                let rCount = base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit
                if rCount > 255 {
                    return nil // Fall back to full `allGatherLogits`.
                }
                let rMax = Float(bitPattern: base.loadUnaligned(fromByteOffset: rOff + 4, as: UInt32.self))
                if rMax.isFinite && rMax > globalMax {
                    globalMax = rMax
                }
            }
            guard globalMax.isFinite else {
                throw Mistral5NanoMetalError.invalidBuffer("sampling found no finite logits")
            }

            let globalCutoff = Double(globalMax) + Double(sampling.temperature) * logMinP - 1e-4
            let threshold = Float(sampling.minP)
            var keptIndices: [Int] = []
            var keptWeights: [Float] = []
            keptIndices.reserveCapacity(128)
            keptWeights.reserveCapacity(128)
            var total: Double = 0

            // Ranks 0..<worldSize each packed their local candidates in strictly ascending global token ID order!
            for r in 0..<worldSize {
                let rOff = r * recBytes
                let rCount = Int(base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit)
                for c in 0..<rCount {
                    let cOff = rOff + 8 + c * 8
                    let globalIdx = Int(base.loadUnaligned(fromByteOffset: cOff, as: Int32.self))
                    let val = Float(bitPattern: base.loadUnaligned(fromByteOffset: cOff + 4, as: UInt32.self))
                    guard val.isFinite, Double(val) >= globalCutoff else { continue }
                    let weight = Float(exp(Double((val - globalMax) / sampling.temperature)))
                    guard weight >= threshold else { continue }
                    keptIndices.append(globalIdx)
                    keptWeights.append(weight)
                    total += Double(weight)
                }
            }
            guard total.isFinite, total > 0 else {
                throw Mistral5NanoMetalError.invalidBuffer("sampling produced an invalid probability total")
            }
            var rng = NanoSplitMix64(seed: sampling.seed)
            var target = rng.nextUnit() * total
            for (pos, idx) in keptIndices.enumerated() {
                target -= Double(keptWeights[pos])
                if target <= 0 { return idx }
            }
            return keptIndices[keptIndices.count - 1]
        }
    }

    // MARK: - Single-Token GPU-Resident Decode Block (with Pre-Attention Shortcut MoE Overlap + SpecRouter + 2-Wave MXFP4)

    private func harvestSpeculativeRouterProbe(
        _ probe: (targetBlockNumber: Int, biases: [Float])?,
        secondProbe: (targetBlockNumber: Int, biases: [Float])? = nil
    ) {
        if let probe {
            let ptr = state.specGateLogitsBuf.contents().bindMemory(
                to: Float.self, capacity: Mistral5NanoModelGeometry.routedExperts)
            let topIDs = Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                logitsPtr: ptr,
                biases: probe.biases,
                count: specRouterScanCount
            )
            // Keep `maxL2StageCount: 0` on the main inference thread so `attnAllReduce` never stalls on `816 KiB`
            // synchronous `memcpy`s; `prepareTopK` copies L2 hits in parallel across P-cores after NVMe DMA starts!
            experts.enqueueLookaheadPrefetch(
                targetBlock: probe.targetBlockNumber,
                predictedIDs: topIDs,
                maxCount: specRouterMaxPrefetch,
                maxL2StageCount: 0
            )
        }
        if let secondProbe {
            let ptr2 = state.specGateLogits2Buf.contents().bindMemory(
                to: Float.self, capacity: Mistral5NanoModelGeometry.routedExperts)
            let topIDs2 = Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                logitsPtr: ptr2,
                biases: secondProbe.biases,
                count: 6
            )
            experts.enqueueLookaheadPrefetch(
                targetBlock: secondProbe.targetBlockNumber,
                predictedIDs: topIDs2,
                maxCount: 2,
                maxInFlightCap: 6
            )
        }
    }

    private func executeDecodeBlock(
        blockIndex: Int,
        block: Mistral5NanoModelGeometry.Block,
        handles: NanoBlockHandles,
        position: Int,
        prependWideInit: Bool,
        pendingTail: NanoPendingDecodeTail?
    ) throws -> NanoPendingDecodeTail? {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)

        func encodeOpeningTransition(
            into enc: MTLComputeCommandEncoder,
            shortcutRead: NanoWideReadHandles?
        ) {
            if prependWideInit {
                encodePrepend(into: enc)
            }
            if prependWideInit || pendingTail == nil {
                encodeWideRead(
                    encoder: enc,
                    streamsOffset: 0,
                    readHandles: handles.attentionWide.read,
                    output: state.mixerNormedBuf,
                    tokens: 1,
                    eps: eps
                )
                if let shortW = shortcutRead {
                    encodeWideRead(
                        encoder: enc,
                        streamsOffset: 0,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: 1,
                        eps: eps
                    )
                }
                return
            }
            guard let tail = pendingTail else { return }
            switch tail.kind {
            case .wideWrite(let conn):
                encodeFusedWideTransition(
                    encoder: enc,
                    writeConn: conn,
                    addShared: false,
                    attnRead: handles.attentionWide.read,
                    shortcutRead: shortcutRead,
                    eps: eps,
                    maxForget: maxForget
                )
            case .moeFinish(let prevMoEH, let prevFFNWide):
                var dim768: UInt32 = 768
                var tok1: UInt32 = 1
                var epsVal = eps
                enc.setComputePipelineState(pipelines.rmsNormBatchPSO)
                enc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
                enc.setBuffer(trunk.buffer, offset: prevMoEH.latentNorm.offset, index: 1)
                enc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
                enc.setBytes(&dim768, length: 4, index: 3)
                enc.setBytes(&tok1, length: 4, index: 4)
                enc.setBytes(&epsVal, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                dispatchNanoBF16GEMV(
                    encoder: enc,
                    weightsOffset: prevMoEH.up.offset,
                    x: state.moeLatentNormedBuf,
                    xOffset: 0,
                    y: state.blockUpdateBuf,
                    yOffset: 0,
                    rows: hidden,
                    cols: 768
                )
                encodeFusedWideTransition(
                    encoder: enc,
                    writeConn: prevFFNWide,
                    addShared: true,
                    attnRead: handles.attentionWide.read,
                    shortcutRead: shortcutRead,
                    eps: eps,
                    maxForget: maxForget
                )
            case .moeWideAddSharedOnly(let prevFFNWide):
                encodeFusedWideTransition(
                    encoder: enc,
                    writeConn: prevFFNWide,
                    addShared: true,
                    attnRead: handles.attentionWide.read,
                    shortcutRead: shortcutRead,
                    eps: eps,
                    maxForget: maxForget
                )
            }
        }

        var preparedMoE: NanoPreparedMoEBatch?
        var preEncodedHitMoE: NanoPreEncodedMoE?
        var preEncodedWave1MoE: NanoPreEncodedMoE?
        var needShardedDownGather = false

        // 1. If this is an MoE block, use back-to-back pipelined dual-commit (`prepCB.commit(); attnCB.commit()`)
        //    so AGX chains `prepCB -> attnCB` in hardware with zero mid-CB `encodeSignalEvent` pipeline drain,
        //    while CPU encodes `attnCB` during `prepCB` execution and runs zero-alloc routing + `prepareTopK`
        //    + pre-encodes `hitCB` during `attnCB` execution!
        switch (handles.ffn, handles.shortcutWide) {
        case (.moe(let moeH), .some(let shortW)):
            let shardRows = moeH.shardedDownRows // 192 when TP4-sharded, 0 when replicated
            let dualCommit = ProcessInfo.processInfo.environment["TTDD_NANO_DUAL_COMMIT"] != "0"
            // `dualCommit` (`prepCB.commit(); attnCB.commit()`) beat mid-CB `encodeRouterReadySignal` (`fusedSingleCB`)
            // by `-2.06 ms/tok` on `min ITL` in paired 4-node A/B (`67.51 ms` vs `69.57 ms`), so keep `fusedSingleCB` opt-in.
            let fusedSingleCB = ProcessInfo.processInfo.environment["TTDD_NANO_FUSED_PREP_ATTN"] == "1"
            let canSingleCBSparse: Bool = {
                guard case .sparse = handles.attention,
                    let kv = state.sparseKVStores[block.block]
                else { return false }
                let topK = qualityProfile.dsaWindowTokens
                return (position + 1) <= topK && (kv.allVisibleCount == position)
            }()

            if (dualCommit || fusedSingleCB) && ({
                if case .gdp = handles.attention { return true }
                return canSingleCBSparse
            }()) {
                let useDualX = (shardRows == 0)
                    && (qualityProfile.q8TrunkScope == .none)
                    && (ProcessInfo.processInfo.environment["TTDD_NANO_DUALX_PROJ"] == "1")
                let useGPURouter = (qualityProfile.decodeActiveExperts == 10 && qualityProfile.routerCumulativeMassCap >= 0.9999)
                    && (ProcessInfo.processInfo.environment["TTDD_NANO_GPU_ROUTER"] == "1")
                let tFused0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                let prepCB = try makeCommandBuffer()
                guard let prepEnc = context.makeDecodeComputeEncoder(prepCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create pipelined MoE prep encoder")
                }
                encodeOpeningTransition(into: prepEnc, shortcutRead: shortW)
                var sparseDualXRows: Int = 0
                if useDualX {
                    let attnRows: Int
                    let attnWOff: Int
                    let attnOutBuf: MTLBuffer
                    switch handles.attention {
                    case .gdp(let gdpH):
                        attnRows = 4_632
                        attnWOff = gdpH.fusedProjection.offset
                        attnOutBuf = state.gdpFusedProjBuf
                    case .sparse(let sparseH):
                        let owns = Mistral5NanoDCP.owns(position: position, rank: rank, worldSize: worldSize)
                        attnRows = owns ? 1_664 : 1_536
                        sparseDualXRows = attnRows
                        attnWOff = sparseH.fusedQKVIndexerKW.offset
                        attnOutBuf = state.sparseFusedProjBuf
                    }
                    var m0U: UInt32 = 1_280
                    var m1U = UInt32(attnRows)
                    var kU = UInt32(hidden)
                    prepEnc.setComputePipelineState(pipelines.gemvBF16DualXPSO)
                    prepEnc.setBuffer(trunk.buffer, offset: moeH.fusedDownGate.offset, index: 0)
                    prepEnc.setBuffer(state.shortcutNormedBuf, offset: 0, index: 1)
                    prepEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 2)
                    prepEnc.setBuffer(trunk.buffer, offset: attnWOff, index: 3)
                    prepEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 4)
                    prepEnc.setBuffer(attnOutBuf, offset: 0, index: 5)
                    prepEnc.setBytes(&m0U, length: 4, index: 6)
                    prepEnc.setBytes(&m1U, length: 4, index: 7)
                    prepEnc.setBytes(&kU, length: 4, index: 8)
                    prepEnc.dispatchThreadgroups(
                        MTLSize(width: 80 + (attnRows + 15) / 16, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                } else if shardRows > 0 {
                    // Only dispatch the 512-row `gate` in `prepCB` (`-60%` smaller than `1,280` rows!), firing
                    // `routerTicket` & NVMe demand DMA ~110 us earlier while `attnCB` computes this rank's 192-row `down_proj` shard!
                    dispatchNanoBF16GEMV(
                        encoder: prepEnc,
                        weightsOffset: moeH.gateOffset,
                        x: state.shortcutNormedBuf,
                        xOffset: 0,
                        y: state.moeDownGateBuf,
                        yOffset: 768 * 4,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden
                    )
                    needShardedDownGather = true
                } else {
                    dispatchNanoBF16GEMV(
                        encoder: prepEnc,
                        weightsOffset: moeH.fusedDownGate.offset,
                        x: state.shortcutNormedBuf,
                        xOffset: 0,
                        y: state.moeDownGateBuf,
                        yOffset: 0,
                        rows: 1_280,
                        cols: hidden
                    )
                }
                if useGPURouter {
                    prepEnc.setComputePipelineState(pipelines.routerTopK1PSO)
                    prepEnc.setBuffer(state.moeDownGateBuf, offset: 768 * 4, index: 0)
                    prepEnc.setBuffer(trunk.buffer, offset: moeH.routerBiasesF32.offset, index: 1)
                    prepEnc.setBuffer(state.moeRouterIDsBuf, offset: 0, index: 2)
                    prepEnc.setBuffer(state.moeRouterWeightsBuf, offset: 0, index: 3)
                    prepEnc.dispatchThreadgroups(
                        MTLSize(width: 1, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                }
                prepEnc.endEncoding()
                let routerTicket = context.encodeRouterReadySignal(into: prepCB)
                if !fusedSingleCB {
                    prepCB.commit()
                }

                // Encode attention into either the SAME `prepCB` (`fusedSingleCB`, saving 28 CB commits/token)
                // or a chained `attnCB` (`dualCommit`):
                let attnCB = fusedSingleCB ? prepCB : (try makeCommandBuffer())
                var needSparseOwnedAppend = false
                switch handles.attention {
                case .gdp(let gdpH):
                    guard
                        let qConv = state.gdpQConvStates[block.block],
                        let kConv = state.gdpKConvStates[block.block],
                        let vConv = state.gdpVConvStates[block.block],
                        let recState = state.gdpRecurrentStates[block.block],
                        let gdpEnc = context.makeDecodeComputeEncoder(attnCB)
                    else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create pipelined GDP encoder")
                    }
                    if !useDualX {
                        dispatchNanoBF16GEMV(
                            encoder: gdpEnc,
                            weightsOffset: gdpH.fusedProjection.offset,
                            x: state.mixerNormedBuf,
                            xOffset: 0,
                            y: state.gdpFusedProjBuf,
                            yOffset: 0,
                            rows: 4_632,
                            cols: hidden
                        )
                    }
                    if shardRows > 0 {
                        dispatchNanoBF16GEMV(
                            encoder: gdpEnc,
                            weightsOffset: moeH.downOffset,
                            x: state.shortcutNormedBuf,
                            xOffset: 0,
                            y: state.moeDownShardBuf,
                            yOffset: 0,
                            rows: shardRows,
                            cols: hidden
                        )
                    }
                    encodeGDPSequenceStep(
                        encoder: gdpEnc,
                        handles: gdpH,
                        fusedBuffer: state.gdpFusedProjBuf,
                        fusedBaseOffset: 0,
                        qConvState: qConv,
                        kConvState: kConv,
                        vConvState: vConv,
                        recurrentState: recState,
                        normedOutBuffer: state.gdpNormedBatchBuf,
                        normedOutOffset: 0
                    )
                    dispatchNanoBF16GEMV(
                        encoder: gdpEnc,
                        weightsOffset: gdpH.wo.offset,
                        x: state.gdpNormedBatchBuf,
                        xOffset: 0,
                        y: state.blockUpdateBuf,
                        yOffset: 0,
                        rows: hidden,
                        cols: 384
                    )
                    gdpEnc.endEncoding()

                case .sparse(let sparseH):
                    needSparseOwnedAppend = try encodeSingleCBShortContextSparse(
                        into: attnCB,
                        blockIndex: block.block,
                        handles: sparseH,
                        position: position,
                        skipProjection: useDualX && sparseDualXRows > 0,
                        shardedDownWeightOffset: shardRows > 0 ? moeH.downOffset : nil,
                        shardedDownRows: shardRows
                    )
                }
                let attnEndTicket = context.commitAsyncWithTicket(attnCB)

                // Wait for `prepCB` (`routerTicket`) without `waitUntilCompleted()`:
                context.waitRouterTicket(
                    routerTicket,
                    fallbackCommandBuffer: prepCB,
                    isMidMegaCB: fusedSingleCB
                )
                let tRoute0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                if profileEnabled {
                    stageProfile.moePrepWallNs &+= tRoute0 &- tFused0
                    if !fusedSingleCB {
                        prepCB.waitUntilCompleted()
                        stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(prepCB)
                    }
                }
                let routing: Mistral5NanoRouterResult
                if useGPURouter {
                    let idPtr = state.moeRouterIDsBuf.contents().bindMemory(to: Int32.self, capacity: 10)
                    let wtPtr = state.moeRouterWeightsBuf.contents().bindMemory(to: Float.self, capacity: 10)
                    var ids = [Int](repeating: 0, count: 10)
                    var wts = [Float](repeating: 0, count: 10)
                    for k in 0..<10 {
                        ids[k] = Int(idPtr[k])
                        wts[k] = wtPtr[k]
                    }
                    routing = Mistral5NanoRouterResult(expertIDs: ids, weights: wts)
                } else {
                    let gatePtr = state.moeDownGateBuf.contents()
                        .advanced(by: 768 * 4)
                        .bindMemory(to: Float.self, capacity: 512)
                    routing = try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: gatePtr,
                        biases: moeH.routerBiasesCPU,
                        topKLimit: qualityProfile.decodeActiveExperts,
                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                    )
                }
                if let traceRec = v2TraceRecorder {
                    traceRec.recordSingleToken(
                        blockIndex: block.block,
                        routing: routing,
                        shortcutFloat32Ptr: UnsafePointer(
                            state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                        )
                    )
                }
                let batch = try experts.prepareTopK(
                    block: block.block,
                    routing: routing,
                    issueTemporalPrefetch: !useSpecRouterLookahead
                )
                preparedMoE = batch

                // While `attnCB` is still running on GPU, pre-encode `hitCB` when already 100% resident.
                // When in-flight (`claimedPoolSlots` or `demandHandle`), defer encoding until right after
                // `attnAllReduce` (~550 us later!) so batches whose SSD DMA completed during `attnCB` + `attnAllReduce`
                // promote dynamically to a SINGLE fused `hitCB` instead of paying 2 command buffers (`sharedCB` + `routedCB`)!
                if let ffnWide = handles.ffnWide {
                    let wantSplitShardUp = (moeH.shardedUpRows > 0)
                        && (collectives is Mistral5NanoRingCollectives)
                        && (ProcessInfo.processInfo.environment["TTDD_NANO_OVERLAP_SHARD_UP"] != "0")
                    if batch.demandHandle == nil && batch.claimedPoolSlots.isEmpty {
                        preEncodedHitMoE = try makePreEncodedHitMoECB(
                            blockIndex: blockIndex,
                            attnWide: handles.attentionWide,
                            ffnWide: ffnWide,
                            moeH: moeH,
                            moeBatch: batch,
                            eps: eps,
                            maxForget: maxForget,
                            includeRoutedMXFP4: wantSplitShardUp ? false : nil
                        )
                    } else if ProcessInfo.processInfo.environment["TTDD_NANO_DYN_PROMOTE"] == "0" {
                        preEncodedWave1MoE = try makePreEncodedWave1MoECB(
                            blockIndex: blockIndex,
                            attnWide: handles.attentionWide,
                            ffnWide: ffnWide,
                            moeH: moeH,
                            moeBatch: batch,
                            eps: eps,
                            maxForget: maxForget
                        )
                    }
                }

                let tWaitEnd0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                if profileEnabled {
                    stageProfile.cpuRoutePrepNs &+= tWaitEnd0 &- tRoute0
                }
                guard context.waitCompletionTicketFast(attnEndTicket, fallbackCommandBuffer: attnCB) else {
                    throw Mistral5NanoMetalError.commandFailed(
                        attnCB.error?.localizedDescription ?? "nano.decode.attnDual.\(block.block)"
                    )
                }
                if case .sparse = handles.attention, let kvStore = state.sparseKVStores[block.block] {
                    kvStore.applyReplicatedCompressionRoundTripIfNeeded(at: position)
                    if needSparseOwnedAppend {
                        let kvPtr = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: 512)
                        try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                    }
                }
                if profileEnabled {
                    attnCB.waitUntilCompleted()
                    let dur = DispatchTime.now().uptimeNanoseconds &- tWaitEnd0
                    switch handles.attention {
                    case .gdp:
                        stageProfile.gdpWallNs &+= dur
                        stageProfile.gdpGPUNs &+= Self.gpuDurationNs(attnCB)
                    case .sparse:
                        stageProfile.sparseWallNs &+= dur
                        stageProfile.sparseGPUNs &+= Self.gpuDurationNs(attnCB)
                    }
                }
            } else {
                // `>2,048` long-context MoE block (`canSingleCBSparse == false`):
                // Fuse `encodeOpeningTransition` + `moePrep` (`down_proj` + `gate` + optional `routerTopK1PSO`)
                // directly into Sparse Stage 1's opening CB (overlapping `prepareTopK` NVMe demand reads with
                // the `20,480 B` `dcpStage` ring gather + DCP attention + `16,448 B` `dcpPartial` ring gather!),
                // saving 8 full `commitAndWait(prepCB)` round-trips per token on `>2K` DCP decode!
                guard case .sparse(let sparseH) = handles.attention else {
                    throw Mistral5NanoMetalError.invalidBuffer("expected sparse attention on >2K fallback")
                }
                let useGPURouter = (qualityProfile.decodeActiveExperts == 10 && qualityProfile.routerCumulativeMassCap >= 0.9999)
                    && (ProcessInfo.processInfo.environment["TTDD_NANO_GPU_ROUTER"] == "1")
                try executeDecodeSparse(
                    blockIndex: block.block,
                    handles: sparseH,
                    position: position,
                    preEncode: { enc in
                        encodeOpeningTransition(into: enc, shortcutRead: shortW)
                        if shardRows > 0 {
                            self.dispatchNanoBF16GEMV(
                                encoder: enc,
                                weightsOffset: moeH.downOffset,
                                x: self.state.shortcutNormedBuf,
                                xOffset: 0,
                                y: self.state.moeDownShardBuf,
                                yOffset: 0,
                                rows: shardRows,
                                cols: hidden
                            )
                            self.dispatchNanoBF16GEMV(
                                encoder: enc,
                                weightsOffset: moeH.gateOffset,
                                x: self.state.shortcutNormedBuf,
                                xOffset: 0,
                                y: self.state.moeDownGateBuf,
                                yOffset: 768 * 4,
                                rows: Mistral5NanoModelGeometry.routedExperts,
                                cols: hidden
                            )
                            needShardedDownGather = true
                        } else {
                            self.dispatchNanoBF16GEMV(
                                encoder: enc,
                                weightsOffset: moeH.fusedDownGate.offset,
                                x: self.state.shortcutNormedBuf,
                                xOffset: 0,
                                y: self.state.moeDownGateBuf,
                                yOffset: 0,
                                rows: 1_280,
                                cols: hidden
                            )
                        }
                        if useGPURouter {
                            enc.setComputePipelineState(self.pipelines.routerTopK1PSO)
                            enc.setBuffer(self.state.moeDownGateBuf, offset: 768 * 4, index: 0)
                            enc.setBuffer(self.trunk.buffer, offset: moeH.routerBiasesF32.offset, index: 1)
                            enc.setBuffer(self.state.moeRouterIDsBuf, offset: 0, index: 2)
                            enc.setBuffer(self.state.moeRouterWeightsBuf, offset: 0, index: 3)
                            enc.dispatchThreadgroups(
                                MTLSize(width: 1, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                        }
                    },
                    afterStage1Commit: {
                        let tRoute0 = self.profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                        let routing: Mistral5NanoRouterResult
                        if useGPURouter {
                            let idPtr = self.state.moeRouterIDsBuf.contents().bindMemory(to: Int32.self, capacity: 10)
                            let wtPtr = self.state.moeRouterWeightsBuf.contents().bindMemory(to: Float.self, capacity: 10)
                            var ids = [Int](repeating: 0, count: 10)
                            var wts = [Float](repeating: 0, count: 10)
                            for k in 0..<10 {
                                ids[k] = Int(idPtr[k])
                                wts[k] = wtPtr[k]
                            }
                            routing = Mistral5NanoRouterResult(expertIDs: ids, weights: wts)
                        } else {
                            let gatePtr = self.state.moeDownGateBuf.contents()
                                .advanced(by: 768 * 4)
                                .bindMemory(to: Float.self, capacity: 512)
                            routing = try Mistral5NanoRouterCPU.routeFromPointer(
                                logitsPtr: gatePtr,
                                biases: moeH.routerBiasesCPU,
                                topKLimit: self.qualityProfile.decodeActiveExperts,
                                cumulativeMassCap: self.qualityProfile.routerCumulativeMassCap
                            )
                        }
                        if let traceRec = self.v2TraceRecorder {
                            traceRec.recordSingleToken(
                                blockIndex: block.block,
                                routing: routing,
                                shortcutFloat32Ptr: UnsafePointer(
                                    self.state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                                )
                            )
                        }
                        preparedMoE = try self.experts.prepareTopK(
                            block: block.block,
                            routing: routing,
                            issueTemporalPrefetch: !self.useSpecRouterLookahead
                        )
                        if self.profileEnabled {
                            self.stageProfile.cpuRoutePrepNs &+= DispatchTime.now().uptimeNanoseconds &- tRoute0
                        }
                    }
                )
            }

        default:
            // Non-MoE block: fuse previous block's tail + attention wideRead directly into the GDP/Sparse CB!
            switch handles.attention {
            case .gdp(let gdpH):
                try executeDecodeGDP(blockIndex: block.block, handles: gdpH) { enc in
                    encodeOpeningTransition(into: enc, shortcutRead: nil)
                }
            case .sparse(let sparseH):
                try executeDecodeSparse(blockIndex: block.block, handles: sparseH, position: position) { enc in
                    encodeOpeningTransition(into: enc, shortcutRead: nil)
                }
            }
        }

        // 3. Before blocking on `attnAllReduce` (where M2 GPU would otherwise sit 100% idle for ~170 us!),
        //    launch `SpecRouter(nextMoE)` on `context.specCommandQueue` reading `state.wideStreamsBuf` (which
        //    `attnCB` never modifies and `hitCB`/`sharedCB` hasn't been committed yet!), eliminating BOTH the
        //    `84 MiB/tok` `nextMoE.gate` GEMV AND the mid-CB `encodeHitMoEReadySignal` split from `hitCB`/`sharedCB`!
        var asyncSpecCB: MTLCommandBuffer?
        var asyncSpecTicket: UInt64 = 0
        var asyncSpecProbe: (targetBlockNumber: Int, biases: [Float])?
        let asyncSpecProbe2: (targetBlockNumber: Int, biases: [Float])? = nil
        if useSpecRouterLookahead && useSpecDuringAttnAR,
            handles.ffn != nil,
            (blockIndex == 2 || ({ if case .moe = handles.ffn { return true }; return false }())),
            let nextIdx = nextMoEBlockIndex[blockIndex == 2 ? 3 : blockIndex],
            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
            let nextShortW = trunk.blocks[nextIdx].shortcutWide
        {
            // Paired 4-node A/B (`task-24464` & `task-24483`) showed `42 us` GPU `specCommandQueue` for `L+1`
            // (with CPU `amxSpecRouter` dedicated to `L+2` + prefill/MTP cross-block lookahead!) beats CPU-only `L+1`
            // by `-2.0 ms/tok` GPU + `-2.8 ms/tok` wall (`39.15 ms` vs `41.08 ms` GPU). Keep `AMX_L1_ONLY` opt-in.
            let forceAMXPrimary = ProcessInfo.processInfo.environment["TTDD_NANO_AMX_L1_ONLY"] == "1"
            if forceAMXPrimary, let amxSpecRouter {
                let primarySpec = NanoAMXSpeculativeRouter.ProbeSpec(
                    targetBlockNumber: geometry.blocks[nextIdx].block,
                    readLogitOffset: nextShortW.readLogit.offset,
                    normWeightOffset: nextShortW.normWeight.offset,
                    gateWeightOffset: nextMoEH.gateOffset,
                    biases: nextMoEH.routerBiasesCPU,
                    scanCount: specRouterScanCount,
                    maxPrefetch: experts.adaptivePrefetchBudget(
                        forBlock: geometry.blocks[nextIdx].block, base: specRouterMaxPrefetch)
                )
                var secondarySpec: NanoAMXSpeculativeRouter.ProbeSpec?
                if useSpecL2Lookahead,
                    let secIdx = secondMoEBlockIndex[blockIndex == 2 ? 3 : blockIndex],
                    case .moe(let secMoEH) = trunk.blocks[secIdx].ffn,
                    let secShortW = trunk.blocks[secIdx].shortcutWide
                {
                    secondarySpec = NanoAMXSpeculativeRouter.ProbeSpec(
                        targetBlockNumber: geometry.blocks[secIdx].block,
                        readLogitOffset: secShortW.readLogit.offset,
                        normWeightOffset: secShortW.normWeight.offset,
                        gateWeightOffset: secMoEH.gateOffset,
                        biases: secMoEH.routerBiasesCPU,
                        scanCount: 12,
                        maxPrefetch: experts.adaptivePrefetchBudget(
                            forBlock: geometry.blocks[secIdx].block, base: 3),
                        maxInFlightCap: 10
                    )
                }
                amxSpecRouter.submitDecodeLookahead(
                    wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                    primary: primarySpec,
                    secondary: secondarySpec
                )
            } else {
                // 1. Dispatch `L+2` onto CPU `amxSpecRouter` (`affinityTag: 4`, 2.4 ms ahead of `L+2`, 0 GPU cost!):
                if useSpecL2Lookahead,
                    let amxSpecRouter,
                    let secIdx = secondMoEBlockIndex[blockIndex == 2 ? 3 : blockIndex],
                    case .moe(let secMoEH) = trunk.blocks[secIdx].ffn,
                    let secShortW = trunk.blocks[secIdx].shortcutWide
                {
                    amxSpecRouter.submitDecodeLookahead(
                        wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                        primary: NanoAMXSpeculativeRouter.ProbeSpec(
                            targetBlockNumber: geometry.blocks[secIdx].block,
                            readLogitOffset: secShortW.readLogit.offset,
                            normWeightOffset: secShortW.normWeight.offset,
                            gateWeightOffset: secMoEH.gateOffset,
                            biases: secMoEH.routerBiasesCPU,
                            scanCount: 12,
                            maxPrefetch: experts.adaptivePrefetchBudget(
                                forBlock: geometry.blocks[secIdx].block, base: 3),
                            maxInFlightCap: 10
                        )
                    )
                }
                // 2. Dispatch `L+1` onto GPU `specCommandQueue` (`42 us` hidden inside `attnAllReduce`!):
                let specCB = useUnretainedCB
                    ? context.specCommandQueue.makeCommandBufferWithUnretainedReferences()
                    : context.specCommandQueue.makeCommandBuffer()
                if let specCB, let sEnc = context.makeDecodeComputeEncoder(specCB) {
                    encodeWideRead(
                        encoder: sEnc,
                        streamsOffset: 0,
                        readHandles: nextShortW,
                        output: state.specShortcutNormedBuf,
                        tokens: 1,
                        eps: eps
                    )
                    dispatchNanoBF16GEMV(
                        encoder: sEnc,
                        weightsOffset: nextMoEH.gateOffset,
                        x: state.specShortcutNormedBuf,
                        xOffset: 0,
                        y: state.specGateLogitsBuf,
                        yOffset: 0,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden
                    )
                    sEnc.endEncoding()
                    asyncSpecTicket = context.commitAsyncWithTicket(specCB, onSeparateSpecQueue: true)
                    asyncSpecCB = specCB
                    asyncSpecProbe = (geometry.blocks[nextIdx].block, nextMoEH.routerBiasesCPU)
                }
            }
        }

        // Attention Ring All-Reduce (in-place on `state.blockUpdateBuf`, zero `[Float]` copy),
        // piggybacking exact FP32 `allGather` of this rank's 192-row `down_proj` shard in the SAME L2 frame!
        let tAttnAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        if needShardedDownGather,
            case .moe(let moeH) = handles.ffn,
            moeH.shardedDownRows > 0,
            let ringColl = collectives as? Mistral5NanoRingCollectives
        {
            let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: hidden)
            let shardPtr = UnsafePointer(
                state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: moeH.shardedDownRows))
            let downDstPtr = state.moeDownGateBuf.contents().bindMemory(
                to: Float.self, capacity: worldSize * moeH.shardedDownRows)
            try ringColl.allReduceAndGatherInPlace(
                reducePointer: reducePtr,
                reduceCount: hidden,
                localShardPointer: shardPtr,
                shardCount: moeH.shardedDownRows,
                gatheredOutPointer: downDstPtr,
                layer: block.block,
                phase: .attention
            )
        } else {
            try allReduceInPlace(buffer: state.blockUpdateBuf, count: hidden, layer: block.block, phase: .attention)
        }
        // Ensure `asyncSpecCB` finished reading `state.wideStreamsBuf` before `denseCB`/`hitCB`/`sharedCB` mutates `wideStreamsBuf`,
        // and immediately launch next-block NVMe prefetch BEFORE `hitCB`/`sharedCB` even starts!
        if let specCB = asyncSpecCB {
            guard context.waitCompletionTicketFast(asyncSpecTicket, fallbackCommandBuffer: specCB) else {
                throw Mistral5NanoMetalError.commandFailed(
                    specCB.error?.localizedDescription ?? "nano.decode.asyncSpec.\(block.block)"
                )
            }
            harvestSpeculativeRouterProbe(asyncSpecProbe, secondProbe: asyncSpecProbe2)
        }
        if profileEnabled {
            stageProfile.attnARNs &+= DispatchTime.now().uptimeNanoseconds &- tAttnAR0
        }

        // 4. Defer no-FFN write into the next block's opening CB; otherwise run FFN and defer its tail write!
        guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
            return NanoPendingDecodeTail(kind: .wideWrite(conn: handles.attentionWide))
        }

        switch ffnHandles {
        case .dense(let denseH):
            let tDense0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
            let denseCB = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(denseCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create dense FFN encoder")
            }
            let nextShort: NanoWideReadHandles?
            let probeResult: (targetBlockNumber: Int, biases: [Float])?
            if blockIndex == 2, useSpecRouterLookahead && !useSpecDuringAttnAR, let nextIdx = nextMoEBlockIndex[3],
                case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                let ns = trunk.blocks[nextIdx].shortcutWide
            {
                nextShort = ns
                probeResult = (geometry.blocks[nextIdx].block, nextMoEH.routerBiasesCPU)
            } else {
                nextShort = nil
                probeResult = nil
            }
            encodeFusedWideTransition(
                encoder: enc,
                writeConn: handles.attentionWide,
                addShared: false,
                attnRead: ffnWide.read,
                attnOutBuf: state.ffnNormedBuf,
                shortcutRead: nextShort,
                shortcutOutBuf: state.specShortcutNormedBuf,
                eps: eps,
                maxForget: maxForget
            )
            let specProbe: (targetBlockNumber: Int, biases: [Float])?
            if let pr = probeResult, let nextIdx = nextMoEBlockIndex[3],
                case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn
            {
                dispatchNanoBF16GEMV(
                    encoder: enc,
                    weightsOffset: nextMoEH.gateOffset,
                    x: state.specShortcutNormedBuf,
                    xOffset: 0,
                    y: state.specGateLogitsBuf,
                    yOffset: 0,
                    rows: Mistral5NanoModelGeometry.routedExperts,
                    cols: hidden
                )
                specProbe = pr
            } else {
                specProbe = nil
            }
            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: denseH.w1.offset,
                x: state.ffnNormedBuf,
                xOffset: 0,
                y: state.ffnMidBuf,
                yOffset: 0,
                rows: denseH.localIntermediateSize,
                cols: hidden
            )
            encodeClampedReLU2(
                encoder: enc,
                input: state.ffnMidBuf,
                output: state.ffnActBuf,
                count: denseH.localIntermediateSize
            )
            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: denseH.w2.offset,
                x: state.ffnActBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: denseH.localIntermediateSize
            )
            enc.endEncoding()
            try commitAndWait(denseCB, label: "nano.decode.denseFFN.\(block.block)")
            harvestSpeculativeRouterProbe(specProbe)
            let tDenseAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
            if profileEnabled {
                stageProfile.denseFFNWallNs &+= tDenseAR0 &- tDense0
                stageProfile.denseFFNGPUNs &+= Self.gpuDurationNs(denseCB)
            }

            try allReduceInPlace(buffer: state.blockUpdateBuf, count: hidden, layer: block.block, phase: .ffn)
            if profileEnabled {
                stageProfile.denseARNs &+= DispatchTime.now().uptimeNanoseconds &- tDenseAR0
            }
            return NanoPendingDecodeTail(kind: .wideWrite(conn: ffnWide))

        case .moe(let moeH):
            guard let moeBatch = preparedMoE else {
                throw Mistral5NanoMetalError.invalidBuffer("missing preparedMoE for block \(block.block)")
            }
            var isImmediateHit = (moeBatch.demandHandle == nil && moeBatch.claimedPoolSlots.isEmpty)
            if !isImmediateHit,
                ProcessInfo.processInfo.environment["TTDD_NANO_DYN_PROMOTE"] != "0",
                experts.isBatchReadyNonBlocking(moeBatch)
            {
                // SSD DMA finished during `attnCB` + `attnAllReduce`! Finalize handles in 0 us and run ONE fused `hitCB`!
                try experts.waitReady(moeBatch, block: block.block)
                isImmediateHit = true
            }

            if isImmediateHit {
                let tHit0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                let wantSplitShardUp = (moeH.shardedUpRows > 0)
                    && (collectives is Mistral5NanoRingCollectives)
                    && (ProcessInfo.processInfo.environment["TTDD_NANO_OVERLAP_SHARD_UP"] != "0")
                let preHit: NanoPreEncodedMoE
                if let pre = preEncodedHitMoE {
                    preHit = pre
                } else {
                    preHit = try makePreEncodedHitMoECB(
                        blockIndex: blockIndex,
                        attnWide: handles.attentionWide,
                        ffnWide: ffnWide,
                        moeH: moeH,
                        moeBatch: moeBatch,
                        eps: eps,
                        maxForget: maxForget,
                        includeRoutedMXFP4: wantSplitShardUp ? false : nil
                    )
                }
                let hitCB = preHit.cb
                if useOverlapLatentAR && moeH.shardedUpRows == 0 {
                    // Launch `routedOnlyCB` (`MXFP4 W1 + W2`) FIRST and `hitCB` (`specRouter` + `sharedW1/W2`) SECOND:
                    // - If `specTicket` is present on `hitCB`? Even better: `routedOnlyCB` finishes in ~200 us,
                    //   releasing the 768-float routed latent so CPU immediately runs the 768-float `allReduce`
                    //   OVER THE TB4 RING CONCURRENTLY WITH `hitCB` (`specRouter + sharedW1 + sharedW2`) ON THE GPU!
                    let routedOnlyCB = try makePreEncodedRoutedOnlyCB(
                        descriptors: moeBatch.descriptors,
                        includeAllW1: true
                    )
                    let routedTicket = context.commitAsyncWithTicket(routedOnlyCB)
                    let sharedTicket = context.commitAsyncWithTicket(hitCB)
                    guard context.waitCompletionTicketFast(routedTicket, fallbackCommandBuffer: routedOnlyCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            routedOnlyCB.error?.localizedDescription ?? "nano.decode.moeHitRouted.\(block.block)"
                        )
                    }
                    let tLatAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                    if profileEnabled {
                        routedOnlyCB.waitUntilCompleted()
                        stageProfile.moeHitWallNs &+= tLatAR0 &- tHit0
                        stageProfile.moeHitGPUNs &+= Self.gpuDurationNs(routedOnlyCB)
                        stageProfile.moeHitCount += 1
                    }
                    if let st = preHit.specTicket {
                        context.waitHitMoETicket(st, fallbackCommandBuffer: hitCB)
                        harvestSpeculativeRouterProbe(preHit.probe)
                    }
                    // 1. Reduce 768-float routed latent over TB4 ring WHILE `hitCB` (`sharedW1 + sharedW2`) finishes on GPU!
                    try allReduceInPlace(buffer: state.moeCombinedReduceBuf, byteOffset: 0, count: 768, layer: block.block, phase: .ffn)

                    guard context.waitCompletionTicketFast(sharedTicket, fallbackCommandBuffer: hitCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            hitCB.error?.localizedDescription ?? "nano.decode.moeHitShared.\(block.block)"
                        )
                    }
                    if preHit.specTicket == nil {
                        harvestSpeculativeRouterProbe(preHit.probe)
                    }
                    if profileEnabled {
                        hitCB.waitUntilCompleted()
                        stageProfile.moeHitGPUNs &+= Self.gpuDurationNs(hitCB)
                    }
                    // 2. Immediately launch `up_proj` + `latentNorm` OR wait for 3,072-float shared `allReduce`:
                    //    Notice `moe.up` (`3072x768 = 4.72 MiB` BF16!) ONLY depends on the 768-float reduced latent (`moeCombinedReduceBuf[0..<768]`)!
                    //    So we can run `latentNorm + moe.up` ON THE GPU CONCURRENTLY WITH the 3,072-float `shared` ring all-reduce!
                    let upCB = try makeLatentNormAndUpCB(moeH: moeH, eps: eps)
                    let upTicket = context.commitAsyncWithTicket(upCB)
                    try allReduceInPlace(
                        buffer: state.moeCombinedReduceBuf,
                        byteOffset: 768 * 4,
                        count: hidden,
                        layer: block.block,
                        phase: .ffn
                    )
                    guard context.waitCompletionTicketFast(upTicket, fallbackCommandBuffer: upCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            upCB.error?.localizedDescription ?? "nano.decode.moeUpOverlap.\(block.block)"
                        )
                    }
                    if profileEnabled {
                        upCB.waitUntilCompleted()
                        stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tLatAR0
                        stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(upCB)
                    }
                    return NanoPendingDecodeTail(kind: .moeWideAddSharedOnly(ffnWide: ffnWide))
                }

                // overlapped with the 768-float latent ring all-reduce when `moeH.shardedUpRows > 0`!
                if wantSplitShardUp, let ringColl = collectives as? Mistral5NanoRingCollectives {
                    // Split `routedOnlyCB` (`MXFP4 W1 + W2`) FIRST and `hitCB` (`attnWrite + ffnRead + sharedW1 + sharedW2`, already pre-encoded during `attnCB`!) SECOND:
                    let routedOnlyCB = try makePreEncodedRoutedOnlyCB(
                        descriptors: moeBatch.descriptors,
                        includeAllW1: true
                    )
                    let sharedOnlyCB = hitCB
                    let routedTicket = context.commitAsyncWithTicket(routedOnlyCB)
                    let sharedTicket = context.commitAsyncWithTicket(sharedOnlyCB)
                    guard context.waitCompletionTicketFast(routedTicket, fallbackCommandBuffer: routedOnlyCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            routedOnlyCB.error?.localizedDescription ?? "nano.decode.moeHitRoutedShardUp.\(block.block)"
                        )
                    }
                    let tLatAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                    if profileEnabled {
                        routedOnlyCB.waitUntilCompleted()
                        stageProfile.moeHitWallNs &+= tLatAR0 &- tHit0
                        stageProfile.moeHitGPUNs &+= Self.gpuDurationNs(routedOnlyCB)
                        stageProfile.moeHitCount += 1
                    }
                    try allReduceInPlace(buffer: state.moeCombinedReduceBuf, byteOffset: 0, count: 768, layer: block.block, phase: .ffn)
                    let upCB = try makeLatentNormAndUpCB(moeH: moeH, eps: eps)
                    let upTicket = context.commitAsyncWithTicket(upCB)
                    guard context.waitCompletionTicketFast(sharedTicket, fallbackCommandBuffer: sharedOnlyCB),
                        context.waitCompletionTicketFast(upTicket, fallbackCommandBuffer: upCB)
                    else {
                        throw Mistral5NanoMetalError.commandFailed("nano.decode.moeHitSharedOrUp.\(block.block)")
                    }
                    if profileEnabled {
                        sharedOnlyCB.waitUntilCompleted()
                        upCB.waitUntilCompleted()
                        stageProfile.moeHitGPUNs &+= Self.gpuDurationNs(sharedOnlyCB)
                        stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(upCB)
                    }
                    let sharedReducePtr = state.moeCombinedReduceBuf.contents()
                        .advanced(by: 768 * 4)
                        .bindMemory(to: Float.self, capacity: hidden)
                    let upShardPtr = UnsafePointer(
                        state.moeUpShardBuf.contents().bindMemory(to: Float.self, capacity: moeH.shardedUpRows))
                    let upFullOutPtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                    try ringColl.allReduceAndGatherInPlace(
                        reducePointer: sharedReducePtr,
                        reduceCount: hidden,
                        localShardPointer: upShardPtr,
                        shardCount: moeH.shardedUpRows,
                        gatheredOutPointer: upFullOutPtr,
                        compressShardToBF16: false,
                        layer: block.block,
                        phase: .ffn
                    )
                    if profileEnabled {
                        stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tLatAR0
                    }
                    return NanoPendingDecodeTail(kind: .moeWideAddSharedOnly(ffnWide: ffnWide))
                }

                if let st = preHit.specTicket {
                    let hitDoneTicket = context.commitAsyncWithTicket(hitCB)
                    context.waitHitMoETicket(st, fallbackCommandBuffer: hitCB)
                    harvestSpeculativeRouterProbe(preHit.probe)
                    guard context.waitCompletionTicketFast(hitDoneTicket, fallbackCommandBuffer: hitCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            hitCB.error?.localizedDescription ?? "nano.decode.moeHitFused.\(block.block)"
                        )
                    }
                    if profileEnabled {
                        hitCB.waitUntilCompleted()
                    }
                } else {
                    try commitAndWait(hitCB, label: "nano.decode.moeHitFused.\(block.block)")
                    harvestSpeculativeRouterProbe(preHit.probe)
                }
                if profileEnabled {
                    stageProfile.moeHitWallNs &+= DispatchTime.now().uptimeNanoseconds &- tHit0
                    stageProfile.moeHitGPUNs &+= Self.gpuDurationNs(hitCB)
                    stageProfile.moeHitCount += 1
                }
            } else {
                let tW10 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                // Readiness-driven 2-wave async miss path:
                // Wave 1 (`sharedCB` pre-encoded during `attnCB`!): Attention Write + SpecRouter(nextMoE) + Shared Expert + ALL ALREADY-RESIDENT MXFP4 W1 slices!
                let preW1: NanoPreEncodedMoE
                if let existingW1 = preEncodedWave1MoE {
                    preW1 = existingW1
                } else {
                    preW1 = try makePreEncodedWave1MoECB(
                        blockIndex: blockIndex,
                        attnWide: handles.attentionWide,
                        ffnWide: ffnWide,
                        moeH: moeH,
                        moeBatch: moeBatch,
                        eps: eps,
                        maxForget: maxForget
                    )
                }
                let sharedCB = preW1.cb
                let sharedTicket = context.commitAsyncWithTicket(sharedCB)

                // Harvest `specRouter` ~40 us after `sharedCB.commit()` (BEFORE encoding Wave 2 or waiting for `sharedW1/W2 + resident MXFP4 W1`!),
                // launching next-block NVMe DMA ~550 us earlier!
                if let st = preW1.specTicket {
                    context.waitHitMoETicket(st, fallbackCommandBuffer: sharedCB)
                    harvestSpeculativeRouterProbe(preW1.probe)
                }

                // Pre-encode Wave 2 (`routedCB`) WHILE Wave 1 (`sharedCB`) is executing on GPU and NVMe is streaming!
                moeBatch.descriptors.withUnsafeBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
                }
                let pendingCount = moeBatch.pendingW1Descriptors.count
                if pendingCount > 0 {
                    moeBatch.pendingW1Descriptors.withUnsafeBytes { raw in
                        if let base = raw.baseAddress {
                            memcpy(state.moePendingDescriptorsBuf.contents(), base, raw.count)
                        }
                    }
                }
                let routedCB = try makeCommandBuffer()
                guard let rEnc = context.makeDecodeComputeEncoder(routedCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create routed MXFP4 encoder")
                }
                if pendingCount > 0 {
                    dispatchMXFP4W1(
                        encoder: rEnc,
                        descriptorsBuf: state.moePendingDescriptorsBuf,
                        count: pendingCount
                    )
                }
                dispatchMXFP4W2Reduce(
                    encoder: rEnc,
                    descriptorsBuf: state.moeDescriptorsBuf,
                    count: moeBatch.descriptors.count
                )
                rEnc.endEncoding()

                guard context.waitCompletionTicketFast(sharedTicket, fallbackCommandBuffer: sharedCB) else {
                    throw Mistral5NanoMetalError.commandFailed(
                        sharedCB.error?.localizedDescription ?? "nano.decode.sharedWave1.\(block.block)"
                    )
                }
                if preW1.specTicket == nil {
                    harvestSpeculativeRouterProbe(preW1.probe)
                }
                let tNVMe0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                if profileEnabled {
                    sharedCB.waitUntilCompleted()
                    stageProfile.moeWave1WallNs &+= tNVMe0 &- tW10
                    stageProfile.moeWave1GPUNs &+= Self.gpuDurationNs(sharedCB)
                }

                try experts.waitReady(moeBatch, block: block.block)
                let tW20 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                if profileEnabled {
                    stageProfile.moeNVMeWaitNs &+= tW20 &- tNVMe0
                }
                try commitAndWait(routedCB, label: "nano.decode.routed.\(block.block)")
                if profileEnabled {
                    stageProfile.moeWave2WallNs &+= DispatchTime.now().uptimeNanoseconds &- tW20
                    stageProfile.moeWave2GPUNs &+= Self.gpuDurationNs(routedCB)
                    stageProfile.moeMissCount += 1
                }

                if useOverlapLatentAR && moeH.shardedUpRows == 0 {
                    let tMoEAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                    try allReduceInPlace(buffer: state.moeCombinedReduceBuf, byteOffset: 0, count: 768, layer: block.block, phase: .ffn)
                    let upCB = try makeLatentNormAndUpCB(moeH: moeH, eps: eps)
                    let upTicket = context.commitAsyncWithTicket(upCB)
                    try allReduceInPlace(
                        buffer: state.moeCombinedReduceBuf,
                        byteOffset: 768 * 4,
                        count: hidden,
                        layer: block.block,
                        phase: .ffn
                    )
                    guard context.waitCompletionTicketFast(upTicket, fallbackCommandBuffer: upCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            upCB.error?.localizedDescription ?? "nano.decode.moeUpOverlapMiss.\(block.block)"
                        )
                    }
                    if profileEnabled {
                        upCB.waitUntilCompleted()
                        stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tMoEAR0
                        stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(upCB)
                    }
                    return NanoPendingDecodeTail(kind: .moeWideAddSharedOnly(ffnWide: ffnWide))
                }
            }

            // Single combined 3,840-float (768 latent + 3,072 shared) ring all-reduce when `up_proj` is replicated,
            // OR 768-float latent all-reduce -> local 768-row `up_proj` shard (`1.125 MiB` vs `4.50 MiB`!) ->
            // fused 3,072-float shared all-reduce + 768-float `up_proj` allGather inside ONE single 9,216-byte ring exchange!
            if moeH.shardedUpRows > 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
                let tMoEAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                try allReduceInPlace(buffer: state.moeCombinedReduceBuf, byteOffset: 0, count: 768, layer: block.block, phase: .ffn)
                if profileEnabled {
                    stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tMoEAR0
                }
                let upCB = try makeLatentNormAndUpCB(moeH: moeH, eps: eps)
                try commitAndWait(upCB, label: "nano.decode.moeUpShard.\(block.block)")
                if profileEnabled {
                    stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(upCB)
                }
                let tMoEAR1 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                let sharedReducePtr = state.moeCombinedReduceBuf.contents()
                    .advanced(by: 768 * 4)
                    .bindMemory(to: Float.self, capacity: hidden)
                let upShardPtr = UnsafePointer(
                    state.moeUpShardBuf.contents().bindMemory(to: Float.self, capacity: moeH.shardedUpRows))
                let upFullOutPtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: hidden)
                try ringColl.allReduceAndGatherInPlace(
                    reducePointer: sharedReducePtr,
                    reduceCount: hidden,
                    localShardPointer: upShardPtr,
                    shardCount: moeH.shardedUpRows,
                    gatheredOutPointer: upFullOutPtr,
                    compressShardToBF16: false,
                    layer: block.block,
                    phase: .ffn
                )
                if profileEnabled {
                    stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tMoEAR1
                }
                return NanoPendingDecodeTail(kind: .moeWideAddSharedOnly(ffnWide: ffnWide))
            }

            let tMoEAR0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
            try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: 3_840, layer: block.block, phase: .ffn)
            if profileEnabled {
                stageProfile.moeARNs &+= DispatchTime.now().uptimeNanoseconds &- tMoEAR0
            }

            // Defer latent RMSNorm + `up` GEMV + add shared + wide residual write into the NEXT block's opening CB!
            return NanoPendingDecodeTail(kind: .moeFinish(moeH: moeH, ffnWide: ffnWide))
        }
    }

    private func executeDecodeGDP(
        blockIndex: Int,
        handles: NanoGDPHandles,
        preEncode: ((MTLComputeCommandEncoder) -> Void)?
    ) throws {
        let t0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard
            let qConv = state.gdpQConvStates[blockIndex],
            let kConv = state.gdpKConvStates[blockIndex],
            let vConv = state.gdpVConvStates[blockIndex],
            let recState = state.gdpRecurrentStates[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing GDP state for block \(blockIndex)")
        }

        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create GDP decode encoder")
        }
        preEncode?(enc)
        // 1. Fused [wq(768) | wk(2304) | wv(1152) | wo_gate(384) | w_decay(6) | w_beta(18)] = 4,632 local rows!
        let localKeyHeads = Mistral5NanoModelGeometry.gdpQKHeads / Mistral5NanoModelGeometry.ranks // 6
        let localValHeads = Mistral5NanoModelGeometry.gdpVHeads / Mistral5NanoModelGeometry.ranks  // 6
        let hh = Mistral5NanoModelGeometry.gdpHouseholderCount // 3
        let qDim = localKeyHeads * 128        // 768
        let kDim = localKeyHeads * hh * 128   // 2,304
        let vDim = localValHeads * hh * 64    // 1,152
        let outDim = localValHeads * 64       // 384
        let totalRows = qDim + kDim + vDim + outDim + localValHeads + localValHeads * hh // 4,632

        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: handles.fusedProjection.offset,
            x: state.mixerNormedBuf,
            xOffset: 0,
            y: state.gdpFusedProjBuf,
            yOffset: 0,
            rows: totalRows,
            cols: hidden
        )
        encodeGDPSequenceStep(
            encoder: enc,
            handles: handles,
            fusedBuffer: state.gdpFusedProjBuf,
            fusedBaseOffset: 0,
            qConvState: qConv,
            kConvState: kConv,
            vConvState: vConv,
            recurrentState: recState,
            normedOutBuffer: state.gdpNormedBatchBuf,
            normedOutOffset: 0
        )
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: handles.wo.offset,
            x: state.gdpNormedBatchBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: outDim
        )
        enc.endEncoding()
        try commitAndWait(cb, label: "nano.decode.gdp.\(blockIndex)")
        if profileEnabled {
            stageProfile.gdpWallNs &+= DispatchTime.now().uptimeNanoseconds &- t0
            stageProfile.gdpGPUNs &+= Self.gpuDurationNs(cb)
        }
    }

    internal func encodeGDPSequenceStep(
        encoder: MTLComputeCommandEncoder,
        handles: NanoGDPHandles,
        fusedBuffer: MTLBuffer,
        fusedBaseOffset: Int,
        qConvState: MTLBuffer,
        kConvState: MTLBuffer,
        vConvState: MTLBuffer,
        recurrentState: MTLBuffer,
        normedOutBuffer: MTLBuffer,
        normedOutOffset: Int
    ) {
        // 2-dispatch fused GDP step (replacing 11 separate dispatches & 3x 192 KiB recurrent DRAM passes!):
        // Dispatch 1 (`nano_gdp_conv_prep_fused`, 42 x 32 threads): Q/K/V conv1d + Q/K L2-norm + Householder transpose + gates
        encoder.setComputePipelineState(pipelines.gdpConvPrepFusedPSO)
        encoder.setBuffer(fusedBuffer, offset: fusedBaseOffset, index: 0)
        encoder.setBuffer(qConvState, offset: 0, index: 1)
        encoder.setBuffer(kConvState, offset: 0, index: 2)
        encoder.setBuffer(vConvState, offset: 0, index: 3)
        encoder.setBuffer(trunk.buffer, offset: handles.qConv.offset, index: 4)
        encoder.setBuffer(trunk.buffer, offset: handles.kConv.offset, index: 5)
        encoder.setBuffer(trunk.buffer, offset: handles.vConv.offset, index: 6)
        encoder.setBuffer(trunk.buffer, offset: handles.aLog.offset, index: 7)
        encoder.setBuffer(trunk.buffer, offset: handles.dtBias.offset, index: 8)
        encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 9)
        encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 10)
        encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 11)
        encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 12)
        encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 13)
        encoder.dispatchThreadgroups(
            MTLSize(width: 42, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        // Dispatch 2: Multi-core 16 KiB-SRAM Rank-3 Householder Delta (`12` TGs x `128` threads across all 10 M2 cores,
        // `3x` lower recurrent DRAM traffic, 0.0-ULP sequential `0..127` accumulation!) + Gated RMSNorm64!
        if ProcessInfo.processInfo.environment["TTDD_NANO_LEGACY_GDP_VEC2"] == "1" {
            var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
            encoder.setComputePipelineState(pipelines.gdpRank3DeltaNormPSO)
            encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 0)
            encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 1)
            encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 2)
            encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 3)
            encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 4)
            encoder.setBuffer(recurrentState, offset: 0, index: 5)
            encoder.setBuffer(fusedBuffer, offset: fusedBaseOffset, index: 6)
            encoder.setBuffer(trunk.buffer, offset: handles.oNorm.offset, index: 7)
            encoder.setBuffer(normedOutBuffer, offset: normedOutOffset, index: 8)
            encoder.setBytes(&epsVal, length: 4, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: 6, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        } else if useFusedGDPDeltaNorm {
            var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
            encoder.setComputePipelineState(pipelines.gdpRank3DeltaNormSRAM12PSO)
            encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 0)
            encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 1)
            encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 2)
            encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 3)
            encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 4)
            encoder.setBuffer(recurrentState, offset: 0, index: 5)
            encoder.setBuffer(fusedBuffer, offset: fusedBaseOffset + 4_224 * 4, index: 6)
            encoder.setBuffer(trunk.buffer, offset: handles.oNorm.offset, index: 7)
            encoder.setBuffer(normedOutBuffer, offset: normedOutOffset, index: 8)
            encoder.setBytes(&epsVal, length: 4, index: 9)
            encoder.dispatchThreadgroups(
                MTLSize(width: 6, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(pipelines.gdpRank3DeltaSRAM12PSO)
            encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 0)
            encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 1)
            encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 2)
            encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 3)
            encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 4)
            encoder.setBuffer(recurrentState, offset: 0, index: 5)
            encoder.setBuffer(state.gdpDeltaYBuf, offset: 0, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: 12, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
            encoder.setComputePipelineState(pipelines.gdpGatedNorm64PSO)
            encoder.setBuffer(state.gdpDeltaYBuf, offset: 0, index: 0)
            encoder.setBuffer(fusedBuffer, offset: fusedBaseOffset + 4_224 * 4, index: 1)
            encoder.setBuffer(trunk.buffer, offset: handles.oNorm.offset, index: 2)
            encoder.setBuffer(normedOutBuffer, offset: normedOutOffset, index: 3)
            encoder.setBytes(&epsVal, length: 4, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: 6, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        }
    }

    /// Zero-allocation packing of `<= candCap` local indexer candidates + `1,024` local query floats into `dst` (`candCap * 8 + 4,096` B).
    /// When `keepPtr == nil` (fast path whenever `keyCount <= topK`), packs all `0..<keyCount` directly without running `encodeQSAIndexerSelect`!
    public static func packSparseStageRecordStatic(
        rank: Int,
        worldSize: Int,
        keyCount: Int,
        scoresPtr: UnsafePointer<Float>?,
        keepPtr: UnsafePointer<UInt8>?,
        localQPtr: UnsafePointer<Float>,
        topK: Int,
        candCap: Int? = nil,
        into dst: UnsafeMutableRawPointer
    ) {
        let cap = min(topK, max(1, candCap ?? topK))
        let budget = min(cap, keyCount)
        var written = 0
        if keyCount > 0, let scores = scoresPtr {
            if let keep = keepPtr {
                for idx in 0..<keyCount where keep[idx] != 0 {
                    let gPos = Int32(rank + idx * worldSize)
                    dst.storeBytes(of: scores[idx].bitPattern, toByteOffset: written * 8, as: UInt32.self)
                    dst.storeBytes(of: gPos, toByteOffset: written * 8 + 4, as: Int32.self)
                    written += 1
                    if written == budget { break }
                }
            } else {
                for idx in 0..<budget {
                    let gPos = Int32(rank + idx * worldSize)
                    dst.storeBytes(of: scores[idx].bitPattern, toByteOffset: written * 8, as: UInt32.self)
                    dst.storeBytes(of: gPos, toByteOffset: written * 8 + 4, as: Int32.self)
                    written += 1
                }
            }
        }
        let negInfBits = (-Float.infinity).bitPattern
        while written < cap {
            dst.storeBytes(of: negInfBits, toByteOffset: written * 8, as: UInt32.self)
            dst.storeBytes(of: Int32(-1), toByteOffset: written * 8 + 4, as: Int32.self)
            written += 1
        }
        memcpy(dst.advanced(by: cap * 8), localQPtr, 1_024 * 4)
    }

    internal func packSparseStageRecord(
        keyCount: Int,
        scoresPtr: UnsafePointer<Float>?,
        keepPtr: UnsafePointer<UInt8>?,
        localQPtr: UnsafePointer<Float>,
        topK: Int,
        candCap: Int? = nil,
        into dst: UnsafeMutableRawPointer
    ) {
        Self.packSparseStageRecordStatic(
            rank: rank,
            worldSize: worldSize,
            keyCount: keyCount,
            scoresPtr: scoresPtr,
            keepPtr: keepPtr,
            localQPtr: localQPtr,
            topK: topK,
            candCap: candCap,
            into: dst
        )
    }

    /// `O(N)` Average-Time In-Place Quickselect (`nth_element`) for DCP `(score, position)` top-`K` selection:
    /// Partitions `arr[0..<arr.count]` so `arr[0..<k]` holds the exact top-`k` candidates under `(score DESC, position ASC)`
    /// (`0.0`-ULP identical selection to full `Array.sort`, while avoiding `O(N log N)` full sorting of `2,113..8,192` elements!).
    public static func selectTopKCandidatesInPlace(
        _ arr: inout [(score: Float, position: Int32)],
        k: Int
    ) {
        let n = arr.count
        guard k > 0, k < n else { return }

        @inline(__always)
        func comesBefore(_ lhs: (score: Float, position: Int32), _ rhs: (score: Float, position: Int32)) -> Bool {
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.position < rhs.position
        }

        // Fast small-drop shortcut when `n - k <= 96` (e.g. `2,049..2,144` global tokens where we only drop `1..96` lowest items!):
        let dropCount = n - k
        if dropCount <= 96 {
            // Maintain a tiny sorted buffer of the `dropCount` WORST candidates in O(N) single pass, then filter!
            // Or quickselect with median-of-3 pivot: quickselect does ~2N float comparisons (~4,200 ns = 4.2 us!) for ANY k!
            _ = dropCount
        }

        var left = 0
        var right = n - 1
        let target = k - 1
        while left < right {
            if right - left == 1 {
                if comesBefore(arr[right], arr[left]) {
                    arr.swapAt(left, right)
                }
                return
            }
            let mid = left + ((right - left) >> 1)
            if comesBefore(arr[mid], arr[left]) { arr.swapAt(left, mid) }
            if comesBefore(arr[right], arr[left]) { arr.swapAt(left, right) }
            if comesBefore(arr[right], arr[mid]) { arr.swapAt(mid, right) }
            let pivot = arr[mid]
            arr.swapAt(mid, right - 1)
            var i = left
            var j = right - 1
            while true {
                repeat { i += 1 } while comesBefore(arr[i], pivot)
                repeat { j -= 1 } while j > left && comesBefore(pivot, arr[j])
                if i >= j { break }
                arr.swapAt(i, j)
            }
            arr.swapAt(i, right - 1)
            if i == target {
                return
            } else if i < target {
                left = i + 1
            } else {
                right = i - 1
            }
        }
    }

    /// Zero-Dictionary disjoint-rank DCP top-K merge + `allQueries` extraction from `worldSize` gathered records.
    /// Each rank owns slot `t` inside its `slotStride`-byte slice (`rank * slotStride + slotOffset`).
    public static func unpackSparseStageAndSelectLocalIndicesStatic(
        rank: Int,
        worldSize: Int,
        gatheredBase: UnsafeRawPointer,
        rankStrideBytes: Int,
        slotOffsetBytes: Int,
        topK: Int,
        candCap: Int? = nil,
        mergedScratch: inout [(score: Float, position: Int32)],
        localIndicesOut: inout [Int],
        allQueriesDst: UnsafeMutablePointer<Float>
    ) {
        let cap = min(topK, max(1, candCap ?? topK))
        mergedScratch.removeAll(keepingCapacity: true)
        let candBytes = cap * 8
        for r in 0..<worldSize {
            let rRec = gatheredBase.advanced(by: r * rankStrideBytes + slotOffsetBytes)
            memcpy(allQueriesDst.advanced(by: r * 1_024), rRec.advanced(by: candBytes), 1_024 * 4)
            for idx in 0..<cap {
                let off = idx * 8
                let pos = rRec.loadUnaligned(fromByteOffset: off + 4, as: Int32.self)
                guard pos >= 0 else { break }
                let rawScore = Float(bitPattern: rRec.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                let score = rawScore.isNaN ? Float.infinity : rawScore
                mergedScratch.append((score: score, position: pos))
            }
        }
        let totalCount = mergedScratch.count
        let limit = min(topK, totalCount)
        if totalCount > topK {
            selectTopKCandidatesInPlace(&mergedScratch, k: topK)
        }
        localIndicesOut.removeAll(keepingCapacity: true)
        for i in 0..<limit {
            let pos = Int(mergedScratch[i].position)
            if (pos % worldSize) == rank {
                localIndicesOut.append(pos / worldSize)
            }
        }
        // Note: When `totalCount <= topK`, every rank `r`'s candidates were packed in strictly ascending `idx` (`pos = r + idx * worldSize`),
        // so `localIndicesOut` for `r == rank` is ALREADY strictly sorted! Only sort the `~512` local indices when `totalCount > topK`!
        if totalCount > topK && localIndicesOut.count > 1 {
            localIndicesOut.sort()
        }
    }

    internal func unpackSparseStageAndSelectLocalIndices(
        gatheredBase: UnsafeRawPointer,
        rankStrideBytes: Int,
        slotOffsetBytes: Int,
        topK: Int,
        candCap: Int? = nil,
        allQueriesDst: UnsafeMutablePointer<Float>
    ) {
        Self.unpackSparseStageAndSelectLocalIndicesStatic(
            rank: rank,
            worldSize: worldSize,
            gatheredBase: gatheredBase,
            rankStrideBytes: rankStrideBytes,
            slotOffsetBytes: slotOffsetBytes,
            topK: topK,
            candCap: candCap,
            mergedScratch: &state.dcpMergedCandidates,
            localIndicesOut: &state.dcpLocalIndices,
            allQueriesDst: allQueriesDst
        )
    }

    /// Zero-allocation in-place LSE combine across `worldSize` gathered `16,448`-byte partials, writing
    /// this rank's 4-head (`1,024` float) slice directly into `dst1024` (optionally rounded to BF16).
    public static func combineGatheredSparsePartialsToLocalSliceStatic(
        rank: Int,
        worldSize: Int,
        gatheredBase: UnsafeRawPointer,
        rankStrideBytes: Int,
        slotOffsetBytes: Int,
        roundToBF16: Bool,
        into dst1024: UnsafeMutablePointer<Float>
    ) {
        let headStart = rank * 4
        let attendedBytes = 16 * 256 * 4
        for localH in 0..<4 {
            let head = headStart + localH
            let outH = dst1024.advanced(by: localH * 256)
            var maxLSE = -Float.infinity
            var lses = (Float.nan, Float.nan, Float.nan, Float.nan)
            withUnsafeMutablePointer(to: &lses) { tupPtr in
                let arr = UnsafeMutableRawPointer(tupPtr).assumingMemoryBound(to: Float.self)
                for r in 0..<worldSize {
                    let rBase = gatheredBase.advanced(by: r * rankStrideBytes + slotOffsetBytes)
                    let lse = Float(
                        bitPattern: rBase.loadUnaligned(
                            fromByteOffset: attendedBytes + head * 4, as: UInt32.self))
                    arr[r] = lse
                    if lse > maxLSE { maxLSE = lse }
                }
            }
            guard maxLSE.isFinite else {
                memset(outH, 0, 256 * 4)
                continue
            }
            var weights = (Float.zero, Float.zero, Float.zero, Float.zero)
            var total: Float = 0
            withUnsafePointer(to: &lses) { lseTup in
                withUnsafeMutablePointer(to: &weights) { wtTup in
                    let lArr = UnsafeRawPointer(lseTup).assumingMemoryBound(to: Float.self)
                    let wArr = UnsafeMutableRawPointer(wtTup).assumingMemoryBound(to: Float.self)
                    for r in 0..<worldSize {
                        let lse = lArr[r]
                        let w = lse.isFinite ? exp(lse - maxLSE) : 0
                        wArr[r] = w
                        total += w
                    }
                }
            }
            guard total > 0, total.isFinite else {
                memset(outH, 0, 256 * 4)
                continue
            }
            let invTotal = 1.0 / total
            memset(outH, 0, 256 * 4)
            withUnsafePointer(to: &weights) { wtTup in
                let wArr = UnsafeRawPointer(wtTup).assumingMemoryBound(to: Float.self)
                for r in 0..<worldSize {
                    let w = wArr[r] * invTotal
                    if w == 0 { continue }
                    let rHeadPtr = gatheredBase
                        .advanced(by: r * rankStrideBytes + slotOffsetBytes + head * 256 * 4)
                        .assumingMemoryBound(to: Float.self)
                    for d in 0..<256 {
                        outH[d] += w * rHeadPtr[d]
                    }
                }
            }
            if roundToBF16 {
                for d in 0..<256 {
                    outH[d] = BF16.toFloat(BF16.fromFloat(outH[d]))
                }
            }
        }
    }

    internal func combineGatheredSparsePartialsToLocalSlice(
        gatheredBase: UnsafeRawPointer,
        rankStrideBytes: Int,
        slotOffsetBytes: Int,
        roundToBF16: Bool,
        into dst1024: UnsafeMutablePointer<Float>
    ) {
        Self.combineGatheredSparsePartialsToLocalSliceStatic(
            rank: rank,
            worldSize: worldSize,
            gatheredBase: gatheredBase,
            rankStrideBytes: rankStrideBytes,
            slotOffsetBytes: slotOffsetBytes,
            roundToBF16: roundToBF16,
            into: dst1024
        )
    }

    /// Exact 2-way log-sum-exp combine of `(outHot, lseHot)` + `(outCold, lseCold)` across `16` MQA heads
    /// (`16 x 256` floats + `16` LSE floats) into a `16,448`-byte `dcpPartialSend` record (`Phase 1A Milestone S4.2`).
    internal static func combineTwoLocalSparsePartials(
        hotOut: UnsafePointer<Float>,
        hotLSE: UnsafePointer<Float>,
        coldOut: UnsafePointer<Float>,
        coldLSE: UnsafePointer<Float>,
        into dst: UnsafeMutableRawPointer
    ) {
        let outBase = dst.assumingMemoryBound(to: Float.self)
        let lseBase = dst.advanced(by: 16 * 256 * 4).assumingMemoryBound(to: Float.self)
        for h in 0..<16 {
            let lh = hotLSE[h]
            let lc = coldLSE[h]
            let hOff = h * 256
            if !lh.isFinite && !lc.isFinite {
                memset(outBase.advanced(by: hOff), 0, 256 * 4)
                lseBase[h] = -Float.infinity
                continue
            }
            if !lc.isFinite {
                memcpy(outBase.advanced(by: hOff), hotOut.advanced(by: hOff), 256 * 4)
                lseBase[h] = lh
                continue
            }
            if !lh.isFinite {
                memcpy(outBase.advanced(by: hOff), coldOut.advanced(by: hOff), 256 * 4)
                lseBase[h] = lc
                continue
            }
            let m = max(lh, lc)
            let wh = exp(lh - m)
            let wc = exp(lc - m)
            let sum = wh + wc
            let inv = 1.0 / sum
            let a = wh * inv
            let b = wc * inv
            for d in 0..<256 {
                outBase[hOff + d] = a * hotOut[hOff + d] + b * coldOut[hOff + d]
            }
            lseBase[h] = m + log(sum)
        }
    }

    private func executeDecodeSparse(
        blockIndex: Int,
        handles: NanoSparseHandles,
        position: Int,
        preEncode: ((MTLComputeCommandEncoder) -> Void)?,
        afterStage1Commit: (() throws -> Void)? = nil
    ) throws {
        let tSparse0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        var sparseGPUNs: UInt64 = 0
        defer {
            if profileEnabled {
                stageProfile.sparseWallNs &+= DispatchTime.now().uptimeNanoseconds &- tSparse0
                stageProfile.sparseGPUNs &+= sparseGPUNs
            }
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = qualityProfile.dsaWindowTokens
        let allVisible = (position + 1) <= topK
        let owns = Mistral5NanoDCP.owns(position: position, rank: rank, worldSize: worldSize)
        guard
            let kvStore = state.sparseKVStores[blockIndex],
            let idxStore = state.sparseIndexerKeys[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing sparse KV/indexer state for block \(blockIndex)")
        }

        var ownedSlot: Int?
        if owns {
            let expectedLocal = Mistral5NanoDCP.localIndex(of: position, worldSize: worldSize)
            guard expectedLocal == idxStore.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "DCP local index mismatch on block \(blockIndex): expected \(expectedLocal), got \(idxStore.count)")
            }
            ownedSlot = try idxStore.reserveSlot()
        }
        let keyCountForSearch = !allVisible ? idxStore.count : 0
        if keyCountForSearch > 0 {
            try state.ensureIndexerScratchCapacity(
                device: context.device, keyCount: keyCountForSearch, context: context)
        }

        // Fast single-CB short-context (`<= 2048`) all-visible path: zero mid-layer CPU wait & zero sparse collectives!
        let singleCBAllVisible = allVisible && (kvStore.allVisibleCount == position)

        // Stage 1 (or single fused all-visible) CB:
        let stageCB = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(stageCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create sparse stage encoder")
        }
        preEncode?(enc)
        let projRows = (!allVisible) ? 1_668 : (owns ? 1_664 : 1_536)
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: handles.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            xOffset: 0,
            y: state.sparseFusedProjBuf,
            yOffset: 0,
            rows: projRows,
            cols: hidden
        )

        pipelines.encodeSparseRoundPackStoreKV(
            encoder: enc,
            fusedProjBuffer: state.sparseFusedProjBuf,
            kvPackBF16Buffer: state.sparseKVPackBF16Buf,
            repKeysBuffer: kvStore.replicatedKeysBuffer,
            repValuesBuffer: kvStore.replicatedValuesBuffer,
            projRows: projRows,
            repPosition: singleCBAllVisible ? position : -1,
            compressionMode: kvStore.compressionMode
        )

        var rows1: UInt32 = 1
        if let slot = ownedSlot {
            var dim128: UInt32 = 128
            var epsLN: Float = 1e-6
            var inStride128: UInt32 = 128
            enc.setComputePipelineState(pipelines.layerNormBatchPSO)
            enc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
            enc.setBuffer(trunk.buffer, offset: handles.kNormWeight.offset, index: 1)
            enc.setBuffer(trunk.buffer, offset: handles.kNormBias.offset, index: 2)
            enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
            enc.setBytes(&dim128, length: 4, index: 4)
            enc.setBytes(&rows1, length: 4, index: 5)
            enc.setBytes(&epsLN, length: 4, index: 6)
            enc.setBytes(&inStride128, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            if idxStore.precision == .q8 {
                pipelines.encodeIndexerQ8PackF32Rows(
                    encoder: enc,
                    xBuffer: state.sparseIdxKeyNormBuf,
                    xOffset: 0,
                    xStride: 128,
                    rows: 1,
                    keyStorage: idxStore,
                    dstSlot: slot
                )
            } else {
                var cols128: UInt32 = 128
                enc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
                enc.setBuffer(idxStore.keysBuffer, offset: slot * 128 * 2, index: 1)
                enc.setBytes(&cols128, length: 4, index: 2)
                enc.setBytes(&rows1, length: 4, index: 3)
                enc.setBytes(&cols128, length: 4, index: 4)
                enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
        }

        if singleCBAllVisible {
            pipelines.encodeCoalescedSparseAttention(
                encoder: enc,
                qBuffer: state.sparseFusedProjBuf,
                qOffset: 0,
                keysBuffer: kvStore.replicatedKeysBuffer,
                valuesBuffer: kvStore.replicatedValuesBuffer,
                scoresBuffer: state.sparseAttnScoresBuf,
                lseBuffer: state.sparseAttnLSEBuf,
                outBuffer: state.sparseAttnOutBuf,
                outOffset: 0,
                count: position + 1,
                heads: 4,
                compressionMode: kvStore.compressionMode
            )
            var outCount: UInt32 = 1_024
            enc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            enc.setBytes(&outCount, length: 4, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024
            )
            enc.endEncoding()
            try commitAndWait(stageCB, label: "nano.decode.sparseAllVisFused.\(blockIndex)")
            if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(stageCB) }
            let kvPackPtr = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: 512)
            if owns {
                try kvStore.appendOwned(keyBF16: kvPackPtr, valueBF16: kvPackPtr.advanced(by: 256))
            }
            try kvStore.recordGPUAppendedReplicated(expectedGlobalPosition: position)
            kvStore.applyReplicatedCompressionRoundTripIfNeeded(at: position)
            return
        }

        if !allVisible {
            var dim3072: UInt32 = UInt32(hidden)
            var epsLN: Float = 1e-6
            var inStride3072: UInt32 = UInt32(hidden)
            enc.setComputePipelineState(pipelines.layerNormBatchPSO)
            enc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            enc.setBuffer(trunk.buffer, offset: handles.qInputNormWeight.offset, index: 1)
            enc.setBuffer(trunk.buffer, offset: handles.qInputNormBias.offset, index: 2)
            enc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            enc.setBytes(&dim3072, length: 4, index: 4)
            enc.setBytes(&rows1, length: 4, index: 5)
            enc.setBytes(&epsLN, length: 4, index: 6)
            enc.setBytes(&inStride3072, length: 4, index: 7)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: handles.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                xOffset: 0,
                y: state.sparseIdxQueryBuf,
                yOffset: 0,
                rows: 512,
                cols: hidden
            )
            var qCount: UInt32 = 512
            enc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            enc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            enc.setBytes(&qCount, length: 4, index: 1)
            enc.dispatchThreadgroups(MTLSize(width: 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            enc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            enc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            enc.setBytes(&scaleW, length: 4, index: 1)
            enc.setBytes(&cols4, length: 4, index: 2)
            enc.setBytes(&rows1, length: 4, index: 3)
            enc.setBytes(&cols4, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            if keyCountForSearch > 0 {
                pipelines.encodeIndexerScores(
                    encoder: enc,
                    queryBuffer: state.sparseIdxQueryBuf,
                    queryOffset: 0,
                    weightsBuffer: state.sparseFusedProjBuf,
                    weightsOffset: 1_664 * 4,
                    keyStorage: idxStore,
                    keyCount: keyCountForSearch,
                    scoresBuffer: state.indexerScoresBuf,
                    scoresOffset: 0
                )
            }
        }
        enc.endEncoding()

        if !allVisible && keyCountForSearch > topK {
            try MetalOps.encodeQSAIndexerSelect(
                context: context,
                commandBuffer: stageCB,
                scores: state.indexerScoresBuf,
                keep: state.indexerKeepBuf,
                visibleKeys: keyCountForSearch,
                budget: topK,
                blockRatio: 1
            )
        }
        try commitAndWait(stageCB, label: "nano.decode.sparseStage.\(blockIndex)")
        if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(stageCB) }
        if let afterStage1Commit {
            try afterStage1Commit()
        }

        // Append packed BF16 K/V to bounded KV store.
        let kvPackPtr = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: 512)
        if owns {
            try kvStore.appendOwned(keyBF16: kvPackPtr, valueBF16: kvPackPtr.advanced(by: 256))
        }
        if allVisible {
            try kvStore.appendReplicatedIfWithinLimit(
                globalPosition: position,
                keyBF16: kvPackPtr,
                valueBF16: kvPackPtr.advanced(by: 256)
            )
        }

        // Fast short-context (`<= 2048`) all-visible path: zero sparse collectives!
        // Note: `replicatedKeysBuffer` holds ALL `kvStore.allVisibleCount` tokens appended up to and including `position`,
        // while `countInt = position + 1` causally restricts attention to `0...position`!
        if allVisible && kvStore.allVisibleCount >= position + 1 {
            let attnCB = try makeCommandBuffer()
            guard let aEnc = context.makeDecodeComputeEncoder(attnCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create all-visible sparse encoder")
            }
            pipelines.encodeCoalescedSparseAttention(
                encoder: aEnc,
                qBuffer: state.sparseFusedProjBuf,
                qOffset: 0,
                keysBuffer: kvStore.replicatedKeysBuffer,
                valuesBuffer: kvStore.replicatedValuesBuffer,
                scoresBuffer: state.sparseAttnScoresBuf,
                lseBuffer: state.sparseAttnLSEBuf,
                outBuffer: state.sparseAttnOutBuf,
                outOffset: 0,
                count: position + 1,
                heads: 4,
                compressionMode: kvStore.compressionMode
            )

            var outCount: UInt32 = 1_024
            aEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            aEnc.setBytes(&outCount, length: 4, index: 1)
            aEnc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            dispatchNanoBF16GEMV(
                encoder: aEnc,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024
            )
            aEnc.endEncoding()
            try commitAndWait(attnCB, label: "nano.decode.sparseAllVis.\(blockIndex)")
            if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(attnCB) }
            return
        }

        // Fast zero-allocation ring DCP path (`Mistral5NanoRingCollectives` + `!allVisible`):
        let localQPtr = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: 1_024)
        if !allVisible, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let maxPossibleKeys = ((position + worldSize) / worldSize) + 2
            let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
            let recBytes = candCap * 8 + 1_024 * 4
            let sPtr = keyCountForSearch > 0
                ? UnsafePointer(state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCountForSearch))
                : nil
            let kPtr = (keyCountForSearch > topK)
                ? UnsafePointer(state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCountForSearch))
                : nil
            state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                guard let dst = raw.baseAddress else { return }
                packSparseStageRecord(
                    keyCount: keyCountForSearch,
                    scoresPtr: sPtr,
                    keepPtr: kPtr,
                    localQPtr: localQPtr,
                    topK: topK,
                    candCap: candCap,
                    into: dst
                )
            }
            try state.dcpStageSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpStageRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase, output: rBase, chunkBytes: recBytes, layer: UInt8(clamping: blockIndex))
                }
            }
            let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
            state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                unpackSparseStageAndSelectLocalIndices(
                    gatheredBase: rBase,
                    rankStrideBytes: recBytes,
                    slotOffsetBytes: 0,
                    topK: topK,
                    candCap: candCap,
                    allQueriesDst: qDst
                )
            }

            let localCount = state.dcpLocalIndices.count
            let partBytes = NanoSessionState.sparsePartialRecordBytes
            if localCount == 0 {
                state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    memset(base, 0, 16 * 256 * 4)
                    let negInfBits = (-Float.infinity).bitPattern
                    for h in 0..<16 {
                        base.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                    }
                }
            } else {
                let halfStride = kvStore.encodedHalfRowBytes
                let kRaw = state.sparseGatheredKBF16Buf.contents()
                let vRaw = state.sparseGatheredVBF16Buf.contents()
                let useHotColdSplit = ProcessInfo.processInfo.environment["TTDD_NANO_DCP_HOT_COLD_SPLIT"] != "0"
                let hotCount = useHotColdSplit
                    ? try kvStore.gatherEncodedHotRowsAndCollectCold(
                        localIndices: state.dcpLocalIndices,
                        keysRawDestination: kRaw,
                        valuesRawDestination: vRaw,
                        coldIndicesOut: &state.dcpColdIndices
                    )
                    : 0
                let coldCount = useHotColdSplit ? state.dcpColdIndices.count : localCount

                if useHotColdSplit && hotCount > 0 && coldCount > 0 {
                    // Overlapped Hot-Ring GPU Compute + Parallel Cold-SSD `pread` (`Phase 1A Milestone S4.2`):
                    // 1. Launch `dcpHotCB` asynchronously on the GPU over `0..<hotCount` RAM rows!
                    let dcpHotCB = try makeCommandBuffer()
                    guard let hEnc = context.makeDecodeComputeEncoder(dcpHotCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create DCP hot sparse attention encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(
                        encoder: hEnc,
                        qBuffer: state.sparseGatheredQBuf,
                        qOffset: 0,
                        keysBuffer: state.sparseGatheredKBF16Buf,
                        valuesBuffer: state.sparseGatheredVBF16Buf,
                        scoresBuffer: state.sparseAttnScoresBuf,
                        lseBuffer: state.sparseAttnLSEBuf,
                        outBuffer: state.sparseAttnOutBuf,
                        outOffset: 0,
                        count: hotCount,
                        heads: 16,
                        compressionMode: kvStore.compressionMode
                    )
                    hEnc.endEncoding()
                    let hotTicket = context.commitAsyncWithTicket(dcpHotCB)

                    // 2. Concurrently `pread` `coldIndices` across parallel workers into the tail of `sparseGatheredK/V`!
                    do {
                        try kvStore.preadEncodedColdRowsParallel(
                            coldIndices: state.dcpColdIndices,
                            keysRawDestination: kRaw.advanced(by: hotCount * halfStride),
                            valuesRawDestination: vRaw.advanced(by: hotCount * halfStride)
                        )
                    } catch {
                        _ = context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dcpHotCB)
                        throw error
                    }

                    // 3. Dispatch `dcpColdCB` over `hotCount..<(hotCount + coldCount)` and merge via exact 2-way LSE!
                    let dcpColdCB = try makeCommandBuffer()
                    guard let cEnc = context.makeDecodeComputeEncoder(dcpColdCB) else {
                        _ = context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dcpHotCB)
                        throw Mistral5NanoMetalError.commandFailed("cannot create DCP cold sparse attention encoder")
                    }
                    let coldByteOff = hotCount * halfStride
                    pipelines.encodeCoalescedSparseAttention(
                        encoder: cEnc,
                        qBuffer: state.sparseGatheredQBuf,
                        qOffset: 0,
                        keysBuffer: state.sparseGatheredKBF16Buf,
                        valuesBuffer: state.sparseGatheredVBF16Buf,
                        kvByteOffset: coldByteOff,
                        scoresBuffer: state.sparseAttnColdScoresBuf,
                        lseBuffer: state.sparseAttnColdLSEBuf,
                        outBuffer: state.sparseAttnColdOutBuf,
                        outOffset: 0,
                        count: coldCount,
                        heads: 16,
                        compressionMode: kvStore.compressionMode
                    )
                    cEnc.endEncoding()
                    let coldTicket = context.commitAsyncWithTicket(dcpColdCB)

                    guard context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dcpHotCB),
                        context.waitCompletionTicketFast(coldTicket, fallbackCommandBuffer: dcpColdCB)
                    else {
                        throw Mistral5NanoMetalError.commandFailed("nano.decode.sparseDCPHotCold.\(blockIndex)")
                    }
                    if profileEnabled {
                        dcpHotCB.waitUntilCompleted()
                        dcpColdCB.waitUntilCompleted()
                        sparseGPUNs &+= Self.gpuDurationNs(dcpHotCB) &+ Self.gpuDurationNs(dcpColdCB)
                    }

                    let hotOutPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                    let hotLSEPtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                    let coldOutPtr = state.sparseAttnColdOutBuf.contents().bindMemory(
                        to: Float.self, capacity: 16 * 256)
                    let coldLSEPtr = state.sparseAttnColdLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        Self.combineTwoLocalSparsePartials(
                            hotOut: hotOutPtr,
                            hotLSE: hotLSEPtr,
                            coldOut: coldOutPtr,
                            coldLSE: coldLSEPtr,
                            into: base
                        )
                    }
                } else {
                    if !useHotColdSplit {
                        try kvStore.gatherEncodedRows(
                            localIndices: state.dcpLocalIndices, keysRawDestination: kRaw, valuesRawDestination: vRaw)
                    } else if coldCount > 0 {
                        // 100% cold (`hotCount == 0`): parallel `F_NOCACHE` `pread` without hot-ring thrash!
                        try kvStore.preadEncodedColdRowsParallel(
                            coldIndices: state.dcpColdIndices,
                            keysRawDestination: kRaw,
                            valuesRawDestination: vRaw
                        )
                    }

                    let dcpCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dcpCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create DCP sparse attention encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(
                        encoder: dEnc,
                        qBuffer: state.sparseGatheredQBuf,
                        qOffset: 0,
                        keysBuffer: state.sparseGatheredKBF16Buf,
                        valuesBuffer: state.sparseGatheredVBF16Buf,
                        scoresBuffer: state.sparseAttnScoresBuf,
                        lseBuffer: state.sparseAttnLSEBuf,
                        outBuffer: state.sparseAttnOutBuf,
                        outOffset: 0,
                        count: localCount,
                        heads: 16,
                        compressionMode: kvStore.compressionMode
                    )
                    dEnc.endEncoding()
                    try commitAndWait(dcpCB, label: "nano.decode.sparseDCP.\(blockIndex)")
                    if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(dcpCB) }

                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        memcpy(base, state.sparseAttnOutBuf.contents(), 16 * 256 * 4)
                        memcpy(base.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                    }
                }
            }

            try state.dcpPartialSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpPartialRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase, output: rBase, chunkBytes: partBytes, layer: UInt8(clamping: blockIndex))
                }
            }
            let dstPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: 1_024)
            state.dcpPartialRecvBuf.withUnsafeBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                combineGatheredSparsePartialsToLocalSlice(
                    gatheredBase: rBase,
                    rankStrideBytes: partBytes,
                    slotOffsetBytes: 0,
                    roundToBF16: true,
                    into: dstPtr
                )
            }

            let woCB = try makeCommandBuffer()
            guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create DCP sparseWO encoder")
            }
            dispatchNanoBF16GEMV(
                encoder: woEnc,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024
            )
            woEnc.endEncoding()
            try commitAndWait(woCB, label: "nano.decode.sparseWO.\(blockIndex)")
            if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(woCB) }
            return
        }

        // Generic protocol fallback (mock unit tests or cold-replicated <=2048 rewind):
        let localQuery = Array(UnsafeBufferPointer(start: localQPtr, count: 1_024))
        let globalTopK: [Int]
        let allQueries: [Float]
        if allVisible {
            globalTopK = Array(0...position)
            allQueries = try collectives.allGatherQueries(localQuery)
        } else {
            var localCandidates: [Mistral5NanoIndexerCandidate] = []
            if keyCountForSearch > 0 {
                let scorePtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCountForSearch)
                let keepPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCountForSearch)
                let budget = min(topK, keyCountForSearch)
                localCandidates.reserveCapacity(budget)
                for idx in 0..<keyCountForSearch where keepPtr[idx] != 0 {
                    localCandidates.append(
                        Mistral5NanoIndexerCandidate(
                            score: scorePtr[idx],
                            position: Mistral5NanoDCP.globalPosition(localIndex: idx, rank: rank, worldSize: worldSize)
                        ))
                    if localCandidates.count == budget { break }
                }
            }
            let gathered = try collectives.gatherSparseStage(
                localCandidates: localCandidates,
                localQuery: localQuery,
                topK: topK
            )
            globalTopK = gathered.globalTopK
            allQueries = gathered.allQueries
        }

        let localIndices = Mistral5NanoDCP.localize(globalTopK, rank: rank, worldSize: worldSize)
        let localPartial: Mistral5NanoSparsePartial
        if localIndices.isEmpty {
            localPartial = Mistral5NanoSparsePartial(
                attended: [Float](repeating: 0, count: 16 * 256),
                lse: [Float](repeating: -Float.infinity, count: 16)
            )
        } else {
            try kvStore.gatherEncodedRows(
                localIndices: localIndices,
                keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
            )
            allQueries.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(state.sparseGatheredQBuf.contents(), base, allQueries.count * 4)
                }
            }

            let dcpCB = try makeCommandBuffer()
            guard let dEnc = context.makeDecodeComputeEncoder(dcpCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create DCP sparse attention encoder")
            }
            pipelines.encodeCoalescedSparseAttention(
                encoder: dEnc,
                qBuffer: state.sparseGatheredQBuf,
                qOffset: 0,
                keysBuffer: state.sparseGatheredKBF16Buf,
                valuesBuffer: state.sparseGatheredVBF16Buf,
                scoresBuffer: state.sparseAttnScoresBuf,
                lseBuffer: state.sparseAttnLSEBuf,
                outBuffer: state.sparseAttnOutBuf,
                outOffset: 0,
                count: localIndices.count,
                heads: 16,
                compressionMode: kvStore.compressionMode
            )
            dEnc.endEncoding()
            try commitAndWait(dcpCB, label: "nano.decode.sparseDCP.\(blockIndex)")

            let outPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
            let lsePtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
            localPartial = Mistral5NanoSparsePartial(
                attended: Array(UnsafeBufferPointer(start: outPtr, count: 16 * 256)),
                lse: Array(UnsafeBufferPointer(start: lsePtr, count: 16))
            )
        }

        let partials = try collectives.allGatherSparsePartials(localPartial)
        let combined16 = try Mistral5NanoLSECombine.combine(
            outputs: partials.map(\.attended),
            lseValues: partials.map(\.lse),
            headDim: 256
        )
        let localStart = rank * 4 * 256
        let dstPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: 1_024)
        for i in 0..<1_024 {
            dstPtr[i] = BF16.toFloat(BF16.fromFloat(combined16[localStart + i]))
        }

        let woCB = try makeCommandBuffer()
        guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create fallback DCP sparseWO encoder")
        }
        dispatchNanoBF16GEMV(
            encoder: woEnc,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 1_024
        )
        woEnc.endEncoding()
        try commitAndWait(woCB, label: "nano.decode.sparseWO.\(blockIndex)")
    }

    // MARK: - In-Place Chunked GEMM + Expert-Grouped Prefill (`B <= 256`)

    private func advancePrefillChunk(
        tokens: [Int], inPlaceSnapshotCount: Int? = nil,
        mediaRows: [Float]? = nil, mediaStartIndex: Int = 0,
        allowMTP: Bool = true
    ) throws {
        let N = tokens.count
        guard N > 0, N <= state.maxChunkTokens else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid prefill chunk size \(N)")
        }
        try flushDeferredFinalTailIfNeeded()
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let startPosition = processedTokens
        let snapCount: Int?
        if let candidate = inPlaceSnapshotCount, candidate > 0, candidate < N {
            snapCount = candidate
        } else {
            snapCount = nil
        }
        var capturedGDPSnaps: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = []
        var capturedSparseOwned: [Int] = []
        var capturedSparseRep: [Int] = []

        // 1. Stream `N` local embeddings + 1 batched ring all-reduce (`N * 3072` floats).
        // Image placeholder tokens are supplied in full by rank 0; the other
        // ranks contribute zero and the ring all-reduce broadcasts the row.
        let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
        var mediaIndex = mediaStartIndex
        for i in 0..<N {
            let destination = embPtr.advanced(by: i * hidden)
            if tokens[i] == Mistral5NanoVisionEncoder.imageTokenID {
                if rank == 0 {
                    guard let mediaRows else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "media placeholder without media embeddings on rank 0")
                    }
                    let start = mediaIndex * hidden
                    guard start >= 0, start + hidden <= mediaRows.count else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "media embedding index \(mediaIndex) out of range")
                    }
                    mediaRows.withUnsafeBufferPointer { source in
                        guard let base = source.baseAddress else { return }
                        destination.update(from: base.advanced(by: start), count: hidden)
                    }
                } else {
                    memset(destination, 0, hidden * MemoryLayout<Float>.stride)
                }
                mediaIndex += 1
            } else {
                try embeddings.writeLocalEmbedding(token: tokens[i], into: destination)
            }
        }
        try allReduceInPlace(buffer: state.embeddingBatchBuf, count: N * hidden, layer: 0xFF, phase: .attention)

        let initCB = try makeCommandBuffer()
        try encodeWideInit(tokens: N, into: initCB)
        try commitAndWait(initCB, label: "nano.prefill.wideInit")

        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)

        // 2. Block-major execution across all `N` tokens!
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            // Pre-attention wide read (+ MoE shortcut wide read + [down|gate] BF16 GEMM if MoE block) across all `N` tokens in 1 CB!
            let readCB = try makeCommandBuffer()
            guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill wide read encoder")
            }
            encodeWideRead(
                encoder: rEnc,
                streamsOffset: 0,
                readHandles: handles.attentionWide.read,
                output: state.mixerNormedBuf,
                tokens: N,
                eps: eps
            )
            if let shortW = handles.shortcutWide {
                encodeWideRead(
                    encoder: rEnc,
                    streamsOffset: 0,
                    readHandles: shortW,
                    output: state.shortcutNormedBuf,
                    tokens: N,
                    eps: eps
                )
            }
            rEnc.endEncoding()
            if case .moe(let moeH) = handles.ffn {
                if moeH.shardedDownRows > 0 {
                    // Compute 4-way sharded `down_proj` (`[N, 192]`) + `gate` (`[N, 512]`) in `readCB`,
                    // cutting prefill `down_proj` BF16 GEMM DRAM traffic by 4x (`94.5 MiB` saved across 28 blocks)!
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.downOffset,
                        x: state.shortcutNormedBuf,
                        y: state.moeDownShardBuf,
                        rows: moeH.shardedDownRows,
                        cols: hidden,
                        tokenCount: N
                    )
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.gateOffset,
                        x: state.shortcutNormedBuf,
                        y: state.moeSharedOutBuf,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden,
                        tokenCount: N
                    )
                } else {
                    try encodeNanoBF16GEMM(
                        commandBuffer: readCB,
                        weightsOffset: moeH.fusedDownGate.offset,
                        x: state.shortcutNormedBuf,
                        y: state.moeDownGateBuf,
                        rows: 1_280,
                        cols: hidden,
                        tokenCount: N
                    )
                }
            }
            try commitAndWait(readCB, label: "nano.prefill.read.\(block.block)")

            // Launch offset-sorted `F_NOCACHE` NVMe expert union reads BEFORE attention (and BEFORE `allGatherRaw`
            // of sharded `down_proj`!) so SSD DMA starts immediately and overlaps BOTH the ring gather AND GDP/Sparse GEMMs!
            var prefillMoERoutings: [Mistral5NanoRouterResult] = []
            var prefillMoEOffsets: [Int: UInt64] = [:]
            var prefillMoENVMeHandle: NVMeAsyncReadHandle?
            if case .moe(let moeH) = handles.ffn {
                let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                if moeH.shardedDownRows > 0 {
                    let gateSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: N * 512)
                    for t in 0..<N {
                        memcpy(
                            downGateBase.advanced(by: t * 1_280 + 768),
                            gateSrc.advanced(by: t * 512),
                            512 * 4
                        )
                    }
                }
                prefillMoERoutings.reserveCapacity(N)
                var freqByExpert = [Int](repeating: 0, count: 512)
                var uniqueSet = Set<Int>()
                uniqueSet.reserveCapacity(min(512, N * 10))
                for t in 0..<N {
                    let gBase = downGateBase.advanced(by: t * 1_280 + 768)
                    let r = try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: gBase,
                        biases: moeH.routerBiasesCPU,
                        topKLimit: qualityProfile.prefillActiveExperts,
                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                    )
                    prefillMoERoutings.append(r)
                    for eid in r.expertIDs {
                        uniqueSet.insert(eid)
                        freqByExpert[eid] += 1
                    }
                }
                if let traceRec = v2TraceRecorder {
                    traceRec.recordBatch(
                        blockIndex: block.block,
                        routings: prefillMoERoutings,
                        shortcutFloat32Ptr: UnsafePointer(
                            state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                        ),
                        tokenCount: N
                    )
                }
                if let lastRouting = prefillMoERoutings.last {
                    experts.seedLastRouted(block: block.block, expertIDs: lastRouting.expertIDs)
                }
                let uniqueSorted = uniqueSet.sorted()
                let totalMoEBlocks = 28 + (experts.mtpCache == nil && mtpDraftEngine != nil ? 1 : 0)
                let perBlockShieldCap = max(16, min(96, (experts.l1Capacity - 64) / max(1, totalMoEBlocks)))
                let rankedByFreq = uniqueSorted.sorted {
                    if freqByExpert[$0] != freqByExpert[$1] { return freqByExpert[$0] > freqByExpert[$1] }
                    return $0 < $1
                }
                let shieldedIDs = Array(rankedByFreq.prefix(perBlockShieldCap))
                let prepared = try experts.beginPrefillUnionLoad(
                    block: block.block,
                    uniqueSortedExperts: uniqueSorted,
                    shieldedExpertIDs: shieldedIDs
                )
                prefillMoEOffsets = prepared.offsets
                prefillMoENVMeHandle = prepared.handle

                // Cross-block LBA-sorted prefill lookahead (`Phase 1A Milestone S3.2`):
                // While block `L`'s GPU attention + MoE GEMMs run, evaluate block `L+1`'s router on `affinityTag: 4`
                // and enqueue offset-sorted `PrefetchStagingPool` `F_NOCACHE` reads for block `L+1`!
                if let amxSpecRouter,
                    ProcessInfo.processInfo.environment["TTDD_NANO_PREFILL_CROSSBLOCK_SPEC"] != "0",
                    let nextIdx = nextMoEBlockIndex[index],
                    case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                    let nextShortW = trunk.blocks[nextIdx].shortcutWide
                {
                    amxSpecRouter.submitPrefillCrossBlockLookahead(
                        wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                        tokenCount: N,
                        nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                            targetBlockNumber: geometry.blocks[nextIdx].block,
                            readLogitOffset: nextShortW.readLogit.offset,
                            normWeightOffset: nextShortW.normWeight.offset,
                            gateWeightOffset: nextMoEH.gateOffset,
                            biases: nextMoEH.routerBiasesCPU,
                            scanCount: 16,
                            maxPrefetch: 16,
                            maxInFlightCap: 16
                        )
                    )
                }
            }

            // Mixer across `N` tokens (running concurrently with background `NVMeSliceReader` DMA!):
            do {
                switch handles.attention {
                case .gdp(let gdpH):
                    let snap = try executePrefillGDP(
                        blockIndex: block.block,
                        handles: gdpH,
                        tokens: N,
                        snapshotAfterTokens: snapCount
                    )
                    if let snap {
                        capturedGDPSnaps.append(snap)
                    }
                case .sparse(let sparseH):
                    try executePrefillSparse(
                        blockIndex: block.block,
                        handles: sparseH,
                        startPosition: startPosition,
                        tokens: N
                    )
                    if let sc = snapCount {
                        let globalSnapEnd = startPosition + sc
                        var ownedBeforeSnap = 0
                        for pos in 0..<globalSnapEnd where Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                            ownedBeforeSnap += 1
                        }
                        capturedSparseOwned.append(ownedBeforeSnap)
                        capturedSparseRep.append(min(globalSnapEnd, NanoSparseKVStore.allVisibleLimit))
                    }
                }

                // Single batched `N * 3072` attention ring all-reduce (piggybacking sharded `down_proj` gather
                // into the exact same 1-frame `twoHopGather` when `N <= 1` or fitting `inlinePayloadLimit`, else 1 fast `allGatherRaw`
                // while background NVMe DMA is already in flight)!
                if case .moe(let moeH) = handles.ffn,
                    moeH.shardedDownRows > 0,
                    let ringColl = collectives as? Mistral5NanoRingCollectives
                {
                    let shardRows = moeH.shardedDownRows
                    let chunkFloats = N * shardRows
                    let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                    if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                        let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                        let shardPtr = UnsafePointer(
                            state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                        if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                            state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                        }
                        try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                            guard let gBase = gBuf.baseAddress else { return }
                            try ringColl.allReduceAndGatherInPlace(
                                reducePointer: reducePtr,
                                reduceCount: N * hidden,
                                localShardPointer: shardPtr,
                                shardCount: chunkFloats,
                                gatheredOutPointer: gBase,
                                layer: block.block,
                                phase: .attention
                            )
                            for r in 0..<worldSize {
                                let rSrc = gBase.advanced(by: r * chunkFloats)
                                for t in 0..<N {
                                    memcpy(
                                        downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                        rSrc.advanced(by: t * shardRows),
                                        shardRows * 4
                                    )
                                }
                            }
                        }
                    } else {
                        try allReduceInPlace(
                            buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                        if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                            state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                        }
                        try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                            guard let rBase = recvRaw.baseAddress else { return }
                            try ringColl.allGatherRaw(
                                local: state.moeDownShardBuf.contents(),
                                output: rBase,
                                chunkBytes: chunkFloats * 4,
                                layer: UInt8(clamping: block.block)
                            )
                        }
                        state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                            guard let gBase = gPtr.baseAddress else { return }
                            for r in 0..<worldSize {
                                let rSrc = gBase.advanced(by: r * chunkFloats)
                                for t in 0..<N {
                                    memcpy(
                                        downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                        rSrc.advanced(by: t * shardRows),
                                        shardRows * 4
                                    )
                                }
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(
                        buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                }
            } catch {
                _ = try? prefillMoENVMeHandle?.wait()
                throw error
            }

            guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                let wCB = try makeCommandBuffer()
                guard let wEnc = context.makeDecodeComputeEncoder(wCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill no-FFN write encoder")
                }
                encodeWideWrite(
                    encoder: wEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: N,
                    maxForget: maxForget
                )
                wEnc.endEncoding()
                try commitAndWait(wCB, label: "nano.prefill.noFFNWrite.\(block.block)")
                continue
            }

            switch ffnHandles {
            case .dense(let denseH):
                let dCB = try makeCommandBuffer()
                guard let wEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill dense write/read encoder")
                }
                encodeWideWrite(
                    encoder: wEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: N,
                    maxForget: maxForget
                )
                encodeWideRead(
                    encoder: wEnc,
                    streamsOffset: 0,
                    readHandles: ffnWide.read,
                    output: state.ffnNormedBuf,
                    tokens: N,
                    eps: eps
                )
                wEnc.endEncoding()
                try encodeNanoBF16GEMM(
                    commandBuffer: dCB,
                    weightsOffset: denseH.w1.offset,
                    x: state.ffnNormedBuf,
                    y: state.ffnMidBuf,
                    rows: denseH.localIntermediateSize,
                    cols: hidden,
                    tokenCount: N
                )
                guard let aEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill dense act encoder")
                }
                encodeClampedReLU2(
                    encoder: aEnc,
                    input: state.ffnMidBuf,
                    output: state.ffnActBuf,
                    count: N * denseH.localIntermediateSize
                )
                aEnc.endEncoding()
                try encodeNanoBF16GEMM(
                    commandBuffer: dCB,
                    weightsOffset: denseH.w2.offset,
                    x: state.ffnActBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: denseH.localIntermediateSize,
                    tokenCount: N
                )
                try commitAndWait(dCB, label: "nano.prefill.denseFFN.\(block.block)")

                try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .ffn)

                let postCB = try makeCommandBuffer()
                guard let pEnc = context.makeDecodeComputeEncoder(postCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill post-dense write encoder")
                }
                encodeWideWrite(
                    encoder: pEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: ffnWide,
                    tokens: N,
                    maxForget: maxForget
                )
                pEnc.endEncoding()
                try commitAndWait(postCB, label: "nano.prefill.denseWrite.\(block.block)")

            case .moe(let moeH):
                try executePrefillMoE(
                    blockIndex: block.block,
                    attnWide: handles.attentionWide,
                    ffnWide: ffnWide,
                    handles: moeH,
                    tokens: N,
                    tokenRoutings: prefillMoERoutings,
                    slabOffsets: prefillMoEOffsets,
                    nvmeHandle: prefillMoENVMeHandle,
                    eps: eps,
                    maxForget: maxForget
                )
            }
        }

        // Capture `wideCopy` at slot `sc - 1` BEFORE overwriting slot `0` with slot `N - 1`!
        var pendingWideCopy: [UInt16]?
        if let sc = snapCount, sc >= 1, startPosition + sc >= 15 {
            let wideCount = 3 * hidden
            let wideBase = state.wideStreamsBuf.contents()
                .advanced(by: (sc - 1) * wideCount * 2)
                .bindMemory(to: UInt16.self, capacity: wideCount)
            pendingWideCopy = Array(UnsafeBufferPointer(start: wideBase, count: wideCount))
        }

        // Copy the final token's wide residual (`slot N - 1`) into slot `0` so `computeLocalLogitsPointer()`
        // always reads slot `0` uniformly after prefill or decode!
        // When MTP v2 is active (`mtpDraftEngine != nil`), First advance `mtpDraftEngine` across the `(N - 1)` internal
        // Eagle pairs `(tokens[t + 1], hidden_after_block39[t])` (and any bridging boundary pair from the previous chunk!)
        // in batches of up to 4!
        var inPlaceSnapMTPCursor: NanoMTPDraftEngine.CursorSnapshot?
        if allowMTP, let mtp = mtpDraftEngine {
            let finalReadCB = try makeCommandBuffer()
            guard let fEnc = context.makeDecodeComputeEncoder(finalReadCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP prefill readout encoder")
            }
            encodeWideRead(
                encoder: fEnc,
                streamsOffset: 0,
                readHandles: trunk.topLevel.finalReadLogitAndNorm,
                output: state.mixerNormedBuf,
                tokens: N,
                eps: eps
            )
            fEnc.endEncoding()
            try commitAndWait(finalReadCB, label: "nano.prefill.mtpFinalHiddens")

            let hiddensPtr = state.mixerNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            // If a previous chunk left its final token's hidden state waiting for `tokens[0]`:
            if mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden {
                mtpPendingEagleTokens.append(tokens[0])
            }
            let holdLastPairForSnap = (snapCount == N - 1) && (N >= 2)
            let preSnapUpper = holdLastPairForSnap ? (N - 2) : (N - 1)
            for t in 0..<preSnapUpper {
                mtpPendingEagleTokens.append(tokens[t + 1])
                mtpPendingEagleHiddens.append(
                    contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: t * hidden), count: hidden)
                )
            }
            // Drain complete Eagle `(token, hidden)` pairs in one non-evicting `prefillEagleBatch` pass:
            if !mtpPendingEagleTokens.isEmpty
                && mtpPendingEagleHiddens.count >= mtpPendingEagleTokens.count * hidden
            {
                let drainCount = mtpPendingEagleTokens.count
                try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
                    guard let hBase = hBuf.baseAddress else { return }
                    try mtp.prefillEagleBatch(tokens: mtpPendingEagleTokens, targetHiddensPtr: hBase)
                }
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeFirst(drainCount * hidden)
            }
            if holdLastPairForSnap {
                inPlaceSnapMTPCursor = mtp.captureCursorSnapshot()
                let tLast = N - 2
                try mtp.prefillEagleBatch(
                    tokens: [tokens[tLast + 1]],
                    targetHiddensPtr: hiddensPtr.advanced(by: tLast * hidden)
                )
            }
            // Save the final token `(N - 1)`'s hidden state so it pairs with the next prefill chunk's `tokens[0]`
            // OR with the first sampled decode token `bonus`!
            mtpPendingEagleHiddens.append(
                contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: (N - 1) * hidden), count: hidden)
            )
        }

        // Record in-place prefix snapshot at slot `sc - 1` (including exact `inPlaceSnapMTPCursor` at `sc == N - 1`!):
        if let sc = snapCount, let wideCopy = pendingWideCopy {
            let snapMTPCursor = (sc == N - 1) ? inPlaceSnapMTPCursor : nil
            var snapTokens = processedTokenHistory
            snapTokens.append(contentsOf: tokens.prefix(sc))
            let snap = NanoPrefixCacheSnapshot(
                tokenIDs: snapTokens,
                createdAt: Date(),
                ttlSeconds: 1_800,
                isPinned: false,
                finalWideStreamsBF16: wideCopy,
                gdpSnapshots: capturedGDPSnaps,
                sparseOwnedCounts: capturedSparseOwned,
                sparseReplicatedCounts: capturedSparseRep,
                mtpCursor: snapMTPCursor,
                selfContainedSparse: nil,
                selfContainedMTP: nil
            )
            insertPrefixSnapshot(snap)
        }

        if N > 1 {
            let wideBytes = 3 * hidden * 2
            memcpy(
                state.wideStreamsBuf.contents(),
                state.wideStreamsBuf.contents().advanced(by: (N - 1) * wideBytes),
                wideBytes
            )
        }
        processedTokens += N
        processedTokenHistory.append(contentsOf: tokens)
    }

    /// Block-major super-chunk prefill (`M <= 1,024` tokens in sub-chunks of `B = maxChunkTokens`):
    /// Outer loop iterates `for block in 0..<40` and inner loop iterates over sub-chunks `0..<M` inside
    /// `state.superWideStreamsBuf` (`18.0 MiB`). Sub-chunks `0..2` warm all `~500` unique experts of `block`
    /// into `expertSlab` (`L1 = 2,560` slots!), so sub-chunks `3..15` hit **100% in L1 (`0` NVMe reads)** —
    /// slashing cold multi-K prefill SSD I/O by **`12x–15x`** while matching `advancePrefillChunk` bit-for-bit!
    private func advancePrefillSuperChunk(
        tokens: [Int],
        mediaRows: [Float]? = nil,
        mediaStartIndex: Int = 0,
        allowMTP: Bool = true
    ) throws {
        let M = tokens.count
        let B = state.maxChunkTokens
        guard M > 0, M <= NanoSessionState.superPrefillTokens else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid super-chunk size \(M)")
        }
        try flushDeferredFinalTailIfNeeded()
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let wideBytesPerToken = 3 * hidden * 2
        let basePosition = processedTokens
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)

        // 1. Initialize `state.superWideStreamsBuf[0..<M]` sub-chunk by sub-chunk using preallocated `embeddingBatchBuf`:
        var mediaIndex = mediaStartIndex
        var initOffset = 0
        while initOffset < M {
            let N = min(B, M - initOffset)
            let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            for i in 0..<N {
                let tok = tokens[initOffset + i]
                let destination = embPtr.advanced(by: i * hidden)
                if tok == Mistral5NanoVisionEncoder.imageTokenID {
                    if rank == 0 {
                        guard let mediaRows else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "media placeholder without media embeddings on rank 0")
                        }
                        let start = mediaIndex * hidden
                        guard start >= 0, start + hidden <= mediaRows.count else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "media embedding index \(mediaIndex) out of range")
                        }
                        mediaRows.withUnsafeBufferPointer { source in
                            guard let base = source.baseAddress else { return }
                            destination.update(from: base.advanced(by: start), count: hidden)
                        }
                    } else {
                        memset(destination, 0, hidden * MemoryLayout<Float>.stride)
                    }
                    mediaIndex += 1
                } else {
                    try embeddings.writeLocalEmbedding(token: tok, into: destination)
                }
            }
            try allReduceInPlace(buffer: state.embeddingBatchBuf, count: N * hidden, layer: 0xFF, phase: .attention)

            let initCB = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(initCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create super-chunk wide init encoder")
            }
            var tokU = UInt32(N)
            let total = N * hidden
            enc.setComputePipelineState(pipelines.wideInitFromF32PSO)
            enc.setBuffer(state.embeddingBatchBuf, offset: 0, index: 0)
            enc.setBuffer(state.superWideStreamsBuf, offset: initOffset * wideBytesPerToken, index: 1)
            enc.setBytes(&tokU, length: 4, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: (total + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            enc.endEncoding()
            try commitAndWait(initCB, label: "nano.superPrefill.wideInit")
            initOffset += N
        }

        // 2. Block-major execution across all `M` tokens (`for block in 0..<40 { 1 block-wide beginPrefillUnionLoad + subChunks 0..<M }`):
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            // For MoE blocks, compute `[M, 512]` router gate logits across ALL `M` tokens in ONE `gateCB` up front,
            // route all `M` tokens on CPU, and call `experts.beginPrefillUnionLoad` ONCE PER BLOCK (`<= 512` unique experts)!
            // This guarantees ZERO intra-block L1 eviction thrash across sub-chunks `0..31`, streams all misses in ONE
            // monotonic LBA-sorted `F_NOCACHE` burst while GPU runs attention across sub-chunks, and leaves `~1,872` hot
            // decode L1 slots completely untouched!
            var blockRoutings: [Mistral5NanoRouterResult] = []
            var blockMoEOffsets: [Int: UInt64] = [:]
            var pendingBlockNVMeHandle: NVMeAsyncReadHandle?
            var hasBlockWideShardedDown = false
            if case .moe(let moeH) = handles.ffn, let shortW = handles.shortcutWide {
                let shardRows = moeH.shardedDownRows
                let canBlockWideShardDown = (shardRows > 0)
                    && (collectives is Mistral5NanoRingCollectives)
                    && (M * shardRows * 4 <= state.superDownShardBuf.length)
                let gateCB = try makeCommandBuffer()
                var gOff = 0
                while gOff < M {
                    let N = min(B, M - gOff)
                    guard let gEnc = context.makeDecodeComputeEncoder(gateCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill gate encoder")
                    }
                    encodeWideRead(
                        encoder: gEnc,
                        streamsBuffer: state.superWideStreamsBuf,
                        streamsOffset: gOff * wideBytesPerToken,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: N,
                        eps: eps
                    )
                    var rows512: UInt32 = 512
                    var cols3072 = UInt32(hidden)
                    if N > 8 {
                        var tokU = UInt32(N)
                        gEnc.setComputePipelineState(pipelines.gemmBF16B16PSO)
                        gEnc.setBuffer(trunk.buffer, offset: moeH.gateOffset, index: 0)
                        gEnc.setBuffer(state.shortcutNormedBuf, offset: 0, index: 1)
                        gEnc.setBuffer(state.superGateLogitsBuf, offset: gOff * 512 * 4, index: 2)
                        gEnc.setBytes(&rows512, length: 4, index: 3)
                        gEnc.setBytes(&cols3072, length: 4, index: 4)
                        gEnc.setBytes(&tokU, length: 4, index: 5)
                        gEnc.dispatchThreadgroups(
                            MTLSize(width: 512 / 4, height: (N + 15) / 16, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                        )
                        if canBlockWideShardDown {
                            var rowsShard = UInt32(shardRows)
                            gEnc.setComputePipelineState(pipelines.gemmBF16B16PSO)
                            gEnc.setBuffer(trunk.buffer, offset: moeH.downOffset, index: 0)
                            gEnc.setBuffer(state.shortcutNormedBuf, offset: 0, index: 1)
                            gEnc.setBuffer(state.superDownShardBuf, offset: gOff * shardRows * 4, index: 2)
                            gEnc.setBytes(&rowsShard, length: 4, index: 3)
                            gEnc.setBytes(&cols3072, length: 4, index: 4)
                            gEnc.setBytes(&tokU, length: 4, index: 5)
                            gEnc.dispatchThreadgroups(
                                MTLSize(width: (shardRows + 3) / 4, height: (N + 15) / 16, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                        }
                    } else {
                        var localT = 0
                        while localT < N {
                            let subV = min(4, N - localT)
                            var tokV = UInt32(subV)
                            gEnc.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
                            gEnc.setBuffer(trunk.buffer, offset: moeH.gateOffset, index: 0)
                            gEnc.setBuffer(state.shortcutNormedBuf, offset: localT * hidden * 4, index: 1)
                            gEnc.setBuffer(state.superGateLogitsBuf, offset: (gOff + localT) * 512 * 4, index: 2)
                            gEnc.setBytes(&rows512, length: 4, index: 3)
                            gEnc.setBytes(&cols3072, length: 4, index: 4)
                            gEnc.setBytes(&tokV, length: 4, index: 5)
                            gEnc.dispatchThreadgroups(
                                MTLSize(width: 512 / 16, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                            if canBlockWideShardDown {
                                var rowsShard = UInt32(shardRows)
                                gEnc.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
                                gEnc.setBuffer(trunk.buffer, offset: moeH.downOffset, index: 0)
                                gEnc.setBuffer(state.shortcutNormedBuf, offset: localT * hidden * 4, index: 1)
                                gEnc.setBuffer(state.superDownShardBuf, offset: (gOff + localT) * shardRows * 4, index: 2)
                                gEnc.setBytes(&rowsShard, length: 4, index: 3)
                                gEnc.setBytes(&cols3072, length: 4, index: 4)
                                gEnc.setBytes(&tokV, length: 4, index: 5)
                                gEnc.dispatchThreadgroups(
                                    MTLSize(width: (shardRows + 15) / 16, height: 1, depth: 1),
                                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                                )
                            }
                            localT += subV
                        }
                    }
                    gEnc.endEncoding()
                    gOff += N
                }
                try commitAndWait(gateCB, label: "nano.superPrefill.gateAll.\(block.block)")

                if canBlockWideShardDown, let ringColl = collectives as? Mistral5NanoRingCollectives {
                    let blockShardFloats = M * shardRows
                    if state.superDownFullHostBuf.count < worldSize * blockShardFloats {
                        state.superDownFullHostBuf = [Float](repeating: 0, count: worldSize * blockShardFloats)
                    }
                    try state.superDownFullHostBuf.withUnsafeMutableBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: state.superDownShardBuf.contents(),
                            output: rBase,
                            chunkBytes: blockShardFloats * 4,
                            layer: UInt8(clamping: block.block)
                        )
                    }
                    hasBlockWideShardedDown = true
                }

                let allGatesBase = state.superGateLogitsBuf.contents().bindMemory(to: Float.self, capacity: M * 512)
                blockRoutings.reserveCapacity(M)
                var freqByExpert = [Int](repeating: 0, count: 512)
                var weightByExpert = [Float](repeating: 0, count: 512)
                var uniqueSet = Set<Int>()
                uniqueSet.reserveCapacity(min(512, M * 10))
                for t in 0..<M {
                    let r = try Mistral5NanoRouterCPU.routeFromPointer(
                        logitsPtr: allGatesBase.advanced(by: t * 512),
                        biases: moeH.routerBiasesCPU,
                        topKLimit: qualityProfile.prefillActiveExperts,
                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                    )
                    blockRoutings.append(r)
                    for (slotIdx, eid) in r.expertIDs.enumerated() {
                        uniqueSet.insert(eid)
                        freqByExpert[eid] += 1
                        weightByExpert[eid] += r.weights[slotIdx]
                    }
                }
                blockRoutings = Self.pruneSuperPrefillBlockExpertsIfNeeded(
                    routings: blockRoutings,
                    uniqueSet: &uniqueSet,
                    freqByExpert: &freqByExpert,
                    weightByExpert: weightByExpert,
                    maxUniqueExperts: qualityProfile.prefillMaxUniqueExpertsPerBlock
                )
                if let traceRec = v2TraceRecorder {
                    let tailN = ((M - 1) % B) + 1
                    traceRec.recordBatch(
                        blockIndex: block.block,
                        routings: blockRoutings,
                        shortcutFloat32Ptr: nil,
                        tokenCount: M
                    )
                    traceRec.recordShortcutSamplesOnly(
                        blockIndex: block.block,
                        shortcutFloat32Ptr: UnsafePointer(
                            state.shortcutNormedBuf.contents().bindMemory(to: Float.self, capacity: tailN * hidden)
                        ),
                        tokenCount: tailN
                    )
                }
                if let lastRouting = blockRoutings.last {
                    experts.seedLastRouted(block: block.block, expertIDs: lastRouting.expertIDs)
                }
                let uniqueSorted = uniqueSet.sorted()
                let totalMoEBlocks = 28 + (experts.mtpCache == nil && mtpDraftEngine != nil ? 1 : 0)
                let perBlockShieldCap = max(16, min(96, (experts.l1Capacity - 64) / max(1, totalMoEBlocks)))
                let rankedByFreq = uniqueSorted.sorted {
                    if freqByExpert[$0] != freqByExpert[$1] { return freqByExpert[$0] > freqByExpert[$1] }
                    return $0 < $1
                }
                let shieldedIDs = Array(rankedByFreq.prefix(perBlockShieldCap))
                let prepared = try experts.beginPrefillUnionLoad(
                    block: block.block,
                    uniqueSortedExperts: uniqueSorted,
                    shieldedExpertIDs: shieldedIDs
                )
                blockMoEOffsets = prepared.offsets
                pendingBlockNVMeHandle = prepared.handle
            }

            do {
                var subStart = 0
                while subStart < M {
                    let N = min(B, M - subStart)
                    let streamsByteOffset = subStart * wideBytesPerToken
                    let subGlobalStart = basePosition + subStart
                    let isLastSubChunk = (subStart + N == M)

                    let needUnshardedDown = ({
                        if case .moe(let moeH) = handles.ffn { return moeH.shardedDownRows == 0 }
                        return false
                    })()
                    let needPerSubShardedDown = ({
                        if case .moe(let moeH) = handles.ffn {
                            return moeH.shardedDownRows > 0 && !hasBlockWideShardedDown
                        }
                        return false
                    })()

                    if !needUnshardedDown && !needPerSubShardedDown, case .gdp(let gdpH) = handles.attention {
                        // Fused single-CB `wideRead(attentionWide) + GDP(fusedProj + batchScan + wo)` (`-32` `commitAndWait`s/sub-chunk!):
                        _ = try executePrefillGDP(
                            blockIndex: block.block,
                            handles: gdpH,
                            tokens: N,
                            snapshotAfterTokens: nil,
                            prependWideRead: (
                                streamsBuffer: state.superWideStreamsBuf,
                                streamsOffset: streamsByteOffset,
                                readHandles: handles.attentionWide.read,
                                eps: eps
                            )
                        )
                    } else {
                        let readCB = try makeCommandBuffer()
                        guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill wide read encoder")
                        }
                        encodeWideRead(
                            encoder: rEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            readHandles: handles.attentionWide.read,
                            output: state.mixerNormedBuf,
                            tokens: N,
                            eps: eps
                        )
                        if (needUnshardedDown || needPerSubShardedDown), let shortW = handles.shortcutWide {
                            encodeWideRead(
                                encoder: rEnc,
                                streamsBuffer: state.superWideStreamsBuf,
                                streamsOffset: streamsByteOffset,
                                readHandles: shortW,
                                output: state.shortcutNormedBuf,
                                tokens: N,
                                eps: eps
                            )
                        }
                        rEnc.endEncoding()
                        if case .moe(let moeH) = handles.ffn {
                            if needPerSubShardedDown {
                                try encodeNanoBF16GEMM(
                                    commandBuffer: readCB,
                                    weightsOffset: moeH.downOffset,
                                    x: state.shortcutNormedBuf,
                                    y: state.moeDownShardBuf,
                                    rows: moeH.shardedDownRows,
                                    cols: hidden,
                                    tokenCount: N
                                )
                            } else if needUnshardedDown {
                                try encodeNanoBF16GEMM(
                                    commandBuffer: readCB,
                                    weightsOffset: moeH.downOffset,
                                    x: state.shortcutNormedBuf,
                                    y: state.moeLatentPartialBuf,
                                    rows: 768,
                                    cols: hidden,
                                    tokenCount: N
                                )
                            }
                        }
                        try commitAndWait(readCB, label: "nano.superPrefill.read.\(block.block)")

                        switch handles.attention {
                        case .gdp(let gdpH):
                            _ = try executePrefillGDP(
                                blockIndex: block.block,
                                handles: gdpH,
                                tokens: N,
                                snapshotAfterTokens: nil
                            )
                        case .sparse(let sparseH):
                            try executePrefillSparse(
                                blockIndex: block.block,
                                handles: sparseH,
                                startPosition: subGlobalStart,
                                tokens: N
                            )
                        }
                    }

                    var prefillMoERoutings: [Mistral5NanoRouterResult] = []
                    if case .moe(let moeH) = handles.ffn {
                        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                        let allGatesBase = state.superGateLogitsBuf.contents().bindMemory(to: Float.self, capacity: M * 512)
                        if hasBlockWideShardedDown {
                            let shardRows = moeH.shardedDownRows
                            let blockShardFloats = M * shardRows
                            state.superDownFullHostBuf.withUnsafeBufferPointer { gPtr in
                                guard let gBase = gPtr.baseAddress else { return }
                                for r in 0..<worldSize {
                                    let rSrc = gBase.advanced(by: r * blockShardFloats + subStart * shardRows)
                                    for t in 0..<N {
                                        memcpy(
                                            downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                            rSrc.advanced(by: t * shardRows),
                                            shardRows * 4
                                        )
                                    }
                                }
                            }
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + 768),
                                    allGatesBase.advanced(by: (subStart + t) * 512),
                                    512 * 4
                                )
                            }
                        } else if moeH.shardedDownRows > 0 {
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + 768),
                                    allGatesBase.advanced(by: (subStart + t) * 512),
                                    512 * 4
                                )
                            }
                        } else {
                            let downSrc = state.moeLatentPartialBuf.contents().bindMemory(to: Float.self, capacity: N * 768)
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280),
                                    downSrc.advanced(by: t * 768),
                                    768 * 4
                                )
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + 768),
                                    allGatesBase.advanced(by: (subStart + t) * 512),
                                    512 * 4
                                )
                            }
                        }
                        prefillMoERoutings = Array(blockRoutings[subStart..<(subStart + N)])

                        if isLastSubChunk,
                            let amxSpecRouter,
                            ProcessInfo.processInfo.environment["TTDD_NANO_PREFILL_CROSSBLOCK_SPEC"] != "0",
                            let nextIdx = nextMoEBlockIndex[index],
                            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                            let nextShortW = trunk.blocks[nextIdx].shortcutWide
                        {
                            amxSpecRouter.submitPrefillCrossBlockLookahead(
                                wideStreamsPtr: UnsafeRawPointer(
                                    state.superWideStreamsBuf.contents().advanced(by: streamsByteOffset)
                                ),
                                tokenCount: N,
                                nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                                    targetBlockNumber: geometry.blocks[nextIdx].block,
                                    readLogitOffset: nextShortW.readLogit.offset,
                                    normWeightOffset: nextShortW.normWeight.offset,
                                    gateWeightOffset: nextMoEH.gateOffset,
                                    biases: nextMoEH.routerBiasesCPU,
                                    scanCount: 16,
                                    maxPrefetch: 16,
                                    maxInFlightCap: 16
                                )
                            )
                        }
                    }

                    if case .moe(let moeH) = handles.ffn,
                        moeH.shardedDownRows > 0,
                        !hasBlockWideShardedDown,
                        let ringColl = collectives as? Mistral5NanoRingCollectives
                    {
                        let shardRows = moeH.shardedDownRows
                        let chunkFloats = N * shardRows
                        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
                        if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                            let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                            let shardPtr = UnsafePointer(
                                state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                            if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                                state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                            }
                            try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                                guard let gBase = gBuf.baseAddress else { return }
                                try ringColl.allReduceAndGatherInPlace(
                                    reducePointer: reducePtr,
                                    reduceCount: N * hidden,
                                    localShardPointer: shardPtr,
                                    shardCount: chunkFloats,
                                    gatheredOutPointer: gBase,
                                    layer: block.block,
                                    phase: .attention
                                )
                                for r in 0..<worldSize {
                                    let rSrc = gBase.advanced(by: r * chunkFloats)
                                    for t in 0..<N {
                                        memcpy(
                                            downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                            rSrc.advanced(by: t * shardRows),
                                            shardRows * 4
                                        )
                                    }
                                }
                            }
                        } else {
                            try allReduceInPlace(
                                buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                            if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                                state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                            }
                            try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                                guard let rBase = recvRaw.baseAddress else { return }
                                try ringColl.allGatherRaw(
                                    local: state.moeDownShardBuf.contents(),
                                    output: rBase,
                                    chunkBytes: chunkFloats * 4,
                                    layer: UInt8(clamping: block.block)
                                )
                            }
                            state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                                guard let gBase = gPtr.baseAddress else { return }
                                for r in 0..<worldSize {
                                    let rSrc = gBase.advanced(by: r * chunkFloats)
                                    for t in 0..<N {
                                        memcpy(
                                            downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                            rSrc.advanced(by: t * shardRows),
                                            shardRows * 4
                                        )
                                    }
                                }
                            }
                        }
                    } else {
                        try allReduceInPlace(
                            buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .attention)
                    }

                    guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                        let wCB = try makeCommandBuffer()
                        guard let wEnc = context.makeDecodeComputeEncoder(wCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill no-FFN write encoder")
                        }
                        encodeWideWrite(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: handles.attentionWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        wEnc.endEncoding()
                        try commitAndWait(wCB, label: "nano.superPrefill.noFFNWrite.\(block.block)")
                        subStart += N
                        continue
                    }

                    switch ffnHandles {
                    case .dense(let denseH):
                        let dCB = try makeCommandBuffer()
                        guard let wEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill dense write/read encoder")
                        }
                        encodeWideWrite(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: handles.attentionWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        encodeWideRead(
                            encoder: wEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            readHandles: ffnWide.read,
                            output: state.ffnNormedBuf,
                            tokens: N,
                            eps: eps
                        )
                        wEnc.endEncoding()
                        try encodeNanoBF16GEMM(
                            commandBuffer: dCB,
                            weightsOffset: denseH.w1.offset,
                            x: state.ffnNormedBuf,
                            y: state.ffnMidBuf,
                            rows: denseH.localIntermediateSize,
                            cols: hidden,
                            tokenCount: N
                        )
                        guard let aEnc = context.makeDecodeComputeEncoder(dCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill dense act encoder")
                        }
                        encodeClampedReLU2(
                            encoder: aEnc,
                            input: state.ffnMidBuf,
                            output: state.ffnActBuf,
                            count: N * denseH.localIntermediateSize
                        )
                        aEnc.endEncoding()
                        try encodeNanoBF16GEMM(
                            commandBuffer: dCB,
                            weightsOffset: denseH.w2.offset,
                            x: state.ffnActBuf,
                            y: state.blockUpdateBuf,
                            rows: hidden,
                            cols: denseH.localIntermediateSize,
                            tokenCount: N
                        )
                        try commitAndWait(dCB, label: "nano.superPrefill.denseFFN.\(block.block)")

                        try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: block.block, phase: .ffn)

                        let postCB = try makeCommandBuffer()
                        guard let pEnc = context.makeDecodeComputeEncoder(postCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill post-dense write encoder")
                        }
                        encodeWideWrite(
                            encoder: pEnc,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset,
                            update: state.blockUpdateBuf,
                            connHandles: ffnWide,
                            tokens: N,
                            maxForget: maxForget
                        )
                        pEnc.endEncoding()
                        try commitAndWait(postCB, label: "nano.superPrefill.denseWrite.\(block.block)")

                    case .moe(let moeH):
                        // Wait on the block-wide NVMe handle ONLY on sub-chunk 0 (`pendingBlockNVMeHandle` becomes `nil`
                        // after sub-chunk 0 so sub-chunks `1..31` execute at 100% L1 GPU speed with 0 NVMe waits!)!
                        let handleToWait = pendingBlockNVMeHandle
                        pendingBlockNVMeHandle = nil
                        try executePrefillMoE(
                            blockIndex: block.block,
                            attnWide: handles.attentionWide,
                            ffnWide: ffnWide,
                            handles: moeH,
                            tokens: N,
                            tokenRoutings: prefillMoERoutings,
                            slabOffsets: blockMoEOffsets,
                            nvmeHandle: handleToWait,
                            eps: eps,
                            maxForget: maxForget,
                            streamsBuffer: state.superWideStreamsBuf,
                            streamsOffset: streamsByteOffset
                        )
                    }

                    subStart += N
                }
            } catch {
                _ = try? pendingBlockNVMeHandle?.wait()
                throw error
            }
        }

        // 3. If MTP v2 is active, advance `mtpDraftEngine` across all `M` tokens in one non-evicting
        //    `B = 64` vectorized KV-only `prefillEagleBatch` pass (`0` target L1 eviction, `100%` prefix-cache
        //    and full-prompt MTP KV readiness across both `0%` lossless and `1%..5%` tiers!):
        if allowMTP, let mtp = mtpDraftEngine {
            var subStart = 0
            while subStart < M {
                let N = min(B, M - subStart)
                let finalReadCB = try makeCommandBuffer()
                guard let fEnc = context.makeDecodeComputeEncoder(finalReadCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create super-prefill MTP readout encoder")
                }
                encodeWideRead(
                    encoder: fEnc,
                    streamsBuffer: state.superWideStreamsBuf,
                    streamsOffset: subStart * wideBytesPerToken,
                    readHandles: trunk.topLevel.finalReadLogitAndNorm,
                    output: state.mixerNormedBuf,
                    tokens: N,
                    eps: eps
                )
                fEnc.endEncoding()
                try commitAndWait(finalReadCB, label: "nano.superPrefill.mtpFinalHiddens")

                let hiddensPtr = state.mixerNormedBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                if mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden {
                    mtpPendingEagleTokens.append(tokens[subStart])
                }
                for t in 0..<(N - 1) {
                    mtpPendingEagleTokens.append(tokens[subStart + t + 1])
                    mtpPendingEagleHiddens.append(
                        contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: t * hidden), count: hidden)
                    )
                }
                mtpPendingEagleHiddens.append(
                    contentsOf: UnsafeBufferPointer(start: hiddensPtr.advanced(by: (N - 1) * hidden), count: hidden)
                )
                subStart += N
            }
            if !mtpPendingEagleTokens.isEmpty
                && mtpPendingEagleHiddens.count >= mtpPendingEagleTokens.count * hidden
            {
                let drainCount = mtpPendingEagleTokens.count
                try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf in
                    guard let hBase = hBuf.baseAddress else { return }
                    try mtp.prefillEagleBatch(tokens: mtpPendingEagleTokens, targetHiddensPtr: hBase)
                }
                mtpPendingEagleTokens.removeAll(keepingCapacity: true)
                mtpPendingEagleHiddens.removeFirst(drainCount * hidden)
            }
        }

        // 4. Copy final token `(M - 1)`'s wide residual into `state.wideStreamsBuf` slot `0`:
        memcpy(
            state.wideStreamsBuf.contents(),
            state.superWideStreamsBuf.contents().advanced(by: (M - 1) * wideBytesPerToken),
            wideBytesPerToken
        )
        processedTokens += M
        processedTokenHistory.append(contentsOf: tokens)
    }

    private func executePrefillGDP(
        blockIndex: Int,
        handles: NanoGDPHandles,
        tokens N: Int,
        snapshotAfterTokens: Int? = nil,
        prependWideRead: (
            streamsBuffer: MTLBuffer,
            streamsOffset: Int,
            readHandles: NanoWideReadHandles,
            eps: Float
        )? = nil
    ) throws -> (qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])? {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard
            let qConv = state.gdpQConvStates[blockIndex],
            let kConv = state.gdpKConvStates[blockIndex],
            let vConv = state.gdpVConvStates[blockIndex],
            let recState = state.gdpRecurrentStates[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing GDP state for block \(blockIndex)")
        }
        let totalRows = 4_632
        let outDim = 384

        let useBatchedGDPPrefill = ProcessInfo.processInfo.environment["TTDD_NANO_BATCH_GDP_PREFILL"] != "0"

        if let sc = snapshotAfterTokens, sc > 0, sc < N {
            // 2-CB GDP split only on the single final chunk where a prefix snapshot is captured (`sc` tokens -> snapshot -> `N - sc` + `wo` GEMM):
            let cb1 = try makeCommandBuffer()
            if let preRead = prependWideRead {
                guard let rEnc = context.makeDecodeComputeEncoder(cb1) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill GDP preRead encoder")
                }
                encodeWideRead(
                    encoder: rEnc,
                    streamsBuffer: preRead.streamsBuffer,
                    streamsOffset: preRead.streamsOffset,
                    readHandles: preRead.readHandles,
                    output: state.mixerNormedBuf,
                    tokens: N,
                    eps: preRead.eps
                )
                rEnc.endEncoding()
            }
            try encodeNanoBF16GEMM(
                commandBuffer: cb1,
                weightsOffset: handles.fusedProjection.offset,
                x: state.mixerNormedBuf,
                y: state.gdpFusedProjBuf,
                rows: totalRows,
                cols: hidden,
                tokenCount: N
            )
            guard let seq1 = context.makeDecodeComputeEncoder(cb1) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill GDP scan1 encoder")
            }
            if useBatchedGDPPrefill {
                encodeGDPPrefillBatch(
                    encoder: seq1,
                    handles: handles,
                    fusedOffset: 0,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutOffset: 0,
                    steps: sc
                )
            } else {
                for t in 0..<sc {
                    encodeGDPSequenceStep(
                        encoder: seq1,
                        handles: handles,
                        fusedBuffer: state.gdpFusedProjBuf,
                        fusedBaseOffset: t * totalRows * 4,
                        qConvState: qConv,
                        kConvState: kConv,
                        vConvState: vConv,
                        recurrentState: recState,
                        normedOutBuffer: state.gdpNormedBatchBuf,
                        normedOutOffset: t * outDim * 4
                    )
                }
            }
            seq1.endEncoding()
            try commitAndWait(cb1, label: "nano.prefill.gdpSnap1.\(blockIndex)")

            let captured = (
                qConv: Self.copyFloats(qConv, count: qConv.length / 4),
                kConv: Self.copyFloats(kConv, count: kConv.length / 4),
                vConv: Self.copyFloats(vConv, count: vConv.length / 4),
                recurrent: Self.copyFloats(recState, count: recState.length / 4)
            )

            let cb2 = try makeCommandBuffer()
            guard let seq2 = context.makeDecodeComputeEncoder(cb2) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill GDP scan2 encoder")
            }
            if useBatchedGDPPrefill {
                encodeGDPPrefillBatch(
                    encoder: seq2,
                    handles: handles,
                    fusedOffset: sc * totalRows * 4,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutOffset: sc * outDim * 4,
                    steps: N - sc
                )
            } else {
                for t in sc..<N {
                    encodeGDPSequenceStep(
                        encoder: seq2,
                        handles: handles,
                        fusedBuffer: state.gdpFusedProjBuf,
                        fusedBaseOffset: t * totalRows * 4,
                        qConvState: qConv,
                        kConvState: kConv,
                        vConvState: vConv,
                        recurrentState: recState,
                        normedOutBuffer: state.gdpNormedBatchBuf,
                        normedOutOffset: t * outDim * 4
                    )
                }
            }
            seq2.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: cb2,
                weightsOffset: handles.wo.offset,
                x: state.gdpNormedBatchBuf,
                y: state.blockUpdateBuf,
                rows: hidden,
                cols: outDim,
                tokenCount: N
            )
            try commitAndWait(cb2, label: "nano.prefill.gdpSnap2.\(blockIndex)")
            return captured
        }

        // 1. Batched BF16/Q8 GEMM for all `N` tokens on the 4,632-row fused projection,
        //    single-dispatch in-register causal recurrent scan across all `N` tokens on GPU (`0.0`-ULP lossless!),
        //    and batched BF16/Q8 GEMM for `wo` across all `N` tokens — all inside ONE command buffer!
        let cb = try makeCommandBuffer()
        if let preRead = prependWideRead {
            guard let rEnc = context.makeDecodeComputeEncoder(cb) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill GDP preRead encoder")
            }
            encodeWideRead(
                encoder: rEnc,
                streamsBuffer: preRead.streamsBuffer,
                streamsOffset: preRead.streamsOffset,
                readHandles: preRead.readHandles,
                output: state.mixerNormedBuf,
                tokens: N,
                eps: preRead.eps
            )
            rEnc.endEncoding()
        }
        try encodeNanoBF16GEMM(
            commandBuffer: cb,
            weightsOffset: handles.fusedProjection.offset,
            x: state.mixerNormedBuf,
            y: state.gdpFusedProjBuf,
            rows: totalRows,
            cols: hidden,
            tokenCount: N
        )
        guard let seqEnc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill GDP scan encoder")
        }
        if useBatchedGDPPrefill {
            encodeGDPPrefillBatch(
                encoder: seqEnc,
                handles: handles,
                fusedOffset: 0,
                qConvState: qConv,
                kConvState: kConv,
                vConvState: vConv,
                recurrentState: recState,
                normedOutOffset: 0,
                steps: N
            )
        } else {
            for t in 0..<N {
                encodeGDPSequenceStep(
                    encoder: seqEnc,
                    handles: handles,
                    fusedBuffer: state.gdpFusedProjBuf,
                    fusedBaseOffset: t * totalRows * 4,
                    qConvState: qConv,
                    kConvState: kConv,
                    vConvState: vConv,
                    recurrentState: recState,
                    normedOutBuffer: state.gdpNormedBatchBuf,
                    normedOutOffset: t * outDim * 4
                )
            }
        }
        seqEnc.endEncoding()
        try encodeNanoBF16GEMM(
            commandBuffer: cb,
            weightsOffset: handles.wo.offset,
            x: state.gdpNormedBatchBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: outDim,
            tokenCount: N
        )
        try commitAndWait(cb, label: "nano.prefill.gdp.\(blockIndex)")
        return nil
    }

    internal func encodeGDPPrefillBatch(
        encoder: MTLComputeCommandEncoder,
        handles: NanoGDPHandles,
        fusedOffset: Int,
        qConvState: MTLBuffer,
        kConvState: MTLBuffer,
        vConvState: MTLBuffer,
        recurrentState: MTLBuffer,
        normedOutOffset: Int,
        steps: Int
    ) {
        guard steps > 0 else { return }
        var stepsU = UInt32(steps)
        encoder.setComputePipelineState(pipelines.gdpConvPrepBatchPSO)
        encoder.setBuffer(state.gdpFusedProjBuf, offset: fusedOffset, index: 0)
        encoder.setBuffer(qConvState, offset: 0, index: 1)
        encoder.setBuffer(kConvState, offset: 0, index: 2)
        encoder.setBuffer(vConvState, offset: 0, index: 3)
        encoder.setBuffer(trunk.buffer, offset: handles.qConv.offset, index: 4)
        encoder.setBuffer(trunk.buffer, offset: handles.kConv.offset, index: 5)
        encoder.setBuffer(trunk.buffer, offset: handles.vConv.offset, index: 6)
        encoder.setBuffer(trunk.buffer, offset: handles.aLog.offset, index: 7)
        encoder.setBuffer(trunk.buffer, offset: handles.dtBias.offset, index: 8)
        encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 9)
        encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 10)
        encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 11)
        encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 12)
        encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 13)
        encoder.setBytes(&stepsU, length: 4, index: 14)
        encoder.dispatchThreadgroups(
            MTLSize(width: 42, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
        encoder.setComputePipelineState(pipelines.gdpDeltaPrefillBatchPSO)
        encoder.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 0)
        encoder.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 1)
        encoder.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 2)
        encoder.setBuffer(state.gdpDecayBuf, offset: 0, index: 3)
        encoder.setBuffer(state.gdpBetaBuf, offset: 0, index: 4)
        encoder.setBuffer(recurrentState, offset: 0, index: 5)
        encoder.setBuffer(state.gdpFusedProjBuf, offset: fusedOffset, index: 6)
        encoder.setBuffer(trunk.buffer, offset: handles.oNorm.offset, index: 7)
        encoder.setBuffer(state.gdpNormedBatchBuf, offset: normedOutOffset, index: 8)
        encoder.setBytes(&stepsU, length: 4, index: 9)
        encoder.setBytes(&epsVal, length: 4, index: 10)
        encoder.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    internal static func pruneSuperPrefillBlockExpertsIfNeeded(
        routings: [Mistral5NanoRouterResult],
        uniqueSet: inout Set<Int>,
        freqByExpert: inout [Int],
        weightByExpert: [Float],
        maxUniqueExperts: Int
    ) -> [Mistral5NanoRouterResult] {
        guard maxUniqueExperts < 512, uniqueSet.count > maxUniqueExperts else {
            return routings
        }
        let ranked = uniqueSet.sorted {
            if weightByExpert[$0] != weightByExpert[$1] {
                return weightByExpert[$0] > weightByExpert[$1]
            }
            if freqByExpert[$0] != freqByExpert[$1] {
                return freqByExpert[$0] > freqByExpert[$1]
            }
            return $0 < $1
        }
        var allowed = [Bool](repeating: false, count: 512)
        for eid in ranked.prefix(maxUniqueExperts) {
            allowed[eid] = true
        }
        var pruned: [Mistral5NanoRouterResult] = []
        pruned.reserveCapacity(routings.count)
        var newUnique = Set<Int>()
        newUnique.reserveCapacity(maxUniqueExperts + 16)
        var newFreq = [Int](repeating: 0, count: 512)
        let targetScale = Float(Mistral5NanoModelGeometry.routedScale)
        for r in routings {
            guard !r.expertIDs.isEmpty else {
                pruned.append(r)
                continue
            }
            var keptIDs: [Int] = []
            var keptW: [Float] = []
            keptIDs.reserveCapacity(r.expertIDs.count)
            keptW.reserveCapacity(r.weights.count)
            var sum: Float = 0
            for idx in 0..<r.expertIDs.count {
                let eid = r.expertIDs[idx]
                if allowed[eid] {
                    let w = r.weights[idx]
                    keptIDs.append(eid)
                    keptW.append(w)
                    sum += w
                }
            }
            if keptIDs.isEmpty {
                let topEID = r.expertIDs[0]
                keptIDs = [topEID]
                keptW = [targetScale]
            } else if keptIDs.count < r.expertIDs.count && sum > 1e-8 {
                let inv = targetScale / sum
                for i in 0..<keptW.count {
                    keptW[i] *= inv
                }
            }
            for eid in keptIDs {
                newUnique.insert(eid)
                newFreq[eid] += 1
            }
            pruned.append(Mistral5NanoRouterResult(expertIDs: keptIDs, weights: keptW))
        }
        uniqueSet = newUnique
        freqByExpert = newFreq
        return pruned
    }

    private func executePrefillSparse(
        blockIndex: Int,
        handles: NanoSparseHandles,
        startPosition: Int,
        tokens N: Int
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = qualityProfile.dsaWindowTokens
        let anyLong = (startPosition + N) > topK
        guard
            let kvStore = state.sparseKVStores[blockIndex],
            let idxStore = state.sparseIndexerKeys[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing sparse state for block \(blockIndex)")
        }

        // 1. Batched BF16 GEMM across all `N` tokens for `[wq | wk | wv | idx.wk | idx.w_proj]` (1,668 rows)
        //    + (when `anyLong`) batched LayerNorm + `indexer.wq_b` GEMM across all `N` tokens!
        let projCB = try makeCommandBuffer()
        try encodeNanoBF16GEMM(
            commandBuffer: projCB,
            weightsOffset: handles.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            y: state.sparseFusedProjBuf,
            rows: 1_668,
            cols: hidden,
            tokenCount: N
        )
        guard let pEnc = context.makeDecodeComputeEncoder(projCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill sparse prep encoder")
        }
        var totalProjFloats = UInt32(N * 1_668)
        pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        pEnc.setBytes(&totalProjFloats, length: 4, index: 1)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 1_668 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )

        // Pack all `N` tokens' K+V rows (`512` BF16 values/token) in one dispatch!
        var cols512: UInt32 = 512
        var rowsN = UInt32(N)
        var stride1668: UInt32 = 1_668
        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
        pEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&cols512, length: 4, index: 2)
        pEnc.setBytes(&rowsN, length: 4, index: 3)
        pEnc.setBytes(&stride1668, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )

        // Normalize & pack all `N` indexer keys (`128` BF16 values/token) in one batched dispatch!
        var dim128: UInt32 = 128
        var epsLN: Float = 1e-6
        pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
        pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormWeight.offset, index: 1)
        pEnc.setBuffer(trunk.buffer, offset: handles.kNormBias.offset, index: 2)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.setBytes(&rowsN, length: 4, index: 5)
        pEnc.setBytes(&epsLN, length: 4, index: 6)
        pEnc.setBytes(&stride1668, length: 4, index: 7)
        pEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

        pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
        pEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
        pEnc.setBytes(&dim128, length: 4, index: 2)
        pEnc.setBytes(&rowsN, length: 4, index: 3)
        pEnc.setBytes(&dim128, length: 4, index: 4)
        pEnc.dispatchThreadgroups(
            MTLSize(width: (N * 128 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )

        if anyLong {
            var dim3072 = UInt32(hidden)
            pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
            pEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormWeight.offset, index: 1)
            pEnc.setBuffer(trunk.buffer, offset: handles.qInputNormBias.offset, index: 2)
            pEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            pEnc.setBytes(&dim3072, length: 4, index: 4)
            pEnc.setBytes(&rowsN, length: 4, index: 5)
            pEnc.setBytes(&epsLN, length: 4, index: 6)
            pEnc.setBytes(&dim3072, length: 4, index: 7)
            pEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            pEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            pEnc.setBytes(&scaleW, length: 4, index: 1)
            pEnc.setBytes(&cols4, length: 4, index: 2)
            pEnc.setBytes(&rowsN, length: 4, index: 3)
            pEnc.setBytes(&stride1668, length: 4, index: 4)
            pEnc.dispatchThreadgroups(
                MTLSize(width: (N * 4 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
        pEnc.endEncoding()

        if anyLong {
            try encodeNanoBF16GEMM(
                commandBuffer: projCB,
                weightsOffset: handles.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                y: state.sparseIdxQueryBuf,
                rows: 512,
                cols: hidden,
                tokenCount: N
            )
            guard let rEnc = context.makeDecodeComputeEncoder(projCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill idxQ round encoder")
            }
            var qTotal = UInt32(N * 512)
            rEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            rEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            rEnc.setBytes(&qTotal, length: 4, index: 1)
            rEnc.dispatchThreadgroups(
                MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            rEnc.endEncoding()
        }
        try commitAndWait(projCB, label: "nano.prefill.sparseProj.\(blockIndex)")

        // 2. Causal per-position KV append + attention into `state.sparseAttnOutBuf[t * 1024]`,
        //    followed by ONE batched `wo` BF16 GEMM across all `N` tokens!
        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 512)
        let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 128)
        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: N * 1_668)

        // Fast fully-batched 1-CB short-context path when the entire chunk is `<= 2,048` and hot-replicated:
        let entireChunkAllVisible = !anyLong && (kvStore.allVisibleCount == startPosition)
        if entireChunkAllVisible {
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }
            let allVisCB = try makeCommandBuffer()
            guard let aEnc = context.makeDecodeComputeEncoder(allVisCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create batched prefill allVis encoder")
            }
            for t in 0..<N {
                pipelines.encodeCoalescedSparseAttention(
                    encoder: aEnc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: t * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: t * 1_024 * 4,
                    count: startPosition + t + 1,
                    heads: 4,
                    compressionMode: kvStore.compressionMode
                )
            }
            var outTotal = UInt32(N * 1_024)
            aEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            aEnc.setBytes(&outTotal, length: 4, index: 1)
            aEnc.dispatchThreadgroups(
                MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            aEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: allVisCB,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                y: state.blockUpdateBuf,
                rows: hidden,
                cols: 1_024,
                tokenCount: N
            )
            try commitAndWait(allVisCB, label: "nano.prefill.sparseAllVisBatch.\(blockIndex)")
            return
        }

        // Fast fully-batched 1-stage-gather + 1-partial-gather long-context DCP chunk (`startPosition >= 2,048` on production ring):
        if startPosition >= topK, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let visPtr = state.indexerVisCountsBuf.contents().bindMemory(to: UInt32.self, capacity: N)
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                visPtr[t] = UInt32(idxStore.count)
            }
            let maxPossibleKeys = ((startPosition + N + worldSize - 1) / worldSize) + 2
            let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
            let recBytes = candCap * 8 + 1_024 * 4
            let maxKeyCount = idxStore.count
            let subBatchCap = 16
            let strideKeys = ((max(1, maxKeyCount) + 15) & ~15) // 16-float aligned (64-byte aligned for Metal setBuffer offset!)
            if maxKeyCount > 0 {
                try state.ensureIndexerScratchCapacity(
                    device: context.device, keyCount: subBatchCap * strideKeys, context: context)
                var baseT = 0
                while baseT < N {
                    let subN = min(subBatchCap, N - baseT)
                    let sCB = try makeCommandBuffer()
                    guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create batched prefill idxScore encoder")
                    }
                    pipelines.encodeIndexerScoresBatch(
                        encoder: sEnc,
                        queryBuffer: state.sparseIdxQueryBuf,
                        queryOffset: baseT * 512 * 4,
                        fusedProjBuffer: state.sparseFusedProjBuf,
                        fusedProjOffset: baseT * 1_668 * 4,
                        visibleKeyCountsBuffer: state.indexerVisCountsBuf,
                        visibleKeyCountsOffset: baseT * 4,
                        keyStorage: idxStore,
                        scoresBuffer: state.indexerScoresBuf,
                        scoresOffset: 0,
                        maxKeyCount: strideKeys,
                        tokens: subN
                    )
                    sEnc.endEncoding()
                    for subIdx in 0..<subN {
                        let vis = Int(visPtr[baseT + subIdx])
                        if vis > topK {
                            try MetalOps.encodeQSAIndexerSelect(
                                context: context,
                                commandBuffer: sCB,
                                scores: state.indexerScoresBuf,
                                scoresOffset: subIdx * strideKeys * 4,
                                keep: state.indexerKeepBuf,
                                keepOffset: subIdx * strideKeys,
                                visibleKeys: vis,
                                budget: topK,
                                blockRatio: 1
                            )
                        }
                    }
                    try commitAndWait(sCB, label: "nano.prefill.idxSelectBatch.\(blockIndex).\(baseT)")

                    let scoresBase = state.indexerScoresBuf.contents().bindMemory(
                        to: Float.self, capacity: subN * strideKeys)
                    let keepBase = state.indexerKeepBuf.contents().bindMemory(
                        to: UInt8.self, capacity: subN * strideKeys)
                    state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        for subIdx in 0..<subN {
                            let t = baseT + subIdx
                            let vis = Int(visPtr[t])
                            packSparseStageRecord(
                                keyCount: vis,
                                scoresPtr: scoresBase.advanced(by: subIdx * strideKeys),
                                keepPtr: (vis > topK) ? keepBase.advanced(by: subIdx * strideKeys) : nil,
                                localQPtr: fusedBase.advanced(by: t * 1_668),
                                topK: topK,
                                candCap: candCap,
                                into: base.advanced(by: t * recBytes)
                            )
                        }
                    }
                    baseT += subN
                }
            } else {
                state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for t in 0..<N {
                        packSparseStageRecord(
                            keyCount: 0,
                            scoresPtr: nil,
                            keepPtr: nil,
                            localQPtr: fusedBase.advanced(by: t * 1_668),
                            topK: topK,
                            candCap: candCap,
                            into: base.advanced(by: t * recBytes)
                        )
                    }
                }
            }

            // ONE batched `allGatherRaw` for all `N` tokens' candidates + local queries!
            let totalStageBytes = N * recBytes
            try state.dcpStageSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpStageRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase,
                        output: rBase,
                        chunkBytes: totalStageBytes,
                        layer: UInt8(clamping: blockIndex)
                    )
                }
            }

            let partBytes = NanoSessionState.sparsePartialRecordBytes
            let halfStride = kvStore.encodedHalfRowBytes
            let useHotColdSplit = ProcessInfo.processInfo.environment["TTDD_NANO_DCP_HOT_COLD_SPLIT"] != "0"
            // Fast single-CB batched DCP attention when `N <= 4` (`verifyCausalTokens`!) and all `N` positions hit the hot ring (`coldCount == 0`):
            var batchedHotTokens: [(t: Int, localCount: Int)] = []
            var canBatchVerifyDCP = useHotColdSplit && (N <= NanoSessionState.maxVerifyV)
            var gatheredHotKRows = 0
            if canBatchVerifyDCP {
                batchedHotTokens.reserveCapacity(N)
                for t in 0..<N {
                    let qSlotDst = state.sparseGatheredQBuf.contents()
                        .advanced(by: t * 16 * 256 * 4)
                        .bindMemory(to: Float.self, capacity: 16 * 256)
                    state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        unpackSparseStageAndSelectLocalIndices(
                            gatheredBase: rBase,
                            rankStrideBytes: totalStageBytes,
                            slotOffsetBytes: t * recBytes,
                            topK: topK,
                            candCap: candCap,
                            allQueriesDst: qSlotDst
                        )
                    }
                    let localCount = state.dcpLocalIndices.count
                    if localCount == 0 {
                        batchedHotTokens.append((t, 0))
                        continue
                    }
                    if gatheredHotKRows + localCount > NanoSessionState.maxVerifyV * 2_048 {
                        canBatchVerifyDCP = false
                        break
                    }
                    let kRaw = state.sparseGatheredKBF16Buf.contents().advanced(by: gatheredHotKRows * halfStride)
                    let vRaw = state.sparseGatheredVBF16Buf.contents().advanced(by: gatheredHotKRows * halfStride)
                    _ = try kvStore.gatherEncodedHotRowsAndCollectCold(
                        localIndices: state.dcpLocalIndices,
                        keysRawDestination: kRaw,
                        valuesRawDestination: vRaw,
                        coldIndicesOut: &state.dcpColdIndices
                    )
                    if !state.dcpColdIndices.isEmpty {
                        canBatchVerifyDCP = false
                        break
                    }
                    batchedHotTokens.append((t, localCount))
                    gatheredHotKRows += localCount
                }
            }

            if canBatchVerifyDCP && batchedHotTokens.count == N {
                if batchedHotTokens.contains(where: { $0.localCount > 0 }) {
                    let dCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create batched verify DCP attn encoder")
                    }
                    var kvRowBase = 0
                    for item in batchedHotTokens where item.localCount > 0 {
                        pipelines.encodeCoalescedSparseAttention(
                            encoder: dEnc,
                            qBuffer: state.sparseGatheredQBuf,
                            qOffset: item.t * 16 * 256 * 4,
                            keysBuffer: state.sparseGatheredKBF16Buf,
                            valuesBuffer: state.sparseGatheredVBF16Buf,
                            kvByteOffset: kvRowBase * halfStride,
                            scoresBuffer: state.sparseAttnScoresBuf,
                            scoresOffset: item.t * 16 * 2_048 * 4,
                            lseBuffer: state.sparseAttnLSEBuf,
                            lseOffset: item.t * 16 * 4,
                            outBuffer: state.ffnMidBuf,
                            outOffset: item.t * 16 * 256 * 4,
                            count: item.localCount,
                            heads: 16,
                            compressionMode: kvStore.compressionMode
                        )
                        kvRowBase += item.localCount
                    }
                    dEnc.endEncoding()
                    try commitAndWait(dCB, label: "nano.verify.sparseDCPBatch.\(blockIndex)")
                }
                state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                    guard let sendBase = raw.baseAddress else { return }
                    for item in batchedHotTokens {
                        let dst = sendBase.advanced(by: item.t * partBytes)
                        if item.localCount == 0 {
                            memset(dst, 0, 16 * 256 * 4)
                            let negInfBits = (-Float.infinity).bitPattern
                            for h in 0..<16 {
                                dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                            }
                        } else {
                            memcpy(dst, state.ffnMidBuf.contents().advanced(by: item.t * 16 * 256 * 4), 16 * 256 * 4)
                            memcpy(
                                dst.advanced(by: 16 * 256 * 4),
                                state.sparseAttnLSEBuf.contents().advanced(by: item.t * 16 * 4),
                                16 * 4
                            )
                        }
                    }
                }
            } else {
                let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                for t in 0..<N {
                    state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        unpackSparseStageAndSelectLocalIndices(
                            gatheredBase: rBase,
                            rankStrideBytes: totalStageBytes,
                            slotOffsetBytes: t * recBytes,
                            topK: topK,
                            candCap: candCap,
                            allQueriesDst: qDst
                        )
                    }
                    let localCount = state.dcpLocalIndices.count
                    if localCount == 0 {
                        state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                            guard let base = raw.baseAddress else { return }
                            let dst = base.advanced(by: t * partBytes)
                            memset(dst, 0, 16 * 256 * 4)
                            let negInfBits = (-Float.infinity).bitPattern
                            for h in 0..<16 {
                                dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                            }
                        }
                    } else {
                        let kRaw = state.sparseGatheredKBF16Buf.contents()
                        let vRaw = state.sparseGatheredVBF16Buf.contents()
                        let hotCount = useHotColdSplit
                            ? try kvStore.gatherEncodedHotRowsAndCollectCold(
                                localIndices: state.dcpLocalIndices,
                                keysRawDestination: kRaw,
                                valuesRawDestination: vRaw,
                                coldIndicesOut: &state.dcpColdIndices
                            )
                            : 0
                        let coldCount = useHotColdSplit ? state.dcpColdIndices.count : localCount

                        if useHotColdSplit && hotCount > 0 && coldCount > 0 {
                            let dHotCB = try makeCommandBuffer()
                            guard let hEnc = context.makeDecodeComputeEncoder(dHotCB) else {
                                throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP hot attn encoder")
                            }
                            pipelines.encodeCoalescedSparseAttention(
                                encoder: hEnc,
                                qBuffer: state.sparseGatheredQBuf,
                                qOffset: 0,
                                keysBuffer: state.sparseGatheredKBF16Buf,
                                valuesBuffer: state.sparseGatheredVBF16Buf,
                                scoresBuffer: state.sparseAttnScoresBuf,
                                lseBuffer: state.sparseAttnLSEBuf,
                                outBuffer: state.ffnMidBuf,
                                outOffset: 0,
                                count: hotCount,
                                heads: 16,
                                compressionMode: kvStore.compressionMode
                            )
                            hEnc.endEncoding()
                            let hotTicket = context.commitAsyncWithTicket(dHotCB)

                            do {
                                try kvStore.preadEncodedColdRowsParallel(
                                    coldIndices: state.dcpColdIndices,
                                    keysRawDestination: kRaw.advanced(by: hotCount * halfStride),
                                    valuesRawDestination: vRaw.advanced(by: hotCount * halfStride)
                                )
                            } catch {
                                _ = context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dHotCB)
                                throw error
                            }

                            let dColdCB = try makeCommandBuffer()
                            guard let cEnc = context.makeDecodeComputeEncoder(dColdCB) else {
                                _ = context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dHotCB)
                                throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP cold attn encoder")
                            }
                            let coldByteOff = hotCount * halfStride
                            pipelines.encodeCoalescedSparseAttention(
                                encoder: cEnc,
                                qBuffer: state.sparseGatheredQBuf,
                                qOffset: 0,
                                keysBuffer: state.sparseGatheredKBF16Buf,
                                valuesBuffer: state.sparseGatheredVBF16Buf,
                                kvByteOffset: coldByteOff,
                                scoresBuffer: state.sparseAttnColdScoresBuf,
                                lseBuffer: state.sparseAttnColdLSEBuf,
                                outBuffer: state.sparseAttnColdOutBuf,
                                outOffset: 0,
                                count: coldCount,
                                heads: 16,
                                compressionMode: kvStore.compressionMode
                            )
                            cEnc.endEncoding()
                            let coldTicket = context.commitAsyncWithTicket(dColdCB)

                            guard context.waitCompletionTicketFast(hotTicket, fallbackCommandBuffer: dHotCB),
                                context.waitCompletionTicketFast(coldTicket, fallbackCommandBuffer: dColdCB)
                            else {
                                throw Mistral5NanoMetalError.commandFailed(
                                    "nano.prefill.sparseDCPHotCold.\(blockIndex).\(t)")
                            }

                            let hotOutPtr = state.ffnMidBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                            let hotLSEPtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                            let coldOutPtr = state.sparseAttnColdOutBuf.contents().bindMemory(
                                to: Float.self, capacity: 16 * 256)
                            let coldLSEPtr = state.sparseAttnColdLSEBuf.contents().bindMemory(
                                to: Float.self, capacity: 16)
                            state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                guard let base = raw.baseAddress else { return }
                                Self.combineTwoLocalSparsePartials(
                                    hotOut: hotOutPtr,
                                    hotLSE: hotLSEPtr,
                                    coldOut: coldOutPtr,
                                    coldLSE: coldLSEPtr,
                                    into: base.advanced(by: t * partBytes)
                                )
                            }
                        } else {
                            if !useHotColdSplit {
                                try kvStore.gatherEncodedRows(
                                    localIndices: state.dcpLocalIndices,
                                    keysRawDestination: kRaw,
                                    valuesRawDestination: vRaw
                                )
                            } else if coldCount > 0 {
                                try kvStore.preadEncodedColdRowsParallel(
                                    coldIndices: state.dcpColdIndices,
                                    keysRawDestination: kRaw,
                                    valuesRawDestination: vRaw
                                )
                            }

                            let dCB = try makeCommandBuffer()
                            guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                                throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP attn encoder")
                            }
                            pipelines.encodeCoalescedSparseAttention(
                                encoder: dEnc,
                                qBuffer: state.sparseGatheredQBuf,
                                qOffset: 0,
                                keysBuffer: state.sparseGatheredKBF16Buf,
                                valuesBuffer: state.sparseGatheredVBF16Buf,
                                scoresBuffer: state.sparseAttnScoresBuf,
                                lseBuffer: state.sparseAttnLSEBuf,
                                outBuffer: state.ffnMidBuf,
                                outOffset: 0,
                                count: localCount,
                                heads: 16,
                                compressionMode: kvStore.compressionMode
                            )
                            dEnc.endEncoding()
                            try commitAndWait(dCB, label: "nano.prefill.sparseDCP.\(blockIndex).\(t)")

                            state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                guard let base = raw.baseAddress else { return }
                                let dst = base.advanced(by: t * partBytes)
                                memcpy(dst, state.ffnMidBuf.contents(), 16 * 256 * 4)
                                memcpy(dst.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                            }
                        }
                    }
                }
            }

            // ONE batched `allGatherRaw` for all `N` tokens' partials!
            let totalPartBytes = N * partBytes
            try state.dcpPartialSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpPartialRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase,
                        output: rBase,
                        chunkBytes: totalPartBytes,
                        layer: UInt8(clamping: blockIndex)
                    )
                }
            }
            let attnOutBase = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
            state.dcpPartialRecvBuf.withUnsafeBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                for t in 0..<N {
                    combineGatheredSparsePartialsToLocalSlice(
                        gatheredBase: rBase,
                        rankStrideBytes: totalPartBytes,
                        slotOffsetBytes: t * partBytes,
                        roundToBF16: false,
                        into: attnOutBase.advanced(by: t * 1_024)
                    )
                }
            }

            let woCB = try makeCommandBuffer()
            guard let rEnc = context.makeDecodeComputeEncoder(woCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill sparseWO round encoder")
            }
            var outTotal = UInt32(N * 1_024)
            rEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            rEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            rEnc.setBytes(&outTotal, length: 4, index: 1)
            rEnc.dispatchThreadgroups(
                MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            rEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: woCB,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                y: state.blockUpdateBuf,
                rows: hidden,
                cols: 1_024,
                tokenCount: N
            )
            try commitAndWait(woCB, label: "nano.prefill.sparseWO.\(blockIndex)")
            return
        }

        // Straddling boundary (`startPosition < 2048 < startPosition + N`) or mock-collectives fallback:
        let maxKeysInChunk = idxStore.count + (N / worldSize) + 2
        if anyLong && maxKeysInChunk > 0 {
            try state.ensureIndexerScratchCapacity(
                device: context.device, keyCount: maxKeysInChunk, context: context)
        }

        for t in 0..<N {
            let pos = startPosition + t
            let allVis = (pos + 1) <= topK
            let owns = Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize)
            let kvPtr = kvPackBase.advanced(by: t * 512)
            if owns {
                _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
            }
            if allVis {
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }

            if allVis && kvStore.allVisibleCount == pos + 1 {
                let aCB = try makeCommandBuffer()
                guard let aEnc = context.makeDecodeComputeEncoder(aCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill allVis encoder")
                }
                pipelines.encodeCoalescedSparseAttention(
                    encoder: aEnc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: t * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: t * 1_024 * 4,
                    count: pos + 1,
                    heads: 4,
                    compressionMode: kvStore.compressionMode
                )
                aEnc.endEncoding()
                try commitAndWait(aCB, label: "nano.prefill.sparseAllVis.\(blockIndex).\(t)")
                continue
            }

            // Long-context DCP token `t`:
            let keyCount = idxStore.count
            var localCandidates: [Mistral5NanoIndexerCandidate] = []
            if !allVis && keyCount > 0 {
                let sCB = try makeCommandBuffer()
                guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill idxScore encoder")
                }
                pipelines.encodeIndexerScores(
                    encoder: sEnc,
                    queryBuffer: state.sparseIdxQueryBuf,
                    queryOffset: t * 512 * 4,
                    weightsBuffer: state.sparseFusedProjBuf,
                    weightsOffset: (t * 1_668 + 1_664) * 4,
                    keyStorage: idxStore,
                    keyCount: keyCount,
                    scoresBuffer: state.indexerScoresBuf,
                    scoresOffset: 0
                )
                sEnc.endEncoding()
                try MetalOps.encodeQSAIndexerSelect(
                    context: context,
                    commandBuffer: sCB,
                    scores: state.indexerScoresBuf,
                    keep: state.indexerKeepBuf,
                    visibleKeys: keyCount,
                    budget: min(topK, keyCount),
                    blockRatio: 1
                )
                try commitAndWait(sCB, label: "nano.prefill.idxSelect.\(blockIndex).\(t)")

                let scorePtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCount)
                let keepPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCount)
                let budget = min(topK, keyCount)
                localCandidates.reserveCapacity(budget)
                for idx in 0..<keyCount where keepPtr[idx] != 0 {
                    localCandidates.append(
                        Mistral5NanoIndexerCandidate(
                            score: scorePtr[idx],
                            position: Mistral5NanoDCP.globalPosition(localIndex: idx, rank: rank, worldSize: worldSize)
                        ))
                    if localCandidates.count == budget { break }
                }
            }

            let localQuery = Array(UnsafeBufferPointer(start: fusedBase.advanced(by: t * 1_668), count: 1_024))
            let globalTopK: [Int]
            let allQueries: [Float]
            if allVis {
                globalTopK = Array(0...pos)
                allQueries = try collectives.allGatherQueries(localQuery)
            } else {
                let gathered = try collectives.gatherSparseStage(
                    localCandidates: localCandidates,
                    localQuery: localQuery,
                    topK: topK
                )
                globalTopK = gathered.globalTopK
                allQueries = gathered.allQueries
            }

            let localIndices = Mistral5NanoDCP.localize(globalTopK, rank: rank, worldSize: worldSize)
            let localPartial: Mistral5NanoSparsePartial
            if localIndices.isEmpty {
                localPartial = Mistral5NanoSparsePartial(
                    attended: [Float](repeating: 0, count: 16 * 256),
                    lse: [Float](repeating: -Float.infinity, count: 16)
                )
            } else {
                try kvStore.gatherEncodedRows(
                    localIndices: localIndices,
                    keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                    valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                )
                allQueries.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.sparseGatheredQBuf.contents(), base, allQueries.count * 4)
                    }
                }

                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP attn encoder")
                }
                pipelines.encodeCoalescedSparseAttention(
                    encoder: dEnc,
                    qBuffer: state.sparseGatheredQBuf,
                    qOffset: 0,
                    keysBuffer: state.sparseGatheredKBF16Buf,
                    valuesBuffer: state.sparseGatheredVBF16Buf,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.ffnMidBuf,
                    outOffset: 0,
                    count: localIndices.count,
                    heads: 16,
                    compressionMode: kvStore.compressionMode
                )
                dEnc.endEncoding()
                try commitAndWait(dCB, label: "nano.prefill.sparseDCP.\(blockIndex).\(t)")

                let out16Ptr = state.ffnMidBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                let lsePtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                localPartial = Mistral5NanoSparsePartial(
                    attended: Array(UnsafeBufferPointer(start: out16Ptr, count: 16 * 256)),
                    lse: Array(UnsafeBufferPointer(start: lsePtr, count: 16))
                )
            }

            let partials = try collectives.allGatherSparsePartials(localPartial)
            let combined16 = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse),
                headDim: 256
            )
            let localStart = rank * 4 * 256
            let dstPtr = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
                .advanced(by: t * 1_024)
            for i in 0..<1_024 {
                dstPtr[i] = combined16[localStart + i]
            }
        }

        // Batched BF16 rounding + `wo` GEMM across all `N` tokens!
        let woCB = try makeCommandBuffer()
        guard let rEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill sparseWO round encoder")
        }
        var outTotal = UInt32(N * 1_024)
        rEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        rEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
        rEnc.setBytes(&outTotal, length: 4, index: 1)
        rEnc.dispatchThreadgroups(
            MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        rEnc.endEncoding()
        try encodeNanoBF16GEMM(
            commandBuffer: woCB,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 1_024,
            tokenCount: N
        )
        try commitAndWait(woCB, label: "nano.prefill.sparseWO.\(blockIndex)")
    }

    internal func executePrefillMoE(
        blockIndex: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWide: NanoWideConnectionHandles,
        handles: NanoMoEFFNHandles,
        tokens N: Int,
        tokenRoutings: [Mistral5NanoRouterResult],
        slabOffsets: [Int: UInt64],
        nvmeHandle: NVMeAsyncReadHandle?,
        eps: Float,
        maxForget: Float,
        streamsBuffer: MTLBuffer? = nil,
        streamsOffset: Int = 0
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var tokN = UInt32(N)
        var stride1280: UInt32 = 1_280

        // 1. Attention wide write + FFN wide read + Shared expert (`w1`, ReLU2, `w2`) run on GPU
        //    while any remaining background `NVMeSliceReader` DMA finishes!
        let prepCB = try makeCommandBuffer()
        guard let wEnc = context.makeDecodeComputeEncoder(prepCB) else {
            _ = try? nvmeHandle?.wait()
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill MoE wide encoder")
        }
        encodeWideWrite(
            encoder: wEnc,
            streamsBuffer: streamsBuffer,
            streamsOffset: streamsOffset,
            update: state.blockUpdateBuf,
            connHandles: attnWide,
            tokens: N,
            maxForget: maxForget
        )
        encodeWideRead(
            encoder: wEnc,
            streamsBuffer: streamsBuffer,
            streamsOffset: streamsOffset,
            readHandles: ffnWide.read,
            output: state.ffnNormedBuf,
            tokens: N,
            eps: eps
        )
        wEnc.endEncoding()

        try encodeNanoBF16GEMM(
            commandBuffer: prepCB,
            weightsOffset: handles.sharedW1.offset,
            x: state.ffnNormedBuf,
            y: state.ffnMidBuf,
            rows: handles.sharedIntermediateSize,
            cols: hidden,
            tokenCount: N
        )
        guard let actEnc = context.makeDecodeComputeEncoder(prepCB) else {
            _ = try? nvmeHandle?.wait()
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill shared act encoder")
        }
        encodeClampedReLU2(
            encoder: actEnc,
            input: state.ffnMidBuf,
            output: state.ffnActBuf,
            count: N * handles.sharedIntermediateSize
        )
        actEnc.endEncoding()
        try encodeNanoBF16GEMM(
            commandBuffer: prepCB,
            weightsOffset: handles.sharedW2.offset,
            x: state.ffnActBuf,
            y: state.moeSharedOutBuf,
            rows: hidden,
            cols: handles.sharedIntermediateSize,
            tokenCount: N
        )
        let prepTicket = context.commitAsyncWithTicket(prepCB)

        // 2. While `prepCB` runs on GPU, sort `N * 10` assignments expert-major on CPU and build
        //    `NanoPrefillUniqueExpertSlice` spans (`<= 512`) for 4-token-tiled MXFP4 execution!
        struct TaggedAssign {
            let expertID: Int
            let token: Int
            let slot: Int
            let assign: NanoPrefillExpertAssignment
        }
        var tagged: [TaggedAssign] = []
        tagged.reserveCapacity(N * 10)
        for t in 0..<N {
            let r = tokenRoutings[t]
            let rCount = min(10, r.expertIDs.count)
            for slot in 0..<rCount {
                let eid = r.expertIDs[slot]
                let wt = r.weights[slot]
                guard let slabOff = slabOffsets[eid] else {
                    _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
                    _ = try? nvmeHandle?.wait()
                    throw Mistral5NanoMetalError.invalidBuffer("missing slab offset for expert \(eid)")
                }
                tagged.append(
                    TaggedAssign(
                        expertID: eid,
                        token: t,
                        slot: slot,
                        assign: NanoPrefillExpertAssignment(
                            slabByteOffset: slabOff,
                            tokenIndex: UInt32(t),
                            routingWeight: wt
                        )))
            }
        }
        tagged.sort {
            if $0.expertID != $1.expertID { return $0.expertID < $1.expertID }
            if $0.token != $1.token { return $0.token < $1.token }
            return $0.slot < $1.slot
        }

        let assignDst = state.moePrefillAssignsBuf.contents().bindMemory(
            to: NanoPrefillExpertAssignment.self, capacity: N * 10)
        let indexDst = state.moePrefillAssignIdxBuf.contents().bindMemory(
            to: UInt32.self, capacity: N * 10)
        if tagged.count < N * 10 {
            for i in 0..<(N * 10) {
                indexDst[i] = UInt32.max
            }
        }
        let sliceDst = state.moePrefillSlicesBuf.contents().bindMemory(
            to: NanoPrefillUniqueExpertSlice.self, capacity: 512)

        var uniqueSliceCount = 0
        var runStart = 0
        for (sortedIdx, item) in tagged.enumerated() {
            assignDst[sortedIdx] = item.assign
            indexDst[item.token * 10 + item.slot] = UInt32(sortedIdx)
            if sortedIdx + 1 == tagged.count || tagged[sortedIdx + 1].expertID != item.expertID {
                sliceDst[uniqueSliceCount] = NanoPrefillUniqueExpertSlice(
                    slabByteOffset: item.assign.slabByteOffset,
                    assignStart: UInt32(runStart),
                    assignCount: UInt32(sortedIdx - runStart + 1)
                )
                uniqueSliceCount += 1
                runStart = sortedIdx + 1
            }
        }

        do {
            if let handle = nvmeHandle {
                try handle.wait()
            }
        } catch {
            _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
            throw error
        }

        // 3. Dispatch 4-token-tiled expert-major MXFP4 W1 + zero-barrier `2.0 KiB`-SRAM direct-LUT W2!
        let expCB = try makeCommandBuffer()
        guard let eEnc = context.makeDecodeComputeEncoder(expCB) else {
            _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill MXFP4 encoder")
        }
        var numSlices = UInt32(uniqueSliceCount)
        let fastTiledEnv = ProcessInfo.processInfo.environment["TTDD_NANO_FAST_TILED_W2"]
        let useCanonicalW2Accum: Bool
        if let fastTiledEnv {
            useCanonicalW2Accum = (fastTiledEnv != "1")
        } else {
            // `0%` lossless keeps canonical token-major W2 accumulation; `1%..5%` tiers automatically enable
            // expert-major tiled `nano_mxfp4_prefill_w2_by_expert` (`up to 4x` lower prefill MXFP4 DRAM reads!)!
            useCanonicalW2Accum = (qualityProfile.tierPercent == 0)
        }
        if uniqueSliceCount > 0 {
            eEnc.setComputePipelineState(pipelines.mxfp4PrefillW1PSO)
            eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            eEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
            eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
            eEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
            eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
            eEnc.setBytes(&numSlices, length: 4, index: 5)
            eEnc.setBytes(&stride1280, length: 4, index: 6)
            eEnc.dispatchThreadgroups(
                MTLSize(width: 64, height: uniqueSliceCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            if !useCanonicalW2Accum {
                eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ByExpertPSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 3)
                eEnc.setBytes(&numSlices, length: 4, index: 4)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 768 / 4, height: uniqueSliceCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
        }
        if useCanonicalW2Accum {
            eEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
            eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
            eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
            eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
            eEnc.setBuffer(state.moeLatentPartialBuf, offset: 0, index: 4)
            eEnc.setBytes(&tokN, length: 4, index: 5)
            eEnc.dispatchThreadgroups(
                MTLSize(width: 48, height: N, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ReduceTokensPSO)
            eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 0)
            eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 1)
            eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 2)
            eEnc.setBuffer(state.moeLatentPartialBuf, offset: 0, index: 3)
            eEnc.setBytes(&tokN, length: 4, index: 4)
            eEnc.dispatchThreads(
                MTLSize(width: 768, height: N, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1)
            )
        }
        eEnc.endEncoding()
        try commitAndWait(expCB, label: "nano.prefill.routed.\(blockIndex)")
        guard context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB) else {
            throw Mistral5NanoMetalError.commandFailed("prefill shared MoE CB failed on block \(blockIndex)")
        }

        // Pack `[N * 768 latent | N * 3072 shared]` into `moeCombinedReduceBuf` and perform ONE batched all-reduce!
        let combPtr = state.moeCombinedReduceBuf.contents()
        let latBytes = N * 768 * 4
        let shBytes = N * hidden * 4
        memcpy(combPtr, state.moeLatentPartialBuf.contents(), latBytes)
        memcpy(combPtr.advanced(by: latBytes), state.moeSharedOutBuf.contents(), shBytes)
        try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: N * 3_840, layer: blockIndex, phase: .ffn)

        // 4. Batched latent RMSNorm + `up` BF16 GEMM (`768` sharded rows + ring gather OR `3,072` replicated rows) + add shared + wide residual write (`N` tokens)!
        if handles.shardedUpRows > 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let shardRows = handles.shardedUpRows
            let chunkFloats = N * shardRows
            let upCB = try makeCommandBuffer()
            guard let nEnc = context.makeDecodeComputeEncoder(upCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill sharded MoE norm encoder")
            }
            var dim768: UInt32 = 768
            var epsVal = eps
            nEnc.setComputePipelineState(pipelines.rmsNormBatchPSO)
            nEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
            nEnc.setBuffer(trunk.buffer, offset: handles.latentNorm.offset, index: 1)
            nEnc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
            nEnc.setBytes(&dim768, length: 4, index: 3)
            nEnc.setBytes(&tokN, length: 4, index: 4)
            nEnc.setBytes(&epsVal, length: 4, index: 5)
            nEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            nEnc.endEncoding()
            try encodeNanoBF16GEMM(
                commandBuffer: upCB,
                weightsOffset: handles.up.offset,
                x: state.moeLatentNormedBuf,
                y: state.moeUpShardBuf,
                rows: shardRows,
                cols: 768,
                tokenCount: N
            )
            try commitAndWait(upCB, label: "nano.prefill.moeUpShard.\(blockIndex)")

            if state.moeUpGatherHostBuf.count < worldSize * chunkFloats {
                state.moeUpGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
            }
            try state.moeUpGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(
                    local: state.moeUpShardBuf.contents(),
                    output: rBase,
                    chunkBytes: chunkFloats * 4,
                    layer: UInt8(clamping: blockIndex)
                )
            }
            let upDst = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            state.moeUpGatherHostBuf.withUnsafeBufferPointer { gPtr in
                guard let gBase = gPtr.baseAddress else { return }
                for r in 0..<worldSize {
                    let rSrc = gBase.advanced(by: r * chunkFloats)
                    for t in 0..<N {
                        memcpy(
                            upDst.advanced(by: t * hidden + r * shardRows),
                            rSrc.advanced(by: t * shardRows),
                            shardRows * 4
                        )
                    }
                }
            }

            let finCB = try makeCommandBuffer()
            guard let fEnc = context.makeDecodeComputeEncoder(finCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create prefill sharded MoE finish encoder")
            }
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: fEnc,
                dst: state.blockUpdateBuf,
                src: state.moeCombinedReduceBuf,
                srcOffset: latBytes,
                count: N * hidden
            )
            encodeWideWrite(
                encoder: fEnc,
                streamsBuffer: streamsBuffer,
                streamsOffset: streamsOffset,
                update: state.blockUpdateBuf,
                connHandles: ffnWide,
                tokens: N,
                maxForget: maxForget
            )
            fEnc.endEncoding()
            try commitAndWait(finCB, label: "nano.prefill.moeFinish.\(blockIndex)")
            return
        }

        let finCB = try makeCommandBuffer()
        guard let nEnc = context.makeDecodeComputeEncoder(finCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill MoE norm encoder")
        }
        var dim768: UInt32 = 768
        var epsVal = eps
        nEnc.setComputePipelineState(pipelines.rmsNormBatchPSO)
        nEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
        nEnc.setBuffer(trunk.buffer, offset: handles.latentNorm.offset, index: 1)
        nEnc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
        nEnc.setBytes(&dim768, length: 4, index: 3)
        nEnc.setBytes(&tokN, length: 4, index: 4)
        nEnc.setBytes(&epsVal, length: 4, index: 5)
        nEnc.dispatchThreadgroups(MTLSize(width: N, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        nEnc.endEncoding()

        try encodeNanoBF16GEMM(
            commandBuffer: finCB,
            weightsOffset: handles.up.offset,
            x: state.moeLatentNormedBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 768,
            tokenCount: N
        )
        guard let fEnc = context.makeDecodeComputeEncoder(finCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill MoE finish encoder")
        }
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: fEnc,
            dst: state.blockUpdateBuf,
            src: state.moeCombinedReduceBuf,
            srcOffset: latBytes,
            count: N * hidden
        )
        encodeWideWrite(
            encoder: fEnc,
            streamsBuffer: streamsBuffer,
            streamsOffset: streamsOffset,
            update: state.blockUpdateBuf,
            connHandles: ffnWide,
            tokens: N,
            maxForget: maxForget
        )
        fEnc.endEncoding()
        try commitAndWait(finCB, label: "nano.prefill.moeFinish.\(blockIndex)")
    }

    // MARK: - Low-Level Metal & Collective Helpers

    internal func makeCommandBuffer() throws -> MTLCommandBuffer {
        let cb = useUnretainedCB
            ? context.commandQueue.makeCommandBufferWithUnretainedReferences()
            : context.commandQueue.makeCommandBuffer()
        guard let cb else {
            throw Mistral5NanoMetalError.commandFailed("cannot create Nano command buffer")
        }
        return cb
    }

    internal func commitAndWait(_ cb: MTLCommandBuffer, label: String) throws {
        try Mistral5NanoCommandWait.commitAndSpin(cb, context: context, failure: label)
        if profileEnabled {
            cb.waitUntilCompleted()
        }
    }

    internal func encodeNanoBF16GEMM(
        commandBuffer: MTLCommandBuffer,
        weightsOffset: Int,
        x: MTLBuffer,
        y: MTLBuffer,
        rows M: Int,
        cols K: Int,
        tokenCount N: Int
    ) throws {
        if trunk.isInlineQ8Offset(weightsOffset) {
            if N == 1 {
                try MetalOps.encodeInlineQ8GEMV(
                    context: context,
                    commandBuffer: commandBuffer,
                    tiles: trunk.buffer,
                    tilesOffset: weightsOffset,
                    x: x,
                    xOffset: 0,
                    y: y,
                    yOffset: 0,
                    rows: M,
                    cols: K
                )
            } else if N <= 4
                && (K & 63) == 0 && (x.length >= N * K * 4) && (weightsOffset & 3) == 0
                && ProcessInfo.processInfo.environment["TTDD_NANO_Q8_FAST_KERNELS"] != "0"
            {
                guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create batch4 Q8 fast GEMM encoder")
                }
                var rowsU = UInt32(M)
                var colsU = UInt32(K)
                var tokU = UInt32(N)
                enc.setComputePipelineState(pipelines.gemmQ8Batch4FastPSO)
                enc.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                enc.setBuffer(x, offset: 0, index: 1)
                enc.setBuffer(y, offset: 0, index: 2)
                enc.setBytes(&rowsU, length: 4, index: 3)
                enc.setBytes(&colsU, length: 4, index: 4)
                enc.setBytes(&tokU, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                enc.endEncoding()
            } else if N > 8
                && (K & 63) == 0 && (weightsOffset & 3) == 0
                && ProcessInfo.processInfo.environment["TTDD_NANO_Q8_FAST_KERNELS"] != "0"
            {
                guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create b16 Q8 fast GEMM encoder")
                }
                var rowsU = UInt32(M)
                var colsU = UInt32(K)
                var tokU = UInt32(N)
                enc.setComputePipelineState(pipelines.gemmQ8B16FastPSO)
                enc.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                enc.setBuffer(x, offset: 0, index: 1)
                enc.setBuffer(y, offset: 0, index: 2)
                enc.setBytes(&rowsU, length: 4, index: 3)
                enc.setBytes(&colsU, length: 4, index: 4)
                enc.setBytes(&tokU, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: (M + 3) / 4, height: (N + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                enc.endEncoding()
            } else {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context,
                    commandBuffer: commandBuffer,
                    tiles: trunk.buffer,
                    tilesOffset: weightsOffset,
                    x: x,
                    xOffset: 0,
                    y: y,
                    yOffset: 0,
                    rows: M,
                    cols: K,
                    tokenCount: N
                )
            }
            return
        }
        if N >= 1 && N <= NanoSessionState.maxVerifyV && K <= 6_144 && (K & 3) == 0 && (weightsOffset & 7) == 0 {
            guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create batch4 BF16 GEMM encoder")
            }
            dispatchVerifyBatchBF16(
                encoder: enc,
                weightsOffset: weightsOffset,
                x: x,
                y: y,
                rows: M,
                cols: K,
                tokens: N
            )
            enc.endEncoding()
            return
        }
        if N > 8 && ProcessInfo.processInfo.environment["TTDD_NANO_GEMM_B16"] != "0" {
            guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create b16 BF16 GEMM encoder")
            }
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            var tokU = UInt32(N)
            enc.setComputePipelineState(pipelines.gemmBF16B16PSO)
            enc.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            enc.setBuffer(x, offset: 0, index: 1)
            enc.setBuffer(y, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.setBytes(&tokU, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (M + 3) / 4, height: (N + 15) / 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            return
        }
        if ProcessInfo.processInfo.environment["TTDD_NANO_TILED32_GEMM"] != "1" {
            try MetalOps.encodeBF16GEMM(
                context: context,
                commandBuffer: commandBuffer,
                weights: trunk.buffer,
                weightsOffset: weightsOffset,
                x: x,
                y: y,
                rows: M,
                cols: K,
                tokenCount: N
            )
            return
        }
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create tiled32 BF16 GEMM encoder")
        }
        var rowsU = UInt32(M)
        var colsU = UInt32(K)
        var tokU = UInt32(N)
        enc.setComputePipelineState(pipelines.gemmBF16Tiled32PSO)
        enc.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(y, offset: 0, index: 2)
        enc.setBytes(&rowsU, length: 4, index: 3)
        enc.setBytes(&colsU, length: 4, index: 4)
        enc.setBytes(&tokU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (M + 3) / 4, height: (N + 31) / 32, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    internal func encodeWideInit(tokens: Int, into cb: MTLCommandBuffer) throws {
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create wide init encoder")
        }
        var tokU = UInt32(tokens)
        let total = tokens * Mistral5NanoModelGeometry.hiddenSize
        enc.setComputePipelineState(pipelines.wideInitFromF32PSO)
        enc.setBuffer(state.embeddingBatchBuf, offset: 0, index: 0)
        enc.setBuffer(state.wideStreamsBuf, offset: 0, index: 1)
        enc.setBytes(&tokU, length: 4, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: (total + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    internal func dispatchNanoBF16GEMV(
        encoder: MTLComputeCommandEncoder,
        weightsOffset: Int,
        x: MTLBuffer,
        xOffset: Int,
        y: MTLBuffer,
        yOffset: Int,
        rows M: Int,
        cols K: Int
    ) {
        if trunk.isInlineQ8Offset(weightsOffset) {
            MetalOps.dispatchInlineQ8GEMV(
                context: context,
                encoder: encoder,
                tiles: trunk.buffer,
                tilesOffset: weightsOffset,
                x: x,
                xOffset: xOffset,
                y: y,
                yOffset: yOffset,
                rows: M,
                cols: K
            )
            return
        }
        if K <= 1_024 && (K & 3) == 0 && M >= 64
            && (xOffset & 15) == 0 && (weightsOffset & 7) == 0
            && ProcessInfo.processInfo.environment["TTDD_NANO_BF16_SMALLK"] != "0"
        {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            encoder.setComputePipelineState(pipelines.gemvBF16SmallKPSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        if K > 1_024 && K <= 3_072 && (K & 3) == 0 && M >= 32
            && (xOffset & 15) == 0 && (weightsOffset & 7) == 0
            && useBF16WideK8
        {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            encoder.setComputePipelineState(pipelines.gemvBF16WideK8PSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        // All `K > 1024` (`K == 3072`) Nano GEMV inputs EXCEPT `state.ffnActBuf` (`clampedReLU2` output into `dense.w2`)
        // are BF16-rounded (`nano_round_bf16_f32`), so `6.0 KiB` `threadgroup ushort sx[3072]` (`5` TGs/core = `2.5x` AGX occupancy!)
        // is 0.0-ULP lossless on every BF16-rounded input while `dense.w2` preserves full FP32 `ffnActBuf` precision!
        if K > 1_024 && K <= 3_072 && (K & 3) == 0
            && (xOffset & 15) == 0 && (weightsOffset & 7) == 0
            && x !== state.ffnActBuf
            && ProcessInfo.processInfo.environment["TTDD_NANO_BF16_SX6K"] != "0"
        {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            if M >= 1_024 && ProcessInfo.processInfo.environment["TTDD_NANO_BF16_SX6K_R8"] != "0" {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
                encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            if M >= 32 {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KPSO)
                encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
        }
        if K <= 3_072 && M >= 32 && ProcessInfo.processInfo.environment["TTDD_NANO_BF16_SX"] != "0" {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            encoder.setComputePipelineState(pipelines.gemvBF16SXPSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        MetalOps.dispatchBF16GEMV(
            context: context,
            encoder: encoder,
            weights: trunk.buffer,
            weightsOffset: weightsOffset,
            x: x,
            xOffset: xOffset,
            y: y,
            yOffset: yOffset,
            rows: M,
            cols: K
        )
    }

    @inline(__always)
    private func dispatchMXFP4W1(
        encoder: MTLComputeCommandEncoder,
        descriptorsBuf: MTLBuffer,
        count: Int
    ) {
        var xStride: UInt32 = 1_280
        var countU = UInt32(count)
        let pso: MTLComputePipelineState
        let tgCount: Int
        if useDirectLUTMXFP4 {
            pso = pipelines.mxfp4SlabW1DirectLUTPSO
            tgCount = 64
        } else if useFastMXFP4 {
            pso = pipelines.mxfp4SlabW1FastPSO
            tgCount = 128
        } else {
            pso = pipelines.mxfp4SlabW1PSO
            tgCount = 64
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(experts.expertSlab, offset: 0, index: 0)
        encoder.setBuffer(descriptorsBuf, offset: 0, index: 1)
        encoder.setBuffer(state.moeDownGateBuf, offset: 0, index: 2)
        encoder.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
        encoder.setBytes(&xStride, length: 4, index: 4)
        encoder.setBytes(&countU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tgCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    @inline(__always)
    private func dispatchMXFP4W2Reduce(
        encoder: MTLComputeCommandEncoder,
        descriptorsBuf: MTLBuffer,
        count: Int = 10
    ) {
        var countU = UInt32(count)
        let pso: MTLComputePipelineState
        let tgCount: Int
        if useDirectLUTMXFP4 {
            pso = pipelines.mxfp4SlabW2DirectLUTPSO
            tgCount = 48
        } else if useFastMXFP4 {
            pso = pipelines.mxfp4SlabW2FastPSO
            tgCount = 96
        } else {
            pso = pipelines.mxfp4SlabW2ReducePSO
            tgCount = 48
        }
        encoder.setComputePipelineState(pso)
        encoder.setBuffer(experts.expertSlab, offset: 0, index: 0)
        encoder.setBuffer(descriptorsBuf, offset: 0, index: 1)
        encoder.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
        encoder.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
        encoder.setBytes(&countU, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: tgCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private func makePreEncodedRoutedOnlyCB(
        descriptors: [NanoMXFP4SliceDescriptor],
        includeAllW1: Bool
    ) throws -> MTLCommandBuffer {
        descriptors.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
            }
        }
        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create routed-only MoE encoder")
        }
        if includeAllW1 {
            dispatchMXFP4W1(encoder: enc, descriptorsBuf: state.moeDescriptorsBuf, count: descriptors.count)
        }
        dispatchMXFP4W2Reduce(encoder: enc, descriptorsBuf: state.moeDescriptorsBuf, count: descriptors.count)
        enc.endEncoding()
        return cb
    }

    private func makeLatentNormAndUpCB(
        moeH: NanoMoEFFNHandles,
        eps: Float
    ) throws -> MTLCommandBuffer {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create latentNorm+up encoder")
        }
        var dim768: UInt32 = 768
        var tok1: UInt32 = 1
        var epsVal = eps
        enc.setComputePipelineState(pipelines.rmsNormBatchPSO)
        enc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
        enc.setBuffer(trunk.buffer, offset: moeH.latentNorm.offset, index: 1)
        enc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
        enc.setBytes(&dim768, length: 4, index: 3)
        enc.setBytes(&tok1, length: 4, index: 4)
        enc.setBytes(&epsVal, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        let upRows = moeH.shardedUpRows > 0 ? moeH.shardedUpRows : hidden
        let upOutBuf = moeH.shardedUpRows > 0 ? state.moeUpShardBuf : state.blockUpdateBuf
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: moeH.up.offset,
            x: state.moeLatentNormedBuf,
            xOffset: 0,
            y: upOutBuf,
            yOffset: 0,
            rows: upRows,
            cols: 768
        )
        enc.endEncoding()
        return cb
    }

    private func makePreEncodedHitMoECB(
        blockIndex: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWide: NanoWideConnectionHandles,
        moeH: NanoMoEFFNHandles,
        moeBatch: NanoPreparedMoEBatch,
        eps: Float,
        maxForget: Float,
        includeRoutedMXFP4: Bool? = nil
    ) throws -> NanoPreEncodedMoE {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let encodeRouted = includeRoutedMXFP4 ?? (!useOverlapLatentAR)
        if encodeRouted {
            moeBatch.descriptors.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
            }
        }
        let hitCB = try makeCommandBuffer()
        guard let firstEnc = context.makeDecodeComputeEncoder(hitCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create fused hit MoE encoder")
        }
        let specProbe = encodeFusedAttnWriteFFNReadAndSpecRouter(
            afterBlockIndex: blockIndex,
            attnWide: attnWide,
            ffnWideRead: ffnWide.read,
            encoder: firstEnc,
            eps: eps,
            maxForget: maxForget
        )
        let specTicket: UInt64?
        let hEnc: MTLComputeCommandEncoder
        if useEarlySpecSignal && specProbe != nil {
            firstEnc.endEncoding()
            specTicket = context.encodeHitMoEReadySignal(into: hitCB)
            guard let secondEnc = context.makeDecodeComputeEncoder(hitCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create post-spec hit MoE encoder")
            }
            hEnc = secondEnc
        } else {
            specTicket = nil
            hEnc = firstEnc
        }
        dispatchNanoBF16GEMV(
            encoder: hEnc,
            weightsOffset: moeH.sharedW1.offset,
            x: state.ffnNormedBuf,
            xOffset: 0,
            y: state.ffnMidBuf,
            yOffset: 0,
            rows: moeH.sharedIntermediateSize,
            cols: hidden
        )
        encodeClampedReLU2(
            encoder: hEnc,
            input: state.ffnMidBuf,
            output: state.ffnActBuf,
            count: moeH.sharedIntermediateSize
        )
        dispatchNanoBF16GEMV(
            encoder: hEnc,
            weightsOffset: moeH.sharedW2.offset,
            x: state.ffnActBuf,
            xOffset: 0,
            y: state.moeCombinedReduceBuf,
            yOffset: 768 * 4,
            rows: hidden,
            cols: moeH.sharedIntermediateSize
        )
        if encodeRouted {
            dispatchMXFP4W1(
                encoder: hEnc,
                descriptorsBuf: state.moeDescriptorsBuf,
                count: moeBatch.descriptors.count
            )
            dispatchMXFP4W2Reduce(
                encoder: hEnc,
                descriptorsBuf: state.moeDescriptorsBuf,
                count: moeBatch.descriptors.count
            )
        }
        hEnc.endEncoding()
        return NanoPreEncodedMoE(cb: hitCB, probe: specProbe, specTicket: specTicket)
    }

    private func makePreEncodedWave1MoECB(
        blockIndex: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWide: NanoWideConnectionHandles,
        moeH: NanoMoEFFNHandles,
        moeBatch: NanoPreparedMoEBatch,
        eps: Float,
        maxForget: Float
    ) throws -> NanoPreEncodedMoE {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let readyCount = moeBatch.readyW1Descriptors.count
        if readyCount > 0 {
            moeBatch.readyW1Descriptors.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(state.moeReadyDescriptorsBuf.contents(), base, raw.count)
                }
            }
        }
        let sharedCB = try makeCommandBuffer()
        guard let firstEnc = context.makeDecodeComputeEncoder(sharedCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create shared MoE encoder")
        }
        let specProbe = encodeFusedAttnWriteFFNReadAndSpecRouter(
            afterBlockIndex: blockIndex,
            attnWide: attnWide,
            ffnWideRead: ffnWide.read,
            encoder: firstEnc,
            eps: eps,
            maxForget: maxForget
        )
        let specTicket: UInt64?
        let sEnc: MTLComputeCommandEncoder
        if useEarlySpecSignal && specProbe != nil {
            firstEnc.endEncoding()
            specTicket = context.encodeHitMoEReadySignal(into: sharedCB)
            guard let secondEnc = context.makeDecodeComputeEncoder(sharedCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create post-spec wave1 MoE encoder")
            }
            sEnc = secondEnc
        } else {
            specTicket = nil
            sEnc = firstEnc
        }
        dispatchNanoBF16GEMV(
            encoder: sEnc,
            weightsOffset: moeH.sharedW1.offset,
            x: state.ffnNormedBuf,
            xOffset: 0,
            y: state.ffnMidBuf,
            yOffset: 0,
            rows: moeH.sharedIntermediateSize,
            cols: hidden
        )
        encodeClampedReLU2(
            encoder: sEnc,
            input: state.ffnMidBuf,
            output: state.ffnActBuf,
            count: moeH.sharedIntermediateSize
        )
        dispatchNanoBF16GEMV(
            encoder: sEnc,
            weightsOffset: moeH.sharedW2.offset,
            x: state.ffnActBuf,
            xOffset: 0,
            y: state.moeCombinedReduceBuf,
            yOffset: 768 * 4,
            rows: hidden,
            cols: moeH.sharedIntermediateSize
        )
        if readyCount > 0 {
            dispatchMXFP4W1(
                encoder: sEnc,
                descriptorsBuf: state.moeReadyDescriptorsBuf,
                count: readyCount
            )
        }
        sEnc.endEncoding()
        return NanoPreEncodedMoE(cb: sharedCB, probe: specProbe, specTicket: specTicket)
    }

    private func encodeSingleCBShortContextSparse(
        into stageCB: MTLCommandBuffer,
        blockIndex: Int,
        handles: NanoSparseHandles,
        position: Int,
        skipProjection: Bool = false,
        shardedDownWeightOffset: Int? = nil,
        shardedDownRows: Int = 0
    ) throws -> Bool {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let owns = Mistral5NanoDCP.owns(position: position, rank: rank, worldSize: worldSize)
        guard
            let kvStore = state.sparseKVStores[blockIndex],
            let idxStore = state.sparseIndexerKeys[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing sparse KV/indexer state for block \(blockIndex)")
        }
        var ownedSlot: Int?
        if owns {
            let expectedLocal = Mistral5NanoDCP.localIndex(of: position, worldSize: worldSize)
            guard expectedLocal == idxStore.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "DCP local index mismatch on block \(blockIndex): expected \(expectedLocal), got \(idxStore.count)")
            }
            ownedSlot = try idxStore.reserveSlot()
        }
        guard let enc = context.makeDecodeComputeEncoder(stageCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create pipelined sparse stage encoder")
        }
        let projRows = owns ? 1_664 : 1_536
        if !skipProjection {
            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: handles.fusedQKVIndexerKW.offset,
                x: state.mixerNormedBuf,
                xOffset: 0,
                y: state.sparseFusedProjBuf,
                yOffset: 0,
                rows: projRows,
                cols: hidden
            )
        }
        if let downOff = shardedDownWeightOffset, shardedDownRows > 0 {
            dispatchNanoBF16GEMV(
                encoder: enc,
                weightsOffset: downOff,
                x: state.shortcutNormedBuf,
                xOffset: 0,
                y: state.moeDownShardBuf,
                yOffset: 0,
                rows: shardedDownRows,
                cols: hidden
            )
        }
        pipelines.encodeSparseRoundPackStoreKV(
            encoder: enc,
            fusedProjBuffer: state.sparseFusedProjBuf,
            kvPackBF16Buffer: state.sparseKVPackBF16Buf,
            repKeysBuffer: kvStore.replicatedKeysBuffer,
            repValuesBuffer: kvStore.replicatedValuesBuffer,
            projRows: projRows,
            repPosition: position,
            compressionMode: kvStore.compressionMode
        )
        var rows1: UInt32 = 1
        if let slot = ownedSlot {
            var dim128: UInt32 = 128
            var epsLN: Float = 1e-6
            var inStride128: UInt32 = 128
            enc.setComputePipelineState(pipelines.layerNormBatchPSO)
            enc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
            enc.setBuffer(trunk.buffer, offset: handles.kNormWeight.offset, index: 1)
            enc.setBuffer(trunk.buffer, offset: handles.kNormBias.offset, index: 2)
            enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
            enc.setBytes(&dim128, length: 4, index: 4)
            enc.setBytes(&rows1, length: 4, index: 5)
            enc.setBytes(&epsLN, length: 4, index: 6)
            enc.setBytes(&inStride128, length: 4, index: 7)
            enc.dispatchThreadgroups(
                MTLSize(width: 1, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            if idxStore.precision == .q8 {
                pipelines.encodeIndexerQ8PackF32Rows(
                    encoder: enc,
                    xBuffer: state.sparseIdxKeyNormBuf,
                    xOffset: 0,
                    xStride: 128,
                    rows: 1,
                    keyStorage: idxStore,
                    dstSlot: slot
                )
            } else {
                enc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
                enc.setBuffer(idxStore.keysBuffer, offset: slot * 128 * 2, index: 1)
                enc.setBytes(&dim128, length: 4, index: 2)
                enc.setBytes(&rows1, length: 4, index: 3)
                enc.setBytes(&dim128, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: 2, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
            }
        }
        pipelines.encodeCoalescedSparseAttention(
            encoder: enc,
            qBuffer: state.sparseFusedProjBuf,
            qOffset: 0,
            keysBuffer: kvStore.replicatedKeysBuffer,
            valuesBuffer: kvStore.replicatedValuesBuffer,
            scoresBuffer: state.sparseAttnScoresBuf,
            lseBuffer: state.sparseAttnLSEBuf,
            outBuffer: state.sparseAttnOutBuf,
            outOffset: 0,
            count: position + 1,
            heads: 4,
            compressionMode: kvStore.compressionMode
        )
        var outCount: UInt32 = 1_024
        enc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
        enc.setBytes(&outCount, length: 4, index: 1)
        enc.dispatchThreadgroups(
            MTLSize(width: 1_024 / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        dispatchNanoBF16GEMV(
            encoder: enc,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 1_024
        )
        enc.endEncoding()
        try kvStore.recordGPUAppendedReplicated(expectedGlobalPosition: position)
        return owns
    }

    private func encodePrepend(into enc: MTLComputeCommandEncoder) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var tok1: UInt32 = 1
        enc.setComputePipelineState(pipelines.wideInitFromF32PSO)
        enc.setBuffer(state.embeddingBatchBuf, offset: 0, index: 0)
        enc.setBuffer(state.wideStreamsBuf, offset: 0, index: 1)
        enc.setBytes(&tok1, length: 4, index: 2)
        enc.dispatchThreadgroups(
            MTLSize(width: (hidden + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private func encodeFusedWideTransition(
        encoder: MTLComputeCommandEncoder,
        writeConn: NanoWideConnectionHandles,
        addShared: Bool,
        attnRead: NanoWideReadHandles,
        attnOutBuf: MTLBuffer? = nil,
        shortcutRead: NanoWideReadHandles?,
        shortcutOutBuf: MTLBuffer? = nil,
        eps: Float,
        maxForget: Float
    ) {
        var flags: UInt32 = (addShared ? 1 : 0) | (shortcutRead != nil ? 2 : 0)
        var epsVal = eps
        var mfVal = maxForget
        let resolvedAttnOut = attnOutBuf ?? state.mixerNormedBuf
        let resolvedShortOut = shortcutOutBuf ?? state.shortcutNormedBuf
        let shortReadLogitOff = shortcutRead?.readLogit.offset ?? attnRead.readLogit.offset
        let shortNormOff = shortcutRead?.normWeight.offset ?? attnRead.normWeight.offset

        encoder.setComputePipelineState(pipelines.fusedWideTransitionPSO)
        encoder.setBuffer(state.wideStreamsBuf, offset: 0, index: 0)
        encoder.setBuffer(state.blockUpdateBuf, offset: 0, index: 1)
        encoder.setBuffer(state.moeCombinedReduceBuf, offset: 768 * 4, index: 2)
        encoder.setBuffer(trunk.buffer, offset: writeConn.writeLogit.offset, index: 3)
        encoder.setBuffer(trunk.buffer, offset: writeConn.retentionLogit.offset, index: 4)
        encoder.setBuffer(trunk.buffer, offset: attnRead.readLogit.offset, index: 5)
        encoder.setBuffer(trunk.buffer, offset: attnRead.normWeight.offset, index: 6)
        encoder.setBuffer(resolvedAttnOut, offset: 0, index: 7)
        encoder.setBuffer(trunk.buffer, offset: shortReadLogitOff, index: 8)
        encoder.setBuffer(trunk.buffer, offset: shortNormOff, index: 9)
        encoder.setBuffer(resolvedShortOut, offset: 0, index: 10)
        encoder.setBytes(&flags, length: 4, index: 11)
        encoder.setBytes(&epsVal, length: 4, index: 12)
        encoder.setBytes(&mfVal, length: 4, index: 13)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private func encodeFusedAttnWriteFFNReadAndSpecRouter(
        afterBlockIndex index: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWideRead: NanoWideReadHandles,
        encoder: MTLComputeCommandEncoder,
        eps: Float,
        maxForget: Float
    ) -> (targetBlockNumber: Int, biases: [Float])? {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        if useSpecRouterLookahead && !useSpecDuringAttnAR, let nextIdx = nextMoEBlockIndex[index],
            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
            let nextShortW = trunk.blocks[nextIdx].shortcutWide
        {
            encodeFusedWideTransition(
                encoder: encoder,
                writeConn: attnWide,
                addShared: false,
                attnRead: ffnWideRead,
                attnOutBuf: state.ffnNormedBuf,
                shortcutRead: nextShortW,
                shortcutOutBuf: state.specShortcutNormedBuf,
                eps: eps,
                maxForget: maxForget
            )
            dispatchNanoBF16GEMV(
                encoder: encoder,
                weightsOffset: nextMoEH.gateOffset,
                x: state.specShortcutNormedBuf,
                xOffset: 0,
                y: state.specGateLogitsBuf,
                yOffset: 0,
                rows: Mistral5NanoModelGeometry.routedExperts,
                cols: hidden
            )
            return (geometry.blocks[nextIdx].block, nextMoEH.routerBiasesCPU)
        }
        encodeFusedWideTransition(
            encoder: encoder,
            writeConn: attnWide,
            addShared: false,
            attnRead: ffnWideRead,
            attnOutBuf: state.ffnNormedBuf,
            shortcutRead: nil,
            eps: eps,
            maxForget: maxForget
        )
        return nil
    }

    internal func encodeWideRead(
        encoder: MTLComputeCommandEncoder,
        streamsBuffer: MTLBuffer? = nil,
        streamsOffset: Int,
        readHandles: NanoWideReadHandles,
        output: MTLBuffer,
        outputOffset: Int = 0,
        tokens: Int,
        eps: Float
    ) {
        var tokU = UInt32(tokens)
        var epsVal = eps
        encoder.setComputePipelineState(pipelines.wideReadNormF32PSO)
        encoder.setBuffer(streamsBuffer ?? state.wideStreamsBuf, offset: streamsOffset, index: 0)
        encoder.setBuffer(trunk.buffer, offset: readHandles.readLogit.offset, index: 1)
        encoder.setBuffer(trunk.buffer, offset: readHandles.normWeight.offset, index: 2)
        encoder.setBuffer(output, offset: outputOffset, index: 3)
        encoder.setBytes(&tokU, length: 4, index: 4)
        encoder.setBytes(&epsVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    internal func encodeWideWrite(
        encoder: MTLComputeCommandEncoder,
        streamsBuffer: MTLBuffer? = nil,
        streamsOffset: Int,
        update: MTLBuffer,
        connHandles: NanoWideConnectionHandles,
        tokens: Int,
        maxForget: Float
    ) {
        var tokU = UInt32(tokens)
        var mfVal = maxForget
        let total = tokens * Mistral5NanoModelGeometry.hiddenSize
        encoder.setComputePipelineState(pipelines.wideWriteFromF32PSO)
        encoder.setBuffer(streamsBuffer ?? state.wideStreamsBuf, offset: streamsOffset, index: 0)
        encoder.setBuffer(update, offset: 0, index: 1)
        encoder.setBuffer(trunk.buffer, offset: connHandles.writeLogit.offset, index: 2)
        encoder.setBuffer(trunk.buffer, offset: connHandles.retentionLogit.offset, index: 3)
        encoder.setBytes(&tokU, length: 4, index: 4)
        encoder.setBytes(&mfVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (total + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    internal func encodeClampedReLU2(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        output: MTLBuffer,
        count: Int
    ) {
        var nU = UInt32(count)
        encoder.setComputePipelineState(pipelines.clampedReLU2PSO)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.setBytes(&nU, length: 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 255) / 256, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    /// Zero-copy in-place FP32 ring all-reduce directly on a shared `MTLBuffer` when backed by
    /// `Mistral5NanoRingCollectives`, falling back to `Mistral5NanoCollectives.allReduce` for mock tests.
    internal func allReduceInPlace(
        buffer: MTLBuffer,
        byteOffset: Int = 0,
        count: Int,
        layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws {
        let ptr = buffer.contents().advanced(by: byteOffset).bindMemory(to: Float.self, capacity: count)
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            try ringColl.allReduceInPlace(pointer: ptr, count: count, layer: layer, phase: phase)
            return
        }
        let copyIn = Array(UnsafeBufferPointer(start: ptr, count: count))
        let reduced = try collectives.allReduce(copyIn, layer: layer, phase: phase)
        guard reduced.count == count else {
            throw Mistral5NanoMetalError.invalidBuffer("allReduce changed element count")
        }
        reduced.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(ptr, base, count * 4)
            }
        }
    }

    internal static func copyFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }

    // MARK: - Phase 1B (`Milestones D1–D3`) Zero-Replay Checkpointed `V`-Token (`V in 2..4`) Target Verifier & MTP v2 Loop

    /// Executes `V` (`1 <= V <= 4`) causal target positions (`tokens[0..<V]`, where `tokens[0]` is the already-accepted
    /// bonus token from the previous cycle and `tokens[1..<V]` are `K = V - 1` speculative draft tokens) through all
    /// `40` decoder blocks in **ONE single-pass batched forward** (`nano_gemm_bf16_batch4` + `nano_gdp_verify_checkpointed`
    /// + grouped unique-expert MXFP4 + batched `lm_head`), recording in-pass GDP/Sparse checkpoints at every position
    /// `0..<V` so partial-rejection rollback takes **`< 0.10 ms`** with **zero target model replay ever**!
    public func verifyCausalTokens(tokens: [Int]) throws {
        let V = tokens.count
        guard V >= 1, V <= NanoSessionState.maxVerifyV else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "verifyCausalTokens requires 1..\(NanoSessionState.maxVerifyV) tokens, got \(V)")
        }
        guard processedTokens + V <= state.contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer("verifyCausalTokens exceeds context limit (\(state.contextLimit))")
        }
        let tVerify0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        try flushDeferredFinalTailIfNeeded()
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let startPosition = processedTokens
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)

        // 1. Vocab-parallel embedding lookup + 1 batched ring all-reduce (`V * 3072` floats):
        let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: V * hidden)
        for t in 0..<V {
            try embeddings.writeLocalEmbedding(token: tokens[t], into: embPtr.advanced(by: t * hidden))
        }
        try allReduceInPlace(buffer: state.embeddingBatchBuf, count: V * hidden, layer: 0xFF, phase: .attention)

        let initCB = try makeCommandBuffer()
        try encodeWideInit(tokens: V, into: initCB)
        try commitAndWait(initCB, label: "nano.verify.wideInit")

        // Deep Multi-Block (`L+1 .. L+4`) GPU `specCommandQueue` Lookahead Helper:
        // Evaluates up to `4` upcoming MoE blocks' `shortcutWide + gate` (`~35 us`/block on `specCommandQueue`!)
        // in parallel with `Blocks 0..4` (`~7 ms` dense/GDP lead time!) AND in parallel with `attnAllReduce`
        // across the 28 MoE blocks (`~6–9 ms` lead time!), keeping all 6 `F_NOCACHE` `NVMeSliceReader` workers
        // streaming continuously at `1.35–1.55 GB/s` across the entire 40-block verification step!
        struct VerifySpecTarget {
            let slot: Int
            let targetBlockNumber: Int
            let biases: [Float]
            let maxPerBlock: Int
        }
        func launchMultiBlockVerifySpec(
            blockIndices: [Int],
            maxPerBlockList: [Int]
        ) -> (cb: MTLCommandBuffer, ticket: UInt64, targets: [VerifySpecTarget])? {
            guard useSpecRouterLookahead, !blockIndices.isEmpty else { return nil }
            let specCB = useUnretainedCB
                ? context.specCommandQueue.makeCommandBufferWithUnretainedReferences()
                : context.specCommandQueue.makeCommandBuffer()
            guard let specCB, let sEnc = context.makeDecodeComputeEncoder(specCB) else { return nil }
            var targets: [VerifySpecTarget] = []
            targets.reserveCapacity(min(4, blockIndices.count))
            for (slot, bIdx) in blockIndices.prefix(4).enumerated() {
                guard bIdx >= 0,
                    bIdx < geometry.blocks.count,
                    case .moe(let mH) = trunk.blocks[bIdx].ffn,
                    let shortW = trunk.blocks[bIdx].shortcutWide
                else { continue }
                let xOff = slot * V * hidden * 4
                let yOff = slot * V * 512 * 4
                encodeWideRead(
                    encoder: sEnc,
                    streamsOffset: 0,
                    readHandles: shortW,
                    output: state.specShortcutNormedBuf,
                    outputOffset: xOff,
                    tokens: V,
                    eps: eps
                )
                dispatchVerifyBatchBF16(
                    encoder: sEnc,
                    weightsOffset: mH.gateOffset,
                    x: state.specShortcutNormedBuf,
                    xOffset: xOff,
                    y: state.specGateLogitsBuf,
                    yOffset: yOff,
                    rows: Mistral5NanoModelGeometry.routedExperts,
                    cols: hidden,
                    tokens: V
                )
                let cap = slot < maxPerBlockList.count ? maxPerBlockList[slot] : 6
                targets.append(
                    VerifySpecTarget(
                        slot: slot,
                        targetBlockNumber: geometry.blocks[bIdx].block,
                        biases: mH.routerBiasesCPU,
                        maxPerBlock: cap
                    ))
            }
            sEnc.endEncoding()
            guard !targets.isEmpty else { return nil }
            let ticket = context.commitAsyncWithTicket(specCB, onSeparateSpecQueue: true)
            return (specCB, ticket, targets)
        }

        func harvestMultiBlockVerifySpec(
            _ inflight: (cb: MTLCommandBuffer, ticket: UInt64, targets: [VerifySpecTarget])?
        ) throws {
            guard let inflight else { return }
            guard context.waitCompletionTicketFast(inflight.ticket, fallbackCommandBuffer: inflight.cb) else {
                throw Mistral5NanoMetalError.commandFailed(
                    inflight.cb.error?.localizedDescription ?? "nano.verify.multiBlockSpec"
                )
            }
            let gateAllBase = state.specGateLogitsBuf.contents().bindMemory(
                to: Float.self, capacity: 4 * V * 512)
            var blockPreds: [(targetBlock: Int, predictedIDs: [Int], maxPerBlock: Int)] = []
            blockPreds.reserveCapacity(inflight.targets.count)
            for item in inflight.targets {
                let gateBase = gateAllBase.advanced(by: item.slot * V * 512)
                var orderedPreds: [Int] = []
                var seenPreds = Set<Int>()
                orderedPreds.reserveCapacity(18)
                for t in 0..<V {
                    let perTokScan = (t == 0) ? 14 : 9
                    let topForTok = Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                        logitsPtr: gateBase.advanced(by: t * 512),
                        biases: item.biases,
                        count: perTokScan
                    )
                    let takeCap = (t == 0) ? 7 : 4
                    var taken = 0
                    for eid in topForTok where !seenPreds.contains(eid) {
                        seenPreds.insert(eid)
                        orderedPreds.append(eid)
                        taken += 1
                        if taken >= takeCap { break }
                    }
                }
                blockPreds.append((item.targetBlockNumber, orderedPreds, item.maxPerBlock))
            }
            experts.enqueueMultiBlockLookaheadPrefetch(
                blockPredictions: blockPreds,
                maxTotalEnqueue: 12,
                maxInFlightCap: 16,
                maxL2StagePerBlock: 0
            )
        }

        // Deferred-Wait Speculative Prefetch Claiming (`0 ms` mid-GDP/mid-Sparse stall!):
        // Do NOT wait on in-flight `PrefetchStagingPool` slots here before `openCB` (`GDP`/`Sparse`) finishes!
        // Instead, pass `claimedPoolSlots` along with `demandHandle` into `executeVerifyMoE` so both `PrefetchStagingPool`
        // AND `NVMeSliceReader` demand DMA overlap `openCB` (`GDP`/`Sparse`) + `attnAllReduce` + `prepCB` (`sharedMoE` + Wave-1 W1)!
        var earlyOpeningSpec = (useSpecRouterLookahead && useSpecDuringAttnAR && orderedMoEBlockIndices.count >= 2)
            ? launchMultiBlockVerifySpec(
                blockIndices: Array(orderedMoEBlockIndices.prefix(2)),
                maxPerBlockList: [8, 6]
            )
            : nil

        // Deferred inter-block tail (`wideWrite` or `moeFinish` = `latentNorm + moe.up + addShared + wideWrite`)
        // fused directly into the NEXT block's opening command buffer (`-39` CB commits/step!), while GDP blocks
        // additionally fuse `readCB -> routerReadySignal -> GDP` (`-32` more CB commits/step!), and resident MoE
        // blocks fuse `shared + routed MXFP4` into ONE single `moeCB` (`-28` more CB commits/step -> `200 -> 81` CBs/step!)!
        enum PendingVerifyTail {
            case wideWrite(conn: NanoWideConnectionHandles)
            case moeFinish(moeH: NanoMoEFFNHandles, ffnWide: NanoWideConnectionHandles)
        }
        var pendingTail: PendingVerifyTail?
        let latBytes = V * 768 * 4

        func encodePendingVerifyTail(into enc: MTLComputeCommandEncoder) {
            guard let tail = pendingTail else { return }
            pendingTail = nil
            switch tail {
            case .wideWrite(let conn):
                encodeWideWrite(
                    encoder: enc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: conn,
                    tokens: V,
                    maxForget: maxForget
                )
            case .moeFinish(let prevMoE, let prevFFNWide):
                var dim768: UInt32 = 768
                var tokV = UInt32(V)
                var epsVal = eps
                enc.setComputePipelineState(pipelines.rmsNormBatchPSO)
                enc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
                enc.setBuffer(trunk.buffer, offset: prevMoE.latentNorm.offset, index: 1)
                enc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
                enc.setBytes(&dim768, length: 4, index: 3)
                enc.setBytes(&tokV, length: 4, index: 4)
                enc.setBytes(&epsVal, length: 4, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: V, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                dispatchVerifyBatchBF16(
                    encoder: enc,
                    weightsOffset: prevMoE.up.offset,
                    x: state.moeLatentNormedBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: 768,
                    tokens: V
                )
                MetalOps.dispatchAddInplaceF32(
                    context: context,
                    encoder: enc,
                    dst: state.blockUpdateBuf,
                    src: state.moeCombinedReduceBuf,
                    srcOffset: latBytes,
                    count: V * hidden
                )
                encodeWideWrite(
                    encoder: enc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: prevFFNWide,
                    tokens: V,
                    maxForget: maxForget
                )
            }
        }

        // 2. 40-block causal `V`-token pass using register-tiled `nano_gemm_bf16_batch4_fast` + checkpointed GDP/Sparse:
        for index in geometry.blocks.indices {
            let block = geometry.blocks[index]
            let handles = trunk.blocks[index]

            var routings: [Mistral5NanoRouterResult] = []
            var unionOffsets: [Int: UInt64] = [:]
            var unionHandle: NVMeAsyncReadHandle?
            var unionClaimedPoolSlots: [Int] = []

            if case .gdp(let gdpH) = handles.attention {
                // Fused Single-CB Opening + Router Signal + Checkpointed GDP!
                let openCB = try makeCommandBuffer()
                guard let rEnc = context.makeDecodeComputeEncoder(openCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create verify fused GDP open encoder")
                }
                encodePendingVerifyTail(into: rEnc)
                encodeWideRead(
                    encoder: rEnc,
                    streamsOffset: 0,
                    readHandles: handles.attentionWide.read,
                    output: state.mixerNormedBuf,
                    tokens: V,
                    eps: eps
                )
                if let shortW = handles.shortcutWide {
                    encodeWideRead(
                        encoder: rEnc,
                        streamsOffset: 0,
                        readHandles: shortW,
                        output: state.shortcutNormedBuf,
                        tokens: V,
                        eps: eps
                    )
                }
                var hasMoE = false
                if case .moe(let moeH) = handles.ffn {
                    hasMoE = true
                    // Single-dispatch `[down_shard (192) | gate (512)]` (`704` contiguous BF16 rows in `moeH.fusedDownGate`)
                    // or `[down (768) | gate (512)]` (`1,280` rows):
                    dispatchVerifyBatchBF16(
                        encoder: rEnc,
                        weightsOffset: moeH.fusedDownGate.offset,
                        x: state.shortcutNormedBuf,
                        y: moeH.shardedDownRows > 0 ? state.moeSharedOutBuf : state.moeDownGateBuf,
                        rows: moeH.shardedDownRows > 0 ? (moeH.shardedDownRows + Mistral5NanoModelGeometry.routedExperts) : 1_280,
                        cols: hidden,
                        tokens: V
                    )
                }
                var routerTicket: UInt64 = 0
                if hasMoE {
                    rEnc.endEncoding()
                    routerTicket = context.encodeRouterReadySignal(into: openCB)
                    guard let gEnc = context.makeDecodeComputeEncoder(openCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create verify fused GDP body encoder")
                    }
                    try encodeVerifyGDPCheckpointed(into: gEnc, blockIndex: block.block, handles: gdpH, tokens: V)
                    gEnc.endEncoding()
                } else {
                    try encodeVerifyGDPCheckpointed(into: rEnc, blockIndex: block.block, handles: gdpH, tokens: V)
                    rEnc.endEncoding()
                }

                let gdpDoneTicket = context.commitAsyncWithTicket(openCB)
                do {
                    if hasMoE, case .moe(let moeH) = handles.ffn {
                        context.waitRouterTicket(routerTicket, fallbackCommandBuffer: openCB, isMidMegaCB: true)
                        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
                        if moeH.shardedDownRows > 0 {
                            let shardRows = moeH.shardedDownRows
                            let fusedStride = shardRows + 512
                            let fusedSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: V * fusedStride)
                            let shardDst = state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: V * shardRows)
                            for t in 0..<V {
                                memcpy(shardDst.advanced(by: t * shardRows), fusedSrc.advanced(by: t * fusedStride), shardRows * 4)
                                memcpy(downGateBase.advanced(by: t * 1_280 + 768), fusedSrc.advanced(by: t * fusedStride + shardRows), 512 * 4)
                            }
                        }
                        routings.reserveCapacity(V)
                        var guaranteedSet = Set<Int>()
                        var specOnlySet = Set<Int>()
                        for t in 0..<V {
                            let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                                biases: moeH.routerBiasesCPU,
                                topKLimit: qualityProfile.decodeActiveExperts,
                                cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                            )
                            routings.append(r)
                            if t == 0 {
                                for eid in r.expertIDs { guaranteedSet.insert(eid) }
                            } else {
                                for eid in r.expertIDs where !guaranteedSet.contains(eid) {
                                    specOnlySet.insert(eid)
                                }
                            }
                        }
                        state.verifyBlockRoutings[block.block] = routings
                        let prepared = try experts.beginSpeculativeVerifyLoad(
                            block: block.block,
                            guaranteedSortedExperts: guaranteedSet.sorted(),
                            speculativeOnlySortedExperts: specOnlySet.sorted()
                        )
                        unionOffsets = prepared.offsets
                        unionHandle = prepared.handle
                        unionClaimedPoolSlots = prepared.claimedPoolSlots

                        // If `useSpecDuringAttnAR` is off, fall back to CPU AMX cross-block lookahead here;
                        // when `useSpecDuringAttnAR` is on (default), `48 us` GPU `specCommandQueue` runs `L+1`
                        // inside `attnAllReduce` (`> 1.8 ms` ahead of `L+1`) and CPU AMX handles `L+2`!
                        if !useSpecDuringAttnAR,
                            let amxSpecRouter,
                            let nextIdx = nextMoEBlockIndex[index],
                            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
                            let nextShortW = trunk.blocks[nextIdx].shortcutWide
                        {
                            amxSpecRouter.submitPrefillCrossBlockLookahead(
                                wideStreamsPtr: UnsafeRawPointer(state.wideStreamsBuf.contents()),
                                tokenCount: V,
                                nextProbe: NanoAMXSpeculativeRouter.ProbeSpec(
                                    targetBlockNumber: geometry.blocks[nextIdx].block,
                                    readLogitOffset: nextShortW.readLogit.offset,
                                    normWeightOffset: nextShortW.normWeight.offset,
                                    gateWeightOffset: nextMoEH.gateOffset,
                                    biases: nextMoEH.routerBiasesCPU,
                                    scanCount: 14,
                                    maxPrefetch: 8,
                                    maxInFlightCap: 14
                                )
                            )
                        }
                    }

                    guard context.waitCompletionTicketFast(gdpDoneTicket, fallbackCommandBuffer: openCB) else {
                        throw Mistral5NanoMetalError.commandFailed(
                            openCB.error?.localizedDescription ?? "nano.verify.fusedGDP.\(block.block)"
                        )
                    }
                    } catch {
                        _ = context.waitCompletionTicketFast(gdpDoneTicket, fallbackCommandBuffer: openCB)
                        for s in unionClaimedPoolSlots { _ = experts.prefetchPool.waitClaimed(slot: s) }
                        _ = try? unionHandle?.wait()
                        throw error
                    }
            } else if case .sparse(let sparseH) = handles.attention {
                guard
                    let kvStore = state.sparseKVStores[block.block],
                    let idxStore = state.sparseIndexerKeys[block.block]
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("missing sparse store for block \(block.block)")
                }
                // Pre-compute post-step owned/replicated/indexer cursor checkpoints for `0..<V`:
                let baseIdxCount = idxStore.count
                var curOwned = kvStore.localCount
                var curRep = kvStore.allVisibleCount
                var curIdx = baseIdxCount
                var ownedCkpt = [Int](repeating: 0, count: NanoSessionState.maxVerifyV)
                var repCkpt = [Int](repeating: 0, count: NanoSessionState.maxVerifyV)
                var idxCkpt = [Int](repeating: 0, count: NanoSessionState.maxVerifyV)
                let topK = qualityProfile.dsaWindowTokens
                let useFastFusedDCP = (startPosition >= topK) && (collectives is Mistral5NanoRingCollectives)
                let visPtr = state.indexerVisCountsBuf.contents().bindMemory(to: UInt32.self, capacity: V)
                var ownedTokenRowsLo = SIMD4<UInt32>(0, 0, 0, 0)
                var ownedTokenRowsHi = SIMD4<UInt32>(0, 0, 0, 0)
                var ownedInBatch: Int = 0
                for t in 0..<V {
                    let pos = startPosition + t
                    if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                        if useFastFusedDCP {
                            _ = try idxStore.reserveSlot()
                            if ownedInBatch < 4 {
                                ownedTokenRowsLo[ownedInBatch] = UInt32(t)
                            } else if ownedInBatch < 8 {
                                ownedTokenRowsHi[ownedInBatch - 4] = UInt32(t)
                            }
                            ownedInBatch += 1
                        }
                        curOwned += 1
                        curIdx += 1
                    }
                    if pos < NanoSparseKVStore.allVisibleLimit && curRep == pos {
                        curRep += 1
                    }
                    ownedCkpt[t] = curOwned
                    repCkpt[t] = curRep
                    idxCkpt[t] = curIdx
                    if useFastFusedDCP {
                        visPtr[t] = UInt32(curIdx)
                    }
                }
                state.verifySparseOwnedCkpt[block.block] = ownedCkpt
                state.verifySparseRepCkpt[block.block] = repCkpt
                state.verifyIndexerCkpt[block.block] = idxCkpt

                if useFastFusedDCP, let ringColl = collectives as? Mistral5NanoRingCollectives {
                    // Single-CB Fused Sparse MoE Verify Opening (`-2` full `commitAndWait` barriers per Sparse block = `-16`/step!):
                    // Fuses `pendingVerifyTail + wideRead + shortcutWide + gate -> routerReadySignal -> downShard + fusedQKVIndexerKW
                    // + bf16Round + kvPack + kNorm + indexerWQB + GPU idxStore append + indexerScoresBatchPSO` into ONE `projCB`!
                    let maxKeyCount = idxStore.count
                    let strideKeys = ((max(1, maxKeyCount) + 15) & ~15)
                    if maxKeyCount > 0 {
                        try state.ensureIndexerScratchCapacity(
                            device: context.device, keyCount: V * strideKeys, context: context)
                    }
                    let projCB = try makeCommandBuffer()
                    guard let rEnc = context.makeDecodeComputeEncoder(projCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create fused verify sparse encoder")
                    }
                    encodePendingVerifyTail(into: rEnc)
                    encodeWideRead(
                        encoder: rEnc,
                        streamsOffset: 0,
                        readHandles: handles.attentionWide.read,
                        output: state.mixerNormedBuf,
                        tokens: V,
                        eps: eps
                    )
                    if let shortW = handles.shortcutWide {
                        encodeWideRead(
                            encoder: rEnc,
                            streamsOffset: 0,
                            readHandles: shortW,
                            output: state.shortcutNormedBuf,
                            tokens: V,
                            eps: eps
                        )
                    }
                    var hasMoE = false
                    if case .moe(let moeH) = handles.ffn {
                        hasMoE = true
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.fusedDownGate.offset,
                            x: state.shortcutNormedBuf,
                            y: moeH.shardedDownRows > 0 ? state.moeSharedOutBuf : state.moeDownGateBuf,
                            rows: moeH.shardedDownRows > 0 ? (moeH.shardedDownRows + Mistral5NanoModelGeometry.routedExperts) : 1_280,
                            cols: hidden,
                            tokens: V
                        )
                    }
                    rEnc.endEncoding()
                    let spRouterTicket: UInt64 = hasMoE ? context.encodeRouterReadySignal(into: projCB) : 0

                    guard let pEnc = context.makeDecodeComputeEncoder(projCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create fused verify sparse body encoder")
                    }
                    dispatchVerifyBatchBF16(
                        encoder: pEnc,
                        weightsOffset: sparseH.fusedQKVIndexerKW.offset,
                        x: state.mixerNormedBuf,
                        y: state.sparseFusedProjBuf,
                        rows: 1_668,
                        cols: hidden,
                        tokens: V
                    )
                    var totalProjFloats = UInt32(V * 1_668)
                    pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                    pEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
                    pEnc.setBytes(&totalProjFloats, length: 4, index: 1)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: (V * 1_668 + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    var cols512: UInt32 = 512
                    var rowsV = UInt32(V)
                    var stride1668: UInt32 = 1_668
                    pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                    pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
                    pEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
                    pEnc.setBytes(&cols512, length: 4, index: 2)
                    pEnc.setBytes(&rowsV, length: 4, index: 3)
                    pEnc.setBytes(&stride1668, length: 4, index: 4)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: (V * 512 + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    var dim128: UInt32 = 128
                    var epsLN: Float = 1e-6
                    pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
                    pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
                    pEnc.setBuffer(trunk.buffer, offset: sparseH.kNormWeight.offset, index: 1)
                    pEnc.setBuffer(trunk.buffer, offset: sparseH.kNormBias.offset, index: 2)
                    pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
                    pEnc.setBytes(&dim128, length: 4, index: 4)
                    pEnc.setBytes(&rowsV, length: 4, index: 5)
                    pEnc.setBytes(&epsLN, length: 4, index: 6)
                    pEnc.setBytes(&stride1668, length: 4, index: 7)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: V, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )
                    pEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                    pEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
                    pEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
                    pEnc.setBytes(&dim128, length: 4, index: 2)
                    pEnc.setBytes(&rowsV, length: 4, index: 3)
                    pEnc.setBytes(&dim128, length: 4, index: 4)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: (V * 128 + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    if ownedInBatch > 0 {
                        if idxStore.precision == .q8 {
                            pipelines.encodeIndexerQ8PackIndexed(
                                encoder: pEnc,
                                srcBF16Buffer: state.sparseIdxKeyBF16Buf,
                                srcRowsLo: ownedTokenRowsLo,
                                srcRowsHi: ownedTokenRowsHi,
                                keyStorage: idxStore,
                                dstSlot: baseIdxCount,
                                rowCount: ownedInBatch
                            )
                        } else {
                            var dstBaseU = UInt32(baseIdxCount)
                            var rowCountU = UInt32(ownedInBatch)
                            pEnc.setComputePipelineState(pipelines.copyBF16RowsIndexedPSO)
                            pEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 0)
                            pEnc.setBuffer(idxStore.keysBuffer, offset: 0, index: 1)
                            pEnc.setBytes(&ownedTokenRowsLo, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 2)
                            pEnc.setBytes(&dstBaseU, length: 4, index: 3)
                            pEnc.setBytes(&rowCountU, length: 4, index: 4)
                            pEnc.setBytes(&ownedTokenRowsHi, length: MemoryLayout<SIMD4<UInt32>>.stride, index: 5)
                            pEnc.dispatchThreads(
                                MTLSize(width: 128, height: ownedInBatch, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                            )
                        }
                    }
                    var dim3072 = UInt32(hidden)
                    pEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
                    pEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
                    pEnc.setBuffer(trunk.buffer, offset: sparseH.qInputNormWeight.offset, index: 1)
                    pEnc.setBuffer(trunk.buffer, offset: sparseH.qInputNormBias.offset, index: 2)
                    pEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
                    pEnc.setBytes(&dim3072, length: 4, index: 4)
                    pEnc.setBytes(&rowsV, length: 4, index: 5)
                    pEnc.setBytes(&epsLN, length: 4, index: 6)
                    pEnc.setBytes(&dim3072, length: 4, index: 7)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: V, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )
                    var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
                    var cols4: UInt32 = 4
                    pEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
                    pEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
                    pEnc.setBytes(&scaleW, length: 4, index: 1)
                    pEnc.setBytes(&cols4, length: 4, index: 2)
                    pEnc.setBytes(&rowsV, length: 4, index: 3)
                    pEnc.setBytes(&stride1668, length: 4, index: 4)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: (V * 4 + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    dispatchVerifyBatchBF16(
                        encoder: pEnc,
                        weightsOffset: sparseH.indexerWQB.offset,
                        x: state.sparseLNOutBuf,
                        xOffset: 0,
                        y: state.sparseIdxQueryBuf,
                        yOffset: 0,
                        rows: 512,
                        cols: hidden,
                        tokens: V
                    )
                    var qTotal = UInt32(V * 512)
                    pEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                    pEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
                    pEnc.setBytes(&qTotal, length: 4, index: 1)
                    pEnc.dispatchThreadgroups(
                        MTLSize(width: (V * 512 + 63) / 64, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                    )
                    if maxKeyCount > 0 {
                        pipelines.encodeIndexerScoresBatch(
                            encoder: pEnc,
                            queryBuffer: state.sparseIdxQueryBuf,
                            queryOffset: 0,
                            fusedProjBuffer: state.sparseFusedProjBuf,
                            fusedProjOffset: 0,
                            visibleKeyCountsBuffer: state.indexerVisCountsBuf,
                            visibleKeyCountsOffset: 0,
                            keyStorage: idxStore,
                            scoresBuffer: state.indexerScoresBuf,
                            scoresOffset: 0,
                            maxKeyCount: strideKeys,
                            tokens: V
                        )
                    }
                    pEnc.endEncoding()
                    if maxKeyCount > topK {
                        for t in 0..<V {
                            let vis = Int(visPtr[t])
                            if vis > topK {
                                try MetalOps.encodeQSAIndexerSelect(
                                    context: context,
                                    commandBuffer: projCB,
                                    scores: state.indexerScoresBuf,
                                    scoresOffset: t * strideKeys * 4,
                                    keep: state.indexerKeepBuf,
                                    keepOffset: t * strideKeys,
                                    visibleKeys: vis,
                                    budget: topK,
                                    blockRatio: 1
                                )
                            }
                        }
                    }

                    let projDoneTicket = context.commitAsyncWithTicket(projCB)
                    do {
                        if hasMoE, case .moe(let moeH) = handles.ffn {
                            context.waitRouterTicket(spRouterTicket, fallbackCommandBuffer: projCB, isMidMegaCB: true)
                            let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
                            if moeH.shardedDownRows > 0 {
                                let shardRows = moeH.shardedDownRows
                                let fusedStride = shardRows + 512
                                let fusedSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: V * fusedStride)
                                let shardDst = state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: V * shardRows)
                                for t in 0..<V {
                                    memcpy(shardDst.advanced(by: t * shardRows), fusedSrc.advanced(by: t * fusedStride), shardRows * 4)
                                    memcpy(downGateBase.advanced(by: t * 1_280 + 768), fusedSrc.advanced(by: t * fusedStride + shardRows), 512 * 4)
                                }
                            }
                            routings.reserveCapacity(V)
                            var guaranteedSet = Set<Int>()
                            var specOnlySet = Set<Int>()
                            for t in 0..<V {
                                let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                    logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                                    biases: moeH.routerBiasesCPU,
                                    topKLimit: qualityProfile.decodeActiveExperts,
                                    cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                                )
                                routings.append(r)
                                if t == 0 {
                                    for eid in r.expertIDs { guaranteedSet.insert(eid) }
                                } else {
                                    for eid in r.expertIDs where !guaranteedSet.contains(eid) {
                                        specOnlySet.insert(eid)
                                    }
                                }
                            }
                            state.verifyBlockRoutings[block.block] = routings
                            let prepared = try experts.beginSpeculativeVerifyLoad(
                                block: block.block,
                                guaranteedSortedExperts: guaranteedSet.sorted(),
                                speculativeOnlySortedExperts: specOnlySet.sorted()
                            )
                            unionOffsets = prepared.offsets
                            unionHandle = prepared.handle
                        }
                        guard context.waitCompletionTicketFast(projDoneTicket, fallbackCommandBuffer: projCB) else {
                            throw Mistral5NanoMetalError.commandFailed(
                                projCB.error?.localizedDescription ?? "nano.verify.sparseProjFused.\(block.block)"
                            )
                        }

                        // Append owned KV rows (`0..1` row), pack compact DCP stage records, run batched hot DCP attention + `wo`:
                        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: V * 512)
                        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: V * 1_668)
                        for t in 0..<V {
                            let pos = startPosition + t
                            if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                                let kvPtr = kvPackBase.advanced(by: t * 512)
                                try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                            }
                        }
                        let maxPossibleKeys = ((startPosition + V + worldSize - 1) / worldSize) + 2
                        let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
                        let recBytes = candCap * 8 + 1_024 * 4
                        if maxKeyCount > 0 {
                            let scoresBase = state.indexerScoresBuf.contents().bindMemory(
                                to: Float.self, capacity: V * strideKeys)
                            let keepBase = state.indexerKeepBuf.contents().bindMemory(
                                to: UInt8.self, capacity: V * strideKeys)
                            state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                                guard let base = raw.baseAddress else { return }
                                for t in 0..<V {
                                    let vis = Int(visPtr[t])
                                    packSparseStageRecord(
                                        keyCount: vis,
                                        scoresPtr: scoresBase.advanced(by: t * strideKeys),
                                        keepPtr: (vis > topK) ? keepBase.advanced(by: t * strideKeys) : nil,
                                        localQPtr: fusedBase.advanced(by: t * 1_668),
                                        topK: topK,
                                        candCap: candCap,
                                        into: base.advanced(by: t * recBytes)
                                    )
                                }
                            }
                        } else {
                            state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                                guard let base = raw.baseAddress else { return }
                                for t in 0..<V {
                                    packSparseStageRecord(
                                        keyCount: 0,
                                        scoresPtr: nil,
                                        keepPtr: nil,
                                        localQPtr: fusedBase.advanced(by: t * 1_668),
                                        topK: topK,
                                        candCap: candCap,
                                        into: base.advanced(by: t * recBytes)
                                    )
                                }
                            }
                        }
                        let totalStageBytes = V * recBytes
                        try state.dcpStageSendBuf.withUnsafeBytes { sendRaw in
                            try state.dcpStageRecvBuf.withUnsafeMutableBytes { recvRaw in
                                guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                                try ringColl.allGatherRaw(
                                    local: sBase,
                                    output: rBase,
                                    chunkBytes: totalStageBytes,
                                    layer: UInt8(clamping: block.block)
                                )
                            }
                        }

                        let partBytes = NanoSessionState.sparsePartialRecordBytes
                        let halfStride = kvStore.encodedHalfRowBytes
                        let useHotColdSplit = ProcessInfo.processInfo.environment["TTDD_NANO_DCP_HOT_COLD_SPLIT"] != "0"
                        var batchedHotTokens: [(t: Int, localCount: Int)] = []
                        var canBatchHot = useHotColdSplit
                        var gatheredHotKRows = 0
                        if canBatchHot {
                            batchedHotTokens.reserveCapacity(V)
                            for t in 0..<V {
                                let qSlotDst = state.sparseGatheredQBuf.contents()
                                    .advanced(by: t * 16 * 256 * 4)
                                    .bindMemory(to: Float.self, capacity: 16 * 256)
                                state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                                    guard let rBase = recvRaw.baseAddress else { return }
                                    unpackSparseStageAndSelectLocalIndices(
                                        gatheredBase: rBase,
                                        rankStrideBytes: totalStageBytes,
                                        slotOffsetBytes: t * recBytes,
                                        topK: topK,
                                        candCap: candCap,
                                        allQueriesDst: qSlotDst
                                    )
                                }
                                let localCount = state.dcpLocalIndices.count
                                if localCount == 0 {
                                    batchedHotTokens.append((t, 0))
                                    continue
                                }
                                if gatheredHotKRows + localCount > NanoSessionState.maxVerifyV * 2_048 {
                                    canBatchHot = false
                                    break
                                }
                                let kRaw = state.sparseGatheredKBF16Buf.contents().advanced(by: gatheredHotKRows * halfStride)
                                let vRaw = state.sparseGatheredVBF16Buf.contents().advanced(by: gatheredHotKRows * halfStride)
                                _ = try kvStore.gatherEncodedHotRowsAndCollectCold(
                                    localIndices: state.dcpLocalIndices,
                                    keysRawDestination: kRaw,
                                    valuesRawDestination: vRaw,
                                    coldIndicesOut: &state.dcpColdIndices
                                )
                                if !state.dcpColdIndices.isEmpty {
                                    canBatchHot = false
                                    break
                                }
                                batchedHotTokens.append((t, localCount))
                                gatheredHotKRows += localCount
                            }
                        }
                        if canBatchHot && batchedHotTokens.count == V {
                            if batchedHotTokens.contains(where: { $0.localCount > 0 }) {
                                let dCB = try makeCommandBuffer()
                                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                                    throw Mistral5NanoMetalError.commandFailed("cannot create fused verify DCP encoder")
                                }
                                var kvRowBase = 0
                                for item in batchedHotTokens where item.localCount > 0 {
                                    pipelines.encodeCoalescedSparseAttention(
                                        encoder: dEnc,
                                        qBuffer: state.sparseGatheredQBuf,
                                        qOffset: item.t * 16 * 256 * 4,
                                        keysBuffer: state.sparseGatheredKBF16Buf,
                                        valuesBuffer: state.sparseGatheredVBF16Buf,
                                        kvByteOffset: kvRowBase * halfStride,
                                        scoresBuffer: state.sparseAttnScoresBuf,
                                        scoresOffset: item.t * 16 * 2_048 * 4,
                                        lseBuffer: state.sparseAttnLSEBuf,
                                        lseOffset: item.t * 16 * 4,
                                        outBuffer: state.ffnMidBuf,
                                        outOffset: item.t * 16 * 256 * 4,
                                        count: item.localCount,
                                        heads: 16,
                                        compressionMode: kvStore.compressionMode
                                    )
                                    kvRowBase += item.localCount
                                }
                                dEnc.endEncoding()
                                try commitAndWait(dCB, label: "nano.verify.sparseDCPBatchFused.\(block.block)")
                            }
                            state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                guard let sendBase = raw.baseAddress else { return }
                                for item in batchedHotTokens {
                                    let dst = sendBase.advanced(by: item.t * partBytes)
                                    if item.localCount == 0 {
                                        memset(dst, 0, 16 * 256 * 4)
                                        let negInfBits = (-Float.infinity).bitPattern
                                        for h in 0..<16 {
                                            dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                                        }
                                    } else {
                                        memcpy(dst, state.ffnMidBuf.contents().advanced(by: item.t * 16 * 256 * 4), 16 * 256 * 4)
                                        memcpy(
                                            dst.advanced(by: 16 * 256 * 4),
                                            state.sparseAttnLSEBuf.contents().advanced(by: item.t * 16 * 4),
                                            16 * 4
                                        )
                                    }
                                }
                            }
                        } else {
                            // Cold-ring (>16K global context) fallback:
                            let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                            for t in 0..<V {
                                state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                                    guard let rBase = recvRaw.baseAddress else { return }
                                    unpackSparseStageAndSelectLocalIndices(
                                        gatheredBase: rBase,
                                        rankStrideBytes: totalStageBytes,
                                        slotOffsetBytes: t * recBytes,
                                        topK: topK,
                                        candCap: candCap,
                                        allQueriesDst: qDst
                                    )
                                }
                                let localCount = state.dcpLocalIndices.count
                                if localCount == 0 {
                                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                        guard let base = raw.baseAddress else { return }
                                        let dst = base.advanced(by: t * partBytes)
                                        memset(dst, 0, 16 * 256 * 4)
                                        let negInfBits = (-Float.infinity).bitPattern
                                        for h in 0..<16 {
                                            dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                                        }
                                    }
                                } else {
                                    try kvStore.gatherEncodedRows(
                                        localIndices: state.dcpLocalIndices,
                                        keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                                        valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                                    )
                                    let dCB = try makeCommandBuffer()
                                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                                        throw Mistral5NanoMetalError.commandFailed("cannot create cold verify DCP encoder")
                                    }
                                    pipelines.encodeCoalescedSparseAttention(
                                        encoder: dEnc,
                                        qBuffer: state.sparseGatheredQBuf,
                                        qOffset: 0,
                                        keysBuffer: state.sparseGatheredKBF16Buf,
                                        valuesBuffer: state.sparseGatheredVBF16Buf,
                                        scoresBuffer: state.sparseAttnScoresBuf,
                                        lseBuffer: state.sparseAttnLSEBuf,
                                        outBuffer: state.ffnMidBuf,
                                        outOffset: 0,
                                        count: localCount,
                                        heads: 16,
                                        compressionMode: kvStore.compressionMode
                                    )
                                    dEnc.endEncoding()
                                    try commitAndWait(dCB, label: "nano.verify.sparseDCPCold.\(block.block).\(t)")
                                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                                        guard let base = raw.baseAddress else { return }
                                        let dst = base.advanced(by: t * partBytes)
                                        memcpy(dst, state.ffnMidBuf.contents(), 16 * 256 * 4)
                                        memcpy(dst.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                                    }
                                }
                            }
                        }

                        let totalPartBytes = V * partBytes
                        try state.dcpPartialSendBuf.withUnsafeBytes { sendRaw in
                            try state.dcpPartialRecvBuf.withUnsafeMutableBytes { recvRaw in
                                guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                                try ringColl.allGatherRaw(
                                    local: sBase,
                                    output: rBase,
                                    chunkBytes: totalPartBytes,
                                    layer: UInt8(clamping: block.block)
                                )
                            }
                        }
                        let attnOutBase = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: V * 1_024)
                        state.dcpPartialRecvBuf.withUnsafeBytes { recvRaw in
                            guard let rBase = recvRaw.baseAddress else { return }
                            for t in 0..<V {
                                combineGatheredSparsePartialsToLocalSlice(
                                    gatheredBase: rBase,
                                    rankStrideBytes: totalPartBytes,
                                    slotOffsetBytes: t * partBytes,
                                    roundToBF16: false,
                                    into: attnOutBase.advanced(by: t * 1_024)
                                )
                            }
                        }
                        let woCB = try makeCommandBuffer()
                        guard let wEnc = context.makeDecodeComputeEncoder(woCB) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create fused verify sparseWO encoder")
                        }
                        var outTotal = UInt32(V * 1_024)
                        wEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                        wEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
                        wEnc.setBytes(&outTotal, length: 4, index: 1)
                        wEnc.dispatchThreadgroups(
                            MTLSize(width: (V * 1_024 + 63) / 64, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                        dispatchVerifyBatchBF16(
                            encoder: wEnc,
                            weightsOffset: sparseH.wo.offset,
                            x: state.sparseAttnOutBuf,
                            y: state.blockUpdateBuf,
                            rows: hidden,
                            cols: 1_024,
                            tokens: V
                        )
                        wEnc.endEncoding()
                        try commitAndWait(woCB, label: "nano.verify.sparseWOFused.\(block.block)")
                    } catch {
                        _ = context.waitCompletionTicketFast(projDoneTicket, fallbackCommandBuffer: projCB)
                        for s in unionClaimedPoolSlots { _ = experts.prefetchPool.waitClaimed(slot: s) }
                        _ = try? unionHandle?.wait()
                        throw error
                    }
                } else {
                    // Short-context (`<= 2,048`) or straddling/mock Sparse Verify:
                    // When entirely all-visible (`startPosition + V <= 2,048`), fuse `pendingVerifyTail + wideRead + shortcutWide
                    // + fusedDownGate -> routerReadySignal -> fusedQKV + bf16Round + kvPack + kNorm` into ONE `readCB` so NVMe demand
                    // DMA overlaps `fusedQKV` AND `allVisCB` (`-8` `commitAndWait`s/step on short context!)!
                    let shortAllVisFast = ((startPosition + V) <= topK) && (kvStore.allVisibleCount == startPosition)
                    let readCB = try makeCommandBuffer()
                    guard let rEnc = context.makeDecodeComputeEncoder(readCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create verify sparse wide read encoder")
                    }
                    encodePendingVerifyTail(into: rEnc)
                    encodeWideRead(
                        encoder: rEnc,
                        streamsOffset: 0,
                        readHandles: handles.attentionWide.read,
                        output: state.mixerNormedBuf,
                        tokens: V,
                        eps: eps
                    )
                    if let shortW = handles.shortcutWide {
                        encodeWideRead(
                            encoder: rEnc,
                            streamsOffset: 0,
                            readHandles: shortW,
                            output: state.shortcutNormedBuf,
                            tokens: V,
                            eps: eps
                        )
                    }
                    var hasShortMoE = false
                    if case .moe(let moeH) = handles.ffn {
                        hasShortMoE = true
                        dispatchVerifyBatchBF16(
                            encoder: rEnc,
                            weightsOffset: moeH.fusedDownGate.offset,
                            x: state.shortcutNormedBuf,
                            y: moeH.shardedDownRows > 0 ? state.moeSharedOutBuf : state.moeDownGateBuf,
                            rows: moeH.shardedDownRows > 0 ? (moeH.shardedDownRows + Mistral5NanoModelGeometry.routedExperts) : 1_280,
                            cols: hidden,
                            tokens: V
                        )
                    }
                    var shortSpTicket: UInt64 = 0
                    if shortAllVisFast {
                        if hasShortMoE {
                            rEnc.endEncoding()
                            shortSpTicket = context.encodeRouterReadySignal(into: readCB)
                        }
                        guard let qEnc = hasShortMoE ? context.makeDecodeComputeEncoder(readCB) : Optional(rEnc) else {
                            throw Mistral5NanoMetalError.commandFailed("cannot create verify short sparse body encoder")
                        }
                        dispatchVerifyBatchBF16(
                            encoder: qEnc,
                            weightsOffset: sparseH.fusedQKVIndexerKW.offset,
                            x: state.mixerNormedBuf,
                            y: state.sparseFusedProjBuf,
                            rows: 1_668,
                            cols: hidden,
                            tokens: V
                        )
                        var totalProjFloats = UInt32(V * 1_668)
                        qEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                        qEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
                        qEnc.setBytes(&totalProjFloats, length: 4, index: 1)
                        qEnc.dispatchThreadgroups(
                            MTLSize(width: (V * 1_668 + 63) / 64, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                        var cols512: UInt32 = 512
                        var rowsV = UInt32(V)
                        var stride1668: UInt32 = 1_668
                        qEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                        qEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
                        qEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
                        qEnc.setBytes(&cols512, length: 4, index: 2)
                        qEnc.setBytes(&rowsV, length: 4, index: 3)
                        qEnc.setBytes(&stride1668, length: 4, index: 4)
                        qEnc.dispatchThreadgroups(
                            MTLSize(width: (V * 512 + 63) / 64, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                        var dim128: UInt32 = 128
                        var epsLN: Float = 1e-6
                        qEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
                        qEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
                        qEnc.setBuffer(trunk.buffer, offset: sparseH.kNormWeight.offset, index: 1)
                        qEnc.setBuffer(trunk.buffer, offset: sparseH.kNormBias.offset, index: 2)
                        qEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
                        qEnc.setBytes(&dim128, length: 4, index: 4)
                        qEnc.setBytes(&rowsV, length: 4, index: 5)
                        qEnc.setBytes(&epsLN, length: 4, index: 6)
                        qEnc.setBytes(&stride1668, length: 4, index: 7)
                        qEnc.dispatchThreadgroups(
                            MTLSize(width: V, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                        )
                        qEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                        qEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
                        qEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
                        qEnc.setBytes(&dim128, length: 4, index: 2)
                        qEnc.setBytes(&rowsV, length: 4, index: 3)
                        qEnc.setBytes(&dim128, length: 4, index: 4)
                        qEnc.dispatchThreadgroups(
                            MTLSize(width: (V * 128 + 63) / 64, height: 1, depth: 1),
                            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                        )
                        qEnc.endEncoding()
                        let readDoneTicket = context.commitAsyncWithTicket(readCB)
                        do {
                            if hasShortMoE, case .moe(let moeH) = handles.ffn {
                                context.waitRouterTicket(shortSpTicket, fallbackCommandBuffer: readCB, isMidMegaCB: true)
                                let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
                                if moeH.shardedDownRows > 0 {
                                    let shardRows = moeH.shardedDownRows
                                    let fusedStride = shardRows + 512
                                    let fusedSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: V * fusedStride)
                                    let shardDst = state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: V * shardRows)
                                    for t in 0..<V {
                                        memcpy(shardDst.advanced(by: t * shardRows), fusedSrc.advanced(by: t * fusedStride), shardRows * 4)
                                        memcpy(downGateBase.advanced(by: t * 1_280 + 768), fusedSrc.advanced(by: t * fusedStride + shardRows), 512 * 4)
                                    }
                                }
                                routings.reserveCapacity(V)
                                var guaranteedSet = Set<Int>()
                                var specOnlySet = Set<Int>()
                                for t in 0..<V {
                                    let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                        logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                                        biases: moeH.routerBiasesCPU,
                                        topKLimit: qualityProfile.decodeActiveExperts,
                                        cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                                    )
                                    routings.append(r)
                                    if t == 0 {
                                        for eid in r.expertIDs { guaranteedSet.insert(eid) }
                                    } else {
                                        for eid in r.expertIDs where !guaranteedSet.contains(eid) {
                                            specOnlySet.insert(eid)
                                        }
                                    }
                                }
                                state.verifyBlockRoutings[block.block] = routings
                                let prepared = try experts.beginSpeculativeVerifyLoad(
                                    block: block.block,
                                    guaranteedSortedExperts: guaranteedSet.sorted(),
                                    speculativeOnlySortedExperts: specOnlySet.sorted()
                                )
                                unionOffsets = prepared.offsets
                                unionHandle = prepared.handle
                                unionClaimedPoolSlots = prepared.claimedPoolSlots
                            }
                            guard context.waitCompletionTicketFast(readDoneTicket, fallbackCommandBuffer: readCB) else {
                                throw Mistral5NanoMetalError.commandFailed(
                                    readCB.error?.localizedDescription ?? "nano.verify.sparseShortProj.\(block.block)"
                                )
                            }
                            let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: V * 512)
                            let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: V * 128)
                            for t in 0..<V {
                                let pos = startPosition + t
                                let kvPtr = kvPackBase.advanced(by: t * 512)
                                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                                    _ = try idxStore.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                                }
                                try kvStore.appendReplicatedIfWithinLimit(
                                    globalPosition: pos,
                                    keyBF16: kvPtr,
                                    valueBF16: kvPtr.advanced(by: 256)
                                )
                            }
                            let allVisCB = try makeCommandBuffer()
                            guard let aEnc = context.makeDecodeComputeEncoder(allVisCB) else {
                                throw Mistral5NanoMetalError.commandFailed("cannot create verify short allVis encoder")
                            }
                            for t in 0..<V {
                                pipelines.encodeCoalescedSparseAttention(
                                    encoder: aEnc,
                                    qBuffer: state.sparseFusedProjBuf,
                                    qOffset: t * 1_668 * 4,
                                    keysBuffer: kvStore.replicatedKeysBuffer,
                                    valuesBuffer: kvStore.replicatedValuesBuffer,
                                    scoresBuffer: state.sparseAttnScoresBuf,
                                    scoresOffset: t * 16 * 2_048 * 4,
                                    lseBuffer: state.sparseAttnLSEBuf,
                                    lseOffset: t * 16 * 4,
                                    outBuffer: state.sparseAttnOutBuf,
                                    outOffset: t * 1_024 * 4,
                                    count: startPosition + t + 1,
                                    heads: 4,
                                    compressionMode: kvStore.compressionMode
                                )
                            }
                            var outTotal = UInt32(V * 1_024)
                            aEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
                            aEnc.setBytes(&outTotal, length: 4, index: 1)
                            aEnc.dispatchThreadgroups(
                                MTLSize(width: (V * 1_024 + 63) / 64, height: 1, depth: 1),
                                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                            )
                            dispatchVerifyBatchBF16(
                                encoder: aEnc,
                                weightsOffset: sparseH.wo.offset,
                                x: state.sparseAttnOutBuf,
                                y: state.blockUpdateBuf,
                                rows: hidden,
                                cols: 1_024,
                                tokens: V
                            )
                            aEnc.endEncoding()
                            try commitAndWait(allVisCB, label: "nano.verify.sparseShortAllVis.\(block.block)")
                        } catch {
                            _ = context.waitCompletionTicketFast(readDoneTicket, fallbackCommandBuffer: readCB)
                            for s in unionClaimedPoolSlots { _ = experts.prefetchPool.waitClaimed(slot: s) }
                            _ = try? unionHandle?.wait()
                            throw error
                        }
                    } else {
                        rEnc.endEncoding()
                        try commitAndWait(readCB, label: "nano.verify.sparseRead.\(block.block)")

                        if case .moe(let moeH) = handles.ffn {
                            let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
                            if moeH.shardedDownRows > 0 {
                                let shardRows = moeH.shardedDownRows
                                let fusedStride = shardRows + 512
                                let fusedSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: V * fusedStride)
                                let shardDst = state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: V * shardRows)
                                for t in 0..<V {
                                    memcpy(shardDst.advanced(by: t * shardRows), fusedSrc.advanced(by: t * fusedStride), shardRows * 4)
                                    memcpy(downGateBase.advanced(by: t * 1_280 + 768), fusedSrc.advanced(by: t * fusedStride + shardRows), 512 * 4)
                                }
                            }
                            routings.reserveCapacity(V)
                            var guaranteedSet = Set<Int>()
                            var specOnlySet = Set<Int>()
                            for t in 0..<V {
                                let r = try Mistral5NanoRouterCPU.routeFromPointer(
                                    logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                                    biases: moeH.routerBiasesCPU,
                                    topKLimit: qualityProfile.decodeActiveExperts,
                                    cumulativeMassCap: qualityProfile.routerCumulativeMassCap
                                )
                                routings.append(r)
                                if t == 0 {
                                    for eid in r.expertIDs { guaranteedSet.insert(eid) }
                                } else {
                                    for eid in r.expertIDs where !guaranteedSet.contains(eid) {
                                        specOnlySet.insert(eid)
                                    }
                                }
                            }
                            state.verifyBlockRoutings[block.block] = routings
                            let prepared = try experts.beginSpeculativeVerifyLoad(
                                block: block.block,
                                guaranteedSortedExperts: guaranteedSet.sorted(),
                                speculativeOnlySortedExperts: specOnlySet.sorted()
                            )
                            unionOffsets = prepared.offsets
                            unionHandle = prepared.handle
                            unionClaimedPoolSlots = prepared.claimedPoolSlots
                        }

                        do {
                            try executePrefillSparse(
                                blockIndex: block.block,
                                handles: sparseH,
                                startPosition: startPosition,
                                tokens: V
                            )
                        } catch {
                            for s in unionClaimedPoolSlots { _ = experts.prefetchPool.waitClaimed(slot: s) }
                            _ = try? unionHandle?.wait()
                            throw error
                        }
                    }
                }
            }

            // Conservative Precision-First 2-Block (`m + 1`, plus `m + 2` for `V <= 2`) GPU `specCommandQueue` Lookahead:
            // Avoids over-scheduling low-accuracy `m + 4` prefetches (`29,364 sched` vs `13,330 serv` previously burned `13.4 GiB`
            // of wasted NVMe bandwidth!), keeping ANS2 focused 100% on high-hit `m + 1` & `m + 2` misses!
            var multiVerifySpec: (cb: MTLCommandBuffer, ticket: UInt64, targets: [VerifySpecTarget])?
            if index == 0, let early = earlyOpeningSpec {
                multiVerifySpec = early
                earlyOpeningSpec = nil
            } else if useSpecRouterLookahead && useSpecDuringAttnAR,
                let moeOrd = moeOrdinalByBlockIndex[index]
            {
                var lookaheadIndices: [Int] = []
                var caps: [Int] = []
                if moeOrd + 1 < orderedMoEBlockIndices.count {
                    lookaheadIndices.append(orderedMoEBlockIndices[moeOrd + 1])
                    caps.append(min(8, 3 + 2 * V))
                }
                if moeOrd + 2 < orderedMoEBlockIndices.count {
                    lookaheadIndices.append(orderedMoEBlockIndices[moeOrd + 2])
                    caps.append(4)
                }
                multiVerifySpec = launchMultiBlockVerifySpec(
                    blockIndices: lookaheadIndices,
                    maxPerBlockList: caps
                )
            }

            // Attention Ring All-Reduce (+ piggybacked `V * 192` sharded `down_proj` gather):
            do {
                if case .moe(let moeH) = handles.ffn,
                    moeH.shardedDownRows > 0,
                    let ringColl = collectives as? Mistral5NanoRingCollectives
                {
                    let shardRows = moeH.shardedDownRows
                    let chunkFloats = V * shardRows
                    let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: V * hidden)
                    let shardPtr = UnsafePointer(
                        state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                    let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: V * 1_280)
                    if state.moeDownGatherHostBuf.count < worldSize * chunkFloats {
                        state.moeDownGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                    }
                    try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                        guard let gBase = gBuf.baseAddress else { return }
                        try ringColl.allReduceAndGatherInPlace(
                            reducePointer: reducePtr,
                            reduceCount: V * hidden,
                            localShardPointer: shardPtr,
                            shardCount: chunkFloats,
                            gatheredOutPointer: gBase,
                            layer: block.block,
                            phase: .attention
                        )
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<V {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                    rSrc.advanced(by: t * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(
                        buffer: state.blockUpdateBuf, count: V * hidden, layer: block.block, phase: .attention)
                }
                try harvestMultiBlockVerifySpec(multiVerifySpec)
            } catch {
                if let spec = multiVerifySpec {
                    _ = context.waitCompletionTicketFast(spec.ticket, fallbackCommandBuffer: spec.cb)
                }
                for s in unionClaimedPoolSlots { _ = experts.prefetchPool.waitClaimed(slot: s) }
                _ = try? unionHandle?.wait()
                throw error
            }

            guard let ffnWide = handles.ffnWide, let ffnHandles = handles.ffn else {
                pendingTail = .wideWrite(conn: handles.attentionWide)
                continue
            }

            switch ffnHandles {
            case .dense(let denseH):
                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create verify dense encoder")
                }
                encodeWideWrite(
                    encoder: dEnc,
                    streamsOffset: 0,
                    update: state.blockUpdateBuf,
                    connHandles: handles.attentionWide,
                    tokens: V,
                    maxForget: maxForget
                )
                encodeWideRead(
                    encoder: dEnc,
                    streamsOffset: 0,
                    readHandles: ffnWide.read,
                    output: state.ffnNormedBuf,
                    tokens: V,
                    eps: eps
                )
                dispatchVerifyBatchBF16(
                    encoder: dEnc,
                    weightsOffset: denseH.w1.offset,
                    x: state.ffnNormedBuf,
                    y: state.ffnMidBuf,
                    rows: denseH.localIntermediateSize,
                    cols: hidden,
                    tokens: V
                )
                encodeClampedReLU2(
                    encoder: dEnc,
                    input: state.ffnMidBuf,
                    output: state.ffnActBuf,
                    count: V * denseH.localIntermediateSize
                )
                dispatchVerifyBatchBF16(
                    encoder: dEnc,
                    weightsOffset: denseH.w2.offset,
                    x: state.ffnActBuf,
                    y: state.blockUpdateBuf,
                    rows: hidden,
                    cols: denseH.localIntermediateSize,
                    tokens: V
                )
                dEnc.endEncoding()
                try commitAndWait(dCB, label: "nano.verify.denseFFN.\(block.block)")

                try allReduceInPlace(buffer: state.blockUpdateBuf, count: V * hidden, layer: block.block, phase: .ffn)
                pendingTail = .wideWrite(conn: ffnWide)

            case .moe(let moeH):
                let deferredMoE = try executeVerifyMoE(
                    blockIndex: block.block,
                    attnWide: handles.attentionWide,
                    ffnWide: ffnWide,
                    handles: moeH,
                    tokens: V,
                    tokenRoutings: routings,
                    slabOffsets: unionOffsets,
                    nvmeHandle: unionHandle,
                    claimedPoolSlots: unionClaimedPoolSlots,
                    eps: eps,
                    maxForget: maxForget
                )
                if deferredMoE {
                    pendingTail = .moeFinish(moeH: moeH, ffnWide: ffnWide)
                }
            }
        }

        // 3. Flush final block's deferred tail + snapshot `[V, 3, 3072]` BF16 wide residuals + compute `[V, 3072]` final hiddens
        //    AND `[V, 65536]` local `lm_head` logits in ONE single `batch4_fast` pass (`393 MiB` `lm_head` read ONCE for all `V` tokens!)!
        let wideBytes = 3 * hidden * 2
        let finalCB = try makeCommandBuffer()
        guard let fEnc = context.makeDecodeComputeEncoder(finalCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create verify final readout + lmHead encoder")
        }
        encodePendingVerifyTail(into: fEnc)
        encodeWideRead(
            encoder: fEnc,
            streamsOffset: 0,
            readHandles: trunk.topLevel.finalReadLogitAndNorm,
            output: state.verifyFinalHiddenBuf,
            tokens: V,
            eps: eps
        )
        dispatchVerifyBatchBF16(
            encoder: fEnc,
            weightsOffset: trunk.topLevel.lmHead.offset,
            x: state.verifyFinalHiddenBuf,
            y: state.verifyLocalLogitsBuf,
            rows: trunk.topLevel.lmHeadLocalRows,
            cols: hidden,
            tokens: V
        )
        fEnc.endEncoding()
        try commitAndWait(finalCB, label: "nano.verify.finalLMHead")
        memcpy(state.verifyWideCkptBuf.contents(), state.wideStreamsBuf.contents(), V * wideBytes)

        // Leave slot `0` holding the last (`V - 1`) position until `commitVerifiedPrefix(acceptedDrafts:allTokens:)`
        // finalizes or rewinds in `< 0.08 ms`!
        if V > 1 {
            memcpy(
                state.wideStreamsBuf.contents(),
                state.verifyWideCkptBuf.contents().advanced(by: (V - 1) * wideBytes),
                wideBytes
            )
        }
        processedTokens += V
        processedTokenHistory.append(contentsOf: tokens)
        mtpVerifySteps &+= 1
        if profileEnabled {
            stageProfile.verifyWallNs &+= DispatchTime.now().uptimeNanoseconds &- tVerify0
        }
    }

    /// Commits the accepted prefix `0...acceptedIndex` (`acceptedIndex = acceptedDrafts in 0..<(V)`) of the most recent
    /// `verifyCausalTokens(tokens)` call in **`O(1)` (`< 0.08 ms`) with ZERO target model replay**:
    /// - When `acceptedIndex < V - 1` (partial rejection): copies the in-pass GDP recurrent + conv checkpoint at
    ///   `acceptedIndex` back into `gdpRecurrentStates` / `gdp*ConvStates` (`6.0 MiB` unified RAM `memcpy`), rewinds
    ///   the 8 `NanoSparseKVStore` + `Mistral5NanoIndexerKeyStorage` cursors to `verifySparse*Ckpt[acceptedIndex]`,
    ///   restores `wideStreamsBuf[0]` from `verifyWideCkptBuf[acceptedIndex]`, and trims `processedTokens`!
    /// - Enqueues the `acceptedIndex + 1` verified Eagle `(token, targetFinalHidden)` pairs for the next MTP v2 cycle!
    public func commitVerifiedPrefix(
        acceptedDrafts: Int,
        verifiedTokens: [Int]
    ) throws {
        let V = verifiedTokens.count
        guard acceptedDrafts >= 0, acceptedDrafts < V, V <= NanoSessionState.maxVerifyV else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid commitVerifiedPrefix acceptedDrafts=\(acceptedDrafts) V=\(V)")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let wideBytes = 3 * hidden * 2
        let keepCount = acceptedDrafts + 1 // 1..V
        let dropCount = V - keepCount

        if dropCount > 0 {
            let ckptIdx = acceptedDrafts
            for block in geometry.blocks {
                switch block.mixer {
                case .gdp:
                    guard
                        let q = state.gdpQConvStates[block.block],
                        let k = state.gdpKConvStates[block.block],
                        let v = state.gdpVConvStates[block.block],
                        let r = state.gdpRecurrentStates[block.block],
                        let qCk = state.gdpVerifyQConvCkpt[block.block],
                        let kCk = state.gdpVerifyKConvCkpt[block.block],
                        let vCk = state.gdpVerifyVConvCkpt[block.block],
                        let rCk = state.gdpVerifyRecCkpt[block.block]
                    else { continue }
                    memcpy(q.contents(), qCk.contents().advanced(by: ckptIdx * q.length), q.length)
                    memcpy(k.contents(), kCk.contents().advanced(by: ckptIdx * k.length), k.length)
                    memcpy(v.contents(), vCk.contents().advanced(by: ckptIdx * v.length), v.length)
                    memcpy(r.contents(), rCk.contents().advanced(by: ckptIdx * r.length), r.length)
                case .sparseMQA:
                    if let kv = state.sparseKVStores[block.block],
                        let ownedArr = state.verifySparseOwnedCkpt[block.block],
                        let repArr = state.verifySparseRepCkpt[block.block]
                    {
                        try kv.rewind(ownedRows: ownedArr[ckptIdx], replicatedRows: repArr[ckptIdx])
                    }
                    if let idxStore = state.sparseIndexerKeys[block.block],
                        let idxArr = state.verifyIndexerCkpt[block.block]
                    {
                        try idxStore.rewind(to: idxArr[ckptIdx])
                    }
                }
            }
            memcpy(
                state.wideStreamsBuf.contents(),
                state.verifyWideCkptBuf.contents().advanced(by: ckptIdx * wideBytes),
                wideBytes
            )
            processedTokens -= dropCount
            processedTokenHistory.removeLast(dropCount)
        }

        // Promote ONLY accepted draft tokens' experts (`1...acceptedDrafts`) to MRU + Clock-LFU shield (`< 30 us` across 28 blocks;
        // rejected drafts' cold experts stay unshielded at LRU head and are recycled immediately without polluting L1!):
        if acceptedDrafts > 0 {
            for (bNum, blockRoutings) in state.verifyBlockRoutings where blockRoutings.count > acceptedDrafts {
                var acceptedExpertIDs: [Int] = []
                acceptedExpertIDs.reserveCapacity(acceptedDrafts * 10)
                for j in 1...acceptedDrafts {
                    acceptedExpertIDs.append(contentsOf: blockRoutings[j].expertIDs)
                }
                experts.promoteAcceptedDraftExperts(block: bNum, expertIDs: acceptedExpertIDs)
            }
        }
        if let recorder = v2TraceRecorder {
            for bNum in orderedMoEBlockIndices {
                if let blockRoutings = state.verifyBlockRoutings[bNum], !blockRoutings.isEmpty {
                    let countToRecord = min(keepCount, blockRoutings.count)
                    recorder.recordBatch(
                        blockIndex: bNum,
                        routings: Array(blockRoutings.prefix(countToRecord)),
                        shortcutFloat32Ptr: nil,
                        tokenCount: countToRecord
                    )
                }
            }
        }

        // Update MTP Eagle queue with the exact target final hidden states of the `keepCount` verified tokens:
        // Prior to `verifyCausalTokens`, `mtpPendingEagleHiddens` held `[h_prev]` (`3072` floats) waiting for `verifiedTokens[0]` (`bonus`),
        // OR was already drained before Draft Step 1!
        // Note: During `stepSpeculativeMTP`, Draft Step 1 already consumed `(bonus, h_prev)` at MTP position `P - 1`
        // and was rewound to right AFTER `bonus` (`P`)!
        // Therefore, for accepted drafts `d_0 .. d_{acceptedDrafts - 1}`, MTP needs pairs:
        //   `(verifiedTokens[1], verifyFinalHidden[0])`, ..., `(verifiedTokens[acceptedDrafts], verifyFinalHidden[acceptedDrafts - 1])`
        // PLUS `verifyFinalHidden[acceptedDrafts]` waiting to pair with the newly sampled `nextBonus`!
        if let mtp = mtpDraftEngine {
            mtp.recordActiveCandidateTokens(verifiedTokens)
            let hidBase = state.verifyFinalHiddenBuf.contents().bindMemory(to: Float.self, capacity: V * hidden)
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            for j in 0..<acceptedDrafts {
                mtpPendingEagleTokens.append(verifiedTokens[j + 1])
                mtpPendingEagleHiddens.append(
                    contentsOf: UnsafeBufferPointer(start: hidBase.advanced(by: j * hidden), count: hidden)
                )
            }
            // Trailing target hidden state `verifyFinalHidden[acceptedDrafts]` awaits `nextBonus` on the next MTP cycle!
            mtpPendingEagleHiddens.append(
                contentsOf: UnsafeBufferPointer(start: hidBase.advanced(by: acceptedDrafts * hidden), count: hidden)
            )
        }
        if profileEnabled {
            stageProfile.tokens += keepCount
        }
    }

    /// Pointer to slot `slot` (`0..<V`) of `verifyLocalLogitsBuf` (`65,536` floats/slot) after `verifyCausalTokens`.
    public func verifyLocalLogitsPointer(slot: Int) -> UnsafePointer<Float> {
        let localRows = trunk.topLevel.lmHeadLocalRows
        return UnsafePointer(
            state.verifyLocalLogitsBuf.contents()
                .advanced(by: slot * localRows * 4)
                .bindMemory(to: Float.self, capacity: localRows)
        )
    }

    // MARK: - Session-Aware L1 Sizing (`V3-IDEA-65`) & Rolling 16-Step Adaptive MTP `K` Gate (`V3-IDEA-67`)

    private final class AdaptiveMTPGateRegistry: @unchecked Sendable {
        let lock = NSLock()
        var gates: [ObjectIdentifier: NanoAdaptiveMTPGate] = [:]
        var lastProfileTokens: [ObjectIdentifier: Int] = [:]
    }

    private static let adaptiveMTPGateRegistry = AdaptiveMTPGateRegistry()

    /// Resolves session-count-aware default `expertSlab` `L1` slots (`V3-IDEA-65` + `V3-IDEA-67`):
    /// - `sharedKV == true` (`4x1M` profile): capped at `2,048` (`TTDD_NANO_SHARED_KV_L1_SLOTS`).
    /// - `1`-session (`!enableMultiSessionSlots || maxSessions <= 1`): preserves `2,224` (`0%` `shardDown` + `q8` expanded KV)
    ///   plus `qualityProfile.bonusL1SlotsFromQ8Trunk`, keeping main target L1 `>= 2,144` alongside `mtpCache` (`160..224`) when `enableMTP`.
    /// - `2`-session (`enableMultiSessionSlots && maxSessions == 2`): `2` slots x `16,384` hot KV rows/rank uses the exact same
    ///   KV hot RAM as `4` slots x `8,192` rows/rank while saving `2` GDP slot arenas (`+12.76 MiB` = `+16` slots) plus `L2 = 128`
    ///   vs `256` (`+104 MiB` RAM), unlocking **`2,256` wired L1 slots** at `0%` BF16 trunk + `q8` expanded KV (`IOGPU < 4,270 MiB < 4,300 MiB`),
    ///   scaling cleanly with `shardDown`/`shardUp`, `kvMode`, and Q8-trunk bonus slots (and keeping main target L1 `>= 2,144` when `enableMTP`!).
    ///   Optional env override: `TTDD_NANO_TWO_SESSION_L1_BASE` (default `2,200` before `+16` `shardDown` and `+40` `q8` expanded KV = `2,256`).
    /// - `3..4`-session (`enableMultiSessionSlots && maxSessions >= 3`): preserves `2,152..2,224` + Q8-trunk bonus.
    public static func resolvedDefaultL1Slots(
        enableMultiSessionSlots: Bool,
        maxSessions: Int,
        sharedKV: Bool,
        shardDown: Bool,
        shardUp: Bool,
        qualityProfile: NanoQualityLossProfile,
        kvMode: NanoKVCompressionMode,
        expandHotKV: Bool,
        enableMTP: Bool
    ) -> Int {
        let env = ProcessInfo.processInfo.environment
        let sharedKVL1Cap = max(1_024, Int(env["TTDD_NANO_SHARED_KV_L1_SLOTS"] ?? "") ?? 2_048)
        let effectiveSessions = enableMultiSessionSlots ? max(1, maxSessions) : 1
        let isMulti = enableMultiSessionSlots && effectiveSessions > 1

        let kvProfile = (qualityProfile.kvMode == kvMode)
            ? qualityProfile
            : NanoQualityLossProfile(
                tierPercent: qualityProfile.tierPercent,
                q8TrunkScope: qualityProfile.q8TrunkScope,
                decodeActiveExperts: qualityProfile.decodeActiveExperts,
                prefillActiveExperts: qualityProfile.prefillActiveExperts,
                prefillMaxUniqueExpertsPerBlock: qualityProfile.prefillMaxUniqueExpertsPerBlock,
                prefillChunkTokens: qualityProfile.prefillChunkTokens,
                routerCumulativeMassCap: qualityProfile.routerCumulativeMassCap,
                kvMode: kvMode,
                dsaWindowTokens: qualityProfile.dsaWindowTokens,
                mtpRelaxLogitTolerance: qualityProfile.mtpRelaxLogitTolerance,
                mtpMinProbRatio: qualityProfile.mtpMinProbRatio,
                mtpMaxDrafts: qualityProfile.mtpMaxDrafts,
                mtpDraftActiveExperts: qualityProfile.mtpDraftActiveExperts,
                skippedMoEBlockNumbers: qualityProfile.skippedMoEBlockNumbers
            )
        let kvBonusL1 = kvProfile.bonusL1SlotsFromKVCompression(
            multiSession: isMulti,
            expandHotWindow: expandHotKV
        )
        let q8Bonus = qualityProfile.bonusL1SlotsFromQ8Trunk
        let isolatedMTPSlots = enableMTP ? (q8Bonus >= 1_000 ? 224 : NanoExpertResidency.defaultMTPIsolatedSlots) : 0

        if sharedKV {
            let baseL1 = (shardDown && shardUp)
                ? Self.defaultL1SlotsShardedDownUp
                : (shardDown ? Self.defaultL1SlotsShardedDown : Self.defaultL1Slots)
            let afterMTP = enableMTP ? max(1_024, baseL1 - 128) : baseL1
            let multiReserve = (isMulti && enableMTP) ? 384 : 0
            let computed = (isMulti ? max(1_024, afterMTP - 96 - multiReserve) : afterMTP) + q8Bonus + kvBonusL1
            return min(computed, sharedKVL1Cap)
        }

        if !isMulti {
            // 1-Session profile (`single-stream` or `maxSessions == 1`):
            let baseL1 = (shardDown && shardUp)
                ? Self.defaultL1SlotsShardedDownUp
                : (shardDown ? Self.defaultL1SlotsShardedDown : Self.defaultL1Slots)
            var total = baseL1 + q8Bonus + kvBonusL1
            if enableMTP {
                // Keep main routed L1 (`total - isolatedMTPSlots`) >= 2,144 (`2,304` total with `160` isolated MTP slots
                // at `0%` `shardDown` + `q8` expanded KV, well within 1-session `IOGPU` budget since `L2` isn't multi-slot!).
                total = max(2_144 + isolatedMTPSlots, (baseL1 - 128) + q8Bonus + kvBonusL1)
            }
            return total
        }

        if effectiveSessions == 2 {
            // 2-Session profile (`V3-IDEA-65`):
            // Default base = `2,200` (+16 for `shardDown` -> `2,216`; +80 for `shardDown && shardUp` -> `2,280`)
            // + `kvBonusL1` (`+40` for `q8Group64` expanded hot = `2,256` at `0%` default!) + `q8Bonus`.
            let twoSessionBase = max(1_024, Int(env["TTDD_NANO_TWO_SESSION_L1_BASE"] ?? "") ?? 2_200)
            let shardBonus = (shardDown && shardUp)
                ? (Self.defaultL1SlotsShardedDownUp - Self.defaultL1Slots) // +80
                : (shardDown ? (Self.defaultL1SlotsShardedDown - Self.defaultL1Slots) : 0) // +16 or 0
            var total = twoSessionBase + shardBonus + q8Bonus + kvBonusL1
            if enableMTP {
                // Keep main routed L1 (`total - isolatedMTPSlots`) >= 2,144 at `0%` (`2,304` total with `160` MTP slots,
                // verified `0` swapouts), while reserving `-384` multi-session MTP headroom (`NanoMTPDraftEngine` KV/linear
                // + concurrent `64K` 2-slot hot KV + `128`-slot L2) when `q8Bonus > 0` (`1%..5%` tiers) so 8 GB nodes boot
                // and run concurrent `D = 2` + `MTP` with `0` swapouts (`2,448` total at `1%`, matching `4`-session MTP + `+224` 2-slot headroom!).
                let mtpReserve = q8Bonus > 0 ? 384 : 96
                let afterReserve = max(1_024, (twoSessionBase - mtpReserve) + shardBonus) + q8Bonus + kvBonusL1
                total = max(2_144 + isolatedMTPSlots, afterReserve)
            }
            return total
        }

        // 3..4-Session profile (`continuous-four` with `maxSessions in 3..4`):
        let baseL1 = (shardDown && shardUp)
            ? Self.defaultL1SlotsShardedDownUp
            : (shardDown ? Self.defaultL1SlotsShardedDown : Self.defaultL1Slots)
        let afterMTP = enableMTP ? max(1_024, baseL1 - 128) : baseL1
        let multiSessionMTPL1Reserve = enableMTP ? 384 : 0
        return max(1_024, afterMTP - 96 - multiSessionMTPL1Reserve) + q8Bonus + kvBonusL1
    }

    /// Snapshot of this backend instance's rolling 16-step adaptive MTP gate (`V3-IDEA-67`).
    public var currentAdaptiveMTPGate: NanoAdaptiveMTPGate {
        let id = ObjectIdentifier(self)
        Self.adaptiveMTPGateRegistry.lock.lock()
        defer { Self.adaptiveMTPGateRegistry.lock.unlock() }
        if let existing = Self.adaptiveMTPGateRegistry.gates[id] {
            return existing
        }
        let fresh = NanoAdaptiveMTPGate()
        Self.adaptiveMTPGateRegistry.gates[id] = fresh
        return fresh
    }

    private func defaultAdaptiveMTPEnabled() -> Bool {
        let env = ProcessInfo.processInfo.environment
        if let explicit = env["TTDD_NANO_MTP_ADAPTIVE"] {
            return explicit != "0"
        }
        // At `0%` lossless (`tierPercent == 0`, no Q8 trunk bonus slots and strict exact verification) without an
        // explicit `TTDD_NANO_MTP_K` override, enable rolling 16-step L1 hit-rate gating by default so cold `< 88%`
        // sessions run at `K = 0` (`0` speculative NVMe reads) and ramp to `K = 2` once L1 warms (`>= 93%`).
        // Quality-loss tiers (`1%..5%`) and explicit `TTDD_NANO_MTP_K` probes keep eager `K = maxConfiguredK` unless
        // `TTDD_NANO_MTP_ADAPTIVE=1` is explicitly requested.
        return qualityProfile.tierPercent == 0 && env["TTDD_NANO_MTP_K"] == nil
    }

    public func resetAdaptiveMTPGate() {
        let id = ObjectIdentifier(self)
        let enabled = defaultAdaptiveMTPEnabled()
        Self.adaptiveMTPGateRegistry.lock.lock()
        Self.adaptiveMTPGateRegistry.gates[id] = NanoAdaptiveMTPGate(adaptiveEnabled: enabled)
        Self.adaptiveMTPGateRegistry.lastProfileTokens[id] = stageProfile.tokens
        Self.adaptiveMTPGateRegistry.lock.unlock()
    }

    private func queryAdaptiveMTPDraftCount(maxConfiguredK: Int) -> Int {
        let id = ObjectIdentifier(self)
        let enabled = defaultAdaptiveMTPEnabled()
        Self.adaptiveMTPGateRegistry.lock.lock()
        defer { Self.adaptiveMTPGateRegistry.lock.unlock() }
        // Optional automatic reset when `resetProfile()` zeroed `stageProfile.tokens` and
        // `TTDD_NANO_MTP_ADAPTIVE_RESET_ON_PROFILE == "1"`.
        let curProfTokens = stageProfile.tokens
        if let prevProfTokens = Self.adaptiveMTPGateRegistry.lastProfileTokens[id],
            curProfTokens < prevProfTokens,
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_ADAPTIVE_RESET_ON_PROFILE"] == "1"
        {
            Self.adaptiveMTPGateRegistry.gates[id] = NanoAdaptiveMTPGate(adaptiveEnabled: enabled)
        }
        Self.adaptiveMTPGateRegistry.lastProfileTokens[id] = curProfTokens
        var gate = Self.adaptiveMTPGateRegistry.gates[id] ?? NanoAdaptiveMTPGate(adaptiveEnabled: enabled)
        if gate.adaptiveEnabled != enabled {
            var next = NanoAdaptiveMTPGate(adaptiveEnabled: enabled)
            if enabled {
                next.recordExpertStep(l1Hits: UInt64(gate.sumHits16), nonL1Lookups: gate.sumTotal16 >= gate.sumHits16 ? (gate.sumTotal16 - gate.sumHits16) : 0)
            }
            gate = next
        }
        let recommended = gate.recommendedDraftCount(maxConfiguredK: maxConfiguredK)
        Self.adaptiveMTPGateRegistry.gates[id] = gate
        return recommended
    }

    private func recordAdaptiveMTPStepTelemetry(
        l1HitsDelta: UInt64,
        nonL1Delta: UInt64,
        proposedDrafts: Int,
        acceptedDrafts: Int
    ) {
        let id = ObjectIdentifier(self)
        let enabled = defaultAdaptiveMTPEnabled()
        Self.adaptiveMTPGateRegistry.lock.lock()
        var gate = Self.adaptiveMTPGateRegistry.gates[id] ?? NanoAdaptiveMTPGate(adaptiveEnabled: enabled)
        gate.recordExpertStep(l1Hits: l1HitsDelta, nonL1Lookups: nonL1Delta)
        if proposedDrafts > 0 {
            gate.recordDraftOutcome(proposed: proposedDrafts, accepted: acceptedDrafts)
        }
        Self.adaptiveMTPGateRegistry.gates[id] = gate
        Self.adaptiveMTPGateRegistry.lastProfileTokens[id] = stageProfile.tokens
        Self.adaptiveMTPGateRegistry.lock.unlock()
    }

    /// Runs ONE complete Clean-Sheet MTP v2 speculative cycle (`Phase 1B Milestones D0–D3`):
    /// 1. Given `currentBonusToken` (already sampled from the previous step, not yet advanced through target!),
    ///    batches any accepted Eagle prefix pairs + `(currentBonusToken, h_last)` through `NanoMTPDraftEngine` (`Draft Step 1`),
    ///    captures `mtpSnapAfterBonus`, and drafts up to `maxDrafts` (`1..3`) tokens using the `24 MiB` Fast Shortlist `lm_head`
    ///    with adaptive top-1 margin early stopping!
    /// 2. Rewinds `NanoMTPDraftEngine` to `mtpSnapAfterBonus` in `O(1)` (`< 1 us`) and runs `verifyCausalTokens([currentBonusToken] + drafts)`
    ///    across all `V = 1 + drafts.count` positions in **one** 40-block pass!
    /// 3. Performs single-hop `V`-slot distributed verification (`greedy` or exact `min_p` stochastic rejection/target sampling
    ///    across all 4 ranks in lockstep!), calls `commitVerifiedPrefix` (`< 0.08 ms`, **zero target replay!**), and returns
    ///    `(acceptedDraftTokens, nextBonusToken)` — so the caller emits `currentBonusToken` (already emitted!), all `acceptedDraftTokens`,
    ///    AND `nextBonusToken` (`1 + acceptedDrafts` newly generated tokens in a single cycle!)!
    public func stepSpeculativeMTP(
        currentBonusToken: Int,
        maxDrafts: Int = 3,
        baseSampling: Mistral5NanoServeSampling,
        stepSeedBase: UInt64,
        eosID: Int,
        cancelRequested: Bool = false
    ) throws -> (acceptedDrafts: [Int], nextBonusToken: Int) {
        let configuredK = min(NanoSessionState.maxVerifyV - 1, max(1, maxDrafts))
        let adaptiveK = queryAdaptiveMTPDraftCount(maxConfiguredK: configuredK)
        let l1Before = experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount
        let nonL1Before = experts.nvmeDemandCount

        guard let mtp = mtpDraftEngine,
            adaptiveK > 0,
            !tokenMaskActive,
            !baseSampling.captureLogprobs,
            processedTokens + adaptiveK + 1 <= state.contextLimit
        else {
            // Fast `K = 0` single-token path when adaptive gate holds `K = 0` (cold resident hit `< 88%` or 2-step warmup)
            // or when constrained/logprobs/near context ceiling (`0` MTP draft overhead, 100% bit-identical greedy & `min_p` RNG `stepSeedBase`!):
            let mtpL1Before = experts.mtpCache?.hits ?? 0
            let mtpMissBefore = experts.mtpCache?.misses ?? 0
            try advanceSingleToken(token: currentBonusToken)
            let mtpL1Delta = (experts.mtpCache?.hits ?? 0) &- mtpL1Before
            let mtpMissDelta = (experts.mtpCache?.misses ?? 0) &- mtpMissBefore
            let rawL1Delta = (experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount) &- l1Before
            let rawNonL1Delta = experts.nvmeDemandCount &- nonL1Before
            let mainL1Delta = rawL1Delta >= mtpL1Delta ? (rawL1Delta &- mtpL1Delta) : 0
            let mainNonL1Delta = rawNonL1Delta >= mtpMissDelta ? (rawNonL1Delta &- mtpMissDelta) : 0
            recordAdaptiveMTPStepTelemetry(
                l1HitsDelta: mainL1Delta,
                nonL1Delta: mainNonL1Delta,
                proposedDrafts: 0,
                acceptedDrafts: 0
            )
            let s = Mistral5NanoServeSampling(
                temperature: baseSampling.temperature,
                topK: baseSampling.topK,
                topP: baseSampling.topP,
                minP: baseSampling.minP,
                seed: stepSeedBase,
                captureLogprobs: baseSampling.captureLogprobs,
                topLogprobs: baseSampling.topLogprobs
            )
            let nextTok = try sampleNextToken(sampling: s, cancelRequested: cancelRequested)
            return ([], nextTok)
        }
        let clampedK = adaptiveK

        let hidden = Mistral5NanoModelGeometry.hiddenSize
        // Ensure `mtpPendingEagleHiddens` has `(mtpPendingEagleTokens.count + 1) * hidden` floats AND `mtp.nextPosition`
        // aligns with `processedTokens` (if Slot 0 previously decoded inside a `D >= 2` multi-slot batch, fall back cleanly to `K = 0`!):
        guard mtpPendingEagleHiddens.count == (mtpPendingEagleTokens.count + 1) * hidden,
            mtp.nextPosition + mtpPendingEagleTokens.count == max(0, processedTokens - 1)
        else {
            mtpDesyncFallbackCount &+= 1
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
            mtpPendingEagleHiddens.removeAll(keepingCapacity: true)
            try advanceSingleToken(token: currentBonusToken)
            let mainL1Delta = (experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount) &- l1Before
            let mainNonL1Delta = experts.nvmeDemandCount &- nonL1Before
            recordAdaptiveMTPStepTelemetry(
                l1HitsDelta: mainL1Delta,
                nonL1Delta: mainNonL1Delta,
                proposedDrafts: 0,
                acceptedDrafts: 0
            )
            let s = Mistral5NanoServeSampling(
                temperature: baseSampling.temperature,
                topK: baseSampling.topK,
                topP: baseSampling.topP,
                minP: baseSampling.minP,
                seed: stepSeedBase,
                captureLogprobs: baseSampling.captureLogprobs,
                topLogprobs: baseSampling.topLogprobs
            )
            let nextTok = try sampleNextToken(sampling: s, cancelRequested: cancelRequested)
            return ([], nextTok)
        }

        // 1. Batched Catch-Up + Draft Step 1 (`batch(A)` where `A = mtpPendingEagleTokens.count + 1 in 1..4`):
        let tDraft0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
        if mtpPendingEagleHiddens.isEmpty {
            let hPtr = state.finalHiddenBuf.contents().bindMemory(to: Float.self, capacity: hidden)
            mtpPendingEagleHiddens.append(contentsOf: UnsafeBufferPointer(start: hPtr, count: hidden))
            mtpPendingEagleTokens.removeAll(keepingCapacity: true)
        }
        mtpPendingEagleTokens.append(currentBonusToken)
        let catchupTokens = mtpPendingEagleTokens
        let lastSlot = catchupTokens.count - 1
        var lastDraftHiddenPtr = try mtpPendingEagleHiddens.withUnsafeBufferPointer { hBuf -> UnsafePointer<Float> in
            guard let hBase = hBuf.baseAddress else {
                throw Mistral5NanoMetalError.invalidBuffer("empty MTP Eagle hidden buffer")
            }
            return try mtp.forwardBatch(tokens: catchupTokens, targetHiddensPtr: hBase)
        }
        mtpPendingEagleTokens.removeAll(keepingCapacity: true)
        mtpPendingEagleHiddens.removeAll(keepingCapacity: true)

        // Snapshot MTP KV/indexer cursors right AFTER `currentBonusToken` (`O(1)` 4-int struct!):
        let mtpSnapAfterBonus = mtp.captureCursorSnapshot()

        let useShortlist = ProcessInfo.processInfo.environment["TTDD_NANO_MTP_SHORTLIST"] != "0"
        // Confidence-gated `c1` skip-verify (`TTDD_NANO_MTP_C1_MIN_MARGIN`):
        // At `0%` lossless (`mtpRelaxLogitTolerance == 0`), target verification computes exact top-10 experts for every
        // verified candidate, so `1.25 / 1.75 / 1.25` avoids speculative NVMe reads on low-margin tokens (`~63%+` acceptance,
        // `-36%` NVMe reads vs `0.45`). When `mtpRelaxLogitTolerance > 0` (`1%..5%` tiers), keep `c1` eager so we enter
        // single-pass `verifyCausalTokens` often, while keeping `d_2` (`V = 3`) and `d_3` (`V = 4`) confidence-selective so
        // low-margin continuations do not pull speculative cold NVMe expert slices!
        let relaxShift = min(Float(0.95), qualityProfile.mtpRelaxLogitTolerance * 0.45)
        let defaultC1Min = String(format: "%.2f", max(Float(0.35), Float(1.25) - (relaxShift * 0.90)))
        let defaultStopMin = String(format: "%.2f", max(Float(0.95), Float(1.75) - (relaxShift * 0.70)))
        let defaultD2Min = String(format: "%.2f", max(Float(0.75), Float(1.25) - (relaxShift * 0.45)))
        let c1MinMargin = Float(
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_C1_MIN_MARGIN"] ?? defaultC1Min
        ) ?? max(Float(0.35), Float(1.25) - (relaxShift * 0.90))
        let adaptiveStopMargin = Float(
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_STOP_MARGIN"] ?? defaultStopMin
        ) ?? max(Float(0.95), Float(1.75) - (relaxShift * 0.70))
        let d2MinMargin = Float(
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_D2_MIN_MARGIN"] ?? defaultD2Min
        ) ?? max(Float(0.75), Float(1.25) - (relaxShift * 0.45))
        let d3MinMargin = Float(
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_D3_MIN_MARGIN"] ?? ""
        ) ?? max(Float(1.35), d2MinMargin + 0.55)
        let shortlistFallbackMargin = Float(
            ProcessInfo.processInfo.environment["TTDD_NANO_MTP_FALLBACK_MARGIN"] ?? "0.50"
        ) ?? 0.50
        let allowC1FullFallback = ProcessInfo.processInfo.environment["TTDD_NANO_MTP_FULL_FALLBACK"] != "0"

        let c1 = try mtp.sampleDraftToken(
            fromHiddenSlot: lastSlot,
            useShortlist: useShortlist,
            fallbackMarginThreshold: shortlistFallbackMargin,
            allowFullFallback: allowC1FullFallback
        )
        if c1.top1Margin < c1MinMargin {
            if profileEnabled {
                stageProfile.mtpDraftWallNs &+= DispatchTime.now().uptimeNanoseconds &- tDraft0
            }
            // Rewind MTP cursors to `mtpSnapAfterBonus` (`mtpPendingEagleTokens/Hiddens` were already drained in `mtp.forwardBatch(catchupTokens)` above!),
            // advance `currentBonusToken` via fast 1-token decode (`computeLocalLogitsPointer` automatically queues `h_{currentBonus}`!), and sample `nextTok`!
            try mtp.rewind(to: mtpSnapAfterBonus)
            let mainL1BeforeSingle = experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount
            let mainNonL1BeforeSingle = experts.nvmeDemandCount
            try advanceSingleToken(token: currentBonusToken)
            recordAdaptiveMTPStepTelemetry(
                l1HitsDelta: (experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount) &- mainL1BeforeSingle,
                nonL1Delta: experts.nvmeDemandCount &- mainNonL1BeforeSingle,
                proposedDrafts: 0,
                acceptedDrafts: 0
            )
            let s = Mistral5NanoServeSampling(
                temperature: baseSampling.temperature,
                topK: baseSampling.topK,
                topP: baseSampling.topP,
                minP: baseSampling.minP,
                seed: stepSeedBase,
                captureLogprobs: false,
                topLogprobs: 0
            )
            let nextTok = try sampleNextToken(sampling: s, cancelRequested: cancelRequested)
            return ([], nextTok)
        }

        var drafts: [Int] = []
        drafts.reserveCapacity(clampedK)
        drafts.append(c1.tokenID)

        // Adaptive confidence-gated Draft Steps `2..clampedK` (`Pillar 6`):
        // Stop drafting early if `c_prev` hit `eosID` or had high entropy (`top1Margin < requiredStop`),
        // and only append `candNext` when `candNext.top1Margin >= requiredNextMargin` (`d3` uses a stricter threshold)!
        var prevCand = c1
        var draftHiddenScratch = [Float](repeating: 0, count: hidden)
        while drafts.count < clampedK
            && prevCand.tokenID != eosID
            && prevCand.top1Margin >= (drafts.count == 1 ? adaptiveStopMargin : max(adaptiveStopMargin, d3MinMargin))
        {
            memcpy(&draftHiddenScratch, lastDraftHiddenPtr, hidden * 4)
            lastDraftHiddenPtr = try draftHiddenScratch.withUnsafeBufferPointer { hBuf -> UnsafePointer<Float> in
                guard let hBase = hBuf.baseAddress else {
                    throw Mistral5NanoMetalError.invalidBuffer("empty draft hidden scratch")
                }
                return try mtp.forwardBatch(tokens: [prevCand.tokenID], targetHiddensPtr: hBase)
            }
            let candNext = try mtp.sampleDraftToken(
                fromHiddenSlot: 0,
                useShortlist: useShortlist,
                fallbackMarginThreshold: shortlistFallbackMargin,
                allowFullFallback: false
            )
            let requiredNextMargin = drafts.count == 1 ? d2MinMargin : d3MinMargin
            if candNext.top1Margin < requiredNextMargin {
                break
            }
            drafts.append(candNext.tokenID)
            prevCand = candNext
        }
        mtpProposedDraftCount &+= UInt64(drafts.count)

        // Rewind MTP cursors back to `mtpSnapAfterBonus` in `O(1)` before target verification!
        try mtp.rewind(to: mtpSnapAfterBonus)
        if profileEnabled {
            stageProfile.mtpDraftWallNs &+= DispatchTime.now().uptimeNanoseconds &- tDraft0
        }

        // 2. Single-pass Causal `V`-Token Target Verification (`V = 1 + drafts.count in 2..4`):
        let mainL1BeforeVerify = experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount
        let mainNonL1BeforeVerify = experts.nvmeDemandCount
        var verifyBatch = [Int]()
        verifyBatch.reserveCapacity(1 + drafts.count)
        verifyBatch.append(currentBonusToken)
        verifyBatch.append(contentsOf: drafts)
        try verifyCausalTokens(tokens: verifyBatch)
        let mainL1VerifyDelta = (experts.l1HitCount &+ experts.l2HitCount &+ experts.prefetchHitCount) &- mainL1BeforeVerify
        let mainNonL1VerifyDelta = experts.nvmeDemandCount &- mainNonL1BeforeVerify

        // 3. Single-Hop Multi-Position Distributed Sampling & Verification (`Milestone D2.1`):
        let V = verifyBatch.count
        let verified = try sampleVerifiedTargetTokens(
            positions: V,
            drafts: drafts,
            baseSampling: baseSampling,
            stepSeedBase: stepSeedBase,
            cancelRequested: cancelRequested
        )
        let targetTokens = verified.tokens

        var acceptedCount = 0
        let relaxTol = qualityProfile.mtpRelaxLogitTolerance
        let minProbRatio = qualityProfile.mtpMinProbRatio
        let logProbRatioFloor: Float = (minProbRatio < 0.9999 && minProbRatio > 0)
            ? -log(minProbRatio)
            : 0
        let effectiveLogitTol = max(relaxTol, logProbRatioFloor)
        while acceptedCount < drafts.count {
            let dTok = drafts[acceptedCount]
            let tTok = targetTokens[acceptedCount]
            var accepted = (tTok == dTok)
            if !accepted && effectiveLogitTol > 0 {
                // Guard Tekken special control tokens (`0..<1000`: `<unk>`, `<s>`, `</s>`, `[INST]`, `[TOOL_CALLS]`, `[ARGS]`, `[THINK]`, `[/THINK]`, etc.)
                // while allowing ordinary Tekken single-byte/ASCII/whitespace tokens (`1000+`, e.g. `' '` = 1032, `'\n'` = 1010) to accept!
                let isSpecialBoundary = (dTok < 1_000) || (tTok < 1_000) || (dTok == eosID) || (tTok == eosID)
                if !isSpecialBoundary {
                    let dLogit = verified.draftLogits[acceptedCount]
                    let tLogit = verified.targetLogits[acceptedCount]
                    if dLogit.isFinite && tLogit.isFinite {
                        accepted = (dLogit + effectiveLogitTol >= tLogit)
                    } else {
                        accepted = try isDraftWithinLogitTolerance(
                            slot: acceptedCount,
                            draftToken: dTok,
                            targetToken: tTok,
                            tolerance: effectiveLogitTol
                        )
                    }
                }
            }
            if accepted {
                acceptedCount += 1
                if dTok == eosID {
                    break
                }
            } else {
                break
            }
        }
        mtpAcceptedDraftCount &+= UInt64(acceptedCount)
        recordAdaptiveMTPStepTelemetry(
            l1HitsDelta: mainL1VerifyDelta,
            nonL1Delta: mainNonL1VerifyDelta,
            proposedDrafts: drafts.count,
            acceptedDrafts: acceptedCount
        )
        let nextBonus = targetTokens[acceptedCount]

        // 4. `< 0.08 ms` Zero-Replay Rollback / Commit to `acceptedCount`:
        try commitVerifiedPrefix(acceptedDrafts: acceptedCount, verifiedTokens: verifyBatch)
        return (Array(drafts.prefix(acceptedCount)), nextBonus)
    }

    private func isDraftWithinLogitTolerance(
        slot: Int,
        draftToken: Int,
        targetToken: Int,
        tolerance: Float
    ) throws -> Bool {
        let localCount = trunk.topLevel.lmHeadLocalRows
        let localStart = rank * localCount
        let lPtr = verifyLocalLogitsPointer(slot: slot)
        let localDraftLogit: Float = (draftToken >= localStart && draftToken < localStart + localCount)
            ? lPtr[draftToken - localStart]
            : -Float.infinity
        let localTargetLogit: Float = (targetToken >= localStart && targetToken < localStart + localCount)
            ? lPtr[targetToken - localStart]
            : -Float.infinity
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            var pair = (localDraftLogit.bitPattern, localTargetLogit.bitPattern)
            var gathered = [(UInt32, UInt32)](repeating: (0, 0), count: worldSize)
            try withUnsafeBytes(of: &pair) { sRaw in
                try gathered.withUnsafeMutableBytes { rRaw in
                    if let sb = sRaw.baseAddress, let rb = rRaw.baseAddress {
                        try ringColl.allGatherRaw(local: sb, output: rb, chunkBytes: 8, layer: 0xFD)
                    }
                }
            }
            var dVal = -Float.infinity
            var tVal = -Float.infinity
            for r in 0..<worldSize {
                let dv = Float(bitPattern: gathered[r].0)
                let tv = Float(bitPattern: gathered[r].1)
                if dv.isFinite && dv > dVal { dVal = dv }
                if tv.isFinite && tv > tVal { tVal = tv }
            }
            return dVal.isFinite && tVal.isFinite && (dVal + tolerance >= tVal)
        }
        if worldSize == 1 || !(collectives is Mistral5NanoRingCollectives) {
            let localSlice = Array(UnsafeBufferPointer(start: lPtr, count: localCount))
            let all = try collectives.allGatherLogits(localSlice)
            guard draftToken >= 0, draftToken < all.count, targetToken >= 0, targetToken < all.count else {
                return false
            }
            let dVal = all[draftToken]
            let tVal = all[targetToken]
            return dVal.isFinite && tVal.isFinite && (dVal + tolerance >= tVal)
        }
        return false
    }

    private func sampleVerifiedTargetTokens(
        positions V: Int,
        drafts: [Int],
        baseSampling: Mistral5NanoServeSampling,
        stepSeedBase: UInt64,
        cancelRequested: Bool
    ) throws -> (tokens: [Int], draftLogits: [Float], targetLogits: [Float]) {
        let localCount = trunk.topLevel.lmHeadLocalRows
        let localStart = rank * localCount
        let localCancel = (rank == 0 && cancelRequested)
        let negInfVec = [Float](repeating: -.infinity, count: max(0, drafts.count))

        // Fast single-hop batched ring path (`V * 12 B <= 96 B` for greedy including zero-extra-hop `draftLogit`!):
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            if baseSampling.temperature == 0 {
                var sendTriples = [UInt32](repeating: 0, count: V * 3)
                for p in 0..<V {
                    let lPtr = verifyLocalLogitsPointer(slot: p)
                    var bestVal = -Float.infinity
                    var bestIdx = 0
                    for i in 0..<localCount {
                        let v = lPtr[i].isNaN ? -Float.infinity : lPtr[i]
                        if v > bestVal {
                            bestVal = v
                            bestIdx = i
                        }
                    }
                    var encIdx = UInt32(bestIdx)
                    if p == 0 && localCancel { encIdx |= Self.cancelWireBit }
                    let localDraftVal: Float
                    if p < drafts.count {
                        let dTok = drafts[p]
                        localDraftVal = (dTok >= localStart && dTok < localStart + localCount)
                            ? lPtr[dTok - localStart]
                            : -Float.infinity
                    } else {
                        localDraftVal = -Float.infinity
                    }
                    sendTriples[p * 3] = bestVal.bitPattern
                    sendTriples[p * 3 + 1] = encIdx
                    sendTriples[p * 3 + 2] = localDraftVal.bitPattern
                }
                var gathered = [UInt32](repeating: 0, count: worldSize * V * 3)
                try sendTriples.withUnsafeBytes { sRaw in
                    try gathered.withUnsafeMutableBytes { rRaw in
                        guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: V * 12, layer: 0xFE)
                    }
                }
                if (gathered[1] & Self.cancelWireBit) != 0 {
                    throw NanoGenerationControlError.cancelled
                }
                var out = [Int](repeating: 0, count: V)
                var dLogits = [Float](repeating: -.infinity, count: drafts.count)
                var tLogits = [Float](repeating: -.infinity, count: drafts.count)
                for p in 0..<V {
                    var bestVal = -Float.infinity
                    var bestGlobal = Int.max
                    var draftVal = -Float.infinity
                    for r in 0..<worldSize {
                        let base = (r * V + p) * 3
                        let val = Float(bitPattern: gathered[base])
                        let gIdx = r * localCount + Int(gathered[base + 1] & ~Self.cancelWireBit)
                        if val > bestVal || (val == bestVal && gIdx < bestGlobal) {
                            bestVal = val
                            bestGlobal = gIdx
                        }
                        let dv = Float(bitPattern: gathered[base + 2])
                        if dv.isFinite && dv > draftVal {
                            draftVal = dv
                        }
                    }
                    guard bestVal.isFinite else {
                        throw Mistral5NanoMetalError.invalidBuffer("verify argmax found no finite logits")
                    }
                    out[p] = bestGlobal
                    if p < drafts.count {
                        dLogits[p] = draftVal
                        tLogits[p] = bestVal
                    }
                }
                return (out, dLogits, tLogits)
            }

            if baseSampling.temperature > 0,
                baseSampling.topK == nil,
                baseSampling.topP == 1,
                baseSampling.minP > 0,
                let sampled = try fastRingMinPSampleBatch(
                    positions: V,
                    drafts: drafts,
                    baseSampling: baseSampling,
                    stepSeedBase: stepSeedBase,
                    ringColl: ringColl,
                    cancelRequested: localCancel
                )
            {
                return sampled
            }
        }

        if cancelRequested && !(collectives is Mistral5NanoRingCollectives) {
            throw NanoGenerationControlError.cancelled
        }

        // Generic fallback (mock unit tests or `>255` `min_p` tail):
        var results: [Int] = []
        results.reserveCapacity(V)
        for p in 0..<V {
            let lPtr = verifyLocalLogitsPointer(slot: p)
            let localSlice = Array(UnsafeBufferPointer(start: lPtr, count: localCount))
            if baseSampling.temperature == 0 {
                results.append(try collectives.globalArgmax(localLogits: localSlice))
            } else {
                let all = try collectives.allGatherLogits(localSlice)
                results.append(
                    try Mistral5NanoSampler.sample(
                        logits: all,
                        temperature: baseSampling.temperature,
                        topK: baseSampling.topK,
                        topP: baseSampling.topP,
                        minP: baseSampling.minP,
                        seed: stepSeedBase &+ UInt64(p)
                    ))
            }
        }
        return (results, negInfVec, negInfVec)
    }

    /// Single-hop `V`-slot (`V * (2,056 + 4) B <= 16,480 B`) distributed `min_p` sampler (`Milestone D2.1`),
    /// mathematically bit-identical at every position `p in 0..<V` (`seed = stepSeedBase + p`) to `K = 0` `fastRingMinPSample`,
    /// while carrying each rank's local `draftLogit` in the same single `allGatherRaw`!
    private func fastRingMinPSampleBatch(
        positions V: Int,
        drafts: [Int],
        baseSampling: Mistral5NanoServeSampling,
        stepSeedBase: UInt64,
        ringColl: Mistral5NanoRingCollectives,
        cancelRequested: Bool
    ) throws -> (tokens: [Int], draftLogits: [Float], targetLogits: [Float])? {
        guard baseSampling.temperature.isFinite,
            baseSampling.minP.isFinite,
            baseSampling.minP > 0,
            baseSampling.minP <= 1
        else { return nil }
        let localCount = trunk.topLevel.lmHeadLocalRows
        let localStart = rank * localCount
        let recBytes = NanoSessionState.minPRecordBytes
        let logMinP = log(Double(baseSampling.minP))

        state.verifyMinPSendBuf.withUnsafeMutableBytes { raw in
            guard let sendBase = raw.baseAddress else { return }
            for p in 0..<V {
                let lPtr = verifyLocalLogitsPointer(slot: p)
                let slotDst = sendBase.advanced(by: p * recBytes)
                var localMax = -Float.infinity
                for idx in 0..<localCount {
                    let v = lPtr[idx]
                    if v.isFinite && v > localMax { localMax = v }
                }
                let localCutoff = localMax.isFinite
                    ? (Double(localMax) + Double(baseSampling.temperature) * logMinP - 1e-4)
                    : Double.infinity
                var candCount: UInt32 = 0
                slotDst.storeBytes(of: localMax.bitPattern, toByteOffset: 4, as: UInt32.self)
                let maxCands: UInt32 = 254 // leave trailing 8 B at offset 2048 for `(draftToken, draftLogit)`!
                if localMax.isFinite {
                    let globalBase = rank * localCount
                    for idx in 0..<localCount {
                        let v = lPtr[idx]
                        guard v.isFinite, Double(v) >= localCutoff else { continue }
                        if candCount < maxCands {
                            let off = 8 + Int(candCount) * 8
                            slotDst.storeBytes(of: Int32(globalBase + idx), toByteOffset: off, as: Int32.self)
                            slotDst.storeBytes(of: v.bitPattern, toByteOffset: off + 4, as: UInt32.self)
                        }
                        candCount += 1
                        if candCount > maxCands { break }
                    }
                }
                let localDraftVal: Float
                if p < drafts.count {
                    let dTok = drafts[p]
                    localDraftVal = (dTok >= localStart && dTok < localStart + localCount)
                        ? lPtr[dTok - localStart]
                        : -Float.infinity
                } else {
                    localDraftVal = -Float.infinity
                }
                slotDst.storeBytes(of: localDraftVal.bitPattern, toByteOffset: recBytes - 4, as: UInt32.self)
                let encCount = candCount | ((p == 0 && cancelRequested) ? Self.cancelWireBit : 0)
                slotDst.storeBytes(of: encCount, toByteOffset: 0, as: UInt32.self)
            }
        }

        let rankChunkBytes = V * recBytes
        try state.verifyMinPSendBuf.withUnsafeBytes { sRaw in
            try state.verifyMinPRecvBuf.withUnsafeMutableBytes { rRaw in
                guard let sBase = sRaw.baseAddress, let rBase = rRaw.baseAddress else { return }
                try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: rankChunkBytes, layer: 0xFE)
            }
        }

        return try state.verifyMinPRecvBuf.withUnsafeBytes { raw -> (tokens: [Int], draftLogits: [Float], targetLogits: [Float])? in
            guard let base = raw.baseAddress else { return nil }
            if (base.loadUnaligned(fromByteOffset: 0, as: UInt32.self) & Self.cancelWireBit) != 0 {
                throw NanoGenerationControlError.cancelled
            }
            var sampledTokens = [Int](repeating: 0, count: V)
            var dLogits = [Float](repeating: -.infinity, count: drafts.count)
            var tLogits = [Float](repeating: -.infinity, count: drafts.count)
            let threshold = Float(baseSampling.minP)

            for p in 0..<V {
                var globalMax = -Float.infinity
                var draftVal = -Float.infinity
                for r in 0..<worldSize {
                    let rOff = r * rankChunkBytes + p * recBytes
                    let rCount = base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit
                    if rCount > 254 { return nil }
                    let rMax = Float(bitPattern: base.loadUnaligned(fromByteOffset: rOff + 4, as: UInt32.self))
                    if rMax.isFinite && rMax > globalMax { globalMax = rMax }
                    let dv = Float(bitPattern: base.loadUnaligned(fromByteOffset: rOff + recBytes - 4, as: UInt32.self))
                    if dv.isFinite && dv > draftVal { draftVal = dv }
                }
                guard globalMax.isFinite else {
                    throw Mistral5NanoMetalError.invalidBuffer("verify min_p found no finite logits")
                }
                let globalCutoff = Double(globalMax) + Double(baseSampling.temperature) * logMinP - 1e-4
                var keptIndices: [Int] = []
                var keptWeights: [Float] = []
                var keptRawLogits: [Float] = []
                keptIndices.reserveCapacity(64)
                keptWeights.reserveCapacity(64)
                keptRawLogits.reserveCapacity(64)
                var total: Double = 0
                for r in 0..<worldSize {
                    let rOff = r * rankChunkBytes + p * recBytes
                    let rCount = Int(base.loadUnaligned(fromByteOffset: rOff, as: UInt32.self) & ~Self.cancelWireBit)
                    for c in 0..<rCount {
                        let cOff = rOff + 8 + c * 8
                        let gIdx = Int(base.loadUnaligned(fromByteOffset: cOff, as: Int32.self))
                        let val = Float(bitPattern: base.loadUnaligned(fromByteOffset: cOff + 4, as: UInt32.self))
                        guard val.isFinite, Double(val) >= globalCutoff else { continue }
                        let weight = Float(exp(Double((val - globalMax) / baseSampling.temperature)))
                        guard weight >= threshold else { continue }
                        keptIndices.append(gIdx)
                        keptWeights.append(weight)
                        keptRawLogits.append(val)
                        total += Double(weight)
                    }
                }
                guard total.isFinite, total > 0 else {
                    throw Mistral5NanoMetalError.invalidBuffer("verify min_p produced invalid probability total")
                }
                var rng = NanoSplitMix64(seed: stepSeedBase &+ UInt64(p))
                var target = rng.nextUnit() * total
                var chosenPos = keptIndices.count - 1
                for pos in 0..<keptIndices.count {
                    target -= Double(keptWeights[pos])
                    if target <= 0 {
                        chosenPos = pos
                        break
                    }
                }
                sampledTokens[p] = keptIndices[chosenPos]
                if p < drafts.count {
                    dLogits[p] = draftVal
                    tLogits[p] = keptRawLogits[chosenPos]
                }
            }
            return (sampledTokens, dLogits, tLogits)
        }
    }

    internal func dispatchVerifyBatchBF16(
        encoder: MTLComputeCommandEncoder,
        weightsOffset: Int,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int,
        tokens V: Int
    ) {
        if V == 1 {
            dispatchNanoBF16GEMV(
                encoder: encoder,
                weightsOffset: weightsOffset,
                x: x,
                xOffset: xOffset,
                y: y,
                yOffset: yOffset,
                rows: M,
                cols: K
            )
            return
        }
        if V > 4 {
            // Strip-mine `V in 5..8` into `<= 4`-token tiles inside the exact same encoder (`0` extra CBs/barriers,
            // reusing `8.0 KiB`-SRAM `4` TGs/core `gemmQ8Batch4FastPSO` / `gemmBF16Batch4FastPSO` / `gemmBF16Batch4F32XFastPSO`)!
            var subT = 0
            while subT < V {
                let subV = min(4, V - subT)
                dispatchVerifyBatchBF16(
                    encoder: encoder,
                    weightsOffset: weightsOffset,
                    x: x,
                    xOffset: xOffset + subT * K * 4,
                    y: y,
                    yOffset: yOffset + subT * M * 4,
                    rows: M,
                    cols: K,
                    tokens: subV
                )
                subT += subV
            }
            return
        }
        if trunk.isInlineQ8Offset(weightsOffset) {
            var rows = UInt32(M)
            var columns = UInt32(K)
            var tokens = UInt32(V)
            let useFastQ8 = (V <= 4)
                && (K & 63) == 0 && (weightsOffset & 3) == 0 && (xOffset & 15) == 0
                && ProcessInfo.processInfo.environment["TTDD_NANO_Q8_FAST_KERNELS"] != "0"
            encoder.setComputePipelineState(useFastQ8 ? pipelines.gemmQ8Batch4FastPSO : context.gemmQ8InlinePSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rows, length: 4, index: 3)
            encoder.setBytes(&columns, length: 4, index: 4)
            encoder.setBytes(&tokens, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: useFastQ8 ? (M + 31) / 32 : (M + 7) / 8, height: useFastQ8 ? 1 : (V + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        var rowsU = UInt32(M)
        var colsU = UInt32(K)
        var tokU = UInt32(V)
        let fastAligned = (K & 3) == 0
            && (weightsOffset & 7) == 0
            && (xOffset & 15) == 0
            && ProcessInfo.processInfo.environment["TTDD_NANO_BATCH4_FAST"] != "0"
        let useBatch2 = (V == 2)
            && ProcessInfo.processInfo.environment["TTDD_NANO_BATCH2_GEMM"] != "0"
        // BF16-rounded inputs (`K <= 3072`) use `8.0 KiB` BF16-SRAM `nano_gemm_bf16_batch2_fast` (`64` rows/TG, `V == 2`)
        // or `nano_gemm_bf16_batch4_fast` (`32` rows/TG, `4` TGs/core);
        // unrounded FP32 inputs (`ffnActBuf`, `moeLatentNormedBuf`, `sparseLNOutBuf`) use `8.0 KiB` exact-FP32-SRAM
        // `nano_gemm_bf16_batch2_f32x_fast` (`64` rows/TG, `V == 2`) or `nano_gemm_bf16_batch4_f32x_fast` (`32` rows/TG, `0.0`-ULP lossless!).
        if fastAligned && K <= 3_072
            && x !== state.ffnActBuf
            && x !== state.moeLatentNormedBuf
            && x !== state.sparseLNOutBuf
        {
            if useBatch2 {
                encoder.setComputePipelineState(pipelines.gemmBF16Batch2FastPSO)
                encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                return
            }
            encoder.setComputePipelineState(pipelines.gemmBF16Batch4FastPSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.setBytes(&tokU, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        if fastAligned && ProcessInfo.processInfo.environment["TTDD_NANO_BATCH4_F32X_FAST"] != "0" {
            if useBatch2 {
                encoder.setComputePipelineState(pipelines.gemmBF16Batch2F32XFastPSO)
                encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )
                return
            }
            encoder.setComputePipelineState(pipelines.gemmBF16Batch4F32XFastPSO)
            encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.setBytes(&tokU, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        encoder.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
        encoder.setBuffer(trunk.buffer, offset: weightsOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&rowsU, length: 4, index: 3)
        encoder.setBytes(&colsU, length: 4, index: 4)
        encoder.setBytes(&tokU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private func encodeVerifyGDPCheckpointed(
        into enc: MTLComputeCommandEncoder,
        blockIndex: Int,
        handles: NanoGDPHandles,
        tokens V: Int
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard
            let qConv = state.gdpQConvStates[blockIndex],
            let kConv = state.gdpKConvStates[blockIndex],
            let vConv = state.gdpVConvStates[blockIndex],
            let recState = state.gdpRecurrentStates[blockIndex],
            let qCkpt = state.gdpVerifyQConvCkpt[blockIndex],
            let kCkpt = state.gdpVerifyKConvCkpt[blockIndex],
            let vCkpt = state.gdpVerifyVConvCkpt[blockIndex],
            let rCkpt = state.gdpVerifyRecCkpt[blockIndex]
        else {
            throw Mistral5NanoMetalError.invalidBuffer("missing GDP verify state/ckpt for block \(blockIndex)")
        }
        dispatchVerifyBatchBF16(
            encoder: enc,
            weightsOffset: handles.fusedProjection.offset,
            x: state.mixerNormedBuf,
            y: state.gdpFusedProjBuf,
            rows: 4_632,
            cols: hidden,
            tokens: V
        )
        var stepsU = UInt32(V)
        enc.setComputePipelineState(pipelines.gdpConvPrepVerifyPSO)
        enc.setBuffer(state.gdpFusedProjBuf, offset: 0, index: 0)
        enc.setBuffer(qConv, offset: 0, index: 1)
        enc.setBuffer(kConv, offset: 0, index: 2)
        enc.setBuffer(vConv, offset: 0, index: 3)
        enc.setBuffer(qCkpt, offset: 0, index: 4)
        enc.setBuffer(kCkpt, offset: 0, index: 5)
        enc.setBuffer(vCkpt, offset: 0, index: 6)
        enc.setBuffer(trunk.buffer, offset: handles.qConv.offset, index: 7)
        enc.setBuffer(trunk.buffer, offset: handles.kConv.offset, index: 8)
        enc.setBuffer(trunk.buffer, offset: handles.vConv.offset, index: 9)
        enc.setBuffer(trunk.buffer, offset: handles.aLog.offset, index: 10)
        enc.setBuffer(trunk.buffer, offset: handles.dtBias.offset, index: 11)
        enc.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 12)
        enc.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 13)
        enc.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 14)
        enc.setBuffer(state.gdpDecayBuf, offset: 0, index: 15)
        enc.setBuffer(state.gdpBetaBuf, offset: 0, index: 16)
        enc.setBytes(&stepsU, length: 4, index: 17)
        enc.dispatchThreadgroups(
            MTLSize(width: 42, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        var epsVal = Float(Mistral5NanoModelGeometry.rmsNormEps)
        enc.setComputePipelineState(pipelines.gdpVerifyCheckpointedPSO)
        enc.setBuffer(state.gdpQueryPrepBuf, offset: 0, index: 0)
        enc.setBuffer(state.gdpKeysPrepBuf, offset: 0, index: 1)
        enc.setBuffer(state.gdpValuesPrepBuf, offset: 0, index: 2)
        enc.setBuffer(state.gdpDecayBuf, offset: 0, index: 3)
        enc.setBuffer(state.gdpBetaBuf, offset: 0, index: 4)
        enc.setBuffer(recState, offset: 0, index: 5)
        enc.setBuffer(rCkpt, offset: 0, index: 6)
        enc.setBuffer(state.gdpFusedProjBuf, offset: 0, index: 7)
        enc.setBuffer(trunk.buffer, offset: handles.oNorm.offset, index: 8)
        enc.setBuffer(state.gdpNormedBatchBuf, offset: 0, index: 9)
        enc.setBytes(&stepsU, length: 4, index: 10)
        enc.setBytes(&epsVal, length: 4, index: 11)
        enc.dispatchThreadgroups(
            MTLSize(width: 6, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )

        dispatchVerifyBatchBF16(
            encoder: enc,
            weightsOffset: handles.wo.offset,
            x: state.gdpNormedBatchBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 384,
            tokens: V
        )
    }

    @discardableResult
    internal func executeVerifyMoE(
        blockIndex: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWide: NanoWideConnectionHandles,
        handles: NanoMoEFFNHandles,
        tokens V: Int,
        tokenRoutings: [Mistral5NanoRouterResult],
        slabOffsets: [Int: UInt64],
        nvmeHandle: NVMeAsyncReadHandle?,
        claimedPoolSlots: [Int] = [],
        eps: Float,
        maxForget: Float
    ) throws -> Bool {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var tokV = UInt32(V)
        var stride1280: UInt32 = 1_280

        let allClaimedDone = claimedPoolSlots.allSatisfy { experts.prefetchPool.isClaimedCompleted(slot: $0) }
        let alreadyReady = ((nvmeHandle == nil) || (nvmeHandle?.isCompleted == true)) && allClaimedDone
        let pendingSet = alreadyReady ? Set<Int>() : experts.lastUnionPendingExpertIDs

        struct TaggedAssign {
            let isPending: Bool
            let expertID: Int
            let token: Int
            let slot: Int
            let assign: NanoPrefillExpertAssignment
        }
        var tagged: [TaggedAssign] = []
        tagged.reserveCapacity(V * 10)
        for t in 0..<V {
            let r = tokenRoutings[t]
            let rCount = min(10, r.expertIDs.count)
            for slot in 0..<rCount {
                let eid = r.expertIDs[slot]
                guard let off = slabOffsets[eid] else {
                    _ = try? nvmeHandle?.wait()
                    throw Mistral5NanoMetalError.invalidBuffer("missing verify slab offset for expert \(eid)")
                }
                tagged.append(
                    TaggedAssign(
                        isPending: pendingSet.contains(eid),
                        expertID: eid,
                        token: t,
                        slot: slot,
                        assign: NanoPrefillExpertAssignment(
                            slabByteOffset: off,
                            tokenIndex: UInt32(t),
                            routingWeight: r.weights[slot]
                        )))
            }
        }
        // Order all resident (`!isPending`) unique experts first (`0..<readySliceCount`) and any in-flight NVMe
        // demand-miss experts second (`readySliceCount..<uniqueCount`) so Wave-1 `prepCB` executes ~80-85% of
        // `mxfp4PrefillW1PSO` on the GPU in parallel with `nvmeHandle` SSD DMA!
        tagged.sort {
            if $0.isPending != $1.isPending { return !$0.isPending && $1.isPending }
            if $0.expertID != $1.expertID { return $0.expertID < $1.expertID }
            if $0.token != $1.token { return $0.token < $1.token }
            return $0.slot < $1.slot
        }
        let assignDst = state.moePrefillAssignsBuf.contents().bindMemory(
            to: NanoPrefillExpertAssignment.self, capacity: V * 10)
        let indexDst = state.moePrefillAssignIdxBuf.contents().bindMemory(
            to: UInt32.self, capacity: V * 10)
        if tagged.count < V * 10 {
            for i in 0..<(V * 10) {
                indexDst[i] = UInt32.max
            }
        }
        let sliceDst = state.moePrefillSlicesBuf.contents().bindMemory(
            to: NanoPrefillUniqueExpertSlice.self, capacity: 512)
        var uniqueCount = 0
        var readySliceCount = 0
        var runStart = 0
        for (sIdx, item) in tagged.enumerated() {
            assignDst[sIdx] = item.assign
            indexDst[item.token * 10 + item.slot] = UInt32(sIdx)
            if sIdx + 1 == tagged.count || tagged[sIdx + 1].expertID != item.expertID {
                sliceDst[uniqueCount] = NanoPrefillUniqueExpertSlice(
                    slabByteOffset: item.assign.slabByteOffset,
                    assignStart: UInt32(runStart),
                    assignCount: UInt32(sIdx - runStart + 1)
                )
                uniqueCount += 1
                if !item.isPending {
                    readySliceCount += 1
                }
                runStart = sIdx + 1
            }
        }

        // Dynamic single-CB promotion: when all union experts are already resident (or finished NVMe DMA during GDP/Sparse + attnAR!),
        // encode `attnWrite + ffnRead + sharedW1 + ReLU2 + sharedW2 + MXFP4 W1 + W2` into ONE single command buffer!
        var numSlices = UInt32(uniqueCount)
        let useCanonicalW2Accum = ProcessInfo.processInfo.environment["TTDD_NANO_FAST_TILED_W2"] != "1"

        if V == 1 && useCanonicalW2Accum {
            let descDst = state.moeDescriptorsBuf.contents().bindMemory(
                to: NanoMXFP4SliceDescriptor.self, capacity: 10)
            let r0 = tokenRoutings[0]
            let r0Count = min(10, r0.expertIDs.count)
            for slot in 0..<r0Count {
                let eid = r0.expertIDs[slot]
                guard let off = slabOffsets[eid] else {
                    _ = try? nvmeHandle?.wait()
                    throw Mistral5NanoMetalError.invalidBuffer("missing V=1 slab offset for expert \(eid)")
                }
                descDst[slot] = NanoMXFP4SliceDescriptor(
                    slabByteOffset: off,
                    routingWeight: r0.weights[slot],
                    hiddenSlot: UInt32(slot)
                )
            }
            if alreadyReady {
                if let h = nvmeHandle { try h.wait() }
                let fusedCB = try makeCommandBuffer()
                guard let fEnc = context.makeDecodeComputeEncoder(fusedCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create V=1 fused MoE encoder")
                }
                encodeWideWrite(encoder: fEnc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: attnWide, tokens: 1, maxForget: maxForget)
                encodeWideRead(encoder: fEnc, streamsOffset: 0, readHandles: ffnWide.read, output: state.ffnNormedBuf, tokens: 1, eps: eps)
                dispatchNanoBF16GEMV(encoder: fEnc, weightsOffset: handles.sharedW1.offset, x: state.ffnNormedBuf, xOffset: 0, y: state.ffnMidBuf, yOffset: 0, rows: handles.sharedIntermediateSize, cols: hidden)
                encodeClampedReLU2(encoder: fEnc, input: state.ffnMidBuf, output: state.ffnActBuf, count: handles.sharedIntermediateSize)
                dispatchNanoBF16GEMV(encoder: fEnc, weightsOffset: handles.sharedW2.offset, x: state.ffnActBuf, xOffset: 0, y: state.moeCombinedReduceBuf, yOffset: 768 * 4, rows: hidden, cols: handles.sharedIntermediateSize)
                dispatchMXFP4W1(encoder: fEnc, descriptorsBuf: state.moeDescriptorsBuf, count: r0Count)
                dispatchMXFP4W2Reduce(encoder: fEnc, descriptorsBuf: state.moeDescriptorsBuf, count: r0Count)
                fEnc.endEncoding()
                try commitAndWait(fusedCB, label: "nano.verify1.moeFused.\(blockIndex)")
            } else {
                let prepCB = try makeCommandBuffer()
                guard let pEnc = context.makeDecodeComputeEncoder(prepCB) else {
                    _ = try? nvmeHandle?.wait()
                    throw Mistral5NanoMetalError.commandFailed("cannot create V=1 MoE prep encoder")
                }
                encodeWideWrite(encoder: pEnc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: attnWide, tokens: 1, maxForget: maxForget)
                encodeWideRead(encoder: pEnc, streamsOffset: 0, readHandles: ffnWide.read, output: state.ffnNormedBuf, tokens: 1, eps: eps)
                dispatchNanoBF16GEMV(encoder: pEnc, weightsOffset: handles.sharedW1.offset, x: state.ffnNormedBuf, xOffset: 0, y: state.ffnMidBuf, yOffset: 0, rows: handles.sharedIntermediateSize, cols: hidden)
                encodeClampedReLU2(encoder: pEnc, input: state.ffnMidBuf, output: state.ffnActBuf, count: handles.sharedIntermediateSize)
                dispatchNanoBF16GEMV(encoder: pEnc, weightsOffset: handles.sharedW2.offset, x: state.ffnActBuf, xOffset: 0, y: state.moeCombinedReduceBuf, yOffset: 768 * 4, rows: hidden, cols: handles.sharedIntermediateSize)
                pEnc.endEncoding()
                let prepTicket = context.commitAsyncWithTicket(prepCB)
                do {
                    if let h = nvmeHandle { try h.wait() }
                } catch {
                    _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
                    throw error
                }
                let expCB = try makeCommandBuffer()
                guard let eEnc = context.makeDecodeComputeEncoder(expCB) else {
                    _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
                    throw Mistral5NanoMetalError.commandFailed("cannot create V=1 routed MoE encoder")
                }
                dispatchMXFP4W1(encoder: eEnc, descriptorsBuf: state.moeDescriptorsBuf, count: r0Count)
                dispatchMXFP4W2Reduce(encoder: eEnc, descriptorsBuf: state.moeDescriptorsBuf, count: r0Count)
                eEnc.endEncoding()
                guard context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB) else {
                    throw Mistral5NanoMetalError.commandFailed("V=1 MoE prep CB failed on block \(blockIndex)")
                }
                try commitAndWait(expCB, label: "nano.verify1.routed.\(blockIndex)")
            }
            try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: 3_840, layer: blockIndex, phase: .ffn)
            if handles.shardedUpRows == 0 {
                return true
            }
            // Fall through to sharded-up tail below when `shardedUpRows > 0`:
            let shardRows = handles.shardedUpRows
            let upCB = try makeCommandBuffer()
            guard let nEnc = context.makeDecodeComputeEncoder(upCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create V=1 shardedUp encoder")
            }
            var dim768: UInt32 = 768
            var tok1: UInt32 = 1
            var epsVal = eps
            nEnc.setComputePipelineState(pipelines.rmsNormBatchPSO)
            nEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
            nEnc.setBuffer(trunk.buffer, offset: handles.latentNorm.offset, index: 1)
            nEnc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
            nEnc.setBytes(&dim768, length: 4, index: 3)
            nEnc.setBytes(&tok1, length: 4, index: 4)
            nEnc.setBytes(&epsVal, length: 4, index: 5)
            nEnc.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            dispatchNanoBF16GEMV(encoder: nEnc, weightsOffset: handles.up.offset, x: state.moeLatentNormedBuf, xOffset: 0, y: state.moeUpShardBuf, yOffset: 0, rows: shardRows, cols: 768)
            nEnc.endEncoding()
            try commitAndWait(upCB, label: "nano.verify1.upShard.\(blockIndex)")
            if let ringColl = collectives as? Mistral5NanoRingCollectives {
                try ringColl.allGatherRaw(local: state.moeUpShardBuf.contents(), output: state.blockUpdateBuf.contents(), chunkBytes: shardRows * 4, layer: UInt8(clamping: blockIndex))
            }
            let addCB = try makeCommandBuffer()
            guard let aEnc = context.makeDecodeComputeEncoder(addCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create V=1 shardedUp add encoder")
            }
            MetalOps.dispatchAddInplaceF32(context: context, encoder: aEnc, dst: state.blockUpdateBuf, src: state.moeCombinedReduceBuf, srcOffset: 768 * 4, count: hidden)
            encodeWideWrite(encoder: aEnc, streamsOffset: 0, update: state.blockUpdateBuf, connHandles: ffnWide, tokens: 1, maxForget: maxForget)
            aEnc.endEncoding()
            try commitAndWait(addCB, label: "nano.verify1.upWrite.\(blockIndex)")
            return false
        }

        let verifyW1PSO = pipelines.mxfp4VerifyW1DirectLUTPSO
        let latBytes = V * 768 * 4

        func encodeRoutedMXFP4(into eEnc: MTLComputeCommandEncoder) {
            guard uniqueCount > 0 else { return }
            eEnc.setComputePipelineState(verifyW1PSO)
            eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
            eEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
            eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
            eEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
            eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
            eEnc.setBytes(&numSlices, length: 4, index: 5)
            eEnc.setBytes(&stride1280, length: 4, index: 6)
            eEnc.dispatchThreadgroups(
                MTLSize(width: 64, height: uniqueCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            if useCanonicalW2Accum {
                eEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                eEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 4)
                eEnc.setBytes(&tokV, length: 4, index: 5)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: V, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else {
                eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ByExpertPSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 3)
                eEnc.setBytes(&numSlices, length: 4, index: 4)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 768 / 4, height: uniqueCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ReduceTokensPSO)
                eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
                eEnc.setBytes(&tokV, length: 4, index: 4)
                eEnc.dispatchThreads(
                    MTLSize(width: 768, height: V, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1)
                )
            }
        }

        if alreadyReady {
            for poolSlot in claimedPoolSlots {
                if !experts.prefetchPool.waitClaimed(slot: poolSlot) {
                    _ = try? nvmeHandle?.wait()
                    throw Mistral5NanoMetalError.commandFailed("claimed verify prefetch read failed on block \(blockIndex)")
                }
            }
            if let h = nvmeHandle {
                try h.wait()
            }
            let fusedCB = try makeCommandBuffer()
            guard let fEnc = context.makeDecodeComputeEncoder(fusedCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create verify fused MoE encoder")
            }
            encodeWideWrite(
                encoder: fEnc,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: attnWide,
                tokens: V,
                maxForget: maxForget
            )
            encodeWideRead(
                encoder: fEnc,
                streamsOffset: 0,
                readHandles: ffnWide.read,
                output: state.ffnNormedBuf,
                tokens: V,
                eps: eps
            )
            dispatchVerifyBatchBF16(
                encoder: fEnc,
                weightsOffset: handles.sharedW1.offset,
                x: state.ffnNormedBuf,
                y: state.ffnMidBuf,
                rows: handles.sharedIntermediateSize,
                cols: hidden,
                tokens: V
            )
            encodeClampedReLU2(
                encoder: fEnc,
                input: state.ffnMidBuf,
                output: state.ffnActBuf,
                count: V * handles.sharedIntermediateSize
            )
            dispatchVerifyBatchBF16(
                encoder: fEnc,
                weightsOffset: handles.sharedW2.offset,
                x: state.ffnActBuf,
                y: state.moeCombinedReduceBuf,
                yOffset: latBytes,
                rows: hidden,
                cols: handles.sharedIntermediateSize,
                tokens: V
            )
            encodeRoutedMXFP4(into: fEnc)
            fEnc.endEncoding()
            try commitAndWait(fusedCB, label: "nano.verify.moeFused.\(blockIndex)")
        } else {
            let prepCB = try makeCommandBuffer()
            guard let pEnc = context.makeDecodeComputeEncoder(prepCB) else {
                _ = try? nvmeHandle?.wait()
                throw Mistral5NanoMetalError.commandFailed("cannot create verify MoE prep encoder")
            }
            encodeWideWrite(
                encoder: pEnc,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: attnWide,
                tokens: V,
                maxForget: maxForget
            )
            encodeWideRead(
                encoder: pEnc,
                streamsOffset: 0,
                readHandles: ffnWide.read,
                output: state.ffnNormedBuf,
                tokens: V,
                eps: eps
            )
            dispatchVerifyBatchBF16(
                encoder: pEnc,
                weightsOffset: handles.sharedW1.offset,
                x: state.ffnNormedBuf,
                y: state.ffnMidBuf,
                rows: handles.sharedIntermediateSize,
                cols: hidden,
                tokens: V
            )
            encodeClampedReLU2(
                encoder: pEnc,
                input: state.ffnMidBuf,
                output: state.ffnActBuf,
                count: V * handles.sharedIntermediateSize
            )
            dispatchVerifyBatchBF16(
                encoder: pEnc,
                weightsOffset: handles.sharedW2.offset,
                x: state.ffnActBuf,
                y: state.moeCombinedReduceBuf,
                yOffset: latBytes,
                rows: hidden,
                cols: handles.sharedIntermediateSize,
                tokens: V
            )
            // Wave-1 MXFP4 W1: run all resident (`readySliceCount`) unique experts on GPU while NVMe DMA finishes!
            if readySliceCount > 0 {
                var readyU = UInt32(readySliceCount)
                pEnc.setComputePipelineState(verifyW1PSO)
                pEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                pEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                pEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
                pEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
                pEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
                pEnc.setBytes(&readyU, length: 4, index: 5)
                pEnc.setBytes(&stride1280, length: 4, index: 6)
                pEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: readySliceCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            pEnc.endEncoding()
            let prepTicket = context.commitAsyncWithTicket(prepCB)

            let pendingSliceCount = uniqueCount - readySliceCount
            let sliceStride = MemoryLayout<NanoPrefillUniqueExpertSlice>.stride
            let expCB = try makeCommandBuffer()
            guard let eEnc = context.makeDecodeComputeEncoder(expCB) else {
                _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
                _ = try? nvmeHandle?.wait()
                throw Mistral5NanoMetalError.commandFailed("cannot create verify MXFP4 encoder")
            }
            if pendingSliceCount > 0 {
                var pendingU = UInt32(pendingSliceCount)
                eEnc.setComputePipelineState(verifyW1PSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillSlicesBuf, offset: readySliceCount * sliceStride, index: 1)
                eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
                eEnc.setBytes(&pendingU, length: 4, index: 5)
                eEnc.setBytes(&stride1280, length: 4, index: 6)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: pendingSliceCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            if useCanonicalW2Accum {
                eEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                eEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 4)
                eEnc.setBytes(&tokV, length: 4, index: 5)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: V, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else if uniqueCount > 0 {
                eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ByExpertPSO)
                eEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 3)
                eEnc.setBytes(&numSlices, length: 4, index: 4)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 768 / 4, height: uniqueCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2ReduceTokensPSO)
                eEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 0)
                eEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 1)
                eEnc.setBuffer(state.moePrefillAssignLatentBuf, offset: 0, index: 2)
                eEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
                eEnc.setBytes(&tokV, length: 4, index: 4)
                eEnc.dispatchThreads(
                    MTLSize(width: 768, height: V, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 4, depth: 1)
                )
            }
            eEnc.endEncoding()

            do {
                let tW0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                for poolSlot in claimedPoolSlots {
                    if !experts.prefetchPool.waitClaimed(slot: poolSlot) {
                        _ = try? nvmeHandle?.wait()
                        throw Mistral5NanoMetalError.commandFailed("claimed verify prefetch read failed on block \(blockIndex)")
                    }
                }
                if let h = nvmeHandle {
                    try h.wait()
                }
                if profileEnabled && (!claimedPoolSlots.isEmpty || nvmeHandle != nil) {
                    stageProfile.verifyNVMeWaitNs &+= DispatchTime.now().uptimeNanoseconds &- tW0
                }
            } catch {
                _ = context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB)
                throw error
            }
            guard context.waitCompletionTicketFast(prepTicket, fallbackCommandBuffer: prepCB) else {
                throw Mistral5NanoMetalError.commandFailed("verify MoE prep CB failed on block \(blockIndex)")
            }
            try commitAndWait(expCB, label: "nano.verify.routed.\(blockIndex)")
        }

        if uniqueCount == 0 {
            memset(state.moeCombinedReduceBuf.contents(), 0, latBytes)
        }
        try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: V * 3_840, layer: blockIndex, phase: .ffn)

        if handles.shardedUpRows > 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let shardRows = handles.shardedUpRows
            let chunkFloats = V * shardRows
            let upCB = try makeCommandBuffer()
            guard let nEnc = context.makeDecodeComputeEncoder(upCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create verify sharded MoE norm encoder")
            }
            var dim768: UInt32 = 768
            var epsVal = eps
            nEnc.setComputePipelineState(pipelines.rmsNormBatchPSO)
            nEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 0)
            nEnc.setBuffer(trunk.buffer, offset: handles.latentNorm.offset, index: 1)
            nEnc.setBuffer(state.moeLatentNormedBuf, offset: 0, index: 2)
            nEnc.setBytes(&dim768, length: 4, index: 3)
            nEnc.setBytes(&tokV, length: 4, index: 4)
            nEnc.setBytes(&epsVal, length: 4, index: 5)
            nEnc.dispatchThreadgroups(MTLSize(width: V, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
            dispatchVerifyBatchBF16(
                encoder: nEnc,
                weightsOffset: handles.up.offset,
                x: state.moeLatentNormedBuf,
                y: state.moeUpShardBuf,
                rows: shardRows,
                cols: 768,
                tokens: V
            )
            nEnc.endEncoding()
            try commitAndWait(upCB, label: "nano.verify.moeUpShard.\(blockIndex)")

            try state.moeUpGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(
                    local: state.moeUpShardBuf.contents(),
                    output: rBase,
                    chunkBytes: chunkFloats * 4,
                    layer: UInt8(clamping: blockIndex)
                )
            }
            let upDst = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: V * hidden)
            state.moeUpGatherHostBuf.withUnsafeBufferPointer { gPtr in
                guard let gBase = gPtr.baseAddress else { return }
                for r in 0..<worldSize {
                    let rSrc = gBase.advanced(by: r * chunkFloats)
                    for t in 0..<V {
                        memcpy(
                            upDst.advanced(by: t * hidden + r * shardRows),
                            rSrc.advanced(by: t * shardRows),
                            shardRows * 4
                        )
                    }
                }
            }

            let finCB = try makeCommandBuffer()
            guard let fEnc = context.makeDecodeComputeEncoder(finCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create verify sharded MoE finish encoder")
            }
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: fEnc,
                dst: state.blockUpdateBuf,
                src: state.moeCombinedReduceBuf,
                srcOffset: latBytes,
                count: V * hidden
            )
            encodeWideWrite(
                encoder: fEnc,
                streamsOffset: 0,
                update: state.blockUpdateBuf,
                connHandles: ffnWide,
                tokens: V,
                maxForget: maxForget
            )
            fEnc.endEncoding()
            try commitAndWait(finCB, label: "nano.verify.moeFinish.\(blockIndex)")
            return false
        }

        // Defer `latentNorm + moe.up + addShared + wideWrite` directly into the NEXT block's opening CB!
        return true
    }
}
