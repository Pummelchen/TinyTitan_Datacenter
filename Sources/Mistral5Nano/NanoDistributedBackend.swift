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
    public let tokenIDs: [Int]
    public let createdAt: Date
    public let ttlSeconds: Double
    public let finalWideStreamsBF16: [UInt16]
    public let gdpSnapshots: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])]
    public let sparseOwnedCounts: [Int]
    public let sparseReplicatedCounts: [Int]
}

/// Persistent GPU-shared state & scratch arena for `NanoDistributedBackend`.
/// Every `MTLBuffer` needed for single-token decode and `maxChunkTokens` (`256`) prefill is allocated
/// once in `init` (zero `device.makeBuffer` calls during inference, except demand-doubling `indexerKeys`
/// up to `contextLimit / 4`).
public final class NanoSessionState: @unchecked Sendable {
    public let maxChunkTokens: Int
    public let contextLimit: Int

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
    public let mixerNormedBuf: MTLBuffer         // [B * 3072] Float
    public let shortcutNormedBuf: MTLBuffer      // [B * 3072] Float
    public let ffnNormedBuf: MTLBuffer           // [B * 3072] Float
    public let blockUpdateBuf: MTLBuffer         // [B * 3072] Float

    // GDP scratch:
    public let gdpFusedProjBuf: MTLBuffer        // [B * 7752] Float
    public let gdpQConvOutBuf: MTLBuffer         // [768] Float
    public let gdpKConvOutBuf: MTLBuffer         // [2304] Float
    public let gdpVConvOutBuf: MTLBuffer         // [1152] Float
    public let gdpQueryPrepBuf: MTLBuffer        // [768] Float
    public let gdpKeysPrepBuf: MTLBuffer         // [2304] Float
    public let gdpValuesPrepBuf: MTLBuffer       // [1152] Float
    public let gdpDecayBuf: MTLBuffer            // [18] Float
    public let gdpBetaBuf: MTLBuffer             // [18] Float
    public let gdpZeroQueryBuf: MTLBuffer        // [768] Float (permanently zeroed)
    public let gdpDeltaYBuf: MTLBuffer           // [384] Float
    public let gdpNormedBatchBuf: MTLBuffer      // [B * 384] Float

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
    public let sparseAttnOutBuf: MTLBuffer       // [B * 1024] Float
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
    public let specShortcutNormedBuf: MTLBuffer  // [3072] Float
    public let specGateLogitsBuf: MTLBuffer      // [512] Float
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
        contextLimit: Int = 262_144,
        maxChunkTokens: Int = 256,
        context: MetalContext? = nil
    ) throws {
        let B = max(8, maxChunkTokens)
        self.maxChunkTokens = B
        self.contextLimit = contextLimit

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

        let maxOwnedRows = max(2_048, (contextLimit + worldSize - 1) / worldSize)
        var qConvs: [Int: MTLBuffer] = [:]
        var kConvs: [Int: MTLBuffer] = [:]
        var vConvs: [Int: MTLBuffer] = [:]
        var recs: [Int: MTLBuffer] = [:]
        var kvStores: [Int: NanoSparseKVStore] = [:]
        var idxStores: [Int: Mistral5NanoIndexerKeyStorage] = [:]

        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                qConvs[block.block] = try alloc(768 * 3 * 4, label: "gdp.qConv.\(block.block)")
                kConvs[block.block] = try alloc(2_304 * 3 * 4, label: "gdp.kConv.\(block.block)")
                vConvs[block.block] = try alloc(1_152 * 3 * 4, label: "gdp.vConv.\(block.block)")
                recs[block.block] = try alloc(6 * 128 * 64 * 4, label: "gdp.rec.\(block.block)")
            case .sparseMQA:
                kvStores[block.block] = try NanoSparseKVStore(
                    device: device,
                    directory: kvDirectory,
                    blockIndex: block.block,
                    rank: rank,
                    maximumOwnedRows: maxOwnedRows,
                    hotCapacity: 512,
                    context: context
                )
                idxStores[block.block] = try Mistral5NanoIndexerKeyStorage(
                    device: device,
                    maximumRows: maxOwnedRows,
                    initialCapacity: 1_024,
                    context: context
                )
            }
        }

        self.gdpQConvStates = qConvs
        self.gdpKConvStates = kConvs
        self.gdpVConvStates = vConvs
        self.gdpRecurrentStates = recs
        self.sparseKVStores = kvStores
        self.sparseIndexerKeys = idxStores

        self.embeddingBatchBuf = try alloc(B * 3_072 * 4, label: "embeddingBatch")
        self.wideStreamsBuf = try alloc(B * 3 * 3_072 * 2, label: "wideStreams")
        self.mixerNormedBuf = try alloc(B * 3_072 * 4, label: "mixerNormed")
        self.shortcutNormedBuf = try alloc(B * 3_072 * 4, label: "shortcutNormed")
        self.ffnNormedBuf = try alloc(B * 3_072 * 4, label: "ffnNormed")
        self.blockUpdateBuf = try alloc(B * 3_072 * 4, label: "blockUpdate")

        self.gdpFusedProjBuf = try alloc(B * 4_632 * 4, label: "gdpFusedProj")
        self.gdpQConvOutBuf = try alloc(768 * 4, label: "gdpQConvOut")
        self.gdpKConvOutBuf = try alloc(2_304 * 4, label: "gdpKConvOut")
        self.gdpVConvOutBuf = try alloc(1_152 * 4, label: "gdpVConvOut")
        self.gdpQueryPrepBuf = try alloc(768 * 4, label: "gdpQueryPrep")
        self.gdpKeysPrepBuf = try alloc(2_304 * 4, label: "gdpKeysPrep")
        self.gdpValuesPrepBuf = try alloc(1_152 * 4, label: "gdpValuesPrep")
        self.gdpDecayBuf = try alloc(18 * 4, label: "gdpDecay")
        self.gdpBetaBuf = try alloc(18 * 4, label: "gdpBeta")
        self.gdpZeroQueryBuf = try alloc(768 * 4, label: "gdpZeroQuery")
        self.gdpDeltaYBuf = try alloc(384 * 4, label: "gdpDeltaY")
        self.gdpNormedBatchBuf = try alloc(B * 384 * 4, label: "gdpNormedBatch")

        self.sparseFusedProjBuf = try alloc(B * 1_668 * 4, label: "sparseFusedProj")
        self.sparseLNOutBuf = try alloc(B * 3_072 * 4, label: "sparseLNOut")
        self.sparseIdxQueryBuf = try alloc(B * 512 * 4, label: "sparseIdxQuery")
        self.sparseIdxKeyNormBuf = try alloc(B * 128 * 4, label: "sparseIdxKeyNorm")
        self.sparseIdxKeyBF16Buf = try alloc(B * 128 * 2, label: "sparseIdxKeyBF16")
        self.sparseKVPackBF16Buf = try alloc(B * 512 * 2, label: "sparseKVPackBF16")
        self.sparseGatheredQBuf = try alloc(16 * 256 * 4, label: "sparseGatheredQ")
        self.sparseGatheredKBF16Buf = try alloc(2_048 * 256 * 2, label: "sparseGatheredKBF16")
        self.sparseGatheredVBF16Buf = try alloc(2_048 * 256 * 2, label: "sparseGatheredVBF16")
        self.sparseAttnScoresBuf = try alloc(16 * 2_048 * 4, label: "sparseAttnScores")
        self.sparseAttnLSEBuf = try alloc(16 * 4, label: "sparseAttnLSE")
        self.sparseAttnOutBuf = try alloc(B * 1_024 * 4, label: "sparseAttnOut")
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
        self.specShortcutNormedBuf = try alloc(3_072 * 4, label: "specShortcutNormed")
        self.specGateLogitsBuf = try alloc(512 * 4, label: "specGateLogits")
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
        self.minPSendBuf = [UInt8](repeating: 0, count: Self.minPRecordBytes)
        self.minPRecvBuf = [UInt8](repeating: 0, count: worldSize * Self.minPRecordBytes)

        self.finalHiddenBuf = try alloc(3_072 * 4, label: "finalHidden")
        self.localLogitsBuf = try alloc(65_536 * 4, label: "localLogits")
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
    public static let defaultL1Slots = 2_176
    public static let defaultL1SlotsShardedDown = 2_432
    public static let defaultL1SlotsShardedDownUp = 2_592
    public static let defaultL2Slots = 896
    public static let defaultL2SlotsShardedDown = 1_024
    public static let defaultPrefillChunk = 64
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
    }

    public let rank: Int
    public let worldSize: Int
    public let geometry: Mistral5NanoModelGeometry
    public let context: MetalContext
    public let pipelines: NanoMetalPipelines
    public let trunk: NanoTrunkSlab
    public let embeddings: NanoEmbeddingStreamer
    public let experts: NanoExpertResidency
    public let state: NanoSessionState
    public let collectives: Mistral5NanoCollectives
    private let nextMoEBlockIndex: [Int: Int]
    private let secondMoEBlockIndex: [Int: Int]
    private let useSpecRouterLookahead: Bool
    private let useSpecL2Lookahead: Bool
    private let specRouterScanCount: Int
    private let specRouterMaxPrefetch: Int
    private let useBF16WideK8: Bool
    private let useFastMXFP4: Bool
    private let useDirectLUTMXFP4: Bool
    private let useEarlySpecSignal: Bool
    private let useSpecDuringAttnAR: Bool
    private let useFusedGDPDeltaNorm: Bool
    private let useOverlapLatentAR: Bool
    private let useShardedDownProj: Bool
    private let useUnretainedCB: Bool
    private let profileEnabled: Bool
    private var stageProfile = NanoStageProfile()
    private var deferredFinalTail: NanoPendingDecodeTail?

    private struct NanoPreEncodedMoE {
        let cb: MTLCommandBuffer
        let probe: (targetBlockNumber: Int, biases: [Float])?
        let specTicket: UInt64?
    }

    public private(set) var processedTokens: Int = 0
    private var processedTokenHistory: [Int] = []
    private var prefixSnapshots: [NanoPrefixCacheSnapshot] = []
    public private(set) var tokenMaskActive = false
    public var tokenMaskSource: (any DistributedTokenMaskSource)?
    public private(set) var lastTokenLogprob: Double?
    public private(set) var lastTopLogprobs: [(token: Int, logprob: Double)] = []
    private var tokenMaskLocalBuf: [UInt8] = []
    private var tokenMaskRecvBuf: [UInt8] = []
    private var tokenMaskWords: [UInt32] = []

    public init(
        reader: Mistral5NanoPackageReader,
        collectives: Mistral5NanoCollectives,
        context: MetalContext? = nil,
        kvDirectory: URL? = nil,
        contextLimit: Int = 262_144,
        l1Slots: Int? = nil,
        l2Slots: Int? = nil,
        prefillChunkTokens: Int? = nil
    ) throws {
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
        let envChunk = Int(ProcessInfo.processInfo.environment["TTDD_NANO_PREFILL_CHUNK"] ?? "")
        let defaultL1ForMode = (shardDown && shardUp)
            ? Self.defaultL1SlotsShardedDownUp
            : (shardDown ? Self.defaultL1SlotsShardedDown : Self.defaultL1Slots)
        let resolvedL1 = l1Slots ?? envL1 ?? defaultL1ForMode
        let resolvedL2 = l2Slots ?? envL2 ?? (shardDown ? Self.defaultL2SlotsShardedDown : Self.defaultL2Slots)
        let resolvedChunk = max(8, ((prefillChunkTokens ?? envChunk ?? Self.defaultPrefillChunk) / 8) * 8)

        let resolvedKVDir =
            kvDirectory
            ?? FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run/nano-kv-rank\(collectives.rank)", directoryHint: .isDirectory)

        self.rank = collectives.rank
        self.worldSize = collectives.worldSize
        self.geometry = geometry
        self.context = resolvedContext
        self.pipelines = try NanoMetalPipelines(device: resolvedContext.device)
        self.trunk = try NanoTrunkSlab(
            reader: reader,
            geometry: geometry,
            device: resolvedContext.device,
            context: resolvedContext,
            shardRoutedDownProj: shardDown,
            shardRoutedUpProj: shardUp
        )
        self.embeddings = try NanoEmbeddingStreamer(reader: reader)
        self.experts = try NanoExpertResidency(
            packageReader: reader,
            geometry: geometry,
            device: resolvedContext.device,
            context: resolvedContext,
            l1Slots: resolvedL1,
            l2Slots: resolvedL2,
            nvmeWorkers: 6
        )
        self.state = try NanoSessionState(
            device: resolvedContext.device,
            geometry: geometry,
            rank: collectives.rank,
            worldSize: collectives.worldSize,
            kvDirectory: resolvedKVDir,
            contextLimit: min(Mistral5NanoModelGeometry.contextLength, max(2_048, contextLimit)),
            maxChunkTokens: resolvedChunk,
            context: resolvedContext
        )
        resolvedContext.commitResidencySet()
        self.collectives = collectives
        var nextMoEMap: [Int: Int] = [:]
        var secondMoEMap: [Int: Int] = [:]
        for idx in 0..<geometry.blocks.count {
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
        self.useSpecRouterLookahead = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_ROUTER"] != "0"
        self.useSpecL2Lookahead = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_L2"] == "1"
        let envSpecScan = Int(ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_SCAN"] ?? "") ?? 10
        let envSpecMax = Int(ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_MAX"] ?? "") ?? 6
        self.specRouterScanCount = min(32, max(10, envSpecScan))
        self.specRouterMaxPrefetch = min(10, max(1, envSpecMax))
        self.useBF16WideK8 = ProcessInfo.processInfo.environment["TTDD_NANO_BF16_WIDEK8"] == "1"
        self.useFastMXFP4 = ProcessInfo.processInfo.environment["TTDD_NANO_FAST_MXFP4"] != "0"
        self.useDirectLUTMXFP4 = ProcessInfo.processInfo.environment["TTDD_NANO_MXFP4_DIRECT_LUT"] != "0"
        self.useEarlySpecSignal = ProcessInfo.processInfo.environment["TTDD_NANO_EARLY_SPEC"] != "0"
        self.useSpecDuringAttnAR = ProcessInfo.processInfo.environment["TTDD_NANO_SPEC_DURING_AR"] != "0"
        self.useFusedGDPDeltaNorm = ProcessInfo.processInfo.environment["TTDD_NANO_FUSED_GDP_NORM"] != "0"
        self.useOverlapLatentAR = ProcessInfo.processInfo.environment["TTDD_NANO_OVERLAP_LATENT_AR"] == "1"
        self.useShardedDownProj = shardDown
        self.useUnretainedCB = ProcessInfo.processInfo.environment["TTDD_NANO_UNRETAINED_CB"] != "0"
        self.profileEnabled = ProcessInfo.processInfo.environment["TTDD_NANO_PROFILE"] == "1"

        let prewarmMode = ProcessInfo.processInfo.environment["TTDD_NANO_PREWARM"] ?? "0"
        if prewarmMode != "0" && !prewarmMode.isEmpty {
            let useNegBias = (prewarmMode == "neg_bias")
            let useNormOnly = (prewarmMode == "norm_only")
            let allowL2Prewarm = ProcessInfo.processInfo.environment["TTDD_NANO_PREWARM_L2"] == "1"
            var blockPriors: [(block: Int, rankedExperts: [Int])] = []
            let trunkPtr = trunk.buffer.contents()
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            let expertCount = Mistral5NanoModelGeometry.routedExperts
            for (bIdx, block) in geometry.blocks.enumerated() {
                guard case .moe(let moeH) = trunk.blocks[bIdx].ffn else { continue }
                let gateBase = trunkPtr.advanced(by: moeH.gateOffset)
                    .assumingMemoryBound(to: UInt16.self)
                let preNormBase = trunk.blocks[bIdx].shortcutWide.map {
                    trunkPtr.advanced(by: $0.normWeight.offset).assumingMemoryBound(to: UInt16.self)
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
                        col += 4 // strided L2 sample (768 taps/row -> <2 ms across all 28 blocks!)
                    }
                    let rms = (normSq / Float(hidden / 4)).squareRoot()
                    let bias = moeH.routerBiasesCPU[eid]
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
                blockPriors.append((block.block, scored.map(\.eid)))
            }
            try? self.experts.prewarmFromRouterPriors(
                blockPriors: blockPriors,
                prewarmL2: allowL2Prewarm
            )
        }

        let iogpuMiB = Double(resolvedContext.device.currentAllocatedSize) / 1_048_576.0
        let trunkMiB = Double(trunk.totalBytes) / 1_048_576.0
        let l1MiB = Double(experts.expertSlab.length) / 1_048_576.0
        let l2MiB = Double(experts.l2VictimCache?.totalMappedBytes ?? 0) / 1_048_576.0
        FileHandle.standardError.write(
            Data(
                String(
                    format:
                        "[nano-engine rank=%d] trunk=%.1fMiB L1=%d(%.1fMiB) L2=%d(%.1fMiB) IOGPU=%.1fMiB chunk=%d ctxLimit=%d\n",
                    rank, trunkMiB, experts.l1Capacity, l1MiB, experts.l2Capacity, l2MiB, iogpuMiB,
                    resolvedChunk, self.state.contextLimit
                ).utf8))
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
        state.resetSequenceState()
    }

    // MARK: - Prefix Cache (Default-On Multi-Turn Prompt Reuse)

    private var isPrefixCacheEnabled: Bool {
        ProcessInfo.processInfo.environment["TTDD_PREFIX_CACHE"] != "0"
    }

    /// Restores the longest valid prefix snapshot matching `promptTokens` (leaving at least 1 token
    /// to prefill so final logits are computed cleanly) and returns the number of restored tokens.
    public func restoreLongestPrefixIfAvailable(promptTokens: [Int]) throws -> Int {
        guard isPrefixCacheEnabled, promptTokens.count >= 16 else { return 0 }
        let now = Date()
        prefixSnapshots.removeAll { now.timeIntervalSince($0.createdAt) > $0.ttlSeconds }
        var bestIdx: Int?
        var bestLen = 0
        let maxRestorable = promptTokens.count - 1
        for (idx, snap) in prefixSnapshots.enumerated() {
            let len = snap.tokenIDs.count
            guard len > bestLen, len <= maxRestorable else { continue }
            // Can only rewind append-only KV/indexer files if the snapshot's tokens are a prefix
            // of the current stored history in the active KV files!
            guard len <= processedTokenHistory.count,
                Array(processedTokenHistory.prefix(len)) == snap.tokenIDs,
                Array(promptTokens.prefix(len)) == snap.tokenIDs
            else {
                continue
            }
            bestLen = len
            bestIdx = idx
        }
        guard let matchIdx = bestIdx else {
            forceResetSequenceState()
            return 0
        }

        let snap = prefixSnapshots[matchIdx]
        // Refresh TTL on hit.
        prefixSnapshots[matchIdx] = NanoPrefixCacheSnapshot(
            tokenIDs: snap.tokenIDs,
            createdAt: now,
            ttlSeconds: snap.ttlSeconds,
            finalWideStreamsBF16: snap.finalWideStreamsBF16,
            gdpSnapshots: snap.gdpSnapshots,
            sparseOwnedCounts: snap.sparseOwnedCounts,
            sparseReplicatedCounts: snap.sparseReplicatedCounts
        )

        var gdpCursor = 0
        var sparseCursor = 0
        for block in geometry.blocks {
            switch block.mixer {
            case .gdp:
                let g = snap.gdpSnapshots[gdpCursor]
                gdpCursor += 1
                if let q = state.gdpQConvStates[block.block],
                    let k = state.gdpKConvStates[block.block],
                    let v = state.gdpVConvStates[block.block],
                    let r = state.gdpRecurrentStates[block.block]
                {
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
                }
            case .sparseMQA:
                let owned = snap.sparseOwnedCounts[sparseCursor]
                let rep = snap.sparseReplicatedCounts[sparseCursor]
                sparseCursor += 1
                if let kv = state.sparseKVStores[block.block] {
                    try kv.rewind(ownedRows: owned, replicatedRows: rep)
                }
                if let idxStore = state.sparseIndexerKeys[block.block] {
                    let existing = idxStore.snapshotRows()
                    idxStore.reset()
                    if owned > 0 {
                        try idxStore.restoreRows(existing.data.prefix(owned * 256), count: owned)
                    }
                }
            }
        }
        snap.finalWideStreamsBF16.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(state.wideStreamsBuf.contents(), base, snap.finalWideStreamsBF16.count * 2)
        }
        deferredFinalTail = nil
        processedTokens = snap.tokenIDs.count
        processedTokenHistory.removeSubrange(snap.tokenIDs.count..<processedTokenHistory.count)
        return snap.tokenIDs.count
    }

    private func capturePrefixSnapshot(ttlSeconds: Double = 1_800) {
        guard isPrefixCacheEnabled, processedTokens >= 15 else { return }
        try? flushDeferredFinalTailIfNeeded()
        var gdpSnaps: [(qConv: [Float], kConv: [Float], vConv: [Float], recurrent: [Float])] = []
        var sparseOwned: [Int] = []
        var sparseRep: [Int] = []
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
                guard let kv = state.sparseKVStores[block.block] else { return }
                sparseOwned.append(kv.localCount)
                sparseRep.append(kv.allVisibleCount)
            }
        }
        let wideCount = 3 * Mistral5NanoModelGeometry.hiddenSize
        let widePtr = state.wideStreamsBuf.contents().bindMemory(to: UInt16.self, capacity: wideCount)
        let wideCopy = Array(UnsafeBufferPointer(start: widePtr, count: wideCount))
        let snap = NanoPrefixCacheSnapshot(
            tokenIDs: processedTokenHistory,
            createdAt: Date(),
            ttlSeconds: ttlSeconds,
            finalWideStreamsBF16: wideCopy,
            gdpSnapshots: gdpSnaps,
            sparseOwnedCounts: sparseOwned,
            sparseReplicatedCounts: sparseRep
        )
        prefixSnapshots.removeAll { $0.tokenIDs.count == snap.tokenIDs.count }
        prefixSnapshots.append(snap)
        if prefixSnapshots.count > Self.maxPrefixSnapshots {
            prefixSnapshots.removeFirst(prefixSnapshots.count - Self.maxPrefixSnapshots)
        }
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
        shouldCancel: (() -> Bool)? = nil,
        onProgress: ((Int) -> Void)? = nil
    ) throws -> Int {
        guard !tokens.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("prefill requires at least one token")
        }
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
            restored = try restoreLongestPrefixIfAvailable(promptTokens: tokens)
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
        let snapshotBoundary = (prefixCacheAllowed && isPrefixCacheEnabled && tokens.count > 16)
            ? (tokens.count - 1) : -1
        var mediaCursor = 0
        if restored > 0 {
            for index in 0..<restored where tokens[index] == Mistral5NanoVisionEncoder.imageTokenID {
                mediaCursor += 1
            }
        }
        var cursor = restored
        while cursor < tokens.count {
            let limitForChunk = min(tokens.count, cursor + state.maxChunkTokens)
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
                    mediaStartIndex: mediaCursor
                )
                mediaCursor += chunk.reduce(0) {
                    $0 + ($1 == Mistral5NanoVisionEncoder.imageTokenID ? 1 : 0)
                }
            }
            cursor = limitForChunk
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

    private struct NanoPendingDecodeTail {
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

    private func flushDeferredFinalTailIfNeeded() throws {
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
        )
        let msg = String(
            format:
                "[NANO-PROF rank=%d %@ tok=%d] wall=%.2fms gpu=%.2fms | embAR=%.2f prep=%.2f(gpu %.2f) route=%.2f gdp=%.2f(gpu %.2f) sparse=%.2f(gpu %.2f) attnAR=%.2f dense=%.2f(gpu %.2f)+AR=%.2f moeHit=%.2f(gpu %.2f, %.1f/tok) wave1=%.2f(gpu %.2f) nvmeWait=%.2f wave2=%.2f(gpu %.2f, %.1f/tok) moeAR=%.2f tail=%.2f lmHead=%.2f(gpu %.2f) sampAR=%.2f | L1=%llu L2=%llu PF=%llu(sched=%d serv=%d canc=%d) NVMe=%llu\n",
            rank, label, p.tokens, wallTotal, gpuTotal,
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
            experts.prefetchPool.scheduledCount, experts.prefetchPool.servedCount,
            experts.prefetchPool.cancelledCount,
            experts.nvmeDemandCount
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
            tokenMaskRecvBuf = [UInt8](repeating: 0, count: worldSize * maskBytes)
            tokenMaskWords = [UInt32](repeating: 0, count: wordCount)
        }
        tokenMaskLocalBuf.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            memset(base, 0, maskBytes)
            guard rank == 0, let source = tokenMaskSource else { return }
            let words = source.nextTokenMask()
            guard words.count == wordCount else { return }
            for index in 0..<wordCount {
                base.storeBytes(
                    of: words[index], toByteOffset: index * 4, as: UInt32.self)
            }
        }
        try tokenMaskLocalBuf.withUnsafeBytes { source in
            try tokenMaskRecvBuf.withUnsafeMutableBytes { destination in
                guard let sourceBase = source.baseAddress,
                    let destinationBase = destination.baseAddress
                else { return }
                try ringColl.allGatherRaw(
                    local: sourceBase, output: destinationBase,
                    chunkBytes: maskBytes, layer: 0xFB)
            }
        }
        tokenMaskRecvBuf.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            for index in 0..<wordCount {
                tokenMaskWords[index] = base.loadUnaligned(
                    fromByteOffset: index * 4, as: UInt32.self)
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

    private static let cancelWireBit: UInt32 = 0x8000_0000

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
            experts.enqueueLookaheadPrefetch(
                targetBlock: probe.targetBlockNumber,
                predictedIDs: topIDs,
                maxCount: specRouterMaxPrefetch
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
            let fusedSingleCB = ProcessInfo.processInfo.environment["TTDD_NANO_FUSED_PREP_ATTN"] == "1"
            let canSingleCBSparse: Bool = {
                guard case .sparse = handles.attention,
                    let kv = state.sparseKVStores[block.block]
                else { return false }
                let topK = Mistral5NanoModelGeometry.dsaTopK
                return (position + 1) <= topK && (kv.allVisibleCount == position)
            }()

            if (dualCommit || fusedSingleCB) && ({
                if case .gdp = handles.attention { return true }
                return canSingleCBSparse
            }()) {
                let useDualX = (shardRows == 0) && (ProcessInfo.processInfo.environment["TTDD_NANO_DUALX_PROJ"] == "1")
                let useGPURouter = ProcessInfo.processInfo.environment["TTDD_NANO_GPU_ROUTER"] == "1"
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
                        biases: moeH.routerBiasesCPU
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
                if needSparseOwnedAppend, let kvStore = state.sparseKVStores[block.block] {
                    let kvPtr = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: 512)
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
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
                let tPrep0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                let prepCB = try makeCommandBuffer()
                guard let enc = context.makeDecodeComputeEncoder(prepCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create pre-attn MoE prep encoder")
                }
                encodeOpeningTransition(into: enc, shortcutRead: shortW)
                if shardRows > 0 {
                    dispatchNanoBF16GEMV(
                        encoder: enc,
                        weightsOffset: moeH.downOffset,
                        x: state.shortcutNormedBuf,
                        xOffset: 0,
                        y: state.moeDownShardBuf,
                        yOffset: 0,
                        rows: shardRows,
                        cols: hidden
                    )
                    dispatchNanoBF16GEMV(
                        encoder: enc,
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
                        encoder: enc,
                        weightsOffset: moeH.fusedDownGate.offset,
                        x: state.shortcutNormedBuf,
                        xOffset: 0,
                        y: state.moeDownGateBuf,
                        yOffset: 0,
                        rows: 1_280,
                        cols: hidden
                    )
                }
                enc.endEncoding()
                try commitAndWait(prepCB, label: "nano.decode.moePrep.\(block.block)")
                let tRoute0 = profileEnabled ? DispatchTime.now().uptimeNanoseconds : 0
                if profileEnabled {
                    stageProfile.moePrepWallNs &+= tRoute0 &- tPrep0
                    stageProfile.moePrepGPUNs &+= Self.gpuDurationNs(prepCB)
                }

                let gatePtr = state.moeDownGateBuf.contents()
                    .advanced(by: 768 * 4)
                    .bindMemory(to: Float.self, capacity: 512)
                let routing = try Mistral5NanoRouterCPU.routeFromPointer(
                    logitsPtr: gatePtr,
                    biases: moeH.routerBiasesCPU
                )
                preparedMoE = try experts.prepareTopK(
                    block: block.block,
                    routing: routing,
                    issueTemporalPrefetch: !useSpecRouterLookahead
                )
                if profileEnabled {
                    stageProfile.cpuRoutePrepNs &+= DispatchTime.now().uptimeNanoseconds &- tRoute0
                }

                switch handles.attention {
                case .gdp(let gdpH):
                    try executeDecodeGDP(blockIndex: block.block, handles: gdpH, preEncode: nil)
                case .sparse(let sparseH):
                    try executeDecodeSparse(
                        blockIndex: block.block,
                        handles: sparseH,
                        position: position,
                        preEncode: nil
                    )
                }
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
        var asyncSpecProbe2: (targetBlockNumber: Int, biases: [Float])?
        if useSpecRouterLookahead && useSpecDuringAttnAR,
            handles.ffn != nil,
            (blockIndex == 2 || ({ if case .moe = handles.ffn { return true }; return false }())),
            let nextIdx = nextMoEBlockIndex[blockIndex == 2 ? 3 : blockIndex],
            case .moe(let nextMoEH) = trunk.blocks[nextIdx].ffn,
            let nextShortW = trunk.blocks[nextIdx].shortcutWide
        {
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
                if useSpecL2Lookahead,
                    let secIdx = secondMoEBlockIndex[blockIndex == 2 ? 3 : blockIndex],
                    case .moe(let secMoEH) = trunk.blocks[secIdx].ffn,
                    let secShortW = trunk.blocks[secIdx].shortcutWide
                {
                    encodeWideRead(
                        encoder: sEnc,
                        streamsOffset: 0,
                        readHandles: secShortW,
                        output: state.specShortcutNormed2Buf,
                        tokens: 1,
                        eps: eps
                    )
                    dispatchNanoBF16GEMV(
                        encoder: sEnc,
                        weightsOffset: secMoEH.gateOffset,
                        x: state.specShortcutNormed2Buf,
                        xOffset: 0,
                        y: state.specGateLogits2Buf,
                        yOffset: 0,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden
                    )
                    asyncSpecProbe2 = (geometry.blocks[secIdx].block, secMoEH.routerBiasesCPU)
                }
                sEnc.endEncoding()
                asyncSpecTicket = context.commitAsyncWithTicket(specCB, onSeparateSpecQueue: true)
                asyncSpecCB = specCB
                asyncSpecProbe = (geometry.blocks[nextIdx].block, nextMoEH.routerBiasesCPU)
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
                dispatchMXFP4W2Reduce(encoder: rEnc, descriptorsBuf: state.moeDescriptorsBuf)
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

    private func encodeGDPSequenceStep(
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

    /// Zero-allocation packing of `<= 2,048` local indexer candidates + `1,024` local query floats into `dst` (`20,480` B).
    private func packSparseStageRecord(
        keyCount: Int,
        scoresPtr: UnsafePointer<Float>?,
        keepPtr: UnsafePointer<UInt8>?,
        localQPtr: UnsafePointer<Float>,
        topK: Int,
        into dst: UnsafeMutableRawPointer
    ) {
        let budget = min(topK, keyCount)
        var written = 0
        if keyCount > 0, let scores = scoresPtr, let keep = keepPtr {
            for idx in 0..<keyCount where keep[idx] != 0 {
                let gPos = Int32(rank + idx * worldSize)
                dst.storeBytes(of: scores[idx].bitPattern, toByteOffset: written * 8, as: UInt32.self)
                dst.storeBytes(of: gPos, toByteOffset: written * 8 + 4, as: Int32.self)
                written += 1
                if written == budget { break }
            }
        }
        let negInfBits = (-Float.infinity).bitPattern
        while written < topK {
            dst.storeBytes(of: negInfBits, toByteOffset: written * 8, as: UInt32.self)
            dst.storeBytes(of: Int32(-1), toByteOffset: written * 8 + 4, as: Int32.self)
            written += 1
        }
        memcpy(dst.advanced(by: topK * 8), localQPtr, 1_024 * 4)
    }

    /// Zero-Dictionary disjoint-rank DCP top-K merge + `allQueries` extraction from `worldSize` gathered records.
    /// Each rank owns slot `t` inside its `slotStride`-byte slice (`rank * slotStride + slotOffset`).
    private func unpackSparseStageAndSelectLocalIndices(
        gatheredBase: UnsafeRawPointer,
        rankStrideBytes: Int,
        slotOffsetBytes: Int,
        topK: Int,
        allQueriesDst: UnsafeMutablePointer<Float>
    ) {
        state.dcpMergedCandidates.removeAll(keepingCapacity: true)
        let candBytes = topK * 8
        for r in 0..<worldSize {
            let rRec = gatheredBase.advanced(by: r * rankStrideBytes + slotOffsetBytes)
            memcpy(allQueriesDst.advanced(by: r * 1_024), rRec.advanced(by: candBytes), 1_024 * 4)
            for idx in 0..<topK {
                let off = idx * 8
                let pos = rRec.loadUnaligned(fromByteOffset: off + 4, as: Int32.self)
                guard pos >= 0 else { break }
                let rawScore = Float(bitPattern: rRec.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                let score = rawScore.isNaN ? Float.infinity : rawScore
                state.dcpMergedCandidates.append((score: score, position: pos))
            }
        }
        state.dcpMergedCandidates.sort { lhs, rhs in
            if lhs.score != rhs.score { return lhs.score > rhs.score }
            return lhs.position < rhs.position
        }
        state.dcpGlobalTopK.removeAll(keepingCapacity: true)
        let limit = min(topK, state.dcpMergedCandidates.count)
        for i in 0..<limit {
            state.dcpGlobalTopK.append(Int(state.dcpMergedCandidates[i].position))
        }
        state.dcpGlobalTopK.sort()

        state.dcpLocalIndices.removeAll(keepingCapacity: true)
        for pos in state.dcpGlobalTopK where (pos % worldSize) == rank {
            state.dcpLocalIndices.append(pos / worldSize)
        }
    }

    /// Zero-allocation in-place LSE combine across `worldSize` gathered `16,448`-byte partials, writing
    /// this rank's 4-head (`1,024` float) slice directly into `dst1024` (optionally rounded to BF16).
    private func combineGatheredSparsePartialsToLocalSlice(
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

    private func executeDecodeSparse(
        blockIndex: Int,
        handles: NanoSparseHandles,
        position: Int,
        preEncode: ((MTLComputeCommandEncoder) -> Void)?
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
        let topK = Mistral5NanoModelGeometry.dsaTopK // 2,048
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

        var projRowsU = UInt32(projRows)
        var repPosI = Int32(singleCBAllVisible ? position : -1)
        enc.setComputePipelineState(pipelines.sparseRoundPackStoreKVPSO)
        enc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        enc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        enc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 2)
        enc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 3)
        enc.setBytes(&projRowsU, length: 4, index: 4)
        enc.setBytes(&repPosI, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (projRows + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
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

            var cols128: UInt32 = 128
            enc.setComputePipelineState(pipelines.bf16PackRowsPSO)
            enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
            enc.setBuffer(idxStore.bf16Buffer, offset: slot * 128 * 2, index: 1)
            enc.setBytes(&cols128, length: 4, index: 2)
            enc.setBytes(&rows1, length: 4, index: 3)
            enc.setBytes(&cols128, length: 4, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: 2, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        }

        if singleCBAllVisible {
            let countInt = position + 1
            var countVal = UInt32(countInt)
            var headsVal: UInt32 = 4
            var scaleVal = Float(1.0 / 256.0).squareRoot()
            enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
            enc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
            enc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 1)
            enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
            enc.setBytes(&countVal, length: 4, index: 3)
            enc.setBytes(&scaleVal, length: 4, index: 4)
            enc.setBytes(&headsVal, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (4 * countInt + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
            enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            enc.setBytes(&countVal, length: 4, index: 1)
            enc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
            enc.setBytes(&headsVal, length: 4, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
            enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            enc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 1)
            enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 2)
            enc.setBytes(&countVal, length: 4, index: 3)
            enc.setBytes(&headsVal, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: 256 / 4, height: 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
                var kcU = UInt32(keyCountForSearch)
                enc.setComputePipelineState(pipelines.indexerScoresPSO)
                enc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
                enc.setBuffer(idxStore.bf16Buffer, offset: 0, index: 1)
                enc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 2)
                enc.setBuffer(state.indexerScoresBuf, offset: 0, index: 3)
                enc.setBytes(&kcU, length: 4, index: 4)
                enc.dispatchThreadgroups(
                    MTLSize(width: (keyCountForSearch + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
        }
        enc.endEncoding()

        if !allVisible && keyCountForSearch > 0 {
            try MetalOps.encodeQSAIndexerSelect(
                context: context,
                commandBuffer: stageCB,
                scores: state.indexerScoresBuf,
                keep: state.indexerKeepBuf,
                visibleKeys: keyCountForSearch,
                budget: min(topK, keyCountForSearch),
                blockRatio: 1
            )
        }
        try commitAndWait(stageCB, label: "nano.decode.sparseStage.\(blockIndex)")
        if profileEnabled { sparseGPUNs &+= Self.gpuDurationNs(stageCB) }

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
            let countInt = position + 1
            var countVal = UInt32(countInt)
            var headsVal: UInt32 = 4
            var scaleVal = Float(1.0 / 256.0).squareRoot()
            aEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
            aEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
            aEnc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 1)
            aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
            aEnc.setBytes(&countVal, length: 4, index: 3)
            aEnc.setBytes(&scaleVal, length: 4, index: 4)
            aEnc.setBytes(&headsVal, length: 4, index: 5)
            aEnc.dispatchThreadgroups(
                MTLSize(width: (4 * countInt + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            aEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
            aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            aEnc.setBytes(&countVal, length: 4, index: 1)
            aEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
            aEnc.setBytes(&headsVal, length: 4, index: 3)
            aEnc.dispatchThreadgroups(
                MTLSize(width: 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )

            aEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
            aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            aEnc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 1)
            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 2)
            aEnc.setBytes(&countVal, length: 4, index: 3)
            aEnc.setBytes(&headsVal, length: 4, index: 4)
            aEnc.dispatchThreadgroups(
                MTLSize(width: 256 / 4, height: 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            var outCount: UInt32 = 1_024
            aEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            aEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            aEnc.setBytes(&outCount, length: 4, index: 1)
            aEnc.dispatchThreadgroups(MTLSize(width: 16, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

            MetalOps.dispatchBF16GEMV(
                context: context,
                encoder: aEnc,
                weights: trunk.buffer,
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
            let recBytes = NanoSessionState.sparseStageRecordBytes
            let sPtr = keyCountForSearch > 0
                ? UnsafePointer(state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCountForSearch))
                : nil
            let kPtr = keyCountForSearch > 0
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
                let kDst = state.sparseGatheredKBF16Buf.contents().bindMemory(
                    to: UInt16.self, capacity: localCount * 256)
                let vDst = state.sparseGatheredVBF16Buf.contents().bindMemory(
                    to: UInt16.self, capacity: localCount * 256)
                try kvStore.gatherRows(localIndices: state.dcpLocalIndices, keysDestination: kDst, valuesDestination: vDst)

                let dcpCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dcpCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create DCP sparse attention encoder")
                }
                var countVal = UInt32(localCount)
                var heads16: UInt32 = 16
                var scaleVal = Float(1.0 / 256.0).squareRoot()
                dEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
                dEnc.setBuffer(state.sparseGatheredQBuf, offset: 0, index: 0)
                dEnc.setBuffer(state.sparseGatheredKBF16Buf, offset: 0, index: 1)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
                dEnc.setBytes(&countVal, length: 4, index: 3)
                dEnc.setBytes(&scaleVal, length: 4, index: 4)
                dEnc.setBytes(&heads16, length: 4, index: 5)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: (16 * localCount + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                dEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                dEnc.setBytes(&countVal, length: 4, index: 1)
                dEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
                dEnc.setBytes(&heads16, length: 4, index: 3)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                dEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                dEnc.setBuffer(state.sparseGatheredVBF16Buf, offset: 0, index: 1)
                dEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 2)
                dEnc.setBytes(&countVal, length: 4, index: 3)
                dEnc.setBytes(&heads16, length: 4, index: 4)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: 256 / 4, height: 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                dEnc.endEncoding()
                try commitAndWait(dcpCB, label: "nano.decode.sparseDCP.\(blockIndex)")

                state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    memcpy(base, state.sparseAttnOutBuf.contents(), 16 * 256 * 4)
                    memcpy(base.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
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
            try MetalOps.encodeBF16GEMV(
                context: context,
                commandBuffer: woCB,
                weights: trunk.buffer,
                weightsOffset: handles.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024
            )
            try commitAndWait(woCB, label: "nano.decode.sparseWO.\(blockIndex)")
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
            let kDst = state.sparseGatheredKBF16Buf.contents().bindMemory(
                to: UInt16.self, capacity: localIndices.count * 256)
            let vDst = state.sparseGatheredVBF16Buf.contents().bindMemory(
                to: UInt16.self, capacity: localIndices.count * 256)
            try kvStore.gatherRows(localIndices: localIndices, keysDestination: kDst, valuesDestination: vDst)
            allQueries.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(state.sparseGatheredQBuf.contents(), base, allQueries.count * 4)
                }
            }

            let dcpCB = try makeCommandBuffer()
            guard let dEnc = context.makeDecodeComputeEncoder(dcpCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create DCP sparse attention encoder")
            }
            let countInt = localIndices.count
            var countVal = UInt32(countInt)
            var heads16: UInt32 = 16
            var scaleVal = Float(1.0 / 256.0).squareRoot()
            dEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
            dEnc.setBuffer(state.sparseGatheredQBuf, offset: 0, index: 0)
            dEnc.setBuffer(state.sparseGatheredKBF16Buf, offset: 0, index: 1)
            dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
            dEnc.setBytes(&countVal, length: 4, index: 3)
            dEnc.setBytes(&scaleVal, length: 4, index: 4)
            dEnc.setBytes(&heads16, length: 4, index: 5)
            dEnc.dispatchThreadgroups(
                MTLSize(width: (16 * countInt + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            dEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
            dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            dEnc.setBytes(&countVal, length: 4, index: 1)
            dEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
            dEnc.setBytes(&heads16, length: 4, index: 3)
            dEnc.dispatchThreadgroups(
                MTLSize(width: 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )

            dEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
            dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
            dEnc.setBuffer(state.sparseGatheredVBF16Buf, offset: 0, index: 1)
            dEnc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 2)
            dEnc.setBytes(&countVal, length: 4, index: 3)
            dEnc.setBytes(&heads16, length: 4, index: 4)
            dEnc.dispatchThreadgroups(
                MTLSize(width: 256 / 4, height: 16, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
        try MetalOps.encodeBF16GEMV(
            context: context,
            commandBuffer: woCB,
            weights: trunk.buffer,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 1_024
        )
        try commitAndWait(woCB, label: "nano.decode.sparseWO.\(blockIndex)")
    }

    // MARK: - In-Place Chunked GEMM + Expert-Grouped Prefill (`B <= 256`)

    private func advancePrefillChunk(
        tokens: [Int], inPlaceSnapshotCount: Int? = nil,
        mediaRows: [Float]? = nil, mediaStartIndex: Int = 0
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
                var uniqueSet = Set<Int>()
                uniqueSet.reserveCapacity(min(512, N * 10))
                for t in 0..<N {
                    let gBase = downGateBase.advanced(by: t * 1_280 + 768)
                    let r = try Mistral5NanoRouterCPU.routeFromPointer(logitsPtr: gBase, biases: moeH.routerBiasesCPU)
                    prefillMoERoutings.append(r)
                    for eid in r.expertIDs {
                        uniqueSet.insert(eid)
                    }
                }
                if let lastRouting = prefillMoERoutings.last {
                    experts.seedLastRouted(block: block.block, expertIDs: lastRouting.expertIDs)
                }
                let uniqueSorted = uniqueSet.sorted()
                let prepared = try experts.beginPrefillUnionLoad(
                    block: block.block,
                    uniqueSortedExperts: uniqueSorted
                )
                prefillMoEOffsets = prepared.offsets
                prefillMoENVMeHandle = prepared.handle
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

        // Record in-place prefix snapshot at slot `sc - 1` BEFORE overwriting slot `0` with slot `N - 1`!
        if let sc = snapCount, sc >= 1, startPosition + sc >= 15 {
            let wideCount = 3 * hidden
            let wideBase = state.wideStreamsBuf.contents()
                .advanced(by: (sc - 1) * wideCount * 2)
                .bindMemory(to: UInt16.self, capacity: wideCount)
            let wideCopy = Array(UnsafeBufferPointer(start: wideBase, count: wideCount))
            var snapTokens = processedTokenHistory
            snapTokens.append(contentsOf: tokens.prefix(sc))
            let snap = NanoPrefixCacheSnapshot(
                tokenIDs: snapTokens,
                createdAt: Date(),
                ttlSeconds: 1_800,
                finalWideStreamsBF16: wideCopy,
                gdpSnapshots: capturedGDPSnaps,
                sparseOwnedCounts: capturedSparseOwned,
                sparseReplicatedCounts: capturedSparseRep
            )
            prefixSnapshots.removeAll { $0.tokenIDs.count == snap.tokenIDs.count }
            prefixSnapshots.append(snap)
            if prefixSnapshots.count > Self.maxPrefixSnapshots {
                prefixSnapshots.removeFirst(prefixSnapshots.count - Self.maxPrefixSnapshots)
            }
        }

        // Copy the final token's wide residual (`slot N - 1`) into slot `0` so `computeLocalLogitsPointer()`
        // always reads slot `0` uniformly after prefill or decode!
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

    private func executePrefillGDP(
        blockIndex: Int,
        handles: NanoGDPHandles,
        tokens N: Int,
        snapshotAfterTokens: Int? = nil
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

        if let sc = snapshotAfterTokens, sc > 0, sc < N {
            // 2-CB GDP split only on the single final chunk where a prefix snapshot is captured (`sc` tokens -> snapshot -> `N - sc` + `wo` GEMM):
            let cb1 = try makeCommandBuffer()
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

        // 1. Batched BF16 GEMM for all `N` tokens on the 4,632-row fused projection,
        //    sequential causal recurrent scan across the `N` tokens on GPU,
        //    and batched BF16 GEMM for `wo` across all `N` tokens — all inside ONE command buffer!
        let cb = try makeCommandBuffer()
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

    private func executePrefillSparse(
        blockIndex: Int,
        handles: NanoSparseHandles,
        startPosition: Int,
        tokens N: Int
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = Mistral5NanoModelGeometry.dsaTopK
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
                    let slot = try idxStore.reserveSlot()
                    memcpy(
                        idxStore.bf16Buffer.contents().advanced(by: slot * 128 * 2),
                        idxKeyBase.advanced(by: t * 128),
                        128 * 2
                    )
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
            var heads4: UInt32 = 4
            var scaleVal = Float(1.0 / 256.0).squareRoot()
            for t in 0..<N {
                let countInt = startPosition + t + 1
                var countVal = UInt32(countInt)
                aEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
                aEnc.setBuffer(state.sparseFusedProjBuf, offset: t * 1_668 * 4, index: 0)
                aEnc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 1)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
                aEnc.setBytes(&countVal, length: 4, index: 3)
                aEnc.setBytes(&scaleVal, length: 4, index: 4)
                aEnc.setBytes(&heads4, length: 4, index: 5)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: (4 * countInt + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                aEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                aEnc.setBytes(&countVal, length: 4, index: 1)
                aEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
                aEnc.setBytes(&heads4, length: 4, index: 3)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                aEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                aEnc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 1)
                aEnc.setBuffer(state.sparseAttnOutBuf, offset: t * 1_024 * 4, index: 2)
                aEnc.setBytes(&countVal, length: 4, index: 3)
                aEnc.setBytes(&heads4, length: 4, index: 4)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: 256 / 4, height: 4, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
                    let slot = try idxStore.reserveSlot()
                    memcpy(
                        idxStore.bf16Buffer.contents().advanced(by: slot * 128 * 2),
                        idxKeyBase.advanced(by: t * 128),
                        128 * 2
                    )
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                visPtr[t] = UInt32(idxStore.count)
            }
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
                    var strideU = UInt32(strideKeys)
                    var subNU = UInt32(subN)
                    sEnc.setComputePipelineState(pipelines.indexerScoresBatchPSO)
                    sEnc.setBuffer(state.sparseIdxQueryBuf, offset: baseT * 512 * 4, index: 0)
                    sEnc.setBuffer(idxStore.bf16Buffer, offset: 0, index: 1)
                    sEnc.setBuffer(state.sparseFusedProjBuf, offset: baseT * 1_668 * 4, index: 2)
                    sEnc.setBuffer(state.indexerVisCountsBuf, offset: baseT * 4, index: 3)
                    sEnc.setBuffer(state.indexerScoresBuf, offset: 0, index: 4)
                    sEnc.setBytes(&strideU, length: 4, index: 5)
                    sEnc.setBytes(&subNU, length: 4, index: 6)
                    sEnc.dispatchThreadgroups(
                        MTLSize(width: (strideKeys + 3) / 4, height: subN, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    sEnc.endEncoding()
                    for subIdx in 0..<subN {
                        let vis = Int(visPtr[baseT + subIdx])
                        if vis > 0 {
                            try MetalOps.encodeQSAIndexerSelect(
                                context: context,
                                commandBuffer: sCB,
                                scores: state.indexerScoresBuf,
                                scoresOffset: subIdx * strideKeys * 4,
                                keep: state.indexerKeepBuf,
                                keepOffset: subIdx * strideKeys,
                                visibleKeys: vis,
                                budget: min(topK, vis),
                                blockRatio: 1
                            )
                        }
                    }
                    try commitAndWait(sCB, label: "nano.prefill.idxSelectBatch.\(blockIndex).\(baseT)")

                    let recBytes = NanoSessionState.sparseStageRecordBytes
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
                                keepPtr: keepBase.advanced(by: subIdx * strideKeys),
                                localQPtr: fusedBase.advanced(by: t * 1_668),
                                topK: topK,
                                into: base.advanced(by: t * recBytes)
                            )
                        }
                    }
                    baseT += subN
                }
            } else {
                let recBytes = NanoSessionState.sparseStageRecordBytes
                state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for t in 0..<N {
                        packSparseStageRecord(
                            keyCount: 0,
                            scoresPtr: nil,
                            keepPtr: nil,
                            localQPtr: fusedBase.advanced(by: t * 1_668),
                            topK: topK,
                            into: base.advanced(by: t * recBytes)
                        )
                    }
                }
            }

            // ONE batched `allGatherRaw` for all `N` tokens' candidates + local queries!
            let recBytes = NanoSessionState.sparseStageRecordBytes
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
            let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
            for t in 0..<N {
                state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                    guard let rBase = recvRaw.baseAddress else { return }
                    unpackSparseStageAndSelectLocalIndices(
                        gatheredBase: rBase,
                        rankStrideBytes: totalStageBytes,
                        slotOffsetBytes: t * recBytes,
                        topK: topK,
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
                    let kDst = state.sparseGatheredKBF16Buf.contents().bindMemory(
                        to: UInt16.self, capacity: localCount * 256)
                    let vDst = state.sparseGatheredVBF16Buf.contents().bindMemory(
                        to: UInt16.self, capacity: localCount * 256)
                    try kvStore.gatherRows(
                        localIndices: state.dcpLocalIndices,
                        keysDestination: kDst,
                        valuesDestination: vDst
                    )

                    let dCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP attn encoder")
                    }
                    var countVal = UInt32(localCount)
                    var heads16: UInt32 = 16
                    var scaleVal = Float(1.0 / 256.0).squareRoot()
                    dEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
                    dEnc.setBuffer(state.sparseGatheredQBuf, offset: 0, index: 0)
                    dEnc.setBuffer(state.sparseGatheredKBF16Buf, offset: 0, index: 1)
                    dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
                    dEnc.setBytes(&countVal, length: 4, index: 3)
                    dEnc.setBytes(&scaleVal, length: 4, index: 4)
                    dEnc.setBytes(&heads16, length: 4, index: 5)
                    dEnc.dispatchThreadgroups(
                        MTLSize(width: (16 * localCount + 3) / 4, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    dEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
                    dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                    dEnc.setBytes(&countVal, length: 4, index: 1)
                    dEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
                    dEnc.setBytes(&heads16, length: 4, index: 3)
                    dEnc.dispatchThreadgroups(
                        MTLSize(width: 16, height: 1, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                    )
                    dEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
                    dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                    dEnc.setBuffer(state.sparseGatheredVBF16Buf, offset: 0, index: 1)
                    dEnc.setBuffer(state.ffnMidBuf, offset: 0, index: 2)
                    dEnc.setBytes(&countVal, length: 4, index: 3)
                    dEnc.setBytes(&heads16, length: 4, index: 4)
                    dEnc.dispatchThreadgroups(
                        MTLSize(width: 256 / 4, height: 16, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
                let slot = try idxStore.reserveSlot()
                memcpy(
                    idxStore.bf16Buffer.contents().advanced(by: slot * 128 * 2),
                    idxKeyBase.advanced(by: t * 128),
                    128 * 2
                )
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
                let countInt = pos + 1
                var countVal = UInt32(countInt)
                var heads4: UInt32 = 4
                var scaleVal = Float(1.0 / 256.0).squareRoot()
                aEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
                aEnc.setBuffer(state.sparseFusedProjBuf, offset: t * 1_668 * 4, index: 0)
                aEnc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 1)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
                aEnc.setBytes(&countVal, length: 4, index: 3)
                aEnc.setBytes(&scaleVal, length: 4, index: 4)
                aEnc.setBytes(&heads4, length: 4, index: 5)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: (4 * countInt + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                aEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                aEnc.setBytes(&countVal, length: 4, index: 1)
                aEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
                aEnc.setBytes(&heads4, length: 4, index: 3)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )

                aEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
                aEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                aEnc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 1)
                aEnc.setBuffer(state.sparseAttnOutBuf, offset: t * 1_024 * 4, index: 2)
                aEnc.setBytes(&countVal, length: 4, index: 3)
                aEnc.setBytes(&heads4, length: 4, index: 4)
                aEnc.dispatchThreadgroups(
                    MTLSize(width: 256 / 4, height: 4, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
                var kcU = UInt32(keyCount)
                sEnc.setComputePipelineState(pipelines.indexerScoresPSO)
                sEnc.setBuffer(state.sparseIdxQueryBuf, offset: t * 512 * 4, index: 0)
                sEnc.setBuffer(idxStore.bf16Buffer, offset: 0, index: 1)
                sEnc.setBuffer(state.sparseFusedProjBuf, offset: (t * 1_668 + 1_664) * 4, index: 2)
                sEnc.setBuffer(state.indexerScoresBuf, offset: 0, index: 3)
                sEnc.setBytes(&kcU, length: 4, index: 4)
                sEnc.dispatchThreadgroups(
                    MTLSize(width: (keyCount + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
                let kDst = state.sparseGatheredKBF16Buf.contents().bindMemory(
                    to: UInt16.self, capacity: localIndices.count * 256)
                let vDst = state.sparseGatheredVBF16Buf.contents().bindMemory(
                    to: UInt16.self, capacity: localIndices.count * 256)
                try kvStore.gatherRows(localIndices: localIndices, keysDestination: kDst, valuesDestination: vDst)
                allQueries.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.sparseGatheredQBuf.contents(), base, allQueries.count * 4)
                    }
                }

                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create prefill DCP attn encoder")
                }
                let countInt = localIndices.count
                var countVal = UInt32(countInt)
                var heads16: UInt32 = 16
                var scaleVal = Float(1.0 / 256.0).squareRoot()
                dEnc.setComputePipelineState(pipelines.sparseScoresAllPSO)
                dEnc.setBuffer(state.sparseGatheredQBuf, offset: 0, index: 0)
                dEnc.setBuffer(state.sparseGatheredKBF16Buf, offset: 0, index: 1)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
                dEnc.setBytes(&countVal, length: 4, index: 3)
                dEnc.setBytes(&scaleVal, length: 4, index: 4)
                dEnc.setBytes(&heads16, length: 4, index: 5)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: (16 * countInt + 3) / 4, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                dEnc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                dEnc.setBytes(&countVal, length: 4, index: 1)
                dEnc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
                dEnc.setBytes(&heads16, length: 4, index: 3)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )

                dEnc.setComputePipelineState(pipelines.sparseOutputAllPSO)
                dEnc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
                dEnc.setBuffer(state.sparseGatheredVBF16Buf, offset: 0, index: 1)
                dEnc.setBuffer(state.ffnMidBuf, offset: 0, index: 2)
                dEnc.setBytes(&countVal, length: 4, index: 3)
                dEnc.setBytes(&heads16, length: 4, index: 4)
                dEnc.dispatchThreadgroups(
                    MTLSize(width: 256 / 4, height: 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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
        try MetalOps.encodeBF16GEMM(
            context: context,
            commandBuffer: woCB,
            weights: trunk.buffer,
            weightsOffset: handles.wo.offset,
            x: state.sparseAttnOutBuf,
            y: state.blockUpdateBuf,
            rows: hidden,
            cols: 1_024,
            tokenCount: N
        )
        try commitAndWait(woCB, label: "nano.prefill.sparseWO.\(blockIndex)")
    }

    private func executePrefillMoE(
        blockIndex: Int,
        attnWide: NanoWideConnectionHandles,
        ffnWide: NanoWideConnectionHandles,
        handles: NanoMoEFFNHandles,
        tokens N: Int,
        tokenRoutings: [Mistral5NanoRouterResult],
        slabOffsets: [Int: UInt64],
        nvmeHandle: NVMeAsyncReadHandle?,
        eps: Float,
        maxForget: Float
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
            streamsOffset: 0,
            update: state.blockUpdateBuf,
            connHandles: attnWide,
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
        prepCB.commit()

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
            for slot in 0..<10 {
                let eid = r.expertIDs[slot]
                let wt = r.weights[slot]
                guard let slabOff = slabOffsets[eid] else {
                    prepCB.waitUntilCompleted()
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
            prepCB.waitUntilCompleted()
            throw error
        }

        // 3. Dispatch 4-token-tiled expert-major MXFP4 W1 + W2 (`~4x` lower DRAM traffic!) + canonical top-10 reduce!
        let expCB = try makeCommandBuffer()
        guard let eEnc = context.makeDecodeComputeEncoder(expCB) else {
            prepCB.waitUntilCompleted()
            throw Mistral5NanoMetalError.commandFailed("cannot create prefill MXFP4 encoder")
        }
        var numSlices = UInt32(uniqueSliceCount)
        let useCanonicalW2Accum = ProcessInfo.processInfo.environment["TTDD_NANO_FAST_TILED_W2"] != "1"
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
            eEnc.setComputePipelineState(pipelines.mxfp4PrefillW2AccumPSO)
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
        guard prepCB.status == .completed || { prepCB.waitUntilCompleted(); return prepCB.status == .completed }() else {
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
                streamsOffset: 0,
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
            streamsOffset: 0,
            update: state.blockUpdateBuf,
            connHandles: ffnWide,
            tokens: N,
            maxForget: maxForget
        )
        fEnc.endEncoding()
        try commitAndWait(finCB, label: "nano.prefill.moeFinish.\(blockIndex)")
    }

    // MARK: - Low-Level Metal & Collective Helpers

    private func makeCommandBuffer() throws -> MTLCommandBuffer {
        let cb = useUnretainedCB
            ? context.commandQueue.makeCommandBufferWithUnretainedReferences()
            : context.commandQueue.makeCommandBuffer()
        guard let cb else {
            throw Mistral5NanoMetalError.commandFailed("cannot create Nano command buffer")
        }
        return cb
    }

    private func commitAndWait(_ cb: MTLCommandBuffer, label: String) throws {
        try Mistral5NanoCommandWait.commitAndSpin(cb, context: context, failure: label)
        if profileEnabled {
            cb.waitUntilCompleted()
        }
    }

    private func encodeNanoBF16GEMM(
        commandBuffer: MTLCommandBuffer,
        weightsOffset: Int,
        x: MTLBuffer,
        y: MTLBuffer,
        rows M: Int,
        cols K: Int,
        tokenCount N: Int
    ) throws {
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

    private func encodeWideInit(tokens: Int, into cb: MTLCommandBuffer) throws {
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

    private func dispatchNanoBF16GEMV(
        encoder: MTLComputeCommandEncoder,
        weightsOffset: Int,
        x: MTLBuffer,
        xOffset: Int,
        y: MTLBuffer,
        yOffset: Int,
        rows M: Int,
        cols K: Int
    ) {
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
        // All `K > 1024` (`K == 3072`) Nano GEMV inputs (`mixerNormedBuf`, `shortcutNormedBuf`, `ffnNormedBuf`,
        // `finalHiddenBuf`, `sparseLNOutBuf`, `specShortcutNormedBuf`) are BF16-rounded (`nano_round_bf16_f32`),
        // so `6.0 KiB` `threadgroup ushort sx[3072]` (`5` TGs/core = `2.5x` AGX occupancy!) is 0.0-ULP lossless!
        if K > 1_024 && K <= 3_072 && (K & 3) == 0
            && (xOffset & 15) == 0 && (weightsOffset & 7) == 0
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
        descriptorsBuf: MTLBuffer
    ) {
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
        dispatchMXFP4W2Reduce(encoder: enc, descriptorsBuf: state.moeDescriptorsBuf)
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
            dispatchMXFP4W2Reduce(encoder: hEnc, descriptorsBuf: state.moeDescriptorsBuf)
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
        var projRowsU = UInt32(projRows)
        var repPosI = Int32(position)
        enc.setComputePipelineState(pipelines.sparseRoundPackStoreKVPSO)
        enc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        enc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        enc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 2)
        enc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 3)
        enc.setBytes(&projRowsU, length: 4, index: 4)
        enc.setBytes(&repPosI, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (projRows + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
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
            enc.setComputePipelineState(pipelines.bf16PackRowsPSO)
            enc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
            enc.setBuffer(idxStore.bf16Buffer, offset: slot * 128 * 2, index: 1)
            enc.setBytes(&dim128, length: 4, index: 2)
            enc.setBytes(&rows1, length: 4, index: 3)
            enc.setBytes(&dim128, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: 2, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
        let countInt = position + 1
        var countVal = UInt32(countInt)
        var heads4: UInt32 = 4
        var scaleVal = Float(1.0 / 256.0).squareRoot()
        enc.setComputePipelineState(pipelines.sparseScoresAllPSO)
        enc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        enc.setBuffer(kvStore.replicatedKeysBuffer, offset: 0, index: 1)
        enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 2)
        enc.setBytes(&countVal, length: 4, index: 3)
        enc.setBytes(&scaleVal, length: 4, index: 4)
        enc.setBytes(&heads4, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (4 * countInt + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.sparseSoftmaxPSO)
        enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
        enc.setBytes(&countVal, length: 4, index: 1)
        enc.setBuffer(state.sparseAttnLSEBuf, offset: 0, index: 2)
        enc.setBytes(&heads4, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        enc.setComputePipelineState(pipelines.sparseOutputAllPSO)
        enc.setBuffer(state.sparseAttnScoresBuf, offset: 0, index: 0)
        enc.setBuffer(kvStore.replicatedValuesBuffer, offset: 0, index: 1)
        enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 2)
        enc.setBytes(&countVal, length: 4, index: 3)
        enc.setBytes(&heads4, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 256 / 4, height: 4, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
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

    private func encodeWideRead(
        encoder: MTLComputeCommandEncoder,
        streamsOffset: Int,
        readHandles: NanoWideReadHandles,
        output: MTLBuffer,
        tokens: Int,
        eps: Float
    ) {
        var tokU = UInt32(tokens)
        var epsVal = eps
        encoder.setComputePipelineState(pipelines.wideReadNormF32PSO)
        encoder.setBuffer(state.wideStreamsBuf, offset: streamsOffset, index: 0)
        encoder.setBuffer(trunk.buffer, offset: readHandles.readLogit.offset, index: 1)
        encoder.setBuffer(trunk.buffer, offset: readHandles.normWeight.offset, index: 2)
        encoder.setBuffer(output, offset: 0, index: 3)
        encoder.setBytes(&tokU, length: 4, index: 4)
        encoder.setBytes(&epsVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    private func encodeWideWrite(
        encoder: MTLComputeCommandEncoder,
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
        encoder.setBuffer(state.wideStreamsBuf, offset: streamsOffset, index: 0)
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

    private func encodeClampedReLU2(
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
    private func allReduceInPlace(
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

    private static func copyFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let ptr = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: ptr, count: count))
    }
}
