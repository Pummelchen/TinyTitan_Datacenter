import Foundation
import Accelerate
import Metal
import os
import Core
import Package
import Packer
import MetalBackend
import Transport

public enum DistributedBackendError: Error, Equatable, Sendable {
    case unverifiedPackage
    case rankMismatch
    case missingPlacement(String)
    case invalidPlacement(String)
    case invalidShape(String)
    case invalidPosition(layer: Int, expected: Int, actual: Int)
    case invalidCacheSlot(Int)
    case unsupported(String)
    case commandBufferCreationFailed
    case gpuExecutionFailed(String)
    case anePartitionMissing(layer: Int, stage: String)
    /// A promoted `bf16` record was requested through an inline-Q8 tile reader.
    /// Failing here is deliberate: reading it as Q8 would decode silently wrong.
    case promotedRecordReadAsQ8(String)
}

public enum DistributedBackendResource: String, Codable, Sendable {
    case cpu
    case gpu
    case nvme
    case network
}

public struct DistributedBackendLedgerEntry: Equatable, Codable, Sendable {
    public let operation: String
    public let resource: DistributedBackendResource
    public let durationNanoseconds: UInt64

    public init(operation: String, resource: DistributedBackendResource, durationNanoseconds: UInt64) {
        self.operation = operation
        self.resource = resource
        self.durationNanoseconds = durationNanoseconds
    }
}

/// Opt-in (`TTDD_GPU_PROFILE=1`) command-buffer attribution. `wallNanoseconds`
/// is the host-observed commit-to-completion span; `gpuNanoseconds` is Metal's
/// own `gpuStartTime`/`gpuEndTime` span. The difference is host encoding plus
/// command-processor latency, which is invisible to the ordinary ledger.
public struct DistributedGPUProfileEntry: Equatable, Codable, Sendable {
    public var calls: Int
    public var wallNanoseconds: UInt64
    public var gpuNanoseconds: UInt64

    public init(calls: Int = 0, wallNanoseconds: UInt64 = 0, gpuNanoseconds: UInt64 = 0) {
        self.calls = calls
        self.wallNanoseconds = wallNanoseconds
        self.gpuNanoseconds = gpuNanoseconds
    }
}

public struct DistributedPLEConstants: Sendable {
    public let eosTokenID: Int
    public let ngramSize: Int
    public let offsets: [UInt64]
    public let vocabularySizes: [UInt64]
    public let layerMultipliers: [Int64]

    public init(
        eosTokenID: Int, ngramSize: Int, offsets: [UInt64], vocabularySizes: [UInt64],
        layerMultipliers: [Int64]
    ) {
        self.eosTokenID = eosTokenID
        self.ngramSize = ngramSize
        self.offsets = offsets
        self.vocabularySizes = vocabularySizes
        self.layerMultipliers = layerMultipliers
    }
}

struct DistributedBackendConfiguration: Sendable {
    let hiddenDim: Int
    let hcStreams: Int
    let hcLowRank: Int
    let gdnLocalKeyHeads: Int
    let gdnLocalValueHeads: Int
    let gdnKeyDim: Int
    let gdnValueDim: Int
    let qsaLocalQHeads: Int
    let qsaLocalKVHeads: Int
    let qsaHeadDim: Int
    let qsaRotaryDim: Int
    let indexerHeads: Int
    let indexerHeadDim: Int
    let indexerBudget: Int
    let indexerCompressRatio: Int
    let maxSeqLen: Int
    let pleHeads: Int
    let pleHeadDim: Int
    let pleConstants: DistributedPLEConstants

    static func qwen38(package: VerifiedNodePackage, maxSeqLen: Int = 32768) throws -> DistributedBackendConfiguration {
        let name = "metadata:ple_constants.json"
        guard let placement = package.manifest.placements.first(where: { $0.tensor.rawValue == name }),
            let url = package.resolvedPayloads[placement.payloadPath]
        else { throw DistributedBackendError.missingPlacement(name) }
        let pleData: Data = try {
            let verified = try PathContainment.resolveContainedFile(
                relativePath: placement.payloadPath, under: package.root
            )
            guard verified == url else {
                throw DistributedBackendError.invalidPlacement(placement.payloadPath.rawValue)
            }
            let fd = open(verified.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
            guard fd >= 0 else {
                throw DistributedBackendError.invalidPlacement("failed to open \(verified.path): errno \(errno)")
            }
            defer { close(fd) }
            let logicalLength = placement.shape.dimensions.first.map(Int.init)
            let count = min(logicalLength ?? Int(placement.payloadRange.length), Int(placement.payloadRange.length))
            var buf = Data(count: count)
            try buf.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var readSoFar = 0
                while readSoFar < count {
                    let n = pread(
                        fd, base.advanced(by: readSoFar), count - readSoFar, off_t(placement.payloadRange.offset) + off_t(readSoFar))
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw DistributedBackendError.invalidPlacement("pread failed on \(name): errno \(errno)")
                    }
                    if n == 0 {
                        throw DistributedBackendError.invalidPlacement("short read on \(name): EOF at \(readSoFar)/\(count)")
                    }
                    readSoFar += n
                }
            }
            return buf
        }()
        let document = try JSONDecoder().decode(DistributedPLEDocument.self, from: pleData)
        return DistributedBackendConfiguration(
            hiddenDim: 2560, hcStreams: 4, hcLowRank: 320,
            gdnLocalKeyHeads: 4, gdnLocalValueHeads: 12, gdnKeyDim: 128, gdnValueDim: 128,
            qsaLocalQHeads: 6, qsaLocalKVHeads: 1, qsaHeadDim: 256, qsaRotaryDim: 64,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4,
            maxSeqLen: maxSeqLen, pleHeads: 16, pleHeadDim: 160,
            pleConstants: DistributedPLEConstants(
                eosTokenID: document.eosTokenID, ngramSize: document.ngramSize,
                offsets: document.ngramHeadsOffsets, vocabularySizes: document.ngramHeadsVocabSizes,
                layerMultipliers: document.layerMultipliers
            )
        )
    }
}

private struct DistributedPLEDocument: Decodable {
    let eosTokenID: Int
    let ngramSize: Int
    let ngramHeadsOffsets: [UInt64]
    let ngramHeadsVocabSizes: [UInt64]
    let layerMultipliers: [Int64]

    enum CodingKeys: String, CodingKey {
        case eosTokenID = "eos_token_id"
        case ngramSize = "ngram_size"
        case ngramHeadsOffsets = "ngram_heads_offsets"
        case ngramHeadsVocabSizes = "ngram_heads_vocab_sizes"
        case layerMultipliers = "layer_multipliers"
    }
}

private struct DistributedWeightKey: Hashable {
    let name: String
    let offset: UInt64
    let length: UInt64
}

internal struct DistributedSharedWeights {
    let fusedGateUpScalar: MTLBuffer
    /// Promoted bf16 gate record; nil means the gate is the last Q8 row of
    /// `fusedGateUpScalar` and every consumer uses the inline-Q8 path.
    let gateBF16: MTLBuffer?
    let down: MTLBuffer
    let channels: Int
    let rowBytes: Int
}

/// Tracks the asynchronous wait/fallback phase of claimed prefetch slots.
/// The background waiter only waits and performs fallback reads; the main
/// thread applies the slot results (and propagates failures) in
/// `drainPendingClaimedIO()` before any GPU consumption.
private final class PendingClaimedIOBatch: @unchecked Sendable {
    struct Claim {
        let slot: Int
        let key: ExpertKey
    }

    let eventValue: UInt64
    let claims: [Claim]
    let group = DispatchGroup()
    private let lock = NSLock()
    private var firstError: Error?

    init(eventValue: UInt64, claims: [Claim]) {
        self.eventValue = eventValue
        self.claims = claims
    }

    func record(_ error: Error) {
        lock.lock()
        if firstError == nil { firstError = error }
        lock.unlock()
    }

    var error: Error? {
        lock.lock()
        let value = firstError
        lock.unlock()
        return value
    }
}

internal struct DecodeMLPAndRouterHandles {
    let attnInject: MTLBuffer
    let attnInjectIsBF16: Bool
    let mlpNorm: MTLBuffer
    let mlpDown: MTLBuffer
    let mlpUp: MTLBuffer
    let mlpInject: MTLBuffer
    let mlpInjectIsBF16: Bool
    let routerWeight: MTLBuffer
    let routerIsBF16: Bool
    let sharedWeights: DistributedSharedWeights
}

internal struct DecodeFinalHandles {
    let mixNorm: MTLBuffer
    let mixDown: MTLBuffer
    let mixUp: MTLBuffer
    let lmHead: MTLBuffer
}

internal struct PrefillLoadStats: Equatable, Sendable {
    var l2Hits = 0
    var poolHits = 0
    var diskReads = 0
    var diskBytes = 0
}

internal struct PrefillBatchScratchBuffers {
    let wide: MTLBuffer
    let attnNorm: MTLBuffer
    let blockOut: MTLBuffer
    let logits: MTLBuffer
    let mlpNorm: MTLBuffer
    let down: MTLBuffer
    let mixed: MTLBuffer
    let hcOut: MTLBuffer
    let routerOut: MTLBuffer
    let input: MTLBuffer
    let output: MTLBuffer
    let expertGate: MTLBuffer
    let expertUp: MTLBuffer
    let expertHidden: MTLBuffer
    let expertDown: MTLBuffer
    let scalar: MTLBuffer

    init(context: MetalContext, configuration: DistributedBackendConfiguration, batch: Int) throws {
        let wideCount = configuration.hcStreams * configuration.hiddenDim
        self.wide = try context.makeSharedBuffer(byteCount: batch * wideCount * 4, allowHeap: false)
        self.attnNorm = try context.makeSharedBuffer(byteCount: batch * wideCount * 4, allowHeap: false)
        self.blockOut = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4, allowHeap: false)
        self.logits = try context.makeSharedBuffer(byteCount: batch * configuration.hcStreams * 4, allowHeap: false)
        self.mlpNorm = try context.makeSharedBuffer(byteCount: batch * wideCount * 4, allowHeap: false)
        self.down = try context.makeSharedBuffer(byteCount: batch * configuration.hcLowRank * 4, allowHeap: false)
        self.mixed = try context.makeSharedBuffer(byteCount: batch * wideCount * 4, allowHeap: false)
        self.hcOut = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4, allowHeap: false)
        self.routerOut = try context.makeSharedBuffer(byteCount: batch * 512 * 4, allowHeap: false)
        self.input = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4, allowHeap: false)
        self.output = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4, allowHeap: false)
        self.expertGate = try context.makeSharedBuffer(byteCount: batch * 192 * 4, allowHeap: false)
        self.expertUp = try context.makeSharedBuffer(byteCount: batch * 192 * 4, allowHeap: false)
        self.expertHidden = try context.makeSharedBuffer(byteCount: batch * 192 * 4, allowHeap: false)
        self.expertDown = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4, allowHeap: false)
        self.scalar = try context.makeSharedBuffer(byteCount: batch * 4, allowHeap: false)
    }
}

public struct DistributedBackendExecution: Sendable {
    public let result: DistributedLayerResult
    public let ledger: [DistributedBackendLedgerEntry]

    public init(result: DistributedLayerResult, ledger: [DistributedBackendLedgerEntry]) {
        self.result = result
        self.ledger = ledger
    }
}

private final class LookaheadBackendBox: @unchecked Sendable {
    weak var backend: DistributedBackend?
}

public final class DistributedBackend: DistributedLayerBackend, DistributedRoutedActivationObserving {
    public let rank: Rank
    public private(set) var timingLedger: [DistributedBackendLedgerEntry] = []
    public var enableTimingLedger = true
    static let gpuProfilingEnabled =
        ProcessInfo.processInfo.environment["TTDD_GPU_PROFILE"] == "1"
    static let commandLabelsEnabled =
        ProcessInfo.processInfo.environment["TTDD_METAL_TRACE_LABELS"] == "1"
    /// Diagnostic only: split the fused QSA score/select/attention/out phase
    /// into separate command buffers so per-kernel GPU time can be attributed.
    static let splitGPUProfileEnabled =
        ProcessInfo.processInfo.environment["TTDD_GPU_PROFILE_SPLIT"] == "1"
    static let specRouterLookaheadEnabled =
        ProcessInfo.processInfo.environment["TTDD_SPEC_ROUTER"] != "0"
    static let specRouterStage1TopK =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_ROUTER_S1_TOPK"] ?? "0") ?? 0)
    static let specRouterTopK =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_ROUTER_TOPK"] ?? "10") ?? 10)
    static let specRouterScanTopK =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_SCAN_TOPK"] ?? "10") ?? 10)
    static let specRouterBoundaryNVMeMax =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_BOUNDARY_NVME_MAX"] ?? "0") ?? 0)
    static let asyncIOEventClaimedMax =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_ASYNC_CLAIMED_MAX"] ?? "0") ?? 0)
    public static let specResidualLookaheadAlpha: Float = {
        guard let raw = ProcessInfo.processInfo.environment["TTDD_SPEC_RESIDUAL_ALPHA"],
            let v = Float(raw), v.isFinite
        else { return 0.0 }
        return v
    }()
    public static let specLayer0PrefetchEnabled =
        ProcessInfo.processInfo.environment["TTDD_SPEC_LAYER0"] != "0"
    public static let specPostPLELayer1PrefetchEnabled =
        ProcessInfo.processInfo.environment["TTDD_SPEC_POST_PLE_L1"] != "0"
    public static let preCommitAttnRouterEnabled =
        ProcessInfo.processInfo.environment["TTDD_PRECOMMIT_ATTN_ROUTER"] == "1"
    public static let megaCBChunkSize: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_MEGACB_CHUNK"] ?? "0") ?? 0
        return raw <= 1 ? 0 : min(47, raw)
    }()
    public static let decodeLookaheadMode =
        ProcessInfo.processInfo.environment["TTDD_DECODE_LOOKAHEAD"] ?? "off"
    public static var decodeLookaheadGPUEnabled: Bool { decodeLookaheadMode == "gpu" }
    static let decodeLookaheadMaxReads =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_DECODE_LOOKAHEAD_MAX"] ?? "4") ?? 4)
    static let specRouterL2TopK: Int = {
        if let raw = ProcessInfo.processInfo.environment["TTDD_SPEC_ROUTER_L2_TOPK"] {
            return max(0, Int(raw) ?? 0)
        }
        return decodeLookaheadGPUEnabled ? 10 : 0
    }()
    static let overlapSharedEnabled =
        ProcessInfo.processInfo.environment["TTDD_OVERLAP_SHARED"] == "1"
    static let routerSharedFusedEnabled =
        ProcessInfo.processInfo.environment["TTDD_ROUTER_SHARED_FUSED"] != "0"
    static let zeroCopyPrefetchEnabled =
        ProcessInfo.processInfo.environment["TTDD_ZEROCOPY_PF"] != "0"
    static let fuseHitSpecEnabled =
        ProcessInfo.processInfo.environment["TTDD_FUSE_HIT_SPEC"] == "1"
    /// Encodes `spec.router.(L+1)` inside the hit-layer MoE command buffer right after a mid-CB
    /// `encodeRouterReadySignal`, so `moeAllReduce` begins immediately on `moePartialOut` readiness
    /// while `spec.router.(L+1)` executes with zero inter-CB idle gap and overlaps `moeAllReduce`!
    static let fuseHitSpecMidSignalEnabled =
        ProcessInfo.processInfo.environment["TTDD_HIT_SPEC_MID_SIGNAL"] == "1"
    static let fastClaimedPrefetchMax =
        max(0, Int(ProcessInfo.processInfo.environment["TTDD_FAST_CLAIMED_MAX"] ?? "0") ?? 0)
    static let fusePLEIntoGDN1Enabled =
        ProcessInfo.processInfo.environment["TTDD_FUSE_PLE"] == "1"
    static let cbSpecHarvestEnabled =
        ProcessInfo.processInfo.environment["TTDD_CB_SPEC_HARVEST"] != "0"
    static let specPrefetchMaxPerLayer =
        max(1, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_MAX_PER_LAYER"] ?? "6") ?? 6)
    static let specPrefetchMaxInFlight =
        max(1, Int(ProcessInfo.processInfo.environment["TTDD_SPEC_MAX_INFLIGHT"] ?? "10") ?? 10)
    public static let earlyMissPrefetchEnabled =
        ProcessInfo.processInfo.environment["TTDD_MISS_EARLY_PF"] != "0"
    public static let missWaveDispatchEnabled =
        ProcessInfo.processInfo.environment["TTDD_MISS_WAVE"] == "1"
    /// Rounds the QSA index-key row on the GPU inside the attention command buffer
    /// instead of copying it on the CPU after the wait.
    public static let useGPUQSAIKCopy =
        ProcessInfo.processInfo.environment["TTDD_QSA_IK_COPY_GPU"] == "1"
    public var earlyMissPrefetchOverride: Bool? = nil
    public var missWaveDispatchOverride: Bool? = nil
    @inline(__always)
    private var isEarlyMissPrefetchActive: Bool {
        earlyMissPrefetchOverride ?? Self.earlyMissPrefetchEnabled
    }
    @inline(__always)
    private var isMissWaveDispatchActive: Bool {
        missWaveDispatchOverride ?? Self.missWaveDispatchEnabled
    }
    private var earlyMissPrefetchLaunches: UInt64 = 0
    private var missWave1Dispatches: UInt64 = 0
    private var missWave1Slices: UInt64 = 0
    public var missSchedulerTelemetry: (earlyPrefetchLaunches: UInt64, wave1Dispatches: UInt64, wave1Slices: UInt64) {
        (earlyMissPrefetchLaunches, missWave1Dispatches, missWave1Slices)
    }
    private static let prefetchExtraSlots = 24
    private static let dualPoolPrefetchSlotsPerClass = 12
    private(set) var gpuProfileEntries: [String: DistributedGPUProfileEntry] = [:]

    public func gpuProfileSnapshot() -> [String: DistributedGPUProfileEntry]? {
        Self.gpuProfilingEnabled ? gpuProfileEntries : nil
    }

    /// Clears the aggregate ledger and profile so reported decode telemetry
    /// excludes prompt prefill. Prefill runs the same per-token backend path,
    /// so without this reset the "last layer" fields cover the whole run.
    public func resetTimingTelemetry() {
        timingLedger.removeAll(keepingCapacity: true)
        gpuProfileEntries.removeAll(keepingCapacity: true)
        prefetchPool.resetTelemetry()
        l2VictimCache?.resetTelemetry()
        aneSpecRouter?.resetTelemetry()
        context.resetSyncTelemetry()
        earlyMissPrefetchLaunches = 0
        missWave1Dispatches = 0
        missWave1Slices = 0
    }

    public var gpuSyncTelemetry: GPUSyncTelemetry {
        context.syncTelemetry
    }

    let context: MetalContext
    public var metalContext: MetalContext { context }
    let state: SessionState
    let configuration: DistributedBackendConfiguration
    let additionalState: DistributedBackendAdditionalState
    let scratchHCDown: MTLBuffer
    let scratchHCMixed: MTLBuffer
    let scratchHCOut: MTLBuffer
    let scratchHCLogits: MTLBuffer
    let scratchAttnInjectLogits: MTLBuffer
    let scratchMLPInjectLogits: MTLBuffer
    private let scratchSharedIn: MTLBuffer
    private let scratchSharedGate: MTLBuffer
    private let scratchSharedUp: MTLBuffer
    private let scratchSharedScalar: MTLBuffer
    internal let scratchSharedGateUpScalar: MTLBuffer
    internal let scratchSharedHidden: MTLBuffer
    internal let scratchSharedDown: MTLBuffer
    internal let scratchPerSlotMoEOut: MTLBuffer
    internal let scratchRouterOut: MTLBuffer
    internal let scratchMoEDescriptors: MTLBuffer
    private var ioEventCounter: UInt64 = 0
    private var pendingClaimedIOEventValue: UInt64 = 0
    private var pendingClaimedIOBatch: PendingClaimedIOBatch?
    private var embedFdCache: [URL: Int32] = [:]
    private static let embedCacheSlots = 1024
    private static let embedCacheEnabled =
        ProcessInfo.processInfo.environment["TTDD_EMBED_CACHE"] != "0"
    private static let syncCBHarvestEnabled =
        ProcessInfo.processInfo.environment["TTDD_SYNC_CB_HARVEST"] != "0"
    internal static let preAttnInjectEnabled =
        ProcessInfo.processInfo.environment["TTDD_PRE_ATTN_INJECT"] != "0"
    internal static let preMLPInjectEnabled =
        ProcessInfo.processInfo.environment["TTDD_PRE_MLP_INJECT"] != "0"
    private var embedCacheKeys: [Int] = Array(repeating: -1, count: 1024)
    private var embedCacheValues: [Float16] = []
    /// Reused across layers for the batched HC/router block. Allocating these
    /// per call cost ~2 ms of host time at every layer.
    static let maxBatchTokens = 64
    static let maximumVocabularySize = 248_320
    private static let specRouterOutSlots = 60
    internal static let megaIndirectGridsPerLayer = 8
    let scratchSpecMLPNorm: MTLBuffer
    let scratchSpecDown: MTLBuffer
    let scratchSpecMixed: MTLBuffer
    let scratchSpecHCOut: MTLBuffer
    let scratchSpecRouterOut: MTLBuffer
    let scratchSpecPartialEst: MTLBuffer
    let scratchMegaIndirectGrids: MTLBuffer
    let scratchMegaSlotCounts: MTLBuffer
    let scratchMegaRoutingWeights: MTLBuffer
    var prefillBatchScratchBuffers: PrefillBatchScratchBuffers?
    private let scratchLMHeadX: MTLBuffer
    private let scratchLMHeadY: MTLBuffer
    private let scratchLMHeadPairs: MTLBuffer
    private var scratchExpertBatchBuffers: PrefillExpertBatchBuffers?
    internal var gdnSnapshotRecurrent: [[MTLBuffer]] = []
    internal var gdnSnapshotConv: [[MTLBuffer]] = []
    internal var gdnSnapshotPositions: [[Int]] = []
    internal var cachedPrefixes: [PrefixCacheSnapshot] = []
    private let manifest: NodePackageManifest
    private let packageRoot: URL
    internal let resolvedPayloads: [PackagePath: URL]
    private let layout = SlicedExpertLayout()
    internal let cacheCapacity: Int
    public let dualPoolConfiguration: DualPoolCacheConfiguration?
    public var expertSlabByteCount: Int { expertSlab.length }
    internal let expertSlab: MTLBuffer
    private let slotByteStride: Int
    internal let narrowSlotByteStride: Int
    internal let wideSlotByteStride: Int
    internal let narrowPhysicalSlotCount: Int
    internal let wideRegionByteOffset: Int
    internal let expertQ3Store: ExpertQ3Store?
    private let expertLZMESHStore: ExpertLZMESHStore?
    private let expertLZMESHDecodeStore: ExpertLZMESHStore?
    private let lzmeshPrefillOnly: Bool
    internal var isPlanarQ4: Bool {
        expertLZMESHStore != nil || expertLZMESHDecodeStore != nil
    }
    /// Prefill-only LZMESH: compressed sidecar during prefill, uncompressed
    /// planar sidecar during decode, so decode never pays decompression.
    /// Per-request sampling. `greedy` is the qualified default: the reference
    /// gate and every benchmark run through `transport.globalArgmax`.
    internal private(set) var samplingConfiguration: SamplingConfiguration = .greedy
    /// Constraint-decoding state. Rank 0 owns the grammar source; all ranks
    /// receive the same per-token bitmask from rank 0 before sampling.
    public private(set) var distributedTokenMaskActive = false
    public var distributedTokenMaskSource: (any DistributedTokenMaskSource)?
    private var samplingDraw: UInt64 = 0
    /// Prompt + generated token counts, for the presence/frequency/repetition penalties.
    private var samplingSeenTokens: [Int: Int] = [:]
    /// Filled when `SamplingConfiguration.captureLogprobs` is set.
    public private(set) var lastTokenLogprob: Double?
    public private(set) var lastTopLogprobs: [(token: Int, logprob: Double)] = []
    private var penaltyScratch: [Float] = []

    /// Arm sampling for one request. Resets the per-token draw counter so a
    /// seeded request reproduces exactly, and seeds the penalty history with the
    /// prompt.
    public func beginSampling(
        _ configuration: SamplingConfiguration, history: [Int] = []
    ) {
        samplingConfiguration = configuration
        samplingDraw = 0
        samplingSeenTokens = [:]
        for token in history { samplingSeenTokens[token, default: 0] += 1 }
        lastTokenLogprob = nil
        lastTopLogprobs = []
    }

    /// Arm or clear constrained decoding for the next request. Rank 0 supplies
    /// the grammar source; worker ranks set `active` only and wait for rank 0's
    /// mask broadcast at each sampling step.
    public func beginTokenMasking(
        active: Bool, source: (any DistributedTokenMaskSource)? = nil
    ) {
        distributedTokenMaskActive = active
        distributedTokenMaskSource = active ? source : nil
    }

    /// Record the log probability of the chosen token and its alternatives.
    ///
    /// The denominator is `log Σ exp(logit)` over the full vocabulary, which is
    /// split across the four ranks, so it needs a max and a sum-exp reduction.
    private func captureLogprobs(
        logits: UnsafePointer<Float>, shardSize: Int, offset: Int,
        chosenLogit: Float, transport: any DistributedRunnerTransporting
    ) throws {
        guard samplingConfiguration.captureLogprobs else { return }
        var localMax = -Float.infinity
        for index in 0..<shardSize where logits[index] > localMax {
            localMax = logits[index]
        }
        guard localMax.isFinite else { return }
        var sum = 0.0
        for index in 0..<shardSize {
            sum += exp(Double(logits[index] - localMax))
        }
        let global = try transport.globalLogSumExp(
            localMax: localMax, localSumExp: Float(sum))
        let denominator = Double(global.max) + log(Double(global.sumExp))
        lastTokenLogprob = Double(chosenLogit) - denominator
        guard samplingConfiguration.topLogprobs > 0 else {
            lastTopLogprobs = []
            return
        }
        let k = min(max(samplingConfiguration.topLogprobs, 1), SamplingConfiguration.maxCandidates)
        let local = TokenSampler.localTopK(
            logits: logits, count: shardSize, idOffset: offset, k: k)
        let merged = try transport.globalTopK(local)
        lastTopLogprobs = TokenSampler.merge(merged, k: k).map {
            (token: Int($0.token), logprob: Double($0.logit) - denominator)
        }
    }

    func sampledDecision(
        logits: UnsafePointer<Float>, shardSize: Int, offset: Int,
        transport: any DistributedRunnerTransporting
    ) throws -> (logit: Float, token: Int) {
        let maskWords = try distributedTokenMaskWords(
            transport: transport, shardSize: shardSize)
        let local: [SamplingCandidate]
        if samplingConfiguration.appliesPenalties || maskWords != nil {
            // Penalise/mask a copy: the shard logits live in a shared Metal
            // buffer and only the constrained or already-seen tokens change.
            if penaltyScratch.count != shardSize {
                penaltyScratch = [Float](repeating: 0, count: shardSize)
            }
            try penaltyScratch.withUnsafeMutableBufferPointer { destination in
                guard let base = destination.baseAddress else { throw DistributedBackendError.invalidShape("empty penalty shard") }
                base.update(from: logits, count: shardSize)
            }
            if samplingConfiguration.appliesPenalties {
                for (token, occurrences) in samplingSeenTokens {
                    let index = token - offset
                    guard index >= 0, index < shardSize else { continue }
                    penaltyScratch[index] = TokenSampler.penalize(
                        penaltyScratch[index], seen: true,
                        configuration: samplingConfiguration,
                        occurrences: occurrences, token: token)
                }
                // A bias applies even to a token that has not appeared yet.
                for (token, bias) in samplingConfiguration.logitBias
                where samplingSeenTokens[token] == nil {
                    let index = token - offset
                    guard index >= 0, index < shardSize else { continue }
                    penaltyScratch[index] += bias
                }
            }
            if let maskWords {
                var token = offset
                for index in 0..<shardSize {
                    let wordIndex = token >> 5
                    let allowed =
                        wordIndex < maskWords.count
                        && (maskWords[wordIndex] & (UInt32(1) << UInt32(token & 31))) != 0
                    if !allowed { penaltyScratch[index] = -.infinity }
                    token += 1
                }
            }
            let candidates = try penaltyScratch.withUnsafeBufferPointer { buffer in
                guard let base = buffer.baseAddress else { throw DistributedBackendError.invalidShape("empty penalty shard") }
                return TokenSampler.localTopK(
                    logits: base, count: shardSize, idOffset: offset,
                    k: samplingConfiguration.effectiveLocalTopK)
            }
            // `globalTopK` requires a non-empty payload from every rank. A
            // shard with no permitted token contributes a `-inf` placeholder;
            // if no rank has an allowed token, `TokenSampler.pick` fails.
            local =
                candidates.isEmpty && maskWords != nil
                ? [SamplingCandidate(logit: -.infinity, token: UInt32(offset))]
                : candidates
        } else {
            local = TokenSampler.localTopK(
                logits: logits, count: shardSize, idOffset: offset,
                k: samplingConfiguration.effectiveLocalTopK)
        }
        let merged = try transport.globalTopK(local)
        let draw = samplingDraw
        samplingDraw &+= 1
        guard
            let choice = TokenSampler.pick(
                merged, configuration: samplingConfiguration, draw: draw)
        else {
            throw DistributedBackendError.invalidShape("empty sampling pool")
        }
        guard choice.logit.isFinite else {
            throw DistributedBackendError.invalidShape("non-finite sampled logit")
        }
        if distributedTokenMaskActive, rank.rawValue == 0,
            let source = distributedTokenMaskSource
        {
            source.acceptToken(Int(choice.token))
        }
        samplingSeenTokens[Int(choice.token), default: 0] += 1
        let chosen = (choice.logit, Int(choice.token))
        if samplingConfiguration.captureLogprobs {
            if (samplingConfiguration.appliesPenalties || maskWords != nil),
                !penaltyScratch.isEmpty
            {
                try penaltyScratch.withUnsafeBufferPointer { buffer in
                    guard let base = buffer.baseAddress else { throw DistributedBackendError.invalidShape("empty penalty shard") }
                    try captureLogprobs(
                        logits: base, shardSize: shardSize, offset: offset,
                        chosenLogit: choice.logit, transport: transport)
                }
            } else {
                try captureLogprobs(
                    logits: logits, shardSize: shardSize, offset: offset,
                    chosenLogit: choice.logit, transport: transport)
            }
        }
        return chosen
    }

    /// Rank 0 computes the next grammar bitmask and broadcasts it; every rank
    /// applies the same mask to its local shard. All-zero means the grammar
    /// accepted no continuation, and that failure is collective.
    private func distributedTokenMaskWords(
        transport: any DistributedRunnerTransporting, shardSize: Int
    ) throws -> [UInt32]? {
        guard distributedTokenMaskActive else { return nil }
        guard shardSize > 0 else {
            throw DistributedBackendError.invalidShape("invalid vocabulary shardSize \(shardSize)")
        }
        guard let rootRank = Rank(rawValue: 0) else {
            throw DistributedBackendError.invalidShape("missing root rank")
        }
        let vocabularySize = shardSize * 4
        let wordCount = (vocabularySize + 31) / 32
        // Add 1 status word (`1.0` = valid mask geometry, `0.0` = mismatched mask count) so all 4 ranks fail closed in lockstep.
        var payload = [Float](repeating: 0, count: wordCount + 1)
        if rank == rootRank, let source = distributedTokenMaskSource {
            let words = source.nextTokenMask()
            if words.count == wordCount {
                for index in 0..<wordCount {
                    payload[index] = Float(bitPattern: words[index])
                }
                payload[wordCount] = 1.0
            }
        }
        try transport.broadcastFP32(&payload, root: rootRank)
        guard payload[wordCount] == 1.0 else {
            throw DistributedBackendError.invalidShape("distributed token mask word count mismatch (expected \(wordCount))")
        }
        return payload.prefix(wordCount).map { $0.bitPattern }
    }

    internal var activeLZMESHStore: ExpertLZMESHStore? {
        if lzmeshPrefillOnly, !anePrefillActive {
            return expertLZMESHDecodeStore
        }
        return expertLZMESHStore
    }
    internal var expertTileBytes: Int { expertQ3Store != nil ? 28 : 36 }
    internal var expertGateUpNibbleTileBytes: Int {
        expertQ3Store != nil ? 28 : ((expertLZMESHStore != nil || expertLZMESHDecodeStore != nil) ? 32 : 36)
    }
    internal var expertBits: Int { expertQ3Store != nil ? 3 : 4 }
    internal let prefetchPool: PrefetchStagingPool
    private let prefetchLaunchQueue = DispatchQueue(label: "ttdd.spec.prefetch.launch", qos: .userInteractive)
    internal let aneSpecRouter: ANESpeculativeRouterEngine?
    private let anePrefillBatchRouter: ANEPrefillBatchRouterEngine?
    private let anePrefillSplitRouter: ANEPrefillSplitRouterEngine?
    private let anePrefillBandwidthSampler: MemoryBandwidthSampler?
    private let anePrefillBandwidthCapGBs: Double
    internal let routedExpertsReader: NVMeSliceReader?
    private var readers: [PackagePath: NVMeSliceReader] = [:]
    private var buffers: [DistributedWeightKey: MTLBuffer] = [:]
    private var cachedLMHeadBuffer: MTLBuffer?
    private var cachedHCInjectWeights: [String: [Float]] = [:]
    private var shardData: [DistributedWeightKey: [UInt8]] = [:]
    private var sharedWeights: [Int: DistributedSharedWeights] = [:]
    private var decodeMLPHandles: [DecodeMLPAndRouterHandles?] = Array(repeating: nil, count: 48)
    private var decodeFinalHandles: DecodeFinalHandles?
    private var specCandidateIDs: [Int] = []
    private var expertLoadBackups: [Int: [UInt8]] = [:]
    private var expertKeyBackups: [Int: ExpertKey?] = [:]
    internal var expertSlotKeys: [ExpertKey?]
    internal var logicalToPhysicalSlot: [Int]
    internal let l2VictimCache: POSIXExpertVictimCache?
    internal var activeExpertLayer: Int?
    internal var prefillLoadStatsEnabled = false
    internal private(set) var prefillLoadStats = PrefillLoadStats()
    internal var lookaheadStager: LookaheadStager?
    private let decodeLookaheadCounterLock = NSLock()
    private var decodeLookaheadProbes: UInt64 = 0
    private var decodeLookaheadHarvests: UInt64 = 0
    private var decodeLookaheadSubmitted: UInt64 = 0

    private let specCBLock = NSLock()
    private var inFlightSpecCBs: [MTLCommandBuffer] = []

    internal func trackInFlightSpecCommandBuffer(_ cb: MTLCommandBuffer) {
        specCBLock.lock()
        inFlightSpecCBs.removeAll { $0.status == .completed || $0.status == .error }
        inFlightSpecCBs.append(cb)
        specCBLock.unlock()
    }

    internal func drainInFlightSpecCommandBuffers() {
        specCBLock.lock()
        let active = inFlightSpecCBs
        inFlightSpecCBs.removeAll(keepingCapacity: true)
        specCBLock.unlock()
        for cb in active where cb.status != .notEnqueued {
            cb.waitUntilCompleted()
        }
    }

    internal func resetPrefillLoadStats() {
        prefillLoadStats = PrefillLoadStats()
    }

    @inline(__always)
    internal func physicalSlabOffset(_ phys: Int) -> Int {
        if phys < narrowPhysicalSlotCount {
            return phys * narrowSlotByteStride
        } else {
            return wideRegionByteOffset + (phys - narrowPhysicalSlotCount) * wideSlotByteStride
        }
    }

    @inline(__always)
    internal func slabOffset(forLogicalSlot slot: Int) -> Int {
        physicalSlabOffset(logicalToPhysicalSlot[slot])
    }

    @inline(__always)
    internal func slotCapacityBytes(forLogicalSlot slot: Int) -> Int {
        let phys = logicalToPhysicalSlot[slot]
        return phys < narrowPhysicalSlotCount ? narrowSlotByteStride : wideSlotByteStride
    }

    @inline(__always)
    internal func evictedL1Metadata(forSlot slot: Int, replacingWith newKey: ExpertKey) -> (key: ExpertKey, byteCount: Int)? {
        guard l2VictimCache != nil, let oldKey = expertSlotKeys[slot], oldKey != newKey else {
            return nil
        }
        let isWide = SlicedExpertLayout.isWideRoutedSlice(layer: oldKey.layer, expert: oldKey.expert, rank: rank)
        let bytes = isWide ? Int(SlicedExpertLayout.aligned192ChannelBytes) : Int(SlicedExpertLayout.aligned128ChannelBytes)
        return (oldKey, bytes)
    }

    @inline(__always)
    internal func saveEvictedPhysicalSlotToL2(slot: Int, physicalSlot: Int) {
        guard let l2 = l2VictimCache, let oldKey = expertSlotKeys[slot] else { return }
        let isWide = SlicedExpertLayout.isWideRoutedSlice(layer: oldKey.layer, expert: oldKey.expert, rank: rank)
        let bytes = isWide ? Int(SlicedExpertLayout.aligned192ChannelBytes) : Int(SlicedExpertLayout.aligned128ChannelBytes)
        let cap = physicalSlot < narrowPhysicalSlotCount ? narrowSlotByteStride : wideSlotByteStride
        guard bytes <= cap else { return }
        let src = expertSlab.contents().advanced(by: physicalSlabOffset(physicalSlot))
        l2.insert(key: oldKey, source: UnsafeRawPointer(src), byteCount: bytes)
    }

    public var l2CacheTelemetry: (hits: UInt64, misses: UInt64, inserts: UInt64) {
        guard let l2 = l2VictimCache else { return (0, 0, 0) }
        return (l2.hits, l2.misses, l2.inserts)
    }

    private static func makeInitialLogicalToPhysicalSlots(
        cacheCapacity: Int,
        dualPool: DualPoolCacheConfiguration?,
        narrowPhysicalSlotCount: Int
    ) -> [Int] {
        guard let dp = dualPool else {
            return Array(0..<cacheCapacity)
        }
        var mapping = [Int](repeating: 0, count: dp.totalCapacity)
        for s in 0..<dp.narrowCapacity {
            mapping[s] = s
        }
        for w in 0..<dp.wideCapacity {
            mapping[dp.narrowCapacity + w] = narrowPhysicalSlotCount + w
        }
        return mapping
    }
    public var enableExpertRollbackBackups: Bool = true
    public var enableQSAObservation: Bool = true
    /// Verified ANE prefill partitions. Nil means the GPU path; when a
    /// registry is installed, missing required partitions fail closed.
    public var anePrefillRegistry: ANEPrefillRegistry?

    public var aneHybridPartial: Bool {
        ProcessInfo.processInfo.environment["TTDD_ANE_HYBRID_PARTIAL"] == "1"
    }

    public var aneHybridCompactHC: Bool {
        ProcessInfo.processInfo.environment["TTDD_ANE_HYBRID_COMPACT_HC"] == "1"
    }

    /// Whether the attention HC-up stage should use the full-M5 registry for
    /// this layer. In hybrid mode, a missing partition (for example a
    /// shared-expert-only registry) keeps the compact/GPU path instead of
    /// failing the entire model.
    public func aneAttentionHCUpAvailable(layer: Int) -> Bool {
        guard anePrefillActive, anePrefillRegistry != nil else { return false }
        if aneHybridPartial {
            return anePrefillRegistry?.partition(layer: layer, stage: .hcAttnUp) != nil
        }
        return true
    }
    public var anePrefillActive = false
    public var aneSharePrefillWarm = false

    /// The experimental token-share path can avoid its cold first request by
    /// running that request on the GPU path while the engine/page caches are
    /// still cold. Production full-M5 registries are excluded so placement
    /// remains fail-closed on the first request.
    public var aneShareColdStartEnabled: Bool {
        guard anePrefillRegistry == nil, canUseFusedTokenPipeline else {
            return false
        }
        if ProcessInfo.processInfo.environment["TTDD_ANE_COLD_GPU_FIRST"] == "0" {
            return false
        }
        let raw = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_SHARE"] ?? ""
        guard let share = Int(raw), (1..<100).contains(share) else {
            return false
        }
        return true
    }

    /// Keeps ANE batch offload within the configured share of UMA bandwidth.
    /// Returns true when no budget is configured or the sampler is unavailable.
    private func anePrefillBatchBandwidthBudgetAllows() -> Bool {
        guard anePrefillBandwidthCapGBs > 0, let sampler = anePrefillBandwidthSampler else {
            return true
        }
        let usage = sampler.sampleGBs()
        if usage < 0 {
            return true
        }
        return usage <= anePrefillBandwidthCapGBs
    }

    /// Fail-closed ANE partition lookup for the batched prefill path.
    /// Returns nil when no registry is installed or the stage is on the
    /// Metal-only list; a missing partition for a required stage is a hard
    /// error, not a silent GPU fallback.
    public func anePartition(
        layer: Int, stage: ANEPrefillStage, chunkWidth: Int
    ) throws -> ANEPrefillPartition? {
        guard let registry = anePrefillRegistry else { return nil }
        if ANEPrefillLoadConfig.metalExemptStages.contains(stage) { return nil }
        guard let partition = registry.partition(layer: layer, stage: stage),
            partition.descriptor.batchSize >= chunkWidth
        else {
            throw DistributedBackendError.anePartitionMissing(layer: layer, stage: stage.rawValue)
        }
        return partition
    }

    func aneProjectBatch(
        layer: Int, stage: ANEPrefillStage, inputs: [[Float]]
    ) throws -> [[Float16]] {
        guard let partition = try anePartition(layer: layer, stage: stage, chunkWidth: 1) else {
            throw DistributedBackendError.anePartitionMissing(layer: layer, stage: stage.rawValue)
        }
        let capacity = max(1, partition.descriptor.batchSize)
        var result: [[Float16]] = []
        result.reserveCapacity(inputs.count)
        var start = 0
        while start < inputs.count {
            let end = min(inputs.count, start + capacity)
            let projected = inputs[start..<end].map { row -> [Float16] in
                let values = row.map(Float16.init)
                return partition.descriptor.inputCols == 2 * values.count ? values + values : values
            }
            result.append(contentsOf: try partition.project(projected))
            start = end
        }
        return result
    }

    func aneHCUpBatch(
        layer: Int, stage: ANEPrefillStage, inputs: [[Float]]
    ) throws -> [[Float16]] {
        guard let partition = try anePartition(layer: layer, stage: stage, chunkWidth: 1) else {
            throw DistributedBackendError.anePartitionMissing(layer: layer, stage: stage.rawValue)
        }
        let columns = partition.descriptor.inputCols
        let modelColumns = columns / 2
        let capacity = max(1, partition.descriptor.batchSize)
        var result: [[Float16]] = []
        result.reserveCapacity(inputs.count)
        var start = 0
        while start < inputs.count {
            let end = min(inputs.count, start + capacity)
            let padded = inputs[start..<end].map { row -> [Float16] in
                var half = row.map(Float16.init)
                half += [Float16](repeating: 0, count: modelColumns - row.count)
                return half + half
            }
            result.append(contentsOf: try partition.project(padded))
            start = end
        }
        return result
    }

    private let placementsByTensor: [String: [TensorPlacement]]
    internal let routedPlacements: [TensorPlacement?]
    private let lmHeadBlocks: [TensorPlacement]

    func manifestPlacements(named name: String) -> [TensorPlacement] {
        placementsByTensor[name] ?? []
    }

    public convenience init(
        package: VerifiedNodePackage,
        cacheCapacity: Int = 2880,
        dualPool: DualPoolCacheConfiguration? = nil,
        maxSeqLen: Int = 32768
    ) throws {
        guard package.manifest.verificationState == .verified else {
            throw DistributedBackendError.unverifiedPackage
        }
        let configuration = try DistributedBackendConfiguration.qwen38(package: package, maxSeqLen: maxSeqLen)
        let context = try MetalContext()
        if MetalContext.immutableWeightHeapMegaBytes > 0 && configuration.hiddenDim >= 2048 {
            context.configureImmutableWeightHeap(byteCount: MetalContext.immutableWeightHeapMegaBytes * 1024 * 1024)
        }
        if MetalContext.sharedHeapMegaBytes > 0 && configuration.hiddenDim >= 2048 {
            context.configureSharedHeap(byteCount: MetalContext.sharedHeapMegaBytes * 1024 * 1024)
        }
        let state = try SessionState(
            context: context,
            config: SessionState.Config(
                hiddenDim: configuration.hiddenDim, hcStreams: configuration.hcStreams,
                gdnLocalHeads: configuration.gdnLocalValueHeads,
                gdnKeyDim: configuration.gdnKeyDim, gdnValueDim: configuration.gdnValueDim,
                gdnLocalConvChannels: configuration.gdnLocalKeyHeads * configuration.gdnKeyDim * 2
                    + configuration.gdnLocalValueHeads * configuration.gdnValueDim,
                qsaLocalQHeads: configuration.qsaLocalQHeads,
                qsaLocalKVHeads: configuration.qsaLocalKVHeads,
                qsaHeadDim: configuration.qsaHeadDim, maxSeqLen: configuration.maxSeqLen
            ))
        try self.init(
            context: context, state: state, manifest: package.manifest,
            packageRoot: package.root, resolvedPayloads: package.resolvedPayloads,
            configuration: configuration, cacheCapacity: cacheCapacity, dualPool: dualPool
        )
    }

    init(
        context: MetalContext, state: SessionState, manifest: NodePackageManifest,
        packageRoot: URL, resolvedPayloads: [PackagePath: URL],
        configuration: DistributedBackendConfiguration, cacheCapacity: Int,
        dualPool: DualPoolCacheConfiguration? = nil
    ) throws {
        guard cacheCapacity > 0 else { throw DistributedBackendError.invalidShape("cache capacity") }
        self.context = context
        self.state = state
        self.manifest = manifest
        var denseIndexed: [String: [TensorPlacement]] = [:]
        var routedGrid = [TensorPlacement?](repeating: nil, count: 48 * 512)
        var routedCollisions = Set<Int>()
        let localRank = manifest.rank
        for p in manifest.placements {
            let raw = p.tensor.rawValue
            if raw.hasPrefix("routed.layer.") {
                let parts = raw.split(separator: ".")
                if parts.count == 5, parts[3] == "expert",
                    let l = Int(parts[2]), l >= 0, l < 48,
                    let e = Int(parts[4]), e >= 0, e < 512,
                    p.logicalDimension == 0,
                    p.physicalRanks.contains(localRank)
                {
                    let idx = l * 512 + e
                    if routedGrid[idx] != nil {
                        routedCollisions.insert(idx)
                    } else {
                        routedGrid[idx] = p
                    }
                }
            } else {
                denseIndexed[raw, default: []].append(p)
            }
        }
        for idx in routedCollisions { routedGrid[idx] = nil }
        self.placementsByTensor = denseIndexed
        self.routedPlacements = routedGrid
        self.lmHeadBlocks = (denseIndexed["lm_head.weight"] ?? [])
            .compactMap { placement in placement.logicalRange.map { ($0.offset, placement) } }
            .sorted { $0.0 < $1.0 }
            .map { $0.1 }
        self.rank = manifest.rank
        self.packageRoot = packageRoot
        self.resolvedPayloads = resolvedPayloads
        self.configuration = configuration
        self.cacheCapacity = cacheCapacity
        self.expertSlotKeys = Array(repeating: nil, count: cacheCapacity)
        self.additionalState = try DistributedBackendAdditionalState(context: context, configuration: configuration)
        let wide = configuration.hcStreams * configuration.hiddenDim
        self.scratchHCDown = try context.makeSharedBuffer(byteCount: configuration.hcLowRank * 4)
        self.scratchHCMixed = try context.makeSharedBuffer(byteCount: wide * 4)
        self.scratchHCOut = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchHCLogits = try context.makeSharedBuffer(byteCount: configuration.hcStreams * 4)
        self.scratchAttnInjectLogits = try context.makeSharedBuffer(byteCount: configuration.hcStreams * 4)
        self.scratchMLPInjectLogits = try context.makeSharedBuffer(byteCount: configuration.hcStreams * 4)
        self.scratchSharedIn = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchSharedGate = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedUp = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedScalar = try context.makeSharedBuffer(byteCount: 16)
        self.scratchSharedGateUpScalar = try context.makeSharedBuffer(byteCount: (2 * 2048 + 16) * 4)
        self.scratchSharedHidden = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedDown = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchPerSlotMoEOut = try context.makeSharedBuffer(byteCount: 10 * configuration.hiddenDim * 4)
        self.scratchRouterOut = try context.makeSharedBuffer(byteCount: 512 * 4)
        self.scratchMoEDescriptors = try context.makeSharedBuffer(byteCount: 48 * 20 * MemoryLayout<FusedSliceDescriptor>.stride)
        self.scratchSpecMLPNorm = try context.makeSharedBuffer(byteCount: wide * 4)
        self.scratchSpecDown = try context.makeSharedBuffer(byteCount: configuration.hcLowRank * 4)
        self.scratchSpecMixed = try context.makeSharedBuffer(byteCount: wide * 4)
        self.scratchSpecHCOut = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchSpecRouterOut = try context.makeSharedBuffer(byteCount: Self.specRouterOutSlots * 512 * 4)
        self.scratchSpecPartialEst = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchMegaIndirectGrids = try context.makeSharedBuffer(byteCount: 48 * Self.megaIndirectGridsPerLayer * 12)
        self.scratchMegaSlotCounts = try context.makeSharedBuffer(byteCount: 48 * 4 * 4)
        self.scratchMegaRoutingWeights = try context.makeSharedBuffer(byteCount: 48 * 12 * 4)
        self.prefillBatchScratchBuffers = nil
        self.scratchLMHeadX = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchLMHeadY = try context.makeSharedBuffer(byteCount: (Self.maximumVocabularySize / 4) * 4)
        self.scratchLMHeadPairs = try context.makeSharedBuffer(byteCount: 8)
        self.scratchExpertBatchBuffers = nil
        let q3Enabled = ProcessInfo.processInfo.environment["TTDD_EXPERT_Q3"] == "1"
        let q3Store = q3Enabled ? ExpertQ3Store(packageRoot: packageRoot, metalDevice: context.device) : nil
        self.expertQ3Store = q3Store
        let selection = LZMESHSelection.resolve(packageRoot: packageRoot, rank: manifest.rank)
        var lzStore: ExpertLZMESHStore?
        var lzDecodeStore: ExpertLZMESHStore?
        var prefillOnly = false
        if selection.enabled, q3Store == nil {
            lzStore = ExpertLZMESHStore(
                packageRoot: packageRoot, expectedRank: manifest.rank,
                rootOverride: selection.compressedRoot)
            if selection.prefillOnly {
                lzDecodeStore = ExpertLZMESHStore(
                    packageRoot: packageRoot, expectedRank: manifest.rank,
                    rootOverride: selection.rawRoot, label: "lzmesh-raw")
            }
            let satisfied = lzStore != nil && (!selection.prefillOnly || lzDecodeStore != nil)
            if satisfied {
                prefillOnly = selection.prefillOnly
            } else if selection.explicitlyRequested {
                throw DistributedBackendError.invalidShape(
                    "LZMESH sidecar not found at \(selection.compressedRoot.path)"
                        + (selection.prefillOnly ? " / \(selection.rawRoot.path)" : ""))
            } else {
                lzStore = nil
                lzDecodeStore = nil
                FileHandle.standardError.write(
                    Data(
                        ("[lzmesh rank=\(manifest.rank.rawValue)] default sidecar absent at "
                            + "\(selection.compressedRoot.path); using the package expert store\n")
                            .utf8))
            }
        }
        self.expertLZMESHStore = lzStore
        self.expertLZMESHDecodeStore = lzDecodeStore
        self.lzmeshPrefillOnly = prefillOnly
        let tileB = q3Store != nil ? 28 : 36
        let maximumChannels = 192
        let rawMaximum =
            maximumChannels * 2 * (configuration.hiddenDim / 64) * tileB
            + configuration.hiddenDim * (maximumChannels / 64) * tileB
        let uniformStride = q3Store?.slotByteStride ?? ((rawMaximum + 16_383) / 16_384 * 16_384)
        let useZeroCopySlab = Self.zeroCopyPrefetchEnabled && q3Store == nil
        let effectiveDualPool = (q3Store == nil) ? dualPool : nil
        if let dp = effectiveDualPool {
            guard cacheCapacity == dp.totalCapacity else {
                throw DistributedBackendError.invalidShape("dualPool cacheCapacity")
            }
            let rawNarrow =
                128 * 2 * (configuration.hiddenDim / 64) * tileB
                + configuration.hiddenDim * (128 / 64) * tileB
            let narrowStride = (rawNarrow + 16_383) / 16_384 * 16_384
            let wideStride = uniformStride
            let pfPerClass = useZeroCopySlab ? Self.dualPoolPrefetchSlotsPerClass : 0
            let narrowPhysTotal = dp.narrowCapacity + pfPerClass
            let wideOffset = narrowPhysTotal * narrowStride
            let totalBytes = wideOffset + (dp.wideCapacity + pfPerClass) * wideStride
            self.dualPoolConfiguration = dp
            self.slotByteStride = wideStride
            self.narrowSlotByteStride = narrowStride
            self.wideSlotByteStride = wideStride
            self.narrowPhysicalSlotCount = narrowPhysTotal
            self.wideRegionByteOffset = wideOffset
            self.logicalToPhysicalSlot = Self.makeInitialLogicalToPhysicalSlots(
                cacheCapacity: cacheCapacity, dualPool: dp, narrowPhysicalSlotCount: narrowPhysTotal
            )
            let slab = try context.makeSharedBuffer(byteCount: totalBytes, allowHeap: false)
            self.expertSlab = slab
            if useZeroCopySlab {
                self.prefetchPool = PrefetchStagingPool(
                    narrowSlots: Self.dualPoolPrefetchSlotsPerClass,
                    wideSlots: Self.dualPoolPrefetchSlotsPerClass,
                    narrowByteStride: narrowStride,
                    wideByteStride: wideStride,
                    externalSlabBase: slab.contents(),
                    narrowPhysicalSlotCount: narrowPhysTotal,
                    wideRegionByteOffset: wideOffset,
                    initialNarrowPhysicalSlots: Array(dp.narrowCapacity..<narrowPhysTotal),
                    initialWidePhysicalSlots: Array((narrowPhysTotal + dp.wideCapacity)..<(narrowPhysTotal + dp.wideCapacity + pfPerClass))
                )
            } else {
                self.prefetchPool = PrefetchStagingPool(
                    narrowSlots: Self.dualPoolPrefetchSlotsPerClass,
                    wideSlots: Self.dualPoolPrefetchSlotsPerClass,
                    narrowByteStride: narrowStride,
                    wideByteStride: wideStride
                )
            }
            let l2TotalSlots = max(0, Int(ProcessInfo.processInfo.environment["TTDD_L2_MMAP_SLOTS"] ?? "760") ?? 760)
            if l2TotalSlots >= 2 {
                let l2Narrow = l2TotalSlots / 2
                let l2Wide = l2TotalSlots - l2Narrow
                let l2Slack = (ProcessInfo.processInfo.environment["TTDD_SYNC_DUAL_LRU"] == "1" && min(l2Narrow, l2Wide) > 48) ? 24 : 0
                let l2UnifiedLimit = l2Slack > 0 ? (l2TotalSlots - l2Slack * 2) : nil
                let l2 = POSIXExpertVictimCache(
                    narrowCapacity: l2Narrow,
                    wideCapacity: l2Wide,
                    narrowByteStride: narrowStride,
                    wideByteStride: wideStride,
                    unifiedLogicalLimit: l2UnifiedLimit
                )
                self.l2VictimCache = l2
                self.prefetchPool.victimCache = l2
            } else {
                self.l2VictimCache = nil
            }
        } else {
            self.dualPoolConfiguration = nil
            self.slotByteStride = uniformStride
            self.narrowSlotByteStride = uniformStride
            self.wideSlotByteStride = uniformStride
            self.narrowPhysicalSlotCount = Int.max
            self.wideRegionByteOffset = 0
            self.logicalToPhysicalSlot = Array(0..<cacheCapacity)
            let totalSlabSlots = cacheCapacity + (useZeroCopySlab ? Self.prefetchExtraSlots : 0)
            let slab = try context.makeSharedBuffer(byteCount: totalSlabSlots * uniformStride, allowHeap: false)
            self.expertSlab = slab
            if useZeroCopySlab {
                self.prefetchPool = PrefetchStagingPool(
                    maxSlots: Self.prefetchExtraSlots,
                    slotByteStride: uniformStride,
                    externalSlabBase: slab.contents(),
                    initialPhysicalSlots: Array(cacheCapacity..<(cacheCapacity + Self.prefetchExtraSlots))
                )
            } else {
                self.prefetchPool = PrefetchStagingPool(maxSlots: Self.prefetchExtraSlots, slotByteStride: uniformStride)
            }
            self.l2VictimCache = nil
        }
        if let lzStore {
            self.routedExpertsReader = lzStore.reader
        } else if let firstRouted = routedGrid.first(where: { $0 != nil }).flatMap({ $0 }),
            let url = resolvedPayloads[firstRouted.payloadPath],
            let rdr = try? NVMeSliceReader(fileURL: url, useNoCache: true, metalDevice: nil)
        {
            self.routedExpertsReader = rdr
            self.readers[firstRouted.payloadPath] = rdr
        } else {
            self.routedExpertsReader = nil
        }
        self.aneSpecRouter = try ANESpeculativeRouterEngine.loadIfAvailable(packageRoot: packageRoot, rank: rank)
        let aneEngine = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_ENGINE"] ?? "split"
        if ANEPrefillBatchRouterEngine.isEnabled && !ANEPrefillBatchRouterEngine.strictExactMetalParity
            && aneEngine != "fused"
        {
            self.anePrefillBatchRouter = nil
            self.anePrefillSplitRouter = try ANEPrefillSplitRouterEngine.loadIfAvailable(
                packageRoot: packageRoot, rank: rank
            )
        } else {
            self.anePrefillBatchRouter = try ANEPrefillBatchRouterEngine.loadIfAvailable(
                packageRoot: packageRoot, rank: rank
            )
            self.anePrefillSplitRouter = nil
        }
        let bandwidthCapRaw = ProcessInfo.processInfo.environment["TTDD_ANE_PREFILL_BW_CAP_GBS"] ?? "90"
        let bandwidthCap = Double(bandwidthCapRaw) ?? 90
        self.anePrefillBandwidthCapGBs = max(0, bandwidthCap)
        self.anePrefillBandwidthSampler =
            ((self.anePrefillBatchRouter != nil || self.anePrefillSplitRouter != nil) && bandwidthCap > 0)
            ? MemoryBandwidthSampler() : nil
        let lookaheadEnabled =
            ProcessInfo.processInfo.environment["TTDD_PREFILL_ORACLE"] != nil
            || ProcessInfo.processInfo.environment["TTDD_PREFILL_LOOKAHEAD"] != nil
            || ProcessInfo.processInfo.environment["TTDD_DECODE_ORACLE_L2"] != nil
            || ProcessInfo.processInfo.environment["TTDD_DECODE_LOOKAHEAD"] != nil
        if lookaheadEnabled, let l2 = self.l2VictimCache {
            let workers = max(1, Int(ProcessInfo.processInfo.environment["TTDD_LOOKAHEAD_WORKERS"] ?? "2") ?? 2)
            let maxQueued = max(1, Int(ProcessInfo.processInfo.environment["TTDD_LOOKAHEAD_MAX_QUEUED"] ?? "512") ?? 512)
            let maxInflight = max(1, Int(ProcessInfo.processInfo.environment["TTDD_LOOKAHEAD_MAX_INFLIGHT"] ?? "4") ?? 4)
            let box = LookaheadBackendBox()
            box.backend = self
            self.lookaheadStager = LookaheadStager(
                l2: l2,
                readerFor: { [box] key in box.backend?.makeLookaheadReadPlan(for: key) },
                isResident: { [box] key in box.backend?.isLookaheadResident(key) ?? false },
                workers: workers,
                maxQueued: maxQueued,
                maxInflight: maxInflight
            )
        }
    }

    deinit {
        lookaheadStager?.shutdownAndDrain()
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        _ = try? drainPendingClaimedIO()
        prefetchLaunchQueue.sync {}
        prefetchPool.closeAndDrain()
        discardPendingPrecommittedCommandBuffers()
        for reader in readers.values { reader.close() }
        expertLZMESHStore?.reader.close()
        expertLZMESHDecodeStore?.reader.close()
        for fd in embedFdCache.values { Darwin.close(fd) }
        gdnSnapshotRecurrent.removeAll()
        gdnSnapshotConv.removeAll()
    }

    public func hcRead(
        layer: Int, phase: DistributedHCPhase, residual: [Float16]
    ) throws -> DistributedHCRead {
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard residual.count == wide else { throw DistributedBackendError.invalidShape("HC residual") }
        let prefix = try hcPrefix(layer: layer, phase: phase)
        return try hcRead(prefix: prefix, residual: residual)
    }

    private func hcRead(prefix: String, residual: [Float16]) throws -> DistributedHCRead {
        let wide = configuration.hcStreams * configuration.hiddenDim
        let norm = try bf16Buffer(named: prefix + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let downWeight = try q8WeightBuffer(
            named: prefix + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let upWeight = try q8WeightBuffer(
            named: prefix + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let wideDst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide { wideDst[i] = Float(residual[i]) }
        try gpu("hc.read_fused") { command in
            try MetalOps.encodeHCGroupedRMSNorm(
                context: context, commandBuffer: command,
                wide: state.wideResidual, gammaBF16: norm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: downWeight, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: command,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: upWeight, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            try MetalOps.encodeHCReadMixFP16(
                context: context, commandBuffer: command,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        let normSrc = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        let normalized = [Float](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float(Float16(normSrc[i])) }
            count = wide
        }
        let input = floats(scratchHCOut, count: configuration.hiddenDim)
        return DistributedHCRead(input: input, normalized: normalized)
    }

    private func dequantizedHCInjectWeight(
        name: String, rows: Int, cols: Int
    ) throws -> [Float] {
        if let cached = cachedHCInjectWeights[name] { return cached }
        if isBF16Weight(named: name, logicalRange: nil, logicalDimension: 0) {
            let buf = try bf16SliceBuffer(
                named: name, shape: [UInt64(rows), UInt64(cols)],
                logicalRange: nil, logicalDimension: 0, label: name
            )
            let count = rows * cols
            let raw = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            let out = (0..<count).map { BF16.toFloat(raw[$0]) }
            cachedHCInjectWeights[name] = out
            return out
        }
        let tilesBuf = try q8WeightBuffer(
            named: name,
            shape: [UInt64(rows), UInt64(cols)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: rows * (cols / 64) * 68
        )
        let tilesPerRow = cols / 64
        let raw = tilesBuf.contents()
        var out = [Float](repeating: 0, count: rows * cols)
        for r in 0..<rows {
            for t in 0..<tilesPerRow {
                let tilePtr = raw.advanced(by: (r * tilesPerRow + t) * 68)
                let scale = Float(bitPattern: UInt32(tilePtr.load(fromByteOffset: 64, as: UInt16.self)) << 16)
                let bias = Float(bitPattern: UInt32(tilePtr.load(fromByteOffset: 66, as: UInt16.self)) << 16)
                let base = r * cols + t * 64
                for j in 0..<64 {
                    let q = Float(tilePtr.load(fromByteOffset: j, as: UInt8.self))
                    out[base + j] = q * scale + bias
                }
            }
        }
        cachedHCInjectWeights[name] = out
        return out
    }

    public func hcWrite(
        layer: Int, phase: DistributedHCPhase, residual: [Float16],
        normalized: [Float], blockOutput: [Float]
    ) throws -> [Float16] {
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard residual.count == wide, normalized.count == wide,
            blockOutput.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("HC write") }
        let prefix = try hcPrefix(layer: layer, phase: phase)
        let weights = try dequantizedHCInjectWeight(
            name: prefix + ".block_inject_weight.weight",
            rows: configuration.hcStreams, cols: wide
        )
        var normRounded = [Float](repeating: 0, count: wide)
        for i in 0..<wide { normRounded[i] = Float(Float16(normalized[i])) }
        let streams = configuration.hcStreams
        let hiddenDim = configuration.hiddenDim
        var injects = [Float](repeating: 0, count: streams)
        try weights.withUnsafeBufferPointer { wPtr in
            try normRounded.withUnsafeBufferPointer { xPtr in
                guard wPtr.count == streams * wide, let weightBase = wPtr.baseAddress, let normBase = xPtr.baseAddress else {
                    throw DistributedBackendError.invalidShape("HC inject weights")
                }
                for s in 0..<streams {
                    var dot: Float = 0
                    vDSP_dotpr(weightBase + s * wide, 1, normBase, 1, &dot, vDSP_Length(wide))
                    let v = Float(Float16(dot)) / Float(streams)
                    injects[s] = Float(Float16(2.0 / (1.0 + exp(-v))))
                }
            }
        }
        return [Float16](unsafeUninitializedCapacity: wide) { buf, count in
            for s in 0..<streams {
                let inj = injects[s]
                let base = s * hiddenDim
                for col in 0..<hiddenDim {
                    buf[base + col] = Float16(fma(blockOutput[col], inj, Float(residual[base + col])))
                }
            }
            count = wide
        }
    }

    public func hcWriteBatch(
        layer: Int,
        phase: DistributedHCPhase,
        residuals: [[Float16]],
        normalized: [[Float]],
        flatBlockOutput: [Float]
    ) throws -> [[Float16]] {
        let B = residuals.count
        let wide = configuration.hcStreams * configuration.hiddenDim
        let D = configuration.hiddenDim
        guard B > 0, B <= Self.maxBatchTokens,
            normalized.count == B, flatBlockOutput.count == B * D
        else { throw DistributedBackendError.invalidShape("hcWriteBatch") }
        let prefix = try hcPrefix(layer: layer, phase: phase)
        let injectRecord = try denseWeightBuffer(
            named: prefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "batch block inject weight"
        )
        let injectWeight = injectRecord.buffer
        let injectIsBF16 = injectRecord.isBF16
        let pb = try ensurePrefillBatchScratchBuffers()
        let widePtr = pb.wide.contents().bindMemory(to: Float.self, capacity: B * wide)
        let normPtr = pb.mlpNorm.contents().bindMemory(to: Float.self, capacity: B * wide)
        let outPtr = pb.blockOut.contents().bindMemory(to: Float.self, capacity: B * D)
        for t in 0..<B {
            let r = residuals[t]
            let n = normalized[t]
            guard r.count == wide, n.count == wide else {
                throw DistributedBackendError.invalidShape("hcWriteBatch token")
            }
            let wBase = t * wide
            for i in 0..<wide {
                widePtr[wBase + i] = Float(r[i])
                normPtr[wBase + i] = Float(Float16(n[i]))
            }
        }
        flatBlockOutput.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: outPtr, count: raw.count).copyMemory(from: raw)
        }
        try gpu("hc.write_batch") { command in
            try encodeDenseGEMM(
                isBF16: injectIsBF16, commandBuffer: command,
                weights: injectWeight, x: pb.mlpNorm, y: pb.logits,
                rows: configuration.hcStreams, cols: wide, tokenCount: B
            )
            try MetalOps.encodeHCWriteInjectLogitsBatch(
                context: context, commandBuffer: command,
                wide: pb.wide, blockOut: pb.blockOut, logits: pb.logits,
                hiddenDim: D, streams: configuration.hcStreams, batchSize: B
            )
        }
        return (0..<B).map { t in
            let wBase = t * wide
            return [Float16](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float16(widePtr[wBase + i]) }
                count = wide
            }
        }
    }

    public func routerLogits(layer: Int, input: [Float]) throws -> [Float] {
        activeExpertLayer = layer
        return try q8ProjectRaw(
            name: "model.language_model.layers.\(layer).mlp.gate.weight",
            rows: 512, columns: configuration.hiddenDim, input: input
        )
    }

    public func hcWriteReadRouter(
        layer: Int,
        residual: [Float16],
        attnNormalized: [Float],
        attnBlockOutput: [Float]
    ) throws -> (attentionResidual: [Float16], mlpRead: DistributedHCRead, routerLogits: [Float]) {
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard residual.count == wide, attnNormalized.count == wide,
            attnBlockOutput.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("hcWriteReadRouter") }

        let attnPrefix = try hcPrefix(layer: layer, phase: .attention)
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let injectRecord = try denseWeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "block inject weight"
        )
        let injectWeight = injectRecord.buffer
        let injectIsBF16 = injectRecord.isBF16
        let mlpNorm = try bf16Buffer(named: mlpPrefix + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let downWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let upWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let routerRecord = try denseWeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: 512 * (configuration.hiddenDim / 64) * 68,
            label: "router"
        )
        let routerWeight = routerRecord.buffer
        let routerIsBF16 = routerRecord.isBF16

        let wideDst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        let normDst = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide {
            wideDst[i] = Float(residual[i])
            normDst[i] = Float(Float16(attnNormalized[i]))
        }
        try copy(attnBlockOutput, to: state.blockOut)

        try gpu("hc.write_read_router") { command in
            try encodeDenseGEMV(
                isBF16: injectIsBF16, commandBuffer: command,
                weights: injectWeight, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            try MetalOps.encodeHCWriteInjectLogits(
                context: context, commandBuffer: command,
                wide: state.wideResidual, blockOut: state.blockOut,
                logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
            // Feeding the raw FP32 grouped norm into the down GEMV here preserves the
            // frozen TT decode reference. Rounding this boundary to FP16 (unlike the
            // standalone hcRead) diverges the fused decode path at the third token.
            try MetalOps.encodeHCGroupedRMSNorm(
                context: context, commandBuffer: command,
                wide: state.wideResidual, gammaBF16: mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: false
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: downWeight, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: command,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: upWeight, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            try MetalOps.encodeHCReadMixFP16(
                context: context, commandBuffer: command,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
            try encodeDenseGEMV(
                isBF16: routerIsBF16, commandBuffer: command,
                weights: routerWeight, x: scratchHCOut, y: scratchRouterOut,
                rows: 512, cols: configuration.hiddenDim
            )
        }

        let wideSrc = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        let attnRes = [Float16](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float16(wideSrc[i]) }
            count = wide
        }
        let normSrc = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        let mlpNormed = [Float](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float(Float16(normSrc[i])) }
            count = wide
        }
        let mlpInput = floats(scratchHCOut, count: configuration.hiddenDim)
        let logits = floats(scratchRouterOut, count: 512)
        return (attnRes, DistributedHCRead(input: mlpInput, normalized: mlpNormed), logits)
    }

    public func loadResidualToGPU(_ residual: [Float16]) {
        let wide = configuration.hcStreams * configuration.hiddenDim
        let dst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide { dst[i] = Float(residual[i]) }
    }

    public func readResidualFromGPU() -> [Float16] {
        let wide = configuration.hcStreams * configuration.hiddenDim
        let src = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        return [Float16](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float16(src[i]) }
            count = wide
        }
    }

    public func flushMLPWriteToGPU(layer: Int, moeOutput: [Float]) throws -> [Float16] {
        let wide = configuration.hcStreams * configuration.hiddenDim
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let injectRecord = try denseWeightBuffer(
            named: mlpPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "mlp block inject weight"
        )
        let injectWeight = injectRecord.buffer
        let injectIsBF16 = injectRecord.isBF16
        try copy(moeOutput, to: state.blockOut)
        try gpu("hc.mlp_write_flush") { command in
            try encodeDenseGEMV(
                isBF16: injectIsBF16, commandBuffer: command,
                weights: injectWeight, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            try MetalOps.encodeHCWriteInjectLogits(
                context: context, commandBuffer: command,
                wide: state.wideResidual, blockOut: state.blockOut,
                logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
        }
        return readResidualFromGPU()
    }

    public func hcWriteReadRouterGPU(
        layer: Int, attnBlockOutput: [Float]
    ) throws -> [Float] {
        try copy(attnBlockOutput, to: state.blockOut)
        try encodeHCWriteReadRouterGPU(layer: layer, attnOutBuf: state.blockOut)
        return floats(scratchRouterOut, count: 512)
    }

    public func makePreEncodedHCWriteReadRouterCB(
        layer: Int, attnOutBuf: MTLBuffer
    ) throws -> MTLCommandBuffer {
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let layerU8 = UInt8(truncatingIfNeeded: layer)
        if prof { cp.record(op: .gpuRouterEncode, flags: CausalEventFlags.start, layer: layerU8) }
        defer { if prof { cp.record(op: .gpuRouterEncode, flags: CausalEventFlags.end, layer: layerU8) } }
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let h = try ensureDecodeMLPHandles(layer: layer)
        guard
            let command =
                (Self.gpuProfilingEnabled
                    ? context.commandQueue.makeCommandBuffer()
                    : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())),
            let enc = context.makeDecodeComputeEncoder(command)
        else {
            throw DistributedBackendError.commandBufferCreationFailed
        }
        let attnInjectLogits: MTLBuffer
        if additionalState.attnInjectPrecomputedLayer == layer {
            additionalState.attnInjectPrecomputedLayer = -1
            attnInjectLogits = scratchAttnInjectLogits
        } else {
            dispatchDenseGEMV(
                isBF16: h.attnInjectIsBF16, encoder: enc,
                weights: h.attnInject, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            attnInjectLogits = scratchHCLogits
        }
        if MetalContext.useFusedInjectNorm {
            MetalOps.dispatchHCWriteInjectAndRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, blockOut: attnOutBuf, logits: attnInjectLogits,
                gammaBF16: h.mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: false
            )
        } else {
            MetalOps.dispatchHCWriteInjectLogits(
                context: context, encoder: enc,
                wide: state.wideResidual, blockOut: attnOutBuf,
                logits: attnInjectLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: h.mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: false
            )
        }
        let fuseSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.mlpDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseSiLU ? configuration.hcStreams : 0
        )
        if !fuseSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: h.mlpUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.mlpUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchDenseGEMV(
            isBF16: h.routerIsBF16, encoder: enc,
            weights: h.routerWeight, x: scratchHCOut, y: scratchRouterOut,
            rows: 512, cols: configuration.hiddenDim, xIsExactFP16: true
        )
        enc.endEncoding()
        if Self.routerSharedFusedEnabled && !enableTimingLedger && !Self.gpuProfilingEnabled
            && !enableExpertRollbackBackups && expertQ3Store == nil
        {
            let rTicket = context.encodeRouterReadySignal(into: command)
            if let enc2 = context.makeDecodeComputeEncoder(command) {
                let weights = h.sharedWeights
                dispatchSharedGateUpScalar(
                    weights: weights, encoder: enc2,
                    x: scratchHCOut, y: scratchSharedGateUpScalar, xIsExactFP16: true
                )
                MetalOps.dispatchSharedSwiGLUFP16(
                    context: context, encoder: enc2,
                    gate: scratchSharedGateUpScalar, gateOffset: 0,
                    up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                    out: scratchSharedHidden, count: weights.channels
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc2,
                    tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                    rows: configuration.hiddenDim, cols: weights.channels
                )
                MetalOps.dispatchSharedScalarScale(
                    context: context, encoder: enc2,
                    data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                    logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
                )
                enc2.endEncoding()
                command.label = "rt:\(rTicket)"
            }
        }
        return command
    }

    public func hcWriteReadRouterRoutesGPU(
        layer: Int, attnOutBuf: MTLBuffer, topK: Int = 10,
        preEncodedCB: MTLCommandBuffer? = nil
    ) throws -> [UnshardedRoute] {
        try hcWriteReadRouterAndQueueSharedGPU(
            layer: layer, attnOutBuf: attnOutBuf, topK: topK, preEncodedCB: preEncodedCB, queueSharedAsync: false
        ).routes
    }

    public func hcWriteReadRouterAndQueueSharedGPU(
        layer: Int, attnOutBuf: MTLBuffer, topK: Int = 10,
        preEncodedCB: MTLCommandBuffer? = nil,
        queueSharedAsync: Bool = true
    ) throws -> (routes: [UnshardedRoute], sharedDispatched: Bool) {
        var sharedQueued = false
        if let cb = preEncodedCB, !enableTimingLedger, !Self.gpuProfilingEnabled {
            let cp = CausalProfiler.shared
            let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
            let layerU8 = UInt8(truncatingIfNeeded: layer)
            if queueSharedAsync, let lbl = cb.label, lbl.hasPrefix("rt:"), let rTicket = UInt64(lbl.dropFirst(3)) {
                let cbID = prof ? context.attachCausalGPUExecutionProbe(cb, hwOp: .gpuSharedHWExec, layer: layerU8) : 0
                if prof { cp.record(op: .gpuRouterSubmit, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
                cb.commit()
                context.waitRouterTicket(rTicket, fallbackCommandBuffer: cb)
                if prof { cp.record(op: .gpuRouterUsable, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
                sharedQueued = true
            } else {
                let cbID = prof ? context.attachCausalGPUExecutionProbe(cb, hwOp: .gpuSharedHWExec, layer: layerU8) : 0
                if prof { cp.record(op: .gpuRouterSubmit, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
                let canOverlapShared =
                    queueSharedAsync && Self.overlapSharedEnabled
                    && !enableExpertRollbackBackups && expertQ3Store == nil
                let ok: Bool
                if canOverlapShared {
                    let weights = try ensureDecodeMLPHandles(layer: layer).sharedWeights
                    ok = context.commitAndSpinWait(
                        cb,
                        whileWaiting: { [self] in
                            if let scb = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                                ?? context.commandQueue.makeCommandBuffer(),
                                let senc = context.makeDecodeComputeEncoder(scb)
                            {
                                dispatchSharedGateUpScalar(
                                    weights: weights, encoder: senc,
                                    x: scratchHCOut, y: scratchSharedGateUpScalar
                                )
                                MetalOps.dispatchSharedSwiGLUFP16(
                                    context: context, encoder: senc,
                                    gate: scratchSharedGateUpScalar, gateOffset: 0,
                                    up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                                    out: scratchSharedHidden, count: weights.channels
                                )
                                MetalOps.dispatchInlineQ8GEMV(
                                    context: context, encoder: senc,
                                    tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                                    rows: configuration.hiddenDim, cols: weights.channels
                                )
                                MetalOps.dispatchSharedScalarScale(
                                    context: context, encoder: senc,
                                    data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                                    logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
                                )
                                senc.endEncoding()
                                scb.commit()
                                sharedQueued = true
                            }
                        })
                } else {
                    ok = context.commitAndSpinWait(cb)
                }
                if !ok {
                    guard cb.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(cb.error.map(String.init(describing:)) ?? "router")
                    }
                }
                if prof { cp.record(op: .gpuRouterUsable, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
            }
        } else {
            if queueSharedAsync && Self.routerSharedFusedEnabled && !enableTimingLedger && !Self.gpuProfilingEnabled
                && !enableExpertRollbackBackups && expertQ3Store == nil
            {
                return try hcWriteReadRouterAndBeginSharedGPU(layer: layer, attnOutBuf: attnOutBuf, topK: topK)
            }
            try encodeHCWriteReadRouterGPU(layer: layer, attnOutBuf: attnOutBuf)
        }
        let ptr = scratchRouterOut.contents().assumingMemoryBound(to: Float.self)
        let cpRoute = CausalProfiler.shared
        let profRoute = cpRoute.enabled && cpRoute.currentDecodeToken != 0xFFFF_FFFF
        let layerRouteU8 = UInt8(truncatingIfNeeded: layer)
        if profRoute { cpRoute.record(op: .cpuRouteSelect, flags: CausalEventFlags.start, layer: layerRouteU8) }
        let routes = try UnshardedMath.routeFromPointer(ptr, count: 512, topK: topK)
        if profRoute { cpRoute.record(op: .cpuRouteSelect, flags: CausalEventFlags.end, layer: layerRouteU8) }
        return (routes, sharedQueued)
    }

    func ensureDecodeMLPHandles(layer: Int) throws -> DecodeMLPAndRouterHandles {
        if let cached = decodeMLPHandles[layer] { return cached }
        let wide = configuration.hcStreams * configuration.hiddenDim
        let attnPrefix = try hcPrefix(layer: layer, phase: .attention)
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let attnInjectRecord = try denseWeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "attn_block_inject"
        )
        let mlpNorm = try bf16Buffer(named: mlpPrefix + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let mlpDown = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let mlpUp = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let mlpInjectRecord = try denseWeightBuffer(
            named: mlpPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "mlp_block_inject"
        )
        let routerRecord = try denseWeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: 512 * (configuration.hiddenDim / 64) * 68,
            label: "router"
        )
        let sharedSlice = try layout.sharedSlice(layer: UInt8(layer), rank: rank)
        let sharedW = try loadShared(layer: layer, slice: sharedSlice)
        let built = DecodeMLPAndRouterHandles(
            attnInject: attnInjectRecord.buffer, attnInjectIsBF16: attnInjectRecord.isBF16,
            mlpNorm: mlpNorm, mlpDown: mlpDown,
            mlpUp: mlpUp, mlpInject: mlpInjectRecord.buffer, mlpInjectIsBF16: mlpInjectRecord.isBF16,
            routerWeight: routerRecord.buffer, routerIsBF16: routerRecord.isBF16,
            sharedWeights: sharedW
        )
        decodeMLPHandles[layer] = built
        return built
    }

    func ensureDecodeMLPInjectWeight(layer: Int) throws -> MTLBuffer {
        try ensureDecodeMLPHandles(layer: layer).mlpInject
    }

    /// The layer's MLP inject weight together with its storage precision, for
    /// dispatch sites that must pick between the Q8 and bf16 kernels.
    func ensureDecodeMLPInjectRecord(layer: Int) throws -> (buffer: MTLBuffer, isBF16: Bool) {
        let handles = try ensureDecodeMLPHandles(layer: layer)
        return (handles.mlpInject, handles.mlpInjectIsBF16)
    }

    internal func encodeSpeculativeRouterProbe(
        targetLayer: Int, routerOutOffset: Int, encoder enc: MTLComputeCommandEncoder,
        lookaheadPartial: MTLBuffer? = nil, lookaheadLogits: MTLBuffer? = nil, lookaheadAlpha: Float = 0.0
    ) throws {
        let nh = try ensureDecodeMLPHandles(layer: targetLayer)
        let wide = configuration.hcStreams * configuration.hiddenDim
        if lookaheadAlpha != 0.0, let partial = lookaheadPartial, let logits = lookaheadLogits {
            MetalOps.dispatchHCSpecLookaheadRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, partial: partial, logits: logits,
                gammaBF16: nh.mlpNorm, out: scratchSpecMLPNorm,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                alpha: lookaheadAlpha
            )
        } else {
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: nh.mlpNorm, out: scratchSpecMLPNorm,
                hiddenDim: configuration.hiddenDim, roundToFP16: false
            )
        }
        let fuseSiLUSpec = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: nh.mlpDown, x: scratchSpecMLPNorm, y: scratchSpecDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseSiLUSpec ? configuration.hcStreams : 0
        )
        if !fuseSiLUSpec {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchSpecDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: nh.mlpUp, x: scratchSpecDown,
                normalized: scratchSpecMLPNorm, out: scratchSpecHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: nh.mlpUp, x: scratchSpecDown, y: scratchSpecMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: scratchSpecMLPNorm, mixed: scratchSpecMixed, out: scratchSpecHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchDenseGEMV(
            isBF16: nh.routerIsBF16, encoder: enc,
            weights: nh.routerWeight, x: scratchSpecHCOut,
            y: scratchSpecRouterOut,
            rows: 512, cols: configuration.hiddenDim,
            yOffset: routerOutOffset, xIsExactFP16: true
        )
    }

    private struct SendableFloatConstPtr: @unchecked Sendable {
        let ptr: UnsafePointer<Float>
    }

    private struct SendableMutFloatPtr: @unchecked Sendable {
        let ptr: UnsafeMutablePointer<Float>
    }

    internal static func launchAsyncLayerPrefetchStatic(
        targetLayer: Int,
        logitsPtr: UnsafePointer<Float>,
        topK: Int,
        maxPerLayer: Int,
        maxInFlight: Int,
        cache: SynchronizedGlobalExpertCache,
        l2VictimCache: POSIXExpertVictimCache?,
        rdr: NVMeSliceReader,
        routedPlacements: [TensorPlacement?],
        lzmeshStore: ExpertLZMESHStore?,
        prefetchPool: PrefetchStagingPool,
        rank: Rank,
        hiddenDim: Int
    ) {
        guard topK > 0, targetLayer >= 0, targetLayer < 48 else { return }
        let baseScanK = min(UnshardedMath.maxTopExpertCandidates, max(topK, min(32, Self.specRouterScanTopK)))
        // When L2 POSIX victim cache is present, scan top-18 candidates for RAM-only zero-NVMe L2->L1 staging
        // (`tryStageFromL2`) while keeping NVMe prefetches strictly bounded to `baseScanK` / `topK`!
        let scanK = min(UnshardedMath.maxTopExpertCandidates, l2VictimCache != nil ? max(baseScanK, 18) : baseScanK)
        var candIDs: [Int] = []
        candIDs.reserveCapacity(scanK)
        UnshardedMath.topExpertIDsFromPointer(logitsPtr, count: 512, topK: scanK, into: &candIDs)
        guard !candIDs.isEmpty else { return }
        let layerU8 = UInt8(targetLayer)
        let capPerLayer = min(maxPerLayer, maxInFlight)
        let boundaryNVMeCap = Self.specRouterBoundaryNVMeMax
        let layout = SlicedExpertLayout()
        var items: [PrefetchEnqueueItem] = []
        items.reserveCapacity(capPerLayer)
        var boundaryNVMeAdded = 0
        for (rankIdx, expertID) in candIDs.enumerated() {
            let isBoundary = rankIdx >= topK
            let key = ExpertKey(layer: layerU8, expert: UInt16(expertID))
            if cache.contains(key) || prefetchPool.contains(key) { continue }
            guard expertID >= 0, expertID < 512,
                let slice = try? layout.routedSlice(layer: layerU8, expert: UInt16(expertID), rank: rank)
            else { continue }
            let ch = Int(slice.channelCount)
            let raw = ch * 2 * (hiddenDim / 64) * 36 + hiddenDim * (ch / 64) * 36
            let expected = (raw + 16_383) / 16_384 * 16_384
            if let l2 = l2VictimCache, l2.contains(key) {
                if prefetchPool.tryStageFromL2(key: key, expectedBytes: expected, l2: l2) {
                    continue
                }
            }
            if rankIdx >= baseScanK {
                continue
            }
            if isBoundary {
                guard boundaryNVMeAdded < boundaryNVMeCap, items.count < 3 else { continue }
            }
            guard items.count < capPerLayer else {
                if l2VictimCache == nil { break }
                continue
            }
            if let lz = lzmeshStore, let entry = lz.entry(layer: targetLayer, expert: expertID) {
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: lz.reader,
                        fileOffset: entry.fileOffset,
                        logicalSlotBytes: expected,
                        physReadBytes: entry.physAlignedBytes,
                        lzmeshCompressedBytes: entry.compressedBytes,
                        lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                    ))
            } else {
                guard let placement = routedPlacements[targetLayer * 512 + expertID],
                    placement.payloadRange.length == UInt64(expected)
                else { continue }
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: rdr,
                        fileOffset: placement.payloadRange.offset,
                        logicalSlotBytes: expected
                    ))
            }
            if isBoundary { boundaryNVMeAdded += 1 }
        }
        if !items.isEmpty {
            let effectiveMaxIF =
                boundaryNVMeAdded > 0 && items.count == boundaryNVMeAdded
                ? min(maxInFlight, 7)
                : maxInFlight
            prefetchPool.enqueueItems(items, maxInFlight: effectiveMaxIF)
        }
    }

    internal func launchLayer0SpecPrefetch(
        routerSlot: Int, cache: SynchronizedGlobalExpertCache
    ) {
        launchAsyncLayerPrefetch(
            targetLayer: 0, routerSlot: routerSlot,
            topK: Self.specRouterTopK,
            maxPerLayer: Self.specPrefetchMaxPerLayer,
            maxInFlight: Self.specPrefetchMaxInFlight,
            cache: cache
        )
    }

    internal func launchLayer1SpecPrefetch(
        routerSlot: Int, cache: SynchronizedGlobalExpertCache
    ) {
        launchAsyncLayerPrefetch(
            targetLayer: 1, routerSlot: routerSlot,
            topK: Self.specRouterTopK,
            maxPerLayer: Self.specPrefetchMaxPerLayer,
            maxInFlight: Self.specPrefetchMaxInFlight,
            cache: cache
        )
    }

    private func launchAsyncLayerPrefetch(
        targetLayer: Int, routerSlot: Int, topK: Int, maxPerLayer: Int = 6, maxInFlight: Int = 12,
        cache: SynchronizedGlobalExpertCache?
    ) {
        guard let cache, let rdr = routedExpertsReader else { return }
        let logitsPtr = scratchSpecRouterOut.contents()
            .assumingMemoryBound(to: Float.self)
            .advanced(by: routerSlot * 512)
        Self.launchAsyncLayerPrefetchStatic(
            targetLayer: targetLayer, logitsPtr: logitsPtr, topK: topK,
            maxPerLayer: maxPerLayer, maxInFlight: maxInFlight,
            cache: cache, l2VictimCache: l2VictimCache, rdr: rdr, routedPlacements: routedPlacements,
            lzmeshStore: activeLZMESHStore,
            prefetchPool: prefetchPool, rank: rank, hiddenDim: configuration.hiddenDim
        )
    }

    public var isSpeculativeRouterLookaheadActive: Bool {
        Self.specRouterLookaheadEnabled && (Self.specRouterStage1TopK > 0 || Self.specRouterTopK > 0) && !enableExpertRollbackBackups
            && expertQ3Store == nil
    }

    /// Launches a non-blocking GPU command buffer to probe `layer + 1` (and optional `layer + 2`) routers
    /// in parallel while CPU and TB4 NICs execute `attentionAllReduce` or `moeAllReduce`.
    public func beginSpeculativeNextRouterProbeGPU(
        layer: Int, includeL2: Bool = false
    ) throws -> (cb: MTLCommandBuffer, ticket: UInt64)? {
        guard isSpeculativeRouterLookaheadActive, layer + 1 < 48 else { return nil }
        _ = try ensureDecodeMLPHandles(layer: layer + 1)
        let probeL2 = includeL2 && Self.specRouterL2TopK > 0 && (layer + 2 < 48)
        if probeL2 {
            noteDecodeLookaheadProbe()
            _ = try ensureDecodeMLPHandles(layer: layer + 2)
        }
        guard
            let cb =
                (Self.gpuProfilingEnabled
                    ? context.commandQueue.makeCommandBuffer()
                    : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())),
            let enc = context.makeDecodeComputeEncoder(cb)
        else { return nil }
        try encodeSpeculativeRouterProbe(targetLayer: layer + 1, routerOutOffset: 0, encoder: enc)
        if probeL2 {
            try encodeSpeculativeRouterProbe(targetLayer: layer + 2, routerOutOffset: 512 * 4, encoder: enc)
        }
        enc.endEncoding()
        trackInFlightSpecCommandBuffer(cb)
        if Self.gpuProfilingEnabled {
            cb.commit()
            return (cb, 0)
        }
        let ticket = context.commitAsyncWithTicket(cb)
        return (cb, ticket)
    }

    private func enqueueLayerCandidates(
        targetLayer: Int, logitsPtr: UnsafePointer<Float>, topK: Int,
        maxInFlight: Int, cache: SynchronizedGlobalExpertCache
    ) {
        guard topK > 0, targetLayer >= 0, targetLayer < 48 else { return }
        let boundedTopK = min(topK, UnshardedMath.maxTopExpertCandidates)
        UnshardedMath.topExpertIDsFromPointer(logitsPtr, count: 512, topK: boundedTopK, into: &specCandidateIDs)
        guard !specCandidateIDs.isEmpty else { return }
        let layerU8 = UInt8(targetLayer)
        var items: [PrefetchEnqueueItem] = []
        items.reserveCapacity(6)
        for expertID in specCandidateIDs {
            let key = ExpertKey(layer: layerU8, expert: UInt16(expertID))
            if cache.contains(key) || prefetchPool.contains(key) { continue }
            guard let slice = try? layout.routedSlice(layer: layerU8, expert: UInt16(expertID), rank: rank) else { continue }
            let expected = alignedExpertBytes(channels: Int(slice.channelCount), tileBytes: 36)
            if let l2 = l2VictimCache, l2.contains(key) {
                if prefetchPool.tryStageFromL2(key: key, expectedBytes: expected, l2: l2) {
                    continue
                }
            }
            if let lz = activeLZMESHStore, let entry = lz.entry(layer: targetLayer, expert: expertID) {
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: lz.reader,
                        fileOffset: entry.fileOffset,
                        logicalSlotBytes: expected,
                        physReadBytes: entry.physAlignedBytes,
                        lzmeshCompressedBytes: entry.compressedBytes,
                        lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                    ))
            } else {
                guard let placement = try? routedExpertPlacement(layer: targetLayer, expert: expertID, slice: slice),
                    let url = resolvedPayloads[placement.payloadPath],
                    let r = try? reader(path: placement.payloadPath, url: url),
                    placement.payloadRange.length == UInt64(expected)
                else { continue }
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: r,
                        fileOffset: placement.payloadRange.offset,
                        logicalSlotBytes: expected
                    ))
            }
            if items.count >= maxInFlight { break }
        }
        if !items.isEmpty {
            prefetchPool.enqueueItems(items, maxInFlight: maxInFlight)
        }
    }

    public func finishSpeculativeRouterProbeAndPrefetch(
        layer: Int, probe: (cb: MTLCommandBuffer, ticket: UInt64),
        isStage1: Bool = false, cache: SynchronizedGlobalExpertCache
    ) throws {
        if Self.gpuProfilingEnabled {
            probe.cb.waitUntilCompleted()
            guard probe.cb.status == .completed else {
                throw MetalBackendError.commandBufferFailed(
                    probe.cb.error?.localizedDescription ?? "status=\(probe.cb.status.rawValue)"
                )
            }
            let s = probe.cb.gpuStartTime, e = probe.cb.gpuEndTime
            let gNs = s > 0 && e >= s ? UInt64((e - s) * 1_000_000_000) : 0
            var entry = gpuProfileEntries["spec.router_overlapped"] ?? DistributedGPUProfileEntry()
            entry.calls += 1
            entry.gpuNanoseconds &+= gNs
            gpuProfileEntries["spec.router_overlapped"] = entry
        } else {
            guard context.waitCompletionTicket(probe.ticket, fallbackCommandBuffer: probe.cb) else {
                throw MetalBackendError.commandBufferFailed(
                    probe.cb.error?.localizedDescription ?? "status=\(probe.cb.status.rawValue)"
                )
            }
        }
        let basePtr = scratchSpecRouterOut.contents().assumingMemoryBound(to: Float.self)
        let k1 = isStage1 ? Self.specRouterStage1TopK : Self.specRouterTopK
        if k1 > 0, layer + 1 < 48 {
            enqueueLayerCandidates(
                targetLayer: layer + 1, logitsPtr: basePtr,
                topK: k1, maxInFlight: 8, cache: cache
            )
        }
        if !isStage1, Self.specRouterL2TopK > 0, layer + 2 < 48, prefetchPool.inFlightCount < 4 {
            if Self.decodeLookaheadGPUEnabled {
                submitDecodeLookaheadCandidates(
                    targetLayer: layer + 2, logitsPtr: basePtr.advanced(by: 512),
                    topK: Self.specRouterL2TopK, maxNewReads: Self.decodeLookaheadMaxReads,
                    cache: cache)
            } else {
                enqueueLayerCandidates(
                    targetLayer: layer + 2, logitsPtr: basePtr.advanced(by: 512),
                    topK: Self.specRouterL2TopK, maxInFlight: 4, cache: cache
                )
            }
        }
    }

    /// Waits for the asynchronous claimed-prefetch waiter and applies its
    /// results. Slots are marked populated only after the prefetch or its
    /// fallback read has succeeded; failures are thrown to the caller before
    /// the GPU can consume the slab.
    internal func drainPendingClaimedIO() throws -> UInt64 {
        guard let batch = pendingClaimedIOBatch else {
            pendingClaimedIOEventValue = 0
            return 0
        }
        batch.group.wait()
        let failure = batch.error
        if failure == nil {
            for claim in batch.claims {
                expertSlotKeys[claim.slot] = claim.key
            }
        } else {
            for claim in batch.claims {
                expertSlotKeys[claim.slot] = nil
            }
        }
        pendingClaimedIOBatch = nil
        pendingClaimedIOEventValue = 0
        if let failure { throw failure }
        return batch.eventValue
    }

    /// Satisfies completed (and optionally all-in-flight) prefetched expert slices for `layer` via zero-`memcpy`
    /// physical-slot swap in `expertSlab`, returning the number of misses that still require `moeMiss` loading.
    public func trySatisfyCompletedPrefetches(
        layer: Int, slices: [DistributedRoutedSlice]
    ) -> Int {
        guard !enableExpertRollbackBackups, expertQ3Store == nil else {
            return slices.reduce(0) { $0 + ($1.cache.isHit ? 0 : 1) }
        }
        let slabBase = expertSlab.contents()
        let layerU8 = UInt8(layer)
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let curTok = prof ? cp.currentDecodeToken : 0
        if prof { cp.record(op: .cpuPrefetchHarvest, flags: CausalEventFlags.start, layer: layerU8) }
        defer { if prof { cp.record(op: .cpuPrefetchHarvest, flags: CausalEventFlags.end, layer: layerU8) } }
        var unresolved: [(slotIndex: Int, slot: Int, key: ExpertKey, expected: Int)] = []
        for (slotIdx, routed) in slices.enumerated() where !routed.cache.isHit {
            let slot = routed.cache.slotIndex
            let expected = alignedExpertBytes(channels: Int(routed.slice.channelCount), tileBytes: 36)
            let wideFlag: UInt8 = expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
            guard slot >= 0, slot < cacheCapacity, expected <= slotCapacityBytes(forLogicalSlot: slot) else {
                unresolved.append(
                    (slotIndex: slotIdx, slot: slot, key: ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID)), expected: 0))
                continue
            }
            let key = ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID))
            if Self.zeroCopyPrefetchEnabled {
                let oldPhys = logicalToPhysicalSlot[slot]
                let evictedMeta = evictedL1Metadata(forSlot: slot, replacingWith: key)
                if let newPhys = prefetchPool.trySwapIfCompleted(
                    key: key,
                    callerPhysicalSlot: oldPhys,
                    expectedBytes: expected,
                    evictedL1: evictedMeta
                ) {
                    logicalToPhysicalSlot[slot] = newPhys
                    expertSlotKeys[slot] = key
                    if prof {
                        cp.updateRouteSlotFlags(
                            decodeToken: curTok, layer: layer, slotIndex: slotIdx, orFlags: CausalRouteSlotRecord.flagPrefetchReady)
                        cp.record(
                            op: .nvmePrefetchConsumed,
                            flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | wideFlag,
                            layer: layerU8, auxID: UInt32(key.expert), cbID: UInt32(expected)
                        )
                    }
                    continue
                }
            } else {
                let phys = logicalToPhysicalSlot[slot]
                let dest = slabBase.advanced(by: physicalSlabOffset(phys))
                if expertSlotKeys[slot] != nil, prefetchPool.isReadyToCopy(key: key, expectedBytes: expected) {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: phys)
                    expertSlotKeys[slot] = nil
                }
                if prefetchPool.tryCopyIfCompleted(key: key, destination: dest, expectedBytes: expected) {
                    expertSlotKeys[slot] = key
                    if prof {
                        cp.updateRouteSlotFlags(
                            decodeToken: curTok, layer: layer, slotIndex: slotIdx, orFlags: CausalRouteSlotRecord.flagPrefetchReady)
                        cp.record(
                            op: .nvmePrefetchConsumed,
                            flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | wideFlag,
                            layer: layerU8, auxID: UInt32(key.expert), cbID: UInt32(expected)
                        )
                    }
                    continue
                }
            }
            unresolved.append((slotIndex: slotIdx, slot: slot, key: key, expected: expected))
        }
        // Only perform main-thread L2 RAM copies here when EVERY remaining miss on this layer is in L2
        // (turning the entire layer into a single-CB `moeHit`!). If >= 1 miss still needs NVMe DMA, defer
        // L2 copies into `executeDecodeMoEWithAsyncMissesGPUBuffer` right AFTER NVMe DMA + CB1 launch!
        if !unresolved.isEmpty,
            let l2 = l2VictimCache,
            unresolved.allSatisfy({ $0.slot >= 0 && $0.slot < cacheCapacity && $0.expected > 0 && l2.contains($0.key) })
        {
            var allCopied = true
            for u in unresolved {
                let phys = logicalToPhysicalSlot[u.slot]
                let dest = slabBase.advanced(by: physicalSlabOffset(phys))
                if let oldKey = expertSlotKeys[u.slot], oldKey != u.key {
                    saveEvictedPhysicalSlotToL2(slot: u.slot, physicalSlot: phys)
                    expertSlotKeys[u.slot] = nil
                }
                if l2.tryTakeAndCopy(key: u.key, destination: dest, expectedBytes: u.expected) {
                    expertSlotKeys[u.slot] = u.key
                } else {
                    allCopied = false
                    break
                }
            }
            if allCopied { return 0 }
            unresolved.removeAll { expertSlotKeys[$0.slot] == $0.key }
        }
        // Async MTLSharedEvent single-CB promotion for <= `TTDD_ASYNC_CLAIMED_MAX` (default 3) already-in-flight
        // prefetches (+ optional L2 victim hits): performs O(1) physical slot swaps immediately (zero main-thread
        // NVMe stall!) and signals `context.ioSharedEvent` from a background waiter so `routedAndSharedPartialGPUBuffer`
        // pre-encodes Layer L+1 and launches `spec.router.(L+1)` while the GPU waits only at hardware `encodeWaitForEvent`!
        if !unresolved.isEmpty,
            Self.zeroCopyPrefetchEnabled,
            !Self.gpuProfilingEnabled,
            !enableTimingLedger,
            pendingClaimedIOBatch == nil,
            unresolved.count <= Self.asyncIOEventClaimedMax,
            let rdr = routedExpertsReader,
            unresolved.allSatisfy({ u in
                guard u.slot >= 0, u.slot < cacheCapacity, u.expected > 0 else { return false }
                return prefetchPool.contains(u.key) || (l2VictimCache?.contains(u.key) == true)
            })
        {
            var satisfiedAll = true
            var remainingForPool: [(slotIndex: Int, slot: Int, key: ExpertKey, expected: Int)] = []
            remainingForPool.reserveCapacity(unresolved.count)
            for u in unresolved {
                if prefetchPool.contains(u.key) {
                    remainingForPool.append(u)
                } else if let l2 = l2VictimCache {
                    let phys = logicalToPhysicalSlot[u.slot]
                    let dest = slabBase.advanced(by: physicalSlabOffset(phys))
                    if let oldKey = expertSlotKeys[u.slot], oldKey != u.key {
                        saveEvictedPhysicalSlotToL2(slot: u.slot, physicalSlot: phys)
                        expertSlotKeys[u.slot] = nil
                    }
                    if l2.tryTakeAndCopy(key: u.key, destination: dest, expectedBytes: u.expected) {
                        expertSlotKeys[u.slot] = u.key
                    } else {
                        satisfiedAll = false
                        break
                    }
                } else {
                    satisfiedAll = false
                    break
                }
            }
            if satisfiedAll {
                if remainingForPool.isEmpty { return 0 }
                if prefetchPool.containsAll(remainingForPool.map { (key: $0.key, expectedBytes: $0.expected) }) {
                    var asyncClaims:
                        [(
                            slot: Int, poolSlot: Int, fallbackReq: SliceReadRequest, reader: NVMeSliceReader,
                            key: ExpertKey, expected: Int
                        )] = []
                    asyncClaims.reserveCapacity(remainingForPool.count)
                    var claimFailed = false
                    for u in remainingForPool {
                        let oldPhys = logicalToPhysicalSlot[u.slot]
                        let evictedMeta = evictedL1Metadata(forSlot: u.slot, replacingWith: u.key)
                        if let c = prefetchPool.tryClaimScheduledForSwap(
                            key: u.key,
                            callerPhysicalSlot: oldPhys,
                            expectedBytes: u.expected,
                            evictedL1: evictedMeta
                        ) {
                            logicalToPhysicalSlot[u.slot] = c.targetPhysicalSlot
                            // Populated only after `drainPendingClaimedIO()` confirms the
                            // prefetch or its fallback read succeeded.
                            expertSlotKeys[u.slot] = nil
                            let dest = slabBase.advanced(by: physicalSlabOffset(c.targetPhysicalSlot))
                            let fbReader: NVMeSliceReader
                            let fbOffset: UInt64
                            let fbPhys: Int
                            let fbComp: Int
                            let fbRaw: Int
                            if let lz = activeLZMESHStore, let entry = lz.entry(layer: layer, expert: Int(u.key.expert)) {
                                fbReader = lz.reader
                                fbOffset = entry.fileOffset
                                fbPhys = entry.physAlignedBytes
                                fbComp = entry.compressedBytes
                                fbRaw = entry.rawUnpaddedBytes
                            } else if let placement = routedPlacements[layer * 512 + Int(u.key.expert)],
                                placement.payloadRange.length == UInt64(u.expected)
                            {
                                fbReader = rdr
                                fbOffset = placement.payloadRange.offset
                                fbPhys = u.expected
                                fbComp = 0
                                fbRaw = 0
                            } else {
                                fbReader = rdr
                                fbOffset = 0
                                fbPhys = 0
                                fbComp = 0
                                fbRaw = 0
                            }
                            if prof {
                                let wf: UInt8 = u.expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                                cp.updateRouteSlotFlags(
                                    decodeToken: curTok, layer: layer, slotIndex: u.slotIndex,
                                    orFlags: CausalRouteSlotRecord.flagPrefetchInFlight)
                                cp.record(
                                    op: .nvmePrefetchConsumed,
                                    flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | CausalEventFlags.nvmeClaimedWait
                                        | wf,
                                    layer: layerU8, auxID: UInt32(u.key.expert), cbID: UInt32(u.expected)
                                )
                            }
                            asyncClaims.append(
                                (
                                    slot: u.slot,
                                    poolSlot: c.poolSlot,
                                    fallbackReq: SliceReadRequest(
                                        fileOffset: fbOffset,
                                        byteCount: fbPhys,
                                        destination: dest,
                                        lzmeshCompressedBytes: fbComp,
                                        lzmeshRawOutputBytes: fbRaw,
                                        causalLayer: layerU8,
                                        causalExpertID: u.key.expert
                                    ),
                                    reader: fbReader,
                                    key: u.key,
                                    expected: u.expected
                                ))
                        } else {
                            claimFailed = true
                            break
                        }
                    }
                    if !claimFailed {
                        ioEventCounter &+= 1
                        let evVal = ioEventCounter
                        let batch = PendingClaimedIOBatch(
                            eventValue: evVal,
                            claims: asyncClaims.map {
                                PendingClaimedIOBatch.Claim(slot: $0.slot, key: $0.key)
                            }
                        )
                        batch.group.enter()
                        pendingClaimedIOBatch = batch
                        pendingClaimedIOEventValue = evVal
                        let pool = prefetchPool
                        let ioEv = context.ioSharedEvent
                        let claimsSnapshot = asyncClaims
                        DispatchQueue.global(qos: .userInteractive).async {
                            for item in claimsSnapshot {
                                if pool.waitClaimed(slot: item.poolSlot) { continue }
                                guard item.fallbackReq.byteCount > 0 else {
                                    batch.record(
                                        NVMeReaderError.invalidRequest(
                                            "claimed prefetch failed without fallback layer=\(item.key.layer) expert=\(item.key.expert)"
                                        ))
                                    continue
                                }
                                do {
                                    try item.reader.readBatch([item.fallbackReq])
                                } catch {
                                    batch.record(error)
                                }
                            }
                            ioEv.signaledValue = evVal
                            batch.group.leave()
                        }
                        return 0
                    }
                    // If a concurrent race prevented claiming all slots, finish any already-claimed slots synchronously
                    for item in asyncClaims {
                        var confirmed = prefetchPool.waitClaimed(slot: item.poolSlot)
                        if !confirmed, item.fallbackReq.byteCount > 0 {
                            do {
                                try item.reader.readBatch([item.fallbackReq])
                                confirmed = true
                            } catch {
                                confirmed = false
                            }
                        }
                        if confirmed {
                            expertSlotKeys[item.slot] = item.key
                        } else {
                            expertSlotKeys[item.slot] = nil
                        }
                    }
                }
                unresolved.removeAll { expertSlotKeys[$0.slot] == $0.key }
            } else {
                unresolved.removeAll { expertSlotKeys[$0.slot] == $0.key }
            }
        }
        if !unresolved.isEmpty,
            unresolved.count <= Self.fastClaimedPrefetchMax,
            unresolved.allSatisfy({ $0.slot >= 0 && $0.slot < cacheCapacity && $0.expected > 0 }),
            prefetchPool.containsAll(unresolved.map { (key: $0.key, expectedBytes: $0.expected) })
        {
            var stillMissing = 0
            if Self.zeroCopyPrefetchEnabled {
                var claims: [(slotIndex: Int, poolSlot: Int, slot: Int, key: ExpertKey, expected: Int)] = []
                claims.reserveCapacity(unresolved.count)
                for u in unresolved {
                    let oldPhys = logicalToPhysicalSlot[u.slot]
                    let evictedMeta = evictedL1Metadata(forSlot: u.slot, replacingWith: u.key)
                    if let c = prefetchPool.tryClaimScheduledForSwap(
                        key: u.key,
                        callerPhysicalSlot: oldPhys,
                        expectedBytes: u.expected,
                        evictedL1: evictedMeta
                    ) {
                        expertSlotKeys[u.slot] = nil
                        logicalToPhysicalSlot[u.slot] = c.targetPhysicalSlot
                        claims.append((slotIndex: u.slotIndex, poolSlot: c.poolSlot, slot: u.slot, key: u.key, expected: u.expected))
                    } else {
                        stillMissing += 1
                    }
                }
                for c in claims {
                    if prefetchPool.waitClaimed(slot: c.poolSlot) {
                        expertSlotKeys[c.slot] = c.key
                        if prof {
                            let wf: UInt8 = c.expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                            cp.updateRouteSlotFlags(
                                decodeToken: curTok, layer: layer, slotIndex: c.slotIndex,
                                orFlags: CausalRouteSlotRecord.flagPrefetchInFlight)
                            cp.record(
                                op: .nvmePrefetchConsumed,
                                flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | CausalEventFlags.nvmeClaimedWait | wf,
                                layer: layerU8, auxID: UInt32(c.key.expert), cbID: UInt32(c.expected)
                            )
                        }
                    } else {
                        stillMissing += 1
                    }
                }
            } else {
                for u in unresolved {
                    let phys = logicalToPhysicalSlot[u.slot]
                    if expertSlotKeys[u.slot] != nil {
                        saveEvictedPhysicalSlotToL2(slot: u.slot, physicalSlot: phys)
                        expertSlotKeys[u.slot] = nil
                    }
                    let dest = slabBase.advanced(by: physicalSlabOffset(phys))
                    if prefetchPool.waitAndCopyIfReady(key: u.key, destination: dest, expectedBytes: u.expected) {
                        expertSlotKeys[u.slot] = u.key
                        if prof {
                            let wf: UInt8 = u.expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                            cp.updateRouteSlotFlags(
                                decodeToken: curTok, layer: layer, slotIndex: u.slotIndex,
                                orFlags: CausalRouteSlotRecord.flagPrefetchInFlight)
                            cp.record(
                                op: .nvmePrefetchConsumed,
                                flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | CausalEventFlags.nvmeClaimedWait | wf,
                                layer: layerU8, auxID: UInt32(u.key.expert), cbID: UInt32(u.expected)
                            )
                        }
                    } else {
                        stillMissing += 1
                    }
                }
            }
            return stillMissing
        }
        return unresolved.count
    }

    /// Dispatches `HCWrite + MLPRead + Router` (Encoder 1), signals `routerReadyEvent`, and immediately
    /// dispatches `shared_expert` (Encoder 2) inside ONE command buffer so the GPU computes `shared_expert`
    /// while the CPU computes top-10 routing, LRU cache lookup, and MoE CB encoding in parallel.
    public func hcWriteReadRouterAndBeginSharedGPU(
        layer: Int, attnOutBuf: MTLBuffer, topK: Int = 10
    ) throws -> (routes: [UnshardedRoute], sharedDispatched: Bool) {
        if Self.gpuProfilingEnabled || enableTimingLedger {
            let r = try hcWriteReadRouterRoutesGPU(layer: layer, attnOutBuf: attnOutBuf, topK: topK)
            return (r, false)
        }
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let h = try ensureDecodeMLPHandles(layer: layer)
        let weights = h.sharedWeights
        guard
            let command = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                ?? context.commandQueue.makeCommandBuffer(),
            let enc1 = context.makeDecodeComputeEncoder(command)
        else {
            throw DistributedBackendError.commandBufferCreationFailed
        }
        dispatchDenseGEMV(
            isBF16: h.attnInjectIsBF16, encoder: enc1,
            weights: h.attnInject, x: state.normedWide, y: scratchHCLogits,
            rows: configuration.hcStreams, cols: wide
        )
        MetalOps.dispatchHCWriteInjectLogits(
            context: context, encoder: enc1,
            wide: state.wideResidual, blockOut: attnOutBuf,
            logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
            streams: configuration.hcStreams
        )
        MetalOps.dispatchHCGroupedRMSNorm(
            context: context, encoder: enc1,
            wide: state.wideResidual, gammaBF16: h.mlpNorm, out: state.normedWide,
            hiddenDim: configuration.hiddenDim, roundToFP16: false
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc1,
            tiles: h.mlpDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide
        )
        MetalOps.dispatchHCSiLUScaleFP16(
            context: context, encoder: enc1,
            data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc1,
            tiles: h.mlpUp, x: scratchHCDown, y: scratchHCMixed,
            rows: wide, cols: configuration.hcLowRank
        )
        MetalOps.dispatchHCReadMixFP16(
            context: context, encoder: enc1,
            normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
            hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
        )
        dispatchDenseGEMV(
            isBF16: h.routerIsBF16, encoder: enc1,
            weights: h.routerWeight, x: scratchHCOut, y: scratchRouterOut,
            rows: 512, cols: configuration.hiddenDim, xIsExactFP16: true
        )
        enc1.endEncoding()

        let rTicket = context.encodeRouterReadySignal(into: command)

        guard let enc2 = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        dispatchSharedGateUpScalar(
            weights: weights, encoder: enc2,
            x: scratchHCOut, y: scratchSharedGateUpScalar, xIsExactFP16: true
        )
        MetalOps.dispatchSharedSwiGLUFP16(
            context: context, encoder: enc2,
            gate: scratchSharedGateUpScalar, gateOffset: 0,
            up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
            out: scratchSharedHidden, count: weights.channels
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc2,
            tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
            rows: configuration.hiddenDim, cols: weights.channels
        )
        MetalOps.dispatchSharedScalarScale(
            context: context, encoder: enc2,
            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
            logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
        )
        enc2.endEncoding()
        let cpFused = CausalProfiler.shared
        let profFused = cpFused.enabled && cpFused.currentDecodeToken != 0xFFFF_FFFF
        let layerFusedU8 = UInt8(truncatingIfNeeded: layer)
        let cbIDFused = profFused ? context.attachCausalGPUExecutionProbe(command, hwOp: .gpuSharedHWExec, layer: layerFusedU8) : 0
        if profFused { cpFused.record(op: .gpuRouterSubmit, flags: CausalEventFlags.instant, layer: layerFusedU8, cbID: cbIDFused) }
        command.commit()

        context.waitRouterTicket(rTicket, fallbackCommandBuffer: command)
        if profFused {
            cpFused.record(op: .gpuRouterUsable, flags: CausalEventFlags.instant, layer: layerFusedU8, cbID: cbIDFused)
            cpFused.record(op: .cpuRouteSelect, flags: CausalEventFlags.start, layer: layerFusedU8)
        }
        let ptr = scratchRouterOut.contents().assumingMemoryBound(to: Float.self)
        let routes = try UnshardedMath.routeFromPointer(ptr, count: 512, topK: topK)
        if profFused { cpFused.record(op: .cpuRouteSelect, flags: CausalEventFlags.end, layer: layerFusedU8) }
        return (routes, true)
    }

    private func encodeHCWriteReadRouterGPU(
        layer: Int, attnOutBuf: MTLBuffer
    ) throws {
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let h = try ensureDecodeMLPHandles(layer: layer)
        let injectWeight = h.attnInject
        let injectIsBF16 = h.attnInjectIsBF16
        let mlpNorm = h.mlpNorm
        let downWeight = h.mlpDown
        let upWeight = h.mlpUp
        let routerWeight = h.routerWeight
        let routerIsBF16 = h.routerIsBF16
        try gpu("hc.write_read_router") { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            dispatchDenseGEMV(
                isBF16: injectIsBF16, encoder: enc,
                weights: injectWeight, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            MetalOps.dispatchHCWriteInjectLogits(
                context: context, encoder: enc,
                wide: state.wideResidual, blockOut: attnOutBuf,
                logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: mlpNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: false
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: downWeight, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide
            )
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: upWeight, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
            dispatchDenseGEMV(
                isBF16: routerIsBF16, encoder: enc,
                weights: routerWeight, x: scratchHCOut, y: scratchRouterOut,
                rows: 512, cols: configuration.hiddenDim
            )
            enc.endEncoding()
        }
    }

    public func hcWriteReadRouterBatch(
        layer: Int,
        residuals: [[Float16]],
        attnNormalized: [[Float]],
        attnBlockOutputs: [[Float]]
    ) throws -> [(attentionResidual: [Float16], mlpRead: DistributedHCRead, routerLogits: [Float])] {
        let batchSize = residuals.count
        guard batchSize > 0, batchSize <= Self.maxBatchTokens,
            attnNormalized.count == batchSize, attnBlockOutputs.count == batchSize
        else {
            throw DistributedBackendError.invalidShape("hcWriteReadRouterBatch")
        }
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let attnPrefix = try hcPrefix(layer: layer, phase: .attention)
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let mlpNorm = try bf16Buffer(named: mlpPrefix + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let downWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let upWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let injectRecord = try denseWeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "batch block inject weight"
        )
        let injectWeight = injectRecord.buffer
        let injectIsBF16 = injectRecord.isBF16
        let routerRecord = try denseWeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: 512 * (configuration.hiddenDim / 64) * 68,
            label: "batch router"
        )
        let routerWeight = routerRecord.buffer
        let routerIsBF16 = routerRecord.isBF16

        let pb = try ensurePrefillBatchScratchBuffers()
        let wideBuf = pb.wide
        let attnNormBuf = pb.attnNorm
        let blockOutBuf = pb.blockOut
        let logitsBuf = pb.logits
        let mlpNormBuf = pb.mlpNorm
        let downBuf = pb.down
        let mixedBuf = pb.mixed
        let hcOutBuf = pb.hcOut
        let routerOutBuf = pb.routerOut

        let widePtr = wideBuf.contents().bindMemory(to: Float.self, capacity: batchSize * wide)
        let anPtr = attnNormBuf.contents().bindMemory(to: Float.self, capacity: batchSize * wide)
        let boPtr = blockOutBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        for t in 0..<batchSize {
            let wBase = t * wide
            for i in 0..<wide {
                widePtr[wBase + i] = Float(residuals[t][i])
                anPtr[wBase + i] = Float(Float16(attnNormalized[t][i]))
            }
            let dBase = t * configuration.hiddenDim
            for i in 0..<configuration.hiddenDim {
                boPtr[dBase + i] = attnBlockOutputs[t][i]
            }
        }

        let aneProfile = ProcessInfo.processInfo.environment["TTDD_ANE_SPLIT_PROFILE"] == "1"
        if anePrefillActive && anePrefillRegistry != nil && !aneHybridCompactHC {
            try gpu("hc.write_read_batch") { command in
                try encodeDenseGEMM(
                    isBF16: injectIsBF16, commandBuffer: command,
                    weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                    rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCWriteInjectLogitsBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                )
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: batchSize, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: downWeight, x: mlpNormBuf, y: downBuf,
                    rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: command,
                    data: downBuf, count: batchSize * configuration.hcLowRank, streams: configuration.hcStreams
                )
            }
            let downValues = floats(downBuf, count: batchSize * configuration.hcLowRank)
            let downInputs = (0..<batchSize).map { token in
                Array(downValues[token * configuration.hcLowRank..<(token + 1) * configuration.hcLowRank])
            }
            let upOutput = try aneHCUpBatch(
                layer: layer, stage: .hcMLPUp,
                inputs: downInputs
            )
            try copy(upOutput.flatMap { $0 }.map(Float.init), to: mixedBuf)
            try gpu("hc.read_mix") { command in
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: command,
                    normalized: mlpNormBuf, mixed: mixedBuf, out: hcOutBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                )
            }
            let hcValues = floats(hcOutBuf, count: batchSize * configuration.hiddenDim)
            let hcInputs = (0..<batchSize).map { token in
                Array(hcValues[token * configuration.hiddenDim..<(token + 1) * configuration.hiddenDim])
            }
            let routerOutput = try aneProjectBatch(
                layer: layer, stage: .moeRouterGate,
                inputs: hcInputs
            )
            try copy(routerOutput.flatMap { $0 }.map(Float.init), to: routerOutBuf)
        } else if anePrefillActive,
            let aneSplit = anePrefillSplitRouter,
            batchSize <= ANEPrefillSplitRouterEngine.batchCapacity,
            anePrefillBatchBandwidthBudgetAllows()
        {
            let p0 = DispatchTime.now().uptimeNanoseconds
            try gpu("hc.write_down_batch") { command in
                try encodeDenseGEMM(
                    isBF16: injectIsBF16, commandBuffer: command,
                    weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                    rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCWriteInjectLogitsBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                )
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: batchSize, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: downWeight, x: mlpNormBuf, y: downBuf,
                    rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: command,
                    data: downBuf, count: batchSize * configuration.hcLowRank, streams: configuration.hcStreams
                )
            }
            let p1 = DispatchTime.now().uptimeNanoseconds
            let dPtr = UnsafePointer(downBuf.contents().assumingMemoryBound(to: Float.self))
            let mixedPtr = mixedBuf.contents().assumingMemoryBound(to: Float.self)
            try aneSplit.executeHCUp(
                layer: layer, batchSize: batchSize, downPtr: dPtr, mixedOut: mixedPtr
            )
            let p2 = DispatchTime.now().uptimeNanoseconds
            try gpu("hc.read_mix") { command in
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: command,
                    normalized: mlpNormBuf, mixed: mixedBuf, out: hcOutBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                )
            }
            let p3 = DispatchTime.now().uptimeNanoseconds
            let hPtr = UnsafePointer(hcOutBuf.contents().assumingMemoryBound(to: Float.self))
            let routerPtr = routerOutBuf.contents().assumingMemoryBound(to: Float.self)
            try aneSplit.executeRouter(
                layer: layer, batchSize: batchSize, hcOutPtr: hPtr, logitsOut: routerPtr
            )
            let p4 = DispatchTime.now().uptimeNanoseconds
            if aneProfile {
                print(
                    String(
                        format: "[ANE-SPLIT-PROFILE layer=%d batch=%d down=%.3f up=%.3f readmix=%.3f router=%.3f total=%.3f",
                        layer, batchSize,
                        Double(p1 - p0) / 1_000_000.0,
                        Double(p2 - p1) / 1_000_000.0,
                        Double(p3 - p2) / 1_000_000.0,
                        Double(p4 - p3) / 1_000_000.0,
                        Double(p4 - p0) / 1_000_000.0
                    )
                )
                fflush(stdout)
            }
        } else if anePrefillActive,
            let aneBatch = anePrefillBatchRouter,
            batchSize <= ANEPrefillBatchRouterEngine.batchCapacity,
            anePrefillBatchBandwidthBudgetAllows()
        {
            if ANEPrefillBatchRouterEngine.strictExactMetalParity {
                // Parallel ANE+Metal co-execution: 16-core M2 ANE executes B=64 conv projections concurrently
                // with Metal inline-Q8 GEMMs, preserving 0.0-ULP exact Q8 trajectory!
                try gpu("hc.write_down_batch") { command in
                    try encodeDenseGEMM(
                        isBF16: injectIsBF16, commandBuffer: command,
                        weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                        rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                    )
                    try MetalOps.encodeHCWriteInjectLogitsBatch(
                        context: context, commandBuffer: command,
                        wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                    )
                    try MetalOps.encodeHCGroupedRMSNormBatch(
                        context: context, commandBuffer: command,
                        wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                        batchSize: batchSize, roundToFP16: true
                    )
                    try MetalOps.encodeInlineQ8GEMM(
                        context: context, commandBuffer: command,
                        tiles: downWeight, x: mlpNormBuf, y: downBuf,
                        rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
                    )
                    try MetalOps.encodeHCSiLUScaleFP16(
                        context: context, commandBuffer: command,
                        data: downBuf, count: batchSize * configuration.hcLowRank, streams: configuration.hcStreams
                    )
                }
                let dPtr = UnsafePointer(downBuf.contents().assumingMemoryBound(to: Float.self))
                let nPtr = UnsafePointer(mlpNormBuf.contents().assumingMemoryBound(to: Float.self))
                let hPtr = hcOutBuf.contents().assumingMemoryBound(to: Float.self)
                let rPtr = routerOutBuf.contents().assumingMemoryBound(to: Float.self)
                try gpu(
                    "hc.up_router_batch",
                    whileWaiting: {
                        try aneBatch.executeBatch(
                            layer: layer, batchSize: batchSize,
                            downPtr: dPtr, mlpNormPtr: nPtr, hcOutPtr: hPtr, routerOutPtr: rPtr
                        )
                    },
                    encode: { command in
                        try MetalOps.encodeInlineQ8GEMM(
                            context: context, commandBuffer: command,
                            tiles: upWeight, x: downBuf, y: mixedBuf,
                            rows: wide, cols: configuration.hcLowRank, tokenCount: batchSize
                        )
                        try MetalOps.encodeHCReadMixFP16Batch(
                            context: context, commandBuffer: command,
                            normalized: mlpNormBuf, mixed: mixedBuf, out: hcOutBuf,
                            hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                        )
                        try encodeDenseGEMM(
                            isBF16: routerIsBF16, commandBuffer: command,
                            weights: routerWeight, x: hcOutBuf, y: routerOutBuf,
                            rows: 512, cols: configuration.hiddenDim, tokenCount: batchSize
                        )
                    }
                )
            } else {
                try gpu("hc.write_down_batch") { command in
                    try encodeDenseGEMM(
                        isBF16: injectIsBF16, commandBuffer: command,
                        weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                        rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                    )
                    try MetalOps.encodeHCWriteInjectLogitsBatch(
                        context: context, commandBuffer: command,
                        wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                    )
                    try MetalOps.encodeHCGroupedRMSNormBatch(
                        context: context, commandBuffer: command,
                        wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                        batchSize: batchSize, roundToFP16: true
                    )
                    try MetalOps.encodeInlineQ8GEMM(
                        context: context, commandBuffer: command,
                        tiles: downWeight, x: mlpNormBuf, y: downBuf,
                        rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
                    )
                    try MetalOps.encodeHCSiLUScaleFP16(
                        context: context, commandBuffer: command,
                        data: downBuf, count: batchSize * configuration.hcLowRank, streams: configuration.hcStreams
                    )
                }
                let dPtr = UnsafePointer(downBuf.contents().assumingMemoryBound(to: Float.self))
                let nPtr = UnsafePointer(mlpNormBuf.contents().assumingMemoryBound(to: Float.self))
                let hPtr = hcOutBuf.contents().assumingMemoryBound(to: Float.self)
                let rPtr = routerOutBuf.contents().assumingMemoryBound(to: Float.self)
                try aneBatch.executeBatch(
                    layer: layer,
                    batchSize: batchSize,
                    downPtr: dPtr,
                    mlpNormPtr: nPtr,
                    hcOutPtr: hPtr,
                    routerOutPtr: rPtr
                )
            }
        } else {
            let p0 = DispatchTime.now().uptimeNanoseconds
            try gpu("hc.write_read_router_batch") { command in
                try encodeDenseGEMM(
                    isBF16: injectIsBF16, commandBuffer: command,
                    weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                    rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCWriteInjectLogitsBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
                )
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: command,
                    wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: batchSize, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: downWeight, x: mlpNormBuf, y: downBuf,
                    rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: command,
                    data: downBuf, count: batchSize * configuration.hcLowRank, streams: configuration.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: upWeight, x: downBuf, y: mixedBuf,
                    rows: wide, cols: configuration.hcLowRank, tokenCount: batchSize
                )
                for t in 0..<batchSize {
                    try MetalOps.encodeHCReadMixFP16(
                        context: context, commandBuffer: command,
                        normalized: mlpNormBuf, normalizedOffset: t * wide * 4,
                        mixed: mixedBuf, mixedOffset: t * wide * 4,
                        out: hcOutBuf, outOffset: t * configuration.hiddenDim * 4,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                }
                try encodeDenseGEMM(
                    isBF16: routerIsBF16, commandBuffer: command,
                    weights: routerWeight, x: hcOutBuf, y: routerOutBuf,
                    rows: 512, cols: configuration.hiddenDim, tokenCount: batchSize
                )
            }
            if aneProfile {
                let p1 = DispatchTime.now().uptimeNanoseconds
                print(
                    String(
                        format: "[ANE-HC-PROFILE layer=%d batch=%d hc_metal=%.3f",
                        layer, batchSize, Double(p1 - p0) / 1_000_000.0
                    )
                )
                fflush(stdout)
            }
        }

        let mnPtr = mlpNormBuf.contents().bindMemory(to: Float.self, capacity: batchSize * wide)
        let hoPtr = hcOutBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        let roPtr = routerOutBuf.contents().bindMemory(to: Float.self, capacity: batchSize * 512)
        return (0..<batchSize).map { t in
            let wBase = t * wide
            let attnRes = [Float16](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float16(widePtr[wBase + i]) }
                count = wide
            }
            let mlpNormed = [Float](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float(Float16(mnPtr[wBase + i])) }
                count = wide
            }
            let dBase = t * configuration.hiddenDim
            let mlpInput = [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim { buf[i] = hoPtr[dBase + i] }
                count = configuration.hiddenDim
            }
            let rBase = t * 512
            let rLogits = [Float](unsafeUninitializedCapacity: 512) { buf, count in
                for i in 0..<512 { buf[i] = roPtr[rBase + i] }
                count = 512
            }
            return (attnRes, DistributedHCRead(input: mlpInput, normalized: mlpNormed), rLogits)
        }
    }

    /// Runs router(layer+1) on the current layer's MLP input and returns its
    /// logits. Diagnostic/dump-only predictor measurement; it does not stage or
    /// consume experts.
    internal func prefillLookaheadLogits(targetLayer: Int, batchSize: Int) throws -> [[Float]] {
        guard targetLayer >= 0, targetLayer < 48,
            batchSize > 0, batchSize <= Self.maxBatchTokens
        else {
            throw DistributedBackendError.invalidShape("prefillLookaheadLogits")
        }
        let handles = try ensureDecodeMLPHandles(layer: targetLayer)
        let pb = try ensurePrefillBatchScratchBuffers()
        try gpu("prefill.lookahead_router") { command in
            try encodeDenseGEMM(
                isBF16: handles.routerIsBF16, commandBuffer: command,
                weights: handles.routerWeight, x: pb.hcOut, y: pb.routerOut,
                rows: 512, cols: configuration.hiddenDim, tokenCount: batchSize
            )
        }
        let pointer = pb.routerOut.contents().bindMemory(
            to: Float.self, capacity: batchSize * 512)
        return (0..<batchSize).map { token in
            let base = token * 512
            return (0..<512).map { Float(pointer[base + $0]) }
        }
    }

    // MARK: - Fused ANE/GPU token pipeline

    public var canUseFusedTokenPipeline: Bool {
        anePrefillBatchRouter != nil && !ANEPrefillBatchRouterEngine.strictExactMetalParity
    }

    public var fusedTokenPipelineBatchCapacity: Int {
        anePrefillBatchRouter != nil ? ANEPrefillBatchRouterEngine.batchCapacity : 0
    }

    public struct FusedPrefillHCDown: Sendable {
        public let attentionResiduals: [[Float16]]
        public let normalized: [[Float]]
    }

    public struct FusedPrefillHCGroup: Sendable {
        public let mlpInputs: [[Float]]
        public let routerLogits: [[Float]]
    }

    /// Pipelined fused-HC entry: run the GPU down projection for every token,
    /// then return the attention residuals and normalized MLP inputs. The
    /// per-token ANE work is launched later in token groups by
    /// `fusedPrefillHCGroup`, allowing it to overlap a GPU MoE group for the
    /// previous tokens.
    public func beginFusedPrefillHC(
        layer: Int,
        residuals: [[Float16]],
        attnNormalized: [[Float]],
        attnBlockOutputs: [[Float]]
    ) throws -> FusedPrefillHCDown {
        let batchSize = residuals.count
        guard batchSize > 0, batchSize <= Self.maxBatchTokens,
            attnNormalized.count == batchSize, attnBlockOutputs.count == batchSize
        else {
            throw DistributedBackendError.invalidShape("beginFusedPrefillHC")
        }
        guard anePrefillActive, let aneBatch = anePrefillBatchRouter,
            !ANEPrefillBatchRouterEngine.strictExactMetalParity,
            anePrefillBatchBandwidthBudgetAllows()
        else {
            throw ANEPrefillError.invalidInput
        }
        _ = aneBatch
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let attnPrefix = try hcPrefix(layer: layer, phase: .attention)
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let mlpNorm = try bf16Buffer(named: mlpPrefix + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let downWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let injectRecord = try denseWeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "batch block inject weight"
        )
        let injectWeight = injectRecord.buffer
        let injectIsBF16 = injectRecord.isBF16
        let pb = try ensurePrefillBatchScratchBuffers()
        let wideBuf = pb.wide
        let attnNormBuf = pb.attnNorm
        let blockOutBuf = pb.blockOut
        let logitsBuf = pb.logits
        let mlpNormBuf = pb.mlpNorm
        let downBuf = pb.down

        let widePtr = wideBuf.contents().bindMemory(to: Float.self, capacity: batchSize * wide)
        let anPtr = attnNormBuf.contents().bindMemory(to: Float.self, capacity: batchSize * wide)
        let boPtr = blockOutBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        for t in 0..<batchSize {
            let wBase = t * wide
            for i in 0..<wide {
                widePtr[wBase + i] = Float(residuals[t][i])
                anPtr[wBase + i] = Float(Float16(attnNormalized[t][i]))
            }
            let dBase = t * configuration.hiddenDim
            for i in 0..<configuration.hiddenDim {
                boPtr[dBase + i] = attnBlockOutputs[t][i]
            }
        }
        try gpu("hc.write_down_batch") { command in
            try encodeDenseGEMM(
                isBF16: injectIsBF16, commandBuffer: command,
                weights: injectWeight, x: attnNormBuf, y: logitsBuf,
                rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
            )
            try MetalOps.encodeHCWriteInjectLogitsBatch(
                context: context, commandBuffer: command,
                wide: wideBuf, blockOut: blockOutBuf, logits: logitsBuf,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, batchSize: batchSize
            )
            try MetalOps.encodeHCGroupedRMSNormBatch(
                context: context, commandBuffer: command,
                wide: wideBuf, gammaBF16: mlpNorm, out: mlpNormBuf,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                batchSize: batchSize, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: downWeight, x: mlpNormBuf, y: downBuf,
                rows: configuration.hcLowRank, cols: wide, tokenCount: batchSize
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: command,
                data: downBuf, count: batchSize * configuration.hcLowRank,
                streams: configuration.hcStreams
            )
        }
        let wideValues = floats(wideBuf, count: batchSize * wide)
        let normValues = floats(mlpNormBuf, count: batchSize * wide)
        let residualsOut = (0..<batchSize).map { t in
            let base = t * wide
            return [Float16](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float16(wideValues[base + i]) }
                count = wide
            }
        }
        let normalized = (0..<batchSize).map { t in
            let base = t * wide
            return [Float](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float(Float16(normValues[base + i])) }
                count = wide
            }
        }
        return FusedPrefillHCDown(attentionResiduals: residualsOut, normalized: normalized)
    }

    /// Run the ANE fused HC-up/read-mix/router for one token group. This reads
    /// the buffers prepared by `beginFusedPrefillHC` and does not touch any GPU
    /// command queue, so it can overlap a GPU MoE group for earlier tokens.
    public func fusedPrefillHCGroup(
        layer: Int, start: Int, count: Int
    ) throws -> FusedPrefillHCGroup {
        guard anePrefillActive, let engine = anePrefillBatchRouter,
            !ANEPrefillBatchRouterEngine.strictExactMetalParity,
            count > 0, count <= ANEPrefillBatchRouterEngine.batchCapacity,
            start >= 0, start + count <= Self.maxBatchTokens,
            let pb = prefillBatchScratchBuffers
        else {
            throw ANEPrefillError.invalidInput
        }
        let downBuf = pb.down
        let normBuf = pb.mlpNorm
        let downPtr = UnsafePointer(
            downBuf.contents().assumingMemoryBound(to: Float.self)
        ).advanced(by: start * configuration.hcLowRank)
        let normPtr = UnsafePointer(
            normBuf.contents().assumingMemoryBound(to: Float.self)
        ).advanced(by: start * configuration.hcStreams * configuration.hiddenDim)
        var hcOut = [Float](repeating: 0, count: count * configuration.hiddenDim)
        var router = [Float](repeating: 0, count: count * 512)
        try hcOut.withUnsafeMutableBufferPointer { hcBuffer in
            try router.withUnsafeMutableBufferPointer { routerBuffer in
                guard let hcBase = hcBuffer.baseAddress, let routerBase = routerBuffer.baseAddress else {
                    throw DistributedBackendError.invalidShape("empty fused prefill HC buffer")
                }
                try engine.executeBatch(
                    layer: layer,
                    batchSize: count,
                    downPtr: downPtr,
                    mlpNormPtr: normPtr,
                    hcOutPtr: hcBase,
                    routerOutPtr: routerBase
                )
            }
        }
        let hidden = configuration.hiddenDim
        let inputs = (0..<count).map { t in
            Array(hcOut[t * hidden..<(t + 1) * hidden])
        }
        let logits = (0..<count).map { t in
            Array(router[t * 512..<(t + 1) * 512])
        }
        return FusedPrefillHCGroup(mlpInputs: inputs, routerLogits: logits)
    }

    /// Install the group currently in the down/normalized buffers (written by
    /// `beginFusedPrefillHC` into offset zero) without predicting. A GPU down
    /// for the following group may then run while this group's ANE prediction
    /// executes.
    public func prepareFusedPrefillHCGroup(layer: Int, count: Int) throws {
        guard anePrefillActive, let engine = anePrefillBatchRouter,
            !ANEPrefillBatchRouterEngine.strictExactMetalParity,
            count > 0, count <= ANEPrefillBatchRouterEngine.batchCapacity,
            let pb = prefillBatchScratchBuffers
        else {
            throw ANEPrefillError.invalidInput
        }
        let downPtr = UnsafePointer(
            pb.down.contents().assumingMemoryBound(to: Float.self)
        )
        let normPtr = UnsafePointer(
            pb.mlpNorm.contents().assumingMemoryBound(to: Float.self)
        )
        try engine.prepareBatch(
            layer: layer, batchSize: count, downPtr: downPtr, mlpNormPtr: normPtr
        )
    }

    /// Offload the GPU's HC up/read-mix/router work for the first `count`
    /// tokens of the batch. The GPU HC-down for the full batch must already
    /// have populated down/normalized. This is the GPU side of a configurable
    /// ANE:GPU token split; it is not the ANE-required production placement.
    public func executeGPUFusedHCGroup(
        layer: Int, count: Int
    ) throws -> FusedPrefillHCGroup {
        guard count > 0, count <= Self.maxBatchTokens,
            let pb = prefillBatchScratchBuffers
        else {
            throw ANEPrefillError.invalidInput
        }
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let upWeight = try q8WeightBuffer(
            named: mlpPrefix + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let routerRecord = try denseWeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: 512 * (configuration.hiddenDim / 64) * 68,
            label: "batch router"
        )
        let routerWeight = routerRecord.buffer
        let routerIsBF16 = routerRecord.isBF16
        let downBuf = pb.down
        let mlpNormBuf = pb.mlpNorm
        let mixedBuf = pb.mixed
        let hcOutBuf = pb.hcOut
        let routerOutBuf = pb.routerOut
        try gpu("hc.gpu_up_router_group") { command in
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: upWeight, x: downBuf, y: mixedBuf,
                rows: wide, cols: configuration.hcLowRank, tokenCount: count
            )
            try MetalOps.encodeHCReadMixFP16Batch(
                context: context, commandBuffer: command,
                normalized: mlpNormBuf, mixed: mixedBuf, out: hcOutBuf,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                batchSize: count
            )
            try encodeDenseGEMM(
                isBF16: routerIsBF16, commandBuffer: command,
                weights: routerWeight, x: hcOutBuf, y: routerOutBuf,
                rows: 512, cols: configuration.hiddenDim, tokenCount: count
            )
        }
        let hidden = configuration.hiddenDim
        let hcPtr = UnsafePointer(
            hcOutBuf.contents().assumingMemoryBound(to: Float.self)
        )
        let routerPtr = UnsafePointer(
            routerOutBuf.contents().assumingMemoryBound(to: Float.self)
        )
        return FusedPrefillHCGroup(
            mlpInputs: (0..<count).map { t in
                let base = t * hidden
                return (0..<hidden).map { hcPtr[base + $0] }
            },
            routerLogits: (0..<count).map { t in
                let base = t * 512
                return (0..<512).map { routerPtr[base + $0] }
            }
        )
    }

    public func executePreparedFusedPrefillHCGroup(
        layer: Int, count: Int
    ) throws -> FusedPrefillHCGroup {
        guard anePrefillActive, let engine = anePrefillBatchRouter,
            !ANEPrefillBatchRouterEngine.strictExactMetalParity,
            count > 0, count <= ANEPrefillBatchRouterEngine.batchCapacity
        else {
            throw ANEPrefillError.invalidInput
        }
        var hcOut = [Float](repeating: 0, count: count * configuration.hiddenDim)
        var router = [Float](repeating: 0, count: count * 512)
        try hcOut.withUnsafeMutableBufferPointer { hcBuffer in
            try router.withUnsafeMutableBufferPointer { routerBuffer in
                guard let hcBase = hcBuffer.baseAddress, let routerBase = routerBuffer.baseAddress else {
                    throw DistributedBackendError.invalidShape("empty prepared prefill HC buffer")
                }
                try engine.executePreparedBatch(
                    layer: layer,
                    batchSize: count,
                    hcOutPtr: hcBase,
                    routerOutPtr: routerBase
                )
            }
        }
        let hidden = configuration.hiddenDim
        return FusedPrefillHCGroup(
            mlpInputs: (0..<count).map { t in
                Array(hcOut[t * hidden..<(t + 1) * hidden])
            },
            routerLogits: (0..<count).map { t in
                Array(router[t * 512..<(t + 1) * 512])
            }
        )
    }

    public func routedAndSharedPartial(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice], sharedSlice: ExpertSlice
    ) throws -> [Float] {
        guard !slices.isEmpty, slices.count <= 10,
            input.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("routedAndSharedPartial") }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                    channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                    routingWeight: routed.route.weight
                ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        let inDst = state.blockIn.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        for i in 0..<configuration.hiddenDim { inDst[i] = Float(Float16(input[i])) }
        descriptors.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: scratchMoEDescriptors.contents(), count: raw.count).copyMemory(from: raw)
        }
        try gpu("moe.routed_and_shared") { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchFusedSlicedMoE(
                context: context, encoder: enc,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: state.blockIn, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                expertBits: expertBits, planarQ4: isPlanarQ4
            )
            dispatchSharedGateUpScalar(
                weights: weights, encoder: enc,
                x: state.blockIn, y: scratchSharedGateUpScalar
            )
            MetalOps.dispatchSharedSwiGLUFP16(
                context: context, encoder: enc,
                gate: scratchSharedGateUpScalar, gateOffset: 0,
                up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                out: scratchSharedHidden, count: weights.channels
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                rows: configuration.hiddenDim, cols: weights.channels
            )
            MetalOps.dispatchSharedScalarScale(
                context: context, encoder: enc,
                data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
            )
            MetalOps.dispatchAddInplaceF32(
                context: context, encoder: enc,
                dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
            )
            enc.endEncoding()
        }
        return floats(state.moePartialOut, count: configuration.hiddenDim)
    }

    /// POC schedule: route the GPU MoE, overlap fused ANE shared gate/up/scalar
    /// while the GPU executes routed experts, then continue the same command
    /// buffer with shared SwiGLU/down after the ANE result is copied in.
    internal func routedAndSharedPartialANEGateUp(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice], sharedSlice: ExpertSlice,
        event: MTLSharedEvent,
        aneGateUp: () async throws -> [Float]
    ) async throws -> [Float] {
        guard !slices.isEmpty, slices.count <= 10,
            input.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("routedAndSharedPartialANEGateUp") }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                    channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                    routingWeight: routed.route.weight
                ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        let inDst = state.blockIn.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        for i in 0..<configuration.hiddenDim { inDst[i] = Float(Float16(input[i])) }
        descriptors.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: scratchMoEDescriptors.contents(), count: raw.count).copyMemory(from: raw)
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw DistributedBackendError.commandBufferCreationFailed
        }
        let eventValue = event.signaledValue + 1
        guard let enc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        MetalOps.dispatchFusedSlicedMoE(
            context: context, encoder: enc,
            slab: expertSlab, descriptors: scratchMoEDescriptors,
            numSlots: slices.count, maxChannelCount: maximumChannels,
            x: state.blockIn, hidden: state.moeHidden,
            outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
            expertBits: expertBits, planarQ4: isPlanarQ4
        )
        enc.endEncoding()
        command.encodeWaitForEvent(event, value: eventValue)
        guard let enc2 = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        MetalOps.dispatchSharedSwiGLUFP16(
            context: context, encoder: enc2,
            gate: scratchSharedGateUpScalar, gateOffset: 0,
            up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
            out: scratchSharedHidden, count: weights.channels
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc2,
            tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
            rows: configuration.hiddenDim, cols: weights.channels
        )
        MetalOps.dispatchSharedScalarScale(
            context: context, encoder: enc2,
            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
            logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
        )
        MetalOps.dispatchAddInplaceF32(
            context: context, encoder: enc2,
            dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
        )
        enc2.endEncoding()
        command.commit()

        let ane: [Float]
        do {
            ane = try await aneGateUp()
        } catch {
            event.signaledValue = eventValue
            await command.completed()
            throw error
        }
        guard ane.count == 2 * weights.channels + 1 else {
            event.signaledValue = eventValue
            await command.completed()
            throw DistributedBackendError.invalidShape("routedAndSharedPartialANEGateUp output")
        }
        let shared = scratchSharedGateUpScalar.contents().bindMemory(
            to: Float.self, capacity: 2 * weights.channels + 1
        )
        for i in 0..<(2 * weights.channels + 1) { shared[i] = ane[i] }
        event.signaledValue = eventValue
        await command.completed()
        guard command.status == .completed else {
            throw MetalBackendError.commandBufferFailed(
                command.error?.localizedDescription ?? "status=\(command.status.rawValue)"
            )
        }
        return floats(state.moePartialOut, count: configuration.hiddenDim)
    }

    public func beginSharedPartial(
        layer: Int, input: [Float], sharedSlice: ExpertSlice
    ) throws -> MTLCommandBuffer {
        guard input.count == configuration.hiddenDim else {
            throw DistributedBackendError.invalidShape("beginSharedPartial")
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        let inDst = state.blockIn.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        for i in 0..<configuration.hiddenDim { inDst[i] = Float(Float16(input[i])) }
        guard let command = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(command)
        else {
            throw MetalBackendError.encoderCreationFailed
        }
        dispatchSharedGateUpScalar(
            weights: weights, encoder: enc,
            x: state.blockIn, y: scratchSharedGateUpScalar
        )
        MetalOps.dispatchSharedSwiGLUFP16(
            context: context, encoder: enc,
            gate: scratchSharedGateUpScalar, gateOffset: 0,
            up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
            out: scratchSharedHidden, count: weights.channels
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
            rows: configuration.hiddenDim, cols: weights.channels
        )
        MetalOps.dispatchSharedScalarScale(
            context: context, encoder: enc,
            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
            logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
        )
        enc.endEncoding()
        command.commit()
        return command
    }

    public func finishRoutedWithPendingShared(
        layer: Int, slices: [DistributedRoutedSlice], pendingShared: MTLCommandBuffer
    ) throws -> [Float] {
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("finishRoutedWithPendingShared")
        }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                    channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                    routingWeight: routed.route.weight
                ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        descriptors.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: scratchMoEDescriptors.contents(), count: raw.count).copyMemory(from: raw)
        }
        try gpu("moe.routed_overlapped") { command in
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: command,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: state.blockIn, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                expertBits: expertBits, planarQ4: isPlanarQ4
            )
        }
        pendingShared.waitUntilCompleted()
        if let error = pendingShared.error { throw error }
        guard pendingShared.status == .completed else {
            throw DistributedBackendError.gpuExecutionFailed("shared status=\(pendingShared.status.rawValue)")
        }
        if Self.gpuProfilingEnabled {
            let start = pendingShared.gpuStartTime, end = pendingShared.gpuEndTime
            let gNs = start > 0 && end >= start ? UInt64((end - start) * 1_000_000_000) : 0
            var entry = gpuProfileEntries["shared.overlapped"] ?? DistributedGPUProfileEntry()
            entry.calls += 1
            entry.gpuNanoseconds &+= gNs
            gpuProfileEntries["shared.overlapped"] = entry
        }
        let rPtr = state.moePartialOut.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        let sPtr = scratchSharedDown.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
            for i in 0..<configuration.hiddenDim { buf[i] = rPtr[i] + sPtr[i] }
            count = configuration.hiddenDim
        }
    }

    public func beginSharedPartialGPU(
        layer: Int, sharedSlice: ExpertSlice
    ) throws -> MTLCommandBuffer {
        _ = try drainPendingClaimedIO()
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard let command = context.commandQueue.makeCommandBuffer(),
            let enc = context.makeDecodeComputeEncoder(command)
        else {
            throw MetalBackendError.encoderCreationFailed
        }
        dispatchSharedGateUpScalar(
            weights: weights, encoder: enc,
            x: scratchHCOut, y: scratchSharedGateUpScalar
        )
        MetalOps.dispatchSharedSwiGLUFP16(
            context: context, encoder: enc,
            gate: scratchSharedGateUpScalar, gateOffset: 0,
            up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
            out: scratchSharedHidden, count: weights.channels
        )
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
            rows: configuration.hiddenDim, cols: weights.channels
        )
        MetalOps.dispatchSharedScalarScale(
            context: context, encoder: enc,
            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
            logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
        )
        enc.endEncoding()
        command.commit()
        return command
    }

    public func finishRoutedWithPendingSharedGPU(
        layer: Int, slices: [DistributedRoutedSlice], pendingShared: MTLCommandBuffer
    ) throws -> [Float] {
        _ = try drainPendingClaimedIO()
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("finishRoutedWithPendingSharedGPU")
        }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                    channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                    routingWeight: routed.route.weight
                ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        descriptors.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: scratchMoEDescriptors.contents(), count: raw.count).copyMemory(from: raw)
        }
        try gpu("moe.routed_overlapped") { command in
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: command,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: scratchHCOut, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                expertBits: expertBits, planarQ4: isPlanarQ4
            )
        }
        pendingShared.waitUntilCompleted()
        if let error = pendingShared.error { throw error }
        guard pendingShared.status == .completed else {
            throw DistributedBackendError.gpuExecutionFailed("shared status=\(pendingShared.status.rawValue)")
        }
        if Self.gpuProfilingEnabled {
            let start = pendingShared.gpuStartTime, end = pendingShared.gpuEndTime
            let gNs = start > 0 && end >= start ? UInt64((end - start) * 1_000_000_000) : 0
            var entry = gpuProfileEntries["shared.overlapped"] ?? DistributedGPUProfileEntry()
            entry.calls += 1
            entry.gpuNanoseconds &+= gNs
            gpuProfileEntries["shared.overlapped"] = entry
        }
        let rPtr = state.moePartialOut.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        let sPtr = scratchSharedDown.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
            for i in 0..<configuration.hiddenDim { buf[i] = rPtr[i] + sPtr[i] }
            count = configuration.hiddenDim
        }
    }

    public func routedAndSharedPartialGPU(
        layer: Int, slices: [DistributedRoutedSlice], sharedSlice: ExpertSlice
    ) throws -> [Float] {
        var unusedSpec: (cb: MTLCommandBuffer, ticket: UInt64)? = nil
        let outBuf = try routedAndSharedPartialGPUBuffer(
            layer: layer, slices: slices, sharedSlice: sharedSlice, outAsyncSpecProbe: &unusedSpec
        )
        return floats(outBuf, count: configuration.hiddenDim)
    }

    public var prefetchCancelledTelemetry: Int {
        prefetchPool.cancelledCount
    }

    public func clearPrefetchPool() {
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        prefetchLaunchQueue.sync {}
        prefetchPool.clearAll()
    }

    /// Cancels/drains every pre-committed speculative command buffer held by
    /// the backend. Metal has no command-buffer cancel API, so any committed
    /// buffer is released by satisfying its remaining host tickets and then
    /// awaited; uncommitted buffers are simply dropped (rolling back any
    /// encode-time PLE history index flip). Pending claimed I/O is
    /// also drained so no reader can outlive a reset/restore.
    public func discardPendingPrecommittedCommandBuffers() {
        _ = try? drainPendingClaimedIO()
        let pendingFused = additionalState.pendingFusedPLEAndGDN1CB
        let fusedPLEAdvanced = additionalState.pendingFusedPLEStateAdvanced
        let pendingLayer = additionalState.pendingPreCommittedLayer1
        let pendingChunk = additionalState.pendingDecodeMegaChunk1
        additionalState.pendingFusedPLEAndGDN1CB = nil
        additionalState.pendingFusedPLEStateAdvanced = false
        additionalState.pendingPreCommittedLayer1 = nil
        additionalState.pendingDecodeMegaChunk1 = nil
        if fusedPLEAdvanced, let pendingFused, pendingFused.status == .notEnqueued {
            additionalState.pleState.advance()
        }

        var maxHostTicket: UInt64 = 0
        if let pendingLayer, pendingLayer.commandBuffer.status != .notEnqueued {
            maxHostTicket = max(
                maxHostTicket, pendingLayer.hostAttnReady, pendingLayer.hostRouterReady
            )
        }
        if let pendingChunk, pendingChunk.commandBuffer.status != .notEnqueued {
            for ticket in pendingChunk.layers {
                maxHostTicket = max(
                    maxHostTicket, ticket.hostAttnReady, ticket.hostRouterReady,
                    ticket.hostMoE1Ready, ticket.hostMoE2Ready
                )
            }
        }
        if maxHostTicket > 0 {
            context.signalHostToGPU(maxHostTicket)
        }
        if let pendingFused, pendingFused.status != .notEnqueued {
            pendingFused.waitUntilCompleted()
        }
        if let pendingLayer, pendingLayer.commandBuffer.status != .notEnqueued {
            pendingLayer.commandBuffer.waitUntilCompleted()
        }
        if let pendingChunk, pendingChunk.commandBuffer.status != .notEnqueued {
            pendingChunk.commandBuffer.waitUntilCompleted()
        }
    }

    public func harvestAsyncSpecProbeAndPrefetch(
        layer: Int, probe: (cb: MTLCommandBuffer, ticket: UInt64),
        cache: SynchronizedGlobalExpertCache
    ) throws {
        if Self.gpuProfilingEnabled {
            probe.cb.waitUntilCompleted()
            guard probe.cb.status == .completed else {
                throw MetalBackendError.commandBufferFailed(
                    probe.cb.error?.localizedDescription ?? "status=\(probe.cb.status.rawValue)"
                )
            }
            let s = probe.cb.gpuStartTime, e = probe.cb.gpuEndTime
            let gNs = s > 0 && e >= s ? UInt64((e - s) * 1_000_000_000) : 0
            var entry = gpuProfileEntries["spec.router_overlapped"] ?? DistributedGPUProfileEntry()
            entry.calls += 1
            entry.gpuNanoseconds &+= gNs
            gpuProfileEntries["spec.router_overlapped"] = entry
        } else {
            guard context.waitCompletionTicket(probe.ticket, fallbackCommandBuffer: probe.cb) else {
                throw MetalBackendError.commandBufferFailed(
                    probe.cb.error?.localizedDescription ?? "status=\(probe.cb.status.rawValue)"
                )
            }
        }
        launchAsyncLayerPrefetch(
            targetLayer: layer + 1, routerSlot: layer & 3,
            topK: Self.specRouterTopK,
            maxPerLayer: Self.specPrefetchMaxPerLayer,
            maxInFlight: Self.specPrefetchMaxInFlight,
            cache: cache
        )
        if Self.specRouterL2TopK > 0, layer + 2 < 48 {
            if Self.decodeLookaheadGPUEnabled {
                let logits = scratchSpecRouterOut.contents()
                    .assumingMemoryBound(to: Float.self)
                    .advanced(by: 8 * 512)
                submitDecodeLookaheadCandidates(
                    targetLayer: layer + 2, logitsPtr: UnsafePointer(logits),
                    topK: Self.specRouterL2TopK, maxNewReads: Self.decodeLookaheadMaxReads,
                    cache: cache)
            } else {
                launchAsyncLayerPrefetch(
                    targetLayer: layer + 2, routerSlot: 8,
                    topK: Self.specRouterL2TopK, maxPerLayer: 4, maxInFlight: 10, cache: cache
                )
            }
        }
    }

    public func routedAndSharedPartialGPUBuffer(
        layer: Int,
        slices: [DistributedRoutedSlice],
        sharedSlice: ExpertSlice,
        sharedAlreadyDispatched: Bool = false,
        specPrefetchCache: SynchronizedGlobalExpertCache? = nil,
        whileGPUWaiting: (() throws -> Void)? = nil,
        outAsyncSpecProbe: inout (cb: MTLCommandBuffer, ticket: UInt64)?
    ) throws -> MTLBuffer {
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("routedAndSharedPartialGPU")
        }
        let pendingIOVal = try drainPendingClaimedIO()
        prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(layer))
        let descPtr = scratchMoEDescriptors.contents().assumingMemoryBound(to: FusedSliceDescriptor.self)
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for (idx, routed) in slices.enumerated() {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descPtr[idx] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight
            )
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        let weights = try ensureDecodeMLPHandles(layer: layer).sharedWeights
        let asyncSpec = specPrefetchCache != nil && isSpeculativeRouterLookaheadActive && Self.specRouterTopK > 0 && (layer + 1 < 48)
        let asyncSpecL2 = asyncSpec && Self.specRouterL2TopK > 0 && (layer + 2 < 48)
        let fuseSpecMidSignal =
            asyncSpec
            && !asyncSpecL2
            && Self.fuseHitSpecMidSignalEnabled
            && aneSpecRouter == nil
            && !MetalContext.useSeparateSpecQueue
            && !enableTimingLedger
            && !Self.gpuProfilingEnabled
        let fuseSpecInline = !fuseSpecMidSignal && asyncSpec && !asyncSpecL2 && Self.fuseHitSpecEnabled && !Self.gpuProfilingEnabled
        if asyncSpec { _ = try ensureDecodeMLPHandles(layer: layer + 1) }
        if asyncSpecL2 { _ = try ensureDecodeMLPHandles(layer: layer + 2) }

        if fuseSpecMidSignal {
            let cp = CausalProfiler.shared
            let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
            let layerU8 = UInt8(truncatingIfNeeded: layer)
            let specLayerU8 = UInt8(truncatingIfNeeded: layer + 1)
            let curTok = prof ? cp.currentDecodeToken : 0
            guard
                let command = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                    ?? context.commandQueue.makeCommandBuffer()
            else {
                throw DistributedBackendError.commandBufferCreationFailed
            }
            if pendingIOVal > 0 {
                command.encodeWaitForEvent(context.ioSharedEvent, value: pendingIOVal)
            }
            guard let enc1 = context.makeDecodeComputeEncoder(command) else {
                throw DistributedBackendError.commandBufferCreationFailed
            }
            if Self.commandLabelsEnabled { command.label = "moe.hit_plus_spec.\(layer)" }
            MetalOps.dispatchFusedSlicedMoE(
                context: context, encoder: enc1,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: scratchHCOut, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                expertBits: expertBits, planarQ4: isPlanarQ4
            )
            if !sharedAlreadyDispatched {
                dispatchSharedGateUpScalar(
                    weights: weights, encoder: enc1,
                    x: scratchHCOut, y: scratchSharedGateUpScalar
                )
                MetalOps.dispatchSharedSwiGLUFP16(
                    context: context, encoder: enc1,
                    gate: scratchSharedGateUpScalar, gateOffset: 0,
                    up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                    out: scratchSharedHidden, count: weights.channels
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc1,
                    tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                    rows: configuration.hiddenDim, cols: weights.channels
                )
                if MetalContext.useFusedSharedAdd {
                    MetalOps.dispatchSharedScaleAddInplaceF32(
                        context: context, encoder: enc1,
                        dst: state.moePartialOut, sharedDown: scratchSharedDown,
                        logit: scratchSharedGateUpScalar, logitOffset: 2 * weights.channels * 4,
                        count: configuration.hiddenDim
                    )
                } else {
                    MetalOps.dispatchSharedScalarScale(
                        context: context, encoder: enc1,
                        data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                        logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
                    )
                    MetalOps.dispatchAddInplaceF32(
                        context: context, encoder: enc1,
                        dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
                    )
                }
            } else {
                MetalOps.dispatchAddInplaceF32(
                    context: context, encoder: enc1,
                    dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
                )
            }
            let preMLPMid = Self.preMLPInjectEnabled && !enableTimingLedger && !Self.gpuProfilingEnabled && !enableExpertRollbackBackups
            if preMLPMid {
                let mlpH = try ensureDecodeMLPHandles(layer: layer)
                let wide = configuration.hcStreams * configuration.hiddenDim
                dispatchDenseGEMV(
                    isBF16: mlpH.mlpInjectIsBF16, encoder: enc1,
                    weights: mlpH.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                additionalState.mlpInjectPrecomputedLayer = layer
            }
            enc1.endEncoding()

            let hitReadyTicket = context.encodeHitMoEReadySignal(into: command)
            let hitRouterSlot = layer & 3
            guard let enc2 = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            let alphaMid = preMLPMid ? Self.specResidualLookaheadAlpha : 0.0
            try encodeSpeculativeRouterProbe(
                targetLayer: layer + 1, routerOutOffset: hitRouterSlot * 512 * 4, encoder: enc2,
                lookaheadPartial: alphaMid != 0.0 ? state.moePartialOut : nil,
                lookaheadLogits: alphaMid != 0.0 ? scratchMLPInjectLogits : nil,
                lookaheadAlpha: alphaMid
            )
            enc2.endEncoding()

            let cbID = prof ? context.attachCausalGPUExecutionProbe(command, hwOp: .gpuResidentHWExec, layer: layerU8) : 0
            if prof {
                cp.record(op: .gpuResidentSubmit, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID)
                cp.record(op: .gpuSpecSubmit, flags: CausalEventFlags.instant, layer: specLayerU8, cbID: cbID)
            }
            let sLogitsOpt: SendableFloatConstPtr? =
                (Self.cbSpecHarvestEnabled && specPrefetchCache != nil && routedExpertsReader != nil)
                ? SendableFloatConstPtr(
                    ptr: UnsafePointer(scratchSpecRouterOut.contents().assumingMemoryBound(to: Float.self))
                        .advanced(by: hitRouterSlot * 512)
                )
                : nil
            if let sLogits = sLogitsOpt, let cache = specPrefetchCache, let rdr = routedExpertsReader {
                let nextL = layer + 1
                let topKVal = Self.specRouterTopK
                let maxPL = Self.specPrefetchMaxPerLayer
                let maxIF = Self.specPrefetchMaxInFlight
                let placements = routedPlacements
                let lzStore = activeLZMESHStore
                let pool = prefetchPool
                let l2 = l2VictimCache
                let localR = rank
                let hDim = configuration.hiddenDim
                if Self.syncCBHarvestEnabled {
                    command.addCompletedHandler { _ in
                        if prof {
                            cp.record(
                                op: .gpuSpecHostDone, flags: CausalEventFlags.instant, layer: specLayerU8, tokenPos: curTok, cbID: cbID)
                        }
                        DistributedBackend.launchAsyncLayerPrefetchStatic(
                            targetLayer: nextL, logitsPtr: sLogits.ptr, topK: topKVal,
                            maxPerLayer: maxPL, maxInFlight: maxIF,
                            cache: cache, l2VictimCache: l2, rdr: rdr, routedPlacements: placements,
                            lzmeshStore: lzStore,
                            prefetchPool: pool, rank: localR, hiddenDim: hDim
                        )
                    }
                } else {
                    let launchQueue = prefetchLaunchQueue
                    command.addCompletedHandler { _ in
                        launchQueue.async {
                            DistributedBackend.launchAsyncLayerPrefetchStatic(
                                targetLayer: nextL, logitsPtr: sLogits.ptr, topK: topKVal,
                                maxPerLayer: maxPL, maxInFlight: maxIF,
                                cache: cache, l2VictimCache: l2, rdr: rdr, routedPlacements: placements,
                                lzmeshStore: lzStore,
                                prefetchPool: pool, rank: localR, hiddenDim: hDim
                            )
                        }
                    }
                }
                trackInFlightSpecCommandBuffer(command)
                command.commit()
            } else {
                trackInFlightSpecCommandBuffer(command)
                let t = context.commitAsyncWithTicket(command)
                outAsyncSpecProbe = (command, t)
            }
            if let whileGPUWaiting {
                try whileGPUWaiting()
            }
            context.waitHitMoETicket(hitReadyTicket, fallbackCommandBuffer: command)
            if prof {
                cp.record(op: .gpuResidentHostDone, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID)
            }
            return state.moePartialOut
        }
        var committedSpec: (cb: MTLCommandBuffer, ticket: UInt64)? = nil
        try gpu(
            "moe.routed_and_shared",
            whileWaiting: { [self] in
                if asyncSpec && !fuseSpecInline {
                    var handledByANE = false
                    if !asyncSpecL2,
                        !Self.gpuProfilingEnabled,
                        let ane = aneSpecRouter,
                        let cache = specPrefetchCache,
                        let rdr = routedExpertsReader
                    {
                        let nextL = layer + 1
                        let topKVal = Self.specRouterTopK
                        let maxPL = Self.specPrefetchMaxPerLayer
                        let maxIF = Self.specPrefetchMaxInFlight
                        let placements = routedPlacements
                        let lzStore = activeLZMESHStore
                        let pool = prefetchPool
                        let l2 = l2VictimCache
                        let localR = rank
                        let hDim = configuration.hiddenDim
                        let widePtr = UnsafePointer(state.wideResidual.contents().assumingMemoryBound(to: Float.self))
                        handledByANE = ane.tryLaunchLookahead(
                            targetLayer: nextL,
                            wideResidualPtr: widePtr,
                            hiddenDim: hDim
                        ) { logitsPtr in
                            DistributedBackend.launchAsyncLayerPrefetchStatic(
                                targetLayer: nextL, logitsPtr: logitsPtr, topK: topKVal,
                                maxPerLayer: maxPL, maxInFlight: maxIF,
                                cache: cache, l2VictimCache: l2, rdr: rdr, routedPlacements: placements,
                                lzmeshStore: lzStore,
                                prefetchPool: pool, rank: localR, hiddenDim: hDim
                            )
                        }
                    }
                    let specQueue = MetalContext.useSeparateSpecQueue ? context.specCommandQueue : context.commandQueue
                    if !handledByANE,
                        let scb =
                            (Self.gpuProfilingEnabled
                                ? specQueue.makeCommandBuffer()
                                : (specQueue.makeCommandBufferWithUnretainedReferences() ?? specQueue.makeCommandBuffer())),
                        let senc = context.makeDecodeComputeEncoder(scb)
                    {
                        if Self.commandLabelsEnabled { scb.label = "spec.router.\(layer + 1)" }
                        let hitRouterSlot = layer & 3
                        let alphaHit =
                            (!MetalContext.useSeparateSpecQueue && Self.preMLPInjectEnabled && !enableTimingLedger
                                && !Self.gpuProfilingEnabled && !enableExpertRollbackBackups)
                            ? Self.specResidualLookaheadAlpha : 0.0
                        try encodeSpeculativeRouterProbe(
                            targetLayer: layer + 1, routerOutOffset: hitRouterSlot * 512 * 4, encoder: senc,
                            lookaheadPartial: alphaHit != 0.0 ? state.moePartialOut : nil,
                            lookaheadLogits: alphaHit != 0.0 ? scratchMLPInjectLogits : nil,
                            lookaheadAlpha: alphaHit
                        )
                        if asyncSpecL2 {
                            noteDecodeLookaheadProbe()
                            try encodeSpeculativeRouterProbe(
                                targetLayer: layer + 2, routerOutOffset: 8 * 512 * 4, encoder: senc
                            )
                        }
                        senc.endEncoding()
                        if Self.gpuProfilingEnabled {
                            scb.commit()
                            committedSpec = (scb, 0)
                        } else if Self.cbSpecHarvestEnabled, !asyncSpecL2,
                            let cache = specPrefetchCache, let rdr = routedExpertsReader
                        {
                            let sLogits = SendableFloatConstPtr(
                                ptr: UnsafePointer(scratchSpecRouterOut.contents().assumingMemoryBound(to: Float.self))
                                    .advanced(by: hitRouterSlot * 512)
                            )
                            let nextL = layer + 1
                            let topKVal = Self.specRouterTopK
                            let maxPL = Self.specPrefetchMaxPerLayer
                            let maxIF = Self.specPrefetchMaxInFlight
                            let placements = routedPlacements
                            let lzStore = activeLZMESHStore
                            let pool = prefetchPool
                            let l2 = l2VictimCache
                            let localR = rank
                            let hDim = configuration.hiddenDim
                            if Self.syncCBHarvestEnabled {
                                let cpSpec = CausalProfiler.shared
                                let specLayerU8 = UInt8(truncatingIfNeeded: layer + 1)
                                let specCBID =
                                    cpSpec.enabled
                                    ? context.attachCausalGPUExecutionProbe(scb, hwOp: .gpuSpecHWExec, layer: specLayerU8) : 0
                                if cpSpec.enabled && cpSpec.currentDecodeToken != 0xFFFF_FFFF {
                                    cpSpec.record(op: .gpuSpecSubmit, flags: CausalEventFlags.instant, layer: specLayerU8, cbID: specCBID)
                                }
                                let specTok = cpSpec.currentDecodeToken
                                scb.addCompletedHandler { _ in
                                    if cpSpec.enabled && specTok != 0xFFFF_FFFF {
                                        cpSpec.record(
                                            op: .gpuSpecHostDone, flags: CausalEventFlags.instant, layer: specLayerU8, tokenPos: specTok,
                                            cbID: specCBID)
                                    }
                                    DistributedBackend.launchAsyncLayerPrefetchStatic(
                                        targetLayer: nextL, logitsPtr: sLogits.ptr, topK: topKVal,
                                        maxPerLayer: maxPL, maxInFlight: maxIF,
                                        cache: cache, l2VictimCache: l2, rdr: rdr, routedPlacements: placements,
                                        lzmeshStore: lzStore,
                                        prefetchPool: pool, rank: localR, hiddenDim: hDim
                                    )
                                }
                            } else {
                                let launchQueue = prefetchLaunchQueue
                                scb.addCompletedHandler { _ in
                                    launchQueue.async {
                                        DistributedBackend.launchAsyncLayerPrefetchStatic(
                                            targetLayer: nextL, logitsPtr: sLogits.ptr, topK: topKVal,
                                            maxPerLayer: maxPL, maxInFlight: maxIF,
                                            cache: cache, l2VictimCache: l2, rdr: rdr, routedPlacements: placements,
                                            lzmeshStore: lzStore,
                                            prefetchPool: pool, rank: localR, hiddenDim: hDim
                                        )
                                    }
                                }
                            }
                            trackInFlightSpecCommandBuffer(scb)
                            scb.commit()
                        } else {
                            let cpSpec = CausalProfiler.shared
                            let specLayerU8 = UInt8(truncatingIfNeeded: layer + 1)
                            let specCBID =
                                cpSpec.enabled ? context.attachCausalGPUExecutionProbe(scb, hwOp: .gpuSpecHWExec, layer: specLayerU8) : 0
                            if cpSpec.enabled && cpSpec.currentDecodeToken != 0xFFFF_FFFF {
                                cpSpec.record(op: .gpuSpecSubmit, flags: CausalEventFlags.instant, layer: specLayerU8, cbID: specCBID)
                            }
                            trackInFlightSpecCommandBuffer(scb)
                            let t = context.commitAsyncWithTicket(
                                scb,
                                onSeparateSpecQueue: MetalContext.useSeparateSpecQueue
                            )
                            committedSpec = (scb, t)
                        }
                    }
                }
                if let whileGPUWaiting {
                    try whileGPUWaiting()
                }
            },
            encode: { command in
                if pendingIOVal > 0 {
                    command.encodeWaitForEvent(context.ioSharedEvent, value: pendingIOVal)
                }
                guard let enc = context.makeDecodeComputeEncoder(command) else {
                    throw MetalBackendError.encoderCreationFailed
                }
                MetalOps.dispatchFusedSlicedMoE(
                    context: context, encoder: enc,
                    slab: expertSlab, descriptors: scratchMoEDescriptors,
                    numSlots: slices.count, maxChannelCount: maximumChannels,
                    x: scratchHCOut, hidden: state.moeHidden,
                    outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                    expertBits: expertBits, planarQ4: isPlanarQ4
                )
                if !sharedAlreadyDispatched {
                    dispatchSharedGateUpScalar(
                        weights: weights, encoder: enc,
                        x: scratchHCOut, y: scratchSharedGateUpScalar
                    )
                    MetalOps.dispatchSharedSwiGLUFP16(
                        context: context, encoder: enc,
                        gate: scratchSharedGateUpScalar, gateOffset: 0,
                        up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                        out: scratchSharedHidden, count: weights.channels
                    )
                    MetalOps.dispatchInlineQ8GEMV(
                        context: context, encoder: enc,
                        tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                        rows: configuration.hiddenDim, cols: weights.channels
                    )
                    if MetalContext.useFusedSharedAdd {
                        MetalOps.dispatchSharedScaleAddInplaceF32(
                            context: context, encoder: enc,
                            dst: state.moePartialOut, sharedDown: scratchSharedDown,
                            logit: scratchSharedGateUpScalar, logitOffset: 2 * weights.channels * 4,
                            count: configuration.hiddenDim
                        )
                    } else {
                        MetalOps.dispatchSharedScalarScale(
                            context: context, encoder: enc,
                            data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                            logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
                        )
                        MetalOps.dispatchAddInplaceF32(
                            context: context, encoder: enc,
                            dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
                        )
                    }
                } else {
                    MetalOps.dispatchAddInplaceF32(
                        context: context, encoder: enc,
                        dst: state.moePartialOut, src: scratchSharedDown, count: configuration.hiddenDim
                    )
                }
                let preMLP = Self.preMLPInjectEnabled && !enableTimingLedger && !Self.gpuProfilingEnabled && !enableExpertRollbackBackups
                let mlpH = preMLP ? try ensureDecodeMLPHandles(layer: layer) : nil
                let wide = configuration.hcStreams * configuration.hiddenDim
                if fuseSpecInline {
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer + 1, routerOutOffset: 0, encoder: enc
                    )
                }
                if let mlpH {
                    dispatchDenseGEMV(
                        isBF16: mlpH.mlpInjectIsBF16, encoder: enc,
                        weights: mlpH.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                }
                enc.endEncoding()
                if mlpH != nil {
                    additionalState.mlpInjectPrecomputedLayer = layer
                }
            }
        )
        if fuseSpecInline {
            launchAsyncLayerPrefetch(
                targetLayer: layer + 1, routerSlot: 0,
                topK: Self.specRouterTopK, maxPerLayer: 6, maxInFlight: 10, cache: specPrefetchCache
            )
        } else if let committedSpec {
            outAsyncSpecProbe = committedSpec
        }
        return state.moePartialOut
    }

    public func executeDecodeMoEWithAsyncMissesGPUBuffer(
        layer: Int,
        slices: [DistributedRoutedSlice],
        sharedSlice: ExpertSlice,
        sharedAlreadyDispatched: Bool = false,
        specPrefetchCache: SynchronizedGlobalExpertCache? = nil,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("executeDecodeMoEWithAsyncMissesGPUBuffer")
        }
        _ = try drainPendingClaimedIO()
        if expertQ3Store != nil || enableExpertRollbackBackups {
            let pending = try beginSharedPartialGPU(layer: layer, sharedSlice: sharedSlice)
            let misses = slices.filter { !$0.cache.isHit }
            if !misses.isEmpty { try loadExpertSlices(misses) }
            let out = try finishRoutedWithPendingSharedGPU(layer: layer, slices: slices, pendingShared: pending)
            try copy(out, to: state.moePartialOut)
            return state.moePartialOut
        }

        activeExpertLayer = layer
        let mlpHandles = try ensureDecodeMLPHandles(layer: layer)
        let weights = mlpHandles.sharedWeights
        let preMLP = Self.preMLPInjectEnabled && !enableTimingLedger && !Self.gpuProfilingEnabled && !enableExpertRollbackBackups
        let wide = configuration.hcStreams * configuration.hiddenDim
        let descPtr = scratchMoEDescriptors.contents().assumingMemoryBound(to: FusedSliceDescriptor.self)
        var hiddenOffset: UInt32 = 0
        var residentCount = 0
        var maxResidentChannels = 0
        let layerU8 = UInt8(layer)
        for (canonicalSlot, routed) in slices.enumerated() {
            let slot = routed.cache.slotIndex
            let channels = Int(routed.slice.channelCount)
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let key = ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID))
            guard routed.cache.isHit || expertSlotKeys[slot] == key else { continue }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descPtr[residentCount] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(canonicalSlot)
            )
            hiddenOffset += UInt32(channels)
            maxResidentChannels = max(maxResidentChannels, channels)
            residentCount += 1
        }

        var missingCount = 0
        var maxMissingChannels = 0
        var diskRequests: [(missOrdinal: Int, rdr: NVMeSliceReader, req: SliceReadRequest)] = []
        var claimedPrefetches:
            [(
                missOrdinal: Int, canonicalSlot: Int, key: ExpertKey, poolSlot: Int, isZeroCopy: Bool, logicalSlot: Int, expected: Int,
                reader: NVMeSliceReader, fallbackReq: SliceReadRequest
            )] = []
        var loadedSlots: [(Int, ExpertKey)] = []
        var deferredL2Restores:
            [(
                missOrdinal: Int, slot: Int, prevPhys: Int, key: ExpertKey, expected: Int, rdr: NVMeSliceReader,
                fallbackReq: SliceReadRequest
            )] = []
        let slabBasePtr = expertSlab.contents()
        let cpMiss = CausalProfiler.shared
        let profMiss = cpMiss.enabled && cpMiss.currentDecodeToken != 0xFFFF_FFFF
        let curMissTok = profMiss ? cpMiss.currentDecodeToken : 0
        for (canonicalSlot, routed) in slices.enumerated() {
            let slot = routed.cache.slotIndex
            let key = ExpertKey(layer: layerU8, expert: UInt16(routed.route.expertID))
            if routed.cache.isHit || expertSlotKeys[slot] == key { continue }
            let channels = Int(routed.slice.channelCount)
            let expected = alignedExpertBytes(channels: channels, tileBytes: 36)
            let wideFlag: UInt8 = expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
            let rdr: NVMeSliceReader
            let readOffset: UInt64
            let physBytes: Int
            let lzCompBytes: Int
            let lzRawBytes: Int
            if let lz = activeLZMESHStore, let entry = lz.entry(layer: layer, expert: routed.route.expertID) {
                rdr = lz.reader
                readOffset = entry.fileOffset
                physBytes = entry.physAlignedBytes
                lzCompBytes = entry.compressedBytes
                lzRawBytes = entry.rawUnpaddedBytes
            } else {
                let placement = try routedExpertPlacement(layer: layer, expert: routed.route.expertID, slice: routed.slice)
                guard placement.payloadRange.length == UInt64(expected) else {
                    throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                }
                guard let url = resolvedPayloads[placement.payloadPath] else {
                    throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
                }
                rdr = try reader(path: placement.payloadPath, url: url)
                readOffset = placement.payloadRange.offset
                physBytes = expected
                lzCompBytes = 0
                lzRawBytes = 0
            }
            let curMissOrd = missingCount
            let prevPhys = logicalToPhysicalSlot[slot]
            if let l2 = l2VictimCache, l2.contains(key) {
                let l2Dest = slabBasePtr.advanced(by: physicalSlabOffset(prevPhys))
                deferredL2Restores.append(
                    (
                        missOrdinal: curMissOrd, slot: slot, prevPhys: prevPhys, key: key, expected: expected,
                        rdr: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset,
                            byteCount: physBytes,
                            destination: l2Dest,
                            lzmeshCompressedBytes: lzCompBytes,
                            lzmeshRawOutputBytes: lzRawBytes,
                            causalLayer: layerU8,
                            causalExpertID: key.expert,
                            causalFlags: wideFlag
                        )
                    ))
            } else if Self.zeroCopyPrefetchEnabled,
                let claim = prefetchPool.tryClaimScheduledForSwap(
                    key: key,
                    callerPhysicalSlot: prevPhys,
                    expectedBytes: expected,
                    evictedL1: evictedL1Metadata(forSlot: slot, replacingWith: key)
                )
            {
                expertSlotKeys[slot] = nil
                logicalToPhysicalSlot[slot] = claim.targetPhysicalSlot
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                if profMiss {
                    cpMiss.updateRouteSlotFlags(
                        decodeToken: curMissTok, layer: layer, slotIndex: canonicalSlot, orFlags: CausalRouteSlotRecord.flagPrefetchInFlight
                    )
                }
                claimedPrefetches.append(
                    (
                        missOrdinal: curMissOrd, canonicalSlot: canonicalSlot, key: key,
                        poolSlot: claim.poolSlot, isZeroCopy: true, logicalSlot: slot, expected: expected,
                        reader: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset,
                            byteCount: physBytes,
                            destination: dest,
                            lzmeshCompressedBytes: lzCompBytes,
                            lzmeshRawOutputBytes: lzRawBytes,
                            causalLayer: layerU8,
                            causalExpertID: key.expert,
                            causalFlags: wideFlag
                        )
                    ))
            } else if let poolSlot = prefetchPool.tryClaimScheduled(key: key, expectedBytes: expected) {
                if let oldKey = expertSlotKeys[slot], oldKey != key {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: prevPhys)
                    expertSlotKeys[slot] = nil
                }
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                if profMiss {
                    cpMiss.updateRouteSlotFlags(
                        decodeToken: curMissTok, layer: layer, slotIndex: canonicalSlot, orFlags: CausalRouteSlotRecord.flagPrefetchInFlight
                    )
                }
                claimedPrefetches.append(
                    (
                        missOrdinal: curMissOrd, canonicalSlot: canonicalSlot, key: key,
                        poolSlot: poolSlot, isZeroCopy: false, logicalSlot: slot, expected: expected,
                        reader: rdr,
                        fallbackReq: SliceReadRequest(
                            fileOffset: readOffset,
                            byteCount: physBytes,
                            destination: dest,
                            lzmeshCompressedBytes: lzCompBytes,
                            lzmeshRawOutputBytes: lzRawBytes,
                            causalLayer: layerU8,
                            causalExpertID: key.expert,
                            causalFlags: wideFlag
                        )
                    ))
            } else {
                if let oldKey = expertSlotKeys[slot], oldKey != key {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: prevPhys)
                    expertSlotKeys[slot] = nil
                }
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: slot))
                if profMiss {
                    cpMiss.updateRouteSlotFlags(
                        decodeToken: curMissTok, layer: layer, slotIndex: canonicalSlot, orFlags: CausalRouteSlotRecord.flagDemandRead)
                }
                diskRequests.append(
                    (
                        missOrdinal: curMissOrd,
                        rdr: rdr,
                        req: SliceReadRequest(
                            fileOffset: readOffset,
                            byteCount: physBytes,
                            destination: dest,
                            lzmeshCompressedBytes: lzCompBytes,
                            lzmeshRawOutputBytes: lzRawBytes,
                            causalLayer: layerU8,
                            causalExpertID: key.expert,
                            causalFlags: wideFlag
                        )
                    ))
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descPtr[residentCount + missingCount] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(canonicalSlot)
            )
            hiddenOffset += UInt32(channels)
            maxMissingChannels = max(maxMissingChannels, channels)
            missingCount += 1
            loadedSlots.append((slot, key))
        }

        let routingWeights = slices.map(\.route.weight)
        let wallStart =
            (enableTimingLedger || Self.gpuProfilingEnabled)
            ? DispatchTime.now().uptimeNanoseconds : 0
        let useWaveDispatch = isMissWaveDispatchActive && !Self.gpuProfilingEnabled && missingCount >= 2

        // Cancel any unclaimed, not-yet-started speculative prefetches for `layer` BEFORE critical-path NVMe reads!
        prefetchPool.cancelUnclaimedQueued(forLayer: UInt8(layer))

        // 1) Launch non-blocking 4-worker F_NOCACHE NVMe DMA first!
        let asyncNVMe = NVMeAsyncReadHandle()
        var perSliceDemandHandles: [(missOrdinal: Int, handle: NVMeAsyncReadHandle)] = []
        if !diskRequests.isEmpty {
            if useWaveDispatch {
                let sortedReqs =
                    diskRequests.count > 1
                    ? diskRequests.sorted { $0.req.fileOffset < $1.req.fileOffset }
                    : diskRequests
                perSliceDemandHandles.reserveCapacity(sortedReqs.count)
                for item in sortedReqs {
                    let h = NVMeAsyncReadHandle()
                    item.rdr.beginSingleSliceAsync(item.req, into: h)
                    perSliceDemandHandles.append((missOrdinal: item.missOrdinal, handle: h))
                }
            } else {
                let grouped = Dictionary(grouping: diskRequests, by: { ObjectIdentifier($0.rdr) })
                for group in grouped.values {
                    group[0].rdr.beginReadBatchAsync(group.map(\.req), into: asyncNVMe)
                }
            }
        }

        let inlineSpec = specPrefetchCache != nil && isSpeculativeRouterLookaheadActive && Self.specRouterTopK > 0 && (layer + 1 < 48)
        let routerSlot = 4 + (layer & 3)
        var missSpecHandledByANE = false
        var deferredANEMissLogits: SendableMutFloatPtr? = nil
        final class AtomicBoolBox: @unchecked Sendable {
            private var lock = os_unfair_lock()
            private var flag = false
            func markDone() {
                os_unfair_lock_lock(&lock)
                flag = true
                os_unfair_lock_unlock(&lock)
            }
            var isDone: Bool {
                os_unfair_lock_lock(&lock)
                let v = flag
                os_unfair_lock_unlock(&lock)
                return v
            }
        }
        let aneDoneBox = AtomicBoolBox()
        if inlineSpec,
            !Self.gpuProfilingEnabled,
            let ane = aneSpecRouter,
            ane.mode == .allLayers
        {
            let targetSlotPtr = scratchSpecRouterOut.contents()
                .assumingMemoryBound(to: Float.self)
                .advanced(by: routerSlot * 512)
            let sDst = SendableMutFloatPtr(ptr: targetSlotPtr)
            let widePtr = UnsafePointer(state.wideResidual.contents().assumingMemoryBound(to: Float.self))
            if ane.tryLaunchLookahead(
                targetLayer: layer + 1,
                wideResidualPtr: widePtr,
                hiddenDim: configuration.hiddenDim,
                onLogits: { logitsPtr in
                    memcpy(sDst.ptr, logitsPtr, 512 * 4)
                    aneDoneBox.markDone()
                }
            ) {
                missSpecHandledByANE = true
                deferredANEMissLogits = sDst
            }
        }
        let gpuInlineSpec = inlineSpec && !missSpecHandledByANE
        if gpuInlineSpec { _ = try ensureDecodeMLPHandles(layer: layer + 1) }

        // 2) Commit CB1 with shared + resident + (when not handled by ANE) speculative L+1 router probe!
        var cb1Opt: MTLCommandBuffer? = nil
        var cb1Ticket: UInt64 = 0
        if !sharedAlreadyDispatched || residentCount > 0 || gpuInlineSpec {
            guard
                let cb1 =
                    (Self.gpuProfilingEnabled
                        ? context.commandQueue.makeCommandBuffer()
                        : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())),
                let enc1 = context.makeDecodeComputeEncoder(cb1)
            else {
                throw MetalBackendError.encoderCreationFailed
            }
            if !sharedAlreadyDispatched {
                dispatchSharedGateUpScalar(
                    weights: weights, encoder: enc1,
                    x: scratchHCOut, y: scratchSharedGateUpScalar
                )
                MetalOps.dispatchSharedSwiGLUFP16(
                    context: context, encoder: enc1,
                    gate: scratchSharedGateUpScalar, gateOffset: 0,
                    up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                    out: scratchSharedHidden, count: weights.channels
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc1,
                    tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                    rows: configuration.hiddenDim, cols: weights.channels
                )
                MetalOps.dispatchSharedScalarScale(
                    context: context, encoder: enc1,
                    data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                    logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
                )
            }
            if residentCount > 0 {
                MetalOps.dispatchPerSlotSlicedMoEQ4(
                    context: context, encoder: enc1,
                    slab: expertSlab, descriptors: scratchMoEDescriptors, descriptorsOffset: 0,
                    numSlots: residentCount, maxChannelCount: maxResidentChannels,
                    x: scratchHCOut, hidden: state.moeHidden,
                    perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim,
                    planarQ4: isPlanarQ4
                )
            }
            if gpuInlineSpec {
                let alphaMiss = preMLP ? Self.specResidualLookaheadAlpha : 0.0
                if alphaMiss != 0.0 {
                    dispatchDenseGEMV(
                        isBF16: mlpHandles.mlpInjectIsBF16, encoder: enc1,
                        weights: mlpHandles.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                    additionalState.mlpInjectPrecomputedLayer = layer
                    let slotCntPtr = scratchMegaSlotCounts.contents().assumingMemoryBound(to: UInt32.self)
                    slotCntPtr[layer * 4 + 3] = UInt32(residentCount)
                    MetalOps.dispatchMoEPartialEstimateForSpec(
                        context: context, encoder: enc1,
                        descriptors: scratchMoEDescriptors, descriptorsOffset: 0,
                        perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                        estOut: scratchSpecPartialEst,
                        numResBuf: scratchMegaSlotCounts, numResOffset: (layer * 4 + 3) * 4,
                        hitPartialOut: state.moePartialOut,
                        outDim: configuration.hiddenDim
                    )
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer + 1, routerOutOffset: routerSlot * 512 * 4, encoder: enc1,
                        lookaheadPartial: scratchSpecPartialEst,
                        lookaheadLogits: scratchMLPInjectLogits,
                        lookaheadAlpha: alphaMiss
                    )
                } else {
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer + 1, routerOutOffset: routerSlot * 512 * 4, encoder: enc1
                    )
                }
            }
            enc1.endEncoding()
            if Self.commandLabelsEnabled { cb1.label = "moe.miss.resident.\(layer)" }
            let resCountU32 = UInt32(residentCount)
            let cb1ID =
                profMiss ? context.attachCausalGPUExecutionProbe(cb1, hwOp: .gpuResidentHWExec, layer: layerU8, auxID: resCountU32) : 0
            if profMiss {
                cpMiss.record(op: .gpuResidentSubmit, flags: CausalEventFlags.instant, layer: layerU8, auxID: resCountU32, cbID: cb1ID)
                if gpuInlineSpec {
                    cpMiss.record(
                        op: .gpuSpecSubmit, flags: CausalEventFlags.instant, layer: UInt8(truncatingIfNeeded: layer + 1), cbID: cb1ID)
                }
                let tok1 = curMissTok
                cb1.addCompletedHandler { _ in
                    let ts = CausalProfiler.nowNanoseconds()
                    cpMiss.record(
                        op: .gpuResidentHostDone, flags: CausalEventFlags.instant, layer: layerU8, tokenPos: tok1, auxID: resCountU32,
                        cbID: cb1ID, timestampNs: ts)
                    if gpuInlineSpec {
                        cpMiss.record(
                            op: .gpuSpecHostDone, flags: CausalEventFlags.instant, layer: UInt8(truncatingIfNeeded: layer + 1),
                            tokenPos: tok1, cbID: cb1ID, timestampNs: ts)
                    }
                }
            }
            if Self.gpuProfilingEnabled {
                cb1.commit()
            } else {
                cb1Ticket = context.commitAsyncWithTicket(cb1)
            }
            cb1Opt = cb1
        }

        // 3) Pre-encode CB2 (or wait + readiness-driven two-wave dispatch when `TTDD_MISS_WAVE=1`)
        //    and optionally harvest CB1's L+1 speculative router probe early (`TTDD_MISS_EARLY_PF=1`)
        //    while waiting on Layer L's NVMe reads!
        var specPrefetchLaunchedEarly = false
        let canEarlyHarvestSpec = isEarlyMissPrefetchActive && !Self.gpuProfilingEnabled && gpuInlineSpec && cb1Opt != nil

        var preEncodedDuringIOWait = false
        var cb2: MTLCommandBuffer
        var wave1CBOpt: MTLCommandBuffer? = nil
        if !useWaveDispatch {
            if profMiss { cpMiss.record(op: .gpuMissingEncode, flags: CausalEventFlags.start, layer: layerU8, auxID: UInt32(missingCount)) }
            guard
                let preCB2 =
                    (Self.gpuProfilingEnabled
                        ? context.commandQueue.makeCommandBuffer()
                        : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())),
                let enc2 = context.makeDecodeComputeEncoder(preCB2)
            else {
                throw MetalBackendError.encoderCreationFailed
            }
            if missingCount > 0 {
                MetalOps.dispatchPerSlotSlicedMoEQ4(
                    context: context, encoder: enc2,
                    slab: expertSlab, descriptors: scratchMoEDescriptors,
                    descriptorsOffset: residentCount * MemoryLayout<FusedSliceDescriptor>.stride,
                    numSlots: missingCount, maxChannelCount: maxMissingChannels,
                    x: scratchHCOut, hidden: state.moeHidden,
                    perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim,
                    planarQ4: isPlanarQ4
                )
            }
            MetalOps.dispatchCanonicalMoEReduceShared(
                context: context, encoder: enc2,
                perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                outVec: state.moePartialOut, routingWeights: routingWeights,
                totalSlots: slices.count, outDim: configuration.hiddenDim
            )
            if preMLP && additionalState.mlpInjectPrecomputedLayer != layer {
                dispatchDenseGEMV(
                    isBF16: mlpHandles.mlpInjectIsBF16, encoder: enc2,
                    weights: mlpHandles.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                additionalState.mlpInjectPrecomputedLayer = layer
            }
            enc2.endEncoding()
            if profMiss { cpMiss.record(op: .gpuMissingEncode, flags: CausalEventFlags.end, layer: layerU8, auxID: UInt32(missingCount)) }
            if Self.commandLabelsEnabled { preCB2.label = "moe.miss.reduce.\(layer)" }
            cb2 = preCB2

            // Overlap unpredicted L2 RAM restores + next-layer CB pre-encoding while CB1 + NVMe DMA are ALREADY running!
            if !deferredL2Restores.isEmpty {
                for item in deferredL2Restores {
                    if let oldKey = expertSlotKeys[item.slot], oldKey != item.key {
                        saveEvictedPhysicalSlotToL2(slot: item.slot, physicalSlot: item.prevPhys)
                        expertSlotKeys[item.slot] = nil
                    }
                    let l2Dest = slabBasePtr.advanced(by: physicalSlabOffset(item.prevPhys))
                    if l2VictimCache?.tryTakeAndCopy(key: item.key, destination: l2Dest, expectedBytes: item.expected) != true {
                        try item.rdr.readBatch([item.fallbackReq])
                    }
                }
            }

            // If early L+1 prefetch harvesting is enabled and Layer L's NVMe reads are still in flight,
            // wait on cb1 (~276 us) and enqueue L+1 prefetches onto idle prefetch lanes before blocking on Layer L's reads!
            if canEarlyHarvestSpec, let cb1 = cb1Opt {
                let anyPendingClaim = claimedPrefetches.contains { !prefetchPool.isClaimedCompleted(slot: $0.poolSlot) }
                let anyPendingDemand = !diskRequests.isEmpty && !asyncNVMe.isCompleted
                if anyPendingClaim || anyPendingDemand {
                    guard context.waitCompletionTicket(cb1Ticket, fallbackCommandBuffer: cb1) else {
                        throw DistributedBackendError.gpuExecutionFailed(
                            cb1.error?.localizedDescription ?? "status=\(cb1.status.rawValue)"
                        )
                    }
                    launchAsyncLayerPrefetch(
                        targetLayer: layer + 1, routerSlot: routerSlot,
                        topK: Self.specRouterTopK,
                        maxPerLayer: Self.specPrefetchMaxPerLayer,
                        maxInFlight: Self.specPrefetchMaxInFlight,
                        cache: specPrefetchCache
                    )
                    specPrefetchLaunchedEarly = true
                    earlyMissPrefetchLaunches &+= 1
                }
            }
            let stillWaitingOnIO =
                (!diskRequests.isEmpty && !asyncNVMe.isCompleted)
                || claimedPrefetches.contains { !prefetchPool.isClaimedCompleted(slot: $0.poolSlot) }
            if stillWaitingOnIO, let whileGPUWaiting {
                try whileGPUWaiting()
                preEncodedDuringIOWait = true
            }

            for item in claimedPrefetches {
                let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: item.logicalSlot))
                let ok =
                    item.isZeroCopy
                    ? prefetchPool.waitClaimed(slot: item.poolSlot)
                    : prefetchPool.waitAndCopyClaimed(slot: item.poolSlot, destination: dest, expectedBytes: item.expected)
                if profMiss {
                    let wf: UInt8 = item.expected > 560_000 ? CausalEventFlags.nvmeWideSlice : 0
                    if ok {
                        cpMiss.record(
                            op: .nvmePrefetchConsumed,
                            flags: CausalEventFlags.instant | CausalEventFlags.nvmePrefetchHit | CausalEventFlags.nvmeClaimedWait | wf,
                            layer: layerU8, auxID: UInt32(item.key.expert), cbID: UInt32(item.expected)
                        )
                    } else {
                        cpMiss.record(
                            op: .nvmeFallbackOrFail,
                            flags: CausalEventFlags.instant | CausalEventFlags.nvmeSpeculative | wf,
                            layer: layerU8, auxID: UInt32(item.key.expert), cbID: UInt32(item.expected)
                        )
                    }
                }
                if !ok {
                    try item.reader.readBatch([item.fallbackReq])
                }
            }
            try asyncNVMe.wait()
        } else {
            // Readiness-driven two-wave missing-expert scheduler (`TTDD_MISS_WAVE=1`, `missingCount >= 2`):
            // 0) Complete deferred RAM-to-RAM L2 restores immediately so their `expertSlab` slots are populated!
            var sliceReady = [Bool](repeating: false, count: missingCount)
            if !deferredL2Restores.isEmpty {
                for item in deferredL2Restores {
                    if let oldKey = expertSlotKeys[item.slot], oldKey != item.key {
                        saveEvictedPhysicalSlotToL2(slot: item.slot, physicalSlot: item.prevPhys)
                        expertSlotKeys[item.slot] = nil
                    }
                    let l2Dest = slabBasePtr.advanced(by: physicalSlabOffset(item.prevPhys))
                    if l2VictimCache?.tryTakeAndCopy(key: item.key, destination: l2Dest, expectedBytes: item.expected) != true {
                        try item.rdr.readBatch([item.fallbackReq])
                    }
                    sliceReady[item.missOrdinal] = true
                }
            }
            // 1) Wait for CB1 (or check readiness) and launch L+1 speculative prefetches if enabled.
            if let cb1 = cb1Opt {
                guard context.waitCompletionTicket(cb1Ticket, fallbackCommandBuffer: cb1) else {
                    throw DistributedBackendError.gpuExecutionFailed(
                        cb1.error?.localizedDescription ?? "status=\(cb1.status.rawValue)"
                    )
                }
                if canEarlyHarvestSpec {
                    launchAsyncLayerPrefetch(
                        targetLayer: layer + 1, routerSlot: routerSlot,
                        topK: Self.specRouterTopK,
                        maxPerLayer: Self.specPrefetchMaxPerLayer,
                        maxInFlight: Self.specPrefetchMaxInFlight,
                        cache: specPrefetchCache
                    )
                    specPrefetchLaunchedEarly = true
                    earlyMissPrefetchLaunches &+= 1
                }
            }

            // 2) Poll which missing slices have ALREADY finished DMA (zero blocking wait!).
            //    If 0 are ready yet, spin-poll briefly until >=1 slice becomes ready (or all complete)
            //    so readiness-driven Wave 1 fires as soon as the first missing expert lands in unified memory!
            func harvestCompletedSlices() throws -> Int {
                var count = 0
                for item in deferredL2Restores where sliceReady[item.missOrdinal] {
                    count += 1
                }
                for item in claimedPrefetches {
                    if sliceReady[item.missOrdinal] {
                        count += 1
                        continue
                    }
                    if prefetchPool.isClaimedCompleted(slot: item.poolSlot) {
                        let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: item.logicalSlot))
                        let ok =
                            item.isZeroCopy
                            ? prefetchPool.waitClaimed(slot: item.poolSlot)
                            : prefetchPool.waitAndCopyClaimed(slot: item.poolSlot, destination: dest, expectedBytes: item.expected)
                        if !ok {
                            try item.reader.readBatch([item.fallbackReq])
                        }
                        sliceReady[item.missOrdinal] = true
                        count += 1
                    }
                }
                for dItem in perSliceDemandHandles {
                    if sliceReady[dItem.missOrdinal] {
                        count += 1
                        continue
                    }
                    if dItem.handle.isCompleted {
                        try dItem.handle.wait()
                        sliceReady[dItem.missOrdinal] = true
                        count += 1
                    }
                }
                return count
            }

            var readyNow = try harvestCompletedSlices()
            if readyNow == 0 {
                let pollDeadline = DispatchTime.now().uptimeNanoseconds &+ 5_000_000 // up to 5 ms readiness poll
                while readyNow == 0 && DispatchTime.now().uptimeNanoseconds < pollDeadline {
                    usleep(10)
                    readyNow = try harvestCompletedSlices()
                }
            }

            let waveBase = 16
            var wave2Count = 0
            var maxWave2Channels = 0

            if readyNow > 0 && readyNow < missingCount {
                // Partition descriptors[residentCount ..< residentCount + missingCount] into
                // Wave 1 (readyNow slices -> commit immediately!) and Wave 2 (remaining slices -> wait & reduce)!
                var wave1Count = 0
                var maxWave1Channels = 0
                for m in 0..<missingCount where sliceReady[m] {
                    let d = descPtr[residentCount + m]
                    descPtr[waveBase + wave1Count] = d
                    maxWave1Channels = max(maxWave1Channels, Int(d.channelCount))
                    wave1Count += 1
                }
                for m in 0..<missingCount where !sliceReady[m] {
                    let d = descPtr[residentCount + m]
                    descPtr[waveBase + wave1Count + wave2Count] = d
                    maxWave2Channels = max(maxWave2Channels, Int(d.channelCount))
                    wave2Count += 1
                }
                if let w1CB = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                    ?? context.commandQueue.makeCommandBuffer(),
                    let w1Enc = context.makeDecodeComputeEncoder(w1CB)
                {
                    MetalOps.dispatchPerSlotSlicedMoEQ4(
                        context: context, encoder: w1Enc,
                        slab: expertSlab, descriptors: scratchMoEDescriptors,
                        descriptorsOffset: waveBase * MemoryLayout<FusedSliceDescriptor>.stride,
                        numSlots: wave1Count, maxChannelCount: maxWave1Channels,
                        x: scratchHCOut, hidden: state.moeHidden,
                        perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim,
                        planarQ4: isPlanarQ4
                    )
                    w1Enc.endEncoding()
                    w1CB.commit()
                    wave1CBOpt = w1CB
                    missWave1Dispatches &+= 1
                    missWave1Slices &+= UInt64(wave1Count)
                }
                // Wait for the remaining pending slices while Wave 1 computes on GPU!
                for item in claimedPrefetches where !sliceReady[item.missOrdinal] {
                    let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: item.logicalSlot))
                    let ok =
                        item.isZeroCopy
                        ? prefetchPool.waitClaimed(slot: item.poolSlot)
                        : prefetchPool.waitAndCopyClaimed(slot: item.poolSlot, destination: dest, expectedBytes: item.expected)
                    if !ok {
                        try item.reader.readBatch([item.fallbackReq])
                    }
                }
                for dItem in perSliceDemandHandles where !sliceReady[dItem.missOrdinal] {
                    try dItem.handle.wait()
                }
                guard
                    let w2CB = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                        ?? context.commandQueue.makeCommandBuffer(),
                    let w2Enc = context.makeDecodeComputeEncoder(w2CB)
                else {
                    throw MetalBackendError.encoderCreationFailed
                }
                MetalOps.dispatchPerSlotSlicedMoEQ4(
                    context: context, encoder: w2Enc,
                    slab: expertSlab, descriptors: scratchMoEDescriptors,
                    descriptorsOffset: (waveBase + wave1Count) * MemoryLayout<FusedSliceDescriptor>.stride,
                    numSlots: wave2Count, maxChannelCount: maxWave2Channels,
                    x: scratchHCOut, hidden: state.moeHidden,
                    perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim,
                    planarQ4: isPlanarQ4
                )
                MetalOps.dispatchCanonicalMoEReduceShared(
                    context: context, encoder: w2Enc,
                    perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                    outVec: state.moePartialOut, routingWeights: routingWeights,
                    totalSlots: slices.count, outDim: configuration.hiddenDim
                )
                if preMLP && additionalState.mlpInjectPrecomputedLayer != layer {
                    dispatchDenseGEMV(
                        isBF16: mlpHandles.mlpInjectIsBF16, encoder: w2Enc,
                        weights: mlpHandles.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                    additionalState.mlpInjectPrecomputedLayer = layer
                }
                w2Enc.endEncoding()
                cb2 = w2CB
            } else {
                // Either all ready already or poll deadline elapsed with 0 ready: wait remaining and submit single CB2
                for item in claimedPrefetches where !sliceReady[item.missOrdinal] {
                    let dest = slabBasePtr.advanced(by: slabOffset(forLogicalSlot: item.logicalSlot))
                    let ok =
                        item.isZeroCopy
                        ? prefetchPool.waitClaimed(slot: item.poolSlot)
                        : prefetchPool.waitAndCopyClaimed(slot: item.poolSlot, destination: dest, expectedBytes: item.expected)
                    if !ok {
                        try item.reader.readBatch([item.fallbackReq])
                    }
                }
                for dItem in perSliceDemandHandles where !sliceReady[dItem.missOrdinal] {
                    try dItem.handle.wait()
                }
                guard
                    let singleCB2 = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                        ?? context.commandQueue.makeCommandBuffer(),
                    let enc2 = context.makeDecodeComputeEncoder(singleCB2)
                else {
                    throw MetalBackendError.encoderCreationFailed
                }
                MetalOps.dispatchPerSlotSlicedMoEQ4(
                    context: context, encoder: enc2,
                    slab: expertSlab, descriptors: scratchMoEDescriptors,
                    descriptorsOffset: residentCount * MemoryLayout<FusedSliceDescriptor>.stride,
                    numSlots: missingCount, maxChannelCount: maxMissingChannels,
                    x: scratchHCOut, hidden: state.moeHidden,
                    perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim,
                    planarQ4: isPlanarQ4
                )
                MetalOps.dispatchCanonicalMoEReduceShared(
                    context: context, encoder: enc2,
                    perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
                    outVec: state.moePartialOut, routingWeights: routingWeights,
                    totalSlots: slices.count, outDim: configuration.hiddenDim
                )
                if preMLP && additionalState.mlpInjectPrecomputedLayer != layer {
                    dispatchDenseGEMV(
                        isBF16: mlpHandles.mlpInjectIsBF16, encoder: enc2,
                        weights: mlpHandles.mlpInject, x: state.normedWide, y: scratchMLPInjectLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                    additionalState.mlpInjectPrecomputedLayer = layer
                }
                enc2.endEncoding()
                cb2 = singleCB2
            }
        }
        let cb2ID =
            profMiss ? context.attachCausalGPUExecutionProbe(cb2, hwOp: .gpuMissingHWExec, layer: layerU8, auxID: UInt32(missingCount)) : 0
        if profMiss {
            cpMiss.record(op: .gpuMissingSubmit, flags: CausalEventFlags.instant, layer: layerU8, auxID: UInt32(missingCount), cbID: cb2ID)
        }
        // 4) Single host wait at the end of CB2 — launch L+1 NVMe prefetches inside CB2's GPU window
        // (unless already launched early via `specPrefetchLaunchedEarly`)!
        if Self.gpuProfilingEnabled {
            cb2.commit()
            if inlineSpec, let cb1 = cb1Opt {
                cb1.waitUntilCompleted()
                launchAsyncLayerPrefetch(
                    targetLayer: layer + 1, routerSlot: routerSlot,
                    topK: Self.specRouterTopK, maxPerLayer: 6, maxInFlight: 10, cache: specPrefetchCache
                )
            }
            if let whileGPUWaiting { try whileGPUWaiting() }
            cb2.waitUntilCompleted()
            if let cb1 = cb1Opt {
                cb1.waitUntilCompleted()
                guard cb1.status == .completed else {
                    throw DistributedBackendError.gpuExecutionFailed(cb1.error.map(String.init(describing:)) ?? "cb1")
                }
            }
            guard cb2.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(cb2.error.map(String.init(describing:)) ?? "cb2")
            }
        } else {
            let fast = try context.commitAndSpinWait(
                cb2,
                whileWaiting: { [self] in
                    if !specPrefetchLaunchedEarly {
                        if gpuInlineSpec, let cb1 = cb1Opt {
                            guard context.waitCompletionTicket(cb1Ticket, fallbackCommandBuffer: cb1) else {
                                throw DistributedBackendError.gpuExecutionFailed(
                                    cb1.error?.localizedDescription ?? "status=\(cb1.status.rawValue)"
                                )
                            }
                            launchAsyncLayerPrefetch(
                                targetLayer: layer + 1, routerSlot: routerSlot,
                                topK: Self.specRouterTopK,
                                maxPerLayer: Self.specPrefetchMaxPerLayer,
                                maxInFlight: Self.specPrefetchMaxInFlight,
                                cache: specPrefetchCache
                            )
                        } else if missSpecHandledByANE, deferredANEMissLogits != nil {
                            aneSpecRouter?.waitUntilIdle()
                            if aneDoneBox.isDone {
                                launchAsyncLayerPrefetch(
                                    targetLayer: layer + 1, routerSlot: routerSlot,
                                    topK: Self.specRouterTopK,
                                    maxPerLayer: Self.specPrefetchMaxPerLayer,
                                    maxInFlight: Self.specPrefetchMaxInFlight,
                                    cache: specPrefetchCache
                                )
                            }
                        }
                    }
                    if !preEncodedDuringIOWait, let whileGPUWaiting {
                        try whileGPUWaiting()
                    }
                })
            if !fast {
                if let cb1 = cb1Opt {
                    cb1.waitUntilCompleted()
                    guard cb1.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(cb1.error.map(String.init(describing:)) ?? "cb1")
                    }
                }
                if let w1 = wave1CBOpt {
                    w1.waitUntilCompleted()
                    guard w1.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(w1.error.map(String.init(describing:)) ?? "wave1")
                    }
                }
                guard cb2.status == .completed else {
                    throw DistributedBackendError.gpuExecutionFailed(cb2.error.map(String.init(describing:)) ?? "cb2")
                }
            }
        }
        for (slot, key) in loadedSlots {
            expertSlotKeys[slot] = key
        }
        if profMiss {
            cpMiss.record(
                op: .gpuMissingHostDone, flags: CausalEventFlags.instant, layer: layerU8, auxID: UInt32(missingCount), cbID: cb2ID)
        }
        if enableTimingLedger || Self.gpuProfilingEnabled {
            let totalElapsed = DispatchTime.now().uptimeNanoseconds &- wallStart
            if enableTimingLedger {
                timingLedger.append(
                    DistributedBackendLedgerEntry(
                        operation: "moe.async_nvme_and_compute", resource: .nvme, durationNanoseconds: totalElapsed
                    ))
            }
            if Self.gpuProfilingEnabled {
                let g1: UInt64
                if let cb1 = cb1Opt {
                    let s1 = cb1.gpuStartTime, e1 = cb1.gpuEndTime
                    g1 = s1 > 0 && e1 >= s1 ? UInt64((e1 - s1) * 1_000_000_000) : 0
                } else {
                    g1 = 0
                }
                let s2 = cb2.gpuStartTime, e2 = cb2.gpuEndTime
                let g2 = s2 > 0 && e2 >= s2 ? UInt64((e2 - s2) * 1_000_000_000) : 0
                var entry = gpuProfileEntries["moe.async_overlapped"] ?? DistributedGPUProfileEntry()
                entry.calls += 1
                entry.wallNanoseconds &+= totalElapsed
                entry.gpuNanoseconds &+= (g1 &+ g2)
                gpuProfileEntries["moe.async_overlapped"] = entry
            }
        }
        return state.moePartialOut
    }

    public func routedQ4BatchPartial(
        layer: Int,
        inputs: [[Float]],
        allRoutes: [[UnshardedRoute]],
        uniqueSlices: [DistributedRoutedSlice],
        skipInputCopy: Bool = false
    ) throws -> [[Float]] {
        _ = try drainPendingClaimedIO()
        let batchSize = inputs.count
        guard batchSize > 0, batchSize == allRoutes.count else {
            throw DistributedBackendError.invalidShape("routedQ4BatchPartial")
        }
        // The production routed gate/up path uses Metal Q4. The hot-expert
        // ANE feasibility test was slower than this path.
        if expertQ3Store != nil {
            var sliceByExpert: [Int: DistributedRoutedSlice] = [:]
            for s in uniqueSlices { sliceByExpert[s.route.expertID] = s }
            return try zip(inputs, allRoutes).map { input, routes in
                let tokenSlices = try routes.map { r -> DistributedRoutedSlice in
                    guard let base = sliceByExpert[r.expertID] else {
                        throw DistributedBackendError.missingPlacement("batch_q3_e\(r.expertID)")
                    }
                    return DistributedRoutedSlice(route: r, cache: base.cache, slice: base.slice)
                }
                return try routedQ4Partial(layer: layer, input: input, slices: tokenSlices)
            }
        }
        var descriptors: [PrefillExpertSliceDescriptor] = []
        descriptors.reserveCapacity(uniqueSlices.count)
        for routed in uniqueSlices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: UInt64(base),
                    downByteOffset: UInt64(base + gateUp),
                    expertID: UInt32(routed.route.expertID),
                    channelCount: UInt32(channels)
                ))
        }
        let plan = try PrefillExpertBatchPlan(
            tokenRoutes: allRoutes.map { tokenRoutes in
                tokenRoutes.map {
                    PrefillExpertRoute(expertID: UInt32($0.expertID), routingWeight: $0.weight)
                }
            },
            availableSlices: descriptors
        )
        guard batchSize <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("routedQ4BatchPartial batch")
        }
        let batchBuffers: PrefillExpertBatchBuffers
        if let existing = scratchExpertBatchBuffers {
            batchBuffers = existing
        } else {
            let created = try PrefillExpertBatchBuffers(
                context: context, maxTokens: Self.maxBatchTokens, maxTopK: 10,
                maxChannels: 192, hiddenDim: configuration.hiddenDim
            )
            scratchExpertBatchBuffers = created
            batchBuffers = created
        }
        try batchBuffers.update(plan: plan)
        let pb = try ensurePrefillBatchScratchBuffers()
        let xBuf = pb.input
        if !skipInputCopy {
            let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
            for t in 0..<batchSize {
                let base = t * configuration.hiddenDim
                for i in 0..<configuration.hiddenDim {
                    xPtr[base + i] = Float(Float16(inputs[t][i]))
                }
            }
        }
        let outBuf = pb.output
        try gpu("moe.routed_q4_batch") { command in
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: context, commandBuffer: command,
                slab: expertSlab, batch: batchBuffers,
                x: xBuf, out: outBuf, hiddenDim: configuration.hiddenDim,
                planarQ4: isPlanarQ4
            )
        }
        let outPtr = outBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        return (0..<batchSize).map { t in
            let base = t * configuration.hiddenDim
            return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim { buf[i] = outPtr[base + i] }
                count = configuration.hiddenDim
            }
        }
    }

    /// Starts the batched shared-expert GPU command buffer asynchronously so NVMe
    /// expert miss loading can overlap with GPU shared-expert compute.
    public func beginSharedBatchPartial(
        layer: Int, inputs: [[Float]], sharedSlice: ExpertSlice
    ) throws -> MTLCommandBuffer? {
        _ = try drainPendingClaimedIO()
        guard !anePrefillActive || anePrefillRegistry == nil else { return nil }
        let batchSize = inputs.count
        guard batchSize > 0, batchSize <= Self.maxBatchTokens else { return nil }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard weights.channels <= 192 else { return nil }
        let pb = try ensurePrefillBatchScratchBuffers()
        let xBuf = pb.input
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        for t in 0..<batchSize {
            let base = t * configuration.hiddenDim
            for i in 0..<configuration.hiddenDim {
                xPtr[base + i] = Float(Float16(inputs[t][i]))
            }
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw MetalBackendError.encoderCreationFailed
        }
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.fusedGateUpScalar, tilesOffset: 0, x: xBuf, y: pb.expertGate,
            rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
        )
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.fusedGateUpScalar, tilesOffset: weights.channels * weights.rowBytes,
            x: xBuf, y: pb.expertUp,
            rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
        )
        try encodeSharedScalarGEMM(
            weights: weights, commandBuffer: command,
            x: xBuf, y: pb.scalar, tokenCount: batchSize
        )
        try MetalOps.encodeSharedSwiGLUFP16(
            context: context, commandBuffer: command,
            gate: pb.expertGate, up: pb.expertUp,
            out: pb.expertHidden, count: batchSize * weights.channels
        )
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.down, x: pb.expertHidden, y: pb.expertDown,
            rows: configuration.hiddenDim, cols: weights.channels, tokenCount: batchSize
        )
        command.commit()
        return command
    }

    /// Reads back the result of a previously committed `beginSharedBatchPartial` command buffer.
    public func finishSharedBatchPartial(
        batchSize: Int, pendingShared: MTLCommandBuffer
    ) throws -> [[Float]] {
        pendingShared.waitUntilCompleted()
        guard pendingShared.status == .completed else {
            throw DistributedBackendError.gpuExecutionFailed(
                pendingShared.error?.localizedDescription ?? "shared status=\(pendingShared.status.rawValue)"
            )
        }
        guard let pb = prefillBatchScratchBuffers else { return [] }
        let dPtr = pb.expertDown.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        let lPtr = pb.scalar.contents().bindMemory(to: Float.self, capacity: batchSize)
        return (0..<batchSize).map { t in
            let l = Float(Float16(lPtr[t]))
            let s = 1.0 / (1.0 + exp(-l))
            let base = t * configuration.hiddenDim
            return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim {
                    buf[i] = Float(Float16(dPtr[base + i])) * s
                }
                count = configuration.hiddenDim
            }
        }
    }

    /// Ensure the shared-expert scratch buffers exist before a background ANE
    /// projection and the main GPU routed MoE start touching them.
    public func prepareSharedANEScratch() throws {
        _ = try ensurePrefillBatchScratchBuffers()
    }

    /// Shared-expert gate/up/scalar fill on the ANE. This method issues no GPU
    /// command, so it can run on a background thread while the main thread runs
    /// routed Q4 MoE against the same scratch set (disjoint fields).
    public func prepareSharedANEGateUp(layer: Int, inputs: [[Float]]) throws {
        guard anePrefillActive, anePrefillRegistry != nil else {
            throw ANEPrefillError.invalidInput
        }
        let batchSize = inputs.count
        guard batchSize > 0, batchSize <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("prepareSharedANEGateUp batch")
        }
        let pb = try ensurePrefillBatchScratchBuffers()
        let sharedGateOutput = try aneProjectBatch(
            layer: layer, stage: .moeSharedGate, inputs: inputs
        )
        let upOutput = try aneProjectBatch(
            layer: layer, stage: .moeSharedUp, inputs: inputs
        )
        let sharedGateProjOutput = try aneProjectBatch(
            layer: layer, stage: .moeSharedGateProj, inputs: inputs
        )
        try copy(sharedGateProjOutput.flatMap { $0 }.map(Float.init), to: pb.expertGate)
        try copy(sharedGateOutput.flatMap { $0 }.map(Float.init), to: pb.scalar)
        try copy(upOutput.flatMap { $0 }.map(Float.init), to: pb.expertUp)
    }

    /// GPU SwiGLU + shared-down from the gate/up/scalar tensors already placed
    /// by `prepareSharedANEGateUp`.
    public func sharedBatchPartialPrepared(
        layer: Int, inputs: [[Float]], sharedSlice: ExpertSlice
    ) throws -> [[Float]] {
        _ = try drainPendingClaimedIO()
        let batchSize = inputs.count
        guard batchSize > 0 else { return [] }
        guard batchSize <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("sharedBatchPartialPrepared batch")
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard weights.channels <= 192 else {
            throw DistributedBackendError.invalidShape("sharedBatchPartialPrepared channels")
        }
        let pb = try ensurePrefillBatchScratchBuffers()
        let gateBuf = pb.expertGate
        let upBuf = pb.expertUp
        let scalarBuf = pb.scalar
        let hiddenBuf = pb.expertHidden
        let downBuf = pb.expertDown
        try gpu("shared.batch_down") { command in
            try MetalOps.encodeSharedSwiGLUFP16(
                context: context, commandBuffer: command,
                gate: gateBuf, up: upBuf, out: hiddenBuf, count: batchSize * weights.channels
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: weights.down, x: hiddenBuf, y: downBuf,
                rows: configuration.hiddenDim, cols: weights.channels, tokenCount: batchSize
            )
        }
        let dPtr = downBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        let lPtr = scalarBuf.contents().bindMemory(to: Float.self, capacity: batchSize)
        return (0..<batchSize).map { t in
            let l = Float(Float16(lPtr[t]))
            let s = 1.0 / (1.0 + exp(-l))
            let base = t * configuration.hiddenDim
            return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim {
                    buf[i] = Float(Float16(dPtr[base + i])) * s
                }
                count = configuration.hiddenDim
            }
        }
    }

    public func sharedBatchPartial(
        layer: Int, inputs: [[Float]], sharedSlice: ExpertSlice,
        useANEOverride: Bool? = nil
    ) throws -> [[Float]] {
        _ = try drainPendingClaimedIO()
        let batchSize = inputs.count
        guard batchSize > 0 else { return [] }
        guard batchSize <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("sharedBatchPartial batch")
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard weights.channels <= 192 else {
            throw DistributedBackendError.invalidShape("sharedBatchPartial channels")
        }
        let pb = try ensurePrefillBatchScratchBuffers()
        let xBuf = pb.input
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        for t in 0..<batchSize {
            let base = t * configuration.hiddenDim
            for i in 0..<configuration.hiddenDim {
                xPtr[base + i] = Float(Float16(inputs[t][i]))
            }
        }
        let gateBuf = pb.expertGate
        let upBuf = pb.expertUp
        let scalarBuf = pb.scalar
        let hiddenBuf = pb.expertHidden
        let downBuf = pb.expertDown
        let useANE = useANEOverride ?? (anePrefillActive && anePrefillRegistry != nil)
        if useANE {
            // Shared-expert gate/up and the scalar shared gate run on the ANE
            // for this path; a missing partition fails closed in `aneProjectBatch`.
            let sharedGateOutput = try aneProjectBatch(
                layer: layer, stage: .moeSharedGate, inputs: inputs
            )
            let upOutput = try aneProjectBatch(
                layer: layer, stage: .moeSharedUp, inputs: inputs
            )
            let sharedGateProjOutput = try aneProjectBatch(
                layer: layer, stage: .moeSharedGateProj, inputs: inputs
            )
            try copy(sharedGateProjOutput.flatMap { $0 }.map(Float.init), to: gateBuf)
            try copy(sharedGateOutput.flatMap { $0 }.map(Float.init), to: scalarBuf)
            try copy(upOutput.flatMap { $0 }.map(Float.init), to: upBuf)
        }
        try gpu("shared.batch_gemm") { command in
            if !useANE {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: weights.fusedGateUpScalar, tilesOffset: 0, x: xBuf, y: gateBuf,
                    rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: weights.fusedGateUpScalar, tilesOffset: weights.channels * weights.rowBytes,
                    x: xBuf, y: upBuf,
                    rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
                )
                try encodeSharedScalarGEMM(
                    weights: weights, commandBuffer: command,
                    x: xBuf, y: scalarBuf, tokenCount: batchSize
                )
            }
            try MetalOps.encodeSharedSwiGLUFP16(
                context: context, commandBuffer: command,
                gate: gateBuf, up: upBuf, out: hiddenBuf, count: batchSize * weights.channels
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: weights.down, x: hiddenBuf, y: downBuf,
                rows: configuration.hiddenDim, cols: weights.channels, tokenCount: batchSize
            )
        }
        let dPtr = downBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        let lPtr = scalarBuf.contents().bindMemory(to: Float.self, capacity: batchSize)
        return (0..<batchSize).map { t in
            let l = Float(Float16(lPtr[t]))
            let s = 1.0 / (1.0 + exp(-l))
            let base = t * configuration.hiddenDim
            return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim {
                    buf[i] = Float(Float16(dPtr[base + i])) * s
                }
                count = configuration.hiddenDim
            }
        }
    }

    public var prefetchTelemetry: (scheduled: Int, served: Int) {
        (prefetchPool.scheduledCount, prefetchPool.servedCount)
    }

    public var decodeLookaheadTelemetry: (probes: UInt64, harvests: UInt64, submitted: UInt64) {
        decodeLookaheadCounterLock.lock()
        defer { decodeLookaheadCounterLock.unlock() }
        return (decodeLookaheadProbes, decodeLookaheadHarvests, decodeLookaheadSubmitted)
    }

    private func noteDecodeLookaheadProbe() {
        guard Self.decodeLookaheadGPUEnabled else { return }
        decodeLookaheadCounterLock.lock()
        decodeLookaheadProbes &+= 1
        decodeLookaheadCounterLock.unlock()
    }

    private func submitDecodeLookaheadCandidates(
        targetLayer: Int, logitsPtr: UnsafePointer<Float>, topK: Int,
        maxNewReads: Int, cache: SynchronizedGlobalExpertCache
    ) {
        guard Self.decodeLookaheadGPUEnabled, let stager = lookaheadStager,
            topK > 0, maxNewReads > 0, targetLayer >= 0, targetLayer < 48
        else { return }
        decodeLookaheadCounterLock.lock()
        decodeLookaheadHarvests &+= 1
        decodeLookaheadCounterLock.unlock()
        var expertIDs: [Int] = []
        let boundedTopK = min(topK, UnshardedMath.maxTopExpertCandidates)
        UnshardedMath.topExpertIDsFromPointer(
            logitsPtr, count: 512, topK: boundedTopK, into: &expertIDs)
        var requests: [LookaheadRequest] = []
        requests.reserveCapacity(min(maxNewReads, expertIDs.count))
        for expertID in expertIDs {
            let key = ExpertKey(layer: UInt8(targetLayer), expert: UInt16(expertID))
            if cache.contains(key) || stager.contains(key) { continue }
            requests.append(LookaheadRequest(key: key, priority: 2))
            if requests.count >= maxNewReads { break }
        }
        guard !requests.isEmpty else { return }
        decodeLookaheadCounterLock.lock()
        decodeLookaheadSubmitted &+= UInt64(requests.count)
        decodeLookaheadCounterLock.unlock()
        stager.submit(requests, generation: UInt64(targetLayer + 1))
    }

    public var hasANEPrefillBatchRouter: Bool {
        anePrefillBatchRouter != nil || anePrefillSplitRouter != nil
    }

    /// Re-warm the ANE HC models after the GPU dense/expert prewarm, which
    /// runs later in service startup and can evict the ANE model pages.
    public func prewarmANEPrefill() throws {
        try anePrefillSplitRouter?.prewarmModels()
        try anePrefillBatchRouter?.prewarmModels()
    }

    public var anePrefillBatchTelemetry: UInt64 {
        (anePrefillBatchRouter?.telemetryDispatchedLayers ?? 0)
            + (anePrefillSplitRouter?.telemetryDispatchedLayers ?? 0)
    }

    public var aneSpecTelemetry: UInt64 {
        aneSpecRouter?.telemetryDispatchedLayers ?? 0
    }

    internal func submitLookahead(
        _ keys: [ExpertKey], generation: UInt64, priority: UInt8 = 0
    ) {
        guard let stager = lookaheadStager, !keys.isEmpty else { return }
        stager.submit(
            keys.map { LookaheadRequest(key: $0, priority: priority) },
            generation: generation)
    }

    internal var lookaheadStats: LookaheadStats? {
        lookaheadStager?.stats
    }

    internal func makeLookaheadReadPlan(for key: ExpertKey) -> StagedReadPlan? {
        guard let slice = try? layout.routedSlice(
            layer: key.layer, expert: key.expert, rank: rank)
        else { return nil }
        let expected = alignedExpertBytes(
            channels: Int(slice.channelCount), tileBytes: 36)
        if let lz = activeLZMESHStore,
            let entry = lz.entry(layer: Int(key.layer), expert: Int(key.expert))
        {
            return StagedReadPlan(
                reader: lz.reader,
                fileOffset: entry.fileOffset,
                logicalSlotBytes: expected,
                physReadBytes: entry.physAlignedBytes,
                lzmeshCompressedBytes: entry.compressedBytes,
                lzmeshRawOutputBytes: entry.rawUnpaddedBytes
            )
        }
        guard let placement = try? routedExpertPlacement(
                layer: Int(key.layer), expert: Int(key.expert), slice: slice),
            let url = resolvedPayloads[placement.payloadPath],
            let r = try? reader(path: placement.payloadPath, url: url),
            placement.payloadRange.length == UInt64(expected)
        else { return nil }
        return StagedReadPlan(
            reader: r,
            fileOffset: placement.payloadRange.offset,
            logicalSlotBytes: expected,
            physReadBytes: expected,
            lzmeshCompressedBytes: 0,
            lzmeshRawOutputBytes: 0
        )
    }

    private func isLookaheadResident(_ key: ExpertKey) -> Bool {
        if let l2 = l2VictimCache, l2.contains(key) { return true }
        return expertSlotKeys.contains { $0 == key }
    }

    public func prefetchExpertKeys(_ keys: [ExpertKey]) {
        guard !enableExpertRollbackBackups, !keys.isEmpty else { return }
        let resident = Set(expertSlotKeys.compactMap { $0 })
        var items: [PrefetchEnqueueItem] = []
        for key in keys where !resident.contains(key) {
            guard let slice = try? layout.routedSlice(layer: key.layer, expert: key.expert, rank: rank) else { continue }
            let expected = alignedExpertBytes(channels: Int(slice.channelCount), tileBytes: 36)
            if let lz = activeLZMESHStore, let entry = lz.entry(layer: Int(key.layer), expert: Int(key.expert)) {
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: lz.reader,
                        fileOffset: entry.fileOffset,
                        logicalSlotBytes: expected,
                        physReadBytes: entry.physAlignedBytes,
                        lzmeshCompressedBytes: entry.compressedBytes,
                        lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                    ))
            } else {
                guard let placement = try? routedExpertPlacement(layer: Int(key.layer), expert: Int(key.expert), slice: slice),
                    let url = resolvedPayloads[placement.payloadPath],
                    let r = try? reader(path: placement.payloadPath, url: url),
                    placement.payloadRange.length == UInt64(expected)
                else { continue }
                items.append(
                    PrefetchEnqueueItem(
                        key: key,
                        reader: r,
                        fileOffset: placement.payloadRange.offset,
                        logicalSlotBytes: expected
                    ))
            }
        }
        prefetchPool.enqueueItems(items, maxInFlight: 20)
    }

    public func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws {
        if prefillLoadStatsEnabled {
            prefillLoadStats = PrefillLoadStats()
        }
        let stager = lookaheadStager
        stager?.setDemandActive(true)
        defer { stager?.setDemandActive(false) }
        if !enableExpertRollbackBackups {
            if let q3Store = expertQ3Store {
                var q3Reqs: [(entry: ExpertQ3Entry, bufferOffset: Int)] = []
                var loadedSlots: [(Int, ExpertKey)] = []
                for routed in slices {
                    let slot = routed.cache.slotIndex
                    guard slot >= 0, slot < cacheCapacity else {
                        throw DistributedBackendError.invalidCacheSlot(slot)
                    }
                    let placement = try expertPlacement(routed: routed)
                    let placementLayer = try Self.expertLayer(placement: placement)
                    if let activeLayer = activeExpertLayer, activeLayer != placementLayer {
                        throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                    }
                    let layerVal = UInt8(placementLayer)
                    let expertVal = UInt16(routed.route.expertID)
                    guard let entry = q3Store.entry(layer: layerVal, expert: expertVal) else {
                        throw DistributedBackendError.missingPlacement("q3_l\(layerVal)_e\(expertVal)")
                    }
                    q3Reqs.append((entry: entry, bufferOffset: slabOffset(forLogicalSlot: slot)))
                    loadedSlots.append((slot, ExpertKey(layer: layerVal, expert: expertVal)))
                }
                if !q3Reqs.isEmpty {
                    if prefillLoadStatsEnabled {
                        prefillLoadStats.diskReads += q3Reqs.count
                        prefillLoadStats.diskBytes += q3Reqs.reduce(0) { $0 + $1.entry.byteLength }
                    }
                    try measure(.nvme, operation: "experts.load") {
                        try q3Store.loadBatch(into: expertSlab, requests: q3Reqs)
                    }
                }
                for (slot, key) in loadedSlots {
                    expertSlotKeys[slot] = key
                }
                return
            }
            var diskRequests: [(NVMeSliceReader, SliceReadRequest, Int, ExpertKey)] = []
            var loadedSlots: [(Int, ExpertKey)] = []
            for routed in slices {
                let slot = routed.cache.slotIndex
                guard slot >= 0, slot < cacheCapacity else {
                    throw DistributedBackendError.invalidCacheSlot(slot)
                }
                let placement = try expertPlacement(routed: routed)
                let expected = alignedExpertBytes(channels: Int(routed.slice.channelCount), tileBytes: 36)
                guard expected <= slotCapacityBytes(forLogicalSlot: slot) else {
                    throw DistributedBackendError.invalidCacheSlot(slot)
                }
                guard placement.payloadRange.length == UInt64(expected) else {
                    throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                }
                let placementLayer = try Self.expertLayer(placement: placement)
                if let activeLayer = activeExpertLayer, activeLayer != placementLayer {
                    throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                }
                let key = ExpertKey(
                    layer: UInt8(placementLayer),
                    expert: UInt16(routed.route.expertID)
                )
                let prevPhys = logicalToPhysicalSlot[slot]
                if Self.zeroCopyPrefetchEnabled {
                    let evictedMeta = evictedL1Metadata(forSlot: slot, replacingWith: key)
                    if let readyPhys = prefetchPool.trySwapIfCompleted(
                        key: key,
                        callerPhysicalSlot: prevPhys,
                        expectedBytes: expected,
                        evictedL1: evictedMeta
                    ) {
                        expertSlotKeys[slot] = nil
                        logicalToPhysicalSlot[slot] = readyPhys
                        loadedSlots.append((slot, key))
                        if prefillLoadStatsEnabled { prefillLoadStats.poolHits += 1 }
                        continue
                    } else if let claim = prefetchPool.tryClaimScheduledForSwap(
                        key: key,
                        callerPhysicalSlot: prevPhys,
                        expectedBytes: expected,
                        evictedL1: evictedMeta
                    ) {
                        expertSlotKeys[slot] = nil
                        logicalToPhysicalSlot[slot] = claim.targetPhysicalSlot
                        if prefetchPool.waitClaimed(slot: claim.poolSlot) {
                            loadedSlots.append((slot, key))
                            if prefillLoadStatsEnabled { prefillLoadStats.poolHits += 1 }
                            continue
                        }
                    }
                }
                if let oldKey = expertSlotKeys[slot], oldKey != key {
                    saveEvictedPhysicalSlotToL2(slot: slot, physicalSlot: logicalToPhysicalSlot[slot])
                    expertSlotKeys[slot] = nil
                }
                if let l2 = l2VictimCache, l2.contains(key) {
                    let l2Dest = expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot))
                    if l2.tryTakeAndCopy(key: key, destination: l2Dest, expectedBytes: expected) {
                        expertSlotKeys[slot] = key
                        if prefillLoadStatsEnabled { prefillLoadStats.l2Hits += 1 }
                        lookaheadStager?.noteConsumed(key)
                        continue
                    }
                }
                if !Self.zeroCopyPrefetchEnabled {
                    let copyDest = expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot))
                    if prefetchPool.waitAndCopyIfReady(key: key, destination: copyDest, expectedBytes: expected) {
                        loadedSlots.append((slot, key))
                        if prefillLoadStatsEnabled { prefillLoadStats.poolHits += 1 }
                        continue
                    }
                }
                let dest = expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot))
                let slotCap = slotCapacityBytes(forLogicalSlot: slot)
                if let lz = activeLZMESHStore, let entry = lz.entry(layer: Int(key.layer), expert: Int(key.expert)) {
                    diskRequests.append(
                        (
                            lz.reader,
                            SliceReadRequest(
                                fileOffset: entry.fileOffset,
                                byteCount: entry.physAlignedBytes,
                                destination: dest,
                                destinationCapacityBytes: slotCap,
                                lzmeshCompressedBytes: entry.compressedBytes,
                                lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                            ), slot, key
                        ))
                } else {
                    guard let url = resolvedPayloads[placement.payloadPath] else {
                        throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
                    }
                    let reader = try reader(path: placement.payloadPath, url: url)
                    diskRequests.append(
                        (
                            reader,
                            SliceReadRequest(
                                fileOffset: placement.payloadRange.offset,
                                byteCount: expected,
                                destination: dest,
                                destinationCapacityBytes: slotCap
                            ), slot, key
                        ))
                }
                loadedSlots.append((slot, key))
            }
            if !diskRequests.isEmpty {
                let grouped = Dictionary(grouping: diskRequests, by: { ObjectIdentifier($0.0) })
                for group in grouped.values {
                    let reader = group[0].0
                    try measure(.nvme, operation: "experts.load") {
                        try reader.readBatch(group.map(\.1))
                    }
                    if prefillLoadStatsEnabled {
                        prefillLoadStats.diskReads += group.count
                        prefillLoadStats.diskBytes += group.reduce(0) { $0 + $1.1.byteCount }
                    }
                }
            }
            for (slot, key) in loadedSlots {
                expertSlotKeys[slot] = key
            }
            return
        }
        rollbackExpertSlices()
        let requests = try slices.map { routed -> (NVMeSliceReader, SliceReadRequest, Int, MTLBuffer, Int, ExpertKey) in
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let placement = try expertPlacement(routed: routed)
            let expected = alignedExpertBytes(channels: Int(routed.slice.channelCount), tileBytes: 36)
            guard expected <= slotCapacityBytes(forLogicalSlot: slot) else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            guard placement.payloadRange.length == UInt64(expected) else {
                throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
            }
            let key = ExpertKey(
                layer: UInt8(try activeExpertLayer ?? Self.expertLayer(placement: placement)),
                expert: UInt16(routed.route.expertID)
            )
            let staging = try context.makeSharedBuffer(byteCount: expected, allowHeap: false)
            if let lz = activeLZMESHStore, let entry = lz.entry(layer: Int(key.layer), expert: Int(key.expert)) {
                return (
                    lz.reader,
                    SliceReadRequest(
                        fileOffset: entry.fileOffset,
                        byteCount: entry.physAlignedBytes,
                        destination: staging.contents(),
                        destinationCapacityBytes: staging.length,
                        lzmeshCompressedBytes: entry.compressedBytes,
                        lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                    ), slot, staging, expected, key
                )
            }
            guard let url = resolvedPayloads[placement.payloadPath] else {
                throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
            }
            let reader = try reader(path: placement.payloadPath, url: url)
            return (
                reader,
                SliceReadRequest(
                    fileOffset: placement.payloadRange.offset,
                    byteCount: expected,
                    destination: staging.contents(),
                    destinationCapacityBytes: staging.length
                ), slot, staging, expected, key
            )
        }
        let grouped = Dictionary(grouping: requests, by: { ObjectIdentifier($0.0) })
        for group in grouped.values {
            let reader = group[0].0
            try measure(.nvme, operation: "experts.load") {
                try reader.readBatch(group.map(\.1))
            }
        }
        for (_, _, slot, _, expected, _) in requests {
            let source = expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot))
            expertLoadBackups[slot] = Array(
                UnsafeBufferPointer(
                    start: source.assumingMemoryBound(to: UInt8.self), count: expected
                ))
            expertKeyBackups[slot] = expertSlotKeys[slot]
        }
        for (_, _, slot, staging, expected, key) in requests {
            memcpy(expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot)), staging.contents(), expected)
            expertSlotKeys[slot] = key
        }
    }

    public func commitExpertSlices() {
        expertLoadBackups.removeAll(keepingCapacity: true)
        expertKeyBackups.removeAll(keepingCapacity: true)
    }

    public func rollbackExpertSlices() {
        for (slot, bytes) in expertLoadBackups {
            _ = bytes.withUnsafeBytes {
                memcpy(expertSlab.contents().advanced(by: slabOffset(forLogicalSlot: slot)), $0.baseAddress, $0.count)
            }
        }
        for (slot, key) in expertKeyBackups { expertSlotKeys[slot] = key }
        expertLoadBackups.removeAll(keepingCapacity: true)
        expertKeyBackups.removeAll(keepingCapacity: true)
    }

    public func routedQ4Partial(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice]
    ) throws -> [Float] {
        _ = try drainPendingClaimedIO()
        guard !slices.isEmpty, slices.count <= 10,
            input.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("routed Q4") }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity,
                alignedExpertBytes(channels: channels, tileBytes: expertTileBytes) <= slotCapacityBytes(forLogicalSlot: slot)
            else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slabOffset(forLogicalSlot: slot)
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertGateUpNibbleTileBytes
            descriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                    channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                    routingWeight: routed.route.weight
                ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        try copy(input.map { Float(Float16($0)) }, to: state.blockIn)
        let descriptorBuffer = try buffer(descriptors)
        try gpu("moe.routed_q4") { command in
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: command,
                slab: expertSlab, descriptors: descriptorBuffer,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: state.blockIn, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim,
                expertBits: expertBits, planarQ4: isPlanarQ4
            )
        }
        return floats(state.moePartialOut, count: configuration.hiddenDim)
    }

    public func localRoutedActivationsFP16(slices: [DistributedRoutedSlice]) throws -> [Float16] {
        let count = slices.reduce(0) { $0 + Int($1.slice.channelCount) }
        guard !slices.isEmpty, slices.count <= 10, count <= state.moeHidden.length / 4 else {
            throw DistributedBackendError.invalidShape("routed activations")
        }
        return floats(state.moeHidden, count: count).map(Float16.init)
    }

    public func sharedPartial(layer: Int, input: [Float], slice: ExpertSlice) throws -> [Float] {
        guard input.count == configuration.hiddenDim else {
            throw DistributedBackendError.invalidShape("shared input")
        }
        let weights = try loadShared(layer: layer, slice: slice)
        let inDst = scratchSharedIn.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
        for i in 0..<configuration.hiddenDim { inDst[i] = Float(Float16(input[i])) }
        try gpu("shared.fused") { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            dispatchSharedGateUpScalar(
                weights: weights, encoder: enc,
                x: scratchSharedIn, y: scratchSharedGateUpScalar
            )
            MetalOps.dispatchSharedSwiGLUFP16(
                context: context, encoder: enc,
                gate: scratchSharedGateUpScalar, gateOffset: 0,
                up: scratchSharedGateUpScalar, upOffset: weights.channels * 4,
                out: scratchSharedHidden, count: weights.channels
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: weights.down, x: scratchSharedHidden, y: scratchSharedDown,
                rows: configuration.hiddenDim, cols: weights.channels
            )
            MetalOps.dispatchSharedScalarScale(
                context: context, encoder: enc,
                data: scratchSharedDown, logit: scratchSharedGateUpScalar,
                logitOffset: 2 * weights.channels * 4, count: configuration.hiddenDim
            )
            enc.endEncoding()
        }
        return floats(scratchSharedDown, count: configuration.hiddenDim)
    }

    public func execute(
        layer: Int, position: Int, kind: Qwen38Geometry.LayerKind,
        residual: [Float16], executor: DistributedLayerExecutor
    ) throws -> DistributedBackendExecution {
        timingLedger.removeAll(keepingCapacity: true)
        let checkpoint = additionalState.checkpoint(layer: layer, kind: kind, state: state)
        do {
            let result = try executor.execute(layer: layer, position: position, kind: kind, residual: residual)
            appendNetworkLedger(result.trace)
            return DistributedBackendExecution(result: result, ledger: timingLedger)
        } catch {
            additionalState.restore(checkpoint, state: state)
            appendNetworkLedger(executor.lastTrace)
            throw error
        }
    }

    func appendNetworkLedger(_ trace: [DistributedLayerTraceEntry]) {
        for entry in trace
        where entry.step == .attentionAllReduce || entry.step == .moeAllReduce
            || entry.step == .routedActivationObservation
        {
            timingLedger.append(
                DistributedBackendLedgerEntry(
                    operation: entry.step.rawValue, resource: .network,
                    durationNanoseconds: entry.durationNanoseconds
                ))
        }
    }

    func hcPrefix(layer: Int, phase: DistributedHCPhase) throws -> String {
        guard layer >= 0, layer < 48 else { throw DistributedBackendError.invalidShape("layer") }
        return "model.language_model.layers.\(layer)." + (phase == .attention ? "attn_hyper_connection" : "mlp_hyper_connection")
    }

    func q8Project(
        name: String, rows: Int, columns: Int, input: [Float],
        logicalRange: (offset: UInt64, length: UInt64)? = nil,
        logicalDimension: Int = 0
    ) throws -> [Float] {
        let localRows = logicalDimension == 0 ? logicalRange.map { Int($0.length) } ?? rows : rows
        let localColumns = logicalDimension == 1 ? logicalRange.map { Int($0.length) } ?? columns : columns
        let weight = try q8WeightBuffer(
            named: name, shape: [UInt64(rows), UInt64(columns)],
            logicalRange: logicalRange, logicalDimension: logicalDimension,
            expectedBytes: localRows * (localColumns / 64) * 68
        )
        return try q8ProjectExisting(
            buffer: weight, rows: localRows, columns: localColumns,
            input: input, operation: name
        )
    }

    func q8ProjectRaw(
        name: String, rows: Int, columns: Int, input: [Float],
        logicalRange: (offset: UInt64, length: UInt64)? = nil,
        logicalDimension: Int = 0
    ) throws -> [Float] {
        let localRows = logicalDimension == 0 ? logicalRange.map { Int($0.length) } ?? rows : rows
        let localColumns = logicalDimension == 1 ? logicalRange.map { Int($0.length) } ?? columns : columns
        let record = try denseWeightBuffer(
            named: name, shape: [UInt64(rows), UInt64(columns)],
            logicalRange: logicalRange, logicalDimension: logicalDimension,
            q8ExpectedBytes: localRows * (localColumns / 64) * 68,
            label: name
        )
        if record.isBF16 {
            return try bf16ProjectExistingRaw(
                buffer: record.buffer, rows: localRows, columns: localColumns,
                input: input, operation: name
            )
        }
        return try q8ProjectExistingRaw(
            buffer: record.buffer, rows: localRows, columns: localColumns,
            input: input, operation: name
        )
    }

    func bf16ProjectExistingRaw(
        buffer weights: MTLBuffer, rows: Int, columns: Int, input: [Float], operation: String
    ) throws -> [Float] {
        guard columns > 0, input.count == columns else {
            throw DistributedBackendError.invalidShape(operation)
        }
        let rounded = input.map { Float(Float16($0)) }
        let inputBuffer = try buffer(rounded)
        let output = try context.makeSharedBuffer(byteCount: rows * 4, allowHeap: false)
        try gpu(operation) { command in
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: command,
                weights: weights, x: inputBuffer, y: output, rows: rows, cols: columns
            )
        }
        return floats(output, count: rows)
    }

    func q8ProjectExistingRaw(
        buffer tiles: MTLBuffer, rows: Int, columns: Int, input: [Float], operation: String
    ) throws -> [Float] {
        guard columns > 0, columns % 64 == 0, input.count == columns else {
            throw DistributedBackendError.invalidShape(operation)
        }
        let rounded = input.map { Float(Float16($0)) }
        let inputBuffer = try buffer(rounded)
        let output = try context.makeSharedBuffer(byteCount: rows * 4, allowHeap: false)
        try gpu(operation) { command in
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: tiles, x: inputBuffer, y: output, rows: rows, cols: columns
            )
        }
        return floats(output, count: rows)
    }

    func q8ProjectBatch(
        input: [Float],
        projections: [(buffer: MTLBuffer, rows: Int)],
        columns: Int,
        operation: String
    ) throws -> [[Float]] {
        guard columns > 0, columns % 64 == 0, input.count == columns else {
            throw DistributedBackendError.invalidShape(operation)
        }
        let rounded = input.map { Float(Float16($0)) }
        let inputBuffer = try buffer(rounded)
        let outputs = try projections.map { try context.makeSharedBuffer(byteCount: $0.rows * 4, allowHeap: false) }
        try gpu(operation) { command in
            for (index, proj) in projections.enumerated() {
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: command,
                    tiles: proj.buffer, x: inputBuffer, y: outputs[index],
                    rows: proj.rows, cols: columns
                )
            }
        }
        return zip(outputs, projections).map { out, proj in
            floats(out, count: proj.rows).map { Float(Float16($0)) }
        }
    }

    func q8ProjectExisting(
        buffer tiles: MTLBuffer, rows: Int, columns: Int, input: [Float], operation: String
    ) throws -> [Float] {
        guard columns > 0, columns % 64 == 0, input.count == columns else {
            throw DistributedBackendError.invalidShape(operation)
        }
        let rounded = input.map { Float(Float16($0)) }
        let inputBuffer = try buffer(rounded)
        let output = try context.makeSharedBuffer(byteCount: rows * 4, allowHeap: false)
        try gpu(operation) { command in
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: tiles, x: inputBuffer, y: output, rows: rows, cols: columns
            )
        }
        return floats(output, count: rows).map { Float(Float16($0)) }
    }

    func bf16Buffer(named name: String, shape: [UInt64], label: String) throws -> MTLBuffer {
        if let fast = buffers[DistributedWeightKey(name: name, offset: 0, length: 0)] {
            return fast
        }
        let placement = try placement(named: name, shape: shape, logicalRange: nil, logicalDimension: 0)
        let elements = shape.reduce(UInt64(1), *)
        guard elements <= UInt64(Int.max) else { throw DistributedBackendError.invalidPlacement(label) }
        return try weightBuffer(placement: placement, expectedBytes: Int(elements) * 2)
    }

    /// Whether the package stores this record as raw bf16 (a tensor the
    /// converter promoted) rather than as an inline Q8/Q4 tile.
    func isBF16Weight(
        named name: String,
        logicalRange: (offset: UInt64, length: UInt64)?,
        logicalDimension: Int
    ) -> Bool {
        manifestPlacements(named: name).first {
            $0.logicalDimension == logicalDimension
                && $0.physicalRanks.contains(rank)
                && $0.logicalRange?.offset == logicalRange?.offset
                && $0.logicalRange?.length == logicalRange?.length
        }?.isPromotedBF16 ?? false
    }

    /// Reads a bf16 record, honouring the placement's slice.
    func bf16SliceBuffer(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?, logicalDimension: Int,
        label: String
    ) throws -> MTLBuffer {
        let placement = try placement(
            named: name, shape: shape,
            logicalRange: logicalRange, logicalDimension: logicalDimension
        )
        var elements = shape
        if let logicalRange, logicalDimension < elements.count {
            elements[logicalDimension] = logicalRange.length
        }
        let count = elements.reduce(UInt64(1), *)
        guard count <= UInt64(Int.max) else { throw DistributedBackendError.invalidPlacement(label) }
        return try weightBuffer(placement: placement, expectedBytes: Int(count) * 2)
    }

    /// Dense weight record plus its storage precision, so the call site can pick
    /// the matching GEMV instead of assuming an inline Q8 tile.
    func denseWeightBuffer(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?, logicalDimension: Int,
        q8ExpectedBytes: Int, label: String
    ) throws -> (buffer: MTLBuffer, isBF16: Bool) {
        if isBF16Weight(named: name, logicalRange: logicalRange, logicalDimension: logicalDimension) {
            let buffer = try bf16SliceBuffer(
                named: name, shape: shape, logicalRange: logicalRange,
                logicalDimension: logicalDimension, label: label
            )
            return (buffer, true)
        }
        let buffer = try q8WeightBuffer(
            named: name, shape: shape, logicalRange: logicalRange,
            logicalDimension: logicalDimension, expectedBytes: q8ExpectedBytes
        )
        return (buffer, false)
    }

    /// Encoder-form counterpart of `encodeDenseGEMV`. `xIsExactFP16` only selects
    /// an inline-Q8 kernel variant, so it is irrelevant on the bf16 path.
    func dispatchDenseGEMV(
        isBF16: Bool, encoder enc: MTLComputeCommandEncoder,
        weights: MTLBuffer, x: MTLBuffer, y: MTLBuffer,
        rows: Int, cols: Int, yOffset: Int = 0, xIsExactFP16: Bool = false
    ) {
        if isBF16 {
            MetalOps.dispatchBF16GEMV(
                context: context, encoder: enc, weights: weights,
                x: x, y: y, yOffset: yOffset, rows: rows, cols: cols,
                xIsExactFP16: xIsExactFP16
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights, x: x, y: y,
                yOffset: yOffset, rows: rows, cols: cols, xIsExactFP16: xIsExactFP16
            )
        }
    }

    /// Dispatches the GEMV that matches the record's storage precision.
    func encodeDenseGEMV(
        isBF16: Bool, commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, x: MTLBuffer, y: MTLBuffer, rows: Int, cols: Int
    ) throws {
        if isBF16 {
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: commandBuffer, weights: weights,
                x: x, y: y, rows: rows, cols: cols
            )
        } else {
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: commandBuffer, tiles: weights,
                x: x, y: y, rows: rows, cols: cols
            )
        }
    }

    /// Multi-token counterpart of `encodeDenseGEMV` for the batch HC/router GEMMs.
    func encodeDenseGEMM(
        isBF16: Bool, commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer, x: MTLBuffer, y: MTLBuffer,
        rows: Int, cols: Int, tokenCount: Int
    ) throws {
        if isBF16 {
            try MetalOps.encodeBF16GEMM(
                context: context, commandBuffer: commandBuffer, weights: weights,
                x: x, y: y, rows: rows, cols: cols, tokenCount: tokenCount
            )
        } else {
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: commandBuffer, tiles: weights,
                x: x, y: y, rows: rows, cols: cols, tokenCount: tokenCount
            )
        }
    }

    /// Dispatches the fused shared gate/up rows plus the scalar logit row,
    /// splitting the promoted bf16 gate out of the Q8 tile buffer.
    func dispatchSharedGateUpScalar(
        weights: DistributedSharedWeights, encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer, y: MTLBuffer, xIsExactFP16: Bool = false
    ) {
        let q8Rows = 2 * weights.channels
        let K = configuration.hiddenDim
        if let gate = weights.gateBF16 {
            let canFuse =
                MetalContext.useFusedQ8BF16Tail
                && K % 64 == 0
                && !(xIsExactFP16 && K <= 2560 && q8Rows >= MetalContext.q8SXHMinRows && !MetalContext.useFusedTailSXH)
            if canFuse {
                MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                    context: context, encoder: enc,
                    tiles: weights.fusedGateUpScalar, q8Rows: q8Rows, q8YOffsetElements: 0, roundQ8Rows: 0,
                    bf0: gate, bf0Rows: 1, bf0YOffsetElements: q8Rows, roundBF0Rows: 0,
                    x: x, y: y, cols: K, xIsExactFP16: xIsExactFP16
                )
            } else {
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: weights.fusedGateUpScalar,
                    x: x, y: y, rows: q8Rows, cols: K,
                    xIsExactFP16: xIsExactFP16
                )
                MetalOps.dispatchBF16GEMV(
                    context: context, encoder: enc, weights: gate, x: x, y: y,
                    yOffset: q8Rows * 4, rows: 1, cols: K
                )
            }
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.fusedGateUpScalar,
                x: x, y: y, rows: q8Rows + 1, cols: K,
                xIsExactFP16: xIsExactFP16
            )
        }
    }

    /// Batch counterpart of `dispatchSharedGateUpScalar` for the scalar logit row.
    func encodeSharedScalarGEMM(
        weights: DistributedSharedWeights, commandBuffer: MTLCommandBuffer,
        x: MTLBuffer, y: MTLBuffer, tokenCount: Int
    ) throws {
        if let gate = weights.gateBF16 {
            try MetalOps.encodeBF16GEMM(
                context: context, commandBuffer: commandBuffer, weights: gate,
                x: x, y: y, rows: 1, cols: configuration.hiddenDim, tokenCount: tokenCount
            )
        } else {
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: commandBuffer,
                tiles: weights.fusedGateUpScalar,
                tilesOffset: 2 * weights.channels * weights.rowBytes,
                x: x, y: y, rows: 1, cols: configuration.hiddenDim, tokenCount: tokenCount
            )
        }
    }

    /// Dispatches the fused PLE `[key | value]` projection inside one encoder.
    /// An unpromoted package takes exactly the previous inline-Q8 dispatch, so
    /// Q8 numerics and dispatch count are unchanged; a promoted `key_proj` is
    /// read from its own bf16 record and the value rows keep the Q8 kernel.
    func dispatchPLEKeyValueGEMV(
        weights: PLEFusedProjWeight,
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer, y: MTLBuffer,
        wide: Int, dim: Int, embeddingDim: Int,
        roundFP16AllRows: Bool = false, xIsExactFP16: Bool = false
    ) {
        let rowStride = (embeddingDim / 64) * 68
        if let key = weights.keyBF16 {
            let canFuse =
                MetalContext.useFusedQ8BF16Tail
                && embeddingDim % 64 == 0
                && !(xIsExactFP16 && embeddingDim <= 2560 && dim >= MetalContext.q8SXHMinRows)
            if canFuse {
                MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                    context: context, encoder: enc,
                    tiles: weights.tiles, q8Rows: dim, q8YOffsetElements: wide,
                    roundQ8Rows: roundFP16AllRows ? dim : 0,
                    bf0: key, bf0Rows: wide, bf0YOffsetElements: 0,
                    roundBF0Rows: roundFP16AllRows ? wide : 0,
                    x: x, y: y, cols: embeddingDim
                )
            } else {
                MetalOps.dispatchBF16GEMV(
                    context: context, encoder: enc, weights: key, x: x, y: y,
                    yOffset: 0, rows: wide, cols: embeddingDim,
                    roundFP16Rows: roundFP16AllRows ? wide : 0
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: weights.tiles,
                    x: x, y: y, yOffset: wide * 4, rows: dim, cols: embeddingDim,
                    roundFP16Rows: roundFP16AllRows ? dim : 0,
                    xIsExactFP16: xIsExactFP16
                )
            }
        } else if roundFP16AllRows {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                x: x, y: y, yOffset: 0, rows: wide + dim, cols: embeddingDim,
                roundFP16Rows: wide + dim, xIsExactFP16: xIsExactFP16
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                tilesOffset: 0, x: x, y: y, yOffset: 0, rows: wide, cols: embeddingDim,
                xIsExactFP16: xIsExactFP16
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                tilesOffset: wide * rowStride, x: x, y: y, yOffset: wide * 4,
                rows: dim, cols: embeddingDim, xIsExactFP16: xIsExactFP16
            )
        }
    }

    /// Dispatches the fused QSA `[q | k | v | index_q | index_k]` projection.
    /// Unpromoted packages keep the single inline-Q8 dispatch (and therefore
    /// identical numerics and dispatch count); promoted indexer rows are read
    /// from their bf16 records into the same output offsets. When `includeIndexQ`
    /// is false (short-context keep-all decode path), `index_q` is omitted while
    /// `index_k` is still written to its canonical offset `(qkvRows + iqRows)`.
    func dispatchQSAFusedInProjGEMV(
        weights: QSAFusedInProjWeight,
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer, y: MTLBuffer,
        localQ: Int, localKV: Int, iqRows: Int, ikRows: Int,
        includeIndexQ: Bool = true
    ) {
        let qkvRows = localQ + localKV * 2
        let K = configuration.hiddenDim
        if let iq = weights.indexQBF16, let ik = weights.indexKBF16 {
            let canFuse =
                MetalContext.useFusedQ8BF16Tail
                && K % 64 == 0
                && !(K <= 2560 && qkvRows >= MetalContext.q8SXHMinRows && !MetalContext.useFusedTailSXH)
            if canFuse {
                if includeIndexQ {
                    MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                        context: context, encoder: enc,
                        tiles: weights.tiles, q8Rows: qkvRows, q8YOffsetElements: 0, roundQ8Rows: qkvRows,
                        bf0: iq, bf0Rows: iqRows, bf0YOffsetElements: qkvRows, roundBF0Rows: 0,
                        bf1: ik, bf1Rows: ikRows, bf1YOffsetElements: qkvRows + iqRows, roundBF1Rows: 0,
                        x: x, y: y, cols: K, xIsExactFP16: true
                    )
                } else {
                    MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                        context: context, encoder: enc,
                        tiles: weights.tiles, q8Rows: qkvRows, q8YOffsetElements: 0, roundQ8Rows: qkvRows,
                        bf0: ik, bf0Rows: ikRows, bf0YOffsetElements: qkvRows + iqRows, roundBF0Rows: 0,
                        x: x, y: y, cols: K, xIsExactFP16: true
                    )
                }
            } else {
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: weights.tiles,
                    x: x, y: y, yOffset: 0, rows: qkvRows, cols: K,
                    roundFP16Rows: qkvRows, xIsExactFP16: true
                )
                if includeIndexQ {
                    MetalOps.dispatchBF16GEMV(
                        context: context, encoder: enc, weights: iq, x: x, y: y,
                        yOffset: qkvRows * 4, rows: iqRows, cols: K
                    )
                }
                MetalOps.dispatchBF16GEMV(
                    context: context, encoder: enc, weights: ik, x: x, y: y,
                    yOffset: (qkvRows + iqRows) * 4, rows: ikRows, cols: K
                )
            }
        } else if !includeIndexQ {
            let rowStride = (K / 64) * 68
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                x: x, y: y, yOffset: 0, rows: qkvRows, cols: K,
                roundFP16Rows: qkvRows, xIsExactFP16: true
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                tilesOffset: (qkvRows + iqRows) * rowStride,
                x: x, y: y, yOffset: (qkvRows + iqRows) * 4, rows: ikRows, cols: K,
                xIsExactFP16: true
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                x: x, y: y, yOffset: 0, rows: qkvRows + iqRows + ikRows,
                cols: K,
                roundFP16Rows: qkvRows, xIsExactFP16: true
            )
        }
    }

    /// Dispatches the fused GDN `[q | k | v | z | a | b]` projection. Unpromoted
    /// packages keep the single inline-Q8 dispatch; promoted a/b rows are read
    /// from their bf16 records into the same output offsets.
    func dispatchGDNFusedInProjGEMV(
        weights: GDNFusedInProjWeight,
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer, y: MTLBuffer,
        qkvCount: Int, localV: Int, localVH: Int
    ) {
        let qkvRows = qkvCount + localV
        let K = configuration.hiddenDim
        if let a = weights.aBF16, let b = weights.bBF16 {
            let canFuse =
                MetalContext.useFusedQ8BF16Tail
                && K % 64 == 0
                && !(K <= 2560 && qkvRows >= MetalContext.q8SXHMinRows && !MetalContext.useFusedTailSXH)
            if canFuse {
                MetalOps.dispatchInlineQ8PlusBF16TailGEMV(
                    context: context, encoder: enc,
                    tiles: weights.tiles, q8Rows: qkvRows, q8YOffsetElements: 0, roundQ8Rows: 0,
                    bf0: a, bf0Rows: localVH, bf0YOffsetElements: qkvRows, roundBF0Rows: 0,
                    bf1: b, bf1Rows: localVH, bf1YOffsetElements: qkvRows + localVH, roundBF1Rows: 0,
                    x: x, y: y, cols: K, xIsExactFP16: true
                )
            } else {
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: weights.tiles,
                    x: x, y: y, yOffset: 0, rows: qkvRows, cols: K,
                    xIsExactFP16: true
                )
                MetalOps.dispatchBF16GEMV(
                    context: context, encoder: enc, weights: a, x: x, y: y,
                    yOffset: qkvRows * 4, rows: localVH, cols: K
                )
                MetalOps.dispatchBF16GEMV(
                    context: context, encoder: enc, weights: b, x: x, y: y,
                    yOffset: (qkvRows + localVH) * 4, rows: localVH, cols: K
                )
            }
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc, tiles: weights.tiles,
                x: x, y: y, yOffset: 0, rows: qkvRows + localVH * 2,
                cols: K, xIsExactFP16: true
            )
        }
    }

    func placement(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?,
        logicalDimension: Int
    ) throws -> TensorPlacement {
        let matches = manifestPlacements(named: name).filter {
            $0.logicalDimension == logicalDimension && $0.logicalRange?.offset == logicalRange?.offset
                && $0.logicalRange?.length == logicalRange?.length
        }
        guard let placement = matches.first, matches.count == 1 else {
            throw DistributedBackendError.missingPlacement(name)
        }
        guard placement.shape.dimensions == shape,
            placement.physicalRanks.contains(rank)
        else { throw DistributedBackendError.invalidPlacement(name) }
        return placement
    }

    func readQ8SliceIntoBuffer(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?, logicalDimension: Int,
        expectedBytes: Int, destination: UnsafeMutableRawPointer
    ) throws {
        let matches = manifestPlacements(named: name).filter {
            $0.logicalDimension == logicalDimension && $0.physicalRanks.contains(rank)
        }
        guard !matches.isEmpty, expectedBytes > 0 else {
            throw DistributedBackendError.missingPlacement(name)
        }
        // Fail closed on a promoted record: its payload is a raw bf16 matrix,
        // not an inline Q8 tile, so any Q8 reader must refuse it instead of
        // reinterpreting the bytes.
        guard !matches.contains(where: \.isPromotedBF16) else {
            throw DistributedBackendError.promotedRecordReadAsQ8(name)
        }
        guard matches.allSatisfy({ $0.shape.dimensions == shape }) else {
            throw DistributedBackendError.invalidPlacement(name)
        }
        let ordered: [TensorPlacement]
        if let logicalRange {
            let wanted = try ByteRange(offset: logicalRange.offset, length: logicalRange.length)
            ordered = matches.compactMap { placement -> (UInt64, TensorPlacement)? in
                guard let range = placement.logicalRange, range.offset >= wanted.offset, range.end <= wanted.end else {
                    return nil
                }
                return (range.offset, placement)
            }.sorted { $0.0 < $1.0 }.map { $0.1 }
        } else {
            ordered = matches.filter { $0.logicalRange == nil }
        }
        guard !ordered.isEmpty else { throw DistributedBackendError.missingPlacement(name) }
        var written = 0
        var nextOffset = logicalRange?.offset
        for placement in ordered {
            guard placement.logicalDimension == logicalDimension else {
                throw DistributedBackendError.invalidPlacement(name)
            }
            if let range = placement.logicalRange {
                guard nextOffset == range.offset else {
                    throw DistributedBackendError.invalidPlacement(name)
                }
                nextOffset = range.end
            } else if logicalRange != nil || ordered.count != 1 {
                throw DistributedBackendError.invalidPlacement(name)
            }
            let chunk: Int
            if logicalDimension == 0, let range = placement.logicalRange {
                chunk = Int(range.length) * (Int(shape[1]) / 64) * TilePacker.q8TileBytes
            } else if logicalDimension == 1, let range = placement.logicalRange {
                chunk = Int(shape[0]) * (Int(range.length) / 64) * TilePacker.q8TileBytes
            } else {
                chunk = expectedBytes
            }
            guard chunk > 0, written <= expectedBytes, chunk <= expectedBytes - written,
                UInt64(chunk) <= placement.payloadRange.length
            else { throw DistributedBackendError.invalidPlacement(name) }
            try read(
                placement: placement, byteCount: chunk,
                destination: destination.advanced(by: written)
            )
            written += chunk
        }
        guard written == expectedBytes, nextOffset == logicalRange.map({ $0.offset + $0.length })
        else { throw DistributedBackendError.invalidPlacement(name) }
    }

    func q8WeightBuffer(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?, logicalDimension: Int,
        expectedBytes: Int
    ) throws -> MTLBuffer {
        let key = DistributedWeightKey(
            name: name, offset: logicalRange?.offset ?? 0, length: logicalRange?.length ?? 0
        )
        if let cached = buffers[key] { return cached }
        let output = try context.makeImmutableWeightBuffer(byteCount: expectedBytes)
        try readQ8SliceIntoBuffer(
            named: name, shape: shape,
            logicalRange: logicalRange, logicalDimension: logicalDimension,
            expectedBytes: expectedBytes, destination: output.contents()
        )
        buffers[key] = output
        return output
    }

    func weightBuffer(placement: TensorPlacement, expectedBytes: Int) throws -> MTLBuffer {
        let key = DistributedWeightKey(
            name: placement.tensor.rawValue,
            offset: placement.logicalRange?.offset ?? 0,
            length: placement.logicalRange?.length ?? 0
        )
        if let cached = buffers[key] { return cached }
        guard expectedBytes > 0, UInt64(expectedBytes) <= placement.payloadRange.length else {
            throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
        }
        let output = try context.makeImmutableWeightBuffer(byteCount: expectedBytes)
        try read(placement: placement, byteCount: expectedBytes, destination: output.contents())
        buffers[key] = output
        return output
    }

    func cachedShardData(placement: TensorPlacement, byteCount: Int) throws -> [UInt8] {
        let key = DistributedWeightKey(
            name: placement.tensor.rawValue,
            offset: placement.logicalRange?.offset ?? 0,
            length: placement.logicalRange?.length ?? 0
        )
        if let cached = shardData[key] { return cached }
        let data = try readData(placement: placement, byteCount: byteCount)
        shardData[key] = data
        return data
    }
    func readData(placement: TensorPlacement, offset: UInt64 = 0, byteCount: Int? = nil) throws -> [UInt8] {
        let count: Int
        if let byteCount {
            count = byteCount
        } else {
            guard placement.payloadRange.length <= UInt64(Int.max) else {
                throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
            }
            count = Int(placement.payloadRange.length)
        }
        guard count >= 0, offset <= placement.payloadRange.length,
            UInt64(count) <= placement.payloadRange.length - offset
        else { throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue) }
        let output = UnsafeMutableRawPointer.allocate(byteCount: count, alignment: 16)
        defer { output.deallocate() }
        try read(placement: placement, relativeOffset: offset, byteCount: count, destination: output)
        let pointer = output.assumingMemoryBound(to: UInt8.self)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    func read(
        placement: TensorPlacement, relativeOffset: UInt64 = 0,
        byteCount: Int, destination: UnsafeMutableRawPointer
    ) throws {
        guard let url = resolvedPayloads[placement.payloadPath] else {
            throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
        }
        let reader = try reader(path: placement.payloadPath, url: url)
        try measure(.nvme, operation: placement.tensor.rawValue) {
            try reader.readBatch([
                SliceReadRequest(
                    fileOffset: placement.payloadRange.offset + relativeOffset,
                    byteCount: byteCount, destination: destination
                )
            ])
        }
    }

    func gpu(
        _ operation: String,
        whileWaiting: (() throws -> Void)? = nil,
        encode: (MTLCommandBuffer) throws -> Void
    ) throws {
        if !enableTimingLedger && !Self.gpuProfilingEnabled {
            let cp = CausalProfiler.shared
            let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
            let ly = prof ? cp.currentLayer : 0xFF
            let isAttnOp = operation.hasPrefix("gdn.") || operation.hasPrefix("qsa.")
            let isHitMoEOp = operation == "moe.routed_and_shared"
            let isPLEOp = operation.hasPrefix("ple.")
            let isFinalOp = operation == "final.mlp_mixer_lm_head"
            if prof && isAttnOp {
                cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.start, layer: ly)
            }
            guard
                let command = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                    ?? context.commandQueue.makeCommandBuffer()
            else {
                throw DistributedBackendError.commandBufferCreationFailed
            }
            if Self.commandLabelsEnabled { command.label = operation }
            try encode(command)
            var cbID: UInt32 = 0
            if prof {
                if isAttnOp {
                    cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.end, layer: ly)
                    cbID = context.attachCausalGPUExecutionProbe(command, hwOp: .gpuAttnHWExec, layer: ly)
                    cp.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, layer: ly, cbID: cbID)
                } else if isHitMoEOp {
                    cbID = context.attachCausalGPUExecutionProbe(command, hwOp: .gpuResidentHWExec, layer: ly)
                    cp.record(op: .gpuResidentSubmit, flags: CausalEventFlags.instant, layer: ly, cbID: cbID)
                } else if isPLEOp {
                    cbID = context.attachCausalGPUExecutionProbe(command, hwOp: .gpuPLEHWExec, layer: 0xFE)
                    cp.record(op: .gpuPLESubmit, flags: CausalEventFlags.instant, layer: 0xFE, cbID: cbID)
                } else if isFinalOp {
                    cbID = context.attachCausalGPUExecutionProbe(command, hwOp: .gpuFinalHWExec, layer: 0xFF)
                    cp.record(op: .gpuFinalSubmit, flags: CausalEventFlags.instant, layer: 0xFF, cbID: cbID)
                }
            }
            let ok: Bool
            if let whileWaiting {
                ok = try context.commitAndSpinWait(command, whileWaiting: whileWaiting)
            } else {
                ok = context.commitAndSpinWait(command)
            }
            if !ok {
                guard command.status == .completed else {
                    throw DistributedBackendError.gpuExecutionFailed(command.error.map(String.init(describing:)) ?? "unknown")
                }
            }
            if prof {
                if isAttnOp {
                    cp.record(op: .gpuAttnHostObserved, flags: CausalEventFlags.instant, layer: ly, cbID: cbID)
                } else if isHitMoEOp {
                    cp.record(op: .gpuResidentHostDone, flags: CausalEventFlags.instant, layer: ly, cbID: cbID)
                } else if isPLEOp {
                    cp.record(op: .gpuPLEHostDone, flags: CausalEventFlags.instant, layer: 0xFE, cbID: cbID)
                } else if isFinalOp {
                    cp.record(op: .gpuFinalHostDone, flags: CausalEventFlags.instant, layer: 0xFF, cbID: cbID)
                }
            }
            return
        }
        let wallStart = DispatchTime.now().uptimeNanoseconds
        try measure(.gpu, operation: operation) {
            try autoreleasepool {
                guard let command = context.commandQueue.makeCommandBuffer() else {
                    throw DistributedBackendError.commandBufferCreationFailed
                }
                if Self.commandLabelsEnabled { command.label = operation }
                try encode(command)
                if Self.gpuProfilingEnabled {
                    command.commit()
                    if let whileWaiting { try whileWaiting() }
                    command.waitUntilCompleted()
                    guard command.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(command.error.map(String.init(describing:)) ?? "unknown")
                    }
                    let wall = DispatchTime.now().uptimeNanoseconds &- wallStart
                    let start = command.gpuStartTime, end = command.gpuEndTime
                    let gpu =
                        start > 0 && end >= start
                        ? UInt64((end - start) * 1_000_000_000) : 0
                    var entry = gpuProfileEntries[operation] ?? DistributedGPUProfileEntry()
                    entry.calls += 1
                    entry.wallNanoseconds &+= wall
                    entry.gpuNanoseconds &+= gpu
                    gpuProfileEntries[operation] = entry
                } else {
                    if !context.commitAndSpinWait(command) {
                        guard command.status == .completed else {
                            throw DistributedBackendError.gpuExecutionFailed(command.error.map(String.init(describing:)) ?? "unknown")
                        }
                    }
                }
            }
        }
    }

    func measure<T>(
        _ resource: DistributedBackendResource, operation: String, body: () throws -> T
    ) throws -> T {
        guard enableTimingLedger else { return try body() }
        let start = DispatchTime.now().uptimeNanoseconds
        defer {
            timingLedger.append(
                DistributedBackendLedgerEntry(
                    operation: operation, resource: resource,
                    durationNanoseconds: DispatchTime.now().uptimeNanoseconds &- start
                ))
        }
        return try body()
    }

    func recordExternalTiming(_ resource: DistributedBackendResource, operation: String, since start: UInt64) {
        guard enableTimingLedger else { return }
        timingLedger.append(
            DistributedBackendLedgerEntry(
                operation: operation, resource: resource,
                durationNanoseconds: DispatchTime.now().uptimeNanoseconds &- start
            ))
    }

    func copy<T>(_ values: [T], to buffer: MTLBuffer) throws {
        try values.withUnsafeBytes { raw in
            guard raw.count <= buffer.length else {
                throw DistributedBackendError.invalidShape("Metal buffer copy")
            }
            guard let base = raw.baseAddress else { return }
            memcpy(buffer.contents(), base, raw.count)
        }
    }

    func buffer<T>(_ values: [T], allowHeap: Bool = false) throws -> MTLBuffer {
        let byteCount = values.count * MemoryLayout<T>.stride
        let result =
            allowHeap
            ? try context.makeImmutableWeightBuffer(byteCount: byteCount)
            : try context.makeSharedBuffer(byteCount: byteCount, allowHeap: false)
        try copy(values, to: result)
        return result
    }

    func floats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func expertPlacement(routed: DistributedRoutedSlice) throws -> TensorPlacement {
        let range = (UInt64(routed.slice.channelStart), UInt64(routed.slice.channelCount))
        if let layer = activeExpertLayer {
            return try routedExpertPlacement(layer: layer, expert: routed.route.expertID, slice: routed.slice)
        }
        let suffix = ".expert.\(routed.route.expertID)"
        let matches = manifest.placements.filter {
            $0.tensor.rawValue.hasPrefix("routed.layer.") && $0.tensor.rawValue.hasSuffix(suffix) && $0.logicalRange?.offset == range.0
                && $0.logicalRange?.length == range.1
        }
        guard let match = matches.first, matches.count == 1 else {
            throw DistributedBackendError.missingPlacement(suffix)
        }
        return match
    }

    internal func routedExpertPlacement(layer: Int, expert: Int, slice: ExpertSlice) throws -> TensorPlacement {
        if layer >= 0, layer < 48, expert >= 0, expert < 512,
            let fast = routedPlacements[layer * 512 + expert],
            fast.logicalRange?.offset == UInt64(slice.channelStart),
            fast.logicalRange?.length == UInt64(slice.channelCount),
            fast.shape.dimensions == [640, UInt64(configuration.hiddenDim)]
        {
            return fast
        }
        let name = "routed.layer.\(layer).expert.\(expert)"
        let matches = manifest.placements.filter {
            $0.tensor.rawValue == name && $0.logicalDimension == 0 && $0.logicalRange?.offset == UInt64(slice.channelStart)
                && $0.logicalRange?.length == UInt64(slice.channelCount)
        }
        guard let placement = matches.first, matches.count == 1 else {
            throw DistributedBackendError.missingPlacement(name)
        }
        guard placement.shape.dimensions == [640, UInt64(configuration.hiddenDim)],
            placement.physicalRanks.contains(rank)
        else {
            throw DistributedBackendError.invalidPlacement(name)
        }
        return placement
    }

    private static func expertLayer(placement: TensorPlacement) throws -> Int {
        let parts = placement.tensor.rawValue.split(separator: ".")
        guard parts.count >= 4, parts[0] == "routed", parts[1] == "layer",
            let layer = Int(parts[2]), layer >= 0, layer < 48
        else { throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue) }
        return layer
    }

    internal func alignedExpertBytes(channels: Int, tileBytes: Int) -> Int {
        let raw =
            channels * 2 * (configuration.hiddenDim / 64) * tileBytes
            + configuration.hiddenDim * (channels / 64) * tileBytes
        return (raw + 16_383) / 16_384 * 16_384
    }

    private func loadShared(layer: Int, slice: ExpertSlice) throws -> DistributedSharedWeights {
        if let cached = sharedWeights[layer] { return cached }
        let name = "shared.layer.\(layer)"
        let placement = try placement(
            named: name, shape: [640, UInt64(configuration.hiddenDim)],
            logicalRange: (UInt64(slice.channelStart), UInt64(slice.channelCount)),
            logicalDimension: 0
        )
        let channels = Int(slice.channelCount)
        let expected = alignedExpertBytes(channels: channels, tileBytes: 68)
        guard placement.payloadRange.length == UInt64(expected) else {
            throw DistributedBackendError.invalidPlacement(name)
        }
        let record = try readData(placement: placement)
        let rowBytes = configuration.hiddenDim / 64 * 68
        let downBytes = configuration.hiddenDim * (channels / 64) * 68
        let gateName = "model.language_model.layers.\(layer).mlp.shared_expert_gate.weight"
        let gateBF16: MTLBuffer?
        let fusedBuf: MTLBuffer
        if isBF16Weight(named: gateName, logicalRange: nil, logicalDimension: 0) {
            fusedBuf = try context.makeImmutableWeightBuffer(byteCount: 2 * channels * rowBytes)
            let fusedDst = fusedBuf.contents()
            try record.withUnsafeBytes { raw in
                guard raw.count >= 2 * channels * rowBytes, let src = raw.baseAddress else {
                    throw DistributedBackendError.invalidShape("shared expert gate/up")
                }
                for row in 0..<channels {
                    let base = row * 2 * rowBytes
                    memcpy(fusedDst.advanced(by: row * rowBytes), src.advanced(by: base), rowBytes)
                    memcpy(fusedDst.advanced(by: (channels + row) * rowBytes), src.advanced(by: base + rowBytes), rowBytes)
                }
            }
            gateBF16 = try bf16SliceBuffer(
                named: gateName, shape: [1, UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0, label: "shared expert gate"
            )
        } else {
            fusedBuf = try context.makeImmutableWeightBuffer(byteCount: (2 * channels + 1) * rowBytes)
            let fusedDst = fusedBuf.contents()
            try record.withUnsafeBytes { raw in
                guard raw.count >= 2 * channels * rowBytes, let src = raw.baseAddress else {
                    throw DistributedBackendError.invalidShape("shared expert gate/up")
                }
                for row in 0..<channels {
                    let base = row * 2 * rowBytes
                    memcpy(fusedDst.advanced(by: row * rowBytes), src.advanced(by: base), rowBytes)
                    memcpy(fusedDst.advanced(by: (channels + row) * rowBytes), src.advanced(by: base + rowBytes), rowBytes)
                }
            }
            try readQ8SliceIntoBuffer(
                named: gateName,
                shape: [1, UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: rowBytes,
                destination: fusedDst.advanced(by: 2 * channels * rowBytes)
            )
            gateBF16 = nil
        }
        let downBase = channels * 2 * rowBytes
        var down = [UInt8]()
        down.reserveCapacity(downBytes)
        down.append(contentsOf: record[downBase..<(downBase + downBytes)])
        let loaded = DistributedSharedWeights(
            fusedGateUpScalar: fusedBuf, gateBF16: gateBF16, down: try buffer(down, allowHeap: true), channels: channels, rowBytes: rowBytes
        )
        sharedWeights[layer] = loaded
        return loaded
    }

    internal func reader(path: PackagePath, url: URL) throws -> NVMeSliceReader {
        if let cached = readers[path] { return cached }
        let resolved = try PathContainment.resolveContainedFile(relativePath: path, under: packageRoot)
        guard resolved == url else { throw DistributedBackendError.invalidPlacement(path.rawValue) }
        let created = try NVMeSliceReader(fileURL: resolved, useNoCache: true, metalDevice: nil)
        readers[path] = created
        return created
    }
}

extension DistributedBackend {
    public func embeddingRow(token: Int, vocabularySize: Int) throws -> [Float] {
        guard vocabularySize > 0, vocabularySize <= Self.maximumVocabularySize,
            vocabularySize % 4 == 0, token >= 0, token < vocabularySize
        else {
            throw DistributedBackendError.invalidShape("embedding token")
        }
        let shardSize = vocabularySize / 4
        let root = Rank.allCases[token / shardSize]
        guard rank == root else { return [] }
        let rowBytes = (configuration.hiddenDim / 64) * 68
        let name = "model.language_model.embed_tokens.weight"
        let data: Data
        if let block = manifestPlacements(named: name).first(where: { p in
            guard let lr = p.logicalRange else { return false }
            return UInt64(token) >= lr.offset && UInt64(token) < lr.end
        }), let range = block.logicalRange, let url = resolvedPayloads[block.payloadPath] {
            let rowInBlock = token - Int(range.offset)
            let fileOffset = off_t(block.payloadRange.offset) + off_t(rowInBlock * rowBytes)
            let fd: Int32
            if let cachedFd = embedFdCache[url] {
                fd = cachedFd
            } else {
                let verified = try PathContainment.resolveContainedFile(
                    relativePath: block.payloadPath, under: packageRoot
                )
                guard verified == url else {
                    throw DistributedBackendError.invalidPlacement(block.payloadPath.rawValue)
                }
                let opened = open(verified.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
                guard opened >= 0 else {
                    throw DistributedBackendError.invalidPlacement("failed to open \(verified.path): errno \(errno)")
                }
                var st = stat()
                guard Darwin.fstat(opened, &st) == 0,
                    (st.st_mode & S_IFMT) == S_IFREG,
                    st.st_size >= 0,
                    block.payloadRange.end <= UInt64(st.st_size)
                else {
                    Darwin.close(opened)
                    throw DistributedBackendError.invalidPlacement("invalid embedding payload file \(verified.path)")
                }
                if Darwin.fcntl(opened, F_NOCACHE, 1) == -1 {
                    let err = errno
                    Darwin.close(opened)
                    throw DistributedBackendError.invalidPlacement("fcntl F_NOCACHE failed on \(verified.path): errno \(err)")
                }
                embedFdCache[url] = opened
                fd = opened
            }
            var buf = Data(count: rowBytes)
            try buf.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var readSoFar = 0
                while readSoFar < rowBytes {
                    let n = pread(fd, base.advanced(by: readSoFar), rowBytes - readSoFar, fileOffset + off_t(readSoFar))
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw DistributedBackendError.invalidPlacement("pread failed on \(name): errno \(errno)")
                    }
                    if n == 0 {
                        throw DistributedBackendError.invalidPlacement("short read on \(name): EOF at \(readSoFar)/\(rowBytes)")
                    }
                    readSoFar += n
                }
            }
            data = buf
        } else {
            let tiles = try q8WeightBuffer(
                named: name,
                shape: [UInt64(vocabularySize), UInt64(configuration.hiddenDim)],
                logicalRange: (UInt64(token), 1), logicalDimension: 0,
                expectedBytes: rowBytes
            )
            data = Self.stateData(tiles)
        }
        return data.withUnsafeBytes { raw in
            let ptr = raw.bindMemory(to: UInt8.self)
            return [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { out, outCount in
                for g in 0..<(configuration.hiddenDim / 64) {
                    let base = g * 68
                    let scale = BF16.toFloat(UInt16(ptr[base + 64]) | (UInt16(ptr[base + 65]) << 8))
                    let bias = BF16.toFloat(UInt16(ptr[base + 66]) | (UInt16(ptr[base + 67]) << 8))
                    let colBase = g * 64
                    for j in 0..<64 {
                        out[colBase + j] = Float(ptr[base + j]) * scale + bias
                    }
                }
                outCount = configuration.hiddenDim
            }
        }
    }

    public func loadBroadcastEmbeddingToGPU(
        token: Int, vocabularySize: Int, transport: any DistributedRunnerTransporting,
        previousTokensForPLE: [Int]? = nil
    ) throws {
        guard vocabularySize > 0, vocabularySize <= Self.maximumVocabularySize,
            vocabularySize % 4 == 0, token >= 0, token < vocabularySize
        else {
            throw DistributedBackendError.invalidShape("embedding token")
        }
        let shardSize = vocabularySize / 4
        let root = Rank.allCases[token / shardSize]
        let hiddenDim = configuration.hiddenDim
        var fp16Values: [Float16]
        if rank == root {
            let slot = token & (Self.embedCacheSlots - 1)
            if Self.embedCacheEnabled, !embedCacheValues.isEmpty, embedCacheKeys[slot] == token {
                let base = slot * hiddenDim
                fp16Values = Array(embedCacheValues[base..<(base + hiddenDim)])
            } else {
                let row = try embeddingRow(token: token, vocabularySize: vocabularySize)
                fp16Values = [Float16](unsafeUninitializedCapacity: hiddenDim) { buf, cnt in
                    for i in 0..<hiddenDim { buf[i] = Float16(row[i]) }
                    cnt = hiddenDim
                }
                if Self.embedCacheEnabled {
                    if embedCacheValues.isEmpty {
                        embedCacheValues = [Float16](repeating: 0, count: Self.embedCacheSlots * hiddenDim)
                    }
                    embedCacheKeys[slot] = token
                    let base = slot * hiddenDim
                    embedCacheValues.replaceSubrange(base..<(base + hiddenDim), with: fp16Values)
                }
            }
            if let prev = previousTokensForPLE {
                startAsyncPLERowPrefetch(token: token, previousTokens: prev)
            }
        } else {
            if let prev = previousTokensForPLE {
                startAsyncPLERowPrefetch(token: token, previousTokens: prev)
            }
            fp16Values = [Float16](repeating: 0, count: hiddenDim)
        }
        try transport.broadcastFP16Fast(&fp16Values, root: root)
        guard fp16Values.count == hiddenDim, fp16Values.allSatisfy(\.isFinite) else {
            throw DistributedBackendError.invalidShape("broadcast embedding")
        }
        let dst = state.wideResidual.contents().bindMemory(
            to: Float.self, capacity: configuration.hcStreams * hiddenDim
        )
        try fp16Values.withUnsafeMutableBufferPointer { src in
            guard let base = src.baseAddress else { throw DistributedBackendError.invalidShape("empty embedding") }
            var srcImg = vImage_Buffer(
                data: UnsafeMutableRawPointer(base),
                height: 1, width: vImagePixelCount(hiddenDim), rowBytes: hiddenDim * 2
            )
            var dstImg = vImage_Buffer(
                data: UnsafeMutableRawPointer(dst),
                height: 1, width: vImagePixelCount(hiddenDim), rowBytes: hiddenDim * 4
            )
            guard vImageConvert_Planar16FtoPlanarF(&srcImg, &dstImg, 0) == kvImageNoError else {
                throw DistributedBackendError.invalidShape("embedding conversion")
            }
        }
        let streamBytes = hiddenDim * MemoryLayout<Float>.stride
        for s in 1..<configuration.hcStreams {
            memcpy(dst.advanced(by: s * hiddenDim), dst, streamBytes)
        }
    }

    public func finalDecision(
        residual: [Float16], vocabularySize: Int, transport: any DistributedRunnerTransporting
    ) throws -> (logit: Float, token: Int) {
        let hidden = try hcRead(
            prefix: "model.language_model.hyper_connection_mixer", residual: residual
        ).input
        return try finalDecisionFromHidden(
            hidden: hidden, vocabularySize: vocabularySize, transport: transport
        )
    }

    public func finalDecisionFromGPU(
        pendingMLPWriteLayer: Int, pendingMOEOutput: [Float],
        vocabularySize: Int, transport: any DistributedRunnerTransporting
    ) throws -> (logit: Float, token: Int) {
        try copy(pendingMOEOutput, to: state.blockOut)
        return try finalDecisionFromGPUBuffer(
            pendingMLPWriteLayer: pendingMLPWriteLayer,
            pendingMOEBuf: state.blockOut,
            vocabularySize: vocabularySize,
            transport: transport
        )
    }

    public func finalDecisionFromGPUBuffer(
        pendingMLPWriteLayer: Int, pendingMOEBuf: MTLBuffer,
        vocabularySize: Int, transport: any DistributedRunnerTransporting
    ) throws -> (logit: Float, token: Int) {
        guard vocabularySize > 0, vocabularySize <= Self.maximumVocabularySize,
            vocabularySize % 4 == 0
        else {
            throw DistributedBackendError.invalidShape("vocabulary")
        }
        if lmHeadBlocks.count <= 1 {
            let outArr = floats(pendingMOEBuf, count: configuration.hiddenDim)
            let residual = try flushMLPWriteToGPU(layer: pendingMLPWriteLayer, moeOutput: outArr)
            return try finalDecision(residual: residual, vocabularySize: vocabularySize, transport: transport)
        }
        let shardSize = vocabularySize / 4
        let offset = Int(rank.rawValue) * shardSize
        let wide = configuration.hcStreams * configuration.hiddenDim
        let injectRecord = try ensureDecodeMLPInjectRecord(layer: pendingMLPWriteLayer)
        let fh: DecodeFinalHandles
        if let cached = decodeFinalHandles {
            fh = cached
        } else {
            let tilesBuffer = try ensureCachedLMHeadBuffer(vocabularySize: vocabularySize)
            let mixPref = "model.language_model.hyper_connection_mixer"
            let mixNorm = try bf16Buffer(named: mixPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
            let mixDown = try q8WeightBuffer(
                named: mixPref + ".input_mix_weight_down.weight",
                shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: configuration.hcLowRank * (wide / 64) * 68
            )
            let mixUp = try q8WeightBuffer(
                named: mixPref + ".input_mix_weight_up.weight",
                shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: wide * (configuration.hcLowRank / 64) * 68
            )
            let built = DecodeFinalHandles(mixNorm: mixNorm, mixDown: mixDown, mixUp: mixUp, lmHead: tilesBuffer)
            decodeFinalHandles = built
            fh = built
        }
        let mixNorm = fh.mixNorm
        let mixDown = fh.mixDown
        let mixUp = fh.mixUp
        let tilesBuffer = fh.lmHead
        try gpu("final.mlp_mixer_lm_head") { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            let finalLogits: MTLBuffer
            if additionalState.mlpInjectPrecomputedLayer == pendingMLPWriteLayer {
                additionalState.mlpInjectPrecomputedLayer = -1
                finalLogits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: injectRecord.isBF16, encoder: enc,
                    weights: injectRecord.buffer, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                finalLogits = scratchHCLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pendingMOEBuf, logits: finalLogits,
                    gammaBF16: mixNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pendingMOEBuf,
                    logits: finalLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: mixNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
            }
            let fuseFinalSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: mixDown, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide,
                hcSiLUStreams: fuseFinalSiLU ? configuration.hcStreams : 0
            )
            if !fuseFinalSiLU {
                MetalOps.dispatchHCSiLUScaleFP16(
                    context: context, encoder: enc,
                    data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
                )
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: mixUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: tilesBuffer, x: scratchHCOut, y: scratchLMHeadY,
                rows: shardSize, cols: configuration.hiddenDim, xIsExactFP16: true
            )
            MetalOps.dispatchArgmaxRowsPair(
                context: context, encoder: enc,
                logits: scratchLMHeadY, outPairs: scratchLMHeadPairs,
                shardVocabSize: shardSize, idOffset: offset, batchSize: 1
            )
            enc.endEncoding()
        }
        if distributedTokenMaskActive || !samplingConfiguration.isGreedy {
            return try sampledDecision(
                logits: scratchLMHeadY.contents().assumingMemoryBound(to: Float.self),
                shardSize: shardSize, offset: offset, transport: transport)
        }
        let pairRaw = scratchLMHeadPairs.contents()
        let bestLogit = pairRaw.load(fromByteOffset: 0, as: Float.self)
        let bestToken = Int(pairRaw.load(fromByteOffset: 4, as: UInt32.self))
        guard bestLogit.isFinite else {
            throw DistributedBackendError.invalidShape("local LM head")
        }
        let chosen = try transport.globalArgmax(
            localLogit: bestLogit, localToken: bestToken
        )
        try captureLogprobs(
            logits: scratchLMHeadY.contents().assumingMemoryBound(to: Float.self),
            shardSize: shardSize, offset: offset,
            chosenLogit: chosen.logit, transport: transport)
        return chosen
    }

    public func prewarmDenseWeightsForServing(vocabularySize: Int = 248_320) throws {
        guard ProcessInfo.processInfo.environment["TTDD_PREWARM_DENSE"] != "0" else { return }
        let savedLedger = enableTimingLedger
        enableTimingLedger = false
        defer { enableTimingLedger = savedLedger }
        try autoreleasepool {
            for layer in 0..<48 {
                if (layer + 1) % 4 == 0 {
                    _ = try ensureDecodeQSAHandles(layer: layer)
                } else {
                    _ = try ensureDecodeGDNHandles(layer: layer)
                }
                _ = try ensureDecodeMLPHandles(layer: layer)
            }
            _ = try ensureDecodePLEHandles()
            if lmHeadBlocks.count > 1 {
                _ = try ensureCachedLMHeadBuffer(vocabularySize: vocabularySize)
                let wide = configuration.hcStreams * configuration.hiddenDim
                let mixPref = "model.language_model.hyper_connection_mixer"
                let mixNorm = try bf16Buffer(named: mixPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
                let mixDown = try q8WeightBuffer(
                    named: mixPref + ".input_mix_weight_down.weight",
                    shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
                    logicalRange: nil, logicalDimension: 0,
                    expectedBytes: configuration.hcLowRank * (wide / 64) * 68
                )
                let mixUp = try q8WeightBuffer(
                    named: mixPref + ".input_mix_weight_up.weight",
                    shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
                    logicalRange: nil, logicalDimension: 0,
                    expectedBytes: wide * (configuration.hcLowRank / 64) * 68
                )
                if let lm = cachedLMHeadBuffer {
                    decodeFinalHandles = DecodeFinalHandles(mixNorm: mixNorm, mixDown: mixDown, mixUp: mixUp, lmHead: lm)
                }
            }
            shardData.removeAll(keepingCapacity: false)
            context.commitResidencySet()
        }
    }

    /// Pre-populates empty already-allocated `expertSlab` slots at server startup using
    /// model-intrinsic static router-weight L2 norms (`||gate.weight[e]||_2`), eliminating
    /// thousands of cold-compulsory first-touch SSD demand misses on the first serving request
    /// with zero additional memory footprint and 0.0-ULP bit-identical Q4 evaluation.
    public func prewarmExpertSlabForServing(cache: SynchronizedGlobalExpertCache) throws -> Int {
        guard ProcessInfo.processInfo.environment["TTDD_PREWARM_EXPERTS"] != "0",
            expertQ3Store == nil
        else { return 0 }
        let savedLedger = enableTimingLedger
        enableTimingLedger = false
        defer { enableTimingLedger = savedLedger }

        let totalNarrow = dualPoolConfiguration?.narrowCapacity ?? cacheCapacity
        let totalWide = dualPoolConfiguration?.wideCapacity ?? 0
        let isDual = dualPoolConfiguration != nil
        let cols = configuration.hiddenDim

        var selectedKeys: [ExpertKey] = []
        selectedKeys.reserveCapacity(cacheCapacity)

        if isDual {
            let narrowBase = totalNarrow / 48
            let narrowRem = totalNarrow % 48
            let wideBase = totalWide / 48
            let wideRem = totalWide % 48
            for layer in 0..<48 {
                let h = try ensureDecodeMLPHandles(layer: layer)
                var narrowRanked: [(normSq: Float, expert: UInt16)] = []
                var wideRanked: [(normSq: Float, expert: UInt16)] = []
                narrowRanked.reserveCapacity(256)
                wideRanked.reserveCapacity(256)
                let layerU8 = UInt8(layer)
                if h.routerIsBF16 {
                    let wPtr = h.routerWeight.contents().assumingMemoryBound(to: UInt16.self)
                    for e in 0..<512 {
                        let rowBase = e * cols
                        var sumSq: Float = 0
                        for k in 0..<cols {
                            let f = Float(bitPattern: UInt32(wPtr[rowBase + k]) << 16)
                            sumSq += f * f
                        }
                        let eu16 = UInt16(e)
                        if SlicedExpertLayout.isWideRoutedSlice(layer: layerU8, expert: eu16, rank: rank) {
                            wideRanked.append((sumSq, eu16))
                        } else {
                            narrowRanked.append((sumSq, eu16))
                        }
                    }
                } else {
                    let groups = cols / 64
                    let rowStride = groups * 68
                    let rawPtr = h.routerWeight.contents().assumingMemoryBound(to: UInt8.self)
                    for e in 0..<512 {
                        let rOff = e * rowStride
                        var sumSq: Float = 0
                        for g in 0..<groups {
                            let tOff = rOff + g * 68
                            let scBits = UInt32(rawPtr[tOff + 64]) | (UInt32(rawPtr[tOff + 65]) << 8)
                            let biBits = UInt32(rawPtr[tOff + 66]) | (UInt32(rawPtr[tOff + 67]) << 8)
                            let sc = Float(bitPattern: scBits << 16)
                            let bi = Float(bitPattern: biBits << 16)
                            let approx = 127.5 * sc + bi
                            sumSq += sc * sc + approx * approx
                        }
                        let eu16 = UInt16(e)
                        if SlicedExpertLayout.isWideRoutedSlice(layer: layerU8, expert: eu16, rank: rank) {
                            wideRanked.append((sumSq, eu16))
                        } else {
                            narrowRanked.append((sumSq, eu16))
                        }
                    }
                }
                narrowRanked.sort { $0.normSq != $1.normSq ? $0.normSq > $1.normSq : $0.expert < $1.expert }
                wideRanked.sort { $0.normSq != $1.normSq ? $0.normSq > $1.normSq : $0.expert < $1.expert }
                let nQuota = min(narrowRanked.count, narrowBase + (layer < narrowRem ? 1 : 0))
                let wQuota = min(wideRanked.count, wideBase + (layer < wideRem ? 1 : 0))
                // Insert lowest-ranked selected first so highest-norm experts sit nearest MRU tail (with slotHitCount == 0).
                for i in stride(from: nQuota - 1, through: 0, by: -1) {
                    selectedKeys.append(ExpertKey(layer: layerU8, expert: narrowRanked[i].expert))
                }
                for i in stride(from: wQuota - 1, through: 0, by: -1) {
                    selectedKeys.append(ExpertKey(layer: layerU8, expert: wideRanked[i].expert))
                }
            }
        } else {
            let base = cacheCapacity / 48
            let rem = cacheCapacity % 48
            for layer in 0..<48 {
                let h = try ensureDecodeMLPHandles(layer: layer)
                let layerU8 = UInt8(layer)
                var ranked: [(normSq: Float, expert: UInt16)] = []
                ranked.reserveCapacity(512)
                if h.routerIsBF16 {
                    let wPtr = h.routerWeight.contents().assumingMemoryBound(to: UInt16.self)
                    for e in 0..<512 {
                        let rowBase = e * cols
                        var sumSq: Float = 0
                        for k in 0..<cols {
                            let f = Float(bitPattern: UInt32(wPtr[rowBase + k]) << 16)
                            sumSq += f * f
                        }
                        ranked.append((sumSq, UInt16(e)))
                    }
                } else {
                    for e in 0..<512 { ranked.append((Float(512 - e), UInt16(e))) }
                }
                ranked.sort { $0.normSq != $1.normSq ? $0.normSq > $1.normSq : $0.expert < $1.expert }
                let quota = min(ranked.count, base + (layer < rem ? 1 : 0))
                for i in stride(from: quota - 1, through: 0, by: -1) {
                    selectedKeys.append(ExpertKey(layer: layerU8, expert: ranked[i].expert))
                }
            }
        }

        let decodeStore = expertLZMESHDecodeStore ?? expertLZMESHStore
        var batchRequests: [(NVMeSliceReader, SliceReadRequest, Int, ExpertKey)] = []
        batchRequests.reserveCapacity(selectedKeys.count)
        let slabBase = expertSlab.contents()

        for key in selectedKeys {
            if cache.contains(key) { continue }
            guard let slice = try? layout.routedSlice(layer: key.layer, expert: key.expert, rank: rank) else { continue }
            let expected = alignedExpertBytes(channels: Int(slice.channelCount), tileBytes: 36)
            let lookup = cache.access(key)
            let slot = lookup.slotIndex
            guard slot >= 0, slot < cacheCapacity, expected <= slotCapacityBytes(forLogicalSlot: slot) else { continue }
            let dest = slabBase.advanced(by: slabOffset(forLogicalSlot: slot))
            if let lz = decodeStore, let entry = lz.entry(layer: Int(key.layer), expert: Int(key.expert)) {
                batchRequests.append(
                    (
                        lz.reader,
                        SliceReadRequest(
                            fileOffset: entry.fileOffset,
                            byteCount: entry.physAlignedBytes,
                            destination: dest,
                            lzmeshCompressedBytes: entry.compressedBytes,
                            lzmeshRawOutputBytes: entry.rawUnpaddedBytes
                        ), slot, key
                    ))
            } else if let placement = try? routedExpertPlacement(layer: Int(key.layer), expert: Int(key.expert), slice: slice),
                placement.payloadRange.length == UInt64(expected),
                let url = resolvedPayloads[placement.payloadPath],
                let rdr = try? reader(path: placement.payloadPath, url: url)
            {
                batchRequests.append(
                    (
                        rdr,
                        SliceReadRequest(
                            fileOffset: placement.payloadRange.offset,
                            byteCount: expected,
                            destination: dest
                        ), slot, key
                    ))
            }
        }

        if !batchRequests.isEmpty {
            let grouped = Dictionary(grouping: batchRequests, by: { ObjectIdentifier($0.0) })
            for group in grouped.values {
                try group[0].0.readBatch(group.map(\.1))
            }
            for (_, _, slot, key) in batchRequests {
                expertSlotKeys[slot] = key
            }
        }
        cache.resetCounters()
        return batchRequests.count
    }

    internal func ensurePrefillBatchScratchBuffers() throws -> PrefillBatchScratchBuffers {
        if let existing = prefillBatchScratchBuffers { return existing }
        let created = try PrefillBatchScratchBuffers(
            context: context, configuration: configuration, batch: Self.maxBatchTokens
        )
        prefillBatchScratchBuffers = created
        return created
    }

    public func releasePrefillBatchScratchBuffers() {
        var toUnpin: [MTLBuffer] = []
        if let pb = prefillBatchScratchBuffers {
            toUnpin.append(contentsOf: [
                pb.wide, pb.attnNorm, pb.blockOut, pb.logits, pb.mlpNorm, pb.down, pb.mixed,
                pb.hcOut, pb.routerOut, pb.input, pb.output, pb.expertGate, pb.expertUp,
                pb.expertHidden, pb.expertDown, pb.scalar
            ])
        }
        if let gb = additionalState.prefillBatchScratch {
            toUnpin.append(contentsOf: [
                gb.gdnBatchQBuf, gb.gdnBatchKBuf, gb.gdnBatchVBuf, gb.gdnBatchZBuf,
                gb.gdnBatchABuf, gb.gdnBatchBBuf, gb.gdnBatchGatedBuf
            ])
        }
        context.removeFromResidencySet(toUnpin)
        scratchExpertBatchBuffers = nil
        prefillBatchScratchBuffers = nil
        additionalState.prefillBatchScratch = nil
        shardData.removeAll(keepingCapacity: false)
        context.commitResidencySet()
    }

    private func ensureCachedLMHeadBuffer(vocabularySize: Int) throws -> MTLBuffer {
        guard vocabularySize > 0, vocabularySize <= Self.maximumVocabularySize,
            vocabularySize % 4 == 0
        else {
            throw DistributedBackendError.invalidShape("vocabulary")
        }
        if let existing = cachedLMHeadBuffer { return existing }
        let shardSize = vocabularySize / 4
        let offset = Int(rank.rawValue) * shardSize
        let rowBytes = (configuration.hiddenDim / 64) * 68
        let totalBytes = shardSize * rowBytes
        let buf = try context.makeImmutableWeightBuffer(byteCount: totalBytes)
        let dst = buf.contents()
        var openFds: [URL: Int32] = [:]
        defer { for fd in openFds.values { close(fd) } }
        for block in lmHeadBlocks {
            guard let lr = block.logicalRange, let url = resolvedPayloads[block.payloadPath] else {
                throw DistributedBackendError.missingPlacement("lm_head.weight")
            }
            let localRow = Int(lr.offset) - offset
            let blockBytes = Int(lr.length) * rowBytes
            guard localRow >= 0, localRow + Int(lr.length) <= shardSize else {
                throw DistributedBackendError.invalidPlacement("lm_head.weight range out of shard")
            }
            let fd: Int32
            if let existingFd = openFds[url] {
                fd = existingFd
            } else {
                let opened = open(url.path, O_RDONLY)
                guard opened >= 0 else {
                    throw DistributedBackendError.invalidPlacement("failed to open \(url.path): errno \(errno)")
                }
                _ = Darwin.fcntl(opened, F_NOCACHE, 1)
                openFds[url] = opened
                fd = opened
            }
            var readSoFar = 0
            while readSoFar < blockBytes {
                let n = pread(
                    fd,
                    dst.advanced(by: localRow * rowBytes + readSoFar),
                    blockBytes - readSoFar,
                    off_t(block.payloadRange.offset) + off_t(readSoFar)
                )
                if n <= 0 {
                    throw DistributedBackendError.invalidPlacement("short read on lm_head.weight: errno \(errno)")
                }
                readSoFar += n
            }
        }
        cachedLMHeadBuffer = buf
        return buf
    }

    public func finalDecisionFromHidden(
        hidden: [Float], vocabularySize: Int, transport: any DistributedRunnerTransporting
    ) throws -> (logit: Float, token: Int) {
        guard vocabularySize > 0, vocabularySize <= Self.maximumVocabularySize,
            vocabularySize % 4 == 0
        else {
            throw DistributedBackendError.invalidShape("vocabulary")
        }
        let shardSize = vocabularySize / 4
        let offset = Int(rank.rawValue) * shardSize
        let logits: [Float]
        if lmHeadBlocks.count > 1 {
            let tilesBuffer = try ensureCachedLMHeadBuffer(vocabularySize: vocabularySize)
            let xBuf = scratchLMHeadX
            let yBuf = scratchLMHeadY
            let xPtr = xBuf.contents().assumingMemoryBound(to: Float.self)
            for i in 0..<configuration.hiddenDim { xPtr[i] = Float(hidden[i]) }
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw DistributedBackendError.invalidShape("command buffer")
            }
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: tilesBuffer, x: xBuf, y: yBuf,
                rows: shardSize, cols: configuration.hiddenDim
            )
            try MetalOps.encodeArgmaxRowsPair(
                context: context, commandBuffer: cb,
                logits: yBuf, outPairs: scratchLMHeadPairs,
                shardVocabSize: shardSize, idOffset: offset, batchSize: 1
            )
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(
                    cb.error?.localizedDescription ?? "lmHead status=\(cb.status.rawValue)"
                )
            }
            if distributedTokenMaskActive || !samplingConfiguration.isGreedy {
                return try sampledDecision(
                    logits: yBuf.contents().assumingMemoryBound(to: Float.self),
                    shardSize: shardSize, offset: offset, transport: transport)
            }
            let pairRaw = scratchLMHeadPairs.contents()
            let bestLogit = pairRaw.load(fromByteOffset: 0, as: Float.self)
            let bestToken = Int(pairRaw.load(fromByteOffset: 4, as: UInt32.self))
            guard bestLogit.isFinite else {
                throw DistributedBackendError.invalidShape("local LM head")
            }
            let chosen = try transport.globalArgmax(
                localLogit: bestLogit, localToken: bestToken
            )
            try captureLogprobs(
                logits: yBuf.contents().assumingMemoryBound(to: Float.self),
                shardSize: shardSize, offset: offset,
                chosenLogit: chosen.logit, transport: transport)
            return chosen
        } else {
            logits = try q8Project(
                name: "lm_head.weight", rows: vocabularySize, columns: configuration.hiddenDim,
                input: hidden, logicalRange: (UInt64(offset), UInt64(shardSize)), logicalDimension: 0
            )
        }
        guard logits.count == shardSize, logits.allSatisfy(\.isFinite) else {
            throw DistributedBackendError.invalidShape("local LM head")
        }
        if distributedTokenMaskActive || !samplingConfiguration.isGreedy {
            return try logits.withUnsafeBufferPointer { buffer in
                guard let base = buffer.baseAddress else { throw DistributedBackendError.invalidShape("empty LM head") }
                return try sampledDecision(
                    logits: base, shardSize: shardSize, offset: offset,
                    transport: transport)
            }
        }
        var localIndex = 0
        for index in logits.indices where logits[index] > logits[localIndex] { localIndex = index }
        let chosen = try transport.globalArgmax(
            localLogit: logits[localIndex], localToken: offset + localIndex
        )
        try logits.withUnsafeBufferPointer { buffer in
            guard let base = buffer.baseAddress else { throw DistributedBackendError.invalidShape("empty LM head") }
            try captureLogprobs(
                logits: base, shardSize: shardSize, offset: offset,
                chosenLogit: chosen.logit, transport: transport)
        }
        return chosen
    }
}

private struct DistributedBackendFullState: Codable {
    let currentPosition: Int
    let gdnPositions: [Int]
    let qsaPositions: [Int]
    let gdnRecurrentStates: [Data]
    let gdnConvStates: [Data]
    let qsaKCache: [Data]
    let qsaVCache: [Data]
    let qsaKScales: [Data]
    let qsaKBiases: [Data]
    let qsaVScales: [Data]
    let qsaVBiases: [Data]
    let qsaRawIndexKeys: [Data]
    let qsaPooledIndexKeys: [Data]
    let pleHistory: Data
    let expertSlotKeys: [ExpertKey?]
    let activeExpertLayer: Int?
}

extension DistributedBackend {
    public func checkpointDescriptor() throws -> DistributedCheckpointDescriptor {
        DistributedCheckpointDescriptor(
            rank: rank.rawValue,
            clusterIdentity: try manifest.clusterIdentity.canonicalDigest().hex,
            modelIdentity: manifest.clusterIdentity.modelIdentity,
            packageIdentity: manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex,
            position: state.currentPosition, cacheCapacity: cacheCapacity
        )
    }

    public func checkpointDescriptor(for data: Data) throws -> DistributedCheckpointDescriptor {
        try validateFullState(data)
        let saved = try PropertyListDecoder().decode(DistributedBackendFullState.self, from: data)
        return DistributedCheckpointDescriptor(
            rank: rank.rawValue,
            clusterIdentity: try manifest.clusterIdentity.canonicalDigest().hex,
            modelIdentity: manifest.clusterIdentity.modelIdentity,
            packageIdentity: manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex,
            position: saved.currentPosition, cacheCapacity: cacheCapacity
        )
    }

    public func captureFullState() throws -> Data {
        guard expertLoadBackups.isEmpty else {
            throw DistributedBackendError.unsupported("checkpoint with pending expert slices")
        }
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(
            DistributedBackendFullState(
                currentPosition: state.currentPosition,
                gdnPositions: additionalState.gdnPositions,
                qsaPositions: additionalState.qsaPositions,
                gdnRecurrentStates: state.gdnRecurrentStates.map(Self.stateData),
                gdnConvStates: state.gdnConvStates.map(Self.stateData),
                qsaKCache: state.qsaKCache.map(Self.stateData),
                qsaVCache: state.qsaVCache.map(Self.stateData),
                qsaKScales: additionalState.qsaKScales.map(Self.stateData),
                qsaKBiases: additionalState.qsaKBiases.map(Self.stateData),
                qsaVScales: additionalState.qsaVScales.map(Self.stateData),
                qsaVBiases: additionalState.qsaVBiases.map(Self.stateData),
                qsaRawIndexKeys: additionalState.qsaRawIndexKeys.map(Self.stateData),
                qsaPooledIndexKeys: additionalState.qsaPooledIndexKeys.map(Self.stateData),
                pleHistory: Self.stateData(additionalState.pleState.history),
                expertSlotKeys: expertSlotKeys,
                activeExpertLayer: activeExpertLayer
            ))
    }

    public struct GDNLayerSnapshot: Sendable {
        let gdnPosition: Int
        let recurrentState: Data
        let convState: Data
    }

    static func makeGDNSnapshotRow<Buffer>(
        layers: Int, recurrentBuffer: (Int) throws -> Buffer,
        convolutionBuffer: (Int) throws -> Buffer, release: ([Buffer]) -> Void
    ) rethrows -> ([Buffer], [Buffer]) {
        var recurrent: [Buffer] = []
        var convolution: [Buffer] = []
        recurrent.reserveCapacity(layers)
        convolution.reserveCapacity(layers)
        do {
            for layer in 0..<layers {
                recurrent.append(try recurrentBuffer(layer))
                convolution.append(try convolutionBuffer(layer))
            }
        } catch {
            // Standalone buffers may already be registered with the Metal residency set.
            release(recurrent + convolution)
            throw error
        }
        return (recurrent, convolution)
    }

    /// Publish only complete snapshot rows so allocation failure can be retried.
    public func ensureGDNSnapshotSlots(_ slotCount: Int) throws {
        let gdnLayers = state.gdnRecurrentStates.count
        while gdnSnapshotRecurrent.count < slotCount {
            let (recRow, convRow) = try Self.makeGDNSnapshotRow(
                layers: gdnLayers,
                recurrentBuffer: { try context.makeSharedBuffer(byteCount: state.gdnRecurrentStates[$0].length) },
                convolutionBuffer: { try context.makeSharedBuffer(byteCount: state.gdnConvStates[$0].length) },
                release: context.removeFromResidencySet
            )
            gdnSnapshotRecurrent.append(recRow)
            gdnSnapshotConv.append(convRow)
            gdnSnapshotPositions.append([Int](repeating: 0, count: 48))
        }
    }

    public func captureGDNLayerStateInPlace(layer: Int, slot: Int) {
        let gdnIndex = layer - (layer + 1) / 4
        let recBuf = state.gdnRecurrentStates[gdnIndex]
        let convBuf = state.gdnConvStates[gdnIndex]
        memcpy(gdnSnapshotRecurrent[slot][gdnIndex].contents(), recBuf.contents(), recBuf.length)
        memcpy(gdnSnapshotConv[slot][gdnIndex].contents(), convBuf.contents(), convBuf.length)
        gdnSnapshotPositions[slot][layer] = additionalState.gdnPositions[layer]
    }

    public func restoreAllGDNLayerStatesInPlace(slot: Int) {
        for layer in 0..<48 where (layer + 1) % 4 != 0 {
            let gdnIndex = layer - (layer + 1) / 4
            let recBuf = state.gdnRecurrentStates[gdnIndex]
            let convBuf = state.gdnConvStates[gdnIndex]
            memcpy(recBuf.contents(), gdnSnapshotRecurrent[slot][gdnIndex].contents(), recBuf.length)
            memcpy(convBuf.contents(), gdnSnapshotConv[slot][gdnIndex].contents(), convBuf.length)
            additionalState.gdnPositions[layer] = gdnSnapshotPositions[slot][layer]
        }
    }

    public func captureGDNLayerState(layer: Int) -> GDNLayerSnapshot {
        let gdnIndex = layer - (layer + 1) / 4
        return GDNLayerSnapshot(
            gdnPosition: additionalState.gdnPositions[layer],
            recurrentState: Self.stateData(state.gdnRecurrentStates[gdnIndex]),
            convState: Self.stateData(state.gdnConvStates[gdnIndex])
        )
    }

    public func restoreGDNLayerState(layer: Int, snapshot: GDNLayerSnapshot) {
        let gdnIndex = layer - (layer + 1) / 4
        additionalState.gdnPositions[layer] = snapshot.gdnPosition
        Self.restore(snapshot.recurrentState, to: state.gdnRecurrentStates[gdnIndex])
        Self.restore(snapshot.convState, to: state.gdnConvStates[gdnIndex])
    }

    public func capturePLEHistory() -> Data {
        Self.stateData(additionalState.pleState.history)
    }

    public func restorePLEHistory(_ data: Data) {
        additionalState.pleState.reset()
        Self.restore(data, to: additionalState.pleState.history)
    }

    public func captureQSARawIndexKeys(layer: Int) -> Data {
        let qsaIndex = layer / 4
        return Self.stateData(additionalState.qsaRawIndexKeys[qsaIndex])
    }

    public func restoreQSARawIndexKeys(layer: Int, data: Data) {
        let qsaIndex = layer / 4
        Self.restore(data, to: additionalState.qsaRawIndexKeys[qsaIndex])
    }

    public func setSpeculativePositions(currentPosition: Int, qsaPosition: Int) {
        state.currentPosition = currentPosition
        for layer in 0..<additionalState.qsaPositions.count where layer % 4 == 3 {
            additionalState.qsaPositions[layer] = qsaPosition
        }
    }

    /// Resets transient sequence state (GDN, QSA cursors/indexer, PLE) for a fresh
    /// serving request while keeping all dense weights and the expert cache warm in RAM.
    public func resetForNewRequest() {
        timingLedger.removeAll(keepingCapacity: true)
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        _ = try? drainPendingClaimedIO()
        prefetchLaunchQueue.sync {}
        prefetchPool.clearAll()
        anePrefillBatchRouter?.resetTelemetry()
        anePrefillSplitRouter?.resetTelemetry()
        discardPendingPrecommittedCommandBuffers()
        additionalState.attnInjectPrecomputedLayer = -1
        additionalState.mlpInjectPrecomputedLayer = -1
        state.currentPosition = 0
        for i in 0..<additionalState.gdnPositions.count { additionalState.gdnPositions[i] = 0 }
        for i in 0..<additionalState.qsaPositions.count { additionalState.qsaPositions[i] = 0 }
        for buf in state.gdnRecurrentStates { memset(buf.contents(), 0, buf.length) }
        for buf in state.gdnConvStates { memset(buf.contents(), 0, buf.length) }
        for buf in additionalState.qsaRawIndexKeys { memset(buf.contents(), 0, buf.length) }
        for buf in additionalState.qsaPooledIndexKeys { memset(buf.contents(), 0, buf.length) }
        additionalState.pleState.reset()
    }

    public struct PrefixCacheSnapshot: Sendable {
        public let tokens: [Int]
        /// Absolute uptime deadline, or nil for no expiry.
        var expiresAtUptimeNanoseconds: UInt64?
        /// Original TTL, used to refresh the deadline when the entry is reused.
        let ttlSeconds: TimeInterval?
        let currentPosition: Int
        let gdnPositions: [Int]
        let qsaPositions: [Int]
        let gdnRecurrentStates: [Data]
        let gdnConvStates: [Data]
        let qsaRawIndexKeys: [Data]
        let qsaPooledIndexKeys: [Data]
        let pleHistory: Data
    }

    public func capturePrefixCache(tokens: [Int], ttlSeconds: TimeInterval? = nil) {
        let snapshot = PrefixCacheSnapshot(
            tokens: tokens,
            expiresAtUptimeNanoseconds: ttlSeconds.map {
                DispatchTime.now().uptimeNanoseconds + UInt64(max(0, $0) * 1_000_000_000)
            },
            ttlSeconds: ttlSeconds,
            currentPosition: state.currentPosition,
            gdnPositions: additionalState.gdnPositions,
            qsaPositions: additionalState.qsaPositions,
            gdnRecurrentStates: state.gdnRecurrentStates.map(Self.stateData),
            gdnConvStates: state.gdnConvStates.map(Self.stateData),
            qsaRawIndexKeys: additionalState.qsaRawIndexKeys.map(Self.stateData),
            qsaPooledIndexKeys: additionalState.qsaPooledIndexKeys.map(Self.stateData),
            pleHistory: Self.stateData(additionalState.pleState.history)
        )
        let now = DispatchTime.now().uptimeNanoseconds
        cachedPrefixes.removeAll { entry in
            entry.tokens == tokens
                || entry.expiresAtUptimeNanoseconds.map { now >= $0 } == true
        }
        cachedPrefixes.append(snapshot)
        if cachedPrefixes.count > 8 {
            cachedPrefixes.removeFirst(cachedPrefixes.count - 8)
        }
    }

    /// Restores the longest cached exact prefix state whose tokens are a strict
    /// prefix of `promptIDs`. Returns the restored prefix length (`0` on miss).
    public func tryRestorePrefixCache(matching promptIDs: [Int]) -> Int {
        let now = DispatchTime.now().uptimeNanoseconds
        cachedPrefixes.removeAll { entry in
            entry.expiresAtUptimeNanoseconds.map { now >= $0 } == true
        }
        guard let index = cachedPrefixes.indices.filter({ index in
            let entry = cachedPrefixes[index]
            return !entry.tokens.isEmpty
                && promptIDs.count > entry.tokens.count
                && promptIDs.starts(with: entry.tokens)
        }).max(by: {
            cachedPrefixes[$0].tokens.count < cachedPrefixes[$1].tokens.count
        }) else {
            return 0
        }
        if let ttl = cachedPrefixes[index].ttlSeconds {
            cachedPrefixes[index].expiresAtUptimeNanoseconds =
                now + UInt64(max(0, ttl) * 1_000_000_000)
        }
        let snap = cachedPrefixes[index]
        timingLedger.removeAll(keepingCapacity: true)
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        _ = try? drainPendingClaimedIO()
        prefetchLaunchQueue.sync {}
        prefetchPool.clearAll()
        anePrefillBatchRouter?.resetTelemetry()
        anePrefillSplitRouter?.resetTelemetry()
        discardPendingPrecommittedCommandBuffers()
        additionalState.attnInjectPrecomputedLayer = -1
        additionalState.mlpInjectPrecomputedLayer = -1
        state.currentPosition = snap.currentPosition
        additionalState.gdnPositions = snap.gdnPositions
        additionalState.qsaPositions = snap.qsaPositions
        Self.restore(snap.gdnRecurrentStates, to: state.gdnRecurrentStates)
        Self.restore(snap.gdnConvStates, to: state.gdnConvStates)
        Self.restore(snap.qsaRawIndexKeys, to: additionalState.qsaRawIndexKeys)
        Self.restore(snap.qsaPooledIndexKeys, to: additionalState.qsaPooledIndexKeys)
        additionalState.pleState.reset()
        Self.restore(snap.pleHistory, to: additionalState.pleState.history)
        return snap.tokens.count
    }

    public struct SpeculativeSnapshot: Sendable {
        let currentPosition: Int
        let gdnPositions: [Int]
        let qsaPositions: [Int]
        let gdnRecurrentStates: [Data]
        let gdnConvStates: [Data]
        let pleHistory: Data
    }

    public func captureSpeculativeSnapshot() -> SpeculativeSnapshot {
        SpeculativeSnapshot(
            currentPosition: state.currentPosition,
            gdnPositions: additionalState.gdnPositions,
            qsaPositions: additionalState.qsaPositions,
            gdnRecurrentStates: state.gdnRecurrentStates.map(Self.stateData),
            gdnConvStates: state.gdnConvStates.map(Self.stateData),
            pleHistory: Self.stateData(additionalState.pleState.history)
        )
    }

    public func restoreSpeculativeSnapshot(_ snapshot: SpeculativeSnapshot) {
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        _ = try? drainPendingClaimedIO()
        prefetchLaunchQueue.sync {}
        prefetchPool.clearAll()
        discardPendingPrecommittedCommandBuffers()
        state.currentPosition = snapshot.currentPosition
        additionalState.gdnPositions = snapshot.gdnPositions
        additionalState.qsaPositions = snapshot.qsaPositions
        Self.restore(snapshot.gdnRecurrentStates, to: state.gdnRecurrentStates)
        Self.restore(snapshot.gdnConvStates, to: state.gdnConvStates)
        additionalState.pleState.reset()
        Self.restore(snapshot.pleHistory, to: additionalState.pleState.history)
    }

    public func validateFullState(_ data: Data) throws {
        let saved = try PropertyListDecoder().decode(DistributedBackendFullState.self, from: data)
        let validPosition = { (position: Int) in (0...self.configuration.maxSeqLen).contains(position) }
        guard saved.currentPosition >= 0,
            saved.currentPosition <= configuration.maxSeqLen,
            saved.gdnPositions.count == 48,
            saved.gdnPositions.allSatisfy(validPosition),
            saved.qsaPositions.count == 48,
            saved.qsaPositions.allSatisfy(validPosition),
            saved.activeExpertLayer.map({ (0..<48).contains($0) }) ?? true,
            Self.matches(saved.gdnRecurrentStates, state.gdnRecurrentStates),
            Self.matches(saved.gdnConvStates, state.gdnConvStates),
            Self.matches(saved.qsaKCache, state.qsaKCache),
            Self.matches(saved.qsaVCache, state.qsaVCache),
            Self.matches(saved.qsaKScales, additionalState.qsaKScales),
            Self.matches(saved.qsaKBiases, additionalState.qsaKBiases),
            Self.matches(saved.qsaVScales, additionalState.qsaVScales),
            Self.matches(saved.qsaVBiases, additionalState.qsaVBiases),
            Self.matches(saved.qsaRawIndexKeys, additionalState.qsaRawIndexKeys),
            Self.matches(saved.qsaPooledIndexKeys, additionalState.qsaPooledIndexKeys),
            saved.pleHistory.count == additionalState.pleState.history.length,
            saved.expertSlotKeys.count == cacheCapacity,
            saved.expertSlotKeys.enumerated().allSatisfy({ slot, key in
                guard let key else { return true }
                guard key.layer < 48 && key.expert < 512 else { return false }
                if let dp = self.dualPoolConfiguration {
                    let isWide = SlicedExpertLayout.isWideRoutedSlice(
                        layer: key.layer, expert: key.expert, rank: self.rank
                    )
                    return isWide == (slot >= dp.narrowCapacity)
                }
                return true
            })
        else {
            throw DistributedBackendError.invalidShape("checkpoint state")
        }
    }

    public func restoreFullState(from data: Data) throws {
        try validateFullState(data)
        aneSpecRouter?.waitUntilIdle()
        drainInFlightSpecCommandBuffers()
        _ = try drainPendingClaimedIO()
        prefetchLaunchQueue.sync {}
        discardPendingPrecommittedCommandBuffers()
        let saved = try PropertyListDecoder().decode(DistributedBackendFullState.self, from: data)
        state.currentPosition = saved.currentPosition
        additionalState.gdnPositions = saved.gdnPositions
        additionalState.qsaPositions = saved.qsaPositions
        Self.restore(saved.gdnRecurrentStates, to: state.gdnRecurrentStates)
        Self.restore(saved.gdnConvStates, to: state.gdnConvStates)
        Self.restore(saved.qsaKCache, to: state.qsaKCache)
        Self.restore(saved.qsaVCache, to: state.qsaVCache)
        Self.restore(saved.qsaKScales, to: additionalState.qsaKScales)
        Self.restore(saved.qsaKBiases, to: additionalState.qsaKBiases)
        Self.restore(saved.qsaVScales, to: additionalState.qsaVScales)
        Self.restore(saved.qsaVBiases, to: additionalState.qsaVBiases)
        Self.restore(saved.qsaRawIndexKeys, to: additionalState.qsaRawIndexKeys)
        Self.restore(saved.qsaPooledIndexKeys, to: additionalState.qsaPooledIndexKeys)
        additionalState.pleState.reset()
        Self.restore(saved.pleHistory, to: additionalState.pleState.history)
        memset(expertSlab.contents(), 0, expertSlab.length)
        logicalToPhysicalSlot = Self.makeInitialLogicalToPhysicalSlots(
            cacheCapacity: cacheCapacity,
            dualPool: dualPoolConfiguration,
            narrowPhysicalSlotCount: narrowPhysicalSlotCount
        )
        if Self.zeroCopyPrefetchEnabled && expertQ3Store == nil {
            if let dp = dualPoolConfiguration {
                let pf = Self.dualPoolPrefetchSlotsPerClass
                prefetchPool.resetDualPhysicalSlots(
                    narrow: Array(dp.narrowCapacity..<narrowPhysicalSlotCount),
                    wide: Array((narrowPhysicalSlotCount + dp.wideCapacity)..<(narrowPhysicalSlotCount + dp.wideCapacity + pf))
                )
            } else {
                prefetchPool.resetPhysicalSlots(Array(cacheCapacity..<(cacheCapacity + Self.prefetchExtraSlots)))
            }
        } else {
            prefetchPool.clearAll()
        }
        l2VictimCache?.clearAll()
        expertSlotKeys = saved.expertSlotKeys
        try reloadExpertSlots()
        activeExpertLayer = saved.activeExpertLayer
        expertLoadBackups.removeAll(keepingCapacity: true)
        expertKeyBackups.removeAll(keepingCapacity: true)
    }

    private func reloadExpertSlots() throws {
        for (slot, storedKey) in expertSlotKeys.enumerated() {
            guard let key = storedKey else { continue }
            activeExpertLayer = Int(key.layer)
            let slice = try layout.routedSlice(layer: key.layer, expert: key.expert, rank: rank)
            try loadExpertSlices([
                DistributedRoutedSlice(
                    route: UnshardedRoute(expertID: Int(key.expert), weight: 0),
                    cache: CacheLookupResult(slotIndex: slot, isHit: false), slice: slice
                )
            ])
            commitExpertSlices()
        }
    }

    private static func stateData(_ buffer: MTLBuffer) -> Data {
        Data(bytes: buffer.contents(), count: buffer.length)
    }

    private static func matches(_ data: [Data], _ buffers: [MTLBuffer]) -> Bool {
        data.count == buffers.count && zip(data, buffers).allSatisfy { $0.count == $1.length }
    }

    private static func restore(_ data: [Data], to buffers: [MTLBuffer]) {
        for (bytes, buffer) in zip(data, buffers) { restore(bytes, to: buffer) }
    }

    private static func restore(_ data: Data, to buffer: MTLBuffer) {
        data.withUnsafeBytes { bytes in
            guard let base = bytes.baseAddress else { return }
            memcpy(buffer.contents(), base, data.count)
        }
    }
}
