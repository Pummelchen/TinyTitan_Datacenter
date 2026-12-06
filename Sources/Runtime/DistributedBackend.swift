import Foundation
import Accelerate
import Metal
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
            let fd = open(url.path, O_RDONLY)
            guard fd >= 0 else {
                throw DistributedBackendError.invalidPlacement("failed to open \(url.path): errno \(errno)")
            }
            defer { close(fd) }
            let logicalLength = placement.shape.dimensions.first.map(Int.init)
            let count = min(logicalLength ?? Int(placement.payloadRange.length), Int(placement.payloadRange.length))
            var buf = Data(count: count)
            try buf.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var readSoFar = 0
                while readSoFar < count {
                    let n = pread(fd, base.advanced(by: readSoFar), count - readSoFar, off_t(placement.payloadRange.offset) + off_t(readSoFar))
                    if n <= 0 {
                        throw DistributedBackendError.invalidPlacement("short read on \(name): errno \(errno)")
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

private struct DistributedSharedWeights {
    let fusedGateUpScalar: MTLBuffer
    let down: MTLBuffer
    let channels: Int
    let rowBytes: Int
}

public struct DistributedBackendExecution: Sendable {
    public let result: DistributedLayerResult
    public let ledger: [DistributedBackendLedgerEntry]

    public init(result: DistributedLayerResult, ledger: [DistributedBackendLedgerEntry]) {
        self.result = result
        self.ledger = ledger
    }
}

public final class DistributedBackend: DistributedLayerBackend, DistributedRoutedActivationObserving {
    public let rank: Rank
    public private(set) var timingLedger: [DistributedBackendLedgerEntry] = []
    public var enableTimingLedger = true
    static let gpuProfilingEnabled =
        ProcessInfo.processInfo.environment["TTDD_GPU_PROFILE"] == "1"
    /// Diagnostic only: split the fused QSA score/select/attention/out phase
    /// into separate command buffers so per-kernel GPU time can be attributed.
    static let splitGPUProfileEnabled =
        ProcessInfo.processInfo.environment["TTDD_GPU_PROFILE_SPLIT"] == "1"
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
    private let scratchSharedIn: MTLBuffer
    private let scratchSharedGate: MTLBuffer
    private let scratchSharedUp: MTLBuffer
    private let scratchSharedScalar: MTLBuffer
    private let scratchSharedGateUpScalar: MTLBuffer
    private let scratchSharedHidden: MTLBuffer
    private let scratchSharedDown: MTLBuffer
    private let scratchPerSlotMoEOut: MTLBuffer
    private let scratchRouterOut: MTLBuffer
    private let scratchMoEDescriptors: MTLBuffer
    private var ioEventCounter: UInt64 = 0
    private var embedFdCache: [URL: Int32] = [:]
    /// Reused across layers for the batched HC/router block. Allocating these
    /// per call cost ~2 ms of host time at every layer.
    static let maxBatchTokens = 12
    let scratchBatchWide: MTLBuffer
    let scratchBatchAttnNorm: MTLBuffer
    let scratchBatchBlockOut: MTLBuffer
    let scratchBatchLogits: MTLBuffer
    let scratchBatchMLPNorm: MTLBuffer
    let scratchBatchDown: MTLBuffer
    let scratchBatchMixed: MTLBuffer
    let scratchBatchHCOut: MTLBuffer
    let scratchBatchRouterOut: MTLBuffer
    let scratchBatchInput: MTLBuffer
    let scratchBatchOutput: MTLBuffer
    private let scratchBatchExpertGate: MTLBuffer
    private let scratchBatchExpertUp: MTLBuffer
    private let scratchBatchExpertHidden: MTLBuffer
    private let scratchBatchExpertDown: MTLBuffer
    private let scratchBatchScalar: MTLBuffer
    private let scratchLMHeadX: MTLBuffer
    private let scratchLMHeadY: MTLBuffer
    private let scratchLMHeadPairs: MTLBuffer
    private let scratchExpertBatchBuffers: PrefillExpertBatchBuffers
    internal var gdnSnapshotRecurrent: [[MTLBuffer]] = []
    internal var gdnSnapshotConv: [[MTLBuffer]] = []
    internal var gdnSnapshotPositions: [[Int]] = []
    private let manifest: NodePackageManifest
    private let packageRoot: URL
    private let resolvedPayloads: [PackagePath: URL]
    private let layout = SlicedExpertLayout()
    private let cacheCapacity: Int
    private let expertSlab: MTLBuffer
    private let slotByteStride: Int
    private let expertQ3Store: ExpertQ3Store?
    private var expertTileBytes: Int { expertQ3Store != nil ? 28 : 36 }
    private var expertBits: Int { expertQ3Store != nil ? 3 : 4 }
    private let prefetchPool: PrefetchStagingPool
    private var readers: [PackagePath: NVMeSliceReader] = [:]
    private var buffers: [DistributedWeightKey: MTLBuffer] = [:]
    private var cachedLMHeadBuffer: MTLBuffer?
    private var cachedHCInjectWeights: [String: [Float]] = [:]
    private var shardData: [DistributedWeightKey: [UInt8]] = [:]
    private var sharedWeights: [Int: DistributedSharedWeights] = [:]
    private var expertLoadBackups: [Int: [UInt8]] = [:]
    private var expertKeyBackups: [Int: ExpertKey?] = [:]
    private var expertSlotKeys: [ExpertKey?]
    private var activeExpertLayer: Int?
    public var enableExpertRollbackBackups: Bool = true
    public var enableQSAObservation: Bool = true
    /// Verified ANE prefill partitions (M5-4). Nil means the all-Metal path;
    /// once installed, every non-exempt projection stage must be present or
    /// prefill fails closed (owner decision `c9ef0455`).
    public var anePrefillRegistry: ANEPrefillRegistry?
    public var anePrefillActive = false

    /// Fail-closed ANE partition lookup for the batched prefill path.
    /// Returns nil only when no registry is installed or the stage is on the
    /// Metal-exempt list (HC-down); a missing partition for a required stage
    /// is a hard error, not a silent GPU fallback.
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
        guard let partition = try anePartition(layer: layer, stage: stage, chunkWidth: inputs.count) else {
            throw DistributedBackendError.anePartitionMissing(layer: layer, stage: stage.rawValue)
        }
        let projected = inputs.map { row -> [Float16] in
            let values = row.map(Float16.init)
            return partition.descriptor.inputCols == 2 * values.count ? values + values : values
        }
        return try partition.project(projected)
    }

    func aneHCUpBatch(
        layer: Int, stage: ANEPrefillStage, inputs: [[Float]]
    ) throws -> [[Float16]] {
        guard let partition = try anePartition(layer: layer, stage: stage, chunkWidth: inputs.count) else {
            throw DistributedBackendError.anePartitionMissing(layer: layer, stage: stage.rawValue)
        }
        let columns = partition.descriptor.inputCols
        let modelColumns = columns / 2
        let padded = inputs.map { row -> [Float16] in
            var half = row.map(Float16.init)
            half += [Float16](repeating: 0, count: modelColumns - row.count)
            return half + half
        }
        return try partition.project(padded)
    }

    private let placementsByTensor: [String: [TensorPlacement]]
    private let routedPlacements: [TensorPlacement?]
    private let lmHeadBlocks: [TensorPlacement]

    func manifestPlacements(named name: String) -> [TensorPlacement] {
        placementsByTensor[name] ?? []
    }

    public convenience init(package: VerifiedNodePackage, cacheCapacity: Int = 2880, maxSeqLen: Int = 32768) throws {
        guard package.manifest.verificationState == .verified else {
            throw DistributedBackendError.unverifiedPackage
        }
        let configuration = try DistributedBackendConfiguration.qwen38(package: package, maxSeqLen: maxSeqLen)
        let context = try MetalContext()
        let state = try SessionState(context: context, config: SessionState.Config(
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
            configuration: configuration, cacheCapacity: cacheCapacity
        )
    }

    init(
        context: MetalContext, state: SessionState, manifest: NodePackageManifest,
        packageRoot: URL, resolvedPayloads: [PackagePath: URL],
        configuration: DistributedBackendConfiguration, cacheCapacity: Int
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
            .filter { $0.logicalRange != nil }
            .sorted { $0.logicalRange!.offset < $1.logicalRange!.offset }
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
        self.scratchSharedIn = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchSharedGate = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedUp = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedScalar = try context.makeSharedBuffer(byteCount: 16)
        self.scratchSharedGateUpScalar = try context.makeSharedBuffer(byteCount: (2 * 2048 + 16) * 4)
        self.scratchSharedHidden = try context.makeSharedBuffer(byteCount: 2048 * 4)
        self.scratchSharedDown = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchPerSlotMoEOut = try context.makeSharedBuffer(byteCount: 10 * configuration.hiddenDim * 4)
        self.scratchRouterOut = try context.makeSharedBuffer(byteCount: 512 * 4)
        self.scratchMoEDescriptors = try context.makeSharedBuffer(byteCount: 16 * MemoryLayout<FusedSliceDescriptor>.stride)
        let batch = Self.maxBatchTokens
        self.scratchBatchWide = try context.makeSharedBuffer(byteCount: batch * wide * 4)
        self.scratchBatchAttnNorm = try context.makeSharedBuffer(byteCount: batch * wide * 4)
        self.scratchBatchBlockOut = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4)
        self.scratchBatchLogits = try context.makeSharedBuffer(byteCount: batch * configuration.hcStreams * 4)
        self.scratchBatchMLPNorm = try context.makeSharedBuffer(byteCount: batch * wide * 4)
        self.scratchBatchDown = try context.makeSharedBuffer(byteCount: batch * configuration.hcLowRank * 4)
        self.scratchBatchMixed = try context.makeSharedBuffer(byteCount: batch * wide * 4)
        self.scratchBatchHCOut = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4)
        self.scratchBatchRouterOut = try context.makeSharedBuffer(byteCount: batch * 512 * 4)
        self.scratchBatchInput = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4)
        self.scratchBatchOutput = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4)
        self.scratchBatchExpertGate = try context.makeSharedBuffer(byteCount: batch * 192 * 4)
        self.scratchBatchExpertUp = try context.makeSharedBuffer(byteCount: batch * 192 * 4)
        self.scratchBatchExpertHidden = try context.makeSharedBuffer(byteCount: batch * 192 * 4)
        self.scratchBatchExpertDown = try context.makeSharedBuffer(byteCount: batch * configuration.hiddenDim * 4)
        self.scratchBatchScalar = try context.makeSharedBuffer(byteCount: batch * 4)
        self.scratchLMHeadX = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        self.scratchLMHeadY = try context.makeSharedBuffer(byteCount: (248_320 / 4) * 4)
        self.scratchLMHeadPairs = try context.makeSharedBuffer(byteCount: 8)
        self.scratchExpertBatchBuffers = try PrefillExpertBatchBuffers(
            context: context, maxTokens: batch, maxTopK: 10, maxChannels: 192, hiddenDim: configuration.hiddenDim
        )
        let q3Enabled = ProcessInfo.processInfo.environment["TTDD_EXPERT_Q3"] == "1"
        let q3Store = q3Enabled ? ExpertQ3Store(packageRoot: packageRoot, metalDevice: context.device) : nil
        self.expertQ3Store = q3Store
        let tileB = q3Store != nil ? 28 : 36
        let maximumChannels = 192
        let rawMaximum = maximumChannels * 2 * (configuration.hiddenDim / 64) * tileB
            + configuration.hiddenDim * (maximumChannels / 64) * tileB
        self.slotByteStride = q3Store?.slotByteStride ?? ((rawMaximum + 16_383) / 16_384 * 16_384)
        self.expertSlab = try context.makeSharedBuffer(byteCount: cacheCapacity * slotByteStride)
        self.prefetchPool = PrefetchStagingPool(maxSlots: 6, slotByteStride: self.slotByteStride)
    }

    deinit {
        for reader in readers.values { reader.close() }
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
        weights.withUnsafeBufferPointer { wPtr in
            normRounded.withUnsafeBufferPointer { xPtr in
                for s in 0..<streams {
                    var dot: Float = 0
                    vDSP_dotpr(wPtr.baseAddress! + s * wide, 1, xPtr.baseAddress!, 1, &dot, vDSP_Length(wide))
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
        let injectWeight = try q8WeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcStreams * (wide / 64) * 68
        )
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
        let routerWeight = try q8WeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: 512 * (configuration.hiddenDim / 64) * 68
        )

        let wideDst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        let normDst = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide {
            wideDst[i] = Float(residual[i])
            normDst[i] = Float(Float16(attnNormalized[i]))
        }
        try copy(attnBlockOutput, to: state.blockOut)

        try gpu("hc.write_read_router") { command in
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: injectWeight, x: state.normedWide, y: scratchHCLogits,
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
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: routerWeight, x: scratchHCOut, y: scratchRouterOut,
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
        let injectWeight = try q8WeightBuffer(
            named: mlpPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcStreams * (wide / 64) * 68
        )
        try copy(moeOutput, to: state.blockOut)
        try gpu("hc.mlp_write_flush") { command in
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: injectWeight, x: state.normedWide, y: scratchHCLogits,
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

    public func hcWriteReadRouterRoutesGPU(
        layer: Int, attnOutBuf: MTLBuffer, topK: Int = 10
    ) throws -> [UnshardedRoute] {
        try encodeHCWriteReadRouterGPU(layer: layer, attnOutBuf: attnOutBuf)
        let ptr = scratchRouterOut.contents().assumingMemoryBound(to: Float.self)
        return try UnshardedMath.routeFromPointer(ptr, count: 512, topK: topK)
    }

    private func encodeHCWriteReadRouterGPU(
        layer: Int, attnOutBuf: MTLBuffer
    ) throws {
        activeExpertLayer = layer
        let wide = configuration.hcStreams * configuration.hiddenDim
        let attnPrefix = try hcPrefix(layer: layer, phase: .attention)
        let mlpPrefix = try hcPrefix(layer: layer, phase: .mlp)
        let injectWeight = try q8WeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcStreams * (wide / 64) * 68
        )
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
        let routerWeight = try q8WeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: 512 * (configuration.hiddenDim / 64) * 68
        )
        try gpu("hc.write_read_router") { command in
            guard let enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: injectWeight, x: state.normedWide, y: scratchHCLogits,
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
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: routerWeight, x: scratchHCOut, y: scratchRouterOut,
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
        let injectWeight = try q8WeightBuffer(
            named: attnPrefix + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcStreams * (wide / 64) * 68
        )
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
        let routerWeight = try q8WeightBuffer(
            named: "model.language_model.layers.\(layer).mlp.gate.weight",
            shape: [512, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: 512 * (configuration.hiddenDim / 64) * 68
        )

        let wideBuf = scratchBatchWide
        let attnNormBuf = scratchBatchAttnNorm
        let blockOutBuf = scratchBatchBlockOut
        let logitsBuf = scratchBatchLogits
        let mlpNormBuf = scratchBatchMLPNorm
        let downBuf = scratchBatchDown
        let mixedBuf = scratchBatchMixed
        let hcOutBuf = scratchBatchHCOut
        let routerOutBuf = scratchBatchRouterOut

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

        if anePrefillActive && anePrefillRegistry != nil {
            try gpu("hc.write_read_batch") { command in
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: injectWeight, x: attnNormBuf, y: logitsBuf,
                    rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                )
                for t in 0..<batchSize {
                    try MetalOps.encodeHCWriteInjectLogits(
                        context: context, commandBuffer: command,
                        wide: wideBuf, wideOffset: t * wide * 4,
                        blockOut: blockOutBuf, blockOutOffset: t * configuration.hiddenDim * 4,
                        logits: logitsBuf, logitsOffset: t * configuration.hcStreams * 4,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                    try MetalOps.encodeHCGroupedRMSNorm(
                        context: context, commandBuffer: command,
                        wide: wideBuf, wideOffset: t * wide * 4,
                        gammaBF16: mlpNorm,
                        out: mlpNormBuf, outOffset: t * wide * 4,
                        hiddenDim: configuration.hiddenDim, roundToFP16: true
                    )
                }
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
                for t in 0..<batchSize {
                    try MetalOps.encodeHCReadMixFP16(
                        context: context, commandBuffer: command,
                        normalized: mlpNormBuf, normalizedOffset: t * wide * 4,
                        mixed: mixedBuf, mixedOffset: t * wide * 4,
                        out: hcOutBuf, outOffset: t * configuration.hiddenDim * 4,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                }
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
        } else {
            try gpu("hc.write_read_router_batch") { command in
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: injectWeight, x: attnNormBuf, y: logitsBuf,
                    rows: configuration.hcStreams, cols: wide, tokenCount: batchSize
                )
                for t in 0..<batchSize {
                    try MetalOps.encodeHCWriteInjectLogits(
                        context: context, commandBuffer: command,
                        wide: wideBuf, wideOffset: t * wide * 4,
                        blockOut: blockOutBuf, blockOutOffset: t * configuration.hiddenDim * 4,
                        logits: logitsBuf, logitsOffset: t * configuration.hcStreams * 4,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                    try MetalOps.encodeHCGroupedRMSNorm(
                        context: context, commandBuffer: command,
                        wide: wideBuf, wideOffset: t * wide * 4,
                        gammaBF16: mlpNorm,
                        out: mlpNormBuf, outOffset: t * wide * 4,
                        hiddenDim: configuration.hiddenDim, roundToFP16: true
                    )
                }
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
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: routerWeight, x: hcOutBuf, y: routerOutBuf,
                    rows: 512, cols: configuration.hiddenDim, tokenCount: batchSize
                )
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
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descriptors.append(FusedSliceDescriptor(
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
        _ = descriptors.withUnsafeBytes { raw in
            memcpy(scratchMoEDescriptors.contents(), raw.baseAddress!, raw.count)
        }
        try gpu("moe.routed_and_shared") { command in
            guard let enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchFusedSlicedMoE(
                context: context, encoder: enc,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: state.blockIn, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim, expertBits: expertBits
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: weights.fusedGateUpScalar, x: state.blockIn, y: scratchSharedGateUpScalar,
                rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
              let enc = command.makeComputeCommandEncoder()
        else {
            throw MetalBackendError.encoderCreationFailed
        }
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: weights.fusedGateUpScalar, x: state.blockIn, y: scratchSharedGateUpScalar,
            rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descriptors.append(FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight
            ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        _ = descriptors.withUnsafeBytes { raw in
            memcpy(scratchMoEDescriptors.contents(), raw.baseAddress!, raw.count)
        }
        try gpu("moe.routed_overlapped") { command in
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: command,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: state.blockIn, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim, expertBits: expertBits
            )
        }
        pendingShared.waitUntilCompleted()
        if let error = pendingShared.error { throw error }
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
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard let command = context.commandQueue.makeCommandBuffer(),
              let enc = command.makeComputeCommandEncoder()
        else {
            throw MetalBackendError.encoderCreationFailed
        }
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: weights.fusedGateUpScalar, x: scratchHCOut, y: scratchSharedGateUpScalar,
            rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("finishRoutedWithPendingSharedGPU")
        }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descriptors.append(FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight
            ))
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        _ = descriptors.withUnsafeBytes { raw in
            memcpy(scratchMoEDescriptors.contents(), raw.baseAddress!, raw.count)
        }
        try gpu("moe.routed_overlapped") { command in
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: command,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: scratchHCOut, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim, expertBits: expertBits
            )
        }
        pendingShared.waitUntilCompleted()
        if let error = pendingShared.error { throw error }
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
        let outBuf = try routedAndSharedPartialGPUBuffer(
            layer: layer, slices: slices, sharedSlice: sharedSlice
        )
        return floats(outBuf, count: configuration.hiddenDim)
    }

    public func routedAndSharedPartialGPUBuffer(
        layer: Int, slices: [DistributedRoutedSlice], sharedSlice: ExpertSlice
    ) throws -> MTLBuffer {
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("routedAndSharedPartialGPU")
        }
        let descPtr = scratchMoEDescriptors.contents().assumingMemoryBound(to: FusedSliceDescriptor.self)
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for (idx, routed) in slices.enumerated() {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descPtr[idx] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight
            )
            hiddenOffset += UInt32(channels)
            maximumChannels = max(maximumChannels, channels)
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        try gpu("moe.routed_and_shared") { command in
            guard let enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchFusedSlicedMoE(
                context: context, encoder: enc,
                slab: expertSlab, descriptors: scratchMoEDescriptors,
                numSlots: slices.count, maxChannelCount: maximumChannels,
                x: scratchHCOut, hidden: state.moeHidden,
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim, expertBits: expertBits
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: weights.fusedGateUpScalar, x: scratchHCOut, y: scratchSharedGateUpScalar,
                rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
        return state.moePartialOut
    }

    /// Canonical-order async MoE overlap for TP4 decode when `!misses.isEmpty`:
    /// 1) Starts non-blocking `MTLIOCommandQueue` DMA for `misses` signaling `context.ioSharedEvent`.
    /// 2) Immediately runs `shared_expert` + ALL resident routed experts on GPU (`cb1`).
    /// 3) Pre-commits `cb2` (`encodeWaitForEvent` + missing routed experts + canonical 0..<10 + shared reduce),
    ///    producing 100% bit-for-bit identical FP32 output to `routedAndSharedPartialGPUBuffer` while hiding
    ///    resident MoE compute and both CB host-encode costs behind the NVMe transfer.
    public func executeDecodeMoEWithAsyncMissesGPUBuffer(
        layer: Int,
        slices: [DistributedRoutedSlice],
        sharedSlice: ExpertSlice
    ) throws -> MTLBuffer {
        guard !slices.isEmpty, slices.count <= 10 else {
            throw DistributedBackendError.invalidShape("executeDecodeMoEWithAsyncMissesGPUBuffer")
        }
        if expertQ3Store != nil || enableExpertRollbackBackups {
            let pending = try beginSharedPartialGPU(layer: layer, sharedSlice: sharedSlice)
            let misses = slices.filter { !$0.cache.isHit }
            if !misses.isEmpty { try loadExpertSlices(misses) }
            let out = try finishRoutedWithPendingSharedGPU(layer: layer, slices: slices, pendingShared: pending)
            try copy(out, to: state.moePartialOut)
            return state.moePartialOut
        }

        activeExpertLayer = layer
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        let descPtr = scratchMoEDescriptors.contents().assumingMemoryBound(to: FusedSliceDescriptor.self)
        var hiddenOffset: UInt32 = 0
        var residentCount = 0
        var maxResidentChannels = 0
        for (canonicalSlot, routed) in slices.enumerated() where routed.cache.isHit {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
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
        var diskRequests: [(NVMeSliceReader, SliceReadRequest)] = []
        var loadedSlots: [(Int, ExpertKey)] = []
        let slabBasePtr = expertSlab.contents()
        for (canonicalSlot, routed) in slices.enumerated() where !routed.cache.isHit {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descPtr[residentCount + missingCount] = FusedSliceDescriptor(
                gateUpByteOffset: UInt64(base), downByteOffset: UInt64(base + gateUp),
                channelCount: UInt32(channels), hiddenOffset: hiddenOffset,
                routingWeight: routed.route.weight, pad: UInt32(canonicalSlot)
            )
            hiddenOffset += UInt32(channels)
            maxMissingChannels = max(maxMissingChannels, channels)
            missingCount += 1

            let placement = try expertPlacement(routed: routed)
            let expected = alignedExpertBytes(channels: channels, tileBytes: 36)
            guard placement.payloadRange.length == UInt64(expected) else {
                throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
            }
            let dest = slabBasePtr.advanced(by: base)
            let key = ExpertKey(layer: UInt8(layer), expert: UInt16(routed.route.expertID))
            if prefetchPool.waitAndCopyIfReady(key: key, destination: dest, expectedBytes: expected) {
                loadedSlots.append((slot, key))
                continue
            }
            guard let url = resolvedPayloads[placement.payloadPath] else {
                throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
            }
            let rdr = try reader(path: placement.payloadPath, url: url)
            diskRequests.append((
                rdr,
                SliceReadRequest(
                    fileOffset: placement.payloadRange.offset,
                    byteCount: expected,
                    destination: dest
                )
            ))
            loadedSlots.append((slot, key))
        }

        let routingWeights = slices.map(\.route.weight)
        let wallStart = DispatchTime.now().uptimeNanoseconds

        // 1) Launch non-blocking 4-worker F_NOCACHE NVMe DMA first (0 bytes in OS page cache!)
        let asyncNVMe = NVMeAsyncReadHandle()
        if !diskRequests.isEmpty {
            let grouped = Dictionary(grouping: diskRequests, by: { ObjectIdentifier($0.0) })
            for group in grouped.values {
                group[0].0.beginReadBatchAsync(group.map(\.1), into: asyncNVMe)
            }
        }

        // 2) Immediately commit CB1: Shared Expert + ALL Resident Routed Experts in 1 serial encoder!
        guard let cb1 = context.commandQueue.makeCommandBuffer(),
              let enc1 = cb1.makeComputeCommandEncoder()
        else {
            throw MetalBackendError.encoderCreationFailed
        }
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc1,
            tiles: weights.fusedGateUpScalar, x: scratchHCOut, y: scratchSharedGateUpScalar,
            rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
        if residentCount > 0 {
            MetalOps.dispatchPerSlotSlicedMoEQ4(
                context: context, encoder: enc1,
                slab: expertSlab, descriptors: scratchMoEDescriptors, descriptorsOffset: 0,
                numSlots: residentCount, maxChannelCount: maxResidentChannels,
                x: scratchHCOut, hidden: state.moeHidden,
                perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim
            )
        }
        enc1.endEncoding()
        cb1.commit()

        // 3) Pre-encode CB2 while CB1 + NVMe F_NOCACHE workers run concurrently, commit as soon as pread completes!
        guard let cb2 = context.commandQueue.makeCommandBuffer(),
              let enc2 = cb2.makeComputeCommandEncoder()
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
                perSlotOut: scratchPerSlotMoEOut, hiddenDim: configuration.hiddenDim
            )
        }
        MetalOps.dispatchCanonicalMoEReduceShared(
            context: context, encoder: enc2,
            perSlotOut: scratchPerSlotMoEOut, sharedDown: scratchSharedDown,
            outVec: state.moePartialOut, routingWeights: routingWeights,
            totalSlots: slices.count, outDim: configuration.hiddenDim
        )
        enc2.endEncoding()

        try asyncNVMe.wait()
        // 4) Single host wait at the end of CB2!
        if Self.gpuProfilingEnabled {
            cb2.commit()
            cb2.waitUntilCompleted()
            cb1.waitUntilCompleted()
            guard cb1.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(cb1.error.map(String.init(describing:)) ?? "cb1")
            }
            guard cb2.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(cb2.error.map(String.init(describing:)) ?? "cb2")
            }
        } else {
            let fast = context.commitAndSpinWait(cb2)
            if !fast {
                cb1.waitUntilCompleted()
                guard cb1.status == .completed else {
                    throw DistributedBackendError.gpuExecutionFailed(cb1.error.map(String.init(describing:)) ?? "cb1")
                }
                guard cb2.status == .completed else {
                    throw DistributedBackendError.gpuExecutionFailed(cb2.error.map(String.init(describing:)) ?? "cb2")
                }
            }
        }
        for (slot, key) in loadedSlots {
            expertSlotKeys[slot] = key
        }
        if enableTimingLedger || Self.gpuProfilingEnabled {
            let totalElapsed = DispatchTime.now().uptimeNanoseconds &- wallStart
            if enableTimingLedger {
                timingLedger.append(DistributedBackendLedgerEntry(
                    operation: "moe.async_nvme_and_compute", resource: .nvme, durationNanoseconds: totalElapsed
                ))
            }
            if Self.gpuProfilingEnabled {
                let s1 = cb1.gpuStartTime, e1 = cb1.gpuEndTime
                let g1 = s1 > 0 && e1 >= s1 ? UInt64((e1 - s1) * 1_000_000_000) : 0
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
        let batchSize = inputs.count
        guard batchSize > 0, batchSize == allRoutes.count else {
            throw DistributedBackendError.invalidShape("routedQ4BatchPartial")
        }
        var descriptors: [PrefillExpertSliceDescriptor] = []
        descriptors.reserveCapacity(uniqueSlices.count)
        for routed in uniqueSlices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descriptors.append(PrefillExpertSliceDescriptor(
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
        scratchExpertBatchBuffers.update(plan: plan)
        let batchBuffers = scratchExpertBatchBuffers
        let xBuf = scratchBatchInput
        if !skipInputCopy {
            let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
            for t in 0..<batchSize {
                let base = t * configuration.hiddenDim
                for i in 0..<configuration.hiddenDim {
                    xPtr[base + i] = Float(Float16(inputs[t][i]))
                }
            }
        }
        let outBuf = scratchBatchOutput
        try gpu("moe.routed_q4_batch") { command in
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: context, commandBuffer: command,
                slab: expertSlab, batch: batchBuffers,
                x: xBuf, out: outBuf, hiddenDim: configuration.hiddenDim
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
        guard !anePrefillActive || anePrefillRegistry == nil else { return nil }
        let batchSize = inputs.count
        guard batchSize > 0, batchSize <= Self.maxBatchTokens else { return nil }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard weights.channels <= 192 else { return nil }
        let xBuf = scratchBatchInput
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
            tiles: weights.fusedGateUpScalar, tilesOffset: 0, x: xBuf, y: scratchBatchExpertGate,
            rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
        )
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.fusedGateUpScalar, tilesOffset: weights.channels * weights.rowBytes,
            x: xBuf, y: scratchBatchExpertUp,
            rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
        )
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.fusedGateUpScalar, tilesOffset: 2 * weights.channels * weights.rowBytes,
            x: xBuf, y: scratchBatchScalar,
            rows: 1, cols: configuration.hiddenDim, tokenCount: batchSize
        )
        try MetalOps.encodeSharedSwiGLUFP16(
            context: context, commandBuffer: command,
            gate: scratchBatchExpertGate, up: scratchBatchExpertUp,
            out: scratchBatchExpertHidden, count: batchSize * weights.channels
        )
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: command,
            tiles: weights.down, x: scratchBatchExpertHidden, y: scratchBatchExpertDown,
            rows: configuration.hiddenDim, cols: weights.channels, tokenCount: batchSize
        )
        command.commit()
        return command
    }

    /// Reads back the result of a previously committed `beginSharedBatchPartial` command buffer.
    public func finishSharedBatchPartial(
        batchSize: Int, pendingShared: MTLCommandBuffer
    ) -> [[Float]] {
        pendingShared.waitUntilCompleted()
        let dPtr = scratchBatchExpertDown.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        let lPtr = scratchBatchScalar.contents().bindMemory(to: Float.self, capacity: batchSize)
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
        layer: Int, inputs: [[Float]], sharedSlice: ExpertSlice
    ) throws -> [[Float]] {
        let batchSize = inputs.count
        guard batchSize > 0 else { return [] }
        guard batchSize <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("sharedBatchPartial batch")
        }
        let weights = try loadShared(layer: layer, slice: sharedSlice)
        guard weights.channels <= 192 else {
            throw DistributedBackendError.invalidShape("sharedBatchPartial channels")
        }
        let xBuf = scratchBatchInput
        let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: batchSize * configuration.hiddenDim)
        for t in 0..<batchSize {
            let base = t * configuration.hiddenDim
            for i in 0..<configuration.hiddenDim {
                xPtr[base + i] = Float(Float16(inputs[t][i]))
            }
        }
        let gateBuf = scratchBatchExpertGate
        let upBuf = scratchBatchExpertUp
        let scalarBuf = scratchBatchScalar
        let hiddenBuf = scratchBatchExpertHidden
        let downBuf = scratchBatchExpertDown
        let useANE = anePrefillActive && anePrefillRegistry != nil
        if useANE {
            let sharedGateOutput = try aneProjectBatch(
                layer: layer, stage: .moeSharedGate, inputs: inputs
            )
            let upOutput = try aneProjectBatch(
                layer: layer, stage: .moeSharedUp, inputs: inputs
            )
            try copy(sharedGateOutput.flatMap { $0 }.map(Float.init), to: scalarBuf)
            try copy(upOutput.flatMap { $0 }.map(Float.init), to: upBuf)
        }
        try gpu("shared.batch_gemm") { command in
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: weights.fusedGateUpScalar, tilesOffset: 0, x: xBuf, y: gateBuf,
                rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
            )
            if !useANE {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: weights.fusedGateUpScalar, tilesOffset: weights.channels * weights.rowBytes,
                    x: xBuf, y: upBuf,
                    rows: weights.channels, cols: configuration.hiddenDim, tokenCount: batchSize
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: weights.fusedGateUpScalar, tilesOffset: 2 * weights.channels * weights.rowBytes,
                    x: xBuf, y: scalarBuf,
                    rows: 1, cols: configuration.hiddenDim, tokenCount: batchSize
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

    public func prefetchExpertKeys(_ keys: [ExpertKey]) {
        guard !enableExpertRollbackBackups, !keys.isEmpty else { return }
        let resident = Set(expertSlotKeys.compactMap { $0 })
        var reqs: [(key: ExpertKey, reader: NVMeSliceReader, fileOffset: UInt64, byteCount: Int)] = []
        for key in keys where !resident.contains(key) {
            guard let slice = try? layout.routedSlice(layer: key.layer, expert: key.expert, rank: rank) else { continue }
            guard let placement = try? routedExpertPlacement(layer: Int(key.layer), expert: Int(key.expert), slice: slice),
                  let url = resolvedPayloads[placement.payloadPath],
                  let r = try? reader(path: placement.payloadPath, url: url)
            else { continue }
            let expected = alignedExpertBytes(channels: Int(slice.channelCount), tileBytes: 36)
            guard placement.payloadRange.length == UInt64(expected) else { continue }
            reqs.append((key: key, reader: r, fileOffset: placement.payloadRange.offset, byteCount: expected))
        }
        prefetchPool.schedule(requests: reqs)
    }

    public func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws {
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
                    let layerVal = UInt8(try activeExpertLayer ?? Self.expertLayer(placement: placement))
                    let expertVal = UInt16(routed.route.expertID)
                    guard let entry = q3Store.entry(layer: layerVal, expert: expertVal) else {
                        throw DistributedBackendError.missingPlacement("q3_l\(layerVal)_e\(expertVal)")
                    }
                    q3Reqs.append((entry: entry, bufferOffset: slot * slotByteStride))
                    loadedSlots.append((slot, ExpertKey(layer: layerVal, expert: expertVal)))
                }
                if !q3Reqs.isEmpty {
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
                guard placement.payloadRange.length == UInt64(expected) else {
                    throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
                }
                let dest = expertSlab.contents().advanced(by: slot * slotByteStride)
                let key = ExpertKey(
                    layer: UInt8(try activeExpertLayer ?? Self.expertLayer(placement: placement)),
                    expert: UInt16(routed.route.expertID)
                )
                if prefetchPool.waitAndCopyIfReady(key: key, destination: dest, expectedBytes: expected) {
                    loadedSlots.append((slot, key))
                    continue
                }
                guard let url = resolvedPayloads[placement.payloadPath] else {
                    throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
                }
                let reader = try reader(path: placement.payloadPath, url: url)
                diskRequests.append((reader, SliceReadRequest(
                    fileOffset: placement.payloadRange.offset,
                    byteCount: expected, destination: dest
                ), slot, key))
                loadedSlots.append((slot, key))
            }
            if !diskRequests.isEmpty {
                let grouped = Dictionary(grouping: diskRequests, by: { ObjectIdentifier($0.0) })
                for group in grouped.values {
                    let reader = group[0].0
                    try measure(.nvme, operation: "experts.load") {
                        try reader.readBatch(group.map(\.1))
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
            guard placement.payloadRange.length == UInt64(expected) else {
                throw DistributedBackendError.invalidPlacement(placement.tensor.rawValue)
            }
            guard let url = resolvedPayloads[placement.payloadPath] else {
                throw DistributedBackendError.missingPlacement(placement.payloadPath.rawValue)
            }
            let reader = try reader(path: placement.payloadPath, url: url)
            let staging = try context.makeSharedBuffer(byteCount: expected)
            return (reader, SliceReadRequest(
                fileOffset: placement.payloadRange.offset,
                byteCount: expected, destination: staging.contents()
            ), slot, staging, expected, ExpertKey(
                layer: UInt8(try activeExpertLayer ?? Self.expertLayer(placement: placement)),
                expert: UInt16(routed.route.expertID)
            ))
        }
        let grouped = Dictionary(grouping: requests, by: { ObjectIdentifier($0.0) })
        for group in grouped.values {
            let reader = group[0].0
            try measure(.nvme, operation: "experts.load") {
                try reader.readBatch(group.map(\.1))
            }
        }
        for (_, _, slot, _, expected, _) in requests {
            let source = expertSlab.contents().advanced(by: slot * slotByteStride)
            expertLoadBackups[slot] = Array(UnsafeBufferPointer(
                start: source.assumingMemoryBound(to: UInt8.self), count: expected
            ))
            expertKeyBackups[slot] = expertSlotKeys[slot]
        }
        for (_, _, slot, staging, expected, key) in requests {
            memcpy(expertSlab.contents().advanced(by: slot * slotByteStride), staging.contents(), expected)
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
                memcpy(expertSlab.contents().advanced(by: slot * slotByteStride), $0.baseAddress, $0.count)
            }
        }
        for (slot, key) in expertKeyBackups { expertSlotKeys[slot] = key }
        expertLoadBackups.removeAll(keepingCapacity: true)
        expertKeyBackups.removeAll(keepingCapacity: true)
    }

    public func routedQ4Partial(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice]
    ) throws -> [Float] {
        guard !slices.isEmpty, slices.count <= 10,
              input.count == configuration.hiddenDim
        else { throw DistributedBackendError.invalidShape("routed Q4") }
        var descriptors: [FusedSliceDescriptor] = []
        var hiddenOffset: UInt32 = 0
        var maximumChannels = 0
        for routed in slices {
            let channels = Int(routed.slice.channelCount)
            let slot = routed.cache.slotIndex
            guard slot >= 0, slot < cacheCapacity else {
                throw DistributedBackendError.invalidCacheSlot(slot)
            }
            let base = slot * slotByteStride
            let gateUp = channels * 2 * (configuration.hiddenDim / 64) * expertTileBytes
            descriptors.append(FusedSliceDescriptor(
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
                outVec: state.moePartialOut, hiddenDim: configuration.hiddenDim, expertBits: expertBits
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
            guard let enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: weights.fusedGateUpScalar, x: scratchSharedIn, y: scratchSharedGateUpScalar,
                rows: 2 * weights.channels + 1, cols: configuration.hiddenDim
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
        for entry in trace where entry.step == .attentionAllReduce || entry.step == .moeAllReduce
            || entry.step == .routedActivationObservation
        {
            timingLedger.append(DistributedBackendLedgerEntry(
                operation: entry.step.rawValue, resource: .network,
                durationNanoseconds: entry.durationNanoseconds
            ))
        }
    }

    func hcPrefix(layer: Int, phase: DistributedHCPhase) throws -> String {
        guard layer >= 0, layer < 48 else { throw DistributedBackendError.invalidShape("layer") }
        return "model.language_model.layers.\(layer)." +
            (phase == .attention ? "attn_hyper_connection" : "mlp_hyper_connection")
    }

    func q8Project(
        name: String, rows: Int, columns: Int, input: [Float],
        logicalRange: (offset: UInt64, length: UInt64)? = nil,
        logicalDimension: Int = 0
    ) throws -> [Float] {
        let localRows = logicalDimension == 0 && logicalRange != nil ? Int(logicalRange!.length) : rows
        let localColumns = logicalDimension == 1 && logicalRange != nil ? Int(logicalRange!.length) : columns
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
        let localRows = logicalDimension == 0 && logicalRange != nil ? Int(logicalRange!.length) : rows
        let localColumns = logicalDimension == 1 && logicalRange != nil ? Int(logicalRange!.length) : columns
        let weight = try q8WeightBuffer(
            named: name, shape: [UInt64(rows), UInt64(columns)],
            logicalRange: logicalRange, logicalDimension: logicalDimension,
            expectedBytes: localRows * (localColumns / 64) * 68
        )
        return try q8ProjectExistingRaw(
            buffer: weight, rows: localRows, columns: localColumns,
            input: input, operation: name
        )
    }

    func q8ProjectExistingRaw(
        buffer tiles: MTLBuffer, rows: Int, columns: Int, input: [Float], operation: String
    ) throws -> [Float] {
        guard columns > 0, columns % 64 == 0, input.count == columns else {
            throw DistributedBackendError.invalidShape(operation)
        }
        let rounded = input.map { Float(Float16($0)) }
        let inputBuffer = try buffer(rounded)
        let output = try context.makeSharedBuffer(byteCount: rows * 4)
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
        let outputs = try projections.map { try context.makeSharedBuffer(byteCount: $0.rows * 4) }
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
        let output = try context.makeSharedBuffer(byteCount: rows * 4)
        try gpu(operation) { command in
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: tiles, x: inputBuffer, y: output, rows: rows, cols: columns
            )
        }
        return floats(output, count: rows).map { Float(Float16($0)) }
    }

    func bf16Buffer(named name: String, shape: [UInt64], label: String) throws -> MTLBuffer {
        let placement = try placement(named: name, shape: shape, logicalRange: nil, logicalDimension: 0)
        let elements = shape.reduce(UInt64(1), *)
        guard elements <= UInt64(Int.max) else { throw DistributedBackendError.invalidPlacement(label) }
        return try weightBuffer(placement: placement, expectedBytes: Int(elements) * 2)
    }

    func placement(
        named name: String, shape: [UInt64],
        logicalRange: (offset: UInt64, length: UInt64)?,
        logicalDimension: Int
    ) throws -> TensorPlacement {
        let matches = manifestPlacements(named: name).filter {
            $0.logicalDimension == logicalDimension &&
            $0.logicalRange?.offset == logicalRange?.offset &&
            $0.logicalRange?.length == logicalRange?.length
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
            $0.logicalDimension == logicalDimension &&
            $0.physicalRanks.contains(rank)
        }
        guard !matches.isEmpty, expectedBytes > 0 else {
            throw DistributedBackendError.missingPlacement(name)
        }
        guard matches.allSatisfy({ $0.shape.dimensions == shape }) else {
            throw DistributedBackendError.invalidPlacement(name)
        }
        let ordered: [TensorPlacement]
        if let logicalRange {
            ordered = matches.filter {
                guard let range = $0.logicalRange else { return false }
                return range.offset >= logicalRange.offset && range.end <= logicalRange.offset + logicalRange.length
            }.sorted { $0.logicalRange!.offset < $1.logicalRange!.offset }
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
        guard written == expectedBytes, logicalRange == nil || nextOffset == logicalRange!.offset + logicalRange!.length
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
        let output = try context.makeSharedBuffer(byteCount: expectedBytes)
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
        let output = try context.makeSharedBuffer(byteCount: expectedBytes)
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
            try reader.readBatch([SliceReadRequest(
                fileOffset: placement.payloadRange.offset + relativeOffset,
                byteCount: byteCount, destination: destination
            )])
        }
    }

    func gpu(_ operation: String, encode: (MTLCommandBuffer) throws -> Void) throws {
        if !enableTimingLedger && !Self.gpuProfilingEnabled {
            try autoreleasepool {
                guard let command = context.commandQueue.makeCommandBuffer() else {
                    throw DistributedBackendError.commandBufferCreationFailed
                }
                try encode(command)
                if !context.commitAndSpinWait(command) {
                    guard command.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(command.error.map(String.init(describing:)) ?? "unknown")
                    }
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
                try encode(command)
                if Self.gpuProfilingEnabled {
                    command.commit()
                    command.waitUntilCompleted()
                    guard command.status == .completed else {
                        throw DistributedBackendError.gpuExecutionFailed(command.error.map(String.init(describing:)) ?? "unknown")
                    }
                    let wall = DispatchTime.now().uptimeNanoseconds &- wallStart
                    let start = command.gpuStartTime, end = command.gpuEndTime
                    let gpu = start > 0 && end >= start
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
            timingLedger.append(DistributedBackendLedgerEntry(
                operation: operation, resource: resource,
                durationNanoseconds: DispatchTime.now().uptimeNanoseconds &- start
            ))
        }
        return try body()
    }

    func recordExternalTiming(_ resource: DistributedBackendResource, operation: String, since start: UInt64) {
        timingLedger.append(DistributedBackendLedgerEntry(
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

    func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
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
            $0.tensor.rawValue.hasPrefix("routed.layer.") && $0.tensor.rawValue.hasSuffix(suffix) &&
            $0.logicalRange?.offset == range.0 && $0.logicalRange?.length == range.1
        }
        guard let match = matches.first, matches.count == 1 else {
            throw DistributedBackendError.missingPlacement(suffix)
        }
        return match
    }

    private func routedExpertPlacement(layer: Int, expert: Int, slice: ExpertSlice) throws -> TensorPlacement {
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
            $0.tensor.rawValue == name &&
            $0.logicalDimension == 0 &&
            $0.logicalRange?.offset == UInt64(slice.channelStart) &&
            $0.logicalRange?.length == UInt64(slice.channelCount)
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

    private func alignedExpertBytes(channels: Int, tileBytes: Int) -> Int {
        let raw = channels * 2 * (configuration.hiddenDim / 64) * tileBytes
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
        let fusedBuf = try context.makeSharedBuffer(byteCount: (2 * channels + 1) * rowBytes)
        let fusedDst = fusedBuf.contents()
        var down = [UInt8]()
        down.reserveCapacity(downBytes)
        record.withUnsafeBytes { raw in
            let src = raw.baseAddress!
            for row in 0..<channels {
                let base = row * 2 * rowBytes
                memcpy(fusedDst.advanced(by: row * rowBytes), src.advanced(by: base), rowBytes)
                memcpy(fusedDst.advanced(by: (channels + row) * rowBytes), src.advanced(by: base + rowBytes), rowBytes)
            }
        }
        try readQ8SliceIntoBuffer(
            named: "model.language_model.layers.\(layer).mlp.shared_expert_gate.weight",
            shape: [1, UInt64(configuration.hiddenDim)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: rowBytes,
            destination: fusedDst.advanced(by: 2 * channels * rowBytes)
        )
        let downBase = channels * 2 * rowBytes
        down.append(contentsOf: record[downBase..<(downBase + downBytes)])
        let loaded = DistributedSharedWeights(
            fusedGateUpScalar: fusedBuf, down: try buffer(down), channels: channels, rowBytes: rowBytes
        )
        sharedWeights[layer] = loaded
        return loaded
    }

    private func reader(path: PackagePath, url: URL) throws -> NVMeSliceReader {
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
        guard vocabularySize > 0, vocabularySize % 4 == 0, token >= 0, token < vocabularySize else {
            throw DistributedBackendError.invalidShape("embedding token")
        }
        let shardSize = vocabularySize / 4
        let root = Rank(rawValue: UInt8(token / shardSize))!
        guard rank == root else { return [] }
        let rowBytes = (configuration.hiddenDim / 64) * 68
        let name = "model.language_model.embed_tokens.weight"
        let data: Data
        if let block = manifestPlacements(named: name).first(where: { p in
            guard let lr = p.logicalRange else { return false }
            return UInt64(token) >= lr.offset && UInt64(token) < lr.end
        }), let url = resolvedPayloads[block.payloadPath] {
            let rowInBlock = token - Int(block.logicalRange!.offset)
            let fileOffset = off_t(block.payloadRange.offset) + off_t(rowInBlock * rowBytes)
            let fd: Int32
            if let cachedFd = embedFdCache[url] {
                fd = cachedFd
            } else {
                let opened = open(url.path, O_RDONLY)
                guard opened >= 0 else {
                    throw DistributedBackendError.invalidPlacement("failed to open \(url.path): errno \(errno)")
                }
                _ = Darwin.fcntl(opened, F_NOCACHE, 1)
                embedFdCache[url] = opened
                fd = opened
            }
            var buf = Data(count: rowBytes)
            try buf.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var readSoFar = 0
                while readSoFar < rowBytes {
                    let n = pread(fd, base.advanced(by: readSoFar), rowBytes - readSoFar, fileOffset + off_t(readSoFar))
                    if n <= 0 {
                        throw DistributedBackendError.invalidPlacement("short read on \(name): errno \(errno)")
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
            let ptr = raw.baseAddress!.assumingMemoryBound(to: UInt8.self)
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
        token: Int, vocabularySize: Int, transport: any DistributedRunnerTransporting
    ) throws {
        guard vocabularySize > 0, vocabularySize % 4 == 0, token >= 0, token < vocabularySize else {
            throw DistributedBackendError.invalidShape("embedding token")
        }
        let shardSize = vocabularySize / 4
        let root = Rank(rawValue: UInt8(token / shardSize))!
        let hiddenDim = configuration.hiddenDim
        var fp16Values: [Float16]
        if rank == root {
            let row = try embeddingRow(token: token, vocabularySize: vocabularySize)
            fp16Values = [Float16](unsafeUninitializedCapacity: hiddenDim) { buf, cnt in
                for i in 0..<hiddenDim { buf[i] = Float16(row[i]) }
                cnt = hiddenDim
            }
        } else {
            fp16Values = [Float16](repeating: 0, count: hiddenDim)
        }
        try transport.broadcastFP16Fast(&fp16Values, root: root)
        guard fp16Values.count == hiddenDim, fp16Values.allSatisfy(\.isFinite) else {
            throw DistributedBackendError.invalidShape("broadcast embedding")
        }
        let dst = state.wideResidual.contents().bindMemory(
            to: Float.self, capacity: configuration.hcStreams * hiddenDim
        )
        fp16Values.withUnsafeBufferPointer { src in
            let sp = src.baseAddress!
            for s in 0..<configuration.hcStreams {
                let base = s * hiddenDim
                for i in 0..<hiddenDim {
                    dst[base + i] = Float(sp[i])
                }
            }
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
        guard vocabularySize > 0, vocabularySize % 4 == 0 else {
            throw DistributedBackendError.invalidShape("vocabulary")
        }
        if lmHeadBlocks.count <= 1 {
            let outArr = floats(pendingMOEBuf, count: configuration.hiddenDim)
            let residual = try flushMLPWriteToGPU(layer: pendingMLPWriteLayer, moeOutput: outArr)
            return try finalDecision(residual: residual, vocabularySize: vocabularySize, transport: transport)
        }
        let shardSize = vocabularySize / 4
        let offset = Int(rank.rawValue) * shardSize
        let tilesBuffer = try ensureCachedLMHeadBuffer(vocabularySize: vocabularySize)
        let wide = configuration.hcStreams * configuration.hiddenDim
        let prevPref = try hcPrefix(layer: pendingMLPWriteLayer, phase: .mlp)
        let injectWeight = try q8WeightBuffer(
            named: prevPref + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcStreams * (wide / 64) * 68
        )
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
        try gpu("final.mlp_mixer_lm_head") { command in
            guard let enc = command.makeComputeCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: injectWeight, x: state.normedWide, y: scratchHCLogits,
                rows: configuration.hcStreams, cols: wide
            )
            MetalOps.dispatchHCWriteInjectLogits(
                context: context, encoder: enc,
                wide: state.wideResidual, blockOut: pendingMOEBuf,
                logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
                streams: configuration.hcStreams
            )
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: mixNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: mixDown, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide
            )
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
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
                rows: shardSize, cols: configuration.hiddenDim
            )
            MetalOps.dispatchArgmaxRowsPair(
                context: context, encoder: enc,
                logits: scratchLMHeadY, outPairs: scratchLMHeadPairs,
                shardVocabSize: shardSize, idOffset: offset, batchSize: 1
            )
            enc.endEncoding()
        }
        let pairRaw = scratchLMHeadPairs.contents()
        let bestLogit = pairRaw.load(fromByteOffset: 0, as: Float.self)
        let bestToken = Int(pairRaw.load(fromByteOffset: 4, as: UInt32.self))
        guard bestLogit.isFinite else {
            throw DistributedBackendError.invalidShape("local LM head")
        }
        return try transport.globalArgmax(
            localLogit: bestLogit, localToken: bestToken
        )
    }

    private func ensureCachedLMHeadBuffer(vocabularySize: Int) throws -> MTLBuffer {
        if let existing = cachedLMHeadBuffer { return existing }
        let shardSize = vocabularySize / 4
        let offset = Int(rank.rawValue) * shardSize
        let rowBytes = (configuration.hiddenDim / 64) * 68
        let totalBytes = shardSize * rowBytes
        let buf = try context.makeSharedBuffer(byteCount: totalBytes)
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
        guard vocabularySize > 0, vocabularySize % 4 == 0 else {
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
            let pairRaw = scratchLMHeadPairs.contents()
            let bestLogit = pairRaw.load(fromByteOffset: 0, as: Float.self)
            let bestToken = Int(pairRaw.load(fromByteOffset: 4, as: UInt32.self))
            guard bestLogit.isFinite else {
                throw DistributedBackendError.invalidShape("local LM head")
            }
            return try transport.globalArgmax(
                localLogit: bestLogit, localToken: bestToken
            )
        } else {
            logits = try q8Project(
                name: "lm_head.weight", rows: vocabularySize, columns: configuration.hiddenDim,
                input: hidden, logicalRange: (UInt64(offset), UInt64(shardSize)), logicalDimension: 0
            )
        }
        guard logits.count == shardSize, logits.allSatisfy(\.isFinite) else {
            throw DistributedBackendError.invalidShape("local LM head")
        }
        var localIndex = 0
        for index in logits.indices where logits[index] > logits[localIndex] { localIndex = index }
        return try transport.globalArgmax(
            localLogit: logits[localIndex], localToken: offset + localIndex
        )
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
        return try encoder.encode(DistributedBackendFullState(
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

    /// Ensures `slotCount` reusable preallocated GDN snapshot slots exist (zero per-step heap allocs).
    public func ensureGDNSnapshotSlots(_ slotCount: Int) {
        let gdnLayers = state.gdnRecurrentStates.count
        while gdnSnapshotRecurrent.count < slotCount {
            var recRow: [MTLBuffer] = []
            var convRow: [MTLBuffer] = []
            recRow.reserveCapacity(gdnLayers)
            convRow.reserveCapacity(gdnLayers)
            for i in 0..<gdnLayers {
                guard let rb = try? context.makeSharedBuffer(byteCount: state.gdnRecurrentStates[i].length),
                      let cb = try? context.makeSharedBuffer(byteCount: state.gdnConvStates[i].length)
                else { fatalError("Failed to allocate GDN snapshot MTLBuffer") }
                recRow.append(rb)
                convRow.append(cb)
            }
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
        state.currentPosition = 0
        for i in 0..<additionalState.gdnPositions.count { additionalState.gdnPositions[i] = 0 }
        for i in 0..<additionalState.qsaPositions.count { additionalState.qsaPositions[i] = 0 }
        for buf in state.gdnRecurrentStates { memset(buf.contents(), 0, buf.length) }
        for buf in state.gdnConvStates { memset(buf.contents(), 0, buf.length) }
        for buf in additionalState.qsaRawIndexKeys { memset(buf.contents(), 0, buf.length) }
        for buf in additionalState.qsaPooledIndexKeys { memset(buf.contents(), 0, buf.length) }
        additionalState.pleState.reset()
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
              saved.expertSlotKeys.allSatisfy({ key in
                  guard let key else { return true }
                  return key.layer < 48 && key.expert < 512
              })
        else {
            throw DistributedBackendError.invalidShape("checkpoint state")
        }
    }

    public func restoreFullState(from data: Data) throws {
        try validateFullState(data)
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
            try loadExpertSlices([DistributedRoutedSlice(
                route: UnshardedRoute(expertID: Int(key.expert), weight: 0),
                cache: CacheLookupResult(slotIndex: slot, isHit: false), slice: slice
            )])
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
