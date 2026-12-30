import Darwin
import Foundation
import Metal
import Core
import MetalBackend
import Package
import Packer
import Transport

public enum PipelineFullEngineError: Error, Sendable {
    case missingFile(String)
    case missingTensor(String)
    case invalidShape(String)
    case commandBufferFailed
    case nonFiniteResidual(layer: Int)
}

/// Per-stream recurrent + dynamic growable KV8 + PLE state for a single pipeline stage (12 contiguous layers: 9 GDN + 3 QSA).
public final class PipelineStageStreamState: @unchecked Sendable {
    public let gdnRecurrentStates: [MTLBuffer] // 9 layers
    public let gdnConvStates: [MTLBuffer] // 9 layers
    public var qsaKCache: [MTLBuffer] // 3 layers
    public var qsaKScales: [MTLBuffer]
    public var qsaKBiases: [MTLBuffer]
    public var qsaVCache: [MTLBuffer]
    public var qsaVScales: [MTLBuffer]
    public var qsaVBiases: [MTLBuffer]
    public let qsaRawIndexKeys: [MTLBuffer]
    public var qsaPooledIndexKeys: [MTLBuffer]
    public let pleHistory: PLEConvolutionState?
    public var previousTokens: [Int] = []
    public var position: Int = 0
    public private(set) var allocatedSeqLen: Int
    public let maxSeqLen: Int

    public init(context: MetalContext, stage: Int, maxSeqLen: Int) throws {
        self.maxSeqLen = maxSeqLen
        let initialSeq = min(maxSeqLen, 2048)
        self.allocatedSeqLen = initialSeq
        let gdnStateBytes = 48 * 128 * 128 * 4
        let gdnConvBytes = 10240 * 3 * 4
        self.gdnRecurrentStates = try (0..<9).map { _ in
            let b = try context.makeSharedBuffer(byteCount: gdnStateBytes)
            memset(b.contents(), 0, gdnStateBytes)
            return b
        }
        self.gdnConvStates = try (0..<9).map { _ in
            let b = try context.makeSharedBuffer(byteCount: gdnConvBytes)
            memset(b.contents(), 0, gdnConvBytes)
            return b
        }

        let kvBytes = initialSeq * 2 * 256
        let affineBytes = initialSeq * 2 * 4 * 2
        self.qsaKCache = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaKScales = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        self.qsaKBiases = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        self.qsaVCache = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: kvBytes) }
        self.qsaVScales = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        self.qsaVBiases = try (0..<3).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        self.qsaRawIndexKeys = try (0..<3).map { _ in
            let b = try context.makeSharedBuffer(byteCount: 4 * 128 * 2)
            memset(b.contents(), 0, 4 * 128 * 2)
            return b
        }
        self.qsaPooledIndexKeys = try (0..<3).map { _ in
            let b = try context.makeSharedBuffer(byteCount: max(1, (initialSeq + 3) / 4) * 128 * 2)
            memset(b.contents(), 0, max(1, (initialSeq + 3) / 4) * 128 * 2)
            return b
        }
        if stage == 0 {
            self.pleHistory = try PLEConvolutionState(context: context, channels: 4 * 2560)
        } else {
            self.pleHistory = nil
        }
    }

    public func ensureSeqCapacity(_ requiredPositions: Int, context: MetalContext) throws {
        guard requiredPositions <= maxSeqLen else {
            throw PipelineFullEngineError.invalidShape(
                "sequence position \(requiredPositions) exceeds maxSeqLen \(maxSeqLen)")
        }
        guard requiredPositions > allocatedSeqLen else { return }
        var newLen = max(allocatedSeqLen, 2048)
        while newLen < requiredPositions && newLen < maxSeqLen {
            newLen = min(maxSeqLen, newLen * 2)
        }
        newLen = min(maxSeqLen, max(newLen, requiredPositions))
        let newKVBytes = newLen * 2 * 256
        let newAffineBytes = newLen * 2 * 4 * 2
        let newPooledBytes = max(1, (newLen + 3) / 4) * 128 * 2
        var retired: [MTLBuffer] = []
        retired.reserveCapacity(3 * 7)
        for i in 0..<3 {
            let grow: (MTLBuffer, Int) throws -> MTLBuffer = { old, targetBytes in
                let fresh = try context.makeSharedBuffer(byteCount: targetBytes)
                let copied = min(old.length, targetBytes)
                memcpy(fresh.contents(), old.contents(), copied)
                if targetBytes > copied {
                    memset(fresh.contents().advanced(by: copied), 0, targetBytes - copied)
                }
                retired.append(old)
                return fresh
            }
            qsaKCache[i] = try grow(qsaKCache[i], newKVBytes)
            qsaKScales[i] = try grow(qsaKScales[i], newAffineBytes)
            qsaKBiases[i] = try grow(qsaKBiases[i], newAffineBytes)
            qsaVCache[i] = try grow(qsaVCache[i], newKVBytes)
            qsaVScales[i] = try grow(qsaVScales[i], newAffineBytes)
            qsaVBiases[i] = try grow(qsaVBiases[i], newAffineBytes)
            qsaPooledIndexKeys[i] = try grow(qsaPooledIndexKeys[i], newPooledBytes)
        }
        context.removeFromResidencySet(retired)
        allocatedSeqLen = newLen
        context.commitResidencySet()
    }

    public func reset() {
        for b in gdnRecurrentStates { memset(b.contents(), 0, b.length) }
        for b in gdnConvStates { memset(b.contents(), 0, b.length) }
        for b in qsaRawIndexKeys { memset(b.contents(), 0, b.length) }
        pleHistory?.reset()
        previousTokens.removeAll(keepingCapacity: true)
        position = 0
    }

    /// Fast unified-memory state clone (GDN + QSA KV8 + PLE history) for 1x shared-prefix prefill fan-out.
    public func clone(from src: PipelineStageStreamState, context: MetalContext) throws {
        try ensureSeqCapacity(max(1, src.position), context: context)
        for i in 0..<gdnRecurrentStates.count {
            memcpy(gdnRecurrentStates[i].contents(), src.gdnRecurrentStates[i].contents(), gdnRecurrentStates[i].length)
            memcpy(gdnConvStates[i].contents(), src.gdnConvStates[i].contents(), gdnConvStates[i].length)
        }
        let kvBytes = src.position * PipelineStageFullEngine.qsaKVHeads * PipelineStageFullEngine.qsaHeadDim
        let affineGroups = (PipelineStageFullEngine.qsaHeadDim + 63) / 64
        let sbBytes = src.position * PipelineStageFullEngine.qsaKVHeads * affineGroups * 2
        // `qsaPooledIndexKeys` stores `finalizedBlocks = src.position / ratio` finalized 4-token blocks
        // (the ragged `src.position % ratio` tokens live in `qsaRawIndexKeys`), so exact finalized byte count is:
        let finalizedPooledBlocks = src.position / PipelineStageFullEngine.indexerCompressRatio
        let pooledBytes = finalizedPooledBlocks * PipelineStageFullEngine.indexerHeadDim * 2
        for i in 0..<qsaKCache.count {
            if kvBytes > 0 {
                memcpy(qsaKCache[i].contents(), src.qsaKCache[i].contents(), min(kvBytes, qsaKCache[i].length))
                memcpy(qsaVCache[i].contents(), src.qsaVCache[i].contents(), min(kvBytes, qsaVCache[i].length))
            }
            if sbBytes > 0 {
                memcpy(qsaKScales[i].contents(), src.qsaKScales[i].contents(), min(sbBytes, qsaKScales[i].length))
                memcpy(qsaKBiases[i].contents(), src.qsaKBiases[i].contents(), min(sbBytes, qsaKBiases[i].length))
                memcpy(qsaVScales[i].contents(), src.qsaVScales[i].contents(), min(sbBytes, qsaVScales[i].length))
                memcpy(qsaVBiases[i].contents(), src.qsaVBiases[i].contents(), min(sbBytes, qsaVBiases[i].length))
            }
            if pooledBytes > 0 {
                memcpy(
                    qsaPooledIndexKeys[i].contents(), src.qsaPooledIndexKeys[i].contents(), min(pooledBytes, qsaPooledIndexKeys[i].length))
            }
            memcpy(qsaRawIndexKeys[i].contents(), src.qsaRawIndexKeys[i].contents(), qsaRawIndexKeys[i].length)
        }
        if let dstPLE = pleHistory, let srcPLE = src.pleHistory {
            memcpy(dstPLE.history.contents(), srcPLE.history.contents(), dstPLE.history.length)
        }
        self.previousTokens = src.previousTokens
        self.position = src.position
    }
}

/// Complete 12-layer Exact-Q4 + Exact-Q8/BF16 Pipeline Stage Engine for Plan V4.
/// Preserves 100% exact Q4 routed expert quality and exact Q8/BF16 dense weights with ZERO AllReduces inside the 12 layers.
public final class PipelineStageFullEngine: @unchecked Sendable {
    public static let hiddenDim = 2560
    public static let hcStreams = 4
    public static let wideDim = 10240
    public static let hcLowRank = 320
    public static let vocabSize = 248_320
    public static let gdnKeyHeads = 16
    public static let gdnValueHeads = 48
    public static let gdnKeyDim = 128
    public static let gdnValueDim = 128
    public static let qsaQHeads = 24
    public static let qsaKVHeads = 2
    public static let qsaHeadDim = 256
    public static let qsaRotaryDim = 64
    public static let indexerHeads = 4
    public static let indexerHeadDim = 128
    public static let indexerBudget = 2048
    public static let indexerCompressRatio = 4

    public let stage: Int
    public let layerRange: Range<Int>
    public let context: MetalContext
    public let cacheCapacity: Int
    public let maxSeqLen: Int
    public let expertBits: Int

    private let denseEntries: [String: PipelineStageDenseEntry]
    private let denseFd: Int32
    private var denseBuffers: [String: MTLBuffer] = [:]

    private let expertLookup: [UInt32: PipelineStageExpertEntry]
    private let expertReader: NVMeSliceReader
    let expertSlotStride: Int
    let expertSlab: MTLBuffer
    private var slotToKey: [UInt32?]
    private var keyToSlot: [UInt32: Int] = [:]
    private var slotFreq: [UInt16]
    private var slotStamp: [UInt64]
    private var slotPinnedStamp: [UInt64]
    private var pinGeneration: UInt64 = 0
    private var accessCounter: UInt64 = 0
    private var freeSlotCursor = 0
    let ioEvent: (any MTLSharedEvent)?
    private var ioEventValue: UInt64 = 0

    // Optional local PLE ngram table reader (from ~/Downloads/TTDD/models/qwen38-flash-next-hybrid/node{stage+1})
    private let pleConstants: DistributedPLEConstants?
    private let plePlacements: [TensorPlacement]
    private let lmHeadPlacements: [TensorPlacement]
    private let plePayloads: [String: URL]
    private var pleOpenFds: [URL: Int32] = [:]
    private var cachedShardedLMHead: MTLBuffer?

    public private(set) var cacheHits: UInt64 = 0
    public private(set) var cacheMisses: UInt64 = 0
    public var nvmeNanoseconds: UInt64 = 0
    public var gpuNanoseconds: UInt64 = 0
    public var cb1Nanoseconds: UInt64 = 0
    public var cb2Nanoseconds: UInt64 = 0
    public var cb3Nanoseconds: UInt64 = 0
    public var lmHeadNanoseconds: UInt64 = 0
    public private(set) var streams: [PipelineStageStreamState]

    // Shared scratch Metal buffers
    private let wideBuf: MTLBuffer
    private let normedWideBuf: MTLBuffer
    private let hcDownBuf: MTLBuffer
    private let hcMixedBuf: MTLBuffer
    private let hcOutBuf: MTLBuffer
    private let hcLogitsBuf: MTLBuffer
    private let blockOutBuf: MTLBuffer
    private let routerOutBuf: MTLBuffer
    private let moeHiddenBuf: MTLBuffer
    private let moeOutBuf: MTLBuffer
    private let moeDescBuf: MTLBuffer
    private let sharedGateBuf: MTLBuffer
    private let sharedUpBuf: MTLBuffer
    private let sharedScalarBuf: MTLBuffer
    private let sharedHiddenBuf: MTLBuffer
    private let sharedDownBuf: MTLBuffer

    // GDN scratch
    private let gdnQKVBuf: MTLBuffer
    private let gdnConvOutBuf: MTLBuffer
    private let gdnZBuf: MTLBuffer
    private let gdnABuf: MTLBuffer
    private let gdnBBuf: MTLBuffer
    private let gdnDecayBuf: MTLBuffer
    private let gdnBetaBuf: MTLBuffer
    private let gdnYBuf: MTLBuffer
    private let gdnGatedBuf: MTLBuffer
    private let gdnOutBuf: MTLBuffer

    // QSA scratch
    private let qsaQBuf: MTLBuffer
    private let qsaKBuf: MTLBuffer
    private let qsaVBuf: MTLBuffer
    private let qsaIQBuf: MTLBuffer
    private let qsaIKBuf: MTLBuffer
    private let qsaQIdxFP16Buf: MTLBuffer
    private let qsaScoresBuf: MTLBuffer
    private let qsaKeepBuf: MTLBuffer
    private let qsaAttnBuf: MTLBuffer
    private let qsaOutBuf: MTLBuffer

    // Stage 3 LM Head scratch
    private let lmHeadXBuf: MTLBuffer
    private let lmHeadYBuf: MTLBuffer

    public init(
        stageDirectory: URL,
        tpPackageRoot: URL,
        stage: Int,
        streamCount: Int = 1,
        cacheCapacity: Int = 960,
        maxSeqLen: Int = 512
    ) throws {
        self.stage = stage
        self.layerRange = (stage * 12)..<((stage + 1) * 12)
        self.cacheCapacity = cacheCapacity
        self.maxSeqLen = maxSeqLen
        self.context = try MetalContext()

        let denseManifestURL = stageDirectory.appendingPathComponent(PipelineQ3Packer.manifestFileName)
        let denseData = try Data(contentsOf: denseManifestURL)
        let denseManifest = try JSONDecoder().decode(PipelineStageManifest.self, from: denseData)
        var dMap: [String: PipelineStageDenseEntry] = [:]
        for d in denseManifest.dense { dMap[d.name] = d }
        self.denseEntries = dMap

        let denseBinURL = stageDirectory.appendingPathComponent(PipelineQ3Packer.denseFileName)
        let fd = Darwin.open(denseBinURL.path, O_RDONLY)
        guard fd >= 0 else { throw PipelineFullEngineError.missingFile(denseBinURL.path) }
        self.denseFd = fd

        // Prefer exact lossless Q4 experts (`stage_experts_q4.bin` + `stage_experts_q4.json`)
        let q4ManifestURL = stageDirectory.appendingPathComponent("stage_experts_q4.json")
        let q4BinURL = stageDirectory.appendingPathComponent("stage_experts_q4.bin")
        guard FileManager.default.fileExists(atPath: q4ManifestURL.path),
            FileManager.default.fileExists(atPath: q4BinURL.path)
        else {
            throw PipelineFullEngineError.missingFile("stage_experts_q4.bin/.json in \(stageDirectory.path)")
        }
        self.expertBits = 4
        let expData = try Data(contentsOf: q4ManifestURL)
        let expManifest = try JSONDecoder().decode(PipelineStageManifest.self, from: expData)
        var eMap: [UInt32: PipelineStageExpertEntry] = [:]
        eMap.reserveCapacity(expManifest.experts.count)
        for e in expManifest.experts {
            eMap[(UInt32(e.layer) << 16) | UInt32(e.expert)] = e
        }
        self.expertLookup = eMap
        self.expertSlotStride = expManifest.expertSlotStride
        self.expertReader = try NVMeSliceReader(fileURL: q4BinURL, metalDevice: context.device)
        self.expertSlab = try context.makeSharedBuffer(byteCount: cacheCapacity * expertSlotStride)
        self.slotToKey = [UInt32?](repeating: nil, count: cacheCapacity)
        self.slotFreq = [UInt16](repeating: 0, count: cacheCapacity)
        self.slotStamp = [UInt64](repeating: 0, count: cacheCapacity)
        self.slotPinnedStamp = [UInt64](repeating: 0, count: cacheCapacity)
        self.ioEvent = context.device.makeSharedEvent()

        // Load PLE ngram_table placements and ple_constants from existing TP node package (0 extra disk)
        let tpManifestURL = tpPackageRoot.appendingPathComponent("manifest.json")
        if let tpData = try? Data(contentsOf: tpManifestURL),
            let tpManifest = try? JSONDecoder().decode(NodePackageManifest.self, from: tpData)
        {
            self.plePlacements = tpManifest.placements.filter { $0.tensor.rawValue == "ngram_table" }
            self.lmHeadPlacements = tpManifest.placements.filter { $0.tensor.rawValue == "lm_head.weight" }
            var payloads: [String: URL] = [:]
            for p in tpManifest.placements {
                if payloads[p.payloadPath.rawValue] == nil {
                    payloads[p.payloadPath.rawValue] = tpPackageRoot.appendingPathComponent(p.payloadPath.rawValue)
                }
            }
            self.plePayloads = payloads
            if let pleConstPlacement = tpManifest.placements.first(where: { $0.tensor.rawValue == "metadata:ple_constants.json" }),
                let url = payloads[pleConstPlacement.payloadPath.rawValue],
                let file = try? FileHandle(forReadingFrom: url)
            {
                try? file.seek(toOffset: pleConstPlacement.payloadRange.offset)
                let logicalLen = pleConstPlacement.shape.dimensions.first.map(Int.init) ?? Int(pleConstPlacement.payloadRange.length)
                let count = min(logicalLen, Int(pleConstPlacement.payloadRange.length))
                let cData = file.readData(ofLength: count)
                try? file.close()
                struct RawPLEConst: Decodable {
                    let ngramSize: Int
                    let eosTokenID: Int
                    let ngramHeadsOffsets: [UInt64]
                    let ngramHeadsVocabSizes: [UInt64]
                    let layerMultipliers: [Int64]
                    enum CodingKeys: String, CodingKey {
                        case ngramSize = "ngram_size"
                        case eosTokenID = "eos_token_id"
                        case ngramHeadsOffsets = "ngram_heads_offsets"
                        case ngramHeadsVocabSizes = "ngram_heads_vocab_sizes"
                        case layerMultipliers = "layer_multipliers"
                    }
                }
                if let decoded = try? JSONDecoder().decode(RawPLEConst.self, from: cData) {
                    self.pleConstants = DistributedPLEConstants(
                        eosTokenID: decoded.eosTokenID,
                        ngramSize: decoded.ngramSize,
                        offsets: decoded.ngramHeadsOffsets,
                        vocabularySizes: decoded.ngramHeadsVocabSizes,
                        layerMultipliers: decoded.layerMultipliers
                    )
                } else {
                    self.pleConstants = nil
                }
            } else {
                self.pleConstants = nil
            }
        } else {
            self.plePlacements = []
            self.lmHeadPlacements = []
            self.plePayloads = [:]
            self.pleConstants = nil
        }

        let ctx = self.context
        self.streams = try (0..<streamCount).map { _ in
            try PipelineStageStreamState(context: ctx, stage: stage, maxSeqLen: maxSeqLen)
        }

        // Scratch buffers
        self.wideBuf = try context.makeSharedBuffer(byteCount: Self.wideDim * 4)
        self.normedWideBuf = try context.makeSharedBuffer(byteCount: Self.wideDim * 4)
        self.hcDownBuf = try context.makeSharedBuffer(byteCount: Self.hcLowRank * 4)
        self.hcMixedBuf = try context.makeSharedBuffer(byteCount: Self.wideDim * 4)
        self.hcOutBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)
        self.hcLogitsBuf = try context.makeSharedBuffer(byteCount: Self.hcStreams * 4)
        self.blockOutBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)
        self.routerOutBuf = try context.makeSharedBuffer(byteCount: 512 * 4)
        self.moeHiddenBuf = try context.makeSharedBuffer(byteCount: 10 * 640 * 4)
        self.moeOutBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)
        self.moeDescBuf = try context.makeSharedBuffer(byteCount: 10 * MemoryLayout<FusedSliceDescriptor>.stride)
        self.sharedGateBuf = try context.makeSharedBuffer(byteCount: 640 * 4)
        self.sharedUpBuf = try context.makeSharedBuffer(byteCount: 640 * 4)
        self.sharedScalarBuf = try context.makeSharedBuffer(byteCount: 4)
        self.sharedHiddenBuf = try context.makeSharedBuffer(byteCount: 640 * 4)
        self.sharedDownBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)

        let qkvCount = Self.gdnKeyHeads * Self.gdnKeyDim * 2 + Self.gdnValueHeads * Self.gdnValueDim
        let vCount = Self.gdnValueHeads * Self.gdnValueDim
        self.gdnQKVBuf = try context.makeSharedBuffer(byteCount: qkvCount * 4)
        self.gdnConvOutBuf = try context.makeSharedBuffer(byteCount: qkvCount * 4)
        self.gdnZBuf = try context.makeSharedBuffer(byteCount: vCount * 4)
        self.gdnABuf = try context.makeSharedBuffer(byteCount: Self.gdnValueHeads * 4)
        self.gdnBBuf = try context.makeSharedBuffer(byteCount: Self.gdnValueHeads * 4)
        self.gdnDecayBuf = try context.makeSharedBuffer(byteCount: Self.gdnValueHeads * 4)
        self.gdnBetaBuf = try context.makeSharedBuffer(byteCount: Self.gdnValueHeads * 4)
        self.gdnYBuf = try context.makeSharedBuffer(byteCount: vCount * 4)
        self.gdnGatedBuf = try context.makeSharedBuffer(byteCount: vCount * 4)
        self.gdnOutBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)

        let qRows = Self.qsaQHeads * 2 * Self.qsaHeadDim
        let kvRows = Self.qsaKVHeads * Self.qsaHeadDim
        let iqRows = Self.indexerHeads * Self.indexerHeadDim
        let ikRows = Self.indexerHeadDim
        self.qsaQBuf = try context.makeSharedBuffer(byteCount: qRows * 4)
        self.qsaKBuf = try context.makeSharedBuffer(byteCount: kvRows * 4)
        self.qsaVBuf = try context.makeSharedBuffer(byteCount: kvRows * 4)
        self.qsaIQBuf = try context.makeSharedBuffer(byteCount: iqRows * 4)
        self.qsaIKBuf = try context.makeSharedBuffer(byteCount: ikRows * 4)
        self.qsaQIdxFP16Buf = try context.makeSharedBuffer(byteCount: iqRows * 2)
        self.qsaScoresBuf = try context.makeSharedBuffer(byteCount: (maxSeqLen / Self.indexerCompressRatio + 2) * 4)
        self.qsaKeepBuf = try context.makeSharedBuffer(byteCount: maxSeqLen)
        self.qsaAttnBuf = try context.makeSharedBuffer(byteCount: Self.qsaQHeads * Self.qsaHeadDim * 4)
        self.qsaOutBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)

        self.lmHeadXBuf = try context.makeSharedBuffer(byteCount: Self.hiddenDim * 4)
        self.lmHeadYBuf = try context.makeSharedBuffer(byteCount: (stage == 3 ? Self.vocabSize : 1) * 4)
    }

    deinit {
        Darwin.close(denseFd)
        for fd in pleOpenFds.values { Darwin.close(fd) }
    }

    public func denseBuffer(named name: String) throws -> MTLBuffer {
        if let cached = denseBuffers[name] { return cached }
        guard let entry = denseEntries[name] else {
            throw PipelineFullEngineError.missingTensor(name)
        }
        let buf = try context.makeSharedBuffer(byteCount: entry.byteLength)
        var done = 0
        while done < entry.byteLength {
            let n = Darwin.pread(denseFd, buf.contents().advanced(by: done), entry.byteLength - done, off_t(entry.byteOffset) + off_t(done))
            guard n > 0 else { throw PipelineFullEngineError.missingFile(name) }
            done += n
        }
        denseBuffers[name] = buf
        return buf
    }

    /// Loads this rank's 1/4 shard of `lm_head.weight` (`62,080` rows = `161 MiB`) from the existing TP node package.
    public func shardedLMHeadBuffer() throws -> MTLBuffer {
        if let cached = cachedShardedLMHead { return cached }
        let shardSize = Self.vocabSize / 4
        let offset = stage * shardSize
        let rowBytes = (Self.hiddenDim / 64) * 68
        let totalBytes = shardSize * rowBytes
        let buf = try context.makeSharedBuffer(byteCount: totalBytes)
        let dst = buf.contents()
        var openFds: [URL: Int32] = [:]
        defer { for fd in openFds.values { Darwin.close(fd) } }
        guard !lmHeadPlacements.isEmpty else {
            throw PipelineFullEngineError.missingTensor("sharded lm_head.weight")
        }
        for block in lmHeadPlacements {
            guard let lr = block.logicalRange, let url = plePayloads[block.payloadPath.rawValue] else {
                throw PipelineFullEngineError.missingTensor("sharded lm_head.weight block")
            }
            let localRow = Int(lr.offset) - offset
            let blockBytes = Int(lr.length) * rowBytes
            guard localRow >= 0, localRow + Int(lr.length) <= shardSize else {
                throw PipelineFullEngineError.invalidShape("lm_head shard out of range")
            }
            let fd: Int32
            if let existing = openFds[url] {
                fd = existing
            } else {
                let opened = Darwin.open(url.path, O_RDONLY)
                guard opened >= 0 else { throw PipelineFullEngineError.missingFile(url.path) }
                openFds[url] = opened
                fd = opened
            }
            var done = 0
            while done < blockBytes {
                let n = Darwin.pread(
                    fd, dst.advanced(by: localRow * rowBytes + done), blockBytes - done, off_t(block.payloadRange.offset) + off_t(done))
                guard n > 0 else { throw PipelineFullEngineError.missingFile("sharded lm_head.weight") }
                done += n
            }
        }
        cachedShardedLMHead = buf
        return buf
    }

    /// Stage 0: Stream one token embedding row from `embed_tokens.weight` (`2,720 B`) via `pread` (0 MiB RAM).
    public func embed(token: Int) throws -> [Float16] {
        guard let entry = denseEntries["model.language_model.embed_tokens.weight"] else {
            throw PipelineFullEngineError.missingTensor("model.language_model.embed_tokens.weight")
        }
        let rowBytes = (Self.hiddenDim / 64) * 68
        var data = [UInt8](repeating: 0, count: rowBytes)
        let offset = off_t(entry.byteOffset) + off_t(token * rowBytes)
        try data.withUnsafeMutableBytes { raw in
            var done = 0
            while done < rowBytes {
                guard let base = raw.baseAddress else { throw PipelineFullEngineError.invalidShape("embedding row") }
                let n = Darwin.pread(denseFd, base.advanced(by: done), rowBytes - done, offset + off_t(done))
                guard n > 0 else { throw PipelineFullEngineError.missingFile("embed_tokens row \(token)") }
                done += n
            }
        }
        var row = [Float16](repeating: 0, count: Self.hiddenDim)
        for col in 0..<Self.hiddenDim {
            let g = col / 64
            let base = g * 68
            let scale = BF16.toFloat(UInt16(data[base + 64]) | (UInt16(data[base + 65]) << 8))
            let bias = BF16.toFloat(UInt16(data[base + 66]) | (UInt16(data[base + 67]) << 8))
            row[col] = Float16(Float(data[base + col % 64]) * scale + bias)
        }
        var wide = [Float16]()
        wide.reserveCapacity(Self.wideDim)
        for _ in 0..<Self.hcStreams { wide.append(contentsOf: row) }
        return wide
    }

    /// Reads this node's 4 local PLE heads (`640 Float16 = 1,280 B`) for `(token, previousTokens)`.
    public func readLocalPLEHeads(token: Int, previousTokens: [Int]) throws -> [Float16] {
        guard let constants = pleConstants,
            let rank = Rank(rawValue: UInt8(stage))
        else {
            return [Float16](repeating: 0, count: 4 * 160)
        }
        var ctx = [token] + previousTokens.suffix(2).reversed()
        while ctx.count < 3 { ctx.append(constants.eosTokenID) }
        var resolved = [Int](repeating: constants.eosTokenID, count: 3)
        resolved[0] = token
        var cut = false
        for slot in 1..<3 {
            let value = cut ? -1 : ctx[slot]
            cut = cut || value < 0 || value == constants.eosTokenID
            resolved[slot] = cut ? constants.eosTokenID : value
        }
        let terms = resolved.indices.map {
            UInt64(bitPattern: Int64(resolved[$0])) &* UInt64(bitPattern: constants.layerMultipliers[$0])
        }
        var rows: [Int] = []
        rows.reserveCapacity(16)
        for order in 2...3 {
            var mixed = terms[0]
            for slot in 1..<order { mixed ^= terms[slot] }
            let base = (order - 2) * 8
            for head in 0..<8 {
                rows.append(Int(mixed % constants.vocabularySizes[base + head] + constants.offsets[base + head]))
            }
        }
        let localHeads = try PLEAssignment.heads(for: rank)
        var out: [Float16] = []
        out.reserveCapacity(localHeads.count * 160)
        let rowBytes = 160 * 2
        var tmp = [UInt8](repeating: 0, count: rowBytes)
        for head in localHeads {
            let r = rows[Int(head)]
            guard
                let placement = plePlacements.first(where: { p in
                    guard let lr = p.logicalRange else { return false }
                    return UInt64(r) >= lr.offset && UInt64(r) < lr.end
                }), let url = plePayloads[placement.payloadPath.rawValue], let lr = placement.logicalRange
            else {
                throw PipelineFullEngineError.missingTensor("ngram_table row \(r)")
            }
            let fd: Int32
            if let existing = pleOpenFds[url] {
                fd = existing
            } else {
                let opened = Darwin.open(url.path, O_RDONLY)
                guard opened >= 0 else { throw PipelineFullEngineError.missingFile(url.path) }
                pleOpenFds[url] = opened
                fd = opened
            }
            let fileOff = off_t(placement.payloadRange.offset) + off_t((UInt64(r) - lr.offset) * UInt64(rowBytes))
            try tmp.withUnsafeMutableBytes { raw in
                var done = 0
                while done < rowBytes {
                    guard let base = raw.baseAddress else { throw PipelineFullEngineError.invalidShape("PLE row") }
                    let n = Darwin.pread(fd, base.advanced(by: done), rowBytes - done, fileOff + off_t(done))
                    guard n > 0 else { throw PipelineFullEngineError.missingFile("ple row \(r)") }
                    done += n
                }
            }
            for i in 0..<160 {
                let bits = UInt16(tmp[i * 2]) | (UInt16(tmp[i * 2 + 1]) << 8)
                out.append(Float16(bitPattern: bits))
            }
        }
        return out
    }

    /// Stage 0: Apply Layer-1 PLE right before layer 1 using gathered 16-head PLE embedding (`2560 Float16`).
    public func applyPLE(streamIndex: Int, residual: [Float16], gatheredPLE: [Float16]) throws -> [Float16] {
        guard stage == 0, let pleHist = streams[streamIndex].pleHistory else { return residual }
        let prefix = "model.language_model.layers.1.ple"
        let keyBuf = try denseBuffer(named: "\(prefix).key_proj.weight")
        let valBuf = try denseBuffer(named: "\(prefix).value_proj.weight")
        let normKey = bf16Values(try denseBuffer(named: "\(prefix).norm_key"))
        let normQuery = bf16Values(try denseBuffer(named: "\(prefix).norm_query"))
        let normConv = bf16Values(try denseBuffer(named: "\(prefix).norm_conv"))
        let convW = bf16Values(try denseBuffer(named: "\(prefix).conv1d"))

        let inPtr = hcOutBuf.contents().bindMemory(to: Float.self, capacity: Self.hiddenDim)
        for i in 0..<Self.hiddenDim { inPtr[i] = Float(gatheredPLE[i]) }
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: keyBuf, x: hcOutBuf, y: hcMixedBuf,
                rows: Self.wideDim, cols: Self.hiddenDim
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: valBuf, x: hcOutBuf, y: blockOutBuf,
                rows: Self.hiddenDim, cols: Self.hiddenDim
            )
            cb.commit()
            cb.waitUntilCompleted()
        }
        let key = Array(
            UnsafeBufferPointer(start: hcMixedBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim), count: Self.wideDim))
        let val = Array(
            UnsafeBufferPointer(start: blockOutBuf.contents().bindMemory(to: Float.self, capacity: Self.hiddenDim), count: Self.hiddenDim))

        let histPtr = pleHist.history.contents().bindMemory(to: Float.self, capacity: 9 * Self.wideDim)
        let keyNormed = fixedPLEGroupedNorm(key, weight: normKey)
        let queryNormed = fixedPLEGroupedNorm(residual.map(Float.init), weight: normQuery)
        var gated = [Float](repeating: 0, count: Self.wideDim)
        for s in 0..<Self.hcStreams {
            var dot: Float = 0
            let base = s * Self.hiddenDim
            for c in 0..<Self.hiddenDim {
                dot += keyNormed[base + c] * queryNormed[base + c]
            }
            let score = Float(Float16(dot / sqrt(Float(Self.hiddenDim))))
            let root = sqrt(max(abs(score), 1e-6))
            let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
            for c in 0..<Self.hiddenDim {
                gated[base + c] = Float(Float16(val[c] * gate))
            }
        }
        let normalized = fixedPLEGroupedNorm(gated, weight: normConv)
        var output = residual
        for ch in 0..<Self.wideDim {
            var acc = convW[ch * 4] * Float(Float16(histPtr[0 * Self.wideDim + ch]))
            acc += convW[ch * 4 + 1] * Float(Float16(histPtr[3 * Self.wideDim + ch]))
            acc += convW[ch * 4 + 2] * Float(Float16(histPtr[6 * Self.wideDim + ch]))
            acc += convW[ch * 4 + 3] * normalized[ch]
            let activated = Float16(acc / (1 + exp(-acc)))
            let first = Float16(Float(residual[ch]) + gated[ch])
            output[ch] = Float16(Float(first) + Float(activated))
        }
        pleHist.append(normalized.map(Float16.init))
        return output
    }

    private func fixedPLEGroupedNorm(_ values: [Float], weight: [Float]) -> [Float] {
        var result = [Float](repeating: 0, count: values.count)
        let eps: Float = 1e-6
        for s in 0..<Self.hcStreams {
            let base = s * Self.hiddenDim
            var sumSq: Float = 0
            for c in 0..<Self.hiddenDim {
                let v = values[base + c]
                sumSq += v * v
            }
            let inv = 1.0 / sqrt(sumSq / Float(Self.hiddenDim) + eps)
            for c in 0..<Self.hiddenDim {
                result[base + c] = Float(Float16(values[base + c] * inv * weight[base + c]))
            }
        }
        return result
    }

    private func bf16Values(_ buf: MTLBuffer) -> [Float] {
        let count = buf.length / 2
        let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { BF16.toFloat(ptr[$0]) }
    }

    func resolveAndLoadExperts(layer: UInt8, expertIDs: [Int]) throws -> [Int] {
        let (slots, _) = try resolveAndLoadExpertsInternal(layer: layer, expertIDs: expertIDs, async: false)
        return slots
    }

    /// Non-blocking Metal I/O expert resolver: starts sorted NVMe->MTLBuffer loads in hardware and returns
    /// an `ioEvent` value for the GPU compute command buffer to `encodeWaitForEvent` with zero CPU stall.
    func resolveAndLoadExpertsAsync(layer: UInt8, expertIDs: [Int], resetPin: Bool = true) throws -> (slots: [Int], waitEventValue: UInt64?)
    {
        try resolveAndLoadExpertsInternal(layer: layer, expertIDs: expertIDs, async: true, resetPin: resetPin)
    }

    /// Waits for an expert MTLIO submission before its destination slab is
    /// handed to a GPU command buffer, preserving the ping-pong overlap while
    /// still surfacing device I/O errors before stale data is consumed.
    func waitForAsyncExpertIO(_ value: UInt64) throws {
        try expertReader.waitForAsyncRead(value: value)
    }

    private func resolveAndLoadExpertsInternal(
        layer: UInt8,
        expertIDs: [Int],
        async: Bool,
        resetPin: Bool = true
    ) throws -> (slots: [Int], waitEventValue: UInt64?) {
        var slots: [Int] = []
        slots.reserveCapacity(expertIDs.count)
        var misses: [(entry: PipelineStageExpertEntry, bufferOffset: Int)] = []
        if resetPin { pinGeneration &+= 1 }
        let gen = pinGeneration

        var pendingMissIndices: [Int] = []
        for (idx, eid) in expertIDs.enumerated() {
            let key = (UInt32(layer) << 16) | UInt32(eid)
            accessCounter &+= 1
            if accessCounter & 0x1FFF == 0 {
                for i in 0..<cacheCapacity { slotFreq[i] >>= 1 }
            }
            if let existing = keyToSlot[key] {
                cacheHits += 1
                if slotFreq[existing] < 1000 { slotFreq[existing] &+= 1 }
                slotStamp[existing] = accessCounter
                slots.append(existing)
                slotPinnedStamp[existing] = gen
            } else {
                slots.append(-1)
                pendingMissIndices.append(idx)
            }
        }

        // Validate every miss and the aggregate victim capacity before changing
        // any slot mapping. A mid-loop capacity failure would otherwise leave
        // earlier experts recorded as resident even though the slab I/O is only
        // issued after this loop.
        for idx in pendingMissIndices {
            let key = (UInt32(layer) << 16) | UInt32(expertIDs[idx])
            guard expertLookup[key] != nil else {
                throw PipelineFullEngineError.missingTensor(
                    "expert_l\(layer)_e\(expertIDs[idx])")
            }
        }
        let usedSlots = min(max(0, freeSlotCursor), cacheCapacity)
        let freeSlots = max(0, cacheCapacity - usedSlots)
        let evictableUsed = (0..<usedSlots).filter { slotPinnedStamp[$0] != gen }.count
        guard pendingMissIndices.count <= freeSlots + evictableUsed else {
            throw PipelineFullEngineError.invalidShape(
                "expert cache capacity exhausted for layer \(layer): "
                    + "\(pendingMissIndices.count) misses, "
                    + "\(freeSlots + evictableUsed) available slots")
        }

        for idx in pendingMissIndices {
            let eid = expertIDs[idx]
            let key = (UInt32(layer) << 16) | UInt32(eid)
            guard let entry = expertLookup[key] else {
                throw PipelineFullEngineError.missingTensor("expert_l\(layer)_e\(eid)")
            }
            cacheMisses += 1
            let slot: Int
            if freeSlotCursor < cacheCapacity {
                slot = freeSlotCursor
                freeSlotCursor += 1
            } else {
                var bestSlot: Int?
                var bestFreq = UInt16.max
                var bestStamp = UInt64.max
                for s in 0..<cacheCapacity where slotPinnedStamp[s] != gen {
                    let f = slotFreq[s]
                    if f < bestFreq || (f == bestFreq && slotStamp[s] < bestStamp) {
                        bestFreq = f
                        bestStamp = slotStamp[s]
                        bestSlot = s
                        if f == 0 { break }
                    }
                }
                guard let victim = bestSlot else {
                    throw PipelineFullEngineError.invalidShape(
                        "expert cache has no unpinned slot for layer \(layer) expert \(eid)")
                }
                slot = victim
            }
            if let oldKey = slotToKey[slot] {
                keyToSlot.removeValue(forKey: oldKey)
            }
            slotToKey[slot] = key
            keyToSlot[key] = slot
            slotFreq[slot] = 1
            slotStamp[slot] = accessCounter
            slotPinnedStamp[slot] = gen
            misses.append((entry: entry, bufferOffset: slot * expertSlotStride))
            slots[idx] = slot
        }

        var waitVal: UInt64? = nil
        if !misses.isEmpty {
            let reqs = misses.map {
                MetalBufferReadRequest(
                    fileOffset: Int($0.entry.byteOffset),
                    byteCount: $0.entry.byteLength,
                    bufferOffset: $0.bufferOffset
                )
            }
            let t0 = DispatchTime.now().uptimeNanoseconds
            if async, let ev = ioEvent {
                ioEventValue &+= 1
                let v = ioEventValue
                if try expertReader.readIntoMetalBufferAsync(expertSlab, requests: reqs, signalEvent: ev, value: v) {
                    waitVal = v
                }
            } else {
                try expertReader.readIntoMetalBuffer(expertSlab, requests: reqs)
            }
            nvmeNanoseconds &+= DispatchTime.now().uptimeNanoseconds - t0
        }
        return (slots, waitVal)
    }

    /// Executes one full local layer (Attention [GDN or QSA] + HC Write + MLP HC Read + Router + Exact-Q4 MoE + Shared Expert + MLP HC Write).
    public func executeLayer(streamIndex: Int, layer: Int, position: Int, residual: [Float16]) throws -> [Float16] {
        let st = streams[streamIndex]
        let isQSA = (layer + 1) % 4 == 0
        let localIdx = layer - layerRange.lowerBound
        let qsaIdx = localIdx / 4
        let gdnIdx = localIdx - (localIdx + 1) / 4

        let attnHCPrefix = "model.language_model.layers.\(layer).attn_hyper_connection"
        let mlpHCPrefix = "model.language_model.layers.\(layer).mlp_hyper_connection"

        let attnNorm = try denseBuffer(named: "\(attnHCPrefix).hc_norm")
        let attnDown = try denseBuffer(named: "\(attnHCPrefix).input_mix_weight_down.weight")
        let attnUp = try denseBuffer(named: "\(attnHCPrefix).input_mix_weight_up.weight")
        let attnInject = try denseBuffer(named: "\(attnHCPrefix).block_inject_weight.weight")

        let mlpNorm = try denseBuffer(named: "\(mlpHCPrefix).hc_norm")
        let mlpDown = try denseBuffer(named: "\(mlpHCPrefix).input_mix_weight_down.weight")
        let mlpUp = try denseBuffer(named: "\(mlpHCPrefix).input_mix_weight_up.weight")
        let mlpInject = try denseBuffer(named: "\(mlpHCPrefix).block_inject_weight.weight")
        let routerBuf = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.gate.weight")

        let wPtr = wideBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim)
        for i in 0..<Self.wideDim { wPtr[i] = Float(residual[i]) }

        // 1. Attention (Full GDN or Full QSA) + Attention HC Read
        if !isQSA {
            let p = "model.language_model.layers.\(layer).linear_attn"
            let qkvW = try denseBuffer(named: "\(p).in_proj_qkv.weight")
            let zW = try denseBuffer(named: "\(p).in_proj_z.weight")
            let aW = try denseBuffer(named: "\(p).in_proj_a.weight")
            let bW = try denseBuffer(named: "\(p).in_proj_b.weight")
            let convW = try denseBuffer(named: "\(p).conv1d.weight")
            let aLogW = try denseBuffer(named: "\(p).A_log")
            let dtBiasW = try denseBuffer(named: "\(p).dt_bias")
            let gdnNormW = try denseBuffer(named: "\(p).norm.weight")
            let outProjW = try denseBuffer(named: "\(p).out_proj.weight")

            let localQ = Self.gdnKeyHeads * Self.gdnKeyDim
            let localV = Self.gdnValueHeads * Self.gdnValueDim
            let qkvCount = localQ * 2 + localV
            let repeatFactor = Self.gdnValueHeads / Self.gdnKeyHeads

            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeHCGroupedRMSNorm(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, gammaBF16: attnNorm, out: normedWideBuf,
                    hiddenDim: Self.hiddenDim, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnDown, x: normedWideBuf, y: hcDownBuf,
                    rows: Self.hcLowRank, cols: Self.wideDim
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: cb,
                    data: hcDownBuf, count: Self.hcLowRank, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnUp, x: hcDownBuf, y: hcMixedBuf,
                    rows: Self.wideDim, cols: Self.hcLowRank
                )
                try MetalOps.encodeHCReadMixFP16(
                    context: context, commandBuffer: cb,
                    normalized: normedWideBuf, mixed: hcMixedBuf, out: hcOutBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: qkvW, x: hcOutBuf, y: gdnQKVBuf,
                    rows: qkvCount, cols: Self.hiddenDim
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: zW, x: hcOutBuf, y: gdnZBuf,
                    rows: localV, cols: Self.hiddenDim
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: aW, x: hcOutBuf, y: gdnABuf,
                    rows: Self.gdnValueHeads, cols: Self.hiddenDim
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: bW, x: hcOutBuf, y: gdnBBuf,
                    rows: Self.gdnValueHeads, cols: Self.hiddenDim
                )
                try MetalOps.encodeGDNConvDecode(
                    context: context, commandBuffer: cb,
                    x: gdnQKVBuf, state: st.gdnConvStates[gdnIdx], weightBF16: convW,
                    out: gdnConvOutBuf, channels: qkvCount, roundToFP16: true
                )
                try MetalOps.encodeGDNPrepQKDecayBeta(
                    context: context, commandBuffer: cb,
                    convOut: gdnConvOutBuf, a: gdnABuf, b: gdnBBuf,
                    aLogBF16: aLogW, dtBiasBF16: dtBiasW,
                    decay: gdnDecayBuf, beta: gdnBetaBuf,
                    keyHeads: Self.gdnKeyHeads, valueHeads: Self.gdnValueHeads, keyDim: Self.gdnKeyDim
                )
                cb.commit()
                cb.waitUntilCompleted()
            }
            // Exact d0180ff9 baseline Swift decay/beta arithmetic for 5/5 token parity
            do {
                let aVals = gdnABuf.contents().bindMemory(to: Float.self, capacity: Self.gdnValueHeads)
                let bVals = gdnBBuf.contents().bindMemory(to: Float.self, capacity: Self.gdnValueHeads)
                let aLog = aLogW.contents().bindMemory(to: UInt16.self, capacity: Self.gdnValueHeads)
                let dtBias = dtBiasW.contents().bindMemory(to: UInt16.self, capacity: Self.gdnValueHeads)
                let dOut = gdnDecayBuf.contents().bindMemory(to: Float.self, capacity: Self.gdnValueHeads)
                let bOut = gdnBetaBuf.contents().bindMemory(to: Float.self, capacity: Self.gdnValueHeads)
                for h in 0..<Self.gdnValueHeads {
                    let av = Float(Float16(aVals[h]))
                    let bv = Float(Float16(bVals[h]))
                    let x = av + BF16.toFloat(dtBias[h])
                    let sp = x > 20 ? x : log(1 + exp(x))
                    dOut[h] = exp(-exp(BF16.toFloat(aLog[h])) * sp)
                    bOut[h] = 1 / (1 + exp(-bv))
                }
            }
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeGDNDeltaDecode(
                    context: context, commandBuffer: cb,
                    q: gdnConvOutBuf, qOffset: 0,
                    k: gdnConvOutBuf, kOffset: localQ * 4,
                    v: gdnConvOutBuf, vOffset: localQ * 2 * 4,
                    decay: gdnDecayBuf, beta: gdnBetaBuf,
                    state: st.gdnRecurrentStates[gdnIdx], y: gdnYBuf,
                    localHeads: Self.gdnValueHeads, keyDim: Self.gdnKeyDim, valueDim: Self.gdnValueDim,
                    qkRepeat: repeatFactor
                )
                try MetalOps.encodeGDNPerHeadNorm(
                    context: context, commandBuffer: cb,
                    y: gdnYBuf, z: gdnZBuf, weightBF16: gdnNormW, out: gdnGatedBuf,
                    vHeads: Self.gdnValueHeads, headDim: Self.gdnValueDim, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: outProjW, x: gdnGatedBuf, y: blockOutBuf,
                    rows: Self.hiddenDim, cols: localV
                )
                try MetalOps.encodeRoundFP16Inplace(
                    context: context, commandBuffer: cb, buffer: blockOutBuf, count: Self.hiddenDim
                )
                // Fused Attention HC Write + MLP HC Read + Router in the SAME command buffer!
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnInject, x: normedWideBuf, y: hcLogitsBuf,
                    rows: Self.hcStreams, cols: Self.wideDim
                )
                try MetalOps.encodeHCWriteInjectLogits(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, blockOut: blockOutBuf, logits: hcLogitsBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeHCGroupedRMSNorm(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, gammaBF16: mlpNorm, out: normedWideBuf,
                    hiddenDim: Self.hiddenDim, roundToFP16: false
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: mlpDown, x: normedWideBuf, y: hcDownBuf,
                    rows: Self.hcLowRank, cols: Self.wideDim
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: cb,
                    data: hcDownBuf, count: Self.hcLowRank, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: mlpUp, x: hcDownBuf, y: hcMixedBuf,
                    rows: Self.wideDim, cols: Self.hcLowRank
                )
                try MetalOps.encodeHCReadMixFP16(
                    context: context, commandBuffer: cb,
                    normalized: normedWideBuf, mixed: hcMixedBuf, out: hcOutBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: routerBuf, x: hcOutBuf, y: routerOutBuf,
                    rows: 512, cols: Self.hiddenDim
                )
                cb.commit()
                cb.waitUntilCompleted()
            }
        } else {
            // QSA Layer
            let p = "model.language_model.layers.\(layer).self_attn"
            let qW = try denseBuffer(named: "\(p).q_proj.weight")
            let kW = try denseBuffer(named: "\(p).k_proj.weight")
            let vW = try denseBuffer(named: "\(p).v_proj.weight")
            let iqW = try denseBuffer(named: "\(p).indexer.index_q_proj.weight")
            let ikW = try denseBuffer(named: "\(p).indexer.index_k_proj.weight")
            let qNorm = try denseBuffer(named: "\(p).q_norm")
            let kNorm = try denseBuffer(named: "\(p).k_norm")
            let iqNorm = try denseBuffer(named: "\(p).indexer.q_layernorm")
            let ikNorm = try denseBuffer(named: "\(p).indexer.k_layernorm")
            let oProjW = try denseBuffer(named: "\(p).o_proj.weight")

            let qRows = Self.qsaQHeads * 2 * Self.qsaHeadDim
            let kvRows = Self.qsaKVHeads * Self.qsaHeadDim
            let iqRows = Self.indexerHeads * Self.indexerHeadDim
            let ikRows = Self.indexerHeadDim
            let oCols = Self.qsaQHeads * Self.qsaHeadDim

            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeHCGroupedRMSNorm(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, gammaBF16: attnNorm, out: normedWideBuf,
                    hiddenDim: Self.hiddenDim, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnDown, x: normedWideBuf, y: hcDownBuf,
                    rows: Self.hcLowRank, cols: Self.wideDim
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: cb,
                    data: hcDownBuf, count: Self.hcLowRank, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnUp, x: hcDownBuf, y: hcMixedBuf,
                    rows: Self.wideDim, cols: Self.hcLowRank
                )
                try MetalOps.encodeHCReadMixFP16(
                    context: context, commandBuffer: cb,
                    normalized: normedWideBuf, mixed: hcMixedBuf, out: hcOutBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb, tiles: qW, x: hcOutBuf, y: qsaQBuf, rows: qRows, cols: Self.hiddenDim)
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb, tiles: kW, x: hcOutBuf, y: qsaKBuf, rows: kvRows, cols: Self.hiddenDim)
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb, tiles: vW, x: hcOutBuf, y: qsaVBuf, rows: kvRows, cols: Self.hiddenDim)
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb, tiles: iqW, x: hcOutBuf, y: qsaIQBuf, rows: iqRows, cols: Self.hiddenDim)
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb, tiles: ikW, x: hcOutBuf, y: qsaIKBuf, rows: ikRows, cols: Self.hiddenDim)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: qsaQBuf, count: qRows)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: qsaKBuf, count: kvRows)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: qsaVBuf, count: kvRows)
                try st.ensureSeqCapacity(position + 1, context: context)
                try MetalOps.encodeQSANormRoPEAndKV8Write(
                    context: context, commandBuffer: cb,
                    queryGate: qsaQBuf, k: qsaKBuf, v: qsaVBuf,
                    qNormBF16: qNorm, kNormBF16: kNorm,
                    kCache: st.qsaKCache[qsaIdx], kScales: st.qsaKScales[qsaIdx], kBiases: st.qsaKBiases[qsaIdx],
                    vCache: st.qsaVCache[qsaIdx], vScales: st.qsaVScales[qsaIdx], vBiases: st.qsaVBiases[qsaIdx],
                    numQHeads: Self.qsaQHeads, numKVHeads: Self.qsaKVHeads,
                    headDim: Self.qsaHeadDim, rotaryDim: Self.qsaRotaryDim, position: position
                )
                cb.commit()
                cb.waitUntilCompleted()
            }

            let iqPtr = qsaIQBuf.contents().bindMemory(to: Float.self, capacity: iqRows)
            let qIdxDst = qsaQIdxFP16Buf.contents().bindMemory(to: Float16.self, capacity: iqRows)
            for i in 0..<iqRows { qIdxDst[i] = Float16(iqPtr[i]) }

            let ikPtr = qsaIKBuf.contents().bindMemory(to: Float.self, capacity: ikRows)
            let rawBuf = st.qsaRawIndexKeys[qsaIdx]
            let rawDst = rawBuf.contents().advanced(by: (position % Self.indexerCompressRatio) * Self.indexerHeadDim * 2)
                .bindMemory(to: Float16.self, capacity: ikRows)
            for i in 0..<ikRows { rawDst[i] = Float16(ikPtr[i]) }

            let visible = position + 1
            let finalized = visible / Self.indexerCompressRatio
            let rawCount = visible % Self.indexerCompressRatio
            if rawCount == 0 {
                let rawAll = rawBuf.contents().bindMemory(to: Float16.self, capacity: Self.indexerCompressRatio * Self.indexerHeadDim)
                let pooledDst = st.qsaPooledIndexKeys[qsaIdx].contents()
                    .advanced(by: (finalized - 1) * Self.indexerHeadDim * 2)
                    .bindMemory(to: Float16.self, capacity: Self.indexerHeadDim)
                for col in 0..<Self.indexerHeadDim {
                    var sum: Float = 0
                    for r in 0..<Self.indexerCompressRatio { sum += Float(rawAll[r * Self.indexerHeadDim + col]) }
                    pooledDst[col] = Float16(sum / Float(Self.indexerCompressRatio))
                }
            }

            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeQSAIndexerPooledScore(
                    context: context, commandBuffer: cb,
                    qIdx: qsaQIdxFP16Buf,
                    pooledKeys: st.qsaPooledIndexKeys[qsaIdx], rawCurrentKeys: rawBuf,
                    qNormBF16: iqNorm, kNormBF16: ikNorm, scores: qsaScoresBuf,
                    finalizedBlocks: finalized, rawCount: rawCount, position: position,
                    numHeads: Self.indexerHeads, headDim: Self.indexerHeadDim, blockRatio: Self.indexerCompressRatio
                )
                try MetalOps.encodeQSAIndexerSelect(
                    context: context, commandBuffer: cb,
                    scores: qsaScoresBuf, keep: qsaKeepBuf, visibleKeys: visible,
                    budget: Self.indexerBudget, blockRatio: Self.indexerCompressRatio
                )
                try MetalOps.encodeQSASparseAttentionDecode(
                    context: context, commandBuffer: cb,
                    queryGate: qsaQBuf,
                    kCache: st.qsaKCache[qsaIdx], kScales: st.qsaKScales[qsaIdx], kBiases: st.qsaKBiases[qsaIdx],
                    vCache: st.qsaVCache[qsaIdx], vScales: st.qsaVScales[qsaIdx], vBiases: st.qsaVBiases[qsaIdx],
                    keep: qsaKeepBuf, out: qsaAttnBuf,
                    numQHeads: Self.qsaQHeads, numKVHeads: Self.qsaKVHeads,
                    headDim: Self.qsaHeadDim, visibleKeys: visible
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: oProjW, x: qsaAttnBuf, y: blockOutBuf,
                    rows: Self.hiddenDim, cols: oCols
                )
                try MetalOps.encodeRoundFP16Inplace(
                    context: context, commandBuffer: cb, buffer: blockOutBuf, count: Self.hiddenDim
                )
                // Fused Attention HC Write + MLP HC Read + Router
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: attnInject, x: normedWideBuf, y: hcLogitsBuf,
                    rows: Self.hcStreams, cols: Self.wideDim
                )
                try MetalOps.encodeHCWriteInjectLogits(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, blockOut: blockOutBuf, logits: hcLogitsBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeHCGroupedRMSNorm(
                    context: context, commandBuffer: cb,
                    wide: wideBuf, gammaBF16: mlpNorm, out: normedWideBuf,
                    hiddenDim: Self.hiddenDim, roundToFP16: false
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: mlpDown, x: normedWideBuf, y: hcDownBuf,
                    rows: Self.hcLowRank, cols: Self.wideDim
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: cb,
                    data: hcDownBuf, count: Self.hcLowRank, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: mlpUp, x: hcDownBuf, y: hcMixedBuf,
                    rows: Self.wideDim, cols: Self.hcLowRank
                )
                try MetalOps.encodeHCReadMixFP16(
                    context: context, commandBuffer: cb,
                    normalized: normedWideBuf, mixed: hcMixedBuf, out: hcOutBuf,
                    hiddenDim: Self.hiddenDim, streams: Self.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMV(
                    context: context, commandBuffer: cb,
                    tiles: routerBuf, x: hcOutBuf, y: routerOutBuf,
                    rows: 512, cols: Self.hiddenDim
                )
                cb.commit()
                cb.waitUntilCompleted()
            }
        }

        // 2. Route Top-10 + MTLIO Exact-Q4 Expert Cache Load
        let logitsPtr = routerOutBuf.contents().bindMemory(to: Float.self, capacity: 512)
        let logits = Array(UnsafeBufferPointer(start: logitsPtr, count: 512))
        let routes = try UnshardedMath.route(logits: logits, topK: 10)
        let slots = try resolveAndLoadExperts(layer: UInt8(layer), expertIDs: routes.map(\.expertID))

        let gateUpBytes = 640 * 2 * (Self.hiddenDim / 64) * 36
        var descs: [FusedSliceDescriptor] = []
        descs.reserveCapacity(slots.count)
        for (idx, slot) in slots.enumerated() {
            let base = slot * expertSlotStride
            descs.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(base),
                    downByteOffset: UInt64(base + gateUpBytes),
                    channelCount: 640,
                    hiddenOffset: UInt32(idx * 640),
                    routingWeight: routes[idx].weight
                ))
        }
        descs.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: moeDescBuf.contents(), count: raw.count).copyMemory(from: raw)
        }

        // 3. Exact-Q4 Routed MoE + Exact-Q8 Shared Expert
        let sharedGateW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.gate_proj.weight")
        let sharedUpW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.up_proj.weight")
        let sharedDownW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.down_proj.weight")
        let sharedScalarW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert_gate.weight")

        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeFusedSlicedMoE(
                context: context, commandBuffer: cb,
                slab: expertSlab, descriptors: moeDescBuf,
                numSlots: slots.count, maxChannelCount: 640,
                x: hcOutBuf, hidden: moeHiddenBuf, outVec: moeOutBuf,
                hiddenDim: Self.hiddenDim, expertBits: 4
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: sharedGateW, x: hcOutBuf, y: sharedGateBuf,
                rows: 640, cols: Self.hiddenDim
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: sharedUpW, x: hcOutBuf, y: sharedUpBuf,
                rows: 640, cols: Self.hiddenDim
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: sharedScalarW, x: hcOutBuf, y: sharedScalarBuf,
                rows: 1, cols: Self.hiddenDim
            )
            try MetalOps.encodeSharedSwiGLUFP16(
                context: context, commandBuffer: cb,
                gate: sharedGateBuf, up: sharedUpBuf, out: sharedHiddenBuf, count: 640
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: sharedDownW, x: sharedHiddenBuf, y: sharedDownBuf,
                rows: Self.hiddenDim, cols: 640
            )
            try MetalOps.encodeSharedScalarScale(
                context: context, commandBuffer: cb,
                data: sharedDownBuf, logit: sharedScalarBuf, count: Self.hiddenDim
            )
            cb.commit()
            cb.waitUntilCompleted()
        }

        // Sum routed + shared (FP16 boundary matching DistributedBackend) and run MLP HC Write
        let rPtr = moeOutBuf.contents().bindMemory(to: Float.self, capacity: Self.hiddenDim)
        let sPtr = sharedDownBuf.contents().bindMemory(to: Float.self, capacity: Self.hiddenDim)
        let bPtr = blockOutBuf.contents().bindMemory(to: Float.self, capacity: Self.hiddenDim)
        for i in 0..<Self.hiddenDim { bPtr[i] = Float(Float16(rPtr[i] + sPtr[i])) }

        // Round wideBuf & normedWideBuf to FP16 before MLP HC Write inject (matching DistributedBackend)
        let wRoundPtr = wideBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim)
        let nPtr = normedWideBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim)
        for i in 0..<Self.wideDim {
            wRoundPtr[i] = Float(Float16(wRoundPtr[i]))
            nPtr[i] = Float(Float16(nPtr[i]))
        }

        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: mlpInject, x: normedWideBuf, y: hcLogitsBuf,
                rows: Self.hcStreams, cols: Self.wideDim
            )
            try MetalOps.encodeHCWriteInjectLogits(
                context: context, commandBuffer: cb,
                wide: wideBuf, blockOut: blockOutBuf, logits: hcLogitsBuf,
                hiddenDim: Self.hiddenDim, streams: Self.hcStreams
            )
            cb.commit()
            cb.waitUntilCompleted()
        }

        let outPtr = wideBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim)
        var nextRes = [Float16](repeating: 0, count: Self.wideDim)
        for i in 0..<Self.wideDim {
            let v = Float16(outPtr[i])
            if !v.isFinite { throw PipelineFullEngineError.nonFiniteResidual(layer: layer) }
            nextRes[i] = v
        }
        if ProcessInfo.processInfo.environment["TTDD_PP_DEBUG"] == "1" && position == 0 {
            let top3 = routes.prefix(3).map { "\($0.expertID):\(String(format: "%.3f", $0.weight))" }.joined(separator: ",")
            fputs("[L\(layer)] routes=[\(top3)] res0=\(nextRes[0]) res1=\(nextRes[1]) res2=\(nextRes[2]) res3=\(nextRes[3])\n", stderr)
        }
        return nextRes
    }

    /// Stage 3: Final `hyper_connection_mixer` HC read + `lm_head.weight` argmax → next token ID.
    public func finalDecision(residual: [Float16]) throws -> (token: Int, logit: Float) {
        let prefix = "model.language_model.hyper_connection_mixer"
        let normBuf = try denseBuffer(named: "\(prefix).hc_norm")
        let downBuf = try denseBuffer(named: "\(prefix).input_mix_weight_down.weight")
        let upBuf = try denseBuffer(named: "\(prefix).input_mix_weight_up.weight")
        let lmHeadBuf = try denseBuffer(named: "lm_head.weight")

        let wPtr = wideBuf.contents().bindMemory(to: Float.self, capacity: Self.wideDim)
        for i in 0..<Self.wideDim { wPtr[i] = Float(residual[i]) }

        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeHCGroupedRMSNorm(
                context: context, commandBuffer: cb,
                wide: wideBuf, gammaBF16: normBuf, out: normedWideBuf,
                hiddenDim: Self.hiddenDim, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: downBuf, x: normedWideBuf, y: hcDownBuf,
                rows: Self.hcLowRank, cols: Self.wideDim
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: cb,
                data: hcDownBuf, count: Self.hcLowRank, streams: Self.hcStreams
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: upBuf, x: hcDownBuf, y: hcMixedBuf,
                rows: Self.wideDim, cols: Self.hcLowRank
            )
            try MetalOps.encodeHCReadMixFP16(
                context: context, commandBuffer: cb,
                normalized: normedWideBuf, mixed: hcMixedBuf, out: lmHeadXBuf,
                hiddenDim: Self.hiddenDim, streams: Self.hcStreams
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: cb,
                tiles: lmHeadBuf, x: lmHeadXBuf, y: lmHeadYBuf,
                rows: Self.vocabSize, cols: Self.hiddenDim
            )
            cb.commit()
            cb.waitUntilCompleted()
        }

        let yPtr = lmHeadYBuf.contents().bindMemory(to: Float.self, capacity: Self.vocabSize)
        var bestIdx = 0
        var bestVal = yPtr[0]
        for i in 1..<Self.vocabSize {
            if yPtr[i] > bestVal {
                bestVal = yPtr[i]
                bestIdx = i
            }
        }
        return (bestIdx, bestVal)
    }

    /// Executes all 12 layers assigned to this stage for one token in `streamIndex`.
    public func executeStage(
        streamIndex: Int,
        token: Int,
        position: Int,
        incomingResidual: [Float16],
        gatheredPLE: [Float16]?
    ) throws -> (residual: [Float16], nextToken: Int?) {
        var cur: [Float16]
        if stage == 0 {
            cur = try embed(token: token)
            if ProcessInfo.processInfo.environment["TTDD_PP_DEBUG"] == "1" && position == 0 {
                fputs("[EMBED tok=\(token)] res0=\(cur[0]) res1=\(cur[1]) res2=\(cur[2]) res3=\(cur[3])\n", stderr)
            }
        } else {
            cur = incomingResidual
        }
        for layer in layerRange {
            if layer == 1, let ple = gatheredPLE {
                cur = try applyPLE(streamIndex: streamIndex, residual: cur, gatheredPLE: ple)
                if ProcessInfo.processInfo.environment["TTDD_PP_DEBUG"] == "1" && position == 0 {
                    fputs("[PLE] ple0=\(ple[0]) ple1=\(ple[1]) res0=\(cur[0]) res1=\(cur[1]) res2=\(cur[2]) res3=\(cur[3])\n", stderr)
                }
            }
            cur = try executeLayer(streamIndex: streamIndex, layer: layer, position: position, residual: cur)
        }
        if stage == 0 {
            streams[streamIndex].previousTokens.append(token)
        }
        streams[streamIndex].position = position + 1
        if stage == 3 {
            let dec = try finalDecision(residual: cur)
            return (cur, dec.token)
        }
        return (cur, nil)
    }
}
