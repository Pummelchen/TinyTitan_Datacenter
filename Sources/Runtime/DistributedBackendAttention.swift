import Foundation
import Metal
import Core
import Package
import MetalBackend
import Transport

public protocol DistributedPLEAllGathering {
    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16]
}

extension BidirectionalRingTransport: DistributedPLEAllGathering {
    public func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        var output = [Float16](repeating: 0, count: local.count * 4)
        try local.withUnsafeBytes { source in
            try output.withUnsafeMutableBytes { destination in
                guard let sourceBase = source.baseAddress, let destinationBase = destination.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try allGather(
                    local: sourceBase, output: destinationBase,
                    chunkBytes: source.count, layer: 1
                )
            }
        }
        return output
    }
}

struct DistributedBackendCheckpoint {
    let layer: Int
    let kind: Qwen38Geometry.LayerKind?
    let position: Int
    let currentPosition: Int
    let first: [UInt8]?
    let second: [UInt8]?
    let qsaRows: [[UInt8]]
    let qsaRowStrides: [Int]
    let rawIndexKey: [UInt8]?
    let pooledIndexKey: [UInt8]?
    let pleHistory: [UInt8]?
}

/// The fused GDN `[q | k | v | z | a | b]` input projection. `a`/`b` are the
/// last two row blocks and are the only promoted members: when the converter
/// promoted them, `tiles` holds the q/k/v/z rows and the a/b rows come from
/// their own bf16 records.
internal struct GDNFusedInProjWeight {
    let tiles: MTLBuffer
    let aBF16: MTLBuffer?
    let bBF16: MTLBuffer?

    var abIsBF16: Bool { aBF16 != nil }
}

internal struct DecodeGDNHandles {
    let attnNorm: MTLBuffer
    let attnDown: MTLBuffer
    let attnUp: MTLBuffer
    let attnInject: MTLBuffer
    let attnInjectIsBF16: Bool
    let fusedInProj: GDNFusedInProjWeight
    let conv: MTLBuffer
    let aLog: MTLBuffer
    let dtBias: MTLBuffer
    let norm: MTLBuffer
    let outProj: MTLBuffer
}

/// The fused QSA `[q | k | v | index_q | index_k]` projection, split along the
/// storage-precision boundary. Both indexer rows are inline Q8 tiles for an
/// unpromoted package; when the converter promoted them, `tiles` holds the
/// q/k/v rows alone and the indexer rows come from their own bf16 records.
internal struct QSAFusedInProjWeight {
    let tiles: MTLBuffer
    /// Promoted bf16 `indexer.index_q_proj` / `indexer.index_k_proj` records.
    /// They are promoted together; a package that promotes only one is rejected
    /// by the assembler.
    let indexQBF16: MTLBuffer?
    let indexKBF16: MTLBuffer?

    var indexIsBF16: Bool { indexQBF16 != nil }
}

internal struct DecodeQSAHandles {
    let attnNorm: MTLBuffer
    let attnDown: MTLBuffer
    let attnUp: MTLBuffer
    let attnInject: MTLBuffer
    let attnInjectIsBF16: Bool
    let fusedInProj: QSAFusedInProjWeight
    let qNorm: MTLBuffer
    let kNorm: MTLBuffer
    let iqNorm: MTLBuffer
    let ikNorm: MTLBuffer
    let oProj: MTLBuffer
}

/// The fused PLE `[key | value]` projection, split along the storage-precision
/// boundary. Both rows are inline Q8 tiles for an unpromoted package; when the
/// converter promoted `key_proj`, the key rows live in their own bf16 record and
/// `tiles` holds the value rows alone.
internal struct PLEFusedProjWeight {
    let tiles: MTLBuffer
    /// Promoted bf16 `ple.key_proj` record; nil means the key rows are the first
    /// `keyRows` rows of `tiles`.
    let keyBF16: MTLBuffer?

    var keyIsBF16: Bool { keyBF16 != nil }
}

internal struct DecodePLEHandles {
    let l0Inject: MTLBuffer
    let l0InjectIsBF16: Bool
    let fusedProj: PLEFusedProjWeight
    let normKey: MTLBuffer
    let normQuery: MTLBuffer
    let normConv: MTLBuffer
    let conv: MTLBuffer
}

internal struct PrefillBatchAttentionScratch {
    let gdnBatchQBuf: MTLBuffer
    let gdnBatchKBuf: MTLBuffer
    let gdnBatchVBuf: MTLBuffer
    let gdnBatchZBuf: MTLBuffer
    let gdnBatchABuf: MTLBuffer
    let gdnBatchBBuf: MTLBuffer
    let gdnBatchGatedBuf: MTLBuffer

    init(context: MetalContext, configuration: DistributedBackendConfiguration) throws {
        let maxB = DistributedBackend.maxBatchTokens
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        self.gdnBatchQBuf = try context.makeSharedBuffer(byteCount: maxB * localQ * 4, allowHeap: false)
        self.gdnBatchKBuf = try context.makeSharedBuffer(byteCount: maxB * localQ * 4, allowHeap: false)
        self.gdnBatchVBuf = try context.makeSharedBuffer(byteCount: maxB * localV * 4, allowHeap: false)
        self.gdnBatchZBuf = try context.makeSharedBuffer(byteCount: maxB * localV * 4, allowHeap: false)
        self.gdnBatchABuf = try context.makeSharedBuffer(byteCount: maxB * configuration.gdnLocalValueHeads * 4, allowHeap: false)
        self.gdnBatchBBuf = try context.makeSharedBuffer(byteCount: maxB * configuration.gdnLocalValueHeads * 4, allowHeap: false)
        self.gdnBatchGatedBuf = try context.makeSharedBuffer(byteCount: maxB * localV * 4, allowHeap: false)
    }
}

final class DistributedBackendAdditionalState {
    var gdnPositions: [Int]
    var qsaPositions: [Int]
    var lastQSAObservation: DistributedQSAObservation?
    var lastPLEObservation: DistributedPLEObservation?
    var qsaKScales: [MTLBuffer]
    var qsaKBiases: [MTLBuffer]
    var qsaVScales: [MTLBuffer]
    var qsaVBiases: [MTLBuffer]
    let qsaRawIndexKeys: [MTLBuffer]
    var qsaPooledIndexKeys: [MTLBuffer]
    var allocatedSeqLen: Int
    let pleState: PLEConvolutionState
    let gdnInBuf: MTLBuffer
    let gdnQKVBuf: MTLBuffer
    let gdnConvOutBuf: MTLBuffer
    let gdnZBuf: MTLBuffer
    let gdnABuf: MTLBuffer
    let gdnBBuf: MTLBuffer
    let gdnDecayBuf: MTLBuffer
    let gdnBetaBuf: MTLBuffer
    let gdnYBuf: MTLBuffer
    let gdnGatedBuf: MTLBuffer
    let gdnOutBuf: MTLBuffer
    var prefillBatchScratch: PrefillBatchAttentionScratch?
    let qsaQBuf: MTLBuffer
    let qsaKBuf: MTLBuffer
    let qsaVBuf: MTLBuffer
    let qsaIQBuf: MTLBuffer
    let qsaIKBuf: MTLBuffer
    let qsaQIdxFP16Buf: MTLBuffer
    let qsaAttentionBuf: MTLBuffer
    let qsaOutBuf: MTLBuffer
    let qsaKeepAllOnesBuf: MTLBuffer
    let gdnFusedInProjOutBuf: MTLBuffer
    let qsaFusedInProjOutBuf: MTLBuffer
    let pleInBuf: MTLBuffer
    let pleOutBuf: MTLBuffer
    let attnReducedRingBuf: MTLBuffer
    var attnReducedRingCursor: Int = 0
    static let attnReducedRingSlots = 256
    var gdnFusedInProjWeights: [Int: GDNFusedInProjWeight] = [:]
    var qsaFusedInProjWeights: [Int: QSAFusedInProjWeight] = [:]
    var pleFusedProjWeight: PLEFusedProjWeight?
    var pleCachedFloats: [String: [Float]] = [:]
    var gdnConvWeights: [Int: MTLBuffer] = [:]
    var gdnALogBuffers: [Int: MTLBuffer] = [:]
    var gdnDTBiasBuffers: [Int: MTLBuffer] = [:]
    var decodeGDNHandles: [DecodeGDNHandles?] = Array(repeating: nil, count: 48)
    var decodeQSAHandles: [DecodeQSAHandles?] = Array(repeating: nil, count: 48)
    var decodePLEHandles: DecodePLEHandles?
    var pendingFusedPLEAndGDN1CB: MTLCommandBuffer?
    var pendingFusedPLEStateAdvanced: Bool = false
    var pendingDecodeMegaChunk1: PreCommittedDecodeMegaChunk?
    var pendingPreCommittedLayer1: PreCommittedLayerAttnRouterCB?
    var attnInjectPrecomputedLayer: Int = -1
    var mlpInjectPrecomputedLayer: Int = -1
    let qsaScoresScratch: MTLBuffer
    let qsaKeepScratch: MTLBuffer
    let plePrefetchScratch: UnsafeMutableRawPointer
    let pleDecodeScratch: UnsafeMutablePointer<Float>
    private let pleDecodeScratchCount: Int
    var plePrefetchHandle: NVMeAsyncReadHandle?
    var plePrefetchToken: Int = -1
    var plePrefetchPrevCount: Int = -1
    var plePrefetchRows: [Int] = []
    private let maxSeqLen: Int
    private let qsaKVHeads: Int
    private let qsaHeadDim: Int
    private let indexerHeadDim: Int
    private let indexerBlockRatio: Int

    init(context: MetalContext, configuration: DistributedBackendConfiguration) throws {
        gdnPositions = [Int](repeating: 0, count: 48)
        qsaPositions = [Int](repeating: 0, count: 48)
        maxSeqLen = configuration.maxSeqLen
        qsaKVHeads = configuration.qsaLocalKVHeads
        qsaHeadDim = configuration.qsaHeadDim
        indexerHeadDim = configuration.indexerHeadDim
        indexerBlockRatio = configuration.indexerCompressRatio
        let initialSeq = min(configuration.maxSeqLen, 1024)
        allocatedSeqLen = initialSeq
        let groups = (configuration.qsaHeadDim + 63) / 64
        let affineBytes = initialSeq * configuration.qsaLocalKVHeads * groups * 2
        qsaKScales = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaKBiases = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaVScales = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaVBiases = try (0..<12).map { _ in try context.makeSharedBuffer(byteCount: affineBytes) }
        qsaRawIndexKeys = try (0..<12).map { _ in
            try context.makeSharedBuffer(byteCount: configuration.indexerCompressRatio * configuration.indexerHeadDim * 2)
        }
        qsaPooledIndexKeys = try (0..<12).map { _ in
            try context.makeSharedBuffer(
                byteCount: max(1, initialSeq / configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2
            )
        }
        pleState = try PLEConvolutionState(
            context: context, channels: configuration.hcStreams * configuration.hiddenDim
        )
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let qkvCount = localQ * 2 + localV
        gdnInBuf = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        gdnQKVBuf = try context.makeSharedBuffer(byteCount: qkvCount * 4)
        gdnConvOutBuf = try context.makeSharedBuffer(byteCount: qkvCount * 4)
        gdnZBuf = try context.makeSharedBuffer(byteCount: localV * 4)
        gdnABuf = try context.makeSharedBuffer(byteCount: configuration.gdnLocalValueHeads * 4)
        gdnBBuf = try context.makeSharedBuffer(byteCount: configuration.gdnLocalValueHeads * 4)
        gdnDecayBuf = try context.makeSharedBuffer(byteCount: configuration.gdnLocalValueHeads * 4)
        gdnBetaBuf = try context.makeSharedBuffer(byteCount: configuration.gdnLocalValueHeads * 4)
        gdnYBuf = try context.makeSharedBuffer(byteCount: localV * 4)
        gdnGatedBuf = try context.makeSharedBuffer(byteCount: localV * 4)
        gdnOutBuf = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        prefillBatchScratch = nil
        let qsaLocalQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let qsaLocalKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let qsaIQRows = configuration.indexerHeads * configuration.indexerHeadDim
        let qsaIKRows = configuration.indexerHeadDim
        qsaQBuf = try context.makeSharedBuffer(byteCount: qsaLocalQ * 4)
        qsaKBuf = try context.makeSharedBuffer(byteCount: qsaLocalKV * 4)
        qsaVBuf = try context.makeSharedBuffer(byteCount: qsaLocalKV * 4)
        qsaIQBuf = try context.makeSharedBuffer(byteCount: qsaIQRows * 4)
        qsaIKBuf = try context.makeSharedBuffer(byteCount: qsaIKRows * 4)
        qsaQIdxFP16Buf = try context.makeSharedBuffer(byteCount: qsaIQRows * 2)
        qsaAttentionBuf = try context.makeSharedBuffer(byteCount: configuration.qsaLocalQHeads * configuration.qsaHeadDim * 4)
        qsaOutBuf = try context.makeSharedBuffer(byteCount: configuration.hiddenDim * 4)
        qsaKeepAllOnesBuf = try context.makeSharedBuffer(byteCount: max(1, configuration.indexerBudget))
        memset(qsaKeepAllOnesBuf.contents(), 1, max(1, configuration.indexerBudget))
        let initialScratchLen = min(configuration.maxSeqLen, 4096)
        qsaScoresScratch = try context.makeSharedBuffer(
            byteCount: max(16, (initialScratchLen / max(1, configuration.indexerCompressRatio) + 4) * 4)
        )
        qsaKeepScratch = try context.makeSharedBuffer(byteCount: max(16, initialScratchLen))
        plePrefetchScratch = UnsafeMutableRawPointer.allocate(
            byteCount: max(64, 4 * configuration.pleHeadDim * 2), alignment: 64
        )
        let wideCount = max(16, configuration.hcStreams * configuration.hiddenDim)
        pleDecodeScratchCount = 3 * wideCount
        pleDecodeScratch = UnsafeMutablePointer<Float>.allocate(capacity: pleDecodeScratchCount)
        let gdnFusedRows = localQ * 2 + localV * 2 + configuration.gdnLocalValueHeads * 2
        gdnFusedInProjOutBuf = try context.makeSharedBuffer(byteCount: gdnFusedRows * 4)
        let qsaFusedRows = qsaLocalQ + qsaLocalKV * 2 + qsaIQRows + qsaIKRows
        qsaFusedInProjOutBuf = try context.makeSharedBuffer(byteCount: qsaFusedRows * 4)
        let pleEmbDim = configuration.pleHeads * configuration.pleHeadDim
        let pleOutRows = configuration.hcStreams * configuration.hiddenDim + configuration.hiddenDim
        pleInBuf = try context.makeSharedBuffer(byteCount: pleEmbDim * 4)
        pleOutBuf = try context.makeSharedBuffer(byteCount: pleOutRows * 4)
        attnReducedRingBuf = try context.makeSharedBuffer(
            byteCount: Self.attnReducedRingSlots * configuration.hiddenDim * 4,
            allowHeap: false
        )
    }

    deinit {
        try? plePrefetchHandle?.wait()
        plePrefetchScratch.deallocate()
        pleDecodeScratch.deallocate()
    }

    func ensurePrefillBatchScratch(
        context: MetalContext, configuration: DistributedBackendConfiguration
    ) throws -> PrefillBatchAttentionScratch {
        if let existing = prefillBatchScratch { return existing }
        let created = try PrefillBatchAttentionScratch(context: context, configuration: configuration)
        prefillBatchScratch = created
        return created
    }

    /// Single-thread confinement contract: must be called exclusively from the owning rank decode/prefill thread.
    func ensureSeqCapacity(_ requiredPositions: Int, context: MetalContext) throws {
        guard requiredPositions <= maxSeqLen else {
            throw SessionStateError.sequenceCapacityExceeded(
                required: requiredPositions, maximum: maxSeqLen)
        }
        guard requiredPositions > allocatedSeqLen else { return }
        var newLen = max(allocatedSeqLen, 1024)
        while newLen < requiredPositions && newLen < maxSeqLen {
            newLen = min(maxSeqLen, newLen * 2)
        }
        newLen = min(maxSeqLen, max(newLen, requiredPositions))
        let groups = (qsaHeadDim + 63) / 64
        let newAffineBytes = newLen * qsaKVHeads * groups * 2
        let newPooledBytes = max(1, (newLen + indexerBlockRatio - 1) / indexerBlockRatio) * indexerHeadDim * 2
        var retired: [MTLBuffer] = []
        retired.reserveCapacity(12 * 5)
        func grow(_ arr: inout [MTLBuffer], newBytes: Int) throws {
            for i in 0..<arr.count {
                let old = arr[i]
                let fresh = try context.makeSharedBuffer(byteCount: newBytes, allowHeap: false)
                memcpy(fresh.contents(), old.contents(), min(old.length, newBytes))
                if newBytes > old.length {
                    memset(fresh.contents().advanced(by: old.length), 0, newBytes - old.length)
                }
                arr[i] = fresh
                retired.append(old)
            }
        }
        try grow(&qsaKScales, newBytes: newAffineBytes)
        try grow(&qsaKBiases, newBytes: newAffineBytes)
        try grow(&qsaVScales, newBytes: newAffineBytes)
        try grow(&qsaVBiases, newBytes: newAffineBytes)
        try grow(&qsaPooledIndexKeys, newBytes: newPooledBytes)
        context.removeFromResidencySet(retired)
        allocatedSeqLen = newLen
        context.commitResidencySet()
    }

    func checkpoint(
        layer: Int, kind: Qwen38Geometry.LayerKind, state: SessionState
    ) -> DistributedBackendCheckpoint {
        let position = kind == .gdn ? gdnPositions[layer] : qsaPositions[layer]
        var first: [UInt8]?
        var second: [UInt8]?
        var rows: [[UInt8]] = []
        var qsaRowStrides: [Int] = []
        var raw: [UInt8]?
        var pooled: [UInt8]?
        if kind == .gdn {
            let index = Self.gdnIndex(layer)
            first = bytes(state.gdnRecurrentStates[index])
            second = bytes(state.gdnConvStates[index])
        } else {
            let index = Self.qsaIndex(layer)
            let kvCap = min(allocatedSeqLen, state.allocatedSeqLen)
            let cacheBuffers = [
                state.qsaKCache[index], state.qsaVCache[index],
                qsaKScales[index], qsaKBiases[index], qsaVScales[index], qsaVBiases[index]
            ]
            let rowStrides = [
                state.qsaKCache[index].length / max(1, state.allocatedSeqLen),
                state.qsaVCache[index].length / max(1, state.allocatedSeqLen),
                qsaKScales[index].length / max(1, allocatedSeqLen),
                qsaKBiases[index].length / max(1, allocatedSeqLen),
                qsaVScales[index].length / max(1, allocatedSeqLen),
                qsaVBiases[index].length / max(1, allocatedSeqLen)
            ]
            if position >= 0 && position < kvCap {
                rows = zip(cacheBuffers, rowStrides).map { buffer, rowBytes in
                    guard rowBytes > 0, (position + 1) * rowBytes <= buffer.length else { return [] }
                    return bytes(buffer, offset: position * rowBytes, count: rowBytes)
                }
            }
            let rawBytes = indexerHeadDim * 2
            if position >= 0 && position < maxSeqLen {
                let rawOffset = (position % indexerBlockRatio) * rawBytes
                if rawOffset >= 0, rawOffset + rawBytes <= qsaRawIndexKeys[index].length {
                    raw = bytes(qsaRawIndexKeys[index], offset: rawOffset, count: rawBytes)
                }
                let pooledOffset = (position / indexerBlockRatio) * rawBytes
                if pooledOffset >= 0, pooledOffset + rawBytes <= qsaPooledIndexKeys[index].length {
                    pooled = bytes(qsaPooledIndexKeys[index], offset: pooledOffset, count: rawBytes)
                }
            }
            qsaRowStrides = rowStrides
        }
        return DistributedBackendCheckpoint(
            layer: layer, kind: kind, position: position, currentPosition: state.currentPosition,
            first: first, second: second, qsaRows: rows, qsaRowStrides: qsaRowStrides, rawIndexKey: raw,
            pooledIndexKey: pooled, pleHistory: nil
        )
    }

    func checkpointPLE(state: SessionState) -> DistributedBackendCheckpoint {
        DistributedBackendCheckpoint(
            layer: 1, kind: nil, position: 0, currentPosition: state.currentPosition,
            first: nil, second: nil, qsaRows: [], qsaRowStrides: [], rawIndexKey: nil, pooledIndexKey: nil,
            pleHistory: bytes(pleState.history)
        )
    }

    func validateRestore(_ checkpoint: DistributedBackendCheckpoint, state: SessionState) throws {
        guard checkpoint.currentPosition >= 0, checkpoint.currentPosition <= maxSeqLen else {
            throw DistributedBackendError.invalidShape("checkpoint currentPosition out of bounds")
        }
        if let kind = checkpoint.kind {
            guard checkpoint.layer >= 0, checkpoint.layer < 48 else {
                throw DistributedBackendError.invalidShape("checkpoint layer out of bounds")
            }
            let expectedMask = (kind == .gdn) ? 2 : 1
            guard DistributedBackend.gdnLayerMask[checkpoint.layer] == expectedMask else {
                throw DistributedBackendError.invalidShape("checkpoint kind/layer mismatch")
            }
            guard checkpoint.position >= 0, checkpoint.position <= maxSeqLen else {
                throw DistributedBackendError.invalidShape("checkpoint position out of bounds")
            }
            if kind == .gdn {
                let index = Self.gdnIndex(checkpoint.layer)
                guard index >= 0, index < state.gdnRecurrentStates.count,
                    let first = checkpoint.first, first.count == state.gdnRecurrentStates[index].length,
                    let second = checkpoint.second, second.count == state.gdnConvStates[index].length
                else {
                    throw DistributedBackendError.invalidShape("GDN checkpoint geometry mismatch")
                }
            } else {
                let index = Self.qsaIndex(checkpoint.layer)
                guard index >= 0, index < state.qsaKCache.count else {
                    throw DistributedBackendError.invalidShape("QSA checkpoint index out of bounds")
                }
                let buffers = [
                    state.qsaKCache[index], state.qsaVCache[index],
                    qsaKScales[index], qsaKBiases[index], qsaVScales[index], qsaVBiases[index]
                ]
                let expectedStrides = [
                    state.qsaKCache[index].length / max(1, state.allocatedSeqLen),
                    state.qsaVCache[index].length / max(1, state.allocatedSeqLen),
                    qsaKScales[index].length / max(1, allocatedSeqLen),
                    qsaKBiases[index].length / max(1, allocatedSeqLen),
                    qsaVScales[index].length / max(1, allocatedSeqLen),
                    qsaVBiases[index].length / max(1, allocatedSeqLen)
                ]
                guard checkpoint.qsaRowStrides == expectedStrides else {
                    throw DistributedBackendError.invalidShape("QSA checkpoint row stride mismatch")
                }
                let kvCap = min(allocatedSeqLen, state.allocatedSeqLen)
                if checkpoint.position < kvCap {
                    guard checkpoint.qsaRows.count == buffers.count else {
                        throw DistributedBackendError.invalidShape("QSA checkpoint missing rows at active cursor")
                    }
                    for ((buffer, row), rowBytes) in zip(zip(buffers, checkpoint.qsaRows), expectedStrides) {
                        guard row.count == rowBytes,
                            let endOffset = (checkpoint.position + 1).multipliedFullWidth(by: rowBytes).high == 0
                                ? Optional((checkpoint.position + 1) * rowBytes) : nil,
                            endOffset <= buffer.length
                        else {
                            throw DistributedBackendError.invalidShape("QSA checkpoint row geometry/offset out of bounds")
                        }
                    }
                    let rawBytes = indexerHeadDim * 2
                    let rawOffset = (checkpoint.position % indexerBlockRatio) * rawBytes
                    if let raw = checkpoint.rawIndexKey {
                        guard raw.count == rawBytes, rawOffset >= 0, rawOffset + rawBytes <= qsaRawIndexKeys[index].length else {
                            throw DistributedBackendError.invalidShape("QSA raw indexer key checkpoint mismatch")
                        }
                    }
                    let pooledOffset = (checkpoint.position / indexerBlockRatio) * rawBytes
                    if let pooled = checkpoint.pooledIndexKey {
                        guard pooled.count == rawBytes, pooledOffset >= 0, pooledOffset + rawBytes <= qsaPooledIndexKeys[index].length else {
                            throw DistributedBackendError.invalidShape("QSA pooled indexer key checkpoint mismatch")
                        }
                    }
                } else if !checkpoint.qsaRows.isEmpty {
                    throw DistributedBackendError.invalidShape("QSA checkpoint position exceeds allocated capacity")
                }
            }
        }
        if let history = checkpoint.pleHistory {
            guard history.count == pleState.history.length else {
                throw DistributedBackendError.invalidShape("PLE checkpoint history length mismatch")
            }
        }
    }

    func restoreValidated(_ checkpoint: DistributedBackendCheckpoint, state: SessionState) throws {
        try validateRestore(checkpoint, state: state)
        state.currentPosition = checkpoint.currentPosition
        if let kind = checkpoint.kind {
            if kind == .gdn {
                gdnPositions[checkpoint.layer] = checkpoint.position
                let index = Self.gdnIndex(checkpoint.layer)
                try restoreChecked(checkpoint.first, to: state.gdnRecurrentStates[index])
                try restoreChecked(checkpoint.second, to: state.gdnConvStates[index])
            } else {
                qsaPositions[checkpoint.layer] = checkpoint.position
                let index = Self.qsaIndex(checkpoint.layer)
                let buffers = [
                    state.qsaKCache[index], state.qsaVCache[index],
                    qsaKScales[index], qsaKBiases[index], qsaVScales[index], qsaVBiases[index]
                ]
                for ((buffer, row), rowBytes) in zip(zip(buffers, checkpoint.qsaRows), checkpoint.qsaRowStrides) {
                    try restoreChecked(row, to: buffer, offset: checkpoint.position * rowBytes)
                }
                if let raw = checkpoint.rawIndexKey {
                    try restoreChecked(
                        raw, to: qsaRawIndexKeys[index],
                        offset: (checkpoint.position % indexerBlockRatio) * indexerHeadDim * 2
                    )
                }
                if let pooled = checkpoint.pooledIndexKey {
                    try restoreChecked(
                        pooled, to: qsaPooledIndexKeys[index],
                        offset: (checkpoint.position / indexerBlockRatio) * indexerHeadDim * 2
                    )
                }
            }
        }
        if let history = checkpoint.pleHistory {
            pleState.reset()
            try restoreChecked(history, to: pleState.history)
        }
    }

    func restore(_ checkpoint: DistributedBackendCheckpoint, state: SessionState) {
        // Fail closed on malformed/mismatched checkpoint geometry: never perform unchecked OOB copies
        // or silently drop corrupt QSA rows while mutating cursors.
        try? restoreValidated(checkpoint, state: state)
    }

    static func gdnIndex(_ layer: Int) -> Int {
        let mask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }
        return mask.prefix(layer).filter { $0 == 2 }.count
    }

    static func qsaIndex(_ layer: Int) -> Int {
        let mask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }
        return mask.prefix(layer).filter { $0 == 1 }.count
    }

    private func bytes(_ buffer: MTLBuffer, offset: Int = 0, count: Int? = nil) -> [UInt8] {
        let count = count ?? buffer.length
        guard offset >= 0, count >= 0, offset <= buffer.length, count <= buffer.length - offset else {
            return []
        }
        let pointer = buffer.contents().advanced(by: offset).assumingMemoryBound(to: UInt8.self)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private func restoreChecked(_ data: [UInt8]?, to buffer: MTLBuffer, offset: Int = 0) throws {
        guard let data else { return }
        guard offset >= 0, offset <= buffer.length, data.count <= buffer.length - offset else {
            throw DistributedBackendError.invalidShape("checkpoint buffer restore out of bounds")
        }
        data.withUnsafeBytes { raw in
            UnsafeMutableRawBufferPointer(start: buffer.contents().advanced(by: offset), count: data.count)
                .copyMemory(from: raw)
        }
    }
}

extension DistributedBackend: DistributedQSAObserving {
    public var lastQSAObservation: DistributedQSAObservation? {
        additionalState.lastQSAObservation
    }

    public var lastPLEObservation: DistributedPLEObservation? {
        additionalState.lastPLEObservation
    }

    public func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        guard layer >= 0, layer < 48, Self.gdnLayerMask[layer] == 2 else {
            throw DistributedBackendError.unsupported("GDN layer \(layer)")
        }
        guard additionalState.gdnPositions[layer] == position else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let checkpoint = additionalState.checkpoint(layer: layer, kind: .gdn, state: state)
        do {
            let output = try performGDN(layer: layer, position: position, input: input)
            additionalState.gdnPositions[layer] += 1
            state.currentPosition = position + 1
            return output
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    public func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        guard layer >= 0, layer < 48, Self.gdnLayerMask[layer] == 1 else {
            throw DistributedBackendError.unsupported("QSA layer \(layer)")
        }
        guard position >= 0, position < configuration.maxSeqLen else {
            throw DistributedBackendError.invalidPosition(layer: layer, expected: 0, actual: position)
        }
        guard additionalState.qsaPositions[layer] == position else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let checkpoint = additionalState.checkpoint(layer: layer, kind: .qsa, state: state)
        do {
            let execution = try performQSA(layer: layer, position: position, input: input)
            additionalState.lastQSAObservation = execution.observation
            additionalState.qsaPositions[layer] += 1
            state.currentPosition = position + 1
            return execution.output
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    func position(layer: Int, kind: Qwen38Geometry.LayerKind) -> Int {
        kind == .gdn ? additionalState.gdnPositions[layer] : additionalState.qsaPositions[layer]
    }

    public func executePLE(
        token: Int, previousTokens: [Int], residual: [Float16],
        transport: any DistributedPLEAllGathering
    ) throws -> [Float16] {
        let wide = configuration.hiddenDim * configuration.hcStreams
        guard residual.count == wide, configuration.pleHeads == 16 else {
            throw DistributedBackendError.invalidShape("PLE")
        }
        let checkpoint = additionalState.checkpointPLE(state: state)
        do {
            let rows = try pleRows(token: token, previousTokens: previousTokens)
            let localHeads = try PLEAssignment.heads(for: rank)
            var local = [Float16]()
            for head in localHeads {
                local.append(contentsOf: try readPLERow(rows[Int(head)]))
            }
            let gathered = try measure(.network, operation: "ple.all_gather") {
                try transport.allGatherPLEFP16(local)
            }
            guard gathered.count == configuration.pleHeads * configuration.pleHeadDim else {
                throw DistributedBackendError.invalidShape("PLE all-gather")
            }
            let prefix = "model.language_model.layers.1.ple"
            let embeddingDim = configuration.pleHeads * configuration.pleHeadDim
            let fusedPLEWeight = try ensurePLEFusedProjWeight()
            let normKey = try bf16Buffer(named: prefix + ".norm_key", shape: [UInt64(wide)], label: "norm_key")
            let normQuery = try bf16Buffer(named: prefix + ".norm_query", shape: [UInt64(wide)], label: "norm_query")
            let normConv = try bf16Buffer(named: prefix + ".norm_conv", shape: [UInt64(wide)], label: "norm_conv")
            let conv: MTLBuffer
            if let c3d = try? bf16Buffer(named: prefix + ".conv1d", shape: [UInt64(wide), 1, 4], label: "conv1d") {
                conv = c3d
            } else {
                conv = try bf16Buffer(named: prefix + ".conv1d", shape: [UInt64(wide), 4], label: "conv1d")
            }
            let inPtr = additionalState.pleInBuf.contents().bindMemory(to: Float.self, capacity: embeddingDim)
            for i in 0..<embeddingDim { inPtr[i] = Float(gathered[i]) }
            let outRows = wide + configuration.hiddenDim
            try gpu("ple.fused_kv") { command in
                guard let enc = context.makeDecodeComputeEncoder(command) else {
                    throw MetalBackendError.encoderCreationFailed
                }
                dispatchPLEKeyValueGEMV(
                    weights: fusedPLEWeight, encoder: enc,
                    x: additionalState.pleInBuf, y: additionalState.pleOutBuf,
                    wide: wide, dim: configuration.hiddenDim, embeddingDim: embeddingDim
                )
                MetalOps.dispatchRoundFP16Inplace(
                    context: context, encoder: enc,
                    buffer: additionalState.pleOutBuf, count: outRows
                )
                enc.endEncoding()
            }
            let kvPtr = additionalState.pleOutBuf.contents().bindMemory(to: Float.self, capacity: outRows)
            let key = Array(UnsafeBufferPointer(start: kvPtr, count: wide))
            let value = Array(UnsafeBufferPointer(start: kvPtr.advanced(by: wide), count: configuration.hiddenDim))
            let result = try fixedFP16PLE(
                residual: residual, key: key, value: value,
                normKey: bf16Values(normKey), normQuery: bf16Values(normQuery),
                normConv: bf16Values(normConv), convolutionWeight: bf16Values(conv)
            )
            additionalState.pleState.append(result.normalized)
            try copy(result.residual.map(Float.init), to: state.wideResidual)
            additionalState.lastPLEObservation = DistributedPLEObservation(rowIDs: rows)
            return result.residual
        } catch {
            additionalState.restore(checkpoint, state: state)
            throw error
        }
    }

    private func bf16Values(_ buffer: MTLBuffer) -> [Float] {
        let count = buffer.length / 2
        let pointer = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
        return (0..<count).map { BF16.toFloat(pointer[$0]) }
    }

    private func cachedPLEBF16Floats(named name: String, buffer: MTLBuffer) -> [Float] {
        if let cached = additionalState.pleCachedFloats[name] { return cached }
        let vals = bf16Values(buffer)
        additionalState.pleCachedFloats[name] = vals
        return vals
    }

    func ensurePLEFusedProjWeight() throws -> PLEFusedProjWeight {
        if let cached = additionalState.pleFusedProjWeight { return cached }
        let wide = configuration.hiddenDim * configuration.hcStreams
        let dim = configuration.hiddenDim
        let embeddingDim = configuration.pleHeads * configuration.pleHeadDim
        let rowStride = (embeddingDim / 64) * 68
        let prefix = "model.language_model.layers.1.ple"
        let keyIsBF16 = isBF16Weight(
            named: prefix + ".key_proj.weight", logicalRange: nil, logicalDimension: 0
        )
        let q8Rows = (keyIsBF16 ? 0 : wide) + dim
        let buf = try context.makeImmutableWeightBuffer(byteCount: q8Rows * rowStride)
        let dst = buf.contents()
        var dstOff = 0
        if !keyIsBF16 {
            try readQ8SliceIntoBuffer(
                named: prefix + ".key_proj.weight",
                shape: [UInt64(wide), UInt64(embeddingDim)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: wide * rowStride,
                destination: dst
            )
            dstOff += wide * rowStride
        }
        try readQ8SliceIntoBuffer(
            named: prefix + ".value_proj.weight",
            shape: [UInt64(dim), UInt64(embeddingDim)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: dim * rowStride,
            destination: dst.advanced(by: dstOff)
        )
        let keyBF16 =
            keyIsBF16
            ? try bf16SliceBuffer(
                named: prefix + ".key_proj.weight",
                shape: [UInt64(wide), UInt64(embeddingDim)],
                logicalRange: nil, logicalDimension: 0, label: "ple.key_proj"
            )
            : nil
        let built = PLEFusedProjWeight(tiles: buf, keyBF16: keyBF16)
        additionalState.pleFusedProjWeight = built
        return built
    }

    /// Starts reading the 4 local `ngram_table` rows asynchronously at token start so the SSD reads
    /// complete completely behind `embedding_broadcast` + Layer 0 (~2.4 ms).
    public func startAsyncPLERowPrefetch(token: Int, previousTokens: [Int]) {
        try? additionalState.plePrefetchHandle?.wait()
        additionalState.plePrefetchHandle = nil
        additionalState.plePrefetchToken = -1
        guard let rows = try? pleRows(token: token, previousTokens: previousTokens),
            let localHeads = try? PLEAssignment.heads(for: rank),
            localHeads.count == 4
        else { return }
        let rowBytes = configuration.pleHeadDim * 2
        let ngramPlacements = manifestPlacements(named: "ngram_table")
        var grouped: [ObjectIdentifier: (NVMeSliceReader, [SliceReadRequest])] = [:]
        for (idx, head) in localHeads.enumerated() {
            let row = rows[Int(head)]
            guard
                let p = ngramPlacements.first(where: { pl in
                    guard let r = pl.logicalRange else { return false }
                    return row >= 0 && UInt64(row) >= r.offset && UInt64(row) < r.end
                }),
                let range = p.logicalRange,
                let url = resolvedPayloads[p.payloadPath],
                let rdr = try? reader(path: p.payloadPath, url: url)
            else { return }
            let fileOff = p.payloadRange.offset + (UInt64(row) - range.offset) * UInt64(rowBytes)
            let dest = additionalState.plePrefetchScratch.advanced(by: idx * rowBytes)
            let req = SliceReadRequest(fileOffset: fileOff, byteCount: rowBytes, destination: dest)
            let id = ObjectIdentifier(rdr)
            if var entry = grouped[id] {
                entry.1.append(req)
                grouped[id] = entry
            } else {
                grouped[id] = (rdr, [req])
            }
        }
        let handle = NVMeAsyncReadHandle()
        additionalState.plePrefetchHandle = handle
        additionalState.plePrefetchToken = token
        additionalState.plePrefetchPrevCount = previousTokens.count
        additionalState.plePrefetchRows = rows
        for (_, (rdr, reqs)) in grouped {
            rdr.beginReadBatchAsync(reqs, into: handle)
        }
    }

    func ensureDecodePLEHandles() throws -> DecodePLEHandles {
        if let cached = additionalState.decodePLEHandles { return cached }
        let wide = configuration.hiddenDim * configuration.hcStreams
        let streams = configuration.hcStreams
        let l0Pref = try hcPrefix(layer: 0, phase: .mlp)
        let l0InjectRecord = try denseWeightBuffer(
            named: l0Pref + ".block_inject_weight.weight",
            shape: [UInt64(streams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: streams * (wide / 64) * 68, label: "attn l0 inject"
        )
        let prefix = "model.language_model.layers.1.ple"
        let fusedPLEWeight = try ensurePLEFusedProjWeight()
        let normKeyBuf = try bf16Buffer(named: prefix + ".norm_key", shape: [UInt64(wide)], label: "norm_key")
        let normQueryBuf = try bf16Buffer(named: prefix + ".norm_query", shape: [UInt64(wide)], label: "norm_query")
        let normConvBuf = try bf16Buffer(named: prefix + ".norm_conv", shape: [UInt64(wide)], label: "norm_conv")
        let convBuf: MTLBuffer
        if let c3d = try? bf16Buffer(named: prefix + ".conv1d", shape: [UInt64(wide), 1, 4], label: "conv1d") {
            convBuf = c3d
        } else {
            convBuf = try bf16Buffer(named: prefix + ".conv1d", shape: [UInt64(wide), 4], label: "conv1d")
        }
        let built = DecodePLEHandles(
            l0Inject: l0InjectRecord.buffer, l0InjectIsBF16: l0InjectRecord.isBF16,
            fusedProj: fusedPLEWeight,
            normKey: normKeyBuf, normQuery: normQueryBuf, normConv: normConvBuf, conv: convBuf
        )
        additionalState.decodePLEHandles = built
        return built
    }

    public func consumePendingFusedPLEAndGDN1CB() -> MTLCommandBuffer? {
        let cb = additionalState.pendingFusedPLEAndGDN1CB
        additionalState.pendingFusedPLEAndGDN1CB = nil
        additionalState.pendingFusedPLEStateAdvanced = false
        return cb
    }

    public func consumePendingDecodeMegaChunk1() -> PreCommittedDecodeMegaChunk? {
        let chunk = additionalState.pendingDecodeMegaChunk1
        additionalState.pendingDecodeMegaChunk1 = nil
        return chunk
    }

    public func consumePendingPreCommittedLayer1() -> PreCommittedLayerAttnRouterCB? {
        let pre = additionalState.pendingPreCommittedLayer1
        additionalState.pendingPreCommittedLayer1 = nil
        return pre
    }

    public func executePLEFromGPUDecode(
        token: Int,
        previousTokens: [Int],
        layer0MOEBuf: MTLBuffer,
        transport: any DistributedPLEAllGathering
    ) throws {
        guard configuration.pleHeads == 16 else {
            throw DistributedBackendError.invalidShape("PLE")
        }
        let wide = configuration.hiddenDim * configuration.hcStreams
        let dim = configuration.hiddenDim
        let streams = configuration.hcStreams
        let embeddingDim = configuration.pleHeads * configuration.pleHeadDim
        let rows: [Int]
        var local = [Float16]()
        let localHeads = try PLEAssignment.heads(for: rank)
        local.reserveCapacity(localHeads.count * configuration.pleHeadDim)
        if additionalState.plePrefetchToken == token,
            additionalState.plePrefetchPrevCount == previousTokens.count,
            let handle = additionalState.plePrefetchHandle,
            (try? handle.wait()) != nil
        {
            rows = additionalState.plePrefetchRows
            additionalState.plePrefetchHandle = nil
            additionalState.plePrefetchToken = -1
            let count = localHeads.count * configuration.pleHeadDim
            let u16Ptr = additionalState.plePrefetchScratch.assumingMemoryBound(to: UInt16.self)
            for i in 0..<count {
                local.append(Float16(bitPattern: UInt16(littleEndian: u16Ptr[i])))
            }
        } else {
            try? additionalState.plePrefetchHandle?.wait()
            additionalState.plePrefetchHandle = nil
            additionalState.plePrefetchToken = -1
            rows = try pleRows(token: token, previousTokens: previousTokens)
            for head in localHeads {
                local.append(contentsOf: try readPLERow(rows[Int(head)]))
            }
        }
        let gathered = try measure(.network, operation: "ple.all_gather") {
            try transport.allGatherPLEFP16(local)
        }
        guard gathered.count == embeddingDim else {
            throw DistributedBackendError.invalidShape("PLE all-gather")
        }
        let ph = try ensureDecodePLEHandles()
        let l0InjectWeight = ph.l0Inject
        let l0InjectIsBF16 = ph.l0InjectIsBF16
        let fusedPLEWeight = ph.fusedProj
        let normKeyBuf = ph.normKey
        let normQueryBuf = ph.normQuery
        let normConvBuf = ph.normConv
        let convBuf = ph.conv

        let inPtr = additionalState.pleInBuf.contents().bindMemory(to: Float.self, capacity: embeddingDim)
        for i in 0..<embeddingDim { inPtr[i] = Float(gathered[i]) }
        let outRows = wide + dim

        // Fast fused GPU path: fuses Layer-0 MLP write + PLE KV Q8 GEMV + PLE exact FP16 decode + Layer-1 GDN
        // into a single pre-encoded MTLCommandBuffer (0 extra CBs, 0 scalar CPU loops, 0 368 KB CPU memcpy)!
        if Self.fusePLEIntoGDN1Enabled && !enableTimingLedger && !Self.gpuProfilingEnabled && !enableExpertRollbackBackups {
            let cpPLE = CausalProfiler.shared
            let profPLE = cpPLE.enabled && cpPLE.currentDecodeToken != 0xFFFF_FFFF
            if profPLE { cpPLE.record(op: .gpuAttnEncode, flags: CausalEventFlags.start, layer: 1) }
            defer { if profPLE { cpPLE.record(op: .gpuAttnEncode, flags: CausalEventFlags.end, layer: 1) } }
            let gdn1Handles = try ensureDecodeGDNHandles(layer: 1)
            if let command = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                ?? context.commandQueue.makeCommandBuffer(),
                let enc = context.makeDecodeComputeEncoder(command)
            {
                let l0Logits: MTLBuffer
                if additionalState.mlpInjectPrecomputedLayer == 0 {
                    additionalState.mlpInjectPrecomputedLayer = -1
                    l0Logits = scratchMLPInjectLogits
                } else {
                    dispatchDenseGEMV(
                        isBF16: l0InjectIsBF16, encoder: enc,
                        weights: l0InjectWeight, x: state.normedWide, y: scratchHCLogits,
                        rows: streams, cols: wide
                    )
                    l0Logits = scratchHCLogits
                }
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: layer0MOEBuf,
                    logits: l0Logits, hiddenDim: dim, streams: streams
                )
                dispatchPLEKeyValueGEMV(
                    weights: fusedPLEWeight, encoder: enc,
                    x: additionalState.pleInBuf, y: additionalState.pleOutBuf,
                    wide: wide, dim: dim, embeddingDim: embeddingDim,
                    roundFP16AllRows: true, xIsExactFP16: true
                )
                MetalOps.dispatchPLEExactDecodeFP16(
                    context: context, encoder: enc,
                    wide: state.wideResidual, pleOut: additionalState.pleOutBuf,
                    normKeyBF16: normKeyBuf, normQueryBF16: normQueryBuf,
                    normConvBF16: normConvBuf, convWeightBF16: convBuf,
                    history: additionalState.pleState.history,
                    nextHistory: additionalState.pleState.nextHistory,
                    hiddenDim: dim, streams: streams
                )
                enc.endEncoding()
                try encodeGDNFastIntoCommandBuffer(command, layer: 1, handles: gdn1Handles, pendingMLPWriteBuf: nil)
                additionalState.pleState.advance()
                additionalState.lastPLEObservation = DistributedPLEObservation(rowIDs: rows)
                additionalState.pendingFusedPLEAndGDN1CB = command
                additionalState.pendingFusedPLEStateAdvanced = true
                return
            }
        }

        let normKey = cachedPLEBF16Floats(named: "norm_key", buffer: normKeyBuf)
        let normQuery = cachedPLEBF16Floats(named: "norm_query", buffer: normQueryBuf)
        let normConv = cachedPLEBF16Floats(named: "norm_conv", buffer: normConvBuf)
        let convWeight = cachedPLEBF16Floats(named: "conv1d", buffer: convBuf)
        additionalState.pendingDecodeMegaChunk1 = nil
        additionalState.pendingPreCommittedLayer1 = nil
        let curPos = additionalState.gdnPositions[1]
        let megaCfg = DistributedBackend.megaCBChunkSize
        let canPreCommitChunk1 =
            megaCfg >= 2
            && !CausalProfiler.shared.enabled
            && canUseDecodeMegaChunk(startLayer: 1, count: min(megaCfg, 47), position: curPos)
        let canPreCommitLayer1 =
            !canPreCommitChunk1
            && !CausalProfiler.shared.enabled
            && canPreCommitLayerAttnRouter(layer: 1, position: curPos)
        try gpu(
            "ple.fused_l0_kv",
            whileWaiting: canPreCommitChunk1
                ? { [self] in
                    additionalState.pendingDecodeMegaChunk1 = try makeAndCommitDecodeMegaChunk(
                        startLayer: 1, count: min(megaCfg, 47), position: curPos, firstPendingMLPWriteLayer: nil
                    )
                }
                : (canPreCommitLayer1
                    ? { [self] in
                        additionalState.pendingPreCommittedLayer1 = try makeAndCommitLayerAttnRouterCB(
                            layer: 1, position: curPos, pendingMLPWriteLayer: nil
                        )
                    } : nil)
        ) { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            let l0Logits: MTLBuffer
            if additionalState.mlpInjectPrecomputedLayer == 0 {
                additionalState.mlpInjectPrecomputedLayer = -1
                l0Logits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: l0InjectIsBF16, encoder: enc,
                    weights: l0InjectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: streams, cols: wide
                )
                l0Logits = scratchHCLogits
            }
            MetalOps.dispatchHCWriteInjectLogits(
                context: context, encoder: enc,
                wide: state.wideResidual, blockOut: layer0MOEBuf,
                logits: l0Logits, hiddenDim: dim, streams: streams
            )
            dispatchPLEKeyValueGEMV(
                weights: fusedPLEWeight, encoder: enc,
                x: additionalState.pleInBuf, y: additionalState.pleOutBuf,
                wide: wide, dim: dim, embeddingDim: embeddingDim,
                roundFP16AllRows: true, xIsExactFP16: true
            )
            enc.endEncoding()
        }

        // Zero-allocation in-place exact FP16-matching PLE update directly on wideResidual + pleState.
        let widePtr = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        let kvPtr = additionalState.pleOutBuf.contents().bindMemory(to: Float.self, capacity: outRows)
        let keyPtr = UnsafePointer(kvPtr)
        let valPtr = UnsafePointer(kvPtr).advanced(by: wide)
        let histPtr = additionalState.pleState.history.contents().bindMemory(to: Float.self, capacity: 9 * wide)
        let nextHistPtr = additionalState.pleState.nextHistory.contents().bindMemory(to: Float.self, capacity: 9 * wide)
        // Use dedicated preallocated CPU heap scratch (zero MTLBuffer dependency, zero per-token alloc!).
        let keyNormedPtr = additionalState.pleDecodeScratch
        let queryNormedPtr = additionalState.pleDecodeScratch.advanced(by: wide)
        let gatedPtr = additionalState.pleDecodeScratch.advanced(by: 2 * wide)

        try normKey.withUnsafeBufferPointer { nkBuf in
            try normQuery.withUnsafeBufferPointer { nqBuf in
                guard nkBuf.count == wide, nqBuf.count == wide,
                    let nk = nkBuf.baseAddress, let nq = nqBuf.baseAddress
                else { throw DistributedBackendError.invalidShape("PLE key/query norm") }
                for s in 0..<streams {
                    let base = s * dim
                    var sumK: Float = 0
                    var sumQ: Float = 0
                    for c in 0..<dim {
                        let kv = keyPtr[base + c]
                        let qv = Float(Float16(widePtr[base + c]))
                        sumK += kv * kv
                        sumQ += qv * qv
                    }
                    let scK = 1.0 / sqrt(sumK / Float(dim) + 1e-6)
                    let scQ = 1.0 / sqrt(sumQ / Float(dim) + 1e-6)
                    for c in 0..<dim {
                        let idx = base + c
                        keyNormedPtr[idx] = Float(Float16(keyPtr[idx] * scK * nk[idx]))
                        queryNormedPtr[idx] = Float(Float16(Float(Float16(widePtr[idx])) * scQ * nq[idx]))
                    }
                    var dot: Float = 0
                    for c in 0..<dim {
                        let idx = base + c
                        dot += keyNormedPtr[idx] * queryNormedPtr[idx]
                    }
                    let score = Float(Float16(dot / sqrt(Float(dim))))
                    let root = sqrt(max(abs(score), 1e-6))
                    let gate = Float(Float16(1.0 / (1.0 + exp(-(score < 0 ? -root : root)))))
                    for c in 0..<dim {
                        gatedPtr[base + c] = Float(Float16(valPtr[c] * gate))
                    }
                }
            }
        }
        // Shift rows 1..<9 -> 0..<8 in one C memcpy!
        memcpy(nextHistPtr, histPtr.advanced(by: wide), 8 * wide * MemoryLayout<Float>.stride)
        let lastHistRow = nextHistPtr.advanced(by: 8 * wide)
        try normConv.withUnsafeBufferPointer { ncBuf in
            try convWeight.withUnsafeBufferPointer { cwBuf in
                guard ncBuf.count == wide, cwBuf.count == wide * 4,
                    let nc = ncBuf.baseAddress, let cw = cwBuf.baseAddress
                else { throw DistributedBackendError.invalidShape("PLE convolution") }
                for s in 0..<streams {
                    let base = s * dim
                    var sumG: Float = 0
                    for c in 0..<dim {
                        let gv = gatedPtr[base + c]
                        sumG += gv * gv
                    }
                    let scG = 1.0 / sqrt(sumG / Float(dim) + 1e-6)
                    for c in 0..<dim {
                        let ch = base + c
                        let normVal = Float(Float16(gatedPtr[ch] * scG * nc[ch]))
                        lastHistRow[ch] = Float(Float16(normVal))
                        var v = cw[ch * 4] * Float(Float16(histPtr[ch]))
                        v += cw[ch * 4 + 1] * Float(Float16(histPtr[3 * wide + ch]))
                        v += cw[ch * 4 + 2] * Float(Float16(histPtr[6 * wide + ch]))
                        v += cw[ch * 4 + 3] * normVal
                        let activated = Float16(v / (1.0 + exp(-v)))
                        let first = Float16(Float(Float16(widePtr[ch])) + gatedPtr[ch])
                        widePtr[ch] = Float(Float16(Float(first) + Float(activated)))
                    }
                }
            }
        }
        additionalState.pleState.advance()
        additionalState.lastPLEObservation = DistributedPLEObservation(rowIDs: rows)
    }

    private func fixedFP16PLE(
        residual: [Float16], key: [Float], value: [Float],
        normKey: [Float], normQuery: [Float], normConv: [Float], convolutionWeight: [Float]
    ) throws -> (residual: [Float16], normalized: [Float16]) {
        let dim = configuration.hiddenDim, streams = configuration.hcStreams, wide = dim * streams
        guard residual.count == wide, key.count == wide, value.count == dim,
            normKey.count == wide, normQuery.count == wide, normConv.count == wide,
            convolutionWeight.count == wide * 4
        else { throw DistributedBackendError.invalidShape("PLE fixed FP16") }
        let historyPointer = additionalState.pleState.history.contents().bindMemory(
            to: Float.self, capacity: 9 * wide
        )
        let history = (0..<9).map { row in
            (0..<wide).map { Float16(historyPointer[row * wide + $0]) }
        }
        let keyNormed = fixedPLEGroupedNorm(key, weight: normKey)
        let queryNormed = fixedPLEGroupedNorm(residual.map(Float.init), weight: normQuery)
        var gated = [Float](repeating: 0, count: wide)
        for stream in 0..<streams {
            var dot: Float = 0
            for column in 0..<dim {
                let index = stream * dim + column
                dot += keyNormed[index] * queryNormed[index]
            }
            let score = Float(Float16(dot / sqrt(Float(dim))))
            let root = sqrt(max(abs(score), 1e-6))
            let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
            for column in 0..<dim {
                gated[stream * dim + column] = Float(Float16(value[column] * gate))
            }
        }
        let normalized = fixedPLEGroupedNorm(gated, weight: normConv)
        var output = residual
        for channel in 0..<wide {
            var value = convolutionWeight[channel * 4] * Float(history[0][channel])
            value += convolutionWeight[channel * 4 + 1] * Float(history[3][channel])
            value += convolutionWeight[channel * 4 + 2] * Float(history[6][channel])
            value += convolutionWeight[channel * 4 + 3] * normalized[channel]
            let activated = Float16(value / (1 + exp(-value)))
            let first = Float16(Float(residual[channel]) + gated[channel])
            output[channel] = Float16(Float(first) + Float(activated))
        }
        return (output, normalized.map { Float16($0) })
    }

    private func fixedPLEGroupedNorm(_ input: [Float], weight: [Float]) -> [Float] {
        let dim = configuration.hiddenDim
        var output = [Float](repeating: 0, count: input.count)
        for stream in 0..<configuration.hcStreams {
            let base = stream * dim
            var sum: Float = 0
            for column in 0..<dim {
                let value = input[base + column]
                sum += value * value
            }
            let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
            for column in 0..<dim {
                let index = base + column
                output[index] = Float(Float16(input[index] * scale * weight[index]))
            }
        }
        return output
    }

    private static let gdnLayerMask = Array(repeating: [2, 2, 2, 1], count: 12).flatMap { $0 }

    /// Attention hybrid: HC grouped norm, down, and SiLU-scale
    /// stay on Metal, the hcUp projection runs on the verified ANE partition,
    /// and the read-mix stays on Metal. The partition resolves before any GPU
    /// encode so a missing artifact fails closed without mutating state.
    func aneAttentionHCUp(
        layer: Int, hc: (norm: MTLBuffer, down: MTLBuffer, up: MTLBuffer)
    ) throws {
        guard try anePartition(layer: layer, stage: .hcAttnUp, chunkWidth: 1) != nil else {
            throw DistributedBackendError.anePartitionMissing(
                layer: layer, stage: ANEPrefillStage.hcAttnUp.rawValue
            )
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        try gpu("hc.attend_down_silu") { command in
            try MetalOps.encodeHCGroupedRMSNorm(
                context: context, commandBuffer: command,
                wide: state.wideResidual, gammaBF16: hc.norm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMV(
                context: context, commandBuffer: command,
                tiles: hc.down, x: state.normedWide, y: scratchHCDown,
                rows: configuration.hcLowRank, cols: wide
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: command,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        let downValues = floats(scratchHCDown, count: configuration.hcLowRank)
        let upOutput = try aneHCUpBatch(layer: layer, stage: .hcAttnUp, inputs: [downValues])
        try copy(upOutput.flatMap { $0 }.map(Float.init), to: scratchHCMixed)
        try gpu("hc.attend_read_mix") { command in
            try MetalOps.encodeHCReadMixFP16(
                context: context, commandBuffer: command,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
    }

    public func hcReadAndGDN(
        layer: Int, position: Int, residual: [Float16]
    ) throws -> (read: DistributedHCRead, localOutput: [Float]) {
        guard layer >= 0, layer < 48, (layer + 1) % 4 != 0 else {
            throw DistributedBackendError.invalidShape("GDN layer")
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard residual.count == wide else { throw DistributedBackendError.invalidShape("HC residual") }
        guard position == additionalState.gdnPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        if aneAttentionHCUpAvailable(layer: layer) {
            // Resolve before any state buffer is written: a missing partition
            // must fail closed without mutating wideResidual or normedWide.
            guard try anePartition(layer: layer, stage: .hcAttnUp, chunkWidth: 1) != nil else {
                throw DistributedBackendError.anePartitionMissing(
                    layer: layer, stage: ANEPrefillStage.hcAttnUp.rawValue
                )
            }
        }
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let wideDst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide { wideDst[i] = Float(residual[i]) }
        let output = try performGDN(
            layer: layer, position: position, input: [],
            fusedHC: (norm: hcNorm, down: hcDown, up: hcUp)
        )
        additionalState.gdnPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        let normSrc = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        let normalized = [Float](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float(Float16(normSrc[i])) }
            count = wide
        }
        let hcInput = floats(scratchHCOut, count: configuration.hiddenDim)
        return (DistributedHCRead(input: hcInput, normalized: normalized), output)
    }

    public func hcReadAndGDNGPU(
        layer: Int, position: Int,
        pendingMLPWriteLayer: Int? = nil, pendingMOEOutput: [Float]? = nil
    ) throws -> [Float] {
        guard layer >= 0, layer < 48, (layer + 1) % 4 != 0 else {
            throw DistributedBackendError.invalidShape("GDN layer")
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard position == additionalState.gdnPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let pendingWrite: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeOutput: [Float])?
        if let prevLayer = pendingMLPWriteLayer, let prevMOE = pendingMOEOutput {
            let prevPref = try hcPrefix(layer: prevLayer, phase: .mlp)
            let injectRecord = try denseWeightBuffer(
                named: prevPref + ".block_inject_weight.weight",
                shape: [UInt64(configuration.hcStreams), UInt64(wide)],
                logicalRange: nil, logicalDimension: 0,
                q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
                label: "pending inject"
            )
            pendingWrite = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeOutput: prevMOE
            )
        } else {
            pendingWrite = nil
        }
        let output = try performGDN(
            layer: layer, position: position, input: [],
            fusedHC: (norm: hcNorm, down: hcDown, up: hcUp),
            pendingMLPWrite: pendingWrite
        )
        additionalState.gdnPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        return output
    }

    func ensureDecodeGDNHandles(layer: Int) throws -> DecodeGDNHandles {
        if let cached = additionalState.decodeGDNHandles[layer] { return cached }
        let wide = configuration.hcStreams * configuration.hiddenDim
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let keyHeads = configuration.gdnLocalKeyHeads * 4
        let valueHeads = configuration.gdnLocalValueHeads * 4
        let qRows = keyHeads * configuration.gdnKeyDim
        let vRows = valueHeads * configuration.gdnValueDim
        let totalRows = qRows * 2 + vRows
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let localVH = configuration.gdnLocalValueHeads
        let prefix = "model.language_model.layers.\(layer).linear_attn"
        let ranges = [
            UInt64(Int(rank.rawValue) * localQ),
            UInt64(qRows + Int(rank.rawValue) * localQ),
            UInt64(qRows * 2 + Int(rank.rawValue) * localV)
        ]
        let fusedInProjBuf = try ensureGDNFusedInProjWeight(layer: layer)
        let convBuffer: MTLBuffer
        if let cached = additionalState.gdnConvWeights[layer] {
            convBuffer = cached
        } else {
            var convBytes: [UInt8] = []
            for (index, offset) in ranges.enumerated() {
                let rows = index == 2 ? localV : localQ
                let conv: TensorPlacement
                if let p3d = try? placement(
                    named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 1, 4],
                    logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                ) {
                    conv = p3d
                } else {
                    conv = try placement(
                        named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 4],
                        logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                    )
                }
                convBytes += try cachedShardData(placement: conv, byteCount: rows * 4 * 2)
            }
            let buf = try buffer(convBytes, allowHeap: true)
            additionalState.gdnConvWeights[layer] = buf
            convBuffer = buf
        }
        let aLogBuf: MTLBuffer
        if let cached = additionalState.gdnALogBuffers[layer] {
            aLogBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".A_log", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * localVH), UInt64(localVH)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: localVH * 2)
            additionalState.gdnALogBuffers[layer] = buf
            aLogBuf = buf
        }
        let dtBiasBuf: MTLBuffer
        if let cached = additionalState.gdnDTBiasBuffers[layer] {
            dtBiasBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".dt_bias", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * localVH), UInt64(localVH)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: localVH * 2)
            additionalState.gdnDTBiasBuffers[layer] = buf
            dtBiasBuf = buf
        }
        let norm = try bf16Buffer(
            named: prefix + ".norm.weight", shape: [UInt64(configuration.gdnValueDim)], label: "GDN norm"
        )
        let outProjBuf = try q8WeightBuffer(
            named: prefix + ".out_proj.weight",
            shape: [UInt64(configuration.hiddenDim), UInt64(vRows)],
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)),
            logicalDimension: 1,
            expectedBytes: configuration.hiddenDim * (localV / 64) * 68
        )
        let attnInjectRecord = try denseWeightBuffer(
            named: hcPref + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "attn inject"
        )
        let built = DecodeGDNHandles(
            attnNorm: hcNorm, attnDown: hcDown, attnUp: hcUp,
            attnInject: attnInjectRecord.buffer, attnInjectIsBF16: attnInjectRecord.isBF16,
            fusedInProj: fusedInProjBuf, conv: convBuffer,
            aLog: aLogBuf, dtBias: dtBiasBuf, norm: norm, outProj: outProjBuf
        )
        additionalState.decodeGDNHandles[layer] = built
        return built
    }

    public func attentionOutBuffer(for kind: Qwen38Geometry.LayerKind) -> MTLBuffer {
        kind == .gdn ? additionalState.gdnOutBuf : additionalState.qsaOutBuf
    }

    public func makePreEncodedGDNCB(
        layer: Int,
        pendingMLPWriteLayer: Int?,
        pendingMOEBuf: MTLBuffer?
    ) throws -> MTLCommandBuffer {
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let layerU8 = UInt8(truncatingIfNeeded: layer)
        if prof { cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.start, layer: layerU8) }
        defer { if prof { cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.end, layer: layerU8) } }
        let h = try ensureDecodeGDNHandles(layer: layer)
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let prevLayer = pendingMLPWriteLayer, let prevBuf = pendingMOEBuf {
            let injectRecord = try ensureDecodeMLPInjectRecord(layer: prevLayer)
            pendingWriteBuf = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeBuf: prevBuf
            )
        } else {
            pendingWriteBuf = nil
        }
        guard
            let command =
                (Self.gpuProfilingEnabled
                    ? context.commandQueue.makeCommandBuffer()
                    : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer()))
        else {
            throw DistributedBackendError.commandBufferCreationFailed
        }
        try encodeGDNFastIntoCommandBuffer(
            command, layer: layer, handles: h,
            pendingMLPWriteLayer: pendingMLPWriteLayer, pendingMLPWriteBuf: pendingWriteBuf
        )
        if Self.commandLabelsEnabled { command.label = "gdn.\(layer)" }
        return command
    }

    public func commitPreEncodedGDNGPUBuffer(
        layer: Int, position: Int,
        preEncodedCB: MTLCommandBuffer,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        guard layer >= 0, layer < 48, (layer + 1) % 4 != 0 else {
            throw DistributedBackendError.invalidShape("GDN layer")
        }
        guard position == additionalState.gdnPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let layerU8 = UInt8(truncatingIfNeeded: layer)
        let cbID = prof ? context.attachCausalGPUExecutionProbe(preEncodedCB, hwOp: .gpuAttnHWExec, layer: layerU8) : 0
        if prof { cp.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
        let ok: Bool
        if let whileGPUWaiting {
            ok = try context.commitAndSpinWait(preEncodedCB, whileWaiting: whileGPUWaiting)
        } else {
            ok = context.commitAndSpinWait(preEncodedCB)
        }
        if !ok {
            guard preEncodedCB.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(preEncodedCB.error.map(String.init(describing:)) ?? "gdn_pre")
            }
        }
        if prof { cp.record(op: .gpuAttnHostObserved, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
        additionalState.gdnPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        return additionalState.gdnOutBuf
    }

    private func encodeGDNFastIntoCommandBuffer(
        _ command: MTLCommandBuffer,
        layer: Int,
        handles h: DecodeGDNHandles,
        pendingMLPWriteLayer: Int? = nil,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
    ) throws {
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let localVH = configuration.gdnLocalValueHeads
        let qkvCount = localQ * 2 + localV
        let index = layer - (layer + 1) / 4
        let repeatFactor = localVH / configuration.gdnLocalKeyHeads
        let wide = configuration.hcStreams * configuration.hiddenDim
        let fusedOut = additionalState.gdnFusedInProjOutBuf
        let zOff = qkvCount * 4
        let aOff = (qkvCount + localV) * 4
        let bOff = (qkvCount + localV + localVH) * 4
        guard let enc = context.makeDecodeComputeEncoder(command) else {
            throw MetalBackendError.encoderCreationFailed
        }
        if let pending = pendingMLPWriteBuf {
            let mlpLogits: MTLBuffer
            if let prevLayer = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevLayer {
                additionalState.mlpInjectPrecomputedLayer = -1
                mlpLogits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: pending.injectIsBF16, encoder: enc,
                    weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                mlpLogits = scratchHCLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf, logits: mlpLogits,
                    gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf,
                    logits: mlpLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
            }
        } else {
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
        }
        let fuseAttnSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.attnDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseAttnSiLU ? configuration.hcStreams : 0
        )
        if !fuseAttnSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchGDNFusedInProjGEMV(
            weights: h.fusedInProj, encoder: enc, x: scratchHCOut, y: fusedOut,
            qkvCount: qkvCount, localV: localV, localVH: localVH
        )
        if MetalContext.useFusedGDNConvPrep && configuration.gdnKeyDim == 128 {
            MetalOps.dispatchGDNConvAndPrepDecode(
                context: context, encoder: enc,
                x: fusedOut, xOffset: 0, state: state.gdnConvStates[index], weightBF16: h.conv,
                convOut: additionalState.gdnConvOutBuf,
                a: fusedOut, aOffset: aOff, b: fusedOut, bOffset: bOff,
                aLogBF16: h.aLog, dtBiasBF16: h.dtBias,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                channels: qkvCount,
                keyHeads: configuration.gdnLocalKeyHeads,
                valueHeads: localVH
            )
        } else {
            MetalOps.dispatchGDNConvDecode(
                context: context, encoder: enc,
                x: fusedOut, xOffset: 0, state: state.gdnConvStates[index], weightBF16: h.conv,
                out: additionalState.gdnConvOutBuf, channels: qkvCount, roundToFP16: true
            )
            MetalOps.dispatchGDNPrepQKDecayBeta(
                context: context, encoder: enc,
                convOut: additionalState.gdnConvOutBuf,
                a: fusedOut, aOffset: aOff, b: fusedOut, bOffset: bOff,
                aLogBF16: h.aLog, dtBiasBF16: h.dtBias,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                keyHeads: configuration.gdnLocalKeyHeads,
                valueHeads: localVH,
                keyDim: configuration.gdnKeyDim
            )
        }
        MetalOps.dispatchGDNDeltaDecode(
            context: context, encoder: enc,
            q: additionalState.gdnConvOutBuf, qOffset: 0,
            k: additionalState.gdnConvOutBuf, kOffset: localQ * 4,
            v: additionalState.gdnConvOutBuf, vOffset: localQ * 2 * 4,
            decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
            state: state.gdnRecurrentStates[index], y: additionalState.gdnYBuf,
            localHeads: localVH,
            keyDim: configuration.gdnKeyDim, valueDim: configuration.gdnValueDim,
            qkRepeat: repeatFactor
        )
        MetalOps.dispatchGDNPerHeadNorm(
            context: context, encoder: enc,
            y: additionalState.gdnYBuf, z: fusedOut, zOffset: zOff,
            weightBF16: h.norm, out: additionalState.gdnGatedBuf,
            vHeads: localVH, headDim: configuration.gdnValueDim, roundToFP16: true
        )
        let concurrentTail = MetalContext.useConcurrentEncoders && Self.preAttnInjectEnabled
        if concurrentTail {
            enc.endEncoding()
            guard let tailEnc = context.makeDecodeComputeEncoder(command, concurrent: true) else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: tailEnc,
                tiles: h.outProj, x: additionalState.gdnGatedBuf, y: additionalState.gdnOutBuf,
                rows: configuration.hiddenDim, cols: localV, roundFP16Rows: configuration.hiddenDim,
                xIsExactFP16: true
            )
            dispatchDenseGEMV(
                isBF16: h.attnInjectIsBF16, encoder: tailEnc,
                weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                rows: configuration.hcStreams, cols: wide
            )
            tailEnc.endEncoding()
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.outProj, x: additionalState.gdnGatedBuf, y: additionalState.gdnOutBuf,
                rows: configuration.hiddenDim, cols: localV, roundFP16Rows: configuration.hiddenDim,
                xIsExactFP16: true
            )
            if Self.preAttnInjectEnabled {
                dispatchDenseGEMV(
                    isBF16: h.attnInjectIsBF16, encoder: enc,
                    weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                    rows: configuration.hcStreams, cols: wide
                )
            }
            enc.endEncoding()
        }
        if Self.preAttnInjectEnabled {
            additionalState.attnInjectPrecomputedLayer = layer
        }
    }

    public func hcReadAndGDNGPUBuffer(
        layer: Int, position: Int,
        pendingMLPWriteLayer: Int? = nil, pendingMOEBuf: MTLBuffer? = nil,
        specPrefetchCache: SynchronizedGlobalExpertCache? = nil,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        guard layer >= 0, layer < 48, (layer + 1) % 4 != 0 else {
            throw DistributedBackendError.invalidShape("GDN layer")
        }
        guard position == additionalState.gdnPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: position
            )
        }
        let h = try ensureDecodeGDNHandles(layer: layer)
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let prevLayer = pendingMLPWriteLayer, let prevBuf = pendingMOEBuf {
            let injectRecord = try ensureDecodeMLPInjectRecord(layer: prevLayer)
            pendingWriteBuf = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeBuf: prevBuf
            )
        } else {
            pendingWriteBuf = nil
        }
        let doSpec0 =
            (layer == 0 || (layer == 1 && DistributedBackend.specPostPLELayer1PrefetchEnabled))
            && pendingMLPWriteLayer == nil
            && DistributedBackend.specLayer0PrefetchEnabled
            && isSpeculativeRouterLookaheadActive
            && DistributedBackend.specRouterTopK > 0
            && !enableTimingLedger
            && !Self.gpuProfilingEnabled
            && specPrefetchCache != nil
        if doSpec0 {
            _ = try ensureDecodeMLPHandles(layer: layer)
            let slotSpec = layer == 0 ? 50 : 51
            var specTicket: UInt64 = 0
            var gdn0CB: MTLCommandBuffer? = nil
            try gpu(
                "gdn.fused",
                whileWaiting: { [self] in
                    if let cb = gdn0CB {
                        context.waitRouterTicket(specTicket, fallbackCommandBuffer: cb)
                        if let cache = specPrefetchCache {
                            if layer == 0 {
                                launchLayer0SpecPrefetch(routerSlot: slotSpec, cache: cache)
                            } else {
                                launchLayer1SpecPrefetch(routerSlot: slotSpec, cache: cache)
                            }
                        }
                    }
                    if let whileGPUWaiting {
                        try whileGPUWaiting()
                    }
                },
                encode: { command in
                    gdn0CB = command
                    guard let specEnc = context.makeDecodeComputeEncoder(command) else {
                        throw MetalBackendError.encoderCreationFailed
                    }
                    try encodeSpeculativeRouterProbe(
                        targetLayer: layer, routerOutOffset: slotSpec * 512 * 4, encoder: specEnc
                    )
                    specEnc.endEncoding()
                    specTicket = context.encodeRouterReadySignal(into: command)
                    try encodeGDNFastIntoCommandBuffer(
                        command, layer: layer, handles: h,
                        pendingMLPWriteLayer: pendingMLPWriteLayer,
                        pendingMLPWriteBuf: pendingWriteBuf
                    )
                }
            )
        } else {
            try performGDNToBufferFast(
                layer: layer, handles: h,
                pendingMLPWriteLayer: pendingMLPWriteLayer,
                pendingMLPWriteBuf: pendingWriteBuf,
                whileGPUWaiting: whileGPUWaiting
            )
        }
        additionalState.gdnPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        return additionalState.gdnOutBuf
    }

    private func performGDNToBufferFast(
        layer: Int,
        handles h: DecodeGDNHandles,
        pendingMLPWriteLayer: Int? = nil,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws {
        try gpu("gdn.fused", whileWaiting: whileGPUWaiting) { command in
            try encodeGDNFastIntoCommandBuffer(
                command, layer: layer, handles: h,
                pendingMLPWriteLayer: pendingMLPWriteLayer,
                pendingMLPWriteBuf: pendingMLPWriteBuf
            )
        }
    }

    private func performGDN(
        layer: Int, position: Int, input: [Float],
        fusedHC: (norm: MTLBuffer, down: MTLBuffer, up: MTLBuffer)? = nil,
        pendingMLPWrite: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeOutput: [Float])? = nil
    ) throws -> [Float] {
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let pending = pendingMLPWrite {
            try copy(pending.moeOutput, to: state.blockOut)
            pendingWriteBuf = (
                injectWeight: pending.injectWeight, injectIsBF16: pending.injectIsBF16,
                moeBuf: state.blockOut
            )
        } else {
            pendingWriteBuf = nil
        }
        try performGDNToBuffer(
            layer: layer, position: position, input: input,
            fusedHC: fusedHC, pendingMLPWriteBuf: pendingWriteBuf
        )
        return floats(additionalState.gdnOutBuf, count: configuration.hiddenDim)
    }

    func ensureGDNFusedInProjWeight(layer: Int) throws -> GDNFusedInProjWeight {
        if let cached = additionalState.gdnFusedInProjWeights[layer] { return cached }
        let keyHeads = configuration.gdnLocalKeyHeads * 4
        let valueHeads = configuration.gdnLocalValueHeads * 4
        let qRows = keyHeads * configuration.gdnKeyDim
        let vRows = valueHeads * configuration.gdnValueDim
        let totalRows = qRows * 2 + vRows
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let localVH = configuration.gdnLocalValueHeads
        let qkvCount = localQ * 2 + localV
        let rowStride = (configuration.hiddenDim / 64) * 68
        let prefix = "model.language_model.layers.\(layer).linear_attn"
        let ranges = [
            UInt64(Int(rank.rawValue) * localQ),
            UInt64(qRows + Int(rank.rawValue) * localQ),
            UInt64(qRows * 2 + Int(rank.rawValue) * localV)
        ]
        let aRange = (UInt64(Int(rank.rawValue) * localVH), UInt64(localVH))
        let aIsBF16 = isBF16Weight(
            named: prefix + ".in_proj_a.weight", logicalRange: aRange, logicalDimension: 0
        )
        let bIsBF16 = isBF16Weight(
            named: prefix + ".in_proj_b.weight", logicalRange: aRange, logicalDimension: 0
        )
        guard aIsBF16 == bIsBF16 else {
            throw DistributedBackendError.unsupported("mixed precision for linear_attn.in_proj_a/b")
        }
        let q8Rows = qkvCount + localV + (aIsBF16 ? 0 : localVH * 2)
        let buf = try context.makeImmutableWeightBuffer(byteCount: q8Rows * rowStride)
        var dstOff = 0
        let dst = buf.contents()
        for (index, offset) in ranges.enumerated() {
            let rows = index == 2 ? localV : localQ
            try readQ8SliceIntoBuffer(
                named: prefix + ".in_proj_qkv.weight",
                shape: [UInt64(totalRows), UInt64(configuration.hiddenDim)],
                logicalRange: (offset, UInt64(rows)), logicalDimension: 0,
                expectedBytes: rows * rowStride, destination: dst.advanced(by: dstOff)
            )
            dstOff += rows * rowStride
        }
        try readQ8SliceIntoBuffer(
            named: prefix + ".in_proj_z.weight",
            shape: [UInt64(vRows), UInt64(configuration.hiddenDim)],
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)), logicalDimension: 0,
            expectedBytes: localV * rowStride, destination: dst.advanced(by: dstOff)
        )
        dstOff += localV * rowStride
        var aBF16: MTLBuffer?
        var bBF16: MTLBuffer?
        if aIsBF16 {
            aBF16 = try bf16SliceBuffer(
                named: prefix + ".in_proj_a.weight",
                shape: [UInt64(valueHeads), UInt64(configuration.hiddenDim)],
                logicalRange: aRange, logicalDimension: 0, label: "linear_attn.in_proj_a"
            )
            bBF16 = try bf16SliceBuffer(
                named: prefix + ".in_proj_b.weight",
                shape: [UInt64(valueHeads), UInt64(configuration.hiddenDim)],
                logicalRange: aRange, logicalDimension: 0, label: "linear_attn.in_proj_b"
            )
        } else {
            try readQ8SliceIntoBuffer(
                named: prefix + ".in_proj_a.weight",
                shape: [UInt64(valueHeads), UInt64(configuration.hiddenDim)],
                logicalRange: aRange, logicalDimension: 0,
                expectedBytes: localVH * rowStride, destination: dst.advanced(by: dstOff)
            )
            dstOff += localVH * rowStride
            try readQ8SliceIntoBuffer(
                named: prefix + ".in_proj_b.weight",
                shape: [UInt64(valueHeads), UInt64(configuration.hiddenDim)],
                logicalRange: aRange, logicalDimension: 0,
                expectedBytes: localVH * rowStride, destination: dst.advanced(by: dstOff)
            )
        }
        let built = GDNFusedInProjWeight(tiles: buf, aBF16: aBF16, bBF16: bBF16)
        additionalState.gdnFusedInProjWeights[layer] = built
        return built
    }

    private func performGDNToBuffer(
        layer: Int, position: Int, input: [Float],
        fusedHC: (norm: MTLBuffer, down: MTLBuffer, up: MTLBuffer)? = nil,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)? = nil
    ) throws {
        let keyHeads = configuration.gdnLocalKeyHeads * 4
        let valueHeads = configuration.gdnLocalValueHeads * 4
        let qRows = keyHeads * configuration.gdnKeyDim
        let vRows = valueHeads * configuration.gdnValueDim
        let totalRows = qRows * 2 + vRows
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let localVH = configuration.gdnLocalValueHeads
        let qkvCount = localQ * 2 + localV
        let prefix = "model.language_model.layers.\(layer).linear_attn"
        let ranges = [
            UInt64(Int(rank.rawValue) * localQ),
            UInt64(qRows + Int(rank.rawValue) * localQ),
            UInt64(qRows * 2 + Int(rank.rawValue) * localV)
        ]
        let fusedInProjBuf = try ensureGDNFusedInProjWeight(layer: layer)
        let convBuffer: MTLBuffer
        if let cached = additionalState.gdnConvWeights[layer] {
            convBuffer = cached
        } else {
            var convBytes: [UInt8] = []
            for (index, offset) in ranges.enumerated() {
                let rows = index == 2 ? localV : localQ
                let conv: TensorPlacement
                if let p3d = try? placement(
                    named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 1, 4],
                    logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                ) {
                    conv = p3d
                } else {
                    conv = try placement(
                        named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 4],
                        logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                    )
                }
                convBytes += try cachedShardData(placement: conv, byteCount: rows * 4 * 2)
            }
            let buf = try buffer(convBytes, allowHeap: true)
            additionalState.gdnConvWeights[layer] = buf
            convBuffer = buf
        }
        let aLogBuf: MTLBuffer
        if let cached = additionalState.gdnALogBuffers[layer] {
            aLogBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".A_log", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * localVH), UInt64(localVH)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: localVH * 2)
            additionalState.gdnALogBuffers[layer] = buf
            aLogBuf = buf
        }
        let dtBiasBuf: MTLBuffer
        if let cached = additionalState.gdnDTBiasBuffers[layer] {
            dtBiasBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".dt_bias", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * localVH), UInt64(localVH)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: localVH * 2)
            additionalState.gdnDTBiasBuffers[layer] = buf
            dtBiasBuf = buf
        }
        let norm = try bf16Buffer(
            named: prefix + ".norm.weight", shape: [UInt64(configuration.gdnValueDim)], label: "GDN norm"
        )
        let outProjBuf = try q8WeightBuffer(
            named: prefix + ".out_proj.weight",
            shape: [UInt64(configuration.hiddenDim), UInt64(vRows)],
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)),
            logicalDimension: 1,
            expectedBytes: configuration.hiddenDim * (localV / 64) * 68
        )
        let index = DistributedBackendAdditionalState.gdnIndex(layer)
        let gdnX: MTLBuffer
        if fusedHC != nil {
            gdnX = scratchHCOut
        } else {
            let inDst = additionalState.gdnInBuf.contents().bindMemory(to: Float.self, capacity: configuration.hiddenDim)
            for i in 0..<configuration.hiddenDim { inDst[i] = Float(Float16(input[i])) }
            gdnX = additionalState.gdnInBuf
        }
        let repeatFactor = localVH / configuration.gdnLocalKeyHeads
        let wide = configuration.hcStreams * configuration.hiddenDim
        let hcANE = fusedHC != nil && aneAttentionHCUpAvailable(layer: layer)
        if hcANE, let hc = fusedHC {
            try aneAttentionHCUp(layer: layer, hc: hc)
        }
        let fusedOut = additionalState.gdnFusedInProjOutBuf
        let zOff = qkvCount * 4
        let aOff = (qkvCount + localV) * 4
        let bOff = (qkvCount + localV + localVH) * 4
        try gpu(hcANE ? "gdn.core" : "gdn.fused") { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            if let pending = pendingMLPWriteBuf {
                dispatchDenseGEMV(
                    isBF16: pending.injectIsBF16, encoder: enc,
                    weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf,
                    logits: scratchHCLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
            }
            if !hcANE, let hc = fusedHC {
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: hc.norm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc,
                    tiles: hc.down, x: state.normedWide, y: scratchHCDown,
                    rows: configuration.hcLowRank, cols: wide
                )
                MetalOps.dispatchHCSiLUScaleFP16(
                    context: context, encoder: enc,
                    data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
                )
                if MetalContext.useFusedHCUpMix {
                    MetalOps.dispatchHCUpAndReadMixQ8(
                        context: context, encoder: enc,
                        tiles: hc.up, x: scratchHCDown,
                        normalized: state.normedWide, out: scratchHCOut,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                        lowRank: configuration.hcLowRank
                    )
                } else {
                    MetalOps.dispatchInlineQ8GEMV(
                        context: context, encoder: enc,
                        tiles: hc.up, x: scratchHCDown, y: scratchHCMixed,
                        rows: wide, cols: configuration.hcLowRank
                    )
                    MetalOps.dispatchHCReadMixFP16(
                        context: context, encoder: enc,
                        normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                }
            }
            dispatchGDNFusedInProjGEMV(
                weights: fusedInProjBuf, encoder: enc, x: gdnX, y: fusedOut,
                qkvCount: qkvCount, localV: localV, localVH: localVH
            )
            MetalOps.dispatchGDNConvDecode(
                context: context, encoder: enc,
                x: fusedOut, xOffset: 0, state: state.gdnConvStates[index], weightBF16: convBuffer,
                out: additionalState.gdnConvOutBuf, channels: qkvCount, roundToFP16: true
            )
            MetalOps.dispatchGDNPrepQKDecayBeta(
                context: context, encoder: enc,
                convOut: additionalState.gdnConvOutBuf,
                a: fusedOut, aOffset: aOff, b: fusedOut, bOffset: bOff,
                aLogBF16: aLogBuf, dtBiasBF16: dtBiasBuf,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                keyHeads: configuration.gdnLocalKeyHeads,
                valueHeads: localVH,
                keyDim: configuration.gdnKeyDim
            )
            MetalOps.dispatchGDNDeltaDecode(
                context: context, encoder: enc,
                q: additionalState.gdnConvOutBuf, qOffset: 0,
                k: additionalState.gdnConvOutBuf, kOffset: localQ * 4,
                v: additionalState.gdnConvOutBuf, vOffset: localQ * 2 * 4,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                state: state.gdnRecurrentStates[index], y: additionalState.gdnYBuf,
                localHeads: localVH,
                keyDim: configuration.gdnKeyDim, valueDim: configuration.gdnValueDim,
                qkRepeat: repeatFactor
            )
            MetalOps.dispatchGDNPerHeadNorm(
                context: context, encoder: enc,
                y: additionalState.gdnYBuf, z: fusedOut, zOffset: zOff,
                weightBF16: norm, out: additionalState.gdnGatedBuf,
                vHeads: localVH, headDim: configuration.gdnValueDim, roundToFP16: true
            )
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: outProjBuf, x: additionalState.gdnGatedBuf, y: additionalState.gdnOutBuf,
                rows: configuration.hiddenDim, cols: localV, xIsExactFP16: true
            )
            MetalOps.dispatchRoundFP16Inplace(
                context: context, encoder: enc,
                buffer: additionalState.gdnOutBuf, count: configuration.hiddenDim
            )
            enc.endEncoding()
        }
    }

    /// True batched Attention HC Read + GDN across `B` tokens:
    /// reads every dense Q8 projection (`hcDown`, `hcUp`, `qkv`, `z`, `a`, `b`, `out_proj`) ONCE
    /// for all `B` tokens via `encodeInlineQ8GEMM`, while updating recurrent GDN state sequentially
    /// per token and invoking `onStepComplete(t)` after each token for O(1) rollback snapshots.
    public func hcReadAndGDNBatch(
        layer: Int,
        startPosition: Int,
        residuals: [[Float16]],
        onStepComplete: ((_ tokenIndex: Int) -> Void)?
    ) throws -> (reads: [DistributedHCRead], flatLocalOutput: [Float]) {
        let B = residuals.count
        guard B > 0, B <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("hcReadAndGDNBatch batch")
        }
        if B == 1 {
            var reads: [DistributedHCRead] = []
            reads.reserveCapacity(B)
            var flat = [Float](repeating: 0, count: B * configuration.hiddenDim)
            for t in 0..<B {
                let fused = try hcReadAndGDN(layer: layer, position: startPosition + t, residual: residuals[t])
                onStepComplete?(t)
                reads.append(fused.read)
                flat.replaceSubrange((t * configuration.hiddenDim)..<((t + 1) * configuration.hiddenDim), with: fused.localOutput)
            }
            return (reads, flat)
        }
        guard layer >= 0, layer < 48, (layer + 1) % 4 != 0 else {
            throw DistributedBackendError.invalidShape("GDN layer")
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard startPosition == additionalState.gdnPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.gdnPositions[layer], actual: startPosition
            )
        }
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let keyHeads = configuration.gdnLocalKeyHeads * 4
        let valueHeads = configuration.gdnLocalValueHeads * 4
        let qRows = keyHeads * configuration.gdnKeyDim
        let vRows = valueHeads * configuration.gdnValueDim
        let totalRows = qRows * 2 + vRows
        let localQ = configuration.gdnLocalKeyHeads * configuration.gdnKeyDim
        let localV = configuration.gdnLocalValueHeads * configuration.gdnValueDim
        let qkvCount = localQ * 2 + localV
        let rowStride = (configuration.hiddenDim / 64) * 68
        let prefix = "model.language_model.layers.\(layer).linear_attn"
        let ranges = [
            UInt64(Int(rank.rawValue) * localQ),
            UInt64(qRows + Int(rank.rawValue) * localQ),
            UInt64(qRows * 2 + Int(rank.rawValue) * localV)
        ]
        let fusedInProjBuf = try ensureGDNFusedInProjWeight(layer: layer)
        let convBuffer: MTLBuffer
        if let cached = additionalState.gdnConvWeights[layer] {
            convBuffer = cached
        } else {
            var convBytes: [UInt8] = []
            for (index, offset) in ranges.enumerated() {
                let rows = index == 2 ? localV : localQ
                let conv: TensorPlacement
                if let p3d = try? placement(
                    named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 1, 4],
                    logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                ) {
                    conv = p3d
                } else {
                    conv = try placement(
                        named: prefix + ".conv1d.weight", shape: [UInt64(totalRows), 4],
                        logicalRange: (offset, UInt64(rows)), logicalDimension: 0
                    )
                }
                convBytes += try cachedShardData(placement: conv, byteCount: rows * 4 * 2)
            }
            let buf = try buffer(convBytes, allowHeap: true)
            additionalState.gdnConvWeights[layer] = buf
            convBuffer = buf
        }
        let aLogBuf: MTLBuffer
        if let cached = additionalState.gdnALogBuffers[layer] {
            aLogBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".A_log", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * configuration.gdnLocalValueHeads), UInt64(configuration.gdnLocalValueHeads)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: configuration.gdnLocalValueHeads * 2)
            additionalState.gdnALogBuffers[layer] = buf
            aLogBuf = buf
        }
        let dtBiasBuf: MTLBuffer
        if let cached = additionalState.gdnDTBiasBuffers[layer] {
            dtBiasBuf = cached
        } else {
            let p = try placement(
                named: prefix + ".dt_bias", shape: [UInt64(valueHeads)],
                logicalRange: (UInt64(Int(rank.rawValue) * configuration.gdnLocalValueHeads), UInt64(configuration.gdnLocalValueHeads)),
                logicalDimension: 0
            )
            let buf = try weightBuffer(placement: p, expectedBytes: configuration.gdnLocalValueHeads * 2)
            additionalState.gdnDTBiasBuffers[layer] = buf
            dtBiasBuf = buf
        }
        let norm = try bf16Buffer(
            named: prefix + ".norm.weight", shape: [UInt64(configuration.gdnValueDim)], label: "GDN norm"
        )
        let outProjBuf = try q8WeightBuffer(
            named: prefix + ".out_proj.weight",
            shape: [UInt64(configuration.hiddenDim), UInt64(vRows)],
            logicalRange: (UInt64(Int(rank.rawValue) * localV), UInt64(localV)),
            logicalDimension: 1,
            expectedBytes: configuration.hiddenDim * (localV / 64) * 68
        )
        let gdnIdx = DistributedBackendAdditionalState.gdnIndex(layer)
        let repeatFactor = configuration.gdnLocalValueHeads / configuration.gdnLocalKeyHeads
        let vHeads = configuration.gdnLocalValueHeads
        let pb = try ensurePrefillBatchScratchBuffers()
        let gdnBatch = try additionalState.ensurePrefillBatchScratch(
            context: context, configuration: configuration
        )

        // Copy all B wide residuals into pb.wide
        let wideDst = pb.wide.contents().bindMemory(to: Float.self, capacity: B * wide)
        for t in 0..<B {
            let row = residuals[t]
            guard row.count == wide else { throw DistributedBackendError.invalidShape("HC residual") }
            let base = t * wide
            for i in 0..<wide { wideDst[base + i] = Float(row[i]) }
        }

        let useANEHCUp = aneAttentionHCUpAvailable(layer: layer)
        if useANEHCUp {
            guard try anePartition(layer: layer, stage: .hcAttnUp, chunkWidth: 1) != nil else {
                throw DistributedBackendError.anePartitionMissing(
                    layer: layer, stage: ANEPrefillStage.hcAttnUp.rawValue
                )
            }
            try gpu("gdn.hc_attend_down_silu_batch") { command in
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: command,
                    wide: pb.wide, gammaBF16: hcNorm, out: pb.attnNorm,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: B, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: hcDown, x: pb.attnNorm, y: pb.down,
                    rows: configuration.hcLowRank, cols: wide, tokenCount: B
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: command,
                    data: pb.down, count: B * configuration.hcLowRank,
                    streams: configuration.hcStreams
                )
            }
            let downValues = floats(pb.down, count: B * configuration.hcLowRank)
            let downInputs = (0..<B).map { token in
                Array(downValues[
                    token * configuration.hcLowRank..<((token + 1) * configuration.hcLowRank)
                ])
            }
            let upOutput = try aneHCUpBatch(
                layer: layer, stage: .hcAttnUp, inputs: downInputs
            )
            try copy(upOutput.flatMap { $0 }.map(Float.init), to: pb.mixed)
            try gpu("gdn.hc_attend_read_mix_batch") { command in
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: command,
                    normalized: pb.attnNorm, mixed: pb.mixed, out: pb.hcOut,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: B
                )
            }
        }

        func encodeTokenGDNStep(_ command: MTLCommandBuffer, t: Int) throws {
            guard let blit = command.makeBlitCommandEncoder() else {
                throw MetalBackendError.encoderCreationFailed
            }
            blit.copy(
                from: gdnBatch.gdnBatchQBuf, sourceOffset: t * localQ * 4, to: additionalState.gdnQKVBuf, destinationOffset: 0,
                size: localQ * 4)
            blit.copy(
                from: gdnBatch.gdnBatchKBuf, sourceOffset: t * localQ * 4, to: additionalState.gdnQKVBuf, destinationOffset: localQ * 4,
                size: localQ * 4)
            blit.copy(
                from: gdnBatch.gdnBatchVBuf, sourceOffset: t * localV * 4, to: additionalState.gdnQKVBuf, destinationOffset: localQ * 2 * 4,
                size: localV * 4)
            blit.endEncoding()
            guard let stepEnc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            if MetalContext.useFusedGDNConvPrep && configuration.gdnKeyDim == 128 {
                MetalOps.dispatchGDNConvAndPrepDecode(
                    context: context, encoder: stepEnc,
                    x: additionalState.gdnQKVBuf, xOffset: 0, state: state.gdnConvStates[gdnIdx], weightBF16: convBuffer,
                    convOut: additionalState.gdnConvOutBuf,
                    a: gdnBatch.gdnBatchABuf, aOffset: t * vHeads * 4,
                    b: gdnBatch.gdnBatchBBuf, bOffset: t * vHeads * 4,
                    aLogBF16: aLogBuf, dtBiasBF16: dtBiasBuf,
                    decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                    channels: qkvCount,
                    keyHeads: configuration.gdnLocalKeyHeads,
                    valueHeads: vHeads
                )
            } else {
                MetalOps.dispatchGDNConvDecode(
                    context: context, encoder: stepEnc,
                    x: additionalState.gdnQKVBuf, state: state.gdnConvStates[gdnIdx], weightBF16: convBuffer,
                    out: additionalState.gdnConvOutBuf, channels: qkvCount, roundToFP16: true
                )
                MetalOps.dispatchGDNPrepQKDecayBeta(
                    context: context, encoder: stepEnc,
                    convOut: additionalState.gdnConvOutBuf,
                    a: gdnBatch.gdnBatchABuf, aOffset: t * vHeads * 4,
                    b: gdnBatch.gdnBatchBBuf, bOffset: t * vHeads * 4,
                    aLogBF16: aLogBuf, dtBiasBF16: dtBiasBuf,
                    decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                    keyHeads: configuration.gdnLocalKeyHeads,
                    valueHeads: vHeads,
                    keyDim: configuration.gdnKeyDim
                )
            }
            MetalOps.dispatchGDNDeltaDecode(
                context: context, encoder: stepEnc,
                q: additionalState.gdnConvOutBuf, qOffset: 0,
                k: additionalState.gdnConvOutBuf, kOffset: localQ * 4,
                v: additionalState.gdnConvOutBuf, vOffset: localQ * 2 * 4,
                decay: additionalState.gdnDecayBuf, beta: additionalState.gdnBetaBuf,
                state: state.gdnRecurrentStates[gdnIdx], y: additionalState.gdnYBuf,
                localHeads: vHeads,
                keyDim: configuration.gdnKeyDim, valueDim: configuration.gdnValueDim,
                qkRepeat: repeatFactor
            )
            MetalOps.dispatchGDNPerHeadNorm(
                context: context, encoder: stepEnc,
                y: additionalState.gdnYBuf,
                z: gdnBatch.gdnBatchZBuf, zOffset: t * localV * 4,
                weightBF16: norm,
                out: gdnBatch.gdnBatchGatedBuf, outOffset: t * localV * 4,
                vHeads: vHeads, headDim: configuration.gdnValueDim, roundToFP16: true
            )
            stepEnc.endEncoding()
        }

        // CB 1: Batched HC Read + Batched Q/K/V/Z/A/B Q8 GEMMs (1x weight read!) + token 0 GDN state step
        try gpu("gdn.batch_proj_step0") { command in
            if !useANEHCUp {
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: command,
                    wide: pb.wide, gammaBF16: hcNorm, out: pb.attnNorm,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: B, roundToFP16: true
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: hcDown, x: pb.attnNorm, y: pb.down,
                    rows: configuration.hcLowRank, cols: wide, tokenCount: B
                )
                try MetalOps.encodeHCSiLUScaleFP16(
                    context: context, commandBuffer: command,
                    data: pb.down, count: B * configuration.hcLowRank,
                    streams: configuration.hcStreams
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: hcUp, x: pb.down, y: pb.mixed,
                    rows: wide, cols: configuration.hcLowRank, tokenCount: B
                )
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: command,
                    normalized: pb.attnNorm, mixed: pb.mixed, out: pb.hcOut,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                    batchSize: B
                )
            }
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: fusedInProjBuf.tiles, tilesOffset: 0, x: pb.hcOut, y: gdnBatch.gdnBatchQBuf,
                rows: localQ, cols: configuration.hiddenDim, tokenCount: B
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: fusedInProjBuf.tiles, tilesOffset: localQ * rowStride, x: pb.hcOut, y: gdnBatch.gdnBatchKBuf,
                rows: localQ, cols: configuration.hiddenDim, tokenCount: B
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: fusedInProjBuf.tiles, tilesOffset: 2 * localQ * rowStride, x: pb.hcOut, y: gdnBatch.gdnBatchVBuf,
                rows: localV, cols: configuration.hiddenDim, tokenCount: B
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: fusedInProjBuf.tiles, tilesOffset: qkvCount * rowStride, x: pb.hcOut, y: gdnBatch.gdnBatchZBuf,
                rows: localV, cols: configuration.hiddenDim, tokenCount: B
            )
            if let a = fusedInProjBuf.aBF16, let b = fusedInProjBuf.bBF16 {
                try MetalOps.encodeBF16GEMM(
                    context: context, commandBuffer: command, weights: a,
                    x: pb.hcOut, y: gdnBatch.gdnBatchABuf,
                    rows: vHeads, cols: configuration.hiddenDim, tokenCount: B
                )
                try MetalOps.encodeBF16GEMM(
                    context: context, commandBuffer: command, weights: b,
                    x: pb.hcOut, y: gdnBatch.gdnBatchBBuf,
                    rows: vHeads, cols: configuration.hiddenDim, tokenCount: B
                )
            } else {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: fusedInProjBuf.tiles, tilesOffset: (qkvCount + localV) * rowStride, x: pb.hcOut, y: gdnBatch.gdnBatchABuf,
                    rows: vHeads, cols: configuration.hiddenDim, tokenCount: B
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: fusedInProjBuf.tiles, tilesOffset: (qkvCount + localV + vHeads) * rowStride, x: pb.hcOut,
                    y: gdnBatch.gdnBatchBBuf,
                    rows: vHeads, cols: configuration.hiddenDim, tokenCount: B
                )
            }
            // Single-CB fused GDN batch: all B token steps + GPU blit snapshots (when requested) + batched out_proj!
            let blitSnapshots = (onStepComplete != nil) && (gdnSnapshotRecurrent.count >= B - 1)
            let gdnIdx = DistributedBackendAdditionalState.gdnIndex(layer)
            let recBuf = state.gdnRecurrentStates[gdnIdx]
            let convBuf = state.gdnConvStates[gdnIdx]
            for t in 0..<B {
                try encodeTokenGDNStep(command, t: t)
                if blitSnapshots && t < B - 1 {
                    if let blit = command.makeBlitCommandEncoder() {
                        blit.copy(
                            from: recBuf, sourceOffset: 0, to: gdnSnapshotRecurrent[t][gdnIdx], destinationOffset: 0, size: recBuf.length)
                        blit.copy(
                            from: convBuf, sourceOffset: 0, to: gdnSnapshotConv[t][gdnIdx], destinationOffset: 0, size: convBuf.length)
                        blit.endEncoding()
                    }
                    gdnSnapshotPositions[t][layer] = startPosition + t + 1
                }
            }
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: outProjBuf, x: gdnBatch.gdnBatchGatedBuf, y: pb.output,
                rows: configuration.hiddenDim, cols: localV, tokenCount: B
            )
        }
        additionalState.gdnPositions[layer] += B
        state.currentPosition = max(state.currentPosition, startPosition + B)

        let normSrc = pb.attnNorm.contents().bindMemory(to: Float.self, capacity: B * wide)
        let hcSrc = pb.hcOut.contents().bindMemory(to: Float.self, capacity: B * configuration.hiddenDim)
        let outSrc = pb.output.contents().bindMemory(to: Float.self, capacity: B * configuration.hiddenDim)
        var reads: [DistributedHCRead] = []
        reads.reserveCapacity(B)
        for t in 0..<B {
            let nBase = t * wide
            let normalized = [Float](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float(Float16(normSrc[nBase + i])) }
                count = wide
            }
            let hBase = t * configuration.hiddenDim
            let hcInput = [Float](unsafeUninitializedCapacity: configuration.hiddenDim) { buf, count in
                for i in 0..<configuration.hiddenDim { buf[i] = hcSrc[hBase + i] }
                count = configuration.hiddenDim
            }
            reads.append(DistributedHCRead(input: hcInput, normalized: normalized))
        }
        let flatOut = [Float](unsafeUninitializedCapacity: B * configuration.hiddenDim) { buf, count in
            for i in 0..<(B * configuration.hiddenDim) { buf[i] = Float(Float16(outSrc[i])) }
            count = B * configuration.hiddenDim
        }
        return (reads, flatOut)
    }

    public func hcReadAndQSA(
        layer: Int, position: Int, residual: [Float16]
    ) throws -> (read: DistributedHCRead, localOutput: [Float]) {
        guard layer >= 0, layer < 48, (layer + 1) % 4 == 0 else {
            throw DistributedBackendError.invalidShape("QSA layer")
        }
        guard position >= 0, position < configuration.maxSeqLen else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position)
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard residual.count == wide else { throw DistributedBackendError.invalidShape("HC residual") }
        guard position == additionalState.qsaPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        // QSA uses the full Metal HC path: the ANE hcAttnUp composition drifted
        // QSA scores beyond the frozen `.qsaScore` tolerance, so this path
        // consumes no ANE partition.
        let wideDst = state.wideResidual.contents().bindMemory(to: Float.self, capacity: wide)
        for i in 0..<wide { wideDst[i] = Float(residual[i]) }
        let (output, observation) = try performQSA(
            layer: layer, position: position, input: [],
            fusedHC: (norm: hcNorm, down: hcDown, up: hcUp)
        )
        additionalState.qsaPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        additionalState.lastQSAObservation = observation
        let normSrc = state.normedWide.contents().bindMemory(to: Float.self, capacity: wide)
        let normalized = [Float](unsafeUninitializedCapacity: wide) { buf, count in
            for i in 0..<wide { buf[i] = Float(Float16(normSrc[i])) }
            count = wide
        }
        let hcInput = floats(scratchHCOut, count: configuration.hiddenDim)
        return (DistributedHCRead(input: hcInput, normalized: normalized), output)
    }

    public func hcReadAndQSABatch(
        layer: Int,
        startPosition: Int,
        residuals: [[Float16]],
        onStepComplete: ((_ tokenIndex: Int) -> Void)?
    ) throws -> (reads: [DistributedHCRead], flatLocalOutput: [Float]) {
        let B = residuals.count
        guard B > 0, B <= Self.maxBatchTokens else {
            throw DistributedBackendError.invalidShape("hcReadAndQSABatch batch")
        }
        guard startPosition >= 0, B <= configuration.maxSeqLen,
            startPosition <= configuration.maxSeqLen - B
        else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: startPosition)
        }
        if B == 1 || enableQSAObservation || aneAttentionHCUpAvailable(layer: layer)
            || (startPosition + B) > configuration.indexerBudget
        {
            var reads: [DistributedHCRead] = []
            reads.reserveCapacity(B)
            var flat = [Float](repeating: 0, count: B * configuration.hiddenDim)
            for t in 0..<B {
                let fused = try hcReadAndQSA(layer: layer, position: startPosition + t, residual: residuals[t])
                onStepComplete?(t)
                reads.append(fused.read)
                flat.replaceSubrange((t * configuration.hiddenDim)..<((t + 1) * configuration.hiddenDim), with: fused.localOutput)
            }
            return (reads, flat)
        }
        guard layer >= 0, layer < 48, (layer + 1) % 4 == 0 else {
            throw DistributedBackendError.invalidShape("QSA layer")
        }
        guard startPosition == additionalState.qsaPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: startPosition
            )
        }
        try state.ensureSeqCapacity(startPosition + B, context: context)
        try additionalState.ensureSeqCapacity(startPosition + B, context: context)
        let h = try ensureDecodeQSAHandles(layer: layer)
        let wide = configuration.hcStreams * configuration.hiddenDim
        let D = configuration.hiddenDim
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let fusedRows = localQ + localKV * 2 + iqRows + ikRows
        let kOff = localQ * 4
        let vOff = (localQ + localKV) * 4
        let ikOff = (localQ + localKV * 2 + iqRows) * 4
        let index = layer / 4
        let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim

        let pb = try ensurePrefillBatchScratchBuffers()
        let qkvRows = localQ + localKV * 2
        let isPromotedBF16 = h.fusedInProj.indexQBF16 != nil && h.fusedInProj.indexKBF16 != nil
        let batchQKVStride = isPromotedBF16 ? qkvRows : fusedRows
        let batchFusedBytes = B * batchQKVStride * 4
        let batchAttnBytes = B * localOCols * 4
        let batchFusedBuf =
            batchFusedBytes <= additionalState.qsaFusedInProjOutBuf.length
            ? additionalState.qsaFusedInProjOutBuf
            : try context.makeSharedBuffer(byteCount: batchFusedBytes)
        let batchIKBuf: MTLBuffer? =
            isPromotedBF16
            ? try context.makeSharedBuffer(byteCount: B * ikRows * 4)
            : nil
        let batchAttnBuf =
            batchAttnBytes <= additionalState.qsaAttentionBuf.length
            ? additionalState.qsaAttentionBuf
            : try context.makeSharedBuffer(byteCount: batchAttnBytes)

        let wideDst = pb.wide.contents().bindMemory(to: Float.self, capacity: B * wide)
        for t in 0..<B {
            let row = residuals[t]
            guard row.count == wide else { throw DistributedBackendError.invalidShape("HC residual") }
            let base = t * wide
            for i in 0..<wide { wideDst[base + i] = Float(row[i]) }
        }

        try gpu("qsa.batch_fused") { command in
            try MetalOps.encodeHCGroupedRMSNormBatch(
                context: context, commandBuffer: command,
                wide: pb.wide, gammaBF16: h.attnNorm, out: pb.attnNorm,
                hiddenDim: D, streams: configuration.hcStreams,
                batchSize: B, roundToFP16: true
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: h.attnDown, x: pb.attnNorm, y: pb.down,
                rows: configuration.hcLowRank, cols: wide, tokenCount: B
            )
            try MetalOps.encodeHCSiLUScaleFP16(
                context: context, commandBuffer: command,
                data: pb.down, count: B * configuration.hcLowRank, streams: configuration.hcStreams
            )
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: h.attnUp, x: pb.down, y: pb.mixed,
                rows: wide, cols: configuration.hcLowRank, tokenCount: B
            )
            try MetalOps.encodeHCReadMixFP16Batch(
                context: context, commandBuffer: command,
                normalized: pb.attnNorm, mixed: pb.mixed, out: pb.hcOut,
                hiddenDim: D, streams: configuration.hcStreams, batchSize: B
            )
            if let ik = h.fusedInProj.indexKBF16, let ikOut = batchIKBuf {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: h.fusedInProj.tiles, x: pb.hcOut, y: batchFusedBuf,
                    rows: qkvRows, cols: D, tokenCount: B
                )
                // Short-context keep-all batch (`startPosition + B <= indexerBudget`):
                // `index_q` is completely unused, while `index_k` runs as a single batched BF16 GEMM!
                try MetalOps.encodeBF16GEMM(
                    context: context, commandBuffer: command, weights: ik,
                    x: pb.hcOut, y: ikOut,
                    rows: ikRows, cols: D, tokenCount: B
                )
            } else {
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: command,
                    tiles: h.fusedInProj.tiles, x: pb.hcOut, y: batchFusedBuf,
                    rows: fusedRows, cols: D, tokenCount: B
                )
            }
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            for t in 0..<B {
                let tFusedOff = t * batchQKVStride * 4
                MetalOps.dispatchRoundFP16Inplace(
                    context: context, encoder: enc,
                    buffer: batchFusedBuf, offset: tFusedOff, count: qkvRows
                )
                let pos = startPosition + t
                MetalOps.dispatchQSANormRoPEAndKV8Write(
                    context: context, encoder: enc,
                    queryGate: batchFusedBuf, queryGateOffset: tFusedOff,
                    k: batchFusedBuf, kOffset: tFusedOff + kOff,
                    v: batchFusedBuf, vOffset: tFusedOff + vOff,
                    qNormBF16: h.qNorm, kNormBF16: h.kNorm,
                    kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                    kBiases: additionalState.qsaKBiases[index],
                    vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                    vBiases: additionalState.qsaVBiases[index],
                    numQHeads: configuration.qsaLocalQHeads,
                    numKVHeads: configuration.qsaLocalKVHeads,
                    headDim: configuration.qsaHeadDim,
                    rotaryDim: configuration.qsaRotaryDim, position: pos
                )
                MetalOps.dispatchQSASparseAttentionDecode(
                    context: context, encoder: enc,
                    queryGate: batchFusedBuf, queryGateOffset: tFusedOff,
                    kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                    kBiases: additionalState.qsaKBiases[index],
                    vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                    vBiases: additionalState.qsaVBiases[index],
                    keep: additionalState.qsaKeepAllOnesBuf,
                    out: batchAttnBuf, outOffset: t * localOCols * 4,
                    numQHeads: configuration.qsaLocalQHeads,
                    numKVHeads: configuration.qsaLocalKVHeads,
                    headDim: configuration.qsaHeadDim, visibleKeys: pos + 1,
                    keepAll: true
                )
            }
            enc.endEncoding()
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: command,
                tiles: h.oProj, x: batchAttnBuf, y: pb.output,
                rows: D, cols: localOCols, tokenCount: B
            )
            guard let rEnc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            MetalOps.dispatchRoundFP16Inplace(
                context: context, encoder: rEnc,
                buffer: pb.output, count: B * D
            )
            rEnc.endEncoding()
        }

        let rawBuffer = additionalState.qsaRawIndexKeys[index]
        for t in 0..<B {
            let pos = startPosition + t
            let visible = pos + 1
            let ikPtr: UnsafePointer<Float>
            if let ikOut = batchIKBuf {
                ikPtr = UnsafePointer(ikOut.contents().advanced(by: t * ikRows * 4).bindMemory(to: Float.self, capacity: ikRows))
            } else {
                let tFusedOff = t * fusedRows * 4
                ikPtr = UnsafePointer(batchFusedBuf.contents().advanced(by: tFusedOff + ikOff).bindMemory(to: Float.self, capacity: ikRows))
            }
            let rawDst = rawBuffer.contents()
                .advanced(by: (pos % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2)
                .bindMemory(to: Float16.self, capacity: ikRows)
            for i in 0..<ikRows { rawDst[i] = Float16(ikPtr[i]) }
            let finalized = visible / configuration.indexerCompressRatio
            let rawCount = visible % configuration.indexerCompressRatio
            if rawCount == 0 {
                finalizeQSAIndexerBlock(index: index, block: finalized - 1)
            }
            additionalState.qsaPositions[layer] = pos + 1
            state.currentPosition = max(state.currentPosition, pos + 1)
            onStepComplete?(t)
        }
        additionalState.lastQSAObservation = DistributedQSAObservation(scores: [], selections: [])

        let normPtr = pb.attnNorm.contents().bindMemory(to: Float.self, capacity: B * wide)
        let hcPtr = pb.hcOut.contents().bindMemory(to: Float.self, capacity: B * D)
        let reads: [DistributedHCRead] = (0..<B).map { t in
            let wBase = t * wide
            let dBase = t * D
            let normed = [Float](unsafeUninitializedCapacity: wide) { buf, count in
                for i in 0..<wide { buf[i] = Float(Float16(normPtr[wBase + i])) }
                count = wide
            }
            let inp = [Float](unsafeUninitializedCapacity: D) { buf, count in
                for i in 0..<D { buf[i] = hcPtr[dBase + i] }
                count = D
            }
            return DistributedHCRead(input: inp, normalized: normed)
        }
        return (reads, floats(pb.output, count: B * D))
    }

    public func hcReadAndQSAGPU(
        layer: Int, position: Int,
        pendingMLPWriteLayer: Int? = nil, pendingMOEOutput: [Float]? = nil
    ) throws -> [Float] {
        guard layer >= 0, layer < 48, (layer + 1) % 4 == 0 else {
            throw DistributedBackendError.invalidShape("QSA layer")
        }
        guard position >= 0, position < configuration.maxSeqLen else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position)
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        guard position == additionalState.qsaPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let pendingWrite: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeOutput: [Float])?
        if let prevLayer = pendingMLPWriteLayer, let prevMOE = pendingMOEOutput {
            let prevPref = try hcPrefix(layer: prevLayer, phase: .mlp)
            let injectRecord = try denseWeightBuffer(
                named: prevPref + ".block_inject_weight.weight",
                shape: [UInt64(configuration.hcStreams), UInt64(wide)],
                logicalRange: nil, logicalDimension: 0,
                q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
                label: "pending inject"
            )
            pendingWrite = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeOutput: prevMOE
            )
        } else {
            pendingWrite = nil
        }
        let (output, observation) = try performQSA(
            layer: layer, position: position, input: [],
            fusedHC: (norm: hcNorm, down: hcDown, up: hcUp),
            pendingMLPWrite: pendingWrite
        )
        additionalState.qsaPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        additionalState.lastQSAObservation = observation
        return output
    }

    func ensureDecodeQSAHandles(layer: Int) throws -> DecodeQSAHandles {
        if let cached = additionalState.decodeQSAHandles[layer] { return cached }
        let wide = configuration.hcStreams * configuration.hiddenDim
        let hcPref = try hcPrefix(layer: layer, phase: .attention)
        let hcNorm = try bf16Buffer(named: hcPref + ".hc_norm", shape: [UInt64(wide)], label: "hc_norm")
        let hcDown = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_down.weight",
            shape: [UInt64(configuration.hcLowRank), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: configuration.hcLowRank * (wide / 64) * 68
        )
        let hcUp = try q8WeightBuffer(
            named: hcPref + ".input_mix_weight_up.weight",
            shape: [UInt64(wide), UInt64(configuration.hcLowRank)],
            logicalRange: nil, logicalDimension: 0,
            expectedBytes: wide * (configuration.hcLowRank / 64) * 68
        )
        let prefix = "model.language_model.layers.\(layer).self_attn"
        let globalQHeads = configuration.qsaLocalQHeads * 4
        let fusedInProj = try ensureQSAFusedInProjWeight(layer: layer)
        let qNorm = try bf16Buffer(named: prefix + ".q_norm", shape: [UInt64(configuration.qsaHeadDim)], label: "q_norm")
        let kNorm = try bf16Buffer(named: prefix + ".k_norm", shape: [UInt64(configuration.qsaHeadDim)], label: "k_norm")
        let iqNorm = try bf16Buffer(
            named: prefix + ".indexer.q_layernorm", shape: [UInt64(configuration.indexerHeadDim)], label: "index q norm"
        )
        let ikNorm = try bf16Buffer(
            named: prefix + ".indexer.k_layernorm", shape: [UInt64(configuration.indexerHeadDim)], label: "index k norm"
        )
        let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim
        let oProjBuf = try q8WeightBuffer(
            named: prefix + ".o_proj.weight",
            shape: [UInt64(configuration.hiddenDim), UInt64(globalQHeads * configuration.qsaHeadDim)],
            logicalRange: (UInt64(Int(rank.rawValue) * localOCols), UInt64(localOCols)),
            logicalDimension: 1,
            expectedBytes: configuration.hiddenDim * (localOCols / 64) * 68
        )
        let attnInjectRecord = try denseWeightBuffer(
            named: hcPref + ".block_inject_weight.weight",
            shape: [UInt64(configuration.hcStreams), UInt64(wide)],
            logicalRange: nil, logicalDimension: 0,
            q8ExpectedBytes: configuration.hcStreams * (wide / 64) * 68,
            label: "attn inject"
        )
        let built = DecodeQSAHandles(
            attnNorm: hcNorm, attnDown: hcDown, attnUp: hcUp,
            attnInject: attnInjectRecord.buffer, attnInjectIsBF16: attnInjectRecord.isBF16,
            fusedInProj: fusedInProj, qNorm: qNorm, kNorm: kNorm,
            iqNorm: iqNorm, ikNorm: ikNorm, oProj: oProjBuf
        )
        additionalState.decodeQSAHandles[layer] = built
        return built
    }

    /// Assembles the fused QSA `[q | k | v | index_q | index_k]` projection,
    /// splitting the indexer rows out when the converter promoted them.
    func ensureQSAFusedInProjWeight(layer: Int) throws -> QSAFusedInProjWeight {
        let prefix = "model.language_model.layers.\(layer).self_attn"
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let globalQ = configuration.qsaLocalQHeads * 4 * 2 * configuration.qsaHeadDim
        let globalKV = 2 * configuration.qsaHeadDim
        let kvOffset = UInt64(Int(rank.rawValue / 2) * configuration.qsaHeadDim)
        let rowStride = (configuration.hiddenDim / 64) * 68
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let index = layer / 4
        if let cached = additionalState.qsaFusedInProjWeights[index] { return cached }
        let iqIsBF16 = isBF16Weight(
            named: prefix + ".indexer.index_q_proj.weight", logicalRange: nil, logicalDimension: 0
        )
        let ikIsBF16 = isBF16Weight(
            named: prefix + ".indexer.index_k_proj.weight", logicalRange: nil, logicalDimension: 0
        )
        guard iqIsBF16 == ikIsBF16 else {
            throw DistributedBackendError.unsupported("mixed precision for indexer.index_q/k_proj")
        }
        let q8Rows = localQ + localKV * 2 + (iqIsBF16 ? 0 : iqRows + ikRows)
        let buf = try context.makeImmutableWeightBuffer(byteCount: q8Rows * rowStride)
        let dst = buf.contents()
        var dstOff = 0
        try readQ8SliceIntoBuffer(
            named: prefix + ".q_proj.weight", shape: [UInt64(globalQ), UInt64(configuration.hiddenDim)],
            logicalRange: (UInt64(Int(rank.rawValue) * localQ), UInt64(localQ)), logicalDimension: 0,
            expectedBytes: localQ * rowStride, destination: dst.advanced(by: dstOff)
        )
        dstOff += localQ * rowStride
        try readQ8SliceIntoBuffer(
            named: prefix + ".k_proj.weight", shape: [UInt64(globalKV), UInt64(configuration.hiddenDim)],
            logicalRange: (kvOffset, UInt64(localKV)), logicalDimension: 0,
            expectedBytes: localKV * rowStride, destination: dst.advanced(by: dstOff)
        )
        dstOff += localKV * rowStride
        try readQ8SliceIntoBuffer(
            named: prefix + ".v_proj.weight", shape: [UInt64(globalKV), UInt64(configuration.hiddenDim)],
            logicalRange: (kvOffset, UInt64(localKV)), logicalDimension: 0,
            expectedBytes: localKV * rowStride, destination: dst.advanced(by: dstOff)
        )
        dstOff += localKV * rowStride
        var indexQBF16: MTLBuffer?
        var indexKBF16: MTLBuffer?
        if iqIsBF16 {
            indexQBF16 = try bf16SliceBuffer(
                named: prefix + ".indexer.index_q_proj.weight",
                shape: [UInt64(iqRows), UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0, label: "indexer.index_q_proj"
            )
            indexKBF16 = try bf16SliceBuffer(
                named: prefix + ".indexer.index_k_proj.weight",
                shape: [UInt64(ikRows), UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0, label: "indexer.index_k_proj"
            )
        } else {
            try readQ8SliceIntoBuffer(
                named: prefix + ".indexer.index_q_proj.weight",
                shape: [UInt64(iqRows), UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: iqRows * rowStride, destination: dst.advanced(by: dstOff)
            )
            dstOff += iqRows * rowStride
            try readQ8SliceIntoBuffer(
                named: prefix + ".indexer.index_k_proj.weight",
                shape: [UInt64(ikRows), UInt64(configuration.hiddenDim)],
                logicalRange: nil, logicalDimension: 0,
                expectedBytes: ikRows * rowStride, destination: dst.advanced(by: dstOff)
            )
        }
        let built = QSAFusedInProjWeight(
            tiles: buf, indexQBF16: indexQBF16, indexKBF16: indexKBF16
        )
        additionalState.qsaFusedInProjWeights[index] = built
        return built
    }

    public func makePreEncodedQSACB(
        layer: Int,
        position: Int,
        pendingMLPWriteLayer: Int?,
        pendingMOEBuf: MTLBuffer?
    ) throws -> MTLCommandBuffer? {
        let visible = position + 1
        guard !Self.splitGPUProfileEnabled,
            !enableQSAObservation,
            visible <= configuration.indexerBudget,
            position + 1 <= state.allocatedSeqLen,
            position + 1 <= additionalState.allocatedSeqLen
        else {
            return nil
        }
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let layerU8 = UInt8(truncatingIfNeeded: layer)
        if prof { cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.start, layer: layerU8) }
        defer { if prof { cp.record(op: .gpuAttnEncode, flags: CausalEventFlags.end, layer: layerU8) } }
        let h = try ensureDecodeQSAHandles(layer: layer)
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let prevLayer = pendingMLPWriteLayer, let prevBuf = pendingMOEBuf {
            let injectRecord = try ensureDecodeMLPInjectRecord(layer: prevLayer)
            pendingWriteBuf = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeBuf: prevBuf
            )
        } else {
            pendingWriteBuf = nil
        }
        guard
            let command =
                (Self.gpuProfilingEnabled
                    ? context.commandQueue.makeCommandBuffer()
                    : (context.commandQueue.makeCommandBufferWithUnretainedReferences() ?? context.commandQueue.makeCommandBuffer())),
            let enc = context.makeDecodeComputeEncoder(command)
        else {
            return nil
        }
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let index = layer / 4
        let fusedOut = additionalState.qsaFusedInProjOutBuf
        let kOff = localQ * 4
        let vOff = (localQ + localKV) * 4
        let wide = configuration.hcStreams * configuration.hiddenDim
        let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim
        if let pending = pendingWriteBuf {
            let mlpLogits: MTLBuffer
            if let prevLayer = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevLayer {
                additionalState.mlpInjectPrecomputedLayer = -1
                mlpLogits = scratchMLPInjectLogits
            } else {
                dispatchDenseGEMV(
                    isBF16: pending.injectIsBF16, encoder: enc,
                    weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                    rows: configuration.hcStreams, cols: wide
                )
                mlpLogits = scratchHCLogits
            }
            if MetalContext.useFusedInjectNorm {
                MetalOps.dispatchHCWriteInjectAndRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf, logits: mlpLogits,
                    gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                )
            } else {
                MetalOps.dispatchHCWriteInjectLogits(
                    context: context, encoder: enc,
                    wide: state.wideResidual, blockOut: pending.moeBuf,
                    logits: mlpLogits, hiddenDim: configuration.hiddenDim,
                    streams: configuration.hcStreams
                )
                MetalOps.dispatchHCGroupedRMSNorm(
                    context: context, encoder: enc,
                    wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                    hiddenDim: configuration.hiddenDim, roundToFP16: true
                )
            }
        } else {
            MetalOps.dispatchHCGroupedRMSNorm(
                context: context, encoder: enc,
                wide: state.wideResidual, gammaBF16: h.attnNorm, out: state.normedWide,
                hiddenDim: configuration.hiddenDim, roundToFP16: true
            )
        }
        let fuseAttnSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        MetalOps.dispatchInlineQ8GEMV(
            context: context, encoder: enc,
            tiles: h.attnDown, x: state.normedWide, y: scratchHCDown,
            rows: configuration.hcLowRank, cols: wide,
            hcSiLUStreams: fuseAttnSiLU ? configuration.hcStreams : 0
        )
        if !fuseAttnSiLU {
            MetalOps.dispatchHCSiLUScaleFP16(
                context: context, encoder: enc,
                data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
            )
        }
        if MetalContext.useFusedHCUpMix {
            MetalOps.dispatchHCUpAndReadMixQ8(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown,
                normalized: state.normedWide, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                lowRank: configuration.hcLowRank
            )
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.attnUp, x: scratchHCDown, y: scratchHCMixed,
                rows: wide, cols: configuration.hcLowRank
            )
            MetalOps.dispatchHCReadMixFP16(
                context: context, encoder: enc,
                normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
            )
        }
        dispatchQSAFusedInProjGEMV(
            weights: h.fusedInProj, encoder: enc, x: scratchHCOut, y: fusedOut,
            localQ: localQ, localKV: localKV, iqRows: iqRows, ikRows: ikRows,
            includeIndexQ: false
        )
        MetalOps.dispatchQSANormRoPEAndKV8Write(
            context: context, encoder: enc,
            queryGate: fusedOut, queryGateOffset: 0,
            k: fusedOut, kOffset: kOff,
            v: fusedOut, vOffset: vOff,
            qNormBF16: h.qNorm, kNormBF16: h.kNorm,
            kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
            kBiases: additionalState.qsaKBiases[index],
            vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
            vBiases: additionalState.qsaVBiases[index],
            numQHeads: configuration.qsaLocalQHeads,
            numKVHeads: configuration.qsaLocalKVHeads,
            headDim: configuration.qsaHeadDim,
            rotaryDim: configuration.qsaRotaryDim, position: position
        )
        MetalOps.dispatchQSASparseAttentionDecode(
            context: context, encoder: enc,
            queryGate: fusedOut, queryGateOffset: 0,
            kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
            kBiases: additionalState.qsaKBiases[index],
            vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
            vBiases: additionalState.qsaVBiases[index],
            keep: additionalState.qsaKeepAllOnesBuf, out: additionalState.qsaAttentionBuf,
            numQHeads: configuration.qsaLocalQHeads,
            numKVHeads: configuration.qsaLocalKVHeads,
            headDim: configuration.qsaHeadDim, visibleKeys: visible,
            keepAll: true
        )
        let concurrentTail = MetalContext.useConcurrentEncoders && Self.preAttnInjectEnabled
        if concurrentTail {
            enc.endEncoding()
            guard let tailEnc = context.makeDecodeComputeEncoder(command, concurrent: true) else {
                return nil
            }
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: tailEnc,
                tiles: h.oProj, x: additionalState.qsaAttentionBuf, y: additionalState.qsaOutBuf,
                rows: configuration.hiddenDim, cols: localOCols,
                roundFP16Rows: configuration.hiddenDim
            )
            dispatchDenseGEMV(
                isBF16: h.attnInjectIsBF16, encoder: tailEnc,
                weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                rows: configuration.hcStreams, cols: wide
            )
            tailEnc.endEncoding()
        } else {
            MetalOps.dispatchInlineQ8GEMV(
                context: context, encoder: enc,
                tiles: h.oProj, x: additionalState.qsaAttentionBuf, y: additionalState.qsaOutBuf,
                rows: configuration.hiddenDim, cols: localOCols,
                roundFP16Rows: configuration.hiddenDim
            )
            if Self.preAttnInjectEnabled {
                dispatchDenseGEMV(
                    isBF16: h.attnInjectIsBF16, encoder: enc,
                    weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                    rows: configuration.hcStreams, cols: wide
                )
            }
            enc.endEncoding()
        }
        if Self.preAttnInjectEnabled {
            additionalState.attnInjectPrecomputedLayer = layer
        }
        if Self.commandLabelsEnabled { command.label = "qsa.\(layer)" }
        return command
    }

    public func commitPreEncodedQSAGPUBuffer(
        layer: Int,
        position: Int,
        preEncodedCB: MTLCommandBuffer,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        guard layer >= 0, layer < 48, (layer + 1) % 4 == 0 else {
            throw DistributedBackendError.invalidShape("QSA layer")
        }
        guard position == additionalState.qsaPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let cp = CausalProfiler.shared
        let prof = cp.enabled && cp.currentDecodeToken != 0xFFFF_FFFF
        let layerU8 = UInt8(truncatingIfNeeded: layer)
        let cbID = prof ? context.attachCausalGPUExecutionProbe(preEncodedCB, hwOp: .gpuAttnHWExec, layer: layerU8) : 0
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let ikOff = (localQ + localKV * 2 + iqRows) * 4
        let index = layer / 4
        let visible = position + 1
        let rawBuffer = additionalState.qsaRawIndexKeys[index]
        if Self.useGPUQSAIKCopy {
            guard let ikEncoder = context.makeDecodeComputeEncoder(preEncodedCB) else {
                throw DistributedBackendError.gpuExecutionFailed("qsa_ik_encoder")
            }
            MetalOps.dispatchQSAIKCopyFP16(
                context: context, encoder: ikEncoder,
                src: additionalState.qsaFusedInProjOutBuf, srcOffset: ikOff,
                dst: rawBuffer,
                dstOffset: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2,
                count: ikRows
            )
            ikEncoder.endEncoding()
        }
        if prof { cp.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
        let ok: Bool
        if let whileGPUWaiting {
            ok = try context.commitAndSpinWait(preEncodedCB, whileWaiting: whileGPUWaiting)
        } else {
            ok = context.commitAndSpinWait(preEncodedCB)
        }
        if !ok {
            guard preEncodedCB.status == .completed else {
                throw DistributedBackendError.gpuExecutionFailed(preEncodedCB.error.map(String.init(describing:)) ?? "qsa_pre")
            }
        }
        if prof { cp.record(op: .gpuAttnHostObserved, flags: CausalEventFlags.instant, layer: layerU8, cbID: cbID) }
        if !Self.useGPUQSAIKCopy {
            let ikPtr = additionalState.qsaFusedInProjOutBuf.contents().advanced(by: ikOff).bindMemory(to: Float.self, capacity: ikRows)
            let rawDst = rawBuffer.contents()
                .advanced(by: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2)
                .bindMemory(to: Float16.self, capacity: ikRows)
            for i in 0..<ikRows { rawDst[i] = Float16(ikPtr[i]) }
        }
        let finalized = visible / configuration.indexerCompressRatio
        let rawCount = visible % configuration.indexerCompressRatio
        if rawCount == 0 {
            finalizeQSAIndexerBlock(index: index, block: finalized - 1)
        }
        additionalState.qsaPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        additionalState.lastQSAObservation = DistributedQSAObservation(scores: [], selections: [])
        return additionalState.qsaOutBuf
    }

    public func hcReadAndQSAGPUBuffer(
        layer: Int, position: Int,
        pendingMLPWriteLayer: Int? = nil, pendingMOEBuf: MTLBuffer? = nil,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> MTLBuffer {
        guard layer >= 0, layer < 48, (layer + 1) % 4 == 0 else {
            throw DistributedBackendError.invalidShape("QSA layer")
        }
        guard position == additionalState.qsaPositions[layer] else {
            throw DistributedBackendError.invalidPosition(
                layer: layer, expected: additionalState.qsaPositions[layer], actual: position
            )
        }
        let h = try ensureDecodeQSAHandles(layer: layer)
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let prevLayer = pendingMLPWriteLayer, let prevBuf = pendingMOEBuf {
            let injectRecord = try ensureDecodeMLPInjectRecord(layer: prevLayer)
            pendingWriteBuf = (
                injectWeight: injectRecord.buffer, injectIsBF16: injectRecord.isBF16,
                moeBuf: prevBuf
            )
        } else {
            pendingWriteBuf = nil
        }
        let observation = try performQSAToBuffer(
            layer: layer, position: position, input: [],
            fusedHC: (norm: h.attnNorm, down: h.attnDown, up: h.attnUp),
            pendingMLPWriteLayer: pendingMLPWriteLayer,
            pendingMLPWriteBuf: pendingWriteBuf,
            preResolvedHandles: h,
            whileGPUWaiting: whileGPUWaiting
        )
        additionalState.qsaPositions[layer] += 1
        state.currentPosition = max(state.currentPosition, position + 1)
        additionalState.lastQSAObservation = observation
        return additionalState.qsaOutBuf
    }

    private func performQSA(
        layer: Int, position: Int, input: [Float],
        fusedHC: (norm: MTLBuffer, down: MTLBuffer, up: MTLBuffer)? = nil,
        pendingMLPWrite: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeOutput: [Float])? = nil
    ) throws -> (output: [Float], observation: DistributedQSAObservation) {
        let pendingWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)?
        if let pending = pendingMLPWrite {
            try copy(pending.moeOutput, to: state.blockOut)
            pendingWriteBuf = (
                injectWeight: pending.injectWeight, injectIsBF16: pending.injectIsBF16,
                moeBuf: state.blockOut
            )
        } else {
            pendingWriteBuf = nil
        }
        let observation = try performQSAToBuffer(
            layer: layer, position: position, input: input,
            fusedHC: fusedHC, pendingMLPWriteBuf: pendingWriteBuf
        )
        return (floats(additionalState.qsaOutBuf, count: configuration.hiddenDim), observation)
    }

    private func performQSAToBuffer(
        layer: Int, position: Int, input: [Float],
        fusedHC: (norm: MTLBuffer, down: MTLBuffer, up: MTLBuffer)? = nil,
        pendingMLPWriteLayer: Int? = nil,
        pendingMLPWriteBuf: (injectWeight: MTLBuffer, injectIsBF16: Bool, moeBuf: MTLBuffer)? = nil,
        preResolvedHandles: DecodeQSAHandles? = nil,
        whileGPUWaiting: (() throws -> Void)? = nil
    ) throws -> DistributedQSAObservation {
        try state.ensureSeqCapacity(position + 1, context: context)
        try additionalState.ensureSeqCapacity(position + 1, context: context)
        let h = try preResolvedHandles ?? ensureDecodeQSAHandles(layer: layer)
        let localQ = configuration.qsaLocalQHeads * 2 * configuration.qsaHeadDim
        let localKV = configuration.qsaLocalKVHeads * configuration.qsaHeadDim
        let iqRows = configuration.indexerHeads * configuration.indexerHeadDim
        let ikRows = configuration.indexerHeadDim
        let index = layer / 4
        let fusedInProjBuf = h.fusedInProj
        let qNorm = h.qNorm
        let kNorm = h.kNorm
        let iqNorm = h.iqNorm
        let ikNorm = h.ikNorm
        let fusedOut = additionalState.qsaFusedInProjOutBuf
        let kOff = localQ * 4
        let vOff = (localQ + localKV) * 4
        let iqOff = (localQ + localKV * 2) * 4
        let ikOff = (localQ + localKV * 2 + iqRows) * 4
        let qsaX: MTLBuffer
        if fusedHC != nil {
            qsaX = scratchHCOut
        } else {
            qsaX = try buffer(input.map { Float(Float16($0)) })
        }
        let wide = configuration.hcStreams * configuration.hiddenDim
        let visible = position + 1
        let singleCBQSA = !Self.splitGPUProfileEnabled && !enableQSAObservation && visible <= configuration.indexerBudget
        let localOCols = configuration.qsaLocalQHeads * configuration.qsaHeadDim
        let oProjBuf = h.oProj
        let attention = additionalState.qsaAttentionBuf
        let outBuffer = additionalState.qsaOutBuf
        try gpu("qsa.hc_qkv_kv8", whileWaiting: whileGPUWaiting) { command in
            guard let enc = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            if let pending = pendingMLPWriteBuf {
                let mlpLogits: MTLBuffer
                if let prevLayer = pendingMLPWriteLayer, additionalState.mlpInjectPrecomputedLayer == prevLayer {
                    additionalState.mlpInjectPrecomputedLayer = -1
                    mlpLogits = scratchMLPInjectLogits
                } else {
                    dispatchDenseGEMV(
                        isBF16: pending.injectIsBF16, encoder: enc,
                        weights: pending.injectWeight, x: state.normedWide, y: scratchHCLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                    mlpLogits = scratchHCLogits
                }
                if let hc = fusedHC, MetalContext.useFusedInjectNorm {
                    MetalOps.dispatchHCWriteInjectAndRMSNorm(
                        context: context, encoder: enc,
                        wide: state.wideResidual, blockOut: pending.moeBuf, logits: mlpLogits,
                        gammaBF16: hc.norm, out: state.normedWide,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams, roundToFP16: true
                    )
                } else {
                    MetalOps.dispatchHCWriteInjectLogits(
                        context: context, encoder: enc,
                        wide: state.wideResidual, blockOut: pending.moeBuf,
                        logits: mlpLogits, hiddenDim: configuration.hiddenDim,
                        streams: configuration.hcStreams
                    )
                }
            }
            if let hc = fusedHC {
                if pendingMLPWriteBuf == nil || !MetalContext.useFusedInjectNorm {
                    MetalOps.dispatchHCGroupedRMSNorm(
                        context: context, encoder: enc,
                        wide: state.wideResidual, gammaBF16: hc.norm, out: state.normedWide,
                        hiddenDim: configuration.hiddenDim, roundToFP16: true
                    )
                }
                let fuseAttnSiLU = MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc,
                    tiles: hc.down, x: state.normedWide, y: scratchHCDown,
                    rows: configuration.hcLowRank, cols: wide,
                    hcSiLUStreams: fuseAttnSiLU ? configuration.hcStreams : 0
                )
                if !fuseAttnSiLU {
                    MetalOps.dispatchHCSiLUScaleFP16(
                        context: context, encoder: enc,
                        data: scratchHCDown, count: configuration.hcLowRank, streams: configuration.hcStreams
                    )
                }
                if MetalContext.useFusedHCUpMix {
                    MetalOps.dispatchHCUpAndReadMixQ8(
                        context: context, encoder: enc,
                        tiles: hc.up, x: scratchHCDown,
                        normalized: state.normedWide, out: scratchHCOut,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams,
                        lowRank: configuration.hcLowRank
                    )
                } else {
                    MetalOps.dispatchInlineQ8GEMV(
                        context: context, encoder: enc,
                        tiles: hc.up, x: scratchHCDown, y: scratchHCMixed,
                        rows: wide, cols: configuration.hcLowRank
                    )
                    MetalOps.dispatchHCReadMixFP16(
                        context: context, encoder: enc,
                        normalized: state.normedWide, mixed: scratchHCMixed, out: scratchHCOut,
                        hiddenDim: configuration.hiddenDim, streams: configuration.hcStreams
                    )
                }
            }
            dispatchQSAFusedInProjGEMV(
                weights: fusedInProjBuf, encoder: enc, x: qsaX, y: fusedOut,
                localQ: localQ, localKV: localKV, iqRows: iqRows, ikRows: ikRows,
                includeIndexQ: !singleCBQSA
            )
            MetalOps.dispatchQSANormRoPEAndKV8Write(
                context: context, encoder: enc,
                queryGate: fusedOut, queryGateOffset: 0,
                k: fusedOut, kOffset: kOff,
                v: fusedOut, vOffset: vOff,
                qNormBF16: qNorm, kNormBF16: kNorm,
                kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                kBiases: additionalState.qsaKBiases[index],
                vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                vBiases: additionalState.qsaVBiases[index],
                numQHeads: configuration.qsaLocalQHeads,
                numKVHeads: configuration.qsaLocalKVHeads,
                headDim: configuration.qsaHeadDim,
                rotaryDim: configuration.qsaRotaryDim, position: position
            )
            if singleCBQSA {
                MetalOps.dispatchQSASparseAttentionDecode(
                    context: context, encoder: enc,
                    queryGate: fusedOut, queryGateOffset: 0,
                    kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                    kBiases: additionalState.qsaKBiases[index],
                    vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                    vBiases: additionalState.qsaVBiases[index],
                    keep: additionalState.qsaKeepAllOnesBuf, out: attention,
                    numQHeads: configuration.qsaLocalQHeads,
                    numKVHeads: configuration.qsaLocalKVHeads,
                    headDim: configuration.qsaHeadDim, visibleKeys: visible,
                    keepAll: true
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc,
                    tiles: oProjBuf, x: attention, y: outBuffer,
                    rows: configuration.hiddenDim, cols: localOCols,
                    roundFP16Rows: configuration.hiddenDim
                )
                if Self.preAttnInjectEnabled && fusedHC != nil {
                    dispatchDenseGEMV(
                        isBF16: h.attnInjectIsBF16, encoder: enc,
                        weights: h.attnInject, x: state.normedWide, y: scratchAttnInjectLogits,
                        rows: configuration.hcStreams, cols: wide
                    )
                }
            }
            enc.endEncoding()
            if singleCBQSA && Self.preAttnInjectEnabled && fusedHC != nil {
                additionalState.attnInjectPrecomputedLayer = layer
            }
        }
        let rawBuffer = additionalState.qsaRawIndexKeys[index]
        let ikPtr = fusedOut.contents().advanced(by: ikOff).bindMemory(to: Float.self, capacity: ikRows)
        let rawDst = rawBuffer.contents()
            .advanced(by: (position % configuration.indexerCompressRatio) * configuration.indexerHeadDim * 2)
            .bindMemory(to: Float16.self, capacity: ikRows)
        for i in 0..<ikRows { rawDst[i] = Float16(ikPtr[i]) }
        let finalized = visible / configuration.indexerCompressRatio
        let rawCount = visible % configuration.indexerCompressRatio
        if rawCount == 0 {
            finalizeQSAIndexerBlock(index: index, block: finalized - 1)
        }
        if singleCBQSA {
            return DistributedQSAObservation(scores: [], selections: [])
        }
        let iqPtr = fusedOut.contents().advanced(by: iqOff).bindMemory(to: Float.self, capacity: iqRows)
        let qIdxBuf = additionalState.qsaQIdxFP16Buf
        let qIdxDst = qIdxBuf.contents().bindMemory(to: Float16.self, capacity: iqRows)
        for i in 0..<iqRows { qIdxDst[i] = Float16(iqPtr[i]) }
        let neededScoreBytes = (finalized + (rawCount > 0 ? 1 : 0)) * 4
        let scores =
            neededScoreBytes <= additionalState.qsaScoresScratch.length
            ? additionalState.qsaScoresScratch
            : try context.makeSharedBuffer(byteCount: neededScoreBytes)
        let keep =
            visible <= additionalState.qsaKeepScratch.length
            ? additionalState.qsaKeepScratch
            : try context.makeSharedBuffer(byteCount: visible)
        if Self.splitGPUProfileEnabled {
            try gpu("qsa.sub.pooled_score") { cmd in
                try MetalOps.encodeQSAIndexerPooledScore(
                    context: context, commandBuffer: cmd, qIdx: qIdxBuf,
                    pooledKeys: additionalState.qsaPooledIndexKeys[index], rawCurrentKeys: rawBuffer,
                    qNormBF16: iqNorm, kNormBF16: ikNorm, scores: scores,
                    finalizedBlocks: finalized, rawCount: rawCount, position: position,
                    numHeads: configuration.indexerHeads, headDim: configuration.indexerHeadDim,
                    blockRatio: configuration.indexerCompressRatio
                )
            }
            try gpu("qsa.sub.select") { cmd in
                try MetalOps.encodeQSAIndexerSelect(
                    context: context, commandBuffer: cmd, scores: scores, keep: keep,
                    visibleKeys: visible, budget: configuration.indexerBudget,
                    blockRatio: configuration.indexerCompressRatio
                )
            }
            try gpu("qsa.sub.sparse_attn") { cmd in
                try MetalOps.encodeQSASparseAttentionDecode(
                    context: context, commandBuffer: cmd, queryGate: fusedOut,
                    kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                    kBiases: additionalState.qsaKBiases[index],
                    vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                    vBiases: additionalState.qsaVBiases[index], keep: keep, out: attention,
                    numQHeads: configuration.qsaLocalQHeads, numKVHeads: configuration.qsaLocalKVHeads,
                    headDim: configuration.qsaHeadDim, visibleKeys: visible
                )
            }
            try gpu("qsa.sub.out_proj") { cmd in
                guard let enc = context.makeDecodeComputeEncoder(cmd) else { throw MetalBackendError.encoderCreationFailed }
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: oProjBuf, x: attention, y: outBuffer,
                    rows: configuration.hiddenDim, cols: localOCols
                )
                MetalOps.dispatchRoundFP16Inplace(context: context, encoder: enc, buffer: outBuffer, count: configuration.hiddenDim)
                enc.endEncoding()
            }
        } else {
            try gpu("qsa.score_select_attn_out") { command in
                guard let enc = context.makeDecodeComputeEncoder(command) else {
                    throw MetalBackendError.encoderCreationFailed
                }
                if enableQSAObservation || visible > configuration.indexerBudget {
                    MetalOps.dispatchQSAIndexerPooledScore(
                        context: context, encoder: enc, qIdx: qIdxBuf,
                        pooledKeys: additionalState.qsaPooledIndexKeys[index], rawCurrentKeys: rawBuffer,
                        qNormBF16: iqNorm, kNormBF16: ikNorm, scores: scores,
                        finalizedBlocks: finalized, rawCount: rawCount, position: position,
                        numHeads: configuration.indexerHeads, headDim: configuration.indexerHeadDim,
                        blockRatio: configuration.indexerCompressRatio
                    )
                }
                MetalOps.dispatchQSAIndexerSelect(
                    context: context, encoder: enc, scores: scores, keep: keep,
                    visibleKeys: visible, budget: configuration.indexerBudget,
                    blockRatio: configuration.indexerCompressRatio
                )
                MetalOps.dispatchQSASparseAttentionDecode(
                    context: context, encoder: enc, queryGate: fusedOut, queryGateOffset: 0,
                    kCache: state.qsaKCache[index], kScales: additionalState.qsaKScales[index],
                    kBiases: additionalState.qsaKBiases[index],
                    vCache: state.qsaVCache[index], vScales: additionalState.qsaVScales[index],
                    vBiases: additionalState.qsaVBiases[index], keep: keep, out: attention,
                    numQHeads: configuration.qsaLocalQHeads, numKVHeads: configuration.qsaLocalKVHeads,
                    headDim: configuration.qsaHeadDim, visibleKeys: visible
                )
                MetalOps.dispatchInlineQ8GEMV(
                    context: context, encoder: enc, tiles: oProjBuf, x: attention, y: outBuffer,
                    rows: configuration.hiddenDim, cols: localOCols
                )
                MetalOps.dispatchRoundFP16Inplace(
                    context: context, encoder: enc, buffer: outBuffer, count: configuration.hiddenDim
                )
                enc.endEncoding()
            }
        }
        if !enableQSAObservation {
            return DistributedQSAObservation(scores: [], selections: [])
        }
        let scoreCount = finalized + (rawCount > 0 ? 1 : 0)
        let keepBytes = keep.contents().bindMemory(to: UInt8.self, capacity: visible)
        let selections = (0..<visible).filter { keepBytes[$0] != 0 }
        return DistributedQSAObservation(scores: floats(scores, count: scoreCount), selections: selections)
    }

    private func finalizeQSAIndexerBlock(index: Int, block: Int) {
        let dim = configuration.indexerHeadDim, ratio = configuration.indexerCompressRatio
        let raw = additionalState.qsaRawIndexKeys[index].contents().bindMemory(to: Float16.self, capacity: ratio * dim)
        var pooled = [Float16](repeating: 0, count: dim)
        for column in 0..<dim {
            var sum: Float = 0
            for row in 0..<ratio { sum += Float(raw[row * dim + column]) }
            pooled[column] = Float16(sum / Float(ratio))
        }
        let destination = additionalState.qsaPooledIndexKeys[index].contents().advanced(by: block * dim * 2)
        _ = pooled.withUnsafeBytes { memcpy(destination, $0.baseAddress, $0.count) }
    }

    static func computeBaselineGDNDecayBeta(
        a: MTLBuffer, b: MTLBuffer, aLogBF16: MTLBuffer, dtBiasBF16: MTLBuffer,
        decay: MTLBuffer, beta: MTLBuffer, valueHeads: Int
    ) {
        let aValues = a.contents().bindMemory(to: Float.self, capacity: valueHeads)
        let bValues = b.contents().bindMemory(to: Float.self, capacity: valueHeads)
        let aLog = aLogBF16.contents().bindMemory(to: UInt16.self, capacity: valueHeads)
        let dtBias = dtBiasBF16.contents().bindMemory(to: UInt16.self, capacity: valueHeads)
        let decayOut = decay.contents().bindMemory(to: Float.self, capacity: valueHeads)
        let betaOut = beta.contents().bindMemory(to: Float.self, capacity: valueHeads)
        for head in 0..<valueHeads {
            let av = Float(Float16(aValues[head]))
            let bv = Float(Float16(bValues[head]))
            let x = av + BF16.toFloat(dtBias[head])
            let softplus = x > 20 ? x : log(1 + exp(x))
            decayOut[head] = exp(-exp(BF16.toFloat(aLog[head])) * softplus)
            betaOut[head] = 1 / (1 + exp(-bv))
        }
    }

    private func gdnNormalize(_ values: inout [Float], heads: Int, scale: Float) {
        let dim = configuration.gdnKeyDim
        for head in 0..<heads {
            let base = head * dim
            let sum = (0..<dim).reduce(Float(0)) { $0 + values[base + $1] * values[base + $1] }
            let rms = 1 / sqrt(sum / Float(dim) + 1e-6)
            for column in 0..<dim {
                values[base + column] = Float(Float16(values[base + column] * rms * scale))
            }
        }
    }

    private func bf16Shard(named name: String, count: Int, offset: Int, length: Int) throws -> [Float] {
        let placement = try placement(
            named: name, shape: [UInt64(count)],
            logicalRange: (UInt64(offset), UInt64(length)), logicalDimension: 0
        )
        let bytes = try cachedShardData(placement: placement, byteCount: length * 2)
        return (0..<length).map {
            BF16.toFloat(UInt16(bytes[$0 * 2]) | UInt16(bytes[$0 * 2 + 1]) << 8)
        }
    }

    private func pleRows(token: Int, previousTokens: [Int]) throws -> [Int] {
        let constants = configuration.pleConstants
        guard token >= 0, constants.ngramSize == 3,
            constants.offsets.count == 16, constants.vocabularySizes.count == 16,
            constants.layerMultipliers.count == 3
        else { throw DistributedBackendError.invalidPlacement("PLE constants") }
        var context = [token] + previousTokens.suffix(2).reversed()
        context.append(contentsOf: repeatElement(constants.eosTokenID, count: 3 - context.count))
        var resolved = [Int](repeating: constants.eosTokenID, count: 3)
        resolved[0] = token
        var cut = false
        for slot in 1..<3 {
            let value = cut ? -1 : context[slot]
            cut = cut || value < 0 || value == constants.eosTokenID
            resolved[slot] = cut ? constants.eosTokenID : value
        }
        let terms = resolved.indices.map {
            UInt64(bitPattern: Int64(resolved[$0])) &* UInt64(bitPattern: constants.layerMultipliers[$0])
        }
        var rows: [Int] = []
        for order in 2...3 {
            var mixed = terms[0]
            for slot in 1..<order { mixed ^= terms[slot] }
            let base = (order - 2) * 8
            for head in 0..<8 {
                rows.append(Int(mixed % constants.vocabularySizes[base + head] + constants.offsets[base + head]))
            }
        }
        return rows
    }

    private func readPLERow(_ row: Int) throws -> [Float16] {
        let candidates = manifestPlacements(named: "ngram_table").filter {
            guard let range = $0.logicalRange else { return false }
            return row >= 0 && UInt64(row) >= range.offset && UInt64(row) < range.end
        }
        guard let placement = candidates.first, candidates.count == 1,
            placement.shape.dimensions.count == 2,
            placement.shape.dimensions[1] == UInt64(configuration.pleHeadDim),
            let range = placement.logicalRange
        else { throw DistributedBackendError.missingPlacement("ngram_table row \(row)") }
        let rowBytes = configuration.pleHeadDim * 2
        let bytes = try readData(
            placement: placement, offset: (UInt64(row) - range.offset) * UInt64(rowBytes),
            byteCount: rowBytes
        )
        return (0..<configuration.pleHeadDim).map {
            Float16(bitPattern: UInt16(bytes[$0 * 2]) | UInt16(bytes[$0 * 2 + 1]) << 8)
        }
    }
}
