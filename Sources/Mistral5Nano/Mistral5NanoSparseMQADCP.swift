import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoSparseMQADCPStage: Sendable {
    public let position: Int
    public let attentionQuery: [Float]
    public let candidates: [Mistral5NanoIndexerCandidate]
}

/// Rank-local sparse-MQA state for the token-interleaved DCP layout.
///
/// `stage` must be called for every global position on every rank. Only the
/// owning rank (`position % world == rank`) appends the indexer key and K/V
/// row. Each rank returns its local indexer candidates; the caller merges them
/// across ranks, then calls `finalize` with the merged global top-k.
public final class Mistral5NanoSparseMQADCP {
    public let rank: Int
    public let worldSize: Int
    private let indexer: Mistral5NanoIndexer
    private let attention: Mistral5NanoSparseAttention
    private let indexerKeys: Mistral5NanoIndexerKeyStorage
    private let commandQueue: MTLCommandQueue
    private let bf16Round: Mistral5NanoBF16RoundKernel
    private var localKeyCount = 0
    private var nextPosition = 0

    public init(
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize,
        context: MetalContext? = nil,
        kvStorage: (any Mistral5NanoKVCacheStorage)? = nil,
        maxIndexerRows: Int? = nil
    ) throws {
        guard rank >= 0, rank < worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP rank")
        }
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.rank = rank
        self.worldSize = worldSize
        self.indexer = try Mistral5NanoIndexer(context: resolved)
        self.attention = try Mistral5NanoSparseAttention(
            context: resolved, kvStorage: kvStorage)
        self.indexerKeys = try Mistral5NanoIndexerKeyStorage(
            device: resolved.device,
            maximumRows: maxIndexerRows
                ?? (Mistral5NanoModelGeometry.contextLength / worldSize),
            initialCapacity: 1024)
        self.commandQueue = resolved.commandQueue
        self.bf16Round = try Mistral5NanoBF16RoundKernel(context: resolved)
    }

    public func reset() {
        indexerKeys.reset()
        localKeyCount = 0
        nextPosition = 0
        attention.reset()
    }

    public func seedContextForAudit(position: Int) throws {
        guard position >= 0,
            position < Mistral5NanoModelGeometry.contextLength
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "audit context position is out of range")
        }
        let ownedRows = position > rank
            ? (position - 1 - rank) / worldSize + 1
            : 0
        while indexerKeys.count < ownedRows {
            _ = try indexerKeys.reserveSlot()
        }
        memset(
            indexerKeys.bf16Buffer.contents(), 0,
            indexerKeys.maximumRows * 128 * 2)
        localKeyCount = ownedRows
        nextPosition = position
        try attention.setRowsForAudit(ownedRows)
    }

    public func stage(
        input: [Float], position: Int, topK: Int,
        weights: Mistral5NanoSparseMQAWeights,
        allVisible: Bool = false
    ) throws -> Mistral5NanoSparseMQADCPStage {
        guard position == nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP sparse-MQA positions must be processed sequentially")
        }
        guard topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("DCP sparse-MQA top-k must be positive")
        }
        nextPosition += 1
        guard let command = commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create sparse stage command")
        }
        let projectionBuffers = try attention.encodeProject(
            input: input, weights: weights.attention, command: command)
        let preparedBuffers = allVisible
            ? nil
            : try indexer.encodePrepare(
                hidden: input, weights: weights.indexer, command: command)
        let owns = Mistral5NanoDCP.owns(
            position: position, rank: rank, worldSize: worldSize)
        var keyBuffer: MTLBuffer?
        if owns {
            if let preparedKey = preparedBuffers?.key {
                keyBuffer = preparedKey
            } else {
                keyBuffer = try indexer.encodeKey(
                    hidden: input, weights: weights.indexer, command: command)
            }
            let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                of: position, worldSize: worldSize)
            guard expectedLocalIndex == localKeyCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "DCP local index sequence is inconsistent")
            }
            let row = try indexerKeys.reserveSlot()
            try bf16Round.encodePack(
                input: keyBuffer!, output: indexerKeys.bf16Buffer,
                outputOffset: row * 128 * 2, count: 128, command: command)
        }
        let candidateBuffers: (scores: MTLBuffer, keep: MTLBuffer)?
        if let preparedBuffers, indexerKeys.count > 0 {
            candidateBuffers = try indexer.encodeCandidates(
                query: preparedBuffers.query,
                weights: preparedBuffers.weights,
                keyBuffer: indexerKeys.bf16Buffer,
                keyCount: indexerKeys.count, topK: topK, command: command)
        } else {
            candidateBuffers = nil
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "sparse stage command failed")
        }
        let projection = attention.finalizeProjection(
            query: projectionBuffers.query,
            key: projectionBuffers.key,
            value: projectionBuffers.value)
        if owns {
            localKeyCount += 1
            try attention.appendKeyValue(
                key: projection.key, value: projection.value)
        }
        let candidates: [Mistral5NanoIndexerCandidate]
        if let candidateBuffers {
            candidates = try indexer.readCandidates(
                scores: candidateBuffers.scores, keep: candidateBuffers.keep,
                keyCount: indexerKeys.count, topK: topK,
                rank: rank, worldSize: worldSize)
        } else {
            candidates = []
        }
        return Mistral5NanoSparseMQADCPStage(
            position: position, attentionQuery: projection.query,
            candidates: candidates)
    }

    public func finalize(
        stage: Mistral5NanoSparseMQADCPStage,
        globalTopK: [Int], allQueries: [Float]
    ) throws -> Mistral5NanoSparsePartial {
        guard allQueries.count == worldSize * 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP query gather must contain all rank query heads")
        }
        let localIndices = Mistral5NanoDCP.localize(
            globalTopK, rank: rank, worldSize: worldSize)
        return try attention.partialAttention(
            query: allQueries, localIndices: localIndices,
            headCount: worldSize * 4)
    }

    public func applyOutputProjection(
        attended: [Float], weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Float] {
        guard attended.count == worldSize * 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP attention output must contain all rank heads")
        }
        let start = rank * 1024
        return try attention.applyOutputProjection(
            attended: Array(attended[start..<(start + 1024)]),
            weights: weights.attention)
    }

}
