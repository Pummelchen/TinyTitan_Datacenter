import Foundation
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
    private var indexerKeyCache = Data()
    private var localKeyCount = 0
    private var nextPosition = 0

    public init(
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize,
        context: MetalContext? = nil,
        kvStorage: (any Mistral5NanoKVCacheStorage)? = nil
    ) throws {
        guard rank >= 0, rank < worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP rank")
        }
        self.rank = rank
        self.worldSize = worldSize
        self.indexer = try Mistral5NanoIndexer(context: context)
        self.attention = try Mistral5NanoSparseAttention(
            context: context, kvStorage: kvStorage)
    }

    public func reset() {
        indexerKeyCache = Data()
        localKeyCount = 0
        nextPosition = 0
        attention.reset()
    }

    public func stage(
        input: [Float], position: Int, topK: Int,
        weights: Mistral5NanoSparseMQAWeights
    ) throws -> Mistral5NanoSparseMQADCPStage {
        guard position == nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP sparse-MQA positions must be processed sequentially")
        }
        guard topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("DCP sparse-MQA top-k must be positive")
        }
        nextPosition += 1
        let prepared = try indexer.prepare(
            hidden: input, weights: weights.indexer)
        let projection = try attention.project(
            input: input, weights: weights.attention)
        if Mistral5NanoDCP.owns(
            position: position, rank: rank, worldSize: worldSize)
        {
            let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                of: position, worldSize: worldSize)
            guard expectedLocalIndex == localKeyCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "DCP local index sequence is inconsistent")
            }
            appendIndexerKey(prepared.key)
            localKeyCount += 1
            try attention.appendKeyValue(
                key: projection.key, value: projection.value)
        }
        let candidates = try indexer.localCandidates(
            query: prepared.query, weights: prepared.weights,
            keyCacheBF16: indexerKeyCache, keyCount: localKeyCount,
            topK: topK, rank: rank, worldSize: worldSize)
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

    private func appendIndexerKey(_ key: [Float]) {
        let bits = key.map { BF16.fromFloat($0) }
        bits.withUnsafeBytes { indexerKeyCache.append(contentsOf: $0) }
    }
}
