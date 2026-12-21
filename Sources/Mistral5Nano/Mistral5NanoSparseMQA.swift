import Foundation
import MetalBackend
import Package

public struct Mistral5NanoSparseMQAWeights: Sendable {
    public let attention: Mistral5NanoSparseAttentionWeights
    public let indexer: Mistral5NanoIndexerWeights

    public init(
        attention: Mistral5NanoSparseAttentionWeights,
        indexer: Mistral5NanoIndexerWeights
    ) {
        self.attention = attention
        self.indexer = indexer
    }
}

/// Local sparse-MQA layer: indexer cache/query → exact top-k → sparse attention.
public final class Mistral5NanoSparseMQA {
    private let indexer: Mistral5NanoIndexer
    private let attention: Mistral5NanoSparseAttention
    private var indexerKeyCache = Data()
    private var tokenCount = 0

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.indexer = try Mistral5NanoIndexer(context: resolved)
        self.attention = try Mistral5NanoSparseAttention(context: resolved)
    }

    public func reset() {
        indexerKeyCache = Data()
        tokenCount = 0
        attention.reset()
    }

    public func appendAndAttend(
        input: [Float], topK: Int = 2048,
        weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Float] {
        guard topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse-MQA top-k must be positive")
        }
        let prepared = try indexer.prepare(
            hidden: input, weights: weights.indexer)
        appendIndexerKey(prepared.key)
        tokenCount += 1
        let effectiveTopK = min(topK, tokenCount)
        let indices = try indexer.selectTopK(
            query: prepared.query, weights: prepared.weights,
            keyCacheBF16: indexerKeyCache, keyCount: tokenCount,
            topK: effectiveTopK)
        return try attention.appendAndAttend(
            input: input, topKIndices: indices, weights: weights.attention)
    }

    private func appendIndexerKey(_ key: [Float]) {
        let bits = key.map { BF16.fromFloat($0) }
        bits.withUnsafeBytes { indexerKeyCache.append(contentsOf: $0) }
    }
}
