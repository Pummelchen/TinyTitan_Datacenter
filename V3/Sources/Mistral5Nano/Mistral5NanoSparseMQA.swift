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
/// Bounded to `maximumTokens` (default `131,072`) so test/reference callers cannot grow heap `Data` unboundedly (`NB-132`).
public final class Mistral5NanoSparseMQA {
    public let maximumTokens: Int
    private let indexer: Mistral5NanoIndexer
    private let attention: Mistral5NanoSparseAttention
    private var indexerKeyCache = Data()
    private var tokenCount = 0

    public init(context: MetalContext? = nil, maximumTokens: Int = 131_072) throws {
        guard maximumTokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse-MQA maximumTokens must be positive")
        }
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.maximumTokens = maximumTokens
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
        guard tokenCount < maximumTokens else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse-MQA reached maximumTokens (\(maximumTokens))")
        }
        let prepared = try indexer.prepare(
            hidden: input, weights: weights.indexer)
        appendIndexerKey(prepared.key)
        tokenCount += 1
        do {
            let effectiveTopK = min(topK, tokenCount)
            let indices = try indexer.selectTopK(
                query: prepared.query, weights: prepared.weights,
                keyCacheBF16: indexerKeyCache, keyCount: tokenCount,
                topK: effectiveTopK)
            return try attention.appendAndAttend(
                input: input, topKIndices: indices, weights: weights.attention)
        } catch {
            tokenCount -= 1
            let keepBytes = tokenCount * Mistral5NanoIndexerKeyStorage.keyColumns * 2
            if indexerKeyCache.count > keepBytes {
                indexerKeyCache.removeSubrange(keepBytes..<indexerKeyCache.count)
            }
            throw error
        }
    }

    private func appendIndexerKey(_ key: [Float]) {
        let bits = key.map { BF16.fromFloat($0) }
        bits.withUnsafeBytes { indexerKeyCache.append(contentsOf: $0) }
    }
}
