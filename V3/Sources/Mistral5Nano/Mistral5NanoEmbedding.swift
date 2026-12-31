import Foundation
import MetalBackend
import Package

public struct Mistral5NanoEmbeddingWeights: Sendable {
    public let weightBF16: Data
    public let localStart: Int
    public let localRows: Int
    public let totalVocabularyRows: Int

    public init(
        weightBF16: Data,
        localStart: Int,
        localRows: Int,
        totalVocabularyRows: Int = Mistral5NanoModelGeometry.vocabularySize
    ) {
        self.weightBF16 = weightBF16
        self.localStart = localStart
        self.localRows = localRows
        self.totalVocabularyRows = max(localStart + localRows, totalVocabularyRows)
    }
}

/// Vocab-parallel embedding lookup for one rank. Valid tokens outside the local
/// vocabulary shard produce a zero vector (for cross-rank all-reduce); negative or
/// out-of-vocabulary tokens (`>= totalVocabularyRows`) fail closed.
public enum Mistral5NanoEmbedding {
    public static func localEmbedding(
        token: Int, weights: Mistral5NanoEmbeddingWeights
    ) throws -> [Float] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard weights.weightBF16.count == weights.localRows * hidden * 2,
            weights.localRows > 0
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid embedding weight buffer")
        }
        guard token >= 0, token < weights.totalVocabularyRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "token id \(token) out of vocabulary range 0..<\(weights.totalVocabularyRows)")
        }
        guard token >= weights.localStart,
            token < weights.localStart + weights.localRows
        else {
            return [Float](repeating: 0, count: hidden)
        }
        let row = token - weights.localStart
        let offset = row * hidden * 2
        return (0..<hidden).map { column in
            BF16.toFloat(weights.weightBF16.withUnsafeBytes {
                $0.loadUnaligned(
                    fromByteOffset: offset + column * 2, as: UInt16.self)
            })
        }
    }
}

public enum Mistral5NanoResidualInitialization {
    public static func initialStreams(embeddingBF16: Data) throws -> Data {
        let hiddenBytes = Mistral5NanoModelGeometry.hiddenSize * 2
        guard embeddingBF16.count == hiddenBytes else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "embedding must have 3072 BF16 values")
        }
        var streams = Data()
        streams.reserveCapacity(
            hiddenBytes * Mistral5NanoModelGeometry.wideResidualStreams)
        for _ in 0..<Mistral5NanoModelGeometry.wideResidualStreams {
            streams.append(embeddingBF16)
        }
        return streams
    }
}
