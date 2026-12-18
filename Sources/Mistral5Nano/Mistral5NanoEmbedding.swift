import Foundation
import MetalBackend
import Package

public struct Mistral5NanoEmbeddingWeights: Sendable {
    public let weightBF16: Data
    public let localStart: Int
    public let localRows: Int

    public init(weightBF16: Data, localStart: Int, localRows: Int) {
        self.weightBF16 = weightBF16
        self.localStart = localStart
        self.localRows = localRows
    }
}

/// Vocab-parallel embedding lookup for one rank. Tokens outside the local
/// vocabulary produce a zero vector; the caller must all-reduce embedding
/// vectors across ranks.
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
