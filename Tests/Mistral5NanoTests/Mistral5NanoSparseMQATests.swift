import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoSparseMQATests: XCTestCase {
    func testSparseMQAIndexerAndAttentionComposition() throws {
        let mqa: Mistral5NanoSparseMQA
        let referenceIndexer: Mistral5NanoIndexer
        let referenceAttention: Mistral5NanoSparseAttention
        do {
            mqa = try Mistral5NanoSparseMQA()
            referenceIndexer = try Mistral5NanoIndexer()
            referenceAttention = try Mistral5NanoSparseAttention()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let weights = Mistral5NanoSparseMQAWeights(
            attention: Mistral5NanoSparseAttentionWeights(
                wq: makeWeight(rows: 1024, columns: 3072, seed: 1).data,
                wk: makeWeight(rows: 256, columns: 3072, seed: 2).data,
                wv: makeWeight(rows: 256, columns: 3072, seed: 3).data,
                wo: makeWeight(rows: 3072, columns: 1024, seed: 4).data),
            indexer: Mistral5NanoIndexerWeights(
                qInputNormWeight: makeBF16(count: 3072, seed: 5, base: 1).data,
                qInputNormBias: makeBF16(count: 3072, seed: 6).data,
                wqB: makeBF16(count: 512 * 3072, seed: 7).data,
                wk: makeBF16(count: 128 * 3072, seed: 8).data,
                kNormWeight: makeBF16(count: 128, seed: 9, base: 1).data,
                kNormBias: makeBF16(count: 128, seed: 10).data,
                weightsProj: makeBF16(count: 4 * 3072, seed: 11).data))

        var indexerKeys = Data()
        var keyCount = 0
        let tokenCount = 4
        let topK = 2
        for token in 0..<tokenCount {
            let input = makeValues(
                count: 3072, multiplier: 29 + token, modulus: 103,
                divisor: 51, offset: 51)
            let gpu = try mqa.appendAndAttend(
                input: input, topK: topK, weights: weights)
            let prepared = try referenceIndexer.prepare(
                hidden: input, weights: weights.indexer)
            let bits = prepared.key.map { BF16.fromFloat($0) }
            bits.withUnsafeBytes { indexerKeys.append(contentsOf: $0) }
            keyCount += 1
            let indices = try referenceIndexer.selectTopK(
                query: prepared.query, weights: prepared.weights,
                keyCacheBF16: indexerKeys, keyCount: keyCount,
                topK: min(topK, keyCount))
            let expected = try referenceAttention.appendAndAttend(
                input: input, topKIndices: indices,
                weights: weights.attention)
            XCTAssertEqual(gpu, expected, "token \(token)")
        }
    }

    private struct BF16Vector {
        let data: Data
        let bits: [UInt16]
    }

    private func makeWeight(
        rows: Int, columns: Int, seed: Int
    ) -> BF16Vector {
        makeBF16(count: rows * columns, seed: seed)
    }

    private func makeBF16(
        count: Int, seed: Int, base: Float = 0
    ) -> BF16Vector {
        var bits = [UInt16](repeating: 0, count: count)
        for index in 0..<count {
            let integer = (index * (47 + seed * 2) + seed * 23) % 2001 - 1000
            bits[index] = BF16.fromFloat(base + Float(integer) / 100_000.0)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return BF16Vector(data: data, bits: bits)
    }

    private func makeValues(
        count: Int, multiplier: Int, modulus: Int, divisor: Float, offset: Int
    ) -> [Float] {
        (0..<count).map { index in
            let integer = (index * multiplier) % modulus - offset
            return Float(integer) / divisor
        }
    }
}
