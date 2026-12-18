import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoDCPIntegrationTests: XCTestCase {
    func testDCPShardedSparseMQAMatchesFullSequence() throws {
        let context: MetalContext
        let reference: Mistral5NanoSparseMQA
        let ranks: [Mistral5NanoSparseMQADCP]
        do {
            context = try MetalContext()
            reference = try Mistral5NanoSparseMQA(context: context)
            ranks = try (0..<4).map { rank in
                try Mistral5NanoSparseMQADCP(
                    rank: rank, worldSize: 4, context: context)
            }
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let weights = makeWeights()
        for token in 0..<4 {
            let input = makeValues(
                count: 3072, multiplier: 29 + token, modulus: 103,
                divisor: 51, offset: 51)
            let expected = try reference.appendAndAttend(
                input: input, topK: 2, weights: weights)
            var stages: [Mistral5NanoSparseMQADCPStage] = []
            for rank in ranks {
                stages.append(try rank.stage(
                    input: input, position: token, topK: 2, weights: weights))
            }
            let merged = try Mistral5NanoTopKMerge.merge(
                stages.map(\.candidates), topK: 2)
            let partials = try zip(ranks, stages).map { rank, stage in
                try rank.finalize(stage: stage, globalTopK: merged)
            }
            let combined = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse), headDim: 256)
            let actual = try ranks[0].applyOutputProjection(
                attended: combined, weights: weights)
            for index in 0..<3072 {
                XCTAssertEqual(
                    actual[index], expected[index],
                    accuracy: max(0.002, abs(expected[index]) * 0.02),
                    "token \(token) element \(index)")
            }
        }
    }

    private struct BF16Vector {
        let data: Data
        let bits: [UInt16]
    }

    private func makeWeights() -> Mistral5NanoSparseMQAWeights {
        Mistral5NanoSparseMQAWeights(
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
