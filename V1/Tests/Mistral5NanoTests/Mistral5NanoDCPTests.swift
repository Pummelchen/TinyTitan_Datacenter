import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoDCPTests: XCTestCase {
    func testIndexOwnerAndLocalIndex() {
        XCTAssertEqual(Mistral5NanoDCP.owningRank(of: 9), 1)
        XCTAssertEqual(Mistral5NanoDCP.localIndex(of: 9), 2)
        XCTAssertEqual(Mistral5NanoDCP.globalPosition(localIndex: 2, rank: 1), 9)
        XCTAssertEqual(
            Mistral5NanoDCP.localize([0, 1, 2, 3, 8, 9, 10, 11], rank: 1),
            [0, 2])
    }

    func testDCPIndexerCandidatesMergeToFullTopK() throws {
        let indexer: Mistral5NanoIndexer
        do {
            indexer = try Mistral5NanoIndexer()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let weights = Mistral5NanoIndexerWeights(
            qInputNormWeight: makeBF16(count: 3072, seed: 1, base: 1).data,
            qInputNormBias: makeBF16(count: 3072, seed: 2).data,
            wqB: makeBF16(count: 512 * 3072, seed: 3).data,
            wk: makeBF16(count: 128 * 3072, seed: 4).data,
            kNormWeight: makeBF16(count: 128, seed: 5, base: 1).data,
            kNormBias: makeBF16(count: 128, seed: 6).data,
            weightsProj: makeBF16(count: 4 * 3072, seed: 7).data)
        let hidden = makeValues(
            count: 3072, multiplier: 29, modulus: 103, divisor: 51, offset: 51)
        let prepared = try indexer.prepare(hidden: hidden, weights: weights)
        let totalKeys = 4096
        let fullBits = makeKeyCacheBits(count: totalKeys)
        let fullCache = fullBits.withUnsafeBytes { Data($0) }
        let fullTopK = try indexer.selectTopK(
            query: prepared.query, weights: prepared.weights,
            keyCacheBF16: fullCache, keyCount: totalKeys, topK: 2048)

        var candidateLists: [[Mistral5NanoIndexerCandidate]] = []
        for rank in 0..<4 {
            var localBits: [UInt16] = []
            localBits.reserveCapacity((totalKeys / 4) * 128)
            for position in stride(from: rank, to: totalKeys, by: 4) {
                let base = position * 128
                localBits.append(contentsOf: fullBits[base..<(base + 128)])
            }
            let localCache = localBits.withUnsafeBytes { Data($0) }
            let candidates = try indexer.localCandidates(
                query: prepared.query, weights: prepared.weights,
                keyCacheBF16: localCache, keyCount: totalKeys / 4,
                topK: 2048, rank: rank)
            XCTAssertEqual(candidates.count, totalKeys / 4)
            candidateLists.append(candidates)
        }
        let merged = try Mistral5NanoTopKMerge.merge(candidateLists, topK: 2048)
        XCTAssertEqual(merged, fullTopK)
    }

    func testLSECombineMatchesDirectSoftmax() throws {
        let headDim = 2
        let rank0Output: [Float] = [1, 2, 3, 4]
        let rank1Output: [Float] = [5, 6, 7, 8]
        let lse0: [Float] = [1.0, -Float.infinity]
        let lse1: [Float] = [2.0, 0.0]
        let combined = try Mistral5NanoLSECombine.combine(
            outputs: [rank0Output, rank1Output],
            lseValues: [lse0, lse1], headDim: headDim)
        let w0: Float = 1.0 / (1.0 + exp(1.0))
        let w1: Float = 1.0 - w0
        XCTAssertEqual(combined[0], w0 * 1 + w1 * 5, accuracy: 1e-6)
        XCTAssertEqual(combined[1], w0 * 2 + w1 * 6, accuracy: 1e-6)
        XCTAssertEqual(combined[2], 7, accuracy: 1e-6)
        XCTAssertEqual(combined[3], 8, accuracy: 1e-6)
    }

    private struct BF16Vector {
        let data: Data
        let bits: [UInt16]
    }

    private func makeBF16(
        count: Int, seed: Int, base: Float = 0
    ) -> BF16Vector {
        var bits = [UInt16](repeating: 0, count: count)
        for index in 0..<count {
            let integer = (index * (37 + seed * 2) + seed * 17) % 2001 - 1000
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

    private func makeKeyCacheBits(count: Int) -> [UInt16] {
        (0..<(count * 128)).map { index in
            let integer = (index * 37 + 7) % 2001 - 1000
            return BF16.fromFloat(Float(integer) / 100_000.0)
        }
    }
}
