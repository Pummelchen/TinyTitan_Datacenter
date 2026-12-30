import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class Batch8ModelStubCollectives: Mistral5NanoCollectives {
    let rank: Int
    let worldSize: Int
    init(rank: Int, worldSize: Int) {
        self.rank = rank
        self.worldSize = worldSize
    }
    func allReduce(
        _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
    ) throws -> [Float] { values }
    func allGatherQueries(_ local: [Float]) throws -> [Float] {
        Array(repeating: local, count: worldSize).flatMap { $0 }
    }
    func globalIndexerTopK(
        _ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int
    ) throws -> [Int] {
        try Mistral5NanoTopKMerge.merge([localCandidates], topK: topK)
    }
    func allGatherSparsePartials(
        _ local: Mistral5NanoSparsePartial
    ) throws -> [Mistral5NanoSparsePartial] {
        Array(repeating: local, count: worldSize)
    }
    func allGatherLogits(_ local: [Float]) throws -> [Float] { local }
}

final class Mistral5NanoBatch8ModelTests: XCTestCase {
    func testBatch8ModelWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let topLevel = try loader.loadTopLevel(rank: rank)
        let weights = try loader.loadAllBlocks(geometry: geometry)
        let cache = loader.makeExpertCache(capacityPerBlock: 4)
        let collectives = Batch8ModelStubCollectives(rank: rank, worldSize: 4)
        let single = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let batch = try Mistral5NanoBatch8Model(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let tokens = [34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]
        let expected = try tokens.map { try single.forwardLocalLogits(token: $0) }
        let actual = try batch.forwardEightTokens(tokens)
        var maxDiff = Float(0)
        for position in 0..<8 {
            for i in 0..<expected[position].count {
                maxDiff = max(maxDiff, abs(
                    expected[position][i] - actual.logits[position][i]))
            }
        }
        single.reset()
        batch.reset()
        var prefixDiff = Float(0)
        for token in tokens {
            let e = try single.forwardLocalLogits(token: token)
            let a = try batch.forwardSingleTokenWithHidden(token: token).logits
            for i in 0..<e.count { prefixDiff = max(prefixDiff, abs(e[i] - a[i])) }
        }
        let snapshot = try batch.snapshotState()
        let before = try batch.forwardSingleToken(token: 186955)
        try batch.restoreState(snapshot)
        let after = try batch.forwardSingleToken(token: 186955)
        let rollbackDiff = zip(before, after).map { abs($0 - $1) }.max() ?? 0
        print("MISTRAL_BATCH8_MODEL maxdiff=\(maxDiff) prefixDiff=\(prefixDiff) rollbackDiff=\(rollbackDiff) count=\(expected[0].count)")
        XCTAssertEqual(maxDiff, 0)
        XCTAssertEqual(prefixDiff, 0)
        XCTAssertEqual(rollbackDiff, 0)
    }
}
