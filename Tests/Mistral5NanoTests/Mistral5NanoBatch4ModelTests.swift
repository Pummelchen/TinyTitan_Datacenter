import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class Batch4ModelStubCollectives: Mistral5NanoCollectives {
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

final class Mistral5NanoBatch4ModelTests: XCTestCase {
    func testBatch4ModelWhenAvailable() throws {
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
        let collectives = Batch4ModelStubCollectives(rank: rank, worldSize: 4)
        let single = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let batch = try Mistral5NanoBatch4Model(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let tokens = [34, 1073, 2731, 14852]
        let expected = try tokens.map { try single.forwardLocalLogits(token: $0) }
        let actual = try batch.forwardFourTokens(tokens)
        var maxDiff = Float(0)
        for position in 0..<4 {
            for i in 0..<expected[position].count {
                maxDiff = max(maxDiff, abs(
                    expected[position][i] - actual.logits[position][i]))
            }
        }
        single.reset()
        batch.reset()
        var prefixDiff = Float(0)
        for token in tokens {
            let expectedPrefix = try single.forwardLocalLogits(token: token)
            let actualPrefix = try batch.forwardSingleTokenWithHidden(token: token).logits
            for i in 0..<expectedPrefix.count {
                prefixDiff = max(prefixDiff, abs(
                    expectedPrefix[i] - actualPrefix[i]))
            }
        }
        let snapshot = try batch.snapshotState()
        let replayToken = 1376
        let before = try batch.forwardSingleToken(token: replayToken)
        try batch.restoreState(snapshot)
        let after = try batch.forwardSingleToken(token: replayToken)
        let rollbackDiff = zip(before, after).map { abs($0 - $1) }.max() ?? 0
        print("MISTRAL_BATCH4_MODEL tokens=\(tokens) maxdiff=\(maxDiff) prefixDiff=\(prefixDiff) rollbackDiff=\(rollbackDiff) count=\(expected[0].count)")
        XCTAssertEqual(maxDiff, 0)
        XCTAssertEqual(prefixDiff, 0)
        XCTAssertEqual(rollbackDiff, 0)
    }
}
