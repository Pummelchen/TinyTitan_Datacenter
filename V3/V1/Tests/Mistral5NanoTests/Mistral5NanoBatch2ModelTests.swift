import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class Batch2ModelStubCollectives: Mistral5NanoCollectives {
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

final class Mistral5NanoBatch2ModelTests: XCTestCase {
    func testBatch2ModelWhenAvailable() throws {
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
        let collectives = Batch2ModelStubCollectives(rank: rank, worldSize: 4)
        let single = try Mistral5NanoModel(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let batch = try Mistral5NanoBatch2Model(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            })
        let tokenA = 34
        let tokenB = 1073
        let singleA = try single.forward(token: tokenA)
        let singleB = try single.forward(token: tokenB)
        let pair = try batch.forwardTwoTokens(tokenA: tokenA, tokenB: tokenB)
        let diffA = zip(singleA, pair.a).map { abs($0 - $1) }.max() ?? 0
        let diffB = zip(singleB, pair.b).map { abs($0 - $1) }.max() ?? 0
        single.reset()
        batch.reset()
        let prefixSingleA = try single.forwardLocalLogits(token: tokenA)
        let prefixSingleB = try single.forwardLocalLogits(token: tokenB)
        let prefixBatchA = try batch.forwardSingleToken(token: tokenA)
        let prefixBatchB = try batch.forwardSingleToken(token: tokenB)
        let prefixDiffA = zip(prefixSingleA, prefixBatchA)
            .map { abs($0 - $1) }.max() ?? 0
        let prefixDiffB = zip(prefixSingleB, prefixBatchB)
            .map { abs($0 - $1) }.max() ?? 0
        let snapshot = try batch.snapshotState()
        let replayToken = 2731
        let beforeRollback = try batch.forwardSingleToken(token: replayToken)
        try batch.restoreState(snapshot)
        let afterRollback = try batch.forwardSingleToken(token: replayToken)
        let rollbackDiff = zip(beforeRollback, afterRollback)
            .map { abs($0 - $1) }.max() ?? 0
        print("MISTRAL_BATCH2_MODEL tokens=\(tokenA),\(tokenB) diffA=\(diffA) diffB=\(diffB) prefixDiffA=\(prefixDiffA) prefixDiffB=\(prefixDiffB) rollbackDiff=\(rollbackDiff) count=\(singleA.count)")
        XCTAssertEqual(diffA, 0)
        XCTAssertEqual(diffB, 0)
        XCTAssertEqual(prefixDiffA, 0)
        XCTAssertEqual(prefixDiffB, 0)
        XCTAssertEqual(rollbackDiff, 0)
    }
}
