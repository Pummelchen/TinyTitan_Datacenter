import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class MTPStubCollectives: Mistral5NanoCollectives {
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

final class Mistral5NanoMTPBlockTests: XCTestCase {
    func testMTPBlockWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let weights = try Mistral5NanoMTPLoader(reader: reader).load()
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) {
            block, expert in
            try reader.readExpertRecord(
                kind: .mtp, block: block, expert: expert)
        }
        let collectives = MTPStubCollectives(rank: rank, worldSize: 4)
        let block = try Mistral5NanoMTPBlock(rank: rank, worldSize: 4)
        let embedding = (0..<Mistral5NanoModelGeometry.hiddenSize).map {
            Float(($0 % 23) - 11) * 0.01
        }
        let hidden = (0..<Mistral5NanoModelGeometry.hiddenSize).map {
            Float(($0 % 31) - 15) * 0.01
        }
        var output: [Float] = []
        for position in 0..<4 {
            output = try block.forward(
                embedding: embedding, hidden: hidden, position: position,
                weights: weights, collectives: collectives,
                expertRecordAt: { expert in
                    try cache.record(block: 0, expert: expert)
                })
            XCTAssertEqual(output.count, Mistral5NanoModelGeometry.hiddenSize)
            XCTAssertTrue(output.allSatisfy(\.isFinite))
        }
        print("MISTRAL_MTP_BLOCK positions=4 out=\(output.count) finite=\(output.allSatisfy(\.isFinite)) first=\(output.prefix(4)) hits=\(cache.statistics.hits) misses=\(cache.statistics.misses)")
    }
}
