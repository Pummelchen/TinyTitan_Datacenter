import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class Batch8BlockStubCollectives: Mistral5NanoCollectives {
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

final class Mistral5NanoBatch8BlockTests: XCTestCase {
    func testBatch8BlocksWhenAvailable() throws {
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
        let loader = Mistral5NanoBlockLoader(reader: reader)
        let collectives = Batch8BlockStubCollectives(rank: rank, worldSize: 4)
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        func embedding(_ seed: Int) throws -> Data {
            let values = (0..<hidden).map {
                Float(($0 % 97 + seed) - 48) * 0.001
            }
            return try Mistral5NanoResidualInitialization.initialStreams(
                embeddingBF16: values.map { BF16.fromFloat($0) }
                    .withUnsafeBytes { Data($0) })
        }
        let streams = try (0..<8).map { try embedding(3 + $0 * 4) }
        let streamsJoined = streams.reduce(Data()) { $0 + $1 }
        for block in geometry.blocks {
            let weights = try loader.load(block: block)
            let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) {
                block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            }
            let recordAt: Mistral5NanoExpertRecordProvider = { expert in
                try cache.record(block: block.block, expert: expert)
            }
            let single = try Mistral5NanoBlockExecutor(block: block, rank: rank)
            single.reset()
            var expected = Data()
            for position in 0..<8 {
                expected.append(try single.forward(
                    streams: streams[position], position: position,
                    weights: weights, collectives: collectives,
                    expertRecordAt: recordAt))
            }
            let batch = try Mistral5NanoBatch8BlockExecutor(
                block: block, rank: rank)
            batch.reset()
            let out = try batch.forward(
                streams: streamsJoined, position: 0, weights: weights,
                collectives: collectives,
                records: Array(repeating: recordAt, count: 8))
            XCTAssertEqual(out, expected, "block \(block.block)")
            print("MISTRAL_BATCH8_BLOCK block=\(block.block) mixer=\(block.mixer) ffn=\(String(describing: block.ffn)) equal=\(out == expected)")
        }
    }
}
