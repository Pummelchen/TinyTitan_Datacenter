import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

private final class Batch64ModelStubCollectives: Mistral5NanoCollectives {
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

final class Mistral5NanoBatch64ModelTests: XCTestCase {
    func testBatch64ModelWhenAvailable() throws {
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
        let collectives = Batch64ModelStubCollectives(rank: rank, worldSize: 4)
        let base = [34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]
        let tokens = (0..<64).map { base[$0 % base.count] }
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 512) {
            block, expert in
            try reader.readExpertRecord(
                kind: .routed, block: block, expert: expert)
        }
        var referenceLogits: [[Float]] = []
        var referenceHidden: [[Float]] = []
        do {
            let batch8 = try Mistral5NanoBatch8Model(
                blocks: geometry.blocks, weights: weights, topLevel: topLevel,
                collectives: collectives, expertRecordAt: { block, expert in
                    try cache.record(block: block, expert: expert)
                })
            for chunk in 0..<8 {
                let start = chunk * 8
                let result = try batch8.forwardEightTokens(
                    Array(tokens[start..<(start + 8)]))
                referenceLogits.append(contentsOf: result.logits)
                referenceHidden.append(contentsOf: result.hidden)
            }
        }
        cache.clear()
        let batch64 = try Mistral5NanoBatch64Model(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            }, resetExpertCache: { cache.clear() })
        let actual = try batch64.forwardSixtyFourTokens(tokens)
        var maxDiff = Float(0)
        var hiddenDiff = Float(0)
        for position in 0..<64 {
            for i in 0..<referenceLogits[position].count {
                maxDiff = max(maxDiff, abs(
                    referenceLogits[position][i] - actual.logits[position][i]))
            }
            for i in 0..<referenceHidden[position].count {
                hiddenDiff = max(hiddenDiff, abs(
                    referenceHidden[position][i] - actual.hidden[position][i]))
            }
        }
        print("MISTRAL_BATCH64_MODEL maxdiff=\(maxDiff) hiddenDiff=\(hiddenDiff) count=\(referenceLogits[0].count)")
        XCTAssertEqual(maxDiff, 0)
        XCTAssertEqual(hiddenDiff, 0)
    }

    func testIndependentDecodeWhenAvailable() throws {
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
        let collectives = Batch64ModelStubCollectives(rank: rank, worldSize: 4)
        let tokens = [34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]
        var referenceLogits: [[Float]] = []
        var referenceHidden: [[Float]] = []
        do {
            let referenceCache = Mistral5NanoExpertRecordCache(
                capacityPerBlock: 4) { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            }
            let reference = try Mistral5NanoBatch8Model(
                blocks: geometry.blocks, weights: weights, topLevel: topLevel,
                collectives: collectives, expertRecordAt: { block, expert in
                    try referenceCache.record(block: block, expert: expert)
                })
            for token in tokens {
                reference.reset()
                let result = try reference.forwardSingleTokenWithHidden(
                    token: token)
                referenceLogits.append(result.logits)
                referenceHidden.append(result.hidden)
            }
        }
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 512) {
            block, expert in
            try reader.readExpertRecord(
                kind: .routed, block: block, expert: expert)
        }
        let batch64 = try Mistral5NanoBatch64Model(
            blocks: geometry.blocks, weights: weights, topLevel: topLevel,
            collectives: collectives, sequenceCount: 8,
            expertRecordAt: { block, expert in
                try cache.record(block: block, expert: expert)
            }, resetExpertCache: { cache.clear() })
        let actual = try batch64.forwardIndependentTokens(tokens)
        var maxDiff = Float(0)
        var hiddenDiff = Float(0)
        for sequence in 0..<8 {
            for i in 0..<referenceLogits[sequence].count {
                maxDiff = max(maxDiff, abs(
                    referenceLogits[sequence][i]
                        - actual.logits[sequence][i]))
            }
            for i in 0..<referenceHidden[sequence].count {
                hiddenDiff = max(hiddenDiff, abs(
                    referenceHidden[sequence][i]
                        - actual.hidden[sequence][i]))
            }
        }
        print("MISTRAL_INDEPENDENT_DECODE maxdiff=\(maxDiff) hiddenDiff=\(hiddenDiff)")
        XCTAssertEqual(maxDiff, 0)
        XCTAssertEqual(hiddenDiff, 0)
    }
}
