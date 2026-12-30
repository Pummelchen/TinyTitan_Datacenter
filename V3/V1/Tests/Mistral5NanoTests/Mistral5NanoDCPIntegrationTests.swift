import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoDCPIntegrationTests: XCTestCase {
    func testDCPShardedSparseMQAMatchesFullSequence() throws {
        try runDCPIntegration(fileBacked: false)
    }

    func testFileBackedDCPShardedSparseMQAMatchesFullSequence() throws {
        try runDCPIntegration(fileBacked: true, tokenCount: 4, topK: 2)
    }

    func testFileBackedDCPLongSequenceSnapshotRestoreAndRollback() throws {
        // `NB-12` & `NB-90`: Exercise multi-rank file-backed DCP beyond short 4-token all-visible window,
        // full snapshot/restore across 4 ranks, and out-of-order stage error rollback without cursor corruption.
        try runDCPIntegration(fileBacked: true, tokenCount: 16, topK: 4, verifySnapshotRestoreAt: 8)
    }

    private func runDCPIntegration(
        fileBacked: Bool,
        tokenCount: Int = 4,
        topK: Int = 2,
        verifySnapshotRestoreAt: Int? = nil
    ) throws {
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        if fileBacked {
            try FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
        }
        defer {
            if fileBacked {
                try? FileManager.default.removeItem(at: directory)
            }
        }
        let context: MetalContext
        var ranks: [Mistral5NanoSparseMQADCP]
        do {
            context = try MetalContext()
            ranks = try (0..<4).map { rank in
                let storage: (any Mistral5NanoKVCacheStorage)?
                if fileBacked {
                    storage = try Mistral5NanoFileKVCacheStorage(
                        url: directory.appendingPathComponent("rank-\(rank).kv"),
                        maximumRows: 262_144)
                } else {
                    storage = nil
                }
                return try Mistral5NanoSparseMQADCP(
                    rank: rank, worldSize: 4, context: context,
                    kvStorage: storage)
            }
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let weights = (0..<4).map { makeWeights(rank: $0) }
        let full = try Mistral5NanoSparseAttention(context: context)
        for token in 0..<tokenCount {
            if let checkpointPos = verifySnapshotRestoreAt, token == checkpointPos {
                // Inject a deliberate invalid-topK stage call and verify `nextPosition` is not poisoned (`NB-90`).
                let dummyInput = makeValues(count: 3072, multiplier: 17, modulus: 103, divisor: 51, offset: 51)
                XCTAssertThrowsError(
                    try ranks[0].stage(input: dummyInput, position: token, topK: 0, weights: weights[0])
                )
                let snaps = try ranks.map { try $0.snapshotFullState() }
                let freshRanks: [Mistral5NanoSparseMQADCP] = try (0..<4).map { r in
                    try Mistral5NanoSparseMQADCP(rank: r, worldSize: 4, context: context, kvStorage: nil)
                }
                for r in 0..<4 {
                    try freshRanks[r].restoreFullState(snaps[r])
                }
                ranks = freshRanks
            }
            let input = makeValues(
                count: 3072, multiplier: 29 + token, modulus: 103,
                divisor: 51, offset: 51)
            let fullProjection = try full.project(
                input: input, weights: weights[0].attention)
            try full.appendKeyValue(
                key: fullProjection.key, value: fullProjection.value)
            var stages: [Mistral5NanoSparseMQADCPStage] = []
            for (index, rank) in ranks.enumerated() {
                stages.append(try rank.stage(
                    input: input, position: token, topK: topK,
                    weights: weights[index],
                    allVisible: token + 1 <= topK))
            }
            let merged: [Int]
            if token + 1 <= topK {
                merged = Array(0...token)
            } else {
                merged = try Mistral5NanoTopKMerge.merge(
                    stages.map(\.candidates), topK: topK)
            }
            let allQueries = stages.flatMap(\.attentionQuery)
            let partials = try zip(ranks, stages).map { rank, stage in
                try rank.finalize(
                    stage: stage, globalTopK: merged, allQueries: allQueries)
            }
            let combined = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse), headDim: 256)
            let expectedAttended = try full.partialAttention(
                query: allQueries, localIndices: merged, headCount: 16)
            for index in 0..<4096 {
                XCTAssertEqual(
                    combined[index], expectedAttended.attended[index],
                    accuracy: max(0.002, abs(expectedAttended.attended[index]) * 0.02),
                    "token \(token) attended \(index)")
            }
            for rankIndex in 0..<4 {
                let actual = try ranks[rankIndex].applyOutputProjection(
                    attended: combined, weights: weights[rankIndex])
                let start = rankIndex * 1024
                let expected = try full.applyOutputProjection(
                    attended: Array(expectedAttended.attended[start..<(start + 1024)]),
                    weights: weights[rankIndex].attention)
                for index in 0..<3072 {
                    XCTAssertEqual(
                        actual[index], expected[index],
                        accuracy: max(0.002, abs(expected[index]) * 0.02),
                        "token \(token) rank \(rankIndex) output \(index)")
                }
            }
        }
    }

    private struct BF16Vector {
        let data: Data
        let bits: [UInt16]
    }

    private func makeWeights(rank: Int) -> Mistral5NanoSparseMQAWeights {
        Mistral5NanoSparseMQAWeights(
            attention: Mistral5NanoSparseAttentionWeights(
                wq: makeWeight(rows: 1024, columns: 3072, seed: 1 + rank).data,
                wk: makeWeight(rows: 256, columns: 3072, seed: 2).data,
                wv: makeWeight(rows: 256, columns: 3072, seed: 3).data,
                wo: makeWeight(rows: 3072, columns: 1024, seed: 4 + rank).data),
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
