import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoBlockExecutorTests: XCTestCase {
    func testGDPDenseBlockExecutes() throws {
        let context = try MetalContext()
        let block = Mistral5NanoModelGeometry.Block(
            block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1])
        let executor = try Mistral5NanoBlockExecutor(
            block: block, rank: 0, worldSize: 4, context: context)
        let weights = makeGDPDenseWeights()
        let streams = makeStreams()
        let output = try executor.forward(
            streams: streams, position: 0, weights: weights,
            collectives: FakeCollectives())
        XCTAssertEqual(output.count, streams.count)
        XCTAssertTrue(output.withUnsafeBytes { raw in
            (0..<(raw.count / 2)).allSatisfy { index in
                BF16.toFloat(raw.loadUnaligned(
                    fromByteOffset: index * 2, as: UInt16.self)).isFinite
            }
        })
    }

    func testSparseMoEBlockExecutes() throws {
        let context = try MetalContext()
        let directory = FileManager.default.temporaryDirectory
            .appendingPathComponent(UUID().uuidString, isDirectory: true)
        defer { try? FileManager.default.removeItem(at: directory) }
        let block = Mistral5NanoModelGeometry.Block(
            block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6])
        let executor = try Mistral5NanoBlockExecutor(
            block: block, rank: 0, worldSize: 4, context: context,
            kvCacheDirectory: directory)
        let weights = makeSparseMoEWeights()
        let streams = makeStreams()
        let record = Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
        let output = try executor.forward(
            streams: streams, position: 0, weights: weights,
            collectives: FakeCollectives(),
            expertRecordAt: { _ in record })
        XCTAssertEqual(output.count, streams.count)
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("block-3.kv").path))
        XCTAssertTrue(output.withUnsafeBytes { raw in
            (0..<(raw.count / 2)).allSatisfy { index in
                BF16.toFloat(raw.loadUnaligned(
                    fromByteOffset: index * 2, as: UInt16.self)).isFinite
            }
        })
    }

    private final class FakeCollectives: Mistral5NanoCollectives {
        let rank = 0
        let worldSize = 4

        func allReduce(
            _ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase
        ) throws -> [Float] {
            values
        }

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

        func allGatherLogits(_ local: [Float]) throws -> [Float] {
            local
        }
    }

    private func makeStreams() -> Data {
        let bits = [UInt16](
            repeating: BF16.fromFloat(0.001),
            count: Mistral5NanoModelGeometry.wideResidualStreams
                * Mistral5NanoModelGeometry.hiddenSize)
        return bits.withUnsafeBytes { Data($0) }
    }

    private func makeWide() -> Mistral5NanoWideConnectionWeights {
        Mistral5NanoWideConnectionWeights(
            read: Mistral5NanoWideReadWeights(
                readLogit: Data(count: 6),
                normWeight: Data(count: 3072 * 2)),
            writeLogit: Data(count: 6),
            retentionLogit: Data(count: 6))
    }

    private func makeShortcut() -> Mistral5NanoWideReadWeights {
        Mistral5NanoWideReadWeights(
            readLogit: Data(count: 6),
            normWeight: Data(count: 3072 * 2))
    }

    private func makeGDPDenseWeights() -> Mistral5NanoLoadedBlockWeights {
        let gdp = Mistral5NanoGDPAttentionWeights(
            wq: Data(count: 768 * 3072 * 2),
            wk: Data(count: 2304 * 3072 * 2),
            wv: Data(count: 1152 * 3072 * 2),
            wo: Data(count: 3072 * 384 * 2),
            woGate: Data(count: 384 * 3072 * 2),
            qConv: Data(count: 768 * 4 * 2),
            kConv: Data(count: 2304 * 4 * 2),
            vConv: Data(count: 1152 * 4 * 2),
            wBeta: Data(count: 18 * 3072 * 2),
            wDecay: Data(count: 6 * 3072 * 2),
            aLog: Data(count: 6 * 2),
            dtBias: Data(count: 6 * 2),
            oNorm: Data(count: 384 * 2))
        let dense = Mistral5NanoClampedFFNWeights(
            w1: Data(count: 3072 * 3072 * 2),
            w2: Data(count: 3072 * 3072 * 2),
            localIntermediateSize: 3072)
        return Mistral5NanoLoadedBlockWeights(
            block: 0,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(), shortcut: nil),
            attention: .gdp(gdp), ffn: .dense(dense))
    }

    private func makeSparseMoEWeights() -> Mistral5NanoLoadedBlockWeights {
        let sparse = Mistral5NanoSparseMQAWeights(
            attention: Mistral5NanoSparseAttentionWeights(
                wq: Data(count: 1024 * 3072 * 2),
                wk: Data(count: 256 * 3072 * 2),
                wv: Data(count: 256 * 3072 * 2),
                wo: Data(count: 3072 * 1024 * 2)),
            indexer: Mistral5NanoIndexerWeights(
                qInputNormWeight: Data(count: 3072 * 2),
                qInputNormBias: Data(count: 3072 * 2),
                wqB: Data(count: 512 * 3072 * 2),
                wk: Data(count: 128 * 3072 * 2),
                kNormWeight: Data(count: 128 * 2),
                kNormBias: Data(count: 128 * 2),
                weightsProj: Data(count: 4 * 3072 * 2)))
        let moe = Mistral5NanoMoEFFNWeights(
            routed: Mistral5NanoRoutedMoEWeights(
                gate: Data(count: 512 * 3072 * 2),
                routerBiases: [Float](repeating: 0, count: 512),
                down: Data(count: 768 * 3072 * 2),
                latentNorm: Data(count: 768 * 2),
                up: Data(count: 3072 * 768 * 2)),
            shared: Mistral5NanoClampedFFNWeights(
                w1: Data(count: 1024 * 3072 * 2),
                w2: Data(count: 3072 * 1024 * 2),
                localIntermediateSize: 1024))
        return Mistral5NanoLoadedBlockWeights(
            block: 3,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(),
                shortcut: makeShortcut()),
            attention: .sparse(sparse), ffn: .moe(moe))
    }
}
