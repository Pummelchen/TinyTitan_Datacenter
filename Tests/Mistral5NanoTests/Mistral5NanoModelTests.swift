import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoModelTests: XCTestCase {
    func testTwoBlockTrunkForwardAndPrefill() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let weights = [makeGDPDenseWeights(), makeSparseMoEWeights()]
        let topLevel = Mistral5NanoTopLevelWeights(
            embedding: Mistral5NanoEmbeddingWeights(
                weightBF16: Data(count: 4 * 3072 * 2),
                localStart: 0, localRows: 4),
            lmHead: Mistral5NanoLMHeadWeights(
                weightBF16: Data(count: 4 * 3072 * 2),
                localStart: 0, localRows: 4),
            finalNorm: Data(count: 3072 * 2),
            finalReadLogit: Data(count: 6))
        let record = Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
        let model = try Mistral5NanoModel(
            blocks: blocks, weights: weights, topLevel: topLevel,
            collectives: FakeCollectives(), context: context,
            expertRecordAt: { _, _ in record })
        let logits = try model.forward(token: 0)
        XCTAssertEqual(logits.count, 4)
        XCTAssertEqual(model.processedTokens, 1)
        XCTAssertTrue(logits.allSatisfy(\.isFinite))

        let prefilled = try model.prefill(tokens: [0, 0])
        XCTAssertEqual(prefilled.count, 4)
        XCTAssertEqual(model.processedTokens, 3)
        XCTAssertTrue(prefilled.allSatisfy(\.isFinite))

        model.reset()
        XCTAssertEqual(model.processedTokens, 0)
        let afterReset = try model.forward(token: 0)
        XCTAssertEqual(afterReset, logits)
    }

    func testGreedyGenerationLoop() throws {
        let context = try MetalContext()
        let blocks = [
            Mistral5NanoModelGeometry.Block(
                block: 0, mixer: .gdp, ffn: .dense, sublayers: [0, 1]),
            Mistral5NanoModelGeometry.Block(
                block: 3, mixer: .sparseMQA, ffn: .moe, sublayers: [5, 6]),
        ]
        let model = try Mistral5NanoModel(
            blocks: blocks,
            weights: [makeGDPDenseWeights(), makeSparseMoEWeights()],
            topLevel: Mistral5NanoTopLevelWeights(
                embedding: Mistral5NanoEmbeddingWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                lmHead: Mistral5NanoLMHeadWeights(
                    weightBF16: Data(count: 4 * 3072 * 2),
                    localStart: 0, localRows: 4),
                finalNorm: Data(count: 3072 * 2),
                finalReadLogit: Data(count: 6)),
            collectives: FakeCollectives(), context: context,
            expertRecordAt: { _, _ in
                Data(count: Int(Mistral5NanoLayout.expertRecordBytes))
            })
        let generated = try model.generate(
            promptTokens: [0], maxNewTokens: 2, eosID: 2)
        XCTAssertEqual(generated, [0, 0])
        XCTAssertEqual(model.processedTokens, 2)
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
        Mistral5NanoLoadedBlockWeights(
            block: 0,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(), shortcut: nil),
            attention: .gdp(Mistral5NanoGDPAttentionWeights(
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
                oNorm: Data(count: 384 * 2))),
            ffn: .dense(Mistral5NanoClampedFFNWeights(
                w1: Data(count: 3072 * 3072 * 2),
                w2: Data(count: 3072 * 3072 * 2),
                localIntermediateSize: 3072)))
    }

    private func makeSparseMoEWeights() -> Mistral5NanoLoadedBlockWeights {
        Mistral5NanoLoadedBlockWeights(
            block: 3,
            wide: Mistral5NanoBlockWideWeights(
                attention: makeWide(), ffn: makeWide(),
                shortcut: makeShortcut()),
            attention: .sparse(Mistral5NanoSparseMQAWeights(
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
                    weightsProj: Data(count: 4 * 3072 * 2)))),
            ffn: .moe(Mistral5NanoMoEFFNWeights(
                routed: Mistral5NanoRoutedMoEWeights(
                    gate: Data(count: 512 * 3072 * 2),
                    routerBiases: [Float](repeating: 0, count: 512),
                    down: Data(count: 768 * 3072 * 2),
                    latentNorm: Data(count: 768 * 2),
                    up: Data(count: 3072 * 768 * 2)),
                shared: Mistral5NanoClampedFFNWeights(
                    w1: Data(count: 1024 * 3072 * 2),
                    w2: Data(count: 3072 * 1024 * 2),
                    localIntermediateSize: 1024))))
    }
}
