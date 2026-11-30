import XCTest
@testable import Runtime

final class MTPDraftPrimitiveTests: XCTestCase {
    func testPreFCNormalizesFullHiddenAndAddsEmbeddingOnEveryStream() throws {
        let hidden = (0..<10_240).map { Float($0 % 23) * 0.1 - 1 }
        let embedding = (0..<2_560).map { Float($0 % 7) * 0.25 - 0.5 }
        let hiddenNorm = [Float](repeating: 1, count: 10_240)
        let embeddingNorm = [Float](repeating: 1, count: 2_560)
        var hiddenCalls: [[Float]] = []

        let result = try MTPPreFC.combine(
            hidden: hidden, embedding: embedding,
            hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
            fcHidden: {
                hiddenCalls.append($0)
                return $0
            },
            fcEmbedding: { $0.map { $0 * 0.5 } }
        )

        let scale = 1 / sqrt(hidden.reduce(Float.zero) { $0 + $1 * $1 } / 10_240 + 1e-6)
        let embeddingScale = 1 / sqrt(embedding.reduce(Float.zero) { $0 + $1 * $1 } / 2_560 + 1e-6)
        XCTAssertEqual(hiddenCalls.count, 4)
        for stream in 0..<4 {
            XCTAssertEqual(hiddenCalls[stream].count, 2_560)
            XCTAssertEqual(hiddenCalls[stream][0], independentBF16(hidden[stream * 2_560] * scale), accuracy: 0)
            for column in [0, 1, 17, 2_559] {
                let index = stream * 2_560 + column
                let normalizedHidden = independentBF16(hidden[index] * scale)
                let normalizedEmbedding = independentBF16(independentBF16(embedding[column] * embeddingScale) * 0.5)
                XCTAssertEqual(result.normalizedHidden[index], normalizedHidden, accuracy: 2e-7)
                XCTAssertEqual(
                    result.residual[index],
                    independentBF16(normalizedHidden + normalizedEmbedding),
                    accuracy: 0
                )
            }
        }
        XCTAssertNotEqual(result.residual[0], result.residual[2_560])
    }

    func testHyperConnectionMixerMatchesIndependentBF16NumericalOracle() throws {
        let residual: [Float] = [1, -2, 0.5, 4]
        let norm: [Float] = [1, 0.5, 1.5, 2]
        let down: [[Float]] = [[0.25, -0.5, 1, 0.75], [-1, 0.5, 0.25, -0.25]]
        let up: [[Float]] = [[0.5, 1], [-1, 0.25], [0.75, -0.5], [1.25, 0.5]]
        var observedDown: [Float] = []
        var observedUp: [Float] = []

        let result = try MTPHyperConnectionMixer.read(
            residual: residual, norm: norm, hiddenDim: 2, streams: 2, lowRank: 2,
            down: { input in
                observedDown = input
                return down.map { row in row.indices.reduce(Float(0)) { $0 + row[$1] * input[$1] } }
            },
            up: { input in
                observedUp = input
                return up.map { row in row.indices.reduce(Float(0)) { $0 + row[$1] * input[$1] } }
            }
        )

        XCTAssertEqual(observedDown, [0.6328125, -0.6328125, 0.263671875, 2.8125])
        XCTAssertEqual(observedUp, [1.1484375, -0.2470703125])
        XCTAssertEqual(result.normalized, observedDown)
        XCTAssertEqual(result.input, [0.279296875, 1.0390625])
    }

    func testDraftRunsFullQSAMoEWithBothHCAndSeparateHiddenStates() throws {
        let state = MTPDraftState()
        var events: [String] = []
        var observedDraftPosition: Int?
        let operations = MTPDraftLayerOperations(
            mixerRead: { residual in
                events.append("mixerHCRead")
                XCTAssertEqual(residual, [Float](repeating: 1.5, count: 10_240))
                return MTPHCRead(input: [Float](repeating: 3, count: 2_560), normalized: residual)
            },
            attentionRead: { residual in
                events.append("attentionHCRead")
                return MTPHCRead(input: residual, normalized: [Float](repeating: 1.5, count: 10_240))
            },
            qsa: { input, position, qsaState in
                events.append("qsa")
                observedDraftPosition = position
                try qsaState.append(keys: [1, 2], values: [3, 4], indexerKeys: [5])
                return input.map { $0 + 1 }
            },
            attentionWrite: { residual, _, output in
                events.append("attentionHCWrite")
                return (0..<4).flatMap { _ in output.map { $0 + residual[0] } }
            },
            mlpRead: { residual in
                events.append("mlpHCRead")
                return MTPHCRead(input: Array(residual.prefix(2_560)), normalized: residual)
            },
            moe: { input in
                events.append("moe")
                return input.map { $0 * 2 }
            },
            mlpWrite: { residual, _, output in
                events.append("mlpHCWrite")
                return (0..<4).flatMap { _ in output.map { $0 + residual[0] } }
            },
            sampleNorm: { multiHidden, residual in
                events.append("sampleNorm")
                return multiHidden.map { $0 + residual[0] }
            },
            lmHead: { sampleHidden in
                events.append("lmHead")
                return [0, sampleHidden[0]]
            }
        )

        let result = try Self.runDraft(state: state, token: 1, operations: operations)

        XCTAssertEqual(events, [
            "mixerHCRead", "attentionHCRead", "qsa", "attentionHCWrite", "mlpHCRead",
            "moe", "mlpHCWrite", "sampleNorm", "lmHead",
        ])
        XCTAssertEqual(observedDraftPosition, 0)
        XCTAssertEqual(result.token, 1)
        XCTAssertEqual(result.multiHidden, [Float](repeating: 11, count: 2_560))
        XCTAssertEqual(result.sampleHidden, [Float](repeating: 27.5, count: 2_560))
        XCTAssertEqual(state.multiHidden, result.multiHidden)
        XCTAssertEqual(state.sampleHidden, result.sampleHidden)
        XCTAssertEqual(state.residual, [Float](repeating: 16.5, count: 10_240))
        XCTAssertEqual(state.nextPosition, 1)
        XCTAssertEqual(state.revision, 1)
        XCTAssertEqual(state.qsa.keys, [1, 2])
        XCTAssertEqual(state.qsa.values, [3, 4])
        XCTAssertEqual(state.qsa.indexerKeys, [5])
    }

    func testFailedDraftRollsBackQSAAndHiddenState() throws {
        enum Failure: Error { case forced }
        let state = MTPDraftState()
        let operations = MTPDraftLayerOperations(
            mixerRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            attentionRead: { MTPHCRead(input: $0, normalized: [Float](repeating: 0, count: 10_240)) },
            qsa: { _, _, qsaState in
                try qsaState.append(keys: [1], values: [2], indexerKeys: [3])
                return [Float](repeating: 1, count: 2_560)
            },
            attentionWrite: { _, _, _ in [Float](repeating: 2, count: 10_240) },
            mlpRead: { MTPHCRead(input: Array($0.prefix(2_560)), normalized: $0) },
            moe: { _ in throw Failure.forced },
            mlpWrite: { _, _, _ in [Float](repeating: 3, count: 10_240) },
            sampleNorm: { _, _ in [Float](repeating: 4, count: 2_560) },
            lmHead: { _ in [1] }
        )

        XCTAssertThrowsError(try Self.runDraft(state: state, token: 0, operations: operations))
        XCTAssertEqual(state.nextPosition, 0)
        XCTAssertEqual(state.revision, 1)
        XCTAssertEqual(state.residual, [Float](repeating: 0, count: 10_240))
        XCTAssertEqual(state.multiHidden, [])
        XCTAssertEqual(state.sampleHidden, [])
        XCTAssertEqual(state.qsa.keys, [])
        XCTAssertEqual(state.qsa.values, [])
        XCTAssertEqual(state.qsa.indexerKeys, [])
    }

    static func runDraft(
        state: MTPDraftState, token: Int, operations: MTPDraftLayerOperations
    ) throws -> MTPDraftResult {
        let result = try MTPDraftExecutor.run(
            hidden: [Float](repeating: 0, count: 10_240),
            embedding: [Float](repeating: 0, count: 2_560),
            hiddenNorm: [Float](repeating: 1, count: 10_240),
            embeddingNorm: [Float](repeating: 1, count: 2_560),
            fcHidden: { _ in [Float](repeating: 1, count: 2_560) },
            fcEmbedding: { _ in [Float](repeating: 0.5, count: 2_560) },
            operations: operations, state: state
        )
        XCTAssertEqual(result.token, token)
        return result
    }

}

private func independentBF16(_ value: Float) -> Float {
    let bits = value.bitPattern
    let rounded = (bits + 0x7FFF + ((bits >> 16) & 1)) & 0xFFFF_0000
    return Float(bitPattern: rounded)
}
