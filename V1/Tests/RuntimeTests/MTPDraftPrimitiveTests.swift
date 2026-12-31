import XCTest
@testable import Runtime

final class MTPDraftPrimitiveTests: XCTestCase {
    func testPreFCMeanCollapsesHiddenBeforeOneProjectionAndExpandsFusedResidual() throws {
        let hidden = (0..<10_240).map { Float($0 % 23) * 0.1 - 1 }
        let embedding = (0..<2_560).map { Float($0 % 7) * 0.25 - 0.5 }
        let hiddenNorm = [Float](repeating: 1, count: 10_240)
        let embeddingNorm = [Float](repeating: 1, count: 2_560)
        var hiddenCalls: [[Float]] = []
        var embeddingCalls = 0

        let result = try MTPPreFC.combine(
            hidden: hidden, embedding: embedding,
            hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
            fcHidden: {
                hiddenCalls.append($0)
                return $0
            },
            fcEmbedding: {
                embeddingCalls += 1
                return $0.map { $0 * 0.5 }
            }
        )

        let scales = (0..<4).map { stream in
            let slice = Array(hidden[(stream * 2_560)..<((stream + 1) * 2_560)])
            return 1 / sqrt(slice.reduce(Float.zero) { $0 + $1 * $1 } / 2_560 + 1e-6)
        }
        let embeddingScale = 1 / sqrt(embedding.reduce(Float.zero) { $0 + $1 * $1 } / 2_560 + 1e-6)
        XCTAssertEqual(hiddenCalls.count, 1)
        XCTAssertEqual(embeddingCalls, 1)
        XCTAssertEqual(hiddenCalls[0].count, 2_560)
        for column in [0, 1, 17, 2_559] {
            let normalized = (0..<4).map { stream in
                independentFP16(hidden[stream * 2_560 + column] * scales[stream])
            }
            let collapsed = independentFP16(normalized.reduce(0, +) / 4)
            let normalizedEmbedding = independentFP16(independentFP16(embedding[column] * embeddingScale) * 0.5)
            let fused = independentFP16(collapsed + normalizedEmbedding)
            XCTAssertEqual(hiddenCalls[0][column], collapsed, accuracy: 0)
            for stream in 0..<4 {
                let index = stream * 2_560 + column
                XCTAssertEqual(result.normalizedHidden[index], normalized[stream], accuracy: 0)
                XCTAssertEqual(result.residual[index], fused, accuracy: 0)
            }
        }
    }

    func testHyperConnectionMixerMatchesIndependentFP16NumericalOracle() throws {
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

        let normalized = (0..<2).flatMap { stream in
            let slice = Array(residual[(stream * 2)..<(stream * 2 + 2)])
            let scale = 1 / sqrt(slice.reduce(Float.zero) { $0 + $1 * $1 } / 2 + 1e-6)
            return (0..<2).map { column in
                independentFP16(slice[column] * scale * norm[stream * 2 + column])
            }
        }
        let downValues = down.map { row in
            independentFP16(row.indices.reduce(Float.zero) { $0 + row[$1] * normalized[$1] })
        }
        let activated = downValues.map { value in
            let scaled = value / 2
            return independentFP16(scaled / (1 + exp(-scaled)))
        }
        let mixed = up.map { row in
            independentFP16(row.indices.reduce(Float.zero) { $0 + row[$1] * activated[$1] })
        }
        let expectedInput = (0..<2).map { column in
            independentFP16(
                (0..<2).reduce(Float.zero) { sum, stream in
                    let index = stream * 2 + column
                    let gate = independentFP16(1 / (1 + exp(-mixed[index])))
                    return sum + gate * normalized[index]
                } / 2)
        }
        XCTAssertEqual(observedDown, normalized)
        XCTAssertEqual(observedUp, activated)
        XCTAssertEqual(result.normalized, normalized)
        XCTAssertEqual(result.input, expectedInput)
    }

    func testHyperConnectionWriteMatchesIndependentFP16Oracle() throws {
        let result = try MTPHyperConnectionMixer.write(
            residual: [1, 2, 3, 4], normalized: [1, 2, 3, 4], blockOutput: [0.5, -1],
            hiddenDim: 2, streams: 2, inject: { _ in [0, 2] }
        )

        let secondGate = independentFP16(2 / (1 + exp(-1)))
        XCTAssertEqual(
            result,
            [
                1.5, 1,
                independentFP16(3 + 0.5 * secondGate), independentFP16(4 - secondGate)
            ])
    }

    func testHyperConnectionWriteRejectsMalformedAndNonfiniteValues() throws {
        XCTAssertThrowsError(
            try MTPHyperConnectionMixer.write(
                residual: [1], normalized: [1], blockOutput: [1], hiddenDim: 2, streams: 2,
                inject: { _ in [0, 0] }
            ))
        XCTAssertThrowsError(
            try MTPHyperConnectionMixer.write(
                residual: [1, 2, 3, 4], normalized: [1, 2, 3, .infinity], blockOutput: [0.5, -1],
                hiddenDim: 2, streams: 2, inject: { _ in [0, 0] }
            ))
    }

    func testDraftRunsFullQSAMoEWithBothHCAndSeparateHiddenStates() throws {
        let state = MTPDraftState()
        var events: [String] = []
        var observedDraftPosition: Int?
        let operations = MTPDraftLayerOperations(
            mixerRead: { residual in
                events.append("mixerHCRead")
                XCTAssertEqual(residual, [Float](repeating: 16.5, count: 10_240))
                return MTPHCRead(input: [Float](repeating: 27.5, count: 2_560), normalized: residual)
            },
            attentionRead: { residual in
                events.append("attentionHCRead")
                XCTAssertEqual(residual, [Float](repeating: 1.5, count: 10_240))
                return MTPHCRead(input: [Float](repeating: 3, count: 2_560), normalized: residual)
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
            lmHead: { sampleHidden in
                events.append("lmHead")
                return [0, sampleHidden[0]]
            }
        )

        let result = try Self.runDraft(state: state, token: 1, operations: operations)

        XCTAssertEqual(
            events,
            [
                "attentionHCRead", "qsa", "attentionHCWrite", "mlpHCRead",
                "moe", "mlpHCWrite", "mixerHCRead", "lmHead"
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

    func testMTPNormUsesFP16ActivationBoundariesWithBF16Weights() throws {
        let input = [Float(1.0005), -0.50025, 0.250125, -2.00075]
        let weight = [Float](repeating: 1, count: input.count)
        let scale = 1 / sqrt(input.reduce(Float.zero) { $0 + $1 * $1 } / Float(input.count) + 1e-6)

        let result = try MTPBF16.normalize(input, weight: weight)

        for index in input.indices {
            let expected = Float16(input[index] * scale)
            XCTAssertEqual(Float16(result[index]).bitPattern, expected.bitPattern, "index \(index)")
            XCTAssertEqual(result[index], Float(expected), "index \(index)")
        }
    }

    func testMTPRouterUsesFP32SoftmaxAndFP16RouteWeights() throws {
        let logits: [Float] = [1.0001, 1, -100]
        let maximum = try XCTUnwrap(logits.max())
        let probabilities = logits.map { exp($0 - maximum) }
        let selectedSum = probabilities[0] + probabilities[1]
        let expected = [probabilities[0] / selectedSum, probabilities[1] / selectedSum]

        let routes = try MTPRouter.select(logits: logits, topK: 2)

        XCTAssertEqual(routes.map(\.expertID), [0, 1])
        for index in 0..<2 {
            XCTAssertEqual(routes[index].weight, Float(Float16(expected[index])))
        }
    }

    func testMTPPreFCNormalizesFP16EmbeddingRows() throws {
        var embedding = [Float](repeating: 0, count: 2_560)
        embedding[0] = 1.0005
        let roundedEmbedding = embedding.map { Float(Float16($0)) }
        let scale =
            1
            / sqrt(
                roundedEmbedding.reduce(Float.zero) { $0 + $1 * $1 } / 2_560 + 1e-6
            )
        let expected = Float(Float16(roundedEmbedding[0] * scale))

        let result = try MTPPreFC.combine(
            hidden: [Float](repeating: 0, count: 10_240),
            embedding: embedding,
            hiddenNorm: [Float](repeating: 1, count: 10_240),
            embeddingNorm: [Float](repeating: 1, count: 2_560),
            fcHidden: { $0 }, fcEmbedding: { $0 }
        )

        XCTAssertEqual(result.residual[0], expected)
    }

    func testMTPMoEUsesRawGateUpAndSingleRoundedReduction() throws {
        let activated = MTPMoE.activate(gate: 1.0005, up: 0.50025)
        XCTAssertEqual(Float16(activated).bitPattern, 13_787)

        let reduced = try MTPMoE.reduce(
            downs: [[Float(1.0958242)], [Float(-0.24448624)]],
            weights: [0.8600119, 0.7003943], column: 0
        )
        XCTAssertEqual(Float16(reduced).bitPattern, 0x3A2B)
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

private func independentFP16(_ value: Float) -> Float {
    Float(Float16(value))
}
