import Foundation
import XCTest
@testable import Runtime

final class UnshardedFP16ReviewTests: XCTestCase {
    func testMidForwardFailureRestoresAllStateAndTraceThenRetriesExactly() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let failing = ScriptedWeights()
        failing.failingName = "model.language_model.layers.3.self_attn.o_proj.weight"
        let runner = UnshardedModelRunner(geometry: geometry, weightStore: failing)
        let state = UnshardedSessionState(geometry: geometry)
        let pristine = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        XCTAssertThrowsError(try runner.forward(token: 1, position: 0, state: state, trace: &trace))
        XCTAssertEqual(state.snapshot(), pristine.snapshot())
        XCTAssertEqual(trace, try ReferenceTrace(vocabSize: geometry.vocabSize))

        failing.failingName = nil
        let retried = try runner.forward(token: 1, position: 0, state: state, trace: &trace)
        let cleanState = UnshardedSessionState(geometry: geometry)
        var cleanTrace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let clean = try UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights()).forward(
            token: 1, position: 0, state: cleanState, trace: &cleanTrace
        )
        XCTAssertEqual(retried, clean)
        XCTAssertEqual(state.snapshot(), cleanState.snapshot())
        XCTAssertEqual(trace, cleanTrace)
        XCTAssertFalse(state.gdnStates.isEmpty)
        XCTAssertEqual(state.qsa(layer: 3).keys.count, 2 * 256)
        XCTAssertEqual(state.pleTokens, [1])
        XCTAssertEqual(state.nextPosition, 1)
    }

    func testNonzeroFullStackMatchesHandComputedFP16ResidualHeadAndArgmax() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let weights = NonzeroWeights()
        let runner = UnshardedModelRunner(geometry: geometry, weightStore: weights)
        let state = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let result = try runner.forward(token: 1, position: 0, state: state, trace: &trace)

        var expectedResidual = Float16(0.25)
        for layer in 0..<48 {
            if layer == 1 { expectedResidual = Float16(expectedResidual + Float16(0.01)) }
            expectedResidual = Float16(expectedResidual + Float16(0.001))
            expectedResidual = Float16(expectedResidual + Float16(0.001))
        }
        XCTAssertEqual(state.residual, [Float16](repeating: expectedResidual, count: 4 * 2560))
        for layer in 0...3 {
            let entry = try XCTUnwrap(
                trace.layers.first {
                    $0.layer == layer && $0.position == 0 && $0.name == "entry"
                })
            XCTAssertEqual(entry.values.count, 4 * 2560)
            let attention = try XCTUnwrap(
                trace.layers.first {
                    $0.layer == layer && $0.position == 0 && $0.name == "attention.output"
                })
            XCTAssertEqual(attention.values, [Float](repeating: Float(Float16(0.001)), count: 2560))
            let mlp = try XCTUnwrap(
                trace.layers.first {
                    $0.layer == layer && $0.position == 0 && $0.name == "mlp.output"
                })
            XCTAssertEqual(mlp.values, [Float](repeating: Float(Float16(0.001)), count: 2560))
        }
        let residual = Float(expectedResidual)
        let normalized = Float(Float16(residual / sqrt(residual * residual + 1e-6)))
        let expectedFinal = Float16(normalized * Float(Float16(0.5)))
        let final = try XCTUnwrap(trace.layers.first { $0.layer == 48 && $0.position == 0 })
        XCTAssertEqual(final.values, [Float](repeating: Float(expectedFinal), count: 2560))
        XCTAssertEqual(result.outputToken, 7)
        XCTAssertEqual(result.finalLogits[0], 0)
        XCTAssertEqual(result.finalLogits[3], Float(expectedFinal) * 0.5 * 2560)
        XCTAssertEqual(result.finalLogits[7], Float(expectedFinal) * 2560)
        XCTAssertEqual(weights.headRows, geometry.vocabSize)
        XCTAssertTrue(weights.usedNames.contains("model.language_model.layers.0.linear_attn.out_proj.weight"))
        XCTAssertTrue(weights.usedNames.contains("model.language_model.layers.3.self_attn.o_proj.weight"))
        XCTAssertTrue(weights.usedNames.contains("model.language_model.layers.47.mlp.shared_expert.down_proj.weight"))
    }
}

final class NonzeroWeights: ScriptedWeights {
    var usedNames: Set<String> = []

    override func q8GEMV(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        usedNames.insert(name)
        let value: Float
        if name.hasSuffix("linear_attn.out_proj.weight") || name.hasSuffix("self_attn.o_proj.weight") {
            value = 0.001
        } else if name.hasSuffix("mlp.shared_expert.down_proj.weight") {
            value = 0.002
        } else if name.contains("input_mix_weight") || name.hasSuffix("block_inject_weight.weight")
            || name.hasSuffix("mlp.shared_expert_gate.weight")
        {
            value = 0
        } else {
            value = 0.01
        }
        return [Float](repeating: value, count: rows)
    }

    override func bf16Vector(named name: String, expectedCount: Int) throws -> [Float] {
        if name.hasSuffix("ple.conv1d") { return [Float](repeating: 0, count: expectedCount) }
        if name.hasSuffix("linear_attn.conv1d.weight") { return [Float](repeating: 0.1, count: expectedCount) }
        if name.hasSuffix("linear_attn.A_log") || name.hasSuffix("linear_attn.dt_bias") {
            return [Float](repeating: 0, count: expectedCount)
        }
        return [Float](repeating: 1, count: expectedCount)
    }

    override func embeddingRow(tokenID: Int) throws -> [Float] {
        [Float](repeating: 0.25, count: 2560)
    }

    override func lmHeadRow(tokenID: Int) throws -> [Float] {
        headRows += 1
        let value: Float = tokenID == 7 ? 1 : (tokenID == 3 ? 0.5 : 0)
        return [Float](repeating: value, count: 2560)
    }
}
