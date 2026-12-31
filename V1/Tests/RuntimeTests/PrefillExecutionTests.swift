import Foundation
import Metal
import MetalBackend
import XCTest
@testable import Runtime

final class PrefillExecutionTests: XCTestCase {
    func testQ8RaggedChunksMatchSequentialOracleExactly() throws {
        let execution = try PrefillExecution(context: MetalContext(), maximumChunkSize: 2)
        let rows = 5
        let columns = 128
        let tiles = makeQ8Tiles(rows: rows, columns: columns)
        let inputs = (0..<5).map { token in
            (0..<columns).map { column in Float((token * columns + column) % 31 - 15) / 17 }
        }

        let output = try execution.executeQ8(
            tiles: tiles, rows: rows, columns: columns, inputs: inputs,
            sequential: { _, input in self.q8Oracle(tiles: tiles, rows: rows, columns: columns, input: input) }
        )

        XCTAssertEqual(output.stats.chunkCount, 3)
        XCTAssertEqual(output.stats.metalChunkCount, 3)
        XCTAssertEqual(output.stats.fallbackChunkCount, 0)
        XCTAssertEqual(output.values.count, inputs.count)
        for token in inputs.indices {
            let expected = q8Oracle(tiles: tiles, rows: rows, columns: columns, input: inputs[token])
            XCTAssertEqual(output.values[token].map(\.bitPattern), expected.map(\.bitPattern))
            XCTAssertEqual(inputs[token].map { Float(Float16($0)).bitPattern }, output.inputs[token].map(\.bitPattern))
        }
    }

    func testQ4ExpertUnionMatchesSequentialRouteOrderAndFP16Exactly() throws {
        let execution = try PrefillExecution(context: MetalContext(), maximumChunkSize: 3)
        let columns = 64
        let experts = [
            0: makeExpert(expert: 0, columns: columns, channels: 128),
            1: makeExpert(expert: 1, columns: columns, channels: 128)
        ]
        let inputs = (0..<4).map { token in
            (0..<columns).map { column in Float((token + column) % 7 - 3) / 32 }
        }
        let routes = [
            [UnshardedRoute(expertID: 0, weight: 0.25), UnshardedRoute(expertID: 1, weight: 0.5)],
            [UnshardedRoute(expertID: 1, weight: 0.75)],
            [UnshardedRoute(expertID: 0, weight: 0.5)],
            [UnshardedRoute(expertID: 1, weight: 0.25), UnshardedRoute(expertID: 0, weight: 0.75)]
        ]

        let output = try execution.executeQ4(
            inputs: inputs, routes: routes, experts: experts,
            sequential: { _, input, tokenRoutes in
                try self.q4Oracle(input: input, routes: tokenRoutes, experts: experts, columns: columns)
            }
        )

        XCTAssertEqual(output.stats.chunkCount, 2)
        XCTAssertEqual(output.stats.metalChunkCount, 2)
        XCTAssertEqual(output.stats.fallbackChunkCount, 0)
        for token in inputs.indices {
            let expected = try q4Oracle(input: inputs[token], routes: routes[token], experts: experts, columns: columns)
            for col in 0..<columns {
                XCTAssertEqual(output.values[token][col], expected[col], accuracy: 5e-4)
            }
        }
    }

    func testUnsupportedQ4ShapeUsesSequentialFallbackWithoutChangingArithmetic() throws {
        let execution = try PrefillExecution(context: nil, maximumChunkSize: 2)
        let columns = 64
        let experts = [0: makeExpert(expert: 0, columns: columns, channels: 64)]
        let inputs = [[Float](repeating: 0.25, count: columns)]
        let routes = [[UnshardedRoute(expertID: 0, weight: 0.5)]]

        let output = try execution.executeQ4(
            inputs: inputs, routes: routes, experts: experts,
            sequential: { _, input, tokenRoutes in
                try self.q4Oracle(input: input, routes: tokenRoutes, experts: experts, columns: columns)
            }
        )

        XCTAssertEqual(output.stats.chunkCount, 1)
        XCTAssertEqual(output.stats.metalChunkCount, 0)
        XCTAssertEqual(output.stats.fallbackChunkCount, 1)
        XCTAssertEqual(output.stats.fallbackReasons, ["Q4 channel count 64 is unsupported"])
        let expected = try q4Oracle(input: inputs[0], routes: routes[0], experts: experts, columns: columns)
        XCTAssertEqual(output.values[0].map(\.bitPattern), expected.map(\.bitPattern))
    }

    func testDivergentMetalOutputUsesSequentialFallback() throws {
        let execution = try PrefillExecution(context: MetalContext(), maximumChunkSize: 2)
        let rows = 1
        let columns = 64
        var tileBytes = Data(repeating: 1, count: 68)
        putBF16(1, into: &tileBytes, at: 64)
        let expected = [Float](repeating: -9, count: rows)

        let output = try execution.executeQ8(
            tiles: tileBytes, rows: rows, columns: columns,
            inputs: [[Float](repeating: 1, count: columns)],
            sequential: { _, _ in expected }
        )

        XCTAssertEqual(output.values, [expected])
        XCTAssertEqual(output.stats.metalChunkCount, 0)
        XCTAssertEqual(output.stats.fallbackChunkCount, 1)
        XCTAssertEqual(output.stats.fallbackReasons, ["Q8 Metal output diverged from sequential oracle"])
    }

    func testMissingMetalUsesSequentialFallbackWithoutChangingArithmetic() throws {
        let execution = try PrefillExecution(context: nil, maximumChunkSize: 8)
        let rows = 1
        let columns = 64
        let tiles = Data(repeating: 0, count: rows * 68)
        let inputs = [[Float](repeating: 1, count: columns)]
        let expected = [Float](repeating: 3, count: rows)

        let output = try execution.executeQ8(
            tiles: tiles, rows: rows, columns: columns, inputs: inputs,
            sequential: { _, _ in expected }
        )

        XCTAssertEqual(output.values, [expected])
        XCTAssertEqual(output.stats.fallbackChunkCount, 1)
        XCTAssertEqual(output.stats.fallbackReasons, ["Metal is unavailable"])
    }

    func testDivergentQ4MetalOutputUsesSequentialFallback() throws {
        let execution = try PrefillExecution(context: MetalContext(), maximumChunkSize: 2)
        let columns = 64
        var tensors = makeExpert(expert: 0, columns: columns, channels: 128).tensors
        for stem in ["gate", "up", "down"] {
            tensors[stem] = Data(repeating: 0x11, count: try XCTUnwrap(tensors[stem]).count)
            var scales = Data(repeating: 0, count: try XCTUnwrap(tensors["\(stem)_scales"]).count)
            for offset in stride(from: 0, to: scales.count, by: 2) { putBF16(0.01, into: &scales, at: offset) }
            tensors["\(stem)_scales"] = scales
        }
        let expert = UnshardedRawExpert(layer: 0, expert: 0, tensors: tensors)
        let input = [Float](repeating: 0.25, count: columns)
        let routes = [UnshardedRoute(expertID: 0, weight: 0.25)]
        let expected = [Float](repeating: -9, count: columns)

        let output = try execution.executeQ4(
            inputs: [input], routes: [routes], experts: [0: expert],
            sequential: { _, _, _ in expected }
        )

        XCTAssertEqual(output.values[0].map(\.bitPattern), expected.map(\.bitPattern))
        XCTAssertEqual(output.stats.metalChunkCount, 0)
        XCTAssertEqual(output.stats.fallbackReasons, ["Q4 Metal output diverged from sequential oracle"])
    }

    func testFailureReturnsNoPartialResultsAndDoesNotCallConsumer() throws {
        let execution = try PrefillExecution(context: nil, maximumChunkSize: 1)
        let rows = 1
        let columns = 64
        let tiles = Data(repeating: 0, count: rows * 68)
        var committed: [[Float]] = []
        var calls = 0

        XCTAssertThrowsError(
            try execution.executeQ8(
                tiles: tiles, rows: rows, columns: columns,
                inputs: [[Float](repeating: 1, count: columns), [Float](repeating: 2, count: columns)],
                sequential: { token, _ in
                    calls += 1
                    if token == 1 { throw UnshardedOperatorError.missingTensor("injected") }
                    return [Float(token)]
                },
                consume: { committed = $0.values }
            )
        ) { XCTAssertEqual($0 as? UnshardedOperatorError, .missingTensor("injected")) }
        XCTAssertEqual(calls, 2)
        XCTAssertTrue(committed.isEmpty)
    }

    func testFallbackDiagnosticsAreBounded() throws {
        let execution = try PrefillExecution(context: nil, maximumChunkSize: 1)
        let rows = 1
        let columns = 64
        let output = try execution.executeQ8(
            tiles: Data(repeating: 0, count: rows * 68), rows: rows, columns: columns,
            inputs: Array(repeating: [Float](repeating: 0, count: columns), count: 25),
            sequential: { _, _ in [0] }
        )

        XCTAssertEqual(output.stats.chunkCount, 25)
        XCTAssertEqual(output.stats.fallbackChunkCount, 25)
        XCTAssertEqual(output.stats.fallbackReasons.count, 16)
        XCTAssertEqual(output.stats.omittedFallbackReasonCount, 9)
    }

    func testInvalidRequestFailsBeforeOracleOrMutation() throws {
        let execution = try PrefillExecution(context: nil, maximumChunkSize: 2)
        var calls = 0
        XCTAssertThrowsError(
            try execution.executeQ8(
                tiles: Data(), rows: 1, columns: 64, inputs: [],
                sequential: { _, _ in
                    calls += 1
                    return [0]
                }
            )
        ) { XCTAssertEqual($0 as? PrefillExecutionError, .emptyInput) }
        XCTAssertEqual(calls, 0)
        XCTAssertThrowsError(try PrefillExecution(context: nil, maximumChunkSize: 0)) {
            XCTAssertEqual($0 as? PrefillExecutionError, .invalidMaximumChunkSize(0))
        }
    }

    func testMalformedQ4TensorFallsBackInsteadOfTrapping() throws {
        let execution = try PrefillExecution(context: MetalContext(), maximumChunkSize: 2)
        var expert = makeExpert(expert: 0, columns: 64, channels: 128)
        expert = UnshardedRawExpert(
            layer: 0, expert: 0,
            tensors: expert.tensors.merging(
                ["gate": Data(repeating: 0, count: 1)], uniquingKeysWith: { _, new in new }
            ))
        let expected = [Float](repeating: 0.125, count: 64)
        let output = try execution.executeQ4(
            inputs: [[Float](repeating: 1, count: 64)],
            routes: [[UnshardedRoute(expertID: 0, weight: 1)]], experts: [0: expert],
            sequential: { _, _, _ in expected }
        )
        XCTAssertEqual(output.values, [expected])
        XCTAssertEqual(output.stats.fallbackChunkCount, 1)
    }

    func testInvalidQ4ExpertIdentifierFailsBeforeOracle() throws {
        let execution = try PrefillExecution(context: nil)
        var calls = 0
        XCTAssertThrowsError(
            try execution.executeQ4(
                inputs: [[Float](repeating: 0, count: 64)],
                routes: [[UnshardedRoute(expertID: -1, weight: 1)]], experts: [:],
                sequential: { _, _, _ in
                    calls += 1
                    return [Float](repeating: 0, count: 64)
                }
            )
        ) { XCTAssertEqual($0 as? PrefillExecutionError, .invalidShape("Q4 expert identifier")) }
        XCTAssertEqual(calls, 0)
    }

    func testQ8DimensionOverflowFailsBeforeOracle() throws {
        let execution = try PrefillExecution(context: nil)
        var calls = 0
        XCTAssertThrowsError(
            try execution.executeQ8(
                tiles: Data(), rows: Int.max, columns: 64,
                inputs: [[Float](repeating: 0, count: 64)],
                sequential: { _, _ in
                    calls += 1
                    return []
                }
            )
        ) { XCTAssertEqual($0 as? PrefillExecutionError, .invalidShape("Q8 tiles")) }
        XCTAssertEqual(calls, 0)
    }

    private func q8Oracle(tiles: Data, rows: Int, columns: Int, input: [Float]) -> [Float] {
        let input = input.map { Float(Float16($0)) }
        let groups = columns / 64
        return (0..<rows).map { row in
            var total: Float = 0
            for group in 0..<groups {
                let base = (row * groups + group) * 68
                let scale = bf16(tiles, at: base + 64)
                let bias = bf16(tiles, at: base + 66)
                if scale == 0 && bias == 0 { continue }
                for lane in 0..<64 {
                    total += (Float(tiles[base + lane]) * scale + bias) * input[group * 64 + lane]
                }
            }
            return Float(Float16(total))
        }
    }

    private func q4Oracle(
        input: [Float], routes: [UnshardedRoute], experts: [Int: UnshardedRawExpert], columns: Int
    ) throws -> [Float] {
        let input = input.map { Float(Float16($0)) }
        var output = [Float](repeating: 0, count: columns)
        for route in routes {
            guard let expert = experts[route.expertID] else { continue }
            let channels = try XCTUnwrap(expert.tensors["gate_scales"]).count / ((columns / 64) * 2)
            var hidden = [Float](repeating: 0, count: channels)
            for channel in 0..<channels {
                let gate = try q4Dot(expert, "gate", row: channel, columns: columns, input: input)
                let up = try q4Dot(expert, "up", row: channel, columns: columns, input: input)
                hidden[channel] = (gate / (1 + exp(-gate))) * up
            }
            for column in 0..<columns {
                let down = try q4Dot(expert, "down", row: column, columns: channels, input: hidden)
                output[column] += down * route.weight
            }
        }
        return output.map { Float(Float16($0)) }
    }

    private func q4Dot(
        _ expert: UnshardedRawExpert, _ stem: String, row: Int, columns: Int, input: [Float]
    ) throws -> Float {
        let weights = try XCTUnwrap(expert.tensors[stem])
        let scales = try XCTUnwrap(expert.tensors["\(stem)_scales"])
        let biases = try XCTUnwrap(expert.tensors["\(stem)_biases"])
        var total: Float = 0
        for group in 0..<(columns / 64) {
            let scale = bf16(scales, at: (row * (columns / 64) + group) * 2)
            let bias = bf16(biases, at: (row * (columns / 64) + group) * 2)
            if scale == 0 && bias == 0 { continue }
            for lane in 0..<64 {
                let column = group * 64 + lane
                let byte = weights[(row * columns + column) / 2]
                let code = column.isMultiple(of: 2) ? byte & 0x0F : byte >> 4
                total += (Float(code) * scale + bias) * input[column]
            }
        }
        return total
    }

    private func makeQ8Tiles(rows: Int, columns: Int) -> Data {
        var data = Data(repeating: 0, count: rows * (columns / 64) * 68)
        for row in 0..<rows {
            for group in 0..<(columns / 64) {
                let base = (row * (columns / 64) + group) * 68
                for lane in 0..<64 { data[base + lane] = UInt8((row + group + lane) % 4) }
                putBF16(0.01, into: &data, at: base + 64)
                putBF16(0, into: &data, at: base + 66)
            }
        }
        return data
    }

    private func makeExpert(expert: Int, columns: Int, channels: Int) -> UnshardedRawExpert {
        var tensors: [String: Data] = [:]
        let groups = columns / 64
        let downGroups = channels / 64
        func weights(_ count: Int, seed: Int) -> Data {
            Data((0..<count).map { UInt8((seed + $0 * 7) & 0xFF) })
        }
        func bf16Values(_ count: Int, base: Float, step: Float) -> Data {
            var data = Data(repeating: 0, count: count * 2)
            for index in 0..<count {
                putBF16(base + Float(index) * step, into: &data, at: index * 2)
            }
            return data
        }
        for (stem, seed) in [("gate", expert * 3 + 1), ("up", expert * 3 + 2)] {
            tensors[stem] = weights(channels * columns / 2, seed: seed)
            tensors["\(stem)_scales"] = bf16Values(
                channels * groups, base: 0.002 + Float(expert) * 0.0001, step: 0.00001)
            tensors["\(stem)_biases"] = bf16Values(
                channels * groups, base: -0.01, step: 0.00002)
        }
        tensors["down"] = weights(columns * channels / 2, seed: expert * 3 + 3)
        tensors["down_scales"] = bf16Values(
            columns * downGroups, base: 0.002 + Float(expert) * 0.0001, step: 0.00001)
        tensors["down_biases"] = bf16Values(
            columns * downGroups, base: -0.01, step: 0.00002)
        return UnshardedRawExpert(layer: 0, expert: expert, tensors: tensors)
    }

    private func bf16(_ data: Data, at offset: Int) -> Float {
        let bits = UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }

    private func putBF16(_ value: Float, into data: inout Data, at offset: Int) {
        let bits = BF16.fromFloat(value)
        data[offset] = UInt8(bits & 0xFF)
        data[offset + 1] = UInt8(bits >> 8)
    }
}
