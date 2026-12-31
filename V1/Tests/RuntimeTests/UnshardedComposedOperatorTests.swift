import Foundation
import XCTest
import MetalBackend
@testable import Runtime

final class UnshardedComposedOperatorTests: XCTestCase {
    func testHCReadWriteMatchesIndependentNonlinearOracle() throws {
        let streams = 4, dim = 2560, rank = 320
        let residual = (0..<(streams * dim)).map { Float16(Float($0 % 31) * 0.01 - 0.15) }
        let norm = (0..<(streams * dim)).map { Float($0 % 17) * 0.02 + 0.4 }
        let down = (0..<rank).map { row in
            (0..<(streams * dim)).map { column in Float((row &+ column) % 13) * 0.001 - 0.006 }
        }
        let up = (0..<(streams * dim)).map { row in
            (0..<rank).map { column in Float((row &+ column) % 7) * 0.002 - 0.005 }
        }
        let inject = (0..<streams).map { row in
            (0..<(streams * dim)).map { column in Float((row &+ column) % 5) * 0.003 - 0.004 }
        }
        func dot(_ matrix: [[Float]], _ row: Int, _ input: [Float]) -> Float {
            input.indices.reduce(Float(0)) { $0 + matrix[row][$1] * input[$1] }
        }
        let result = try UnshardedOperators.hcRead(
            residual: residual, norm: norm, hiddenDim: dim, streams: streams, lowRank: rank,
            down: { input in (0..<rank).map { Float(Float16(dot(down, $0, input))) } },
            up: { input in (0..<(streams * dim)).map { Float(Float16(dot(up, $0, input))) } }
        )
        var expectedNorm = [Float](repeating: 0, count: streams * dim)
        for stream in 0..<streams {
            let base = stream * dim
            let sum = (0..<dim).reduce(Float(0)) {
                let value = Float(residual[base + $1])
                return $0 + value * value
            }
            let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
            for column in 0..<dim {
                expectedNorm[base + column] = Float(Float16(Float(residual[base + column]) * scale * norm[base + column]))
            }
        }
        let low = (0..<rank).map { row -> Float in
            let value = dot(down, row, expectedNorm) / 4
            return Float(Float16(value / (1 + exp(-value))))
        }
        var expected = [Float](repeating: 0, count: dim)
        for stream in 0..<streams {
            for column in 0..<dim {
                let index = stream * dim + column
                let mix = Float(Float16(1 / (1 + exp(-dot(up, index, low)))))
                expected[column] += mix * expectedNorm[index]
            }
        }
        let expectedInput = expected.map { Float(Float16($0 / 4)) }
        assertClose(result.input, expectedInput)
        assertClose(result.normalized, expectedNorm)
        for value in result.input + result.normalized { XCTAssertEqual(value, Float(Float16(value))) }
        let written = try UnshardedOperators.hcWrite(
            residual: residual, normalized: expectedNorm, blockOutput: expectedInput,
            hiddenDim: dim, streams: streams,
            inject: { input in (0..<streams).map { Float(Float16(dot(inject, $0, input))) } }
        )
        for stream in 0..<streams {
            let gate = Float(Float16(2 / (1 + exp(-dot(inject, stream, expectedNorm) / 4))))
            for column in 0..<dim {
                let index = stream * dim + column
                XCTAssertEqual(Float(written[index]), Float(Float16(Float(residual[index]) + expectedInput[column] * gate)))
            }
        }
    }

    func testGDNCompositionMatchesIndependentStateAndExpansionOracle() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let state = UnshardedGDNState(geometry: geometry)
        let hk = geometry.gdnKeyHeads, hv = geometry.gdnValueHeads
        let dk = geometry.gdnKeyDim, dv = geometry.gdnValueDim
        let convKernel = geometry.gdnConvKernelSize
        let channels = hk * dk * 2 + hv * dv
        func dense(_ index: Int, _ step: Int, _ scale: Float, _ offset: Float) -> Float {
            let residue = Float((index &* step &+ 11) % 29 - 14)
            return residue * scale + offset
        }
        var qkv = (0..<channels).map { dense($0, 37, 0.012, 0.001) }
        var z = (0..<(hv * dv)).map { dense($0, 19, 0.02, -0.004) }
        var a = (0..<hv).map { dense($0, 13, 0.03, -0.02) }
        var b = (0..<hv).map { dense($0, 7, 0.02, 0.001) }
        let conv = (0..<(channels * convKernel)).map { dense($0, 29, 0.003, 0.0005) }
        let aLog = (0..<hv).map { dense($0, 11, 0.05, 0.01) }
        let dtBias = (0..<hv).map { dense($0, 17, 0.04, 0.005) }
        let norm = (0..<dv).map { 0.7 + Float($0 % 11) * 0.02 }
        qkv = qkv.map { Float(Float16($0)) }
        z = z.map { Float(Float16($0)) }
        a = a.map { Float(Float16($0)) }
        b = b.map { Float(Float16($0)) }
        let recurrenceCount = hv * dk * dv
        state.recurrence = (0..<recurrenceCount).map { dense($0, 41, 0.0007, 0.00003) }
        state.convolution = (0..<(channels * (convKernel - 1))).map {
            Float16(dense($0, 23, 0.001, 0.0005))
        }
        let beforeRecurrence = state.recurrence
        let beforeConvolution = state.convolution
        let result = try UnshardedOperators.gdn(
            qkv: qkv, z: z, a: a, b: b, convolutionWeight: conv,
            aLog: aLog, dtBias: dtBias, normWeight: norm,
            state: state, geometry: geometry
        )

        // Independent convolution oracle over every channel (dense state and weights).
        var expectedConvolutionState = beforeConvolution
        var convolved = [Float](repeating: 0, count: channels)
        for channel in 0..<channels {
            let stateBase = channel * (convKernel - 1)
            let weightBase = channel * convKernel
            var value = Float(beforeConvolution[stateBase]) * conv[weightBase]
            for tap in 1..<(convKernel - 1) {
                value += Float(beforeConvolution[stateBase + tap]) * conv[weightBase + tap]
            }
            value += qkv[channel] * conv[weightBase + convKernel - 1]
            convolved[channel] = Float(Float16(value / (1 + exp(-value))))
            for tap in 0..<(convKernel - 2) {
                expectedConvolutionState[stateBase + tap] = beforeConvolution[stateBase + tap + 1]
            }
            expectedConvolutionState[stateBase + convKernel - 2] = Float16(qkv[channel])
        }
        XCTAssertEqual(state.convolution, expectedConvolutionState)

        for keyHead in 0..<hk {
            for isQuery in [true, false] {
                let base = isQuery ? keyHead * dk : hk * dk + keyHead * dk
                var sum: Float = 0
                for column in 0..<dk {
                    let value = convolved[base + column]
                    sum += value * value
                }
                let rms = 1 / sqrt(sum / Float(dk) + 1e-6)
                let scale = isQuery ? 1 / Float(dk) : 1 / sqrt(Float(dk))
                for column in 0..<dk {
                    convolved[base + column] = Float(Float16(convolved[base + column] * rms * scale))
                }
            }
        }
        assertApproximately(result.convolution, convolved, accuracy: 2e-6, "convolution")

        // Independent recurrence oracle indexed (head * dk + key) * dv + value.
        var expectedRecurrence = beforeRecurrence
        var expectedReadout = [Float](repeating: 0, count: hv * dv)
        for head in 0..<hv {
            let keyHead = head / (hv / hk)
            let qBase = keyHead * dk
            let kBase = hk * dk + keyHead * dk
            let vBase = 2 * hk * dk + head * dv
            let x = a[head] + dtBias[head]
            let softplus = x > 20 ? x : log(1 + exp(x))
            let decay = exp(-exp(aLog[head]) * softplus)
            let beta = 1 / (1 + exp(-b[head]))
            for valueColumn in 0..<dv {
                var prediction: Float = 0
                for keyColumn in 0..<dk {
                    let index = (head * dk + keyColumn) * dv + valueColumn
                    expectedRecurrence[index] *= decay
                    prediction += expectedRecurrence[index] * convolved[kBase + keyColumn]
                }
                let delta = (convolved[vBase + valueColumn] - prediction) * beta
                var output: Float = 0
                for keyColumn in 0..<dk {
                    let index = (head * dk + keyColumn) * dv + valueColumn
                    expectedRecurrence[index] += convolved[kBase + keyColumn] * delta
                    output += expectedRecurrence[index] * convolved[qBase + keyColumn]
                }
                expectedReadout[head * dv + valueColumn] = Float(Float16(output))
            }
        }
        assertApproximately(state.recurrence, expectedRecurrence, accuracy: 2e-6, "recurrence")
        assertApproximately(result.recurrenceOutput, expectedReadout, accuracy: 2e-6, "readout")

        var expectedOutput = [Float](repeating: 0, count: hv * dv)
        for head in 0..<hv {
            var sum: Float = 0
            for column in 0..<dv {
                let value = expectedReadout[head * dv + column]
                sum += value * value
            }
            let scale = 1 / sqrt(sum / Float(dv) + 1e-6)
            for column in 0..<dv {
                let index = head * dv + column
                let value = expectedReadout[index] * scale * norm[column] / (1 + exp(-z[index]))
                expectedOutput[index] = Float(Float16(value))
            }
        }
        assertApproximately(result.output, expectedOutput, accuracy: 2e-6, "output")
    }

    func testQSAFP16HistorySparseSelectionAndGateMatchIndependentOracle() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let state = UnshardedSessionState(geometry: geometry)
        let onesMain = [Float](repeating: 1, count: 256), onesIndex = [Float](repeating: 1, count: 128)
        var last: UnshardedQSAOutput?
        for position in 0..<5 {
            var queryGate = [Float](repeating: 0, count: 24 * 2 * 256)
            queryGate[0] = 1
            var keys = [Float](repeating: 0, count: 2 * 256)
            keys[0] = 1
            var values = [Float](repeating: 0, count: 2 * 256)
            values[0] = Float(position + 1)
            var indexQuery = [Float](repeating: 0, count: 4 * 128)
            indexQuery[0] = 1
            var indexKey = [Float](repeating: 0, count: 128)
            indexKey[0] = 1
            last = try UnshardedOperators.qsa(
                queryGate: queryGate, keys: keys, values: values,
                indexQuery: indexQuery, indexKey: indexKey,
                queryNorm: onesMain, keyNorm: onesMain,
                indexQueryNorm: onesIndex, indexKeyNorm: onesIndex,
                layer: 3, position: position, state: state, geometry: geometry
            )
            XCTAssertEqual(last?.selections, Array(0...position))
            let referenceWeights = (0...position).map { cell -> Float in
                let angle = Float(position - cell)
                return exp(16 * cos(angle))
            }
            let denominator = referenceWeights.reduce(0, +)
            let attention = referenceWeights.enumerated().reduce(Float(0)) {
                $0 + $1.element * Float($1.offset + 1) / denominator
            }
            XCTAssertEqual(try XCTUnwrap(last).output[0], Float(Float16(attention * 0.5)), accuracy: 2e-4)
            XCTAssertEqual(state.qsa(layer: 3).keys.count, (position + 1) * 2 * 256)
        }
        XCTAssertEqual(state.qsa(layer: 3).pooledIndexerKeys.count, 1)
        XCTAssertEqual(state.qsa(layer: 3).rawCurrentBlock.count, 1)
        XCTAssertEqual(last?.scores.count, 2)
    }

    func testQSASelectionMatchesTailBoundaryAndLowerBlockTies() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        XCTAssertEqual(
            UnshardedOperators.select(scores: [Float](repeating: 1, count: 513), visible: 2051, geometry: geometry),
            Array(0..<2051)
        )
        let boundary = UnshardedOperators.select(
            scores: (0..<513).map { Float($0) }, visible: 2052, geometry: geometry
        )
        XCTAssertEqual(boundary.count, 2051)
        XCTAssertEqual(boundary, [0, 1, 2] + Array(4..<2052))
        XCTAssertFalse(boundary.contains(3))
        let tied = UnshardedOperators.select(
            scores: [Float](repeating: 2, count: 514), visible: 2055, geometry: geometry
        )
        XCTAssertEqual(tied, Array(0..<2048) + [2052, 2053, 2054])
        let scores = (0..<513).map { Float(($0 * 37) % 513) }
        let selected = UnshardedOperators.select(scores: scores, visible: 2055, geometry: geometry)
        let ranked: [Int] = scores.indices.sorted { (left: Int, right: Int) -> Bool in
            if scores[left] != scores[right] { return scores[left] > scores[right] }
            return left < right
        }
        var expected = Set([2052, 2053, 2054])
        for block in 0..<512 {
            for offset in 0..<4 { expected.insert(ranked[block] * 4 + offset) }
        }
        XCTAssertEqual(Set(selected), expected)
        XCTAssertEqual(selected, selected.sorted())
    }

    func testWholeExpertQ4AndSharedAdditionMatchIndependentOracle() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let gate = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, 1))
        let up = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, 2))
        let down = Self.q4Matrix(rows: 2560, columns: 640, nonzero: (0, 0, 3))
        var tensors = gate
        for (key, value) in up { tensors["up" + key.dropFirst(4)] = value }
        for (key, value) in down { tensors["down" + key.dropFirst(4)] = value }
        let expert = UnshardedRawExpert(layer: 0, expert: 0, tensors: tensors)
        var input = [Float](repeating: 0, count: 2560)
        input[0] = 2
        let result = try UnshardedOperators.routedExpertDetailed(
            input: input, expert: expert, route: UnshardedRoute(expertID: 0, weight: 0.25), geometry: geometry
        )
        let activated = Float(Float16((2 / (1 + exp(-Float(2)))) * 4))
        let expectedOutput = Float(Float16(activated * 3 * 0.25))
        XCTAssertEqual(result.gate, [2] + [Float](repeating: 0, count: 639))
        XCTAssertEqual(result.up, [4] + [Float](repeating: 0, count: 639))
        XCTAssertEqual(result.activations, [activated] + [Float](repeating: 0, count: 639))
        XCTAssertEqual(result.contribution[0], expectedOutput, accuracy: 0)
        XCTAssertTrue(result.contribution.dropFirst().allSatisfy { $0 == 0 })
        let gateLogit: Float = 0.75
        let combined = UnshardedMath.addShared(
            routed: result.contribution, shared: result.contribution, gateLogit: gateLogit)
        let expectedCombined = Float(
            Float16(
                result.contribution[0] + result.contribution[0] / (1 + exp(-gateLogit))))
        XCTAssertEqual(combined[0], expectedCombined, accuracy: 0)
    }

    func testRoutedExpertDetailedPreservesRawGateUpAndActivationRouteSlotOrder() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        var input = [Float](repeating: 0, count: 2560)
        input[0] = 2
        let down = Self.q4Matrix(rows: 2560, columns: 640, nonzero: (0, 0, 1))
        let routes = [UnshardedRoute(expertID: 7, weight: 0.75), UnshardedRoute(expertID: 3, weight: 0.25)]
        var contributions: [[Float]] = []
        var gates: [Float] = []
        var ups: [Float] = []
        var activations: [Float] = []
        for (slot, route) in routes.enumerated() {
            let gate = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, UInt8(slot + 1)))
            let up = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, 2))
            var tensors = gate
            for (key, value) in up { tensors["up" + key.dropFirst(4)] = value }
            for (key, value) in down { tensors["down" + key.dropFirst(4)] = value }
            let expert = UnshardedRawExpert(layer: 0, expert: route.expertID, tensors: tensors)
            let result = try UnshardedOperators.routedExpertDetailed(
                input: input, expert: expert, route: route, geometry: geometry)
            contributions.append(result.contribution)
            gates.append(contentsOf: result.gate)
            ups.append(contentsOf: result.up)
            activations.append(contentsOf: result.activations)
        }
        var expectedGates: [Float] = []
        var expectedUps: [Float] = []
        var expected: [Float] = []
        for slot in routes.indices {
            let gateValue = Float(slot + 1) * 2
            let activated = Float(Float16(gateValue / (1 + exp(-gateValue)) * 4))
            expectedGates.append(gateValue)
            expectedGates.append(contentsOf: [Float](repeating: 0, count: 639))
            expectedUps.append(4)
            expectedUps.append(contentsOf: [Float](repeating: 0, count: 639))
            expected.append(activated)
            expected.append(contentsOf: [Float](repeating: 0, count: 639))
        }
        XCTAssertEqual(gates, expectedGates)
        XCTAssertEqual(ups, expectedUps)
        XCTAssertEqual(activations, expected)
        XCTAssertEqual(gates.count, routes.count * 640)
        XCTAssertEqual(ups.count, routes.count * 640)
        XCTAssertEqual(activations.count, routes.count * 640)
        XCTAssertEqual(contributions.count, routes.count)
    }

    func testRoutedQ4KeepsGateAndUpFP32UntilCombinedActivation() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        var gate = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, 1))
        var up = Self.q4Matrix(rows: 640, columns: 2560, nonzero: (0, 0, 1))
        let down = Self.q4Matrix(rows: 2560, columns: 640, nonzero: (0, 0, 3))
        let scaleBits = BF16.fromFloat(0.51).littleEndian
        for (stem, tensor) in [("gate", gate), ("up", up)] {
            var scales = try XCTUnwrap(tensor["gate_scales"])
            withUnsafeBytes(of: scaleBits) { scales.replaceSubrange(0..<2, with: $0) }
            if stem == "gate" { gate["gate_scales"] = scales } else { up["gate_scales"] = scales }
        }
        var tensors = gate
        for (key, value) in up { tensors["up" + key.dropFirst(4)] = value }
        for (key, value) in down { tensors["down" + key.dropFirst(4)] = value }
        var input = [Float](repeating: 0, count: 2560)
        input[0] = Float(Float16(0.04))
        let result = try UnshardedOperators.routedExpertDetailed(
            input: input,
            expert: UnshardedRawExpert(layer: 0, expert: 0, tensors: tensors),
            route: UnshardedRoute(expertID: 0, weight: 1), geometry: geometry
        )
        let gateAndUp = Float(BF16.toFloat(scaleBits)) * Float(Float16(0.04))
        XCTAssertEqual(result.gate[0], gateAndUp)
        XCTAssertEqual(result.up[0], gateAndUp)
        XCTAssertNotEqual(result.gate[0], Float(Float16(result.gate[0])))
        let exactActivation = Float(Float16((gateAndUp / (1 + exp(-gateAndUp))) * gateAndUp))
        let roundedInputs = Float(Float16(gateAndUp))
        let extraRoundingActivation = Float(Float16((roundedInputs / (1 + exp(-roundedInputs))) * roundedInputs))
        XCTAssertNotEqual(exactActivation, extraRoundingActivation)
        XCTAssertEqual(result.contribution[0], exactActivation * 3)
        XCTAssertNotEqual(exactActivation * 3, extraRoundingActivation * 3)
    }

    func testPLECompositionMatchesIndependentHistoryAndResidualOracle() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let wide = geometry.hcStreams * geometry.hiddenDim
        let residual = (0..<wide).map { Float16(Float($0 % 19) * 0.02 - 0.18) }
        let history = (0..<9).map { row in
            (0..<wide).map { Float16(Float(($0 + row * 3) % 23) * 0.01 - 0.1) }
        }
        let key = (0..<wide).map { Float(Float16(Float($0 % 29) * 0.03 - 0.4)) }
        let value = (0..<geometry.hiddenDim).map { Float(Float16(Float($0 % 13) * 0.04 - 0.2)) }
        let normKey = (0..<wide).map { Float($0 % 7) * 0.05 + 0.6 }
        let normQuery = (0..<wide).map { Float($0 % 11) * 0.03 + 0.7 }
        let normConv = (0..<wide).map { Float($0 % 5) * 0.07 + 0.5 }
        let conv = (0..<(wide * 4)).map { Float($0 % 17) * 0.02 - 0.15 }
        let result = try UnshardedOperators.ple(
            residual: residual, history: history, key: key, value: value,
            normKey: normKey, normQuery: normQuery, normConv: normConv,
            convolutionWeight: conv, geometry: geometry
        )
        func normalized(_ input: [Float], _ weight: [Float], _ stream: Int, _ column: Int) -> Float {
            let base = stream * geometry.hiddenDim
            let sum = (0..<geometry.hiddenDim).reduce(Float(0)) {
                $0 + input[base + $1] * input[base + $1]
            }
            return Float(Float16(input[base + column] / sqrt(sum / Float(geometry.hiddenDim) + 1e-6) * weight[base + column]))
        }
        for stream in 0..<geometry.hcStreams {
            let score = Float(
                Float16(
                    (0..<geometry.hiddenDim).reduce(Float(0)) {
                        $0 + normalized(key, normKey, stream, $1)
                            * normalized(residual.map(Float.init), normQuery, stream, $1)
                    } / sqrt(Float(geometry.hiddenDim))))
            let root = sqrt(max(abs(score), 1e-6))
            let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
            var expectedGated = [Float](repeating: 0, count: wide)
            for column in 0..<geometry.hiddenDim {
                let index = stream * geometry.hiddenDim + column
                expectedGated[index] = Float(Float16(value[column] * gate))
            }
            for column in 0..<geometry.hiddenDim {
                let index = stream * geometry.hiddenDim + column
                let expectedNormalized = normalized(expectedGated, normConv, stream, column)
                XCTAssertEqual(result.gated[index], expectedGated[index], accuracy: 0)
                XCTAssertEqual(result.normalized[index], expectedNormalized, accuracy: 0)
                let convolutionAccumulator =
                    conv[index * 4] * Float(history[0][index])
                    + conv[index * 4 + 1] * Float(history[3][index])
                    + conv[index * 4 + 2] * Float(history[6][index])
                    + conv[index * 4 + 3] * expectedNormalized
                let expectedConvolution = Float(Float16(convolutionAccumulator / (1 + exp(-convolutionAccumulator))))
                XCTAssertEqual(result.convolution[index], expectedConvolution, accuracy: 0)
                let firstAddition = Float16(Float(residual[index]) + expectedGated[index])
                let expected = Float16(Float(firstAddition) + expectedConvolution)
                XCTAssertEqual(result.residual[index], expected)
            }
        }
    }

    func testFullRunnerPopulatesDetailedTraceAndAdvancesFivePositions() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let weights = ScriptedWeights()
        let runner = UnshardedModelRunner(geometry: geometry, weightStore: weights)
        let state = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        for position in 0..<5 {
            let result = try runner.forward(token: position + 1, position: position, state: state, trace: &trace)
            XCTAssertEqual(result.outputToken, 0)
            XCTAssertEqual(result.finalLogits, [Float](repeating: 0, count: geometry.vocabSize))
        }
        XCTAssertEqual(weights.headRows, 5 * geometry.vocabSize)
        XCTAssertEqual(weights.expertReads, 5 * 48 * 10)
        XCTAssertEqual(state.pleTokens, [1, 2, 3, 4, 5])
        XCTAssertEqual(state.qsa(layer: 3).keys.count, 5 * 2 * 256)
        XCTAssertEqual(state.qsa(layer: 3).pooledIndexerKeys.count, 1)
        XCTAssertEqual(state.nextPosition, 5)
        for layer in 0..<48 {
            let route = try XCTUnwrap(trace.layers.first { $0.layer == layer && $0.name == "router.top10" })
            XCTAssertEqual(route.routes.map(\.expertID), Array(0..<10))
            XCTAssertEqual(route.routes.map(\.weight), [Float](repeating: Float(Float16(0.1)), count: 10))
        }
        for layer in 0...3 {
            for name in ["attention.hc_read", "attention.output", "mlp.hc_read", "mlp.output"] {
                XCTAssertNotNil(trace.layers.first { $0.layer == layer && $0.name == name })
            }
        }
        let ple = try XCTUnwrap(trace.layers.first { $0.layer == 1 && $0.name == "ple.gather" })
        XCTAssertEqual(ple.pleRows, 16)
        XCTAssertEqual(ple.shape, [2560])
        let qsaEntries = trace.layers.filter { $0.layer == 3 && $0.name == "qsa.selection" }
        XCTAssertEqual(qsaEntries.count, 5)
        let qsa = try XCTUnwrap(qsaEntries.last)
        XCTAssertEqual(qsa.position, 4)
        XCTAssertEqual(qsa.qsaSelections, [0, 1, 2, 3, 4])
        XCTAssertNotNil(trace.layers.first { $0.layer == 48 && $0.name == "final.mixer" })
        XCTAssertThrowsError(try runner.forward(token: 6, position: 0, state: state, trace: &trace)) {
            XCTAssertEqual($0 as? UnshardedModelRunnerError, .invalidPosition(expected: 5, actual: 0))
        }
    }

    private static func q4Matrix(
        rows: Int, columns: Int, nonzero: (row: Int, column: Int, value: UInt8)
    ) -> [String: Data] {
        var weights = Data(count: rows * columns / 2)
        let index = nonzero.row * columns / 2 + nonzero.column / 2
        weights[index] = nonzero.value << UInt8((nonzero.column % 2) * 4)
        var scales = Data(count: rows * (columns / 64) * 2)
        let biases = Data(count: scales.count)
        let group = (nonzero.row * (columns / 64) + nonzero.column / 64) * 2
        scales[group + 1] = 0x3F
        scales[group] = 0x80
        return ["gate": weights, "gate_scales": scales, "gate_biases": biases]
    }

    private func assertClose(_ actual: [Float], _ expected: [Float], accuracy: Float = 2e-4) {
        XCTAssertEqual(actual.count, expected.count)
        for index in actual.indices { XCTAssertEqual(actual[index], expected[index], accuracy: accuracy, "index \(index)") }
    }

    private func assertApproximately(
        _ actual: [Float], _ expected: [Float], accuracy: Float, _ label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        guard actual.count == expected.count else { return }
        if let index = actual.indices.first(where: { !(abs(actual[$0] - expected[$0]) <= accuracy) }) {
            XCTFail(
                "\(label)[\(index)]: \(actual[index]) != \(expected[index]) (accuracy \(accuracy))",
                file: file, line: line)
        }
    }
}

class ScriptedWeights: UnshardedWeightProviding {
    var headRows = 0, expertReads = 0
    var embeddingTokens: [Int] = []
    var failingName: String?
    var didFail = false

    func q8GEMV(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        if name == failingName, !didFail {
            didFail = true
            throw UnshardedOperatorError.missingTensor("injected: " + name)
        }
        return [Float](repeating: 0, count: rows)
    }
    func q8GEMVUnrounded(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        try q8GEMV(named: name, rows: rows, columns: columns, input: input)
    }
    func bf16Vector(named name: String, expectedCount: Int) throws -> [Float] {
        [Float](repeating: 0, count: expectedCount)
    }
    func embeddingRow(tokenID: Int) throws -> [Float] {
        embeddingTokens.append(tokenID)
        return [Float](repeating: 0.25, count: 2560)
    }
    func lmHeadRow(tokenID: Int) throws -> [Float] {
        headRows += 1
        return [Float](repeating: 0, count: 2560)
    }
    func pleGather(token: Int, previousTokens: [Int]) throws -> UnshardedPLEGather {
        UnshardedPLEGather(rows: Array(0..<16), values: [Float16](repeating: 0, count: 2560))
    }
    func readWholeExpert(layer: Int, expert: Int) throws -> UnshardedRawExpert {
        expertReads += 1
        let gate = Data(count: 640 * 2560 / 2), gateScales = Data(count: 640 * (2560 / 64) * 2)
        let down = Data(count: 2560 * 640 / 2), downScales = Data(count: 2560 * (640 / 64) * 2)
        return UnshardedRawExpert(
            layer: layer, expert: expert,
            tensors: [
                "gate": gate, "gate_scales": gateScales, "gate_biases": gateScales,
                "up": gate, "up_scales": gateScales, "up_biases": gateScales,
                "down": down, "down_scales": downScales, "down_biases": downScales
            ])
    }
}
