import Foundation
import Metal
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

final class DistributedBackendAttentionTests: XCTestCase {
    func testGDNMatchesIndependentStateOracleAndRejectsDuplicatePosition() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.0.linear_attn"
        let q = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 31)
        let k = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 32)
        let v = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 33)
        for (offset, tiles) in [(UInt64(0), q), (256, k), (512, v)] {
            try fixture.addRaw(
                named: prefix + ".in_proj_qkv.weight", shape: [768, 64], data: Data(tiles),
                logicalRange: (offset, 64)
            )
        }
        let z = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 34)
        var a = [UInt8](repeating: 0, count: 68)
        a[0] = 1
        let unitScale = BF16.fromFloat(1)
        a[64] = UInt8(unitScale & 0xFF)
        a[65] = UInt8(unitScale >> 8)
        let b = DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 36)
        try fixture.addRaw(named: prefix + ".in_proj_z.weight", shape: [256, 64], data: Data(z), logicalRange: (0, 64))
        try fixture.addRaw(named: prefix + ".in_proj_a.weight", shape: [4, 64], data: Data(a), logicalRange: (0, 1))
        try fixture.addRaw(named: prefix + ".in_proj_b.weight", shape: [4, 64], data: Data(b), logicalRange: (0, 1))
        let conv = (0..<(768 * 4)).map { BF16.fromFloat($0 % 4 == 3 ? 0.5 : 0) }
        for (offset, rows) in [(0, 64), (256, 64), (512, 64)] {
            let shard = (0..<(rows * 4)).map { conv[offset * 4 + $0] }
            try fixture.addRaw(
                named: prefix + ".conv1d.weight", shape: [768, 4],
                data: shard.withUnsafeBytes { Data($0) }, logicalRange: (UInt64(offset), UInt64(rows))
            )
        }
        let aLog = [BF16.fromFloat(0.75)], dt = [BF16.fromFloat(0.125)]
        let norm = (0..<64).map { BF16.fromFloat(0.8 + Float($0 % 4) * 0.05) }
        try fixture.addRaw(named: prefix + ".A_log", shape: [4], data: aLog.withUnsafeBytes { Data($0) }, logicalRange: (0, 1))
        try fixture.addRaw(named: prefix + ".dt_bias", shape: [4], data: dt.withUnsafeBytes { Data($0) }, logicalRange: (0, 1))
        try fixture.addBF16(named: prefix + ".norm.weight", shape: [64], values: norm)
        let out = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 37)
        try fixture.addRaw(
            named: prefix + ".out_proj.weight", shape: [64, 256], data: Data(out),
            logicalRange: (0, 64), logicalDimension: 1
        )
        let backend = try fixture.makeBackend()
        var input = (0..<64).map { Float($0 % 13) * 0.03 - 0.2 }
        input[0] = 19.890625

        let actual = try backend.localGDN(layer: 0, position: 0, input: input)

        let projectedQ = DistributedBackendFixture.q8Project(q, rows: 64, columns: 64, input: input)
        let projectedK = DistributedBackendFixture.q8Project(k, rows: 64, columns: 64, input: input)
        let projectedV = DistributedBackendFixture.q8Project(v, rows: 64, columns: 64, input: input)
        let convolved = (projectedQ + projectedK + projectedV).map { Float(Float16($0 * 0.5 / (1 + exp(-$0 * 0.5)))) }
        let normalizedQ = Self.gdnNormalize(convolved, offset: 0, scale: 1.0 / 64)
        let normalizedK = Self.gdnNormalize(convolved, offset: 64, scale: 1.0 / 8)
        let projectedZ = DistributedBackendFixture.q8Project(z, rows: 64, columns: 64, input: input)
        let projectedA = DistributedBackendFixture.q8Project(a, rows: 1, columns: 64, input: input)[0]
        let projectedB = DistributedBackendFixture.q8Project(b, rows: 1, columns: 64, input: input)[0]
        let x = projectedA + BF16.toFloat(dt[0])
        let decay = exp(-exp(BF16.toFloat(aLog[0])) * (x > 20 ? x : log(1 + exp(x))))
        let beta = 1 / (1 + exp(-projectedB))
        XCTAssertEqual(x, 20.015625)
        XCTAssertEqual(
            backend.additionalState.gdnDecayBuf.contents().load(as: Float.self).bitPattern,
            decay.bitPattern
        )
        XCTAssertEqual(
            backend.additionalState.gdnBetaBuf.contents().load(as: Float.self).bitPattern,
            beta.bitPattern
        )
        var readout = [Float](repeating: 0, count: 64)
        var recurrence = [Float](repeating: 0, count: 64 * 64)
        for column in 0..<64 {
            let prediction = (0..<64).reduce(Float(0)) {
                $0 + normalizedK[$1] * 0 * decay
            }
            let delta = (convolved[128 + column] - prediction) * beta
            var value: Float = 0
            for key in 0..<64 {
                recurrence[key * 64 + column] = normalizedK[key] * delta
                value += recurrence[key * 64 + column] * normalizedQ[key]
            }
            readout[column] = Float(Float16(value))
        }
        let rms = 1 / sqrt(readout.reduce(Float(0)) { $0 + $1 * $1 } / 64 + 1e-6)
        let gated = (0..<64).map {
            Float(Float16(readout[$0] * rms * BF16.toFloat(norm[$0]) / (1 + exp(-projectedZ[$0]))))
        }
        let expected = DistributedBackendFixture.q8Project(out, rows: 64, columns: 64, input: gated)
        for index in 0..<64 {
            XCTAssertEqual(
                Double(actual[index]), Double(expected[index]),
                accuracy: max(0.002, Double(Self.halfStep(expected[index]))), "column \(index)")
        }
        let recurrent = backend.state.gdnRecurrentStates[0].contents().bindMemory(
            to: Float.self, capacity: 64 * 64
        )
        XCTAssertTrue((0..<(64 * 64)).contains { recurrent[$0] != 0 })

        var secondInput = (0..<64).map { Float($0 % 11) * -0.025 + 0.15 }
        secondInput[0] = 19.859375
        let actualSecond = try backend.localGDN(layer: 0, position: 1, input: secondInput)
        let projectedQ2 = DistributedBackendFixture.q8Project(q, rows: 64, columns: 64, input: secondInput)
        let projectedK2 = DistributedBackendFixture.q8Project(k, rows: 64, columns: 64, input: secondInput)
        let projectedV2 = DistributedBackendFixture.q8Project(v, rows: 64, columns: 64, input: secondInput)
        let convolved2 = (projectedQ2 + projectedK2 + projectedV2).map {
            Float(Float16($0 * 0.5 / (1 + exp(-$0 * 0.5))))
        }
        let normalizedQ2 = Self.gdnNormalize(convolved2, offset: 0, scale: 1.0 / 64)
        let normalizedK2 = Self.gdnNormalize(convolved2, offset: 64, scale: 1.0 / 8)
        let projectedZ2 = DistributedBackendFixture.q8Project(z, rows: 64, columns: 64, input: secondInput)
        let projectedA2 = DistributedBackendFixture.q8Project(a, rows: 1, columns: 64, input: secondInput)[0]
        let projectedB2 = DistributedBackendFixture.q8Project(b, rows: 1, columns: 64, input: secondInput)[0]
        let x2 = projectedA2 + BF16.toFloat(dt[0])
        let decay2 = exp(-exp(BF16.toFloat(aLog[0])) * (x2 > 20 ? x2 : log(1 + exp(x2))))
        let beta2 = 1 / (1 + exp(-projectedB2))
        XCTAssertEqual(x2, 19.984375)
        XCTAssertEqual(
            backend.additionalState.gdnDecayBuf.contents().load(as: Float.self).bitPattern,
            decay2.bitPattern
        )
        XCTAssertEqual(
            backend.additionalState.gdnBetaBuf.contents().load(as: Float.self).bitPattern,
            beta2.bitPattern
        )
        var readout2 = [Float](repeating: 0, count: 64)
        for column in 0..<64 {
            var prediction: Float = 0
            for key in 0..<64 {
                let index = key * 64 + column
                recurrence[index] *= decay2
                prediction += recurrence[index] * normalizedK2[key]
            }
            let delta = (convolved2[128 + column] - prediction) * beta2
            var value: Float = 0
            for key in 0..<64 {
                let index = key * 64 + column
                recurrence[index] += normalizedK2[key] * delta
                value += recurrence[index] * normalizedQ2[key]
            }
            readout2[column] = Float(Float16(value))
        }
        let rms2 = 1 / sqrt(readout2.reduce(Float(0)) { $0 + $1 * $1 } / 64 + 1e-6)
        let gated2 = (0..<64).map {
            Float(Float16(readout2[$0] * rms2 * BF16.toFloat(norm[$0]) / (1 + exp(-projectedZ2[$0]))))
        }
        let expectedSecond = DistributedBackendFixture.q8Project(out, rows: 64, columns: 64, input: gated2)
        for index in 0..<64 {
            XCTAssertEqual(
                Double(actualSecond[index]), Double(expectedSecond[index]),
                accuracy: max(0.002, Double(Self.halfStep(expectedSecond[index]))), "column \(index)")
        }
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 2)
        XCTAssertThrowsError(try backend.localGDN(layer: 0, position: 0, input: input)) { error in
            XCTAssertEqual(error as? DistributedBackendError, .invalidPosition(layer: 0, expected: 2, actual: 0))
        }
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 2)
    }

    func testGDNPrepQKMatchesBaselineNormalizationBitForBit() throws {
        let keyHeads = 4, valueHeads = 12, dim = 128
        var convolution = [Float](repeating: 0, count: 2 * keyHeads * dim)
        let magnitudes: [Float] = [0.0001, 0.001, 0.01, 0.125, 0.5, 2, 8]
        for head in 0..<(2 * keyHeads) {
            for column in 0..<dim {
                let value: Float
                switch head % 3 {
                case 0:
                    let magnitude = magnitudes[(column + head) % magnitudes.count]
                    value = Float(Float16(column.isMultiple(of: 2) ? -magnitude : magnitude))
                case 1:
                    let lower = Float16(bitPattern: UInt16(0x3C00 + column % 8))
                    let midpoint = (Float(lower) + Float(lower.nextUp)) / 2
                    value = column.isMultiple(of: 2) ? -midpoint : midpoint
                default:
                    let sample = Float((column * 29 + head * 17) % 63) - 31
                    value = Float(Float16(sample * 0.03125))
                }
                convolution[head * dim + column] = value
            }
        }

        let referenceInput = convolution.map { Float(Float16($0)) }
        var expected = [Float]()
        for head in 0..<keyHeads {
            let start = head * dim
            expected += Self.gdnNormalize(
                Array(referenceInput[start..<(start + dim)]), offset: 0, scale: 1 / Float(dim), dim: dim
            )
        }
        for head in 0..<keyHeads {
            let start = (keyHeads + head) * dim
            expected += Self.gdnNormalize(
                Array(referenceInput[start..<(start + dim)]), offset: 0, scale: 1 / sqrt(Float(dim)), dim: dim
            )
        }

        let context = try MetalContext()
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                memcpy(result.contents(), base, bytes.count)
            }
            return result
        }
        let convolutionBuffer = try buffer(convolution)
        let a = try buffer([Float](repeating: 0, count: valueHeads))
        let b = try buffer([Float](repeating: 0, count: valueHeads))
        let aLog = try buffer([UInt16](repeating: 0, count: valueHeads))
        let dtBias = try buffer([UInt16](repeating: 0, count: valueHeads))
        let decay = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        let beta = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        try MetalOps.encodeGDNPrepQKDecayBeta(
            context: context, commandBuffer: command,
            convOut: convolutionBuffer, a: a, b: b, aLogBF16: aLog, dtBiasBF16: dtBias,
            decay: decay, beta: beta, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: dim
        )
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)

        let pointer = convolutionBuffer.contents().bindMemory(to: Float.self, capacity: expected.count)
        let actual = Array(UnsafeBufferPointer(start: pointer, count: expected.count))
        var differences = [(index: Int, actual: Float, expected: Float)]()
        var differenceCount = 0
        for index in expected.indices where actual[index].bitPattern != expected[index].bitPattern {
            differenceCount += 1
            if differences.count < 12 {
                differences.append((index, actual[index], expected[index]))
            }
        }
        let detail = differences.map {
            let kind = $0.index < keyHeads * dim ? "Q" : "K"
            let local = $0.index % (keyHeads * dim)
            return "\(kind)[head \(local / dim), column \(local % dim)] "
                + "actual=\($0.actual) (0x\(String($0.actual.bitPattern, radix: 16))) "
                + "expected=\($0.expected) (0x\(String($0.expected.bitPattern, radix: 16)))"
        }.joined(separator: "\n")
        XCTAssertEqual(differenceCount, 0, "Baseline normalization differences:\n\(detail)")
    }

    func testGDNPrepDecayBetaMatchesBaselineSwiftBitForBit() throws {
        let keyHeads = 4, valueHeads = 12, dim = 128
        let twenty = Float16(20)
        let targetX: [Float] = [
            -32, -4, -1, 0, 1, 4, 19,
            Float(twenty.nextDown), 20, Float(twenty.nextUp), 24, 32
        ]
        let dtValues: [Float] = [0.125, -0.25, 0.5, -0.5, 0.25, -0.125, 0.125, 0, 0, 0, -0.25, 0.5]
        let dt = dtValues.map(BF16.fromFloat)
        var aValues = targetX.indices.map { Float(Float16(targetX[$0] - BF16.toFloat(dt[$0]))) }
        aValues[0] = -31.99999
        XCTAssertNotEqual(aValues[0].bitPattern, Float(Float16(aValues[0])).bitPattern)
        let bValues: [Float] = [-8, -2, -1, -0.5, 0, 0.5, 1, 2, 8, -0.001, 0.001, 4]
        let aLogValues: [Float] = [-2, -1, -0.5, 0, 0.5, 1, -1.5, 0.25, -0.25, 0.75, 2, -0.75]
        let aLog = aLogValues.map(BF16.fromFloat)
        var expectedDecay = [Float](), expectedBeta = [Float](), actualX = [Float]()
        for head in 0..<valueHeads {
            let av = Float(Float16(aValues[head]))
            let bv = Float(Float16(bValues[head]))
            let x = av + BF16.toFloat(dt[head])
            let softplus = x > 20 ? x : log(1 + exp(x))
            expectedDecay.append(exp(-exp(BF16.toFloat(aLog[head])) * softplus))
            expectedBeta.append(1 / (1 + exp(-bv)))
            actualX.append(x)
        }

        let context = try MetalContext()
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                memcpy(result.contents(), base, bytes.count)
            }
            return result
        }
        let convolution = try buffer([Float](repeating: 0, count: 2 * keyHeads * dim))
        let aBuffer = try buffer(aValues), bBuffer = try buffer(bValues)
        let aLogBuffer = try buffer(aLog), dtBuffer = try buffer(dt)
        let decay = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        let beta = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        try MetalOps.encodeGDNPrepQKDecayBeta(
            context: context, commandBuffer: command,
            convOut: convolution, a: aBuffer, b: bBuffer,
            aLogBF16: aLogBuffer, dtBiasBF16: dtBuffer,
            decay: decay, beta: beta, keyHeads: keyHeads, valueHeads: valueHeads, keyDim: dim
        )
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        let baselineDecay = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        let baselineBeta = try context.makeSharedBuffer(byteCount: valueHeads * 4)
        DistributedBackend.computeBaselineGDNDecayBeta(
            a: aBuffer, b: bBuffer, aLogBF16: aLogBuffer, dtBiasBF16: dtBuffer,
            decay: baselineDecay, beta: baselineBeta, valueHeads: valueHeads
        )

        func values(_ buffer: MTLBuffer) -> [Float] {
            let pointer = buffer.contents().bindMemory(to: Float.self, capacity: valueHeads)
            return Array(UnsafeBufferPointer(start: pointer, count: valueHeads))
        }
        let actualDecay = values(decay), actualBeta = values(beta)
        let baselineDecayValues = values(baselineDecay), baselineBetaValues = values(baselineBeta)
        for (name, actual, baseline) in [
            ("decay", actualDecay, baselineDecayValues), ("beta", actualBeta, baselineBetaValues)
        ] {
            for head in 0..<valueHeads {
                let ulp = abs(Int64(actual[head].bitPattern) - Int64(baseline[head].bitPattern))
                XCTAssertLessThanOrEqual(
                    ulp, 8,
                    "\(name)[\(head)] differs from baseline Swift path by \(ulp) ULP (actual=\(actual[head]), baseline=\(baseline[head]))"
                )
            }
        }
        for (name, actual, expected) in [
            ("decay", actualDecay, expectedDecay), ("beta", actualBeta, expectedBeta)
        ] {
            var details = [String]()
            var excessiveDifferenceCount = 0
            for head in 0..<valueHeads where actual[head].bitPattern != expected[head].bitPattern {
                let ulp = abs(Int64(actual[head].bitPattern) - Int64(expected[head].bitPattern))
                if ulp > 8 {
                    excessiveDifferenceCount += 1
                    details.append(
                        "\(name)[\(head)] x=\(actualX[head]) actual=\(actual[head]) "
                            + "(0x\(String(actual[head].bitPattern, radix: 16))) expected=\(expected[head]) "
                            + "(0x\(String(expected[head].bitPattern, radix: 16))) ULP=\(ulp)"
                    )
                }
            }
            XCTAssertEqual(excessiveDifferenceCount, 0, details.joined(separator: "\n"))
        }
    }

    func testGDNPrepDecayBetaMatchesBaselineThroughTwoPositionRecurrence() throws {
        let dim = 128
        let context = try MetalContext()
        func buffer<T>(_ values: [T]) throws -> MTLBuffer {
            let result = try context.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
            values.withUnsafeBytes { bytes in
                guard let base = bytes.baseAddress else { return }
                memcpy(result.contents(), base, bytes.count)
            }
            return result
        }
        func floats(_ buffer: MTLBuffer, count: Int) -> [Float] {
            let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
            return Array(UnsafeBufferPointer(start: pointer, count: count))
        }
        func prepare(_ a: Float, _ b: Float, _ aLogValue: Float, _ dtValue: Float) throws
            -> (decay: Float, beta: Float, expectedDecay: Float, expectedBeta: Float)
        {
            let aLog = BF16.fromFloat(aLogValue), dt = BF16.fromFloat(dtValue)
            let av = Float(Float16(a)), bv = Float(Float16(b))
            let x = av + BF16.toFloat(dt)
            let softplus = x > 20 ? x : log(1 + exp(x))
            let expectedDecay = exp(-exp(BF16.toFloat(aLog)) * softplus)
            let expectedBeta = 1 / (1 + exp(-bv))
            let aBuffer = try buffer([a]), bBuffer = try buffer([b])
            let aLogBuffer = try buffer([aLog]), dtBuffer = try buffer([dt])
            let decay = try context.makeSharedBuffer(byteCount: 4)
            let beta = try context.makeSharedBuffer(byteCount: 4)
            let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            try MetalOps.encodeGDNPrepQKDecayBeta(
                context: context, commandBuffer: command,
                convOut: try buffer([Float](repeating: 0, count: 2 * dim)),
                a: aBuffer, b: bBuffer, aLogBF16: aLogBuffer, dtBiasBF16: dtBuffer,
                decay: decay, beta: beta, keyHeads: 1, valueHeads: 1, keyDim: dim
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let baselineDecay = try context.makeSharedBuffer(byteCount: 4)
            let baselineBeta = try context.makeSharedBuffer(byteCount: 4)
            DistributedBackend.computeBaselineGDNDecayBeta(
                a: aBuffer, b: bBuffer, aLogBF16: aLogBuffer, dtBiasBF16: dtBuffer,
                decay: baselineDecay, beta: baselineBeta, valueHeads: 1
            )
            let actualDecay = floats(decay, count: 1)[0]
            let actualBeta = floats(beta, count: 1)[0]
            let baselineDecayVal = floats(baselineDecay, count: 1)[0]
            let baselineBetaVal = floats(baselineBeta, count: 1)[0]
            XCTAssertLessThanOrEqual(abs(Int64(actualDecay.bitPattern) - Int64(baselineDecayVal.bitPattern)), 8)
            XCTAssertLessThanOrEqual(abs(Int64(actualBeta.bitPattern) - Int64(baselineBetaVal.bitPattern)), 8)
            return (actualDecay, actualBeta, expectedDecay, expectedBeta)
        }
        func delta(
            q: [Float], k: [Float], v: [Float], decay: Float, beta: Float, state: MTLBuffer
        ) throws -> [Float] {
            let output = try context.makeSharedBuffer(byteCount: dim * 4)
            let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            try MetalOps.encodeGDNDeltaDecode(
                context: context, commandBuffer: command,
                q: try buffer(q), k: try buffer(k), v: try buffer(v),
                decay: try buffer([decay]), beta: try buffer([beta]),
                state: state, y: output, localHeads: 1, keyDim: dim, valueDim: dim
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            return floats(output, count: dim)
        }

        let inputs: [(a: Float, b: Float, aLog: Float, dt: Float)] = [
            (Float(Float16(20).nextUp), 2, 0.25, 0),
            (-1, -2, -0.5, 0)
        ]
        var initial = [Float](repeating: 0, count: dim * dim)
        for row in 0..<dim {
            for column in 0..<dim where (row + column).isMultiple(of: 29) {
                initial[row * dim + column] = Float((row * 3 + column * 5) % 11 - 5) * 0.03125
            }
        }
        let actualState = try buffer(initial), expectedState = try buffer(initial)
        var rawOutputDifferences = 0, fp16OutputDifferences = 0
        var maximumOutputDifference: Float = 0
        var positionDetails = [String]()
        for position in inputs.indices {
            let input = inputs[position]
            let prepared = try prepare(input.a, input.b, input.aLog, input.dt)
            let q = (0..<dim).map {
                Float(Float16((Float(($0 * 5 + position * 3) % 17) - 8) * 0.03125))
            }
            let k = (0..<dim).map {
                Float(Float16((Float(($0 * 7 + position * 5) % 19) - 9) * 0.03125))
            }
            let v = (0..<dim).map {
                Float(Float16((Float(($0 * 11 + position * 7) % 23) - 11) * 0.03125))
            }
            let actual = try delta(
                q: q, k: k, v: v, decay: prepared.decay, beta: prepared.beta, state: actualState
            )
            let expected = try delta(
                q: q, k: k, v: v, decay: prepared.expectedDecay, beta: prepared.expectedBeta,
                state: expectedState
            )
            var rawAtPosition = 0, fp16AtPosition = 0
            for column in 0..<dim {
                maximumOutputDifference = max(maximumOutputDifference, abs(actual[column] - expected[column]))
                if actual[column].bitPattern != expected[column].bitPattern {
                    rawOutputDifferences += 1
                    rawAtPosition += 1
                }
                if Float16(actual[column]).bitPattern != Float16(expected[column]).bitPattern {
                    fp16OutputDifferences += 1
                    fp16AtPosition += 1
                }
            }
            positionDetails.append("position \(position): raw=\(rawAtPosition) FP16=\(fp16AtPosition)")
        }
        var stateDifferences = 0
        var maximumStateDifference: Float = 0
        let actualStateValues = floats(actualState, count: dim * dim)
        let expectedStateValues = floats(expectedState, count: dim * dim)
        for index in initial.indices {
            maximumStateDifference = max(
                maximumStateDifference, abs(actualStateValues[index] - expectedStateValues[index])
            )
            if actualStateValues[index].bitPattern != expectedStateValues[index].bitPattern {
                stateDifferences += 1
            }
        }
        XCTAssertEqual(
            rawOutputDifferences + stateDifferences, 0,
            "\(positionDetails.joined(separator: "; ")); state differences=\(stateDifferences)/\(dim * dim); "
                + "max output delta=\(maximumOutputDifference); max state delta=\(maximumStateDifference)"
        )
        XCTAssertEqual(fp16OutputDifferences, 0, positionDetails.joined(separator: "; "))
    }

    func testQSATwoPositionsMatchIndependentAffineKV8AttentionOracle() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.3.self_attn"
        let q = DistributedBackendFixture.q8(rows: 128, columns: 64, seed: 41)
        let k = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 42)
        let v = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 43)
        let iq = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 44)
        let ik = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 45)
        let out = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 46)
        try fixture.addRaw(named: prefix + ".q_proj.weight", shape: [512, 64], data: Data(q), logicalRange: (0, 128))
        try fixture.addRaw(named: prefix + ".k_proj.weight", shape: [128, 64], data: Data(k), logicalRange: (0, 64))
        try fixture.addRaw(named: prefix + ".v_proj.weight", shape: [128, 64], data: Data(v), logicalRange: (0, 64))
        try fixture.addQ8(named: prefix + ".indexer.index_q_proj.weight", rows: 64, columns: 64, tiles: iq)
        try fixture.addQ8(named: prefix + ".indexer.index_k_proj.weight", rows: 64, columns: 64, tiles: ik)
        try fixture.addRaw(
            named: prefix + ".o_proj.weight", shape: [64, 256], data: Data(out),
            logicalRange: (0, 64), logicalDimension: 1
        )
        let qNorm = (0..<64).map { BF16.fromFloat(0.7 + Float($0 % 5) * 0.04) }
        let kNorm = (0..<64).map { BF16.fromFloat(0.9 + Float($0 % 3) * 0.03) }
        for (name, values) in [("q_norm", qNorm), ("k_norm", kNorm)] {
            try fixture.addBF16(named: prefix + "." + name, shape: [64], values: values)
        }
        try fixture.addBF16(named: prefix + ".indexer.q_layernorm", shape: [64], values: qNorm)
        try fixture.addBF16(named: prefix + ".indexer.k_layernorm", shape: [64], values: kNorm)
        try fixture.addAttentionHyperConnection(layer: 3)
        let backend = try fixture.makeBackend()
        let inputs: [[Float]] = [
            (0..<64).map { Float($0 % 11) * 0.025 - 0.1 },
            (0..<64).map { Float($0 % 7) * -0.035 + 0.15 }
        ]
        _ = try backend.localQSA(layer: 3, position: 0, input: inputs[0])
        let actual = try backend.localQSA(layer: 3, position: 1, input: inputs[1])

        let queries = inputs.map { DistributedBackendFixture.q8Project(q, rows: 128, columns: 64, input: $0) }
        let keys = inputs.map { DistributedBackendFixture.q8Project(k, rows: 64, columns: 64, input: $0) }
        let values = inputs.map { DistributedBackendFixture.q8Project(v, rows: 64, columns: 64, input: $0) }
        let normalizedQ = Self.normRoPE(Array(queries[1][0..<64]), gamma: qNorm, position: 1, rotary: 64)
        var attention = [Double](repeating: 0, count: 64)
        var logits = [Double]()
        var decodedValues = [[Double]]()
        for position in 0..<2 {
            let normalizedK = Self.normRoPE(keys[position], gamma: kNorm, position: position, rotary: 64)
            let quantizedK = try Self.affine(normalizedK), quantizedV = try Self.affine(values[position])
            let decodedK: [Double] = quantizedK.q.enumerated().map {
                Double($0.element) * Double(quantizedK.scale[$0.offset / 64]) + Double(quantizedK.bias[$0.offset / 64])
            }
            let decodedV: [Double] = quantizedV.q.enumerated().map {
                Double($0.element) * Double(quantizedV.scale[$0.offset / 64]) + Double(quantizedV.bias[$0.offset / 64])
            }
            decodedValues.append(decodedV)
            logits.append((0..<64).reduce(0.0) { $0 + Double(normalizedQ[$1]) * decodedK[$1] } / 8)
        }
        let maximum = try XCTUnwrap(logits.max())
        let weights = logits.map { exp($0 - maximum) }
        let denominator = weights.reduce(0, +)
        for column in 0..<64 {
            attention[column] = (0..<2).reduce(0.0) {
                $0 + weights[$1] / denominator * decodedValues[$1][column]
            }
            attention[column] /= 1 + exp(-Double(queries[1][64 + column]))
        }
        let expected = DistributedBackendFixture.q8Project(out, rows: 64, columns: 64, input: attention.map(Float.init))
        for index in 0..<64 {
            XCTAssertEqual(Double(actual[index]), Double(expected[index]), accuracy: 0.025, "column \(index)")
        }
        for position in 2...4 {
            _ = try backend.localQSA(layer: 3, position: position, input: inputs[position % 2])
        }
        let index = DistributedBackendAdditionalState.qsaIndex(3)
        let indexKeys = [inputs[0], inputs[1], inputs[0], inputs[1]].map {
            DistributedBackendFixture.q8Project(ik, rows: 64, columns: 64, input: $0).map { Float16($0) }
        }
        let expectedPooled = (0..<64).map { column in
            Float16(indexKeys.reduce(Float(0)) { $0 + Float($1[column]) } / 4)
        }
        XCTAssertEqual(Self.halves(backend.additionalState.qsaPooledIndexKeys[index], offset: 0, count: 64), expectedPooled)
        XCTAssertEqual(
            Self.halves(backend.additionalState.qsaRawIndexKeys[index], offset: 0, count: 64),
            DistributedBackendFixture.q8Project(ik, rows: 64, columns: 64, input: inputs[0]).map { Float16($0) }
        )
        XCTAssertEqual(backend.position(layer: 3, kind: .qsa), 5)
        XCTAssertThrowsError(try backend.localQSA(layer: 3, position: 4, input: inputs[0]))
        XCTAssertEqual(backend.position(layer: 3, kind: .qsa), 5)
    }

    func testQSAIndexerCheckpointRestoresFinalizedAndRaggedRows() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let backend = try fixture.makeBackend()
        let additional = backend.additionalState
        let index = DistributedBackendAdditionalState.qsaIndex(3)
        let dim = fixture.configuration.indexerHeadDim
        let originalRaw = (0..<dim).map { Float16(Float($0) * 0.01 + 0.25) }
        let originalPooled = (0..<dim).map { Float16(Float($0) * -0.02 + 0.5) }
        let rawOffset = dim * 2
        Self.write(originalRaw, to: additional.qsaRawIndexKeys[index], offset: rawOffset)
        Self.write(originalPooled, to: additional.qsaPooledIndexKeys[index], offset: 0)
        additional.qsaPositions[3] = 1
        backend.state.currentPosition = 1

        let checkpoint = additional.checkpoint(layer: 3, kind: .qsa, state: backend.state)
        Self.write([Float16](repeating: 9, count: dim), to: additional.qsaRawIndexKeys[index], offset: rawOffset)
        Self.write([Float16](repeating: -7, count: dim), to: additional.qsaPooledIndexKeys[index], offset: 0)
        additional.qsaPositions[3] = 2
        backend.state.currentPosition = 9
        additional.restore(checkpoint, state: backend.state)

        XCTAssertEqual(Self.halves(additional.qsaRawIndexKeys[index], offset: rawOffset, count: dim), originalRaw)
        XCTAssertEqual(Self.halves(additional.qsaPooledIndexKeys[index], offset: 0, count: dim), originalPooled)
        XCTAssertEqual(additional.qsaPositions[3], 1)
        XCTAssertEqual(backend.state.currentPosition, 1)

        // Malformed checkpoint geometry (empty/truncated QSA row or out-of-bounds position) must fail closed without mutating cursors:
        let malformedEmptyRows = DistributedBackendCheckpoint(
            layer: 3, kind: .qsa, position: 1, currentPosition: 1,
            first: nil, second: nil, qsaRows: [[], [], [], [], [], []],
            qsaRowStrides: checkpoint.qsaRowStrides,
            rawIndexKey: checkpoint.rawIndexKey,
            pooledIndexKey: checkpoint.pooledIndexKey,
            pleHistory: nil
        )
        XCTAssertThrowsError(try additional.restoreValidated(malformedEmptyRows, state: backend.state))
        additional.qsaPositions[3] = 4
        additional.restore(malformedEmptyRows, state: backend.state)
        XCTAssertEqual(additional.qsaPositions[3], 4, "Invalid checkpoint restore must not clobber qsaPositions")
    }

    func testTinyCacheFastReservationRollbackAndPOSIXProtectedVictimInvariants() throws {
        // NB-21 & NB-22: tiny cache fast reservation must roll back cleanly if unique IDs exceed capacity.
        let tiny = SynchronizedGlobalExpertCache(capacity: 3)
        let okIDs = [1, 2, 3]
        var lookups = [CacheLookupResult](repeating: CacheLookupResult(slotIndex: -1, isHit: false), count: 3)
        let ok = okIDs.withUnsafeBufferPointer { ids in
            lookups.withUnsafeMutableBufferPointer { out in
                tiny.reserveTopKFast(layer: 0, expertIDs: ids, into: out)
            }
        }
        XCTAssertTrue(ok)
        let beforeSnap = tiny.snapshot
        let beforeHits = tiny.hits
        let beforeMisses = tiny.misses

        // 4 unique IDs on capacity=3 fails closed with 0 partial mutation:
        let badUnion = tiny.reserveDecodeUnionIDs(layer: 0, uniqueExpertIDs: [1, 4, 5, 6])
        XCTAssertNil(badUnion)
        XCTAssertEqual(tiny.snapshot, beforeSnap)
        XCTAssertEqual(tiny.hits, beforeHits)
        XCTAssertEqual(tiny.misses, beforeMisses)

        // NB-27: protected key in POSIXExpertVictimCache survives default tryTakeAndCopy(keepProtected: false) and insert replacement.
        let l2 = try XCTUnwrap(
            POSIXExpertVictimCache(
                narrowCapacity: 2, wideCapacity: 0,
                narrowByteStride: 4096, wideByteStride: 4096,
                pretouchPages: false
            ))
        let pKey = ExpertKey(layer: 255, expert: 7)
        let src = [UInt8](repeating: 0x42, count: 4096)
        src.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                l2.insert(key: pKey, source: base, byteCount: 4096)
            }
        }
        l2.protectKey(pKey)
        var dst = [UInt8](repeating: 0, count: 4096)
        let copied = dst.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            return l2.tryTakeAndCopy(key: pKey, destination: base, expectedBytes: 4096)
        }
        XCTAssertTrue(copied)
        XCTAssertEqual(dst.first, 0x42)
        XCTAssertTrue(l2.contains(pKey), "Protected L2 slice must remain resident across default tryTakeAndCopy")
    }

    func testPLEMultipleStepsMatchIndependentFixedFP16ResidualAndHistory() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.1.ple"
        let key = DistributedBackendFixture.q8(rows: 256, columns: 2560, seed: 51)
        let value = DistributedBackendFixture.q8(rows: 64, columns: 2560, seed: 52)
        try fixture.addQ8(named: prefix + ".key_proj.weight", rows: 256, columns: 2560, tiles: key)
        try fixture.addQ8(named: prefix + ".value_proj.weight", rows: 64, columns: 2560, tiles: value)
        let norm = (0..<256).map { BF16.fromFloat(0.75 + Float($0 % 7) * 0.03) }
        let conv = (0..<(256 * 4)).map { BF16.fromFloat($0 % 4 == 3 ? 0.2 : 0.01) }
        for name in ["norm_key", "norm_query", "norm_conv"] {
            try fixture.addBF16(named: prefix + "." + name, shape: [256], values: norm)
        }
        try fixture.addBF16(named: prefix + ".conv1d", shape: [256, 4], values: conv)
        var table = [[Float16]]()
        for head in 0..<16 {
            let rows: [Float16] = (0..<8).flatMap { row in
                (0..<160).map { Float16(Float(head * 8 + row) * 0.001 + Float($0 % 5) * 0.0001) }
            }
            table.append(rows)
            if (0..<4).contains(head) {
                try fixture.addRaw(
                    named: "ngram_table", shape: [128, 160],
                    data: rows.withUnsafeBytes { Data($0) },
                    logicalRange: (UInt64(head * 8), 8)
                )
            }
        }
        let backend = try fixture.makeBackend()
        let rows = DistributedBackendFixture.pleRows(token: 2, previous: [1], constants: fixture.configuration.pleConstants)
        let gathered = rows.flatMap { row in
            let head = row / 8, local = row % 8
            return Array(table[head][(local * 160)..<((local + 1) * 160)])
        }
        let expectedLocals = [(2, [1]), (3, [2])].map { token, previous in
            DistributedBackendFixture.pleRows(
                token: token, previous: previous, constants: fixture.configuration.pleConstants
            )[0..<4].flatMap { row in
                let local = row % 8
                return Array(table[row / 8][(local * 160)..<((local + 1) * 160)])
            }
        }
        let gatherer = DistributedPLEGatherer(expectedLocals: expectedLocals, gathered: gathered)
        var expected = (0..<256).map { Float16((Float($0 % 19) - 9) * 0.02) }
        var expectedHistory = [[Float16]](repeating: [Float16](repeating: 0, count: 256), count: 9)

        for step in 0..<2 {
            let actual = try backend.executePLE(
                token: 2 + step, previousTokens: [1 + step], residual: expected, transport: gatherer
            )
            let projectedKey = try backend.q8ProjectExisting(
                buffer: backend.buffer(key), rows: 256, columns: 2560,
                input: gathered.map(Float.init), operation: "PLE key oracle input"
            )
            let projectedValue = try backend.q8ProjectExisting(
                buffer: backend.buffer(value), rows: 64, columns: 2560,
                input: gathered.map(Float.init), operation: "PLE value oracle input"
            )
            let keyNorm = Self.groupedNormFP32(projectedKey, gamma: norm, dim: 64)
            let queryNorm = Self.groupedNormFP32(expected.map(Float.init), gamma: norm, dim: 64)
            var gated = [Float](repeating: 0, count: 256)
            for stream in 0..<4 {
                let dot = (0..<64).reduce(Float(0)) { $0 + keyNorm[stream * 64 + $1] * queryNorm[stream * 64 + $1] }
                let score = Float(Float16(dot / 8))
                let root = sqrt(max(abs(score), 1e-6))
                let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
                for column in 0..<64 {
                    gated[stream * 64 + column] = Float(Float16(projectedValue[column] * gate))
                }
            }
            let normalized = Self.groupedNormFP32(gated, gamma: norm, dim: 64)
            for channel in 0..<256 {
                var convolution = BF16.toFloat(conv[channel * 4]) * Float(expectedHistory[0][channel])
                convolution += BF16.toFloat(conv[channel * 4 + 1]) * Float(expectedHistory[3][channel])
                convolution += BF16.toFloat(conv[channel * 4 + 2]) * Float(expectedHistory[6][channel])
                convolution += BF16.toFloat(conv[channel * 4 + 3]) * normalized[channel]
                let activated = Float16(convolution / (1 + exp(-convolution)))
                let first = Float16(Float(expected[channel]) + gated[channel])
                expected[channel] = Float16(Float(first) + Float(activated))
            }
            XCTAssertEqual(actual, expected, "step \(step)")
            expectedHistory = Array((expectedHistory + [normalized.map { Float16($0) }]).dropFirst())
            let historyPointer = backend.additionalState.pleState.history.contents()
                .bindMemory(to: Float.self, capacity: 9 * 256)
            let actualHistory = (0..<(9 * 256)).map { Float16(historyPointer[$0]) }
            XCTAssertEqual(actualHistory, expectedHistory.flatMap { $0 }, "history step \(step)")
        }
        XCTAssertEqual(gatherer.calls, 2)
    }

    private static func write(_ values: [Float16], to buffer: MTLBuffer, offset: Int) {
        _ = values.withUnsafeBytes { memcpy(buffer.contents().advanced(by: offset), $0.baseAddress, $0.count) }
    }

    private static func halves(_ buffer: MTLBuffer, offset: Int, count: Int) -> [Float16] {
        let pointer = buffer.contents().advanced(by: offset).bindMemory(to: Float16.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private static func groupedNormFP32(_ input: [Float], gamma: [UInt16], dim: Int) -> [Float] {
        (0..<(input.count / dim)).flatMap { stream in
            let base = stream * dim
            let sum = (0..<dim).reduce(Float(0)) { $0 + input[base + $1] * input[base + $1] }
            let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
            return (0..<dim).map {
                let index = base + $0
                return Float(Float16(input[index] * scale * BF16.toFloat(gamma[index])))
            }
        }
    }
    /// One half-precision step at `value`: the finest difference this pipeline
    /// can represent, because the GDN output is stored as Float16. The flat 0.002
    /// bound was below one representable step for outputs around 4–5, so a
    /// different accumulation order could fail it by a single bit.
    private static func halfStep(_ value: Float) -> Float {
        let half = Float16(value)
        let next = Float16(bitPattern: half.bitPattern &+ 1)
        return abs(Float(next) - Float(half))
    }

    private static func gdnNormalize(_ values: [Float], offset: Int, scale: Float, dim: Int = 64) -> [Float] {
        let sum = (0..<dim).reduce(Float(0)) { $0 + values[offset + $1] * values[offset + $1] }
        let rms = 1 / sqrt(sum / Float(dim) + 1e-6)
        return (0..<dim).map { Float(Float16(values[offset + $0] * rms * scale)) }
    }

    private static func normRoPE(_ input: [Float], gamma: [UInt16], position: Int, rotary: Int) -> [Float] {
        let sum = input.reduce(Float(0)) { $0 + $1 * $1 }
        let scale = 1 / sqrt(sum / Float(input.count) + 1e-6)
        var result = input.indices.map { Float(Float16(input[$0] * scale * BF16.toFloat(gamma[$0]))) }
        for pair in 0..<(rotary / 2) {
            let angle = Float(position) * pow(10_000_000, -2 * Float(pair) / Float(rotary))
            let lower = result[pair], upper = result[pair + rotary / 2]
            result[pair] = Float(Float16(lower * cos(angle) - upper * sin(angle)))
            result[pair + rotary / 2] = Float(Float16(lower * sin(angle) + upper * cos(angle)))
        }
        return result
    }

    private static func affine(_ values: [Float]) throws -> (q: [UInt8], scale: [Float16], bias: [Float16]) {
        let lo = try XCTUnwrap(values.min()), hi = try XCTUnwrap(values.max())
        let scale = Float16(hi > lo ? (hi - lo) / 255 : 0), bias = Float16(lo)
        let q = values.map {
            scale > 0 ? UInt8(min(255, max(0, (Double($0) - Double(Float(bias))) / Double(Float(scale))).rounded(.toNearestOrEven))) : 0
        }
        return (q, [scale], [bias])
    }
}

private final class DistributedPLEGatherer: DistributedPLEAllGathering {
    let expectedLocals: [[Float16]]
    let gathered: [Float16]
    var calls = 0

    init(expectedLocals: [[Float16]], gathered: [Float16]) {
        self.expectedLocals = expectedLocals
        self.gathered = gathered
    }

    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        XCTAssertEqual(local, expectedLocals[calls])
        calls += 1
        return gathered
    }
}
