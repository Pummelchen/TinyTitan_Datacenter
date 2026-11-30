import Foundation
import Metal
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

final class DistributedBackendAttentionTests: XCTestCase {
    func testGDNMatchesIndependentStateOracleAndRejectsDuplicatePosition() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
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
        let a = DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 35)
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
        let aLog = [BF16.fromFloat(-0.25)], dt = [BF16.fromFloat(0.125)]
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
        let input = (0..<64).map { Float($0 % 13) * 0.03 - 0.2 }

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
        let rms = 1 / sqrt(readout.reduce(Float(0)) { $0 + $1 * $1 } / 64 + 1e-6) / 8
        let gated = (0..<64).map {
            Float(Float16(readout[$0] * rms * BF16.toFloat(norm[$0]) / (1 + exp(-projectedZ[$0]))))
        }
        let expected = DistributedBackendFixture.q8Project(out, rows: 64, columns: 64, input: gated)
        for index in 0..<64 {
            XCTAssertEqual(Double(actual[index]), Double(expected[index]), accuracy: 0.002, "column \(index)")
        }
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 1)
        XCTAssertThrowsError(try backend.localGDN(layer: 0, position: 0, input: input)) { error in
            XCTAssertEqual(error as? DistributedBackendError, .invalidPosition(layer: 0, expected: 1, actual: 0))
        }
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 1)
    }

    func testQSATwoPositionsMatchIndependentAffineKV8AttentionOracle() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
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
        let backend = try fixture.makeBackend()
        let inputs: [[Float]] = [
            (0..<64).map { Float($0 % 11) * 0.025 - 0.1 },
            (0..<64).map { Float($0 % 7) * -0.035 + 0.15 },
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
            let quantizedK = Self.affine(normalizedK), quantizedV = Self.affine(values[position])
            let decodedK: [Double] = quantizedK.q.enumerated().map {
                Double($0.element) * Double(quantizedK.scale[$0.offset / 64]) + Double(quantizedK.bias[$0.offset / 64])
            }
            let decodedV: [Double] = quantizedV.q.enumerated().map {
                Double($0.element) * Double(quantizedV.scale[$0.offset / 64]) + Double(quantizedV.bias[$0.offset / 64])
            }
            decodedValues.append(decodedV)
            logits.append((0..<64).reduce(0.0) { $0 + Double(normalizedQ[$1]) * decodedK[$1] } / 8)
        }
        let maximum = logits.max()!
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
        let fixture = DistributedBackendFixture(configuration: .parity)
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
    }

    func testPLEMultipleStepsMatchIndependentFixedFP16ResidualAndHistory() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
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
    private static func gdnNormalize(_ values: [Float], offset: Int, scale: Float) -> [Float] {
        let sum = (0..<64).reduce(Float(0)) { $0 + values[offset + $1] * values[offset + $1] }
        let rms = 1 / sqrt(sum / 64 + 1e-6)
        return (0..<64).map { Float(Float16(values[offset + $0] * rms * scale)) }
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

    private static func affine(_ values: [Float]) -> (q: [UInt8], scale: [Float16], bias: [Float16]) {
        let lo = values.min()!, hi = values.max()!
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
