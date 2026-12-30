import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoSparseAttentionTests: XCTestCase {
    func testSparseAttentionMatchesCPUReference() throws {
        let attention: Mistral5NanoSparseAttention
        do {
            attention = try Mistral5NanoSparseAttention()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let wq = makeWeight(rows: 1024, columns: 3072, seed: 1)
        let wk = makeWeight(rows: 256, columns: 3072, seed: 2)
        let wv = makeWeight(rows: 256, columns: 3072, seed: 3)
        let wo = makeWeight(rows: 3072, columns: 1024, seed: 4)
        let weights = Mistral5NanoSparseAttentionWeights(
            wq: wq.data, wk: wk.data, wv: wv.data, wo: wo.data)
        var cpu = CPUState()
        let tokenCount = 4
        for token in 0..<tokenCount {
            let input = makeValues(
                count: 3072, multiplier: 29 + token, modulus: 103,
                divisor: 51, offset: 51)
            let count = min(3, token + 1)
            let indices = Array((token + 1 - count)..<(token + 1))
            let gpu = try attention.appendAndAttend(
                input: input, topKIndices: indices, weights: weights)
            let expected = cpu.appendAndAttend(
                input: input, indices: indices, weights: weights)
            for index in 0..<3072 {
                XCTAssertEqual(
                    gpu[index], expected[index],
                    accuracy: max(0.002, abs(expected[index]) * 0.02),
                    "token \(token) output \(index)")
            }
        }
    }

    func testShardPartialAttentionLSECombineMatchesFullAttention() throws {
        let full: Mistral5NanoSparseAttention
        let shardA: Mistral5NanoSparseAttention
        let shardB: Mistral5NanoSparseAttention
        do {
            full = try Mistral5NanoSparseAttention()
            shardA = try Mistral5NanoSparseAttention()
            shardB = try Mistral5NanoSparseAttention()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let weights = Mistral5NanoSparseAttentionWeights(
            wq: makeWeight(rows: 1024, columns: 3072, seed: 21).data,
            wk: makeWeight(rows: 256, columns: 3072, seed: 22).data,
            wv: makeWeight(rows: 256, columns: 3072, seed: 23).data,
            wo: makeWeight(rows: 3072, columns: 1024, seed: 24).data)
        var projections: [Mistral5NanoSparseProjection] = []
        for token in 0..<4 {
            let input = makeValues(
                count: 3072, multiplier: 31 + token, modulus: 101,
                divisor: 49, offset: 50)
            projections.append(try full.project(input: input, weights: weights))
        }
        for projection in projections {
            try full.appendKeyValue(key: projection.key, value: projection.value)
        }
        for index in [0, 2] {
            try shardA.appendKeyValue(
                key: projections[index].key, value: projections[index].value)
        }
        for index in [1, 3] {
            try shardB.appendKeyValue(
                key: projections[index].key, value: projections[index].value)
        }
        let query = projections[3].query
        let fullPartial = try full.partialAttention(
            query: query, localIndices: [0, 1, 2, 3])
        let partialA = try shardA.partialAttention(
            query: query, localIndices: [0, 1])
        let partialB = try shardB.partialAttention(
            query: query, localIndices: [0, 1])
        let combined = try Mistral5NanoLSECombine.combine(
            outputs: [partialA.attended, partialB.attended],
            lseValues: [partialA.lse, partialB.lse],
            headDim: 256)
        let expected = try full.applyOutputProjection(
            attended: fullPartial.attended, weights: weights)
        let actual = try full.applyOutputProjection(
            attended: combined, weights: weights)
        for index in 0..<3072 {
            XCTAssertEqual(
                actual[index], expected[index],
                accuracy: max(0.002, abs(expected[index]) * 0.02),
                "element \(index)")
        }
    }

    private struct Weight {
        let data: Data
        let bits: [UInt16]
    }

    private struct CPUState {
        var keys: [UInt16] = []
        var values: [UInt16] = []

        mutating func appendAndAttend(
            input: [Float], indices: [Int],
            weights: Mistral5NanoSparseAttentionWeights
        ) -> [Float] {
            let q = cpuGEMV(weights.wq, rows: 1024, columns: 3072, input: input)
            let k = cpuGEMV(weights.wk, rows: 256, columns: 3072, input: input)
            let v = cpuGEMV(weights.wv, rows: 256, columns: 3072, input: input)
            keys.append(contentsOf: k.map { BF16.fromFloat($0) })
            values.append(contentsOf: v.map { BF16.fromFloat($0) })
            var attended = [Float](repeating: 0, count: 1024)
            let scale = Float(1.0 / 256.0).squareRoot()
            for head in 0..<4 {
                var scores = [Float](repeating: 0, count: indices.count)
                var maximum = -Float.infinity
                for (position, index) in indices.enumerated() {
                    var dot: Float = 0
                    let qBase = head * 256
                    let kBase = index * 256
                    for d in 0..<256 {
                        dot += q[qBase + d] * BF16.toFloat(keys[kBase + d])
                    }
                    scores[position] = dot * scale
                    maximum = max(maximum, scores[position])
                }
                var sum: Float = 0
                for position in scores.indices {
                    scores[position] = exp(scores[position] - maximum)
                    sum += scores[position]
                }
                for position in scores.indices {
                    let weight = scores[position] / sum
                    let vBase = indices[position] * 256
                    for d in 0..<256 {
                        attended[head * 256 + d] += weight
                            * BF16.toFloat(values[vBase + d])
                    }
                }
            }
            let rounded = attended.map {
                BF16.toFloat(BF16.fromFloat($0))
            }
            return cpuGEMV(weights.wo, rows: 3072, columns: 1024, input: rounded)
        }
    }

    private func makeWeight(rows: Int, columns: Int, seed: Int) -> Weight {
        var bits = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<bits.count {
            let integer = (index * (47 + seed * 2) + seed * 23) % 2001 - 1000
            bits[index] = BF16.fromFloat(Float(integer) / 100_000.0)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return Weight(data: data, bits: bits)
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

private func cpuGEMV(
    _ data: Data, rows: Int, columns: Int, input: [Float]
) -> [Float] {
    let weights = data.withUnsafeBytes { raw in
        Array(raw.bindMemory(to: UInt16.self))
    }
    var output = [Float](repeating: 0, count: rows)
    for row in 0..<rows {
        let base = row * columns
        var acc: Float = 0
        for column in 0..<columns {
            acc += BF16.toFloat(weights[base + column]) * input[column]
        }
        output[row] = BF16.toFloat(BF16.fromFloat(acc))
    }
    return output
}
