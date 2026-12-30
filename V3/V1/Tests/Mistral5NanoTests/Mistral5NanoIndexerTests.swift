import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoIndexerTests: XCTestCase {
    func testIndexerPreparationAndTopK() throws {
        let indexer: Mistral5NanoIndexer
        do {
            indexer = try Mistral5NanoIndexer()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let qInputNormWeight = makeBF16(count: 3072, seed: 1, base: 1.0)
        let qInputNormBias = makeBF16(count: 3072, seed: 2)
        let wqB = makeBF16Matrix(rows: 512, columns: 3072, seed: 3)
        let wk = makeBF16Matrix(rows: 128, columns: 3072, seed: 4)
        let kNormWeight = makeBF16(count: 128, seed: 5, base: 1.0)
        let kNormBias = makeBF16(count: 128, seed: 6)
        let weightsProj = makeBF16Matrix(rows: 4, columns: 3072, seed: 7)
        let weights = Mistral5NanoIndexerWeights(
            qInputNormWeight: qInputNormWeight.data,
            qInputNormBias: qInputNormBias.data,
            wqB: wqB.data, wk: wk.data,
            kNormWeight: kNormWeight.data, kNormBias: kNormBias.data,
            weightsProj: weightsProj.data)
        let hidden = makeValues(
            count: 3072, multiplier: 29, modulus: 103, divisor: 51, offset: 51)
        let prepared = try indexer.prepare(hidden: hidden, weights: weights)
        let cpuPrepared = cpuPrepare(hidden: hidden, weights: weights)
        for index in 0..<512 {
            XCTAssertEqual(
                prepared.query[index], cpuPrepared.query[index],
                accuracy: max(0.002, abs(cpuPrepared.query[index]) * 0.02),
                "query \(index)")
        }
        for index in 0..<128 {
            XCTAssertEqual(
                prepared.key[index], cpuPrepared.key[index],
                accuracy: max(0.002, abs(cpuPrepared.key[index]) * 0.02),
                "key \(index)")
        }
        for index in 0..<4 {
            XCTAssertEqual(
                prepared.weights[index], cpuPrepared.weights[index],
                accuracy: max(0.002, abs(cpuPrepared.weights[index]) * 0.02),
                "weights \(index)")
        }

        let keyCount = 4096
        let keyCache = makeKeyCache(count: keyCount)
        let gpuScores = try indexer.scores(
            query: prepared.query, weights: prepared.weights,
            keyCacheBF16: keyCache, keyCount: keyCount)
        let cpuScores = cpuScore(
            query: prepared.query, weights: prepared.weights,
            keyCache: keyCache, count: keyCount)
        for index in 0..<keyCount {
            XCTAssertEqual(
                gpuScores[index], cpuScores[index],
                accuracy: max(0.001, abs(cpuScores[index]) * 0.02),
                "score \(index)")
        }
        let gpuTopK = try indexer.selectTopK(
            query: prepared.query, weights: prepared.weights,
            keyCacheBF16: keyCache, keyCount: keyCount, topK: 2048)
        let expected = cpuTopK(scores: gpuScores, topK: 2048)
        XCTAssertEqual(gpuTopK, expected)
        XCTAssertEqual(
            try indexer.selectTopK(
                scores: gpuScores, keyCount: keyCount, topK: 2048),
            expected)
    }

    private struct BF16Vector {
        let data: Data
        let bits: [UInt16]
    }

    private func makeBF16(
        count: Int, seed: Int, base: Float = 0
    ) -> BF16Vector {
        var bits = [UInt16](repeating: 0, count: count)
        for index in 0..<count {
            let integer = (index * (41 + seed * 2) + seed * 19) % 2001 - 1000
            bits[index] = BF16.fromFloat(base + Float(integer) / 100_000.0)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return BF16Vector(data: data, bits: bits)
    }

    private func makeBF16Matrix(
        rows: Int, columns: Int, seed: Int
    ) -> BF16Vector {
        makeBF16(count: rows * columns, seed: seed)
    }

    private func makeValues(
        count: Int, multiplier: Int, modulus: Int, divisor: Float, offset: Int
    ) -> [Float] {
        (0..<count).map { index in
            let integer = (index * multiplier) % modulus - offset
            return Float(integer) / divisor
        }
    }

    private func cpuPrepare(
        hidden: [Float], weights: Mistral5NanoIndexerWeights
    ) -> Mistral5NanoIndexerPreparation {
        let qNormInput = cpuLayerNorm(
            input: hidden, weight: weights.qInputNormWeight,
            bias: weights.qInputNormBias, eps: 1e-6)
        let q = cpuGEMV(
            weights.wqB, rows: 512, columns: 3072, input: qNormInput)
        let k = cpuGEMV(weights.wk, rows: 128, columns: 3072, input: hidden)
        let kNorm = cpuLayerNorm(
            input: k, weight: weights.kNormWeight, bias: weights.kNormBias,
            eps: 1e-6)
        let rawWeights = cpuGEMV(
            weights.weightsProj, rows: 4, columns: 3072, input: hidden)
        let scale = 1.0 / (128.0 * 4.0).squareRoot()
        return Mistral5NanoIndexerPreparation(
            query: q, key: kNorm, weights: rawWeights.map { $0 * Float(scale) })
    }

    private func cpuLayerNorm(
        input: [Float], weight: Data, bias: Data, eps: Float
    ) -> [Float] {
        let dimension = input.count
        let mean = input.reduce(0, +) / Float(dimension)
        let variance = input.reduce(Float(0)) {
            $0 + ($1 - mean) * ($1 - mean)
        } / Float(dimension)
        let inverse = 1.0 / (variance + eps).squareRoot()
        let w = floatValues(weight)
        let b = floatValues(bias)
        return (0..<dimension).map { index in
            let value = (input[index] - mean) * inverse * w[index] + b[index]
            return BF16.toFloat(BF16.fromFloat(value))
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

    private func makeKeyCache(count: Int) -> Data {
        var bits = [UInt16](repeating: 0, count: count * 128)
        for index in 0..<bits.count {
            let integer = (index * 37 + 7) % 2001 - 1000
            bits[index] = BF16.fromFloat(Float(integer) / 100_000.0)
        }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func cpuScore(
        query: [Float], weights: [Float], keyCache: Data, count: Int
    ) -> [Float] {
        let keys = keyCache.withUnsafeBytes { raw in
            Array(raw.bindMemory(to: UInt16.self))
        }
        var scores = [Float](repeating: 0, count: count)
        for key in 0..<count {
            var result: Float = 0
            let keyBase = key * 128
            for head in 0..<4 {
                var dot: Float = 0
                let qBase = head * 128
                for d in 0..<128 {
                    dot += query[qBase + d] * BF16.toFloat(keys[keyBase + d])
                }
                result += weights[head] * dot
            }
            scores[key] = result
        }
        return scores
    }

    private func cpuTopK(scores: [Float], topK: Int) -> [Int] {
        let order = (0..<scores.count).sorted { lhs, rhs in
            if scores[lhs] != scores[rhs] { return scores[lhs] > scores[rhs] }
            return lhs < rhs
        }
        return Array(order.prefix(topK)).sorted()
    }

    private func floatValues(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            BF16.toFloat(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }
}
