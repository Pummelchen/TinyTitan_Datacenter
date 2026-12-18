import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoRoutedMoETests: XCTestCase {
    func testFourRankRoutedMoEAssemblyMatchesCPUReference() throws {
        let moe: Mistral5NanoRoutedMoE
        do {
            moe = try Mistral5NanoRoutedMoE()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }

        let gateWeights = makeBF16Weights(rows: 512, columns: 3072, seed: 1)
        let downWeights = makeBF16Weights(rows: 768, columns: 3072, seed: 2)
        let upWeights = makeBF16Weights(rows: 3072, columns: 768, seed: 3)
        let normWeights = makeBF16Weights(rows: 1, columns: 768, seed: 4)
        let biases = (0..<512).map { index in
            Float(((index * 13) % 101) - 50) / 10_000.0
        }
        let weights = Mistral5NanoRoutedMoEWeights(
            gate: gateWeights.data, routerBiases: biases,
            down: downWeights.data, latentNorm: normWeights.data,
            up: upWeights.data)
        let shortcut = (0..<3072).map { index in
            Float(((index * 29) % 103) - 51) / 51.0
        }
        let downInput = (0..<3072).map { index in
            Float(((index * 17) % 97) - 48) / 47.0
        }

        let routing = try moe.route(weights: weights, shortcut: shortcut)
        XCTAssertEqual(routing.expertIDs.count, 10)
        let combined = try moe.routeAndDown(weights: weights, input: shortcut)
        XCTAssertEqual(combined.routing.expertIDs, routing.expertIDs)
        XCTAssertEqual(combined.routing.weights.count, routing.weights.count)
        for index in routing.weights.indices {
            XCTAssertEqual(
                combined.routing.weights[index], routing.weights[index],
                accuracy: 1e-6)
        }
        XCTAssertEqual(
            combined.latent,
            try moe.down(weights: weights, input: shortcut))
        let gpuLatent = try moe.down(weights: weights, input: downInput)
        let cpuLatent = cpuGEMV(
            weights: downWeights.bits, rows: 768, columns: 3072, input: downInput)
        XCTAssertEqual(gpuLatent.count, 768)
        for index in 0..<768 {
            XCTAssertEqual(
                gpuLatent[index], cpuLatent[index],
                accuracy: max(1e-5, abs(cpuLatent[index]) * 2e-4), "latent \(index)")
        }

        var records = [Int: [Int: Data]]()
        for rank in 0..<4 {
            var byExpert: [Int: Data] = [:]
            for (slot, id) in routing.expertIDs.enumerated() {
                byExpert[id] = makeRecord(
                    seed: 0x5DEECE66D &+ UInt64(rank * 131 + slot) &* 0x9E3779B97F4A7C15)
            }
            records[rank] = byExpert
        }

        var gpuFullLatent = [Float](repeating: 0, count: 768)
        var cpuFullLatent = [Float](repeating: 0, count: 768)
        for rank in 0..<4 {
            let gpu = try moe.routedExperts(
                latent: gpuLatent, routing: routing,
                recordAt: { id in records[rank]![id]! })
            let cpu = cpuTopK(
                records: routing.expertIDs.map { records[rank]![$0]! },
                weights: routing.weights, input: gpuLatent)
            for index in 0..<768 {
                XCTAssertEqual(
                    gpu[index], cpu[index],
                    accuracy: max(1e-4, abs(cpu[index]) * 3e-4),
                    "rank \(rank) latent \(index)")
                gpuFullLatent[index] += gpu[index]
                cpuFullLatent[index] += cpu[index]
            }
        }

        let gpuHidden = try moe.normAndUp(
            weights: weights, latent: gpuFullLatent)
        let cpuNormalized = cpuRMSNorm(
            input: cpuFullLatent, weightBits: normWeights.bits, eps: 1e-5)
        let cpuHidden = cpuGEMV(
            weights: upWeights.bits, rows: 3072, columns: 768, input: cpuNormalized)
        XCTAssertEqual(gpuHidden.count, 3072)
        for index in 0..<3072 {
            XCTAssertEqual(
                gpuHidden[index], cpuHidden[index],
                accuracy: max(1e-4, abs(cpuHidden[index]) * 3e-4), "hidden \(index)")
        }
    }

    private func makeBF16Weights(
        rows: Int, columns: Int, seed: Int
    ) -> (data: Data, bits: [UInt16]) {
        var bits = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<bits.count {
            let value = Float(
                ((index * (97 + seed * 6) + seed * 17) % 2001) - 1000) / 100_000.0
            bits[index] = BF16.fromFloat(value)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return (data, bits)
    }

    private func makeRecord(seed: UInt64) -> Data {
        var bytes = [UInt8](
            repeating: 0, count: Int(Mistral5NanoLayout.expertRecordBytes))
        var state: UInt64 = seed
        func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state
        }
        let w1Bytes = Int(Mistral5NanoLayout.expertW1Bytes)
        for row in 0..<1024 {
            for block in 0..<24 {
                let offset = row * 24 * 17 + block * 17
                for index in 0..<16 {
                    bytes[offset + index] = UInt8(truncatingIfNeeded: next() >> 32)
                }
                bytes[offset + 16] = 120
            }
        }
        for row in 0..<768 {
            for block in 0..<32 {
                let offset = w1Bytes + row * 32 * 17 + block * 17
                for index in 0..<16 {
                    bytes[offset + index] = UInt8(truncatingIfNeeded: next() >> 32)
                }
                bytes[offset + 16] = 120
            }
        }
        return Data(bytes)
    }

    private func cpuGEMV(
        weights: [UInt16], rows: Int, columns: Int, input: [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            let base = row * columns
            var acc: Float = 0
            for column in 0..<columns {
                acc += BF16.toFloat(weights[base + column]) * input[column]
            }
            output[row] = acc
        }
        return output
    }

    private func cpuRMSNorm(
        input: [Float], weightBits: [UInt16], eps: Float
    ) -> [Float] {
        let mean = input.reduce(Float(0)) { $0 + $1 * $1 } / Float(input.count)
        let inverse = 1.0 / (mean + eps).squareRoot()
        return (0..<input.count).map { index in
            input[index] * inverse * BF16.toFloat(weightBits[index])
        }
    }

    private func cpuTopK(
        records: [Data], weights: [Float], input: [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: 768)
        for (slot, record) in records.enumerated() {
            let decoded = try! Mistral5NanoMXFP4.decodeRecord(record)
            var intermediate = [Float](repeating: 0, count: 1024)
            for row in 0..<1024 {
                let base = row * 768
                var acc: Float = 0
                for column in 0..<768 {
                    acc += decoded.w1[base + column] * input[column]
                }
                let clamped: Float = 16.0 * tanh(acc / 16.0)
                let relu = max(0, clamped)
                intermediate[row] = relu * relu
            }
            for row in 0..<768 {
                let base = row * 1024
                var acc: Float = 0
                for column in 0..<1024 {
                    acc += decoded.w2[base + column] * intermediate[column]
                }
                output[row] += acc * weights[slot]
            }
        }
        return output
    }
}
