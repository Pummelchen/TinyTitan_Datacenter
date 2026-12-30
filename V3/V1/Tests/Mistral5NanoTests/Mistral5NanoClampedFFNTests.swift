import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoClampedFFNTests: XCTestCase {
    func testActivationMatchesCPUReference() throws {
        let kernel: Mistral5NanoClampedReLU2Kernel
        do {
            kernel = try Mistral5NanoClampedReLU2Kernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let input = (0..<1024).map { index in
            Float(((index * 53) % 257) - 128) / 3.0
        }
        let gpu = try kernel.apply(input)
        for index in 0..<input.count {
            let clamped: Float = 16.0 * tanh(input[index] / 16.0)
            let relu = max(0, clamped)
            XCTAssertEqual(
                gpu[index], relu * relu, accuracy: max(1e-5, abs(relu * relu) * 1e-5),
                "element \(index)")
        }
    }

    func testFourRankSharedExpertSumMatchesCPUReference() throws {
        let ffn: Mistral5NanoClampedFFN
        do {
            ffn = try Mistral5NanoClampedFFN()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let input = (0..<3072).map { index in
            Float(((index * 29) % 103) - 51) / 51.0
        }
        let intermediate = 1024
        var gpuSum = [Float](repeating: 0, count: 3072)
        var cpuSum = [Float](repeating: 0, count: 3072)
        for rank in 0..<4 {
            let w1 = makeBF16Weights(
                rows: intermediate, columns: 3072, seed: rank * 2 + 1)
            let w2 = makeBF16Weights(
                rows: 3072, columns: intermediate, seed: rank * 2 + 2)
            let weights = Mistral5NanoClampedFFNWeights(
                w1: w1.data, w2: w2.data, localIntermediateSize: intermediate)
            let gpu = try ffn.forward(input: input, weights: weights)
            let cpu = cpuForward(
                input: input, w1: w1.bits, w2: w2.bits,
                intermediate: intermediate)
            for index in 0..<3072 {
                gpuSum[index] += gpu[index]
                cpuSum[index] += cpu[index]
                XCTAssertEqual(
                    gpu[index], cpu[index],
                    accuracy: max(1e-4, abs(cpu[index]) * 3e-4),
                    "rank \(rank) element \(index)")
            }
        }
        for index in 0..<3072 {
            XCTAssertEqual(
                gpuSum[index], cpuSum[index],
                accuracy: max(1e-4, abs(cpuSum[index]) * 3e-4), "sum \(index)")
        }
    }

    func testDenseFFNLocalShapeMatchesCPUReference() throws {
        let ffn: Mistral5NanoClampedFFN
        do {
            ffn = try Mistral5NanoClampedFFN()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let input = (0..<3072).map { index in
            Float(((index * 31) % 97) - 48) / 48.0
        }
        let w1 = makeBF16Weights(rows: 3072, columns: 3072, seed: 7)
        let w2 = makeBF16Weights(rows: 3072, columns: 3072, seed: 8)
        let weights = Mistral5NanoClampedFFNWeights(
            w1: w1.data, w2: w2.data, localIntermediateSize: 3072)
        let gpu = try ffn.forward(input: input, weights: weights)
        let cpu = cpuForward(
            input: input, w1: w1.bits, w2: w2.bits, intermediate: 3072)
        for index in 0..<3072 {
            XCTAssertEqual(
                gpu[index], cpu[index],
                accuracy: max(1e-4, abs(cpu[index]) * 3e-4), "element \(index)")
        }
    }

    private func makeBF16Weights(
        rows: Int, columns: Int, seed: Int
    ) -> (data: Data, bits: [UInt16]) {
        var bits = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<bits.count {
            let value = Float(
                ((index * (89 + seed * 4) + seed * 23) % 2001) - 1000) / 100_000.0
            bits[index] = BF16.fromFloat(value)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return (data, bits)
    }

    private func cpuForward(
        input: [Float], w1: [UInt16], w2: [UInt16], intermediate: Int
    ) -> [Float] {
        let pre = cpuGEMV(weights: w1, rows: intermediate, columns: 3072, input: input)
        var activated = [Float](repeating: 0, count: intermediate)
        for index in 0..<intermediate {
            let clamped: Float = 16.0 * tanh(pre[index] / 16.0)
            let relu = max(0, clamped)
            activated[index] = relu * relu
        }
        return cpuGEMV(
            weights: w2, rows: 3072, columns: intermediate, input: activated)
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
}
