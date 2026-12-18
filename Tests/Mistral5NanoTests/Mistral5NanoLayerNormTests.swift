import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend

final class Mistral5NanoLayerNormTests: XCTestCase {
    func testLayerNormMatchesCPUReference() throws {
        let kernel: Mistral5NanoLayerNormKernel
        do {
            kernel = try Mistral5NanoLayerNormKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        for dimension in [128, 3072] {
            let input = (0..<dimension).map { index in
                let integer = (index * 29) % 211 - 105
                return Float(integer) / 37.0
            }
            let weight = (0..<dimension).map { index in
                1.0 + Float((index * 7) % 19 - 9) / 100.0
            }
            let bias = (0..<dimension).map { index in
                Float((index * 11) % 17 - 8) / 100.0
            }
            let weightData = bf16Data(weight)
            let biasData = bf16Data(bias)
            let eps: Float = 1e-6
            let gpu = try kernel.norm(
                input: input, weightBF16: weightData, biasBF16: biasData, eps: eps)

            let mean = input.reduce(0, +) / Float(dimension)
            let variance = input.reduce(Float(0)) { $0 + ($1 - mean) * ($1 - mean) }
                / Float(dimension)
            let inverse = 1.0 / (variance + eps).squareRoot()
            for index in 0..<dimension {
                let expected = BF16.toFloat(BF16.fromFloat(
                    (input[index] - mean) * inverse * BF16.toFloat(
                        BF16.fromFloat(weight[index]))
                        + BF16.toFloat(BF16.fromFloat(bias[index]))))
                XCTAssertEqual(
                    gpu[index], expected,
                    accuracy: max(2e-5, abs(expected) * 2e-5),
                    "dimension \(dimension) element \(index)")
            }
        }
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }
}
