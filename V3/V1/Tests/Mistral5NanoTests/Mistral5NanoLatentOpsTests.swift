import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoLatentOpsTests: XCTestCase {
    func testBF16GEMVForDownAndUpShapes() throws {
        let linear: Mistral5NanoBF16LinearKernel
        do {
            linear = try Mistral5NanoBF16LinearKernel()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        }
        try assertGEMV(linear, rows: 768, columns: 3072)
        try assertGEMV(linear, rows: 3072, columns: 768)
    }

    func testLatentRMSNormMatchesCPUReference() throws {
        let kernel: Mistral5NanoRMSNormKernel
        do {
            kernel = try Mistral5NanoRMSNormKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let input = (0..<768).map { index in
            Float(((index * 31) % 97) - 48) / 37.0
        }
        var weights: [UInt16] = []
        for index in 0..<768 {
            weights.append(BF16.fromFloat(Float(((index * 11) % 23) - 11) / 100.0))
        }
        let weightData = weights.withUnsafeBytes { Data($0) }
        let eps: Float = 1e-5
        let gpu = try kernel.norm(input: input, weightBF16: weightData, eps: eps)
        let mean = input.reduce(Float(0)) { $0 + $1 * $1 } / Float(input.count)
        let inverse = 1.0 / (mean + eps).squareRoot()
        for index in 0..<768 {
            let expected = input[index] * inverse * BF16.toFloat(weights[index])
            XCTAssertEqual(gpu[index], expected, accuracy: 1e-5, "element \(index)")
        }
    }

    private func assertGEMV(
        _ linear: Mistral5NanoBF16LinearKernel, rows: Int, columns: Int
    ) throws {
        var weights = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<weights.count {
            weights[index] = BF16.fromFloat(
                Float(((index * 19) % 211) - 105) / 50_000.0)
        }
        let weightData = weights.withUnsafeBytes { Data($0) }
        let input = (0..<columns).map { index in
            Float(((index * 41) % 89) - 44) / 44.0
        }
        let gpu = try linear.gemv(
            weights: weightData, input: input, rows: rows, columns: columns)
        for row in 0..<rows {
            var expected: Float = 0
            let base = row * columns
            for column in 0..<columns {
                expected += BF16.toFloat(weights[base + column]) * input[column]
            }
            XCTAssertEqual(
                gpu[row], expected,
                accuracy: max(1e-5, abs(expected) * 2e-4), "row \(row)")
        }
    }
}
