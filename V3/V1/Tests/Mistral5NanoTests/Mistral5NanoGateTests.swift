import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoGateTests: XCTestCase {
    func testGateAndRouterMatchCPUReference() throws {
        let kernel: Mistral5NanoGateKernel
        do {
            kernel = try Mistral5NanoGateKernel()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }

        let rows = 512
        let columns = 3072
        var weights = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<weights.count {
            let value = Float(((index * 37) % 1001) - 500) / 50_000.0
            weights[index] = BF16.fromFloat(value)
        }
        let weightsData = weights.withUnsafeBytes { Data($0) }
        let input = (0..<columns).map { index in
            Float(((index * 29) % 103) - 51) / 51.0
        }
        let biases = (0..<rows).map { index in
            Float(((index * 13) % 101) - 50) / 10_000.0
        }

        var expectedLogits = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            let base = row * columns
            var acc: Float = 0
            for column in 0..<columns {
                acc += BF16.toFloat(weights[base + column]) * input[column]
            }
            expectedLogits[row] = acc
        }

        let gpuLogits = try kernel.gateLogits(weightsBF16: weightsData, input: input)
        XCTAssertEqual(gpuLogits.count, rows)
        for row in 0..<rows {
            XCTAssertEqual(
                gpuLogits[row], expectedLogits[row],
                accuracy: max(1e-5, abs(expectedLogits[row]) * 1e-4), "row \(row)")
        }

        let expectedRoute = try Mistral5NanoRouterCPU.route(
            logits: gpuLogits, biases: biases)
        let gpuRoute = try kernel.route(
            weightsBF16: weightsData, input: input, biases: biases)
        XCTAssertEqual(gpuRoute.expertIDs, expectedRoute.expertIDs)
        for index in 0..<10 {
            XCTAssertEqual(
                gpuRoute.weights[index], expectedRoute.weights[index], accuracy: 1e-5)
        }
    }
}
