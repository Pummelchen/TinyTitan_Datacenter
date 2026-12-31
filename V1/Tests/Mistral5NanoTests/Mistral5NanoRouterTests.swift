import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoRouterTests: XCTestCase {
    func testMetalRouterMatchesCPUReference() throws {
        let kernel: Mistral5NanoRouterKernel
        do {
            kernel = try Mistral5NanoRouterKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let logits = (0..<512).map { index in
            Float(((index * 73) % 251) - 125) / 37.0
        }
        let biases = (0..<512).map { index in
            Float(((index * 29) % 101) - 50) / 1_000.0
        }
        let cpu = try Mistral5NanoRouterCPU.route(logits: logits, biases: biases)
        let spanResult = try Mistral5NanoRouterCPU.route(logits: logits.span, biases: biases.span)
        XCTAssertEqual(spanResult, cpu)
        let gpu = try kernel.route(logits: logits, biases: biases)
        XCTAssertEqual(gpu.expertIDs, cpu.expertIDs)
        XCTAssertEqual(gpu.weights.count, 10)
        for index in 0..<10 {
            XCTAssertEqual(gpu.weights[index], cpu.weights[index], accuracy: 1e-5)
        }
    }

    func testTieBreakChoosesLowerExpertIndex() throws {
        let result = try Mistral5NanoRouterCPU.route(
            logits: Array(repeating: 0, count: 512),
            biases: Array(repeating: 0, count: 512))
        XCTAssertEqual(result.expertIDs, Array(0..<10))
        for weight in result.weights {
            XCTAssertEqual(weight, 0.316, accuracy: 1e-6)
        }
    }

    func testRejectsWrongRouterInputCount() {
        XCTAssertThrowsError(
            try Mistral5NanoRouterCPU.route(logits: [0], biases: []))
    }
}
