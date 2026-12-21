import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend

final class Mistral5NanoBF16RoundTests: XCTestCase {
    func testGPUBF16RoundingMatchesReference() throws {
        let kernel = try Mistral5NanoBF16RoundKernel()
        let values = (0..<1025).map { index in
            Float(index - 512) / 37.0
        }
        let gpu = try kernel.roundValues(values)
        XCTAssertEqual(gpu.count, values.count)
        for index in values.indices {
            XCTAssertEqual(
                gpu[index], BF16.toFloat(BF16.fromFloat(values[index])),
                "value \(index)")
        }
    }
}
