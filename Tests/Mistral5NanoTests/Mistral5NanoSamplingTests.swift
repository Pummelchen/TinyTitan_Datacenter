import Foundation
import XCTest
@testable import Mistral5Nano

final class Mistral5NanoSamplingTests: XCTestCase {
    func testGreedyArgmaxTieAndNaNHandling() throws {
        XCTAssertEqual(try Mistral5NanoSampler.greedy(
            logits: [0.1, 2.0, 2.0, -Float.infinity]), 1)
        XCTAssertEqual(try Mistral5NanoSampler.greedy(
            logits: [Float.nan, -1, 3, 3]), 2)
        XCTAssertThrowsError(try Mistral5NanoSampler.greedy(logits: []))
        XCTAssertThrowsError(try Mistral5NanoSampler.greedy(
            logits: [-Float.infinity, Float.nan]))
    }
}
