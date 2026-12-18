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

    func testTemperatureTopKAndDeterminism() throws {
        let logits: [Float] = [0.1, 2.0, 2.0, -Float.infinity]
        XCTAssertEqual(try Mistral5NanoSampler.sample(
            logits: logits, temperature: 0, topK: 2, seed: 7), 1)
        XCTAssertEqual(try Mistral5NanoSampler.sample(
            logits: logits, temperature: 1, topK: 1, seed: 7), 1)
        let first = try Mistral5NanoSampler.sample(
            logits: [0, 0, 0, 0], temperature: 1, topK: 2, seed: 42)
        let second = try Mistral5NanoSampler.sample(
            logits: [0, 0, 0, 0], temperature: 1, topK: 2, seed: 42)
        XCTAssertEqual(first, second)
        XCTAssertTrue((0..<2).contains(first))
        XCTAssertThrowsError(try Mistral5NanoSampler.sample(
            logits: logits, temperature: -1, seed: 1))
        XCTAssertThrowsError(try Mistral5NanoSampler.sample(
            logits: logits, temperature: 1, topK: 0, seed: 1))
    }
}
