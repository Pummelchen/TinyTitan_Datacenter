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

    func testMinPFastPathMatchesLegacy() throws {
        var logits: [Float] = []
        for i in 0..<4096 {
            let x = Double(i)
            logits.append(Float(sin(x * 0.37) * 4 + cos(x * 0.11)))
        }
        logits[13] = -Float.infinity
        logits[777] = Float.nan
        let temperature: Float = 1
        let minP: Float = 0.005
        let values = logits.map { $0.isNaN ? -Float.infinity : $0 }
        let finite = values.filter { $0.isFinite }
        let maximum = finite.max()!
        var allWeights: [Float] = []
        allWeights.reserveCapacity(finite.count)
        for value in finite {
            allWeights.append(Float(exp(
                Double((value - maximum) / temperature))))
        }
        let threshold = allWeights.max()! * minP
        var keptIndices: [Int] = []
        var keptWeights: [Float] = []
        for index in values.indices where values[index].isFinite {
            let weight = Float(exp(
                Double((values[index] - maximum) / temperature)))
            if weight >= threshold {
                keptIndices.append(index)
                keptWeights.append(weight)
            }
        }
        let total = keptWeights.reduce(0.0) { $0 + Double($1) }
        for seed in UInt64(1)...UInt64(20) {
            var state = seed
            func next() -> UInt64 {
                state &+= 0x9E37_79B9_7F4A_7C15
                var v = state
                v = (v ^ (v >> 30)) &* 0xBF58_476D_1CE4_E5B9
                v = (v ^ (v >> 27)) &* 0x94D0_49BB_1331_11EB
                return v ^ (v >> 31)
            }
            let unit = Double(next() >> 11) * 0x1.0p-53
            var target = unit * total
            var expected = keptIndices.last!
            for (position, index) in keptIndices.enumerated() {
                target -= Double(keptWeights[position])
                if target <= 0 {
                    expected = index
                    break
                }
            }
            let actual = try Mistral5NanoSampler.sample(
                logits: logits, temperature: temperature,
                topK: nil, topP: 1, minP: minP, seed: seed)
            XCTAssertEqual(actual, expected, "seed \(seed)")
        }
    }
}
