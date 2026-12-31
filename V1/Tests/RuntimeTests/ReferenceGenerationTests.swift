import XCTest
@testable import Runtime

final class ReferenceGenerationTests: XCTestCase {
    func testGreedyDecodeFeedsEachOutputIntoNextPositionAndStopsAtLimit() throws {
        var decoded: [(Int, Int)] = []
        let generated = try ReferenceGeneration.generate(
            promptTokens: [10, 11], maxNewTokens: 3,
            prefill: { [100, 12] },
            decode: { token, position in
                decoded.append((token, position))
                return UnshardedForwardResult(outputToken: token + 1, finalLogits: [])
            })
        XCTAssertEqual(generated, [12, 13, 14])
        XCTAssertEqual(decoded.map(\.0), [12, 13])
        XCTAssertEqual(decoded.map(\.1), [2, 3])
    }

    func testStopTokensAreIncludedAndNotFedBack() throws {
        for stop in [248044, 248046] {
            var decodeCalls = 0
            let generated = try ReferenceGeneration.generate(
                promptTokens: [10], maxNewTokens: 4,
                prefill: { [stop] },
                decode: { _, _ in
                    decodeCalls += 1
                    return UnshardedForwardResult(outputToken: 99, finalLogits: [])
                })
            XCTAssertEqual(generated, [Int32(stop)])
            XCTAssertEqual(decodeCalls, 0)
        }
    }

    func testRejectsInvalidPrefillAndContextOverflow() throws {
        XCTAssertThrowsError(
            try ReferenceGeneration.generate(
                promptTokens: [10], maxNewTokens: 1, prefill: { [-1] },
                decode: { _, _ in UnshardedForwardResult(outputToken: 1, finalLogits: []) }))
        XCTAssertThrowsError(
            try ReferenceGeneration.generate(
                promptTokens: [10], maxNewTokens: 1, prefill: { [] },
                decode: { _, _ in UnshardedForwardResult(outputToken: 1, finalLogits: []) }))
        XCTAssertThrowsError(
            try ReferenceGeneration.generate(
                promptTokens: Array(repeating: 10, count: UnshardedModelRunner.maximumContextLength),
                maxNewTokens: 2, prefill: { Array(repeating: 11, count: UnshardedModelRunner.maximumContextLength) },
                decode: { _, _ in UnshardedForwardResult(outputToken: 1, finalLogits: []) }))
    }
}
