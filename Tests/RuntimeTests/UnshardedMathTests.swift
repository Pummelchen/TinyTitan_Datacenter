import Foundation
import XCTest
@testable import Runtime

final class UnshardedMathTests: XCTestCase {
    func testRouterUsesFP32TopTenSelectionAndStoresFP16WeightsInSlotOrder() throws {
        let logits = [Float](repeating: 1, count: 12) + [2, -1, 3]
        let routes = try UnshardedMath.route(logits: logits, topK: 10)
        XCTAssertEqual(routes.map(\.expertID), [14, 12, 0, 1, 2, 3, 4, 5, 6, 7])
        let total = routes.reduce(Float.zero) { $0 + $1.weight }
        let denominator = 1 + exp(Float(-1)) + 8 * exp(Float(-2))
        let expected = [3, 2] + [Float](repeating: 1, count: 8)
        XCTAssertEqual(routes.map(\.weight), expected.map { Float(Float16(exp($0 - 3) / denominator)) })
        XCTAssertEqual(total, expected.map { Float(Float16(exp($0 - 3) / denominator)) }.reduce(0, +), accuracy: 0)
        XCTAssertEqual(routes[2].weight, routes[3].weight)
    }

    func testRouterNormalizesVeryNegativeFiniteLogits() throws {
        let routes = try UnshardedMath.route(logits: [Float](repeating: -1e30, count: 10), topK: 10)
        XCTAssertEqual(routes.map(\.expertID), Array(0..<10))
        XCTAssertEqual(routes.map(\.weight), [Float](repeating: Float(Float16(0.1)), count: 10))
    }

    func testRouterRejectsWrongCountAndNonFiniteInputs() {
        XCTAssertThrowsError(try UnshardedMath.route(logits: [1], topK: 10))
        XCTAssertThrowsError(try UnshardedMath.route(logits: [Float](repeating: 0, count: 10) + [.nan], topK: 10))
    }

    func testStableGreedyArgmaxUsesLowerTokenOnExactTie() throws {
        XCTAssertEqual(try UnshardedMath.greedyArgmax([-1, 4, 4, 2]), 1)
        XCTAssertEqual(try UnshardedMath.greedyArgmax([-.infinity, -.infinity]), 0)
        XCTAssertThrowsError(try UnshardedMath.greedyArgmax([]))
        XCTAssertThrowsError(try UnshardedMath.greedyArgmax([0, .nan]))
    }

    func testRoutedThenSeparatelyGatedSharedAdditionOrder() {
        let routed = [Float(1), 2]
        let shared = [Float(3), 4]
        let gate: Float = 0.25
        let actual = UnshardedMath.addShared(routed: routed, shared: shared, gateLogit: gate)
        let sharedGate = Float(1 / (1 + exp(-0.25)))
        let expected = [1 + 3 * sharedGate, 2 + 4 * sharedGate].map { Float(Float16($0)) }
        XCTAssertEqual(actual, expected)
    }
}
