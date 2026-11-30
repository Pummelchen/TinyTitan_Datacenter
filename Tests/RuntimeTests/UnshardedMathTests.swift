import Foundation
import XCTest
@testable import Runtime

final class UnshardedMathTests: XCTestCase {
    func testRouterUsesFP32TopTenLowerIDTiesAndNormalizesInSlotOrder() throws {
        let logits = [Float](repeating: 1, count: 12) + [2, -1, 3]
        let routes = try UnshardedMath.route(logits: logits, topK: 10)
        XCTAssertEqual(routes.map(\.expertID), [14, 12, 0, 1, 2, 3, 4, 5, 6, 7])
        let total = routes.reduce(Float.zero) { $0 + $1.weight }
        XCTAssertEqual(total, 1, accuracy: 1e-6)
        XCTAssertEqual(routes[2].weight, routes[3].weight)
    }

    func testRouterNormalizesVeryNegativeFiniteLogits() throws {
        let routes = try UnshardedMath.route(logits: [Float](repeating: -1e30, count: 10), topK: 10)
        XCTAssertEqual(routes.map(\.expertID), Array(0..<10))
        XCTAssertEqual(routes.reduce(Float.zero) { $0 + $1.weight }, 1, accuracy: 1e-6)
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
        let expected: [Float] = [1 + 3 * sharedGate, 2 + 4 * sharedGate]
        XCTAssertEqual(actual, expected)
    }
}
