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

    func testUnroundedPrecisionRequirementDispatchesProviderImplementation() throws {
        func project(_ provider: any UnshardedWeightProviding) throws -> [Float] {
            try provider.q8GEMVUnrounded(named: "router", rows: 1, columns: 64, input: [])
        }

        XCTAssertEqual(try project(PrecisionContractWeights()), [0.5001])
    }

    func testQ8GEMVUsesGroupFactoringAndLaneReduction() throws {
        var tile = Data(repeating: 0, count: 68)
        for lane in 0..<64 { tile[lane] = UInt8(lane) }
        let scaleBits = UInt16(Float(0.03125).bitPattern >> 16)
        let biasBits = UInt16(Float(-0.125).bitPattern >> 16)
        tile[64] = UInt8(scaleBits & 0xff)
        tile[65] = UInt8(scaleBits >> 8)
        tile[66] = UInt8(biasBits & 0xff)
        tile[67] = UInt8(biasBits >> 8)
        let input = (0..<64).map { Float(Float16(Float($0 % 9) * 0.125 - 0.5)) }
        var lanes: [Float] = []
        for lane in 0..<32 {
            let x0 = input[lane * 2], x1 = input[lane * 2 + 1]
            let dot = Float(lane * 2) * x0 + Float(lane * 2 + 1) * x1
            lanes.append(0.03125 * dot - 0.125 * (x0 + x1))
        }
        var stride = 16
        while stride > 0 {
            for lane in 0..<stride { lanes[lane] += lanes[lane + stride] }
            stride /= 2
        }
        let result = try UnshardedMath.q8GEMV(tiles: tile, rows: 1, columns: 64, input: input)
        XCTAssertEqual(result, [Float(Float16(lanes[0]))])
        let raw = try UnshardedMath.q8GEMVRaw(tiles: tile, rows: 1, columns: 64, input: input)
        XCTAssertEqual(raw, [lanes[0]])
    }
}

private final class PrecisionContractWeights: ScriptedWeights {
    override func q8GEMV(
        named name: String, rows: Int, columns: Int, input: [Float]
    ) throws -> [Float] {
        [0.5]
    }

    override func q8GEMVUnrounded(
        named name: String, rows: Int, columns: Int, input: [Float]
    ) throws -> [Float] {
        [0.5001]
    }
}
