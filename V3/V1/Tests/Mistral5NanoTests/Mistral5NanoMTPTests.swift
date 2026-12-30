import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoMTPTests: XCTestCase {
    func testMTPWeightsAndProjectionWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let weights = try Mistral5NanoMTPLoader(reader: reader).load()
        XCTAssertEqual(
            weights.inputLinear.count,
            Mistral5NanoModelGeometry.hiddenSize
                * 2 * Mistral5NanoModelGeometry.hiddenSize
                * MemoryLayout<UInt16>.stride)
        let projection = try Mistral5NanoMTPInputProjection()
        let state = (0..<(2 * Mistral5NanoModelGeometry.hiddenSize)).map {
            Float(($0 % 101) - 50) * 0.001
        }
        let embedding = Array(state[0..<Mistral5NanoModelGeometry.hiddenSize])
        let hidden = Array(state[Mistral5NanoModelGeometry.hiddenSize...])
        let output = try projection.project(
            embedding: embedding, hidden: hidden, weights: weights)
        XCTAssertEqual(output.count, Mistral5NanoModelGeometry.hiddenSize)
        XCTAssertTrue(output.allSatisfy(\.isFinite))
        print("MISTRAL_MTP_PROJECTION out_count=\(output.count) finite=\(output.allSatisfy(\.isFinite)) first=\(output.prefix(4))")
    }
}
