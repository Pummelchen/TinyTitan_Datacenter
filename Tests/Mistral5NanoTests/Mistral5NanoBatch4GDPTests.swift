import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch4GDPTests: XCTestCase {
    func testBatch4GDPWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let block = try XCTUnwrap(geometry.blocks.first { block in
            if case .gdp = block.mixer { return true }
            return false
        })
        let loaded = try Mistral5NanoBlockLoader(reader: reader).load(block: block)
        guard case let .gdp(weights) = loaded.attention else {
            return XCTFail("GDP block did not load GDP weights")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let inputs = (0..<4).map { token -> [Float] in
            (0..<hidden).map { Float(($0 % (101 + token)) - 50) * 0.001 }
        }
        let single = try Mistral5NanoGDPAttention()
        single.resetState()
        let expected = try inputs.map {
            try single.decode(input: $0, weights: weights)
        }
        let batch = try Mistral5NanoGDPAttention()
        batch.resetState()
        let actual = try batch.decodeBatch4(inputs: inputs, weights: weights)
        var maxDiff = Float(0)
        for token in 0..<4 {
            for i in 0..<hidden {
                maxDiff = max(maxDiff, abs(expected[token][i] - actual[token][i]))
            }
        }
        let singleStart = Date()
        for _ in 0..<3 {
            single.resetState()
            for input in inputs {
                _ = try single.decode(input: input, weights: weights)
            }
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            batch.resetState()
            _ = try batch.decodeBatch4(inputs: inputs, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH4_GDP block=\(block.block) maxdiff=\(maxDiff) single_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(maxDiff, 0)
    }
}
