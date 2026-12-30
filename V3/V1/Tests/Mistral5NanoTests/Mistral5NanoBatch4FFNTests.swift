import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch4FFNTests: XCTestCase {
    func testBatch4DenseFFNWhenAvailable() throws {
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
            if case .dense = block.ffn { return true }
            return false
        })
        let loaded = try Mistral5NanoBlockLoader(reader: reader).load(block: block)
        guard case let .dense(weights)? = loaded.ffn else {
            return XCTFail("dense block did not load dense FFN weights")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let inputs = (0..<4).map { token -> [Float] in
            (0..<hidden).map { index in
                Float((index % (97 + token)) - 48) * 0.001
            }
        }
        let single = try Mistral5NanoClampedFFN()
        let batch = try Mistral5NanoClampedFFNBatch4()
        let expected = try inputs.map {
            try single.forward(input: $0, weights: weights)
        }
        let actual = try batch.forward(inputs: inputs, weights: weights)
        var maxDiff = Float(0)
        for token in 0..<4 {
            for i in 0..<hidden {
                maxDiff = max(maxDiff, abs(expected[token][i] - actual[token][i]))
            }
        }
        let singleStart = Date()
        for _ in 0..<5 {
            for input in inputs {
                _ = try single.forward(input: input, weights: weights)
            }
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<5 {
            _ = try batch.forward(inputs: inputs, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH4_FFN block=\(block.block) rows=\(weights.localIntermediateSize) maxdiff=\(maxDiff) single_ms=\(singleSeconds / 5 * 1000) batch_ms=\(batchSeconds / 5 * 1000)")
        XCTAssertEqual(maxDiff, 0)
    }
}
