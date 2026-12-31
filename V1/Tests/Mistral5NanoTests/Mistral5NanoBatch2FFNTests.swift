import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch2FFNTests: XCTestCase {
    func testBatch2DenseFFNWhenAvailable() throws {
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
        let state: (Int) -> Float = { index in
            Float((index % 97) - 48) * 0.001
        }
        let inputA = (0..<Mistral5NanoModelGeometry.hiddenSize).map(state)
        let inputB = (0..<Mistral5NanoModelGeometry.hiddenSize).map {
            Float(($0 % 89) - 44) * 0.001
        }
        let single = try Mistral5NanoClampedFFN()
        let batch = try Mistral5NanoClampedFFNBatch2()
        let singleA = try single.forward(input: inputA, weights: weights)
        let singleB = try single.forward(input: inputB, weights: weights)
        let pair = try batch.forward(
            inputA: inputA, inputB: inputB, weights: weights)
        let maxDiff = max(
            zip(singleA, pair.a).map { abs($0 - $1) }.max() ?? 0,
            zip(singleB, pair.b).map { abs($0 - $1) }.max() ?? 0)
        let singleStart = Date()
        for _ in 0..<5 {
            _ = try single.forward(input: inputA, weights: weights)
            _ = try single.forward(input: inputB, weights: weights)
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<5 {
            _ = try batch.forward(inputA: inputA, inputB: inputB, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH2_FFN block=\(block.block) rows=\(weights.localIntermediateSize) maxdiff=\(maxDiff) pair_ms=\(singleSeconds / 5 * 1000) batch_ms=\(batchSeconds / 5 * 1000)")
        XCTAssertEqual(maxDiff, 0)
    }
}
