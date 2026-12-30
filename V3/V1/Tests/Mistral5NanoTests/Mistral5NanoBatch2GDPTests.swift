import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch2GDPTests: XCTestCase {
    func testBatch2GDPWhenAvailable() throws {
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
        let inputA = (0..<hidden).map { Float(($0 % 101) - 50) * 0.001 }
        let inputB = (0..<hidden).map { Float(($0 % 89) - 44) * 0.001 }
        let single = try Mistral5NanoGDPAttention()
        single.resetState()
        let singleA = try single.decode(input: inputA, weights: weights)
        let singleB = try single.decode(input: inputB, weights: weights)
        let batch = try Mistral5NanoGDPAttention()
        batch.resetState()
        let pair = try batch.decodeBatch2(
            inputA: inputA, inputB: inputB, weights: weights)
        let maxDiff = max(
            zip(singleA, pair.a).map { abs($0 - $1) }.max() ?? 0,
            zip(singleB, pair.b).map { abs($0 - $1) }.max() ?? 0)
        let singleStart = Date()
        for _ in 0..<3 {
            single.resetState()
            _ = try single.decode(input: inputA, weights: weights)
            _ = try single.decode(input: inputB, weights: weights)
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            batch.resetState()
            _ = try batch.decodeBatch2(
                inputA: inputA, inputB: inputB, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH2_GDP block=\(block.block) maxdiff=\(maxDiff) pair_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(maxDiff, 0)
    }
}
