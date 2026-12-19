import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch2SparseTests: XCTestCase {
    func testBatch2SparseAllVisibleWhenAvailable() throws {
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
            if case .sparseMQA = block.mixer { return true }
            return false
        })
        let loaded = try Mistral5NanoBlockLoader(reader: reader).load(block: block)
        guard case let .sparse(weights) = loaded.attention else {
            return XCTFail("sparse block did not load sparse weights")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let inputA = (0..<hidden).map { Float(($0 % 101) - 50) * 0.001 }
        let inputB = (0..<hidden).map { Float(($0 % 89) - 44) * 0.001 }
        let single = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        let stageA = try single.stage(
            input: inputA, position: 0, topK: 2048, weights: weights,
            allVisible: true)
        let partialA = try single.finalizeAllVisible(stage: stageA)
        let stageB = try single.stage(
            input: inputB, position: 1, topK: 2048, weights: weights,
            allVisible: true)
        let partialB = try single.finalizeAllVisible(stage: stageB)
        let batch = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        let pair = try batch.forwardBatchAllVisible(
            inputA: inputA, inputB: inputB, position: 0, weights: weights)
        func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).map { abs($0 - $1) }.max() ?? 0
        }
        let diff = max(
            maxDiff(partialA.attended, pair.a.attended),
            maxDiff(partialB.attended, pair.b.attended),
            maxDiff(partialA.lse, pair.a.lse),
            maxDiff(partialB.lse, pair.b.lse))
        let singleStart = Date()
        for _ in 0..<3 {
            let s = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
            let a = try s.stage(
                input: inputA, position: 0, topK: 2048, weights: weights,
                allVisible: true)
            _ = try s.finalizeAllVisible(stage: a)
            let b = try s.stage(
                input: inputB, position: 1, topK: 2048, weights: weights,
                allVisible: true)
            _ = try s.finalizeAllVisible(stage: b)
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            let s = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
            _ = try s.forwardBatchAllVisible(
                inputA: inputA, inputB: inputB, position: 0, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH2_SPARSE block=\(block.block) maxdiff=\(diff) pair_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(diff, 0)
    }
}
