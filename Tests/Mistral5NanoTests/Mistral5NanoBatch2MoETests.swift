import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch2MoETests: XCTestCase {
    func testBatch2MoELocalWhenAvailable() throws {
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
            if case .moe = block.ffn { return true }
            return false
        })
        let loaded = try Mistral5NanoBlockLoader(reader: reader).load(block: block)
        guard case let .moe(weights)? = loaded.ffn else {
            return XCTFail("MoE block did not load MoE weights")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let inputA = (0..<hidden).map { Float(($0 % 101) - 50) * 0.001 }
        let inputB = (0..<hidden).map { Float(($0 % 89) - 44) * 0.001 }
        let shortcutA = (0..<hidden).map { Float(($0 % 83) - 41) * 0.001 }
        let shortcutB = (0..<hidden).map { Float(($0 % 79) - 39) * 0.001 }
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) {
            block, expert in
            try reader.readExpertRecord(
                kind: .routed, block: block, expert: expert)
        }
        let recordAt: Mistral5NanoExpertRecordProvider = { expert in
            try cache.record(block: block.block, expert: expert)
        }
        let single = try Mistral5NanoMoEFFN()
        let localA = try single.local(
            ffnInput: inputA, shortcut: shortcutA, weights: weights,
            recordAt: recordAt)
        let localB = try single.local(
            ffnInput: inputB, shortcut: shortcutB, weights: weights,
            recordAt: recordAt)
        let batch = try Mistral5NanoMoEFFNBatch2()
        let pair = try batch.local(
            ffnInputA: inputA, ffnInputB: inputB,
            shortcutA: shortcutA, shortcutB: shortcutB,
            weights: weights, recordAtA: recordAt, recordAtB: recordAt)
        func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).map { abs($0 - $1) }.max() ?? 0
        }
        let diff = max(
            maxDiff(localA.routedLatent, pair.routedLatentA),
            maxDiff(localB.routedLatent, pair.routedLatentB),
            maxDiff(localA.sharedHidden, pair.sharedHiddenA),
            maxDiff(localB.sharedHidden, pair.sharedHiddenB))
        XCTAssertEqual(localA.routing, pair.routingA)
        XCTAssertEqual(localB.routing, pair.routingB)
        let singleStart = Date()
        for _ in 0..<3 {
            _ = try single.local(
                ffnInput: inputA, shortcut: shortcutA, weights: weights,
                recordAt: recordAt)
            _ = try single.local(
                ffnInput: inputB, shortcut: shortcutB, weights: weights,
                recordAt: recordAt)
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            _ = try batch.local(
                ffnInputA: inputA, ffnInputB: inputB,
                shortcutA: shortcutA, shortcutB: shortcutB,
                weights: weights, recordAtA: recordAt, recordAtB: recordAt)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH2_MOE block=\(block.block) maxdiff=\(diff) routing_eq=\(localA.routing == pair.routingA && localB.routing == pair.routingB) pair_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(diff, 0)
    }
}
