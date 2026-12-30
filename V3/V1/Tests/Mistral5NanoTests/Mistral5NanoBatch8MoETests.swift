import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch8MoETests: XCTestCase {
    func testBatch8MoELocalWhenAvailable() throws {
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
        let ffnInputs = (0..<8).map { token in
            (0..<hidden).map { Float(($0 % (101 + token)) - 50) * 0.001 }
        }
        let shortcuts = (0..<8).map { token in
            (0..<hidden).map { Float(($0 % (83 + token)) - 41) * 0.001 }
        }
        let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) {
            block, expert in
            try reader.readExpertRecord(
                kind: .routed, block: block, expert: expert)
        }
        let recordAt: Mistral5NanoExpertRecordProvider = { expert in
            try cache.record(block: block.block, expert: expert)
        }
        let single = try Mistral5NanoMoEFFN()
        let expected = try (0..<8).map {
            try single.local(
                ffnInput: ffnInputs[$0], shortcut: shortcuts[$0],
                weights: weights, recordAt: recordAt)
        }
        let records = Array(repeating: recordAt, count: 8)
        let batch = try Mistral5NanoMoEFFNBatch8()
        let actual = try batch.local(
            ffnInputs: ffnInputs, shortcuts: shortcuts, weights: weights,
            records: records)
        func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).map { abs($0 - $1) }.max() ?? 0
        }
        var diff = Float(0)
        for token in 0..<8 {
            XCTAssertEqual(expected[token].routing, actual.routing[token])
            diff = max(diff, maxDiff(
                expected[token].routedLatent, actual.routedLatent[token]))
            diff = max(diff, maxDiff(
                expected[token].sharedHidden, actual.sharedHidden[token]))
        }
        let singleStart = Date()
        for _ in 0..<3 {
            for token in 0..<8 {
                _ = try single.local(
                    ffnInput: ffnInputs[token], shortcut: shortcuts[token],
                    weights: weights, recordAt: recordAt)
            }
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            _ = try batch.local(
                ffnInputs: ffnInputs, shortcuts: shortcuts, weights: weights,
                records: records)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH8_MOE block=\(block.block) maxdiff=\(diff) single_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(diff, 0)
    }
}
