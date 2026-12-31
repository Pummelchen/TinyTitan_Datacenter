import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoExpertSubgroupTests: XCTestCase {
    func testSubgroupMatchesBaseWhenAvailable() throws {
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
        let records = try (0..<10).map { expert in
            try reader.readExpertRecord(
                kind: .routed, block: block.block, expert: expert)
        }
        let context = try MetalContext()
        let kernel = try Mistral5NanoExpertKernel(context: context)
        let weights = (0..<10).map { Float($0 + 1) / 55.0 }
        let input = (0..<768).map { Float(($0 % 89) - 44) / 127.0 }
        setenv("TTDD_EXPERT_W1_SUBGROUP", "0", 1)
        setenv("TTDD_EXPERT_W1_SUBGROUP_EXACT", "0", 1)
        let base = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        setenv("TTDD_EXPERT_W1_SUBGROUP", "1", 1)
        let subgroup = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        setenv("TTDD_EXPERT_W1_SUBGROUP", "0", 1)
        setenv("TTDD_EXPERT_W1_SUBGROUP_EXACT", "1", 1)
        let exact = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        setenv("TTDD_EXPERT_W1_SUBGROUP_EXACT", "0", 1)
        setenv("TTDD_EXPERT_W1_SUBGROUP_EXACT6", "1", 1)
        let exact6 = try kernel.forwardTopK(
            records: records, weights: weights, input: input)
        var maxDiff: Float = 0
        var exactDiff: Float = 0
        var exact6Diff: Float = 0
        for (a, b) in zip(base, subgroup) {
            maxDiff = max(maxDiff, abs(a - b))
        }
        for (a, b) in zip(base, exact) {
            exactDiff = max(exactDiff, abs(a - b))
        }
        for (a, b) in zip(base, exact6) {
            exact6Diff = max(exact6Diff, abs(a - b))
        }
        print("MISTRAL_SUBGROUP_DIFF max=\(maxDiff) exact=\(exactDiff) exact6=\(exact6Diff)")
        XCTAssertLessThan(maxDiff, 1e-4)
        XCTAssertEqual(exactDiff, 0)
        XCTAssertEqual(exact6Diff, 0)
    }
}
