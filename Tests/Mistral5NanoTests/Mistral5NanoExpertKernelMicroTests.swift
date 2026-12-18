import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoExpertKernelMicroTests: XCTestCase {
    func testExpertKernelSameVsDistinctRecordsWhenAvailable() throws {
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
        let block = try XCTUnwrap(geometry.blocks.first { candidate in
            if case .moe = candidate.ffn { return true }
            return false
        })
        let topK = Mistral5NanoModelGeometry.topKExperts
        let records = try (0..<topK).map {
            try reader.readExpertRecord(
                kind: .routed, block: block.block, expert: $0)
        }
        let same = Array(repeating: records[0], count: topK)
        let weights = [Float](repeating: 0.1, count: topK)
        let input = [Float](repeating: 0.01, count: Mistral5NanoExpertWeights.w1Columns)
        let context = try MetalContext()
        let kernel = try Mistral5NanoExpertKernel(context: context)
        _ = try kernel.forwardTopK(records: same, weights: weights, input: input)
        _ = try kernel.forwardTopK(records: records, weights: weights, input: input)
        let repetitions = 20
        func measure(_ recs: [Data]) throws -> Double {
            let start = Date()
            for _ in 0..<repetitions {
                _ = try kernel.forwardTopK(records: recs, weights: weights, input: input)
            }
            return Date().timeIntervalSince(start) / Double(repetitions)
        }
        let sameSeconds = try measure(same)
        let distinctSeconds = try measure(records)
        print("MISTRAL_EXPERT_RECORDS same=\(sameSeconds) distinct=\(distinctSeconds)")
        XCTAssertGreaterThan(sameSeconds, 0)
    }
}
