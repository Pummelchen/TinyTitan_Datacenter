import Foundation
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch8SparseTests: XCTestCase {
    func testBatch8SparseAllVisibleWhenAvailable() throws {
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
        let inputs = (0..<8).map { token in
            (0..<hidden).map { Float(($0 % (101 + token)) - 50) * 0.001 }
        }
        let single = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        single.reset()
        var expected: [Mistral5NanoSparsePartial] = []
        for position in 0..<8 {
            let stage = try single.stage(
                input: inputs[position], position: position, topK: 2048,
                weights: weights, allVisible: true)
            expected.append(try single.finalizeAllVisible(stage: stage))
        }
        let batch = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        batch.reset()
        let actual = try batch.forwardBatchAllVisible8(
            inputs: inputs, position: 0, weights: weights)
        func maxDiff(_ a: [Float], _ b: [Float]) -> Float {
            zip(a, b).map { abs($0 - $1) }.max() ?? 0
        }
        var diff = Float(0)
        for token in 0..<8 {
            diff = max(diff, maxDiff(expected[token].attended, actual[token].attended))
            diff = max(diff, maxDiff(expected[token].lse, actual[token].lse))
        }
        single.reset()
        batch.reset()
        let singleStart = Date()
        for _ in 0..<3 {
            single.reset()
            for position in 0..<8 {
                let stage = try single.stage(
                    input: inputs[position], position: position, topK: 2048,
                    weights: weights, allVisible: true)
                _ = try single.finalizeAllVisible(stage: stage)
            }
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        for _ in 0..<3 {
            batch.reset()
            _ = try batch.forwardBatchAllVisible8(
                inputs: inputs, position: 0, weights: weights)
        }
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH8_SPARSE block=\(block.block) maxdiff=\(diff) single_ms=\(singleSeconds / 3 * 1000) batch_ms=\(batchSeconds / 3 * 1000)")
        XCTAssertEqual(diff, 0)
    }

    func testBatch8SparseAtContextWhenAvailable() throws {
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
        func input(_ index: Int) -> [Float] {
            (0..<hidden).map { Float((($0 + index) % 97) - 48) * 0.001 }
        }
        let prefill = 64
        let single = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        let batch = try Mistral5NanoSparseMQADCP(rank: rank, worldSize: 4)
        single.reset(); batch.reset()
        for position in 0..<prefill {
            let value = input(position)
            let stage = try single.stage(
                input: value, position: position, topK: 2048,
                weights: weights, allVisible: true)
            _ = try single.finalizeAllVisible(stage: stage)
            let stage2 = try batch.stage(
                input: value, position: position, topK: 2048,
                weights: weights, allVisible: true)
            _ = try batch.finalizeAllVisible(stage: stage2)
        }
        let singleStart = Date()
        for offset in 0..<8 {
            let stage = try single.stage(
                input: input(prefill + offset), position: prefill + offset,
                topK: 2048, weights: weights, allVisible: true)
            _ = try single.finalizeAllVisible(stage: stage)
        }
        let singleSeconds = Date().timeIntervalSince(singleStart)
        let batchStart = Date()
        _ = try batch.forwardBatchAllVisible8(
            inputs: (0..<8).map { input(prefill + $0) },
            position: prefill, weights: weights)
        let batchSeconds = Date().timeIntervalSince(batchStart)
        print("MISTRAL_BATCH8_SPARSE_CONTEXT prefill=\(prefill) single_ms=\(singleSeconds * 1000) batch_ms=\(batchSeconds * 1000)")
    }
}
