import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch4GEMVTests: XCTestCase {
    func testBatch4GEMVWhenAvailable() throws {
        let environment = ProcessInfo.processInfo.environment
        guard let root = environment["MISTRAL5NANO_PACKAGE_ROOT"],
            let rankValue = environment["MISTRAL5NANO_RANK"],
            let rank = Int(rankValue)
        else {
            throw XCTSkip("set MISTRAL5NANO_PACKAGE_ROOT and MISTRAL5NANO_RANK")
        }
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: root), rank: rank)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let top = try loader.loadTopLevel(rank: rank)
        let weights = top.lmHead.weightBF16
        let rows = top.lmHead.localRows
        let columns = Mistral5NanoModelGeometry.hiddenSize
        var state: UInt64 = 0x123456789abcdef
        func next() -> Float {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            let value = Float((state >> 40) & 0xFFFFFF) / Float(0xFFFFFF)
            return value * 2 - 1
        }
        let inputs = (0..<4).map { _ in (0..<columns).map { _ in next() } }
        let context = try MetalContext()
        let baseline = try Mistral5NanoBF16LinearKernel(context: context)
        let batch = try Mistral5NanoBatch4GEMV(context: context)
        let weightBuffer = try batch.makeWeightBuffer(weights)
        let inputBuffers = try inputs.map { try batch.makeFloatBuffer($0) }
        var outputBuffers: [MTLBuffer] = []
        for _ in 0..<4 {
            guard let buffer = context.device.makeBuffer(
                length: rows * 4, options: .storageModeShared)
            else { return XCTFail("cannot allocate batch-4 output") }
            outputBuffers.append(buffer)
        }
        var singleSeconds = 0.0
        var batchSeconds = 0.0
        for iteration in 0..<7 {
            let singleStart = Date()
            for input in inputs {
                _ = try baseline.gemv(
                    weights: weights, input: input, rows: rows, columns: columns)
            }
            let singleElapsed = Date().timeIntervalSince(singleStart)
            let batchStart = Date()
            guard let command = context.commandQueue.makeCommandBuffer()
            else { return XCTFail("cannot create batch-4 command") }
            try batch.encodeGEMV(
                weights: weightBuffer,
                inputA: inputBuffers[0], inputB: inputBuffers[1],
                inputC: inputBuffers[2], inputD: inputBuffers[3],
                outputA: outputBuffers[0], outputB: outputBuffers[1],
                outputC: outputBuffers[2], outputD: outputBuffers[3],
                rows: rows, columns: columns, command: command)
            command.commit()
            command.waitUntilCompleted()
            let batchElapsed = Date().timeIntervalSince(batchStart)
            if iteration >= 2 {
                singleSeconds += singleElapsed
                batchSeconds += batchElapsed
            }
        }
        var maxDiff = Float(0)
        for token in 0..<4 {
            let expected = try baseline.gemv(
                weights: weights, input: inputs[token], rows: rows, columns: columns)
            let pointer = outputBuffers[token].contents().bindMemory(
                to: Float.self, capacity: rows)
            let actual = Array(UnsafeBufferPointer(start: pointer, count: rows))
            for i in 0..<rows {
                maxDiff = max(maxDiff, abs(expected[i] - actual[i]))
            }
        }
        print("MISTRAL_BATCH4_GEMV rows=\(rows) cols=\(columns) single_ms=\(singleSeconds / 5 * 1000) batch_ms=\(batchSeconds / 5 * 1000) max_diff=\(maxDiff)")
        XCTAssertEqual(maxDiff, 0)
    }
}
