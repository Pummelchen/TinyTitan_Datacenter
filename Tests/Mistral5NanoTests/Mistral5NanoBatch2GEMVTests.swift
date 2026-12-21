import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoBatch2GEMVTests: XCTestCase {
    func testBatch2GEMVWhenAvailable() throws {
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
        let inputA = (0..<columns).map { _ in next() }
        let inputB = (0..<columns).map { _ in next() }
        let context = try MetalContext()
        let baseline = try Mistral5NanoBF16LinearKernel(context: context)
        let batch = try Mistral5NanoBatch2GEMV(context: context)
        _ = try baseline.gemv(
            weights: weights, input: inputA, rows: rows, columns: columns)
        let weightBuffer = try batch.makeWeightBuffer(weights)
        let inputABuffer = try batch.makeFloatBuffer(inputA)
        let inputBBuffer = try batch.makeFloatBuffer(inputB)
        guard let outputABuffer = context.device.makeBuffer(
                length: rows * 4, options: .storageModeShared),
            let outputBBuffer = context.device.makeBuffer(
                length: rows * 4, options: .storageModeShared),
            let outputA = try? baseline.gemv(
                weights: weights, input: inputA, rows: rows, columns: columns),
            let outputB = try? baseline.gemv(
                weights: weights, input: inputB, rows: rows, columns: columns)
        else {
            return XCTFail("cannot allocate batch-2 GEMV outputs")
        }
        var batchA: [Float] = []
        var batchB: [Float] = []
        var pairSeconds = 0.0
        var batchSeconds = 0.0
        for iteration in 0..<7 {
            let pairStart = Date()
            _ = try baseline.gemv(
                weights: weights, input: inputA, rows: rows, columns: columns)
            _ = try baseline.gemv(
                weights: weights, input: inputB, rows: rows, columns: columns)
            let pairElapsed = Date().timeIntervalSince(pairStart)
            let batchStart = Date()
            guard let commandBuffer = context.commandQueue.makeCommandBuffer()
            else { return XCTFail("cannot create batch command") }
            try batch.encodeGEMV(
                weights: weightBuffer, inputA: inputABuffer, inputB: inputBBuffer,
                outputA: outputABuffer, outputB: outputBBuffer,
                rows: rows, columns: columns, command: commandBuffer)
            commandBuffer.commit()
            commandBuffer.waitUntilCompleted()
            let batchElapsed = Date().timeIntervalSince(batchStart)
            if iteration >= 2 {
                pairSeconds += pairElapsed
                batchSeconds += batchElapsed
            }
            if iteration == 6 {
                let pointerA = outputABuffer.contents().bindMemory(
                    to: Float.self, capacity: rows)
                let pointerB = outputBBuffer.contents().bindMemory(
                    to: Float.self, capacity: rows)
                batchA = Array(UnsafeBufferPointer(start: pointerA, count: rows))
                batchB = Array(UnsafeBufferPointer(start: pointerB, count: rows))
            }
        }
        var maxDiff = Float(0)
        for i in 0..<rows {
            maxDiff = max(maxDiff, abs(outputA[i] - batchA[i]))
            maxDiff = max(maxDiff, abs(outputB[i] - batchB[i]))
        }
        print("MISTRAL_BATCH2_GEMV rows=\(rows) cols=\(columns) pair_ms=\(pairSeconds / 5 * 1000) batch_ms=\(batchSeconds / 5 * 1000) max_diff=\(maxDiff)")
        XCTAssertEqual(maxDiff, 0)
    }
}
