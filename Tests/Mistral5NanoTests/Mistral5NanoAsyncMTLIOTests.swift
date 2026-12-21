import Foundation
import Metal
import XCTest
@testable import MetalBackend
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoAsyncMTLIOTests: XCTestCase {
    func testAsyncMTLIOPrivateExpertWhenAvailable() throws {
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
        let context = try MetalContext()
        let device = context.device
        let block = try XCTUnwrap(geometry.blocks.first { block in
            if case .moe = block.ffn { return true }
            return false
        })
        let ids = (0..<10).map { (block.block, (block.block + $0 * 37) % 512) }
        let locations = try ids.map {
            try reader.expertRecordLocation(
                kind: .routed, block: $0.0, expert: $0.1)
        }
        let recordBytes = locations[0].length
        guard let ioQueue = try? device.makeIOCommandQueue(
                descriptor: {
                    let descriptor = MTLIOCommandQueueDescriptor()
                    descriptor.type = .concurrent
                    descriptor.priority = .high
                    return descriptor
                }()),
            let handle = try? device.makeIOFileHandle(url: locations[0].url),
            let event = device.makeSharedEvent()
        else {
            throw XCTSkip("MTLIO or shared event unavailable")
        }
        let buffers = (0..<10).map { _ in
            device.makeBuffer(
                length: recordBytes, options: .storageModePrivate)!
        }
        let expert = try Mistral5NanoExpertKernel(context: context)
        let gemvColumns = 3072
        let gemvRows = 3072
        let gemvWeights = device.makeBuffer(
            bytes: [UInt16](repeating: 0, count: gemvRows * gemvColumns),
            length: gemvRows * gemvColumns * 2,
            options: .storageModeShared)!
        let gemvInput = device.makeBuffer(
            bytes: [Float](repeating: 0.01, count: gemvColumns),
            length: gemvColumns * 4, options: .storageModeShared)!
        let gemvOutput = device.makeBuffer(
            length: gemvRows * 4, options: .storageModeShared)!
        func runGEMV() throws {
            guard let command = context.commandQueue.makeCommandBuffer() else {
                throw NSError(domain: "gemv", code: 1)
            }
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: command,
                weights: gemvWeights, x: gemvInput, y: gemvOutput,
                rows: gemvRows, cols: gemvColumns)
            command.commit(); command.waitUntilCompleted()
        }
        let input = (0..<768).map { Float(($0 % 89) - 44) / 127.0 }
        let weights = (0..<10).map { Float($0 + 1) / 55.0 }
        let records = try ids.map {
            try reader.readExpertRecord(kind: .routed, block: $0.0, expert: $0.1)
        }
        let expected = try expert.forwardTopK(
            records: records, weights: weights, input: input)
        func loadCommand(value: UInt64, signal: Bool) -> MTLIOCommandBuffer {
            let command = ioQueue.makeCommandBuffer()
            for (index, location) in locations.enumerated() {
                command.load(
                    buffers[index], offset: 0, size: recordBytes,
                    sourceHandle: handle,
                    sourceHandleOffset: Int(location.offset))
            }
            if signal { command.signalEvent(event, value: value) }
            return command
        }
        // Warm both paths once.
        let warmLoad = loadCommand(value: 1, signal: false)
        warmLoad.commit(); warmLoad.waitUntilCompleted()
        _ = try expert.forwardTopK(
            recordBuffers: buffers, weights: weights, input: input)
        let reps = 5
        func measure(_ body: () throws -> Void) rethrows -> Double {
            let start = Date()
            for _ in 0..<reps { try body() }
            return Date().timeIntervalSince(start) / Double(reps)
        }
        let loadTime = measure {
            let command = loadCommand(value: 2, signal: false)
            command.commit(); command.waitUntilCompleted()
        }
        let gemvTime = try measure { try runGEMV() }
        let gemvThenLoadTime = try measure {
            try runGEMV()
            let command = loadCommand(value: 2, signal: false)
            command.commit(); command.waitUntilCompleted()
        }
        let concurrentTime = try measure {
            let command = loadCommand(value: 2, signal: false)
            command.commit()
            try runGEMV()
            command.waitUntilCompleted()
        }
        let computeTime = try measure {
            _ = try expert.forwardTopK(
                recordBuffers: buffers, weights: weights, input: input)
        }
        let sequentialTime = try measure {
            let command = loadCommand(value: 3, signal: false)
            command.commit(); command.waitUntilCompleted()
            _ = try expert.forwardTopK(
                recordBuffers: buffers, weights: weights, input: input)
        }
        var eventValue: UInt64 = 4
        let overlapTime = try measure {
            let value = eventValue
            eventValue += 1
            let load = loadCommand(value: value, signal: true)
            load.commit()
            let result = try expert.forwardTopK(
                recordBuffers: buffers, weights: weights, input: input,
                waitForEvent: event, eventValue: value)
            load.waitUntilCompleted()
            XCTAssertEqual(result.count, expected.count)
        }
        let overlapResult = try expert.forwardTopK(
            recordBuffers: buffers, weights: weights, input: input)
        let maxDifference = zip(overlapResult, expected).map {
            abs($0 - $1)
        }.max() ?? 0
        print("MISTRAL_ASYNC_MTLIO load=\(loadTime) gemv=\(gemvTime) gemvThenLoad=\(gemvThenLoadTime) concurrent=\(concurrentTime) compute=\(computeTime) sequential=\(sequentialTime) overlap=\(overlapTime) maxdiff=\(maxDifference)")
        XCTAssertEqual(maxDifference, 0, accuracy: 1e-7)
    }
}
