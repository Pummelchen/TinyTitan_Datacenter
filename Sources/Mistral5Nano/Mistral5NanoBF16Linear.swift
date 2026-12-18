import Darwin
import Foundation
import Metal
import MetalBackend

/// Reusable BF16-weight / F32-activation GEMV backed by the optimized MetalBackend kernel.
public final class Mistral5NanoBF16LinearKernel {
    private let context: MetalContext
    private struct WeightKey: Hashable {
        let address: Int
        let byteCount: Int
    }
    private var weightCache: [WeightKey: (data: Data, buffer: MTLBuffer)] = [:]
    private let weightCacheLock = NSLock()

    public init(context: MetalContext? = nil) throws {
        if let context {
            self.context = context
        } else {
            self.context = try MetalContext()
        }
    }

    public func gemv(
        weights: Data, input: [Float], rows: Int, columns: Int
    ) throws -> [Float] {
        guard rows > 0, columns > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid linear shape \(rows)×\(columns)")
        }
        guard weights.count == rows * columns * MemoryLayout<UInt16>.stride else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "linear weight buffer has \(weights.count) bytes, expected \(rows * columns * 2)")
        }
        guard input.count == columns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "linear input has \(input.count) elements, expected \(columns)")
        }
        let weightsBuffer = try weightBuffer(weights)
        let inputBuffer = makeBuffer(input)
        guard let outputBuffer = context.device.makeBuffer(
            length: rows * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate linear buffers")
        }
        do {
            try MetalOps.encodeBF16GEMV(
                context: context,
                commandBuffer: command,
                weights: weightsBuffer,
                x: inputBuffer,
                y: outputBuffer,
                rows: rows,
                cols: columns)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "linear command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(to: Float.self, capacity: rows)
        return Array(UnsafeBufferPointer(start: pointer, count: rows))
    }

    public func gemvBatch(
        weights: [Data], input: [Float], rows: [Int]
    ) throws -> [[Float]] {
        guard !weights.isEmpty, weights.count == rows.count, !input.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batched GEMV requires matching nonempty weights, rows, and input")
        }
        let columns = input.count
        let inputBuffer = makeBuffer(input)
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batched GEMV command buffer")
        }
        var outputBuffers: [MTLBuffer] = []
        var weightBuffers: [MTLBuffer] = []
        outputBuffers.reserveCapacity(weights.count)
        weightBuffers.reserveCapacity(weights.count)
        for index in 0..<weights.count {
            guard rows[index] > 0,
                weights[index].count
                    == rows[index] * columns * MemoryLayout<UInt16>.stride
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched GEMV weight \(index) has invalid shape")
            }
            let weightBuffer = try weightBuffer(weights[index])
            guard let outputBuffer = context.device.makeBuffer(
                length: rows[index] * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batched GEMV output")
            }
            do {
                try MetalOps.encodeBF16GEMV(
                    context: context,
                    commandBuffer: command,
                    weights: weightBuffer,
                    x: inputBuffer,
                    y: outputBuffer,
                    rows: rows[index],
                    cols: columns)
            } catch {
                throw Mistral5NanoMetalError.commandFailed("\(error)")
            }
            weightBuffers.append(weightBuffer)
            outputBuffers.append(outputBuffer)
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "batched GEMV command failed")
        }
        withExtendedLifetime(weightBuffers) {}
        return outputBuffers.enumerated().map { index, buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: rows[index])
            return Array(UnsafeBufferPointer(
                start: pointer, count: rows[index]))
        }
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }

    private func weightBuffer(_ weights: Data) throws -> MTLBuffer {
        let pageSize = Int(getpagesize())
        let address = weights.withUnsafeBytes {
            $0.baseAddress.map { Int(bitPattern: $0) }
        }
        if let address, address % pageSize == 0,
            weights.count % pageSize == 0
        {
            let key = WeightKey(address: address, byteCount: weights.count)
            weightCacheLock.lock()
            if let cached = weightCache[key] {
                weightCacheLock.unlock()
                return cached.buffer
            }
            weightCacheLock.unlock()
            guard let pointer = UnsafeMutableRawPointer(bitPattern: address),
                let buffer = context.device.makeBuffer(
                    bytesNoCopy: pointer, length: weights.count,
                    options: .storageModeShared, deallocator: nil)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot wrap page-aligned BF16 weights")
            }
            weightCacheLock.lock()
            if let existing = weightCache[key] {
                weightCacheLock.unlock()
                return existing.buffer
            }
            weightCache[key] = (weights, buffer)
            weightCacheLock.unlock()
            return buffer
        }
        return makeBuffer(weights)
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }
}
