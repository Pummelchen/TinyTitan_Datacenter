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
    private var scratch: [String: MTLBuffer] = [:]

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
        let inputBuffer = try scratchBuffer(
            "gemv.input", length: columns * MemoryLayout<Float>.stride)
        upload(input, into: inputBuffer)
        let outputBuffer = try scratchBuffer(
            "gemv.output", length: rows * MemoryLayout<Float>.stride)
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate linear command buffer")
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
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "linear command failed")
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
        let inputBuffer = try scratchBuffer(
            "gemvBatch.input", length: columns * MemoryLayout<Float>.stride)
        upload(input, into: inputBuffer)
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
            let outputBuffer = try scratchBuffer(
                "gemvBatch.output.\(index)",
                length: rows[index] * MemoryLayout<Float>.stride)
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
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "batched GEMV command failed")
        withExtendedLifetime(weightBuffers) {}
        return outputBuffers.enumerated().map { index, buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: rows[index])
            return Array(UnsafeBufferPointer(
                start: pointer, count: rows[index]))
        }
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 command buffer")
        }
        return command
    }

    public func makeFloatBuffer(_ values: [Float]) throws -> MTLBuffer {
        guard let buffer = context.device.makeBuffer(
            bytes: values, length: values.count * MemoryLayout<Float>.stride,
            options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 float buffer")
        }
        return buffer
    }

    public func makeSharedBuffer(length: Int) throws -> MTLBuffer {
        guard let buffer = context.device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 shared buffer")
        }
        return buffer
    }

    public func scratchFloatBuffer(
        _ key: String, values: [Float]
    ) throws -> MTLBuffer {
        let buffer = try scratchBuffer(
            key, length: values.count * MemoryLayout<Float>.stride)
        upload(values, into: buffer)
        return buffer
    }

    public func scratchSharedBuffer(
        _ key: String, length: Int
    ) throws -> MTLBuffer {
        try scratchBuffer(key, length: length)
    }

    public func encodeGEMV(
        weights: Data, inputBuffer: MTLBuffer, outputBuffer: MTLBuffer,
        rows: Int, columns: Int, command: MTLCommandBuffer
    ) throws {
        guard rows > 0, columns > 0,
            weights.count == rows * columns * MemoryLayout<UInt16>.stride,
            inputBuffer.length >= columns * MemoryLayout<Float>.stride,
            outputBuffer.length >= rows * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid encoded BF16 GEMV shape")
        }
        let weightBuffer = try weightBuffer(weights)
        do {
            try MetalOps.encodeBF16GEMV(
                context: context, commandBuffer: command,
                weights: weightBuffer, x: inputBuffer, y: outputBuffer,
                rows: rows, cols: columns)
        } catch {
            throw Mistral5NanoMetalError.commandFailed("\(error)")
        }
    }

    /// Single fused BF16 GEMV followed by GPU blits that split the result into
    /// the caller's logical projection buffers.
    public func encodeProjectionSplit(
        weights: Data, input: [Float], splitRows: [Int],
        command: MTLCommandBuffer
    ) throws -> [MTLBuffer] {
        guard !splitRows.isEmpty, splitRows.allSatisfy({ $0 > 0 }), !input.isEmpty
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "projection split requires positive rows and input")
        }
        let columns = input.count
        let totalRows = splitRows.reduce(0, +)
        guard weights.count == totalRows * columns * MemoryLayout<UInt16>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "fused projection weight has invalid shape")
        }
        let inputBuffer = try scratchBuffer(
            "projectionSplit.input", length: columns * MemoryLayout<Float>.stride)
        upload(input, into: inputBuffer)
        let fused = try scratchBuffer(
            "projectionSplit.output",
            length: totalRows * MemoryLayout<Float>.stride)
        try encodeGEMV(
            weights: weights, inputBuffer: inputBuffer,
            outputBuffer: fused, rows: totalRows, columns: columns,
            command: command)
        guard let blit = command.makeBlitCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create projection split blit encoder")
        }
        var outputs: [MTLBuffer] = []
        outputs.reserveCapacity(splitRows.count)
        var sourceRow = 0
        for rows in splitRows {
            let output = try scratchBuffer(
                "projectionSplit.part.\(outputs.count)",
                length: rows * MemoryLayout<Float>.stride)
            blit.copy(
                from: fused, sourceOffset: sourceRow * MemoryLayout<Float>.stride,
                to: output, destinationOffset: 0,
                size: rows * MemoryLayout<Float>.stride)
            outputs.append(output)
            sourceRow += rows
        }
        blit.endEncoding()
        return outputs
    }

    public func encodeGEMVBatch(
        weights: [Data], input: [Float], rows: [Int],
        command: MTLCommandBuffer
    ) throws -> [MTLBuffer] {
        guard !weights.isEmpty, weights.count == rows.count, !input.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batched encoded GEMV requires matching nonempty inputs")
        }
        let columns = input.count
        let inputBuffer = try scratchBuffer(
            "encodeBatch.input", length: columns * MemoryLayout<Float>.stride)
        upload(input, into: inputBuffer)
        var outputs: [MTLBuffer] = []
        outputs.reserveCapacity(weights.count)
        for index in 0..<weights.count {
            guard rows[index] > 0,
                weights[index].count
                    == rows[index] * columns * MemoryLayout<UInt16>.stride
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched encoded GEMV weight \(index) has invalid shape")
            }
            let outputBuffer = try scratchBuffer(
                "encodeBatch.output.\(index)",
                length: rows[index] * MemoryLayout<Float>.stride)
            try encodeGEMV(
                weights: weights[index], inputBuffer: inputBuffer,
                outputBuffer: outputBuffer, rows: rows[index],
                columns: columns, command: command)
            outputs.append(outputBuffer)
        }
        return outputs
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

    private func scratchBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let buffer = scratch[key], buffer.length >= length {
            return buffer
        }
        guard let buffer = context.device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 scratch")
        }
        scratch[key] = buffer
        return buffer
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, !values.isEmpty else { return }
            memcpy(buffer.contents(), base, values.count * MemoryLayout<Float>.stride)
        }
    }
}
