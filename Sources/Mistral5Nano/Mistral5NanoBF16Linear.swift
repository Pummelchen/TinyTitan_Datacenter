import Foundation
import Metal
import MetalBackend

/// Reusable BF16-weight / F32-activation GEMV backed by the optimized MetalBackend kernel.
public final class Mistral5NanoBF16LinearKernel {
    private let context: MetalContext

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
        let weightsBuffer = makeBuffer(weights)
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

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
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
