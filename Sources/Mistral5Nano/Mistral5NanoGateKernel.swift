import Foundation
import Metal
import MetalBackend
import Package

/// BF16 gate projection followed by the exact top-10 router.
public final class Mistral5NanoGateKernel {
    private let context: MetalContext
    private let router: Mistral5NanoRouterKernel

    public init(context: MetalContext? = nil) throws {
        if let context {
            self.context = context
        } else {
            self.context = try MetalContext()
        }
        self.router = try Mistral5NanoRouterKernel()
    }

    public func gateLogits(weightsBF16: Data, input: [Float]) throws -> [Float] {
        let rows = Mistral5NanoModelGeometry.routedExperts
        let columns = Mistral5NanoModelGeometry.hiddenSize
        guard weightsBF16.count == rows * columns * MemoryLayout<UInt16>.stride else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate weight buffer has \(weightsBF16.count) bytes, expected \(rows * columns * 2)")
        }
        guard input.count == columns else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "gate input has \(input.count) elements, expected \(columns)")
        }
        let weightsBuffer = makeBuffer(weightsBF16)
        let inputBuffer = makeBuffer(input)
        guard let outputBuffer = context.device.makeBuffer(
            length: rows * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate gate buffers")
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
                command.error?.localizedDescription ?? "gate command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(to: Float.self, capacity: rows)
        return Array(UnsafeBufferPointer(start: pointer, count: rows))
    }

    public func route(
        weightsBF16: Data, input: [Float], biases: [Float]
    ) throws -> Mistral5NanoRouterResult {
        let logits = try gateLogits(weightsBF16: weightsBF16, input: input)
        return try router.route(logits: logits, biases: biases)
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
