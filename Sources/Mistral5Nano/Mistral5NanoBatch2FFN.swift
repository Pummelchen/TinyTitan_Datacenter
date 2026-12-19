import Foundation
import Metal
import MetalBackend
import Package

/// Shared-sequence batch-2 clamped FFN for two token positions. The two inputs
/// use the same w1 and w2 weights; the batch2 GEMV reads each weight row once.
public final class Mistral5NanoClampedFFNBatch2 {
    private let context: MetalContext
    private let gemv: Mistral5NanoBatch2GEMV
    private let activation: Mistral5NanoClampedReLU2Kernel
    private var weightCache: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch2GEMV(context: resolved)
        self.activation = try Mistral5NanoClampedReLU2Kernel(context: resolved)
    }

    public func forward(
        inputA: [Float], inputB: [Float],
        weights: Mistral5NanoClampedFFNWeights
    ) throws -> (a: [Float], b: [Float]) {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let intermediate = weights.localIntermediateSize
        guard inputA.count == hidden, inputB.count == hidden, intermediate > 0
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid batch-2 FFN shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot create batch-2 FFN command")
        }
        let inputABuffer = try gemv.makeFloatBuffer(inputA)
        let inputBBuffer = try gemv.makeFloatBuffer(inputB)
        guard let intermediateA = context.device.makeBuffer(
                length: intermediate * 4, options: .storageModeShared),
            let intermediateB = context.device.makeBuffer(
                length: intermediate * 4, options: .storageModeShared),
            let activatedA = context.device.makeBuffer(
                length: intermediate * 4, options: .storageModeShared),
            let activatedB = context.device.makeBuffer(
                length: intermediate * 4, options: .storageModeShared),
            let outputA = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared),
            let outputB = context.device.makeBuffer(
                length: hidden * 4, options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate batch-2 FFN buffers")
        }
        let w1 = try weightBuffer("w1", data: weights.w1)
        let w2 = try weightBuffer("w2", data: weights.w2)
        try gemv.encodeGEMV(
            weights: w1, inputA: inputABuffer, inputB: inputBBuffer,
            outputA: intermediateA, outputB: intermediateB,
            rows: intermediate, columns: hidden, command: command)
        try activation.encode(
            input: intermediateA, output: activatedA,
            count: intermediate, command: command)
        try activation.encode(
            input: intermediateB, output: activatedB,
            count: intermediate, command: command)
        try gemv.encodeGEMV(
            weights: w2, inputA: activatedA, inputB: activatedB,
            outputA: outputA, outputB: outputB,
            rows: hidden, columns: intermediate, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-2 FFN command failed")
        let pointerA = outputA.contents().bindMemory(to: Float.self, capacity: hidden)
        let pointerB = outputB.contents().bindMemory(to: Float.self, capacity: hidden)
        return (
            Array(UnsafeBufferPointer(start: pointerA, count: hidden)),
            Array(UnsafeBufferPointer(start: pointerB, count: hidden))
        )
    }

    private func weightBuffer(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache[key] { return cached }
        let buffer = try gemv.makeWeightBuffer(data)
        weightCache[key] = buffer
        return buffer
    }
}
