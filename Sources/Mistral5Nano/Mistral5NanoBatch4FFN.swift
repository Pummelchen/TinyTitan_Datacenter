import Foundation
import Metal
import MetalBackend
import Package

/// Shared-sequence batch-4 clamped FFN for four token positions. Both
/// projections read each weight row once across the four inputs.
public final class Mistral5NanoClampedFFNBatch4 {
    private let context: MetalContext
    private let gemv: Mistral5NanoBatch4GEMV
    private let activation: Mistral5NanoClampedReLU2Kernel
    private var weightCache: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch4GEMV(context: resolved)
        self.activation = try Mistral5NanoClampedReLU2Kernel(context: resolved)
    }

    public func forward(
        inputs: [[Float]],
        weights: Mistral5NanoClampedFFNWeights
    ) throws -> [[Float]] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let intermediate = weights.localIntermediateSize
        guard inputs.count == 4,
            inputs.allSatisfy({ $0.count == hidden }), intermediate > 0
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid batch-4 FFN shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot create batch-4 FFN command")
        }
        let inputBuffers = try inputs.map { try gemv.makeFloatBuffer($0) }
        var intermediateBuffers: [MTLBuffer] = []
        var activatedBuffers: [MTLBuffer] = []
        var outputBuffers: [MTLBuffer] = []
        for _ in 0..<4 {
            guard let intermediateBuffer = context.device.makeBuffer(
                    length: intermediate * 4, options: .storageModeShared),
                let activatedBuffer = context.device.makeBuffer(
                    length: intermediate * 4, options: .storageModeShared),
                let outputBuffer = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batch-4 FFN buffers")
            }
            intermediateBuffers.append(intermediateBuffer)
            activatedBuffers.append(activatedBuffer)
            outputBuffers.append(outputBuffer)
        }
        let w1 = try weightBuffer("w1", data: weights.w1)
        let w2 = try weightBuffer("w2", data: weights.w2)
        try gemv.encodeGEMV(
            weights: w1,
            inputA: inputBuffers[0], inputB: inputBuffers[1],
            inputC: inputBuffers[2], inputD: inputBuffers[3],
            outputA: intermediateBuffers[0], outputB: intermediateBuffers[1],
            outputC: intermediateBuffers[2], outputD: intermediateBuffers[3],
            rows: intermediate, columns: hidden, command: command)
        for index in 0..<4 {
            try activation.encode(
                input: intermediateBuffers[index],
                output: activatedBuffers[index],
                count: intermediate, command: command)
        }
        try gemv.encodeGEMV(
            weights: w2,
            inputA: activatedBuffers[0], inputB: activatedBuffers[1],
            inputC: activatedBuffers[2], inputD: activatedBuffers[3],
            outputA: outputBuffers[0], outputB: outputBuffers[1],
            outputC: outputBuffers[2], outputD: outputBuffers[3],
            rows: hidden, columns: intermediate, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-4 FFN command failed")
        return try outputBuffers.map { buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: hidden)
            return Array(UnsafeBufferPointer(start: pointer, count: hidden))
        }
    }

    private func weightBuffer(_ key: String, data: Data) throws -> MTLBuffer {
        if let cached = weightCache[key] { return cached }
        let buffer = try gemv.makeWeightBuffer(data)
        weightCache[key] = buffer
        return buffer
    }
}
