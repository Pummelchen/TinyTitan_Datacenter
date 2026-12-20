import Foundation
import Metal
import MetalBackend
import Package

/// Shared-sequence batch-8 clamped FFN for eight token positions.
public final class Mistral5NanoClampedFFNBatch8 {
    private let context: MetalContext
    private let gemv: Mistral5NanoBatch8GEMV
    private let activation: Mistral5NanoClampedReLU2Kernel
    private var weightCache: [String: MTLBuffer] = [:]
    private var inputScratch: [MTLBuffer] = []
    private var intermediateScratch: [MTLBuffer] = []
    private var activatedScratch: [MTLBuffer] = []
    private var outputScratch: [MTLBuffer] = []

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.gemv = try Mistral5NanoBatch8GEMV(context: resolved)
        self.activation = try Mistral5NanoClampedReLU2Kernel(context: resolved)
    }

    private func ensureScratch(intermediate: Int) throws {
        if inputScratch.count == 8 { return }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var inputs: [MTLBuffer] = []
        var intermediateBuffers: [MTLBuffer] = []
        var activated: [MTLBuffer] = []
        var outputs: [MTLBuffer] = []
        for _ in 0..<8 {
            guard let input = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared),
                let mid = context.device.makeBuffer(
                    length: intermediate * 4, options: .storageModeShared),
                let act = context.device.makeBuffer(
                    length: intermediate * 4, options: .storageModeShared),
                let output = context.device.makeBuffer(
                    length: hidden * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate persistent batch-8 FFN scratch")
            }
            inputs.append(input)
            intermediateBuffers.append(mid)
            activated.append(act)
            outputs.append(output)
        }
        inputScratch = inputs
        intermediateScratch = intermediateBuffers
        activatedScratch = activated
        outputScratch = outputs
    }

    private func upload(_ values: [Float], into buffer: MTLBuffer) {
        _ = values.withUnsafeBytes { raw in
            memcpy(buffer.contents(), raw.baseAddress!, values.count * 4)
        }
    }

    public func forward(
        inputs: [[Float]], weights: Mistral5NanoClampedFFNWeights
    ) throws -> [[Float]] {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let intermediate = weights.localIntermediateSize
        guard inputs.count == 8,
            inputs.allSatisfy({ $0.count == hidden }), intermediate > 0
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid batch-8 FFN shape")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot create batch-8 FFN command")
        }
        try ensureScratch(intermediate: intermediate)
        let inputBuffers = inputScratch
        let intermediateBuffers = intermediateScratch
        let activatedBuffers = activatedScratch
        let outputBuffers = outputScratch
        for index in 0..<8 { upload(inputs[index], into: inputBuffers[index]) }
        let w1 = try weightBuffer("w1", data: weights.w1)
        let w2 = try weightBuffer("w2", data: weights.w2)
        try gemv.encodeGEMV(
            weights: w1, inputs: inputBuffers, outputs: intermediateBuffers,
            rows: intermediate, columns: hidden, command: command)
        for index in 0..<8 {
            try activation.encode(
                input: intermediateBuffers[index],
                output: activatedBuffers[index],
                count: intermediate, command: command)
        }
        try gemv.encodeGEMV(
            weights: w2, inputs: activatedBuffers, outputs: outputBuffers,
            rows: hidden, columns: intermediate, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch-8 FFN command failed")
        return outputBuffers.map { buffer in
            let pointer = buffer.contents().bindMemory(to: Float.self, capacity: hidden)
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
