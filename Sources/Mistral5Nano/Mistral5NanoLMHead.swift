import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoLMHeadWeights: Sendable {
    public let weightBF16: Data
    public let localStart: Int
    public let localRows: Int

    public init(weightBF16: Data, localStart: Int, localRows: Int) {
        self.weightBF16 = weightBF16
        self.localStart = localStart
        self.localRows = localRows
    }
}

/// Local vocabulary-slice logits. A full vocabulary requires gathering the
/// local slices from all ranks.
public final class Mistral5NanoLMHead {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let batch4GEMV: Mistral5NanoBatch4GEMV
    private let batch8GEMV: Mistral5NanoBatch8GEMV
    private var batch4Weights: [String: MTLBuffer] = [:]
    private var batch8Weights: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.batch4GEMV = try Mistral5NanoBatch4GEMV(context: resolved)
        self.batch8GEMV = try Mistral5NanoBatch8GEMV(context: resolved)
    }

    public func localLogits(
        hidden: [Float], weights: Mistral5NanoLMHeadWeights
    ) throws -> [Float] {
        guard hidden.count == Mistral5NanoModelGeometry.hiddenSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "LM head hidden input must have 3072 elements")
        }
        return try linear.gemv(
            weights: weights.weightBF16, input: hidden,
            rows: weights.localRows, columns: Mistral5NanoModelGeometry.hiddenSize)
    }

    public func localLogitsBatch4(
        hidden: [[Float]], weights: Mistral5NanoLMHeadWeights
    ) throws -> [[Float]] {
        guard hidden.count == 4,
            hidden.allSatisfy({ $0.count == Mistral5NanoModelGeometry.hiddenSize })
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch4 LM head hidden input shape mismatch")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch4 LM head command")
        }
        let key = "\(weights.localStart):\(weights.localRows)"
        let weightBuffer: MTLBuffer
        if let cached = batch4Weights[key] {
            weightBuffer = cached
        } else {
            weightBuffer = try batch4GEMV.makeWeightBuffer(weights.weightBF16)
            batch4Weights[key] = weightBuffer
        }
        let inputs = try hidden.map { try batch4GEMV.makeFloatBuffer($0) }
        var outputs: [MTLBuffer] = []
        for _ in 0..<4 {
            guard let buffer = context.device.makeBuffer(
                length: weights.localRows * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batch4 LM head output")
            }
            outputs.append(buffer)
        }
        try batch4GEMV.encodeGEMV(
            weights: weightBuffer,
            inputA: inputs[0], inputB: inputs[1],
            inputC: inputs[2], inputD: inputs[3],
            outputA: outputs[0], outputB: outputs[1],
            outputC: outputs[2], outputD: outputs[3],
            rows: weights.localRows,
            columns: Mistral5NanoModelGeometry.hiddenSize, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch4 LM head failed")
        return outputs.map { buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: weights.localRows)
            return Array(UnsafeBufferPointer(start: pointer, count: weights.localRows))
        }
    }

    public func localLogitsBatch8(
        hidden: [[Float]], weights: Mistral5NanoLMHeadWeights
    ) throws -> [[Float]] {
        guard hidden.count == 8,
            hidden.allSatisfy({ $0.count == Mistral5NanoModelGeometry.hiddenSize })
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 LM head hidden input shape mismatch")
        }
        guard let command = context.commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch8 LM head command")
        }
        let key = "\(weights.localStart):\(weights.localRows)"
        let weightBuffer: MTLBuffer
        if let cached = batch8Weights[key] {
            weightBuffer = cached
        } else {
            weightBuffer = try batch8GEMV.makeWeightBuffer(weights.weightBF16)
            batch8Weights[key] = weightBuffer
        }
        let inputs = try hidden.map { try batch8GEMV.makeFloatBuffer($0) }
        var outputs: [MTLBuffer] = []
        for _ in 0..<8 {
            guard let buffer = context.device.makeBuffer(
                length: weights.localRows * MemoryLayout<Float>.stride,
                options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate batch8 LM head output")
            }
            outputs.append(buffer)
        }
        try batch8GEMV.encodeGEMV(
            weights: weightBuffer, inputs: inputs, outputs: outputs,
            rows: weights.localRows,
            columns: Mistral5NanoModelGeometry.hiddenSize, command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context, failure: "batch8 LM head failed")
        return outputs.map { buffer in
            let pointer = buffer.contents().bindMemory(
                to: Float.self, capacity: weights.localRows)
            return Array(UnsafeBufferPointer(start: pointer, count: weights.localRows))
        }
    }

    public func makeCommandBuffer() throws -> MTLCommandBuffer {
        try linear.makeCommandBuffer()
    }

    public func encodeLocalLogits(
        hiddenBuffer: MTLBuffer, weights: Mistral5NanoLMHeadWeights,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        guard weights.localRows > 0,
            hiddenBuffer.length
                >= Mistral5NanoModelGeometry.hiddenSize
                    * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid LM head encode inputs")
        }
        let output = try linear.makeSharedBuffer(
            length: weights.localRows * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.weightBF16, inputBuffer: hiddenBuffer,
            outputBuffer: output, rows: weights.localRows,
            columns: Mistral5NanoModelGeometry.hiddenSize,
            command: command)
        return output
    }
}
