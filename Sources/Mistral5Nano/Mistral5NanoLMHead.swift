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
    private let linear: Mistral5NanoBF16LinearKernel

    public init(context: MetalContext? = nil) throws {
        self.linear = try Mistral5NanoBF16LinearKernel(context: context)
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
