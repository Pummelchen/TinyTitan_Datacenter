import Foundation
import Metal
import MetalBackend
import Package

/// `relu(16 * tanh(x / 16))^2` on F32 values, matching the source activation
/// without adding a BF16 rounding point unless a caller explicitly chooses one.
public final class Mistral5NanoClampedReLU2Kernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let device = resolved.device
        let queue = resolved.commandQueue
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "clamped_relu2_16") else {
            throw Mistral5NanoMetalError.missingFunction("clamped_relu2_16")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func apply(_ input: [Float]) throws -> [Float] {
        guard !input.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("activation input is empty")
        }
        let inputBuffer = makeBuffer(input)
        guard let outputBuffer = device.makeBuffer(
            length: input.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = queue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate activation buffers")
        }
        try encode(
            input: inputBuffer, output: outputBuffer,
            count: input.count, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "activation command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: input.count)
        return Array(UnsafeBufferPointer(start: pointer, count: input.count))
    }

    public func encode(
        input: MTLBuffer, output: MTLBuffer, count: Int,
        command: MTLCommandBuffer
    ) throws {
        guard count > 0,
            input.length >= count * MemoryLayout<Float>.stride,
            output.length >= count * MemoryLayout<Float>.stride,
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid activation encode inputs")
        }
        var countValue = UInt32(count)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.setBytes(&countValue, length: 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void clamped_relu2_16(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            const float value = x[index];
            const float clamped = 16.0f * tanh(value * (1.0f / 16.0f));
            if (isnan(clamped)) {
                y[index] = clamped;
                return;
            }
            const float relu = max(0.0f, clamped);
            y[index] = relu * relu;
        }
        """
}

public struct Mistral5NanoClampedFFNWeights: Sendable {
    public let w1: Data
    public let w2: Data
    public let localIntermediateSize: Int

    public init(w1: Data, w2: Data, localIntermediateSize: Int) {
        self.w1 = w1
        self.w2 = w2
        self.localIntermediateSize = localIntermediateSize
    }
}

/// Clamped squared-ReLU FFN on one rank's channel-sliced weights.
///
/// Shared experts use 1024 local intermediate channels; dense FFNs use 3072.
/// The returned hidden vector is a per-rank partial and must be summed across
/// the four ranks.
public final class Mistral5NanoClampedFFN {
    private let linear: Mistral5NanoBF16LinearKernel
    private let activation: Mistral5NanoClampedReLU2Kernel

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.activation = try Mistral5NanoClampedReLU2Kernel(context: resolved)
    }

    public func forward(
        input: [Float], weights: Mistral5NanoClampedFFNWeights
    ) throws -> [Float] {
        let command = try linear.makeCommandBuffer()
        let outputBuffer = try encodeForward(
            input: input, weights: weights, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "clamped FFN command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: Mistral5NanoModelGeometry.hiddenSize)
        return Array(UnsafeBufferPointer(
            start: pointer, count: Mistral5NanoModelGeometry.hiddenSize))
    }

    public func encodeForward(
        input: [Float], weights: Mistral5NanoClampedFFNWeights,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard input.count == hidden, weights.localIntermediateSize > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid clamped FFN input shape")
        }
        let inputBuffer = try linear.scratchFloatBuffer(
            "ffn.input", values: input)
        let intermediateBuffer = try linear.scratchSharedBuffer(
            "ffn.intermediate",
            length: weights.localIntermediateSize * MemoryLayout<Float>.stride)
        let activatedBuffer = try linear.scratchSharedBuffer(
            "ffn.activated",
            length: weights.localIntermediateSize * MemoryLayout<Float>.stride)
        let outputBuffer = try linear.scratchSharedBuffer(
            "ffn.output", length: hidden * MemoryLayout<Float>.stride)
        try linear.encodeGEMV(
            weights: weights.w1, inputBuffer: inputBuffer,
            outputBuffer: intermediateBuffer,
            rows: weights.localIntermediateSize, columns: hidden,
            command: command)
        try activation.encode(
            input: intermediateBuffer, output: activatedBuffer,
            count: weights.localIntermediateSize, command: command)
        try linear.encodeGEMV(
            weights: weights.w2, inputBuffer: activatedBuffer,
            outputBuffer: outputBuffer,
            rows: hidden, columns: weights.localIntermediateSize,
            command: command)
        return outputBuffer
    }
}
