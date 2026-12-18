import Foundation
import Metal
import MetalBackend

/// Generic F32 RMSNorm with BF16 weights.
public final class Mistral5NanoRMSNormKernel {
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
        guard let function = library.makeFunction(name: "rmsnorm_generic") else {
            throw Mistral5NanoMetalError.missingFunction("rmsnorm_generic")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func norm(
        input: [Float], weightBF16: Data, eps: Float
    ) throws -> [Float] {
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate RMSNorm command")
        }
        let outputBuffer = try encodeNorm(
            input: input, weightBF16: weightBF16, eps: eps,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "RMSNorm command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: input.count)
        return Array(UnsafeBufferPointer(start: pointer, count: input.count))
    }

    public func encodeNorm(
        input: [Float], weightBF16: Data, eps: Float,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        let dimension = input.count
        guard dimension > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("RMSNorm input is empty")
        }
        guard weightBF16.count == dimension * MemoryLayout<UInt16>.stride else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "RMSNorm weight buffer has \(weightBF16.count) bytes, expected \(dimension * 2)")
        }
        let inputBuffer = makeBuffer(input)
        let weightBuffer = makeBuffer(weightBF16)
        guard let outputBuffer = device.makeBuffer(
            length: dimension * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate RMSNorm buffers")
        }
        var dimensionValue = UInt32(dimension)
        var epsValue = eps
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(inputBuffer, offset: 0, index: 0)
        encoder.setBuffer(weightBuffer, offset: 0, index: 1)
        encoder.setBuffer(outputBuffer, offset: 0, index: 2)
        encoder.setBytes(&dimensionValue, length: 4, index: 3)
        encoder.setBytes(&epsValue, length: 4, index: 4)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        return outputBuffer
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        kernel void rmsnorm_generic(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device float* y [[buffer(2)]],
            constant uint& n [[buffer(3)]],
            constant float& eps [[buffer(4)]],
            uint lane [[thread_index_in_threadgroup]])
        {
            float sum = 0.0f;
            for (uint i = lane; i < n; i += 32u) {
                float value = x[i];
                sum = fma(value, value, sum);
            }
            sum = simd_sum(sum);
            float inverse = rsqrt(sum / float(n) + eps);
            for (uint i = lane; i < n; i += 32u) {
                y[i] = x[i] * inverse * bf16_value(weight[i]);
            }
        }
        """
}
