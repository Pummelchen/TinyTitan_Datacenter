import Foundation
import Metal
import MetalBackend

/// Generic LayerNorm over F32 values with BF16 weight/bias and BF16-rounded
/// output, matching the indexer's normalized projections.
public final class Mistral5NanoLayerNormKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private var outputScratch: [Int: MTLBuffer] = [:]
    private var weightScratch: [String: MTLBuffer] = [:]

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
        guard let function = library.makeFunction(name: "layernorm_generic") else {
            throw Mistral5NanoMetalError.missingFunction("layernorm_generic")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func norm(
        input: [Float], weightBF16: Data, biasBF16: Data, eps: Float
    ) throws -> [Float] {
        let dimension = input.count
        guard dimension > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("LayerNorm input is empty")
        }
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate LayerNorm command")
        }
        let outputBuffer = try encodeNorm(
            inputBuffer: makeBuffer(input), dimension: dimension,
            weightBF16: weightBF16, biasBF16: biasBF16, eps: eps,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "LayerNorm command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: dimension)
        return Array(UnsafeBufferPointer(start: pointer, count: dimension))
    }

    public func encodeNorm(
        inputBuffer: MTLBuffer, dimension: Int,
        weightBF16: Data, biasBF16: Data, eps: Float,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        guard dimension > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("LayerNorm input is empty")
        }
        guard weightBF16.count == dimension * 2,
            biasBF16.count == dimension * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "LayerNorm weight/bias must have \(dimension) BF16 values")
        }
        let weightBuffer = cachedWeightBuffer(weightBF16)
        let biasBuffer = cachedWeightBuffer(biasBF16)
        guard inputBuffer.length >= dimension * MemoryLayout<Float>.stride else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "LayerNorm input buffer is too small")
        }
        let outputBuffer: MTLBuffer
        if let cached = outputScratch[dimension] {
            outputBuffer = cached
        } else {
            guard let allocated = device.makeBuffer(
                length: dimension * 4, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate LayerNorm output")
            }
            outputScratch[dimension] = allocated
            outputBuffer = allocated
        }
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate LayerNorm buffers")
        }
        var dimensionValue = UInt32(dimension)
        var epsValue = eps
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(inputBuffer, offset: 0, index: 0)
        encoder.setBuffer(weightBuffer, offset: 0, index: 1)
        encoder.setBuffer(biasBuffer, offset: 0, index: 2)
        encoder.setBuffer(outputBuffer, offset: 0, index: 3)
        encoder.setBytes(&dimensionValue, length: 4, index: 4)
        encoder.setBytes(&epsValue, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        return outputBuffer
    }

    private func cachedWeightBuffer(_ data: Data) -> MTLBuffer {
        let key = "\(data.count)-\(data.withUnsafeBytes { $0.baseAddress.map { Int(bitPattern: $0) } ?? 0 })"
        if let cached = weightScratch[key] { return cached }
        let buffer = makeBuffer(data)
        weightScratch[key] = buffer
        return buffer
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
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

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline ushort bf16_round(float value) {
            uint bits = as_type<uint>(value);
            uint lsb = (bits >> 16) & 1u;
            return ushort((bits + 0x7FFFu + lsb) >> 16);
        }

        kernel void layernorm_generic(
            device const float* x [[buffer(0)]],
            device const ushort* weight [[buffer(1)]],
            device const ushort* bias [[buffer(2)]],
            device float* y [[buffer(3)]],
            constant uint& n [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint lane [[thread_index_in_threadgroup]])
        {
            float sum = 0.0f;
            for (uint i = lane; i < n; i += 32u) {
                sum += x[i];
            }
            sum = simd_sum(sum);
            float mean = sum / float(n);
            float variance = 0.0f;
            for (uint i = lane; i < n; i += 32u) {
                float delta = x[i] - mean;
                variance = fma(delta, delta, variance);
            }
            variance = simd_sum(variance);
            float inverse = rsqrt(variance / float(n) + eps);
            for (uint i = lane; i < n; i += 32u) {
                float value = (x[i] - mean) * inverse * bf16_value(weight[i])
                    + bf16_value(bias[i]);
                y[i] = bf16_value(bf16_round(value));
            }
        }
        """
}
