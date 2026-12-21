import Foundation
import Metal
import MetalBackend

/// Rounds F32 values to BF16 and widens them back to F32.
public final class Mistral5NanoBF16RoundKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let pipeline: MTLComputePipelineState
    private let packPipeline: MTLComputePipelineState
    private let scalePipeline: MTLComputePipelineState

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
        guard let function = library.makeFunction(name: "bf16_round_values") else {
            throw Mistral5NanoMetalError.missingFunction("bf16_round_values")
        }
        guard let packFunction = library.makeFunction(name: "bf16_pack_values") else {
            throw Mistral5NanoMetalError.missingFunction("bf16_pack_values")
        }
        guard let scaleFunction = library.makeFunction(name: "f32_scale_values") else {
            throw Mistral5NanoMetalError.missingFunction("f32_scale_values")
        }
        self.device = device
        self.queue = queue
        self.pipeline = try device.makeComputePipelineState(function: function)
        self.packPipeline = try device.makeComputePipelineState(function: packFunction)
        self.scalePipeline = try device.makeComputePipelineState(function: scaleFunction)
    }

    public func roundValues(_ input: [Float]) throws -> [Float] {
        guard !input.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("BF16 round input is empty")
        }
        let inputBuffer = makeBuffer(input)
        guard let outputBuffer = device.makeBuffer(
            length: input.count * MemoryLayout<Float>.stride,
            options: .storageModeShared),
            let command = queue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 round buffers")
        }
        try encode(
            input: inputBuffer, output: outputBuffer,
            count: input.count, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "BF16 round command failed")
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
                "invalid BF16 round inputs")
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

    public func encodePack(
        input: MTLBuffer, output: MTLBuffer, outputOffset: Int,
        count: Int, command: MTLCommandBuffer
    ) throws {
        guard count > 0,
            input.length >= count * MemoryLayout<Float>.stride,
            outputOffset >= 0,
            outputOffset + count * MemoryLayout<UInt16>.stride
                <= output.length,
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid BF16 pack inputs")
        }
        var countValue = UInt32(count)
        encoder.setComputePipelineState(packPipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: outputOffset, index: 1)
        encoder.setBytes(&countValue, length: 4, index: 2)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }

    public func encodeScale(
        input: MTLBuffer, output: MTLBuffer, scale: Float,
        count: Int, command: MTLCommandBuffer
    ) throws {
        guard count > 0,
            input.length >= count * MemoryLayout<Float>.stride,
            output.length >= count * MemoryLayout<Float>.stride,
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid F32 scale inputs")
        }
        var countValue = UInt32(count)
        var scaleValue = scale
        encoder.setComputePipelineState(scalePipeline)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(output, offset: 0, index: 1)
        encoder.setBytes(&scaleValue, length: 4, index: 2)
        encoder.setBytes(&countValue, length: 4, index: 3)
        encoder.dispatchThreadgroups(
            MTLSize(width: (count + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count,
                options: .storageModeShared)!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void bf16_round_values(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            const uint bits = as_type<uint>(x[index]);
            const uint rounding = ((bits >> 16) & 1u) + 0x7fffu;
            const uint rounded = (bits + rounding) & 0xffff0000u;
            y[index] = as_type<float>(rounded);
        }

        kernel void bf16_pack_values(
            device const float* x [[buffer(0)]],
            device ushort* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            const uint bits = as_type<uint>(x[index]);
            const uint rounding = ((bits >> 16) & 1u) + 0x7fffu;
            y[index] = ushort((bits + rounding) >> 16);
        }

        kernel void f32_scale_values(
            device const float* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant float& scale [[buffer(2)]],
            constant uint& n [[buffer(3)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            y[index] = x[index] * scale;
        }
        """
}

/// Widens BF16 values stored as ushorts back to F32.
public final class Mistral5NanoBF16WidenKernel {
    private let device: MTLDevice
    private let pipeline: MTLComputePipelineState

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let device = resolved.device
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "bf16_widen_values") else {
            throw Mistral5NanoMetalError.missingFunction("bf16_widen_values")
        }
        self.device = device
        self.pipeline = try device.makeComputePipelineState(function: function)
    }

    public func encode(
        input: MTLBuffer, output: MTLBuffer, count: Int,
        command: MTLCommandBuffer
    ) throws {
        guard count > 0,
            input.length >= count * MemoryLayout<UInt16>.stride,
            output.length >= count * MemoryLayout<Float>.stride,
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid BF16 widen inputs")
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

    public func encodeAllocated(
        input: MTLBuffer, count: Int, command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        guard count > 0,
            let output = device.makeBuffer(
                length: count * MemoryLayout<Float>.stride,
                options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate BF16 widen output")
        }
        try encode(
            input: input, output: output, count: count, command: command)
        return output
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        kernel void bf16_widen_values(
            device const ushort* x [[buffer(0)]],
            device float* y [[buffer(1)]],
            constant uint& n [[buffer(2)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= n) return;
            y[index] = as_type<float>(uint(x[index]) << 16);
        }
        """
}
