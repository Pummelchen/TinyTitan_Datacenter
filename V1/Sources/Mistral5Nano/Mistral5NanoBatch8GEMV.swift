import Foundation
import Metal
import MetalBackend

/// Eight-input BF16 GEMV. Each weight row is read once and dotted with eight
/// input vectors.
public final class Mistral5NanoBatch8GEMV {
    private let context: MetalContext
    private let pipeline: MTLComputePipelineState

    public init(context: MetalContext? = nil) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        let library: MTLLibrary
        do {
            library = try resolved.device.makeLibrary(
                source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        guard let function = library.makeFunction(name: "gemv_bf16_batch8") else {
            throw Mistral5NanoMetalError.missingFunction("gemv_bf16_batch8")
        }
        self.pipeline = try resolved.device.makeComputePipelineState(
            function: function)
    }

    public func makeFloatBuffer(_ values: [Float]) throws -> MTLBuffer {
        guard let buffer = context.device.makeBuffer(
            bytes: values, length: values.count * MemoryLayout<Float>.stride,
            options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-8 float buffer")
        }
        return buffer
    }

    public func makeWeightBuffer(_ weights: Data) throws -> MTLBuffer {
        guard let buffer = weights.withUnsafeBytes({ raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count,
                options: .storageModeShared)
        }) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate batch-8 weight buffer")
        }
        return buffer
    }

    public func encodeGEMV(
        weights: MTLBuffer, inputs: [MTLBuffer], outputs: [MTLBuffer],
        rows: Int, columns: Int, command: MTLCommandBuffer
    ) throws {
        guard rows > 0, columns > 0, inputs.count == 8, outputs.count == 8,
            weights.length >= rows * columns * MemoryLayout<UInt16>.stride,
            inputs.allSatisfy({
                $0.length >= columns * MemoryLayout<Float>.stride
            }),
            outputs.allSatisfy({
                $0.length >= rows * MemoryLayout<Float>.stride
            })
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid batch-8 GEMV shape")
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch-8 GEMV encoder")
        }
        var rowCount = UInt32(rows)
        var columnCount = UInt32(columns)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        for index in 0..<8 {
            encoder.setBuffer(inputs[index], offset: 0, index: 1 + index)
            encoder.setBuffer(outputs[index], offset: 0, index: 9 + index)
        }
        encoder.setBytes(&rowCount, length: 4, index: 17)
        encoder.setBytes(&columnCount, length: 4, index: 18)
        let groups = (rows + 15) / 16
        encoder.dispatchThreadgroups(
            MTLSize(width: groups, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        encoder.endEncoding()
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_to_float(ushort v) {
            return as_type<float>(uint(v) << 16);
        }

        inline float4 bf16x4ToFloat4(device const ushort* p) {
            uint2 w = *(device const uint2*)p;
            return float4(
                as_type<float>(w.x << 16),
                as_type<float>(w.x & 0xFFFF0000u),
                as_type<float>(w.y << 16),
                as_type<float>(w.y & 0xFFFF0000u)
            );
        }

        kernel void gemv_bf16_batch8(
            device const ushort* W [[buffer(0)]],
            device const float* x0 [[buffer(1)]],
            device const float* x1 [[buffer(2)]],
            device const float* x2 [[buffer(3)]],
            device const float* x3 [[buffer(4)]],
            device const float* x4 [[buffer(5)]],
            device const float* x5 [[buffer(6)]],
            device const float* x6 [[buffer(7)]],
            device const float* x7 [[buffer(8)]],
            device float* y0 [[buffer(9)]],
            device float* y1 [[buffer(10)]],
            device float* y2 [[buffer(11)]],
            device float* y3 [[buffer(12)]],
            device float* y4 [[buffer(13)]],
            device float* y5 [[buffer(14)]],
            device float* y6 [[buffer(15)]],
            device float* y7 [[buffer(16)]],
            constant uint& M [[buffer(17)]],
            constant uint& K [[buffer(18)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            device const float* xs[8] = {x0, x1, x2, x3, x4, x5, x6, x7};
            device float* ys[8] = {y0, y1, y2, y3, y4, y5, y6, y7};
            const bool vec_ok = ((K & 3u) == 0u) && ((ulong(W) & 7ul) == 0ul)
                && ((ulong(x0) & 15ul) == 0ul) && ((ulong(x1) & 15ul) == 0ul)
                && ((ulong(x2) & 15ul) == 0ul) && ((ulong(x3) & 15ul) == 0ul)
                && ((ulong(x4) & 15ul) == 0ul) && ((ulong(x5) & 15ul) == 0ul)
                && ((ulong(x6) & 15ul) == 0ul) && ((ulong(x7) & 15ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float a[8] = {0.f,0.f,0.f,0.f,0.f,0.f,0.f,0.f};
                    for (uint k = simd_lane; k < K; k += 32u) {
                        const float wv = bf16_to_float(wRow[k]);
                        for (uint t = 0u; t < 8u; ++t)
                            a[t] = fma(wv, xs[t][k], a[t]);
                    }
                    for (uint t = 0u; t < 8u; ++t) {
                        a[t] = simd_sum(a[t]);
                        if (simd_lane == 0u) ys[t][row] = a[t];
                    }
                }
                return;
            }
            const ulong stride = ulong(K);
            float acc[4][8];
            for (uint r = 0u; r < 4u; ++r)
                for (uint t = 0u; t < 8u; ++t) acc[r][t] = 0.f;
            for (uint k = simd_lane * 4u; k < K; k += 128u) {
                float4 xv[8];
                for (uint t = 0u; t < 8u; ++t)
                    xv[t] = *(device const float4*)(xs[t] + k);
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    device const ushort* wRow = W + ulong(row0 + r) * stride;
                    const float4 wv = bf16x4ToFloat4(wRow + k);
                    for (uint t = 0u; t < 8u; ++t)
                        acc[r][t] += dot(wv, xv[t]);
                }
            }
            for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                for (uint t = 0u; t < 8u; ++t) {
                    const float v = simd_sum(acc[r][t]);
                    if (simd_lane == 0u) ys[t][row0 + r] = v;
                }
            }
        }
        """
}
