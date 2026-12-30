import Foundation
import Metal
import MetalBackend

/// Prototype two-input BF16 GEMV for the batch-2 path. Each weight row is read
/// once and dotted with both request vectors.
public final class Mistral5NanoBatch2GEMV {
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
        guard let function = library.makeFunction(name: "gemv_bf16_batch2") else {
            throw Mistral5NanoMetalError.missingFunction("gemv_bf16_batch2")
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
                "cannot allocate batch-2 float buffer")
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
                "cannot allocate batch-2 weight buffer")
        }
        return buffer
    }

    public func encodeGEMV(
        weights: MTLBuffer, inputA: MTLBuffer, inputB: MTLBuffer,
        outputA: MTLBuffer, outputB: MTLBuffer,
        rows: Int, columns: Int, command: MTLCommandBuffer
    ) throws {
        guard rows > 0, columns > 0,
            weights.length >= rows * columns * MemoryLayout<UInt16>.stride,
            inputA.length >= columns * MemoryLayout<Float>.stride,
            inputB.length >= columns * MemoryLayout<Float>.stride,
            outputA.length >= rows * MemoryLayout<Float>.stride,
            outputB.length >= rows * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid batch-2 GEMV shape")
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch-2 GEMV encoder")
        }
        var rowCount = UInt32(rows)
        var columnCount = UInt32(columns)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(inputA, offset: 0, index: 1)
        encoder.setBuffer(inputB, offset: 0, index: 2)
        encoder.setBuffer(outputA, offset: 0, index: 3)
        encoder.setBuffer(outputB, offset: 0, index: 4)
        encoder.setBytes(&rowCount, length: 4, index: 5)
        encoder.setBytes(&columnCount, length: 4, index: 6)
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

        kernel void gemv_bf16_batch2(
            device const ushort* W [[buffer(0)]],
            device const float* x0 [[buffer(1)]],
            device const float* x1 [[buffer(2)]],
            device float* y0 [[buffer(3)]],
            device float* y1 [[buffer(4)]],
            constant uint& M [[buffer(5)]],
            constant uint& K [[buffer(6)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            const bool vec_ok = ((K & 3u) == 0u)
                && ((ulong(W) & 7ul) == 0ul)
                && ((ulong(x0) & 15ul) == 0ul)
                && ((ulong(x1) & 15ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float a = 0.0f, b = 0.0f;
                    for (uint k = simd_lane; k < K; k += 32u) {
                        const float wv = bf16_to_float(wRow[k]);
                        a = fma(wv, x0[k], a);
                        b = fma(wv, x1[k], b);
                    }
                    a = simd_sum(a);
                    b = simd_sum(b);
                    if (simd_lane == 0u) { y0[row] = a; y1[row] = b; }
                }
                return;
            }
            const ulong stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + stride;
                device const ushort* w2 = w1 + stride;
                device const ushort* w3 = w2 + stride;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
                uint k = simd_lane * 4u;
                const uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    const float4 xa0 = *(device const float4*)(x0 + k);
                    const float4 xb0 = *(device const float4*)(x1 + k);
                    const float4 xa1 = *(device const float4*)(x0 + k + 128u);
                    const float4 xb1 = *(device const float4*)(x1 + k + 128u);
                    float4 wv0 = bf16x4ToFloat4(w0 + k);
                    a0 += dot(wv0, xa0); b0 += dot(wv0, xb0);
                    wv0 = bf16x4ToFloat4(w1 + k);
                    a1 += dot(wv0, xa0); b1 += dot(wv0, xb0);
                    wv0 = bf16x4ToFloat4(w2 + k);
                    a2 += dot(wv0, xa0); b2 += dot(wv0, xb0);
                    wv0 = bf16x4ToFloat4(w3 + k);
                    a3 += dot(wv0, xa0); b3 += dot(wv0, xb0);
                    wv0 = bf16x4ToFloat4(w0 + k + 128u);
                    a0 += dot(wv0, xa1); b0 += dot(wv0, xb1);
                    wv0 = bf16x4ToFloat4(w1 + k + 128u);
                    a1 += dot(wv0, xa1); b1 += dot(wv0, xb1);
                    wv0 = bf16x4ToFloat4(w2 + k + 128u);
                    a2 += dot(wv0, xa1); b2 += dot(wv0, xb1);
                    wv0 = bf16x4ToFloat4(w3 + k + 128u);
                    a3 += dot(wv0, xa1); b3 += dot(wv0, xb1);
                }
                for (; k < K; k += 128u) {
                    const float4 xa = *(device const float4*)(x0 + k);
                    const float4 xb = *(device const float4*)(x1 + k);
                    float4 wv = bf16x4ToFloat4(w0 + k);
                    a0 += dot(wv, xa); b0 += dot(wv, xb);
                    wv = bf16x4ToFloat4(w1 + k);
                    a1 += dot(wv, xa); b1 += dot(wv, xb);
                    wv = bf16x4ToFloat4(w2 + k);
                    a2 += dot(wv, xa); b2 += dot(wv, xb);
                    wv = bf16x4ToFloat4(w3 + k);
                    a3 += dot(wv, xa); b3 += dot(wv, xb);
                }
                a0 = simd_sum(a0); a1 = simd_sum(a1);
                a2 = simd_sum(a2); a3 = simd_sum(a3);
                b0 = simd_sum(b0); b1 = simd_sum(b1);
                b2 = simd_sum(b2); b3 = simd_sum(b3);
                if (simd_lane == 0u) {
                    y0[row0] = a0; y0[row0 + 1u] = a1;
                    y0[row0 + 2u] = a2; y0[row0 + 3u] = a3;
                    y1[row0] = b0; y1[row0 + 1u] = b1;
                    y1[row0 + 2u] = b2; y1[row0 + 3u] = b3;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * stride;
                    float a = 0.0f, b = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xa = *(device const float4*)(x0 + k);
                        const float4 xb = *(device const float4*)(x1 + k);
                        const float4 wv = bf16x4ToFloat4(wRow + k);
                        a += dot(wv, xa); b += dot(wv, xb);
                    }
                    a = simd_sum(a); b = simd_sum(b);
                    if (simd_lane == 0u) { y0[row] = a; y1[row] = b; }
                }
            }
        }
        """
}
