import Foundation
import Metal
import MetalBackend

/// Four-input BF16 GEMV. Each weight row is read once and dotted with four
/// request vectors.
public final class Mistral5NanoBatch4GEMV {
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
        guard let function = library.makeFunction(name: "gemv_bf16_batch4") else {
            throw Mistral5NanoMetalError.missingFunction("gemv_bf16_batch4")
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
                "cannot allocate batch-4 float buffer")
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
                "cannot allocate batch-4 weight buffer")
        }
        return buffer
    }

    public func encodeGEMV(
        weights: MTLBuffer,
        inputA: MTLBuffer, inputB: MTLBuffer,
        inputC: MTLBuffer, inputD: MTLBuffer,
        outputA: MTLBuffer, outputB: MTLBuffer,
        outputC: MTLBuffer, outputD: MTLBuffer,
        rows: Int, columns: Int, command: MTLCommandBuffer
    ) throws {
        guard rows > 0, columns > 0,
            weights.length >= rows * columns * MemoryLayout<UInt16>.stride,
            inputA.length >= columns * MemoryLayout<Float>.stride,
            inputB.length >= columns * MemoryLayout<Float>.stride,
            inputC.length >= columns * MemoryLayout<Float>.stride,
            inputD.length >= columns * MemoryLayout<Float>.stride,
            outputA.length >= rows * MemoryLayout<Float>.stride,
            outputB.length >= rows * MemoryLayout<Float>.stride,
            outputC.length >= rows * MemoryLayout<Float>.stride,
            outputD.length >= rows * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid batch-4 GEMV shape")
        }
        guard let encoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create batch-4 GEMV encoder")
        }
        var rowCount = UInt32(rows)
        var columnCount = UInt32(columns)
        encoder.setComputePipelineState(pipeline)
        encoder.setBuffer(weights, offset: 0, index: 0)
        encoder.setBuffer(inputA, offset: 0, index: 1)
        encoder.setBuffer(inputB, offset: 0, index: 2)
        encoder.setBuffer(inputC, offset: 0, index: 3)
        encoder.setBuffer(inputD, offset: 0, index: 4)
        encoder.setBuffer(outputA, offset: 0, index: 5)
        encoder.setBuffer(outputB, offset: 0, index: 6)
        encoder.setBuffer(outputC, offset: 0, index: 7)
        encoder.setBuffer(outputD, offset: 0, index: 8)
        encoder.setBytes(&rowCount, length: 4, index: 9)
        encoder.setBytes(&columnCount, length: 4, index: 10)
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

        kernel void gemv_bf16_batch4(
            device const ushort* W [[buffer(0)]],
            device const float* x0 [[buffer(1)]],
            device const float* x1 [[buffer(2)]],
            device const float* x2 [[buffer(3)]],
            device const float* x3 [[buffer(4)]],
            device float* y0 [[buffer(5)]],
            device float* y1 [[buffer(6)]],
            device float* y2 [[buffer(7)]],
            device float* y3 [[buffer(8)]],
            constant uint& M [[buffer(9)]],
            constant uint& K [[buffer(10)]],
            uint tgid [[threadgroup_position_in_grid]],
            uint simd_id [[simdgroup_index_in_threadgroup]],
            uint simd_lane [[thread_index_in_simdgroup]])
        {
            const uint row0 = tgid * 16u + simd_id * 4u;
            if (row0 >= M) return;
            const bool vec_ok = ((K & 3u) == 0u)
                && ((ulong(W) & 7ul) == 0ul)
                && ((ulong(x0) & 15ul) == 0ul)
                && ((ulong(x1) & 15ul) == 0ul)
                && ((ulong(x2) & 15ul) == 0ul)
                && ((ulong(x3) & 15ul) == 0ul);
            if (!vec_ok) {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = W + ulong(row) * ulong(K);
                    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
                    for (uint k = simd_lane; k < K; k += 32u) {
                        const float wv = bf16_to_float(wRow[k]);
                        a = fma(wv, x0[k], a);
                        b = fma(wv, x1[k], b);
                        c = fma(wv, x2[k], c);
                        d = fma(wv, x3[k], d);
                    }
                    a = simd_sum(a); b = simd_sum(b);
                    c = simd_sum(c); d = simd_sum(d);
                    if (simd_lane == 0u) {
                        y0[row] = a; y1[row] = b; y2[row] = c; y3[row] = d;
                    }
                }
                return;
            }
            const ulong stride = ulong(K);
            device const ushort* w0 = W + ulong(row0) * stride;
            if (row0 + 3u < M) {
                device const ushort* w1 = w0 + stride;
                device const ushort* w2 = w1 + stride;
                device const ushort* w3 = w2 + stride;
                float a00=0.f,a01=0.f,a02=0.f,a03=0.f;
                float a10=0.f,a11=0.f,a12=0.f,a13=0.f;
                float a20=0.f,a21=0.f,a22=0.f,a23=0.f;
                float a30=0.f,a31=0.f,a32=0.f,a33=0.f;
                uint k = simd_lane * 4u;
                const uint k_unroll = K & ~255u;
                for (; k < k_unroll; k += 256u) {
                    const float4 xa0 = *(device const float4*)(x0 + k);
                    const float4 xb0 = *(device const float4*)(x1 + k);
                    const float4 xc0 = *(device const float4*)(x2 + k);
                    const float4 xd0 = *(device const float4*)(x3 + k);
                    const float4 xa1 = *(device const float4*)(x0 + k + 128u);
                    const float4 xb1 = *(device const float4*)(x1 + k + 128u);
                    const float4 xc1 = *(device const float4*)(x2 + k + 128u);
                    const float4 xd1 = *(device const float4*)(x3 + k + 128u);
                    float4 wv = bf16x4ToFloat4(w0 + k);
                    a00 += dot(wv, xa0); a01 += dot(wv, xb0);
                    a02 += dot(wv, xc0); a03 += dot(wv, xd0);
                    wv = bf16x4ToFloat4(w1 + k);
                    a10 += dot(wv, xa0); a11 += dot(wv, xb0);
                    a12 += dot(wv, xc0); a13 += dot(wv, xd0);
                    wv = bf16x4ToFloat4(w2 + k);
                    a20 += dot(wv, xa0); a21 += dot(wv, xb0);
                    a22 += dot(wv, xc0); a23 += dot(wv, xd0);
                    wv = bf16x4ToFloat4(w3 + k);
                    a30 += dot(wv, xa0); a31 += dot(wv, xb0);
                    a32 += dot(wv, xc0); a33 += dot(wv, xd0);
                    wv = bf16x4ToFloat4(w0 + k + 128u);
                    a00 += dot(wv, xa1); a01 += dot(wv, xb1);
                    a02 += dot(wv, xc1); a03 += dot(wv, xd1);
                    wv = bf16x4ToFloat4(w1 + k + 128u);
                    a10 += dot(wv, xa1); a11 += dot(wv, xb1);
                    a12 += dot(wv, xc1); a13 += dot(wv, xd1);
                    wv = bf16x4ToFloat4(w2 + k + 128u);
                    a20 += dot(wv, xa1); a21 += dot(wv, xb1);
                    a22 += dot(wv, xc1); a23 += dot(wv, xd1);
                    wv = bf16x4ToFloat4(w3 + k + 128u);
                    a30 += dot(wv, xa1); a31 += dot(wv, xb1);
                    a32 += dot(wv, xc1); a33 += dot(wv, xd1);
                }
                for (; k < K; k += 128u) {
                    const float4 xa = *(device const float4*)(x0 + k);
                    const float4 xb = *(device const float4*)(x1 + k);
                    const float4 xc = *(device const float4*)(x2 + k);
                    const float4 xd = *(device const float4*)(x3 + k);
                    float4 wv = bf16x4ToFloat4(w0 + k);
                    a00 += dot(wv, xa); a01 += dot(wv, xb);
                    a02 += dot(wv, xc); a03 += dot(wv, xd);
                    wv = bf16x4ToFloat4(w1 + k);
                    a10 += dot(wv, xa); a11 += dot(wv, xb);
                    a12 += dot(wv, xc); a13 += dot(wv, xd);
                    wv = bf16x4ToFloat4(w2 + k);
                    a20 += dot(wv, xa); a21 += dot(wv, xb);
                    a22 += dot(wv, xc); a23 += dot(wv, xd);
                    wv = bf16x4ToFloat4(w3 + k);
                    a30 += dot(wv, xa); a31 += dot(wv, xb);
                    a32 += dot(wv, xc); a33 += dot(wv, xd);
                }
                a00=simd_sum(a00); a01=simd_sum(a01); a02=simd_sum(a02); a03=simd_sum(a03);
                a10=simd_sum(a10); a11=simd_sum(a11); a12=simd_sum(a12); a13=simd_sum(a13);
                a20=simd_sum(a20); a21=simd_sum(a21); a22=simd_sum(a22); a23=simd_sum(a23);
                a30=simd_sum(a30); a31=simd_sum(a31); a32=simd_sum(a32); a33=simd_sum(a33);
                if (simd_lane == 0u) {
                    y0[row0]=a00; y0[row0+1u]=a10; y0[row0+2u]=a20; y0[row0+3u]=a30;
                    y1[row0]=a01; y1[row0+1u]=a11; y1[row0+2u]=a21; y1[row0+3u]=a31;
                    y2[row0]=a02; y2[row0+1u]=a12; y2[row0+2u]=a22; y2[row0+3u]=a32;
                    y3[row0]=a03; y3[row0+1u]=a13; y3[row0+2u]=a23; y3[row0+3u]=a33;
                }
            } else {
                for (uint r = 0u; r < 4u && (row0 + r) < M; ++r) {
                    const uint row = row0 + r;
                    device const ushort* wRow = w0 + ulong(r) * stride;
                    float a = 0.0f, b = 0.0f, c = 0.0f, d = 0.0f;
                    for (uint k = simd_lane * 4u; k < K; k += 128u) {
                        const float4 xa = *(device const float4*)(x0 + k);
                        const float4 xb = *(device const float4*)(x1 + k);
                        const float4 xc = *(device const float4*)(x2 + k);
                        const float4 xd = *(device const float4*)(x3 + k);
                        const float4 wv = bf16x4ToFloat4(wRow + k);
                        a += dot(wv, xa); b += dot(wv, xb);
                        c += dot(wv, xc); d += dot(wv, xd);
                    }
                    a=simd_sum(a); b=simd_sum(b); c=simd_sum(c); d=simd_sum(d);
                    if (simd_lane == 0u) {
                        y0[row]=a; y1[row]=b; y2[row]=c; y3[row]=d;
                    }
                }
            }
        }
        """
}
