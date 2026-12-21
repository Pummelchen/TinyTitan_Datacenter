// Standalone Metal microbenchmark for the MXFP4 decode decision.
//
// This is intentionally independent of TTDD's production kernels. It compares
// two scalar GEMV paths over the actual 10-expert local slice geometry:
//   w1: 10240 x 768   (10 experts x 1024 local channels x 768 latent)
//   w2:  7680 x 1024  (10 experts x 768 latent x 1024 local channels)
//
// BF16 reads 2 bytes per weight. Native MXFP4 reads one half-byte per weight
// plus one E8M0 scale per 32 weights, and decodes with a 16-entry E2M1 LUT.
//
// Build and run:
//   swiftc -O -framework Metal -framework Foundation \
//     tools/bench_mxfp4_decode.swift -o /tmp/mxfp4-decode-bench
//   /tmp/mxfp4-decode-bench

import Foundation
import Metal

let mxfp4LUT: [Float] = [
    0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
    -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
]

struct RNG {
    var state: UInt64

    mutating func next() -> UInt64 {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return state
    }
}

func bf16Bits(_ value: Float) -> UInt16 {
    UInt16(truncatingIfNeeded: value.bitPattern >> 16)
}

struct MatrixData {
    let n: Int
    let k: Int
    let packed: [UInt8]
    let scales: [UInt8]
    let bf16: [UInt16]
    let x: [Float]
}

func makeMatrix(n: Int, k: Int, seed: UInt64) -> MatrixData {
    precondition(k % 32 == 0)
    var rng = RNG(state: seed)
    var packed = [UInt8](repeating: 0, count: n * k / 2)
    var scales = [UInt8](repeating: 0, count: n * k / 32)
    var bf16 = [UInt16](repeating: 0, count: n * k)
    var x = [Float](repeating: 0, count: k)

    for i in 0..<k {
        x[i] = Float(Int(rng.next() % 1001) - 500) / 500.0
    }
    for row in 0..<n {
        for kb in 0..<(k / 32) {
            // E8M0 exponents 120...127 => 2^-7 ... 1.0.
            let exponent = UInt8(120 + Int(rng.next() % 8))
            scales[row * (k / 32) + kb] = exponent
            let scale = Float(
                sign: .plus,
                exponent: Int(exponent) - 127,
                significand: 1.0
            )
            for j in 0..<16 {
                let low = Int(rng.next() & 15)
                let high = Int(rng.next() & 15)
                packed[row * (k / 2) + kb * 16 + j] =
                    UInt8(low | (high << 4))
                let base = row * k + kb * 32 + j * 2
                bf16[base] = bf16Bits(mxfp4LUT[low] * scale)
                bf16[base + 1] = bf16Bits(mxfp4LUT[high] * scale)
            }
        }
    }
    return MatrixData(n: n, k: k, packed: packed, scales: scales, bf16: bf16, x: x)
}

let shaderSource = """
#include <metal_stdlib>
using namespace metal;

inline float mxfp4_value(uint code) {
    const float table[16] = {
        0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
    };
    return table[code & 15u];
}

kernel void gemv_bf16(
    device const ushort* W [[buffer(0)]],
    device const float* X [[buffer(1)]],
    device float* Y [[buffer(2)]],
    constant uint& K [[buffer(3)]],
    constant uint& N [[buffer(4)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= N) return;
    const uint base = row * K;
    float acc = 0.0f;
    for (uint k = 0; k < K; ++k) {
        acc = fma(as_type<float>(uint(W[base + k]) << 16), X[k], acc);
    }
    Y[row] = acc;
}

kernel void gemv_mxfp4(
    device const uchar* W [[buffer(0)]],
    device const uchar* S [[buffer(1)]],
    device const float* X [[buffer(2)]],
    device float* Y [[buffer(3)]],
    constant uint& K [[buffer(4)]],
    constant uint& N [[buffer(5)]],
    uint row [[thread_position_in_grid]])
{
    if (row >= N) return;
    const uint blocks = K / 32u;
    const uint rowBytes = K / 2u;
    const uint rowScales = row * blocks;
    float acc = 0.0f;
    for (uint block = 0; block < blocks; ++block) {
        const uchar exponent = S[rowScales + block];
        const float scale = as_type<float>(uint(exponent) << 23);
        const uint byteBase = row * rowBytes + block * 16u;
        const uint xBase = block * 32u;
        for (uint j = 0; j < 16u; j += 2u) {
            const uchar b0 = W[byteBase + j];
            const uchar b1 = W[byteBase + j + 1u];
            acc = fma(mxfp4_value(uint(b0 & 15u)) * scale, X[xBase + j * 2u], acc);
            acc = fma(mxfp4_value(uint(b0 >> 4)) * scale, X[xBase + j * 2u + 1u], acc);
            acc = fma(mxfp4_value(uint(b1 & 15u)) * scale, X[xBase + j * 2u + 2u], acc);
            acc = fma(mxfp4_value(uint(b1 >> 4)) * scale, X[xBase + j * 2u + 3u], acc);
        }
    }
    Y[row] = acc;
}
"""

struct Buffers {
    let bf16: MTLBuffer
    let packed: MTLBuffer
    let scales: MTLBuffer
    let x: MTLBuffer
    let y: MTLBuffer
    let n: Int
    let k: Int
}

func makeBuffers(device: MTLDevice, data: MatrixData) -> Buffers {
    func buffer<T>(_ array: [T]) -> MTLBuffer {
        array.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!,
                length: raw.count,
                options: .storageModeShared
            )!
        }
    }
    return Buffers(
        bf16: buffer(data.bf16),
        packed: buffer(data.packed),
        scales: buffer(data.scales),
        x: buffer(data.x),
        y: device.makeBuffer(
            length: data.n * MemoryLayout<Float>.stride,
            options: .storageModeShared
        )!,
        n: data.n,
        k: data.k
    )
}

func makePipeline(device: MTLDevice, library: MTLLibrary, name: String) -> MTLComputePipelineState {
    guard let function = library.makeFunction(name: name) else {
        fatalError("missing Metal function \(name)")
    }
    do {
        return try device.makeComputePipelineState(function: function)
    } catch {
        fatalError("cannot create pipeline \(name): \(error)")
    }
}

func dispatch(
    queue: MTLCommandQueue,
    pso: MTLComputePipelineState,
    buffers: Buffers,
    mxfp4: Bool,
    commandBuffer: MTLCommandBuffer
) {
    let encoder = commandBuffer.makeComputeCommandEncoder()!
    encoder.setComputePipelineState(pso)
    encoder.setBuffer(mxfp4 ? buffers.packed : buffers.bf16, offset: 0, index: 0)
    if mxfp4 {
        encoder.setBuffer(buffers.scales, offset: 0, index: 1)
        encoder.setBuffer(buffers.x, offset: 0, index: 2)
        encoder.setBuffer(buffers.y, offset: 0, index: 3)
    } else {
        encoder.setBuffer(buffers.x, offset: 0, index: 1)
        encoder.setBuffer(buffers.y, offset: 0, index: 2)
    }
    var k = UInt32(buffers.k)
    var n = UInt32(buffers.n)
    let kIndex = mxfp4 ? 4 : 3
    let nIndex = mxfp4 ? 5 : 4
    encoder.setBytes(&k, length: MemoryLayout<UInt32>.stride, index: kIndex)
    encoder.setBytes(&n, length: MemoryLayout<UInt32>.stride, index: nIndex)
    let threadsPerGroup = MTLSize(width: 64, height: 1, depth: 1)
    let groups = MTLSize(
        width: (buffers.n + 63) / 64,
        height: 1,
        depth: 1
    )
    encoder.dispatchThreadgroups(groups, threadsPerThreadgroup: threadsPerGroup)
    encoder.endEncoding()
}

func validate(
    queue: MTLCommandQueue,
    bf16PSO: MTLComputePipelineState,
    mxfp4PSO: MTLComputePipelineState,
    buffers: Buffers
) -> Float {
    func run(_ pso: MTLComputePipelineState, _ mxfp4: Bool) -> [Float] {
        let command = queue.makeCommandBuffer()!
        dispatch(
            queue: queue,
            pso: pso,
            buffers: buffers,
            mxfp4: mxfp4,
            commandBuffer: command
        )
        command.commit()
        command.waitUntilCompleted()
        let pointer = buffers.y.contents().bindMemory(
            to: Float.self,
            capacity: buffers.n
        )
        return Array(UnsafeBufferPointer(start: pointer, count: buffers.n))
    }
    let bf16Values = run(bf16PSO, false)
    let mxfp4Values = run(mxfp4PSO, true)
    var maximum: Float = 0
    for index in 0..<buffers.n {
        maximum = max(maximum, abs(bf16Values[index] - mxfp4Values[index]))
    }
    return maximum
}

func elapsed(
    queue: MTLCommandQueue,
    bf16PSO: MTLComputePipelineState,
    mxfp4PSO: MTLComputePipelineState,
    buffers: Buffers,
    iterations: Int
) -> (bf16: Double, mxfp4: Double) {
    func runTimes(_ pso: MTLComputePipelineState, _ mxfp4: Bool) -> Double {
        let command = queue.makeCommandBuffer()!
        for _ in 0..<iterations {
            dispatch(
                queue: queue,
                pso: pso,
                buffers: buffers,
                mxfp4: mxfp4,
                commandBuffer: command
            )
        }
        let start = CFAbsoluteTimeGetCurrent()
        command.commit()
        command.waitUntilCompleted()
        return CFAbsoluteTimeGetCurrent() - start
    }
    _ = runTimes(bf16PSO, false)
    _ = runTimes(mxfp4PSO, true)
    return (
        bf16: runTimes(bf16PSO, false),
        mxfp4: runTimes(mxfp4PSO, true)
    )
}

func main() {
    guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
        fatalError("no Metal device/queue")
    }
    let library: MTLLibrary
    do {
        library = try device.makeLibrary(source: shaderSource, options: nil)
    } catch {
        fatalError("cannot compile Metal shader: \(error)")
    }
    let bf16PSO = makePipeline(device: device, library: library, name: "gemv_bf16")
    let mxfp4PSO = makePipeline(device: device, library: library, name: "gemv_mxfp4")

    let matrices: [(name: String, data: MatrixData)] = [
        ("w1", makeMatrix(n: 10 * 1024, k: 768, seed: 0x51A7)),
        ("w2", makeMatrix(n: 10 * 768, k: 1024, seed: 0xA11CE)),
    ]
    let iterations = 100
    var totalBf16 = 0.0
    var totalMXFP4 = 0.0
    print("Metal device: \(device.name)")
    print("iterations: \(iterations)")
    for matrix in matrices {
        let buffers = makeBuffers(device: device, data: matrix.data)
        let maximumError = validate(
            queue: queue,
            bf16PSO: bf16PSO,
            mxfp4PSO: mxfp4PSO,
            buffers: buffers
        )
        let times = elapsed(
            queue: queue,
            bf16PSO: bf16PSO,
            mxfp4PSO: mxfp4PSO,
            buffers: buffers,
            iterations: iterations
        )
        let bf16Bytes = matrix.data.n * matrix.data.k * 2 + matrix.data.k * 4 + matrix.data.n * 4
        let mxfp4Bytes = matrix.data.n * matrix.data.k / 2
            + matrix.data.n * matrix.data.k / 32
            + matrix.data.k * 4
            + matrix.data.n * 4
        let bf16GBs = Double(bf16Bytes) * Double(iterations) / times.bf16 / 1e9
        let mxfp4GBs = Double(mxfp4Bytes) * Double(iterations) / times.mxfp4 / 1e9
        totalBf16 += times.bf16
        totalMXFP4 += times.mxfp4
        let speed = times.bf16 / times.mxfp4
        print(String(
            format: "%@: N=%d K=%d  bf16=%.3f ms (%.1f GB/s)  mxfp4=%.3f ms (%.1f GB/s)  mx/bf16=%.2fx  maxerr=%.6g",
            matrix.name,
            matrix.data.n,
            matrix.data.k,
            times.bf16 * 1000 / Double(iterations),
            bf16GBs,
            times.mxfp4 * 1000 / Double(iterations),
            mxfp4GBs,
            speed,
            maximumError
        ))
    }
    let totalSpeed = totalBf16 / totalMXFP4
    print(String(
        format: "combined: bf16=%.3f ms  mxfp4=%.3f ms  mx/bf16=%.2fx",
        totalBf16 * 1000 / Double(iterations),
        totalMXFP4 * 1000 / Double(iterations),
        totalSpeed
    ))
}

main()
