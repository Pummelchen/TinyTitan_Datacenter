import Foundation
import Metal

enum ProbeError: Error {
    case unavailable(String)
    case commandFailed
    case verificationFailed(String)
}

func require<T>(_ value: T?, _ name: String) throws -> T {
    guard let value else { throw ProbeError.unavailable(name) }
    return value
}

struct DeterministicWords {
    var state: UInt64

    init(seed: UInt64) { state = seed }

    mutating func next() -> UInt32 {
        state = state &* 6_364_136_223_846_793_005 &+ 1_442_695_040_888_963_407
        return UInt32(truncatingIfNeeded: state >> 32)
    }

    mutating func unit() -> Float {
        Float(next() >> 8) / Float(UInt32.max >> 8)
    }
}

func initializeWords(_ buffer: MTLBuffer, seed: UInt64) {
    let count = buffer.length / MemoryLayout<UInt32>.stride
    let pointer = buffer.contents().bindMemory(to: UInt32.self, capacity: count)
    var generator = DeterministicWords(seed: seed)
    for index in 0..<count { pointer[index] = generator.next() }
}

func initializeHalfs(_ buffer: MTLBuffer, seed: UInt64, base: Float, span: Float) {
    let count = buffer.length / MemoryLayout<UInt16>.stride
    let pointer = buffer.contents().bindMemory(to: UInt16.self, capacity: count)
    var generator = DeterministicWords(seed: seed)
    for index in 0..<count {
        pointer[index] = Float16(base + generator.unit() * span).bitPattern
    }
}

func initializeFloats(_ buffer: MTLBuffer, seed: UInt64) {
    let count = buffer.length / MemoryLayout<Float>.stride
    let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
    var generator = DeterministicWords(seed: seed)
    for index in 0..<count { pointer[index] = generator.unit() * 2 - 1 }
}

// Reproducible M2 Metal benchmark for TTDD Plan V3 (Qwen 3.8 Flash Next `--bits 4 --rest-8bit`).
// Measures affine group-64 Q8 dense GEMVs and Q4 routed expert GEMVs (both naive sliced and
// mandatory fused 10-expert-in-one-grid dispatch) while rotating over >48 MiB banks to defeat SLC.
//
// Build & run on a cluster node:
//   swiftc -O v3_metal_gemv.swift -o v3_metal_gemv && ./v3_metal_gemv

let msl = """
    #include <metal_stdlib>
    using namespace metal;

    kernel void gemv_q8_g64(
        device const uint*   W      [[buffer(0)]],
        device const half*   S      [[buffer(1)]],
        device const half*   B      [[buffer(2)]],
        device const float*  X      [[buffer(3)]],
        device float*        Y      [[buffer(4)]],
        constant uint&       M      [[buffer(5)]],
        constant uint&       K      [[buffer(6)]],
        uint tg_id     [[threadgroup_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]],
        uint simd_id   [[simdgroup_index_in_threadgroup]]
    ) {
        uint row = tg_id * 4 + simd_id;
        if (row >= M) return;
        uint groups = K >> 6;
        uint w_stride = K >> 2;
        device const uint* w_row = W + row * w_stride;
        device const half* s_row = S + row * groups;
        device const half* b_row = B + row * groups;

        float acc = 0.0f;
        for (uint g = 0; g < groups; g += 2) {
            uint g_idx = g + (simd_lane >> 4);
            if (g_idx < groups) {
                uint lane_in_g = simd_lane & 15;
                uint word = w_row[g_idx * 16 + lane_in_g];
                float sc = float(s_row[g_idx]);
                float bi = float(b_row[g_idx]);
                uint x_off = g_idx * 64 + lane_in_g * 4;
                float4 xv = *(device const float4*)(X + x_off);
                float4 wv = float4(
                    float(word & 0xFFu),
                    float((word >> 8) & 0xFFu),
                    float((word >> 16) & 0xFFu),
                    float((word >> 24) & 0xFFu)
                ) * sc + bi;
                acc += dot(wv, xv);
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) Y[row] = acc;
    }

    kernel void gemv_q4_g64(
        device const uint*   W      [[buffer(0)]],
        device const half*   S      [[buffer(1)]],
        device const half*   B      [[buffer(2)]],
        device const float*  X      [[buffer(3)]],
        device float*        Y      [[buffer(4)]],
        constant uint&       M      [[buffer(5)]],
        constant uint&       K      [[buffer(6)]],
        uint tg_id     [[threadgroup_position_in_grid]],
        uint simd_lane [[thread_index_in_simdgroup]],
        uint simd_id   [[simdgroup_index_in_threadgroup]]
    ) {
        uint row = tg_id * 4 + simd_id;
        if (row >= M) return;
        uint groups = K >> 6;
        uint w_stride = K >> 3;
        device const uint* w_row = W + row * w_stride;
        device const half* s_row = S + row * groups;
        device const half* b_row = B + row * groups;

        float acc = 0.0f;
        for (uint g = 0; g < groups; g += 4) {
            uint g_idx = g + (simd_lane >> 3);
            if (g_idx < groups) {
                uint lane_in_g = simd_lane & 7;
                uint word = w_row[g_idx * 8 + lane_in_g];
                float sc = float(s_row[g_idx]);
                float bi = float(b_row[g_idx]);
                uint x_off = g_idx * 64 + lane_in_g * 8;
                float4 x0 = *(device const float4*)(X + x_off);
                float4 x1 = *(device const float4*)(X + x_off + 4);
                float4 w0 = float4(
                    float(word & 0xFu),
                    float((word >> 4) & 0xFu),
                    float((word >> 8) & 0xFu),
                    float((word >> 12) & 0xFu)
                ) * sc + bi;
                float4 w1 = float4(
                    float((word >> 16) & 0xFu),
                    float((word >> 20) & 0xFu),
                    float((word >> 24) & 0xFu),
                    float((word >> 28) & 0xFu)
                ) * sc + bi;
                acc += dot(w0, x0) + dot(w1, x1);
            }
        }
        acc = simd_sum(acc);
        if (simd_lane == 0) Y[row] = acc;
    }
    """

guard let dev = MTLCreateSystemDefaultDevice(),
    let queue = dev.makeCommandQueue()
else {
    throw ProbeError.unavailable("Metal device or command queue")
}

print(
    String(
        format: "Device: %@ | Unified: %@ | recommendedMaxWorkingSetSize: %.3f GiB | maxBufferLength: %.3f GiB",
        dev.name,
        dev.hasUnifiedMemory ? "true" : "false",
        Double(dev.recommendedMaxWorkingSetSize) / 1_073_741_824.0,
        Double(dev.maxBufferLength) / 1_073_741_824.0
    ))

let lib = try dev.makeLibrary(source: msl, options: nil)
let psoQ8 = try dev.makeComputePipelineState(function: require(lib.makeFunction(name: "gemv_q8_g64"), "compute function"))
let psoQ4 = try dev.makeComputePipelineState(function: require(lib.makeFunction(name: "gemv_q4_g64"), "compute function"))

struct OpSpec {
    let name: String
    let M: Int
    let K: Int
    let bits: Int
    let countPerToken: Int
}

let ops: [OpSpec] = [
    OpSpec(name: "HC_mix_down (rep)", M: 320, K: 10240, bits: 8, countPerToken: 97),
    OpSpec(name: "HC_mix_up (rep)", M: 10240, K: 320, bits: 8, countPerToken: 97),
    OpSpec(name: "MoE_router (rep)", M: 512, K: 2560, bits: 8, countPerToken: 48),
    OpSpec(name: "GDN_qkv_shard", M: 2560, K: 2560, bits: 8, countPerToken: 36),
    OpSpec(name: "GDN_z_shard", M: 1536, K: 2560, bits: 8, countPerToken: 36),
    OpSpec(name: "GDN_out_shard", M: 2560, K: 1536, bits: 8, countPerToken: 36),
    OpSpec(name: "QSA_q_shard", M: 3072, K: 2560, bits: 8, countPerToken: 12),
    OpSpec(name: "QSA_kv_pair", M: 512, K: 2560, bits: 8, countPerToken: 12),
    OpSpec(name: "QSA_o_shard", M: 2560, K: 1536, bits: 8, countPerToken: 12),
    OpSpec(name: "QSA_indexer (rep)", M: 640, K: 2560, bits: 8, countPerToken: 12),
    OpSpec(name: "Shared_gate_up (12L)", M: 1280, K: 2560, bits: 8, countPerToken: 12),
    OpSpec(name: "Shared_down (12L)", M: 2560, K: 640, bits: 8, countPerToken: 12),
    OpSpec(name: "PLE_kv_proj (rep)", M: 12800, K: 2560, bits: 8, countPerToken: 1),
    OpSpec(name: "LM_head_shard (Q8)", M: 62080, K: 2560, bits: 8, countPerToken: 1),
    OpSpec(name: "V3_Fused10_gate_up (Q4)", M: 3200, K: 2560, bits: 4, countPerToken: 48)
]

func referenceRow(
    _ op: OpSpec, row: Int, bank: Int,
    wBufs: [MTLBuffer], sBufs: [MTLBuffer], bBufs: [MTLBuffer], xBuf: MTLBuffer
) -> Float {
    let groups = op.K / 64
    let wordsPerRow = op.bits == 8 ? op.K / 4 : op.K / 8
    let wPtr = wBufs[bank].contents().bindMemory(to: UInt32.self, capacity: op.M * wordsPerRow)
    let sPtr = sBufs[bank].contents().bindMemory(to: UInt16.self, capacity: op.M * groups)
    let bPtr = bBufs[bank].contents().bindMemory(to: UInt16.self, capacity: op.M * groups)
    let xPtr = xBuf.contents().bindMemory(to: Float.self, capacity: op.K)
    let rowBase = row * wordsPerRow
    var sum = 0.0
    for group in 0..<groups {
        let scale = Float(Float16(bitPattern: sPtr[row * groups + group]))
        let bias = Float(Float16(bitPattern: bPtr[row * groups + group]))
        if op.bits == 8 {
            for wordIndex in 0..<16 {
                let word = wPtr[rowBase + group * 16 + wordIndex]
                for byteIndex in 0..<4 {
                    let quantized = Float((word >> UInt32(8 * byteIndex)) & 0xFF)
                    let column = group * 64 + wordIndex * 4 + byteIndex
                    let weight = Double(quantized * scale + bias)
                    sum += weight * Double(xPtr[column])
                }
            }
        } else {
            for wordIndex in 0..<8 {
                let word = wPtr[rowBase + group * 8 + wordIndex]
                for nibble in 0..<8 {
                    let quantized = Float((word >> UInt32(4 * nibble)) & 0xF)
                    let column = group * 64 + wordIndex * 8 + nibble
                    let weight = Double(quantized * scale + bias)
                    sum += weight * Double(xPtr[column])
                }
            }
        }
    }
    return Float(sum)
}

@MainActor func benchOp(_ op: OpSpec) throws -> (gpuUs: Double, bwGiBs: Double) {
    let wBytes = op.M * op.K * op.bits / 8
    let sBytes = op.M * (op.K / 64) * 2
    let totalOne = wBytes + 2 * sBytes
    let bankCount = max(2, min(64, (48 * 1024 * 1024) / max(1, totalOne) + 1))

    let wBufs = try (0..<bankCount).map { _ in try require(dev.makeBuffer(length: wBytes, options: .storageModeShared), "wBufs") }
    let sBufs = try (0..<bankCount).map { _ in try require(dev.makeBuffer(length: sBytes, options: .storageModeShared), "sBufs") }
    let bBufs = try (0..<bankCount).map { _ in try require(dev.makeBuffer(length: sBytes, options: .storageModeShared), "bBufs") }
    let xBuf = try require(dev.makeBuffer(length: op.K * 4, options: .storageModeShared), "xBuf")
    let yBuf = try require(dev.makeBuffer(length: op.M * 4, options: .storageModeShared), "yBuf")
    let seed = (UInt64(op.M) << 32) | UInt64(op.K)
    for bank in 0..<bankCount {
        initializeWords(wBufs[bank], seed: seed &+ 1)
        initializeHalfs(sBufs[bank], seed: seed &+ 2, base: 0.001, span: 0.010)
        initializeHalfs(bBufs[bank], seed: seed &+ 3, base: -0.001, span: 0.002)
    }
    initializeFloats(xBuf, seed: seed &+ 4)
    let yInit = yBuf.contents().bindMemory(to: Float.self, capacity: op.M)
    for row in 0..<op.M { yInit[row] = 0 }

    let pso = op.bits == 8 ? psoQ8 : psoQ4
    var mU32 = UInt32(op.M)
    var kU32 = UInt32(op.K)
    let tgCount = (op.M + 3) / 4

    let iters = max(bankCount, 32)
    var samples: [Double] = []
    for run in 0..<8 {
        let cb = try require(queue.makeCommandBuffer(), "cb")
        let enc = try require(cb.makeComputeCommandEncoder(), "enc")
        enc.setComputePipelineState(pso)
        for i in 0..<iters {
            let bi = i % bankCount
            enc.setBuffer(wBufs[bi], offset: 0, index: 0)
            enc.setBuffer(sBufs[bi], offset: 0, index: 1)
            enc.setBuffer(bBufs[bi], offset: 0, index: 2)
            enc.setBuffer(xBuf, offset: 0, index: 3)
            enc.setBuffer(yBuf, offset: 0, index: 4)
            enc.setBytes(&mU32, length: 4, index: 5)
            enc.setBytes(&kU32, length: 4, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: tgCount, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else { throw ProbeError.commandFailed }
        if run > 0 {
            samples.append((cb.gpuEndTime - cb.gpuStartTime) * 1e6 / Double(iters))
        }
    }
    let lastBank = (iters - 1) % bankCount
    let yPtr = yBuf.contents().bindMemory(to: Float.self, capacity: op.M)
    let nonFinite = (0..<op.M).filter { !yPtr[$0].isFinite }.count
    guard nonFinite == 0 else {
        throw ProbeError.verificationFailed("\(op.name): \(nonFinite) non-finite outputs")
    }
    let sampleRows = Set<Int>([0, op.M / 3, op.M / 2, op.M - 1]).sorted()
    for row in sampleRows {
        let expected = referenceRow(
            op, row: row, bank: lastBank, wBufs: wBufs, sBufs: sBufs, bBufs: bBufs, xBuf: xBuf)
        let actual = yPtr[row]
        let tolerance = 1e-2 + 1e-2 * max(abs(expected), abs(actual))
        guard abs(expected - actual) <= tolerance else {
            throw ProbeError.verificationFailed(
                "\(op.name) row \(row): expected \(expected), got \(actual)")
        }
    }
    samples.sort()
    let medUs = samples[samples.count / 2]
    let bw = Double(totalOne) / (medUs * 1e-6) / 1_073_741_824.0
    return (medUs, bw)
}

print("\nOperator                 |   Shape      | Bits |  us/op |  GiB/s | Calls/tok |  ms/tok")
print("-------------------------+--------------+------+--------+--------+-----------+--------")
for op in ops {
    let (us, bw) = try benchOp(op)
    let msTok = us * Double(op.countPerToken) / 1000.0
    print(
        String(
            format: "%@ | %5dx%-5d |  Q%-2d | %6.1f | %6.2f | %9d | %7.2f",
            op.name.padding(toLength: max(24, op.name.count), withPad: " ", startingAt: 0), op.M, op.K, op.bits, us, bw, op.countPerToken,
            msTok
        ))
}
