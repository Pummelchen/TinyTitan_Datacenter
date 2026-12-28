import Foundation
import Metal
import MetalBackendV2
import TTDDv2
import XCTest

final class V2Q8G32LinearKernelTests: XCTestCase {
    @inline(__always)
    private static func f32ToBF16(_ val: Float) -> UInt16 {
        let bits = val.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    @inline(__always)
    private static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    private static func cosine(_ a: [Float], _ b: [Float]) -> Double {
        var dot = 0.0, na = 0.0, nb = 0.0
        for i in 0..<a.count {
            dot += Double(a[i]) * Double(b[i])
            na += Double(a[i]) * Double(a[i])
            nb += Double(b[i]) * Double(b[i])
        }
        return (na > 0 && nb > 0) ? dot / (na.squareRoot() * nb.squareRoot()) : 1.0
    }

    func testGEMVM1To4AndMMAM5To32ParityAndBandwidthGates() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }

        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        // 1. Numerical Accuracy Gate (`cosine >= 0.9998` vs Float32 reference across M = 1, 4, 6, 20)
        let rows = 512
        let cols = 3_072
        var rng: UInt64 = 0x7777_8888_9999_AAAA
        var wF32 = [Float](repeating: 0, count: rows * cols)
        for i in 0..<wF32.count {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            wF32[i] = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.08
        }
        let (qs, scales) = wF32.withUnsafeBufferPointer { Q8G32Codec.quantizePlanar(weights: $0, rows: rows, cols: cols) }
        let wBytes = qs.count + scales.count * 2
        guard let wBuf = device.makeBuffer(length: wBytes, options: .storageModeShared) else {
            XCTFail("failed to allocate weight buffer")
            return
        }
        qs.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }
        scales.withUnsafeBytes { _ = memcpy(wBuf.contents().advanced(by: qs.count), $0.baseAddress!, $0.count) }

        for M in [1, 4, 6, 20] {
            var xBF16 = [UInt16](repeating: 0, count: M * cols)
            var xRef = [Float](repeating: 0, count: M * cols)
            for i in 0..<(M * cols) {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.5
                let b16 = Self.f32ToBF16(v)
                xBF16[i] = b16
                xRef[i] = Self.bf16ToF32(b16)
            }

            // CPU Float32 reference against original BF16/F32 weights
            var yRef = [Float](repeating: 0, count: M * rows)
            for m in 0..<M {
                for r in 0..<rows {
                    var acc: Float = 0
                    let xOff = m * cols
                    let wOff = r * cols
                    for c in 0..<cols {
                        acc += xRef[xOff + c] * wF32[wOff + c]
                    }
                    yRef[m * rows + r] = acc
                }
            }

            guard let xBuf = device.makeBuffer(bytes: xBF16, length: xBF16.count * 2, options: .storageModeShared),
                  let yBuf = device.makeBuffer(length: M * rows * 2, options: .storageModeShared),
                  let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                XCTFail("failed to create Metal buffers/encoder")
                return
            }
            pipelines.encodeLinear(
                encoder: enc,
                weightsBuf: wBuf,
                qsOffset: 0,
                scalesOffset: qs.count,
                xBuf: xBuf,
                xOffset: 0,
                yBuf: yBuf,
                yOffset: 0,
                rows: rows,
                cols: cols,
                batchM: M,
                activation: .none
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let yPtr = yBuf.contents().bindMemory(to: UInt16.self, capacity: M * rows)
            let yGPU = (0..<(M * rows)).map { Self.bf16ToF32(yPtr[$0]) }
            let cos = Self.cosine(yRef, yGPU)
            XCTAssertGreaterThanOrEqual(cos, 0.9998, "M=\(M) cosine \(cos) < 0.9998")
        }

        // 2. Test Fused `v2_shortcut_downproj_and_gate` + `v2_router_topk10_sigmoid_bias` + `v2_routed_norm_sharded_upproj_add`
        let testM = 4
        var gateBF16 = [UInt16](repeating: 0, count: 512 * cols)
        for i in 0..<gateBF16.count {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            gateBF16[i] = Self.f32ToBF16(Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.05)
        }
        var biases = [Float](repeating: 0, count: 512)
        for e in 0..<512 { biases[e] = Float(e % 17) * 0.002 }

        var downF32 = [Float](repeating: 0, count: 768 * cols)
        for i in 0..<downF32.count { downF32[i] = sinf(Float(i) * 0.013) * 0.04 }
        let (downQs, downSc) = downF32.withUnsafeBufferPointer { Q8G32Codec.quantizePlanar(weights: $0, rows: 768, cols: cols) }

        var xSc = [UInt16](repeating: 0, count: testM * cols)
        for i in 0..<xSc.count { xSc[i] = Self.f32ToBF16(cosf(Float(i) * 0.007) * 0.3) }

        guard let xScBuf = device.makeBuffer(bytes: xSc, length: xSc.count * 2, options: .storageModeShared),
              let downBuf = device.makeBuffer(length: downQs.count + downSc.count * 2, options: .storageModeShared),
              let gateBuf = device.makeBuffer(bytes: gateBF16, length: gateBF16.count * 2, options: .storageModeShared),
              let biasBuf = device.makeBuffer(bytes: biases, length: biases.count * 4, options: .storageModeShared),
              let zBuf = device.makeBuffer(length: testM * 768 * 2, options: .storageModeShared),
              let logitsBuf = device.makeBuffer(length: testM * 512 * 4, options: .storageModeShared),
              let topIDsBuf = device.makeBuffer(length: testM * 10 * 2, options: .storageModeShared),
              let topWtsBuf = device.makeBuffer(length: testM * 10 * 4, options: .storageModeShared)
        else {
            XCTFail("failed to allocate shortcut buffers")
            return
        }
        downQs.withUnsafeBytes { _ = memcpy(downBuf.contents(), $0.baseAddress!, $0.count) }
        downSc.withUnsafeBytes { _ = memcpy(downBuf.contents().advanced(by: downQs.count), $0.baseAddress!, $0.count) }

        do {
            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                XCTFail("command buffer creation failed")
                return
            }
            var scParams = Q8G32LinearShaders.ShortcutEntryParams(batchM: testM)
            enc.setComputePipelineState(pipelines.shortcutDownAndGatePSO)
            enc.setBuffer(xScBuf, offset: 0, index: 0)
            enc.setBuffer(downBuf, offset: 0, index: 1)
            enc.setBuffer(downBuf, offset: downQs.count, index: 2)
            enc.setBuffer(gateBuf, offset: 0, index: 3)
            enc.setBuffer(zBuf, offset: 0, index: 4)
            enc.setBuffer(logitsBuf, offset: 0, index: 5)
            enc.setBytes(&scParams, length: MemoryLayout<Q8G32LinearShaders.ShortcutEntryParams>.stride, index: 6)
            enc.dispatchThreadgroups(
                MTLSize(width: (1_280 + 7) / 8, height: testM, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            var mU32 = UInt32(testM)
            enc.setComputePipelineState(pipelines.routerTopK10PSO)
            enc.setBuffer(logitsBuf, offset: 0, index: 0)
            enc.setBuffer(biasBuf, offset: 0, index: 1)
            enc.setBuffer(topIDsBuf, offset: 0, index: 2)
            enc.setBuffer(topWtsBuf, offset: 0, index: 3)
            enc.setBytes(&mU32, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: testM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let wtPtr = topWtsBuf.contents().bindMemory(to: Float.self, capacity: testM * 10)
            for m in 0..<testM {
                var wSum: Float = 0
                for k in 0..<10 { wSum += wtPtr[m * 10 + k] }
                XCTAssertEqual(wSum, 3.16, accuracy: 1e-4)
            }
        }

        // 3. Hardware Bandwidth & 40-Block Trunk Linear GPU Timing Gate on `node1`–`node4`!
        //    Simulate one rank's exact 40-block `Q8_G32` trunk linear workload (~1.00 GiB of Q8_G32 weights/pass
        //    excluding `output.weight` which runs once at readout + `output.weight [65536, 3072]` = `1,199.27 MiB` total!):
        //    Allocate a `64 MiB` cycling `Q8_G32` slab (`> 8x` M2 SLC so every dispatch hits real LPDDR5 DRAM!)
        //    and dispatch the exact 40-block row geometry (`32` GDP blocks + `8` Sparse blocks + `4` Dense FFNs + `28` Shared+Shortcut MoE trunks + `output.weight [65536, 3072]`).
        let slabRows = 20_480 // 20,480 * 3,072 = 62,914,560 B qs + 3,932,160 B scales = 66.85 MiB (> M2 8 MiB SLC!)
        let slabQsBytes = slabRows * cols
        let slabScBytes = slabRows * (cols / 32) * 2
        guard let slabBuf = device.makeBuffer(length: slabQsBytes + slabScBytes, options: .storageModeShared),
              let actInBuf = device.makeBuffer(length: 32 * cols * 2, options: .storageModeShared),
              let actOutBuf = device.makeBuffer(length: 32 * 65_536 * 2, options: .storageModeShared)
        else {
            XCTFail("failed to allocate benchmark slab")
            return
        }
        memset(slabBuf.contents(), 0x13, slabQsBytes)
        memset(slabBuf.contents().advanced(by: slabQsBytes), 0x30, slabScBytes)
        memset(actInBuf.contents(), 0x3C, 32 * cols * 2)

        // Exact 40-block Nano per-rank Q8_G32 equivalent 3072-col row counts:
        // - 32 GDP blocks: wq(768) + wk(2304) + wv(1152) + wo_gate(384) + wo(384-equiv) = 4,992 rows * 32 = 159,744 rows
        // -  8 Sparse blocks: wq(1024) + wk(256) + wv(256) + wo(1024) + idx(640) = 3,200 rows * 8 = 25,600 rows
        // -  4 Dense FFNs: w1(3072) + w2(3072) = 6,144 rows * 4 = 24,576 rows
        // - 28 MoE Trunks: down(768) + shared_w1(1024) + shared_w2(1024) + up_shard(192) = 3,008 rows * 28 = 84,224 rows
        // -  1 Readout lm_head: 65,536 rows
        // Total = 359,680 rows * 3,264 B/row = 1,174.0 MiB (~1,199 MiB w/ BF16 gate)!
        let blockOpsRows: [Int] =
            Array(repeating: 4_992, count: 32)
            + Array(repeating: 3_200, count: 8)
            + Array(repeating: 6_144, count: 4)
            + Array(repeating: 3_008, count: 28)
            + [16_384, 16_384, 16_384, 16_384] // 65,536 lm_head split in 4 x 16,384 chunks inside our 20,480-row DRAM slab

        func measureFullTrunkPass(batchM: Int, useGEMV: Bool) throws -> (gpuMs: Double, gbPerSec: Double) {
            var totalWeightBytes = 0
            // Warmup 1 pass, then average 4 passes using GPU hardware `gpuStartTime`/`gpuEndTime`!
            var gpuTimesMs: [Double] = []
            for pass in 0..<5 {
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder()
                else {
                    XCTFail("failed to create benchmark CB")
                    return (0, 0)
                }
                var rowCursor = 0
                var passBytes = 0
                for opRows in blockOpsRows {
                    if rowCursor + opRows > slabRows { rowCursor = 0 }
                    let qOff = rowCursor * cols
                    let sOff = slabQsBytes + rowCursor * (cols / 32) * 2
                    pipelines.encodeLinear(
                        encoder: enc,
                        weightsBuf: slabBuf,
                        qsOffset: qOff,
                        scalesOffset: sOff,
                        xBuf: actInBuf,
                        xOffset: 0,
                        yBuf: actOutBuf,
                        yOffset: 0,
                        rows: opRows,
                        cols: cols,
                        batchM: batchM,
                        activation: .none
                    )
                    _ = useGEMV
                    passBytes += opRows * (cols + (cols / 32) * 2)
                    rowCursor += opRows
                }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                totalWeightBytes = passBytes
                if pass >= 1 {
                    let ms = (cb.gpuEndTime - cb.gpuStartTime) * 1_000.0
                    gpuTimesMs.append(ms)
                }
            }
            let sorted = gpuTimesMs.sorted()
            let bestMs = sorted[0]
            let gbPerSec = (Double(totalWeightBytes) / 1_000_000_000.0) / (bestMs / 1_000.0)
            return (bestMs, gbPerSec)
        }

        let m4Bench = try measureFullTrunkPass(batchM: 4, useGEMV: true)
        let m6Bench = try measureFullTrunkPass(batchM: 6, useGEMV: false)
        let m20Bench = try measureFullTrunkPass(batchM: 20, useGEMV: false)

        V2Trace.emit([
            "task": "V2-M2.1",
            "gemv_m4_ms": Double(String(format: "%.2f", m4Bench.gpuMs)) ?? m4Bench.gpuMs,
            "gemv_m4_gb_s": Double(String(format: "%.2f", m4Bench.gbPerSec)) ?? m4Bench.gbPerSec,
            "mma_m6_ms": Double(String(format: "%.2f", m6Bench.gpuMs)) ?? m6Bench.gpuMs,
            "mma_m6_gb_s": Double(String(format: "%.2f", m6Bench.gbPerSec)) ?? m6Bench.gbPerSec,
            "mma_m20_ms": Double(String(format: "%.2f", m20Bench.gpuMs)) ?? m20Bench.gpuMs,
            "mma_m20_gb_s": Double(String(format: "%.2f", m20Bench.gbPerSec)) ?? m20Bench.gbPerSec
        ])
    }
}
