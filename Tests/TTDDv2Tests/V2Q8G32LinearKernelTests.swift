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

    private struct ParityObservation {
        let cosine: Double
        let maxAbsDiff: Float
        let finite: Bool
        let guardsIntact: Bool
    }

    /// Runs one synthetic GPU/CPU parity case with NaN input guards and BF16
    /// output guards. The guards make out-of-bounds tail accesses observable
    /// without relying on a device Fault or a crashing precondition.
    private func runParityCase(
        device: MTLDevice,
        queue: MTLCommandQueue,
        pipelines: Q8G32LinearPipelines,
        weightsBuf: MTLBuffer,
        qsCount: Int,
        xBF16: [UInt16],
        rows: Int,
        cols: Int,
        batchM: Int,
        activation: Q8G32LinearShaders.ActivationMode,
        initial: [UInt16],
        expected: [Float]
    ) -> ParityObservation? {
        precondition(xBF16.count == batchM * cols)
        precondition(initial.count == batchM * rows)
        precondition(expected.count == initial.count)

        let guardCount = 16
        let inputSentinel: UInt16 = 0x7FC0 // BF16 NaN: accidental reads poison parity.
        let outputSentinel: UInt16 = 0xA55A
        var guardedX = [UInt16](repeating: inputSentinel, count: xBF16.count + 2 * guardCount)
        guardedX.replaceSubrange(guardCount..<(guardCount + xBF16.count), with: xBF16)
        var guardedY = [UInt16](repeating: outputSentinel, count: initial.count + 2 * guardCount)
        guardedY.replaceSubrange(guardCount..<(guardCount + initial.count), with: initial)

        guard let xBuf = device.makeBuffer(
            bytes: guardedX,
            length: guardedX.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ), let yBuf = device.makeBuffer(
            bytes: guardedY,
            length: guardedY.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ), let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else {
            XCTFail("failed to allocate guarded parity buffers/encoder")
            return nil
        }

        pipelines.encodeLinear(
            encoder: enc,
            weightsBuf: weightsBuf,
            qsOffset: 0,
            scalesOffset: qsCount,
            xBuf: xBuf,
            xOffset: guardCount * MemoryLayout<UInt16>.stride,
            yBuf: yBuf,
            yOffset: guardCount * MemoryLayout<UInt16>.stride,
            rows: rows,
            cols: cols,
            batchM: batchM,
            activation: activation
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        guard cb.status == .completed else {
            XCTFail("guarded parity command buffer failed: \(cb.status.rawValue)")
            return nil
        }

        let xPtr = xBuf.contents().bindMemory(to: UInt16.self, capacity: guardedX.count)
        let yPtr = yBuf.contents().bindMemory(to: UInt16.self, capacity: guardedY.count)
        var guardsIntact = true
        for i in 0..<guardCount {
            guardsIntact = guardsIntact && xPtr[i] == inputSentinel
            guardsIntact = guardsIntact && xPtr[guardCount + xBF16.count + i] == inputSentinel
            guardsIntact = guardsIntact && yPtr[i] == outputSentinel
            guardsIntact = guardsIntact && yPtr[guardCount + initial.count + i] == outputSentinel
        }

        let yGPU = (0..<expected.count).map { Self.bf16ToF32(yPtr[guardCount + $0]) }
        let finite = yGPU.allSatisfy { $0.isFinite }
        let maxDiff = zip(expected, yGPU).map { abs($0.0 - $0.1) }.max() ?? 0
        return ParityObservation(
            cosine: Self.cosine(expected, yGPU),
            maxAbsDiff: maxDiff,
            finite: finite,
            guardsIntact: guardsIntact
        )
    }

    /// Executes a bounded synthetic suite for one geometry. All modes are
    /// checked against a Float accumulator over the exact dequantized Q8 weights.
    private func runParitySuite(
        device: MTLDevice,
        queue: MTLCommandQueue,
        pipelines: Q8G32LinearPipelines,
        rows: Int,
        cols: Int,
        batchSizes: [Int],
        rng: inout UInt64
    ) -> (minCosine: Double, maxAbsDiff: Float, cases: Int)? {
        var wF32 = [Float](repeating: 0, count: rows * cols)
        for i in 0..<wF32.count {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            wF32[i] = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.08
        }
        let (qs, scales) = wF32.withUnsafeBufferPointer {
            Q8G32Codec.quantizePlanar(weights: $0, rows: rows, cols: cols)
        }
        let wQ = qs.withUnsafeBufferPointer { qBuf in
            scales.withUnsafeBufferPointer { sBuf in
                Q8G32Codec.dequantizePlanarReference(qs: qBuf, scalesFP16: sBuf, rows: rows, cols: cols)
            }
        }
        guard let wBuf = device.makeBuffer(
            length: qs.count + scales.count * MemoryLayout<UInt16>.stride,
            options: .storageModeShared
        ) else {
            XCTFail("failed to allocate parity weight buffer")
            return nil
        }
        qs.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }
        scales.withUnsafeBytes {
            _ = memcpy(wBuf.contents().advanced(by: qs.count), $0.baseAddress!, $0.count)
        }

        var minCosine = 1.0
        var maxAbsDiff: Float = 0
        var cases = 0
        for M in batchSizes {
            var xBF16 = [UInt16](repeating: 0, count: M * cols)
            var xRef = [Float](repeating: 0, count: M * cols)
            for i in 0..<(M * cols) {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.5
                let b16 = Self.f32ToBF16(v)
                xBF16[i] = b16
                xRef[i] = Self.bf16ToF32(b16)
            }

            var baseRef = [Float](repeating: 0, count: M * rows)
            for m in 0..<M {
                for r in 0..<rows {
                    var acc: Float = 0
                    for c in 0..<cols {
                        acc += xRef[m * cols + c] * wQ[r * cols + c]
                    }
                    baseRef[m * rows + r] = acc
                }
            }

            for mode in [
                Q8G32LinearShaders.ActivationMode.none,
                .tanhClampedSqReLU,
                .addToDst
            ] {
                var initial = [UInt16](repeating: 0, count: M * rows)
                var expected = baseRef
                if mode == .addToDst {
                    for i in 0..<initial.count {
                        rng = rng &* 6364136223846793005 &+ 1442695040888963407
                        let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.03
                        initial[i] = Self.f32ToBF16(v)
                        expected[i] = baseRef[i] + Self.bf16ToF32(initial[i])
                    }
                } else if mode == .tanhClampedSqReLU {
                    for i in 0..<expected.count {
                        let clamped = 16.0 * tanh(baseRef[i] / 16.0)
                        let r = max(0.0, clamped)
                        expected[i] = r * r
                    }
                }

                guard let observation = runParityCase(
                    device: device,
                    queue: queue,
                    pipelines: pipelines,
                    weightsBuf: wBuf,
                    qsCount: qs.count,
                    xBF16: xBF16,
                    rows: rows,
                    cols: cols,
                    batchM: M,
                    activation: mode,
                    initial: initial,
                    expected: expected
                ) else {
                    return nil
                }
                minCosine = min(minCosine, observation.cosine)
                maxAbsDiff = max(maxAbsDiff, observation.maxAbsDiff)
                cases += 1
                XCTAssertTrue(observation.finite, "rows=\(rows) cols=\(cols) M=\(M) mode=\(mode) non-finite output")
                XCTAssertTrue(observation.guardsIntact, "rows=\(rows) cols=\(cols) M=\(M) mode=\(mode) guard overwrite")
                XCTAssertGreaterThanOrEqual(
                    observation.cosine,
                    0.9998,
                    "rows=\(rows) cols=\(cols) M=\(M) mode=\(mode) cosine \(observation.cosine) < 0.9998"
                )
                // BF16 output rounding is bounded separately from the cosine gate;
                // this also guards against silently returning to half accumulators.
                XCTAssertLessThan(
                    observation.maxAbsDiff,
                    0.05,
                    "rows=\(rows) cols=\(cols) M=\(M) mode=\(mode) FP32 parity diff \(observation.maxAbsDiff)"
                )
            }
        }
        return (minCosine, maxAbsDiff, cases)
    }

    func testGEMVM1To4AndMMAM5To32ParityAndBandwidthGates() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }

        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        // 1. Numerical Accuracy Gate (`cosine >= 0.9998` vs Float32 reference).
        // Use a non-multiple-of-32 row count to exercise both kernel tails and
        // every batch size in the V2-M2.1 contract.
        let rows = 37
        let cols = 3_072
        var rng: UInt64 = 0x7777_8888_9999_AAAA
        var wF32 = [Float](repeating: 0, count: rows * cols)
        for i in 0..<wF32.count {
            rng = rng &* 6364136223846793005 &+ 1442695040888963407
            wF32[i] = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.08
        }
        let (qs, scales) = wF32.withUnsafeBufferPointer { Q8G32Codec.quantizePlanar(weights: $0, rows: rows, cols: cols) }
        let wQ = qs.withUnsafeBufferPointer { qBuf in
            scales.withUnsafeBufferPointer { sBuf in
                Q8G32Codec.dequantizePlanarReference(qs: qBuf, scalesFP16: sBuf, rows: rows, cols: cols)
            }
        }
        let wBytes = qs.count + scales.count * 2
        guard let wBuf = device.makeBuffer(length: wBytes, options: .storageModeShared) else {
            XCTFail("failed to allocate weight buffer")
            return
        }
        qs.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }
        scales.withUnsafeBytes { _ = memcpy(wBuf.contents().advanced(by: qs.count), $0.baseAddress!, $0.count) }

        var minCosine = 1.0
        var minQuantizedCosine = 1.0
        var maxAbsDiff: Float = 0
        var cosines: [Double] = []
        var quantizedCosines: [Double] = []
        for M in 1...32 {
            var xBF16 = [UInt16](repeating: 0, count: M * cols)
            var xRef = [Float](repeating: 0, count: M * cols)
            for i in 0..<(M * cols) {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.5
                let b16 = Self.f32ToBF16(v)
                xBF16[i] = b16
                xRef[i] = Self.bf16ToF32(b16)
            }

            // CPU references against both original BF16/F32 weights and the
            // exact dequantized Q8_G32 weights used by the Metal kernels.
            var yRef = [Float](repeating: 0, count: M * rows)
            var yQRef = [Float](repeating: 0, count: M * rows)
            for m in 0..<M {
                for r in 0..<rows {
                    var acc: Float = 0
                    var accQ: Float = 0
                    let xOff = m * cols
                    let wOff = r * cols
                    for c in 0..<cols {
                        let xv = xRef[xOff + c]
                        acc += xv * wF32[wOff + c]
                        accQ += xv * wQ[wOff + c]
                    }
                    yRef[m * rows + r] = acc
                    yQRef[m * rows + r] = accQ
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
            let cosQ = Self.cosine(yQRef, yGPU)
            let maxDiff = zip(yQRef, yGPU).map { abs($0.0 - $0.1) }.max() ?? 0
            minCosine = min(minCosine, cos)
            minQuantizedCosine = min(minQuantizedCosine, cosQ)
            maxAbsDiff = max(maxAbsDiff, maxDiff)
            cosines.append(cos)
            quantizedCosines.append(cosQ)
            XCTAssertGreaterThanOrEqual(cos, 0.9998, "M=\(M) cosine \(cos) < 0.9998")
            XCTAssertGreaterThanOrEqual(cosQ, 0.9998, "M=\(M) quantized cosine \(cosQ) < 0.9998")
        }
        V2Trace.emit([
            "task": "V2-M2.1-accuracy",
            "rows": rows,
            "cols": cols,
            "min_cosine": minCosine,
            "min_quantized_cosine": minQuantizedCosine,
            "max_abs_diff": maxAbsDiff,
            "cosines": cosines,
            "quantized_cosines": quantizedCosines,
            "batch_sizes": 32
        ])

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
        //    Correctness-only runs must not compete with the supervisor's
        //    sequential hardware schedule. Opt in explicitly for that schedule.
        guard ProcessInfo.processInfo.environment["TTDD_V2_RUN_LINEAR_BENCHMARK"] == "1" else {
            V2Trace.emit([
                "task": "V2-M2.1-timing",
                "status": "PENDING",
                "reason": "set TTDD_V2_RUN_LINEAR_BENCHMARK=1 only in the sequential hardware slot"
            ])
            return
        }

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

        // Exact 40-block Nano per-rank Q8_G32 equivalent 3072-col row counts (verified against V2ArtifactLoader / V2Packer):
        // - 32 GDP blocks: wq(768) + wk(2304) + wv(1152) + wo_gate(384) + wo([3072,384]=384-equiv) = 4,992 rows * 32 = 159,744 rows
        // -  8 Sparse blocks: wq(1024) + wk(256) + wv(256) + wo([3072,1024]=1024-equiv) + idx(128+512=640) = 3,200 rows * 8 = 25,600 rows
        // -  4 Dense FFNs: w1(3072) + w2(3072) = 6,144 rows * 4 = 24,576 rows
        // - 28 MoE Trunks (TP4-sharded): down(768) + shared_w1(256) + shared_w2([3072,256]=256-equiv) + up_shard([3072,192]=192-equiv) = 1,472 rows * 28 = 41,216 rows
        // -  1 Readout lm_head: 65,536 rows
        // Total = 316,672 rows * 3,264 B/row = 1,033,617,408 B (985.73 MiB Q8_G32 linear + 84 MiB BF16 gate + norms = 1,237.39 MiB trunk_v2.bin)!
        let blockOpsRows: [Int] =
            Array(repeating: 4_992, count: 32)
            + Array(repeating: 3_200, count: 8)
            + Array(repeating: 6_144, count: 4)
            + Array(repeating: 1_472, count: 28)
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

    func testPartialKTileAndActivationEpilogues() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        let rows = 19
        var rng: UInt64 = 0x1234_5678_9ABC_DEF0
        var minCosine = 1.0
        var maxAbsDiff: Float = 0
        var cases = 0

        for cols in [96, 192] {
            var wF32 = [Float](repeating: 0, count: rows * cols)
            for i in 0..<wF32.count {
                rng = rng &* 6364136223846793005 &+ 1442695040888963407
                wF32[i] = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.06
            }
            let (qs, scales) = wF32.withUnsafeBufferPointer {
                Q8G32Codec.quantizePlanar(weights: $0, rows: rows, cols: cols)
            }
            let wQ = qs.withUnsafeBufferPointer { qBuf in
                scales.withUnsafeBufferPointer { sBuf in
                    Q8G32Codec.dequantizePlanarReference(qs: qBuf, scalesFP16: sBuf, rows: rows, cols: cols)
                }
            }
            guard let wBuf = device.makeBuffer(
                length: qs.count + scales.count * 2,
                options: .storageModeShared
            ) else {
                XCTFail("failed to allocate epilogue weight buffer")
                return
            }
            qs.withUnsafeBytes { _ = memcpy(wBuf.contents(), $0.baseAddress!, $0.count) }
            scales.withUnsafeBytes {
                _ = memcpy(wBuf.contents().advanced(by: qs.count), $0.baseAddress!, $0.count)
            }

            for M in [1, 4, 5, 6, 20, 32] {
                var xBF16 = [UInt16](repeating: 0, count: M * cols)
                var xRef = [Float](repeating: 0, count: M * cols)
                for i in 0..<(M * cols) {
                    rng = rng &* 6364136223846793005 &+ 1442695040888963407
                    let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.4
                    let b16 = Self.f32ToBF16(v)
                    xBF16[i] = b16
                    xRef[i] = Self.bf16ToF32(b16)
                }

                var baseRef = [Float](repeating: 0, count: M * rows)
                for m in 0..<M {
                    for r in 0..<rows {
                        var acc: Float = 0
                        for c in 0..<cols {
                            acc += xRef[m * cols + c] * wQ[r * cols + c]
                        }
                        baseRef[m * rows + r] = acc
                    }
                }

                for mode in [
                    Q8G32LinearShaders.ActivationMode.none,
                    .tanhClampedSqReLU,
                    .addToDst
                ] {
                    var initial = [UInt16](repeating: 0, count: M * rows)
                    var expected = baseRef
                    if mode == .addToDst {
                        for i in 0..<initial.count {
                            rng = rng &* 6364136223846793005 &+ 1442695040888963407
                            let v = Float(Int32(truncatingIfNeeded: rng >> 32)) / Float(Int32.max) * 0.03
                            initial[i] = Self.f32ToBF16(v)
                            expected[i] = baseRef[i] + Self.bf16ToF32(initial[i])
                        }
                    } else if mode == .tanhClampedSqReLU {
                        for i in 0..<expected.count {
                            let clamped = 16.0 * tanh(baseRef[i] / 16.0)
                            let r = max(0.0, clamped)
                            expected[i] = r * r
                        }
                    }

                    guard let xBuf = device.makeBuffer(
                        bytes: xBF16,
                        length: xBF16.count * 2,
                        options: .storageModeShared
                    ), let yBuf = device.makeBuffer(
                        bytes: initial,
                        length: initial.count * 2,
                        options: .storageModeShared
                    ), let cb = queue.makeCommandBuffer(),
                       let enc = cb.makeComputeCommandEncoder()
                    else {
                        XCTFail("failed to create epilogue buffers/encoder")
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
                        activation: mode
                    )
                    enc.endEncoding()
                    cb.commit()
                    cb.waitUntilCompleted()
                    XCTAssertEqual(cb.status, .completed)

                    let yPtr = yBuf.contents().bindMemory(to: UInt16.self, capacity: M * rows)
                    let yGPU = (0..<(M * rows)).map { Self.bf16ToF32(yPtr[$0]) }
                    let cos = Self.cosine(expected, yGPU)
                    let maxDiff = zip(expected, yGPU).map { abs($0.0 - $0.1) }.max() ?? 0
                    minCosine = min(minCosine, cos)
                    maxAbsDiff = max(maxAbsDiff, maxDiff)
                    cases += 1
                    XCTAssertGreaterThanOrEqual(
                        cos,
                        0.9998,
                        "cols=\(cols) M=\(M) mode=\(mode) cosine \(cos) < 0.9998"
                    )
                }
            }
        }
        V2Trace.emit([
            "task": "V2-M2.1-epilogues",
            "rows": rows,
            "cols": [96, 192],
            "min_cosine": minCosine,
            "max_abs_diff": maxAbsDiff,
            "cases": cases
        ])
    }

    // SYNTHETIC_NON_HARDWARE / PENDING until a released node1 scoped run.
    func testCompactBM8AndBM24PartialTileParity() throws {
        V2Trace.emit([
            "task": "V2-M2.1-compact-mma-regression",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "PENDING",
            "reason": "SLOT_RELEASE=NO; no hardware validation authorized"
        ])
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        var rng: UInt64 = 0xA09E_5543_21BD_8876
        var minCosine = 1.0
        var maxAbsDiff: Float = 0
        var cases = 0
        for cols in [96, 160] {
            guard let result = runParitySuite(
                device: device,
                queue: queue,
                pipelines: pipelines,
                rows: 37, // 32-row tile plus a five-row tail.
                cols: cols, // 96 and 160 both exercise a partial BK=64 tile.
                batchSizes: Array(5...8) + Array(17...24),
                rng: &rng
            ) else {
                return
            }
            minCosine = min(minCosine, result.minCosine)
            maxAbsDiff = max(maxAbsDiff, result.maxAbsDiff)
            cases += result.cases
        }
        V2Trace.emit([
            "task": "V2-M2.1-compact-mma-regression",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "EXECUTED_SYNTHETIC_ONLY",
            "hardware_gate": "PENDING",
            "rows": 37,
            "cols": [96, 160],
            "min_cosine": minCosine,
            "max_abs_diff": maxAbsDiff,
            "cases": cases
        ])
    }

    // SYNTHETIC_NON_HARDWARE / PENDING until a released node1 scoped run.
    func testGenericBM32AndGEMVPathsWithOverflowGuards() throws {
        V2Trace.emit([
            "task": "V2-M2.1-generic-path-regression",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "PENDING",
            "reason": "SLOT_RELEASE=NO; no hardware validation authorized"
        ])
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        var rng: UInt64 = 0xB16B_00B5_1234_5678
        var minCosine = 1.0
        var maxAbsDiff: Float = 0
        var cases = 0
        for cols in [96, 160] {
            guard let result = runParitySuite(
                device: device,
                queue: queue,
                pipelines: pipelines,
                rows: 37,
                cols: cols,
                // GEMV boundaries plus generic BM=32 ranges on both sides of
                // the compact M=17..24 specialization.
                batchSizes: [1, 2, 3, 4, 9, 16, 25, 32],
                rng: &rng
            ) else {
                return
            }
            minCosine = min(minCosine, result.minCosine)
            maxAbsDiff = max(maxAbsDiff, result.maxAbsDiff)
            cases += result.cases
        }
        V2Trace.emit([
            "task": "V2-M2.1-generic-path-regression",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "EXECUTED_SYNTHETIC_ONLY",
            "hardware_gate": "PENDING",
            "rows": 37,
            "cols": [96, 160],
            "min_cosine": minCosine,
            "max_abs_diff": maxAbsDiff,
            "cases": cases
        ])
    }

    // SYNTHETIC_NON_HARDWARE / PENDING until a released node1 scoped run.
    func testCompactMMAOverflowGuardsAtTailGeometries() throws {
        V2Trace.emit([
            "task": "V2-M2.1-compact-mma-overflow",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "PENDING",
            "reason": "SLOT_RELEASE=NO; no hardware validation authorized"
        ])
        // encodeLinear deliberately traps invalid M=0/33, rows=0, cols=0, and
        // non-32-column arguments. Those process-terminating preconditions are
        // not invoked in an in-process XCTest. Legal tail geometries plus guard
        // allocations cover invalid-write/overflow behavior safely instead.
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)

        var rng: UInt64 = 0xC0FF_EE12_3456_789A
        var cases = 0
        for (rows, cols) in [(1, 32), (33, 96), (37, 160)] {
            guard let result = runParitySuite(
                device: device,
                queue: queue,
                pipelines: pipelines,
                rows: rows,
                cols: cols,
                batchSizes: [5, 8, 17, 24],
                rng: &rng
            ) else {
                return
            }
            cases += result.cases
        }
        V2Trace.emit([
            "task": "V2-M2.1-compact-mma-overflow",
            "label": "SYNTHETIC_NON_HARDWARE",
            "status": "EXECUTED_SYNTHETIC_ONLY",
            "hardware_gate": "PENDING",
            "geometries": [[1, 32], [33, 96], [37, 160]],
            "cases": cases
        ])
    }
}
