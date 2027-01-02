import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

final class V3CPUShortcutParityTests: XCTestCase {
    private func bf16(_ x: Float) -> UInt16 {
        let bits = x.bitPattern
        let lsb = (bits >> 16) & 1
        return UInt16((bits &+ 0x7FFF &+ lsb) >> 16)
    }

    func testCPUShortcutDownGateAndRouterMatchGPU() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let exec = try V2MacroBlockExecutor(device: device)
        let cols = 3_072
        let latentRows = 768
        let gateRows = 512
        let totalRows = latentRows + gateRows
        let groups = cols / 32
        var rng: UInt32 = 0xC0FFEE11
        func nextFloat() -> Float {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return (Float(Int(rng >> 16) % 2001) - 1000) / 1000.0
        }
        // Random Q8 weights
        let downCount = latentRows * cols
        var downBytes = [Int8](repeating: 0, count: downCount)
        for i in 0..<downCount { downBytes[i] = Int8(Int(rng >> 24) % 255 - 127) }
        let downBuf = device.makeBuffer(bytes: downBytes, length: downCount, options: .storageModeShared)!
        var scales = [UInt16](repeating: 0, count: latentRows * groups)
        for i in 0..<scales.count { scales[i] = Float16((abs(nextFloat()) * 0.02) + 0.001).bitPattern }
        let scaleBuf = device.makeBuffer(bytes: scales, length: scales.count * 2, options: .storageModeShared)!
        var gate = [UInt16](repeating: 0, count: gateRows * cols)
        for i in 0..<gate.count { gate[i] = bf16(nextFloat()) }
        let gateBuf = device.makeBuffer(bytes: gate, length: gate.count * 2, options: .storageModeShared)!
        var bias = [Float](repeating: 0, count: 512)
        for i in 0..<512 { bias[i] = nextFloat() * 0.5 }
        let biasBuf = device.makeBuffer(bytes: bias, length: bias.count * 4, options: .storageModeShared)!

        for M in [1, 2, 4] {
            var xSc = [UInt16](repeating: 0, count: M * cols)
            for i in 0..<xSc.count { xSc[i] = bf16(nextFloat()) }
            let xBuf = device.makeBuffer(bytes: xSc, length: xSc.count * 2, options: .storageModeShared)!
            let zGpu = device.makeBuffer(length: M * latentRows * 2, options: .storageModeShared)!
            let logitsGpu = device.makeBuffer(length: M * gateRows * 4, options: .storageModeShared)!
            let idsGpu = device.makeBuffer(length: M * 10 * 2, options: .storageModeShared)!
            let wtsGpu = device.makeBuffer(length: M * 10 * 4, options: .storageModeShared)!

            // GPU shortcut + routerTopK
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            var params = Q8G32LinearShaders.ShortcutEntryParams(batchM: M, hiddenCols: cols, latentRows: latentRows, gateRows: gateRows)
            enc.setComputePipelineState(exec.linearPipelines.shortcutDownAndGatePSO)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(downBuf, offset: 0, index: 1)
            enc.setBuffer(scaleBuf, offset: 0, index: 2)
            enc.setBuffer(gateBuf, offset: 0, index: 3)
            enc.setBuffer(zGpu, offset: 0, index: 4)
            enc.setBuffer(logitsGpu, offset: 0, index: 5)
            enc.setBytes(&params, length: MemoryLayout<Q8G32LinearShaders.ShortcutEntryParams>.stride, index: 6)
            enc.dispatchThreadgroups(MTLSize(width: (totalRows + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            let enc2 = cb.makeComputeCommandEncoder()!
            var m32 = UInt32(M)
            enc2.setComputePipelineState(exec.linearPipelines.routerTopK10PSO)
            enc2.setBuffer(logitsGpu, offset: 0, index: 0)
            enc2.setBuffer(biasBuf, offset: 0, index: 1)
            enc2.setBuffer(idsGpu, offset: 0, index: 2)
            enc2.setBuffer(wtsGpu, offset: 0, index: 3)
            enc2.setBytes(&m32, length: 4, index: 4)
            enc2.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc2.endEncoding()
            cb.commit(); cb.waitUntilCompleted()

            // CPU shortcut + routerTopK
            let zCpu = device.makeBuffer(length: M * latentRows * 2, options: .storageModeShared)!
            let logitsCpu = device.makeBuffer(length: M * gateRows * 4, options: .storageModeShared)!
            let idsCpu = device.makeBuffer(length: M * 10 * 2, options: .storageModeShared)!
            let wtsCpu = device.makeBuffer(length: M * 10 * 4, options: .storageModeShared)!
            let xP = xBuf.contents().assumingMemoryBound(to: UInt16.self)
            let dP = downBuf.contents().assumingMemoryBound(to: Int8.self)
            let sP = scaleBuf.contents().assumingMemoryBound(to: UInt16.self)
            let gP = gateBuf.contents().assumingMemoryBound(to: UInt16.self)
            let zP = zCpu.contents().assumingMemoryBound(to: UInt16.self)
            let lP = logitsCpu.contents().assumingMemoryBound(to: Float.self)
            let t0 = V2Trace.continuousTimeMicroseconds()
            DispatchQueue.concurrentPerform(iterations: 4) { part in
                let r0 = totalRows * part / 4
                let r1 = totalRows * (part + 1) / 4
                ttddCPUShortcutDownGateRows(xP, dP, sP, gP, zP, lP, Int32(M), Int32(latentRows), Int32(gateRows), Int32(cols), Int32(r0), Int32(r1))
            }
            let tMid = V2Trace.continuousTimeMicroseconds()
            ttddCPURouterTopK10(lP, biasBuf.contents().assumingMemoryBound(to: Float.self), idsCpu.contents().assumingMemoryBound(to: UInt16.self), wtsCpu.contents().assumingMemoryBound(to: Float.self), Int32(M))
            let t1 = V2Trace.continuousTimeMicroseconds()
            print("V3-CPU-SHORTCUT-M4-TIME M=\(M) down_gate_us=\(tMid - t0) router_us=\(t1 - tMid)")

            let zg = zGpu.contents().assumingMemoryBound(to: UInt16.self)
            let zc = zCpu.contents().assumingMemoryBound(to: UInt16.self)
            var zDiff = 0
            for i in 0..<(M * latentRows) where zg[i] != zc[i] { zDiff += 1; if zDiff == 1 { print("Z diff M=\(M) i=\(i) gpu=\(zg[i]) cpu=\(zc[i])") } }
            let lg = logitsGpu.contents().assumingMemoryBound(to: Float.self)
            let lc = logitsCpu.contents().assumingMemoryBound(to: Float.self)
            var lDiff = 0
            for i in 0..<(M * gateRows) where lg[i].bitPattern != lc[i].bitPattern { lDiff += 1; if lDiff == 1 { print("LOGIT diff M=\(M) i=\(i) gpu=\(lg[i]) cpu=\(lc[i])") } }
            let ig = idsGpu.contents().assumingMemoryBound(to: UInt16.self)
            let ic = idsCpu.contents().assumingMemoryBound(to: UInt16.self)
            var idDiff = 0
            for i in 0..<(M * 10) where ig[i] != ic[i] { idDiff += 1; if idDiff == 1 { print("ID diff M=\(M) i=\(i) gpu=\(ig[i]) cpu=\(ic[i])") } }
            let wg = wtsGpu.contents().assumingMemoryBound(to: Float.self)
            let wc = wtsCpu.contents().assumingMemoryBound(to: Float.self)
            var wDiff = 0
            for i in 0..<(M * 10) where wg[i].bitPattern != wc[i].bitPattern { wDiff += 1; if wDiff == 1 { print("WT diff M=\(M) i=\(i) gpu=\(wg[i]) cpu=\(wc[i])") } }
            print("V3-CPU-SHORTCUT M=\(M) zDiff=\(zDiff) logitDiff=\(lDiff) idDiff=\(idDiff) wtDiff=\(wDiff)")
            XCTAssertEqual(zDiff, 0)
            XCTAssertEqual(lDiff, 0)
            XCTAssertEqual(idDiff, 0)
            XCTAssertEqual(wDiff, 0)

            // Fast preconverted-xf pairwise-add NEON path must be bit-exact with the legacy path.
            let xf = UnsafeMutablePointer<Float>.allocate(capacity: M * cols)
            xf.initialize(repeating: 0, count: M * cols)
            ttddCPUShortcutPrepX(xP, xf, Int32(M), Int32(cols))
            let zFast = device.makeBuffer(length: M * latentRows * 2, options: .storageModeShared)!
            let logitsFast = device.makeBuffer(length: M * gateRows * 4, options: .storageModeShared)!
            let zfP = zFast.contents().assumingMemoryBound(to: UInt16.self)
            let lfP = logitsFast.contents().assumingMemoryBound(to: Float.self)
            let tf0 = V2Trace.continuousTimeMicroseconds()
            DispatchQueue.concurrentPerform(iterations: 4) { part in
                let r0 = totalRows * part / 4
                let r1 = totalRows * (part + 1) / 4
                ttddCPUShortcutDownGateRowsPre(xf, dP, sP, gP, zfP, lfP, Int32(M), Int32(latentRows), Int32(gateRows), Int32(cols), Int32(r0), Int32(r1))
            }
            let tf1 = V2Trace.continuousTimeMicroseconds()
            print("V3-CPU-SHORTCUT-FAST-TIME M=\(M) down_gate_us=\(tf1 - tf0)")
            var fastZDiff = 0
            for i in 0..<(M * latentRows) where zc[i] != zfP[i] { fastZDiff += 1 }
            var fastLDiff = 0
            for i in 0..<(M * gateRows) where lc[i].bitPattern != lfP[i].bitPattern { fastLDiff += 1 }
            print("V3-CPU-SHORTCUT-FAST M=\(M) zDiff=\(fastZDiff) logitDiff=\(fastLDiff)")
            XCTAssertEqual(fastZDiff, 0)
            XCTAssertEqual(fastLDiff, 0)

            // Persistent P+E-core row-stealing worker pool (`V3-IDEA-33`) must also be 100% bit-exact!
            if let pool = ttddShortcutPoolCreate(2, 2) {
                defer { ttddShortcutPoolDestroy(pool) }
                let zPool = device.makeBuffer(length: M * latentRows * 2, options: .storageModeShared)!
                let logitsPool = device.makeBuffer(length: M * gateRows * 4, options: .storageModeShared)!
                let zpP = zPool.contents().assumingMemoryBound(to: UInt16.self)
                let lpP = logitsPool.contents().assumingMemoryBound(to: Float.self)
                let tp0 = V2Trace.continuousTimeMicroseconds()
                ttddShortcutPoolRunSync(
                    pool, nil, xf, dP, sP, gP, zpP, lpP,
                    Int32(M), Int32(latentRows), Int32(gateRows), Int32(cols),
                    Int32(latentRows), Int32(totalRows), 32, 1
                )
                ttddShortcutPoolSubmitAsync(
                    pool, nil, xf, dP, sP, gP, zpP, lpP,
                    Int32(M), Int32(latentRows), Int32(gateRows), Int32(cols),
                    0, Int32(latentRows), 32
                )
                ttddShortcutPoolWaitAsync(pool)
                let tp1 = V2Trace.continuousTimeMicroseconds()
                print("V3-CPU-SHORTCUT-POOL-TIME M=\(M) down_gate_us=\(tp1 - tp0)")
                var poolZDiff = 0
                for i in 0..<(M * latentRows) where zc[i] != zpP[i] { poolZDiff += 1 }
                var poolLDiff = 0
                for i in 0..<(M * gateRows) where lc[i].bitPattern != lpP[i].bitPattern { poolLDiff += 1 }
                XCTAssertEqual(poolZDiff, 0)
                XCTAssertEqual(poolLDiff, 0)
            }
            xf.deinitialize(count: M * cols)
            xf.deallocate()
        }
    }

    func testCPUBF16LinearAndSharedQ8GemvMatchGPU() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let exec = try V2MacroBlockExecutor(device: device)
        let lib = try device.makeLibrary(
            source: V2ShaderLibrary.bootstrapSource + "\n" + """
            struct V2AuxBF16LinearParams { uint rows; uint cols; uint batchM; };
            kernel void v2_aux_bf16_linear_test(
                device const ushort* weightsBF16 [[buffer(0)]],
                device const ushort* xBF16 [[buffer(1)]],
                device ushort* yBF16 [[buffer(2)]],
                constant V2AuxBF16LinearParams& p [[buffer(3)]],
                uint2 tgid [[threadgroup_position_in_grid]],
                uint lane [[thread_index_in_threadgroup]]
            ) {
                const uint row = tgid.x;
                const uint m = tgid.y;
                if (row >= p.rows || m >= p.batchM || lane >= 32u) return;
                device const ushort* wRow = weightsBF16 + ulong(row) * ulong(p.cols);
                device const ushort* xRow = xBF16 + ulong(m) * ulong(p.cols);
                float acc = 0.0f;
                for (uint c = lane * 4u; c + 4u <= p.cols; c += 128u) {
                    const float4 w4 = v2_bf16x4_to_f32(*(device const ulong*)(wRow + c));
                    const float4 x4 = v2_bf16x4_to_f32(*(device const ulong*)(xRow + c));
                    acc = fma(w4.x, x4.x, acc);
                    acc = fma(w4.y, x4.y, acc);
                    acc = fma(w4.z, x4.z, acc);
                    acc = fma(w4.w, x4.w, acc);
                }
                acc = simd_sum(acc);
                if (lane == 0u) yBF16[ulong(m) * ulong(p.rows) + ulong(row)] = v2_f32_to_bf16_rne(acc);
            }
            """,
            options: nil
        )
        let bfPSO = try device.makeComputePipelineState(function: lib.makeFunction(name: "v2_aux_bf16_linear_test")!)
        var rng: UInt32 = 0x5EED1234
        func nextF() -> Float {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return (Float(Int(rng >> 16) % 2001) - 1000) / 1000.0
        }
        let cols = 3_072
        let bfRows = 18
        var wBF = [UInt16](repeating: 0, count: bfRows * cols)
        for i in 0..<wBF.count { wBF[i] = bf16(nextF() * 0.25) }
        let wBFBuf = device.makeBuffer(bytes: wBF, length: wBF.count * 2, options: .storageModeShared)!

        let qRows = 256
        let groups = cols / 32
        var qBytes = [Int8](repeating: 0, count: qRows * cols)
        for i in 0..<qBytes.count {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            qBytes[i] = Int8(Int(rng >> 24) % 255 - 127)
        }
        let qBuf = device.makeBuffer(bytes: qBytes, length: qBytes.count, options: .storageModeShared)!
        var qScales = [UInt16](repeating: 0, count: qRows * groups)
        for i in 0..<qScales.count { qScales[i] = Float16(abs(nextF()) * 0.02 + 0.001).bitPattern }
        let qScBuf = device.makeBuffer(bytes: qScales, length: qScales.count * 2, options: .storageModeShared)!

        for M in [1, 2, 4] {
            var x = [UInt16](repeating: 0, count: M * cols)
            for i in 0..<x.count { x[i] = bf16(nextF()) }
            let xBuf = device.makeBuffer(bytes: x, length: x.count * 2, options: .storageModeShared)!
            let yBFGpu = device.makeBuffer(length: M * bfRows * 2, options: .storageModeShared)!
            let yBFCpu = device.makeBuffer(length: M * bfRows * 2, options: .storageModeShared)!

            struct BFP { var rows: UInt32; var cols: UInt32; var batchM: UInt32 }
            var bfp = BFP(rows: UInt32(bfRows), cols: UInt32(cols), batchM: UInt32(M))
            let cb = queue.makeCommandBuffer()!
            let enc = cb.makeComputeCommandEncoder()!
            enc.setComputePipelineState(bfPSO)
            enc.setBuffer(wBFBuf, offset: 0, index: 0)
            enc.setBuffer(xBuf, offset: 0, index: 1)
            enc.setBuffer(yBFGpu, offset: 0, index: 2)
            enc.setBytes(&bfp, length: MemoryLayout<BFP>.stride, index: 3)
            enc.dispatchThreadgroups(MTLSize(width: bfRows, height: M, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            let yQGpu = device.makeBuffer(length: M * qRows * 2, options: .storageModeShared)!
            let yQCpu = device.makeBuffer(length: M * qRows * 2, options: .storageModeShared)!
            var lp = Q8G32LinearShaders.LinearParams(rows: qRows, cols: cols, batchM: M, activation: .tanhClampedSqReLU)
            enc.setComputePipelineState(M == 1 ? exec.linearPipelines.gemvM1PSO : exec.linearPipelines.gemvM1To4PSO)
            enc.setBuffer(qBuf, offset: 0, index: 0)
            enc.setBuffer(qScBuf, offset: 0, index: 1)
            enc.setBuffer(xBuf, offset: 0, index: 2)
            enc.setBuffer(yQGpu, offset: 0, index: 3)
            enc.setBytes(&lp, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
            enc.dispatchThreadgroups(MTLSize(width: (qRows + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            enc.endEncoding()
            cb.commit(); cb.waitUntilCompleted()

            ttddCPUBF16Linear(
                wBFBuf.contents().assumingMemoryBound(to: UInt16.self),
                xBuf.contents().assumingMemoryBound(to: UInt16.self),
                yBFCpu.contents().assumingMemoryBound(to: UInt16.self),
                Int32(bfRows), Int32(cols), Int32(M)
            )
            ttddCPUQ8GemvExactBF16(
                qBuf.contents().assumingMemoryBound(to: Int8.self),
                qScBuf.contents().assumingMemoryBound(to: UInt16.self),
                xBuf.contents().assumingMemoryBound(to: UInt16.self),
                yQCpu.contents().assumingMemoryBound(to: UInt16.self),
                Int32(qRows), Int32(cols), Int32(M), 1, 0, Int32(qRows)
            )

            let bg = yBFGpu.contents().assumingMemoryBound(to: UInt16.self)
            let bc = yBFCpu.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<(M * bfRows) {
                XCTAssertEqual(bg[i], bc[i], "bf16_linear mismatch M=\(M) i=\(i)")
            }
            var qAct0Diff = 0
            let yQGpu0 = device.makeBuffer(length: M * qRows * 2, options: .storageModeShared)!
            let yQCpu0 = device.makeBuffer(length: M * qRows * 2, options: .storageModeShared)!
            do {
                let cb0 = queue.makeCommandBuffer()!
                let enc0 = cb0.makeComputeCommandEncoder()!
                var lp0 = Q8G32LinearShaders.LinearParams(rows: qRows, cols: cols, batchM: M, activation: .none)
                enc0.setComputePipelineState(M == 1 ? exec.linearPipelines.gemvM1PSO : exec.linearPipelines.gemvM1To4PSO)
                enc0.setBuffer(qBuf, offset: 0, index: 0)
                enc0.setBuffer(qScBuf, offset: 0, index: 1)
                enc0.setBuffer(xBuf, offset: 0, index: 2)
                enc0.setBuffer(yQGpu0, offset: 0, index: 3)
                enc0.setBytes(&lp0, length: MemoryLayout<Q8G32LinearShaders.LinearParams>.stride, index: 4)
                enc0.dispatchThreadgroups(MTLSize(width: (qRows + 7) / 8, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                enc0.endEncoding()
                cb0.commit(); cb0.waitUntilCompleted()
                ttddCPUQ8GemvExactBF16(
                    qBuf.contents().assumingMemoryBound(to: Int8.self),
                    qScBuf.contents().assumingMemoryBound(to: UInt16.self),
                    xBuf.contents().assumingMemoryBound(to: UInt16.self),
                    yQCpu0.contents().assumingMemoryBound(to: UInt16.self),
                    Int32(qRows), Int32(cols), Int32(M), 0, 0, Int32(qRows)
                )
                let g0 = yQGpu0.contents().assumingMemoryBound(to: UInt16.self)
                let c0 = yQCpu0.contents().assumingMemoryBound(to: UInt16.self)
                for i in 0..<(M * qRows) where g0[i] != c0[i] { qAct0Diff += 1 }
            }
            let qg = yQGpu.contents().assumingMemoryBound(to: UInt16.self)
            let qc = yQCpu.contents().assumingMemoryBound(to: UInt16.self)
            var qMaxUlp = 0
            for i in 0..<(M * qRows) {
                let d = abs(Int(qg[i]) - Int(qc[i]))
                if d > qMaxUlp { qMaxUlp = d }
            }
            print("V3-CPU-RT03-PARITY M=\(M) bf16Diff=0 q8LinearDiff=\(qAct0Diff) q8SqReluMaxBF16Ulp=\(qMaxUlp)")
            XCTAssertEqual(qAct0Diff, 0)
            XCTAssertLessThanOrEqual(qMaxUlp, 1)
        }
    }
}
