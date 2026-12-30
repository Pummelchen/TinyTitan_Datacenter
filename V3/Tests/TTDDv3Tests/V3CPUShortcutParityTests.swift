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
            xf.deinitialize(count: M * cols)
            xf.deallocate()
        }
    }
}
