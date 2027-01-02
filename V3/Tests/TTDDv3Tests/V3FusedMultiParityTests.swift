import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

final class V3FusedMultiParityTests: XCTestCase {
    func testFusedMultiGemvMatchesSeparateLinearM1() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let exec = try V2MacroBlockExecutor(device: device)
        let cols = 3_072
        let rowsList = [768, 2_304, 1_152, 384]
        let totalRows = rowsList.reduce(0, +)
        let groups = cols / 32
        var rng: UInt32 = 0x1234567
        func nextByte() -> Int8 { rng = rng &* 1_664_525 &+ 1_013_904_223; return Int8(Int(rng >> 24) - 128) }
        func nextScale() -> UInt16 {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            return Float16(Float(Int(rng >> 20) % 1000 + 1) / 100_000.0).bitPattern
        }
        var weight = [Int8](repeating: 0, count: totalRows * cols)
        for i in 0..<weight.count { weight[i] = nextByte() }
        var scales = [UInt16](repeating: 0, count: totalRows * groups)
        for i in 0..<scales.count { scales[i] = nextScale() }
        // Pack Q8 matrix in separate [qs | scales] regions for encodeLinear slices.
        // simpler: place each tensor in its own buffer via separate offsets using rowStart tracking
        var rowStart = 0
        var qOffsets: [Int] = []
        var scOffsets2: [Int] = []
        var baseCursor = 0
        var data = [UInt8]()
        var scData = [UInt16]()
        for r in rowsList {
            qOffsets.append(baseCursor)
            data.append(contentsOf: weight[(rowStart * cols)..<((rowStart + r) * cols)].map { UInt8(bitPattern: $0) })
            baseCursor += r * cols
            // align scales 4
            while baseCursor % 4 != 0 { data.append(0); baseCursor += 1 }
            scOffsets2.append(baseCursor)
            scData.append(contentsOf: scales[(rowStart * groups)..<((rowStart + r) * groups)])
            data.append(contentsOf: scData[(scData.count - r * groups)..<scData.count].withUnsafeBytes { Array($0) })
            baseCursor += r * groups * 2
            rowStart += r
        }
        let combined = device.makeBuffer(bytes: data, length: data.count, options: .storageModeShared)!
        let M = 1
        var x = [UInt16](repeating: 0, count: M * cols)
        for i in 0..<x.count {
            rng = rng &* 1_664_525 &+ 1_013_904_223
            let v = Float(Int(rng >> 16) % 2001 - 1000) / 500.0
            x[i] = Float16(v).bitPattern
        }
        let xBuf = device.makeBuffer(bytes: x, length: x.count * 2, options: .storageModeShared)!
        let outMulti = device.makeBuffer(length: totalRows * M * 2, options: .storageModeShared)!
        let outRef = device.makeBuffer(length: totalRows * M * 2, options: .storageModeShared)!

        let cb = queue.makeCommandBuffer()!
        let enc = cb.makeComputeCommandEncoder()!
        // multi4 fused uses one tensor base buffer with qs/scales contiguous like encodeLinear layout expectations:
        // build a single buffer where each slice's qs/scales live at qOffsets/scOffsets2 in `data`
        // Note encodeFusedMultiLinear expects weightsBuf+qsOffset and weightsBuf+scalesOffset; packed `data` has both.
        let slices = [
            Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: qOffsets[0], scalesOffset: scOffsets2[0], yOffset: 0, rows: rowsList[0]),
            Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: qOffsets[1], scalesOffset: scOffsets2[1], yOffset: rowsList[0] * M * 2, rows: rowsList[1]),
            Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: qOffsets[2], scalesOffset: scOffsets2[2], yOffset: (rowsList[0] + rowsList[1]) * M * 2, rows: rowsList[2]),
            Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: qOffsets[3], scalesOffset: scOffsets2[3], yOffset: (rowsList[0] + rowsList[1] + rowsList[2]) * M * 2, rows: rowsList[3]),
        ]
        // encodeFusedMultiLinear writes each slice's output into outBase+outOff; outMulti base offset 0.
        exec.linearPipelines.encodeFusedMultiLinear(
            encoder: enc, weightsBuf: combined, xBuf: xBuf, xOffset: 0,
            yBuf: outMulti, cols: cols, batchM: M, slices: slices
        )
        // Reference: one linear per slice into outRef at same offsets
        var yOff = 0
        for i in 0..<rowsList.count {
            exec.linearPipelines.encodeLinear(
                encoder: enc, weightsBuf: combined,
                qsOffset: qOffsets[i], scalesOffset: scOffsets2[i],
                xBuf: xBuf, xOffset: 0, yBuf: outRef, yOffset: yOff,
                rows: rowsList[i], cols: cols, batchM: M
            )
            yOff += rowsList[i] * M * 2
        }
        enc.endEncoding()
        cb.commit(); cb.waitUntilCompleted()
        let a = outMulti.contents().assumingMemoryBound(to: UInt16.self)
        let b = outRef.contents().assumingMemoryBound(to: UInt16.self)
        var maxAbs: Float = 0
        var diffCount = 0
        var sumAbs: Double = 0
        for i in 0..<(totalRows * M) {
            let fa = Float(Float16(bitPattern: a[i]))
            let fb = Float(Float16(bitPattern: b[i]))
            let d = abs(fa - fb)
            if d > maxAbs { maxAbs = d }
            if a[i] != b[i] { diffCount += 1 }
            sumAbs += Double(d)
        }
        print("V3-FUSED-MULTI-PARITY M=\(M) diff=\(diffCount)/\(totalRows) maxAbs=\(maxAbs) meanAbs=\(sumAbs / Double(totalRows))")
        XCTAssertLessThan(maxAbs, 0.02)
    }

    func testRoutedNormPreshardUpAddBitExactParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device, extraSources: [Q8G32LinearShaders.source])
        let old = ProcessInfo.processInfo.environment["TTDD_V3_ROUTED_UPADD_PRENORM"]
        let oldNB = ProcessInfo.processInfo.environment["TTDD_V3_UPADD_NO_BARRIER"]
        setenv("TTDD_V3_ROUTED_UPADD_PRENORM", "0", 1)
        let basePipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        setenv("TTDD_V3_ROUTED_UPADD_PRENORM", "1", 1)
        setenv("TTDD_V3_UPADD_NO_BARRIER", "0", 1)
        let prenormPipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        setenv("TTDD_V3_UPADD_NO_BARRIER", "1", 1)
        let noBarPipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        if let old { setenv("TTDD_V3_ROUTED_UPADD_PRENORM", old, 1) } else { unsetenv("TTDD_V3_ROUTED_UPADD_PRENORM") }
        if let oldNB { setenv("TTDD_V3_UPADD_NO_BARRIER", oldNB, 1) } else { unsetenv("TTDD_V3_UPADD_NO_BARRIER") }

        let rows = 3_072
        let cols = 192
        let groups = cols / 32
        var rng: UInt32 = 0x9E37_79B9
        func nextU32() -> UInt32 { rng = rng &* 1_664_525 &+ 1_013_904_223; return rng }
        func f32ToBF16(_ v: Float) -> UInt16 {
            let bits = v.bitPattern
            let lsb = (bits >> 16) & 1
            return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
        }
        var qs = [UInt8](repeating: 0, count: rows * cols)
        for i in 0..<qs.count { qs[i] = UInt8(truncatingIfNeeded: Int(nextU32() >> 24) - 128) }
        var scales = [UInt16](repeating: 0, count: rows * groups)
        for i in 0..<scales.count { scales[i] = Float16(Float(Int(nextU32() >> 20) % 900 + 100) / 100_000.0).bitPattern }
        let qsBytes = qs
        let scOffset = (qsBytes.count + 15) & ~15
        var packed = [UInt8](repeating: 0, count: scOffset + scales.count * 2)
        packed.replaceSubrange(0..<qsBytes.count, with: qsBytes)
        scales.withUnsafeBytes { raw in
            packed.replaceSubrange(scOffset..<(scOffset + raw.count), with: raw)
        }
        let weightsBuf = device.makeBuffer(bytes: packed, length: packed.count, options: .storageModeShared)!

        var normW = [UInt16](repeating: 0, count: 768)
        for i in 0..<768 { normW[i] = f32ToBF16(0.5 + Float(Int(nextU32() >> 24)) / 256.0) }
        let normBuf = device.makeBuffer(bytes: normW, length: 768 * 2, options: .storageModeShared)!

        for batchM in 1...4 {
            var latent = [UInt16](repeating: 0, count: batchM * 768)
            for i in 0..<latent.count {
                let v = Float(Int(nextU32() >> 16) % 2001 - 1000) / 500.0
                latent[i] = f32ToBF16(v)
            }
            var initOut = [UInt16](repeating: 0, count: batchM * rows)
            for i in 0..<initOut.count { initOut[i] = f32ToBF16(Float(Int(nextU32() >> 20) % 200 - 100) / 100.0) }
            let latentBuf = device.makeBuffer(bytes: latent, length: latent.count * 2, options: .storageModeShared)!
            let outBase = device.makeBuffer(bytes: initOut, length: batchM * rows * 2, options: .storageModeShared)!
            let outPre = device.makeBuffer(bytes: initOut, length: batchM * rows * 2, options: .storageModeShared)!
            let outU4 = device.makeBuffer(bytes: initOut, length: batchM * rows * 2, options: .storageModeShared)!
            let normShard = device.makeBuffer(length: batchM * 192 * 2, options: .storageModeShared)!

            for rank in 0..<4 {
                if batchM == 4 { setenv("TTDD_V3_UPADD_GEMV", "1", 1) }
                let bPipe = batchM == 4 ? try Q8G32LinearPipelines(shaderLibrary: shaderLib) : basePipelines
                func resetOut(_ out: MTLBuffer) {
                    initOut.withUnsafeBytes { raw in
                        out.contents().copyMemory(from: raw.baseAddress!, byteCount: raw.count)
                    }
                }
                func run(_ pipelines: Q8G32LinearPipelines, _ out: MTLBuffer, _ usePrenorm: Bool) {
                    resetOut(out)
                    let cb = queue.makeCommandBuffer()!
                    let enc = cb.makeComputeCommandEncoder()!
                    pipelines.encodeRoutedNormShardedUpAdd(
                        encoder: enc,
                        routedLatentBuf: latentBuf, routedLatentOffset: 0,
                        latentNormBuf: normBuf, latentNormOffset: 0,
                        upWeightsBuf: weightsBuf, upQsOffset: 0, upScalesOffset: scOffset,
                        sharedOutBuf: out, sharedOutOffset: 0,
                        batchM: batchM, rankIndex: rank,
                        normShardBuf: usePrenorm ? normShard : nil, normShardOffset: 0
                    )
                    enc.endEncoding()
                    cb.commit(); cb.waitUntilCompleted()
                    XCTAssertNil(cb.error)
                }
                if batchM == 4 {
                    setenv("TTDD_V3_ROUTED_UPADD_PRENORM", "0", 1)
                    let bp4 = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
                    setenv("TTDD_V3_ROUTED_UPADD_PRENORM", "1", 1)
                    setenv("TTDD_V3_UPADD_NO_BARRIER", "0", 1)
                    let pp4 = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
                    setenv("TTDD_V3_UPADD_NO_BARRIER", "1", 1)
                    let nbp4 = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
                    unsetenv("TTDD_V3_UPADD_GEMV")
                    unsetenv("TTDD_V3_ROUTED_UPADD_PRENORM")
                    unsetenv("TTDD_V3_UPADD_NO_BARRIER")
                    _ = bPipe
                    run(bp4, outBase, false)
                    run(pp4, outPre, true)
                    run(nbp4, outU4, true)
                } else {
                    run(basePipelines, outBase, false)
                    run(prenormPipelines, outPre, true)
                    run(noBarPipelines, outU4, true)
                }
                let a = outBase.contents().assumingMemoryBound(to: UInt16.self)
                let b = outPre.contents().assumingMemoryBound(to: UInt16.self)
                let c = outU4.contents().assumingMemoryBound(to: UInt16.self)
                var diffs = 0
                var diffsNB = 0
                for i in 0..<(batchM * rows) {
                    if a[i] != b[i] { diffs += 1 }
                    if a[i] != c[i] { diffsNB += 1 }
                }
                XCTAssertEqual(diffs, 0, "prenorm mismatch M=\(batchM) rank=\(rank)")
                XCTAssertEqual(diffsNB, 0, "nobarrier prenorm mismatch M=\(batchM) rank=\(rank)")
            }
        }
    }
}
