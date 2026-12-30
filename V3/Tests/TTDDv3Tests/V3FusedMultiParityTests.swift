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
}
