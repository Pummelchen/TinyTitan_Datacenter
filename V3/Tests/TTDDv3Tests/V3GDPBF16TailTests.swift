import Foundation
import Metal
import MetalBackendV2
@testable import TTDDv3
import XCTest

final class V3GDPBF16TailTests: XCTestCase {
    private struct AuxBF16LinearParams {
        var rows: UInt32
        var cols: UInt32
        var batchM: UInt32
    }

    private static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 { return UInt16((bits >> 16) | 0x0040) }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    func testFusedBF16TailMatchesSeparateBF16Linear() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [Q8G32LinearShaders.source]
        )
        let lin = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        let aux = try V2RunnerAuxPipelines(device: device)
        let cols = 512
        let groups = cols / 32
        let sliceRows = [32, 32]
        let tailRows0 = 6
        let tailRows1 = 18
        let sliceStride = 32_768
        let q0 = 0, s0 = 16_384
        let q1 = sliceStride, s1 = sliceStride + 16_384
        let w0Off = 65_536
        let w1Off = 81_920
        let ySlice0 = 0
        let ySlice1 = 1_024
        let yDecay = 2_048
        let yBeta = 4_096
        let outLen = 8_192

        for batchM in [1, 2, 4] {
            var rng: UInt32 = 0xCAFE_1234 &+ UInt32(batchM * 17)
            func nextU32() -> UInt32 { rng = rng &* 1_664_525 &+ 1_013_904_223; return rng }
            var weights = [UInt8](repeating: 0, count: 131_072)
            for i in 0..<weights.count { weights[i] = UInt8(truncatingIfNeeded: nextU32()) }
            // Valid finite BF16 scales for Q8 rows.
            for (qOff, sOff, rows) in [(q0, s0, sliceRows[0]), (q1, s1, sliceRows[1])] {
                _ = qOff
                for i in 0..<(rows * groups) {
                    let scale = Float16(Float(Int(nextU32() >> 20) % 50 + 1) / 100_000.0).bitPattern
                    let b = sOff + i * 2
                    weights[b] = UInt8(truncatingIfNeeded: scale)
                    weights[b + 1] = UInt8(truncatingIfNeeded: scale >> 8)
                }
            }
            // BF16 tail weights.
            for i in 0..<(tailRows0 * cols) {
                let bf = Self.f32ToBF16(Float(Int(nextU32() >> 16) % 1001 - 500) / 500.0)
                let b = w0Off + i * 2
                weights[b] = UInt8(truncatingIfNeeded: bf)
                weights[b + 1] = UInt8(truncatingIfNeeded: bf >> 8)
            }
            for i in 0..<(tailRows1 * cols) {
                let bf = Self.f32ToBF16(Float(Int(nextU32() >> 16) % 1001 - 500) / 500.0)
                let b = w1Off + i * 2
                weights[b] = UInt8(truncatingIfNeeded: bf)
                weights[b + 1] = UInt8(truncatingIfNeeded: bf >> 8)
            }
            var x = [UInt16](repeating: 0, count: batchM * cols)
            for i in 0..<x.count {
                x[i] = Self.f32ToBF16(Float(Int(nextU32() >> 16) % 2001 - 1000) / 500.0)
            }
            let weightsBuf = device.makeBuffer(bytes: weights, length: weights.count, options: .storageModeShared)!
            let xBuf = device.makeBuffer(bytes: x, length: x.count * 2, options: .storageModeShared)!
            let outOld = device.makeBuffer(length: outLen, options: .storageModeShared)!
            let outNew = device.makeBuffer(length: outLen, options: .storageModeShared)!
            memset(outOld.contents(), 0, outLen)
            memset(outNew.contents(), 0, outLen)
            let slices = [
                Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: q0, scalesOffset: s0, yOffset: ySlice0, rows: sliceRows[0]),
                Q8G32LinearPipelines.FusedProjectionSlice(qsOffset: q1, scalesOffset: s1, yOffset: ySlice1, rows: sliceRows[1]),
            ]
            let tail = Q8G32LinearPipelines.BF16Tail(
                w0Offset: w0Off, rows0: tailRows0, y0Offset: yDecay,
                w1Offset: w1Off, rows1: tailRows1, y1Offset: yBeta
            )

            let cbOld = queue.makeCommandBuffer()!
            let encOld = cbOld.makeComputeCommandEncoder()!
            let handledOld = lin.encodeFusedMultiLinear(
                encoder: encOld, weightsBuf: weightsBuf, xBuf: xBuf, xOffset: 0,
                yBuf: outOld, cols: cols, batchM: batchM, slices: slices, bf16Tail: nil
            )
            XCTAssertFalse(handledOld)
            var p0 = AuxBF16LinearParams(rows: UInt32(tailRows0), cols: UInt32(cols), batchM: UInt32(batchM))
            encOld.setComputePipelineState(aux.bf16LinearPSO)
            encOld.setBuffer(weightsBuf, offset: w0Off, index: 0)
            encOld.setBuffer(xBuf, offset: 0, index: 1)
            encOld.setBuffer(outOld, offset: yDecay, index: 2)
            encOld.setBytes(&p0, length: MemoryLayout<AuxBF16LinearParams>.stride, index: 3)
            encOld.dispatchThreadgroups(
                MTLSize(width: tailRows0, height: batchM, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            var p1 = AuxBF16LinearParams(rows: UInt32(tailRows1), cols: UInt32(cols), batchM: UInt32(batchM))
            encOld.setComputePipelineState(aux.bf16LinearPSO)
            encOld.setBuffer(weightsBuf, offset: w1Off, index: 0)
            encOld.setBuffer(xBuf, offset: 0, index: 1)
            encOld.setBuffer(outOld, offset: yBeta, index: 2)
            encOld.setBytes(&p1, length: MemoryLayout<AuxBF16LinearParams>.stride, index: 3)
            encOld.dispatchThreadgroups(
                MTLSize(width: tailRows1, height: batchM, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            encOld.endEncoding()
            cbOld.commit(); cbOld.waitUntilCompleted()
            XCTAssertNil(cbOld.error)

            let cbNew = queue.makeCommandBuffer()!
            let encNew = cbNew.makeComputeCommandEncoder()!
            let handledNew = lin.encodeFusedMultiLinear(
                encoder: encNew, weightsBuf: weightsBuf, xBuf: xBuf, xOffset: 0,
                yBuf: outNew, cols: cols, batchM: batchM, slices: slices, bf16Tail: tail
            )
            XCTAssertTrue(handledNew)
            encNew.endEncoding()
            cbNew.commit(); cbNew.waitUntilCompleted()
            XCTAssertNil(cbNew.error)

            XCTAssertEqual(memcmp(outOld.contents(), outNew.contents(), outLen), 0, "tail mismatch M=\(batchM)")
        }
    }
}
