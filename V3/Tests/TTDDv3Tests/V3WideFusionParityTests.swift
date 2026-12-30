import Foundation
import Metal
import TTDDv3
import XCTest

final class V3WideFusionParityTests: XCTestCase {
    private func bf16(_ x: Float) -> UInt16 {
        let bits = x.bitPattern
        let lsb = (bits >> 16) & 1
        return UInt16((bits &+ 0x7FFF &+ lsb) >> 16)
    }
    private func f32(_ b: UInt16) -> Float { Float(bitPattern: UInt32(b) << 16) }

    func testFusedWideWriteAndTwoReadsMatchesSeparateKernels() throws {
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            throw XCTSkip("Metal unavailable")
        }
        let exec = try V2MacroBlockExecutor(device: device)
        for M in [1, 4] {
            let H = 3_072
            let streamLen = M * 3 * H
            func makeU16(_ count: Int, _ seed: UInt32) -> MTLBuffer {
                let b = device.makeBuffer(length: count * 2, options: .storageModeShared)!
                let p = b.contents().assumingMemoryBound(to: UInt16.self)
                var r = seed
                for i in 0..<count {
                    r = r &* 1_664_525 &+ 1_013_904_223
                    let v = (Float(Int(r >> 16) % 2001) - 1000) / 1000.0
                    p[i] = bf16(v)
                }
                return b
            }
            let baseStreams = makeU16(streamLen, 0x1234)
            let fusedStreams = device.makeBuffer(bytes: baseStreams.contents(), length: streamLen * 2, options: .storageModeShared)!
            let update = makeU16(M * H, 0x5678)
            let logits = makeU16(3 * 8, 0x9999) // write, keep, read0, read1 contiguous 3 each
            let norm0 = makeU16(H, 0x1111)
            let norm1 = makeU16(H, 0x2222)
            let out0 = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!
            let out1 = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!
            let out0Fused = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!
            let out1Fused = device.makeBuffer(length: M * H * 2, options: .storageModeShared)!

            // Old separate path: wideWrite + wideRead0/wideRead1.
            let cb0 = queue.makeCommandBuffer()!
            do {
                let e = cb0.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var maxForget: Float = 0.1
                e.setComputePipelineState(exec.wideWriteInPlacePSO)
                e.setBuffer(baseStreams, offset: 0, index: 0)
                e.setBuffer(update, offset: 0, index: 1)
                e.setBuffer(logits, offset: 0, index: 2)
                e.setBuffer(logits, offset: 3 * 2, index: 3)
                e.setBytes(&tok, length: 4, index: 4)
                e.setBytes(&maxForget, length: 4, index: 5)
                let total = M * H
                e.dispatchThreadgroups(MTLSize(width: (total + 127) / 128, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                e.endEncoding()
            }
            do {
                let e = cb0.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var eps: Float = 1e-5
                e.setComputePipelineState(exec.wideReadPSO)
                e.setBuffer(baseStreams, offset: 0, index: 0)
                e.setBuffer(logits, offset: 6 * 2, index: 1)
                e.setBuffer(norm0, offset: 0, index: 2)
                e.setBuffer(out0, offset: 0, index: 3)
                e.setBytes(&tok, length: 4, index: 4)
                e.setBytes(&eps, length: 4, index: 5)
                e.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.endEncoding()
            }
            do {
                let e = cb0.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var eps: Float = 1e-5
                e.setComputePipelineState(exec.wideReadPSO)
                e.setBuffer(baseStreams, offset: 0, index: 0)
                e.setBuffer(logits, offset: 9 * 2, index: 1)
                e.setBuffer(norm1, offset: 0, index: 2)
                e.setBuffer(out1, offset: 0, index: 3)
                e.setBytes(&tok, length: 4, index: 4)
                e.setBytes(&eps, length: 4, index: 5)
                e.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
                e.endEncoding()
            }
            cb0.commit()
            cb0.waitUntilCompleted()

            // Fused path in one dispatch.
            let cb1 = queue.makeCommandBuffer()!
            do {
                let e = cb1.makeComputeCommandEncoder()!
                var tok = UInt32(M)
                var maxForget: Float = 0.1
                var eps: Float = 1e-5
                var hasSecond: UInt32 = 1
                e.setComputePipelineState(exec.wideWriteReadPSO)
                e.setBuffer(fusedStreams, offset: 0, index: 0)
                e.setBuffer(update, offset: 0, index: 1)
                e.setBuffer(logits, offset: 0, index: 2)
                e.setBuffer(logits, offset: 3 * 2, index: 3)
                e.setBuffer(logits, offset: 6 * 2, index: 4)
                e.setBuffer(norm0, offset: 0, index: 5)
                e.setBuffer(out0Fused, offset: 0, index: 6)
                e.setBuffer(logits, offset: 9 * 2, index: 7)
                e.setBuffer(norm1, offset: 0, index: 8)
                e.setBuffer(out1Fused, offset: 0, index: 9)
                e.setBytes(&tok, length: 4, index: 10)
                e.setBytes(&maxForget, length: 4, index: 11)
                e.setBytes(&eps, length: 4, index: 12)
                e.setBytes(&hasSecond, length: 4, index: 13)
                e.dispatchThreadgroups(MTLSize(width: M, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
                e.endEncoding()
            }
            cb1.commit()
            cb1.waitUntilCompleted()

            let sA = baseStreams.contents().assumingMemoryBound(to: UInt16.self)
            let sB = fusedStreams.contents().assumingMemoryBound(to: UInt16.self)
            for i in 0..<streamLen { XCTAssertEqual(sA[i], sB[i], "stream mismatch M=\(M) i=\(i)") }
            for i in 0..<(M * H) {
                let a0 = out0.contents().assumingMemoryBound(to: UInt16.self)[i]
                let b0 = out0Fused.contents().assumingMemoryBound(to: UInt16.self)[i]
                let a1 = out1.contents().assumingMemoryBound(to: UInt16.self)[i]
                let b1 = out1Fused.contents().assumingMemoryBound(to: UInt16.self)[i]
                if a0 != b0 || a1 != b1 {
                    XCTFail("output mismatch M=\(M) i=\(i) separate=(\(a0),\(a1)) fused=(\(b0),\(b1))")
                    return
                }
            }
        }
    }
}
