import Foundation
import Metal
import Mistral5Nano
import XCTest

final class V3NanoBatch2GEMMParityTests: XCTestCase {
    private static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16(truncatingIfNeeded: (bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    private static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    func testBatch2GEMMFastAndF32XFastBitExactZeroULPAgainstBatch4V2() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let pipelines = try NanoMetalPipelines(device: device)

        // Cover required dimensions + all non-multiple-of-64 and Nano layer edge shapes:
        let shapes: [(rows: Int, cols: Int)] = [
            (3_072, 3_072),
            (1_668, 3_072),
            (4_632, 3_072),
            (384, 3_072),
            (512, 3_072),
            (768, 3_072),
            (1_280, 3_072),
            (3_072, 768),
            (3_072, 384),
            (3_072, 1_024),
            (193, 256),
            (65, 3_072),
            (7, 128),
        ]

        let maxRows = shapes.map(\.rows).max() ?? 4_632
        let maxCols = shapes.map(\.cols).max() ?? 3_072
        let tokensV: Int = 2

        var rng: UInt64 = 0x5EED_CAFE_BEEF_2027
        @inline(__always)
        func nextU32() -> UInt32 {
            rng ^= rng << 13
            rng ^= rng >> 7
            rng ^= rng << 17
            return UInt32(truncatingIfNeeded: rng)
        }

        // Populate deterministic pseudo-random + edge-value BF16 weights and inputs.
        var weights = [UInt16](repeating: 0, count: maxRows * maxCols)
        let edgeValues: [Float] = [
            0.0, -0.0, 1.0, -1.0, 0.5, -0.5, 3.125, -3.125, 1e-4, -1e-4, 16.75, -16.75
        ]
        for i in 0..<weights.count {
            if i < edgeValues.count {
                weights[i] = Self.f32ToBF16(edgeValues[i])
            } else {
                let raw = Float(Int32(bitPattern: nextU32()) % 4096) / 1024.0
                weights[i] = Self.f32ToBF16(raw)
            }
        }

        var xRoundedF32 = [Float](repeating: 0, count: tokensV * maxCols)
        var xExactF32 = [Float](repeating: 0, count: tokensV * maxCols)
        for i in 0..<(tokensV * maxCols) {
            let unrounded: Float
            if i < edgeValues.count {
                unrounded = edgeValues[i] + 1.234567e-3
            } else {
                let mant = Float(Int32(bitPattern: nextU32()) % 65536) / 16384.0
                let fine = Float(Int32(bitPattern: nextU32()) % 1024) * 1.1920929e-7
                unrounded = mant + fine
            }
            xExactF32[i] = unrounded
            xRoundedF32[i] = Self.bf16ToF32(Self.f32ToBF16(unrounded))
        }

        guard let wBuf = device.makeBuffer(
                  bytes: weights,
                  length: weights.count * MemoryLayout<UInt16>.stride,
                  options: .storageModeShared),
              let xRoundedBuf = device.makeBuffer(
                  bytes: xRoundedF32,
                  length: xRoundedF32.count * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let xExactBuf = device.makeBuffer(
                  bytes: xExactF32,
                  length: xExactF32.count * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let yRefFastBuf = device.makeBuffer(
                  length: tokensV * maxRows * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let yCandFastBuf = device.makeBuffer(
                  length: tokensV * maxRows * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let yRefF32XBuf = device.makeBuffer(
                  length: tokensV * maxRows * MemoryLayout<Float>.stride,
                  options: .storageModeShared),
              let yCandF32XBuf = device.makeBuffer(
                  length: tokensV * maxRows * MemoryLayout<Float>.stride,
                  options: .storageModeShared)
        else {
            XCTFail("Failed to allocate Metal test buffers")
            return
        }

        let sentinel: UInt32 = 0x7FC0_DEAD
        func fillSentinel(_ buf: MTLBuffer, count: Int) {
            let ptr = buf.contents().assumingMemoryBound(to: UInt32.self)
            for idx in 0..<count { ptr[idx] = sentinel }
        }

        for (rows, cols) in shapes {
            let outCount = tokensV * rows
            fillSentinel(yRefFastBuf, count: tokensV * maxRows)
            fillSentinel(yCandFastBuf, count: tokensV * maxRows)
            fillSentinel(yRefF32XBuf, count: tokensV * maxRows)
            fillSentinel(yCandF32XBuf, count: tokensV * maxRows)

            var rowsU = UInt32(rows)
            var colsU = UInt32(cols)
            var tokU = UInt32(tokensV)

            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                XCTFail("Failed to create Metal command buffer/encoder")
                return
            }

            // 1. Reference `nano_gemm_bf16_batch4_fast` (V = 2)
            enc.setComputePipelineState(pipelines.gemmBF16Batch4FastPSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xRoundedBuf, offset: 0, index: 1)
            enc.setBuffer(yRefFastBuf, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.setBytes(&tokU, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            // 2. Candidate `nano_gemm_bf16_batch2_fast` (V = 2, 64 rows/TG, 256 threads/TG)
            enc.setComputePipelineState(pipelines.gemmBF16Batch2FastPSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xRoundedBuf, offset: 0, index: 1)
            enc.setBuffer(yCandFastBuf, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            // 3. Reference `nano_gemm_bf16_batch4_f32x_fast` (V = 2)
            enc.setComputePipelineState(pipelines.gemmBF16Batch4F32XFastPSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xExactBuf, offset: 0, index: 1)
            enc.setBuffer(yRefF32XBuf, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.setBytes(&tokU, length: 4, index: 5)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            // 4. Candidate `nano_gemm_bf16_batch2_f32x_fast` (V = 2, 64 rows/TG, 256 threads/TG)
            enc.setComputePipelineState(pipelines.gemmBF16Batch2F32XFastPSO)
            enc.setBuffer(wBuf, offset: 0, index: 0)
            enc.setBuffer(xExactBuf, offset: 0, index: 1)
            enc.setBuffer(yCandF32XBuf, offset: 0, index: 2)
            enc.setBytes(&rowsU, length: 4, index: 3)
            enc.setBytes(&colsU, length: 4, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: (rows + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )

            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertNil(cb.error, "Metal CB error for shape \(rows)x\(cols)")

            let refFast = yRefFastBuf.contents().assumingMemoryBound(to: UInt32.self)
            let candFast = yCandFastBuf.contents().assumingMemoryBound(to: UInt32.self)
            var maxULPDiffFast: UInt32 = 0
            for idx in 0..<outCount {
                let a = refFast[idx]
                let b = candFast[idx]
                let ulp = a >= b ? (a - b) : (b - a)
                if ulp > maxULPDiffFast { maxULPDiffFast = ulp }
            }
            XCTAssertEqual(
                maxULPDiffFast, 0,
                "batch2_fast ULP mismatch (\(maxULPDiffFast)) on shape \(rows)x\(cols)"
            )
            // Guard against out-of-bounds row overwrites past `2 * rows`
            if outCount < tokensV * maxRows {
                XCTAssertEqual(candFast[outCount], sentinel, "batch2_fast OOB write at \(rows)x\(cols)")
            }

            let refF32X = yRefF32XBuf.contents().assumingMemoryBound(to: UInt32.self)
            let candF32X = yCandF32XBuf.contents().assumingMemoryBound(to: UInt32.self)
            var maxULPDiffF32X: UInt32 = 0
            for idx in 0..<outCount {
                let a = refF32X[idx]
                let b = candF32X[idx]
                let ulp = a >= b ? (a - b) : (b - a)
                if ulp > maxULPDiffF32X { maxULPDiffF32X = ulp }
            }
            XCTAssertEqual(
                maxULPDiffF32X, 0,
                "batch2_f32x_fast ULP mismatch (\(maxULPDiffF32X)) on shape \(rows)x\(cols)"
            )
            if outCount < tokensV * maxRows {
                XCTAssertEqual(candF32X[outCount], sentinel, "batch2_f32x_fast OOB write at \(rows)x\(cols)")
            }
        }
    }
}
