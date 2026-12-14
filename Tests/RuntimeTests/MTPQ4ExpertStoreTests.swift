import XCTest
import Metal
@testable import MetalBackend
@testable import Runtime

final class MTPQ4ExpertStoreTests: XCTestCase {
    func testQuantizeAndMetalInlineQ4GEMVMatchesReference() throws {
        let context = try MetalContext()
        let rows = 8
        let cols = 128
        var bf16 = Data(count: rows * cols * 2)
        var refWeights = [Float](repeating: 0, count: rows * cols)
        bf16.withUnsafeMutableBytes { raw in
            let u16 = raw.bindMemory(to: UInt16.self)
            for i in 0..<(rows * cols) {
                let f = Float((i % 19) - 9) * 0.125
                let b = UInt16(f.bitPattern >> 16)
                u16[i] = b
                refWeights[i] = Float(bitPattern: UInt32(b) << 16)
            }
        }
        let q4 = MTPQ4ExpertStore.quantizeBF16ToQ4Inline(bf16Bytes: bf16, rows: rows, cols: cols)
        XCTAssertEqual(q4.count, rows * (cols / 64) * 36)

        var x = [Float](repeating: 0, count: cols)
        for c in 0..<cols { x[c] = Float((c % 7) - 3) * 0.25 }

        let tilesBuf = try context.makeSharedBuffer(byteCount: q4.count)
        _ = try q4.withUnsafeBytes { try memcpy(tilesBuf.contents(), XCTUnwrap($0.baseAddress), q4.count) }
        let xBuf = try context.makeSharedBuffer(byteCount: cols * 4)
        _ = try x.withUnsafeBytes { try memcpy(xBuf.contents(), XCTUnwrap($0.baseAddress), cols * 4) }
        let yBuf = try context.makeSharedBuffer(byteCount: rows * 4)

        guard let cb = context.commandQueue.makeCommandBuffer() else {
            XCTFail("commandBuffer")
            return
        }
        try MetalOps.encodeInlineQ4GEMV(
            context: context, commandBuffer: cb,
            tiles: tilesBuf, x: xBuf, y: yBuf, rows: rows, cols: cols
        )
        cb.commit()
        cb.waitUntilCompleted()

        let yPtr = yBuf.contents().bindMemory(to: Float.self, capacity: rows)
        for r in 0..<rows {
            var expected: Float = 0
            for c in 0..<cols { expected += refWeights[r * cols + c] * x[c] }
            XCTAssertEqual(yPtr[r], expected, accuracy: 0.25, "row \(r) mismatch: got \(yPtr[r]), expected \(expected)")
        }
    }
}
