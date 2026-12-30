import Foundation
import TTDDv3

/// Thin `TTDDv3Packer` façade over `Q8G32Codec` (`Sources/TTDDv2/V2Codecs.swift`) per `V2-M0.2` file layout.
public enum Q8G32Quantizer {
    public static func quantizeTrunkMatrix(
        bf16Bytes: UnsafeRawBufferPointer,
        rows: Int,
        cols: Int,
        columnSlice: Range<Int>? = nil
    ) throws -> (qs: [Int8], scalesFP16: [UInt16], cosine: Double) {
        guard rows > 0, cols > 0 else {
            throw V2PackerError.validationFailure("Q8_G32 matrix dimensions must be positive")
        }
        if let columnSlice {
            guard columnSlice.lowerBound >= 0,
                  columnSlice.upperBound <= cols,
                  !columnSlice.isEmpty
            else {
                throw V2PackerError.validationFailure("Q8_G32 column slice is outside the source matrix")
            }
        }
        let outCols = columnSlice?.count ?? cols
        guard outCols > 0, outCols % Q8G32Codec.groupSize == 0 else {
            throw V2PackerError.validationFailure("Q8_G32 output columns \(outCols) must be a multiple of 32")
        }
        guard bf16Bytes.count == rows * cols * 2 else {
            throw V2PackerError.validationFailure("BF16 byte count \(bf16Bytes.count) != \(rows * cols * 2)")
        }

        var floats = [Float](repeating: 0, count: rows * outCols)
        let srcU16 = bf16Bytes.bindMemory(to: UInt16.self)
        let cStart = columnSlice?.lowerBound ?? 0
        for r in 0..<rows {
            let srcRow = r * cols + cStart
            let dstRow = r * outCols
            for c in 0..<outCols {
                let bits = UInt16(littleEndian: srcU16[srcRow + c])
                floats[dstRow + c] = Float(bitPattern: UInt32(bits) << 16)
            }
        }

        return floats.withUnsafeBufferPointer { fBuf in
            let (qs, scales) = Q8G32Codec.quantizePlanar(weights: fBuf, rows: rows, cols: outCols)
            let cos = qs.withUnsafeBufferPointer { qBuf in
                scales.withUnsafeBufferPointer { sBuf in
                    Q8G32Codec.cosineSimilarity(original: fBuf, qs: qBuf, scalesFP16: sBuf)
                }
            }
            return (qs, scales, cos)
        }
    }
}
