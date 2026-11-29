import Foundation
import TTDDCore
import TTDDPackage

public enum TTDDPackerError: Error, Equatable, Sendable {
    case invalidTensorByteCount(expected: Int, actual: Int)
    case unverifiedPackageState(PackageVerificationState)
    case missingReceiptEntry(String)
    case payloadDigestMismatch(path: String, expected: String, actual: String)
    case invalidRecordCount(Int)
}

/// Lossless Plan V3 tile packer and 4-way group-64 sliced expert record builder (M3-2).
/// Zero re-quantization: every packed weight, BF16 scale, and BF16 bias byte is copied verbatim.
public enum TilePacker {
    public static let q4TileBytes = 36 // 32 B packed nibbles + 2 B BF16 scale + 2 B BF16 bias
    public static let q8TileBytes = 68 // 64 B packed bytes   + 2 B BF16 scale + 2 B BF16 bias
    public static let recordAlignment = 16 * 1024

    /// Packs separate SSDAI `(packedWeights, scalesBF16, biasesBF16)` into inline 36-byte Q4 tiles.
    public static func packQ4Inline(
        packedWeights: Data,
        scalesBF16: Data,
        biasesBF16: Data,
        rows: Int,
        cols: Int
    ) throws -> Data {
        precondition(cols % 64 == 0)
        let groups = cols / 64
        let expectedW = rows * groups * 32
        let expectedSB = rows * groups * 2
        guard packedWeights.count == expectedW else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedW, actual: packedWeights.count)
        }
        guard scalesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: scalesBF16.count)
        }
        guard biasesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: biasesBF16.count)
        }
        var out = Data(capacity: rows * groups * q4TileBytes)
        for idx in 0..<(rows * groups) {
            let wOff = idx * 32
            let sbOff = idx * 2
            out.append(packedWeights[wOff..<(wOff + 32)])
            out.append(scalesBF16[sbOff..<(sbOff + 2)])
            out.append(biasesBF16[sbOff..<(sbOff + 2)])
        }
        return out
    }

    /// Packs separate SSDAI `(packedWeights, scalesBF16, biasesBF16)` into inline 68-byte Q8 tiles.
    public static func packQ8Inline(
        packedWeights: Data,
        scalesBF16: Data,
        biasesBF16: Data,
        rows: Int,
        cols: Int
    ) throws -> Data {
        precondition(cols % 64 == 0)
        let groups = cols / 64
        let expectedW = rows * groups * 64
        let expectedSB = rows * groups * 2
        guard packedWeights.count == expectedW else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedW, actual: packedWeights.count)
        }
        guard scalesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: scalesBF16.count)
        }
        guard biasesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: biasesBF16.count)
        }
        var out = Data(capacity: rows * groups * q8TileBytes)
        for idx in 0..<(rows * groups) {
            let wOff = idx * 64
            let sbOff = idx * 2
            out.append(packedWeights[wOff..<(wOff + 64)])
            out.append(scalesBF16[sbOff..<(sbOff + 2)])
            out.append(biasesBF16[sbOff..<(sbOff + 2)])
        }
        return out
    }

    /// Builds one 16 KiB-aligned V3 sliced routed-expert SSD record (`557,056 B` or `835,584 B` at K=2560).
    public static func packSlicedExpertRecord(
        layer: UInt8,
        expert: UInt16,
        rank: Rank,
        gateTiles: Data,
        upTiles: Data,
        downTiles: Data,
        hiddenDim K: Int = 2560
    ) throws -> Data {
        precondition(K % 64 == 0)
        let layout = SlicedExpertLayout()
        let slice = try layout.routedSlice(layer: layer, expert: expert, rank: rank)
        let cStart = Int(slice.channelStart)
        let cCount = Int(slice.channelCount)
        let gStart = cStart / 64
        let gCount = cCount / 64
        let kRowBytes = (K / 64) * q4TileBytes
        let fullDownRowBytes = Int(SlicedExpertLayout.totalGroups) * q4TileBytes

        let rawBytes = cCount * 2 * kRowBytes + K * gCount * q4TileBytes
        let alignedBytes = ((rawBytes + recordAlignment - 1) / recordAlignment) * recordAlignment
        var out = Data(capacity: alignedBytes)

        // 1. Row-interleaved gate + up
        for row in 0..<cCount {
            let srcRow = cStart + row
            let rStart = srcRow * kRowBytes
            out.append(gateTiles[rStart..<(rStart + kRowBytes)])
            out.append(upTiles[rStart..<(rStart + kRowBytes)])
        }
        // 2. Sliced down_proj
        for outRow in 0..<K {
            let rStart = outRow * fullDownRowBytes + gStart * q4TileBytes
            out.append(downTiles[rStart..<(rStart + gCount * q4TileBytes)])
        }
        // 3. Zero-pad to 16 KiB boundary
        if out.count < alignedBytes {
            out.append(Data(count: alignedBytes - out.count))
        }
        return out
    }

    /// Reconstructs whole `(gateTiles, upTiles, downTiles)` bit-for-bit from the 4 rank records.
    public static func reconstructWholeExpert(
        layer: UInt8,
        expert: UInt16,
        rankRecords: [Data],
        hiddenDim K: Int = 2560
    ) throws -> (gateTiles: Data, upTiles: Data, downTiles: Data) {
        guard rankRecords.count == 4 else { throw TTDDPackerError.invalidRecordCount(rankRecords.count) }
        let layout = SlicedExpertLayout()
        let slices = try layout.routedSlices(layer: layer, expert: expert)
        let kRowBytes = (K / 64) * q4TileBytes
        let totalC = Int(SlicedExpertLayout.intermediateWidth)
        let fullDownRowBytes = Int(SlicedExpertLayout.totalGroups) * q4TileBytes

        var gate = Data(count: totalC * kRowBytes)
        var up = Data(count: totalC * kRowBytes)
        var down = Data(count: K * fullDownRowBytes)

        for r in 0..<4 {
            let slice = slices[r]
            let rec = rankRecords[r]
            let cStart = Int(slice.channelStart)
            let cCount = Int(slice.channelCount)
            let gStart = cStart / 64
            let gCount = cCount / 64

            var cursor = 0
            for row in 0..<cCount {
                let dstRow = cStart + row
                let dstOff = dstRow * kRowBytes
                gate.replaceSubrange(dstOff..<(dstOff + kRowBytes), with: rec[cursor..<(cursor + kRowBytes)])
                cursor += kRowBytes
                up.replaceSubrange(dstOff..<(dstOff + kRowBytes), with: rec[cursor..<(cursor + kRowBytes)])
                cursor += kRowBytes
            }
            for outRow in 0..<K {
                let dstOff = outRow * fullDownRowBytes + gStart * q4TileBytes
                let len = gCount * q4TileBytes
                down.replaceSubrange(dstOff..<(dstOff + len), with: rec[cursor..<(cursor + len)])
                cursor += len
            }
        }
        return (gate, up, down)
    }
}
