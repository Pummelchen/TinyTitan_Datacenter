import Foundation
import TTDDCore
import TTDDPackage

public enum TTDDPackerError: Error, Equatable, Sendable {
    case invalidTensorByteCount(expected: Int, actual: Int)
    case invalidGeometry(String)
    case unverifiedPackageState(PackageVerificationState)
    case missingReceiptEntry(String)
    case duplicateReceiptEntry(String)
    case packageIdentityMismatch(node: String, expected: String, actual: String)
    case payloadDigestMismatch(path: String, expected: String, actual: String)
    case invalidRecordCount(Int)
}

public enum TilePacker {
    public static let q4TileBytes = 36
    public static let q8TileBytes = 68
    public static let recordAlignment = 16 * 1024

    public static func packQ4Inline(
        packedWeights: Data,
        scalesBF16: Data,
        biasesBF16: Data,
        rows: Int,
        cols: Int
    ) throws -> Data {
        try packInline(
            packedWeights: packedWeights,
            scalesBF16: scalesBF16,
            biasesBF16: biasesBF16,
            rows: rows,
            cols: cols,
            tileBytes: q4TileBytes,
            packedBytesPerGroup: 32
        )
    }

    public static func packQ8Inline(
        packedWeights: Data,
        scalesBF16: Data,
        biasesBF16: Data,
        rows: Int,
        cols: Int
    ) throws -> Data {
        try packInline(
            packedWeights: packedWeights,
            scalesBF16: scalesBF16,
            biasesBF16: biasesBF16,
            rows: rows,
            cols: cols,
            tileBytes: q8TileBytes,
            packedBytesPerGroup: 64
        )
    }

    public static func packSlicedExpertRecord(
        layer: UInt8,
        expert: UInt16,
        rank: Rank,
        gateTiles: Data,
        upTiles: Data,
        downTiles: Data,
        hiddenDim K: Int = 2560
    ) throws -> Data {
        let slice = try SlicedExpertLayout().routedSlice(layer: layer, expert: expert, rank: rank)
        return try packExpertRecord(
            slice: slice,
            gateTiles: gateTiles,
            upTiles: upTiles,
            downTiles: downTiles,
            hiddenDim: K,
            tileBytes: q4TileBytes,
            alignedBytes: Int(slice.alignedRecordBytes)
        )
    }

    public static func packSharedExpertRecord(
        layer: UInt8,
        rank: Rank,
        gateTiles: Data,
        upTiles: Data,
        downTiles: Data,
        hiddenDim K: Int = 2560
    ) throws -> Data {
        let slice = try SlicedExpertLayout().sharedSlice(layer: layer, rank: rank)
        let rawBytes = try rawExpertRecordBytes(channelCount: Int(slice.channelCount), hiddenDim: K, tileBytes: q8TileBytes)
        return try packExpertRecord(
            slice: slice,
            gateTiles: gateTiles,
            upTiles: upTiles,
            downTiles: downTiles,
            hiddenDim: K,
            tileBytes: q8TileBytes,
            alignedBytes: align(rawBytes)
        )
    }

    public static func reconstructWholeExpert(
        layer: UInt8,
        expert: UInt16,
        rankRecords: [Data],
        hiddenDim K: Int = 2560
    ) throws -> (gateTiles: Data, upTiles: Data, downTiles: Data) {
        let slices = try SlicedExpertLayout().routedSlices(layer: layer, expert: expert)
        return try reconstructExpert(
            slices: slices,
            rankRecords: rankRecords,
            hiddenDim: K,
            tileBytes: q4TileBytes,
            expectedBytes: slices.map { Int($0.alignedRecordBytes) }
        )
    }

    public static func reconstructSharedExpert(
        layer: UInt8,
        rankRecords: [Data],
        hiddenDim K: Int = 2560
    ) throws -> (gateTiles: Data, upTiles: Data, downTiles: Data) {
        let slices = try SlicedExpertLayout().sharedSlices(layer: layer)
        let expected = try slices.map { slice in
            align(try rawExpertRecordBytes(channelCount: Int(slice.channelCount), hiddenDim: K, tileBytes: q8TileBytes))
        }
        return try reconstructExpert(
            slices: slices,
            rankRecords: rankRecords,
            hiddenDim: K,
            tileBytes: q8TileBytes,
            expectedBytes: expected
        )
    }

    private static func packInline(
        packedWeights: Data,
        scalesBF16: Data,
        biasesBF16: Data,
        rows: Int,
        cols: Int,
        tileBytes: Int,
        packedBytesPerGroup: Int
    ) throws -> Data {
        guard rows >= 0, cols > 0, cols % 64 == 0 else {
            throw TTDDPackerError.invalidGeometry("rows=\(rows), columns=\(cols)")
        }
        let groups = cols / 64
        let tileCount = try checkedProduct(rows, groups)
        let expectedW = try checkedProduct(tileCount, packedBytesPerGroup)
        let expectedSB = try checkedProduct(tileCount, 2)
        guard packedWeights.count == expectedW else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedW, actual: packedWeights.count)
        }
        guard scalesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: scalesBF16.count)
        }
        guard biasesBF16.count == expectedSB else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedSB, actual: biasesBF16.count)
        }
        var out = Data(capacity: try checkedProduct(tileCount, tileBytes))
        for index in 0..<tileCount {
            let weightOffset = index * packedBytesPerGroup
            let scaleOffset = index * 2
            out.append(packedWeights[weightOffset..<(weightOffset + packedBytesPerGroup)])
            out.append(scalesBF16[scaleOffset..<(scaleOffset + 2)])
            out.append(biasesBF16[scaleOffset..<(scaleOffset + 2)])
        }
        return out
    }

    private static func packExpertRecord(
        slice: ExpertSlice,
        gateTiles: Data,
        upTiles: Data,
        downTiles: Data,
        hiddenDim K: Int,
        tileBytes: Int,
        alignedBytes: Int
    ) throws -> Data {
        guard K > 0, K % 64 == 0 else { throw TTDDPackerError.invalidGeometry("hiddenDim=\(K)") }
        let channelStart = Int(slice.channelStart)
        let channelCount = Int(slice.channelCount)
        let groupStart = channelStart / 64
        let groupCount = channelCount / 64
        let totalChannels = Int(SlicedExpertLayout.intermediateWidth)
        let gateRowBytes = try checkedProduct(K / 64, tileBytes)
        let fullDownRowBytes = try checkedProduct(Int(SlicedExpertLayout.totalGroups), tileBytes)
        let expectedGateBytes = try checkedProduct(totalChannels, gateRowBytes)
        let expectedDownBytes = try checkedProduct(K, fullDownRowBytes)
        guard gateTiles.count == expectedGateBytes else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedGateBytes, actual: gateTiles.count)
        }
        guard upTiles.count == expectedGateBytes else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedGateBytes, actual: upTiles.count)
        }
        guard downTiles.count == expectedDownBytes else {
            throw TTDDPackerError.invalidTensorByteCount(expected: expectedDownBytes, actual: downTiles.count)
        }
        let rawBytes = try rawExpertRecordBytes(channelCount: channelCount, hiddenDim: K, tileBytes: tileBytes)
        guard alignedBytes == align(rawBytes) else {
            throw TTDDPackerError.invalidGeometry("record size \(alignedBytes) does not match \(rawBytes)")
        }
        var out = Data(capacity: alignedBytes)
        for row in 0..<channelCount {
            let sourceStart = (channelStart + row) * gateRowBytes
            out.append(gateTiles[sourceStart..<(sourceStart + gateRowBytes)])
            out.append(upTiles[sourceStart..<(sourceStart + gateRowBytes)])
        }
        let localDownBytes = groupCount * tileBytes
        for outputRow in 0..<K {
            let sourceStart = outputRow * fullDownRowBytes + groupStart * tileBytes
            out.append(downTiles[sourceStart..<(sourceStart + localDownBytes)])
        }
        out.append(Data(count: alignedBytes - out.count))
        return out
    }

    private static func reconstructExpert(
        slices: [ExpertSlice],
        rankRecords: [Data],
        hiddenDim K: Int,
        tileBytes: Int,
        expectedBytes: [Int]
    ) throws -> (gateTiles: Data, upTiles: Data, downTiles: Data) {
        guard rankRecords.count == 4 else { throw TTDDPackerError.invalidRecordCount(rankRecords.count) }
        guard K > 0, K % 64 == 0 else { throw TTDDPackerError.invalidGeometry("hiddenDim=\(K)") }
        for (record, expected) in zip(rankRecords, expectedBytes) where record.count != expected {
            throw TTDDPackerError.invalidTensorByteCount(expected: expected, actual: record.count)
        }
        let gateRowBytes = try checkedProduct(K / 64, tileBytes)
        let totalChannels = Int(SlicedExpertLayout.intermediateWidth)
        let fullDownRowBytes = try checkedProduct(Int(SlicedExpertLayout.totalGroups), tileBytes)
        var gate = Data(count: try checkedProduct(totalChannels, gateRowBytes))
        var up = Data(count: gate.count)
        var down = Data(count: try checkedProduct(K, fullDownRowBytes))
        for rank in 0..<4 {
            let slice = slices[rank]
            let record = rankRecords[rank]
            let channelStart = Int(slice.channelStart)
            let channelCount = Int(slice.channelCount)
            let groupStart = channelStart / 64
            let groupCount = channelCount / 64
            var cursor = 0
            for row in 0..<channelCount {
                let destination = (channelStart + row) * gateRowBytes
                gate.replaceSubrange(destination..<(destination + gateRowBytes), with: record[cursor..<(cursor + gateRowBytes)])
                cursor += gateRowBytes
                up.replaceSubrange(destination..<(destination + gateRowBytes), with: record[cursor..<(cursor + gateRowBytes)])
                cursor += gateRowBytes
            }
            let localDownBytes = groupCount * tileBytes
            for outputRow in 0..<K {
                let destination = outputRow * fullDownRowBytes + groupStart * tileBytes
                down.replaceSubrange(destination..<(destination + localDownBytes), with: record[cursor..<(cursor + localDownBytes)])
                cursor += localDownBytes
            }
        }
        return (gate, up, down)
    }

    private static func rawExpertRecordBytes(channelCount: Int, hiddenDim: Int, tileBytes: Int) throws -> Int {
        let gateUp = try checkedProduct(channelCount * 2 * (hiddenDim / 64), tileBytes)
        let down = try checkedProduct(hiddenDim * (channelCount / 64), tileBytes)
        let (sum, overflow) = gateUp.addingReportingOverflow(down)
        guard !overflow else { throw TTDDPackerError.invalidGeometry("expert record size overflow") }
        return sum
    }

    private static func checkedProduct(_ lhs: Int, _ rhs: Int) throws -> Int {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow, value >= 0 else { throw TTDDPackerError.invalidGeometry("byte count overflow") }
        return value
    }

    private static func align(_ value: Int) -> Int {
        ((value + recordAlignment - 1) / recordAlignment) * recordAlignment
    }
}
