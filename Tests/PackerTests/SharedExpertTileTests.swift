import Foundation
import XCTest
import Core
import Package
@testable import Packer

final class SharedExpertTileTests: XCTestCase {
    func testSharedExpertQ8SlicesReconstructBitExactly() throws {
        let hidden = 2_560
        let intermediate = 640
        let gate = pattern(rows: intermediate, groups: hidden / 64, seed: 3)
        let up = pattern(rows: intermediate, groups: hidden / 64, seed: 5)
        let down = pattern(rows: hidden, groups: intermediate / 64, seed: 7)

        let records = try (UInt8(0)..<UInt8(4)).map { rawRank in
            try TilePacker.packSharedExpertRecord(
                layer: 3,
                rank: XCTUnwrap(Rank(rawValue: rawRank)),
                gateTiles: gate,
                upTiles: up,
                downTiles: down,
                hiddenDim: hidden
            )
        }

        XCTAssertEqual(Set(records.map(\.count)), Set([1_048_576, 1_572_864]))
        let rebuilt = try TilePacker.reconstructSharedExpert(
            layer: 3,
            rankRecords: records,
            hiddenDim: hidden
        )
        XCTAssertEqual(rebuilt.gateTiles, gate)
        XCTAssertEqual(rebuilt.upTiles, up)
        XCTAssertEqual(rebuilt.downTiles, down)
    }

    func testInlinePackersThrowInsteadOfTrappingOnBadGeometry() {
        XCTAssertThrowsError(
            try TilePacker.packQ4Inline(
                packedWeights: Data(), scalesBF16: Data(), biasesBF16: Data(), rows: 0, cols: 63
            ))
        XCTAssertThrowsError(
            try TilePacker.packQ8Inline(
                packedWeights: Data(), scalesBF16: Data(), biasesBF16: Data(), rows: 0, cols: 63
            ))
    }

    func testSlicedRecordRejectsTruncatedInputs() throws {
        XCTAssertThrowsError(
            try TilePacker.packSlicedExpertRecord(
                layer: 0,
                expert: 0,
                rank: Rank.zero,
                gateTiles: Data(),
                upTiles: Data(),
                downTiles: Data()
            ))
        XCTAssertThrowsError(
            try TilePacker.reconstructWholeExpert(
                layer: 0,
                expert: 0,
                rankRecords: [Data](repeating: Data(), count: 4)
            ))
    }

    private func pattern(rows: Int, groups: Int, seed: UInt8) -> Data {
        Data(
            (0..<(rows * groups * TilePacker.q8TileBytes)).map {
                UInt8(truncatingIfNeeded: $0 &* 17 &+ Int(seed))
            })
    }
}
