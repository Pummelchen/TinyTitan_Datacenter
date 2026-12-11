import Foundation
import XCTest
import Core
@testable import Runtime

final class DecodeMeasurementTests: XCTestCase {
    func testNativePeakAndSwapCountersAreAvailable() throws {
        let start = try SessionState.swapObservation()
        let peak = try SessionState.lifetimePhysicalFootprintPeakBytes()
        XCTAssertGreaterThan(peak, 0)
        XCTAssertGreaterThanOrEqual(try SessionState.lifetimePhysicalFootprintPeakBytes(), peak)
        XCTAssertGreaterThanOrEqual(try SessionState.swapObservation().pagesOut, start.pagesOut)
    }

    func testWindowExcludesWarmupAndTailAndIncludesGapsBetweenTokens() throws {
        var window = DecodeMeasurementWindow(warmup: 1, limit: 2)
        window.record(step: 1, position: 99, startedAt: 0, finishedAt: 1_000)
        window.record(step: 2, position: 100, startedAt: 1_001, finishedAt: 1_011)
        window.record(step: 3, position: 101, startedAt: 1_020, finishedAt: 1_071)
        window.record(step: 4, position: 102, startedAt: 1_072, finishedAt: 2_000)
        XCTAssertEqual(window.count, 2)
        XCTAssertEqual(window.firstPosition, 100)
        XCTAssertEqual(window.nanoseconds, 70)
    }

    func testEarlyEOSCannotPassWindowAndEveryRankMustMatch() throws {
        let partial = try ClusterDecodeMeasurement(warmup: 1, limit: 2, ranks: (0..<4).map { record(rank: $0) })
        XCTAssertFalse(partial.windowComplete)
        XCTAssertTrue(partial.allRanksWithinMemoryAndSwapLimits)
        XCTAssertEqual(partial.slowestRankTokensPerSecond, 12.5)
        let short = Array(partial.ranks.prefix(3))
        XCTAssertThrowsError(try ClusterDecodeMeasurement(warmup: 1, limit: 1, ranks: short))
        XCTAssertThrowsError(try ClusterDecodeMeasurement(warmup: 1, limit: 1, ranks: short + [record(rank: 3, seed: 2)]))
    }

    func testInclusiveFootprintLimitAndSwapOnAnyRank() throws {
        let clean = (0..<3).map { record(rank: $0) }
        let passing = try ClusterDecodeMeasurement(warmup: 1, limit: 1, ranks: clean + [record(rank: 3)])
        XCTAssertTrue(passing.windowComplete)
        XCTAssertTrue(passing.allRanksWithinMemoryAndSwapLimits)
        for rejected in [record(rank: 3, peak: 5_476_083_303), record(rank: 3, peak: 0),
                         record(rank: 3, initialSwap: 1), record(rank: 3, finalSwap: 1), record(rank: 3, pagesOut: 1)] {
            let result = try ClusterDecodeMeasurement(warmup: 1, limit: 1, ranks: clean + [rejected])
            XCTAssertFalse(result.allRanksWithinMemoryAndSwapLimits)
        }
    }

    private func record(rank: Int, peak: UInt64 = 5_476_083_302, initialSwap: UInt64 = 0,
                        finalSwap: UInt64 = 0, pagesOut: UInt64 = 0, seed: UInt8 = 1) -> RankDecodeMeasurement {
        var window = DecodeMeasurementWindow(warmup: 1, limit: 2)
        window.record(step: 2, position: 100, startedAt: 0, finishedAt: UInt64(rank + 1) * 20_000_000)
        return RankDecodeMeasurement(rank: UInt8(rank), runDigest: .sha256(Data([seed])), window: window,
                                     prefillLifetimePeakBytes: peak, lifetimePeakBytes: peak,
                                     initialSwapUsedBytes: initialSwap, finalSwapUsedBytes: finalSwap, hostPagesSwappedOut: pagesOut)
    }
}
