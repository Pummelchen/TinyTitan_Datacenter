import Foundation
import XCTest
@testable import Core

final class CausalProfilerTests: XCTestCase {
    func testDisabledProfilerAllocatesZeroAndIgnoresRecords() throws {
        let profiler = CausalProfiler(enabled: false, eventCapacity: 4096, maxRouteTokens: 32)
        XCTAssertFalse(profiler.enabled)
        XCTAssertEqual(profiler.eventCapacity, 0)
        profiler.reset(rank: 0)
        profiler.setCurrentDecodeToken(0)
        profiler.setCurrentLayer(3)
        profiler.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, auxID: 7, cbID: 1)
        profiler.recordRouteSlot(decodeToken: 0, layer: 3, slotIndex: 0, expertID: 42, residencyFlags: CausalRouteSlotRecord.flagCacheHit)
        XCTAssertEqual(profiler.recordedEventCount, 0)
        XCTAssertNil(profiler.snapshotRouteSlot(decodeToken: 0, layer: 3, slotIndex: 0))
    }

    func testEnabledProfilerRecordsPacked24ByteEventsAndSerializesPostRun() throws {
        XCTAssertEqual(MemoryLayout<CausalEventRecord>.stride, 24)
        XCTAssertEqual(MemoryLayout<CausalRouteSlotRecord>.stride, 4)

        let profiler = CausalProfiler(enabled: true, eventCapacity: 2048, maxRouteTokens: 16)
        XCTAssertTrue(profiler.enabled)
        XCTAssertTrue(profiler.measuredTimestampOverheadNs.isFinite)
        XCTAssertGreaterThanOrEqual(profiler.measuredTimestampOverheadNs, 0)

        profiler.reset(rank: 2)
        // Prefill (decodeToken unset) must be ignored except calibrationPing
        profiler.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, layer: 0)
        XCTAssertEqual(profiler.recordedEventCount, 0)

        profiler.recordPreCalibration([
            CausalClockLinkSample(
                neighborRank: 3,
                rttMinNs: 42_000,
                rttMedianNs: 46_000,
                estimatedPeerMinusSelfNs: -12_500,
                halfRttBoundNs: 21_000
            )
        ])

        profiler.setCurrentDecodeToken(0)
        profiler.setCurrentLayer(5)
        let cbID = profiler.nextCommandBufferID()
        XCTAssertEqual(cbID, 1)
        profiler.record(op: .gpuAttnSubmit, flags: CausalEventFlags.instant, auxID: 99, cbID: cbID)
        profiler.record(
            op: .ringCollectiveEntry,
            flags: CausalEventFlags.instant | CausalEventFlags.ringPhaseAttn,
            auxID: 1001
        )
        profiler.recordRouteSlot(
            decodeToken: 0,
            layer: 5,
            slotIndex: 3,
            expertID: 317,
            residencyFlags: CausalRouteSlotRecord.flagWideSlice
        )
        profiler.updateRouteSlotFlags(
            decodeToken: 0,
            layer: 5,
            slotIndex: 3,
            orFlags: CausalRouteSlotRecord.flagDemandRead
        )

        XCTAssertEqual(profiler.recordedEventCount, 2)
        let snap = profiler.snapshotEvents()
        XCTAssertEqual(snap.count, 2)
        XCTAssertEqual(snap[0].rank, 2)
        XCTAssertEqual(snap[0].tokenPos, 0)
        XCTAssertEqual(snap[0].layer, 5)
        XCTAssertEqual(snap[0].op, CausalEventOp.gpuAttnSubmit.rawValue)
        XCTAssertEqual(snap[0].auxID, 99)
        XCTAssertEqual(snap[0].cbID, 1)

        let slot = try XCTUnwrap(profiler.snapshotRouteSlot(decodeToken: 0, layer: 5, slotIndex: 3))
        XCTAssertEqual(slot.expertID, 317)
        XCTAssertEqual(
            slot.residencyFlags,
            CausalRouteSlotRecord.flagWideSlice | CausalRouteSlotRecord.flagDemandRead
        )

        let tmpDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-causal-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tmpDir) }
        try profiler.serialize(toDirectory: tmpDir, tag: "unit")

        let eventsData = try Data(contentsOf: tmpDir.appendingPathComponent("unit-rank2.events.bin"))
        let routesData = try Data(contentsOf: tmpDir.appendingPathComponent("unit-rank2.routes.bin"))
        let metaData = try Data(contentsOf: tmpDir.appendingPathComponent("unit-rank2.meta.json"))

        XCTAssertEqual(eventsData.count, 2 * 24)
        XCTAssertEqual(routesData.count, 1 * 48 * 10 * 4)
        let meta = try JSONDecoder().decode(CausalProfileMetadata.self, from: metaData)
        XCTAssertEqual(meta.rank, 2)
        XCTAssertEqual(meta.eventsRecorded, 2)
        XCTAssertEqual(meta.eventsDropped, 0)
        XCTAssertEqual(meta.decodeTokensRecorded, 1)
        XCTAssertEqual(meta.preCalibration.count, 1)
    }
}
