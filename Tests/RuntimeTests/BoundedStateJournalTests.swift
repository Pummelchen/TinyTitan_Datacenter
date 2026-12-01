import XCTest
import Core
@testable import Runtime

final class BoundedStateJournalTests: XCTestCase {
    private func makeCheckpoint(position: Int, payloadSize: Int) -> DistributedModelCheckpoint {
        DistributedModelCheckpoint(
            configuration: DistributedModelRunConfiguration(perTokenRollbackCheckpoint: false),
            residual: [Float16](repeating: 0, count: 16),
            nextPosition: position,
            lastOutputToken: position,
            phase: .ready,
            backendState: Data(repeating: UInt8(position & 0xFF), count: payloadSize),
            layerExecutorState: Data(repeating: 0xAB, count: 32),
            backendDescriptor: DistributedCheckpointDescriptor(
                rank: 0,
                clusterIdentity: "cluster-a",
                modelIdentity: "qwen3.8",
                packageIdentity: "pkg-0",
                position: position,
                cacheCapacity: 16
            ),
            layerDescriptor: .unspecified
        )
    }

    func testJournalEnforcesEntryAndByteBudgetsWithStableIdentity() throws {
        let journal = try BoundedStateJournal(maxEntries: 2, maxTotalBytes: 4096)
        let e1 = try journal.record(makeCheckpoint(position: 1, payloadSize: 512))
        try e1.verifyIdentity()
        XCTAssertEqual(journal.count, 1)
        XCTAssertEqual(journal.entry(forID: e1.checkpointID)?.checkpoint.nextPosition, 1)

        let e2 = try journal.record(makeCheckpoint(position: 2, payloadSize: 512))
        XCTAssertNotEqual(e1.checkpointID, e2.checkpointID)
        XCTAssertEqual(journal.count, 2)

        // Third entry evicts oldest (e1)
        let e3 = try journal.record(makeCheckpoint(position: 3, payloadSize: 512))
        XCTAssertEqual(journal.count, 2)
        XCTAssertEqual(journal.evictedCount, 1)
        XCTAssertNil(journal.entry(forID: e1.checkpointID))
        XCTAssertEqual(journal.latest()?.checkpointID, e3.checkpointID)
    }

    func testJournalRejectsOversizedEntryFailClosed() throws {
        let journal = try BoundedStateJournal(maxEntries: 4, maxTotalBytes: 1024)
        XCTAssertThrowsError(try journal.record(makeCheckpoint(position: 1, payloadSize: 2048))) { err in
            guard case BoundedStateJournalError.entryExceedsByteBudget = err else {
                XCTFail("Expected entryExceedsByteBudget, got \(err)")
                return
            }
        }
        XCTAssertEqual(journal.count, 0)
    }
}
