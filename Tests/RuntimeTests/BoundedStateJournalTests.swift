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

    func testIdentityCoversConfigurationSchemaDescriptorsAndClusterCertificate() throws {
        let original = makeCheckpoint(position: 1, payloadSize: 512)
        let originalID = try BoundedStateJournalEntry.computeIdentity(for: original)
        let backend = original.backendDescriptor
        let variants: [(String, DistributedModelCheckpoint)] = [
            (
                "configuration",
                replacing(
                    original,
                    configuration: DistributedModelRunConfiguration(
                        stoppingTokenIDs: [], perTokenRollbackCheckpoint: false
                    )
                )
            ),
            ("schema", replacing(original, schemaVersion: 2)),
            (
                "backend position",
                replacing(
                    original,
                    backendDescriptor: DistributedCheckpointDescriptor(
                        rank: backend.rank, clusterIdentity: backend.clusterIdentity,
                        modelIdentity: backend.modelIdentity, packageIdentity: backend.packageIdentity,
                        position: 2, cacheCapacity: backend.cacheCapacity
                    )
                )
            ),
            (
                "backend cache capacity",
                replacing(
                    original,
                    backendDescriptor: DistributedCheckpointDescriptor(
                        rank: backend.rank, clusterIdentity: backend.clusterIdentity,
                        modelIdentity: backend.modelIdentity, packageIdentity: backend.packageIdentity,
                        position: backend.position, cacheCapacity: 17
                    )
                )
            ),
            (
                "layer descriptor",
                replacing(
                    original,
                    layerDescriptor: DistributedCheckpointDescriptor(
                        rank: 0, clusterIdentity: "cluster-a", modelIdentity: "qwen3.8",
                        packageIdentity: "pkg-0", position: 1, cacheCapacity: 16
                    )
                )
            ),
            (
                "cluster certificate",
                replacing(
                    original, clusterCheckpointID: .sha256(Data([42]))
                )
            )
        ]

        for (name, checkpoint) in variants {
            XCTAssertNotEqual(
                try BoundedStateJournalEntry.computeIdentity(for: checkpoint), originalID, name
            )
        }
    }

    func testIdentityCannotCollideAcrossStateBoundariesOrMissingAndEmptyIdentifiers() throws {
        let original = makeCheckpoint(position: 1, payloadSize: 512)
        let splitA = replacing(original, backendState: Data([1]), layerState: Data([2, 3]))
        let splitB = replacing(original, backendState: Data([1, 2]), layerState: Data([3]))
        XCTAssertNotEqual(
            try BoundedStateJournalEntry.computeIdentity(for: splitA),
            try BoundedStateJournalEntry.computeIdentity(for: splitB)
        )

        let backend = original.backendDescriptor
        func descriptor(cluster: String?) -> DistributedCheckpointDescriptor {
            DistributedCheckpointDescriptor(
                rank: backend.rank, clusterIdentity: cluster, modelIdentity: backend.modelIdentity,
                packageIdentity: backend.packageIdentity, position: backend.position,
                cacheCapacity: backend.cacheCapacity
            )
        }
        let missingCluster = replacing(original, backendDescriptor: descriptor(cluster: nil))
        let emptyCluster = replacing(original, backendDescriptor: descriptor(cluster: ""))
        XCTAssertNotEqual(
            try BoundedStateJournalEntry.computeIdentity(for: missingCluster),
            try BoundedStateJournalEntry.computeIdentity(for: emptyCluster)
        )
    }

    private func replacing(
        _ checkpoint: DistributedModelCheckpoint,
        configuration: DistributedModelRunConfiguration? = nil,
        schemaVersion: Int? = nil,
        backendDescriptor: DistributedCheckpointDescriptor? = nil,
        layerDescriptor: DistributedCheckpointDescriptor? = nil,
        backendState: Data? = nil,
        layerState: Data? = nil,
        clusterCheckpointID: Core.Digest? = nil
    ) -> DistributedModelCheckpoint {
        var copy = DistributedModelCheckpoint(
            configuration: configuration ?? checkpoint.configuration,
            residual: checkpoint.residual,
            nextPosition: checkpoint.nextPosition,
            lastOutputToken: checkpoint.lastOutputToken,
            phase: checkpoint.phase,
            backendState: backendState ?? checkpoint.backendState,
            layerExecutorState: layerState ?? checkpoint.layerExecutorState,
            schemaVersion: schemaVersion ?? checkpoint.schemaVersion,
            backendDescriptor: backendDescriptor ?? checkpoint.backendDescriptor,
            layerDescriptor: layerDescriptor ?? checkpoint.layerDescriptor
        )
        copy.clusterCheckpointID = clusterCheckpointID ?? checkpoint.clusterCheckpointID
        return copy
    }
}
