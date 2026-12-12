import Foundation
import XCTest
import Core
import Package
@testable import Runtime

final class PersistentStateJournalTests: XCTestCase {
    private struct TestRecord: Codable {
        var checkpointID: Core.Digest
        let checkpoint: DistributedModelCheckpoint
    }

    private struct TestContent: Codable {
        let formatVersion: Int
        let maxEntries: Int
        let maxTotalBytes: Int
        let evictedCount: Int
        var records: [TestRecord]
    }

    private struct TestEnvelope: Codable {
        var content: TestContent
        var contentDigest: Core.Digest
    }

    private var base: URL!
    private var nodeRoot: URL!
    private var outside: URL!

    override func setUpWithError() throws {
        // The suite is hermetic without a harness: TTDD_TEST_ROOT only
        // relocates the scratch tree (e.g. onto a node-local disk).
        let testRoot = ProcessInfo.processInfo.environment["TTDD_TEST_ROOT"]
            ?? FileManager.default.temporaryDirectory.path
        base = URL(fileURLWithPath: testRoot, isDirectory: true)
            .appendingPathComponent("persistent-journal-\(UUID().uuidString)", isDirectory: true)
        nodeRoot = base.appendingPathComponent("node", isDirectory: true)
        outside = base.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: nodeRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let base { try? FileManager.default.removeItem(at: base) }
    }

    private var journalURL: URL {
        nodeRoot.appendingPathComponent("state-journal/checkpoints.json")
    }

    private func makeJournal(
        maxEntries: Int = 4,
        maxTotalBytes: Int = 4096,
        relativePath: String = "state-journal/checkpoints.json"
    ) throws -> PersistentStateJournal {
        try PersistentStateJournal(
            nodeRoot: nodeRoot,
            relativePath: relativePath,
            maxEntries: maxEntries,
            maxTotalBytes: maxTotalBytes
        )
    }

    private func makeCheckpoint(
        position: Int,
        rank: UInt8 = 0,
        payloadSize: Int = 128,
        clusterHandle: Core.Digest? = nil
    ) -> DistributedModelCheckpoint {
        let descriptor = DistributedCheckpointDescriptor(
            rank: rank,
            clusterIdentity: "cluster-a",
            modelIdentity: "qwen3.8",
            packageIdentity: "pkg-a",
            position: position,
            cacheCapacity: 16
        )
        var checkpoint = DistributedModelCheckpoint(
            configuration: DistributedModelRunConfiguration(perTokenRollbackCheckpoint: false),
            residual: [Float16](repeating: 0, count: 16),
            nextPosition: position,
            lastOutputToken: position,
            phase: .ready,
            backendState: Data(repeating: UInt8(rank), count: payloadSize),
            layerExecutorState: Data(repeating: UInt8(position & 0xFF), count: 32),
            backendDescriptor: descriptor,
            layerDescriptor: descriptor
        )
        checkpoint.clusterCheckpointID = clusterHandle
        return checkpoint
    }

    func testRoundTripPreservesBoundedOrderBudgetAndEvictionCount() throws {
        let journal = try makeJournal(maxEntries: 2)
        let first = try journal.record(makeCheckpoint(position: 1))
        let second = try journal.record(makeCheckpoint(position: 2))
        let third = try journal.record(makeCheckpoint(position: 3))
        XCTAssertEqual(journal.count, 2)
        XCTAssertEqual(journal.evictedCount, 1)
        XCTAssertNil(journal.entry(forID: first.checkpointID))

        let restored = try makeJournal(maxEntries: 2)
        XCTAssertEqual(try restored.restore()?.checkpointID, third.checkpointID)
        XCTAssertEqual(restored.allIdentities(), [second.checkpointID, third.checkpointID])
        XCTAssertEqual(restored.totalBytes, journal.totalBytes)
        XCTAssertEqual(restored.evictedCount, 1)
    }

    func testOversizedRecordLeavesCommittedStateAndFileUntouched() throws {
        let journal = try makeJournal(maxTotalBytes: 1024)
        let saved = try journal.record(makeCheckpoint(position: 1, payloadSize: 128))
        let committed = try Data(contentsOf: journalURL)

        XCTAssertThrowsError(try journal.record(makeCheckpoint(position: 2, payloadSize: 2048))) { error in
            guard case BoundedStateJournalError.entryExceedsByteBudget = error else {
                return XCTFail("Expected entryExceedsByteBudget, got \(error)")
            }
        }
        XCTAssertEqual(journal.latest()?.checkpointID, saved.checkpointID)
        XCTAssertEqual(journal.evictedCount, 0)
        XCTAssertEqual(try Data(contentsOf: journalURL), committed)
    }

    func testRestoreOfMissingJournalIsEmpty() throws {
        let journal = try makeJournal()
        XCTAssertNil(try journal.restore())
        XCTAssertEqual(journal.count, 0)
        XCTAssertEqual(journal.totalBytes, 0)
        XCTAssertEqual(journal.evictedCount, 0)
    }

    func testRestoreRejectsMalformedRecord() throws {
        let journal = try makeJournal()
        try Data("not a journal".utf8).write(to: journalURL)
        XCTAssertThrowsError(try journal.restore()) { error in
            guard case PersistentStateJournalError.malformedRecord = error else {
                return XCTFail("Expected malformedRecord, got \(error)")
            }
        }
    }

    func testCrashLikeTruncationDoesNotReplaceLiveState() throws {
        let journal = try makeJournal()
        _ = try journal.record(makeCheckpoint(position: 1))
        let latest = try journal.record(makeCheckpoint(position: 2))
        let bytes = try Data(contentsOf: journalURL)
        try bytes.prefix(bytes.count / 2).write(to: journalURL)

        XCTAssertThrowsError(try journal.restore())
        XCTAssertEqual(journal.latest()?.checkpointID, latest.checkpointID)
        XCTAssertThrowsError(try makeJournal().restore())
    }

    func testAbandonedPartialTemporaryWriteDoesNotHideCommittedRecord() throws {
        let journal = try makeJournal()
        let saved = try journal.record(makeCheckpoint(position: 7))
        let temporary = journalURL.deletingLastPathComponent()
            .appendingPathComponent(".checkpoints.json.crashed.tmp")
        try Data(#"{"content":"#.utf8).write(to: temporary)

        let restored = try makeJournal()
        XCTAssertEqual(try restored.restore()?.checkpointID, saved.checkpointID)
        XCTAssertTrue(FileManager.default.fileExists(atPath: temporary.path))
    }

    func testRestoreRejectsWrongCheckpointIdentityEvenWithValidEnvelopeChecksum() throws {
        let journal = try makeJournal()
        _ = try journal.record(makeCheckpoint(position: 1))
        var envelope = try JSONDecoder().decode(
            TestEnvelope.self, from: Data(contentsOf: journalURL)
        )
        envelope.content.records[0].checkpointID = try Core.Digest(
            bytes: Data(repeating: 0, count: 32)
        )
        envelope.contentDigest = Core.Digest.sha256(
            domain: "ttdd.persistent-state-journal.content.v1",
            content: try CanonicalJSON.encode(envelope.content)
        )
        try CanonicalJSON.encode(envelope).write(to: journalURL)

        XCTAssertThrowsError(try makeJournal().restore()) { error in
            guard case BoundedStateJournalError.checkpointIdentityMismatch = error else {
                return XCTFail("Expected checkpointIdentityMismatch, got \(error)")
            }
        }
    }

    func testRestoreRejectsCorruptCheckpointBytes() throws {
        let journal = try makeJournal()
        _ = try journal.record(makeCheckpoint(position: 1))
        var bytes = try Data(contentsOf: journalURL)
        let index = bytes.index(bytes.startIndex, offsetBy: bytes.count / 2)
        bytes[index] ^= 0x01
        try bytes.write(to: journalURL)

        XCTAssertThrowsError(try makeJournal().restore()) { error in
            guard case PersistentStateJournalError.malformedRecord = error else {
                return XCTFail("Expected malformedRecord, got \(error)")
            }
        }
    }

    func testRecordRejectsSymlinkLeafWithoutWritingOutsideRoot() throws {
        let journal = try makeJournal()
        _ = try journal.record(makeCheckpoint(position: 1))
        let external = outside.appendingPathComponent("checkpoint.json")
        let externalBytes = try Data(contentsOf: journalURL)
        try externalBytes.write(to: external)
        try FileManager.default.removeItem(at: journalURL)
        try FileManager.default.createSymbolicLink(at: journalURL, withDestinationURL: external)

        XCTAssertThrowsError(try journal.record(makeCheckpoint(position: 2))) { error in
            guard case PackageError.symlinkNotAllowed = error else {
                return XCTFail("Expected symlinkNotAllowed, got \(error)")
            }
        }
        XCTAssertEqual(try Data(contentsOf: external), externalBytes)
    }

    func testRestoreRejectsSymlinkDirectoryEscape() throws {
        let journal = try makeJournal()
        _ = try journal.record(makeCheckpoint(position: 1))
        let directory = journalURL.deletingLastPathComponent()
        let externalDirectory = outside.appendingPathComponent("journal", isDirectory: true)
        try FileManager.default.createDirectory(at: externalDirectory, withIntermediateDirectories: true)
        try Data(contentsOf: journalURL).write(
            to: externalDirectory.appendingPathComponent("checkpoints.json")
        )
        try FileManager.default.removeItem(at: directory)
        try FileManager.default.createSymbolicLink(at: directory, withDestinationURL: externalDirectory)

        XCTAssertThrowsError(try journal.restore()) { error in
            guard case PackageError.symlinkNotAllowed = error else {
                return XCTFail("Expected symlinkNotAllowed, got \(error)")
            }
        }
    }

    func testCommonClusterHandleSelectsHighestPositionIndependentOfInputOrder() throws {
        let oldHandle = Core.Digest.sha256(Data([1]))
        let newHandle = Core.Digest.sha256(Data([2]))
        let uncertifiedPosition = 99
        let rank0 = [
            makeCheckpoint(position: 8, rank: 0, clusterHandle: newHandle),
            makeCheckpoint(position: uncertifiedPosition, rank: 0),
            makeCheckpoint(position: 4, rank: 0, clusterHandle: oldHandle),
        ]
        let rank1 = [
            makeCheckpoint(position: 4, rank: 1, clusterHandle: oldHandle),
            makeCheckpoint(position: 8, rank: 1, clusterHandle: newHandle),
        ]

        let expected = try XCTUnwrap(
            PersistentStateJournal.commonClusterCheckpointHandle(perRankSnapshots: [rank0, rank1])
        )
        XCTAssertEqual(expected, newHandle)
        XCTAssertEqual(
            try PersistentStateJournal.commonClusterCheckpointHandle(
                perRankSnapshots: [Array(rank1.reversed()), Array(rank0.reversed())]
            ),
            expected
        )
    }

    func testCommonClusterHandleRequiresEveryRankAndClusterCertificate() throws {
        let handle = Core.Digest.sha256(Data([3]))
        let certified = makeCheckpoint(position: 2, rank: 0, clusterHandle: handle)
        let uncertified = makeCheckpoint(position: 2, rank: 1)
        XCTAssertNil(try PersistentStateJournal.commonClusterCheckpointHandle(
            perRankSnapshots: [[certified], [uncertified]]
        ))
        XCTAssertNil(try PersistentStateJournal.commonClusterCheckpointHandle(perRankSnapshots: []))
    }

    func testCommonClusterHandleRejectsSamePositionAmbiguity() throws {
        let first = Core.Digest.sha256(Data([4]))
        let second = Core.Digest.sha256(Data([5]))
        let snapshots = [
            [
                makeCheckpoint(position: 3, rank: 0, clusterHandle: first),
                makeCheckpoint(position: 3, rank: 0, clusterHandle: second),
            ],
            [
                makeCheckpoint(position: 3, rank: 1, clusterHandle: first),
                makeCheckpoint(position: 3, rank: 1, clusterHandle: second),
            ],
        ]
        XCTAssertThrowsError(try PersistentStateJournal.commonClusterCheckpointHandle(
            perRankSnapshots: snapshots
        )) { error in
            XCTAssertEqual(error as? PersistentStateJournalError, .ambiguousClusterCheckpoint(position: 3))
        }
    }

    func testRecordParentSwapAfterValidationCannotRedirectWrite() throws {
        let journal = try makeJournal()
        let parent = journalURL.deletingLastPathComponent()
        let retained = nodeRoot.appendingPathComponent("retained", isDirectory: true)
        journal.beforeLeafOperation = {
            try FileManager.default.moveItem(at: parent, to: retained)
            try FileManager.default.createSymbolicLink(at: parent, withDestinationURL: self.outside)
        }

        _ = try journal.record(makeCheckpoint(position: 1))
        XCTAssertTrue(FileManager.default.fileExists(
            atPath: retained.appendingPathComponent("checkpoints.json").path
        ))
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: outside.appendingPathComponent("checkpoints.json").path
        ))
    }

    func testRestoreParentSwapAfterValidationReadsOpenedDirectory() throws {
        let journal = try makeJournal()
        let saved = try journal.record(makeCheckpoint(position: 5))
        let parent = journalURL.deletingLastPathComponent()
        let retained = nodeRoot.appendingPathComponent("retained", isDirectory: true)
        let restored = try makeJournal()
        restored.beforeLeafOperation = {
            try FileManager.default.moveItem(at: parent, to: retained)
            try FileManager.default.createSymbolicLink(at: parent, withDestinationURL: self.outside)
        }

        XCTAssertEqual(try restored.restore()?.checkpointID, saved.checkpointID)
        XCTAssertFalse(FileManager.default.fileExists(
            atPath: outside.appendingPathComponent("checkpoints.json").path
        ))
    }

    func testRestoreRejectsSerializedFileAboveBudgetBeforeDecoding() throws {
        let journal = try makeJournal()
        let limit = journal.serializedByteLimit
        try Data(repeating: 0x41, count: limit + 1).write(to: journalURL)

        XCTAssertThrowsError(try journal.restore()) { error in
            XCTAssertEqual(
                error as? PersistentStateJournalError,
                .serializedFileTooLarge(size: Int64(limit + 1), limit: limit)
            )
        }
    }

    func testRestoreRejectsValidlyChecksummedOverBudgetCheckpoint() throws {
        let journal = try makeJournal(maxTotalBytes: 1024)
        _ = try journal.record(makeCheckpoint(position: 1))
        var envelope = try JSONDecoder().decode(
            TestEnvelope.self, from: Data(contentsOf: journalURL)
        )
        let oversized = makeCheckpoint(position: 2, payloadSize: 2048)
        let entry = try BoundedStateJournalEntry(checkpoint: oversized)
        envelope.content.records = [
            TestRecord(checkpointID: entry.checkpointID, checkpoint: oversized)
        ]
        envelope.contentDigest = Core.Digest.sha256(
            domain: "ttdd.persistent-state-journal.content.v1",
            content: try CanonicalJSON.encode(envelope.content)
        )
        try CanonicalJSON.encode(envelope).write(to: journalURL)

        XCTAssertThrowsError(try makeJournal(maxTotalBytes: 1024).restore()) { error in
            guard case BoundedStateJournalError.entryExceedsByteBudget = error else {
                return XCTFail("Expected entryExceedsByteBudget, got \(error)")
            }
        }
    }

    func testFirstWriteSyncsNewDirectoryChainThroughNodeRoot() throws {
        let journal = try makeJournal(relativePath: "alpha/beta/checkpoints.json")
        var syncedDirectories: [String] = []
        journal.directorySyncObserver = { syncedDirectories.append($0) }

        _ = try journal.record(makeCheckpoint(position: 1))
        XCTAssertEqual(syncedDirectories, ["alpha/beta", "alpha", "."])
    }
}
