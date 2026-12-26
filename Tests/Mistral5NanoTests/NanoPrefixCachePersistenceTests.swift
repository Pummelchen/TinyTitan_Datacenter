import Core
import Foundation
@testable import Mistral5Nano
import XCTest

final class NanoPrefixCachePersistenceTests: XCTestCase {
    func testStreamingCodecAndStoreRoundTrip() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-prefix-persist-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("metrics.json"),
            quotaBytes: 64 * 1024 * 1024,
            rank: 0,
            enabled: true)
        let tokens = Array(1...64)
        let cursor = NanoMTPDraftEngine.CursorSnapshot(
            nextPosition: 63, ownedKVRows: 10, replicatedKVRows: 20, indexerRows: 5)
        let sparse = NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
            replicatedK: [1, 2, 3], replicatedV: [4, 5, 6],
            ownedK: [7, 8], ownedV: [9, 10], indexerKeys: [11, 12])
        let snapshot = NanoPrefixCacheSnapshot(
            tokenIDs: tokens,
            createdAt: Date(),
            ttlSeconds: 3600,
            isPinned: true,
            finalWideStreamsBF16: [100, 200, 300],
            gdpSnapshots: [(qConv: [1.5, 2.5], kConv: [3.5], vConv: [4.5], recurrent: [5.5])],
            sparseOwnedCounts: [10],
            sparseReplicatedCounts: [20],
            mtpCursor: cursor,
            selfContainedSparse: [sparse],
            selfContainedMTP: NanoPrefixCacheSnapshot.ShortContextMTPSnapshot(
                cursor: cursor, sparse: sparse, finalTargetHidden: [0.25, 0.5]))

        NanoPrefixCachePersistence.store(snapshot, cache: cache)
        let loaded = NanoPrefixCachePersistence.loadLongest(
            promptTokens: tokens + [999], cache: cache)
        XCTAssertEqual(loaded?.tokenIDs, tokens)
        XCTAssertEqual(loaded?.isPinned, true)
        XCTAssertEqual(loaded?.finalWideStreamsBF16, [100, 200, 300])
        XCTAssertEqual(loaded?.gdpSnapshots.first?.vConv, [4.5])
        XCTAssertEqual(loaded?.sparseOwnedCounts, [10])
        XCTAssertEqual(loaded?.sparseReplicatedCounts, [20])
        XCTAssertEqual(loaded?.selfContainedSparse?.first?.ownedV, [9, 10])
        XCTAssertEqual(loaded?.selfContainedMTP?.finalTargetHidden, [0.25, 0.5])
        XCTAssertEqual(loaded?.mtpCursor?.nextPosition, 63)
        XCTAssertNil(
            NanoPrefixCachePersistence.loadLongest(
                promptTokens: tokens + [999], minTokenCount: tokens.count + 1, cache: cache))
        var metrics = cache.snapshotMetrics()
        XCTAssertEqual(metrics.caches["prefix_snapshot"]?.entries, 1)
        XCTAssertEqual(metrics.caches["prefix_snapshot"]?.hits, 0)
        NanoPrefixCachePersistence.recordRestoreMetric(for: loaded, cache: cache)
        metrics = cache.snapshotMetrics()
        XCTAssertEqual(metrics.caches["prefix_snapshot"]?.hits, 1)

        let blobs = try FileManager.default.contentsOfDirectory(
            at: cache.blobDirectory, includingPropertiesForKeys: nil)
        let snapshotFiles = blobs.filter { $0.pathExtension == "bin" }
        XCTAssertEqual(snapshotFiles.count, 1)
        let snapshotURL = try XCTUnwrap(snapshotFiles.first)
        let attributes = try FileManager.default.attributesOfItem(atPath: snapshotURL.path)
        let fileSize = (attributes[.size] as? NSNumber)?.intValue ?? 0
        XCTAssertEqual(fileSize % 16_384, 0)
        var raw = try Data(contentsOf: snapshotURL)
        XCTAssertEqual(String(decoding: raw.prefix(8), as: UTF8.self), "TTDDPX03")
        XCTAssertNotNil(NanoPrefixCachePersistence.decode(raw))
        let corruptIndex = raw.count / 2
        raw[corruptIndex] ^= 0xFF
        XCTAssertNil(NanoPrefixCachePersistence.decode(raw))
    }
}
