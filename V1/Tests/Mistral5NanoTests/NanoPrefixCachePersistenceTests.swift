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
        let created = Date(timeIntervalSince1970: 1_700_000_000)
        let snapshot = NanoPrefixCacheSnapshot(
            tokenIDs: tokens,
            createdAt: created,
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
        XCTAssertEqual(
            loaded?.createdAt.timeIntervalSince1970 ?? 0,
            created.timeIntervalSince1970, accuracy: 0.001)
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

    func testTruncatedOrMalformedBlobsDecodeNilWithoutCrash() throws {
        let tokens = Array(1...32)
        let sparse = NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
            replicatedK: [11, 22], replicatedV: [33, 44],
            ownedK: [55, 66], ownedV: [77, 88], indexerKeys: [99, 111])
        let snapshot = NanoPrefixCacheSnapshot(
            tokenIDs: tokens,
            createdAt: Date(timeIntervalSince1970: 1_700_000_500),
            ttlSeconds: 60,
            isPinned: true,
            finalWideStreamsBF16: [1, 2, 3],
            gdpSnapshots: [(qConv: [1], kConv: [2], vConv: [3], recurrent: [4])],
            sparseOwnedCounts: [1],
            sparseReplicatedCounts: [1],
            mtpCursor: nil,
            selfContainedSparse: [sparse],
            selfContainedMTP: nil)
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-prefix-corrupt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("metrics.json"),
            quotaBytes: 8 * 1024 * 1024,
            rank: 0,
            enabled: true)
        XCTAssertNil(NanoPrefixCachePersistence.decode(Data([0, 1, 2, 3])))
        XCTAssertNil(NanoPrefixCachePersistence.decode(Data(repeating: 0xFF, count: 128)))

        // Store a real valid `TTDDPX03` snapshot, then exercise valid-header truncation, payload
        // corruption, digest mismatch, and non-zero alignment tail rejection (`NB-11`).
        NanoPrefixCachePersistence.store(snapshot, cache: cache)
        let blobFiles = try FileManager.default.contentsOfDirectory(
            at: cache.blobDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "bin" }
        XCTAssertEqual(blobFiles.count, 1)
        let validBytes = try Data(contentsOf: blobFiles[0])
        XCTAssertNotNil(NanoPrefixCachePersistence.decode(validBytes))

        // 1. Truncated inside header (< 20 + 32 bytes):
        XCTAssertNil(NanoPrefixCachePersistence.decode(validBytes.prefix(19)))
        // 2. Valid 20-byte header with truncated payload/digest:
        XCTAssertNil(NanoPrefixCachePersistence.decode(validBytes.prefix(64)))
        // 3. Single-bit flip in payload (valid header, SHA-256 digest mismatch):
        var badPayload = validBytes
        badPayload[24] ^= 0x01
        XCTAssertNil(NanoPrefixCachePersistence.decode(badPayload))
        // 4. Non-zero byte in 16 KiB alignment padding tail:
        var badPadding = validBytes
        badPadding[badPadding.count - 1] = 0x7F
        XCTAssertNil(NanoPrefixCachePersistence.decode(badPadding))

        // Corrupt on-disk blob and verify `loadLongest` prunes the corrupt entry and returns nil cleanly.
        try badPayload.write(to: blobFiles[0])
        XCTAssertNil(NanoPrefixCachePersistence.loadLongest(promptTokens: tokens + [99], cache: cache))
        XCTAssertFalse(NanoPrefixCachePersistence.containsSnapshot(tokenIDs: tokens, isPinned: true, cache: cache))
    }

    func testNearCollisionFloatFieldsAndRelaxLogitUpperBoundInProfileCacheTag() {
        // `NB-01`: Sub-1e-7 float deltas that previously rounded identically under `%.6f` must produce
        // distinct `canonicalCacheTag` values via exact IEEE-754 bit patterns.
        let p1 = NanoQualityLossProfile.fromEnvironment([
            "TTDD_NANO_ROUTER_MASS": "0.9000001",
            "TTDD_NANO_MTP_RELAX_LOGIT": "1.2500001",
            "TTDD_NANO_MTP_PROB_RATIO": "0.1500001",
        ])
        let p2 = NanoQualityLossProfile.fromEnvironment([
            "TTDD_NANO_ROUTER_MASS": "0.9000002",
            "TTDD_NANO_MTP_RELAX_LOGIT": "1.2500002",
            "TTDD_NANO_MTP_PROB_RATIO": "0.1500002",
        ])
        XCTAssertNotEqual(p1.routerCumulativeMassCap.bitPattern, p2.routerCumulativeMassCap.bitPattern)
        XCTAssertNotEqual(
            p1.canonicalCacheTag(shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: true),
            p2.canonicalCacheTag(shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: true)
        )

        // `NB-87` + `NEW-W1-03`: `TTDD_NANO_MTP_RELAX_LOGIT` clamps finite upper bound to 32.0 and rejects `inf`/`nan`.
        let huge = NanoQualityLossProfile.fromEnvironment(["TTDD_NANO_MTP_RELAX_LOGIT": "999999"])
        XCTAssertEqual(huge.mtpRelaxLogitTolerance, 32.0)
        let infEnv = NanoQualityLossProfile.fromEnvironment([
            "TTDD_NANO_QUALITY_LOSS_PCT": "0",
            "TTDD_NANO_MTP_RELAX_LOGIT": "inf",
            "TTDD_NANO_ROUTER_MASS": "nan",
        ])
        XCTAssertTrue(infEnv.mtpRelaxLogitTolerance.isFinite)
        XCTAssertEqual(infEnv.mtpRelaxLogitTolerance, 0.0)
        XCTAssertTrue(infEnv.routerCumulativeMassCap.isFinite)
    }

    func testDeterministicCrossRankBlockCheckpointSchedule() {
        // `NB-110` / `NB-124`: Block checkpoint boundaries must depend only on shared snapshotted config.
        NanoDistributedBackend.refreshPrefixEnvironmentSnapshot(from: [
            "TTDD_CACHE_BLOCK_TOKENS": "2048",
            "TTDD_CACHE_DENSE_BLOCK_TOKENS": "512",
            "TTDD_CACHE_DENSE_LIMIT_TOKENS": "4096",
            "TTDD_NANO_MAX_SELF_CONTAINED_TOKENS": "16384",
        ])
        defer { NanoDistributedBackend.refreshPrefixEnvironmentSnapshot() }

        var rank0Stops: [Int] = []
        var cursor = 0
        let total = 5_000
        while let next = NanoDistributedBackend.nextBlockCheckpointBoundary(after: cursor, limit: total) {
            rank0Stops.append(next)
            cursor = next
        }
        // Pinned system milestone is 896 (inside the quant-finance prompt); regular blocks 512,
        // 1024, 1536, 2048, 2560, 3072, 3584 and 4096 are captured normally.
        XCTAssertEqual(rank0Stops, [512, 1_024, 1_536, 2_048, 2_560, 3_072, 3_584, 4_096])
    }

    func testQualityProfileFingerprintTagDistinguishesOverrides() {
        let env = ProcessInfo.processInfo.environment
        let base = NanoQualityLossProfile.fromEnvironment(env)
        var q8Env = env
        q8Env["TTDD_NANO_Q8_TRUNK"] = "1"
        let q8 = NanoQualityLossProfile.fromEnvironment(q8Env)
        XCTAssertNotEqual(
            base.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false),
            q8.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false))
        var skipEnv = env
        skipEnv["TTDD_NANO_SKIP_MOE_BLOCKS"] = "5,12"
        let skipped = NanoQualityLossProfile.fromEnvironment(skipEnv)
        XCTAssertNotEqual(
            base.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false),
            skipped.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false))
        var topKEnv = env
        topKEnv["TTDD_NANO_TOP_K"] = "4"
        let topK = NanoQualityLossProfile.fromEnvironment(topKEnv)
        XCTAssertNotEqual(
            base.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false),
            topK.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false))
        XCTAssertEqual(
            base.canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false),
            NanoQualityLossProfile.fromEnvironment(env).canonicalCacheTag(
                shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false))
    }


    func testStoreClampsHeaderTTLToDatabaseExpiry() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-prefix-ttl-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let cache = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("metrics.json"),
            quotaBytes: 8 * 1024 * 1024, rank: 0, enabled: true)
        let tokens = Array(1...32)
        let sparse = NanoPrefixCacheSnapshot.ShortContextSparseBlockSnapshot(
            replicatedK: [], replicatedV: [], ownedK: [], ownedV: [], indexerKeys: [])
        let created = Date(timeIntervalSince1970: 1_700_000_100)
        let snapshot = NanoPrefixCacheSnapshot(
            tokenIDs: tokens,
            createdAt: created,
            ttlSeconds: 0.25,
            isPinned: false,
            finalWideStreamsBF16: [1, 2, 3],
            gdpSnapshots: [(qConv: [1], kConv: [2], vConv: [3], recurrent: [4])],
            sparseOwnedCounts: [0],
            sparseReplicatedCounts: [0],
            mtpCursor: nil,
            selfContainedSparse: [sparse],
            selfContainedMTP: nil)
        NanoPrefixCachePersistence.store(snapshot, cache: cache)
        let loaded = NanoPrefixCachePersistence.loadLongest(
            promptTokens: tokens + [999], cache: cache)
        XCTAssertEqual(loaded?.ttlSeconds ?? 0, 1.0, accuracy: 0.0001)
        XCTAssertEqual(
            loaded?.createdAt.timeIntervalSince1970 ?? 0,
            created.timeIntervalSince1970, accuracy: 0.001)
    }

}
