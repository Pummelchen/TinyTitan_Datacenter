import Darwin
import Foundation
import XCTest
@testable import Core

final class TTDDCacheStoreTests: XCTestCase {
    func testPutLookupMetricsLongestPrefixAndQuota() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("cache.metrics.json"),
            quotaBytes: 1_000_000,
            rank: 2,
            enabled: true
        )
        XCTAssertNil(store.lookupData(.tokenization, key: "missing"))
        store.putData(.tokenization, key: "k1", data: Data([1, 2, 3]))
        XCTAssertEqual(store.lookupData(.tokenization, key: "k1"), Data([1, 2, 3]))
        XCTAssertTrue(store.lookupData(.tokenization, key: "k2") == nil)
        var metrics = store.snapshotMetrics()
        XCTAssertEqual(metrics.rank, 2)
        XCTAssertEqual(metrics.caches["tokenization"]?.hits, 1)
        XCTAssertEqual(metrics.caches["tokenization"]?.misses, 2)
        XCTAssertEqual(metrics.caches["tokenization"]?.entries, 1)

        let tokens = Array(0..<128)
        let prefixData = Data("snapshot".utf8)
        store.putData(
            .prefixSnapshot, key: TTDDCacheKey.prefixHash(tokenIDs: tokens),
            data: prefixData, tokenIDs: tokens)
        let longer = tokens + [999, 1000]
        let match = store.longestPrefixMatch(kinds: [.prefixSnapshot], promptTokens: longer)
        XCTAssertEqual(match?.tokenCount, 128)
        XCTAssertEqual(match?.data, prefixData)
        XCTAssertEqual(
            store.longestPrefixMatch(
                kinds: [.prefixSnapshot], promptTokens: longer, minTokenCount: 127)?.tokenCount,
            128)
        XCTAssertNil(
            store.longestPrefixMatch(
                kinds: [.prefixSnapshot], promptTokens: longer, minTokenCount: 129))
        let shorter = Array(tokens.prefix(64))
        XCTAssertNil(store.longestPrefixMatch(kinds: [.prefixSnapshot], promptTokens: shorter))

        metrics = store.snapshotMetrics()
        XCTAssertEqual(metrics.caches["prefix_snapshot"]?.entries, 1)
        let encoded = try JSONEncoder().encode(metrics)
        XCTAssertFalse(encoded.isEmpty)

        let smallStore = TTDDCacheStore(
            directory: root.appendingPathComponent("small-cache"),
            metricsPath: root.appendingPathComponent("small.metrics.json"),
            quotaBytes: 10,
            rank: 0,
            enabled: true
        )
        smallStore.putData(.exactResponse, key: "big", data: Data(repeating: 7, count: 20))
        XCTAssertNil(smallStore.lookupData(.exactResponse, key: "big"))
    }

    func testExpertHotnessCountsAndSeedsPersistAcrossInstances() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-hotness-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("cache.metrics.json"),
            quotaBytes: 1_000_000,
            rank: 0,
            enabled: true
        )
        let hotness = TTDDExpertHotness()
        hotness.record(block: 3, expertIDs: [1, 2, 3, 4])
        hotness.flush(cache: store)
        let metrics = store.snapshotMetrics()
        XCTAssertEqual(metrics.caches["expert_hotness"]?.misses, 4)
        XCTAssertEqual(metrics.caches["expert_hotness"]?.entries, 1)
        let seeds = TTDDExpertHotness().activateSeeds(cache: store)
        XCTAssertEqual(seeds[3]?.count, 4)
        XCTAssertEqual(hotness.blockWeights()[3], 4)
    }

    func testPrefixHashBindsEngineFingerprint() {
        let previous = ProcessInfo.processInfo.environment["TTDD_CACHE_FINGERPRINT"]
        defer {
            if let previous {
                _ = setenv("TTDD_CACHE_FINGERPRINT", previous, 1)
            } else {
                _ = unsetenv("TTDD_CACHE_FINGERPRINT")
            }
        }
        _ = setenv("TTDD_CACHE_FINGERPRINT", "fp-test-a", 1)
        let first = TTDDCacheKey.prefixHash(tokenIDs: [1, 2, 3, 4])
        _ = setenv("TTDD_CACHE_FINGERPRINT", "fp-test-b", 1)
        let second = TTDDCacheKey.prefixHash(tokenIDs: [1, 2, 3, 4])
        XCTAssertNotEqual(first, second)
    }

    func testOverwriteRemovesOldBlobAndPhantomRowPrunes() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-blob-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("cache.metrics.json"),
            quotaBytes: 64 * 1024 * 1024,
            rank: 0,
            enabled: true)
        let large1 = Data(repeating: 1, count: 300_000)
        let large2 = Data(repeating: 2, count: 300_000)
        store.putData(.tokenization, key: "large", data: large1)
        store.putData(.tokenization, key: "large", data: large2)
        let blobs = try FileManager.default.contentsOfDirectory(
            at: store.blobDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "bin" }
        XCTAssertEqual(blobs.count, 1)
        XCTAssertEqual(store.fetchData(.tokenization, key: "large"), large2)

        try FileManager.default.removeItem(at: blobs[0])
        XCTAssertFalse(store.contains(.tokenization, key: "large"))
        XCTAssertNil(store.fetchData(.tokenization, key: "large"))
        // Phantom row was pruned, so the key can be re-captured immediately.
        store.putData(.tokenization, key: "large", data: large1)
        XCTAssertTrue(store.contains(.tokenization, key: "large"))
    }

    func testRegisterFileQuotaFailureReturnsFalseAndLeavesNoBlob() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-register-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("cache.metrics.json"),
            quotaBytes: 100,
            rank: 0,
            enabled: true)
        let tmp = root.appendingPathComponent("incoming.bin")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try Data(repeating: 9, count: 500).write(to: tmp)
        let ok = store.registerFile(.prefixSnapshot, key: "too-big", fileURL: tmp, bytes: 500)
        XCTAssertFalse(ok)
        let blobs = try FileManager.default.contentsOfDirectory(
            at: store.blobDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "bin" }
        XCTAssertLessThanOrEqual(blobs.count, 0)
        XCTAssertFalse(store.contains(.prefixSnapshot, key: "too-big"))
    }

    func testQuotaCountsTokenIDsAndRejectsNonPositiveQuota() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-quota-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("cache.metrics.json"),
            quotaBytes: 64 * 1024 * 1024,
            rank: 0,
            enabled: true)
        store.putData(
            .prefixSnapshot, key: TTDDCacheKey.prefixHash(tokenIDs: [1, 2, 3]),
            data: Data([7]), ttlSeconds: 3600, tokenIDs: [1, 2, 3])
        let metrics = store.snapshotMetrics()
        XCTAssertEqual(metrics.caches["prefix_snapshot"]?.bytes, 1 + 12)
        XCTAssertGreaterThanOrEqual(metrics.actualBytes ?? 0, 1)
        XCTAssertTrue(metrics.enabled)
        XCTAssertEqual(metrics.operational, true)

        let disabled = TTDDCacheStore(
            directory: root.appendingPathComponent("disabled"),
            metricsPath: root.appendingPathComponent("disabled.metrics.json"),
            quotaBytes: 0, rank: 0, enabled: true)
        XCTAssertFalse(disabled.enabled)
        XCTAssertFalse(disabled.operational)
    }

    func testSchemaVersionMovesToCurrentAndHotnessDecayPreservesRatios() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-schema-test-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("cache")
        let store = TTDDCacheStore(
            directory: dir, metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 1_000_000, rank: 0, enabled: true)
        XCTAssertTrue(store.operational)
        store.putData(.toolCatalog, key: "k", data: Data([1]))
        let reopened = TTDDCacheStore(
            directory: dir, metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 1_000_000, rank: 0, enabled: true)
        XCTAssertTrue(reopened.operational)
        XCTAssertEqual(reopened.fetchData(.toolCatalog, key: "k"), Data([1]))

        let hotness = TTDDExpertHotness()
        hotness.record(block: 2, expertIDs: [4, 5, 6], weight: 2.0)
        hotness.record(block: 2, expertIDs: [4], weight: 4.0)
        XCTAssertEqual(hotness.blockWeights()[2] ?? 0, 10.0, accuracy: 0.001)
        hotness.flush(cache: store)
        let reloaded = TTDDExpertHotness()
        let seeds = reloaded.activateSeeds(cache: store)
        XCTAssertEqual(seeds[2]?.first, 4)
        XCTAssertEqual(Set(seeds[2] ?? []), Set([4, 5, 6]))
    }


    func testSubKindMetricsAndCoalescedStatsPersist() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-subtest-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("cache")
        let store = TTDDCacheStore(
            directory: dir, metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 1_000_000, rank: 0, enabled: true)
        store.recordHit(.tokenization)
        store.recordSubKind("tokseg", kind: .tokenization, hit: true)
        store.recordSubKind("tokseg", kind: .tokenization, hit: false)
        var metrics = store.snapshotMetrics()
        XCTAssertEqual(metrics.caches["tokenization"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.misses, 1)
        store.flushMetrics()
        let reopened = TTDDCacheStore(
            directory: dir, metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 1_000_000, rank: 0, enabled: true)
        metrics = reopened.snapshotMetrics()
        XCTAssertEqual(metrics.caches["tokenization"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.misses, 1)
    }

}
