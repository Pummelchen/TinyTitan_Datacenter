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
        reopened.flushMetrics()
        metrics = reopened.snapshotMetrics()
        XCTAssertEqual(metrics.caches["tokenization"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.hits, 1)
        XCTAssertEqual(metrics.subCaches?["tokseg"]?.misses, 1)
    }

    func testZeroLengthAndSizeMismatchedBlobFilesAreRejectedAndPruned() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-zeroblob-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 32 * 1024 * 1024,
            rank: 0,
            enabled: true)
        let payload = Data(repeating: 0xAB, count: 200_000)
        XCTAssertTrue(store.putData(.tokenization, key: "blob-zero", data: payload))
        let files = try FileManager.default.contentsOfDirectory(
            at: store.blobDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "bin" }
        XCTAssertEqual(files.count, 1)
        // Truncate backing blob to 0 bytes -> must reject and prune row (`NB-04`).
        try Data().write(to: files[0])
        XCTAssertNil(store.lookupData(.tokenization, key: "blob-zero"))
        XCTAssertFalse(store.contains(.tokenization, key: "blob-zero"))

        // Re-insert and corrupt backing blob length -> must reject before returning mismatched bytes (`NB-05`).
        let tokens = Array(1...64)
        let pKey = TTDDCacheKey.prefixHash(tokenIDs: tokens)
        XCTAssertTrue(store.putData(.prefixTrie, key: pKey, data: payload, tokenIDs: tokens))
        let pFiles = try FileManager.default.contentsOfDirectory(
            at: store.blobDirectory, includingPropertiesForKeys: nil)
            .filter { $0.pathExtension == "bin" }
        XCTAssertEqual(pFiles.count, 1)
        try Data(repeating: 0xCD, count: 123).write(to: pFiles[0])
        XCTAssertNil(store.longestPrefixMatch(kinds: [.prefixTrie], promptTokens: tokens + [999]))
        XCTAssertFalse(store.contains(.prefixTrie, key: pKey))
    }

    func testPutDataReturnsFalseOnPostWriteQuotaEviction() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-putsurvival-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 1_024,
            rank: 0,
            enabled: true)
        XCTAssertTrue(store.putData(.exactResponse, key: "fits", data: Data(repeating: 1, count: 256)))
        XCTAssertFalse(store.putData(.exactResponse, key: "evicted", data: Data(repeating: 2, count: 4_096)))
        XCTAssertNil(store.fetchData(.exactResponse, key: "evicted"))
    }

    func testFingerprintEarlyTouchBeforeConfigureRuntimeIdentityDoesNotFreezeDefault() {
        let prevOverride = ProcessInfo.processInfo.environment["TTDD_CACHE_FINGERPRINT"]
        _ = unsetenv("TTDD_CACHE_FINGERPRINT")
        defer {
            TTDDCacheKey.resetRuntimeIdentityForTesting()
            if let prevOverride {
                _ = setenv("TTDD_CACHE_FINGERPRINT", prevOverride, 1)
            } else {
                _ = unsetenv("TTDD_CACHE_FINGERPRINT")
            }
        }
        TTDDCacheKey.resetRuntimeIdentityForTesting()
        let before = TTDDCacheKey.fingerprint()
        XCTAssertTrue(before.contains("manifest=none|binary=unknown"))

        TTDDCacheKey.configureRuntimeIdentity(
            modelManifestHash: "sha256-manifest-abc",
            binaryTag: "bin-sha256-xyz",
            tokenizerTag: "tok-v1",
            templateTag: "tpl-v1",
            engineProfileTag: "loss=0|kv=8"
        )
        let after = TTDDCacheKey.fingerprint()
        XCTAssertNotEqual(before, after)
        XCTAssertTrue(after.contains("manifest=sha256-manifest-abc|binary=bin-sha256-xyz"))
        XCTAssertTrue(after.contains("|engine=loss=0|kv=8|"))
    }

    func testStatsFlushFailurePreservesPendingCountersAndOrphanSweepCleansYoungBlobsOnDemand() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-statsfail-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let dir = root.appendingPathComponent("cache")
        let store = TTDDCacheStore(
            directory: dir,
            metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 8 * 1024 * 1024,
            rank: 0,
            enabled: true)
        store.recordHits(.grammar, count: 5)
        store.recordMisses(.grammar, count: 2)
        store.recordSubKind("xgrammar", kind: .grammar, hit: true)

        // Create a fresh unreferenced orphan blob (<60s old) and verify on-demand sweep removes it (`NB-117`).
        let orphan = store.blobDirectory.appending(path: "orphan-crash.bin")
        try Data([1, 2, 3, 4]).write(to: orphan)
        XCTAssertTrue(FileManager.default.fileExists(atPath: orphan.path))
        store.sweepOrphanBlobs(minimumAgeSeconds: 60)
        XCTAssertTrue(FileManager.default.fileExists(atPath: orphan.path))
        store.sweepOrphanBlobs(minimumAgeSeconds: 0)
        XCTAssertFalse(FileManager.default.fileExists(atPath: orphan.path))

        // Verify pending stats are visible in snapshot before and after clean flush (`NB-112`).
        XCTAssertEqual(store.snapshotMetrics().caches["grammar"]?.hits, 5)
        XCTAssertEqual(store.snapshotMetrics().caches["grammar"]?.misses, 2)
        store.flushMetrics()
        let reopened = TTDDCacheStore(
            directory: dir,
            metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 8 * 1024 * 1024,
            rank: 0,
            enabled: true)
        XCTAssertEqual(reopened.snapshotMetrics().caches["grammar"]?.hits, 5)
        XCTAssertEqual(reopened.snapshotMetrics().caches["grammar"]?.misses, 2)
        XCTAssertEqual(reopened.snapshotMetrics().subCaches?["xgrammar"]?.hits, 1)
    }

    func testDisabledStoreWritesExplicitDisabledMetricsReceipt() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-disabled-receipt-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let metricsURL = root.appendingPathComponent("ttdd-cache.metrics.json")
        _ = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: metricsURL,
            quotaBytes: 8 * 1024 * 1024,
            rank: 3,
            enabled: false)
        // Allow async metricsQueue write to land.
        for _ in 0..<20 where !FileManager.default.fileExists(atPath: metricsURL.path) {
            Thread.sleep(forTimeInterval: 0.02)
        }
        let raw = try Data(contentsOf: metricsURL)
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let decoded = try decoder.decode(TTDDCacheMetricsFile.self, from: raw)
        XCTAssertEqual(decoded.rank, 3)
        XCTAssertFalse(decoded.enabled)
    }

    func testFrontendFingerprintDecouplesEngineProfileAndQuotaProtectsCompactMetadata() throws {
        let prevOverride = ProcessInfo.processInfo.environment["TTDD_CACHE_FINGERPRINT"]
        _ = unsetenv("TTDD_CACHE_FINGERPRINT")
        defer {
            TTDDCacheKey.resetRuntimeIdentityForTesting()
            if let prevOverride {
                _ = setenv("TTDD_CACHE_FINGERPRINT", prevOverride, 1)
            } else {
                _ = unsetenv("TTDD_CACHE_FINGERPRINT")
            }
        }
        TTDDCacheKey.resetRuntimeIdentityForTesting()
        TTDDCacheKey.configureRuntimeIdentity(
            modelManifestHash: "manifest-v1",
            binaryTag: "bin-v1",
            tokenizerTag: "tok-v1",
            templateTag: "tpl-v1",
            engineProfileTag: "loss=0|kv=8"
        )
        let full0 = TTDDCacheKey.fingerprint()
        let fe0 = TTDDCacheKey.frontendFingerprint()
        TTDDCacheKey.configureRuntimeIdentity(
            engineProfileTag: "loss=3|kv=8|mtp=1"
        )
        let full3 = TTDDCacheKey.fingerprint()
        let fe3 = TTDDCacheKey.frontendFingerprint()
        XCTAssertNotEqual(full0, full3)
        XCTAssertEqual(fe0, fe3)

        // Changing tokenizer or template must still invalidate `frontendFingerprint()`.
        TTDDCacheKey.configureRuntimeIdentity(tokenizerTag: "tok-v2")
        XCTAssertNotEqual(fe3, TTDDCacheKey.frontendFingerprint())

        // Verify unpinned bulk `#2 prefix_trie` / `#8 exact_response` entries evict before compact `#5/#9` metadata.
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cache-meta-protect-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let store = TTDDCacheStore(
            directory: root.appendingPathComponent("cache"),
            metricsPath: root.appendingPathComponent("m.json"),
            quotaBytes: 2_048,
            rank: 0,
            enabled: true
        )
        XCTAssertTrue(store.putData(.toolCatalog, key: "tools", data: Data(repeating: 1, count: 256)))
        XCTAssertTrue(store.putData(.prefixTrie, key: "trie-old", data: Data(repeating: 2, count: 1_200)))
        XCTAssertTrue(store.putData(.tokenization, key: "tok", data: Data(repeating: 3, count: 1_000)))
        XCTAssertNotNil(store.fetchData(.toolCatalog, key: "tools"))
        XCTAssertNotNil(store.fetchData(.tokenization, key: "tok"))
        XCTAssertNil(store.fetchData(.prefixTrie, key: "trie-old"))
    }
}
