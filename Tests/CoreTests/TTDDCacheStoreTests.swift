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
}
