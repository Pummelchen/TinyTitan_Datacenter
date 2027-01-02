import Core
import Foundation
import Metal
@testable import TTDDv3
import XCTest

final class V3PrefixDiskCacheTests: XCTestCase {
    func testPhysicalArenaPrefixSnapshotRoundTrip() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 to run physical prefix snapshot round-trip")
        }
        let resolved = try V2TestSupport.nodeDirectory()
        guard let device = MTLCreateSystemDefaultDevice(), let queue = device.makeCommandQueue() else {
            XCTFail("Metal device unavailable")
            return
        }
        let arena = try V2MemoryArena(
            device: device,
            commandQueue: queue,
            v2NodeDirectory: resolved.url
        )
        let pool = V2RadixCoWStatePool(arena: arena)
        try pool.openSession(0)
        try pool.openSession(1)
        defer {
            try? pool.closeSession(0)
            try? pool.closeSession(1)
        }
        let tokens = Array(0..<128).map { ($0 * 37 + 9) & 65_535 }
        try pool.appendTokens(sessionID: 0, tokens: tokens)
        let view0 = pool.sessionView(0)
        _ = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: view0.logicalPageIDs, epoch: nil, activeGPUEpoch: 0
        )
        let bindings = try pool.describeLogicalPages(view0.logicalPageIDs)
        let base = arena.stateAndKVBuffer.contents()
        let posix = arena.posixTier2KV
        let rowChunk = V2RadixCoWStatePool.kvPageTokens * V2RadixCoWStatePool.indexerRowBytes
        for (pageIdx, binding) in bindings.enumerated() {
            guard case .tier1IOGPU(let slot) = binding.location else {
                XCTFail("expected T1 page")
                return
            }
            let pagePtr = base.advanced(
                by: V2RadixCoWStatePool.tier1KVPoolOffset
                    + slot * V2RadixCoWStatePool.q8KVPageBytes
            )
            memset(pagePtr, Int32(0x30 + pageIdx), 64)
            for layer in 0..<V2RadixCoWStatePool.sparseLayerCount {
                let idxPtr = base.advanced(
                    by: V2RadixCoWStatePool.indexerPoolOffset
                        + layer * V2RadixCoWStatePool.maxWiredIndexerTokens
                            * V2RadixCoWStatePool.indexerRowBytes
                        + binding.indexerBaseSlot * rowChunk
                )
                memset(idxPtr, Int32(0x80 + layer + pageIdx), 32)
            }
        }
        _ = posix
        let gdpSlot = view0.spineGDPSlot
        let gdpPtr = base.advanced(
            by: V2RadixCoWStatePool.gdpPoolOffset
                + gdpSlot * V2RadixCoWStatePool.gdpFullModelSlotBytes
        )
        memset(gdpPtr, 0x6C, 64)
        let payload = try pool.exportPrefixSnapshot(
            sessionID: 0, tokenCount: 128, prefixTokens: tokens
        )
        // Wipe the live sources, then restore into session 1 and verify physical bytes.
        for binding in bindings {
            guard case .tier1IOGPU(let slot) = binding.location else { continue }
            memset(
                base.advanced(
                    by: V2RadixCoWStatePool.tier1KVPoolOffset
                        + slot * V2RadixCoWStatePool.q8KVPageBytes
                ),
                0,
                64
            )
            for layer in 0..<V2RadixCoWStatePool.sparseLayerCount {
                memset(
                    base.advanced(
                        by: V2RadixCoWStatePool.indexerPoolOffset
                            + layer * V2RadixCoWStatePool.maxWiredIndexerTokens
                                * V2RadixCoWStatePool.indexerRowBytes
                            + binding.indexerBaseSlot * rowChunk
                    ),
                    0,
                    32
                )
            }
        }
        memset(gdpPtr, 0, 64)
        try pool.restorePrefixSnapshot(into: 1, payload: payload)
        let view1 = pool.sessionView(1)
        XCTAssertEqual(view1.tokenLength, 128)
        let restoredBindings = try pool.describeLogicalPages(view1.logicalPageIDs)
        for (pageIdx, binding) in restoredBindings.enumerated() {
            guard case .tier1IOGPU(let slot) = binding.location else {
                XCTFail("expected restored T1 page")
                return
            }
            let pagePtr = base.advanced(
                by: V2RadixCoWStatePool.tier1KVPoolOffset
                    + slot * V2RadixCoWStatePool.q8KVPageBytes
            ).assumingMemoryBound(to: UInt8.self)
            XCTAssertEqual(pagePtr[0], UInt8(0x30 + pageIdx))
            for layer in 0..<V2RadixCoWStatePool.sparseLayerCount {
                let idxPtr = base.advanced(
                    by: V2RadixCoWStatePool.indexerPoolOffset
                        + layer * V2RadixCoWStatePool.maxWiredIndexerTokens
                            * V2RadixCoWStatePool.indexerRowBytes
                        + binding.indexerBaseSlot * rowChunk
                ).assumingMemoryBound(to: UInt8.self)
                XCTAssertEqual(idxPtr[0], UInt8(0x80 + layer + pageIdx))
            }
        }
        let restoredGdp = base.advanced(
            by: V2RadixCoWStatePool.gdpPoolOffset
                + view1.spineGDPSlot * V2RadixCoWStatePool.gdpFullModelSlotBytes
        ).assumingMemoryBound(to: UInt8.self)
        XCTAssertEqual(restoredGdp[0], 0x6C)
        try pool.validateInvariants()
    }

    func testSnapshotCodecRoundTripAndChecksumRejection() throws {
        let indexerBytes = V2RadixCoWStatePool.sparseLayerCount
            * V2RadixCoWStatePool.kvPageTokens
            * V2RadixCoWStatePool.indexerRowBytes
        var page = Data(count: V2RadixCoWStatePool.q8KVPageBytes)
        for i in stride(from: 0, to: page.count, by: 4096) { page[i] = UInt8(i & 0xFF) }
        var indexer = Data(count: indexerBytes)
        for i in stride(from: 0, to: indexer.count, by: 1024) { indexer[i] = 0xA5 }
        var gdp = Data(count: V2RadixCoWStatePool.gdpFullModelSlotBytes)
        gdp[0] = 0x5A
        let snapshot = V2PrefixSnapshot(
            tokens: Array(0..<64),
            createdAt: 1234.5,
            ttlSeconds: 3600,
            isPinned: true,
            pageData: [page],
            indexerData: [indexer],
            gdpData: gdp
        )
        guard let encoded = V2PrefixDiskCache.encode(snapshot) else {
            XCTFail("snapshot encode failed")
            return
        }
        let decoded = try XCTUnwrap(V2PrefixDiskCache.decode(encoded))
        XCTAssertEqual(decoded.tokens, snapshot.tokens)
        XCTAssertEqual(decoded.isPinned, true)
        XCTAssertEqual(decoded.pageData, snapshot.pageData)
        XCTAssertEqual(decoded.indexerData, snapshot.indexerData)
        XCTAssertEqual(decoded.gdpData, snapshot.gdpData)

        var corrupted = encoded
        corrupted[corrupted.count / 2] ^= 0xFF
        XCTAssertNil(V2PrefixDiskCache.decode(corrupted))

        let warm = [3: [7, 9, 11], 28: [1, 2]]
        let warmData = try XCTUnwrap(V2PrefixDiskCache.encodeWarm(warm))
        XCTAssertEqual(V2PrefixDiskCache.decodeWarm(warmData), warm)

        // Verify `maxSnapshotTokens` supports up to `65,536` wired tokens and streaming SHA-256 round-trips
        // `> 16,384`-token (`16,448`-token = `257`-page) snapshots cleanly (`V3-IDEA-49`)!
        XCTAssertGreaterThanOrEqual(V2PrefixDiskCache.maxSnapshotTokens, 65_536)
        let largePages = 257 // 16,448 tokens (> old 16,384 clamp!)
        let largeSnap = V2PrefixSnapshot(
            tokens: Array(0..<(largePages * 64)),
            createdAt: 4567.0,
            ttlSeconds: 7200,
            isPinned: false,
            pageData: Array(repeating: page, count: largePages),
            indexerData: Array(repeating: indexer, count: largePages),
            gdpData: gdp
        )
        let largeEncoded = try XCTUnwrap(V2PrefixDiskCache.encode(largeSnap))
        let largeDecoded = try XCTUnwrap(V2PrefixDiskCache.decode(largeEncoded))
        XCTAssertEqual(largeDecoded.tokens.count, largePages * 64)
        XCTAssertEqual(largeDecoded.pageData.count, largePages)
        XCTAssertEqual(largeDecoded.gdpData[0], 0x5A)
    }

    func testPoolPrefixExportRestoreAndCacheStoreLayers() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-v3-prefix-cache-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let store = TTDDCacheStore(
            directory: tempDir.appendingPathComponent("cache", isDirectory: true),
            metricsPath: tempDir.appendingPathComponent("metrics.json"),
            quotaBytes: 256 * 1024 * 1024,
            rank: 0,
            enabled: true
        )
        XCTAssertTrue(store.operational)

        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        let tokens = Array(0..<128).map { ($0 * 37 + 5) & 65_535 }
        try pool.appendTokens(sessionID: 0, tokens: tokens)
        let payload = try pool.exportPrefixSnapshot(
            sessionID: 0, tokenCount: 128, prefixTokens: tokens
        )
        XCTAssertEqual(payload.tokens, tokens)
        XCTAssertEqual(payload.q8Pages.count, 2)
        XCTAssertEqual(payload.indexerPages.count, 2)
        XCTAssertEqual(payload.gdpState.count, V2RadixCoWStatePool.gdpFullModelSlotBytes)

        let snapshot = V2PrefixSnapshot(
            tokens: payload.tokens,
            createdAt: Date().timeIntervalSince1970,
            ttlSeconds: 3600,
            isPinned: false,
            pageData: payload.q8Pages,
            indexerData: payload.indexerPages,
            gdpData: payload.gdpState
        )
        let warm = [3: [10, 11, 12]]
        XCTAssertTrue(V2PrefixDiskCache.store(snapshot, warmExperts: warm, cache: store))
        XCTAssertEqual(
            store.longestPrefixTokenCount(
                kinds: [.prefixSnapshot, .prefixTrie],
                promptTokens: tokens + [999],
                minTokenCount: 64,
                maxTokenCount: 128
            ),
            128
        )
        let loaded = try XCTUnwrap(V2PrefixDiskCache.loadExact(tokens: tokens, cache: store))
        XCTAssertEqual(loaded.kind, .prefixTrie)
        XCTAssertEqual(loaded.snapshot.tokens, tokens)
        XCTAssertEqual(V2PrefixDiskCache.loadWarm(tokens: tokens, cache: store), warm)

        let beforeView0 = pool.sessionView(0)
        try pool.restorePrefixSnapshot(into: 1, payload: payload)
        let view = pool.sessionView(1)
        XCTAssertEqual(view.tokenLength, 128)
        XCTAssertEqual(view.logicalPageIDs.count, 2)
        // Restore must not mutate Radix-CoW pages still shared with session 0.
        let view0After = pool.sessionView(0)
        XCTAssertEqual(view0After.logicalPageIDs, beforeView0.logicalPageIDs)
        XCTAssertTrue(Set(view0After.logicalPageIDs).isDisjoint(with: Set(view.logicalPageIDs)))
        try pool.validateInvariants()
        try pool.closeSession(0)
        try pool.closeSession(1)
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }
}
