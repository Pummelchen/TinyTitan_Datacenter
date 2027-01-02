import Foundation
import MetalBackend
import Mistral5Nano
@testable import TTDDv3
import XCTest

final class V2RadixCoWStatePoolTests: XCTestCase {
    func testBudgetConstantsAndMTPBounds() throws {
        XCTAssertEqual(V2MemoryArena.totalWiredBytes, 4_227_891_200)
        XCTAssertEqual(V2MemoryArena.totalPOSIXBytes, 822_083_584)
        XCTAssertEqual(V2RadixCoWStatePool.mtpKVPoolBytes, 2_822_976)
        XCTAssertLessThanOrEqual(V2RadixCoWStatePool.mtpKVPoolBytes, 2_936_012)
        XCTAssertEqual(V2RadixCoWStatePool.tier2AddressPageCount, 6_112)
        XCTAssertEqual(V2RadixCoWStatePool.tier2InitialQ8Pages, 359)
        XCTAssertEqual(V2RadixCoWStatePool.tier2DefaultMaxPages, 360)
        XCTAssertEqual(V2RadixCoWStatePool.maxRAMKVTokensDefault, 42_752)
        XCTAssertEqual(V2RadixCoWStatePool.maxRAMKVTokensQ4, 63_168)
        XCTAssertEqual(V2RadixCoWStatePool.tier2AllQ4MaxPages * V2RadixCoWStatePool.q4KVPageBytes,
                       100_122_624)
        // The architecture's 704-page q4 target does not fit the sealed 95.5 MiB region.
        XCTAssertGreaterThan(704 * V2RadixCoWStatePool.q4KVPageBytes,
                             V2MemoryArena.posixTier2KVBytes)

        XCTAssertEqual(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: 0), 0)
        XCTAssertEqual(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: 63), 63)
        XCTAssertEqual(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: 64), 64)
        XCTAssertEqual(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: 256), 64)
        XCTAssertEqual(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: 1_000_000),
                       64 + ((1_000_000 - 64) % 192))
        XCTAssertThrowsError(try V2RadixCoWStatePool.mtpCommittedSlotChecked(forPosition: -1))
        XCTAssertThrowsError(try V2RadixCoWStatePool.mtpCommittedSlotChecked(
            forPosition: V2RadixCoWStatePool.maxContextTokens
        ))
        V2Trace.emit([
            "task": "V2-M1.3",
            "gate": "layout_arithmetic",
            "max_ram_tokens_default": V2RadixCoWStatePool.maxRAMKVTokensDefault,
            "max_ram_tokens_q4": V2RadixCoWStatePool.maxRAMKVTokensQ4,
            "architecture_q4_target_tokens": 64_768,
            "architecture_q4_target_representable": false
        ])
    }

    func testXXH64KnownVectors() {
        XCTAssertEqual(V2RadixCoWStatePool.hashChunk64(parentHash: 0, tokens: [Int]()), 0xEF46DB3751D8E999)
        XCTAssertEqual(V2RadixCoWStatePool.hashChunk64(parentHash: 0, tokens: [0]), 0x34C96ACDCADB1BBB)
        XCTAssertEqual(V2RadixCoWStatePool.hashChunk64(parentHash: 0, tokens: [1]), 0x9F29CB17A2A49995)
        XCTAssertEqual(V2RadixCoWStatePool.hashChunk64(parentHash: 0, tokens: [1, 2, 3]), 0x8799E152E5C0CDFA)
        XCTAssertEqual(
            V2RadixCoWStatePool.hashChunk64(parentHash: 0xCBF29CE484222325, tokens: [1, 2, 3]),
            0xFB209F7E7724BA70
        )
    }

    func testFragmentedRadixChainsMatchAlignedAppendsWithoutWrongSharing() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        let a = (0..<32).map { 1_000 + $0 }
        let b = (0..<32).map { 2_000 + $0 }
        let c = (0..<64).map { 3_000 + $0 }
        let a2 = (0..<32).map { 4_000 + $0 }
        let b2 = (0..<32).map { 5_000 + $0 }
        for session in 0..<3 { try pool.openSession(session) }

        // Sessions 0 and 1 complete different partial first pages, then append the
        // same C chunk. C must have different parent hashes and must not be shared.
        try pool.appendTokens(sessionID: 0, tokens: a)
        try pool.appendTokens(sessionID: 0, tokens: b)
        try pool.appendTokens(sessionID: 0, tokens: c)
        try pool.appendTokens(sessionID: 1, tokens: a2)
        try pool.appendTokens(sessionID: 1, tokens: b2)
        try pool.appendTokens(sessionID: 1, tokens: c)
        // Session 2 uses one aligned append and must share session 0's two pages.
        try pool.appendTokens(sessionID: 2, tokens: a + b + c)

        let view0 = pool.sessionView(0)
        let view1 = pool.sessionView(1)
        let view2 = pool.sessionView(2)
        XCTAssertEqual(view0.tokenLength, 128)
        XCTAssertEqual(view1.tokenLength, 128)
        XCTAssertEqual(view2.tokenLength, 128)
        XCTAssertEqual(view0.logicalPageIDs[0], view2.logicalPageIDs[0])
        XCTAssertEqual(view0.logicalPageIDs[1], view2.logicalPageIDs[1])
        XCTAssertNotEqual(view0.logicalPageIDs[0], view1.logicalPageIDs[0])
        XCTAssertNotEqual(view0.logicalPageIDs[1], view1.logicalPageIDs[1])
        XCTAssertEqual(pool.physicalAllocatedTokens, 4 * 64)
        try pool.validateInvariants()
    }

    func test16Session8800TokenPrefixForkCoWMetadata() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        let sharedPrefix = (0..<8_800).map { ($0 * 37 + 101) & 65_535 }
        try pool.appendTokens(sessionID: 0, tokens: sharedPrefix)
        XCTAssertEqual(pool.sessionView(0).tokenLength, 8_800)
        try pool.validateInvariants()

        let start = DispatchTime.now().uptimeNanoseconds
        for session in 1..<16 {
            try pool.forkSession(from: 0, to: session)
        }
        let forkMs = Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0
        XCTAssertEqual(pool.physicalAllocatedTokens, 8_800)
        try pool.validateInvariants()

        try pool.appendTokens(sessionID: 1, tokens: [42_001])
        XCTAssertEqual(pool.sessionView(0).tokenLength, 8_800)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 8_801)
        XCTAssertEqual(pool.physicalAllocatedTokens, 8_833)
        try pool.validateInvariants()
        for session in 0..<16 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
        V2Trace.emit([
            "task": "V2-M1.3",
            "gate": "metadata_only_not_physical_timing_gate",
            "fork_16x_8800_metadata_ms": forkMs
        ])
    }

    func testDeferredPageCannotBePromotedAfterSessionClose() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.appendTokens(sessionID: 0, tokens: Array(0..<64))
        let pid = pool.sessionView(0).logicalPageIDs[0]
        _ = try pool.ensurePagesInTier1IOGPU(logicalPageIDs: [pid], epoch: 1, activeGPUEpoch: 0)
        try pool.closeSession(0)
        XCTAssertThrowsError(try pool.ensurePagesInTier1IOGPU(logicalPageIDs: [pid]))
        try pool.releaseTier1Leases(epoch: 1)
        XCTAssertThrowsError(try pool.ensurePagesInTier1IOGPU(logicalPageIDs: [pid]))
        try pool.validateInvariants()
    }

    func test40500And52000TokenMetadataAllocation() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        for session in 0..<4 {
            try pool.openSession(session)
            let unique = (0..<10_125).map { session * 20_000 + $0 }
            try pool.appendTokens(sessionID: session, tokens: unique)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 40_500)
        try pool.validateInvariants()
        let promoted = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: Array(pool.sessionView(0).logicalPageIDs.prefix(32))
        )
        XCTAssertEqual(promoted.count, 32)
        try pool.validateInvariants()

        for session in 0..<4 {
            let extra = (0..<2_875).map { 100_000 + session * 10_000 + $0 }
            try pool.appendTokens(sessionID: session, tokens: extra)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 52_000)
        XCTAssertGreaterThan(pool.tier2Q4Compactions, 0)
        XCTAssertEqual(pool.kvSSDReads, 0)
        XCTAssertEqual(pool.indexerSSDReads, 0)
        try pool.validateInvariants()
        V2Trace.emit([
            "task": "V2-M1.3",
            "gate": "metadata_only_not_ssd_or_latency_gate",
            "physical_tokens_tested": pool.physicalAllocatedTokens,
            "tier2_logical_pages": pool.tier2LogicalPageCount,
            "tier2_free_address_pages": pool.tier2FreeAddressPages
        ])
    }

    func testTier3DiskKVSpillPromotionAndFull16SessionCapacity() throws {
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-v3-kv-disk-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let pool = V2RadixCoWStatePool(arena: nil, kvDiskDirectory: tempDir)
        XCTAssertTrue(pool.diskEnabled)
        XCTAssertNotNil(pool.diskFilePath)
        let fileSize = try FileManager.default.attributesOfItem(
            atPath: pool.diskFilePath!
        )[.size] as? NSNumber
        XCTAssertEqual(
            fileSize?.intValue,
            V2RadixCoWStatePool.tier3MaxPages * V2RadixCoWStatePool.tier3PageStrideBytes
        )

        // Sixteen concurrent 4K sessions fill all 1,024 wired indexer blocks (65,536 tokens).
        // T1 (308) + T2 q8 (359) cover 667 pages; the remaining 357 pages must spill
        // to the F_NOCACHE Tier-3 file instead of exhausting RAM pages.
        for session in 0..<16 {
            try pool.openSession(session)
            let unique = (0..<4_096).map { (session * 5_000 + $0) & 65_535 }
            try pool.appendTokens(sessionID: session, tokens: unique)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 65_536)
        XCTAssertGreaterThan(pool.kvSSDSpills, 0)
        XCTAssertGreaterThan(pool.tier3DiskPages, 0)
        XCTAssertEqual(pool.tier2Q4Compactions, 0)
        try pool.validateInvariants()

        // `V3-IDEA-51`: context beyond the wired 65,536-token indexer capacity
        // must fail closed with an explicit `outOfKVPages(65536)` error without
        // corrupting pooled metadata.
        XCTAssertThrowsError(
            try pool.appendTokens(sessionID: 0, tokens: Array(0..<64).map { $0 & 65_535 })
        ) { error in
            guard case V2RadixCoWStatePool.StatePoolError.outOfKVPages(let allocated) = error else {
                XCTFail("expected outOfKVPages at 65,536-token cap, got \(error)")
                return
            }
            XCTAssertEqual(allocated, V2RadixCoWStatePool.maxWiredIndexerTokens)
        }
        try pool.validateInvariants()

        let view = pool.sessionView(0)
        let bindings = try pool.describeLogicalPages(view.logicalPageIDs)
        guard let diskBinding = bindings.first(where: {
            if case .tier3Disk(_, _) = $0.location { return true }
            return false
        }) else {
            XCTFail("expected at least one Tier-3 disk KV page")
            return
        }
        let promotionsBefore = pool.tier3Loads
        let readsBefore = pool.kvSSDReads
        let promoted = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: [diskBinding.logicalPageID],
            epoch: 1,
            activeGPUEpoch: 0
        )
        XCTAssertEqual(promoted.count, 1)
        XCTAssertEqual(pool.tier3Loads, promotionsBefore + 1)
        XCTAssertEqual(pool.kvSSDReads, readsBefore + 1)
        let after = try pool.describeLogicalPages([diskBinding.logicalPageID])
        if case .tier1IOGPU = after[0].location {
            // expected
        } else {
            XCTFail("disk page did not promote into Tier-1 IOGPU")
        }
        try pool.validateInvariants()

        for session in 0..<16 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        XCTAssertEqual(pool.tier3DiskPages, 0)
        try pool.validateInvariants()
    }

    func testSessionGDPAndCheckpointBounds() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        XCTAssertThrowsError(try pool.appendTokens(sessionID: 0, tokens: [1]))
        try pool.openSession(0)
        try pool.appendTokens(sessionID: 0, tokens: [1, 2, 3])
        let scratch = try pool.acquireSpeculativeGDPSlots(count: 16)
        XCTAssertEqual(scratch.count, 16)
        XCTAssertThrowsError(try pool.acquireSpeculativeGDPSlots(count: 21))
        pool.releaseSpeculativeGDPSlots(scratch)
        XCTAssertEqual(try pool.acquireSpeculativeGDPSlots(count: 16).count, 16)

        var checkpointSlots: [Int] = []
        for hash in 1...5 {
            checkpointSlots.append(try pool.saveGDSPrefixCheckpoint(prefixHash: UInt64(hash), sourceSession: 0))
        }
        XCTAssertEqual(Set(checkpointSlots).count, 5)
        XCTAssertEqual(try pool.saveGDSPrefixCheckpoint(prefixHash: 1, sourceSession: 0), checkpointSlots[0])
        XCTAssertThrowsError(try pool.saveGDSPrefixCheckpoint(prefixHash: 6, sourceSession: 0))
        try pool.releaseGDSPrefixCheckpoint(forPrefixHash: 1)
        let sixthCheckpoint = try pool.saveGDSPrefixCheckpoint(prefixHash: 6, sourceSession: 0)
        XCTAssertTrue((32..<37).contains(sixthCheckpoint))
        try pool.closeSession(0)
        XCTAssertThrowsError(try pool.appendTokens(sessionID: 0, tokens: [4]))
        XCTAssertThrowsError(try pool.forkSession(from: 0, to: 1))
        try pool.validateInvariants()
    }

    func testO1SpineWithSpeculativeGDPSlotSwapAndLogicalPageBindings() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.appendTokens(sessionID: 0, tokens: Array(0..<96))
        XCTAssertEqual(pool.sessionView(0).spineGDPSlot, 0)

        let bindings = try pool.describeLogicalPages(pool.sessionView(0).logicalPageIDs)
        XCTAssertEqual(bindings.count, 2)
        XCTAssertEqual(bindings[0].tokenFill, 64)
        XCTAssertEqual(bindings[1].tokenFill, 32)
        XCTAssertNotEqual(bindings[0].indexerBaseSlot, bindings[1].indexerBaseSlot)

        var scratch = try pool.acquireSpeculativeGDPSlots(count: 5)
        XCTAssertEqual(scratch.count, 5)
        let winningScratchSlot = scratch[2]
        let previousSpine = try pool.swapSessionSpineWithSpeculativeGDPSlot(
            sessionID: 0,
            speculativeSlot: winningScratchSlot
        )
        XCTAssertEqual(previousSpine, 0)
        XCTAssertEqual(pool.sessionView(0).spineGDPSlot, winningScratchSlot)
        scratch[2] = previousSpine

        // Old spine slot `0` is now a valid speculative scratch slot and releases cleanly back to the pool!
        pool.releaseSpeculativeGDPSlots(scratch)
        try pool.closeSession(0)
        try pool.validateInvariants()
    }

    func testTokenPrefixAlignedCaptureRestoreAndGDPOwnership() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        let tokens = Array(0..<128)
        let firstPage = Array(tokens.prefix(64))
        try pool.openSession(0)
        try pool.openSession(1)
        try pool.appendTokens(sessionID: 0, tokens: firstPage)

        let initial = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0,
            tokenCount: 64,
            prefixTokens: firstPage
        )
        XCTAssertEqual(pool.physicalAllocatedTokens, 64)
        XCTAssertEqual(initial.logicalPageIDs, pool.sessionView(0).logicalPageIDs)
        XCTAssertEqual(initial.partialTokenCount, 0)
        let slot = initial.gdpCheckpointSlot
        XCTAssertTrue((32..<37).contains(slot))
        XCTAssertEqual(pool.gdsprefixCheckpointSlot(forPrefixHash: initial.prefixHash), slot)
        XCTAssertThrowsError(try pool.releaseGDSPrefixCheckpoint(forPrefixHash: initial.prefixHash))

        try pool.appendTokens(sessionID: 0, tokens: Array(tokens.suffix(64)))
        let aligned = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0,
            tokenCount: 64,
            prefixTokens: firstPage
        )
        XCTAssertEqual(aligned.gdpCheckpointSlot, slot)
        XCTAssertEqual(pool.physicalAllocatedTokens, 128)

        try pool.appendTokens(sessionID: 1, tokens: Array(9_000..<9_064))
        XCTAssertEqual(pool.physicalAllocatedTokens, 192)
        try pool.restoreTokenPrefixCheckpoint(
            into: 1,
            checkpoint: aligned,
            expectedPrefixTokens: firstPage
        )
        XCTAssertEqual(pool.sessionView(1).tokenLength, 64)
        XCTAssertEqual(pool.sessionView(1).logicalPageIDs, aligned.logicalPageIDs)
        XCTAssertEqual(pool.sessionView(1).spineGDPSlot, 1)
        XCTAssertEqual(pool.physicalAllocatedTokens, 128)
        try pool.validateInvariants()

        try pool.releaseTokenPrefixCheckpoint(aligned)
        try pool.releaseTokenPrefixCheckpoint(initial)
        XCTAssertNil(pool.gdsprefixCheckpointSlot(forPrefixHash: aligned.prefixHash))
        XCTAssertThrowsError(try pool.releaseTokenPrefixCheckpoint(aligned))
        XCTAssertThrowsError(try pool.restoreTokenPrefixCheckpoint(into: 1, checkpoint: aligned))
        XCTAssertThrowsError(try pool.releaseGDSPrefixCheckpoint(forPrefixHash: aligned.prefixHash))
        try pool.closeSession(0)
        try pool.closeSession(1)
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    func testTokenPrefixPartialTailCoWAndSiblingIsolation() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        for session in 0..<3 { try pool.openSession(session) }
        let prefix = Array(0..<32)
        try pool.appendTokens(sessionID: 0, tokens: prefix)
        let checkpoint = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0,
            tokenCount: 32,
            prefixTokens: prefix
        )
        XCTAssertEqual(checkpoint.partialTokenCount, 32)
        XCTAssertEqual(pool.physicalAllocatedTokens, 32)

        try pool.restoreTokenPrefixCheckpoint(into: 1, checkpoint: checkpoint)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 32)
        XCTAssertEqual(pool.sessionView(1).logicalPageIDs, checkpoint.logicalPageIDs)
        XCTAssertEqual(pool.physicalAllocatedTokens, 32)

        // Divergent writes clone only the affected partial tails. The checkpoint
        // and the other sibling retain the original 32-token page.
        try pool.appendTokens(sessionID: 0, tokens: [999])
        XCTAssertEqual(pool.physicalAllocatedTokens, 65)
        try pool.appendTokens(sessionID: 1, tokens: [1_000])
        XCTAssertEqual(pool.physicalAllocatedTokens, 98)
        try pool.restoreTokenPrefixCheckpoint(into: 2, checkpoint: checkpoint)
        XCTAssertEqual(pool.sessionView(2).tokenLength, 32)
        XCTAssertEqual(pool.sessionView(2).logicalPageIDs, checkpoint.logicalPageIDs)
        XCTAssertEqual(pool.physicalAllocatedTokens, 98)
        try pool.validateInvariants()

        try pool.releaseTokenPrefixCheckpoint(checkpoint)
        XCTAssertEqual(pool.physicalAllocatedTokens, 98)
        for session in 0..<3 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    func testTokenPrefixHistoricalPartialTailClone() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        let prefix = Array(0..<32)
        try pool.appendTokens(sessionID: 0, tokens: prefix)
        let current = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0,
            tokenCount: 32,
            prefixTokens: prefix
        )
        try pool.appendTokens(sessionID: 0, tokens: Array(32..<64))
        XCTAssertEqual(pool.physicalAllocatedTokens, 96)

        // The source page has grown beyond the requested partial prefix. Capture
        // must clone/truncate that one tail instead of leaking the suffix.
        let historical = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0,
            tokenCount: 32,
            prefixTokens: prefix
        )
        XCTAssertEqual(historical.partialTokenCount, 32)
        XCTAssertNotEqual(historical.logicalPageIDs[0], pool.sessionView(0).logicalPageIDs[0])
        XCTAssertEqual(pool.physicalAllocatedTokens, 128)
        try pool.restoreTokenPrefixCheckpoint(into: 1, checkpoint: historical)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 32)
        XCTAssertEqual(pool.physicalAllocatedTokens, 128)

        try pool.appendTokens(sessionID: 1, tokens: [777])
        XCTAssertEqual(pool.sessionView(0).tokenLength, 64)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 33)
        XCTAssertEqual(pool.physicalAllocatedTokens, 161)
        try pool.validateInvariants()

        try pool.releaseTokenPrefixCheckpoint(current)
        try pool.releaseTokenPrefixCheckpoint(historical)
        XCTAssertEqual(pool.physicalAllocatedTokens, 97)
        try pool.closeSession(0)
        try pool.closeSession(1)
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    func testTokenPrefixValidationOwnerAndReleaseLifecycle() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        let otherPool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        try otherPool.openSession(0)
        try pool.appendTokens(sessionID: 0, tokens: [1, 2, 3])

        XCTAssertThrowsError(try pool.captureTokenPrefixCheckpoint(sessionID: 0, tokenCount: -1))
        XCTAssertThrowsError(try pool.captureTokenPrefixCheckpoint(sessionID: 0, tokenCount: 4))
        XCTAssertThrowsError(try pool.captureTokenPrefixCheckpoint(
            sessionID: 0, tokenCount: 2, prefixTokens: [1, 2, 3]
        ))
        XCTAssertThrowsError(try pool.captureTokenPrefixCheckpoint(
            sessionID: 0, tokenCount: 2, prefixTokens: [1, 999]
        ))

        let checkpoint = try pool.captureTokenPrefixCheckpoint(sessionID: 0, tokenCount: 3)
        XCTAssertThrowsError(try pool.restoreTokenPrefixCheckpoint(
            into: 1, checkpoint: checkpoint, expectedPrefixTokens: [1, 999, 3]
        ))
        XCTAssertThrowsError(try pool.restoreTokenPrefixCheckpoint(
            into: 1, checkpoint: checkpoint, expectedPrefixTokens: [1, 2]
        ))
        XCTAssertEqual(pool.sessionView(1).tokenLength, 0)
        XCTAssertThrowsError(try otherPool.restoreTokenPrefixCheckpoint(into: 0, checkpoint: checkpoint))
        XCTAssertThrowsError(try otherPool.releaseTokenPrefixCheckpoint(checkpoint))

        try pool.releaseTokenPrefixCheckpoint(checkpoint)
        XCTAssertThrowsError(try pool.releaseTokenPrefixCheckpoint(checkpoint))
        XCTAssertThrowsError(try pool.restoreTokenPrefixCheckpoint(into: 1, checkpoint: checkpoint))
        XCTAssertThrowsError(try pool.releaseGDSPrefixCheckpoint(forPrefixHash: 999))
        try pool.closeSession(0)
        try pool.closeSession(1)
        try otherPool.closeSession(0)
        try pool.validateInvariants()
        try otherPool.validateInvariants()
    }

    /// Physical arena Tier-3 disk spill + promotion round-trip: fill every Tier-2
    /// POSIX q8 page with a byte pattern, force one spill, promote it back into
    /// Tier-1 IOGPU, and verify the bytes survived the F_NOCACHE round trip.
    func testPhysicalArenaTier3DiskKVSpillRoundTrip() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 with production v1 paused to run physical Tier-3 KV gate")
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
        let tempDir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-v3-kv-physical-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: tempDir) }
        let pool = V2RadixCoWStatePool(arena: arena, kvDiskDirectory: tempDir)
        XCTAssertTrue(pool.diskEnabled)
        try pool.openSession(0)
        defer { try? pool.closeSession(0) }

        // 667 full pages exactly fill T1 (308) + T2 q8 (359), leaving zero disk pages.
        let initialTokenCount = 667 * V2RadixCoWStatePool.kvPageTokens
        try pool.appendTokens(
            sessionID: 0,
            tokens: (0..<initialTokenCount).map { $0 & 65_535 }
        )
        XCTAssertEqual(pool.tier3DiskPages, 0)
        let bindings = try pool.describeLogicalPages(pool.sessionView(0).logicalPageIDs)
        let posixBase = arena.posixTier2KV
        var marked = 0
        for binding in bindings {
            if case .tier2PosixQ8(let start) = binding.location {
                memset(posixBase.advanced(by: start * V2Constants.pageSize), 0xA5, 64)
                marked += 1
            }
        }
        XCTAssertEqual(marked, V2RadixCoWStatePool.tier2InitialQ8Pages)

        // Append one new page to trigger a T1 demotion + oldest-T2 spill to disk.
        try pool.appendTokens(
            sessionID: 0,
            tokens: Array(initialTokenCount..<(initialTokenCount + 64))
        )
        XCTAssertGreaterThan(pool.kvSSDSpills, 0)
        XCTAssertGreaterThan(pool.tier3DiskPages, 0)
        let all = try pool.describeLogicalPages(pool.sessionView(0).logicalPageIDs)
        guard let diskBinding = all.first(where: {
            if case .tier3Disk(_, _) = $0.location { return true }
            return false
        }) else {
            XCTFail("expected one Tier-3 disk page after overflow append")
            return
        }
        _ = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: [diskBinding.logicalPageID],
            epoch: 1,
            activeGPUEpoch: 0
        )
        let restored = try pool.describeLogicalPages([diskBinding.logicalPageID])
        guard case .tier1IOGPU(let slot) = restored[0].location else {
            XCTFail("disk page did not promote to Tier-1 IOGPU")
            return
        }
        let pagePtr = arena.stateAndKVBuffer.contents().advanced(
            by: V2RadixCoWStatePool.tier1KVPoolOffset
                + slot * V2RadixCoWStatePool.q8KVPageBytes
        )
        for offset in 0..<64 {
            XCTAssertEqual(pagePtr.load(fromByteOffset: offset, as: UInt8.self), 0xA5)
        }
        try pool.validateInvariants()
        V2Trace.emit([
            "task": "V2-M1.3",
            "gate": "physical_tier3_disk_kv_roundtrip",
            "node": resolved.label,
            "rank": resolved.manifest.rank,
            "kv_ssd_spills": pool.kvSSDSpills,
            "kv_ssd_reads": pool.kvSSDReads,
            "tier3_loads": pool.tier3Loads
        ])
    }

    /// Byte-for-byte comparison against the production native affine codecs.
    func testQ8Q4ConversionMatchesNativeCodec() throws {
        let q8Bytes = V2RadixCoWStatePool.q8KVPageBytes
        let q4Bytes = V2RadixCoWStatePool.q4KVPageBytes
        let q8 = UnsafeMutableRawPointer.allocate(byteCount: q8Bytes, alignment: 16)
        let q4 = UnsafeMutableRawPointer.allocate(byteCount: q4Bytes, alignment: 16)
        let roundQ8 = UnsafeMutableRawPointer.allocate(byteCount: q8Bytes, alignment: 16)
        let expectedQ4 = UnsafeMutableRawPointer.allocate(byteCount: q4Bytes, alignment: 16)
        let expectedQ8 = UnsafeMutableRawPointer.allocate(byteCount: q8Bytes, alignment: 16)
        defer {
            q8.deallocate(); q4.deallocate(); roundQ8.deallocate()
            expectedQ4.deallocate(); expectedQ8.deallocate()
        }
        memset(q8, 0, q8Bytes); memset(q4, 0, q4Bytes); memset(roundQ8, 0, q8Bytes)
        memset(expectedQ4, 0, q4Bytes); memset(expectedQ8, 0, q8Bytes)

        let q8Mode = NanoKVCompressionMode.q8Group64
        let q4Mode = NanoKVCompressionMode.q4Group64
        var source = [UInt16](repeating: 0, count: 256)
        var dequantized = [UInt16](repeating: 0, count: 256)
        var q4Values = [UInt16](repeating: 0, count: 256)
        let halfRows = q8Bytes / q8Mode.encodedHalfRowBytes
        for half in 0..<halfRows {
            for i in 0..<256 {
                let value = Float((half * 31 + i * 17) % 511 - 255) * 0.125
                source[i] = BF16.fromFloat(value)
            }
            source.withUnsafeBytes { raw in
                q8Mode.packHalfRow(
                    fromBF16: raw.baseAddress!.assumingMemoryBound(to: UInt16.self),
                    into: q8.advanced(by: half * q8Mode.encodedHalfRowBytes)
                )
            }
            dequantized.withUnsafeMutableBytes { raw in
                q8Mode.unpackHalfRow(
                    from: q8.advanced(by: half * q8Mode.encodedHalfRowBytes),
                    intoBF16: raw.baseAddress!.assumingMemoryBound(to: UInt16.self)
                )
            }
            dequantized.withUnsafeBytes { raw in
                q4Mode.packHalfRow(
                    fromBF16: raw.baseAddress!.assumingMemoryBound(to: UInt16.self),
                    into: expectedQ4.advanced(by: half * q4Mode.encodedHalfRowBytes)
                )
            }
            q4Values.withUnsafeMutableBytes { raw in
                q4Mode.unpackHalfRow(
                    from: expectedQ4.advanced(by: half * q4Mode.encodedHalfRowBytes),
                    intoBF16: raw.baseAddress!.assumingMemoryBound(to: UInt16.self)
                )
            }
            q4Values.withUnsafeBytes { raw in
                q8Mode.packHalfRow(
                    fromBF16: raw.baseAddress!.assumingMemoryBound(to: UInt16.self),
                    into: expectedQ8.advanced(by: half * q8Mode.encodedHalfRowBytes)
                )
            }
        }

        V2RadixCoWStatePool.packQ8PageToQ4(srcQ8: q8, dstQ4: q4)
        V2RadixCoWStatePool.unpackQ4PageToQ8(srcQ4: q4, dstQ8: roundQ8)
        if let difference = firstDifference(q4, expectedQ4, count: q4Bytes) {
            XCTFail("q4 conversion differs from native codec at byte \(difference)")
            return
        }
        if let difference = firstDifference(roundQ8, expectedQ8, count: q8Bytes) {
            XCTFail("q4->q8 conversion differs from native codec at byte \(difference)")
            return
        }

        // Verify bit-exact parity against `packQ8PageToQ4ScalarReference` / `unpackQ4PageToQ8ScalarReference`
        // including zero-scale and non-finite scale/bias edge groups (`V3-IDEA-22` / `V3-IDEA-51`).
        let scalarQ4 = UnsafeMutableRawPointer.allocate(byteCount: q4Bytes, alignment: 16)
        let scalarQ8 = UnsafeMutableRawPointer.allocate(byteCount: q8Bytes, alignment: 16)
        defer { scalarQ4.deallocate(); scalarQ8.deallocate() }
        // Inject zero-scale and NaN-scale edge groups at groups 0 and 1:
        q8.storeBytes(of: UInt16(0).littleEndian, toByteOffset: 64, as: UInt16.self)
        q8.storeBytes(of: BF16.fromFloat(-1.25).littleEndian, toByteOffset: 66, as: UInt16.self)
        q8.storeBytes(of: UInt16(0x7FC0).littleEndian, toByteOffset: 68 + 64, as: UInt16.self)

        V2RadixCoWStatePool.packQ8PageToQ4(srcQ8: q8, dstQ4: q4)
        V2RadixCoWStatePool.packQ8PageToQ4ScalarReference(srcQ8: q8, dstQ4: scalarQ4)
        if let diff = firstDifference(q4, scalarQ4, count: q4Bytes) {
            XCTFail("NEON q8->q4 differs from scalar reference at byte \(diff)")
            return
        }
        V2RadixCoWStatePool.unpackQ4PageToQ8(srcQ4: q4, dstQ8: roundQ8)
        V2RadixCoWStatePool.unpackQ4PageToQ8ScalarReference(srcQ4: scalarQ4, dstQ8: scalarQ8)
        if let diff = firstDifference(roundQ8, scalarQ8, count: q8Bytes) {
            XCTFail("NEON q4->q8 differs from scalar reference at byte \(diff)")
            return
        }
    }

    func testTier1TopologyGenerationAndIncrementalSessionPrefixPin() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        try pool.appendTokens(sessionID: 0, tokens: Array(0..<10))
        let initEnsured = try pool.ensureAndDescribeTier1Pages(
            logicalPageIDs: pool.sessionView(0).logicalPageIDs,
            epoch: 100,
            activeGPUEpoch: 0
        )
        let gen0 = initEnsured.generation
        guard case .tier1IOGPU(let slot0) = initEnsured.bindings[0].location else {
            XCTFail("expected Tier-1 page")
            return
        }

        // Appending tokens 10..<63 inside the same unshared Tier-1 partial tail page must NOT bump generation,
        // allowing `tryPinUnchangedTier1SessionPrefix` to succeed in `O(pages)`!
        for step in 10..<63 {
            try pool.appendTokens(sessionID: 0, tokens: [step])
            let pinned = pool.tryPinUnchangedTier1SessionPrefix(
                sessionID: 0,
                expectedGeneration: gen0,
                expectedTokenLength: step + 1,
                epoch: UInt64(101 + step)
            )
            XCTAssertEqual(pinned?.tailT1Slot, slot0)
            XCTAssertEqual(pinned?.tailTokenFill, step + 1)
        }

        // Appending token 63 completes page 0 (64 tokens); appending token 64 allocates a new logical page -> generation bumps!
        try pool.appendTokens(sessionID: 0, tokens: [63, 64])
        XCTAssertNil(
            pool.tryPinUnchangedTier1SessionPrefix(
                sessionID: 0,
                expectedGeneration: gen0,
                expectedTokenLength: 65,
                epoch: 200
            )
        )

        // Re-sync after page boundary, then fork session 0 -> session 1 and verify CoW clone on partial tail bumps generation!
        let gen1 = try pool.ensureAndDescribeTier1Pages(
            logicalPageIDs: pool.sessionView(0).logicalPageIDs,
            epoch: 201,
            activeGPUEpoch: 0
        ).generation
        try pool.forkSession(from: 0, to: 1)
        try pool.appendTokens(sessionID: 0, tokens: [65])
        XCTAssertNil(
            pool.tryPinUnchangedTier1SessionPrefix(
                sessionID: 0,
                expectedGeneration: gen1,
                expectedTokenLength: 66,
                epoch: 202
            ),
            "CoW clone of shared partial tail must invalidate cached T1 topology generation"
        )
        try pool.validateInvariants()
        try pool.closeSession(0)
        try pool.closeSession(1)
    }

    func testDSASumLayerPageMaxNEONMatchesScalarWithEdgeValues() {
        let numLayers = 8
        let clampedTokens = 260
        var scores = [Float](repeating: -10.0, count: numLayers * clampedTokens)
        for sp in 0..<numLayers {
            for t in 0..<clampedTokens {
                scores[sp * clampedTokens + t] = Float((sp * 19 + t * 7) % 97 - 48) * 0.25
            }
        }
        // Inject NaN and +Inf values to verify finite-only filtering matches scalar loop bit-for-bit!
        scores[0 * clampedTokens + 70] = .nan
        scores[3 * clampedTokens + 91] = .infinity
        scores[5 * clampedTokens + 115] = -.infinity

        for (tokStart, tokEnd) in [(64, 128), (192, 256), (192, 259), (70, 71)] {
            let neonSum = scores.withUnsafeBufferPointer { buf in
                ttddDSASumLayerPageMax(
                    buf.baseAddress!,
                    Int32(numLayers),
                    Int32(clampedTokens),
                    Int32(tokStart),
                    Int32(tokEnd)
                )
            }
            var scalarSum: Float = 0
            for sp in 0..<numLayers {
                var best = -Float.infinity
                for t in tokStart..<tokEnd {
                    let s = scores[sp * clampedTokens + t]
                    if s.isFinite && s > best { best = s }
                }
                if best.isFinite { scalarSum += best }
            }
            XCTAssertEqual(neonSum.bitPattern, scalarSum.bitPattern, "mismatch on range \(tokStart)..<\(tokEnd)")
        }
    }

    private func firstDifference(
        _ lhs: UnsafeRawPointer,
        _ rhs: UnsafeRawPointer,
        count: Int
    ) -> Int? {
        let a = lhs.assumingMemoryBound(to: UInt8.self)
        let b = rhs.assumingMemoryBound(to: UInt8.self)
        for index in 0..<count where a[index] != b[index] { return index }
        return nil
    }

    /// Physical `V2MemoryArena`-backed `16`-session `8,800`-token prefix fork, `52,000`-token zero-SSD Tier-2 `q4`
    /// compaction, `65,536`-token wired `q8` DSA Indexer residency, and `<= 2.80 MiB` Sliding-Sink MTP KV hardware gate (`V2-M1.3`).
    func testPhysicalArenaRadixCoWForkAndZeroSSD52KTokenHardwareGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 with production v1 paused to run physical arena V2-M1.3 gate")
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

        // 1. Measure physical 16-session 8,800-token Radix-CoW prefix fork (`<= 1.50 ms`, `0` KV page copies!)
        try pool.openSession(0)
        let sharedPrefix = (0..<8_800).map { ($0 * 37 + 101) & 65_535 }
        try pool.appendTokens(sessionID: 0, tokens: sharedPrefix)
        _ = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: Array(pool.sessionView(0).logicalPageIDs.prefix(32)),
            epoch: 1,
            activeGPUEpoch: 0
        )

        let forkStartNs = DispatchTime.now().uptimeNanoseconds
        try pool.forkSessionBatch(from: 0, to: Array(1..<16))
        let forkMs = Double(DispatchTime.now().uptimeNanoseconds - forkStartNs) / 1_000_000.0
        XCTAssertLessThanOrEqual(forkMs, 1.50)
        XCTAssertEqual(pool.physicalAllocatedTokens, 8_800)
        try pool.releaseTier1Leases(epoch: 1)
        for session in 0..<16 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)

        // 2. Allocate 52,000 physical tokens across 4 sessions in real `stateAndKVBuffer` + `posixTier2KV`
        //    exercising real `packQ8PageToQ4` / `unpackQ4PageToQ8` page movement with `0` KV or Indexer SSD reads!
        for session in 0..<4 {
            try pool.openSession(session)
            let unique = (0..<13_000).map { session * 20_000 + $0 }
            try pool.appendTokens(sessionID: session, tokens: unique)
        }
        XCTAssertEqual(pool.physicalAllocatedTokens, 52_000)
        XCTAssertGreaterThan(pool.tier2Q4Compactions, 0)
        let promoted = try pool.ensurePagesInTier1IOGPU(
            logicalPageIDs: Array(pool.sessionView(0).logicalPageIDs.suffix(32)),
            epoch: 2,
            activeGPUEpoch: 1
        )
        XCTAssertEqual(promoted.count, 32)
        try pool.releaseTier1Leases(epoch: 2)
        XCTAssertEqual(pool.kvSSDReads, 0)
        XCTAssertEqual(pool.indexerSSDReads, 0)
        XCTAssertLessThanOrEqual(V2RadixCoWStatePool.mtpKVPoolBytes, 2_936_012)
        try pool.validateInvariants()
        for session in 0..<4 { try pool.closeSession(session) }

        V2Trace.emit([
            "task": "V2-M1.3",
            "gate": "physical_arena_radix_cow_and_65k_indexer",
            "node": resolved.label,
            "rank": resolved.manifest.rank,
            "fork_16x_8800_ms": Double(String(format: "%.3f", forkMs)) ?? forkMs,
            "physical_tokens_tested": 52_000,
            "kv_ssd_reads": pool.kvSSDReads,
            "indexer_ssd_reads": pool.indexerSSDReads,
            "mtp_kv_bytes": V2RadixCoWStatePool.mtpKVPoolBytes
        ])
    }
}
