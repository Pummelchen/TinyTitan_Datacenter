import Foundation
import TTDDv2
import XCTest

private struct V2RouterTraceRecord: Decodable {
    let session: Int
    let block: Int
    let expert: Int
    let epoch: UInt64
    let activeGPUEpoch: UInt64
}

private final class V2CacheTestErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var message: String?
    func record(_ error: Error) {
        lock.lock()
        if message == nil { message = String(describing: error) }
        lock.unlock()
    }
    var error: String? {
        lock.lock(); defer { lock.unlock() }; return message
    }
}

final class V2S3FIFOExpertCacheTests: XCTestCase {
    private static let moeBlocks: [Int] = [
        3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37
    ]

    private static func makePinnedEntries() -> [V2NodeManifest.HotExpertSlotEntry] {
        var entries: [V2NodeManifest.HotExpertSlotEntry] = []
        entries.reserveCapacity(28 * 96)
        var mxOff = UInt64(V2MemoryArena.pinnedMXFP4Offset)
        var hbOff = UInt64(V2MemoryArena.pinnedWarmHobbitOffset)
        for (ord, blk) in moeBlocks.enumerated() {
            let mxCount = (ord < 16) ? 53 : 52
            for e in 0..<96 {
                let isMX = e < mxCount
                let off = isMX ? mxOff : hbOff
                let sz = isMX ? V2Constants.mxfp4SliceBytes : V2Constants.hobbitSliceBytes
                entries.append(
                    V2NodeManifest.HotExpertSlotEntry(
                        moeOrdinal: ord,
                        blockIndex: blk,
                        expertID: UInt16(e),
                        isMXFP4: isMX,
                        fileOffset: 0,
                        arenaOffset: off,
                        byteCount: sz
                    )
                )
                if isMX { mxOff += UInt64(sz) } else { hbOff += UInt64(sz) }
            }
        }
        return entries
    }

    func testEmptyCacheDoesNotReportPerfectHitRate() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        XCTAssertEqual(cache.combinedHitRate, 0.0)
        XCTAssertEqual(cache.lookupCount, 0)
        XCTAssertEqual(cache.dynamicTier1SlotCapacity, 370)
        XCTAssertEqual(cache.tier2SlotCapacity, 1_200)
        try cache.validateInvariants()
    }

    func testShifted4160ProfileSupports611DynamicTier1SlotsAndScanProofPrefillStaging() throws {
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: [],
            profile: .shifted4160
        )
        XCTAssertEqual(cache.dynamicTier1SlotCapacity, 611)
        XCTAssertEqual(cache.tier2SlotCapacity, 959)
        XCTAssertEqual(cache.smallQueueCapacity, 191)
        XCTAssertEqual(cache.mainQueueCapacity, 768)

        // Pin all 611 Dynamic Tier-1 slots simultaneously at `epoch = 10` (`activeGPUEpoch = 10`)!
        for i in 0..<611 {
            let ord = i % Self.moeBlocks.count
            let exp = i / Self.moeBlocks.count
            let resolved = try cache.insertPrefillScanColdMiss(
                blockIdx: Self.moeBlocks[ord],
                expertID: exp,
                sliceData: nil,
                epoch: 10,
                activeGPUEpoch: 10
            )
            XCTAssertEqual(resolved.tier1DynamicIndex, i)
        }
        try cache.validateInvariants()
    }

    func testTracePathContainmentRejectsParentTraversal() {
        let root = NSHomeDirectory() + "/Downloads/TTDD/"
        XCTAssertThrowsError(try V2TestSupport.containedURL(root + "../outside.jsonl"))
        XCTAssertNoThrow(try V2TestSupport.containedURL(root + "models/mistral5nano-v2/trace.jsonl"))
    }

    func testPinnedLookupDoesNotAllocateDynamicSlot() throws {
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: Self.makePinnedEntries()
        )
        let hit = try cache.lookupOrPromote(
            blockIdx: Self.moeBlocks[0], expertID: 0, epoch: 1, activeGPUEpoch: 0
        )
        XCTAssertEqual(hit?.source, .tier1Pinned)
        XCTAssertEqual(hit?.tier1DynamicIndex, -1)
        XCTAssertEqual(cache.lookupCount, 1)
        try cache.validateInvariants()
    }

    /// Deterministic simulated interleavings with actual slot-owner assertions.
    /// Each operation advances the epoch, so current/prefetch pinning is exercised
    /// without creating an artificial all-slots-pinned batch.
    func test100KSimulatedEpochsZeroProtectedSlotCollisions() throws {
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: Self.makePinnedEntries()
        )
        var slotOwner: [Int: Int] = [:]
        var slotEpoch: [Int: UInt64] = [:]

        for step in 1...100_000 {
            let epoch = UInt64(step)
            let activeGPUEpoch = epoch > 1 ? epoch - 1 : 0
            let coldIndex = step - 1
            let ord = coldIndex % Self.moeBlocks.count
            let expertID = 96 + ((coldIndex / Self.moeBlocks.count) % 416)
            let block = Self.moeBlocks[ord]
            let key = ord * V2Constants.routedExpertsPerBlock + expertID

            let resolved: V2S3FIFOExpertCache.ResolvedSlot
            if let hit = try cache.lookupOrPromote(
                blockIdx: block, expertID: expertID, epoch: epoch, activeGPUEpoch: activeGPUEpoch
            ) {
                resolved = hit
            } else {
                resolved = try cache.insertColdMiss(
                    blockIdx: block,
                    expertID: expertID,
                    sliceData: nil,
                    epoch: epoch,
                    activeGPUEpoch: activeGPUEpoch
                )
            }

            let dynamic = resolved.tier1DynamicIndex
            if dynamic >= 0 {
                if let prior = slotOwner[dynamic], prior != key,
                   (slotEpoch[dynamic] ?? 0) >= activeGPUEpoch {
                    XCTFail("protected T1 slot \(dynamic) changed from key \(prior) to \(key) at epoch \(epoch)")
                    return
                }
                slotOwner[dynamic] = key
                slotEpoch[dynamic] = epoch
            }
            if step % 1_000 == 0 {
                try cache.validateInvariants()
            }
        }
        try cache.validateInvariants()
        XCTAssertEqual(cache.lookupCount, 100_000)
    }

    func testConcurrentDuplicateColdInsertHasOneOwner() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        let errors = V2CacheTestErrorBox()
        let block = Self.moeBlocks[0]
        DispatchQueue.concurrentPerform(iterations: 32) { _ in
            do {
                _ = try cache.insertColdMiss(
                    blockIdx: block,
                    expertID: 200,
                    sliceData: nil,
                    epoch: 1,
                    activeGPUEpoch: 0
                )
            } catch {
                errors.record(error)
            }
        }
        XCTAssertNil(errors.error)
        try cache.validateInvariants()
        let hit = try cache.lookupOrPromote(
            blockIdx: block, expertID: 200, epoch: 2, activeGPUEpoch: 1
        )
        XCTAssertEqual(hit?.source, .tier1Dynamic)
    }

    func testLateColdInsertPromotesExistingTier2WithoutDuplicateQueueEntry() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        // Fill beyond Dynamic T1. Key 0 loses its T1 copy at step 371 and is
        // demoted back to T2; its earlier T2 queue entry was already removed.
        for step in 1...371 {
            let index = step - 1
            let ord = index % Self.moeBlocks.count
            let expertID = index / Self.moeBlocks.count
            _ = try cache.insertColdMiss(
                blockIdx: Self.moeBlocks[ord],
                expertID: expertID,
                sliceData: nil,
                epoch: UInt64(step),
                activeGPUEpoch: UInt64(step - 1)
            )
        }
        try cache.validateInvariants()
        let promoted = try cache.insertColdMiss(
            blockIdx: Self.moeBlocks[0],
            expertID: 0,
            sliceData: nil,
            epoch: 372,
            activeGPUEpoch: 371
        )
        XCTAssertEqual(promoted.source, .tier2PosixPromoted)
        try cache.validateInvariants()
    }

    func testIdleZeroGPUEpochDoesNotBlockTier1Eviction() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        for step in 1...371 {
            let index = step - 1
            let ord = index % Self.moeBlocks.count
            _ = try cache.insertColdMiss(
                blockIdx: Self.moeBlocks[ord],
                expertID: index / Self.moeBlocks.count,
                sliceData: nil,
                epoch: UInt64(step),
                activeGPUEpoch: 0
            )
        }
        try cache.validateInvariants()
    }

    func testZeroEpochSentinelsAlsoAllowTier2Eviction() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        for step in 1...371 {
            let index = step - 1
            let ord = index % Self.moeBlocks.count
            _ = try cache.insertColdMiss(
                blockIdx: Self.moeBlocks[ord],
                expertID: index / Self.moeBlocks.count,
                sliceData: nil,
                epoch: 0,
                activeGPUEpoch: 0
            )
        }
        try cache.validateInvariants()
    }

    /// Replays recorded JSONL router traces when supplied by the qualification harness.
    /// Each non-empty line is:
    /// {"session":0,"block":3,"expert":100,"epoch":1,"activeGPUEpoch":0}
    /// No synthetic PRNG trace is substituted for this gate.
    func testRecordedRouterTraceHitRateGates() throws {
        let env = ProcessInfo.processInfo.environment
        guard let s1Path = env["TTDD_V2_ROUTER_TRACE_S1"],
              let s4Path = env["TTDD_V2_ROUTER_TRACE_S4"] else {
            throw XCTSkip("set TTDD_V2_ROUTER_TRACE_S1 and TTDD_V2_ROUTER_TRACE_S4 to recorded JSONL traces")
        }
        let s1URL = try V2TestSupport.containedURL(s1Path)
        let s4URL = try V2TestSupport.containedURL(s4Path)
        let s1 = try replayTrace(at: s1URL, sessions: 1)
        let s4 = try replayTrace(at: s4URL, sessions: 4)
        V2Trace.emit([
            "task": "V2-M1.2",
            "gate": "recorded_router_trace",
            "s1_samples": s1.samples,
            "s4_samples": s4.samples,
            "s1_combined_hit_rate": s1.rate,
            "s4_combined_hit_rate": s4.rate
        ])
        XCTAssertGreaterThan(s1.samples, 0)
        XCTAssertGreaterThan(s4.samples, 0)
        XCTAssertGreaterThanOrEqual(s1.rate, 0.893)
        XCTAssertGreaterThanOrEqual(s4.rate, 0.865)
    }

    private func replayTrace(at url: URL, sessions: Int) throws -> (rate: Double, samples: Int) {
        let data = try Data(contentsOf: url)
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: Self.makePinnedEntries()
        )
        let decoder = JSONDecoder()
        var samples = 0
        guard let text = String(data: data, encoding: .utf8) else {
            throw NSError(domain: "V2RouterTrace", code: 3, userInfo: [NSLocalizedDescriptionKey: "trace is not UTF-8"])
        }
        for line in text.split(separator: "\n") {
            if line.isEmpty { continue }
            let record = try decoder.decode(V2RouterTraceRecord.self, from: Data(line.utf8))
            guard (0..<sessions).contains(record.session) else {
                throw NSError(domain: "V2RouterTrace", code: 1, userInfo: [NSLocalizedDescriptionKey: "invalid session"])
            }
            samples += 1
            if let hit = try cache.lookupOrPromote(
                blockIdx: record.block,
                expertID: record.expert,
                epoch: record.epoch,
                activeGPUEpoch: record.activeGPUEpoch
            ) {
                _ = hit
            } else {
                _ = try cache.insertColdMiss(
                    blockIdx: record.block,
                    expertID: record.expert,
                    sliceData: nil,
                    epoch: record.epoch,
                    activeGPUEpoch: record.activeGPUEpoch
                )
            }
        }
        guard samples > 0 else {
            throw NSError(domain: "V2RouterTrace", code: 2, userInfo: [NSLocalizedDescriptionKey: "empty trace"])
        }
        try cache.validateInvariants()
        return (cache.combinedHitRate, samples)
    }
}
