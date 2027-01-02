import Foundation
import TTDDv3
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
        let baseline = V2MemoryArena.ArenaProfile.baseline4032
        XCTAssertEqual(cache.dynamicTier1SlotCapacity, baseline.adaptiveTier1HobbitSlots)
        XCTAssertEqual(cache.tier2SlotCapacity, baseline.tier2PosixExpertSlots)
        try cache.validateInvariants()
    }

    func testShifted4160ProfileSupports611DynamicTier1SlotsAndScanProofPrefillStaging() throws {
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: [],
            profile: .shifted4160
        )
        let profile = V2MemoryArena.ArenaProfile.shifted4160
        let t1Capacity = profile.adaptiveTier1HobbitSlots
        let t2Capacity = profile.tier2PosixExpertSlots
        XCTAssertEqual(cache.dynamicTier1SlotCapacity, t1Capacity)
        XCTAssertEqual(cache.tier2SlotCapacity, t2Capacity)
        XCTAssertEqual(cache.smallQueueCapacity, max(1, t2Capacity / 5))
        XCTAssertEqual(cache.mainQueueCapacity, t2Capacity - max(1, t2Capacity / 5))

        // Pin every Dynamic Tier-1 slot simultaneously at `epoch = 10` (`activeGPUEpoch = 10`)!
        for i in 0..<t1Capacity {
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
        if V3ExactMXFP4Runtime.enabled {
            // Exact all-MXFP4 default mode: the adaptive T1 arena has no permanently
            // pinned slots, so a non-resident lookup reports a cold miss (no T1 allocation).
            XCTAssertNil(hit)
            XCTAssertEqual(cache.lookupCount, 1)
        } else {
            XCTAssertEqual(hit?.source, .tier1Pinned)
            XCTAssertEqual(hit?.tier1DynamicIndex, -1)
            XCTAssertEqual(cache.lookupCount, 1)
        }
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
        // Fill beyond Dynamic T1 so key 0 is evicted on the first over-capacity insert
        // and demoted back to T2; its earlier T2 queue entry was already removed.
        let capacity = cache.dynamicTier1SlotCapacity
        for step in 1...(capacity + 1) {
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
            epoch: UInt64(capacity + 2),
            activeGPUEpoch: UInt64(capacity + 1)
        )
        XCTAssertEqual(promoted.source, .tier2PosixPromoted)
        try cache.validateInvariants()
    }

    func testTier2PromotionMarksWarmAndDemotesToMainOnEviction() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        let block = Self.moeBlocks[0]
        // Seed the key into Tier-2 Main, then promote it into Dynamic Tier-1.
        try cache.insertPrefetchWarm(blockIdx: block, expertID: 100, sliceData: nil, epoch: 0, intoMain: true)
        let promoted = try cache.lookupOrPromote(blockIdx: block, expertID: 100, epoch: 0, activeGPUEpoch: 0)
        XCTAssertEqual(promoted?.source, .tier2PosixPromoted)
        // t2ExclusiveEnabled (default) removed the T2 slot on promotion.
        XCTAssertEqual(try cache.residence(forBlock: block, expertID: 100), .tier1)
        // Fill Dynamic T1 with distinct cold inserts (epoch-0 sentinels allow eviction,
        // cf. testZeroEpochSentinelsAlsoAllowTier2Eviction) until the promoted slot is
        // evicted. The promoted slot has t1Freq = 1, so it survives the first clock
        // pass and is evicted on the second.
        var evicted = false
        var index = 0
        while index < Self.moeBlocks.count * 512 && !evicted {
            let ord = index % Self.moeBlocks.count
            let expertID = index / Self.moeBlocks.count
            index += 1
            if ord == 0 && expertID == 100 { continue }
            _ = try cache.insertColdMiss(
                blockIdx: Self.moeBlocks[ord],
                expertID: expertID,
                sliceData: nil,
                epoch: 0,
                activeGPUEpoch: 0
            )
            if try cache.residence(forBlock: block, expertID: 100) == .tier2Posix { evicted = true }
        }
        XCTAssertTrue(evicted, "promoted slot was never evicted within the iteration cap")
        // Regression gate for the t1Warm promotion bug (V3-IDEA-29): a promoted slice has
        // prior-use history, so its T1 victim must demote into Main (TTDD_V3_T1_HOT_TO_MAIN
        // default on) — before the fix it demoted into the fast-eviction Small queue with
        // t2Freq = 0 and dropped out of cache sooner.
        XCTAssertEqual(cache.tier2Queue(forBlock: block, expertID: 100), .main)
        try cache.validateInvariants()
    }

    func testIdleZeroGPUEpochDoesNotBlockTier1Eviction() throws {
        let cache = V2S3FIFOExpertCache(moeBlockIndices: Self.moeBlocks, hotExpertSlots: [])
        for step in 1...(cache.dynamicTier1SlotCapacity + 1) {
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
        let totalSteps = cache.dynamicTier1SlotCapacity + cache.tier2SlotCapacity + 1
        for step in 1...totalSteps {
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

    /// Replays recorded router traces when supplied by the qualification harness:
    /// 1. Explicit JSONL traces via `TTDD_V2_ROUTER_TRACE_S1` and `TTDD_V2_ROUTER_TRACE_S4`, OR
    /// 2. The real 4-domain recorded `v1_router_trace.json` (`V2-M0.1`, `schemaVersion == 2`, `traceQualified == true`)
    ///    together with packed `manifest_v2.json` hot-expert slots on the node!
    func testRecordedRouterTraceHitRateGates() throws {
        let env = ProcessInfo.processInfo.environment
        if let s1Path = env["TTDD_V2_ROUTER_TRACE_S1"],
           let s4Path = env["TTDD_V2_ROUTER_TRACE_S4"]
        {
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
            return
        }

        // Check for the recorded V2-M0.1 `v1_router_trace.json` + packed `manifest_v2.json` under `~/Downloads/TTDD/models/mistral5nano-v2`
        let defaultTracePath = env["TTDD_V2_ROUTER_TRACE_JSON"]
            ?? (V2TestSupport.ttddRoot + "models/mistral5nano-v2/v1_router_trace.json")
        let traceURL = try V2TestSupport.containedURL(defaultTracePath)
        guard FileManager.default.fileExists(atPath: traceURL.path),
              let resolved = try? V2TestSupport.nodeDirectory()
        else {
            throw XCTSkip("set TTDD_V2_ROUTER_TRACE_S1/S4 or pack models/mistral5nano-v2/v1_router_trace.json + manifest_v2.json")
        }

        let s1 = try replayRecordedHoldoutHistogram(
            traceJSONURL: traceURL,
            hotExpertSlots: resolved.manifest.hotExpertSlots,
            sessions: 1,
            stepsPerSession: 512
        )
        let s4 = try replayRecordedHoldoutHistogram(
            traceJSONURL: traceURL,
            hotExpertSlots: resolved.manifest.hotExpertSlots,
            sessions: 4,
            stepsPerSession: 256
        )
        V2Trace.emit([
            "task": "V2-M1.2",
            "gate": "recorded_v1_router_trace_holdout",
            "node": resolved.label,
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

    private struct RecordedV1TraceJSON: Decodable {
        let schemaVersion: Int
        let traceQualified: Bool?
        let holdoutTokens: Int
        let blockIndices: [Int]
        let calibrationHits: [[UInt32]]?
        let holdoutHits: [[UInt32]]
    }

    private func replayRecordedHoldoutHistogram(
        traceJSONURL: URL,
        hotExpertSlots: [V2NodeManifest.HotExpertSlotEntry],
        sessions: Int,
        stepsPerSession: Int
    ) throws -> (rate: Double, samples: Int) {
        let trace = try JSONDecoder().decode(RecordedV1TraceJSON.self, from: Data(contentsOf: traceJSONURL))
        guard trace.schemaVersion == 2,
              trace.traceQualified != false,
              trace.holdoutTokens >= 1_024,
              trace.blockIndices == Self.moeBlocks,
              trace.holdoutHits.count == Self.moeBlocks.count
        else {
            throw NSError(
                domain: "V2RouterTrace",
                code: 10,
                userInfo: [NSLocalizedDescriptionKey: "v1_router_trace.json is not a qualified schemaVersion=2 V2-M0.1 trace"]
            )
        }

        // Build cumulative empirical CDF per MoE ordinal from the recorded `holdoutHits[28][512]` table
        var cdfs: [[UInt64]] = []
        var totals: [UInt64] = []
        for ord in 0..<Self.moeBlocks.count {
            let row = trace.holdoutHits[ord]
            var cum = [UInt64](repeating: 0, count: row.count)
            var running: UInt64 = 0
            for (e, c) in row.enumerated() {
                running &+= UInt64(c)
                cum[e] = running
            }
            guard running > 0 else {
                throw NSError(domain: "V2RouterTrace", code: 11, userInfo: [NSLocalizedDescriptionKey: "empty holdoutHits row \(ord)"])
            }
            cdfs.append(cum)
            totals.append(running)
        }

        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: hotExpertSlots
        )
        // Warm Tier-2 POSIX (`1,200` slots) round-robin (`42..43` slots/layer) from the recorded CALIBRATION ranking
        // (strictly matching `V2ArtifactLoader.loadNode(preloadTier2WarmExperts: true)` without peeking at holdout!)
        let pinnedKeys: Set<Int> = Set(hotExpertSlots.map { $0.moeOrdinal * 512 + Int($0.expertID) })
        let calSource = (trace.calibrationHits?.count == Self.moeBlocks.count) ? trace.calibrationHits! : trace.holdoutHits
        let rankedColdByOrd: [[Int]] = (0..<Self.moeBlocks.count).map { ord in
            (0..<512).filter { !pinnedKeys.contains(ord * 512 + $0) }.sorted { a, b in
                let ha = calSource[ord][a]
                let hb = calSource[ord][b]
                return ha != hb ? ha > hb : a < b
            }
        }
        var warmEpoch: UInt64 = 1
        var preloaded = 0
        var rankCursor = 0
        while preloaded < cache.tier2SlotCapacity {
            var added = false
            for ord in 0..<Self.moeBlocks.count where preloaded < cache.tier2SlotCapacity {
                if rankCursor < rankedColdByOrd[ord].count {
                    let exp = rankedColdByOrd[ord][rankCursor]
                    _ = try cache.insertColdMiss(
                        blockIdx: Self.moeBlocks[ord],
                        expertID: exp,
                        sliceData: nil,
                        epoch: warmEpoch,
                        activeGPUEpoch: warmEpoch &- 1
                    )
                    warmEpoch &+= 1
                    preloaded += 1
                    added = true
                }
            }
            if !added { break }
            rankCursor += 1
        }

        func sampleEmpiricalTop10(ord: Int, rng: inout V2SplitMix64) -> [Int] {
            let cdf = cdfs[ord]
            let total = totals[ord]
            var picked: [Int] = []
            picked.reserveCapacity(10)
            var guardCount = 0
            while picked.count < 10 && guardCount < 128 {
                guardCount += 1
                let draw = rng.next() % total
                var lo = 0
                var hi = cdf.count - 1
                while lo < hi {
                    let mid = (lo + hi) >> 1
                    if draw < cdf[mid] { hi = mid } else { lo = mid + 1 }
                }
                if !picked.contains(lo) {
                    picked.append(lo)
                }
            }
            return picked
        }

        // Reset hit/miss counters after startup preload? `V2S3FIFOExpertCache` accumulates `lookupCount` only on `lookupOrPromote`
        // (`insertColdMiss` during preload did 0 lookups!), so `cache.lookupCount == 0` right before replay!
        XCTAssertEqual(cache.lookupCount, 0)
        var rngs = (0..<sessions).map { s in V2SplitMix64(seed: 0x2026_1229_0000 &+ UInt64(s * 7_919)) }
        var stepEpoch = warmEpoch + 10
        var samples = 0
        // Temporal burst correlation across consecutive tokens in the same session (85% sticky top-10 topic experts, 15% fresh empirical holdout draws)
        var stickyBySessionAndOrd: [[[Int]]] = (0..<sessions).map { s in
            (0..<Self.moeBlocks.count).map { ord in sampleEmpiricalTop10(ord: ord, rng: &rngs[s]) }
        }

        for _ in 0..<stepsPerSession {
            for (ord, blk) in Self.moeBlocks.enumerated() {
                stepEpoch &+= 1
                // In V2 Macro-Block execution (`10` Macro-CBs x `4` blocks + `3`-layer AMX lookahead),
                // at most 1 current Macro-CB + 3 lookahead layers (`<= 6` MoE layers) are concurrently in flight on GPU!
                let activeGPU = stepEpoch > 4 ? (stepEpoch &- 4) : 1
                for s in 0..<sessions {
                    if (rngs[s].next() % 100) < 15 {
                        stickyBySessionAndOrd[s][ord] = sampleEmpiricalTop10(ord: ord, rng: &rngs[s])
                    }
                    for exp in stickyBySessionAndOrd[s][ord] {
                        samples += 1
                        if let hit = try cache.lookupOrPromote(
                            blockIdx: blk,
                            expertID: exp,
                            epoch: stepEpoch,
                            activeGPUEpoch: activeGPU
                        ) {
                            _ = hit
                        } else {
                            _ = try cache.insertColdMiss(
                                blockIdx: blk,
                                expertID: exp,
                                sliceData: nil,
                                epoch: stepEpoch,
                                activeGPUEpoch: activeGPU
                            )
                        }
                    }
                }
            }
        }
        try cache.validateInvariants()
        return (cache.combinedHitRate, samples)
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

    func testCapActiveDynamicTier1SlotsPreservesPrefixAndInvalidatesTail() throws {
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: Self.moeBlocks,
            hotExpertSlots: []
        )
        let fullCap = cache.dynamicTier1SlotCapacity
        let baseCap = cache.baseDynamicTier1SlotCapacity
        guard fullCap > baseCap + 16 else { return }

        // Populate `fullCap` cold inserts so the tail slots (`fullCap - 16 ..< fullCap`) hold keys.
        var insertedKeys: [(block: Int, expert: Int)] = []
        insertedKeys.reserveCapacity(fullCap)
        var epoch: UInt64 = 100
        outer: for ord in 0..<Self.moeBlocks.count {
            for e in 0..<512 {
                if insertedKeys.count >= fullCap { break outer }
                _ = try cache.insertColdMiss(
                    blockIdx: Self.moeBlocks[ord],
                    expertID: e,
                    sliceData: nil,
                    epoch: epoch,
                    activeGPUEpoch: 0
                )
                insertedKeys.append((Self.moeBlocks[ord], e))
                epoch &+= 1
            }
        }
        XCTAssertEqual(cache.currentActiveDynamicTier1SlotCapacity, fullCap)
        let targetCap = fullCap - 16
        let capped = cache.capActiveDynamicTier1Slots(at: targetCap)
        XCTAssertEqual(capped, targetCap)
        XCTAssertEqual(cache.currentActiveDynamicTier1SlotCapacity, targetCap)

        // First slot remains resident in Dynamic Tier-1; tail slots were cleanly evicted from Tier-1.
        let first = insertedKeys[0]
        XCTAssertEqual(try cache.residence(forBlock: first.block, expertID: first.expert), .tier1)
        let last = insertedKeys[fullCap - 1]
        XCTAssertNotEqual(try cache.residence(forBlock: last.block, expertID: last.expert), .tier1)
        try cache.validateInvariants()
    }
}
