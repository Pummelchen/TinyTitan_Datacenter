import Foundation
import TTDDv3
import XCTest

final class V2SequentialPrefillTests: XCTestCase {
    private let topology = V2MacroBlockExecutor.canonical40BlockTopology()

    func testDynamicTwoMoEBlockInterleavingAndDecodeYields() throws {
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 4,
            totalTokens: 1_024,
            cachedPrefixTokens: 512
        )

        XCTAssertEqual(plan.cachedPrefixTokens, 512)
        XCTAssertEqual(plan.uncachedTokens, 512)
        XCTAssertEqual(plan.chunks.count, 1)
        XCTAssertEqual(plan.chunks[0].tokenRange, 512..<1_024)
        let slices = plan.chunks[0].microSlices
        XCTAssertEqual(
            slices.prefix(3).map { $0.blocks.map(\.blockIndex) },
            [[0, 1, 2, 3], [4, 5], [6, 7, 8]]
        )
        XCTAssertEqual(slices[0].cost, 5)
        XCTAssertEqual(slices[1].cost, 4)
        XCTAssertEqual(slices[2].cost, 5)
        XCTAssertTrue(slices.enumerated().allSatisfy { index, slice in
            slice.cost >= 4 || index == slices.count - 1
        })
        XCTAssertTrue(slices.dropLast().allSatisfy { $0.shouldYield(activeSessions: 4) })
        XCTAssertFalse(slices[slices.count - 1].shouldYield(activeSessions: 4))
        XCTAssertEqual(slices.filter { $0.shouldYield(activeSessions: 4) }.count, slices.count - 1)
    }

    func testChunkBoundariesAndNoDecodeMode() throws {
        let idlePlan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 0,
            totalTokens: 2_048
        )
        XCTAssertEqual(idlePlan.chunks.map(\.tokenRange), [0..<512, 512..<1_024, 1_024..<1_536, 1_536..<2_048])
        XCTAssertTrue(idlePlan.chunks.allSatisfy { chunk in
            chunk.microSlices.allSatisfy { !$0.shouldYield(activeSessions: 0) }
        })

        let activePlan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 1,
            totalTokens: 2_048
        )
        let sliceCount = activePlan.microSliceCount
        XCTAssertEqual(sliceCount, idlePlan.microSliceCount)
        XCTAssertEqual(
            activePlan.chunks.flatMap { $0.microSlices }.filter { $0.shouldYield(activeSessions: 1) }.count,
            sliceCount - 1,
            "every non-final slice/chunk boundary yields exactly one decode step"
        )

        let cached = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 16,
            totalTokens: 2_048,
            cachedPrefixTokens: 1_920,
            chunkSize: 512
        )
        XCTAssertEqual(cached.chunks.count, 1)
        XCTAssertEqual(cached.chunks[0].tokenRange, 1_920..<2_048)
        XCTAssertEqual(cached.uncachedTokens, 128)

        let fullyCached = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 1,
            totalTokens: 2_048,
            cachedPrefixTokens: 2_048
        )
        XCTAssertTrue(fullyCached.chunks.isEmpty)
        XCTAssertEqual(fullyCached.uncachedTokens, 0)
    }

    func testPlanValidation() {
        XCTAssertThrowsError(
            try V2SequentialPrefill.makePlan(
                blocks: topology, activeDecodeSessions: 17, totalTokens: 512
            )
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .invalidActiveSessions(17)) }
        XCTAssertThrowsError(
            try V2SequentialPrefill.makePlan(
                blocks: topology, activeDecodeSessions: 1, totalTokens: 512, cachedPrefixTokens: 513
            )
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .invalidTokenRange(total: 512, cachedPrefix: 513)) }
        XCTAssertThrowsError(
            try V2SequentialPrefill.makePlan(
                blocks: topology, activeDecodeSessions: 1, totalTokens: 512, chunkSize: 513
            )
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .invalidChunkSize(513)) }
        XCTAssertThrowsError(
            try V2SequentialPrefill.makePlan(blocks: [], activeDecodeSessions: 0, totalTokens: 0)
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .emptyBlockTopology) }
        XCTAssertThrowsError(
            try V2SequentialPrefill.makePlan(
                blocks: topology, activeDecodeSessions: 1, totalTokens: 512, cachedPrefixTokens: 1
            )
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .invalidPrefixAlignment(1)) }
    }

    func testDecodeActivityIsQueriedAtEveryBoundary() throws {
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology, activeDecodeSessions: 0, totalTokens: 1, chunkSize: 1
        )
        var active = 0
        var executed = 0
        var decodePositions: [Int] = []
        let stats = try V2SequentialPrefill.execute(
            plan: plan,
            hooks: V2SequentialPrefill.Hooks(
                executeSlice: { _ in
                    executed += 1
                    switch executed {
                    case 1: active = 2
                    case 2: active = 0
                    case 3: active = 2
                    default: active = 0
                    }
                },
                runDecodeStep: { decodePositions.append(executed) },
                onBoundary: {},
                isCancelled: { false },
                activeDecodeSessions: { active }
            )
        )
        XCTAssertEqual(decodePositions, [1, 3])
        XCTAssertEqual(stats.decodeSteps, 2)
    }

    func testColdSweepCoalescesOnlyContiguousMissRuns() throws {
        let batches = try V2SequentialExpertSweep.makeColdSweepPlan(
            blockIndex: 3,
            moeOrdinal: 0,
            requiredExpertIDs: [0, 1, 2, 4, 5, 7],
            residentExpertIDs: [1],
            batchExperts: 2,
            bufferStrideSlices: 2,
            tier1Slots: Array(0..<10)
        )
        XCTAssertEqual(batches.map(\.firstExpert), [0, 2, 4, 7])
        XCTAssertEqual(batches.map(\.expertCount), [1, 1, 2, 1])
        XCTAssertEqual(batches.map(\.tier1StartSlot), [0, 1, 2, 4])
        XCTAssertEqual(batches.map(\.sweepBufferIndex), [0, 1, 0, 1])
        XCTAssertTrue(batches.allSatisfy { !$0.requiresTier1Sync })
        XCTAssertTrue(batches.allSatisfy { $0.fitsRing(bufferStrideSlices: 2) })
        XCTAssertEqual(batches[1].fileOffset, UInt64(2 * Hobbit2D32Layout.sliceBytes))
        XCTAssertEqual(batches[2].fileOffset, UInt64(4 * Hobbit2D32Layout.sliceBytes))
        XCTAssertEqual(batches[3].fileOffset, UInt64(7 * Hobbit2D32Layout.sliceBytes))

        XCTAssertThrowsError(
            try V2SequentialExpertSweep.makeColdSweepPlan(
                blockIndex: 3, moeOrdinal: 0, requiredExpertIDs: [0, 1, 2],
                batchExperts: 2, bufferStrideSlices: 2, tier1Slots: [0, 1]
            )
        ) { XCTAssertEqual($0 as? V2SequentialExpertSweep.Error, .insufficientTier1Slots(required: 3, available: 2)) }
        XCTAssertThrowsError(
            try V2SequentialExpertSweep.makeColdSweepPlan(
                blockIndex: 3, moeOrdinal: 0, requiredExpertIDs: [0],
                batchExperts: 1, bufferStrideSlices: 1, tier1Slots: [0, 2]
            )
        ) { XCTAssertEqual($0 as? V2SequentialExpertSweep.Error, .nonContiguousTier1Slots) }
    }

    func testExecutionBoundaryOrderingAndCancellation() throws {
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 2,
            totalTokens: 2,
            chunkSize: 1
        )
        var events: [String] = []
        var decodeSteps = 0
        let stats = try V2SequentialPrefill.execute(
            plan: plan,
            hooks: V2SequentialPrefill.Hooks(
                executeSlice: { slice in
                    events.append("slice:\(slice.firstBlockIndex)")
                },
                runDecodeStep: {
                    decodeSteps += 1
                    events.append("decode")
                },
                onBoundary: {
                    events.append("boundary")
                },
                isCancelled: { false },
                activeDecodeSessions: { 2 }
            )
        )
        let expectedDecodeSteps = plan.microSliceCount - 1
        XCTAssertEqual(decodeSteps, expectedDecodeSteps)
        XCTAssertEqual(stats.decodeSteps, expectedDecodeSteps)
        XCTAssertEqual(stats.microSlices, plan.microSliceCount)
        XCTAssertEqual(stats.boundaries, plan.microSliceCount + expectedDecodeSteps)
        XCTAssertEqual(stats.uncachedTokens, 2)
        XCTAssertEqual(events.prefix(4).map { $0.hasPrefix("slice:") || $0 == "decode" }, [false, true, false, true])
        XCTAssertEqual(events[0], "boundary")
        XCTAssertEqual(events[2], "boundary")
        XCTAssertEqual(events[3], "decode")

        var cancelled = false
        var executedSlices = 0
        var decodeAfterCancellation = 0
        XCTAssertThrowsError(
            try V2SequentialPrefill.execute(
                plan: plan,
                hooks: V2SequentialPrefill.Hooks(
                    executeSlice: { _ in
                        executedSlices += 1
                        cancelled = true
                    },
                    runDecodeStep: { decodeAfterCancellation += 1 },
                    onBoundary: {},
                    isCancelled: { cancelled },
                    activeDecodeSessions: { 2 }
                )
            )
        ) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .cancelled) }
        XCTAssertEqual(executedSlices, 1)
        XCTAssertEqual(decodeAfterCancellation, 0)
    }

    func testContiguousSweepLayoutAndExactRingBudget() throws {
        let batches = try V2SequentialExpertSweep.makeLayerLayoutPreview(
            blockIndex: 3,
            moeOrdinal: 0,
            batchExperts: 120,
            bufferStrideSlices: 120,
            tier1Capacity: 370
        )
        XCTAssertEqual(batches.map(\.expertCount), [120, 120, 120, 120, 32])
        XCTAssertEqual(batches.map(\.firstExpert), [0, 120, 240, 360, 480])
        XCTAssertEqual(batches.map(\.sweepBufferIndex), [0, 1, 0, 1, 0])
        XCTAssertEqual(batches.map(\.tier1StartSlot), [0, 120, 240, 0, 120])
        XCTAssertEqual(batches.map(\.tier1Epoch), [0, 0, 0, 1, 1])
        XCTAssertEqual(batches.map(\.requiresTier1Sync), [false, false, false, true, false])
        XCTAssertEqual(batches.map(\.requiresSweepBufferSync), [false, false, true, true, true])
        XCTAssertEqual(
            batches.reduce(0) { $0 + $1.byteCount },
            512 * Hobbit2D32Layout.sliceBytes
        )
        for index in 1..<batches.count {
            XCTAssertEqual(
                batches[index].fileOffset,
                batches[index - 1].fileOffset + UInt64(batches[index - 1].byteCount),
                "sweep file offsets must be contiguous"
            )
        }
        XCTAssertEqual(batches[1].sweepBufferOffset, UInt64(120 * Hobbit2D32Layout.sliceBytes))
        XCTAssertEqual(batches[2].sweepBufferOffset, 0)

        XCTAssertEqual(V2SequentialExpertSweep.defaultBufferStrideSlices, 120)
        XCTAssertEqual(V2SequentialExpertSweep.defaultBatchExperts, 120)
        XCTAssertEqual(
            V2SequentialExpertSweep.defaultBufferBytes - 120 * Hobbit2D32Layout.sliceBytes,
            262_144
        )
        XCTAssertEqual(V2SequentialExpertSweep.ringPaddingBytes(), 524_288)
        XCTAssertEqual(2 * 120 * Hobbit2D32Layout.sliceBytes, 133_693_440)
        XCTAssertEqual(128 * Hobbit2D32Layout.sliceBytes, 68 * 1024 * 1024)
        XCTAssertGreaterThan(128 * Hobbit2D32Layout.sliceBytes, V2SequentialExpertSweep.defaultBufferBytes)
        XCTAssertThrowsError(
            try V2SequentialExpertSweep.makeLayerLayoutPreview(
                blockIndex: 3,
                moeOrdinal: 0,
                batchExperts: 128,
                bufferStrideSlices: 120
            )
        ) { XCTAssertEqual($0 as? V2SequentialExpertSweep.Error, .invalidBufferStride(batch: 128, stride: 120)) }

        V2Trace.emit([
            "tag": "V2-TRACE",
            "task": "V2-M5.1",
            "mode": "synthetic-plan",
            "hardware_gate": "PENDING",
            "micro_slices": planSliceCount(),
            "sweep_ring_bytes": V2SequentialExpertSweep.defaultRingBytes,
            "sweep_ring_padding_bytes": V2SequentialExpertSweep.ringPaddingBytes(),
            "cold_prefill_tok_s": "PENDING",
            "decode_p99_itl_ms": "PENDING",
            "swapouts_delta": "PENDING"
        ])
    }

    func testCachedPrefixRestoreRunsBeforeChunksAndKeepsDecodeYield() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        for session in 0..<3 { try pool.openSession(session) }
        let prefix = Array(0..<64)
        try pool.appendTokens(sessionID: 0, tokens: prefix)
        try pool.appendTokens(sessionID: 1, tokens: [9, 9])
        try pool.appendTokens(sessionID: 2, tokens: [8, 8])
        let sourcePages = pool.sessionView(0).logicalPageIDs
        let restore = V2SequentialPrefill.PrefixRestore(
            sourceSession: 0,
            targetSession: 1,
            tokenCount: 64,
            prefixTokens: prefix
        )
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 1,
            totalTokens: 128,
            cachedPrefixTokens: 64,
            chunkSize: 64,
            prefixRestore: restore
        )

        var sawRestoredPrefix = false
        var appendedSuffix = false
        var decodeCount = 0
        var events: [String] = []
        let stats = try V2SequentialPrefill.execute(
            plan: plan,
            hooks: V2SequentialPrefill.Hooks(
                executeSlice: { slice in
                    if !appendedSuffix {
                        let view = pool.sessionView(1)
                        sawRestoredPrefix = view.tokenLength == 64 && view.logicalPageIDs == sourcePages
                        try pool.appendTokens(sessionID: 1, tokens: [64])
                        appendedSuffix = true
                    }
                    events.append("slice:\(slice.firstBlockIndex)")
                },
                runDecodeStep: {
                    decodeCount += 1
                    events.append("decode")
                },
                onBoundary: { events.append("boundary") },
                isCancelled: { false },
                activeDecodeSessions: { 1 },
                statePool: pool
            )
        )

        XCTAssertTrue(sawRestoredPrefix)
        XCTAssertTrue(appendedSuffix)
        XCTAssertTrue(stats.prefixRestored)
        XCTAssertEqual(pool.sessionView(1).tokenLength, 65)
        XCTAssertEqual(pool.sessionView(0).tokenLength, 64)
        XCTAssertEqual(pool.sessionView(2).tokenLength, 2)
        XCTAssertGreaterThan(decodeCount, 0)
        XCTAssertEqual(events.first, "boundary")
        XCTAssertTrue(events.contains { $0.hasPrefix("slice:") })
        for session in 0..<3 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    func testPrefixRestoreMismatchStopsBeforeChunks() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        let prefix = Array(0..<64)
        try pool.appendTokens(sessionID: 0, tokens: prefix)
        try pool.appendTokens(sessionID: 1, tokens: [9, 9])
        let targetBefore = pool.sessionView(1)
        let physicalBefore = pool.physicalAllocatedTokens
        let restore = V2SequentialPrefill.PrefixRestore(
            sourceSession: 0,
            targetSession: 1,
            tokenCount: 64,
            prefixTokens: prefix,
            expectedPrefixTokens: Array(repeating: 999, count: 64)
        )
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 0,
            totalTokens: 128,
            cachedPrefixTokens: 64,
            chunkSize: 64,
            prefixRestore: restore
        )
        var executedSlices = 0

        XCTAssertThrowsError(try V2SequentialPrefill.execute(
            plan: plan,
            hooks: V2SequentialPrefill.Hooks(
                executeSlice: { _ in executedSlices += 1 },
                runDecodeStep: {},
                onBoundary: {},
                isCancelled: { false },
                activeDecodeSessions: { 0 },
                statePool: pool
            )
        ))
        XCTAssertEqual(executedSlices, 0)
        XCTAssertEqual(pool.sessionView(1).tokenLength, targetBefore.tokenLength)
        XCTAssertEqual(pool.sessionView(1).logicalPageIDs, targetBefore.logicalPageIDs)
        XCTAssertEqual(pool.physicalAllocatedTokens, physicalBefore)
        for session in 0..<2 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    func testPrefixRestoreCancellationPreventsChunksAndReleasesCheckpoint() throws {
        let pool = V2RadixCoWStatePool(arena: nil)
        try pool.openSession(0)
        try pool.openSession(1)
        let prefix = Array(0..<64)
        try pool.appendTokens(sessionID: 0, tokens: prefix)
        try pool.appendTokens(sessionID: 1, tokens: [9, 9])
        let targetBefore = pool.sessionView(1)
        let restore = V2SequentialPrefill.PrefixRestore(
            sourceSession: 0,
            targetSession: 1,
            tokenCount: 64,
            prefixTokens: prefix
        )
        let plan = try V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 0,
            totalTokens: 128,
            cachedPrefixTokens: 64,
            chunkSize: 64,
            prefixRestore: restore
        )
        var boundaries = 0
        var cancelled = false
        var executedSlices = 0

        XCTAssertThrowsError(try V2SequentialPrefill.execute(
            plan: plan,
            hooks: V2SequentialPrefill.Hooks(
                executeSlice: { _ in executedSlices += 1 },
                runDecodeStep: {},
                onBoundary: {
                    boundaries += 1
                    if boundaries == 2 { cancelled = true }
                },
                isCancelled: { cancelled },
                activeDecodeSessions: { 0 },
                statePool: pool
            )
        )) { XCTAssertEqual($0 as? V2SequentialPrefill.Error, .cancelled) }
        XCTAssertEqual(executedSlices, 0)
        XCTAssertEqual(pool.sessionView(1).tokenLength, targetBefore.tokenLength)
        XCTAssertEqual(pool.sessionView(1).logicalPageIDs, targetBefore.logicalPageIDs)

        let cleanup = try pool.captureTokenPrefixCheckpoint(
            sessionID: 0, tokenCount: 64, prefixTokens: prefix)
        try pool.releaseTokenPrefixCheckpoint(cleanup)
        XCTAssertNil(pool.gdsprefixCheckpointSlot(forPrefixHash: cleanup.prefixHash))
        for session in 0..<2 { try pool.closeSession(session) }
        XCTAssertEqual(pool.physicalAllocatedTokens, 0)
        try pool.validateInvariants()
    }

    private func planSliceCount() -> Int {
        (try? V2SequentialPrefill.makePlan(
            blocks: topology,
            activeDecodeSessions: 1,
            totalTokens: 2_048
        ).microSliceCount) ?? 0
    }

    /// 4-Rank `2,048`-Token Cold Sequential Prefill (`>= 115.0 tok/s`), `2,048 + 128` Radix-CoW Cached TTFT (`<= 250.0 ms`),
    /// Interleaved Decode p99 ITL (`<= 180.0 ms`), & Zero-Swap Hardware Gate (`V2-M5.1`).
    func testHardwareFourRank2048TokenPrefillCachedTTFTAndDecodeITLGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 across all 4 ranks to run V2-M5.1 2,048-token prefill & ITL hardware gate")
        }
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rank = Int(rankStr),
              (0...3).contains(rank)
        else {
            throw XCTSkip("TTDD_V2_HARDWARE=1 requires TTDD_V2_RANK in 0...3")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root: URL = if let env = ProcessInfo.processInfo.environment["TTDD_V2_ARTIFACTS"], !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            home.appending(path: "Downloads/TTDD/models/mistral5nano-v2", directoryHint: .isDirectory)
        }

        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        let swapBefore = V2AdaptiveWaveEngine.swapSnapshot()

        // 0. Cold canonical-prompt TTFT gate (`<= 1.93 s`) plus deterministic exact replay.
        var canonicalColdTTFTMs = 0.0
        var canonicalToken = 0
        var canonicalReplayToken = 0
        if ProcessInfo.processInfo.environment["TTDD_V3_T40_SKIP_CANONICAL"] != "1" {
            let canonicalPrompt = try V2TestSupport.canonicalBenchmarkPromptTokens(
                sourcePackagesRoot: home.appending(
                    path: "Downloads/TTDD/models/mistral5nano-fast",
                    directoryHint: .isDirectory),
                rank: rank)
            try runner.openSession(4)
            let tCanonical = V2Trace.continuousTimeMicroseconds()
            canonicalToken = try runner.prefillSession(
                sessionID: 4,
                promptTokens: canonicalPrompt,
                captureAlignedPrefixCheckpoint: false)
            canonicalColdTTFTMs = V2Trace.elapsedMicroseconds(since: tCanonical) / 1_000.0
            try runner.closeSession(4)
            try runner.openSession(5)
            canonicalReplayToken = try runner.prefillSession(
                sessionID: 5,
                promptTokens: canonicalPrompt,
                captureAlignedPrefixCheckpoint: false)
            try runner.closeSession(5)
            XCTAssertEqual(canonicalToken, canonicalReplayToken)
        }

        let prefix2048 = (0..<2_048).map { 256 + (($0 * 29) % 8_192) }
        let suffix128 = (0..<128).map { 1_024 + (($0 * 17) % 4_096) }

        // 1. Cold `2,048`-token prefill (`>= 115.0 tok/s`) + automatic aligned checkpoint capture
        try runner.openSession(0)
        let tCold = V2Trace.continuousTimeMicroseconds()
        _ = try runner.prefillSession(
            sessionID: 0,
            promptTokens: prefix2048 + [512],
            captureAlignedPrefixCheckpoint: true
        )
        let coldSec = max(1e-6, V2Trace.elapsedMicroseconds(since: tCold) / 1_000_000.0)
        let coldPrefillTokS = 2_049.0 / coldSec
        try runner.closeSession(0)

        // 2. Radix-CoW cached `2,048 + 128`-token warm prefix TTFT (`<= 250.0 ms`, `< 0.5 ms` restore of 2,048 tokens + 128-token suffix prefill!)
        try runner.openSession(1)
        let tWarm = V2Trace.continuousTimeMicroseconds()
        _ = try runner.prefillSession(
            sessionID: 1,
            promptTokens: prefix2048 + suffix128,
            captureAlignedPrefixCheckpoint: false
        )
        let warmTTFTMs = V2Trace.elapsedMicroseconds(since: tWarm) / 1_000.0
        try runner.closeSession(1)

        // 3. Concurrent active decode session (`session 2`) interleaved with a `1,024`-token incoming prefill (`session 3`) -> `decode_p99_itl_ms <= 180.0 ms`!
        try runner.openSession(2)
        try runner.openSession(3)
        var decTok = try runner.prefillSession(sessionID: 2, promptTokens: Array(suffix128.prefix(32)), captureAlignedPrefixCheckpoint: false)
        var itlSamplesMs: [Double] = []
        var lastDecodeTickUs = V2Trace.continuousTimeMicroseconds()
        let uncached1024 = (0..<1_024).map { 4_096 + (($0 * 41) % 8_192) }
        _ = try runner.prefillSession(
            sessionID: 3,
            promptTokens: uncached1024,
            captureAlignedPrefixCheckpoint: false,
            activeDecodeSessions: { 1 },
            onDecodeYield: {
                let out = try runner.stepDecodeK0(activeSessions: [(2, decTok)])
                decTok = out[0]
                let nowUs = V2Trace.continuousTimeMicroseconds()
                itlSamplesMs.append((nowUs - lastDecodeTickUs) / 1_000.0)
                lastDecodeTickUs = nowUs
            }
        )
        try runner.closeSession(3)
        try runner.closeSession(2)

        let sortedITL = itlSamplesMs.sorted()
        let p99ITLMs = sortedITL.isEmpty
            ? 0.0
            : sortedITL[max(0, min(sortedITL.count - 1, Int(ceil(0.99 * Double(sortedITL.count))) - 1))]

        let swapAfter = V2AdaptiveWaveEngine.swapSnapshot()
        let swapDelta = Int(V2AdaptiveWaveEngine.swapoutsDelta(before: swapBefore, after: swapAfter))

        V2Trace.emit([
            "task": "V2-M5.1",
            "rank": rank,
            "canonical_cold_ttft_ms": Double(String(format: "%.2f", canonicalColdTTFTMs)) ?? canonicalColdTTFTMs,
            "canonical_terminal_token": canonicalToken,
            "canonical_replay_token": canonicalReplayToken,
            "cold_prefill_tok_s": Double(String(format: "%.2f", coldPrefillTokS)) ?? coldPrefillTokS,
            "cached_prefix_ttft_ms": Double(String(format: "%.2f", warmTTFTMs)) ?? warmTTFTMs,
            "decode_p99_itl_ms": Double(String(format: "%.2f", p99ITLMs)) ?? p99ITLMs,
            "swapouts_delta": swapDelta
        ])
        XCTAssertLessThanOrEqual(canonicalColdTTFTMs, 1_930.0)
        XCTAssertGreaterThanOrEqual(coldPrefillTokS, 115.0)
        XCTAssertLessThanOrEqual(warmTTFTMs, 250.0)
        XCTAssertLessThanOrEqual(p99ITLMs, 180.0)
        XCTAssertEqual(swapDelta, 0)
    }
}
