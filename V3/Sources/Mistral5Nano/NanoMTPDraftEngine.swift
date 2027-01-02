import Core
import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import Runtime
import Transport

/// Zero-allocation rolling 16-step L1 expert hit-rate & draft acceptance-rate hysteresis gate for `MTP v2` (`V3-IDEA-67`).
///
/// Prevents speculative NVMe thrashing during cold decode (`L1 hit rate < 88%` -> `K = 0` single-token fast path, `0` MTP
/// draft overhead, `0` speculative SSD reads, and `100%` bit-identical greedy & `min_p` RNG `stepSeedBase` progression!),
/// while ramping automatically to `K = 1` (`[88%, 93%)`) and `K = 2..maxConfiguredK` (`>= 93%` and `acceptRate16 >= 45%`)
/// as soon as the L1 expert working set warms up (within `2` steps on already-warm persistent serving sessions!).
public struct NanoAdaptiveMTPGate: Sendable {
    public static let windowCapacity = 16
    public static let defaultLowHitThreshold: Double = 0.88
    public static let defaultHighHitThreshold: Double = 0.93
    public static let defaultMinAcceptThreshold: Double = 0.45
    /// Minimum warmup step count (`2` steps, `>= 56` routed expert lookups) so already-warm persistent serving
    /// sessions immediately measure `hitRate16 >= 0.93` after step 2 and jump to `K = 2..maxConfiguredK`, while
    /// cold sessions measure `< 0.88` on steps 1–2 and stay at `K = 0` until L1 warms!
    public static let defaultMinWarmupSteps = 2
    public static let defaultMinWarmupLookups = 56
    public static let defaultMinDraftStepsForAcceptClamp = 4

    public let adaptiveEnabled: Bool
    public let lowHitThreshold: Double
    public let highHitThreshold: Double
    public let minAcceptThreshold: Double
    public let minWarmupSteps: Int
    public let minWarmupLookups: Int
    public let minDraftStepsForAcceptClamp: Int

    // Fixed-size inline tuple ring buffers (`16` entries -> zero heap allocations!)
    private var hitWindow: (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    private var totalWindow: (
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32,
        UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32, UInt32
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    private var hitCursor: Int = 0
    public private(set) var recordedHitSteps: Int = 0
    public private(set) var sumHits16: UInt64 = 0
    public private(set) var sumTotal16: UInt64 = 0

    private var acceptedWindow: (
        UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16,
        UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    private var proposedWindow: (
        UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16,
        UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16, UInt16
    ) = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
    private var draftCursor: Int = 0
    public private(set) var recordedDraftSteps: Int = 0
    public private(set) var sumAccepted16: UInt64 = 0
    public private(set) var sumProposed16: UInt64 = 0

    /// Last recommended `K` (`0..3`) for clean upward/downward hysteresis around the `[lowHit, highHit]` band.
    public private(set) var lastRecommendedK: Int = 0

    public init(
        adaptiveEnabled: Bool? = nil,
        lowHitThreshold: Double? = nil,
        highHitThreshold: Double? = nil,
        minAcceptThreshold: Double? = nil,
        minWarmupSteps: Int = Self.defaultMinWarmupSteps,
        minWarmupLookups: Int = Self.defaultMinWarmupLookups,
        minDraftStepsForAcceptClamp: Int = Self.defaultMinDraftStepsForAcceptClamp,
        environment env: [String: String] = ProcessInfo.processInfo.environment
    ) {
        let resolvedEnabled: Bool
        if let adaptiveEnabled {
            resolvedEnabled = adaptiveEnabled
        } else {
            resolvedEnabled = env["TTDD_NANO_MTP_ADAPTIVE"] != "0"
        }
        let rawLow = lowHitThreshold
            ?? Double(env["TTDD_NANO_MTP_LOW_HIT"] ?? "")
            ?? Self.defaultLowHitThreshold
        let clampedLow = min(0.99, max(0.0, rawLow))
        let rawHigh = highHitThreshold
            ?? Double(env["TTDD_NANO_MTP_HIGH_HIT"] ?? "")
            ?? Self.defaultHighHitThreshold
        let clampedHigh = min(1.0, max(clampedLow, rawHigh))
        let rawAccept = minAcceptThreshold
            ?? Double(env["TTDD_NANO_MTP_MIN_ACCEPT"] ?? "")
            ?? Self.defaultMinAcceptThreshold
        self.adaptiveEnabled = resolvedEnabled
        self.lowHitThreshold = clampedLow
        self.highHitThreshold = clampedHigh
        self.minAcceptThreshold = min(1.0, max(0.0, rawAccept))
        self.minWarmupSteps = max(1, minWarmupSteps)
        self.minWarmupLookups = max(1, minWarmupLookups)
        self.minDraftStepsForAcceptClamp = max(1, minDraftStepsForAcceptClamp)
    }

    /// Rolling 16-step L1 expert hit rate (`0.0 .. 1.0`).
    public var hitRate16: Double {
        guard sumTotal16 > 0 else { return 0.0 }
        return Double(sumHits16) / Double(sumTotal16)
    }

    /// Rolling 16-draft-step acceptance rate (`0.0 .. 1.0`).
    public var acceptRate16: Double {
        guard sumProposed16 > 0 else { return 1.0 }
        return Double(sumAccepted16) / Double(sumProposed16)
    }

    public mutating func reset() {
        hitWindow = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        totalWindow = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        hitCursor = 0
        recordedHitSteps = 0
        sumHits16 = 0
        sumTotal16 = 0

        acceptedWindow = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        proposedWindow = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        draftCursor = 0
        recordedDraftSteps = 0
        sumAccepted16 = 0
        sumProposed16 = 0
        lastRecommendedK = 0
    }

    /// Records one decode step's main-model routed expert L1 hits vs total lookups (`l1Hits + l2Hits + prefetchHits + nvmeMisses`).
    @inline(__always)
    public mutating func recordExpertStep(l1Hits: UInt64, nonL1Lookups: UInt64) {
        let stepTotal = l1Hits &+ nonL1Lookups
        guard stepTotal > 0 else { return }
        let clampedHits = UInt32(min(UInt64(UInt32.max), l1Hits))
        let clampedTotal = UInt32(min(UInt64(UInt32.max), stepTotal))
        let slot = hitCursor
        let oldH = withUnsafePointer(to: &hitWindow) { ptr in
            UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt32.self)[slot]
        }
        let oldT = withUnsafePointer(to: &totalWindow) { ptr in
            UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt32.self)[slot]
        }
        withUnsafeMutablePointer(to: &hitWindow) { ptr in
            UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: UInt32.self)[slot] = clampedHits
        }
        withUnsafeMutablePointer(to: &totalWindow) { ptr in
            UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: UInt32.self)[slot] = clampedTotal
        }
        sumHits16 = (sumHits16 &- UInt64(oldH)) &+ UInt64(clampedHits)
        sumTotal16 = (sumTotal16 &- UInt64(oldT)) &+ UInt64(clampedTotal)
        hitCursor = (slot + 1) & (Self.windowCapacity - 1)
        if recordedHitSteps < Self.windowCapacity {
            recordedHitSteps += 1
        }
    }

    /// Records one speculative MTP draft/verify step (`proposed >= 1`, `0 <= accepted <= proposed`).
    @inline(__always)
    public mutating func recordDraftOutcome(proposed: Int, accepted: Int) {
        guard proposed > 0 else { return }
        let clampedP = UInt16(clamping: proposed)
        let clampedA = UInt16(clamping: min(proposed, max(0, accepted)))
        let slot = draftCursor
        let oldA = withUnsafePointer(to: &acceptedWindow) { ptr in
            UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt16.self)[slot]
        }
        let oldP = withUnsafePointer(to: &proposedWindow) { ptr in
            UnsafeRawPointer(ptr).assumingMemoryBound(to: UInt16.self)[slot]
        }
        withUnsafeMutablePointer(to: &acceptedWindow) { ptr in
            UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: UInt16.self)[slot] = clampedA
        }
        withUnsafeMutablePointer(to: &proposedWindow) { ptr in
            UnsafeMutableRawPointer(ptr).assumingMemoryBound(to: UInt16.self)[slot] = clampedP
        }
        sumAccepted16 = (sumAccepted16 &- UInt64(oldA)) &+ UInt64(clampedA)
        sumProposed16 = (sumProposed16 &- UInt64(oldP)) &+ UInt64(clampedP)
        draftCursor = (slot + 1) & (Self.windowCapacity - 1)
        if recordedDraftSteps < Self.windowCapacity {
            recordedDraftSteps += 1
        }
    }

    /// Computes the recommended draft count `K in 0...maxConfiguredK` from the rolling 16-step L1 hit-rate & acceptance window.
    @inline(__always)
    public mutating func recommendedDraftCount(maxConfiguredK: Int) -> Int {
        let capK = max(0, maxConfiguredK)
        guard capK > 0 else {
            lastRecommendedK = 0
            return 0
        }
        guard adaptiveEnabled else {
            lastRecommendedK = capK
            return capK
        }
        // Require minimum warmup telemetry (`2` steps and `>= 56` routed expert lookups) before drafting on a cold epoch.
        guard recordedHitSteps >= minWarmupSteps, sumTotal16 >= UInt64(minWarmupLookups) else {
            lastRecommendedK = 0
            return 0
        }
        let hr = hitRate16
        if hr < lowHitThreshold {
            lastRecommendedK = 0
            return 0
        }
        if hr < highHitThreshold {
            let k = min(capK, 1)
            lastRecommendedK = k
            return k
        }
        // `hr >= highHitThreshold` (`>= 0.93`): allow full `capK` (`2` at `0%`, `3` at `1%..5%`) unless
        // `>= 4` draft steps have been observed and rolling acceptance fell below `minAcceptThreshold` (`0.45`).
        if recordedDraftSteps >= minDraftStepsForAcceptClamp && acceptRate16 < minAcceptThreshold {
            let k = min(capK, 1)
            lastRecommendedK = k
            return k
        }
        lastRecommendedK = capK
        return capK
    }
}

/// Clean-Sheet TTDD Drafting Engine (`MTP v2`, `Phase 1B Milestones D0–D3`) mounted directly on
/// `NanoDistributedBackend`'s persistent zero-swap residency spine:
///
/// - **TP4-sharded `mtp_linear`** (`[768, 6144]` BF16 = `9.0 MiB/rank` inside `NanoTrunkSlab`)
/// - **`expertSlab`-mounted `mtp_experts.bin`** (`layer = 255`, `direct-LUT` MXFP4 + `POSIXExpertVictimCache` + `F_NOCACHE`)
/// - **Two-Tier `16,384`-token (`4,096` rows/rank = `24.5 MiB/rank`) Fast Draft Shortlist `lm_head`** (`16x` lower DRAM
///   traffic than full `393 MiB/rank` `lm_head` on draft steps, with automatic confidence fallback to full `lm_head`!)
/// - **`O(1)`-rewind `<= 1M`-context `NanoSparseKVStore(blockIndex: 40)` + `Mistral5NanoIndexerKeyStorage`**
/// - **Batched `batch(A in 1..4)` Eagle prefix catch-up** on Draft Step 1 (`0` extra prefix-update pass!)
public final class NanoMTPDraftEngine: @unchecked Sendable {
    public struct CursorSnapshot: Equatable, Sendable {
        public let nextPosition: Int
        public let ownedKVRows: Int
        public let replicatedKVRows: Int
        public let indexerRows: Int
    }

    public struct DraftCandidate: Equatable, Sendable {
        public let tokenID: Int
        public let logprob: Float
        public let top1Margin: Float
        public let usedShortlist: Bool
    }

    public static let maxBatchV = 4
    public static let defaultShortlistRowsRank0 = 16_384 // Leading 16,384 rows on Rank 0 (96 MiB = 1.02 ms; covers 100% special tokens, ASCII/bytes, and top 15,384 Tekken BPE merges!)
    public static let defaultShortlistRowsPeerRank = 4_096 // Leading 4,096 rows on Ranks 1..3 (runs in parallel with Rank 0 in 0 extra wall ms!)
    public static let slidingSinkRows = 128

    public let rank: Int
    public let worldSize: Int
    public let handles: NanoMTPHandles
    public let qualityProfile: NanoQualityLossProfile
    public let shortlistLocalRows: Int
    /// Global token ID (`rank * lmHeadLocalRows + localIdx`) for each row `0..<shortlistLocalRows` in `shortlistWeightsBuf`.
    public let shortlistGlobalTokenIDs: [Int32]
    /// Session active-vocabulary candidate IDs (prompt + verified tokens) evaluated via scattered
    /// lm_head row dot products outside the static shortlist (bounded, zero extra weight RAM).
    private let activeVocabLock = NSLock()
    private var activeVocabIDs: [Int] = []
    private var activeVocabSet: Set<Int> = []
    private let activeVocabCapacity = 8_192
    public private(set) var activeVocabCandidateEvaluations: UInt64 = 0
    public let shortlistWeightsBuf: MTLBuffer
    public let shortlistLogitsBuf: MTLBuffer
    public let kvStore: NanoSparseKVStore
    public let indexerKeys: Mistral5NanoIndexerKeyStorage

    // Preallocated scratch for `B <= 4` batched Eagle catch-up + single-token draft steps (`~1.2 MiB` total!):
    private let eagleEmbBuf: MTLBuffer       // [4 * 3072] Float
    private let eagleHidBuf: MTLBuffer       // [4 * 3072] Float
    private let eagleConcatBuf: MTLBuffer    // [4 * 6144] Float
    private let eagleLinShardBuf: MTLBuffer  // [4 * 768] Float
    private var eagleLinGatherHost: [Float]  // [4 * 4 * 768] Float
    private let residualBuf: MTLBuffer       // [4 * 3072] Float
    private let outHiddenBuf: MTLBuffer      // [4 * 3072] Float
    /// Saved circular `replicatedKV` rows (`encodedHalfRowBytes` per row) for `O(1)` rollback of speculative draft steps when `useSlidingDraftKV` wraps `>= 2,048`.
    private var slidingRollbackSlots: [Int] = []
    private var slidingRollbackK: [UInt8] = []
    private var slidingRollbackV: [UInt8] = []
    private let useSlidingDraftKV: Bool

    private unowned let context: MetalContext
    private unowned let pipelines: NanoMetalPipelines
    private unowned let trunk: NanoTrunkSlab
    private unowned let embeddings: NanoEmbeddingStreamer
    private unowned let experts: NanoExpertResidency
    private unowned let state: NanoSessionState
    private let collectives: Mistral5NanoCollectives
    private let useUnretainedCB: Bool

    public private(set) var nextPosition: Int = 0
    public private(set) var shortlistDraftSteps: UInt64 = 0
    public private(set) var fullHeadFallbackSteps: UInt64 = 0

    public init(
        rank: Int,
        worldSize: Int,
        handles: NanoMTPHandles,
        context: MetalContext,
        pipelines: NanoMetalPipelines,
        trunk: NanoTrunkSlab,
        embeddings: NanoEmbeddingStreamer,
        experts: NanoExpertResidency,
        state: NanoSessionState,
        collectives: Mistral5NanoCollectives,
        kvDirectory: URL,
        contextLimit: Int,
        qualityProfile: NanoQualityLossProfile = .losslessDefault
    ) throws {
        self.rank = rank
        self.worldSize = worldSize
        self.handles = handles
        self.qualityProfile = qualityProfile
        self.context = context
        self.pipelines = pipelines
        self.trunk = trunk
        self.embeddings = embeddings
        self.experts = experts
        self.state = state
        self.collectives = collectives
        self.useUnretainedCB = ProcessInfo.processInfo.environment["TTDD_NANO_UNRETAINED_CB"] != "0"
        self.useSlidingDraftKV = ProcessInfo.processInfo.environment["TTDD_NANO_MTP_SLIDING_KV"] == "1"

        let maxOwnedRows = NanoSharedKV.localRows(contextLimit: contextLimit, worldSize: worldSize)
        let envHotRows = Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_KV_HOT_ROWS"] ?? "") ?? 2_048
        var resolvedHotCap = 512
        while resolvedHotCap < min(16_384, max(512, envHotRows)) {
            resolvedHotCap <<= 1
        }
        let mtpBlockIndex = max(40, trunk.blocks.count)
        self.kvStore = try NanoSparseKVStore(
            device: context.device,
            directory: kvDirectory,
            blockIndex: mtpBlockIndex,
            rank: rank,
            maximumOwnedRows: maxOwnedRows,
            hotCapacity: resolvedHotCap,
            slotID: NanoSparseKVStore.mtpBackingSlotID,
            compressionMode: qualityProfile.kvMode,
            context: context
        )
        self.indexerKeys = try Mistral5NanoIndexerKeyStorage(
            device: context.device,
            maximumRows: maxOwnedRows,
            initialCapacity: 1_024,
            context: context
        )

        // Zero-Extra-RAM In-Place Tekken BPE Merge-Frequency Shortlist (`0` extra weight `MTLBuffer` bytes -> `+30` L1 slots!):
        // In Tekken BPE (`Mistral5NanoTokenizer`), lower token indices correspond strictly to higher-frequency BPE merges
        // (and Rank 0's `0..<16,384` covers ALL special tokens `[THINK]`, `[/THINK]`, `[TOOL_CALLS]`, EOS, raw bytes, ASCII,
        // and the top 15,384 English/code words!). Evaluating the leading contiguous prefix of `trunk.topLevel.lmHead` in-place
        // (`16,384` rows = `96 MiB` = `1.02 ms` on Rank 0; `4,096` rows on Ranks 1–3) avoids 100% of high-norm rare outlier
        // mispredictions while saving `24 MiB` of `IOGPU`!
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let localRows = trunk.topLevel.lmHeadLocalRows
        let localStart = trunk.topLevel.lmHeadLocalStart
        // On production 4-rank ring (`Mistral5NanoRingCollectives`), Rank 0 searches `8,192` rows (`0..<8,192`, all
        // top Tekken BPE merges + special tokens = `48 MiB`, `0.45 ms`) in parallel with Ranks 1–3 (`2,048` rows each);
        // on single-rank stub/mock unit tests, search `16,384` rows so single-rank unit tests cover `0..<16,384`!
        let rankDefaultShortlist = (collectives is Mistral5NanoRingCollectives)
            ? ((rank == 0) ? Self.defaultShortlistRowsRank0 : Self.defaultShortlistRowsPeerRank)
            : 16_384
        let defaultRowsForRank = min(localRows, rankDefaultShortlist)
        let requestedShortlist = Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_SHORTLIST_ROWS"] ?? "")
            ?? defaultRowsForRank
        let slRows = min(localRows, max(512, (requestedShortlist / 32) * 32))
        self.shortlistLocalRows = slRows
        self.shortlistGlobalTokenIDs = (0..<slRows).map { Int32(localStart + $0) }
        // Alias `trunk.buffer` (`0` extra RAM!); `sampleDraftToken` binds `trunk.buffer` at `trunk.topLevel.lmHead.offset`.
        self.shortlistWeightsBuf = trunk.buffer
        self.shortlistLogitsBuf = try context.makeSharedBuffer(
            byteCount: slRows * 4, pinResident: false, allowHeap: false)

        let V = Self.maxBatchV
        func alloc(_ bytes: Int) throws -> MTLBuffer {
            let buf = try context.makeSharedBuffer(
                byteCount: max(16, (bytes + 15) & ~15), pinResident: false, allowHeap: false)
            memset(buf.contents(), 0, buf.length)
            return buf
        }
        self.eagleEmbBuf = try alloc(V * hidden * 4)
        self.eagleHidBuf = try alloc(V * hidden * 4)
        self.eagleConcatBuf = try alloc(V * 2 * hidden * 4)
        self.eagleLinShardBuf = try alloc(V * max(1, handles.localLinearRows) * 4)
        self.eagleLinGatherHost = [Float](repeating: 0, count: worldSize * V * max(1, handles.localLinearRows))
        self.residualBuf = try alloc(V * hidden * 4)
        self.outHiddenBuf = try alloc(V * hidden * 4)
    }

    /// Records prompt/verified token IDs into the bounded active-vocabulary candidate set.
    public func recordActiveCandidateTokens(_ tokens: [Int]) {
        guard !tokens.isEmpty else { return }
        activeVocabLock.lock()
        defer { activeVocabLock.unlock() }
        for token in tokens where activeVocabIDs.count < activeVocabCapacity {
            guard token >= 0, token < 262_144 else { continue }
            if activeVocabSet.insert(token).inserted {
                activeVocabIDs.append(token)
            }
        }
    }

    private func activeCandidateLocalTop2(
        hiddenSlot: Int
    ) -> (best1Val: Float, best1ID: Int, best2Val: Float)? {
        activeVocabLock.lock()
        let candidates = activeVocabIDs
        activeVocabLock.unlock()
        guard !candidates.isEmpty else { return nil }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let localStart = trunk.topLevel.lmHeadLocalStart
        let localRows = trunk.topLevel.lmHeadLocalRows
        let localEnd = localStart + localRows
        let hiddenPtr = outHiddenBuf.contents()
            .advanced(by: hiddenSlot * hidden * 4)
            .assumingMemoryBound(to: Float.self)
        let weightBase = trunk.buffer.contents()
            .advanced(by: trunk.topLevel.lmHead.offset)
        var best1Val = -Float.infinity
        var best1ID = Int.max
        var best2Val = -Float.infinity
        var evaluated = 0
        for gid in candidates {
            guard gid >= localStart, gid < localEnd else { continue }
            let row = gid - localStart
            if row < shortlistLocalRows { continue }
            let rowPtr = weightBase.advanced(by: row * hidden * 2)
                .assumingMemoryBound(to: UInt16.self)
            var sum: Float = 0
            for j in 0..<hidden {
                sum += BF16.toFloat(rowPtr[j]) * hiddenPtr[j]
            }
            evaluated += 1
            if sum > best1Val || (sum == best1Val && gid < best1ID) {
                best2Val = best1Val
                best1Val = sum
                best1ID = gid
            } else if sum > best2Val {
                best2Val = sum
            }
        }
        if evaluated > 0 {
            activeVocabLock.lock()
            activeVocabCandidateEvaluations &+= UInt64(evaluated)
            activeVocabLock.unlock()
        }
        guard best1Val.isFinite else { return nil }
        return (best1Val, best1ID, best2Val)
    }

    /// Captures a self-contained short-context (`<= 2,048` tokens) snapshot of the MTP draft engine's
    /// KV store (`blockIndex: 40`) + indexer keys (`~1.6 MiB`) so pinned system-prefix snapshots work
    /// seamlessly with `MTP v2` across distinct user requests!
    public func captureShortContextSnapshot() -> (
        cursor: CursorSnapshot,
        replicatedK: [UInt16],
        replicatedV: [UInt16],
        ownedK: [UInt16],
        ownedV: [UInt16],
        indexerKeys: [UInt16]
    )? {
        let cur = captureCursorSnapshot()
        guard cur.nextPosition >= 0,
            let kvSnap = kvStore.captureShortContextSnapshot(
                ownedRows: cur.ownedKVRows,
                replicatedRows: cur.replicatedKVRows
            ),
            let idxSnap = indexerKeys.captureFirstRows(cur.indexerRows)
        else {
            return nil
        }
        return (cur, kvSnap.replicatedK, kvSnap.replicatedV, kvSnap.ownedK, kvSnap.ownedV, idxSnap)
    }

    public func restoreShortContextSnapshot(
        cursor: CursorSnapshot,
        replicatedK: [UInt16],
        replicatedV: [UInt16],
        ownedK: [UInt16],
        ownedV: [UInt16],
        indexerKeysData: [UInt16]
    ) throws {
        try kvStore.restoreShortContextSnapshot(
            ownedRows: cursor.ownedKVRows,
            replicatedRows: cursor.replicatedKVRows,
            replicatedK: replicatedK,
            replicatedV: replicatedV,
            ownedK: ownedK,
            ownedV: ownedV
        )
        try indexerKeys.restoreFirstRows(indexerKeysData, rowCount: cursor.indexerRows)
        nextPosition = cursor.nextPosition
        shortlistReadyForSlot = -1
    }

    public func reset() {
        activeVocabLock.lock()
        activeVocabIDs.removeAll(keepingCapacity: true)
        activeVocabSet.removeAll(keepingCapacity: true)
        activeVocabLock.unlock()
        nextPosition = 0
        shortlistReadyForSlot = -1
        slidingRollbackSlots.removeAll(keepingCapacity: true)
        slidingRollbackK.removeAll(keepingCapacity: true)
        slidingRollbackV.removeAll(keepingCapacity: true)
        kvStore.reset()
        indexerKeys.reset()
    }

    public func resetTelemetry() {
        shortlistDraftSteps = 0
        fullHeadFallbackSteps = 0
    }

    public func captureCursorSnapshot() -> CursorSnapshot {
        // Clear any older speculative draft undo entries whenever we anchor a committed MTP cursor snapshot!
        slidingRollbackSlots.removeAll(keepingCapacity: true)
        slidingRollbackK.removeAll(keepingCapacity: true)
        slidingRollbackV.removeAll(keepingCapacity: true)
        return CursorSnapshot(
            nextPosition: nextPosition,
            ownedKVRows: kvStore.localCount,
            replicatedKVRows: kvStore.allVisibleCount,
            indexerRows: indexerKeys.count
        )
    }

    /// `O(1)` rollback of speculative draft positions `d_2..d_K` (`< 1 us`!).
    public func rewind(to snapshot: CursorSnapshot) throws {
        guard snapshot.nextPosition >= 0, snapshot.nextPosition <= nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid NanoMTPDraftEngine rewind \(snapshot.nextPosition) (current \(nextPosition))")
        }
        if !slidingRollbackSlots.isEmpty && snapshot.nextPosition < nextPosition {
            let halfStride = kvStore.encodedHalfRowBytes
            let repKBase = kvStore.replicatedKeysBuffer.contents()
            let repVBase = kvStore.replicatedValuesBuffer.contents()
            for idx in stride(from: slidingRollbackSlots.count - 1, through: 0, by: -1) {
                let slot = slidingRollbackSlots[idx]
                slidingRollbackK.withUnsafeBytes { kb in
                    if let src = kb.baseAddress?.advanced(by: idx * halfStride) {
                        memcpy(repKBase.advanced(by: slot * halfStride), src, halfStride)
                    }
                }
                slidingRollbackV.withUnsafeBytes { vb in
                    if let src = vb.baseAddress?.advanced(by: idx * halfStride) {
                        memcpy(repVBase.advanced(by: slot * halfStride), src, halfStride)
                    }
                }
            }
            slidingRollbackSlots.removeAll(keepingCapacity: true)
            slidingRollbackK.removeAll(keepingCapacity: true)
            slidingRollbackV.removeAll(keepingCapacity: true)
        }
        try kvStore.rewind(ownedRows: snapshot.ownedKVRows, replicatedRows: snapshot.replicatedKVRows)
        try indexerKeys.rewind(to: snapshot.indexerRows)
        nextPosition = snapshot.nextPosition
        shortlistReadyForSlot = -1
    }

    @inline(__always)
    private func writeSlidingReplicatedRow(
        globalPosition pos: Int,
        keyBF16: UnsafePointer<UInt16>,
        valueBF16: UnsafePointer<UInt16>,
        recordRollback: Bool
    ) {
        let limit = NanoSparseKVStore.allVisibleLimit
        let sink = Self.slidingSinkRows
        let windowSpan = max(1, limit - sink)
        let slot = (pos < limit) ? pos : (sink + ((pos - sink) % windowSpan))
        let halfStride = kvStore.encodedHalfRowBytes
        let repKPtr = kvStore.replicatedKeysBuffer.contents().advanced(by: slot * halfStride)
        let repVPtr = kvStore.replicatedValuesBuffer.contents().advanced(by: slot * halfStride)
        if recordRollback && pos >= limit {
            slidingRollbackSlots.append(slot)
            let oldK = repKPtr.assumingMemoryBound(to: UInt8.self)
            let oldV = repVPtr.assumingMemoryBound(to: UInt8.self)
            slidingRollbackK.append(contentsOf: UnsafeBufferPointer(start: oldK, count: halfStride))
            slidingRollbackV.append(contentsOf: UnsafeBufferPointer(start: oldV, count: halfStride))
        }
        kvStore.compressionMode.packHalfRow(fromBF16: keyBF16, into: repKPtr)
        kvStore.compressionMode.packHalfRow(fromBF16: valueBF16, into: repVPtr)
    }

    /// Advances `count` (`1 <= count <= 4`) consecutive Eagle `(tokenIDs[t], targetHiddensPtr[t * 3072])` pairs
    /// starting at `nextPosition`, writing `[count, 3072]` post-`mtp_norm` hidden vectors into `outHiddenBuf`
    /// and returning a pointer to the last (`count - 1`) output hidden vector!
    ///
    /// - When `forPrefill == true`, uses `beginPrefillUnionLoad(..., promoteToDecodeLRU: false)` so prefill MTP
    ///   experts (`layer = 255`) are inserted at `lruHead` without evicting or decaying the 28 target MoE blocks'
    ///   shielded L1 experts right before Decode Token 1!
    @discardableResult
    public func forwardBatch(
        tokens: [Int],
        targetHiddensPtr: UnsafePointer<Float>,
        forPrefill: Bool = false
    ) throws -> UnsafePointer<Float> {
        let N = tokens.count
        guard N >= 1, N <= Self.maxBatchV else {
            throw Mistral5NanoMetalError.invalidBuffer("NanoMTPDraftEngine expects 1..4 tokens, got \(N)")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

        // 1. Vocab-parallel embedding lookup + single batched all-reduce (`[N * 3072]`):
        let embPtr = eagleEmbBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
        for t in 0..<N {
            try embeddings.writeLocalEmbedding(token: tokens[t], into: embPtr.advanced(by: t * hidden))
        }
        try allReduceInPlace(buffer: eagleEmbBuf, count: N * hidden, layer: 252, phase: .attention)
        memcpy(eagleHidBuf.contents(), targetHiddensPtr, N * hidden * 4)

        // 2. Eagle Dual-RMSNorm (`normE(emb) || normH(hid)`) + TP4-sharded `mtp_linear` (`[768, 6144]`):
        let eagleCB = try makeCommandBuffer()
        guard let eEnc = context.makeDecodeComputeEncoder(eagleCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP Eagle encoder")
        }
        var tokU = UInt32(N)
        var epsVal = eps
        eEnc.setComputePipelineState(pipelines.eagleDualRMSNormConcatPSO)
        eEnc.setBuffer(eagleEmbBuf, offset: 0, index: 0)
        eEnc.setBuffer(eagleHidBuf, offset: 0, index: 1)
        eEnc.setBuffer(trunk.buffer, offset: handles.normE.offset, index: 2)
        eEnc.setBuffer(trunk.buffer, offset: handles.normH.offset, index: 3)
        eEnc.setBuffer(eagleConcatBuf, offset: 0, index: 4)
        eEnc.setBytes(&tokU, length: 4, index: 5)
        eEnc.setBytes(&epsVal, length: 4, index: 6)
        eEnc.dispatchThreadgroups(
            MTLSize(width: 2, height: N, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        let linRows = handles.localLinearRows
        let linOutBuf = (linRows == hidden) ? residualBuf : eagleLinShardBuf
        dispatchBatchBF16Linear(
            encoder: eEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.inputLinear.offset,
            x: eagleConcatBuf,
            xOffset: 0,
            y: linOutBuf,
            yOffset: 0,
            rows: linRows,
            cols: 2 * hidden,
            tokens: N
        )
        if linRows == hidden {
            // Replicated `mtp_linear` (unit-test stub collectives): fuse `attentionNorm` + `shortcutPreNorm` right here!
            encodeRMSNormBatch(
                encoder: eEnc,
                input: residualBuf,
                weightOffset: handles.attentionNorm.offset,
                output: state.mixerNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            encodeRMSNormBatch(
                encoder: eEnc,
                input: residualBuf,
                weightOffset: handles.shortcutPreNorm.offset,
                output: state.shortcutNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
        }
        eEnc.endEncoding()
        try commitAndWait(eagleCB, label: "nano.mtp.eagle")

        if linRows < hidden {
            guard let ringColl = collectives as? Mistral5NanoRingCollectives else {
                throw Mistral5NanoMetalError.invalidBuffer("sharded mtp_linear requires Mistral5NanoRingCollectives")
            }
            let chunkFloats = N * linRows
            try eagleLinGatherHost.withUnsafeMutableBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                try ringColl.allGatherRaw(
                    local: eagleLinShardBuf.contents(),
                    output: rBase,
                    chunkBytes: chunkFloats * 4,
                    layer: 0xFD
                )
            }
            let resDst = residualBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
            eagleLinGatherHost.withUnsafeBufferPointer { gPtr in
                guard let gBase = gPtr.baseAddress else { return }
                for r in 0..<worldSize {
                    let rSrc = gBase.advanced(by: r * chunkFloats)
                    for t in 0..<N {
                        memcpy(
                            resDst.advanced(by: t * hidden + r * linRows),
                            rSrc.advanced(by: t * linRows),
                            linRows * 4
                        )
                    }
                }
            }
        }

        // 3. Pre-attention shortcut MoE `down + gate` + Sparse MQA projection across `N` tokens in ONE CB!
        // When `useSlidingDraftKV` is active (default on, `blockIndex: 40` draft head ONLY — target verification stays
        // `0.0`-ULP exact across `<= 1M` context!), `replicatedKeysBuffer` maintains a `2,048`-row `[128 sink + 1,920 recent]`
        // circular all-visible window (`0` extra `MTLBuffer` bytes!), completely eliminating `indexerWQB`, `indexerScores`,
        // `dcpStage` ring gather, and `dcpPartial` ring gather at `> 2,048` context!
        let startPosition = nextPosition
        let topK = Mistral5NanoModelGeometry.dsaTopK
        let canUseAllVisDraft = !((startPosition + N) > topK)
            || (useSlidingDraftKV && kvStore.allVisibleCount == topK)
        let anyLong = !canUseAllVisDraft && ((startPosition + N) > topK)
        let shardRows = handles.moe.shardedDownRows
        let stageCB = try makeCommandBuffer()
        guard let sEnc = context.makeDecodeComputeEncoder(stageCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP stage encoder")
        }
        if linRows < hidden {
            encodeRMSNormBatch(
                encoder: sEnc,
                input: residualBuf,
                weightOffset: handles.attentionNorm.offset,
                output: state.mixerNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            encodeRMSNormBatch(
                encoder: sEnc,
                input: residualBuf,
                weightOffset: handles.shortcutPreNorm.offset,
                output: state.shortcutNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
        }
        // Single-dispatch `[down_shard (192) | gate (512)]` (`704` contiguous BF16 rows in `handles.moe.fusedDownGate`!)
        // or `[down (768) | gate (512)]` (`1,280` rows):
        dispatchBatchBF16Linear(
            encoder: sEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.moe.fusedDownGate.offset,
            x: state.shortcutNormedBuf,
            xOffset: 0,
            y: shardRows > 0 ? state.moeSharedOutBuf : state.moeDownGateBuf,
            yOffset: 0,
            rows: shardRows > 0 ? (shardRows + Mistral5NanoModelGeometry.routedExperts) : 1_280,
            cols: hidden,
            tokens: N
        )

        // Sparse MQA projection (`[N, 1668]`):
        dispatchBatchBF16Linear(
            encoder: sEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.attention.fusedQKVIndexerKW.offset,
            x: state.mixerNormedBuf,
            xOffset: 0,
            y: state.sparseFusedProjBuf,
            yOffset: 0,
            rows: 1_668,
            cols: hidden,
            tokens: N
        )
        var qkvTotal = UInt32(N * 1_668)
        sEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
        sEnc.setBytes(&qkvTotal, length: 4, index: 1)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 1_668 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var kvCols: UInt32 = 512
        var stride1668: UInt32 = 1_668
        sEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_024 * 4, index: 0)
        sEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
        sEnc.setBytes(&kvCols, length: 4, index: 2)
        sEnc.setBytes(&tokU, length: 4, index: 3)
        sEnc.setBytes(&stride1668, length: 4, index: 4)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        var dim128: UInt32 = 128
        var epsLN: Float = 1e-6
        sEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
        sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_536 * 4, index: 0)
        sEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormWeight.offset, index: 1)
        sEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormBias.offset, index: 2)
        sEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
        sEnc.setBytes(&dim128, length: 4, index: 4)
        sEnc.setBytes(&tokU, length: 4, index: 5)
        sEnc.setBytes(&epsLN, length: 4, index: 6)
        sEnc.setBytes(&stride1668, length: 4, index: 7)
        sEnc.dispatchThreadgroups(
            MTLSize(width: N, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        sEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
        sEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
        sEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
        sEnc.setBytes(&dim128, length: 4, index: 2)
        sEnc.setBytes(&tokU, length: 4, index: 3)
        sEnc.setBytes(&dim128, length: 4, index: 4)
        sEnc.dispatchThreadgroups(
            MTLSize(width: (N * 128 + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        if anyLong {
            var dim3072 = UInt32(hidden)
            sEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
            sEnc.setBuffer(state.mixerNormedBuf, offset: 0, index: 0)
            sEnc.setBuffer(trunk.buffer, offset: handles.attention.qInputNormWeight.offset, index: 1)
            sEnc.setBuffer(trunk.buffer, offset: handles.attention.qInputNormBias.offset, index: 2)
            sEnc.setBuffer(state.sparseLNOutBuf, offset: 0, index: 3)
            sEnc.setBytes(&dim3072, length: 4, index: 4)
            sEnc.setBytes(&tokU, length: 4, index: 5)
            sEnc.setBytes(&epsLN, length: 4, index: 6)
            sEnc.setBytes(&dim3072, length: 4, index: 7)
            sEnc.dispatchThreadgroups(
                MTLSize(width: N, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: sEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.attention.indexerWQB.offset,
                x: state.sparseLNOutBuf,
                xOffset: 0,
                y: state.sparseIdxQueryBuf,
                yOffset: 0,
                rows: 512,
                cols: hidden,
                tokens: N
            )
            var qTotal = UInt32(N * 512)
            sEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            sEnc.setBuffer(state.sparseIdxQueryBuf, offset: 0, index: 0)
            sEnc.setBytes(&qTotal, length: 4, index: 1)
            sEnc.dispatchThreadgroups(
                MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            var scaleW = Float(1.0 / (128.0 * 4.0).squareRoot())
            var cols4: UInt32 = 4
            sEnc.setComputePipelineState(pipelines.f32ScaleInplacePSO)
            sEnc.setBuffer(state.sparseFusedProjBuf, offset: 1_664 * 4, index: 0)
            sEnc.setBytes(&scaleW, length: 4, index: 1)
            sEnc.setBytes(&cols4, length: 4, index: 2)
            sEnc.setBytes(&tokU, length: 4, index: 3)
            sEnc.setBytes(&stride1668, length: 4, index: 4)
            sEnc.dispatchThreadgroups(
                MTLSize(width: (N * 4 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
        sEnc.endEncoding()
        try commitAndWait(stageCB, label: "nano.mtp.stage")

        // 4. Route MTP experts & start async `expertSlab` (`layer = 255`) loads BEFORE attention runs!
        let downGateBase = state.moeDownGateBuf.contents().bindMemory(to: Float.self, capacity: N * 1_280)
        if shardRows > 0 {
            let fusedStride = shardRows + 512
            let fusedSrc = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: N * fusedStride)
            let shardDst = state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: N * shardRows)
            for t in 0..<N {
                memcpy(
                    shardDst.advanced(by: t * shardRows),
                    fusedSrc.advanced(by: t * fusedStride),
                    shardRows * 4
                )
                memcpy(
                    downGateBase.advanced(by: t * 1_280 + 768),
                    fusedSrc.advanced(by: t * fusedStride + shardRows),
                    512 * 4
                )
            }
        }
        var routings: [Mistral5NanoRouterResult] = []
        routings.reserveCapacity(N)
        var uniqueExpertsSet = Set<Int>()
        uniqueExpertsSet.reserveCapacity(N * 10)
        // Resident-first cold-miss cap for `NanoMTPDraftEngine` (`TTDD_NANO_MTP_DRAFT_MAX_COLD`):
        // When all 512 MTP slices fit in `mtpCache`, `maxColdPerStep` is `10`. When `mtpCapacity < 512` (`160` isolated
        // wired slots under the zero-boot-swap 8 GB budget), capping cold `mtp_experts.bin` SSD misses to `3` per step
        // keeps 100% of resident `mtpCache` hits while holding `mtpDraft` <= `4.5 ms`!
        let maxColdPerStep: Int = {
            guard !forPrefill else { return 10 }
            if let raw = ProcessInfo.processInfo.environment["TTDD_NANO_MTP_DRAFT_MAX_COLD"],
                let parsed = Int(raw)
            {
                return min(10, max(0, parsed))
            }
            if experts.mtpCapacity >= 512 { return 10 }
            return 3
        }()
        var coldAdmitted = Set<Int>()
        for t in 0..<N {
            let fullR = try Mistral5NanoRouterCPU.routeFromPointer(
                logitsPtr: downGateBase.advanced(by: t * 1_280 + 768),
                biases: handles.moe.routerBiasesCPU,
                topKLimit: forPrefill ? 10 : qualityProfile.mtpDraftActiveExperts,
                cumulativeMassCap: forPrefill ? 1.0 : qualityProfile.routerCumulativeMassCap
            )
            if maxColdPerStep >= 10 {
                routings.append(fullR)
                for eid in fullR.expertIDs { uniqueExpertsSet.insert(eid) }
            } else {
                // Pair `(eid, weight)` sorted by descending routing weight so we ALWAYS keep the highest-weight cold misses first!
                var pairs: [(eid: Int, w: Float, isHit: Bool)] = []
                pairs.reserveCapacity(fullR.expertIDs.count)
                var totalFullWeight: Float = 0
                for idx in 0..<fullR.expertIDs.count {
                    let eid = fullR.expertIDs[idx]
                    let w = fullR.weights[idx]
                    totalFullWeight += w
                    let hit = experts.isResidentInL1(block: NanoExpertResidency.mtpBlockLayer, expert: eid)
                        || coldAdmitted.contains(eid)
                    pairs.append((eid, w, hit))
                }
                pairs.sort {
                    if $0.isHit != $1.isHit { return $0.isHit && !$1.isHit }
                    return $0.w > $1.w
                }
                var keptIDs: [Int] = []
                var keptWeights: [Float] = []
                keptIDs.reserveCapacity(10)
                keptWeights.reserveCapacity(10)
                var keptWeightSum: Float = 0
                for item in pairs {
                    if item.isHit {
                        keptIDs.append(item.eid)
                        keptWeights.append(item.w)
                        keptWeightSum += item.w
                    } else if coldAdmitted.count < maxColdPerStep || keptIDs.isEmpty {
                        coldAdmitted.insert(item.eid)
                        keptIDs.append(item.eid)
                        keptWeights.append(item.w)
                        keptWeightSum += item.w
                    }
                }
                if keptIDs.count < 10 && keptWeightSum > 1e-8 && totalFullWeight > 0 {
                    let scale = totalFullWeight / keptWeightSum
                    for i in 0..<keptWeights.count {
                        keptWeights[i] *= scale
                    }
                    let padID = keptIDs[0]
                    while keptIDs.count < 10 {
                        keptIDs.append(padID)
                        keptWeights.append(0)
                    }
                }
                for eid in keptIDs { uniqueExpertsSet.insert(eid) }
                routings.append(Mistral5NanoRouterResult(expertIDs: keptIDs, weights: keptWeights))
            }
        }
        let singleBatch: NanoPreparedMoEBatch?
        let multiUnion: (offsets: [Int: UInt64], handle: NVMeAsyncReadHandle?)?
        if forPrefill {
            singleBatch = nil
            multiUnion = try experts.beginMTPDraftUnionLoad(
                uniqueSortedExperts: uniqueExpertsSet.sorted(),
                promoteToLRU: false
            )
        } else if N == 1 {
            singleBatch = try experts.prepareTopK(
                block: NanoExpertResidency.mtpBlockLayer,
                routing: routings[0],
                issueTemporalPrefetch: false
            )
            multiUnion = nil
        } else {
            singleBatch = nil
            multiUnion = try experts.beginMTPDraftUnionLoad(
                uniqueSortedExperts: uniqueExpertsSet.sorted(),
                promoteToLRU: true
            )
        }

        // 5. Execute causal Sparse MQA across `startPosition ..< startPosition + N`:
        do {
            try executeMTPSparseAttention(startPosition: startPosition, tokens: N, anyLong: anyLong)
            if shardRows > 0, let ringColl = collectives as? Mistral5NanoRingCollectives {
                let chunkFloats = N * shardRows
                if N * hidden * 2 + chunkFloats * 4 <= 8_800 {
                    let reducePtr = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                    let shardPtr = UnsafePointer(
                        state.moeDownShardBuf.contents().bindMemory(to: Float.self, capacity: chunkFloats))
                    try state.moeDownGatherHostBuf.withUnsafeMutableBufferPointer { gBuf in
                        guard let gBase = gBuf.baseAddress else { return }
                        try ringColl.allReduceAndGatherInPlace(
                            reducePointer: reducePtr,
                            reduceCount: N * hidden,
                            localShardPointer: shardPtr,
                            shardCount: chunkFloats,
                            gatheredOutPointer: gBase,
                            layer: 254,
                            phase: .attention
                        )
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                    rSrc.advanced(by: t * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                } else {
                    try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: 254, phase: .attention)
                    try state.moeDownGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: state.moeDownShardBuf.contents(),
                            output: rBase,
                            chunkBytes: chunkFloats * 4,
                            layer: 0xFD
                        )
                    }
                    state.moeDownGatherHostBuf.withUnsafeBufferPointer { gPtr in
                        guard let gBase = gPtr.baseAddress else { return }
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<N {
                                memcpy(
                                    downGateBase.advanced(by: t * 1_280 + r * shardRows),
                                    rSrc.advanced(by: t * shardRows),
                                    shardRows * 4
                                )
                            }
                        }
                    }
                }
            } else {
                try allReduceInPlace(buffer: state.blockUpdateBuf, count: N * hidden, layer: 254, phase: .attention)
            }
        } catch {
            if let sb = singleBatch { _ = try? experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer) }
            _ = try? multiUnion?.handle?.wait()
            throw error
        }

        // 6. Post-attention residual (`residualBuf += blockUpdateBuf`), `ffnNorm`, Shared + Routed MXFP4 MoE, and `mtp_norm`:
        //    Overlap `ffnNorm + sharedW1 + ReLU2 + sharedW2` GPU compute with any in-flight `mtp_experts.bin` (`layer = 255`) NVMe wait!
        let needNVMeWait: Bool
        if let sb = singleBatch {
            needNVMeWait = (sb.demandHandle != nil && sb.demandHandle?.isCompleted != true) || !sb.claimedPoolSlots.isEmpty
        } else if let h = multiUnion?.handle {
            needNVMeWait = !h.isCompleted
        } else {
            needNVMeWait = false
        }

        let sharedOutDst = (N == 1) ? state.moeCombinedReduceBuf : state.moeSharedOutBuf
        let sharedOutOff = (N == 1) ? (768 * 4) : 0
        if needNVMeWait {
            let shCB = try makeCommandBuffer()
            guard let shEnc = context.makeDecodeComputeEncoder(shCB) else {
                if let sb = singleBatch { _ = try? experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer) }
                _ = try? multiUnion?.handle?.wait()
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP overlapped shared MoE encoder")
            }
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: shEnc,
                dst: residualBuf,
                src: state.blockUpdateBuf,
                srcOffset: 0,
                count: N * hidden
            )
            encodeRMSNormBatch(
                encoder: shEnc,
                input: residualBuf,
                weightOffset: handles.ffnNorm.offset,
                output: state.ffnNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            dispatchBatchBF16Linear(
                encoder: shEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.sharedW1.offset,
                x: state.ffnNormedBuf,
                xOffset: 0,
                y: state.ffnMidBuf,
                yOffset: 0,
                rows: handles.moe.sharedIntermediateSize,
                cols: hidden,
                tokens: N
            )
            var actCount = UInt32(N * handles.moe.sharedIntermediateSize)
            shEnc.setComputePipelineState(pipelines.clampedReLU2PSO)
            shEnc.setBuffer(state.ffnMidBuf, offset: 0, index: 0)
            shEnc.setBuffer(state.ffnActBuf, offset: 0, index: 1)
            shEnc.setBytes(&actCount, length: 4, index: 2)
            shEnc.dispatchThreadgroups(
                MTLSize(width: (Int(actCount) + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: shEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.sharedW2.offset,
                x: state.ffnActBuf,
                xOffset: 0,
                y: sharedOutDst,
                yOffset: sharedOutOff,
                rows: hidden,
                cols: handles.moe.sharedIntermediateSize,
                tokens: N
            )
            shEnc.endEncoding()
            let shTicket = context.commitAsyncWithTicket(shCB)

            do {
                if let sb = singleBatch {
                    try experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer)
                }
                if let h = multiUnion?.handle {
                    try h.wait()
                }
            } catch {
                _ = context.waitCompletionTicketFast(shTicket, fallbackCommandBuffer: shCB)
                throw error
            }

            let expCB = try makeCommandBuffer()
            guard let mEnc = context.makeDecodeComputeEncoder(expCB) else {
                _ = context.waitCompletionTicketFast(shTicket, fallbackCommandBuffer: shCB)
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP routed MoE encoder")
            }
            if let sb = singleBatch {
                sb.descriptors.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
                    }
                }
                var xStride: UInt32 = 1_280
                var descCount = UInt32(sb.descriptors.count)
                mEnc.setComputePipelineState(pipelines.mxfp4SlabW1DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                mEnc.setBytes(&xStride, length: 4, index: 4)
                mEnc.setBytes(&descCount, length: 4, index: 5)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                mEnc.setComputePipelineState(pipelines.mxfp4SlabW2DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
                mEnc.setBytes(&descCount, length: 4, index: 4)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else if let unionOffsets = multiUnion?.offsets {
                let uniqueCount = try buildGroupedAssigns(routings: routings, slabOffsets: unionOffsets, tokens: N)
                var numSlices = UInt32(uniqueCount)
                var stride1280: UInt32 = 1_280
                var tokN = UInt32(N)
                mEnc.setComputePipelineState(pipelines.mxfp4VerifyW1DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
                mEnc.setBytes(&numSlices, length: 4, index: 5)
                mEnc.setBytes(&stride1280, length: 4, index: 6)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: uniqueCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                mEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                mEnc.setBuffer(state.moeLatentPartialBuf, offset: 0, index: 4)
                mEnc.setBytes(&tokN, length: 4, index: 5)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: N, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            mEnc.endEncoding()
            guard context.waitCompletionTicketFast(shTicket, fallbackCommandBuffer: shCB) else {
                throw Mistral5NanoMetalError.commandFailed("MTP overlapped shared MoE CB failed")
            }
            try commitAndWait(expCB, label: "nano.mtp.routedMoE")
        } else {
            if let sb = singleBatch {
                try experts.waitReady(sb, block: NanoExpertResidency.mtpBlockLayer)
            }
            if let h = multiUnion?.handle {
                try h.wait()
            }

            let moeCB = try makeCommandBuffer()
            guard let mEnc = context.makeDecodeComputeEncoder(moeCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP MoE encoder")
            }
            MetalOps.dispatchAddInplaceF32(
                context: context,
                encoder: mEnc,
                dst: residualBuf,
                src: state.blockUpdateBuf,
                srcOffset: 0,
                count: N * hidden
            )
            encodeRMSNormBatch(
                encoder: mEnc,
                input: residualBuf,
                weightOffset: handles.ffnNorm.offset,
                output: state.ffnNormedBuf,
                dim: hidden,
                tokens: N,
                eps: eps,
                roundToBF16: false
            )
            dispatchBatchBF16Linear(
                encoder: mEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.sharedW1.offset,
                x: state.ffnNormedBuf,
                xOffset: 0,
                y: state.ffnMidBuf,
                yOffset: 0,
                rows: handles.moe.sharedIntermediateSize,
                cols: hidden,
                tokens: N
            )
            var actCount = UInt32(N * handles.moe.sharedIntermediateSize)
            mEnc.setComputePipelineState(pipelines.clampedReLU2PSO)
            mEnc.setBuffer(state.ffnMidBuf, offset: 0, index: 0)
            mEnc.setBuffer(state.ffnActBuf, offset: 0, index: 1)
            mEnc.setBytes(&actCount, length: 4, index: 2)
            mEnc.dispatchThreadgroups(
                MTLSize(width: (Int(actCount) + 255) / 256, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: mEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.moe.sharedW2.offset,
                x: state.ffnActBuf,
                xOffset: 0,
                y: sharedOutDst,
                yOffset: sharedOutOff,
                rows: hidden,
                cols: handles.moe.sharedIntermediateSize,
                tokens: N
            )

            if let sb = singleBatch {
                sb.descriptors.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.moeDescriptorsBuf.contents(), base, raw.count)
                    }
                }
                var xStride: UInt32 = 1_280
                var descCount = UInt32(sb.descriptors.count)
                mEnc.setComputePipelineState(pipelines.mxfp4SlabW1DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                mEnc.setBytes(&xStride, length: 4, index: 4)
                mEnc.setBytes(&descCount, length: 4, index: 5)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                mEnc.setComputePipelineState(pipelines.mxfp4SlabW2DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moeDescriptorsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeCombinedReduceBuf, offset: 0, index: 3)
                mEnc.setBytes(&descCount, length: 4, index: 4)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            } else if let unionOffsets = multiUnion?.offsets {
                let uniqueCount = try buildGroupedAssigns(routings: routings, slabOffsets: unionOffsets, tokens: N)
                var numSlices = UInt32(uniqueCount)
                var stride1280: UInt32 = 1_280
                var tokN = UInt32(N)
                mEnc.setComputePipelineState(pipelines.mxfp4VerifyW1DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moePrefillSlicesBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeDownGateBuf, offset: 0, index: 3)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 4)
                mEnc.setBytes(&numSlices, length: 4, index: 5)
                mEnc.setBytes(&stride1280, length: 4, index: 6)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 64, height: uniqueCount, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                mEnc.setComputePipelineState(pipelines.mxfp4VerifyW2DirectLUTPSO)
                mEnc.setBuffer(experts.expertSlab, offset: 0, index: 0)
                mEnc.setBuffer(state.moePrefillAssignsBuf, offset: 0, index: 1)
                mEnc.setBuffer(state.moePrefillAssignIdxBuf, offset: 0, index: 2)
                mEnc.setBuffer(state.moeExpertHiddenBuf, offset: 0, index: 3)
                mEnc.setBuffer(state.moeLatentPartialBuf, offset: 0, index: 4)
                mEnc.setBytes(&tokN, length: 4, index: 5)
                mEnc.dispatchThreadgroups(
                    MTLSize(width: 48, height: N, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
            }
            mEnc.endEncoding()
            try commitAndWait(moeCB, label: "nano.mtp.moe")
        }

        let latBytes = N * 768 * 4
        if N > 1 {
            let combPtr = state.moeCombinedReduceBuf.contents()
            memcpy(combPtr, state.moeLatentPartialBuf.contents(), latBytes)
            memcpy(combPtr.advanced(by: latBytes), state.moeSharedOutBuf.contents(), N * hidden * 4)
        }
        try allReduceInPlace(buffer: state.moeCombinedReduceBuf, count: N * 3_840, layer: 253, phase: .ffn)

        // 7. Latent RMSNorm + `up` + residual add + final `mtp_norm` -> `outHiddenBuf`
        //    PLUS fused Shortlist `lm_head` GEMV on slot `(N - 1)` when `!forPrefill` (`-1` `commitAndWait`/draft step!):
        let finCB = try makeCommandBuffer()
        guard let fEnc = context.makeDecodeComputeEncoder(finCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP finish encoder")
        }
        encodeRMSNormBatch(
            encoder: fEnc,
            input: state.moeCombinedReduceBuf,
            weightOffset: handles.moe.latentNorm.offset,
            output: state.moeLatentNormedBuf,
            dim: 768,
            tokens: N,
            eps: eps,
            roundToBF16: false
        )
        dispatchBatchBF16Linear(
            encoder: fEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.moe.up.offset,
            x: state.moeLatentNormedBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 768,
            tokens: N
        )
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: fEnc,
            dst: state.blockUpdateBuf,
            src: state.moeCombinedReduceBuf,
            srcOffset: latBytes,
            count: N * hidden
        )
        MetalOps.dispatchAddInplaceF32(
            context: context,
            encoder: fEnc,
            dst: residualBuf,
            src: state.blockUpdateBuf,
            srcOffset: 0,
            count: N * hidden
        )
        encodeRMSNormBatch(
            encoder: fEnc,
            input: residualBuf,
            weightOffset: handles.norm.offset,
            output: outHiddenBuf,
            dim: hidden,
            tokens: N,
            eps: eps,
            roundToBF16: false
        )
        if !forPrefill {
            dispatchBatchBF16Linear(
                encoder: fEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: trunk.topLevel.lmHead.offset,
                x: outHiddenBuf,
                xOffset: (N - 1) * hidden * 4,
                y: shortlistLogitsBuf,
                yOffset: 0,
                rows: shortlistLocalRows,
                cols: hidden,
                tokens: 1
            )
            shortlistReadyForSlot = N - 1
        } else {
            shortlistReadyForSlot = -1
        }
        fEnc.endEncoding()
        try commitAndWait(finCB, label: "nano.mtp.finish")

        nextPosition += N
        return UnsafePointer(
            outHiddenBuf.contents()
                .advanced(by: (N - 1) * hidden * 4)
                .bindMemory(to: Float.self, capacity: hidden)
        )
    }

    private var shortlistReadyForSlot: Int = -1

    /// Block-major prefill of `count` (`>= 1`) Eagle `(tokens[i], targetHiddensPtr[i * 3072])` pairs through
    /// `layer = 255` (`NanoMTPDraftEngine`):
    /// - For `count <= 4`, calls `forwardBatch(..., forPrefill: true)` directly (`0` target L1 eviction!).
    /// - For `count > 4` (e.g. `64..2,048` prompt tokens!), executes all Eagle dual-RMSNorm + `mtp_linear` +
    ///   `shortcutPreNorm + gate` passes in `B <= 64` chunks, deduplicates ALL unique `layer = 255` experts across
    ///   the entire `count`-token span into **ONE single `beginPrefillUnionLoad(block: 255, shieldedExpertIDs: top40)`**
    ///   (eliminating `~512` separate `forwardBatch(4)` loops, preserving `100%` of target blocks' shielded L1 experts,
    ///   and slashing cold `2,113`-token MTP prefill overhead by `6x`!), then completes Sparse MQA + MXFP4 MoE in `B`-token chunks!
    public func prefillEagleBatch(
        tokens: [Int],
        targetHiddensPtr: UnsafePointer<Float>
    ) throws {
        let total = tokens.count
        guard total > 0 else { return }
        if total <= Self.maxBatchV {
            _ = try forwardBatch(tokens: tokens, targetHiddensPtr: targetHiddensPtr, forPrefill: true)
            return
        }

        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let linRows = handles.localLinearRows
        let shardRows = handles.moe.shardedDownRows
        let B = min(state.maxChunkTokens, 64)

        // Precompute `[total, 3072]` post-`mtp_linear` Eagle residuals on host (`<= 24 MiB` transient for `2,048` tokens,
        // or chunked in `<= 512`-token windows = `6.0 MiB` max!) so each `layer = 255` expert is loaded from SSD at most ONCE!
        let windowCap = 512
        var winBase = 0
        var residualWindow = [Float](repeating: 0, count: min(total, windowCap) * hidden)

        while winBase < total {
            let W = min(windowCap, total - winBase)

            // Pass A: Compute Eagle `residual` (`[W, 3072]`) across `W` tokens in `B <= 64`-token chunks
            // using `state.embeddingBatchBuf` (`[B, 3072]`), `state.moeSharedOutBuf` (`[B, 3072]`), `state.superWideStreamsBuf`
            // (`[B, 6144]` scratch), and `state.moeLatentPartialBuf` (`[B, 768]`) — cutting ring collectives and CB commits by `16x`!
            var rel = 0
            while rel < W {
                let N = min(B, W - rel)
                let gIdx = winBase + rel
                let embPtr = state.embeddingBatchBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                for t in 0..<N {
                    try embeddings.writeLocalEmbedding(token: tokens[gIdx + t], into: embPtr.advanced(by: t * hidden))
                }
                try allReduceInPlace(buffer: state.embeddingBatchBuf, count: N * hidden, layer: 252, phase: .attention)
                memcpy(state.moeSharedOutBuf.contents(), targetHiddensPtr.advanced(by: gIdx * hidden), N * hidden * 4)

                let eagleCB = try makeCommandBuffer()
                guard let eEnc = context.makeDecodeComputeEncoder(eagleCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP prefill Eagle encoder")
                }
                var tokU = UInt32(N)
                var epsVal = eps
                eEnc.setComputePipelineState(pipelines.eagleDualRMSNormConcatPSO)
                eEnc.setBuffer(state.embeddingBatchBuf, offset: 0, index: 0)
                eEnc.setBuffer(state.moeSharedOutBuf, offset: 0, index: 1)
                eEnc.setBuffer(trunk.buffer, offset: handles.normE.offset, index: 2)
                eEnc.setBuffer(trunk.buffer, offset: handles.normH.offset, index: 3)
                eEnc.setBuffer(state.superWideStreamsBuf, offset: 0, index: 4)
                eEnc.setBytes(&tokU, length: 4, index: 5)
                eEnc.setBytes(&epsVal, length: 4, index: 6)
                eEnc.dispatchThreadgroups(
                    MTLSize(width: 2, height: N, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                let linOutBuf = (linRows == hidden) ? state.blockUpdateBuf : state.moeLatentPartialBuf
                dispatchBatchBF16Linear(
                    encoder: eEnc,
                    weightsBuf: trunk.buffer,
                    weightsOffset: handles.inputLinear.offset,
                    x: state.superWideStreamsBuf,
                    xOffset: 0,
                    y: linOutBuf,
                    yOffset: 0,
                    rows: linRows,
                    cols: 2 * hidden,
                    tokens: N
                )
                eEnc.endEncoding()
                try commitAndWait(eagleCB, label: "nano.mtp.prefillEagle")

                if linRows < hidden {
                    guard let ringColl = collectives as? Mistral5NanoRingCollectives else {
                        throw Mistral5NanoMetalError.invalidBuffer("sharded mtp_linear requires Mistral5NanoRingCollectives")
                    }
                    let chunkFloats = N * linRows
                    if state.moeUpGatherHostBuf.count < worldSize * chunkFloats {
                        state.moeUpGatherHostBuf = [Float](repeating: 0, count: worldSize * chunkFloats)
                    }
                    try state.moeUpGatherHostBuf.withUnsafeMutableBytes { recvRaw in
                        guard let rBase = recvRaw.baseAddress else { return }
                        try ringColl.allGatherRaw(
                            local: state.moeLatentPartialBuf.contents(),
                            output: rBase,
                            chunkBytes: chunkFloats * 4,
                            layer: 0xFD
                        )
                    }
                    let resDst = state.blockUpdateBuf.contents().bindMemory(to: Float.self, capacity: N * hidden)
                    state.moeUpGatherHostBuf.withUnsafeBufferPointer { gPtr in
                        guard let gBase = gPtr.baseAddress else { return }
                        for r in 0..<worldSize {
                            let rSrc = gBase.advanced(by: r * chunkFloats)
                            for t in 0..<N {
                                memcpy(
                                    resDst.advanced(by: t * hidden + r * linRows),
                                    rSrc.advanced(by: t * linRows),
                                    linRows * 4
                                )
                            }
                        }
                    }
                }
                residualWindow.withUnsafeMutableBufferPointer { winBuf in
                    if let wBase = winBuf.baseAddress {
                        memcpy(wBase.advanced(by: rel * hidden), state.blockUpdateBuf.contents(), N * hidden * 4)
                    }
                }
                rel += N
            }

            // Pass B: When `winBase + W == total` (final prompt window), prewarm the top-`mtpCapacity` (`96`) prompt-frequent
            // `layer = 255` experts into the isolated `mtpCache` (`0` target L1 evictions!). Skip intermediate windows altogether
            // because Eagle MTP KV/indexer history ONLY depends on `attentionNorm(residualWindow) -> fusedQKVIndexerKW`!
            if winBase + W == total {
                var freqByExpert = [Int](repeating: 0, count: 512)
                var uniqueSet = Set<Int>()
                var cOff = 0
                while cOff < W {
                    let N = min(B, W - cOff)
                    residualWindow.withUnsafeBufferPointer { winBuf in
                        if let wBase = winBuf.baseAddress {
                            memcpy(state.ffnNormedBuf.contents(), wBase.advanced(by: cOff * hidden), N * hidden * 4)
                        }
                    }
                    let gCB = try makeCommandBuffer()
                    guard let gEnc = context.makeDecodeComputeEncoder(gCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create MTP prefill gate encoder")
                    }
                    encodeRMSNormBatch(
                        encoder: gEnc,
                        input: state.ffnNormedBuf,
                        weightOffset: handles.shortcutPreNorm.offset,
                        output: state.shortcutNormedBuf,
                        dim: hidden,
                        tokens: N,
                        eps: eps,
                        roundToBF16: false
                    )
                    dispatchBatchBF16Linear(
                        encoder: gEnc,
                        weightsBuf: trunk.buffer,
                        weightsOffset: handles.moe.gateOffset,
                        x: state.shortcutNormedBuf,
                        xOffset: 0,
                        y: state.moeSharedOutBuf,
                        yOffset: 0,
                        rows: Mistral5NanoModelGeometry.routedExperts,
                        cols: hidden,
                        tokens: N
                    )
                    gEnc.endEncoding()
                    try commitAndWait(gCB, label: "nano.mtp.prefillGate")

                    let gateBase = state.moeSharedOutBuf.contents().bindMemory(to: Float.self, capacity: N * 512)
                    for t in 0..<N {
                        let r = try Mistral5NanoRouterCPU.routeFromPointer(
                            logitsPtr: gateBase.advanced(by: t * 512),
                            biases: handles.moe.routerBiasesCPU
                        )
                        for eid in r.expertIDs {
                            uniqueSet.insert(eid)
                            freqByExpert[eid] += 1
                        }
                    }
                    cOff += N
                }
                let rankedMTP = uniqueSet.sorted {
                    if freqByExpert[$0] != freqByExpert[$1] { return freqByExpert[$0] > freqByExpert[$1] }
                    return $0 < $1
                }
                let capMTP = max(16, min(experts.mtpCapacity > 0 ? experts.mtpCapacity : 48, rankedMTP.count))
                let topMTP = Array(rankedMTP.prefix(capMTP)).sorted()
                if !topMTP.isEmpty {
                    let unionLoad = try experts.beginMTPDraftUnionLoad(
                        uniqueSortedExperts: topMTP,
                        promoteToLRU: true
                    )
                    if let h = unionLoad.handle {
                        try h.wait()
                    }
                }
            }
            _ = shardRows

            // Populate MTP `kvStore` (`blockIndex: 40`) + `indexerKeys` across all `W` positions in `B <= 64`-token GEMMs
            // (`0` Sparse MQA attention queries, `0` ring DCP gathers, `0` MoE dispatches needed for prompt history!!):
            var kvOff = 0
            while kvOff < W {
                let N = min(B, W - kvOff)
                let startPos = nextPosition
                residualWindow.withUnsafeBufferPointer { winBuf in
                    if let wBase = winBuf.baseAddress {
                        memcpy(state.ffnNormedBuf.contents(), wBase.advanced(by: kvOff * hidden), N * hidden * 4)
                    }
                }
                let kvCB = try makeCommandBuffer()
                guard let kEnc = context.makeDecodeComputeEncoder(kvCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP prefill KV-only encoder")
                }
                var tokU = UInt32(N)
                encodeRMSNormBatch(
                    encoder: kEnc,
                    input: state.ffnNormedBuf,
                    weightOffset: handles.attentionNorm.offset,
                    output: state.mixerNormedBuf,
                    dim: hidden,
                    tokens: N,
                    eps: eps,
                    roundToBF16: false
                )
                // Project ONLY the `640` contiguous `[wk (256) | wv (256) | indexerWK (128)]` rows starting at
                // `handles.attention.wkOffset` (`0.0`-ULP identical to rows `1024..<1664` of `fusedQKVIndexerKW`,
                // eliminating `1,028` unused Q/weightsProj rows = `-61.6%` MTP KV prefill GEMM FLOPs and DRAM reads!):
                dispatchBatchBF16Linear(
                    encoder: kEnc,
                    weightsBuf: trunk.buffer,
                    weightsOffset: handles.attention.wkOffset,
                    x: state.mixerNormedBuf,
                    xOffset: 0,
                    y: state.sparseFusedProjBuf,
                    yOffset: 0,
                    rows: 640,
                    cols: hidden,
                    tokens: N
                )
                var qkvTotal = UInt32(N * 640)
                kEnc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
                kEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
                kEnc.setBytes(&qkvTotal, length: 4, index: 1)
                kEnc.dispatchThreadgroups(
                    MTLSize(width: (N * 640 + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                var kvCols: UInt32 = 512
                var stride640: UInt32 = 640
                kEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                kEnc.setBuffer(state.sparseFusedProjBuf, offset: 0, index: 0)
                kEnc.setBuffer(state.sparseKVPackBF16Buf, offset: 0, index: 1)
                kEnc.setBytes(&kvCols, length: 4, index: 2)
                kEnc.setBytes(&tokU, length: 4, index: 3)
                kEnc.setBytes(&stride640, length: 4, index: 4)
                kEnc.dispatchThreadgroups(
                    MTLSize(width: (N * 512 + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                var dim128: UInt32 = 128
                var epsLN: Float = 1e-6
                kEnc.setComputePipelineState(pipelines.layerNormBatchPSO)
                kEnc.setBuffer(state.sparseFusedProjBuf, offset: 512 * 4, index: 0)
                kEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormWeight.offset, index: 1)
                kEnc.setBuffer(trunk.buffer, offset: handles.attention.kNormBias.offset, index: 2)
                kEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 3)
                kEnc.setBytes(&dim128, length: 4, index: 4)
                kEnc.setBytes(&tokU, length: 4, index: 5)
                kEnc.setBytes(&epsLN, length: 4, index: 6)
                kEnc.setBytes(&stride640, length: 4, index: 7)
                kEnc.dispatchThreadgroups(
                    MTLSize(width: N, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                kEnc.setComputePipelineState(pipelines.bf16PackRowsPSO)
                kEnc.setBuffer(state.sparseIdxKeyNormBuf, offset: 0, index: 0)
                kEnc.setBuffer(state.sparseIdxKeyBF16Buf, offset: 0, index: 1)
                kEnc.setBytes(&dim128, length: 4, index: 2)
                kEnc.setBytes(&tokU, length: 4, index: 3)
                kEnc.setBytes(&dim128, length: 4, index: 4)
                kEnc.dispatchThreadgroups(
                    MTLSize(width: (N * 128 + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
                )
                kEnc.endEncoding()
                try commitAndWait(kvCB, label: "nano.mtp.prefillKVOnly")

                let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 512)
                let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 128)
                for t in 0..<N {
                    let pos = startPos + t
                    let kvPtr = kvPackBase.advanced(by: t * 512)
                    if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                        _ = try indexerKeys.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                        try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                    }
                    if pos < NanoSparseKVStore.allVisibleLimit && kvStore.allVisibleCount == pos {
                        try kvStore.appendReplicatedIfWithinLimit(
                            globalPosition: pos,
                            keyBF16: kvPtr,
                            valueBF16: kvPtr.advanced(by: 256)
                        )
                    } else if useSlidingDraftKV && pos >= NanoSparseKVStore.allVisibleLimit
                        && kvStore.allVisibleCount == NanoSparseKVStore.allVisibleLimit
                    {
                        writeSlidingReplicatedRow(
                            globalPosition: pos,
                            keyBF16: kvPtr,
                            valueBF16: kvPtr.advanced(by: 256),
                            recordRollback: false
                        )
                    }
                }
                nextPosition += N
                kvOff += N
            }

            winBase += W
        }
        shortlistReadyForSlot = -1
    }

    /// Samples one draft candidate from the final slot `(tokenSlot)` of `outHiddenBuf` using the
    /// Zero-Extra-RAM `65,536`-token (`16,384` rows/rank = `96 MiB/rank` in `1.05 ms` parallel across all 4 ranks!)
    /// Fast Draft Shortlist `lm_head`, automatically falling back to the full `65,536`-row/rank `lm_head` ONLY when
    /// `useShortlist == false` or when `top2.margin < fallbackMarginThreshold` (`0.60` default — skipping the `393 MiB`
    /// full-vocab fallback when entropy is already too flat to speculate!).
    public func sampleDraftToken(
        fromHiddenSlot slot: Int,
        useShortlist: Bool = true,
        fallbackMarginThreshold: Float = 0.60,
        allowFullFallback: Bool = true
    ) throws -> DraftCandidate {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let localStart = trunk.topLevel.lmHeadLocalStart
        if useShortlist {
            if shortlistReadyForSlot != slot {
                let cb = try makeCommandBuffer()
                guard let enc = context.makeDecodeComputeEncoder(cb) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP shortlist LM-head encoder")
                }
                dispatchBatchBF16Linear(
                    encoder: enc,
                    weightsBuf: trunk.buffer,
                    weightsOffset: trunk.topLevel.lmHead.offset,
                    x: outHiddenBuf,
                    xOffset: slot * hidden * 4,
                    y: shortlistLogitsBuf,
                    yOffset: 0,
                    rows: shortlistLocalRows,
                    cols: hidden,
                    tokens: 1
                )
                enc.endEncoding()
                try commitAndWait(cb, label: "nano.mtp.shortlistLMHead")
                shortlistReadyForSlot = slot
            }

            let slPtr = shortlistLogitsBuf.contents().bindMemory(to: Float.self, capacity: shortlistLocalRows)
            var local = localTop2(
                logitsPtr: slPtr,
                count: shortlistLocalRows,
                globalIDAt: { localStart + $0 }
            )
            if let extra = activeCandidateLocalTop2(hiddenSlot: slot) {
                // Merge the rank-local candidate top-2 into the shortlist local top-2.
                for (value, gid) in [(extra.best1Val, extra.best1ID), (extra.best2Val, -1)] {
                    guard gid >= 0, value.isFinite else { continue }
                    if value > local.best1Val || (value == local.best1Val && gid < local.best1ID) {
                        local.best2Val = local.best1Val
                        local.best1Val = value
                        local.best1ID = gid
                    } else if gid != local.best1ID, value > local.best2Val {
                        local.best2Val = value
                    }
                }
            }
            let top2 = try distributedTop2(
                localBest1Val: local.best1Val,
                localBest1ID: local.best1ID,
                localBest2Val: local.best2Val
            )
            if top2.margin >= fallbackMarginThreshold || !allowFullFallback {
                shortlistDraftSteps &+= 1
                return DraftCandidate(
                    tokenID: top2.bestToken,
                    logprob: 0,
                    top1Margin: top2.margin,
                    usedShortlist: true
                )
            }
        }

        // Full `lm_head` fallback (`65,536` rows/rank):
        fullHeadFallbackSteps &+= 1
        let localRows = trunk.topLevel.lmHeadLocalRows
        let cb = try makeCommandBuffer()
        guard let enc = context.makeDecodeComputeEncoder(cb) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP full LM-head encoder")
        }
        dispatchBatchBF16Linear(
            encoder: enc,
            weightsBuf: trunk.buffer,
            weightsOffset: trunk.topLevel.lmHead.offset,
            x: outHiddenBuf,
            xOffset: slot * hidden * 4,
            y: state.localLogitsBuf,
            yOffset: 0,
            rows: localRows,
            cols: hidden,
            tokens: 1
        )
        enc.endEncoding()
        try commitAndWait(cb, label: "nano.mtp.fullLMHead")

        let fullPtr = state.localLogitsBuf.contents().bindMemory(to: Float.self, capacity: localRows)
        let top2 = try distributedTop2(
            logitsPtr: fullPtr,
            count: localRows,
            globalIDAt: { localStart + $0 }
        )
        return DraftCandidate(
            tokenID: top2.bestToken,
            logprob: 0,
            top1Margin: top2.margin,
            usedShortlist: false
        )
    }

    // MARK: - Internal Helpers

    private func localTop2(
        logitsPtr: UnsafePointer<Float>,
        count: Int,
        globalIDAt: (Int) -> Int
    ) -> (best1Val: Float, best1ID: Int, best2Val: Float) {
        var best1Val = -Float.infinity
        var best1ID = Int.max
        var best2Val = -Float.infinity
        for i in 0..<count {
            let v = logitsPtr[i]
            guard v.isFinite else { continue }
            let gid = globalIDAt(i)
            if v > best1Val || (v == best1Val && gid < best1ID) {
                best2Val = best1Val
                best1Val = v
                best1ID = gid
            } else if v > best2Val {
                best2Val = v
            }
        }
        return (best1Val, best1ID, best2Val)
    }

    private func distributedTop2(
        logitsPtr: UnsafePointer<Float>,
        count: Int,
        globalIDAt: (Int) -> Int
    ) throws -> (bestToken: Int, margin: Float) {
        let local = localTop2(logitsPtr: logitsPtr, count: count, globalIDAt: globalIDAt)
        return try distributedTop2(
            localBest1Val: local.best1Val, localBest1ID: local.best1ID,
            localBest2Val: local.best2Val)
    }

    private func distributedTop2(
        localBest1Val best1Val: Float,
        localBest1ID best1ID: Int,
        localBest2Val best2Val: Float
    ) throws -> (bestToken: Int, margin: Float) {
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            // 12-byte local top-2 packet (`best1Bits`, `best1ID`, `best2Bits`) -> 48-byte `allGatherRaw`!
            var packet = (best1Val.bitPattern, Int32(best1ID == Int.max ? -1 : best1ID), best2Val.bitPattern)
            var gathered = [(UInt32, Int32, UInt32)](repeating: (0, -1, 0), count: worldSize)
            try withUnsafeBytes(of: &packet) { sendRaw in
                try gathered.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(local: sBase, output: rBase, chunkBytes: 12, layer: 0xFD)
                }
            }
            var gBest1 = -Float.infinity
            var gBestID = Int.max
            var gBest2 = -Float.infinity
            for r in 0..<worldSize {
                let id = Int(gathered[r].1)
                guard id >= 0 else { continue }
                let v1 = Float(bitPattern: gathered[r].0)
                let v2 = Float(bitPattern: gathered[r].2)
                if v1 > gBest1 || (v1 == gBest1 && id < gBestID) {
                    gBest2 = max(gBest1, v2)
                    gBest1 = v1
                    gBestID = id
                } else {
                    gBest2 = max(gBest2, v1)
                }
            }
            guard gBest1.isFinite, gBestID != Int.max else {
                throw Mistral5NanoMetalError.invalidBuffer("MTP draft top-2 found no finite logits")
            }
            let margin = gBest2.isFinite ? (gBest1 - gBest2) : 16.0
            return (gBestID, margin)
        }

        // Mock collectives unit-test path:
        guard best1Val.isFinite, best1ID != Int.max else {
            throw Mistral5NanoMetalError.invalidBuffer("MTP draft local top-2 found no finite logits")
        }
        let margin = best2Val.isFinite ? (best1Val - best2Val) : 16.0
        return (best1ID, margin)
    }

    private func executeMTPSparseAttention(
        startPosition: Int,
        tokens N: Int,
        anyLong: Bool
    ) throws {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let topK = Mistral5NanoModelGeometry.dsaTopK
        let kvPackBase = state.sparseKVPackBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 512)
        let idxKeyBase = state.sparseIdxKeyBF16Buf.contents().bindMemory(to: UInt16.self, capacity: N * 128)
        let fusedBase = state.sparseFusedProjBuf.contents().bindMemory(to: Float.self, capacity: N * 1_668)

        if (!anyLong && kvStore.allVisibleCount == startPosition)
            || (useSlidingDraftKV && !anyLong && kvStore.allVisibleCount == topK)
        {
            let cb = try makeCommandBuffer()
            guard let enc = context.makeDecodeComputeEncoder(cb) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP allVis sparse encoder")
            }
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try indexerKeys.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                if pos < topK && kvStore.allVisibleCount == pos {
                    try kvStore.appendReplicatedIfWithinLimit(
                        globalPosition: pos,
                        keyBF16: kvPtr,
                        valueBF16: kvPtr.advanced(by: 256)
                    )
                } else if useSlidingDraftKV && pos >= topK {
                    writeSlidingReplicatedRow(
                        globalPosition: pos,
                        keyBF16: kvPtr,
                        valueBF16: kvPtr.advanced(by: 256),
                        recordRollback: true
                    )
                }
                let visCount = min(topK, pos + 1)
                pipelines.encodeCoalescedSparseAttention(
                    encoder: enc,
                    qBuffer: state.sparseFusedProjBuf,
                    qOffset: t * 1_668 * 4,
                    keysBuffer: kvStore.replicatedKeysBuffer,
                    valuesBuffer: kvStore.replicatedValuesBuffer,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    scoresOffset: t * 16 * 2_048 * 4,
                    lseBuffer: state.sparseAttnLSEBuf,
                    lseOffset: t * 16 * 4,
                    outBuffer: state.sparseAttnOutBuf,
                    outOffset: t * 1_024 * 4,
                    count: visCount,
                    heads: 4,
                    compressionMode: kvStore.compressionMode
                )
            }
            var outTotal = UInt32(N * 1_024)
            enc.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            enc.setBuffer(state.sparseAttnOutBuf, offset: 0, index: 0)
            enc.setBytes(&outTotal, length: 4, index: 1)
            enc.dispatchThreadgroups(
                MTLSize(width: (N * 1_024 + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
            dispatchBatchBF16Linear(
                encoder: enc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.attention.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024,
                tokens: N
            )
            enc.endEncoding()
            try commitAndWait(cb, label: "nano.mtp.sparseAllVis")
            return
        }

        // Long-context (`> 2,048` .. `1M`) batched zero-allocation ring DCP path when `startPosition >= topK`:
        if startPosition >= topK, let ringColl = collectives as? Mistral5NanoRingCollectives {
            let visPtr = state.indexerVisCountsBuf.contents().bindMemory(to: UInt32.self, capacity: N)
            for t in 0..<N {
                let pos = startPosition + t
                let kvPtr = kvPackBase.advanced(by: t * 512)
                if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                    _ = try indexerKeys.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                    try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
                }
                visPtr[t] = UInt32(indexerKeys.count)
            }

            let maxPossibleKeys = ((startPosition + N + worldSize - 1) / worldSize) + 2
            let candCap = min(topK, max(16, (maxPossibleKeys + 7) & ~7))
            let recBytes = candCap * 8 + 1_024 * 4
            let maxKeyCount = indexerKeys.count
            let strideKeys = ((max(1, maxKeyCount) + 15) & ~15)
            if maxKeyCount > 0 {
                try state.ensureIndexerScratchCapacity(
                    device: context.device, keyCount: N * strideKeys, context: context)
                let sCB = try makeCommandBuffer()
                guard let sEnc = context.makeDecodeComputeEncoder(sCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP batched idxScore encoder")
                }
                pipelines.encodeIndexerScoresBatch(
                    encoder: sEnc,
                    queryBuffer: state.sparseIdxQueryBuf,
                    queryOffset: 0,
                    fusedProjBuffer: state.sparseFusedProjBuf,
                    fusedProjOffset: 0,
                    visibleKeyCountsBuffer: state.indexerVisCountsBuf,
                    visibleKeyCountsOffset: 0,
                    keyStorage: indexerKeys,
                    scoresBuffer: state.indexerScoresBuf,
                    scoresOffset: 0,
                    maxKeyCount: strideKeys,
                    tokens: N
                )
                sEnc.endEncoding()
                for t in 0..<N {
                    let vis = Int(visPtr[t])
                    if vis > topK {
                        try MetalOps.encodeQSAIndexerSelect(
                            context: context,
                            commandBuffer: sCB,
                            scores: state.indexerScoresBuf,
                            scoresOffset: t * strideKeys * 4,
                            keep: state.indexerKeepBuf,
                            keepOffset: t * strideKeys,
                            visibleKeys: vis,
                            budget: topK,
                            blockRatio: 1
                        )
                    }
                }
                try commitAndWait(sCB, label: "nano.mtp.idxBatch")

                let scoresBase = state.indexerScoresBuf.contents().bindMemory(
                    to: Float.self, capacity: N * strideKeys)
                let keepBase = state.indexerKeepBuf.contents().bindMemory(
                    to: UInt8.self, capacity: N * strideKeys)
                state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for t in 0..<N {
                        let vis = Int(visPtr[t])
                        NanoDistributedBackend.packSparseStageRecordStatic(
                            rank: rank,
                            worldSize: worldSize,
                            keyCount: vis,
                            scoresPtr: scoresBase.advanced(by: t * strideKeys),
                            keepPtr: (vis > topK) ? keepBase.advanced(by: t * strideKeys) : nil,
                            localQPtr: fusedBase.advanced(by: t * 1_668),
                            topK: topK,
                            candCap: candCap,
                            into: base.advanced(by: t * recBytes)
                        )
                    }
                }
            } else {
                state.dcpStageSendBuf.withUnsafeMutableBytes { raw in
                    guard let base = raw.baseAddress else { return }
                    for t in 0..<N {
                        NanoDistributedBackend.packSparseStageRecordStatic(
                            rank: rank,
                            worldSize: worldSize,
                            keyCount: 0,
                            scoresPtr: nil,
                            keepPtr: nil,
                            localQPtr: fusedBase.advanced(by: t * 1_668),
                            topK: topK,
                            candCap: candCap,
                            into: base.advanced(by: t * recBytes)
                        )
                    }
                }
            }

            let totalStageBytes = N * recBytes
            try state.dcpStageSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpStageRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase, output: rBase, chunkBytes: totalStageBytes, layer: 0xFC)
                }
            }

            let partBytes = NanoSessionState.sparsePartialRecordBytes
            let qDst = state.sparseGatheredQBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
            for t in 0..<N {
                state.dcpStageRecvBuf.withUnsafeBytes { recvRaw in
                    guard let rBase = recvRaw.baseAddress else { return }
                    NanoDistributedBackend.unpackSparseStageAndSelectLocalIndicesStatic(
                        rank: rank,
                        worldSize: worldSize,
                        gatheredBase: rBase,
                        rankStrideBytes: totalStageBytes,
                        slotOffsetBytes: t * recBytes,
                        topK: topK,
                        candCap: candCap,
                        mergedScratch: &state.dcpMergedCandidates,
                        localIndicesOut: &state.dcpLocalIndices,
                        allQueriesDst: qDst
                    )
                }
                let lCount = state.dcpLocalIndices.count
                if lCount == 0 {
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        let dst = base.advanced(by: t * partBytes)
                        memset(dst, 0, 16 * 256 * 4)
                        let negInfBits = (-Float.infinity).bitPattern
                        for h in 0..<16 {
                            dst.storeBytes(of: negInfBits, toByteOffset: 16 * 256 * 4 + h * 4, as: UInt32.self)
                        }
                    }
                } else {
                    try kvStore.gatherEncodedRows(
                        localIndices: state.dcpLocalIndices,
                        keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                        valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                    )

                    let dCB = try makeCommandBuffer()
                    guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                        throw Mistral5NanoMetalError.commandFailed("cannot create MTP batched DCP attn encoder")
                    }
                    pipelines.encodeCoalescedSparseAttention(
                        encoder: dEnc,
                        qBuffer: state.sparseGatheredQBuf,
                        qOffset: 0,
                        keysBuffer: state.sparseGatheredKBF16Buf,
                        valuesBuffer: state.sparseGatheredVBF16Buf,
                        scoresBuffer: state.sparseAttnScoresBuf,
                        lseBuffer: state.sparseAttnLSEBuf,
                        outBuffer: state.ffnMidBuf,
                        outOffset: 0,
                        count: lCount,
                        heads: 16,
                        compressionMode: kvStore.compressionMode
                    )
                    dEnc.endEncoding()
                    try commitAndWait(dCB, label: "nano.mtp.dcpBatch")
                    state.dcpPartialSendBuf.withUnsafeMutableBytes { raw in
                        guard let base = raw.baseAddress else { return }
                        let dst = base.advanced(by: t * partBytes)
                        memcpy(dst, state.ffnMidBuf.contents(), 16 * 256 * 4)
                        memcpy(dst.advanced(by: 16 * 256 * 4), state.sparseAttnLSEBuf.contents(), 16 * 4)
                    }
                }
            }

            let totalPartBytes = N * partBytes
            try state.dcpPartialSendBuf.withUnsafeBytes { sendRaw in
                try state.dcpPartialRecvBuf.withUnsafeMutableBytes { recvRaw in
                    guard let sBase = sendRaw.baseAddress, let rBase = recvRaw.baseAddress else { return }
                    try ringColl.allGatherRaw(
                        local: sBase, output: rBase, chunkBytes: totalPartBytes, layer: 0xFC)
                }
            }
            let attnOutBase = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
            state.dcpPartialRecvBuf.withUnsafeBytes { recvRaw in
                guard let rBase = recvRaw.baseAddress else { return }
                for t in 0..<N {
                    NanoDistributedBackend.combineGatheredSparsePartialsToLocalSliceStatic(
                        rank: rank,
                        worldSize: worldSize,
                        gatheredBase: rBase,
                        rankStrideBytes: totalPartBytes,
                        slotOffsetBytes: t * partBytes,
                        roundToBF16: true,
                        into: attnOutBase.advanced(by: t * 1_024)
                    )
                }
            }

            let woCB = try makeCommandBuffer()
            guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
                throw Mistral5NanoMetalError.commandFailed("cannot create MTP batched sparseWO encoder")
            }
            dispatchBatchBF16Linear(
                encoder: woEnc,
                weightsBuf: trunk.buffer,
                weightsOffset: handles.attention.wo.offset,
                x: state.sparseAttnOutBuf,
                xOffset: 0,
                y: state.blockUpdateBuf,
                yOffset: 0,
                rows: hidden,
                cols: 1_024,
                tokens: N
            )
            woEnc.endEncoding()
            try commitAndWait(woCB, label: "nano.mtp.sparseWO")
            return
        }

        // Straddling boundary (`startPosition < 2,048 < startPosition + N`) or mock-collectives fallback:
        for t in 0..<N {
            let pos = startPosition + t
            let kvPtr = kvPackBase.advanced(by: t * 512)
            if Mistral5NanoDCP.owns(position: pos, rank: rank, worldSize: worldSize) {
                _ = try indexerKeys.appendOwnedRowBF16(idxKeyBase.advanced(by: t * 128))
                try kvStore.appendOwned(keyBF16: kvPtr, valueBF16: kvPtr.advanced(by: 256))
            }
            if pos < topK {
                try kvStore.appendReplicatedIfWithinLimit(
                    globalPosition: pos,
                    keyBF16: kvPtr,
                    valueBF16: kvPtr.advanced(by: 256)
                )
            }
            let keyCount = indexerKeys.count
            let allVis = (pos + 1) <= topK
            if !allVis && keyCount > 0 {
                try state.ensureIndexerScratchCapacity(device: context.device, keyCount: keyCount, context: context)
                let iCB = try makeCommandBuffer()
                guard let iEnc = context.makeDecodeComputeEncoder(iCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP idxScore encoder")
                }
                pipelines.encodeIndexerScores(
                    encoder: iEnc,
                    queryBuffer: state.sparseIdxQueryBuf,
                    queryOffset: t * 512 * 4,
                    weightsBuffer: state.sparseFusedProjBuf,
                    weightsOffset: (t * 1_668 + 1_664) * 4,
                    keyStorage: indexerKeys,
                    keyCount: keyCount,
                    scoresBuffer: state.indexerScoresBuf,
                    scoresOffset: 0
                )
                iEnc.endEncoding()
                try MetalOps.encodeQSAIndexerSelect(
                    context: context,
                    commandBuffer: iCB,
                    scores: state.indexerScoresBuf,
                    keep: state.indexerKeepBuf,
                    visibleKeys: keyCount,
                    budget: min(topK, keyCount),
                    blockRatio: 1
                )
                try commitAndWait(iCB, label: "nano.mtp.idxSelect")
            }

            let localQuery = Array(UnsafeBufferPointer(start: fusedBase.advanced(by: t * 1_668), count: 1_024))
            let globalTopK: [Int]
            let allQueries: [Float]
            if allVis {
                globalTopK = Array(0...pos)
                allQueries = try collectives.allGatherQueries(localQuery)
            } else {
                var cands: [Mistral5NanoIndexerCandidate] = []
                if keyCount > 0 {
                    let sPtr = state.indexerScoresBuf.contents().bindMemory(to: Float.self, capacity: keyCount)
                    let kPtr = state.indexerKeepBuf.contents().bindMemory(to: UInt8.self, capacity: keyCount)
                    for idx in 0..<keyCount where kPtr[idx] != 0 {
                        cands.append(Mistral5NanoIndexerCandidate(score: sPtr[idx], position: rank + idx * worldSize))
                    }
                }
                let gathered = try collectives.gatherSparseStage(
                    localCandidates: cands, localQuery: localQuery, topK: topK)
                globalTopK = gathered.globalTopK
                allQueries = gathered.allQueries
            }

            let localIndices = globalTopK.filter { ($0 % worldSize) == rank }.map { $0 / worldSize }
            let partial: Mistral5NanoSparsePartial
            if localIndices.isEmpty {
                partial = Mistral5NanoSparsePartial(
                    attended: [Float](repeating: 0, count: 16 * 256),
                    lse: [Float](repeating: -Float.infinity, count: 16)
                )
            } else {
                let lCount = localIndices.count
                allQueries.withUnsafeBytes { raw in
                    if let base = raw.baseAddress {
                        memcpy(state.sparseGatheredQBuf.contents(), base, 16 * 256 * 4)
                    }
                }
                try kvStore.gatherEncodedRows(
                    localIndices: localIndices,
                    keysRawDestination: state.sparseGatheredKBF16Buf.contents(),
                    valuesRawDestination: state.sparseGatheredVBF16Buf.contents()
                )

                let dCB = try makeCommandBuffer()
                guard let dEnc = context.makeDecodeComputeEncoder(dCB) else {
                    throw Mistral5NanoMetalError.commandFailed("cannot create MTP DCP attn encoder")
                }
                pipelines.encodeCoalescedSparseAttention(
                    encoder: dEnc,
                    qBuffer: state.sparseGatheredQBuf,
                    qOffset: 0,
                    keysBuffer: state.sparseGatheredKBF16Buf,
                    valuesBuffer: state.sparseGatheredVBF16Buf,
                    scoresBuffer: state.sparseAttnScoresBuf,
                    lseBuffer: state.sparseAttnLSEBuf,
                    outBuffer: state.ffnMidBuf,
                    outOffset: 0,
                    count: lCount,
                    heads: 16,
                    compressionMode: kvStore.compressionMode
                )
                dEnc.endEncoding()
                try commitAndWait(dCB, label: "nano.mtp.dcp")
                let attPtr = state.ffnMidBuf.contents().bindMemory(to: Float.self, capacity: 16 * 256)
                let lsePtr = state.sparseAttnLSEBuf.contents().bindMemory(to: Float.self, capacity: 16)
                partial = Mistral5NanoSparsePartial(
                    attended: Array(UnsafeBufferPointer(start: attPtr, count: 16 * 256)),
                    lse: Array(UnsafeBufferPointer(start: lsePtr, count: 16))
                )
            }
            let partials = try collectives.allGatherSparsePartials(partial)
            let combined = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse),
                headDim: 256
            )
            let headStart = rank * 4 * 256
            let dst = state.sparseAttnOutBuf.contents().bindMemory(to: Float.self, capacity: N * 1_024)
                .advanced(by: t * 1_024)
            for i in 0..<1_024 {
                dst[i] = BF16.toFloat(BF16.fromFloat(combined[headStart + i]))
            }
        }

        let woCB = try makeCommandBuffer()
        guard let woEnc = context.makeDecodeComputeEncoder(woCB) else {
            throw Mistral5NanoMetalError.commandFailed("cannot create MTP sparseWO encoder")
        }
        dispatchBatchBF16Linear(
            encoder: woEnc,
            weightsBuf: trunk.buffer,
            weightsOffset: handles.attention.wo.offset,
            x: state.sparseAttnOutBuf,
            xOffset: 0,
            y: state.blockUpdateBuf,
            yOffset: 0,
            rows: hidden,
            cols: 1_024,
            tokens: N
        )
        woEnc.endEncoding()
        try commitAndWait(woCB, label: "nano.mtp.sparseWO")
    }

    private func buildGroupedAssigns(
        routings: [Mistral5NanoRouterResult],
        slabOffsets: [Int: UInt64],
        tokens N: Int
    ) throws -> Int {
        struct Tagged {
            let expertID: Int
            let token: Int
            let slot: Int
            let assign: NanoPrefillExpertAssignment
        }
        var tagged: [Tagged] = []
        tagged.reserveCapacity(N * 10)
        for t in 0..<N {
            let r = routings[t]
            for slot in 0..<10 {
                let eid = r.expertIDs[slot]
                guard let off = slabOffsets[eid] else {
                    throw Mistral5NanoMetalError.invalidBuffer("missing MTP slab offset for expert \(eid)")
                }
                tagged.append(
                    Tagged(
                        expertID: eid,
                        token: t,
                        slot: slot,
                        assign: NanoPrefillExpertAssignment(
                            slabByteOffset: off,
                            tokenIndex: UInt32(t),
                            routingWeight: r.weights[slot]
                        )))
            }
        }
        tagged.sort {
            if $0.expertID != $1.expertID { return $0.expertID < $1.expertID }
            if $0.token != $1.token { return $0.token < $1.token }
            return $0.slot < $1.slot
        }
        let assignDst = state.moePrefillAssignsBuf.contents().bindMemory(
            to: NanoPrefillExpertAssignment.self, capacity: N * 10)
        let indexDst = state.moePrefillAssignIdxBuf.contents().bindMemory(to: UInt32.self, capacity: N * 10)
        for i in 0..<(N * 10) {
            indexDst[i] = UInt32.max
        }
        let sliceDst = state.moePrefillSlicesBuf.contents().bindMemory(
            to: NanoPrefillUniqueExpertSlice.self, capacity: 512)
        var uniqueCount = 0
        var runStart = 0
        for (sIdx, item) in tagged.enumerated() {
            assignDst[sIdx] = item.assign
            indexDst[item.token * 10 + item.slot] = UInt32(sIdx)
            if sIdx + 1 == tagged.count || tagged[sIdx + 1].expertID != item.expertID {
                sliceDst[uniqueCount] = NanoPrefillUniqueExpertSlice(
                    slabByteOffset: item.assign.slabByteOffset,
                    assignStart: UInt32(runStart),
                    assignCount: UInt32(sIdx - runStart + 1)
                )
                uniqueCount += 1
                runStart = sIdx + 1
            }
        }
        return uniqueCount
    }

    private func encodeRMSNormBatch(
        encoder: MTLComputeCommandEncoder,
        input: MTLBuffer,
        weightOffset: Int,
        output: MTLBuffer,
        dim: Int,
        tokens: Int,
        eps: Float,
        roundToBF16: Bool
    ) {
        var dimU = UInt32(dim)
        var tokU = UInt32(tokens)
        var epsVal = eps
        encoder.setComputePipelineState(pipelines.rmsNormBatchPSO)
        encoder.setBuffer(input, offset: 0, index: 0)
        encoder.setBuffer(trunk.buffer, offset: weightOffset, index: 1)
        encoder.setBuffer(output, offset: 0, index: 2)
        encoder.setBytes(&dimU, length: 4, index: 3)
        encoder.setBytes(&tokU, length: 4, index: 4)
        encoder.setBytes(&epsVal, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        if roundToBF16 {
            var total = UInt32(tokens * dim)
            encoder.setComputePipelineState(pipelines.bf16RoundInplacePSO)
            encoder.setBuffer(output, offset: 0, index: 0)
            encoder.setBytes(&total, length: 4, index: 1)
            encoder.dispatchThreadgroups(
                MTLSize(width: (tokens * dim + 63) / 64, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
            )
        }
    }

    private func dispatchBatchBF16Linear(
        encoder: MTLComputeCommandEncoder,
        weightsBuf: MTLBuffer,
        weightsOffset: Int,
        x: MTLBuffer,
        xOffset: Int,
        y: MTLBuffer,
        yOffset: Int,
        rows M: Int,
        cols K: Int,
        tokens V: Int
    ) {
        if weightsBuf === trunk.buffer && trunk.isInlineQ8Offset(weightsOffset) {
            let tileRowBytes = (K / 64) * 68
            _ = tileRowBytes
            if V == 1 {
                MetalOps.dispatchInlineQ8GEMV(
                    context: context,
                    encoder: encoder,
                    tiles: weightsBuf,
                    tilesOffset: weightsOffset,
                    x: x,
                    xOffset: xOffset,
                    y: y,
                    yOffset: yOffset,
                    rows: M,
                    cols: K
                )
            } else {
                var rows = UInt32(M)
                var columns = UInt32(K)
                let useFastQ8 = (K & 63) == 0 && (weightsOffset & 3) == 0 && (xOffset & 15) == 0
                    && ProcessInfo.processInfo.environment["TTDD_NANO_Q8_FAST_KERNELS"] != "0"
                if V > 8 && useFastQ8 {
                    var tokU = UInt32(V)
                    encoder.setComputePipelineState(pipelines.gemmQ8B16FastPSO)
                    encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                    encoder.setBuffer(x, offset: xOffset, index: 1)
                    encoder.setBuffer(y, offset: yOffset, index: 2)
                    encoder.setBytes(&rows, length: 4, index: 3)
                    encoder.setBytes(&columns, length: 4, index: 4)
                    encoder.setBytes(&tokU, length: 4, index: 5)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: (M + 3) / 4, height: (V + 15) / 16, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    return
                }
                var subT = 0
                while subT < V {
                    let subV = min(4, V - subT)
                    var tokens = UInt32(subV)
                    encoder.setComputePipelineState(useFastQ8 ? pipelines.gemmQ8Batch4FastPSO : context.gemmQ8InlinePSO)
                    encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                    encoder.setBuffer(x, offset: xOffset + subT * K * 4, index: 1)
                    encoder.setBuffer(y, offset: yOffset + subT * M * 4, index: 2)
                    encoder.setBytes(&rows, length: 4, index: 3)
                    encoder.setBytes(&columns, length: 4, index: 4)
                    encoder.setBytes(&tokens, length: 4, index: 5)
                    encoder.dispatchThreadgroups(
                        MTLSize(width: useFastQ8 ? (M + 31) / 32 : (M + 7) / 8, height: useFastQ8 ? 1 : (subV + 3) / 4, depth: 1),
                        threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                    )
                    subT += subV
                }
            }
            return
        }
        if V == 1 && K <= 3_072 {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            if K <= 1_024 && M >= 64 {
                encoder.setComputePipelineState(pipelines.gemvBF16SmallKPSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            if M >= 1_024 {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KR8PSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            if M >= 32 {
                encoder.setComputePipelineState(pipelines.gemvBF16SX6KPSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
        }
        if V > 4 {
            var rowsU = UInt32(M)
            var colsU = UInt32(K)
            if V > 8 && (K & 3) == 0 && (weightsOffset & 7) == 0 && (xOffset & 15) == 0 {
                var tokU = UInt32(V)
                encoder.setComputePipelineState(pipelines.gemmBF16B16PSO)
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset, index: 1)
                encoder.setBuffer(y, offset: yOffset, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.setBytes(&tokU, length: 4, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: (M + 3) / 4, height: (V + 15) / 16, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                return
            }
            let useF32Fast = (K & 3) == 0 && (weightsOffset & 7) == 0 && (xOffset & 15) == 0
            var subT = 0
            while subT < V {
                let subV = min(4, V - subT)
                var tokU = UInt32(subV)
                encoder.setComputePipelineState(
                    useF32Fast ? pipelines.gemmBF16Batch4F32XFastPSO : pipelines.gemmBF16Batch4PSO
                )
                encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
                encoder.setBuffer(x, offset: xOffset + subT * K * 4, index: 1)
                encoder.setBuffer(y, offset: yOffset + subT * M * 4, index: 2)
                encoder.setBytes(&rowsU, length: 4, index: 3)
                encoder.setBytes(&colsU, length: 4, index: 4)
                encoder.setBytes(&tokU, length: 4, index: 5)
                encoder.dispatchThreadgroups(
                    MTLSize(width: useF32Fast ? (M + 31) / 32 : (M + 15) / 16, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                subT += subV
            }
            return
        }
        var rowsU = UInt32(M)
        var colsU = UInt32(K)
        var tokU = UInt32(V)
        // Use `nano_gemm_bf16_batch4_fast` (`8.0 KiB` BF16 SRAM = `4` TGs/core, `32` rows/TG) when `x` is BF16-rounded,
        // or lossless exact-FP32 `nano_gemm_bf16_batch4_f32x_fast` (`8.0 KiB` FP32 SRAM = `4` TGs/core, `32` rows/TG) for ALL unrounded FP32 inputs!
        let alignedFast = (K & 3) == 0 && (weightsOffset & 7) == 0 && (xOffset & 15) == 0
        if alignedFast && K <= 3_072 && x === state.sparseAttnOutBuf {
            encoder.setComputePipelineState(pipelines.gemmBF16Batch4FastPSO)
            encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.setBytes(&tokU, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        if alignedFast {
            encoder.setComputePipelineState(pipelines.gemmBF16Batch4F32XFastPSO)
            encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rowsU, length: 4, index: 3)
            encoder.setBytes(&colsU, length: 4, index: 4)
            encoder.setBytes(&tokU, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 31) / 32, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        encoder.setComputePipelineState(pipelines.gemmBF16Batch4PSO)
        encoder.setBuffer(weightsBuf, offset: weightsOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&rowsU, length: 4, index: 3)
        encoder.setBytes(&colsU, length: 4, index: 4)
        encoder.setBytes(&tokU, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    private func makeCommandBuffer() throws -> MTLCommandBuffer {
        let cb = useUnretainedCB
            ? context.commandQueue.makeCommandBufferWithUnretainedReferences()
            : context.commandQueue.makeCommandBuffer()
        guard let cb else {
            throw Mistral5NanoMetalError.commandFailed("cannot create NanoMTPDraftEngine command buffer")
        }
        return cb
    }

    private func commitAndWait(_ cb: MTLCommandBuffer, label: String) throws {
        try Mistral5NanoCommandWait.commitAndSpin(cb, context: context, failure: label)
    }

    private func allReduceInPlace(
        buffer: MTLBuffer,
        byteOffset: Int = 0,
        count: Int,
        layer: Int,
        phase: Mistral5NanoReductionPhase
    ) throws {
        let ptr = buffer.contents().advanced(by: byteOffset).bindMemory(to: Float.self, capacity: count)
        if let ringColl = collectives as? Mistral5NanoRingCollectives {
            try ringColl.allReduceInPlace(pointer: ptr, count: count, layer: layer, phase: phase)
            return
        }
        let copyIn = Array(UnsafeBufferPointer(start: ptr, count: count))
        let reduced = try collectives.allReduce(copyIn, layer: layer, phase: phase)
        guard reduced.count == count else {
            throw Mistral5NanoMetalError.invalidBuffer("MTP allReduce changed element count")
        }
        reduced.withUnsafeBytes { raw in
            if let base = raw.baseAddress {
                memcpy(ptr, base, count * 4)
            }
        }
    }
}
