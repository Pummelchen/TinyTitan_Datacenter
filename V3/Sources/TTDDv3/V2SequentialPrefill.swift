import Darwin
import Foundation

/// Deterministic, caller-driven execution plan for `V2-M5.1` sequential prefill.
/// No GPU/ANE allocation or hardware timing claim is made here. The engine supplies
/// prefix state, block execution, decode steps, keepalive/cancellation, and buffers.
public enum V2SequentialPrefill {
    public static let maximumTokenChunk = 512
    public static let maximumActiveSessions = 16
    public static let decodeYieldCost = 4
    public static let radixPageTokens = 64

    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidActiveSessions(Int)
        case invalidTokenRange(total: Int, cachedPrefix: Int)
        case invalidPrefixAlignment(Int)
        case invalidChunkSize(Int)
        case emptyBlockTopology
        case invalidBlockTopology(String)
        case invalidPrefixRestore(String)
        case invalidPrefixSessions(source: Int, target: Int)
        case missingStatePool
        case cancelled

        public var description: String {
            switch self {
            case .invalidActiveSessions(let value):
                return "active decode sessions must be 0...16, got \(value)"
            case .invalidTokenRange(let total, let cachedPrefix):
                return "invalid cached prefix \(cachedPrefix) for \(total) tokens"
            case .invalidPrefixAlignment(let value):
                return "cached prefix \(value) is not aligned to \(V2SequentialPrefill.radixPageTokens)-token pages"
            case .invalidChunkSize(let value):
                return "prefill chunk size must be 1...512, got \(value)"
            case .emptyBlockTopology:
                return "sequential prefill requires a non-empty block topology"
            case .invalidBlockTopology(let message):
                return "invalid block topology: \(message)"
            case .invalidPrefixRestore(let message):
                return "invalid token-prefix restore: \(message)"
            case .invalidPrefixSessions(let source, let target):
                return "prefix restore requires distinct valid sessions, got \(source)->\(target)"
            case .missingStatePool:
                return "token-prefix restore requires a V2RadixCoWStatePool hook"
            case .cancelled:
                return "sequential prefill cancelled at a micro-slice boundary"
            }
        }
    }

    public struct MicroSlice: Equatable, Sendable {
        public let blocks: [V2MacroBlockExecutor.BlockKindDescriptor]
        public let cost: Int
        /// A boundary is a potential decode yield, not a frozen yield decision.
        public let boundaryAfter: Bool
        public let isFinalOverall: Bool

        public init(
            blocks: [V2MacroBlockExecutor.BlockKindDescriptor],
            cost: Int,
            boundaryAfter: Bool,
            isFinalOverall: Bool = false
        ) {
            self.blocks = blocks
            self.cost = cost
            self.boundaryAfter = boundaryAfter
            self.isFinalOverall = isFinalOverall
        }

        public var firstBlockIndex: Int { blocks[0].blockIndex }
        public var lastBlockIndex: Int { blocks[blocks.count - 1].blockIndex }
        public var moeBlockCount: Int { blocks.filter { $0.ffn == .moe }.count }

        /// Query current activity at execution time. A session arriving after an
        /// idle plan starts therefore takes effect at the next boundary.
        public func shouldYield(activeSessions: Int) -> Bool {
            activeSessions > 0 && boundaryAfter && !isFinalOverall
        }
    }

    /// Describes a real state-pool capture/restore to perform before uncached
    /// chunks. `expectedPrefixTokens` may differ only to exercise mismatch handling.
    public struct PrefixRestore: Equatable, Sendable {
        public let sourceSession: Int
        public let targetSession: Int
        public let tokenCount: Int
        public let prefixTokens: [Int]?
        public let expectedPrefixTokens: [Int]?

        public init(
            sourceSession: Int,
            targetSession: Int,
            tokenCount: Int,
            prefixTokens: [Int]? = nil,
            expectedPrefixTokens: [Int]? = nil
        ) {
            self.sourceSession = sourceSession
            self.targetSession = targetSession
            self.tokenCount = tokenCount
            self.prefixTokens = prefixTokens
            self.expectedPrefixTokens = expectedPrefixTokens
        }
    }

    public struct ChunkPlan: Equatable, Sendable {
        public let tokenRange: Range<Int>
        public let microSlices: [MicroSlice]
    }

    public struct Plan: Equatable, Sendable {
        public let cachedPrefixTokens: Int
        /// Initial hint only; `Hooks.activeDecodeSessions` is authoritative.
        public let activeDecodeSessions: Int
        public let prefixRestore: PrefixRestore?
        public let chunks: [ChunkPlan]

        public var uncachedTokens: Int {
            chunks.reduce(0) { $0 + $1.tokenRange.count }
        }
        public var microSliceCount: Int {
            chunks.reduce(0) { $0 + $1.microSlices.count }
        }
    }

    /// Builds <=512-token chunks and dynamic micro-slices. Cost is `2` for MoE and
    /// `1` otherwise; a boundary occurs at cost >=4 and between token chunks.
    public static func makePlan(
        blocks: [V2MacroBlockExecutor.BlockKindDescriptor],
        activeDecodeSessions: Int,
        totalTokens: Int,
        cachedPrefixTokens: Int = 0,
        chunkSize: Int = maximumTokenChunk,
        prefixRestore: PrefixRestore? = nil
    ) throws -> Plan {
        guard (0...maximumActiveSessions).contains(activeDecodeSessions) else {
            throw Error.invalidActiveSessions(activeDecodeSessions)
        }
        guard totalTokens >= 0, (0...totalTokens).contains(cachedPrefixTokens) else {
            throw Error.invalidTokenRange(total: totalTokens, cachedPrefix: cachedPrefixTokens)
        }
        guard cachedPrefixTokens % radixPageTokens == 0 else {
            throw Error.invalidPrefixAlignment(cachedPrefixTokens)
        }
        guard (1...maximumTokenChunk).contains(chunkSize) else {
            throw Error.invalidChunkSize(chunkSize)
        }
        if let restore = prefixRestore {
            guard (0..<maximumActiveSessions).contains(restore.sourceSession),
                  (0..<maximumActiveSessions).contains(restore.targetSession),
                  restore.sourceSession != restore.targetSession else {
                throw Error.invalidPrefixSessions(
                    source: restore.sourceSession, target: restore.targetSession)
            }
            guard restore.tokenCount == cachedPrefixTokens else {
                throw Error.invalidPrefixRestore(
                    "checkpoint tokenCount \(restore.tokenCount) does not match cached prefix \(cachedPrefixTokens)")
            }
            if let tokens = restore.prefixTokens, tokens.count != restore.tokenCount {
                throw Error.invalidPrefixRestore("prefixTokens.count does not match tokenCount")
            }
            if let expected = restore.expectedPrefixTokens, expected.count != restore.tokenCount {
                throw Error.invalidPrefixRestore("expectedPrefixTokens.count does not match tokenCount")
            }
        }
        guard !blocks.isEmpty else { throw Error.emptyBlockTopology }

        var seenBlocks = Set<Int>()
        var expectedMoEOrdinal = 0
        for block in blocks {
            guard block.blockIndex >= 0, seenBlocks.insert(block.blockIndex).inserted else {
                throw Error.invalidBlockTopology("duplicate or negative block index \(block.blockIndex)")
            }
            if block.ffn == .moe {
                guard block.moeOrdinal == expectedMoEOrdinal else {
                    throw Error.invalidBlockTopology(
                        "MoE ordinal \(block.moeOrdinal) at block \(block.blockIndex), expected \(expectedMoEOrdinal)")
                }
                expectedMoEOrdinal += 1
            } else if block.moeOrdinal != -1 {
                throw Error.invalidBlockTopology("non-MoE block \(block.blockIndex) has ordinal \(block.moeOrdinal)")
            }
        }

        var tokenRanges: [Range<Int>] = []
        if cachedPrefixTokens < totalTokens {
            var start = cachedPrefixTokens
            while start < totalTokens {
                let end = min(start + chunkSize, totalTokens)
                tokenRanges.append(start..<end)
                start = end
            }
        }

        var baseSlices: [MicroSlice] = []
        var current: [V2MacroBlockExecutor.BlockKindDescriptor] = []
        var cost = 0
        for block in blocks {
            current.append(block)
            cost += block.ffn == .moe ? 2 : 1
            if cost >= decodeYieldCost {
                baseSlices.append(MicroSlice(blocks: current, cost: cost, boundaryAfter: true))
                current = []
                cost = 0
            }
        }
        if !current.isEmpty {
            baseSlices.append(MicroSlice(blocks: current, cost: cost, boundaryAfter: false))
        }

        let chunks = tokenRanges.enumerated().map { chunkIndex, tokenRange in
            let slices = baseSlices.enumerated().map { sliceIndex, base in
                let isFinalOverall = chunkIndex == tokenRanges.count - 1
                    && sliceIndex == baseSlices.count - 1
                let isChunkEnd = sliceIndex == baseSlices.count - 1
                return MicroSlice(
                    blocks: base.blocks,
                    cost: base.cost,
                    boundaryAfter: base.boundaryAfter || isChunkEnd,
                    isFinalOverall: isFinalOverall
                )
            }
            return ChunkPlan(tokenRange: tokenRange, microSlices: slices)
        }
        return Plan(
            cachedPrefixTokens: cachedPrefixTokens,
            activeDecodeSessions: activeDecodeSessions,
            prefixRestore: prefixRestore,
            chunks: chunks
        )
    }

    public struct Hooks {
        public let executeSlice: (MicroSlice) throws -> Void
        public let runDecodeStep: () throws -> Void
        /// Called before every prefill slice and decode step. The caller implements
        /// the 5-second SSE keepalive policy here; cancellation is checked separately.
        public let onBoundary: () throws -> Void
        public let isCancelled: () -> Bool
        /// Queried at every potential yield, never frozen at plan construction.
        public let activeDecodeSessions: () -> Int
        /// Required only when `Plan.prefixRestore` is present.
        public let statePool: V2RadixCoWStatePool?

        public init(
            executeSlice: @escaping (MicroSlice) throws -> Void,
            runDecodeStep: @escaping () throws -> Void,
            onBoundary: @escaping () throws -> Void,
            isCancelled: @escaping () -> Bool,
            activeDecodeSessions: @escaping () -> Int,
            statePool: V2RadixCoWStatePool? = nil
        ) {
            self.executeSlice = executeSlice
            self.runDecodeStep = runDecodeStep
            self.onBoundary = onBoundary
            self.isCancelled = isCancelled
            self.activeDecodeSessions = activeDecodeSessions
            self.statePool = statePool
        }
    }

    public struct ExecutionStats: Equatable, Sendable {
        public let uncachedTokens: Int
        public let microSlices: Int
        public let decodeSteps: Int
        public let boundaries: Int
        public let wallMicroseconds: Double
        public let decodeMicroseconds: Double
        public let prefixRestored: Bool
    }

    /// Executes a plan synchronously. No timing threshold is asserted here; the
    /// hardware gates remain separate opt-in qualifications.
    @discardableResult
    public static func execute(plan: Plan, hooks: Hooks) throws -> ExecutionStats {
        func checkCancelled() throws {
            if hooks.isCancelled() { throw Error.cancelled }
        }
        func currentActiveSessions() throws -> Int {
            let count = hooks.activeDecodeSessions()
            guard (0...maximumActiveSessions).contains(count) else {
                throw Error.invalidActiveSessions(count)
            }
            return count
        }

        let wallStart = mach_continuous_time()
        var decodeMicroseconds = 0.0
        var microSlices = 0
        var decodeSteps = 0
        var boundaries = 0
        var prefixRestored = false

        if let restore = plan.prefixRestore {
            guard let pool = hooks.statePool else { throw Error.missingStatePool }
            try checkCancelled()
            try hooks.onBoundary()
            try checkCancelled()
            boundaries += 1

            let checkpoint = try pool.captureTokenPrefixCheckpoint(
                sessionID: restore.sourceSession,
                tokenCount: restore.tokenCount,
                prefixTokens: restore.prefixTokens
            )
            do {
                try checkCancelled()
                try hooks.onBoundary()
                try checkCancelled()
                boundaries += 1
                try pool.restoreTokenPrefixCheckpoint(
                    into: restore.targetSession,
                    checkpoint: checkpoint,
                    expectedPrefixTokens: restore.expectedPrefixTokens ?? restore.prefixTokens
                )
                try pool.releaseTokenPrefixCheckpoint(checkpoint)
                prefixRestored = true
            } catch {
                try? pool.releaseTokenPrefixCheckpoint(checkpoint)
                throw error
            }
            try checkCancelled()
            try hooks.onBoundary()
            try checkCancelled()
            boundaries += 1
        }

        for chunk in plan.chunks {
            for slice in chunk.microSlices {
                try checkCancelled()
                try hooks.onBoundary()
                try checkCancelled()
                boundaries += 1

                try hooks.executeSlice(slice)
                microSlices += 1

                let active = try currentActiveSessions()
                if slice.shouldYield(activeSessions: active) {
                    let decodeStart = mach_continuous_time()
                    try checkCancelled()
                    try hooks.onBoundary()
                    try checkCancelled()
                    boundaries += 1
                    try hooks.runDecodeStep()
                    decodeSteps += 1
                    decodeMicroseconds += Self.microseconds(from: decodeStart, to: mach_continuous_time())
                }
            }
        }

        return ExecutionStats(
            uncachedTokens: plan.uncachedTokens,
            microSlices: microSlices,
            decodeSteps: decodeSteps,
            boundaries: boundaries,
            wallMicroseconds: Self.microseconds(from: wallStart, to: mach_continuous_time()),
            decodeMicroseconds: decodeMicroseconds,
            prefixRestored: prefixRestored
        )
    }

    private static func microseconds(from start: UInt64, to end: UInt64) -> Double {
        var info = mach_timebase_info()
        guard mach_timebase_info(&info) == KERN_SUCCESS, info.denom != 0 else { return 0 }
        let ticks = end >= start ? end - start : 0
        return Double(ticks) * Double(info.numer) / Double(info.denom) / 1_000.0
    }
}

/// Contiguous `experts_tail_v2.bin` sweep batches. Cold-miss planning never stages
/// resident experts and never reuses a caller's warm Dynamic-Tier-1 entries.
public enum V2SequentialExpertSweep {
    public static let defaultBufferBytes = 64 * 1024 * 1024
    public static let defaultRingBytes = 128 * 1024 * 1024
    public static let maximumBatchExperts = 128
    public static let defaultBufferStrideSlices = defaultBufferBytes / V2Constants.hobbitSliceBytes // 120
    public static let defaultBatchExperts = defaultBufferStrideSlices

    public enum Error: Swift.Error, Equatable, Sendable, CustomStringConvertible {
        case invalidMoEOrdinal(Int)
        case invalidExpertRange(first: Int, count: Int)
        case invalidExpertID(Int)
        case invalidBatchSize(Int)
        case invalidBufferStride(batch: Int, stride: Int)
        case invalidTier1Capacity(Int)
        case insufficientTier1Slots(required: Int, available: Int)
        case nonContiguousTier1Slots

        public var description: String {
            switch self {
            case .invalidMoEOrdinal(let value): return "invalid MoE ordinal \(value)"
            case .invalidExpertRange(let first, let count):
                return "invalid expert range first=\(first) count=\(count)"
            case .invalidExpertID(let value): return "invalid expert ID \(value)"
            case .invalidBatchSize(let value):
                return "sweep batch must be 1...128 experts, got \(value)"
            case .invalidBufferStride(let batch, let stride):
                return "buffer stride \(stride) cannot hold batch \(batch)"
            case .invalidTier1Capacity(let value): return "invalid Tier-1 capacity \(value)"
            case .insufficientTier1Slots(let required, let available):
                return "cold sweep needs \(required) reserved Tier-1 slots, only \(available) available"
            case .nonContiguousTier1Slots:
                return "reserved Tier-1 slots must be unique and contiguous"
            }
        }
    }

    public struct Batch: Equatable, Sendable {
        public let blockIndex: Int
        public let moeOrdinal: Int
        public let batchIndex: Int
        public let firstExpert: Int
        public let expertCount: Int
        public let fileOffset: UInt64
        public let byteCount: Int
        public let sweepBufferIndex: Int
        public let sweepBufferOffset: UInt64
        public let tier1StartSlot: Int
        public let tier1Epoch: Int
        public let requiresTier1Sync: Bool
        public let requiresSweepBufferSync: Bool

        public var sweepBufferEndOffset: UInt64 {
            sweepBufferOffset + UInt64(byteCount)
        }

        public func fitsRing(bufferStrideSlices: Int) -> Bool {
            guard bufferStrideSlices > 0 else { return false }
            return sweepBufferEndOffset <= UInt64(2 * bufferStrideSlices * V2Constants.hobbitSliceBytes)
        }
    }

    /// Layout-only preview of a complete layer. It is **not** an executable cache
    /// plan: its cyclic Tier-1 slots demonstrate byte/reuse arithmetic only.
    public static func makeLayerLayoutPreview(
        blockIndex: Int,
        moeOrdinal: Int,
        batchExperts: Int = defaultBatchExperts,
        bufferStrideSlices: Int = defaultBufferStrideSlices,
        tier1Capacity: Int = V2Constants.dynamicTier1HobbitSlots
    ) throws -> [Batch] {
        try validateCommon(blockIndex: blockIndex, moeOrdinal: moeOrdinal,
                           batchExperts: batchExperts, bufferStrideSlices: bufferStrideSlices,
                           tier1Capacity: tier1Capacity)
        let batchesPerTier1Epoch = tier1Capacity / batchExperts
        var batches: [Batch] = []
        var batchIndex = 0
        for firstExpert in stride(from: 0, to: V2Constants.routedExpertsPerBlock, by: batchExperts) {
            let count = min(batchExperts, V2Constants.routedExpertsPerBlock - firstExpert)
            let tier1Start = (batchIndex % batchesPerTier1Epoch) * batchExperts
            batches.append(makeBatch(
                blockIndex: blockIndex, moeOrdinal: moeOrdinal, batchIndex: batchIndex,
                firstExpert: firstExpert, count: count, bufferStrideSlices: bufferStrideSlices,
                tier1StartSlot: tier1Start, tier1Epoch: batchIndex / batchesPerTier1Epoch,
                requiresTier1Sync: batchIndex > 0 && batchIndex % batchesPerTier1Epoch == 0
            ))
            batchIndex += 1
        }
        return batches
    }

    /// Plans only cache-miss experts. `requiredExpertIDs` is the router's miss set;
    /// `residentExpertIDs` is removed defensively. Contiguous runs are coalesced,
    /// while gaps remain explicit file offsets. Every batch receives unique slots
    /// from a caller-reserved contiguous Tier-1 window; no warm entry is evicted.
    public static func makeColdSweepPlan(
        blockIndex: Int,
        moeOrdinal: Int,
        requiredExpertIDs: Set<Int>,
        residentExpertIDs: Set<Int> = [],
        batchExperts: Int = defaultBatchExperts,
        bufferStrideSlices: Int = defaultBufferStrideSlices,
        tier1Slots: [Int]
    ) throws -> [Batch] {
        try validateCommon(
            blockIndex: blockIndex, moeOrdinal: moeOrdinal, batchExperts: batchExperts,
            bufferStrideSlices: bufferStrideSlices,
            tier1Capacity: V2Constants.dynamicTier1HobbitSlots
        )
        for id in requiredExpertIDs.union(residentExpertIDs)
        where !(0..<V2Constants.routedExpertsPerBlock).contains(id) {
            throw Error.invalidExpertID(id)
        }
        let slotsAreContiguous = !tier1Slots.isEmpty && tier1Slots.enumerated().allSatisfy {
            $0.element == tier1Slots[0] + $0.offset
        }
        let slotsAreInRange = tier1Slots.allSatisfy {
            (0..<V2Constants.dynamicTier1HobbitSlots).contains($0)
        }
        guard !tier1Slots.isEmpty,
              Set(tier1Slots).count == tier1Slots.count,
              slotsAreInRange,
              slotsAreContiguous
        else {
            throw Error.nonContiguousTier1Slots
        }

        let cold = requiredExpertIDs.subtracting(residentExpertIDs).sorted()
        guard cold.count <= tier1Slots.count else {
            throw Error.insufficientTier1Slots(required: cold.count, available: tier1Slots.count)
        }
        var runs: [(first: Int, count: Int)] = []
        var index = 0
        while index < cold.count {
            let first = cold[index]
            var end = index + 1
            while end < cold.count && cold[end] == cold[end - 1] + 1 { end += 1 }
            runs.append((first, end - index))
            index = end
        }

        var batches: [Batch] = []
        var tier1Offset = 0
        for run in runs {
            var runOffset = 0
            while runOffset < run.count {
                let count = min(batchExperts, run.count - runOffset)
                let firstExpert = run.first + runOffset
                let batchIndex = batches.count
                batches.append(makeBatch(
                    blockIndex: blockIndex,
                    moeOrdinal: moeOrdinal,
                    batchIndex: batchIndex,
                    firstExpert: firstExpert,
                    count: count,
                    bufferStrideSlices: bufferStrideSlices,
                    tier1StartSlot: tier1Slots[tier1Offset],
                    tier1Epoch: 0,
                    requiresTier1Sync: false
                ))
                tier1Offset += count
                runOffset += count
            }
        }
        return batches
    }

    private static func validateCommon(
        blockIndex: Int,
        moeOrdinal: Int,
        batchExperts: Int,
        bufferStrideSlices: Int,
        tier1Capacity: Int
    ) throws {
        guard (0..<V2Constants.moeBlockCount).contains(moeOrdinal) else {
            throw Error.invalidMoEOrdinal(moeOrdinal)
        }
        guard blockIndex >= 0 else { throw Error.invalidMoEOrdinal(blockIndex) }
        guard (1...maximumBatchExperts).contains(batchExperts) else {
            throw Error.invalidBatchSize(batchExperts)
        }
        guard bufferStrideSlices >= batchExperts else {
            throw Error.invalidBufferStride(batch: batchExperts, stride: bufferStrideSlices)
        }
        guard tier1Capacity >= batchExperts else {
            throw Error.invalidTier1Capacity(tier1Capacity)
        }
    }

    private static func makeBatch(
        blockIndex: Int,
        moeOrdinal: Int,
        batchIndex: Int,
        firstExpert: Int,
        count: Int,
        bufferStrideSlices: Int,
        tier1StartSlot: Int,
        tier1Epoch: Int,
        requiresTier1Sync: Bool
    ) -> Batch {
        let bufferIndex = batchIndex % 2
        let absoluteExpert = moeOrdinal * V2Constants.routedExpertsPerBlock + firstExpert
        return Batch(
            blockIndex: blockIndex,
            moeOrdinal: moeOrdinal,
            batchIndex: batchIndex,
            firstExpert: firstExpert,
            expertCount: count,
            fileOffset: UInt64(absoluteExpert) * UInt64(V2Constants.hobbitSliceBytes),
            byteCount: count * V2Constants.hobbitSliceBytes,
            sweepBufferIndex: bufferIndex,
            sweepBufferOffset: UInt64(bufferIndex * bufferStrideSlices)
                * UInt64(V2Constants.hobbitSliceBytes),
            tier1StartSlot: tier1StartSlot,
            tier1Epoch: tier1Epoch,
            requiresTier1Sync: requiresTier1Sync,
            requiresSweepBufferSync: batchIndex >= 2
        )
    }

    public static func ringPaddingBytes(bufferStrideSlices: Int = defaultBufferStrideSlices) -> Int {
        defaultRingBytes - 2 * bufferStrideSlices * V2Constants.hobbitSliceBytes
    }
}
