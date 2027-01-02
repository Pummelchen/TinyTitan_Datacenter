import Darwin
import Foundation

/// Two-tier scan-resistant `S3-FIFO` expert cache (`V2-M1.2`, exact all-MXFP4 default):
/// - **Tier-1 `IOGPU` (profile-dependent, `ArenaProfile.adaptiveTier1HobbitSlots`):**
///   - Exact all-MXFP4 default: `3,067` adaptive `816 KiB` slots (`2,726` base + `341`
///     MTP-borrowed) with `0` fixed seeds/layer; the `512` Variant-D MTP `544 KiB`
///     slots sit outside the cache.
///   - Legacy HOBBIT profiles: `2,688` pinned hot slots (`1,472` `MXFP4` `816 KiB`
///     + `1,216` `HOBBIT-2D32` `544 KiB`) plus `370` (`611` shifted) dynamic slots.
///   - All dynamic slots are protected against in-flight GPU overwrite via
///     `pinnedStepEpoch >= activeGPUEpoch`.
/// - **Tier-2 Unwired POSIX (profile-dependent, `tier2PosixExpertSlots`):**
///   - Exact default: `800` `816 KiB` slots (`160` `Small` / `640` `Main`).
///   - Legacy HOBBIT baseline: `1,200` `544 KiB` slots (`240` `Small` / `960` `Main`).
///   - `Ghost` ring (`14,336` metadata-only entries = `512/layer`, `0` payload bytes),
///     2-bit `freq` (`0..3`).
public final class V2S3FIFOExpertCache: @unchecked Sendable {
    public enum ExpertFormat: UInt8, Equatable, Sendable {
        case mxfp4 = 0
        case hobbit2D32 = 1
    }

    public struct ResolvedSlot: Equatable, Sendable {
        public let tier1ArenaOffset: Int
        public let format: ExpertFormat
        public let tier1DynamicIndex: Int // -1 if permanently pinned
        public let source: HitSource
    }

    public enum HitSource: Equatable, Sendable {
        case tier1Pinned
        case tier1Dynamic
        case tier2PosixPromoted
        case nvmeInserted
    }

    /// Side-effect-free residence query used by `V2LookaheadStreamer` filtering.
    /// Never promotes Tier-2 or increments hit/miss telemetry.
    /// Head-indexed FIFO ring with tombstone compaction (`V3-IDEA-42`): avoids
    /// O(n) array shifts on every `removeFirst()` while preserving exact
    /// insertion/iteration order for the T2 Small/Main S3-FIFO queues.
    private struct SlotQueue {
        private var storage: [Int] = []
        private var head: Int = 0

        var count: Int { storage.count - head }
        var isEmpty: Bool { head >= storage.count }

        mutating func reserveCapacity(_ n: Int) { storage.reserveCapacity(n) }
        mutating func append(_ value: Int) {
            if head > 64 && head * 2 >= storage.count {
                storage.removeFirst(head)
                head = 0
            }
            storage.append(value)
        }
        mutating func removeFirst() -> Int {
            precondition(head < storage.count, "SlotQueue.removeFirst on empty queue")
            let value = storage[head]
            head += 1
            if head > 64 && head * 2 >= storage.count {
                storage.removeFirst(head)
                head = 0
            }
            return value
        }
        mutating func remove(at liveIndex: Int) {
            precondition(liveIndex >= 0 && head + liveIndex < storage.count)
            storage.remove(at: head + liveIndex)
        }
        func firstIndex(of value: Int) -> Int? {
            guard head < storage.count else { return nil }
            guard let idx = storage[head...].firstIndex(of: value) else { return nil }
            return idx - head
        }
        func contains(_ value: Int) -> Bool { firstIndex(of: value) != nil }
        func liveSlots() -> [Int] {
            head < storage.count ? Array(storage[head...]) : []
        }
    }

    public enum ExpertResidence: Equatable, Sendable {
        case tier1
        case tier2Posix
        case cold
    }

    public enum CacheError: Error, CustomStringConvertible, Sendable {
        case invalidBlockOrExpert(block: Int, expert: Int)
        case allDynamicTier1SlotsPinned(epoch: UInt64, activeGPUEpoch: UInt64)
        case allTier2SlotsPinned(epoch: UInt64)
        case cacheInvariant(String)

        public var description: String {
            switch self {
            case .invalidBlockOrExpert(let b, let e):
                return "invalid MoE block \(b) or expert \(e)"
            case .allDynamicTier1SlotsPinned(let ep, let gpu):
                return "all Dynamic Tier-1 slots are pinned at epoch \(ep) (activeGPUEpoch=\(gpu))"
            case .allTier2SlotsPinned(let ep):
                return "all Tier-2 S3-FIFO slots are pinned at epoch \(ep)"
            case .cacheInvariant(let message):
                return "S3-FIFO cache invariant failed: \(message)"
            }
        }
    }

    public static let dynamicTier1Capacity: Int = V2Constants.dynamicTier1HobbitSlots // legacy HOBBIT baseline 370
    public static let tier2Capacity: Int = V2Constants.tier2PosixExpertSlots          // legacy HOBBIT baseline 1,200
    private static let newColdT1Freq: UInt8 = UInt8(min(3, max(0, Int(
        ProcessInfo.processInfo.environment["TTDD_V3_T1_NEW_FREQ"] ?? ""
    ) ?? 0)))
    private static let deferT2OnColdMiss = ProcessInfo.processInfo.environment["TTDD_V3_DEFER_T2_ON_COLD"] != "0"
    private static let directT1DMAEnabled = ProcessInfo.processInfo.environment["TTDD_V3_DIRECT_T1_DMA"] != "0"
    private static let t2ExclusiveEnabled = ProcessInfo.processInfo.environment["TTDD_V3_T2_EXCLUSIVE"] != "0"
    private static let t1VictimIntoMainEnabled = ProcessInfo.processInfo.environment["TTDD_V3_T1_VICTIM_MAIN"] == "1"
    private static let t1HotVictimToMainEnabled = ProcessInfo.processInfo.environment["TTDD_V3_T1_HOT_TO_MAIN"] != "0"
    private static let t1DemoteToT2Enabled = ProcessInfo.processInfo.environment["TTDD_V3_T1_DEMOTE"] != "0"
    private static let t1DemoteOnlyWarm = ProcessInfo.processInfo.environment["TTDD_V3_T1_DEMOTE_WARM_ONLY"] == "1"
    private static let prefillSkipDemoteEnabled =
        ProcessInfo.processInfo.environment["TTDD_V3_PREFILL_SKIP_DEMOTE"] != "0"
    private static let prefetchProtectWarm = ProcessInfo.processInfo.environment["TTDD_V3_PREFETCH_PROTECT_WARM"] == "1"

    /// Reservation for direct NVMe DMA into the Dynamic Tier-1 slot (zero extra
    /// host memcpy into T1); caller must either complete the DMA or cancel it.
    public struct ColdMissReservation: @unchecked Sendable {
        public let blockIdx: Int
        public let expertID: Int
        public let resolved: ResolvedSlot
        public let destination: UnsafeMutableRawPointer?
        public let needsDMA: Bool
    }

    public var supportsDirectColdDMA: Bool {
        dynamicTier1Base != nil && posixTier2Base != nil
            && Self.deferT2OnColdMiss && Self.directT1DMAEnabled
    }

    public var supportsDirectPrefetchT1: Bool {
        dynamicTier1Base != nil
    }

    public struct PrefetchT1Reservation: @unchecked Sendable {
        public let blockIdx: Int
        public let expertID: Int
        public let key: Int
        public let slot: Int
        public let destination: UnsafeMutableRawPointer
    }
    public static let smallCapacity: Int = 240                                        // 20% of 1,200 (baseline)
    public static let mainCapacity: Int = 960                                         // 80% of 1,200 (baseline)
    public static let ghostCapacity: Int = V2Constants.totalTargetExperts             // 14,336

    public let dynamicTier1SlotCapacity: Int
    public let baseDynamicTier1SlotCapacity: Int
    private var activeDynamicTier1SlotCapacity: Int
    private var borrowedRegionDirty: Bool = false
    public let tier2SlotCapacity: Int
    public let smallQueueCapacity: Int
    public let mainQueueCapacity: Int
    public let targetFormat: ExpertFormat

    // Packed key = moeOrdinal * 512 + expertID in 0..<14,336 (-1 == empty)
    private let moeOrdinalByBlock: [Int] // indexed by blockIndex 0..<40 -> 0..<28 or -1
    private let moeBlockByOrdinal: [Int] // indexed by moeOrdinal 0..<28 -> blockIndex or -1
    private let pinnedArenaOffset: [Int] // count == 14,336 (-1 if not pinned)
    private let pinnedFormat: [ExpertFormat] // count == 14,336

    // Dynamic Tier-1 (`370` baseline / `611` `.shifted4160` slots)
    private var t1Key: [Int32]
    private var t1Freq: [UInt8]
    private var t1PinnedEpoch: [UInt64]
    private var t1Warm: [Bool]
    private var t1Inflight: [Bool]
    private var t1Prefetched: [Bool]
    private var keyToT1Slot: [Int16] // count == 14,336 (-1 if not in dynamic T1)
    private var keyToInflightT1Slot: [Int16] // in-flight direct-prefetch reservations
    private var t1ClockHand: Int = 0
    private let inflightCondition = NSCondition()

    // Tier-2 POSIX S3-FIFO (`1,200` baseline / `959` `.shifted4160` physical 544 KiB slots)
    private var t2Key: [Int32]
    private var t2Freq: [UInt8]
    private var t2PinnedEpoch: [UInt64]
    private var t2FromPrefetch: [Bool]
    private var keyToT2Slot: [Int16] // count == 14,336 (-1 if not in T2)

    // Small (240 max) and Main (960 max) queues hold physical T2 slot indices (0..<1200)
    private var freeT2Slots: [Int]
    private var smallQueue = SlotQueue()
    private var mainQueue = SlotQueue()

    // One independent 512-entry ghost FIFO per MoE layer (28 * 512 metadata keys).
    // Arrays contain only live entries, oldest first; the bitmap is a fast membership index.
    private var ghostRings: [[Int32]]
    private var inGhostBitmap: [UInt64] // 14,336 / 64 = 224 words

    // Optional backing memory pointers (nil allowed for fast metadata-only simulation tests)
    private let dynamicTier1Base: UnsafeMutableRawPointer?
    private let posixTier2Base: UnsafeMutableRawPointer?
    // Keep the sealed arena alive for at least as long as any raw slot pointer.
    private let retainedArena: V2MemoryArena?

    private var lock = os_unfair_lock_s()

    // Telemetry counters
    public private(set) var tier1PinnedHits: UInt64 = 0
    public private(set) var tier1DynamicHits: UInt64 = 0
    public private(set) var tier2PosixHits: UInt64 = 0
    public private(set) var nvmeMisses: UInt64 = 0
    public private(set) var lookupCount: UInt64 = 0
    public private(set) var prefetchInserts: UInt64 = 0
    public private(set) var prefetchT2Hits: UInt64 = 0
    public private(set) var prefetchT2Evictions: UInt64 = 0
    public private(set) var prefetchT1Inserts: UInt64 = 0
    public private(set) var prefetchT1Hits: UInt64 = 0
    public private(set) var prefetchT1Discards: UInt64 = 0

    public convenience init(
        moeBlockIndices: [Int],
        hotExpertSlots: [V2NodeManifest.HotExpertSlotEntry],
        arena: V2MemoryArena? = nil,
        profile: V2MemoryArena.ArenaProfile? = nil
    ) {
        self.init(
            moeBlockIndices: moeBlockIndices,
            hotExpertSlots: hotExpertSlots,
            arena: arena,
            profile: profile,
            testingDynamicTier1Base: nil,
            testingPosixTier2Base: nil,
            testingDynamicTier1Capacity: nil,
            testingTier2Capacity: nil
        )
    }

    /// Test-only small-capacity/pointer initializer used by the forced prefetch race unit test.
    init(
        moeBlockIndices: [Int],
        hotExpertSlots: [V2NodeManifest.HotExpertSlotEntry],
        arena: V2MemoryArena?,
        profile: V2MemoryArena.ArenaProfile?,
        testingDynamicTier1Base: UnsafeMutableRawPointer?,
        testingPosixTier2Base: UnsafeMutableRawPointer?,
        testingDynamicTier1Capacity: Int?,
        testingTier2Capacity: Int?
    ) {
        let effectiveProfile = arena?.profile ?? profile ?? .baseline4032
        let dynCap = testingDynamicTier1Capacity ?? effectiveProfile.adaptiveTier1HobbitSlots
        let baseCap = testingDynamicTier1Capacity ?? effectiveProfile.baseAdaptiveTier1HobbitSlots
        let t2Cap = testingTier2Capacity ?? effectiveProfile.tier2PosixExpertSlots
        let sCap = max(1, t2Cap / 5) // exact 20% Small FIFO (`240` at `1,200`, `191` at `959`)
        let mCap = t2Cap - sCap      // exact 80% Main FIFO  (`960` at `1,200`, `768` at `959`)
        self.dynamicTier1SlotCapacity = dynCap
        self.baseDynamicTier1SlotCapacity = baseCap
        self.activeDynamicTier1SlotCapacity = dynCap
        self.tier2SlotCapacity = t2Cap
        self.smallQueueCapacity = sCap
        self.mainQueueCapacity = mCap
        let resolvedTargetFormat: ExpertFormat = V3ExactMXFP4Runtime.enabled ? .mxfp4 : .hobbit2D32
        self.targetFormat = resolvedTargetFormat

        var ordMap = [Int](repeating: -1, count: 64)
        var reverseMap = [Int](repeating: -1, count: moeBlockIndices.count)
        var seenBlocks: Set<Int> = []
        for (ord, b) in moeBlockIndices.enumerated() {
            precondition(b >= 0 && b < ordMap.count && seenBlocks.insert(b).inserted,
                         "moeBlockIndices must contain unique valid block IDs")
            ordMap[b] = ord
            reverseMap[ord] = b
        }
        self.moeOrdinalByBlock = ordMap
        self.moeBlockByOrdinal = reverseMap

        var pOff = [Int](repeating: -1, count: V2Constants.totalTargetExperts)
        var pFmt = [ExpertFormat](repeating: resolvedTargetFormat, count: V2Constants.totalTargetExperts)
        var seenPinnedKeys: Set<Int> = []
        for entry in hotExpertSlots {
            precondition((0..<moeBlockIndices.count).contains(entry.moeOrdinal),
                         "pinned hot slot has invalid MoE ordinal")
            precondition(entry.blockIndex == moeBlockIndices[entry.moeOrdinal],
                         "pinned hot slot blockIndex does not match moeBlockIndices")
            precondition(Int(entry.expertID) < V2Constants.routedExpertsPerBlock,
                         "pinned hot slot has invalid expertID")
            let key = entry.moeOrdinal * V2Constants.routedExpertsPerBlock + Int(entry.expertID)
            precondition(seenPinnedKeys.insert(key).inserted, "duplicate pinned hot slot key")
            precondition(entry.arenaOffset <= UInt64(Int.max),
                         "pinned hot slot arenaOffset does not fit Int")
            let arenaOffset = Int(entry.arenaOffset)
            if entry.isMXFP4 && !V2MemoryArena.v3AllHobbit {
                pOff[key] = arenaOffset
                pFmt[key] = .mxfp4
            }
            // V3: warm HOBBIT hot entries are loaded by the arena into the
            // coalesced adaptive T1 region and indexed below as dynamic slots.
        }
        self.pinnedArenaOffset = pOff
        self.pinnedFormat = pFmt

        self.t1Key = [Int32](repeating: -1, count: dynCap)
        self.t1Freq = [UInt8](repeating: 0, count: dynCap)
        self.t1PinnedEpoch = [UInt64](repeating: 0, count: dynCap)
        self.t1Warm = [Bool](repeating: false, count: dynCap)
        self.t1Inflight = [Bool](repeating: false, count: dynCap)
        self.t1Prefetched = [Bool](repeating: false, count: dynCap)
        self.keyToT1Slot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)
        self.keyToInflightT1Slot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)
        // Seed the adaptive T1 pool with the 1,216 preloaded warm HOBBIT slices
        // (they were physically loaded into `adaptiveTier1Offset` by the arena).
        var seeded = 0
        let seedEntries = V2MemoryArena.v3AllHobbit
            ? V2MemoryArena.allHobbitSeedEntries(from: hotExpertSlots)
            : hotExpertSlots
        for entry in seedEntries {
            if !V2MemoryArena.v3AllHobbit && entry.isMXFP4 { continue }
            let key = entry.moeOrdinal * V2Constants.routedExpertsPerBlock + Int(entry.expertID)
            let slot: Int
            if V2MemoryArena.v3AllHobbit {
                // Arena seeded every manifest hot expert sequentially as HOBBIT.
                slot = seeded
            } else {
                let rel = Int(entry.arenaOffset) - V2MemoryArena.adaptiveTier1Offset
                precondition(rel >= 0 && rel % V2Constants.hobbitSliceBytes == 0, "invalid V3 HOBBIT hot arena offset")
                slot = rel / V2Constants.hobbitSliceBytes
            }
            precondition(slot >= 0 && slot < dynCap, "V3 HOBBIT hot slot out of adaptive T1 bounds")
            precondition(t1Key[slot] < 0, "duplicate V3 HOBBIT hot slot")
            t1Key[slot] = Int32(key)
            t1Freq[slot] = 1
            t1PinnedEpoch[slot] = 0
            keyToT1Slot[key] = Int16(slot)
            seeded += 1
        }
        let expectedSeed = V2MemoryArena.v3AllHobbit ? seedEntries.count : V2Constants.pinnedWarmHobbitSlots
        precondition(seeded == expectedSeed, "unexpected V3 warm HOBBIT seed count \(seeded) != \(expectedSeed)")
        self.t2Key = [Int32](repeating: -1, count: t2Cap)
        self.t2Freq = [UInt8](repeating: 0, count: t2Cap)
        self.t2PinnedEpoch = [UInt64](repeating: 0, count: t2Cap)
        self.t2FromPrefetch = [Bool](repeating: false, count: t2Cap)
        self.keyToT2Slot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)

        self.freeT2Slots = Array((0..<t2Cap).reversed())
        self.smallQueue.reserveCapacity(sCap + 16)
        self.mainQueue.reserveCapacity(mCap + 16)

        self.ghostRings = Array(repeating: [Int32](), count: V2Constants.moeBlockCount)
        self.inGhostBitmap = [UInt64](repeating: 0, count: V2Constants.totalTargetExperts / 64)

        if let arena {
            self.retainedArena = arena
            self.dynamicTier1Base = arena.expertArenaBuffer.contents().advanced(by: V2MemoryArena.adaptiveTier1Offset)
            self.posixTier2Base = arena.posixTier2Experts
        } else if let testingDynamicTier1Base, let testingPosixTier2Base {
            self.retainedArena = nil
            self.dynamicTier1Base = testingDynamicTier1Base
            self.posixTier2Base = testingPosixTier2Base
        } else {
            self.retainedArena = nil
            self.dynamicTier1Base = nil
            self.posixTier2Base = nil
        }
    }

    /// Snapshot of currently payload-resident experts grouped by model block index
    /// (`<= maxPerBlock`, deterministic ascending expert IDs), used by persistent
    /// prefix snapshots' `.expertWarm` metadata.
    public func residentExpertIDsByBlock(maxPerBlock: Int = 512) -> [Int: [Int]] {
        let cap = max(1, maxPerBlock)
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var out: [Int: [Int]] = [:]
        for key in 0..<V2Constants.totalTargetExperts {
            guard Int(keyToT1Slot[key]) >= 0 || Int(keyToT2Slot[key]) >= 0 else { continue }
            let ord = key / V2Constants.routedExpertsPerBlock
            guard ord >= 0, ord < moeBlockByOrdinal.count else { continue }
            let block = moeBlockByOrdinal[ord]
            guard block >= 0 else { continue }
            var list = out[block] ?? []
            if list.count >= cap { continue }
            list.append(key % V2Constants.routedExpertsPerBlock)
            out[block] = list
        }
        return out
    }

    @inline(__always)
    public func moeOrdinal(forBlock blockIdx: Int) -> Int {
        guard blockIdx >= 0 && blockIdx < moeOrdinalByBlock.count else { return -1 }
        return moeOrdinalByBlock[blockIdx]
    }

    /// Returns residence without copying, promoting, or changing counters.
    public func residence(forBlock blockIdx: Int, expertID: Int) throws -> ExpertResidence {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < 512 else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * 512 + expertID
        if pinnedArenaOffset[key] >= 0 { return .tier1 }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        if keyToT1Slot[key] >= 0 { return .tier1 }
        if keyToT2Slot[key] >= 0 { return .tier2Posix }
        return .cold
    }

    /// S3-FIFO queue membership for a key's Tier-2 slot (test/telemetry accessor).
    public enum Tier2Queue: Equatable, Sendable { case small, main }

    /// Returns which S3-FIFO queue currently holds the key's Tier-2 slot, or nil when
    /// the key is not Tier-2-resident. Does not promote or change counters.
    public func tier2Queue(forBlock blockIdx: Int, expertID: Int) -> Tier2Queue? {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else { return nil }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let slot = Int(keyToT2Slot[key])
        guard slot >= 0, slot < t2Key.count, t2Key[slot] == Int32(key) else { return nil }
        if mainQueue.contains(slot) { return .main }
        if smallQueue.contains(slot) { return .small }
        return nil
    }

    /// Looks up `(blockIdx, expertID)` at step `epoch` without blocking on NVMe:
    /// - Returns `.tier1Pinned` or `.tier1Dynamic` immediately on Tier-1 hit.
    /// - On Tier-2 POSIX hit, stages `557,056 B` (`~8 us` `memcpy`) into an unpinned Dynamic Tier-1 slot (`pinnedStepEpoch < activeGPUEpoch`) and returns `.tier2PosixPromoted`.
    /// - Returns `nil` on cold NVMe miss (caller fetches slice via `V2NVMeReader` and finishes via `insertColdMiss`).
    public func lookupOrPromote(
        blockIdx: Int,
        expertID: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> ResolvedSlot? {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < 512 else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * 512 + expertID

        // Case 1a: Permanently Pinned Tier-1 Hit (lock-free immutable table!)
        let pOff = pinnedArenaOffset[key]
        if pOff >= 0 {
            os_unfair_lock_lock(&lock)
            lookupCount &+= 1
            tier1PinnedHits &+= 1
            os_unfair_lock_unlock(&lock)
            return ResolvedSlot(
                tier1ArenaOffset: pOff,
                format: pinnedFormat[key],
                tier1DynamicIndex: -1,
                source: .tier1Pinned
            )
        }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        lookupCount &+= 1

        // Case 1b: Dynamic Tier-1 Hit
        let existingT1 = Int(keyToT1Slot[key])
        if existingT1 >= 0 {
            guard t1Key[existingT1] == Int32(key) else {
                throw CacheError.cacheInvariant("keyToT1Slot/key mismatch for key \(key)")
            }
            clearGhostBitLocked(key)
            t1Freq[existingT1] = min(3, t1Freq[existingT1] &+ 1)
            t1Warm[existingT1] = true
            if epoch > t1PinnedEpoch[existingT1] {
                t1PinnedEpoch[existingT1] = epoch
            }
            let existingT2 = Int(keyToT2Slot[key])
            if existingT2 >= 0 {
                guard t2Key[existingT2] == Int32(key) else {
                    throw CacheError.cacheInvariant("keyToT2Slot/key mismatch for key \(key)")
                }
                t2Freq[existingT2] = min(3, t2Freq[existingT2] &+ 1)
                clearGhostBitLocked(key)
            }
            if t1Prefetched[existingT1] {
                prefetchT1Hits &+= 1
                t1Prefetched[existingT1] = false
            }
            tier1DynamicHits &+= 1
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + existingT1 * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: existingT1,
                source: .tier1Dynamic
            )
        }

        // Case 2: Tier-2 POSIX Hit -> promote into Dynamic Tier-1 (`~8 us` memcpy)
        let existingT2 = Int(keyToT2Slot[key])
        if existingT2 >= 0 {
            guard t2Key[existingT2] == Int32(key) else {
                throw CacheError.cacheInvariant("keyToT2Slot/key mismatch for key \(key)")
            }
            t2Freq[existingT2] = min(3, t2Freq[existingT2] &+ 1)
            if epoch > t2PinnedEpoch[existingT2] {
                t2PinnedEpoch[existingT2] = epoch
            }
            clearGhostBitLocked(key)
            let wasPrefetch = t2FromPrefetch[existingT2]
            if wasPrefetch { prefetchT2Hits &+= 1 }
            let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
            if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: existingT2 * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
            if Self.t2ExclusiveEnabled { removeTier2SlotOnPromotionLocked(existingT2) }
            t1Key[dynSlot] = Int32(key)
            t1Freq[dynSlot] = 1
            // Promoted slices have prior-use history (they survived in Tier-2), so mark them
            // warm like every other hit path (:368/:471/:600). Leaving this false stripped
            // eviction protection (:1112) and demoted victims into the fast-eviction Small
            // queue with t2Freq = 0 instead of Main with freq 1 (:1121-1145) -> demotion-loss.
            t1Warm[dynSlot] = true
            t1PinnedEpoch[dynSlot] = epoch
            keyToT1Slot[key] = Int16(dynSlot)
            tier2PosixHits &+= 1
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: dynSlot,
                source: .tier2PosixPromoted
            )
        }

        // Case 3: Cold NVMe Miss
        nvmeMisses &+= 1
        return nil
    }

    /// Inserts a newly DMA-fetched `557,056 B` cold expert slice into Tier-2 `S3-FIFO` (`Main` if in `Ghost`, else `Small`)
    /// AND stages it into an unpinned Dynamic Tier-1 `IOGPU` slot for immediate GPU execution at `epoch`.
    public func insertColdMiss(
        blockIdx: Int,
        expertID: Int,
        sliceData: UnsafeRawPointer?,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        intoMain: Bool = false,
        initialFreq: UInt8? = nil,
        markWarm: Bool = false
    ) throws -> ResolvedSlot {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        if pinnedArenaOffset[key] >= 0 {
            return ResolvedSlot(
                tier1ArenaOffset: pinnedArenaOffset[key],
                format: pinnedFormat[key],
                tier1DynamicIndex: -1,
                source: .tier1Pinned
            )
        }
        if posixTier2Base != nil { guard sliceData != nil else {
            throw CacheError.cacheInvariant("cold insertion with a real arena requires sliceData")
        } }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        // Deduplicate against both tiers. A late prefetch must never create a second T2 queue entry.
        let curT1 = Int(keyToT1Slot[key])
        if curT1 >= 0 {
            guard t1Key[curT1] == Int32(key) else {
                throw CacheError.cacheInvariant("duplicate cold insert found a T1 key mismatch")
            }
            t1Freq[curT1] = min(3, t1Freq[curT1] &+ 1)
            t1Warm[curT1] = true
            if epoch > t1PinnedEpoch[curT1] { t1PinnedEpoch[curT1] = epoch }
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + curT1 * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: curT1,
                source: .tier1Dynamic
            )
        }
        let curT2 = Int(keyToT2Slot[key])
        if curT2 >= 0 {
            guard t2Key[curT2] == Int32(key) else {
                throw CacheError.cacheInvariant("duplicate cold insert found a T2 key mismatch")
            }
            if epoch > t2PinnedEpoch[curT2] { t2PinnedEpoch[curT2] = epoch }
            clearGhostBitLocked(key)
            let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
            if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: curT2 * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
            if Self.t2ExclusiveEnabled { removeTier2SlotOnPromotionLocked(curT2) }
            t1Key[dynSlot] = Int32(key)
            t1Freq[dynSlot] = 1
            // Promoted from T2: prior-use history — mark warm like every hit path (see lookupOrPromote).
            t1Warm[dynSlot] = true
            t1PinnedEpoch[dynSlot] = epoch
            keyToT1Slot[key] = Int16(dynSlot)
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: dynSlot,
                source: .tier2PosixPromoted
            )
        }

        // 1. Insert into Dynamic Tier-1 first (when deferring T2, the victim
        // demotion path populates T2 later; this avoids copying every cold miss
        // into both tiers and reduces T2 churn from one-token experts).
        let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
        if Self.deferT2OnColdMiss { clearGhostBitLocked(key) }
        if !Self.deferT2OnColdMiss {
            // Insert into Tier-2 S3-FIFO (Main if present in Ghost or preloading warm set, else Small).
            // Acquisition uses the prefetch epoch for T2 pin protection, independently of the GPU epoch.
            let wasGhost = hasGhostBitLocked(key)
            let useMain = wasGhost || intoMain
            let t2Slot = try acquireTier2SlotLocked(insertIntoMain: useMain, currentEpoch: epoch)
            let destinationCount = useMain ? mainQueue.count : smallQueue.count
            let destinationCapacity = useMain ? mainQueueCapacity : smallQueueCapacity
            guard destinationCount < destinationCapacity, t2Key[t2Slot] < 0 else {
                if t2Key[t2Slot] < 0 { freeT2Slots.append(t2Slot) }
                throw CacheError.cacheInvariant("Tier-2 destination capacity exceeded for key \(key)")
            }
            t2Key[t2Slot] = Int32(key)
            t2Freq[t2Slot] = 0
            t2PinnedEpoch[t2Slot] = epoch
            keyToT2Slot[key] = Int16(t2Slot)
            if let src = sliceData, let t2Base = posixTier2Base {
                memcpy(t2Base.advanced(by: t2Slot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
            }
            if useMain {
                clearGhostBitLocked(key)
                mainQueue.append(t2Slot)
            } else {
                smallQueue.append(t2Slot)
            }
        }
        if let t1Base = dynamicTier1Base {
            if let src = sliceData {
                memcpy(t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
            } else if !Self.deferT2OnColdMiss, let t2Base = posixTier2Base,
                      let t2Slot = Int(keyToT2Slot[key]) >= 0 ? Int(keyToT2Slot[key]) : nil {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: t2Slot * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
        }
        t1Key[dynSlot] = Int32(key)
        t1Freq[dynSlot] = initialFreq ?? Self.newColdT1Freq
        t1Warm[dynSlot] = markWarm
        t1PinnedEpoch[dynSlot] = epoch
        keyToT1Slot[key] = Int16(dynSlot)

        return ResolvedSlot(
            tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
            format: targetFormat,
            tier1DynamicIndex: dynSlot,
            source: .nvmeInserted
        )
    }

    /// Direct-to-Tier-1 cold miss reservation for zero-copy DMA into the GPU
    /// `expertArenaBuffer`. Metadata is published before the DMA; on failure the
    /// caller MUST call `cancelColdMissReservation` to free the T1 slot/key.
    public func reserveColdMiss(
        blockIdx: Int,
        expertID: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        transientScan: Bool = false
    ) throws -> ColdMissReservation {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        if pinnedArenaOffset[key] >= 0 {
            return ColdMissReservation(
                blockIdx: blockIdx, expertID: expertID,
                resolved: ResolvedSlot(
                    tier1ArenaOffset: pinnedArenaOffset[key],
                    format: pinnedFormat[key],
                    tier1DynamicIndex: -1,
                    source: .tier1Pinned
                ),
                destination: nil, needsDMA: false
            )
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let curT1 = Int(keyToT1Slot[key])
        if curT1 >= 0 {
            guard t1Key[curT1] == Int32(key) else {
                throw CacheError.cacheInvariant("reserve found a T1 key mismatch for key \(key)")
            }
            t1Freq[curT1] = min(3, t1Freq[curT1] &+ 1)
            t1Warm[curT1] = true
            if epoch > t1PinnedEpoch[curT1] { t1PinnedEpoch[curT1] = epoch }
            return ColdMissReservation(
                blockIdx: blockIdx, expertID: expertID,
                resolved: ResolvedSlot(
                    tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + curT1 * V2Constants.hobbitSliceBytes,
                    format: targetFormat,
                    tier1DynamicIndex: curT1,
                    source: .tier1Dynamic
                ),
                destination: nil, needsDMA: false
            )
        }
        let curT2 = Int(keyToT2Slot[key])
        if curT2 >= 0 {
            guard t2Key[curT2] == Int32(key) else {
                throw CacheError.cacheInvariant("reserve found a T2 key mismatch for key \(key)")
            }
            if epoch > t2PinnedEpoch[curT2] { t2PinnedEpoch[curT2] = epoch }
            clearGhostBitLocked(key)
            let dynSlot = try allocateDynamicTier1SlotLocked(
                epoch: epoch, activeGPUEpoch: activeGPUEpoch, transientScan: transientScan
            )
            if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: curT2 * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
            if Self.t2ExclusiveEnabled { removeTier2SlotOnPromotionLocked(curT2) }
            t1Key[dynSlot] = Int32(key)
            t1Freq[dynSlot] = 1
            // Promoted from T2: prior-use history — mark warm like every hit path (see lookupOrPromote).
            t1Warm[dynSlot] = true
            t1PinnedEpoch[dynSlot] = epoch
            keyToT1Slot[key] = Int16(dynSlot)
            return ColdMissReservation(
                blockIdx: blockIdx, expertID: expertID,
                resolved: ResolvedSlot(
                    tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
                    format: targetFormat,
                    tier1DynamicIndex: dynSlot,
                    source: .tier2PosixPromoted
                ),
                destination: nil, needsDMA: false
            )
        }
        let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch, transientScan: transientScan)
        clearGhostBitLocked(key)
        t1Key[dynSlot] = Int32(key)
        t1Freq[dynSlot] = Self.newColdT1Freq
        t1Warm[dynSlot] = false
        t1PinnedEpoch[dynSlot] = epoch
        keyToT1Slot[key] = Int16(dynSlot)
        let destination = dynamicTier1Base?.advanced(by: dynSlot * V2Constants.hobbitSliceBytes)
        return ColdMissReservation(
            blockIdx: blockIdx, expertID: expertID,
            resolved: ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: dynSlot,
                source: .nvmeInserted
            ),
            destination: destination, needsDMA: true
        )
    }

    /// Reserves a Dynamic Tier-1 slot for direct NVMe prefetch DMA (no POSIX
    /// staging copy and no later promotion copy). The slot/key metadata is kept
    /// hidden from lookups until `commitPrefetchT1` publishes it.
    public func reservePrefetchT1(
        blockIdx: Int,
        expertID: Int,
        pinEpoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> PrefetchT1Reservation? {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        if pinnedArenaOffset[key] >= 0 { return nil }
        guard let base = dynamicTier1Base else { return nil }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        if Int(keyToT1Slot[key]) >= 0 { return nil }
        if Int(keyToT2Slot[key]) >= 0 { return nil }
        let slot: Int
        do {
            slot = try allocateDynamicTier1SlotLocked(
                epoch: pinEpoch,
                activeGPUEpoch: activeGPUEpoch,
                allowWarmEviction: !Self.prefetchProtectWarm
            )
        } catch CacheError.allDynamicTier1SlotsPinned {
            return nil
        }
        t1Key[slot] = Int32(key)
        t1Freq[slot] = 0
        t1PinnedEpoch[slot] = pinEpoch
        t1Warm[slot] = false
        t1Inflight[slot] = true
        t1Prefetched[slot] = true
        keyToInflightT1Slot[key] = Int16(slot)
        let destination = base.advanced(by: slot * V2Constants.hobbitSliceBytes)
        return PrefetchT1Reservation(
            blockIdx: blockIdx, expertID: expertID, key: key, slot: slot, destination: destination
        )
    }

    /// True while a direct-T1 prefetch reservation for `(blockIdx, expertID)` has been
    /// reserved but not yet committed/cancelled.
    public func isPrefetchInflight(blockIdx: Int, expertID: Int) -> Bool {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else { return false }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return Int(keyToInflightT1Slot[key]) >= 0
    }

    /// Waits for an in-flight direct-T1 prefetch of `(blockIdx, expertID)` to finish and
    /// then resolves it through the normal cache hit path. Used by demand slot resolution
    /// so it never issues a duplicate `pread` for a slice already being DMA'd.
    public func waitForInflightPrefetch(
        blockIdx: Int,
        expertID: Int,
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        timeoutMs: UInt32 = 5_000
    ) -> ResolvedSlot? {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else { return nil }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        let deadline = Date().timeIntervalSince1970 + Double(timeoutMs) / 1000.0
        while true {
            os_unfair_lock_lock(&lock)
            let inflight = Int(keyToInflightT1Slot[key])
            let resident = Int(keyToT1Slot[key]) >= 0 || Int(keyToT2Slot[key]) >= 0
            os_unfair_lock_unlock(&lock)
            if inflight < 0 || resident {
                return try? lookupOrPromote(
                    blockIdx: blockIdx, expertID: expertID,
                    epoch: epoch, activeGPUEpoch: activeGPUEpoch
                )
            }
            if Date().timeIntervalSince1970 >= deadline { return nil }
            inflightCondition.lock()
            _ = inflightCondition.wait(until: Date().addingTimeInterval(0.001))
            inflightCondition.unlock()
        }
    }

    private func signalInflightChanged() {
        inflightCondition.lock()
        inflightCondition.broadcast()
        inflightCondition.unlock()
    }

    public func commitPrefetchT1(_ reservation: PrefetchT1Reservation) {
        var inflightCleared = false
        os_unfair_lock_lock(&lock)
        let slot = reservation.slot
        if slot >= 0, slot < dynamicTier1SlotCapacity,
           t1Inflight[slot], t1Key[slot] == Int32(reservation.key) {
            if Int(keyToInflightT1Slot[reservation.key]) == slot {
                keyToInflightT1Slot[reservation.key] = -1
                inflightCleared = true
            }
            if Int(keyToT1Slot[reservation.key]) < 0 {
                keyToT1Slot[reservation.key] = Int16(slot)
                t1Inflight[slot] = false
                prefetchT1Inserts &+= 1
            } else {
                t1Key[slot] = -1
                t1Freq[slot] = 0
                t1PinnedEpoch[slot] = 0
                t1Warm[slot] = false
                t1Inflight[slot] = false
                t1Prefetched[slot] = false
                prefetchT1Discards &+= 1
            }
        }
        os_unfair_lock_unlock(&lock)
        if inflightCleared { signalInflightChanged() }
    }

    public func cancelPrefetchT1(_ reservation: PrefetchT1Reservation) {
        var inflightCleared = false
        os_unfair_lock_lock(&lock)
        let slot = reservation.slot
        if slot >= 0, slot < dynamicTier1SlotCapacity,
           t1Inflight[slot], t1Key[slot] == Int32(reservation.key),
           Int(keyToT1Slot[reservation.key]) < 0 {
            if Int(keyToInflightT1Slot[reservation.key]) == slot {
                keyToInflightT1Slot[reservation.key] = -1
                inflightCleared = true
            }
            t1Key[slot] = -1
            t1Freq[slot] = 0
            t1PinnedEpoch[slot] = 0
            t1Warm[slot] = false
            t1Inflight[slot] = false
            t1Prefetched[slot] = false
        }
        os_unfair_lock_unlock(&lock)
        if inflightCleared { signalInflightChanged() }
    }

    /// Rolls back a reservation whose direct DMA failed. Only slots that were
    /// freshly reserved (`needsDMA`) are touched.
    public func cancelColdMissReservation(_ reservation: ColdMissReservation) {
        guard reservation.needsDMA else { return }
        let ord = moeOrdinal(forBlock: reservation.blockIdx)
        guard ord >= 0, reservation.expertID >= 0,
              reservation.expertID < V2Constants.routedExpertsPerBlock else { return }
        let key = ord * V2Constants.routedExpertsPerBlock + reservation.expertID
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let slot = Int(keyToT1Slot[key])
        guard slot >= 0, slot < dynamicTier1SlotCapacity,
              slot == reservation.resolved.tier1DynamicIndex,
              t1Key[slot] == Int32(key) else { return }
        keyToT1Slot[key] = -1
        t1Key[slot] = -1
        t1Freq[slot] = 0
        t1PinnedEpoch[slot] = 0
        t1Warm[slot] = false
    }

    /// Prefetch-only insertion: stages a predicted cold expert slice into Tier-2 only,
    /// without occupying a protected Dynamic Tier-1 slot (prefetch must not crowd out
    /// the current decode step's 370-slot T1 working set; lookupOrPromote copies it
    /// into T1 on the real route hit).
    public func insertPrefetchWarm(
        blockIdx: Int,
        expertID: Int,
        sliceData: UnsafeRawPointer?,
        epoch: UInt64,
        intoMain: Bool = false
    ) throws {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        if pinnedArenaOffset[key] >= 0 { return }
        if posixTier2Base != nil {
            guard sliceData != nil else {
                throw CacheError.cacheInvariant("prefetch insertion with a real arena requires sliceData")
            }
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        if Int(keyToT1Slot[key]) >= 0 {
            let t1 = Int(keyToT1Slot[key])
            if t1 >= 0 && t1Key[t1] == Int32(key) && epoch > t1PinnedEpoch[t1] {
                t1PinnedEpoch[t1] = epoch
            }
            return
        }
        let curT2 = Int(keyToT2Slot[key])
        if curT2 >= 0 {
            if curT2 < tier2SlotCapacity && t2Key[curT2] == Int32(key) && epoch > t2PinnedEpoch[curT2] {
                t2PinnedEpoch[curT2] = epoch
            }
            return
        }
        let wasGhost = hasGhostBitLocked(key)
        let useMain = wasGhost || intoMain
        let t2Slot = try acquireTier2SlotLocked(insertIntoMain: useMain, currentEpoch: epoch)
        let destinationCount = useMain ? mainQueue.count : smallQueue.count
        let destinationCapacity = useMain ? mainQueueCapacity : smallQueueCapacity
        guard destinationCount < destinationCapacity, t2Key[t2Slot] < 0 else {
            if t2Key[t2Slot] < 0 { freeT2Slots.append(t2Slot) }
            throw CacheError.cacheInvariant("prefetch Tier-2 destination capacity exceeded for key \(key)")
        }
        t2Key[t2Slot] = Int32(key)
        t2Freq[t2Slot] = 0
        t2PinnedEpoch[t2Slot] = epoch
        t2FromPrefetch[t2Slot] = true
        prefetchInserts &+= 1
        keyToT2Slot[key] = Int16(t2Slot)
        if let src = sliceData, let t2Base = posixTier2Base {
            memcpy(t2Base.advanced(by: t2Slot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
        }
        if useMain {
            clearGhostBitLocked(key)
            mainQueue.append(t2Slot)
        } else {
            smallQueue.append(t2Slot)
        }
    }

    /// Scan-proof prefill cold staging (`V2-M5.1`):
    /// Stages a DMA-fetched `557,056 B` cold slice directly into `Dynamic Tier-1` (`freq = 0`, demoting to `Small`
    /// FIFO if displaced later) WITHOUT bypassing `Small` into `Tier-2 Main` even if `Ghost` has a stale bit,
    /// protecting `Tier-2 Main` (`80%` hot decode working set) during `B = 16..32` sequential prefill sweeps.
    public func insertPrefillScanColdMiss(
        blockIdx: Int,
        expertID: Int,
        sliceData: UnsafeRawPointer?,
        epoch: UInt64,
        activeGPUEpoch: UInt64
    ) throws -> ResolvedSlot {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < V2Constants.routedExpertsPerBlock else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * V2Constants.routedExpertsPerBlock + expertID
        if pinnedArenaOffset[key] >= 0 {
            return ResolvedSlot(
                tier1ArenaOffset: pinnedArenaOffset[key],
                format: pinnedFormat[key],
                tier1DynamicIndex: -1,
                source: .tier1Pinned
            )
        }
        if dynamicTier1Base != nil {
            guard sliceData != nil else {
                throw CacheError.cacheInvariant("prefill cold staging with a real arena requires sliceData")
            }
        }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        let curT1 = Int(keyToT1Slot[key])
        if curT1 >= 0 {
            guard t1Key[curT1] == Int32(key) else {
                throw CacheError.cacheInvariant("prefill cold staging found a T1 key mismatch")
            }
            if epoch > t1PinnedEpoch[curT1] { t1PinnedEpoch[curT1] = epoch }
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + curT1 * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: curT1,
                source: .tier1Dynamic
            )
        }
        let curT2 = Int(keyToT2Slot[key])
        if curT2 >= 0 {
            guard t2Key[curT2] == Int32(key) else {
                throw CacheError.cacheInvariant("prefill cold staging found a T2 key mismatch")
            }
            if epoch > t2PinnedEpoch[curT2] { t2PinnedEpoch[curT2] = epoch }
            clearGhostBitLocked(key)
            let dynSlot = try allocateDynamicTier1SlotLocked(
                epoch: epoch, activeGPUEpoch: activeGPUEpoch, transientScan: true
            )
            if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: curT2 * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
            if Self.t2ExclusiveEnabled { removeTier2SlotOnPromotionLocked(curT2) }
            t1Key[dynSlot] = Int32(key)
            t1Freq[dynSlot] = 1
            // Promoted from T2: prior-use history — mark warm like every hit path (see lookupOrPromote).
            t1Warm[dynSlot] = true
            t1PinnedEpoch[dynSlot] = epoch
            keyToT1Slot[key] = Int16(dynSlot)
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
                format: targetFormat,
                tier1DynamicIndex: dynSlot,
                source: .tier2PosixPromoted
            )
        }

        clearGhostBitLocked(key)
        let dynSlot = try allocateDynamicTier1SlotLocked(
            epoch: epoch, activeGPUEpoch: activeGPUEpoch, transientScan: true
        )
        if let t1Base = dynamicTier1Base, let src = sliceData {
            memcpy(t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
        }
        t1Key[dynSlot] = Int32(key)
        t1Freq[dynSlot] = Self.newColdT1Freq
        t1Warm[dynSlot] = false
        t1PinnedEpoch[dynSlot] = epoch
        keyToT1Slot[key] = Int16(dynSlot)

        return ResolvedSlot(
            tier1ArenaOffset: V2MemoryArena.adaptiveTier1Offset + dynSlot * V2Constants.hobbitSliceBytes,
            format: targetFormat,
            tier1DynamicIndex: dynSlot,
            source: .nvmeInserted
        )
    }

    public var combinedHitRate: Double {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let hits = tier1PinnedHits &+ tier1DynamicHits &+ tier2PosixHits
        let total = hits &+ nvmeMisses
        return total > 0 ? Double(hits) / Double(total) : 0.0
    }

    /// Current active Dynamic Tier-1 capacity (reflects MTP borrow disable/cap).
    public var currentActiveDynamicTier1SlotCapacity: Int {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return activeDynamicTier1SlotCapacity
    }

    /// Caps Dynamic Tier-1 allocation at `newCapacity` (`baseDynamicTier1SlotCapacity <= newCapacity <= dynamicTier1SlotCapacity`),
    /// invalidating only slots in `newCapacity..<activeDynamicTier1SlotCapacity` so the tail of `expertArenaBuffer`
    /// can hold a compact active-MTP expert staging window (`V3-IDEA-29`, keeping `3,046` of `3,067` T1 slots wired!).
    @discardableResult
    public func capActiveDynamicTier1Slots(at newCapacity: Int) -> Int {
        let clamped = max(baseDynamicTier1SlotCapacity, min(dynamicTier1SlotCapacity, newCapacity))
        var clearedInflight = false
        os_unfair_lock_lock(&lock)
        if activeDynamicTier1SlotCapacity > clamped {
            for slot in clamped..<dynamicTier1SlotCapacity {
                let oldKey = Int(t1Key[slot])
                if oldKey >= 0 && oldKey < keyToT1Slot.count {
                    if keyToT1Slot[oldKey] == Int16(slot) { keyToT1Slot[oldKey] = -1 }
                    if keyToInflightT1Slot[oldKey] == Int16(slot) {
                        keyToInflightT1Slot[oldKey] = -1
                        clearedInflight = true
                    }
                }
                t1Key[slot] = -1
                t1Freq[slot] = 0
                t1PinnedEpoch[slot] = 0
                t1Warm[slot] = false
                t1Inflight[slot] = false
                t1Prefetched[slot] = false
            }
            activeDynamicTier1SlotCapacity = clamped
            if t1ClockHand >= activeDynamicTier1SlotCapacity { t1ClockHand = 0 }
        }
        let resultingCap = activeDynamicTier1SlotCapacity
        os_unfair_lock_unlock(&lock)
        if clearedInflight { signalInflightChanged() }
        return resultingCap
    }

    /// Invalidates any borrowed MTP-overlap Dynamic Tier-1 slots and permanently
    /// caps the allocator at the non-borrowing base capacity. Returns `true` when
    /// the borrowed region may have overwritten MTP bytes and must be reloaded.
    public func disableBorrowedTier1SlotsForMTP() -> Bool {
        var clearedInflight = false
        os_unfair_lock_lock(&lock)
        let wasDirty = borrowedRegionDirty
        if activeDynamicTier1SlotCapacity > baseDynamicTier1SlotCapacity {
            for slot in baseDynamicTier1SlotCapacity..<dynamicTier1SlotCapacity {
                let oldKey = Int(t1Key[slot])
                if oldKey >= 0 && oldKey < keyToT1Slot.count {
                    if keyToT1Slot[oldKey] == Int16(slot) { keyToT1Slot[oldKey] = -1 }
                    if keyToInflightT1Slot[oldKey] == Int16(slot) {
                        keyToInflightT1Slot[oldKey] = -1
                        clearedInflight = true
                    }
                }
                t1Key[slot] = -1
                t1Freq[slot] = 0
                t1PinnedEpoch[slot] = 0
                t1Warm[slot] = false
                t1Inflight[slot] = false
                t1Prefetched[slot] = false
            }
            activeDynamicTier1SlotCapacity = baseDynamicTier1SlotCapacity
            if t1ClockHand >= activeDynamicTier1SlotCapacity { t1ClockHand = 0 }
        }
        borrowedRegionDirty = false
        os_unfair_lock_unlock(&lock)
        if clearedInflight { signalInflightChanged() }
        return wasDirty
    }

    /// Invalidates all Dynamic Tier-1 `IOGPU` resident keys (preserving Tier-2 POSIX `1,200` warm/cached slices intact!)
    /// after `Profile 0` temporarily reuses the Dynamic Tier-1 `IOGPU` byte range for `816 KiB` lossless `MXFP4` staging.
    public func invalidateDynamicTier1Slots() {
        var clearedInflight = false
        os_unfair_lock_lock(&lock)
        for slot in 0..<dynamicTier1SlotCapacity {
            let oldKey = Int(t1Key[slot])
            if oldKey >= 0 && oldKey < keyToT1Slot.count {
                if keyToT1Slot[oldKey] == Int16(slot) { keyToT1Slot[oldKey] = -1 }
                if keyToInflightT1Slot[oldKey] == Int16(slot) {
                    keyToInflightT1Slot[oldKey] = -1
                    clearedInflight = true
                }
            }
            t1Key[slot] = -1
            t1Freq[slot] = 0
            t1PinnedEpoch[slot] = 0
            t1Warm[slot] = false
            t1Inflight[slot] = false
            t1Prefetched[slot] = false
        }
        t1ClockHand = 0
        os_unfair_lock_unlock(&lock)
        if clearedInflight { signalInflightChanged() }
    }

    public func resetTelemetry() {
        os_unfair_lock_lock(&lock)
        tier1PinnedHits = 0
        tier1DynamicHits = 0
        tier2PosixHits = 0
        nvmeMisses = 0
        lookupCount = 0
        prefetchInserts = 0
        prefetchT2Hits = 0
        prefetchT2Evictions = 0
        prefetchT1Inserts = 0
        prefetchT1Hits = 0
        prefetchT1Discards = 0
        os_unfair_lock_unlock(&lock)
    }

    /// Checks the cache's physical slot, key-map, queue-capacity, and Ghost invariants.
    /// Intended for deterministic tests and soak checkpoints, not the hot lookup path.
    public func validateInvariants() throws {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        guard smallQueue.count <= smallQueueCapacity, mainQueue.count <= mainQueueCapacity else {
            throw CacheError.cacheInvariant("Small/Main queue capacity exceeded")
        }
        var allSlots: Set<Int> = []
        allSlots.reserveCapacity(tier2SlotCapacity)
        for slot in smallQueue.liveSlots() + mainQueue.liveSlots() {
            guard slot >= 0 && slot < tier2SlotCapacity, t2Key[slot] >= 0 else {
                throw CacheError.cacheInvariant("invalid queued T2 slot \(slot)")
            }
            guard allSlots.insert(slot).inserted else {
                throw CacheError.cacheInvariant("duplicate T2 queue slot \(slot)")
            }
            let key = Int(t2Key[slot])
            guard keyToT2Slot[key] == Int16(slot) else {
                throw CacheError.cacheInvariant("queued T2 key map mismatch at slot \(slot)")
            }
        }
        for slot in freeT2Slots {
            guard slot >= 0 && slot < tier2SlotCapacity, t2Key[slot] < 0 else {
                throw CacheError.cacheInvariant("invalid free T2 slot \(slot)")
            }
            guard allSlots.insert(slot).inserted else {
                throw CacheError.cacheInvariant("duplicate/free T2 slot \(slot)")
            }
        }
        guard allSlots.count == tier2SlotCapacity else {
            throw CacheError.cacheInvariant("T2 physical slot accounting mismatch")
        }
        for key in 0..<V2Constants.totalTargetExperts {
            let t1 = Int(keyToT1Slot[key])
            if t1 >= 0, t1Key[t1] != Int32(key) {
                throw CacheError.cacheInvariant("T1 key map mismatch for key \(key)")
            }
            let t2 = Int(keyToT2Slot[key])
            if t2 >= 0, !allSlots.contains(t2) || t2Key[t2] != Int32(key) {
                throw CacheError.cacheInvariant("T2 key map mismatch for key \(key)")
            }
        }
        var ghostKeys: Set<Int> = []
        for ord in 0..<V2Constants.moeBlockCount {
            guard ghostRings[ord].count <= 512 else {
                throw CacheError.cacheInvariant("per-layer Ghost ring overflow")
            }
            for rawKey in ghostRings[ord] {
                let key = Int(rawKey)
                guard key / V2Constants.routedExpertsPerBlock == ord,
                      ghostKeys.insert(key).inserted,
                      hasGhostBitLocked(key) else {
                    throw CacheError.cacheInvariant("Ghost ring/bitmap mismatch")
                }
                guard keyToT1Slot[key] < 0 && keyToT2Slot[key] < 0 else {
                    throw CacheError.cacheInvariant("Ghost key is still payload-resident")
                }
            }
        }
        for key in 0..<V2Constants.totalTargetExperts where hasGhostBitLocked(key) {
            guard ghostKeys.contains(key) else {
                throw CacheError.cacheInvariant("Ghost bitmap entry missing from ring")
            }
        }
    }

    // MARK: - Internal Locked Eviction Helpers


    /// Removes a Tier-2 entry (used when a T2 hit is promoted into Tier-1 in
    /// exclusive mode, freeing the T2 slot for another unique key) without
    /// recording a Ghost entry.
    private func removeTier2SlotOnPromotionLocked(_ slot: Int) {
        guard slot >= 0 && slot < tier2SlotCapacity, t2Key[slot] >= 0 else { return }
        let oldKey = Int(t2Key[slot])
        if keyToT2Slot[oldKey] == Int16(slot) { keyToT2Slot[oldKey] = -1 }
        t2Key[slot] = -1
        t2Freq[slot] = 0
        t2PinnedEpoch[slot] = 0
        t2FromPrefetch[slot] = false
        clearGhostBitmapLocked(oldKey)
        if let idx = smallQueue.firstIndex(of: slot) {
            smallQueue.remove(at: idx)
        } else if let idx = mainQueue.firstIndex(of: slot) {
            mainQueue.remove(at: idx)
        }
        freeT2Slots.append(slot)
    }

    private func allocateDynamicTier1SlotLocked(
        epoch: UInt64,
        activeGPUEpoch: UInt64,
        allowWarmEviction: Bool = true,
        transientScan: Bool = false
    ) throws -> Int {
        // Protect both the active GPU epoch and the current/prefetch epoch. Zero is
        // an idle/unknown sentinel, not an epoch that protects every occupied slot.
        let minProtected = epoch == 0
            ? activeGPUEpoch
            : (activeGPUEpoch == 0 ? epoch : min(epoch, activeGPUEpoch))
        let limit = max(1, activeDynamicTier1SlotCapacity)
        let maxScans = limit * 5
        if t1ClockHand >= limit { t1ClockHand = 0 }
        for _ in 0..<maxScans {
            let slot = t1ClockHand
            t1ClockHand = (t1ClockHand + 1) % limit

            if t1Inflight[slot] { continue }
            let oldKey = Int(t1Key[slot])
            if oldKey < 0 {
                t1Inflight[slot] = false
                t1Prefetched[slot] = false
                if slot >= baseDynamicTier1SlotCapacity { borrowedRegionDirty = true }
                return slot
            }
            guard keyToT1Slot[oldKey] == Int16(slot) else {
                throw CacheError.cacheInvariant("T1 slot/key map mismatch at slot \(slot)")
            }
            if minProtected > 0 && t1PinnedEpoch[slot] >= minProtected { continue }
            if !allowWarmEviction && t1Warm[slot] { continue }
            if t1Freq[slot] > 0 {
                t1Freq[slot] &-= 1
                continue
            }

            // Preserve the victim in T2 before removing any T1 metadata. If acquisition
            // fails, the victim remains untouched in T1 and the error is propagated.
            let existingT2 = Int(keyToT2Slot[oldKey])
            let wasHot = t1Warm[slot]
            let skipDemotion = transientScan && Self.prefillSkipDemoteEnabled
            if existingT2 < 0 && Self.t1DemoteToT2Enabled && !skipDemotion
                && (wasHot || !Self.t1DemoteOnlyWarm) {
                let demoteToMain = Self.t1VictimIntoMainEnabled
                    || (Self.t1HotVictimToMainEnabled && wasHot)
                let t2Victim = try acquireTier2SlotLocked(insertIntoMain: demoteToMain, currentEpoch: epoch)
                if demoteToMain {
                    guard mainQueue.count < mainQueueCapacity, t2Key[t2Victim] < 0 else {
                        if t2Key[t2Victim] < 0 { freeT2Slots.append(t2Victim) }
                        throw CacheError.cacheInvariant("Main queue overflow while demoting T1 key \(oldKey)")
                    }
                } else {
                    guard smallQueue.count < smallQueueCapacity, t2Key[t2Victim] < 0 else {
                        if t2Key[t2Victim] < 0 { freeT2Slots.append(t2Victim) }
                        throw CacheError.cacheInvariant("Small queue overflow while demoting T1 key \(oldKey)")
                    }
                }
                if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                    memcpy(
                        t2Base.advanced(by: t2Victim * V2Constants.hobbitSliceBytes),
                        t1Base.advanced(by: slot * V2Constants.hobbitSliceBytes),
                        V2Constants.hobbitSliceBytes
                    )
                }
                t2Key[t2Victim] = Int32(oldKey)
                t2Freq[t2Victim] = (Self.t1HotVictimToMainEnabled && wasHot) ? 1 : 0
                t2PinnedEpoch[t2Victim] = t1PinnedEpoch[slot]
                t2FromPrefetch[t2Victim] = false
                keyToT2Slot[oldKey] = Int16(t2Victim)
                if demoteToMain {
                    mainQueue.append(t2Victim)
                } else {
                    smallQueue.append(t2Victim)
                }
            } else if existingT2 >= 0 {
                guard t2Key[existingT2] == Int32(oldKey) else {
                    throw CacheError.cacheInvariant("T1 victim/T2 key mismatch for key \(oldKey)")
                }
            }

            keyToT1Slot[oldKey] = -1
            t1Key[slot] = -1
            t1Freq[slot] = 0
            t1PinnedEpoch[slot] = 0
            t1Warm[slot] = false
            t1Inflight[slot] = false
            t1Prefetched[slot] = false
            if slot >= baseDynamicTier1SlotCapacity { borrowedRegionDirty = true }
            return slot
        }
        throw CacheError.allDynamicTier1SlotsPinned(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
    }

    /// Acquires an empty T2 physical slot while reserving room in the requested
    /// logical queue. Small and Main never exceed 240 and 960 entries respectively.
    private func acquireTier2SlotLocked(insertIntoMain: Bool, currentEpoch: UInt64) throws -> Int {
        let maxTrips = tier2SlotCapacity * 4
        for _ in 0..<maxTrips {
            let destinationFull = insertIntoMain
                ? mainQueue.count >= mainQueueCapacity
                : smallQueue.count >= smallQueueCapacity
            if !destinationFull, let freeSlot = freeT2Slots.popLast() {
                return freeSlot
            }

            if insertIntoMain {
                // Ghost hits go to Main. Evict Main only when Main is full; if Main has
                // logical capacity (`mainQueue.count < mainQueueCapacity`) while physical
                // slots are all sitting in Small, evict from Small to free a physical slot!
                if mainQueue.count >= mainQueueCapacity {
                    if let slot = try evictOneFromMainLocked(currentEpoch: currentEpoch) {
                        return slot
                    }
                } else if let slot = try evictOneFromSmallLocked(currentEpoch: currentEpoch) {
                    return slot
                }
            } else {
                // Small eviction may promote a frequent entry to Main. If Main is full,
                // that helper first evicts a Main entry and returns its physical slot.
                // When `smallQueue.count == smallQueueCapacity` and `mainQueue.count < mainQueueCapacity`,
                // promoting 1 entry to Main reduces `smallQueue.count` to `smallQueueCapacity - 1` so the
                // next loop iteration pops one of `freeT2Slots`! If `freeT2Slots` is empty (`mainQueue` is also full),
                // `evictOneFromSmallLocked` returns the evicted Main physical slot directly.
                if let slot = try evictOneFromSmallLocked(currentEpoch: currentEpoch) {
                    return slot
                }
                // After a Small->Main promotion (`evictOneFromSmallLocked` returned `nil`), check `freeT2Slots` immediately!
                if smallQueue.count < smallQueueCapacity, let freeSlot = freeT2Slots.popLast() {
                    return freeSlot
                }
                if smallQueue.isEmpty, let slot = try evictOneFromMainLocked(currentEpoch: currentEpoch) {
                    return slot
                }
            }

            if !destinationFull && !freeT2Slots.isEmpty {
                throw CacheError.cacheInvariant(
                    "T2 physical slots exhausted while destination queue has capacity"
                )
            }
            // A frequency rotation or Small->Main promotion may have made progress;
            // retry a bounded number of times before failing closed.
        }
        // Final release valve: Tier-2 POSIX (`posixTier2Experts`) is NEVER accessed directly by GPU command buffers
        // (GPU reads strictly from wired Dynamic Tier-1 `expertArenaBuffer`, which has its own `t1PinnedEpoch` protection).
        // If every queued Tier-2 candidate was touched during the current multi-layer prefetch/step epoch (`t2PinnedEpoch == currentEpoch`),
        // retry eviction once with `currentEpoch: 0` so a burst of >240 cold inserts in one step never deadlocks!
        if currentEpoch > 0 {
            if insertIntoMain {
                if let slot = try evictOneFromMainLocked(currentEpoch: 0) { return slot }
            } else {
                if let slot = try evictOneFromSmallLocked(currentEpoch: 0) { return slot }
                if smallQueue.count < smallQueueCapacity, let freeSlot = freeT2Slots.popLast() { return freeSlot }
            }
        }
        throw CacheError.allTier2SlotsPinned(epoch: currentEpoch)
    }

    private func evictOneFromMainLocked(currentEpoch: UInt64) throws -> Int? {
        let limit = mainQueue.count * 5 + 1
        for _ in 0..<limit {
            guard !mainQueue.isEmpty else { return nil }
            let cand = mainQueue.removeFirst()
            guard cand >= 0 && cand < tier2SlotCapacity, t2Key[cand] >= 0 else {
                throw CacheError.cacheInvariant("stale slot in Main queue: \(cand)")
            }
            if currentEpoch > 0 && t2PinnedEpoch[cand] >= currentEpoch {
                mainQueue.append(cand)
                continue
            }
            if t2Freq[cand] > 0 {
                t2Freq[cand] &-= 1
                mainQueue.append(cand)
                continue
            }
            try removeTier2KeyLocked(cand, recordGhost: true)
            return cand
        }
        return nil
    }

    private func evictOneFromSmallLocked(currentEpoch: UInt64) throws -> Int? {
        let limit = smallQueue.count * 5 + 1
        for _ in 0..<limit {
            guard !smallQueue.isEmpty else { return nil }
            let cand = smallQueue.removeFirst()
            guard cand >= 0 && cand < tier2SlotCapacity, t2Key[cand] >= 0 else {
                throw CacheError.cacheInvariant("stale slot in Small queue: \(cand)")
            }
            if currentEpoch > 0 && t2PinnedEpoch[cand] >= currentEpoch {
                smallQueue.append(cand)
                continue
            }
            if t2Freq[cand] > 0 {
                t2Freq[cand] = 0
                if mainQueue.count < mainQueueCapacity {
                    mainQueue.append(cand)
                    continue
                }
                // Make room in Main before moving this entry. The returned Main
                // slot is empty and can be reused by the caller's Small insertion.
                if let mainSlot = try evictOneFromMainLocked(currentEpoch: currentEpoch) {
                    mainQueue.append(cand)
                    return mainSlot
                }
                smallQueue.append(cand)
                continue
            }
            try removeTier2KeyLocked(cand, recordGhost: true)
            return cand
        }
        return nil
    }

    private func removeTier2KeyLocked(_ slot: Int, recordGhost: Bool) throws {
        guard slot >= 0 && slot < tier2SlotCapacity, t2Key[slot] >= 0 else {
            throw CacheError.cacheInvariant("attempt to remove an empty T2 slot \(slot)")
        }
        let oldKey = Int(t2Key[slot])
        guard keyToT2Slot[oldKey] == Int16(slot) else {
            throw CacheError.cacheInvariant("T2 key map mismatch while evicting slot \(slot)")
        }
        let residentT1 = Int(keyToT1Slot[oldKey])
        if residentT1 >= 0, t1Key[residentT1] != Int32(oldKey) {
            throw CacheError.cacheInvariant("T1 key map mismatch while evicting T2 key \(oldKey)")
        }
        if t2FromPrefetch[slot] { prefetchT2Evictions &+= 1 }
        keyToT2Slot[oldKey] = -1
        t2Key[slot] = -1
        t2Freq[slot] = 0
        t2PinnedEpoch[slot] = 0
        t2FromPrefetch[slot] = false
        if residentT1 >= 0 {
            // A key still resident in T1 is not a non-resident Ghost entry.
            clearGhostBitLocked(oldKey)
        } else if recordGhost {
            insertGhostLocked(oldKey)
        } else {
            clearGhostBitLocked(oldKey)
        }
    }

    @inline(__always)
    private func hasGhostBitLocked(_ key: Int) -> Bool {
        guard key >= 0 && key < V2Constants.totalTargetExperts else { return false }
        let w = key >> 6
        let b = UInt64(1) << UInt64(key & 63)
        return (inGhostBitmap[w] & b) != 0
    }

    @inline(__always)
    private func clearGhostBitmapLocked(_ key: Int) {
        guard key >= 0 && key < V2Constants.totalTargetExperts else { return }
        let w = key >> 6
        let b = UInt64(1) << UInt64(key & 63)
        inGhostBitmap[w] &= ~b
    }

    private func clearGhostBitLocked(_ key: Int) {
        guard key >= 0 && key < V2Constants.totalTargetExperts else { return }
        guard hasGhostBitLocked(key) else { return }
        let ord = key / V2Constants.routedExpertsPerBlock
        if let index = ghostRings[ord].firstIndex(of: Int32(key)) {
            ghostRings[ord].remove(at: index)
        }
        clearGhostBitmapLocked(key)
    }

    private func insertGhostLocked(_ key: Int) {
        guard key >= 0 && key < V2Constants.totalTargetExperts else { return }
        if hasGhostBitLocked(key) { return }
        let ord = key / V2Constants.routedExpertsPerBlock
        var ring = ghostRings[ord]
        while ring.count >= 512 {
            let evicted = Int(ring.removeFirst())
            clearGhostBitmapLocked(evicted)
        }
        ring.append(Int32(key))
        ghostRings[ord] = ring
        let w = key >> 6
        inGhostBitmap[w] |= (UInt64(1) << UInt64(key & 63))
    }
}
