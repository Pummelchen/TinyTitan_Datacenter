import Darwin
import Foundation

/// Two-tier scan-resistant `S3-FIFO` expert cache (`V2-M1.2`):
/// - **Tier-1 `IOGPU` (`3,058` target slots):**
///   - `2,688` permanently pinned hot slots (`1,472` `MXFP4` `816 KiB` + `1,216` `HOBBIT-2D32` `544 KiB`), `O(1)` lookup, never evicted.
///   - `370` Dynamic Tier-1 `HOBBIT-2D32` (`544 KiB`) slots protected against in-flight GPU overwrite via `pinnedStepEpoch >= activeGPUEpoch`.
/// - **Tier-2 Unwired POSIX (`1,200` `544 KiB` slots = `4,258` total RAM target slots/node):**
///   - `Small` FIFO (`240` slots = `20%`), `Main` FIFO (`960` slots = `80%`), `Ghost` ring (`14,336` metadata-only entries = `512/layer`, `0` payload bytes), 2-bit `freq` (`0..3`).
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

    public enum CacheError: Error, CustomStringConvertible, Sendable {
        case invalidBlockOrExpert(block: Int, expert: Int)
        case allDynamicTier1SlotsPinned(epoch: UInt64, activeGPUEpoch: UInt64)
        case allTier2SlotsPinned(epoch: UInt64)

        public var description: String {
            switch self {
            case .invalidBlockOrExpert(let b, let e):
                return "invalid MoE block \(b) or expert \(e)"
            case .allDynamicTier1SlotsPinned(let ep, let gpu):
                return "all 370 Dynamic Tier-1 slots are pinned at epoch \(ep) (activeGPUEpoch=\(gpu))"
            case .allTier2SlotsPinned(let ep):
                return "all Tier-2 S3-FIFO slots are pinned at epoch \(ep)"
            }
        }
    }

    public static let dynamicTier1Capacity: Int = V2Constants.dynamicTier1HobbitSlots // 370
    public static let tier2Capacity: Int = V2Constants.tier2PosixExpertSlots          // 1,200
    public static let smallCapacity: Int = 240                                        // 20% of 1,200
    public static let mainCapacity: Int = 960                                         // 80% of 1,200
    public static let ghostCapacity: Int = V2Constants.totalTargetExperts             // 14,336

    // Packed key = moeOrdinal * 512 + expertID in 0..<14,336 (-1 == empty)
    private let moeOrdinalByBlock: [Int] // indexed by blockIndex 0..<40 -> 0..<28 or -1
    private let pinnedArenaOffset: [Int] // count == 14,336 (-1 if not pinned)
    private let pinnedFormat: [ExpertFormat] // count == 14,336

    // Dynamic Tier-1 (370 slots)
    private var t1Key: [Int32]
    private var t1Freq: [UInt8]
    private var t1PinnedEpoch: [UInt64]
    private var keyToT1Slot: [Int16] // count == 14,336 (-1 if not in dynamic T1)
    private var t1ClockHand: Int = 0

    // Tier-2 POSIX S3-FIFO (1,200 physical 544 KiB slots)
    private var t2Key: [Int32]
    private var t2Freq: [UInt8]
    private var t2PinnedEpoch: [UInt64]
    private var keyToT2Slot: [Int16] // count == 14,336 (-1 if not in T2)

    // Small (240 max) and Main (960 max) queues hold physical T2 slot indices (0..<1200)
    private var freeT2Slots: [Int]
    private var smallQueue: [Int] = []
    private var mainQueue: [Int] = []

    // Ghost ring (14,336 metadata-only keys)
    private var ghostRing: [Int32]
    private var ghostHead: Int = 0
    private var ghostCount: Int = 0
    private var inGhostBitmap: [UInt64] // 14,336 / 64 = 224 words

    // Optional backing memory pointers (nil allowed for fast metadata-only simulation tests)
    private let dynamicTier1Base: UnsafeMutableRawPointer?
    private let posixTier2Base: UnsafeMutableRawPointer?

    private var lock = os_unfair_lock_s()

    // Telemetry counters
    public private(set) var tier1PinnedHits: UInt64 = 0
    public private(set) var tier1DynamicHits: UInt64 = 0
    public private(set) var tier2PosixHits: UInt64 = 0
    public private(set) var nvmeMisses: UInt64 = 0

    public init(
        moeBlockIndices: [Int],
        hotExpertSlots: [V2NodeManifest.HotExpertSlotEntry],
        arena: V2MemoryArena? = nil
    ) {
        var ordMap = [Int](repeating: -1, count: 64)
        for (ord, b) in moeBlockIndices.enumerated() where b >= 0 && b < ordMap.count {
            ordMap[b] = ord
        }
        self.moeOrdinalByBlock = ordMap

        var pOff = [Int](repeating: -1, count: V2Constants.totalTargetExperts)
        var pFmt = [ExpertFormat](repeating: .hobbit2D32, count: V2Constants.totalTargetExperts)
        for entry in hotExpertSlots {
            let key = entry.moeOrdinal * 512 + Int(entry.expertID)
            if key >= 0 && key < V2Constants.totalTargetExperts {
                pOff[key] = Int(entry.arenaOffset)
                pFmt[key] = entry.isMXFP4 ? .mxfp4 : .hobbit2D32
            }
        }
        self.pinnedArenaOffset = pOff
        self.pinnedFormat = pFmt

        self.t1Key = [Int32](repeating: -1, count: Self.dynamicTier1Capacity)
        self.t1Freq = [UInt8](repeating: 0, count: Self.dynamicTier1Capacity)
        self.t1PinnedEpoch = [UInt64](repeating: 0, count: Self.dynamicTier1Capacity)
        self.keyToT1Slot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)

        self.t2Key = [Int32](repeating: -1, count: Self.tier2Capacity)
        self.t2Freq = [UInt8](repeating: 0, count: Self.tier2Capacity)
        self.t2PinnedEpoch = [UInt64](repeating: 0, count: Self.tier2Capacity)
        self.keyToT2Slot = [Int16](repeating: -1, count: V2Constants.totalTargetExperts)

        self.freeT2Slots = Array((0..<Self.tier2Capacity).reversed())
        self.smallQueue.reserveCapacity(Self.smallCapacity + 16)
        self.mainQueue.reserveCapacity(Self.mainCapacity + 16)

        self.ghostRing = [Int32](repeating: -1, count: Self.ghostCapacity)
        self.inGhostBitmap = [UInt64](repeating: 0, count: V2Constants.totalTargetExperts / 64)

        if let arena {
            self.dynamicTier1Base = arena.expertArenaBuffer.contents().advanced(by: V2MemoryArena.dynamicTier1Offset)
            self.posixTier2Base = arena.posixTier2Experts
        } else {
            self.dynamicTier1Base = nil
            self.posixTier2Base = nil
        }
    }

    @inline(__always)
    public func moeOrdinal(forBlock blockIdx: Int) -> Int {
        guard blockIdx >= 0 && blockIdx < moeOrdinalByBlock.count else { return -1 }
        return moeOrdinalByBlock[blockIdx]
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

        // Case 1b: Dynamic Tier-1 Hit
        let existingT1 = Int(keyToT1Slot[key])
        if existingT1 >= 0 {
            t1Freq[existingT1] = min(3, t1Freq[existingT1] &+ 1)
            if epoch > t1PinnedEpoch[existingT1] {
                t1PinnedEpoch[existingT1] = epoch
            }
            let existingT2 = Int(keyToT2Slot[key])
            if existingT2 >= 0 {
                t2Freq[existingT2] = min(3, t2Freq[existingT2] &+ 1)
            }
            tier1DynamicHits &+= 1
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.dynamicTier1ArenaOffset(existingT1),
                format: .hobbit2D32,
                tier1DynamicIndex: existingT1,
                source: .tier1Dynamic
            )
        }

        // Case 2: Tier-2 POSIX Hit -> promote into Dynamic Tier-1 (`~8 us` memcpy)
        let existingT2 = Int(keyToT2Slot[key])
        if existingT2 >= 0 {
            t2Freq[existingT2] = min(3, t2Freq[existingT2] &+ 1)
            if epoch > t2PinnedEpoch[existingT2] {
                t2PinnedEpoch[existingT2] = epoch
            }
            let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
            if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: existingT2 * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
            t1Key[dynSlot] = Int32(key)
            t1Freq[dynSlot] = 1
            t1PinnedEpoch[dynSlot] = epoch
            keyToT1Slot[key] = Int16(dynSlot)
            tier2PosixHits &+= 1
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.dynamicTier1ArenaOffset(dynSlot),
                format: .hobbit2D32,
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
        activeGPUEpoch: UInt64
    ) throws -> ResolvedSlot {
        let ord = moeOrdinal(forBlock: blockIdx)
        guard ord >= 0, expertID >= 0, expertID < 512 else {
            throw CacheError.invalidBlockOrExpert(block: blockIdx, expert: expertID)
        }
        let key = ord * 512 + expertID
        if pinnedArenaOffset[key] >= 0 {
            return ResolvedSlot(
                tier1ArenaOffset: pinnedArenaOffset[key],
                format: pinnedFormat[key],
                tier1DynamicIndex: -1,
                source: .tier1Pinned
            )
        }

        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        // Deduplicate if another prefetch wave inserted it concurrently
        let curT1 = Int(keyToT1Slot[key])
        if curT1 >= 0 {
            if epoch > t1PinnedEpoch[curT1] { t1PinnedEpoch[curT1] = epoch }
            return ResolvedSlot(
                tier1ArenaOffset: V2MemoryArena.dynamicTier1ArenaOffset(curT1),
                format: .hobbit2D32,
                tier1DynamicIndex: curT1,
                source: .tier1Dynamic
            )
        }

        // 1. Insert into Tier-2 S3-FIFO (Main if present in Ghost, else Small)
        let wasGhost = hasGhostBitLocked(key)
        if wasGhost { clearGhostBitLocked(key) }
        let t2Slot = try acquireTier2SlotLocked(insertIntoMain: wasGhost, activeEpoch: activeGPUEpoch)
        t2Key[t2Slot] = Int32(key)
        t2Freq[t2Slot] = 0
        t2PinnedEpoch[t2Slot] = epoch
        keyToT2Slot[key] = Int16(t2Slot)
        if let src = sliceData, let t2Base = posixTier2Base {
            memcpy(t2Base.advanced(by: t2Slot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
        }
        if wasGhost {
            mainQueue.append(t2Slot)
        } else {
            smallQueue.append(t2Slot)
        }

        // 2. Stage into Dynamic Tier-1 IOGPU slot
        let dynSlot = try allocateDynamicTier1SlotLocked(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
        if let t1Base = dynamicTier1Base {
            if let src = sliceData {
                memcpy(t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes), src, V2Constants.hobbitSliceBytes)
            } else if let t2Base = posixTier2Base {
                memcpy(
                    t1Base.advanced(by: dynSlot * V2Constants.hobbitSliceBytes),
                    t2Base.advanced(by: t2Slot * V2Constants.hobbitSliceBytes),
                    V2Constants.hobbitSliceBytes
                )
            }
        }
        t1Key[dynSlot] = Int32(key)
        t1Freq[dynSlot] = 0
        t1PinnedEpoch[dynSlot] = epoch
        keyToT1Slot[key] = Int16(dynSlot)

        return ResolvedSlot(
            tier1ArenaOffset: V2MemoryArena.dynamicTier1ArenaOffset(dynSlot),
            format: .hobbit2D32,
            tier1DynamicIndex: dynSlot,
            source: .nvmeInserted
        )
    }

    public var combinedHitRate: Double {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let hits = tier1PinnedHits &+ tier1DynamicHits &+ tier2PosixHits
        let total = hits &+ nvmeMisses
        return total > 0 ? Double(hits) / Double(total) : 1.0
    }

    public func resetTelemetry() {
        os_unfair_lock_lock(&lock)
        tier1PinnedHits = 0
        tier1DynamicHits = 0
        tier2PosixHits = 0
        nvmeMisses = 0
        os_unfair_lock_unlock(&lock)
    }

    // MARK: - Internal Locked Eviction Helpers

    private func allocateDynamicTier1SlotLocked(epoch: UInt64, activeGPUEpoch: UInt64) throws -> Int {
        // 2-bit Clock sweep across the 370 Dynamic Tier-1 slots, strictly skipping any slot with `pinnedEpoch >= activeGPUEpoch` or `>= epoch`!
        let minProtected = min(epoch, activeGPUEpoch)
        var scanned = 0
        let maxScans = Self.dynamicTier1Capacity * 5
        while scanned < maxScans {
            let slot = t1ClockHand
            t1ClockHand = (t1ClockHand + 1) % Self.dynamicTier1Capacity
            scanned += 1

            let oldKey = Int(t1Key[slot])
            if oldKey < 0 {
                return slot
            }
            if t1PinnedEpoch[slot] >= minProtected {
                continue
            }
            if t1Freq[slot] > 0 {
                t1Freq[slot] &-= 1
                continue
            }

            // Evict from Dynamic Tier-1; ensure victim resides in Tier-2 POSIX if not already present!
            if keyToT2Slot[oldKey] < 0 {
                if let t2Victim = try? acquireTier2SlotLocked(insertIntoMain: false, activeEpoch: minProtected) {
                    t2Key[t2Victim] = Int32(oldKey)
                    t2Freq[t2Victim] = 0
                    t2PinnedEpoch[t2Victim] = t1PinnedEpoch[slot]
                    keyToT2Slot[oldKey] = Int16(t2Victim)
                    if let t1Base = dynamicTier1Base, let t2Base = posixTier2Base {
                        memcpy(
                            t2Base.advanced(by: t2Victim * V2Constants.hobbitSliceBytes),
                            t1Base.advanced(by: slot * V2Constants.hobbitSliceBytes),
                            V2Constants.hobbitSliceBytes
                        )
                    }
                    smallQueue.append(t2Victim)
                }
            }
            keyToT1Slot[oldKey] = -1
            t1Key[slot] = -1
            return slot
        }
        throw CacheError.allDynamicTier1SlotsPinned(epoch: epoch, activeGPUEpoch: activeGPUEpoch)
    }

    private func acquireTier2SlotLocked(insertIntoMain: Bool, activeEpoch: UInt64) throws -> Int {
        if let freeSlot = freeT2Slots.popLast() {
            return freeSlot
        }

        // S3-FIFO Eviction:
        // While `smallQueue.count > smallCapacity` (or `!insertIntoMain && !smallQueue.isEmpty && mainQueue.count < mainCapacity`),
        // evict from `Small` (moving `freq > 0` items to `Main`, and recording `freq == 0` items in `Ghost`).
        var guardTrips = 0
        let maxTrips = (Self.tier2Capacity + 16) * 6
        while guardTrips < maxTrips {
            guardTrips += 1
            let shouldEvictSmall = !smallQueue.isEmpty && (smallQueue.count >= Self.smallCapacity || mainQueue.isEmpty)
            if shouldEvictSmall {
                let cand = smallQueue.removeFirst()
                if t2Freq[cand] > 0 {
                    t2Freq[cand] = 0
                    mainQueue.append(cand)
                    // If Main overflowed, immediately evict one from Main
                    if mainQueue.count > Self.mainCapacity {
                        if let mSlot = evictOneFromMainLocked(activeEpoch: activeEpoch) {
                            return mSlot
                        }
                    }
                    continue
                }
                if t2PinnedEpoch[cand] >= activeEpoch {
                    smallQueue.append(cand)
                    continue
                }
                let oldKey = Int(t2Key[cand])
                if oldKey >= 0 {
                    keyToT2Slot[oldKey] = -1
                    insertGhostLocked(oldKey)
                }
                t2Key[cand] = -1
                return cand
            } else if let mSlot = evictOneFromMainLocked(activeEpoch: activeEpoch) {
                return mSlot
            }
        }
        throw CacheError.allTier2SlotsPinned(epoch: activeEpoch)
    }

    private func evictOneFromMainLocked(activeEpoch: UInt64) -> Int? {
        var tries = 0
        let limit = mainQueue.count * 4 + 1
        while !mainQueue.isEmpty && tries < limit {
            tries += 1
            let cand = mainQueue.removeFirst()
            if t2Freq[cand] > 0 {
                t2Freq[cand] &-= 1
                mainQueue.append(cand)
                continue
            }
            if t2PinnedEpoch[cand] >= activeEpoch {
                mainQueue.append(cand)
                continue
            }
            let oldKey = Int(t2Key[cand])
            if oldKey >= 0 {
                keyToT2Slot[oldKey] = -1
            }
            t2Key[cand] = -1
            return cand
        }
        return nil
    }

    @inline(__always)
    private func hasGhostBitLocked(_ key: Int) -> Bool {
        let w = key >> 6
        let b = UInt64(1) << UInt64(key & 63)
        return (inGhostBitmap[w] & b) != 0
    }

    @inline(__always)
    private func clearGhostBitLocked(_ key: Int) {
        let w = key >> 6
        let b = UInt64(1) << UInt64(key & 63)
        inGhostBitmap[w] &= ~b
    }

    private func insertGhostLocked(_ key: Int) {
        if hasGhostBitLocked(key) { return }
        if ghostCount == Self.ghostCapacity {
            let evicted = Int(ghostRing[ghostHead])
            if evicted >= 0 { clearGhostBitLocked(evicted) }
        } else {
            ghostCount += 1
        }
        ghostRing[ghostHead] = Int32(key)
        ghostHead = (ghostHead + 1) % Self.ghostCapacity
        let w = key >> 6
        inGhostBitmap[w] |= (UInt64(1) << UInt64(key & 63))
    }
}
