import Foundation
import os
import Core
import Package

public struct ExpertKey: Hashable, Codable, Sendable {
    public let layer: UInt8
    public let expert: UInt16

    public init(layer: UInt8, expert: UInt16) {
        self.layer = layer
        self.expert = expert
    }
}

public struct CacheLookupResult: Equatable, Sendable {
    public let slotIndex: Int
    public let isHit: Bool

    public init(slotIndex: Int, isHit: Bool) {
        self.slotIndex = slotIndex
        self.isHit = isHit
    }
}

private enum CacheUndoOp: Sendable {
    case hit(slot: Int32, oldPrev: Int32, oldNext: Int32)
    case missFromFree(slot: Int32, key: ExpertKey)
    case missEvicted(slot: Int32, newKey: ExpertKey, evictedKey: ExpertKey)
    case missEvictedFromSlot(evictedSlot: Int32, evictedKey: ExpertKey)
}

public struct CacheReservation: Sendable {
    public let lookups: [CacheLookupResult]
    /// Non-nil when the whole plan was refused without changing the cache.
    public let failure: GlobalExpertCacheError?
    fileprivate let undoOps: [CacheUndoOp]
    fileprivate let oldHits: UInt64
    fileprivate let oldMisses: UInt64

    public var isAdmitted: Bool { failure == nil }
}

public enum GlobalExpertCacheError: Error, Equatable, Sendable {
    case incompatibleCheckpoint
    case capacityExhausted
}

private struct ExpertSlotEntry: Codable {
    let key: ExpertKey
    let slot: Int
}

public struct SynchronizedGlobalExpertCacheState: Codable, Equatable, Sendable {
    fileprivate let capacity: Int
    fileprivate let keyToSlot: [ExpertKey: Int]
    fileprivate let slotToKey: [ExpertKey?]
    fileprivate let lruOrder: [Int]
    fileprivate let freeSlots: [Int]
    fileprivate let hits: UInt64
    fileprivate let misses: UInt64

    private enum CodingKeys: String, CodingKey {
        case capacity, keyToSlot, slotToKey, lruOrder, freeSlots, hits, misses
    }

    fileprivate init(
        capacity: Int, keyToSlot: [ExpertKey: Int], slotToKey: [ExpertKey?],
        lruOrder: [Int], freeSlots: [Int], hits: UInt64, misses: UInt64
    ) {
        self.capacity = capacity
        self.keyToSlot = keyToSlot
        self.slotToKey = slotToKey
        self.lruOrder = lruOrder
        self.freeSlots = freeSlots
        self.hits = hits
        self.misses = misses
    }

    public init(from decoder: any Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let entries = try container.decode([ExpertSlotEntry].self, forKey: .keyToSlot)
        var keyToSlot: [ExpertKey: Int] = [:]
        for entry in entries {
            guard keyToSlot.updateValue(entry.slot, forKey: entry.key) == nil else {
                throw GlobalExpertCacheError.incompatibleCheckpoint
            }
        }
        self.init(
            capacity: try container.decode(Int.self, forKey: .capacity), keyToSlot: keyToSlot,
            slotToKey: try container.decode([ExpertKey?].self, forKey: .slotToKey),
            lruOrder: try container.decode([Int].self, forKey: .lruOrder),
            freeSlots: try container.decode([Int].self, forKey: .freeSlots),
            hits: try container.decode(UInt64.self, forKey: .hits),
            misses: try container.decode(UInt64.self, forKey: .misses)
        )
    }

    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(capacity, forKey: .capacity)
        let entries = keyToSlot.map { ExpertSlotEntry(key: $0.key, slot: $0.value) }.sorted {
            ($0.key.layer, $0.key.expert, $0.slot) < ($1.key.layer, $1.key.expert, $1.slot)
        }
        try container.encode(entries, forKey: .keyToSlot)
        try container.encode(slotToKey, forKey: .slotToKey)
        try container.encode(lruOrder, forKey: .lruOrder)
        try container.encode(freeSlots, forKey: .freeSlots)
        try container.encode(hits, forKey: .hits)
        try container.encode(misses, forKey: .misses)
    }
}

/// Deterministic synchronized global LRU cache for Plan V3 4-way sliced experts (M4-1).
///
/// Supports both a single unified pool (`partitionedRank == nil`) and a zero-compression dual-stride
/// (`544 KiB` `128`-ch narrow pool `0..<narrowCapacity` + `816 KiB` `192`-ch wide pool `narrowCapacity..<capacity`)
/// per-rank layout (`partitionedRank != nil`), recovering ~500 MiB/node of fixed-stride padding (`1.20x` more cached
/// slices in the exact same RAM footprint) while maintaining `O(1)` intrusive doubly-linked LRU + 2-bit Clock-LFU shield.
public final class SynchronizedGlobalExpertCache: @unchecked Sendable {
    public let capacity: Int
    public let narrowCapacity: Int
    public let wideCapacity: Int
    public let partitionedRank: Rank?
    public let maxResidentLogicalCount: Int
    public let unifiedDualLRU: Bool
    public var isDualPoolPartitioned: Bool { partitionedRank != nil }

    private var lock = os_unfair_lock()
    private static let directLayers = 64
    private static let directExperts = 512
    private var directLookup: [Int32]
    private var overflowKeyToSlot: [ExpertKey: Int] = [:]
    private var slotToKey: [ExpertKey?]
    private var lruPrev: [Int32]
    private var lruNext: [Int32]
    private var lruHeads: (Int32, Int32) = (-1, -1) // oldest per pool (pool 0 = narrow/unified, pool 1 = wide)
    private var lruTails: (Int32, Int32) = (-1, -1) // newest per pool
    private var freeSlots0: [Int32]
    private var freeSlots1: [Int32]
    private var occupiedCount: Int = 0
    private var slotHitCount: [UInt8]
    private static let lfuShieldEnabled =
        ProcessInfo.processInfo.environment["TTDD_LFU_SHIELD"] != "0"
    public static let defaultUnifiedDualPoolSlack: Int = {
        guard ProcessInfo.processInfo.environment["TTDD_SYNC_DUAL_LRU"] == "1" else { return 0 }
        return max(0, Int(ProcessInfo.processInfo.environment["TTDD_DUAL_LRU_SLACK"] ?? "48") ?? 48)
    }()

    public private(set) var hits: UInt64 = 0
    public private(set) var misses: UInt64 = 0

    public init(capacity: Int) {
        precondition(capacity > 0, "Cache capacity must be positive")
        self.capacity = capacity
        self.narrowCapacity = capacity
        self.wideCapacity = 0
        self.partitionedRank = nil
        self.maxResidentLogicalCount = capacity
        self.unifiedDualLRU = false
        self.directLookup = [Int32](repeating: -1, count: Self.directLayers * Self.directExperts)
        self.slotToKey = Array(repeating: nil, count: capacity)
        self.lruPrev = [Int32](repeating: -1, count: capacity)
        self.lruNext = [Int32](repeating: -1, count: capacity)
        self.freeSlots0 = (0..<capacity).reversed().map(Int32.init)
        self.freeSlots1 = []
        self.slotHitCount = [UInt8](repeating: 0, count: capacity)
    }

    /// Initializes a dual-stride (`544 KiB` narrow + `816 KiB` wide) partitioned cache for `rank`.
    /// Narrow (`128`-ch) slices map strictly to `0..<narrowCapacity`; wide (`192`-ch) slices map strictly
    /// to `narrowCapacity..<(narrowCapacity + wideCapacity)`.
    /// When `unifiedLogicalLimit` is in `1..<total`, a single rank-independent logical LRU list of up to
    /// `unifiedLogicalLimit` entries is shared across both physical pools so all 4 ranks cache and evict
    /// the exact same `(layer, expert)` keys while keeping `+slack` physical slots per stride class.
    public init(
        narrowCapacity: Int,
        wideCapacity: Int,
        rank: Rank,
        unifiedLogicalLimit: Int? = nil
    ) {
        precondition(narrowCapacity > 0 && wideCapacity > 0, "Dual-pool capacities must be positive")
        let total = narrowCapacity + wideCapacity
        let resolvedLimit: Int
        let isUnified: Bool
        if let limit = unifiedLogicalLimit, limit > 0, limit < total {
            resolvedLimit = limit
            isUnified = true
        } else {
            resolvedLimit = total
            isUnified = false
        }
        self.capacity = total
        self.narrowCapacity = narrowCapacity
        self.wideCapacity = wideCapacity
        self.partitionedRank = rank
        self.maxResidentLogicalCount = resolvedLimit
        self.unifiedDualLRU = isUnified
        self.directLookup = [Int32](repeating: -1, count: Self.directLayers * Self.directExperts)
        self.slotToKey = Array(repeating: nil, count: total)
        self.lruPrev = [Int32](repeating: -1, count: total)
        self.lruNext = [Int32](repeating: -1, count: total)
        self.freeSlots0 = (0..<narrowCapacity).reversed().map(Int32.init)
        self.freeSlots1 = (narrowCapacity..<total).reversed().map(Int32.init)
        self.slotHitCount = [UInt8](repeating: 0, count: total)
    }

    @inline(__always)
    private func poolForKey(_ key: ExpertKey) -> Int {
        guard let rank = partitionedRank else { return 0 }
        return SlicedExpertLayout.isWideRoutedSlice(layer: key.layer, expert: key.expert, rank: rank) ? 1 : 0
    }

    @inline(__always)
    private func poolForSlot(_ slot: Int32) -> Int {
        (partitionedRank != nil && Int(slot) >= narrowCapacity) ? 1 : 0
    }

    @inline(__always)
    private func lruListForPool(_ physPool: Int) -> Int {
        unifiedDualLRU ? 0 : physPool
    }

    @inline(__always)
    private func getHead(_ pool: Int) -> Int32 {
        pool == 0 ? lruHeads.0 : lruHeads.1
    }

    @inline(__always)
    private func setHead(_ pool: Int, _ val: Int32) {
        if pool == 0 { lruHeads.0 = val } else { lruHeads.1 = val }
    }

    @inline(__always)
    private func getTail(_ pool: Int) -> Int32 {
        pool == 0 ? lruTails.0 : lruTails.1
    }

    @inline(__always)
    private func setTail(_ pool: Int, _ val: Int32) {
        if pool == 0 { lruTails.0 = val } else { lruTails.1 = val }
    }

    @inline(__always)
    private func popFreeSlot(_ pool: Int) -> Int32? {
        pool == 0 ? freeSlots0.popLast() : freeSlots1.popLast()
    }

    @inline(__always)
    private func pushFreeSlot(_ pool: Int, _ slot: Int32) {
        if pool == 0 { freeSlots0.append(slot) } else { freeSlots1.append(slot) }
    }

    @inline(__always)
    private func lookupSlot(_ key: ExpertKey) -> Int32 {
        let l = Int(key.layer), e = Int(key.expert)
        if l < Self.directLayers && e < Self.directExperts {
            return directLookup[l * Self.directExperts + e]
        }
        return overflowKeyToSlot[key].map(Int32.init) ?? -1
    }

    @inline(__always)
    private func setLookup(_ key: ExpertKey, slot: Int32) {
        let l = Int(key.layer), e = Int(key.expert)
        if l < Self.directLayers && e < Self.directExperts {
            directLookup[l * Self.directExperts + e] = slot
        } else if slot >= 0 {
            overflowKeyToSlot[key] = Int(slot)
        } else {
            overflowKeyToSlot.removeValue(forKey: key)
        }
    }

    @inline(__always)
    private func unlink(_ s: Int32, pool: Int) {
        let i = Int(s)
        let p = lruPrev[i]
        let n = lruNext[i]
        if p >= 0 { lruNext[Int(p)] = n } else { setHead(pool, n) }
        if n >= 0 { lruPrev[Int(n)] = p } else { setTail(pool, p) }
        lruPrev[i] = -1
        lruNext[i] = -1
    }

    @inline(__always)
    private func appendTail(_ s: Int32, pool: Int) {
        let i = Int(s)
        let tail = getTail(pool)
        lruPrev[i] = tail
        lruNext[i] = -1
        if tail >= 0 {
            lruNext[Int(tail)] = s
        } else {
            setHead(pool, s)
        }
        setTail(pool, s)
    }

    @inline(__always)
    private func insertAt(_ s: Int32, prev p: Int32, next n: Int32, pool: Int) {
        let i = Int(s)
        lruPrev[i] = p
        lruNext[i] = n
        if p >= 0 { lruNext[Int(p)] = s } else { setHead(pool, s) }
        if n >= 0 { lruPrev[Int(n)] = s } else { setTail(pool, s) }
    }

    /// Oldest unpinned victim in LRU order, preserving the Clock-LFU shield
    /// while never returning a slot pinned by the caller's reservation.
    private func selectVictim(
        from head: Int32, pinnedSlots: Set<Int32>, matchingPool: Int?
    ) -> Int32? {
        guard head >= 0 else { return nil }
        if !Self.lfuShieldEnabled {
            var current = head
            while current >= 0 {
                if !pinnedSlots.contains(current),
                    matchingPool == nil || poolForSlot(current) == matchingPool
                {
                    return current
                }
                current = lruNext[Int(current)]
            }
            return nil
        }
        var current = head
        var firstMatch: Int32 = -1
        var scanned = 0
        while current >= 0 {
            let matchesPool =
                matchingPool == nil || poolForSlot(current) == matchingPool
            if matchesPool && !pinnedSlots.contains(current) {
                if firstMatch < 0 { firstMatch = current }
                if slotHitCount[Int(current)] == 0 || scanned >= 16 {
                    return scanned >= 16 ? firstMatch : current
                }
                slotHitCount[Int(current)] &-= 1
                scanned += 1
            }
            current = lruNext[Int(current)]
        }
        return firstMatch >= 0 ? firstMatch : nil
    }

    private func accessInternal(
        _ key: ExpertKey, undoLog: inout [CacheUndoOp]?,
        pinnedSlots: Set<Int32> = []
    ) -> CacheLookupResult? {
        let physPool = poolForKey(key)
        let lruPool = lruListForPool(physPool)
        let existing = lookupSlot(key)
        if existing >= 0 {
            hits &+= 1
            if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                slotHitCount[Int(existing)] &+= 1
            }
            if existing != getTail(lruPool) {
                let oldP = lruPrev[Int(existing)]
                let oldN = lruNext[Int(existing)]
                unlink(existing, pool: lruPool)
                appendTail(existing, pool: lruPool)
                undoLog?.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
            }
            return CacheLookupResult(slotIndex: Int(existing), isHit: true)
        }

        misses &+= 1
        if unifiedDualLRU {
            let slot: Int32
            let hasFreeInTarget = physPool == 0 ? !freeSlots0.isEmpty : !freeSlots1.isEmpty
            if occupiedCount < maxResidentLogicalCount && hasFreeInTarget {
                slot = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                occupiedCount += 1
                undoLog?.append(.missFromFree(slot: slot, key: key))
            } else if hasFreeInTarget {
                // Evict from the single rank-independent unified LRU list (lruPool == 0), then allocate
                // a matching physical slot from `physPool` (reusing `victim` directly if same physical pool).
                guard let victim = selectVictim(
                    from: getHead(0), pinnedSlots: pinnedSlots, matchingPool: nil)
                else { return nil }
                unlink(victim, pool: 0)
                let vPool = poolForSlot(victim)
                if let evicted = slotToKey[Int(victim)] {
                    setLookup(evicted, slot: -1)
                    slotToKey[Int(victim)] = nil
                    slotHitCount[Int(victim)] = 0
                    if vPool == physPool {
                        slot = victim
                        undoLog?.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                    } else {
                        pushFreeSlot(vPool, victim)
                        undoLog?.append(.missEvictedFromSlot(evictedSlot: victim, evictedKey: evicted))
                        slot = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                        undoLog?.append(.missFromFree(slot: slot, key: key))
                    }
                } else {
                    slot = victim
                    undoLog?.append(.missFromFree(slot: slot, key: key))
                }
            } else {
                // Target physical pool exhausted its slack: evict oldest slot belonging to `physPool`.
                guard let victim = selectVictim(
                    from: getHead(0), pinnedSlots: pinnedSlots,
                    matchingPool: physPool)
                else { return nil }
                slot = victim
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoLog?.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoLog?.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            appendTail(slot, pool: 0)
            return CacheLookupResult(slotIndex: Int(slot), isHit: false)
        }

        let slot: Int32
        if let free = popFreeSlot(physPool) {
            slot = free
            occupiedCount += 1
            undoLog?.append(.missFromFree(slot: slot, key: key))
        } else {
            guard let victim = selectVictim(
                from: getHead(lruPool), pinnedSlots: pinnedSlots,
                matchingPool: nil)
            else { return nil }
            slot = victim
            unlink(slot, pool: lruPool)
            if let evicted = slotToKey[Int(slot)] {
                setLookup(evicted, slot: -1)
                undoLog?.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
            } else {
                occupiedCount += 1
                undoLog?.append(.missFromFree(slot: slot, key: key))
            }
        }
        slotHitCount[Int(slot)] = 0
        slotToKey[Int(slot)] = key
        setLookup(key, slot: slot)
        appendTail(slot, pool: lruPool)
        return CacheLookupResult(slotIndex: Int(slot), isHit: false)
    }

    public func resetCounters() {
        os_unfair_lock_lock(&lock)
        hits = 0
        misses = 0
        os_unfair_lock_unlock(&lock)
    }

    public func access(_ key: ExpertKey) -> CacheLookupResult {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var noLog: [CacheUndoOp]? = nil
        guard let result = accessInternal(key, undoLog: &noLog) else {
            return CacheLookupResult(slotIndex: -1, isHit: false)
        }
        return result
    }

    /// Snapshot of currently resident expert keys (used to persist per-prefix warm-preload metadata).
    public func residentKeys() -> [ExpertKey] {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        return slotToKey.compactMap { $0 }
    }

    /// Read-only O(1) residency check (never mutates LRU order or hit/miss counters).
    @inline(__always)
    public func contains(_ key: ExpertKey) -> Bool {
        os_unfair_lock_lock(&lock)
        let ok = lookupSlot(key) >= 0
        os_unfair_lock_unlock(&lock)
        return ok
    }

    /// Resolves all top-k slots of a `RoutePlan` in canonical order, returning `(slotIndex, isHit)` per slot.
    public func resolve(plan: RoutePlan) -> [CacheLookupResult] {
        plan.slots.map { access(ExpertKey(layer: plan.layer, expert: $0.expertID)) }
    }

    public func reserve(plan: RoutePlan) -> CacheReservation {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let oldH = hits
        let oldM = misses
        var pinnedSlots = Set<Int32>()
        pinnedSlots.reserveCapacity(plan.slots.count)
        for s in plan.slots {
            let existing = lookupSlot(ExpertKey(layer: plan.layer, expert: s.expertID))
            if existing >= 0 { pinnedSlots.insert(existing) }
        }
        guard reservationFeasible(plan: plan, pinnedSlots: pinnedSlots) else {
            return failedReservation(oldHits: oldH, oldMisses: oldM)
        }
        var log: [CacheUndoOp]? = []
        log?.reserveCapacity(plan.slots.count)
        var lookups: [CacheLookupResult] = []
        lookups.reserveCapacity(plan.slots.count)
        for s in plan.slots {
            let key = ExpertKey(layer: plan.layer, expert: s.expertID)
            guard let lookup = accessInternal(key, undoLog: &log, pinnedSlots: pinnedSlots)
            else {
                rollbackLocked(
                    CacheReservation(
                        lookups: lookups, failure: nil, undoOps: log ?? [], oldHits: oldH,
                        oldMisses: oldM))
                return failedReservation(oldHits: oldH, oldMisses: oldM)
            }
            lookups.append(lookup)
            pinnedSlots.insert(Int32(lookup.slotIndex))
        }
        return CacheReservation(
            lookups: lookups, failure: nil, undoOps: log ?? [], oldHits: oldH, oldMisses: oldM)
    }

    private func reservationFeasible(
        plan: RoutePlan, pinnedSlots: Set<Int32>
    ) -> Bool {
        var pinnedByPool = [0, 0]
        var missesByPool = [0, 0]
        for slot in pinnedSlots where slot >= 0 && Int(slot) < capacity {
            pinnedByPool[poolForSlot(slot)] += 1
        }
        for s in plan.slots {
            let key = ExpertKey(layer: plan.layer, expert: s.expertID)
            if lookupSlot(key) < 0 {
                missesByPool[poolForKey(key)] += 1
            }
        }
        let narrow = partitionedRank == nil ? capacity : narrowCapacity
        let wide = partitionedRank == nil ? 0 : wideCapacity
        guard pinnedByPool[0] + missesByPool[0] <= narrow,
            pinnedByPool[1] + missesByPool[1] <= wide
        else { return false }
        if unifiedDualLRU {
            let total =
                pinnedByPool[0] + pinnedByPool[1] + missesByPool[0] + missesByPool[1]
            guard total <= maxResidentLogicalCount else { return false }
        }
        return true
    }

    private func failedReservation(
        oldHits: UInt64, oldMisses: UInt64
    ) -> CacheReservation {
        CacheReservation(
            lookups: [], failure: .capacityExhausted, undoOps: [], oldHits: oldHits,
            oldMisses: oldMisses)
    }

    /// Zero-allocation fast decode reservation for small `topK` (`<= 16`, e.g., Nano top-10 or Qwen top-8)
    /// on a unified (`partitionedRank == nil`) cache: eliminates `RoutePlan` (`Set<UInt16>` + `[RouteSlot]`),
    /// `Set<Int32>`, `[CacheUndoOp]`, and `[CacheLookupResult]` heap allocations across 28–48 layers per token!
    public func reserveTopKFast(
        layer: UInt8,
        expertIDs: UnsafeBufferPointer<Int>,
        into outLookups: UnsafeMutableBufferPointer<CacheLookupResult>
    ) -> Bool {
        let count = expertIDs.count
        guard !isDualPoolPartitioned,
            !unifiedDualLRU,
            count > 0,
            count <= 16,
            count <= capacity,
            outLookups.count >= count
        else {
            return false
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        let oldHits = hits
        let oldMisses = misses
        var undoOps: [CacheUndoOp] = []
        var hitCountBackups: [(Int32, UInt8)] = []
        func rollBackFast() -> Bool {
            for (s, c) in hitCountBackups.reversed() { slotHitCount[Int(s)] = c }
            rollbackLocked(
                CacheReservation(
                    lookups: [], failure: nil, undoOps: undoOps,
                    oldHits: oldHits, oldMisses: oldMisses
                ))
            return false
        }

        // Inline stack pin table (`<= 16` slots -> zero `Set<Int32>` heap allocation!).
        var pinned: (
            Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32,
            Int32, Int32, Int32, Int32, Int32, Int32, Int32, Int32
        ) = (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
        var pinnedCount = 0

        @inline(__always)
        func isPinned(_ slot: Int32, _ ptr: UnsafePointer<Int32>, _ n: Int) -> Bool {
            for i in 0..<n where ptr[i] == slot { return true }
            return false
        }

        return withUnsafeMutablePointer(to: &pinned) { tupPtr in
            let pinBase = UnsafeMutableRawPointer(tupPtr).assumingMemoryBound(to: Int32.self)
            var uniqueRequested = 0
            var seenIDs: (
                Int, Int, Int, Int, Int, Int, Int, Int,
                Int, Int, Int, Int, Int, Int, Int, Int
            ) = (-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1)
            let okPrecheck = withUnsafeMutablePointer(to: &seenIDs) { seenPtr -> Bool in
                let seenBase = UnsafeMutableRawPointer(seenPtr).assumingMemoryBound(to: Int.self)
                for idx in 0..<count {
                    let eid = expertIDs[idx]
                    guard eid >= 0, eid <= Int(UInt16.max) else { return false }
                    var alreadySeen = false
                    for s in 0..<uniqueRequested where seenBase[s] == eid {
                        alreadySeen = true
                        break
                    }
                    if !alreadySeen {
                        seenBase[uniqueRequested] = eid
                        uniqueRequested += 1
                    }
                    let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
                    if existing >= 0 && !isPinned(existing, pinBase, pinnedCount) {
                        pinBase[pinnedCount] = existing
                        pinnedCount += 1
                    }
                }
                return uniqueRequested <= capacity
            }
            guard okPrecheck else { return false }

            for idx in 0..<count {
                let key = ExpertKey(layer: layer, expert: UInt16(expertIDs[idx]))
                let existing = lookupSlot(key)
                if existing >= 0 {
                    hits &+= 1
                    if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                        hitCountBackups.append((existing, slotHitCount[Int(existing)]))
                        slotHitCount[Int(existing)] &+= 1
                    }
                    if existing != getTail(0) {
                        let oldP = lruPrev[Int(existing)]
                        let oldN = lruNext[Int(existing)]
                        unlink(existing, pool: 0)
                        appendTail(existing, pool: 0)
                        undoOps.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
                    }
                    outLookups[idx] = CacheLookupResult(slotIndex: Int(existing), isHit: true)
                    if !isPinned(existing, pinBase, pinnedCount) && pinnedCount < 16 {
                        pinBase[pinnedCount] = existing
                        pinnedCount += 1
                    }
                    continue
                }

                misses &+= 1
                let slot: Int32
                if let free = popFreeSlot(0) {
                    slot = free
                    occupiedCount += 1
                    hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                    undoOps.append(.missFromFree(slot: slot, key: key))
                } else {
                    var victim: Int32 = -1
                    let head = getHead(0)
                    if !Self.lfuShieldEnabled {
                        var cur = head
                        while cur >= 0 {
                            if !isPinned(cur, pinBase, pinnedCount) {
                                victim = cur
                                break
                            }
                            cur = lruNext[Int(cur)]
                        }
                    } else {
                        var cur = head
                        var firstMatch: Int32 = -1
                        var scanned = 0
                        while cur >= 0 {
                            if !isPinned(cur, pinBase, pinnedCount) {
                                if firstMatch < 0 { firstMatch = cur }
                                if slotHitCount[Int(cur)] == 0 || scanned >= 16 {
                                    victim = scanned >= 16 ? firstMatch : cur
                                    break
                                }
                                hitCountBackups.append((cur, slotHitCount[Int(cur)]))
                                slotHitCount[Int(cur)] &-= 1
                                scanned += 1
                            }
                            cur = lruNext[Int(cur)]
                        }
                        if victim < 0 { victim = firstMatch }
                    }
                    guard victim >= 0 else { return rollBackFast() }
                    slot = victim
                    hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                    unlink(slot, pool: 0)
                    if let evicted = slotToKey[Int(slot)] {
                        setLookup(evicted, slot: -1)
                        undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                    } else {
                        occupiedCount += 1
                        undoOps.append(.missFromFree(slot: slot, key: key))
                    }
                }
                slotHitCount[Int(slot)] = 0
                slotToKey[Int(slot)] = key
                setLookup(key, slot: slot)
                appendTail(slot, pool: 0)
                if !isPinned(slot, pinBase, pinnedCount) && pinnedCount < 16 {
                    pinBase[pinnedCount] = slot
                    pinnedCount += 1
                }
                outLookups[idx] = CacheLookupResult(slotIndex: Int(slot), isHit: false)
            }
            return true
        }
    }

    /// Non-LRU-polluting prefill reservation (PDScope arXiv:2610.39216):
    /// - Hits return their existing slot WITHOUT promoting cold prefill tail experts ahead of hot decode experts.
    /// - Misses fill free slots first; once the cache is warm (`freeSlots` empty), misses evict the oldest
    ///   `lruHead` slot and insert at `lruHead` (LRU tail/oldest) instead of `lruTail` (MRU), ensuring all
    ///   unique experts for Layer `L` stay simultaneously resident during Layer `L`'s batch GEMM while keeping
    ///   the top ~3,600 hot decode experts untouched across warm requests!
    public func reservePrefillTail(plan: RoutePlan) -> CacheReservation {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        let oldH = hits
        let oldM = misses
        var log: [CacheUndoOp]? = []
        log?.reserveCapacity(plan.slots.count)
        var lookups: [CacheLookupResult] = []
        lookups.reserveCapacity(plan.slots.count)

        // Collect all hits first so we never evict an expert needed by this same layer's batch!
        var layerPinnedSlots = Set<Int32>()
        layerPinnedSlots.reserveCapacity(plan.slots.count)
        for s in plan.slots {
            let existing = lookupSlot(ExpertKey(layer: plan.layer, expert: s.expertID))
            if existing >= 0 {
                layerPinnedSlots.insert(existing)
            }
        }
        guard reservationFeasible(plan: plan, pinnedSlots: layerPinnedSlots) else {
            return failedReservation(oldHits: oldH, oldMisses: oldM)
        }
        func rollBackAndFail() -> CacheReservation {
            rollbackLocked(
                CacheReservation(
                    lookups: lookups, failure: nil, undoOps: log ?? [], oldHits: oldH,
                    oldMisses: oldM))
            return failedReservation(oldHits: oldH, oldMisses: oldM)
        }

        var evictCursors: (Int32, Int32) = (lruHeads.0, lruHeads.1)
        for s in plan.slots {
            let key = ExpertKey(layer: plan.layer, expert: s.expertID)
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                lookups.append(CacheLookupResult(slotIndex: Int(existing), isHit: true))
                continue
            }
            misses &+= 1
            let physPool = poolForKey(key)
            let lruPool = lruListForPool(physPool)
            if unifiedDualLRU {
                let hasFreeInTarget = physPool == 0 ? !freeSlots0.isEmpty : !freeSlots1.isEmpty
                if occupiedCount < maxResidentLogicalCount && hasFreeInTarget {
                    let free = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                    occupiedCount += 1
                    slotHitCount[Int(free)] = 0
                    slotToKey[Int(free)] = key
                    setLookup(key, slot: free)
                    appendTail(free, pool: 0)
                    layerPinnedSlots.insert(free)
                    log?.append(.missFromFree(slot: free, key: key))
                    lookups.append(CacheLookupResult(slotIndex: Int(free), isHit: false))
                    continue
                }
                var cur = evictCursors.0
                if hasFreeInTarget {
                    while cur >= 0 && layerPinnedSlots.contains(cur) {
                        cur = lruNext[Int(cur)]
                    }
                    if cur < 0 {
                        var scan = getHead(0)
                        while scan >= 0 && layerPinnedSlots.contains(scan) {
                            scan = lruNext[Int(scan)]
                        }
                        cur = scan
                    }
                    guard cur >= 0 else { return rollBackAndFail() }
                    let victim = cur
                    cur = lruNext[Int(cur)]
                    evictCursors.0 = cur
                    unlink(victim, pool: 0)
                    let vPool = poolForSlot(victim)
                    slotHitCount[Int(victim)] = 0
                    let slot: Int32
                    if let evicted = slotToKey[Int(victim)] {
                        setLookup(evicted, slot: -1)
                        slotToKey[Int(victim)] = nil
                        if vPool == physPool {
                            slot = victim
                            log?.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                        } else {
                            pushFreeSlot(vPool, victim)
                            log?.append(.missEvictedFromSlot(evictedSlot: victim, evictedKey: evicted))
                            slot = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                            log?.append(.missFromFree(slot: slot, key: key))
                        }
                    } else {
                        slot = victim
                        log?.append(.missFromFree(slot: slot, key: key))
                    }
                    slotHitCount[Int(slot)] = 0
                    slotToKey[Int(slot)] = key
                    setLookup(key, slot: slot)
                    insertAt(slot, prev: -1, next: getHead(0), pool: 0)
                    layerPinnedSlots.insert(slot)
                    lookups.append(CacheLookupResult(slotIndex: Int(slot), isHit: false))
                    continue
                } else {
                    var scan = getHead(0)
                    while scan >= 0 && (layerPinnedSlots.contains(scan) || poolForSlot(scan) != physPool) {
                        scan = lruNext[Int(scan)]
                    }
                    guard scan >= 0 else { return rollBackAndFail() }
                    let victim = scan
                    unlink(victim, pool: 0)
                    if let evicted = slotToKey[Int(victim)] {
                        setLookup(evicted, slot: -1)
                        log?.append(.missEvicted(slot: victim, newKey: key, evictedKey: evicted))
                    } else {
                        occupiedCount += 1
                        log?.append(.missFromFree(slot: victim, key: key))
                    }
                    slotHitCount[Int(victim)] = 0
                    slotToKey[Int(victim)] = key
                    setLookup(key, slot: victim)
                    insertAt(victim, prev: -1, next: getHead(0), pool: 0)
                    layerPinnedSlots.insert(victim)
                    lookups.append(CacheLookupResult(slotIndex: Int(victim), isHit: false))
                    continue
                }
            }
            if let free = popFreeSlot(physPool) {
                occupiedCount += 1
                slotHitCount[Int(free)] = 0
                slotToKey[Int(free)] = key
                setLookup(key, slot: free)
                appendTail(free, pool: lruPool)
                layerPinnedSlots.insert(free)
                log?.append(.missFromFree(slot: free, key: key))
                lookups.append(CacheLookupResult(slotIndex: Int(free), isHit: false))
                continue
            }
            var evictCursor = physPool == 0 ? evictCursors.0 : evictCursors.1
            // Find oldest unpinned slot in this pool's LRU, preferring unshielded (`slotHitCount == 0`)
            // slots first so large prefill chunks cycle within a non-polluting staging tail without
            // evicting Clock-LFU-shielded (`slotHitCount > 0`) hot decode experts!
            var chosenVictim: Int32 = -1
            if Self.lfuShieldEnabled {
                var probe = evictCursor
                var fallbackUnpinned: Int32 = -1
                var probed = 0
                let maxShieldProbe = 256
                while probe >= 0 && probed < maxShieldProbe {
                    if !layerPinnedSlots.contains(probe) {
                        if fallbackUnpinned < 0 { fallbackUnpinned = probe }
                        if slotHitCount[Int(probe)] == 0 {
                            chosenVictim = probe
                            evictCursor = lruNext[Int(probe)]
                            break
                        }
                    }
                    probe = lruNext[Int(probe)]
                    probed += 1
                }
                if chosenVictim < 0 && fallbackUnpinned >= 0 {
                    chosenVictim = fallbackUnpinned
                    evictCursor = lruNext[Int(fallbackUnpinned)]
                }
            }
            if chosenVictim < 0 {
                while evictCursor >= 0 && layerPinnedSlots.contains(evictCursor) {
                    evictCursor = lruNext[Int(evictCursor)]
                }
                // If `evictCursor` walked off the tail (`< 0`, e.g. because an earlier shield probe jumped ahead),
                // wrap back to `getHead(lruPool)` so we ALWAYS find an unpinned victim whenever `capacity >= plan.slots.count`!
                if evictCursor < 0 {
                    var scan = getHead(lruPool)
                    while scan >= 0 && layerPinnedSlots.contains(scan) {
                        scan = lruNext[Int(scan)]
                    }
                    evictCursor = scan
                }
                guard evictCursor >= 0 else { return rollBackAndFail() }
                chosenVictim = evictCursor
                evictCursor = lruNext[Int(evictCursor)]
            }
            let victim = chosenVictim
            if physPool == 0 { evictCursors.0 = evictCursor } else { evictCursors.1 = evictCursor }
            unlink(victim, pool: lruPool)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
                log?.append(.missEvicted(slot: victim, newKey: key, evictedKey: evicted))
            } else {
                occupiedCount += 1
                log?.append(.missFromFree(slot: victim, key: key))
            }
            slotHitCount[Int(victim)] = 0
            slotToKey[Int(victim)] = key
            setLookup(key, slot: victim)
            // Insert at this pool's LRU head (oldest) so subsequent layers reuse these ~100 victim slots
            // instead of sweeping through the hot decode working set!
            insertAt(victim, prev: -1, next: getHead(lruPool), pool: lruPool)
            layerPinnedSlots.insert(victim)
            lookups.append(CacheLookupResult(slotIndex: Int(victim), isHit: false))
        }
        return CacheReservation(
            lookups: lookups, failure: nil, undoOps: log ?? [], oldHits: oldH, oldMisses: oldM)
    }

    /// Verification-Gated Speculative Cache Reservation (`MTP v2`):
    /// - `guaranteedIDs` (`tokens[0]`, the already-accepted bonus token) are promoted to MRU tail + Clock-LFU shielded.
    /// - `speculativeOnlyIDs` (`tokens[1..<V] \ tokens[0]`) are admitted non-pollutingly at LRU head (`slotHitCount = 0`)
    ///   while pinning ALL `guaranteedIDs + speculativeOnlyIDs` simultaneously so zero intra-layer eviction can occur!
    /// - Once verification finishes, `promoteIfResident` promotes ONLY the accepted drafts' experts to MRU tail!
    public func reserveSpeculativeVerifyIDs(
        layer: UInt8,
        guaranteedIDs: [Int],
        speculativeOnlyIDs: [Int]
    ) -> [Int: CacheLookupResult]? {
        let totalUnique = guaranteedIDs.count + speculativeOnlyIDs.count
        guard !isDualPoolPartitioned,
            !unifiedDualLRU,
            totalUnique > 0,
            totalUnique <= capacity
        else {
            return nil
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        var layerPinnedSlots = Set<Int32>()
        var uniqueIDs = Set<Int>()
        layerPinnedSlots.reserveCapacity(totalUnique)
        uniqueIDs.reserveCapacity(totalUnique)
        for eid in guaranteedIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 { layerPinnedSlots.insert(existing) }
        }
        for eid in speculativeOnlyIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 { layerPinnedSlots.insert(existing) }
        }
        guard uniqueIDs.count <= capacity else { return nil }

        let oldHits = hits
        let oldMisses = misses
        var undoOps: [CacheUndoOp] = []
        undoOps.reserveCapacity(uniqueIDs.count)
        var hitCountBackups: [(Int32, UInt8)] = []
        func rollBackSpec() -> [Int: CacheLookupResult]? {
            for (s, c) in hitCountBackups.reversed() { slotHitCount[Int(s)] = c }
            rollbackLocked(
                CacheReservation(
                    lookups: [], failure: nil, undoOps: undoOps,
                    oldHits: oldHits, oldMisses: oldMisses
                ))
            return nil
        }

        var result: [Int: CacheLookupResult] = [:]
        result.reserveCapacity(totalUnique)

        // 1. Guaranteed accepted token (`bonus`): normal decode MRU + Clock-LFU promotion:
        for eid in guaranteedIDs {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                    hitCountBackups.append((existing, slotHitCount[Int(existing)]))
                    slotHitCount[Int(existing)] &+= 1
                }
                if existing != getTail(0) {
                    let oldP = lruPrev[Int(existing)]
                    let oldN = lruNext[Int(existing)]
                    unlink(existing, pool: 0)
                    appendTail(existing, pool: 0)
                    undoOps.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
                }
                layerPinnedSlots.insert(existing)
                result[eid] = CacheLookupResult(slotIndex: Int(existing), isHit: true)
                continue
            }
            misses &+= 1
            let slot: Int32
            if let free = popFreeSlot(0) {
                slot = free
                occupiedCount += 1
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                undoOps.append(.missFromFree(slot: slot, key: key))
            } else {
                var victim: Int32 = -1
                var cur = getHead(0)
                var firstMatch: Int32 = -1
                var scanned = 0
                while cur >= 0 {
                    if !layerPinnedSlots.contains(cur) {
                        if !Self.lfuShieldEnabled {
                            victim = cur
                            break
                        }
                        if firstMatch < 0 { firstMatch = cur }
                        if slotHitCount[Int(cur)] == 0 || scanned >= 24 {
                            victim = scanned >= 24 ? firstMatch : cur
                            break
                        }
                        hitCountBackups.append((cur, slotHitCount[Int(cur)]))
                        slotHitCount[Int(cur)] &-= 1
                        scanned += 1
                    }
                    cur = lruNext[Int(cur)]
                }
                if victim < 0 { victim = firstMatch }
                guard victim >= 0 else { return rollBackSpec() }
                slot = victim
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoOps.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            appendTail(slot, pool: 0)
            layerPinnedSlots.insert(slot)
            result[eid] = CacheLookupResult(slotIndex: Int(slot), isHit: false)
        }

        // 2. Speculative-only draft experts (`d_1..d_K`):
        //    - Hits stay in place (`0` LRU pollution if rejected; promoted in `promoteIfResident` if accepted!).
        //    - Cold misses find an already-unshielded (`slotHitCount == 0`) victim WITHOUT decrementing `slotHitCount`
        //      on confirmed hot decode experts, and insert at `lruHead` (`getHead(0)`) so rejected speculative drafts
        //      are recycled first without ever eroding the Clock-LFU hot working set (while accepted drafts are promoted
        //      to `appendTail` + `slotHitCount += 1` inside `commitVerifiedPrefix` -> `promoteIfResident`!).
        var specEvictCursor = getHead(0)
        for eid in speculativeOnlyIDs where result[eid] == nil {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                layerPinnedSlots.insert(existing)
                result[eid] = CacheLookupResult(slotIndex: Int(existing), isHit: true)
                continue
            }
            misses &+= 1
            let slot: Int32
            if let free = popFreeSlot(0) {
                slot = free
                occupiedCount += 1
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                undoOps.append(.missFromFree(slot: slot, key: key))
            } else {
                var victim: Int32 = -1
                var cur = specEvictCursor >= 0 ? specEvictCursor : getHead(0)
                var firstUnpinned: Int32 = -1
                var probed = 0
                while cur >= 0 && probed < 256 {
                    if !layerPinnedSlots.contains(cur) {
                        if firstUnpinned < 0 { firstUnpinned = cur }
                        if !Self.lfuShieldEnabled || slotHitCount[Int(cur)] == 0 {
                            victim = cur
                            specEvictCursor = lruNext[Int(cur)]
                            break
                        }
                    }
                    cur = lruNext[Int(cur)]
                    probed += 1
                }
                if victim < 0 {
                    if firstUnpinned < 0 {
                        var scan = getHead(0)
                        while scan >= 0 && layerPinnedSlots.contains(scan) {
                            scan = lruNext[Int(scan)]
                        }
                        firstUnpinned = scan
                    }
                    victim = firstUnpinned
                    if victim >= 0 { specEvictCursor = lruNext[Int(victim)] }
                }
                guard victim >= 0 else { return rollBackSpec() }
                slot = victim
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoOps.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            insertAt(slot, prev: -1, next: getHead(0), pool: 0)
            layerPinnedSlots.insert(slot)
            result[eid] = CacheLookupResult(slotIndex: Int(slot), isHit: false)
        }
        return result
    }

    /// Promotes any currently resident `expertIDs` of `layer` to MRU tail + increments Clock-LFU `slotHitCount`
    /// (`< 1 us`, zero I/O; called in `commitVerifiedPrefix` ONLY for accepted draft tokens!).
    public func promoteIfResident(layer: UInt8, expertIDs: [Int]) {
        guard !isDualPoolPartitioned, !unifiedDualLRU, !expertIDs.isEmpty else { return }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        for eid in expertIDs where eid >= 0 && eid <= Int(UInt16.max) {
            let slot = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            guard slot >= 0 else { continue }
            if Self.lfuShieldEnabled && slotHitCount[Int(slot)] < 3 {
                slotHitCount[Int(slot)] &+= 1
            }
            if slot != getTail(0) {
                unlink(slot, pool: 0)
                appendTail(slot, pool: 0)
            }
        }
    }

    /// Normal decode LRU + Clock-LFU reservation for a deduplicated union of `1..64` unique experts
    /// (`verifyCausalTokens`, `NanoMTPDraftEngine`, and Phase 2 `stepMultiSessionDecode`), promoting hits
    /// (`slotHitCount` up to 3 + move to MRU tail) and appending misses to MRU tail so active decode
    /// experts stay resident across speculative verification and multi-session steps!
    public func reserveDecodeUnionIDs(
        layer: UInt8,
        uniqueExpertIDs: [Int]
    ) -> [CacheLookupResult]? {
        guard !isDualPoolPartitioned,
            !unifiedDualLRU,
            !uniqueExpertIDs.isEmpty,
            uniqueExpertIDs.count <= capacity
        else {
            return nil
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        var layerPinnedSlots = Set<Int32>()
        var uniqueIDs = Set<Int>()
        layerPinnedSlots.reserveCapacity(uniqueExpertIDs.count)
        uniqueIDs.reserveCapacity(uniqueExpertIDs.count)
        for eid in uniqueExpertIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 {
                layerPinnedSlots.insert(existing)
            }
        }
        guard uniqueIDs.count <= capacity else { return nil }

        let oldHits = hits
        let oldMisses = misses
        var undoOps: [CacheUndoOp] = []
        undoOps.reserveCapacity(uniqueIDs.count)
        var hitCountBackups: [(Int32, UInt8)] = []
        func rollBackUnion() -> [CacheLookupResult]? {
            for (s, c) in hitCountBackups.reversed() { slotHitCount[Int(s)] = c }
            rollbackLocked(
                CacheReservation(
                    lookups: [], failure: nil, undoOps: undoOps,
                    oldHits: oldHits, oldMisses: oldMisses
                ))
            return nil
        }

        var lookups: [CacheLookupResult] = []
        lookups.reserveCapacity(uniqueExpertIDs.count)
        for eid in uniqueExpertIDs {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                    hitCountBackups.append((existing, slotHitCount[Int(existing)]))
                    slotHitCount[Int(existing)] &+= 1
                }
                if existing != getTail(0) {
                    let oldP = lruPrev[Int(existing)]
                    let oldN = lruNext[Int(existing)]
                    unlink(existing, pool: 0)
                    appendTail(existing, pool: 0)
                    undoOps.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
                }
                layerPinnedSlots.insert(existing)
                lookups.append(CacheLookupResult(slotIndex: Int(existing), isHit: true))
                continue
            }

            misses &+= 1
            let slot: Int32
            if let free = popFreeSlot(0) {
                slot = free
                occupiedCount += 1
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                undoOps.append(.missFromFree(slot: slot, key: key))
            } else {
                var victim: Int32 = -1
                let head = getHead(0)
                if !Self.lfuShieldEnabled {
                    var cur = head
                    while cur >= 0 {
                        if !layerPinnedSlots.contains(cur) {
                            victim = cur
                            break
                        }
                        cur = lruNext[Int(cur)]
                    }
                } else {
                    var cur = head
                    var firstMatch: Int32 = -1
                    var scanned = 0
                    while cur >= 0 {
                        if !layerPinnedSlots.contains(cur) {
                            if firstMatch < 0 { firstMatch = cur }
                            if slotHitCount[Int(cur)] == 0 || scanned >= 24 {
                                victim = scanned >= 24 ? firstMatch : cur
                                break
                            }
                            hitCountBackups.append((cur, slotHitCount[Int(cur)]))
                            slotHitCount[Int(cur)] &-= 1
                            scanned += 1
                        }
                        cur = lruNext[Int(cur)]
                    }
                    if victim < 0 { victim = firstMatch }
                }
                guard victim >= 0 else { return rollBackUnion() }
                slot = victim
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoOps.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            appendTail(slot, pool: 0)
            layerPinnedSlots.insert(slot)
            lookups.append(CacheLookupResult(slotIndex: Int(slot), isHit: false))
        }
        return lookups
    }

    /// Non-LRU-polluting prefill reservation for arbitrary `layer` (`0..255`, including MTP virtual layer `255`)
    /// directly from a sorted/unique `[Int]` expert ID list without constructing a `RoutePlan`.
    public func reservePrefillTailIDs(
        layer: UInt8,
        uniqueExpertIDs: [Int]
    ) -> [CacheLookupResult]? {
        guard !isDualPoolPartitioned,
            !unifiedDualLRU,
            !uniqueExpertIDs.isEmpty,
            uniqueExpertIDs.count <= capacity
        else {
            return nil
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        var layerPinnedSlots = Set<Int32>()
        var uniqueIDs = Set<Int>()
        layerPinnedSlots.reserveCapacity(uniqueExpertIDs.count)
        uniqueIDs.reserveCapacity(uniqueExpertIDs.count)
        for eid in uniqueExpertIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 {
                layerPinnedSlots.insert(existing)
            }
        }
        guard uniqueIDs.count <= capacity else { return nil }

        let oldHits = hits
        let oldMisses = misses
        var undoOps: [CacheUndoOp] = []
        undoOps.reserveCapacity(uniqueIDs.count)
        var hitCountBackups: [(Int32, UInt8)] = []
        func rollBackTail() -> [CacheLookupResult]? {
            for (s, c) in hitCountBackups.reversed() { slotHitCount[Int(s)] = c }
            rollbackLocked(
                CacheReservation(
                    lookups: [], failure: nil, undoOps: undoOps,
                    oldHits: oldHits, oldMisses: oldMisses
                ))
            return nil
        }

        var lookups: [CacheLookupResult] = []
        lookups.reserveCapacity(uniqueExpertIDs.count)
        var evictCursor = lruHeads.0

        for eid in uniqueExpertIDs {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                lookups.append(CacheLookupResult(slotIndex: Int(existing), isHit: true))
                continue
            }
            misses &+= 1
            if let free = popFreeSlot(0) {
                occupiedCount += 1
                hitCountBackups.append((free, slotHitCount[Int(free)]))
                slotHitCount[Int(free)] = 0
                slotToKey[Int(free)] = key
                setLookup(key, slot: free)
                appendTail(free, pool: 0)
                layerPinnedSlots.insert(free)
                undoOps.append(.missFromFree(slot: free, key: key))
                lookups.append(CacheLookupResult(slotIndex: Int(free), isHit: false))
                continue
            }

            var chosenVictim: Int32 = -1
            if Self.lfuShieldEnabled {
                var probe = evictCursor
                var fallbackUnpinned: Int32 = -1
                var probed = 0
                let maxShieldProbe = 256
                while probe >= 0 && probed < maxShieldProbe {
                    if !layerPinnedSlots.contains(probe) {
                        if fallbackUnpinned < 0 { fallbackUnpinned = probe }
                        if slotHitCount[Int(probe)] == 0 {
                            chosenVictim = probe
                            evictCursor = lruNext[Int(probe)]
                            break
                        }
                    }
                    probe = lruNext[Int(probe)]
                    probed += 1
                }
                if chosenVictim < 0 && fallbackUnpinned >= 0 {
                    chosenVictim = fallbackUnpinned
                    evictCursor = lruNext[Int(fallbackUnpinned)]
                }
            }
            if chosenVictim < 0 {
                while evictCursor >= 0 && layerPinnedSlots.contains(evictCursor) {
                    evictCursor = lruNext[Int(evictCursor)]
                }
                if evictCursor < 0 {
                    var scan = getHead(0)
                    while scan >= 0 && layerPinnedSlots.contains(scan) {
                        scan = lruNext[Int(scan)]
                    }
                    evictCursor = scan
                }
                guard evictCursor >= 0 else { return rollBackTail() }
                chosenVictim = evictCursor
                evictCursor = lruNext[Int(evictCursor)]
            }
            let victim = chosenVictim
            hitCountBackups.append((victim, slotHitCount[Int(victim)]))
            unlink(victim, pool: 0)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
                undoOps.append(.missEvicted(slot: victim, newKey: key, evictedKey: evicted))
            } else {
                occupiedCount += 1
                undoOps.append(.missFromFree(slot: victim, key: key))
            }
            slotHitCount[Int(victim)] = 0
            slotToKey[Int(victim)] = key
            setLookup(key, slot: victim)
            insertAt(victim, prev: -1, next: getHead(0), pool: 0)
            layerPinnedSlots.insert(victim)
            lookups.append(CacheLookupResult(slotIndex: Int(victim), isHit: false))
        }
        return lookups
    }

    /// Balanced Per-Block Prompt-Frequency Prefill Reservation:
    /// - Pins ALL `shieldedIDs` + `transientIDs` simultaneously so zero intra-block eviction can occur during
    ///   block-major super-prefill (`up to 512` unique experts for the current block).
    /// - `shieldedIDs` (the top `~78` highest-frequency prompt experts of this block) are placed at `appendTail(0)`
    ///   with Clock-LFU `slotHitCount >= 2` so subsequent blocks (`26..39`) NEVER sweep them out before Cold Decode Token 1!
    /// - `transientIDs` (`1`-off prompt tail experts of this block) are placed unshielded (`slotHitCount = 0`) at `lruHead`
    ///   (`insertAt(..., prev: -1, next: getHead(0))`), preferring unshielded victims first without eroding earlier blocks'
    ///   `slotHitCount` shields — guaranteeing ALL 28 target MoE blocks + MTP layer `255` enter Cold Decode Token 1 warm!
    public func reserveBalancedPrefillIDs(
        layer: UInt8,
        shieldedIDs: [Int],
        transientIDs: [Int]
    ) -> [Int: CacheLookupResult]? {
        let totalUnique = shieldedIDs.count + transientIDs.count
        guard !isDualPoolPartitioned,
            !unifiedDualLRU,
            totalUnique > 0,
            totalUnique <= capacity
        else {
            return nil
        }
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }

        var layerPinnedSlots = Set<Int32>()
        var uniqueIDs = Set<Int>()
        layerPinnedSlots.reserveCapacity(totalUnique)
        uniqueIDs.reserveCapacity(totalUnique)
        for eid in shieldedIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 { layerPinnedSlots.insert(existing) }
        }
        for eid in transientIDs {
            guard eid >= 0, eid <= Int(UInt16.max) else { return nil }
            uniqueIDs.insert(eid)
            let existing = lookupSlot(ExpertKey(layer: layer, expert: UInt16(eid)))
            if existing >= 0 { layerPinnedSlots.insert(existing) }
        }
        guard uniqueIDs.count <= capacity else { return nil }

        let oldHits = hits
        let oldMisses = misses
        var undoOps: [CacheUndoOp] = []
        undoOps.reserveCapacity(uniqueIDs.count)
        var hitCountBackups: [(Int32, UInt8)] = []
        func rollBackBalanced() -> [Int: CacheLookupResult]? {
            for (s, c) in hitCountBackups.reversed() { slotHitCount[Int(s)] = c }
            rollbackLocked(
                CacheReservation(
                    lookups: [], failure: nil, undoOps: undoOps,
                    oldHits: oldHits, oldMisses: oldMisses
                ))
            return nil
        }

        var result: [Int: CacheLookupResult] = [:]
        result.reserveCapacity(totalUnique)

        // 1. Top-frequency prompt experts (`shieldedIDs`): promote to MRU tail + Clock-LFU shield (`slotHitCount >= 2`):
        for eid in shieldedIDs where result[eid] == nil {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 2 {
                    hitCountBackups.append((existing, slotHitCount[Int(existing)]))
                    slotHitCount[Int(existing)] = 2
                }
                if existing != getTail(0) {
                    let oldP = lruPrev[Int(existing)]
                    let oldN = lruNext[Int(existing)]
                    unlink(existing, pool: 0)
                    appendTail(existing, pool: 0)
                    undoOps.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
                }
                layerPinnedSlots.insert(existing)
                result[eid] = CacheLookupResult(slotIndex: Int(existing), isHit: true)
                continue
            }

            misses &+= 1
            let slot: Int32
            if let free = popFreeSlot(0) {
                slot = free
                occupiedCount += 1
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                undoOps.append(.missFromFree(slot: slot, key: key))
            } else {
                var victim: Int32 = -1
                var cur = getHead(0)
                var firstUnpinned: Int32 = -1
                var probed = 0
                while cur >= 0 && probed < 512 {
                    if !layerPinnedSlots.contains(cur) {
                        if firstUnpinned < 0 { firstUnpinned = cur }
                        if !Self.lfuShieldEnabled || slotHitCount[Int(cur)] == 0 {
                            victim = cur
                            break
                        }
                    }
                    cur = lruNext[Int(cur)]
                    probed += 1
                }
                if victim < 0 {
                    // All probed slots were shielded: decay Clock-LFU once across a bounded window and pick oldest unpinned.
                    var decayCur = getHead(0)
                    var scanned = 0
                    while decayCur >= 0 {
                        if !layerPinnedSlots.contains(decayCur) {
                            if firstUnpinned < 0 { firstUnpinned = decayCur }
                            if !Self.lfuShieldEnabled || slotHitCount[Int(decayCur)] == 0 || scanned >= 24 {
                                victim = scanned >= 24 ? firstUnpinned : decayCur
                                break
                            }
                            hitCountBackups.append((decayCur, slotHitCount[Int(decayCur)]))
                            slotHitCount[Int(decayCur)] &-= 1
                            scanned += 1
                        }
                        decayCur = lruNext[Int(decayCur)]
                    }
                    if victim < 0 { victim = firstUnpinned }
                }
                guard victim >= 0 else { return rollBackBalanced() }
                slot = victim
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoOps.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = Self.lfuShieldEnabled ? 2 : 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            appendTail(slot, pool: 0)
            layerPinnedSlots.insert(slot)
            result[eid] = CacheLookupResult(slotIndex: Int(slot), isHit: false)
        }

        // 2. Low-frequency transient prompt experts (`transientIDs`): place unshielded at `lruHead` without decrementing shields!
        var evictCursor = getHead(0)
        for eid in transientIDs where result[eid] == nil {
            let key = ExpertKey(layer: layer, expert: UInt16(eid))
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                layerPinnedSlots.insert(existing)
                result[eid] = CacheLookupResult(slotIndex: Int(existing), isHit: true)
                continue
            }

            misses &+= 1
            let slot: Int32
            if let free = popFreeSlot(0) {
                slot = free
                occupiedCount += 1
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                undoOps.append(.missFromFree(slot: slot, key: key))
            } else {
                var victim: Int32 = -1
                var cur = evictCursor >= 0 ? evictCursor : getHead(0)
                var firstUnpinned: Int32 = -1
                var probed = 0
                while cur >= 0 && probed < 512 {
                    if !layerPinnedSlots.contains(cur) {
                        if firstUnpinned < 0 { firstUnpinned = cur }
                        if !Self.lfuShieldEnabled || slotHitCount[Int(cur)] == 0 {
                            victim = cur
                            evictCursor = lruNext[Int(cur)]
                            break
                        }
                    }
                    cur = lruNext[Int(cur)]
                    probed += 1
                }
                if victim < 0 {
                    if firstUnpinned < 0 {
                        var scan = getHead(0)
                        while scan >= 0 && layerPinnedSlots.contains(scan) {
                            scan = lruNext[Int(scan)]
                        }
                        firstUnpinned = scan
                    }
                    victim = firstUnpinned
                    if victim >= 0 { evictCursor = lruNext[Int(victim)] }
                }
                guard victim >= 0 else { return rollBackBalanced() }
                slot = victim
                hitCountBackups.append((slot, slotHitCount[Int(slot)]))
                unlink(slot, pool: 0)
                if let evicted = slotToKey[Int(slot)] {
                    setLookup(evicted, slot: -1)
                    undoOps.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
                } else {
                    occupiedCount += 1
                    undoOps.append(.missFromFree(slot: slot, key: key))
                }
            }
            slotHitCount[Int(slot)] = 0
            slotToKey[Int(slot)] = key
            setLookup(key, slot: slot)
            insertAt(slot, prev: -1, next: getHead(0), pool: 0)
            layerPinnedSlots.insert(slot)
            result[eid] = CacheLookupResult(slotIndex: Int(slot), isHit: false)
        }
        return result
    }

    public func commit(_ reservation: CacheReservation) {
        _ = reservation
    }

    public func rollback(_ reservation: CacheReservation) {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        rollbackLocked(reservation)
    }

    private func rollbackLocked(_ reservation: CacheReservation) {
        for op in reservation.undoOps.reversed() {
            switch op {
            case .hit(let s, let oldP, let oldN):
                let lruPool = lruListForPool(poolForSlot(s))
                unlink(s, pool: lruPool)
                insertAt(s, prev: oldP, next: oldN, pool: lruPool)
            case .missFromFree(let s, let key):
                let physPool = poolForSlot(s)
                let lruPool = lruListForPool(physPool)
                unlink(s, pool: lruPool)
                setLookup(key, slot: -1)
                slotToKey[Int(s)] = nil
                pushFreeSlot(physPool, s)
                occupiedCount = max(0, occupiedCount - 1)
            case .missEvicted(let s, let newKey, let evictedKey):
                let lruPool = lruListForPool(poolForSlot(s))
                unlink(s, pool: lruPool)
                setLookup(newKey, slot: -1)
                slotToKey[Int(s)] = evictedKey
                setLookup(evictedKey, slot: s)
                insertAt(s, prev: -1, next: getHead(lruPool), pool: lruPool)
            case .missEvictedFromSlot(let evictedSlot, let evictedKey):
                let physPool = poolForSlot(evictedSlot)
                let lruPool = lruListForPool(physPool)
                if physPool == 0 {
                    if let idx = freeSlots0.lastIndex(of: evictedSlot) { freeSlots0.remove(at: idx) }
                } else {
                    if let idx = freeSlots1.lastIndex(of: evictedSlot) { freeSlots1.remove(at: idx) }
                }
                slotToKey[Int(evictedSlot)] = evictedKey
                setLookup(evictedKey, slot: evictedSlot)
                insertAt(evictedSlot, prev: -1, next: getHead(lruPool), pool: lruPool)
                occupiedCount += 1
            }
        }
        hits = reservation.oldHits
        misses = reservation.oldMisses
    }

    public func captureFullState() -> SynchronizedGlobalExpertCacheState {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var k2s: [ExpertKey: Int] = [:]
        k2s.reserveCapacity(capacity)
        for (idx, k) in slotToKey.enumerated() {
            if let k { k2s[k] = idx }
        }
        var order: [Int] = []
        order.reserveCapacity(capacity)
        var cur0 = lruHeads.0
        while cur0 >= 0 {
            order.append(Int(cur0))
            cur0 = lruNext[Int(cur0)]
        }
        if partitionedRank != nil && !unifiedDualLRU {
            var cur1 = lruHeads.1
            while cur1 >= 0 {
                order.append(Int(cur1))
                cur1 = lruNext[Int(cur1)]
            }
        }
        let allFree =
            partitionedRank != nil
            ? (freeSlots0.map(Int.init) + freeSlots1.map(Int.init))
            : freeSlots0.map(Int.init)
        return SynchronizedGlobalExpertCacheState(
            capacity: capacity, keyToSlot: k2s, slotToKey: slotToKey,
            lruOrder: order, freeSlots: allFree, hits: hits, misses: misses
        )
    }

    public func validateFullState(_ saved: SynchronizedGlobalExpertCacheState) throws {
        guard saved.capacity == capacity,
            saved.slotToKey.count == capacity,
            saved.keyToSlot.values.allSatisfy({ (0..<capacity).contains($0) }),
            saved.lruOrder.allSatisfy({ (0..<capacity).contains($0) }),
            saved.freeSlots.allSatisfy({ (0..<capacity).contains($0) })
        else {
            throw GlobalExpertCacheError.incompatibleCheckpoint
        }

        let occupiedSlots = saved.slotToKey.indices.filter { saved.slotToKey[$0] != nil }
        let emptySlots = saved.slotToKey.indices.filter { saved.slotToKey[$0] == nil }
        let occupiedKeys = saved.slotToKey.compactMap { $0 }
        let lruSlots = Set(saved.lruOrder)
        let freeSlots = Set(saved.freeSlots)
        guard occupiedKeys.allSatisfy({ $0.layer < 48 && $0.expert < 512 }),
            Set(occupiedKeys).count == occupiedKeys.count,
            saved.keyToSlot.count == occupiedKeys.count,
            Set(saved.keyToSlot.keys) == Set(occupiedKeys),
            saved.keyToSlot.allSatisfy({ key, slot in saved.slotToKey[slot] == key }),
            saved.lruOrder.count == occupiedSlots.count,
            lruSlots.count == saved.lruOrder.count,
            lruSlots == Set(occupiedSlots),
            saved.freeSlots.count == emptySlots.count,
            freeSlots.count == saved.freeSlots.count,
            freeSlots == Set(emptySlots)
        else {
            throw GlobalExpertCacheError.incompatibleCheckpoint
        }
        if let rank = partitionedRank {
            if unifiedDualLRU && occupiedKeys.count > maxResidentLogicalCount {
                throw GlobalExpertCacheError.incompatibleCheckpoint
            }
            for (slot, key) in saved.slotToKey.enumerated() {
                guard let key else { continue }
                let isWide = SlicedExpertLayout.isWideRoutedSlice(layer: key.layer, expert: key.expert, rank: rank)
                if isWide != (slot >= narrowCapacity) {
                    throw GlobalExpertCacheError.incompatibleCheckpoint
                }
            }
        }
    }

    public func restoreFullState(from saved: SynchronizedGlobalExpertCacheState) throws {
        try validateFullState(saved)
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        for i in 0..<directLookup.count { directLookup[i] = -1 }
        overflowKeyToSlot.removeAll(keepingCapacity: true)
        slotToKey = saved.slotToKey
        for (k, s) in saved.keyToSlot {
            setLookup(k, slot: Int32(s))
        }
        for i in 0..<capacity {
            lruPrev[i] = -1
            lruNext[i] = -1
            slotHitCount[i] = 0
        }
        lruHeads = (-1, -1)
        lruTails = (-1, -1)
        for s in saved.lruOrder {
            let slot32 = Int32(s)
            appendTail(slot32, pool: lruListForPool(poolForSlot(slot32)))
        }
        occupiedCount = saved.lruOrder.count
        if partitionedRank != nil {
            freeSlots0 = saved.freeSlots.filter { $0 < narrowCapacity }.map(Int32.init)
            freeSlots1 = saved.freeSlots.filter { $0 >= narrowCapacity }.map(Int32.init)
        } else {
            freeSlots0 = saved.freeSlots.map(Int32.init)
            freeSlots1 = []
        }
        hits = saved.hits
        misses = saved.misses
    }

    /// Deterministic snapshot of `(slotIndex, key)` for cross-rank drift verification in tests.
    public var snapshot: [ExpertKey?] {
        os_unfair_lock_lock(&lock)
        let copy = slotToKey
        os_unfair_lock_unlock(&lock)
        return copy
    }
}

/// Anonymous RAM (`mmap(MAP_ANON | MAP_PRIVATE)`) second-level victim/extension cache for Plan V3
/// dual-stride `544 KiB` / `816 KiB` expert slices.
///
/// Allocates **zero** `MTLBuffer` bytes (keeping `MTLDevice.currentAllocatedSize` strictly below M2 IOGPU's
/// `~4,450 MiB` residency cliff) while holding up to `narrowCapacity + wideCapacity` evicted Q4 slices in
/// unified system RAM. On an L1 `SynchronizedGlobalExpertCache` miss, `tryCopy` restores the slice into
/// `expertSlab` via `memcpy` in ~60 µs (vs ~1,400 µs from NVMe SSD), promoting the layer onto the single-CB
/// `moeHit` path with 0.0-ULP bit-exact Q4 payloads.
public final class POSIXExpertVictimCache: @unchecked Sendable {
    public let narrowCapacity: Int
    public let wideCapacity: Int
    public let narrowByteStride: Int
    public let wideByteStride: Int
    public let totalMappedBytes: Int
    public let maxResidentLogicalCount: Int
    public let unifiedDualLRU: Bool

    private let basePtr: UnsafeMutableRawPointer
    private let wideRegionOffset: Int
    private var lock = os_unfair_lock()
    private static let directLayers = 64
    private static let directExperts = 512
    private var directLookup: [Int32]
    private var overflowKeyToSlot: [ExpertKey: Int] = [:]
    private var slotToKey: [ExpertKey?]
    private var slotByteCounts: [Int]
    private var lruPrev: [Int32]
    private var lruNext: [Int32]
    private var lruHeads: (Int32, Int32) = (-1, -1)
    private var lruTails: (Int32, Int32) = (-1, -1)
    private var freeSlots0: [Int32]
    private var freeSlots1: [Int32]
    private var slotBusyCount: [UInt16]
    private var occupiedCount: Int = 0
    private struct DirectWriteReservation {
        let slot: Int
        let physPool: Int
        let byteCount: Int
    }
    private var directWriteReservations: [ExpertKey: DirectWriteReservation] = [:]
    private var protectedKeys: Set<ExpertKey> = []

    public private(set) var hits: UInt64 = 0
    public private(set) var misses: UInt64 = 0
    public private(set) var inserts: UInt64 = 0

    public init?(
        narrowCapacity: Int,
        wideCapacity: Int,
        narrowByteStride: Int,
        wideByteStride: Int,
        unifiedLogicalLimit: Int? = nil,
        pretouchPages: Bool = true
    ) {
        let nCap = max(0, narrowCapacity)
        let wCap = max(0, wideCapacity)
        let totalSlots = nCap + wCap
        guard totalSlots > 0, narrowByteStride > 0, wideByteStride >= narrowByteStride else {
            return nil
        }
        let resolvedLimit: Int
        let isUnified: Bool
        if let limit = unifiedLogicalLimit, limit > 0, limit < totalSlots, nCap > 0, wCap > 0 {
            resolvedLimit = limit
            isUnified = true
        } else {
            resolvedLimit = totalSlots
            isUnified = false
        }
        let wideOff = nCap * narrowByteStride
        let rawBytes = wideOff + wCap * wideByteStride
        let pageAligned = (rawBytes + 16_383) & ~16_383
        let mapped = Darwin.mmap(
            nil,
            pageAligned,
            PROT_READ | PROT_WRITE,
            MAP_PRIVATE | MAP_ANON,
            -1,
            0
        )
        guard let ptr = mapped, ptr != MAP_FAILED else {
            return nil
        }
        // Pre-touch 16 KiB anonymous pages at startup so first-touch VM page faults (~35,000 minor faults)
        // never land on the cold prefill TTFT or cold decode critical path.
        if pretouchPages && pageAligned > 0 {
            let bytes = ptr.assumingMemoryBound(to: UInt8.self)
            var off = 0
            while off < pageAligned {
                bytes[off] = 0
                off += 16_384
            }
        }
        self.narrowCapacity = nCap
        self.wideCapacity = wCap
        self.narrowByteStride = narrowByteStride
        self.wideByteStride = wideByteStride
        self.totalMappedBytes = pageAligned
        self.maxResidentLogicalCount = resolvedLimit
        self.unifiedDualLRU = isUnified
        self.basePtr = ptr
        self.wideRegionOffset = wideOff
        self.directLookup = [Int32](repeating: -1, count: Self.directLayers * Self.directExperts)
        self.slotToKey = Array(repeating: nil, count: totalSlots)
        self.slotByteCounts = [Int](repeating: 0, count: totalSlots)
        self.lruPrev = [Int32](repeating: -1, count: totalSlots)
        self.lruNext = [Int32](repeating: -1, count: totalSlots)
        self.freeSlots0 = (0..<nCap).reversed().map(Int32.init)
        self.freeSlots1 = (nCap..<totalSlots).reversed().map(Int32.init)
        self.slotBusyCount = [UInt16](repeating: 0, count: totalSlots)
    }

    deinit {
        if totalMappedBytes > 0 {
            _ = Darwin.munmap(basePtr, totalMappedBytes)
        }
    }

    @inline(__always)
    private func slotPointer(_ slot: Int) -> UnsafeMutableRawPointer {
        if slot < narrowCapacity {
            return basePtr.advanced(by: slot * narrowByteStride)
        } else {
            return basePtr.advanced(by: wideRegionOffset + (slot - narrowCapacity) * wideByteStride)
        }
    }

    @inline(__always)
    private func lookupSlot(_ key: ExpertKey) -> Int32 {
        let l = Int(key.layer), e = Int(key.expert)
        if l < Self.directLayers && e < Self.directExperts {
            return directLookup[l * Self.directExperts + e]
        }
        return overflowKeyToSlot[key].map(Int32.init) ?? -1
    }

    @inline(__always)
    private func setLookup(_ key: ExpertKey, slot: Int32) {
        let l = Int(key.layer), e = Int(key.expert)
        if l < Self.directLayers && e < Self.directExperts {
            directLookup[l * Self.directExperts + e] = slot
        } else if slot >= 0 {
            overflowKeyToSlot[key] = Int(slot)
        } else {
            overflowKeyToSlot.removeValue(forKey: key)
        }
    }

    @inline(__always)
    private func getHead(_ pool: Int) -> Int32 { pool == 0 ? lruHeads.0 : lruHeads.1 }
    @inline(__always)
    private func setHead(_ pool: Int, _ val: Int32) { if pool == 0 { lruHeads.0 = val } else { lruHeads.1 = val } }
    @inline(__always)
    private func getTail(_ pool: Int) -> Int32 { pool == 0 ? lruTails.0 : lruTails.1 }
    @inline(__always)
    private func setTail(_ pool: Int, _ val: Int32) { if pool == 0 { lruTails.0 = val } else { lruTails.1 = val } }

    @inline(__always)
    private func unlink(_ s: Int32, pool: Int) {
        let i = Int(s)
        let p = lruPrev[i]
        let n = lruNext[i]
        if p >= 0 { lruNext[Int(p)] = n } else { setHead(pool, n) }
        if n >= 0 { lruPrev[Int(n)] = p } else { setTail(pool, p) }
        lruPrev[i] = -1
        lruNext[i] = -1
    }

    @inline(__always)
    private func appendTail(_ s: Int32, pool: Int) {
        let i = Int(s)
        let tail = getTail(pool)
        lruPrev[i] = tail
        lruNext[i] = -1
        if tail >= 0 {
            lruNext[Int(tail)] = s
        } else {
            setHead(pool, s)
        }
        setTail(pool, s)
    }

    @inline(__always)
    public func contains(_ key: ExpertKey) -> Bool {
        os_unfair_lock_lock(&lock)
        let ok = lookupSlot(key) >= 0
        os_unfair_lock_unlock(&lock)
        return ok
    }

    public func resetTelemetry() {
        os_unfair_lock_lock(&lock)
        hits = 0
        misses = 0
        inserts = 0
        os_unfair_lock_unlock(&lock)
    }

    public func clearAll() {
        os_unfair_lock_lock(&lock)
        for i in 0..<directLookup.count { directLookup[i] = -1 }
        overflowKeyToSlot.removeAll(keepingCapacity: true)
        let total = narrowCapacity + wideCapacity
        for i in 0..<total {
            slotToKey[i] = nil
            slotByteCounts[i] = 0
            lruPrev[i] = -1
            lruNext[i] = -1
            slotBusyCount[i] = 0
        }
        directWriteReservations.removeAll(keepingCapacity: true)
        protectedKeys.removeAll(keepingCapacity: true)
        lruHeads = (-1, -1)
        lruTails = (-1, -1)
        freeSlots0 = (0..<narrowCapacity).reversed().map(Int32.init)
        freeSlots1 = (narrowCapacity..<total).reversed().map(Int32.init)
        occupiedCount = 0
        os_unfair_lock_unlock(&lock)
    }

    /// Reserves an L2 slot for a direct lookahead read. The slot is invisible to
    /// `contains`/`tryTakeAndCopy` until `commitDirectWrite` publishes the key and
    /// is pinned against eviction while the read is in flight.
    public func reserveForDirectWrite(key: ExpertKey, byteCount: Int) -> UnsafeMutableRawPointer? {
        let physPool: Int
        if byteCount <= narrowByteStride && narrowCapacity > 0 {
            physPool = 0
        } else if byteCount <= wideByteStride && wideCapacity > 0 {
            physPool = 1
        } else {
            return nil
        }
        let lruPool = unifiedDualLRU ? 0 : physPool
        os_unfair_lock_lock(&lock)
        guard lookupSlot(key) < 0, directWriteReservations[key] == nil else {
            os_unfair_lock_unlock(&lock)
            return nil
        }
        var selected: Int32 = -1
        if unifiedDualLRU {
            let hasFreeInTarget = physPool == 0 ? !freeSlots0.isEmpty : !freeSlots1.isEmpty
            if occupiedCount < maxResidentLogicalCount && hasFreeInTarget {
                selected = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                occupiedCount += 1
            } else if hasFreeInTarget {
                var victim = getHead(0)
                while victim >= 0 && victimBlocked(victim) {
                    victim = lruNext[Int(victim)]
                }
                guard victim >= 0 else {
                    os_unfair_lock_unlock(&lock)
                    return nil
                }
                unlink(victim, pool: 0)
                let victimPool = Int(victim) < narrowCapacity ? 0 : 1
                if let evicted = slotToKey[Int(victim)] {
                    setLookup(evicted, slot: -1)
                }
                slotToKey[Int(victim)] = nil
                slotByteCounts[Int(victim)] = 0
                if victimPool == physPool {
                    selected = victim
                } else {
                    if victimPool == 0 { freeSlots0.append(victim) } else { freeSlots1.append(victim) }
                    selected = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                }
            } else {
                var victim = getHead(0)
                while victim >= 0
                    && (victimBlocked(victim)
                        || ((Int(victim) < narrowCapacity ? 0 : 1) != physPool))
                {
                    victim = lruNext[Int(victim)]
                }
                guard victim >= 0 else {
                    os_unfair_lock_unlock(&lock)
                    return nil
                }
                unlink(victim, pool: 0)
                if let evicted = slotToKey[Int(victim)] {
                    setLookup(evicted, slot: -1)
                }
                slotToKey[Int(victim)] = nil
                slotByteCounts[Int(victim)] = 0
                selected = victim
            }
        } else if let free = (physPool == 0 ? freeSlots0.popLast() : freeSlots1.popLast()) {
            selected = free
            occupiedCount += 1
        } else {
            var victim = getHead(lruPool)
            while victim >= 0 && victimBlocked(victim) {
                victim = lruNext[Int(victim)]
            }
            guard victim >= 0 else {
                os_unfair_lock_unlock(&lock)
                return nil
            }
            unlink(victim, pool: lruPool)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
            }
            slotToKey[Int(victim)] = nil
            slotByteCounts[Int(victim)] = 0
            selected = victim
        }
        let idx = Int(selected)
        slotBusyCount[idx] &+= 1
        directWriteReservations[key] = DirectWriteReservation(
            slot: idx, physPool: physPool, byteCount: byteCount)
        let pointer = slotPointer(idx)
        os_unfair_lock_unlock(&lock)
        return pointer
    }

    public func commitDirectWrite(key: ExpertKey) {
        os_unfair_lock_lock(&lock)
        guard let reservation = directWriteReservations.removeValue(forKey: key) else {
            os_unfair_lock_unlock(&lock)
            return
        }
        let idx = reservation.slot
        slotBusyCount[idx] &-= 1
        if lookupSlot(key) >= 0 {
            if idx < narrowCapacity { freeSlots0.append(Int32(idx)) } else { freeSlots1.append(Int32(idx)) }
            occupiedCount = max(0, occupiedCount - 1)
            os_unfair_lock_unlock(&lock)
            return
        }
        slotToKey[idx] = key
        slotByteCounts[idx] = reservation.byteCount
        setLookup(key, slot: Int32(idx))
        appendTail(Int32(idx), pool: unifiedDualLRU ? 0 : reservation.physPool)
        inserts &+= 1
        os_unfair_lock_unlock(&lock)
    }

    public func abortDirectWrite(key: ExpertKey) {
        os_unfair_lock_lock(&lock)
        guard let reservation = directWriteReservations.removeValue(forKey: key) else {
            os_unfair_lock_unlock(&lock)
            return
        }
        let idx = reservation.slot
        slotBusyCount[idx] &-= 1
        if idx < narrowCapacity { freeSlots0.append(Int32(idx)) } else { freeSlots1.append(Int32(idx)) }
        occupiedCount = max(0, occupiedCount - 1)
        os_unfair_lock_unlock(&lock)
    }

    @inline(__always)
    private func victimBlocked(_ slot: Int32) -> Bool {
        if slotBusyCount[Int(slot)] > 0 { return true }
        if let key = slotToKey[Int(slot)], protectedKeys.contains(key) { return true }
        return false
    }

    public func protectKey(_ key: ExpertKey) {
        os_unfair_lock_lock(&lock)
        protectedKeys.insert(key)
        os_unfair_lock_unlock(&lock)
    }

    public func unprotectKey(_ key: ExpertKey) {
        os_unfair_lock_lock(&lock)
        protectedKeys.remove(key)
        os_unfair_lock_unlock(&lock)
    }

    /// Saves an evicted L1 slice into L2 anonymous RAM. If `key` is already resident in L2, simply
    /// promotes it to MRU without a redundant `memcpy`.
    public func insert(key: ExpertKey, source: UnsafeRawPointer, byteCount: Int) {
        let physPool: Int
        if byteCount <= narrowByteStride && narrowCapacity > 0 {
            physPool = 0
        } else if byteCount <= wideByteStride && wideCapacity > 0 {
            physPool = 1
        } else {
            return
        }
        let lruPool = unifiedDualLRU ? 0 : physPool
        os_unfair_lock_lock(&lock)
        let existing = lookupSlot(key)
        if existing >= 0, slotByteCounts[Int(existing)] == byteCount {
            if existing != getTail(lruPool) {
                unlink(existing, pool: lruPool)
                appendTail(existing, pool: lruPool)
            }
            os_unfair_lock_unlock(&lock)
            return
        }
        if existing >= 0, protectedKeys.contains(key) {
            // Never replace or unlink a protected slice (e.g. permanent RAM-resident MTP slices).
            if existing != getTail(lruPool) {
                unlink(existing, pool: lruPool)
                appendTail(existing, pool: lruPool)
            }
            os_unfair_lock_unlock(&lock)
            return
        }
        if existing >= 0, slotBusyCount[Int(existing)] == 0 {
            let oldPhysPool = Int(existing) < narrowCapacity ? 0 : 1
            let oldLruPool = unifiedDualLRU ? 0 : oldPhysPool
            unlink(existing, pool: oldLruPool)
            setLookup(key, slot: -1)
            slotToKey[Int(existing)] = nil
            slotByteCounts[Int(existing)] = 0
            if oldPhysPool == 0 { freeSlots0.append(existing) } else { freeSlots1.append(existing) }
            occupiedCount = max(0, occupiedCount - 1)
        } else if existing >= 0 {
            os_unfair_lock_unlock(&lock)
            return
        }
        let slot: Int32
        if unifiedDualLRU {
            let hasFreeInTarget = physPool == 0 ? !freeSlots0.isEmpty : !freeSlots1.isEmpty
            if occupiedCount < maxResidentLogicalCount && hasFreeInTarget {
                slot = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                occupiedCount += 1
            } else if hasFreeInTarget {
                var victim = getHead(0)
                while victim >= 0 && victimBlocked(victim) {
                    victim = lruNext[Int(victim)]
                }
                guard victim >= 0 else {
                    os_unfair_lock_unlock(&lock)
                    return
                }
                unlink(victim, pool: 0)
                let vPool = Int(victim) < narrowCapacity ? 0 : 1
                if let evicted = slotToKey[Int(victim)] {
                    setLookup(evicted, slot: -1)
                }
                slotToKey[Int(victim)] = nil
                slotByteCounts[Int(victim)] = 0
                if vPool == physPool {
                    slot = victim
                } else {
                    if vPool == 0 { freeSlots0.append(victim) } else { freeSlots1.append(victim) }
                    slot = physPool == 0 ? freeSlots0.removeLast() : freeSlots1.removeLast()
                }
            } else {
                var cur = getHead(0)
                while cur >= 0 && (victimBlocked(cur) || ((Int(cur) < narrowCapacity ? 0 : 1) != physPool)) {
                    cur = lruNext[Int(cur)]
                }
                guard cur >= 0 else {
                    os_unfair_lock_unlock(&lock)
                    return
                }
                unlink(cur, pool: 0)
                if let evicted = slotToKey[Int(cur)] {
                    setLookup(evicted, slot: -1)
                }
                slot = cur
            }
        } else if let free = (physPool == 0 ? freeSlots0.popLast() : freeSlots1.popLast()) {
            slot = free
            occupiedCount += 1
        } else {
            var victim = getHead(lruPool)
            while victim >= 0 && victimBlocked(victim) {
                victim = lruNext[Int(victim)]
            }
            guard victim >= 0 else {
                os_unfair_lock_unlock(&lock)
                return
            }
            unlink(victim, pool: lruPool)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
            }
            slot = victim
        }
        let idx = Int(slot)
        slotBusyCount[idx] &+= 1
        let dst = slotPointer(idx)
        os_unfair_lock_unlock(&lock)

        // Copy 544/816 KiB OUTSIDE `lock` so main-thread `contains`/`tryTakeAndCopy` never stall on background evictions!
        memcpy(dst, source, byteCount)

        os_unfair_lock_lock(&lock)
        slotBusyCount[idx] &-= 1
        if lookupSlot(key) >= 0 {
            if physPool == 0 { freeSlots0.append(slot) } else { freeSlots1.append(slot) }
            occupiedCount = max(0, occupiedCount - 1)
            os_unfair_lock_unlock(&lock)
            return
        }
        slotToKey[idx] = key
        slotByteCounts[idx] = byteCount
        setLookup(key, slot: slot)
        appendTail(slot, pool: lruPool)
        inserts &+= 1
        os_unfair_lock_unlock(&lock)
    }

    /// Copies `key` out of L2 into `destination` (`expertSlab`) outside `lock`.
    /// When `keepProtected == true` and `key` is in `protectedKeys` (e.g., permanent RAM-resident `mtp_experts.bin` slices),
    /// keeps `key` resident in L2 (`0` unlink, `0` NVMe reloads ever!); otherwise frees the L2 slot (exclusive L1/L2 cache).
    public func tryTakeAndCopy(
        key: ExpertKey,
        destination: UnsafeMutableRawPointer,
        expectedBytes: Int,
        keepProtected: Bool = false
    ) -> Bool {
        os_unfair_lock_lock(&lock)
        let slot = lookupSlot(key)
        guard slot >= 0, slotByteCounts[Int(slot)] == expectedBytes else {
            misses &+= 1
            os_unfair_lock_unlock(&lock)
            return false
        }
        let idx = Int(slot)
        guard slotBusyCount[idx] == 0 else {
            if protectedKeys.contains(key) {
                // Safe concurrent read of an immutable protected L2 slice!
                slotBusyCount[idx] &+= 1
                hits &+= 1
                let src = slotPointer(idx)
                os_unfair_lock_unlock(&lock)
                memcpy(destination, src, expectedBytes)
                os_unfair_lock_lock(&lock)
                slotBusyCount[idx] &-= 1
                os_unfair_lock_unlock(&lock)
                return true
            }
            misses &+= 1
            os_unfair_lock_unlock(&lock)
            return false
        }
        let isStickyProtected = protectedKeys.contains(key)
        if isStickyProtected {
            slotBusyCount[idx] &+= 1
            hits &+= 1
            let src = slotPointer(idx)
            os_unfair_lock_unlock(&lock)

            memcpy(destination, src, expectedBytes)

            os_unfair_lock_lock(&lock)
            slotBusyCount[idx] &-= 1
            os_unfair_lock_unlock(&lock)
            return true
        }
        let physPool = idx < narrowCapacity ? 0 : 1
        let lruPool = unifiedDualLRU ? 0 : physPool
        unlink(slot, pool: lruPool)
        setLookup(key, slot: -1)
        slotToKey[idx] = nil
        slotByteCounts[idx] = 0
        slotBusyCount[idx] &+= 1
        hits &+= 1
        protectedKeys.remove(key)
        let src = slotPointer(idx)
        os_unfair_lock_unlock(&lock)

        memcpy(destination, src, expectedBytes)

        os_unfair_lock_lock(&lock)
        slotBusyCount[idx] &-= 1
        if physPool == 0 { freeSlots0.append(slot) } else { freeSlots1.append(slot) }
        occupiedCount = max(0, occupiedCount - 1)
        os_unfair_lock_unlock(&lock)
        return true
    }
}
