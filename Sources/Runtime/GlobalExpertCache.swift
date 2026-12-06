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
}

fileprivate enum CacheUndoOp: Sendable {
    case hit(slot: Int32, oldPrev: Int32, oldNext: Int32)
    case missFromFree(slot: Int32, key: ExpertKey)
    case missEvicted(slot: Int32, newKey: ExpertKey, evictedKey: ExpertKey)
}

public struct CacheReservation: Sendable {
    public let lookups: [CacheLookupResult]
    fileprivate let undoOps: [CacheUndoOp]
    fileprivate let oldHits: UInt64
    fileprivate let oldMisses: UInt64
}

public enum GlobalExpertCacheError: Error, Equatable, Sendable {
    case incompatibleCheckpoint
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
    private var slotHitCount: [UInt8]
    private static let lfuShieldEnabled =
        ProcessInfo.processInfo.environment["TTDD_LFU_SHIELD"] != "0"

    public private(set) var hits: UInt64 = 0
    public private(set) var misses: UInt64 = 0

    public init(capacity: Int) {
        precondition(capacity > 0, "Cache capacity must be positive")
        self.capacity = capacity
        self.narrowCapacity = capacity
        self.wideCapacity = 0
        self.partitionedRank = nil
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
    public init(narrowCapacity: Int, wideCapacity: Int, rank: Rank) {
        precondition(narrowCapacity > 0 && wideCapacity > 0, "Dual-pool capacities must be positive")
        let total = narrowCapacity + wideCapacity
        self.capacity = total
        self.narrowCapacity = narrowCapacity
        self.wideCapacity = wideCapacity
        self.partitionedRank = rank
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

    private func accessInternal(_ key: ExpertKey, undoLog: inout [CacheUndoOp]?) -> CacheLookupResult {
        let pool = poolForKey(key)
        let existing = lookupSlot(key)
        if existing >= 0 {
            hits &+= 1
            if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                slotHitCount[Int(existing)] &+= 1
            }
            if existing != getTail(pool) {
                let oldP = lruPrev[Int(existing)]
                let oldN = lruNext[Int(existing)]
                unlink(existing, pool: pool)
                appendTail(existing, pool: pool)
                undoLog?.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
            }
            return CacheLookupResult(slotIndex: Int(existing), isHit: true)
        }

        misses &+= 1
        let slot: Int32
        if let free = popFreeSlot(pool) {
            slot = free
            undoLog?.append(.missFromFree(slot: slot, key: key))
        } else {
            let head = getHead(pool)
            var victim = head
            if Self.lfuShieldEnabled {
                var cur = head
                var scanned = 0
                while cur >= 0 && scanned < 16 {
                    if slotHitCount[Int(cur)] == 0 {
                        victim = cur
                        break
                    }
                    slotHitCount[Int(cur)] &-= 1
                    cur = lruNext[Int(cur)]
                    scanned += 1
                }
            }
            slot = victim
            unlink(slot, pool: pool)
            if let evicted = slotToKey[Int(slot)] {
                setLookup(evicted, slot: -1)
                undoLog?.append(.missEvicted(slot: slot, newKey: key, evictedKey: evicted))
            } else {
                undoLog?.append(.missFromFree(slot: slot, key: key))
            }
        }
        slotHitCount[Int(slot)] = 0
        slotToKey[Int(slot)] = key
        setLookup(key, slot: slot)
        appendTail(slot, pool: pool)
        return CacheLookupResult(slotIndex: Int(slot), isHit: false)
    }

    public func access(_ key: ExpertKey) -> CacheLookupResult {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        var noLog: [CacheUndoOp]? = nil
        return accessInternal(key, undoLog: &noLog)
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
        var log: [CacheUndoOp]? = []
        log?.reserveCapacity(plan.slots.count)
        var lookups: [CacheLookupResult] = []
        lookups.reserveCapacity(plan.slots.count)
        for s in plan.slots {
            lookups.append(accessInternal(ExpertKey(layer: plan.layer, expert: s.expertID), undoLog: &log))
        }
        return CacheReservation(lookups: lookups, undoOps: log ?? [], oldHits: oldH, oldMisses: oldM)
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
            let pool = poolForKey(key)
            if let free = popFreeSlot(pool) {
                slotToKey[Int(free)] = key
                setLookup(key, slot: free)
                appendTail(free, pool: pool)
                layerPinnedSlots.insert(free)
                log?.append(.missFromFree(slot: free, key: key))
                lookups.append(CacheLookupResult(slotIndex: Int(free), isHit: false))
                continue
            }
            var evictCursor = pool == 0 ? evictCursors.0 : evictCursors.1
            // Find oldest unpinned slot in this pool's LRU
            while evictCursor >= 0 && layerPinnedSlots.contains(evictCursor) {
                evictCursor = lruNext[Int(evictCursor)]
            }
            let victim = evictCursor >= 0 ? evictCursor : getHead(pool)
            if evictCursor >= 0 {
                evictCursor = lruNext[Int(evictCursor)]
            }
            if pool == 0 { evictCursors.0 = evictCursor } else { evictCursors.1 = evictCursor }
            unlink(victim, pool: pool)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
                log?.append(.missEvicted(slot: victim, newKey: key, evictedKey: evicted))
            } else {
                log?.append(.missFromFree(slot: victim, key: key))
            }
            slotToKey[Int(victim)] = key
            setLookup(key, slot: victim)
            // Insert at this pool's LRU head (oldest) so subsequent layers reuse these ~100 victim slots
            // instead of sweeping through the hot decode working set!
            insertAt(victim, prev: -1, next: getHead(pool), pool: pool)
            layerPinnedSlots.insert(victim)
            lookups.append(CacheLookupResult(slotIndex: Int(victim), isHit: false))
        }
        return CacheReservation(lookups: lookups, undoOps: log ?? [], oldHits: oldH, oldMisses: oldM)
    }

    public func commit(_ reservation: CacheReservation) {
        _ = reservation
    }

    public func rollback(_ reservation: CacheReservation) {
        os_unfair_lock_lock(&lock)
        defer { os_unfair_lock_unlock(&lock) }
        for op in reservation.undoOps.reversed() {
            switch op {
            case .hit(let s, let oldP, let oldN):
                let pool = poolForSlot(s)
                unlink(s, pool: pool)
                insertAt(s, prev: oldP, next: oldN, pool: pool)
            case .missFromFree(let s, let key):
                let pool = poolForSlot(s)
                unlink(s, pool: pool)
                setLookup(key, slot: -1)
                slotToKey[Int(s)] = nil
                pushFreeSlot(pool, s)
            case .missEvicted(let s, let newKey, let evictedKey):
                let pool = poolForSlot(s)
                unlink(s, pool: pool)
                setLookup(newKey, slot: -1)
                slotToKey[Int(s)] = evictedKey
                setLookup(evictedKey, slot: s)
                insertAt(s, prev: -1, next: getHead(pool), pool: pool)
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
        if partitionedRank != nil {
            var cur1 = lruHeads.1
            while cur1 >= 0 {
                order.append(Int(cur1))
                cur1 = lruNext[Int(cur1)]
            }
        }
        let allFree = partitionedRank != nil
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
            appendTail(slot32, pool: poolForSlot(slot32))
        }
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
    public var snapshot: [ExpertKey?] { slotToKey }
}
