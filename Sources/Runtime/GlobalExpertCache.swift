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
/// Uses a 128 KiB direct-index `Int32` lookup table (layers 0..<64, experts 0..<512), an O(1) intrusive
/// doubly-linked LRU list, and a bounded per-layer undo log (zero 4,400-element COW copies per layer).
public final class SynchronizedGlobalExpertCache: @unchecked Sendable {
    public let capacity: Int
    private var lock = os_unfair_lock()
    private static let directLayers = 64
    private static let directExperts = 512
    private var directLookup: [Int32]
    private var overflowKeyToSlot: [ExpertKey: Int] = [:]
    private var slotToKey: [ExpertKey?]
    private var lruPrev: [Int32]
    private var lruNext: [Int32]
    private var lruHead: Int32 = -1 // oldest
    private var lruTail: Int32 = -1 // newest
    private var freeSlots: [Int32]
    private var slotHitCount: [UInt8]
    private static let lfuShieldEnabled =
        ProcessInfo.processInfo.environment["TTDD_LFU_SHIELD"] != "0"

    public private(set) var hits: UInt64 = 0
    public private(set) var misses: UInt64 = 0

    public init(capacity: Int) {
        precondition(capacity > 0, "Cache capacity must be positive")
        self.capacity = capacity
        self.directLookup = [Int32](repeating: -1, count: Self.directLayers * Self.directExperts)
        self.slotToKey = Array(repeating: nil, count: capacity)
        self.lruPrev = [Int32](repeating: -1, count: capacity)
        self.lruNext = [Int32](repeating: -1, count: capacity)
        self.freeSlots = (0..<capacity).reversed().map(Int32.init)
        self.slotHitCount = [UInt8](repeating: 0, count: capacity)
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
    private func unlink(_ s: Int32) {
        let i = Int(s)
        let p = lruPrev[i]
        let n = lruNext[i]
        if p >= 0 { lruNext[Int(p)] = n } else { lruHead = n }
        if n >= 0 { lruPrev[Int(n)] = p } else { lruTail = p }
        lruPrev[i] = -1
        lruNext[i] = -1
    }

    @inline(__always)
    private func appendTail(_ s: Int32) {
        let i = Int(s)
        lruPrev[i] = lruTail
        lruNext[i] = -1
        if lruTail >= 0 {
            lruNext[Int(lruTail)] = s
        } else {
            lruHead = s
        }
        lruTail = s
    }

    @inline(__always)
    private func insertAt(_ s: Int32, prev p: Int32, next n: Int32) {
        let i = Int(s)
        lruPrev[i] = p
        lruNext[i] = n
        if p >= 0 { lruNext[Int(p)] = s } else { lruHead = s }
        if n >= 0 { lruPrev[Int(n)] = s } else { lruTail = s }
    }

    private func accessInternal(_ key: ExpertKey, undoLog: inout [CacheUndoOp]?) -> CacheLookupResult {
        let existing = lookupSlot(key)
        if existing >= 0 {
            hits &+= 1
            if Self.lfuShieldEnabled && slotHitCount[Int(existing)] < 3 {
                slotHitCount[Int(existing)] &+= 1
            }
            if existing != lruTail {
                let oldP = lruPrev[Int(existing)]
                let oldN = lruNext[Int(existing)]
                unlink(existing)
                appendTail(existing)
                undoLog?.append(.hit(slot: existing, oldPrev: oldP, oldNext: oldN))
            }
            return CacheLookupResult(slotIndex: Int(existing), isHit: true)
        }

        misses &+= 1
        let slot: Int32
        if let free = freeSlots.popLast() {
            slot = free
            undoLog?.append(.missFromFree(slot: slot, key: key))
        } else {
            var victim = lruHead
            if Self.lfuShieldEnabled {
                var cur = lruHead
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
            unlink(slot)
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
        appendTail(slot)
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

        var evictCursor = lruHead
        for s in plan.slots {
            let key = ExpertKey(layer: plan.layer, expert: s.expertID)
            let existing = lookupSlot(key)
            if existing >= 0 {
                hits &+= 1
                lookups.append(CacheLookupResult(slotIndex: Int(existing), isHit: true))
                continue
            }
            misses &+= 1
            if let free = freeSlots.popLast() {
                slotToKey[Int(free)] = key
                setLookup(key, slot: free)
                appendTail(free)
                layerPinnedSlots.insert(free)
                log?.append(.missFromFree(slot: free, key: key))
                lookups.append(CacheLookupResult(slotIndex: Int(free), isHit: false))
                continue
            }
            // Find oldest unpinned slot in LRU
            while evictCursor >= 0 && layerPinnedSlots.contains(evictCursor) {
                evictCursor = lruNext[Int(evictCursor)]
            }
            let victim = evictCursor >= 0 ? evictCursor : lruHead
            if evictCursor >= 0 {
                evictCursor = lruNext[Int(evictCursor)]
            }
            unlink(victim)
            if let evicted = slotToKey[Int(victim)] {
                setLookup(evicted, slot: -1)
                log?.append(.missEvicted(slot: victim, newKey: key, evictedKey: evicted))
            } else {
                log?.append(.missFromFree(slot: victim, key: key))
            }
            slotToKey[Int(victim)] = key
            setLookup(key, slot: victim)
            // Insert at LRU head (oldest) so subsequent layers reuse these ~100 victim slots
            // instead of sweeping through the entire 3,740-slot hot decode working set!
            insertAt(victim, prev: -1, next: lruHead)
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
                unlink(s)
                insertAt(s, prev: oldP, next: oldN)
            case .missFromFree(let s, let key):
                unlink(s)
                setLookup(key, slot: -1)
                slotToKey[Int(s)] = nil
                freeSlots.append(s)
            case .missEvicted(let s, let newKey, let evictedKey):
                unlink(s)
                setLookup(newKey, slot: -1)
                slotToKey[Int(s)] = evictedKey
                setLookup(evictedKey, slot: s)
                insertAt(s, prev: -1, next: lruHead)
            }
        }
        hits = reservation.oldHits
        misses = reservation.oldMisses
    }

    public func captureFullState() -> SynchronizedGlobalExpertCacheState {
        var k2s: [ExpertKey: Int] = [:]
        k2s.reserveCapacity(capacity)
        for (idx, k) in slotToKey.enumerated() {
            if let k { k2s[k] = idx }
        }
        var order: [Int] = []
        order.reserveCapacity(capacity)
        var cur = lruHead
        while cur >= 0 {
            order.append(Int(cur))
            cur = lruNext[Int(cur)]
        }
        return SynchronizedGlobalExpertCacheState(
            capacity: capacity, keyToSlot: k2s, slotToKey: slotToKey,
            lruOrder: order, freeSlots: freeSlots.map(Int.init), hits: hits, misses: misses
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
    }

    public func restoreFullState(from saved: SynchronizedGlobalExpertCacheState) throws {
        try validateFullState(saved)
        for i in 0..<directLookup.count { directLookup[i] = -1 }
        overflowKeyToSlot.removeAll(keepingCapacity: true)
        slotToKey = saved.slotToKey
        for (k, s) in saved.keyToSlot {
            setLookup(k, slot: Int32(s))
        }
        for i in 0..<capacity { lruPrev[i] = -1; lruNext[i] = -1 }
        lruHead = -1
        lruTail = -1
        for s in saved.lruOrder {
            appendTail(Int32(s))
        }
        freeSlots = saved.freeSlots.map(Int32.init)
        hits = saved.hits
        misses = saved.misses
    }

    /// Deterministic snapshot of `(slotIndex, key)` for cross-rank drift verification in tests.
    public var snapshot: [ExpertKey?] { slotToKey }
}
