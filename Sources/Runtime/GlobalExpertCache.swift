import Foundation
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

public struct CacheReservation: Sendable {
    public let lookups: [CacheLookupResult]
    fileprivate let keyToSlot: [ExpertKey: Int]
    fileprivate let slotToKey: [ExpertKey?]
    fileprivate let lruOrder: [Int]
    fileprivate let freeSlots: [Int]
    fileprivate let hits: UInt64
    fileprivate let misses: UInt64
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
/// Because all 4 nodes observe the exact same `RoutePlan` sequence, every node maintains
/// an identical slot table with zero cache-coherence traffic.
public final class SynchronizedGlobalExpertCache {
    public let capacity: Int
    private var keyToSlot: [ExpertKey: Int] = [:]
    private var slotToKey: [ExpertKey?]
    private var lruOrder: [Int] = [] // oldest at index 0, newest at end
    private var freeSlots: [Int]

    public private(set) var hits: UInt64 = 0
    public private(set) var misses: UInt64 = 0

    public init(capacity: Int) {
        precondition(capacity > 0, "Cache capacity must be positive")
        self.capacity = capacity
        self.slotToKey = Array(repeating: nil, count: capacity)
        self.freeSlots = Array((0..<capacity).reversed())
        self.keyToSlot.reserveCapacity(capacity)
        self.lruOrder.reserveCapacity(capacity)
    }

    public func access(_ key: ExpertKey) -> CacheLookupResult {
        if let slot = keyToSlot[key] {
            hits &+= 1
            if let idx = lruOrder.firstIndex(of: slot) {
                lruOrder.remove(at: idx)
                lruOrder.append(slot)
            }
            return CacheLookupResult(slotIndex: slot, isHit: true)
        }

        misses &+= 1
        let slot: Int
        if let free = freeSlots.popLast() {
            slot = free
        } else {
            slot = lruOrder.removeFirst()
            if let evicted = slotToKey[slot] {
                keyToSlot.removeValue(forKey: evicted)
            }
        }
        slotToKey[slot] = key
        keyToSlot[key] = slot
        lruOrder.append(slot)
        return CacheLookupResult(slotIndex: slot, isHit: false)
    }

    /// Resolves all top-k slots of a `RoutePlan` in canonical order, returning `(slotIndex, isHit)` per slot.
    public func resolve(plan: RoutePlan) -> [CacheLookupResult] {
        plan.slots.map { access(ExpertKey(layer: plan.layer, expert: $0.expertID)) }
    }

    public func reserve(plan: RoutePlan) -> CacheReservation {
        let reservation = CacheReservation(
            lookups: [], keyToSlot: keyToSlot, slotToKey: slotToKey,
            lruOrder: lruOrder, freeSlots: freeSlots, hits: hits, misses: misses
        )
        let lookups = resolve(plan: plan)
        return CacheReservation(
            lookups: lookups, keyToSlot: reservation.keyToSlot, slotToKey: reservation.slotToKey,
            lruOrder: reservation.lruOrder, freeSlots: reservation.freeSlots,
            hits: reservation.hits, misses: reservation.misses
        )
    }

    public func commit(_ reservation: CacheReservation) {
        _ = reservation
    }

    public func rollback(_ reservation: CacheReservation) {
        keyToSlot = reservation.keyToSlot
        slotToKey = reservation.slotToKey
        lruOrder = reservation.lruOrder
        freeSlots = reservation.freeSlots
        hits = reservation.hits
        misses = reservation.misses
    }

    public func captureFullState() -> SynchronizedGlobalExpertCacheState {
        SynchronizedGlobalExpertCacheState(
            capacity: capacity, keyToSlot: keyToSlot, slotToKey: slotToKey,
            lruOrder: lruOrder, freeSlots: freeSlots, hits: hits, misses: misses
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
        keyToSlot = saved.keyToSlot
        slotToKey = saved.slotToKey
        lruOrder = saved.lruOrder
        freeSlots = saved.freeSlots
        hits = saved.hits
        misses = saved.misses
    }

    /// Deterministic snapshot of `(slotIndex, key)` for cross-rank drift verification in tests.
    public var snapshot: [ExpertKey?] { slotToKey }
}
