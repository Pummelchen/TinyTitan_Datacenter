import Foundation
import TTDDCore
import TTDDPackage

public struct ExpertKey: Hashable, Sendable {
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

    /// Deterministic snapshot of `(slotIndex, key)` for cross-rank drift verification in tests.
    public var snapshot: [ExpertKey?] { slotToKey }
}
