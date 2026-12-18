import Foundation
import Metal
import MetalBackend
import Package

/// Global LRU cache of preallocated Metal record buffers.
public final class Mistral5NanoExpertSlotCache: @unchecked Sendable {
    public struct Statistics: Sendable {
        public let hits: Int
        public let misses: Int
    }

    private final class Slot {
        let buffer: MTLBuffer
        var key: Int64 = -1
        init(buffer: MTLBuffer) { self.buffer = buffer }
    }

    private let capacity: Int
    private let reader: Mistral5NanoPackageReader
    private let recordBytes: Int
    private let device: MTLDevice
    private let lock = NSLock()
    private var slots: [Slot] = []
    private var freeSlots: [Int] = []
    private var previous: [Int] = []
    private var next: [Int] = []
    private var head = -1
    private var tail = -1
    private var keyToSlot: [Int64: Int] = [:]
    private var hits = 0
    private var misses = 0

    public init(reader: Mistral5NanoPackageReader, capacity: Int) throws {
        self.reader = reader
        self.capacity = max(1, capacity)
        self.recordBytes = Int(Mistral5NanoLayout.expertRecordBytes)
        let context = try MetalContext()
        self.device = context.device
        self.slots.reserveCapacity(self.capacity)
        self.freeSlots = Array((0..<self.capacity).reversed())
        self.previous = Array(repeating: -1, count: self.capacity)
        self.next = Array(repeating: -1, count: self.capacity)
        for _ in 0..<self.capacity {
            guard let buffer = context.device.makeBuffer(
                length: recordBytes, options: .storageModeShared)
            else {
                throw NSError(
                    domain: "Mistral5NanoExpertSlotCache", code: 1,
                    userInfo: [NSLocalizedDescriptionKey: "cannot allocate expert slot"])
            }
            slots.append(Slot(buffer: buffer))
        }
    }

    public var cachedRecordCount: Int {
        lock.lock(); defer { lock.unlock() }
        return keyToSlot.count
    }

    public var statistics: Statistics {
        lock.lock(); defer { lock.unlock() }
        return Statistics(hits: hits, misses: misses)
    }

    public func clear() {
        lock.lock(); defer { lock.unlock() }
        keyToSlot.removeAll()
        previous = Array(repeating: -1, count: capacity)
        next = Array(repeating: -1, count: capacity)
        head = -1
        tail = -1
        freeSlots = Array((0..<capacity).reversed())
    }

    private func removeFromLRU(_ index: Int) {
        let p = previous[index]
        let n = next[index]
        if p >= 0 { next[p] = n } else { head = n }
        if n >= 0 { previous[n] = p } else { tail = p }
        previous[index] = -1
        next[index] = -1
    }

    private func appendToLRU(_ index: Int) {
        previous[index] = tail
        next[index] = -1
        if tail >= 0 { next[tail] = index } else { head = index }
        tail = index
    }

    private func key(block: Int, expert: Int) -> Int64 {
        (Int64(block) << 32) | Int64(UInt32(truncatingIfNeeded: expert))
    }

    private func data(for slot: Slot) -> Data {
        let pointer = slot.buffer.contents()
        return Data(
            bytesNoCopy: pointer, count: recordBytes,
            deallocator: .custom { _, _ in })
    }

    public func record(block: Int, expert: Int) throws -> Data {
        let wanted = key(block: block, expert: expert)
        lock.lock()
        if let index = keyToSlot[wanted] {
            hits += 1
            removeFromLRU(index)
            appendToLRU(index)
            let buffer = slots[index].buffer
            lock.unlock()
            return data(for: Slot(buffer: buffer))
        }
        misses += 1
        let index: Int
        if let free = freeSlots.popLast() {
            index = free
        } else {
            index = head
            removeFromLRU(index)
            let evicted = slots[index]
            if evicted.key >= 0 {
                keyToSlot.removeValue(forKey: evicted.key)
                Mistral5NanoExpertBufferRegistry.shared.unregister(
                    address: Int(bitPattern: evicted.buffer.contents()))
            }
        }
        let slot = slots[index]
        slot.key = wanted
        keyToSlot[wanted] = index
        appendToLRU(index)
        let buffer = slot.buffer
        lock.unlock()
        try reader.readExpertRecordInto(
            kind: .routed, block: block, expert: expert,
            destination: buffer.contents(), length: recordBytes)
        Mistral5NanoExpertBufferRegistry.shared.register(
            address: Int(bitPattern: buffer.contents()), buffer: buffer)
        return data(for: slot)
    }
}

/// Lets the expert kernel reuse a slot's preallocated MTLBuffer instead of
/// creating a no-copy wrapper for every record use.
public final class Mistral5NanoExpertBufferRegistry: @unchecked Sendable {
    public static let shared = Mistral5NanoExpertBufferRegistry()
    private let lock = NSLock()
    private var buffers: [Int: MTLBuffer] = [:]

    public func register(address: Int, buffer: MTLBuffer) {
        lock.lock(); buffers[address] = buffer; lock.unlock()
    }

    public func unregister(address: Int) {
        lock.lock(); buffers.removeValue(forKey: address); lock.unlock()
    }

    public func buffer(address: Int, length: Int) -> MTLBuffer? {
        lock.lock(); defer { lock.unlock() }
        guard let buffer = buffers[address], buffer.length == length else { return nil }
        return buffer
    }
}
