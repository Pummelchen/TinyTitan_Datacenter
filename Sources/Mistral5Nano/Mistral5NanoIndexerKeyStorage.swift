import Foundation
import Metal
import MetalBackend
import Package

/// Growable BF16 indexer-key cache held in one Metal buffer.
public final class Mistral5NanoIndexerKeyStorage {
    private let device: MTLDevice
    private let context: MetalContext?
    public let maximumRows: Int
    private var capacity: Int
    private var buffer: MTLBuffer
    public private(set) var count = 0

    public init(
        device: MTLDevice, maximumRows: Int,
        initialCapacity: Int = 1024,
        context: MetalContext? = nil
    ) throws {
        guard maximumRows > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key capacity must be positive")
        }
        self.device = device
        self.context = context
        self.maximumRows = maximumRows
        self.capacity = min(max(1, initialCapacity), maximumRows)
        if let context {
            self.buffer = try context.makeSharedBuffer(
                byteCount: capacity * 128 * 2, pinResident: false, allowHeap: false)
        } else {
            guard let buffer = device.makeBuffer(
                length: capacity * 128 * 2, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate indexer key buffer")
            }
            self.buffer = buffer
        }
    }

    public var bf16Buffer: MTLBuffer {
        buffer
    }

    public func reserveSlot() throws -> Int {
        guard count < maximumRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key cache reached its row limit")
        }
        if count == capacity {
            let next = min(maximumRows, capacity * 2)
            let grown: MTLBuffer
            if let context {
                let fresh = try context.makeSharedBuffer(
                    byteCount: next * 128 * 2, pinResident: false, allowHeap: false)
                grown = fresh
            } else {
                guard let raw = device.makeBuffer(
                    length: next * 128 * 2, options: .storageModeShared)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "cannot grow indexer key buffer")
                }
                grown = raw
            }
            memcpy(grown.contents(), buffer.contents(), count * 128 * 2)
            buffer = grown
            capacity = next
        }
        let row = count
        count += 1
        return row
    }

    public func append(_ key: [Float]) throws {
        guard key.count == 128 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key must have 128 values")
        }
        let bits = key.map { BF16.fromFloat($0) }
        try bits.withUnsafeBytes { raw in
            try appendBF16(Data(raw))
        }
    }

    public func appendBF16(_ keyBF16: Data) throws {
        guard keyBF16.count == 128 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key must have 128 BF16 values")
        }
        if count == maximumRows {
            throw Mistral5NanoMetalError.invalidBuffer(
                "indexer key cache reached its row limit")
        }
        if count == capacity {
            let next = min(maximumRows, capacity * 2)
            let grown: MTLBuffer
            if let context {
                let fresh = try context.makeSharedBuffer(
                    byteCount: next * 128 * 2, pinResident: false, allowHeap: false)
                grown = fresh
            } else {
                guard let raw = device.makeBuffer(
                    length: next * 128 * 2, options: .storageModeShared)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "cannot grow indexer key buffer")
                }
                grown = raw
            }
            memcpy(
                grown.contents(), buffer.contents(), count * 128 * 2)
            buffer = grown
            capacity = next
        }
        keyBF16.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(
                buffer.contents().advanced(by: count * 128 * 2),
                base, 128 * 2)
        }
        count += 1
    }

    public func captureFirstRows(_ rowCount: Int) -> [UInt16]? {
        guard rowCount >= 0, rowCount <= count else { return nil }
        let elemCount = rowCount * 128
        let ptr = buffer.contents().bindMemory(to: UInt16.self, capacity: max(1, elemCount))
        return Array(UnsafeBufferPointer(start: ptr, count: elemCount))
    }

    public func restoreFirstRows(_ data: [UInt16], rowCount: Int) throws {
        guard rowCount >= 0, rowCount <= maximumRows, data.count == rowCount * 128 else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid indexer key first-rows snapshot")
        }
        if capacity < rowCount {
            var next = max(1, capacity)
            while next < rowCount { next = min(maximumRows, next * 2) }
            if let context {
                self.buffer = try context.makeSharedBuffer(
                    byteCount: next * 128 * 2, pinResident: false, allowHeap: false)
            } else {
                guard let grown = device.makeBuffer(
                    length: next * 128 * 2, options: .storageModeShared)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("cannot grow indexer key buffer for restore")
                }
                self.buffer = grown
            }
            self.capacity = next
        }
        if rowCount > 0 {
            data.withUnsafeBytes { raw in
                if let base = raw.baseAddress {
                    memcpy(buffer.contents(), base, rowCount * 128 * 2)
                }
            }
        }
        self.count = rowCount
    }

    public func reset() {
        count = 0
    }

    /// Truncates `count` in `O(1)` (`0` bytes copied!) for prefix-cache restore and MTP v2 speculative rollback.
    public func rewind(to newCount: Int) throws {
        guard newCount >= 0, newCount <= count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key rewind count \(newCount) (current \(count))")
        }
        count = newCount
    }

    /// Resets `count = 0` and trims any oversized demand-grown `MTLBuffer` back down to `baselineRows`
    /// (`default 1,024` owned rows/rank = `4,096` global tokens = `256 KiB/block`) when a long-context
    /// session slot closes (`Phase 2 Milestone M1.1`), keeping 4-slot `IOGPU` strictly bounded!
    public func resetAndTrim(baselineRows: Int = 1_024) throws {
        count = 0
        let targetCap = min(max(1, baselineRows), maximumRows)
        guard capacity > targetCap else { return }
        if let context {
            self.buffer = try context.makeSharedBuffer(
                byteCount: targetCap * 128 * 2, pinResident: false, allowHeap: false)
        } else {
            guard let shrunk = device.makeBuffer(
                length: targetCap * 128 * 2, options: .storageModeShared)
            else {
                throw Mistral5NanoMetalError.invalidBuffer("cannot trim indexer key buffer")
            }
            self.buffer = shrunk
        }
        self.capacity = targetCap
    }

    /// Clones the first `rowCount` BF16 indexer keys from `source` into this slot's storage (`Phase 2 Milestone M1.2`).
    public func clonePrefix(from source: Mistral5NanoIndexerKeyStorage, rowCount: Int) throws {
        if source === self {
            try rewind(to: rowCount)
            return
        }
        guard rowCount >= 0, rowCount <= min(maximumRows, source.count) else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key clonePrefix count \(rowCount)")
        }
        if capacity < rowCount {
            var next = max(1, capacity)
            while next < rowCount { next = min(maximumRows, next * 2) }
            if let context {
                self.buffer = try context.makeSharedBuffer(
                    byteCount: next * 128 * 2, pinResident: false, allowHeap: false)
            } else {
                guard let grown = device.makeBuffer(
                    length: next * 128 * 2, options: .storageModeShared)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer("cannot grow indexer key buffer for clonePrefix")
                }
                self.buffer = grown
            }
            self.capacity = next
        }
        if rowCount > 0 {
            memcpy(buffer.contents(), source.buffer.contents(), rowCount * 128 * 2)
        }
        self.count = rowCount
    }

    public func snapshotRows() -> (data: Data, count: Int) {
        (Data(bytes: buffer.contents(), count: count * 128 * 2), count)
    }

    public func restoreRows(_ data: Data, count: Int) throws {
        guard count >= 0, count <= maximumRows,
            data.count == count * 128 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid indexer key snapshot")
        }
        while self.count < count { _ = try reserveSlot() }
        self.count = count
        if count > 0 {
            data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                memcpy(
                    buffer.contents(), base,
                    count * 128 * 2)
            }
        }
    }
}
