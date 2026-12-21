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

    public func reset() {
        count = 0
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
