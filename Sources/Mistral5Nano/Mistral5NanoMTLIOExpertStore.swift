import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoMTLIOBatch: @unchecked Sendable {
    public let buffers: [MTLBuffer]
    public let event: MTLSharedEvent?
    public let eventValue: UInt64
}

/// Persistent private-slot expert store backed by MTLIO. Cache hits return
/// preloaded private buffers with no event wait; misses issue one MTLIO command
/// for the block's records and signal a shared event consumed by the GPU expert
/// kernel.
public final class Mistral5NanoMTLIOExpertStore: @unchecked Sendable {
    private struct Key: Hashable {
        let block: Int
        let expert: Int
    }

    private let reader: Mistral5NanoPackageReader
    private let device: MTLDevice
    private let ioQueue: MTLIOCommandQueue
    private let event: MTLSharedEvent
    private let capacityPerBlock: Int
    private let lock = NSLock()
    private var handles: [URL: MTLIOFileHandle] = [:]
    private var cache: [Key: MTLBuffer] = [:]
    private var order: [Int: [Int]] = [:]
    private var nextEventValue: UInt64 = 1
    private var pending: [MTLIOCommandBuffer] = []

    public init(
        reader: Mistral5NanoPackageReader, context: MetalContext,
        capacityPerBlock: Int = 64
    ) throws {
        self.reader = reader
        self.device = context.device
        let descriptor = MTLIOCommandQueueDescriptor()
        descriptor.type = .concurrent
        descriptor.priority = .high
        guard let queue = try? device.makeIOCommandQueue(descriptor: descriptor),
            let event = device.makeSharedEvent()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "MTLIO command queue or shared event unavailable")
        }
        self.ioQueue = queue
        self.event = event
        self.capacityPerBlock = max(1, capacityPerBlock)
    }

    public func load(block: Int, ids: [Int]) throws -> Mistral5NanoMTLIOBatch {
        var buffers: [MTLBuffer] = []
        buffers.reserveCapacity(ids.count)
        var missLocations: [(key: Key, buffer: MTLBuffer, location: (url: URL, offset: UInt64, length: Int))] = []
        lock.lock()
        for expert in ids {
            let key = Key(block: block, expert: expert)
            if let cached = cache[key] {
                buffers.append(cached)
                if var blockOrder = order[block] {
                    blockOrder.removeAll { $0 == expert }
                    blockOrder.append(expert)
                    order[block] = blockOrder
                }
                continue
            }
            guard let buffer = device.makeBuffer(
                length: Int(Mistral5NanoLayout.expertRecordBytes),
                options: .storageModePrivate)
            else {
                lock.unlock()
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate private expert slot")
            }
            buffers.append(buffer)
            missLocations.append((key, buffer, (URL(fileURLWithPath: "/"), 0, 0)))
        }
        lock.unlock()
        guard !missLocations.isEmpty else {
            return Mistral5NanoMTLIOBatch(
                buffers: buffers, event: nil, eventValue: 0)
        }
        var locations: [(url: URL, offset: UInt64, length: Int)] = []
        for item in missLocations {
            locations.append(try reader.expertRecordLocation(
                kind: .routed, block: item.key.block,
                expert: item.key.expert))
        }
        let command = ioQueue.makeCommandBuffer()
        for (index, item) in missLocations.enumerated() {
            let location = locations[index]
            let handle: MTLIOFileHandle
            lock.lock()
            if let cached = handles[location.url] {
                handle = cached
                lock.unlock()
            } else {
                lock.unlock()
                guard let created = try? device.makeIOFileHandle(
                    url: location.url)
                else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "cannot open expert file for MTLIO")
                }
                lock.lock()
                handles[location.url] = created
                lock.unlock()
                handle = created
            }
            command.load(
                item.buffer, offset: 0, size: Int(item.location.length),
                sourceHandle: handle,
                sourceHandleOffset: Int(location.offset))
        }
        lock.lock()
        let value = nextEventValue
        nextEventValue += 1
        for item in missLocations {
            cache[item.key] = item.buffer
            var blockOrder = order[block] ?? []
            blockOrder.append(item.key.expert)
            while blockOrder.count > capacityPerBlock {
                let evicted = blockOrder.removeFirst()
                cache.removeValue(forKey: Key(block: block, expert: evicted))
            }
            order[block] = blockOrder
        }
        command.signalEvent(event, value: value)
        command.commit()
        pending.append(command)
        if pending.count > 64 {
            pending.removeFirst(pending.count - 64)
        }
        lock.unlock()
        return Mistral5NanoMTLIOBatch(
            buffers: buffers, event: event, eventValue: value)
    }
}
