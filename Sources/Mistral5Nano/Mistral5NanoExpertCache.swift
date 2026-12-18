import Foundation
import Package

/// Per-block LRU cache for routed-expert records.
///
/// A record is roughly 835 KB, so the cache is intentionally bounded. The
/// provider is typically `Mistral5NanoPackageReader.readExpertRecord`.
public final class Mistral5NanoExpertRecordCache {
    public typealias Provider = (Int, Int) throws -> Data

    private struct BlockState {
        var records: [Int: Data] = [:]
        var order: [Int] = []
    }

    public let capacityPerBlock: Int
    private let provider: Provider
    private let lock = NSLock()
    private var blocks: [Int: BlockState] = [:]

    public init(
        capacityPerBlock: Int = 16,
        provider: @escaping Provider
    ) {
        self.capacityPerBlock = max(1, capacityPerBlock)
        self.provider = provider
    }

    public convenience init(
        reader: Mistral5NanoPackageReader,
        kind: Mistral5NanoExpertKind = .routed,
        capacityPerBlock: Int = 16
    ) {
        self.init(capacityPerBlock: capacityPerBlock) { block, expert in
            try reader.readExpertRecord(
                kind: kind, block: block, expert: expert)
        }
    }

    public var cachedRecordCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return blocks.values.reduce(0) { $0 + $1.records.count }
    }

    public func clear() {
        lock.lock()
        blocks.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    public func record(block: Int, expert: Int) throws -> Data {
        lock.lock()
        var state = blocks[block] ?? BlockState()
        if let cached = state.records[expert] {
            state.order.removeAll { $0 == expert }
            state.order.append(expert)
            blocks[block] = state
            lock.unlock()
            return cached
        }
        lock.unlock()
        let data = try provider(block, expert)
        lock.lock()
        defer { lock.unlock() }
        state = blocks[block] ?? BlockState()
        if let cached = state.records[expert] {
            state.order.removeAll { $0 == expert }
            state.order.append(expert)
            blocks[block] = state
            return cached
        }
        state.records[expert] = data
        state.order.append(expert)
        if state.order.count > capacityPerBlock {
            let evicted = state.order.removeFirst()
            state.records.removeValue(forKey: evicted)
        }
        blocks[block] = state
        return data
    }
}
