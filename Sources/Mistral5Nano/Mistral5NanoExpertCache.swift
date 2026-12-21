import Foundation
import Package

/// Per-block LRU cache for routed-expert records.
///
/// A record is roughly 835 KB, so the cache is intentionally bounded. The
/// provider is typically `Mistral5NanoPackageReader.readExpertRecord`.
public struct Mistral5NanoExpertCacheStatistics: Sendable {
    public let hits: Int
    public let misses: Int

    public init(hits: Int, misses: Int) {
        self.hits = hits
        self.misses = misses
    }
}

public final class Mistral5NanoExpertRecordCache {
    public typealias Provider = (Int, Int) throws -> Data

    private final class BlockState {
        var records: [Int: Data] = [:]
        var order: [Int] = []
    }

    public let capacityPerBlock: Int
    private let provider: Provider
    private let lock = NSLock()
    private var blocks: [Int: BlockState] = [:]
    private var hits = 0
    private var misses = 0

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

    public var statistics: Mistral5NanoExpertCacheStatistics {
        lock.lock()
        defer { lock.unlock() }
        return Mistral5NanoExpertCacheStatistics(hits: hits, misses: misses)
    }

    public func clear() {
        lock.lock()
        blocks.removeAll(keepingCapacity: true)
        lock.unlock()
    }

    public func record(block: Int, expert: Int) throws -> Data {
        lock.lock()
        let state = blocks[block] ?? {
            let created = BlockState()
            blocks[block] = created
            return created
        }()
        if let cached = state.records[expert] {
            hits += 1
            state.order.removeAll { $0 == expert }
            state.order.append(expert)
            lock.unlock()
            return cached
        }
        misses += 1
        lock.unlock()
        let data = try provider(block, expert)
        lock.lock()
        let current = blocks[block] ?? {
            let created = BlockState()
            blocks[block] = created
            return created
        }()
        if let cached = current.records[expert] {
            current.order.removeAll { $0 == expert }
            current.order.append(expert)
            lock.unlock()
            return cached
        }
        current.records[expert] = data
        current.order.append(expert)
        if current.order.count > capacityPerBlock {
            let evicted = current.order.removeFirst()
            current.records.removeValue(forKey: evicted)
        }
        lock.unlock()
        return data
    }
}
