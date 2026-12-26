import Foundation

/// Persistent expert hotness / LRU seed recorder (cache idea #4).
/// Aggregates routed expert usage per MoE block, persists the top expert IDs into SQLite,
/// and reports hits/misses against the seeded hot set for the monitor cache page.
public final class TTDDExpertHotness: @unchecked Sendable {
    public static let shared = TTDDExpertHotness()

    private let lock = NSLock()
    private var counts: [Int: [Int: Int]] = [:]
    private var seeded: [Int: Set<Int>] = [:]
    private var pendingHits: UInt64 = 0
    private var pendingMisses: UInt64 = 0
    private var lastFlush = Date()
    private var activated = false
    private var flushQueued = false
    private let flushQueue = DispatchQueue(label: "ttdd.expertHotness.flush", qos: .utility)
    private let maxExpertsPerBlock = 64

    init() {}

    private var cacheKey: String {
        "hotness-v1|\(TTDDCacheKey.fingerprint())"
    }

    /// Loads persisted hot experts and marks them as the seeded set. Returns block -> ordered expert IDs
    /// so the backend can prepend them to its startup prewarm priors.
    public func activateSeeds(cache: TTDDCacheStore = .shared) -> [Int: [Int]] {
        lock.lock()
        defer { lock.unlock() }
        if activated {
            return topSeedsLocked()
        }
        activated = true
        if let data = cache.fetchData(.expertHotness, key: cacheKey),
            let wire = try? JSONDecoder().decode([String: [Int]].self, from: data)
        {
            for (blockString, ids) in wire {
                guard let block = Int(blockString) else { continue }
                var map = counts[block] ?? [:]
                for (idx, id) in ids.enumerated() {
                    map[id, default: 0] += max(1, 64 - idx)
                }
                counts[block] = map
            }
        }
        var seeds: [Int: [Int]] = [:]
        for (block, ids) in topSeedsLocked() {
            seeds[block] = ids
            seeded[block] = Set(ids)
        }
        return seeds
    }

    public func record(block: Int, expertIDs: [Int]) {
        guard !expertIDs.isEmpty else { return }
        lock.lock()
        var hits: UInt64 = 0
        var misses: UInt64 = 0
        var map = counts[block] ?? [:]
        let seed = seeded[block]
        for expert in expertIDs {
            map[expert, default: 0] += 1
            if seed?.contains(expert) == true {
                hits += 1
            } else {
                misses += 1
            }
        }
        counts[block] = map
        pendingHits &+= hits
        pendingMisses &+= misses
        if Date().timeIntervalSince(lastFlush) >= 2.0 {
            scheduleAsyncFlushLocked(cache: .shared)
        }
        lock.unlock()
    }

    public func flush(cache: TTDDCacheStore = .shared) {
        lock.lock()
        defer { lock.unlock() }
        flushLocked(cache: cache)
    }

    /// Per-block aggregate hotness counts used to bias startup expert-cache slot allocation
    /// toward skewed/skewed MoE layers.
    public func blockWeights() -> [Int: Double] {
        lock.lock()
        defer { lock.unlock() }
        var result: [Int: Double] = [:]
        for (block, map) in counts where !map.isEmpty {
            var total = 0.0
            for value in map.values { total += Double(value) }
            result[block] = total
        }
        return result
    }

    private func topSeedsLocked() -> [Int: [Int]] {
        var result: [Int: [Int]] = [:]
        for (block, map) in counts where !map.isEmpty {
            let ordered = map.sorted {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.key < $1.key
            }
            result[block] = ordered.prefix(maxExpertsPerBlock).map(\.key)
        }
        return result
    }

    private func scheduleAsyncFlushLocked(cache: TTDDCacheStore) {
        guard !flushQueued else { return }
        flushQueued = true
        lastFlush = Date()
        let hits = pendingHits
        let misses = pendingMisses
        pendingHits = 0
        pendingMisses = 0
        var wire: [String: [Int]] = [:]
        for (block, ids) in topSeedsLocked() {
            wire[String(block)] = ids
        }
        let encoded = try? JSONEncoder().encode(wire)
        let key = cacheKey
        flushQueue.async { [weak self] in
            if hits > 0 { cache.recordHits(.expertHotness, count: hits) }
            if misses > 0 { cache.recordMisses(.expertHotness, count: misses) }
            if let encoded {
                cache.putData(
                    .expertHotness, key: key, data: encoded,
                    ttlSeconds: 30 * 24 * 3600, recordEntryMetrics: true)
            }
            cache.checkpoint()
            guard let self else { return }
            self.lock.lock()
            self.flushQueued = false
            self.lock.unlock()
        }
    }

    private func flushLocked(cache: TTDDCacheStore) {
        if pendingHits > 0 {
            cache.recordHits(.expertHotness, count: pendingHits)
            pendingHits = 0
        }
        if pendingMisses > 0 {
            cache.recordMisses(.expertHotness, count: pendingMisses)
            pendingMisses = 0
        }
        var wire: [String: [Int]] = [:]
        for (block, ids) in topSeedsLocked() {
            wire[String(block)] = ids
        }
        if let data = try? JSONEncoder().encode(wire) {
            cache.putData(
                .expertHotness, key: cacheKey, data: data, ttlSeconds: 30 * 24 * 3600,
                recordEntryMetrics: true)
        }
        lastFlush = Date()
    }
}
