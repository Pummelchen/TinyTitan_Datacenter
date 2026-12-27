import Foundation

/// Persistent expert hotness recorder (cache idea #4).
///
/// Counts are decayed token-frequency scores (prefill unions are down-weighted vs decode tokens),
/// persisted with their real ratios, and never used to displace router-based prewarm priors at boot;
/// they only inform slot weighting and future eviction priors. The monitor metric counts actual L1
/// residency of routed experts when callers supply `l1Hits`.
public final class TTDDExpertHotness: @unchecked Sendable {
    public static let shared = TTDDExpertHotness()

    private struct PersistedWire: Codable {
        let version: Int
        let decidedAt: Double
        let halfLifeSeconds: Double
        let blocks: [String: [String: Double]]
    }

    private let lock = NSLock()
    private var counts: [Int: [Int: Double]] = [:]
    private var seeded: [Int: Set<Int>] = [:]
    private var pendingHits: UInt64 = 0
    private var pendingMisses: UInt64 = 0
    private var lastDecay = Date()
    private var lastFlush = Date()
    private var activated = false
    private var flushQueued = false
    private let flushQueue = DispatchQueue(label: "ttdd.expertHotness.flush", qos: .utility)
    private let maxExpertsPerBlock = 64
    private let halfLifeSeconds: Double = 30 * 60
    /// Minimum elapsed seconds between full `counts` dictionary decay sweeps on the hot `record()`
    /// inference path (`5 s` on a `1,800 s` half-life is `< 0.2%` decay delta, avoiding ~38 full
    /// dictionary rebuilds/s across 480 decode MoE records/s!). `flush()` and `blockWeights()`
    /// apply exact continuous decay on demand.
    private static let minRecordDecayIntervalSeconds: TimeInterval = 5.0

    init() {}

    private var cacheKey: String {
        "hotness-v2|\(TTDDCacheKey.fingerprint())"
    }

    private func decayLocked(now: Date = Date(), force: Bool = false) {
        let elapsed = now.timeIntervalSince(lastDecay)
        guard elapsed > 0 else { return }
        if !force, elapsed < Self.minRecordDecayIntervalSeconds {
            return
        }
        let factor = pow(0.5, elapsed / halfLifeSeconds)
        if factor < 0.999999 {
            for (block, map) in counts {
                var updated: [Int: Double] = [:]
                updated.reserveCapacity(map.count)
                for (expert, value) in map {
                    let decayed = value * factor
                    if decayed >= 0.01 { updated[expert] = decayed }
                }
                counts[block] = updated
            }
        }
        lastDecay = now
    }

    /// Loads persisted decayed counts (or legacy ID lists) and returns ordered per-block seeds.
    /// The backend must not prepend these over router priors; it may use `blockWeights()` for sizing.
    public func activateSeeds(cache: TTDDCacheStore = .shared) -> [Int: [Int]] {
        lock.lock()
        defer { lock.unlock() }
        if activated {
            return topSeedsLocked()
        }
        activated = true
        lastDecay = Date()
        if let data = cache.fetchData(.expertHotness, key: cacheKey) {
            let decoder = JSONDecoder()
            if let wire = try? decoder.decode(PersistedWire.self, from: data) {
                for (blockString, map) in wire.blocks {
                    guard let block = Int(blockString) else { continue }
                    var blockMap: [Int: Double] = [:]
                    for (expertString, value) in map {
                        guard let expert = Int(expertString), value > 0 else { continue }
                        blockMap[expert] = value
                    }
                    counts[block] = blockMap
                }
            } else if let legacy = try? decoder.decode([String: [Int]].self, from: data) {
                for (blockString, ids) in legacy {
                    guard let block = Int(blockString) else { continue }
                    var blockMap: [Int: Double] = [:]
                    // Legacy entries discarded counts: decode only as relative ordering, never as
                    // inflated synthetic weights that would dominate fresh observations.
                    let total = Double(max(1, ids.count))
                    for (idx, id) in ids.enumerated() {
                        blockMap[id] = max(0.01, (total - Double(idx)) / total)
                    }
                    counts[block] = blockMap
                }
            }
        }
        var seeds: [Int: [Int]] = [:]
        for (block, ids) in topSeedsLocked() {
            seeds[block] = ids
            seeded[block] = Set(ids)
        }
        return seeds
    }

    /// Records routed experts. `l1Hits` is the number of those experts already resident in L1;
    /// when omitted the legacy seed-coverage approximation is used (used by unit tests only).
    public func record(
        block: Int,
        expertIDs: [Int],
        weight: Double = 1.0,
        l1Hits: Int? = nil
    ) {
        guard !expertIDs.isEmpty else { return }
        lock.lock()
        let now = Date()
        decayLocked(now: now, force: false)
        var hits: UInt64 = 0
        var misses: UInt64 = 0
        var map = counts[block] ?? [:]
        if let l1Hits {
            let clamped = min(max(0, l1Hits), expertIDs.count)
            hits = UInt64(clamped)
            misses = UInt64(expertIDs.count - clamped)
        } else {
            let seed = seeded[block]
            for expert in expertIDs {
                if seed?.contains(expert) == true {
                    hits += 1
                } else {
                    misses += 1
                }
            }
        }
        let delta = max(0.0, weight)
        for expert in expertIDs {
            map[expert, default: 0] += delta
        }
        counts[block] = map
        pendingHits &+= hits
        pendingMisses &+= misses
        if now.timeIntervalSince(lastFlush) >= 2.0 {
            decayLocked(now: now, force: true)
            scheduleAsyncFlushLocked(cache: .shared)
        }
        lock.unlock()
    }

    public func flush(cache: TTDDCacheStore = .shared) {
        lock.lock()
        defer { lock.unlock() }
        flushLocked(cache: cache)
    }

    /// Per-block aggregate decayed hotness used to bias expert-cache slot allocation.
    public func blockWeights() -> [Int: Double] {
        lock.lock()
        defer { lock.unlock() }
        decayLocked(force: true)
        var result: [Int: Double] = [:]
        for (block, map) in counts where !map.isEmpty {
            var total = 0.0
            for value in map.values { total += value }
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

    private static func encodeWire(
        counts: [Int: [Int: Double]], decidedAt: Double, halfLifeSeconds: Double
    ) -> Data? {
        var blocks: [String: [String: Double]] = [:]
        for (block, map) in counts where !map.isEmpty {
            var wireMap: [String: Double] = [:]
            for (expert, value) in map where value > 0 {
                wireMap[String(expert)] = value
            }
            if !wireMap.isEmpty { blocks[String(block)] = wireMap }
        }
        let wire = PersistedWire(
            version: 2, decidedAt: decidedAt,
            halfLifeSeconds: halfLifeSeconds, blocks: blocks)
        return try? JSONEncoder().encode(wire)
    }

    private func encodeCurrentLocked() -> Data? {
        Self.encodeWire(
            counts: counts, decidedAt: Date().timeIntervalSince1970,
            halfLifeSeconds: halfLifeSeconds)
    }

    private func scheduleAsyncFlushLocked(cache: TTDDCacheStore) {
        guard !flushQueued else { return }
        flushQueued = true
        lastFlush = Date()
        let hits = pendingHits
        let misses = pendingMisses
        pendingHits = 0
        pendingMisses = 0
        // Copy-on-write dictionary snapshot; JSON encoding happens off the inference thread.
        let countsSnapshot = counts
        let decidedAt = Date().timeIntervalSince1970
        let halfLife = halfLifeSeconds
        let key = cacheKey
        flushQueue.async { [weak self] in
            if hits > 0 { cache.recordHits(.expertHotness, count: hits) }
            if misses > 0 { cache.recordMisses(.expertHotness, count: misses) }
            if let encoded = Self.encodeWire(
                counts: countsSnapshot, decidedAt: decidedAt, halfLifeSeconds: halfLife)
            {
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
        decayLocked(force: true)
        if pendingHits > 0 {
            cache.recordHits(.expertHotness, count: pendingHits)
            pendingHits = 0
        }
        if pendingMisses > 0 {
            cache.recordMisses(.expertHotness, count: pendingMisses)
            pendingMisses = 0
        }
        if let data = encodeCurrentLocked() {
            cache.putData(
                .expertHotness, key: cacheKey, data: data, ttlSeconds: 30 * 24 * 3600,
                recordEntryMetrics: true)
        }
        lastFlush = Date()
    }
}
