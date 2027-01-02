import Darwin
import Foundation

/// Persistent expert hotness recorder (cache idea #4).
///
/// Uses a preallocated flat `64 x 512` `Double` table (`256 KiB` power-of-2 buffer) + `os_unfair_lock`
/// so hot-path decode (`28` MoE blocks/token) never allocates or Copy-on-Write-clones Swift dictionaries,
/// pushes lightweight in-memory hit/miss counters every `2 s` for live `ttdd-monitor` telemetry, and
/// persists decayed scores to SQLite every `60 s` (or on explicit `flush()`) without issuing mid-decode
/// WAL `fsync` checkpoints that contend with cold-expert NVMe `pread`s.
public final class TTDDExpertHotness: @unchecked Sendable {
    public static let shared = TTDDExpertHotness()

    private struct PersistedWire: Codable {
        let version: Int
        let decidedAt: Double
        let halfLifeSeconds: Double
        let blocks: [String: [String: Double]]
    }

    private static let maxBlocks = 64
    private static let maxExpertsPerLayer = 512
    private static let flatTableSize = maxBlocks * maxExpertsPerLayer // 32,768 (256 KiB)
    private static let bitmapWordsPerBlock = maxExpertsPerLayer / 64  // 8 UInt64 words/block

    private var unfairLock = os_unfair_lock_s()
    private var flatCounts = [Double](repeating: 0.0, count: TTDDExpertHotness.flatTableSize)
    private var blockNonEmpty = [Bool](repeating: false, count: TTDDExpertHotness.maxBlocks)
    private var seededBitmap = [UInt64](
        repeating: 0,
        count: TTDDExpertHotness.maxBlocks * TTDDExpertHotness.bitmapWordsPerBlock
    )
    private var pendingHits: UInt64 = 0
    private var pendingMisses: UInt64 = 0
    private var lastDecayTime: TimeInterval = Date().timeIntervalSince1970
    private var lastMetricsPushTime: TimeInterval = Date().timeIntervalSince1970
    private var lastPersistTime: TimeInterval = Date().timeIntervalSince1970
    private var activated = false
    private var persistQueued = false
    private let flushQueue = DispatchQueue(label: "ttdd.expertHotness.flush", qos: .utility)
    private let maxExpertsPerBlock: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_HOTNESS_SEEDS_PER_BLOCK"] ?? "") ?? 64
        return max(1, min(256, raw))
    }()
    private let halfLifeSeconds: Double = 30 * 60
    private static let minRecordDecayIntervalSeconds: TimeInterval = 5.0
    private static let liveMetricsPushIntervalSeconds: TimeInterval = 2.0
    private static let backgroundPersistIntervalSeconds: TimeInterval = 60.0

    init() {}

    private var cacheKey: String {
        "hotness-v2|\(TTDDCacheKey.fingerprint())"
    }

    @inline(__always)
    private func setSeedBitLocked(block: Int, expert: Int) {
        guard block >= 0, block < Self.maxBlocks, expert >= 0, expert < Self.maxExpertsPerLayer else { return }
        let wordIdx = block * Self.bitmapWordsPerBlock + (expert >> 6)
        seededBitmap[wordIdx] |= (UInt64(1) << UInt64(expert & 63))
    }

    @inline(__always)
    private func hasSeedBitLocked(block: Int, expert: Int) -> Bool {
        guard block >= 0, block < Self.maxBlocks, expert >= 0, expert < Self.maxExpertsPerLayer else { return false }
        let wordIdx = block * Self.bitmapWordsPerBlock + (expert >> 6)
        return (seededBitmap[wordIdx] & (UInt64(1) << UInt64(expert & 63))) != 0
    }

    private func decayLocked(now: TimeInterval = Date().timeIntervalSince1970, force: Bool = false) {
        let elapsed = now - lastDecayTime
        guard elapsed > 0 else { return }
        if !force, elapsed < Self.minRecordDecayIntervalSeconds {
            return
        }
        let factor = pow(0.5, elapsed / halfLifeSeconds)
        if factor < 0.999999 {
            for block in 0..<Self.maxBlocks where blockNonEmpty[block] {
                let base = block * Self.maxExpertsPerLayer
                var anyAlive = false
                for e in 0..<Self.maxExpertsPerLayer {
                    let v = flatCounts[base + e]
                    if v > 0 {
                        let decayed = v * factor
                        if decayed >= 0.01 {
                            flatCounts[base + e] = decayed
                            anyAlive = true
                        } else {
                            flatCounts[base + e] = 0.0
                        }
                    }
                }
                blockNonEmpty[block] = anyAlive
            }
        }
        lastDecayTime = now
    }

    /// Loads persisted decayed counts (or legacy ID lists) and returns ordered per-block seeds.
    public func activateSeeds(cache: TTDDCacheStore = .shared) -> [Int: [Int]] {
        os_unfair_lock_lock(&unfairLock)
        if activated {
            let existing = topSeedsLocked()
            os_unfair_lock_unlock(&unfairLock)
            return existing
        }
        activated = true
        let now = Date().timeIntervalSince1970
        lastDecayTime = now
        lastMetricsPushTime = now
        lastPersistTime = now
        os_unfair_lock_unlock(&unfairLock)

        let fetched = cache.fetchData(.expertHotness, key: cacheKey)

        os_unfair_lock_lock(&unfairLock)
        defer { os_unfair_lock_unlock(&unfairLock) }
        var persistedDecidedAt: TimeInterval? = nil
        if let data = fetched {
            let decoder = JSONDecoder()
            if let wire = try? decoder.decode(PersistedWire.self, from: data) {
                persistedDecidedAt = wire.decidedAt
                for (blockString, map) in wire.blocks {
                    guard let block = Int(blockString),
                        block >= 0, block < Self.maxBlocks
                    else { continue }
                    let base = block * Self.maxExpertsPerLayer
                    var any = blockNonEmpty[block]
                    for (expertString, value) in map {
                        guard let expert = Int(expertString),
                            expert >= 0, expert < Self.maxExpertsPerLayer,
                            value > 0
                        else { continue }
                        flatCounts[base + expert] = value
                        any = true
                    }
                    blockNonEmpty[block] = any
                }
            } else if let legacy = try? decoder.decode([String: [Int]].self, from: data) {
                for (blockString, ids) in legacy {
                    guard let block = Int(blockString),
                        block >= 0, block < Self.maxBlocks
                    else { continue }
                    let base = block * Self.maxExpertsPerLayer
                    let total = Double(max(1, ids.count))
                    var any = blockNonEmpty[block]
                    for (idx, id) in ids.enumerated() where id >= 0 && id < Self.maxExpertsPerLayer {
                        flatCounts[base + id] = max(0.01, (total - Double(idx)) / total)
                        any = true
                    }
                    blockNonEmpty[block] = any
                }
            }
        }
        // Recency-gate persisted seeds: decay counts from the persisted
        // `decidedAt` timestamp so stale prompt hotness cannot crowd T1.
        if let decidedAt = persistedDecidedAt, decidedAt.isFinite, decidedAt > 0, decidedAt < now {
            lastDecayTime = decidedAt
            decayLocked(now: now, force: true)
        } else {
            lastDecayTime = now
        }
        for i in 0..<seededBitmap.count { seededBitmap[i] = 0 }
        let seeds = topSeedsLocked()
        for (block, ids) in seeds {
            for id in ids { setSeedBitLocked(block: block, expert: id) }
        }
        return seeds
    }

    /// Zero-allocation hot-path recorder for routed experts.
    public func record(
        block: Int,
        expertIDs: [Int],
        weight: Double = 1.0,
        l1Hits: Int? = nil
    ) {
        guard !expertIDs.isEmpty, block >= 0, block < Self.maxBlocks else { return }
        os_unfair_lock_lock(&unfairLock)
        let now = Date().timeIntervalSince1970
        decayLocked(now: now, force: false)
        var hits: UInt64 = 0
        var misses: UInt64 = 0
        if let l1Hits {
            let clamped = min(max(0, l1Hits), expertIDs.count)
            hits = UInt64(clamped)
            misses = UInt64(expertIDs.count - clamped)
        } else {
            for expert in expertIDs {
                if hasSeedBitLocked(block: block, expert: expert) {
                    hits &+= 1
                } else {
                    misses &+= 1
                }
            }
        }
        let delta = max(0.0, weight)
        if delta > 0 {
            let base = block * Self.maxExpertsPerLayer
            var any = blockNonEmpty[block]
            for expert in expertIDs where expert >= 0 && expert < Self.maxExpertsPerLayer {
                flatCounts[base + expert] += delta
                any = true
            }
            blockNonEmpty[block] = any
        }
        pendingHits &+= hits
        pendingMisses &+= misses

        let needPersist = (now - lastPersistTime) >= Self.backgroundPersistIntervalSeconds
        let needMetricsPush = (now - lastMetricsPushTime) >= Self.liveMetricsPushIntervalSeconds
        if (needPersist || needMetricsPush) && !persistQueued {
            if needPersist {
                decayLocked(now: now, force: true)
            }
            scheduleAsyncPushOrPersistLocked(now: now, persistTable: needPersist, cache: .shared)
        }
        os_unfair_lock_unlock(&unfairLock)
    }

    /// Lock-only hot-path update for engines that call once per MoE layer.
    /// Skips per-call date/decay/metrics work; `flush()` applies decay and
    /// persists the accumulated counts to SQLite in the background/at teardown.
    public func recordFast(block: Int, expertIDs: [Int], weight: Double = 1.0) {
        guard !expertIDs.isEmpty, block >= 0, block < Self.maxBlocks else { return }
        let delta = max(0.0, weight)
        guard delta > 0 else { return }
        os_unfair_lock_lock(&unfairLock)
        let base = block * Self.maxExpertsPerLayer
        var any = blockNonEmpty[block]
        for expert in expertIDs where expert >= 0 && expert < Self.maxExpertsPerLayer {
            flatCounts[base + expert] += delta
            any = true
        }
        blockNonEmpty[block] = any
        os_unfair_lock_unlock(&unfairLock)
    }

    public func flush(cache: TTDDCacheStore = .shared) {
        os_unfair_lock_lock(&unfairLock)
        let now = Date().timeIntervalSince1970
        decayLocked(now: now, force: true)
        let hits = pendingHits
        let misses = pendingMisses
        pendingHits = 0
        pendingMisses = 0
        lastMetricsPushTime = now
        lastPersistTime = now
        let encoded = Self.encodeFlatWire(
            flatCounts: flatCounts,
            blockNonEmpty: blockNonEmpty,
            decidedAt: now,
            halfLifeSeconds: halfLifeSeconds
        )
        os_unfair_lock_unlock(&unfairLock)

        if hits > 0 { cache.recordHits(.expertHotness, count: hits) }
        if misses > 0 { cache.recordMisses(.expertHotness, count: misses) }
        if let encoded {
            cache.putData(
                .expertHotness, key: cacheKey, data: encoded,
                ttlSeconds: 30 * 24 * 3600, recordEntryMetrics: true)
        }
    }

    /// Per-block aggregate decayed hotness used to bias expert-cache slot allocation.
    public func blockWeights() -> [Int: Double] {
        os_unfair_lock_lock(&unfairLock)
        defer { os_unfair_lock_unlock(&unfairLock) }
        decayLocked(force: true)
        var result: [Int: Double] = [:]
        for block in 0..<Self.maxBlocks where blockNonEmpty[block] {
            let base = block * Self.maxExpertsPerLayer
            var total = 0.0
            for e in 0..<Self.maxExpertsPerLayer {
                total += flatCounts[base + e]
            }
            if total > 0 {
                result[block] = total
            }
        }
        return result
    }

    private func topSeedsLocked() -> [Int: [Int]] {
        var result: [Int: [Int]] = [:]
        var pairs: [(expert: Int, value: Double)] = []
        pairs.reserveCapacity(Self.maxExpertsPerLayer)
        for block in 0..<Self.maxBlocks where blockNonEmpty[block] {
            let base = block * Self.maxExpertsPerLayer
            pairs.removeAll(keepingCapacity: true)
            for e in 0..<Self.maxExpertsPerLayer {
                let v = flatCounts[base + e]
                if v > 0 { pairs.append((e, v)) }
            }
            guard !pairs.isEmpty else { continue }
            pairs.sort {
                if $0.value != $1.value { return $0.value > $1.value }
                return $0.expert < $1.expert
            }
            result[block] = pairs.prefix(maxExpertsPerBlock).map(\.expert)
        }
        return result
    }

    private static func encodeFlatWire(
        flatCounts: [Double],
        blockNonEmpty: [Bool],
        decidedAt: Double,
        halfLifeSeconds: Double
    ) -> Data? {
        var blocks: [String: [String: Double]] = [:]
        for block in 0..<maxBlocks where blockNonEmpty[block] {
            let base = block * maxExpertsPerLayer
            var wireMap: [String: Double] = [:]
            for e in 0..<maxExpertsPerLayer {
                let v = flatCounts[base + e]
                if v > 0 { wireMap[String(e)] = v }
            }
            if !wireMap.isEmpty {
                blocks[String(block)] = wireMap
            }
        }
        let wire = PersistedWire(
            version: 2,
            decidedAt: decidedAt,
            halfLifeSeconds: halfLifeSeconds,
            blocks: blocks
        )
        return try? JSONEncoder().encode(wire)
    }

    private func scheduleAsyncPushOrPersistLocked(
        now: TimeInterval,
        persistTable: Bool,
        cache: TTDDCacheStore
    ) {
        persistQueued = true
        lastMetricsPushTime = now
        if persistTable { lastPersistTime = now }
        let hits = pendingHits
        let misses = pendingMisses
        pendingHits = 0
        pendingMisses = 0
        let flatSnap: [Double]? = persistTable ? flatCounts : nil
        let nonEmptySnap: [Bool]? = persistTable ? blockNonEmpty : nil
        let halfLife = halfLifeSeconds
        let key = cacheKey
        flushQueue.async { [weak self] in
            if hits > 0 { cache.recordHits(.expertHotness, count: hits) }
            if misses > 0 { cache.recordMisses(.expertHotness, count: misses) }
            if let flatSnap, let nonEmptySnap,
                let encoded = Self.encodeFlatWire(
                    flatCounts: flatSnap,
                    blockNonEmpty: nonEmptySnap,
                    decidedAt: now,
                    halfLifeSeconds: halfLife
                )
            {
                cache.putData(
                    .expertHotness, key: key, data: encoded,
                    ttlSeconds: 30 * 24 * 3600, recordEntryMetrics: true)
                // Deliberately do NOT invoke `cache.checkpoint()` during active generation so
                // SQLite WAL fsync never contends with latency-critical MoE expert NVMe `pread`s.
            }
            guard let self else { return }
            os_unfair_lock_lock(&self.unfairLock)
            self.persistQueued = false
            os_unfair_lock_unlock(&self.unfairLock)
        }
    }
}
