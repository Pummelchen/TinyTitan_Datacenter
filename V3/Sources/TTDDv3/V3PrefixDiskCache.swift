import Core
import CryptoKit
import Foundation

/// Complete serialized prefix state for one rank: aligned `64`-token KV pages,
/// matching wired q8 DSA indexer rows, and the full-model GDP recurrent slot.
public struct V2PrefixSnapshot: Sendable {
    public let tokens: [Int]
    public let createdAt: Double
    public let ttlSeconds: Double
    public let isPinned: Bool
    public let pageData: [Data]
    public let indexerData: [Data]
    public let gdpData: Data

    public init(
        tokens: [Int],
        createdAt: Double = Date().timeIntervalSince1970,
        ttlSeconds: Double = 30 * 24 * 3600,
        isPinned: Bool,
        pageData: [Data],
        indexerData: [Data],
        gdpData: Data
    ) {
        self.tokens = tokens
        self.createdAt = createdAt
        self.ttlSeconds = ttlSeconds
        self.isPinned = isPinned
        self.pageData = pageData
        self.indexerData = indexerData
        self.gdpData = gdpData
    }
}

/// Checksummed streaming-friendly binary codec and `TTDDCacheStore` bridge for
/// V3 persistent prefix snapshots (`.prefixSnapshot` / `.prefixTrie`) and
/// prefix-associated expert-warm metadata (`.expertWarm`).
public enum V2PrefixDiskCache {
    private static let magic: [UInt8] = Array("TTDV3PX1".utf8)
    private static let version: UInt32 = 1
    private static let headerBytes = 40
    private static let digestBytes = 32

    public static let maxSnapshotTokens: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_PREFIX_SNAPSHOT_MAX_TOKENS"] ?? "") ?? 8_192
        let clamped = max(64, min(16_384, raw))
        return (clamped / V2RadixCoWStatePool.kvPageTokens) * V2RadixCoWStatePool.kvPageTokens
    }()

    public static let blockCheckpointTokens: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_CACHE_BLOCK_TOKENS"] ?? "") ?? 2_048
        let clamped = max(64, min(16_384, raw))
        return (clamped / V2RadixCoWStatePool.kvPageTokens) * V2RadixCoWStatePool.kvPageTokens
    }()

    public static let enabled: Bool = ProcessInfo.processInfo.environment["TTDD_V3_PERSISTENT_PREFIX"] != "0"

    public static let snapshotTTLSeconds: Double = {
        let raw = Double(ProcessInfo.processInfo.environment["TTDD_V3_PREFIX_SNAPSHOT_TTL"] ?? "") ?? 30 * 24 * 3600
        return max(60, raw)
    }()

    private static var indexerPageBytes: Int {
        V2RadixCoWStatePool.sparseLayerCount
            * V2RadixCoWStatePool.kvPageTokens
            * V2RadixCoWStatePool.indexerRowBytes
    }

    private static var gdpBytes: Int {
        V2RadixCoWStatePool.gdpFullModelSlotBytes
    }

    private static func appendU32(_ value: UInt32, to data: inout Data) {
        var v = value.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private static func appendF64(_ value: Double, to data: inout Data) {
        var v = value.bitPattern.littleEndian
        withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
    }

    private struct Reader {
        let data: Data
        var offset: Int = 0

        mutating func u8() -> UInt8? {
            guard offset + 1 <= data.count else { return nil }
            let v = data[data.startIndex + offset]
            offset += 1
            return v
        }

        mutating func u32() -> UInt32? {
            guard offset + 4 <= data.count else { return nil }
            var v: UInt32 = 0
            _ = withUnsafeMutableBytes(of: &v) { dst in
                data.copyBytes(to: dst, from: (data.startIndex + offset)..<(data.startIndex + offset + 4))
            }
            offset += 4
            return UInt32(littleEndian: v)
        }

        mutating func f64() -> Double? {
            guard let raw = u32(), let hi = u32() else { return nil }
            return Double(bitPattern: (UInt64(hi) << 32) | UInt64(raw))
        }

        mutating func slice(_ count: Int) -> Data? {
            guard count >= 0, offset <= data.count, count <= data.count - offset else { return nil }
            let start = data.startIndex + offset
            let out = data[start..<(start + count)]
            offset += count
            return Data(out)
        }
    }

    public static func encode(_ snapshot: V2PrefixSnapshot) -> Data? {
        let tokenCount = snapshot.tokens.count
        let pageCount = tokenCount / V2RadixCoWStatePool.kvPageTokens
        guard tokenCount > 0, tokenCount % V2RadixCoWStatePool.kvPageTokens == 0,
              snapshot.pageData.count == pageCount,
              snapshot.indexerData.count == pageCount,
              snapshot.gdpData.count == gdpBytes,
              snapshot.pageData.allSatisfy({ $0.count == V2RadixCoWStatePool.q8KVPageBytes }),
              snapshot.indexerData.allSatisfy({ $0.count == indexerPageBytes })
        else { return nil }

        var out = Data()
        out.reserveCapacity(
            headerBytes + tokenCount * 4
                + pageCount * (V2RadixCoWStatePool.q8KVPageBytes + indexerPageBytes)
                + snapshot.gdpData.count + digestBytes
        )
        out.append(contentsOf: magic)
        appendU32(version, to: &out)
        out.append(snapshot.isPinned ? 1 : 0)
        out.append(contentsOf: [0, 0, 0])
        appendU32(UInt32(truncatingIfNeeded: tokenCount), to: &out)
        appendU32(UInt32(truncatingIfNeeded: pageCount), to: &out)
        appendF64(snapshot.createdAt, to: &out)
        appendF64(snapshot.ttlSeconds, to: &out)
        for token in snapshot.tokens {
            appendU32(UInt32(truncatingIfNeeded: token), to: &out)
        }
        for page in snapshot.pageData { out.append(page) }
        for indexer in snapshot.indexerData { out.append(indexer) }
        out.append(snapshot.gdpData)
        let digest = SHA256.hash(data: out)
        out.append(contentsOf: digest)
        return out
    }

    public static func decode(_ data: Data) -> V2PrefixSnapshot? {
        guard data.count >= headerBytes + digestBytes else { return nil }
        let payloadEnd = data.count - digestBytes
        let payloadData = data.prefix(payloadEnd)
        let storedDigest = Data(data.suffix(digestBytes))
        guard Data(SHA256.hash(data: payloadData)) == storedDigest else { return nil }

        var reader = Reader(data: Data(payloadData))
        guard let magicBytes = reader.slice(magic.count), magicBytes == Data(magic),
              reader.u32() == version,
              let pinnedRaw = reader.u8(), pinnedRaw <= 1,
              reader.slice(3) != nil,
              let tokenCountRaw = reader.u32(),
              let pageCountRaw = reader.u32(),
              let createdAt = reader.f64(),
              let ttlSeconds = reader.f64(),
              createdAt.isFinite, ttlSeconds.isFinite, ttlSeconds > 0
        else { return nil }
        let tokenCount = Int(tokenCountRaw)
        let pageCount = Int(pageCountRaw)
        guard tokenCount > 0, tokenCount <= maxSnapshotTokens,
              tokenCount % V2RadixCoWStatePool.kvPageTokens == 0,
              pageCount == tokenCount / V2RadixCoWStatePool.kvPageTokens
        else { return nil }
        var tokens: [Int] = []
        tokens.reserveCapacity(tokenCount)
        for _ in 0..<tokenCount {
            guard let raw = reader.u32() else { return nil }
            tokens.append(Int(raw))
        }
        var pages: [Data] = []
        pages.reserveCapacity(pageCount)
        for _ in 0..<pageCount {
            guard let page = reader.slice(V2RadixCoWStatePool.q8KVPageBytes) else { return nil }
            pages.append(page)
        }
        var indexers: [Data] = []
        indexers.reserveCapacity(pageCount)
        for _ in 0..<pageCount {
            guard let idx = reader.slice(indexerPageBytes) else { return nil }
            indexers.append(idx)
        }
        guard let gdp = reader.slice(gdpBytes), reader.offset == reader.data.count else { return nil }
        return V2PrefixSnapshot(
            tokens: tokens,
            createdAt: createdAt,
            ttlSeconds: ttlSeconds,
            isPinned: pinnedRaw == 1,
            pageData: pages,
            indexerData: indexers,
            gdpData: gdp
        )
    }

    public static func encodeWarm(_ warm: [Int: [Int]]) -> Data? {
        var stringMap: [String: [Int]] = [:]
        for (block, experts) in warm where !experts.isEmpty {
            stringMap[String(block)] = Array(Set(experts)).sorted()
        }
        return try? JSONEncoder().encode(stringMap)
    }

    public static func decodeWarm(_ data: Data) -> [Int: [Int]]? {
        guard let decoded = try? JSONDecoder().decode([String: [Int]].self, from: data) else {
            return nil
        }
        var out: [Int: [Int]] = [:]
        for (key, value) in decoded {
            guard let block = Int(key), block >= 0, block < 64, !value.isEmpty else { continue }
            out[block] = Array(Set(value)).sorted()
        }
        return out
    }

    @discardableResult
    public static func store(
        _ snapshot: V2PrefixSnapshot,
        warmExperts: [Int: [Int]] = [:],
        cache: TTDDCacheStore = .shared
    ) -> Bool {
        guard enabled, cache.enabled, cache.operational,
              snapshot.tokens.count <= maxSnapshotTokens,
              let encoded = encode(snapshot)
        else { return false }
        let kind: TTDDCacheKind = snapshot.isPinned ? .prefixSnapshot : .prefixTrie
        let key = TTDDCacheKey.prefixHash(tokenIDs: snapshot.tokens)
        let stored = cache.putData(
            kind, key: key, data: encoded,
            ttlSeconds: snapshot.ttlSeconds,
            tokenIDs: snapshot.tokens,
            recordEntryMetrics: true
        )
        guard stored else { return false }
        if !warmExperts.isEmpty, let warmData = encodeWarm(warmExperts) {
            _ = cache.putData(
                .expertWarm, key: key, data: warmData,
                ttlSeconds: snapshot.ttlSeconds,
                tokenIDs: nil,
                recordEntryMetrics: true
            )
        }
        return true
    }

    public static func loadExact(
        tokens: [Int],
        cache: TTDDCacheStore = .shared
    ) -> (snapshot: V2PrefixSnapshot, kind: TTDDCacheKind, key: String)? {
        guard enabled, cache.enabled, cache.operational,
              tokens.count >= V2RadixCoWStatePool.kvPageTokens,
              tokens.count <= maxSnapshotTokens,
              tokens.count % V2RadixCoWStatePool.kvPageTokens == 0
        else { return nil }
        let key = TTDDCacheKey.prefixHash(tokenIDs: tokens)
        for kind in [TTDDCacheKind.prefixSnapshot, .prefixTrie] {
            guard let data = cache.fetchData(kind, key: key),
                  let snapshot = decode(data),
                  snapshot.tokens == tokens
            else { continue }
            cache.recordHit(kind)
            return (snapshot, kind, key)
        }
        return nil
    }

    public static func loadWarm(
        tokens: [Int],
        cache: TTDDCacheStore = .shared
    ) -> [Int: [Int]]? {
        guard cache.enabled, cache.operational else { return nil }
        let key = TTDDCacheKey.prefixHash(tokenIDs: tokens)
        guard let data = cache.fetchData(.expertWarm, key: key),
              let decoded = decodeWarm(data)
        else {
            cache.recordMiss(.expertWarm)
            return nil
        }
        cache.recordHit(.expertWarm)
        return decoded
    }

    public static func discard(tokens: [Int], cache: TTDDCacheStore = .shared) {
        let key = TTDDCacheKey.prefixHash(tokenIDs: tokens)
        cache.discard(.prefixSnapshot, key: key)
        cache.discard(.prefixTrie, key: key)
        cache.discard(.expertWarm, key: key)
    }
}
