import CryptoKit
import Darwin
import Foundation
import SQLite3

/// The nine persistent cache layers tracked by TTDD and shown on the monitor cache page.
public enum TTDDCacheKind: Int, CaseIterable, Codable, Sendable {
    case prefixSnapshot = 0
    case prefixTrie = 1
    case expertWarm = 2
    case expertHotness = 3
    case tokenization = 4
    case grammar = 5
    case quantizedWeights = 6
    case exactResponse = 7
    case toolCatalog = 8

    public var id: String {
        switch self {
        case .prefixSnapshot: return "prefix_snapshot"
        case .prefixTrie: return "prefix_trie"
        case .expertWarm: return "expert_warm"
        case .expertHotness: return "expert_hotness"
        case .tokenization: return "tokenization"
        case .grammar: return "grammar"
        case .quantizedWeights: return "quantized_weights"
        case .exactResponse: return "exact_response"
        case .toolCatalog: return "tool_catalog"
        }
    }

    public var label: String {
        switch self {
        case .prefixSnapshot: return "1 Prefix KV snapshot"
        case .prefixTrie: return "2 Block prefix trie"
        case .expertWarm: return "3 Expert warm-preload"
        case .expertHotness: return "4 Expert hotness seed"
        case .tokenization: return "5 Tokenization/template"
        case .grammar: return "6 XGrammar grammar"
        case .quantizedWeights: return "7 Quantized weights"
        case .exactResponse: return "8 Exact response"
        case .toolCatalog: return "9 Tool catalog"
        }
    }
}

public struct TTDDCacheStat: Codable, Sendable {
    public let id: String
    public let kindId: Int
    public let label: String
    public let hits: UInt64
    public let misses: UInt64
    public let entries: Int
    public let bytes: Int64

    public var hitRate: Double? {
        let total = hits + misses
        return total > 0 ? Double(hits) / Double(total) : nil
    }
}

/// Per-node KV cache configuration and storage stats published by `NanoDistributedBackend`
/// into the cache metrics JSON consumed by `ttdd-monitor`. All fields are optional so older
/// metrics files and disabled-cache nodes continue to decode cleanly.
public struct TTDDKVStatsFile: Codable, Sendable {
    public let kvBits: Int?
    public let indexerBits: Int?
    public let sessions: Int?
    public let contextLimit: Int?
    public let hotBytes: Int64?
    public let indexerBytes: Int64?
    public let diskBytes: Int64?
    public let diskFiles: Int?
    public let maxContextBytes: Int64?
    public let sharedMode: Bool?
    public let updatedAt: Double?

    public init(
        kvBits: Int? = nil,
        indexerBits: Int? = nil,
        sessions: Int? = nil,
        contextLimit: Int? = nil,
        hotBytes: Int64? = nil,
        indexerBytes: Int64? = nil,
        diskBytes: Int64? = nil,
        diskFiles: Int? = nil,
        maxContextBytes: Int64? = nil,
        sharedMode: Bool? = nil,
        updatedAt: Double? = nil
    ) {
        self.kvBits = kvBits
        self.indexerBits = indexerBits
        self.sessions = sessions
        self.contextLimit = contextLimit
        self.hotBytes = hotBytes
        self.indexerBytes = indexerBytes
        self.diskBytes = diskBytes
        self.diskFiles = diskFiles
        self.maxContextBytes = maxContextBytes
        self.sharedMode = sharedMode
        self.updatedAt = updatedAt
    }
}

public struct TTDDCacheMetricsFile: Codable, Sendable {
    public let rank: Int
    public let enabled: Bool
    public let operational: Bool?
    public let quotaBytes: Int64
    public let usedBytes: Int64
    public let actualBytes: Int64?
    public let updatedAt: Double
    public let caches: [String: TTDDCacheStat]
    public let subCaches: [String: TTDDCacheStat]?
    public let kv: TTDDKVStatsFile?
}

public enum TTDDCacheKey {
    public static func sha256Hex(_ data: Data) -> String {
        SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
    }

    public static func sha256Hex(_ string: String) -> String {
        sha256Hex(Data(string.utf8))
    }

    public static func prefixHash(tokenIDs: [Int]) -> String {
        var data = Data("prefix-v2|\(fingerprint())|".utf8)
        data.reserveCapacity(data.count + tokenIDs.count * 4)
        for token in tokenIDs {
            var value = UInt32(truncatingIfNeeded: token).littleEndian
            withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
        }
        return sha256Hex(data)
    }

    public static func prefixHash(tokenIDs: ArraySlice<Int>) -> String {
        var data = Data("prefix-v2|\(fingerprint())|".utf8)
        data.reserveCapacity(data.count + tokenIDs.count * 4)
        for token in tokenIDs {
            var value = UInt32(truncatingIfNeeded: token).littleEndian
            withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
        }
        return sha256Hex(data)
    }

    public static func encodeTokenIDs(_ tokenIDs: [Int]) -> Data {
        var data = Data(capacity: tokenIDs.count * 4)
        for token in tokenIDs {
            var value = UInt32(truncatingIfNeeded: token).littleEndian
            withUnsafeBytes(of: &value) { data.append(contentsOf: $0) }
        }
        return data
    }

    public static func decodeTokenIDs(_ data: Data) -> [Int]? {
        guard data.count % 4 == 0 else { return nil }
        var out: [Int] = []
        out.reserveCapacity(data.count / 4)
        data.withUnsafeBytes { raw in
            let count = data.count / 4
            for idx in 0..<count {
                let value = raw.loadUnaligned(fromByteOffset: idx * 4, as: UInt32.self)
                out.append(Int(UInt32(littleEndian: value)))
            }
        }
        return out
    }

    private final class RuntimeIdentity: @unchecked Sendable {
        let lock = NSLock()
        var modelManifestHash = "none"
        var binaryTag = "unknown"
        var tokenizerTag = "default"
        var templateTag = "default"
        var engineProfileTag = "default"
        var cachedFingerprint: String?
    }

    private static let runtimeIdentity = RuntimeIdentity()

    /// Registers runtime-verified model/binary/tokenizer/template/engine-profile identity components
    /// before cache keys are computed. Environment overrides take precedence.
    public static func configureRuntimeIdentity(
        modelManifestHash: String? = nil,
        binaryTag: String? = nil,
        tokenizerTag: String? = nil,
        templateTag: String? = nil,
        engineProfileTag: String? = nil
    ) {
        runtimeIdentity.lock.lock()
        defer { runtimeIdentity.lock.unlock() }
        if let modelManifestHash, !modelManifestHash.isEmpty {
            runtimeIdentity.modelManifestHash = modelManifestHash
        }
        if let binaryTag, !binaryTag.isEmpty {
            runtimeIdentity.binaryTag = binaryTag
        }
        if let tokenizerTag, !tokenizerTag.isEmpty {
            runtimeIdentity.tokenizerTag = tokenizerTag
        }
        if let templateTag, !templateTag.isEmpty {
            runtimeIdentity.templateTag = templateTag
        }
        if let engineProfileTag, !engineProfileTag.isEmpty {
            runtimeIdentity.engineProfileTag = engineProfileTag
        }
        runtimeIdentity.cachedFingerprint = nil
    }

    /// Stable engine/model fingerprint. Override with `TTDD_CACHE_FINGERPRINT` if needed.
    ///
    /// `engineProfileTag` is the canonical resolved execution profile (all model-math and KV/MTP
    /// settings after environment resolution, shard flags, model package identity, tokenizer,
    /// template and binary tag) configured by the backend before any cache operation. It replaces
    /// raw environment-string hashing so semantically identical settings share a fingerprint while
    /// any effective model configuration change separates keys.
    private static func envString(_ name: String) -> String? {
        guard let raw = getenv(name) else { return nil }
        let value = String(cString: raw)
        return value.isEmpty ? nil : value
    }

    public static func fingerprint() -> String {
        if let override = envString("TTDD_CACHE_FINGERPRINT") {
            return override
        }
        runtimeIdentity.lock.lock()
        defer { runtimeIdentity.lock.unlock() }
        if let cached = runtimeIdentity.cachedFingerprint {
            return cached
        }
        let model = envString("TTDD_CACHE_MODEL_TAG") ?? "mistral5nano"
        let rank = envString("TTDD_CACHE_RANK") ?? "0"
        let world = envString("TTDD_CACHE_WORLD_SIZE") ?? "4"
        let manifest = envString("TTDD_CACHE_MODEL_MANIFEST_HASH") ?? runtimeIdentity.modelManifestHash
        let binary = envString("TTDD_CACHE_BINARY_TAG") ?? runtimeIdentity.binaryTag
        let tokenizer = envString("TTDD_CACHE_TOKENIZER_TAG") ?? runtimeIdentity.tokenizerTag
        let template = envString("TTDD_CACHE_TEMPLATE_TAG") ?? runtimeIdentity.templateTag
        let engine = envString("TTDD_CACHE_ENGINE_PROFILE") ?? runtimeIdentity.engineProfileTag
        let result = "ttdd-cache-v3|\(model)|manifest=\(manifest)|binary=\(binary)"
            + "|tok=\(tokenizer)|tpl=\(template)|engine=\(engine)"
            + "|rank=\(rank)|world=\(world)"
        runtimeIdentity.cachedFingerprint = result
        return result
    }
}

/// SQLite-indexed, node-local cache store shared by all nine TTDD cache layers.
/// Enforces one combined per-node quota (default 16 GiB) across SQLite values/token IDs and blob files.
public final class TTDDCacheStore: @unchecked Sendable {
    public static let defaultQuotaBytes: Int64 = 16 * 1024 * 1024 * 1024
    private static let blobThreshold = 128 * 1024
    private static let schemaVersion: Int32 = 3

    public let directory: URL
    public let blobDirectory: URL
    public let metricsPath: URL
    public let quotaBytes: Int64
    public let rank: Int
    public let enabled: Bool
    public private(set) var operational: Bool = false
    public private(set) var lastError: String?

    private let lock = NSLock()
    private var db: OpaquePointer?
    private var lastMetricsWrite: TimeInterval = 0
    private var metricsWritePending = false
    private var latestKVStats: TTDDKVStatsFile?
    private var pendingHits = [UInt64](repeating: 0, count: TTDDCacheKind.allCases.count)
    private var pendingMisses = [UInt64](repeating: 0, count: TTDDCacheKind.allCases.count)
    private var pendingSub: [String: (kind: TTDDCacheKind, hits: UInt64, misses: UInt64)] = [:]
    private let metricsQueue = DispatchQueue(label: "ttdd.cache.metrics", qos: .utility)
    private let fingerprint: String

    public static let shared: TTDDCacheStore = {
        let env = ProcessInfo.processInfo.environment
        let disabled = env["TTDD_CACHE_DISABLED"] == "1"
        let dir: URL
        if let custom = env["TTDD_CACHE_DIR"], !custom.isEmpty {
            dir = URL(fileURLWithPath: custom, isDirectory: true)
        } else {
            dir = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run/ttdd-cache", directoryHint: .isDirectory)
        }
        let metrics: URL
        if let custom = env["TTDD_CACHE_METRICS_PATH"], !custom.isEmpty {
            metrics = URL(fileURLWithPath: custom)
        } else {
            metrics = dir.deletingLastPathComponent().appending(path: "ttdd-cache.metrics.json")
        }
        let rawQuota = Int64(env["TTDD_CACHE_QUOTA_BYTES"] ?? "") ?? defaultQuotaBytes
        let rank = Int(env["TTDD_CACHE_RANK"] ?? "") ?? 0
        return TTDDCacheStore(
            directory: dir, metricsPath: metrics, quotaBytes: rawQuota,
            rank: rank, enabled: !disabled)
    }()

    public init(
        directory: URL,
        metricsPath: URL? = nil,
        quotaBytes: Int64 = TTDDCacheStore.defaultQuotaBytes,
        rank: Int = 0,
        enabled: Bool = true
    ) {
        self.directory = directory
        self.blobDirectory = directory.appending(path: "blobs", directoryHint: .isDirectory)
        self.metricsPath = metricsPath ?? directory.deletingLastPathComponent()
            .appending(path: "ttdd-cache.metrics.json")
        // A non-positive quota is invalid for a bounded cache: fail closed (disabled) instead of
        // clamping to 1 byte and churning every insert through immediate self-eviction.
        let quotaValid = quotaBytes > 0
        self.quotaBytes = quotaValid ? quotaBytes : 0
        self.rank = rank
        self.enabled = enabled && quotaValid
        self.fingerprint = TTDDCacheKey.fingerprint()
        guard self.enabled else { return }
        do {
            try FileManager.default.createDirectory(
                at: blobDirectory, withIntermediateDirectories: true)
        } catch {
            self.lastError = "createDirectory: \(error)"
            return
        }
        let opened = openDatabase()
        self.operational = opened
        if opened {
            lock.lock()
            maybeWriteMetricsLocked(force: true)
            lock.unlock()
        }
    }

    deinit {
        if let db {
            sqlite3_close(db)
        }
    }

    // MARK: - Public API

    public func recordHit(_ kind: TTDDCacheKind) {
        recordHits(kind, count: 1)
    }

    public func recordMiss(_ kind: TTDDCacheKind) {
        recordMisses(kind, count: 1)
    }

    public func recordHits(_ kind: TTDDCacheKind, count: UInt64) {
        guard enabled, operational, count > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        pendingHits[kind.rawValue] &+= count
        maybeWriteMetricsLocked(force: false)
    }

    public func recordMisses(_ kind: TTDDCacheKind, count: UInt64) {
        guard enabled, operational, count > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        pendingMisses[kind.rawValue] &+= count
        maybeWriteMetricsLocked(force: false)
    }

    /// Records a sub-kind cache event (e.g. tokenization `chatwire`/`tokseg`/`tok` or
    /// `toolrender`) into a separate metrics namespace while still counting toward the parent
    /// cache layer. Pending counters are coalesced into SQLite with the main stats flush.
    public func recordSubKind(_ name: String, kind: TTDDCacheKind, hit: Bool) {
        guard enabled, operational, !name.isEmpty else { return }
        lock.lock()
        defer { lock.unlock() }
        var entry = pendingSub[name] ?? (kind: kind, hits: 0, misses: 0)
        entry.kind = kind
        if hit { entry.hits &+= 1 } else { entry.misses &+= 1 }
        pendingSub[name] = entry
        maybeWriteMetricsLocked(force: false)
    }

    public func contains(_ kind: TTDDCacheKind, key: String) -> Bool {
        guard enabled, operational else { return false }
        lock.lock()
        defer { lock.unlock() }
        purgeExpiredLocked()
        guard entryExistsLocked(kind: kind, key: key) else { return false }
        touchEntryLocked(kind: kind, key: key)
        return true
    }

    /// Records hit/miss and returns stored data.
    public func lookupData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled, operational else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if let data = loadEntryLocked(kind: kind, key: key) {
            touchEntryLocked(kind: kind, key: key)
            bumpStatLocked(kind: kind, hit: true, miss: false)
            maybeWriteMetricsLocked(force: false)
            return data
        }
        bumpStatLocked(kind: kind, hit: false, miss: true)
        maybeWriteMetricsLocked(force: false)
        return nil
    }

    /// Fetch without changing hit/miss counters (callers record hit only after decoding/validating).
    public func fetchData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled, operational else { return nil }
        lock.lock()
        defer { lock.unlock() }
        let data = loadEntryLocked(kind: kind, key: key)
        if data != nil { touchEntryLocked(kind: kind, key: key) }
        return data
    }

    public func putData(
        _ kind: TTDDCacheKind,
        key: String,
        data: Data,
        ttlSeconds: Double = 7 * 24 * 3600,
        tokenIDs: [Int]? = nil,
        recordEntryMetrics: Bool = true
    ) {
        guard enabled, operational else { return }
        lock.lock()
        defer { lock.unlock() }
        guard sqlite3_open_state_locked() else { return }
        let now = Date().timeIntervalSince1970
        let expires = now + max(1, ttlSeconds)
        var valueBlob: Data? = data
        var filePath: String? = nil
        if data.count > Self.blobThreshold {
            let url = blobDirectory.appending(path: "\(kind.id)-\(UUID().uuidString).bin")
            guard Self.writeBlobFileAtomic(data, to: url, directory: blobDirectory) else {
                return
            }
            filePath = url.path
            valueBlob = nil
        }
        let tokenBlob = tokenIDs.map { TTDDCacheKey.encodeTokenIDs($0) }
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        let before = entryStatBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let newStatBytes = Int64(data.count) + Int64(tokenBlob?.count ?? 0)
        guard execLocked("BEGIN IMMEDIATE;") else {
            if let filePath { try? FileManager.default.removeItem(atPath: filePath) }
            return
        }
        let wrote = writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenIDs?.count ?? 0,
            tokenIDs: tokenBlob, value: valueBlob, filePath: filePath,
            bytes: Int64(data.count), createdAt: now, expiresAt: expires)
        if wrote, recordEntryMetrics {
            updateEntryStatsLocked(
                kind: kind, entriesDelta: existed ? 0 : 1,
                bytesDelta: newStatBytes - (before ?? 0))
        }
        if wrote, execLocked("COMMIT;") {
            if let previousPath, previousPath != filePath {
                try? FileManager.default.removeItem(atPath: previousPath)
            }
        } else {
            _ = execLocked("ROLLBACK;")
            if let filePath { try? FileManager.default.removeItem(atPath: filePath) }
            return
        }
        purgeExpiredLocked()
        enforceQuotaLocked()
        maybeWriteMetricsLocked(force: false)
    }

    public func discard(_ kind: TTDDCacheKind, key: String) {
        guard enabled, operational else { return }
        lock.lock()
        defer { lock.unlock() }
        deleteEntryLocked(kind: kind, key: key)
        maybeWriteMetricsLocked(force: false)
    }

    /// Returns a cache file URL and records hit/miss.
    public func lookupFile(_ kind: TTDDCacheKind, key: String) -> URL? {
        guard enabled, operational else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if let url = fetchFileLocked(kind: kind, key: key) {
            bumpStatLocked(kind: kind, hit: true, miss: false)
            maybeWriteMetricsLocked(force: false)
            return url
        }
        bumpStatLocked(kind: kind, hit: false, miss: true)
        maybeWriteMetricsLocked(force: false)
        return nil
    }

    /// Fetch a cache file URL without recording hit/miss (callers validate contents before counting).
    public func fetchFile(_ kind: TTDDCacheKind, key: String) -> URL? {
        guard enabled, operational else { return nil }
        lock.lock()
        defer { lock.unlock() }
        return fetchFileLocked(kind: kind, key: key)
    }

    /// Records explicit hit/miss for a validated file-backed entry.
    public func setOperationalFalseForTest(_ value: Bool) {
        lock.lock()
        operational = value
        lock.unlock()
    }

    /// Registers a completed file as a cache entry (moves it into the blob directory when
    /// it is not already inside). Returns true only when the row survived quota enforcement and
    /// still references an existing file.
    @discardableResult
    public func registerFile(
        _ kind: TTDDCacheKind,
        key: String,
        fileURL: URL,
        bytes: Int64,
        ttlSeconds: Double = 30 * 24 * 3600,
        tokenIDs: [Int]? = nil
    ) -> Bool {
        guard enabled, operational else { return false }
        lock.lock()
        defer { lock.unlock() }
        guard sqlite3_open_state_locked() else { return false }
        let now = Date().timeIntervalSince1970
        let exp = now + max(1, ttlSeconds)
        var finalURL = fileURL
        if fileURL.deletingLastPathComponent().standardizedFileURL.path
            != blobDirectory.standardizedFileURL.path
        {
            let dst = blobDirectory.appending(path: "\(kind.id)-\(UUID().uuidString).bin")
            do {
                try? FileManager.default.removeItem(at: dst)
                try FileManager.default.moveItem(at: fileURL, to: dst)
                finalURL = dst
            } catch {
                return false
            }
        }
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        let before = entryStatBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let tokenBlob = tokenIDs.map { TTDDCacheKey.encodeTokenIDs($0) }
        let newStatBytes = bytes + Int64(tokenBlob?.count ?? 0)
        guard execLocked("BEGIN IMMEDIATE;") else {
            if finalURL.path.hasPrefix(blobDirectory.path) {
                try? FileManager.default.removeItem(at: finalURL)
            }
            return false
        }
        let wrote = writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenIDs?.count ?? 0,
            tokenIDs: tokenBlob, value: nil, filePath: finalURL.path,
            bytes: bytes, createdAt: now, expiresAt: exp)
        if wrote {
            updateEntryStatsLocked(
                kind: kind, entriesDelta: existed ? 0 : 1,
                bytesDelta: newStatBytes - (before ?? 0))
        }
        if wrote, execLocked("COMMIT;") {
            if let previousPath, previousPath != finalURL.path {
                try? FileManager.default.removeItem(atPath: previousPath)
            }
        } else {
            _ = execLocked("ROLLBACK;")
            if finalURL.standardizedFileURL.path == fileURL.standardizedFileURL.path
                || finalURL.path.hasPrefix(blobDirectory.path)
            {
                // The file is ours (temporary or moved into blobs/); never leave an unindexed blob.
                try? FileManager.default.removeItem(at: finalURL)
            }
            return false
        }
        purgeExpiredLocked()
        enforceQuotaLocked()
        // If quota enforcement (or immediate eviction) removed our row, report failure so callers
        // do not write dependent metadata for a snapshot that no longer exists.
        guard entryExistsLocked(kind: kind, key: key) else { return false }
        guard let registeredPath = entryFilePathRawLocked(kind: kind, key: key),
            URL(fileURLWithPath: registeredPath).standardizedFileURL.path
                == finalURL.standardizedFileURL.path
        else { return false }
        maybeWriteMetricsLocked(force: false)
        return true
    }

    public func temporaryBlobURL() -> URL {
        blobDirectory.appending(path: "tmp-\(UUID().uuidString).bin")
    }

    /// Finds the longest cached prefix snapshot matching `promptTokens` across the requested kinds.
    /// Does not modify hit/miss counters; the caller records hit/miss for the selected kind.
    /// Uses candidate token lengths + hash point lookups instead of scanning every token_ids/value BLOB.
    public func longestPrefixMatch(
        kinds: [TTDDCacheKind],
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil
    ) -> (kind: TTDDCacheKind, key: String, tokenCount: Int, data: Data)? {
        guard enabled, operational, promptTokens.count > 1 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        purgeExpiredLocked()
        let maxLen = min(promptTokens.count - 1, maxTokenCount ?? Int.max)
        let minLen = max(0, minTokenCount)
        guard maxLen >= minLen else { return nil }
        let now = Date().timeIntervalSince1970
        var lengths = Set<Int>()
        for kind in kinds {
            guard let stmt = prepareLocked(
                "SELECT DISTINCT token_count FROM cache_entries WHERE kind = ? AND token_count >= ? AND token_count > 0 AND token_count <= ? AND expires_at > ? ORDER BY token_count DESC")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(minLen))
            sqlite3_bind_int(stmt, 3, Int32(min(maxLen, Int(Int32.max))))
            sqlite3_bind_double(stmt, 4, now)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let len = Int(sqlite3_column_int(stmt, 0))
                if len > 0 && len <= maxLen { lengths.insert(len) }
            }
        }
        for len in lengths.sorted(by: >) {
            let hash = TTDDCacheKey.prefixHash(tokenIDs: promptTokens.prefix(len))
            for kind in kinds {
                guard let stmt = prepareLocked(
                    "SELECT file_path, value, token_ids FROM cache_entries WHERE kind = ? AND key = ? AND token_count = ? AND expires_at > ?")
                else { continue }
                sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
                bindString(stmt, 2, hash)
                sqlite3_bind_int(stmt, 3, Int32(len))
                sqlite3_bind_double(stmt, 4, now)
                var matched = false
                var path: String?
                var value: Data?
                var tokensBlob: Data?
                if sqlite3_step(stmt) == SQLITE_ROW {
                    path = columnString(stmt, 0)
                    value = columnData(stmt, 1)
                    tokensBlob = columnData(stmt, 2)
                    matched = true
                }
                sqlite3_finalize(stmt)
                guard matched else { continue }
                guard let tokensBlob,
                    let storedTokens = TTDDCacheKey.decodeTokenIDs(tokensBlob),
                    storedTokens.count == len,
                    Array(promptTokens.prefix(len)) == storedTokens
                else { continue }
                let data: Data?
                if let path {
                    data = Self.readFileNoCache(path)
                    if data == nil {
                        // Phantom/stale file-backed row: prune immediately and keep searching.
                        deleteEntryLocked(kind: kind, key: hash)
                    }
                } else {
                    data = value
                }
                guard let data else { continue }
                touchEntryLocked(kind: kind, key: hash)
                maybeWriteMetricsLocked(force: false)
                return (kind, hash, len, data)
            }
        }
        return nil
    }

    // MARK: - Metrics

    public func snapshotMetrics() -> TTDDCacheMetricsFile {
        lock.lock()
        defer { lock.unlock() }
        return buildMetricsLocked()
    }

    public func flushMetrics() {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        maybeWriteMetricsLocked(force: true)
    }

    /// Publishes the owning TTDD process's KV cache stats into the cache metrics JSON so the
    /// monitor cache page can show per-node KV mode/RAM/disk state. Safe to call periodically.
    public func updateKVStats(_ stats: TTDDKVStatsFile?) {
        lock.lock()
        latestKVStats = stats
        maybeWriteMetricsLocked(force: true)
        lock.unlock()
    }

    /// Runs a passive WAL checkpoint; call between requests/idle (autocheckpoint is disabled).
    public func checkpoint() {
        guard enabled, operational else { return }
        lock.lock()
        defer { lock.unlock() }
        _ = execLocked("PRAGMA wal_checkpoint(PASSIVE);")
    }

    // MARK: - SQLite internals

    private func openDatabase() -> Bool {
        let dbURL = directory.appending(path: "cache.sqlite")
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(dbURL.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            lastError = "sqlite open failed"
            return false
        }
        db = handle
        guard execLocked("PRAGMA journal_mode=WAL;") else {
            lastError = "PRAGMA journal_mode=WAL failed"
            sqlite3_close(handle)
            db = nil
            return false
        }
        guard execLocked("PRAGMA synchronous=NORMAL;"),
            execLocked("PRAGMA busy_timeout=5000;"),
            execLocked("PRAGMA wal_autocheckpoint=0;")
        else {
            lastError = "PRAGMA setup failed"
            sqlite3_close(handle)
            db = nil
            return false
        }
        // Cache tables are disposable; migrate incompatible schema generations by rebuilding tables.
        var currentVersion: Int32 = 0
        if let stmt = prepareLocked("PRAGMA user_version;") {
            if sqlite3_step(stmt) == SQLITE_ROW {
                currentVersion = sqlite3_column_int(stmt, 0)
            }
            sqlite3_finalize(stmt)
        }
        if currentVersion != Self.schemaVersion {
            _ = execLocked("DROP TABLE IF EXISTS cache_entries;")
            _ = execLocked("DROP TABLE IF EXISTS cache_stats;")
            _ = execLocked("DROP TABLE IF EXISTS cache_substats;")
        }
        guard execLocked(
            "CREATE TABLE IF NOT EXISTS cache_entries(kind INTEGER NOT NULL, key TEXT NOT NULL, token_count INTEGER NOT NULL DEFAULT 0, token_ids BLOB, value BLOB, file_path TEXT, bytes INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, last_used REAL NOT NULL, expires_at REAL NOT NULL, PRIMARY KEY(kind, key));"),
            execLocked(
                "CREATE INDEX IF NOT EXISTS idx_cache_entries_lru ON cache_entries(last_used);"),
            execLocked(
                "CREATE INDEX IF NOT EXISTS idx_cache_entries_prefix ON cache_entries(kind, token_count DESC);"),
            execLocked(
                "CREATE INDEX IF NOT EXISTS idx_cache_entries_expiry ON cache_entries(expires_at);"),
            execLocked(
                "CREATE TABLE IF NOT EXISTS cache_stats(kind INTEGER PRIMARY KEY, hits INTEGER NOT NULL DEFAULT 0, misses INTEGER NOT NULL DEFAULT 0, entries INTEGER NOT NULL DEFAULT 0, bytes INTEGER NOT NULL DEFAULT 0);"),
            execLocked(
                "CREATE TABLE IF NOT EXISTS cache_substats(name TEXT PRIMARY KEY, kind INTEGER NOT NULL, hits INTEGER NOT NULL DEFAULT 0, misses INTEGER NOT NULL DEFAULT 0);"),
            execLocked("PRAGMA user_version = \(Self.schemaVersion);")
        else {
            lastError = "schema setup failed"
            sqlite3_close(handle)
            db = nil
            return false
        }
        for kind in TTDDCacheKind.allCases {
            _ = execLocked(
                "INSERT OR IGNORE INTO cache_stats(kind, hits, misses, entries, bytes) VALUES (\(kind.rawValue), 0, 0, 0, 0);")
        }
        cleanupOrphanBlobsLocked()
        purgeExpiredLocked()
        recomputeEntryStatsLocked()
        return true
    }

    private func cleanupOrphanBlobsLocked() {
        var referenced = Set<String>()
        if let stmt = prepareLocked(
            "SELECT file_path FROM cache_entries WHERE file_path IS NOT NULL")
        {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                if let path = columnString(stmt, 0) {
                    referenced.insert(URL(fileURLWithPath: path).standardizedFileURL.path)
                }
            }
        }
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: blobDirectory.path)
        else { return }
        let now = Date()
        for name in names where name.hasSuffix(".bin") {
            let url = blobDirectory.appending(path: name)
            if referenced.contains(url.standardizedFileURL.path) { continue }
            // Avoid racing an in-progress writer from another process sharing the directory.
            if let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                let modified = attrs[.modificationDate] as? Date,
                now.timeIntervalSince(modified) < 60
            {
                continue
            }
            try? FileManager.default.removeItem(at: url)
        }
    }

    private static func writeBlobFileAtomic(
        _ data: Data, to finalURL: URL, directory: URL
    ) -> Bool {
        let tempURL = directory.appending(path: ".tmp-\(UUID().uuidString).bin")
        let fd = Darwin.open(
            tempURL.path, O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { return false }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        var ok = true
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                ok = false
                return
            }
            var written = 0
            let chunk = 8 * 1024 * 1024
            while written < data.count {
                let request = min(chunk, data.count - written)
                let n = Darwin.write(fd, base.advanced(by: written), request)
                if n < 0 {
                    if errno == EINTR { continue }
                    ok = false
                    return
                }
                if n == 0 {
                    ok = false
                    return
                }
                written += n
            }
        }
        if ok { ok = Darwin.fsync(fd) == 0 }
        Darwin.close(fd)
        if ok {
            if Darwin.rename(tempURL.path, finalURL.path) != 0 { ok = false }
        }
        if !ok { _ = Darwin.unlink(tempURL.path) }
        return ok
    }

    static func readFileNoCache(_ path: String) -> Data? {
        let fd = Darwin.open(path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0, st.st_size >= 0,
            Int64(st.st_size) <= Int64(Int32.max)
        else { return nil }
        let size = Int(st.st_size)
        if size == 0 { return Data() }
        var data = Data(count: size)
        let ok = data.withUnsafeMutableBytes { raw -> Bool in
            guard let base = raw.baseAddress else { return false }
            var readBytes = 0
            while readBytes < size {
                let n = Darwin.read(fd, base.advanced(by: readBytes), size - readBytes)
                if n < 0 {
                    if errno == EINTR { continue }
                    return false
                }
                if n == 0 { return false }
                readBytes += n
            }
            return true
        }
        return ok ? data : nil
    }

    private func sqlite3_open_state_locked() -> Bool {
        db != nil
    }

    private func maybeWriteMetricsLocked(force: Bool) {
        let now = Date().timeIntervalSince1970
        if !force, now - lastMetricsWrite < 0.5 { return }
        if metricsWritePending, !force { return }
        metricsWritePending = true
        lastMetricsWrite = now
        flushPendingStatsLocked()
        let metrics = buildMetricsLocked()
        let path = metricsPath
        metricsQueue.async { [weak self] in
            let encoder = JSONEncoder()
            encoder.keyEncodingStrategy = .convertToSnakeCase
            encoder.outputFormatting = [.sortedKeys]
            if let data = try? encoder.encode(metrics) {
                let temp = path.appendingPathExtension("tmp-\(UUID().uuidString)")
                do {
                    try data.write(to: temp, options: [.atomic])
                    _ = try FileManager.default.replaceItemAt(path, withItemAt: temp)
                } catch {
                    try? data.write(to: path, options: [.atomic])
                    try? FileManager.default.removeItem(at: temp)
                }
            }
            guard let self else { return }
            self.lock.lock()
            self.metricsWritePending = false
            self.lock.unlock()
        }
    }

    private func flushPendingStatsLocked() {
        var any = false
        if pendingHits.contains(where: { $0 > 0 }) || pendingMisses.contains(where: { $0 > 0 }) {
            any = true
        }
        if !pendingSub.isEmpty { any = true }
        guard any else { return }
        _ = execLocked("BEGIN IMMEDIATE;")
        for kind in TTDDCacheKind.allCases {
            let h = pendingHits[kind.rawValue]
            let m = pendingMisses[kind.rawValue]
            guard h > 0 || m > 0 else { continue }
            if let stmt = prepareLocked(
                "UPDATE cache_stats SET hits = hits + ?, misses = misses + ? WHERE kind = ?")
            {
                sqlite3_bind_int64(stmt, 1, Int64(h))
                sqlite3_bind_int64(stmt, 2, Int64(m))
                sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
                _ = sqlite3_step(stmt)
                sqlite3_finalize(stmt)
            }
            pendingHits[kind.rawValue] = 0
            pendingMisses[kind.rawValue] = 0
        }
        for (name, entry) in pendingSub {
            if let stmt = prepareLocked(
                "INSERT OR IGNORE INTO cache_substats(name, kind, hits, misses) VALUES (?, ?, 0, 0)")
            {
                bindString(stmt, 1, name)
                sqlite3_bind_int(stmt, 2, Int32(entry.kind.rawValue))
                _ = sqlite3_step(stmt)
                sqlite3_finalize(stmt)
            }
            if let stmt = prepareLocked(
                "UPDATE cache_substats SET hits = hits + ?, misses = misses + ? WHERE name = ?")
            {
                sqlite3_bind_int64(stmt, 1, Int64(entry.hits))
                sqlite3_bind_int64(stmt, 2, Int64(entry.misses))
                bindString(stmt, 3, name)
                _ = sqlite3_step(stmt)
                sqlite3_finalize(stmt)
            }
        }
        pendingSub.removeAll(keepingCapacity: true)
        _ = execLocked("COMMIT;")
    }

    private func buildMetricsLocked() -> TTDDCacheMetricsFile {
        var stats: [String: TTDDCacheStat] = [:]
        var used: Int64 = 0
        for kind in TTDDCacheKind.allCases {
            let row = statRowLocked(kind: kind)
            used += row.bytes
            let pendingH = kind.rawValue < pendingHits.count ? pendingHits[kind.rawValue] : 0
            let pendingM = kind.rawValue < pendingMisses.count ? pendingMisses[kind.rawValue] : 0
            stats[kind.id] = TTDDCacheStat(
                id: kind.id, kindId: kind.rawValue, label: kind.label,
                hits: row.hits + pendingH, misses: row.misses + pendingM,
                entries: row.entries, bytes: row.bytes)
        }
        var subStats: [String: TTDDCacheStat] = [:]
        if let stmt = prepareLocked(
            "SELECT name, kind, hits, misses FROM cache_substats ORDER BY name")
        {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let name = columnString(stmt, 0) else { continue }
                let kindId = Int(sqlite3_column_int(stmt, 1))
                var hits = UInt64(sqlite3_column_int64(stmt, 2))
                var misses = UInt64(sqlite3_column_int64(stmt, 3))
                if let pending = pendingSub[name] {
                    hits &+= pending.hits
                    misses &+= pending.misses
                }
                subStats[name] = TTDDCacheStat(
                    id: name, kindId: kindId,
                    label: "sub:\(name)", hits: hits, misses: misses,
                    entries: 0, bytes: 0)
            }
        }
        for (name, pending) in pendingSub where subStats[name] == nil {
            subStats[name] = TTDDCacheStat(
                id: name, kindId: pending.kind.rawValue,
                label: "sub:\(name)", hits: pending.hits, misses: pending.misses,
                entries: 0, bytes: 0)
        }
        return TTDDCacheMetricsFile(
            rank: rank, enabled: enabled, operational: operational,
            quotaBytes: quotaBytes, usedBytes: used,
            actualBytes: enabled ? directoryDiskBytesLocked() : 0,
            updatedAt: Date().timeIntervalSince1970, caches: stats,
            subCaches: subStats.isEmpty ? nil : subStats,
            kv: latestKVStats)
    }

    private func directoryDiskBytesLocked() -> Int64 {
        var total: Int64 = 0
        let fm = FileManager.default
        func add(_ url: URL) {
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
                let size = (attrs[.size] as? NSNumber)?.int64Value
            {
                total += size
            }
        }
        if let names = try? fm.contentsOfDirectory(atPath: blobDirectory.path) {
            for name in names where name.hasSuffix(".bin") || name.hasSuffix(".tmp-") {
                add(blobDirectory.appending(path: name))
            }
        }
        for suffix in ["cache.sqlite", "cache.sqlite-wal", "cache.sqlite-shm"] {
            add(directory.appending(path: suffix))
        }
        return total
    }

    private func statRowLocked(kind: TTDDCacheKind) -> (hits: UInt64, misses: UInt64, entries: Int, bytes: Int64) {
        guard let stmt = prepareLocked(
            "SELECT hits, misses, entries, bytes FROM cache_stats WHERE kind = ?")
        else { return (0, 0, 0, 0) }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        guard sqlite3_step(stmt) == SQLITE_ROW else { return (0, 0, 0, 0) }
        return (
            UInt64(sqlite3_column_int64(stmt, 0)),
            UInt64(sqlite3_column_int64(stmt, 1)),
            Int(sqlite3_column_int64(stmt, 2)),
            sqlite3_column_int64(stmt, 3)
        )
    }

    private func bumpStatLocked(kind: TTDDCacheKind, hit: Bool, miss: Bool) {
        let sql = hit
            ? "UPDATE cache_stats SET hits = hits + 1 WHERE kind = ?"
            : "UPDATE cache_stats SET misses = misses + 1 WHERE kind = ?"
        guard let stmt = prepareLocked(sql) else { return }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        _ = sqlite3_step(stmt)
    }

    private func updateEntryStatsLocked(
        kind: TTDDCacheKind, entriesDelta: Int, bytesDelta: Int64
    ) {
        guard let stmt = prepareLocked(
            "UPDATE cache_stats SET entries = entries + ?, bytes = bytes + ? WHERE kind = ?")
        else { return }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(entriesDelta))
        sqlite3_bind_int64(stmt, 2, bytesDelta)
        sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
        _ = sqlite3_step(stmt)
    }

    private func recomputeEntryStatsLocked() {
        for kind in TTDDCacheKind.allCases {
            guard let stmt = prepareLocked(
                "UPDATE cache_stats SET entries = (SELECT COUNT(*) FROM cache_entries WHERE kind = ?), bytes = (SELECT COALESCE(SUM(bytes + COALESCE(length(token_ids), 0)), 0) FROM cache_entries WHERE kind = ?) WHERE kind = ?")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
            _ = sqlite3_step(stmt)
        }
    }

    private func entryStatBytesLocked(kind: TTDDCacheKind, key: String) -> Int64? {
        guard let stmt = prepareLocked(
            "SELECT bytes + COALESCE(length(token_ids), 0) FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return sqlite3_column_int64(stmt, 0)
    }

    private func entryExistsLocked(kind: TTDDCacheKind, key: String) -> Bool {
        guard let stmt = prepareLocked(
            "SELECT file_path FROM cache_entries WHERE kind = ? AND key = ? AND expires_at > ?")
        else { return false }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        sqlite3_bind_double(stmt, 3, Date().timeIntervalSince1970)
        let row = sqlite3_step(stmt) == SQLITE_ROW
        let path = row ? columnString(stmt, 0) : nil
        sqlite3_finalize(stmt)
        guard row else { return false }
        if let path {
            guard let attrs = try? FileManager.default.attributesOfItem(atPath: path),
                let size = (attrs[.size] as? NSNumber)?.int64Value, size > 0
            else {
                deleteEntryLocked(kind: kind, key: key)
                return false
            }
        }
        return true
    }

    private func entryFilePathRawLocked(kind: TTDDCacheKind, key: String) -> String? {
        guard let stmt = prepareLocked(
            "SELECT file_path FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return columnString(stmt, 0)
    }

    private func fetchFileLocked(kind: TTDDCacheKind, key: String) -> URL? {
        guard let path = entryFilePathRawLocked(kind: kind, key: key) else { return nil }
        var st = stat()
        guard path.withCString({ lstat($0, &st) }) == 0, st.st_size > 0 else {
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        touchEntryLocked(kind: kind, key: key)
        return URL(fileURLWithPath: path)
    }

    private func loadEntryLocked(kind: TTDDCacheKind, key: String) -> Data? {
        guard let stmt = prepareLocked(
            "SELECT value, file_path, expires_at FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            sqlite3_finalize(stmt)
            return nil
        }
        let expires = sqlite3_column_double(stmt, 2)
        let path = columnString(stmt, 1)
        let value = columnData(stmt, 0)
        sqlite3_finalize(stmt)
        if expires <= Date().timeIntervalSince1970 {
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        if let path {
            if let data = Self.readFileNoCache(path) { return data }
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        return value
    }

    private func touchEntryLocked(kind: TTDDCacheKind, key: String) {
        // Sliding TTL: extend expiry by the elapsed wall time since the previous touch/access.
        guard let stmt = prepareLocked(
            "UPDATE cache_entries SET last_used = ?, expires_at = CASE WHEN expires_at > last_used THEN expires_at + (? - last_used) ELSE expires_at END WHERE kind = ? AND key = ?")
        else { return }
        defer { sqlite3_finalize(stmt) }
        let now = Date().timeIntervalSince1970
        sqlite3_bind_double(stmt, 1, now)
        sqlite3_bind_double(stmt, 2, now)
        sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
        bindString(stmt, 4, key)
        _ = sqlite3_step(stmt)
    }

    @discardableResult
    private func writeEntryLocked(
        kind: TTDDCacheKind, key: String, tokenCount: Int, tokenIDs: Data?,
        value: Data?, filePath: String?, bytes: Int64, createdAt: Double, expiresAt: Double
    ) -> Bool {
        guard let stmt = prepareLocked(
            "INSERT OR REPLACE INTO cache_entries(kind, key, token_count, token_ids, value, file_path, bytes, created_at, last_used, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
        else { return false }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        sqlite3_bind_int(stmt, 3, Int32(tokenCount))
        bindBlob(stmt, 4, tokenIDs)
        bindBlob(stmt, 5, value)
        if let filePath {
            bindString(stmt, 6, filePath)
        } else {
            sqlite3_bind_null(stmt, 6)
        }
        sqlite3_bind_int64(stmt, 7, bytes)
        sqlite3_bind_double(stmt, 8, createdAt)
        sqlite3_bind_double(stmt, 9, createdAt)
        sqlite3_bind_double(stmt, 10, expiresAt)
        return sqlite3_step(stmt) == SQLITE_DONE
    }

    private func deleteEntryLocked(kind: TTDDCacheKind, key: String) {
        guard let stmt = prepareLocked(
            "SELECT file_path, bytes + COALESCE(length(token_ids), 0) FROM cache_entries WHERE kind = ? AND key = ?")
        else { return }
        var path: String?
        var bytes: Int64 = 0
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        if sqlite3_step(stmt) == SQLITE_ROW {
            path = columnString(stmt, 0)
            bytes = sqlite3_column_int64(stmt, 1)
        } else {
            sqlite3_finalize(stmt)
            return
        }
        sqlite3_finalize(stmt)
        guard let del = prepareLocked(
            "DELETE FROM cache_entries WHERE kind = ? AND key = ?")
        else { return }
        sqlite3_bind_int(del, 1, Int32(kind.rawValue))
        bindString(del, 2, key)
        let removed = sqlite3_step(del) == SQLITE_DONE
        sqlite3_finalize(del)
        if removed {
            if let path { try? FileManager.default.removeItem(atPath: path) }
            updateEntryStatsLocked(kind: kind, entriesDelta: -1, bytesDelta: -bytes)
            if kind == .prefixSnapshot || kind == .prefixTrie {
                // Expert-warm metadata is tied to the snapshot lifetime; never leave orphan rows.
                deleteEntryLocked(kind: .expertWarm, key: key)
            }
        }
    }

    private func purgeExpiredLocked() {
        let now = Date().timeIntervalSince1970
        var expired: [(TTDDCacheKind, String)] = []
        if let stmt = prepareLocked(
            "SELECT kind, key FROM cache_entries WHERE expires_at <= ?")
        {
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_double(stmt, 1, now)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let kindId = Int(sqlite3_column_int(stmt, 0))
                if let kind = TTDDCacheKind(rawValue: kindId),
                    let key = columnString(stmt, 1)
                {
                    expired.append((kind, key))
                }
            }
        }
        for (kind, key) in expired {
            deleteEntryLocked(kind: kind, key: key)
        }
    }

    private func enforceQuotaLocked() {
        purgeExpiredLocked()
        var total: Int64 = 0
        if let stmt = prepareLocked(
            "SELECT COALESCE(SUM(bytes + COALESCE(length(token_ids), 0)), 0) FROM cache_entries")
        {
            if sqlite3_step(stmt) == SQLITE_ROW {
                total = sqlite3_column_int64(stmt, 0)
            }
            sqlite3_finalize(stmt)
        }
        guard total > quotaBytes else { return }
        // Evict chatty/transient metadata first; protect pinned snapshots (kind 0) and the large
        // quantized trunk slab (kind 6) from small-row churn until only protected rows remain.
        var victims: [(TTDDCacheKind, String)] = []
        if let stmt = prepareLocked(
            "SELECT kind, key, bytes + COALESCE(length(token_ids), 0) FROM cache_entries ORDER BY CASE WHEN kind IN (0, 6) THEN 1 ELSE 0 END ASC, last_used ASC")
        {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW, total > quotaBytes {
                guard let kind = TTDDCacheKind(rawValue: Int(sqlite3_column_int(stmt, 0))),
                    let key = columnString(stmt, 1)
                else { continue }
                let bytes = sqlite3_column_int64(stmt, 2)
                victims.append((kind, key))
                total -= bytes
            }
        }
        for (kind, key) in victims {
            deleteEntryLocked(kind: kind, key: key)
        }
    }

    private func prepareLocked(_ sql: String) -> OpaquePointer? {
        guard let db else { return nil }
        var stmt: OpaquePointer?
        guard sqlite3_prepare_v2(db, sql, -1, &stmt, nil) == SQLITE_OK else { return nil }
        return stmt
    }

    private func execLocked(_ sql: String) -> Bool {
        guard let db else { return false }
        return sqlite3_exec(db, sql, nil, nil, nil) == SQLITE_OK
    }

    private func bindString(_ stmt: OpaquePointer?, _ index: Int32, _ value: String) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        _ = value.withCString { sqlite3_bind_text(stmt, index, $0, -1, transient) }
    }

    private func bindBlob(_ stmt: OpaquePointer?, _ index: Int32, _ value: Data?) {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        guard let value else {
            sqlite3_bind_null(stmt, index)
            return
        }
        if value.isEmpty {
            sqlite3_bind_blob(stmt, index, "", 0, transient)
        } else {
            _ = value.withUnsafeBytes { raw in
                sqlite3_bind_blob(stmt, index, raw.baseAddress, Int32(raw.count), transient)
            }
        }
    }

    private func columnString(_ stmt: OpaquePointer?, _ index: Int32) -> String? {
        guard let ptr = sqlite3_column_text(stmt, index) else { return nil }
        return String(cString: ptr)
    }

    private func columnData(_ stmt: OpaquePointer?, _ index: Int32) -> Data? {
        if sqlite3_column_type(stmt, index) == SQLITE_NULL { return nil }
        let count = Int(sqlite3_column_bytes(stmt, index))
        guard count > 0, let ptr = sqlite3_column_blob(stmt, index) else {
            return Data()
        }
        return Data(bytes: ptr, count: count)
    }
}
