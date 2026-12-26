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

public struct TTDDCacheMetricsFile: Codable, Sendable {
    public let rank: Int
    public let enabled: Bool
    public let quotaBytes: Int64
    public let usedBytes: Int64
    public let updatedAt: Double
    public let caches: [String: TTDDCacheStat]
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
    }

    private static let runtimeIdentity = RuntimeIdentity()

    /// Registers runtime-verified model/binary/tokenizer/template identity components
    /// before the first cache store is opened. Environment overrides take precedence.
    public static func configureRuntimeIdentity(
        modelManifestHash: String? = nil,
        binaryTag: String? = nil,
        tokenizerTag: String? = nil,
        templateTag: String? = nil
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
    }

    /// Stable engine/model fingerprint. Override with `TTDD_CACHE_FINGERPRINT` if needed.
    public static func fingerprint() -> String {
        let env = ProcessInfo.processInfo.environment
        if let override = env["TTDD_CACHE_FINGERPRINT"], !override.isEmpty {
            return override
        }
        runtimeIdentity.lock.lock()
        let runtimeModelManifest = runtimeIdentity.modelManifestHash
        let runtimeBinary = runtimeIdentity.binaryTag
        let runtimeTokenizer = runtimeIdentity.tokenizerTag
        let runtimeTemplate = runtimeIdentity.templateTag
        runtimeIdentity.lock.unlock()
        let loss = env["TTDD_NANO_QUALITY_LOSS_PCT"] ?? "0"
        let kv = env["TTDD_NANO_KV_BITS"] ?? "8"
        let mtp = env["TTDD_NANO_MTP"] ?? "auto"
        let mtpK = env["TTDD_NANO_MTP_K"] ?? "auto"
        let model = env["TTDD_CACHE_MODEL_TAG"] ?? "mistral5nano"
        let rank = env["TTDD_CACHE_RANK"] ?? "0"
        let world = env["TTDD_CACHE_WORLD_SIZE"] ?? "4"
        let manifest = env["TTDD_CACHE_MODEL_MANIFEST_HASH"] ?? runtimeModelManifest
        let binary = env["TTDD_CACHE_BINARY_TAG"] ?? runtimeBinary
        let tokenizer = env["TTDD_CACHE_TOKENIZER_TAG"] ?? runtimeTokenizer
        let template = env["TTDD_CACHE_TEMPLATE_TAG"] ?? runtimeTemplate
        return "ttdd-cache-v2|\(model)|manifest=\(manifest)|binary=\(binary)"
            + "|tok=\(tokenizer)|tpl=\(template)|loss=\(loss)|kv=\(kv)"
            + "|mtp=\(mtp)|mtpK=\(mtpK)|rank=\(rank)|world=\(world)"
    }
}

/// SQLite-indexed, node-local cache store shared by all nine TTDD cache layers.
/// Enforces one combined per-node quota (default 16 GiB) across SQLite values and blob files.
public final class TTDDCacheStore: @unchecked Sendable {
    public static let defaultQuotaBytes: Int64 = 16 * 1024 * 1024 * 1024
    private static let blobThreshold = 128 * 1024

    public let directory: URL
    public let blobDirectory: URL
    public let metricsPath: URL
    public let quotaBytes: Int64
    public let rank: Int
    public let enabled: Bool

    private let lock = NSLock()
    private var db: OpaquePointer?
    private var lastMetricsWrite: TimeInterval = 0
    private var metricsWritePending = false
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
        let quota = Int64(env["TTDD_CACHE_QUOTA_BYTES"] ?? "") ?? defaultQuotaBytes
        let rank = Int(env["TTDD_CACHE_RANK"] ?? "") ?? 0
        return TTDDCacheStore(
            directory: dir, metricsPath: metrics, quotaBytes: max(1, quota),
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
        self.quotaBytes = quotaBytes
        self.rank = rank
        self.enabled = enabled
        self.fingerprint = TTDDCacheKey.fingerprint()
        guard enabled else { return }
        do {
            try FileManager.default.createDirectory(
                at: blobDirectory, withIntermediateDirectories: true)
        } catch {
            return
        }
        openDatabase()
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
        guard enabled, count > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        guard let stmt = prepareLocked(
            "UPDATE cache_stats SET hits = hits + ? WHERE kind = ?")
        else { return }
        sqlite3_bind_int64(stmt, 1, Int64(count))
        sqlite3_bind_int(stmt, 2, Int32(kind.rawValue))
        _ = sqlite3_step(stmt)
        sqlite3_finalize(stmt)
        maybeWriteMetricsLocked(force: false)
    }

    public func recordMisses(_ kind: TTDDCacheKind, count: UInt64) {
        guard enabled, count > 0 else { return }
        lock.lock()
        defer { lock.unlock() }
        guard let stmt = prepareLocked(
            "UPDATE cache_stats SET misses = misses + ? WHERE kind = ?")
        else { return }
        sqlite3_bind_int64(stmt, 1, Int64(count))
        sqlite3_bind_int(stmt, 2, Int32(kind.rawValue))
        _ = sqlite3_step(stmt)
        sqlite3_finalize(stmt)
        maybeWriteMetricsLocked(force: false)
    }

    public func contains(_ kind: TTDDCacheKind, key: String) -> Bool {
        guard enabled else { return false }
        lock.lock()
        defer { lock.unlock() }
        purgeExpiredLocked()
        return entryExistsLocked(kind: kind, key: key)
    }

    /// Records hit/miss and returns stored data.
    public func lookupData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled else { return nil }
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

    /// Fetch without changing hit/miss counters.
    public func fetchData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled else { return nil }
        lock.lock()
        defer { lock.unlock() }
        return loadEntryLocked(kind: kind, key: key)
    }

    public func putData(
        _ kind: TTDDCacheKind,
        key: String,
        data: Data,
        ttlSeconds: Double = 7 * 24 * 3600,
        tokenIDs: [Int]? = nil,
        recordEntryMetrics: Bool = true
    ) {
        guard enabled else { return }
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
        let before = entryBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenIDs?.count ?? 0,
            tokenIDs: tokenBlob, value: valueBlob, filePath: filePath,
            bytes: Int64(data.count), createdAt: now, expiresAt: expires)
        if let previousPath, previousPath != filePath {
            try? FileManager.default.removeItem(atPath: previousPath)
        }

        if recordEntryMetrics {
            updateEntryStatsLocked(
                kind: kind, entriesDelta: existed ? 0 : 1,
                bytesDelta: Int64(data.count) - (before ?? 0))
        }
        enforceQuotaLocked()
        maybeWriteMetricsLocked(force: true)
    }

    public func discard(_ kind: TTDDCacheKind, key: String) {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        deleteEntryLocked(kind: kind, key: key)
        maybeWriteMetricsLocked(force: true)
    }

    /// Returns a cache file URL and records hit/miss.
    public func lookupFile(_ kind: TTDDCacheKind, key: String) -> URL? {
        guard enabled else { return nil }
        lock.lock()
        defer { lock.unlock() }
        if let path = entryFilePathLocked(kind: kind, key: key),
            FileManager.default.fileExists(atPath: path)
        {
            touchEntryLocked(kind: kind, key: key)
            bumpStatLocked(kind: kind, hit: true, miss: false)
            maybeWriteMetricsLocked(force: false)
            return URL(fileURLWithPath: path)
        }
        bumpStatLocked(kind: kind, hit: false, miss: true)
        maybeWriteMetricsLocked(force: false)
        return nil
    }

    /// Registers a completed file as a cache entry (moves it into the blob directory when
    /// it is not already inside).
    @discardableResult
    public func registerFile(
        _ kind: TTDDCacheKind,
        key: String,
        fileURL: URL,
        bytes: Int64,
        ttlSeconds: Double = 30 * 24 * 3600,
        tokenIDs: [Int]? = nil
    ) -> Bool {
        guard enabled else { return false }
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
        let before = entryBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        let tokenBlob = tokenIDs.map { TTDDCacheKey.encodeTokenIDs($0) }
        writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenIDs?.count ?? 0,
            tokenIDs: tokenBlob, value: nil, filePath: finalURL.path,
            bytes: bytes, createdAt: now, expiresAt: exp)
        if let previousPath, previousPath != Optional(finalURL.path) {
            try? FileManager.default.removeItem(atPath: previousPath)
        }
        updateEntryStatsLocked(
            kind: kind, entriesDelta: existed ? 0 : 1,
            bytesDelta: bytes - (before ?? 0))
        enforceQuotaLocked()
        maybeWriteMetricsLocked(force: true)
        return true
    }

    public func temporaryBlobURL() -> URL {
        blobDirectory.appending(path: "tmp-\(UUID().uuidString).bin")
    }

    /// Finds the longest cached prefix snapshot matching `promptTokens` across the requested kinds.
    /// Does not modify hit/miss counters; the caller records hit/miss for the selected kind.
    public func longestPrefixMatch(
        kinds: [TTDDCacheKind],
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil
    ) -> (kind: TTDDCacheKind, key: String, tokenCount: Int, data: Data)? {
        guard enabled, promptTokens.count > 1 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        purgeExpiredLocked()
        let maxLen = min(promptTokens.count - 1, maxTokenCount ?? Int.max)
        guard maxLen >= max(0, minTokenCount) else { return nil }
        var candidates: [(kind: TTDDCacheKind, key: String, len: Int, path: String?, value: Data?, tokenIDs: Data?)] = []
        for kind in kinds {
            guard let stmt = prepareLocked(
                "SELECT key, token_count, file_path, value, token_ids FROM cache_entries WHERE kind = ? AND token_count >= ? AND token_count > 0 AND token_count <= ? AND expires_at > ? ORDER BY token_count DESC")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(max(0, minTokenCount)))
            sqlite3_bind_int(stmt, 3, Int32(maxLen))
            sqlite3_bind_double(stmt, 4, Date().timeIntervalSince1970)
            while sqlite3_step(stmt) == SQLITE_ROW {
                guard let key = columnString(stmt, 0) else { continue }
                let len = Int(sqlite3_column_int(stmt, 1))
                let path = columnString(stmt, 2)
                let value = columnData(stmt, 3)
                let tokenIDs = columnData(stmt, 4)
                candidates.append((kind, key, len, path, value, tokenIDs))
            }
        }
        candidates.sort { $0.len > $1.len }
        var hashCache: [Int: String] = [:]
        for cand in candidates {
            guard let tokensBlob = cand.tokenIDs,
                let storedTokens = TTDDCacheKey.decodeTokenIDs(tokensBlob),
                storedTokens.count == cand.len
            else { continue }
            guard Array(promptTokens.prefix(cand.len)) == storedTokens else { continue }
            let hash: String
            if let cached = hashCache[cand.len] {
                hash = cached
            } else {
                hash = TTDDCacheKey.prefixHash(tokenIDs: promptTokens.prefix(cand.len))
                hashCache[cand.len] = hash
            }
            guard hash == cand.key else { continue }
            let data: Data?
            if let path = cand.path {
                data = try? Data(contentsOf: URL(fileURLWithPath: path), options: [.mappedIfSafe])
            } else {
                data = cand.value
            }
            guard let data else { continue }
            touchEntryLocked(kind: cand.kind, key: cand.key)
            return (cand.kind, cand.key, cand.len, data)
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

    /// Runs a passive WAL checkpoint; call between requests/idle (autocheckpoint is disabled).
    public func checkpoint() {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        _ = execLocked("PRAGMA wal_checkpoint(PASSIVE);")
    }

    // MARK: - SQLite internals

    private func openDatabase() {
        let dbURL = directory.appending(path: "cache.sqlite")
        var handle: OpaquePointer?
        let flags = SQLITE_OPEN_READWRITE | SQLITE_OPEN_CREATE | SQLITE_OPEN_FULLMUTEX
        guard sqlite3_open_v2(dbURL.path, &handle, flags, nil) == SQLITE_OK, let handle else {
            if let handle { sqlite3_close(handle) }
            return
        }
        db = handle
        _ = execLocked("PRAGMA journal_mode=WAL;")
        _ = execLocked("PRAGMA synchronous=NORMAL;")
        _ = execLocked("PRAGMA busy_timeout=5000;")
        _ = execLocked("PRAGMA wal_autocheckpoint=0;")
        _ = execLocked(
            "CREATE TABLE IF NOT EXISTS cache_entries(kind INTEGER NOT NULL, key TEXT NOT NULL, token_count INTEGER NOT NULL DEFAULT 0, token_ids BLOB, value BLOB, file_path TEXT, bytes INTEGER NOT NULL DEFAULT 0, created_at REAL NOT NULL, last_used REAL NOT NULL, expires_at REAL NOT NULL, PRIMARY KEY(kind, key));")
        _ = execLocked(
            "CREATE INDEX IF NOT EXISTS idx_cache_entries_lru ON cache_entries(last_used);")
        _ = execLocked(
            "CREATE INDEX IF NOT EXISTS idx_cache_entries_prefix ON cache_entries(kind, token_count DESC);")
        _ = execLocked(
            "CREATE TABLE IF NOT EXISTS cache_stats(kind INTEGER PRIMARY KEY, hits INTEGER NOT NULL DEFAULT 0, misses INTEGER NOT NULL DEFAULT 0, entries INTEGER NOT NULL DEFAULT 0, bytes INTEGER NOT NULL DEFAULT 0);")
        for kind in TTDDCacheKind.allCases {
            _ = execLocked(
                "INSERT OR IGNORE INTO cache_stats(kind, hits, misses, entries, bytes) VALUES (\(kind.rawValue), 0, 0, 0, 0);")
        }
        cleanupOrphanBlobsLocked()
        purgeExpiredLocked()
        recomputeEntryStatsLocked()
        maybeWriteMetricsLocked(force: true)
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

    private func sqlite3_open_state_locked() -> Bool {
        db != nil
    }

    private func maybeWriteMetricsLocked(force: Bool) {
        let now = Date().timeIntervalSince1970
        if !force, now - lastMetricsWrite < 0.1 { return }
        if metricsWritePending, !force { return }
        metricsWritePending = true
        lastMetricsWrite = now
        let metrics = buildMetricsLocked()
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(metrics) else {
            metricsWritePending = false
            return
        }
        let path = metricsPath
        metricsQueue.async { [weak self] in
            let temp = path.appendingPathExtension("tmp-\(UUID().uuidString)")
            do {
                try data.write(to: temp, options: [.atomic])
                _ = try FileManager.default.replaceItemAt(path, withItemAt: temp)
            } catch {
                try? data.write(to: path, options: [.atomic])
                try? FileManager.default.removeItem(at: temp)
            }
            guard let self else { return }
            self.lock.lock()
            self.metricsWritePending = false
            self.lock.unlock()
        }
    }

    private func buildMetricsLocked() -> TTDDCacheMetricsFile {
        var stats: [String: TTDDCacheStat] = [:]
        var used: Int64 = 0
        for kind in TTDDCacheKind.allCases {
            let row = statRowLocked(kind: kind)
            used += row.bytes
            stats[kind.id] = TTDDCacheStat(
                id: kind.id, kindId: kind.rawValue, label: kind.label,
                hits: row.hits, misses: row.misses, entries: row.entries, bytes: row.bytes)
        }
        return TTDDCacheMetricsFile(
            rank: rank, enabled: enabled, quotaBytes: quotaBytes, usedBytes: used,
            updatedAt: Date().timeIntervalSince1970, caches: stats)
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
                "UPDATE cache_stats SET entries = (SELECT COUNT(*) FROM cache_entries WHERE kind = ?), bytes = (SELECT COALESCE(SUM(bytes), 0) FROM cache_entries WHERE kind = ?) WHERE kind = ?")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
            _ = sqlite3_step(stmt)
        }
    }

    private func entryBytesLocked(kind: TTDDCacheKind, key: String) -> Int64? {
        guard let stmt = prepareLocked(
            "SELECT bytes FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return sqlite3_column_int64(stmt, 0)
    }

    private func entryExistsLocked(kind: TTDDCacheKind, key: String) -> Bool {
        guard let stmt = prepareLocked(
            "SELECT 1 FROM cache_entries WHERE kind = ? AND key = ? AND expires_at > ?")
        else { return false }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        sqlite3_bind_double(stmt, 3, Date().timeIntervalSince1970)
        return sqlite3_step(stmt) == SQLITE_ROW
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

    private func entryFilePathLocked(kind: TTDDCacheKind, key: String) -> String? {
        guard let stmt = prepareLocked(
            "SELECT file_path FROM cache_entries WHERE kind = ? AND key = ? AND expires_at > ?")
        else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        sqlite3_bind_double(stmt, 3, Date().timeIntervalSince1970)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        return columnString(stmt, 0)
    }

    private func loadEntryLocked(kind: TTDDCacheKind, key: String) -> Data? {
        guard let stmt = prepareLocked(
            "SELECT value, file_path, expires_at FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else { return nil }
        let expires = sqlite3_column_double(stmt, 2)
        if expires <= Date().timeIntervalSince1970 {
            return nil
        }
        if let path = columnString(stmt, 1) {
            return try? Data(contentsOf: URL(fileURLWithPath: path), options: [.mappedIfSafe])
        }
        return columnData(stmt, 0)
    }

    private func touchEntryLocked(kind: TTDDCacheKind, key: String) {
        guard let stmt = prepareLocked(
            "UPDATE cache_entries SET last_used = ? WHERE kind = ? AND key = ?")
        else { return }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_double(stmt, 1, Date().timeIntervalSince1970)
        sqlite3_bind_int(stmt, 2, Int32(kind.rawValue))
        bindString(stmt, 3, key)
        _ = sqlite3_step(stmt)
    }

    private func writeEntryLocked(
        kind: TTDDCacheKind, key: String, tokenCount: Int, tokenIDs: Data?,
        value: Data?, filePath: String?, bytes: Int64, createdAt: Double, expiresAt: Double
    ) {
        guard let stmt = prepareLocked(
            "INSERT OR REPLACE INTO cache_entries(kind, key, token_count, token_ids, value, file_path, bytes, created_at, last_used, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
        else { return }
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
        _ = sqlite3_step(stmt)
    }

    private func deleteEntryLocked(kind: TTDDCacheKind, key: String) {
        guard let stmt = prepareLocked(
            "SELECT file_path, bytes FROM cache_entries WHERE kind = ? AND key = ?")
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
        defer { sqlite3_finalize(del) }
        sqlite3_bind_int(del, 1, Int32(kind.rawValue))
        bindString(del, 2, key)
        if sqlite3_step(del) == SQLITE_DONE {
            if let path { try? FileManager.default.removeItem(atPath: path) }
            updateEntryStatsLocked(kind: kind, entriesDelta: -1, bytesDelta: -bytes)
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
        var total: Int64 = 0
        if let stmt = prepareLocked("SELECT COALESCE(SUM(bytes), 0) FROM cache_entries"),
            sqlite3_step(stmt) == SQLITE_ROW
        {
            total = sqlite3_column_int64(stmt, 0)
            sqlite3_finalize(stmt)
        }
        guard total > quotaBytes else { return }
        var victims: [(TTDDCacheKind, String)] = []
        if let stmt = prepareLocked(
            "SELECT kind, key FROM cache_entries ORDER BY last_used ASC")
        {
            defer { sqlite3_finalize(stmt) }
            while sqlite3_step(stmt) == SQLITE_ROW, total > quotaBytes {
                guard let kind = TTDDCacheKind(rawValue: Int(sqlite3_column_int(stmt, 0))),
                    let key = columnString(stmt, 1)
                else { continue }
                let bytes = entryBytesLocked(kind: kind, key: key) ?? 0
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
        let count = Int(sqlite3_column_bytes(stmt, index))
        guard count > 0, let ptr = sqlite3_column_blob(stmt, index) else {
            return count == 0 ? Data() : nil
        }
        return Data(bytes: ptr, count: count)
    }
}
