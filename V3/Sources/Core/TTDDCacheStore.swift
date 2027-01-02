import CryptoKit
import Darwin
import Foundation
import SQLite3
import Synchronization

/// The ten persistent cache layers tracked by TTDD and shown on the monitor cache page.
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
    case visionEmbedding = 9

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
        case .visionEmbedding: return "vision_embedding"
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
        case .visionEmbedding: return "10 Vision embedding"
        }
    }

    public var defaultTTLSeconds: Double {
        switch self {
        case .prefixSnapshot, .quantizedWeights, .visionEmbedding:
            return 30 * 24 * 3600
        case .prefixTrie, .expertWarm, .expertHotness, .tokenization, .grammar, .exactResponse, .toolCatalog:
            return 7 * 24 * 3600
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
    /// Global-token capacity of one on-chip KV hot ring / RAM page window.
    public let hotWindowTokens: Int?
    /// Engine/profile tag (`mistral-5-nano` or `v3-exact-mxfp4`).
    public let engine: String?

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
        updatedAt: Double? = nil,
        hotWindowTokens: Int? = nil,
        engine: String? = nil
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
        self.hotWindowTokens = hotWindowTokens
        self.engine = engine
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
        var isConfigured = false
        var cachedFingerprint: String?
        var cachedFrontendFingerprint: String?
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
        runtimeIdentity.isConfigured = true
        runtimeIdentity.cachedFingerprint = nil
        runtimeIdentity.cachedFrontendFingerprint = nil
    }

    public static var hasConfiguredRuntimeIdentity: Bool {
        runtimeIdentity.lock.lock()
        defer { runtimeIdentity.lock.unlock() }
        return runtimeIdentity.isConfigured
    }

    /// Resets runtime identity for isolated unit tests so early unconfigured vs configured
    /// fingerprint transitions can be exercised deterministically.
    internal static func resetRuntimeIdentityForTesting() {
        runtimeIdentity.lock.lock()
        runtimeIdentity.modelManifestHash = "none"
        runtimeIdentity.binaryTag = "unknown"
        runtimeIdentity.tokenizerTag = "default"
        runtimeIdentity.templateTag = "default"
        runtimeIdentity.engineProfileTag = "default"
        runtimeIdentity.isConfigured = false
        runtimeIdentity.cachedFingerprint = nil
        runtimeIdentity.cachedFrontendFingerprint = nil
        runtimeIdentity.lock.unlock()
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
        let envModel = envString("TTDD_CACHE_MODEL_TAG")
        let envRank = envString("TTDD_CACHE_RANK")
        let envWorld = envString("TTDD_CACHE_WORLD_SIZE")
        let envManifest = envString("TTDD_CACHE_MODEL_MANIFEST_HASH")
        let envBinary = envString("TTDD_CACHE_BINARY_TAG")
        let envTokenizer = envString("TTDD_CACHE_TOKENIZER_TAG")
        let envTemplate = envString("TTDD_CACHE_TEMPLATE_TAG")
        let envEngine = envString("TTDD_CACHE_ENGINE_PROFILE")
        let hasEnvOverrides = envModel != nil || envRank != nil || envWorld != nil
            || envManifest != nil || envBinary != nil || envTokenizer != nil
            || envTemplate != nil || envEngine != nil

        runtimeIdentity.lock.lock()
        defer { runtimeIdentity.lock.unlock() }
        // Only memoize once `configureRuntimeIdentity` has run and no per-call environment
        // overrides are active; this eliminates stale memoization from early `.shared` touches
        // and preserves live `setenv` behavior in tests/CLI tools.
        if runtimeIdentity.isConfigured, !hasEnvOverrides,
            let cached = runtimeIdentity.cachedFingerprint
        {
            return cached
        }
        let model = envModel ?? "mistral5nano"
        let rank = envRank ?? "0"
        let world = envWorld ?? "4"
        let manifest = envManifest ?? runtimeIdentity.modelManifestHash
        let binary = envBinary ?? runtimeIdentity.binaryTag
        let tokenizer = envTokenizer ?? runtimeIdentity.tokenizerTag
        let template = envTemplate ?? runtimeIdentity.templateTag
        let engine = envEngine ?? runtimeIdentity.engineProfileTag
        let result = "ttdd-cache-v3|\(model)|manifest=\(manifest)|binary=\(binary)"
            + "|tok=\(tokenizer)|tpl=\(template)|engine=\(engine)"
            + "|rank=\(rank)|world=\(world)"
        if runtimeIdentity.isConfigured, !hasEnvOverrides {
            runtimeIdentity.cachedFingerprint = result
        }
        return result
    }

    /// Rank- and execution-profile-independent fingerprint for pure frontend artifacts
    /// (`#5 tokenization`, `#6 grammar`, `#9 tool_catalog`), preserving 100% cache reuse across
    /// `qLoss = 0%..5%`, KV-bit, and MTP transitions while still binding model, manifest, binary,
    /// tokenizer, and chat-template identity.
    public static func frontendFingerprint() -> String {
        if let override = envString("TTDD_CACHE_FINGERPRINT") {
            return override
        }
        let envModel = envString("TTDD_CACHE_MODEL_TAG")
        let envManifest = envString("TTDD_CACHE_MODEL_MANIFEST_HASH")
        let envBinary = envString("TTDD_CACHE_BINARY_TAG")
        let envTokenizer = envString("TTDD_CACHE_TOKENIZER_TAG")
        let envTemplate = envString("TTDD_CACHE_TEMPLATE_TAG")
        let hasEnvOverrides = envModel != nil || envManifest != nil || envBinary != nil
            || envTokenizer != nil || envTemplate != nil

        runtimeIdentity.lock.lock()
        defer { runtimeIdentity.lock.unlock() }
        if runtimeIdentity.isConfigured, !hasEnvOverrides,
            let cached = runtimeIdentity.cachedFrontendFingerprint
        {
            return cached
        }
        let model = envModel ?? "mistral5nano"
        let manifest = envManifest ?? runtimeIdentity.modelManifestHash
        let binary = envBinary ?? runtimeIdentity.binaryTag
        let tokenizer = envTokenizer ?? runtimeIdentity.tokenizerTag
        let template = envTemplate ?? runtimeIdentity.templateTag
        let result = "ttdd-cache-fe-v3|\(model)|manifest=\(manifest)|binary=\(binary)"
            + "|tok=\(tokenizer)|tpl=\(template)"
        if runtimeIdentity.isConfigured, !hasEnvOverrides {
            runtimeIdentity.cachedFrontendFingerprint = result
        }
        return result
    }
}

/// SQLite-indexed, node-local cache store shared by all nine TTDD cache layers.
/// Enforces one combined per-node power-of-2 quota (default 32 GiB) across SQLite values/token IDs and blob files.
public final class TTDDCacheStore: @unchecked Sendable {
    public static let defaultQuotaBytes: Int64 = 32 * 1024 * 1024 * 1024
    /// Maximum blob byte size loaded into a single in-memory `Data` by `fetchData`/`lookupData`/`longestPrefixMatch`
    /// (`512 MiB`; larger quantized trunk slabs stream directly into `MTLBuffer` pointers via `fetchFile`).
    public static let maxInMemoryBlobReadBytes: Int64 = 512 * 1024 * 1024
    private static let blobThreshold = 128 * 1024
    /// Minimum blob byte size before applying `F_NOCACHE` (`256 KiB`). Blobs in `(128 KiB, 256 KiB)`
    /// (such as medium tokenizations, grammars, or structured responses) benefit from macOS unified
    /// buffer cache hits without polluting RAM like multi-megabyte KV/weight slabs.
    internal static let noCacheBlobThresholdBytes: Int64 = 256 * 1024
    private static let schemaVersion: Int32 = 3
    private static let orphanSweepIntervalSeconds: TimeInterval = 300
    private static let walCheckpointThresholdBytes: Int64 = 32 * 1024 * 1024
    private static let asyncFlushIntervalSeconds: TimeInterval = 2.0

    private final class AtomicCounterSlot: @unchecked Sendable {
        let value = Atomic<UInt64>(0)
    }

    private struct TouchKey: Hashable, Sendable {
        let kind: TTDDCacheKind
        let key: String
    }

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
    private var lastStatsFlush: TimeInterval = 0
    private var lastDiskScan: TimeInterval = 0
    private var diskScanDirty = true
    private var lastOrphanSweep: TimeInterval = 0
    private var cachedActualDiskBytes: Int64 = 0
    private var metricsWritePending = false
    private var latestKVStats: TTDDKVStatsFile?
    private let pendingHits: [AtomicCounterSlot] = (0..<TTDDCacheKind.allCases.count).map { _ in AtomicCounterSlot() }
    private let pendingMisses: [AtomicCounterSlot] = (0..<TTDDCacheKind.allCases.count).map { _ in AtomicCounterSlot() }
    private let lastMetricsWriteBits = Atomic<UInt64>(0)
    private var pendingSub: [String: (kind: TTDDCacheKind, hits: UInt64, misses: UInt64)] = [:]
    private var pendingTouches: [TouchKey: TimeInterval] = [:]
    private let metricsQueue = DispatchQueue(label: "ttdd.cache.metrics", qos: .utility)
    private var backgroundFlushTimer: DispatchSourceTimer?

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
        guard self.enabled else {
            // Publish an explicit `enabled: false` metrics receipt when a custom `metricsPath`
            // (or configured cache metrics path) was supplied so `ttdd-monitor` reports `DISABLED`
            // immediately instead of reading a stale previous-run metrics file (`NB-136`).
            if metricsPath != nil || ProcessInfo.processInfo.environment["TTDD_CACHE_METRICS_PATH"] != nil {
                lock.lock()
                maybeWriteMetricsLocked(force: true)
                lock.unlock()
            }
            return
        }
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
            self.cachedActualDiskBytes = Self.scanDirectoryDiskBytes(
                directory: directory, blobDirectory: blobDirectory)
            self.lastDiskScan = Date().timeIntervalSince1970
            self.diskScanDirty = false
            lock.lock()
            maybeWriteMetricsLocked(force: true)
            lock.unlock()
            startBackgroundFlushTimer()
        }
    }

    private func startBackgroundFlushTimer() {
        let timer = DispatchSource.makeTimerSource(queue: metricsQueue)
        timer.schedule(
            deadline: .now() + Self.asyncFlushIntervalSeconds,
            repeating: Self.asyncFlushIntervalSeconds,
            leeway: .milliseconds(250))
        timer.setEventHandler { [weak self] in
            self?.periodicAsyncFlushTick()
        }
        backgroundFlushTimer = timer
        timer.resume()
    }

    private func periodicAsyncFlushTick() {
        guard enabled, operational else { return }
        lock.lock()
        guard db != nil else {
            lock.unlock()
            return
        }
        let hadAny = hasPendingStatsOrTouchesLocked()
        if hadAny {
            if flushPendingStatsLocked() {
                lastStatsFlush = Date().timeIntervalSince1970
            }
            maybeWriteMetricsLocked(force: false)
        }
        lock.unlock()
    }

    deinit {
        if let timer = backgroundFlushTimer {
            timer.setEventHandler {}
            timer.cancel()
            backgroundFlushTimer = nil
        }
        lock.lock()
        if db != nil {
            _ = flushPendingStatsLocked()
        }
        let handle = db
        db = nil
        operational = false
        lock.unlock()
        if let handle {
            sqlite3_close_v2(handle)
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
        pendingHits[kind.rawValue].value.wrappingAdd(count, ordering: .relaxed)
        let now = Date().timeIntervalSince1970
        let lastWrite = Double(bitPattern: lastMetricsWriteBits.load(ordering: .relaxed))
        if now - lastWrite >= 1.5, lock.try() {
            maybeWriteMetricsLocked(force: false)
            lock.unlock()
        }
    }

    public func recordMisses(_ kind: TTDDCacheKind, count: UInt64) {
        guard enabled, operational, count > 0 else { return }
        pendingMisses[kind.rawValue].value.wrappingAdd(count, ordering: .relaxed)
        let now = Date().timeIntervalSince1970
        let lastWrite = Double(bitPattern: lastMetricsWriteBits.load(ordering: .relaxed))
        if now - lastWrite >= 1.5, lock.try() {
            maybeWriteMetricsLocked(force: false)
            lock.unlock()
        }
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

    /// Records hit/miss and returns stored data (lock-free atomic counter update; zero synchronous SQLite UPDATE on calling thread).
    public func lookupData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled, operational else { return nil }
        if let data = fetchData(kind, key: key) {
            recordHits(kind, count: 1)
            return data
        }
        recordMisses(kind, count: 1)
        return nil
    }

    /// Fetch without changing hit/miss counters (callers record hit only after decoding/validating).
    /// File-backed blob reads run outside `lock` so large reads never stall concurrent cache users.
    public func fetchData(_ kind: TTDDCacheKind, key: String) -> Data? {
        guard enabled, operational else { return nil }
        lock.lock()
        guard let meta = lookupEntryMetaLocked(kind: kind, key: key) else {
            lock.unlock()
            return nil
        }
        guard let path = meta.filePath else {
            if meta.inlineValue != nil {
                touchEntryLocked(kind: kind, key: key)
            }
            lock.unlock()
            return meta.inlineValue
        }
        lock.unlock()

        let loaded = Self.readFileNoCache(path, expectedBytes: meta.expectedBytes)
        lock.lock()
        defer { lock.unlock() }
        if let loaded {
            if entryFilePathRawLocked(kind: kind, key: key) == path {
                touchEntryLocked(kind: kind, key: key)
                return loaded
            }
            return loadInlineOrCurrentBlobUnlockedFallbackLocked(kind: kind, key: key)
        }
        if entryFilePathRawLocked(kind: kind, key: key) == path {
            deleteEntryLocked(kind: kind, key: key)
        }
        return nil
    }

    @discardableResult
    public func putData(
        _ kind: TTDDCacheKind,
        key: String,
        data: Data,
        ttlSeconds: Double = 7 * 24 * 3600,
        tokenIDs: [Int]? = nil,
        recordEntryMetrics: Bool = true
    ) -> Bool {
        guard enabled, operational else { return false }
        let tokenCount = tokenIDs?.count ?? 0
        guard tokenCount >= 0, tokenCount <= Int(Int32.max),
            Int64(data.count) <= Self.maxInMemoryBlobReadBytes
        else {
            return false
        }
        let tokenBlob = tokenIDs.map { TTDDCacheKey.encodeTokenIDs($0) }
        if let tokenBlob, tokenBlob.count > Int(Int32.max) {
            return false
        }
        var valueBlob: Data? = data
        var filePath: String? = nil
        if data.count > Self.blobThreshold {
            // Write and fsync large blobs outside `lock` so concurrent lookups/stats never block on SSD I/O.
            let url = blobDirectory.appending(path: "\(kind.id)-\(UUID().uuidString).bin")
            guard Self.writeBlobFileAtomic(data, to: url, directory: blobDirectory) else {
                return false
            }
            filePath = url.path
            valueBlob = nil
        }
        let diskStoredBytes: Int64 = if let filePath,
            let attrs = try? FileManager.default.attributesOfItem(atPath: filePath),
            let diskSize = (attrs[.size] as? NSNumber)?.int64Value,
            diskSize >= Int64(data.count)
        {
            diskSize
        } else {
            Int64(data.count)
        }

        var oldPathToRemove: String? = nil
        var survived = false
        lock.lock()
        guard sqlite3_open_state_locked() else {
            lock.unlock()
            if let filePath { try? FileManager.default.removeItem(atPath: filePath) }
            return false
        }
        let now = Date().timeIntervalSince1970
        let expires = now + max(1, ttlSeconds)
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        let before = entryStatBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let newStatBytes = diskStoredBytes + Int64(tokenBlob?.count ?? 0)
        guard execLocked("BEGIN IMMEDIATE;") else {
            lock.unlock()
            if let filePath { try? FileManager.default.removeItem(atPath: filePath) }
            return false
        }
        let wrote = writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenCount,
            tokenIDs: tokenBlob, value: valueBlob, filePath: filePath,
            bytes: diskStoredBytes, createdAt: now, expiresAt: expires)
        if wrote, recordEntryMetrics {
            updateEntryStatsLocked(
                kind: kind, entriesDelta: existed ? 0 : 1,
                bytesDelta: newStatBytes - (before ?? 0))
        }
        if wrote, execLocked("COMMIT;") {
            if let previousPath, previousPath != filePath {
                oldPathToRemove = previousPath
            }
        } else {
            _ = execLocked("ROLLBACK;")
            lock.unlock()
            if let filePath { try? FileManager.default.removeItem(atPath: filePath) }
            return false
        }
        purgeExpiredLocked()
        enforceQuotaLocked()
        survived = entryExistsLocked(kind: kind, key: key)
        if survived, let filePath {
            survived = entryFilePathRawLocked(kind: kind, key: key) == filePath
        }
        maybeSweepOrphansAndCheckpointWALLocked(now: now)
        maybeWriteMetricsLocked(force: false)
        lock.unlock()

        if let oldPathToRemove {
            try? FileManager.default.removeItem(atPath: oldPathToRemove)
        }
        return survived
    }

    public func discard(_ kind: TTDDCacheKind, key: String) {
        guard enabled, operational else { return }
        lock.lock()
        defer { lock.unlock() }
        deleteEntryLocked(kind: kind, key: key)
        maybeWriteMetricsLocked(force: false)
    }

    /// Returns a cache file URL and records hit/miss via lock-free atomic counters.
    public func lookupFile(_ kind: TTDDCacheKind, key: String) -> URL? {
        guard enabled, operational else { return nil }
        lock.lock()
        let url = fetchFileLocked(kind: kind, key: key)
        lock.unlock()
        if let url {
            recordHits(kind, count: 1)
            return url
        }
        recordMisses(kind, count: 1)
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
        guard enabled, operational, bytes > 0 else { return false }
        let tokenCount = tokenIDs?.count ?? 0
        guard tokenCount >= 0, tokenCount <= Int(Int32.max) else { return false }
        let tokenBlob = tokenIDs.map { TTDDCacheKey.encodeTokenIDs($0) }
        if let tokenBlob, tokenBlob.count > Int(Int32.max) {
            return false
        }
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
        let actualFileBytes: Int64
        if let attrs = try? FileManager.default.attributesOfItem(atPath: finalURL.path),
            let diskSize = (attrs[.size] as? NSNumber)?.int64Value,
            diskSize > 0
        {
            actualFileBytes = max(bytes, diskSize)
        } else {
            if finalURL.path.hasPrefix(blobDirectory.path) {
                try? FileManager.default.removeItem(at: finalURL)
            }
            return false
        }

        var oldPathToRemove: String? = nil
        lock.lock()
        guard sqlite3_open_state_locked() else {
            lock.unlock()
            if finalURL.path.hasPrefix(blobDirectory.path) {
                try? FileManager.default.removeItem(at: finalURL)
            }
            return false
        }
        let now = Date().timeIntervalSince1970
        let exp = now + max(1, ttlSeconds)
        let previousPath = entryFilePathRawLocked(kind: kind, key: key)
        let before = entryStatBytesLocked(kind: kind, key: key)
        let existed = before != nil
        let newStatBytes = actualFileBytes + Int64(tokenBlob?.count ?? 0)
        guard execLocked("BEGIN IMMEDIATE;") else {
            lock.unlock()
            if finalURL.path.hasPrefix(blobDirectory.path) {
                try? FileManager.default.removeItem(at: finalURL)
            }
            return false
        }
        let wrote = writeEntryLocked(
            kind: kind, key: key, tokenCount: tokenCount,
            tokenIDs: tokenBlob, value: nil, filePath: finalURL.path,
            bytes: actualFileBytes, createdAt: now, expiresAt: exp)
        if wrote {
            updateEntryStatsLocked(
                kind: kind, entriesDelta: existed ? 0 : 1,
                bytesDelta: newStatBytes - (before ?? 0))
        }
        if wrote, execLocked("COMMIT;") {
            if let previousPath, previousPath != finalURL.path {
                oldPathToRemove = previousPath
            }
        } else {
            _ = execLocked("ROLLBACK;")
            lock.unlock()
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
        let survived: Bool
        if entryExistsLocked(kind: kind, key: key),
            let registeredPath = entryFilePathRawLocked(kind: kind, key: key),
            URL(fileURLWithPath: registeredPath).standardizedFileURL.path
                == finalURL.standardizedFileURL.path
        {
            survived = true
        } else {
            survived = false
        }
        maybeSweepOrphansAndCheckpointWALLocked(now: now)
        maybeWriteMetricsLocked(force: false)
        lock.unlock()
        if let oldPathToRemove {
            try? FileManager.default.removeItem(atPath: oldPathToRemove)
        }
        return survived
    }

    public func temporaryBlobURL() -> URL {
        blobDirectory.appending(path: "tmp-\(UUID().uuidString).bin")
    }

    /// Finds the longest cached prefix snapshot matching `promptTokens` across the requested kinds.
    /// Does not modify hit/miss counters; the caller records hit/miss for the selected kind.
    /// Uses candidate token lengths + hash point lookups instead of scanning every token_ids/value BLOB,
    /// and reads multi-MB snapshot blob files outside `lock` so concurrent cache callers are not blocked.
    /// Lightweight selection counterpart to `longestPrefixMatch` that validates only
    /// SQLite metadata and returns the longest matching aligned prefix length without
    /// loading the snapshot blob. Callers then load exactly one key via `fetchData`.
    public func longestPrefixTokenCount(
        kinds: [TTDDCacheKind],
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil
    ) -> Int? {
        guard enabled, operational, promptTokens.count > 1 else { return nil }
        let maxLen = min(promptTokens.count - 1, min(maxTokenCount ?? Int(Int32.max), Int(Int32.max)))
        let minLen = max(0, minTokenCount)
        guard maxLen >= minLen else { return nil }
        lock.lock()
        purgeExpiredLocked()
        let now = Date().timeIntervalSince1970
        var lengths = Set<Int>()
        for kind in kinds {
            guard let stmt = prepareLocked(
                "SELECT DISTINCT token_count FROM cache_entries WHERE kind = ? AND token_count >= ? AND token_count > 0 AND token_count <= ? AND expires_at > ? ORDER BY token_count DESC")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(clamping: minLen))
            sqlite3_bind_int(stmt, 3, Int32(clamping: maxLen))
            sqlite3_bind_double(stmt, 4, now)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let len = Int(sqlite3_column_int(stmt, 0))
                if len > 0 && len <= maxLen { lengths.insert(len) }
            }
        }
        lock.unlock()
        for len in lengths.sorted(by: >) {
            let hash = TTDDCacheKey.prefixHash(tokenIDs: promptTokens.prefix(len))
            lock.lock()
            var matched = false
            let checkNow = Date().timeIntervalSince1970
            for kind in kinds {
                guard let stmt = prepareLocked(
                    "SELECT token_ids, expires_at FROM cache_entries WHERE kind = ? AND key = ? AND token_count = ? AND expires_at > ?")
                else { continue }
                sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
                bindString(stmt, 2, hash)
                sqlite3_bind_int(stmt, 3, Int32(clamping: len))
                sqlite3_bind_double(stmt, 4, checkNow)
                if sqlite3_step(stmt) == SQLITE_ROW,
                   let tokensBlob = columnData(stmt, 0),
                   let storedTokens = TTDDCacheKey.decodeTokenIDs(tokensBlob),
                   storedTokens.count == len,
                   Array(promptTokens.prefix(len)) == storedTokens
                {
                    sqlite3_finalize(stmt)
                    matched = true
                    break
                }
                sqlite3_finalize(stmt)
            }
            lock.unlock()
            if matched { return len }
        }
        return nil
    }

    public func longestPrefixMatch(
        kinds: [TTDDCacheKind],
        promptTokens: [Int],
        minTokenCount: Int = 0,
        maxTokenCount: Int? = nil
    ) -> (kind: TTDDCacheKind, key: String, tokenCount: Int, data: Data)? {
        guard enabled, operational, promptTokens.count > 1 else { return nil }
        let maxLen = min(promptTokens.count - 1, min(maxTokenCount ?? Int(Int32.max), Int(Int32.max)))
        let minLen = max(0, minTokenCount)
        guard maxLen >= minLen else { return nil }

        lock.lock()
        purgeExpiredLocked()
        let now = Date().timeIntervalSince1970
        var lengths = Set<Int>()
        for kind in kinds {
            guard let stmt = prepareLocked(
                "SELECT DISTINCT token_count FROM cache_entries WHERE kind = ? AND token_count >= ? AND token_count > 0 AND token_count <= ? AND expires_at > ? ORDER BY token_count DESC")
            else { continue }
            defer { sqlite3_finalize(stmt) }
            sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
            sqlite3_bind_int(stmt, 2, Int32(clamping: minLen))
            sqlite3_bind_int(stmt, 3, Int32(clamping: maxLen))
            sqlite3_bind_double(stmt, 4, now)
            while sqlite3_step(stmt) == SQLITE_ROW {
                let len = Int(sqlite3_column_int(stmt, 0))
                if len > 0 && len <= maxLen { lengths.insert(len) }
            }
        }
        let sortedLengths = lengths.sorted(by: >)
        lock.unlock()

        for len in sortedLengths {
            let hash = TTDDCacheKey.prefixHash(tokenIDs: promptTokens.prefix(len))
            for kind in kinds {
                lock.lock()
                var matched = false
                var path: String?
                var value: Data?
                var tokensBlob: Data?
                var expectedBytes: Int64 = 0
                let checkNow = Date().timeIntervalSince1970
                if let stmt = prepareLocked(
                    "SELECT file_path, value, token_ids, bytes FROM cache_entries WHERE kind = ? AND key = ? AND token_count = ? AND expires_at > ?")
                {
                    sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
                    bindString(stmt, 2, hash)
                    sqlite3_bind_int(stmt, 3, Int32(clamping: len))
                    sqlite3_bind_double(stmt, 4, checkNow)
                    if sqlite3_step(stmt) == SQLITE_ROW {
                        path = columnString(stmt, 0)
                        value = columnData(stmt, 1)
                        tokensBlob = columnData(stmt, 2)
                        expectedBytes = sqlite3_column_int64(stmt, 3)
                        matched = true
                    }
                    sqlite3_finalize(stmt)
                }
                guard matched,
                    let tokensBlob,
                    let storedTokens = TTDDCacheKey.decodeTokenIDs(tokensBlob),
                    storedTokens.count == len,
                    Array(promptTokens.prefix(len)) == storedTokens
                else {
                    lock.unlock()
                    continue
                }
                guard let blobPath = path else {
                    if let value {
                        touchEntryLocked(kind: kind, key: hash)
                        maybeWriteMetricsLocked(force: false)
                        lock.unlock()
                        return (kind, hash, len, value)
                    }
                    lock.unlock()
                    continue
                }
                lock.unlock()

                let loaded = Self.readFileNoCache(blobPath, expectedBytes: expectedBytes)
                lock.lock()
                if let loaded {
                    touchEntryLocked(kind: kind, key: hash)
                    maybeWriteMetricsLocked(force: false)
                    lock.unlock()
                    return (kind, hash, len, loaded)
                }
                if entryFilePathRawLocked(kind: kind, key: hash) == blobPath {
                    // Phantom/stale/zero-byte/corrupt-size file-backed row: prune immediately and keep searching.
                    deleteEntryLocked(kind: kind, key: hash)
                }
                lock.unlock()
            }
        }
        return nil
    }

    // MARK: - Metrics

    public func snapshotMetrics() -> TTDDCacheMetricsFile {
        let actual = enabled
            ? Self.scanDirectoryDiskBytes(directory: directory, blobDirectory: blobDirectory)
            : 0
        lock.lock()
        cachedActualDiskBytes = actual
        let metrics = buildMetricsLocked(actualBytes: actual)
        lock.unlock()
        return metrics
    }

    public func flushMetrics() {
        guard enabled else { return }
        lock.lock()
        defer { lock.unlock() }
        maybeWriteMetricsLocked(force: true)
    }

    /// Publishes the owning TTDD process's KV cache stats into the cache metrics JSON so the
    /// monitor cache page can show per-node KV mode/RAM/disk state. Safe to call periodically.
    public func updateKVStats(_ stats: TTDDKVStatsFile?, force: Bool = true) {
        lock.lock()
        latestKVStats = stats
        maybeWriteMetricsLocked(force: force)
        lock.unlock()
    }

    /// Runs a passive WAL checkpoint; call between requests/idle (autocheckpoint is disabled).
    public func checkpoint() {
        guard enabled, operational else { return }
        lock.lock()
        defer { lock.unlock() }
        _ = flushPendingStatsLocked()
        lastStatsFlush = Date().timeIntervalSince1970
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
        lastOrphanSweep = Date().timeIntervalSince1970
        purgeExpiredLocked()
        recomputeEntryStatsLocked()
        return true
    }

    /// Periodic orphan-blob sweep and WAL size check; safe to call on demand or during writes.
    public func sweepOrphanBlobs(minimumAgeSeconds: TimeInterval = 60) {
        guard enabled, operational else { return }
        lock.lock()
        cleanupOrphanBlobsLocked(minimumAgeSeconds: minimumAgeSeconds)
        lastOrphanSweep = Date().timeIntervalSince1970
        lock.unlock()
    }

    private func maybeSweepOrphansAndCheckpointWALLocked(now: TimeInterval) {
        if now - lastOrphanSweep >= Self.orphanSweepIntervalSeconds {
            lastOrphanSweep = now
            cleanupOrphanBlobsLocked(minimumAgeSeconds: 60)
        }
        let walOverhead = Self.sqliteOverheadDiskBytes(directory: directory)
        if walOverhead >= Self.walCheckpointThresholdBytes {
            _ = execLocked("PRAGMA wal_checkpoint(PASSIVE);")
        }
    }

    private func cleanupOrphanBlobsLocked(minimumAgeSeconds: TimeInterval = 60) {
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
        for name in names where name.hasSuffix(".bin") || name.hasPrefix(".tmp-") || name.hasPrefix("tmp-") {
            let url = blobDirectory.appending(path: name)
            if referenced.contains(url.standardizedFileURL.path) { continue }
            // Avoid racing an in-progress writer from another process sharing the directory.
            if minimumAgeSeconds > 0,
                let attrs = try? FileManager.default.attributesOfItem(atPath: url.path),
                let modified = attrs[.modificationDate] as? Date,
                now.timeIntervalSince(modified) < minimumAgeSeconds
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
        if Int64(data.count) >= Self.noCacheBlobThresholdBytes {
            _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        }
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

    /// Reads a blob file (applying `F_NOCACHE` only when `>= 256 KiB`), rejecting zero-length files,
    /// unexpected file sizes, and blobs larger than `maximumBytes` BEFORE allocating memory.
    static func readFileNoCache(
        _ path: String,
        expectedBytes: Int64? = nil,
        maximumBytes: Int64 = TTDDCacheStore.maxInMemoryBlobReadBytes
    ) -> Data? {
        let fd = Darwin.open(path, O_RDONLY)
        guard fd >= 0 else { return nil }
        defer { Darwin.close(fd) }
        var st = stat()
        let maxCap = min(maximumBytes, Int64(Int32.max))
        guard Darwin.fstat(fd, &st) == 0,
            (st.st_mode & S_IFMT) == S_IFREG,
            st.st_size > 0,
            Int64(st.st_size) <= maxCap
        else { return nil }
        if let expectedBytes, expectedBytes > 0, Int64(st.st_size) != expectedBytes {
            return nil
        }
        let targetNoCacheBytes = expectedBytes ?? Int64(st.st_size)
        if targetNoCacheBytes >= Self.noCacheBlobThresholdBytes {
            _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        }
        let size = Int(st.st_size)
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
        if !force, now - lastMetricsWrite < 1.5 { return }
        if metricsWritePending, !force { return }
        metricsWritePending = true
        lastMetricsWrite = now
        lastMetricsWriteBits.store(now.bitPattern, ordering: .relaxed)
        // Background `DispatchSourceTimer` flushes pending atomic hit/miss counters and coalesced
        // `last_used` touches every ~2 s off the calling thread; only force synchronous flush here
        // when `force == true` (`flushMetrics`/`checkpoint`/`deinit`).
        if force {
            if flushPendingStatsLocked() {
                lastStatsFlush = now
            }
        }
        let shouldRescanDisk = force || diskScanDirty || (now - lastDiskScan >= 30.0)
        if shouldRescanDisk {
            diskScanDirty = false
            lastDiskScan = now
        }
        let fallbackActual = cachedActualDiskBytes
        let baseMetrics = buildMetricsLocked(actualBytes: fallbackActual)
        let path = metricsPath
        let dir = directory
        let blobDir = blobDirectory
        let isEnabled = enabled
        metricsQueue.async { [weak self] in
            let scannedActual: Int64
            if !isEnabled {
                scannedActual = 0
            } else if shouldRescanDisk {
                scannedActual = Self.scanDirectoryDiskBytes(directory: dir, blobDirectory: blobDir)
            } else {
                scannedActual = fallbackActual
            }
            let metrics = TTDDCacheMetricsFile(
                rank: baseMetrics.rank,
                enabled: baseMetrics.enabled,
                operational: baseMetrics.operational,
                quotaBytes: baseMetrics.quotaBytes,
                usedBytes: baseMetrics.usedBytes,
                actualBytes: scannedActual,
                updatedAt: baseMetrics.updatedAt,
                caches: baseMetrics.caches,
                subCaches: baseMetrics.subCaches,
                kv: baseMetrics.kv
            )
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
            self.cachedActualDiskBytes = scannedActual
            self.metricsWritePending = false
            self.lock.unlock()
        }
    }

    private func hasPendingStatsOrTouchesLocked() -> Bool {
        if !pendingSub.isEmpty || !pendingTouches.isEmpty { return true }
        for idx in 0..<TTDDCacheKind.allCases.count {
            if pendingHits[idx].value.load(ordering: .relaxed) > 0 { return true }
            if pendingMisses[idx].value.load(ordering: .relaxed) > 0 { return true }
        }
        return false
    }

    @discardableResult
    private func flushPendingTouchesOnlyLocked() -> Bool {
        guard !pendingTouches.isEmpty else { return true }
        let snapshot = pendingTouches
        for (tk, touchedAt) in snapshot {
            guard let stmt = prepareLocked(
                "UPDATE cache_entries SET last_used = ?, expires_at = CASE WHEN expires_at > last_used THEN expires_at + (? - last_used) ELSE expires_at END WHERE kind = ? AND key = ?")
            else {
                return false
            }
            sqlite3_bind_double(stmt, 1, touchedAt)
            sqlite3_bind_double(stmt, 2, touchedAt)
            sqlite3_bind_int(stmt, 3, Int32(tk.kind.rawValue))
            bindString(stmt, 4, tk.key)
            let rc = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
            if rc != SQLITE_DONE {
                return false
            }
        }
        pendingTouches.removeAll(keepingCapacity: true)
        return true
    }

    @discardableResult
    internal func flushPendingStatsLocked() -> Bool {
        var snappedHits = [UInt64](repeating: 0, count: TTDDCacheKind.allCases.count)
        var snappedMisses = [UInt64](repeating: 0, count: TTDDCacheKind.allCases.count)
        var any = !pendingSub.isEmpty || !pendingTouches.isEmpty
        for kind in TTDDCacheKind.allCases {
            let h = pendingHits[kind.rawValue].value.exchange(0, ordering: .acquiringAndReleasing)
            let m = pendingMisses[kind.rawValue].value.exchange(0, ordering: .acquiringAndReleasing)
            snappedHits[kind.rawValue] = h
            snappedMisses[kind.rawValue] = m
            if h > 0 || m > 0 { any = true }
        }
        guard any else { return true }

        let restoreAtomicDeltas = { [pendingHits, pendingMisses] in
            for kind in TTDDCacheKind.allCases {
                let h = snappedHits[kind.rawValue]
                let m = snappedMisses[kind.rawValue]
                if h > 0 { pendingHits[kind.rawValue].value.wrappingAdd(h, ordering: .relaxed) }
                if m > 0 { pendingMisses[kind.rawValue].value.wrappingAdd(m, ordering: .relaxed) }
            }
        }

        guard execLocked("BEGIN IMMEDIATE;") else {
            restoreAtomicDeltas()
            return false
        }
        var ok = true
        for kind in TTDDCacheKind.allCases {
            let h = snappedHits[kind.rawValue]
            let m = snappedMisses[kind.rawValue]
            guard h > 0 || m > 0 else { continue }
            guard let stmt = prepareLocked(
                "UPDATE cache_stats SET hits = hits + ?, misses = misses + ? WHERE kind = ?")
            else {
                ok = false
                break
            }
            sqlite3_bind_int64(stmt, 1, Int64(bitPattern: min(h, UInt64(Int64.max))))
            sqlite3_bind_int64(stmt, 2, Int64(bitPattern: min(m, UInt64(Int64.max))))
            sqlite3_bind_int(stmt, 3, Int32(kind.rawValue))
            let rc = sqlite3_step(stmt)
            sqlite3_finalize(stmt)
            if rc != SQLITE_DONE {
                ok = false
                break
            }
        }
        if ok {
            for (name, entry) in pendingSub {
                guard let ins = prepareLocked(
                    "INSERT OR IGNORE INTO cache_substats(name, kind, hits, misses) VALUES (?, ?, 0, 0)")
                else {
                    ok = false
                    break
                }
                bindString(ins, 1, name)
                sqlite3_bind_int(ins, 2, Int32(entry.kind.rawValue))
                let insRC = sqlite3_step(ins)
                sqlite3_finalize(ins)
                if insRC != SQLITE_DONE {
                    ok = false
                    break
                }
                guard let upd = prepareLocked(
                    "UPDATE cache_substats SET hits = hits + ?, misses = misses + ? WHERE name = ?")
                else {
                    ok = false
                    break
                }
                sqlite3_bind_int64(upd, 1, Int64(bitPattern: min(entry.hits, UInt64(Int64.max))))
                sqlite3_bind_int64(upd, 2, Int64(bitPattern: min(entry.misses, UInt64(Int64.max))))
                bindString(upd, 3, name)
                let updRC = sqlite3_step(upd)
                sqlite3_finalize(upd)
                if updRC != SQLITE_DONE {
                    ok = false
                    break
                }
            }
        }
        if ok, !pendingTouches.isEmpty {
            ok = flushPendingTouchesOnlyLocked()
        }
        guard ok, execLocked("COMMIT;") else {
            _ = execLocked("ROLLBACK;")
            restoreAtomicDeltas()
            return false
        }
        pendingSub.removeAll(keepingCapacity: true)
        return true
    }

    private func buildMetricsLocked(actualBytes: Int64) -> TTDDCacheMetricsFile {
        var stats: [String: TTDDCacheStat] = [:]
        var used: Int64 = 0
        for kind in TTDDCacheKind.allCases {
            let row = statRowLocked(kind: kind)
            used += row.bytes
            let pendingH = kind.rawValue < pendingHits.count
                ? pendingHits[kind.rawValue].value.load(ordering: .relaxed) : 0
            let pendingM = kind.rawValue < pendingMisses.count
                ? pendingMisses[kind.rawValue].value.load(ordering: .relaxed) : 0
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
            actualBytes: enabled ? actualBytes : 0,
            updatedAt: Date().timeIntervalSince1970, caches: stats,
            subCaches: subStats.isEmpty ? nil : subStats,
            kv: latestKVStats)
    }

    private static func sqliteOverheadDiskBytes(directory: URL) -> Int64 {
        var total: Int64 = 0
        let fm = FileManager.default
        for suffix in ["cache.sqlite", "cache.sqlite-wal", "cache.sqlite-shm"] {
            let url = directory.appending(path: suffix)
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
                let size = (attrs[.size] as? NSNumber)?.int64Value,
                size > 0
            {
                total += size
            }
        }
        return total
    }

    private static func scanDirectoryDiskBytes(directory: URL, blobDirectory: URL) -> Int64 {
        var total = sqliteOverheadDiskBytes(directory: directory)
        let fm = FileManager.default
        func add(_ url: URL) {
            if let attrs = try? fm.attributesOfItem(atPath: url.path),
                let size = (attrs[.size] as? NSNumber)?.int64Value
            {
                total += size
            }
        }
        if let names = try? fm.contentsOfDirectory(atPath: blobDirectory.path) {
            for name in names where name.hasSuffix(".bin") || name.hasPrefix(".tmp-") || name.hasPrefix("tmp-") {
                add(blobDirectory.appending(path: name))
            }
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
            "SELECT file_path, last_used, expires_at FROM cache_entries WHERE kind = ? AND key = ?")
        else { return false }
        let now = Date().timeIntervalSince1970
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        let row = sqlite3_step(stmt) == SQLITE_ROW
        let path = row ? columnString(stmt, 0) : nil
        let lastUsed = row ? sqlite3_column_double(stmt, 1) : 0
        let rawExpires = row ? sqlite3_column_double(stmt, 2) : 0
        sqlite3_finalize(stmt)
        guard row else { return false }
        let effectiveExpires = effectiveExpiresAtLocked(
            kind: kind, key: key, lastUsed: lastUsed, expiresAt: rawExpires)
        if effectiveExpires <= now {
            deleteEntryLocked(kind: kind, key: key)
            return false
        }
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
        guard let stmt = prepareLocked(
            "SELECT file_path, bytes, last_used, expires_at FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            sqlite3_finalize(stmt)
            return nil
        }
        let path = columnString(stmt, 0)
        let expectedBytes = sqlite3_column_int64(stmt, 1)
        let lastUsed = sqlite3_column_double(stmt, 2)
        let rawExpires = sqlite3_column_double(stmt, 3)
        sqlite3_finalize(stmt)
        let effectiveExpires = effectiveExpiresAtLocked(
            kind: kind, key: key, lastUsed: lastUsed, expiresAt: rawExpires)
        if effectiveExpires <= Date().timeIntervalSince1970 {
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        guard let path else { return nil }
        var st = stat()
        guard path.withCString({ lstat($0, &st) }) == 0,
            (st.st_mode & S_IFMT) == S_IFREG,
            st.st_size > 0,
            (expectedBytes <= 0 || Int64(st.st_size) == expectedBytes)
        else {
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        touchEntryLocked(kind: kind, key: key)
        return URL(fileURLWithPath: path)
    }

    private func lookupEntryMetaLocked(
        kind: TTDDCacheKind, key: String
    ) -> (inlineValue: Data?, filePath: String?, expectedBytes: Int64)? {
        guard let stmt = prepareLocked(
            "SELECT value, file_path, expires_at, bytes, last_used FROM cache_entries WHERE kind = ? AND key = ?")
        else { return nil }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        guard sqlite3_step(stmt) == SQLITE_ROW else {
            sqlite3_finalize(stmt)
            return nil
        }
        let rawExpires = sqlite3_column_double(stmt, 2)
        let path = columnString(stmt, 1)
        let value = columnData(stmt, 0)
        let expectedBytes = sqlite3_column_int64(stmt, 3)
        let lastUsed = sqlite3_column_double(stmt, 4)
        sqlite3_finalize(stmt)
        let effectiveExpires = effectiveExpiresAtLocked(
            kind: kind, key: key, lastUsed: lastUsed, expiresAt: rawExpires)
        if effectiveExpires <= Date().timeIntervalSince1970 {
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        return (value, path, expectedBytes)
    }

    private func loadInlineOrCurrentBlobUnlockedFallbackLocked(kind: TTDDCacheKind, key: String) -> Data? {
        guard let meta = lookupEntryMetaLocked(kind: kind, key: key) else { return nil }
        if let path = meta.filePath {
            if let data = Self.readFileNoCache(path, expectedBytes: meta.expectedBytes) {
                touchEntryLocked(kind: kind, key: key)
                return data
            }
            deleteEntryLocked(kind: kind, key: key)
            return nil
        }
        if meta.inlineValue != nil {
            touchEntryLocked(kind: kind, key: key)
        }
        return meta.inlineValue
    }

    private func effectiveExpiresAtLocked(
        kind: TTDDCacheKind, key: String, lastUsed: Double, expiresAt: Double
    ) -> Double {
        guard let touched = pendingTouches[TouchKey(kind: kind, key: key)],
            touched > lastUsed, expiresAt > lastUsed
        else {
            return expiresAt
        }
        return expiresAt + (touched - lastUsed)
    }

    private func touchEntryLocked(kind: TTDDCacheKind, key: String) {
        // Coalesce sliding-TTL `last_used` touches in memory; flushed asynchronously every ~2 s
        // by `backgroundFlushTimer` (and before LRU quota eviction / `checkpoint` / `deinit`),
        // removing per-lookup synchronous SQLite WAL writes from the Rank-0 serving thread!
        pendingTouches[TouchKey(kind: kind, key: key)] = Date().timeIntervalSince1970
    }

    @discardableResult
    private func writeEntryLocked(
        kind: TTDDCacheKind, key: String, tokenCount: Int, tokenIDs: Data?,
        value: Data?, filePath: String?, bytes: Int64, createdAt: Double, expiresAt: Double
    ) -> Bool {
        pendingTouches.removeValue(forKey: TouchKey(kind: kind, key: key))
        guard tokenCount >= 0, tokenCount <= Int(Int32.max) else { return false }
        if let tokenIDs, tokenIDs.count > Int(Int32.max) { return false }
        if let value, value.count > Int(Int32.max) { return false }
        guard let stmt = prepareLocked(
            "INSERT OR REPLACE INTO cache_entries(kind, key, token_count, token_ids, value, file_path, bytes, created_at, last_used, expires_at) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)")
        else { return false }
        defer { sqlite3_finalize(stmt) }
        sqlite3_bind_int(stmt, 1, Int32(kind.rawValue))
        bindString(stmt, 2, key)
        sqlite3_bind_int(stmt, 3, Int32(tokenCount))
        guard bindBlob(stmt, 4, tokenIDs), bindBlob(stmt, 5, value) else {
            return false
        }
        if let filePath {
            bindString(stmt, 6, filePath)
        } else {
            sqlite3_bind_null(stmt, 6)
        }
        sqlite3_bind_int64(stmt, 7, bytes)
        sqlite3_bind_double(stmt, 8, createdAt)
        sqlite3_bind_double(stmt, 9, createdAt)
        sqlite3_bind_double(stmt, 10, expiresAt)
        let ok = sqlite3_step(stmt) == SQLITE_DONE
        if ok { diskScanDirty = true }
        return ok
    }

    private func deleteEntryLocked(kind: TTDDCacheKind, key: String) {
        pendingTouches.removeValue(forKey: TouchKey(kind: kind, key: key))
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
            diskScanDirty = true
            if let path { try? FileManager.default.removeItem(atPath: path) }
            updateEntryStatsLocked(kind: kind, entriesDelta: -1, bytesDelta: -bytes)
            if kind == .prefixSnapshot || kind == .prefixTrie {
                // Expert-warm metadata is tied to the snapshot lifetime; never leave orphan rows.
                deleteEntryLocked(kind: .expertWarm, key: key)
            }
        }
    }

    private func purgeExpiredLocked() {
        if !pendingTouches.isEmpty {
            _ = flushPendingTouchesOnlyLocked()
        }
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
        var logicalTotal: Int64 = 0
        if let stmt = prepareLocked(
            "SELECT COALESCE(SUM(bytes + COALESCE(length(token_ids), 0)), 0) FROM cache_entries")
        {
            if sqlite3_step(stmt) == SQLITE_ROW {
                logicalTotal = sqlite3_column_int64(stmt, 0)
            }
            sqlite3_finalize(stmt)
        }
        // Account for SQLite DB + WAL + SHM physical overhead whenever WAL/DB growth pushes physical
        // usage above quota; never let steady-state SQLite metadata pages prevent inserting small rows
        // into deliberate micro-quotas unless WAL/DB exceeds both `quotaBytes` and `1 MiB`.
        let rawOverhead = Self.sqliteOverheadDiskBytes(directory: directory)
        let countedOverhead = rawOverhead >= (1024 * 1024) ? min(rawOverhead, quotaBytes) : 0
        var total = logicalTotal + countedOverhead
        guard total > quotaBytes else { return }
        // Evict unpinned bulk blobs (`#2 prefix_trie` = 1, `#8 exact_response` = 7) first; protect
        // compact high-hit metadata & post-projector vision embeddings (`#3..#6`, `#9..#10` = kinds 2,3,4,5,8,9)
        // second; and protect pinned snapshots (`#1` = 0) and quantized trunk slabs (`#7` = 6) until last.
        var victims: [(TTDDCacheKind, String)] = []
        if let stmt = prepareLocked(
            "SELECT kind, key, bytes + COALESCE(length(token_ids), 0) FROM cache_entries ORDER BY CASE WHEN kind IN (0, 6) THEN 2 WHEN kind IN (2, 3, 4, 5, 8, 9) THEN 1 ELSE 0 END ASC, last_used ASC")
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

    @discardableResult
    private func bindBlob(_ stmt: OpaquePointer?, _ index: Int32, _ value: Data?) -> Bool {
        let transient = unsafeBitCast(-1, to: sqlite3_destructor_type.self)
        guard let value else {
            return sqlite3_bind_null(stmt, index) == SQLITE_OK
        }
        guard let byteCount = Int32(exactly: value.count) else {
            return false
        }
        if value.isEmpty {
            return sqlite3_bind_blob(stmt, index, "", 0, transient) == SQLITE_OK
        } else {
            return value.withUnsafeBytes { raw in
                sqlite3_bind_blob(stmt, index, raw.baseAddress, byteCount, transient) == SQLITE_OK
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
