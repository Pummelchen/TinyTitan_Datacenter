import CryptoKit
import Foundation

/// Dynamic gauge and cache-page maxima for `ttdd-monitor`, backed by a JSON configuration file
/// that is checked for updates every `reloadIntervalSeconds` (default 60 s) via SHA-256 digest.
///
/// All default cache and KV capacity ceilings follow power-of-2 boundaries (`32 GiB` / `128 GiB`,
/// `512 MiB` / `2 GiB`, `2048 MiB` / `8 GiB`, `8 GiB` / `32 GiB`, `16 GiB` / `64 GiB`).
struct MonitorCacheMaxima: Codable, Equatable, Sendable {
    /// Per-node SQLite persistent cache quota bar maximum in GiB (default `32` GiB/node -> `128` GiB cluster).
    var sqliteNodeMaxGiB: Double = 32.0
    /// Optional explicit 4-node cluster SQLite bar maximum in GiB (`nil` => `4 * sqliteNodeMaxGiB` = `128` GiB).
    var sqliteClusterMaxGiB: Double? = nil

    /// Per-node KV + DSA Indexer RAM bar maximum in `[DCP]`/V3 mode in MiB (default `1,024` MiB/node -> `4` GiB cluster).
    var kvRamDcpNodeMaxMiB: Double = 1_024.0
    /// Optional explicit 4-node cluster KV + Indexer RAM bar maximum in `[DCP]`/V3 mode in GiB (`nil` => `4` GiB).
    var kvRamDcpClusterMaxGiB: Double? = nil

    /// Per-node KV + DSA Indexer RAM bar maximum in `[4x1M]` shared mode in MiB (default `2048` MiB/node -> `8` GiB cluster).
    var kvRamSharedNodeMaxMiB: Double = 2_048.0
    /// Optional explicit 4-node cluster KV + Indexer RAM bar maximum in `[4x1M]` shared mode in GiB (`nil` => `8` GiB).
    var kvRamSharedClusterMaxGiB: Double? = nil

    /// Per-node KV disk spill / backing store bar maximum in `[DCP]` mode in GiB (default `8` GiB/node -> `32` GiB cluster).
    var kvDiskDcpNodeMaxGiB: Double = 8.0
    /// Per-node KV disk spill / backing store bar maximum in `[4x1M]` shared mode in GiB (default `16` GiB/node -> `64` GiB cluster).
    var kvDiskSharedNodeMaxGiB: Double = 16.0

    /// Optional per-node SSD total capacity override in GiB (`nil` uses live `statfs` hardware total capacity).
    var ssdNodeMaxGiB: Double? = nil
    /// Free-SSD warning threshold ratio (`0.0..<1.0`, default `0.10` = warn below 10% free).
    var ssdLowFreeWarnRatio: Double = 0.10

    /// Full-scale hit-rate bar ceiling in percent (`1.0...100.0`, default `100.0`).
    var hitRateMaxPercent: Double = 100.0
    /// Maximum age in seconds before a cache metrics snapshot is marked `STALE` (default `15.0` s).
    var staleAfterSeconds: Double = 15.0

    var resolvedSqliteNodeMaxBytes: Double {
        sqliteNodeMaxGiB * 1_073_741_824.0
    }

    var resolvedSqliteClusterMaxBytes: Double {
        (sqliteClusterMaxGiB ?? (sqliteNodeMaxGiB * 4.0)) * 1_073_741_824.0
    }

    func resolvedNodeKvRamMaxBytes(sharedMode: Bool) -> Double {
        let mib = sharedMode ? kvRamSharedNodeMaxMiB : kvRamDcpNodeMaxMiB
        return mib * 1_048_576.0
    }

    func resolvedClusterKvRamMaxBytes(anySharedMode: Bool) -> Double {
        if anySharedMode {
            let gib = kvRamSharedClusterMaxGiB ?? ((kvRamSharedNodeMaxMiB * 4.0) / 1_024.0)
            return gib * 1_073_741_824.0
        }
        let gib = kvRamDcpClusterMaxGiB ?? ((kvRamDcpNodeMaxMiB * 4.0) / 1_024.0)
        return gib * 1_073_741_824.0
    }

    func resolvedNodeKvDiskMaxBytes(sharedMode: Bool) -> Double {
        let gib = sharedMode ? kvDiskSharedNodeMaxGiB : kvDiskDcpNodeMaxGiB
        return gib * 1_073_741_824.0
    }
}

struct MonitorGaugeMaxima: Codable, Equatable, Sendable {
    var prefillTokPerSecMax: Double = 25.0
    var decodeTokPerSecMax: Double = 25.0
    var tb4GbpsMax: Double = 80.0
    var ssdMaxGBs: Double = 1.5
    var socMaxGBs: Double = 100.0
    var aneMaxGBs: Double = 64.0
}

struct MonitorV2Maxima: Codable, Equatable, Sendable {
    var sessionsMax: Int = 16
    var indexerTokensMax: Int = 65_536
    var kvTokensMax: Int = 65_536
    /// Supports both baseline `4,032 MiB` and `V2-M5.5` `.shifted4160` (`4,160.0625 MiB` <= `4,224 MiB` `wired_lwm_mb`).
    var iogpuMaxMiB: Double = 4_224.0

    static let `default` = MonitorV2Maxima()
}

struct MonitorDynamicConfig: Codable, Equatable, Sendable {
    static let defaultReloadIntervalSeconds: Double = 60.0
    static let defaultFileName = "ttdd-monitor-config.json"

    /// Interval between SHA-256 file change checks in seconds (default `60` s = 1 minute).
    var reloadIntervalSeconds: Double = MonitorDynamicConfig.defaultReloadIntervalSeconds
    var gauges: MonitorGaugeMaxima = MonitorGaugeMaxima()
    var cache: MonitorCacheMaxima = MonitorCacheMaxima()
    var v2: MonitorV2Maxima = .default

    static let `default` = MonitorDynamicConfig()

    /// Partial-JSON overlay used so operators can edit or specify a subset of keys in
    /// `ttdd-monitor-config.json` while unspecified keys fall back cleanly to defaults.
    private struct PartialCache: Codable {
        var sqliteNodeMaxGib: Double?
        var sqliteClusterMaxGib: Double?
        var kvRamDcpNodeMaxMib: Double?
        var kvRamDcpClusterMaxGib: Double?
        var kvRamSharedNodeMaxMib: Double?
        var kvRamSharedClusterMaxGib: Double?
        var kvDiskDcpNodeMaxGib: Double?
        var kvDiskSharedNodeMaxGib: Double?
        var ssdNodeMaxGib: Double?
        var ssdLowFreeWarnRatio: Double?
        var hitRateMaxPercent: Double?
        var staleAfterSeconds: Double?
    }

    private struct PartialGauges: Codable {
        var prefillTokPerSecMax: Double?
        var decodeTokPerSecMax: Double?
        var tb4GbpsMax: Double?
        var ssdMaxGbS: Double?
        var socMaxGbS: Double?
        var aneMaxGbS: Double?
    }

    private struct PartialV2: Codable {
        var sessionsMax: Int?
        var indexerTokensMax: Int?
        var kvTokensMax: Int?
        // JSONDecoder `.convertFromSnakeCase` maps `iogpu_max_mib` to `iogpuMaxMib`.
        var iogpuMaxMib: Double?
    }

    private struct PartialRoot: Codable {
        var reloadIntervalSeconds: Double?
        var gauges: PartialGauges?
        var cache: PartialCache?
        var v2: PartialV2?
    }

    private static func positiveFinite(_ value: Double?, fallback: Double, minFloor: Double = 1e-6) -> Double {
        guard let value, value.isFinite, value >= minFloor else { return fallback }
        return value
    }

    private static func optionalPositiveFinite(_ value: Double?) -> Double? {
        guard let value, value.isFinite, value > 0 else { return nil }
        return value
    }

    static func decodeMerged(from data: Data) throws -> MonitorDynamicConfig {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        let partial = try decoder.decode(PartialRoot.self, from: data)
        var out = MonitorDynamicConfig.default

        out.reloadIntervalSeconds = positiveFinite(
            partial.reloadIntervalSeconds,
            fallback: out.reloadIntervalSeconds,
            minFloor: 1.0
        )

        if let g = partial.gauges {
            out.gauges.prefillTokPerSecMax = positiveFinite(
                g.prefillTokPerSecMax, fallback: out.gauges.prefillTokPerSecMax)
            out.gauges.decodeTokPerSecMax = positiveFinite(
                g.decodeTokPerSecMax, fallback: out.gauges.decodeTokPerSecMax)
            out.gauges.tb4GbpsMax = positiveFinite(
                g.tb4GbpsMax, fallback: out.gauges.tb4GbpsMax)
            out.gauges.ssdMaxGBs = positiveFinite(
                g.ssdMaxGbS, fallback: out.gauges.ssdMaxGBs)
            out.gauges.socMaxGBs = positiveFinite(
                g.socMaxGbS, fallback: out.gauges.socMaxGBs)
            out.gauges.aneMaxGBs = positiveFinite(
                g.aneMaxGbS, fallback: out.gauges.aneMaxGBs)
        }

        if let c = partial.cache {
            out.cache.sqliteNodeMaxGiB = positiveFinite(
                c.sqliteNodeMaxGib, fallback: out.cache.sqliteNodeMaxGiB)
            out.cache.sqliteClusterMaxGiB = optionalPositiveFinite(c.sqliteClusterMaxGib)
            out.cache.kvRamDcpNodeMaxMiB = positiveFinite(
                c.kvRamDcpNodeMaxMib, fallback: out.cache.kvRamDcpNodeMaxMiB)
            out.cache.kvRamDcpClusterMaxGiB = optionalPositiveFinite(c.kvRamDcpClusterMaxGib)
            out.cache.kvRamSharedNodeMaxMiB = positiveFinite(
                c.kvRamSharedNodeMaxMib, fallback: out.cache.kvRamSharedNodeMaxMiB)
            out.cache.kvRamSharedClusterMaxGiB = optionalPositiveFinite(c.kvRamSharedClusterMaxGib)
            out.cache.kvDiskDcpNodeMaxGiB = positiveFinite(
                c.kvDiskDcpNodeMaxGib, fallback: out.cache.kvDiskDcpNodeMaxGiB)
            out.cache.kvDiskSharedNodeMaxGiB = positiveFinite(
                c.kvDiskSharedNodeMaxGib, fallback: out.cache.kvDiskSharedNodeMaxGiB)
            out.cache.ssdNodeMaxGiB = optionalPositiveFinite(c.ssdNodeMaxGib)
            if let ratio = c.ssdLowFreeWarnRatio, ratio.isFinite, ratio >= 0.0, ratio < 1.0 {
                out.cache.ssdLowFreeWarnRatio = ratio
            }
            if let pct = c.hitRateMaxPercent, pct.isFinite, pct >= 1.0, pct <= 100.0 {
                out.cache.hitRateMaxPercent = pct
            }
            out.cache.staleAfterSeconds = positiveFinite(
                c.staleAfterSeconds, fallback: out.cache.staleAfterSeconds, minFloor: 1.0)
        }
        if let v = partial.v2 {
            if let value = v.sessionsMax, value > 0 { out.v2.sessionsMax = value }
            if let value = v.indexerTokensMax, value > 0 { out.v2.indexerTokensMax = value }
            if let value = v.kvTokensMax, value > 0 { out.v2.kvTokensMax = value }
            out.v2.iogpuMaxMiB = positiveFinite(
                v.iogpuMaxMib, fallback: out.v2.iogpuMaxMiB)
        }
        return out
    }

    static func defaultJSONData() -> Data {
        let text = """
            {
              "reload_interval_seconds": 60,
              "gauges": {
                "prefill_tok_per_sec_max": 25.0,
                "decode_tok_per_sec_max": 25.0,
                "tb4_gbps_max": 80.0,
                "ssd_max_gb_s": 1.5,
                "soc_max_gb_s": 100.0,
                "ane_max_gb_s": 64.0
              },
              "cache": {
                "sqlite_node_max_gib": 32.0,
                "sqlite_cluster_max_gib": 128.0,
                "kv_ram_dcp_node_max_mib": 1024.0,
                "kv_ram_dcp_cluster_max_gib": 4.0,
                "kv_ram_shared_node_max_mib": 2048.0,
                "kv_ram_shared_cluster_max_gib": 8.0,
                "kv_disk_dcp_node_max_gib": 8.0,
                "kv_disk_shared_node_max_gib": 16.0,
                "ssd_node_max_gib": null,
                "ssd_low_free_warn_ratio": 0.10,
                "hit_rate_max_percent": 100.0,
                "stale_after_seconds": 15.0
              },
              "v2": {
                "sessions_max": 16,
                "indexer_tokens_max": 65536,
                "kv_tokens_max": 65536,
                "iogpu_max_mib": 4224.0
              }
            }
            """ + "\n"
        return Data(text.utf8)
    }
}

/// Periodically checks `ttdd-monitor-config.json` (every `reloadIntervalSeconds`, default 60 s)
/// by comparing its SHA-256 digest and hot-reloading `MonitorDynamicConfig` only when the file content changes.
final class MonitorConfigLoader: @unchecked Sendable {
    private let explicitPath: URL?
    private let searchDirectories: [URL]
    private let bootstrapIfMissing: Bool
    private let lock = NSLock()
    private var currentConfig: MonitorDynamicConfig
    private var lastSHA256: String?
    private var lastCheckMonotonicSeconds: Double?
    private(set) var activeURL: URL?

    init(
        explicitPath: String? = nil,
        searchDirectoriesOverride: [URL]? = nil,
        bootstrapIfMissing: Bool = false,
        initialConfig: MonitorDynamicConfig = .default
    ) {
        let env = ProcessInfo.processInfo.environment
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else if let envPath = env["TTDD_MONITOR_CONFIG_PATH"], !envPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: envPath)
        } else {
            self.explicitPath = nil
        }

        if let searchDirectoriesOverride {
            self.searchDirectories = searchDirectoriesOverride
        } else {
            var dirs: [URL] = []
            if let metricsDir = env["TTDD_METRICS_DIR"], !metricsDir.isEmpty {
                dirs.append(URL(fileURLWithPath: metricsDir, isDirectory: true))
            }
            dirs.append(
                FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory))
            dirs.append(
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
                    .appending(path: "run", directoryHint: .isDirectory))
            dirs.append(
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
                    .appending(path: "config", directoryHint: .isDirectory))
            self.searchDirectories = dirs
        }
        self.bootstrapIfMissing = bootstrapIfMissing
        self.currentConfig = initialConfig
    }

    static func sha256Hex(_ data: Data) -> String {
        let digest = SHA256.hash(data: data)
        return digest.map { String(format: "%02x", $0) }.joined()
    }

    func current() -> MonitorDynamicConfig {
        lock.lock()
        let copy = currentConfig
        lock.unlock()
        return copy
    }

    func currentSHA256() -> String? {
        lock.lock()
        let copy = lastSHA256
        lock.unlock()
        return copy
    }

    @discardableResult
    func refreshIfNeeded(
        nowMonotonicSeconds: Double = Double(DispatchTime.now().uptimeNanoseconds) / 1_000_000_000.0,
        force: Bool = false
    ) -> (config: MonitorDynamicConfig, reloaded: Bool) {
        lock.lock()
        defer { lock.unlock() }

        if !force,
            let lastCheck = lastCheckMonotonicSeconds,
            nowMonotonicSeconds >= lastCheck,
            (nowMonotonicSeconds - lastCheck) < currentConfig.reloadIntervalSeconds
        {
            return (currentConfig, false)
        }
        lastCheckMonotonicSeconds = nowMonotonicSeconds

        guard let targetURL = resolveConfigURL() else {
            return (currentConfig, false)
        }
        activeURL = targetURL

        guard let data = try? Data(contentsOf: targetURL) else {
            return (currentConfig, false)
        }
        let digest = Self.sha256Hex(data)
        if digest == lastSHA256 {
            return (currentConfig, false)
        }
        // Only adopt and latch `lastSHA256` when the JSON parses cleanly; an in-progress editor write
        // or syntax error preserves the last valid configuration and retries on the next check.
        guard let decoded = try? MonitorDynamicConfig.decodeMerged(from: data) else {
            return (currentConfig, false)
        }
        currentConfig = decoded
        lastSHA256 = digest
        return (currentConfig, true)
    }

    private func resolveConfigURL() -> URL? {
        let fm = FileManager.default
        if let explicitPath {
            if fm.fileExists(atPath: explicitPath.path) {
                return explicitPath
            }
            if bootstrapIfMissing {
                let parent = explicitPath.deletingLastPathComponent()
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: parent.path, isDirectory: &isDir), isDir.boolValue {
                    try? MonitorDynamicConfig.defaultJSONData().write(to: explicitPath, options: .atomic)
                    if fm.fileExists(atPath: explicitPath.path) {
                        return explicitPath
                    }
                }
            }
            return nil
        }

        for dir in searchDirectories {
            let candidate = dir.appending(path: MonitorDynamicConfig.defaultFileName)
            if fm.fileExists(atPath: candidate.path) {
                return candidate
            }
        }

        if bootstrapIfMissing {
            for dir in searchDirectories {
                var isDir: ObjCBool = false
                if fm.fileExists(atPath: dir.path, isDirectory: &isDir), isDir.boolValue {
                    let candidate = dir.appending(path: MonitorDynamicConfig.defaultFileName)
                    try? MonitorDynamicConfig.defaultJSONData().write(to: candidate, options: .atomic)
                    if fm.fileExists(atPath: candidate.path) {
                        return candidate
                    }
                }
            }
        }
        return nil
    }
}
