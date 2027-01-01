import Foundation

struct TTDDCacheStatFile: Codable, Sendable {
    let id: String?
    let kindId: Int?
    let label: String?
    let hits: UInt64
    let misses: UInt64
    let entries: Int?
    let bytes: Int64?

    var total: UInt64 {
        hits + misses
    }

    var hitRate: Double? {
        total > 0 ? Double(hits) / Double(total) : nil
    }
}

struct TTDDKVStatsFile: Codable, Sendable {
    let kvBits: Int?
    let indexerBits: Int?
    let sessions: Int?
    let contextLimit: Int?
    let hotBytes: Int64?
    let indexerBytes: Int64?
    let diskBytes: Int64?
    let diskFiles: Int?
    let maxContextBytes: Int64?
    let sharedMode: Bool?
    let updatedAt: Double?
    let hotWindowTokens: Int?
    let engine: String?

    init(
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

struct TTDDCacheMetricsFile: Codable, Sendable {
    let rank: Int?
    let enabled: Bool?
    let operational: Bool?
    let quotaBytes: Int64?
    let usedBytes: Int64?
    let actualBytes: Int64?
    let updatedAt: Double?
    let caches: [String: TTDDCacheStatFile]
    let subCaches: [String: TTDDCacheStatFile]?
    let kv: TTDDKVStatsFile?
    /// Node-local age (`max(0, nodeClock - updatedAt)`) computed on the producing node so
    /// remote freshness/LIVE-STALE checks never depend on cross-node NTP alignment (NB-150).
    var observedAgeSeconds: Double? = nil

    init(
        rank: Int? = nil,
        enabled: Bool? = nil,
        operational: Bool? = nil,
        quotaBytes: Int64? = nil,
        usedBytes: Int64? = nil,
        actualBytes: Int64? = nil,
        updatedAt: Double? = nil,
        caches: [String: TTDDCacheStatFile],
        subCaches: [String: TTDDCacheStatFile]? = nil,
        kv: TTDDKVStatsFile? = nil,
        observedAgeSeconds: Double? = nil
    ) {
        self.rank = rank
        self.enabled = enabled
        self.operational = operational
        self.quotaBytes = quotaBytes
        self.usedBytes = usedBytes
        self.actualBytes = actualBytes
        self.updatedAt = updatedAt
        self.caches = caches
        self.subCaches = subCaches
        self.kv = kv
        self.observedAgeSeconds = observedAgeSeconds
    }

    func stat(for kindId: Int, fallbackID: String) -> TTDDCacheStatFile? {
        if let match = caches.values.first(where: { $0.kindId == kindId }) {
            return match
        }
        return caches[fallbackID]
    }
}

struct NanoKVDiskSample: Codable, Sendable {
    let diskBytes: Int64
    let diskFiles: Int
}

enum NanoKVDiskScanner {
    static let minimumScanIntervalSeconds: TimeInterval = 5.0
    private static let cacheLock = NSLock()
    nonisolated(unsafe) private static var cachedSamples: [Int: (sample: NanoKVDiskSample?, scannedAt: UInt64)] = [:]

    static func directory(rank: Int) -> URL {
        if let custom = ProcessInfo.processInfo.environment["TTDD_KV_DIR"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/run/nano-kv-rank\(rank)", directoryHint: .isDirectory)
    }

    static func v3Directory(rank: Int) -> URL {
        if let custom = ProcessInfo.processInfo.environment["TTDD_V3_KV_DISK_DIR"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/run/v3-kv-rank\(rank)", directoryHint: .isDirectory)
    }

    static func scan(
        rank: Int,
        minIntervalSeconds: TimeInterval = NanoKVDiskScanner.minimumScanIntervalSeconds
    ) -> NanoKVDiskSample? {
        let nowNs = DispatchTime.now().uptimeNanoseconds
        let minNs = UInt64(max(0.0, minIntervalSeconds) * 1_000_000_000.0)
        if minNs > 0 {
            cacheLock.lock()
            if let hit = cachedSamples[rank], nowNs >= hit.scannedAt, (nowNs - hit.scannedAt) < minNs {
                cacheLock.unlock()
                return hit.sample
            }
            cacheLock.unlock()
        }
        let dir = directory(rank: rank)
        let v1Sample = scanDirectory(dir)
        let v3Sample = scanV3Directory(v3Directory(rank: rank))
        let sample: NanoKVDiskSample?
        if let v3Sample, v3Sample.diskBytes > 0 {
            sample = v3Sample
        } else if let v1Sample, v1Sample.diskBytes > 0 {
            sample = v1Sample
        } else {
            sample = v1Sample ?? v3Sample
        }
        cacheLock.lock()
        cachedSamples[rank] = (sample, nowNs)
        cacheLock.unlock()
        return sample
    }

    static func scanV3Directory(_ dir: URL) -> NanoKVDiskSample? {
        let path = dir.appending(path: "v3-kv-pages.bin")
        var st = stat()
        guard stat(path.path, &st) == 0 else { return nil }
        let allocated = Int64(st.st_blocks) * 512
        return NanoKVDiskSample(diskBytes: allocated, diskFiles: 1)
    }

    static func scanDirectory(_ dir: URL) -> NanoKVDiskSample? {
        guard let names = try? FileManager.default.contentsOfDirectory(atPath: dir.path) else {
            return nil
        }
        var bytes: Int64 = 0
        var files = 0
        for name in names where name.hasPrefix("nano-kv-") && name.hasSuffix(".bin") {
            let path = dir.appendingPathComponent(name)
            if let attrs = try? FileManager.default.attributesOfItem(atPath: path.path),
                let size = (attrs[.size] as? NSNumber)?.int64Value
            {
                bytes += size
                files += 1
            }
        }
        return NanoKVDiskSample(diskBytes: bytes, diskFiles: files)
    }
}

final class TTDDCacheMetricsReader: @unchecked Sendable {
    private let explicitPath: URL?
    private let searchDirectories: [URL]

    init(explicitPath: String?, searchDirectoriesOverride: [URL]? = nil) {
        let env = ProcessInfo.processInfo.environment
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else if let metricsPath = env["TTDD_CACHE_METRICS_PATH"], !metricsPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: metricsPath)
        } else if let cacheDir = env["TTDD_CACHE_DIR"], !cacheDir.isEmpty {
            self.explicitPath = URL(fileURLWithPath: cacheDir, isDirectory: true)
                .deletingLastPathComponent()
                .appending(path: "ttdd-cache.metrics.json")
        } else {
            self.explicitPath = nil
        }
        if let searchDirectoriesOverride {
            self.searchDirectories = searchDirectoriesOverride
        } else {
            var directories: [URL] = []
            if let metricsDir = env["TTDD_METRICS_DIR"], !metricsDir.isEmpty {
                directories.append(URL(fileURLWithPath: metricsDir, isDirectory: true))
            }
            directories.append(
                FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory))
            directories.append(
                URL(fileURLWithPath: FileManager.default.currentDirectoryPath, isDirectory: true)
                    .appending(path: "run", directoryHint: .isDirectory))
            self.searchDirectories = directories
        }
    }

    func current(nowEpoch: Double = Date().timeIntervalSince1970) -> TTDDCacheMetricsFile? {
        if let explicitPath {
            guard var file = decodeFile(at: explicitPath) else { return nil }
            if let updated = file.updatedAt {
                file.observedAgeSeconds = max(0.0, nowEpoch - updated)
            }
            return file
        }
        // NB-136: Evaluate all candidate directories and choose the freshest valid metrics file
        // by decoded `updatedAt` (falling back to filesystem mtime) so an older stale metrics
        // file in an earlier directory never shadows a newer live metrics file!
        var best: (file: TTDDCacheMetricsFile, freshness: Double)?
        var seenPaths = Set<String>()
        for directory in searchDirectories {
            let candidate = directory.appending(path: "ttdd-cache.metrics.json")
            let canonical = candidate.standardizedFileURL.path
            guard seenPaths.insert(canonical).inserted else { continue }
            guard var file = decodeFile(at: candidate) else { continue }
            let mtime = ((try? FileManager.default.attributesOfItem(atPath: candidate.path))?[
                .modificationDate
            ] as? Date)?.timeIntervalSince1970 ?? 0.0
            let freshness = file.updatedAt ?? mtime
            if let updated = file.updatedAt {
                file.observedAgeSeconds = max(0.0, nowEpoch - updated)
            } else if mtime > 0 {
                file.observedAgeSeconds = max(0.0, nowEpoch - mtime)
            }
            if let currentBest = best {
                if freshness > currentBest.freshness {
                    best = (file, freshness)
                }
            } else {
                best = (file, freshness)
            }
        }
        return best?.file
    }

    private func decodeFile(at url: URL) -> TTDDCacheMetricsFile? {
        guard let data = try? Data(contentsOf: url),
            let file = try? decoder().decode(TTDDCacheMetricsFile.self, from: data)
        else {
            return nil
        }
        return file
    }

    private func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }
}
