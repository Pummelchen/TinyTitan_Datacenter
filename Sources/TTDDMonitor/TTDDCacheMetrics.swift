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
    let kv: TTDDKVStatsFile?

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
    static func directory(rank: Int) -> URL {
        if let custom = ProcessInfo.processInfo.environment["TTDD_KV_DIR"], !custom.isEmpty {
            return URL(fileURLWithPath: custom, isDirectory: true)
        }
        return FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/run/nano-kv-rank\(rank)", directoryHint: .isDirectory)
    }

    static func scan(rank: Int) -> NanoKVDiskSample? {
        let dir = directory(rank: rank)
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

final class TTDDCacheMetricsReader {
    private let explicitPath: URL?
    private let searchDirectories: [URL]

    init(explicitPath: String?) {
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

    func current() -> TTDDCacheMetricsFile? {
        let path = explicitPath ?? latestCacheFile()
        guard let path,
            let data = try? Data(contentsOf: path),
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

    private func latestCacheFile() -> URL? {
        for directory in searchDirectories {
            let candidate = directory.appending(path: "ttdd-cache.metrics.json")
            if FileManager.default.fileExists(atPath: candidate.path) {
                return candidate
            }
        }
        return nil
    }
}
