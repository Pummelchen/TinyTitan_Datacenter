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

struct TTDDCacheMetricsFile: Codable, Sendable {
    let rank: Int?
    let enabled: Bool?
    let quotaBytes: Int64?
    let usedBytes: Int64?
    let updatedAt: Double?
    let caches: [String: TTDDCacheStatFile]

    func stat(for kindId: Int, fallbackID: String) -> TTDDCacheStatFile? {
        if let match = caches.values.first(where: { $0.kindId == kindId }) {
            return match
        }
        return caches[fallbackID]
    }
}

final class TTDDCacheMetricsReader {
    private let explicitPath: URL?
    private let searchDirectories: [URL]

    init(explicitPath: String?) {
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else {
            self.explicitPath = nil
        }
        var directories: [URL] = []
        if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"], !env.isEmpty {
            directories.append(URL(fileURLWithPath: env, isDirectory: true))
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
