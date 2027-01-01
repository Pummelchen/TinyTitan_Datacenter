import Foundation

/// Optional V2 sidecar schema. All fields are decoded defensively so older or
/// partially written producer builds cannot crash the monitor.
struct TTDDV2MetricsFile: Codable, Equatable, Sendable {
    let engine: String?
    let rank: Int
    let pid: Int32
    let activeSessions: Int
    let waveMode: String
    let treeWidthV: Int
    let meanAcceptedTokens: Double?
    let tier1HitPercent: Double?
    let tier2HitPercent: Double?
    let indexerTokens: Int
    let kvRamTokens: Int
    let nvmeGiBPerSecond: Double?
    let iogpuMiB: Double
    let footprintMiB: Double?
    let swapoutsDelta: Int
    let swapinsDelta: Int
    let updatedAt: Double

    enum CodingKeys: String, CodingKey {
        case engine = "engine"
        case rank = "rank"
        case pid = "pid"
        case activeSessions = "active_sessions"
        case waveMode = "wave_mode"
        case treeWidthV = "tree_width_v"
        case meanAcceptedTokens = "mean_accepted_tokens"
        case tier1HitPercent = "tier1_hit_percent"
        case tier2HitPercent = "tier2_hit_percent"
        case indexerTokens = "indexer_tokens"
        case kvRamTokens = "kv_ram_tokens"
        case nvmeGiBPerSecond = "nvme_gib_per_second"
        case iogpuMiB = "iogpu_mib"
        case footprintMiB = "footprint_mib"
        case swapoutsDelta = "swapouts_delta"
        case swapinsDelta = "swapins_delta"
        case updatedAt = "updated_at"
    }

    init(
        engine: String? = nil,
        rank: Int,
        pid: Int32,
        activeSessions: Int,
        waveMode: String,
        treeWidthV: Int,
        meanAcceptedTokens: Double? = nil,
        tier1HitPercent: Double? = nil,
        tier2HitPercent: Double? = nil,
        indexerTokens: Int,
        kvRamTokens: Int,
        nvmeGiBPerSecond: Double? = nil,
        iogpuMiB: Double,
        footprintMiB: Double? = nil,
        swapoutsDelta: Int = 0,
        swapinsDelta: Int = 0,
        updatedAt: Double
    ) {
        self.engine = engine
        self.rank = rank
        self.pid = pid
        self.activeSessions = activeSessions
        self.waveMode = waveMode
        self.treeWidthV = treeWidthV
        self.meanAcceptedTokens = meanAcceptedTokens
        self.tier1HitPercent = tier1HitPercent
        self.tier2HitPercent = tier2HitPercent
        self.indexerTokens = indexerTokens
        self.kvRamTokens = kvRamTokens
        self.nvmeGiBPerSecond = nvmeGiBPerSecond
        self.iogpuMiB = iogpuMiB
        self.footprintMiB = footprintMiB
        self.swapoutsDelta = swapoutsDelta
        self.swapinsDelta = swapinsDelta
        self.updatedAt = updatedAt
    }

    init(from decoder: any Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        engine = try c.decodeIfPresent(String.self, forKey: .engine)
        rank = try c.decodeIfPresent(Int.self, forKey: .rank) ?? 0
        pid = try c.decodeIfPresent(Int32.self, forKey: .pid) ?? 0
        activeSessions = try c.decodeIfPresent(Int.self, forKey: .activeSessions) ?? 0
        waveMode = try c.decodeIfPresent(String.self, forKey: .waveMode) ?? "n/a"
        treeWidthV = try c.decodeIfPresent(Int.self, forKey: .treeWidthV) ?? 0
        meanAcceptedTokens = try c.decodeIfPresent(Double.self, forKey: .meanAcceptedTokens)
        tier1HitPercent = try c.decodeIfPresent(Double.self, forKey: .tier1HitPercent)
        tier2HitPercent = try c.decodeIfPresent(Double.self, forKey: .tier2HitPercent)
        indexerTokens = try c.decodeIfPresent(Int.self, forKey: .indexerTokens) ?? 0
        kvRamTokens = try c.decodeIfPresent(Int.self, forKey: .kvRamTokens) ?? 0
        nvmeGiBPerSecond = try c.decodeIfPresent(Double.self, forKey: .nvmeGiBPerSecond)
        iogpuMiB = try c.decodeIfPresent(Double.self, forKey: .iogpuMiB) ?? 0
        footprintMiB = try c.decodeIfPresent(Double.self, forKey: .footprintMiB)
        swapoutsDelta = try c.decodeIfPresent(Int.self, forKey: .swapoutsDelta) ?? 0
        swapinsDelta = try c.decodeIfPresent(Int.self, forKey: .swapinsDelta) ?? 0
        updatedAt = try c.decodeIfPresent(Double.self, forKey: .updatedAt) ?? 0
    }

    var isValid: Bool {
        isValid(maxima: .default)
    }

    func isValid(maxima: MonitorV2Maxima) -> Bool {
        guard (0...maxima.sessionsMax).contains(activeSessions),
              waveMode == "1W" || waveMode == "2W" || waveMode == "1-Wave" || waveMode == "2-Wave",
              [1, 2, 3, 5, 6].contains(treeWidthV),
              indexerTokens >= 0 && indexerTokens <= maxima.indexerTokensMax,
              kvRamTokens >= 0 && kvRamTokens <= maxima.kvTokensMax,
              iogpuMiB.isFinite && iogpuMiB > 0 && iogpuMiB <= maxima.iogpuMaxMiB,
              updatedAt > 0
        else { return false }
        for value in [meanAcceptedTokens, tier1HitPercent, tier2HitPercent, nvmeGiBPerSecond, footprintMiB] {
            if let value, !value.isFinite || value < 0 { return false }
        }
        for value in [tier1HitPercent, tier2HitPercent] {
            if let value, value > 100 { return false }
        }
        return true
    }
}

struct TTDDV2MetricsSnapshot: Sendable {
    let file: TTDDV2MetricsFile
    let ageSeconds: TimeInterval

    var isFresh: Bool { ageSeconds < 3.0 }
    func isValid(maxima: MonitorV2Maxima) -> Bool {
        isFresh && file.isValid(maxima: maxima)
    }
}

final class TTDDV2MetricsReader: @unchecked Sendable {
    private let explicitPath: URL?
    private let rank: Int?
    private let searchDirectories: [URL]

    init(
        explicitPath: String? = nil,
        rank: Int? = nil,
        searchDirectoriesOverride: [URL]? = nil
    ) {
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else {
            self.explicitPath = nil
        }
        self.rank = rank
        if let searchDirectoriesOverride {
            self.searchDirectories = searchDirectoriesOverride
        } else {
            var directories: [URL] = []
            let env = ProcessInfo.processInfo.environment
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

    func latestSnapshot(nowEpoch: Double = Date().timeIntervalSince1970) -> TTDDV2MetricsSnapshot? {
        guard let path = explicitPath ?? latestFile(),
              let data = try? Data(contentsOf: path),
              let file = try? decoder().decode(TTDDV2MetricsFile.self, from: data)
        else { return nil }
        return TTDDV2MetricsSnapshot(file: file, ageSeconds: max(0, nowEpoch - file.updatedAt))
    }

    func current(nowEpoch: Double = Date().timeIntervalSince1970) -> TTDDV2MetricsFile? {
        guard let snapshot = latestSnapshot(nowEpoch: nowEpoch), snapshot.isFresh else { return nil }
        return snapshot.file
    }

    private func latestFile() -> URL? {
        if let rank {
            for directory in searchDirectories {
                let candidate = directory.appendingPathComponent("ttdd-rank\(rank).v2.metrics.json")
                if FileManager.default.fileExists(atPath: candidate.path) { return candidate }
            }
            return nil
        }
        var best: (URL, Date)?
        for directory in searchDirectories {
            guard let entries = try? FileManager.default.contentsOfDirectory(
                at: directory,
                includingPropertiesForKeys: [.contentModificationDateKey],
                options: [.skipsHiddenFiles]
            ) else { continue }
            for entry in entries where entry.lastPathComponent.hasPrefix("ttdd-rank")
                && entry.lastPathComponent.hasSuffix(".v2.metrics.json") {
                let date = (try? entry.resourceValues(forKeys: [.contentModificationDateKey]))?.contentModificationDate
                    ?? .distantPast
                if best == nil || date > best!.1 { best = (entry, date) }
            }
        }
        return best?.0
    }

    private func decoder() -> JSONDecoder {
        JSONDecoder()
    }
}
