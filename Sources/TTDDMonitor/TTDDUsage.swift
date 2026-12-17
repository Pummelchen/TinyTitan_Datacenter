import Foundation

struct TTDDMonthlyUsage: Codable, Sendable {
    let generatedAt: Double
    let windowStart: Double
    let windowEnd: Double
    let windowDays: Double
    let latestSequence: Int
    let requestCount: Int
    let inputTokens: Int
    let outputTokens: Int
    let cacheReadTokens: Int
    let cacheWriteTokens: Int
    let totalInputTokens: Int
    let totalTokens: Int
}

struct TTDDUsagePricing: Sendable {
    let inputPerMillion: Double
    let outputPerMillion: Double
    let cacheReadPerMillion: Double
    let cacheWritePerMillion: Double

    static let qwen38Flash = TTDDUsagePricing(
        inputPerMillion: 0.150,
        outputPerMillion: 0.470,
        cacheReadPerMillion: 0.016,
        cacheWritePerMillion: 0.200)

    static func cost(tokens: Int, perMillion: Double) -> Double {
        Double(max(0, tokens)) / 1_000_000.0 * perMillion
    }
}

extension TTDDMonthlyUsage {
    func inputCost(_ pricing: TTDDUsagePricing = .qwen38Flash) -> Double {
        TTDDUsagePricing.cost(tokens: inputTokens, perMillion: pricing.inputPerMillion)
    }

    func outputCost(_ pricing: TTDDUsagePricing = .qwen38Flash) -> Double {
        TTDDUsagePricing.cost(tokens: outputTokens, perMillion: pricing.outputPerMillion)
    }

    func cacheReadCost(_ pricing: TTDDUsagePricing = .qwen38Flash) -> Double {
        TTDDUsagePricing.cost(tokens: cacheReadTokens, perMillion: pricing.cacheReadPerMillion)
    }

    func cacheWriteCost(_ pricing: TTDDUsagePricing = .qwen38Flash) -> Double {
        TTDDUsagePricing.cost(tokens: cacheWriteTokens, perMillion: pricing.cacheWritePerMillion)
    }

    func totalCost(_ pricing: TTDDUsagePricing = .qwen38Flash) -> Double {
        inputCost(pricing) + outputCost(pricing) + cacheReadCost(pricing)
            + cacheWriteCost(pricing)
    }
}

final class TTDDUsageReader {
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

    func current() -> TTDDMonthlyUsage? {
        guard let path = explicitPath ?? latestSummaryFile(),
            let data = try? Data(contentsOf: path)
        else { return nil }
        return try? decoder().decode(TTDDMonthlyUsage.self, from: data)
    }

    private func decoder() -> JSONDecoder {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        return decoder
    }

    private func latestSummaryFile() -> URL? {
        var best: (URL, Date)?
        for directory in searchDirectories {
            let candidate = directory.appendingPathComponent("ttdd-usage-monthly.json")
            guard let attributes = try? FileManager.default.attributesOfItem(
                atPath: candidate.path),
                let modified = attributes[.modificationDate] as? Date
            else { continue }
            if best == nil || modified > best?.1 ?? Date.distantPast {
                best = (candidate, modified)
            }
        }
        return best?.0
    }
}
