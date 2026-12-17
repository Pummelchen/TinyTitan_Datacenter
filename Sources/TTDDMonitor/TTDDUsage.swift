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
    static func zero(at timestamp: Double = Date().timeIntervalSince1970) -> TTDDMonthlyUsage {
        let windowDays = 365.0 / 12.0
        let windowSeconds = windowDays * 86_400.0
        return TTDDMonthlyUsage(
            generatedAt: timestamp,
            windowStart: timestamp - windowSeconds,
            windowEnd: timestamp,
            windowDays: windowDays,
            latestSequence: 0,
            requestCount: 0,
            inputTokens: 0,
            outputTokens: 0,
            cacheReadTokens: 0,
            cacheWriteTokens: 0,
            totalInputTokens: 0,
            totalTokens: 0)
    }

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

    /// Returns input, output, cache-read, cache-write, and total cents. Each
    /// component is rounded independently, then the remaining cents are
    /// assigned by largest remainder so the displayed components sum to the
    /// rounded total.
    func allocatedCostCents(
        _ pricing: TTDDUsagePricing = .qwen38Flash
    ) -> (input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int) {
        let costs = [
            inputCost(pricing), outputCost(pricing),
            cacheReadCost(pricing), cacheWriteCost(pricing),
        ]
        let totalCents = Int((costs.reduce(0, +) * 100.0).rounded())
        var cents = costs.map { Int(($0 * 100.0).rounded(.down)) }
        var remaining = totalCents - cents.reduce(0, +)
        let order = costs.indices.sorted { left, right in
            let leftFraction = costs[left] * 100.0 - Double(cents[left])
            let rightFraction = costs[right] * 100.0 - Double(cents[right])
            return leftFraction > rightFraction
        }
        for index in order where remaining > 0 {
            cents[index] += 1
            remaining -= 1
        }
        return (cents[0], cents[1], cents[2], cents[3], totalCents)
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

    /// Writes a local reset request consumed by TTDD rank 0 within its
    /// one-second usage-summary tick.
    func requestReset() {
        guard let directory = usageDirectory() else { return }
        let request = directory.appendingPathComponent("ttdd-usage-reset.request")
        try? Data().write(to: request, options: [.atomic])
    }

    func isResetPending() -> Bool {
        guard let directory = usageDirectory() else { return false }
        return FileManager.default.fileExists(
            atPath: directory.appendingPathComponent("ttdd-usage-reset.request").path)
    }

    private func usageDirectory() -> URL? {
        let directory: URL
        if let explicitPath {
            directory = explicitPath.deletingLastPathComponent()
        } else if let summary = latestSummaryFile() {
            directory = summary.deletingLastPathComponent()
        } else if let first = searchDirectories.first {
            directory = first
        } else {
            return nil
        }
        try? FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        return directory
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
