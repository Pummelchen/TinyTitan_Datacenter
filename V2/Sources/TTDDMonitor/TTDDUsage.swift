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
    var modelUsage: [TTDDModelUsage]?
    var latestModel: String?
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

    /// Mistral 5 Nano has no separate cache-creation fee. TTDD's cache-write
    /// tokens are newly processed prompt tokens, so they use the normal
    /// uncached-input rate rather than a separate cache-creation price.
    static let mistral5Nano = TTDDUsagePricing(
        inputPerMillion: 0.105,
        outputPerMillion: 0.300,
        cacheReadPerMillion: 0.0125,
        cacheWritePerMillion: 0.105)

    static func cost(tokens: Int, perMillion: Double) -> Double {
        Double(max(0, tokens)) / 1_000_000.0 * perMillion
    }
}

enum TTDDUsageModel: String, CaseIterable, Codable, Sendable {
    case qwen38Flash
    case mistral5Nano

    var displayName: String {
        switch self {
        case .qwen38Flash: return "Qwen 3.8"
        case .mistral5Nano: return "Mistral Nano"
        }
    }

    var costPrefix: String {
        "COST \(displayName.uppercased()) (USD)"
    }

    var pricing: TTDDUsagePricing {
        switch self {
        case .qwen38Flash: return .qwen38Flash
        case .mistral5Nano: return .mistral5Nano
        }
    }

    static func classify(_ model: String) -> TTDDUsageModel {
        let normalized = model.lowercased()
        if normalized.contains("mistral") || normalized.contains("nemochonk") {
            return .mistral5Nano
        }
        return .qwen38Flash
    }
}

struct TTDDModelUsage: Codable, Equatable, Sendable {
    let model: TTDDUsageModel
    var requestCount: Int
    var inputTokens: Int
    var outputTokens: Int
    var cacheReadTokens: Int
    var cacheWriteTokens: Int

    init(
        model: TTDDUsageModel,
        requestCount: Int = 0,
        inputTokens: Int = 0,
        outputTokens: Int = 0,
        cacheReadTokens: Int = 0,
        cacheWriteTokens: Int = 0
    ) {
        self.model = model
        self.requestCount = requestCount
        self.inputTokens = inputTokens
        self.outputTokens = outputTokens
        self.cacheReadTokens = cacheReadTokens
        self.cacheWriteTokens = cacheWriteTokens
    }

    var totalInputTokens: Int {
        inputTokens + cacheReadTokens + cacheWriteTokens
    }

    var totalTokens: Int {
        totalInputTokens + outputTokens
    }

    mutating func add(
        inputTokens: Int,
        outputTokens: Int,
        cacheReadTokens: Int,
        cacheWriteTokens: Int
    ) {
        requestCount += 1
        self.inputTokens += max(0, inputTokens)
        self.outputTokens += max(0, outputTokens)
        self.cacheReadTokens += max(0, cacheReadTokens)
        self.cacheWriteTokens += max(0, cacheWriteTokens)
    }

    mutating func merge(_ other: TTDDModelUsage) {
        requestCount += other.requestCount
        inputTokens += other.inputTokens
        outputTokens += other.outputTokens
        cacheReadTokens += other.cacheReadTokens
        cacheWriteTokens += other.cacheWriteTokens
    }

    func inputCost() -> Double {
        TTDDUsagePricing.cost(
            tokens: inputTokens, perMillion: model.pricing.inputPerMillion)
    }

    func outputCost() -> Double {
        TTDDUsagePricing.cost(
            tokens: outputTokens, perMillion: model.pricing.outputPerMillion)
    }

    func cacheReadCost() -> Double {
        TTDDUsagePricing.cost(
            tokens: cacheReadTokens, perMillion: model.pricing.cacheReadPerMillion)
    }

    func cacheWriteCost() -> Double {
        TTDDUsagePricing.cost(
            tokens: cacheWriteTokens, perMillion: model.pricing.cacheWritePerMillion)
    }

    func allocatedCostCents() -> (
        input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int
    ) {
        allocateCostCents([
            inputCost(), outputCost(), cacheReadCost(), cacheWriteCost(),
        ])
    }
}

private func allocateCostCents(
    _ costs: [Double]
) -> (input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int) {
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

    static func allocateCombinedCostCents(
        _ costs: [Double]
    ) -> (input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int) {
        allocateCostCents(costs)
    }

    /// Returns input, output, cache-read, cache-write, and total cents. Each
    /// component is rounded independently, then the remaining cents are
    /// assigned by largest remainder so the displayed components sum to the
    /// rounded total.
    func allocatedCostCents(
        _ pricing: TTDDUsagePricing = .qwen38Flash
    ) -> (input: Int, output: Int, cacheRead: Int, cacheWrite: Int, total: Int) {
        allocateCostCents([
            inputCost(pricing), outputCost(pricing),
            cacheReadCost(pricing), cacheWriteCost(pricing),
        ])
    }

    /// Model totals from the per-request ledger.
    /// - `modelUsage == nil`: sibling `ttdd-usage.jsonl` is absent (e.g. a copied summary-only file);
    ///   bill the summary total under `fallbackModel` (the active served model, or Qwen 3.8 if unknown).
    /// - `modelUsage == []`: sibling `ttdd-usage.jsonl` exists and is empty (e.g. after reset);
    ///   all per-model costs are zero!
    func modelUsageByModel(
        fallbackModel: TTDDUsageModel = .qwen38Flash
    ) -> [TTDDUsageModel: TTDDModelUsage] {
        var result: [TTDDUsageModel: TTDDModelUsage] = [:]
        if let modelUsage {
            for entry in modelUsage {
                var aggregate = result[entry.model] ?? TTDDModelUsage(model: entry.model)
                aggregate.merge(entry)
                result[entry.model] = aggregate
            }
        } else {
            result[fallbackModel] = TTDDModelUsage(
                model: fallbackModel,
                requestCount: requestCount,
                inputTokens: inputTokens,
                outputTokens: outputTokens,
                cacheReadTokens: cacheReadTokens,
                cacheWriteTokens: cacheWriteTokens)
        }
        for model in TTDDUsageModel.allCases where result[model] == nil {
            result[model] = TTDDModelUsage(model: model)
        }
        return result
    }
}

final class TTDDUsageReader {
    static let resetPendingTimeoutSeconds: TimeInterval = 5.0
    private let explicitPath: URL?
    private let searchDirectories: [URL]
    private var recordsCache: [String: (signature: String, records: [TTDDUsageRecord])] = [:]

    init(explicitPath: String?, searchDirectoriesOverride: [URL]? = nil) {
        if let explicitPath, !explicitPath.isEmpty {
            self.explicitPath = URL(fileURLWithPath: explicitPath)
        } else {
            self.explicitPath = nil
        }
        if let searchDirectoriesOverride {
            self.searchDirectories = searchDirectoriesOverride
        } else {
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
    }

    func current() -> TTDDMonthlyUsage? {
        guard let path = explicitPath ?? latestSummaryFile(),
            let data = try? Data(contentsOf: path),
            var usage = try? decoder().decode(TTDDMonthlyUsage.self, from: data)
        else { return nil }
        usage.modelUsage = modelUsage(for: path, windowStart: usage.windowStart)
        usage.latestModel = latestRecordedModel(for: path, windowStart: usage.windowStart)
        return usage
    }

    /// Requests a usage reset (`NB-147`):
    /// - When `serveIsLive == true` and an existing usage directory is present, writes
    ///   `ttdd-usage-reset.request` for TTDD rank 0 to consume within its 1 s tick.
    /// - When TTDD rank 0 is NOT running (`serveIsLive == false`), never leaves an unconsumed
    ///   `.request` file wedging the display and never creates a missing `run/` directory; instead,
    ///   resets existing `ttdd-usage.jsonl` / `ttdd-usage-monthly.json` files directly in place if present.
    @discardableResult
    func requestReset(serveIsLive: Bool = true, now: Date = Date()) -> Bool {
        guard let directory = existingUsageDirectory() else { return false }
        let requestURL = directory.appendingPathComponent("ttdd-usage-reset.request")
        if serveIsLive {
            return (try? Data().write(to: requestURL, options: [.atomic])) != nil
        }
        // Offline direct reset: clear existing ledger files if present, remove any stale request file.
        try? FileManager.default.removeItem(at: requestURL)
        let summaryURL = explicitPath ?? directory.appendingPathComponent("ttdd-usage-monthly.json")
        let recordsURL = summaryURL.deletingLastPathComponent().appendingPathComponent("ttdd-usage.jsonl")
        var touched = false
        if FileManager.default.fileExists(atPath: recordsURL.path) {
            try? Data().write(to: recordsURL, options: [.atomic])
            recordsCache.removeValue(forKey: recordsURL.path)
            touched = true
        }
        if FileManager.default.fileExists(atPath: summaryURL.path) {
            let zeroSummary = TTDDMonthlyUsage.zero(at: now.timeIntervalSince1970)
            let encoder = JSONEncoder()
            encoder.keyEncodingStrategy = .convertToSnakeCase
            if let encoded = try? encoder.encode(zeroSummary) {
                try? encoded.write(to: summaryURL, options: [.atomic])
                touched = true
            }
        }
        return touched
    }

    /// Read-only check for an active reset request; never creates directories (`NB-147`) and
    /// expires/cleans up stale `.request` files older than `resetPendingTimeoutSeconds` (or when
    /// `serveIsLive == false`) so the monitor display can never wedge at zero forever.
    func isResetPending(serveIsLive: Bool = true, now: Date = Date()) -> Bool {
        guard let directory = existingUsageDirectory() else { return false }
        let requestURL = directory.appendingPathComponent("ttdd-usage-reset.request")
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: requestURL.path) else {
            return false
        }
        if !serveIsLive {
            _ = requestReset(serveIsLive: false, now: now)
            return false
        }
        if let modified = attrs[.modificationDate] as? Date,
            now.timeIntervalSince(modified) > Self.resetPendingTimeoutSeconds
        {
            try? FileManager.default.removeItem(at: requestURL)
            return false
        }
        return true
    }

    private func existingUsageDirectory() -> URL? {
        if let explicitPath {
            let dir = explicitPath.deletingLastPathComponent()
            var isDir: ObjCBool = false
            return FileManager.default.fileExists(atPath: dir.path, isDirectory: &isDir) && isDir.boolValue
                ? dir
                : nil
        }
        if let summary = latestSummaryFile() {
            return summary.deletingLastPathComponent()
        }
        for candidate in searchDirectories {
            var isDir: ObjCBool = false
            if FileManager.default.fileExists(atPath: candidate.path, isDirectory: &isDir),
                isDir.boolValue
            {
                return candidate
            }
        }
        return nil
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

    private func latestRecordedModel(
        for summaryPath: URL, windowStart: Double
    ) -> String? {
        let recordsPath = summaryPath.deletingLastPathComponent()
            .appendingPathComponent("ttdd-usage.jsonl")
        guard let records = records(at: recordsPath) else { return nil }
        return records.last(where: { Double($0.createdAt) >= windowStart })?.model
    }

    private func modelUsage(
        for summaryPath: URL, windowStart: Double
    ) -> [TTDDModelUsage]? {
        let recordsPath = summaryPath.deletingLastPathComponent()
            .appendingPathComponent("ttdd-usage.jsonl")
        guard let records = records(at: recordsPath) else { return nil }
        var result: [TTDDUsageModel: TTDDModelUsage] = [:]
        for record in records where Double(record.createdAt) >= windowStart {
            let model = TTDDUsageModel.classify(record.model)
            var usage = result[model] ?? TTDDModelUsage(model: model)
            usage.add(
                inputTokens: record.inputTokens,
                outputTokens: record.outputTokens,
                cacheReadTokens: record.cacheReadTokens,
                cacheWriteTokens: record.cacheWriteTokens)
            result[model] = usage
        }
        return Array(result.values)
    }

    private func records(at url: URL) -> [TTDDUsageRecord]? {
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: url.path) else {
            return nil
        }
        let size = (attributes[.size] as? NSNumber)?.int64Value ?? 0
        let modified = (attributes[.modificationDate] as? Date)?.timeIntervalSince1970 ?? 0
        let signature = "\(size):\(modified)"
        if let cached = recordsCache[url.path], cached.signature == signature {
            return cached.records
        }
        guard let data = try? Data(contentsOf: url),
            let text = String(data: data, encoding: .utf8)
        else { return nil }
        let lineDecoder = JSONDecoder()
        var records: [TTDDUsageRecord] = []
        for line in text.split(whereSeparator: \.isNewline) {
            guard let lineData = String(line).data(using: .utf8),
                let record = try? lineDecoder.decode(TTDDUsageRecord.self, from: lineData)
            else { continue }
            records.append(record)
        }
        recordsCache[url.path] = (signature, records)
        return records
    }
}

private struct TTDDUsageRecord: Decodable {
    let model: String
    let createdAt: Int
    let inputTokens: Int
    let outputTokens: Int
    let cacheReadTokens: Int
    let cacheWriteTokens: Int
}
