import Foundation

/// Token counts for one billable request. `inputTokens` is the uncached input;
/// cache read and cache write are disjoint categories.
struct OpenAITokenUsageDraft: Equatable, Sendable {
    let id: String
    let endpoint: String
    let model: String
    let createdAt: Int
    let inputTokens: Int
    let outputTokens: Int
    let cacheReadTokens: Int
    let cacheWriteTokens: Int
}

struct OpenAITokenUsageRecord: Codable, Equatable, Sendable {
    let sequence: Int
    let id: String
    let endpoint: String
    let model: String
    let createdAt: Int
    let inputTokens: Int
    let outputTokens: Int
    let cacheReadTokens: Int
    let cacheWriteTokens: Int

    var totalInputTokens: Int {
        inputTokens + cacheReadTokens + cacheWriteTokens
    }

    var totalTokens: Int {
        totalInputTokens + outputTokens
    }
}

struct OpenAITokenUsageMonthlySummary: Codable, Equatable, Sendable {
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

    enum CodingKeys: String, CodingKey {
        case generatedAt = "generated_at"
        case windowStart = "window_start"
        case windowEnd = "window_end"
        case windowDays = "window_days"
        case latestSequence = "latest_sequence"
        case requestCount = "request_count"
        case inputTokens = "input_tokens"
        case outputTokens = "output_tokens"
        case cacheReadTokens = "cache_read_tokens"
        case cacheWriteTokens = "cache_write_tokens"
        case totalInputTokens = "total_input_tokens"
        case totalTokens = "total_tokens"
    }
}

struct OpenAITokenUsageTotals: Equatable, Sendable {
    var inputTokens = 0
    var outputTokens = 0
    var cacheReadTokens = 0
    var cacheWriteTokens = 0
    var requestCount = 0

    mutating func add(_ record: OpenAITokenUsageRecord) {
        inputTokens += record.inputTokens
        outputTokens += record.outputTokens
        cacheReadTokens += record.cacheReadTokens
        cacheWriteTokens += record.cacheWriteTokens
        requestCount += 1
    }

    var totalInputTokens: Int {
        inputTokens + cacheReadTokens + cacheWriteTokens
    }

    var totalTokens: Int {
        totalInputTokens + outputTokens
    }
}

struct OpenAITokenUsageQueryResult: Sendable {
    let totals: OpenAITokenUsageTotals
    let records: [OpenAITokenUsageRecord]
    let requestCount: Int
    let hasMore: Bool
    let latestSequence: Int
    let nextCursor: Int
    let since: Double?
    let until: Double?
}

/// Billing ledger with a rolling 365/12-day retention window and a hard
/// `maxRecords` window cap. When a directory is supplied, records are appended
/// to a durable JSONL file and a compact monthly summary is written for local
/// monitors. Persistence runs on `summaryQueue` outside the request-thread lock
/// so billing I/O never serializes multi-stream requests.
final class OpenAITokenUsageLedger: @unchecked Sendable {
    public static let defaultMaxRecords = 50_000

    private let lock = NSLock()
    private var records: [OpenAITokenUsageRecord] = []
    private var nextSequence = 1
    private var allTime = OpenAITokenUsageTotals()
    private let recordsFileURL: URL?
    private let summaryFileURL: URL?
    private let resetRequestURL: URL?
    private let maxRecords: Int
    private let asyncPersistence: Bool
    private let retentionSeconds: TimeInterval = (365.0 / 12.0) * 86_400.0
    private let summaryQueue = DispatchQueue(
        label: "ttdd.usage-summary", qos: .utility)
    private var summaryTimer: DispatchSourceTimer?

    init(
        directory: URL? = nil,
        startTimer: Bool = true,
        maxRecords: Int? = nil
    ) {
        let envMax = Int(ProcessInfo.processInfo.environment["TTDD_USAGE_LEDGER_MAX_RECORDS"] ?? "")
        self.maxRecords = max(16, maxRecords ?? envMax ?? Self.defaultMaxRecords)
        self.asyncPersistence = startTimer
        if let directory {
            self.recordsFileURL = directory.appendingPathComponent("ttdd-usage.jsonl")
            self.summaryFileURL = directory.appendingPathComponent("ttdd-usage-monthly.json")
            self.resetRequestURL = directory.appendingPathComponent(
                "ttdd-usage-reset.request")
            try? FileManager.default.createDirectory(
                at: directory, withIntermediateDirectories: true)
        } else {
            self.recordsFileURL = nil
            self.summaryFileURL = nil
            self.resetRequestURL = nil
        }
        loadPersisted()
        if startTimer, summaryFileURL != nil {
            let timer = DispatchSource.makeTimerSource(queue: summaryQueue)
            timer.schedule(deadline: .now() + 1, repeating: 1)
            timer.setEventHandler { [weak self] in
                self?.refreshMonthlySummary()
            }
            timer.resume()
            summaryTimer = timer
        }
    }

    deinit {
        summaryTimer?.cancel()
    }

    func flushPersistence() {
        summaryQueue.sync {}
    }

    var latestSequence: Int {
        lock.lock()
        defer { lock.unlock() }
        return records.last?.sequence ?? max(0, nextSequence - 1)
    }

    @discardableResult
    func record(_ draft: OpenAITokenUsageDraft) -> OpenAITokenUsageRecord {
        let record: OpenAITokenUsageRecord
        let summarySnapshot: OpenAITokenUsageMonthlySummary?
        let compactSnapshot: [OpenAITokenUsageRecord]?
        lock.lock()
        let now = Date().timeIntervalSince1970
        let trimmedByPrune = pruneLocked(now: now)
        let input = max(0, draft.inputTokens)
        let output = max(0, draft.outputTokens)
        let read = max(0, draft.cacheReadTokens)
        let write = max(0, draft.cacheWriteTokens)
        let id = draft.id.isEmpty ? "usage-\(nextSequence)" : draft.id
        record = OpenAITokenUsageRecord(
            sequence: nextSequence, id: id, endpoint: draft.endpoint,
            model: draft.model, createdAt: draft.createdAt,
            inputTokens: input, outputTokens: output,
            cacheReadTokens: read, cacheWriteTokens: write)
        nextSequence += 1
        records.append(record)
        allTime.add(record)
        var trimmedByCount = false
        if records.count > maxRecords {
            records.removeFirst(records.count - maxRecords)
            recomputeTotalsLocked()
            trimmedByCount = true
        }
        summarySnapshot = makeMonthlySummaryLocked(now: now)
        compactSnapshot = (trimmedByPrune || trimmedByCount) ? records : nil
        lock.unlock()

        let recordsURL = self.recordsFileURL
        let summaryURL = self.summaryFileURL
        let persistBlock: @Sendable () -> Void = {
            if let recordsURL {
                if let compactSnapshot {
                    Self.rewriteRecordsFile(compactSnapshot, to: recordsURL)
                } else {
                    Self.appendRecordToFile(record, to: recordsURL)
                }
            }
            if let summaryURL, let summarySnapshot {
                Self.writeMonthlySummaryFile(summarySnapshot, to: summaryURL)
            }
        }
        if asyncPersistence {
            summaryQueue.async(execute: persistBlock)
        } else {
            summaryQueue.sync(execute: persistBlock)
        }
        return record
    }

    private func loadPersisted() {
        guard let recordsFileURL else { return }
        let now = Date().timeIntervalSince1970
        let cutoff = now - retentionSeconds
        var loaded: [OpenAITokenUsageRecord] = []
        var maxSequence = 0
        if let data = try? Data(contentsOf: recordsFileURL),
            let text = String(data: data, encoding: .utf8)
        {
            for line in text.split(whereSeparator: \.isNewline) {
                guard let lineData = String(line).data(using: .utf8),
                    let record = try? JSONDecoder().decode(
                        OpenAITokenUsageRecord.self, from: lineData)
                else { continue }
                maxSequence = max(maxSequence, record.sequence)
                if Double(record.createdAt) >= cutoff {
                    loaded.append(record)
                }
            }
        }
        if let summaryFileURL,
            let data = try? Data(contentsOf: summaryFileURL),
            let summary = try? JSONDecoder().decode(
                OpenAITokenUsageMonthlySummary.self, from: data)
        {
            maxSequence = max(maxSequence, summary.latestSequence)
        }
        records = Array(loaded.sorted { $0.sequence < $1.sequence }.suffix(maxRecords))
        nextSequence = maxSequence + 1
        recomputeTotalsLocked()
        if processResetRequestLocked(now: now) { return }
        if let summaryURL = summaryFileURL, let summary = makeMonthlySummaryLocked(now: now) {
            Self.writeMonthlySummaryFile(summary, to: summaryURL)
        }
    }

    private func processResetRequestLocked(now: Double) -> Bool {
        guard let resetRequestURL,
            FileManager.default.fileExists(atPath: resetRequestURL.path)
        else { return false }
        records.removeAll()
        allTime = OpenAITokenUsageTotals()
        if let recordsFileURL {
            try? Data().write(to: recordsFileURL, options: [.atomic])
        }
        if let summaryURL = summaryFileURL, let summary = makeMonthlySummaryLocked(now: now) {
            Self.writeMonthlySummaryFile(summary, to: summaryURL)
        }
        try? FileManager.default.removeItem(at: resetRequestURL)
        return true
    }

    @discardableResult
    private func pruneLocked(now: Double) -> Bool {
        let cutoff = now - retentionSeconds
        var changed = false
        if let oldest = records.first?.createdAt, Double(oldest) < cutoff {
            let before = records.count
            records.removeAll { Double($0.createdAt) < cutoff }
            changed = (records.count != before)
        }
        if records.count > maxRecords {
            records.removeFirst(records.count - maxRecords)
            changed = true
        }
        if changed {
            recomputeTotalsLocked()
        }
        return changed
    }

    private func recomputeTotalsLocked() {
        var totals = OpenAITokenUsageTotals()
        for record in records {
            totals.add(record)
        }
        allTime = totals
    }

    private static func appendRecordToFile(_ record: OpenAITokenUsageRecord, to recordsFileURL: URL) {
        do {
            if !FileManager.default.fileExists(atPath: recordsFileURL.path) {
                FileManager.default.createFile(atPath: recordsFileURL.path, contents: nil)
            }
            var data = try JSONEncoder().encode(record)
            data.append(0x0A)
            let handle = try FileHandle(forWritingTo: recordsFileURL)
            defer { try? handle.close() }
            _ = try handle.seekToEnd()
            try handle.write(contentsOf: data)
        } catch {
            FileHandle.standardError.write(
                Data("usage record persistence failed: \(error)\n".utf8))
        }
    }

    private static func rewriteRecordsFile(
        _ records: [OpenAITokenUsageRecord], to recordsFileURL: URL
    ) {
        do {
            let encoder = JSONEncoder()
            var out = Data()
            out.reserveCapacity(records.count * 160)
            for rec in records {
                out.append(try encoder.encode(rec))
                out.append(0x0A)
            }
            try out.write(to: recordsFileURL, options: [.atomic])
        } catch {
            FileHandle.standardError.write(
                Data("usage record compaction failed: \(error)\n".utf8))
        }
    }

    private func makeMonthlySummaryLocked(now: Double) -> OpenAITokenUsageMonthlySummary? {
        guard summaryFileURL != nil else { return nil }
        return OpenAITokenUsageMonthlySummary(
            generatedAt: now,
            windowStart: now - retentionSeconds,
            windowEnd: now,
            windowDays: retentionSeconds / 86_400.0,
            latestSequence: nextSequence - 1,
            requestCount: allTime.requestCount,
            inputTokens: allTime.inputTokens,
            outputTokens: allTime.outputTokens,
            cacheReadTokens: allTime.cacheReadTokens,
            cacheWriteTokens: allTime.cacheWriteTokens,
            totalInputTokens: allTime.totalInputTokens,
            totalTokens: allTime.totalTokens)
    }

    private static func writeMonthlySummaryFile(
        _ summary: OpenAITokenUsageMonthlySummary, to summaryFileURL: URL
    ) {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(summary) else { return }
        do {
            try data.write(to: summaryFileURL, options: [.atomic])
        } catch {
            FileHandle.standardError.write(
                Data("usage summary persistence failed: \(error)\n".utf8))
        }
    }

    func refreshMonthlySummary() {
        let summarySnapshot: OpenAITokenUsageMonthlySummary?
        let compactSnapshot: [OpenAITokenUsageRecord]?
        lock.lock()
        let now = Date().timeIntervalSince1970
        if processResetRequestLocked(now: now) {
            lock.unlock()
            return
        }
        let pruned = pruneLocked(now: now)
        summarySnapshot = makeMonthlySummaryLocked(now: now)
        compactSnapshot = pruned ? records : nil
        lock.unlock()
        if let recordsURL = recordsFileURL, let compactSnapshot {
            Self.rewriteRecordsFile(compactSnapshot, to: recordsURL)
        }
        if let summaryURL = summaryFileURL, let summarySnapshot {
            Self.writeMonthlySummaryFile(summarySnapshot, to: summaryURL)
        }
    }

    func record(id: String) -> OpenAITokenUsageRecord? {
        lock.lock()
        defer { lock.unlock() }
        return records.last { $0.id == id }
    }

    func query(
        after: Int, limit: Int, since: Double?, until: Double?
    ) -> OpenAITokenUsageQueryResult {
        lock.lock()
        defer { lock.unlock() }
        let filtered: [OpenAITokenUsageRecord]
        let totals: OpenAITokenUsageTotals
        if since == nil && until == nil {
            filtered = records
            totals = allTime
        } else {
            filtered = records.filter { record in
                let timestamp = Double(record.createdAt)
                if let since, timestamp < since { return false }
                if let until, timestamp > until { return false }
                return true
            }
            var window = OpenAITokenUsageTotals()
            for record in filtered { window.add(record) }
            totals = window
        }
        let remaining = filtered.filter { $0.sequence > after }
        let page = Array(remaining.prefix(max(0, limit)))
        return OpenAITokenUsageQueryResult(
            totals: totals,
            records: page,
            requestCount: filtered.count,
            hasMore: remaining.count > page.count,
            latestSequence: records.last?.sequence ?? 0,
            nextCursor: page.last?.sequence ?? max(0, after),
            since: since,
            until: until)
    }
}

private let openAIUsageSessionThreadKey = "com.pummelchen.ttdd.openai-usage-session"

/// Collects sub-generations (for example server-side compaction) into one
/// billable top-level API request. It lives in the request thread's dictionary
/// for the duration of `OpenAIClusterRouter.handle`.
final class OpenAITokenUsageSession: @unchecked Sendable {
    let endpoint: String
    let startedAt: Int
    private var id: String?
    private var model: String?
    private var inputTokens = 0
    private var outputTokens = 0
    private var cacheReadTokens = 0
    private var cacheWriteTokens = 0

    init(endpoint: String, startedAt: Int = Int(Date().timeIntervalSince1970)) {
        self.endpoint = endpoint
        self.startedAt = startedAt
    }

    func add(
        id: String, model: String, inputTokens: Int, outputTokens: Int,
        cacheReadTokens: Int, cacheWriteTokens: Int
    ) {
        let input = max(0, inputTokens)
        let output = max(0, outputTokens)
        let read = max(0, cacheReadTokens)
        let write = max(0, cacheWriteTokens)
        self.inputTokens += input
        self.outputTokens += output
        self.cacheReadTokens += read
        self.cacheWriteTokens += write
        self.id = id
        self.model = model
    }

    func makeDraft() -> OpenAITokenUsageDraft? {
        guard let id, let model,
            inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens > 0
        else { return nil }
        return OpenAITokenUsageDraft(
            id: id, endpoint: endpoint, model: model, createdAt: startedAt,
            inputTokens: inputTokens, outputTokens: outputTokens,
            cacheReadTokens: cacheReadTokens, cacheWriteTokens: cacheWriteTokens)
    }
}

func currentOpenAIUsageSession() -> OpenAITokenUsageSession? {
    Thread.current.threadDictionary[openAIUsageSessionThreadKey] as? OpenAITokenUsageSession
}

@discardableResult
func installOpenAIUsageSession(
    _ session: OpenAITokenUsageSession?
) -> OpenAITokenUsageSession? {
    let dictionary = Thread.current.threadDictionary
    let previous = dictionary[openAIUsageSessionThreadKey] as? OpenAITokenUsageSession
    if let session {
        dictionary[openAIUsageSessionThreadKey] = session
    } else {
        dictionary.removeObject(forKey: openAIUsageSessionThreadKey)
    }
    return previous
}

extension OpenAIClusterRouter {
    /// Records model usage for one generation or forwarded provider call. A
    /// top-level `handle` session aggregates these into one request record.
    func recordTokenUsage(
        id: String, endpoint: String, model: String,
        inputTokens: Int, outputTokens: Int,
        cacheReadTokens: Int, cacheWriteTokens: Int
    ) {
        let input = max(0, inputTokens)
        let output = max(0, outputTokens)
        let read = max(0, cacheReadTokens)
        let write = max(0, cacheWriteTokens)
        if let session = currentOpenAIUsageSession() {
            session.add(
                id: id, model: model, inputTokens: input, outputTokens: output,
                cacheReadTokens: read, cacheWriteTokens: write)
            return
        }
        usageLedger.record(
            OpenAITokenUsageDraft(
                id: id, endpoint: endpoint, model: model,
                createdAt: Int(Date().timeIntervalSince1970),
                inputTokens: input, outputTokens: output,
                cacheReadTokens: read, cacheWriteTokens: write))
    }

    /// The uncached input portion of a provider prompt for the local model.
    static func disjointInputTokens(
        promptTokens: Int, cacheReadTokens: Int, cacheWriteTokens: Int
    ) -> Int {
        max(0, promptTokens - max(0, cacheReadTokens) - max(0, cacheWriteTokens))
    }

    func handleTokenUsage(path: String, query: String) -> OpenAIHTTPResponse {
        if path == "/v1/usage" {
            return handleTokenUsageSummary(query: query)
        }
        let prefix = "/v1/usage/"
        guard path.hasPrefix(prefix) else {
            return tokenUsageError("unknown usage route", status: 404, code: "usage_not_found")
        }
        let rawID = String(path.dropFirst(prefix.count))
        let id = rawID.removingPercentEncoding ?? rawID
        guard !id.isEmpty, !id.contains("/") else {
            return tokenUsageError("usage record not found", status: 404, code: "usage_not_found")
        }
        guard let record = usageLedger.record(id: id) else {
            return tokenUsageError("usage record not found", status: 404, code: "usage_not_found")
        }
        guard let data = try? JSONSerialization.data(
            withJSONObject: tokenUsageRecordObject(record), options: [.sortedKeys])
        else {
            return tokenUsageError(
                "unable to encode usage record", status: 500, code: "usage_encoding_failed")
        }
        return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
    }

    private func handleTokenUsageSummary(query: String) -> OpenAIHTTPResponse {
        let filters = Self.queryDictionary(query)
        let after: Int
        if let raw = filters["after"], !raw.isEmpty {
            guard let parsed = Int(raw), parsed >= 0 else {
                return tokenUsageError(
                    "after must be a non-negative integer", status: 400, code: "invalid_cursor")
            }
            after = parsed
        } else {
            after = 0
        }
        let limit: Int
        if let raw = filters["limit"], !raw.isEmpty {
            guard let parsed = Int(raw), (0...1_000).contains(parsed) else {
                return tokenUsageError(
                    "limit must be an integer from 0 through 1000",
                    status: 400, code: "invalid_limit")
            }
            limit = parsed
        } else {
            limit = 100
        }
        let since: Double?
        if let raw = filters["since"], !raw.isEmpty {
            guard let parsed = Double(raw), parsed.isFinite, parsed >= 0 else {
                return tokenUsageError(
                    "since must be a non-negative Unix timestamp",
                    status: 400, code: "invalid_since")
            }
            since = parsed
        } else {
            since = nil
        }
        let until: Double?
        if let raw = filters["until"], !raw.isEmpty {
            guard let parsed = Double(raw), parsed.isFinite, parsed >= 0 else {
                return tokenUsageError(
                    "until must be a non-negative Unix timestamp",
                    status: 400, code: "invalid_until")
            }
            until = parsed
        } else {
            until = nil
        }
        if let since, let until, since > until {
            return tokenUsageError(
                "since must not be greater than until", status: 400, code: "invalid_time_window")
        }
        let result = usageLedger.query(
            after: after, limit: limit, since: since, until: until)
        let object: [String: Any] = [
            "object": "usage",
            "input_tokens": result.totals.inputTokens,
            "output_tokens": result.totals.outputTokens,
            "cache_read_tokens": result.totals.cacheReadTokens,
            "cache_write_tokens": result.totals.cacheWriteTokens,
            "total_input_tokens": result.totals.totalInputTokens,
            "total_tokens": result.totals.totalTokens,
            "request_count": result.requestCount,
            "requests": result.records.map { tokenUsageRecordObject($0) },
            "has_more": result.hasMore,
            "next_cursor": result.nextCursor,
            "latest_sequence": result.latestSequence,
            "since": result.since ?? NSNull(),
            "until": result.until ?? NSNull()
        ]
        guard let data = try? JSONSerialization.data(
            withJSONObject: object, options: [.sortedKeys])
        else {
            return tokenUsageError(
                "unable to encode usage summary", status: 500, code: "usage_encoding_failed")
        }
        return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
    }

    private func tokenUsageRecordObject(
        _ record: OpenAITokenUsageRecord
    ) -> [String: Any] {
        [
            "object": "usage.request",
            "id": record.id,
            "sequence": record.sequence,
            "created_at": record.createdAt,
            "endpoint": record.endpoint,
            "model": record.model,
            "input_tokens": record.inputTokens,
            "output_tokens": record.outputTokens,
            "cache_read_tokens": record.cacheReadTokens,
            "cache_write_tokens": record.cacheWriteTokens,
            "total_input_tokens": record.totalInputTokens,
            "total_tokens": record.totalTokens
        ]
    }

    private func tokenUsageError(
        _ message: String, status: Int, code: String
    ) -> OpenAIHTTPResponse {
        let object: [String: Any] = [
            "error": [
                "message": message, "type": "invalid_request_error",
                "param": NSNull(), "code": APIErrorFeedback.code(status: status, legacy: code),
                "legacy_code": code
            ]
        ]
        let data = (try? JSONSerialization.data(
            withJSONObject: object, options: [.sortedKeys])) ?? Data("{}".utf8)
        let statusText: String
        switch status {
        case 404: statusText = "Not Found"
        case 500: statusText = "Internal Server Error"
        default: statusText = "Bad Request"
        }
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }
}
