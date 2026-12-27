import Foundation

/// In-process state for OpenAI Responses created with `background: true`.
/// Completed responses live in the durable response store; this store only
/// holds queued/in-progress/cancelled/failed jobs with bounded queue depth,
/// retained byte budget, and TTL so queued payloads cannot exhaust node RAM.
final class OpenAIBackgroundResponseStore: @unchecked Sendable {
    static let defaultMaxJobs = 64
    static let defaultMaxPendingBytes = 128 * 1024 * 1024
    static let defaultTTLSeconds: TimeInterval = 3600

    struct Snapshot {
        let status: String
        let body: Data
        let cancellation: OpenAIGenerationCancellation
    }

    private struct Job {
        var status: String
        var body: Data
        var retainedRequestBytes: Int
        let createdAt: Date
        let cancellation: OpenAIGenerationCancellation
    }

    private let lock = NSLock()
    private let maxJobs: Int
    private let maxPendingBytes: Int
    private let ttlSeconds: TimeInterval
    private var jobs: [String: Job] = [:]
    private var deletedIDs: Set<String> = []
    private var deletedOrder: [String] = []
    private var pendingRequestBytes = 0

    init(
        maxJobs: Int = OpenAIBackgroundResponseStore.defaultMaxJobs,
        maxPendingBytes: Int = OpenAIBackgroundResponseStore.defaultMaxPendingBytes,
        ttlSeconds: TimeInterval = OpenAIBackgroundResponseStore.defaultTTLSeconds
    ) {
        let env = ProcessInfo.processInfo.environment
        let envMaxJobs = Int(env["TTDD_BACKGROUND_RESPONSE_LIMIT"] ?? "")
        let envMaxBytes = Int(env["TTDD_BACKGROUND_RESPONSE_MAX_BYTES"] ?? "")
        let envTTL = Double(env["TTDD_BACKGROUND_RESPONSE_TTL_SECONDS"] ?? "")
        self.maxJobs = max(1, envMaxJobs ?? maxJobs)
        self.maxPendingBytes = max(1024, envMaxBytes ?? maxPendingBytes)
        self.ttlSeconds = max(1, envTTL ?? ttlSeconds)
    }

    /// Reserves a background job slot and byte budget. Returns false if the queue
    /// or byte budget is full after pruning expired terminal jobs.
    @discardableResult
    func create(
        id: String, status: String, body: Data,
        cancellation: OpenAIGenerationCancellation,
        retainedRequestBytes: Int = 0
    ) -> Bool {
        let reqBytes = max(0, retainedRequestBytes)
        let now = Date()
        lock.lock()
        defer { lock.unlock() }
        pruneExpiredLocked(now: now)
        guard jobs.count < maxJobs,
            pendingRequestBytes + reqBytes <= maxPendingBytes
        else {
            return false
        }
        deletedIDs.remove(id)
        jobs[id] = Job(
            status: status, body: body, retainedRequestBytes: reqBytes,
            createdAt: now, cancellation: cancellation)
        pendingRequestBytes += reqBytes
        return true
    }

    func releaseRetainedRequestBytes(_ id: String) {
        lock.lock()
        defer { lock.unlock() }
        guard var job = jobs[id], job.retainedRequestBytes > 0 else { return }
        pendingRequestBytes = max(0, pendingRequestBytes - job.retainedRequestBytes)
        job.retainedRequestBytes = 0
        jobs[id] = job
    }

    func isDeletedOrCancelled(_ id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        if deletedIDs.contains(id) { return true }
        if let job = jobs[id], job.status == "cancelled" { return true }
        return false
    }

    func snapshot(_ id: String) -> Snapshot? {
        lock.lock()
        defer { lock.unlock() }
        pruneExpiredLocked(now: Date())
        guard let job = jobs[id] else { return nil }
        return Snapshot(
            status: job.status, body: job.body, cancellation: job.cancellation)
    }

    func updateStatus(_ id: String, status: String) {
        lock.lock()
        defer { lock.unlock() }
        guard !deletedIDs.contains(id), var job = jobs[id] else { return }
        guard job.status != "cancelled" else { return }
        job.status = status
        job.body = Self.rewritingStatus(job.body, status: status)
        jobs[id] = job
    }

    /// Marks a job cancelled and returns the response object to poll.
    func cancel(_ id: String) -> Data? {
        lock.lock()
        if var job = jobs[id] {
            pendingRequestBytes = max(0, pendingRequestBytes - job.retainedRequestBytes)
            job.retainedRequestBytes = 0
            job.status = "cancelled"
            job.body = Self.rewritingStatus(job.body, status: "cancelled")
            let body = job.body
            let cancellation = job.cancellation
            jobs[id] = job
            lock.unlock()
            cancellation.cancel()
            return body
        }
        lock.unlock()
        return nil
    }

    func fail(_ id: String, message: String) -> Data? {
        lock.lock()
        defer { lock.unlock() }
        guard !deletedIDs.contains(id), var job = jobs[id], job.status != "cancelled" else {
            return nil
        }
        pendingRequestBytes = max(0, pendingRequestBytes - job.retainedRequestBytes)
        job.retainedRequestBytes = 0
        job.status = "failed"
        let error: [String: Any] = [
            "id": id, "object": "response", "status": "failed",
            "error": [
                "code": APIErrorFeedback.code(status: 500, legacy: "server_error"),
                "legacy_code": "server_error", "message": message
            ]
        ]
        job.body = (try? JSONSerialization.data(
            withJSONObject: error, options: [.sortedKeys])) ?? job.body
        let body = job.body
        jobs[id] = job
        return body
    }

    /// Atomically cancels and removes a background job, recording a tombstone so an
    /// already-dispatched worker cannot resurrect the entry in `responseStore`.
    @discardableResult
    func deleteAndTombstone(_ id: String) -> Bool {
        var toCancel: OpenAIGenerationCancellation?
        lock.lock()
        let existed = jobs[id] != nil
        if let removed = jobs.removeValue(forKey: id) {
            pendingRequestBytes = max(0, pendingRequestBytes - removed.retainedRequestBytes)
            toCancel = removed.cancellation
        }
        recordTombstoneLocked(id)
        lock.unlock()
        toCancel?.cancel()
        return existed
    }

    func remove(_ id: String) {
        lock.lock()
        if let removed = jobs.removeValue(forKey: id) {
            pendingRequestBytes = max(0, pendingRequestBytes - removed.retainedRequestBytes)
        }
        lock.unlock()
    }

    private func recordTombstoneLocked(_ id: String) {
        guard !deletedIDs.contains(id) else { return }
        deletedIDs.insert(id)
        deletedOrder.append(id)
        while deletedOrder.count > maxJobs * 4 {
            let evicted = deletedOrder.removeFirst()
            deletedIDs.remove(evicted)
        }
    }

    private func pruneExpiredLocked(now: Date) {
        let cutoff = now.addingTimeInterval(-ttlSeconds)
        var toCancel: [OpenAIGenerationCancellation] = []
        let expiredKeys = jobs.filter { $0.value.createdAt < cutoff }.map(\.key)
        for key in expiredKeys {
            if let removed = jobs.removeValue(forKey: key) {
                pendingRequestBytes = max(0, pendingRequestBytes - removed.retainedRequestBytes)
                if removed.status == "queued" || removed.status == "in_progress" {
                    toCancel.append(removed.cancellation)
                }
            }
        }
        for token in toCancel {
            token.cancel()
        }
    }

    private static func rewritingStatus(_ body: Data, status: String) -> Data {
        guard var object = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        else { return body }
        object["status"] = status
        guard JSONSerialization.isValidJSONObject(object),
            let data = try? JSONSerialization.data(
                withJSONObject: object, options: [.sortedKeys])
        else { return body }
        return data
    }
}
