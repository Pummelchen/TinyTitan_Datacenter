import Foundation

/// In-process state for OpenAI Responses created with `background: true`.
/// Completed responses live in the durable response store; this store only
/// holds queued/in-progress/cancelled jobs until completion.
final class OpenAIBackgroundResponseStore: @unchecked Sendable {
    struct Snapshot {
        let status: String
        let body: Data
        let cancellation: OpenAIGenerationCancellation
    }

    private struct Job {
        var status: String
        var body: Data
        let cancellation: OpenAIGenerationCancellation
    }

    private let lock = NSLock()
    private var jobs: [String: Job] = [:]

    func create(
        id: String, status: String, body: Data,
        cancellation: OpenAIGenerationCancellation
    ) {
        lock.lock()
        jobs[id] = Job(status: status, body: body, cancellation: cancellation)
        lock.unlock()
    }

    func snapshot(_ id: String) -> Snapshot? {
        lock.lock()
        defer { lock.unlock() }
        guard let job = jobs[id] else { return nil }
        return Snapshot(
            status: job.status, body: job.body, cancellation: job.cancellation)
    }

    func updateStatus(_ id: String, status: String) {
        lock.lock()
        defer { lock.unlock() }
        guard var job = jobs[id] else { return }
        guard job.status != "cancelled" else { return }
        job.status = status
        job.body = Self.rewritingStatus(job.body, status: status)
        jobs[id] = job
    }

    /// Marks a job cancelled and returns the response object to poll.
    func cancel(_ id: String) -> Data? {
        lock.lock()
        if var job = jobs[id] {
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
        guard var job = jobs[id], job.status != "cancelled" else { return nil }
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

    func remove(_ id: String) {
        lock.lock()
        jobs.removeValue(forKey: id)
        lock.unlock()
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
