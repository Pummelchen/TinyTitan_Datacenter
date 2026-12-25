import Darwin
import Foundation
import os

struct TTDDLiveMetricsSnapshot: Codable, Sendable {
    let rank: Int
    let pid: Int32
    let model: String?
    let state: String
    let promptTokens: Int
    let maxTokens: Int
    let prefillTokens: Int
    let prefillElapsedMs: Double
    let prefillTokPerSec: Double
    let decodeTokens: Int
    let decodeElapsedMs: Double
    let decodeTokPerSec: Double
    let attempt: Int
    let maxAttempts: Int
    let lastError: String?
    let updatedAt: Double
}

/// Writes a small, atomic JSON snapshot for the local TTDD rank. The file is
/// intentionally process-local so every per-node monitor can inspect its own
/// instance without scraping logs or calling another service.
final class TTDDLiveMetrics: @unchecked Sendable {
    private struct State {
        var state = "idle"
        var model: String?
        var promptTokens = 0
        var maxTokens = 0
        var prefillTokens = 0
        var decodeTokens = 0
        var attempt = 0
        var maxAttempts = 0
        var prefillStartNs: UInt64?
        var prefillEndNs: UInt64?
        var decodeStartNs: UInt64?
        var decodeEndNs: UInt64?
        var lastError: String?
    }

    private let rank: Int
    private let path: URL
    private var lock = os_unfair_lock()
    private let queue = DispatchQueue(label: "ttdd.live-metrics", qos: .utility)
    private var state = State()
    private var timer: DispatchSourceTimer?

    init(rank: Int, directory: URL) {
        self.rank = rank
        let filePath = directory.appendingPathComponent("ttdd-rank\(rank).metrics.json")
        self.path = filePath
        try? FileManager.default.createDirectory(
            at: directory, withIntermediateDirectories: true)
        let timer = DispatchSource.makeTimerSource(queue: queue)
        self.timer = timer
        timer.schedule(deadline: .now() + 0.25, repeating: 0.25)
        timer.setEventHandler { [weak self] in self?.write() }
        timer.resume()
        queue.async { [weak self] in self?.write() }
    }

    deinit {
        timer?.cancel()
    }

    func setModel(_ model: String) {
        os_unfair_lock_lock(&lock)
        state.model = model
        os_unfair_lock_unlock(&lock)
    }

    func beginAttempt(
        promptTokens: Int, maxTokens: Int, attempt: Int, maxAttempts: Int
    ) {
        let now = DispatchTime.now().uptimeNanoseconds
        os_unfair_lock_lock(&lock)
        state = State(
            state: "prefill",
            model: state.model,
            promptTokens: promptTokens,
            maxTokens: maxTokens,
            attempt: attempt,
            maxAttempts: maxAttempts,
            prefillStartNs: now
        )
        os_unfair_lock_unlock(&lock)
    }

    func prefillProgress(completed: Int) {
        os_unfair_lock_lock(&lock)
        state.prefillTokens = min(max(0, completed), max(0, state.promptTokens))
        os_unfair_lock_unlock(&lock)
    }

    func completePrefill(completed: Int) {
        let now = DispatchTime.now().uptimeNanoseconds
        os_unfair_lock_lock(&lock)
        state.prefillTokens = min(max(0, completed), max(0, state.promptTokens))
        if state.prefillStartNs != nil && state.prefillEndNs == nil {
            state.prefillEndNs = now
        }
        os_unfair_lock_unlock(&lock)
    }

    func decodeProgress(generated: Int) {
        os_unfair_lock_lock(&lock)
        if state.decodeStartNs == nil || state.prefillEndNs == nil {
            let now = DispatchTime.now().uptimeNanoseconds
            if state.decodeStartNs == nil {
                state.decodeStartNs = now
            }
            if state.prefillEndNs == nil {
                state.prefillEndNs = now
            }
        }
        state.decodeTokens = max(0, generated)
        state.state = "decode"
        os_unfair_lock_unlock(&lock)
    }

    func stalled(attempt: Int, maxAttempts: Int) {
        os_unfair_lock_lock(&lock)
        state.state = "stalled"
        state.attempt = attempt
        state.maxAttempts = maxAttempts
        state.lastError = "generation stalled"
        os_unfair_lock_unlock(&lock)
    }

    func finish(error: String?) {
        let now = DispatchTime.now().uptimeNanoseconds
        os_unfair_lock_lock(&lock)
        if state.prefillStartNs != nil && state.prefillEndNs == nil {
            state.prefillEndNs = now
        }
        if state.decodeStartNs != nil && state.decodeEndNs == nil {
            state.decodeEndNs = now
        }
        if let error {
            state.state = "error"
            state.lastError = error
        } else {
            state.state = "idle"
            state.lastError = nil
        }
        os_unfair_lock_unlock(&lock)
    }

    private func write() {
        let nowNs = DispatchTime.now().uptimeNanoseconds
        let snapshot = snapshot(nowNs: nowNs)
        let encoder = JSONEncoder()
        encoder.keyEncodingStrategy = .convertToSnakeCase
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(snapshot) else {
            return
        }
        try? data.write(to: path, options: .atomic)
    }

    private func snapshot(nowNs: UInt64) -> TTDDLiveMetricsSnapshot {
        os_unfair_lock_lock(&lock)
        let current = state
        os_unfair_lock_unlock(&lock)

        let prefillEnd = current.prefillEndNs
            ?? (current.state == "prefill" || current.state == "stalled" ? nowNs : nil)
        let decodeEnd = current.decodeEndNs
            ?? (current.state == "decode" ? nowNs : nil)
        let prefillElapsedNs: UInt64 = {
            guard let start = current.prefillStartNs, let end = prefillEnd, end >= start else {
                return 0
            }
            return end - start
        }()
        let decodeElapsedNs: UInt64 = {
            guard let start = current.decodeStartNs, let end = decodeEnd, end >= start else {
                return 0
            }
            return end - start
        }()
        let prefillSeconds = Double(prefillElapsedNs) / 1_000_000_000.0
        let decodeSeconds = Double(decodeElapsedNs) / 1_000_000_000.0
        let prefillRate = prefillSeconds > 0
            ? Double(current.prefillTokens) / prefillSeconds
            : 0
        let decodeRate = decodeSeconds > 0
            ? Double(current.decodeTokens) / decodeSeconds
            : 0

        return TTDDLiveMetricsSnapshot(
            rank: rank,
            pid: getpid(),
            model: current.model,
            state: current.state,
            promptTokens: current.promptTokens,
            maxTokens: current.maxTokens,
            prefillTokens: current.prefillTokens,
            prefillElapsedMs: Double(prefillElapsedNs) / 1_000_000.0,
            prefillTokPerSec: prefillRate,
            decodeTokens: current.decodeTokens,
            decodeElapsedMs: Double(decodeElapsedNs) / 1_000_000.0,
            decodeTokPerSec: decodeRate,
            attempt: current.attempt,
            maxAttempts: current.maxAttempts,
            lastError: current.lastError,
            updatedAt: Date().timeIntervalSince1970
        )
    }
}
