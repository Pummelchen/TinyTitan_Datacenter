import Foundation
import Runtime

/// Short-lived in-memory conversation state for the Anthropic Message threads
/// beta (`thread: {type: "create"|"continue"}`). The server keeps the raw
/// Anthropic messages, system prompt and tools for each latest assistant id,
/// and expires entries one hour after their last use, matching the published
/// thread retention contract.
final class AnthropicThreadStore: @unchecked Sendable {
    struct Entry {
        let messages: [SendableJSON]
        let system: SendableJSON?
        let tools: SendableJSON?
        let toolChoice: SendableJSON?
        let createdAt: Date
        var lastUsedAt: Date
    }

    private let lock = NSLock()
    private let ttl: TimeInterval
    private let limit: Int
    private var entries: [String: Entry] = [:]

    init() {
        let environment = ProcessInfo.processInfo.environment
        self.ttl = max(1, Double(environment["TTDD_ANTHROPIC_THREAD_TTL_SECONDS"] ?? "") ?? 3600)
        self.limit = max(1, Int(environment["TTDD_ANTHROPIC_THREAD_LIMIT"] ?? "") ?? 512)
    }

    func store(
        id: String, messages: [SendableJSON], system: SendableJSON?,
        tools: SendableJSON?, toolChoice: SendableJSON?
    ) {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        pruneLocked(now: now)
        entries[id] = Entry(
            messages: messages, system: system, tools: tools,
            toolChoice: toolChoice, createdAt: now, lastUsedAt: now)
        pruneLocked(now: now)
    }

    func continueThread(_ id: String) -> Entry? {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        pruneLocked(now: now)
        guard var entry = entries[id] else { return nil }
        entry.lastUsedAt = now
        entries[id] = entry
        return entry
    }

    private func pruneLocked(now: Date) {
        let expiry = now.addingTimeInterval(-ttl)
        entries = entries.filter { $0.value.lastUsedAt >= expiry }
        if entries.count > limit {
            let ordered = entries.sorted { $0.value.lastUsedAt < $1.value.lastUsedAt }
            for (id, _) in ordered.prefix(entries.count - limit) {
                entries.removeValue(forKey: id)
            }
        }
    }
}
