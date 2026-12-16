import Foundation

struct OpenAIStoredResponse: Sendable {
    let previousID: String?
    let inputMessages: [OpenAIChatMessage]
    let outputMessages: [OpenAIChatMessage]
    let createdAt: Date
}

/// Bounded in-memory response state for OpenAI Responses
/// `previous_response_id`. Each entry stores only its own input/output and a
/// link to the prior response, so a long chain does not duplicate the whole
/// conversation per turn. Entries are lost on process restart.
final class OpenAIResponseStore: @unchecked Sendable {
    private let lock = NSLock()
    private var entries: [String: OpenAIStoredResponse] = [:]
    private var order: [String] = []
    private let limit: Int
    private let ttl: TimeInterval

    init() {
        let environment = ProcessInfo.processInfo.environment
        let configuredLimit = Int(environment["TTDD_RESPONSE_STORE_LIMIT"] ?? "") ?? 512
        self.limit = max(1, configuredLimit)
        let configuredTTL = Double(environment["TTDD_RESPONSE_STORE_TTL_SECONDS"] ?? "") ?? 86_400
        self.ttl = max(1, configuredTTL)
    }

    func store(
        id: String, previousID: String?, inputMessages: [OpenAIChatMessage],
        outputMessages: [OpenAIChatMessage]
    ) {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        entries[id] = OpenAIStoredResponse(
            previousID: previousID, inputMessages: inputMessages,
            outputMessages: outputMessages, createdAt: Date())
        order.append(id)
        while order.count > limit, let oldest = order.first {
            order.removeFirst()
            entries.removeValue(forKey: oldest)
        }
    }

    /// Reconstructs the conversation represented by a previous response id.
    /// Returns nil if the id or any response in its chain is missing/expired.
    func conversation(for id: String) -> [OpenAIChatMessage]? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        var chain: [OpenAIStoredResponse] = []
        var cursor: String? = id
        var visited: Set<String> = []
        while let current = cursor {
            guard visited.insert(current).inserted, let entry = entries[current] else {
                return nil
            }
            chain.append(entry)
            cursor = entry.previousID
        }
        var messages: [OpenAIChatMessage] = []
        for entry in chain.reversed() {
            messages.append(contentsOf: entry.inputMessages)
            messages.append(contentsOf: entry.outputMessages)
        }
        return messages
    }

    private func pruneLocked(now: Date) {
        let cutoff = now.addingTimeInterval(-ttl)
        let expired = entries.filter { $0.value.createdAt < cutoff }.map(\.key)
        if expired.isEmpty { return }
        let expiredSet = Set(expired)
        entries = entries.filter { !expiredSet.contains($0.key) }
        order.removeAll { expiredSet.contains($0) }
    }
}
