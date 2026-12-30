import Foundation
import Runtime

/// Short-lived in-memory conversation state for the Anthropic Message threads
/// beta (`thread: {type: "create"|"continue"}`).
///
/// Each turn stores ONLY its delta messages (`deltaMessages`) plus an optional
/// `parentID` link to the previous turn, avoiding O(N^2) message duplication
/// across multi-turn threads. Reconstructed histories and total store bytes are
/// strictly bounded so large media turns cannot exhaust 8 GB node memory.
final class AnthropicThreadStore: @unchecked Sendable {
    static let defaultMaxChainMessages = 256
    static let defaultMaxTotalBytes = 64 * 1024 * 1024
    static let defaultMaxThreadBytes = 16 * 1024 * 1024

    struct Entry {
        let messages: [SendableJSON]
        let system: SendableJSON?
        let tools: SendableJSON?
        let toolChoice: SendableJSON?
        let createdAt: Date
        var lastUsedAt: Date
    }

    private struct Node {
        let parentID: String?
        let deltaMessages: [SendableJSON]
        let system: SendableJSON?
        let tools: SendableJSON?
        let toolChoice: SendableJSON?
        let byteSize: Int
        let createdAt: Date
        var lastUsedAt: Date
    }

    private let lock = NSLock()
    private let ttl: TimeInterval
    private let limit: Int
    private let maxChainMessages: Int
    private let maxTotalBytes: Int
    private let maxThreadBytes: Int
    private var nodes: [String: Node] = [:]
    private var totalBytes = 0

    init(
        maxChainMessages: Int = AnthropicThreadStore.defaultMaxChainMessages,
        maxTotalBytes: Int = AnthropicThreadStore.defaultMaxTotalBytes,
        maxThreadBytes: Int = AnthropicThreadStore.defaultMaxThreadBytes
    ) {
        let environment = ProcessInfo.processInfo.environment
        self.ttl = max(1, Double(environment["TTDD_ANTHROPIC_THREAD_TTL_SECONDS"] ?? "") ?? 3600)
        self.limit = max(1, Int(environment["TTDD_ANTHROPIC_THREAD_LIMIT"] ?? "") ?? 512)
        self.maxChainMessages = max(
            2,
            Int(environment["TTDD_ANTHROPIC_THREAD_MAX_MESSAGES"] ?? "") ?? maxChainMessages)
        self.maxTotalBytes = max(
            64 * 1024,
            Int(environment["TTDD_ANTHROPIC_THREAD_MAX_BYTES"] ?? "") ?? maxTotalBytes)
        self.maxThreadBytes = max(
            32 * 1024,
            Int(environment["TTDD_ANTHROPIC_THREAD_ENTRY_MAX_BYTES"] ?? "") ?? maxThreadBytes)
    }

    private static func estimatedBytes(_ value: SendableJSON?, depth: Int = 0) -> Int {
        guard let value, depth < 64 else { return 0 }
        switch value {
        case .string(let s): return s.utf8.count + 8
        case .number, .bool, .null: return 16
        case .array(let arr):
            return 16 + arr.reduce(0) { $0 + estimatedBytes($1, depth: depth + 1) }
        case .object(let obj):
            return 16 + obj.reduce(0) {
                $0 + $1.key.utf8.count + estimatedBytes($1.value, depth: depth + 1)
            }
        }
    }

    /// Stores a turn delta linked to `parentID` (or full initial messages when `parentID == nil`).
    /// Returns false if the single turn delta exceeds `maxThreadBytes`.
    @discardableResult
    func store(
        id: String,
        parentID: String? = nil,
        messages: [SendableJSON],
        system: SendableJSON?,
        tools: SendableJSON?,
        toolChoice: SendableJSON?
    ) -> Bool {
        let trimmedMessages = Array(messages.suffix(maxChainMessages))
        var deltaBytes = 128
        for msg in trimmedMessages {
            deltaBytes += Self.estimatedBytes(msg)
        }
        if parentID == nil {
            deltaBytes += Self.estimatedBytes(system)
            deltaBytes += Self.estimatedBytes(tools)
            deltaBytes += Self.estimatedBytes(toolChoice)
        }
        guard deltaBytes <= maxThreadBytes, deltaBytes <= maxTotalBytes else {
            return false
        }
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        pruneLocked(now: now)
        if let existing = nodes.removeValue(forKey: id) {
            totalBytes = max(0, totalBytes - existing.byteSize)
        }
        while totalBytes + deltaBytes > maxTotalBytes, !nodes.isEmpty {
            guard let oldest = nodes.min(by: { $0.value.lastUsedAt < $1.value.lastUsedAt })?.key else {
                break
            }
            removeNodeLocked(oldest)
        }
        let validParent = parentID.flatMap { nodes[$0] != nil ? $0 : nil }
        let resolvedSystem = system ?? validParent.flatMap { nodes[$0]?.system }
        let resolvedTools = tools ?? validParent.flatMap { nodes[$0]?.tools }
        let resolvedChoice = toolChoice ?? validParent.flatMap { nodes[$0]?.toolChoice }
        nodes[id] = Node(
            parentID: validParent,
            deltaMessages: trimmedMessages,
            system: resolvedSystem,
            tools: resolvedTools,
            toolChoice: resolvedChoice,
            byteSize: deltaBytes,
            createdAt: now,
            lastUsedAt: now
        )
        totalBytes += deltaBytes
        pruneLocked(now: now)
        return true
    }

    func continueThread(_ id: String) -> Entry? {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        pruneLocked(now: now)
        guard let leaf = nodes[id] else { return nil }
        var chain: [String] = []
        var cursor: String? = id
        var visited = Set<String>()
        while let current = cursor {
            guard visited.insert(current).inserted, let node = nodes[current] else {
                // Broken ancestor link (evicted or cycle): fail closed as expired/not-found.
                return nil
            }
            chain.append(current)
            cursor = node.parentID
        }
        var combined: [SendableJSON] = []
        var accBytes = 0
        for turnID in chain.reversed() {
            guard var node = nodes[turnID] else { return nil }
            node.lastUsedAt = now
            nodes[turnID] = node
            combined.append(contentsOf: node.deltaMessages)
            accBytes += node.byteSize
        }
        if combined.count > maxChainMessages {
            combined = Array(combined.suffix(maxChainMessages))
        }
        if accBytes > maxThreadBytes * 4 {
            while combined.count > 2,
                combined.reduce(0, { $0 + Self.estimatedBytes($1) }) > maxThreadBytes
            {
                combined.removeFirst(2)
            }
        }
        return Entry(
            messages: combined,
            system: leaf.system,
            tools: leaf.tools,
            toolChoice: leaf.toolChoice,
            createdAt: leaf.createdAt,
            lastUsedAt: now
        )
    }

    private func removeNodeLocked(_ id: String) {
        if let removed = nodes.removeValue(forKey: id) {
            totalBytes = max(0, totalBytes - removed.byteSize)
        }
    }

    private func pruneLocked(now: Date) {
        let expiry = now.addingTimeInterval(-ttl)
        let expired = nodes.filter { $0.value.lastUsedAt < expiry }.map(\.key)
        for id in expired {
            removeNodeLocked(id)
        }
        if nodes.count > limit {
            let ordered = nodes.sorted { $0.value.lastUsedAt < $1.value.lastUsedAt }
            for (id, _) in ordered.prefix(nodes.count - limit) {
                removeNodeLocked(id)
            }
        }
    }
}
