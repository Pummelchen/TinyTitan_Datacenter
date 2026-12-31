import Foundation
import Runtime

struct OpenAIStoredConversation: Codable, Equatable, Sendable {
    let id: String
    let createdAt: Date
    var metadata: [String: String]
    var items: [SendableJSON]

    var object: [String: Any] {
        [
            "id": id,
            "object": "conversation",
            "created_at": Int(createdAt.timeIntervalSince1970),
            "metadata": metadata
        ]
    }
}

/// Bounded local storage for the OpenAI Conversations API.
///
/// One permission-restricted JSON file is written per conversation under
/// Application Support (configurable with `TTDD_CONVERSATION_STORE_DIR`).
/// Conversations and their items expire after `TTDD_CONVERSATION_STORE_TTL_SECONDS`
/// (default seven days); a `memory`/`off` directory disables disk persistence.
final class OpenAIConversationStore: @unchecked Sendable {
    private let lock = NSLock()
    private let directory: URL?
    private let ttl: TimeInterval
    private let limit: Int
    private let maxRAMBytes: Int
    private let maxConversationBytes: Int
    private var cache: [String: OpenAIStoredConversation] = [:]
    private var cacheOrder: [String] = []
    private var cacheBytesByID: [String: Int] = [:]
    private var cacheBytesTotal = 0
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        self.ttl = max(1, Double(environment["TTDD_CONVERSATION_STORE_TTL_SECONDS"] ?? "") ?? 604_800)
        self.limit = max(1, Int(environment["TTDD_CONVERSATION_STORE_LIMIT"] ?? "") ?? 512)
        self.maxRAMBytes = max(
            1024 * 1024,
            Int(environment["TTDD_CONVERSATION_STORE_RAM_MAX_BYTES"] ?? "") ?? (64 * 1024 * 1024))
        self.maxConversationBytes = max(
            256 * 1024,
            Int(environment["TTDD_CONVERSATION_MAX_BYTES"] ?? "") ?? (16 * 1024 * 1024))
        let requested: URL?
        if let directory {
            requested = directory
        } else if let configured = environment["TTDD_CONVERSATION_STORE_DIR"] {
            let normalized = configured.trimmingCharacters(in: .whitespacesAndNewlines)
            if normalized.lowercased() == "memory" || normalized.lowercased() == "off" {
                requested = nil
            } else if normalized.isEmpty {
                requested = Self.defaultDirectory
            } else {
                requested = URL(
                    fileURLWithPath: (normalized as NSString).expandingTildeInPath,
                    isDirectory: true)
            }
        } else {
            requested = Self.defaultDirectory
        }
        self.directory = requested.flatMap(Self.prepareDirectory)
        encoder.dateEncodingStrategy = .iso8601
        decoder.dateDecodingStrategy = .iso8601
    }

    private static var defaultDirectory: URL {
        let base = FileManager.default.urls(
            for: .applicationSupportDirectory, in: .userDomainMask
        ).first
        return (base ?? URL(fileURLWithPath: NSTemporaryDirectory()))
            .appendingPathComponent("TinyTitanDatacenter/conversation-store", isDirectory: true)
    }

    private static func prepareDirectory(_ url: URL) -> URL? {
        do {
            try FileManager.default.createDirectory(
                at: url, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o700], ofItemAtPath: url.path)
            return url
        } catch {
            return nil
        }
    }

    private static func estimatedJSONBytes(_ value: SendableJSON, depth: Int = 0) -> Int {
        guard depth < 64 else { return 16 }
        switch value {
        case .string(let s): return s.utf8.count + 8
        case .number, .bool, .null: return 16
        case .array(let arr):
            return 16 + arr.reduce(0) { $0 + estimatedJSONBytes($1, depth: depth + 1) }
        case .object(let obj):
            return 16 + obj.reduce(0) {
                $0 + $1.key.utf8.count + estimatedJSONBytes($1.value, depth: depth + 1)
            }
        }
    }

    private static func estimatedBytes(of conversation: OpenAIStoredConversation) -> Int {
        var total = 128
        for (k, v) in conversation.metadata {
            total += k.utf8.count + v.utf8.count + 8
        }
        for item in conversation.items {
            total += estimatedJSONBytes(item)
        }
        return total
    }

    private func trimItemsToByteBudget(_ items: inout [SendableJSON]) {
        if items.count > 10_000 {
            items.removeFirst(items.count - 10_000)
        }
        var total = items.reduce(0) { $0 + Self.estimatedJSONBytes($1) }
        while total > maxConversationBytes, items.count > 1 {
            let dropped = items.removeFirst()
            total = max(0, total - Self.estimatedJSONBytes(dropped))
        }
    }

    private func removeRAMLocked(_ id: String) {
        cache.removeValue(forKey: id)
        if let bytes = cacheBytesByID.removeValue(forKey: id) {
            cacheBytesTotal = max(0, cacheBytesTotal - bytes)
        }
        if let idx = cacheOrder.firstIndex(of: id) {
            cacheOrder.remove(at: idx)
        }
    }

    private func insertRAMLocked(_ conversation: OpenAIStoredConversation, byteSize: Int) {
        removeRAMLocked(conversation.id)
        guard byteSize <= maxRAMBytes else { return }
        while cacheBytesTotal + byteSize > maxRAMBytes, !cacheOrder.isEmpty {
            let evicted = cacheOrder.removeFirst()
            removeRAMLocked(evicted)
        }
        cache[conversation.id] = conversation
        cacheOrder.append(conversation.id)
        cacheBytesByID[conversation.id] = byteSize
        cacheBytesTotal += byteSize
    }

    func create(metadata: [String: String], items: [SendableJSON]) -> OpenAIStoredConversation? {
        let now = Date()
        let id = "conv_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        var identified = Self.assignIDs(items, conversationID: id)
        trimItemsToByteBudget(&identified)
        let conversation = OpenAIStoredConversation(
            id: id, createdAt: now, metadata: metadata, items: identified)
        let approx = Self.estimatedBytes(of: conversation)
        guard approx <= maxConversationBytes * 2 else { return nil }
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: now)
        let written = writeLocked(conversation) ?? approx
        insertRAMLocked(conversation, byteSize: max(approx, written))
        pruneLocked(now: now)
        return conversation
    }

    func retrieve(_ id: String) -> OpenAIStoredConversation? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        return entryLocked(id)
    }

    func updateMetadata(_ id: String, metadata: [String: String]) -> OpenAIStoredConversation? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        guard var conversation = entryLocked(id) else { return nil }
        conversation.metadata = metadata
        cache[id] = conversation
        writeLocked(conversation)
        return conversation
    }

    @discardableResult
    func delete(_ id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        let existed = cache[id] != nil || fileURL(id).map {
            FileManager.default.fileExists(atPath: $0.path)
        } == true
        removeRAMLocked(id)
        if let url = fileURL(id) { try? FileManager.default.removeItem(at: url) }
        return existed
    }

    func addItems(_ items: [SendableJSON], to id: String) -> [SendableJSON]? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        guard var conversation = entryLocked(id) else { return nil }
        let identified = Self.assignIDs(items, conversationID: id)
        conversation.items.append(contentsOf: identified)
        trimItemsToByteBudget(&conversation.items)
        let approx = Self.estimatedBytes(of: conversation)
        let written = writeLocked(conversation) ?? approx
        insertRAMLocked(conversation, byteSize: max(approx, written))
        return identified
    }

    func appendItems(_ items: [SendableJSON], to id: String) -> Bool {
        guard retrieve(id) != nil else { return false }
        return addItems(items, to: id) != nil
    }

    func items(for id: String) -> [SendableJSON]? {
        retrieve(id)?.items
    }

    @discardableResult
    func deleteItem(_ itemID: String, from id: String) -> OpenAIStoredConversation? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        guard var conversation = entryLocked(id) else { return nil }
        conversation.items.removeAll {
            $0.objectValue?["id"]?.stringValue == itemID
        }
        let approx = Self.estimatedBytes(of: conversation)
        let written = writeLocked(conversation) ?? approx
        insertRAMLocked(conversation, byteSize: max(approx, written))
        return conversation
    }

    func item(_ itemID: String, in id: String) -> SendableJSON? {
        guard let conversation = retrieve(id) else { return nil }
        return conversation.items.first {
            $0.objectValue?["id"]?.stringValue == itemID
        }
    }

    static func assignIDs(
        _ items: [SendableJSON], conversationID: String
    ) -> [SendableJSON] {
        items.enumerated().map { index, item in
            guard case .object(var object) = item else { return item }
            if object["id"] == nil || object["id"] == .string("") {
                let type = object["type"]?.stringValue ?? "message"
                let prefix: String
                switch type {
                case "function_call": prefix = "fc_"
                case "custom_tool_call": prefix = "ctc_"
                case "function_call_output", "custom_tool_call_output": prefix = "fco_"
                case "reasoning": prefix = "rs_"
                case "tool_search_call": prefix = "tsc_"
                case "tool_search_output": prefix = "tso_"
                default: prefix = "msg_"
                }
                object["id"] = .string(
                    prefix + String(conversationID.dropFirst(5)) + "-\(index)-\(UUID().uuidString.lowercased().prefix(8))")
            }
            return .object(object)
        }
    }

    private func entryLocked(_ id: String) -> OpenAIStoredConversation? {
        if let cached = cache[id] {
            if let idx = cacheOrder.firstIndex(of: id) {
                cacheOrder.remove(at: idx)
                cacheOrder.append(id)
            }
            return cached
        }
        guard let url = fileURL(id), let data = try? Data(contentsOf: url),
            let entry = try? decoder.decode(OpenAIStoredConversation.self, from: data)
        else { return nil }
        insertRAMLocked(entry, byteSize: max(data.count, Self.estimatedBytes(of: entry)))
        return entry
    }

    @discardableResult
    private func writeLocked(_ conversation: OpenAIStoredConversation) -> Int? {
        guard let url = fileURL(conversation.id), let data = try? encoder.encode(conversation)
        else { return nil }
        try? data.write(to: url, options: [.atomic])
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o600], ofItemAtPath: url.path)
        return data.count
    }

    private func pruneLocked(now: Date) {
        let expiry = now.addingTimeInterval(-ttl)
        let expired = cache.values.filter { $0.createdAt < expiry }.map(\.id)
        for id in expired {
            removeRAMLocked(id)
            if let url = fileURL(id) { try? FileManager.default.removeItem(at: url) }
        }
        if cache.count > limit {
            let ordered = cache.values.sorted { $0.createdAt < $1.createdAt }
            for conversation in ordered.prefix(cache.count - limit) {
                removeRAMLocked(conversation.id)
                if let url = fileURL(conversation.id) {
                    try? FileManager.default.removeItem(at: url)
                }
            }
        }
    }

    private func fileURL(_ id: String) -> URL? {
        guard let directory, !id.isEmpty,
            id.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" })
        else { return nil }
        return directory.appendingPathComponent(id + ".json")
    }
}
