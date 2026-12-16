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
    private var cache: [String: OpenAIStoredConversation] = [:]
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        self.ttl = max(1, Double(environment["TTDD_CONVERSATION_STORE_TTL_SECONDS"] ?? "") ?? 604_800)
        self.limit = max(1, Int(environment["TTDD_CONVERSATION_STORE_LIMIT"] ?? "") ?? 512)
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

    func create(metadata: [String: String], items: [SendableJSON]) -> OpenAIStoredConversation? {
        let now = Date()
        let id = "conv_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let identified = Self.assignIDs(items, conversationID: id)
        let conversation = OpenAIStoredConversation(
            id: id, createdAt: now, metadata: metadata, items: identified)
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: now)
        cache[id] = conversation
        writeLocked(conversation)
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
        cache.removeValue(forKey: id)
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
        if conversation.items.count > 10_000 {
            conversation.items.removeFirst(conversation.items.count - 10_000)
        }
        cache[id] = conversation
        writeLocked(conversation)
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
        cache[id] = conversation
        writeLocked(conversation)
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
        if let cached = cache[id] { return cached }
        guard let url = fileURL(id), let data = try? Data(contentsOf: url),
            let entry = try? decoder.decode(OpenAIStoredConversation.self, from: data)
        else { return nil }
        cache[id] = entry
        return entry
    }

    private func writeLocked(_ conversation: OpenAIStoredConversation) {
        guard let url = fileURL(conversation.id), let data = try? encoder.encode(conversation)
        else { return }
        try? data.write(to: url, options: [.atomic])
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    private func pruneLocked(now: Date) {
        let expiry = now.addingTimeInterval(-ttl)
        let expired = cache.values.filter { $0.createdAt < expiry }.map(\.id)
        for id in expired {
            cache.removeValue(forKey: id)
            if let url = fileURL(id) { try? FileManager.default.removeItem(at: url) }
        }
        if cache.count > limit {
            let ordered = cache.values.sorted { $0.createdAt < $1.createdAt }
            for conversation in ordered.prefix(cache.count - limit) {
                cache.removeValue(forKey: conversation.id)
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
