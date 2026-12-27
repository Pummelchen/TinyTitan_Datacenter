import Foundation
import Runtime

struct OpenAIChatStoreMessage: Codable, Equatable, Sendable {
    let id: String
    let role: String
    let content: String
    let name: String?
    let toolCalls: [SendableJSON]?

    var object: [String: Any] {
        var value: [String: Any] = [
            "id": id, "role": role, "content": content
        ]
        value["name"] = name ?? NSNull()
        value["content_parts"] = NSNull()
        if let toolCalls, !toolCalls.isEmpty {
            value["tool_calls"] = toolCalls.map(\.anyValue)
        }
        return value
    }
}

private struct OpenAIChatStoredCompletion: Codable {
    let id: String
    let createdAt: Date
    let messages: [OpenAIChatStoreMessage]
}

/// Bounded persistence for OpenAI stored Chat Completions. Entries are written
/// one file per completion under Application Support and expire after
/// `TTDD_CHAT_STORE_TTL_SECONDS` (default seven days).
final class OpenAIChatStore: @unchecked Sendable {
    private let lock = NSLock()
    private let directory: URL?
    private let ttl: TimeInterval
    private let limit: Int
    private let maxRAMBytes: Int
    private var cache: [String: OpenAIChatStoredCompletion] = [:]
    private var cacheOrder: [String] = []
    private var cacheBytesByID: [String: Int] = [:]
    private var cacheBytesTotal = 0
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        self.ttl = max(1, Double(environment["TTDD_CHAT_STORE_TTL_SECONDS"] ?? "") ?? 604_800)
        self.limit = max(1, Int(environment["TTDD_CHAT_STORE_LIMIT"] ?? "") ?? 512)
        self.maxRAMBytes = max(
            1024 * 1024,
            Int(environment["TTDD_CHAT_STORE_RAM_MAX_BYTES"] ?? "") ?? (32 * 1024 * 1024))
        let requested: URL?
        if let directory {
            requested = directory
        } else if let configured = environment["TTDD_CHAT_STORE_DIR"] {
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
            .appendingPathComponent("TinyTitanDatacenter/chat-store", isDirectory: true)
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

    private static func estimatedBytes(of entry: OpenAIChatStoredCompletion) -> Int {
        var total = 128
        for msg in entry.messages {
            total += msg.content.utf8.count + (msg.name?.utf8.count ?? 0) + 64
        }
        return total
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

    private func insertRAMLocked(_ entry: OpenAIChatStoredCompletion, byteSize: Int) {
        removeRAMLocked(entry.id)
        guard byteSize <= maxRAMBytes else { return }
        while cacheBytesTotal + byteSize > maxRAMBytes, !cacheOrder.isEmpty {
            let evicted = cacheOrder.removeFirst()
            if directory != nil {
                removeRAMLocked(evicted)
            } else {
                removeRAMLocked(evicted)
            }
        }
        cache[entry.id] = entry
        cacheOrder.append(entry.id)
        cacheBytesByID[entry.id] = byteSize
        cacheBytesTotal += byteSize
    }

    func store(id: String, messages: [OpenAIChatStoreMessage]) {
        let entry = OpenAIChatStoredCompletion(
            id: id, createdAt: Date(), messages: messages)
        let bytes = Self.estimatedBytes(of: entry)
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: entry.createdAt)
        let writtenBytes = writeLocked(entry) ?? bytes
        insertRAMLocked(entry, byteSize: max(bytes, writtenBytes))
        pruneLocked(now: entry.createdAt)
    }

    func messages(for id: String) -> [OpenAIChatStoreMessage]? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        return entryLocked(id)?.messages
    }

    private func entryLocked(_ id: String) -> OpenAIChatStoredCompletion? {
        if let cached = cache[id] {
            if let idx = cacheOrder.firstIndex(of: id) {
                cacheOrder.remove(at: idx)
                cacheOrder.append(id)
            }
            return cached
        }
        guard let url = fileURL(id), let data = try? Data(contentsOf: url),
            let entry = try? decoder.decode(OpenAIChatStoredCompletion.self, from: data)
        else { return nil }
        insertRAMLocked(entry, byteSize: max(data.count, Self.estimatedBytes(of: entry)))
        return entry
    }

    @discardableResult
    private func writeLocked(_ entry: OpenAIChatStoredCompletion) -> Int? {
        guard let url = fileURL(entry.id), let data = try? encoder.encode(entry) else {
            return nil
        }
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
            for entry in ordered.prefix(cache.count - limit) {
                removeRAMLocked(entry.id)
                if let url = fileURL(entry.id) {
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
