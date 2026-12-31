import Foundation
import Runtime

/// One persisted chat message. `OpenAIChatMessage`'s public Codable form is
/// shaped for API input, so the response store uses this explicit form to keep
/// reasoning, tool calls and media attachments across a restart.
struct OpenAIStoredMessage: Codable, Equatable, Sendable {
    let role: String
    let content: String
    let attachments: [OpenAIStoredAttachment]
    let reasoningContent: String?
    let toolCalls: [SendableJSON]?
    let toolCallID: String?
    let name: String?
    let functionCall: SendableJSON?

    init(_ message: OpenAIChatMessage) {
        role = message.role
        content = message.content
        attachments = message.attachments.map(OpenAIStoredAttachment.init)
        reasoningContent = message.reasoningContent
        toolCalls = message.toolCalls
        toolCallID = message.toolCallID
        name = message.name
        functionCall = message.functionCall
    }

    var chatMessage: OpenAIChatMessage {
        OpenAIChatMessage(
            role: role, content: content, attachments: attachments.compactMap(\.media),
            reasoningContent: reasoningContent, toolCalls: toolCalls,
            toolCallID: toolCallID, name: name, functionCall: functionCall)
    }
}

struct OpenAIStoredAttachment: Codable, Equatable, Sendable {
    let kind: String
    let data: Data

    init(_ attachment: OpenAIMediaAttachment) {
        switch attachment {
        case .image(let data):
            kind = "image"
            self.data = data
        case .video(let data):
            kind = "video"
            self.data = data
        case .pdf(let data):
            kind = "pdf"
            self.data = data
        }
    }

    var media: OpenAIMediaAttachment? {
        switch kind {
        case "image": .image(data)
        case "video": .video(data)
        case "pdf": .pdf(data)
        default: nil
        }
    }
}

struct OpenAIStoredResponse: Codable, Equatable, Sendable {
    let previousID: String?
    let inputMessages: [OpenAIStoredMessage]
    let outputMessages: [OpenAIStoredMessage]
    let createdAt: Date
    /// The final wire response object, retained for GET /responses/{id}.
    let rawResponse: SendableJSON?
    /// The request's own input items, retained for input_items listing. The
    /// previous-response chain is added at read time so it is never duplicated
    /// in the stored entry.
    let inputItems: [SendableJSON]?

    init(
        previousID: String?, inputMessages: [OpenAIChatMessage],
        outputMessages: [OpenAIChatMessage], createdAt: Date,
        rawResponse: SendableJSON? = nil, inputItems: [SendableJSON]? = nil
    ) {
        self.previousID = previousID
        self.inputMessages = inputMessages.map(OpenAIStoredMessage.init)
        self.outputMessages = outputMessages.map(OpenAIStoredMessage.init)
        self.createdAt = createdAt
        self.rawResponse = rawResponse
        self.inputItems = inputItems
    }

    var inputChatMessages: [OpenAIChatMessage] {
        inputMessages.map(\.chatMessage)
    }

    var outputChatMessages: [OpenAIChatMessage] {
        outputMessages.map(\.chatMessage)
    }
}

private struct OpenAIStoredIndexEntry: Codable, Equatable, Sendable {
    let id: String
    let previousID: String?
    let createdAt: Date
}

/// Bounded response state for OpenAI Responses `previous_response_id`.
///
/// Each response stores only its own input/output and a link to the prior
/// response, so a long chain does not duplicate the conversation at every
/// turn. By default the store writes one permission-restricted JSON file per
/// response plus a metadata index under Application Support; set
/// `TTDD_RESPONSE_STORE_DIR` to relocate it, or to `memory`/`off` to disable
/// disk persistence. An unwritable location falls back to memory.
final class OpenAIResponseStore: @unchecked Sendable {
    private let lock = NSLock()
    private let directory: URL?
    private let limit: Int
    private let ttl: TimeInterval
    private let maxRAMCacheBytes: Int
    private let maxDiskStoreBytes: Int
    private var cache: [String: OpenAIStoredResponse] = [:]
    private var cacheOrder: [String] = []
    private var cacheByteSizes: [String: Int] = [:]
    private var cacheBytesTotal = 0
    private var index: [String: OpenAIStoredIndexEntry] = [:]
    private var diskByteSizes: [String: Int] = [:]
    private var diskBytesTotal = 0

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        let configuredLimit = Int(environment["TTDD_RESPONSE_STORE_LIMIT"] ?? "") ?? 512
        self.limit = max(1, configuredLimit)
        let configuredTTL = Double(environment["TTDD_RESPONSE_STORE_TTL_SECONDS"] ?? "") ?? 86_400
        self.ttl = max(1, configuredTTL)
        self.maxRAMCacheBytes = max(
            1024 * 1024,
            Int(environment["TTDD_RESPONSE_STORE_RAM_MAX_BYTES"] ?? "") ?? (64 * 1024 * 1024))
        self.maxDiskStoreBytes = max(
            maxRAMCacheBytes,
            Int(environment["TTDD_RESPONSE_STORE_DISK_MAX_BYTES"] ?? "") ?? (512 * 1024 * 1024))

        let requested = directory ?? Self.configuredDirectory(environment: environment)
        if let requested, Self.prepareDirectory(requested) {
            self.directory = requested
        } else {
            self.directory = nil
        }
        lock.lock()
        loadIndexLocked()
        lock.unlock()
    }

    private static func estimatedBytes(of entry: OpenAIStoredResponse) -> Int {
        var total = 256
        for msg in entry.inputMessages + entry.outputMessages {
            total += msg.content.utf8.count + (msg.reasoningContent?.utf8.count ?? 0) + 64
            for att in msg.attachments {
                total += att.data.count + 32
            }
        }
        return total
    }

    private func insertRAMCacheLocked(_ entry: OpenAIStoredResponse, id: String, byteSize: Int) {
        removeRAMCacheLocked(id)
        guard byteSize <= maxRAMCacheBytes else { return }
        while cacheBytesTotal + byteSize > maxRAMCacheBytes, !cacheOrder.isEmpty {
            let evicted = cacheOrder.removeFirst()
            if directory != nil {
                removeRAMCacheLocked(evicted)
            } else {
                removeLocked(ids: [evicted])
            }
        }
        cache[id] = entry
        cacheOrder.append(id)
        cacheByteSizes[id] = byteSize
        cacheBytesTotal += byteSize
    }

    private func touchRAMCacheLocked(_ id: String) {
        if let idx = cacheOrder.firstIndex(of: id) {
            cacheOrder.remove(at: idx)
            cacheOrder.append(id)
        }
    }

    private func removeRAMCacheLocked(_ id: String) {
        cache.removeValue(forKey: id)
        if let bytes = cacheByteSizes.removeValue(forKey: id) {
            cacheBytesTotal = max(0, cacheBytesTotal - bytes)
        }
        if let idx = cacheOrder.firstIndex(of: id) {
            cacheOrder.remove(at: idx)
        }
    }

    func store(
        id: String, previousID: String?, inputMessages: [OpenAIChatMessage],
        outputMessages: [OpenAIChatMessage],
        rawResponse: SendableJSON? = nil, inputItems: [SendableJSON]? = nil
    ) {
        let entry = OpenAIStoredResponse(
            previousID: previousID, inputMessages: inputMessages,
            outputMessages: outputMessages, createdAt: Date(),
            rawResponse: rawResponse, inputItems: inputItems)
        let approxBytes = Self.estimatedBytes(of: entry)
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: entry.createdAt)
        index[id] = OpenAIStoredIndexEntry(
            id: id, previousID: previousID, createdAt: entry.createdAt)
        var serializedBytes = approxBytes
        if directory != nil {
            if let written = writeEntryLocked(entry, id: id), written <= maxDiskStoreBytes {
                serializedBytes = max(approxBytes, written)
                if let oldDisk = diskByteSizes[id] {
                    diskBytesTotal = max(0, diskBytesTotal - oldDisk)
                }
                diskByteSizes[id] = written
                diskBytesTotal += written
            }
        }
        insertRAMCacheLocked(entry, id: id, byteSize: serializedBytes)
        pruneLocked(now: entry.createdAt)
        saveIndexLocked()
    }

    func retrieve(_ id: String) -> OpenAIStoredResponse? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        return entryLocked(id)
    }

    @discardableResult
    func remove(_ id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        let existed = index[id] != nil || cache[id] != nil || fileURL(for: id).map {
            FileManager.default.fileExists(atPath: $0.path)
        } == true
        removeLocked(ids: [id])
        saveIndexLocked()
        return existed
    }

    /// Returns the full input-item sequence for a response: each response's
    /// own request items plus the prior response output items in the chain.
    func inputItems(for id: String) -> [SendableJSON]? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        var chain: [OpenAIStoredResponse] = []
        var cursor: String? = id
        var visited: Set<String> = []
        while let current = cursor {
            guard visited.insert(current).inserted, let entry = entryLocked(current) else {
                return nil
            }
            chain.append(entry)
            cursor = entry.previousID
        }
        var items: [SendableJSON] = []
        for entry in chain.reversed() {
            if let input = entry.inputItems { items.append(contentsOf: input) }
            if let output = entry.rawResponse?.objectValue?["output"] {
                if case .array(let values) = output { items.append(contentsOf: values) }
            }
        }
        return items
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
            guard visited.insert(current).inserted, let entry = entryLocked(current) else {
                return nil
            }
            chain.append(entry)
            cursor = entry.previousID
        }
        var messages: [OpenAIChatMessage] = []
        for entry in chain.reversed() {
            messages.append(contentsOf: entry.inputChatMessages)
            messages.append(contentsOf: entry.outputChatMessages)
        }
        return messages
    }

    private static func configuredDirectory(
        environment: [String: String]
    ) -> URL? {
        if let configured = environment["TTDD_RESPONSE_STORE_DIR"] {
            let normalized = configured.trimmingCharacters(in: .whitespacesAndNewlines)
            if normalized.lowercased() == "memory" || normalized.lowercased() == "off" {
                return nil
            }
            if !normalized.isEmpty {
                return URL(
                    fileURLWithPath: (normalized as NSString).expandingTildeInPath,
                    isDirectory: true)
            }
        }
        let fileManager = FileManager.default
        guard let base = fileManager.urls(for: .applicationSupportDirectory, in: .userDomainMask).first
        else { return nil }
        return base.appendingPathComponent("TinyTitanDatacenter/response-store", isDirectory: true)
    }

    private static func prepareDirectory(_ url: URL) -> Bool {
        let fileManager = FileManager.default
        do {
            try fileManager.createDirectory(
                at: url, withIntermediateDirectories: true,
                attributes: [.posixPermissions: 0o700])
            try? fileManager.setAttributes([.posixPermissions: 0o700], ofItemAtPath: url.path)
            return true
        } catch {
            return false
        }
    }

    private func fileURL(for id: String) -> URL? {
        guard let directory, Self.isSafeID(id) else { return nil }
        return directory.appendingPathComponent(id + ".json", isDirectory: false)
    }

    private static func isSafeID(_ id: String) -> Bool {
        guard !id.isEmpty, id.count <= 200 else { return false }
        return id.unicodeScalars.allSatisfy { scalar in
            scalar.isASCII
                && (CharacterSet.alphanumerics.contains(scalar) || scalar == "_" || scalar == "-")
        }
    }

    private func entryLocked(_ id: String) -> OpenAIStoredResponse? {
        if let cached = cache[id] {
            touchRAMCacheLocked(id)
            return cached
        }
        guard let url = fileURL(for: id) else { return nil }
        guard let data = try? Data(contentsOf: url), data.count <= maxDiskStoreBytes else { return nil }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let entry = try? decoder.decode(OpenAIStoredResponse.self, from: data) else {
            return nil
        }
        insertRAMCacheLocked(entry, id: id, byteSize: max(data.count, Self.estimatedBytes(of: entry)))
        return entry
    }

    @discardableResult
    private func writeEntryLocked(_ entry: OpenAIStoredResponse, id: String) -> Int? {
        guard let url = fileURL(for: id) else { return nil }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        guard let data = try? encoder.encode(entry), data.count <= maxDiskStoreBytes else {
            return nil
        }
        do {
            try data.write(to: url, options: .atomic)
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o600], ofItemAtPath: url.path)
            return data.count
        } catch {
            // The in-memory entry still serves this process; persistence is best effort.
            return nil
        }
    }

    private func loadIndexLocked() {
        guard let directory else { return }
        let url = directory.appendingPathComponent("index.json", isDirectory: false)
        guard let data = try? Data(contentsOf: url) else { return }
        let decoder = JSONDecoder()
        decoder.dateDecodingStrategy = .iso8601
        guard let entries = try? decoder.decode([OpenAIStoredIndexEntry].self, from: data) else {
            return
        }
        var loaded: [String: OpenAIStoredIndexEntry] = [:]
        var sizes: [String: Int] = [:]
        var total = 0
        for entry in entries {
            loaded[entry.id] = entry
            if let file = fileURL(for: entry.id),
                let attrs = try? FileManager.default.attributesOfItem(atPath: file.path),
                let size = (attrs[.size] as? NSNumber)?.intValue, size > 0
            {
                sizes[entry.id] = size
                total += size
            }
        }
        index = loaded
        diskByteSizes = sizes
        diskBytesTotal = total
    }

    private func saveIndexLocked() {
        guard let directory else { return }
        let encoder = JSONEncoder()
        encoder.dateEncodingStrategy = .iso8601
        encoder.outputFormatting = [.sortedKeys]
        var entries = index.values.sorted { $0.createdAt < $1.createdAt }
        entries.removeAll { entry in
            guard cache[entry.id] == nil, let url = fileURL(for: entry.id) else { return false }
            if !FileManager.default.fileExists(atPath: url.path) {
                index.removeValue(forKey: entry.id)
                return true
            }
            return false
        }
        guard let data = try? encoder.encode(entries) else { return }
        let url = directory.appendingPathComponent("index.json", isDirectory: false)
        do {
            try data.write(to: url, options: .atomic)
            try? FileManager.default.setAttributes(
                [.posixPermissions: 0o600], ofItemAtPath: url.path)
        } catch {
            // Best effort; the message files remain readable by id through the cache.
        }
    }

    private func pruneLocked(now: Date) {
        let cutoff = now.addingTimeInterval(-ttl)
        let expired = index.filter { $0.value.createdAt < cutoff }
        removeLocked(ids: Set(expired.keys))
        if index.count > limit {
            let ordered = index.values.sorted {
                if $0.createdAt != $1.createdAt { return $0.createdAt < $1.createdAt }
                return $0.id < $1.id
            }
            let excess = ordered.prefix(index.count - limit).map(\.id)
            removeLocked(ids: Set(excess))
        }
        if directory != nil, diskBytesTotal > maxDiskStoreBytes {
            let ordered = index.values.sorted {
                if $0.createdAt != $1.createdAt { return $0.createdAt < $1.createdAt }
                return $0.id < $1.id
            }
            for item in ordered where diskBytesTotal > maxDiskStoreBytes {
                removeLocked(ids: [item.id])
            }
        }
    }

    private func removeLocked(ids: Set<String>) {
        for id in ids {
            removeRAMCacheLocked(id)
            index.removeValue(forKey: id)
            if let diskBytes = diskByteSizes.removeValue(forKey: id) {
                diskBytesTotal = max(0, diskBytesTotal - diskBytes)
            }
            if let url = fileURL(for: id) {
                try? FileManager.default.removeItem(at: url)
            }
        }
    }
}
