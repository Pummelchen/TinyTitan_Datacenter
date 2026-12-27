import Foundation

struct OpenAIFileRecord: Codable, Equatable, Sendable {
    let id: String
    let filename: String
    let mimeType: String
    let sizeBytes: Int
    let purpose: String
    let createdAt: Date
    let expiresAt: Date?
}

/// Local bounded storage for uploaded media/documents referenced by `file_id`.
/// The bytes live in a permission-restricted file separate from the metadata;
/// files expire at upload time plus the requested (or configured default)
/// lifetime and are also pruned by count.
final class OpenAIFileStore: @unchecked Sendable {
    private let lock = NSLock()
    private let defaultTTL: TimeInterval
    private let limit: Int
    private let maxFileBytes: Int
    private let maxMemoryCacheBytes: Int
    public let directory: URL?
    private var records: [String: OpenAIFileRecord] = [:]
    private var dataCache: [String: Data] = [:]
    private var dataCacheOrder: [String] = []
    private var dataCacheBytes = 0
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        self.defaultTTL = max(1, Double(environment["TTDD_FILE_STORE_TTL_SECONDS"] ?? "") ?? 604_800)
        self.limit = max(1, Int(environment["TTDD_FILE_STORE_LIMIT"] ?? "") ?? 512)
        self.maxFileBytes = max(
            1, Int(environment["TTDD_FILE_STORE_MAX_BYTES"] ?? "") ?? (64 * 1024 * 1024))
        self.maxMemoryCacheBytes = max(
            maxFileBytes,
            Int(environment["TTDD_FILE_STORE_MEMORY_MAX_BYTES"] ?? "") ?? (128 * 1024 * 1024))
        self.directory = (directory ?? Self.resolveDirectory(environment)).flatMap(Self.prepareDirectory)
        encoder.dateEncodingStrategy = .iso8601
        decoder.dateDecodingStrategy = .iso8601
        loadRecords()
    }

    private static var defaultDirectory: URL {
        let base = FileManager.default.urls(
            for: .applicationSupportDirectory, in: .userDomainMask
        ).first
        return (base ?? URL(fileURLWithPath: NSTemporaryDirectory()))
            .appendingPathComponent("TinyTitanDatacenter/file-store", isDirectory: true)
    }

    private static func resolveDirectory(_ environment: [String: String]) -> URL? {
        if let configured = environment["TTDD_FILE_STORE_DIR"] {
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
        return defaultDirectory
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

    @discardableResult
    func create(
        filename: String, mimeType: String, purpose: String, data: Data,
        expiresIn: TimeInterval?
    ) -> OpenAIFileRecord? {
        guard data.count <= maxFileBytes else { return nil }
        let now = Date()
        let lifetime = min(max(expiresIn ?? defaultTTL, 1), 90 * 86_400)
        let id = "file_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let record = OpenAIFileRecord(
            id: id, filename: filename, mimeType: mimeType, sizeBytes: data.count,
            purpose: purpose, createdAt: now, expiresAt: now.addingTimeInterval(lifetime))
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: now)
        if let dataURL = fileURL(id) {
            do {
                try data.write(to: dataURL, options: [.atomic])
                try? FileManager.default.setAttributes(
                    [.posixPermissions: 0o600], ofItemAtPath: dataURL.path)
                records[id] = record
                writeMetadataLocked(record)
            } catch {
                try? FileManager.default.removeItem(at: dataURL)
                return nil
            }
        } else {
            while dataCacheBytes + data.count > maxMemoryCacheBytes, !dataCacheOrder.isEmpty {
                let evicted = dataCacheOrder.removeFirst()
                removeFilesLocked(evicted)
            }
            dataCache[id] = data
            dataCacheOrder.append(id)
            dataCacheBytes += data.count
            records[id] = record
        }
        pruneLocked(now: now)
        return record
    }

    func retrieve(_ id: String) -> OpenAIFileRecord? {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        return records[id]
    }

    func data(for id: String) -> Data? {
        let url: URL?
        lock.lock()
        pruneLocked(now: Date())
        guard records[id] != nil else {
            lock.unlock()
            return nil
        }
        if let cached = dataCache[id] {
            if let idx = dataCacheOrder.firstIndex(of: id) {
                dataCacheOrder.remove(at: idx)
                dataCacheOrder.append(id)
            }
            lock.unlock()
            return cached
        }
        url = fileURL(id)
        lock.unlock()
        guard let url else { return nil }
        return try? Data(contentsOf: url)
    }

    func all() -> [OpenAIFileRecord] {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        return records.values.sorted { $0.createdAt > $1.createdAt }
    }

    @discardableResult
    func delete(_ id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        pruneLocked(now: Date())
        guard records[id] != nil else { return false }
        removeFilesLocked(id)
        return true
    }

    private func loadRecords() {
        guard let directory,
            let urls = try? FileManager.default.contentsOfDirectory(
                at: directory, includingPropertiesForKeys: nil)
        else { return }
        for url in urls where url.pathExtension == "json" {
            guard let data = try? Data(contentsOf: url),
                let record = try? decoder.decode(OpenAIFileRecord.self, from: data)
            else { continue }
            records[record.id] = record
        }
        pruneLocked(now: Date())
    }

    private func fileURL(_ id: String) -> URL? {
        guard let directory, let safe = safeID(id) else { return nil }
        return directory.appendingPathComponent(safe + ".data")
    }

    private func metadataURL(_ id: String) -> URL? {
        guard let directory, let safe = safeID(id) else { return nil }
        return directory.appendingPathComponent(safe + ".json")
    }

    private func writeMetadataLocked(_ record: OpenAIFileRecord) {
        guard let url = metadataURL(record.id), let data = try? encoder.encode(record) else {
            return
        }
        try? data.write(to: url, options: [.atomic])
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o600], ofItemAtPath: url.path)
    }

    private func pruneLocked(now: Date) {
        let expired = records.values.filter {
            guard let expiresAt = $0.expiresAt else { return false }
            return expiresAt <= now
        }.map(\.id)
        for id in expired { removeFilesLocked(id) }
        if records.count > limit {
            let ordered = records.values.sorted { $0.createdAt < $1.createdAt }
            for record in ordered.prefix(records.count - limit) {
                removeFilesLocked(record.id)
            }
        }
    }

    private func removeFilesLocked(_ id: String) {
        records.removeValue(forKey: id)
        if let removed = dataCache.removeValue(forKey: id) {
            dataCacheBytes = max(0, dataCacheBytes - removed.count)
        }
        if let idx = dataCacheOrder.firstIndex(of: id) {
            dataCacheOrder.remove(at: idx)
        }
        if let url = fileURL(id) { try? FileManager.default.removeItem(at: url) }
        if let url = metadataURL(id) { try? FileManager.default.removeItem(at: url) }
    }

    private func safeID(_ id: String) -> String? {
        guard !id.isEmpty,
            id.allSatisfy({ $0.isLetter || $0.isNumber || $0 == "_" || $0 == "-" })
        else { return nil }
        return id
    }
}
