import Foundation
import Runtime

struct OpenAIVectorStoreRecord: Codable, Sendable {
    let id: String
    var name: String
    let createdAt: Date
    var lastActiveAt: Date
    var metadata: [String: String]
    var expiresAt: Date?
}

struct OpenAIVectorStoreFileRecord: Codable, Sendable {
    let id: String
    let fileID: String
    let vectorStoreID: String
    let createdAt: Date
    var status: String
    var usageBytes: Int
    var attributes: [String: SendableJSON]
}

struct OpenAIVectorChunk: Codable, Sendable {
    let id: String
    let fileID: String
    let vectorStoreID: String
    let text: String
    let embedding: [Float]
}

struct OpenAIVectorStoreBatchRecord: Codable, Sendable {
    let id: String
    let vectorStoreID: String
    let createdAt: Date
    var status: String
    var fileCounts: [String: Int]
}

/// Local bounded vector-store metadata and chunk embeddings. File bytes remain
/// in OpenAIFileStore; only text chunks and their embeddings live here.
final class OpenAIVectorStoreStore: @unchecked Sendable {
    private let lock = NSLock()
    private let directory: URL?
    private var stores: [String: OpenAIVectorStoreRecord] = [:]
    private var files: [String: OpenAIVectorStoreFileRecord] = [:]
    private var chunks: [OpenAIVectorChunk] = []
    private var batches: [String: OpenAIVectorStoreBatchRecord] = [:]
    private let encoder = JSONEncoder()
    private let decoder = JSONDecoder()
    private let limit = 256
    private let maxChunks = 100_000

    private struct Persisted: Codable {
        var stores: [OpenAIVectorStoreRecord]
        var files: [OpenAIVectorStoreFileRecord]
        var chunks: [OpenAIVectorChunk]
        var batches: [OpenAIVectorStoreBatchRecord]? = nil
    }

    init(directory: URL? = nil) {
        let environment = ProcessInfo.processInfo.environment
        self.directory = (directory ?? Self.resolveDirectory(environment)).flatMap(
            Self.prepareDirectory)
        encoder.dateEncodingStrategy = .iso8601
        decoder.dateDecodingStrategy = .iso8601
        load()
    }

    private static var defaultDirectory: URL {
        let base = FileManager.default.urls(
            for: .applicationSupportDirectory, in: .userDomainMask
        ).first
        return (base ?? URL(fileURLWithPath: NSTemporaryDirectory()))
            .appendingPathComponent("TinyTitanDatacenter/vector-stores", isDirectory: true)
    }

    private static func resolveDirectory(_ environment: [String: String]) -> URL? {
        if let configured = environment["TTDD_VECTOR_STORE_DIR"] {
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
            return url
        } catch {
            return nil
        }
    }

    func createStore(name: String, metadata: [String: String]) -> OpenAIVectorStoreRecord {
        lock.lock()
        defer { lock.unlock() }
        let now = Date()
        let record = OpenAIVectorStoreRecord(
            id: "vs_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: ""),
            name: name, createdAt: now, lastActiveAt: now, metadata: metadata,
            expiresAt: nil)
        stores[record.id] = record
        if stores.count > limit {
            let oldest = stores.values.sorted { $0.createdAt < $1.createdAt }
            for item in oldest.prefix(stores.count - limit) {
                removeStoreLocked(item.id)
            }
        }
        save()
        return record
    }

    func allStores() -> [OpenAIVectorStoreRecord] {
        lock.lock()
        defer { lock.unlock() }
        return stores.values.sorted { $0.createdAt > $1.createdAt }
    }

    func retrieveStore(_ id: String) -> OpenAIVectorStoreRecord? {
        lock.lock()
        defer { lock.unlock() }
        return stores[id]
    }

    func updateStore(
        _ id: String, name: String?, metadata: [String: String]?
    ) -> OpenAIVectorStoreRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard var record = stores[id] else { return nil }
        if let name { record.name = name }
        if let metadata { record.metadata = metadata }
        record.lastActiveAt = Date()
        stores[id] = record
        save()
        return record
    }

    func deleteStore(_ id: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard stores.removeValue(forKey: id) != nil else { return false }
        for file in files.values where file.vectorStoreID == id {
            files.removeValue(forKey: file.id)
        }
        for batch in batches.values where batch.vectorStoreID == id {
            batches.removeValue(forKey: batch.id)
        }
        chunks.removeAll { $0.vectorStoreID == id }
        save()
        return true
    }

    func listFiles(for storeID: String) -> [OpenAIVectorStoreFileRecord] {
        lock.lock()
        defer { lock.unlock() }
        return files.values.filter { $0.vectorStoreID == storeID }
            .sorted { $0.createdAt > $1.createdAt }
    }

    func retrieveFile(
        fileID: String, in storeID: String
    ) -> OpenAIVectorStoreFileRecord? {
        lock.lock()
        defer { lock.unlock() }
        return files.values.first {
            $0.vectorStoreID == storeID && $0.fileID == fileID
        }
    }

    func retrieveFile(_ id: String, in storeID: String) -> OpenAIVectorStoreFileRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard let file = files[id], file.vectorStoreID == storeID else { return nil }
        return file
    }

    func fileCounts(for storeID: String) -> [String: Int] {
        lock.lock()
        defer { lock.unlock() }
        let values = files.values.filter { $0.vectorStoreID == storeID }
        return [
            "in_progress": values.filter { $0.status == "in_progress" }.count,
            "completed": values.filter { $0.status == "completed" }.count,
            "failed": values.filter { $0.status == "failed" }.count,
            "cancelled": values.filter { $0.status == "cancelled" }.count,
            "total": values.count
        ]
    }

    func usageBytes(for storeID: String) -> Int {
        lock.lock()
        defer { lock.unlock() }
        return files.values.filter { $0.vectorStoreID == storeID }
            .reduce(0) { $0 + $1.usageBytes }
    }

    func addFile(
        storeID: String, fileID: String, usageBytes: Int,
        attributes: [String: SendableJSON] = [:],
        chunks newChunks: [(text: String, embedding: [Float])]
    ) -> OpenAIVectorStoreFileRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard stores[storeID] != nil else { return nil }
        guard !files.values.contains(where: {
            $0.vectorStoreID == storeID && $0.fileID == fileID
        }) else { return nil }
        guard chunks.count + newChunks.count <= maxChunks else { return nil }
        let id = "vsfile_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let record = OpenAIVectorStoreFileRecord(
            id: id, fileID: fileID, vectorStoreID: storeID, createdAt: Date(),
            status: "completed", usageBytes: usageBytes, attributes: attributes)
        files[id] = record
        for chunk in newChunks {
            chunks.append(
                OpenAIVectorChunk(
                    id: "vschunk_" + UUID().uuidString.lowercased().replacingOccurrences(
                        of: "-", with: ""),
                    fileID: fileID, vectorStoreID: storeID,
                    text: chunk.text, embedding: chunk.embedding))
        }
        if var store = stores[storeID] {
            store.lastActiveAt = Date()
            stores[storeID] = store
        }
        save()
        return record
    }

    func deleteFile(_ id: String, in storeID: String) -> Bool {
        lock.lock()
        defer { lock.unlock() }
        guard let file = files[id], file.vectorStoreID == storeID else { return false }
        files.removeValue(forKey: id)
        chunks.removeAll { $0.vectorStoreID == storeID && $0.fileID == file.fileID }
        save()
        return true
    }

    func createBatch(
        vectorStoreID: String, fileCounts: [String: Int]
    ) -> OpenAIVectorStoreBatchRecord {
        lock.lock()
        defer { lock.unlock() }
        let record = OpenAIVectorStoreBatchRecord(
            id: "vsfb_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: ""),
            vectorStoreID: vectorStoreID, createdAt: Date(),
            status: "completed", fileCounts: fileCounts)
        batches[record.id] = record
        save()
        return record
    }

    func retrieveBatch(
        _ id: String, in storeID: String
    ) -> OpenAIVectorStoreBatchRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard let batch = batches[id], batch.vectorStoreID == storeID else { return nil }
        return batch
    }

    func allBatches(for storeID: String) -> [OpenAIVectorStoreBatchRecord] {
        lock.lock()
        defer { lock.unlock() }
        return batches.values.filter { $0.vectorStoreID == storeID }
            .sorted { $0.createdAt > $1.createdAt }
    }

    func cancelBatch(_ id: String, in storeID: String) -> OpenAIVectorStoreBatchRecord? {
        lock.lock()
        defer { lock.unlock() }
        guard var batch = batches[id], batch.vectorStoreID == storeID else { return nil }
        batch.status = "cancelled"
        batches[id] = batch
        save()
        return batch
    }

    func chunks(for storeID: String) -> [OpenAIVectorChunk] {
        lock.lock()
        defer { lock.unlock() }
        return chunks.filter { $0.vectorStoreID == storeID }
    }

    private func removeStoreLocked(_ id: String) {
        stores.removeValue(forKey: id)
        for file in files.values where file.vectorStoreID == id {
            files.removeValue(forKey: file.id)
        }
        chunks.removeAll { $0.vectorStoreID == id }
    }

    private func load() {
        guard let directory else { return }
        let url = directory.appendingPathComponent("state.json")
        guard let data = try? Data(contentsOf: url),
            let persisted = try? decoder.decode(Persisted.self, from: data)
        else { return }
        stores = Dictionary(uniqueKeysWithValues: persisted.stores.map { ($0.id, $0) })
        files = Dictionary(uniqueKeysWithValues: persisted.files.map { ($0.id, $0) })
        chunks = persisted.chunks
        batches = Dictionary(
            uniqueKeysWithValues: (persisted.batches ?? []).map { ($0.id, $0) })
    }

    private func save() {
        guard let directory else { return }
        let persisted = Persisted(
            stores: Array(stores.values), files: Array(files.values), chunks: chunks,
            batches: Array(batches.values))
        guard let data = try? encoder.encode(persisted) else { return }
        let url = directory.appendingPathComponent("state.json")
        try? data.write(to: url, options: [.atomic])
        try? FileManager.default.setAttributes(
            [.posixPermissions: 0o600], ofItemAtPath: url.path)
    }
}
