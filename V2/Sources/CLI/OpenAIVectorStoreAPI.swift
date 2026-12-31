import Foundation
import Runtime

enum OpenAIVectorStoreSearchError: Error {
    case notFound(String)
    case gatewayUnavailable
    case embeddingFailed(String)
}

extension OpenAIClusterRouter {
    func fileSearchChunks(
        vectorStoreIDs: [String], query: String, maxResults: Int,
        filters: SendableJSON? = nil, scoreThreshold: Double? = nil
    ) throws -> [[String: Any]] {
        for id in vectorStoreIDs where vectorStoreStore.retrieveStore(id) == nil {
            throw OpenAIVectorStoreSearchError.notFound(id)
        }
        guard let gateway = qwenCloudGateway else {
            throw OpenAIVectorStoreSearchError.gatewayUnavailable
        }
        let vectors: [[Float]]
        do {
            vectors = try gateway.embed(inputs: [query])
        } catch {
            throw OpenAIVectorStoreSearchError.embeddingFailed("\(error)")
        }
        guard let queryVector = vectors.first, !queryVector.isEmpty else {
            throw OpenAIVectorStoreSearchError.embeddingFailed("empty embedding")
        }
        var found: [(chunk: OpenAIVectorChunk, score: Double)] = []
        for id in vectorStoreIDs {
            for chunk in vectorStoreStore.chunks(for: id) {
                guard let score = cosine(queryVector, chunk.embedding) else { continue }
                if let scoreThreshold, score < scoreThreshold { continue }
                let fileRecord = vectorStoreStore.retrieveFile(
                    fileID: chunk.fileID, in: id)
                guard vectorStoreMatches(
                    filters, attributes: fileRecord?.attributes ?? [:])
                else { continue }
                found.append((chunk, score))
            }
        }
        found.sort { $0.score > $1.score }
        let limit = max(1, min(maxResults, 50))
        return found.prefix(limit).map { entry in
            let file = fileStore.retrieve(entry.chunk.fileID)
            let record = vectorStoreStore.retrieveFile(
                fileID: entry.chunk.fileID, in: entry.chunk.vectorStoreID)
            return [
                "file_id": entry.chunk.fileID,
                "filename": file?.filename ?? "",
                "score": entry.score,
                "text": entry.chunk.text,
                "attributes": (record?.attributes ?? [:]).mapValues(\.anyValue)
            ]
        }
    }

    func handleVectorStores(
        method: String, path: String, query: String, body: Data
    ) -> OpenAIHTTPResponse {
        let components = path.split(separator: "/").map(String.init)
        guard components.count >= 2, components[0] == "v1",
            components[1] == "vector_stores"
        else {
            return vectorStoreError("unknown vector store route", status: 404, code: "not_found")
        }
        let verb = method.uppercased()
        switch (verb, components.count) {
        case ("GET", 2):
            return listVectorStores(query: query)
        case ("POST", 2):
            return createVectorStore(body: body)
        case ("GET", 3):
            return retrieveVectorStore(components[2])
        case ("POST", 3):
            return updateVectorStore(components[2], body: body)
        case ("DELETE", 3):
            return deleteVectorStore(components[2])
        case ("GET", 4) where components[3] == "files":
            return listVectorStoreFiles(components[2], query: query)
        case ("POST", 4) where components[3] == "files":
            return addVectorStoreFile(components[2], body: body)
        case ("POST", 4) where components[3] == "search":
            return searchVectorStore(components[2], body: body)
        case ("GET", 4) where components[3] == "file_batches":
            return listVectorStoreBatches(components[2])
        case ("POST", 4) where components[3] == "file_batches":
            return createVectorStoreBatch(components[2], body: body)
        case ("GET", 5) where components[3] == "file_batches":
            return retrieveVectorStoreBatch(components[2], components[4])
        case ("POST", 6) where components[3] == "file_batches"
            && components[5] == "cancel":
            return cancelVectorStoreBatch(components[2], components[4])
        case ("GET", 5) where components[3] == "files":
            return retrieveVectorStoreFile(components[2], components[4])
        case ("DELETE", 5) where components[3] == "files":
            return deleteVectorStoreFile(components[2], components[4])
        case ("GET", 6) where components[3] == "files" && components[5] == "content":
            return vectorStoreFileContent(components[2], components[4])
        default:
            if let allowed = knownMethods(components), !allowed.contains(verb) {
                return vectorStoreError(
                    "\(verb) is not supported for /\(components.joined(separator: "/")); supported methods: \(allowed.joined(separator: ", "))",
                    status: 405, code: "method_not_supported")
            }
            return vectorStoreError(
                "unknown vector store route", status: 404, code: "endpoint_not_found")
        }
    }

    private func knownMethods(_ components: [String]) -> [String]? {
        guard components.count >= 3, components[0] == "v1",
            components[1] == "vector_stores"
        else {
            if components.count == 2 { return ["GET", "POST"] }
            return nil
        }
        switch components.count {
        case 3:
            return ["GET", "POST", "DELETE"]
        case 4:
            switch components[3] {
            case "files", "file_batches": return ["GET", "POST"]
            case "search": return ["POST"]
            default: return nil
            }
        case 5:
            switch components[3] {
            case "files": return ["GET", "DELETE"]
            case "file_batches": return ["GET"]
            default: return nil
            }
        case 6:
            if components[3] == "file_batches", components[5] == "cancel" {
                return ["POST"]
            }
            if components[3] == "files", components[5] == "content" {
                return ["GET"]
            }
            return nil
        default:
            return nil
        }
    }

    private func listVectorStores(query: String) -> OpenAIHTTPResponse {
        let filters = Self.queryDictionary(query)
        let limit = max(1, min(Int(filters["limit"] ?? "") ?? 20, 100))
        let ascending = filters["order"]?.lowercased() == "asc"
        let all = vectorStoreStore.allStores().sorted {
            ascending ? $0.createdAt < $1.createdAt : $0.createdAt > $1.createdAt
        }
        let page = Array(all.prefix(limit))
        return vectorStoreJSON([
            "object": "list",
            "data": page.map { vectorStoreObject($0) },
            "first_id": page.first?.id ?? NSNull(),
            "last_id": page.last?.id ?? NSNull(),
            "has_more": all.count > page.count
        ])
    }

    private func createVectorStore(body: Data) -> OpenAIHTTPResponse {
        guard let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        else {
            return vectorStoreError("invalid vector store request JSON")
        }
        let name = object["name"] as? String ?? "vector_store"
        let metadata = stringDictionary(object["metadata"])
        let record = vectorStoreStore.createStore(name: name, metadata: metadata)
        if let fileIDs = object["file_ids"] as? [String] {
            for fileID in fileIDs {
                let result = addVectorStoreFile(record.id, fileID: fileID)
                guard result.statusCode == 200 else {
                    _ = vectorStoreStore.deleteStore(record.id)
                    return result
                }
            }
        }
        return vectorStoreJSON(vectorStoreObject(record))
    }

    private func retrieveVectorStore(_ id: String) -> OpenAIHTTPResponse {
        guard let record = vectorStoreStore.retrieveStore(id) else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(vectorStoreObject(record))
    }

    private func updateVectorStore(_ id: String, body: Data) -> OpenAIHTTPResponse {
        guard let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any]
        else {
            return vectorStoreError("invalid vector store request JSON")
        }
        let metadata = object["metadata"].flatMap { stringDictionary($0) }
        guard let record = vectorStoreStore.updateStore(
            id, name: object["name"] as? String, metadata: metadata)
        else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(vectorStoreObject(record))
    }

    private func deleteVectorStore(_ id: String) -> OpenAIHTTPResponse {
        guard vectorStoreStore.deleteStore(id) else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(["id": id, "object": "vector_store.deleted", "deleted": true])
    }

    private func listVectorStoreFiles(
        _ storeID: String, query: String
    ) -> OpenAIHTTPResponse {
        guard vectorStoreStore.retrieveStore(storeID) != nil else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        let filters = Self.queryDictionary(query)
        let limit = max(1, min(Int(filters["limit"] ?? "") ?? 20, 100))
        let ascending = filters["order"]?.lowercased() == "asc"
        let all = vectorStoreStore.listFiles(for: storeID).sorted {
            ascending ? $0.createdAt < $1.createdAt : $0.createdAt > $1.createdAt
        }
        let page = Array(all.prefix(limit))
        return vectorStoreJSON([
            "object": "list",
            "data": page.map { vectorStoreFileObject($0) },
            "first_id": page.first?.id ?? NSNull(),
            "last_id": page.last?.id ?? NSNull(),
            "has_more": all.count > page.count
        ])
    }

    private func addVectorStoreFile(
        _ storeID: String, body: Data
    ) -> OpenAIHTTPResponse {
        guard let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
            let fileID = object["file_id"] as? String, !fileID.isEmpty
        else {
            return vectorStoreError("file_id is required")
        }
        return addVectorStoreFile(
            storeID, fileID: fileID,
            attributes: vectorStoreAttributes(object["attributes"]))
    }

    private func isCloudSpendAuthorized() -> Bool {
        if ProcessInfo.processInfo.environment["TTDD_CLOUD_REQUIRE_AUTH"] == "1" {
            return !(apiKey?.trimmingCharacters(in: .whitespacesAndNewlines).isEmpty ?? true)
        }
        return true
    }

    private func maxVectorStoreFileBytes() -> Int {
        max(
            4_096,
            Int(ProcessInfo.processInfo.environment["TTDD_VECTOR_STORE_MAX_FILE_BYTES"] ?? "")
                ?? (4 * 1024 * 1024))
    }

    private func maxVectorStoreChunksPerFile() -> Int {
        max(
            1,
            Int(ProcessInfo.processInfo.environment["TTDD_VECTOR_STORE_MAX_FILE_CHUNKS"] ?? "")
                ?? OpenAIVectorStoreStore.defaultMaxChunksPerFile)
    }

    private func addVectorStoreFile(
        _ storeID: String, fileID: String,
        attributes: [String: SendableJSON] = [:]
    ) -> OpenAIHTTPResponse {
        guard isCloudSpendAuthorized() else {
            return vectorStoreError(
                "cloud-backed vector store ingestion requires server API key authentication",
                status: 403, type: "permission_error", code: "cloud_auth_required")
        }
        guard vectorStoreStore.retrieveStore(storeID) != nil else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        guard let fileRecord = fileStore.retrieve(fileID) else {
            return vectorStoreError("file not found", status: 404, code: "file_not_found")
        }
        let maxFileBytes = maxVectorStoreFileBytes()
        guard fileRecord.sizeBytes <= maxFileBytes else {
            return vectorStoreError(
                "file size (\(fileRecord.sizeBytes) bytes) exceeds vector-store ingestion limit of \(maxFileBytes) bytes",
                status: 413, code: "file_too_large")
        }
        guard let data = fileStore.data(for: fileID), data.count <= maxFileBytes else {
            return vectorStoreError("file not found or exceeds vector-store ingestion limit", status: 404, code: "file_not_found")
        }
        guard let text = String(data: data, encoding: .utf8), !text.isEmpty else {
            return vectorStoreError("vector store ingestion requires UTF-8 text files")
        }
        let pieces = vectorStoreChunks(text)
        guard !pieces.isEmpty else {
            return vectorStoreError("file contains no embeddable text")
        }
        let maxPerFile = maxVectorStoreChunksPerFile()
        guard pieces.count <= maxPerFile else {
            return vectorStoreError(
                "file produced \(pieces.count) chunks, exceeding per-file limit of \(maxPerFile)",
                status: 413, code: "too_many_chunks")
        }
        // Validate duplicate attachment and store chunk capacity BEFORE spending cloud quota!
        guard vectorStoreStore.canAcceptFile(
            storeID: storeID, fileID: fileID, chunkCount: pieces.count)
        else {
            return vectorStoreError(
                "file is already attached or the vector store chunk quota is full", status: 409)
        }
        guard let gateway = qwenCloudGateway else {
            return vectorStoreError(
                "Qwen Cloud gateway is not configured", status: 503,
                type: "service_unavailable", code: "provider_unavailable")
        }
        let vectors: [[Float]]
        do {
            vectors = try gateway.embed(inputs: pieces)
        } catch {
            return vectorStoreError(
                "embedding request failed: \(error)", status: 502,
                type: "provider_error", code: "provider_error")
        }
        guard vectors.count == pieces.count else {
            return vectorStoreError(
                "embedding response count mismatch", status: 502,
                type: "provider_error", code: "provider_error")
        }
        let chunks = zip(pieces, vectors).map { (text: $0.0, embedding: $0.1) }
        guard
            let record = vectorStoreStore.addFile(
                storeID: storeID, fileID: fileID, usageBytes: data.count,
                attributes: attributes, chunks: chunks)
        else {
            return vectorStoreError(
                "file is already attached or the vector store is full", status: 409)
        }
        return vectorStoreJSON(vectorStoreFileObject(record))
    }

    private func retrieveVectorStoreFile(
        _ storeID: String, _ identifier: String
    ) -> OpenAIHTTPResponse {
        guard let record = findVectorStoreFile(storeID, identifier) else {
            return vectorStoreError(
                "vector store file not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(vectorStoreFileObject(record))
    }

    private func deleteVectorStoreFile(
        _ storeID: String, _ identifier: String
    ) -> OpenAIHTTPResponse {
        guard let record = findVectorStoreFile(storeID, identifier) else {
            return vectorStoreError(
                "vector store file not found", status: 404, code: "not_found")
        }
        guard vectorStoreStore.deleteFile(record.id, in: storeID) else {
            return vectorStoreError(
                "vector store file not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON([
            "id": record.id, "object": "vector_store.file.deleted", "deleted": true
        ])
    }

    private func vectorStoreFileContent(
        _ storeID: String, _ identifier: String
    ) -> OpenAIHTTPResponse {
        guard let record = findVectorStoreFile(storeID, identifier),
            let file = fileStore.retrieve(record.fileID),
            let data = fileStore.data(for: record.fileID)
        else {
            return vectorStoreError("vector store file not found", status: 404, code: "not_found")
        }
        return OpenAIHTTPResponse(
            statusCode: 200, statusText: "OK", contentType: file.mimeType, body: data)
    }

    private func searchVectorStore(
        _ storeID: String, body: Data
    ) -> OpenAIHTTPResponse {
        guard vectorStoreStore.retrieveStore(storeID) != nil else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        guard let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
            let queryText = object["query"] as? String, !queryText.isEmpty
        else {
            return vectorStoreError("query is required")
        }
        guard let gateway = qwenCloudGateway else {
            return vectorStoreError(
                "Qwen Cloud gateway is not configured", status: 503,
                type: "service_unavailable", code: "provider_unavailable")
        }
        let queryVectors: [[Float]]
        do {
            queryVectors = try gateway.embed(inputs: [queryText])
        } catch {
            return vectorStoreError(
                "embedding request failed: \(error)", status: 502,
                type: "provider_error", code: "provider_error")
        }
        guard let queryVector = queryVectors.first, !queryVector.isEmpty else {
            return vectorStoreError(
                "embedding response was empty", status: 502,
                type: "provider_error", code: "provider_error")
        }
        let maxResults = max(1, min(Int(object["max_num_results"] as? Int ?? 10), 50))
        let filters = vectorStoreJSONValue(object["filters"])
        let scoreThreshold =
            (object["ranking_options"] as? [String: Any])?["score_threshold"] as? Double
        let ranked = vectorStoreStore.chunks(for: storeID).compactMap { chunk -> (
            OpenAIVectorChunk, Double
        )? in
            guard let score = cosine(queryVector, chunk.embedding) else { return nil }
            if let scoreThreshold, score < scoreThreshold { return nil }
            let record = vectorStoreStore.retrieveFile(
                fileID: chunk.fileID, in: storeID)
            guard vectorStoreMatches(filters, attributes: record?.attributes ?? [:])
            else { return nil }
            return (chunk, score)
        }.sorted { $0.1 > $1.1 }.prefix(maxResults)
        let data: [[String: Any]] = ranked.map { chunk, score in
            let file = fileStore.retrieve(chunk.fileID)
            let record = vectorStoreStore.retrieveFile(
                fileID: chunk.fileID, in: storeID)
            return [
                "file_id": chunk.fileID,
                "filename": file?.filename ?? "",
                "score": score,
                "attributes": (record?.attributes ?? [:]).mapValues(\.anyValue),
                "content": [["type": "text", "text": chunk.text]]
            ]
        }
        return vectorStoreJSON([
            "object": "vector_store.search_results.page",
            "search_query": [queryText],
            "data": data,
            "has_more": false,
            "next_page": NSNull()
        ])
    }

    private func listVectorStoreBatches(_ storeID: String) -> OpenAIHTTPResponse {
        guard vectorStoreStore.retrieveStore(storeID) != nil else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        let batches = vectorStoreStore.allBatches(for: storeID)
        return vectorStoreJSON([
            "object": "list",
            "data": batches.map { vectorStoreBatchObject($0) },
            "first_id": batches.first?.id ?? NSNull(),
            "last_id": batches.last?.id ?? NSNull(),
            "has_more": false
        ])
    }

    private func createVectorStoreBatch(
        _ storeID: String, body: Data
    ) -> OpenAIHTTPResponse {
        guard vectorStoreStore.retrieveStore(storeID) != nil else {
            return vectorStoreError("vector store not found", status: 404, code: "not_found")
        }
        guard let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
            let fileIDs = object["file_ids"] as? [String], !fileIDs.isEmpty
        else {
            return vectorStoreError("file_ids is required")
        }
        guard fileIDs.count <= 100 else {
            return vectorStoreError("file_ids exceeds maximum batch size of 100")
        }
        var completed = 0
        var failed = 0
        for fileID in fileIDs {
            let result = addVectorStoreFile(storeID, fileID: fileID)
            if result.statusCode == 200 { completed += 1 } else { failed += 1 }
        }
        let counts = [
            "in_progress": 0, "completed": completed, "failed": failed,
            "cancelled": 0, "total": completed + failed
        ]
        let record = vectorStoreStore.createBatch(
            vectorStoreID: storeID, fileCounts: counts)
        return vectorStoreJSON(vectorStoreBatchObject(record))
    }

    private func retrieveVectorStoreBatch(
        _ storeID: String, _ batchID: String
    ) -> OpenAIHTTPResponse {
        guard let record = vectorStoreStore.retrieveBatch(batchID, in: storeID) else {
            return vectorStoreError("vector store batch not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(vectorStoreBatchObject(record))
    }

    private func cancelVectorStoreBatch(
        _ storeID: String, _ batchID: String
    ) -> OpenAIHTTPResponse {
        guard let record = vectorStoreStore.cancelBatch(batchID, in: storeID) else {
            return vectorStoreError("vector store batch not found", status: 404, code: "not_found")
        }
        return vectorStoreJSON(vectorStoreBatchObject(record))
    }

    private func vectorStoreBatchObject(
        _ record: OpenAIVectorStoreBatchRecord
    ) -> [String: Any] {
        [
            "id": record.id, "object": "vector_store.file_batches",
            "created_at": Int(record.createdAt.timeIntervalSince1970),
            "vector_store_id": record.vectorStoreID, "status": record.status,
            "file_counts": record.fileCounts
        ]
    }

    private func findVectorStoreFile(
        _ storeID: String, _ identifier: String
    ) -> OpenAIVectorStoreFileRecord? {
        vectorStoreStore.listFiles(for: storeID).first {
            $0.id == identifier || $0.fileID == identifier
        }
    }

    private func vectorStoreObject(_ record: OpenAIVectorStoreRecord) -> [String: Any] {
        [
            "id": record.id, "object": "vector_store",
            "created_at": Int(record.createdAt.timeIntervalSince1970),
            "name": record.name,
            "usage_bytes": vectorStoreStore.usageBytes(for: record.id),
            "file_counts": vectorStoreStore.fileCounts(for: record.id),
            "status": "completed",
            "expires_after": NSNull(), "expires_at": NSNull(),
            "last_active_at": Int(record.lastActiveAt.timeIntervalSince1970),
            "metadata": record.metadata
        ]
    }

    private func vectorStoreFileObject(
        _ record: OpenAIVectorStoreFileRecord
    ) -> [String: Any] {
        [
            "id": record.id, "object": "vector_store.file",
            "created_at": Int(record.createdAt.timeIntervalSince1970),
            "vector_store_id": record.vectorStoreID,
            "status": record.status, "usage_bytes": record.usageBytes,
            "last_error": NSNull(),
            "chunking_strategy": [
                "type": "static",
                "static": ["max_chunk_size_tokens": 800, "chunk_overlap_tokens": 100]
            ],
            "attributes": record.attributes.mapValues(\.anyValue)
        ]
    }

    private func vectorStoreChunks(_ text: String) -> [String] {
        let normalized = text.trimmingCharacters(in: .whitespacesAndNewlines)
        guard !normalized.isEmpty else { return [] }
        var result: [String] = []
        var index = normalized.startIndex
        while index < normalized.endIndex {
            let end = normalized.index(index, offsetBy: 800, limitedBy: normalized.endIndex)
                ?? normalized.endIndex
            let piece = normalized[index..<end].trimmingCharacters(in: .whitespacesAndNewlines)
            if !piece.isEmpty { result.append(piece) }
            if end == normalized.endIndex { break }
            index =
                normalized.index(end, offsetBy: -50, limitedBy: normalized.startIndex)
                ?? normalized.startIndex
        }
        return result
    }

    private func cosine(_ a: [Float], _ b: [Float]) -> Double? {
        guard a.count == b.count, !a.isEmpty else { return nil }
        var dot: Double = 0
        var normA: Double = 0
        var normB: Double = 0
        for index in a.indices {
            let left = Double(a[index])
            let right = Double(b[index])
            dot += left * right
            normA += left * left
            normB += right * right
        }
        guard normA > 0, normB > 0 else { return nil }
        return dot / (sqrt(normA) * sqrt(normB))
    }

    private func stringDictionary(_ value: Any?) -> [String: String] {
        guard let dictionary = value as? [String: Any] else { return [:] }
        return dictionary.reduce(into: [:]) { result, entry in
            if let string = entry.value as? String { result[entry.key] = string }
        }
    }

    private func vectorStoreJSONValue(_ value: Any?) -> SendableJSON? {
        guard let value,
            let data = try? JSONSerialization.data(
                withJSONObject: value, options: [.fragmentsAllowed])
        else { return nil }
        return try? JSONDecoder().decode(SendableJSON.self, from: data)
    }

    private func vectorStoreAttributes(_ value: Any?) -> [String: SendableJSON] {
        guard let value,
            let data = try? JSONSerialization.data(
                withJSONObject: value, options: [.fragmentsAllowed])
        else { return [:] }
        return (try? JSONDecoder().decode([String: SendableJSON].self, from: data)) ?? [:]
    }

    private func vectorStoreMatches(
        _ filters: SendableJSON?, attributes: [String: SendableJSON]
    ) -> Bool {
        guard let filters else { return true }
        guard case .object(let fields) = filters,
            let type = fields["type"]?.stringValue
        else { return false }
        if type == "and" || type == "or" {
            guard case .array(let nested)? = fields["filters"] else { return false }
            let results = nested.map { vectorStoreMatches($0, attributes: attributes) }
            return type == "and" ? results.allSatisfy { $0 } : results.contains { $0 }
        }
        guard let key = fields["key"]?.stringValue, let value = fields["value"]
        else { return false }
        guard let attribute = attributes[key] else {
            return type == "ne" || type == "nin"
        }
        switch type {
        case "eq": return attribute == value
        case "ne": return attribute != value
        case "in":
            guard case .array(let choices) = value else { return false }
            return choices.contains(attribute)
        case "nin":
            guard case .array(let choices) = value else { return false }
            return !choices.contains(attribute)
        case "gt", "gte", "lt", "lte":
            guard let comparison = vectorStoreCompare(attribute, value) else { return false }
            switch type {
            case "gt": return comparison > 0
            case "gte": return comparison >= 0
            case "lt": return comparison < 0
            default: return comparison <= 0
            }
        default:
            return false
        }
    }

    private func vectorStoreCompare(_ left: SendableJSON, _ right: SendableJSON) -> Int? {
        if case .number(let a) = left, case .number(let b) = right {
            return a == b ? 0 : (a < b ? -1 : 1)
        }
        if case .string(let a) = left, case .string(let b) = right {
            return a == b ? 0 : (a < b ? -1 : 1)
        }
        return nil
    }

    private func vectorStoreError(
        _ message: String, status: Int = 400,
        type: String = "invalid_request_error", code: String? = nil
    ) -> OpenAIHTTPResponse {
        var error: [String: Any] = [
            "message": message, "type": type,
            "code": APIErrorFeedback.code(status: status, legacy: code)
        ]
        if let code { error["legacy_code"] = code }
        let data =
            (try? JSONSerialization.data(
                withJSONObject: ["error": error], options: [.sortedKeys]))
            ?? Data()
        let statusText: String
        switch status {
        case 403: statusText = "Forbidden"
        case 404: statusText = "Not Found"
        case 405: statusText = "Method Not Allowed"
        case 409: statusText = "Conflict"
        case 413: statusText = "Payload Too Large"
        case 502: statusText = "Bad Gateway"
        case 503: statusText = "Service Unavailable"
        default: statusText = "Bad Request"
        }
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }

    private func vectorStoreJSON(
        _ object: [String: Any], status: Int = 200
    ) -> OpenAIHTTPResponse {
        let data =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data()
        return OpenAIHTTPResponse(statusCode: status, statusText: "OK", body: data)
    }
}
