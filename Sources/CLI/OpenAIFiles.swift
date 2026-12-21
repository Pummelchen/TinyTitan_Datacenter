import Foundation

extension OpenAIClusterRouter {
    /// Handles the shared `/v1/files` surface for OpenAI and Anthropic clients.
    /// The protocol is selected from the request headers (Anthropic clients send
    /// `anthropic-version`); the uploaded bytes and metadata are shared.
    func handleOpenAIFiles(
        method: String, path: String, query: String,
        headers: [String: String], body: Data
    ) -> OpenAIHTTPResponse? {
        guard path == "/v1/files" || path.hasPrefix("/v1/files/") else { return nil }
        let method = method.uppercased()
        let anthropic = isAnthropicSurface(headers)
        let rest: String = path == "/v1/files"
            ? ""
            : String(path.dropFirst("/v1/files/".count))
        let components = rest.split(separator: "/", omittingEmptySubsequences: false).map(String.init)

        if rest.isEmpty {
            switch method {
            case "GET":
                return listFiles(query: query, anthropic: anthropic)
            case "POST":
                return uploadFile(
                    headers: headers, body: body, anthropic: anthropic)
            default:
                return fileError(
                    "method not allowed", status: 405, statusText: "Method Not Allowed",
                    anthropic: anthropic)
            }
        }

        if components.count == 2, components[1] == "content" {
            guard method == "GET" else {
                return fileError(
                    "method not allowed", status: 405, statusText: "Method Not Allowed",
                    anthropic: anthropic)
            }
            return downloadFile(components[0], anthropic: anthropic)
        }
        guard components.count == 1 else {
            return fileError(
                "file not found", status: 404, statusText: "Not Found",
                anthropic: anthropic)
        }
        let id = components[0]
        switch method {
        case "GET":
            guard let record = fileStore.retrieve(id) else {
                return fileError(
                    "file '\(id)' not found", status: 404, statusText: "Not Found",
                    anthropic: anthropic)
            }
            return fileJSON(fileObject(record, anthropic: anthropic))
        case "DELETE":
            guard fileStore.delete(id) else {
                return fileError(
                    "file '\(id)' not found", status: 404, statusText: "Not Found",
                    anthropic: anthropic)
            }
            if anthropic {
                return fileJSON(["id": id, "type": "file_deleted"])
            }
            return fileJSON(["id": id, "object": "file", "deleted": true])
        default:
            return fileError(
                "method not allowed", status: 405, statusText: "Method Not Allowed",
                anthropic: anthropic)
        }
    }

    private struct FormFile {
        let filename: String
        let mimeType: String
        let data: Data
    }

    private func uploadFile(
        headers: [String: String], body: Data, anthropic: Bool
    ) -> OpenAIHTTPResponse {
        guard let contentType = headers["content-type"],
            let boundary = MultipartFormData.boundary(from: contentType)
        else {
            return fileError(
                "multipart/form-data with a file part is required",
                anthropic: anthropic)
        }
        let parts: [MultipartPart]
        do {
            parts = try MultipartFormData.parse(body, boundary: boundary)
        } catch {
            return fileError("invalid multipart upload", anthropic: anthropic)
        }
        guard let filePart = parts.first(where: { $0.name == "file" }) else {
            return fileError("multipart field 'file' is required", anthropic: anthropic)
        }
        let filename = sanitizeFilename(filePart.filename)
        let mime = normalizedMime(filePart.contentType) ?? inferMime(filename: filename, data: filePart.data)
        var purpose = "user_data"
        if !anthropic, let value = partValue(parts, "purpose"), !value.isEmpty {
            purpose = value
        }
        let secondsValue: String? =
            anthropic
            ? partValue(parts, "expires_in_seconds")
            : partValue(parts, "expires_after[seconds]")
        var expiresIn: TimeInterval?
        if let secondsValue, !secondsValue.isEmpty {
            guard let seconds = Double(secondsValue), seconds.isFinite else {
                return fileError("expiry seconds must be a number", anthropic: anthropic)
            }
            let minimum: Double = 3600
            let maximum: Double = anthropic ? 7_776_000 : 2_592_000
            guard seconds >= minimum, seconds <= maximum else {
                return fileError(
                    "expiry seconds must be between 3600 and \(Int(maximum))",
                    anthropic: anthropic)
            }
            expiresIn = seconds
        }
        guard filePart.data.count <= 64 * 1024 * 1024 else {
            return fileError(
                "file is too large", status: 413, statusText: "Payload Too Large",
                anthropic: anthropic)
        }
        guard let record = fileStore.create(
            filename: filename, mimeType: mime, purpose: purpose,
            data: filePart.data, expiresIn: expiresIn)
        else {
            return fileError(
                "file storage is unavailable or the file is empty", status: 500,
                statusText: "Internal Server Error", anthropic: anthropic)
        }
        return fileJSON(fileObject(record, anthropic: anthropic))
    }

    private func listFiles(query: String, anthropic: Bool) -> OpenAIHTTPResponse {
        let filters = Self.queryDictionary(query)
        var records = fileStore.all()
        if !anthropic, let purpose = filters["purpose"], !purpose.isEmpty {
            records = records.filter { $0.purpose == purpose }
        }
        if anthropic, let ids = filters["ids[]"], !ids.isEmpty {
            let wanted = Set(ids.split(separator: ",").map(String.init))
            records = records.filter { wanted.contains($0.id) }
        }
        if let after = filters["after"] ?? filters["page"] {
            let cursor = after.hasPrefix("page_") ? String(after.dropFirst("page_".count)) : after
            if let index = records.firstIndex(where: { $0.id == cursor }) {
                records = Array(records.dropFirst(index + 1))
            }
        }
        if filters["order"]?.lowercased() == "asc" {
            records.sort { $0.createdAt < $1.createdAt }
        }
        let defaultLimit = anthropic ? 20 : 10_000
        let maximum = anthropic ? 1000 : 10_000
        let limit = max(1, min(Int(filters["limit"] ?? "") ?? defaultLimit, maximum))
        let page = Array(records.prefix(limit))
        let hasMore = records.count > page.count
        if anthropic {
            var object: [String: Any] = [:]
            object["data"] = page.map { fileObject($0, anthropic: true) }
            if hasMore, let next = page.last?.id {
                object["next_page"] = "page_" + next
            } else {
                object["next_page"] = NSNull()
            }
            return fileJSON(object)
        }
        var object: [String: Any] = [:]
        object["object"] = "list"
        object["data"] = page.map { fileObject($0, anthropic: false) }
        object["first_id"] = page.first?.id ?? NSNull()
        object["last_id"] = page.last?.id ?? NSNull()
        object["has_more"] = hasMore
        return fileJSON(object)
    }

    private func downloadFile(_ id: String, anthropic: Bool) -> OpenAIHTTPResponse {
        guard let record = fileStore.retrieve(id), let data = fileStore.data(for: id) else {
            return fileError(
                "file '\(id)' not found", status: 404, statusText: "Not Found",
                anthropic: anthropic)
        }
        return OpenAIHTTPResponse(
            statusCode: 200, statusText: "OK",
            contentType: record.mimeType, body: data)
    }

    private func fileObject(_ record: OpenAIFileRecord, anthropic: Bool) -> [String: Any] {
        if anthropic {
            return [
                "type": "file",
                "id": record.id,
                "created_at": Self.rfc3339(record.createdAt),
                "filename": record.filename,
                "mime_type": record.mimeType,
                "size_bytes": record.sizeBytes,
                "downloadable": true,
                "expires_at": record.expiresAt.map(Self.rfc3339) ?? NSNull()
            ]
        }
        var object: [String: Any] = [
            "id": record.id,
            "object": "file",
            "bytes": record.sizeBytes,
            "created_at": Int(record.createdAt.timeIntervalSince1970),
            "filename": record.filename,
            "purpose": record.purpose,
            "status": "uploaded"
        ]
        if let expiresAt = record.expiresAt {
            object["expires_at"] = Int(expiresAt.timeIntervalSince1970)
        }
        return object
    }

    private func partValue(_ parts: [MultipartPart], _ name: String) -> String? {
        guard let part = parts.first(where: { $0.name == name }) else { return nil }
        return String(data: part.data, encoding: .utf8)
    }

    private static func rfc3339(_ date: Date) -> String {
        let formatter = ISO8601DateFormatter()
        formatter.formatOptions = [.withInternetDateTime, .withFractionalSeconds]
        return formatter.string(from: date)
    }

    private func sanitizeFilename(_ raw: String?) -> String {
        let normalized = (raw ?? "").replacingOccurrences(of: "\\", with: "/")
        var name = normalized.split(separator: "/").last.map(String.init) ?? ""
        name = name.trimmingCharacters(in: .whitespacesAndNewlines)
        if name.isEmpty { name = "unnamed" }
        return String(name.prefix(500))
    }

    private func normalizedMime(_ raw: String?) -> String? {
        guard let raw, !raw.isEmpty else { return nil }
        return raw.split(separator: ";").first.map {
            $0.trimmingCharacters(in: .whitespaces).lowercased()
        }
    }

    private func inferMime(filename: String, data: Data) -> String {
        let ext = (filename as NSString).pathExtension.lowercased()
        switch ext {
        case "pdf": return "application/pdf"
        case "png": return "image/png"
        case "jpg", "jpeg": return "image/jpeg"
        case "gif": return "image/gif"
        case "webp": return "image/webp"
        case "mp4", "m4v": return "video/mp4"
        case "txt", "md": return "text/plain"
        case "json": return "application/json"
        case "csv": return "text/csv"
        default:
            if data.starts(with: Data("%PDF".utf8)) { return "application/pdf" }
            return "application/octet-stream"
        }
    }

    private func fileError(
        _ message: String, status: Int = 400, statusText: String = "Bad Request",
        anthropic: Bool
    ) -> OpenAIHTTPResponse {
        let formattedCode = APIErrorFeedback.code(status: status)
        if anthropic {
            return fileJSON(
                [
                    "type": "error",
                    "error": [
                        "type": "invalid_request_error", "message": message,
                        "code": formattedCode
                    ]
                ],
                status: status, statusText: statusText)
        }
        return fileJSON(
            ["error": ["message": message, "type": "invalid_request_error",
                       "param": NSNull(), "code": formattedCode]],
            status: status, statusText: statusText)
    }

    private func fileJSON(_ object: Any) -> OpenAIHTTPResponse {
        fileJSON(object, status: 200, statusText: "OK")
    }

    private func fileJSON(
        _ object: Any, status: Int, statusText: String
    ) -> OpenAIHTTPResponse {
        let data =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }
}
