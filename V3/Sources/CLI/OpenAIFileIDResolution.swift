import Foundation

extension OpenAIClusterRouter {
    /// Replaces Chat Completions `file_id` content references with inline
    /// base64 data before the existing Chat message decoder runs. This keeps
    /// the shared file store usable for Chat image/file inputs as well as
    /// Responses and Anthropic media blocks.
    func resolveChatFileIDs(_ body: Data) -> Data {
        guard var object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
            var messages = object["messages"] as? [[String: Any]]
        else { return body }
        for index in messages.indices {
            guard var parts = messages[index]["content"] as? [[String: Any]] else { continue }
            for partIndex in parts.indices {
                resolveChatFilePart(&parts[partIndex])
            }
            messages[index]["content"] = parts
        }
        object["messages"] = messages
        guard JSONSerialization.isValidJSONObject(object),
            let data = try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        else { return body }
        return data
    }

    private func resolveChatFilePart(_ part: inout [String: Any]) {
        let fileID: String?
        if let direct = part["file_id"] as? String {
            fileID = direct
        } else if let file = part["file"] as? [String: Any] {
            fileID = file["file_id"] as? String
        } else {
            fileID = nil
        }
        guard let fileID, let record = fileStore.retrieve(fileID),
            let data = fileStore.data(for: fileID)
        else { return }
        let base64 = data.base64EncodedString()
        let type = part["type"] as? String
        if type == "image_url" || type == "input_image" {
            var image = part["image_url"] as? [String: Any] ?? [:]
            if image["url"] == nil {
                image["url"] = "data:\(record.mimeType);base64,\(base64)"
            }
            part["image_url"] = image
            part.removeValue(forKey: "file")
            part.removeValue(forKey: "file_id")
            return
        }
        if var file = part["file"] as? [String: Any] {
            file["file_data"] = base64
            file["mime_type"] = record.mimeType
            file["filename"] = record.filename
            file.removeValue(forKey: "file_id")
            part["file"] = file
        } else {
            part["file"] = [
                "file_data": base64,
                "mime_type": record.mimeType,
                "filename": record.filename
            ]
        }
        part.removeValue(forKey: "file_id")
    }
}
