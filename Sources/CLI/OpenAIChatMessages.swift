import Foundation

extension OpenAIClusterRouter {
    func handleStoredChatMessages(
        path: String, query: String
    ) -> OpenAIHTTPResponse? {
        let prefix = "/v1/chat/completions/"
        guard path.hasPrefix(prefix), path.hasSuffix("/messages") else { return nil }
        let id = String(path.dropFirst(prefix.count).dropLast("/messages".count))
        guard !id.isEmpty, !id.contains("/") else {
            return chatStoreError(
                "chat completion '\(id)' not found", status: 404, statusText: "Not Found",
                code: "chat_completion_not_found")
        }
        guard let messages = chatStore.messages(for: id) else {
            return chatStoreError(
                "chat completion '\(id)' not found", status: 404, statusText: "Not Found",
                code: "chat_completion_not_found")
        }
        let filters = Self.queryDictionary(query)
        var selected = filters["order"]?.lowercased() == "desc" ? Array(messages.reversed()) : messages
        if let after = filters["after"],
            let index = selected.firstIndex(where: { $0.id == after })
        {
            selected = Array(selected.dropFirst(index + 1))
        }
        let limit = max(1, min(Int(filters["limit"] ?? "") ?? 20, 100))
        let page = Array(selected.prefix(limit))
        var object: [String: Any] = [:]
        object["object"] = "list"
        object["data"] = page.map { $0.object }
        object["first_id"] = page.first?.id ?? NSNull()
        object["last_id"] = page.last?.id ?? NSNull()
        object["has_more"] = selected.count > page.count
        let data =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
    }

    private func chatStoreError(
        _ message: String, status: Int, statusText: String, code: String?
    ) -> OpenAIHTTPResponse {
        var error: [String: Any] = [
            "message": message, "type": "invalid_request_error", "param": NSNull(),
            "code": APIErrorFeedback.code(status: status, legacy: code)
        ]
        if let code { error["legacy_code"] = code }
        let data =
            (try? JSONSerialization.data(
                withJSONObject: ["error": error], options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }
}
