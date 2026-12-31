import Foundation
import Runtime

extension OpenAIClusterRouter {
    private struct ConversationCreateRequest: Decodable {
        let items: [SendableJSON]?
        let metadata: [String: String]?
    }

    private struct ConversationUpdateRequest: Decodable {
        let metadata: [String: String]?
    }

    private struct ConversationItemsRequest: Decodable {
        let items: [SendableJSON]
    }

    /// Handles the OpenAI Conversations API. Returns nil for paths outside
    /// `/v1/conversations`, allowing the main router to continue.
    func handleOpenAIConversations(
        method: String, path: String, query: String, body: Data
    ) -> OpenAIHTTPResponse? {
        guard path == "/v1/conversations" || path.hasPrefix("/v1/conversations/") else {
            return nil
        }
        let method = method.uppercased()
        let rest: String = path == "/v1/conversations"
            ? ""
            : String(path.dropFirst("/v1/conversations/".count))
        let components = rest.split(separator: "/", omittingEmptySubsequences: false).map(String.init)

        if rest.isEmpty {
            guard method == "POST" else {
                return conversationError(
                    "method not allowed", status: 405, statusText: "Method Not Allowed",
                    type: "invalid_request_error")
            }
            guard let request = try? JSONDecoder().decode(
                ConversationCreateRequest.self, from: body)
            else {
                return conversationError("invalid conversation request JSON")
            }
            let items = request.items ?? []
            guard items.count <= 20 else {
                return conversationError("items: at most 20 items may be added at a time")
            }
            guard let conversation = conversationStore.create(
                metadata: request.metadata ?? [:], items: items)
            else {
                return conversationError(
                    "unable to create conversation", status: 500,
                    statusText: "Internal Server Error", type: "server_error")
            }
            return conversationJSON(conversation.object)
        }

        if components.count == 1 {
            let id = components[0]
            switch method {
            case "GET":
                guard let conversation = conversationStore.retrieve(id) else {
                    return conversationNotFound(id)
                }
                return conversationJSON(conversation.object)
            case "POST":
                guard let request = try? JSONDecoder().decode(
                    ConversationUpdateRequest.self, from: body)
                else {
                    return conversationError("invalid conversation request JSON")
                }
                guard let conversation = conversationStore.updateMetadata(
                    id, metadata: request.metadata ?? [:])
                else {
                    return conversationNotFound(id)
                }
                return conversationJSON(conversation.object)
            case "DELETE":
                guard conversationStore.delete(id) else {
                    return conversationNotFound(id)
                }
                return conversationJSON([
                    "id": id, "object": "conversation.deleted", "deleted": true
                ])
            default:
                return conversationError(
                    "method not allowed", status: 405, statusText: "Method Not Allowed",
                    type: "invalid_request_error")
            }
        }

        guard components.count >= 2, components[1] == "items" else {
            return conversationNotFound(rest)
        }
        let id = components[0]
        if components.count == 2, !["GET", "POST"].contains(method) {
            return conversationError(
                "method not allowed", status: 405, statusText: "Method Not Allowed",
                type: "invalid_request_error")
        }
        if components.count == 3, !["GET", "DELETE"].contains(method) {
            return conversationError(
                "method not allowed", status: 405, statusText: "Method Not Allowed",
                type: "invalid_request_error")
        }
        guard let conversation = conversationStore.retrieve(id) else {
            return conversationNotFound(id)
        }
        if components.count == 2 {
            switch method {
            case "GET":
                return conversationItemList(
                    conversation.items, query: query)
            case "POST":
                guard let request = try? JSONDecoder().decode(
                    ConversationItemsRequest.self, from: body)
                else {
                    return conversationError("invalid conversation items request JSON")
                }
                guard !request.items.isEmpty else {
                    return conversationError("items: must contain at least one item")
                }
                guard request.items.count <= 20 else {
                    return conversationError("items: at most 20 items may be added at a time")
                }
                guard let added = conversationStore.addItems(request.items, to: id) else {
                    return conversationNotFound(id)
                }
                return conversationItemList(added, query: query, forceAll: true)
            default:
                return conversationError(
                    "method not allowed", status: 405, statusText: "Method Not Allowed",
                    type: "invalid_request_error")
            }
        }
        guard components.count == 3 else {
            return conversationNotFound(rest)
        }
        let itemID = components[2]
        switch method {
        case "GET":
            guard let item = conversationStore.item(itemID, in: id) else {
                return conversationError(
                    "item '\(itemID)' not found", status: 404, statusText: "Not Found",
                    type: "not_found_error")
            }
            return conversationJSON(item.anyValue)
        case "DELETE":
            guard let updated = conversationStore.deleteItem(itemID, from: id) else {
                return conversationNotFound(id)
            }
            return conversationJSON(updated.object)
        default:
            return conversationError(
                "method not allowed", status: 405, statusText: "Method Not Allowed",
                type: "invalid_request_error")
        }
    }

    private func conversationItemList(
        _ items: [SendableJSON], query: String, forceAll: Bool = false
    ) -> OpenAIHTTPResponse {
        let filters = Self.queryDictionary(query)
        let order = filters["order"]?.lowercased() ?? "desc"
        var selected = order == "asc" ? items : Array(items.reversed())
        if let after = filters["after"],
            let index = selected.firstIndex(where: {
                $0.objectValue?["id"]?.stringValue == after
            })
        {
            selected = Array(selected.dropFirst(index + 1))
        }
        let limit = max(1, min(Int(filters["limit"] ?? "") ?? 20, 100))
        let page = forceAll ? selected : Array(selected.prefix(limit))
        var object: [String: Any] = [:]
        object["object"] = "list"
        object["data"] = page.map { $0.anyValue }
        if let first = page.first?.objectValue?["id"]?.stringValue {
            object["first_id"] = first
        } else {
            object["first_id"] = NSNull()
        }
        if let last = page.last?.objectValue?["id"]?.stringValue {
            object["last_id"] = last
        } else {
            object["last_id"] = NSNull()
        }
        object["has_more"] = !forceAll && selected.count > page.count
        return conversationJSON(object)
    }

    private func conversationNotFound(_ id: String) -> OpenAIHTTPResponse {
        conversationError(
            "conversation '\(id)' not found", status: 404, statusText: "Not Found",
            type: "not_found_error")
    }

    private func conversationError(
        _ message: String, status: Int = 400, statusText: String = "Bad Request",
        type: String = "invalid_request_error"
    ) -> OpenAIHTTPResponse {
        conversationJSON(
            [
                "error": [
                    "message": message, "type": type, "param": NSNull(),
                    "code": APIErrorFeedback.code(status: status)
                ]
            ],
            status: status, statusText: statusText)
    }

    private func conversationJSON(
        _ object: Any, status: Int = 200, statusText: String = "OK"
    ) -> OpenAIHTTPResponse {
        let data =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }
}
