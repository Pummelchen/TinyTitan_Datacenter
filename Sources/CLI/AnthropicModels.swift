import Foundation

extension OpenAIClusterRouter {
    /// The Models endpoint is shared by both protocol surfaces. Anthropic
    /// clients always send `anthropic-version`; OpenAI clients do not. A few
    /// Anthropic SDK/CLI combinations also send only `x-api-key`, so use that
    /// as a fallback when no OpenAI bearer token is present.
    func isAnthropicSurface(_ headers: [String: String]) -> Bool {
        if headers["anthropic-version"] != nil || headers["anthropic-beta"] != nil {
            return true
        }
        return headers["x-api-key"] != nil && headers["authorization"] == nil
    }

    func handleAnthropicModels(
        path: String, query: String
    ) -> OpenAIHTTPResponse? {
        guard path == "/v1/models" || path.hasPrefix("/v1/models/") else { return nil }
        let models = anthropicModelObjects()
        if path == "/v1/models" {
            let filters = Self.queryDictionary(query)
            let lifecycle = filters["lifecycle[]"]?
                .split(separator: ",")
                .map { $0.trimmingCharacters(in: .whitespaces) }
            var selected = models
            if let lifecycle, !lifecycle.isEmpty {
                selected = selected.filter { item in
                    let value = item["lifecycle"] as? String ?? "active"
                    return lifecycle.contains(value)
                }
            }
            if let after = filters["after_id"], let index = selected.firstIndex(where: { $0["id"] as? String == after }) {
                selected = Array(selected.dropFirst(index + 1))
            }
            if let before = filters["before_id"], let index = selected.firstIndex(where: { $0["id"] as? String == before }) {
                selected = Array(selected.prefix(index))
            }
            let requestedLimit = Int(filters["limit"] ?? "") ?? 20
            let limit = max(1, min(requestedLimit, 1000))
            let hasMore = selected.count > limit
            if hasMore { selected = Array(selected.prefix(limit)) }
            let payload: [String: Any] = [
                "data": selected,
                "has_more": hasMore,
                "first_id": selected.first?["id"] ?? NSNull(),
                "last_id": selected.last?["id"] ?? NSNull()
            ]
            return anthropicModelJSON(200, "OK", payload)
        }
        let requested = String(path.dropFirst("/v1/models/".count))
        guard let model = models.first(where: { $0["id"] as? String == requested }) else {
            return anthropicModelJSON(
                404, "Not Found",
                ["type": "error", "error": [
                    "type": "not_found_error",
                    "message": "model '\(requested)' does not exist",
                    "code": APIErrorFeedback.code(status: 404, legacy: "model_not_found"),
                    "legacy_code": "model_not_found"
                ]])
        }
        return anthropicModelJSON(200, "OK", model)
    }

    private func anthropicModelJSON(
        _ status: Int, _ statusText: String, _ object: [String: Any]
    ) -> OpenAIHTTPResponse {
        let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }

    private func anthropicModelObjects() -> [[String: Any]] {
        var models: [[String: Any]] = [anthropicLocalModelObject()]
        if let gateway = qwenCloudGateway, gateway.configuration.model != modelID {
            models.append(anthropicCloudModelObject(
                id: gateway.configuration.model,
                capabilities: gateway.configuration.modelCapabilities,
                serverTools: true))
        }
        return models
    }

    private func anthropicLocalModelObject() -> [String: Any] {
        let display = modelID == "qwen3.8-flash-next" ? "Qwen3.8 Flash Next" : modelID
        return anthropicModelObject(
            id: modelID,
            displayName: display,
            capabilities: modelCapabilities,
            serverTools: false)
    }

    private func anthropicCloudModelObject(
        id: String, capabilities: OpenAIModelCapabilities?, serverTools: Bool
    ) -> [String: Any] {
        anthropicModelObject(
            id: id, displayName: id, capabilities: capabilities, serverTools: serverTools)
    }

    private func anthropicModelObject(
        id: String, displayName: String, capabilities: OpenAIModelCapabilities?,
        serverTools: Bool
    ) -> [String: Any] {
        let supports = capabilities != nil
        let image = capabilities?.vision ?? false
        let pdf = capabilities?.pdf ?? false
        let timestamp = ISO8601DateFormatter().string(
            from: Date(timeIntervalSince1970: TimeInterval(modelCreated)))
        let support = { (value: Bool) in ["supported": value] as [String: Any] }
        let contextManagement: [String: Any] = [
            "supported": false,
            "clear_thinking_20251015": support(false),
            "clear_tool_uses_20250919": support(false),
            "compact_20260112": support(false)
        ]
        let thinking: [String: Any] = [
            "supported": supports,
            "types": [
                "adaptive": support(false),
                "between_tools": support(false),
                "disabled": support(true),
                "enabled": support(supports)
            ]
        ]
        let effort: [String: Any] = [
            "supported": supports,
            "low": support(supports),
            "medium": support(supports),
            "high": support(supports),
            "xhigh": support(supports),
            "max": support(supports)
        ]
        let serverToolCapabilities: [String: Any] = [
            "supported": serverTools,
            "code_execution": support(false),
            "web_search": support(serverTools)
        ]
        let capabilitiesObject: [String: Any] = [
            "async_tools": support(false),
            "batch": support(false),
            "citations": support(false),
            "code_execution": support(false),
            "context_management": contextManagement,
            "effort": effort,
            "image_input": support(image),
            "pdf_input": support(pdf),
            "server_tools": serverToolCapabilities,
            "structured_outputs": support(supports),
            "thinking": thinking
        ]
        return [
            "type": "model",
            "id": id,
            "display_name": displayName,
            "created_at": timestamp,
            "capabilities": capabilitiesObject,
            "deprecated_at": NSNull(),
            "lifecycle": "active",
            "line": NSNull(),
            "max_input_tokens": capabilities?.contextWindow ?? NSNull(),
            "max_tokens": 32_768,
            "retires_at": NSNull()
        ]
    }

    static func queryDictionary(_ query: String) -> [String: String] {
        var result: [String: String] = [:]
        for pair in query.split(separator: "&", omittingEmptySubsequences: true) {
            let parts = pair.split(separator: "=", maxSplits: 1, omittingEmptySubsequences: false)
            let key = String(parts[0]).removingPercentEncoding ?? String(parts[0])
            let value =
                parts.count > 1
                ? (String(parts[1]).replacingOccurrences(of: "+", with: " ").removingPercentEncoding
                    ?? String(parts[1]))
                : ""
            result[key] = value
        }
        return result
    }
}
