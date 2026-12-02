import Darwin
import Foundation
import Core
import Runtime

public enum OpenAIServerError: Error, Equatable, Sendable {
    case invalidRequest(String)
    case payloadTooLarge(Int)
    case notReady
    case socketFailed(String, Int32)
}

public struct OpenAIModelInfo: Codable, Equatable, Sendable {
    public let id: String
    public let object: String
    public let ownedBy: String

    enum CodingKeys: String, CodingKey {
        case id, object
        case ownedBy = "owned_by"
    }

    public init(id: String = "qwen3.8-flash-next-hybrid", object: String = "model", ownedBy: String = "ttdd") {
        self.id = id
        self.object = object
        self.ownedBy = ownedBy
    }
}

public struct OpenAIModelList: Codable, Equatable, Sendable {
    public let object: String
    public let data: [OpenAIModelInfo]

    public init(models: [OpenAIModelInfo] = [OpenAIModelInfo()]) {
        self.object = "list"
        self.data = models
    }
}

public struct OpenAIChatMessage: Codable, Equatable, Sendable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public struct OpenAIChatCompletionRequest: Codable, Equatable, Sendable {
    public let model: String
    public let messages: [OpenAIChatMessage]
    public let maxTokens: Int?
    public let stream: Bool?

    enum CodingKeys: String, CodingKey {
        case model, messages, stream
        case maxTokens = "max_tokens"
    }
}

public struct OpenAICompletionRequest: Codable, Equatable, Sendable {
    public let model: String
    public let prompt: String
    public let maxTokens: Int?
    public let stream: Bool?

    enum CodingKeys: String, CodingKey {
        case model, prompt, stream
        case maxTokens = "max_tokens"
    }
}

public struct OpenAIHTTPResponse: Equatable, Sendable {
    public let statusCode: Int
    public let statusText: String
    public let contentType: String
    public let body: Data

    public init(statusCode: Int, statusText: String, contentType: String = "application/json", body: Data) {
        self.statusCode = statusCode
        self.statusText = statusText
        self.contentType = contentType
        self.body = body
    }

    public func serialize() -> Data {
        let header = "HTTP/1.1 \(statusCode) \(statusText)\r\n" +
            "Content-Type: \(contentType)\r\n" +
            "Content-Length: \(body.count)\r\n" +
            "Connection: close\r\n\r\n"
        var out = Data(header.utf8)
        out.append(body)
        return out
    }
}

/// Serialized OpenAI-compatible HTTP router for TTDD (M5-1.f).
/// Enforces readiness gating, bounded payloads, and serialized session access.
public final class OpenAIClusterRouter: @unchecked Sendable {
    public static let maxRequestBytes = 256 * 1024
    public static let maxGenerationTokens = 4096

    private let sessionLock = NSLock()
    private let readinessCheck: () -> Bool
    private let generateText: (String, Int) throws -> (text: String, promptTokens: Int, completionTokens: Int)
    private let modelID: String

    public init(
        modelID: String = "qwen3.8-flash-next-hybrid",
        readinessCheck: @escaping () -> Bool,
        generateText: @escaping (String, Int) throws -> (text: String, promptTokens: Int, completionTokens: Int)
    ) {
        self.modelID = modelID
        self.readinessCheck = readinessCheck
        self.generateText = generateText
    }

    public func handle(method: String, path: String, body: Data) -> OpenAIHTTPResponse {
        if body.count > Self.maxRequestBytes {
            return errorResponse(413, "Payload Too Large", "request body exceeds \(Self.maxRequestBytes) bytes")
        }
        switch (method.uppercased(), path) {
        case ("GET", "/health"):
            return jsonResponse(200, "OK", ["status": "ok"])
        case ("GET", "/ready"):
            if readinessCheck() {
                return jsonResponse(200, "OK", ["status": "ready", "model": modelID])
            }
            return errorResponse(503, "Service Unavailable", "cluster not ready")
        case ("GET", "/v1/models"):
            guard let data = try? JSONEncoder().encode(OpenAIModelList(models: [OpenAIModelInfo(id: modelID)])) else {
                return errorResponse(500, "Internal Server Error", "failed to encode model list")
            }
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
        case ("POST", "/v1/completions"):
            return handleCompletion(body: body)
        case ("POST", "/v1/chat/completions"):
            return handleChatCompletion(body: body)
        default:
            return errorResponse(404, "Not Found", "unknown route \(method) \(path)")
        }
    }

    private func handleCompletion(body: Data) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return errorResponse(503, "Service Unavailable", "cluster not ready")
        }
        guard let req = try? JSONDecoder().decode(OpenAICompletionRequest.self, from: body) else {
            return errorResponse(400, "Bad Request", "invalid completion request JSON")
        }
        let maxTok = min(max(1, req.maxTokens ?? 64), Self.maxGenerationTokens)
        sessionLock.lock()
        defer { sessionLock.unlock() }
        do {
            let res = try generateText(req.prompt, maxTok)
            if req.stream == true {
                let chunk = "{\"id\":\"cmpl-ttdd\",\"object\":\"text_completion\",\"model\":\"\(modelID)\",\"choices\":[{\"text\":\(jsonString(res.text)),\"index\":0,\"finish_reason\":\"stop\"}]}"
                let sse = "data: \(chunk)\n\ndata: [DONE]\n\n"
                return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: Data(sse.utf8))
            }
            let payload = "{\"id\":\"cmpl-ttdd\",\"object\":\"text_completion\",\"model\":\"\(modelID)\",\"choices\":[{\"text\":\(jsonString(res.text)),\"index\":0,\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":\(res.promptTokens),\"completion_tokens\":\(res.completionTokens),\"total_tokens\":\(res.promptTokens + res.completionTokens)}}"
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: Data(payload.utf8))
        } catch {
            return errorResponse(500, "Internal Server Error", "\(error)")
        }
    }

    private func handleChatCompletion(body: Data) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return errorResponse(503, "Service Unavailable", "cluster not ready")
        }
        guard let req = try? JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: body),
              !req.messages.isEmpty
        else {
            return errorResponse(400, "Bad Request", "invalid chat completion request JSON")
        }
        let prompt = req.messages.map { "\($0.role): \($0.content)" }.joined(separator: "\n") + "\nassistant:"
        let maxTok = min(max(1, req.maxTokens ?? 64), Self.maxGenerationTokens)
        sessionLock.lock()
        defer { sessionLock.unlock() }
        do {
            let res = try generateText(prompt, maxTok)
            if req.stream == true {
                let chunk = "{\"id\":\"chatcmpl-ttdd\",\"object\":\"chat.completion.chunk\",\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\(jsonString(res.text))},\"finish_reason\":\"stop\"}]}"
                let sse = "data: \(chunk)\n\ndata: [DONE]\n\n"
                return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: Data(sse.utf8))
            }
            let payload = "{\"id\":\"chatcmpl-ttdd\",\"object\":\"chat.completion\",\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\(jsonString(res.text))},\"finish_reason\":\"stop\"}],\"usage\":{\"prompt_tokens\":\(res.promptTokens),\"completion_tokens\":\(res.completionTokens),\"total_tokens\":\(res.promptTokens + res.completionTokens)}}"
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: Data(payload.utf8))
        } catch {
            return errorResponse(500, "Internal Server Error", "\(error)")
        }
    }

    private func jsonResponse(_ code: Int, _ text: String, _ dict: [String: String]) -> OpenAIHTTPResponse {
        let data = (try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys])) ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: code, statusText: text, body: data)
    }

    private func errorResponse(_ code: Int, _ text: String, _ message: String) -> OpenAIHTTPResponse {
        let payload = "{\"error\":{\"message\":\(jsonString(message)),\"type\":\"invalid_request_error\"}}"
        return OpenAIHTTPResponse(statusCode: code, statusText: text, body: Data(payload.utf8))
    }

    private func jsonString(_ value: String) -> String {
        guard let data = try? JSONEncoder().encode(value),
              let encoded = String(data: data, encoding: .utf8)
        else { return "\"\"" }
        return encoded
    }
}
