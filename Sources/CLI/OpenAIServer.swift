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

/// Minimal POSIX HTTP/1.1 listener wrapping `OpenAIClusterRouter` (M5-1.f1).
public final class OpenAIHTTPServer: @unchecked Sendable {
    private let router: OpenAIClusterRouter
    private let listenFD: Int32
    public let port: UInt16
    private let lock = NSLock()
    private var stopped = false

    public init(host: String = "127.0.0.1", port: UInt16 = 0, router: OpenAIClusterRouter) throws {
        self.router = router
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw OpenAIServerError.socketFailed("socket", errno) }
        var yes: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))

        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        guard inet_pton(AF_INET, host, &addr.sin_addr) == 1 else {
            Darwin.close(fd)
            throw OpenAIServerError.invalidRequest("invalid bind host \(host)")
        }
        let bindRes = withUnsafePointer(to: &addr) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRes == 0 else {
            let err = errno
            Darwin.close(fd)
            throw OpenAIServerError.socketFailed("bind", err)
        }
        guard Darwin.listen(fd, 16) == 0 else {
            let err = errno
            Darwin.close(fd)
            throw OpenAIServerError.socketFailed("listen", err)
        }
        var bound = sockaddr_in()
        var boundLen = socklen_t(MemoryLayout<sockaddr_in>.size)
        _ = withUnsafeMutablePointer(to: &bound) { ptr in
            ptr.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                getsockname(fd, $0, &boundLen)
            }
        }
        self.listenFD = fd
        self.port = UInt16(bigEndian: bound.sin_port)
    }

    deinit {
        stop()
    }

    public func stop() {
        lock.lock()
        let shouldClose = !stopped
        stopped = true
        lock.unlock()
        if shouldClose {
            _ = Darwin.shutdown(listenFD, SHUT_RDWR)
            _ = Darwin.close(listenFD)
        }
    }

    public func acceptOne() throws {
        let client = Darwin.accept(listenFD, nil, nil)
        guard client >= 0 else { throw OpenAIServerError.socketFailed("accept", errno) }
        defer { _ = Darwin.close(client) }
        var raw = Data()
        var buf = [UInt8](repeating: 0, count: 4096)
        let maxTotal = OpenAIClusterRouter.maxRequestBytes + 16_384
        var headerEnd: Range<Data.Index>?
        var contentLength = 0
        while raw.count < maxTotal {
            let n = Darwin.read(client, &buf, buf.count)
            if n <= 0 { break }
            raw.append(buf, count: n)
            if headerEnd == nil, let range = raw.range(of: Data("\r\n\r\n".utf8)) {
                headerEnd = range
                if let headerStr = String(data: raw[..<range.lowerBound], encoding: .utf8) {
                    for line in headerStr.split(separator: "\r\n") {
                        if line.lowercased().hasPrefix("content-length:") {
                            contentLength = Int(line.dropFirst("content-length:".count).trimmingCharacters(in: .whitespaces)) ?? 0
                        }
                    }
                }
            }
            if let range = headerEnd, raw.count - range.upperBound >= contentLength {
                break
            }
        }
        let response: OpenAIHTTPResponse
        if let range = headerEnd,
           let headerStr = String(data: raw[..<range.lowerBound], encoding: .utf8),
           let firstLine = headerStr.split(separator: "\r\n").first
        {
            let parts = firstLine.split(separator: " ")
            if parts.count >= 2 {
                let method = String(parts[0])
                let path = String(parts[1])
                let body = raw[range.upperBound..<min(raw.count, range.upperBound + max(0, contentLength))]
                response = router.handle(method: method, path: path, body: Data(body))
            } else {
                response = OpenAIHTTPResponse(statusCode: 400, statusText: "Bad Request", body: Data("{\"error\":\"malformed request line\"}".utf8))
            }
        } else {
            response = OpenAIHTTPResponse(statusCode: 400, statusText: "Bad Request", body: Data("{\"error\":\"malformed HTTP request\"}".utf8))
        }
        let wire = response.serialize()
        wire.withUnsafeBytes { ptr in
            guard let base = ptr.baseAddress else { return }
            var sent = 0
            while sent < wire.count {
                let w = Darwin.write(client, base.advanced(by: sent), wire.count - sent)
                if w <= 0 { break }
                sent += w
            }
        }
    }
}
