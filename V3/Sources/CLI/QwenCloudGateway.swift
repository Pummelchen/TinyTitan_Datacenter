import Foundation
import Runtime

/// Opt-in bridge to Qwen Cloud's hosted model/tool service.
///
/// The open-weight Qwen4 protocol is implemented by the local runner; the
/// Qwen Cloud built-in tools (web search/extraction, code interpreter, image
/// search, PDF parsing and MCP) are provider-managed. TTDD forwards only the
/// requests that explicitly use those hosted tools (or the configured cloud
/// model) to Qwen Cloud; ordinary requests continue to use the four-node model.
struct QwenCloudGatewayConfiguration: Equatable, Sendable {
    static let defaultOpenAIBaseURL =
        "https://ap-southeast-1.maas.qwencloudapi.com/compatible-mode/v1"
    static let defaultAnthropicBaseURL =
        "https://ap-southeast-1.maas.qwencloudapi.com/apps/anthropic"
    static let defaultModel = "qwen4-35b-a3b"
    static let defaultEmbeddingModel = "text-embedding-v4"
    static let defaultImageModel = "qwen-image-3.0-pro"
    static let defaultTimeoutSeconds: TimeInterval = 600
    static let defaultMaxResponseBytes = 64 * 1024 * 1024
    static let cloudContextWindow = 991_000
    static let defaultOpenAIURL =
        URL(string: defaultOpenAIBaseURL) ?? URL(fileURLWithPath: "/")
    static let defaultAnthropicURL =
        URL(string: defaultAnthropicBaseURL) ?? URL(fileURLWithPath: "/")

    let apiKey: String
    let openAIBaseURL: URL
    let anthropicBaseURL: URL
    let model: String
    let embeddingModel: String
    let imageModel: String
    let timeoutSeconds: TimeInterval
    let maxResponseBytes: Int

    init(
        apiKey: String,
        openAIBaseURL: URL = QwenCloudGatewayConfiguration.defaultOpenAIURL,
        anthropicBaseURL: URL = QwenCloudGatewayConfiguration.defaultAnthropicURL,
        model: String = defaultModel,
        embeddingModel: String = defaultEmbeddingModel,
        imageModel: String = defaultImageModel,
        timeoutSeconds: TimeInterval = defaultTimeoutSeconds,
        maxResponseBytes: Int = defaultMaxResponseBytes
    ) {
        self.apiKey = apiKey
        self.openAIBaseURL = openAIBaseURL
        self.anthropicBaseURL = anthropicBaseURL
        self.model = model
        self.embeddingModel = embeddingModel
        self.imageModel = imageModel
        self.timeoutSeconds = timeoutSeconds
        self.maxResponseBytes = maxResponseBytes
    }

    static func fromEnvironment(
        _ environment: [String: String] = ProcessInfo.processInfo.environment
    ) throws -> QwenCloudGatewayConfiguration? {
        let candidates = [
            environment["TTDD_QWENCLOUD_API_KEY"],
            environment["DASHSCOPE_API_KEY"],
        ]
        guard
            let key = candidates.compactMap({ $0 })
                .map({ $0.trimmingCharacters(in: .whitespacesAndNewlines) })
                .first(where: { !$0.isEmpty })
        else { return nil }
        let openAIText =
            environment["TTDD_QWENCLOUD_BASE_URL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let openAIString: String
        if let openAIText, !openAIText.isEmpty {
            openAIString = openAIText
        } else {
            openAIString = defaultOpenAIBaseURL
        }
        guard let openAI = URL(string: openAIString), openAI.scheme != nil,
            openAI.host != nil
        else {
            throw QwenCloudGatewayError.invalidConfiguration(
                "TTDD_QWENCLOUD_BASE_URL is not an absolute URL")
        }
        let anthropicText =
            environment["TTDD_QWENCLOUD_ANTHROPIC_BASE_URL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let anthropic: URL
        if let anthropicText, !anthropicText.isEmpty {
            guard let parsed = URL(string: anthropicText), parsed.scheme != nil,
                parsed.host != nil
            else {
                throw QwenCloudGatewayError.invalidConfiguration(
                    "TTDD_QWENCLOUD_ANTHROPIC_BASE_URL is not an absolute URL")
            }
            anthropic = parsed
        } else if openAI.absoluteString == defaultOpenAIBaseURL {
            anthropic = defaultAnthropicURL
        } else {
            anthropic = Self.derivedAnthropicBase(from: openAI)
        }
        let modelText =
            environment["TTDD_QWENCLOUD_MODEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        let model: String
        if let modelText, !modelText.isEmpty {
            model = modelText
        } else {
            model = defaultModel
        }
        let embeddingModel: String
        if let value = environment["TTDD_QWENCLOUD_EMBEDDING_MODEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty
        {
            embeddingModel = value
        } else {
            embeddingModel = defaultEmbeddingModel
        }
        let imageModel: String
        if let value = environment["TTDD_QWENCLOUD_IMAGE_MODEL"]?
            .trimmingCharacters(in: .whitespacesAndNewlines), !value.isEmpty
        {
            imageModel = value
        } else {
            imageModel = defaultImageModel
        }
        let timeoutText =
            environment["TTDD_QWENCLOUD_TIMEOUT_SECONDS"]?
            .trimmingCharacters(in: .whitespacesAndNewlines)
        var timeout = defaultTimeoutSeconds
        if let timeoutText, !timeoutText.isEmpty {
            guard let parsed = TimeInterval(timeoutText), parsed > 0 else {
                throw QwenCloudGatewayError.invalidConfiguration(
                    "TTDD_QWENCLOUD_TIMEOUT_SECONDS must be a positive number")
            }
            timeout = parsed
        }
        return QwenCloudGatewayConfiguration(
            apiKey: key,
            openAIBaseURL: openAI,
            anthropicBaseURL: anthropic,
            model: model,
            embeddingModel: embeddingModel,
            imageModel: imageModel,
            timeoutSeconds: timeout)
    }

    private static func derivedAnthropicBase(from openAI: URL) -> URL {
        guard var components = URLComponents(url: openAI, resolvingAgainstBaseURL: false) else {
            return openAI
        }
        if components.path.hasSuffix("/compatible-mode/v1") {
            components.path =
                String(components.path.dropLast("/compatible-mode/v1".count)) + "/apps/anthropic"
            return components.url ?? openAI
        }
        return openAI
    }

    var modelCapabilities: OpenAIModelCapabilities {
        OpenAIModelCapabilities(
            vision: true, video: true, pdf: true, tools: true,
            reasoning: true, temperature: true,
            contextWindow: Self.cloudContextWindow)
    }
}

enum QwenCloudGatewayError: Error, Equatable, CustomStringConvertible {
    case invalidConfiguration(String)
    case invalidRequest(String)
    case unsupportedHostedTool(tool: String, surface: String)
    case transport(String)
    case responseTooLarge
    case missingResponse

    var description: String {
        switch self {
        case .invalidConfiguration(let detail):
            "Qwen Cloud gateway configuration error: \(detail)"
        case .invalidRequest(let detail):
            "Qwen Cloud gateway request error: \(detail)"
        case .unsupportedHostedTool(let tool, let surface):
            "hosted tool '\(tool)' is not supported by the Qwen Cloud \(surface) API; "
                + "use a supported interface or remove the tool"
        case .transport(let detail):
            "Qwen Cloud transport failed: \(detail)"
        case .responseTooLarge:
            "Qwen Cloud response exceeded the configured size limit"
        case .missingResponse:
            "Qwen Cloud returned no HTTP response"
        }
    }

    var errorCode: String {
        switch self {
        case .unsupportedHostedTool: return "unsupported_tool"
        case .invalidRequest: return "invalid_request"
        case .invalidConfiguration: return "provider_not_configured"
        case .transport, .responseTooLarge, .missingResponse: return "provider_error"
        }
    }
}

enum QwenCloudRouteKind: Equatable, Sendable {
    case responses
    case chatCompletions
    case anthropicMessages

    var pathComponents: [String] {
        switch self {
        case .responses: return ["responses"]
        case .chatCompletions: return ["chat", "completions"]
        case .anthropicMessages: return ["v1", "messages"]
        }
    }

    var surfaceName: String {
        switch self {
        case .responses: return "Responses"
        case .chatCompletions: return "Chat Completions"
        case .anthropicMessages: return "Anthropic Messages"
        }
    }
}

struct QwenCloudRoutePlan: Equatable, Sendable {
    let kind: QwenCloudRouteKind
    let body: Data
    let stream: Bool
}

/// Turns a TTDD request into a Qwen Cloud request when it uses a provider-managed
/// tool or names the configured cloud model. Function/custom tools remain normal
/// local tools unless the request also selects a hosted tool.
enum QwenCloudRoutePlanner {
    static let responsesHostedTools: Set<String> = [
        "web_extractor", "code_interpreter",
        "web_search_image", "image_search", "t2i_search", "i2i_search",
        "pdf_parsing", "mcp",
    ]
    static let chatHostedTools: Set<String> = [
        "web_search", "web_search_preview", "code_interpreter", "pdf_parsing",
        "web_extractor", "web_search_image", "image_search", "t2i_search",
        "i2i_search", "mcp", "file_search",
    ]

    static func plan(
        method: String, path: String, body: Data, cloudModel: String?
    ) throws -> QwenCloudRoutePlan? {
        guard method.uppercased() == "POST" else { return nil }
        let kind: QwenCloudRouteKind
        switch path {
        case "/v1/responses":
            kind = .responses
        case "/v1/chat/completions":
            kind = .chatCompletions
        case "/v1/messages":
            kind = .anthropicMessages
        default:
            return nil
        }
        guard let raw = try? JSONSerialization.jsonObject(with: body),
            var object = raw as? [String: Any]
        else { return nil }
        let requestModel = object["model"] as? String
        let modelMatchesCloud =
            cloudModel != nil && requestModel == cloudModel
        let triggered: Bool
        switch kind {
        case .responses:
            triggered = try rewriteResponses(
                &object, cloudModel: cloudModel)
        case .chatCompletions:
            triggered = try rewriteChat(
                &object, cloudModel: cloudModel)
        case .anthropicMessages:
            triggered = try rewriteAnthropic(
                &object, cloudModel: cloudModel)
        }
        guard triggered || modelMatchesCloud else { return nil }
        if let cloudModel { object["model"] = cloudModel }
        guard JSONSerialization.isValidJSONObject(object),
            let rewritten = try? JSONSerialization.data(
                withJSONObject: object, options: [.sortedKeys])
        else {
            throw QwenCloudGatewayError.invalidRequest(
                "request body cannot be represented as JSON")
        }
        return QwenCloudRoutePlan(
            kind: kind, body: rewritten,
            stream: object["stream"] as? Bool ?? false)
    }

    private static func rewriteResponses(
        _ object: inout [String: Any], cloudModel: String?
    ) throws -> Bool {
        guard let tools = object["tools"] as? [[String: Any]] else { return false }
        var triggered = false
        var rewritten: [[String: Any]] = []
        rewritten.reserveCapacity(tools.count)
        for var tool in tools {
            guard let type = tool["type"] as? String else {
                rewritten.append(tool)
                continue
            }
            switch type {
            case "t2i_search":
                tool["type"] = "web_search_image"
                rewritten.append(tool)
                triggered = true
            case "i2i_search":
                tool["type"] = "image_search"
                rewritten.append(tool)
                triggered = true
            case "web_search_preview":
                tool["type"] = "web_search"
                rewritten.append(tool)
            case "pdf_parsing":
                // Qwen Cloud parses input_file/document content directly; there
                // is no separate pdf_parsing tool type in its Responses API.
                triggered = true
            case let hosted where responsesHostedTools.contains(hosted):
                rewritten.append(tool)
                triggered = true
            default:
                rewritten.append(tool)
            }
        }
        guard triggered else { return false }
        if rewritten.isEmpty {
            object.removeValue(forKey: "tools")
        } else {
            object["tools"] = rewritten
        }
        return true
    }

    private static func rewriteChat(
        _ object: inout [String: Any], cloudModel: String?
    ) throws -> Bool {
        var triggered =
            (object["enable_search"] as? Bool == true)
            || (object["enable_code_interpreter"] as? Bool == true)
        guard let tools = object["tools"] as? [[String: Any]] else { return triggered }
        var rewritten: [[String: Any]] = []
        rewritten.reserveCapacity(tools.count)
        for tool in tools {
            guard let type = tool["type"] as? String else {
                rewritten.append(tool)
                continue
            }
            switch type {
            case "code_interpreter":
                object["enable_code_interpreter"] = true
                triggered = true
            case "web_search", "web_search_preview":
                object["enable_search"] = true
                triggered = true
            case "pdf_parsing":
                triggered = true
            case "web_extractor", "web_search_image", "image_search",
                "t2i_search", "i2i_search", "mcp", "file_search":
                throw QwenCloudGatewayError.unsupportedHostedTool(
                    tool: type, surface: "Chat Completions")
            default:
                rewritten.append(tool)
            }
        }
        guard triggered else { return false }
        if rewritten.isEmpty {
            object.removeValue(forKey: "tools")
        } else {
            object["tools"] = rewritten
        }
        return true
    }

    private static func rewriteAnthropic(
        _ object: inout [String: Any], cloudModel: String?
    ) throws -> Bool {
        guard let tools = object["tools"] as? [[String: Any]] else { return false }
        var triggered = false
        var needsBillingHeader = false
        var hasWebSearch = false
        var hasWebFetch = false
        var rewritten: [[String: Any]] = []
        rewritten.reserveCapacity(tools.count)
        for var tool in tools {
            guard let type = tool["type"] as? String else {
                rewritten.append(tool)
                continue
            }
            switch type {
            case "web_search", "web_search_20250305":
                tool["type"] = "web_search_20250305"
                rewritten.append(tool)
                triggered = true
                needsBillingHeader = true
                hasWebSearch = true
            case "web_fetch", "web_fetch_20250910":
                tool["type"] = "web_fetch_20250910"
                rewritten.append(tool)
                triggered = true
                needsBillingHeader = true
                hasWebFetch = true
            case "web_extractor":
                tool["type"] = "web_fetch_20250910"
                rewritten.append(tool)
                triggered = true
                needsBillingHeader = true
                hasWebFetch = true
            case "pdf_parsing":
                triggered = true
            case let hosted where hosted.hasPrefix("web_search_")
                || hosted.hasPrefix("web_fetch_"):
                rewritten.append(tool)
                triggered = true
            default:
                rewritten.append(tool)
            }
        }
        guard triggered else { return false }
        if hasWebFetch && !hasWebSearch {
            rewritten.append([
                "type": "web_search_20250305",
                "name": "web_search",
            ])
        }
        if needsBillingHeader {
            ensureAnthropicBillingHeader(&object)
        }
        if rewritten.isEmpty {
            object.removeValue(forKey: "tools")
        } else {
            object["tools"] = rewritten
        }
        return true
    }

    private static let anthropicBillingMarker =
        "x-anthropic-billing-header: cc_entrypoint=cli;"

    /// Qwen Cloud requires this client identifier in the Anthropic system
    /// content for server-side web search/web fetch; official clients send it,
    /// direct/proxied clients otherwise get no search effect.
    private static func ensureAnthropicBillingHeader(_ object: inout [String: Any]) {
        if let system = object["system"] as? String {
            guard !system.contains(anthropicBillingMarker) else { return }
            var blocks: [[String: Any]] = []
            if !system.isEmpty {
                blocks.append(["type": "text", "text": system])
            }
            blocks.append(["type": "text", "text": anthropicBillingMarker])
            object["system"] = blocks
            return
        }
        if var blocks = object["system"] as? [[String: Any]] {
            let alreadyPresent = blocks.contains { block in
                (block["text"] as? String)?.contains(anthropicBillingMarker) == true
            }
            guard !alreadyPresent else { return }
            blocks.append(["type": "text", "text": anthropicBillingMarker])
            object["system"] = blocks
            return
        }
        object["system"] = [["type": "text", "text": anthropicBillingMarker]]
    }
}

struct QwenCloudUpstreamResponse: Sendable {
    let statusCode: Int
    let statusText: String
    let contentType: String
    let body: Data
    let streamed: Bool
}

struct QwenCloudGateway: Sendable {
    typealias Send = @Sendable (
        URLRequest, Bool, ((Data) throws -> Void)?
    ) throws -> QwenCloudUpstreamResponse

    let configuration: QwenCloudGatewayConfiguration
    let send: Send

    init(
        configuration: QwenCloudGatewayConfiguration,
        send: Send? = nil
    ) {
        self.configuration = configuration
        self.send =
            send
            ?? { request, streaming, writer in
                try QwenCloudURLSessionTransport.send(
                    request, streaming: streaming, writer: writer,
                    maxBytes: configuration.maxResponseBytes,
                    timeoutSeconds: configuration.timeoutSeconds)
            }
    }

    func forward(
        _ plan: QwenCloudRoutePlan, writer: ((Data) throws -> Void)?
    ) throws -> OpenAIHTTPResponse {
        let baseURL =
            plan.kind == .anthropicMessages
            ? configuration.anthropicBaseURL
            : configuration.openAIBaseURL
        var url = baseURL
        for component in plan.kind.pathComponents {
            url.appendPathComponent(component)
        }
        var request = URLRequest(url: url, timeoutInterval: configuration.timeoutSeconds)
        request.httpMethod = "POST"
        request.httpBody = plan.body
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue(
            plan.stream ? "text/event-stream" : "application/json",
            forHTTPHeaderField: "Accept")
        if plan.kind == .anthropicMessages {
            request.setValue(configuration.apiKey, forHTTPHeaderField: "x-api-key")
            request.setValue("2023-06-01", forHTTPHeaderField: "anthropic-version")
        } else {
            request.setValue(
                "Bearer \(configuration.apiKey)", forHTTPHeaderField: "Authorization")
        }
        let upstream: QwenCloudUpstreamResponse
        do {
            upstream = try send(request, plan.stream, plan.stream ? writer : nil)
        } catch let error as QwenCloudGatewayError {
            throw error
        } catch {
            throw QwenCloudGatewayError.transport(error.localizedDescription)
        }
        return OpenAIHTTPResponse(
            statusCode: upstream.statusCode, statusText: upstream.statusText,
            contentType: upstream.contentType, body: upstream.body)
    }

    /// Forwards a non-streaming OpenAI-compatible provider endpoint (images,
    /// embeddings) under the configured Qwen Cloud OpenAI base URL.
    func forwardProvider(
        pathComponents: [String], body: Data
    ) throws -> OpenAIHTTPResponse {
        var url = configuration.openAIBaseURL
        for component in pathComponents {
            url.appendPathComponent(component)
        }
        var request = URLRequest(url: url, timeoutInterval: configuration.timeoutSeconds)
        request.httpMethod = "POST"
        request.httpBody = body
        request.setValue("application/json", forHTTPHeaderField: "Content-Type")
        request.setValue("application/json", forHTTPHeaderField: "Accept")
        request.setValue(
            "Bearer \(configuration.apiKey)", forHTTPHeaderField: "Authorization")
        let upstream: QwenCloudUpstreamResponse
        do {
            upstream = try send(request, false, nil)
        } catch let error as QwenCloudGatewayError {
            throw error
        } catch {
            throw QwenCloudGatewayError.transport(error.localizedDescription)
        }
        return OpenAIHTTPResponse(
            statusCode: upstream.statusCode, statusText: upstream.statusText,
            contentType: upstream.contentType, body: upstream.body)
    }

    /// Runs Qwen Cloud's hosted web search and returns the answer text plus any
    /// message annotations carrying source URLs.
    func webSearch(query: String) throws -> (answer: String, sources: [[String: Any]]) {
        guard
            let body = try? JSONSerialization.data(
                withJSONObject: [
                    "model": configuration.model, "input": query,
                    "tools": [["type": "web_search"]], "store": false
                ], options: [.sortedKeys])
        else {
            throw QwenCloudGatewayError.invalidRequest(
                "unable to encode web search input")
        }
        let response = try forwardProvider(
            pathComponents: ["responses"], body: body)
        guard (200..<300).contains(response.statusCode) else {
            let detail = String(data: response.body, encoding: .utf8) ?? "unknown error"
            throw QwenCloudGatewayError.invalidRequest(
                "web search request failed: \(detail)")
        }
        guard let object = try? JSONSerialization.jsonObject(with: response.body)
            as? [String: Any],
            let output = object["output"] as? [[String: Any]]
        else {
            throw QwenCloudGatewayError.invalidRequest("invalid web search response")
        }
        var answer = ""
        var sources: [[String: Any]] = []
        for item in output {
            if (item["type"] as? String) == "web_search_call",
                let action = item["action"] as? [String: Any],
                let actionSources = action["sources"] as? [[String: Any]]
            {
                sources.append(contentsOf: actionSources)
            }
            guard (item["type"] as? String) == "message" else { continue }
            let content = item["content"] as? [[String: Any]] ?? []
            for block in content {
                if let text = block["text"] as? String { answer += text }
                if let annotations = block["annotations"] as? [[String: Any]] {
                    sources.append(contentsOf: annotations)
                }
            }
        }
        guard !answer.isEmpty else {
            throw QwenCloudGatewayError.invalidRequest(
                "web search produced no answer")
        }
        return (answer, sources)
    }

    /// Calls Qwen Cloud's OpenAI-compatible embeddings endpoint in bounded
    /// batches (DashScope / OpenAI-compatible embedding providers cap batch sizes)
    /// and returns vectors in the exact order of the supplied input strings.
    func embed(inputs: [String]) throws -> [[Float]] {
        guard !inputs.isEmpty else { return [] }
        let maxTotalInputs = max(
            1,
            Int(ProcessInfo.processInfo.environment["TTDD_CLOUD_MAX_EMBED_INPUTS"] ?? "")
                ?? OpenAIVectorStoreStore.defaultMaxChunksPerFile)
        guard inputs.count <= maxTotalInputs else {
            throw QwenCloudGatewayError.invalidRequest(
                "embedding request count (\(inputs.count)) exceeds maximum of \(maxTotalInputs)")
        }
        let batchSize = 25
        var allVectors: [[Float]] = []
        allVectors.reserveCapacity(inputs.count)
        var start = 0
        while start < inputs.count {
            let end = min(start + batchSize, inputs.count)
            let batch = Array(inputs[start..<end])
            guard
                let body = try? JSONSerialization.data(
                    withJSONObject: [
                        "model": configuration.embeddingModel, "input": batch
                    ], options: [.sortedKeys])
            else {
                throw QwenCloudGatewayError.invalidRequest(
                    "unable to encode embedding input")
            }
            let response = try forwardProvider(
                pathComponents: ["embeddings"], body: body)
            guard (200..<300).contains(response.statusCode) else {
                let detail = String(data: response.body, encoding: .utf8) ?? "unknown error"
                throw QwenCloudGatewayError.invalidRequest(
                    "embeddings request failed: \(detail)")
            }
            guard let object = try? JSONSerialization.jsonObject(with: response.body)
                as? [String: Any],
                let data = object["data"] as? [[String: Any]]
            else {
                throw QwenCloudGatewayError.invalidRequest(
                    "invalid embeddings response")
            }
            let ordered = data.sorted {
                ($0["index"] as? Int ?? 0) < ($1["index"] as? Int ?? 0)
            }
            let vectors = ordered.compactMap { entry -> [Float]? in
                guard let raw = entry["embedding"] as? [Any] else { return nil }
                let values = raw.compactMap { ($0 as? NSNumber).map { Float(truncating: $0) } }
                return values.count == raw.count ? values : nil
            }
            guard vectors.count == batch.count else {
                throw QwenCloudGatewayError.invalidRequest(
                    "embeddings response count mismatch")
            }
            allVectors.append(contentsOf: vectors)
            start = end
        }
        return allVectors
    }

}
