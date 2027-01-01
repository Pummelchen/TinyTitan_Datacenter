import Darwin
import Foundation
import Core
import Runtime

public enum OpenAIServerError: Error, Equatable, Sendable {
    case invalidRequest(String)
    case payloadTooLarge(Int)
    case notReady
    case socketFailed(String, Int32)
    case readTimeout
    case stopped
    case cancelled
    case stalled
}

/// One cancellable OpenAI request. The HTTP server installs the current token
/// in the request thread; the model-generation closure reads it and registers
/// the transport abort handler. A disconnected client can then cancel the
/// in-flight prefill/decode instead of leaving the single generation slot
/// wedged until the model finishes work nobody is waiting for.
public final class OpenAIGenerationCancellation: @unchecked Sendable {
    private static let threadKey = "ttdd.openai.generationCancellation"
    private let lock = NSLock()
    private var cancelled = false
    private var cancelHandler: (() -> Void)?

    public init() {}

    public var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }

    public func setCancelHandler(_ handler: @escaping () -> Void) {
        lock.lock()
        if cancelled {
            lock.unlock()
            handler()
            return
        }
        cancelHandler = handler
        lock.unlock()
    }

    public func clearCancelHandler() {
        lock.lock()
        cancelHandler = nil
        lock.unlock()
    }

    public func cancel() {
        lock.lock()
        if cancelled {
            lock.unlock()
            return
        }
        cancelled = true
        let handler = cancelHandler
        lock.unlock()
        handler?()
    }

    public static var current: OpenAIGenerationCancellation? {
        Thread.current.threadDictionary.object(forKey: threadKey as NSString)
            as? OpenAIGenerationCancellation
    }

    static func setCurrent(_ cancellation: OpenAIGenerationCancellation?) {
        let dictionary = Thread.current.threadDictionary
        if let cancellation {
            dictionary.setObject(cancellation, forKey: threadKey as NSString)
        } else {
            dictionary.removeObject(forKey: threadKey as NSString)
        }
    }
}

public enum OpenAIFinishReason: String, Codable, Equatable, Sendable {
    case stop
    case length
    /// The model asked for one or more tools instead of answering.
    case toolCalls = "tool_calls"
    /// Legacy OpenAI `functions` / `function_call` response.
    case functionCall = "function_call"
}

/// One alternative token and its log probability.
public struct OpenAITopLogprob: Equatable, Sendable {
    public let token: String
    public let logprob: Double

    public init(token: String, logprob: Double) {
        self.token = token
        self.logprob = logprob
    }
}

/// Per-token log probability, aligned with the generated stream.
public struct OpenAITokenLogprob: Equatable, Sendable {
    public let token: String
    public let logprob: Double
    public let top: [OpenAITopLogprob]

    public init(token: String, logprob: Double, top: [OpenAITopLogprob]) {
        self.token = token
        self.logprob = logprob
        self.top = top
    }
}

/// One generated token delta with the log probability when the request asked
/// for it. The HTTP service supplies the log-probability path; tests and
/// deterministic callers that do not need streaming logprobs may omit it.
public struct OpenAIGeneratedDelta: Equatable, Sendable {
    public let text: String
    public let logprob: OpenAITokenLogprob?

    public init(text: String, logprob: OpenAITokenLogprob? = nil) {
        self.text = text
        self.logprob = logprob
    }
}

public struct OpenAIGenerationResult: Equatable, Sendable {
    public let text: String
    public let promptTokens: Int
    public let completionTokens: Int
    public let finishReason: OpenAIFinishReason
    /// Only when the request asked for logprobs and the engine captured them.
    public let tokenLogprobs: [OpenAITokenLogprob]?
    /// Prompt tokens restored from the local prefix cache for this generation.
    public let cacheReadTokens: Int
    /// Prompt tokens written into the local prefix cache for this generation.
    public let cacheWriteTokens: Int

    public init(
        text: String,
        promptTokens: Int,
        completionTokens: Int,
        finishReason: OpenAIFinishReason,
        tokenLogprobs: [OpenAITokenLogprob]? = nil,
        cacheReadTokens: Int = 0,
        cacheWriteTokens: Int = 0
    ) {
        self.text = text
        self.promptTokens = promptTokens
        self.completionTokens = completionTokens
        self.finishReason = finishReason
        self.tokenLogprobs = tokenLogprobs
        self.cacheReadTokens = cacheReadTokens
        self.cacheWriteTokens = cacheWriteTokens
    }
}

/// The model identity this server advertises.
///
/// The install directory and package names still say `-hybrid`; the public model
/// ID does not. The previous ID stays accepted so existing clients keep working.
public enum OpenAIModelIdentity {
    public static let current = "qwen3.8-flash-next"
    public static let legacy = "qwen3.8-flash-next-hybrid"

    /// Whether a request may name this server's model.
    public static func accepts(_ requested: String, configured: String) -> Bool {
        requested == configured || (configured == current && requested == legacy)
    }
}

public struct OpenAIModelCapabilities: Codable, Equatable, Sendable {
    public let vision: Bool
    public let video: Bool
    public let pdf: Bool
    public let tools: Bool
    public let reasoning: Bool
    /// Canonical reasoning/thinking modes accepted by the model URL API.
    public let reasoningEfforts: [String]?
    /// Sampling is supported: `temperature`/`top_p`/`top_k` reach the decoder.
    public let temperature: Bool
    /// Server-sent events are always available; the flag is advertised because
    /// clients read it from `/v1/models` before choosing a transport.
    public let streaming: Bool
    public let contextWindow: Int

    public init(
        vision: Bool = false, video: Bool = false, pdf: Bool = false,
        tools: Bool = false, reasoning: Bool = false,
        reasoningEfforts: [String]? = nil,
        temperature: Bool = false,
        streaming: Bool = true, contextWindow: Int
    ) {
        self.vision = vision
        self.video = video
        self.pdf = pdf
        self.tools = tools
        self.reasoning = reasoning
        self.reasoningEfforts = reasoningEfforts
        self.temperature = temperature
        self.streaming = streaming
        self.contextWindow = contextWindow
    }

    public static func textOnly(contextWindow: Int) -> OpenAIModelCapabilities {
        OpenAIModelCapabilities(contextWindow: contextWindow)
    }

    /// Modalities a client may send, in wire order.
    public var inputModalities: [String] {
        var modalities = ["text"]
        if vision { modalities.append("image") }
        if pdf { modalities.append("pdf") }
        if video { modalities.append("video") }
        return modalities
    }

    public var isMultimodal: Bool { vision || video || pdf }
}

public struct OpenAIModelInfo: Codable, Equatable, Sendable {
    public struct Architecture: Codable, Equatable, Sendable {
        public let inputModalities: [String]
        public let outputModalities: [String]
        /// llama.cpp's single-string form, e.g. `text+image+pdf+video->text`.
        public let modality: String

        enum CodingKeys: String, CodingKey {
            case inputModalities = "input_modalities"
            case outputModalities = "output_modalities"
            case modality
        }

        public init(_ capabilities: OpenAIModelCapabilities) {
            self.inputModalities = capabilities.inputModalities
            self.outputModalities = ["text"]
            self.modality = capabilities.inputModalities.joined(separator: "+") + "->text"
        }
    }

    public struct Capabilities: Codable, Equatable, Sendable {
        public let vision: Bool
        public let video: Bool
        public let pdf: Bool
        public let tools: Bool
        public let reasoning: Bool
        public let reasoningEfforts: [String]?
        public let temperature: Bool
        public let streaming: Bool

        enum CodingKeys: String, CodingKey {
            case vision, video, pdf, tools, reasoning, temperature, streaming
            case reasoningEfforts = "reasoning_efforts"
        }

        public init(_ capabilities: OpenAIModelCapabilities) {
            self.vision = capabilities.vision
            self.video = capabilities.video
            self.pdf = capabilities.pdf
            self.tools = capabilities.tools
            self.reasoning = capabilities.reasoning
            self.reasoningEfforts = capabilities.reasoningEfforts
            self.temperature = capabilities.temperature
            self.streaming = capabilities.streaming
        }
    }

    public struct Meta: Codable, Equatable, Sendable {
        public let nCtx: Int
        public let multimodal: Bool

        enum CodingKeys: String, CodingKey {
            case nCtx = "n_ctx"
            case multimodal
        }

        public init(_ capabilities: OpenAIModelCapabilities) {
            self.nCtx = capabilities.contextWindow
            self.multimodal = capabilities.isMultimodal
        }
    }

    public let id: String
    public let object: String
    public let created: Int
    public let ownedBy: String
    public let contextLength: Int?
    public let maxModelLen: Int?
    public let architecture: Architecture?
    public let capabilities: Capabilities?
    public let meta: Meta?
    /// The bare list, for clients that read it at the top level.
    public let inputModalities: [String]?
    /// Always null here: this deployment has no planned shutdown.
    public let shutdownDate: String?

    enum CodingKeys: String, CodingKey {
        case id, object, created, architecture, capabilities, meta
        case ownedBy = "owned_by"
        case contextLength = "context_length"
        case maxModelLen = "max_model_len"
        case inputModalities = "input_modalities"
        case shutdownDate = "shutdown_date"
    }

    public init(
        id: String = OpenAIModelIdentity.current,
        object: String = "model",
        created: Int = Int(Date().timeIntervalSince1970),
        ownedBy: String = "ttdd",
        modelCapabilities: OpenAIModelCapabilities? = nil
    ) {
        self.id = id
        self.object = object
        self.created = created
        self.ownedBy = ownedBy
        self.contextLength = modelCapabilities?.contextWindow
        self.maxModelLen = modelCapabilities?.contextWindow
        self.architecture = modelCapabilities.map(Architecture.init)
        self.capabilities = modelCapabilities.map(Capabilities.init)
        self.meta = modelCapabilities.map(Meta.init)
        self.inputModalities = modelCapabilities?.inputModalities
        self.shutdownDate = nil
    }

    /// Explicit nulls: OpenAI always returns `shutdown_date` and the optional
    /// architecture/capability blocks, so clients can read the keys.
    public func encode(to encoder: any Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(id, forKey: .id)
        try container.encode(object, forKey: .object)
        try container.encode(created, forKey: .created)
        try container.encode(ownedBy, forKey: .ownedBy)
        try container.encode(contextLength, forKey: .contextLength)
        try container.encode(maxModelLen, forKey: .maxModelLen)
        try container.encode(architecture, forKey: .architecture)
        try container.encode(capabilities, forKey: .capabilities)
        try container.encode(meta, forKey: .meta)
        try container.encode(inputModalities, forKey: .inputModalities)
        try container.encode(shutdownDate, forKey: .shutdownDate)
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

public enum OpenAIMediaAttachment: Equatable, Sendable {
    case image(Data)
    case video(Data)
    case pdf(Data)
}

public struct OpenAIChatMessage: Codable, Equatable, Sendable {
    public let role: String
    public let content: String
    public let attachments: [OpenAIMediaAttachment]
    /// Prior assistant reasoning, when the client preserves it. The Qwen chat
    /// template renders it back inside `<think>…</think>`.
    public let reasoningContent: String?
    /// Tool calls a prior assistant turn made (arguments parsed to an object).
    public let toolCalls: [SendableJSON]?
    /// The call a `tool` message answers.
    public let toolCallID: String?
    /// Legacy OpenAI `function` role name.
    public let name: String?
    /// Legacy OpenAI assistant `function_call` object.
    public let functionCall: SendableJSON?

    public init(
        role: String, content: String, attachments: [OpenAIMediaAttachment] = [],
        reasoningContent: String? = nil, toolCalls: [SendableJSON]? = nil,
        toolCallID: String? = nil, name: String? = nil, functionCall: SendableJSON? = nil
    ) {
        self.role = role
        self.content = content
        self.attachments = attachments
        self.reasoningContent = reasoningContent
        self.toolCalls = Self.normalizedToolCalls(toolCalls)
        self.toolCallID = toolCallID
        self.name = name
        self.functionCall = functionCall
    }

    /// OpenAI history carries `function.arguments` as a JSON string, while the
    /// Qwen chat template iterates it with `|items` and therefore needs an
    /// object. Parsing here keeps prior tool calls from rendering with empty
    /// parameter lists (which trains the model to emit `{}` arguments).
    private static func normalizedToolCalls(
        _ calls: [SendableJSON]?
    ) -> [SendableJSON]? {
        guard let calls else { return nil }
        return calls.map { call in
            guard case .object(var object) = call else { return call }
            if case .string(let type)? = object["type"], type == "custom" {
                let custom: [String: SendableJSON]
                if case .object(let nested)? = object["custom"] {
                    custom = nested
                } else {
                    custom = object
                }
                if case .string(let name)? = custom["name"], !name.isEmpty {
                    let input: SendableJSON
                    if case .string(let raw)? = custom["input"] {
                        input = .string(raw)
                    } else {
                        input = .string("")
                    }
                    object.removeValue(forKey: "custom")
                    object["type"] = .string("function")
                    object["function"] = .object([
                        "name": .string(name),
                        "arguments": .object(["input": input])
                    ])
                    return .object(object)
                }
            }
            if case .object(var function)? = object["function"] {
                function["arguments"] = Self.normalizedArguments(function["arguments"])
                object["function"] = .object(function)
            } else {
                object["arguments"] = Self.normalizedArguments(object["arguments"])
            }
            return .object(object)
        }
    }

    private static func normalizedArguments(_ value: SendableJSON?) -> SendableJSON? {
        guard let value else { return nil }
        if case .string(let text) = value,
            let parsed = SendableJSON.parse(text),
            case .object = parsed
        {
            return parsed
        }
        return value
    }

    private enum CodingKeys: String, CodingKey {
        case role, content
        case reasoningContent = "reasoning_content"
        case reasoning
        case toolCalls = "tool_calls"
        case toolCallID = "tool_call_id"
        case name
        case functionCall = "function_call"
    }

    private struct ContentPart: Decodable {
        struct URLBox: Decodable { let url: String }
        struct FileBox: Decodable {
            let file_data: String?
            let data: String?
            let filename: String?
            let mime_type: String?
            let mediaType: String?
        }
        let type: String
        let text: String?
        let image_url: URLBox?
        let video_url: URLBox?
        let file: FileBox?
        let file_data: String?
        let url: String?
        // AI SDK file parts put these at the part level:
        // {"type":"file","mediaType":"video/mp4","data":"<base64>","filename":"..."}
        let mediaType: String?
        let mimeType: String?
        let data: String?
        let filename: String?
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        self.role = try container.decode(String.self, forKey: .role)
        let reasoningContent = try? container.decodeIfPresent(
            String.self, forKey: .reasoningContent)
        let reasoningAlias = try? container.decodeIfPresent(
            String.self, forKey: .reasoning)
        self.reasoningContent = reasoningContent ?? reasoningAlias
        self.toolCalls = Self.normalizedToolCalls(
            try? container.decodeIfPresent([SendableJSON].self, forKey: .toolCalls))
        self.toolCallID = try? container.decodeIfPresent(
            String.self, forKey: .toolCallID)
        self.name = try? container.decodeIfPresent(String.self, forKey: .name)
        self.functionCall = try? container.decodeIfPresent(
            SendableJSON.self, forKey: .functionCall)
        if let str = try? container.decode(String.self, forKey: .content) {
            self.content = str
            self.attachments = []
            return
        }
        if let parts = try? container.decode([ContentPart].self, forKey: .content) {
            var pieces: [String] = []
            var media: [OpenAIMediaAttachment] = []
            let trace = ProcessInfo.processInfo.environment["TTDD_OPENAI_TRACE_PARTS"] == "1"
            for part in parts {
                if trace {
                    let mime = part.file?.mime_type ?? part.file?.mediaType ?? ""
                    let length = (part.file?.file_data ?? part.file?.data ?? part.url ?? "").count
                    FileHandle.standardError.write(
                        Data(
                            "media-part type=\(part.type) mime=\(mime) chars=\(length)\n".utf8))
                }
                switch part.type {
                case "text", "input_text":
                    if let t = part.text { pieces.append(t) }
                case "image_url", "input_image":
                    if let raw = part.image_url?.url ?? part.url {
                        let (mime, data) = try Self.decodeMediaPayload(raw, defaultMime: "image/png")
                        guard let category = Self.mimeCategory(mime) else {
                            throw DecodingError.dataCorrupted(
                                .init(
                                    codingPath: [CodingKeys.content],
                                    debugDescription:
                                        "unsupported image media type; send an image or PDF"))
                        }
                        switch category {
                        case "image":
                            media.append(.image(data))
                        case "pdf":
                            media.append(.pdf(data))
                        default:
                            throw DecodingError.dataCorrupted(
                                .init(
                                    codingPath: [CodingKeys.content],
                                    debugDescription:
                                        "unsupported image media type; send an image or PDF"))
                        }
                        pieces.append("<|vision_start|><|image_pad|><|vision_end|>")
                    } else {
                        throw DecodingError.dataCorrupted(
                            .init(
                                codingPath: [CodingKeys.content],
                                debugDescription: "image part is missing image_url"))
                    }
                case "video_url", "input_video":
                    if let raw = part.video_url?.url ?? part.url {
                        let (mime, data) = try Self.decodeMediaPayload(raw, defaultMime: "video/mp4")
                        guard Self.mimeCategory(mime) == "video" else {
                            throw DecodingError.dataCorrupted(
                                .init(
                                    codingPath: [CodingKeys.content],
                                    debugDescription: "unsupported video media type"))
                        }
                        media.append(.video(data))
                        pieces.append("<|vision_start|><|video_pad|><|vision_end|>")
                    } else {
                        throw DecodingError.dataCorrupted(
                            .init(
                                codingPath: [CodingKeys.content],
                                debugDescription: "video part is missing video_url"))
                    }
                case "file", "input_file":
                    if let raw = part.file?.file_data ?? part.file?.data
                        ?? part.file_data ?? part.data ?? part.url
                    {
                        let defaultMime =
                            part.file?.mime_type
                            ?? part.file?.mediaType
                            ?? part.mediaType ?? part.mimeType
                            ?? "application/pdf"
                        let (mime, data) = try Self.decodeMediaPayload(raw, defaultMime: defaultMime)
                        guard let category = Self.mimeCategory(mime) else {
                            throw DecodingError.dataCorrupted(
                                .init(
                                    codingPath: [CodingKeys.content],
                                    debugDescription:
                                        "unsupported file media type; send an image, PDF, or video"))
                        }
                        switch category {
                        case "video":
                            media.append(.video(data))
                            pieces.append("<|vision_start|><|video_pad|><|vision_end|>")
                        case "image":
                            media.append(.image(data))
                            pieces.append("<|vision_start|><|image_pad|><|vision_end|>")
                        default:
                            media.append(.pdf(data))
                            pieces.append("<|vision_start|><|image_pad|><|vision_end|>")
                        }
                    } else {
                        throw DecodingError.dataCorrupted(
                            .init(
                                codingPath: [CodingKeys.content],
                                debugDescription: "file part is missing media data"))
                    }
                case "input_audio", "audio_url", "input_audio_url":
                    throw DecodingError.dataCorrupted(
                        .init(
                            codingPath: [CodingKeys.content],
                            debugDescription:
                                "audio input is not supported by this model; send text, image, PDF, or video"))
                default:
                    if let t = part.text { pieces.append(t) }
                }
            }
            self.content = pieces.joined()
            self.attachments = media
            return
        }
        self.content = ""
        self.attachments = []
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(role, forKey: .role)
        try container.encode(content, forKey: .content)
        try container.encodeIfPresent(name, forKey: .name)
        try container.encodeIfPresent(functionCall, forKey: .functionCall)
    }

    private static func mimeCategory(_ mime: String) -> String? {
        let normalized = mime.lowercased().split(separator: ";").first.map(String.init) ?? ""
        if normalized.hasPrefix("image/") { return "image" }
        if normalized.hasPrefix("video/") { return "video" }
        if normalized.contains("pdf") { return "pdf" }
        return nil
    }

    private static func decodeBase64(_ raw: String) -> Data? {
        let stripped = raw.components(separatedBy: .whitespacesAndNewlines).joined()
        guard !stripped.isEmpty else { return nil }
        return Data(base64Encoded: stripped)
    }

    private static func decodeMediaPayload(_ raw: String, defaultMime: String) throws -> (mime: String, data: Data) {
        if raw.hasPrefix("data:"), let comma = raw.firstIndex(of: ",") {
            let meta = String(raw[raw.index(raw.startIndex, offsetBy: 5)..<comma]).lowercased()
            let mime = meta.split(separator: ";").first.map(String.init) ?? defaultMime
            let b64 = String(raw[raw.index(after: comma)...])
            guard let decoded = decodeBase64(b64), !decoded.isEmpty else {
                throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "invalid base64 media data URL"))
            }
            return (mime, decoded)
        }
        if raw.contains("://") {
            do {
                let fetched = try RemoteMediaFetcher.fetch(raw, defaultMime: defaultMime)
                guard !fetched.data.isEmpty else {
                    throw DecodingError.dataCorrupted(
                        .init(codingPath: [], debugDescription: "remote media is empty"))
                }
                return (fetched.mime, fetched.data)
            } catch let error as DecodingError {
                throw error
            } catch {
                throw DecodingError.dataCorrupted(
                    .init(
                        codingPath: [],
                        debugDescription: String(describing: error)))
            }
        }
        if let decoded = decodeBase64(raw), !decoded.isEmpty {
            return (defaultMime, decoded)
        }
        throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "unsupported media URL (expected data: base64 URL)"))
    }
}

/// `stop` is a string or up to four strings in the OpenAI schema.
public enum OpenAIStopSequence: Equatable, Sendable {
    case one(String)
    case many([String])

    public var sequences: [String] {
        switch self {
        case .one(let value): value.isEmpty ? [] : [value]
        case .many(let values): values.filter { !$0.isEmpty }
        }
    }
}

extension OpenAIStopSequence: Codable {
    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(String.self) {
            self = .one(value)
            return
        }
        self = .many(try container.decode([String].self))
    }

    public func encode(to encoder: any Swift.Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .one(let value): try container.encode(value)
        case .many(let values): try container.encode(values)
        }
    }
}

/// `stream_options.include_usage`; the schema's default is `false`.
public struct OpenAIStreamOptions: Codable, Equatable, Sendable {
    public let includeUsage: Bool?

    enum CodingKeys: String, CodingKey {
        case includeUsage = "include_usage"
    }

    public init(includeUsage: Bool? = nil) {
        self.includeUsage = includeUsage
    }
}

/// `{"type":"text"}`, `{"type":"json_object"}` or a named `json_schema`.
public struct OpenAIJSONSchema: Codable, Equatable, Sendable {
    public let name: String?
    public let description: String?
    public let schema: SendableJSON?
    public let strict: Bool?

    public init(
        name: String? = nil, description: String? = nil,
        schema: SendableJSON? = nil, strict: Bool? = nil
    ) {
        self.name = name
        self.description = description
        self.schema = schema
        self.strict = strict
    }
}

public struct OpenAIResponseFormat: Codable, Equatable, Sendable {
    public let type: String?
    public let jsonSchema: OpenAIJSONSchema?

    enum CodingKeys: String, CodingKey {
        case type
        case jsonSchema = "json_schema"
    }

    public init(type: String? = nil, jsonSchema: OpenAIJSONSchema? = nil) {
        self.type = type
        self.jsonSchema = jsonSchema
    }
}

public struct OpenAIChatCompletionRequest: Codable, Equatable, Sendable {
    public let model: String
    public let messages: [OpenAIChatMessage]
    public let maxTokens: Int?
    public let stream: Bool?
    /// Template knob: Qwen 3.8 uses `xhigh`/`medium`/`low`; Qwen 4 uses
    /// `xhigh`/`high`/`low`/`off`.
    public let reasoningEffort: String?
    /// Template knob: `false` renders a prompt without the scratchpad.
    public let enableThinking: Bool?
    /// Qwen4 template knob: keep prior assistant reasoning in history.
    public let preserveThinking: Bool?
    /// vLLM-style passthrough for any other `chat_template.jinja` variable.
    public let chatTemplateKwargs: [String: ChatTemplateValue]?
    public let temperature: Float?
    public let topP: Float?
    public let topK: Int?
    public let minP: Float?
    public let presencePenalty: Float?
    public let repetitionPenalty: Float?
    public let frequencyPenalty: Float?
    public let logitBias: [String: Float]?
    public let maxCompletionTokens: Int?
    public let stop: OpenAIStopSequence?
    public let n: Int?
    public let streamOptions: OpenAIStreamOptions?
    public let responseFormat: OpenAIResponseFormat?
    public let tools: [SendableJSON]?
    public let toolChoice: SendableJSON?
    public let parallelToolCalls: Bool?
    /// Deprecated OpenAI `functions` and `function_call` request surface.
    public let functions: [SendableJSON]?
    public let functionCall: SendableJSON?
    public let logprobs: Bool?
    public let topLogprobs: Int?
    public let seed: Int?
    public let store: Bool?

    enum CodingKeys: String, CodingKey {
        case model, messages, stream, temperature, seed, stop, n, tools, functions, logprobs
        case store
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case reasoningEffort = "reasoning_effort"
        case enableThinking = "enable_thinking"
        case preserveThinking = "preserve_thinking"
        case chatTemplateKwargs = "chat_template_kwargs"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case presencePenalty = "presence_penalty"
        case repetitionPenalty = "repetition_penalty"
        case frequencyPenalty = "frequency_penalty"
        case logitBias = "logit_bias"
        case streamOptions = "stream_options"
        case responseFormat = "response_format"
        case toolChoice = "tool_choice"
        case parallelToolCalls = "parallel_tool_calls"
        case functionCall = "function_call"
        case topLogprobs = "top_logprobs"
    }

    public init(
        model: String,
        messages: [OpenAIChatMessage],
        maxTokens: Int?,
        stream: Bool?,
        reasoningEffort: String? = nil,
        enableThinking: Bool? = nil,
        preserveThinking: Bool? = nil,
        chatTemplateKwargs: [String: ChatTemplateValue]? = nil,
        temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil,
        minP: Float? = nil, presencePenalty: Float? = nil, repetitionPenalty: Float? = nil,
        frequencyPenalty: Float? = nil, logitBias: [String: Float]? = nil,
        maxCompletionTokens: Int? = nil, stop: OpenAIStopSequence? = nil, n: Int? = nil,
        streamOptions: OpenAIStreamOptions? = nil, responseFormat: OpenAIResponseFormat? = nil,
        tools: [SendableJSON]? = nil, toolChoice: SendableJSON? = nil,
        parallelToolCalls: Bool? = nil, functions: [SendableJSON]? = nil,
        functionCall: SendableJSON? = nil, logprobs: Bool? = nil, topLogprobs: Int? = nil,
        seed: Int? = nil, store: Bool? = nil
    ) {
        self.model = model
        self.messages = messages
        self.maxTokens = maxTokens
        self.stream = stream
        self.reasoningEffort = reasoningEffort
        self.enableThinking = enableThinking
        self.preserveThinking = preserveThinking
        self.chatTemplateKwargs = chatTemplateKwargs
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.presencePenalty = presencePenalty
        self.repetitionPenalty = repetitionPenalty
        self.frequencyPenalty = frequencyPenalty
        self.logitBias = logitBias
        self.maxCompletionTokens = maxCompletionTokens
        self.stop = stop
        self.n = n
        self.streamOptions = streamOptions
        self.responseFormat = responseFormat
        self.tools = tools
        self.toolChoice = toolChoice
        self.parallelToolCalls = parallelToolCalls
        self.functions = functions
        self.functionCall = functionCall
        self.logprobs = logprobs
        self.topLogprobs = topLogprobs
        self.seed = seed
        self.store = store
    }

    /// Template variables for this request. `preserve_thinking` defaults on —
    /// the model card's default — so prior assistant reasoning is rendered back
    /// into the prompt instead of being dropped. A top-level
    /// `preserve_thinking` or `chat_template_kwargs` can turn it off.
    public var templateOptions: ChatTemplateOptions {
        var options = ChatTemplateOptions(
            enableThinking: enableThinking, reasoningEffort: reasoningEffort,
            preserveThinking: preserveThinking ?? true)
        if let chatTemplateKwargs {
            options.merge(kwargs: chatTemplateKwargs)
        }
        return options
    }
}

public struct OpenAICompletionRequest: Codable, Equatable, Sendable {
    public let model: String
    public let prompt: String
    public let maxTokens: Int?
    public let stream: Bool?
    public let temperature: Float?
    public let topP: Float?
    public let topK: Int?
    public let minP: Float?
    public let presencePenalty: Float?
    public let repetitionPenalty: Float?
    public let frequencyPenalty: Float?
    public let logitBias: [String: Float]?
    public let maxCompletionTokens: Int?
    public let stop: OpenAIStopSequence?
    public let n: Int?
    public let streamOptions: OpenAIStreamOptions?
    public let logprobs: Int?
    public let seed: Int?

    enum CodingKeys: String, CodingKey {
        case model, prompt, stream, temperature, seed, stop, n, logprobs
        case maxTokens = "max_tokens"
        case maxCompletionTokens = "max_completion_tokens"
        case topP = "top_p"
        case topK = "top_k"
        case minP = "min_p"
        case presencePenalty = "presence_penalty"
        case repetitionPenalty = "repetition_penalty"
        case frequencyPenalty = "frequency_penalty"
        case logitBias = "logit_bias"
        case streamOptions = "stream_options"
    }

    public init(
        model: String, prompt: String, maxTokens: Int?, stream: Bool?,
        temperature: Float? = nil, topP: Float? = nil, topK: Int? = nil,
        minP: Float? = nil, presencePenalty: Float? = nil, repetitionPenalty: Float? = nil,
        frequencyPenalty: Float? = nil, logitBias: [String: Float]? = nil,
        maxCompletionTokens: Int? = nil, stop: OpenAIStopSequence? = nil, n: Int? = nil,
        streamOptions: OpenAIStreamOptions? = nil, logprobs: Int? = nil,
        seed: Int? = nil
    ) {
        self.model = model
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.stream = stream
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.presencePenalty = presencePenalty
        self.repetitionPenalty = repetitionPenalty
        self.frequencyPenalty = frequencyPenalty
        self.logitBias = logitBias
        self.maxCompletionTokens = maxCompletionTokens
        self.stop = stop
        self.n = n
        self.streamOptions = streamOptions
        self.logprobs = logprobs
        self.seed = seed
    }
}

extension String {
    var containsHTTPLineBreak: Bool { utf8.contains(13) || utf8.contains(10) }
    var routePath: String { String(prefix { $0 != "?" }) }
}

public struct OpenAIHTTPResponse: Equatable, Sendable {
    public let statusCode: Int
    public let statusText: String
    public let contentType: String
    public let body: Data

    public init(statusCode: Int, statusText: String, contentType: String = "application/json", body: Data) {
        self.statusCode = statusCode
        self.statusText = statusText.containsHTTPLineBreak ? "Invalid Status" : statusText
        self.contentType = contentType.containsHTTPLineBreak ? "application/octet-stream" : contentType
        self.body = body
    }

    public func serialize() -> Data {
        var out = serializeHeaders(contentLength: body.count)
        out.append(body)
        return out
    }

    public func serializeStreamingHeaders() -> Data {
        serializeHeaders(contentLength: nil)
    }

    private func serializeHeaders(contentLength: Int?) -> Data {
        var header = "HTTP/1.1 \(statusCode) \(statusText)\r\n" + "Content-Type: \(contentType)\r\n"
        if let contentLength {
            header += "Content-Length: \(contentLength)\r\n"
        } else {
            header += "Cache-Control: no-cache\r\n"
        }
        header += "Connection: close\r\n\r\n"
        return Data(header.utf8)
    }
}

public final class OpenAIClusterRouter: @unchecked Sendable {
    public static let maxRequestBytes = 64 * 1024 * 1024
    public static let maxGenerationTokens = 262_144
    public static let defaultGenerationTokens = 32_768
    public static let maxJSONNestingDepth = 128
    public static let maxCapturedStreamBodyBytes = 4 * 1024 * 1024

    let sessionLock = NSLock()
    /// When false, concurrent HTTP requests may enter generation at once.
    /// Mistral serving uses this to let its own scheduler batch requests.
    public var serializeGeneration = true
    /// Optional shared secret required on non-health routes via `Authorization: Bearer` or `x-api-key`.
    public var apiKey: String?
    /// When true, fail every non-health request if `apiKey` is missing or invalid.
    public var requireAuthentication = false
    let readinessCheck: () -> Bool
    let generateText:
        (
            String, [OpenAIMediaAttachment], Int, @escaping (String) throws -> Void
        ) throws -> OpenAIGenerationResult
    /// Present in the production service and in tests that exercise streaming
    /// logprobs; wraps a callback carrying the token's log probability.
    var generateTextWithEvents:
        (
            (
                String, [OpenAIMediaAttachment], Int,
                @escaping (OpenAIGeneratedDelta) throws -> Void
            ) throws -> OpenAIGenerationResult
        )? = nil
    let chatPromptFormatter: ([OpenAIChatMessage], ChatTemplateOptions) throws -> String
    /// Arms or clears sampling on the decoder for one request. A no-op here
    /// keeps every test and the deterministic CLI paths greedy.
    let applySampling: (SamplingConfiguration) -> Void
    /// Arms or clears the rank-0 grammar for one generation. The production
    /// service installs this; tests and standalone routers keep the no-op.
    var applyConstraint: (GenerationConstraint?) -> Void = { _ in }
    /// True only when the production service has an active XGrammar engine and
    /// can therefore guarantee the structural constraints used by the live
    /// streaming paths.
    var supportsTokenConstraints = false
    /// Accepted `reasoning_effort` values for this model. Qwen uses the
    /// template's values; Mistral accepts its native low/high/max ladder.
    var supportedReasoningEfforts = ChatTemplateOptions.supportedReasoningEfforts
    /// True when the model's prompt formatter/tokenizer handles media markers
    /// itself (Mistral chat wire), so no generic marker suffix is appended.
    var promptFormatterHandlesAttachments = false
    /// Prefix appended to the rendered prompt and reparsed as generated output
    /// when `tool_choice` forces a call. Defaults to Qwen's XML opener; model
    /// adapters whose prompt wire cannot carry a raw suffix return nil and let
    /// the tool-choice instruction plus post-generation validation enforce it.
    var toolCallPrefill: (ToolChoicePlan) -> String? = { $0.toolCallPrefill }
    /// True when the model's prompt formatter embeds `toolCallPrefill` in the
    /// prompt wire itself (Mistral). False keeps the Qwen behavior of appending
    /// the prefix to the rendered prompt string.
    var embedsToolCallPrefillInPrompt = false
    /// Encodes the exact rendered prompt with the model tokenizer. Tests and
    /// standalone routers fall back to the character estimate.
    var countPromptTokens: ((String) -> Int)?
    /// Tokenizes the rendered prompt for exact prompt-cache breakpoint lookup.
    var tokenizePrompt: ((String) -> [Int])?
    /// Optional per-request enable/disable switch for the production local
    /// prefix cache. `nil` restores the service's environment default.
    var applyPromptCache: ((Bool?) -> Void)?
    var applyPromptCacheTTL: ((TimeInterval?) -> Void)?
    var applyPromptCacheBreakpoints: (([Int]?) -> Void)?
    var applyPromptCacheBreakpointTTLs: (([TimeInterval?]?) -> Void)?
    /// Opt-in bridge for Qwen Cloud's provider-managed tools. Local requests
    /// never use it unless the request selects a hosted tool or the configured
    /// cloud model.
    var qwenCloudGateway: QwenCloudGateway?
    let modelID: String
    let modelCreated: Int
    let modelCapabilities: OpenAIModelCapabilities?
    var responseStore = OpenAIResponseStore()
    var conversationStore = OpenAIConversationStore()
    var anthropicThreadStore = AnthropicThreadStore()
    var fileStore = OpenAIFileStore()
    var vectorStoreStore = OpenAIVectorStoreStore()
    var chatStore = OpenAIChatStore()
    var backgroundResponses = OpenAIBackgroundResponseStore()
    var usageLedger = OpenAITokenUsageLedger()

    public init(
        modelID: String = OpenAIModelIdentity.current,
        modelCapabilities: OpenAIModelCapabilities? = nil,
        readinessCheck: @escaping () -> Bool,
        chatPromptFormatter: (([OpenAIChatMessage], ChatTemplateOptions) throws -> String)? = nil,
        applySampling: @escaping (SamplingConfiguration) -> Void = { _ in },
        generateText: @escaping (String, Int) throws -> (text: String, promptTokens: Int, completionTokens: Int)
    ) {
        self.modelID = modelID
        self.modelCreated = Int(Date().timeIntervalSince1970)
        self.modelCapabilities = modelCapabilities
        self.readinessCheck = readinessCheck
        self.chatPromptFormatter = chatPromptFormatter ?? Self.defaultChatPrompt
        self.applySampling = applySampling
        self.generateText = { prompt, _, maxTokens, emit in
            let result = try generateText(prompt, maxTokens)
            try emit(result.text)
            return OpenAIGenerationResult(
                text: result.text,
                promptTokens: result.promptTokens,
                completionTokens: result.completionTokens,
                finishReason: result.completionTokens >= maxTokens ? .length : .stop
            )
        }
    }

    public init(
        modelID: String = OpenAIModelIdentity.current,
        modelCapabilities: OpenAIModelCapabilities? = nil,
        readinessCheck: @escaping () -> Bool,
        chatPromptFormatter: (([OpenAIChatMessage], ChatTemplateOptions) throws -> String)? = nil,
        applySampling: @escaping (SamplingConfiguration) -> Void = { _ in },
        generateText:
            @escaping (
                String, Int, @escaping (String) throws -> Void
            ) throws -> OpenAIGenerationResult
    ) {
        self.modelID = modelID
        self.modelCreated = Int(Date().timeIntervalSince1970)
        self.modelCapabilities = modelCapabilities
        self.readinessCheck = readinessCheck
        self.chatPromptFormatter = chatPromptFormatter ?? Self.defaultChatPrompt
        self.applySampling = applySampling
        self.generateText = { prompt, _, maxTokens, emit in
            try generateText(prompt, maxTokens, emit)
        }
    }

    public init(
        modelID: String = OpenAIModelIdentity.current,
        modelCapabilities: OpenAIModelCapabilities? = nil,
        readinessCheck: @escaping () -> Bool,
        chatPromptFormatter: (([OpenAIChatMessage], ChatTemplateOptions) throws -> String)? = nil,
        applySampling: @escaping (SamplingConfiguration) -> Void = { _ in },
        generateMultimodal:
            @escaping (
                String, [OpenAIMediaAttachment], Int, @escaping (String) throws -> Void
            ) throws -> OpenAIGenerationResult
    ) {
        self.modelID = modelID
        self.modelCreated = Int(Date().timeIntervalSince1970)
        self.modelCapabilities = modelCapabilities
        self.readinessCheck = readinessCheck
        self.chatPromptFormatter = chatPromptFormatter ?? Self.defaultChatPrompt
        self.applySampling = applySampling
        self.generateText = generateMultimodal
    }

    public init(
        modelID: String = OpenAIModelIdentity.current,
        modelCapabilities: OpenAIModelCapabilities? = nil,
        readinessCheck: @escaping () -> Bool,
        chatPromptFormatter: (([OpenAIChatMessage], ChatTemplateOptions) throws -> String)? = nil,
        applySampling: @escaping (SamplingConfiguration) -> Void = { _ in },
        generateTextWithEvents:
            @escaping (
                String, [OpenAIMediaAttachment], Int,
                @escaping (OpenAIGeneratedDelta) throws -> Void
            ) throws -> OpenAIGenerationResult
    ) {
        self.modelID = modelID
        self.modelCreated = Int(Date().timeIntervalSince1970)
        self.modelCapabilities = modelCapabilities
        self.readinessCheck = readinessCheck
        self.chatPromptFormatter = chatPromptFormatter ?? Self.defaultChatPrompt
        self.applySampling = applySampling
        self.generateText = { prompt, attachments, maxTokens, emit in
            try generateTextWithEvents(prompt, attachments, maxTokens) { delta in
                try emit(delta.text)
            }
        }
        self.generateTextWithEvents = generateTextWithEvents
    }

    static func exceedsJSONNestingLimit(_ data: Data, limit: Int = maxJSONNestingDepth) -> Bool {
        guard !data.isEmpty else { return false }
        var depth = 0
        var inString = false
        var escaped = false
        return data.withUnsafeBytes { raw in
            for byte in raw {
                if inString {
                    if escaped {
                        escaped = false
                    } else if byte == 0x5C { // '\\'
                        escaped = true
                    } else if byte == 0x22 { // '"'
                        inString = false
                    }
                    continue
                }
                switch byte {
                case 0x22: // '"'
                    inString = true
                case 0x7B, 0x5B: // '{', '['
                    depth += 1
                    if depth > limit { return true }
                case 0x7D, 0x5D: // '}', ']'
                    if depth > 0 { depth -= 1 }
                default:
                    break
                }
            }
            return false
        }
    }

    private static func constantTimeEquals(_ lhs: String, _ rhs: String) -> Bool {
        let left = Array(lhs.utf8)
        let right = Array(rhs.utf8)
        let maxCount = max(left.count, right.count)
        var diff = UInt8(truncatingIfNeeded: left.count ^ right.count)
        for index in 0..<maxCount {
            let a = index < left.count ? left[index] : 0
            let b = index < right.count ? right[index] : 0
            diff |= (a ^ b)
        }
        return diff == 0 && left.count == right.count
    }

    private func authenticateRequest(
        method: String, path: String, headers: [String: String]
    ) -> OpenAIHTTPResponse? {
        let upperMethod = method.uppercased()
        if upperMethod == "GET", path == "/health" || path == "/ready" {
            return nil
        }
        let expected = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines)
        guard let expected, !expected.isEmpty else {
            if requireAuthentication {
                return unauthorizedResponse(
                    headers: headers, path: path,
                    message: "server authentication is required, but no API key is configured")
            }
            return nil
        }
        var candidates: [String] = []
        for (rawName, rawValue) in headers {
            let name = rawName.lowercased()
            let trimmed = rawValue.trimmingCharacters(in: .whitespacesAndNewlines)
            if name == "authorization" {
                if trimmed.count >= 7, trimmed.prefix(7).lowercased() == "bearer " {
                    let token = String(trimmed.dropFirst(7))
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                    if !token.isEmpty { candidates.append(token) }
                }
            } else if name == "x-api-key" {
                if !trimmed.isEmpty { candidates.append(trimmed) }
            }
        }
        for candidate in candidates where Self.constantTimeEquals(candidate, expected) {
            return nil
        }
        return unauthorizedResponse(
            headers: headers, path: path,
            message: "invalid or missing API key; supply Authorization: Bearer <key> or x-api-key")
    }

    private func unauthorizedResponse(
        headers: [String: String], path: String, message: String
    ) -> OpenAIHTTPResponse {
        if path == "/v1/messages" || path.hasPrefix("/v1/messages/") || isAnthropicSurface(headers) {
            let code = APIErrorFeedback.code(status: 401, legacy: "invalid_api_key")
            let object: [String: Any] = [
                "type": "error",
                "error": [
                    "type": "authentication_error",
                    "message": message,
                    "code": code,
                    "legacy_code": "invalid_api_key",
                ],
            ]
            let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
                ?? Data("{}".utf8)
            return OpenAIHTTPResponse(statusCode: 401, statusText: "Unauthorized", body: data)
        }
        return errorResponse(
            401, "Unauthorized", message, type: "authentication_error", code: "invalid_api_key")
    }

    public func handle(
        method: String,
        path: String,
        body: Data,
        query: String = "",
        headers: [String: String] = [:],
        streamEventWriter: ((Data) throws -> Void)? = nil,
        streamPrefillOpenHandler: (() throws -> Void)? = nil,
        retainStreamBody: Bool = true
    ) -> OpenAIHTTPResponse {
        let path = path.routePath
        if let authFailure = authenticateRequest(method: method, path: path, headers: headers) {
            return authFailure
        }
        if let allowed = knownMethods(for: path),
            !allowed.contains(method.uppercased())
        {
            return errorResponse(
                405, "Method Not Allowed",
                "\(method) is not supported for \(path); supported methods: \(allowed.joined(separator: ", "))",
                code: "method_not_supported")
        }
        if body.count > Self.maxRequestBytes {
            return errorResponse(413, "Payload Too Large", "request body exceeds \(Self.maxRequestBytes) bytes")
        }
        let isMultipart = (headers["content-type"] ?? headers["Content-Type"] ?? "")
            .lowercased().contains("multipart/form-data")
        if !isMultipart, Self.exceedsJSONNestingLimit(body) {
            if path == "/v1/messages" || path.hasPrefix("/v1/messages/") || isAnthropicSurface(headers) {
                let code = APIErrorFeedback.code(status: 400, legacy: "invalid_json_depth")
                let object: [String: Any] = [
                    "type": "error",
                    "error": [
                        "type": "invalid_request_error",
                        "message": "JSON nesting depth exceeds maximum of \(Self.maxJSONNestingDepth)",
                        "code": code,
                        "legacy_code": "invalid_json_depth",
                    ],
                ]
                let data = (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
                    ?? Data("{}".utf8)
                return OpenAIHTTPResponse(statusCode: 400, statusText: "Bad Request", body: data)
            }
            return errorResponse(
                400, "Bad Request",
                "JSON nesting depth exceeds maximum of \(Self.maxJSONNestingDepth)",
                code: "invalid_json_depth")
        }
        let previousRetainFlag = OpenAIStreamBodyRetentionTLS.current()
        OpenAIStreamBodyRetentionTLS.set(retainStreamBody)
        defer { OpenAIStreamBodyRetentionTLS.set(previousRetainFlag) }
        let usageSession = OpenAITokenUsageSession(endpoint: path)
        let previousUsageSession = installOpenAIUsageSession(usageSession)
        defer {
            installOpenAIUsageSession(previousUsageSession)
            if let draft = usageSession.makeDraft() {
                usageLedger.record(draft)
            }
        }
        if ProcessInfo.processInfo.environment["TTDD_OPENAI_TRACE_BODY"] == "1",
            path == "/v1/chat/completions",
            let object = try? JSONSerialization.jsonObject(with: body) as? [String: Any],
            let messages = object["messages"] as? [[String: Any]]
        {
            for message in messages {
                guard let content = message["content"] as? [[String: Any]] else { continue }
                for part in content {
                    let keys = part.keys.sorted().joined(separator: ",")
                    let dataLength = (part["data"] as? String)?.count ?? 0
                    let line =
                        "PART type=\(part["type"] ?? "?") mediaType=\(part["mediaType"] ?? "-") mime=\(part["mime_type"] ?? "-") dataChars=\(dataLength) keys=\(keys)\n"
                    FileHandle.standardError.write(Data(line.utf8))
                }
            }
        }
        do {
            if let plan = try QwenCloudRoutePlanner.plan(
                method: method, path: path, body: body,
                cloudModel: qwenCloudGateway?.configuration.model)
            {
                guard let gateway = qwenCloudGateway else {
                    return errorResponse(
                        503, "Service Unavailable",
                        "Qwen Cloud hosted tools are not configured; set TTDD_QWENCLOUD_API_KEY or DASHSCOPE_API_KEY",
                        type: "server_error", code: "provider_not_configured")
                }
                do {
                    let response = try gateway.forward(plan, writer: streamEventWriter)
                    recordQwenCloudTokenUsage(
                        body: response.body, streamed: plan.stream,
                        exclusiveInput: plan.kind == .anthropicMessages,
                        endpoint: path,
                        defaultModel: gateway.configuration.model)
                    return response
                } catch let error as QwenCloudGatewayError {
                    return errorResponse(
                        502, "Bad Gateway", error.description, type: "server_error",
                        code: error.errorCode)
                }
            }
        } catch let error as QwenCloudGatewayError {
            return errorResponse(
                400, "Bad Request", error.description, code: error.errorCode)
        } catch {
            return errorResponse(
                400, "Bad Request", "invalid Qwen Cloud tool request",
                code: "invalid_request")
        }
        if isAnthropicSurface(headers),
            let response = handleAnthropicModels(path: path, query: query)
        {
            return response
        }
        if let response = handleOpenAIConversations(
            method: method, path: path, query: query, body: body)
        {
            return response
        }
        if let response = handleOpenAIFiles(
            method: method, path: path, query: query, headers: headers, body: body)
        {
            return response
        }
        if let response = handleQwenCloudProviderRoute(
            method: method, path: path, body: body)
        {
            return response
        }
        if path == "/v1/vector_stores" || path.hasPrefix("/v1/vector_stores/") {
            return handleVectorStores(
                method: method, path: path, query: query, body: body)
        }
        switch (method.uppercased(), path) {
        case ("GET", "/health"):
            return jsonResponse(200, "OK", ["status": "ok"])
        case ("GET", "/ready"):
            if readinessCheck() {
                return jsonResponse(200, "OK", ["status": "ready", "model": modelID])
            }
            return errorResponse(503, "Service Unavailable", "cluster not ready", type: "service_unavailable")
        case ("GET", _) where path.hasPrefix("/v1/models/"):
            let requested = String(path.dropFirst("/v1/models/".count))
            let cloudInfo: OpenAIModelInfo? =
                qwenCloudGateway?.configuration.model == requested
                ? qwenCloudModelInfo() : nil
            guard OpenAIModelIdentity.accepts(requested, configured: modelID) || cloudInfo != nil
            else {
                return errorResponse(
                    404, "Not Found", "model '\(requested)' does not exist", code: "model_not_found")
            }
            let info =
                cloudInfo
                ?? OpenAIModelInfo(
                    id: modelID, created: modelCreated,
                    modelCapabilities: modelCapabilities)
            guard let data = try? JSONEncoder().encode(info) else {
                return errorResponse(500, "Internal Server Error", "failed to encode model")
            }
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
        case ("GET", "/v1/models"):
            let local = OpenAIModelInfo(
                id: modelID, created: modelCreated,
                modelCapabilities: modelCapabilities)
            var models = [local]
            if let cloud = qwenCloudModelInfo() { models.append(cloud) }
            guard let data = try? JSONEncoder().encode(OpenAIModelList(models: models)) else {
                return errorResponse(500, "Internal Server Error", "failed to encode model list", type: "server_error")
            }
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: data)
        case ("POST", "/v1/completions"):
            return handleCompletion(
                body: body,
                streamEventWriter: streamEventWriter,
                streamPrefillOpenHandler: streamPrefillOpenHandler)
        case ("POST", "/v1/chat/completions"):
            return handleChatCompletion(
                body: body,
                streamEventWriter: streamEventWriter,
                streamPrefillOpenHandler: streamPrefillOpenHandler)
        case ("POST", "/v1/responses"):
            return handleResponses(
                body: body,
                streamEventWriter: streamEventWriter,
                streamPrefillOpenHandler: streamPrefillOpenHandler)
        case ("POST", "/v1/responses/compact"):
            return handleResponsesCompact(body: body)
        case ("POST", "/v1/responses/input_tokens"):
            return handleResponsesInputTokens(body: body)
        case ("GET", _) where path.hasPrefix("/v1/chat/completions/"):
            if let response = handleStoredChatMessages(path: path, query: query) {
                return response
            }
            return errorResponse(
                404, "Not Found", "unknown route \(method) \(path)",
                code: "endpoint_not_found")
        case ("GET", _) where path.hasPrefix("/v1/responses/"):
            return handleResponsesGet(path: path, query: query)
        case ("DELETE", _) where path.hasPrefix("/v1/responses/"):
            return handleResponsesDelete(path: path)
        case ("POST", _) where path.hasPrefix("/v1/responses/") && path.hasSuffix("/cancel"):
            return handleResponsesCancel(path: path)
        case ("POST", "/v1/messages"):
            return handleAnthropicMessages(
                body: body,
                streamEventWriter: streamEventWriter,
                streamPrefillOpenHandler: streamPrefillOpenHandler,
                headers: headers)
        case ("POST", "/v1/messages/count_tokens"):
            return handleAnthropicCountTokens(body: body)
        case ("GET", "/v1/usage"):
            return handleTokenUsage(path: path, query: query)
        case ("GET", _) where path.hasPrefix("/v1/usage/"):
            return handleTokenUsage(path: path, query: query)
        default:
            if let allowed = knownMethods(for: path),
                !allowed.contains(method.uppercased())
            {
                return errorResponse(
                    405, "Method Not Allowed",
                    "\(method) is not supported for \(path); supported methods: \(allowed.joined(separator: ", "))",
                    code: "method_not_supported")
            }
            return errorResponse(
                404, "Not Found", "unknown route \(method) \(path)",
                code: "endpoint_not_found")
        }
    }

    private func knownMethods(for path: String) -> [String]? {
        switch path {
        case "/health", "/ready", "/v1/models", "/v1/usage":
            return ["GET"]
        case "/v1/completions", "/v1/chat/completions", "/v1/responses",
            "/v1/responses/compact", "/v1/responses/input_tokens",
            "/v1/messages", "/v1/messages/count_tokens",
            "/v1/embeddings", "/v1/images/generations", "/v1/images/edits":
            return ["POST"]
        default:
            break
        }
        if path.hasPrefix("/v1/models/") || path.hasPrefix("/v1/usage/") {
            return ["GET"]
        }
        if path.hasPrefix("/v1/chat/completions/"), path.hasSuffix("/messages") {
            return ["GET"]
        }
        if path.hasPrefix("/v1/responses/") {
            if path.hasSuffix("/cancel") { return ["POST"] }
            if path.hasSuffix("/input_items") { return ["GET"] }
            return ["GET", "DELETE"]
        }
        return nil
    }

    private func qwenCloudModelInfo() -> OpenAIModelInfo? {
        guard let gateway = qwenCloudGateway else { return nil }
        return OpenAIModelInfo(
            id: gateway.configuration.model,
            created: modelCreated,
            ownedBy: "qwencloud",
            modelCapabilities: gateway.configuration.modelCapabilities)
    }

    private func handleCompletion(
        body: Data,
        streamEventWriter: ((Data) throws -> Void)?,
        streamPrefillOpenHandler: (() throws -> Void)? = nil
    ) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return errorResponse(503, "Service Unavailable", "cluster not ready", type: "service_unavailable")
        }
        guard let req = try? JSONDecoder().decode(OpenAICompletionRequest.self, from: body) else {
            return errorResponse(400, "Bad Request", "invalid completion request JSON")
        }
        guard OpenAIModelIdentity.accepts(req.model, configured: modelID) else {
            return errorResponse(404, "Not Found", "model '\(req.model)' does not exist", code: "model_not_found")
        }
        guard !req.prompt.isEmpty else {
            return errorResponse(400, "Bad Request", "prompt must not be empty")
        }
        let options: OpenAICommonOptions
        do {
            options = try resolveCommonOptions(
                maxTokens: req.maxTokens, maxCompletionTokens: req.maxCompletionTokens,
                temperature: req.temperature.map(Double.init), topP: req.topP.map(Double.init),
                topK: req.topK, minP: req.minP.map(Double.init),
                presencePenalty: req.presencePenalty.map(Double.init),
                repetitionPenalty: req.repetitionPenalty.map(Double.init),
                frequencyPenalty: req.frequencyPenalty.map(Double.init),
                logitBias: req.logitBias, stop: req.stop, n: req.n,
                streamOptions: req.streamOptions, responseFormat: nil,
                logprobsAlternatives: req.logprobs, stream: req.stream == true,
                seed: req.seed)
        } catch {
            return errorResponse(400, "Bad Request", bounded(error))
        }
        return performGeneration(
            prompt: req.prompt,
            maxTokens: options.maxTokens,
            stream: req.stream == true,
            isChat: false,
            sampling: options.sampling,
            stopSequences: options.stopSequences,
            choiceCount: options.choiceCount,
            includeUsage: options.includeUsage,
            promptCache: Self.openAIPromptCachePolicy(body: body),
            promptCacheTTL: Self.openAIPromptCacheDefaultTTL(body: body) ?? 1_800,
            promptCacheInMemory: Self.openAIPromptCacheInMemory(body: body),
            streamEventWriter: streamEventWriter,
            streamPrefillOpenHandler: streamPrefillOpenHandler
        )
    }

    private func handleChatCompletion(
        body: Data,
        streamEventWriter: ((Data) throws -> Void)?,
        streamPrefillOpenHandler: (() throws -> Void)? = nil
    ) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return errorResponse(503, "Service Unavailable", "cluster not ready", type: "service_unavailable")
        }
        let resolvedBody = resolveChatFileIDs(body)
        guard let req = try? JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: resolvedBody),
            !req.messages.isEmpty
        else {
            return errorResponse(400, "Bad Request", "invalid chat completion request JSON")
        }
        guard OpenAIModelIdentity.accepts(req.model, configured: modelID) else {
            return errorResponse(404, "Not Found", "model '\(req.model)' does not exist", code: "model_not_found")
        }
        guard req.messages.allSatisfy(
            { ["system", "developer", "user", "assistant", "tool", "function"].contains($0.role) }),
            req.messages.enumerated().allSatisfy({ $0.offset == 0 || $0.element.role != "system" })
        else {
            return errorResponse(
                400, "Bad Request",
                "roles must be system, developer, user, assistant, tool, or function; system must be first")
        }
        let options: OpenAICommonOptions
        do {
            options = try resolveCommonOptions(
                maxTokens: req.maxTokens, maxCompletionTokens: req.maxCompletionTokens,
                temperature: req.temperature.map(Double.init), topP: req.topP.map(Double.init),
                topK: req.topK, minP: req.minP.map(Double.init),
                presencePenalty: req.presencePenalty.map(Double.init),
                repetitionPenalty: req.repetitionPenalty.map(Double.init),
                frequencyPenalty: req.frequencyPenalty.map(Double.init),
                logitBias: req.logitBias, stop: req.stop, n: req.n,
                streamOptions: req.streamOptions, responseFormat: req.responseFormat,
                logprobsAlternatives: req.logprobs == true ? (req.topLogprobs ?? 0) : nil,
                stream: req.stream == true, seed: req.seed)
        } catch {
            return errorResponse(400, "Bad Request", bounded(error))
        }
        let structuredOutput: StructuredOutputSpec?
        do {
            structuredOutput = try Self.structuredOutput(for: req.responseFormat)
        } catch {
            return errorResponse(400, "Bad Request", bounded(error))
        }
        let legacyFunctionCalling =
            req.tools == nil && (req.functions != nil || req.functionCall != nil)
        let requestTools = req.tools ?? OpenAILegacyFunctions.tools(from: req.functions)
        let requestToolChoice =
            req.toolChoice ?? OpenAILegacyFunctions.toolChoice(from: req.functionCall)
        let toolPlan: ToolChoicePlan
        let chatToolCatalog: OpenAIToolCatalog?
        do {
            toolPlan = try ToolChoicePlan.openAI(
                requestToolChoice, tools: requestTools,
                parallel: legacyFunctionCalling ? false : req.parallelToolCalls)
            let filtered = try toolPlan.filtering(requestTools)
            chatToolCatalog = try OpenAIToolCatalogBuilder.build(filtered)
        } catch {
            return errorResponse(
                400, "Bad Request", bounded(error),
                code: (error as? ToolChoiceError)?.errorCode)
        }
        let effectiveTools = chatToolCatalog?.modelTools
        let toolCallPrefill = self.toolCallPrefill(toolPlan)
        let generationConstraint = GenerationConstraint.make(
            structuredOutput: structuredOutput, tools: effectiveTools,
            requiresToolCall: toolPlan.requiresToolCall,
            toolCallPrefill: toolCallPrefill,
            allowedToolNames: toolPlan.allowedToolNames,
            maxToolCalls: toolPlan.maxToolCalls)
        var templateOptions = req.templateOptions
        templateOptions.tools = effectiveTools
        templateOptions.toolCallPrefill = toolCallPrefill
        if toolCallPrefill != nil {
            templateOptions.enableThinking = false
        }
        if generationConstraint?.constrainsStructuredOutput == true {
            // Grammar-constrained JSON starts at the first generated token, so
            // the prompt must end with a closed thinking block.
            templateOptions.enableThinking = false
        }
        let acceptsThinkingOffAlias =
            supportedReasoningEfforts == ChatTemplateOptions.supportedReasoningEfforts
        if let effort = templateOptions.reasoningEffort,
            !supportedReasoningEfforts.contains(effort.lowercased()),
            !(acceptsThinkingOffAlias && ChatTemplateOptions.turnsThinkingOff(effort))
        {
            let accepted =
                supportedReasoningEfforts
                + (acceptsThinkingOffAlias ? ChatTemplateOptions.thinkingOffEfforts : [])
            return errorResponse(
                400, "Bad Request",
                "reasoning_effort must be one of \(accepted.joined(separator: ", "))")
        }
        let instruction = [toolPlan.instruction, structuredOutput?.instruction]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n\n")
        let promptMessages = OpenAILegacyFunctions.reorderToolResults(
            OpenAILegacyFunctions.normalizeHistory(req.messages))
            .addingSystemInstruction(instruction.isEmpty ? nil : instruction)
        var prompt: String
        do {
            prompt = try chatPromptFormatter(promptMessages, templateOptions)
            if let toolCallPrefill, !embedsToolCallPrefillInPrompt {
                prompt += toolCallPrefill
            }
        } catch {
            return errorResponse(400, "Bad Request", "unable to render chat prompt")
        }
        let attachments = promptMessages.flatMap(\.attachments)
        return performGeneration(
            prompt: prompt,
            attachments: attachments,
            maxTokens: options.maxTokens,
            stream: req.stream == true,
            isChat: true,
            sampling: options.sampling,
            stopSequences: options.stopSequences,
            choiceCount: options.choiceCount,
            includeUsage: options.includeUsage,
            toolsProvided: !(effectiveTools?.isEmpty ?? true),
            maxToolCalls: toolPlan.maxToolCalls,
            toolDefinitions: effectiveTools,
            legacyFunctionCalling: legacyFunctionCalling,
            allowedToolNames: toolPlan.allowedToolNames,
            customToolNames: chatToolCatalog?.customNames ?? [],
            customGrammars: chatToolCatalog?.customGrammars ?? [:],
            requiresToolCall: toolPlan.requiresToolCall,
            toolCallPrefill: toolCallPrefill,
            structuredOutput: structuredOutput,
            constraint: generationConstraint,
            storedChatInput: (req.store ?? true) ? req.messages : nil,
            chatMessagesForCache: promptMessages,
            chatTemplateOptionsForCache: templateOptions,
            promptCache: Self.openAIPromptCachePolicy(body: body),
            promptCacheTTL: Self.openAIPromptCacheDefaultTTL(body: body) ?? 1_800,
            promptCacheInMemory: Self.openAIPromptCacheInMemory(body: body),
            promptCacheBreakpoints:
                Self.openAIChatPromptCacheBreakpointSpecs(body: body),
            streamEventWriter: streamEventWriter,
            streamPrefillOpenHandler: streamPrefillOpenHandler
        )
    }

    private func performGeneration(
        prompt: String,
        attachments: [OpenAIMediaAttachment] = [],
        maxTokens: Int,
        stream: Bool,
        isChat: Bool,
        sampling: SamplingConfiguration = .greedy,
        stopSequences: [String] = [],
        choiceCount: Int = 1,
        includeUsage: Bool = true,
        toolsProvided: Bool = false,
        maxToolCalls: Int? = nil,
        toolDefinitions: [SendableJSON]? = nil,
        legacyFunctionCalling: Bool = false,
        allowedToolNames: Set<String>? = nil,
        customToolNames: Set<String> = [],
        customGrammars: [String: OpenAICustomToolGrammar] = [:],
        requiresToolCall: Bool = false,
        toolCallPrefill: String? = nil,
        structuredOutput: StructuredOutputSpec? = nil,
        constraint: GenerationConstraint? = nil,
        storedChatInput: [OpenAIChatMessage]? = nil,
        chatMessagesForCache: [OpenAIChatMessage]? = nil,
        chatTemplateOptionsForCache: ChatTemplateOptions? = nil,
        promptCache: Bool? = nil,
        promptCacheTTL: TimeInterval? = nil,
        promptCacheInMemory: Bool = false,
        promptCacheBreakpoints: [PromptCacheBreakpointSpec] = [],
        streamEventWriter: ((Data) throws -> Void)?,
        streamPrefillOpenHandler: (() throws -> Void)? = nil
    ) -> OpenAIHTTPResponse {
        let id = "\(isChat ? "chatcmpl" : "cmpl")-\(UUID().uuidString.lowercased())"
        let created = Int(Date().timeIntervalSince1970)
        if stream, sampling.captureLogprobs, generateTextWithEvents == nil {
            return errorResponse(
                400, "Bad Request",
                "logprobs is not supported together with stream=true by this router")
        }
        var streamBody = Data()
        let shouldRetainStreamBody = OpenAIStreamBodyRetentionTLS.current()
        var streamStarted = false
        var computedPlacements: [PromptCacheBreakpointPlacement] = []
        if !promptCacheBreakpoints.isEmpty, let tokenizePrompt {
            computedPlacements = Self.promptCacheBreakpointPlacements(
                prompt: prompt,
                messages: chatMessagesForCache ?? [],
                templateOptions: chatTemplateOptionsForCache ?? ChatTemplateOptions(),
                specs: promptCacheBreakpoints, defaultTTL: promptCacheTTL,
                formatter: chatPromptFormatter, tokenize: tokenizePrompt)
        }
        let promptOpensScratchpad = QwenReasoningSplitter.opensScratchpad(prompt)
        var choicePayloads: [String] = []
        var storedAssistant: OpenAIChatMessage?
        var totalPromptTokens = 0
        var totalCompletionTokens = 0
        var totalCacheReadTokens = 0
        var totalCacheWriteTokens = 0

        func send(_ event: String) throws {
            let data = Data(event.utf8)
            if shouldRetainStreamBody,
                streamBody.count + data.count <= Self.maxCapturedStreamBodyBytes
            {
                streamBody.append(data)
            }
            try streamEventWriter?(data)
        }

        func sendObject(_ object: String) throws {
            try send("data: \(object)\n\n")
        }

        func emitChat(
            index: Int, field: String, value: String, logprobs: String? = nil
        ) throws {
            try sendObject(
                self.chatChunk(
                    id: id, created: created,
                    delta: "\"\(field)\":\(self.jsonString(value))",
                    finishReason: nil, usage: nil, index: index,
                    logprobs: field == "content" ? logprobs : nil
                ))
        }

        func emitText(
            index: Int, text: String, logprobs: String? = nil
        ) throws {
            try sendObject(
                self.completionChunk(
                    id: id, created: created, text: text,
                    finishReason: nil, usage: nil, index: index,
                    logprobs: logprobs
                ))
        }

        let lockHeld = serializeGeneration
        if stream, let streamPrefillOpenHandler {
            do {
                try streamPrefillOpenHandler()
                streamStarted = true
            } catch {
                return streamFailure(error, body: streamBody, send: send)
            }
        }

        struct RawChoiceGeneration {
            let index: Int
            let result: OpenAIGenerationResult
            let buffered: Bool
            let streamingTools: Bool
            let split: QwenReasoningSplit
            let streamedContent: String
            let streamedToolCalls: [ParsedToolCall]
            let stopTriggered: Bool
        }

        var rawChoices: [RawChoiceGeneration] = []
        rawChoices.reserveCapacity(choiceCount)

        do {
            if lockHeld { sessionLock.lock() }
            defer { if lockHeld { sessionLock.unlock() } }
            defer { applySampling(.greedy) }
            applyPromptCache?(promptCache)
            applyPromptCacheTTL?(promptCacheTTL)
            PromptCacheInMemoryTLS.set(promptCacheInMemory)
            let positions = computedPlacements.map(\.position)
            let ttls = computedPlacements.map(\.ttlSeconds)
            applyPromptCacheBreakpoints?(positions.isEmpty ? nil : positions)
            applyPromptCacheBreakpointTTLs?(ttls.isEmpty ? nil : ttls)
            defer { applyPromptCache?(nil) }
            defer { applyPromptCacheTTL?(nil) }
            defer { applyPromptCacheBreakpoints?(nil) }
            defer { applyPromptCacheBreakpointTTLs?(nil) }
            defer { PromptCacheInMemoryTLS.set(false) }
            applyConstraint(constraint)
            defer { applyConstraint(nil) }

            for index in 0..<choiceCount {
                var choiceSampling = sampling
                if choiceCount > 1 {
                    // A seeded multi-choice request must not return N identical
                    // samples, so each choice consumes the next seed.
                    choiceSampling.seed = sampling.seed &+ UInt64(index)
                }
                applySampling(choiceSampling)
                // Chat tool calls are parsed from the live content stream. A
                // complete block emits its call before the rest of the answer
                // finishes; non-tool output continues to stream token by token.
                let grammarBuffered = !customGrammars.isEmpty
                let toolChoiceBuffered = requiresToolCall || grammarBuffered
                let streamingTools =
                    stream && isChat && toolsProvided && structuredOutput == nil
                    && !toolChoiceBuffered
                let buffered =
                    isChat
                    && (toolsProvided || structuredOutput != nil || toolChoiceBuffered)
                    && !streamingTools
                var splitter = QwenReasoningSplitter(startsInScratchpad: promptOpensScratchpad)
                var stopFilter = StopSequenceFilter(stopSequences)
                var streamToolParser = QwenStreamingToolCallParser(tools: toolDefinitions)
                var streamedToolCalls: [ParsedToolCall] = []

                func handleStreamToolEvents(
                    _ events: [QwenStreamingEvent], logprob: OpenAITokenLogprob? = nil
                ) throws {
                    var pendingLogprob = logprob
                    for event in events {
                        switch event {
                        case .content(let text):
                            guard !text.isEmpty else { continue }
                            let logprobsField = pendingLogprob.map {
                                self.chatLogprobsObject([$0])
                            }
                            pendingLogprob = nil
                            try emitChat(
                                index: index, field: "content", value: text,
                                logprobs: logprobsField)
                        case .toolCall(let call):
                            if let allowedToolNames, !allowedToolNames.contains(call.name) {
                                continue
                            }
                            let limit = legacyFunctionCalling ? 1 : maxToolCalls
                            if let limit, streamedToolCalls.count >= limit { continue }
                            streamedToolCalls.append(call)
                            if legacyFunctionCalling {
                                try sendObject(
                                    self.chatChunk(
                                        id: id, created: created,
                                        delta: "\"function_call\":"
                                            + self.legacyFunctionCallJSON(call),
                                        finishReason: nil, usage: nil, index: index))
                            } else {
                                try sendObject(
                                    self.chatChunk(
                                        id: id, created: created,
                                        delta: "\"tool_calls\":"
                                            + self.toolCallsJSON(
                                                [call],
                                                startingIndex: streamedToolCalls.count - 1,
                                                includeIndex: true,
                                                customToolNames: customToolNames),
                                        finishReason: nil, usage: nil, index: index))
                            }
                        }
                    }
                }

                var completionOffset = 0

                func emitContent(
                    _ text: String, logprob: OpenAITokenLogprob? = nil
                ) throws {
                    if streamingTools {
                        try handleStreamToolEvents(
                            streamToolParser.consume(text), logprob: logprob)
                    } else if isChat {
                        let logprobsField = logprob.map {
                            self.chatLogprobsObject([$0])
                        }
                        try emitChat(
                            index: index, field: "content", value: text,
                            logprobs: logprobsField)
                    } else {
                        let logprobsField = logprob.map {
                            self.completionLogprobsObject(
                                [$0], startingOffset: completionOffset)
                        }
                        try emitText(index: index, text: text, logprobs: logprobsField)
                        completionOffset += text.count
                    }
                }

                func processDelta(
                    _ delta: String, logprob: OpenAITokenLogprob?
                ) throws {
                    guard stream, !buffered, !delta.isEmpty else { return }
                    streamStarted = true
                    var pendingLogprob = logprob
                    for event in splitter.consume(delta) {
                        switch event {
                        case .reasoning(let text):
                            guard isChat else { continue }
                            try emitChat(index: index, field: "reasoning_content", value: text)
                        case .content(let text):
                            let safe = stopFilter.feed(text)
                            guard !safe.isEmpty else { continue }
                            try emitContent(safe, logprob: pendingLogprob)
                            pendingLogprob = nil
                        }
                    }
                }

                if stream, !buffered {
                    if isChat {
                        streamStarted = true
                        try emitChat(index: index, field: "role", value: "assistant")
                    } else if let streamPrefillOpenHandler {
                        streamStarted = true
                        try streamPrefillOpenHandler()
                    }
                }
                if stream, isChat, let toolCallPrefill {
                    try processDelta(toolCallPrefill, logprob: nil)
                }

                let result: OpenAIGenerationResult
                if stream, sampling.captureLogprobs, let events = generateTextWithEvents {
                    result = try events(prompt, attachments, maxTokens) { delta in
                        try processDelta(delta.text, logprob: delta.logprob)
                    }
                } else {
                    result = try generateText(prompt, attachments, maxTokens) { delta in
                        try processDelta(delta, logprob: nil)
                    }
                }
                for event in (buffered ? [] : splitter.finish()) {
                    switch event {
                    case .reasoning(let text):
                        guard stream, isChat else { continue }
                        try emitChat(index: index, field: "reasoning_content", value: text)
                    case .content(let text):
                        guard stream else { continue }
                        let safe = stopFilter.feed(text)
                        guard !safe.isEmpty else { continue }
                        try emitContent(safe)
                    }
                }

                let split: QwenReasoningSplit
                if buffered {
                    split = QwenReasoningSplitter.split(
                        (toolCallPrefill ?? "") + result.text,
                        startsInScratchpad: promptOpensScratchpad)
                } else if stream {
                    split = splitter.split
                } else {
                    split = QwenReasoningSplitter.split(
                        (toolCallPrefill ?? "") + result.text,
                        startsInScratchpad: promptOpensScratchpad)
                }
                var streamedContent = split.content
                if !stopSequences.isEmpty {
                    if stream, !buffered {
                        let tail = stopFilter.finish()
                        if !tail.isEmpty {
                            try emitContent(tail)
                        }
                    } else {
                        streamedContent = stopFilter.feed(split.content) + stopFilter.finish()
                    }
                }
                if streamingTools {
                    try handleStreamToolEvents(streamToolParser.finish())
                }
                rawChoices.append(
                    RawChoiceGeneration(
                        index: index,
                        result: result,
                        buffered: buffered,
                        streamingTools: streamingTools,
                        split: split,
                        streamedContent: streamedContent,
                        streamedToolCalls: streamedToolCalls,
                        stopTriggered: stopFilter.stopped
                    ))
            }
        } catch let error as OpenAIServerError {
            if stream, streamStarted {
                return streamFailure(error, body: streamBody, send: send)
            }
            return generationError(error)
        } catch {
            if stream, streamStarted {
                return streamFailure(error, body: streamBody, send: send)
            }
            return errorResponse(500, "Internal Server Error", "generation failed", type: "server_error")
        }

        // Post-generation parsing, custom regex grammar checks, strict JSON Schema
        // checks, and chat-store/usage writes run OUTSIDE `sessionLock`!
        do {
            for rawChoice in rawChoices {
                let index = rawChoice.index
                let result = rawChoice.result
                let buffered = rawChoice.buffered
                let streamingTools = rawChoice.streamingTools
                let split = rawChoice.split
                var content = rawChoice.streamedContent
                var toolCalls: [ParsedToolCall] = []
                if streamingTools {
                    toolCalls = rawChoice.streamedToolCalls
                } else if toolsProvided {
                    let parsed = QwenToolCallParser.parse(content, tools: toolDefinitions)
                    content = parsed.content
                    toolCalls = parsed.calls
                }
                if let allowedToolNames {
                    toolCalls = toolCalls.filter { allowedToolNames.contains($0.name) }
                }
                if let maxToolCalls, toolCalls.count > maxToolCalls {
                    toolCalls = Array(toolCalls.prefix(maxToolCalls))
                }
                if legacyFunctionCalling, toolCalls.count > 1 {
                    toolCalls = Array(toolCalls.prefix(1))
                }
                if requiresToolCall {
                    if toolCalls.isEmpty {
                        let err = OpenAIServerError.invalidRequest(
                            "tool_choice required a tool call, but none was produced")
                        if stream, streamStarted {
                            return streamFailure(err, body: streamBody, send: send)
                        }
                        return errorResponse(
                            500, "Internal Server Error",
                            "tool_choice required a tool call, but none was produced",
                            code: "tool_call_unavailable")
                    }
                    let known = Set(
                        (toolDefinitions ?? []).compactMap { ToolChoicePlan.name(of: $0) })
                    if !known.isEmpty,
                        !toolCalls.allSatisfy({ known.contains($0.name) })
                    {
                        let err = OpenAIServerError.invalidRequest(
                            "tool_choice produced an unknown tool call")
                        if stream, streamStarted {
                            return streamFailure(err, body: streamBody, send: send)
                        }
                        return errorResponse(
                            500, "Internal Server Error",
                            "tool_choice produced an unknown tool call",
                            code: "tool_not_available")
                    }
                }
                if let invalid = firstCustomGrammarViolation(
                    in: toolCalls, grammars: customGrammars)
                {
                    let err = OpenAIServerError.invalidRequest(
                        "custom tool '\(invalid.name)' input does not match its grammar")
                    if stream, streamStarted {
                        return streamFailure(err, body: streamBody, send: send)
                    }
                    return errorResponse(
                        500, "Internal Server Error",
                        "custom tool '\(invalid.name)' input does not match its grammar",
                        code: "invalid_tool_call")
                }
                if let invalid = firstStrictToolSchemaViolation(
                    in: toolCalls, tools: toolDefinitions)
                {
                    let err = OpenAIServerError.invalidRequest(
                        "tool '\(invalid.name)' input does not match its strict schema")
                    if stream, streamStarted {
                        return streamFailure(err, body: streamBody, send: send)
                    }
                    return errorResponse(
                        500, "Internal Server Error",
                        "tool '\(invalid.name)' input does not match its strict schema",
                        code: "invalid_tool_call")
                }
                if let structuredOutput, toolCalls.isEmpty {
                    guard let normalized = structuredOutput.normalizedJSON(from: content) else {
                        let err = OpenAIServerError.invalidRequest(
                            "structured output validation failed")
                        if stream, streamStarted {
                            return streamFailure(err, body: streamBody, send: send)
                        }
                        return errorResponse(
                            500, "Internal Server Error",
                            "structured output validation failed",
                            code: "invalid_structured_output")
                    }
                    content = normalized
                }
                let finish: OpenAIFinishReason =
                    toolCalls.isEmpty
                    ? (rawChoice.stopTriggered ? .stop : result.finishReason)
                    : (legacyFunctionCalling ? .functionCall : .toolCalls)
                totalPromptTokens = result.promptTokens
                totalCompletionTokens += result.completionTokens
                totalCacheReadTokens = result.cacheReadTokens
                totalCacheWriteTokens = result.cacheWriteTokens
                if isChat, index == 0 {
                    let storedToolCalls: [SendableJSON]? =
                        toolCalls.isEmpty
                        ? nil
                        : toolCalls.map { call in
                            if customToolNames.contains(call.name) {
                                return .object([
                                    "id": .string(
                                        "call_" + String(
                                            UUID().uuidString
                                                .replacingOccurrences(of: "-", with: "")
                                                .prefix(24))),
                                    "type": .string("function"),
                                    "function": .object([
                                        "name": .string(call.name),
                                        "arguments": .object([
                                            "input": .string(
                                                OpenAIToolCatalogBuilder.customInput(
                                                    call.arguments))
                                        ])
                                    ])
                                ])
                            }
                            return .object([
                                "id": .string(
                                    "call_" + String(
                                        UUID().uuidString
                                            .replacingOccurrences(of: "-", with: "")
                                            .prefix(24))),
                                "type": .string("function"),
                                "function": .object([
                                    "name": .string(call.name),
                                    "arguments": .string(call.arguments)
                                ])
                            ])
                        }
                    storedAssistant = OpenAIChatMessage(
                        role: "assistant", content: content,
                        reasoningContent: split.optionalReasoning,
                        toolCalls: storedToolCalls,
                        functionCall: legacyFunctionCalling && !toolCalls.isEmpty
                            ? .object([
                                "name": .string(toolCalls[0].name),
                                "arguments": .string(toolCalls[0].arguments)
                            ]) : nil)
                }

                if stream, buffered {
                    streamStarted = true
                    if isChat {
                        try emitChat(index: index, field: "role", value: "assistant")
                    }
                    if !split.reasoning.isEmpty {
                        try emitChat(index: index, field: "reasoning_content", value: split.reasoning)
                    }
                    if !content.isEmpty {
                        try emitChat(index: index, field: "content", value: content)
                    }
                    if !toolCalls.isEmpty {
                        let delta: String
                        if legacyFunctionCalling {
                            delta =
                                "\"function_call\":"
                                + self.legacyFunctionCallJSON(toolCalls[0])
                        } else {
                            delta = "\"tool_calls\":\(self.toolCallsJSON(toolCalls))"
                        }
                        try sendObject(
                            self.chatChunk(
                                id: id, created: created, delta: delta,
                                finishReason: nil, usage: nil, index: index))
                    }
                }

                if stream {
                    if isChat {
                        try sendObject(
                            self.chatChunk(
                                id: id, created: created, delta: "",
                                finishReason: finish.rawValue, usage: nil, index: index))
                    } else {
                        try sendObject(
                            self.completionChunk(
                                id: id, created: created, text: "",
                                finishReason: finish.rawValue, usage: nil, index: index))
                    }
                    continue
                }

                let reasoning =
                    split.optionalReasoning.map {
                        ",\"reasoning_content\":\(self.jsonString($0))"
                    } ?? ""
                let calls: String
                if toolCalls.isEmpty {
                    calls = ""
                } else if legacyFunctionCalling {
                    calls = ",\"function_call\":\(self.legacyFunctionCallJSON(toolCalls[0]))"
                } else {
                    calls = ",\"tool_calls\":\(self.toolCallsJSON(toolCalls, customToolNames: customToolNames))"
                }
                let logprobs = self.logprobsJSON(result.tokenLogprobs, isChat: isChat)
                if isChat {
                    choicePayloads.append(
                        "{\"index\":\(index),\"message\":{\"role\":\"assistant\",\"content\":\(self.jsonString(content))\(reasoning)\(calls)\(logprobs)},\"finish_reason\":\(self.jsonString(finish.rawValue))}"
                    )
                } else {
                    choicePayloads.append(
                        "{\"text\":\(self.jsonString(content)),\"index\":\(index),\"finish_reason\":\(self.jsonString(finish.rawValue))\(reasoning)\(logprobs)}"
                    )
                }
            }

            if isChat, let storedChatInput, let storedAssistant {
                var messages: [OpenAIChatStoreMessage] = []
                for (index, message) in storedChatInput.enumerated() {
                    messages.append(
                        OpenAIChatStoreMessage(
                            id: "\(id)-\(index)", role: message.role,
                            content: message.content, name: message.name,
                            toolCalls: message.toolCalls))
                }
                messages.append(
                    OpenAIChatStoreMessage(
                        id: "\(id)-\(messages.count)", role: "assistant",
                        content: storedAssistant.content,
                        name: storedAssistant.name,
                        toolCalls: storedAssistant.toolCalls))
                chatStore.store(id: id, messages: messages)
            }
            let usage = usageJSON(
                promptTokens: totalPromptTokens, completionTokens: totalCompletionTokens,
                cacheReadTokens: totalCacheReadTokens,
                cacheWriteTokens: totalCacheWriteTokens)
            recordTokenUsage(
                id: id,
                endpoint: isChat ? "/v1/chat/completions" : "/v1/completions",
                model: modelID,
                inputTokens: Self.disjointInputTokens(
                    promptTokens: totalPromptTokens,
                    cacheReadTokens: totalCacheReadTokens,
                    cacheWriteTokens: totalCacheWriteTokens),
                outputTokens: totalCompletionTokens,
                cacheReadTokens: totalCacheReadTokens,
                cacheWriteTokens: totalCacheWriteTokens)
            if stream {
                if includeUsage {
                    // OpenAI sends a final chunk with an empty choices array.
                    try sendObject(
                        "{\"id\":\(jsonString(id)),\"object\":\"\(isChat ? "chat.completion.chunk" : "text_completion")\",\"created\":\(created),\"model\":\(jsonString(modelID)),\"choices\":[],\"usage\":\(usage)}"
                    )
                }
                try send("data: [DONE]\n\n")
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: streamBody
                )
            }
            let payload =
                "{\"id\":\(jsonString(id)),\"object\":\"\(isChat ? "chat.completion" : "text_completion")\",\"created\":\(created),\"model\":\(jsonString(modelID)),\"choices\":[\(choicePayloads.joined(separator: ","))],\"usage\":\(usage)}"
            return OpenAIHTTPResponse(statusCode: 200, statusText: "OK", body: Data(payload.utf8))
        } catch let error as OpenAIServerError {
            if stream, streamStarted {
                return streamFailure(error, body: streamBody, send: send)
            }
            return generationError(error)
        } catch {
            if stream, streamStarted {
                return streamFailure(error, body: streamBody, send: send)
            }
            return errorResponse(500, "Internal Server Error", "generation failed", type: "server_error")
        }
    }

    private func streamFailure(
        _ error: any Error,
        body: Data,
        send: (String) throws -> Void
    ) -> OpenAIHTTPResponse {
        var streamBody = body
        let payload = "{\"error\":{\"message\":\(jsonString(streamErrorMessage(error))),\"type\":\"server_error\"}}"
        streamBody.append(Data("data: \(payload)\n\ndata: [DONE]\n\n".utf8))
        try? send("data: \(payload)\n\n")
        try? send("data: [DONE]\n\n")
        return OpenAIHTTPResponse(
            statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: streamBody
        )
    }

    private func generationError(_ error: OpenAIServerError) -> OpenAIHTTPResponse {
        switch error {
        case .invalidRequest(let message):
            return errorResponse(400, "Bad Request", bounded(message))
        case .payloadTooLarge:
            return errorResponse(413, "Payload Too Large", "prompt exceeds the context budget")
        case .notReady:
            return errorResponse(503, "Service Unavailable", "cluster not ready", type: "service_unavailable")
        case .readTimeout:
            return errorResponse(408, "Request Timeout", "request read timed out")
        case .stopped:
            return errorResponse(503, "Service Unavailable", "server stopped", type: "service_unavailable")
        case .socketFailed:
            return errorResponse(500, "Internal Server Error", "generation failed", type: "server_error")
        case .cancelled:
            return errorResponse(499, "Client Closed Request", "client disconnected", type: "cancelled")
        case .stalled:
            return errorResponse(504, "Gateway Timeout", "generation stalled after automatic restart", type: "server_error")
        }
    }

    private func streamErrorMessage(_ error: any Error) -> String {
        if case .invalidRequest(let message) = error as? OpenAIServerError {
            return bounded(message)
        }
        return "generation failed"
    }

    /// Resolve a request's sampling parameters, applying the model card's
    /// defaults: temperature 1.0, top-p 0.95, top-k 20, fresh seed per request.
    static func resolveSampling(
        temperature: Double?, topP: Double?, topK: Int?,
        minP: Double? = nil, presencePenalty: Double? = nil,
        repetitionPenalty: Double? = nil, frequencyPenalty: Double? = nil,
        logitBias: [String: Float]? = nil, seed: Int? = nil
    ) throws -> SamplingConfiguration {
        let resolvedTemperature = temperature ?? 1.0
        guard resolvedTemperature.isFinite, resolvedTemperature >= 0 else {
            throw OpenAIServerError.invalidRequest("temperature must be a finite value >= 0")
        }
        let resolvedTopP = topP ?? 0.95
        guard resolvedTopP.isFinite, resolvedTopP > 0, resolvedTopP <= 1 else {
            throw OpenAIServerError.invalidRequest("top_p must be in (0, 1]")
        }
        let resolvedTopK = topK ?? 20
        guard resolvedTopK >= 0 else {
            throw OpenAIServerError.invalidRequest("top_k must be >= 0")
        }
        let resolvedMinP = minP ?? 0.0
        guard resolvedMinP.isFinite, resolvedMinP >= 0, resolvedMinP <= 1 else {
            throw OpenAIServerError.invalidRequest("min_p must be in [0, 1]")
        }
        let resolvedPresence = presencePenalty ?? 0.0
        guard resolvedPresence.isFinite, abs(resolvedPresence) <= 2 else {
            throw OpenAIServerError.invalidRequest("presence_penalty must be in [-2, 2]")
        }
        let resolvedRepetition = repetitionPenalty ?? 1.0
        guard resolvedRepetition.isFinite, resolvedRepetition > 0 else {
            throw OpenAIServerError.invalidRequest("repetition_penalty must be > 0")
        }
        let resolvedFrequency = frequencyPenalty ?? 0.0
        guard resolvedFrequency.isFinite, abs(resolvedFrequency) <= 2 else {
            throw OpenAIServerError.invalidRequest("frequency_penalty must be in [-2, 2]")
        }
        var resolvedBias: [Int: Float] = [:]
        if let logitBias, logitBias.count > ServeCommand.maxControlLogitBiasEntries {
            throw OpenAIServerError.invalidRequest(
                "logit_bias accepts at most \(ServeCommand.maxControlLogitBiasEntries) entries")
        }
        for (key, value) in logitBias ?? [:] {
            guard let token = Int(key), token >= 0, token < 248_320,
                value.isFinite, abs(value) <= 100
            else {
                throw OpenAIServerError.invalidRequest(
                    "logit_bias keys must be token ids and values in [-100, 100]")
            }
            resolvedBias[token] = value
        }
        let resolvedSeed =
            seed.map { UInt64(bitPattern: Int64($0)) }
            ?? UInt64.random(in: UInt64.min...UInt64.max)
        return SamplingConfiguration(
            temperature: Float(resolvedTemperature), topP: Float(resolvedTopP),
            topK: resolvedTopK, minP: Float(resolvedMinP),
            presencePenalty: Float(resolvedPresence),
            repetitionPenalty: Float(resolvedRepetition),
            frequencyPenalty: Float(resolvedFrequency), logitBias: resolvedBias,
            seed: resolvedSeed)
    }

    /// Parameters both OpenAI generation endpoints share.
    private struct OpenAICommonOptions {
        let maxTokens: Int
        let sampling: SamplingConfiguration
        let stopSequences: [String]
        let choiceCount: Int
        let includeUsage: Bool
    }

    private func resolveCommonOptions(
        maxTokens: Int?, maxCompletionTokens: Int?,
        temperature: Double?, topP: Double?, topK: Int?, minP: Double?,
        presencePenalty: Double?, repetitionPenalty: Double?, frequencyPenalty: Double?,
        logitBias: [String: Float]?, stop: OpenAIStopSequence?, n: Int?,
        streamOptions: OpenAIStreamOptions?, responseFormat: OpenAIResponseFormat?,
        logprobsAlternatives: Int?, stream: Bool, seed: Int?
    ) throws -> OpenAICommonOptions {
        // `max_completion_tokens` is the current field; `max_tokens` stays
        // accepted for older clients.
        guard let maxTokens = validatedMaxTokens(maxCompletionTokens ?? maxTokens) else {
            throw OpenAIServerError.invalidRequest(
                "max tokens must be in 1...\(Self.maxGenerationTokens)")
        }
        let choiceCount = n ?? 1
        guard (1...8).contains(choiceCount) else {
            throw OpenAIServerError.invalidRequest("n must be in 1...8")
        }
        let stopSequences = stop?.sequences ?? []
        guard stopSequences.count <= 4 else {
            throw OpenAIServerError.invalidRequest("stop accepts at most 4 sequences")
        }
        var sampling = try Self.resolveSampling(
            temperature: temperature, topP: topP, topK: topK, minP: minP,
            presencePenalty: presencePenalty, repetitionPenalty: repetitionPenalty,
            frequencyPenalty: frequencyPenalty, logitBias: logitBias, seed: seed)
        if let alternatives = logprobsAlternatives {
            guard (0...20).contains(alternatives) else {
                throw OpenAIServerError.invalidRequest("logprobs must be in 0...20")
            }
            sampling.captureLogprobs = true
            sampling.topLogprobs = alternatives
        }
        return OpenAICommonOptions(
            maxTokens: maxTokens, sampling: sampling, stopSequences: stopSequences,
            choiceCount: choiceCount,
            includeUsage: streamOptions?.includeUsage ?? false)
    }

    private static func structuredOutput(
        for format: OpenAIResponseFormat?
    ) throws -> StructuredOutputSpec? {
        guard let format, let type = format.type, !type.isEmpty else { return nil }
        switch type {
        case "text":
            return nil
        case "json_object":
            return StructuredOutputSpec()
        case "json_schema":
            guard let jsonSchema = format.jsonSchema,
                let schema = jsonSchema.schema
            else {
                throw OpenAIServerError.invalidRequest(
                    "response_format.json_schema.schema is required")
            }
            return StructuredOutputSpec(
                jsonSchema: schema, name: jsonSchema.name,
                description: jsonSchema.description, strict: jsonSchema.strict)
        default:
            throw OpenAIServerError.invalidRequest(
                "response_format type '\(type)' is not supported")
        }
    }

    private func validatedMaxTokens(_ value: Int?) -> Int? {
        let configuredDefault: Int = {
            if let raw = ProcessInfo.processInfo.environment["TTDD_DEFAULT_MAX_TOKENS"],
                let parsed = Int(raw), (1...Self.maxGenerationTokens).contains(parsed)
            {
                return parsed
            }
            return Self.defaultGenerationTokens
        }()
        let maxTokens = value ?? configuredDefault
        guard (1...Self.maxGenerationTokens).contains(maxTokens) else { return nil }
        return maxTokens
    }

    /// `logprobs` in the shape each endpoint uses, or "" when none were captured.
    private func logprobsJSON(_ logprobs: [OpenAITokenLogprob]?, isChat: Bool) -> String {
        guard let logprobs, !logprobs.isEmpty else { return "" }
        if isChat {
            return ",\"logprobs\":" + chatLogprobsObject(logprobs)
        }
        return ",\"logprobs\":" + completionLogprobsObject(logprobs, startingOffset: 0)
    }

    private func chatLogprobsObject(_ logprobs: [OpenAITokenLogprob]) -> String {
        func bytes(_ token: String) -> String {
            "[" + [UInt8](token.utf8).map(String.init).joined(separator: ",") + "]"
        }
        let items = logprobs.map { entry in
            let top = entry.top.map {
                "{\"token\":\(jsonString($0.token)),\"logprob\":\($0.logprob),\"bytes\":\(bytes($0.token))}"
            }.joined(separator: ",")
            return
                "{\"token\":\(jsonString(entry.token)),\"logprob\":\(entry.logprob),\"bytes\":\(bytes(entry.token)),\"top_logprobs\":[\(top)]}"
        }.joined(separator: ",")
        return "{\"content\":[\(items)]}"
    }

    private func completionLogprobsObject(
        _ logprobs: [OpenAITokenLogprob], startingOffset: Int
    ) -> String {
        let tokens = logprobs.map { jsonString($0.token) }.joined(separator: ",")
        let values = logprobs.map { String($0.logprob) }.joined(separator: ",")
        var cursor = startingOffset
        var offsetValues: [String] = []
        offsetValues.reserveCapacity(logprobs.count)
        for entry in logprobs {
            offsetValues.append(String(cursor))
            cursor += entry.token.count
        }
        let offsets = offsetValues.joined(separator: ",")
        let tops = logprobs.map { entry in
            "{"
                + entry.top.map {
                    "\(jsonString($0.token)):\($0.logprob)"
                }.joined(separator: ",") + "}"
        }.joined(separator: ",")
        return
            "{\"tokens\":[\(tokens)],\"token_logprobs\":[\(values)],\"top_logprobs\":[\(tops)],\"text_offset\":[\(offsets)]}"
    }

    /// Legacy `function_call` object for one call.
    private func legacyFunctionCallJSON(_ call: ParsedToolCall) -> String {
        "{\"name\":\(jsonString(call.name)),\"arguments\":\(jsonString(call.arguments))}"
    }

    /// `tool_calls` in OpenAI shape, each call with a fresh id.
    private func toolCallsJSON(
        _ calls: [ParsedToolCall], startingIndex: Int = 0, includeIndex: Bool = false,
        customToolNames: Set<String> = []
    ) -> String {
        let encoded = calls.enumerated().map { offset, call in
            let id = "call_" + UUID().uuidString.replacingOccurrences(of: "-", with: "").prefix(24)
            let index = includeIndex ? ",\"index\":\(startingIndex + offset)" : ""
            if customToolNames.contains(call.name) {
                let input = OpenAIToolCatalogBuilder.customInput(call.arguments)
                return
                    "{\"id\":\(jsonString(String(id)))\(index),\"type\":\"custom\",\"custom\":{\"name\":\(jsonString(call.name)),\"input\":\(jsonString(input))}}"
            }
            return
                "{\"id\":\(jsonString(String(id)))\(index),\"type\":\"function\",\"function\":{\"name\":\(jsonString(call.name)),\"arguments\":\(jsonString(call.arguments))}}"
        }
        return "[" + encoded.joined(separator: ",") + "]"
    }

    private func usageJSON(_ result: OpenAIGenerationResult) -> String {
        usageJSON(
            promptTokens: result.promptTokens, completionTokens: result.completionTokens,
            cacheReadTokens: result.cacheReadTokens,
            cacheWriteTokens: result.cacheWriteTokens)
    }

    private func usageJSON(
        promptTokens: Int, completionTokens: Int,
        cacheReadTokens: Int = 0, cacheWriteTokens: Int = 0
    ) -> String {
        "{\"prompt_tokens\":\(promptTokens),\"completion_tokens\":\(completionTokens),\"total_tokens\":\(promptTokens + completionTokens),\"prompt_tokens_details\":{\"cached_tokens\":\(cacheReadTokens),\"cache_write_tokens\":\(cacheWriteTokens)}}"
    }

    private func completionChunk(
        id: String,
        created: Int,
        text: String,
        finishReason: String?,
        usage: String?,
        index: Int = 0,
        logprobs: String? = nil
    ) -> String {
        let finish = finishReason.map(jsonString) ?? "null"
        let usage = usage ?? "null"
        let lp = logprobs.map { "\"logprobs\":\($0)," } ?? ""
        return
            "{\"id\":\(jsonString(id)),\"object\":\"text_completion\",\"created\":\(created),\"model\":\(jsonString(modelID)),\"choices\":[{\"text\":\(jsonString(text)),\"index\":\(index),\(lp)\"finish_reason\":\(finish)}],\"usage\":\(usage)}"
    }

    private func chatChunk(
        id: String,
        created: Int,
        delta: String,
        finishReason: String?,
        usage: String?,
        index: Int = 0,
        logprobs: String? = nil
    ) -> String {
        let finish = finishReason.map(jsonString) ?? "null"
        let usage = usage ?? "null"
        let lp = logprobs.map { "\"logprobs\":\($0)," } ?? ""
        return
            "{\"id\":\(jsonString(id)),\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\(jsonString(modelID)),\"choices\":[{\"index\":\(index),\"delta\":{\(delta)},\(lp)\"finish_reason\":\(finish)}],\"usage\":\(usage)}"
    }

    private static func defaultChatPrompt(
        messages: [OpenAIChatMessage], _ options: ChatTemplateOptions
    ) throws -> String {
        var prompt = ""
        for message in messages {
            let content = message.content.trimmingCharacters(in: .whitespacesAndNewlines)
            prompt += "<|im_start|>\(message.role)\n\(content)<|im_end|>\n"
        }
        prompt += "<|im_start|>assistant\n"
        return prompt
    }

    private func jsonResponse(_ code: Int, _ text: String, _ dict: [String: String]) -> OpenAIHTTPResponse {
        let data = (try? JSONSerialization.data(withJSONObject: dict, options: [.sortedKeys])) ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: code, statusText: text, body: data)
    }

    private func errorResponse(
        _ code: Int,
        _ text: String,
        _ message: String,
        type: String = "invalid_request_error",
        code errorCode: String? = nil
    ) -> OpenAIHTTPResponse {
        let formattedCode = APIErrorFeedback.code(status: code, legacy: errorCode)
        let legacyField = errorCode.map { ",\"legacy_code\":\(jsonString($0))" } ?? ""
        let payload =
            "{\"error\":{\"message\":\(jsonString(bounded(message))),\"type\":\(jsonString(type)),\"code\":\(jsonString(formattedCode))\(legacyField)}}"
        return OpenAIHTTPResponse(statusCode: code, statusText: text, body: Data(payload.utf8))
    }

    private func bounded(_ value: String) -> String {
        String(value.prefix(512))
    }

    private func bounded(_ error: any Error) -> String {
        bounded(String(describing: error))
    }

    private func jsonString(_ value: String) -> String {
        guard let data = try? JSONEncoder().encode(value),
            let encoded = String(data: data, encoding: .utf8)
        else { return "\"\"" }
        return encoded
    }
}

enum OpenAIHTTPRequestError: Error, Equatable {
    case malformedRequest
    case invalidContentLength
    case incompleteBody
    case payloadTooLarge
    case unsupportedTransferEncoding
    case headerTooLarge
}

struct OpenAIHTTPRequest: Equatable {
    let method: String
    let path: String
    let query: String
    let headers: [String: String]
    let body: Data

    static func parse(_ raw: Data) throws -> OpenAIHTTPRequest {
        guard let headerEnd = raw.range(of: Data("\r\n\r\n".utf8)) else {
            throw OpenAIHTTPRequestError.malformedRequest
        }
        let header = Data(raw[..<headerEnd.lowerBound])
        let parsedHeader = try parseHeaderParts(header)
        let contentLength = parsedHeader.contentLength
        let available = raw.count - headerEnd.upperBound
        guard available >= contentLength else { throw OpenAIHTTPRequestError.incompleteBody }
        guard available == contentLength else { throw OpenAIHTTPRequestError.malformedRequest }
        let parts = try requestLine(header)
        return OpenAIHTTPRequest(
            method: parts.method,
            path: parts.path,
            query: parts.query,
            headers: parsedHeader.headers,
            body: Data(raw[headerEnd.upperBound..<raw.count])
        )
    }

    static func bodyLength(header: Data) throws -> Int {
        try parseHeaderParts(header).contentLength
    }

    private static func parseHeaderParts(
        _ header: Data
    ) throws -> (contentLength: Int, headers: [String: String]) {
        let request = try requestLine(header)
        guard let text = String(data: header, encoding: .utf8) else {
            throw OpenAIHTTPRequestError.malformedRequest
        }
        let lines = text.split(separator: "\r\n", omittingEmptySubsequences: false).dropFirst()
        var contentLengths: [String] = []
        var headers: [String: String] = [:]
        for line in lines {
            guard let colon = line.firstIndex(of: ":"), colon != line.startIndex else {
                throw OpenAIHTTPRequestError.malformedRequest
            }
            let name = line[..<colon].trimmingCharacters(in: .whitespaces).lowercased()
            let value = line[line.index(after: colon)...].trimmingCharacters(in: .whitespaces)
            if name == "content-length" {
                contentLengths.append(value)
            } else if name == "transfer-encoding" {
                if value.lowercased() != "identity" {
                    throw OpenAIHTTPRequestError.unsupportedTransferEncoding
                }
            } else if !name.isEmpty {
                if let previous = headers[name], !previous.isEmpty {
                    headers[name] = previous + ", " + value
                } else {
                    headers[name] = value
                }
            }
        }
        guard contentLengths.count <= 1, let value = contentLengths.first else {
            if contentLengths.count > 1 || request.method.uppercased() == "POST" {
                throw OpenAIHTTPRequestError.invalidContentLength
            }
            return (0, headers)
        }
        guard !value.isEmpty, value.allSatisfy({ $0.isASCII && $0.isNumber }), let length = Int(value) else {
            throw OpenAIHTTPRequestError.invalidContentLength
        }
        guard length <= OpenAIClusterRouter.maxRequestBytes else {
            throw OpenAIHTTPRequestError.payloadTooLarge
        }
        return (length, headers)
    }

    private static func requestLine(
        _ header: Data
    ) throws -> (method: String, path: String, query: String) {
        guard let text = String(data: header, encoding: .utf8),
            let line = text.split(separator: "\r\n", omittingEmptySubsequences: false).first
        else { throw OpenAIHTTPRequestError.malformedRequest }
        let parts = line.split(separator: " ", omittingEmptySubsequences: false)
        guard parts.count == 3, !parts[0].isEmpty, parts[1].hasPrefix("/"),
            parts[2] == "HTTP/1.1" || parts[2] == "HTTP/1.0"
        else { throw OpenAIHTTPRequestError.malformedRequest }
        let target = String(parts[1])
        let path = target.routePath
        let query: String
        if let question = target.firstIndex(of: "?") {
            query = String(target[target.index(after: question)...])
        } else {
            query = ""
        }
        return (String(parts[0]), path, query)
    }
}

private final class OpenAIClientDisconnectWatcher: @unchecked Sendable {
    private let fd: Int32
    private let cancellation: OpenAIGenerationCancellation
    private let queue = DispatchQueue(label: "ttdd.openai.disconnect", qos: .utility)
    private let done = DispatchGroup()
    private let lock = NSLock()
    private var stopped = false

    init(fd: Int32, cancellation: OpenAIGenerationCancellation) {
        self.fd = fd
        self.cancellation = cancellation
        done.enter()
        queue.async { [self] in
            watch()
            done.leave()
        }
    }

    func stop() {
        lock.lock()
        stopped = true
        lock.unlock()
        done.wait()
    }

    private var isStopped: Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    private func watch() {
        while !isStopped {
            var descriptor = pollfd(
                fd: fd, events: Int16(POLLIN | POLLHUP | POLLERR), revents: 0)
            let result = Darwin.poll(&descriptor, 1, 200)
            if result < 0 {
                if errno == EINTR { continue }
                return
            }
            if result == 0 { continue }
            if descriptor.revents & Int16(POLLHUP | POLLERR) != 0 {
                cancellation.cancel()
                return
            }
            if descriptor.revents & Int16(POLLIN) != 0 {
                var byte: UInt8 = 0
                let count = Darwin.recv(fd, &byte, 1, MSG_PEEK)
                if count == 0 {
                    cancellation.cancel()
                    return
                }
                if count < 0, errno != EINTR, errno != EAGAIN, errno != EWOULDBLOCK {
                    cancellation.cancel()
                    return
                }
            }
        }
    }
}

internal enum OpenAIStreamBodyRetentionTLS {
    private static let key = "ttdd.openai.retainStreamBody"

    static func set(_ retain: Bool) {
        if retain {
            Thread.current.threadDictionary.removeObject(forKey: key)
        } else {
            Thread.current.threadDictionary[key] = false
        }
    }

    static func current() -> Bool {
        (Thread.current.threadDictionary[key] as? Bool) ?? true
    }
}

public final class OpenAIHTTPServer: @unchecked Sendable {
    private static let maxHeaderBytes = 128 * 1024
    public static let defaultMaxConcurrentConnections = 128
    public static let defaultWriteTimeoutSeconds: Double = 30
    public static let defaultTotalReadTimeoutSeconds: Double = 300

    private let router: OpenAIClusterRouter
    private let listenFD: Int32
    private let readTimeoutSeconds: Double
    private let totalReadTimeoutSeconds: Double
    private let writeTimeoutSeconds: Double
    private let sseKeepaliveIntervalSeconds: Double
    private let maxConcurrentConnections: Int
    public let port: UInt16
    private let lock = NSLock()
    private var stopped = false
    private var activeConnections = 0

    public init(
        host: String = "127.0.0.1",
        port: UInt16 = 0,
        router: OpenAIClusterRouter,
        readTimeoutSeconds: Double = 30,
        sseKeepaliveIntervalSeconds: Double = 5.0,
        writeTimeoutSeconds: Double = OpenAIHTTPServer.defaultWriteTimeoutSeconds,
        totalReadTimeoutSeconds: Double? = nil,
        maxConcurrentConnections: Int = OpenAIHTTPServer.defaultMaxConcurrentConnections
    ) throws {
        guard readTimeoutSeconds.isFinite, readTimeoutSeconds > 0, readTimeoutSeconds <= 3_600 else {
            throw OpenAIServerError.invalidRequest("read timeout must be in (0...3600] seconds")
        }
        guard writeTimeoutSeconds.isFinite, writeTimeoutSeconds > 0, writeTimeoutSeconds <= 3_600 else {
            throw OpenAIServerError.invalidRequest("write timeout must be in (0...3600] seconds")
        }
        guard sseKeepaliveIntervalSeconds.isFinite, sseKeepaliveIntervalSeconds > 0 else {
            throw OpenAIServerError.invalidRequest("SSE keepalive interval must be > 0 seconds")
        }
        let resolvedTotalRead = totalReadTimeoutSeconds ?? max(readTimeoutSeconds * 4, Self.defaultTotalReadTimeoutSeconds)
        guard resolvedTotalRead.isFinite, resolvedTotalRead >= readTimeoutSeconds else {
            throw OpenAIServerError.invalidRequest("total read timeout must be >= idle read timeout")
        }
        self.router = router
        self.readTimeoutSeconds = readTimeoutSeconds
        self.totalReadTimeoutSeconds = resolvedTotalRead
        self.writeTimeoutSeconds = writeTimeoutSeconds
        self.sseKeepaliveIntervalSeconds = sseKeepaliveIntervalSeconds
        self.maxConcurrentConnections = max(1, maxConcurrentConnections)
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw OpenAIServerError.socketFailed("socket", errno) }
        var yes: Int32 = 1
        _ = setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &yes, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(fd, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))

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
        guard Darwin.listen(fd, 128) == 0 else {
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

    private func acceptClient() throws -> Int32 {
        while true {
            let accepted = Darwin.accept(listenFD, nil, nil)
            if accepted >= 0 { return accepted }
            if errno == EINTR { continue }
            lock.lock()
            let wasStopped = stopped
            lock.unlock()
            if wasStopped { throw OpenAIServerError.stopped }
            throw OpenAIServerError.socketFailed("accept", errno)
        }
    }

    /// Production accept loop: accepts connections while generation is in
    /// progress and serves each one on its own thread, bounded by
    /// `maxConcurrentConnections`. The model state itself remains serialized by
    /// `OpenAIClusterRouter.sessionLock` (or the 4-slot scheduler), while status
    /// probes stay responsive and queued clients can cancel when they leave.
    public func acceptConnections() throws {
        while true {
            let client = try acceptClient()
            lock.lock()
            let admitted = activeConnections < maxConcurrentConnections
            if admitted { activeConnections += 1 }
            lock.unlock()
            if !admitted {
                let code = APIErrorFeedback.code(status: 503, legacy: "server_busy")
                let body = Data(
                    "{\"error\":{\"message\":\"server connection limit reached\",\"type\":\"service_unavailable\",\"code\":\(Self.jsonString(code)),\"legacy_code\":\"server_busy\"}}"
                        .utf8)
                let response = OpenAIHTTPResponse(
                    statusCode: 503, statusText: "Service Unavailable", body: body)
                Self.writeBestEffort(to: client, data: response.serialize(), timeoutSeconds: 2.0)
                _ = Darwin.close(client)
                continue
            }
            Thread.detachNewThread { [self] in
                defer {
                    self.lock.lock()
                    self.activeConnections = max(0, self.activeConnections - 1)
                    self.lock.unlock()
                }
                handleClient(client)
            }
        }
    }

    public func acceptOne() throws {
        let client = try acceptClient()
        handleClient(client)
    }

    private func handleClient(_ client: Int32) {
        defer { _ = Darwin.close(client) }
        var yes: Int32 = 1
        _ = setsockopt(client, SOL_SOCKET, SO_NOSIGPIPE, &yes, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(client, SOL_SOCKET, SO_KEEPALIVE, &yes, socklen_t(MemoryLayout<Int32>.size))
        var tcpKeepIdle: Int32 = 15
        _ = setsockopt(client, IPPROTO_TCP, TCP_KEEPALIVE, &tcpKeepIdle, socklen_t(MemoryLayout<Int32>.size))
        _ = setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &yes, socklen_t(MemoryLayout<Int32>.size))
        let wholeSec = Int(writeTimeoutSeconds)
        let microSec = Int32((writeTimeoutSeconds - Double(wholeSec)) * 1_000_000)
        var sndTimeout = timeval(tv_sec: wholeSec, tv_usec: max(0, microSec))
        _ = setsockopt(
            client, SOL_SOCKET, SO_SNDTIMEO, &sndTimeout,
            socklen_t(MemoryLayout<timeval>.size))

        let request: OpenAIHTTPRequest
        do {
            request = try Self.readRequest(
                client,
                readTimeoutSeconds: readTimeoutSeconds,
                totalTimeoutSeconds: totalReadTimeoutSeconds)
        } catch let error as OpenAIHTTPRequestError {
            Self.writeBestEffort(
                to: client, data: Self.response(for: error).serialize(),
                timeoutSeconds: min(5.0, writeTimeoutSeconds))
            return
        } catch OpenAIServerError.readTimeout {
            let code = APIErrorFeedback.code(status: 408)
            let body = Data(
                "{\"error\":{\"message\":\"request read timed out\",\"type\":\"invalid_request_error\",\"code\":\(Self.jsonString(code))}}"
                    .utf8)
            let response = OpenAIHTTPResponse(statusCode: 408, statusText: "Request Timeout", body: body)
            Self.writeBestEffort(
                to: client, data: response.serialize(),
                timeoutSeconds: min(5.0, writeTimeoutSeconds))
            return
        } catch OpenAIServerError.socketFailed(_, _) {
            // A peer that resets while sending a request ends only its own connection.
            return
        } catch {
            FileHandle.standardError.write(
                Data("client request read failed: \(String(describing: error))\n".utf8))
            return
        }
        let cancellation = OpenAIGenerationCancellation()
        OpenAIGenerationCancellation.setCurrent(cancellation)
        let watcher = OpenAIClientDisconnectWatcher(fd: client, cancellation: cancellation)
        defer {
            watcher.stop()
            OpenAIGenerationCancellation.setCurrent(nil)
        }
        let isAnthropicMessages = request.path.routePath == "/v1/messages"
        let keepalive = OpenAISSEKeepaliveWriter(
            client: client,
            cancellation: cancellation,
            intervalSeconds: sseKeepaliveIntervalSeconds,
            writeTimeoutSeconds: writeTimeoutSeconds,
            useAnthropicPingEvent: isAnthropicMessages
        )
        defer { keepalive.stop() }
        do {
            let response = router.handle(
                method: request.method,
                path: request.path,
                body: request.body,
                query: request.query,
                headers: request.headers,
                streamEventWriter: { event in
                    try keepalive.writeEvent(event)
                },
                streamPrefillOpenHandler: {
                    try keepalive.beginIfStreaming(true)
                },
                retainStreamBody: false
            )
            if !keepalive.hasStartedStreaming {
                try keepalive.writeRawResponse(response.serialize())
            }
        } catch OpenAIServerError.socketFailed(let operation, let code)
            where code == EPIPE || code == ECONNRESET || code == ENOTCONN || code == ETIMEDOUT || code == EAGAIN || code == EWOULDBLOCK
        {
            // The client is gone or stalled beyond `writeTimeoutSeconds`. Abort the
            // active request so the generation slot returns to the next caller.
            cancellation.cancel()
            _ = operation
            return
        } catch {
            cancellation.cancel()
            FileHandle.standardError.write(
                Data("client connection failed: \(String(describing: error))\n".utf8))
        }
    }

    static func readRequest(
        _ client: Int32,
        readTimeoutSeconds: Double,
        totalTimeoutSeconds: Double? = nil
    ) throws -> OpenAIHTTPRequest {
        let timeoutNs = UInt64(readTimeoutSeconds * 1_000_000_000)
        let totalCapSeconds = totalTimeoutSeconds ?? max(readTimeoutSeconds * 4, defaultTotalReadTimeoutSeconds)
        let totalTimeoutNs = UInt64(max(readTimeoutSeconds, totalCapSeconds) * 1_000_000_000)
        let startNs = DispatchTime.now().uptimeNanoseconds
        let absoluteDeadline = startNs + totalTimeoutNs
        var idleDeadline = min(absoluteDeadline, startNs + timeoutNs)
        var raw = Data()
        var buffer = [UInt8](repeating: 0, count: 65_536)
        var expectedCount: Int?
        while true {
            if let expectedCount, raw.count >= expectedCount { break }
            try waitReadable(client, deadline: min(idleDeadline, absoluteDeadline))
            let count = Darwin.read(client, &buffer, buffer.count)
            if count < 0 {
                if errno == EINTR { continue }
                if errno == EAGAIN || errno == EWOULDBLOCK { throw OpenAIServerError.readTimeout }
                throw OpenAIServerError.socketFailed("read", errno)
            }
            if count == 0 { throw OpenAIHTTPRequestError.incompleteBody }
            // Refresh the idle read deadline on forward progress, bounded by `absoluteDeadline`
            // so a 1-byte/29s slow-loris trickster cannot hold a connection thread forever.
            idleDeadline = min(absoluteDeadline, DispatchTime.now().uptimeNanoseconds + timeoutNs)
            raw.append(buffer, count: count)
            if raw.count > OpenAIClusterRouter.maxRequestBytes + Self.maxHeaderBytes {
                throw OpenAIHTTPRequestError.payloadTooLarge
            }
            if expectedCount == nil {
                if let headerEnd = raw.range(of: Data("\r\n\r\n".utf8)) {
                    guard headerEnd.lowerBound <= Self.maxHeaderBytes else {
                        throw OpenAIHTTPRequestError.headerTooLarge
                    }
                    let length = try OpenAIHTTPRequest.bodyLength(
                        header: Data(raw[..<headerEnd.lowerBound]))
                    expectedCount = headerEnd.upperBound + length
                } else if raw.count > Self.maxHeaderBytes {
                    throw OpenAIHTTPRequestError.headerTooLarge
                }
            }
        }
        return try OpenAIHTTPRequest.parse(raw)
    }

    private static func waitReadable(_ client: Int32, deadline: UInt64) throws {
        while true {
            let now = DispatchTime.now().uptimeNanoseconds
            guard now < deadline else { throw OpenAIServerError.readTimeout }
            let remainingMilliseconds = Int32(
                min(
                    UInt64(Int32.max), (deadline - now + 999_999) / 1_000_000
                ))
            var descriptor = pollfd(fd: client, events: Int16(POLLIN), revents: 0)
            let result = Darwin.poll(&descriptor, 1, remainingMilliseconds)
            if result > 0 { return }
            if result == 0 { throw OpenAIServerError.readTimeout }
            if errno != EINTR { throw OpenAIServerError.socketFailed("poll", errno) }
        }
    }

    static func response(for error: OpenAIHTTPRequestError) -> OpenAIHTTPResponse {
        let message: String
        let status: Int
        switch error {
        case .invalidContentLength:
            message = "invalid Content-Length"
            status = 400
        case .incompleteBody:
            message = "incomplete request body"
            status = 400
        case .payloadTooLarge:
            message = "request body exceeds \(OpenAIClusterRouter.maxRequestBytes) bytes"
            status = 413
        case .unsupportedTransferEncoding:
            message = "Transfer-Encoding is not supported"
            status = 400
        case .headerTooLarge:
            message = "request headers exceed \(Self.maxHeaderBytes) bytes"
            status = 431
        case .malformedRequest:
            message = "malformed HTTP request"
            status = 400
        }
        let text = status == 413 ? "Payload Too Large" : status == 431 ? "Request Header Fields Too Large" : "Bad Request"
        let code = APIErrorFeedback.code(status: status)
        let payload =
            "{\"error\":{\"message\":\(Self.jsonString(message)),\"type\":\"invalid_request_error\",\"code\":\(Self.jsonString(code))}}"
        return OpenAIHTTPResponse(statusCode: status, statusText: text, body: Data(payload.utf8))
    }

    private static func waitWritable(_ client: Int32, deadline: UInt64) throws {
        while true {
            let now = DispatchTime.now().uptimeNanoseconds
            guard now < deadline else { throw OpenAIServerError.socketFailed("write", ETIMEDOUT) }
            let remainingMilliseconds = Int32(
                min(
                    UInt64(Int32.max), (deadline - now + 999_999) / 1_000_000
                ))
            var descriptor = pollfd(
                fd: client, events: Int16(POLLOUT), revents: 0)
            let result = Darwin.poll(&descriptor, 1, remainingMilliseconds)
            if result > 0 {
                if descriptor.revents & Int16(POLLERR | POLLNVAL) != 0,
                    descriptor.revents & Int16(POLLOUT) == 0
                {
                    throw OpenAIServerError.socketFailed("write", EPIPE)
                }
                return
            }
            if result == 0 { throw OpenAIServerError.socketFailed("write", ETIMEDOUT) }
            if errno != EINTR { throw OpenAIServerError.socketFailed("poll", errno) }
        }
    }

    static func writeAll(
        to client: Int32,
        data: Data,
        timeoutSeconds: Double = OpenAIHTTPServer.defaultWriteTimeoutSeconds
    ) throws {
        let timeoutNs = UInt64(max(0.1, timeoutSeconds) * 1_000_000_000)
        try data.withUnsafeBytes { pointer in
            guard let base = pointer.baseAddress else { return }
            var sent = 0
            var deadline = DispatchTime.now().uptimeNanoseconds + timeoutNs
            while sent < data.count {
                try waitWritable(client, deadline: deadline)
                let written = Darwin.write(client, base.advanced(by: sent), data.count - sent)
                if written > 0 {
                    sent += written
                    deadline = DispatchTime.now().uptimeNanoseconds + timeoutNs
                } else if written < 0, errno == EINTR {
                    continue
                } else if written < 0, errno == EAGAIN || errno == EWOULDBLOCK {
                    if DispatchTime.now().uptimeNanoseconds >= deadline {
                        throw OpenAIServerError.socketFailed("write", ETIMEDOUT)
                    }
                    continue
                } else {
                    throw OpenAIServerError.socketFailed("write", written == 0 ? EPIPE : errno)
                }
            }
        }
    }

    private static func writeBestEffort(
        to client: Int32,
        data: Data,
        timeoutSeconds: Double = 5.0
    ) {
        do {
            try Self.writeAll(to: client, data: data, timeoutSeconds: timeoutSeconds)
        } catch OpenAIServerError.socketFailed(_, _) {
            // The peer is already gone; the request error response needs no further handling.
        } catch {
            // Preserve unexpected internal errors for the serving loop.
            FileHandle.standardError.write(Data("client error response write failed\n".utf8))
        }
    }

    private static func jsonString(_ value: String) -> String {
        guard let data = try? JSONEncoder().encode(value),
            let encoded = String(data: data, encoding: .utf8)
        else { return "\"\"" }
        return encoded
    }
}

/// Thread-safe SSE response writer that flushes `200 OK` `text/event-stream` headers on the first
/// event and emits periodic `: ttdd-keepalive\n\n` SSE comment heartbeats every 5 seconds whenever
/// an active stream is quiet (e.g., during multi-chunk cold prefill), preventing 30-second client
/// HTTP/SSE idle timeouts without altering any parsed SSE event stream.
private final class OpenAISSEKeepaliveWriter: @unchecked Sendable {
    private static let keepaliveComment = Data(": ttdd-keepalive\n\n".utf8)
    private static let anthropicPingFrame = Data(
        "event: ping\ndata: {\"type\":\"ping\"}\n\n".utf8)

    private let client: Int32
    private let cancellation: OpenAIGenerationCancellation
    private let intervalSeconds: Double
    private let writeTimeoutSeconds: Double
    private let quietThresholdNs: UInt64
    private let useAnthropicPingEvent: Bool
    private let lock = NSLock()
    private let queue = DispatchQueue(label: "ttdd.openai.sse-keepalive", qos: .utility)
    private var timer: DispatchSourceTimer?
    private var streamStarted = false
    private var firstEventSent = false
    private var stopped = false
    private var lastWriteNs: UInt64 = 0

    init(
        client: Int32,
        cancellation: OpenAIGenerationCancellation,
        intervalSeconds: Double = 5.0,
        writeTimeoutSeconds: Double = OpenAIHTTPServer.defaultWriteTimeoutSeconds,
        useAnthropicPingEvent: Bool = false
    ) {
        self.client = client
        self.cancellation = cancellation
        self.intervalSeconds = intervalSeconds
        self.writeTimeoutSeconds = writeTimeoutSeconds
        self.quietThresholdNs = UInt64(max(0.05, intervalSeconds * 0.8) * 1_000_000_000)
        self.useAnthropicPingEvent = useAnthropicPingEvent
    }

    var hasStartedStreaming: Bool {
        lock.lock()
        defer { lock.unlock() }
        return streamStarted
    }

    func beginIfStreaming(_ isStreamingRequest: Bool) throws {
        guard isStreamingRequest else { return }
        lock.lock()
        defer { lock.unlock() }
        guard !stopped, !streamStarted else { return }
        let header = OpenAIHTTPResponse(
            statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: Data()
        ).serializeStreamingHeaders()
        try OpenAIHTTPServer.writeAll(to: client, data: header, timeoutSeconds: writeTimeoutSeconds)
        try OpenAIHTTPServer.writeAll(
            to: client, data: Self.keepaliveComment, timeoutSeconds: writeTimeoutSeconds)
        streamStarted = true
        lastWriteNs = DispatchTime.now().uptimeNanoseconds
        startTimerLocked()
    }

    func writeEvent(_ event: Data) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped else { return }
        if !streamStarted {
            let header = OpenAIHTTPResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream", body: Data()
            ).serializeStreamingHeaders()
            try OpenAIHTTPServer.writeAll(
                to: client, data: header, timeoutSeconds: writeTimeoutSeconds)
            streamStarted = true
            startTimerLocked()
        }
        try OpenAIHTTPServer.writeAll(
            to: client, data: event, timeoutSeconds: writeTimeoutSeconds)
        firstEventSent = true
        lastWriteNs = DispatchTime.now().uptimeNanoseconds
    }

    func writeRawResponse(_ payload: Data) throws {
        lock.lock()
        defer { lock.unlock() }
        guard !stopped, !streamStarted else { return }
        try OpenAIHTTPServer.writeAll(
            to: client, data: payload, timeoutSeconds: writeTimeoutSeconds)
        lastWriteNs = DispatchTime.now().uptimeNanoseconds
    }

    func stop() {
        let activeTimer: DispatchSourceTimer?
        lock.lock()
        stopped = true
        activeTimer = timer
        timer = nil
        lock.unlock()
        activeTimer?.cancel()
    }

    private func startTimerLocked() {
        guard timer == nil else { return }
        let source = DispatchSource.makeTimerSource(queue: queue)
        source.schedule(deadline: .now() + intervalSeconds, repeating: intervalSeconds)
        source.setEventHandler { [weak self] in
            self?.sendKeepaliveIfQuiet()
        }
        timer = source
        source.resume()
    }

    private func sendKeepaliveIfQuiet() {
        lock.lock()
        guard streamStarted, !stopped else {
            lock.unlock()
            return
        }
        let now = DispatchTime.now().uptimeNanoseconds
        guard now >= lastWriteNs + quietThresholdNs else {
            lock.unlock()
            return
        }
        // Before `message_start` is sent on `/v1/messages`, keep the stream alive with
        // an SSE comment so `message_start` remains the very first typed Anthropic event;
        // once `message_start` has been emitted, send Anthropic's spec-native `ping` event!
        let heartbeat =
            (useAnthropicPingEvent && firstEventSent)
            ? Self.anthropicPingFrame
            : Self.keepaliveComment
        do {
            try OpenAIHTTPServer.writeAll(
                to: client, data: heartbeat, timeoutSeconds: writeTimeoutSeconds)
            lastWriteNs = now
            lock.unlock()
        } catch {
            stopped = true
            let activeTimer = timer
            timer = nil
            lock.unlock()
            activeTimer?.cancel()
            cancellation.cancel()
        }
    }
}
