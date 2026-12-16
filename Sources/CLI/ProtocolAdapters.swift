import Foundation
import Runtime

/// OpenAI Responses API and Anthropic Messages API adapters.
///
/// Codex 0.174 requires the Responses API and Claude Code requires Anthropic
/// Messages; both are mapped onto the same prompt/attachment pipeline as chat
/// completions. The shapes follow the published schemas (and the sister
/// project's server implementation): every documented request field is decoded
/// so an unknown field is ignored rather than fatal, response objects carry the
/// documented fields, and streaming uses the documented event sets.
///
/// Scope: text, image, PDF and video input. Function tools and Responses custom
/// tools are mapped onto the Qwen tool-call template and emitted back in each
/// protocol's shape; the cluster does not execute tools. Remote media URLs are
/// fetched with public-address and size limits. Server-side built-in tools are
/// forwarded to Qwen Cloud when that opt-in gateway is configured; otherwise
/// they fail with a spec-shaped error instead of silently running locally.
/// SSE framing shared by the Responses and Anthropic streaming emitters.
private func protocolSSEFrame(event: String, object: [String: Any]) -> Data {
    let body =
        (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
        ?? Data("{}".utf8)
    let event = event.containsHTTPLineBreak ? "error" : event
    var data = Data("event: \(event)\ndata: ".utf8)
    data.append(body)
    data.append(Data("\n\n".utf8))
    return data
}

/// Incremental Responses SSE emitter. It owns response item IDs and output
/// indices so the live event stream and the final response object agree.
private final class OpenAIResponsesSSEStream {
    private let writer: ((Data) throws -> Void)?
    private let inProgressResponse: [String: Any]
    private var sequence = 0
    private var reasoningActive = false
    private var messageActive = false
    private var reasoningFinalized = false
    private var messageFinalized = false
    private let messageID: String
    private let reasoningID: String

    private(set) var body = Data()
    private(set) var started = false
    private(set) var nextOutputIndex = 0
    private(set) var reasoningIndex: Int?
    private(set) var messageIndex: Int?
    private(set) var reasoningText = ""
    private(set) var messageText = ""
    var hasMessage: Bool { messageActive }

    init(
        messageID: String, reasoningID: String, inProgressResponse: [String: Any],
        writer: ((Data) throws -> Void)?
    ) {
        self.messageID = messageID
        self.reasoningID = reasoningID
        self.inProgressResponse = inProgressResponse
        self.writer = writer
    }

    func startIfNeeded() throws {
        guard !started else { return }
        started = true
        try send("response.created", ["response": inProgressResponse])
        try send("response.in_progress", ["response": inProgressResponse])
    }

    func emitReasoning(_ text: String) throws {
        guard !text.isEmpty else { return }
        try startIfNeeded()
        if !reasoningActive {
            reasoningActive = true
            let index = nextOutputIndex
            reasoningIndex = index
            nextOutputIndex += 1
            try send(
                "response.output_item.added",
                [
                    "output_index": index,
                    "item": [
                        "id": reasoningID, "type": "reasoning", "status": "in_progress",
                        "summary": [] as [Any]
                    ]
                ])
            try send(
                "response.reasoning_summary_part.added",
                [
                    "item_id": reasoningID, "output_index": index,
                    "summary_index": 0,
                    "part": ["type": "summary_text", "text": ""]
                ])
        }
        guard let index = reasoningIndex else { return }
        reasoningText += text
        try send(
            "response.reasoning_summary_text.delta",
            [
                "item_id": reasoningID, "output_index": index,
                "summary_index": 0, "delta": text
            ])
    }

    func openMessageIfNeeded() throws {
        guard !messageActive else { return }
        try startIfNeeded()
        messageActive = true
        let index = nextOutputIndex
        messageIndex = index
        nextOutputIndex += 1
        try send(
            "response.output_item.added",
            [
                "output_index": index,
                "item": [
                    "id": messageID, "type": "message", "status": "in_progress",
                    "role": "assistant", "content": [] as [Any]
                ]
            ])
        try send(
            "response.content_part.added",
            [
                "item_id": messageID, "output_index": index,
                "content_index": 0,
                "part": ["type": "output_text", "text": "", "annotations": [] as [Any]]
            ])
    }

    func emitText(_ text: String) throws {
        guard !text.isEmpty else { return }
        try openMessageIfNeeded()
        guard let index = messageIndex else { return }
        messageText += text
        try send(
            "response.output_text.delta",
            [
                "item_id": messageID, "output_index": index,
                "content_index": 0, "delta": text
            ])
    }

    var finalReasoningItem: [String: Any]? {
        guard reasoningActive else { return nil }
        return [
            "id": reasoningID, "type": "reasoning", "status": "completed",
            "summary": [["type": "summary_text", "text": reasoningText]]
        ]
    }

    var finalMessageItem: [String: Any]? {
        guard messageActive else { return nil }
        return [
            "id": messageID, "type": "message", "status": "completed",
            "role": "assistant",
            "content": [
                ["type": "output_text", "text": messageText, "annotations": [] as [Any]]
            ]
        ]
    }

    func finalizeReasoning() throws {
        guard reasoningActive, !reasoningFinalized, let index = reasoningIndex else { return }
        try send(
            "response.reasoning_summary_text.done",
            [
                "item_id": reasoningID, "output_index": index,
                "summary_index": 0, "text": reasoningText
            ])
        try send(
            "response.reasoning_summary_part.done",
            [
                "item_id": reasoningID, "output_index": index,
                "summary_index": 0,
                "part": ["type": "summary_text", "text": reasoningText]
            ])
        if let item = finalReasoningItem {
            try send(
                "response.output_item.done",
                ["output_index": index, "item": item])
        }
        reasoningFinalized = true
    }

    func finalizeMessage() throws {
        guard messageActive, !messageFinalized, let index = messageIndex else { return }
        try send(
            "response.output_text.done",
            [
                "item_id": messageID, "output_index": index,
                "content_index": 0, "text": messageText
            ])
        try send(
            "response.content_part.done",
            [
                "item_id": messageID, "output_index": index,
                "content_index": 0,
                "part": ["type": "output_text", "text": messageText, "annotations": [] as [Any]]
            ])
        if let item = finalMessageItem {
            try send(
                "response.output_item.done",
                ["output_index": index, "item": item])
        }
        messageFinalized = true
    }

    func emitToolItems(_ items: [[String: Any]]) throws {
        for item in items {
            _ = try emitToolItem(item)
        }
    }

    @discardableResult
    func emitToolItem(_ item: [String: Any]) throws -> Int {
        try startIfNeeded()
        let itemID = item["id"] as? String ?? ""
        let outputIndex = nextOutputIndex
        nextOutputIndex += 1
        let custom = item["type"] as? String == "custom_tool_call"
        var inProgress = item
        inProgress["status"] = "in_progress"
        if custom {
            inProgress["input"] = ""
        } else {
            inProgress["arguments"] = ""
        }
        try send(
            "response.output_item.added",
            ["output_index": outputIndex, "item": inProgress])
        if custom {
            let input = item["input"] as? String ?? ""
            try send(
                "response.custom_tool_call_input.delta",
                ["item_id": itemID, "output_index": outputIndex, "delta": input])
            try send(
                "response.custom_tool_call_input.done",
                ["item_id": itemID, "output_index": outputIndex, "input": input])
        } else {
            let arguments = item["arguments"] as? String ?? ""
            try send(
                "response.function_call_arguments.delta",
                ["item_id": itemID, "output_index": outputIndex, "delta": arguments])
            try send(
                "response.function_call_arguments.done",
                ["item_id": itemID, "output_index": outputIndex, "arguments": arguments])
        }
        try send(
            "response.output_item.done",
            ["output_index": outputIndex, "item": item])
        return outputIndex
    }

    func complete(response: [String: Any]) throws {
        try startIfNeeded()
        try send("response.completed", ["response": response])
    }

    func fail(message: String) throws {
        guard started else { return }
        try send(
            "error",
            [
                "code": "server_error", "message": message, "param": NSNull()
            ])
    }

    private func send(_ type: String, _ fields: [String: Any]) throws {
        var object = fields
        object["type"] = type
        let event = protocolSSEFrame(event: type, object: object)
        body.append(event)
        try writer?(event)
    }
}


/// Incremental Anthropic Messages SSE emitter. The final usage and stop reason
/// are sent in message_delta after the content blocks are complete.
private final class OpenAIAnthropicSSEStream {
    private let writer: ((Data) throws -> Void)?
    private let messageID: String
    private let modelID: String
    private var started = false
    private var thinkingStarted = false
    private var thinkingFinalized = false
    private var textStarted = false
    private var textFinalized = false
    private var thinkingIndex: Int?
    private var textIndex: Int?
    private var nextBlockIndex = 0

    private(set) var body = Data()
    private(set) var reasoningText = ""
    private(set) var textContent = ""
    var startedStreaming: Bool { started }
    var hasText: Bool { textStarted }
    var hasReasoning: Bool { thinkingStarted }

    init(messageID: String, modelID: String, writer: ((Data) throws -> Void)?) {
        self.messageID = messageID
        self.modelID = modelID
        self.writer = writer
    }

    func startIfNeeded() throws {
        guard !started else { return }
        started = true
        try send(
            "message_start",
            [
                "message": [
                    "id": messageID, "type": "message", "role": "assistant",
                    "model": modelID, "content": [] as [Any], "stop_reason": NSNull(),
                    "stop_sequence": NSNull(),
                    "usage": ["input_tokens": 0, "output_tokens": 0]
                ]
            ])
        try send("ping", [:])
    }

    func emitReasoning(_ text: String) throws {
        guard !text.isEmpty else { return }
        try startIfNeeded()
        if !thinkingStarted || thinkingFinalized {
            thinkingStarted = true
            thinkingFinalized = false
            let index = nextBlockIndex
            thinkingIndex = index
            nextBlockIndex += 1
            try send(
                "content_block_start",
                [
                    "index": index,
                    "content_block": [
                        "type": "thinking", "thinking": "", "signature": ""
                    ]
                ])
        }
        guard let index = thinkingIndex else { return }
        reasoningText += text
        try send(
            "content_block_delta",
            [
                "index": index,
                "delta": ["type": "thinking_delta", "thinking": text]
            ])
    }

    func openTextIfNeeded() throws {
        guard !textStarted || textFinalized else { return }
        try startIfNeeded()
        textStarted = true
        textFinalized = false
        let index = nextBlockIndex
        textIndex = index
        nextBlockIndex += 1
        try send(
            "content_block_start",
            [
                "index": index,
                "content_block": ["type": "text", "text": ""]
            ])
    }

    func emitText(_ text: String) throws {
        guard !text.isEmpty else { return }
        try openTextIfNeeded()
        guard let index = textIndex else { return }
        textContent += text
        try send(
            "content_block_delta",
            [
                "index": index,
                "delta": ["type": "text_delta", "text": text]
            ])
    }

    func finalizeReasoning() throws {
        guard thinkingStarted, !thinkingFinalized, let index = thinkingIndex else { return }
        try send(
            "content_block_delta",
            [
                "index": index,
                "delta": [
                    "type": "signature_delta",
                    "signature": AnthropicThinkingSignature.sign(reasoningText)
                ]
            ])
        try send("content_block_stop", ["index": index])
        thinkingFinalized = true
    }

    func finalizeText() throws {
        guard textStarted, !textFinalized, let index = textIndex else { return }
        try send("content_block_stop", ["index": index])
        textFinalized = true
    }

    func emitTools(_ tools: [(id: String, name: String, arguments: String, input: Any)]) throws {
        guard !tools.isEmpty else { return }
        // A tool block is a new content block. Close any live reasoning/text
        // block first so the SSE event sequence remains valid Anthropic
        // Messages; later text/reasoning opens a fresh block.
        try finalizeReasoning()
        try finalizeText()
        try startIfNeeded()
        for tool in tools {
            let index = nextBlockIndex
            nextBlockIndex += 1
            try send(
                "content_block_start",
                [
                    "index": index,
                    "content_block": [
                        "type": "tool_use", "id": tool.id, "name": tool.name,
                        "input": [:] as [String: Any]
                    ]
                ])
            try send(
                "content_block_delta",
                [
                    "index": index,
                    "delta": ["type": "input_json_delta", "partial_json": tool.arguments]
                ])
            try send("content_block_stop", ["index": index])
        }
    }

    func complete(stopReason: String, inputTokens: Int, outputTokens: Int) throws {
        try startIfNeeded()
        try send(
            "message_delta",
            [
                "delta": ["stop_reason": stopReason, "stop_sequence": NSNull()],
                "usage": [
                    "input_tokens": inputTokens,
                    "output_tokens": outputTokens,
                    "cache_creation_input_tokens": 0,
                    "cache_read_input_tokens": 0
                ]
            ])
        try send("message_stop", [:])
    }

    func fail(message: String) throws {
        guard started else { return }
        try send(
            "error",
            [
                "error": ["type": "api_error", "message": message]
            ])
    }

    private func send(_ type: String, _ fields: [String: Any]) throws {
        var object = fields
        object["type"] = type
        let event = protocolSSEFrame(event: type, object: object)
        body.append(event)
        try writer?(event)
    }
}


extension OpenAIClusterRouter {
    // MARK: - Shared helpers

    private enum ProtocolMediaError: Error, Equatable {
        case invalidBase64
        case emptyMedia
        case remoteFetchFailed(String)
        case invalidThinkingSignature
        case unsupportedMedia
        case missingMediaSource
    }

    private enum MediaKind: Equatable {
        case image
        case pdf
        case video
    }

    private struct MediaPayload {
        let kind: MediaKind
        let data: Data
    }

    private struct FlexibleURL: Decodable {
        let url: String

        init(from decoder: Decoder) throws {
            let container = try decoder.singleValueContainer()
            if let text = try? container.decode(String.self) {
                self.url = text
                return
            }
            struct Box: Decodable { let url: String }
            self.url = try container.decode(Box.self).url
        }
    }

    private func mediaKind(for mime: String) -> MediaKind? {
        let normalized = mime.lowercased().split(separator: ";").first.map(String.init) ?? ""
        if normalized.hasPrefix("image/") { return .image }
        if normalized.contains("pdf") { return .pdf }
        if normalized.hasPrefix("video/") { return .video }
        return nil
    }

    private func decodeBase64(_ raw: String) -> Data? {
        let stripped = raw.components(separatedBy: .whitespacesAndNewlines).joined()
        guard !stripped.isEmpty else { return nil }
        return Data(base64Encoded: stripped)
    }

    private func decodeMedia(_ raw: String, defaultMime: String) throws -> MediaPayload {
        let mime: String
        let data: Data
        if raw.hasPrefix("data:") {
            guard let comma = raw.firstIndex(of: ",") else {
                throw ProtocolMediaError.invalidBase64
            }
            let meta = String(raw[raw.startIndex..<comma].dropFirst(5)).lowercased()
            mime = meta.split(separator: ";").first.map(String.init) ?? defaultMime
            guard let decoded = decodeBase64(String(raw[raw.index(after: comma)...])) else {
                throw ProtocolMediaError.invalidBase64
            }
            data = decoded
        } else if raw.contains("://") {
            do {
                let fetched = try RemoteMediaFetcher.fetch(raw, defaultMime: defaultMime)
                mime = fetched.mime
                data = fetched.data
            } catch {
                throw ProtocolMediaError.remoteFetchFailed(String(describing: error))
            }
        } else {
            guard let decoded = decodeBase64(raw) else {
                throw ProtocolMediaError.invalidBase64
            }
            mime = defaultMime
            data = decoded
        }
        guard !data.isEmpty else { throw ProtocolMediaError.emptyMedia }
        guard let kind = mediaKind(for: mime) else {
            throw ProtocolMediaError.unsupportedMedia
        }
        return MediaPayload(kind: kind, data: data)
    }

    private func attachment(for payload: MediaPayload) -> OpenAIMediaAttachment {
        switch payload.kind {
        case .image: return .image(payload.data)
        case .pdf: return .pdf(payload.data)
        case .video: return .video(payload.data)
        }
    }

    private func mediaErrorMessage(_ error: any Error) -> String {
        if let mediaError = error as? ProtocolMediaError {
            switch mediaError {
            case .remoteFetchFailed(let detail):
                return "remote media URL fetch failed: \(detail)"
            case .invalidThinkingSignature:
                return "thinking signature verification failed"
            default:
                return "unsupported or invalid media input"
            }
        }
        return "unsupported or invalid media input"
    }

    private func defaultMime(forFilename filename: String?, fallback: String) -> String {
        guard let filename else { return fallback }
        let name = filename.lowercased()
        if name.hasSuffix(".pdf") { return "application/pdf" }
        if name.hasSuffix(".png") { return "image/png" }
        if name.hasSuffix(".jpg") || name.hasSuffix(".jpeg") { return "image/jpeg" }
        if name.hasSuffix(".webp") { return "image/webp" }
        if name.hasSuffix(".gif") { return "image/gif" }
        if name.hasSuffix(".mp4") { return "video/mp4" }
        if name.hasSuffix(".mov") { return "video/quicktime" }
        if name.hasSuffix(".webm") { return "video/webm" }
        return fallback
    }

    private func frame(event: String, object: [String: Any]) -> Data {
        protocolSSEFrame(event: event, object: object)
    }

    private func jsonResponse(
        _ object: [String: Any], status: Int = 200, statusText: String = "OK"
    ) -> OpenAIHTTPResponse {
        let data =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: status, statusText: statusText, body: data)
    }

    private func openAIError(
        _ message: String, status: Int = 400, statusText: String = "Bad Request",
        type: String = "invalid_request_error", code: String? = nil
    ) -> OpenAIHTTPResponse {
        jsonResponse(
            [
                "error": [
                    "message": message, "type": type,
                    "param": NSNull(), "code": code.map { $0 as Any } ?? NSNull()
                ]
            ],
            status: status, statusText: statusText)
    }

    private func anthropicError(
        _ message: String, type: String = "invalid_request_error", status: Int = 400,
        statusText: String = "Bad Request"
    ) -> OpenAIHTTPResponse {
        jsonResponse(
            ["type": "error", "error": ["type": type, "message": message]],
            status: status, statusText: statusText)
    }

    private var adapterTokenCap: Int? {
        guard let raw = ProcessInfo.processInfo.environment["TTDD_ADAPTER_MAX_TOKENS"],
            let value = Int(raw), value > 0
        else { return nil }
        return value
    }

    private func cappedTokens(_ requested: Int) -> Int {
        let value = min(max(requested, 1), 32_768)
        guard let cap = adapterTokenCap else { return value }
        return min(value, cap)
    }

    private enum GenerationEvent {
        case reasoning(String)
        case content(String)
    }

    private func generate(
        messages: [OpenAIChatMessage], maxTokens: Int,
        stopSequences: [String] = [], sampling: SamplingConfiguration = .greedy,
        templateOptions: ChatTemplateOptions = ChatTemplateOptions(preserveThinking: true),
        toolCallPrefill: String? = nil,
        constraint: GenerationConstraint? = nil,
        eventHandler: ((GenerationEvent) throws -> Void)? = nil
    ) throws -> (result: OpenAIGenerationResult, text: String, reasoning: String?, stop: String) {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        applySampling(sampling)
        defer { applySampling(.greedy) }
        applyConstraint(constraint)
        defer { applyConstraint(nil) }
        var prompt = try chatPromptFormatter(messages, templateOptions)
        let promptOpensScratchpad = QwenReasoningSplitter.opensScratchpad(prompt)
        let attachments = messages.flatMap(\.attachments)
        if !attachments.isEmpty,
            !prompt.contains("<|vision_start|><|image_pad|><|vision_end|>"),
            !prompt.contains("<|vision_start|><|video_pad|><|vision_end|>")
        {
            // Fallback for a custom formatter that dropped inline media markers.
            let markers = attachments.map { attachment -> String in
                switch attachment {
                case .video:
                    return "<|vision_start|><|video_pad|><|vision_end|>"
                case .image, .pdf:
                    return "<|vision_start|><|image_pad|><|vision_end|>"
                }
            }.joined()
            if let range = prompt.range(of: "<|im_start|>assistant", options: .backwards) {
                prompt.insert(contentsOf: markers, at: range.lowerBound)
            } else {
                prompt += markers
            }
        }
        if let toolCallPrefill { prompt += toolCallPrefill }
        let trace = ProcessInfo.processInfo.environment["TTDD_ADAPTER_TRACE"] == "1"
        if trace {
            FileHandle.standardError.write(
                Data(
                    "adapter prompt chars=\(prompt.count) messages=\(messages.count) attachments=\(attachments.count) max=\(maxTokens)\n"
                        .utf8))
        }
        let started = DispatchTime.now().uptimeNanoseconds
        let result: OpenAIGenerationResult
        var liveSplitter: QwenReasoningSplitter?
        if let eventHandler {
            var splitter = QwenReasoningSplitter(startsInScratchpad: promptOpensScratchpad)
            var stopFilter = StopSequenceFilter(stopSequences)
            func forward(_ events: [QwenReasoningSplitter.Event]) throws {
                for event in events {
                    switch event {
                    case .reasoning(let text):
                        try eventHandler(.reasoning(text))
                    case .content(let text):
                        let safe = stopFilter.feed(text)
                        if !safe.isEmpty { try eventHandler(.content(safe)) }
                    }
                }
            }
            if let toolCallPrefill {
                try forward(splitter.consume(toolCallPrefill))
            }
            if let events = generateTextWithEvents {
                result = try events(prompt, attachments, maxTokens) { delta in
                    try forward(splitter.consume(delta.text))
                }
            } else {
                result = try generateText(prompt, attachments, maxTokens) { delta in
                    try forward(splitter.consume(delta))
                }
            }
            try forward(splitter.finish())
            let tail = stopFilter.finish()
            if !tail.isEmpty { try eventHandler(.content(tail)) }
            liveSplitter = splitter
        } else {
            result = try generateText(prompt, attachments, maxTokens) { _ in }
        }
        if trace {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
            FileHandle.standardError.write(
                Data(
                    "adapter done ms=\(Int(ms)) prompt_tokens=\(result.promptTokens) completion=\(result.completionTokens)\n".utf8))
        }
        // The adapters surface the answer only; the scratchpad is dropped here
        // rather than leaking `<think>` into a protocol's text field.
        let split: QwenReasoningSplit
        if let liveSplitter {
            split = liveSplitter.split
        } else {
            split = QwenReasoningSplitter.split(
                (toolCallPrefill ?? "") + result.text,
                startsInScratchpad: promptOpensScratchpad)
        }
        var text = split.content
        var stop = result.finishReason == .length ? "max_tokens" : "end_turn"
        let earliest = stopSequences.compactMap { sequence in
            sequence.isEmpty ? nil : text.range(of: sequence)?.lowerBound
        }.min()
        if let earliest {
            text = String(text[..<earliest])
            stop = "stop_sequence"
        }
        return (result, text, split.optionalReasoning, stop)
    }

    // MARK: - OpenAI Responses API

    private struct ResponsesRequest: Decodable {
        struct ContentPart: Decodable {
            let type: String?
            let text: String?
            let imageURL: FlexibleURL?
            let fileData: String?
            let fileURL: String?
            let filename: String?
            let videoURL: FlexibleURL?

            enum CodingKeys: String, CodingKey {
                case type, text, filename
                case imageURL = "image_url"
                case fileData = "file_data"
                case fileURL = "file_url"
                case videoURL = "video_url"
            }
        }

        enum Content: Decodable {
            case text(String)
            case parts([ContentPart])

            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let text = try? container.decode(String.self) {
                    self = .text(text)
                } else {
                    self = .parts(try container.decode([ContentPart].self))
                }
            }
        }

        struct Item: Decodable {
            let type: String?
            let role: String?
            let content: Content?
            let summary: Content?
            let id: String?
            let callID: String?
            let name: String?
            let arguments: String?
            let input: String?
            let output: Content?
            let namespace: String?
            let tools: [SendableJSON]?
            let encryptedContent: String?

            enum CodingKeys: String, CodingKey {
                case type, role, content, summary, id, name, arguments, input, output, namespace
                case tools
                case callID = "call_id"
                case encryptedContent = "encrypted_content"
            }
        }

        enum Input: Decodable {
            case text(String)
            case items([Item])

            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let text = try? container.decode(String.self) {
                    self = .text(text)
                } else {
                    self = .items(try container.decode([Item].self))
                }
            }
        }

        let model: String?
        let instructions: String?
        let input: Input?
        let maxOutputTokens: Int?
        let stream: Bool?
        let preserveThinking: Bool?
        let store: Bool?
        let temperature: Double?
        let topP: Double?
        let previousResponseID: String?
        let parallelToolCalls: Bool?
        let maxToolCalls: Int?
        let truncation: String?
        let metadata: [String: String]?
        let tools: [SendableJSON]?
        let toolChoice: SendableJSON?
        struct Reasoning: Decodable { let effort: String? }
        let reasoning: Reasoning?
        struct TextConfig: Decodable {
            struct Format: Decodable {
                let type: String?
                let name: String?
                let description: String?
                let schema: SendableJSON?
                let strict: Bool?
                let jsonSchema: OpenAIJSONSchema?

                enum CodingKeys: String, CodingKey {
                    case type, name, description, schema, strict
                    case jsonSchema = "json_schema"
                }
            }
            let format: Format?
        }
        let text: TextConfig?

        enum CodingKeys: String, CodingKey {
            case model, instructions, input, stream, store, temperature, truncation, metadata
            case maxOutputTokens = "max_output_tokens"
            case preserveThinking = "preserve_thinking"
            case topP = "top_p"
            case previousResponseID = "previous_response_id"
            case parallelToolCalls = "parallel_tool_calls"
            case maxToolCalls = "max_tool_calls"
            case tools
            case toolChoice = "tool_choice"
            case reasoning, text
        }
    }

    private static func mediaMarker(for attachment: OpenAIMediaAttachment) -> String {
        switch attachment {
        case .video:
            return "<|vision_start|><|video_pad|><|vision_end|>"
        case .image, .pdf:
            return "<|vision_start|><|image_pad|><|vision_end|>"
        }
    }

    private func responsesStructuredOutput(
        _ format: ResponsesRequest.TextConfig.Format?
    ) throws -> StructuredOutputSpec? {
        guard let format, let type = format.type, !type.isEmpty else { return nil }
        switch type {
        case "text":
            return nil
        case "json_object":
            return StructuredOutputSpec()
        case "json_schema":
            guard let schema = format.schema ?? format.jsonSchema?.schema else {
                throw OpenAIServerError.invalidRequest(
                    "text.format.schema is required for json_schema")
            }
            return StructuredOutputSpec(
                jsonSchema: schema, name: format.name ?? format.jsonSchema?.name,
                description: format.description ?? format.jsonSchema?.description,
                strict: format.strict ?? format.jsonSchema?.strict)
        default:
            throw OpenAIServerError.invalidRequest(
                "text.format '\(type)' is not supported")
        }
    }

    private func responsesContent(
        _ content: ResponsesRequest.Content?
    ) throws -> (String, [OpenAIMediaAttachment]) {
        guard let content else { return ("", []) }
        switch content {
        case .text(let text):
            return (text, [])
        case .parts(let parts):
            var text = ""
            var attachments: [OpenAIMediaAttachment] = []
            for part in parts {
                switch part.type {
                case "input_text", "text", "output_text", "reasoning_text", "summary_text":
                    text += part.text ?? ""
                case "input_image":
                    guard let raw = part.imageURL?.url else {
                        throw ProtocolMediaError.missingMediaSource
                    }
                    let payload = try decodeMedia(raw, defaultMime: "image/png")
                    guard payload.kind == .image else {
                        throw ProtocolMediaError.unsupportedMedia
                    }
                    let attachment = attachment(for: payload)
                    attachments.append(attachment)
                    text += Self.mediaMarker(for: attachment)
                case "input_file":
                    guard let raw = part.fileData ?? part.fileURL else {
                        throw ProtocolMediaError.missingMediaSource
                    }
                    let fallback = defaultMime(
                        forFilename: part.filename, fallback: "application/octet-stream")
                    let payload = try decodeMedia(raw, defaultMime: fallback)
                    let attachment = attachment(for: payload)
                    attachments.append(attachment)
                    text += Self.mediaMarker(for: attachment)
                case "input_video":
                    guard let raw = part.videoURL?.url else {
                        throw ProtocolMediaError.missingMediaSource
                    }
                    let payload = try decodeMedia(raw, defaultMime: "video/mp4")
                    guard payload.kind == .video else {
                        throw ProtocolMediaError.unsupportedMedia
                    }
                    let attachment = attachment(for: payload)
                    attachments.append(attachment)
                    text += Self.mediaMarker(for: attachment)
                case "input_audio", "audio_url", "input_audio_url":
                    throw ProtocolMediaError.unsupportedMedia
                default:
                    break
                }
            }
            return (text, attachments)
        }
    }

    func handleResponses(
        body: Data, streamEventWriter: ((Data) throws -> Void)?
    ) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return openAIError(
                "cluster not ready", status: 503,
                statusText: "Service Unavailable", type: "service_unavailable")
        }
        let request: ResponsesRequest
        do {
            request = try JSONDecoder().decode(ResponsesRequest.self, from: body)
        } catch {
            return openAIError("invalid Responses API request JSON")
        }
        guard let model = request.model else {
            return openAIError("model is required")
        }
        guard OpenAIModelIdentity.accepts(model, configured: modelID) else {
            return openAIError(
                "model '\(model)' does not exist", status: 404,
                statusText: "Not Found", type: "invalid_request_error",
                code: "model_not_found")
        }
        if let maxToolCalls = request.maxToolCalls, maxToolCalls < 1 {
            return openAIError("max_tool_calls must be positive")
        }
        let structuredOutput: StructuredOutputSpec?
        do {
            structuredOutput = try responsesStructuredOutput(request.text?.format)
        } catch {
            return openAIError(String(describing: error))
        }
        let previousConversation: [OpenAIChatMessage]
        if let previousID = request.previousResponseID {
            guard let stored = responseStore.conversation(for: previousID) else {
                return openAIError(
                    "previous response '\(previousID)' was not found or is no longer stored",
                    code: "previous_response_not_found")
            }
            previousConversation = stored
        } else {
            previousConversation = []
        }
        var currentInputMessages: [OpenAIChatMessage] = []
        var loadedTools: [SendableJSON] = []
        do {
            switch request.input {
            case .text(let text):
                currentInputMessages.append(OpenAIChatMessage(role: "user", content: text))
            case .items(let items):
                var pendingCalls: [SendableJSON] = []
                var pendingReasoning: [String] = []
                func flushPendingCalls() {
                    guard !pendingCalls.isEmpty else { return }
                    currentInputMessages.append(
                        OpenAIChatMessage(
                            role: "assistant", content: "",
                            reasoningContent: pendingReasoning.isEmpty
                                ? nil : pendingReasoning.joined(separator: "\n\n"),
                            toolCalls: pendingCalls))
                    pendingCalls.removeAll()
                    pendingReasoning.removeAll()
                }
                func flushReasoning() {
                    guard !pendingReasoning.isEmpty else { return }
                    currentInputMessages.append(
                        OpenAIChatMessage(
                            role: "assistant", content: "",
                            reasoningContent: pendingReasoning.joined(separator: "\n\n")))
                    pendingReasoning.removeAll()
                }
                for item in items {
                    switch item.type {
                    case "function_call", "custom_tool_call":
                        guard let name = item.name, !name.isEmpty else {
                            throw ToolChoiceError.invalidTool(
                                "\(item.type ?? "tool") item is missing a name")
                        }
                        let callID =
                            item.callID ?? item.id
                            ?? "call_"
                            + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                        let modelName = item.namespace.map { "\($0).\(name)" } ?? name
                        var function: [String: SendableJSON] = [
                            "name": .string(modelName)
                        ]
                        if item.type == "custom_tool_call" {
                            function["arguments"] = .object([
                                "input": .string(item.input ?? "")
                            ])
                        } else {
                            function["arguments"] = .string(item.arguments ?? "{}")
                        }
                        pendingCalls.append(
                            .object([
                                "id": .string(callID),
                                "type": .string("function"),
                                "function": .object(function)
                            ]))
                    case "function_call_output", "custom_tool_call_output":
                        flushPendingCalls()
                        flushReasoning()
                        let (text, attachments) = try responsesContent(item.output)
                        let callID = item.callID ?? item.id
                        if let callID, !callID.isEmpty {
                            currentInputMessages.append(
                                OpenAIChatMessage(
                                    role: "tool", content: text, attachments: attachments,
                                    toolCallID: callID))
                        } else if !text.isEmpty || !attachments.isEmpty {
                            currentInputMessages.append(
                                OpenAIChatMessage(
                                    role: "user", content: "Tool result: " + text,
                                    attachments: attachments))
                        }
                    case "reasoning":
                        flushPendingCalls()
                        let (summary, _) = try responsesContent(item.summary)
                        let (content, _) = try responsesContent(item.content)
                        let combined = [summary, content].filter { !$0.isEmpty }
                            .joined(separator: "\n\n")
                        if !combined.isEmpty {
                            pendingReasoning.append(combined)
                        } else if let encrypted = item.encryptedContent, !encrypted.isEmpty {
                            pendingReasoning.append("[encrypted reasoning]")
                        }
                    case "tool_search_output":
                        flushPendingCalls()
                        flushReasoning()
                        if let tools = item.tools {
                            loadedTools.append(contentsOf: tools)
                        }
                    case "tool_search_call", "item_reference":
                        continue
                    default:
                        flushPendingCalls()
                        let role: String
                        switch item.role {
                        case "developer": role = "system"
                        case "system", "assistant", "user": role = item.role ?? "user"
                        default: role = "user"
                        }
                        let (text, attachments) = try responsesContent(item.content)
                        if role == "assistant" {
                            currentInputMessages.append(
                                OpenAIChatMessage(
                                    role: role, content: text, attachments: attachments,
                                    reasoningContent: pendingReasoning.isEmpty
                                        ? nil : pendingReasoning.joined(separator: "\n\n")))
                            pendingReasoning.removeAll()
                        } else {
                            flushReasoning()
                            currentInputMessages.append(
                                OpenAIChatMessage(role: role, content: text, attachments: attachments))
                        }
                    }
                }
                flushPendingCalls()
                flushReasoning()
            case nil:
                break
            }
        } catch let error as ToolChoiceError {
            return openAIError(String(describing: error))
        } catch {
            return openAIError(mediaErrorMessage(error))
        }
        let effectiveTools = (request.tools ?? []) + loadedTools
        let toolPlan: ToolChoicePlan
        let toolCatalog: OpenAIToolCatalog?
        do {
            toolPlan = try ToolChoicePlan.openAI(
                request.toolChoice, tools: effectiveTools,
                parallel: request.parallelToolCalls)
            let filtered = try toolPlan.filtering(effectiveTools)
            toolCatalog = try OpenAIToolCatalogBuilder.build(
                filtered, allowNamespaces: true)
        } catch {
            return openAIError(String(describing: error))
        }
        let templateTools = toolCatalog?.modelTools
        let toolCallLimit: Int?
        switch (toolPlan.maxToolCalls, request.maxToolCalls) {
        case (let first?, let second?): toolCallLimit = min(first, second)
        case (let first?, nil): toolCallLimit = first
        case (nil, let second?): toolCallLimit = second
        default: toolCallLimit = nil
        }
        let generationConstraint = GenerationConstraint.make(
            structuredOutput: structuredOutput, tools: templateTools,
            requiresToolCall: toolPlan.requiresToolCall,
            toolCallPrefill: toolPlan.toolCallPrefill,
            allowedToolNames: toolPlan.allowedToolNames,
            maxToolCalls: toolCallLimit)
        var messages: [OpenAIChatMessage] = []
        if let instructions = request.instructions, !instructions.isEmpty {
            messages.append(OpenAIChatMessage(role: "system", content: instructions))
        }
        messages.append(contentsOf: previousConversation)
        messages.append(contentsOf: currentInputMessages)
        if messages.isEmpty {
            return openAIError("input is required")
        }
        let instruction = [structuredOutput?.instruction, toolPlan.instruction]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n\n")
        messages = OpenAILegacyFunctions.reorderToolResults(
            messages.mergingSystemMessages()
                .addingSystemInstruction(instruction.isEmpty ? nil : instruction))
        let maxTokens = cappedTokens(request.maxOutputTokens ?? 4_096)
        let responseID = "resp_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let messageID = "msg_" + String(responseID.dropFirst(5))
        let reasoningID =
            "rs_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let created = Int(Date().timeIntervalSince1970)
        let toolChoiceResponse: Any
        if let toolChoice = request.toolChoice {
            toolChoiceResponse = toolChoice.anyValue
        } else {
            toolChoiceResponse = "auto"
        }
        let toolsResponse: Any = request.tools?.map { $0.anyValue } ?? []
        let responseBase: [String: Any] = [
            "id": responseID,
            "object": "response",
            "created_at": created,
            "error": NSNull(),
            "incomplete_details": NSNull(),
            "instructions": request.instructions.map { $0 as Any } ?? NSNull(),
            "max_output_tokens": request.maxOutputTokens.map { $0 as Any } ?? NSNull(),
            "model": modelID,
            "parallel_tool_calls": request.parallelToolCalls ?? true,
            "previous_response_id": request.previousResponseID.map { $0 as Any } ?? NSNull(),
            "reasoning": [
                "effort": request.reasoning?.effort.map { $0 as Any } ?? NSNull(),
                "summary": NSNull()
            ],
            "store": request.store ?? true,
            "temperature": request.temperature ?? 1.0,
            "text": ["format": ["type": "text"], "verbosity": "medium"],
            "tool_choice": toolChoiceResponse,
            "tools": toolsResponse,
            "top_p": request.topP ?? 1.0,
            "truncation": "disabled",
            "metadata": request.metadata ?? [:],
            "user": NSNull()
        ]
        func responseObject(
            status: String, completedAt: Any, output: [[String: Any]], usage: Any
        ) -> [String: Any] {
            var object = responseBase
            object["status"] = status
            object["completed_at"] = completedAt
            object["output"] = output
            object["usage"] = usage
            return object
        }
        let inProgressResponse = responseObject(
            status: "in_progress", completedAt: NSNull(), output: [], usage: NSNull())
        let sseStream: OpenAIResponsesSSEStream? =
            request.stream == true
            ? OpenAIResponsesSSEStream(
                messageID: messageID, reasoningID: reasoningID,
                inProgressResponse: inProgressResponse, writer: streamEventWriter)
            : nil
        let constrainedMode = structuredOutput != nil || toolPlan.requiresToolCall
        let liveStreaming =
            request.stream == true && sseStream != nil
            && (toolCatalog?.customGrammars.isEmpty ?? true)
            && (!constrainedMode || (supportsTokenConstraints && generationConstraint != nil))
        let customNames = toolCatalog?.customNames ?? []
        var streamedCalls: [ParsedToolCall] = []
        var liveEmittedCalls: [ParsedToolCall] = []
        var liveToolEntries: [(index: Int, item: [String: Any])] = []

        func makeToolItem(_ call: ParsedToolCall) -> [String: Any] {
            let callID =
                "call_"
                + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
            if call.name == "tool_search",
                toolCatalog?.toolSearch?.execution?.lowercased() == "client"
            {
                let itemID =
                    "tsc_"
                    + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                let arguments: Any = SendableJSON.parse(call.arguments)?.anyValue ?? call.arguments
                return [
                    "id": itemID, "type": "tool_search_call", "call_id": callID,
                    "execution": "client", "arguments": arguments, "status": "completed"
                ]
            }
            let responseName = toolCatalog?.responseName(for: call.name) ?? call.name
            let namespace = toolCatalog?.responseNamespace(for: call.name)
            if customNames.contains(call.name) {
                let itemID =
                    "ctc_"
                    + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                var item: [String: Any] = [
                    "id": itemID, "type": "custom_tool_call", "status": "completed",
                    "call_id": callID, "name": responseName,
                    "input": OpenAIToolCatalogBuilder.customInput(call.arguments)
                ]
                if let namespace { item["namespace"] = namespace }
                return item
            }
            let itemID =
                "fc_"
                + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
            var item: [String: Any] = [
                "id": itemID, "type": "function_call", "status": "completed",
                "arguments": call.arguments, "call_id": callID, "name": responseName
            ]
            if let namespace { item["namespace"] = namespace }
            return item
        }

        func acceptStreamToolCall(_ call: ParsedToolCall) throws {
            streamedCalls.append(call)
            guard liveStreaming, let sseStream else { return }
            if let allowedToolNames = toolPlan.allowedToolNames,
                !allowedToolNames.contains(call.name)
            {
                return
            }
            if let toolCallLimit, liveEmittedCalls.count >= toolCallLimit { return }
            let item = makeToolItem(call)
            let index = try sseStream.emitToolItem(item)
            liveEmittedCalls.append(call)
            liveToolEntries.append((index, item))
        }

        var streamToolParser: QwenStreamingToolCallParser? =
            liveStreaming && toolCatalog?.modelTools != nil
            ? QwenStreamingToolCallParser(tools: toolCatalog?.modelTools)
            : nil
        let generated: (result: OpenAIGenerationResult, text: String, reasoning: String?, stop: String)
        do {
            let sampling = try Self.resolveSampling(
                temperature: request.temperature, topP: request.topP, topK: nil, seed: nil)
            let toolCallPrefill = toolPlan.toolCallPrefill
            var templateOptions = ChatTemplateOptions(
                enableThinking: toolCallPrefill == nil,
                reasoningEffort: anthropicEffort(request.reasoning?.effort),
                preserveThinking: request.preserveThinking ?? true)
            templateOptions.tools = templateTools
            if generationConstraint?.constrainsStructuredOutput == true {
                templateOptions.enableThinking = false
            }
            let eventHandler: (((GenerationEvent) throws -> Void))?
            if liveStreaming {
                eventHandler = { event in
                    guard let sseStream else { return }
                    switch event {
                    case .reasoning(let text):
                        try sseStream.emitReasoning(text)
                    case .content(let text):
                        if var parser = streamToolParser {
                            for parsed in parser.consume(text) {
                                switch parsed {
                                case .content(let piece):
                                    try sseStream.emitText(piece)
                                case .toolCall(let call):
                                    try acceptStreamToolCall(call)
                                }
                            }
                            streamToolParser = parser
                        } else {
                            try sseStream.emitText(text)
                        }
                    }
                }
            } else {
                eventHandler = nil
            }
            generated = try generate(
                messages: messages, maxTokens: maxTokens, sampling: sampling,
                templateOptions: templateOptions, toolCallPrefill: toolCallPrefill,
                constraint: generationConstraint,
                eventHandler: eventHandler)
        } catch {
            if let sseStream, sseStream.started {
                try? sseStream.fail(message: "generation failed")
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
            return openAIError(
                "generation failed", status: 500,
                statusText: "Internal Server Error", type: "server_error")
        }
        let toolsProvided = !(templateTools?.isEmpty ?? true)
        var parsed: (content: String, calls: [ParsedToolCall])
        if liveStreaming {
            do {
                if var parser = streamToolParser {
                    for event in parser.finish() {
                        switch event {
                        case .content(let piece):
                            try sseStream?.emitText(piece)
                        case .toolCall(let call):
                            try acceptStreamToolCall(call)
                        }
                    }
                }
                parsed = (sseStream?.messageText ?? generated.text, streamedCalls)
            } catch {
                if let sseStream {
                    return OpenAIHTTPResponse(
                        statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                        body: sseStream.body)
                }
                return openAIError(
                    "streaming write failed", status: 500,
                    statusText: "Internal Server Error", type: "server_error")
            }
        } else {
            parsed =
                toolsProvided
                ? QwenToolCallParser.parse(generated.text, tools: templateTools)
                : (content: generated.text, calls: [] as [ParsedToolCall])
        }
        let limitedCalls: [ParsedToolCall]
        if liveStreaming {
            limitedCalls = liveEmittedCalls
        } else {
            let allowedCalls: [ParsedToolCall]
            if let allowedToolNames = toolPlan.allowedToolNames {
                allowedCalls = parsed.calls.filter { allowedToolNames.contains($0.name) }
            } else {
                allowedCalls = parsed.calls
            }
            if let toolCallLimit, allowedCalls.count > toolCallLimit {
                limitedCalls = Array(allowedCalls.prefix(toolCallLimit))
            } else {
                limitedCalls = allowedCalls
            }
        }
        if toolPlan.requiresToolCall {
            let known = Set(
                (templateTools ?? []).compactMap { ToolChoicePlan.name(of: $0) })
            if limitedCalls.isEmpty {
                return openAIError(
                    "tool_choice required a tool call, but none was produced",
                    status: 500, statusText: "Internal Server Error", type: "server_error")
            }
            if !known.isEmpty, !limitedCalls.allSatisfy({ known.contains($0.name) }) {
                return openAIError(
                    "tool_choice produced an unknown tool call",
                    status: 500, statusText: "Internal Server Error", type: "server_error")
            }
        }
        if let invalid = firstCustomGrammarViolation(in: limitedCalls, catalog: toolCatalog) {
            let message = "custom tool '\(invalid.name)' input does not match its grammar"
            if let sseStream, sseStream.started {
                try? sseStream.fail(message: message)
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
            return openAIError(
                message, status: 500, statusText: "Internal Server Error", type: "server_error")
        }
        var answerText = parsed.content
        if let structuredOutput, limitedCalls.isEmpty {
            guard let normalized = structuredOutput.normalizedJSON(from: answerText) else {
                return openAIError(
                    "structured output validation failed", status: 500,
                    statusText: "Internal Server Error", type: "server_error")
            }
            if !liveStreaming { answerText = normalized }
        }
        let outputText: [String: Any] = [
            "type": "output_text", "text": answerText, "annotations": []
        ]
        let messageItem: [String: Any] = [
            "id": messageID, "type": "message", "status": "completed",
            "role": "assistant", "content": [outputText]
        ]
        let includeMessage = !answerText.isEmpty || limitedCalls.isEmpty
        let toolItems: [[String: Any]] =
            liveStreaming ? liveToolEntries.map { $0.item } : limitedCalls.map(makeToolItem)
        let finalReasoningText: String? = {
            if liveStreaming, let sseStream, !sseStream.reasoningText.isEmpty {
                return sseStream.reasoningText
            }
            return generated.reasoning
        }()
        if liveStreaming, let sseStream {
            do {
                if let reasoning = finalReasoningText, !reasoning.isEmpty,
                    sseStream.reasoningIndex == nil
                {
                    try sseStream.emitReasoning(reasoning)
                }
                if includeMessage, sseStream.messageIndex == nil {
                    if answerText.isEmpty {
                        try sseStream.openMessageIfNeeded()
                    } else {
                        try sseStream.emitText(answerText)
                    }
                }
            } catch {
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
        }
        let reasoningItem: [String: Any]? = finalReasoningText.flatMap { reasoning in
            guard !reasoning.isEmpty else { return nil }
            return [
                "id": reasoningID, "type": "reasoning", "status": "completed",
                "summary": [["type": "summary_text", "text": reasoning]]
            ]
        }
        var outputItems: [[String: Any]] = []
        if liveStreaming, let sseStream {
            var ordered: [(index: Int, item: [String: Any])] = []
            if let reasoningItem, let index = sseStream.reasoningIndex {
                ordered.append((index, reasoningItem))
            }
            if includeMessage, let index = sseStream.messageIndex {
                ordered.append((index, messageItem))
            }
            for entry in liveToolEntries {
                ordered.append(entry)
            }
            ordered.sort { $0.index < $1.index }
            outputItems = ordered.map(\.item)
        } else {
            if let reasoningItem { outputItems.append(reasoningItem) }
            if includeMessage { outputItems.append(messageItem) }
            outputItems.append(contentsOf: toolItems)
        }
        if request.store ?? true {
            let storedToolCalls: [SendableJSON] = limitedCalls.enumerated().compactMap { index, call in
                guard index < toolItems.count else { return nil }
                let item = toolItems[index]
                if item["type"] as? String == "tool_search_call" { return nil }
                let callID = item["call_id"] as? String ?? ""
                let isCustom = item["type"] as? String == "custom_tool_call"
                var function: [String: SendableJSON] = ["name": .string(call.name)]
                if isCustom {
                    function["arguments"] = .object([
                        "input": .string(item["input"] as? String ?? "")
                    ])
                } else {
                    function["arguments"] = .string(call.arguments)
                }
                return .object([
                    "id": .string(callID),
                    "type": .string("function"),
                    "function": .object(function)
                ])
            }
            let assistant = OpenAIChatMessage(
                role: "assistant", content: answerText,
                reasoningContent: finalReasoningText,
                toolCalls: storedToolCalls.isEmpty ? nil : storedToolCalls)
            responseStore.store(
                id: responseID, previousID: request.previousResponseID,
                inputMessages: currentInputMessages, outputMessages: [assistant])
        }
        let usage: [String: Any] = [
            "input_tokens": generated.result.promptTokens,
            "input_tokens_details": ["cached_tokens": 0, "cache_write_tokens": 0],
            "output_tokens": generated.result.completionTokens,
            "output_tokens_details": ["reasoning_tokens": 0],
            "total_tokens": generated.result.promptTokens + generated.result.completionTokens
        ]
        let finalResponse = responseObject(
            status: "completed", completedAt: created, output: outputItems, usage: usage)
        if let sseStream {
            do {
                if !liveStreaming {
                    if let reasoning = finalReasoningText, !reasoning.isEmpty {
                        try sseStream.emitReasoning(reasoning)
                    }
                    if !answerText.isEmpty {
                        try sseStream.emitText(answerText)
                    }
                } else {
                    if sseStream.reasoningText.isEmpty, let reasoning = finalReasoningText,
                        !reasoning.isEmpty
                    {
                        try sseStream.emitReasoning(reasoning)
                    }
                    if sseStream.messageText.isEmpty, !answerText.isEmpty {
                        try sseStream.emitText(answerText)
                    }
                }
                if includeMessage && !sseStream.hasMessage {
                    try sseStream.openMessageIfNeeded()
                }
                try sseStream.finalizeReasoning()
                try sseStream.finalizeMessage()
                if !liveStreaming {
                    try sseStream.emitToolItems(toolItems)
                }
                try sseStream.complete(response: finalResponse)
            } catch {
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
            return OpenAIHTTPResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: sseStream.body)
        }
        return jsonResponse(finalResponse)
    }

    // MARK: - Anthropic Messages API

    private struct AnthropicRequest: Decodable {
        struct Source: Decodable {
            let type: String?
            let mediaType: String?
            let data: String?
            let url: String?

            enum CodingKeys: String, CodingKey {
                case type, data, url
                case mediaType = "media_type"
            }
        }
        struct Content: Decodable {
            let type: String?
            let text: String?
            let source: Source?
            let content: ContentValue?
            let id: String?
            let name: String?
            let input: SendableJSON?
            let toolUseID: String?
            let isError: Bool?
            let thinking: String?
            let signature: String?
            let data: String?

            enum CodingKeys: String, CodingKey {
                case type, text, source, content, id, name, input, thinking
                case signature, data
                case toolUseID = "tool_use_id"
                case isError = "is_error"
            }
        }
        struct Message: Decodable {
            let role: String
            let content: ContentValue
        }
        enum ContentValue: Decodable {
            case text(String)
            case blocks([Content])

            init(from decoder: Decoder) throws {
                let container = try decoder.singleValueContainer()
                if let text = try? container.decode(String.self) {
                    self = .text(text)
                } else {
                    self = .blocks(try container.decode([Content].self))
                }
            }
        }
        let model: String?
        let system: ContentValue?
        let messages: [Message]
        struct OutputFormat: Decodable {
            let type: String?
            let name: String?
            let description: String?
            let schema: SendableJSON?
            let strict: Bool?
        }
        struct OutputConfig: Decodable {
            let effort: String?
            let format: OutputFormat?
        }
        struct ThinkingConfig: Decodable {
            let type: String?
        }
        let maxTokens: Int?
        let stream: Bool?
        let preserveThinking: Bool?
        let stopSequences: [String]?
        let temperature: Float?
        let topP: Float?
        let topK: Int?
        let outputConfig: OutputConfig?
        let thinking: ThinkingConfig?
        let tools: [SendableJSON]?
        let toolChoice: SendableJSON?

        enum CodingKeys: String, CodingKey {
            case model, system, messages, stream, temperature, thinking
            case preserveThinking = "preserve_thinking"
            case maxTokens = "max_tokens"
            case stopSequences = "stop_sequences"
            case topP = "top_p"
            case topK = "top_k"
            case outputConfig = "output_config"
            case tools
            case toolChoice = "tool_choice"
        }
    }

    /// `output_config.effort` (low/medium/high/xhigh/max) onto the union of
    /// Qwen 3.8 and Qwen 4 template spellings; the tokenizer maps the remaining
    /// Qwen 3.8 high/medium spelling before rendering.
    private func anthropicEffort(_ value: String?) -> String? {
        switch value?.lowercased() {
        case nil, "": return nil
        case "low": return "low"
        case "medium": return "medium"
        case "high": return "high"
        case "xhigh", "max": return "xhigh"
        case "minimal": return "low"
        default: return nil
        }
    }

    private func anthropicSystem(_ value: AnthropicRequest.ContentValue?) -> String {
        guard let value else { return "" }
        switch value {
        case .text(let text):
            return text
        case .blocks(let blocks):
            return blocks.compactMap { $0.type == "text" ? $0.text : nil }.joined()
        }
    }

    private func anthropicStructuredOutput(
        _ config: AnthropicRequest.OutputConfig?
    ) throws -> StructuredOutputSpec? {
        guard let format = config?.format, let type = format.type, !type.isEmpty else {
            return nil
        }
        switch type {
        case "text":
            return nil
        case "json_object":
            return StructuredOutputSpec()
        case "json_schema":
            guard let schema = format.schema else {
                throw OpenAIServerError.invalidRequest(
                    "output_config.format.schema is required for json_schema")
            }
            return StructuredOutputSpec(
                jsonSchema: schema, name: format.name, description: format.description,
                strict: format.strict)
        default:
            throw OpenAIServerError.invalidRequest(
                "output_config.format '\(type)' is not supported")
        }
    }

    private func anthropicContent(
        _ value: AnthropicRequest.ContentValue
    ) throws -> (String, [OpenAIMediaAttachment]) {
        switch value {
        case .text(let text):
            return (text, [])
        case .blocks(let blocks):
            var text = ""
            var attachments: [OpenAIMediaAttachment] = []
            for block in blocks {
                switch block.type {
                case "text":
                    text += block.text ?? ""
                case "image":
                    guard let source = block.source else {
                        throw ProtocolMediaError.missingMediaSource
                    }
                    switch source.type {
                    case "base64":
                        guard let raw = source.data else {
                            throw ProtocolMediaError.missingMediaSource
                        }
                        guard let mime = source.mediaType, mediaKind(for: mime) == .image else {
                            throw ProtocolMediaError.unsupportedMedia
                        }
                        guard let data = decodeBase64(raw) else {
                            throw ProtocolMediaError.invalidBase64
                        }
                        guard !data.isEmpty else { throw ProtocolMediaError.emptyMedia }
                        let attachment = OpenAIMediaAttachment.image(data)
                        attachments.append(attachment)
                        text += Self.mediaMarker(for: attachment)
                    case "url":
                        guard let raw = source.url else {
                            throw ProtocolMediaError.missingMediaSource
                        }
                        let payload = try decodeMedia(raw, defaultMime: "image/png")
                        guard payload.kind == .image else {
                            throw ProtocolMediaError.unsupportedMedia
                        }
                        let attachment = OpenAIMediaAttachment.image(payload.data)
                        attachments.append(attachment)
                        text += Self.mediaMarker(for: attachment)
                    default:
                        throw ProtocolMediaError.unsupportedMedia
                    }
                case "document":
                    if let source = block.source {
                        if source.type == "base64" {
                            guard let raw = source.data else {
                                throw ProtocolMediaError.missingMediaSource
                            }
                            let mime = source.mediaType ?? "application/pdf"
                            guard let kind = mediaKind(for: mime), kind == .pdf || kind == .image else {
                                throw ProtocolMediaError.unsupportedMedia
                            }
                            guard let data = decodeBase64(raw) else {
                                throw ProtocolMediaError.invalidBase64
                            }
                            guard !data.isEmpty else { throw ProtocolMediaError.emptyMedia }
                            let attachment: OpenAIMediaAttachment =
                                kind == .pdf ? .pdf(data) : .image(data)
                            attachments.append(attachment)
                            text += Self.mediaMarker(for: attachment)
                        } else if source.type == "text" {
                            text += source.data ?? ""
                        } else if source.type == "url" {
                            guard let raw = source.url else {
                                throw ProtocolMediaError.missingMediaSource
                            }
                            let payload = try decodeMedia(
                                raw, defaultMime: source.mediaType ?? "application/pdf")
                            guard payload.kind == .pdf || payload.kind == .image else {
                                throw ProtocolMediaError.unsupportedMedia
                            }
                            let attachment: OpenAIMediaAttachment =
                                payload.kind == .pdf
                                ? .pdf(payload.data) : .image(payload.data)
                            attachments.append(attachment)
                            text += Self.mediaMarker(for: attachment)
                        } else {
                            throw ProtocolMediaError.unsupportedMedia
                        }
                    } else if let nested = block.content {
                        let (nestedText, nestedAttachments) = try anthropicContent(nested)
                        text += nestedText
                        attachments.append(contentsOf: nestedAttachments)
                    } else {
                        throw ProtocolMediaError.missingMediaSource
                    }
                case "tool_result":
                    if let nested = block.content {
                        let (toolText, toolAttachments) = try anthropicContent(nested)
                        text += toolText
                        attachments.append(contentsOf: toolAttachments)
                    }
                case "tool_use", "thinking", "redacted_thinking":
                    continue
                default:
                    break
                }
            }
            return (text, attachments)
        }
    }

    private func appendAnthropicTextBlocks(
        _ blocks: [AnthropicRequest.Content], role: String,
        to messages: inout [OpenAIChatMessage]
    ) throws {
        guard !blocks.isEmpty else { return }
        let (text, attachments) = try anthropicContent(.blocks(blocks))
        messages.append(
            OpenAIChatMessage(role: role, content: text, attachments: attachments))
    }

    private func appendAnthropicUserContent(
        _ content: AnthropicRequest.ContentValue,
        to messages: inout [OpenAIChatMessage]
    ) throws {
        switch content {
        case .text(let text):
            messages.append(OpenAIChatMessage(role: "user", content: text))
        case .blocks(let blocks):
            var pending: [AnthropicRequest.Content] = []
            for block in blocks {
                if block.type == "tool_result" {
                    try appendAnthropicTextBlocks(pending, role: "user", to: &messages)
                    pending.removeAll()
                    let result: (String, [OpenAIMediaAttachment])
                    if let nested = block.content {
                        result = try anthropicContent(nested)
                    } else {
                        result = ("", [])
                    }
                    let text = (block.isError == true ? "Error: " : "") + result.0
                    messages.append(
                        OpenAIChatMessage(
                            role: "tool", content: text, attachments: result.1,
                            toolCallID: block.toolUseID))
                } else {
                    pending.append(block)
                }
            }
            try appendAnthropicTextBlocks(pending, role: "user", to: &messages)
        }
    }

    private func appendAnthropicAssistantContent(
        _ content: AnthropicRequest.ContentValue,
        to messages: inout [OpenAIChatMessage]
    ) throws {
        switch content {
        case .text(let text):
            messages.append(OpenAIChatMessage(role: "assistant", content: text))
        case .blocks(let blocks):
            var text = ""
            var attachments: [OpenAIMediaAttachment] = []
            var calls: [SendableJSON] = []
            var thoughts: [String] = []
            for block in blocks {
                switch block.type {
                case "text":
                    text += block.text ?? ""
                case "image", "document":
                    let nested = try anthropicContent(.blocks([block]))
                    text += nested.0
                    attachments.append(contentsOf: nested.1)
                case "thinking":
                    if let signature = block.signature, !signature.isEmpty,
                        !AnthropicThinkingSignature.isValid(
                            signature, thinking: block.thinking ?? "")
                    {
                        throw ProtocolMediaError.invalidThinkingSignature
                    }
                    if let thinking = block.thinking, !thinking.isEmpty {
                        thoughts.append(thinking)
                    }
                case "redacted_thinking":
                    // The ciphertext cannot be decoded by TTDD, but keeping a
                    // stable marker preserves the fact that this turn contained
                    // redacted reasoning instead of silently erasing it.
                    thoughts.append("[redacted_thinking]")
                case "tool_use":
                    guard let name = block.name, !name.isEmpty else { continue }
                    let fallbackID =
                        "toolu_"
                        + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                    let id = block.id ?? fallbackID
                    let function: [String: SendableJSON] = [
                        "name": .string(name),
                        "arguments": block.input ?? .object([:])
                    ]
                    calls.append(
                        .object([
                            "id": .string(id),
                            "type": .string("function"),
                            "function": .object(function)
                        ]))
                default:
                    break
                }
            }
            guard !text.isEmpty || !attachments.isEmpty || !calls.isEmpty || !thoughts.isEmpty
            else { return }
            messages.append(
                OpenAIChatMessage(
                    role: "assistant", content: text, attachments: attachments,
                    reasoningContent: thoughts.isEmpty ? nil : thoughts.joined(separator: "\n\n"),
                    toolCalls: calls.isEmpty ? nil : calls))
        }
    }

    func handleAnthropicMessages(
        body: Data, streamEventWriter: ((Data) throws -> Void)?
    ) -> OpenAIHTTPResponse {
        guard readinessCheck() else {
            return anthropicError(
                "cluster not ready", type: "overloaded_error", status: 503,
                statusText: "Service Unavailable")
        }
        let request: AnthropicRequest
        do {
            request = try JSONDecoder().decode(AnthropicRequest.self, from: body)
        } catch {
            return anthropicError("invalid Anthropic Messages request JSON")
        }
        guard let model = request.model else {
            return anthropicError("model: field required")
        }
        guard OpenAIModelIdentity.accepts(model, configured: modelID) else {
            return anthropicError(
                "model: requested model is not available on this server",
                type: "not_found_error", status: 404, statusText: "Not Found")
        }
        guard let maxTokens = request.maxTokens, maxTokens > 0 else {
            return anthropicError("max_tokens: field required and must be positive")
        }
        let toolPlan: ToolChoicePlan
        let toolSpecs: [SendableJSON]?
        do {
            toolPlan = try ToolChoicePlan.anthropic(
                request.toolChoice, tools: request.tools)
            let filtered = try toolPlan.filtering(request.tools)
            toolSpecs = filtered?.map { tool in
                let fields = tool.objectValue ?? [:]
                let function: [String: SendableJSON] = [
                    "name": fields["name"] ?? .string(""),
                    "description": fields["description"] ?? .string(""),
                    "parameters": fields["input_schema"] ?? .object([:])
                ]
                return .object(["type": .string("function"), "function": .object(function)])
            }
        } catch {
            return anthropicError(String(describing: error))
        }
        let structuredOutput: StructuredOutputSpec?
        do {
            structuredOutput = try anthropicStructuredOutput(request.outputConfig)
        } catch {
            return anthropicError(String(describing: error))
        }
        let generationConstraint = GenerationConstraint.make(
            structuredOutput: structuredOutput, tools: toolSpecs,
            requiresToolCall: toolPlan.requiresToolCall,
            toolCallPrefill: toolPlan.toolCallPrefill,
            allowedToolNames: toolPlan.allowedToolNames,
            maxToolCalls: toolPlan.maxToolCalls)
        var messages: [OpenAIChatMessage] = []
        var system = anthropicSystem(request.system)
        let instruction = [toolPlan.instruction, structuredOutput?.instruction]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n\n")
        if !instruction.isEmpty {
            system = system.isEmpty ? instruction : system + "\n\n" + instruction
        }
        if !system.isEmpty {
            messages.append(OpenAIChatMessage(role: "system", content: system))
        }
        for message in request.messages {
            guard ["user", "assistant"].contains(message.role) else {
                return anthropicError("messages: role must be user or assistant")
            }
            do {
                if message.role == "assistant" {
                    try appendAnthropicAssistantContent(message.content, to: &messages)
                } else {
                    try appendAnthropicUserContent(message.content, to: &messages)
                }
            } catch {
                return anthropicError(mediaErrorMessage(error))
            }
        }
        messages = OpenAILegacyFunctions.reorderToolResults(messages)
        if messages.isEmpty {
            return anthropicError("messages: at least one message is required")
        }
        let effectiveMax = cappedTokens(maxTokens)
        let messageID = "msg_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let toolsProvided = !(toolSpecs?.isEmpty ?? true)
        let sseStream: OpenAIAnthropicSSEStream? =
            request.stream == true
            ? OpenAIAnthropicSSEStream(
                messageID: messageID, modelID: modelID, writer: streamEventWriter)
            : nil
        let constrainedMode = structuredOutput != nil || toolPlan.requiresToolCall
        let liveStreaming =
            request.stream == true && sseStream != nil
            && (!constrainedMode || (supportsTokenConstraints && generationConstraint != nil))
        let toolCallLimit = toolPlan.maxToolCalls
        var liveEmittedCalls: [ParsedToolCall] = []
        var liveResolvedTools: [
            (id: String, name: String, arguments: String, input: Any)
        ] = []
        var streamedCalls: [ParsedToolCall] = []
        func makeResolvedTool(
            _ call: ParsedToolCall
        ) -> (id: String, name: String, arguments: String, input: Any) {
            let id =
                "toolu_"
                + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                    .prefix(24)
            let input = SendableJSON.parse(call.arguments)?.anyValue ?? [:]
            return (String(id), call.name, call.arguments, input)
        }
        func acceptStreamToolCall(_ call: ParsedToolCall) throws {
            streamedCalls.append(call)
            guard liveStreaming, let sseStream else { return }
            if let allowedToolNames = toolPlan.allowedToolNames,
                !allowedToolNames.contains(call.name)
            {
                return
            }
            if let toolCallLimit, liveEmittedCalls.count >= toolCallLimit { return }
            let tool = makeResolvedTool(call)
            try sseStream.emitTools([tool])
            liveEmittedCalls.append(call)
            liveResolvedTools.append(tool)
        }
        var streamToolParser: QwenStreamingToolCallParser? =
            liveStreaming && toolsProvided
            ? QwenStreamingToolCallParser(tools: toolSpecs)
            : nil
        let generated: (result: OpenAIGenerationResult, text: String, reasoning: String?, stop: String)
        do {
            let sampling = try Self.resolveSampling(
                temperature: request.temperature.map(Double.init),
                topP: request.topP.map(Double.init), topK: request.topK, seed: nil)
            let thinkingOff = request.thinking?.type?.lowercased() == "disabled"
            let toolCallPrefill = toolPlan.toolCallPrefill
            var templateOptions = ChatTemplateOptions(
                enableThinking: thinkingOff || toolCallPrefill != nil ? false : true,
                reasoningEffort: anthropicEffort(request.outputConfig?.effort),
                preserveThinking: request.preserveThinking ?? true)
            templateOptions.tools = toolSpecs
            if generationConstraint?.constrainsStructuredOutput == true {
                templateOptions.enableThinking = false
            }
            let eventHandler: (((GenerationEvent) throws -> Void))?
            if liveStreaming {
                eventHandler = { event in
                    guard let sseStream else { return }
                    switch event {
                    case .reasoning(let text):
                        try sseStream.emitReasoning(text)
                    case .content(let text):
                        if var parser = streamToolParser {
                            for parsed in parser.consume(text) {
                                switch parsed {
                                case .content(let piece):
                                    try sseStream.emitText(piece)
                                case .toolCall(let call):
                                    try acceptStreamToolCall(call)
                                }
                            }
                            streamToolParser = parser
                        } else {
                            try sseStream.emitText(text)
                        }
                    }
                }
            } else {
                eventHandler = nil
            }
            generated = try generate(
                messages: messages, maxTokens: effectiveMax,
                stopSequences: request.stopSequences ?? [], sampling: sampling,
                templateOptions: templateOptions, toolCallPrefill: toolCallPrefill,
                constraint: generationConstraint,
                eventHandler: eventHandler)
        } catch {
            if let sseStream, sseStream.startedStreaming {
                try? sseStream.fail(message: "generation failed")
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
            return anthropicError(
                "generation failed", type: "api_error", status: 500,
                statusText: "Internal Server Error")
        }
        let reasoning: String
        if liveStreaming, let sseStream, !sseStream.reasoningText.isEmpty {
            reasoning = sseStream.reasoningText
        } else {
            reasoning = generated.reasoning ?? ""
        }
        let usage: [String: Any] = [
            "input_tokens": generated.result.promptTokens,
            "output_tokens": generated.result.completionTokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "server_tool_use": NSNull(),
            "service_tier": NSNull()
        ]
        var parsed: (content: String, calls: [ParsedToolCall])
        if liveStreaming {
            do {
                if var parser = streamToolParser {
                    for event in parser.finish() {
                        switch event {
                        case .content(let piece):
                            try sseStream?.emitText(piece)
                        case .toolCall(let call):
                            try acceptStreamToolCall(call)
                        }
                    }
                }
                parsed = (sseStream?.textContent ?? "", streamedCalls)
            } catch {
                if let sseStream {
                    return OpenAIHTTPResponse(
                        statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                        body: sseStream.body)
                }
                return anthropicError(
                    "streaming write failed", type: "api_error", status: 500,
                    statusText: "Internal Server Error")
            }
        } else {
            parsed =
                !toolsProvided
                ? (content: generated.text, calls: [] as [ParsedToolCall])
                : QwenToolCallParser.parse(generated.text, tools: toolSpecs)
        }
        let limitedCalls: [ParsedToolCall]
        if liveStreaming {
            limitedCalls = liveEmittedCalls
        } else {
            let allowedCalls: [ParsedToolCall]
            if let allowedToolNames = toolPlan.allowedToolNames {
                allowedCalls = parsed.calls.filter { allowedToolNames.contains($0.name) }
            } else {
                allowedCalls = parsed.calls
            }
            if let maxToolCalls = toolPlan.maxToolCalls, allowedCalls.count > maxToolCalls {
                limitedCalls = Array(allowedCalls.prefix(maxToolCalls))
            } else {
                limitedCalls = allowedCalls
            }
        }
        if toolPlan.requiresToolCall {
            let known = Set(
                (toolSpecs ?? []).compactMap { ToolChoicePlan.name(of: $0) })
            if limitedCalls.isEmpty {
                return anthropicError(
                    "tool_choice required a tool call, but none was produced",
                    type: "api_error", status: 500, statusText: "Internal Server Error")
            }
            if !known.isEmpty, !limitedCalls.allSatisfy({ known.contains($0.name) }) {
                return anthropicError(
                    "tool_choice produced an unknown tool call",
                    type: "api_error", status: 500, statusText: "Internal Server Error")
            }
        }
        var answerContent = parsed.content
        if let structuredOutput, limitedCalls.isEmpty {
            guard let normalized = structuredOutput.normalizedJSON(from: answerContent) else {
                return anthropicError(
                    "structured output validation failed", type: "api_error", status: 500,
                    statusText: "Internal Server Error")
            }
            if !liveStreaming { answerContent = normalized }
        }
        let resolvedTools: [(id: String, name: String, arguments: String, input: Any)] =
            liveStreaming ? liveResolvedTools : limitedCalls.map(makeResolvedTool)
        let stopReason = resolvedTools.isEmpty ? generated.stop : "tool_use"
        var content: [[String: Any]] = []
        if !reasoning.isEmpty {
            content.append([
                "type": "thinking", "thinking": reasoning,
                "signature": AnthropicThinkingSignature.sign(reasoning)
            ])
        }
        if !answerContent.isEmpty {
            content.append(["type": "text", "text": answerContent])
        }
        for call in resolvedTools {
            content.append([
                "type": "tool_use",
                "id": call.id,
                "name": call.name,
                "input": call.input
            ])
        }
        if content.isEmpty {
            content.append(["type": "text", "text": generated.text])
        }
        let message: [String: Any] = [
            "id": messageID,
            "type": "message",
            "role": "assistant",
            "model": modelID,
            "content": content,
            "stop_reason": stopReason,
            "stop_sequence": NSNull(),
            "usage": usage
        ]
        if let sseStream {
            do {
                if !liveStreaming {
                    if !reasoning.isEmpty { try sseStream.emitReasoning(reasoning) }
                    if !answerContent.isEmpty { try sseStream.emitText(answerContent) }
                } else {
                    if !sseStream.hasReasoning && !reasoning.isEmpty {
                        try sseStream.emitReasoning(reasoning)
                    }
                    if !sseStream.hasText && !answerContent.isEmpty {
                        try sseStream.emitText(answerContent)
                    }
                }
                if !sseStream.hasText && reasoning.isEmpty && resolvedTools.isEmpty {
                    try sseStream.openTextIfNeeded()
                    if !generated.text.isEmpty {
                        try sseStream.emitText(generated.text)
                    }
                }
                try sseStream.finalizeReasoning()
                try sseStream.finalizeText()
                if !liveStreaming {
                    try sseStream.emitTools(resolvedTools)
                }
                try sseStream.complete(
                    stopReason: stopReason, inputTokens: generated.result.promptTokens,
                    outputTokens: generated.result.completionTokens)
            } catch {
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: sseStream.body)
            }
            return OpenAIHTTPResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: sseStream.body)
        }
        return jsonResponse(message)
    }

    // MARK: - Anthropic count_tokens

    func handleAnthropicCountTokens(body: Data) -> OpenAIHTTPResponse {
        let request: AnthropicRequest
        do {
            request = try JSONDecoder().decode(AnthropicRequest.self, from: body)
        } catch {
            return anthropicError("invalid count_tokens request JSON")
        }
        let toolPlan: ToolChoicePlan
        let toolSpecs: [SendableJSON]?
        do {
            toolPlan = try ToolChoicePlan.anthropic(
                request.toolChoice, tools: request.tools)
            let filtered = try toolPlan.filtering(request.tools)
            toolSpecs = filtered?.map { tool in
                let fields = tool.objectValue ?? [:]
                let function: [String: SendableJSON] = [
                    "name": fields["name"] ?? .string(""),
                    "description": fields["description"] ?? .string(""),
                    "parameters": fields["input_schema"] ?? .object([:])
                ]
                return .object(["type": .string("function"), "function": .object(function)])
            }
        } catch {
            return anthropicError(String(describing: error))
        }
        let structuredOutput: StructuredOutputSpec?
        do {
            structuredOutput = try anthropicStructuredOutput(request.outputConfig)
        } catch {
            return anthropicError(String(describing: error))
        }
        var messages: [OpenAIChatMessage] = []
        var system = anthropicSystem(request.system)
        let instruction = [toolPlan.instruction, structuredOutput?.instruction]
            .compactMap { $0 }.filter { !$0.isEmpty }.joined(separator: "\n\n")
        if !instruction.isEmpty {
            system = system.isEmpty ? instruction : system + "\n\n" + instruction
        }
        if !system.isEmpty {
            messages.append(OpenAIChatMessage(role: "system", content: system))
        }
        for message in request.messages {
            guard ["user", "assistant"].contains(message.role) else {
                return anthropicError("messages: role must be user or assistant")
            }
            do {
                if message.role == "assistant" {
                    try appendAnthropicAssistantContent(message.content, to: &messages)
                } else {
                    try appendAnthropicUserContent(message.content, to: &messages)
                }
            } catch {
                return anthropicError(mediaErrorMessage(error))
            }
        }
        messages = OpenAILegacyFunctions.reorderToolResults(messages)
        let thinkingOff = request.thinking?.type?.lowercased() == "disabled"
        var templateOptions = ChatTemplateOptions(
            enableThinking: thinkingOff ? false : true,
            reasoningEffort: anthropicEffort(request.outputConfig?.effort),
            preserveThinking: request.preserveThinking ?? true)
        templateOptions.tools = toolSpecs
        let prompt: String
        do {
            prompt = try chatPromptFormatter(messages, templateOptions)
        } catch {
            return anthropicError("unable to render the count_tokens prompt")
        }
        var mediaTokens = 0
        for attachment in messages.flatMap(\.attachments) {
            switch attachment {
            case .image: mediaTokens += 1_000
            case .pdf: mediaTokens += 1_500
            case .video: mediaTokens += 2_000
            }
        }
        // The HTTP layer estimates from the exact rendered prompt rather than
        // raw message text, so tool definitions, tool-choice directives, tool
        // history and media markers are included in the estimate. The real
        // tokenizer is not exposed here; media rows use the same representative
        // counts as before.
        let inputTokens = max(1, (prompt.count + 3) / 4 + mediaTokens)
        return jsonResponse(["input_tokens": inputTokens])
    }
}
