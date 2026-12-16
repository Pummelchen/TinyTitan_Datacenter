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
/// fetched with public-address and size limits. Server-side built-in tools remain
/// unavailable and fail with a spec-shaped error.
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
        let body =
            (try? JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]))
            ?? Data("{}".utf8)
        let event = event.containsHTTPLineBreak ? "error" : event
        var data = Data("event: \(event)\ndata: ".utf8)
        data.append(body)
        data.append(Data("\n\n".utf8))
        return data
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

    private func generate(
        messages: [OpenAIChatMessage], maxTokens: Int,
        stopSequences: [String] = [], sampling: SamplingConfiguration = .greedy,
        templateOptions: ChatTemplateOptions = ChatTemplateOptions(preserveThinking: true),
        toolCallPrefill: String? = nil
    ) throws -> (result: OpenAIGenerationResult, text: String, reasoning: String?, stop: String) {
        sessionLock.lock()
        defer { sessionLock.unlock() }
        applySampling(sampling)
        defer { applySampling(.greedy) }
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
        let result = try generateText(prompt, attachments, maxTokens) { _ in }
        if trace {
            let ms = Double(DispatchTime.now().uptimeNanoseconds - started) / 1_000_000
            FileHandle.standardError.write(
                Data(
                    "adapter done ms=\(Int(ms)) prompt_tokens=\(result.promptTokens) completion=\(result.completionTokens)\n".utf8))
        }
        // The adapters surface the answer only; the scratchpad is dropped here
        // rather than leaking `<think>` into a protocol's text field.
        let split = QwenReasoningSplitter.split(
            (toolCallPrefill ?? "") + result.text,
            startsInScratchpad: promptOpensScratchpad)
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
            let id: String?
            let callID: String?
            let name: String?
            let arguments: String?
            let input: String?
            let output: Content?

            enum CodingKeys: String, CodingKey {
                case type, role, content, id, name, arguments, input, output
                case callID = "call_id"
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
                case "input_text", "text", "output_text":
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
        let toolPlan: ToolChoicePlan
        let toolCatalog: OpenAIToolCatalog?
        do {
            toolPlan = try ToolChoicePlan.openAI(
                request.toolChoice, tools: request.tools, parallel: request.parallelToolCalls)
            let filtered = try toolPlan.filtering(request.tools)
            toolCatalog = try OpenAIToolCatalogBuilder.build(filtered)
        } catch {
            return openAIError(String(describing: error))
        }
        if let maxToolCalls = request.maxToolCalls, maxToolCalls < 1 {
            return openAIError("max_tool_calls must be positive")
        }
        let templateTools = toolCatalog?.modelTools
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
        do {
            switch request.input {
            case .text(let text):
                currentInputMessages.append(OpenAIChatMessage(role: "user", content: text))
            case .items(let items):
                var pendingCalls: [SendableJSON] = []
                func flushPendingCalls() {
                    guard !pendingCalls.isEmpty else { return }
                    currentInputMessages.append(
                        OpenAIChatMessage(role: "assistant", content: "", toolCalls: pendingCalls))
                    pendingCalls.removeAll()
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
                        var function: [String: SendableJSON] = [
                            "name": .string(name)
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
                    case "reasoning", "item_reference":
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
                        currentInputMessages.append(
                            OpenAIChatMessage(role: role, content: text, attachments: attachments))
                    }
                }
                flushPendingCalls()
            case nil:
                break
            }
        } catch let error as ToolChoiceError {
            return openAIError(String(describing: error))
        } catch {
            return openAIError(mediaErrorMessage(error))
        }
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
        messages = messages.mergingSystemMessages()
            .addingSystemInstruction(instruction.isEmpty ? nil : instruction)
        let maxTokens = cappedTokens(request.maxOutputTokens ?? 4_096)
        let generated: (result: OpenAIGenerationResult, text: String, reasoning: String?, stop: String)
        do {
            let sampling = try Self.resolveSampling(
                temperature: request.temperature, topP: request.topP, topK: nil, seed: nil)
            let toolCallPrefill = toolPlan.toolCallPrefill
            var templateOptions = ChatTemplateOptions(
                enableThinking: toolCallPrefill == nil,
                reasoningEffort: anthropicEffort(request.reasoning?.effort),
                preserveThinking: true)
            templateOptions.tools = templateTools
            generated = try generate(
                messages: messages, maxTokens: maxTokens, sampling: sampling,
                templateOptions: templateOptions, toolCallPrefill: toolCallPrefill)
        } catch {
            return openAIError(
                "generation failed", status: 500,
                statusText: "Internal Server Error", type: "server_error")
        }
        let toolsProvided = !(templateTools?.isEmpty ?? true)
        let parsed =
            toolsProvided
            ? QwenToolCallParser.parse(generated.text, tools: templateTools)
            : (content: generated.text, calls: [] as [ParsedToolCall])
        let toolCallLimit: Int?
        switch (toolPlan.maxToolCalls, request.maxToolCalls) {
        case (let first?, let second?): toolCallLimit = min(first, second)
        case (let first?, nil): toolCallLimit = first
        case (nil, let second?): toolCallLimit = second
        default: toolCallLimit = nil
        }
        let allowedCalls: [ParsedToolCall]
        if let allowedToolNames = toolPlan.allowedToolNames {
            allowedCalls = parsed.calls.filter { allowedToolNames.contains($0.name) }
        } else {
            allowedCalls = parsed.calls
        }
        let limitedCalls: [ParsedToolCall]
        if let maxToolCalls = toolCallLimit, allowedCalls.count > maxToolCalls {
            limitedCalls = Array(allowedCalls.prefix(maxToolCalls))
        } else {
            limitedCalls = allowedCalls
        }
        var answerText = parsed.content
        if let structuredOutput, limitedCalls.isEmpty {
            guard let normalized = structuredOutput.normalizedJSON(from: answerText) else {
                return openAIError(
                    "structured output validation failed", status: 500,
                    statusText: "Internal Server Error", type: "server_error")
            }
            answerText = normalized
        }
        let responseID = "resp_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let messageID = "msg_" + String(responseID.dropFirst(5))
        let created = Int(Date().timeIntervalSince1970)
        let outputText: [String: Any] = [
            "type": "output_text", "text": answerText, "annotations": []
        ]
        let messageItem: [String: Any] = [
            "id": messageID, "type": "message", "status": "completed",
            "role": "assistant", "content": [outputText]
        ]
        let includeMessage = !answerText.isEmpty || limitedCalls.isEmpty
        let customNames = toolCatalog?.customNames ?? []
        let toolItems: [[String: Any]] = limitedCalls.map { call in
            let callID =
                "call_"
                + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
            if customNames.contains(call.name) {
                let itemID =
                    "ctc_"
                    + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
                return [
                    "id": itemID, "type": "custom_tool_call", "status": "completed",
                    "call_id": callID, "name": call.name,
                    "input": OpenAIToolCatalogBuilder.customInput(call.arguments)
                ]
            }
            let itemID =
                "fc_"
                + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
            return [
                "id": itemID, "type": "function_call", "status": "completed",
                "arguments": call.arguments, "call_id": callID, "name": call.name
            ]
        }
        var outputItems: [[String: Any]] = []
        if includeMessage {
            outputItems.append(messageItem)
        }
        outputItems.append(contentsOf: toolItems)
        if request.store ?? true {
            let storedToolCalls: [SendableJSON] = limitedCalls.enumerated().compactMap { index, call in
                guard index < toolItems.count else { return nil }
                let item = toolItems[index]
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
                reasoningContent: generated.reasoning,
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
        let toolChoiceResponse: Any
        if let toolChoice = request.toolChoice {
            toolChoiceResponse = toolChoice.anyValue
        } else {
            toolChoiceResponse = "auto"
        }
        let toolsResponse: Any = request.tools?.map { $0.anyValue } ?? []
        let response: [String: Any] = [
            "id": responseID,
            "object": "response",
            "created_at": created,
            "completed_at": created,
            "status": "completed",
            "error": NSNull(),
            "incomplete_details": NSNull(),
            "instructions": request.instructions.map { $0 as Any } ?? NSNull(),
            "max_output_tokens": request.maxOutputTokens.map { $0 as Any } ?? NSNull(),
            "model": modelID,
            "output": outputItems,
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
            "usage": usage,
            "metadata": request.metadata ?? [:],
            "user": NSNull()
        ]
        if request.stream == true {
            var streamBody = Data()
            var sequence = 0
            func send(_ type: String, _ fields: [String: Any]) throws {
                var object = fields
                object["type"] = type
                object["sequence_number"] = sequence
                sequence += 1
                let event = frame(event: type, object: object)
                streamBody.append(event)
                try streamEventWriter?(event)
            }
            var inProgress = response
            inProgress["status"] = "in_progress"
            inProgress["completed_at"] = NSNull()
            inProgress["output"] = []
            inProgress["usage"] = NSNull()
            do {
                try send("response.created", ["response": inProgress])
                try send("response.in_progress", ["response": inProgress])
                var outputIndex = 0
                if includeMessage {
                    try send(
                        "response.output_item.added",
                        ["output_index": outputIndex, "item": messageItem])
                    try send(
                        "response.content_part.added",
                        [
                            "item_id": messageID, "output_index": outputIndex,
                            "content_index": 0,
                            "part": ["type": "output_text", "text": "", "annotations": []]
                        ])
                    if !answerText.isEmpty {
                        try send(
                            "response.output_text.delta",
                            [
                                "item_id": messageID, "output_index": outputIndex,
                                "content_index": 0, "delta": answerText
                            ])
                    }
                    try send(
                        "response.output_text.done",
                        [
                            "item_id": messageID, "output_index": outputIndex,
                            "content_index": 0, "text": answerText
                        ])
                    try send(
                        "response.content_part.done",
                        [
                            "item_id": messageID, "output_index": outputIndex,
                            "content_index": 0, "part": outputText
                        ])
                    try send(
                        "response.output_item.done",
                        ["output_index": outputIndex, "item": messageItem])
                    outputIndex += 1
                }
                for item in toolItems {
                    let itemID = item["id"] as? String ?? ""
                    let custom = item["type"] as? String == "custom_tool_call"
                    var inProgressItem = item
                    inProgressItem["status"] = "in_progress"
                    if custom {
                        inProgressItem["input"] = ""
                    } else {
                        inProgressItem["arguments"] = ""
                    }
                    try send(
                        "response.output_item.added",
                        ["output_index": outputIndex, "item": inProgressItem])
                    if custom {
                        let input = item["input"] as? String ?? ""
                        try send(
                            "response.custom_tool_call_input.delta",
                            [
                                "item_id": itemID, "output_index": outputIndex,
                                "delta": input
                            ])
                        try send(
                            "response.custom_tool_call_input.done",
                            [
                                "item_id": itemID, "output_index": outputIndex,
                                "input": input
                            ])
                    } else {
                        let arguments = item["arguments"] as? String ?? ""
                        try send(
                            "response.function_call_arguments.delta",
                            [
                                "item_id": itemID, "output_index": outputIndex,
                                "delta": arguments
                            ])
                        try send(
                            "response.function_call_arguments.done",
                            [
                                "item_id": itemID, "output_index": outputIndex,
                                "arguments": arguments
                            ])
                    }
                    try send(
                        "response.output_item.done",
                        ["output_index": outputIndex, "item": item])
                    outputIndex += 1
                }
                try send("response.completed", ["response": response])
            } catch {
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: streamBody)
            }
            return OpenAIHTTPResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: streamBody)
        }
        return jsonResponse(response)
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
            case maxTokens = "max_tokens"
            case stopSequences = "stop_sequences"
            case topP = "top_p"
            case topK = "top_k"
            case outputConfig = "output_config"
            case tools
            case toolChoice = "tool_choice"
        }
    }

    /// `output_config.effort` (low/medium/high/xhigh/max) onto the template's
    /// supported efforts (low/medium/xhigh).
    private func anthropicEffort(_ value: String?) -> String? {
        switch value?.lowercased() {
        case nil, "": return nil
        case "low": return "low"
        case "medium": return "medium"
        case "high", "xhigh", "max": return "xhigh"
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
        if messages.isEmpty {
            return anthropicError("messages: at least one message is required")
        }
        let effectiveMax = cappedTokens(maxTokens)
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
                preserveThinking: true)
            templateOptions.tools = toolSpecs
            generated = try generate(
                messages: messages, maxTokens: effectiveMax,
                stopSequences: request.stopSequences ?? [], sampling: sampling,
                templateOptions: templateOptions, toolCallPrefill: toolCallPrefill)
        } catch {
            return anthropicError(
                "generation failed", type: "api_error", status: 500,
                statusText: "Internal Server Error")
        }
        let messageID = "msg_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "")
        let reasoning = generated.reasoning ?? ""
        let usage: [String: Any] = [
            "input_tokens": generated.result.promptTokens,
            "output_tokens": generated.result.completionTokens,
            "cache_creation_input_tokens": 0,
            "cache_read_input_tokens": 0,
            "server_tool_use": NSNull(),
            "service_tier": NSNull()
        ]
        let toolsProvided = !(toolSpecs?.isEmpty ?? true)
        let parsed =
            !toolsProvided
            ? (content: generated.text, calls: [] as [ParsedToolCall])
            : QwenToolCallParser.parse(generated.text, tools: toolSpecs)
        let limitedCalls: [ParsedToolCall]
        if let maxToolCalls = toolPlan.maxToolCalls, parsed.calls.count > maxToolCalls {
            limitedCalls = Array(parsed.calls.prefix(maxToolCalls))
        } else {
            limitedCalls = parsed.calls
        }
        var answerContent = parsed.content
        if let structuredOutput, limitedCalls.isEmpty {
            guard let normalized = structuredOutput.normalizedJSON(from: answerContent) else {
                return anthropicError(
                    "structured output validation failed", type: "api_error", status: 500,
                    statusText: "Internal Server Error")
            }
            answerContent = normalized
        }
        let resolvedTools: [(id: String, name: String, arguments: String, input: Any)] = limitedCalls.map { call in
            let id = "toolu_" + UUID().uuidString.lowercased().replacingOccurrences(of: "-", with: "").prefix(24)
            let input = SendableJSON.parse(call.arguments)?.anyValue ?? [:]
            return (String(id), call.name, call.arguments, input)
        }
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
        if request.stream == true {
            var streamBody = Data()
            let start: [String: Any] = [
                "type": "message_start",
                "message": [
                    "id": messageID, "type": "message", "role": "assistant",
                    "model": modelID, "content": [], "stop_reason": NSNull(),
                    "stop_sequence": NSNull(),
                    "usage": ["input_tokens": generated.result.promptTokens, "output_tokens": 0]
                ]
            ]
            var events: [(String, [String: Any])] = [
                ("message_start", start),
                ("ping", ["type": "ping"])
            ]
            var blockIndex = 0
            if !reasoning.isEmpty {
                events.append(
                    (
                        "content_block_start",
                        [
                            "type": "content_block_start", "index": blockIndex,
                            "content_block": ["type": "thinking", "thinking": "", "signature": ""]
                        ]
                    ))
                events.append(
                    (
                        "content_block_delta",
                        [
                            "type": "content_block_delta", "index": blockIndex,
                            "delta": ["type": "thinking_delta", "thinking": reasoning]
                        ]
                    ))
                events.append(
                    (
                        "content_block_delta",
                        [
                            "type": "content_block_delta", "index": blockIndex,
                            "delta": [
                                "type": "signature_delta",
                                "signature": AnthropicThinkingSignature.sign(reasoning)
                            ]
                        ]
                    ))
                events.append(("content_block_stop", ["type": "content_block_stop", "index": blockIndex]))
                blockIndex += 1
            }
            if !answerContent.isEmpty || (reasoning.isEmpty && resolvedTools.isEmpty) {
                let emittedText = answerContent.isEmpty ? generated.text : answerContent
                events.append(
                    (
                        "content_block_start",
                        [
                            "type": "content_block_start", "index": blockIndex,
                            "content_block": ["type": "text", "text": ""]
                        ]
                    ))
                events.append(
                    (
                        "content_block_delta",
                        [
                            "type": "content_block_delta", "index": blockIndex,
                            "delta": ["type": "text_delta", "text": emittedText]
                        ]
                    ))
                events.append(("content_block_stop", ["type": "content_block_stop", "index": blockIndex]))
                blockIndex += 1
            }
            for call in resolvedTools {
                events.append(
                    (
                        "content_block_start",
                        [
                            "type": "content_block_start", "index": blockIndex,
                            "content_block": [
                                "type": "tool_use", "id": call.id, "name": call.name, "input": [:] as [String: Any]
                            ]
                        ]
                    ))
                events.append(
                    (
                        "content_block_delta",
                        [
                            "type": "content_block_delta", "index": blockIndex,
                            "delta": ["type": "input_json_delta", "partial_json": call.arguments]
                        ]
                    ))
                events.append(("content_block_stop", ["type": "content_block_stop", "index": blockIndex]))
                blockIndex += 1
            }
            events.append(
                (
                    "message_delta",
                    [
                        "type": "message_delta",
                        "delta": ["stop_reason": stopReason, "stop_sequence": NSNull()],
                        "usage": [
                            "output_tokens": generated.result.completionTokens,
                            "cache_creation_input_tokens": 0,
                            "cache_read_input_tokens": 0
                        ]
                    ]
                ))
            events.append(("message_stop", ["type": "message_stop"]))
            do {
                for (type, object) in events {
                    let event = frame(event: type, object: object)
                    streamBody.append(event)
                    try streamEventWriter?(event)
                }
            } catch {
                return OpenAIHTTPResponse(
                    statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                    body: streamBody)
            }
            return OpenAIHTTPResponse(
                statusCode: 200, statusText: "OK", contentType: "text/event-stream",
                body: streamBody)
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
        let thinkingOff = request.thinking?.type?.lowercased() == "disabled"
        var templateOptions = ChatTemplateOptions(
            enableThinking: thinkingOff ? false : true,
            reasoningEffort: anthropicEffort(request.outputConfig?.effort),
            preserveThinking: true)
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
