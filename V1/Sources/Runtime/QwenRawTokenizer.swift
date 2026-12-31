import Foundation
import Tokenizers

public struct QwenChatMessage: Equatable, Sendable {
    public let role: String
    public let content: String
    /// Reasoning the caller wants preserved for a prior assistant turn.
    public let reasoningContent: String?
    /// Tool calls a prior assistant turn made, in OpenAI shape.
    public let toolCalls: [SendableJSON]?
    /// The call a `tool` message answers.
    public let toolCallID: String?

    public init(
        role: String, content: String, reasoningContent: String? = nil,
        toolCalls: [SendableJSON]? = nil, toolCallID: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
        self.toolCalls = toolCalls
        self.toolCallID = toolCallID
    }
}

public enum QwenRawTokenizerError: Error, Equatable, Sendable {
    case nonMonotonicDetokenization(token: Int, recentTokens: [Int])
    case unsupportedReasoningEffort(String)
    case invalidChatTemplateOption(String)
    case invalidToolShape
}

/// A scalar that can be handed to the Jinja chat template.
public enum ChatTemplateValue: Equatable, Sendable, Codable {
    case string(String)
    case bool(Bool)
    case int(Int)
    case double(Double)

    public init(from decoder: any Swift.Decoder) throws {
        let container = try decoder.singleValueContainer()
        if let value = try? container.decode(Bool.self) {
            self = .bool(value)
        } else if let value = try? container.decode(Int.self) {
            self = .int(value)
        } else if let value = try? container.decode(Double.self) {
            self = .double(value)
        } else if let value = try? container.decode(String.self) {
            self = .string(value)
        } else {
            throw Swift.DecodingError.dataCorruptedError(
                in: container,
                debugDescription: "chat_template_kwargs values must be string, boolean, or number")
        }
    }

    public func encode(to encoder: any Swift.Encoder) throws {
        var container = encoder.singleValueContainer()
        switch self {
        case .string(let value): try container.encode(value)
        case .bool(let value): try container.encode(value)
        case .int(let value): try container.encode(value)
        case .double(let value): try container.encode(value)
        }
    }

    var renderValue: any Sendable {
        switch self {
        case .string(let value): return value
        case .bool(let value): return value
        case .int(let value): return value
        case .double(let value): return value
        }
    }
}

/// Template variables read by the installed Qwen chat template.
///
/// Qwen 3.8 accepts `xhigh`/`medium`/`low` and defaults to `xhigh`. Qwen 4
/// accepts `xhigh`/`high`/`low`/`off` and defaults to `high`. The union is
/// validated here and narrowed to the installed template's spelling in
/// `QwenRawTokenizer.formatChatPrompt`.
public struct ChatTemplateOptions: Equatable, Sendable {
    public static let supportedReasoningEfforts = ["xhigh", "high", "medium", "low"]
    public static let qwen38ReasoningEfforts = ["xhigh", "medium", "low"]
    public static let qwen4ReasoningEfforts = ["xhigh", "high", "low", "off"]
    /// Spellings other servers accept for "do not think": the sister project
    /// sends `off`, and OpenAI-style clients send `none`.
    public static let thinkingOffEfforts = ["off", "none", "disabled"]
    private static let typedOptionKeys: Set<String> = [
        "enable_thinking", "reasoning_effort", "preserve_thinking"
    ]

    public var enableThinking: Bool?
    public var reasoningEffort: String?
    /// Render prior assistant reasoning back inside `<think>…</think>`.
    public var preserveThinking: Bool?
    /// OpenAI-shaped `tools` to render into the system turn.
    public var tools: [SendableJSON]?
    /// Forced assistant prefix for a required/specific tool call. Prompt
    /// formatters whose wire format can carry an assistant prefill (Mistral)
    /// embed it in the rendered prompt instead of relying on a raw suffix.
    public var toolCallPrefill: String?
    /// Any other template variable, passed through verbatim.
    public var extra: [String: ChatTemplateValue]

    public init(
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil,
        preserveThinking: Bool? = nil,
        tools: [SendableJSON]? = nil,
        toolCallPrefill: String? = nil,
        extra: [String: ChatTemplateValue] = [:]
    ) {
        self.enableThinking = enableThinking
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
        self.tools = tools
        self.toolCallPrefill = toolCallPrefill
        self.extra = extra
    }

    /// Folds `chat_template_kwargs` entries for the two variables this server
    /// understands into their typed fields.
    public mutating func merge(kwargs: [String: ChatTemplateValue]) {
        for (key, value) in kwargs {
            switch (key, value) {
            case ("enable_thinking", .bool(let enabled)): enableThinking = enabled
            case ("reasoning_effort", .string(let effort)): reasoningEffort = effort
            case ("preserve_thinking", .bool(let preserved)): preserveThinking = preserved
            default: extra[key] = value
            }
        }
    }

    /// Whether an effort spelling means "do not think".
    public static func turnsThinkingOff(_ effort: String) -> Bool {
        thinkingOffEfforts.contains(effort.lowercased())
    }

    public func additionalContext() throws -> [String: any Sendable] {
        for key in extra.keys where Self.typedOptionKeys.contains(key) {
            throw QwenRawTokenizerError.invalidChatTemplateOption(key)
        }
        var context: [String: any Sendable] = [:]
        if let reasoningEffort {
            if Self.turnsThinkingOff(reasoningEffort) {
                // An explicit `enable_thinking` still wins.
                if enableThinking == nil { context["enable_thinking"] = false }
            } else if Self.supportedReasoningEfforts.contains(reasoningEffort) {
                // Qwen 4's template rejects an explicit effort together with
                // `enable_thinking=false`; an explicit switch still wins.
                if enableThinking != false { context["reasoning_effort"] = reasoningEffort }
            } else {
                throw QwenRawTokenizerError.unsupportedReasoningEffort(reasoningEffort)
            }
        }
        if let enableThinking { context["enable_thinking"] = enableThinking }
        if let preserveThinking { context["preserve_thinking"] = preserveThinking }
        for (key, value) in extra { context[key] = value.renderValue }
        return context
    }

    public var isEmpty: Bool {
        enableThinking == nil && reasoningEffort == nil && preserveThinking == nil
            && tools == nil && toolCallPrefill == nil && extra.isEmpty
    }
}

public struct QwenRawTokenizer: Sendable {
    /// Qwen 4 marks these as special tokens, but they are still model-visible
    /// protocol data for the reasoning splitter and tool parser.
    private static let visibleProtocolTokens: Set<String> = [
        "<think>", "</think>", "<tool_call>", "</tool_call>"
    ]
    /// Used only when the tokenizer metadata cannot be read. Qwen 3.8 and Qwen 4
    /// share the control-token vocabulary; the four visible protocol markers are
    /// deliberately absent so they survive generated-text decoding.
    private static let fallbackInvisibleSpecialTokens = [
        "<|endoftext|>", "<|im_start|>", "<|im_end|>",
        "<|object_ref_start|>", "<|object_ref_end|>", "<|box_start|>", "<|box_end|>",
        "<|quad_start|>", "<|quad_end|>", "<|vision_start|>", "<|vision_end|>",
        "<|vision_pad|>", "<|image_pad|>", "<|video_pad|>",
        "<|fim_prefix|>", "<|fim_middle|>", "<|fim_suffix|>", "<|fim_pad|>",
        "<|repo_name|>", "<|file_sep|>", "<tool_response>", "</tool_response>",
        "<|audio_start|>", "<|audio_end|>", "<tts_pad>", "<tts_text_bos>",
        "<tts_text_eod>", "<tts_text_bos_single>", "<|audio_pad|>",
    ]

    private let tokenizer: any Tokenizer
    private let chatTemplate: String?
    private let invisibleSpecialTokens: [String]
    /// The directory actually used after `tokenizer-compat` resolution.
    public let resolvedTokenizerDirectory: URL

    public init(tokenizerDirectory: URL) async throws {
        let effectiveDirectory = Self.resolveTokenizerDirectory(tokenizerDirectory)
        resolvedTokenizerDirectory = effectiveDirectory
        tokenizer = try await AutoTokenizer.from(modelFolder: effectiveDirectory)
        chatTemplate = try Self.loadChatTemplate(
            from: effectiveDirectory, fallback: tokenizerDirectory)
        invisibleSpecialTokens = Self.loadInvisibleSpecialTokens(from: effectiveDirectory)
    }

    /// The Qwen 4 repository ships its standard-HF tokenizer under
    /// `tokenizer-compat/`; the root uses the Python `Qwen4Tokenizer` class.
    /// Prefer a conventional tokenizer when present, including one nested under
    /// a model package's `tokenizer/` directory.
    private static func resolveTokenizerDirectory(_ directory: URL) -> URL {
        let fileManager = FileManager.default
        let candidates = [
            directory,
            directory.appendingPathComponent("tokenizer"),
            directory.appendingPathComponent("tokenizer-compat"),
            directory.appendingPathComponent("tokenizer/tokenizer-compat"),
        ]
        for candidate in candidates
        where fileManager.fileExists(atPath: candidate.appendingPathComponent("tokenizer.json").path) {
            return candidate
        }
        return directory
    }

    private static func loadChatTemplate(from primary: URL, fallback: URL) throws -> String? {
        let fileManager = FileManager.default
        for directory in [primary, fallback] {
            let templateURL = directory.appendingPathComponent("chat_template.jinja")
            if fileManager.fileExists(atPath: templateURL.path) {
                return compatibleChatTemplate(try String(contentsOf: templateURL, encoding: .utf8))
            }
        }
        for directory in [primary, fallback] {
            let configURL = directory.appendingPathComponent("tokenizer_config.json")
            guard let data = try? Data(contentsOf: configURL),
                let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
                let template = object["chat_template"] as? String
            else { continue }
            return compatibleChatTemplate(template)
        }
        return nil
    }

    /// swift-jinja reserves `call` as a keyword, while the Qwen 4 Jinja
    /// compatibility template uses `call` as its loop variable name. Rename
    /// only those code identifiers; the rendered prompt is unchanged.
    private static func compatibleChatTemplate(_ template: String) -> String {
        template
            .replacingOccurrences(of: "for call in", with: "for toolCall in")
            .replacingOccurrences(of: "call is mapping", with: "toolCall is mapping")
            .replacingOccurrences(of: "call.get(", with: "toolCall.get(")
            .replacingOccurrences(of: "call.id", with: "toolCall.id")
    }

    /// `decode(skipSpecialTokens: true)` would drop Qwen 4's `<tool_call>` and
    /// `<think>` tokens because they are special in the Qwen 4 tokenizer. The
    /// generated-text decoder instead removes only non-protocol control tokens.
    private static func loadInvisibleSpecialTokens(from directory: URL) -> [String] {
        var tokens = Set<String>()
        let tokenizerJSON = directory.appendingPathComponent("tokenizer.json")
        if let data = try? Data(contentsOf: tokenizerJSON),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let addedTokens = object["added_tokens"] as? [[String: Any]]
        {
            for entry in addedTokens
            where (entry["special"] as? Bool) == true && (entry["content"] as? String) != nil {
                if let content = entry["content"] as? String { tokens.insert(content) }
            }
        }
        let configURL = directory.appendingPathComponent("tokenizer_config.json")
        if let data = try? Data(contentsOf: configURL),
            let object = try? JSONSerialization.jsonObject(with: data) as? [String: Any],
            let decoder = object["added_tokens_decoder"] as? [String: Any]
        {
            for value in decoder.values {
                guard let entry = value as? [String: Any],
                    (entry["special"] as? Bool) == true,
                    let content = entry["content"] as? String
                else { continue }
                tokens.insert(content)
            }
        }
        tokens.subtract(visibleProtocolTokens)
        if tokens.isEmpty {
            tokens = Set(fallbackInvisibleSpecialTokens)
        }
        return tokens.sorted {
            if $0.count == $1.count { return $0 < $1 }
            return $0.count > $1.count
        }
    }

    /// Qwen 3.8 understands `xhigh`/`medium`/`low`; Qwen 4 understands
    /// `xhigh`/`high`/`low`/`off`. The API accepts the union and this maps the
    /// one template-specific spelling before rendering.
    static func resolvedReasoningEffort(_ effort: String?, template: String?) -> String? {
        guard let effort, let template else { return effort }
        let lower = effort.lowercased()
        guard !ChatTemplateOptions.turnsThinkingOff(lower) else { return effort }
        let supportsHigh =
            template.contains("'high'") || template.contains("\"high\"")
        let supportsMedium =
            template.contains("'medium'") || template.contains("\"medium\"")
        if supportsHigh, !supportsMedium, lower == "medium" { return "high" }
        if supportsMedium, !supportsHigh, lower == "high" { return "xhigh" }
        return effort
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func decode(_ tokens: [Int], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens)
    }

    /// Encoded token strings in token-ID order, as consumed by a grammar engine.
    ///
    /// Qwen's model vocabulary is larger than the tokenizer's populated range;
    /// unknown/padded IDs receive a unique placeholder that no grammar will
    /// accept, so a grammar mask suppresses them instead of treating an empty
    /// token as an epsilon transition.
    public func grammarVocabulary(size: Int) -> [String] {
        guard size > 0 else { return [] }
        var result = [String](repeating: "", count: size)
        for id in 0..<size {
            if let token = tokenizer.convertIdToToken(id), !token.isEmpty {
                result[id] = token
            } else {
                result[id] = "<|unused_\(id)|>"
            }
        }
        return result
    }

    /// Decode generated tokens without losing Qwen 4's special-token protocol
    /// markers while still suppressing unrelated control tokens.
    public func decodeGenerated(_ tokens: [Int]) -> String {
        var text = tokenizer.decode(tokens: tokens, skipSpecialTokens: false)
        for token in invisibleSpecialTokens {
            text = text.replacingOccurrences(of: token, with: "")
        }
        return text
    }

    public func formatChatPrompt(
        messages: [QwenChatMessage],
        options: ChatTemplateOptions = ChatTemplateOptions()
    ) throws -> String {
        let templateTools: [Tokenizers.ToolSpec]?
        if let tools = options.tools {
            templateTools = try tools.map { tool in
                try Self.toolSpec(from: tool)
            }
        } else {
            templateTools = nil
        }
        let templateMessages: [Tokenizers.Message] = try messages.map { message in
            let role = message.role == "developer" ? "system" : message.role
            var rendered: Tokenizers.Message = [
                "role": role, "content": message.content
            ]
            if let reasoning = message.reasoningContent, !reasoning.isEmpty {
                rendered["reasoning_content"] = reasoning
            }
            if let calls = message.toolCalls, !calls.isEmpty {
                for call in calls {
                    guard case .object = call else {
                        throw QwenRawTokenizerError.invalidToolShape
                    }
                }
                rendered["tool_calls"] = calls.map(\.renderValue)
            }
            if let id = message.toolCallID, !id.isEmpty {
                rendered["tool_call_id"] = id
            }
            return rendered
        }
        var resolvedOptions = options
        resolvedOptions.reasoningEffort = Self.resolvedReasoningEffort(
            options.reasoningEffort, template: chatTemplate)
        let additionalContext = try resolvedOptions.additionalContext()
        let ids = try tokenizer.applyChatTemplate(
            messages: templateMessages,
            chatTemplate: chatTemplate.map(ChatTemplateArgument.literal),
            addGenerationPrompt: true,
            truncation: false,
            maxLength: nil,
            tools: templateTools,
            additionalContext: additionalContext.isEmpty ? nil : additionalContext
        )
        return decode(ids, skipSpecialTokens: false)
    }

    private static func toolSpec(from tool: SendableJSON) throws -> Tokenizers.ToolSpec {
        guard case .object(let fields) = tool else {
            throw QwenRawTokenizerError.invalidToolShape
        }
        let hasDirectName: Bool
        if case .string(let name)? = fields["name"], !name.isEmpty {
            hasDirectName = true
        } else {
            hasDirectName = false
        }
        let hasFunctionName: Bool
        if case .object(let function)? = fields["function"],
            case .string(let name)? = function["name"], !name.isEmpty
        {
            hasFunctionName = true
        } else {
            hasFunctionName = false
        }
        guard hasDirectName || hasFunctionName else {
            throw QwenRawTokenizerError.invalidToolShape
        }
        guard let spec = tool.renderValue as? Tokenizers.ToolSpec else {
            throw QwenRawTokenizerError.invalidToolShape
        }
        return spec
    }
}

public struct QwenIncrementalDetokenizer: Sendable {
    private let tokenizer: QwenRawTokenizer
    private var tokens: [Int] = []
    private var windowStart: Int = 0
    private var windowBaseText: String = ""
    public private(set) var text = ""

    public init(tokenizer: QwenRawTokenizer) {
        self.tokenizer = tokenizer
    }

    public mutating func append(_ token: Int) throws -> String {
        tokens.append(token)
        let windowTokens = Array(tokens[windowStart...])
        let windowDecoded = tokenizer.decodeGenerated(windowTokens)
        if windowDecoded.hasPrefix(windowBaseText) {
            let delta = String(windowDecoded.dropFirst(windowBaseText.count))
            let emitted = delta.hasSuffix("\u{FFFD}") ? String(delta.dropLast()) : delta
            text.append(emitted)
            if windowTokens.count >= 8 && !windowDecoded.unicodeScalars.contains("\u{FFFD}") {
                windowStart += windowTokens.count - 4
                windowBaseText = tokenizer.decodeGenerated(Array(tokens[windowStart...]))
            } else {
                windowBaseText = windowDecoded
            }
            return emitted
        }
        let decoded = tokenizer.decodeGenerated(tokens)
        guard decoded.hasPrefix(text) else {
            // Tokenizer output is not prefix-monotonic across arbitrary token
            // boundaries (byte-level BPE can re-render an earlier byte when a
            // following token completes a character, and special tokens can be
            // dropped from the middle). Re-anchor instead of failing the
            // request: emit nothing for this token and let later appends and
            // `finish()` carry the authoritative text.
            windowStart = max(0, tokens.count - 4)
            windowBaseText = tokenizer.decodeGenerated(Array(tokens[windowStart...]))
            return ""
        }
        let delta = String(decoded.dropFirst(text.count))
        let emitted = delta.hasSuffix("\u{FFFD}") ? String(delta.dropLast()) : delta
        text.append(emitted)
        windowStart = max(0, tokens.count - 4)
        windowBaseText = tokenizer.decodeGenerated(Array(tokens[windowStart...]))
        return emitted
    }

    public mutating func finish() throws -> String {
        let decoded = tokenizer.decodeGenerated(tokens)
        // The full decode is authoritative. If an earlier boundary re-rendered
        // text, emit only what extends the already-delivered prefix; the stored
        // text is always the exact decode.
        let common = decoded.commonPrefix(with: text).count
        let delta = String(decoded.dropFirst(common))
        text = decoded
        return delta
    }
}
