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

/// Template variables Qwen 3.8's `chat_template.jinja` reads.
///
/// The template defaults `enable_thinking` to true and `reasoning_effort` to
/// `"xhigh"`, and raises for any effort outside `xhigh`/`medium`/`low`.
public struct ChatTemplateOptions: Equatable, Sendable {
    public static let supportedReasoningEfforts = ["xhigh", "medium", "low"]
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
    /// Any other template variable, passed through verbatim.
    public var extra: [String: ChatTemplateValue]

    public init(
        enableThinking: Bool? = nil,
        reasoningEffort: String? = nil,
        preserveThinking: Bool? = nil,
        tools: [SendableJSON]? = nil,
        extra: [String: ChatTemplateValue] = [:]
    ) {
        self.enableThinking = enableThinking
        self.reasoningEffort = reasoningEffort
        self.preserveThinking = preserveThinking
        self.tools = tools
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
                context["reasoning_effort"] = reasoningEffort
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
            && extra.isEmpty
    }
}

public struct QwenRawTokenizer: Sendable {
    private let tokenizer: any Tokenizer
    private let chatTemplate: String?

    public init(tokenizerDirectory: URL) async throws {
        tokenizer = try await AutoTokenizer.from(modelFolder: tokenizerDirectory)
        let templateURL = tokenizerDirectory.appendingPathComponent("chat_template.jinja")
        if FileManager.default.fileExists(atPath: templateURL.path) {
            chatTemplate = try String(contentsOf: templateURL, encoding: .utf8)
        } else {
            chatTemplate = nil
        }
    }

    public func encode(_ text: String) -> [Int] {
        tokenizer.encode(text: text, addSpecialTokens: false)
    }

    public func decode(_ tokens: [Int], skipSpecialTokens: Bool = true) -> String {
        tokenizer.decode(tokens: tokens, skipSpecialTokens: skipSpecialTokens)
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
            var rendered: Tokenizers.Message = [
                "role": message.role, "content": message.content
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
        let additionalContext = try options.additionalContext()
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
        let windowDecoded = tokenizer.decode(windowTokens, skipSpecialTokens: true)
        if windowDecoded.hasPrefix(windowBaseText) {
            let delta = String(windowDecoded.dropFirst(windowBaseText.count))
            let emitted = delta.hasSuffix("\u{FFFD}") ? String(delta.dropLast()) : delta
            text.append(emitted)
            if windowTokens.count >= 8 && !windowDecoded.unicodeScalars.contains("\u{FFFD}") {
                windowStart += windowTokens.count - 4
                windowBaseText = tokenizer.decode(Array(tokens[windowStart...]), skipSpecialTokens: true)
            } else {
                windowBaseText = windowDecoded
            }
            return emitted
        }
        let decoded = tokenizer.decode(tokens, skipSpecialTokens: true)
        guard decoded.hasPrefix(text) else {
            // Tokenizer output is not prefix-monotonic across arbitrary token
            // boundaries (byte-level BPE can re-render an earlier byte when a
            // following token completes a character, and special tokens can be
            // dropped from the middle). Re-anchor instead of failing the
            // request: emit nothing for this token and let later appends and
            // `finish()` carry the authoritative text.
            windowStart = max(0, tokens.count - 4)
            windowBaseText = tokenizer.decode(Array(tokens[windowStart...]), skipSpecialTokens: true)
            return ""
        }
        let delta = String(decoded.dropFirst(text.count))
        let emitted = delta.hasSuffix("\u{FFFD}") ? String(delta.dropLast()) : delta
        text.append(emitted)
        windowStart = max(0, tokens.count - 4)
        windowBaseText = tokenizer.decode(Array(tokens[windowStart...]), skipSpecialTokens: true)
        return emitted
    }

    public mutating func finish() throws -> String {
        let decoded = tokenizer.decode(tokens, skipSpecialTokens: true)
        // The full decode is authoritative. If an earlier boundary re-rendered
        // text, emit only what extends the already-delivered prefix; the stored
        // text is always the exact decode.
        let common = decoded.commonPrefix(with: text).count
        let delta = String(decoded.dropFirst(common))
        text = decoded
        return delta
    }
}
