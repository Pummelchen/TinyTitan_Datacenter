import Foundation
import Tokenizers

public struct QwenChatMessage: Equatable, Sendable {
    public let role: String
    public let content: String

    public init(role: String, content: String) {
        self.role = role
        self.content = content
    }
}

public enum QwenRawTokenizerError: Error, Equatable, Sendable {
    case nonMonotonicDetokenization(token: Int, recentTokens: [Int])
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

    public func formatChatPrompt(messages: [QwenChatMessage]) throws -> String {
        let templateMessages: [Tokenizers.Message] = messages.map {
            ["role": $0.role, "content": $0.content]
        }
        let ids = try tokenizer.applyChatTemplate(
            messages: templateMessages,
            chatTemplate: chatTemplate.map(ChatTemplateArgument.literal),
            addGenerationPrompt: true,
            truncation: false,
            maxLength: nil,
            tools: nil
        )
        return decode(ids, skipSpecialTokens: false)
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
