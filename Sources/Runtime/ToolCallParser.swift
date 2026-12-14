import Foundation

/// A tool call recovered from the model's `<tool_call>` output.
public struct ParsedToolCall: Equatable, Sendable {
    public let name: String
    /// JSON object string, ready for `function.arguments`.
    public let arguments: String

    public init(name: String, arguments: String) {
        self.name = name
        self.arguments = arguments
    }
}

/// Parses the function-call format Qwen 3.8's chat template documents:
///
/// ```
/// <tool_call>
/// <function=NAME>
/// <parameter=KEY>
/// VALUE
/// </parameter>
/// </function>
/// </tool_call>
/// ```
///
/// Everything outside the markers is ordinary answer text, so a model that
/// answers without calling a tool is unaffected.
public enum QwenToolCallParser {
    public static func parse(_ text: String) -> (content: String, calls: [ParsedToolCall]) {
        guard text.contains("<tool_call>") else { return (text, []) }
        var content = ""
        var calls: [ParsedToolCall] = []
        var scanner = Substring(text)
        while let start = scanner.range(of: "<tool_call>") {
            content += scanner[..<start.lowerBound]
            var body = scanner[start.upperBound...]
            if let end = body.range(of: "</tool_call>") {
                let block = body[..<end.lowerBound]
                let original = scanner[start.lowerBound..<end.upperBound]
                let parsed = parseBlock(block)
                if parsed.isEmpty {
                    // Malformed blocks are not calls; keep every byte of them
                    // in the answer text instead of dropping them.
                    content += original
                } else {
                    calls.append(contentsOf: parsed)
                }
                body = body[end.upperBound...]
            } else {
                // An unterminated call is not a call; keep it as text so nothing
                // the model wrote disappears.
                content += "<tool_call>" + body
                body = ""
            }
            scanner = body
        }
        content += scanner
        return (content, calls)
    }

    private static func parseBlock(_ block: Substring) -> [ParsedToolCall] {
        var calls: [ParsedToolCall] = []
        var cursor = block.startIndex
        while true {
            while cursor < block.endIndex, block[cursor].isWhitespace {
                cursor = block.index(after: cursor)
            }
            if cursor == block.endIndex { break }
            guard cursor < block.endIndex,
                block[cursor...].hasPrefix("<function=")
            else { return [] }
            let nameStart = block.index(cursor, offsetBy: "<function=".count)
            guard let nameEnd = block[nameStart...].firstIndex(of: ">") else { return [] }
            let name = String(block[nameStart..<nameEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !name.isEmpty else { return [] }
            let bodyStart = block.index(after: nameEnd)
            guard let close = block[bodyStart...].range(of: "</function>") else { return [] }
            guard let object = parseParameters(block[bodyStart..<close.lowerBound]) else {
                return []
            }
            guard
                let data = try? JSONSerialization.data(
                    withJSONObject: object, options: [.sortedKeys]),
                let encoded = String(data: data, encoding: .utf8)
            else { return [] }
            calls.append(ParsedToolCall(name: name, arguments: encoded))
            cursor = close.upperBound
        }
        return calls
    }

    private static func parseParameters(_ body: Substring) -> [String: String]? {
        var object: [String: String] = [:]
        var cursor = body.startIndex
        while true {
            while cursor < body.endIndex, body[cursor].isWhitespace {
                cursor = body.index(after: cursor)
            }
            if cursor == body.endIndex { break }
            guard body[cursor...].hasPrefix("<parameter=") else { return nil }
            let keyStart = body.index(cursor, offsetBy: "<parameter=".count)
            guard let keyEnd = body[keyStart...].firstIndex(of: ">") else { return nil }
            let key = String(body[keyStart..<keyEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            guard !key.isEmpty else { return nil }
            let valueStart = body.index(after: keyEnd)
            guard let close = body[valueStart...].range(of: "</parameter>") else {
                return nil
            }
            var value = String(body[valueStart..<close.lowerBound])
            if value.hasPrefix("\n") { value.removeFirst() }
            if value.hasSuffix("\n") { value.removeLast() }
            object[key] = value
            cursor = close.upperBound
        }
        return object
    }
}
