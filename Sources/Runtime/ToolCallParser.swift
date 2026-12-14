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
                body = body[end.upperBound...]
                if let call = parseBlock(block) {
                    calls.append(call)
                }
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

    private static func parseBlock(_ block: Substring) -> ParsedToolCall? {
        guard let nameStart = block.range(of: "<function="),
            let nameEnd = block[nameStart.upperBound...].firstIndex(of: ">")
        else { return nil }
        let name = String(block[nameStart.upperBound..<nameEnd])
            .trimmingCharacters(in: .whitespacesAndNewlines)
        guard !name.isEmpty else { return nil }

        var arguments: [(String, String)] = []
        var cursor = block[nameEnd...]
        while let open = cursor.range(of: "<parameter=") {
            guard let keyEnd = cursor[open.upperBound...].firstIndex(of: ">") else { break }
            let key = String(cursor[open.upperBound..<keyEnd])
                .trimmingCharacters(in: .whitespacesAndNewlines)
            var valueBody = cursor[cursor.index(after: keyEnd)...]
            if valueBody.hasPrefix("\n") { valueBody = valueBody.dropFirst() }
            guard let close = valueBody.range(of: "</parameter>") else { break }
            var value = String(valueBody[..<close.lowerBound])
            if value.hasSuffix("\n") { value.removeLast() }
            arguments.append((key, value))
            cursor = valueBody[close.upperBound...]
        }

        var object: [String: String] = [:]
        for (key, value) in arguments where !key.isEmpty {
            object[key] = value
        }
        let encoded =
            (try? JSONSerialization.data(
                withJSONObject: object, options: [.sortedKeys]))
            .flatMap { String(data: $0, encoding: .utf8) } ?? "{}"
        return ParsedToolCall(name: name, arguments: encoded)
    }
}
