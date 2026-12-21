import Foundation

/// One event from a Qwen `<tool_call>` stream.
public enum QwenStreamingEvent: Equatable, Sendable {
    /// Ordinary answer text outside a tool-call block.
    case content(String)
    /// A complete tool call whose closing `</tool_call>` has arrived.
    case toolCall(ParsedToolCall)
}

/// Streaming counterpart to `QwenToolCallParser`.
///
/// Text outside `<tool_call>` blocks is emitted as soon as it is safe; a
/// partial `<tool_call>` marker at the end of a chunk is held back so the
/// markup can never leak into a protocol's text delta. A tool call is emitted
/// when its block closes. Malformed and unterminated blocks stay text, matching
/// the non-streaming parser.
public struct QwenStreamingToolCallParser: Sendable {
    private let tools: [SendableJSON]?
    private var buffer = ""
    private var inToolCall = false

    public init(tools: [SendableJSON]? = nil) {
        self.tools = tools
    }

    public mutating func consume(_ delta: String) -> [QwenStreamingEvent] {
        guard !delta.isEmpty else { return [] }
        buffer += delta
        var events: [QwenStreamingEvent] = []
        while true {
            if inToolCall {
                guard let end = buffer.range(of: "</tool_call>") else { break }
                let block = String(buffer[..<end.lowerBound])
                buffer = String(buffer[end.upperBound...])
                inToolCall = false
                let wrapped = "<tool_call>" + block + "</tool_call>"
                let parsed = QwenToolCallParser.parse(wrapped, tools: tools)
                if parsed.calls.isEmpty {
                    events.append(.content(wrapped))
                } else {
                    events.append(contentsOf: parsed.calls.map { .toolCall($0) })
                }
                continue
            }
            if let start = buffer.range(of: "<tool_call>") {
                let prefix = String(buffer[..<start.lowerBound])
                if !prefix.isEmpty { events.append(.content(prefix)) }
                buffer = String(buffer[start.upperBound...])
                inToolCall = true
                continue
            }
            let hold = Self.heldBackSuffixLength(buffer)
            if hold > 0 {
                let cut = buffer.index(buffer.endIndex, offsetBy: -hold)
                let prefix = String(buffer[..<cut])
                if !prefix.isEmpty { events.append(.content(prefix)) }
                buffer = String(buffer[cut...])
            } else if !buffer.isEmpty {
                events.append(.content(buffer))
                buffer = ""
            }
            break
        }
        return events
    }

    public mutating func finish() -> [QwenStreamingEvent] {
        var events: [QwenStreamingEvent] = []
        if inToolCall {
            if !buffer.isEmpty {
                events.append(.content("<tool_call>" + buffer))
            }
            buffer = ""
            inToolCall = false
        } else if !buffer.isEmpty {
            events.append(.content(buffer))
            buffer = ""
        }
        return events
    }

    private static func heldBackSuffixLength(_ text: String) -> Int {
        let marker = "<tool_call>"
        let characters = Array(text)
        let maximum = min(marker.count, characters.count)
        for length in stride(from: maximum, through: 1, by: -1) {
            let suffix = String(characters[(characters.count - length)...])
            if marker.hasPrefix(suffix) { return length }
        }
        return 0
    }
}
