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
///
/// Bare Mistral-style calls (`NAME{...}` for a declared tool) are also
/// recovered: a partial tool name at a chunk boundary is held back, and the
/// argument object is buffered until its matching closing brace arrives.
public struct QwenStreamingToolCallParser: Sendable {
    private let tools: [SendableJSON]?
    private let bareNames: [String]
    private var buffer = ""
    private var inToolCall = false
    private var lastContentCharacter: Character?

    public init(tools: [SendableJSON]? = nil) {
        self.tools = tools
        self.bareNames = QwenToolCallParser.bareToolNames(tools)
    }

    public mutating func consume(_ delta: String) -> [QwenStreamingEvent] {
        guard !delta.isEmpty else { return [] }
        buffer += delta
        var events: [QwenStreamingEvent] = []
        func emitContent(_ text: String) {
            guard !text.isEmpty else { return }
            events.append(.content(text))
            lastContentCharacter = text.last
        }
        while true {
            if inToolCall {
                guard let end = buffer.range(of: "</tool_call>") else { break }
                let block = String(buffer[..<end.lowerBound])
                buffer = String(buffer[end.upperBound...])
                inToolCall = false
                let wrapped = "<tool_call>" + block + "</tool_call>"
                let parsed = QwenToolCallParser.parse(wrapped, tools: tools)
                if parsed.calls.isEmpty {
                    emitContent(wrapped)
                } else {
                    events.append(contentsOf: parsed.calls.map { .toolCall($0) })
                    lastContentCharacter = ">"
                }
                continue
            }
            let markerRange = buffer.range(of: "<tool_call>")
            let bareCall = QwenToolCallParser.nextBareCall(
                in: buffer, from: buffer.startIndex, names: bareNames)
            var validBlockStart: Range<String.Index>?
            var holdStart: String.Index?
            var invalidMarkerEnd: String.Index?
            if let markerRange {
                let previous: Character?
                if markerRange.lowerBound > buffer.startIndex {
                    previous = buffer[buffer.index(before: markerRange.lowerBound)]
                } else {
                    previous = lastContentCharacter
                }
                let decision = QwenToolCallParser.isToolCallOpener(
                    in: buffer, tagStart: markerRange.lowerBound,
                    tagEnd: markerRange.upperBound, previousCharacter: previous, final: false)
                if decision == true {
                    validBlockStart = markerRange
                } else if decision == nil {
                    holdStart = markerRange.lowerBound
                } else {
                    invalidMarkerEnd = markerRange.upperBound
                }
            }
            let bareBeforeValid: Bool = {
                guard let bareCall else { return false }
                if let validBlockStart {
                    return bareCall.range.lowerBound < validBlockStart.lowerBound
                }
                if let holdStart {
                    return bareCall.range.lowerBound < holdStart
                }
                return true
            }()
            if let bareCall, bareBeforeValid {
                let prefix = String(buffer[..<bareCall.range.lowerBound])
                emitContent(prefix)
                buffer = String(buffer[bareCall.range.lowerBound...])
                let brace = buffer.index(buffer.startIndex, offsetBy: bareCall.name.count)
                if let close = QwenToolCallParser.matchingBrace(in: buffer, from: brace) {
                    let argumentsText = String(buffer[brace...close])
                    let afterClose = buffer.index(after: close)
                    let remainder = String(buffer[afterClose...])
                    if let call = QwenToolCallParser.makeBareCall(
                        name: bareCall.name, argumentsText: argumentsText, tools: tools)
                    {
                        events.append(.toolCall(call))
                        lastContentCharacter = ">"
                    } else {
                        emitContent(String(buffer[..<afterClose]))
                    }
                    buffer = remainder
                    continue
                }
                break
            }
            if let validBlockStart {
                emitContent(String(buffer[..<validBlockStart.lowerBound]))
                buffer = String(buffer[validBlockStart.upperBound...])
                inToolCall = true
                continue
            }
            if let holdStart {
                emitContent(String(buffer[..<holdStart]))
                buffer = String(buffer[holdStart...])
                break
            }
            if let invalidMarkerEnd {
                emitContent(String(buffer[..<invalidMarkerEnd]))
                buffer = String(buffer[invalidMarkerEnd...])
                continue
            }
            let hold = Self.heldBackSuffixLength(buffer, names: bareNames)
            if hold > 0 {
                let cut = buffer.index(buffer.endIndex, offsetBy: -hold)
                emitContent(String(buffer[..<cut]))
                buffer = String(buffer[cut...])
            } else if !buffer.isEmpty {
                emitContent(buffer)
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

    private static func heldBackSuffixLength(_ text: String, names: [String]) -> Int {
        let marker = "<tool_call>"
        let characters = Array(text)
        let maximumName = names.map(\.count).max() ?? 0
        let maximum = min(max(marker.count, maximumName), characters.count)
        for length in stride(from: maximum, through: 1, by: -1) {
            let suffix = String(characters[(characters.count - length)...])
            if marker.hasPrefix(suffix) || names.contains(where: { $0.hasPrefix(suffix) }) {
                return length
            }
        }
        return 0
    }
}
