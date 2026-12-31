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
/// Bare Mistral-style calls (`NAME{...}` or `tool_call{"name":"NAME",...}`
/// for a declared tool) are also recovered: a partial tool/wrapper name at a
/// chunk boundary is held back, and the JSON payload is buffered until its
/// matching closing delimiter arrives.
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
        return drain(final: false)
    }

    public mutating func finish() -> [QwenStreamingEvent] {
        var events = drain(final: true)
        if inToolCall {
            if let recovered = QwenToolCallParser.recoverUnclosedToolCallBlock(
                buffer, tools: tools)
            {
                events.append(contentsOf: recovered.calls.map { .toolCall($0) })
                lastContentCharacter = ">"
                buffer = ""
                inToolCall = false
                if !recovered.trailing.isEmpty {
                    let tailParsed = QwenToolCallParser.parse(recovered.trailing, tools: tools)
                    if !tailParsed.content.isEmpty {
                        events.append(.content(tailParsed.content))
                    }
                    events.append(contentsOf: tailParsed.calls.map { .toolCall($0) })
                }
            } else {
                if !buffer.isEmpty {
                    events.append(.content("<tool_call>" + buffer))
                }
                buffer = ""
                inToolCall = false
            }
        } else if !buffer.isEmpty {
            let parsed = QwenToolCallParser.parse(buffer, tools: tools)
            if parsed.calls.isEmpty {
                events.append(.content(buffer))
            } else {
                if !parsed.content.isEmpty {
                    events.append(.content(parsed.content))
                }
                events.append(contentsOf: parsed.calls.map { .toolCall($0) })
            }
            buffer = ""
        }
        return events
    }

    private mutating func drain(final: Bool) -> [QwenStreamingEvent] {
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
            let bareCandidate = QwenToolCallParser.nextBareCandidate(
                in: buffer, from: buffer.startIndex, names: bareNames,
                previousCharacterAtStart: lastContentCharacter, final: final)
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
                    tagEnd: markerRange.upperBound, previousCharacter: previous, final: final)
                if decision == true {
                    validBlockStart = markerRange
                } else if decision == nil {
                    holdStart = markerRange.lowerBound
                } else {
                    invalidMarkerEnd = markerRange.upperBound
                }
            }
            let bareBeforeValid: Bool = {
                guard let bareCandidate else { return false }
                if let validBlockStart {
                    return bareCandidate.range.lowerBound < validBlockStart.lowerBound
                }
                if let holdStart {
                    return bareCandidate.range.lowerBound < holdStart
                }
                if let invalidMarkerEnd {
                    return bareCandidate.range.lowerBound < invalidMarkerEnd
                }
                return true
            }()
            if let bareCandidate, bareBeforeValid {
                let prefix = String(buffer[..<bareCandidate.range.lowerBound])
                emitContent(prefix)
                buffer = String(buffer[bareCandidate.range.lowerBound...])
                switch bareCandidate.kind {
                case .directTool(let toolName):
                    let brace = buffer.index(buffer.startIndex, offsetBy: toolName.count)
                    if let close = QwenToolCallParser.matchingBrace(in: buffer, from: brace) {
                        let argumentsText = String(buffer[brace...close])
                        let afterClose = buffer.index(after: close)
                        let remainder = String(buffer[afterClose...])
                        if let call = QwenToolCallParser.makeBareCall(
                            name: toolName, argumentsText: argumentsText, tools: tools)
                        {
                            events.append(.toolCall(call))
                            lastContentCharacter = ">"
                        } else {
                            emitContent(String(buffer[..<afterClose]))
                        }
                        buffer = remainder
                        continue
                    }
                    if final {
                        emitContent(buffer)
                        buffer = ""
                    }
                    return events
                case .wrapper(let keyword, _):
                    guard let jsonOpen = QwenToolCallParser.wrapperJSONOpenIndex(
                        in: buffer,
                        after: buffer.index(buffer.startIndex, offsetBy: keyword.count))
                    else {
                        let keywordEnd = buffer.index(buffer.startIndex, offsetBy: keyword.count)
                        emitContent(String(buffer[..<keywordEnd]))
                        buffer = String(buffer[keywordEnd...])
                        continue
                    }
                    if let close = QwenToolCallParser.matchingJSONContainer(
                        in: buffer, from: jsonOpen)
                    {
                        let jsonText = String(buffer[jsonOpen...close])
                        var afterClose = buffer.index(after: close)
                        if let calls = QwenToolCallParser.makeWrapperCalls(
                            jsonText: jsonText, tools: tools)
                        {
                            if buffer[afterClose...].hasPrefix("</tool_call>") {
                                afterClose = buffer.index(
                                    afterClose, offsetBy: "</tool_call>".count)
                            }
                            events.append(contentsOf: calls.map { .toolCall($0) })
                            lastContentCharacter = ">"
                        } else {
                            emitContent(String(buffer[..<afterClose]))
                        }
                        buffer = String(buffer[afterClose...])
                        continue
                    }
                    if final {
                        emitContent(buffer)
                        buffer = ""
                    }
                    return events
                case .wrapperHold(let keyword):
                    if final {
                        let keywordEnd = buffer.index(buffer.startIndex, offsetBy: keyword.count)
                        emitContent(String(buffer[..<keywordEnd]))
                        buffer = String(buffer[keywordEnd...])
                        continue
                    }
                    return events
                }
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
            if final {
                if !buffer.isEmpty {
                    emitContent(buffer)
                    buffer = ""
                }
                break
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

    private static func heldBackSuffixLength(_ text: String, names: [String]) -> Int {
        let marker = "<tool_call>"
        let wrappers = bareNamesOnlyOrWrappers(names: names)
        let characters = Array(text)
        let maximumName = wrappers.map(\.count).max() ?? 0
        let maximum = min(max(marker.count, maximumName), characters.count)
        for length in stride(from: maximum, through: 1, by: -1) {
            let suffix = String(characters[(characters.count - length)...])
            if marker.hasPrefix(suffix) || wrappers.contains(where: { $0.hasPrefix(suffix) }) {
                return length
            }
        }
        return 0
    }

    private static func bareNamesOnlyOrWrappers(names: [String]) -> [String] {
        guard !names.isEmpty else { return [] }
        return names + QwenToolCallParser.bareWrapperKeywords
    }
}
