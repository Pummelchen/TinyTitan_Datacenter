import Foundation

/// A generated answer split into the two channels Qwen 3.8 emits.
///
/// The model wraps its scratchpad in `<think>…</think>`. Upstream advertises
/// exactly that in `tokenizer_config.json` → `response_template`:
///
/// ```
/// "start_anchor": "<|im_start|>assistant\n",
/// "fields": { "reasoning_content": { "open": "<think>", "close_pattern": "</think>|(?=<tool_call>)" } }
/// ```
///
/// so a `<tool_call>` also terminates the scratchpad. This type is the single
/// place that decodes the convention, so every protocol adapter can present
/// reasoning and answer separately instead of leaking `<think>` into the answer.
public struct QwenReasoningSplit: Equatable, Sendable {
    /// The scratchpad between `<think>` and `</think>`.
    public let reasoning: String
    /// Everything the user should see.
    public let content: String

    public init(reasoning: String = "", content: String = "") {
        self.reasoning = reasoning
        self.content = content
    }

    /// `reasoning_content` for OpenAI-shaped messages, or `nil` when the model
    /// did not think — callers omit the field entirely in that case.
    public var optionalReasoning: String? {
        reasoning.isEmpty ? nil : reasoning
    }
}

/// Incremental decoder for the reasoning/answer split.
///
/// Feed generated deltas in order; each call returns the events that became
/// decidable. Tags may straddle delta boundaries, so a partial tag at the tail
/// is held back until the next delta (or `finish()`).
public struct QwenReasoningSplitter: Sendable {
    public enum Event: Equatable, Sendable {
        case reasoning(String)
        case content(String)
    }

    private enum State: Sendable {
        case preamble
        case thinking
        case answering
    }

    private enum Tag: Sendable {
        case open
        case close
        case tool
        case bareWrapper
    }

    static let openTag = "<think>"
    static let closeTag = "</think>"
    static let toolTag = "<tool_call>"
    private static let markers =
        [openTag, closeTag, toolTag] + QwenToolCallParser.bareWrapperKeywords
    private static let longestMarker = markers.map(\.count).max() ?? 0

    private var state: State = .preamble
    private var pending = ""
    private var answerNeedsTrim = false

    public private(set) var reasoning = ""
    public private(set) var content = ""

    /// `startsInScratchpad` is true when the prompt already ends with an open
    /// `<think>`, as Qwen 3.8's chat template does for the assistant turn. The
    /// completion then begins mid-scratchpad and only the closing tag appears.
    public init(startsInScratchpad: Bool = false) {
        if startsInScratchpad {
            state = .thinking
        }
    }

    /// Whether a rendered prompt leaves the scratchpad open.
    public static func opensScratchpad(_ prompt: String) -> Bool {
        var tail = Substring(prompt)
        while let last = tail.last, last.isWhitespace {
            tail = tail.dropLast()
        }
        return tail.hasSuffix(openTag)
    }

    public var split: QwenReasoningSplit {
        QwenReasoningSplit(reasoning: reasoning, content: content)
    }

    /// Consume one generated delta.
    public mutating func consume(_ delta: String) -> [Event] {
        guard !delta.isEmpty else { return [] }
        pending += delta
        return drain(final: false)
    }

    /// Flush anything still held back. Call after the last delta.
    public mutating func finish() -> [Event] {
        drain(final: true)
    }

    /// One-shot split of a complete text.
    public static func split(
        _ text: String, startsInScratchpad: Bool = false
    ) -> QwenReasoningSplit {
        var splitter = QwenReasoningSplitter(startsInScratchpad: startsInScratchpad)
        _ = splitter.consume(text)
        _ = splitter.finish()
        return splitter.split
    }

    // MARK: - Decoding

    private mutating func drain(final: Bool) -> [Event] {
        var events: [Event] = []
        while true {
            if state == .answering {
                if !pending.isEmpty {
                    emit(&events, pending)
                    pending = ""
                }
                return events
            }
            let marker = nextMarker(final: final)
            guard let hit = marker else {
                let hold = final ? 0 : Self.heldBackSuffixLength(pending)
                let end = pending.index(pending.endIndex, offsetBy: -hold)
                let slice = pending[..<end]
                // A whitespace-only preamble is usually the lead-in to
                // `"\n<think>"`; hold it until the next delta decides, because a
                // partial tag also forces this early flush.
                let possibleTagLead =
                    state == .preamble && content.isEmpty && !final
                    && slice.allSatisfy(\.isWhitespace)
                if !possibleTagLead {
                    if !slice.isEmpty {
                        emit(&events, String(slice))
                    }
                    pending = String(pending[end...])
                }
                return events
            }
            if case .hold(let holdStart) = hit {
                let slice = pending[..<holdStart]
                if !slice.isEmpty {
                    emit(&events, String(slice))
                }
                pending = String(pending[holdStart...])
                return events
            }
            guard case .marker(let tag, let start, let end) = hit else { return events }
            if pending.startIndex < start {
                let prefix = String(pending[..<start])
                // Whitespace before the opening tag belongs to neither channel.
                if !(state == .preamble && content.isEmpty && prefix.allSatisfy(\.isWhitespace)) {
                    emit(&events, prefix)
                }
            }
            switch tag {
            case .open:
                state = .thinking
                pending = String(pending[end...])
            case .close:
                state = .answering
                answerNeedsTrim = true
                pending = String(pending[end...])
            case .tool, .bareWrapper:
                // `(?=<tool_call>)` (or a bare `tool_call{...}` wrapper) closes the
                // scratchpad while keeping the call opener itself in the answer channel.
                state = .answering
                answerNeedsTrim = false
                pending = String(pending[start...])
            }
        }
    }

    private enum MarkerDecision {
        case marker(tag: Tag, start: String.Index, end: String.Index)
        case hold(String.Index)
    }

    private func characterBefore(_ index: String.Index) -> Character? {
        if index > pending.startIndex {
            return pending[pending.index(before: index)]
        }
        switch state {
        case .thinking: return reasoning.last
        case .preamble, .answering: return content.last
        }
    }

    private func nextMarker(final: Bool) -> MarkerDecision? {
        var candidates: [(Tag, String)]
        switch state {
        case .preamble:
            candidates = [(.open, Self.openTag), (.close, Self.closeTag), (.tool, Self.toolTag)]
                + QwenToolCallParser.bareWrapperKeywords.map { (.bareWrapper, $0) }
        case .thinking:
            candidates = [(.close, Self.closeTag), (.tool, Self.toolTag)]
                + QwenToolCallParser.bareWrapperKeywords.map { (.bareWrapper, $0) }
        case .answering: return nil
        }
        var searchStart = pending.startIndex
        while searchStart < pending.endIndex {
            var best: (tag: Tag, range: Range<String.Index>)?
            for (tag, marker) in candidates {
                guard let range = pending.range(
                    of: marker, options: [], range: searchStart..<pending.endIndex)
                else { continue }
                if let current = best {
                    if range.lowerBound > current.range.lowerBound { continue }
                    if range.lowerBound == current.range.lowerBound,
                        range.upperBound <= current.range.upperBound
                    {
                        continue
                    }
                }
                best = (tag, range)
            }
            guard let best else { return nil }
            if best.tag == .tool {
                let decision = QwenToolCallParser.isToolCallOpener(
                    in: pending, tagStart: best.range.lowerBound,
                    tagEnd: best.range.upperBound,
                    previousCharacter: characterBefore(best.range.lowerBound), final: final)
                if decision == true {
                    return .marker(
                        tag: .tool, start: best.range.lowerBound, end: best.range.upperBound)
                }
                if decision == nil {
                    return .hold(best.range.lowerBound)
                }
                searchStart = best.range.upperBound
                continue
            }
            if best.tag == .bareWrapper {
                if best.range.upperBound < pending.endIndex {
                    let nextChar = pending[best.range.upperBound]
                    if nextChar.isLetter || nextChar.isNumber || nextChar == "_" || nextChar == "-" {
                        searchStart = best.range.upperBound
                        continue
                    }
                }
                let decision = QwenToolCallParser.isBareWrapperOpener(
                    in: pending, keywordStart: best.range.lowerBound,
                    keywordEnd: best.range.upperBound,
                    previousCharacter: characterBefore(best.range.lowerBound), final: final)
                if decision == true {
                    return .marker(
                        tag: .bareWrapper, start: best.range.lowerBound,
                        end: best.range.upperBound)
                }
                if decision == nil {
                    return .hold(best.range.lowerBound)
                }
                searchStart = best.range.upperBound
                continue
            }
            return .marker(tag: best.tag, start: best.range.lowerBound, end: best.range.upperBound)
        }
        return nil
    }

    private mutating func emit(_ events: inout [Event], _ text: String) {
        guard !text.isEmpty else { return }
        switch state {
        case .thinking:
            reasoning += text
            events.append(.reasoning(text))
        case .preamble, .answering:
            var value = text
            if answerNeedsTrim {
                // `</think>` is conventionally followed by a blank line.
                // Newlines only: a leading space can be meaningful (code).
                while let first = value.first, first == "\n" || first == "\r" {
                    value.removeFirst()
                }
                if !value.isEmpty { answerNeedsTrim = false }
            }
            guard !value.isEmpty else { return }
            content += value
            events.append(.content(value))
        }
    }

    /// Length of the longest suffix of `text` that is a proper prefix of a tag,
    /// so the caller can hold it back until the tag is decidable.
    private static func heldBackSuffixLength(_ text: String) -> Int {
        guard !text.isEmpty else { return 0 }
        let characters = Array(text)
        let limit = min(characters.count, longestMarker - 1)
        guard limit > 0 else { return 0 }
        for length in stride(from: limit, through: 1, by: -1) {
            let suffix = String(characters[(characters.count - length)...])
            if markers.contains(where: { $0.count > length && $0.hasPrefix(suffix) }) {
                return length
            }
        }
        return 0
    }
}
