import Foundation

/// Truncates generated text at the first stop sequence.
///
/// Streaming-safe: text that could still turn out to be the start of a stop
/// sequence is held back until the next feed, so a client never receives the
/// stop sequence itself. Sequences are matched on the generated text, exactly
/// like the Anthropic adapter does for `stop_sequences`.
public struct StopSequenceFilter: Sendable {
    private let sequences: [String]
    private var buffer = ""
    public private(set) var stopped = false

    public init(_ sequences: [String]) {
        self.sequences = sequences.filter { !$0.isEmpty }
    }

    public var isEmpty: Bool { sequences.isEmpty }

    /// Feed generated text; returns the part that is safe to emit.
    public mutating func feed(_ text: String) -> String {
        guard !stopped, !sequences.isEmpty else { return stopped ? "" : text }
        buffer += text
        if let hit = firstMatch(in: buffer) {
            let prefix = String(buffer[..<hit])
            buffer = ""
            stopped = true
            return prefix
        }
        let hold = Self.heldBackSuffixLength(buffer, sequences: sequences)
        guard hold > 0 else {
            let all = buffer
            buffer = ""
            return all
        }
        let cut = buffer.index(buffer.endIndex, offsetBy: -hold)
        let emit = String(buffer[..<cut])
        buffer = String(buffer[cut...])
        return emit
    }

    /// Anything still held back when generation ends.
    public mutating func finish() -> String {
        defer { buffer = "" }
        guard !stopped else { return "" }
        return buffer
    }

    private func firstMatch(in text: String) -> String.Index? {
        var best: String.Index?
        for sequence in sequences {
            guard let range = text.range(of: sequence) else { continue }
            if let current = best, current <= range.lowerBound { continue }
            best = range.lowerBound
        }
        return best
    }

    /// Longest suffix of `text` that is a proper prefix of some sequence.
    private static func heldBackSuffixLength(
        _ text: String, sequences: [String]
    ) -> Int {
        let characters = Array(text)
        let longest = sequences.map(\.count).max() ?? 0
        guard longest > 1, !characters.isEmpty else { return 0 }
        let limit = min(characters.count, longest - 1)
        for length in stride(from: limit, through: 1, by: -1) {
            let suffix = String(characters[(characters.count - length)...])
            if sequences.contains(where: { $0.count > length && $0.hasPrefix(suffix) }) {
                return length
            }
        }
        return 0
    }
}
