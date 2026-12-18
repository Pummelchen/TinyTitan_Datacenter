import Foundation
import Package

public enum Mistral5NanoTokenizerError: Error, CustomStringConvertible, Sendable {
    case invalidFile(String)
    case invalidToken(Int)

    public var description: String {
        switch self {
        case .invalidFile(let message):
            return "invalid Tekken tokenizer file: \(message)"
        case .invalidToken(let token):
            return "invalid Mistral token id \(token)"
        }
    }
}

/// Mistral Tekken tokenizer (byte-level BPE with special tokens at IDs 0..<1000).
public final class Mistral5NanoTokenizer {
    private struct File: Decodable {
        struct Config: Decodable {
            let pattern: String
            let numVocabTokens: Int
            let defaultVocabSize: Int
            let defaultNumSpecialTokens: Int

            private enum CodingKeys: String, CodingKey {
                case pattern
                case numVocabTokens = "num_vocab_tokens"
                case defaultVocabSize = "default_vocab_size"
                case defaultNumSpecialTokens = "default_num_special_tokens"
            }
        }

        struct VocabEntry: Decodable {
            let rank: Int
            let tokenBytes: String

            private enum CodingKeys: String, CodingKey {
                case rank
                case tokenBytes = "token_bytes"
            }
        }

        struct SpecialEntry: Decodable {
            let rank: Int
            let tokenStr: String

            private enum CodingKeys: String, CodingKey {
                case rank
                case tokenStr = "token_str"
            }
        }

        let config: Config
        let vocab: [VocabEntry]
        let specialTokens: [SpecialEntry]?

        private enum CodingKeys: String, CodingKey {
            case config
            case vocab
            case specialTokens = "special_tokens"
        }
    }

    public let vocabularySize: Int
    public let specialTokenCount: Int
    public let bosID: Int
    public let eosID: Int

    private let pattern: NSRegularExpression
    private let mergeRanks: [Data: Int]
    private let tokenBytes: [Data]
    private let specialTokens: [String]
    private let specialTokenIDs: [String: Int]

    public convenience init(contentsOf url: URL) throws {
        try self.init(data: Data(contentsOf: url))
    }

    public convenience init(reader: Mistral5NanoPackageReader) throws {
        let data = try reader.readMetadataFile(
            named: "tekken.json", maximumBytes: 64 * 1024 * 1024)
        try self.init(data: data)
    }

    public init(data: Data) throws {
        let file: File
        do {
            file = try JSONDecoder().decode(File.self, from: data)
        } catch {
            throw Mistral5NanoTokenizerError.invalidFile("JSON decode failed: \(error)")
        }
        let specialCount = file.config.defaultNumSpecialTokens
        let innerVocab = file.config.defaultVocabSize - specialCount
        guard specialCount > 0,
            innerVocab > 0,
            file.vocab.count >= innerVocab,
            file.config.numVocabTokens >= innerVocab
        else {
            throw Mistral5NanoTokenizerError.invalidFile("inconsistent vocabulary geometry")
        }
        var ranks: [Data: Int] = [:]
        ranks.reserveCapacity(innerVocab)
        var bytes = [Data](repeating: Data(), count: innerVocab)
        for entry in file.vocab where entry.rank < innerVocab {
            guard let decoded = Data(base64Encoded: entry.tokenBytes) else {
                throw Mistral5NanoTokenizerError.invalidFile(
                    "invalid base64 at rank \(entry.rank)")
            }
            guard ranks[decoded] == nil else {
                throw Mistral5NanoTokenizerError.invalidFile(
                    "duplicate token bytes at rank \(entry.rank)")
            }
            ranks[decoded] = entry.rank
            bytes[entry.rank] = decoded
        }
        for rank in 0..<innerVocab where ranks[bytes[rank]] == nil {
            throw Mistral5NanoTokenizerError.invalidFile("missing rank \(rank)")
        }

        var specials = [String?](repeating: nil, count: specialCount)
        var reverse: [String: Int] = [:]
        for entry in file.specialTokens ?? [] where entry.rank < specialCount {
            guard specials[entry.rank] == nil else {
                throw Mistral5NanoTokenizerError.invalidFile(
                    "duplicate special rank \(entry.rank)")
            }
            specials[entry.rank] = entry.tokenStr
        }
        for rank in 0..<specialCount {
            if specials[rank] == nil { specials[rank] = "<SPECIAL_\(rank)>" }
            reverse[specials[rank]!] = rank
        }
        guard let bos = reverse["<s>"], let eos = reverse["</s>"] else {
            throw Mistral5NanoTokenizerError.invalidFile("missing <s> or </s>")
        }
        let regex: NSRegularExpression
        do {
            regex = try NSRegularExpression(pattern: file.config.pattern, options: [])
        } catch {
            throw Mistral5NanoTokenizerError.invalidFile("invalid tokenizer regex: \(error)")
        }
        self.pattern = regex
        self.mergeRanks = ranks
        self.tokenBytes = bytes
        self.specialTokens = specials.map { $0! }
        self.specialTokenIDs = reverse
        self.specialTokenCount = specialCount
        self.vocabularySize = file.config.defaultVocabSize
        self.bosID = bos
        self.eosID = eos
    }

    public func specialTokenID(_ token: String) -> Int? {
        specialTokenIDs[token]
    }

    public func encode(
        _ text: String, bos: Bool = false, eos: Bool = false
    ) -> [Int] {
        var result: [Int] = []
        if bos { result.append(bosID) }
        let whole = text.startIndex..<text.endIndex
        var cursor = text.startIndex
        let nsRange = NSRange(whole, in: text)
        pattern.enumerateMatches(in: text, options: [], range: nsRange) { match, _, _ in
            guard let matchRange = match.flatMap({ Range($0.range, in: text) }) else {
                return
            }
            if cursor < matchRange.lowerBound {
                result.append(contentsOf: self.encodeChunk(
                    String(text[cursor..<matchRange.lowerBound])))
            }
            result.append(contentsOf: self.encodeChunk(String(text[matchRange])))
            cursor = matchRange.upperBound
        }
        if cursor < text.endIndex {
            result.append(contentsOf: encodeChunk(String(text[cursor..<text.endIndex])))
        }
        if eos { result.append(eosID) }
        return result
    }

    public func decode(
        ids: [Int], keepSpecialTokens: Bool = false
    ) throws -> String {
        var output = ""
        var pending = Data()
        func flush() {
            if !pending.isEmpty {
                output += String(decoding: pending, as: UTF8.self)
                pending.removeAll(keepingCapacity: true)
            }
        }
        for token in ids {
            if token >= 0, token < specialTokenCount {
                flush()
                if keepSpecialTokens {
                    output += specialTokens[token]
                }
            } else if token >= specialTokenCount, token < vocabularySize {
                let rank = token - specialTokenCount
                guard rank >= 0, rank < tokenBytes.count else {
                    throw Mistral5NanoTokenizerError.invalidToken(token)
                }
                pending.append(tokenBytes[rank])
            } else {
                throw Mistral5NanoTokenizerError.invalidToken(token)
            }
        }
        flush()
        return output
    }

    public func encodeChunk(_ chunk: String) -> [Int] {
        var pieces = chunk.utf8.map { Data([$0]) }
        if pieces.count > 1 {
            while pieces.count > 1 {
                var bestIndex = -1
                var bestRank = Int.max
                var bestBytes = Data()
                for index in 0..<(pieces.count - 1) {
                    var merged = pieces[index]
                    merged.append(pieces[index + 1])
                    if let rank = mergeRanks[merged], rank < bestRank {
                        bestRank = rank
                        bestIndex = index
                        bestBytes = merged
                    }
                }
                guard bestIndex >= 0 else { break }
                pieces[bestIndex] = bestBytes
                pieces.remove(at: bestIndex + 1)
            }
        }
        return pieces.compactMap { piece in
            mergeRanks[piece].map { $0 + specialTokenCount }
        }
    }
}
