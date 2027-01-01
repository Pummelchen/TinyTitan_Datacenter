import CryptoKit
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

public enum Mistral5NanoChatRole: String, Sendable {
    case system
    case user
    case assistant
}

public struct Mistral5NanoChatMessage: Sendable {
    public let role: Mistral5NanoChatRole
    public let content: String
    /// Prior assistant `[THINK]...[/THINK]` reasoning to preserve in the prompt.
    public let reasoningContent: String?

    public init(
        role: Mistral5NanoChatRole, content: String,
        reasoningContent: String? = nil
    ) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

/// Mistral Tekken tokenizer (byte-level BPE with special tokens at IDs 0..<1000).
///
/// Backed by a flat contiguous UTF-8 byte slab (`vocabBytes` + `vocabOffsets`) and an open-addressed
/// FNV-1a rank table (`hashSlots`, `~6 MiB` total heap vs `~155 MiB` for `[Data: Int]`), keeping
/// Rank-0 `DefaultMallocZone` lean on 8 GB Apple Silicon nodes.
public final class Mistral5NanoTokenizer: @unchecked Sendable {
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
    public let tokenizerDigest: String

    private let pattern: NSRegularExpression
    private let innerVocabCount: Int
    private let vocabBytes: [UInt8]
    private let vocabOffsets: [UInt32] // count == innerVocabCount + 1
    private let hashSlots: [Int32] // power-of-two open-addressed rank table (-1 == empty)
    private let hashMask: Int
    private let specialTokens: [String]
    private let specialTokenIDs: [String: Int]

    private struct ChatTemplateSpecials {
        let beginSystem: Int
        let endSystem: Int
        let beginInst: Int
        let endInst: Int
        let beginSettings: Int
        let endSettings: Int
    }

    private let chatTemplateCacheLock = NSLock()
    private var cachedChatSpecials: ChatTemplateSpecials?
    private var settingsTokensCache: [String: [Int]] = [:]

    public convenience init(
        contentsOf url: URL,
        expectedVocabularySize: Int? = Mistral5NanoModelGeometry.vocabularySize
    ) throws {
        try self.init(data: Data(contentsOf: url), expectedVocabularySize: expectedVocabularySize)
    }

    public convenience init(reader: Mistral5NanoPackageReader) throws {
        let data = try reader.readMetadataFile(
            named: "tekken.json", maximumBytes: 64 * 1024 * 1024)
        try self.init(
            data: data,
            expectedVocabularySize: Mistral5NanoModelGeometry.vocabularySize)
    }

    public init(data: Data, expectedVocabularySize: Int? = nil) throws {
        if let expectedVocabularySize, expectedVocabularySize <= 0 {
            throw Mistral5NanoTokenizerError.invalidFile(
                "expected vocabulary size must be positive (\(expectedVocabularySize))")
        }
        var parsedPattern = ""
        var parsedVocabSize = 0
        var parsedSpecialCount = 0
        var parsedInnerVocab = 0
        var flatBytes: [UInt8] = []
        var offsets: [UInt32] = []
        var slots: [Int32] = []
        var mask = 0
        var specialsList: [String] = []
        var reverseMap: [String: Int] = [:]
        var bosVal = 0
        var eosVal = 0

        try autoreleasepool {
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
            if let expectedVocabularySize, file.config.defaultVocabSize != expectedVocabularySize {
                throw Mistral5NanoTokenizerError.invalidFile(
                    "tokenizer default_vocab_size (\(file.config.defaultVocabSize)) != model embedding vocabulary (\(expectedVocabularySize))")
            }

            // Stage decoded byte lengths/slices by rank inside this autoreleasepool, then flatten into 2 arrays.
            var stagedBytes = [[UInt8]?](repeating: nil, count: innerVocab)
            var totalBytes = 0
            for entry in file.vocab where entry.rank < innerVocab {
                guard entry.rank >= 0, stagedBytes[entry.rank] == nil else {
                    throw Mistral5NanoTokenizerError.invalidFile(
                        "duplicate or negative rank \(entry.rank)")
                }
                guard let decoded = Data(base64Encoded: entry.tokenBytes) else {
                    throw Mistral5NanoTokenizerError.invalidFile(
                        "invalid base64 at rank \(entry.rank)")
                }
                let arr = [UInt8](decoded)
                stagedBytes[entry.rank] = arr
                totalBytes += arr.count
            }

            flatBytes.reserveCapacity(totalBytes)
            offsets = [UInt32](repeating: 0, count: innerVocab + 1)

            var tableCap = 1
            while tableCap < innerVocab * 2 {
                tableCap <<= 1
            }
            mask = tableCap - 1
            slots = [Int32](repeating: -1, count: tableCap)

            for rank in 0..<innerVocab {
                guard let arr = stagedBytes[rank] else {
                    throw Mistral5NanoTokenizerError.invalidFile("missing rank \(rank)")
                }
                offsets[rank] = UInt32(flatBytes.count)
                flatBytes.append(contentsOf: arr)
                let endOff = UInt32(flatBytes.count)
                offsets[rank + 1] = endOff

                let h = Self.fnv1a(arr, start: 0, count: arr.count)
                var idx = Int(truncatingIfNeeded: h) & mask
                while true {
                    let existing = Int(slots[idx])
                    if existing < 0 {
                        slots[idx] = Int32(rank)
                        break
                    }
                    let exStart = Int(offsets[existing])
                    let exLen = Int(offsets[existing + 1]) - exStart
                    if exLen == arr.count && Self.equalSlice(flatBytes, exStart, arr, 0, exLen) {
                        throw Mistral5NanoTokenizerError.invalidFile(
                            "duplicate token bytes at rank \(rank)")
                    }
                    idx = (idx + 1) & mask
                }
            }

            var specials = [String?](repeating: nil, count: specialCount)
            var reverse: [String: Int] = [:]
            for entry in file.specialTokens ?? [] where entry.rank < specialCount {
                guard entry.rank >= 0, specials[entry.rank] == nil else {
                    throw Mistral5NanoTokenizerError.invalidFile(
                        "duplicate special rank \(entry.rank)")
                }
                specials[entry.rank] = entry.tokenStr
            }
            for rank in 0..<specialCount {
                let tokStr = specials[rank] ?? "<SPECIAL_\(rank)>"
                specials[rank] = tokStr
                reverse[tokStr] = rank
            }
            guard let bos = reverse["<s>"], let eos = reverse["</s>"] else {
                throw Mistral5NanoTokenizerError.invalidFile("missing <s> or </s>")
            }

            // Byte-level BPE completeness invariant (`NB-69`): verify all 256 single-byte UTF-8 values
            // `0x00...0xFF` exist in the active inner vocabulary so `encodeChunk` can never silently drop
            // an unmergeable byte!
            for rawByte in 0..<256 {
                let single = [UInt8(rawByte)]
                let h = Self.fnv1a(single, start: 0, count: 1)
                var idx = Int(truncatingIfNeeded: h) & mask
                var found = false
                while true {
                    let existing = Int(slots[idx])
                    if existing < 0 { break }
                    let exStart = Int(offsets[existing])
                    let exLen = Int(offsets[existing + 1]) - exStart
                    if exLen == 1 && flatBytes[exStart] == UInt8(rawByte) {
                        found = true
                        break
                    }
                    idx = (idx + 1) & mask
                }
                guard found else {
                    throw Mistral5NanoTokenizerError.invalidFile(
                        String(format: "incomplete byte-level vocabulary: missing single-byte token 0x%02x", rawByte))
                }
            }

            parsedPattern = file.config.pattern
            parsedVocabSize = file.config.defaultVocabSize
            parsedSpecialCount = specialCount
            parsedInnerVocab = innerVocab
            specialsList = specials.compactMap { $0 }
            reverseMap = reverse
            bosVal = bos
            eosVal = eos
        }

        let regex: NSRegularExpression
        do {
            regex = try NSRegularExpression(pattern: parsedPattern, options: [])
        } catch {
            throw Mistral5NanoTokenizerError.invalidFile("invalid tokenizer regex: \(error)")
        }
        self.pattern = regex
        self.innerVocabCount = parsedInnerVocab
        self.vocabBytes = flatBytes
        self.vocabOffsets = offsets
        self.hashSlots = slots
        self.hashMask = mask
        self.specialTokens = specialsList
        self.specialTokenIDs = reverseMap
        self.specialTokenCount = parsedSpecialCount
        self.vocabularySize = parsedVocabSize
        self.bosID = bosVal
        self.eosID = eosVal
        self.tokenizerDigest = SHA256.hash(data: data)
            .map { String(format: "%02x", $0) }.joined()
    }

    public func specialTokenID(_ token: String) -> Int? {
        specialTokenIDs[token]
    }

    /// GPT-2/Tekken byte-level alphabet used by XGrammar's `.byteLevel`
    /// tokenizer encoding: printable bytes map to themselves; the remaining
    /// byte values map to consecutive Unicode scalars starting at U+0100.
    private static let byteLevelTable: [String] = {
        var direct = Set<Int>()
        for value in 33...126 { direct.insert(value) }
        for value in 161...172 { direct.insert(value) }
        for value in 174...255 { direct.insert(value) }
        var table = [String](repeating: "?", count: 256)
        var extra = 256
        for byte in 0..<256 {
            let scalarValue = direct.contains(byte) ? byte : extra
            if !direct.contains(byte) { extra += 1 }
            if let scalar = UnicodeScalar(scalarValue) {
                table[byte] = String(scalar)
            }
        }
        return table
    }()

    /// Model-vocabulary strings for XGrammar constrained decoding. Tekken stores
    /// raw token bytes; XGrammar expects the byte-level encoded representation.
    /// Special tokens keep their literal markers and unused/padded IDs receive a
    /// unique placeholder no grammar accepts.
    public func grammarVocabulary(size: Int) -> [String] {
        guard size > 0 else { return [] }
        var result = [String](repeating: "", count: size)
        for id in 0..<size {
            if id < specialTokenCount {
                result[id] = id < specialTokens.count
                    ? specialTokens[id] : "<SPECIAL_\(id)>"
            } else if id < vocabularySize {
                let rank = id - specialTokenCount
                if rank >= 0, rank < innerVocabCount {
                    let start = Int(vocabOffsets[rank])
                    let end = Int(vocabOffsets[rank + 1])
                    var encoded = ""
                    if end > start {
                        for index in start..<end {
                            encoded += Self.byteLevelTable[Int(vocabBytes[index])]
                        }
                    }
                    result[id] = encoded
                } else {
                    result[id] = "<|unused_\(id)|>"
                }
            } else {
                result[id] = "<|unused_\(id)|>"
            }
        }
        return result
    }

    /// Marks where a chat message carries an image/PDF/video attachment.
    public static let contentPlaceholder = "\u{FFFC}"

    private func chatTemplateSpecials() throws -> ChatTemplateSpecials {
        chatTemplateCacheLock.lock()
        defer { chatTemplateCacheLock.unlock() }
        if let cached = cachedChatSpecials { return cached }
        let resolved = ChatTemplateSpecials(
            beginSystem: try requiredSpecial("[SYSTEM_PROMPT]"),
            endSystem: try requiredSpecial("[/SYSTEM_PROMPT]"),
            beginInst: try requiredSpecial("[INST]"),
            endInst: try requiredSpecial("[/INST]"),
            beginSettings: try requiredSpecial("[MODEL_SETTINGS]"),
            endSettings: try requiredSpecial("[/MODEL_SETTINGS]"))
        cachedChatSpecials = resolved
        return resolved
    }

    private func cachedSettingsTokens(
        reasoningEffort: String,
        segmentEncoder: ((String) -> [Int])?
    ) -> [Int] {
        chatTemplateCacheLock.lock()
        if let cached = settingsTokensCache[reasoningEffort] {
            chatTemplateCacheLock.unlock()
            return cached
        }
        chatTemplateCacheLock.unlock()
        let settings = "{\"reasoning_effort\": \"\(reasoningEffort)\"}"
        let ids = segmentEncoder?(settings) ?? encode(settings)
        chatTemplateCacheLock.lock()
        settingsTokensCache[reasoningEffort] = ids
        chatTemplateCacheLock.unlock()
        return ids
    }

    public func encodeChat(
        systemPrompt: String? = nil,
        messages: [Mistral5NanoChatMessage],
        reasoningEffort: String = Mistral5NanoSamplingPolicy.defaultReasoningEffort,
        placeholderExpansions: [[Int]]? = nil,
        segmentEncoder: ((String) -> [Int])? = nil
    ) throws -> [Int] {
        try encodeChatWithBoundaries(
            systemPrompt: systemPrompt, messages: messages,
            reasoningEffort: reasoningEffort,
            placeholderExpansions: placeholderExpansions,
            segmentEncoder: segmentEncoder).ids
    }

    /// Encodes a chat turn sequence and reports the exact token boundary after the
    /// leading system/tool preamble (`leadingSystemEnd`) so the KV cache can pin a
    /// snapshot exactly at the end of the invisible system+tools prompt.
    public func encodeChatWithBoundaries(
        systemPrompt: String? = nil,
        messages: [Mistral5NanoChatMessage],
        reasoningEffort: String = Mistral5NanoSamplingPolicy.defaultReasoningEffort,
        placeholderExpansions: [[Int]]? = nil,
        segmentEncoder: ((String) -> [Int])? = nil
    ) throws -> (ids: [Int], leadingSystemEnd: Int?) {
        guard ["low", "high", "max"].contains(reasoningEffort) else {
            throw Mistral5NanoTokenizerError.invalidFile(
                "unsupported reasoning effort \(reasoningEffort)")
        }
        let specials = try chatTemplateSpecials()
        var result = [bosID]
        var placeholderCursor = 0
        func encodeText(_ text: String) -> [Int] {
            if let segmentEncoder { return segmentEncoder(text) }
            return encode(text)
        }
        func encodeContent(_ text: String) -> [Int] {
            guard text.contains(Self.contentPlaceholder) else { return encodeText(text) }
            let parts = text.components(separatedBy: Self.contentPlaceholder)
            var output: [Int] = []
            for (index, part) in parts.enumerated() {
                if !part.isEmpty { output += encodeText(part) }
                if index < parts.count - 1 {
                    if let expansions = placeholderExpansions,
                        placeholderCursor < expansions.count
                    {
                        output += expansions[placeholderCursor]
                    } else {
                        output.append(Mistral5NanoVisionEncoder.imageTokenID)
                    }
                    placeholderCursor += 1
                }
            }
            return output
        }
        var leadingSystemEnd: Int?
        var seenNonSystem = false
        if let systemPrompt {
            result += [specials.beginSystem]
            result += encodeContent(systemPrompt)
            result += [specials.endSystem]
            leadingSystemEnd = result.count
        }
        var settingsEmitted = false
        for message in messages {
            switch message.role {
            case .system:
                result += [specials.beginSystem]
                result += encodeContent(message.content)
                result += [specials.endSystem]
                if !seenNonSystem {
                    leadingSystemEnd = result.count
                }
            case .user:
                seenNonSystem = true
                if !settingsEmitted {
                    let settingsIDs = cachedSettingsTokens(
                        reasoningEffort: reasoningEffort, segmentEncoder: segmentEncoder)
                    result += [specials.beginSettings]
                    result += settingsIDs
                    result += [specials.endSettings]
                    settingsEmitted = true
                }
                result += [specials.beginInst]
                result += encodeContent(message.content)
                result += [specials.endInst]
            case .assistant:
                seenNonSystem = true
                if let reasoning = message.reasoningContent,
                    !reasoning.isEmpty
                {
                    result.append(try requiredSpecial("[THINK]"))
                    result += encodeContent(reasoning)
                    result.append(try requiredSpecial("[/THINK]"))
                }
                var content = message.content
                while content.last == " " { content.removeLast() }
                result += encodeContent(content)
                result += [eosID]
            }
        }
        if let placeholderExpansions, placeholderCursor != placeholderExpansions.count {
            throw Mistral5NanoTokenizerError.invalidFile(
                "chat message has \(placeholderCursor) placeholders, expected \(placeholderExpansions.count)")
        }
        return (ids: result, leadingSystemEnd: leadingSystemEnd)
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
        var pending: [UInt8] = []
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
                guard rank >= 0, rank < innerVocabCount else {
                    throw Mistral5NanoTokenizerError.invalidToken(token)
                }
                let start = Int(vocabOffsets[rank])
                let end = Int(vocabOffsets[rank + 1])
                if end > start {
                    pending.append(contentsOf: vocabBytes[start..<end])
                }
            } else {
                throw Mistral5NanoTokenizerError.invalidToken(token)
            }
        }
        flush()
        return output
    }

    public func encodeChunk(_ chunk: String) -> [Int] {
        let utf8 = Array(chunk.utf8)
        if utf8.isEmpty { return [] }
        if utf8.count == 1 {
            guard let r = lookupRank(bytes: utf8, start: 0, count: 1) else {
                preconditionFailure("Tekken byte-level vocabulary invariant violated for single byte")
            }
            return [r + specialTokenCount]
        }

        // Represent contiguous UTF-8 byte spans `(start, len)` into `utf8` with zero heap `Data` allocations!
        var spans = [(start: Int, count: Int)]()
        spans.reserveCapacity(utf8.count)
        for i in 0..<utf8.count {
            spans.append((i, 1))
        }

        while spans.count > 1 {
            var bestIndex = -1
            var bestRank = Int.max
            for index in 0..<(spans.count - 1) {
                let mergedStart = spans[index].start
                let mergedCount = spans[index].count + spans[index + 1].count
                if let rank = lookupRank(bytes: utf8, start: mergedStart, count: mergedCount),
                    rank < bestRank
                {
                    bestRank = rank
                    bestIndex = index
                }
            }
            guard bestIndex >= 0 else { break }
            spans[bestIndex].count += spans[bestIndex + 1].count
            spans.remove(at: bestIndex + 1)
        }

        var ids: [Int] = []
        ids.reserveCapacity(spans.count)
        for span in spans {
            if let rank = lookupRank(bytes: utf8, start: span.start, count: span.count) {
                ids.append(rank + specialTokenCount)
            } else {
                for offset in 0..<span.count {
                    guard let byteRank = lookupRank(bytes: utf8, start: span.start + offset, count: 1) else {
                        preconditionFailure("Tekken byte-level vocabulary invariant violated during fallback")
                    }
                    ids.append(byteRank + specialTokenCount)
                }
            }
        }
        return ids
    }

    private func lookupRank(bytes: [UInt8], start: Int, count: Int) -> Int? {
        let h = Self.fnv1a(bytes, start: start, count: count)
        var idx = Int(truncatingIfNeeded: h) & hashMask
        while true {
            let candidate = Int(hashSlots[idx])
            if candidate < 0 {
                return nil
            }
            let cStart = Int(vocabOffsets[candidate])
            let cLen = Int(vocabOffsets[candidate + 1]) - cStart
            if cLen == count && Self.equalSlice(vocabBytes, cStart, bytes, start, count) {
                return candidate
            }
            idx = (idx + 1) & hashMask
        }
    }

    private static func fnv1a(_ bytes: [UInt8], start: Int, count: Int) -> UInt64 {
        var hash: UInt64 = 14_695_981_039_346_656_037
        let end = start + count
        var i = start
        while i < end {
            hash ^= UInt64(bytes[i])
            hash &*= 1_099_511_628_211
            i += 1
        }
        return hash
    }

    private static func equalSlice(
        _ a: [UInt8], _ aStart: Int,
        _ b: [UInt8], _ bStart: Int,
        _ count: Int
    ) -> Bool {
        var i = 0
        while i < count {
            if a[aStart + i] != b[bStart + i] {
                return false
            }
            i += 1
        }
        return true
    }

    private func requiredSpecial(_ token: String) throws -> Int {
        guard let id = specialTokenIDs[token] else {
            throw Mistral5NanoTokenizerError.invalidFile(
                "missing special token \(token)")
        }
        return id
    }
}
