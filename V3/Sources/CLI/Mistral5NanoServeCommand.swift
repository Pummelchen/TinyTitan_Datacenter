import Core
import CryptoKit
import Darwin
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import Synchronization
import TB4Net
import Transport

internal struct MistralServeChatMessage: Codable, Equatable {
    let role: String
    let content: String
    /// Prior assistant `[THINK]...[/THINK]` reasoning retained across turns.
    let reasoningContent: String?

    init(role: String, content: String, reasoningContent: String? = nil) {
        self.role = role
        self.content = content
        self.reasoningContent = reasoningContent
    }
}

internal struct MistralServeChatPayload: Codable, Equatable {
    let reasoningEffort: String
    let messages: [MistralServeChatMessage]
    /// Forced assistant prefix for required/specific tool choice, appended after
    /// the rendered chat turn by `tokenizePrompt`.
    let assistantPrefill: String?
}

private enum MistralServeError: Error, CustomStringConvertible {
    case unsupported(String)
    var description: String {
        switch self {
        case .unsupported(let message): return message
        }
    }
}

private struct MistralCachedResponse: Codable {
    let tokens: [Int]
    let stopped: Bool
    let cacheReadTokens: Int
    let cacheWriteTokens: Int
}

/// Coalesces concurrent identical exact-response cache misses: one request computes while
/// duplicates wait and then replay the stored response instead of occupying extra slots.
internal final class MistralResponseCacheFlight: @unchecked Sendable {
    static let shared = MistralResponseCacheFlight()
    private let condition = NSCondition()
    private var inFlight = Set<String>()

    func claim(_ key: String) -> Bool {
        condition.lock()
        defer { condition.unlock() }
        if inFlight.contains(key) {
            while inFlight.contains(key) {
                condition.wait()
            }
            // The owner finished; caller must re-check the cache before computing again.
            return false
        }
        inFlight.insert(key)
        return true
    }

    func finish(_ key: String) {
        condition.lock()
        inFlight.remove(key)
        condition.broadcast()
        condition.unlock()
    }
}

/// Process-local bounded RAM caches for hot prompt/tokenization artifacts. These sit ahead of
/// SQLite so repeated chat segments, rendered chat wires and exact prompt tokenizations avoid
/// SSD lookups, plist/base64/decode work and cache-metrics churn on the TTFT path.
internal final class MistralPromptRAMCache: @unchecked Sendable {
    struct PromptResult: Equatable {
        let tokens: [Int]
        let milestones: [Int]
    }

    private struct StringEntry {
        let value: String
        let byteCount: Int
        let expiresAt: Date
    }

    private struct TokenEntry {
        let tokens: [Int]
        let expiresAt: Date
    }

    private struct PromptEntry {
        let result: PromptResult
        let expiresAt: Date
    }

    private struct GrammarEntry {
        let constraint: PreparedTokenConstraint
        let byteCount: Int
        let expiresAt: Date
    }

    static let shared = MistralPromptRAMCache()
    static let defaultTTLSeconds: TimeInterval = 7 * 24 * 3600
    static let defaultMaxStringBytes = 32 * 1024 * 1024
    static let defaultMaxGrammarEntries = 64
    static let defaultMaxGrammarBytes = 8 * 1024 * 1024
    static let estimatedHandleBytes = 4_096

    private let lock = NSLock()
    private var strings: [String: StringEntry] = [:]
    private var stringOrder: [String] = []
    private var stringByteCount = 0
    private var tokenArrays: [String: TokenEntry] = [:]
    private var tokenOrder: [String] = []
    private var tokenCount = 0
    private var promptResults: [String: PromptEntry] = [:]
    private var promptOrder: [String] = []
    private var promptTokenCount = 0
    private var compiledGrammars: [String: GrammarEntry] = [:]
    private var grammarOrder: [String] = []
    private var grammarByteCount = 0
    private let maxEntries: Int
    private let maxStringBytes: Int
    private let maxTokenBudget: Int
    private let maxGrammarEntries: Int
    private let maxGrammarBytes: Int

    init(
        maxEntries: Int = 512,
        maxStringBytes: Int = MistralPromptRAMCache.defaultMaxStringBytes,
        maxTokenBudget: Int = 2_000_000,
        maxGrammarEntries: Int = MistralPromptRAMCache.defaultMaxGrammarEntries,
        maxGrammarBytes: Int = MistralPromptRAMCache.defaultMaxGrammarBytes
    ) {
        self.maxEntries = max(1, maxEntries)
        self.maxStringBytes = max(1, maxStringBytes)
        self.maxTokenBudget = max(1, maxTokenBudget)
        self.maxGrammarEntries = max(1, maxGrammarEntries)
        self.maxGrammarBytes = max(1, maxGrammarBytes)
    }

    var currentGrammarByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return grammarByteCount
    }

    var currentGrammarEntryCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return compiledGrammars.count
    }

    var currentStringByteCount: Int {
        lock.lock()
        defer { lock.unlock() }
        return stringByteCount
    }

    private func touchOrder(_ key: String, in order: inout [String]) {
        if let index = order.firstIndex(of: key) {
            order.remove(at: index)
        }
        order.append(key)
    }

    private func removeOrder(_ key: String, from order: inout [String]) {
        if let index = order.firstIndex(of: key) {
            order.remove(at: index)
        }
    }

    func string(forKey key: String, now: Date = Date()) -> String? {
        lock.lock()
        defer { lock.unlock() }
        guard let entry = strings[key] else { return nil }
        if entry.expiresAt <= now {
            strings.removeValue(forKey: key)
            stringByteCount = max(0, stringByteCount - entry.byteCount)
            removeOrder(key, from: &stringOrder)
            return nil
        }
        touchOrder(key, in: &stringOrder)
        return entry.value
    }

    func setString(
        _ value: String, forKey key: String,
        ttlSeconds: TimeInterval = MistralPromptRAMCache.defaultTTLSeconds,
        now: Date = Date()
    ) {
        let bytes = value.utf8.count
        lock.lock()
        defer { lock.unlock() }
        if let old = strings.removeValue(forKey: key) {
            stringByteCount = max(0, stringByteCount - old.byteCount)
            removeOrder(key, from: &stringOrder)
        }
        guard bytes <= maxStringBytes, ttlSeconds > 0 else { return }
        let expiresAt = now.addingTimeInterval(ttlSeconds)
        strings[key] = StringEntry(value: value, byteCount: bytes, expiresAt: expiresAt)
        stringByteCount += bytes
        stringOrder.append(key)
        while (stringByteCount > maxStringBytes || stringOrder.count > maxEntries),
            !stringOrder.isEmpty
        {
            let evicted = stringOrder.removeFirst()
            if let removed = strings.removeValue(forKey: evicted) {
                stringByteCount = max(0, stringByteCount - removed.byteCount)
            }
        }
    }

    func removeString(forKey key: String) {
        lock.lock()
        defer { lock.unlock() }
        if let removed = strings.removeValue(forKey: key) {
            stringByteCount = max(0, stringByteCount - removed.byteCount)
        }
        removeOrder(key, from: &stringOrder)
    }

    func tokens(forKey key: String, now: Date = Date()) -> [Int]? {
        lock.lock()
        defer { lock.unlock() }
        guard let entry = tokenArrays[key] else { return nil }
        if entry.expiresAt <= now {
            tokenArrays.removeValue(forKey: key)
            tokenCount = max(0, tokenCount - entry.tokens.count)
            removeOrder(key, from: &tokenOrder)
            return nil
        }
        touchOrder(key, in: &tokenOrder)
        return entry.tokens
    }

    func setTokens(
        _ tokens: [Int], forKey key: String,
        ttlSeconds: TimeInterval = MistralPromptRAMCache.defaultTTLSeconds,
        now: Date = Date()
    ) {
        lock.lock()
        defer { lock.unlock() }
        if let old = tokenArrays.removeValue(forKey: key) {
            tokenCount = max(0, tokenCount - old.tokens.count)
            removeOrder(key, from: &tokenOrder)
        }
        guard tokens.count <= maxTokenBudget, ttlSeconds > 0 else { return }
        tokenArrays[key] = TokenEntry(
            tokens: tokens, expiresAt: now.addingTimeInterval(ttlSeconds))
        tokenCount += tokens.count
        tokenOrder.append(key)
        while (tokenCount > maxTokenBudget || tokenOrder.count > maxEntries), !tokenOrder.isEmpty {
            let evicted = tokenOrder.removeFirst()
            if let removed = tokenArrays.removeValue(forKey: evicted) {
                tokenCount = max(0, tokenCount - removed.tokens.count)
            }
        }
    }

    func removeTokens(forKey key: String) {
        lock.lock()
        defer { lock.unlock() }
        if let removed = tokenArrays.removeValue(forKey: key) {
            tokenCount = max(0, tokenCount - removed.tokens.count)
        }
        removeOrder(key, from: &tokenOrder)
    }

    func prompt(forKey key: String, now: Date = Date()) -> PromptResult? {
        lock.lock()
        defer { lock.unlock() }
        guard let entry = promptResults[key] else { return nil }
        if entry.expiresAt <= now {
            promptResults.removeValue(forKey: key)
            promptTokenCount = max(0, promptTokenCount - entry.result.tokens.count)
            removeOrder(key, from: &promptOrder)
            return nil
        }
        touchOrder(key, in: &promptOrder)
        return entry.result
    }

    func setPrompt(
        _ result: PromptResult, forKey key: String,
        ttlSeconds: TimeInterval = MistralPromptRAMCache.defaultTTLSeconds,
        now: Date = Date()
    ) {
        lock.lock()
        defer { lock.unlock() }
        if let old = promptResults.removeValue(forKey: key) {
            promptTokenCount = max(0, promptTokenCount - old.result.tokens.count)
            removeOrder(key, from: &promptOrder)
        }
        guard result.tokens.count <= maxTokenBudget, ttlSeconds > 0 else { return }
        promptResults[key] = PromptEntry(
            result: result, expiresAt: now.addingTimeInterval(ttlSeconds))
        promptTokenCount += result.tokens.count
        promptOrder.append(key)
        while (promptTokenCount > maxTokenBudget || promptOrder.count > maxEntries),
            !promptOrder.isEmpty
        {
            let evicted = promptOrder.removeFirst()
            if let removed = promptResults.removeValue(forKey: evicted) {
                promptTokenCount = max(0, promptTokenCount - removed.result.tokens.count)
            }
        }
    }

    func removePrompt(forKey key: String) {
        lock.lock()
        defer { lock.unlock() }
        if let removed = promptResults.removeValue(forKey: key) {
            promptTokenCount = max(0, promptTokenCount - removed.result.tokens.count)
        }
        removeOrder(key, from: &promptOrder)
    }

    func compiledGrammar(forKey key: String, now: Date = Date()) -> PreparedTokenConstraint? {
        lock.lock()
        defer { lock.unlock() }
        guard let entry = compiledGrammars[key] else { return nil }
        if entry.expiresAt <= now {
            compiledGrammars.removeValue(forKey: key)
            grammarByteCount = max(0, grammarByteCount - entry.byteCount)
            removeOrder(key, from: &grammarOrder)
            return nil
        }
        touchOrder(key, in: &grammarOrder)
        return entry.constraint
    }

    func setCompiledGrammar(
        _ constraint: PreparedTokenConstraint,
        estimatedBytes: Int = MistralPromptRAMCache.estimatedHandleBytes,
        forKey key: String,
        ttlSeconds: TimeInterval = 30 * 24 * 3600,
        now: Date = Date()
    ) {
        // `Grammar.Compiled` is an opaque live C++ handle (not a copied JSON Data buffer);
        // cap per-entry accounting at the in-memory Swift/handle wrapper cost unless an explicit
        // small test byte size is passed, so real 262K-vocab compiled grammars (whose serialized
        // SQLite wire JSON is ~20 MiB) fit cleanly inside the 64-entry / <=8 MiB Rank-0 RAM cache!
        let bytes = max(256, min(estimatedBytes, 64 * 1024))
        lock.lock()
        defer { lock.unlock() }
        if let old = compiledGrammars.removeValue(forKey: key) {
            grammarByteCount = max(0, grammarByteCount - old.byteCount)
            removeOrder(key, from: &grammarOrder)
        }
        guard bytes <= maxGrammarBytes, ttlSeconds > 0 else { return }
        compiledGrammars[key] = GrammarEntry(
            constraint: constraint,
            byteCount: bytes,
            expiresAt: now.addingTimeInterval(ttlSeconds))
        grammarByteCount += bytes
        grammarOrder.append(key)
        while (grammarByteCount > maxGrammarBytes || grammarOrder.count > maxGrammarEntries),
            !grammarOrder.isEmpty
        {
            let evicted = grammarOrder.removeFirst()
            if let removed = compiledGrammars.removeValue(forKey: evicted) {
                grammarByteCount = max(0, grammarByteCount - removed.byteCount)
            }
        }
    }

    func removeAll() {
        lock.lock()
        defer { lock.unlock() }
        strings.removeAll()
        stringOrder.removeAll()
        stringByteCount = 0
        tokenArrays.removeAll()
        tokenOrder.removeAll()
        tokenCount = 0
        promptResults.removeAll()
        promptOrder.removeAll()
        promptTokenCount = 0
        compiledGrammars.removeAll()
        grammarOrder.removeAll()
        grammarByteCount = 0
    }
}

private enum MistralServeSamplingTLS {
    private static let key = "MistralServeSampling"
    static func set(_ value: SamplingConfiguration) {
        Thread.current.threadDictionary[key] = value
    }
    static func current() -> SamplingConfiguration {
        (Thread.current.threadDictionary[key] as? SamplingConfiguration)
            ?? SamplingConfiguration.greedy
    }
}

private enum MistralServePromptCacheTLS {
    private static let key = "MistralServePromptCache"
    static func set(_ value: Bool?) {
        if let value {
            Thread.current.threadDictionary[key] = value
        } else {
            Thread.current.threadDictionary.removeObject(forKey: key)
        }
    }
    static func current() -> Bool {
        (Thread.current.threadDictionary[key] as? Bool) ?? true
    }
}

internal enum PromptCacheInMemoryTLS {
    private static let key = "TTDD_PromptCacheInMemory"
    static func set(_ value: Bool) {
        if value {
            Thread.current.threadDictionary[key] = true
        } else {
            Thread.current.threadDictionary.removeObject(forKey: key)
        }
    }
    static func current() -> Bool {
        (Thread.current.threadDictionary[key] as? Bool) ?? false
    }
}

private enum MistralServePromptCacheTTLTLS {
    private static let key = "MistralServePromptCacheTTL"
    static func set(_ value: TimeInterval?) {
        if let value {
            Thread.current.threadDictionary[key] = value
        } else {
            Thread.current.threadDictionary.removeObject(forKey: key)
        }
    }
    static func current() -> TimeInterval? {
        Thread.current.threadDictionary[key] as? Double
    }
}

private enum MistralServePromptCacheBreakpointsTLS {
    private static let positionsKey = "MistralServePromptCacheBreakpoints"
    private static let ttlsKey = "MistralServePromptCacheBreakpointTTLs"
    static func setPositions(_ values: [Int]?) {
        if let values {
            Thread.current.threadDictionary[positionsKey] = values
        } else {
            Thread.current.threadDictionary.removeObject(forKey: positionsKey)
        }
    }
    static func currentPositions() -> [Int] {
        (Thread.current.threadDictionary[positionsKey] as? [Int]) ?? []
    }
    static func setTTLs(_ values: [TimeInterval?]?) {
        if let values {
            Thread.current.threadDictionary[ttlsKey] = values.map { value in
                guard let value, value.isFinite, value > 0 else { return -1.0 }
                return value
            }
        } else {
            Thread.current.threadDictionary.removeObject(forKey: ttlsKey)
        }
    }
    static func currentTTLs() -> [Double?]? {
        guard let raw = Thread.current.threadDictionary[ttlsKey] as? [Double] else {
            return nil
        }
        return raw.map { $0 > 0 ? $0 : nil }
    }
}

private enum MistralServeConstraintTLS {
    private final class Box {
        let constraint: GenerationConstraint
        init(_ constraint: GenerationConstraint) {
            self.constraint = constraint
        }
    }

    private static let key = "MistralServeConstraint"
    static func set(_ newValue: GenerationConstraint?) {
        if let newValue {
            Thread.current.threadDictionary[key] = Box(newValue)
        } else {
            Thread.current.threadDictionary.removeObject(forKey: key)
        }
    }

    static func current() -> GenerationConstraint? {
        (Thread.current.threadDictionary[key] as? Box)?.constraint
    }
}

internal final class MistralServeStreamEmitter {
    private let tokenizer: Mistral5NanoTokenizer
    private let thinkID: Int?
    private let endThinkID: Int?
    private let toolCallsID: Int?
    private let argsID: Int?
    private let callIDToken: Int?

    /// All received token IDs (`O(1)` amortized append when consecutive prefixes arrive).
    private var allTokens: [Int] = []
    /// Index into `allTokens` up to which output has already been permanently committed into `committedText`.
    private var anchorTokenIndex = 0
    private var committedText = ""
    private var emitted = ""

    init(tokenizer: Mistral5NanoTokenizer) {
        self.tokenizer = tokenizer
        self.thinkID = tokenizer.specialTokenID("[THINK]")
        self.endThinkID = tokenizer.specialTokenID("[/THINK]")
        self.toolCallsID = tokenizer.specialTokenID("[TOOL_CALLS]")
        self.argsID = tokenizer.specialTokenID("[ARGS]")
        self.callIDToken = tokenizer.specialTokenID("[CALL_ID]")
    }

    var hasHeldBackTail: Bool { !allTokens.isEmpty }

    private func updateTokens(_ tokens: [Int]) {
        if tokens.count == allTokens.count + 1,
            tokens.dropLast().elementsEqual(allTokens)
        {
            allTokens.append(tokens[tokens.count - 1])
        } else {
            allTokens = tokens
            anchorTokenIndex = 0
            committedText = ""
        }
    }

    func appendToken(
        _ token: Int,
        logprob: Double?,
        topLogprobs: [(token: Int, logprob: Double)],
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void,
        record: ((OpenAITokenLogprob) -> Void)? = nil
    ) throws {
        allTokens.append(token)
        try emitAvailable(logprob: logprob, topLogprobs: topLogprobs, emit: emit, record: record)
    }

    func accept(
        tokens: [Int],
        logprob: Double?,
        topLogprobs: [(token: Int, logprob: Double)],
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void,
        record: ((OpenAITokenLogprob) -> Void)? = nil
    ) throws {
        updateTokens(tokens)
        try emitAvailable(logprob: logprob, topLogprobs: topLogprobs, emit: emit, record: record)
    }

    private func decodeActiveTail(final: Bool) throws -> String {
        let tailSlice = Array(allTokens[anchorTokenIndex..<allTokens.count])
        var tailDecoded = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: tailSlice, tokenizer: tokenizer, final: final)
        // Hold back up to 3 trailing incomplete UTF-8 replacement chars (`U+FFFD`) while streaming (`final == false`)
        // so split multi-byte UTF-8 emojis / CJK / em-dashes across Tekken BPE token boundaries never emit `U+FFFD`
        // and never reset `emitted` monotonicity!
        if !final {
            var strippedCount = 0
            while strippedCount < 3, tailDecoded.last == "\u{FFFD}" {
                tailDecoded.removeLast()
                strippedCount += 1
            }
        }

        // Advance `anchorTokenIndex` opportunistically whenever the active tail contains NO open `[TOOL_CALLS]`
        // token and ends on a clean UTF-8 boundary, keeping per-token decoding `O(1)` (`<= 16` trailing tokens)
        // even on 32,768-token generations!
        if !final, tailSlice.count > 16 {
            let hasToolSpecial = tailSlice.contains { tok in
                tok == toolCallsID || tok == argsID || tok == callIDToken
            }
            if !hasToolSpecial {
                // Keep a 4-token lookback cushion for any multi-token UTF-8 sequence, committing the prefix!
                let safeAdvance = tailSlice.count - 4
                let commitSlice = Array(tailSlice.prefix(safeAdvance))
                let commitText = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                    ids: commitSlice, tokenizer: tokenizer, final: false)
                if !commitText.contains("\u{FFFD}"), tailDecoded.hasPrefix(commitText) {
                    committedText += commitText
                    anchorTokenIndex += safeAdvance
                    return committedText + String(tailDecoded.dropFirst(commitText.count))
                }
            }
        }
        return committedText + tailDecoded
    }

    private func emitAvailable(
        logprob: Double?,
        topLogprobs: [(token: Int, logprob: Double)],
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void,
        record: ((OpenAITokenLogprob) -> Void)? = nil
    ) throws {
        let full = try decodeActiveTail(final: false)
        let prefix = String(full.prefix(emitted.count))
        guard prefix == emitted else {
            emitted = full
            return
        }
        let delta = String(full.dropFirst(emitted.count))
        var tokenLogprob: OpenAITokenLogprob?
        if let logprob {
            let top = topLogprobs.map { entry in
                OpenAITopLogprob(
                    token: (try? Mistral5NanoServeCommand.decodeGeneratedForRouter(
                        ids: [entry.token], tokenizer: tokenizer, final: true)) ?? "",
                    logprob: entry.logprob)
            }
            let entry = OpenAITokenLogprob(token: delta, logprob: logprob, top: top)
            tokenLogprob = entry
            record?(entry)
        }
        guard !delta.isEmpty || tokenLogprob != nil else { return }
        if !delta.isEmpty {
            try emit(OpenAIGeneratedDelta(text: delta, logprob: tokenLogprob))
            emitted = full
        } else if let tokenLogprob {
            try emit(OpenAIGeneratedDelta(text: "", logprob: tokenLogprob))
        }
    }

    func finish(
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void
    ) throws {
        guard !allTokens.isEmpty else { return }
        let full = try decodeActiveTail(final: true)
        let prefix = String(full.prefix(emitted.count))
        guard prefix == emitted else {
            emitted = full
            return
        }
        let delta = String(full.dropFirst(emitted.count))
        if !delta.isEmpty {
            try emit(OpenAIGeneratedDelta(text: delta))
            emitted = full
        }
    }
}

/// Asynchronous Rank-0 SSE token emitter (`Phase 1A Milestone S1.1`).
///
/// Decouples Tekken detokenization, `QwenReasoningSplitter`, `QwenStreamingToolCallParser`, JSON formatting,
/// and `Darwin.write` socket syscalls from `PinnedSerialWorker(affinityTag: 1)` so Rank 0 pushes each sampled
/// token ID in `< 200 ns` and immediately enters `advanceSingleToken` in lockstep with Ranks 1–3!
private final class MistralAsyncSSEEmitter: @unchecked Sendable {
    private struct Item {
        let token: Int
        let logprob: Double?
        let topLogprobs: [(token: Int, logprob: Double)]
    }

    private let streamEmitter: MistralServeStreamEmitter
    private let emit: (OpenAIGeneratedDelta) throws -> Void
    private let queue = DispatchQueue(label: "ttdd.nano.r0.sse-emitter", qos: .userInitiated)
    private let lock = NSLock()
    private var pending: [Item] = []
    private var head = 0
    private var drainScheduled = false
    private var collectedLogprobs: [OpenAITokenLogprob] = []
    private let writeFailedFlag = Atomic<Bool>(false)

    init(
        tokenizer: Mistral5NanoTokenizer,
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void
    ) {
        self.streamEmitter = MistralServeStreamEmitter(tokenizer: tokenizer)
        self.emit = emit
        self.pending.reserveCapacity(64)
    }

    var hasWriteFailure: Bool {
        writeFailedFlag.load(ordering: .relaxed)
    }

    func enqueue(
        token: Int,
        logprob: Double?,
        topLogprobs: [(token: Int, logprob: Double)]
    ) {
        if writeFailedFlag.load(ordering: .relaxed) { return }
        lock.lock()
        pending.append(Item(token: token, logprob: logprob, topLogprobs: topLogprobs))
        let shouldSchedule = !drainScheduled
        if shouldSchedule {
            drainScheduled = true
        }
        lock.unlock()
        if shouldSchedule {
            queue.async { [self] in
                self.drainLoop()
            }
        }
    }

    private func drainLoop() {
        while true {
            lock.lock()
            guard head < pending.count else {
                pending.removeAll(keepingCapacity: true)
                head = 0
                drainScheduled = false
                lock.unlock()
                return
            }
            let item = pending[head]
            head += 1
            if head >= 32 && head * 2 >= pending.count {
                pending.removeFirst(head)
                head = 0
            }
            lock.unlock()

            if writeFailedFlag.load(ordering: .relaxed) {
                continue
            }
            do {
                try streamEmitter.appendToken(
                    item.token,
                    logprob: item.logprob,
                    topLogprobs: item.topLogprobs,
                    emit: emit,
                    record: { [self] lp in
                        self.lock.lock()
                        self.collectedLogprobs.append(lp)
                        self.lock.unlock()
                    }
                )
            } catch {
                writeFailedFlag.store(true, ordering: .relaxed)
            }
        }
    }

    /// Flushes all queued tokens + any held-back Tekken tail synchronously after `runOnInferenceThread` returns.
    func flushAndFinish() -> [OpenAITokenLogprob] {
        queue.sync {
            if !writeFailedFlag.load(ordering: .relaxed), streamEmitter.hasHeldBackTail {
                do {
                    try streamEmitter.finish(emit: emit)
                } catch {
                    writeFailedFlag.store(true, ordering: .relaxed)
                }
            }
        }
        lock.lock()
        let logs = collectedLogprobs
        lock.unlock()
        return logs
    }
}

private final class MistralServeJob: @unchecked Sendable {
    let prompt: [Int]
    let maxTokens: Int
    let sampling: Mistral5NanoServeSampling
    let eosID: Int
    let semaphore = DispatchSemaphore(value: 0)
    var result: Result<(tokens: [Int], stopped: Bool), Error>?

    init(prompt: [Int], maxTokens: Int, sampling: Mistral5NanoServeSampling,
         eosID: Int) {
        self.prompt = prompt
        self.maxTokens = maxTokens
        self.sampling = sampling
        self.eosID = eosID
    }
}

/// Rank-0 HTTP requests are queued here and coalesced into batches of up to 8;
/// rank 0 broadcasts each batch through `Mistral5NanoServeControl` and all ranks
/// run the same batch generation.
private final class MistralServeScheduler: @unchecked Sendable {
    private let condition = NSCondition()
    private var queue: [MistralServeJob] = []
    private let model: Mistral5NanoBatch64Model
    private let collectives: Mistral5NanoCollectives
    private let cache: Mistral5NanoExpertRecordCache
    private let control: Mistral5NanoServeControl
    private let liveMetrics: TTDDLiveMetrics
    private var nextRequestID = 1

    init(model: Mistral5NanoBatch64Model, collectives: Mistral5NanoCollectives,
         cache: Mistral5NanoExpertRecordCache,
         control: Mistral5NanoServeControl,
         liveMetrics: TTDDLiveMetrics) {
        self.model = model
        self.collectives = collectives
        self.cache = cache
        self.control = control
        self.liveMetrics = liveMetrics
    }

    func start() {
        Thread.detachNewThread { [self] in
            AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)
            loop()
        }
    }

    func submit(
        prompt: [Int], maxTokens: Int, sampling: Mistral5NanoServeSampling,
        eosID: Int
    ) throws -> (tokens: [Int], stopped: Bool) {
        let job = MistralServeJob(
            prompt: prompt, maxTokens: maxTokens, sampling: sampling,
            eosID: eosID)
        condition.lock()
        queue.append(job)
        condition.signal()
        condition.unlock()
        job.semaphore.wait()
        guard let result = job.result else {
            throw MistralServeError.unsupported(
                "Mistral scheduler produced no result")
        }
        return try result.get()
    }

    private func loop() {
        while true {
            condition.lock()
            while queue.isEmpty {
                condition.wait()
            }
            let windowMs = Double(ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_SERVE_BATCH_WINDOW_MS"] ?? "20") ?? 20
            let deadline = Date().addingTimeInterval(
                max(0, windowMs) / 1000.0)
            while queue.count < Mistral5NanoServeControl.maximumSequences,
                Date() < deadline
            {
                condition.wait(until: deadline)
            }
            let count = min(
                queue.count, Mistral5NanoServeControl.maximumSequences)
            let jobs = Array(queue.prefix(count))
            queue.removeFirst(count)
            condition.unlock()
            if ProcessInfo.processInfo.environment[
                "MISTRAL_SERVE_TRACE_TOKENS"] == "1"
            {
                FileHandle.standardError.write(Data(
                    "MISTRAL_SERVE_BATCH n=\(jobs.count) requests=\(jobs.map { $0.prompt.count })\n".utf8))
            }
            let request = Mistral5NanoServeRequest(
                requestID: nextRequestID,
                prompts: jobs.map { $0.prompt },
                maxTokens: jobs.map { $0.maxTokens },
                samplings: jobs.map { $0.sampling },
                eosID: jobs[0].eosID)
            nextRequestID += 1
            do {
                _ = try control.broadcast(request: request)
                let output = try Mistral5NanoServeCommand.generateBatch(
                    request: request, model: model,
                    collectives: collectives, cache: cache,
                    liveMetrics: liveMetrics)
                for (index, job) in jobs.enumerated() {
                    job.result = .success((
                        tokens: output.tokens[index],
                        stopped: output.stopped[index]))
                }
            } catch {
                FileHandle.standardError.write(Data(
                    "MISTRAL_SERVE_BATCH_ERROR \(error)\n".utf8))
                for job in jobs { job.result = .failure(error) }
            }
            for job in jobs { job.semaphore.signal() }
        }
    }
}

private struct MistralContinuousJobResult: Sendable {
    let tokens: [Int]
    let stopped: Bool
    let logprobs: [OpenAITokenLogprob]
    let cacheReadTokens: Int
    let cacheWriteTokens: Int
}

private final class MistralContinuousJob: @unchecked Sendable {
    let prompt: [Int]
    let mediaRows: [Float]?
    let maxTokens: Int
    let sampling: Mistral5NanoServeSampling
    let eosID: Int
    let allowPrefixCache: Bool
    let preparedConstraint: PreparedTokenConstraint?
    let prefixMilestones: [MistralServePrefixMilestone]
    let asyncEmitter: MistralAsyncSSEEmitter
    let shouldCancel: () -> Bool
    let semaphore = DispatchSemaphore(value: 0)
    var result: Result<MistralContinuousJobResult, Error>?

    init(
        prompt: [Int],
        mediaRows: [Float]?,
        maxTokens: Int,
        sampling: Mistral5NanoServeSampling,
        eosID: Int,
        allowPrefixCache: Bool,
        preparedConstraint: PreparedTokenConstraint?,
        prefixMilestones: [MistralServePrefixMilestone] = [],
        asyncEmitter: MistralAsyncSSEEmitter,
        shouldCancel: @escaping () -> Bool
    ) {
        self.prompt = prompt
        self.mediaRows = mediaRows
        self.maxTokens = maxTokens
        self.sampling = sampling
        self.eosID = eosID
        self.allowPrefixCache = allowPrefixCache
        self.preparedConstraint = preparedConstraint
        self.prefixMilestones = prefixMilestones
        self.asyncEmitter = asyncEmitter
        self.shouldCancel = shouldCancel
    }
}

/// Phase 2 (`Milestones M4–M5`) Decode-First 4-Session Continuous Batching Scheduler on `NanoDistributedBackend`:
/// - Zero artificial batching delay (`0 ms` wait window when slot `0` arrives solo -> immediate `D = 1` execution!).
/// - Up to `4` concurrent HTTP requests (`NanoSessionSlot[0..3]`) share `NanoTrunkSlab` + `expertSlab` + `L2`.
/// - New arrivals acquire a free slot immediately and interleave `B = 64` non-LRU-polluting prefill chunks between
///   `D`-way decode bursts (`interleaveDecodeSteps = 4`, or back-to-back chunks when `0` decode slots are active),
///   joining the active `D`-way decode batch on the very next token step!
/// - Independent per-slot async SSE streaming (`MistralAsyncSSEEmitter`) and independent per-slot client-disconnect
///   cancellation (`cancelMask`), so disconnecting 1 of 4 sessions never disturbs the other 3 streams!
private final class MistralContinuousFourScheduler: @unchecked Sendable {
    private final class ActiveSlotState {
        let slotID: Int
        let job: MistralContinuousJob
        var prefillCursor: Int = 0
        var mediaCursor: Int = 0
        var restoredTokens: Int = 0
        var needsPrefixRestore: Bool
        var needsInitialSample: Bool = false
        var currentInputToken: Int = 0
        var generated: [Int] = []
        var stepIndex: Int = 0
        var capturedExtraMilestones: Set<Int> = []

        init(slotID: Int, job: MistralContinuousJob) {
            self.slotID = slotID
            self.job = job
            self.needsPrefixRestore = job.allowPrefixCache && job.prompt.count >= 16
            self.generated.reserveCapacity(min(job.maxTokens, 4_096))
        }
    }

    private let condition = NSCondition()
    private var pendingQueue: [MistralContinuousJob] = []
    private let maxQueuedWaiting: Int
    private let backend: NanoDistributedBackend
    private let control: Mistral5NanoServeControl
    private let liveMetrics: TTDDLiveMetrics
    private let interleaveDecodeSteps: Int
    private var nextRequestID = 1

    init(
        backend: NanoDistributedBackend,
        control: Mistral5NanoServeControl,
        liveMetrics: TTDDLiveMetrics,
        maxQueuedWaiting: Int = 32
    ) {
        self.backend = backend
        self.control = control
        self.liveMetrics = liveMetrics
        self.maxQueuedWaiting = max(4, maxQueuedWaiting)
        self.interleaveDecodeSteps = max(
            1,
            Int(ProcessInfo.processInfo.environment["TTDD_NANO_INTERLEAVE_DECODE_STEPS"] ?? "4") ?? 4
        )
    }

    func start(on worker: PinnedSerialWorker?) {
        if let worker {
            worker.async { [self] in
                self.loop()
            }
        } else {
            Thread.detachNewThread { [self] in
                AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)
                self.loop()
            }
        }
    }

    func submit(job: MistralContinuousJob) throws -> MistralContinuousJobResult {
        condition.lock()
        if pendingQueue.count >= maxQueuedWaiting {
            condition.unlock()
            throw OpenAIServerError.notReady
        }
        pendingQueue.append(job)
        condition.signal()
        condition.unlock()

        job.semaphore.wait()
        guard let result = job.result else {
            throw MistralServeError.unsupported("4-session scheduler produced no result")
        }
        return try result.get()
    }

    static func runWorkerLoop(
        backend: NanoDistributedBackend,
        control: Mistral5NanoServeControl,
        liveMetrics: TTDDLiveMetrics
    ) throws {
        var cumulativePrefill = 0
        var cumulativeDecode = 0
        var activeSlotsCount = 0
        let traceLockstep = ProcessInfo.processInfo.environment[
            "MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1"
        func logWorkerError(_ action: String, _ error: Error) {
            FileHandle.standardError.write(Data(
                "MISTRAL_SERVE_WORKER_ERROR action=\(action) rank=\(backend.rank) error=\(error)\n".utf8))
        }

        while true {
            let action = try control.broadcastContinuousStep(nil)
            switch action {
            case .shutdown:
                return
            case let .acquireSlot(slotID, requestID, eosID, allowPrefixCache, constraintActive, sampling):
                if activeSlotsCount == 0 {
                    cumulativePrefill = 0
                    cumulativeDecode = 0
                    backend.experts.resetTelemetry()
                    liveMetrics.beginAttempt(promptTokens: 262_144, maxTokens: 262_144, attempt: 1, maxAttempts: 1)
                }
                activeSlotsCount += 1
                do {
                    try backend.acquireSessionSlot(
                        slotID: slotID,
                        requestID: requestID,
                        eosID: eosID,
                        allowPrefixCache: allowPrefixCache,
                        constraintActive: constraintActive,
                        maskSource: nil,
                        sampling: sampling
                    )
                } catch {
                    logWorkerError("acquireSlot", error)
                }
            case .releaseSlot(let slotID):
                do {
                    try backend.releaseSessionSlot(slotID: slotID)
                } catch {
                    logWorkerError("releaseSlot", error)
                }
                activeSlotsCount = max(0, activeSlotsCount - 1)
                if activeSlotsCount == 0 {
                    liveMetrics.finish(error: nil)
                }
            case let .capturePinnedSnapshot(slotID, ttlSeconds):
                backend.captureSlotPinnedSnapshotIfAvailable(
                    slotID: slotID, ttlSeconds: ttlSeconds)
            case let .restorePrefix(slotID, fullPromptTokens, proposedTokenCount):
                let available: Bool
                if proposedTokenCount > 0 {
                    available = backend.canRestoreSlotPrefixExact(
                        slotID: slotID, fullPromptTokens: fullPromptTokens,
                        tokenCount: proposedTokenCount)
                } else {
                    available = false
                }
                let allAvailable = try control.allTrue(available)
                var restoredCount = 0
                do {
                    restoredCount = try backend.restoreSlotPrefixIfAvailable(
                        slotID: slotID, fullPromptTokens: fullPromptTokens,
                        agreedTokenCount: (proposedTokenCount > 0 && allAvailable)
                            ? proposedTokenCount : 0)
                } catch {
                    // Never throw out of the lockstep worker loop on cache restore errors; reset
                    // cleanly and continue consuming the broadcast stream with peers.
                    backend.recoverSlotAfterCacheRestoreFailure(slotID: slotID)
                }
                if traceLockstep {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_LOCKSTEP role=worker rank=\(backend.rank) action=restore slot=\(slotID) proposed=\(proposedTokenCount) all=\(allAvailable ? 1 : 0) restored=\(restoredCount)\n".utf8))
                }
            case let .prefillChunk(slotID, tokens, isFirstChunk, captureSnapshotBeforeLastToken, promoteToDecodeLRU, hasMedia, mediaStartIndex):
                let cursorBefore = (try? backend.sessionSlot(slotID).processedTokens) ?? -1
                do {
                    try backend.prefillSlotChunk(
                        slotID: slotID,
                        tokens: tokens,
                        isFirstChunk: isFirstChunk,
                        captureSnapshotBeforeLastToken: captureSnapshotBeforeLastToken,
                        promoteToDecodeLRU: promoteToDecodeLRU,
                        mediaRows: nil,
                        mediaStartIndex: mediaStartIndex,
                        hasMedia: hasMedia
                    )
                    cumulativePrefill += tokens.count
                    if cumulativeDecode == 0 {
                        liveMetrics.prefillProgress(completed: cumulativePrefill)
                    }
                    if traceLockstep {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_LOCKSTEP role=worker rank=\(backend.rank) action=prefill slot=\(slotID) cursor=\(cursorBefore) n=\(tokens.count) first=\(isFirstChunk ? 1 : 0) media=\(hasMedia ? 1 : 0) mediaStart=\(mediaStartIndex)\n".utf8))
                    }
                } catch {
                    logWorkerError("prefillChunk", error)
                }
            case let .sampleInitial(slotID, stepIndex, cancelSlot):
                if cumulativeDecode == 0 && cumulativePrefill > 0 {
                    liveMetrics.completePrefill(completed: cumulativePrefill)
                    if activeSlotsCount == 1 {
                        backend.experts.resetTelemetry()
                        backend.resetProfile()
                    }
                }
                do {
                    let tok = try backend.sampleSlotInitialToken(
                        slotID: slotID,
                        stepIndex: stepIndex,
                        cancelSlot: cancelSlot
                    )
                    if tok != nil {
                        cumulativeDecode += 1
                        liveMetrics.decodeProgress(generated: cumulativeDecode)
                    }
                } catch {
                    logWorkerError("sampleInitial", error)
                }
            case let .decodeStep(activeSlots, inputTokens, stepIndices, cancelMask, mtpMaxDrafts):
                do {
                    if mtpMaxDrafts > 0 && activeSlots.count == 1 && activeSlots[0] == 0 {
                        if let specRes = try backend.stepSlot0SpeculativeMTP(
                            currentBonusToken: inputTokens[0],
                            stepIndex: stepIndices[0],
                            maxDrafts: mtpMaxDrafts,
                            cancelSlot0: (cancelMask & 1) != 0
                        ) {
                            let validEmitted = specRes.acceptedDrafts.count + 1
                            cumulativeDecode += validEmitted
                            liveMetrics.decodeProgress(generated: cumulativeDecode)
                        }
                    } else {
                        let allowContinuation =
                            ProcessInfo.processInfo.environment["TTDD_NANO_CONTINUATION_PIGGYBACK"] != "0"
                        let curSlots = activeSlots
                        var curTokens = inputTokens
                        var curSteps = stepIndices
                        var curCancel = cancelMask
                        var expectedMask: UInt8 = 0
                        for sid in curSlots { expectedMask |= (1 << sid) }
                        // Piggyback `NextStepContinuation` onto multi-slot (`D >= 2`) steady-state decode steps
                        // (`V3-IDEA-74` 4-rank ABBA: `-1.396 ms/step` at `D = 2` [`6/8` wins], whereas `D = 1`
                        // 8-byte argmax extension was neutral/slightly slower by `+0.569 ms/step`; `TTDD_NANO_CONTINUATION_D1=1`
                        // enables `D = 1` piggyback explicitly for testing).
                        let allowD1 = ProcessInfo.processInfo.environment["TTDD_NANO_CONTINUATION_D1"] == "1"
                        let trailerCapable: Bool
                        if allowContinuation && (curSlots.count >= 2 || allowD1) {
                            trailerCapable = try curSlots.allSatisfy { sid in
                                let s = try backend.sessionSlot(sid)
                                if s.constraintActive || s.baseSampling.captureLogprobs { return false }
                                if s.baseSampling.temperature == 0 { return true }
                                return s.baseSampling.temperature > 0
                                    && s.baseSampling.topK == nil
                                    && s.baseSampling.topP == 1
                                    && s.baseSampling.minP > 0
                            }
                        } else {
                            trailerCapable = false
                        }
                        let workerTrailer: Mistral5NanoServeControl.NextStepContinuation? =
                            trailerCapable ? Mistral5NanoServeControl.NextStepContinuation.none : nil
                        while true {
                            let stepRes = try backend.stepMultiSessionDecodeWithContinuation(
                                activeSlots: curSlots,
                                inputTokens: curTokens,
                                stepIndices: curSteps,
                                cancelMask: curCancel,
                                localContinuation: workerTrailer
                            )
                            let sampled = stepRes.tokens
                            let validEmitted = sampled.reduce(0) { $0 + ($1 != nil ? 1 : 0) }
                            if validEmitted > 0 {
                                cumulativeDecode += validEmitted
                                liveMetrics.decodeProgress(generated: cumulativeDecode)
                            }
                            guard trailerCapable,
                                stepRes.continuation.canAdvanceSteadyState(expectedActiveMask: expectedMask)
                            else {
                                break
                            }
                            var anyStoppedOrNil = false
                            for lane in 0..<curSlots.count {
                                guard let tok = sampled[lane] else {
                                    anyStoppedOrNil = true
                                    break
                                }
                                let s = try backend.sessionSlot(curSlots[lane])
                                if tok == s.eosID {
                                    anyStoppedOrNil = true
                                    break
                                }
                                curTokens[lane] = tok
                                curSteps[lane] += 1
                            }
                            if anyStoppedOrNil {
                                break
                            }
                            curCancel = 0
                        }
                    }
                } catch {
                    logWorkerError("decodeStep", error)
                }
            }
        }
    }

    private func loop() {
        let traceTiming = ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_TIMING"] == "1"
        var activeSlots: [Int: ActiveSlotState] = [:]
        var decodeStepsSincePrefill = 0
        var prefillRoundRobinCursor = 0
        var epochStart = Date()
        var epochPrefillTokens = 0
        var epochDecodeTokens = 0
        var vmEpochStart = MachVMStatsSnapshot.capture()

        func finishSlot(_ slotID: Int, stopped: Bool, cancelled: Bool, failure: Error? = nil) {
            guard let st = activeSlots.removeValue(forKey: slotID) else { return }
            _ = try? control.broadcastContinuousStep(.releaseSlot(slotID: slotID))
            try? backend.releaseSessionSlot(slotID: slotID)
            let logs = st.job.asyncEmitter.flushAndFinish()
            if let failure {
                st.job.result = .failure(failure)
            } else if cancelled {
                st.job.result = .failure(OpenAIServerError.cancelled)
            } else {
                let cacheWrite = (st.job.allowPrefixCache && st.job.prompt.count > 16)
                    ? max(0, st.job.prompt.count - 1 - st.restoredTokens)
                    : 0
                st.job.result = .success(
                    MistralContinuousJobResult(
                        tokens: st.generated,
                        stopped: stopped,
                        logprobs: logs,
                        cacheReadTokens: st.restoredTokens,
                        cacheWriteTokens: cacheWrite
                    ))
            }
            st.job.semaphore.signal()
            if ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1" {
                FileHandle.standardError.write(Data(
                    String(
                        format: "MISTRAL_MTP_TRACE rank=0 slot=%d mtpSteps=%llu mtpAcc=%llu mtpProp=%llu desync=%llu activeVocab=%llu generated=%d\n",
                        slotID, backend.mtpVerifySteps, backend.mtpAcceptedDraftCount,
                        backend.mtpProposedDraftCount, backend.mtpDesyncFallbackCount,
                        backend.mtpDraftEngine?.activeVocabCandidateEvaluations ?? 0,
                        st.generated.count
                    ).utf8))
            }

            if activeSlots.isEmpty {
                liveMetrics.finish(error: nil)
                backend.emitProfileIfEnabled(label: "continuous4")
                if traceTiming {
                    let elapsed = max(1e-6, Date().timeIntervalSince(epochStart))
                    let vmDelta = MachVMStatsSnapshot.capture().delta(since: vmEpochStart)
                    let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / (1024.0 * 1024.0)
                    let line = String(
                        format:
                            "NANO_CONTINUOUS4_EPOCH rank=0 prefillNew=%d decodeGen=%d wall=%.3fs(agg=%.2ftok/s) mtp[steps=%llu acc=%llu/%llu sl=%llu fb=%llu desync=%llu] L1hit=%llu L2hit=%llu PFhit=%llu NVMe=%llu swapIn=%llu swapOut=%llu IOGPU=%.1fMiB\n",
                        epochPrefillTokens, epochDecodeTokens, elapsed,
                        Double(epochDecodeTokens) / elapsed,
                        backend.mtpVerifySteps, backend.mtpAcceptedDraftCount, backend.mtpProposedDraftCount,
                        backend.mtpDraftEngine?.shortlistDraftSteps ?? 0,
                        backend.mtpDraftEngine?.fullHeadFallbackSteps ?? 0,
                        backend.mtpDesyncFallbackCount,
                        backend.experts.l1HitCount, backend.experts.l2HitCount,
                        backend.experts.prefetchHitCount, backend.experts.nvmeDemandCount,
                        vmDelta.swapins, vmDelta.swapouts, iogpuMiB
                    )
                    FileHandle.standardError.write(Data(line.utf8))
                }
            }
        }

        while true {
            // 1. Admit queued HTTP requests into any free `NanoSessionSlot[0..3]` (`0 ms` batching wait!):
            condition.lock()
            while activeSlots.isEmpty && pendingQueue.isEmpty {
                condition.wait()
            }
            var newlyAdmitted: [(slotID: Int, job: MistralContinuousJob)] = []
            let slotLimit = max(1, min(NanoSessionSlot.maxSlots, backend.sessionSlotCount))
            while activeSlots.count + newlyAdmitted.count < slotLimit && !pendingQueue.isEmpty {
                let job = pendingQueue.removeFirst()
                if job.shouldCancel() {
                    _ = job.asyncEmitter.flushAndFinish()
                    job.result = .failure(OpenAIServerError.cancelled)
                    job.semaphore.signal()
                    continue
                }
                var freeSlotIDs: [Int] = []
                for cand in 0..<slotLimit {
                    let taken = (activeSlots[cand] != nil) || newlyAdmitted.contains(where: { $0.slotID == cand })
                    if !taken {
                        freeSlotIDs.append(cand)
                    }
                }
                if !freeSlotIDs.isEmpty {
                    let chosen = backend.selectBestFreeSlot(among: freeSlotIDs, forPrompt: job.prompt)
                    newlyAdmitted.append((chosen, job))
                }
            }
            condition.unlock()

            for item in newlyAdmitted {
                let reqID = nextRequestID
                nextRequestID += 1
                if activeSlots.isEmpty {
                    epochStart = Date()
                    epochPrefillTokens = 0
                    epochDecodeTokens = 0
                    vmEpochStart = MachVMStatsSnapshot.capture()
                    backend.experts.resetTelemetry()
                    backend.resetProfile()
                    liveMetrics.beginAttempt(promptTokens: 262_144, maxTokens: 262_144, attempt: 1, maxAttempts: 1)
                }
                do {
                    let maskSource = try item.job.preparedConstraint?.makeSource()
                    let constraintOn = (maskSource != nil)
                    _ = try control.broadcastContinuousStep(
                        .acquireSlot(
                            slotID: item.slotID,
                            requestID: reqID,
                            eosID: item.job.eosID,
                            allowPrefixCache: item.job.allowPrefixCache,
                            constraintActive: constraintOn,
                            sampling: item.job.sampling
                        ))
                    try backend.acquireSessionSlot(
                        slotID: item.slotID,
                        requestID: reqID,
                        eosID: item.job.eosID,
                        allowPrefixCache: item.job.allowPrefixCache,
                        constraintActive: constraintOn,
                        maskSource: maskSource,
                        sampling: item.job.sampling
                    )
                    activeSlots[item.slotID] = ActiveSlotState(slotID: item.slotID, job: item.job)
                } catch {
                    _ = item.job.asyncEmitter.flushAndFinish()
                    item.job.result = .failure(error)
                    item.job.semaphore.signal()
                }
            }

            if activeSlots.isEmpty { continue }

            // 2. Partition active slots into prefilling/initial-sample vs decoding:
            let sortedIDs = activeSlots.keys.sorted()
            var prefillingIDs: [Int] = []
            var initialSampleIDs: [Int] = []
            var decodingIDs: [Int] = []
            for sid in sortedIDs {
                guard let st = activeSlots[sid] else { continue }
                if st.needsInitialSample {
                    initialSampleIDs.append(sid)
                } else if st.prefillCursor < st.job.prompt.count {
                    prefillingIDs.append(sid)
                } else {
                    decodingIDs.append(sid)
                }
            }

            // 2a. Immediately complete any slot ready for its initial post-prefill token (`TTFT`!):
            if let initSID = initialSampleIDs.first, let st = activeSlots[initSID] {
                let cancelNow = st.job.shouldCancel() || st.job.asyncEmitter.hasWriteFailure
                do {
                    if epochDecodeTokens == 0 && epochPrefillTokens > 0 {
                        liveMetrics.completePrefill(completed: epochPrefillTokens)
                        if activeSlots.count == 1 {
                            // Reset telemetry & VM snapshot right after solo prefill so `NANO_CONTINUOUS4_EPOCH`
                            // reports pure decode wall/tok/s, L1/L2/NVMe, and decode swap deltas!
                            epochStart = Date()
                            vmEpochStart = MachVMStatsSnapshot.capture()
                            backend.experts.resetTelemetry()
                            backend.resetProfile()
                        }
                    }
                    _ = try control.broadcastContinuousStep(
                        .sampleInitial(slotID: initSID, stepIndex: 0, cancelSlot: cancelNow)
                    )
                    let tokOpt = try backend.sampleSlotInitialToken(
                        slotID: initSID,
                        stepIndex: 0,
                        cancelSlot: cancelNow
                    )
                    st.needsInitialSample = false
                    guard let tok = tokOpt else {
                        finishSlot(initSID, stopped: false, cancelled: true)
                        continue
                    }
                    epochDecodeTokens += 1
                    liveMetrics.decodeProgress(generated: epochDecodeTokens)
                    if tok == st.job.eosID {
                        finishSlot(initSID, stopped: true, cancelled: false)
                    } else {
                        st.generated.append(tok)
                        st.currentInputToken = tok
                        st.stepIndex = 1
                        let slotRef = try backend.sessionSlot(initSID)
                        st.job.asyncEmitter.enqueue(
                            token: tok,
                            logprob: slotRef.lastTokenLogprob,
                            topLogprobs: slotRef.lastTopLogprobs
                        )
                        if st.generated.count >= st.job.maxTokens {
                            finishSlot(initSID, stopped: false, cancelled: false)
                        }
                    }
                } catch {
                    finishSlot(initSID, stopped: false, cancelled: false, failure: error)
                }
                continue
            }

            // 2b. Decode-first scheduling with interleaved `B = 64` non-polluting prefill chunks:
            let shouldRunPrefill = !prefillingIDs.isEmpty
                && (decodingIDs.isEmpty || decodeStepsSincePrefill >= interleaveDecodeSteps)

            if shouldRunPrefill {
                decodeStepsSincePrefill = 0
                let pickIdx = prefillRoundRobinCursor % prefillingIDs.count
                prefillRoundRobinCursor &+= 1
                let pfSID = prefillingIDs[pickIdx]
                guard let st = activeSlots[pfSID] else { continue }
                if st.job.shouldCancel() || st.job.asyncEmitter.hasWriteFailure {
                    finishSlot(pfSID, stopped: false, cancelled: true)
                    continue
                }
                do {
                    if st.needsPrefixRestore {
                        st.needsPrefixRestore = false
                        let proposed = backend.proposeSlotPrefixRestoreLength(
                            slotID: pfSID, fullPromptTokens: st.job.prompt)
                        _ = try control.broadcastContinuousStep(
                            .restorePrefix(
                                slotID: pfSID, fullPromptTokens: st.job.prompt,
                                proposedTokenCount: proposed)
                        )
                        let available = proposed > 0
                            ? backend.canRestoreSlotPrefixExact(
                                slotID: pfSID, fullPromptTokens: st.job.prompt,
                                tokenCount: proposed)
                            : false
                        let allAvailable = try control.allTrue(available)
                        let restored = try backend.restoreSlotPrefixIfAvailable(
                            slotID: pfSID,
                            fullPromptTokens: st.job.prompt,
                            agreedTokenCount: (proposed > 0 && allAvailable)
                                ? proposed : 0
                        )
                        st.restoredTokens = restored
                        st.prefillCursor = restored
                        if st.job.mediaRows != nil, restored > 0 {
                            st.mediaCursor = st.job.prompt.prefix(restored).reduce(0) {
                                $0 + (Mistral5NanoVisionEncoder.isImagePlaceholderToken($1) ? 1 : 0)
                            }
                        }
                        if ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1" {
                            FileHandle.standardError.write(Data(
                                "MISTRAL_LOCKSTEP role=rank0 rank=0 action=restore slot=\(pfSID) proposed=\(proposed) all=\(allAvailable ? 1 : 0) restored=\(restored)\n".utf8))
                        }
                    }

                    let total = st.job.prompt.count
                    let cursor = st.prefillCursor
                    let baseChunkCap = backend.state.maxChunkTokens
                    let soloPrefill = decodingIDs.isEmpty
                    let staticPendingMilestone = st.job.allowPrefixCache
                        ? backend.nextUncapturedPinnedPrefixMilestone(
                            cursor: cursor, promptTokens: st.job.prompt)
                        : nil
                    let extraPendingMilestone = st.job.allowPrefixCache
                        ? st.job.prefixMilestones.first {
                            $0.position > cursor && $0.position < total
                                && $0.position <= NanoDistributedBackend.maxSelfContainedSnapshotTokens
                                && !st.capturedExtraMilestones.contains($0.position)
                        }
                        : nil
                    let cacheUsable = TTDDCacheStore.shared.enabled
                    let blockBoundary: Int? = (st.job.allowPrefixCache && cacheUsable)
                        ? NanoDistributedBackend.nextBlockCheckpointBoundary(
                            after: cursor, limit: total)
                        : nil
                    let pendingMilestone: Int? = [
                        staticPendingMilestone, extraPendingMilestone?.position, blockBoundary,
                    ].compactMap { $0 }.filter { $0 > cursor }.min()
                    let snapshotBoundary = st.job.allowPrefixCache && total > 16 ? (total - 1) : -1
                    var nextBoundary: Int
                    if let milestone = pendingMilestone, cursor < milestone, total > milestone {
                        let cap = soloPrefill
                            ? (NanoSessionState.superPrefillTokens / baseChunkCap) * baseChunkCap
                            : baseChunkCap
                        nextBoundary = min(cursor + cap, milestone)
                    } else if soloPrefill && (total - cursor) > baseChunkCap {
                        let superCap = (NanoSessionState.superPrefillTokens / baseChunkCap) * baseChunkCap
                        if snapshotBoundary > cursor && (snapshotBoundary - cursor) >= baseChunkCap * 2 {
                            // Leave the final `<= baseChunkCap` tail to `prefillSlotChunk` so `captureSnapshotBeforeLastToken`
                            // captures `total - 1` cleanly with zero extra pass!
                            let tailAligned = snapshotBoundary - (snapshotBoundary % baseChunkCap)
                            nextBoundary = min(cursor + superCap, max(cursor + baseChunkCap, tailAligned))
                        } else if snapshotBoundary > cursor && snapshotBoundary < min(total, cursor + superCap) {
                            nextBoundary = min(cursor + baseChunkCap, total)
                        } else {
                            nextBoundary = min(cursor + superCap, total)
                        }
                    } else {
                        nextBoundary = min(cursor + baseChunkCap, total)
                    }
                    if nextBoundary - cursor == 1, cursor + 2 <= total, baseChunkCap >= 2 {
                        nextBoundary = cursor + 2
                    }
                    if let rawForced = ProcessInfo.processInfo.environment[
                        "TTDD_NANO_TEST_PREFILL_CHUNK_TOKENS"],
                        let forced = Int(rawForced), forced > 0
                    {
                        nextBoundary = min(total, cursor + forced)
                    }
                    let chunk = Array(st.job.prompt[cursor..<nextBoundary])
                    let isFirst = (cursor == 0)
                    let captureLast = st.job.allowPrefixCache
                        && total > 16
                        && (nextBoundary == total)
                        && (chunk.count <= baseChunkCap)
                        && !backend.hasCachedMetadataSnapshot(
                            tokenIDs: Array(st.job.prompt.prefix(total - 1)))
                    _ = try control.broadcastContinuousStep(
                        .prefillChunk(
                            slotID: pfSID,
                            tokens: chunk,
                            isFirstChunk: isFirst,
                            captureSnapshotBeforeLastToken: captureLast,
                            promoteToDecodeLRU: soloPrefill,
                            hasMedia: st.job.mediaRows != nil,
                            mediaStartIndex: st.mediaCursor
                        )
                    )
                    try backend.prefillSlotChunk(
                        slotID: pfSID,
                        tokens: chunk,
                        isFirstChunk: isFirst,
                        captureSnapshotBeforeLastToken: captureLast,
                        promoteToDecodeLRU: soloPrefill,
                        mediaRows: st.job.mediaRows,
                        mediaStartIndex: st.mediaCursor
                    )
                    if ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1" {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_LOCKSTEP role=rank0 rank=0 action=prefill slot=\(pfSID) cursor=\(cursor) n=\(chunk.count) first=\(isFirst ? 1 : 0) media=\(st.job.mediaRows != nil ? 1 : 0) mediaStart=\(st.mediaCursor)\n".utf8))
                    }
                    if st.job.mediaRows != nil {
                        st.mediaCursor += chunk.reduce(0) {
                            $0 + (Mistral5NanoVisionEncoder.isImagePlaceholderToken($1) ? 1 : 0)
                        }
                    }
                    st.prefillCursor = nextBoundary
                    if st.job.allowPrefixCache,
                        let extra = st.job.prefixMilestones.first(where: {
                            $0.position == nextBoundary && $0.position < total
                        }),
                        !st.capturedExtraMilestones.contains(extra.position)
                    {
                        st.capturedExtraMilestones.insert(extra.position)
                        _ = try control.broadcastContinuousStep(
                            .capturePinnedSnapshot(
                                slotID: pfSID, ttlSeconds: extra.ttlSeconds))
                        backend.captureSlotPinnedSnapshotIfAvailable(
                            slotID: pfSID, ttlSeconds: extra.ttlSeconds)
                    }
                    epochPrefillTokens += chunk.count
                    if epochDecodeTokens == 0 {
                        liveMetrics.prefillProgress(completed: epochPrefillTokens)
                    }
                    if st.prefillCursor >= total {
                        st.needsInitialSample = true
                    }
                } catch {
                    finishSlot(pfSID, stopped: false, cancelled: false, failure: error)
                }
                continue
            }

            // 2c. Batched `D`-slot (`D = decodingIDs.count in 1..4`) decode + sampling step!
            guard !decodingIDs.isEmpty else { continue }
            var inTokens: [Int] = []
            var stepIdxs: [Int] = []
            var cancelMask: UInt8 = 0
            inTokens.reserveCapacity(decodingIDs.count)
            stepIdxs.reserveCapacity(decodingIDs.count)
            for sid in decodingIDs {
                guard let st = activeSlots[sid] else { continue }
                inTokens.append(st.currentInputToken)
                stepIdxs.append(st.stepIndex)
                if st.job.shouldCancel() || st.job.asyncEmitter.hasWriteFailure {
                    cancelMask |= (1 << sid)
                }
            }

            let maxDraftCap = NanoSessionState.maxVerifyV - 1
            let defaultMTPK = min(
                maxDraftCap,
                max(
                    1,
                    Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_K"] ?? "")
                        ?? backend.qualityProfile.mtpMaxDrafts
                )
            )
            var soloMTPBudget = 0
            if decodingIDs.count == 1,
                decodingIDs[0] == 0,
                prefillingIDs.isEmpty,
                backend.mtpDraftEngine != nil,
                let st0 = activeSlots[0],
                st0.job.preparedConstraint == nil,
                !st0.job.sampling.captureLogprobs,
                st0.job.mediaRows == nil
            {
                let rem0 = st0.job.maxTokens - st0.generated.count
                if rem0 >= 2 {
                    soloMTPBudget = min(defaultMTPK, rem0 - 1)
                }
            }

            do {
                _ = try control.broadcastContinuousStep(
                    .decodeStep(
                        activeSlots: decodingIDs,
                        inputTokens: inTokens,
                        stepIndices: stepIdxs,
                        cancelMask: cancelMask,
                        mtpMaxDrafts: soloMTPBudget
                    )
                )
                if soloMTPBudget > 0, let st0 = activeSlots[0] {
                    guard let specRes = try backend.stepSlot0SpeculativeMTP(
                        currentBonusToken: inTokens[0],
                        stepIndex: stepIdxs[0],
                        maxDrafts: soloMTPBudget,
                        cancelSlot0: (cancelMask & 1) != 0
                    ) else {
                        finishSlot(0, stopped: false, cancelled: true)
                        continue
                    }
                    decodeStepsSincePrefill += 1
                    var emittedNow = specRes.acceptedDrafts
                    emittedNow.append(specRes.nextBonusToken)
                    var hitEOS = false
                    for tok in emittedNow {
                        if tok == st0.job.eosID {
                            hitEOS = true
                            break
                        }
                        epochDecodeTokens += 1
                        liveMetrics.decodeProgress(generated: epochDecodeTokens)
                        st0.generated.append(tok)
                        st0.currentInputToken = tok
                        st0.stepIndex += 1
                        st0.job.asyncEmitter.enqueue(token: tok, logprob: nil, topLogprobs: [])
                        if st0.generated.count >= st0.job.maxTokens {
                            break
                        }
                    }
                    if hitEOS {
                        finishSlot(0, stopped: true, cancelled: false)
                    } else if st0.generated.count >= st0.job.maxTokens {
                        finishSlot(0, stopped: false, cancelled: false)
                    }
                } else {
                    let allowContinuation =
                        ProcessInfo.processInfo.environment["TTDD_NANO_CONTINUATION_PIGGYBACK"] != "0"
                    var curTokens = inTokens
                    var curSteps = stepIdxs
                    var curCancel = cancelMask
                    var expectedMask: UInt8 = 0
                    for sid in decodingIDs { expectedMask |= (1 << sid) }
                    let allowD1 = ProcessInfo.processInfo.environment["TTDD_NANO_CONTINUATION_D1"] == "1"
                    let trailerCapable: Bool
                    if allowContinuation && (decodingIDs.count >= 2 || allowD1) {
                        trailerCapable = try decodingIDs.allSatisfy { sid in
                            let s = try backend.sessionSlot(sid)
                            if s.constraintActive || s.baseSampling.captureLogprobs { return false }
                            if s.baseSampling.temperature == 0 { return true }
                            return s.baseSampling.temperature > 0
                                && s.baseSampling.topK == nil
                                && s.baseSampling.topP == 1
                                && s.baseSampling.minP > 0
                        }
                    } else {
                        trailerCapable = false
                    }

                    while true {
                        let localTrailer: Mistral5NanoServeControl.NextStepContinuation?
                        if trailerCapable {
                            // Inspect whether step `t + 1` can advance directly in steady-state across all 4 ranks
                            // without returning to the outer `broadcastContinuousStep` loop:
                            var nextContinueMask: UInt8 = 0
                            for sid in decodingIDs {
                                guard let st = activeSlots[sid] else { continue }
                                if (curCancel & (1 << sid)) != 0 { continue }
                                // Need at least 2 tokens remaining before sampling step `t` (`generated.count + 1 < maxTokens`)
                                // AND room for step `t + 1` inside `contextLimit` (`processedTokens + 2 <= contextLimit`).
                                let slotObj = try backend.sessionSlot(sid)
                                if st.generated.count + 1 < st.job.maxTokens,
                                    slotObj.processedTokens + 2 <= backend.state.contextLimit
                                {
                                    nextContinueMask |= (1 << sid)
                                }
                            }
                            let prefillDueNext = !prefillingIDs.isEmpty
                                && (decodeStepsSincePrefill + 1 >= interleaveDecodeSteps)
                            let slotLimitNow = max(1, min(NanoSessionSlot.maxSlots, backend.sessionSlotCount))
                            var hasPendingAdmit = false
                            if activeSlots.count < slotLimitNow {
                                condition.lock()
                                hasPendingAdmit = !pendingQueue.isEmpty
                                condition.unlock()
                            }
                            let pendingFlag: UInt8 = (hasPendingAdmit || prefillDueNext || !initialSampleIDs.isEmpty) ? 1 : 0
                            localTrailer = Mistral5NanoServeControl.NextStepContinuation(
                                continueMask: nextContinueMask,
                                cancelMask: curCancel,
                                pendingAdmitFlag: pendingFlag
                            )
                        } else {
                            localTrailer = nil
                        }

                        let stepRes = try backend.stepMultiSessionDecodeWithContinuation(
                            activeSlots: decodingIDs,
                            inputTokens: curTokens,
                            stepIndices: curSteps,
                            cancelMask: curCancel,
                            localContinuation: localTrailer
                        )
                        let sampled = stepRes.tokens
                        decodeStepsSincePrefill += 1

                        var anyFinishedOrStopped = false
                        for (lane, sid) in decodingIDs.enumerated() {
                            guard let st = activeSlots[sid] else {
                                anyFinishedOrStopped = true
                                continue
                            }
                            guard let tok = sampled[lane] else {
                                finishSlot(sid, stopped: false, cancelled: true)
                                anyFinishedOrStopped = true
                                continue
                            }
                            epochDecodeTokens += 1
                            liveMetrics.decodeProgress(generated: epochDecodeTokens)
                            if tok == st.job.eosID {
                                finishSlot(sid, stopped: true, cancelled: false)
                                anyFinishedOrStopped = true
                            } else {
                                st.generated.append(tok)
                                st.currentInputToken = tok
                                st.stepIndex += 1
                                curTokens[lane] = tok
                                curSteps[lane] = st.stepIndex
                                let slotRef = try backend.sessionSlot(sid)
                                st.job.asyncEmitter.enqueue(
                                    token: tok,
                                    logprob: slotRef.lastTokenLogprob,
                                    topLogprobs: slotRef.lastTopLogprobs
                                )
                                if st.generated.count >= st.job.maxTokens {
                                    finishSlot(sid, stopped: false, cancelled: false)
                                    anyFinishedOrStopped = true
                                }
                            }
                        }

                        guard trailerCapable,
                            !anyFinishedOrStopped,
                            stepRes.continuation.canAdvanceSteadyState(expectedActiveMask: expectedMask)
                        else {
                            break
                        }

                        // Re-sample per-slot disconnect cancellation right before step `t + 1` so if a client disconnects
                        // mid-burst, step `t + 1`'s piggybacked `cancelMask` cancels that slot in 4-rank lockstep!
                        curCancel = 0
                        for sid in decodingIDs {
                            guard let st = activeSlots[sid] else { continue }
                            if st.job.shouldCancel() || st.job.asyncEmitter.hasWriteFailure {
                                curCancel |= (1 << sid)
                            }
                        }
                    }
                }
            } catch {
                for sid in decodingIDs {
                    finishSlot(sid, stopped: false, cancelled: false, failure: error)
                }
            }
        }
    }
}

/// Mistral `ttdd serve` path. Rank 0 hosts the OpenAI HTTP server; ranks 1-3
/// wait on request-control broadcasts and run the same batch generation.
public enum Mistral5NanoServeCommand {
    private static func recordSub(_ cache: TTDDCacheStore, kind: TTDDCacheKind, sub: String, hit: Bool) {
        if hit {
            cache.recordHit(kind)
        } else {
            cache.recordMiss(kind)
        }
        cache.recordSubKind(sub, kind: kind, hit: hit)
    }

    internal static let chatPrefix = "MISTRAL_CHAT_WIRE_V1:"

    internal static func resolvedExecutablePath() -> String? {
        var size: UInt32 = 0
        _ = _NSGetExecutablePath(nil, &size)
        if size > 0 {
            var buffer = [CChar](repeating: 0, count: Int(size))
            if _NSGetExecutablePath(&buffer, &size) == 0 {
                let bytes = buffer.prefix { $0 != 0 }.map { UInt8(bitPattern: $0) }
                let resolved = URL(fileURLWithPath: String(decoding: bytes, as: UTF8.self))
                    .resolvingSymlinksInPath().path
                if !resolved.isEmpty {
                    return resolved
                }
            }
        }
        guard let arg0 = ProcessInfo.processInfo.arguments.first, !arg0.isEmpty else {
            return nil
        }
        return URL(fileURLWithPath: arg0).resolvingSymlinksInPath().path
    }

    internal static func executableBinaryTag(atPath path: String?) -> String {
        guard let path, !path.isEmpty else { return "unknown" }
        let fd = Darwin.open(path, O_RDONLY | O_CLOEXEC)
        if fd >= 0 {
            defer { _ = Darwin.close(fd) }
            var hasher = SHA256()
            var buffer = [UInt8](repeating: 0, count: 256 * 1024)
            var failed = false
            var totalBytes = 0
            while true {
                let n = buffer.withUnsafeMutableBytes { raw -> Int in
                    guard let base = raw.baseAddress else { return -1 }
                    return Darwin.read(fd, base, raw.count)
                }
                if n > 0 {
                    totalBytes += n
                    buffer.withUnsafeBytes { raw in
                        hasher.update(
                            bufferPointer: UnsafeRawBufferPointer(rebasing: raw.prefix(n)))
                    }
                } else if n == 0 {
                    break
                } else if errno == EINTR {
                    continue
                } else {
                    failed = true
                    break
                }
            }
            if !failed, totalBytes > 0 {
                let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
                return "sha256-" + hex
            }
        }
        let executableAttributes = try? FileManager.default.attributesOfItem(atPath: path)
        let executableSize = (executableAttributes?[.size] as? NSNumber)?.int64Value ?? 0
        let executableMTime = (executableAttributes?[.modificationDate] as? Date)
            .map { Int($0.timeIntervalSince1970) } ?? 0
        guard executableSize > 0 || executableMTime > 0 else { return "unknown" }
        return "\(executableSize)-\(executableMTime)"
    }

    internal static func configureCacheIdentity(
        rank: Rank,
        worldSize: Int = 4,
        reader: Mistral5NanoPackageReader,
        tokenizer: Mistral5NanoTokenizer,
        templateTag: String,
        executablePath: String? = nil
    ) {
        setenv("TTDD_CACHE_RANK", "\(rank.rawValue)", 1)
        setenv("TTDD_CACHE_WORLD_SIZE", "\(worldSize)", 1)
        let binaryPath = executablePath ?? resolvedExecutablePath()
        TTDDCacheKey.configureRuntimeIdentity(
            modelManifestHash: reader.manifestDigest,
            binaryTag: executableBinaryTag(atPath: binaryPath),
            tokenizerTag: "tekken-\(tokenizer.vocabularySize)-\(tokenizer.specialTokenCount)-"
                + String(tokenizer.tokenizerDigest.prefix(16)),
            templateTag: templateTag)
    }

    internal static func exactResponseCacheKey(
        promptIDs: [Int],
        maxTokens: Int,
        serviceSampling: Mistral5NanoServeSampling,
        requestedSampling: SamplingConfiguration,
        constraintSHA256: String? = nil
    ) -> String {
        let seed: UInt64 = serviceSampling.temperature == 0 ? 0 : serviceSampling.seed
        let sortedBias = requestedSampling.logitBias
            .sorted { $0.key < $1.key }
            .map { "\($0.key)=\($0.value.bitPattern)" }
            .joined(separator: ",")
        let grammarTag = (constraintSHA256 ?? "").isEmpty ? "none" : (constraintSHA256 ?? "none")
        return TTDDCacheKey.sha256Hex(
            "resp-v2|\(TTDDCacheKey.fingerprint())|"
                + "\(promptIDs.map(String.init).joined(separator: ","))|"
                + "max=\(maxTokens)|t=\(serviceSampling.temperature.bitPattern)|"
                + "k=\(serviceSampling.topK ?? -1)|p=\(serviceSampling.topP.bitPattern)|"
                + "m=\(serviceSampling.minP.bitPattern)|s=\(seed)|"
                + "pp=\(requestedSampling.presencePenalty.bitPattern)|"
                + "fp=\(requestedSampling.frequencyPenalty.bitPattern)|"
                + "rp=\(requestedSampling.repetitionPenalty.bitPattern)|"
                + "lb=[\(sortedBias)]|g=\(grammarTag)")
    }

    public static func run(options: ServeOptions) async throws {
        AppleSiliconThreading.configureProcessThreading()
        let usePinnedInferenceThread =
            ProcessInfo.processInfo.environment["TTDD_SERVE_PINNED_THREAD"] != "0"
        let inferenceWorker: PinnedSerialWorker? =
            usePinnedInferenceThread
            ? PinnedSerialWorker(
                label: "ttdd.nano.r\(options.rank.rawValue).inference",
                affinityTag: 1,
                spinMicroseconds: 0
            )
            : nil
        defer { inferenceWorker?.shutdown() }

        @inline(__always)
        func runOnInferenceThread<T>(_ body: () throws -> T) throws -> T {
            if let inferenceWorker {
                return try inferenceWorker.sync(body)
            }
            return try body()
        }

        let servingPath = options.mistralServingPath
        let useLegacySingle = ProcessInfo.processInfo.environment["TTDD_NANO_LEGACY_ENGINE"] == "1"
        let pathLabel: String
        switch servingPath {
        case .continuousFour:
            pathLabel = "four-session continuous batching on Qwen-residency unified engine (D in 1..4; zero-swap)"
        case .parallelEight:
            pathLabel = "eight-parallel sessions (legacy batch scheduler)"
        case .singleStream:
            pathLabel = useLegacySingle
                ? "single-stream legacy (deprecated)"
                : "single-stream Qwen-residency unified engine (default; zero-swap)"
        case .continuousSixteen:
            throw RunModelCLIError.invalidOptionValue(
                "--mistral-serving", "V2 engine unavailable; refusing the v1 four-slot scheduler")
        }
        FileHandle.standardError.write(Data(
            "TTDD Mistral 5 Nano serving path: \(pathLabel)\n".utf8))
        let packageRoot = options.packagesDirectory
        let reader: Mistral5NanoPackageReader = try autoreleasepool {
            try Mistral5NanoPackageReader(
                rootDirectory: packageRoot, rank: Int(options.rank.rawValue))
        }
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
            setenv("TTDD_RING_FP16_ANY", "1", 1)
        }
        let digest = Digest.sha256(Data("TTDD-Mistral5Nano-run-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: options.rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 4 * 1024 * 1024,
            timeoutSeconds: max(
                options.timeoutSeconds > 0
                    ? Int(options.timeoutSeconds.rounded(.up)) : 300,
                4_000_000),
            forceFP32Wire: false)
        defer { ring.close() }
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let context = try MetalContext()
        // Load the compact (~6 MiB) tokenizer on every rank so all ranks register the
        // identical runtime-measured TTDD system-prompt token milestone before serving.
        let tokenizer: Mistral5NanoTokenizer = try autoreleasepool {
            try Mistral5NanoTokenizer(reader: reader)
        }
        Self.configureCacheIdentity(
            rank: options.rank,
            worldSize: 4,
            reader: reader,
            tokenizer: tokenizer,
            templateTag: "mistral-chat-wire-v1"
        )

        // Default single-stream serving uses ONE persistent `NanoDistributedBackend` (Qwen residency:
        // single trunkSlab + SynchronizedGlobalExpertCache + POSIXExpertVictimCache + F_NOCACHE NVMeSliceReader
        // + F_NOCACHE SSD DCP KV with 4,096-row hot ring). Zero full-package load, zero per-request model churn!
        let unifiedBackend: NanoDistributedBackend?
        let batchModel: Mistral5NanoBatch64Model?
        let cache: Mistral5NanoExpertRecordCache?
        let singleModel: Mistral5NanoModel?
        if (servingPath == .singleStream || servingPath == .continuousFour) && !useLegacySingle {
            unifiedBackend = try NanoDistributedBackend(
                reader: reader,
                collectives: collectives,
                context: context,
                contextLimit: min(Mistral5NanoModelGeometry.contextLength, options.maxContextLength),
                enableMultiSessionSlots: servingPath == .continuousFour
            )
            batchModel = nil
            cache = nil
            singleModel = nil
        } else {
            unifiedBackend = nil
            if ProcessInfo.processInfo.environment["MISTRAL5NANO_MMAP_WEIGHTS"] == nil {
                setenv("MISTRAL5NANO_MMAP_WEIGHTS", "1", 1)
            }
            let loader = Mistral5NanoModelLoader(reader: reader)
            let topLevel = try loader.loadTopLevel(rank: Int(options.rank.rawValue))
            let blockWeights = try loader.loadAllBlocks(geometry: geometry)
            let requestedCacheSlots = max(1, Int(ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_SERVE_CACHE_SLOTS"] ?? "64") ?? 64)
            let legacyCache = Mistral5NanoExpertRecordCache(capacityPerBlock: requestedCacheSlots) { block, expert in
                try reader.readExpertRecord(kind: .routed, block: block, expert: expert)
            }
            cache = legacyCache
            if servingPath == .parallelEight {
                batchModel = try Mistral5NanoBatch64Model(
                    blocks: geometry.blocks, weights: blockWeights,
                    topLevel: topLevel, collectives: collectives,
                    sequenceCount: 8, context: context,
                    expertRecordAt: { block, expert in
                        try legacyCache.record(block: block, expert: expert)
                    }, resetExpertCache: { legacyCache.clear() })
                singleModel = nil
            } else {
                batchModel = nil
                singleModel = try Mistral5NanoModel(
                    blocks: geometry.blocks, weights: blockWeights,
                    topLevel: topLevel, collectives: collectives,
                    context: context,
                    contextLimit: min(Mistral5NanoModelGeometry.contextLength, options.maxContextLength),
                    expertRecordAt: { block, expert in
                        try legacyCache.record(block: block, expert: expert)
                    })
            }
        }
        let control = Mistral5NanoServeControl(
            transport: ring, rank: Int(options.rank.rawValue))
        _ = try collectives.allReduce([0], layer: 0, phase: .attention)
        let metricsDirectory: URL = if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"],
            !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        }
        let liveMetrics = TTDDLiveMetrics(
            rank: Int(options.rank.rawValue), directory: metricsDirectory)
        liveMetrics.setModel("mistral-5-nano")
        if options.rank.rawValue != 0 {
            try runOnInferenceThread {
                if servingPath == .continuousFour, let backend = unifiedBackend {
                    try MistralContinuousFourScheduler.runWorkerLoop(
                        backend: backend,
                        control: control,
                        liveMetrics: liveMetrics
                    )
                    return
                }
                while true {
                    guard let request = try control.broadcast(request: nil) else {
                        return
                    }
                    do {
                        if let backend = unifiedBackend {
                            _ = try generateUnifiedSingle(
                                request: request,
                                backend: backend,
                                control: control,
                                liveMetrics: liveMetrics
                            )
                        } else if servingPath == .parallelEight, let bModel = batchModel, let lCache = cache {
                            _ = try generateBatch(
                                request: request, model: bModel,
                                collectives: collectives, cache: lCache,
                                liveMetrics: liveMetrics)
                        } else if let sModel = singleModel, let lCache = cache {
                            _ = try generateSingle(
                                request: request, model: sModel,
                                cache: lCache, liveMetrics: liveMetrics)
                        }
                    } catch is NanoGenerationControlError {
                        continue
                    } catch {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_SERVE_WORKER_ERROR \(error)\n".utf8))
                        throw error
                    }
                }
            }
            return
        }
        var scheduler: MistralServeScheduler?
        var continuousScheduler: MistralContinuousFourScheduler?
        if servingPath == .continuousFour, let backend = unifiedBackend {
            let cont = MistralContinuousFourScheduler(
                backend: backend,
                control: control,
                liveMetrics: liveMetrics
            )
            cont.start(on: inferenceWorker)
            continuousScheduler = cont
        } else if servingPath == .parallelEight, let bModel = batchModel, let lCache = cache {
            let parallelScheduler = MistralServeScheduler(
                model: bModel, collectives: collectives, cache: lCache,
                control: control, liveMetrics: liveMetrics)
            parallelScheduler.start()
            scheduler = parallelScheduler
        }
        let lazyGrammarLock = NSLock()
        nonisolated(unsafe) var cachedGrammarEngine: XGrammarConstraintEngine?
        nonisolated(unsafe) var grammarInitAttempted = false
        let eagerGrammar = ProcessInfo.processInfo.environment["TTDD_EAGER_XGRAMMAR"] == "1"
        func resolveGrammarEngineIfNeeded() -> XGrammarConstraintEngine? {
            guard unifiedBackend != nil, scheduler == nil else { return nil }
            lazyGrammarLock.lock()
            defer { lazyGrammarLock.unlock() }
            if !grammarInitAttempted {
                grammarInitAttempted = true
                do {
                    cachedGrammarEngine = try autoreleasepool {
                        try XGrammarConstraintEngine(
                            tokenizer: tokenizer,
                            vocabularySize: Mistral5NanoModelGeometry.vocabularySize,
                            stopTokenIDs: [tokenizer.eosID],
                            toolCallFormat: .mistralJSON)
                    }
                } catch {
                    cachedGrammarEngine = nil
                    FileHandle.standardError.write(
                        Data("constraint grammar engine unavailable: \(error)\n".utf8))
                }
            }
            return cachedGrammarEngine
        }
        if eagerGrammar {
            _ = resolveGrammarEngineIfNeeded()
        }
        let visionAvailable = Mistral5NanoVisionEncoder.isAvailable(
            in: options.packagesDirectory)
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: visionAvailable, video: visionAvailable, pdf: visionAvailable,
                tools: true, reasoning: true,
                reasoningEfforts: Mistral5NanoSamplingPolicy.canonicalReasoningEfforts,
                temperature: true,
                contextWindow: min(
                    Mistral5NanoModelGeometry.contextLength,
                    options.maxContextLength)),
            readinessCheck: { true },
            chatPromptFormatter: { messages, templateOptions in
                do {
                    return try encodeChatPrompt(
                        messages: messages, options: templateOptions)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_FORMAT_ERROR \(error)\n".utf8))
                    throw error
                }
            },
            applySampling: { configuration in
                MistralServeSamplingTLS.set(configuration)
            },
            generateTextWithEvents: { prompt, attachments, maxTokens, emit in
                let cancellation = OpenAIGenerationCancellation.current
                if cancellation?.isCancelled == true {
                    throw OpenAIServerError.cancelled
                }
                // Do NOT invoke `ring.abort()` on HTTP client disconnect: `ring.abort()` closes the
                // persistent 4-node L2 BPF ring for the lifetime of the server. Instead, cooperative
                // lockstep cancellation stops all 4 ranks together at the next prefill chunk / decode
                // token boundary while keeping the ring, prefix cache, and L1/L2 expert caches intact.
                if !attachments.isEmpty && unifiedBackend == nil {
                    throw OpenAIServerError.invalidRequest(
                        "media inputs require unified Mistral serving")
                }
                var mediaExpansions: [[Int]] = []
                var mediaRows: [Float] = []
                var allMediaEmbeddingsHitCache = true
                if !attachments.isEmpty {
                    do {
                        let encoded = try autoreleasepool {
                            try encodeMediaAttachments(
                                attachments, packagesRoot: options.packagesDirectory,
                                tokenizer: tokenizer)
                        }
                        mediaExpansions = encoded.expansions
                        mediaRows = encoded.rows
                        allMediaEmbeddingsHitCache = encoded.allCached
                    } catch {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_SERVE_MEDIA_ERROR \(error)\n".utf8))
                        throw OpenAIServerError.invalidRequest(
                            "invalid or unsupported media input")
                    }
                }
                var promptIDs: [Int]
                var promptMilestones: [Int]
                do {
                    let detailed = try tokenizePromptDetailed(
                        prompt, tokenizer: tokenizer,
                        mediaExpansions: attachments.isEmpty ? nil : mediaExpansions)
                    promptIDs = detailed.tokens
                    promptMilestones = detailed.milestones
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_TOKENIZE_ERROR \(error)\n".utf8))
                    throw OpenAIServerError.invalidRequest(
                        "invalid Mistral prompt")
                }
                let mediaTokenCount = promptIDs.reduce(0) {
                    $0 + (Mistral5NanoVisionEncoder.isImagePlaceholderToken($1) ? 1 : 0)
                }
                let mediaRowsOrNil: [Float]? = attachments.isEmpty ? nil : mediaRows
                if let mediaRowsOrNil,
                    mediaRowsOrNil.count
                        != mediaTokenCount * Mistral5NanoVisionEncoder.textHiddenSize
                {
                    throw OpenAIServerError.invalidRequest(
                        "media placeholder count does not match encoded image rows")
                }
                if let replayPath = ProcessInfo.processInfo.environment[
                    "MISTRAL_SERVE_REPLAY_PROMPT_IDS_FILE"],
                    !replayPath.isEmpty
                {
                    let data = try Data(contentsOf: URL(fileURLWithPath: replayPath))
                    guard let object = try? JSONSerialization.jsonObject(with: data)
                        as? [String: Any],
                        let ids = object["promptIDs"] as? [Int]
                    else {
                        throw OpenAIServerError.invalidRequest(
                            "invalid replay prompt fixture")
                    }
                    promptIDs = ids
                    promptMilestones = []
                }
                guard !promptIDs.isEmpty else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt produced no tokens")
                }
                let limit = min(
                    maxTokens,
                    max(0, options.maxContextLength - promptIDs.count))
                guard limit > 0 else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt plus max tokens exceeds context")
                }
                let sampling = MistralServeSamplingTLS.current()
                if scheduler != nil || unifiedBackend == nil {
                    guard !sampling.captureLogprobs else {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_SERVE_SAMPLING_UNSUPPORTED captureLogprobs=true (requires unified single-stream)\n".utf8))
                        throw OpenAIServerError.invalidRequest(
                            "logprobs requires single-stream Mistral serving")
                    }
                }
                let activeConstraint = MistralServeConstraintTLS.current()
                let preparedConstraint: PreparedTokenConstraint?
                if let activeConstraint, let grammarEngine = resolveGrammarEngineIfNeeded() {
                    preparedConstraint = try grammarEngine.prepare(activeConstraint)
                } else {
                    preparedConstraint = nil
                }
                // Mistral serving keeps the recommended sampling fixed. Client
                // overrides are intentionally ignored internally; only the seed
                // and logprob capture flags are carried through.
                let diagnosticGreedy = ProcessInfo.processInfo.environment[
                    "MISTRAL_SERVE_DIAGNOSTIC_GREEDY"] == "1"
                let policyTemperature = Mistral5NanoSamplingPolicy.temperature
                let policyTopP = Mistral5NanoSamplingPolicy.topP
                let policyMinP = Mistral5NanoSamplingPolicy.minP
                let serviceSampling = Mistral5NanoServeSampling(
                    temperature: diagnosticGreedy ? 0 : policyTemperature,
                    topK: Mistral5NanoSamplingPolicy.topK,
                    topP: diagnosticGreedy ? 1.0 : policyTopP,
                    minP: diagnosticGreedy ? 0 : policyMinP,
                    seed: sampling.seed,
                    captureLogprobs: sampling.captureLogprobs,
                    topLogprobs: sampling.topLogprobs)
                if !diagnosticGreedy && (sampling.temperature != policyTemperature
                    || sampling.topP != policyTopP || sampling.minP != policyMinP
                    || sampling.topK != 0 || sampling.presencePenalty != 0
                    || sampling.repetitionPenalty != 1 || sampling.frequencyPenalty != 0
                    || !sampling.logitBias.isEmpty)
                {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_SAMPLING_FIXED requested temp=\(sampling.temperature) topP=\(sampling.topP) topK=\(sampling.topK) minP=\(sampling.minP); enforced temp=1.0 topP=1.0 topK=nil minP=0.005\n".utf8))
                }
                var cacheReadTokens = 0
                var cacheWriteTokens = 0
                let allowPrefixCache = MistralServePromptCacheTLS.current()
                    && !PromptCacheInMemoryTLS.current()
                var promptMilestoneSpecs: [MistralServePrefixMilestone] = []
                if allowPrefixCache {
                    var specs: [MistralServePrefixMilestone] = []
                    var seenPositions = Set<Int>()
                    let defaultTTL = MistralServePromptCacheTTLTLS.current()
                    let milestoneLimit = NanoDistributedBackend.maxSelfContainedSnapshotTokens
                    var staticSpecs: [MistralServePrefixMilestone] = []
                    for position in promptMilestones
                    where position > 0 && position < promptIDs.count
                        && position <= milestoneLimit
                        && seenPositions.insert(position).inserted
                    {
                        staticSpecs.append(
                            MistralServePrefixMilestone(
                                position: position, ttlSeconds: defaultTTL))
                    }
                    var breakpointSpecs: [MistralServePrefixMilestone] = []
                    let breakpointPositions = MistralServePromptCacheBreakpointsTLS.currentPositions()
                    let breakpointTTLs = MistralServePromptCacheBreakpointsTLS.currentTTLs()
                    for (index, position) in breakpointPositions.enumerated()
                    where position > 0 && position < promptIDs.count
                        && position <= milestoneLimit {
                        let ttl: Double?
                        if let breakpointTTLs, index < breakpointTTLs.count {
                            ttl = breakpointTTLs[index] ?? defaultTTL
                        } else {
                            ttl = defaultTTL
                        }
                        staticSpecs.removeAll { $0.position == position }
                        breakpointSpecs.removeAll { $0.position == position }
                        if staticSpecs.contains(where: { abs($0.position - position) < 64 })
                            || breakpointSpecs.contains(where: { abs($0.position - position) < 64 })
                        {
                            continue
                        }
                        breakpointSpecs.append(
                            MistralServePrefixMilestone(position: position, ttlSeconds: ttl))
                    }
                    // Prefer later client breakpoints (largest saved prefill) while retaining the
                    // static system/tools milestone; cap at the 4-slot control header limit.
                    let latestBreakpoints = breakpointSpecs
                        .sorted { $0.position > $1.position }
                        .prefix(max(0, 4 - min(staticSpecs.count, 1)))
                    specs = staticSpecs + Array(latestBreakpoints)
                    specs.sort { $0.position < $1.position }
                    promptMilestoneSpecs = Array(specs.prefix(4))
                }
                let responseCache = TTDDCacheStore.shared
                let responseCacheStochastic = ProcessInfo.processInfo.environment[
                    "TTDD_RESPONSE_CACHE_STOCHASTIC"] == "1"
                let responseCacheEnabled = ProcessInfo.processInfo.environment[
                    "TTDD_RESPONSE_CACHE"] != "0"
                let constraintKeyClean = (activeConstraint == nil)
                    || (preparedConstraint != nil && !(preparedConstraint?.constraintSHA256 ?? "").isEmpty)
                // Re-enable `.exactResponse` on multimodal requests when all media embeddings hit `.visionEmbedding`
                // (`allMediaEmbeddingsHitCache`, `V3-IDEA-71`), since `promptIDs` now carries synthetic media-digest
                // placeholder tokens that uniquely identify the exact attachment content!
                let responseCacheEligible = responseCacheEnabled
                    && (attachments.isEmpty || allMediaEmbeddingsHitCache)
                    && constraintKeyClean && !serviceSampling.captureLogprobs
                    && (serviceSampling.temperature == 0 || responseCacheStochastic)
                let responseCacheKey: String? = responseCacheEligible
                    ? Self.exactResponseCacheKey(
                        promptIDs: promptIDs,
                        maxTokens: limit,
                        serviceSampling: serviceSampling,
                        requestedSampling: sampling,
                        constraintSHA256: preparedConstraint?.constraintSHA256)
                    : nil
                var ownsResponseCacheFlight = false
                defer {
                    if ownsResponseCacheFlight, let key = responseCacheKey {
                        MistralResponseCacheFlight.shared.finish(key)
                    }
                }
                if let responseCacheKey {
                    while true {
                        if let data = responseCache.fetchData(.exactResponse, key: responseCacheKey) {
                            if let cached = try? PropertyListDecoder().decode(
                                MistralCachedResponse.self, from: data)
                            {
                                responseCache.recordHit(.exactResponse)
                                let finalText = try decodeGeneratedForRouter(
                                    ids: cached.tokens, tokenizer: tokenizer, final: true)
                                if !finalText.isEmpty {
                                    try emit(OpenAIGeneratedDelta(text: finalText))
                                }
                                // Exact-response replay performs no KV prefill: never replay historical
                                // cache-write/cache-read counters into API usage or the billing ledger.
                                return OpenAIGenerationResult(
                                    text: finalText,
                                    promptTokens: promptIDs.count,
                                    completionTokens: cached.tokens.count,
                                    finishReason: cached.stopped ? .stop : .length,
                                    tokenLogprobs: nil,
                                    cacheReadTokens: 0,
                                    cacheWriteTokens: 0)
                            }
                            responseCache.discard(.exactResponse, key: responseCacheKey)
                        }
                        // Single-flight identical misses: only the flight owner records one logical
                        // miss; concurrent waiters block and then replay as hits once stored.
                        if MistralResponseCacheFlight.shared.claim(responseCacheKey) {
                            ownsResponseCacheFlight = true
                            responseCache.recordMiss(.exactResponse)
                            break
                        }
                        // Owner completed while we waited; loop re-checks the stored response. If
                        // the owner failed to store, the next iteration claims ownership and computes.
                    }
                }
                let output: (tokens: [Int], stopped: Bool)
                var streamedSingle = false
                var collectedLogprobs: [OpenAITokenLogprob] = []
                if let continuousScheduler {
                    let captureRequest = Mistral5NanoServeRequest(
                        requestID: 1, prompts: [promptIDs], maxTokens: [limit],
                        samplings: [serviceSampling],
                        eosID: tokenizer.eosID,
                        allowPrefixCache: allowPrefixCache,
                        constraintActive: preparedConstraint != nil)
                    capturePromptIfRequested(promptIDs: promptIDs, request: captureRequest)
                    let asyncEmitter = MistralAsyncSSEEmitter(tokenizer: tokenizer, emit: emit)
                    let contRes = try continuousScheduler.submit(
                        job: MistralContinuousJob(
                            prompt: promptIDs,
                            mediaRows: mediaRowsOrNil,
                            maxTokens: limit,
                            sampling: serviceSampling,
                            eosID: tokenizer.eosID,
                            allowPrefixCache: allowPrefixCache,
                            preparedConstraint: preparedConstraint,
                            prefixMilestones: promptMilestoneSpecs,
                            asyncEmitter: asyncEmitter,
                            shouldCancel: { cancellation?.isCancelled == true }
                        ))
                    output = (tokens: contRes.tokens, stopped: contRes.stopped)
                    collectedLogprobs = contRes.logprobs
                    cacheReadTokens = contRes.cacheReadTokens
                    cacheWriteTokens = contRes.cacheWriteTokens
                    streamedSingle = true
                } else if let scheduler {
                    let captureRequest = Mistral5NanoServeRequest(
                        requestID: 1, prompts: [promptIDs], maxTokens: [limit],
                        samplings: [serviceSampling],
                        eosID: tokenizer.eosID)
                    capturePromptIfRequested(
                        promptIDs: promptIDs, request: captureRequest)
                    output = try scheduler.submit(
                        prompt: promptIDs, maxTokens: limit,
                        sampling: serviceSampling, eosID: tokenizer.eosID)
                } else {
                    let request = Mistral5NanoServeRequest(
                        requestID: 1, prompts: [promptIDs], maxTokens: [limit],
                        samplings: [serviceSampling],
                        eosID: tokenizer.eosID,
                        allowPrefixCache: allowPrefixCache,
                        constraintActive: preparedConstraint != nil,
                        prefixMilestones: promptMilestoneSpecs.isEmpty
                            ? [] : [promptMilestoneSpecs])
                    capturePromptIfRequested(
                        promptIDs: promptIDs, request: request)
                    let useAsyncSSE = ProcessInfo.processInfo.environment[
                        "TTDD_NANO_ASYNC_SSE"] != "0"
                    let asyncEmitter: MistralAsyncSSEEmitter? =
                        (unifiedBackend != nil && useAsyncSSE)
                        ? MistralAsyncSSEEmitter(tokenizer: tokenizer, emit: emit)
                        : nil
                    let streamEmitter = MistralServeStreamEmitter(
                        tokenizer: tokenizer)
                    do {
                        output = try runOnInferenceThread {
                            _ = try control.broadcast(request: request)
                            if let backend = unifiedBackend {
                                let unifiedOut = try generateUnifiedSingle(
                                    request: request,
                                    backend: backend,
                                    control: control,
                                    liveMetrics: liveMetrics,
                                    preparedConstraint: preparedConstraint,
                                    mediaRows: mediaRowsOrNil,
                                    shouldCancel: {
                                        (cancellation?.isCancelled == true)
                                            || (asyncEmitter?.hasWriteFailure == true)
                                    },
                                    onToken: { tokens, logprob, topLogprobs in
                                        if let asyncEmitter, let latest = tokens.last {
                                            asyncEmitter.enqueue(
                                                token: latest,
                                                logprob: logprob,
                                                topLogprobs: topLogprobs
                                            )
                                        } else {
                                            try streamEmitter.accept(
                                                tokens: tokens,
                                                logprob: logprob,
                                                topLogprobs: topLogprobs,
                                                emit: emit,
                                                record: { collectedLogprobs.append($0) })
                                        }
                                    }
                                )
                                cacheReadTokens = unifiedOut.cacheReadTokens
                                cacheWriteTokens = unifiedOut.cacheWriteTokens
                                return (tokens: unifiedOut.tokens, stopped: unifiedOut.stopped)
                            } else if let sModel = singleModel, let lCache = cache {
                                return try generateSingle(
                                    request: request, model: sModel,
                                    cache: lCache, liveMetrics: liveMetrics,
                                    onToken: { tokens in
                                        try streamEmitter.accept(
                                            tokens: tokens,
                                            logprob: nil,
                                            topLogprobs: [],
                                            emit: emit)
                                    })
                            } else {
                                throw MistralServeError.unsupported("no active Mistral serving model")
                            }
                        }
                    } catch is NanoGenerationControlError {
                        if let asyncEmitter {
                            _ = asyncEmitter.flushAndFinish()
                        }
                        throw OpenAIServerError.cancelled
                    }
                    if let asyncEmitter {
                        collectedLogprobs = asyncEmitter.flushAndFinish()
                    } else if streamEmitter.hasHeldBackTail {
                        try streamEmitter.finish(emit: emit)
                    }
                    streamedSingle = true
                }
                if ProcessInfo.processInfo.environment[
                    "MISTRAL_SERVE_TRACE_TOKENS"] == "1"
                {
                    let promptText = promptIDs.map(String.init).joined(separator: ",")
                    let generatedText = output.tokens.map(String.init)
                        .joined(separator: ",")
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_TRACE prompt=\(promptText) generated=\(generatedText) stopped=\(output.stopped)\n".utf8))
                }
                var emitted = ""
                for token in output.tokens where !streamedSingle {
                    let prefixIDs = output.tokens.prefix(while: { $0 != token })
                        .map { $0 }
                    _ = prefixIDs
                    let full = try decodeGeneratedForRouter(
                        ids: output.tokens, tokenizer: tokenizer, final: true)
                    let prefix = String(full.prefix(emitted.count))
                    if prefix == emitted {
                        let delta = String(full.dropFirst(emitted.count))
                        if !delta.isEmpty {
                            try emit(OpenAIGeneratedDelta(text: delta))
                            emitted = full
                        }
                    } else {
                        emitted = full
                    }
                    _ = token
                }
                let finalText = try decodeGeneratedForRouter(
                    ids: output.tokens, tokenizer: tokenizer, final: true)
                if let responseCacheKey {
                    let cached = MistralCachedResponse(
                        tokens: output.tokens, stopped: output.stopped,
                        cacheReadTokens: 0, cacheWriteTokens: 0)
                    let encoder = PropertyListEncoder()
                    encoder.outputFormat = .binary
                    if let data = try? encoder.encode(cached) {
                        responseCache.putData(
                            .exactResponse, key: responseCacheKey, data: data,
                            ttlSeconds: 7 * 24 * 3600, recordEntryMetrics: true)
                    }
                }
                return OpenAIGenerationResult(
                    text: finalText,
                    promptTokens: promptIDs.count,
                    completionTokens: output.tokens.count,
                    finishReason: output.stopped ? .stop : .length,
                    tokenLogprobs: sampling.captureLogprobs
                        ? collectedLogprobs : nil,
                    cacheReadTokens: cacheReadTokens,
                    cacheWriteTokens: cacheWriteTokens)
            },
            tokenizePrompt: { prompt in
                (try? tokenizePrompt(prompt, tokenizer: tokenizer)) ?? []
            },
            countPromptTokens: { prompt in
                (try? tokenizePrompt(prompt, tokenizer: tokenizer))?.count ?? 0
            },
            // Mistral's chat wire is a base64 payload; the tool-call prefix is
            // embedded in the wire payload and appended as tokens by tokenizePrompt.
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            systemPrompt: TTDDSystemPrompt.quantFinancePrompt,
            supportedReasoningEfforts: Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            promptFormatterHandlesAttachments: true,
            applyConstraint: { MistralServeConstraintTLS.set($0) },
            supportsTokenConstraints: unifiedBackend != nil && scheduler == nil,
            applyPromptCache: { MistralServePromptCacheTLS.set($0) },
            applyPromptCacheTTL: { MistralServePromptCacheTTLTLS.set($0) },
            applyPromptCacheBreakpoints: { MistralServePromptCacheBreakpointsTLS.setPositions($0) },
            applyPromptCacheBreakpointTTLs: { MistralServePromptCacheBreakpointsTLS.setTTLs($0) },
            serializeGeneration: servingPath == .singleStream,
            liveMetrics: liveMetrics)
        let server = try OpenAIURLService.makeServer(
            host: options.host, port: options.port,
            adapter: adapter, metricsDirectory: metricsDirectory,
            apiKey: options.apiKey, requireAuth: options.requireAuth).server
        print(
            "TTDD Mistral 5 Nano server listening on http://\(options.host):\(server.port) [\(pathLabel)]")
        fflush(stdout)
        try server.acceptConnections()
    }

    /// Decodes generated token IDs for `OpenAIClusterRouter`, translating:
    /// 1) Mistral's `[THINK]` / `[/THINK]` special tokens into `<think>` / `</think>` so
    ///    `QwenReasoningSplitter` routes chain-of-thought into `reasoning_content` /
    ///    `thinking_delta` / `reasoning_summary`, and
    /// 2) Mistral's native Tekken tool tokens (`[TOOL_CALLS]` / `[CALL_ID]` / `[ARGS]`) into
    ///    canonical `<tool_call>...</tool_call>` blocks (or `<tool_call>` JSON wrappers) so
    ///    `QwenToolCallParser` and `QwenStreamingToolCallParser` never lose tool calls when
    ///    the model emits native Tekken special tokens instead of literal `<tool_call>` text.
    internal static func decodeGeneratedForRouter(
        ids: [Int], tokenizer: Mistral5NanoTokenizer, final: Bool = true
    ) throws -> String {
        let thinkID = tokenizer.specialTokenID("[THINK]")
        let endThinkID = tokenizer.specialTokenID("[/THINK]")
        let toolCallsID = tokenizer.specialTokenID("[TOOL_CALLS]")
        let argsID = tokenizer.specialTokenID("[ARGS]")
        let callIDToken = tokenizer.specialTokenID("[CALL_ID]")
        guard thinkID != nil || endThinkID != nil || toolCallsID != nil
            || argsID != nil || callIDToken != nil
        else {
            return try tokenizer.decode(ids: ids, keepSpecialTokens: false)
        }

        var output = ""
        var index = 0
        var segmentStart = 0

        func flushPlain(upTo end: Int) throws {
            if end > segmentStart {
                output += try tokenizer.decode(
                    ids: Array(ids[segmentStart..<end]),
                    keepSpecialTokens: false
                )
            }
            segmentStart = end
        }

        while index < ids.count {
            let tok = ids[index]
            if tok == thinkID || tok == endThinkID {
                try flushPlain(upTo: index)
                output += (tok == thinkID) ? "<think>" : "</think>"
                index += 1
                segmentStart = index
                continue
            }
            if tok == toolCallsID {
                try flushPlain(upTo: index)
                let afterMarker = index + 1
                var scan = afterMarker
                var nextArgsIndex: Int?
                var nextCallIDIndex: Int?
                while scan < ids.count {
                    let candidate = ids[scan]
                    if candidate == thinkID || candidate == endThinkID || candidate == toolCallsID {
                        break
                    }
                    if candidate == callIDToken, nextCallIDIndex == nil {
                        nextCallIDIndex = scan
                    }
                    if candidate == argsID {
                        nextArgsIndex = scan
                        break
                    }
                    scan += 1
                }
                if let argsPos = nextArgsIndex {
                    let nameEnd = nextCallIDIndex ?? argsPos
                    let rawName = try tokenizer.decode(
                        ids: Array(ids[afterMarker..<nameEnd]),
                        keepSpecialTokens: false
                    ).trimmingCharacters(in: .whitespacesAndNewlines)
                    var argEnd = argsPos + 1
                    while argEnd < ids.count {
                        let candidate = ids[argEnd]
                        if candidate == toolCallsID || candidate == thinkID || candidate == endThinkID {
                            break
                        }
                        argEnd += 1
                    }
                    let rawArgs = try tokenizer.decode(
                        ids: Array(ids[(argsPos + 1)..<argEnd]),
                        keepSpecialTokens: false
                    )
                    let trimmedLead = rawArgs.drop(while: \.isWhitespace)
                    if !rawName.isEmpty,
                        let openBrace = trimmedLead.firstIndex(of: "{"),
                        openBrace == trimmedLead.startIndex
                    {
                        let argsSlice = String(trimmedLead)
                        if let closeBrace = QwenToolCallParser.matchingBrace(
                            in: argsSlice, from: argsSlice.startIndex)
                        {
                            let jsonArgs = String(argsSlice[argsSlice.startIndex...closeBrace])
                            let trailing = String(argsSlice[argsSlice.index(after: closeBrace)...])
                            let escapedName = (try? JSONEncoder().encode(rawName))
                                .flatMap { String(data: $0, encoding: .utf8) }
                                ?? "\"\(rawName)\""
                            output += "<tool_call>{\"name\":\(escapedName),\"arguments\":\(jsonArgs)}</tool_call>"
                            output += trailing
                        } else {
                            // Streaming in-progress native `[TOOL_CALLS]name[ARGS]{...`:
                            // emit `name{...` monotonically until the closing `}` arrives,
                            // or keep `<tool_call>`-compatible prefix!
                            // Wait: to keep `MistralServeStreamEmitter` prefix-monotonic across
                            // token-by-token calls, emit `<tool_call>{"name":"NAME","arguments":`
                            // right away as soon as `[ARGS]` arrives!
                            let escapedName = (try? JSONEncoder().encode(rawName))
                                .flatMap { String(data: $0, encoding: .utf8) }
                                ?? "\"\(rawName)\""
                            output += "<tool_call>{\"name\":\(escapedName),\"arguments\":\(argsSlice)"
                        }
                    } else if !rawName.isEmpty, trimmedLead.isEmpty {
                        let escapedName = (try? JSONEncoder().encode(rawName))
                            .flatMap { String(data: $0, encoding: .utf8) }
                            ?? "\"\(rawName)\""
                        output += "<tool_call>{\"name\":\(escapedName),\"arguments\":"
                    } else {
                        output += rawName + rawArgs
                    }
                    index = argEnd
                    segmentStart = index
                    continue
                } else {
                    // Either `[TOOL_CALLS][{"name":...}]` / `[TOOL_CALLS]{"name":...}` or
                    // `[TOOL_CALLS]name` still mid-stream before `[ARGS]` arrives.
                    let restText = try tokenizer.decode(
                        ids: Array(ids[afterMarker..<scan]),
                        keepSpecialTokens: false
                    )
                    let trimmed = restText.drop(while: \.isWhitespace)
                    if let first = trimmed.first, first == "[" || first == "{" {
                        let jsonCandidate = String(trimmed)
                        if let close = QwenToolCallParser.matchingJSONContainer(
                            in: jsonCandidate, from: jsonCandidate.startIndex)
                        {
                            let payload = String(jsonCandidate[jsonCandidate.startIndex...close])
                            let trailing = String(jsonCandidate[jsonCandidate.index(after: close)...])
                            output += "<tool_call>\(payload)</tool_call>" + trailing
                        } else {
                            output += "<tool_call>\(jsonCandidate)"
                        }
                        index = scan
                        segmentStart = index
                        continue
                    } else {
                        // Hold `[TOOL_CALLS]name` (and optional `[CALL_ID]...`) back during
                        // streaming (`final == false`) until `[ARGS]` or `{`/`[` arrives so the
                        // emitted prefix never rewrites once `[ARGS]` turns it into `<tool_call>{...}`!
                        // When `final == true` (or another special token terminated the segment),
                        // flush `restText` so no non-tool text or bare `NAME{...}` is ever lost.
                        if final || scan < ids.count {
                            output += restText
                        }
                        index = scan
                        segmentStart = index
                        continue
                    }
                }
            }
            if tok == callIDToken || tok == argsID {
                // Stray `[CALL_ID]` / `[ARGS]` without a preceding `[TOOL_CALLS]`: strip cleanly.
                try flushPlain(upTo: index)
                index += 1
                segmentStart = index
                continue
            }
            index += 1
        }
        try flushPlain(upTo: ids.count)
        return output
    }

    private static func mapReasoningEffort(_ options: ChatTemplateOptions) -> String {
        if options.enableThinking == false {
            return Mistral5NanoSamplingPolicy.defaultReasoningEffort
        }
        switch options.reasoningEffort?.lowercased() {
        case "low", nil:
            return Mistral5NanoSamplingPolicy.defaultReasoningEffort
        case "high":
            return Mistral5NanoSamplingPolicy.auditReasoningEffort
        case "max":
            return Mistral5NanoSamplingPolicy.maxReasoningEffort
        default:
            return Mistral5NanoSamplingPolicy.defaultReasoningEffort
        }
    }

    private static func renderToolInstructions(_ tools: [SendableJSON]?) -> String? {
        guard let tools, !tools.isEmpty else { return nil }
        let cache = TTDDCacheStore.shared
        var cacheKey: String?
        if cache.enabled,
            let canonical = try? JSONSerialization.data(
                withJSONObject: tools.map { $0.anyValue }, options: [.sortedKeys])
        {
            cacheKey = TTDDCacheKey.sha256Hex(
                "toolrender-v2|\(TTDDCacheKey.frontendFingerprint())|"
                    + canonical.base64EncodedString())
            if let cacheKey, let cached = MistralPromptRAMCache.shared.string(forKey: cacheKey) {
                recordSub(cache, kind: .toolCatalog, sub: "toolrender", hit: true)
                return cached
            }
            if let cacheKey, let data = cache.fetchData(.toolCatalog, key: cacheKey) {
                if let cached = String(data: data, encoding: .utf8) {
                    recordSub(cache, kind: .toolCatalog, sub: "toolrender", hit: true)
                    MistralPromptRAMCache.shared.setString(cached, forKey: cacheKey)
                    return cached
                }
                cache.discard(.toolCatalog, key: cacheKey)
                MistralPromptRAMCache.shared.removeString(forKey: cacheKey)
                recordSub(cache, kind: .toolCatalog, sub: "toolrender", hit: false)
            } else if cacheKey != nil {
                recordSub(cache, kind: .toolCatalog, sub: "toolrender", hit: false)
            }
        }
        let serializedTools = tools.compactMap { tool -> String? in
            guard let data = try? JSONSerialization.data(
                withJSONObject: tool.anyValue, options: [.sortedKeys]),
                let text = String(data: data, encoding: .utf8)
            else { return nil }
            return text
        }
        guard !serializedTools.isEmpty else { return nil }
        let rendered = """
        # Tools

        You may call one or more functions to assist with the user query.

        You are provided with function signatures within <tools></tools> XML tags:
        <tools>
        \(serializedTools.joined(separator: "\n"))
        </tools>

        For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
        <tool_call>
        {"name": <function-name>, "arguments": <args-json-object>}
        </tool_call>
        """
        if let cacheKey {
            MistralPromptRAMCache.shared.setString(rendered, forKey: cacheKey)
            cache.putData(
                .toolCatalog, key: cacheKey, data: Data(rendered.utf8),
                ttlSeconds: 7 * 24 * 3600, recordEntryMetrics: true)
        }
        return rendered
    }

    private static func appendWireBytes(_ bytes: [UInt8]?, to data: inout Data) {
        if let bytes {
            var length = UInt32(bytes.count).littleEndian
            withUnsafeBytes(of: &length) { data.append(contentsOf: $0) }
            data.append(contentsOf: bytes)
        } else {
            // Explicit nil sentinel distinct from an empty string/array.
            var sentinel = UInt32.max.littleEndian
            withUnsafeBytes(of: &sentinel) { data.append(contentsOf: $0) }
        }
    }

    private static func appendWireString(_ value: String?, to data: inout Data) {
        appendWireBytes(value.map { Array($0.utf8) }, to: &data)
    }

    private static func chatWireCacheKey(
        messages: [OpenAIChatMessage], options: ChatTemplateOptions
    ) -> String? {
        guard messages.allSatisfy({ $0.attachments.isEmpty }) else { return nil }
        var payload = Data()
        payload.append(contentsOf: "chatwire-v3|".utf8)
        appendWireString(TTDDCacheKey.frontendFingerprint(), to: &payload)
        appendWireString(mapReasoningEffort(options), to: &payload)
        payload.append(options.preserveThinking == false ? 0 : 1)
        appendWireString(options.toolCallPrefill, to: &payload)
        if let tools = options.tools {
            guard let data = try? JSONSerialization.data(
                withJSONObject: tools.map { $0.anyValue }, options: [.sortedKeys])
            else { return nil }
            appendWireBytes(Array(data), to: &payload)
        } else {
            appendWireBytes(nil, to: &payload)
        }
        var count = UInt32(messages.count).littleEndian
        withUnsafeBytes(of: &count) { payload.append(contentsOf: $0) }
        for message in messages {
            appendWireString(message.role, to: &payload)
            appendWireString(message.content, to: &payload)
            appendWireString(message.reasoningContent, to: &payload)
            if let toolCalls = message.toolCalls {
                guard let data = try? JSONSerialization.data(
                    withJSONObject: toolCalls.map { $0.anyValue }, options: [.sortedKeys])
                else { return nil }
                appendWireBytes(Array(data), to: &payload)
            } else {
                appendWireBytes(nil, to: &payload)
            }
            if let functionCall = message.functionCall {
                guard let data = try? JSONSerialization.data(
                    withJSONObject: functionCall.anyValue, options: [.sortedKeys])
                else { return nil }
                appendWireBytes(Array(data), to: &payload)
            } else {
                appendWireBytes(nil, to: &payload)
            }
            appendWireString(message.toolCallID, to: &payload)
        }
        return TTDDCacheKey.sha256Hex(payload)
    }

    internal static func encodeChatPrompt(
        messages: [OpenAIChatMessage],
        options: ChatTemplateOptions = ChatTemplateOptions()
    ) throws -> String {
        let cache = TTDDCacheStore.shared
        let ram = MistralPromptRAMCache.shared
        let cacheKey = cache.enabled ? chatWireCacheKey(messages: messages, options: options) : nil
        if let cacheKey {
            if let cached = ram.string(forKey: cacheKey) {
                recordSub(cache, kind: .tokenization, sub: "chatwire", hit: true)
                return cached
            }
            if let data = cache.fetchData(.tokenization, key: cacheKey) {
                if let cached = String(data: data, encoding: .utf8) {
                    recordSub(cache, kind: .tokenization, sub: "chatwire", hit: true)
                    ram.setString(cached, forKey: cacheKey)
                    return cached
                }
                cache.discard(.tokenization, key: cacheKey)
                ram.removeString(forKey: cacheKey)
                recordSub(cache, kind: .tokenization, sub: "chatwire", hit: false)
            } else {
                recordSub(cache, kind: .tokenization, sub: "chatwire", hit: false)
            }
        }
        var wire: [MistralServeChatMessage] = []
        let toolSystemBlock = renderToolInstructions(options.tools)
        var injectedToolsIntoSystem = false

        func appendCoalesced(role: String, content: String) {
            if let last = wire.last, last.role == role, role == "user" || role == "system" {
                let separator = last.content.isEmpty || content.isEmpty ? "" : "\n\n"
                wire[wire.count - 1] = MistralServeChatMessage(
                    role: role, content: last.content + separator + content)
            } else {
                wire.append(MistralServeChatMessage(role: role, content: content))
            }
        }

        for message in messages {
            let content = message.attachments.isEmpty
                ? message.content
                : replaceMediaMarkers(
                    in: message.content, attachmentCount: message.attachments.count)
            switch message.role {
            case "system", "developer":
                var sysText = content
                if !injectedToolsIntoSystem, let toolSystemBlock {
                    sysText = sysText.isEmpty ? toolSystemBlock : (sysText + "\n\n" + toolSystemBlock)
                    injectedToolsIntoSystem = true
                }
                appendCoalesced(role: "system", content: sysText)
            case "user":
                appendCoalesced(role: "user", content: content)
            case "tool", "function":
                let header = message.toolCallID.map { "id=\($0)" } ?? ""
                let wrapped = header.isEmpty
                    ? "<tool_response>\n\(content)\n</tool_response>"
                    : "<tool_response \(header)>\n\(content)\n</tool_response>"
                appendCoalesced(role: "user", content: wrapped)
            case "assistant":
                var parts: [String] = []
                if !content.isEmpty {
                    parts.append(content)
                }
                if let toolCalls = message.toolCalls, !toolCalls.isEmpty {
                    for call in toolCalls {
                        guard let obj = call.objectValue else { continue }
                        let fnObj = obj["function"]?.objectValue ?? obj
                        guard let name = fnObj["name"]?.stringValue, !name.isEmpty else {
                            continue
                        }
                        let argsAny: Any
                        if let rawArgs = fnObj["arguments"] {
                            if let argStr = rawArgs.stringValue,
                                let parsed = try? JSONSerialization.jsonObject(with: Data(argStr.utf8))
                            {
                                argsAny = parsed
                            } else {
                                argsAny = rawArgs.anyValue
                            }
                        } else {
                            argsAny = [String: Any]()
                        }
                        let payload: [String: Any] = [
                            "name": name,
                            "arguments": argsAny,
                        ]
                        if let jsonData = try? JSONSerialization.data(
                            withJSONObject: payload, options: [.sortedKeys]),
                            let jsonStr = String(data: jsonData, encoding: .utf8)
                        {
                            parts.append("<tool_call>\n\(jsonStr)\n</tool_call>")
                        }
                    }
                } else if let fnCall = message.functionCall, let fnObj = fnCall.objectValue,
                    let name = fnObj["name"]?.stringValue, !name.isEmpty
                {
                    let argsAny: Any
                    if let rawArgs = fnObj["arguments"] {
                        if let argStr = rawArgs.stringValue,
                            let parsed = try? JSONSerialization.jsonObject(with: Data(argStr.utf8))
                        {
                            argsAny = parsed
                        } else {
                            argsAny = rawArgs.anyValue
                        }
                    } else {
                        argsAny = [String: Any]()
                    }
                    let payload: [String: Any] = [
                        "name": name,
                        "arguments": argsAny,
                    ]
                    if let jsonData = try? JSONSerialization.data(
                        withJSONObject: payload, options: [.sortedKeys]),
                        let jsonStr = String(data: jsonData, encoding: .utf8)
                    {
                        parts.append("<tool_call>\n\(jsonStr)\n</tool_call>")
                    }
                }
                let reasoning = message.reasoningContent.flatMap {
                    $0.isEmpty ? nil : $0
                }
                wire.append(
                    MistralServeChatMessage(
                        role: "assistant", content: parts.joined(separator: "\n"),
                        reasoningContent: reasoning))
            default:
                throw MistralServeError.unsupported(
                    "unsupported Mistral chat role \(message.role)")
            }
        }
        if !injectedToolsIntoSystem, let toolSystemBlock {
            wire.insert(MistralServeChatMessage(role: "system", content: toolSystemBlock), at: 0)
        }
        let payload = MistralServeChatPayload(
            reasoningEffort: mapReasoningEffort(options),
            messages: wire,
            assistantPrefill: options.toolCallPrefill
        )
        let data = try JSONEncoder().encode(payload)
        let rendered = chatPrefix + data.base64EncodedString()
        if let cacheKey {
            ram.setString(rendered, forKey: cacheKey)
            cache.putData(
                .tokenization, key: cacheKey, data: Data(rendered.utf8),
                ttlSeconds: 7 * 24 * 3600, recordEntryMetrics: true)
        }
        return rendered
    }

    private static func capturePromptIfRequested(
        promptIDs: [Int], request: Mistral5NanoServeRequest
    ) {
        guard let path = ProcessInfo.processInfo.environment[
            "MISTRAL_SERVE_CAPTURE_PROMPT"], !path.isEmpty else { return }
        let payload: [String: Any] = [
            "model": "mistral-5-nano",
            "promptTokens": promptIDs.count,
            "promptIDs": promptIDs,
            "maxTokens": request.maxTokens,
            "samplings": request.samplings.map {
                [
                    "temperature": $0.temperature,
                    "topK": $0.topK ?? -1,
                    "topP": $0.topP,
                    "minP": $0.minP,
                    "seed": String($0.seed),
                ] as [String: Any]
            },
            "capturedAt": Date().timeIntervalSince1970,
        ]
        if let data = try? JSONSerialization.data(
            withJSONObject: payload, options: [.prettyPrinted, .sortedKeys])
        {
            try? data.write(to: URL(fileURLWithPath: path), options: [.atomic])
            FileHandle.standardError.write(Data(
                "MISTRAL_SERVE_CAPTURED promptTokens=\(promptIDs.count) path=\(path)\n".utf8))
        }
    }

    private static func replaceMediaMarkers(
        in content: String, attachmentCount: Int
    ) -> String {
        guard attachmentCount > 0 else { return content }
        let markers = [
            "<|vision_start|><|image_pad|><|vision_end|>",
            "<|vision_start|><|video_pad|><|vision_end|>",
        ]
        var remaining = content
        var output = ""
        var placed = 0
        while placed < attachmentCount {
            var earliest: Range<String.Index>?
            for marker in markers {
                guard let range = remaining.range(of: marker) else { continue }
                if let current = earliest {
                    if range.lowerBound < current.lowerBound { earliest = range }
                } else {
                    earliest = range
                }
            }
            guard let range = earliest else { break }
            output += remaining[..<range.lowerBound]
            output += Mistral5NanoTokenizer.contentPlaceholder
            remaining = String(remaining[range.upperBound...])
            placed += 1
        }
        output += remaining
        while placed < attachmentCount {
            if !output.isEmpty, !output.hasSuffix(" ") { output += " " }
            output += Mistral5NanoTokenizer.contentPlaceholder
            placed += 1
        }
        return output
    }

    private final class MistralServeMediaBox: @unchecked Sendable {
        private let lock = NSLock()
        private var value: Result<[Mistral5NanoVisionOutput], Error>?

        func set(_ result: Result<[Mistral5NanoVisionOutput], Error>) {
            lock.lock()
            value = result
            lock.unlock()
        }

        func get() throws -> [Mistral5NanoVisionOutput] {
            lock.lock()
            defer { lock.unlock() }
            guard let value else {
                throw Mistral5NanoVisionError.io("video encoder produced no result")
            }
            return try value.get()
        }
    }

    internal static func encodeMediaAttachments(
        _ attachments: [OpenAIMediaAttachment], packagesRoot: URL,
        tokenizer: Mistral5NanoTokenizer
    ) throws -> (expansions: [[Int]], rows: [Float], allCached: Bool) {
        var expansions: [[Int]] = []
        var rows: [Float] = []
        var allCached = Mistral5NanoVisionEncoder.isEmbeddingCacheEnabled && !attachments.isEmpty
        let embCache = Mistral5NanoVisionEmbeddingCache.shared
        for attachment in attachments {
            var expansion: [Int] = []
            switch attachment {
            case .image(let data):
                let digest = Mistral5NanoVisionEncoder.imageCacheDigest(
                    data: data, packagesRoot: packagesRoot)
                let missesBefore = embCache.misses
                let output = try Mistral5NanoVisionEncoder.encode(
                    image: data, packagesRoot: packagesRoot)
                if embCache.misses != missesBefore { allCached = false }
                expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                    gridWidth: output.gridWidth, gridHeight: output.gridHeight,
                    mediaDigestHex: digest)
                rows += output.rows
            case .pdf(let data):
                let digest = Mistral5NanoVisionEncoder.pdfCacheDigest(
                    data: data, packagesRoot: packagesRoot)
                let missesBefore = embCache.misses
                let pages = try Mistral5NanoVisionEncoder.encode(
                    pdf: data, packagesRoot: packagesRoot)
                if embCache.misses != missesBefore { allCached = false }
                for (pageIdx, page) in pages.enumerated() {
                    expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                        gridWidth: page.gridWidth, gridHeight: page.gridHeight,
                        mediaDigestHex: "\(digest):p\(pageIdx)")
                    rows += page.rows
                }
            case .video(let data):
                let digest = Mistral5NanoVisionEncoder.videoCacheDigest(
                    data: data, packagesRoot: packagesRoot, maxFrames: 8)
                let missesBefore = embCache.misses
                let box = MistralServeMediaBox()
                let semaphore = DispatchSemaphore(value: 0)
                Task.detached {
                    do {
                        let frames = try await Mistral5NanoVisionEncoder.encode(
                            video: data, packagesRoot: packagesRoot, maxFrames: 8)
                        box.set(.success(frames))
                    } catch {
                        box.set(.failure(error))
                    }
                    semaphore.signal()
                }
                semaphore.wait()
                let encodedFrames = try box.get()
                if embCache.misses != missesBefore { allCached = false }
                for (frameIdx, frame) in encodedFrames.enumerated() {
                    if let timestamp = frame.timestamp {
                        expansion += tokenizer.encode(
                            String(format: "<%.1f seconds> ", timestamp))
                    }
                    expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                        gridWidth: frame.gridWidth, gridHeight: frame.gridHeight,
                        mediaDigestHex: "\(digest):f\(frameIdx)")
                    rows += frame.rows
                }
            }
            expansions.append(expansion)
        }
        return (expansions, rows, allCached)
    }

    internal struct CachedPromptTokenization: Codable {
        let tokens: [Int]
        let milestones: [Int]
    }

    private static let flatTokMagic: UInt32 = 0x544F_4B31 // "TOK1"
    private static let flatSegMagic: UInt32 = 0x5345_4731 // "SEG1"

    internal static func encodeFlatTokenIDs(_ ids: [Int]) -> Data? {
        guard ids.count <= Int(Int32.max) / 4 else { return nil }
        var data = Data(capacity: 8 + ids.count * 4)
        var magic = flatSegMagic.littleEndian
        var count = UInt32(ids.count).littleEndian
        withUnsafeBytes(of: &magic) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &count) { data.append(contentsOf: $0) }
        for id in ids {
            var v = Int32(truncatingIfNeeded: id).littleEndian
            withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
        }
        return data
    }

    internal static func decodeFlatTokenIDs(_ data: Data) -> [Int]? {
        guard data.count >= 8, (data.count - 8) % 4 == 0 else { return nil }
        return data.withUnsafeBytes { raw -> [Int]? in
            let magic = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt32.self))
            guard magic == flatSegMagic else { return nil }
            let count = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self)))
            guard 8 + count * 4 == data.count else { return nil }
            var out: [Int] = []
            out.reserveCapacity(count)
            for idx in 0..<count {
                let val = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: 8 + idx * 4, as: Int32.self))
                out.append(Int(val))
            }
            return out
        }
    }

    internal static func encodeFlatPromptTokenization(tokens: [Int], milestones: [Int]) -> Data? {
        guard tokens.count <= Int(Int32.max) / 4, milestones.count <= 1_024 else { return nil }
        var data = Data(capacity: 12 + (tokens.count + milestones.count) * 4)
        var magic = flatTokMagic.littleEndian
        var tCount = UInt32(tokens.count).littleEndian
        var mCount = UInt32(milestones.count).littleEndian
        withUnsafeBytes(of: &magic) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &tCount) { data.append(contentsOf: $0) }
        withUnsafeBytes(of: &mCount) { data.append(contentsOf: $0) }
        for id in tokens {
            var v = Int32(truncatingIfNeeded: id).littleEndian
            withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
        }
        for ms in milestones {
            var v = Int32(truncatingIfNeeded: ms).littleEndian
            withUnsafeBytes(of: &v) { data.append(contentsOf: $0) }
        }
        return data
    }

    internal static func decodeFlatPromptTokenization(_ data: Data) -> CachedPromptTokenization? {
        guard data.count >= 12, (data.count - 12) % 4 == 0 else { return nil }
        return data.withUnsafeBytes { raw -> CachedPromptTokenization? in
            let magic = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 0, as: UInt32.self))
            guard magic == flatTokMagic else { return nil }
            let tCount = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 4, as: UInt32.self)))
            let mCount = Int(UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: 8, as: UInt32.self)))
            guard tCount >= 0, mCount >= 0, mCount <= 1_024,
                12 + (tCount + mCount) * 4 == data.count
            else { return nil }
            var tokens: [Int] = []
            tokens.reserveCapacity(tCount)
            for idx in 0..<tCount {
                let val = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: 12 + idx * 4, as: Int32.self))
                tokens.append(Int(val))
            }
            var milestones: [Int] = []
            milestones.reserveCapacity(mCount)
            let mBase = 12 + tCount * 4
            for idx in 0..<mCount {
                let val = Int32(littleEndian: raw.loadUnaligned(fromByteOffset: mBase + idx * 4, as: Int32.self))
                milestones.append(Int(val))
            }
            return CachedPromptTokenization(tokens: tokens, milestones: milestones)
        }
    }

    private static func encodeCacheTokenIDs(_ ids: [Int]) -> Data? {
        encodeFlatTokenIDs(ids)
    }

    private static func decodeCacheTokenIDs(_ data: Data) -> [Int]? {
        if let flat = decodeFlatTokenIDs(data) {
            return flat
        }
        return try? PropertyListDecoder().decode([Int].self, from: data)
    }

    private static func encodeCacheTokenization(_ value: CachedPromptTokenization) -> Data? {
        encodeFlatPromptTokenization(tokens: value.tokens, milestones: value.milestones)
    }

    private static func decodeCacheTokenization(_ data: Data) -> CachedPromptTokenization? {
        if let flat = decodeFlatPromptTokenization(data) {
            return flat
        }
        return try? PropertyListDecoder().decode(CachedPromptTokenization.self, from: data)
    }

    /// Piecewise tokenization cache: each chat message/tool/system segment is tokenized
    /// independently (matching `encodeChat`'s per-content tokenization) and cached by
    /// content hash, so changing the user prompt does not re-tokenize the hidden
    /// TTDD/OpenCode system+tools preamble or repeated template boilerplate.
    private static func encodePromptSegment(
        _ text: String, tokenizer: Mistral5NanoTokenizer, cache: TTDDCacheStore
    ) -> [Int] {
        guard cache.enabled else { return tokenizer.encode(text) }
        let key = TTDDCacheKey.sha256Hex(
            "tokseg-v1|\(TTDDCacheKey.frontendFingerprint())|\(text)")
        let ram = MistralPromptRAMCache.shared
        if let cached = ram.tokens(forKey: key) {
            recordSub(cache, kind: .tokenization, sub: "tokseg", hit: true)
            return cached
        }
        if let data = cache.fetchData(.tokenization, key: key) {
            if let cached = decodeCacheTokenIDs(data) {
                recordSub(cache, kind: .tokenization, sub: "tokseg", hit: true)
                ram.setTokens(cached, forKey: key)
                return cached
            }
            cache.discard(.tokenization, key: key)
            ram.removeTokens(forKey: key)
            recordSub(cache, kind: .tokenization, sub: "tokseg", hit: false)
        } else {
            recordSub(cache, kind: .tokenization, sub: "tokseg", hit: false)
        }
        let ids = tokenizer.encode(text)
        ram.setTokens(ids, forKey: key)
        if let encoded = encodeCacheTokenIDs(ids) {
            cache.putData(
                .tokenization, key: key, data: encoded,
                ttlSeconds: 7 * 24 * 3600, recordEntryMetrics: true)
        }
        return ids
    }

    internal static func tokenizePrompt(
        _ prompt: String, tokenizer: Mistral5NanoTokenizer,
        mediaExpansions: [[Int]]? = nil
    ) throws -> [Int] {
        try tokenizePromptDetailed(
            prompt, tokenizer: tokenizer, mediaExpansions: mediaExpansions).tokens
    }

    internal static func tokenizePromptDetailed(
        _ prompt: String, tokenizer: Mistral5NanoTokenizer,
        mediaExpansions: [[Int]]? = nil
    ) throws -> (tokens: [Int], milestones: [Int]) {
        let cache = TTDDCacheStore.shared
        let mediaKey: String
        if let mediaExpansions, !mediaExpansions.isEmpty {
            mediaKey = mediaExpansions.map { expansion in
                expansion.map(String.init).joined(separator: ",")
            }.joined(separator: ";")
        } else {
            mediaKey = ""
        }
        let key = TTDDCacheKey.sha256Hex(
            "tok-v3|\(TTDDCacheKey.frontendFingerprint())|\(mediaKey)|\(prompt)")
        let ram = MistralPromptRAMCache.shared
        if let cached = ram.prompt(forKey: key) {
            recordSub(cache, kind: .tokenization, sub: "tok", hit: true)
            return (tokens: cached.tokens, milestones: cached.milestones)
        }
        if cache.enabled {
            if let data = cache.fetchData(.tokenization, key: key) {
                if let cached = decodeCacheTokenization(data) {
                    recordSub(cache, kind: .tokenization, sub: "tok", hit: true)
                    ram.setPrompt(
                        MistralPromptRAMCache.PromptResult(
                            tokens: cached.tokens, milestones: cached.milestones),
                        forKey: key)
                    return (tokens: cached.tokens, milestones: cached.milestones)
                }
                cache.discard(.tokenization, key: key)
                ram.removePrompt(forKey: key)
                recordSub(cache, kind: .tokenization, sub: "tok", hit: false)
            } else {
                recordSub(cache, kind: .tokenization, sub: "tok", hit: false)
            }
        }
        let result = try tokenizePromptUncachedDetailed(
            prompt, tokenizer: tokenizer, mediaExpansions: mediaExpansions,
            cache: cache)
        ram.setPrompt(
            MistralPromptRAMCache.PromptResult(
                tokens: result.tokens, milestones: result.milestones),
            forKey: key)
        // Persist flat binary Int32 arrays (`4 B/token`, bounded `<= 65,536` tokens = `<= 256 KiB` inline/blob)
        // for both raw prompts and full chat-wire (`MISTRAL_CHAT_WIRE_V1:`) prompts so cross-restart and
        // evicted-RAM retries bypass base64+JSON+piecewise re-tokenization without plist bloat.
        if cache.enabled, result.tokens.count <= 65_536,
            let encoded = encodeCacheTokenization(
                CachedPromptTokenization(
                    tokens: result.tokens, milestones: result.milestones))
        {
            cache.putData(
                .tokenization, key: key, data: encoded, ttlSeconds: 7 * 24 * 3600,
                recordEntryMetrics: true)
        }
        return result
    }

    private static func tokenizePromptUncachedDetailed(
        _ prompt: String, tokenizer: Mistral5NanoTokenizer,
        mediaExpansions: [[Int]]? = nil,
        cache: TTDDCacheStore
    ) throws -> (tokens: [Int], milestones: [Int]) {
        if prompt.hasPrefix(chatPrefix) {
            let encoded = String(prompt.dropFirst(chatPrefix.count))
            guard let data = Data(base64Encoded: encoded) else {
                throw MistralServeError.unsupported("invalid Mistral chat wire")
            }
            let wire: [MistralServeChatMessage]
            let effort: String
            var assistantPrefill: String?
            if let payload = try? JSONDecoder().decode(MistralServeChatPayload.self, from: data) {
                wire = payload.messages
                effort = payload.reasoningEffort
                assistantPrefill = payload.assistantPrefill
            } else {
                wire = try JSONDecoder().decode([MistralServeChatMessage].self, from: data)
                effort = Mistral5NanoSamplingPolicy.defaultReasoningEffort
            }
            let messages = wire.map { message -> Mistral5NanoChatMessage in
                let role: Mistral5NanoChatRole
                switch message.role {
                case "system": role = .system
                case "assistant": role = .assistant
                default: role = .user
                }
                return Mistral5NanoChatMessage(
                    role: role, content: message.content,
                    reasoningContent: message.reasoningContent)
            }
            let segmentEncoder: (String) -> [Int] = { text in
                encodePromptSegment(text, tokenizer: tokenizer, cache: cache)
            }
            let encodedChat = try tokenizer.encodeChatWithBoundaries(
                messages: messages, reasoningEffort: effort,
                placeholderExpansions: mediaExpansions,
                segmentEncoder: segmentEncoder)
            var ids = encodedChat.ids
            var milestones: [Int] = []
            if let leadingSystemEnd = encodedChat.leadingSystemEnd,
                leadingSystemEnd >= 64, leadingSystemEnd < ids.count
            {
                milestones.append(leadingSystemEnd)
            }
            if let assistantPrefill, !assistantPrefill.isEmpty {
                ids.append(contentsOf: segmentEncoder(assistantPrefill))
            }
            return (tokens: ids, milestones: milestones)
        }
        return (tokens: tokenizer.encode(prompt, bos: true), milestones: [])
    }

    /// Batched prompt-prefill single-stream path. The model advances prompt
    /// positions in block-major 64-token chunks, sharing expert reads across
    /// each chunk; long-context attention beyond 2048 positions uses the
    /// sequential DCP fallback inside the batch8 block. Decode remains one
    /// token at a time.
    static func generateSingleBatched(
        request: Mistral5NanoServeRequest,
        makePrefillModel: () throws -> Mistral5NanoBatch64Model,
        makeDecodeModel: () throws -> Mistral5NanoModel,
        collectives: Mistral5NanoCollectives,
        cache: Mistral5NanoExpertRecordCache,
        decodeCache: Mistral5NanoExpertRecordCache,
        liveMetrics: TTDDLiveMetrics,
        onToken: (([Int]) throws -> Void)? = nil
    ) throws -> (tokens: [Int], stopped: Bool) {
        guard let prompt = request.prompts.first, !prompt.isEmpty else {
            throw MistralServeError.unsupported("empty single-stream prompt")
        }
        let activePrefill = try makePrefillModel()
        var prefillModel: Mistral5NanoBatch64Model? = activePrefill
        var decodeModel: Mistral5NanoModel?
        cache.clear()
        decodeCache.clear()
        defer {
            prefillModel?.reset()
            decodeModel?.reset()
            cache.clear()
            decodeCache.clear()
        }
        let maximum = min(
            request.maxTokens[0],
            max(0, Mistral5NanoModelGeometry.contextLength - prompt.count))
        guard maximum > 0 else {
            throw MistralServeError.unsupported("single-stream context exceeded")
        }
        liveMetrics.beginAttempt(
            promptTokens: prompt.count, maxTokens: maximum,
            attempt: 1, maxAttempts: 1)
        defer { liveMetrics.finish(error: nil) }
        let requestedChunk = Int(ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_PREFILL_POSITIONS"] ?? "256") ?? 256
        let chunk = max(8, (requestedChunk / 8) * 8)
        var localLogits: [Float] = []
        var index = 0
        while index + chunk <= prompt.count {
            localLogits = try activePrefill.forwardPromptPositions(
                Array(prompt[index..<(index + chunk)]))
            index += chunk
            liveMetrics.prefillProgress(completed: index)
        }
        let remainder = prompt.count - index
        if remainder >= 8 {
            let tail = (remainder / 8) * 8
            localLogits = try activePrefill.forwardPromptPositions(
                Array(prompt[index..<(index + tail)]))
            index += tail
            liveMetrics.prefillProgress(completed: index)
        }
        while index < prompt.count {
            let result = try activePrefill.forwardSingleTokenWithHidden(
                token: prompt[index], sequence: 0)
            localLogits = result.logits
            index += 1
            liveMetrics.prefillProgress(completed: index)
        }
        let states = try activePrefill.exportSingleSequenceState()
        // Drop the batched model before constructing the decoder so its
        // executors and KV buffers are not resident alongside the single model.
        prefillModel = nil
        cache.clear()
        let activeDecode = try makeDecodeModel()
        decodeModel = activeDecode
        try activeDecode.importBlockStates(
            states, processedTokens: prompt.count)
        Mistral5NanoDecodeTrace.shared.setDecodeStart(
            position: prompt.count)
        defer { Mistral5NanoDecodeTrace.shared.report() }
        var logits = try collectives.allGatherLogits(localLogits)
        Mistral5NanoDecodeTrace.shared.setDecodeStart(
            position: prompt.count)
        defer { Mistral5NanoDecodeTrace.shared.report() }
        var generated: [Int] = []
        var stopped = false
        let sampling = request.samplings[0]
        for step in 0..<maximum {
            let token: Int
            if sampling.temperature == 0 {
                token = try Mistral5NanoSampler.greedy(logits: logits)
            } else {
                token = try Mistral5NanoSampler.sample(
                    logits: logits, temperature: sampling.temperature,
                    topK: sampling.topK, topP: sampling.topP,
                    minP: sampling.minP,
                    seed: sampling.seed &+ UInt64(step))
            }
            if token == request.eosID {
                stopped = true
                break
            }
            generated.append(token)
            liveMetrics.decodeProgress(generated: generated.count)
            if let onToken { try onToken(generated) }
            if step + 1 < maximum {
                logits = try activeDecode.forward(token: token)
            }
        }
        return (generated, stopped)
    }

    /// Unified persistent zero-swap serving path on `NanoDistributedBackend` (Qwen residency:
    /// `trunkSlab` + `SynchronizedGlobalExpertCache` L1 + `POSIXExpertVictimCache` L2 + `NVMeSliceReader`
    /// `F_NOCACHE` + `NanoSparseKVStore` + prefix cache). Zero per-request model or `MTLBuffer` allocation,
    /// and L1+L2 expert caches stay warm across requests!
    static func generateUnifiedSingle(
        request: Mistral5NanoServeRequest,
        backend: NanoDistributedBackend,
        control: Mistral5NanoServeControl? = nil,
        liveMetrics: TTDDLiveMetrics,
        preparedConstraint: PreparedTokenConstraint? = nil,
        mediaRows: [Float]? = nil,
        shouldCancel: (() -> Bool)? = nil,
        onToken: (([Int], Double?, [(token: Int, logprob: Double)]) throws -> Void)? = nil
    ) throws -> (tokens: [Int], stopped: Bool, cacheReadTokens: Int, cacheWriteTokens: Int) {
        guard let prompt = request.prompts.first, !prompt.isEmpty else {
            throw MistralServeError.unsupported("empty single-stream prompt")
        }
        let maximum = min(
            request.maxTokens[0],
            max(0, backend.state.contextLimit - prompt.count))
        guard maximum > 0 else {
            throw MistralServeError.unsupported("single-stream context exceeded")
        }
        if let preparedConstraint {
            let maskSource = try preparedConstraint.makeSource()
            backend.beginTokenMasking(active: true, source: maskSource)
        } else {
            backend.beginTokenMasking(active: request.constraintActive, source: nil)
        }
        defer { backend.beginTokenMasking(active: false) }
        let traceTiming = ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_TIMING"] == "1"
        let traceAllRanks = ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_ALL_RANKS"] == "1"
        backend.experts.resetTelemetry()
        let vmBeforePrefill = MachVMStatsSnapshot.capture()
        let prefillStart = Date()
        var startedMetrics = false
        var metricsError: String?
        defer {
            if startedMetrics {
                liveMetrics.finish(error: metricsError)
            }
        }
        let allowPrefixCache = request.allowPrefixCache
            && ProcessInfo.processInfo.environment["TTDD_PREFIX_CACHE"] != "0"
        var agreedRestoreTokenCount: Int? = nil
        var lockstepProposedTokenCount = -1
        var lockstepAllAvailableFlag = 0
        if allowPrefixCache, let control {
            let localProposal = backend.proposeLongestPrefixRestoreLength(promptTokens: prompt)
            let proposals = try control.allGatherUInt32(UInt32(clamping: localProposal))
            let candidate: Int
            if let first = proposals.first, first > 0,
                proposals.allSatisfy({ $0 == first })
            {
                candidate = Int(first)
            } else {
                candidate = 0
            }
            let available = candidate > 0
                ? backend.canRestoreLongestPrefixExact(
                    promptTokens: prompt, tokenCount: candidate)
                : false
            let allAvailable = try control.allTrue(available)
            lockstepProposedTokenCount = candidate
            lockstepAllAvailableFlag = allAvailable ? 1 : 0
            agreedRestoreTokenCount = (candidate > 0 && allAvailable) ? candidate : 0
        }
        let restored: Int
        do {
            restored = try backend.prefill(
                tokens: prompt,
                allowPrefixCache: allowPrefixCache,
                mediaRows: mediaRows,
                extraMilestones: request.prefixMilestones.first ?? [],
                agreedRestoreTokenCount: agreedRestoreTokenCount,
                shouldCancel: shouldCancel
            ) { completed in
                if !startedMetrics {
                    startedMetrics = true
                    liveMetrics.beginAttempt(
                        promptTokens: prompt.count,
                        maxTokens: maximum,
                        attempt: 1,
                        maxAttempts: 1
                    )
                }
                if completed > 0 {
                    liveMetrics.prefillProgress(completed: completed)
                }
            }
        } catch is NanoGenerationControlError {
            metricsError = "cancelled"
            throw NanoGenerationControlError.cancelled
        } catch {
            metricsError = String(describing: error)
            throw error
        }
        if ProcessInfo.processInfo.environment["MISTRAL_SERVE_TRACE_LOCKSTEP"] == "1" {
            FileHandle.standardError.write(Data(
                "MISTRAL_LOCKSTEP role=single rank=\(backend.rank) action=restore slot=0 proposed=\(lockstepProposedTokenCount) all=\(lockstepAllAvailableFlag) restored=\(restored)\n".utf8))
        }
        let prefillComputedTokens = max(0, prompt.count - restored)
        if !startedMetrics {
            startedMetrics = true
            liveMetrics.beginAttempt(
                promptTokens: prefillComputedTokens,
                maxTokens: maximum,
                attempt: 1,
                maxAttempts: 1
            )
        }
        liveMetrics.completePrefill(completed: prefillComputedTokens)

        let prefillDone = Date()
        let prefillSec = prefillDone.timeIntervalSince(prefillStart)
        let vmAfterPrefill = MachVMStatsSnapshot.capture()
        let prefillVMDelta = vmAfterPrefill.delta(since: vmBeforePrefill)
        let prefixCacheEnabled = allowPrefixCache && prompt.count > 16
        let cacheReadTokens = restored
        let cacheWriteTokens = prefixCacheEnabled ? max(0, prompt.count - 1 - restored) : 0

        backend.experts.resetTelemetry()
        backend.resetProfile()
        let vmBeforeDecode = vmAfterPrefill
        let decodeStart = Date()
        var generated: [Int] = []
        generated.reserveCapacity(maximum)
        var tokenLatencyMs: [Double] = []
        if traceTiming {
            tokenLatencyMs.reserveCapacity(min(maximum, 4_096))
        }
        var lastStepTickNs = DispatchTime.now().uptimeNanoseconds
        var stopped = false
        var streamWriteCancelled = false
        let baseSampling = request.samplings[0]
        let maxDraftCap = NanoSessionState.maxVerifyV - 1
        let mtpMaxDrafts = min(
            maxDraftCap,
            max(
                1,
                Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_K"] ?? "")
                    ?? backend.qualityProfile.mtpMaxDrafts
            )
        )
        let promptHasMedia = prompt.contains(where: { Mistral5NanoVisionEncoder.isImagePlaceholderToken($0) })
        let useSpeculativeMTP =
            (backend.mtpDraftEngine != nil)
            && !request.constraintActive
            && !baseSampling.captureLogprobs
            && !promptHasMedia
            && (maximum >= 2)
        do {
            if useSpeculativeMTP {
                // Step 0: sample the initial post-prefill token (`bonus_0`) in lockstep across all 4 ranks.
                let step0Sampling = Mistral5NanoServeSampling(
                    temperature: baseSampling.temperature,
                    topK: baseSampling.topK,
                    topP: baseSampling.topP,
                    minP: baseSampling.minP,
                    seed: baseSampling.seed,
                    captureLogprobs: false,
                    topLogprobs: 0
                )
                let cancel0 = streamWriteCancelled || (shouldCancel?() == true)
                var currentBonus = try backend.sampleNextToken(
                    sampling: step0Sampling,
                    cancelRequested: cancel0
                )
                if traceTiming {
                    lastStepTickNs = DispatchTime.now().uptimeNanoseconds
                }
                if currentBonus == request.eosID {
                    stopped = true
                } else {
                    generated.append(currentBonus)
                    liveMetrics.decodeProgress(generated: generated.count)
                    if let onToken, !streamWriteCancelled {
                        do {
                            try onToken(generated, nil, [])
                        } catch {
                            streamWriteCancelled = true
                        }
                    }
                    while generated.count < maximum && !stopped {
                        let remainingSlots = maximum - generated.count
                        // Draft at most `remainingSlots - 1` tokens when near `maximum` (`>= 1` draft when `remainingSlots >= 2`),
                        // or fall back to one single `K = 0` step when only 1 token remains!
                        let cancelNow = streamWriteCancelled || (shouldCancel?() == true)
                        if remainingSlots == 1 {
                            try backend.advanceSingleToken(token: currentBonus)
                            let finalSampling = Mistral5NanoServeSampling(
                                temperature: baseSampling.temperature,
                                topK: baseSampling.topK,
                                topP: baseSampling.topP,
                                minP: baseSampling.minP,
                                seed: baseSampling.seed &+ UInt64(generated.count),
                                captureLogprobs: false,
                                topLogprobs: 0
                            )
                            let lastTok = try backend.sampleNextToken(
                                sampling: finalSampling,
                                cancelRequested: cancelNow
                            )
                            if traceTiming {
                                let nowTick = DispatchTime.now().uptimeNanoseconds
                                tokenLatencyMs.append(Double(nowTick &- lastStepTickNs) / 1_000_000.0)
                                lastStepTickNs = nowTick
                            }
                            if lastTok == request.eosID {
                                stopped = true
                            } else {
                                generated.append(lastTok)
                                liveMetrics.decodeProgress(generated: generated.count)
                                if let onToken, !streamWriteCancelled {
                                    try? onToken(generated, nil, [])
                                }
                            }
                            break
                        }

                        let cycleDraftBudget = min(mtpMaxDrafts, remainingSlots - 1)
                        let stepResult = try backend.stepSpeculativeMTP(
                            currentBonusToken: currentBonus,
                            maxDrafts: cycleDraftBudget,
                            baseSampling: baseSampling,
                            stepSeedBase: baseSampling.seed &+ UInt64(generated.count),
                            eosID: request.eosID,
                            cancelRequested: cancelNow
                        )
                        var newlyEmitted = stepResult.acceptedDrafts
                        newlyEmitted.append(stepResult.nextBonusToken)
                        if traceTiming && !newlyEmitted.isEmpty {
                            let nowTick = DispatchTime.now().uptimeNanoseconds
                            let perTokMs = Double(nowTick &- lastStepTickNs)
                                / (1_000_000.0 * Double(newlyEmitted.count))
                            for _ in 0..<newlyEmitted.count {
                                tokenLatencyMs.append(perTokMs)
                            }
                            lastStepTickNs = nowTick
                        }
                        for tok in newlyEmitted {
                            if tok == request.eosID {
                                stopped = true
                                break
                            }
                            generated.append(tok)
                            liveMetrics.decodeProgress(generated: generated.count)
                            if let onToken, !streamWriteCancelled {
                                do {
                                    try onToken(generated, nil, [])
                                } catch {
                                    streamWriteCancelled = true
                                    if generated.count >= maximum {
                                        metricsError = "cancelled"
                                        throw NanoGenerationControlError.cancelled
                                    }
                                }
                            }
                            if generated.count >= maximum {
                                break
                            }
                        }
                        currentBonus = stepResult.nextBonusToken
                    }
                }
            } else {
                for step in 0..<maximum {
                    let stepSampling = Mistral5NanoServeSampling(
                        temperature: baseSampling.temperature,
                        topK: baseSampling.topK,
                        topP: baseSampling.topP,
                        minP: baseSampling.minP,
                        seed: baseSampling.seed &+ UInt64(step),
                        captureLogprobs: baseSampling.captureLogprobs,
                        topLogprobs: baseSampling.topLogprobs
                    )
                    let cancelNow = streamWriteCancelled || (shouldCancel?() == true)
                    let token = try backend.sampleNextToken(
                        sampling: stepSampling,
                        cancelRequested: cancelNow
                    )
                    if traceTiming && step > 0 {
                        let nowTick = DispatchTime.now().uptimeNanoseconds
                        tokenLatencyMs.append(Double(nowTick &- lastStepTickNs) / 1_000_000.0)
                        lastStepTickNs = nowTick
                    } else if traceTiming {
                        lastStepTickNs = DispatchTime.now().uptimeNanoseconds
                    }
                    if token == request.eosID {
                        stopped = true
                        break
                    }
                    generated.append(token)
                    liveMetrics.decodeProgress(generated: generated.count)
                    if let onToken, !streamWriteCancelled {
                        do {
                            try onToken(
                                generated, backend.lastTokenLogprob,
                                backend.lastTopLogprobs)
                        } catch {
                            // Never exit `for step` unilaterally on rank 0: mark cancelled so the very next
                            // `sampleNextToken(..., cancelRequested: true)` stops all 4 ranks in lockstep!
                            streamWriteCancelled = true
                            if step + 1 >= maximum {
                                metricsError = "cancelled"
                                throw NanoGenerationControlError.cancelled
                            }
                        }
                    }
                    if step + 1 < maximum {
                        try backend.advanceSingleToken(token: token)
                    }
                }
            }
        } catch is NanoGenerationControlError {
            metricsError = "cancelled"
            throw NanoGenerationControlError.cancelled
        } catch {
            metricsError = String(describing: error)
            throw error
        }
        let decodeDone = Date()
        let decodeSec = decodeDone.timeIntervalSince(decodeStart)
        let vmAfterDecode = MachVMStatsSnapshot.capture()
        let decodeVMDelta = vmAfterDecode.delta(since: vmBeforeDecode)
        let totalVMDelta = vmAfterDecode.delta(since: vmBeforePrefill)
        try? backend.v2TraceRecorder?.flush()
        backend.emitProfileIfEnabled(label: "serve")
        if traceTiming && (backend.rank == 0 || traceAllRanks || !totalVMDelta.isZeroSwap) {
            let pfRate = prefillSec > 0 ? Double(prefillComputedTokens) / prefillSec : 0
            let decRate = decodeSec > 0 ? Double(generated.count) / decodeSec : 0
            let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
            var itlMin: Double = 0
            var itlP50: Double = 0
            var itlP95: Double = 0
            var itlMax: Double = 0
            if !tokenLatencyMs.isEmpty {
                let sortedITL = tokenLatencyMs.sorted()
                itlMin = sortedITL[0]
                itlP50 = sortedITL[sortedITL.count / 2]
                itlP95 = sortedITL[min(sortedITL.count - 1, (sortedITL.count * 95) / 100)]
                itlMax = sortedITL[sortedITL.count - 1]
            }
            FileHandle.standardError.write(
                Data(
                    String(
                        format:
                            "NANO_SERVE_TIMING rank=%d prompt=%d restored=%d prefillNew=%d prefill=%.3fs(%.2ftok/s) gen=%d decode=%.3fs(%.2ftok/s) itlMs[min=%.2f p50=%.2f p95=%.2f max=%.2f] mtp[steps=%llu acc=%llu/%llu sl=%llu fb=%llu] L1hit=%llu L2hit=%llu PFhit=%llu(ready=%llu inflight=%llu sched=%d canc=%d) NVMe=%llu swapIn=%llu(pf=%llu,dec=%llu) swapOut=%llu(pf=%llu,dec=%llu) pageIn=%llu decomp=%llu IOGPU=%.1fMiB\n",
                        backend.rank, prompt.count, restored, prefillComputedTokens, prefillSec, pfRate,
                        generated.count, decodeSec, decRate,
                        itlMin, itlP50, itlP95, itlMax,
                        backend.mtpVerifySteps, backend.mtpAcceptedDraftCount, backend.mtpProposedDraftCount,
                        backend.mtpDraftEngine?.shortlistDraftSteps ?? 0,
                        backend.mtpDraftEngine?.fullHeadFallbackSteps ?? 0,
                        backend.experts.l1HitCount, backend.experts.l2HitCount,
                        backend.experts.prefetchHitCount,
                        backend.experts.prefetchReadyBeforeWaitCount,
                        backend.experts.prefetchClaimedInFlightCount,
                        backend.experts.prefetchPool.scheduledCount,
                        backend.experts.prefetchPool.cancelledCount,
                        backend.experts.nvmeDemandCount,
                        totalVMDelta.swapins, prefillVMDelta.swapins, decodeVMDelta.swapins,
                        totalVMDelta.swapouts, prefillVMDelta.swapouts, decodeVMDelta.swapouts,
                        totalVMDelta.pageins, totalVMDelta.decompressions,
                        iogpuMiB
                    ).utf8))
        }
        return (
            tokens: generated,
            stopped: stopped,
            cacheReadTokens: cacheReadTokens,
            cacheWriteTokens: cacheWriteTokens
        )
    }

    /// Previous single-stream serving path (default): one request, sequence 0,
    /// single-token forward, no batching. This is intentionally kept separate
    /// from the eight-parallel scheduler path.
    static func generateSingle(
        request: Mistral5NanoServeRequest,
        model: Mistral5NanoModel,
        cache: Mistral5NanoExpertRecordCache,
        liveMetrics: TTDDLiveMetrics,
        onToken: (([Int]) throws -> Void)? = nil
    ) throws -> (tokens: [Int], stopped: Bool) {
        guard let prompt = request.prompts.first, !prompt.isEmpty else {
            throw MistralServeError.unsupported("empty single-stream prompt")
        }
        model.reset()
        cache.clear()
        defer {
            model.reset()
            cache.clear()
        }
        let maximum = min(
            request.maxTokens[0],
            max(0, Mistral5NanoModelGeometry.contextLength - prompt.count))
        guard maximum > 0 else {
            throw MistralServeError.unsupported("single-stream context exceeded")
        }
        liveMetrics.beginAttempt(
            promptTokens: prompt.count, maxTokens: maximum,
            attempt: 1, maxAttempts: 1)
        defer { liveMetrics.finish(error: nil) }
        var logits = try model.prefill(tokens: prompt) { completed in
            liveMetrics.prefillProgress(completed: completed)
        }
        var generated: [Int] = []
        var stopped = false
        let sampling = request.samplings[0]
        for step in 0..<maximum {
            let token: Int
            if sampling.temperature == 0 {
                token = try Mistral5NanoSampler.greedy(logits: logits)
            } else {
                token = try Mistral5NanoSampler.sample(
                    logits: logits, temperature: sampling.temperature,
                    topK: sampling.topK, topP: sampling.topP,
                    minP: sampling.minP,
                    seed: sampling.seed &+ UInt64(step))
            }
            if token == request.eosID {
                stopped = true
                break
            }
            generated.append(token)
            liveMetrics.decodeProgress(generated: generated.count)
            if let onToken { try onToken(generated) }
            if step + 1 < maximum {
                logits = try model.forward(token: token)
            }
        }
        return (generated, stopped)
    }

    static func generateBatch(
        request: Mistral5NanoServeRequest,
        model: Mistral5NanoBatch64Model,
        collectives: Mistral5NanoCollectives,
        cache: Mistral5NanoExpertRecordCache,
        liveMetrics: TTDDLiveMetrics
    ) throws -> (tokens: [[Int]], stopped: [Bool]) {
        let promptCount = request.prompts.count
        guard promptCount > 0, promptCount <= 8,
            request.maxTokens.count == promptCount,
            request.samplings.count == promptCount
        else {
            throw MistralServeError.unsupported(
                "invalid Mistral serve batch shape")
        }
        for sequence in 0..<promptCount {
            guard !request.prompts[sequence].isEmpty,
                request.prompts[sequence].count + request.maxTokens[sequence]
                    <= Mistral5NanoModelGeometry.contextLength
            else {
                throw MistralServeError.unsupported(
                    "Mistral prompt or token limit exceeds context")
            }
        }
        model.reset()
        cache.clear()
        defer {
            model.reset()
            cache.clear()
        }
        let batchPromptTokens = request.prompts.reduce(0) { $0 + $1.count }
        let batchMaxTokens = request.maxTokens.reduce(0, +)
        liveMetrics.beginAttempt(
            promptTokens: batchPromptTokens, maxTokens: batchMaxTokens,
            attempt: 1, maxAttempts: 1)
        defer { liveMetrics.finish(error: nil) }
        var prefillCompleted = 0
        let timingStart = Date()
        let traceTiming = ProcessInfo.processInfo.environment[
            "MISTRAL_SERVE_TRACE_TIMING"] == "1"
            && collectives.rank == 0
        var usedBatch64Prefill = false
        var lastLogits = [[Float]](repeating: [], count: 8)
        var commonChunks = 0
        if promptCount == 8 {
            commonChunks = request.prompts.map { $0.count / 8 }.min() ?? 0
        }
        if promptCount == 8, commonChunks > 0 {
            usedBatch64Prefill = true
            for chunk in 0..<commonChunks {
                let chunkTokens = request.prompts.map { prompt in
                    Array(prompt[(chunk * 8)..<(chunk * 8 + 8)])
                }
                let result = try model.forwardBatchedSequences(chunkTokens)
                for sequence in 0..<8 {
                    lastLogits[sequence] = result.logits[sequence * 8 + 7]
                }
                prefillCompleted += 64
                liveMetrics.prefillProgress(completed: prefillCompleted)
            }
            for sequence in 0..<8 {
                let consumed = commonChunks * 8
                if request.prompts[sequence].count > consumed {
                    let leftover = Array(request.prompts[sequence][consumed...])
                    lastLogits[sequence] = try model.prefill(
                        sequence: sequence, tokens: leftover).logits
                    prefillCompleted += leftover.count
                    liveMetrics.prefillProgress(completed: prefillCompleted)
                }
            }
        } else {
            for sequence in 0..<promptCount {
                lastLogits[sequence] = try model.prefill(
                    sequence: sequence, tokens: request.prompts[sequence]).logits
                prefillCompleted += request.prompts[sequence].count
                liveMetrics.prefillProgress(completed: prefillCompleted)
            }
        }
        let prefillDone = Date()
        let maximum = request.maxTokens.max() ?? 0
        var generated = [[Int]](repeating: [], count: promptCount)
        var stopped = [Bool](repeating: false, count: promptCount)
        for step in 0..<maximum {
            var feed = [Int](repeating: request.eosID, count: 8)
            for sequence in 0..<promptCount {
                if stopped[sequence]
                    || generated[sequence].count >= request.maxTokens[sequence]
                {
                    continue
                }
                let sampling = request.samplings[sequence]
                let token: Int
                if sampling.temperature == 0 {
                    token = try collectives.globalArgmax(
                        localLogits: lastLogits[sequence])
                } else {
                    let all = try collectives.allGatherLogits(
                        lastLogits[sequence])
                    token = try Mistral5NanoSampler.sample(
                        logits: all, temperature: sampling.temperature,
                        topK: sampling.topK, topP: sampling.topP,
                        minP: sampling.minP,
                        seed: sampling.seed &+ UInt64(step))
                }
                if token == request.eosID {
                    stopped[sequence] = true
                } else {
                    generated[sequence].append(token)
                    feed[sequence] = token
                }
            }
            var needsForward = false
            for sequence in 0..<promptCount {
                if !stopped[sequence]
                    && generated[sequence].count < request.maxTokens[sequence]
                {
                    needsForward = true
                }
            }
            liveMetrics.decodeProgress(
                generated: generated.reduce(0) { $0 + $1.count })
            if !needsForward { break }
            let result = try model.forwardIndependentTokens(feed)
            for sequence in 0..<promptCount {
                if !stopped[sequence]
                    && generated[sequence].count < request.maxTokens[sequence]
                {
                    lastLogits[sequence] = result.logits[sequence]
                }
            }
        }
        if traceTiming {
            let decodeDone = Date()
            let promptPositions = request.prompts.reduce(0) { $0 + $1.count }
            let generatedCount = generated.reduce(0) { $0 + $1.count }
            FileHandle.standardError.write(Data(
                "MISTRAL_SERVE_TIMING batch=\(promptCount) prompts=\(promptPositions) generated=\(generatedCount) batch64prefill=\(usedBatch64Prefill) prefill=\(String(format: "%.3f", prefillDone.timeIntervalSince(timingStart))) decode=\(String(format: "%.3f", decodeDone.timeIntervalSince(prefillDone))) total=\(String(format: "%.3f", decodeDone.timeIntervalSince(timingStart)))\n".utf8))
        }
        return (generated, stopped)
    }
}
