import Core
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import TB4Net
import Transport

internal struct MistralServeChatMessage: Codable, Equatable {
    let role: String
    let content: String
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

private final class MistralServeConstraintBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: GenerationConstraint?

    func set(_ newValue: GenerationConstraint?) {
        lock.lock()
        value = newValue
        lock.unlock()
    }

    var current: GenerationConstraint? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }
}

private final class MistralServeStreamEmitter {
    private let tokenizer: Mistral5NanoTokenizer
    private var emitted = ""
    private var lastTokens: [Int] = []

    init(tokenizer: Mistral5NanoTokenizer) {
        self.tokenizer = tokenizer
    }

    var hasHeldBackTail: Bool { !lastTokens.isEmpty }

    func accept(
        tokens: [Int],
        logprob: Double?,
        topLogprobs: [(token: Int, logprob: Double)],
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void,
        record: ((OpenAITokenLogprob) -> Void)? = nil
    ) throws {
        lastTokens = tokens
        let full = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: tokens, tokenizer: tokenizer, final: false)
        let prefix = String(full.prefix(emitted.count))
        guard prefix == emitted else {
            emitted = full
            return
        }
        let delta = String(full.dropFirst(emitted.count))
        guard !delta.isEmpty else { return }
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
        try emit(OpenAIGeneratedDelta(text: delta, logprob: tokenLogprob))
        emitted = full
    }

    func finish(
        emit: @escaping (OpenAIGeneratedDelta) throws -> Void
    ) throws {
        guard !lastTokens.isEmpty else { return }
        let full = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
            ids: lastTokens, tokenizer: tokenizer, final: true)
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

/// Mistral `ttdd serve` path. Rank 0 hosts the OpenAI HTTP server; ranks 1-3
/// wait on request-control broadcasts and run the same batch generation.
public enum Mistral5NanoServeCommand {
    internal static let chatPrefix = "MISTRAL_CHAT_WIRE_V1:"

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
        let pathLabel = servingPath == .parallelEight
            ? "eight-parallel sessions (new batch scheduler)"
            : (useLegacySingle
                ? "single-stream legacy (deprecated)"
                : "single-stream Qwen-residency unified engine (default; zero-swap)")
        FileHandle.standardError.write(Data(
            "TTDD Mistral 5 Nano serving path: \(pathLabel)\n".utf8))
        let packageRoot = options.packagesDirectory
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: packageRoot, rank: Int(options.rank.rawValue))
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

        // Default single-stream serving uses ONE persistent `NanoDistributedBackend` (Qwen residency:
        // single trunkSlab + SynchronizedGlobalExpertCache + POSIXExpertVictimCache + F_NOCACHE NVMeSliceReader
        // + F_NOCACHE SSD DCP KV with 4,096-row hot ring). Zero full-package load, zero per-request model churn!
        let unifiedBackend: NanoDistributedBackend?
        let batchModel: Mistral5NanoBatch64Model?
        let cache: Mistral5NanoExpertRecordCache?
        let singleModel: Mistral5NanoModel?
        if servingPath == .singleStream && !useLegacySingle {
            unifiedBackend = try NanoDistributedBackend(
                reader: reader,
                collectives: collectives,
                context: context,
                contextLimit: min(Mistral5NanoModelGeometry.contextLength, options.maxContextLength)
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
                while true {
                    guard let request = try control.broadcast(request: nil) else {
                        return
                    }
                    do {
                        if let backend = unifiedBackend {
                            _ = try generateUnifiedSingle(
                                request: request,
                                backend: backend,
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
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        var scheduler: MistralServeScheduler?
        if servingPath == .parallelEight, let bModel = batchModel, let lCache = cache {
            let parallelScheduler = MistralServeScheduler(
                model: bModel, collectives: collectives, cache: lCache,
                control: control, liveMetrics: liveMetrics)
            parallelScheduler.start()
            scheduler = parallelScheduler
        }
        let grammarEngine: XGrammarConstraintEngine?
        if unifiedBackend != nil, scheduler == nil {
            do {
                grammarEngine = try XGrammarConstraintEngine(
                    tokenizer: tokenizer,
                    vocabularySize: Mistral5NanoModelGeometry.vocabularySize,
                    stopTokenIDs: [tokenizer.eosID],
                    toolCallFormat: .mistralJSON)
            } catch {
                grammarEngine = nil
                FileHandle.standardError.write(
                    Data("constraint grammar engine unavailable: \(error)\n".utf8))
            }
        } else {
            grammarEngine = nil
        }
        let constraintBox = MistralServeConstraintBox()
        let visionAvailable = Mistral5NanoVisionEncoder.isAvailable(
            in: options.packagesDirectory)
        let adapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano",
            modelCapabilities: OpenAIModelCapabilities(
                vision: visionAvailable, video: visionAvailable, pdf: visionAvailable,
                tools: true, reasoning: true, temperature: true,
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
                        "media inputs require single-stream unified Mistral serving")
                }
                var mediaExpansions: [[Int]] = []
                var mediaRows: [Float] = []
                if !attachments.isEmpty {
                    do {
                        let encoded = try encodeMediaAttachments(
                            attachments, packagesRoot: options.packagesDirectory,
                            tokenizer: tokenizer)
                        mediaExpansions = encoded.expansions
                        mediaRows = encoded.rows
                    } catch {
                        FileHandle.standardError.write(Data(
                            "MISTRAL_SERVE_MEDIA_ERROR \(error)\n".utf8))
                        throw OpenAIServerError.invalidRequest(
                            "invalid or unsupported media input")
                    }
                }
                var promptIDs: [Int]
                do {
                    promptIDs = try tokenizePrompt(
                        prompt, tokenizer: tokenizer,
                        mediaExpansions: attachments.isEmpty ? nil : mediaExpansions)
                } catch {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_TOKENIZE_ERROR \(error)\n".utf8))
                    throw OpenAIServerError.invalidRequest(
                        "invalid Mistral prompt")
                }
                let mediaTokenCount = promptIDs.reduce(0) {
                    $0 + ($1 == Mistral5NanoVisionEncoder.imageTokenID ? 1 : 0)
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
                let activeConstraint = constraintBox.current
                let preparedConstraint: PreparedTokenConstraint?
                if let activeConstraint, let grammarEngine {
                    preparedConstraint = try grammarEngine.prepare(activeConstraint)
                } else {
                    preparedConstraint = nil
                }
                // Mistral serving keeps the recommended sampling fixed. Client
                // overrides are intentionally ignored internally; only the seed
                // and logprob capture flags are carried through.
                let diagnosticGreedy = ProcessInfo.processInfo.environment[
                    "MISTRAL_SERVE_DIAGNOSTIC_GREEDY"] == "1"
                let serviceSampling = Mistral5NanoServeSampling(
                    temperature: diagnosticGreedy ? 0 : 1.0, topK: nil,
                    topP: diagnosticGreedy ? 1.0 : 1.0,
                    minP: diagnosticGreedy ? 0 : 0.005,
                    seed: sampling.seed,
                    captureLogprobs: sampling.captureLogprobs,
                    topLogprobs: sampling.topLogprobs)
                if sampling.temperature != 1.0 || sampling.topP != 1.0
                    || sampling.minP != 0.005 || sampling.topK != 0
                    || sampling.presencePenalty != 0 || sampling.repetitionPenalty != 1
                    || sampling.frequencyPenalty != 0 || !sampling.logitBias.isEmpty
                {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_SAMPLING_FIXED requested temp=\(sampling.temperature) topP=\(sampling.topP) topK=\(sampling.topK) minP=\(sampling.minP); enforced temp=1.0 topP=1.0 topK=nil minP=0.005\n".utf8))
                }
                var cacheReadTokens = 0
                var cacheWriteTokens = 0
                let allowPrefixCache = MistralServePromptCacheTLS.current()
                let output: (tokens: [Int], stopped: Bool)
                var streamedSingle = false
                var collectedLogprobs: [OpenAITokenLogprob] = []
                if let scheduler {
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
                        allowPrefixCache: allowPrefixCache && mediaRowsOrNil == nil,
                        constraintActive: preparedConstraint != nil)
                    capturePromptIfRequested(
                        promptIDs: promptIDs, request: request)
                    let streamEmitter = MistralServeStreamEmitter(
                        tokenizer: tokenizer)
                    do {
                        output = try runOnInferenceThread {
                            _ = try control.broadcast(request: request)
                            if let backend = unifiedBackend {
                                let unifiedOut = try generateUnifiedSingle(
                                    request: request,
                                    backend: backend,
                                    liveMetrics: liveMetrics,
                                    preparedConstraint: preparedConstraint,
                                    mediaRows: mediaRowsOrNil,
                                    shouldCancel: { cancellation?.isCancelled == true },
                                    onToken: { tokens, logprob, topLogprobs in
                                        try streamEmitter.accept(
                                            tokens: tokens,
                                            logprob: logprob,
                                            topLogprobs: topLogprobs,
                                            emit: emit,
                                            record: { collectedLogprobs.append($0) })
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
                        throw OpenAIServerError.cancelled
                    }
                    if streamEmitter.hasHeldBackTail {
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
            supportedReasoningEfforts: ["low", "medium", "high", "max", "xhigh"],
            promptFormatterHandlesAttachments: true,
            applyConstraint: { constraintBox.set($0) },
            supportsTokenConstraints: grammarEngine != nil,
            applyPromptCache: { MistralServePromptCacheTLS.set($0) },
            serializeGeneration: servingPath != .parallelEight,
            liveMetrics: liveMetrics)
        let server = try OpenAIURLService.makeServer(
            host: options.host, port: options.port,
            adapter: adapter, metricsDirectory: metricsDirectory).server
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
            return "low"
        }
        switch options.reasoningEffort?.lowercased() {
        case "low", "minimal", "off", "none", "disabled":
            return "low"
        case "max", "xhigh":
            return "max"
        default:
            return "high"
        }
    }

    private static func renderToolInstructions(_ tools: [SendableJSON]?) -> String? {
        guard let tools, !tools.isEmpty else { return nil }
        let serializedTools = tools.compactMap { tool -> String? in
            guard let data = try? JSONSerialization.data(
                withJSONObject: tool.anyValue, options: [.sortedKeys]),
                let text = String(data: data, encoding: .utf8)
            else { return nil }
            return text
        }
        guard !serializedTools.isEmpty else { return nil }
        return """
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
    }

    internal static func encodeChatPrompt(
        messages: [OpenAIChatMessage],
        options: ChatTemplateOptions = ChatTemplateOptions()
    ) throws -> String {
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
                appendCoalesced(role: "assistant", content: parts.joined(separator: "\n"))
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
        return chatPrefix + data.base64EncodedString()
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

    private static func encodeMediaAttachments(
        _ attachments: [OpenAIMediaAttachment], packagesRoot: URL,
        tokenizer: Mistral5NanoTokenizer
    ) throws -> (expansions: [[Int]], rows: [Float]) {
        var expansions: [[Int]] = []
        var rows: [Float] = []
        for attachment in attachments {
            var expansion: [Int] = []
            switch attachment {
            case .image(let data):
                let output = try Mistral5NanoVisionEncoder.encode(
                    image: data, packagesRoot: packagesRoot)
                expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                    gridWidth: output.gridWidth, gridHeight: output.gridHeight)
                rows += output.rows
            case .pdf(let data):
                let pages = try Mistral5NanoVisionEncoder.encode(
                    pdf: data, packagesRoot: packagesRoot)
                for page in pages {
                    expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                        gridWidth: page.gridWidth, gridHeight: page.gridHeight)
                    rows += page.rows
                }
            case .video(let data):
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
                for frame in try box.get() {
                    if let timestamp = frame.timestamp {
                        expansion += tokenizer.encode(
                            String(format: "<%.1f seconds> ", timestamp))
                    }
                    expansion += Mistral5NanoVisionEncoder.placeholderTokens(
                        gridWidth: frame.gridWidth, gridHeight: frame.gridHeight)
                    rows += frame.rows
                }
            }
            expansions.append(expansion)
        }
        return (expansions, rows)
    }

    internal static func tokenizePrompt(
        _ prompt: String, tokenizer: Mistral5NanoTokenizer,
        mediaExpansions: [[Int]]? = nil
    ) throws -> [Int] {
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
                effort = "high"
            }
            let messages = wire.map { message -> Mistral5NanoChatMessage in
                let role: Mistral5NanoChatRole
                switch message.role {
                case "system": role = .system
                case "assistant": role = .assistant
                default: role = .user
                }
                return Mistral5NanoChatMessage(
                    role: role, content: message.content)
            }
            var ids = try tokenizer.encodeChat(
                messages: messages, reasoningEffort: effort,
                placeholderExpansions: mediaExpansions)
            if let assistantPrefill, !assistantPrefill.isEmpty {
                ids.append(contentsOf: tokenizer.encode(assistantPrefill))
            }
            return ids
        }
        return tokenizer.encode(prompt, bos: true)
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
            && backend.rank == 0
        backend.experts.resetTelemetry()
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
            && mediaRows == nil
        let restored: Int
        do {
            restored = try backend.prefill(
                tokens: prompt,
                allowPrefixCache: allowPrefixCache,
                mediaRows: mediaRows,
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
        let prefixCacheEnabled = allowPrefixCache && prompt.count > 16
        let cacheReadTokens = restored
        let cacheWriteTokens = prefixCacheEnabled ? max(0, prompt.count - 1 - restored) : 0

        backend.experts.resetTelemetry()
        backend.resetProfile()
        let decodeStart = Date()
        var generated: [Int] = []
        generated.reserveCapacity(maximum)
        var stopped = false
        var streamWriteCancelled = false
        let baseSampling = request.samplings[0]
        do {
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
        } catch is NanoGenerationControlError {
            metricsError = "cancelled"
            throw NanoGenerationControlError.cancelled
        } catch {
            metricsError = String(describing: error)
            throw error
        }
        let decodeDone = Date()
        let decodeSec = decodeDone.timeIntervalSince(decodeStart)
        backend.emitProfileIfEnabled(label: "serve")
        if traceTiming {
            let pfRate = prefillSec > 0 ? Double(prefillComputedTokens) / prefillSec : 0
            let decRate = decodeSec > 0 ? Double(generated.count) / decodeSec : 0
            let iogpuMiB = Double(backend.context.device.currentAllocatedSize) / 1_048_576.0
            FileHandle.standardError.write(
                Data(
                    String(
                        format:
                            "NANO_SERVE_TIMING prompt=%d restored=%d prefillNew=%d prefill=%.3fs(%.2ftok/s) gen=%d decode=%.3fs(%.2ftok/s) L1hit=%llu L2hit=%llu PFhit=%llu NVMe=%llu IOGPU=%.1fMiB\n",
                        prompt.count, restored, prefillComputedTokens, prefillSec, pfRate,
                        generated.count, decodeSec, decRate,
                        backend.experts.l1HitCount, backend.experts.l2HitCount,
                        backend.experts.prefetchHitCount, backend.experts.nvmeDemandCount,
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
