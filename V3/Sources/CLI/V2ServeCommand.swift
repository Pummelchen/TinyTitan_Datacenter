import Core
import Darwin
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import Runtime
import Synchronization
import TTDDv3

private enum V2ServeSamplingTLS {
    private static let key = "TTDD_V2ServeSampling"
    static func set(_ value: SamplingConfiguration) {
        Thread.current.threadDictionary[key] = value
    }
    static func current() -> SamplingConfiguration {
        (Thread.current.threadDictionary[key] as? SamplingConfiguration)
            ?? SamplingConfiguration.greedy
    }
}

private enum V2ServeConstraintTLS {
    private final class Box {
        let constraint: GenerationConstraint
        init(_ constraint: GenerationConstraint) {
            self.constraint = constraint
        }
    }

    private static let key = "TTDD_V2ServeConstraint"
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

/// `ttdd serve --engine mistral-v2 --v2-artifacts <dir>` Continuous-16 Serving Entry Point (`V2-M5.3`).
public enum V2ServeCommand {
    /// Fail-closed artifact preflight check before booting the 4-node V2 runtime.
    /// Keeps `V2ServeOptionsTests.testV2DispatchFailsClosedWithoutV2Engine` passing when pointed at
    /// non-existent or unpopulated `--v2-artifacts` paths while allowing valid packed node directories
    /// to launch `V2DistributedModelRunner` + `V2OpenAIServingAdapter` + `OpenAIURLService`.
    public static func preflightOrThrowCLIError(options: ServeOptions) throws -> URL {
        guard let v2Root = options.v2ArtifactsDirectory else {
            throw RunModelCLIError.invalidOptionValue(
                "--v2-artifacts",
                "required for mistral-v2 (or set TTDD_V2_ARTIFACTS)"
            )
        }
        let rankInt = Int(options.rank.rawValue)
        let nodeDir: URL
        do {
            nodeDir = try V2ArtifactLoader.resolveNodeDirectory(
                v2RootDirectory: v2Root,
                rank: rankInt
            )
        } catch {
            throw RunModelCLIError.invalidOptionValue(
                "--engine",
                "V2 engine unavailable: \(error)"
            )
        }
        let manifestURL = nodeDir.appendingPathComponent("manifest_v2.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw RunModelCLIError.invalidOptionValue(
                "--engine",
                "V2 engine unavailable: missing packed V2 manifest at \(manifestURL.path)"
            )
        }
        let verifyDigests = ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1"
        do {
            _ = try V2ArtifactLoader.validateNodeArtifacts(
                v2RootDirectory: nodeDir.deletingLastPathComponent(),
                rank: rankInt,
                verifyDigests: verifyDigests,
                enforceProductionFileSizes: true
            )
        } catch {
            throw RunModelCLIError.invalidOptionValue(
                "--engine",
                "V2 engine unavailable: artifact validation failed (\(error))"
            )
        }
        return nodeDir.deletingLastPathComponent()
    }

    public static func run(options: ServeOptions) async throws {
        let validatedV2Root = try preflightOrThrowCLIError(options: options)
        let rankInt = Int(options.rank.rawValue)

        // Load tokenizer + geometry from the source package root (`--packages models/mistral5nano-fast`)
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: options.packagesDirectory,
            rank: rankInt,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let tokenizer: Mistral5NanoTokenizer = try autoreleasepool {
            try Mistral5NanoTokenizer(reader: reader)
        }
        Mistral5NanoServeCommand.configureCacheIdentity(
            rank: options.rank,
            worldSize: 4,
            reader: reader,
            tokenizer: tokenizer,
            templateTag: "mistral-chat-wire-v1"
        )

        let metricsDirectory: URL = if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"],
            !env.isEmpty
        {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        }

        let skipDigests = ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] == "1"
        let requestedProfile: V2MemoryArena.ArenaProfile = {
            let env = ProcessInfo.processInfo.environment
            if let raw = env["TTDD_V3_ARENA_PROFILE"] ?? env["TTDD_V2_ARENA_PROFILE"],
               let p = V2MemoryArena.ArenaProfile(rawValue: raw) {
                return p
            }
            if let rawMax = env["TTDD_V3_MAX_SESSIONS"], let maxS = Int(rawMax) {
                return (1...4).contains(maxS) ? .sessions44032 : .baseline4032
            }
            return .sessions44032
        }()
        let loaderOptions = V2ArtifactLoader.Options(
            verifyDigests: !skipDigests,
            enforceProductionFileSizes: true,
            preloadTier2WarmExperts: ProcessInfo.processInfo.environment["TTDD_V2_PRELOAD_TIER2"] != "0",
            arenaProfile: requestedProfile
        )

        let runner = try V2DistributedModelRunner(
            v2RootDirectory: validatedV2Root,
            rank: rankInt,
            geometry: geometry,
            metricsDirectory: metricsDirectory,
            sourcePackagesDirectory: options.packagesDirectory,
            loaderOptions: loaderOptions
        )
        let servingAdapter = V2OpenAIServingAdapter(
            runner: runner,
            useRingControlBroadcast: true
        )
        let liveMetrics = TTDDLiveMetrics(rank: rankInt, directory: metricsDirectory)
        liveMetrics.setModel("mistral-5-nano-v2")

        // Worker ranks 1..3 enter the dedicated Continuous-16 lockstep worker loop
        if rankInt != 0 {
            try servingAdapter.runWorkerLoop()
            return
        }

        // Pre-warm and pin the universal `TTDDSystemPrompt` into Radix-CoW (`< 0.5 ms` zero-KV-copy restore
        // across all 16 sessions!) before starting the Rank-0 Continuous-16 coordinator loop!
        if ProcessInfo.processInfo.environment["TTDD_V2_PIN_SYSTEM_PROMPT"] != "0" {
            let sysChatWire = try? Mistral5NanoServeCommand.encodeChatPrompt(
                messages: [
                    OpenAIChatMessage(
                        role: "system", content: TTDDSystemPrompt.quantFinancePrompt)
                ],
                options: ChatTemplateOptions()
            )
            if let sysChatWire,
               let sysTokens = try? Mistral5NanoServeCommand.tokenizePrompt(sysChatWire, tokenizer: tokenizer),
               sysTokens.count >= V2SequentialPrefill.radixPageTokens
            {
                try? servingAdapter.pinStartupSystemPrefixRank0(promptTokens: sysTokens)
            }
        }

        try servingAdapter.startRank0Coordinator()

        let lazyGrammarLock = NSLock()
        nonisolated(unsafe) var cachedGrammarEngine: XGrammarConstraintEngine?
        nonisolated(unsafe) var grammarInitAttempted = false
        func resolveGrammarEngineIfNeeded() -> XGrammarConstraintEngine? {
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
                            toolCallFormat: .mistralJSON
                        )
                    }
                } catch {
                    cachedGrammarEngine = nil
                    FileHandle.standardError.write(
                        Data("V2 constraint grammar engine unavailable: \(error)\n".utf8)
                    )
                }
            }
            return cachedGrammarEngine
        }

        let visionSidecarURL = options.packagesDirectory
            .appendingPathComponent("vision", isDirectory: true)
            .appendingPathComponent("vision_weights.safetensors")
        let visionAvailable = FileManager.default.fileExists(atPath: visionSidecarURL.path)
            && Mistral5NanoVisionEncoder.isAvailable(in: options.packagesDirectory)

        let urlAdapter = OpenAIURLModelAdapter(
            modelID: "mistral-5-nano-v2",
            modelCapabilities: OpenAIModelCapabilities(
                vision: visionAvailable,
                video: visionAvailable,
                pdf: visionAvailable,
                tools: true,
                reasoning: true,
                reasoningEfforts: Mistral5NanoSamplingPolicy.canonicalReasoningEfforts,
                temperature: true,
                contextWindow: options.maxContextLength
            ),
            readinessCheck: { true },
            chatPromptFormatter: { messages, templateOptions in
                try Mistral5NanoServeCommand.encodeChatPrompt(
                    messages: messages,
                    options: templateOptions
                )
            },
            applySampling: { configuration in
                V2ServeSamplingTLS.set(configuration)
            },
            generateTextWithEvents: { prompt, attachments, maxTokens, emit in
                let cancellation = OpenAIGenerationCancellation.current
                if cancellation?.isCancelled == true {
                    throw OpenAIServerError.cancelled
                }

                var mediaExpansions: [[Int]] = []
                var mediaRowsF32: [Float] = []
                if !attachments.isEmpty {
                    guard visionAvailable else {
                        throw OpenAIServerError.invalidRequest(
                            "vision sidecar is not installed under \(options.packagesDirectory.path)"
                        )
                    }
                    do {
                        let encoded: (expansions: [[Int]], rows: [Float]) = try autoreleasepool {
                            try Mistral5NanoServeCommand.encodeMediaAttachments(
                                attachments,
                                packagesRoot: options.packagesDirectory,
                                tokenizer: tokenizer
                            )
                        }
                        mediaExpansions = encoded.expansions
                        mediaRowsF32 = encoded.rows
                    } catch {
                        throw OpenAIServerError.invalidRequest("invalid or unsupported media input: \(error)")
                    }
                }

                var tokenMaskSource: XGrammarTokenMaskSource? = nil
                var preparedConstraintSHA: String? = nil
                let activeConstraint = V2ServeConstraintTLS.current()
                if let activeConstraint,
                   let grammarEngine = resolveGrammarEngineIfNeeded()
                {
                    let prepared = try grammarEngine.prepare(activeConstraint)
                    preparedConstraintSHA = prepared.constraintSHA256
                    tokenMaskSource = try prepared.makeSource()
                }
                let sampling = V2ServeSamplingTLS.current()
                let diagnosticGreedy = ProcessInfo.processInfo.environment["MISTRAL_SERVE_DIAGNOSTIC_GREEDY"] == "1"
                // Mistral 5 Nano serving keeps the officially calibrated sampling fixed:
                // temperature 1.0, top_p 1.0, top_k disabled, min_p 0.005, penalties off.
                let policyTemperature = Mistral5NanoSamplingPolicy.temperature
                let policyTopP = Mistral5NanoSamplingPolicy.topP
                let policyMinP = Mistral5NanoSamplingPolicy.minP
                let effectiveTemp: Float = diagnosticGreedy ? 0.0 : policyTemperature
                let effectiveMinP: Float = diagnosticGreedy ? 0.0 : policyMinP
                if !diagnosticGreedy && (sampling.temperature != policyTemperature
                    || sampling.topP != policyTopP || sampling.minP != policyMinP
                    || sampling.topK != 0 || sampling.presencePenalty != 0
                    || sampling.repetitionPenalty != 1 || sampling.frequencyPenalty != 0
                    || !sampling.logitBias.isEmpty)
                {
                    FileHandle.standardError.write(Data(
                        "MISTRAL_SERVE_SAMPLING_FIXED requested temp=\(sampling.temperature) topP=\(sampling.topP) topK=\(sampling.topK) minP=\(sampling.minP); enforced temp=1.0 topP=1.0 topK=nil minP=0.005\n".utf8))
                }

                let promptIDs: [Int]
                let promptMilestones: [Int]
                do {
                    let detailed = try Mistral5NanoServeCommand.tokenizePromptDetailed(
                        prompt,
                        tokenizer: tokenizer,
                        mediaExpansions: attachments.isEmpty ? nil : mediaExpansions
                    )
                    promptIDs = detailed.tokens
                    promptMilestones = detailed.milestones
                } catch {
                    throw OpenAIServerError.invalidRequest("invalid Mistral V2 prompt: \(error)")
                }
                guard !promptIDs.isEmpty else {
                    throw OpenAIServerError.invalidRequest("prompt produced no tokens")
                }

                var visionEmbeddingsBF16: [Int: [UInt16]] = [:]
                if !mediaRowsF32.isEmpty {
                    let hidden = Mistral5NanoVisionEncoder.textHiddenSize
                    let imgTokID = Mistral5NanoVisionEncoder.imageTokenID
                    var mediaCursor = 0
                    for (tokPos, tokID) in promptIDs.enumerated() where tokID == imgTokID {
                        let rowStart = mediaCursor * hidden
                        guard rowStart + hidden <= mediaRowsF32.count else {
                            throw OpenAIServerError.invalidRequest("media placeholder count exceeds encoded vision rows")
                        }
                        var bf16Row = [UInt16](repeating: 0, count: hidden)
                        for c in 0..<hidden {
                            bf16Row[c] = BF16.fromFloat(mediaRowsF32[rowStart + c])
                        }
                        visionEmbeddingsBF16[tokPos] = bf16Row
                        mediaCursor += 1
                    }
                    guard mediaCursor * hidden == mediaRowsF32.count else {
                        throw OpenAIServerError.invalidRequest("media placeholder count does not match encoded vision rows")
                    }
                }

                let limit = min(maxTokens, max(0, options.maxContextLength - promptIDs.count))
                guard limit > 0 else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt tokens (\(promptIDs.count)) plus max_tokens exceed \(options.maxContextLength)-token V2 context"
                    )
                }

                let responseCache = TTDDCacheStore.shared
                let responseCacheStochastic = ProcessInfo.processInfo.environment[
                    "TTDD_RESPONSE_CACHE_STOCHASTIC"] == "1"
                let responseCacheEnabled = ProcessInfo.processInfo.environment[
                    "TTDD_RESPONSE_CACHE"] != "0"
                let constraintKeyClean = (activeConstraint == nil)
                    || (tokenMaskSource != nil && !(preparedConstraintSHA ?? "").isEmpty)
                let responseCacheEligible = responseCacheEnabled
                    && attachments.isEmpty
                    && constraintKeyClean
                    && !sampling.captureLogprobs
                    && (effectiveTemp == 0 || responseCacheStochastic)
                let responseCacheKey: String? = responseCacheEligible
                    ? V2ServeCaches.exactResponseKey(
                        promptIDs: promptIDs,
                        maxTokens: limit,
                        effectiveTemperature: effectiveTemp,
                        effectiveMinP: effectiveMinP,
                        sampling: sampling,
                        constraintSHA256: preparedConstraintSHA)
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
                                V2CachedResponse.self, from: data)
                            {
                                responseCache.recordHit(.exactResponse)
                                let finalText = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                                    ids: cached.tokens, tokenizer: tokenizer, final: true)
                                if !finalText.isEmpty {
                                    try emit(OpenAIGeneratedDelta(text: finalText))
                                }
                                return OpenAIGenerationResult(
                                    text: finalText,
                                    promptTokens: promptIDs.count,
                                    completionTokens: cached.tokens.count,
                                    finishReason: cached.stopped ? .stop : .length)
                            }
                            responseCache.discard(.exactResponse, key: responseCacheKey)
                        }
                        if MistralResponseCacheFlight.shared.claim(responseCacheKey) {
                            ownsResponseCacheFlight = true
                            responseCache.recordMiss(.exactResponse)
                            break
                        }
                    }
                }

                final class LockedDeltaEmitter: @unchecked Sendable {
                    private let lock = NSLock()
                    private let emitFn: (OpenAIGeneratedDelta) throws -> Void

                    init(_ emitFn: @escaping (OpenAIGeneratedDelta) throws -> Void) {
                        self.emitFn = emitFn
                    }

                    func send(_ text: String) throws {
                        lock.lock()
                        defer { lock.unlock() }
                        try emitFn(OpenAIGeneratedDelta(text: text))
                    }
                }

                // `V3-IDEA-55`: anchored tail emitter keeps per-token detokenization
                // `O(1)` (`<= 16` trailing tokens) instead of re-decoding the whole
                // generated prefix on every token (`O(n²)`).
                final class LockedStreamEmitter: @unchecked Sendable {
                    private let lock = NSLock()
                    private let emitter: MistralServeStreamEmitter
                    private let sendFn: (String) throws -> Void
                    private var emittedText = ""

                    init(tokenizer: Mistral5NanoTokenizer, sendFn: @escaping (String) throws -> Void) {
                        self.emitter = MistralServeStreamEmitter(tokenizer: tokenizer)
                        self.sendFn = sendFn
                    }

                    private func emitDelta(_ delta: OpenAIGeneratedDelta) throws {
                        if !delta.text.isEmpty {
                            try sendFn(delta.text)
                            emittedText += delta.text
                        }
                    }

                    func append(_ token: Int) throws {
                        lock.lock()
                        defer { lock.unlock() }
                        let emit: (OpenAIGeneratedDelta) throws -> Void = { [self] delta in
                            try self.emitDelta(delta)
                        }
                        try emitter.appendToken(token, logprob: nil, topLogprobs: [], emit: emit)
                    }

                    func finish() throws {
                        lock.lock()
                        defer { lock.unlock() }
                        let emit: (OpenAIGeneratedDelta) throws -> Void = { [self] delta in
                            try self.emitDelta(delta)
                        }
                        try emitter.finish(emit: emit)
                    }

                    func emittedSnapshot() -> String {
                        lock.lock()
                        defer { lock.unlock() }
                        return emittedText
                    }
                }

                let safeEmitter = LockedDeltaEmitter(emit)
                let streamEmitter = LockedStreamEmitter(
                    tokenizer: tokenizer,
                    sendFn: { try safeEmitter.send($0) }
                )
                let job = V2OpenAIServingAdapter.GenerationJob(
                    promptTokens: promptIDs,
                    maxTokens: limit,
                    eosTokenID: tokenizer.eosID,
                    temperature: effectiveTemp,
                    minP: effectiveMinP,
                    seed: sampling.seed,
                    prefixMilestones: attachments.isEmpty ? promptMilestones : [],
                    visionEmbeddingsBF16: visionEmbeddingsBF16,
                    tokenMaskSource: tokenMaskSource,
                    onKeepalive: {
                        // Emit empty delta so OpenAIURLService flushes an SSE heartbeat/keepalive check on the socket
                        try safeEmitter.send("")
                    },
                    onToken: { tok in
                        try streamEmitter.append(tok)
                    },
                    shouldCancel: {
                        cancellation?.isCancelled == true
                    }
                )

                let out: V2OpenAIServingAdapter.GenerationOutput
                do {
                    out = try servingAdapter.submit(job: job)
                } catch V2OpenAIServingAdapter.AdapterError.cancelled {
                    throw OpenAIServerError.cancelled
                }
                if out.cancelled || cancellation?.isCancelled == true {
                    throw OpenAIServerError.cancelled
                }

                try streamEmitter.finish()
                let finalText = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                    ids: out.tokens,
                    tokenizer: tokenizer,
                    final: true
                )
                let alreadyEmitted = streamEmitter.emittedSnapshot()
                if finalText.hasPrefix(alreadyEmitted) {
                    let tailDelta = String(finalText.dropFirst(alreadyEmitted.count))
                    if !tailDelta.isEmpty {
                        try safeEmitter.send(tailDelta)
                    }
                }

                if let responseCacheKey {
                    let cached = V2CachedResponse(tokens: out.tokens, stopped: out.stoppedByEOS)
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
                    completionTokens: out.tokens.count,
                    finishReason: out.stoppedByEOS ? .stop : .length
                )
            },
            tokenizePrompt: { prompt in
                (try? Mistral5NanoServeCommand.tokenizePrompt(prompt, tokenizer: tokenizer)) ?? []
            },
            countPromptTokens: { prompt in
                (try? Mistral5NanoServeCommand.tokenizePrompt(prompt, tokenizer: tokenizer))?.count ?? 0
            },
            toolCallPrefill: { plan in
                plan.requiresToolCall ? "<tool_call>\n" : nil
            },
            embedsToolCallPrefillInPrompt: true,
            systemPrompt: TTDDSystemPrompt.quantFinancePrompt,
            supportedReasoningEfforts: Mistral5NanoSamplingPolicy.supportedReasoningEfforts,
            promptFormatterHandlesAttachments: true,
            applyConstraint: { V2ServeConstraintTLS.set($0) },
            supportsTokenConstraints: true,
            serializeGeneration: false,
            liveMetrics: liveMetrics
        )

        let server = try OpenAIURLService.makeServer(
            host: options.host,
            port: options.port,
            adapter: urlAdapter,
            metricsDirectory: metricsDirectory,
            apiKey: options.apiKey,
            requireAuth: options.requireAuth
        ).server

        print(
            String(
                format: "TTDD Mistral 5 Nano V2 server listening on http://%@:%d [continuous-sixteen, treemtp=%@, iogpu=%.1fMiB, tier2_warm=%d]",
                options.host,
                server.port,
                servingAdapter.enableTreeMTP && runner.isTreeMTPAvailable ? "v3" : "off",
                runner.artifacts.arena.wiredIOGPUMiB,
                runner.artifacts.preloadedTier2ExpertCount
            )
        )
        fflush(stdout)
        try server.acceptConnections()
    }
}
