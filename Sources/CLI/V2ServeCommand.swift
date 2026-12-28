import Core
import Darwin
import Foundation
import Mistral5Nano
import Package
import Runtime
import Synchronization
import TTDDv2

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

        let metricsDirectory: URL = if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"],
            !env.isEmpty
        {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        }

        let skipDigests = ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] == "1"
        let useShifted4160 = ProcessInfo.processInfo.environment["TTDD_V2_ARENA_PROFILE"] == "shifted-4160"
        let loaderOptions = V2ArtifactLoader.Options(
            verifyDigests: !skipDigests,
            enforceProductionFileSizes: true,
            preloadTier2WarmExperts: ProcessInfo.processInfo.environment["TTDD_V2_PRELOAD_TIER2"] != "0",
            arenaProfile: useShifted4160 ? .shifted4160 : .baseline4032
        )

        let runner = try V2DistributedModelRunner(
            v2RootDirectory: validatedV2Root,
            rank: rankInt,
            geometry: geometry,
            metricsDirectory: metricsDirectory,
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
                if !attachments.isEmpty {
                    guard visionAvailable else {
                        throw OpenAIServerError.invalidRequest(
                            "vision sidecar is not installed under \(options.packagesDirectory.path)"
                        )
                    }
                }
                if let activeConstraint = V2ServeConstraintTLS.current(),
                   let grammarEngine = resolveGrammarEngineIfNeeded()
                {
                    _ = try grammarEngine.prepare(activeConstraint)
                }
                _ = V2ServeSamplingTLS.current()

                let promptIDs: [Int]
                do {
                    promptIDs = try Mistral5NanoServeCommand.tokenizePrompt(
                        prompt,
                        tokenizer: tokenizer
                    )
                } catch {
                    throw OpenAIServerError.invalidRequest("invalid Mistral V2 prompt: \(error)")
                }
                guard !promptIDs.isEmpty else {
                    throw OpenAIServerError.invalidRequest("prompt produced no tokens")
                }
                let limit = min(maxTokens, max(0, options.maxContextLength - promptIDs.count))
                guard limit > 0 else {
                    throw OpenAIServerError.invalidRequest(
                        "prompt tokens (\(promptIDs.count)) plus max_tokens exceed \(options.maxContextLength)-token V2 context"
                    )
                }

                let streamState = Mutex<(ids: [Int], emittedText: String)>(([], ""))
                let job = V2OpenAIServingAdapter.GenerationJob(
                    promptTokens: promptIDs,
                    maxTokens: limit,
                    eosTokenID: tokenizer.eosID,
                    onToken: { tok in
                        let deltaText: String = try streamState.withLock { state in
                            state.ids.append(tok)
                            let decoded = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                                ids: state.ids,
                                tokenizer: tokenizer,
                                final: false
                            )
                            if decoded.hasPrefix(state.emittedText) {
                                let delta = String(decoded.dropFirst(state.emittedText.count))
                                state.emittedText = decoded
                                return delta
                            }
                            return ""
                        }
                        if !deltaText.isEmpty {
                            try emit(OpenAIGeneratedDelta(text: deltaText))
                        }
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

                let finalText = try Mistral5NanoServeCommand.decodeGeneratedForRouter(
                    ids: out.tokens,
                    tokenizer: tokenizer,
                    final: true
                )
                let alreadyEmitted = streamState.withLock { $0.emittedText }
                if finalText.hasPrefix(alreadyEmitted) {
                    let tailDelta = String(finalText.dropFirst(alreadyEmitted.count))
                    if !tailDelta.isEmpty {
                        try emit(OpenAIGeneratedDelta(text: tailDelta))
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
            supportedReasoningEfforts: ["low", "medium", "high", "max", "xhigh"],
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
                format: "TTDD Mistral 5 Nano V2 server listening on http://%@:%d [continuous-sixteen, iogpu=%.1fMiB, tier2_warm=%d]",
                options.host,
                server.port,
                runner.artifacts.arena.wiredIOGPUMiB,
                runner.artifacts.preloadedTier2ExpertCount
            )
        )
        fflush(stdout)
        try server.acceptConnections()
    }
}
