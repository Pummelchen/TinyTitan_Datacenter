import Foundation
import Core
import Package
import Runtime

public enum RunModelCLIError: Error, Equatable, Sendable {
    case missingRequiredOption(String)
    case invalidOptionValue(String, String)
    case unknownOption(String)
}

public enum RunModelGateError: Error, Equatable, Sendable, CustomStringConvertible {
    case executionTimedOut(seconds: Int)
    case incompleteMeasurementWindow
    case resourceOrSwapLimitsExceeded
    case targetHiddenWidth(Int)

    public var description: String {
        switch self {
        case .executionTimedOut(let seconds):
            "whole execution timed out after \(seconds) seconds"
        case .incompleteMeasurementWindow:
            "qualification failed: decode measurement window is incomplete"
        case .resourceOrSwapLimitsExceeded:
            "qualification failed: one or more ranks exceeded memory or zero-swap limits"
        case .targetHiddenWidth(let count):
            "target-hidden dump refused: residual width \(count) is not 10240"
        }
    }
}

public struct RunModelOptions: Equatable, Sendable {
    public let rank: Rank
    public let promptTokens: [Int]
    public let decodeWarmup: Int
    public let decodeWindow: Int?
    public let maxTokens: Int
    public let packagesRoot: URL
    public let cacheCapacity: Int
    public let checkpointInterval: Int
    public let maxJournalEntries: Int
    public let maxJournalBytes: Int
    public let journalPath: String?
    public let resumeFromJournal: Bool
    public let mtpK: Int
    public let timeoutSeconds: Int
    public let requireQualification: Bool
    public let outputPath: URL?
    public let anePrefillRoot: URL?
    public let targetHiddenDump: URL?
    public let mtpDraftFieldsDir: URL?

    public static func defaultPackagesRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid", directoryHint: .isDirectory)
    }

    public static func parse(_ args: [String]) throws -> RunModelOptions {
        var rank: Rank?
        var promptTokens: [Int]?
        var decodeWarmup = 0
        var decodeWindow: Int?
        var maxTokens = 32
        var packagesRoot = defaultPackagesRoot()
        var cacheCapacity = 3_392
        var checkpointInterval = 0
        var maxJournalEntries = 4
        var maxJournalBytes = 512 * 1024 * 1024
        var journalPath: String?
        var resumeFromJournal = false
        var mtpK = 0
        var timeoutSeconds = 10
        var requireQualification = false
        var outputPath: URL?
        var anePrefillRoot: URL?
        var targetHiddenDump: URL?
        var mtpDraftFieldsDir: URL?

        var i = 0
        func nextValue(_ flag: String) throws -> String {
            i += 1
            guard i < args.count else { throw RunModelCLIError.missingRequiredOption(flag) }
            return args[i]
        }

        while i < args.count {
            let flag = args[i]
            switch flag {
            case "--rank":
                let raw = try nextValue(flag)
                guard let v = UInt8(raw), let r = Rank(rawValue: v) else {
                    throw RunModelCLIError.invalidOptionValue(flag, raw)
                }
                rank = r
            case "--prompt-tokens":
                let raw = try nextValue(flag)
                let parsed = try raw.split(separator: ",").map { part -> Int in
                    guard let tok = Int(part.trimmingCharacters(in: .whitespaces)), tok >= 0 else {
                        throw RunModelCLIError.invalidOptionValue(flag, raw)
                    }
                    return tok
                }
                guard !parsed.isEmpty else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                promptTokens = parsed
            case "--max-tokens":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                maxTokens = v
            case "--decode-warmup":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v >= 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                decodeWarmup = v
            case "--decode-window":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                decodeWindow = v
            case "--packages":
                let raw = try nextValue(flag)
                packagesRoot = URL(fileURLWithPath: raw, isDirectory: true)
            case "--cache-capacity":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                cacheCapacity = v
            case "--checkpoint-interval":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v >= 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                checkpointInterval = v
            case "--max-journal-entries":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                maxJournalEntries = v
            case "--max-journal-bytes":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                maxJournalBytes = v
            case "--journal-path":
                journalPath = try nextValue(flag)
            case "--resume-from-journal":
                resumeFromJournal = true
            case "--mtp-k":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v >= 0, v <= 3 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                mtpK = v
            case "--timeout":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                timeoutSeconds = v
            case "--require-qualification":
                requireQualification = true
            case "--output":
                let raw = try nextValue(flag)
                outputPath = URL(fileURLWithPath: raw)
            case "--ane-prefill":
                let raw = try nextValue(flag)
                guard !raw.isEmpty else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                anePrefillRoot = URL(fileURLWithPath: raw, isDirectory: true)
            case "--dump-target-hidden":
                let raw = try nextValue(flag)
                guard !raw.isEmpty else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                targetHiddenDump = URL(fileURLWithPath: raw)
            case "--dump-mtp-draft-fields":
                let raw = try nextValue(flag)
                guard !raw.isEmpty else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                mtpDraftFieldsDir = URL(fileURLWithPath: raw)
            default:
                throw RunModelCLIError.unknownOption(flag)
            }
            i += 1
        }

        guard let resolvedRank = rank else { throw RunModelCLIError.missingRequiredOption("--rank") }
        guard let resolvedTokens = promptTokens else { throw RunModelCLIError.missingRequiredOption("--prompt-tokens") }

        guard decodeWarmup <= maxTokens - 1, (decodeWindow ?? 0) <= maxTokens - 1 - decodeWarmup else {
            throw RunModelCLIError.invalidOptionValue("--max-tokens", "must include the prefill token, warmup and measurement window")
        }

        return RunModelOptions(
            rank: resolvedRank,
            promptTokens: resolvedTokens,
            decodeWarmup: decodeWarmup,
            decodeWindow: decodeWindow,
            maxTokens: maxTokens,
            packagesRoot: packagesRoot,
            cacheCapacity: cacheCapacity,
            checkpointInterval: checkpointInterval,
            maxJournalEntries: maxJournalEntries,
            maxJournalBytes: maxJournalBytes,
            journalPath: journalPath,
            resumeFromJournal: resumeFromJournal,
            mtpK: mtpK,
            timeoutSeconds: timeoutSeconds,
            requireQualification: requireQualification,
            outputPath: outputPath,
            anePrefillRoot: anePrefillRoot,
            targetHiddenDump: targetHiddenDump,
            mtpDraftFieldsDir: mtpDraftFieldsDir
        )
    }
}

public struct RunModelReport: Codable, Equatable, Sendable {
    public let rank: UInt8
    public let promptTokenCount: Int
    public let generatedTokens: [Int]
    public let prefillSeconds: Double
    public let decodeSeconds: Double
    public let decodeTokensPerSecond: Double
    public let peakPhysicalFootprintBytes: UInt64
    public let swapUsedBytes: UInt64
    public let journalEntryCount: Int
    public let journalEvictedCount: Int
    public let latestCheckpointID: String?
    public let lastLayerGPUSeconds: Double
    public let lastLayerNVMeSeconds: Double
    public let lastLayerOtherSeconds: Double
    public let timingBreakdownSeconds: [String: Double]?
    public let gpuProfile: [String: DistributedGPUProfileEntry]?
    public let stepDurationsSeconds: [String: Double]?
    public let cacheHits: UInt64?
    public let cacheMisses: UInt64?
    public let cacheMissBytes: UInt64?
    public let prefetchDepth: Int?
    public let prefetchPredictions: Int?
    public let prefetchScheduled: Int?
    public let prefetchServed: Int?
    public let mtpProposed: Int?
    public let mtpAccepted: Int?
    public let mtpDraftSeconds: Double?
    public let mtpDraftedTokens: [Int]?
    public let decodeMeasurement: ClusterDecodeMeasurement?
}

public enum RunModelCommand {
    public static func run(options: RunModelOptions) throws -> RunModelReport {
        let runtime = ProductionRuntimeAbortBox()
        return try ProductionRuntime.withWholeExecutionWatchdog(
            timeoutSeconds: options.timeoutSeconds,
            abort: { try runtime.abort() },
            operation: { try execute(options: options, runtime: runtime) }
        )
    }

    static func validateQualification(
        measurement: ClusterDecodeMeasurement?, required: Bool
    ) throws {
        guard required else { return }
        guard let measurement, measurement.windowComplete else {
            throw RunModelGateError.incompleteMeasurementWindow
        }
        guard measurement.allRanksWithinMemoryAndSwapLimits else {
            throw RunModelGateError.resourceOrSwapLimitsExceeded
        }
    }

    static func acceptedMTPDraftCount(
        drafts: [Int], emitted: [DistributedModelStepResult]
    ) -> Int {
        var accepted = 0
        while accepted < drafts.count, accepted < emitted.count,
            emitted[accepted].outputToken == drafts[accepted]
        {
            accepted += 1
        }
        return accepted
    }

    static func restoreMTPStateAfterVerification(
        state: MTPDraftState,
        preProposal: MTPDraftStateSnapshot,
        proposals: [MTPDraftStateSnapshot],
        accepted: Int
    ) {
        guard accepted < proposals.count else { return }
        state.restore(accepted == 0 ? preProposal : proposals[accepted - 1])
    }

    static func acceptedK1Commit(
        emitted: [DistributedModelStepResult],
        proposalCount: Int,
        residual: [Float16]?
    ) -> (token: Int, hidden: [Float])? {
        guard proposalCount == 1, emitted.count == 2, let residual else { return nil }
        return (emitted[0].outputToken, residual.map(Float.init))
    }

    static func encodedTargetHidden(_ residual: [Float16]) throws -> Data {
        let expected = DistributedLayerExecutor.hcStreams * DistributedLayerExecutor.hiddenDim
        guard residual.count == expected else {
            throw RunModelGateError.targetHiddenWidth(residual.count)
        }
        var bits = residual.map { $0.bitPattern.littleEndian }
        return Data(bytes: &bits, count: bits.count * MemoryLayout<UInt16>.stride)
    }

    // Writes the captured first-draft stage tensors as flat little-endian fields
    // under a contained directory, mirroring the TT first-draft golden layout so the
    // TTDD and TT ordered-field sequences can be diffed element-for-element.
    static func writeMTPDraftFields(
        _ fields: [(name: String, values: [Float])],
        directory: URL, under root: URL,
        boundaryToken: Int, draftToken: Int, promptTokens: [Int]
    ) throws {
        for field in fields {
            let safeFile = try PathContainment.resolveContainedOutputFile(
                directory.appending(path: field.name + ".f32"), under: root
            )
            try FileManager.default.createDirectory(
                at: safeFile.deletingLastPathComponent(), withIntermediateDirectories: true
            )
            var words = field.values.map { $0.bitPattern.littleEndian }
            try Data(bytes: &words, count: words.count * MemoryLayout<UInt32>.stride)
                .write(to: safeFile, options: .atomic)
        }
        struct FieldIndex: Encodable {
            let name: String
            let count: Int
        }
        struct DraftFieldManifest: Encodable {
            let format: String
            let boundaryToken: Int
            let draftToken: Int
            let promptTokenIDs: [Int]
            let fields: [FieldIndex]
        }
        let manifest = DraftFieldManifest(
            format: "ttdd-mtp-draft-fields-v1",
            boundaryToken: boundaryToken, draftToken: draftToken,
            promptTokenIDs: promptTokens,
            fields: fields.map { FieldIndex(name: $0.name, count: $0.values.count) }
        )
        let manifestURL = try PathContainment.resolveContainedOutputFile(
            directory.appending(path: "manifest.json"), under: root
        )
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(to: manifestURL, options: .atomic)
    }

    private static func execute(
        options: RunModelOptions, runtime runtimeBox: ProductionRuntimeAbortBox
    ) throws -> RunModelReport {
        let initialSwap = try SessionState.swapObservation()
        let runtime = try ProductionRuntime.loadAndConnect(
            rank: options.rank,
            packagesRoot: options.packagesRoot,
            cacheCapacity: options.cacheCapacity,
            timeoutSeconds: options.timeoutSeconds,
            observeRoutedActivations: false,
            anePrefillRoot: options.anePrefillRoot
        )
        try runtimeBox.set { try runtime.abort() }
        guard !runtimeBox.isAborted else {
            throw RunModelGateError.executionTimedOut(seconds: options.timeoutSeconds)
        }
        runtime.backend.enableExpertRollbackBackups = false
        let config = DistributedModelRunConfiguration(
            perTokenRollbackCheckpoint: false
        )
        let ttddRoot = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
        let persistentJournal: PersistentStateJournal? = try options.journalPath.map { rel in
            try PersistentStateJournal(
                nodeRoot: ttddRoot,
                relativePath: rel,
                maxEntries: options.maxJournalEntries,
                maxTotalBytes: options.maxJournalBytes
            )
        }
        let journal = try BoundedStateJournal(
            maxEntries: options.maxJournalEntries,
            maxTotalBytes: options.maxJournalBytes
        )

        return try CoordinatedAbort.run(abort: runtimeBox.abort) {
            let runner = try DistributedModelRunner(
                backend: runtime.backend,
                transport: runtime.coordinatedTransport,
                layerExecutor: runtime.executor,
                configuration: config
            )
            var window = DecodeMeasurementWindow(warmup: options.decodeWarmup, limit: options.decodeWindow)

            let mtpAdapter: MTPDraftPrimitiveAdapter?
            let mtpState: MTPDraftState?
            if options.mtpK > 0 {
                let tensors = try MTPBF16TensorAdapter(
                    overlayRoot: MTPDraftHead.defaultOverlayDirectory(rank: options.rank)
                )
                tensors.metalContext = runtime.backend.metalContext
                mtpAdapter = MTPDraftPrimitiveAdapter(tensors: tensors)
                mtpState = MTPDraftState()
            } else {
                mtpAdapter = nil
                mtpState = nil
            }

            let prefillSeconds: Double
            let prefillPeak: UInt64
            var generated: [Int] = []
            var canDecode = true
            if options.resumeFromJournal, let persistentJournal, let restored = try persistentJournal.restore() {
                try runner.restore(restored.checkpoint)
                prefillSeconds = 0
                prefillPeak = try SessionState.lifetimePhysicalFootprintPeakBytes()
                if let tok = restored.checkpoint.lastOutputToken {
                    generated.append(tok)
                }
            } else {
                let tPrefillStart = DispatchTime.now().uptimeNanoseconds
                let prefillResults = try runner.prefill(
                    tokens: options.promptTokens,
                    onPromptHidden: { tokenIdx, hiddenRes in
                        guard let mtpAdapter, let mtpState else { return }
                        let nextTok = options.promptTokens[tokenIdx + 1]
                        let emb = try runtime.backend.embeddingRow(
                            token: nextTok, vocabularySize: config.vocabularySize
                        )
                        var broadcastEmb = emb.isEmpty ? [Float](repeating: 0, count: 2_560) : emb
                        let shardSize = config.vocabularySize / 4
                        guard let root = Rank(rawValue: UInt8(nextTok / shardSize)) else {
                            throw DistributedModelRunnerError.invalidToken(nextTok)
                        }
                        try runtime.coordinatedTransport.broadcastFP32(&broadcastEmb, root: root)
                        _ = try mtpAdapter.draft(
                            hidden: hiddenRes.map(Float.init),
                            embedding: broadcastEmb,
                            state: mtpState,
                            lmHead: { _ in [0] }
                        )
                    }
                )
                prefillSeconds = Double(DispatchTime.now().uptimeNanoseconds - tPrefillStart) / 1_000_000_000.0
                prefillPeak = try SessionState.lifetimePhysicalFootprintPeakBytes()
                if let last = prefillResults.last {
                    generated.append(last.outputToken)
                    canDecode = !last.shouldStop
                } else {
                    canDecode = false
                }
            }

            if let dumpURL = options.targetHiddenDump {
                let safeDump = try PathContainment.resolveContainedOutputFile(dumpURL, under: ttddRoot)
                try FileManager.default.createDirectory(
                    at: safeDump.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                try Self.encodedTargetHidden(runner.residual).write(to: safeDump, options: .atomic)
            }

            var mtpProposedTotal = 0
            var mtpAcceptedTotal = 0
            var mtpDraftedTokens: [Int] = []
            var mtpDraftNs: UInt64 = 0
            var mtpFirstDraftFields: [(name: String, values: [Float])] = []
            var mtpDraftFieldSink: ((String, [Float]) -> Void)? =
                options.mtpDraftFieldsDir == nil
                ? nil
                : { name, values in
                    mtpFirstDraftFields.append((name, values))
                }
            runtime.backend.resetTimingTelemetry()
            runtime.executor.resetStepDurations()
            let tDecodeStart = DispatchTime.now().uptimeNanoseconds
            var decodeSteps = 0
            if canDecode {
                while generated.count < options.maxTokens {
                    let stepStart = DispatchTime.now().uptimeNanoseconds
                    let emitted: [DistributedModelStepResult]
                    if let mtpAdapter, let mtpState, options.mtpK > 0, let lastTok = runner.lastOutputToken,
                        options.maxTokens - generated.count > 1
                    {
                        let k = min(options.mtpK, options.maxTokens - generated.count - 1)
                        var drafts: [Int] = []
                        drafts.reserveCapacity(k)
                        let mtpPreProposal = MTPDraftStateSnapshot(state: mtpState)
                        var mtpSnapshots: [MTPDraftStateSnapshot] = []
                        mtpSnapshots.reserveCapacity(k)
                        var draftHidden = runner.residual.map(Float.init)
                        var draftTok = lastTok
                        for _ in 0..<k {
                            let emb = try runtime.backend.embeddingRow(
                                token: draftTok, vocabularySize: config.vocabularySize
                            )
                            var broadcastEmb = emb.isEmpty ? [Float](repeating: 0, count: 2_560) : emb
                            let shardSize = config.vocabularySize / 4
                            guard let root = Rank(rawValue: UInt8(draftTok / shardSize)) else {
                                throw DistributedModelRunnerError.invalidToken(draftTok)
                            }
                            try runtime.coordinatedTransport.broadcastFP32(&broadcastEmb, root: root)
                            let tDraft0 = DispatchTime.now().uptimeNanoseconds
                            var draftedToken = 0
                            let isFirstDraft = mtpDraftedTokens.isEmpty
                            let boundaryToken = draftTok
                            let draftResult = try mtpAdapter.draft(
                                hidden: draftHidden,
                                embedding: broadcastEmb,
                                state: mtpState,
                                lmHead: { mixedHidden in
                                    let decision = try runtime.backend.finalDecisionFromHidden(
                                        hidden: mixedHidden,
                                        vocabularySize: config.vocabularySize,
                                        transport: runtime.coordinatedTransport
                                    )
                                    draftedToken = decision.token
                                    return [decision.logit]
                                },
                                stageSink: isFirstDraft ? mtpDraftFieldSink : nil
                            )
                            mtpDraftNs += DispatchTime.now().uptimeNanoseconds - tDraft0
                            mtpSnapshots.append(MTPDraftStateSnapshot(state: mtpState))
                            draftHidden = draftResult.residual
                            drafts.append(draftedToken)
                            mtpDraftedTokens.append(draftedToken)
                            if isFirstDraft, let fieldsDir = options.mtpDraftFieldsDir {
                                mtpDraftFieldSink = nil
                                try Self.writeMTPDraftFields(
                                    mtpFirstDraftFields,
                                    directory: fieldsDir, under: ttddRoot,
                                    boundaryToken: boundaryToken, draftToken: draftedToken,
                                    promptTokens: options.promptTokens
                                )
                            }
                            draftTok = draftedToken
                        }
                        mtpProposedTotal += drafts.count
                        emitted = try runner.verifySpeculative(draftTokens: drafts)
                        let accepted = acceptedMTPDraftCount(drafts: drafts, emitted: emitted)
                        mtpAcceptedTotal += accepted
                        restoreMTPStateAfterVerification(
                            state: mtpState,
                            preProposal: mtpPreProposal,
                            proposals: mtpSnapshots,
                            accepted: accepted
                        )
                        if let commit = acceptedK1Commit(
                            emitted: emitted,
                            proposalCount: drafts.count,
                            residual: runner.speculativeCommitResidual
                        ) {
                            let emb = try runtime.backend.embeddingRow(
                                token: commit.token, vocabularySize: config.vocabularySize
                            )
                            var broadcastEmb = emb.isEmpty ? [Float](repeating: 0, count: 2_560) : emb
                            let shardSize = config.vocabularySize / 4
                            guard let root = Rank(rawValue: UInt8(commit.token / shardSize)) else {
                                throw DistributedModelRunnerError.invalidToken(commit.token)
                            }
                            try runtime.coordinatedTransport.broadcastFP32(&broadcastEmb, root: root)
                            try mtpAdapter.commit(
                                hidden: commit.hidden,
                                embedding: broadcastEmb,
                                state: mtpState
                            )
                        }
                    } else {
                        emitted = [try runner.decode()]
                    }
                    let stepEnd = DispatchTime.now().uptimeNanoseconds
                    var stopped = false
                    for step in emitted {
                        if generated.count >= options.maxTokens { break }
                        generated.append(step.outputToken)
                        decodeSteps += 1
                        if options.checkpointInterval > 0 && decodeSteps % options.checkpointInterval == 0 {
                            let cp = try runner.checkpoint()
                            if let persistentJournal {
                                _ = try persistentJournal.record(cp)
                            } else {
                                _ = try journal.record(cp)
                            }
                        }
                        window.record(
                            step: decodeSteps, position: step.position, startedAt: stepStart,
                            finishedAt: stepEnd)
                        if step.shouldStop {
                            stopped = true
                            break
                        }
                    }
                    if stopped { break }
                }
            }
            let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - tDecodeStart) / 1_000_000_000.0
            let decodeTokPerSec = decodeSeconds > 0 ? Double(decodeSteps) / decodeSeconds : 0.0
            let peakFootprint = try SessionState.lifetimePhysicalFootprintPeakBytes()
            let finalSwap = try SessionState.swapObservation()
            guard finalSwap.pagesOut >= initialSwap.pagesOut else {
                throw DecodeMeasurementError.invalidCounter("vm.swapouts")
            }
            struct RunIdentity: Encodable {
                let prompt: [Int]
                let generated: [Int]
                let maxTokens: Int
                let warmup: Int
                let window: Int?
                let cacheCapacity: Int
                let checkpointInterval: Int
            }
            let identity = RunIdentity(
                prompt: options.promptTokens, generated: generated, maxTokens: options.maxTokens,
                warmup: options.decodeWarmup, window: options.decodeWindow,
                cacheCapacity: options.cacheCapacity, checkpointInterval: options.checkpointInterval)
            let local = RankDecodeMeasurement(
                rank: options.rank.rawValue,
                runDigest: .sha256(
                    domain: "ttdd.decode.measurement.v1",
                    content: try CanonicalJSON.encode(identity)),
                window: window, prefillLifetimePeakBytes: prefillPeak, lifetimePeakBytes: peakFootprint,
                initialSwapUsedBytes: initialSwap.usedBytes, finalSwapUsedBytes: finalSwap.usedBytes,
                hostPagesSwappedOut: finalSwap.pagesOut - initialSwap.pagesOut
            )
            let measurement = try ClusterDecodeMeasurement(
                warmup: options.decodeWarmup, limit: options.decodeWindow,
                ranks: runtime.coordinatedTransport.gatherRunMeasurements(local))
            try validateQualification(measurement: measurement, required: options.requireQualification)

            let ledger = runtime.backend.timingLedger
            let gpuSec = Double(ledger.filter { $0.resource == .gpu }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds }) / 1_000_000_000.0
            let nvmeSec = Double(ledger.filter { $0.resource == .nvme }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds }) / 1_000_000_000.0
            let otherSec =
                Double(ledger.filter { $0.resource != .gpu && $0.resource != .nvme }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds })
                / 1_000_000_000.0
            var breakdownNs: [String: UInt64] = [:]
            for entry in ledger {
                breakdownNs[entry.operation, default: 0] += entry.durationNanoseconds
            }
            let breakdownSec = breakdownNs.mapValues { Double($0) / 1_000_000_000.0 }

            let report = RunModelReport(
                rank: options.rank.rawValue,
                promptTokenCount: options.promptTokens.count,
                generatedTokens: generated,
                prefillSeconds: prefillSeconds,
                decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeTokPerSec,
                peakPhysicalFootprintBytes: peakFootprint,
                swapUsedBytes: finalSwap.usedBytes,
                journalEntryCount: persistentJournal?.count ?? journal.count,
                journalEvictedCount: persistentJournal?.evictedCount ?? journal.evictedCount,
                latestCheckpointID: (persistentJournal?.latest() ?? journal.latest())?.checkpointID.hex,
                lastLayerGPUSeconds: gpuSec,
                lastLayerNVMeSeconds: nvmeSec,
                lastLayerOtherSeconds: otherSec,
                timingBreakdownSeconds: breakdownSec,
                gpuProfile: runtime.backend.gpuProfileSnapshot(),
                stepDurationsSeconds: runtime.executor.stepDurationSnapshot(),
                cacheHits: runtime.executor.cacheTelemetry.hits,
                cacheMisses: runtime.executor.cacheTelemetry.misses,
                cacheMissBytes: runtime.executor.cacheTelemetry.missBytes,
                prefetchDepth: runtime.executor.prefetchDepth,
                prefetchPredictions: runtime.executor.prefetchPredictions,
                prefetchScheduled: runtime.backend.prefetchTelemetry.scheduled > 0
                    ? runtime.backend.prefetchTelemetry.scheduled : nil,
                prefetchServed: runtime.backend.prefetchTelemetry.served > 0
                    ? runtime.backend.prefetchTelemetry.served : nil,
                mtpProposed: mtpProposedTotal > 0 ? mtpProposedTotal : nil,
                mtpAccepted: mtpProposedTotal > 0 ? mtpAcceptedTotal : nil,
                mtpDraftSeconds: mtpProposedTotal > 0 ? Double(mtpDraftNs) / 1_000_000_000.0 : nil,
                mtpDraftedTokens: mtpDraftedTokens.isEmpty ? nil : mtpDraftedTokens,
                decodeMeasurement: measurement
            )

            if let outputURL = options.outputPath {
                guard !runtimeBox.isAborted else {
                    throw RunModelGateError.executionTimedOut(seconds: options.timeoutSeconds)
                }
                let safeURL = try PathContainment.resolveContainedOutputFile(outputURL, under: ttddRoot)
                try FileManager.default.createDirectory(
                    at: safeURL.deletingLastPathComponent(),
                    withIntermediateDirectories: true
                )
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                try encoder.encode(report).write(to: safeURL, options: .atomic)
            }
            return report
        }
    }
}
