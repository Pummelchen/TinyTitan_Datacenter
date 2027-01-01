import Core
import Darwin
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import TB4Net
import Transport

public struct Mistral5NanoBatchServingReport: Codable, Sendable {
    public let rank: Int
    public let sequences: Int
    public let tokensPerSequence: Int
    public let totalPositions: Int
    public let warmSeconds: Double
    public let seconds: Double
    public let secondsPerPosition: Double
    public let expertCacheHits: Int
    public let expertCacheMisses: Int
    public let maximumResidentBytes: UInt64?
}

public struct Mistral5NanoBatch64CheckReport: Codable, Sendable {
    public let rank: Int
    public let tokens: Int
    public let logitsPerToken: Int
    public let maxDiff: Float
    public let hiddenDiff: Float
}

public struct Mistral5NanoBatch64TargetBenchReport: Codable, Sendable {
    public let rank: Int
    public let promptTokens: Int
    public let tokens: Int
    public let seconds: Double
    public let secondsPerPosition: Double
    public let expertCacheHits: Int
    public let expertCacheMisses: Int
    public let maximumResidentBytes: UInt64?
}

public struct Mistral5NanoBatch8TargetBenchReport: Codable, Sendable {
    public let rank: Int
    public let promptTokens: Int
    public let calls: Int
    public let seconds: Double
    public let secondsPerCall: Double
    public let secondsPerPosition: Double
}

public struct Mistral5NanoBatch8CheckReport: Codable, Sendable {
    public let rank: Int
    public let tokens: [Int]
    public let logitsPerToken: Int
    public let maxDiffs: [Float]
    public let singleSeconds: Double
    public let batchSeconds: Double
    public let argmaxSeconds: Double
}

public struct Mistral5NanoBatch4CheckReport: Codable, Sendable {
    public let rank: Int
    public let tokens: [Int]
    public let logitsPerToken: Int
    public let maxDiffs: [Float]
    public let singleSeconds: Double
    public let batchSeconds: Double
}

public struct Mistral5NanoBatch2BenchReport: Codable, Sendable {
    public let rank: Int
    public let tokens: Int
    public let singleGreedySeconds: Double
    public let singleGreedyWithHiddenSeconds: Double
    public let batchPairSeconds: Double
    public let batchPairWithHiddenSeconds: Double
    public let singleTokensPerSecond: Double
    public let batchTokensPerSecond: Double
}

public struct Mistral5NanoSpeculativeReport: Codable, Sendable {
    public let rank: Int
    public let promptTokens: Int
    public let generatedTokenIDs: [Int]
    public let decodeSeconds: Double
    public let decodeTokensPerSecond: Double
    public let acceptedDrafts: Int
    public let rejectedDrafts: Int
    public let targetPairSeconds: Double
    public let mtpProposalSeconds: Double
    public let mtpPrefixUpdateSeconds: Double
    public let snapshotSeconds: Double
    public let rollbackReplaySeconds: Double
    public let highConfidenceSteps: Int
    public let lowConfidenceSteps: Int
    public let highAcceptedDrafts: Int
    public let highRejectedDrafts: Int
    public let targetExpertReadSeconds: Double
    public let targetExpertReadCount: Int
}

public struct Mistral5NanoBatch2CheckReport: Codable, Sendable {
    public let rank: Int
    public let tokenA: Int
    public let tokenB: Int
    public let logitsPerToken: Int
    public let maxDiffA: Float
    public let maxDiffB: Float
    public let singleSeconds: Double
    public let batchSeconds: Double
}

public struct Mistral5NanoMTPEvalReport: Codable, Sendable {
    public struct Evaluation: Codable, Sendable {
        public let position: Int
        public let target: [Int]
        public let drafts: [Int]
        public let matches: [Bool]
        public let draftSeconds: Double
    }
    public let rank: Int
    public let promptTokens: Int
    public let generatedTokenIDs: [Int]
    public let evaluations: [Evaluation]
}

public struct Mistral5NanoServeControlCheckReport: Codable, Sendable {
    public let rank: Int
    public let received: Bool
    public let prompts: [[Int]]
    public let maxTokens: Int
    public let temperature: Float
    public let topK: Int?
    public let seed: UInt64
    public let eosID: Int
}

public struct Mistral5NanoRunReport: Codable, Sendable {
    public let rank: Int
    public let promptTokens: Int
    public let prefillSeconds: Double
    public let prefillTokensPerSecond: Double
    public let generatedTokens: Int
    public let decodeSeconds: Double
    public let decodeTokensPerSecond: Double
    public let generatedText: String
    public let generatedTokenIDs: [Int]
    public let residentBytes: UInt64?
    public let maxResidentBytes: UInt64?
    public let expertCacheHits: Int?
    public let expertCacheMisses: Int?
    public let auditSeedPosition: Int?
}

public enum Mistral5NanoRunCommand {
    public static func run(arguments: [String]) throws {
        AppleSiliconThreading.configureProcessThreading()
        AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 1)
        var rankValue: UInt8?
        var packageRoot: String?
        var prompt: String?
        var maxTokens = 64
        var kvCacheDirectory: String?
        var expertCacheSlots = 1
        var timeoutSeconds = 120
        var temperature: Float = 0
        var topK: Int?
        var reasoningEffort = Mistral5NanoSamplingPolicy.defaultReasoningEffort
        var seed: UInt64 = 0
        var auditSeedPosition: Int?
        var requestCount = 1
        var pairedRequests = false
        var mtpEvalDrafts = 0
        var batch2Check = false
        var batch2Bench = false
        var batch4Check = false
        var batch8Check = false
        var mtpSpeculate = false
        var mtpSpeculate3 = false
        var batch4Speculate = false
        var batch8Speculate = false
        var batch8AdaptiveMargin: Float?
        var index = 0
        while index < arguments.count {
            let option = arguments[index]
            guard index + 1 < arguments.count else {
                throw RunModelCLIError.invalidOptionValue(
                    option, "missing value")
            }
            let value = arguments[index + 1]
            switch option {
            case "--rank":
                guard let parsed = UInt8(value), let rank = Rank(rawValue: parsed)
                else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected rank 0..<4")
                }
                rankValue = rank.rawValue
            case "--package-root":
                packageRoot = value
            case "--prompt":
                prompt = value
            case "--max-tokens":
                guard let parsed = Int(value), parsed >= 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected nonnegative integer")
                }
                maxTokens = parsed
            case "--kv-cache-dir":
                kvCacheDirectory = value
            case "--expert-cache-slots":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected positive integer")
                }
                expertCacheSlots = parsed
            case "--timeout":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected positive integer")
                }
                timeoutSeconds = parsed
            case "--temperature":
                guard let parsed = Float(value), parsed.isFinite, parsed >= 0
                else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected nonnegative finite number")
                }
                temperature = parsed
            case "--top-k":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected positive integer")
                }
                topK = parsed
            case "--reasoning-effort":
                guard ["low", "high", "max"].contains(value) else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected low, high, or max")
                }
                reasoningEffort = value
            case "--repeat-requests":
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected positive integer")
                }
                requestCount = parsed
            case "--paired-requests":
                guard value == "2" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 2")
                }
                pairedRequests = true
            case "--mtp-eval":
                guard let parsed = Int(value), parsed > 0, parsed <= 3 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1..3 draft tokens")
                }
                mtpEvalDrafts = parsed
            case "--batch2-check":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1")
                }
                batch2Check = true
            case "--batch2-bench":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1")
                }
                batch2Bench = true
            case "--batch4-check":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1")
                }
                batch4Check = true
            case "--batch8-check":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1")
                }
                batch8Check = true
            case "--batch4-speculate":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1 (batch4 K=3)")
                }
                batch4Speculate = true
            case "--batch8-speculate":
                guard value == "1" else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1 (batch8 K=7)")
                }
                batch8Speculate = true
            case "--batch8-adaptive":
                guard let parsed = Float(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected positive logit margin")
                }
                batch8AdaptiveMargin = parsed
            case "--mtp-speculate":
                switch value {
                case "1": mtpSpeculate = true
                case "3": mtpSpeculate3 = true
                default:
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected 1 or 3")
                }
            case "--seed":
                guard let parsed = UInt64(value) else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected unsigned integer")
                }
                seed = parsed
            case "--audit-seed-position":
                guard let parsed = Int(value), parsed >= 0,
                    parsed < Mistral5NanoModelGeometry.contextLength
                else {
                    throw RunModelCLIError.invalidOptionValue(
                        option, "expected context position in 0..<1,048,576")
                }
                auditSeedPosition = parsed
            default:
                throw RunModelCLIError.unknownOption(option)
            }
            index += 2
        }
        if pairedRequests {
            guard temperature == 0, auditSeedPosition == nil, requestCount == 1,
                mtpEvalDrafts == 0, !batch2Check, !batch4Check, !batch8Check,
                !batch2Bench, !mtpSpeculate, !mtpSpeculate3, !batch4Speculate,
                !batch8Speculate, batch8AdaptiveMargin == nil
            else {
                throw RunModelCLIError.invalidOptionValue(
                    "--paired-requests",
                    "paired mode supports one greedy request only and no MTP eval")
            }
        }
        if mtpSpeculate || mtpSpeculate3 || batch4Speculate || batch8Speculate
            || batch8AdaptiveMargin != nil
        {
            guard temperature == 0, auditSeedPosition == nil, requestCount == 1,
                mtpEvalDrafts == 0, !pairedRequests, !batch2Check,
                !batch4Check, !batch8Check, !batch2Bench
            else {
                throw RunModelCLIError.invalidOptionValue(
                    "--mtp-speculate", "speculation supports one greedy request only")
            }
        }
        if batch2Check {
            guard temperature == 0, auditSeedPosition == nil, requestCount == 1,
                mtpEvalDrafts == 0, !pairedRequests, !batch4Check,
                !batch8Check, !batch2Bench
            else {
                throw RunModelCLIError.invalidOptionValue(
                    "--batch2-check", "batch2 check supports one greedy request only")
            }
        }
        if batch2Bench {
            guard temperature == 0, auditSeedPosition == nil, requestCount == 1,
                mtpEvalDrafts == 0, !pairedRequests, !batch2Check,
                !batch4Check, !batch8Check, !mtpSpeculate, !mtpSpeculate3,
                !batch4Speculate, !batch8Speculate,
                batch8AdaptiveMargin == nil
            else {
                throw RunModelCLIError.invalidOptionValue(
                    "--batch2-bench", "batch2 bench supports one greedy request only")
            }
        }
        if mtpEvalDrafts > 0 {
            guard temperature == 0, auditSeedPosition == nil, requestCount == 1 else {
                throw RunModelCLIError.invalidOptionValue(
                    "--mtp-eval",
                    "MTP evaluation supports one greedy request only")
            }
        }
        guard let rawRank = rankValue, let rank = Rank(rawValue: rawRank),
            let packageRoot, let prompt, !prompt.isEmpty
        else {
            throw RunModelCLIError.invalidOptionValue(
                "run-mistral",
                "usage: ttdd run-mistral --rank <0..3> --package-root <dir> --prompt <text> [--max-tokens N] [--kv-cache-dir <dir>] [--expert-cache-slots N] [--timeout seconds] [--temperature F] [--top-k N] [--reasoning-effort low|high|max] [--seed N] [--audit-seed-position N] [--repeat-requests N] [--paired-requests 2] [--mtp-eval 1..3] [--batch2-check 1] [--batch4-check 1] [--batch8-check 1] [--mtp-speculate 1] [--batch4-speculate 1] [--batch8-speculate 1] [--batch8-adaptive margin]")
        }

        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: packageRoot),
            rank: Int(rank.rawValue))
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let tokenizer: Mistral5NanoTokenizer = try autoreleasepool {
            try Mistral5NanoTokenizer(reader: reader)
        }
        let initialTokenizer: Mistral5NanoTokenizer? = (rank == .zero) ? tokenizer : nil
        Mistral5NanoServeCommand.configureCacheIdentity(
            rank: rank,
            worldSize: 4,
            reader: reader,
            tokenizer: tokenizer,
            templateTag: "mistral-run-chat-v1"
        )
        let fixturePromptTokens: [Int]? = {
            guard auditSeedPosition == nil,
                let path = ProcessInfo.processInfo.environment[
                    "MISTRAL5NANO_PROMPT_IDS_FILE"], !path.isEmpty,
                let data = try? Data(contentsOf: URL(fileURLWithPath: path))
            else { return nil }
            if let object = try? JSONSerialization.jsonObject(with: data)
                as? [String: Any],
                let ids = object["promptIDs"] as? [Int]
            {
                return ids
            }
            if let ids = try? JSONSerialization.jsonObject(with: data) as? [Int] {
                return ids
            }
            let text = String(decoding: data, as: UTF8.self)
            let parsed = text.split(whereSeparator: { $0 == "," || $0 == "\n" || $0 == " " })
                .compactMap { Int($0) }
            return parsed.isEmpty ? nil : parsed
        }()
        let isStandardUnifiedRun =
            ProcessInfo.processInfo.environment["TTDD_NANO_LEGACY_ENGINE"] != "1"
            && auditSeedPosition == nil
            && !pairedRequests
            && mtpEvalDrafts == 0
            && !batch2Check && !batch2Bench && !batch4Check && !batch8Check
            && !mtpSpeculate && !mtpSpeculate3 && !batch4Speculate && !batch8Speculate
            && batch8AdaptiveMargin == nil
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_SERVE_CONTROL_CHECK"] != "1"
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_BATCH_SERVING_CHECK"] != "1"
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_BATCH_SERVING_BENCH"] != "1"
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_BATCH64_CHECK"] != "1"
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_BATCH64_TARGET_BENCH"] != "1"
            && ProcessInfo.processInfo.environment["MISTRAL5NANO_BATCH8_TARGET_BENCH"] != "1"

        if isStandardUnifiedRun {
            let digest = Digest.sha256(Data("TTDD-Mistral5Nano-run-v1".utf8))
            if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
                setenv("TTDD_RING_FP16_ANY", "1", 1)
            }
            let ring = try BidirectionalRingTransport.connect(
                rank: rank,
                topology: .productionThunderbolt(),
                clusterDigest: digest,
                maxPayloadBytes: 4 * 1024 * 1024,
                timeoutSeconds: timeoutSeconds,
                forceFP32Wire: false)
            defer { ring.close() }
            let control = Mistral5NanoServeControl(transport: ring, rank: Int(rank.rawValue))
            let rank0Req: Mistral5NanoServeRequest?
            if let initialTokenizer {
                let pToks: [Int]
                if let fixturePromptTokens {
                    pToks = fixturePromptTokens
                } else {
                    pToks = try initialTokenizer.encodeChat(
                        systemPrompt: TTDDSystemPrompt.quantFinancePrompt,
                        messages: [Mistral5NanoChatMessage(role: .user, content: prompt)],
                        reasoningEffort: reasoningEffort
                    )
                }
                rank0Req = Mistral5NanoServeRequest(
                    requestID: 1,
                    prompts: [pToks],
                    maxTokens: maxTokens,
                    temperature: temperature,
                    topK: topK,
                    seed: seed,
                    eosID: initialTokenizer.eosID
                )
            } else {
                rank0Req = nil
            }
            guard let syncedReq = try control.broadcast(request: rank0Req),
                let promptTokens = syncedReq.prompts.first
            else {
                throw RunModelCLIError.invalidOptionValue("run-mistral", "failed to broadcast prompt tokens")
            }
            let eosID = syncedReq.eosID
            let collectives = Mistral5NanoRingCollectives(transport: ring)
            let kvDir = kvCacheDirectory.map { URL(fileURLWithPath: $0, isDirectory: true) }
            let backend = try NanoDistributedBackend(
                reader: reader,
                collectives: collectives,
                kvDirectory: kvDir
            )
            // Synchronize all 4 ranks after model + optional startup prewarm initialization
            // so rank skew during startup is never charged to req[0]'s prefillSeconds timer.
            try ring.checkpointBarrier(position: 0)
            var reports: [Mistral5NanoRunReport] = []
            reports.reserveCapacity(requestCount)
            for requestIndex in 0..<requestCount {
                if requestIndex > 0 {
                    backend.resetSequence(clearPrefixCache: false)
                }
                backend.experts.resetTelemetry()
                let prefillStart = Date()
                _ = try backend.prefill(tokens: promptTokens, allowPrefixCache: true)
                let prefillSeconds = Date().timeIntervalSince(prefillStart)

                backend.experts.resetTelemetry()
                backend.resetProfile()
                let decodeStart = Date()
                var generated: [Int] = []
                generated.reserveCapacity(maxTokens)
                let mtpMaxDrafts = min(
                    3,
                    max(1, Int(ProcessInfo.processInfo.environment["TTDD_NANO_MTP_K"] ?? "2") ?? 2)
                )
                if backend.mtpDraftEngine != nil && maxTokens >= 2 {
                    let s0 = Mistral5NanoServeSampling(
                        temperature: temperature, topK: topK, topP: 1.0, minP: 0.0, seed: seed
                    )
                    var currentBonus = try backend.sampleNextToken(sampling: s0)
                    generated.append(currentBonus)
                    if currentBonus != eosID {
                        while generated.count < maxTokens {
                            let rem = maxTokens - generated.count
                            if rem == 1 {
                                try backend.advanceSingleToken(token: currentBonus)
                                let sf = Mistral5NanoServeSampling(
                                    temperature: temperature, topK: topK, topP: 1.0, minP: 0.0,
                                    seed: seed &+ UInt64(generated.count)
                                )
                                let lastTok = try backend.sampleNextToken(sampling: sf)
                                if lastTok != eosID { generated.append(lastTok) }
                                break
                            }
                            let baseSampling = Mistral5NanoServeSampling(
                                temperature: temperature, topK: topK, topP: 1.0, minP: 0.0, seed: seed
                            )
                            let stepOut = try backend.stepSpeculativeMTP(
                                currentBonusToken: currentBonus,
                                maxDrafts: min(mtpMaxDrafts, rem - 1),
                                baseSampling: baseSampling,
                                stepSeedBase: seed &+ UInt64(generated.count),
                                eosID: eosID
                            )
                            var hitEOS = false
                            for tok in stepOut.acceptedDrafts + [stepOut.nextBonusToken] {
                                if tok == eosID {
                                    hitEOS = true
                                    break
                                }
                                generated.append(tok)
                                if generated.count >= maxTokens { break }
                            }
                            if hitEOS { break }
                            currentBonus = stepOut.nextBonusToken
                        }
                    }
                } else {
                    for step in 0..<maxTokens {
                        let sampling = Mistral5NanoServeSampling(
                            temperature: temperature,
                            topK: topK,
                            topP: 1.0,
                            minP: 0.0,
                            seed: seed &+ UInt64(step)
                        )
                        let token = try backend.sampleNextToken(sampling: sampling)
                        generated.append(token)
                        if token == eosID || step + 1 == maxTokens { break }
                        try backend.advanceSingleToken(token: token)
                    }
                }
                let decodeSeconds = Date().timeIntervalSince(decodeStart)
                backend.emitProfileIfEnabled(label: "req\(requestIndex)")
                let memory = currentMemory()
                let hits = Int(backend.experts.l1HitCount + backend.experts.l2HitCount + backend.experts.prefetchHitCount)
                let misses = Int(backend.experts.nvmeDemandCount)
                reports.append(
                    Mistral5NanoRunReport(
                        rank: Int(rank.rawValue),
                        promptTokens: promptTokens.count,
                        prefillSeconds: prefillSeconds,
                        prefillTokensPerSecond: prefillSeconds > 0
                            ? Double(promptTokens.count) / prefillSeconds : 0,
                        generatedTokens: generated.count,
                        decodeSeconds: decodeSeconds,
                        decodeTokensPerSecond: decodeSeconds > 0
                            ? Double(generated.count) / decodeSeconds : 0,
                        generatedText: try initialTokenizer?.decode(ids: generated) ?? "",
                        generatedTokenIDs: generated,
                        residentBytes: memory.current,
                        maxResidentBytes: memory.maximum,
                        expertCacheHits: hits,
                        expertCacheMisses: misses,
                        auditSeedPosition: nil
                    ))
            }
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            if reports.count == 1 {
                print(String(decoding: try encoder.encode(reports[0]), as: UTF8.self))
            } else {
                print(String(decoding: try encoder.encode(reports), as: UTF8.self))
            }
            return
        }

        _ = initialTokenizer
        let promptTokens: [Int]
        if auditSeedPosition != nil {
            promptTokens = []
        } else if let fixturePromptTokens {
            promptTokens = fixturePromptTokens
        } else {
            promptTokens = try tokenizer.encodeChat(
                systemPrompt: TTDDSystemPrompt.quantFinancePrompt,
                messages: [
                    Mistral5NanoChatMessage(role: .user, content: prompt),
                ], reasoningEffort: reasoningEffort)
        }
        let topLevel = try loader.loadTopLevel(rank: Int(rank.rawValue))
        let blockWeights = try loader.loadAllBlocks(geometry: geometry)
        let expertCache = loader.makeExpertCache(
            capacityPerBlock: expertCacheSlots)
        let digest = Digest.sha256(Data("TTDD-Mistral5Nano-run-v1".utf8))
        if ProcessInfo.processInfo.environment["TTDD_RING_FP16_ANY"] == nil {
            setenv("TTDD_RING_FP16_ANY", "1", 1)
        }
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: 4 * 1024 * 1024,
            timeoutSeconds: timeoutSeconds,
            forceFP32Wire: false)
        defer { ring.close() }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_SERVE_CONTROL_CHECK"] == "1"
        {
            let control = Mistral5NanoServeControl(
                transport: ring, rank: Int(rank.rawValue))
            let request = Int(rank.rawValue) == 0
                ? Mistral5NanoServeRequest(
                    requestID: 7, prompts: [[34, 1073, 2731], [14852, 1376]],
                    maxTokens: 16, temperature: 0.0, topK: nil,
                    seed: 42, eosID: 2)
                : nil
            let received = try control.broadcast(request: request)
            let firstSampling = received?.samplings.first
            let report = Mistral5NanoServeControlCheckReport(
                rank: Int(rank.rawValue), received: received != nil,
                prompts: received?.prompts ?? [],
                maxTokens: received?.maxTokens.first ?? 0,
                temperature: firstSampling?.temperature ?? 0,
                topK: firstSampling?.topK,
                seed: firstSampling?.seed ?? 0,
                eosID: received?.eosID ?? 0)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if pairedRequests {
            let coordinator = Mistral5NanoPairedCoordinator(transport: ring)
            let directories: (URL?, URL?) = {
                guard let kvCacheDirectory else { return (nil, nil) }
                let root = URL(fileURLWithPath: kvCacheDirectory, isDirectory: true)
                let first = root.appendingPathComponent("paired0", isDirectory: true)
                let second = root.appendingPathComponent("paired1", isDirectory: true)
                return (first, second)
            }()
            for directory in [directories.0, directories.1] {
                if let directory {
                    try FileManager.default.createDirectory(
                        at: directory, withIntermediateDirectories: true)
                }
            }
            let sharedContext: MetalContext? = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_PAIRED_SHARED_CONTEXT"] == "1"
                ? try MetalContext() : nil
            let firstContext = try sharedContext ?? MetalContext()
            let secondContext = try sharedContext ?? MetalContext()
            let firstModel = try Mistral5NanoModel(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: coordinator.makeView(slot: 0),
                context: firstContext, kvCacheDirectory: directories.0,
                embeddingBatchTokens: 256,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let secondModel = try Mistral5NanoModel(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: coordinator.makeView(slot: 1),
                context: secondContext, kvCacheDirectory: directories.1,
                embeddingBatchTokens: 256,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let batchedLMHeadEnabled = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_PAIRED_BATCHED_LMHEAD"] == "1"
            let batchLMHead: Mistral5NanoBatch2LMHead? = batchedLMHeadEnabled
                ? try Mistral5NanoBatch2LMHead(
                    context: firstContext, topLevel: topLevel)
                : nil
            let logitsCoordinator = batchLMHead.map {
                Mistral5NanoPairedLogitsCoordinator(batch: $0)
            }
            let firstRunner = Mistral5NanoPairedRequestRunner(
                model: firstModel, promptTokens: promptTokens,
                maxTokens: maxTokens, eosID: tokenizer.eosID,
                affinityTag: 2, slot: 0, pairedLogits: logitsCoordinator)
            let secondRunner = Mistral5NanoPairedRequestRunner(
                model: secondModel, promptTokens: promptTokens,
                maxTokens: maxTokens, eosID: tokenizer.eosID,
                affinityTag: 3, slot: 1, pairedLogits: logitsCoordinator)
            let group = DispatchGroup()
            let queue = DispatchQueue.global(qos: .userInitiated)
            queue.async(group: group) { firstRunner.run() }
            queue.async(group: group) { secondRunner.run() }
            group.wait()
            if let failure = firstRunner.failure ?? secondRunner.failure {
                throw failure
            }
            let memory = currentMemory()
            let cacheStatistics = expertCache.statistics
            let reports = try [firstRunner, secondRunner].map { runner in
                Mistral5NanoRunReport(
                    rank: Int(rank.rawValue),
                    promptTokens: promptTokens.count,
                    prefillSeconds: runner.prefillSeconds,
                    prefillTokensPerSecond: runner.prefillSeconds > 0
                        ? Double(promptTokens.count) / runner.prefillSeconds : 0,
                    generatedTokens: runner.generated.count,
                    decodeSeconds: runner.decodeSeconds,
                    decodeTokensPerSecond: runner.decodeSeconds > 0
                        ? Double(runner.generated.count) / runner.decodeSeconds : 0,
                    generatedText: try tokenizer.decode(ids: runner.generated),
                    generatedTokenIDs: runner.generated,
                    residentBytes: memory.current,
                    maxResidentBytes: memory.maximum,
                    expertCacheHits: cacheStatistics.hits,
                    expertCacheMisses: cacheStatistics.misses,
                    auditSeedPosition: auditSeedPosition)
            }
            Mistral5NanoDecodeTrace.shared.report()
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(reports), as: UTF8.self))
            return
        }
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let context = try MetalContext()
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_BATCH_SERVING_CHECK"] == "1"
            || ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH_SERVING_BENCH"] == "1"
        {
            var servingTokens = (0..<64).map {
                promptTokens[$0 % promptTokens.count]
            }
            if let raw = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH64_TOKENS"]
            {
                let parsed = raw.split(separator: ",").compactMap { Int($0) }
                guard parsed.count == 64 else {
                    throw RunModelCLIError.invalidOptionValue(
                        "MISTRAL5NANO_BATCH64_TOKENS",
                        "expected 64 comma-separated token IDs")
                }
                servingTokens = parsed
            }
            let requestedSequences = Int(
                ProcessInfo.processInfo.environment[
                    "MISTRAL5NANO_BATCH_SERVING_SEQUENCES"] ?? "8") ?? 8
            guard requestedSequences > 0, 64 % requestedSequences == 0 else {
                throw RunModelCLIError.invalidOptionValue(
                    "MISTRAL5NANO_BATCH_SERVING_SEQUENCES",
                    "must divide 64")
            }
            let servingSequenceCount = requestedSequences
            let tokensPerSequence = 64 / servingSequenceCount
            guard tokensPerSequence % 8 == 0 else {
                throw RunModelCLIError.invalidOptionValue(
                    "MISTRAL5NANO_BATCH_SERVING_SEQUENCES",
                    "tokens per sequence must be a multiple of 8")
            }
            let sequences = (0..<servingSequenceCount).map { index -> [Int] in
                let start = index * tokensPerSequence
                let end = start + tokensPerSequence
                return Array(servingTokens[start..<end])
            }
            let cache = Mistral5NanoExpertRecordCache(
                capacityPerBlock: 512) { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            }
            let model = try Mistral5NanoBatch64Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                sequenceCount: servingSequenceCount, context: context,
                expertRecordAt: { block, expert in
                    try cache.record(block: block, expert: expert)
                },
                resetExpertCache: { cache.clear() })
            if ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH_SERVING_CHECK"] == "1"
            {
                var referenceLogits: [[Float]] = []
                var referenceHidden: [[Float]] = []
                let referenceCache = Mistral5NanoExpertRecordCache(
                    capacityPerBlock: 4) { block, expert in
                    try reader.readExpertRecord(
                        kind: .routed, block: block, expert: expert)
                }
                let reference = try Mistral5NanoBatch8Model(
                    blocks: geometry.blocks, weights: blockWeights,
                    topLevel: topLevel, collectives: collectives,
                    context: context,
                    expertRecordAt: { block, expert in
                        try referenceCache.record(
                            block: block, expert: expert)
                    })
                for sequence in sequences {
                    reference.reset()
                    for offset in stride(from: 0, to: sequence.count, by: 8) {
                        let result = try reference.forwardEightTokens(
                            Array(sequence[offset..<(offset + 8)]))
                        referenceLogits.append(contentsOf: result.logits)
                        referenceHidden.append(contentsOf: result.hidden)
                    }
                }
                let actual = try model.forwardBatchedSequences(sequences)
                var maxDiff = Float(0)
                var hiddenDiff = Float(0)
                for position in 0..<64 {
                    for i in 0..<referenceLogits[position].count {
                        maxDiff = max(maxDiff, abs(
                            referenceLogits[position][i]
                                - actual.logits[position][i]))
                    }
                    for i in 0..<referenceHidden[position].count {
                        hiddenDiff = max(hiddenDiff, abs(
                            referenceHidden[position][i]
                                - actual.hidden[position][i]))
                    }
                }
                let report = Mistral5NanoBatch64CheckReport(
                    rank: Int(rank.rawValue), tokens: 64,
                    logitsPerToken: referenceLogits[0].count,
                    maxDiff: maxDiff, hiddenDiff: hiddenDiff)
                let encoder = JSONEncoder()
                encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
                print(String(decoding: try encoder.encode(report), as: UTF8.self))
                return
            }
            let warmStart = Date()
            _ = try model.forwardBatchedSequences(sequences)
            let warmSeconds = Date().timeIntervalSince(warmStart)
            model.reset()
            cache.clear()
            let statisticsBefore = cache.statistics
            let start = Date()
            _ = try model.forwardBatchedSequences(sequences)
            let seconds = Date().timeIntervalSince(start)
            let statisticsAfter = cache.statistics
            let memory = currentMemory()
            let report = Mistral5NanoBatchServingReport(
                rank: Int(rank.rawValue), sequences: servingSequenceCount,
                tokensPerSequence: tokensPerSequence,
                totalPositions: 64,
                warmSeconds: warmSeconds,
                seconds: seconds, secondsPerPosition: seconds / 64,
                expertCacheHits: statisticsAfter.hits - statisticsBefore.hits,
                expertCacheMisses: statisticsAfter.misses
                    - statisticsBefore.misses,
                maximumResidentBytes: memory.maximum)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_BATCH64_CHECK"] == "1"
        {
            var targetTokens = (0..<64).map {
                promptTokens[$0 % promptTokens.count]
            }
            if let raw = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH64_TOKENS"]
            {
                let parsed = raw.split(separator: ",").compactMap { Int($0) }
                guard parsed.count == 64 else {
                    throw RunModelCLIError.invalidOptionValue(
                        "MISTRAL5NANO_BATCH64_TOKENS",
                        "expected 64 comma-separated token IDs")
                }
                targetTokens = parsed
            }
            var referenceLogits: [[Float]] = []
            var referenceHidden: [[Float]] = []
            do {
                let referenceCache = Mistral5NanoExpertRecordCache(
                    capacityPerBlock: 4) { block, expert in
                    try reader.readExpertRecord(
                        kind: .routed, block: block, expert: expert)
                }
                let reference = try Mistral5NanoBatch8Model(
                    blocks: geometry.blocks, weights: blockWeights,
                    topLevel: topLevel, collectives: collectives,
                    context: context,
                    expertRecordAt: { block, expert in
                        try referenceCache.record(
                            block: block, expert: expert)
                    })
                for token in promptTokens {
                    _ = try reference.forwardSingleTokenWithHidden(token: token)
                }
                for chunk in 0..<8 {
                    let result = try reference.forwardEightTokens(
                        Array(targetTokens[(chunk * 8)..<(chunk * 8 + 8)]))
                    referenceLogits.append(contentsOf: result.logits)
                    referenceHidden.append(contentsOf: result.hidden)
                }
            }
            let cache = Mistral5NanoExpertRecordCache(
                capacityPerBlock: 512) { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            }
            let batchModel = try Mistral5NanoBatch64Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try cache.record(block: block, expert: expert)
                },
                resetExpertCache: { cache.clear() })
            for token in promptTokens {
                _ = try batchModel.forwardSingleTokenWithHidden(token: token)
            }
            cache.clear()
            let actual = try batchModel.forwardSixtyFourTokens(targetTokens)
            var maxDiff = Float(0)
            var hiddenDiff = Float(0)
            for position in 0..<64 {
                for i in 0..<referenceLogits[position].count {
                    maxDiff = max(maxDiff, abs(
                        referenceLogits[position][i]
                            - actual.logits[position][i]))
                }
                for i in 0..<referenceHidden[position].count {
                    hiddenDiff = max(hiddenDiff, abs(
                        referenceHidden[position][i]
                            - actual.hidden[position][i]))
                }
            }
            let report = Mistral5NanoBatch64CheckReport(
                rank: Int(rank.rawValue), tokens: 64,
                logitsPerToken: referenceLogits[0].count,
                maxDiff: maxDiff, hiddenDiff: hiddenDiff)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_BATCH64_TARGET_BENCH"] == "1"
        {
            let cache = Mistral5NanoExpertRecordCache(capacityPerBlock: 512) { block, expert in
                try reader.readExpertRecord(
                    kind: .routed, block: block, expert: expert)
            }
            let batchModel = try Mistral5NanoBatch64Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try cache.record(block: block, expert: expert)
                },
                resetExpertCache: { cache.clear() })
            for token in promptTokens {
                _ = try batchModel.forwardSingleTokenWithHidden(token: token)
            }
            cache.clear()
            var targetTokens = (0..<64).map {
                promptTokens[$0 % promptTokens.count]
            }
            if let raw = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH64_TOKENS"]
            {
                let parsed = raw.split(separator: ",").compactMap { Int($0) }
                guard parsed.count == 64 else {
                    throw RunModelCLIError.invalidOptionValue(
                        "MISTRAL5NANO_BATCH64_TOKENS",
                        "expected 64 comma-separated token IDs")
                }
                targetTokens = parsed
            }
            let start = Date()
            _ = try batchModel.forwardSixtyFourTokens(targetTokens)
            let seconds = Date().timeIntervalSince(start)
            let memory = currentMemory()
            let statistics = cache.statistics
            let report = Mistral5NanoBatch64TargetBenchReport(
                rank: Int(rank.rawValue), promptTokens: promptTokens.count,
                tokens: 64, seconds: seconds,
                secondsPerPosition: seconds / 64,
                expertCacheHits: statistics.hits,
                expertCacheMisses: statistics.misses,
                maximumResidentBytes: memory.maximum)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_BATCH8_TARGET_BENCH"] == "1"
        {
            let batchModel = try Mistral5NanoBatch8Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            for token in promptTokens {
                _ = try batchModel.forwardSingleTokenWithHidden(token: token)
            }
            let calls = 24
            let start = Date()
            for call in 0..<calls {
                var tokens: [Int] = []
                for offset in 0..<8 {
                    tokens.append(
                        promptTokens[(call * 8 + offset) % promptTokens.count])
                }
                _ = try batchModel.forwardEightTokens(tokens)
            }
            let seconds = Date().timeIntervalSince(start)
            let report = Mistral5NanoBatch8TargetBenchReport(
                rank: Int(rank.rawValue), promptTokens: promptTokens.count,
                calls: calls, seconds: seconds,
                secondsPerCall: seconds / Double(calls),
                secondsPerPosition: seconds / Double(calls * 8))
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        var optionalModel: Mistral5NanoModel?
        if !mtpSpeculate && !mtpSpeculate3 && !batch4Speculate
            && !batch8Speculate && batch8AdaptiveMargin == nil
            && ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_BATCH8_TARGET_BENCH"] != "1"
        {
            optionalModel = try Mistral5NanoModel(
                blocks: geometry.blocks,
                weights: blockWeights,
                topLevel: topLevel,
                collectives: collectives,
                context: context,
                kvCacheDirectory: kvCacheDirectory.map {
                    URL(fileURLWithPath: $0, isDirectory: true)
                },
                embeddingBatchTokens: 256,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
        }

        if batch8Check {
            guard let model = optionalModel else {
                throw RunModelCLIError.invalidOptionValue("run-mistral", "legacy model was not initialized")
            }
            let batchModel = try Mistral5NanoBatch8Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let tokens = [34, 1073, 2731, 14852, 1376, 3236, 1058, 1418]
            let singleStart = Date()
            let single = try tokens.map {
                try model.forwardLocalLogits(token: $0)
            }
            let singleSeconds = Date().timeIntervalSince(singleStart)
            let batchStart = Date()
            let batch = try batchModel.forwardEightTokens(tokens)
            let batchSeconds = Date().timeIntervalSince(batchStart)
            let maxDiffs = (0..<8).map { position in
                zip(single[position], batch.logits[position])
                    .map { abs($0 - $1) }.max() ?? 0
            }
            let argmaxStart = Date()
            let argmaxes = try (0..<8).map {
                try collectives.globalArgmax(localLogits: batch.logits[$0])
            }
            let argmaxSeconds = Date().timeIntervalSince(argmaxStart)
            _ = argmaxes
            let report = Mistral5NanoBatch8CheckReport(
                rank: Int(rank.rawValue), tokens: tokens,
                logitsPerToken: single[0].count, maxDiffs: maxDiffs,
                singleSeconds: singleSeconds, batchSeconds: batchSeconds,
                argmaxSeconds: argmaxSeconds)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if batch4Check {
            guard let model = optionalModel else {
                throw RunModelCLIError.invalidOptionValue("run-mistral", "legacy model was not initialized")
            }
            let batchModel = try Mistral5NanoBatch4Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let tokens = [34, 1073, 2731, 14852]
            let singleStart = Date()
            let single = try tokens.map {
                try model.forwardLocalLogits(token: $0)
            }
            let singleSeconds = Date().timeIntervalSince(singleStart)
            let batchStart = Date()
            let batch = try batchModel.forwardFourTokens(tokens)
            let batchSeconds = Date().timeIntervalSince(batchStart)
            let maxDiffs = (0..<4).map { position in
                zip(single[position], batch.logits[position])
                    .map { abs($0 - $1) }.max() ?? 0
            }
            let report = Mistral5NanoBatch4CheckReport(
                rank: Int(rank.rawValue), tokens: tokens,
                logitsPerToken: single[0].count, maxDiffs: maxDiffs,
                singleSeconds: singleSeconds, batchSeconds: batchSeconds)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if batch2Check {
            guard let model = optionalModel else {
                throw RunModelCLIError.invalidOptionValue("run-mistral", "legacy model was not initialized")
            }
            let batchModel = try Mistral5NanoBatch2Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let tokenA = 34
            let tokenB = 1073
            let singleStart = Date()
            let singleA = try model.forwardLocalLogits(token: tokenA)
            let singleB = try model.forwardLocalLogits(token: tokenB)
            let singleSeconds = Date().timeIntervalSince(singleStart)
            let batchStart = Date()
            let pair = try batchModel.forwardTwoTokens(
                tokenA: tokenA, tokenB: tokenB)
            let batchSeconds = Date().timeIntervalSince(batchStart)
            let diffA = zip(singleA, pair.a).map { abs($0 - $1) }.max() ?? 0
            let diffB = zip(singleB, pair.b).map { abs($0 - $1) }.max() ?? 0
            let report = Mistral5NanoBatch2CheckReport(
                rank: Int(rank.rawValue), tokenA: tokenA, tokenB: tokenB,
                logitsPerToken: singleA.count, maxDiffA: diffA,
                maxDiffB: diffB, singleSeconds: singleSeconds,
                batchSeconds: batchSeconds)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if batch2Bench {
            guard let model = optionalModel else {
                throw RunModelCLIError.invalidOptionValue("run-mistral", "legacy model was not initialized")
            }
            let batchModel = try Mistral5NanoBatch2Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let tokens = promptTokens
            let pairCount = tokens.count / 2
            func timed(_ body: () throws -> Void) rethrows -> Double {
                let start = Date()
                try body()
                return Date().timeIntervalSince(start)
            }
            model.reset()
            let singleGreedy = try timed {
                for token in tokens { _ = try model.forwardGreedy(token: token) }
            }
            model.reset()
            let singleHidden = try timed {
                for token in tokens {
                    _ = try model.forwardGreedyWithHidden(token: token)
                }
            }
            batchModel.reset()
            let batchPair = try timed {
                for index in 0..<pairCount {
                    _ = try batchModel.forwardTwoTokens(
                        tokenA: tokens[index * 2], tokenB: tokens[index * 2 + 1])
                }
            }
            batchModel.reset()
            let batchHidden = try timed {
                for index in 0..<pairCount {
                    _ = try batchModel.forwardTwoTokensWithHidden(
                        tokenA: tokens[index * 2], tokenB: tokens[index * 2 + 1])
                }
            }
            let measuredTokens = pairCount * 2
            let report = Mistral5NanoBatch2BenchReport(
                rank: Int(rank.rawValue), tokens: measuredTokens,
                singleGreedySeconds: singleGreedy,
                singleGreedyWithHiddenSeconds: singleHidden,
                batchPairSeconds: batchPair,
                batchPairWithHiddenSeconds: batchHidden,
                singleTokensPerSecond: singleGreedy > 0
                    ? Double(tokens.count) / singleGreedy : 0,
                batchTokensPerSecond: batchPair > 0
                    ? Double(measuredTokens) / batchPair : 0)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if batch8Speculate || batch8AdaptiveMargin != nil {
            let traceTargetExpertReads = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_TARGET_IO_TRACE"] == "1"
            let directTargetReads = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_TARGET_DIRECT_READ"] == "1"
            let expertReadLock = NSLock()
            var targetExpertReadSeconds = 0.0
            var targetExpertReadCount = 0
            let batchModel = try Mistral5NanoBatch8Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    if directTargetReads {
                        if !traceTargetExpertReads {
                            return try reader.readExpertRecord(
                                kind: .routed, block: block, expert: expert)
                        }
                        let readStart = Date()
                        let data = try reader.readExpertRecord(
                            kind: .routed, block: block, expert: expert)
                        let elapsed = Date().timeIntervalSince(readStart)
                        expertReadLock.lock()
                        targetExpertReadSeconds += elapsed
                        targetExpertReadCount += 1
                        expertReadLock.unlock()
                        return data
                    }
                    if !traceTargetExpertReads {
                        return try expertCache.record(
                            block: block, expert: expert)
                    }
                    let readStart = Date()
                    let data = try expertCache.record(
                        block: block, expert: expert)
                    let elapsed = Date().timeIntervalSince(readStart)
                    expertReadLock.lock()
                    targetExpertReadSeconds += elapsed
                    targetExpertReadCount += 1
                    expertReadLock.unlock()
                    return data
                })
            let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
            let mtpCache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) { _, expert in
                try reader.readExpertRecord(kind: .mtp, block: 0, expert: expert)
            }
            let mtpBlock = try Mistral5NanoMTPBlock(rank: Int(rank.rawValue))
            let lmHead = try Mistral5NanoLMHead(context: context)
            let promptCount = promptTokens.count
            var promptHiddens: [[Float]] = []
            var lastLogits: [Float] = []
            for token in promptTokens {
                let result = try batchModel.forwardSingleTokenWithHidden(token: token)
                promptHiddens.append(result.hidden)
                lastLogits = result.logits
            }
            var bonus = try collectives.globalArgmax(localLogits: lastLogits)
            for index in 0..<(promptCount - 1) {
                _ = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(
                        promptTokens[index + 1]),
                    hidden: promptHiddens[index], position: index,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
            }
            var lastHidden = promptHiddens[promptCount - 1]
            var position = promptCount
            var generated: [Int] = []
            var accepted = 0
            var rejected = 0
            var targetSeconds = 0.0
            var proposalSeconds = 0.0
            var prefixSeconds = 0.0
            var snapshotSeconds = 0.0
            var rollbackSeconds = 0.0
            var highSteps = 0
            var lowSteps = 0
            var highAccepted = 0
            var highRejected = 0
            func draftToken(_ hidden: [Float]) throws -> Int {
                try collectives.globalArgmax(
                    localLogits: try lmHead.localLogits(
                        hidden: hidden, weights: topLevel.lmHead))
            }
            let decodeStart = Date()
            while generated.count < maxTokens {
                let proposalStart = Date()
                var drafts: [Int] = []
                let hidden1 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(bonus),
                    hidden: lastHidden, position: position - 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let logits1 = try lmHead.localLogits(
                    hidden: hidden1, weights: topLevel.lmHead)
                let draft1 = try collectives.globalArgmax(localLogits: logits1)
                drafts.append(draft1)
                let mtpSnapshot = try mtpBlock.snapshotAllVisibleState()
                var useK7 = true
                if let threshold = batch8AdaptiveMargin {
                    let globalLogits = try collectives.allGatherLogits(logits1)
                    var best = -Float.infinity
                    var second = -Float.infinity
                    for value in globalLogits {
                        let finite = value.isNaN ? -Float.infinity : value
                        if finite > best {
                            second = best
                            best = finite
                        } else if finite > second {
                            second = finite
                        }
                    }
                    useK7 = (best - second) >= threshold
                }
                if useK7 {
                    var proposalHidden = hidden1
                    for draftIndex in 1..<7 {
                        let inputToken = drafts[draftIndex - 1]
                        let hidden = try mtpBlock.forward(
                            embedding: try batchModel.fullEmbeddingForToken(inputToken),
                            hidden: proposalHidden,
                            position: position - 1 + draftIndex,
                            weights: mtpWeights, collectives: collectives,
                            expertRecordAt: { expert in
                                try mtpCache.record(block: 0, expert: expert)
                            })
                        drafts.append(try draftToken(hidden))
                        proposalHidden = hidden
                    }
                }
                proposalSeconds += Date().timeIntervalSince(proposalStart)
                if !useK7 {
                    lowSteps += 1
                    let single = try batchModel.forwardSingleTokenWithHidden(
                        token: bonus)
                    if generated.count < maxTokens { generated.append(bonus) }
                    lastLogits = single.logits
                    lastHidden = single.hidden
                    bonus = try collectives.globalArgmax(localLogits: single.logits)
                    position += 1
                    continue
                }
                highSteps += 1
                let snapStart = Date()
                let targetSnapshot = try batchModel.snapshotState()
                snapshotSeconds += Date().timeIntervalSince(snapStart)
                let targetStart = Date()
                let target = try batchModel.forwardEightTokens([bonus] + drafts)
                let targetArg = try (0..<8).map {
                    try collectives.globalArgmax(localLogits: target.logits[$0])
                }
                targetSeconds += Date().timeIntervalSince(targetStart)
                var acceptedCount = 0
                while acceptedCount < 7,
                    targetArg[acceptedCount] == drafts[acceptedCount]
                {
                    acceptedCount += 1
                }
                accepted += acceptedCount
                rejected += (7 - acceptedCount)
                highAccepted += acceptedCount
                highRejected += (7 - acceptedCount)
                let allTokens = [bonus] + drafts
                for token in allTokens.prefix(acceptedCount + 1)
                    where generated.count < maxTokens
                {
                    generated.append(token)
                }
                let mtpRestoreStart = Date()
                try mtpBlock.restoreAllVisibleState(mtpSnapshot)
                prefixSeconds += Date().timeIntervalSince(mtpRestoreStart)
                if acceptedCount < 7 {
                    let rollbackStart = Date()
                    try batchModel.restoreState(targetSnapshot)
                    var replayedHiddens: [[Float]] = []
                    for token in allTokens.prefix(acceptedCount + 1) {
                        let result = try batchModel.forwardSingleTokenWithHidden(
                            token: token)
                        replayedHiddens.append(result.hidden)
                        lastLogits = result.logits
                    }
                    lastHidden = replayedHiddens.last ?? target.hidden[acceptedCount]
                    bonus = try collectives.globalArgmax(localLogits: lastLogits)
                    position += acceptedCount + 1
                    let prefixStart = Date()
                    if acceptedCount > 0 {
                        for offset in 0..<acceptedCount {
                            _ = try mtpBlock.forward(
                                embedding: try batchModel.fullEmbeddingForToken(
                                    drafts[offset]),
                                hidden: replayedHiddens[offset],
                                position: position - acceptedCount - 1 + offset,
                                weights: mtpWeights, collectives: collectives,
                                expertRecordAt: { expert in
                                    try mtpCache.record(block: 0, expert: expert)
                                })
                        }
                    }
                    prefixSeconds += Date().timeIntervalSince(prefixStart)
                    rollbackSeconds += Date().timeIntervalSince(rollbackStart)
                } else {
                    lastHidden = target.hidden[7]
                    bonus = targetArg[7]
                    position += 8
                    let prefixStart = Date()
                    for offset in 0..<7 {
                        _ = try mtpBlock.forward(
                            embedding: try batchModel.fullEmbeddingForToken(
                                drafts[offset]),
                            hidden: target.hidden[offset],
                            position: position - 8 + offset,
                            weights: mtpWeights, collectives: collectives,
                            expertRecordAt: { expert in
                                try mtpCache.record(block: 0, expert: expert)
                            })
                    }
                    prefixSeconds += Date().timeIntervalSince(prefixStart)
                }
            }
            let decodeSeconds = Date().timeIntervalSince(decodeStart)
            let report = Mistral5NanoSpeculativeReport(
                rank: Int(rank.rawValue), promptTokens: promptCount,
                generatedTokenIDs: generated, decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeSeconds > 0
                    ? Double(generated.count) / decodeSeconds : 0,
                acceptedDrafts: accepted, rejectedDrafts: rejected,
                targetPairSeconds: targetSeconds,
                mtpProposalSeconds: proposalSeconds,
                mtpPrefixUpdateSeconds: prefixSeconds,
                snapshotSeconds: snapshotSeconds,
                rollbackReplaySeconds: rollbackSeconds,
                highConfidenceSteps: highSteps, lowConfidenceSteps: lowSteps,
                highAcceptedDrafts: highAccepted,
                highRejectedDrafts: highRejected,
                targetExpertReadSeconds: targetExpertReadSeconds,
                targetExpertReadCount: targetExpertReadCount)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if batch4Speculate {
            let batchModel = try Mistral5NanoBatch4Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
            let mtpCache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) { _, expert in
                try reader.readExpertRecord(kind: .mtp, block: 0, expert: expert)
            }
            let mtpBlock = try Mistral5NanoMTPBlock(rank: Int(rank.rawValue))
            let lmHead = try Mistral5NanoLMHead(context: context)
            let promptCount = promptTokens.count
            var promptHiddens: [[Float]] = []
            var lastLogits: [Float] = []
            for token in promptTokens {
                let result = try batchModel.forwardSingleTokenWithHidden(token: token)
                promptHiddens.append(result.hidden)
                lastLogits = result.logits
            }
            var bonus = try collectives.globalArgmax(localLogits: lastLogits)
            for index in 0..<(promptCount - 1) {
                _ = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(
                        promptTokens[index + 1]),
                    hidden: promptHiddens[index], position: index,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
            }
            var lastHidden = promptHiddens[promptCount - 1]
            var position = promptCount
            var generated: [Int] = []
            var accepted = 0
            var rejected = 0
            var targetSeconds = 0.0
            var proposalSeconds = 0.0
            var prefixSeconds = 0.0
            var snapshotSeconds = 0.0
            var rollbackSeconds = 0.0
            func draftToken(_ hidden: [Float]) throws -> Int {
                try collectives.globalArgmax(
                    localLogits: try lmHead.localLogits(
                        hidden: hidden, weights: topLevel.lmHead))
            }
            func proposedDrafts() throws -> (d: [Int], snapshot: Mistral5NanoMTPBlockSnapshot) {
                let h1 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(bonus),
                    hidden: lastHidden, position: position - 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d1 = try draftToken(h1)
                let snapshot = try mtpBlock.snapshotAllVisibleState()
                let h2 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(d1),
                    hidden: h1, position: position,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d2 = try draftToken(h2)
                let h3 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(d2),
                    hidden: h2, position: position + 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d3 = try draftToken(h3)
                return ([d1, d2, d3], snapshot)
            }
            let decodeStart = Date()
            while generated.count < maxTokens {
                let proposalStart = Date()
                let proposed = try proposedDrafts()
                let drafts = proposed.d
                proposalSeconds += Date().timeIntervalSince(proposalStart)
                let snapStart = Date()
                let targetSnapshot = try batchModel.snapshotState()
                snapshotSeconds += Date().timeIntervalSince(snapStart)
                let targetStart = Date()
                let target = try batchModel.forwardFourTokens(
                    [bonus, drafts[0], drafts[1], drafts[2]])
                let targetArg = try (0..<4).map {
                    try collectives.globalArgmax(
                        localLogits: target.logits[$0])
                }
                targetSeconds += Date().timeIntervalSince(targetStart)
                var acceptedCount = 0
                while acceptedCount < 3,
                    targetArg[acceptedCount] == drafts[acceptedCount]
                {
                    acceptedCount += 1
                }
                accepted += acceptedCount
                rejected += (3 - acceptedCount)
                for token in [bonus, drafts[0], drafts[1], drafts[2]]
                    .prefix(acceptedCount + 1)
                    where generated.count < maxTokens
                {
                    generated.append(token)
                }
                let mtpRestoreStart = Date()
                try mtpBlock.restoreAllVisibleState(proposed.snapshot)
                prefixSeconds += Date().timeIntervalSince(mtpRestoreStart)
                let replayTokens = [bonus, drafts[0], drafts[1], drafts[2]]
                    .prefix(acceptedCount + 1)
                var replayedHiddens: [[Float]] = []
                if acceptedCount < 3 {
                    let rollbackStart = Date()
                    try batchModel.restoreState(targetSnapshot)
                    for token in replayTokens {
                        let result = try batchModel.forwardSingleTokenWithHidden(
                            token: token)
                        replayedHiddens.append(result.hidden)
                        lastLogits = result.logits
                    }
                    lastHidden = replayedHiddens.last ?? target.hidden[acceptedCount]
                    bonus = try collectives.globalArgmax(localLogits: lastLogits)
                    position += acceptedCount + 1
                    // Add accepted MTP prefix positions P..P+a-1.
                    let prefixStart = Date()
                    if acceptedCount > 0 {
                        for offset in 0..<acceptedCount {
                            _ = try mtpBlock.forward(
                                embedding: try batchModel.fullEmbeddingForToken(
                                    drafts[offset]),
                                hidden: replayedHiddens[offset],
                                position: position - acceptedCount - 1 + offset,
                                weights: mtpWeights, collectives: collectives,
                                expertRecordAt: { expert in
                                    try mtpCache.record(block: 0, expert: expert)
                                })
                        }
                    }
                    prefixSeconds += Date().timeIntervalSince(prefixStart)
                    rollbackSeconds += Date().timeIntervalSince(rollbackStart)
                } else {
                    lastHidden = target.hidden[3]
                    bonus = targetArg[3]
                    position += 4
                    let prefixStart = Date()
                    for offset in 0..<3 {
                        _ = try mtpBlock.forward(
                            embedding: try batchModel.fullEmbeddingForToken(
                                drafts[offset]),
                            hidden: target.hidden[offset],
                            position: position - 4 + offset,
                            weights: mtpWeights, collectives: collectives,
                            expertRecordAt: { expert in
                                try mtpCache.record(block: 0, expert: expert)
                            })
                    }
                    prefixSeconds += Date().timeIntervalSince(prefixStart)
                }
            }
            let decodeSeconds = Date().timeIntervalSince(decodeStart)
            let report = Mistral5NanoSpeculativeReport(
                rank: Int(rank.rawValue), promptTokens: promptCount,
                generatedTokenIDs: generated, decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeSeconds > 0
                    ? Double(generated.count) / decodeSeconds : 0,
                acceptedDrafts: accepted, rejectedDrafts: rejected,
                targetPairSeconds: targetSeconds,
                mtpProposalSeconds: proposalSeconds,
                mtpPrefixUpdateSeconds: prefixSeconds,
                snapshotSeconds: snapshotSeconds,
                rollbackReplaySeconds: rollbackSeconds,
                highConfidenceSteps: 0, lowConfidenceSteps: 0,
                highAcceptedDrafts: 0, highRejectedDrafts: 0,
                targetExpertReadSeconds: 0, targetExpertReadCount: 0)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if mtpSpeculate3 {
            let batchModel = try Mistral5NanoBatch2Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
            let mtpCache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) { _, expert in
                try reader.readExpertRecord(kind: .mtp, block: 0, expert: expert)
            }
            let mtpBlock = try Mistral5NanoMTPBlock(rank: Int(rank.rawValue))
            let lmHead = try Mistral5NanoLMHead(context: context)
            let promptCount = promptTokens.count
            var promptHiddens: [[Float]] = []
            var lastLogits: [Float] = []
            for token in promptTokens {
                let result = try batchModel.forwardSingleTokenWithHidden(token: token)
                promptHiddens.append(result.hidden)
                lastLogits = result.logits
            }
            var bonus = try collectives.globalArgmax(localLogits: lastLogits)
            for index in 0..<(promptCount - 1) {
                _ = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(
                        promptTokens[index + 1]),
                    hidden: promptHiddens[index], position: index,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
            }
            var lastHidden = promptHiddens[promptCount - 1]
            var position = promptCount
            var generated: [Int] = []
            var accepted = 0
            var rejected = 0
            func draftToken(_ hidden: [Float]) throws -> Int {
                try collectives.globalArgmax(
                    localLogits: try lmHead.localLogits(
                        hidden: hidden, weights: topLevel.lmHead))
            }
            let decodeStart = Date()
            while generated.count < maxTokens {
                let h1 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(bonus),
                    hidden: lastHidden, position: position - 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d1 = try draftToken(h1)
                let mtpSnapshot = try mtpBlock.snapshotAllVisibleState()
                let h2 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(d1),
                    hidden: h1, position: position,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d2 = try draftToken(h2)
                let h3 = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(d2),
                    hidden: h2, position: position + 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let d3 = try draftToken(h3)
                let initialSnapshot = try batchModel.snapshotState()
                let pair1 = try batchModel.forwardTwoTokensWithHidden(
                    tokenA: bonus, tokenB: d1)
                let actual1 = try collectives.globalArgmax(localLogits: pair1.a)
                var acceptedCount = 0
                var pair1Snapshot: Mistral5NanoBatch2ModelSnapshot?
                var pair2Snapshot: Mistral5NanoBatch2ModelSnapshot?
                var pair2: (a: [Float], b: [Float], hiddenA: [Float], hiddenB: [Float])?
                if actual1 != d1 {
                    acceptedCount = 0
                    pair1Snapshot = initialSnapshot
                } else {
                    let actual2 = try collectives.globalArgmax(localLogits: pair1.b)
                    if actual2 != d2 {
                        acceptedCount = 1
                    } else {
                        pair2Snapshot = try batchModel.snapshotState()
                        let p2 = try batchModel.forwardTwoTokensWithHidden(
                            tokenA: d2, tokenB: d3)
                        pair2 = p2
                        let actual3 = try collectives.globalArgmax(
                            localLogits: p2.a)
                        acceptedCount = actual3 == d3 ? 3 : 2
                    }
                }
                accepted += acceptedCount
                rejected += (3 - acceptedCount)
                for token in [bonus, d1, d2, d3].prefix(acceptedCount + 1)
                    where generated.count < maxTokens
                {
                    generated.append(token)
                }
                try mtpBlock.restoreAllVisibleState(mtpSnapshot)
                switch acceptedCount {
                case 0:
                    if let p1Snap = pair1Snapshot {
                        try batchModel.restoreState(p1Snap)
                    }
                    let single = try batchModel.forwardSingleTokenWithHidden(
                        token: bonus)
                    bonus = try collectives.globalArgmax(localLogits: single.logits)
                    lastHidden = single.hidden
                    position += 1
                case 1:
                    bonus = try collectives.globalArgmax(localLogits: pair1.b)
                    lastHidden = pair1.hiddenB
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d1),
                        hidden: pair1.hiddenA, position: position,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    position += 2
                case 2:
                    if let p2Snap = pair2Snapshot {
                        try batchModel.restoreState(p2Snap)
                    }
                    let single = try batchModel.forwardSingleTokenWithHidden(
                        token: d2)
                    bonus = try collectives.globalArgmax(localLogits: single.logits)
                    lastHidden = single.hidden
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d1),
                        hidden: pair1.hiddenA, position: position,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d2),
                        hidden: pair1.hiddenB, position: position + 1,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    position += 3
                default:
                    guard let p2 = pair2 else { break }
                    bonus = try collectives.globalArgmax(localLogits: p2.b)
                    lastHidden = p2.hiddenB
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d1),
                        hidden: pair1.hiddenA, position: position,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d2),
                        hidden: pair1.hiddenB, position: position + 1,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(d3),
                        hidden: p2.hiddenA, position: position + 2,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    position += 4
                }
            }
            let decodeSeconds = Date().timeIntervalSince(decodeStart)
            let report = Mistral5NanoSpeculativeReport(
                rank: Int(rank.rawValue), promptTokens: promptCount,
                generatedTokenIDs: generated, decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeSeconds > 0
                    ? Double(generated.count) / decodeSeconds : 0,
                acceptedDrafts: accepted, rejectedDrafts: rejected,
                targetPairSeconds: 0, mtpProposalSeconds: 0,
                mtpPrefixUpdateSeconds: 0, snapshotSeconds: 0,
                rollbackReplaySeconds: 0,
                highConfidenceSteps: 0, lowConfidenceSteps: 0,
                highAcceptedDrafts: 0, highRejectedDrafts: 0,
                targetExpertReadSeconds: 0, targetExpertReadCount: 0)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        if mtpSpeculate {
            let batchModel = try Mistral5NanoBatch2Model(
                blocks: geometry.blocks, weights: blockWeights,
                topLevel: topLevel, collectives: collectives,
                context: context,
                expertRecordAt: { block, expert in
                    try expertCache.record(block: block, expert: expert)
                })
            let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
            let mtpCache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) { _, expert in
                try reader.readExpertRecord(kind: .mtp, block: 0, expert: expert)
            }
            let mtpBlock = try Mistral5NanoMTPBlock(rank: Int(rank.rawValue))
            let lmHead = try Mistral5NanoLMHead(context: context)
            var promptHiddens: [[Float]] = []
            var lastLogits: [Float] = []
            for token in promptTokens {
                let result = try batchModel.forwardSingleTokenWithHidden(token: token)
                promptHiddens.append(result.hidden)
                lastLogits = result.logits
            }
            let promptCount = promptTokens.count
            guard promptCount > 0 else {
                throw RunModelCLIError.invalidOptionValue(
                    "--mtp-speculate", "prompt must be nonempty")
            }
            var bonus = try collectives.globalArgmax(localLogits: lastLogits)
            for index in 0..<(promptCount - 1) {
                _ = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(
                        promptTokens[index + 1]),
                    hidden: promptHiddens[index], position: index,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
            }
            var lastHidden = promptHiddens[promptCount - 1]
            var position = promptCount
            var generated: [Int] = []
            var accepted = 0
            var rejected = 0
            var targetPairSeconds = 0.0
            var mtpProposalSeconds = 0.0
            var mtpPrefixUpdateSeconds = 0.0
            var snapshotSeconds = 0.0
            var rollbackReplaySeconds = 0.0
            let decodeStart = Date()
            while generated.count < maxTokens {
                let proposalStart = Date()
                let mtpHidden = try mtpBlock.forward(
                    embedding: try batchModel.fullEmbeddingForToken(bonus),
                    hidden: lastHidden, position: position - 1,
                    weights: mtpWeights, collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let draft = try collectives.globalArgmax(
                    localLogits: try lmHead.localLogits(
                        hidden: mtpHidden, weights: topLevel.lmHead))
                mtpProposalSeconds += Date().timeIntervalSince(proposalStart)
                let snapshotStart = Date()
                let snapshot = try batchModel.snapshotState()
                snapshotSeconds += Date().timeIntervalSince(snapshotStart)
                let pairStart = Date()
                let pair = try batchModel.forwardTwoTokensWithHidden(
                    tokenA: bonus, tokenB: draft)
                let actual = try collectives.globalArgmax(
                    localLogits: pair.a)
                targetPairSeconds += Date().timeIntervalSince(pairStart)
                if actual == draft {
                    accepted += 1
                    if generated.count < maxTokens { generated.append(bonus) }
                    if generated.count < maxTokens { generated.append(draft) }
                    let updateStart = Date()
                    _ = try mtpBlock.forward(
                        embedding: try batchModel.fullEmbeddingForToken(draft),
                        hidden: pair.hiddenA, position: position,
                        weights: mtpWeights, collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    mtpPrefixUpdateSeconds += Date().timeIntervalSince(updateStart)
                    bonus = try collectives.globalArgmax(localLogits: pair.b)
                    lastHidden = pair.hiddenB
                    position += 2
                } else {
                    rejected += 1
                    if generated.count < maxTokens { generated.append(bonus) }
                    let rollbackStart = Date()
                    try batchModel.restoreState(snapshot)
                    let single = try batchModel.forwardSingleTokenWithHidden(
                        token: bonus)
                    bonus = try collectives.globalArgmax(
                        localLogits: single.logits)
                    rollbackReplaySeconds += Date().timeIntervalSince(rollbackStart)
                    lastHidden = single.hidden
                    position += 1
                }
            }
            let decodeSeconds = Date().timeIntervalSince(decodeStart)
            let report = Mistral5NanoSpeculativeReport(
                rank: Int(rank.rawValue), promptTokens: promptCount,
                generatedTokenIDs: generated, decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeSeconds > 0
                    ? Double(generated.count) / decodeSeconds : 0,
                acceptedDrafts: accepted, rejectedDrafts: rejected,
                targetPairSeconds: targetPairSeconds,
                mtpProposalSeconds: mtpProposalSeconds,
                mtpPrefixUpdateSeconds: mtpPrefixUpdateSeconds,
                snapshotSeconds: snapshotSeconds,
                rollbackReplaySeconds: rollbackReplaySeconds,
                highConfidenceSteps: 0, lowConfidenceSteps: 0,
                highAcceptedDrafts: 0, highRejectedDrafts: 0,
                targetExpertReadSeconds: 0, targetExpertReadCount: 0)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        guard let model = optionalModel else {
            throw RunModelCLIError.invalidOptionValue("run-mistral", "legacy model was not initialized")
        }
        if mtpEvalDrafts > 0 {
            let mtpWeights = try Mistral5NanoMTPLoader(reader: reader).load()
            let mtpCache = Mistral5NanoExpertRecordCache(capacityPerBlock: 4) { _, expert in
                try reader.readExpertRecord(kind: .mtp, block: 0, expert: expert)
            }
            let targetPrefill = try model.prefillWithHiddens(tokens: promptTokens)
            var targetHiddens = targetPrefill.hiddens
            var generated = [targetPrefill.token]
            for index in 0..<maxTokens {
                guard index < generated.count else { break }
                let token = generated[index]
                if token == tokenizer.eosID || index + 1 == maxTokens { break }
                let next = try model.forwardGreedyWithHidden(token: token)
                generated.append(next.token)
                targetHiddens.append(next.hidden)
            }
            let allTokens = promptTokens + generated
            let promptCount = promptTokens.count
            let mtpLMHead = try Mistral5NanoLMHead(context: context)
            let firstPosition = promptCount - 1
            let lastJ = generated.count - 1 - mtpEvalDrafts
            guard lastJ >= 0 else {
                throw RunModelCLIError.invalidOptionValue(
                    "--mtp-eval", "not enough generated tokens for MTP evaluation")
            }
            let lastPosition = firstPosition + lastJ
            let mtpBlock = try Mistral5NanoMTPBlock(rank: Int(rank.rawValue))
            var evaluations: [Mistral5NanoMTPEvalReport.Evaluation] = []
            for position in 0...lastPosition {
                let embedding = try model.fullEmbeddingForToken(
                    allTokens[position + 1])
                if position < firstPosition {
                    _ = try mtpBlock.forward(
                        embedding: embedding, hidden: targetHiddens[position],
                        position: position, weights: mtpWeights,
                        collectives: collectives,
                        expertRecordAt: { expert in
                            try mtpCache.record(block: 0, expert: expert)
                        })
                    continue
                }
                let draftStart = Date()
                var mtpHidden = try mtpBlock.forward(
                    embedding: embedding, hidden: targetHiddens[position],
                    position: position, weights: mtpWeights,
                    collectives: collectives,
                    expertRecordAt: { expert in
                        try mtpCache.record(block: 0, expert: expert)
                    })
                let prefixSnapshot = try mtpBlock.snapshotAllVisibleState()
                var draftTokens: [Int] = []
                for draftIndex in 0..<mtpEvalDrafts {
                    let localLogits = try mtpLMHead.localLogits(
                        hidden: mtpHidden, weights: topLevel.lmHead)
                    let draft = try collectives.globalArgmax(
                        localLogits: localLogits)
                    draftTokens.append(draft)
                    if draftIndex + 1 < mtpEvalDrafts {
                        mtpHidden = try mtpBlock.forward(
                            embedding: try model.fullEmbeddingForToken(draft),
                            hidden: mtpHidden,
                            position: position + draftIndex + 1,
                            weights: mtpWeights, collectives: collectives,
                            expertRecordAt: { expert in
                                try mtpCache.record(block: 0, expert: expert)
                            })
                    }
                }
                let target = (0..<mtpEvalDrafts).map {
                    allTokens[position + 2 + $0]
                }
                let draftSeconds = Date().timeIntervalSince(draftStart)
                evaluations.append(Mistral5NanoMTPEvalReport.Evaluation(
                    position: position, target: target, drafts: draftTokens,
                    matches: zip(target, draftTokens).map { $0 == $1 },
                    draftSeconds: draftSeconds))
                try mtpBlock.restoreAllVisibleState(prefixSnapshot)
            }
            let report = Mistral5NanoMTPEvalReport(
                rank: Int(rank.rawValue), promptTokens: promptCount,
                generatedTokenIDs: generated, evaluations: evaluations)
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            print(String(decoding: try encoder.encode(report), as: UTF8.self))
            return
        }
        var reports: [Mistral5NanoRunReport] = []
        reports.reserveCapacity(requestCount)
        for requestIndex in 0..<requestCount {
            if requestIndex > 0 {
                model.reset()
            }
            var prefillSeconds = 0.0
            var decodeSeconds = 0.0
            var generated: [Int] = []
            if let auditSeedPosition {
                let seedStart = Date()
                try model.seedContextForAudit(position: auditSeedPosition)
                prefillSeconds = Date().timeIntervalSince(seedStart)
                let decodeStart = Date()
                generated.append(try model.forwardGreedy(token: 0))
                decodeSeconds = Date().timeIntervalSince(decodeStart)
            } else {
                let prefillStart = Date()
                var logits: [Float] = []
                var firstGreedyToken: Int?
                if temperature == 0 {
                    firstGreedyToken = try model.prefillGreedy(tokens: promptTokens)
                } else {
                    logits = try model.prefill(tokens: promptTokens)
                }
                prefillSeconds = Date().timeIntervalSince(prefillStart)
                Mistral5NanoDecodeTrace.shared.setDecodeStart(
                    position: promptTokens.count)
                let decodeStart = Date()
                if let firstGreedyToken {
                    var token = firstGreedyToken
                    for index in 0..<maxTokens {
                        generated.append(token)
                        if token == tokenizer.eosID || index + 1 == maxTokens { break }
                        token = try model.forwardGreedy(token: token)
                    }
                } else {
                    for index in 0..<maxTokens {
                        let token = try Mistral5NanoSampler.sample(
                            logits: logits, temperature: temperature,
                            topK: topK, seed: seed &+ UInt64(index))
                        generated.append(token)
                        if token == tokenizer.eosID || index + 1 == maxTokens { break }
                        logits = try model.forward(token: token)
                    }
                }
                decodeSeconds = Date().timeIntervalSince(decodeStart)
            }
            let memory = currentMemory()
            let cacheStatistics = expertCache.statistics
            reports.append(Mistral5NanoRunReport(
                rank: Int(rank.rawValue),
                promptTokens: promptTokens.count,
                prefillSeconds: prefillSeconds,
                prefillTokensPerSecond: prefillSeconds > 0
                    ? Double(promptTokens.count) / prefillSeconds : 0,
                generatedTokens: generated.count,
                decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeSeconds > 0
                    ? Double(generated.count) / decodeSeconds : 0,
                generatedText: try tokenizer.decode(ids: generated),
                generatedTokenIDs: generated,
                residentBytes: memory.current,
                maxResidentBytes: memory.maximum,
                expertCacheHits: cacheStatistics.hits,
                expertCacheMisses: cacheStatistics.misses,
                auditSeedPosition: auditSeedPosition))
        }
        Mistral5NanoDecodeTrace.shared.report()
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        if reports.count == 1 {
            print(String(decoding: try encoder.encode(reports[0]), as: UTF8.self))
        } else {
            print(String(decoding: try encoder.encode(reports), as: UTF8.self))
        }
    }

    private static func currentMemory() -> (current: UInt64?, maximum: UInt64?) {
        var info = mach_task_basic_info_data_t()
        var count = mach_msg_type_number_t(
            MemoryLayout<mach_task_basic_info_data_t>.size
                / MemoryLayout<natural_t>.size)
        let result = withUnsafeMutablePointer(to: &info) { pointer in
            pointer.withMemoryRebound(
                to: integer_t.self, capacity: Int(count)
            ) { rebound in
                task_info(
                    mach_task_self_,
                    task_flavor_t(MACH_TASK_BASIC_INFO),
                    rebound, &count)
            }
        }
        guard result == KERN_SUCCESS else { return (nil, nil) }
        return (
            UInt64(info.resident_size),
            UInt64(info.resident_size_max)
        )
    }

/// Per-request worker for the batch-2 paired prototype. Both instances run
/// simultaneously; their collective views rendezvous in the coordinator.
private final class Mistral5NanoPairedRequestRunner: @unchecked Sendable {
    let model: Mistral5NanoModel
    let promptTokens: [Int]
    let maxTokens: Int
    let eosID: Int
    let affinityTag: Int32
    let slot: Int
    let pairedLogits: Mistral5NanoPairedLogitsCoordinator?
    var generated: [Int] = []
    var prefillSeconds = 0.0
    var decodeSeconds = 0.0
    var failure: Error?

    init(
        model: Mistral5NanoModel, promptTokens: [Int],
        maxTokens: Int, eosID: Int, affinityTag: Int32,
        slot: Int, pairedLogits: Mistral5NanoPairedLogitsCoordinator?
    ) {
        self.model = model
        self.promptTokens = promptTokens
        self.maxTokens = maxTokens
        self.eosID = eosID
        self.affinityTag = affinityTag
        self.slot = slot
        self.pairedLogits = pairedLogits
    }

    func run() {
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_PAIRED_PIN_WORKERS"] == "1"
        {
            AppleSiliconThreading.pinCurrentThreadToPCore(
                affinityTag: affinityTag)
        }
        var generated: [Int] = []
        var prefillSeconds = 0.0
        var decodeSeconds = 0.0
        do {
            if let pairedLogits {
                let prefillStart = Date()
                let initialStreams = try model.prefillStreamsForBatch(
                    tokens: promptTokens)
                let initialLogits = try pairedLogits.logits(
                    slot: slot, streams: initialStreams)
                let first = try model.argmaxLogits(initialLogits)
                prefillSeconds = Date().timeIntervalSince(prefillStart)
                let decodeStart = Date()
                var token = first
                for index in 0..<maxTokens {
                    generated.append(token)
                    if token == eosID || index + 1 == maxTokens { break }
                    let streams = try model.advanceStreamsForBatch(token: token)
                    let localLogits = try pairedLogits.logits(
                        slot: slot, streams: streams)
                    token = try model.argmaxLogits(localLogits)
                }
                decodeSeconds = Date().timeIntervalSince(decodeStart)
            } else {
                let prefillStart = Date()
                let first = try model.prefillGreedy(tokens: promptTokens)
                prefillSeconds = Date().timeIntervalSince(prefillStart)
                let decodeStart = Date()
                var token = first
                for index in 0..<maxTokens {
                    generated.append(token)
                    if token == eosID || index + 1 == maxTokens { break }
                    token = try model.forwardGreedy(token: token)
                }
                decodeSeconds = Date().timeIntervalSince(decodeStart)
            }
        } catch {
            failure = error
        }
        self.generated = generated
        self.prefillSeconds = prefillSeconds
        self.decodeSeconds = decodeSeconds
    }
}

}
