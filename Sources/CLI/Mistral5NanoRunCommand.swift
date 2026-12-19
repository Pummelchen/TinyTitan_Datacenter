import Core
import Darwin
import Foundation
import MetalBackend
import Mistral5Nano
import Package
import TB4Net
import Transport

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
        var reasoningEffort = "high"
        var seed: UInt64 = 0
        var auditSeedPosition: Int?
        var requestCount = 1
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
        guard let rawRank = rankValue, let rank = Rank(rawValue: rawRank),
            let packageRoot, let prompt, !prompt.isEmpty
        else {
            throw RunModelCLIError.invalidOptionValue(
                "run-mistral",
                "usage: ttdd run-mistral --rank <0..3> --package-root <dir> --prompt <text> [--max-tokens N] [--kv-cache-dir <dir>] [--expert-cache-slots N] [--timeout seconds] [--temperature F] [--top-k N] [--reasoning-effort low|high|max] [--seed N] [--audit-seed-position N] [--repeat-requests N]")
        }

        let reader = try Mistral5NanoPackageReader(
            rootDirectory: URL(fileURLWithPath: packageRoot),
            rank: Int(rank.rawValue))
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let loader = Mistral5NanoModelLoader(reader: reader)
        let tokenizer = try Mistral5NanoTokenizer(reader: reader)
        let promptTokens = auditSeedPosition == nil
            ? try tokenizer.encodeChat(
                messages: [
                    Mistral5NanoChatMessage(role: .user, content: prompt),
                ], reasoningEffort: reasoningEffort)
            : []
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
        let collectives = Mistral5NanoRingCollectives(transport: ring)
        let context = try MetalContext()
        let model = try Mistral5NanoModel(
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
}
