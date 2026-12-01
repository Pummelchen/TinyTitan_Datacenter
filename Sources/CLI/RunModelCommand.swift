import Foundation
import Core
import Package
import Runtime

public enum RunModelCLIError: Error, Equatable, Sendable {
    case missingRequiredOption(String)
    case invalidOptionValue(String, String)
    case unknownOption(String)
}

public struct RunModelOptions: Equatable, Sendable {
    public let rank: Rank
    public let promptTokens: [Int]
    public let maxTokens: Int
    public let packagesRoot: URL
    public let cacheCapacity: Int
    public let checkpointInterval: Int
    public let maxJournalEntries: Int
    public let maxJournalBytes: Int
    public let timeoutSeconds: Int
    public let outputPath: URL?

    public static func defaultPackagesRoot() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/models/qwen38-flash-next-hybrid", directoryHint: .isDirectory)
    }

    public static func parse(_ args: [String]) throws -> RunModelOptions {
        var rank: Rank?
        var promptTokens: [Int]?
        var maxTokens = 32
        var packagesRoot = defaultPackagesRoot()
        var cacheCapacity = 2_240
        var checkpointInterval = 0
        var maxJournalEntries = 4
        var maxJournalBytes = 512 * 1024 * 1024
        var timeoutSeconds = 10
        var outputPath: URL?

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
            case "--timeout":
                let raw = try nextValue(flag)
                guard let v = Int(raw), v > 0 else { throw RunModelCLIError.invalidOptionValue(flag, raw) }
                timeoutSeconds = v
            case "--output":
                let raw = try nextValue(flag)
                outputPath = URL(fileURLWithPath: raw)
            default:
                throw RunModelCLIError.unknownOption(flag)
            }
            i += 1
        }

        guard let resolvedRank = rank else { throw RunModelCLIError.missingRequiredOption("--rank") }
        guard let resolvedTokens = promptTokens else { throw RunModelCLIError.missingRequiredOption("--prompt-tokens") }

        return RunModelOptions(
            rank: resolvedRank,
            promptTokens: resolvedTokens,
            maxTokens: maxTokens,
            packagesRoot: packagesRoot,
            cacheCapacity: cacheCapacity,
            checkpointInterval: checkpointInterval,
            maxJournalEntries: maxJournalEntries,
            maxJournalBytes: maxJournalBytes,
            timeoutSeconds: timeoutSeconds,
            outputPath: outputPath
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
}

public enum RunModelCommand {
    public static func run(options: RunModelOptions) throws -> RunModelReport {
        let runtime = try ProductionRuntime.loadAndConnect(
            rank: options.rank,
            packagesRoot: options.packagesRoot,
            cacheCapacity: options.cacheCapacity,
            timeoutSeconds: options.timeoutSeconds,
            observeRoutedActivations: false
        )
        runtime.backend.enableExpertRollbackBackups = false
        let config = DistributedModelRunConfiguration(
            perTokenRollbackCheckpoint: false
        )
        let journal = try BoundedStateJournal(
            maxEntries: options.maxJournalEntries,
            maxTotalBytes: options.maxJournalBytes
        )

        return try CoordinatedAbort.run(abort: { try runtime.abort() }) {
            let runner = try DistributedModelRunner(
                backend: runtime.backend,
                transport: runtime.coordinatedTransport,
                configuration: config
            )
            runner.batchExecutor = DistributedBatchExecutor(
                backend: runtime.backend,
                allReduce: runtime.coordinatedTransport,
                cache: runtime.executor.cache
            )
            var peakFootprint = SessionState.currentPhysicalFootprintBytes()

            let tPrefillStart = DispatchTime.now().uptimeNanoseconds
            let prefillResults = try runner.prefill(tokens: options.promptTokens)
            let prefillSeconds = Double(DispatchTime.now().uptimeNanoseconds - tPrefillStart) / 1_000_000_000.0
            peakFootprint = max(peakFootprint, SessionState.currentPhysicalFootprintBytes())

            var generated: [Int] = []
            if let last = prefillResults.last {
                generated.append(last.outputToken)
            }

            let tDecodeStart = DispatchTime.now().uptimeNanoseconds
            var decodeSteps = 0
            if let last = prefillResults.last, !last.shouldStop {
                while generated.count < options.maxTokens {
                    let step = try runner.decode()
                    generated.append(step.outputToken)
                    decodeSteps += 1
                    peakFootprint = max(peakFootprint, SessionState.currentPhysicalFootprintBytes())
                    if options.checkpointInterval > 0 && decodeSteps % options.checkpointInterval == 0 {
                        let cp = try runner.checkpoint()
                        _ = try journal.record(cp)
                    }
                    if step.shouldStop { break }
                }
            }
            let decodeSeconds = Double(DispatchTime.now().uptimeNanoseconds - tDecodeStart) / 1_000_000_000.0
            let decodeTokPerSec = decodeSeconds > 0 ? Double(decodeSteps) / decodeSeconds : 0.0
            let swapUsed = SessionState.currentSwapUsedBytes()

            let ledger = runtime.backend.timingLedger
            let gpuSec = Double(ledger.filter { $0.resource == .gpu }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds }) / 1_000_000_000.0
            let nvmeSec = Double(ledger.filter { $0.resource == .nvme }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds }) / 1_000_000_000.0
            let otherSec = Double(ledger.filter { $0.resource != .gpu && $0.resource != .nvme }.reduce(UInt64(0)) { $0 + $1.durationNanoseconds }) / 1_000_000_000.0

            let report = RunModelReport(
                rank: options.rank.rawValue,
                promptTokenCount: options.promptTokens.count,
                generatedTokens: generated,
                prefillSeconds: prefillSeconds,
                decodeSeconds: decodeSeconds,
                decodeTokensPerSecond: decodeTokPerSec,
                peakPhysicalFootprintBytes: peakFootprint,
                swapUsedBytes: swapUsed,
                journalEntryCount: journal.count,
                journalEvictedCount: journal.evictedCount,
                latestCheckpointID: journal.latest()?.checkpointID.hex,
                lastLayerGPUSeconds: gpuSec,
                lastLayerNVMeSeconds: nvmeSec,
                lastLayerOtherSeconds: otherSec
            )

            if let outputURL = options.outputPath {
                let ttddRoot = FileManager.default.homeDirectoryForCurrentUser
                    .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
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
