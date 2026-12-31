import Foundation
import Package

public enum ReferenceCommandError: Error, Equatable, Sendable {
    case invalidArguments(String)
    case traceOutsideTTDD
}

public struct ReferenceCommandOptions: Equatable, Sendable {
    public let source: String
    public let prompt: String?
    public let tokenIDs: [Int]?
    public let chunkSize: Int
    public let tracePolicy: ReferenceTrace.RetentionPolicy
    public let traceOutput: URL
    public let captureOutput: URL?
    public let streamsCapture: Bool
    public let maxNewTokens: Int

    public static func parse(_ arguments: [String], ttddRoot: URL) throws -> ReferenceCommandOptions {
        var source: String?
        var prompt: String?
        var tokenText: String?
        var trace: String?
        var streamsCapture = false
        var capture: String?
        var maxNewTokens = 0
        var chunkSize = 128
        var traceMode = "full"
        var selectedPositions: Set<Int>?
        var maxEntries = ReferenceTrace.TraceLimits.default.maxEntries
        var maxBytes = ReferenceTrace.TraceLimits.default.maxBytes
        var maxSelections = ReferenceTrace.TraceLimits.default.maxSelections
        var maxSelectedPositions = ReferenceTrace.TraceLimits.default.maxSelectedPositions
        var traceBudgetSpecified = false
        var index = 0
        while index < arguments.count {
            let flag = arguments[index]
            guard
                [
                    "--source", "--prompt", "--token-ids", "--trace", "--capture-stream", "--capture", "--max-new", "--chunk-size",
                    "--trace-mode", "--trace-positions", "--trace-max-entries", "--trace-max-bytes", "--trace-max-selections",
                    "--trace-max-selected-positions"
                ].contains(flag), index + 1 < arguments.count
            else {
                throw ReferenceCommandError.invalidArguments("unknown or incomplete option")
            }
            let value = arguments[index + 1]
            guard !value.isEmpty else { throw ReferenceCommandError.invalidArguments("empty \(flag)") }
            switch flag {
            case "--source" where source == nil: source = value
            case "--prompt" where prompt == nil: prompt = value
            case "--token-ids" where tokenText == nil: tokenText = value
            case "--trace" where trace == nil: trace = value
            case "--capture-stream" where trace == nil:
                trace = value
                streamsCapture = true
            case "--capture" where capture == nil: capture = value
            case "--max-new" where maxNewTokens == 0:
                guard let parsed = Int(value), parsed > 0 else {
                    throw ReferenceCommandError.invalidArguments("invalid maximum new tokens")
                }
                maxNewTokens = parsed
            case "--chunk-size":
                guard let parsed = Int(value), parsed > 0 else {
                    throw ReferenceCommandError.invalidArguments("invalid chunk size")
                }
                chunkSize = parsed
            case "--trace-mode":
                guard value == "full" || value == "bounded" else {
                    throw ReferenceCommandError.invalidArguments("invalid trace mode")
                }
                traceMode = value
            case "--trace-max-entries":
                maxEntries = try Self.nonnegative(value, flag: flag)
                traceBudgetSpecified = true
            case "--trace-max-bytes":
                maxBytes = try Self.nonnegative(value, flag: flag)
                traceBudgetSpecified = true
            case "--trace-max-selections":
                maxSelections = try Self.nonnegative(value, flag: flag)
                traceBudgetSpecified = true
            case "--trace-max-selected-positions":
                maxSelectedPositions = try Self.nonnegative(value, flag: flag)
                traceBudgetSpecified = true
            case "--trace-positions" where selectedPositions == nil:
                let positions = try value.split(separator: ",", omittingEmptySubsequences: false).map {
                    guard let position = Int($0), position >= 0 else {
                        throw ReferenceCommandError.invalidArguments("invalid trace position")
                    }
                    return position
                }
                guard !positions.isEmpty else { throw ReferenceCommandError.invalidArguments("empty trace positions") }
                selectedPositions = Set(positions)
            case "--source", "--prompt", "--token-ids", "--trace", "--capture-stream", "--capture", "--max-new", "--trace-positions":
                throw ReferenceCommandError.invalidArguments("duplicate \(flag)")
            default: throw ReferenceCommandError.invalidArguments("invalid option")
            }
            index += 2
        }
        guard let source, let trace, (prompt == nil) != (tokenText == nil) else {
            throw ReferenceCommandError.invalidArguments(
                "require --source, --trace or --capture-stream, and exactly one of --prompt or --token-ids")
        }
        let tokenIDs: [Int]?
        if let tokenText {
            tokenIDs = try tokenText.split(separator: ",", omittingEmptySubsequences: false).map {
                guard let token = Int($0), token >= 0 else {
                    throw ReferenceCommandError.invalidArguments("invalid token ID")
                }
                return token
            }
            guard tokenIDs?.isEmpty == false else { throw ReferenceCommandError.invalidArguments("empty token IDs") }
        } else {
            tokenIDs = nil
        }
        if streamsCapture, traceMode != "bounded" || capture != nil {
            throw ReferenceCommandError.invalidArguments("--capture-stream requires bounded tracing and is the sole output")
        }
        if traceMode == "full" {
            guard selectedPositions == nil, !traceBudgetSpecified else {
                throw ReferenceCommandError.invalidArguments("trace positions and budgets require bounded mode")
            }
        }
        let tracePolicy: ReferenceTrace.RetentionPolicy =
            traceMode == "bounded"
            ? .bounded(
                selectedPositions: selectedPositions ?? [0, 1, 2, 3],
                limits: ReferenceTrace.TraceLimits(
                    maxEntries: maxEntries, maxBytes: maxBytes, maxSelections: maxSelections,
                    maxSelectedPositions: maxSelectedPositions
                )
            ) : .full
        _ = try ReferenceTrace(policy: tracePolicy)
        let root = ttddRoot.standardizedFileURL
        let traceURL = URL(fileURLWithPath: trace, relativeTo: root).standardizedFileURL
        guard traceURL.path.hasPrefix(root.path + "/") else { throw ReferenceCommandError.traceOutsideTTDD }
        if streamsCapture, traceURL.pathExtension.lowercased() != "jsonl" {
            throw ReferenceCommandError.invalidArguments("--capture-stream requires a .jsonl output")
        }
        let containedTrace = try PathContainment.resolveContainedOutputFile(traceURL, under: root)
        let containedCapture = try capture.map {
            let url = URL(fileURLWithPath: $0, relativeTo: root).standardizedFileURL
            guard url.path.hasPrefix(root.path + "/") else { throw ReferenceCommandError.traceOutsideTTDD }
            return try PathContainment.resolveContainedOutputFile(url, under: root)
        }
        return ReferenceCommandOptions(
            source: source, prompt: prompt, tokenIDs: tokenIDs, chunkSize: chunkSize,
            tracePolicy: tracePolicy, traceOutput: containedTrace, captureOutput: containedCapture, streamsCapture: streamsCapture,
            maxNewTokens: maxNewTokens
        )
    }

    private static func nonnegative(_ value: String, flag: String) throws -> Int {
        guard let parsed = Int(value), parsed >= 0 else {
            throw ReferenceCommandError.invalidArguments("invalid \(flag)")
        }
        return parsed
    }
}
