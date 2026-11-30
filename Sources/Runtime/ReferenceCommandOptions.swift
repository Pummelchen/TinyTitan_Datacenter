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
    public let traceOutput: URL

    public static func parse(_ arguments: [String], ttddRoot: URL) throws -> ReferenceCommandOptions {
        var source: String?
        var prompt: String?
        var tokenText: String?
        var trace: String?
        var index = 0
        while index < arguments.count {
            let flag = arguments[index]
            guard ["--source", "--prompt", "--token-ids", "--trace"].contains(flag), index + 1 < arguments.count else {
                throw ReferenceCommandError.invalidArguments("unknown or incomplete option")
            }
            let value = arguments[index + 1]
            guard !value.isEmpty else { throw ReferenceCommandError.invalidArguments("empty \(flag)") }
            switch flag {
            case "--source" where source == nil: source = value
            case "--prompt" where prompt == nil: prompt = value
            case "--token-ids" where tokenText == nil: tokenText = value
            case "--trace" where trace == nil: trace = value
            case "--source", "--prompt", "--token-ids", "--trace":
                throw ReferenceCommandError.invalidArguments("duplicate \(flag)")
            default: throw ReferenceCommandError.invalidArguments("invalid option")
            }
            index += 2
        }
        guard let source, let trace, (prompt == nil) != (tokenText == nil) else {
            throw ReferenceCommandError.invalidArguments("require --source, --trace, and exactly one of --prompt or --token-ids")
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
        } else { tokenIDs = nil }
        let root = ttddRoot.standardizedFileURL
        let traceURL = URL(fileURLWithPath: trace, relativeTo: root).standardizedFileURL
        guard traceURL.path.hasPrefix(root.path + "/") else { throw ReferenceCommandError.traceOutsideTTDD }
        let containedTrace = try PathContainment.resolveContainedOutputFile(traceURL, under: root)
        return ReferenceCommandOptions(source: source, prompt: prompt, tokenIDs: tokenIDs, traceOutput: containedTrace)
    }
}
