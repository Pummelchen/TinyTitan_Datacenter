import Foundation
import Core
import Runtime

public struct ServeOptions: Equatable, Sendable {
    public let rank: Rank
    public let packagesDirectory: URL
    public let tokenizerPath: URL
    public let host: String
    public let port: UInt16
    public let cacheCapacity: Int
    public let mtpDraftK: Int
    public let timeoutSeconds: Double

    public static func parse(_ args: [String]) throws -> ServeOptions {
        var rank: Rank?
        var packages: String?
        var tokenizer: String?
        var host = "127.0.0.1"
        var port: UInt16 = 8080
        var cacheCapacity = 1536
        var mtpDraftK = 0
        var timeoutSeconds: Double = 300

        var index = 0
        while index < args.count {
            let arg = args[index]
            func nextValue() throws -> String {
                guard index + 1 < args.count else { throw RunModelCLIError.invalidOptionValue(arg, "missing value") }
                index += 1
                return args[index]
            }
            switch arg {
            case "--rank":
                let v = try nextValue()
                guard let raw = UInt8(v), let r = Rank(rawValue: raw) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected 0...3")
                }
                rank = r
            case "--packages":
                packages = try nextValue()
            case "--tokenizer":
                tokenizer = try nextValue()
            case "--host":
                host = try nextValue()
            case "--port":
                let v = try nextValue()
                guard let p = UInt16(v) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected UInt16")
                }
                port = p
            case "--cache-capacity":
                let v = try nextValue()
                guard let c = Int(v), c > 0 else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected positive integer")
                }
                cacheCapacity = c
            case "--mtp-k":
                let v = try nextValue()
                guard let k = Int(v), (0...3).contains(k) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected 0...3")
                }
                mtpDraftK = k
            case "--timeout":
                let v = try nextValue()
                guard let t = Double(v), t > 0 else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected positive seconds")
                }
                timeoutSeconds = t
            default:
                throw RunModelCLIError.unknownOption(arg)
            }
            index += 1
        }
        guard let rank else { throw RunModelCLIError.missingRequiredOption("--rank") }
        guard let packages else { throw RunModelCLIError.missingRequiredOption("--packages") }
        let pkgURL = URL(fileURLWithPath: packages)
        let tokURL = tokenizer.map(URL.init(fileURLWithPath:))
            ?? pkgURL.appendingPathComponent("tokenizer.json")
        return ServeOptions(
            rank: rank,
            packagesDirectory: pkgURL,
            tokenizerPath: tokURL,
            host: host,
            port: port,
            cacheCapacity: cacheCapacity,
            mtpDraftK: mtpDraftK,
            timeoutSeconds: timeoutSeconds
        )
    }
}

public enum ServeCommand {
    public static func run(options: ServeOptions) async throws {
        guard options.rank.rawValue == 0 else {
            throw RunModelCLIError.invalidOptionValue(
                "--rank", "HTTP ingress server runs on rank 0; worker ranks join via cluster transport"
            )
        }
        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: options.tokenizerPath)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, maxTokens in
                let promptIDs = tokenizer.encode(prompt)
                let runOpts = RunModelOptions(
                    rank: options.rank,
                    promptTokens: promptIDs,
                    decodeWarmup: 0,
                    decodeWindow: nil,
                    maxTokens: maxTokens,
                    packagesRoot: options.packagesDirectory,
                    cacheCapacity: options.cacheCapacity,
                    checkpointInterval: 0,
                    maxJournalEntries: 8,
                    maxJournalBytes: 256 * 1024 * 1024,
                    journalPath: nil,
                    resumeFromJournal: false,
                    mtpK: options.mtpDraftK,
                    timeoutSeconds: Int(options.timeoutSeconds),
                    requireQualification: false,
                    outputPath: nil
                )
                let report = try RunModelCommand.run(options: runOpts)
                let decoded = tokenizer.decode(report.generatedTokens, skipSpecialTokens: true)
                return (text: decoded, promptTokens: promptIDs.count, completionTokens: report.generatedTokens.count)
            }
        )
        let server = try OpenAIHTTPServer(host: options.host, port: options.port, router: router)
        print("TTDD OpenAI server listening on http://\(options.host):\(server.port)")
        while true {
            try server.acceptOne()
        }
    }
}
