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
    public static let maxPromptTokens = 512
    public static let controlFrameLength = 3 + maxPromptTokens

    public static func encodeControlFrame(promptIDs: [Int], maxTokens: Int) -> [Float] {
        let clamped = Array(promptIDs.prefix(maxPromptTokens))
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 1.0
        frame[1] = Float(clamped.count)
        frame[2] = Float(maxTokens)
        for (i, tok) in clamped.enumerated() {
            frame[3 + i] = Float(tok)
        }
        return frame
    }

    public static func decodeControlFrame(_ frame: [Float]) -> (active: Bool, promptIDs: [Int], maxTokens: Int) {
        guard frame.count >= 3, frame[0] >= 0.5 else {
            return (false, [], 0)
        }
        let count = max(0, min(maxPromptTokens, Int(frame[1])))
        let maxTokens = max(1, Int(frame[2]))
        let ids = (0..<count).map { Int(frame[3 + $0]) }
        return (true, ids, maxTokens)
    }

    private static func executeRequest(
        runtime: ProductionRuntime,
        config: DistributedModelRunConfiguration,
        promptIDs: [Int],
        maxTokens: Int
    ) throws -> [Int] {
        runtime.backend.resetForNewRequest()
        let runner = try DistributedModelRunner(
            backend: runtime.backend,
            transport: runtime.coordinatedTransport,
            layerExecutor: runtime.executor,
            configuration: config
        )
        var generated: [Int] = []
        let prefillResults = try runner.prefill(tokens: promptIDs)
        var canDecode = true
        if let last = prefillResults.last {
            generated.append(last.outputToken)
            canDecode = !last.shouldStop
        } else {
            canDecode = false
        }
        if canDecode {
            while generated.count < maxTokens {
                let step = try runner.decode()
                generated.append(step.outputToken)
                if step.shouldStop { break }
            }
        }
        return generated
    }

    public static func run(options: ServeOptions) async throws {
        let runtime = try ProductionRuntime.loadAndConnect(
            rank: options.rank,
            packagesRoot: options.packagesDirectory,
            cacheCapacity: options.cacheCapacity,
            timeoutSeconds: Int(options.timeoutSeconds),
            observeRoutedActivations: false
        )
        runtime.backend.enableExpertRollbackBackups = false
        let config = DistributedModelRunConfiguration(
            perTokenRollbackCheckpoint: false
        )
        guard let rootRank = Rank(rawValue: 0) else {
            throw RunModelCLIError.invalidOptionValue("--rank", "invalid root rank")
        }

        if options.rank.rawValue != 0 {
            print("TTDD worker rank \(options.rank.rawValue) ready and awaiting cluster requests...")
            var frame = [Float](repeating: 0, count: controlFrameLength)
            while true {
                try runtime.coordinatedTransport.broadcastFP32(&frame, root: rootRank)
                let decoded = decodeControlFrame(frame)
                if !decoded.active { break }
                guard !decoded.promptIDs.isEmpty else { continue }
                _ = try executeRequest(
                    runtime: runtime, config: config,
                    promptIDs: decoded.promptIDs, maxTokens: decoded.maxTokens
                )
            }
            return
        }

        let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: options.tokenizerPath)
        let router = OpenAIClusterRouter(
            readinessCheck: { true },
            generateText: { prompt, maxTokens in
                let promptIDs = tokenizer.encode(prompt)
                guard !promptIDs.isEmpty else {
                    return (text: "", promptTokens: 0, completionTokens: 0)
                }
                var frame = encodeControlFrame(promptIDs: promptIDs, maxTokens: maxTokens)
                try runtime.coordinatedTransport.broadcastFP32(&frame, root: rootRank)
                let generated = try executeRequest(
                    runtime: runtime, config: config,
                    promptIDs: promptIDs, maxTokens: maxTokens
                )
                let decoded = tokenizer.decode(generated, skipSpecialTokens: true)
                return (text: decoded, promptTokens: promptIDs.count, completionTokens: generated.count)
            }
        )
        let server = try OpenAIHTTPServer(host: options.host, port: options.port, router: router)
        print("TTDD OpenAI cluster server listening on http://\(options.host):\(server.port)")
        while true {
            try server.acceptOne()
        }
    }
}
