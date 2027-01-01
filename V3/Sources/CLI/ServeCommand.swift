import Darwin
import Foundation
import Core
import Package
import Runtime

public enum ServeEngine: String, Equatable, Sendable {
    case qwen
    case mistral
    case mistralV2 = "mistral-v2"
}

/// Mistral serving paths. Four-session continuous batching on `NanoDistributedBackend`
/// (`continuous-four`, `D in 1..4`) is the default; `--mistral-serving single-stream`
/// remains available as an explicit single-slot override.
public enum MistralServingPath: String, Equatable, Sendable {
    /// Explicit single-stream serving path: one active request at a time,
    /// sequenceCount 1, single-token decode.
    case singleStream = "single-stream"
    /// Default zero-swap 4-session continuous batching on `NanoDistributedBackend`
    /// (`D in 1..4` variable-width decode + interleaved `B = 64` non-polluting prefill).
    case continuousFour = "continuous-four"
    /// V2 `Continuous-16`: sixteen native slots with 1-Wave/2-Wave scheduling.
    case continuousSixteen = "continuous-sixteen"
    /// Legacy batched server: coalesce up to 8 concurrent requests and decode all
    /// active sequences together.
    case parallelEight = "parallel-eight"
}

public enum ANEPrefillBatchMode: String, Equatable, Sendable {
    case off
    case shared
    case exact
}

public struct ServeOptions: Equatable, Sendable {
    public let engine: ServeEngine
    /// Only meaningful when `engine == .mistral`.
    public let mistralServingPath: MistralServingPath
    public let rank: Rank
    public let packagesDirectory: URL
    public let tokenizerPath: URL
    public let host: String
    public let port: UInt16
    public let cacheCapacity: Int
    public let maxContextLength: Int
    public let mtpDraftK: Int
    public let timeoutSeconds: Double
    /// Optional verified ANE prefill artifact root. Nil keeps the all-Metal path.
    public let anePrefillRoot: URL?
    /// Opt-in fused HC/router batch offload. `shared` uses ANE outputs; `exact`
    /// keeps the GPU result while running the ANE batch as a parity check.
    public let anePrefillBatchMode: ANEPrefillBatchMode
    /// Optional UMA DCS bandwidth cap for shared ANE offload, in GB/s.
    public let anePrefillBandwidthCapGBs: Double?
    /// Optional Bearer / `x-api-key` shared secret protecting non-health HTTP endpoints.
    public let apiKey: String?
    /// When true, fail startup unless an API key is configured.
    public let requireAuth: Bool
    /// V2 packed-artifact root. Required for `--engine mistral-v2`; the original
    /// package root remains the tokenizer/Pixtral sidecar source.
    public var v2ArtifactsDirectory: URL? = nil

    /// A single request is a whole generation, so the watchdog is **opt-in**:
    /// `0` (the default) runs a request to completion or EOS, bounded only by
    /// the model context. Pass `--timeout <seconds>` to bound a wedged run.
    public static let defaultRequestTimeoutSeconds: Double = 0
    /// Node1's Tailscale address. `ttdd serve` binds here by default and
    /// `--host` remains the explicit override.
    public static let defaultHost = "100.121.201.101"

    public static func parse(
        _ args: [String],
        environment: [String: String]? = nil
    ) throws -> ServeOptions {
        let env = environment ?? ProcessInfo.processInfo.environment
        var engine: ServeEngine = .qwen
        switch env["TTDD_ENGINE"]?.lowercased() ?? "" {
        case "", "qwen":
            engine = .qwen
        case "mistral", "mistral-v1":
            engine = .mistral
        case "v2", "mistral-v2", "v3", "mistral-v3":
            engine = .mistralV2
        default:
            throw RunModelCLIError.invalidOptionValue(
                "TTDD_ENGINE", "expected qwen, mistral, v2/mistral-v2, or v3/mistral-v3")
        }
        var mistralServingPath: MistralServingPath = .continuousFour
        var mistralServingPathExplicit = false
        var rank: Rank?
        var packages: String?
        var tokenizer: String?
        var host = ServeOptions.defaultHost
        var port: UInt16 = 8080
        var cacheCapacity = 3_392
        var maxContextLength: Int?
        var mtpDraftK = 0
        var timeoutSeconds: Double = ServeOptions.defaultRequestTimeoutSeconds
        var anePrefillRoot: URL?
        var v2Artifacts: String? = env["TTDD_V2_ARTIFACTS"]?.trimmingCharacters(in: .whitespacesAndNewlines)
        var anePrefillBatchMode: ANEPrefillBatchMode = .off
        var anePrefillBandwidthCapGBs: Double?
        var apiKey: String? = {
            guard let raw = env["TTDD_API_KEY"]?.trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            else { return nil }
            return raw
        }()
        var requireAuth = env["TTDD_REQUIRE_AUTH"] == "1"

        var index = 0
        while index < args.count {
            let arg = args[index]
            func nextValue() throws -> String {
                guard index + 1 < args.count else { throw RunModelCLIError.invalidOptionValue(arg, "missing value") }
                index += 1
                return args[index]
            }
            switch arg {
            case "--engine":
                let v = try nextValue()
                switch v.lowercased() {
                case "v3", "mistral-v3":
                    engine = .mistralV2
                default:
                    guard let parsed = ServeEngine(rawValue: v.lowercased()) else {
                        throw RunModelCLIError.invalidOptionValue(
                            arg, "expected qwen, mistral, mistral-v2, or mistral-v3")
                    }
                    engine = parsed
                }
            case "--mistral-serving":
                mistralServingPathExplicit = true
                let v = try nextValue().lowercased()
                switch v {
                case "single-stream", "single":
                    mistralServingPath = .singleStream
                case "continuous-four", "parallel-four", "four":
                    mistralServingPath = .continuousFour
                case "continuous-sixteen", "continuous-16", "sixteen":
                    mistralServingPath = .continuousSixteen
                case "parallel-eight", "parallel":
                    mistralServingPath = .parallelEight
                default:
                    throw RunModelCLIError.invalidOptionValue(
                        arg, "expected single-stream, continuous-four, continuous-sixteen, or parallel-eight")
                }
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
            case "--max-context":
                let v = try nextValue()
                guard let ctx = Int(v), ctx > 0 else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected positive integer")
                }
                maxContextLength = ctx
            case "--mtp-k":
                let v = try nextValue()
                guard let k = Int(v), (0...3).contains(k) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected 0...3")
                }
                mtpDraftK = k
            case "--v2-artifacts":
                v2Artifacts = try nextValue().trimmingCharacters(in: .whitespacesAndNewlines)
            case "--ane-prefill":
                let v = try nextValue()
                guard !v.isEmpty else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected artifact directory")
                }
                anePrefillRoot = URL(fileURLWithPath: v, isDirectory: true)
            case "--ane-prefill-batch":
                let v = try nextValue()
                guard let mode = ANEPrefillBatchMode(rawValue: v.lowercased()) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected off, shared, or exact")
                }
                anePrefillBatchMode = mode
            case "--ane-prefill-bw-cap-gbs":
                let v = try nextValue()
                guard let cap = Double(v), cap.isFinite, cap >= 0 else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected non-negative GB/s")
                }
                anePrefillBandwidthCapGBs = cap
            case "--timeout":
                let v = try nextValue()
                guard let t = Double(v), t.isFinite, t >= 0, t < Double(Int.max) else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected seconds, 0 disables")
                }
                timeoutSeconds = t
            case "--api-key":
                let v = try nextValue().trimmingCharacters(in: .whitespacesAndNewlines)
                guard !v.isEmpty else {
                    throw RunModelCLIError.invalidOptionValue(arg, "expected non-empty API key")
                }
                apiKey = v
            case "--require-auth":
                requireAuth = true
            case "--allow-unauthenticated":
                requireAuth = false
                apiKey = nil
            default:
                throw RunModelCLIError.unknownOption(arg)
            }
            index += 1
        }
        guard let rank else { throw RunModelCLIError.missingRequiredOption("--rank") }
        guard let packages else { throw RunModelCLIError.missingRequiredOption("--packages") }
        if requireAuth, (apiKey == nil || apiKey?.isEmpty == true) {
            throw RunModelCLIError.invalidOptionValue(
                "--require-auth",
                "authentication required (--require-auth or TTDD_REQUIRE_AUTH=1), but neither --api-key nor TTDD_API_KEY was provided")
        }
        if engine == .mistralV2 {
            if mistralServingPathExplicit && mistralServingPath != .continuousSixteen {
                throw RunModelCLIError.invalidOptionValue(
                    "--mistral-serving", "mistral-v2/mistral-v3 supports only continuous-sixteen")
            }
            if !mistralServingPathExplicit { mistralServingPath = .continuousSixteen }
            guard let v2Artifacts, !v2Artifacts.isEmpty else {
                throw RunModelCLIError.invalidOptionValue(
                    "--v2-artifacts", "required for mistral-v2/mistral-v3 (or set TTDD_V2_ARTIFACTS)")
            }
        } else if mistralServingPath == .continuousSixteen {
            throw RunModelCLIError.invalidOptionValue(
                "--mistral-serving", "continuous-sixteen requires --engine mistral-v2 or mistral-v3")
        }
        let contextLimit: Int
        switch engine {
        case .mistral:
            contextLimit = Mistral5NanoModelGeometry.contextLength
        case .mistralV2:
            // Only the wired 65,536-token indexer is implemented at this base.
            // Larger DCP contexts require a separate qualified V2 state design.
            contextLimit = 65_536
        case .qwen:
            contextLimit = ServeCommand.maxPromptTokens
        }
        let resolvedMaxContext: Int
        if let requested = maxContextLength {
            guard (1...contextLimit).contains(requested) else {
                throw RunModelCLIError.invalidOptionValue(
                    "--max-context", "expected 1...\(contextLimit)")
            }
            resolvedMaxContext = requested
        } else {
            resolvedMaxContext = contextLimit
        }
        let pkgURL = URL(fileURLWithPath: packages)
        let tokURL =
            tokenizer.map(URL.init(fileURLWithPath:))
            ?? pkgURL.appendingPathComponent("tokenizer", isDirectory: true)
        return ServeOptions(
            engine: engine,
            mistralServingPath: mistralServingPath,
            rank: rank,
            packagesDirectory: pkgURL,
            tokenizerPath: tokURL,
            host: host,
            port: port,
            cacheCapacity: cacheCapacity,
            maxContextLength: resolvedMaxContext,
            mtpDraftK: mtpDraftK,
            timeoutSeconds: timeoutSeconds,
            anePrefillRoot: anePrefillRoot,
            anePrefillBatchMode: anePrefillBatchMode,
            anePrefillBandwidthCapGBs: anePrefillBandwidthCapGBs,
            apiKey: apiKey,
            requireAuth: requireAuth,
            v2ArtifactsDirectory: v2Artifacts.map { URL(fileURLWithPath: $0, isDirectory: true) }
        )
    }
}

public enum ServeControlError: Error, Equatable, Sendable {
    case emptyPrompt
    case promptTooLarge(Int)
    case invalidTokenLimit(Int)
    case invalidRequestID(Int)
    case invalidToken(Int)
    case invalidFrame(String)
}

public struct ServeControlRequest: Equatable, Sendable {
    public let requestID: Int
    public let promptIDs: [Int]
    public let maxTokens: Int

    public init(requestID: Int, promptIDs: [Int], maxTokens: Int) {
        self.requestID = requestID
        self.promptIDs = promptIDs
        self.maxTokens = maxTokens
    }
}

public enum ServeControlInput: Equatable, Sendable {
    case shutdown
    case incomplete
    case request(ServeControlRequest)
    case sampling(SamplingConfiguration)
    case constraint(Bool)
    case promptCache(Bool?)
    case promptCacheTTL(TimeInterval?)
    case promptCacheBreakpoints([Int])
    case promptCacheBreakpointTTLs([TimeInterval?])
}

/// Hands the per-request sampling parameters from the HTTP layer to the
/// generation closure. Serve processes one request at a time, so a single
/// slot is enough; the lock only keeps the hand-off visible.
final class ServeSamplingBox: @unchecked Sendable {
    private let lock = NSLock()
    private var configuration = SamplingConfiguration.greedy

    func set(_ value: SamplingConfiguration) {
        lock.lock()
        configuration = value
        lock.unlock()
    }

    var current: SamplingConfiguration {
        lock.lock()
        defer { lock.unlock() }
        return configuration
    }
}

/// Hands an optional per-request prefix-cache decision from the HTTP adapter to
/// the production generation closure. `nil` restores the environment default.
final class ServePromptCacheBox: @unchecked Sendable {
    private let lock = NSLock()
    private var value: Bool?
    private var ttl: TimeInterval?
    private var breakpoints: [Int]?
    private var breakpointTTLs: [TimeInterval?]?

    func set(_ value: Bool?) {
        lock.lock()
        self.value = value
        lock.unlock()
    }

    var current: Bool? {
        lock.lock()
        defer { lock.unlock() }
        return value
    }

    func setTTL(_ value: TimeInterval?) {
        lock.lock()
        ttl = value
        lock.unlock()
    }

    var currentTTL: TimeInterval? {
        lock.lock()
        defer { lock.unlock() }
        return ttl
    }

    func setBreakpoints(_ value: [Int]?) {
        lock.lock()
        breakpoints = value
        lock.unlock()
    }

    var currentBreakpoints: [Int]? {
        lock.lock()
        defer { lock.unlock() }
        return breakpoints
    }

    func setBreakpointTTLs(_ value: [TimeInterval?]?) {
        lock.lock()
        breakpointTTLs = value
        lock.unlock()
    }

    var currentBreakpointTTLs: [TimeInterval?]? {
        lock.lock()
        defer { lock.unlock() }
        return breakpointTTLs
    }
}

public struct ServeControlAssembler: Sendable {
    private var requestID = 0
    private var chunkCount = 0
    private var promptCount = 0
    private var maxTokens = 0
    private var promptIDs: [Int] = []
    private var active = false

    public init() {}

    public mutating func accept(_ frame: [Float]) throws -> ServeControlInput {
        guard frame.count == ServeCommand.controlFrameLength else {
            throw ServeControlError.invalidFrame("frame length \(frame.count)")
        }
        guard let kind = Self.integer(frame[0]) else {
            throw ServeControlError.invalidFrame("non-integer frame kind")
        }
        if kind == 0 {
            guard frame.allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("nonzero shutdown payload")
            }
            reset()
            return .shutdown
        }
        if kind == 3 {
            let active = frame[1].bitPattern
            guard active == 0 || active == 1, frame[2...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("invalid constraint frame")
            }
            return .constraint(active == 1)
        }
        if kind == 4 {
            let mode = frame[1].bitPattern
            guard mode <= 2, frame[2...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("invalid prompt-cache frame")
            }
            switch mode {
            case 1: return .promptCache(true)
            case 2: return .promptCache(false)
            default: return .promptCache(nil)
            }
        }
        if kind == 5 {
            guard frame[2...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("invalid prompt-cache TTL frame")
            }
            let seconds = frame[1]
            guard seconds.isFinite, seconds >= 0 else {
                throw ServeControlError.invalidFrame("invalid prompt-cache TTL")
            }
            return .promptCacheTTL(seconds == 0 ? nil : TimeInterval(seconds))
        }
        if kind == 6 {
            guard frame[1].isFinite, frame[1] >= 0,
                frame[1] <= Float(ServeCommand.controlFrameLength - 2)
            else {
                throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint frame")
            }
            let count = Int(frame[1])
            guard count >= 0 else {
                throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint count")
            }
            var positions: [Int] = []
            for index in 0..<count {
                let value = frame[2 + index]
                guard value.isFinite, value >= 0, value == value.rounded() else {
                    throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint")
                }
                positions.append(Int(value))
            }
            guard frame[(2 + count)...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint frame")
            }
            return .promptCacheBreakpoints(positions)
        }
        if kind == 7 {
            guard frame[1].isFinite, frame[1] >= 0,
                frame[1] <= Float(ServeCommand.controlFrameLength - 2)
            else {
                throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint TTL frame")
            }
            let count = Int(frame[1])
            var ttls: [TimeInterval?] = []
            for index in 0..<count {
                let value = frame[2 + index]
                guard value.isFinite, value >= 0 else {
                    throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint TTL")
                }
                ttls.append(value == 0 ? nil : TimeInterval(value))
            }
            guard frame[(2 + count)...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("invalid prompt-cache breakpoint TTL frame")
            }
            return .promptCacheBreakpointTTLs(ttls)
        }
        if kind == 2 {
            // Sampling configuration for the next request, broadcast before the
            // prompt frames so every rank decodes with the same parameters.
            let temperature = Float(bitPattern: frame[1].bitPattern)
            let topP = Float(bitPattern: frame[2].bitPattern)
            let topK = Int(frame[3].bitPattern)
            let high = UInt64(frame[4].bitPattern)
            let low = UInt64(frame[5].bitPattern)
            let minP = Float(bitPattern: frame[6].bitPattern)
            let presence = Float(bitPattern: frame[7].bitPattern)
            let repetition = Float(bitPattern: frame[8].bitPattern)
            let captureLogprobs = frame[9].bitPattern != 0
            let topLogprobs = Int(frame[10].bitPattern)
            let frequency = Float(bitPattern: frame[11].bitPattern)
            let biasCount = Int(frame[12].bitPattern)
            guard temperature.isFinite, temperature >= 0, topP > 0, topP <= 1,
                minP.isFinite, minP >= 0, minP <= 1,
                presence.isFinite, abs(presence) <= 2,
                repetition.isFinite, repetition > 0,
                frequency.isFinite, abs(frequency) <= 2,
                biasCount >= 0, biasCount <= ServeCommand.maxControlLogitBiasEntries
            else {
                throw ServeControlError.invalidFrame("invalid sampling frame")
            }
            let biasEnd = 13 + biasCount * 2
            guard frame[biasEnd...].allSatisfy({ $0 == 0 }) else {
                throw ServeControlError.invalidFrame("nonzero sampling payload")
            }
            var logitBias: [Int: Float] = [:]
            logitBias.reserveCapacity(biasCount)
            for index in 0..<biasCount {
                let token = Int(frame[13 + index * 2].bitPattern)
                let bias = Float(bitPattern: frame[14 + index * 2].bitPattern)
                guard token >= 0, token < 248_320, bias.isFinite, abs(bias) <= 100,
                    logitBias[token] == nil
                else {
                    throw ServeControlError.invalidFrame("invalid sampling logit_bias payload")
                }
                logitBias[token] = bias
            }
            return .sampling(
                SamplingConfiguration(
                    temperature: temperature, topP: topP, topK: topK,
                    minP: minP, presencePenalty: presence, repetitionPenalty: repetition,
                    frequencyPenalty: frequency, logitBias: logitBias,
                    captureLogprobs: captureLogprobs, topLogprobs: topLogprobs,
                    seed: (high << 32) | low))
        }
        guard kind == 1 else { throw ServeControlError.invalidFrame("unknown frame kind \(kind)") }
        let values = try (1...6).map { index -> Int in
            guard let value = Self.integer(frame[index]) else {
                throw ServeControlError.invalidFrame("non-integer header field \(index)")
            }
            return value
        }
        let incomingRequest = values[0]
        let chunkIndex = values[1]
        let incomingChunks = values[2]
        let incomingPromptCount = values[3]
        let incomingMaxTokens = values[4]
        let payloadCount = values[5]
        if !active {
            guard chunkIndex == 0 else { throw ServeControlError.invalidFrame("request does not start at chunk zero") }
            guard incomingRequest >= 0, incomingRequest <= ServeCommand.maxControlRequestID,
                incomingChunks == (incomingPromptCount + ServeCommand.controlTokensPerFrame - 1)
                    / ServeCommand.controlTokensPerFrame,
                incomingPromptCount > 0,
                incomingPromptCount <= ServeCommand.maxPromptTokens,
                incomingMaxTokens > 0,
                incomingMaxTokens <= OpenAIClusterRouter.maxGenerationTokens
            else { throw ServeControlError.invalidFrame("invalid request bounds") }
            requestID = incomingRequest
            chunkCount = incomingChunks
            promptCount = incomingPromptCount
            maxTokens = incomingMaxTokens
            promptIDs = []
            promptIDs.reserveCapacity(incomingPromptCount)
            active = true
        } else {
            guard incomingRequest == requestID,
                incomingChunks == chunkCount,
                incomingPromptCount == promptCount,
                incomingMaxTokens == maxTokens
            else { throw ServeControlError.invalidFrame("request identity changed between chunks") }
        }
        let expectedIndex = promptIDs.count / ServeCommand.controlTokensPerFrame
        guard chunkIndex == expectedIndex, chunkIndex < chunkCount else {
            throw ServeControlError.invalidFrame("out-of-order chunk \(chunkIndex)")
        }
        let expectedPayload = min(
            ServeCommand.controlTokensPerFrame,
            promptCount - chunkIndex * ServeCommand.controlTokensPerFrame
        )
        guard payloadCount == expectedPayload else {
            throw ServeControlError.invalidFrame("invalid chunk payload count \(payloadCount)")
        }
        for index in 0..<payloadCount {
            let raw = frame[ServeCommand.controlHeaderLength + index]
            guard let token = Self.integer(raw), token <= ServeCommand.maxControlRequestID else {
                throw ServeControlError.invalidFrame("invalid prompt token")
            }
            promptIDs.append(token)
        }
        guard promptIDs.count <= promptCount else {
            throw ServeControlError.invalidFrame("chunk payload exceeds request")
        }
        if promptIDs.count == promptCount {
            let request = ServeControlRequest(requestID: requestID, promptIDs: promptIDs, maxTokens: maxTokens)
            reset()
            return .request(request)
        }
        return .incomplete
    }

    private static func integer(_ value: Float) -> Int? {
        guard value.isFinite, value >= 0, value.rounded() == value, value <= Float(Int32.max) else {
            return nil
        }
        return Int(value)
    }

    private mutating func reset() {
        requestID = 0
        chunkCount = 0
        promptCount = 0
        maxTokens = 0
        promptIDs = []
        active = false
    }
}

private final class ServeRequestOperation: @unchecked Sendable {
    private let operation: () throws -> (
        tokens: [Int], finishReason: OpenAIFinishReason,
        cacheReadTokens: Int, cacheWriteTokens: Int
    )

    init(
        operation: @escaping () throws -> (
            tokens: [Int], finishReason: OpenAIFinishReason,
            cacheReadTokens: Int, cacheWriteTokens: Int
        )
    ) {
        self.operation = operation
    }

    func run() throws -> (
        tokens: [Int], finishReason: OpenAIFinishReason,
        cacheReadTokens: Int, cacheWriteTokens: Int
    ) {
        try operation()
    }
}

/// Watches one generation attempt for lack of forward progress. It is
/// deliberately progress-based, not wall-clock-based: a long prefill is valid
/// while it keeps completing chunks. A true stall aborts the ring transport so
/// the request can be replayed after the workers reconnect.
final class ServeRequestStallWatchdog: @unchecked Sendable {
    private let lock = NSLock()
    private let queue: DispatchQueue
    private let timer: DispatchSourceTimer
    private let timeoutNanoseconds: UInt64
    private let onStall: () -> Void
    private var lastProgress: UInt64
    private var stopped = false
    private var exceeded = false

    init(timeoutSeconds: Double, onStall: @escaping () -> Void) {
        let seconds = max(0.1, timeoutSeconds)
        self.timeoutNanoseconds = UInt64(seconds * 1_000_000_000.0)
        self.onStall = onStall
        self.lastProgress = DispatchTime.now().uptimeNanoseconds
        let queue = DispatchQueue(label: "ttdd.serve.stall-watchdog", qos: .utility)
        self.queue = queue
        let timer = DispatchSource.makeTimerSource(queue: queue)
        self.timer = timer
        timer.schedule(deadline: .now() + 1.0, repeating: 1.0)
        timer.setEventHandler { [weak self] in self?.tick() }
        timer.resume()
    }

    deinit {
        timer.cancel()
    }

    func progress() {
        lock.lock()
        lastProgress = DispatchTime.now().uptimeNanoseconds
        lock.unlock()
    }

    var didTimeout: Bool {
        lock.lock()
        defer { lock.unlock() }
        return exceeded
    }

    func stop() {
        lock.lock()
        stopped = true
        lock.unlock()
        timer.cancel()
        queue.sync {}
    }

    private func tick() {
        lock.lock()
        if stopped || exceeded {
            lock.unlock()
            return
        }
        let now = DispatchTime.now().uptimeNanoseconds
        if now &- lastProgress > timeoutNanoseconds {
            exceeded = true
            let handler = onStall
            lock.unlock()
            handler()
            return
        }
        lock.unlock()
    }
}

final class ServeClusterLifecycle: @unchecked Sendable {
    private let lock = NSLock()
    private let abortOperation: () throws -> Void
    private var failed = false

    init(abort: @escaping () throws -> Void) {
        abortOperation = abort
    }

    var isReady: Bool {
        lock.lock()
        defer { lock.unlock() }
        return !failed
    }

    func run(_ operation: () throws -> Void) throws {
        do {
            try operation()
        } catch {
            try fail(error)
        }
    }

    func abort() throws {
        try abortOperation()
    }

    func fail(_ error: any Error) throws -> Never {
        FileHandle.standardError.write(Data("serve cluster failure: \(String(describing: error))\n".utf8))
        lock.lock()
        let shouldAbort = !failed
        failed = true
        lock.unlock()
        if shouldAbort {
            do {
                try abortOperation()
            } catch let abortError {
                throw RunLayerCaptureError.abortFailed(
                    original: String(describing: error), abort: String(describing: abortError)
                )
            }
        }
        throw error
    }
}

public enum ServeCommand {
    public static let maxPromptTokens = 262_144
    public static let controlHeaderLength = 7
    public static let controlFrameLength = 515
    public static let controlTokensPerFrame = controlFrameLength - controlHeaderLength
    public static let maxControlLogitBiasEntries = (controlFrameLength - 13) / 2
    static let maxControlRequestID = 16_777_215

    /// Broadcast before a request's prompt frames. A kind-3 frame arms or
    /// clears distributed token masking before the next request. The grammar
    /// itself stays on rank 0; workers only need this bit.
    public static func encodeConstraintFrame(active: Bool) -> [Float] {
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 3
        frame[1] = Float(bitPattern: active ? 1 : 0)
        return frame
    }

    /// Broadcast before a request's prompt frames; carries an explicit
    /// per-request prefix-cache enable/disable decision. Mode 0 restores the
    /// environment default on every rank.
    public static func encodePromptCacheFrame(_ value: Bool?) -> [Float] {
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 4
        frame[1] = Float(bitPattern: value == nil ? 0 : (value == true ? 1 : 2))
        return frame
    }

    public static func encodePromptCacheTTLFrame(_ value: TimeInterval?) -> [Float] {
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 5
        frame[1] = Float(value ?? 0)
        return frame
    }

    public static func encodePromptCacheBreakpointsFrame(_ values: [Int]?) -> [Float] {
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 6
        let positions = Array((values ?? []).filter { $0 >= 0 }.prefix(controlFrameLength - 2))
        frame[1] = Float(positions.count)
        for (index, position) in positions.enumerated() {
            frame[2 + index] = Float(position)
        }
        return frame
    }

    public static func encodePromptCacheBreakpointTTLsFrame(
        _ values: [TimeInterval?]?
    ) -> [Float] {
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 7
        let ttls = Array((values ?? []).prefix(controlFrameLength - 2))
        frame[1] = Float(ttls.count)
        for (index, ttl) in ttls.enumerated() {
            frame[2 + index] = Float(ttl ?? 0)
        }
        return frame
    }

    /// Broadcast before a request's prompt frames; carries the sampling
    /// parameters as raw bit patterns so nothing is lost in Float transport.
    public static func encodeSamplingFrame(_ configuration: SamplingConfiguration) -> [Float] {
        precondition(
            configuration.logitBias.count <= maxControlLogitBiasEntries,
            "logitBias exceeds single control frame capacity")
        var frame = [Float](repeating: 0, count: controlFrameLength)
        frame[0] = 2
        frame[1] = Float(bitPattern: configuration.temperature.bitPattern)
        frame[2] = Float(bitPattern: configuration.topP.bitPattern)
        frame[3] = Float(bitPattern: UInt32(clamping: configuration.topK))
        frame[4] = Float(bitPattern: UInt32(truncatingIfNeeded: configuration.seed >> 32))
        frame[5] = Float(bitPattern: UInt32(truncatingIfNeeded: configuration.seed))
        frame[6] = Float(bitPattern: configuration.minP.bitPattern)
        frame[7] = Float(bitPattern: configuration.presencePenalty.bitPattern)
        frame[8] = Float(bitPattern: configuration.repetitionPenalty.bitPattern)
        frame[9] = Float(bitPattern: configuration.captureLogprobs ? 1 : 0)
        frame[10] = Float(bitPattern: UInt32(clamping: configuration.topLogprobs))
        frame[11] = Float(bitPattern: configuration.frequencyPenalty.bitPattern)
        let sortedBias = configuration.logitBias.sorted { $0.key < $1.key }
        frame[12] = Float(bitPattern: UInt32(sortedBias.count))
        for (index, entry) in sortedBias.enumerated() {
            frame[13 + index * 2] = Float(bitPattern: UInt32(entry.key))
            frame[14 + index * 2] = Float(bitPattern: entry.value.bitPattern)
        }
        return frame
    }

    public static func encodeControlFrames(
        promptIDs: [Int],
        maxTokens: Int,
        requestID: Int
    ) throws -> [[Float]] {
        guard !promptIDs.isEmpty else { throw ServeControlError.emptyPrompt }
        guard promptIDs.count <= maxPromptTokens else {
            throw ServeControlError.promptTooLarge(promptIDs.count)
        }
        guard (1...OpenAIClusterRouter.maxGenerationTokens).contains(maxTokens) else {
            throw ServeControlError.invalidTokenLimit(maxTokens)
        }
        guard (0...maxControlRequestID).contains(requestID) else {
            throw ServeControlError.invalidRequestID(requestID)
        }
        for token in promptIDs where token < 0 || token > maxControlRequestID {
            throw ServeControlError.invalidToken(token)
        }
        let chunkCount = (promptIDs.count + controlTokensPerFrame - 1) / controlTokensPerFrame
        return (0..<chunkCount).map { chunkIndex in
            var frame = [Float](repeating: 0, count: controlFrameLength)
            let start = chunkIndex * controlTokensPerFrame
            let count = min(controlTokensPerFrame, promptIDs.count - start)
            frame[0] = 1
            frame[1] = Float(requestID)
            frame[2] = Float(chunkIndex)
            frame[3] = Float(chunkCount)
            frame[4] = Float(promptIDs.count)
            frame[5] = Float(maxTokens)
            frame[6] = Float(count)
            for index in 0..<count {
                frame[controlHeaderLength + index] = Float(promptIDs[start + index])
            }
            return frame
        }
    }

    static func mtpDraftCount(mtpDraftK: Int, remainingTokens: Int) -> Int {
        guard mtpDraftK > 0, remainingTokens > 1 else { return 0 }
        return min(mtpDraftK, remainingTokens - 1)
    }

    static func validateContext(promptCount: Int, maxTokens: Int, maxContextLength: Int) throws {
        guard promptCount > 0 else { throw OpenAIServerError.invalidRequest("prompt produced no tokens") }
        guard promptCount <= maxPromptTokens else { throw OpenAIServerError.payloadTooLarge(promptCount) }
        guard promptCount <= maxContextLength,
            maxTokens > 0,
            maxTokens <= maxContextLength - promptCount
        else {
            throw OpenAIServerError.invalidRequest(
                "prompt tokens plus max_tokens exceed the \(maxContextLength)-token context"
            )
        }
    }

    private static func withRequestWatchdog(
        lifecycle: ServeClusterLifecycle,
        timeoutSeconds: Double,
        operation: @escaping () throws -> (
            tokens: [Int], finishReason: OpenAIFinishReason,
            cacheReadTokens: Int, cacheWriteTokens: Int
        )
    ) throws -> (
        tokens: [Int], finishReason: OpenAIFinishReason,
        cacheReadTokens: Int, cacheWriteTokens: Int
    ) {
        let boxed = ServeRequestOperation(operation: operation)
        guard timeoutSeconds > 0 else { return try boxed.run() }
        return try ProductionRuntime.withWholeExecutionWatchdog(
            timeoutSeconds: Int(timeoutSeconds.rounded(.up)),
            abort: { try lifecycle.abort() },
            operation: { try boxed.run() }
        )
    }

    static func promptCacheDefaultEnabled(
        environment: [String: String] = ProcessInfo.processInfo.environment
    ) -> Bool {
        environment["TTDD_PREFIX_CACHE"] != "0"
    }

    private static func executeRequest(
        runtime: ProductionRuntime,
        config: DistributedModelRunConfiguration,
        promptIDs: [Int],
        mediaEmbeddings: [Int: [Float16]] = [:],
        maxTokens: Int,
        mtpDraftK: Int,
        mtpAdapter: MTPDraftPrimitiveAdapter?,
        sampling: SamplingConfiguration = .greedy,
        promptCache: Bool? = nil,
        promptCacheTTL: TimeInterval? = nil,
        promptCacheBreakpoints: [Int]? = nil,
        promptCacheBreakpointTTLs: [TimeInterval?]? = nil,
        onToken: (Int) throws -> Void,
        onProgress: @escaping () -> Void = {},
        onPrefillProgress: @escaping (Int) -> Void = { _ in },
        onDecodeProgress: @escaping (Int) -> Void = { _ in }
    ) throws -> (
        tokens: [Int], finishReason: OpenAIFinishReason,
        cacheReadTokens: Int, cacheWriteTokens: Int
    ) {
        runtime.backend.beginSampling(.greedy)
        defer { runtime.backend.beginSampling(.greedy) }
        let profileDecode = ProcessInfo.processInfo.environment["TTDD_GPU_PROFILE"] == "1"
        let fastAudit = DistributedLayerExecutor.fastAuditEnabled
        runtime.backend.enableTimingLedger = profileDecode
        try validateContext(promptCount: promptIDs.count, maxTokens: maxTokens, maxContextLength: config.maxContextLength)
        let constrained = runtime.backend.distributedTokenMaskActive
        let effectiveMTPDraftK = constrained ? 0 : mtpDraftK
        let runnerConfig =
            constrained && !config.skipNonTerminalPrefillDecisions
            ? DistributedModelRunConfiguration(
                maxContextLength: config.maxContextLength,
                prefillChunkSize: config.prefillChunkSize,
                vocabularySize: config.vocabularySize,
                stoppingTokenIDs: config.stoppingTokenIDs,
                perTokenRollbackCheckpoint: config.perTokenRollbackCheckpoint,
                skipNonTerminalPrefillDecisions: true)
            : config
        let prefixCacheEnabled =
            (promptCache ?? Self.promptCacheDefaultEnabled())
            && mediaEmbeddings.isEmpty && !constrained && mtpDraftK == 0 && promptIDs.count >= 2
        let cachedPrefixLen =
            prefixCacheEnabled
            ? runtime.backend.tryRestorePrefixCache(matching: promptIDs)
            : 0
        let cacheReadTokens = cachedPrefixLen
        let cacheWriteTokens =
            prefixCacheEnabled
            ? max(0, promptIDs.count - 1 - cachedPrefixLen) : 0
        var promptCacheTTLByPosition: [Int: TimeInterval] = [:]
        if let positions = promptCacheBreakpoints,
            let ttls = promptCacheBreakpointTTLs
        {
            for (index, position) in positions.enumerated() where index < ttls.count {
                if let ttl = ttls[index] {
                    promptCacheTTLByPosition[position] = max(
                        promptCacheTTLByPosition[position] ?? ttl, ttl)
                }
            }
        }
        if cachedPrefixLen == 0 {
            runtime.backend.resetForNewRequest()
        }
        let prefillWallStart = DispatchTime.now().uptimeNanoseconds
        let runner = try DistributedModelRunner(
            backend: runtime.backend,
            transport: runtime.coordinatedTransport,
            layerExecutor: runtime.executor,
            configuration: runnerConfig
        )
        if cachedPrefixLen > 0 {
            runner.setPrefixCachePosition(cachedPrefixLen)
        }
        let mtpState = effectiveMTPDraftK > 0 ? MTPDraftState() : nil
        var generated: [Int] = []
        generated.reserveCapacity(maxTokens)
        var stopped = false

        func append(_ step: DistributedModelStepResult) throws {
            guard generated.count < maxTokens else { return }
            generated.append(step.outputToken)
            onProgress()
            onDecodeProgress(generated.count)
            try onToken(step.outputToken)
            if step.shouldStop { stopped = true }
        }

        let prefillResults: [DistributedModelStepResult]
        if prefixCacheEnabled {
            let prefixSlice = Array(promptIDs[0..<(promptIDs.count - 1)])
            // Keep greedy active while prefilling the discarded prefix slice so
            // `samplingDraw` and `samplingSeenTokens` are untouched until the
            // terminal prompt token's real decision.
            let breakpoints = Array(
                Set((promptCacheBreakpoints ?? []).filter {
                    $0 > 0 && $0 <= prefixSlice.count
                })
            ).sorted()
            var cursor = cachedPrefixLen
            for endpoint in breakpoints + [prefixSlice.count] where endpoint > cursor {
                _ = try runner.prefill(
                    tokens: Array(prefixSlice[cursor..<endpoint]),
                    mediaEmbeddings: mediaEmbeddings,
                    onProgress: onProgress,
                    onPrefillProgress: { completed in
                        onPrefillProgress((cursor - cachedPrefixLen) + completed)
                    },
                    finalizesLastToken: false
                )
                runtime.backend.capturePrefixCache(
                    tokens: Array(prefixSlice[0..<endpoint]),
                    ttlSeconds: promptCacheTTLByPosition[endpoint] ?? promptCacheTTL)
                cursor = endpoint
            }
            runner.setPrefixCachePosition(prefixSlice.count)
            runtime.backend.beginSampling(sampling, history: promptIDs)
            prefillResults = try runner.prefill(
                tokens: [promptIDs[promptIDs.count - 1]],
                mediaEmbeddings: mediaEmbeddings,
                onProgress: onProgress,
                onPrefillProgress: { _ in
                    onPrefillProgress((prefixSlice.count - cachedPrefixLen) + 1)
                }
            )
        } else {
            runtime.backend.beginSampling(sampling, history: promptIDs)
            prefillResults = try runner.prefill(
                tokens: promptIDs,
                mediaEmbeddings: mediaEmbeddings,
                onPromptHidden: { tokenIndex, hiddenResidual in
                    guard let mtpAdapter, let mtpState else { return }
                    let nextToken = promptIDs[tokenIndex + 1]
                    let embedding = try runtime.backend.embeddingRow(
                        token: nextToken, vocabularySize: config.vocabularySize
                    )
                    var broadcastEmbedding = embedding.isEmpty ? [Float](repeating: 0, count: 2_560) : embedding
                    let shardSize = config.vocabularySize / 4
                    guard let root = Rank(rawValue: UInt8(nextToken / shardSize)) else {
                        throw DistributedModelRunnerError.invalidToken(nextToken)
                    }
                    try runtime.coordinatedTransport.broadcastFP32(&broadcastEmbedding, root: root)
                    _ = try mtpAdapter.draft(
                        hidden: hiddenResidual.map(Float.init),
                        embedding: broadcastEmbedding,
                        state: mtpState,
                        lmHead: { _ in [0] }
                    )
                },
                onProgress: onProgress,
                onPrefillProgress: onPrefillProgress
            )
        }
        onPrefillProgress(promptIDs.count - cachedPrefixLen)
        guard let last = prefillResults.last else { throw DistributedModelRunnerError.missingGeneratedToken }
        if effectiveMTPDraftK == 0 {
            runtime.backend.releasePrefillBatchScratchBuffers()
        }
        let prefillWallMs = Double(DispatchTime.now().uptimeNanoseconds &- prefillWallStart) / 1_000_000.0
        if fastAudit && runtime.rank.rawValue == 0 {
            print(
                String(
                    format: "[TP4-TTFT rank=0] prompt_tok=%d prefill_ms=%.2f ane_pf=%llu",
                    promptIDs.count, prefillWallMs, runtime.backend.anePrefillBatchTelemetry
                ))
            fflush(stdout)
        }
        try append(last)
        if profileDecode || fastAudit {
            runtime.backend.resetTimingTelemetry()
            runtime.executor.resetStepDurations()
        }
        let cp = CausalProfiler.shared
        let causalEnabled = cp.enabled
        if causalEnabled {
            cp.reset(rank: runtime.rank.rawValue)
            let preCalib = try runtime.coordinatedTransport.calibrateClockOffsets()
            cp.recordPreCalibration(preCalib)
        }
        let decodeWallStart = DispatchTime.now().uptimeNanoseconds
        let promptLookupK = constrained
            ? 0
            : max(0, min(4, Int(ProcessInfo.processInfo.environment["TTDD_PROMPT_LOOKUP_K"] ?? "0") ?? 0))
        var tokenHistory: [Int] = promptIDs + generated
        var lookupRounds = 0
        var lookupProposed = 0
        var lookupAccepted = 0
        var decodeStepOrdinal = 0
        while !stopped, generated.count < maxTokens {
            if causalEnabled {
                cp.setCurrentDecodeToken(decodeStepOrdinal)
                cp.record(
                    op: .tokenStep, flags: CausalEventFlags.start, layer: 0xFF, tokenPos: UInt32(decodeStepOrdinal),
                    auxID: UInt32(runner.nextPosition))
            }
            let emitted: [DistributedModelStepResult]
            let draftCount = mtpDraftCount(
                mtpDraftK: effectiveMTPDraftK, remainingTokens: maxTokens - generated.count
            )
            let lookupMax = min(promptLookupK, max(0, maxTokens - generated.count - 1))
            if promptLookupK > 0 && effectiveMTPDraftK == 0 && lookupMax > 0 {
                // Exact Prompt-Lookup Speculative Decoding (0 MB RAM, 0 MoE MTP overhead, deterministic on all 4 ranks).
                // Only speculates on a >=3-token exact suffix match; otherwise runs fast K=0 decode!
                var candidates: [Int] = []
                let histLen = tokenHistory.count
                if histLen >= 6 {
                    outer: for n in stride(from: min(6, histLen - 1), through: 3, by: -1) {
                        let tailStart = histLen - n
                        var pos = tailStart - 1
                        while pos >= 0 {
                            var match = true
                            for j in 0..<n {
                                if tokenHistory[pos + j] != tokenHistory[tailStart + j] {
                                    match = false
                                    break
                                }
                            }
                            if match {
                                let avail = min(lookupMax, tailStart - (pos + n))
                                if avail > 0 {
                                    for k in 0..<avail {
                                        candidates.append(tokenHistory[pos + n + k])
                                    }
                                    break outer
                                }
                            }
                            pos -= 1
                        }
                    }
                }
                if !candidates.isEmpty {
                    emitted = try runner.verifySpeculative(draftTokens: candidates)
                    let acc = RunModelCommand.acceptedMTPDraftCount(drafts: candidates, emitted: emitted)
                    lookupRounds += 1
                    lookupProposed += candidates.count
                    lookupAccepted += acc
                } else {
                    emitted = [try runner.decode()]
                }
            } else if let mtpAdapter, let mtpState, draftCount > 0, let lastToken = runner.lastOutputToken {
                var drafts: [Int] = []
                drafts.reserveCapacity(draftCount)
                let preProposal = MTPDraftStateSnapshot(state: mtpState)
                var proposals: [MTPDraftStateSnapshot] = []
                proposals.reserveCapacity(draftCount)
                var draftHidden = runner.residual.map(Float.init)
                var draftToken = lastToken
                for _ in 0..<draftCount {
                    let embedding = try runtime.backend.embeddingRow(
                        token: draftToken, vocabularySize: config.vocabularySize
                    )
                    var broadcastEmbedding = embedding.isEmpty ? [Float](repeating: 0, count: 2_560) : embedding
                    let shardSize = config.vocabularySize / 4
                    guard let root = Rank(rawValue: UInt8(draftToken / shardSize)) else {
                        throw DistributedModelRunnerError.invalidToken(draftToken)
                    }
                    try runtime.coordinatedTransport.broadcastFP32(&broadcastEmbedding, root: root)
                    var proposedToken = 0
                    let result = try mtpAdapter.draft(
                        hidden: draftHidden,
                        embedding: broadcastEmbedding,
                        state: mtpState,
                        lmHead: { hidden in
                            let decision = try runtime.backend.finalDecisionFromHidden(
                                hidden: hidden,
                                vocabularySize: config.vocabularySize,
                                transport: runtime.coordinatedTransport
                            )
                            proposedToken = decision.token
                            return [decision.logit]
                        }
                    )
                    proposals.append(MTPDraftStateSnapshot(state: mtpState))
                    draftHidden = result.residual
                    drafts.append(proposedToken)
                    draftToken = proposedToken
                }
                emitted = try runner.verifySpeculative(draftTokens: drafts)
                let accepted = RunModelCommand.acceptedMTPDraftCount(drafts: drafts, emitted: emitted)
                RunModelCommand.restoreMTPStateAfterVerification(
                    state: mtpState, preProposal: preProposal, proposals: proposals, accepted: accepted
                )
                if let commit = RunModelCommand.acceptedK1Commit(
                    emitted: emitted,
                    proposalCount: drafts.count,
                    residual: runner.speculativeCommitResidual
                ) {
                    let embedding = try runtime.backend.embeddingRow(
                        token: commit.token, vocabularySize: config.vocabularySize
                    )
                    var broadcastEmbedding = embedding.isEmpty ? [Float](repeating: 0, count: 2_560) : embedding
                    let shardSize = config.vocabularySize / 4
                    guard let root = Rank(rawValue: UInt8(commit.token / shardSize)) else {
                        throw DistributedModelRunnerError.invalidToken(commit.token)
                    }
                    try runtime.coordinatedTransport.broadcastFP32(&broadcastEmbedding, root: root)
                    try mtpAdapter.commit(
                        hidden: commit.hidden, embedding: broadcastEmbedding, state: mtpState
                    )
                }
            } else {
                emitted = [try runner.decode()]
            }
            if causalEnabled {
                cp.record(
                    op: .tokenStep, flags: CausalEventFlags.end, layer: 0xFF, tokenPos: UInt32(decodeStepOrdinal),
                    auxID: UInt32(emitted.first?.outputToken ?? 0))
                decodeStepOrdinal += 1
            }
            for step in emitted {
                if generated.count >= maxTokens || stopped { break }
                try append(step)
                if let lastGen = generated.last { tokenHistory.append(lastGen) }
            }
        }
        let decodeWallEnd = DispatchTime.now().uptimeNanoseconds
        if causalEnabled {
            cp.setCurrentDecodeToken(-1)
            // Drain Metal command queues so all async addCompletedHandler GPU timestamps land before serialization!
            let drainMain = runtime.backend.metalContext.commandQueue.makeCommandBuffer()
            drainMain?.commit()
            drainMain?.waitUntilCompleted()
            let drainSpec = runtime.backend.metalContext.specCommandQueue.makeCommandBuffer()
            drainSpec?.commit()
            drainSpec?.waitUntilCompleted()
            let postCalib = try runtime.coordinatedTransport.calibrateClockOffsets()
            cp.recordPostCalibration(postCalib)
            let ttddRoot = FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
            let relDir = ProcessInfo.processInfo.environment["TTDD_CAUSAL_OUT_DIR"] ?? "benchmark-results/causal-profile"
            let tag = ProcessInfo.processInfo.environment["TTDD_CAUSAL_TAG"] ?? "causal"
            let outDir = ttddRoot.appending(path: relDir, directoryHint: .isDirectory)
            try cp.serialize(toDirectory: outDir, tag: tag)
            print(
                String(
                    format: "[TP4-CAUSAL rank=%d] events=%d ts_overhead=%.2f ns dir=%@ tag=%@",
                    runtime.rank.rawValue, cp.recordedEventCount, cp.measuredTimestampOverheadNs, outDir.path, tag
                ))
            fflush(stdout)
        }
        if fastAudit && !profileDecode {
            let decodeWallNs = decodeWallEnd &- decodeWallStart
            let decToks = max(1, generated.count - 1)
            let wallMs = Double(decodeWallNs) / 1_000_000.0 / Double(decToks)
            let cacheTel = runtime.executor.cacheTelemetry
            let l2Tel = runtime.backend.l2CacheTelemetry
            let pfTel = runtime.backend.prefetchTelemetry
            let pfCanc = runtime.backend.prefetchCancelledTelemetry
            let dlTel = runtime.backend.decodeLookaheadTelemetry
            let aneCount = runtime.backend.aneSpecTelemetry
            let syncTel = runtime.backend.gpuSyncTelemetry
            let missTel = runtime.backend.missSchedulerTelemetry
            let activeSyncWaits: UInt64 =
                switch syncTel.mode {
                case .ticketBuffer: syncTel.ticketBufferWaits
                case .sharedEvent: syncTel.sharedEventWaits
                case .statusSpin: syncTel.statusSpinWaits
                }
            let snap = runtime.executor.fastAuditSnapshot(decToks: decToks)
            print(
                String(
                    format:
                        "[TP4-FAST rank=%d] wall=%.2f ms/tok (%.2f tok/s) hits=%llu/%llu l2=%llu/%llu(ins=%llu) pf=%d/%d(-%d) dl=%llu/%llu/%llu ane=%llu sync=%@:%llu(to=%llu) missSched=epf:%llu,w1:%llu/%llu | %@",
                    runtime.rank.rawValue, wallMs, 1000.0 / wallMs,
                    cacheTel.hits, max(1, cacheTel.hits + cacheTel.misses),
                    l2Tel.hits, max(1, l2Tel.hits + l2Tel.misses), l2Tel.inserts,
                    pfTel.served, pfTel.scheduled, pfCanc,
                    dlTel.probes, dlTel.harvests, dlTel.submitted, aneCount,
                    syncTel.mode.rawValue, activeSyncWaits, syncTel.timeoutFallbacks,
                    missTel.earlyPrefetchLaunches, missTel.wave1Dispatches, missTel.wave1Slices,
                    snap
                ))
            fflush(stdout)
        }
        if profileDecode {
            let decodeWallNs = decodeWallEnd &- decodeWallStart
            let decToks = max(1, generated.count - 1)
            let wallMsPerTok = Double(decodeWallNs) / 1_000_000.0 / Double(decToks)
            let steps = runtime.executor.stepDurationSnapshot()
            let cacheTel = runtime.executor.cacheTelemetry
            let totalLookups = max(1, cacheTel.hits + cacheTel.misses)
            let hitPct = Double(cacheTel.hits) * 100.0 / Double(totalLookups)
            let missMBPerTok = Double(cacheTel.missBytes) / (1024.0 * 1024.0) / Double(decToks)
            var ledgerByOp: [String: UInt64] = [:]
            for e in runtime.backend.timingLedger {
                ledgerByOp[e.operation, default: 0] &+= e.durationNanoseconds
            }
            var lines: [String] = []
            let pfTel = runtime.backend.prefetchTelemetry
            lines.append(
                String(
                    format:
                        "[TP4-AUDIT rank=%d] dec_tok=%d wall=%.2f ms/tok (%.2f tok/s) cache_hit=%.1f%% (%llu/%llu) miss_mb=%.2f MB/tok prefetch=%d/%d",
                    runtime.rank.rawValue, decToks, wallMsPerTok, 1000.0 / wallMsPerTok,
                    hitPct, cacheTel.hits, totalLookups, missMBPerTok, pfTel.served, pfTel.scheduled
                ))
            let stepSummary = steps.sorted { $0.value > $1.value }
                .map { String(format: "%@=%.2f", $0.key, $0.value * 1000.0 / Double(decToks)) }
                .joined(separator: " ")
            lines.append("[TP4-STEPS rank=\(runtime.rank.rawValue) ms/tok] \(stepSummary)")
            let opSummary = ledgerByOp.sorted { $0.value > $1.value }
                .map { String(format: "%@=%.2f", $0.key, Double($0.value) / 1_000_000.0 / Double(decToks)) }
                .joined(separator: " ")
            lines.append("[TP4-LEDGER rank=\(runtime.rank.rawValue) ms/tok] \(opSummary)")
            if let gp = runtime.backend.gpuProfileSnapshot() {
                var totalWall: UInt64 = 0
                var totalGPU: UInt64 = 0
                var totalCalls = 0
                let gpuSummary = gp.sorted { $0.value.wallNanoseconds > $1.value.wallNanoseconds }.map { k, v -> String in
                    totalWall &+= v.wallNanoseconds
                    totalGPU &+= v.gpuNanoseconds
                    totalCalls += v.calls
                    let w = Double(v.wallNanoseconds) / 1_000_000.0 / Double(decToks)
                    let g = Double(v.gpuNanoseconds) / 1_000_000.0 / Double(decToks)
                    let c = Double(v.calls) / Double(decToks)
                    return String(format: "%@(calls=%.1f gpu=%.2f wall=%.2f host=%.2f)", k, c, g, w, w - g)
                }.joined(separator: " ")
                let tw = Double(totalWall) / 1_000_000.0 / Double(decToks)
                let tg = Double(totalGPU) / 1_000_000.0 / Double(decToks)
                lines.append(
                    String(
                        format: "[TP4-GPU rank=%d ms/tok] total_calls=%.1f total_gpu=%.2f total_wall=%.2f total_host_ovh=%.2f | %@",
                        runtime.rank.rawValue, Double(totalCalls) / Double(decToks), tg, tw, tw - tg, gpuSummary
                    ))
            }
            print(lines.joined(separator: "\n"))
            fflush(stdout)
        }
        if promptLookupK > 0 && runtime.rank.rawValue == 0 && lookupRounds > 0 {
            let pct = lookupProposed > 0 ? Double(lookupAccepted) * 100.0 / Double(lookupProposed) : 0.0
            print(
                String(
                    format: "[prompt-lookup] rounds=%d accepted=%d/%d (%.1f%%) total_gen=%d",
                    lookupRounds, lookupAccepted, lookupProposed, pct, generated.count))
            fflush(stdout)
        }
        return (generated, stopped ? .stop : .length, cacheReadTokens, cacheWriteTokens)
    }

    public static func run(options: ServeOptions) async throws {
        if options.engine == .mistralV2 {
            try await V2ServeCommand.run(options: options)
            return
        }
        if options.engine == .mistral {
            try await Mistral5NanoServeCommand.run(options: options)
            return
        }
        if options.anePrefillBatchMode != .off {
            setenv("TTDD_ANE_PREFILL_BATCH", "1", 1)
            setenv(
                "TTDD_ANE_PREFILL_EXACT",
                options.anePrefillBatchMode == .exact ? "1" : "0", 1)
        }
        if let cap = options.anePrefillBandwidthCapGBs {
            setenv("TTDD_ANE_PREFILL_BW_CAP_GBS", String(cap), 1)
        }
        let runtime = try ProductionRuntime.loadAndConnect(
            rank: options.rank,
            packagesRoot: options.packagesDirectory,
            cacheCapacity: options.cacheCapacity,
            timeoutSeconds: options.timeoutSeconds > 0 ? Int(options.timeoutSeconds.rounded(.up)) : 300,
            persistentChannels: true,
            observeRoutedActivations: false,
            anePrefillRoot: options.anePrefillRoot,
            maxSeqLen: options.maxContextLength
        )
        runtime.backend.enableExpertRollbackBackups = false
        let lifecycle = ServeClusterLifecycle(abort: { try runtime.coordinatedTransport.abort() })
        let config = DistributedModelRunConfiguration(
            maxContextLength: options.maxContextLength,
            perTokenRollbackCheckpoint: false,
            skipNonTerminalPrefillDecisions: options.mtpDraftK == 0
        )
        let metricsDirectory: URL = if let env = ProcessInfo.processInfo.environment["TTDD_METRICS_DIR"],
            !env.isEmpty {
            URL(fileURLWithPath: env, isDirectory: true)
        } else {
            FileManager.default.homeDirectoryForCurrentUser
                .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        }
        let liveMetrics = TTDDLiveMetrics(
            rank: Int(options.rank.rawValue), directory: metricsDirectory)
        let prewarmStart = DispatchTime.now().uptimeNanoseconds
        try runtime.backend.prewarmDenseWeightsForServing(vocabularySize: config.vocabularySize)
        let prewarmedExperts = try runtime.backend.prewarmExpertSlabForServing(cache: runtime.executor.cache)
        if ProcessInfo.processInfo.environment["TTDD_ANE_REPREWARM"] == "1" {
            let anePrewarmStart = DispatchTime.now().uptimeNanoseconds
            try runtime.backend.prewarmANEPrefill()
            let anePrewarmMs = Double(DispatchTime.now().uptimeNanoseconds &- anePrewarmStart) / 1_000_000.0
            print(String(format: "[serve rank=%d] ANE prefill re-prewarmed in %.1f ms", options.rank.rawValue, anePrewarmMs))
            fflush(stdout)
        }
        let prewarmMs = Double(DispatchTime.now().uptimeNanoseconds &- prewarmStart) / 1_000_000.0
        let mtlMiB = Double(runtime.backend.metalContext.device.currentAllocatedSize) / 1_048_576.0
        let maxWsMiB = Double(runtime.backend.metalContext.device.recommendedMaxWorkingSetSize) / 1_048_576.0
        var heapParts: [String] = []
        if let wh = runtime.backend.metalContext.immutableWeightHeap {
            heapParts.append(String(format: "wheap=%.1f/%.1f MiB", Double(wh.usedSize) / 1_048_576.0, Double(wh.size) / 1_048_576.0))
        }
        if let h = runtime.backend.metalContext.sharedHeap {
            heapParts.append(String(format: "heap=%.1f/%.1f MiB", Double(h.usedSize) / 1_048_576.0, Double(h.size) / 1_048_576.0))
        }
        let heapInfo = heapParts.isEmpty ? "" : ", " + heapParts.joined(separator: ", ")
        print(
            String(
                format: "[serve rank=%d] dense + %d expert slices prewarmed in %.1f ms (mtl_alloc=%.1f/%.1f MiB%@)",
                options.rank.rawValue, prewarmedExperts, prewarmMs, mtlMiB, maxWsMiB, heapInfo
            ))
        fflush(stdout)
        guard let rootRank = Rank(rawValue: 0) else {
            throw RunModelCLIError.invalidOptionValue("--rank", "invalid root rank")
        }
        let mtpAdapter: MTPDraftPrimitiveAdapter?
        if options.mtpDraftK > 0 {
            let tensors = try MTPBF16TensorAdapter(
                overlayRoot: MTPDraftHead.defaultOverlayDirectory(rank: options.rank)
            )
            tensors.metalContext = runtime.backend.metalContext
            mtpAdapter = MTPDraftPrimitiveAdapter(tensors: tensors)
        } else {
            mtpAdapter = nil
        }

        if options.rank.rawValue == 0 {
            // Rank 0 loads the tokenizer and binds HTTP before the shared barrier. Any
            // failure aborts the coordinated transport so worker ranks waiting at the
            // barrier fail promptly instead of blocking in a ring collective.
            let tokenizer: QwenRawTokenizer
            let server: OpenAIHTTPServer
            do {
                tokenizer = try await QwenRawTokenizer(tokenizerDirectory: options.tokenizerPath)
                var nextRequestID = 1
                let visionAvailable = Qwen38VisionEncoder.isAvailable(in: options.packagesDirectory)
                let advertisedCapabilities = OpenAIModelCapabilities(
                    vision: visionAvailable, video: visionAvailable, pdf: visionAvailable,
                    tools: true, reasoning: true, temperature: true,
                    contextWindow: ServeCommand.maxPromptTokens)
                let samplingBox = ServeSamplingBox()
                let constraintBox = ServeConstraintBox()
                let promptCacheBox = ServePromptCacheBox()
                let grammarEngine: XGrammarConstraintEngine?
                do {
                    grammarEngine = try XGrammarConstraintEngine(
                        tokenizer: tokenizer,
                        vocabularySize: config.vocabularySize,
                        stopTokenIDs: config.stoppingTokenIDs)
                } catch {
                    grammarEngine = nil
                    FileHandle.standardError.write(
                        Data("constraint grammar engine unavailable: \(error)\n".utf8))
                }
                let adapter = OpenAIURLModelAdapter(
                    modelID: OpenAIModelIdentity.current,
                    modelCapabilities: advertisedCapabilities,
                    readinessCheck: { lifecycle.isReady },
                    chatPromptFormatter: { messages, templateOptions in
                        try tokenizer.formatChatPrompt(
                            messages: messages.map {
                                QwenChatMessage(
                                    role: $0.role, content: $0.content,
                                    reasoningContent: $0.reasoningContent,
                                    toolCalls: $0.toolCalls, toolCallID: $0.toolCallID)
                            },
                            options: templateOptions)
                    },
                    applySampling: { samplingBox.set($0) },
                    generateTextWithEvents: { prompt, attachments, maxTokens, emit in
                        let cancellation = OpenAIGenerationCancellation.current
                        if cancellation?.isCancelled == true {
                            throw OpenAIServerError.cancelled
                        }
                        cancellation?.setCancelHandler {
                            try? runtime.coordinatedTransport.abort()
                        }
                        defer { cancellation?.clearCancelHandler() }
                        let prepared: (tokens: [Int], mediaPositions: [Int], mediaRows: [[Float]])
                        do {
                            prepared = try prepareMultimodalPrompt(
                                prompt: prompt,
                                attachments: attachments,
                                tokenizer: tokenizer,
                                packagesRoot: options.packagesDirectory
                            )
                        } catch let error as OpenAIServerError {
                            throw error
                        } catch {
                            throw OpenAIServerError.invalidRequest("invalid or unsupported media input")
                        }
                        let (promptIDs, mediaPositions, mediaRows) = prepared
                        if cancellation?.isCancelled == true {
                            throw OpenAIServerError.cancelled
                        }
                        guard !promptIDs.isEmpty else {
                            throw OpenAIServerError.invalidRequest("prompt produced no tokens")
                        }
                        guard promptIDs.count < config.maxContextLength else {
                            throw OpenAIServerError.payloadTooLarge(promptIDs.count)
                        }
                        let effectiveMaxTokens = min(maxTokens, config.maxContextLength - promptIDs.count)
                        try validateContext(
                            promptCount: promptIDs.count,
                            maxTokens: effectiveMaxTokens,
                            maxContextLength: config.maxContextLength
                        )
                        let activeConstraint = constraintBox.current
                        let preparedConstraint: PreparedTokenConstraint?
                        if let activeConstraint {
                            guard let grammarEngine else {
                                throw TokenConstraintError.compilationFailed
                            }
                            preparedConstraint = try grammarEngine.prepare(activeConstraint)
                        } else {
                            preparedConstraint = nil
                        }
                        final class AsyncSSEState: @unchecked Sendable {
                            var detokenizer: QwenIncrementalDetokenizer
                            let emitFn: (OpenAIGeneratedDelta) throws -> Void
                            var firstError: (any Error)?
                            var emittedToken = false
                            var collectedLogprobs: [(delta: String, logprob: Double, top: [(Int, Double)])] = []
                            let lock = NSLock()
                            init(
                                tokenizer: QwenRawTokenizer,
                                emit: @escaping (OpenAIGeneratedDelta) throws -> Void
                            ) {
                                self.detokenizer = QwenIncrementalDetokenizer(tokenizer: tokenizer)
                                self.emitFn = emit
                            }
                            func markTokenEmitted() {
                                lock.lock()
                                emittedToken = true
                                lock.unlock()
                            }
                            var hasEmittedToken: Bool {
                                lock.lock()
                                defer { lock.unlock() }
                                return emittedToken
                            }
                        }
                        let sseQueue = DispatchQueue(label: "ttdd.serve.sse", qos: .utility)
                        let sseState = AsyncSSEState(tokenizer: tokenizer, emit: emit)
                        let stallTimeoutSeconds = max(
                            1.0,
                            Double(ProcessInfo.processInfo.environment["TTDD_STALL_TIMEOUT_SECONDS"] ?? "60")
                                ?? 60.0)
                        let maxStallAttempts = max(
                            1,
                            Int(ProcessInfo.processInfo.environment["TTDD_STALL_MAX_ATTEMPTS"] ?? "3") ?? 3)
                        var stallAttempt = 0
                        while true {
                            stallAttempt += 1
                            let stallWatchdog = ServeRequestStallWatchdog(
                                timeoutSeconds: stallTimeoutSeconds
                            ) {
                                try? runtime.coordinatedTransport.abort()
                            }
                            defer { stallWatchdog.stop() }
                            let requestID = nextRequestID
                            nextRequestID = nextRequestID == maxControlRequestID ? 1 : nextRequestID + 1
                            let frames = try encodeControlFrames(
                                promptIDs: promptIDs, maxTokens: effectiveMaxTokens, requestID: requestID
                            )
                            liveMetrics.beginAttempt(
                                promptTokens: promptIDs.count,
                                maxTokens: effectiveMaxTokens,
                                attempt: stallAttempt,
                                maxAttempts: maxStallAttempts
                            )
                            do {
                                let execution = try withRequestWatchdog(
                                    lifecycle: lifecycle, timeoutSeconds: options.timeoutSeconds
                                ) {
                                    let maskSource = try preparedConstraint?.makeSource()
                                    runtime.backend.beginTokenMasking(
                                        active: preparedConstraint != nil, source: maskSource)
                                    defer { runtime.backend.beginTokenMasking(active: false) }
                                    var promptCacheFrame = encodePromptCacheFrame(
                                        promptCacheBox.current)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &promptCacheFrame, root: rootRank)
                                    var promptCacheTTLFrame = encodePromptCacheTTLFrame(
                                        promptCacheBox.currentTTL)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &promptCacheTTLFrame, root: rootRank)
                                    var promptCacheBreakpointsFrame =
                                        encodePromptCacheBreakpointsFrame(
                                            promptCacheBox.currentBreakpoints)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &promptCacheBreakpointsFrame, root: rootRank)
                                    var promptCacheBreakpointTTLsFrame =
                                        encodePromptCacheBreakpointTTLsFrame(
                                            promptCacheBox.currentBreakpointTTLs)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &promptCacheBreakpointTTLsFrame, root: rootRank)
                                    var constraintFrame = encodeConstraintFrame(
                                        active: preparedConstraint != nil)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &constraintFrame, root: rootRank)
                                    var samplingFrame = encodeSamplingFrame(samplingBox.current)
                                    try runtime.coordinatedTransport.broadcastFP32(
                                        &samplingFrame, root: rootRank)
                                    stallWatchdog.progress()
                                    for var frame in frames {
                                        try runtime.coordinatedTransport.broadcastFP32(&frame, root: rootRank)
                                        stallWatchdog.progress()
                                    }
                                    let mediaEmbeddings = try broadcastMediaEmbeddings(
                                        positions: mediaPositions, rows: mediaRows, promptCount: promptIDs.count,
                                        transport: runtime.coordinatedTransport, root: rootRank
                                    )
                                    stallWatchdog.progress()
                                    return try executeRequest(
                                        runtime: runtime,
                                        config: config,
                                        promptIDs: promptIDs,
                                        mediaEmbeddings: mediaEmbeddings,
                                        maxTokens: effectiveMaxTokens,
                                        mtpDraftK: options.mtpDraftK,
                                        mtpAdapter: mtpAdapter,
                                        sampling: samplingBox.current,
                                        promptCache: promptCacheBox.current,
                                        promptCacheTTL: promptCacheBox.currentTTL,
                                        promptCacheBreakpoints: promptCacheBox.currentBreakpoints,
                                        promptCacheBreakpointTTLs:
                                            promptCacheBox.currentBreakpointTTLs,
                                        onToken: { token in
                                            sseState.lock.lock()
                                            let err = sseState.firstError
                                            sseState.lock.unlock()
                                            if let err { throw err }
                                            sseState.markTokenEmitted()
                                            // Read the engine's record for this token now; the
                                            // next step overwrites it.
                                            let logprob = runtime.backend.lastTokenLogprob
                                            let topLogprobs = runtime.backend.lastTopLogprobs
                                            sseQueue.async {
                                                sseState.lock.lock()
                                                if sseState.firstError != nil {
                                                    sseState.lock.unlock()
                                                    return
                                                }
                                                sseState.lock.unlock()
                                                do {
                                                    let delta = try sseState.detokenizer.append(token)
                                                    if !delta.isEmpty {
                                                        let tokenLogprob: OpenAITokenLogprob? = logprob.map { value in
                                                            OpenAITokenLogprob(
                                                                token: delta, logprob: value,
                                                                top: topLogprobs.map {
                                                                    OpenAITopLogprob(
                                                                        token: tokenizer.decode([$0.0]),
                                                                        logprob: $0.1)
                                                                })
                                                        }
                                                        try sseState.emitFn(
                                                            OpenAIGeneratedDelta(
                                                                text: delta, logprob: tokenLogprob))
                                                    }
                                                    // A token the detokenizer suppresses (EOS) emits
                                                    // nothing, so it gets no logprob entry either.
                                                    if let logprob, !delta.isEmpty {
                                                        sseState.lock.lock()
                                                        sseState.collectedLogprobs.append(
                                                            (delta, logprob, topLogprobs))
                                                        sseState.lock.unlock()
                                                    }
                                                } catch {
                                                    sseState.lock.lock()
                                                    if sseState.firstError == nil { sseState.firstError = error }
                                                    sseState.lock.unlock()
                                                }
                                            }
                                        },
                                        onProgress: { stallWatchdog.progress() },
                                        onPrefillProgress: { completed in
                                            liveMetrics.prefillProgress(completed: completed)
                                        },
                                        onDecodeProgress: { generated in
                                            liveMetrics.decodeProgress(generated: generated)
                                        }
                                    )
                                }
                                sseQueue.sync {}
                                if let err = sseState.firstError { throw err }
                                let finalDelta = try sseState.detokenizer.finish()
                                if !finalDelta.isEmpty {
                                    try sseState.emitFn(OpenAIGeneratedDelta(text: finalDelta))
                                }
                                let tokenLogprobs: [OpenAITokenLogprob]? = sseState.lock.withLock {
                                    guard !sseState.collectedLogprobs.isEmpty else { return nil }
                                    return sseState.collectedLogprobs.map { entry in
                                        OpenAITokenLogprob(
                                            token: entry.delta,
                                            logprob: entry.logprob,
                                            top: entry.top.map {
                                                OpenAITopLogprob(
                                                    token: tokenizer.decode([$0.0]),
                                                    logprob: $0.1)
                                            })
                                    }
                                }
                                liveMetrics.finish(error: nil)
                                return OpenAIGenerationResult(
                                    text: sseState.detokenizer.text,
                                    promptTokens: promptIDs.count,
                                    completionTokens: execution.tokens.count,
                                    finishReason: execution.finishReason,
                                    tokenLogprobs: tokenLogprobs,
                                    cacheReadTokens: execution.cacheReadTokens,
                                    cacheWriteTokens: execution.cacheWriteTokens
                                )
                            } catch OpenAIServerError.socketFailed(let operation, let code) {
                                // A streaming client that stops reading must end only its own
                                // connection. Abort the shared prefill/decode so the next
                                // request is not queued behind work nobody is waiting for.
                                if cancellation != nil {
                                    cancellation?.cancel()
                                    runtime.backend.resetForNewRequest()
                                    liveMetrics.finish(error: "cancelled")
                                    throw OpenAIServerError.cancelled
                                }
                                liveMetrics.finish(error: "socket failed")
                                throw OpenAIServerError.socketFailed(operation, code)
                            } catch {
                                if cancellation?.isCancelled == true {
                                    runtime.backend.resetForNewRequest()
                                    liveMetrics.finish(error: "cancelled")
                                    throw OpenAIServerError.cancelled
                                }
                                if stallWatchdog.didTimeout {
                                    runtime.backend.resetForNewRequest()
                                    if !sseState.hasEmittedToken, stallAttempt < maxStallAttempts {
                                        FileHandle.standardError.write(
                                            Data(
                                                "generation stalled; restarting request (attempt \(stallAttempt + 1)/\(maxStallAttempts))\n"
                                                    .utf8))
                                        liveMetrics.stalled(
                                            attempt: stallAttempt, maxAttempts: maxStallAttempts)
                                        continue
                                    }
                                    FileHandle.standardError.write(
                                        Data("generation stalled after \(stallAttempt) attempt(s)\n".utf8))
                                    liveMetrics.finish(error: "stalled")
                                    throw OpenAIServerError.stalled
                                }
                                liveMetrics.finish(error: "server error")
                                try lifecycle.fail(error)
                            }
                        }
                    },
                    tokenizePrompt: { tokenizer.encode($0) },
                    countPromptTokens: { tokenizer.encode($0).count },
                    applyConstraint: { constraintBox.set($0) },
                    supportsTokenConstraints: grammarEngine != nil,
                    applyPromptCache: { promptCacheBox.set($0) },
                    applyPromptCacheTTL: { promptCacheBox.setTTL($0) },
                    applyPromptCacheBreakpoints: { promptCacheBox.setBreakpoints($0) },
                    applyPromptCacheBreakpointTTLs: {
                        promptCacheBox.setBreakpointTTLs($0)
                    },
                    liveMetrics: liveMetrics
                )
                server = try OpenAIURLService.makeServer(
                    host: options.host, port: options.port,
                    adapter: adapter, metricsDirectory: metricsDirectory,
                    apiKey: options.apiKey, requireAuth: options.requireAuth).server
            } catch {
                try lifecycle.fail(error)
            }
            // Synchronize after rank-0 setup so workers either observe a ready server
            // or a coordinated abort, never an unbounded ring wait.
            try runtime.coordinatedTransport.checkpointBarrier(position: 0)
            print("TTDD OpenAI cluster server listening on http://\(options.host):\(server.port)")
            fflush(stdout)
            try lifecycle.run {
                try server.acceptConnections()
            }
            return
        }

        // Worker ranks wait at the same barrier that rank 0 reaches after setup.
        try runtime.coordinatedTransport.checkpointBarrier(position: 0)
        print("TTDD worker rank \(options.rank.rawValue) ready and awaiting cluster requests...")
        fflush(stdout)
        try lifecycle.run {
            var assembler = ServeControlAssembler()
            var sampling = SamplingConfiguration.greedy
            var constraintActive = false
            var promptCacheOverride: Bool?
            var promptCacheTTLOverride: TimeInterval?
            var promptCacheBreakpointsOverride: [Int] = []
            var promptCacheBreakpointTTLOverrides: [TimeInterval?] = []
            while true {
                do {
                    var frame = [Float](repeating: 0, count: controlFrameLength)
                    try runtime.coordinatedTransport.broadcastFP32(&frame, root: rootRank)
                    switch try assembler.accept(frame) {
                    case .shutdown:
                        return
                    case .incomplete:
                        continue
                    case .sampling(let configuration):
                        sampling = configuration
                        continue
                    case .constraint(let active):
                        constraintActive = active
                        continue
                    case .promptCache(let value):
                        promptCacheOverride = value
                        continue
                    case .promptCacheTTL(let value):
                        promptCacheTTLOverride = value
                        continue
                    case .promptCacheBreakpoints(let value):
                        promptCacheBreakpointsOverride = value
                        continue
                    case .promptCacheBreakpointTTLs(let value):
                        promptCacheBreakpointTTLOverrides = value
                        continue
                    case .request(let request):
                        let mediaEmbeddings = try broadcastMediaEmbeddings(
                            positions: [], rows: [], promptCount: request.promptIDs.count,
                            transport: runtime.coordinatedTransport, root: rootRank
                        )
                        liveMetrics.beginAttempt(
                            promptTokens: request.promptIDs.count,
                            maxTokens: request.maxTokens,
                            attempt: 1,
                            maxAttempts: 0
                        )
                        runtime.backend.beginTokenMasking(active: constraintActive)
                        defer { runtime.backend.beginTokenMasking(active: false) }
                        _ = try withRequestWatchdog(
                            lifecycle: lifecycle, timeoutSeconds: options.timeoutSeconds
                        ) {
                            try executeRequest(
                                runtime: runtime,
                                config: config,
                                promptIDs: request.promptIDs,
                                mediaEmbeddings: mediaEmbeddings,
                                maxTokens: request.maxTokens,
                                mtpDraftK: options.mtpDraftK,
                                mtpAdapter: mtpAdapter,
                                sampling: sampling,
                                promptCache: promptCacheOverride,
                                promptCacheTTL: promptCacheTTLOverride,
                                promptCacheBreakpoints: promptCacheBreakpointsOverride,
                                promptCacheBreakpointTTLs: promptCacheBreakpointTTLOverrides,
                                onToken: { _ in },
                                onPrefillProgress: { completed in
                                    liveMetrics.prefillProgress(completed: completed)
                                },
                                onDecodeProgress: { generated in
                                    liveMetrics.decodeProgress(generated: generated)
                                }
                            )
                        }
                        liveMetrics.finish(error: nil)
                        constraintActive = false
                    }
                } catch {
                    // Rank 0 aborts the ring transport when a client
                    // disconnects. Rejoin the control path on the next
                    // request instead of exiting the worker process.
                    FileHandle.standardError.write(
                        Data("worker request interrupted; recovering: \(String(describing: error))\n".utf8))
                    liveMetrics.finish(error: "worker recovery")
                    try? runtime.coordinatedTransport.abort()
                    runtime.backend.resetForNewRequest()
                    assembler = ServeControlAssembler()
                    sampling = .greedy
                    constraintActive = false
                    continue
                }
            }
        }
    }

    private static func broadcastMediaEmbeddings(
        positions: [Int],
        rows: [[Float]],
        promptCount: Int,
        transport: any DistributedRunnerTransporting,
        root: Rank
    ) throws -> [Int: [Float16]] {
        guard (1...maxPromptTokens).contains(promptCount), positions.count <= promptCount,
            positions.count == rows.count, rows.allSatisfy({ $0.count == 2_560 })
        else { throw OpenAIServerError.invalidRequest("invalid media geometry") }
        var header = [Float](repeating: 0, count: controlFrameLength)
        header[0] = Float(positions.count)
        let inlineCount = min(positions.count, controlFrameLength - 1)
        for i in 0..<inlineCount { header[1 + i] = Float(positions[i]) }
        try transport.broadcastFP32(&header, root: root)
        guard let total = Int(exactly: header[0]), (0...promptCount).contains(total) else {
            throw OpenAIServerError.invalidRequest("invalid media count")
        }
        guard total > 0 else { return [:] }
        func position(_ value: Float) throws -> Int {
            guard let index = Int(exactly: value), (0..<promptCount).contains(index) else {
                throw OpenAIServerError.invalidRequest("invalid media position")
            }
            return index
        }
        var allPositions: [Int] = []
        allPositions.reserveCapacity(total)
        let firstChunk = min(total, controlFrameLength - 1)
        for i in 0..<firstChunk { allPositions.append(try position(header[1 + i])) }
        var offset = firstChunk
        while offset < total {
            var posFrame = [Float](repeating: 0, count: controlFrameLength)
            let chunk = min(total - offset, controlFrameLength)
            if positions.count == total {
                for i in 0..<chunk { posFrame[i] = Float(positions[offset + i]) }
            }
            try transport.broadcastFP32(&posFrame, root: root)
            for i in 0..<chunk { allPositions.append(try position(posFrame[i])) }
            offset += chunk
        }
        guard Set(allPositions).count == total else {
            throw OpenAIServerError.invalidRequest("duplicate media position")
        }
        var result: [Int: [Float16]] = [:]
        result.reserveCapacity(total)
        for i in 0..<total {
            var row = i < rows.count ? rows[i] : [Float](repeating: 0, count: 2_560)
            try transport.broadcastFP32(&row, root: root)
            result[allPositions[i]] = row.map(Float16.init)
        }
        return result
    }

    private static func prepareMultimodalPrompt(
        prompt: String,
        attachments: [OpenAIMediaAttachment],
        tokenizer: QwenRawTokenizer,
        packagesRoot: URL
    ) throws -> (tokens: [Int], mediaPositions: [Int], mediaRows: [[Float]]) {
        guard !attachments.isEmpty else {
            return (tokenizer.encode(prompt), [], [])
        }
        guard Qwen38VisionEncoder.isAvailable(in: packagesRoot) else {
            throw OpenAIServerError.invalidRequest("vision support is not installed on this server")
        }
        let visionStartIDs = tokenizer.encode(Qwen38VisionEncoder.visionStartToken)
        let visionEndIDs = tokenizer.encode(Qwen38VisionEncoder.visionEndToken)
        let imagePadIDs = tokenizer.encode(Qwen38VisionEncoder.imagePadToken)
        let videoPadIDs = tokenizer.encode(Qwen38VisionEncoder.videoPadToken)
        guard let vsID = visionStartIDs.first,
            let veID = visionEndIDs.first,
            let imgPadID = imagePadIDs.first,
            let vidPadID = videoPadIDs.first
        else {
            throw OpenAIServerError.invalidRequest("tokenizer missing Qwen vision special tokens")
        }

        let imageMarker = "<|vision_start|><|image_pad|><|vision_end|>"
        let videoMarker = "<|vision_start|><|video_pad|><|vision_end|>"
        var tokens: [Int] = []
        var mediaPositions: [Int] = []
        var mediaRows: [[Float]] = []

        func appendAttachment(_ attachment: OpenAIMediaAttachment) throws {
            switch attachment {
            case .image(let data):
                let encoded = try Qwen38VisionEncoder.encode(image: data, packagesRoot: packagesRoot)
                tokens.append(vsID)
                for r in 0..<encoded.tokenCount {
                    mediaPositions.append(tokens.count)
                    let base = r * encoded.hiddenSize
                    mediaRows.append(Array(encoded.rows[base..<(base + encoded.hiddenSize)]))
                    tokens.append(imgPadID)
                }
                tokens.append(veID)
            case .pdf(let data):
                let pages = try Qwen38VisionEncoder.encode(pdf: data, packagesRoot: packagesRoot)
                for page in pages {
                    tokens.append(vsID)
                    for r in 0..<page.tokenCount {
                        mediaPositions.append(tokens.count)
                        let base = r * page.hiddenSize
                        mediaRows.append(Array(page.rows[base..<(base + page.hiddenSize)]))
                        tokens.append(imgPadID)
                    }
                    tokens.append(veID)
                }
            case .video(let data):
                let box = ExecutionResultBox<EncodedVideo>()
                let sem = DispatchSemaphore(value: 0)
                Task.detached {
                    do {
                        box.set(.success(try await Qwen38VisionEncoder.encode(video: data, packagesRoot: packagesRoot)))
                    } catch {
                        box.set(.failure(error))
                    }
                    sem.signal()
                }
                sem.wait()
                let video = try box.get()
                for g in 0..<video.groupCount {
                    let ts = String(format: "<%.1f seconds>", video.timestamps[g])
                    tokens.append(contentsOf: tokenizer.encode(ts))
                    tokens.append(vsID)
                    let groupBase = g * video.frameTokenCount
                    for r in 0..<video.frameTokenCount {
                        mediaPositions.append(tokens.count)
                        let base = (groupBase + r) * video.hiddenSize
                        mediaRows.append(Array(video.rows[base..<(base + video.hiddenSize)]))
                        tokens.append(vidPadID)
                    }
                    tokens.append(veID)
                }
            }
        }

        var attachIdx = 0
        var cursor = prompt.startIndex

        while cursor < prompt.endIndex {
            let nextImg = prompt.range(of: imageMarker, range: cursor..<prompt.endIndex)
            let nextVid = prompt.range(of: videoMarker, range: cursor..<prompt.endIndex)
            let nextRange: Range<String.Index>?
            switch (nextImg, nextVid) {
            case (let a?, let b?): nextRange = a.lowerBound <= b.lowerBound ? a : b
            case (let a?, nil): nextRange = a
            case (nil, let b?): nextRange = b
            case (nil, nil): nextRange = nil
            }
            guard let range = nextRange else {
                tokens.append(contentsOf: tokenizer.encode(String(prompt[cursor..<prompt.endIndex])))
                break
            }
            if cursor < range.lowerBound {
                tokens.append(contentsOf: tokenizer.encode(String(prompt[cursor..<range.lowerBound])))
            }
            guard attachIdx < attachments.count else {
                throw OpenAIServerError.invalidRequest("media marker count exceeds attachments")
            }
            try appendAttachment(attachments[attachIdx])
            attachIdx += 1
            cursor = range.upperBound
        }
        // A client may attach media without the template's placeholder (some
        // clients emit only the media part). Append what is left instead of
        // silently answering text-only, which is the failure this path exists
        // to prevent.
        while attachIdx < attachments.count {
            try appendAttachment(attachments[attachIdx])
            attachIdx += 1
        }
        return (tokens, mediaPositions, mediaRows)
    }
}
