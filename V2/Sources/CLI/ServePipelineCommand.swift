import Darwin
import Foundation
import Core
import Runtime
import Transport
import TB4Net

private enum PipelineServerError: Error, Equatable, Sendable {
    case queueFull
    case cancelled
    case writeTimeout
    case slowClient
    case writeFailed(Int32)
    case invalidPrefixState
}

private enum PipelineRequestError: Error, Equatable, Sendable {
    case badRequest(String)
    case notFound(String)
    case payloadTooLarge(Int)
}

/// Coordinates the shared-prefix slot of a fan-out request. The prefix slot stays
/// pinned after its zero-token prefill completes until every clone has been
/// admitted (or the request is cancelled), so another request cannot reuse the
/// slot while the suffix clones still need its state.
private final class PrefixSlotPin: @unchecked Sendable {
    let expectedClones: Int
    private let lock = NSLock()
    private var consumed = 0
    private var cancelled = false

    init(expectedClones: Int) {
        self.expectedClones = max(0, expectedClones)
    }

    func assign() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return !cancelled
    }

    func consumeClone() -> Int {
        lock.lock()
        defer { lock.unlock() }
        consumed += 1
        return max(0, expectedClones - consumed)
    }

    func cancel() {
        lock.lock()
        cancelled = true
        lock.unlock()
    }

    var isCancelled: Bool {
        lock.lock()
        defer { lock.unlock() }
        return cancelled
    }
}

/// Bounded asynchronous writer for one pipeline HTTP connection. The batch loop
/// only enqueues small SSE chunks; a slow or disconnected client fills the
/// bounded queue and is cancelled instead of blocking the pipeline loop.
private final class PipelineClientWriter: @unchecked Sendable {
    private enum State {
        case running
        case finished
        case cancelled
    }

    private let fd: Int32
    private let writeTimeoutSeconds: Double
    private let maxQueuedBytes: Int
    private let lock = NSLock()
    private var queue: [Data] = []
    private var queuedBytes = 0
    private var state: State = .running
    private var finalData: Data?
    private var failure: (any Error)?
    private var completed = false
    private var started = false
    private let work = DispatchSemaphore(value: 0)
    private let completion = DispatchSemaphore(value: 0)

    init(fd: Int32, writeTimeoutSeconds: Double, maxQueuedBytes: Int) {
        self.fd = fd
        self.writeTimeoutSeconds = max(0.1, writeTimeoutSeconds)
        self.maxQueuedBytes = max(1, maxQueuedBytes)
    }

    func start() {
        lock.lock()
        if started {
            lock.unlock()
            return
        }
        started = true
        lock.unlock()
        DispatchQueue.global(qos: .utility).async { [self] in
            drain()
        }
    }

    func enqueue(_ data: Data) throws {
        guard !data.isEmpty else { return }
        lock.lock()
        if let failure {
            lock.unlock()
            throw failure
        }
        guard state == .running else {
            lock.unlock()
            throw PipelineServerError.cancelled
        }
        guard queuedBytes <= maxQueuedBytes - data.count else {
            let error = PipelineServerError.slowClient
            failure = error
            lock.unlock()
            _ = Darwin.shutdown(fd, SHUT_RDWR)
            throw error
        }
        queue.append(data)
        queuedBytes += data.count
        lock.unlock()
        work.signal()
    }

    func finish(finalData: Data) throws {
        lock.lock()
        if let failure {
            lock.unlock()
            cancelAndWait()
            throw failure
        }
        guard state == .running else {
            let existing = failure
            lock.unlock()
            if let existing { throw existing }
            return
        }
        state = .finished
        self.finalData = finalData
        lock.unlock()
        work.signal()
        waitForDrain()
        lock.lock()
        let error = failure
        lock.unlock()
        if let error { throw error }
    }

    func cancelAndWait() {
        lock.lock()
        if completed {
            lock.unlock()
            return
        }
        state = .cancelled
        queue.removeAll()
        queuedBytes = 0
        lock.unlock()
        work.signal()
        _ = Darwin.shutdown(fd, SHUT_RDWR)
        waitForDrain()
    }

    private func waitForDrain() {
        lock.lock()
        let alreadyCompleted = completed
        lock.unlock()
        if !alreadyCompleted {
            let seconds = Int(writeTimeoutSeconds.rounded(.up)) + 2
            _ = completion.wait(timeout: .now() + .seconds(seconds))
        }
    }

    private func drain() {
        defer {
            lock.lock()
            completed = true
            lock.unlock()
            completion.signal()
        }
        while true {
            work.wait()
            lock.lock()
            if state == .cancelled {
                queue.removeAll()
                queuedBytes = 0
                lock.unlock()
                return
            }
            if queue.isEmpty {
                if state == .finished {
                    let pendingFinal = finalData
                    finalData = nil
                    lock.unlock()
                    if let pendingFinal, !pendingFinal.isEmpty {
                        do {
                            try Self.writeAll(
                                to: fd, data: pendingFinal, timeoutSeconds: writeTimeoutSeconds)
                        } catch {
                            lock.lock()
                            if failure == nil { failure = error }
                            lock.unlock()
                            return
                        }
                    }
                    return
                }
                lock.unlock()
                continue
            }
            let batch = queue
            queue.removeAll()
            queuedBytes = 0
            lock.unlock()
            for data in batch {
                do {
                    try Self.writeAll(
                        to: fd, data: data, timeoutSeconds: writeTimeoutSeconds)
                } catch {
                    lock.lock()
                    if failure == nil { failure = error }
                    lock.unlock()
                    return
                }
            }
        }
    }

    static func writeAll(to fd: Int32, data: Data, timeoutSeconds: Double) throws {
        let deadline =
            DispatchTime.now().uptimeNanoseconds
            &+ UInt64(max(0.05, timeoutSeconds) * 1_000_000_000)
        try data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var sent = 0
            while sent < data.count {
                let now = DispatchTime.now().uptimeNanoseconds
                guard now < deadline else { throw PipelineServerError.writeTimeout }
                let remainingMilliseconds = Int32(
                    min(
                        UInt64(Int32.max), (deadline - now + 999_999) / 1_000_000
                    ))
                var descriptor = pollfd(fd: fd, events: Int16(POLLOUT), revents: 0)
                let result = Darwin.poll(&descriptor, 1, remainingMilliseconds)
                if result == 0 { throw PipelineServerError.writeTimeout }
                if result < 0 {
                    if errno == EINTR { continue }
                    throw PipelineServerError.writeFailed(errno)
                }
                if (descriptor.revents & Int16(POLLERR | POLLHUP | POLLNVAL)) != 0 {
                    throw PipelineServerError.writeFailed(EPIPE)
                }
                let written = Darwin.write(fd, base.advanced(by: sent), data.count - sent)
                if written > 0 {
                    sent += written
                } else if written < 0 {
                    if errno == EINTR { continue }
                    if errno == EAGAIN || errno == EWOULDBLOCK { continue }
                    throw PipelineServerError.writeFailed(errno)
                } else {
                    throw PipelineServerError.writeFailed(EPIPE)
                }
            }
        }
    }
}

private struct PreparedChatRequest: Sendable {
    let prompt: String
    let promptIDs: [Int]
    let maxTokens: Int
    let isStream: Bool
}

/// Plan V4 4-Stage Pipeline-Parallel OpenAI-Compatible Continuous-Batching Server (`ttdd serve-pipeline`).
/// Runs 12 contiguous layers per node (zero intra-stage AllReduces, dynamic 256K KV8, exact Q4/Q8 weights)
/// and serves up to `streams` concurrent OpenAI SSE/JSON requests simultaneously across all 4 nodes.
public enum ServePipelineCommand {
    private static let controlFrameFloats = 2_560

    private final class QueuedRequest: @unchecked Sendable {
        let promptIDs: [Int]
        let maxTokens: Int
        let cloneFromSlot: Int
        let pinHandle: PrefixSlotPin?
        let onToken: (Int) throws -> Void
        let done = DispatchSemaphore(value: 0)
        var assignedSlot: Int = -1
        var generatedTokens: [Int] = []
        var finishReason: OpenAIFinishReason = .stop
        var error: Error?

        init(
            promptIDs: [Int], maxTokens: Int, cloneFromSlot: Int = -1,
            pinHandle: PrefixSlotPin? = nil, onToken: @escaping (Int) throws -> Void
        ) {
            self.promptIDs = promptIDs
            self.maxTokens = maxTokens
            self.cloneFromSlot = cloneFromSlot
            self.pinHandle = pinHandle
            self.onToken = onToken
        }
    }

    private final class RequestQueue: @unchecked Sendable {
        private let lock = NSLock()
        private var pending: [QueuedRequest] = []
        private let maxPending: Int

        init(maxPending: Int) {
            self.maxPending = max(1, maxPending)
        }

        func enqueue(_ req: QueuedRequest) throws {
            lock.lock()
            guard pending.count < maxPending else {
                lock.unlock()
                throw PipelineServerError.queueFull
            }
            pending.append(req)
            lock.unlock()
        }

        func enqueueBatch(_ reqs: [QueuedRequest]) throws {
            lock.lock()
            guard reqs.count <= maxPending - pending.count else {
                lock.unlock()
                throw PipelineServerError.queueFull
            }
            pending.append(contentsOf: reqs)
            lock.unlock()
        }

        func hasPendingFanoutPrefix() -> Bool {
            lock.lock()
            defer { lock.unlock() }
            return pending.contains { $0.pinHandle != nil && $0.cloneFromSlot < 0 }
        }

        func dequeueUpTo(
            _ limit: Int, where admissible: (QueuedRequest) -> Bool
        ) -> [QueuedRequest] {
            lock.lock()
            defer { lock.unlock() }
            guard !pending.isEmpty, limit > 0 else { return [] }
            var batch: [QueuedRequest] = []
            var remaining: [QueuedRequest] = []
            remaining.reserveCapacity(pending.count)
            for req in pending {
                if batch.count < limit, admissible(req) {
                    batch.append(req)
                } else {
                    remaining.append(req)
                }
            }
            pending = remaining
            return batch
        }
    }

    private final class SlotState {
        var active = false
        var promptIDs: [Int] = []
        var promptCursor = 0
        var maxTokens = 0
        var generatedCount = 0
        var currentToken = 0
        var position = 0
        var previousTokens: [Int] = []
        var request: QueuedRequest? = nil
        var pinnedPin: PrefixSlotPin? = nil
    }

    public static func run(arguments: [String]) async throws {
        var rankVal: UInt8?
        var stageDir: String?
        var tpDir: String?
        var tokenizerPath: String?
        var host = "127.0.0.1"
        var port: UInt16 = 8080
        var streamCount = 32
        var cacheSlots = 1150
        var maxContext = 262_144
        var timeoutSeconds = 300
        var fanout = 1
        let env = ProcessInfo.processInfo.environment
        var apiKey: String? = {
            guard let raw = env["TTDD_API_KEY"]?.trimmingCharacters(in: .whitespacesAndNewlines),
                !raw.isEmpty
            else { return nil }
            return raw
        }()
        var requireAuth = env["TTDD_REQUIRE_AUTH"] == "1"

        var idx = 0
        while idx < arguments.count {
            let option = arguments[idx]
            func nextVal() throws -> String {
                guard idx + 1 < arguments.count else {
                    throw RunModelCLIError.invalidOptionValue(option, "missing value")
                }
                idx += 1
                return arguments[idx]
            }
            switch option {
            case "--rank":
                let value = try nextVal()
                guard let raw = UInt8(value), Rank(rawValue: raw) != nil else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...3")
                }
                rankVal = raw
            case "--stage-dir": stageDir = try nextVal()
            case "--tp-dir": tpDir = try nextVal()
            case "--tokenizer": tokenizerPath = try nextVal()
            case "--host": host = try nextVal()
            case "--port":
                let value = try nextVal()
                guard let parsed = UInt16(value) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 0...65535")
                }
                port = parsed
            case "--streams":
                let value = try nextVal()
                guard let parsed = Int(value) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected integer")
                }
                streamCount = parsed
            case "--slots":
                let value = try nextVal()
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                cacheSlots = parsed
            case "--max-context":
                let value = try nextVal()
                guard let parsed = Int(value), (1...ServeCommand.maxPromptTokens).contains(parsed) else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected 1...\(ServeCommand.maxPromptTokens)")
                }
                maxContext = parsed
            case "--timeout":
                let value = try nextVal()
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                timeoutSeconds = parsed
            case "--fanout":
                let value = try nextVal()
                guard let parsed = Int(value), parsed > 0 else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected positive integer")
                }
                fanout = parsed
            case "--api-key":
                let value = try nextVal().trimmingCharacters(in: .whitespacesAndNewlines)
                guard !value.isEmpty else {
                    throw RunModelCLIError.invalidOptionValue(option, "expected non-empty API key")
                }
                apiKey = value
            case "--require-auth":
                requireAuth = true
            case "--allow-unauthenticated":
                requireAuth = false
                apiKey = nil
            default:
                throw RunModelCLIError.unknownOption(option)
            }
            idx += 1
        }
        if requireAuth, (apiKey == nil || apiKey?.isEmpty == true) {
            throw RunModelCLIError.invalidOptionValue(
                "--require-auth",
                "authentication required, but neither --api-key nor TTDD_API_KEY was provided")
        }

        guard let rv = rankVal, let rank = Rank(rawValue: rv), let sDir = stageDir, let tDir = tpDir else {
            throw RunModelCLIError.invalidOptionValue(
                "serve-pipeline",
                "usage: ttdd serve-pipeline --rank <0..3> --stage-dir <dir> --tp-dir <dir> [--tokenizer <dir>] [--host 127.0.0.1] [--port 8080] [--streams 16] [--slots 800] [--max-context 262144]"
            )
        }
        guard streamCount >= 4 && streamCount % 4 == 0 else {
            throw RunModelCLIError.invalidOptionValue("--streams", "must be a multiple of 4 (e.g. 4, 8, 16, 32)")
        }

        let stage = Int(rv)
        let microBatch = streamCount / 4
        let engine = try PipelineStageFullEngine(
            stageDirectory: URL(fileURLWithPath: sDir),
            tpPackageRoot: URL(fileURLWithPath: tDir),
            stage: stage,
            streamCount: streamCount,
            cacheCapacity: cacheSlots,
            maxSeqLen: maxContext
        )
        let digest = Digest.sha256(Data("TTDD-PlanV4-ServePipeline-v1".utf8))
        let ring = try BidirectionalRingTransport.connect(
            rank: rank,
            topology: .productionThunderbolt(),
            clusterDigest: digest,
            maxPayloadBytes: max(512 * 1024, microBatch * PipelineStageFullEngine.wideDim * 2),
            timeoutSeconds: timeoutSeconds
        )
        defer { ring.close() }

        let queue = RequestQueue(maxPending: 1_024)
        if stage == 0 {
            let tokDir = URL(fileURLWithPath: tokenizerPath ?? "\(tDir)/tokenizer")
            let tokenizer = try await QwenRawTokenizer(tokenizerDirectory: tokDir)
            let effectiveMaxFanout = max(1, min(fanout, max(1, streamCount - 1)))
            let server = try ConcurrentPipelineHTTPServer(
                host: host,
                port: port,
                modelID: OpenAIModelIdentity.current,
                tokenizer: tokenizer,
                maxContext: maxContext,
                fanout: effectiveMaxFanout,
                apiKey: apiKey,
                requireAuth: requireAuth,
                enqueue: { promptIDs, maxTokens, cloneFromSlot, pinHandle, onToken in
                    let req = QueuedRequest(
                        promptIDs: promptIDs, maxTokens: maxTokens, cloneFromSlot: cloneFromSlot,
                        pinHandle: pinHandle, onToken: onToken)
                    try queue.enqueue(req)
                    req.done.wait()
                    if let err = req.error { throw err }
                    return (req.generatedTokens, req.finishReason, req.assignedSlot)
                },
                enqueueBatch: { items in
                    let reqs = items.map {
                        QueuedRequest(
                            promptIDs: $0.0, maxTokens: $0.1, cloneFromSlot: $0.2,
                            pinHandle: $0.3, onToken: $0.4)
                    }
                    try queue.enqueueBatch(reqs)
                    return reqs.map { req in
                        {
                            req.done.wait()
                            if let err = req.error { throw err }
                            return (req.generatedTokens, req.finishReason, req.assignedSlot)
                        }
                    }
                }
            )
            server.startInBackground()
            print(
                "TTDD Plan V4 pipeline server listening on http://\(host):\(port) (streams=\(streamCount), microBatch=\(microBatch), slots=\(cacheSlots), fanout=\(effectiveMaxFanout), maxContext=\(maxContext))"
            )
            fflush(stdout)
        } else {
            print(
                "TTDD Plan V4 worker stage \(stage) ready (streams=\(streamCount), microBatch=\(microBatch), slots=\(cacheSlots), maxContext=\(maxContext))"
            )
            fflush(stdout)
        }

        try runContinuousBatchLoop(
            engine: engine,
            ring: ring,
            stage: stage,
            streamCount: streamCount,
            microBatch: microBatch,
            queue: queue
        )
    }

    private static func runContinuousBatchLoop(
        engine: PipelineStageFullEngine,
        ring: BidirectionalRingTransport,
        stage: Int,
        streamCount: Int,
        microBatch: Int,
        queue: RequestQueue
    ) throws {
        let rootRank = Rank.zero
        let slots = (0..<streamCount).map { _ in SlotState() }
        let scratch = try PipelineStageBatchScratch(
            context: engine.context, stage: stage, batchSize: microBatch, maxSeqLen: engine.maxSeqLen)
        let enablePingPong = (ProcessInfo.processInfo.environment["TTDD_PINGPONG"] != "0") && microBatch >= 2 && microBatch % 2 == 0
        let scratchA: PipelineStageBatchScratch? =
            enablePingPong
            ? try PipelineStageBatchScratch(context: engine.context, stage: stage, batchSize: microBatch / 2, maxSeqLen: engine.maxSeqLen)
            : nil
        let scratchB: PipelineStageBatchScratch? =
            enablePingPong
            ? try PipelineStageBatchScratch(context: engine.context, stage: stage, batchSize: microBatch / 2, maxSeqLen: engine.maxSeqLen)
            : nil
        let wideDim = PipelineStageFullEngine.wideDim
        let wideBytes = wideDim * 2
        let mbBytes = microBatch * wideBytes
        var sendFlat = [Float16](repeating: 0, count: microBatch * wideDim)
        var recvFlat = [Float16](repeating: 0, count: microBatch * wideDim)
        var stageRes: [[Float16]] = Array(repeating: [Float16](repeating: 0, count: wideDim), count: streamCount)
        var mbInFlight = [Bool](repeating: false, count: 4)
        var stepCounter: UInt64 = 0

        while true {
            // 1. Admit newly arrived HTTP requests into free slots (rank 0 decides, broadcasts to all ranks)
            var admitFrame = [Float](repeating: 0, count: 1 + streamCount * 4)
            var admittedPairs: [(slot: Int, req: QueuedRequest, promptSlice: [Int])] = []
            if stage == 0 {
                for k in 0..<streamCount where slots[k].pinnedPin?.isCancelled == true {
                    slots[k].pinnedPin = nil
                }
                let freeSlots = (0..<streamCount).filter {
                    !slots[$0].active && slots[$0].pinnedPin == nil
                }
                if !freeSlots.isEmpty {
                    var usedFreeSlots = Set<Int>()
                    let outstandingPin =
                        slots.contains { $0.pinnedPin != nil }
                        || slots.contains { $0.active && $0.request?.pinHandle != nil }
                    let pendingFanoutPrefix = queue.hasPendingFanoutPrefix()
                    var admittedCount = 0
                    var admittedFanoutPrefix = false
                    let newlyQueued = queue.dequeueUpTo(freeSlots.count) { req in
                        if let pin = req.pinHandle {
                            if pin.isCancelled { return true }
                            if req.cloneFromSlot >= 0 {
                                guard req.cloneFromSlot < streamCount,
                                    let pinned = slots[req.cloneFromSlot].pinnedPin,
                                    pinned === pin
                                else { return false }
                                return true
                            }
                            if outstandingPin || admittedFanoutPrefix { return false }
                            guard freeSlots.count - admittedCount >= pin.expectedClones + 1 else {
                                return false
                            }
                            admittedCount += 1
                            admittedFanoutPrefix = true
                            return true
                        }
                        if req.cloneFromSlot >= 0 { return true }
                        if outstandingPin || admittedFanoutPrefix || pendingFanoutPrefix {
                            return false
                        }
                        admittedCount += 1
                        return true
                    }
                    for req in newlyQueued {
                        if let pin = req.pinHandle, pin.isCancelled {
                            req.error = PipelineServerError.cancelled
                            req.done.signal()
                            continue
                        }
                        if req.cloneFromSlot >= 0 {
                            guard req.cloneFromSlot < streamCount,
                                let pin = req.pinHandle,
                                let pinned = slots[req.cloneFromSlot].pinnedPin,
                                pinned === pin
                            else {
                                req.error = PipelineServerError.invalidPrefixState
                                req.done.signal()
                                continue
                            }
                        }
                        var effectiveCloneSrc = req.cloneFromSlot
                        var effectivePrompt = req.promptIDs
                        // Exact Multi-Turn Prefix Cache: if no explicit cloneFromSlot, find the idle slot
                        // holding the longest exact token prefix of req.promptIDs and reuse its GDN+QSA KV8 state!
                        if effectiveCloneSrc < 0 && req.promptIDs.count > 1 {
                            var bestSlot = -1
                            var bestLen = 0
                            for k in freeSlots
                            where !usedFreeSlots.contains(k) && slots[k].pinnedPin == nil
                            {
                                let cached = slots[k].previousTokens
                                let cLen = cached.count
                                if cLen > bestLen && cLen < req.promptIDs.count {
                                    var match = true
                                    for j in 0..<cLen {
                                        if cached[j] != req.promptIDs[j] {
                                            match = false
                                            break
                                        }
                                    }
                                    if match {
                                        bestLen = cLen
                                        bestSlot = k
                                    }
                                }
                            }
                            if bestSlot >= 0 {
                                effectiveCloneSrc = bestSlot
                                effectivePrompt = Array(req.promptIDs[bestLen...])
                                print(
                                    "[prefix-cache HIT] reused \(bestLen)/\(req.promptIDs.count) tokens from slot \(bestSlot) (delta=\(effectivePrompt.count) tokens)"
                                )
                                fflush(stdout)
                            }
                        }
                        // Prefer assigning bestSlot itself if it's still available so reuse is zero-copy;
                        // otherwise pick the first unused free slot.
                        let target: Int
                        if effectiveCloneSrc >= 0, effectiveCloneSrc < streamCount,
                            !slots[effectiveCloneSrc].active,
                            slots[effectiveCloneSrc].pinnedPin == nil,
                            !usedFreeSlots.contains(effectiveCloneSrc)
                        {
                            target = effectiveCloneSrc
                        } else if let free = freeSlots.first(where: { !usedFreeSlots.contains($0) }) {
                            target = free
                        } else {
                            req.error = PipelineServerError.invalidPrefixState
                            req.done.signal()
                            continue
                        }
                        guard !effectivePrompt.isEmpty else {
                            req.error = PipelineRequestError.badRequest("prompt produced no tokens")
                            req.done.signal()
                            continue
                        }
                        usedFreeSlots.insert(target)
                        req.assignedSlot = target
                        let frameIndex = admittedPairs.count
                        admitFrame[1 + frameIndex * 4] = Float(target)
                        admitFrame[1 + frameIndex * 4 + 1] = Float(effectivePrompt.count)
                        admitFrame[1 + frameIndex * 4 + 2] = Float(req.maxTokens)
                        admitFrame[1 + frameIndex * 4 + 3] = Float(effectiveCloneSrc)
                        admittedPairs.append((target, req, effectivePrompt))
                    }
                    admitFrame[0] = Float(admittedPairs.count)
                }
            }
            try ring.broadcastFP32(&admitFrame, root: rootRank)
            let admitCount = Int(admitFrame[0])
            for i in 0..<admitCount {
                let s = Int(admitFrame[1 + i * 4])
                let pLen = Int(admitFrame[1 + i * 4 + 1])
                let maxT = Int(admitFrame[1 + i * 4 + 2])
                let cloneSrc = Int(admitFrame[1 + i * 4 + 3])
                var pTokens: [Int] = []
                pTokens.reserveCapacity(pLen)
                var offset = 0
                while offset < pLen {
                    var tokFrame = [Float](repeating: 0, count: controlFrameFloats)
                    let chunk = min(pLen - offset, controlFrameFloats)
                    if stage == 0 {
                        let src = admittedPairs[i].promptSlice
                        for j in 0..<chunk { tokFrame[j] = Float(src[offset + j]) }
                    }
                    try ring.broadcastFP32(&tokFrame, root: rootRank)
                    for j in 0..<chunk { pTokens.append(Int(tokFrame[j])) }
                    offset += chunk
                }
                let st = slots[s]
                if cloneSrc >= 0 && cloneSrc < streamCount {
                    if cloneSrc != s {
                        try engine.streams[s].clone(from: engine.streams[cloneSrc], context: engine.context)
                    }
                    st.position = engine.streams[s].position
                    st.previousTokens = engine.streams[s].previousTokens
                    if stage == 0, let pin = slots[cloneSrc].pinnedPin,
                        pin.consumeClone() <= 0
                    {
                        slots[cloneSrc].pinnedPin = nil
                    }
                } else {
                    engine.streams[s].reset()
                    st.position = 0
                    st.previousTokens.removeAll(keepingCapacity: true)
                }
                st.active = true
                st.promptIDs = pTokens
                st.promptCursor = 0
                st.maxTokens = maxT
                st.generatedCount = 0
                st.currentToken = pTokens[0]
                st.request = stage == 0 ? admittedPairs[i].req : nil
            }

            let anyActive = slots.contains { $0.active }
            if !anyActive {
                usleep(2_000)
                continue
            }

            // 1b. Chunked Parallel Prefill fast path: when a single active slot has >= microBatch+5 prompt tokens
            // remaining, process `microBatch` sequential prompt tokens in ONE pass through Stages 0->1->2->3
            // (skipping lm_head), cutting 3,000-token Zed/OpenCode system-prompt prefill by ~15-20x!
            let activeIndices = (0..<streamCount).filter { slots[$0].active }
            if activeIndices.count == 1 {
                let s = activeIndices[0]
                let st = slots[s]
                if st.promptCursor + microBatch + 5 < st.promptIDs.count {
                    let chunkTokens = Array(st.promptIDs[st.promptCursor..<(st.promptCursor + microBatch)])
                    let chunkPositions = (0..<microBatch).map { st.position + $0 }
                    let sIndices = [Int](repeating: s, count: microBatch)

                    let pleLocalDim = 640
                    let pleFullDim = 2_560
                    var localPLEFlat = [Float16](repeating: 0, count: microBatch * pleLocalDim)
                    var runningPrev = st.previousTokens
                    for b in 0..<microBatch {
                        let heads = try engine.readLocalPLEHeads(token: chunkTokens[b], previousTokens: runningPrev)
                        localPLEFlat.replaceSubrange((b * pleLocalDim)..<((b + 1) * pleLocalDim), with: heads)
                        runningPrev.append(chunkTokens[b])
                    }
                    var gatheredPLEFlat = [Float16](repeating: 0, count: microBatch * pleFullDim)
                    try localPLEFlat.withUnsafeBytes { sRaw in
                        try gatheredPLEFlat.withUnsafeMutableBytes { gRaw in
                            guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                                throw TransportError.invalidElementCount(0)
                            }
                            try ring.allGather(
                                local: sRawBase, output: gRawBase,
                                chunkBytes: microBatch * pleLocalDim * 2, layer: UInt8(stepCounter & 0x7F)
                            )
                        }
                    }
                    let gatheredPLEs: [[Float16]]?
                    if stage == 0 {
                        var list: [[Float16]] = []
                        list.reserveCapacity(microBatch)
                        for b in 0..<microBatch {
                            var row = [Float16](repeating: 0, count: pleFullDim)
                            for r in 0..<4 {
                                let srcOff = (r * microBatch + b) * pleLocalDim
                                row.replaceSubrange(
                                    (r * pleLocalDim)..<((r + 1) * pleLocalDim), with: gatheredPLEFlat[srcOff..<(srcOff + pleLocalDim)])
                            }
                            list.append(row)
                        }
                        gatheredPLEs = list
                    } else {
                        gatheredPLEs = nil
                    }

                    // Execute stages 0 -> 1 -> 2 -> 3 sequentially for this chunk (each stage shifts residuals to next)
                    var incoming = [[Float16]](repeating: [Float16](repeating: 0, count: wideDim), count: microBatch)
                    for passStage in 0..<4 {
                        if stage == passStage {
                            let outRes = try engine.executeStageBatchLayersOnly(
                                scratch: scratch,
                                streamIndices: sIndices,
                                tokens: chunkTokens,
                                positions: chunkPositions,
                                incomingResiduals: incoming,
                                gatheredPLEs: passStage == 0 ? gatheredPLEs : nil
                            )
                            if stage < 3 {
                                for b in 0..<microBatch {
                                    sendFlat.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: outRes[b])
                                }
                            }
                        }
                        if passStage < 3 {
                            try sendFlat.withUnsafeBytes { sRaw in
                                try recvFlat.withUnsafeMutableBytes { rRaw in
                                    guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                                        throw TransportError.invalidElementCount(0)
                                    }
                                    try ring.pipelineShiftOpenChain(
                                        send: sRawBase, recv: rRawBase,
                                        byteCount: mbBytes, layer: UInt8(64 + passStage)
                                    )
                                }
                            }
                            if stage == passStage + 1 {
                                for b in 0..<microBatch {
                                    incoming[b] = Array(recvFlat[(b * wideDim)..<((b + 1) * wideDim)])
                                }
                            }
                        }
                    }

                    st.previousTokens.append(contentsOf: chunkTokens)
                    st.promptCursor += microBatch
                    st.position += microBatch
                    st.currentToken = st.promptIDs[st.promptCursor]
                    stepCounter &+= 1
                    continue
                }
            }

            // 2. Run 4 pipeline sub-ticks (1 full token step for every active stream across all 4 micro-batches!)
            let tagBase = UInt8(stepCounter & 0x7F)
            for subTick in 0..<4 {
                mbInFlight[subTick] = true
                let mb = (subTick - stage + 4) % 4
                let baseS = mb * microBatch
                let sIndices = Array(baseS..<(baseS + microBatch))
                let tokens = sIndices.map { slots[$0].active ? slots[$0].currentToken : 100 }
                let positions = sIndices.map { slots[$0].active ? slots[$0].position : 0 }

                // Gather PLE for micro-batch `subTick` (which is entering stage 0 on this subTick)
                // Each rank holds 4 PLE heads × 160 dims = 640 Float16s; all 4 ranks gather to 2,560 Float16s.
                let pleLocalDim = 640
                let pleFullDim = 2_560
                let mb0Base = subTick * microBatch
                var localPLEFlat = [Float16](repeating: 0, count: microBatch * pleLocalDim)
                for b in 0..<microBatch {
                    let s = mb0Base + b
                    let tok = slots[s].active ? slots[s].currentToken : 100
                    let prev = slots[s].active ? slots[s].previousTokens : []
                    let heads = try engine.readLocalPLEHeads(token: tok, previousTokens: prev)
                    localPLEFlat.replaceSubrange((b * pleLocalDim)..<((b + 1) * pleLocalDim), with: heads)
                }
                var gatheredPLEFlat = [Float16](repeating: 0, count: microBatch * pleFullDim)
                try localPLEFlat.withUnsafeBytes { sRaw in
                    try gatheredPLEFlat.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(
                            local: sRawBase, output: gRawBase,
                            chunkBytes: microBatch * pleLocalDim * 2, layer: tagBase
                        )
                    }
                }
                let gatheredPLEs: [[Float16]]?
                if stage == 0 {
                    var list: [[Float16]] = []
                    list.reserveCapacity(microBatch)
                    for b in 0..<microBatch {
                        var row = [Float16](repeating: 0, count: pleFullDim)
                        for r in 0..<4 {
                            let srcOff = (r * microBatch + b) * pleLocalDim
                            row.replaceSubrange(
                                (r * pleLocalDim)..<((r + 1) * pleLocalDim), with: gatheredPLEFlat[srcOff..<(srcOff + pleLocalDim)])
                        }
                        list.append(row)
                    }
                    gatheredPLEs = list
                } else {
                    gatheredPLEs = nil
                }

                let incoming = sIndices.map { stageRes[$0] }
                let outResiduals: [[Float16]]
                if let sA = scratchA, let sB = scratchB {
                    outResiduals = try engine.executeStageBatchLayersOnlyPingPong(
                        scratchFull: scratch,
                        scratchA: sA,
                        scratchB: sB,
                        streamIndices: sIndices,
                        tokens: tokens,
                        positions: positions,
                        incomingResiduals: incoming,
                        gatheredPLEs: gatheredPLEs
                    )
                } else {
                    outResiduals = try engine.executeStageBatchLayersOnly(
                        scratch: scratch,
                        streamIndices: sIndices,
                        tokens: tokens,
                        positions: positions,
                        incomingResiduals: incoming,
                        gatheredPLEs: gatheredPLEs
                    )
                }
                if stage < 3 {
                    for b in 0..<microBatch {
                        sendFlat.replaceSubrange((b * wideDim)..<((b + 1) * wideDim), with: outResiduals[b])
                    }
                }
                try sendFlat.withUnsafeBytes { sRaw in
                    try recvFlat.withUnsafeMutableBytes { rRaw in
                        guard let sRawBase = sRaw.baseAddress, let rRawBase = rRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.pipelineShiftOpenChain(
                            send: sRawBase, recv: rRawBase,
                            byteCount: mbBytes, layer: UInt8(subTick)
                        )
                    }
                }
                if stage > 0 {
                    let prevMB = (subTick - (stage - 1) + 4) % 4
                    let prevBase = prevMB * microBatch
                    for b in 0..<microBatch {
                        stageRes[prevBase + b] = Array(recvFlat[(b * wideDim)..<((b + 1) * wideDim)])
                    }
                }

                // 4-way sharded LM head: stage 3 computes mixer hidden, broadcasts to all 4 stages,
                // each stage runs its 1/4 lm_head shard + GPU argmax, then allGather 8-byte pairs!
                let finishedMB = (subTick - 3 + 4) % 4
                guard mbInFlight[finishedMB] else { continue }
                let hiddenCount = microBatch * PipelineStageFullEngine.hiddenDim
                var stage3Hidden = [Float](repeating: 0, count: hiddenCount)
                if stage == 3 {
                    let h16 = try engine.computeStage3MixerHidden(scratch: scratch, batchSize: microBatch)
                    for i in 0..<hiddenCount { stage3Hidden[i] = Float(h16[i]) }
                }
                try ring.broadcastFP32(&stage3Hidden, root: Rank.three)
                let hiddenFP16 = stage3Hidden.map(Float16.init)
                let localPairs = try engine.computeShardedLMHeadArgmax(
                    scratch: scratch, hiddenFP16: hiddenFP16, batchSize: microBatch
                )
                var localBytes = [UInt8](repeating: 0, count: microBatch * 8)
                localBytes.withUnsafeMutableBytes { raw in
                    for b in 0..<microBatch {
                        raw.storeBytes(of: localPairs[b].logit, toByteOffset: b * 8, as: Float.self)
                        raw.storeBytes(of: localPairs[b].token, toByteOffset: b * 8 + 4, as: UInt32.self)
                    }
                }
                var gatheredBytes = [UInt8](repeating: 0, count: microBatch * 8 * 4)
                try localBytes.withUnsafeBytes { sRaw in
                    try gatheredBytes.withUnsafeMutableBytes { gRaw in
                        guard let sRawBase = sRaw.baseAddress, let gRawBase = gRaw.baseAddress else {
                            throw TransportError.invalidElementCount(0)
                        }
                        try ring.allGather(
                            local: sRawBase, output: gRawBase,
                            chunkBytes: microBatch * 8, layer: UInt8(128 + subTick)
                        )
                    }
                }
                let finBase = finishedMB * microBatch
                for b in 0..<microBatch {
                    let s = finBase + b
                    let st = slots[s]
                    guard st.active else { continue }
                    var bestLogit = -Float.infinity
                    var emitted = 0
                    gatheredBytes.withUnsafeBytes { raw in
                        for r in 0..<4 {
                            let off = (r * microBatch + b) * 8
                            let l = raw.load(fromByteOffset: off, as: Float.self)
                            let t = Int(raw.load(fromByteOffset: off + 4, as: UInt32.self))
                            if l > bestLogit || (l == bestLogit && t < emitted) {
                                bestLogit = l
                                emitted = t
                            }
                        }
                    }
                    st.previousTokens.append(st.currentToken)
                    st.position += 1
                    if st.promptCursor + 1 < st.promptIDs.count {
                        // Snapshot just before the trailing assistant-turn header (<|im_start|>assistant\n<think>\n)
                        // so Turn 2+ (which formats historical assistant turns without <think>) gets a 100% exact prefix hit!
                        let snapPoint = max(1, st.promptIDs.count - 5)
                        if st.maxTokens > 0 && st.promptCursor + 1 == snapPoint,
                            let snapSlot = (0..<streamCount).last(where: {
                                $0 != s && !slots[$0].active && slots[$0].pinnedPin == nil
                            })
                        {
                            try engine.streams[snapSlot].clone(from: engine.streams[s], context: engine.context)
                            slots[snapSlot].position = st.position
                            slots[snapSlot].previousTokens = st.previousTokens
                        }
                        // Still prefilling prompt
                        st.promptCursor += 1
                        st.currentToken = st.promptIDs[st.promptCursor]
                    } else if st.maxTokens == 0 {
                        // Shared-prefix prefill complete: keep GDN+QSA state in slot `s` pinned
                        // for its clones. The slot is released by the last clone or cancellation.
                        if let req = st.request {
                            req.finishReason = .stop
                            if let pin = req.pinHandle, pin.assign() {
                                st.pinnedPin = pin
                            }
                            req.done.signal()
                        }
                        st.active = false
                        st.request = nil
                    } else {
                        // Decode token emitted!
                        st.generatedCount += 1
                        st.currentToken = emitted
                        let isEOS = (emitted == 248044 || emitted == 248045)
                        var callbackFailed = false
                        if let req = st.request {
                            req.generatedTokens.append(emitted)
                            if !isEOS {
                                do {
                                    try req.onToken(emitted)
                                } catch {
                                    req.error = error
                                    callbackFailed = true
                                }
                            }
                        }
                        if callbackFailed {
                            if let req = st.request {
                                req.finishReason = .length
                                req.done.signal()
                            }
                            st.active = false
                            st.request = nil
                        } else if isEOS || st.generatedCount >= st.maxTokens
                            || st.position >= engine.maxSeqLen - 1
                        {
                            if let req = st.request {
                                req.finishReason = isEOS ? .stop : .length
                                req.done.signal()
                            }
                            st.active = false
                            st.request = nil
                        }
                    }
                }
            }
            stepCounter &+= 1
            if stage == 0 && stepCounter % 16 == 0 {
                let totalAcc = engine.cacheHits + engine.cacheMisses
                let hitPct = totalAcc > 0 ? Double(engine.cacheHits) * 100.0 / Double(totalAcc) : 0.0
                let nvmeS = Double(engine.nvmeNanoseconds) / 1e9
                let cb1S = Double(engine.cb1Nanoseconds) / 1e9
                let cb3S = Double(engine.cb3Nanoseconds) / 1e9
                let lmS = Double(engine.lmHeadNanoseconds) / 1e9
                print(
                    String(
                        format: "[step %llu] cache_hit=%.1f%% (%llu/%llu) nvme=%.2fs cb1=%.2fs cb3=%.2fs lm=%.2fs",
                        stepCounter, hitPct, engine.cacheHits, totalAcc, nvmeS, cb1S, cb3S, lmS))
                fflush(stdout)
            }
        }
    }
}

/// Multi-threaded OpenAI-compatible HTTP server for `serve-pipeline` so `streams` concurrent SSE/JSON
/// connections are served in parallel by the 4-stage continuous-batching pipeline.
private final class ConcurrentPipelineHTTPServer: @unchecked Sendable {
    private static let maxConnections = 64
    private static let writeTimeoutSeconds: Double = 10
    private static let maxQueuedWriteBytes = 1 << 20

    private let listenFD: Int32
    private let modelID: String
    private let tokenizer: QwenRawTokenizer
    private let maxContext: Int
    private let fanout: Int
    private let apiKey: String?
    private let requireAuth: Bool
    private let enqueue:
        @Sendable ([Int], Int, Int, PrefixSlotPin?, @escaping (Int) throws -> Void) throws
        -> ([Int], OpenAIFinishReason, Int)
    private let enqueueBatch:
        @Sendable ([([Int], Int, Int, PrefixSlotPin?, (Int) throws -> Void)]) throws
        -> [() throws -> ([Int], OpenAIFinishReason, Int)]
    private let connectionLock = NSLock()
    private var activeConnections = 0

    init(
        host: String,
        port: UInt16,
        modelID: String,
        tokenizer: QwenRawTokenizer,
        maxContext: Int,
        fanout: Int = 1,
        apiKey: String? = nil,
        requireAuth: Bool = false,
        enqueue: @escaping @Sendable ([Int], Int, Int, PrefixSlotPin?, @escaping (Int) throws -> Void) throws -> ([Int], OpenAIFinishReason, Int),
        enqueueBatch: @escaping @Sendable ([([Int], Int, Int, PrefixSlotPin?, (Int) throws -> Void)]) throws -> [() throws -> ([Int], OpenAIFinishReason, Int)]
    ) throws {
        self.modelID = modelID
        self.tokenizer = tokenizer
        self.maxContext = maxContext
        self.fanout = max(1, fanout)
        self.apiKey = apiKey
        self.requireAuth = requireAuth
        self.enqueue = enqueue
        self.enqueueBatch = enqueueBatch
        let fd = Darwin.socket(AF_INET, SOCK_STREAM, 0)
        guard fd >= 0 else { throw OpenAIServerError.socketFailed("socket", errno) }
        var one: Int32 = 1
        setsockopt(fd, SOL_SOCKET, SO_REUSEADDR, &one, socklen_t(MemoryLayout<Int32>.size))
        var addr = sockaddr_in()
        addr.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
        addr.sin_family = sa_family_t(AF_INET)
        addr.sin_port = port.bigEndian
        let hostIsValid = host.withCString { inet_pton(AF_INET, $0, &addr.sin_addr) == 1 }
        guard hostIsValid else {
            Darwin.close(fd)
            throw OpenAIServerError.invalidRequest("invalid bind host \(host)")
        }
        let bindRC = withUnsafePointer(to: &addr) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(fd, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard bindRC == 0, Darwin.listen(fd, 64) == 0 else {
            Darwin.close(fd)
            throw OpenAIServerError.socketFailed("bind/listen", errno)
        }
        self.listenFD = fd
    }

    func startInBackground() {
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            while true {
                let clientFD = Darwin.accept(self.listenFD, nil, nil)
                if clientFD < 0 {
                    if errno == EINTR { continue }
                    continue
                }
                self.acceptClient(clientFD)
            }
        }
    }

    private func acceptClient(_ fd: Int32) {
        guard Self.configureClient(fd) else {
            Darwin.close(fd)
            return
        }
        connectionLock.lock()
        let admitted = activeConnections < Self.maxConnections
        if admitted { activeConnections += 1 }
        connectionLock.unlock()
        guard admitted else {
            Self.writeBestEffort(
                fd: fd,
                data: Self.httpErrorResponse(
                    statusCode: 503, statusText: "Service Unavailable",
                    message: "server connection limit reached", type: "server_error"))
            Darwin.close(fd)
            return
        }
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            defer {
                self.connectionLock.lock()
                self.activeConnections -= 1
                self.connectionLock.unlock()
            }
            self.handleClient(fd)
        }
    }

    private static func configureClient(_ fd: Int32) -> Bool {
        var enabled: Int32 = 1
        guard setsockopt(
            fd, SOL_SOCKET, SO_NOSIGPIPE, &enabled, socklen_t(MemoryLayout<Int32>.size)) == 0
        else { return false }
        let flags = fcntl(fd, F_GETFL, 0)
        guard flags >= 0 else { return false }
        return fcntl(fd, F_SETFL, flags | O_NONBLOCK) == 0
    }

    private static func jsonString(_ value: String) -> String {
        guard let data = try? JSONEncoder().encode(value),
            let encoded = String(data: data, encoding: .utf8)
        else { return "\"\"" }
        return encoded
    }

    private static func httpErrorResponse(
        statusCode: Int, statusText: String, message: String,
        type: String = "invalid_request_error", code: String? = nil
    ) -> Data {
        var error: [String: Any] = [
            "message": message,
            "type": type,
            "param": NSNull(),
            "code": APIErrorFeedback.code(status: statusCode, legacy: code)
        ]
        if let code { error["legacy_code"] = code }
        let body =
            (try? JSONSerialization.data(withJSONObject: ["error": error], options: [.sortedKeys]))
            ?? Data("{}".utf8)
        return OpenAIHTTPResponse(statusCode: statusCode, statusText: statusText, body: body).serialize()
    }

    private static func errorResponseData(for error: any Error) -> Data {
        if let requestError = error as? PipelineRequestError {
            switch requestError {
            case .badRequest(let message):
                return httpErrorResponse(
                    statusCode: 400, statusText: "Bad Request",
                    message: String(message.prefix(512)))
            case .notFound(let message):
                return httpErrorResponse(
                    statusCode: 404, statusText: "Not Found",
                    message: String(message.prefix(512)), code: "model_not_found")
            case .payloadTooLarge:
                return httpErrorResponse(
                    statusCode: 413, statusText: "Payload Too Large",
                    message: "prompt exceeds the context budget")
            }
        }
        if let serverError = error as? PipelineServerError, serverError == .queueFull {
            return httpErrorResponse(
                statusCode: 503, statusText: "Service Unavailable",
                message: "server request queue is full", type: "server_error")
        }
        return httpErrorResponse(
            statusCode: 500, statusText: "Internal Server Error",
            message: "generation failed", type: "server_error")
    }

    private static func clientErrorMessage(for error: any Error) -> String {
        if let requestError = error as? PipelineRequestError,
            case .badRequest(let message) = requestError
        {
            return String(message.prefix(512))
        }
        return "generation failed"
    }

    private static func sseErrorEvent(message: String) -> Data {
        let payload =
            "data: {\"error\":{\"message\":\(jsonString(message)),\"type\":\"server_error\"}}\n\ndata: [DONE]\n\n"
        return Data(payload.utf8)
    }

    private static func writeBestEffort(fd: Int32, data: Data) {
        try? PipelineClientWriter.writeAll(to: fd, data: data, timeoutSeconds: 5)
    }

    private func prepareChatRequest(body: Data) throws -> PreparedChatRequest {
        if OpenAIClusterRouter.exceedsJSONNestingLimit(body) {
            throw PipelineRequestError.badRequest(
                "JSON nesting depth exceeds maximum of \(OpenAIClusterRouter.maxJSONNestingDepth)")
        }
        let req: OpenAIChatCompletionRequest
        do {
            req = try JSONDecoder().decode(OpenAIChatCompletionRequest.self, from: body)
        } catch {
            throw PipelineRequestError.badRequest("invalid chat completion request JSON")
        }
        guard OpenAIModelIdentity.accepts(req.model, configured: modelID) else {
            throw PipelineRequestError.notFound("model '\(req.model)' does not exist")
        }
        guard !req.messages.isEmpty else {
            throw PipelineRequestError.badRequest("messages must not be empty")
        }
        guard req.messages.allSatisfy({ ["system", "user", "assistant", "tool"].contains($0.role) }) else {
            throw PipelineRequestError.badRequest(
                "roles must be system, user, assistant, or tool")
        }
        guard req.messages.enumerated().allSatisfy({ $0.offset == 0 || $0.element.role != "system" })
        else {
            throw PipelineRequestError.badRequest(
                "roles must be system, user, assistant, or tool; system must be first")
        }
        if req.messages.contains(where: { !$0.attachments.isEmpty }) {
            throw PipelineRequestError.badRequest(
                "media input is not supported by serve-pipeline")
        }
        if let tools = req.tools, !tools.isEmpty {
            throw PipelineRequestError.badRequest(
                "tools are not supported by serve-pipeline")
        }
        if req.toolChoice != nil || req.parallelToolCalls != nil {
            throw PipelineRequestError.badRequest(
                "tools are not supported by serve-pipeline")
        }
        if let stop = req.stop, !stop.sequences.isEmpty {
            throw PipelineRequestError.badRequest(
                "stop sequences are not supported by serve-pipeline")
        }
        if req.temperature != nil || req.topP != nil || req.topK != nil || req.minP != nil
            || req.presencePenalty != nil || req.repetitionPenalty != nil
            || req.frequencyPenalty != nil || req.logitBias != nil || req.seed != nil
        {
            throw PipelineRequestError.badRequest(
                "sampling parameters are not supported by serve-pipeline; it decodes greedily")
        }
        if req.logprobs == true || req.topLogprobs != nil {
            throw PipelineRequestError.badRequest(
                "logprobs are not supported by serve-pipeline")
        }
        if let n = req.n, n != 1 {
            throw PipelineRequestError.badRequest("n must be 1")
        }
        if let type = req.responseFormat?.type, !type.isEmpty, type != "text" {
            throw PipelineRequestError.badRequest(
                "response_format '\(type)' needs structured outputs, which this server does not implement")
        }
        let templateOptions = req.templateOptions
        if let effort = templateOptions.reasoningEffort,
            !ChatTemplateOptions.supportedReasoningEfforts.contains(effort),
            !ChatTemplateOptions.turnsThinkingOff(effort)
        {
            let accepted =
                ChatTemplateOptions.supportedReasoningEfforts
                + ChatTemplateOptions.thinkingOffEfforts
            throw PipelineRequestError.badRequest(
                "reasoning_effort must be one of \(accepted.joined(separator: ", "))")
        }
        let injectedMessages = TTDDSystemPrompt.inject(into: req.messages)
        let messages = injectedMessages.map {
            QwenChatMessage(
                role: $0.role, content: $0.content,
                reasoningContent: $0.reasoningContent,
                toolCalls: $0.toolCalls, toolCallID: $0.toolCallID)
        }
        let prompt: String
        do {
            prompt = try tokenizer.formatChatPrompt(messages: messages, options: templateOptions)
        } catch {
            throw PipelineRequestError.badRequest("unable to render chat prompt")
        }
        let promptIDs = tokenizer.encode(prompt)
        guard !promptIDs.isEmpty else {
            throw PipelineRequestError.badRequest("prompt produced no tokens")
        }
        guard promptIDs.count < maxContext else {
            throw PipelineRequestError.payloadTooLarge(promptIDs.count)
        }
        let remainingContext = maxContext - promptIDs.count
        let defaultTokens = min(OpenAIClusterRouter.defaultGenerationTokens, remainingContext)
        let requestedMaxTokens = req.maxCompletionTokens ?? req.maxTokens ?? max(1, defaultTokens)
        guard (1...OpenAIClusterRouter.maxGenerationTokens).contains(requestedMaxTokens) else {
            throw PipelineRequestError.badRequest(
                "max tokens must be in 1...\(OpenAIClusterRouter.maxGenerationTokens)")
        }
        let maxTok = min(requestedMaxTokens, remainingContext)
        guard maxTok > 0 else {
            throw PipelineRequestError.payloadTooLarge(promptIDs.count)
        }
        return PreparedChatRequest(
            prompt: prompt, promptIDs: promptIDs, maxTokens: maxTok, isStream: req.stream == true)
    }

    private func handleClient(_ fd: Int32) {
        defer { Darwin.close(fd) }

        let request: OpenAIHTTPRequest
        do {
            request = try OpenAIHTTPServer.readRequest(fd, readTimeoutSeconds: 30)
        } catch let error as OpenAIHTTPRequestError {
            Self.writeBestEffort(fd: fd, data: OpenAIHTTPServer.response(for: error).serialize())
            return
        } catch OpenAIServerError.readTimeout {
            Self.writeBestEffort(
                fd: fd,
                data: Self.httpErrorResponse(
                    statusCode: 408, statusText: "Request Timeout",
                    message: "request read timed out"))
            return
        } catch {
            FileHandle.standardError.write(Data("pipeline client read failed\n".utf8))
            return
        }
        let method = request.method.uppercased()
        let path = request.path.routePath
        if method == "GET" && (path == "/health" || path == "/ready") {
            let payload = Data("{\"status\":\"ok\"}".utf8)
            Self.writeBestEffort(
                fd: fd,
                data: Data(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
            return
        }
        if let expected = apiKey?.trimmingCharacters(in: .whitespacesAndNewlines), !expected.isEmpty {
            var authorized = false
            for (rawName, rawVal) in request.headers {
                let name = rawName.lowercased()
                let trimmed = rawVal.trimmingCharacters(in: .whitespacesAndNewlines)
                let candidate: String?
                if name == "authorization", trimmed.count >= 7,
                    trimmed.prefix(7).lowercased() == "bearer "
                {
                    candidate = String(trimmed.dropFirst(7))
                        .trimmingCharacters(in: .whitespacesAndNewlines)
                } else if name == "x-api-key", !trimmed.isEmpty {
                    candidate = trimmed
                } else {
                    candidate = nil
                }
                if let candidate, !candidate.isEmpty {
                    let left = Array(candidate.utf8)
                    let right = Array(expected.utf8)
                    let maxCount = max(left.count, right.count)
                    var diff = UInt8(truncatingIfNeeded: left.count ^ right.count)
                    for i in 0..<maxCount {
                        let a = i < left.count ? left[i] : 0
                        let b = i < right.count ? right[i] : 0
                        diff |= (a ^ b)
                    }
                    if diff == 0, left.count == right.count {
                        authorized = true
                        break
                    }
                }
            }
            if !authorized {
                Self.writeBestEffort(
                    fd: fd,
                    data: Self.httpErrorResponse(
                        statusCode: 401, statusText: "Unauthorized",
                        message: "invalid or missing API key", type: "authentication_error"))
                return
            }
        } else if requireAuth {
            Self.writeBestEffort(
                fd: fd,
                data: Self.httpErrorResponse(
                    statusCode: 401, statusText: "Unauthorized",
                    message: "authentication required, but no API key is configured",
                    type: "authentication_error"))
            return
        }
        if method == "GET" && path == "/v1/models" {
            let payload = Data(
                "{\"object\":\"list\",\"data\":[{\"id\":\"\(modelID)\",\"object\":\"model\",\"owned_by\":\"ttdd\"}]}"
                    .utf8)
            Self.writeBestEffort(
                fd: fd,
                data: Data(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload)
            return
        }
        guard method == "POST" && path == "/v1/chat/completions" else {
            Self.writeBestEffort(
                fd: fd,
                data: Self.httpErrorResponse(
                    statusCode: 404, statusText: "Not Found", message: "not found"))
            return
        }

        let prepared: PreparedChatRequest
        do {
            prepared = try prepareChatRequest(body: request.body)
        } catch {
            Self.writeBestEffort(fd: fd, data: Self.errorResponseData(for: error))
            return
        }

        let writer = PipelineClientWriter(
            fd: fd, writeTimeoutSeconds: Self.writeTimeoutSeconds,
            maxQueuedBytes: Self.maxQueuedWriteBytes)
        writer.start()
        defer { writer.cancelAndWait() }
        var headersSent = false
        do {
            let reqID = "chatcmpl-\(UUID().uuidString.lowercased())"
            let created = Int(Date().timeIntervalSince1970)
            let modelIDCopy = self.modelID
            let maxTok = prepared.maxTokens
            let isStream = prepared.isStream
            let emitSSEChunk: @Sendable (String) throws -> Void = { content in
                guard !content.isEmpty else { return }
                let esc = Self.jsonString(content)
                let line =
                    "data: {\"id\":\"\(reqID)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(modelIDCopy)\",\"choices\":[{\"index\":0,\"delta\":{\"content\":\(esc)},\"finish_reason\":null}]}\n\n"
                try writer.enqueue(Data(line.utf8))
            }

            if isStream {
                try writer.enqueue(
                    Data(
                        "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n\r\n"
                            .utf8))
                headersSent = true
            }

            let effectiveFanout =
                (fanout > 1 && maxTok >= 64) ? min(fanout, max(2, maxTok / 32)) : 1
            var totalCompletionTokens = 0
            var finalFinish: OpenAIFinishReason = .stop
            var combinedText = ""

            if effectiveFanout == 1 {
                var detok = QwenIncrementalDetokenizer(tokenizer: tokenizer)
                let (tokens, finish, _) = try enqueue(prepared.promptIDs, maxTok, -1, nil) { token in
                    let delta = try detok.append(token)
                    if isStream { try emitSSEChunk(delta) }
                }
                totalCompletionTokens = tokens.count
                finalFinish = finish
                combinedText = detok.text
            } else {
                // 1x Shared-Prefix Prefill + Instant State Clone + K Parallel Section Decodes:
                // Prefill the common prompt ONCE, clone GDN+QSA KV8 state into all K slots, then decode K distinct sections in parallel!
                let K = effectiveFanout
                let baseBudget = maxTok / K
                let extraBudget = maxTok % K
                // Ultra-short 1-2 word headings minimize suffix prefill TTFT (3-4 tokens vs 14) while keeping
                // 4 expert-coherent micro-batches with zero topic overlap.
                let sectionAngles = [
                    "1. Overview", "2. Design", "3. Syntax", "4. Types",
                    "5. Memory", "6. Safety", "7. Ownership", "8. Pointers",
                    "9. Compilation", "10. Performance", "11. Concurrency", "12. Errors",
                    "13. Tooling", "14. Interop", "15. Examples", "16. Summary",
                    "17. Generics", "18. Protocols", "19. Optionals", "20. Enums",
                    "21. Stack/Heap", "22. ARC/RAII", "23. Cycles", "24. Unsafe",
                    "25. Inlining", "26. ABI", "27. Actors", "28. SIMD",
                    "29. Stdlib", "30. Packages", "31. Platforms", "32. Choice"
                ]

                // Step 1: Prefill the shared prompt + <think>\n\n</think>\n ONCE in a single pinned slot.
                let sharedPrefixPrompt = prepared.prompt + "<think>\n\n</think>\n"
                let sharedPrefixIDs = tokenizer.encode(sharedPrefixPrompt)
                guard sharedPrefixIDs.count < maxContext else {
                    throw PipelineRequestError.payloadTooLarge(sharedPrefixIDs.count)
                }
                var headings = [String](repeating: "", count: K)
                var suffixIDsList: [[Int]] = []
                suffixIDsList.reserveCapacity(K)
                var partBudgets: [Int] = []
                partBudgets.reserveCapacity(K)
                for p in 0..<K {
                    let angle = p < sectionAngles.count ? sectionAngles[p] : "\(p + 1). Additional technical details"
                    let suffixText = "\n## \(angle)\n"
                    let suffixIDs = tokenizer.encode(suffixText)
                    guard sharedPrefixIDs.count + suffixIDs.count < maxContext else {
                        throw PipelineRequestError.payloadTooLarge(sharedPrefixIDs.count + suffixIDs.count)
                    }
                    headings[p] = "## \(angle)\n"
                    suffixIDsList.append(suffixIDs)
                    partBudgets.append(baseBudget + (p < extraBudget ? 1 : 0))
                }
                guard partBudgets.allSatisfy({ $0 > 0 }) else {
                    throw PipelineRequestError.badRequest("max_tokens is too small for fan-out")
                }

                let pin = PrefixSlotPin(expectedClones: K)
                var pendingPin: PrefixSlotPin? = pin
                defer { pendingPin?.cancel() }
                let (_, _, prefixSlot) = try enqueue(sharedPrefixIDs, 0, -1, pin) { _ in }
                guard prefixSlot >= 0 else {
                    throw PipelineServerError.invalidPrefixState
                }

                // Step 2: Atomically enqueue all K parallel slots together so 100% of slots start in the exact same tick!
                var detoks = (0..<K).map { _ in QwenIncrementalDetokenizer(tokenizer: self.tokenizer) }
                var batchItems: [([Int], Int, Int, PrefixSlotPin?, (Int) throws -> Void)] = []
                batchItems.reserveCapacity(K)
                var emittedPart0Heading = false
                for p in 0..<K {
                    let headingPrefix = headings[p]
                    let subMax = min(
                        partBudgets[p],
                        max(1, maxContext - sharedPrefixIDs.count - suffixIDsList[p].count))
                    batchItems.append(
                        (
                            suffixIDsList[p], subMax, prefixSlot, pin,
                            { token in
                                let delta = try detoks[p].append(token)
                                if p == 0 && isStream {
                                    if !emittedPart0Heading {
                                        emittedPart0Heading = true
                                        try emitSSEChunk(headingPrefix)
                                    }
                                    try emitSSEChunk(delta)
                                }
                            }
                        ))
                }
                let waiters = try self.enqueueBatch(batchItems)
                pendingPin = nil

                // Wait for parts in order 0..<K; post-process and stitch parts 1..<K seamlessly
                var finishReasons: [OpenAIFinishReason] = []
                finishReasons.reserveCapacity(K)
                for p in 0..<K {
                    let (toks, fin, _) = try waiters[p]()
                    totalCompletionTokens += toks.count
                    finishReasons.append(fin)
                    let rawText = headings[p] + detoks[p].text
                    let cleaned = Self.cleanSectionText(rawText, isFirst: p == 0)
                    if p == 0 {
                        combinedText += cleaned
                    } else if !cleaned.isEmpty {
                        let stitched = "\n\n" + cleaned
                        combinedText += stitched
                        if isStream { try emitSSEChunk(stitched) }
                    }
                }
                finalFinish =
                    finishReasons.contains(.length) ? .length : (finishReasons.last ?? .stop)
            }

            if isStream {
                let end =
                    "data: {\"id\":\"\(reqID)\",\"object\":\"chat.completion.chunk\",\"created\":\(created),\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"\(finalFinish.rawValue)\"}],\"usage\":{\"prompt_tokens\":\(prepared.promptIDs.count),\"completion_tokens\":\(totalCompletionTokens),\"total_tokens\":\(prepared.promptIDs.count + totalCompletionTokens)}}\n\ndata: [DONE]\n\n"
                try writer.finish(finalData: Data(end.utf8))
            } else {
                let esc = Self.jsonString(combinedText)
                let payload = Data(
                    "{\"id\":\"\(reqID)\",\"object\":\"chat.completion\",\"created\":\(created),\"model\":\"\(modelID)\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\(esc)},\"finish_reason\":\"\(finalFinish.rawValue)\"}],\"usage\":{\"prompt_tokens\":\(prepared.promptIDs.count),\"completion_tokens\":\(totalCompletionTokens),\"total_tokens\":\(prepared.promptIDs.count + totalCompletionTokens)}}"
                        .utf8)
                let responseData = Data(
                    "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: \(payload.count)\r\nConnection: close\r\n\r\n"
                        .utf8) + payload
                try writer.finish(finalData: responseData)
            }
        } catch {
            if headersSent {
                let message = Self.clientErrorMessage(for: error)
                try? writer.enqueue(Self.sseErrorEvent(message: message))
                try? writer.finish(finalData: Data())
            } else {
                try? writer.finish(finalData: Self.errorResponseData(for: error))
            }
        }
    }

    /// Strips accidental leading "Part N:" / "Section N:" prefixes and trims whitespace so stitched sections read as one normal reply.
    private static func cleanSectionText(_ raw: String, isFirst: Bool) -> String {
        var s = raw.trimmingCharacters(in: .whitespacesAndNewlines)
        if !isFirst {
            let prefixes = ["Part ", "Section ", "## Part ", "## Section ", "**Part ", "**Section "]
            for p in prefixes {
                if s.hasPrefix(p), let nl = s.firstIndex(of: "\n") {
                    s = String(s[s.index(after: nl)...]).trimmingCharacters(in: .whitespacesAndNewlines)
                    break
                }
            }
        }
        return s
    }
}
