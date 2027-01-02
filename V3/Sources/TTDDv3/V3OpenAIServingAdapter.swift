import Darwin
import Foundation
import Mistral5Nano
import Runtime
import Transport

/// Continuous-16 (`S in 1...16`) 4-rank lockstep session scheduler & serving adapter for `TTDD v2` (`V2-M5.3`).
///
/// Coordinates up to `16` concurrent sessions on `V2DistributedModelRunner` using:
/// - Rank-0 -> Ranks `1..3` broadcast control frames over `V2PolledRingEngine.broadcastBF16` (`ownerRank = 0`),
///   requiring **zero** secondary TCP/L2 sockets beyond `V2PolledRingEngine`!
/// - Dynamic `1-Wave` (`S = 1..4`) / `2-Wave` (`S = 5..16`) adaptive `Tree-MTP v3` (`V = 6 / 5 / 3 / 2`)
///   speculative multi-token decode batching (`stepDecodeTreeMTP`), with automatic `K = 0` (`stepDecodeK0`)
///   single-token fallback when a session carries an active per-token XGrammar state machine (`DistributedTokenMaskSource`)
///   or when `TTDD_V2_DISABLE_MTP=1`.
/// - Batched `B <= 32` causal sub-chunk prefill (`prefillSession`) with automatic Radix-CoW prefix checkpoint reuse,
///   Pixtral multimodal `BF16` vision row broadcast, 5-second keepalive hook, and lockstep per-slot client-disconnect
///   cancellation (`0` ring aborts!).
public final class V2OpenAIServingAdapter: @unchecked Sendable {
    public struct GenerationJob: @unchecked Sendable {
        public let promptTokens: [Int]
        public let maxTokens: Int
        public let eosTokenID: Int
        public let temperature: Float
        public let minP: Float
        public let seed: UInt64
        /// Aligned `64`-token prefix milestones (e.g., end of static system+tools preamble) to capture
        /// into `pinnedPrefixCheckpoints` + `V2PrefixDiskCache` during prefill so requests carrying
        /// the same `tools` catalog hit the system+tools prefix even when user messages differ (`V3-IDEA-49`)!
        public let prefixMilestones: [Int]
        /// Optional Pixtral multimodal vision `BF16` `[3072]` embeddings keyed by prompt token index.
        public let visionEmbeddingsBF16: [Int: [UInt16]]
        /// Optional stateful XGrammar token mask source (updated after every accepted token on Rank 0 & broadcast per step).
        public let tokenMaskSource: (any DistributedTokenMaskSource)?
        /// Optional periodic prefill keepalive callback (invoked at >= 5 s prefill boundaries).
        public let onKeepalive: (@Sendable () throws -> Void)?
        public let onToken: (@Sendable (Int) throws -> Void)?
        public let shouldCancel: (@Sendable () -> Bool)?

        public init(
            promptTokens: [Int],
            maxTokens: Int,
            eosTokenID: Int,
            temperature: Float = Mistral5NanoSamplingPolicy.temperature,
            minP: Float = Mistral5NanoSamplingPolicy.minP,
            seed: UInt64 = 0x5454_4444_5632_0001,
            prefixMilestones: [Int] = [],
            visionEmbeddingsBF16: [Int: [UInt16]] = [:],
            tokenMaskSource: (any DistributedTokenMaskSource)? = nil,
            onKeepalive: (@Sendable () throws -> Void)? = nil,
            onToken: (@Sendable (Int) throws -> Void)? = nil,
            shouldCancel: (@Sendable () -> Bool)? = nil
        ) {
            self.promptTokens = promptTokens
            self.maxTokens = maxTokens
            self.eosTokenID = eosTokenID
            self.temperature = temperature
            self.minP = minP
            self.seed = seed
            self.prefixMilestones = prefixMilestones
            self.visionEmbeddingsBF16 = visionEmbeddingsBF16
            self.tokenMaskSource = tokenMaskSource
            self.onKeepalive = onKeepalive
            self.onToken = onToken
            self.shouldCancel = shouldCancel
        }
    }

    public struct GenerationOutput: Equatable, Sendable {
        public let tokens: [Int]
        public let stoppedByEOS: Bool
        public let cancelled: Bool

        public init(tokens: [Int], stoppedByEOS: Bool, cancelled: Bool = false) {
            self.tokens = tokens
            self.stoppedByEOS = stoppedByEOS
            self.cancelled = cancelled
        }
    }

    public enum AdapterError: Error, Equatable, CustomStringConvertible, Sendable {
        case invalidPrompt
        case invalidMaxTokens(Int)
        case cancelled
        case schedulerShutdown
        case protocolMismatch(String)

        public var description: String {
            switch self {
            case .invalidPrompt: return "V2OpenAIServingAdapter received empty prompt"
            case .invalidMaxTokens(let n): return "V2OpenAIServingAdapter invalid maxTokens \(n)"
            case .cancelled: return "V2OpenAIServingAdapter request cancelled"
            case .schedulerShutdown: return "V2OpenAIServingAdapter scheduler shut down"
            case .protocolMismatch(let msg): return "V2OpenAIServingAdapter lockstep protocol error: \(msg)"
            }
        }
    }

    // Wire opcodes broadcast from Rank 0 to Ranks 1..3 over `V2PolledRingEngine.broadcastBF16`
    private enum WireOpcode: UInt16 {
        case openSession         = 1
        case prefillBatchChunk   = 2 // incremental batched `B <= 64` prompt tokens (+ optional vision row count)
        case decodeStepK0        = 3 // `K = 0` single-token batch
        case closeSession        = 4
        case decodeStepTreeMTP   = 5 // `Tree-MTP v3` multi-token speculative batch (`S in 1..16`, `V in 2..6`)
        case pinSystemPrefix     = 6 // lockstep startup system-prompt Radix-CoW checkpoint capture
        case restorePinnedPrefix = 7 // `< 0.5 ms` lockstep Radix-CoW prefix checkpoint restore (`0` KV bytes copied!)
        case restorePersistentPrefix = 8 // lockstep persistent `.prefixSnapshot`/`.prefixTrie` restore from local SSD cache
        case shutdown            = 99
    }

    private final class PendingSubmission: @unchecked Sendable {
        let job: GenerationJob
        let done = DispatchSemaphore(value: 0)
        private let lock = NSLock()
        private var result: Result<GenerationOutput, any Error>?

        init(job: GenerationJob) {
            self.job = job
        }

        func complete(_ value: Result<GenerationOutput, any Error>) {
            lock.lock()
            if result == nil {
                result = value
                lock.unlock()
                done.signal()
            } else {
                lock.unlock()
            }
        }

        func wait() throws -> GenerationOutput {
            done.wait()
            lock.lock()
            let r = result
            lock.unlock()
            guard let r else { throw AdapterError.schedulerShutdown }
            return try r.get()
        }
    }

    private final class ActiveRank0Slot {
        let sessionID: Int
        let submission: PendingSubmission
        var prefillCursor: Int
        var nextDecodeToken: Int
        var generated: [Int]
        var streamFailed: Bool
        var lastKeepaliveNs: UInt64

        init(
            sessionID: Int,
            submission: PendingSubmission,
            prefillCursor: Int,
            nextDecodeToken: Int,
            generated: [Int],
            streamFailed: Bool,
            lastKeepaliveNs: UInt64
        ) {
            self.sessionID = sessionID
            self.submission = submission
            self.prefillCursor = prefillCursor
            self.nextDecodeToken = nextDecodeToken
            self.generated = generated
            self.streamFailed = streamFailed
            self.lastKeepaliveNs = lastKeepaliveNs
        }
    }

    public static let maxConcurrentSessions = V2RadixCoWStatePool.maxSessions // 16
    private static let controlFrameUInt16Count = 192 // 384 bytes per control broadcast (`<= 1` raw-L2 frame!)
    private static let grammarMaskWords = (V2TekkenDraftHead.vocabularySize + 31) / 32 // 8,192 UInt32 words = 32 KiB

    public let runner: V2DistributedModelRunner
    public let useRingControlBroadcast: Bool
    public let enableTreeMTP: Bool

    private let queueCondition = NSCondition()
    private var pendingQueue: [PendingSubmission] = []
    private var stopRequested = false
    private var coordinatorThread: V2ThreadTopology.DedicatedWorkerHandle?
    private var controlSeq: UInt32 = 9_000_000
    // `V3-IDEA-54`: per-session last broadcast grammar-mask cache on rank 0
    // (coordinator thread only) and last received bool mask on workers.
    private var rank0LastBroadcastMaskWords: [Int: [UInt32]] = [:]
    private var workerLastGrammarMaskBools: [Int: [Bool]] = [:]

    public init(
        runner: V2DistributedModelRunner,
        useRingControlBroadcast: Bool = true,
        enableTreeMTP: Bool = ProcessInfo.processInfo.environment["TTDD_V2_DISABLE_MTP"] != "1"
    ) {
        self.runner = runner
        self.useRingControlBroadcast = useRingControlBroadcast
        self.enableTreeMTP = enableTreeMTP
    }

    /// Pre-warms and pins an aligned `64`-token system prefix across all 4 ranks in lockstep BEFORE starting
    /// `startRank0Coordinator()`, so shared system prompts (`TTDDSystemPrompt`) restore in `< 0.5 ms`!
    public func pinStartupSystemPrefixRank0(promptTokens: [Int]) throws {
        precondition(runner.rank == 0)
        let aligned = (promptTokens.count / V2SequentialPrefill.radixPageTokens) * V2SequentialPrefill.radixPageTokens
        guard aligned >= V2SequentialPrefill.radixPageTokens else { return }
        let slice = Array(promptTokens.prefix(aligned))

        if useRingControlBroadcast {
            var frame = [UInt16](repeating: 0, count: Self.controlFrameUInt16Count)
            frame[0] = WireOpcode.pinSystemPrefix.rawValue
            let u32 = UInt32(slice.count)
            frame[1] = UInt16(truncatingIfNeeded: u32)
            frame[2] = UInt16(truncatingIfNeeded: u32 >> 16)
            try broadcastControlFrame(&frame)

            var packed = [UInt16](repeating: 0, count: slice.count * 2)
            for (i, tok) in slice.enumerated() {
                let v = UInt32(tok)
                packed[i * 2] = UInt16(truncatingIfNeeded: v)
                packed[i * 2 + 1] = UInt16(truncatingIfNeeded: v >> 16)
            }
            try broadcastU16Buffer(&packed)
        }
        _ = try runner.pinSystemPrefix(promptTokens: slice)
    }

    /// Starts the dedicated Rank-0 Continuous-16 coordinator thread.
    public func startRank0Coordinator() throws {
        precondition(runner.rank == 0, "startRank0Coordinator is valid only on rank 0")
        queueCondition.lock()
        guard coordinatorThread == nil else {
            queueCondition.unlock()
            return
        }
        stopRequested = false
        queueCondition.unlock()

        coordinatorThread = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.rank0.scheduler16",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 1
        ) { [weak self] in
            self?.rank0CoordinatorLoop()
        }
    }

    /// Stops the Rank-0 coordinator and broadcasts `.shutdown` to worker ranks `1..3`.
    public func shutdownRank0Coordinator() {
        queueCondition.lock()
        stopRequested = true
        queueCondition.broadcast()
        let handle = coordinatorThread
        coordinatorThread = nil
        queueCondition.unlock()
        handle?.join()
    }

    /// Thread-safe concurrent submission entry point for up to `16+` parallel HTTP connections on Rank 0.
    public func submit(job: GenerationJob) throws -> GenerationOutput {
        guard !job.promptTokens.isEmpty else {
            throw AdapterError.invalidPrompt
        }
        guard job.maxTokens > 0 else {
            throw AdapterError.invalidMaxTokens(job.maxTokens)
        }
        if job.shouldCancel?() == true {
            throw AdapterError.cancelled
        }
        let sub = PendingSubmission(job: job)
        queueCondition.lock()
        if stopRequested {
            queueCondition.unlock()
            throw AdapterError.schedulerShutdown
        }
        pendingQueue.append(sub)
        queueCondition.signal()
        queueCondition.unlock()
        return try sub.wait()
    }

    /// Blocking lockstep worker loop executed on Ranks `1..3` (`ttdd serve --engine mistral-v2 --rank 1..3`).
    public func runWorkerLoop() throws {
        precondition((1...3).contains(runner.rank), "runWorkerLoop is valid only on worker ranks 1...3")
        var frame = [UInt16](repeating: 0, count: Self.controlFrameUInt16Count)
        while true {
            try broadcastControlFrame(&frame)
            guard let opcode = WireOpcode(rawValue: frame[0]) else {
                throw AdapterError.protocolMismatch("unknown opcode \(frame[0])")
            }
            switch opcode {
            case .shutdown:
                return

            case .pinSystemPrefix:
                let count = Int(UInt32(frame[1]) | (UInt32(frame[2]) << 16))
                var packed = [UInt16](repeating: 0, count: count * 2)
                try broadcastU16Buffer(&packed)
                let tokens = decodePackedTokens(from: packed, startU16: 0, tokenCount: count)
                _ = try runner.pinSystemPrefix(promptTokens: tokens)

            case .openSession:
                let sessionID = Int(frame[1])
                let seedLo = UInt64(frame[2]) | (UInt64(frame[3]) << 16)
                let seedHi = UInt64(frame[4]) | (UInt64(frame[5]) << 16)
                let seed = seedLo | (seedHi << 32)
                workerLastGrammarMaskBools[sessionID] = nil
                try runner.openSession(sessionID, seed: seed)

            case .restorePinnedPrefix:
                let sessionID = Int(frame[1])
                let count = Int(UInt32(frame[2]) | (UInt32(frame[3]) << 16))
                var packed = [UInt16](repeating: 0, count: count * 2)
                try broadcastU16Buffer(&packed)
                let prefixTokens = decodePackedTokens(from: packed, startU16: 0, tokenCount: count)
                _ = try runner.restorePinnedPrefix(sessionID: sessionID, prefixTokens: prefixTokens)

            case .restorePersistentPrefix:
                let sessionID = Int(frame[1])
                let count = Int(UInt32(frame[2]) | (UInt32(frame[3]) << 16))
                var packed = [UInt16](repeating: 0, count: count * 2)
                try broadcastU16Buffer(&packed)
                let prefixTokens = decodePackedTokens(from: packed, startU16: 0, tokenCount: count)
                _ = try runner.restorePersistentPrefix(sessionID: sessionID, prefixTokens: prefixTokens)

            case .prefillBatchChunk:
                let sessionID = Int(frame[1])
                let count = Int(frame[2])
                let visionRowCount = Int(frame[3])
                let captureCkpt = frame[4] != 0
                let isTerminalChunk = frame[5] != 0
                let tokens = decodePackedTokens(from: frame, startU16: 6, tokenCount: count)
                var visionMap: [Int: [UInt16]] = [:]
                if visionRowCount > 0 {
                    for _ in 0..<visionRowCount {
                        var hdr = [UInt16](repeating: 0, count: 2)
                        try broadcastU16Buffer(&hdr)
                        let localIdx = Int(UInt32(hdr[0]) | (UInt32(hdr[1]) << 16))
                        var vec = [UInt16](repeating: 0, count: V2Constants.hiddenSize)
                        try broadcastU16Buffer(&vec)
                        visionMap[localIdx] = vec
                    }
                }
                var fullAlignedPrefix: [Int]? = nil
                if captureCkpt {
                    var lenHdr = [UInt16](repeating: 0, count: 2)
                    try broadcastU16Buffer(&lenHdr)
                    let alignedCount = Int(UInt32(lenHdr[0]) | (UInt32(lenHdr[1]) << 16))
                    var packedPrefix = [UInt16](repeating: 0, count: alignedCount * 2)
                    try broadcastU16Buffer(&packedPrefix)
                    fullAlignedPrefix = decodePackedTokens(from: packedPrefix, startU16: 0, tokenCount: alignedCount)
                }
                _ = try runner.prefillIncrementalChunk(
                    sessionID: sessionID,
                    chunkTokens: tokens,
                    fullAlignedPrefixIfCapturing: fullAlignedPrefix,
                    visionEmbeddingsBF16: visionMap,
                    emitTerminalLogitsAndEagle: isTerminalChunk
                )

            case .decodeStepK0:
                let count = Int(frame[1])
                var batch: [(sessionID: Int, tokenID: Int)] = []
                batch.reserveCapacity(count)
                for i in 0..<count {
                    let base = 4 + i * 3
                    let sid = Int(frame[base])
                    let tok = Int(UInt32(frame[base + 1]) | (UInt32(frame[base + 2]) << 16))
                    batch.append((sessionID: sid, tokenID: tok))
                }
                _ = try runner.stepDecodeK0(activeSessions: batch)

            case .decodeStepTreeMTP:
                let count = Int(frame[1])
                var inputs: [V2DistributedModelRunner.TreeDecodeSessionInput] = []
                inputs.reserveCapacity(count)
                for i in 0..<count {
                    let base = 4 + i * 8
                    let sid = Int(frame[base])
                    let tok = Int(UInt32(frame[base + 1]) | (UInt32(frame[base + 2]) << 16))
                    let tempBits = UInt32(frame[base + 3]) | (UInt32(frame[base + 4]) << 16)
                    let minPBits = UInt32(frame[base + 5]) | (UInt32(frame[base + 6]) << 16)
                    let maskCode = frame[base + 7]
                    var maskBools: [Bool]? = nil
                    if maskCode == 1 {
                        var maskU16 = [UInt16](repeating: 0, count: Self.grammarMaskWords * 2)
                        try broadcastU16Buffer(&maskU16)
                        let bools = Self.unpackGrammarBitmaskU16(maskU16)
                        workerLastGrammarMaskBools[sid] = bools
                        maskBools = bools
                    } else if maskCode == 2 {
                        guard let cached = workerLastGrammarMaskBools[sid] else {
                            throw AdapterError.protocolMismatch("grammar mask reuse without baseline session \(sid)")
                        }
                        maskBools = cached
                    } else if maskCode != 0 {
                        throw AdapterError.protocolMismatch("invalid grammar mask code \(maskCode)")
                    }
                    inputs.append(
                        V2DistributedModelRunner.TreeDecodeSessionInput(
                            sessionID: sid,
                            rootTokenID: tok,
                            sampling: V2SamplingParameters(
                                temperature: Float(bitPattern: tempBits),
                                minP: Float(bitPattern: minPBits),
                                grammarMask: maskBools
                            )
                        )
                    )
                }
                _ = try runner.stepDecodeTreeMTP(activeSessions: inputs)

            case .closeSession:
                let sessionID = Int(frame[1])
                workerLastGrammarMaskBools[sessionID] = nil
                try runner.closeSession(sessionID)
            }
        }
    }

    // MARK: - Internal Rank-0 Continuous-16 Scheduler Loop

    private func rank0CoordinatorLoop() {
        var freeSlots = Array((0..<Self.maxConcurrentSessions).reversed())
        var activeSlots: [Int: ActiveRank0Slot] = [:]
        var frame = [UInt16](repeating: 0, count: Self.controlFrameUInt16Count)

        while true {
            // 1. Admit queued HTTP requests into free `0..<16` session slots
            queueCondition.lock()
            while activeSlots.isEmpty && pendingQueue.isEmpty && !stopRequested {
                queueCondition.wait()
            }
            if stopRequested && activeSlots.isEmpty && pendingQueue.isEmpty {
                queueCondition.unlock()
                if useRingControlBroadcast {
                    memset(&frame, 0, frame.count * 2)
                    frame[0] = WireOpcode.shutdown.rawValue
                    try? broadcastControlFrame(&frame)
                }
                return
            }
            var newlyAdmitted: [PendingSubmission] = []
            while !freeSlots.isEmpty && !pendingQueue.isEmpty {
                newlyAdmitted.append(pendingQueue.removeFirst())
            }
            queueCondition.unlock()

            for sub in newlyAdmitted {
                if sub.job.shouldCancel?() == true {
                    sub.complete(.failure(AdapterError.cancelled))
                    continue
                }
                guard let sid = freeSlots.popLast() else {
                    queueCondition.lock()
                    pendingQueue.insert(sub, at: 0)
                    queueCondition.unlock()
                    break
                }
                do {
                    try openSlotLockstep(sid, seed: sub.job.seed, frame: &frame)
                    let nowNs = DispatchTime.now().uptimeNanoseconds
                    let slotState = ActiveRank0Slot(
                        sessionID: sid,
                        submission: sub,
                        prefillCursor: 0,
                        nextDecodeToken: 0,
                        generated: [],
                        streamFailed: false,
                        lastKeepaliveNs: nowNs
                    )
                    activeSlots[sid] = slotState
                    rank0LastBroadcastMaskWords[sid] = nil
                } catch {
                    try? closeSlotLockstep(sid, frame: &frame)
                    freeSlots.append(sid)
                    sub.complete(.failure(error))
                }
            }

            if activeSlots.isEmpty { continue }

            // 2. Check cooperative per-slot cancellations in lockstep BEFORE running GPU/ring collectives
            let sortedSlotIDs = activeSlots.keys.sorted()
            for sid in sortedSlotIDs {
                guard let st = activeSlots[sid] else { continue }
                if st.streamFailed || (st.submission.job.shouldCancel?() == true) {
                    activeSlots.removeValue(forKey: sid)
                    try? closeSlotLockstep(sid, frame: &frame)
                    freeSlots.append(sid)
                    st.submission.complete(
                        .success(GenerationOutput(tokens: st.generated, stoppedByEOS: false, cancelled: true))
                    )
                }
            }
            if activeSlots.isEmpty { continue }

            // 3. Advance one batched prefill chunk (`B <= 32` tokens when no decode sessions are waiting,
            //    or `B <= 16` tokens interleaved between decode steps so active decode p99 ITL stays `<= 180 ms`!)
            let readySortedIDs = activeSlots.keys.sorted()
            let decodeReadyIDs = readySortedIDs.filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor >= s.submission.job.promptTokens.count
            }
            let prefillingIDs = readySortedIDs.filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor < s.submission.job.promptTokens.count
            }

            if let pfSid = prefillingIDs.first, let pfSlot = activeSlots[pfSid] {
                let job = pfSlot.submission.job
                // Emit 5-second SSE keepalive if prefill has been running >= 5 s
                let nowNs = DispatchTime.now().uptimeNanoseconds
                if nowNs &- pfSlot.lastKeepaliveNs >= 5_000_000_000 {
                    pfSlot.lastKeepaliveNs = nowNs
                    do {
                        try job.onKeepalive?()
                    } catch {
                        pfSlot.streamFailed = true
                    }
                }

                do {
                    // On the very first chunk of a request (`prefillCursor == 0`, no vision), check if `runner` has a pinned
                    // 64-token-aligned Radix-CoW prefix checkpoint matching `job.promptTokens` and fast-forward `prefillCursor`
                    // across all 4 ranks in `< 0.5 ms` (`0` KV bytes copied!) so a `2,048 + 128` prompt prefills only `128` tokens!
                    if pfSlot.prefillCursor == 0 && job.visionEmbeddingsBF16.isEmpty {
                        let matchLen = runner.matchingPinnedPrefixLength(for: job.promptTokens)
                        let persistentLen = runner.matchingPersistentPrefixLength(for: job.promptTokens)
                        if persistentLen > matchLen {
                            let prefixSlice = Array(job.promptTokens.prefix(persistentLen))
                            let restored = try restorePersistentPrefixLockstep(
                                sessionID: pfSid,
                                prefixTokens: prefixSlice,
                                frame: &frame
                            )
                            if restored {
                                pfSlot.prefillCursor = persistentLen
                            }
                        }
                        if pfSlot.prefillCursor == 0 && matchLen > 0 {
                            let prefixSlice = Array(job.promptTokens.prefix(matchLen))
                            let restored = try restorePinnedPrefixLockstep(
                                sessionID: pfSid,
                                prefixTokens: prefixSlice,
                                frame: &frame
                            )
                            if restored {
                                pfSlot.prefillCursor = matchLen
                            }
                        }
                    }

                    // Advance up to `64` tokens when no decode sessions are waiting (`2 x 32`-token batched GEMMs)
                    // or `16` tokens interleaved between decode steps (`active decode p99 ITL <= 180 ms`),
                    // stopping cleanly at any `64`-aligned system+tools milestone (`>= 64`) and `alignedTarget` (`>= 128`)
                    // so tool-bearing requests with distinct user queries share the system+tools prefix (`V3-IDEA-49`)!
                    let pageToks = V2SequentialPrefill.radixPageTokens
                    let alignedTarget = (job.promptTokens.count / pageToks) * pageToks
                    var candidateCheckpoints = Set<Int>()
                    if alignedTarget >= 128 && alignedTarget < job.promptTokens.count {
                        candidateCheckpoints.insert(alignedTarget)
                    }
                    for rawMilestone in job.prefixMilestones {
                        let alignedMilestone = (rawMilestone / pageToks) * pageToks
                        if alignedMilestone >= pageToks && alignedMilestone < job.promptTokens.count {
                            candidateCheckpoints.insert(alignedMilestone)
                        }
                    }
                    let sortedCheckpoints = candidateCheckpoints.sorted()
                    let maxChunk = decodeReadyIDs.isEmpty ? 64 : 16
                    let rangeStart = pfSlot.prefillCursor
                    let rem = job.promptTokens.count - rangeStart
                    var take = min(maxChunk, rem)
                    if job.visionEmbeddingsBF16.isEmpty,
                       let nextCkpt = sortedCheckpoints.first(where: { $0 > rangeStart }),
                       (rangeStart + take) > nextCkpt
                    {
                        take = nextCkpt - rangeStart
                    }
                    let rangeEnd = rangeStart + take
                    let slice = Array(job.promptTokens[rangeStart..<rangeEnd])

                    var localVision: [Int: [UInt16]] = [:]
                    if !job.visionEmbeddingsBF16.isEmpty {
                        for (localIdx, globalIdx) in (rangeStart..<rangeEnd).enumerated() {
                            if let vec = job.visionEmbeddingsBF16[globalIdx] {
                                localVision[localIdx] = vec
                            }
                        }
                    }

                    let captureAlignedPrefix: [Int]? = (
                        job.visionEmbeddingsBF16.isEmpty && candidateCheckpoints.contains(rangeEnd)
                    ) ? Array(job.promptTokens.prefix(rangeEnd)) : nil
                    let isTerminalChunk = (rangeEnd >= job.promptTokens.count)

                    let lastTok = try runLockstepPrefillChunk(
                        sessionID: pfSid,
                        tokens: slice,
                        visionMap: localVision,
                        fullAlignedPrefixIfCapturing: captureAlignedPrefix,
                        isTerminalChunk: isTerminalChunk,
                        frame: &frame
                    )
                    pfSlot.prefillCursor = rangeEnd
                    pfSlot.nextDecodeToken = lastTok

                    if pfSlot.prefillCursor >= job.promptTokens.count {
                        // Apply XGrammar mask if active on first token or accept first token into XGrammar state
                        if let maskSrc = job.tokenMaskSource {
                            maskSrc.acceptToken(lastTok)
                        }
                        if try finishOrEmitToken(lastTok, slot: pfSlot) {
                            activeSlots.removeValue(forKey: pfSid)
                            try closeSlotLockstep(pfSid, frame: &frame)
                            freeSlots.append(pfSid)
                        }
                    }
                } catch {
                    activeSlots.removeValue(forKey: pfSid)
                    try? closeSlotLockstep(pfSid, frame: &frame)
                    freeSlots.append(pfSid)
                    pfSlot.submission.complete(.failure(error))
                }
            }

            // 4. Execute one batched Continuous-16 decode step (`Tree-MTP v3` `V = 6 / 5 / 3 / 2` by default!)
            let currentDecodeIDs = activeSlots.keys.sorted().filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor >= s.submission.job.promptTokens.count
            }
            guard !currentDecodeIDs.isEmpty else { continue }

            let useTree = enableTreeMTP && runner.isTreeMTPAvailable

            do {
                if useTree {
                    var treeInputs: [V2DistributedModelRunner.TreeDecodeSessionInput] = []
                    treeInputs.reserveCapacity(currentDecodeIDs.count)
                    var packedMasksToBroadcast: [[UInt16]] = []

                    memset(&frame, 0, frame.count * 2)
                    frame[0] = WireOpcode.decodeStepTreeMTP.rawValue
                    frame[1] = UInt16(currentDecodeIDs.count)

                    for (i, sid) in currentDecodeIDs.enumerated() {
                        guard let st = activeSlots[sid] else { continue }
                        let job = st.submission.job
                        var maskBools: [Bool]? = nil
                        var hasMask: UInt16 = 0
                        if let maskSrc = job.tokenMaskSource {
                            let words = maskSrc.nextTokenMask()
                            maskBools = Self.unpackGrammarWordsToBool(words)
                            if let previous = rank0LastBroadcastMaskWords[sid], previous == words {
                                // Reuse the workers' cached bool mask; skip 32 KiB broadcast + unpack.
                                hasMask = 2
                            } else {
                                rank0LastBroadcastMaskWords[sid] = words
                                packedMasksToBroadcast.append(Self.packGrammarWordsToU16(words))
                                hasMask = 1
                            }
                        }
                        let base = 4 + i * 8
                        let tokU32 = UInt32(st.nextDecodeToken)
                        let tempBits = job.temperature.bitPattern
                        let minPBits = job.minP.bitPattern
                        frame[base] = UInt16(sid)
                        frame[base + 1] = UInt16(truncatingIfNeeded: tokU32)
                        frame[base + 2] = UInt16(truncatingIfNeeded: tokU32 >> 16)
                        frame[base + 3] = UInt16(truncatingIfNeeded: tempBits)
                        frame[base + 4] = UInt16(truncatingIfNeeded: tempBits >> 16)
                        frame[base + 5] = UInt16(truncatingIfNeeded: minPBits)
                        frame[base + 6] = UInt16(truncatingIfNeeded: minPBits >> 16)
                        frame[base + 7] = hasMask

                        treeInputs.append(
                            V2DistributedModelRunner.TreeDecodeSessionInput(
                                sessionID: sid,
                                rootTokenID: st.nextDecodeToken,
                                sampling: V2SamplingParameters(
                                    temperature: job.temperature,
                                    minP: job.minP,
                                    grammarMask: maskBools
                                )
                            )
                        )
                    }

                    if useRingControlBroadcast {
                        try broadcastControlFrame(&frame)
                        for var maskU16 in packedMasksToBroadcast {
                            try broadcastU16Buffer(&maskU16)
                        }
                    }

                    let stepOut = try runner.stepDecodeTreeMTP(activeSessions: treeInputs)
                    for (idx, sid) in currentDecodeIDs.enumerated() {
                        guard let st = activeSlots[sid] else { continue }
                        let verifyRes = stepOut.sessionResults[idx]
                        var finished = false
                        // Emit all `1...4` verified tokens (`acceptedDraftTokens + [bonusToken]`) in causal order!
                        for emittedTok in verifyRes.acceptedTokens {
                            if let maskSrc = st.submission.job.tokenMaskSource {
                                maskSrc.acceptToken(emittedTok)
                            }
                            if try finishOrEmitToken(emittedTok, slot: st) {
                                finished = true
                                break
                            }
                        }
                        if finished {
                            activeSlots.removeValue(forKey: sid)
                            try closeSlotLockstep(sid, frame: &frame)
                            freeSlots.append(sid)
                        } else {
                            st.nextDecodeToken = verifyRes.bonusToken
                        }
                    }
                } else {
                    var decodeBatch: [(sessionID: Int, tokenID: Int)] = []
                    decodeBatch.reserveCapacity(currentDecodeIDs.count)
                    for sid in currentDecodeIDs {
                        if let st = activeSlots[sid] {
                            decodeBatch.append((sessionID: sid, tokenID: st.nextDecodeToken))
                        }
                    }
                    if useRingControlBroadcast {
                        memset(&frame, 0, frame.count * 2)
                        frame[0] = WireOpcode.decodeStepK0.rawValue
                        frame[1] = UInt16(decodeBatch.count)
                        for (i, item) in decodeBatch.enumerated() {
                            let base = 4 + i * 3
                            let u32 = UInt32(item.tokenID)
                            frame[base] = UInt16(item.sessionID)
                            frame[base + 1] = UInt16(truncatingIfNeeded: u32)
                            frame[base + 2] = UInt16(truncatingIfNeeded: u32 >> 16)
                        }
                        try broadcastControlFrame(&frame)
                    }

                    let nextTokens = try runner.stepDecodeK0(activeSessions: decodeBatch)
                    for (idx, sid) in currentDecodeIDs.enumerated() {
                        guard let st = activeSlots[sid] else { continue }
                        let tok = nextTokens[idx]
                        if let maskSrc = st.submission.job.tokenMaskSource {
                            maskSrc.acceptToken(tok)
                        }
                        if try finishOrEmitToken(tok, slot: st) {
                            activeSlots.removeValue(forKey: sid)
                            try closeSlotLockstep(sid, frame: &frame)
                            freeSlots.append(sid)
                        } else {
                            st.nextDecodeToken = tok
                        }
                    }
                }
            } catch {
                for sid in currentDecodeIDs {
                    if let st = activeSlots.removeValue(forKey: sid) {
                        try? closeSlotLockstep(sid, frame: &frame)
                        freeSlots.append(sid)
                        st.submission.complete(.failure(error))
                    }
                }
            }
        }
    }

    private func restorePinnedPrefixLockstep(
        sessionID: Int,
        prefixTokens: [Int],
        frame: inout [UInt16]
    ) throws -> Bool {
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.restorePinnedPrefix.rawValue
            frame[1] = UInt16(sessionID)
            let countU32 = UInt32(prefixTokens.count)
            frame[2] = UInt16(truncatingIfNeeded: countU32)
            frame[3] = UInt16(truncatingIfNeeded: countU32 >> 16)
            try broadcastControlFrame(&frame)

            var packed = [UInt16](repeating: 0, count: prefixTokens.count * 2)
            for (i, tok) in prefixTokens.enumerated() {
                let v = UInt32(tok)
                packed[i * 2] = UInt16(truncatingIfNeeded: v)
                packed[i * 2 + 1] = UInt16(truncatingIfNeeded: v >> 16)
            }
            try broadcastU16Buffer(&packed)
        }
        return try runner.restorePinnedPrefix(sessionID: sessionID, prefixTokens: prefixTokens)
    }

    private func restorePersistentPrefixLockstep(
        sessionID: Int,
        prefixTokens: [Int],
        frame: inout [UInt16]
    ) throws -> Bool {
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.restorePersistentPrefix.rawValue
            frame[1] = UInt16(sessionID)
            let countU32 = UInt32(prefixTokens.count)
            frame[2] = UInt16(truncatingIfNeeded: countU32)
            frame[3] = UInt16(truncatingIfNeeded: countU32 >> 16)
            try broadcastControlFrame(&frame)

            var packed = [UInt16](repeating: 0, count: prefixTokens.count * 2)
            for (i, tok) in prefixTokens.enumerated() {
                let v = UInt32(tok)
                packed[i * 2] = UInt16(truncatingIfNeeded: v)
                packed[i * 2 + 1] = UInt16(truncatingIfNeeded: v >> 16)
            }
            try broadcastU16Buffer(&packed)
        }
        return try runner.restorePersistentPrefix(sessionID: sessionID, prefixTokens: prefixTokens)
    }

    private func runLockstepPrefillChunk(
        sessionID: Int,
        tokens: [Int],
        visionMap: [Int: [UInt16]],
        fullAlignedPrefixIfCapturing: [Int]?,
        isTerminalChunk: Bool,
        frame: inout [UInt16]
    ) throws -> Int {
        // Each 384-byte control frame holds up to `90` `UInt32` token IDs (`6 + 90*2 = 186 <= 192`).
        precondition(tokens.count <= 90)
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.prefillBatchChunk.rawValue
            frame[1] = UInt16(sessionID)
            frame[2] = UInt16(tokens.count)
            frame[3] = UInt16(visionMap.count)
            frame[4] = (fullAlignedPrefixIfCapturing != nil) ? 1 : 0
            frame[5] = isTerminalChunk ? 1 : 0
            for (i, tok) in tokens.enumerated() {
                let u32 = UInt32(tok)
                frame[6 + i * 2] = UInt16(truncatingIfNeeded: u32)
                frame[6 + i * 2 + 1] = UInt16(truncatingIfNeeded: u32 >> 16)
            }
            try broadcastControlFrame(&frame)

            if !visionMap.isEmpty {
                for localIdx in visionMap.keys.sorted() {
                    guard var vec = visionMap[localIdx] else { continue }
                    let u32 = UInt32(localIdx)
                    var hdr: [UInt16] = [
                        UInt16(truncatingIfNeeded: u32),
                        UInt16(truncatingIfNeeded: u32 >> 16)
                    ]
                    try broadcastU16Buffer(&hdr)
                    try broadcastU16Buffer(&vec)
                }
            }

            if let alignedPrefix = fullAlignedPrefixIfCapturing {
                let cntU32 = UInt32(alignedPrefix.count)
                var lenHdr: [UInt16] = [
                    UInt16(truncatingIfNeeded: cntU32),
                    UInt16(truncatingIfNeeded: cntU32 >> 16)
                ]
                try broadcastU16Buffer(&lenHdr)
                var packed = [UInt16](repeating: 0, count: alignedPrefix.count * 2)
                for (i, tok) in alignedPrefix.enumerated() {
                    let v = UInt32(tok)
                    packed[i * 2] = UInt16(truncatingIfNeeded: v)
                    packed[i * 2 + 1] = UInt16(truncatingIfNeeded: v >> 16)
                }
                try broadcastU16Buffer(&packed)
            }
        }
        return try runner.prefillIncrementalChunk(
            sessionID: sessionID,
            chunkTokens: tokens,
            fullAlignedPrefixIfCapturing: fullAlignedPrefixIfCapturing,
            visionEmbeddingsBF16: visionMap,
            emitTerminalLogitsAndEagle: isTerminalChunk
        )
    }

    private func finishOrEmitToken(_ tok: Int, slot: ActiveRank0Slot) throws -> Bool {
        if tok == slot.submission.job.eosTokenID {
            slot.submission.complete(
                .success(GenerationOutput(tokens: slot.generated, stoppedByEOS: true))
            )
            return true
        }
        slot.generated.append(tok)
        if let onToken = slot.submission.job.onToken, !slot.streamFailed {
            do {
                try onToken(tok)
            } catch {
                slot.streamFailed = true
            }
        }
        if slot.generated.count >= slot.submission.job.maxTokens {
            slot.submission.complete(
                .success(GenerationOutput(tokens: slot.generated, stoppedByEOS: false))
            )
            return true
        }
        return false
    }

    private func openSlotLockstep(_ sessionID: Int, seed: UInt64, frame: inout [UInt16]) throws {
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.openSession.rawValue
            frame[1] = UInt16(sessionID)
            frame[2] = UInt16(truncatingIfNeeded: seed)
            frame[3] = UInt16(truncatingIfNeeded: seed >> 16)
            frame[4] = UInt16(truncatingIfNeeded: seed >> 32)
            frame[5] = UInt16(truncatingIfNeeded: seed >> 48)
            try broadcastControlFrame(&frame)
        }
        try runner.openSession(sessionID, seed: seed)
    }

    private func closeSlotLockstep(_ sessionID: Int, frame: inout [UInt16]) throws {
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.closeSession.rawValue
            frame[1] = UInt16(sessionID)
            try broadcastControlFrame(&frame)
        }
        try runner.closeSession(sessionID)
    }

    private func decodePackedTokens(
        from frame: [UInt16],
        startU16: Int,
        tokenCount: Int
    ) -> [Int] {
        var out: [Int] = []
        out.reserveCapacity(tokenCount)
        for i in 0..<tokenCount {
            let lo = UInt32(frame[startU16 + i * 2])
            let hi = UInt32(frame[startU16 + i * 2 + 1])
            out.append(Int(lo | (hi << 16)))
        }
        return out
    }

    internal static func unpackGrammarWordsToBool(_ words: [UInt32]) -> [Bool] {
        let vocab = V2TekkenDraftHead.vocabularySize
        var out = [Bool](repeating: false, count: vocab)
        out.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            let limit = min(words.count, (vocab + 31) / 32)
            for wi in 0..<limit {
                var w = words[wi]
                let baseIdx = wi << 5
                while w != 0 {
                    let bit = w.trailingZeroBitCount
                    let idx = baseIdx + bit
                    if idx < vocab { base[idx] = true }
                    w &= w &- 1
                }
            }
        }
        return out
    }

    internal static func packGrammarWordsToU16(_ words: [UInt32]) -> [UInt16] {
        var u16 = [UInt16](repeating: 0, count: grammarMaskWords * 2)
        let n = min(grammarMaskWords, words.count)
        u16.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            for i in 0..<n {
                let w = words[i]
                base[i * 2] = UInt16(truncatingIfNeeded: w)
                base[i * 2 + 1] = UInt16(truncatingIfNeeded: w >> 16)
            }
        }
        return u16
    }

    internal static func unpackGrammarBitmaskU16(_ u16: [UInt16]) -> [Bool] {
        let vocab = V2TekkenDraftHead.vocabularySize
        var out = [Bool](repeating: false, count: vocab)
        out.withUnsafeMutableBufferPointer { dst in
            guard let base = dst.baseAddress else { return }
            let wordLimit = min(grammarMaskWords, u16.count / 2)
            for wi in 0..<wordLimit {
                var w = UInt32(u16[wi * 2]) | (UInt32(u16[wi * 2 + 1]) << 16)
                let baseIdx = wi << 5
                while w != 0 {
                    let bit = w.trailingZeroBitCount
                    let idx = baseIdx + bit
                    if idx < vocab { base[idx] = true }
                    w &= w &- 1
                }
            }
        }
        return out
    }

    private func broadcastControlFrame(_ frame: inout [UInt16]) throws {
        try broadcastU16Buffer(&frame)
    }

    private func broadcastU16Buffer(_ buffer: inout [UInt16]) throws {
        guard useRingControlBroadcast else { return }
        controlSeq &+= 1
        let seq = controlSeq
        try buffer.withUnsafeMutableBufferPointer { buf in
            guard let base = buf.baseAddress else { return }
            try runner.ringEngine.broadcastBF16(
                ptr: base,
                count: buf.count,
                seq: seq,
                ownerRank: 0
            )
        }
    }
}
