import Darwin
import Foundation

/// Continuous-16 (`S in 1...16`) 4-rank lockstep session scheduler & serving adapter for `TTDD v2` (`V2-M5.3`).
///
/// Coordinates up to `16` concurrent sessions on `V2DistributedModelRunner` using:
/// - Rank-0 -> Ranks `1..3` broadcast control frames over `V2PolledRingEngine.broadcastBF16` (`ownerRank = 0`),
///   requiring **zero** secondary TCP/L2 sockets beyond `V2PolledRingEngine`!
/// - Dynamic `1-Wave` (`S = 1..4`) / `2-Wave` (`S = 5..16`) adaptive decode batching via `stepDecodeK0`.
/// - Interleaved sequential prefill (`<= 8` prompt tokens per scheduler tick when decode sessions are active,
///   or `<= 64` prompt tokens when idle) with lockstep per-slot client-disconnect cancellation (`0` ring aborts!).
public final class V2OpenAIServingAdapter: @unchecked Sendable {
    public struct GenerationJob: @unchecked Sendable {
        public let promptTokens: [Int]
        public let maxTokens: Int
        public let eosTokenID: Int
        public let onToken: (@Sendable (Int) throws -> Void)?
        public let shouldCancel: (@Sendable () -> Bool)?

        public init(
            promptTokens: [Int],
            maxTokens: Int,
            eosTokenID: Int,
            onToken: (@Sendable (Int) throws -> Void)? = nil,
            shouldCancel: (@Sendable () -> Bool)? = nil
        ) {
            self.promptTokens = promptTokens
            self.maxTokens = maxTokens
            self.eosTokenID = eosTokenID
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
        case openAndPrefillChunk = 1
        case prefillChunk        = 2
        case decodeStepBatch     = 3
        case closeSession        = 4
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

    private struct ActiveRank0Slot {
        let sessionID: Int
        let submission: PendingSubmission
        var prefillCursor: Int
        var nextDecodeToken: Int
        var generated: [Int]
        var streamFailed: Bool
    }

    public static let maxConcurrentSessions = V2RadixCoWStatePool.maxSessions // 16
    private static let controlFrameUInt16Count = 128 // 256 bytes per control broadcast

    public let runner: V2DistributedModelRunner
    public let useRingControlBroadcast: Bool

    private let queueCondition = NSCondition()
    private var pendingQueue: [PendingSubmission] = []
    private var stopRequested = false
    private var coordinatorThread: V2ThreadTopology.DedicatedWorkerHandle?
    private var controlSeq: UInt32 = 9_000_000

    public init(
        runner: V2DistributedModelRunner,
        useRingControlBroadcast: Bool = true
    ) {
        self.runner = runner
        self.useRingControlBroadcast = useRingControlBroadcast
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

            case .openAndPrefillChunk:
                let sessionID = Int(frame[1])
                let count = Int(frame[2])
                try runner.openSession(sessionID)
                let tokens = decodePackedTokens(from: frame, startU16: 4, tokenCount: count)
                for tok in tokens {
                    _ = try runner.stepDecodeK0(activeSessions: [(sessionID: sessionID, tokenID: tok)])
                }

            case .prefillChunk:
                let sessionID = Int(frame[1])
                let count = Int(frame[2])
                let tokens = decodePackedTokens(from: frame, startU16: 4, tokenCount: count)
                for tok in tokens {
                    _ = try runner.stepDecodeK0(activeSessions: [(sessionID: sessionID, tokenID: tok)])
                }

            case .decodeStepBatch:
                let count = Int(frame[1])
                var batch: [(sessionID: Int, tokenID: Int)] = []
                batch.reserveCapacity(count)
                for i in 0..<count {
                    let base = 4 + i * 3
                    let sid = Int(frame[base])
                    let lo = UInt32(frame[base + 1])
                    let hi = UInt32(frame[base + 2])
                    let tok = Int(lo | (hi << 16))
                    batch.append((sessionID: sid, tokenID: tok))
                }
                _ = try runner.stepDecodeK0(activeSessions: batch)

            case .closeSession:
                let sessionID = Int(frame[1])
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
                    try runner.openSession(sid)
                    // Send initial prefill chunk (`<= 40` tokens per 256 B control frame) synchronously with open!
                    let firstChunkCount = min(40, sub.job.promptTokens.count)
                    let chunkTokens = Array(sub.job.promptTokens[0..<firstChunkCount])
                    if useRingControlBroadcast {
                        encodeTokenChunkFrame(
                            opcode: .openAndPrefillChunk,
                            sessionID: sid,
                            tokens: chunkTokens,
                            into: &frame
                        )
                        try broadcastControlFrame(&frame)
                    }
                    var lastOut = 0
                    for tok in chunkTokens {
                        let out = try runner.stepDecodeK0(activeSessions: [(sessionID: sid, tokenID: tok)])
                        lastOut = out[0]
                    }

                    var slotState = ActiveRank0Slot(
                        sessionID: sid,
                        submission: sub,
                        prefillCursor: firstChunkCount,
                        nextDecodeToken: lastOut,
                        generated: [],
                        streamFailed: false
                    )
                    if slotState.prefillCursor >= sub.job.promptTokens.count {
                        // First generated token (`lastOut`) is already produced by terminal prompt token!
                        if try finishOrEmitFirstToken(slot: &slotState) {
                            try closeSlotLockstep(sid, frame: &frame)
                            freeSlots.append(sid)
                            continue
                        }
                    }
                    activeSlots[sid] = slotState
                } catch {
                    try? closeSlotLockstep(sid, frame: &frame)
                    freeSlots.append(sid)
                    sub.complete(.failure(error))
                }
            }

            if activeSlots.isEmpty { continue }

            // 2. Check cooperative per-slot cancellations in lockstep BEFORE running GPU/ring collectives
            let sortedIDs = activeSlots.keys.sorted()
            for sid in sortedIDs {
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

            // 3. Advance one interleaved prefill chunk (at most `8` tokens when decode sessions exist,
            //    or `40` tokens when all active slots are still prefilling)
            let decodeReadyIDs = activeSlots.keys.sorted().filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor >= s.submission.job.promptTokens.count
            }
            let prefillingIDs = activeSlots.keys.sorted().filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor < s.submission.job.promptTokens.count
            }

            if let pfSid = prefillingIDs.first, var pfSlot = activeSlots[pfSid] {
                let maxChunk = decodeReadyIDs.isEmpty ? 40 : 8
                let rem = pfSlot.submission.job.promptTokens.count - pfSlot.prefillCursor
                let take = min(maxChunk, rem)
                let slice = Array(
                    pfSlot.submission.job.promptTokens[pfSlot.prefillCursor..<(pfSlot.prefillCursor + take)]
                )
                do {
                    if useRingControlBroadcast {
                        encodeTokenChunkFrame(
                            opcode: .prefillChunk,
                            sessionID: pfSid,
                            tokens: slice,
                            into: &frame
                        )
                        try broadcastControlFrame(&frame)
                    }
                    var lastTok = pfSlot.nextDecodeToken
                    for tok in slice {
                        let out = try runner.stepDecodeK0(activeSessions: [(sessionID: pfSid, tokenID: tok)])
                        lastTok = out[0]
                    }
                    pfSlot.prefillCursor += take
                    pfSlot.nextDecodeToken = lastTok

                    if pfSlot.prefillCursor >= pfSlot.submission.job.promptTokens.count {
                        if try finishOrEmitFirstToken(slot: &pfSlot) {
                            activeSlots.removeValue(forKey: pfSid)
                            try closeSlotLockstep(pfSid, frame: &frame)
                            freeSlots.append(pfSid)
                        } else {
                            activeSlots[pfSid] = pfSlot
                        }
                    } else {
                        activeSlots[pfSid] = pfSlot
                    }
                } catch {
                    activeSlots.removeValue(forKey: pfSid)
                    try? closeSlotLockstep(pfSid, frame: &frame)
                    freeSlots.append(pfSid)
                    pfSlot.submission.complete(.failure(error))
                }
            }

            // 4. Execute one batched Continuous-16 (`1-Wave` for `S=1..4`, `2-Wave` for `S=5..16`) decode step
            let currentDecodeIDs = activeSlots.keys.sorted().filter { sid in
                guard let s = activeSlots[sid] else { return false }
                return s.prefillCursor >= s.submission.job.promptTokens.count
            }
            guard !currentDecodeIDs.isEmpty else { continue }

            var decodeBatch: [(sessionID: Int, tokenID: Int)] = []
            decodeBatch.reserveCapacity(currentDecodeIDs.count)
            for sid in currentDecodeIDs {
                if let st = activeSlots[sid] {
                    decodeBatch.append((sessionID: sid, tokenID: st.nextDecodeToken))
                }
            }

            do {
                if useRingControlBroadcast {
                    memset(&frame, 0, frame.count * 2)
                    frame[0] = WireOpcode.decodeStepBatch.rawValue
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
                    guard var st = activeSlots[sid] else { continue }
                    let tok = nextTokens[idx]
                    if tok == st.submission.job.eosTokenID {
                        activeSlots.removeValue(forKey: sid)
                        try closeSlotLockstep(sid, frame: &frame)
                        freeSlots.append(sid)
                        st.submission.complete(
                            .success(GenerationOutput(tokens: st.generated, stoppedByEOS: true))
                        )
                        continue
                    }
                    st.generated.append(tok)
                    st.nextDecodeToken = tok
                    if let onToken = st.submission.job.onToken, !st.streamFailed {
                        do {
                            try onToken(tok)
                        } catch {
                            st.streamFailed = true
                        }
                    }
                    if st.generated.count >= st.submission.job.maxTokens {
                        activeSlots.removeValue(forKey: sid)
                        try closeSlotLockstep(sid, frame: &frame)
                        freeSlots.append(sid)
                        st.submission.complete(
                            .success(GenerationOutput(tokens: st.generated, stoppedByEOS: false))
                        )
                    } else {
                        activeSlots[sid] = st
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

    private func finishOrEmitFirstToken(slot: inout ActiveRank0Slot) throws -> Bool {
        let firstTok = slot.nextDecodeToken
        if firstTok == slot.submission.job.eosTokenID {
            slot.submission.complete(
                .success(GenerationOutput(tokens: [], stoppedByEOS: true))
            )
            return true
        }
        slot.generated.append(firstTok)
        if let onToken = slot.submission.job.onToken {
            do {
                try onToken(firstTok)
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

    private func closeSlotLockstep(_ sessionID: Int, frame: inout [UInt16]) throws {
        if useRingControlBroadcast {
            memset(&frame, 0, frame.count * 2)
            frame[0] = WireOpcode.closeSession.rawValue
            frame[1] = UInt16(sessionID)
            try broadcastControlFrame(&frame)
        }
        try runner.closeSession(sessionID)
    }

    private func encodeTokenChunkFrame(
        opcode: WireOpcode,
        sessionID: Int,
        tokens: [Int],
        into frame: inout [UInt16]
    ) {
        precondition(4 + tokens.count * 2 <= frame.count)
        memset(&frame, 0, frame.count * 2)
        frame[0] = opcode.rawValue
        frame[1] = UInt16(sessionID)
        frame[2] = UInt16(tokens.count)
        for (i, tok) in tokens.enumerated() {
            let u32 = UInt32(tok)
            frame[4 + i * 2] = UInt16(truncatingIfNeeded: u32)
            frame[4 + i * 2 + 1] = UInt16(truncatingIfNeeded: u32 >> 16)
        }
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

    private func broadcastControlFrame(_ frame: inout [UInt16]) throws {
        guard useRingControlBroadcast else { return }
        controlSeq &+= 1
        let seq = controlSeq
        try frame.withUnsafeMutableBufferPointer { buf in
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
