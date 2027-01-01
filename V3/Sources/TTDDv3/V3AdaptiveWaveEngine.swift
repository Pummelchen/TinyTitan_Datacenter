import Darwin
import Foundation
import Metal
import MetalBackendV2
import Package

public enum V2AdaptiveWaveMode: String, Equatable, Sendable {
    case singleWave = "1-Wave"
    case dualWave = "2-Wave"
}

public struct V2WavePartition: Equatable, Sendable {
    public let activeSessions: Int
    public let mode: V2AdaptiveWaveMode
    public let waveASessions: Int
    public let waveBSessions: Int
    public let trunkReads: Int
    public let queueCount: Int
    public let ringEventCount: Int
    public let staggerBlocks: Int

    public init(
        activeSessions: Int,
        mode: V2AdaptiveWaveMode,
        waveASessions: Int,
        waveBSessions: Int,
        trunkReads: Int,
        queueCount: Int,
        ringEventCount: Int,
        staggerBlocks: Int
    ) {
        self.activeSessions = activeSessions
        self.mode = mode
        self.waveASessions = waveASessions
        self.waveBSessions = waveBSessions
        self.trunkReads = trunkReads
        self.queueCount = queueCount
        self.ringEventCount = ringEventCount
        self.staggerBlocks = staggerBlocks
    }
}

public enum V2AdaptiveWaveError: Error, Equatable, Sendable {
    case invalidSessionCount(Int)
    case missingWaveB
    case missingArena
    case missingRing
    case missingEmbeddingFile(String)
    case invalidToken(Int)
    case ioFailed(String)
    case ringFailed(Int32)
}

public struct V2EncodedK0Pass: @unchecked Sendable {
    public let partition: V2WavePartition
    public let waveA: V2MacroBlockExecutor.EncodedPassPlan
    public let waveB: V2MacroBlockExecutor.EncodedPassPlan?

    public init(
        partition: V2WavePartition,
        waveA: V2MacroBlockExecutor.EncodedPassPlan,
        waveB: V2MacroBlockExecutor.EncodedPassPlan?
    ) {
        self.partition = partition
        self.waveA = waveA
        self.waveB = waveB
    }
}

public struct V2SwapSnapshot: Equatable, Sendable {
    public let physicalFootprintMiB: Double
    public let swapouts: UInt64
    public let swapins: UInt64

    public init(physicalFootprintMiB: Double, swapouts: UInt64, swapins: UInt64) {
        self.physicalFootprintMiB = physicalFootprintMiB
        self.swapouts = swapouts
        self.swapins = swapins
    }
}

public enum V2CodecProfile: String, Equatable, Sendable {
    case profile0MXFP4 = "Profile 0 (lossless MXFP4)"
    case variantD = "HOBBIT-2D32 variant D"
    case variantG = "2.75 bpw variant G"
    case variantE = "3.0 bpw variant E"
}

public struct V2QualityGateSample: Equatable, Sendable {
    public let tokenID: Int
    public let referenceLogProb: Double
    public let candidateLogProb: Double
    public let referenceGreedyID: Int
    public let candidateGreedyID: Int

    public init(
        tokenID: Int,
        referenceLogProb: Double,
        candidateLogProb: Double,
        referenceGreedyID: Int,
        candidateGreedyID: Int
    ) {
        self.tokenID = tokenID
        self.referenceLogProb = referenceLogProb
        self.candidateLogProb = candidateLogProb
        self.referenceGreedyID = referenceGreedyID
        self.candidateGreedyID = candidateGreedyID
    }
}

public struct V2QualityGateResult: Equatable, Sendable {
    public let sampleCount: Int
    public let referencePerplexity: Double
    public let candidatePerplexity: Double
    public let perplexityDeltaPercent: Double
    public let greedyAgreementPercent: Double
    public let passed: Bool

    public init(
        sampleCount: Int,
        referencePerplexity: Double,
        candidatePerplexity: Double,
        perplexityDeltaPercent: Double,
        greedyAgreementPercent: Double,
        passed: Bool
    ) {
        self.sampleCount = sampleCount
        self.referencePerplexity = referencePerplexity
        self.candidatePerplexity = candidatePerplexity
        self.perplexityDeltaPercent = perplexityDeltaPercent
        self.greedyAgreementPercent = greedyAgreementPercent
        self.passed = passed
    }
}

public enum V2QualityGateError: Error, Equatable, Sendable {
    case invalidHoldoutCount(Int)
    case mismatchedSamples(Int, Int)
    case nonFiniteMetric(String)
}

/// End-to-end quality-gate mathematics.  The runner accepts the two profile
/// outputs for the *same* held-out token sequence; it does not infer quality
/// from proxy codec cosines.
public enum V2QualityGate {
    public static let holdoutTokenCount = 2_048
    public static let maximumPerplexityDeltaPercent = 0.65
    public static let minimumGreedyAgreementPercent = 98.0

    /// Builds one teacher-forced sample from two vocabulary logit rows.  The
    /// target token's log probability and each row's greedy ID are computed
    /// with a stable log-sum-exp; no full vocab copy is required.
    public static func sample(
        tokenID: Int,
        referenceLogits: UnsafePointer<Float>,
        candidateLogits: UnsafePointer<Float>,
        vocabSize: Int
    ) -> V2QualityGateSample {
        precondition(vocabSize > 0 && (0..<vocabSize).contains(tokenID))
        let reference = Self.logSumExpAndArgmax(logits: referenceLogits, count: vocabSize)
        let candidate = Self.logSumExpAndArgmax(logits: candidateLogits, count: vocabSize)
        return V2QualityGateSample(
            tokenID: tokenID,
            referenceLogProb: Double(referenceLogits[tokenID]) - reference.logSumExp,
            candidateLogProb: Double(candidateLogits[tokenID]) - candidate.logSumExp,
            referenceGreedyID: reference.argmax,
            candidateGreedyID: candidate.argmax
        )
    }

    private static func logSumExpAndArgmax(
        logits: UnsafePointer<Float>, count: Int
    ) -> (logSumExp: Double, argmax: Int) {
        var maximum = -Double.infinity
        var argmax = 0
        for index in 0..<count {
            let value = Double(logits[index])
            if index == 0 || value > maximum {
                maximum = value
                argmax = index
            }
        }
        var sum = 0.0
        for index in 0..<count {
            sum += exp(Double(logits[index]) - maximum)
        }
        return (maximum + log(sum), argmax)
    }

    public static func evaluate(
        _ samples: [V2QualityGateSample],
        expectedCount: Int = holdoutTokenCount
    ) throws -> V2QualityGateResult {
        guard expectedCount > 0 else { throw V2QualityGateError.invalidHoldoutCount(expectedCount) }
        guard samples.count == expectedCount else {
            throw V2QualityGateError.mismatchedSamples(expectedCount, samples.count)
        }
        var referenceNLL = 0.0
        var candidateNLL = 0.0
        var agreements = 0
        for sample in samples {
            guard sample.referenceLogProb.isFinite, sample.candidateLogProb.isFinite else {
                throw V2QualityGateError.nonFiniteMetric("log probability")
            }
            referenceNLL -= sample.referenceLogProb
            candidateNLL -= sample.candidateLogProb
            if sample.referenceGreedyID == sample.candidateGreedyID { agreements += 1 }
        }
        let referencePerplexity = exp(referenceNLL / Double(samples.count))
        let candidatePerplexity = exp(candidateNLL / Double(samples.count))
        guard referencePerplexity.isFinite, candidatePerplexity.isFinite,
              referencePerplexity > 0
        else {
            throw V2QualityGateError.nonFiniteMetric("perplexity")
        }
        let delta = (candidatePerplexity - referencePerplexity) / referencePerplexity * 100.0
        let agreement = Double(agreements) / Double(samples.count) * 100.0
        guard delta.isFinite, agreement.isFinite else {
            throw V2QualityGateError.nonFiniteMetric("quality delta")
        }
        return V2QualityGateResult(
            sampleCount: samples.count,
            referencePerplexity: referencePerplexity,
            candidatePerplexity: candidatePerplexity,
            perplexityDeltaPercent: delta,
            greedyAgreementPercent: agreement,
            passed: delta <= maximumPerplexityDeltaPercent &&
                agreement >= minimumGreedyAgreementPercent
        )
    }

    /// Runs the same held-out tokens through Profile 0 and the candidate
    /// profile.  The closures are the engine boundary; tests can use synthetic
    /// logit rows, while hardware qualification supplies the real K=0 engine.
    public static func runHoldout(
        tokens: [Int],
        profile0: ([Int]) throws -> [V2QualityGateSample],
        candidate: ([Int]) throws -> [V2QualityGateSample]
    ) throws -> V2QualityGateResult {
        guard tokens.count == holdoutTokenCount else {
            throw V2QualityGateError.invalidHoldoutCount(tokens.count)
        }
        let reference = try profile0(tokens)
        let candidateSamples = try candidate(tokens)
        guard reference.count == candidateSamples.count else {
            throw V2QualityGateError.mismatchedSamples(reference.count, candidateSamples.count)
        }
        for (expected, actual) in zip(reference, candidateSamples) where expected.tokenID != actual.tokenID {
            throw V2QualityGateError.mismatchedSamples(expected.tokenID, actual.tokenID)
        }
        return try evaluate(zip(reference, candidateSamples).map { ref, candidate in
            V2QualityGateSample(
                tokenID: ref.tokenID,
                referenceLogProb: ref.referenceLogProb,
                candidateLogProb: candidate.candidateLogProb,
                referenceGreedyID: ref.referenceGreedyID,
                candidateGreedyID: candidate.candidateGreedyID
            )
        })
    }
}

/// Adaptive K=0 planning/encoding and the small distributed collectives needed
/// at step entry/readout.  Full model callbacks are supplied by the V2 trunk
/// executor.  Dual-wave queue plans and event pumps are provided, but the
/// two-block hardware stagger and all throughput/quality results remain gates;
/// this type never claims a hardware result by itself.
public final class V2AdaptiveWaveEngine: @unchecked Sendable {
    public let executor: V2MacroBlockExecutor
    public let arena: V2MemoryArena?
    public let rank: Int
    public let embeddingFileURL: URL?
    private let ring: V2PolledRingEngine?
    private let embeddingFD: Int32
    private let embedRowScratch: UnsafeMutablePointer<UInt8>
    private let embedFloatScratch: UnsafeMutablePointer<Float>
    private var embedScratchLock = os_unfair_lock_s()

    public init(
        device: MTLDevice,
        geometry: Mistral5NanoModelGeometry? = nil,
        arena: V2MemoryArena? = nil,
        rank: Int = 0,
        embeddingFileURL: URL? = nil,
        ring: V2PolledRingEngine? = nil
    ) throws {
        guard (0...3).contains(rank) else { throw V2AdaptiveWaveError.invalidToken(rank) }
        self.executor = try V2MacroBlockExecutor(device: device, geometry: geometry)
        self.arena = arena
        self.rank = rank
        self.embeddingFileURL = embeddingFileURL
        self.ring = ring
        if let url = embeddingFileURL, FileManager.default.fileExists(atPath: url.path) {
            let fd = open(url.path, O_RDONLY)
            if fd >= 0 {
                _ = fcntl(fd, F_NOCACHE, 1)
            }
            self.embeddingFD = fd
        } else {
            self.embeddingFD = -1
        }
        self.embedRowScratch = UnsafeMutablePointer<UInt8>.allocate(capacity: V2Constants.q8EmbedRowBytes)
        self.embedFloatScratch = UnsafeMutablePointer<Float>.allocate(capacity: V2Constants.hiddenSize)
    }

    deinit {
        if embeddingFD >= 0 {
            close(embeddingFD)
        }
        embedRowScratch.deallocate()
        embedFloatScratch.deallocate()
    }

    public static func partition(activeSessions: Int) throws -> V2WavePartition {
        guard (1...16).contains(activeSessions) else {
            throw V2AdaptiveWaveError.invalidSessionCount(activeSessions)
        }
        if activeSessions <= 4 {
            return V2WavePartition(
                activeSessions: activeSessions, mode: .singleWave,
                waveASessions: activeSessions, waveBSessions: 0,
                trunkReads: 1, queueCount: 1, ringEventCount: 1, staggerBlocks: 0
            )
        }
        let waveA = activeSessions / 2
        return V2WavePartition(
            activeSessions: activeSessions, mode: .dualWave,
            waveASessions: waveA, waveBSessions: activeSessions - waveA,
            trunkReads: 2, queueCount: 2, ringEventCount: 2, staggerBlocks: 2
        )
    }

    /// Encodes one single-read wave for S=1...4, or two staggered queues for
    /// S=5...16.  No CPU event listener is installed by this method.
    public func encodeK0ForwardPass(
        activeSessions: Int,
        queueA: MTLCommandQueue,
        ringEventA: MTLSharedEvent,
        slotEventA: MTLSharedEvent,
        queueB: MTLCommandQueue? = nil,
        ringEventB: MTLSharedEvent? = nil,
        slotEventB: MTLSharedEvent? = nil,
        initialRingSequenceA: UInt64 = 1,
        initialSlotSequenceA: UInt64 = 1,
        initialRingSequenceB: UInt64 = 1,
        initialSlotSequenceB: UInt64 = 1,
        commitImmediately: Bool = true,
        callbacks: V2MacroBlockExecutor.BlockComputeCallbacks
    ) throws -> V2EncodedK0Pass {
        let partition = try Self.partition(activeSessions: activeSessions)
        let waveA = try executor.encodeForwardPass40Blocks(
            queue: queueA, ringEvent: ringEventA, slotEvent: slotEventA,
            initialRingSeq: initialRingSequenceA, initialSlotSeq: initialSlotSequenceA,
            batchM: partition.waveASessions, commitImmediately: commitImmediately,
            callbacks: callbacks
        )
        if partition.mode == .singleWave {
            return V2EncodedK0Pass(partition: partition, waveA: waveA, waveB: nil)
        }
        guard let queueB, let ringEventB, let slotEventB else {
            throw V2AdaptiveWaveError.missingWaveB
        }
        let waveB = try executor.encodeForwardPass40Blocks(
            queue: queueB, ringEvent: ringEventB, slotEvent: slotEventB,
            initialRingSeq: initialRingSequenceB, initialSlotSeq: initialSlotSequenceB,
            batchM: partition.waveBSessions, commitImmediately: commitImmediately,
            callbacks: callbacks
        )
        return V2EncodedK0Pass(partition: partition, waveA: waveA, waveB: waveB)
    }

    @inline(__always)
    private static func f32ToBF16(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    private static let embedLRUEnabled =
        ProcessInfo.processInfo.environment["TTDD_V3_EMBED_LRU"] != "0"
    private static let embedLRUCapacity: Int = {
        let raw = Int(ProcessInfo.processInfo.environment["TTDD_V3_EMBED_LRU_ROWS"] ?? "") ?? 1024
        return max(16, min(4096, raw))
    }()
    private let embedCacheLock = NSLock()
    private var embedCache: [Int: [UInt16]] = [:]
    private var embedCacheOrder: [Int] = []

    /// Local Top-16K lookup is ring-free.  A rare token is read only by its
    /// owning rank and then broadcast through the raw-L2 ring by all ranks.
    /// Returns the number of ring operations performed by this rank (0 or 1).
    @discardableResult
    public func resolveEmbeddingBF16(
        tokenID: Int,
        output: UnsafeMutablePointer<UInt16>,
        ringSequence: UInt32
    ) throws -> Int {
        guard (0..<262_144).contains(tokenID) else {
            throw V2AdaptiveWaveError.invalidToken(tokenID)
        }
        if Self.embedLRUEnabled {
            embedCacheLock.lock()
            if let cached = embedCache[tokenID] {
                cached.withUnsafeBufferPointer { buf in
                    guard let base = buf.baseAddress else { return }
                    memcpy(output, base, V2Constants.hiddenSize * MemoryLayout<UInt16>.size)
                }
                embedCacheLock.unlock()
                return 0
            }
            embedCacheLock.unlock()
        }
        if tokenID < V2Constants.top16KEmbedRows {
            guard let arena else { throw V2AdaptiveWaveError.missingArena }
            os_unfair_lock_lock(&embedScratchLock)
            arena.dequantizeTop16KEmbedding(tokenID: tokenID, into: embedFloatScratch)
            for column in 0..<V2Constants.hiddenSize {
                output[column] = Self.f32ToBF16(embedFloatScratch[column])
            }
            os_unfair_lock_unlock(&embedScratchLock)
            cacheEmbeddingRow(tokenID: tokenID, output: output)
            return 0
        }
        guard let ring, let embeddingFileURL else {
            throw V2AdaptiveWaveError.missingRing
        }
        let owner = tokenID >> 16
        guard (0...3).contains(owner) else { throw V2AdaptiveWaveError.invalidToken(tokenID) }
        if rank == owner {
            let row = tokenID & 65_535
            let fd: Int32
            let closeAfter: Bool
            if embeddingFD >= 0 {
                fd = embeddingFD
                closeAfter = false
            } else {
                fd = open(embeddingFileURL.path, O_RDONLY)
                guard fd >= 0 else {
                    throw V2AdaptiveWaveError.ioFailed("open(\(embeddingFileURL.path)) errno=\(errno)")
                }
                _ = fcntl(fd, F_NOCACHE, 1)
                closeAfter = true
            }
            defer { if closeAfter { close(fd) } }
            os_unfair_lock_lock(&embedScratchLock)
            defer { os_unfair_lock_unlock(&embedScratchLock) }
            var done = 0
            while done < V2Constants.q8EmbedRowBytes {
                let count = pread(
                    fd, embedRowScratch.advanced(by: done), V2Constants.q8EmbedRowBytes - done,
                    off_t(UInt64(row) * UInt64(V2Constants.q8EmbedRowBytes) + UInt64(done))
                )
                guard count > 0 else {
                    throw V2AdaptiveWaveError.ioFailed("short embedding pread at row \(row)")
                }
                done += count
            }
            Q8G32Codec.dequantizeContiguousRow(
                src: embedRowScratch, cols: V2Constants.hiddenSize, into: embedFloatScratch
            )
            for column in 0..<V2Constants.hiddenSize {
                output[column] = Self.f32ToBF16(embedFloatScratch[column])
            }
        }
        try ring.broadcastBF16(
            ptr: output, count: V2Constants.hiddenSize,
            seq: ringSequence, ownerRank: UInt8(owner)
        )
        cacheEmbeddingRow(tokenID: tokenID, output: output)
        return 1
    }

    private func cacheEmbeddingRow(tokenID: Int, output: UnsafePointer<UInt16>) {
        guard Self.embedLRUEnabled else { return }
        let row = Array(UnsafeBufferPointer(start: output, count: V2Constants.hiddenSize))
        embedCacheLock.lock()
        if embedCache[tokenID] == nil {
            embedCache[tokenID] = row
            embedCacheOrder.append(tokenID)
            if embedCacheOrder.count > Self.embedLRUCapacity {
                let evicted = embedCacheOrder.removeFirst()
                embedCache.removeValue(forKey: evicted)
            }
        }
        embedCacheLock.unlock()
    }

    public static func localGreedyLogits(
        logits: UnsafePointer<Float>, count: Int, rank: Int
    ) -> (maxLogit: Float, globalArgmax: UInt32) {
        precondition(count > 0 && (0...3).contains(rank))
        var maximum = logits[0]
        var localArgmax = 0
        for index in 1..<count where logits[index] > maximum {
            maximum = logits[index]
            localArgmax = index
        }
        return (maximum, UInt32(rank * 65_536 + localArgmax))
    }

    /// K=0 greedy distributed `lm_head`; stochastic min_p top-64/LSE exchange
    /// is deliberately not represented as implemented by this K=0 gate.
    public func distributedGreedyLMHead(
        localLogits: UnsafePointer<Float>, count: Int = V2Constants.vocabShardRows,
        sequence: UInt32
    ) throws -> (maxLogit: Float, globalArgmax: UInt32) {
        guard let ring else { throw V2AdaptiveWaveError.missingRing }
        let local = Self.localGreedyLogits(logits: localLogits, count: count, rank: rank)
        do {
            return try ring.greedyArgmax(
                localMaxLogit: local.maxLogit,
                localGlobalArgmax: local.globalArgmax,
                seq: sequence
            )
        } catch let error as V2PolledRingError {
            if case .ringFailed(let status) = error {
                throw V2AdaptiveWaveError.ringFailed(status)
            }
            throw error
        }
    }

    /// Drives one encoded plan's ring barriers in order.  The buffer provider
    /// maps each barrier to its shared BF16 partial-sum storage; no
    /// `waitUntilCompleted` or event-listener callback is used.
    @discardableResult
    public func pumpRingBarriers(
        plan: V2MacroBlockExecutor.EncodedPassPlan,
        event: MTLSharedEvent,
        ringEngine: V2PolledRingEngine,
        bufferFor: (V2MacroBlockExecutor.BarrierEventRecord) -> UnsafeMutablePointer<UInt16>,
        onCompleted: ((Int) -> Void)? = nil
    ) -> Int {
        for (idx, barrier) in plan.ringBarriers.enumerated() {
            ringEngine.pollAndAllReduceBF16(
                event: event, waitVal: barrier.signalValue,
                ptr: bufferFor(barrier), count: barrier.bf16ElementCount,
                seq: UInt32(truncatingIfNeeded: barrier.signalValue)
            )
            onCompleted?(idx)
        }
        return plan.ringBarriers.count
    }

    /// Drives the early gateReady -> slotsReady handshakes in order.
    /// `resolve` performs ONLY the urgent exact-slot cache/DMA work BEFORE the release store wakes Metal;
    /// optional `postSignal` (e.g. 3-layer AMX lookahead prefetch) runs AFTER `event.signaledValue = waitVal + 1`
    /// while the GPU is already executing `encodeMoERoutedExperts` + `AllReduce` + `SharedExperts` (`0` GPU stall!).
    @discardableResult
    public func pumpSlotHandshakes(
        plan: V2MacroBlockExecutor.EncodedPassPlan,
        event: MTLSharedEvent,
        ringEngine: V2PolledRingEngine,
        resolve: (V2MacroBlockExecutor.SlotHandshakeRecord) -> Void,
        postSignal: ((V2MacroBlockExecutor.SlotHandshakeRecord) -> Void)? = nil,
        onTiming: ((Double, Double) -> Void)? = nil
    ) -> Int {
        for handshake in plan.slotHandshakes {
            ringEngine.pollAndResolveEvent(
                event: event, waitVal: handshake.signalValue,
                resolve: { resolve(handshake) }
            )
            onTiming?(
                ringEngine.lastSlotPollWaitMicroseconds,
                ringEngine.lastSlotResolveMicroseconds
            )
            postSignal?(handshake)
        }
        return plan.slotHandshakes.count
    }

    /// Multiplexes two encoded waves on one P-Core 1 in deterministic lockstep order across all 4 ranks!
    /// Why deterministic `2`-block-staggered round-robin (`A[0..3], B[0..3], A[4..7], B[4..7], ...`) is mandatory:
    /// `pollEitherAndAllReduceBF16` depends on local GPU `MTLSharedEvent` race timing — if Rank 0 sees `eventA` ready 1 us
    /// before `eventB` while Rank 2 sees `eventB` ready 1 us before `eventA`, Rank 0 enters `allreduce(seqA)` while Rank 2
    /// enters `allreduce(seqB)` and deadlocks! Stepping in deterministic 4-barrier (`~2`-block) alternating chunks gives full
    /// GPU Queue-A / Queue-B overlap (`Wave B` runs on GPU while `Wave A` is on the TB4 ring, and vice versa) with `100%`
    /// 4-rank collective sequence determinism (`seqB` offset by `0x4000_0000` so Wave-A and Wave-B sequence numbers never collide!).
    public func pumpDualRingBarriers(
        planA: V2MacroBlockExecutor.EncodedPassPlan,
        eventA: MTLSharedEvent,
        planB: V2MacroBlockExecutor.EncodedPassPlan,
        eventB: MTLSharedEvent,
        ringEngine: V2PolledRingEngine,
        bufferA: (V2MacroBlockExecutor.BarrierEventRecord) -> UnsafeMutablePointer<UInt16>,
        bufferB: (V2MacroBlockExecutor.BarrierEventRecord) -> UnsafeMutablePointer<UInt16>,
        onCompletedA: ((Int) -> Void)? = nil,
        onCompletedB: ((Int) -> Void)? = nil
    ) {
        let staggerChunk = 4 // ~2 transformer blocks per stagger slice
        var indexA = 0
        var indexB = 0
        // Give Wave A a 4-barrier (~2-block) head start so Wave B's GPU compute overlaps Wave A's ring traffic!
        let headStartA = min(staggerChunk, planA.ringBarriers.count)
        while indexA < headStartA {
            let a = planA.ringBarriers[indexA]
            ringEngine.pollAndAllReduceBF16(
                event: eventA, waitVal: a.signalValue, ptr: bufferA(a),
                count: a.bf16ElementCount, seq: UInt32(truncatingIfNeeded: a.signalValue)
            )
            onCompletedA?(indexA)
            indexA += 1
        }
        while indexA < planA.ringBarriers.count || indexB < planB.ringBarriers.count {
            let endB = min(indexB + staggerChunk, planB.ringBarriers.count)
            while indexB < endB {
                let b = planB.ringBarriers[indexB]
                let seqB = 0x4000_0000 | (UInt32(truncatingIfNeeded: b.signalValue) & 0x3FFF_FFFF)
                ringEngine.pollAndAllReduceBF16(
                    event: eventB, waitVal: b.signalValue, ptr: bufferB(b),
                    count: b.bf16ElementCount, seq: seqB
                )
                onCompletedB?(indexB)
                indexB += 1
            }
            let endA = min(indexA + staggerChunk, planA.ringBarriers.count)
            while indexA < endA {
                let a = planA.ringBarriers[indexA]
                ringEngine.pollAndAllReduceBF16(
                    event: eventA, waitVal: a.signalValue, ptr: bufferA(a),
                    count: a.bf16ElementCount, seq: UInt32(truncatingIfNeeded: a.signalValue)
                )
                onCompletedA?(indexA)
                indexA += 1
            }
        }
    }

    public static func swapSnapshot() -> V2SwapSnapshot {
        let footprint = V2MemoryArena.readFootprintAndSwap()
        return V2SwapSnapshot(
            physicalFootprintMiB: footprint.physFootprintMiB,
            swapouts: footprint.swapouts, swapins: footprint.swapins
        )
    }

    /// Signed delta avoids hiding a counter reset as a zero-swap pass.
    public static func swapoutsDelta(before: V2SwapSnapshot, after: V2SwapSnapshot) -> Int64 {
        Int64(after.swapouts) - Int64(before.swapouts)
    }
}
