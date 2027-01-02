import Accelerate
import Core
import Darwin
import Foundation
import MetalBackend
import Package
import Runtime
import Synchronization
import TB4NetC

private enum NanoAMXC99SumSq {
    static func sumSquares3072(_ ptr: UnsafePointer<Float>) -> Float {
        var sumSq: Float = 0
        vDSP_svesq(ptr, 1, &sumSq, vDSP_Length(3_072))
        return sumSq
    }
}

/// Co-scheduled Apple M2 CPU NEON/Accelerate speculative router lookahead engine (`Phase 1A Milestone S2.1` & `S3.2`).
///
/// Offloads `L+1` (and optional `L+2`) speculative wide-read RMSNorm + `[512 x 3072]` BF16 router `mlp.gate`
/// dot-products from Metal's secondary `specCommandQueue` onto a persistent P-core worker (`affinityTag: 4`),
/// running 100% asynchronously during `attnAllReduce` + `hitCB` with:
/// - **Zero** `MTLCommandBuffer` submissions or AGX command-processor / L2 contention on `specCommandQueue`
/// - **Zero** `waitCompletionTicketFast(asyncSpecTicket)` main-thread GPU stalls after `attnAllReduce`
/// - **Zero** extra weight memory (reads BF16 `mlp.gate` + `readLogit` + `normWeight` directly from `NanoTrunkSlab.buffer`!)
/// - Full activation counters (`decodeDispatches`, `prefillDispatches`, `skippedBusy`) for paired A/B verification.
public final class NanoAMXSpeculativeRouter: @unchecked Sendable {
    public struct ProbeSpec: Sendable {
        public let targetBlockNumber: Int
        public let readLogitOffset: Int
        public let normWeightOffset: Int
        public let gateWeightOffset: Int
        public let biases: [Float]
        public let scanCount: Int
        public let maxPrefetch: Int
        public let maxInFlightCap: Int?

        public init(
            targetBlockNumber: Int,
            readLogitOffset: Int,
            normWeightOffset: Int,
            gateWeightOffset: Int,
            biases: [Float],
            scanCount: Int,
            maxPrefetch: Int,
            maxInFlightCap: Int? = nil
        ) {
            self.targetBlockNumber = targetBlockNumber
            self.readLogitOffset = readLogitOffset
            self.normWeightOffset = normWeightOffset
            self.gateWeightOffset = gateWeightOffset
            self.biases = biases
            self.scanCount = scanCount
            self.maxPrefetch = maxPrefetch
            self.maxInFlightCap = maxInFlightCap
        }
    }

    private static let hidden = Mistral5NanoModelGeometry.hiddenSize // 3,072
    private static let expertCount = Mistral5NanoModelGeometry.routedExperts // 512
    private static let wideElements = 3 * Mistral5NanoModelGeometry.hiddenSize // 9,216 BF16 = 18,432 B

    private let worker: PinnedSerialWorker
    private let trunkBase: UnsafeRawPointer
    private let eps: Float
    private weak var experts: NanoExpertResidency?

    /// Double-buffered `18 KiB` wide-stream snapshot (`< 200 ns` `memcpy` on caller thread before `wideStreamsBuf` is mutated).
    private let snapshotBuf: UnsafeMutablePointer<UInt16>
    private let normedF32: UnsafeMutablePointer<Float>
    private let rowF32: UnsafeMutablePointer<Float>
    private let logitsF32: UnsafeMutablePointer<Float>
    private let prefillWideBuf: UnsafeMutablePointer<UInt16>
    private let prefillMaxSamples = 16

    private let busyFlag = Atomic<Bool>(false)
    private let decodeDispatchCounter = Atomic<UInt64>(0)
    private let prefillDispatchCounter = Atomic<UInt64>(0)
    private let skippedBusyCounter = Atomic<UInt64>(0)

    public init(
        rank: Int,
        trunkBase: UnsafeRawPointer,
        experts: NanoExpertResidency,
        eps: Float = Float(Mistral5NanoModelGeometry.rmsNormEps)
    ) {
        self.worker = PinnedSerialWorker(
            label: "ttdd.nano.r\(rank).amx-spec",
            affinityTag: 4,
            spinMicroseconds: 40
        )
        self.trunkBase = trunkBase
        self.experts = experts
        self.eps = eps
        self.snapshotBuf = UnsafeMutablePointer<UInt16>.allocate(capacity: Self.wideElements)
        self.normedF32 = UnsafeMutablePointer<Float>.allocate(capacity: Self.hidden)
        self.rowF32 = UnsafeMutablePointer<Float>.allocate(capacity: Self.hidden)
        self.logitsF32 = UnsafeMutablePointer<Float>.allocate(capacity: Self.expertCount)
        self.prefillWideBuf = UnsafeMutablePointer<UInt16>.allocate(
            capacity: prefillMaxSamples * Self.wideElements
        )
    }

    deinit {
        worker.shutdown()
        snapshotBuf.deallocate()
        normedF32.deallocate()
        rowF32.deallocate()
        logitsF32.deallocate()
        prefillWideBuf.deallocate()
    }

    public var decodeDispatches: UInt64 { decodeDispatchCounter.load(ordering: .relaxed) }
    public var prefillDispatches: UInt64 { prefillDispatchCounter.load(ordering: .relaxed) }
    public var skippedBusy: UInt64 { skippedBusyCounter.load(ordering: .relaxed) }

    public func resetTelemetry() {
        decodeDispatchCounter.store(0, ordering: .relaxed)
        prefillDispatchCounter.store(0, ordering: .relaxed)
        skippedBusyCounter.store(0, ordering: .relaxed)
    }

    /// Snapshots `18,432` bytes (`3 x 3072` BF16) from `wideStreamsPtr` in `< 200 ns` and dispatches
    /// `primary` (and optional `secondary`) router evaluations onto `affinityTag: 4` with zero GPU wait!
    public func submitDecodeLookahead(
        wideStreamsPtr: UnsafeRawPointer,
        primary: ProbeSpec,
        secondary: ProbeSpec? = nil
    ) {
        let exchanged = busyFlag.compareExchange(
            expected: false,
            desired: true,
            ordering: .acquiringAndReleasing
        )
        guard exchanged.exchanged else {
            skippedBusyCounter.wrappingAdd(1, ordering: .relaxed)
            return
        }
        memcpy(snapshotBuf, wideStreamsPtr, Self.wideElements * 2)
        decodeDispatchCounter.wrappingAdd(1, ordering: .relaxed)
        worker.async { [weak self] in
            guard let self else { return }
            defer { self.busyFlag.store(false, ordering: .releasing) }
            self.evaluateSingleProbe(widePtr: UnsafePointer(self.snapshotBuf), probe: primary)
            if let secondary {
                self.evaluateSingleProbe(widePtr: UnsafePointer(self.snapshotBuf), probe: secondary)
            }
        }
    }

    /// Cross-block prefill lookahead (`Phase 1A Milestone S3.2`):
    /// Samples up to `16` evenly strided tokens from block `L`'s `wideStreamsPtr` (`[tokenCount, 3, 3072]` BF16),
    /// evaluates block `L+1`'s `[512 x 3072]` BF16 router on `affinityTag: 4` concurrently with block `L`'s GPU
    /// attention + MoE GEMMs, and enqueues LBA-sorted (`fileOffset`-ascending) `PrefetchStagingPool` `F_NOCACHE`
    /// reads for predicted cold experts before block `L+1` begins!
    public func submitPrefillCrossBlockLookahead(
        wideStreamsPtr: UnsafeRawPointer,
        tokenCount: Int,
        nextProbe: ProbeSpec,
        secondProbe: ProbeSpec? = nil
    ) {
        guard tokenCount >= 1 else { return }
        let exchanged = busyFlag.compareExchange(
            expected: false,
            desired: true,
            ordering: .acquiringAndReleasing
        )
        guard exchanged.exchanged else {
            skippedBusyCounter.wrappingAdd(1, ordering: .relaxed)
            return
        }
        let sampleCount = min(prefillMaxSamples, tokenCount)
        let strideTokens = max(1, tokenCount / sampleCount)
        let wideBytesPerToken = Self.wideElements * 2
        var copied = 0
        var tok = 0
        while copied < sampleCount && tok < tokenCount {
            memcpy(
                prefillWideBuf.advanced(by: copied * Self.wideElements),
                wideStreamsPtr.advanced(by: tok * wideBytesPerToken),
                wideBytesPerToken
            )
            copied += 1
            tok += strideTokens
        }
        let actualSamples = copied
        prefillDispatchCounter.wrappingAdd(1, ordering: .relaxed)
        worker.async { [weak self] in
            guard let self else { return }
            defer { self.busyFlag.store(false, ordering: .releasing) }
            self.evaluatePrefillSamples(sampleCount: actualSamples, probe: nextProbe)
            if let secondProbe {
                self.evaluatePrefillSamples(sampleCount: actualSamples, probe: secondProbe)
            }
        }
    }

    /// Pure-function verification helper used by unit tests to assert exact parity against Metal `wideRead` + `BF16GEMV`.
    public static func computeRouterLogitsForTest(
        wideStreamsBF16: UnsafePointer<UInt16>,
        readLogitBF16: UnsafePointer<UInt16>,
        normWeightBF16: UnsafePointer<UInt16>,
        gateWeightBF16: UnsafePointer<UInt16>,
        eps: Float,
        normedScratch: UnsafeMutablePointer<Float>,
        rowScratch: UnsafeMutablePointer<Float>,
        logitsOut: UnsafeMutablePointer<Float>
    ) {
        computeWideReadNormF32(
            widePtr: wideStreamsBF16,
            readLogitPtr: readLogitBF16,
            normWeightPtr: normWeightBF16,
            eps: eps,
            outF32: normedScratch
        )
        computeBF16GateMatvec(
            gateBF16: gateWeightBF16,
            xF32: normedScratch,
            rowScratch: rowScratch,
            outLogits: logitsOut
        )
    }

    /// Reference pure-Swift pathway preserved for `0`-ULP parity verification against C99 NEON (`V3-IDEA-69`).
    public static func computeRouterLogitsSwiftReferenceForTest(
        wideStreamsBF16: UnsafePointer<UInt16>,
        readLogitBF16: UnsafePointer<UInt16>,
        normWeightBF16: UnsafePointer<UInt16>,
        gateWeightBF16: UnsafePointer<UInt16>,
        eps: Float,
        normedScratch: UnsafeMutablePointer<Float>,
        rowScratch: UnsafeMutablePointer<Float>,
        logitsOut: UnsafeMutablePointer<Float>
    ) {
        computeWideReadNormF32SwiftReference(
            widePtr: wideStreamsBF16,
            readLogitPtr: readLogitBF16,
            normWeightPtr: normWeightBF16,
            eps: eps,
            outF32: normedScratch
        )
        computeBF16GateMatvecSwiftReference(
            gateBF16: gateWeightBF16,
            xF32: normedScratch,
            rowScratch: rowScratch,
            outLogits: logitsOut
        )
    }

    @inline(__always)
    private static var useC99Kernels: Bool {
        Mistral5NanoRouterCPU.useC99Kernels
    }

    @inline(__always)
    private static func roundBF16F32(_ value: Float) -> Float {
        BF16.toFloat(BF16.fromFloat(value))
    }

    private static func computeWideReadNormF32(
        widePtr: UnsafePointer<UInt16>,
        readLogitPtr: UnsafePointer<UInt16>,
        normWeightPtr: UnsafePointer<UInt16>,
        eps: Float,
        outF32: UnsafeMutablePointer<Float>
    ) {
        if useC99Kernels {
            ttdd_nano_wide_mix_f32(widePtr, readLogitPtr, outF32)
            let sumSq = NanoAMXC99SumSq.sumSquares3072(UnsafePointer(outF32))
            let inv = 1.0 / (sumSq / Float(hidden) + eps).squareRoot()
            ttdd_nano_rmsnorm_scale_bf16_inplace(outF32, normWeightPtr, inv)
            return
        }
        computeWideReadNormF32SwiftReference(
            widePtr: widePtr,
            readLogitPtr: readLogitPtr,
            normWeightPtr: normWeightPtr,
            eps: eps,
            outF32: outF32
        )
    }

    private static func computeWideReadNormF32SwiftReference(
        widePtr: UnsafePointer<UInt16>,
        readLogitPtr: UnsafePointer<UInt16>,
        normWeightPtr: UnsafePointer<UInt16>,
        eps: Float,
        outF32: UnsafeMutablePointer<Float>
    ) {
        let l0 = BF16.toFloat(readLogitPtr[0])
        let l1 = BF16.toFloat(readLogitPtr[1])
        let l2 = BF16.toFloat(readLogitPtr[2])
        let f0 = roundBF16F32(1.0 / (1.0 + exp(-l0)))
        let f1 = roundBF16F32(1.0 / (1.0 + exp(-l1)))
        let f2 = roundBF16F32(1.0 / (1.0 + exp(-l2)))

        let s0 = widePtr
        let s1 = widePtr.advanced(by: hidden)
        let s2 = widePtr.advanced(by: 2 * hidden)
        for col in 0..<hidden {
            var mix = f0 * BF16.toFloat(s0[col])
            mix += f1 * BF16.toFloat(s1[col])
            mix += f2 * BF16.toFloat(s2[col])
            outF32[col] = roundBF16F32(mix)
        }
        var sumSq: Float = 0
        vDSP_svesq(outF32, 1, &sumSq, vDSP_Length(hidden))
        let inv = 1.0 / (sumSq / Float(hidden) + eps).squareRoot()
        for col in 0..<hidden {
            let w = BF16.toFloat(normWeightPtr[col])
            outF32[col] = roundBF16F32(outF32[col] * inv * w)
        }
    }

    private static func computeBF16GateMatvec(
        gateBF16: UnsafePointer<UInt16>,
        xF32: UnsafePointer<Float>,
        rowScratch: UnsafeMutablePointer<Float>,
        outLogits: UnsafeMutablePointer<Float>
    ) {
        if useC99Kernels {
            _ = rowScratch
            ttdd_nano_bf16_gate512_f32(gateBF16, xF32, outLogits)
            return
        }
        computeBF16GateMatvecSwiftReference(
            gateBF16: gateBF16,
            xF32: xF32,
            rowScratch: rowScratch,
            outLogits: outLogits
        )
    }

    private static func computeBF16GateMatvecSwiftReference(
        gateBF16: UnsafePointer<UInt16>,
        xF32: UnsafePointer<Float>,
        rowScratch: UnsafeMutablePointer<Float>,
        outLogits: UnsafeMutablePointer<Float>
    ) {
        // Fast NEON SIMD4x2 BF16->FP32 dot product + Accelerate `vDSP_dotpr` over `[512 x 3072]` (`3.0 MiB` in unified L2/SLC):
        let x4 = UnsafeRawPointer(xF32).assumingMemoryBound(to: SIMD4<Float>.self)
        let vecCount = hidden / 4 // 768 x SIMD4<Float>
        for row in 0..<expertCount {
            let wRowU64 = UnsafeRawPointer(gateBF16.advanced(by: row * hidden))
                .assumingMemoryBound(to: UInt64.self)
            var acc0 = SIMD4<Float>.zero
            var acc1 = SIMD4<Float>.zero
            var v = 0
            while v + 1 < vecCount {
                let bitsA = wRowU64[v]
                let wA = SIMD4<Float>(
                    Float(bitPattern: UInt32(truncatingIfNeeded: bitsA & 0xFFFF) << 16),
                    Float(bitPattern: UInt32(truncatingIfNeeded: bitsA & 0xFFFF_0000)),
                    Float(bitPattern: UInt32(truncatingIfNeeded: (bitsA >> 32) & 0xFFFF) << 16),
                    Float(bitPattern: UInt32(truncatingIfNeeded: (bitsA >> 32) & 0xFFFF_0000))
                )
                acc0.addProduct(wA, x4[v])

                let bitsB = wRowU64[v + 1]
                let wB = SIMD4<Float>(
                    Float(bitPattern: UInt32(truncatingIfNeeded: bitsB & 0xFFFF) << 16),
                    Float(bitPattern: UInt32(truncatingIfNeeded: bitsB & 0xFFFF_0000)),
                    Float(bitPattern: UInt32(truncatingIfNeeded: (bitsB >> 32) & 0xFFFF) << 16),
                    Float(bitPattern: UInt32(truncatingIfNeeded: (bitsB >> 32) & 0xFFFF_0000))
                )
                acc1.addProduct(wB, x4[v + 1])
                v += 2
            }
            _ = rowScratch
            let sum4 = acc0 + acc1
            outLogits[row] = (sum4[0] + sum4[1]) + (sum4[2] + sum4[3])
        }
    }

    private func evaluateSingleProbe(widePtr: UnsafePointer<UInt16>, probe: ProbeSpec) {
        guard let experts else { return }
        let readLogitPtr = trunkBase.advanced(by: probe.readLogitOffset).assumingMemoryBound(to: UInt16.self)
        let normWeightPtr = trunkBase.advanced(by: probe.normWeightOffset).assumingMemoryBound(to: UInt16.self)
        let gatePtr = trunkBase.advanced(by: probe.gateWeightOffset).assumingMemoryBound(to: UInt16.self)

        Self.computeWideReadNormF32(
            widePtr: widePtr,
            readLogitPtr: readLogitPtr,
            normWeightPtr: normWeightPtr,
            eps: eps,
            outF32: normedF32
        )
        Self.computeBF16GateMatvec(
            gateBF16: gatePtr,
            xF32: UnsafePointer(normedF32),
            rowScratch: rowF32,
            outLogits: logitsF32
        )
        let topIDs = Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
            logitsPtr: UnsafePointer(logitsF32),
            biases: probe.biases,
            count: probe.scanCount
        )
        experts.enqueueLookaheadPrefetch(
            targetBlock: probe.targetBlockNumber,
            predictedIDs: topIDs,
            maxCount: probe.maxPrefetch,
            maxInFlightCap: probe.maxInFlightCap
        )
    }

    private func evaluatePrefillSamples(sampleCount: Int, probe: ProbeSpec) {
        guard let experts, sampleCount > 0 else { return }
        let readLogitPtr = trunkBase.advanced(by: probe.readLogitOffset).assumingMemoryBound(to: UInt16.self)
        let normWeightPtr = trunkBase.advanced(by: probe.normWeightOffset).assumingMemoryBound(to: UInt16.self)
        let gatePtr = trunkBase.advanced(by: probe.gateWeightOffset).assumingMemoryBound(to: UInt16.self)

        var freq = [Int](repeating: 0, count: Self.expertCount)
        for s in 0..<sampleCount {
            let wPtr = UnsafePointer(prefillWideBuf.advanced(by: s * Self.wideElements))
            Self.computeWideReadNormF32(
                widePtr: wPtr,
                readLogitPtr: readLogitPtr,
                normWeightPtr: normWeightPtr,
                eps: eps,
                outF32: normedF32
            )
            Self.computeBF16GateMatvec(
                gateBF16: gatePtr,
                xF32: UnsafePointer(normedF32),
                rowScratch: rowF32,
                outLogits: logitsF32
            )
            let perSampleScan = max(10, min(16, probe.scanCount))
            let topK = Mistral5NanoRouterCPU.topCandidateIDsFromPointer(
                logitsPtr: UnsafePointer(logitsF32),
                biases: probe.biases,
                count: perSampleScan
            )
            for (rankIdx, eid) in topK.enumerated() where eid >= 0 && eid < Self.expertCount {
                freq[eid] &+= max(1, (perSampleScan + 2) - rankIdx)
            }
        }
        var candidates: [(eid: Int, score: Int)] = []
        candidates.reserveCapacity(64)
        for eid in 0..<Self.expertCount where freq[eid] > 0 {
            candidates.append((eid, freq[eid]))
        }
        candidates.sort {
            if $0.score != $1.score { return $0.score > $1.score }
            return $0.eid < $1.eid
        }
        // Pass probability-ranked candidates so `enqueueLookaheadPrefetch` selects the top `maxCount`
        // actual cold misses first and then sorts those selected misses by monotonic LBA `fileOffset`!
        let rankedIDs = candidates.map(\.eid)
        experts.enqueueLookaheadPrefetch(
            targetBlock: probe.targetBlockNumber,
            predictedIDs: rankedIDs,
            maxCount: min(NanoExpertResidency.prefetchExtraSlots, max(probe.maxPrefetch, 8)),
            maxInFlightCap: min(NanoExpertResidency.prefetchExtraSlots, max(probe.maxInFlightCap ?? 16, 16))
        )
    }
}
