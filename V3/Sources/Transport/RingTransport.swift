import Accelerate
import Foundation
import Core
import Synchronization

/// Uniform Bidirectional 2-Hop Ring transport for Plan V3 (M1-3).
///
/// Uses dedicated high-priority `DispatchQueue`s (never Swift cooperative-pool actors)
/// and preallocated 64-byte-aligned scratch buffers for zero per-token allocation.
public final class BidirectionalRingTransport: @unchecked Sendable {
    public static let traceEnabled = ProcessInfo.processInfo.environment["TTDD_RING_TRACE"] != nil
    private static let useFP32WireEnv = ProcessInfo.processInfo.environment["TTDD_RING_FP32"] == "1"
    private static let unidirectionalRing =
        ProcessInfo.processInfo.environment["TTDD_RING_UNIDIRECTIONAL"] == "1"
    private static let parallelInitialSend =
        ProcessInfo.processInfo.environment["TTDD_RING_PARALLEL_INITIAL"] == "1"
    private static var useFP16WireAnyCount: Bool {
        guard let value = getenv("TTDD_RING_FP16_ANY") else { return false }
        return String(cString: value) == "1"
    }
    private static let syncInlineEnabled = ProcessInfo.processInfo.environment["TTDD_SYNC_RING"] != "0"
    public var sliceLargeInlineAllGather: Bool = true
    public static func trace(_ message: String) {
        FileHandle.standardError.write(Data("RINGTRACE \(message)\n".utf8))
    }

    public let rank: Rank
    public let clusterDigest: Digest
    public let digestPrefix: UInt64
    public let maxPayloadBytes: Int

    private let sockNext: any FrameChannel
    private let sockPrev: any FrameChannel
    private let closed = Mutex(false)

    private let phaseTimingEnabled =
        ProcessInfo.processInfo.environment["TTDD_RING_PHASE_TIMING"] == "1"
    private var phaseSamples: [String: [UInt64]] = [:]
    public static let pinnedWorkersEnabled =
        ProcessInfo.processInfo.environment["TTDD_RING_PTHREAD_WORKERS"] != "0"
    private static let workerSpinMicroseconds: UInt64 = {
        guard let raw = ProcessInfo.processInfo.environment["TTDD_RING_WORKER_SPIN_US"],
            let parsed = UInt64(raw)
        else { return 250 }
        return parsed
    }()
    private let qSendNext: DispatchQueue
    private let qSendPrev: DispatchQueue
    private let qRecvNext: DispatchQueue
    private let wSendNext: PinnedSerialWorker?
    private let wSendPrev: PinnedSerialWorker?
    private let wRecvNext: PinnedSerialWorker?

    private let bPrev: UnsafeMutableRawPointer
    private let bNext: UnsafeMutableRawPointer
    private let bOpp: UnsafeMutableRawPointer
    private let bLocalFP16: UnsafeMutablePointer<Float16>
    private let bAcc0: UnsafeMutablePointer<Float>
    private let bAcc1: UnsafeMutablePointer<Float>
    private let bPrevB: UnsafeMutableRawPointer
    private let bNextB: UnsafeMutableRawPointer
    private let bOppB: UnsafeMutableRawPointer
    private let bLocalFP16B: UnsafeMutablePointer<Float16>
    private let bAcc2: UnsafeMutablePointer<Float>
    private let bAcc3: UnsafeMutablePointer<Float>
    private var sequenceID: UInt64 = 1
    private let useFP32Wire: Bool
    private static let inlinePayloadLimit = 8_832 - WireFrameHeader.byteCount
    private static let stripedRelayFlag: UInt8 = 1
    private var stripedRelayNegotiated = false

    public init(
        rank: Rank,
        clusterDigest: Digest,
        sockNext: any FrameChannel,
        sockPrev: any FrameChannel,
        maxPayloadBytes: Int,
        forceFP32Wire: Bool = false
    ) {
        self.rank = rank
        self.clusterDigest = clusterDigest
        self.digestPrefix = WireFrameHeader.digestPrefix(from: clusterDigest)
        self.sockNext = sockNext
        self.sockPrev = sockPrev
        self.maxPayloadBytes = maxPayloadBytes
        self.useFP32Wire = forceFP32Wire || Self.useFP32WireEnv
        self.qSendNext = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).sendNext", qos: .userInteractive)
        self.qSendPrev = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).sendPrev", qos: .userInteractive)
        self.qRecvNext = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).recvNext", qos: .userInteractive)
        if Self.pinnedWorkersEnabled {
            self.wSendNext = PinnedSerialWorker(
                label: "ttdd.ring.r\(rank.rawValue).sendNext",
                affinityTag: 2,
                spinMicroseconds: Self.workerSpinMicroseconds
            )
            self.wSendPrev = PinnedSerialWorker(
                label: "ttdd.ring.r\(rank.rawValue).sendPrev",
                affinityTag: 3,
                spinMicroseconds: Self.workerSpinMicroseconds
            )
            self.wRecvNext = PinnedSerialWorker(
                label: "ttdd.ring.r\(rank.rawValue).recvNext",
                affinityTag: 4,
                spinMicroseconds: Self.workerSpinMicroseconds
            )
        } else {
            self.wSendNext = nil
            self.wSendPrev = nil
            self.wRecvNext = nil
            self.qSendNext.async { AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 2) }
            self.qSendPrev.async { AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 3) }
            self.qRecvNext.async { AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 4) }
        }
        guard maxPayloadBytes >= 0 else {
            preconditionFailure("BidirectionalRingTransport maxPayloadBytes must be non-negative")
        }
        let scratchBytes = max(1, maxPayloadBytes)
        self.bPrev = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bNext = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bOpp = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bLocalFP16 = UnsafeMutablePointer<Float16>.allocate(capacity: 2560 * 64)
        self.bAcc0 = UnsafeMutablePointer<Float>.allocate(capacity: 2560 * 64)
        self.bAcc1 = UnsafeMutablePointer<Float>.allocate(capacity: 2560 * 64)
        self.bPrevB = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bNextB = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bOppB = UnsafeMutableRawPointer.allocate(byteCount: scratchBytes, alignment: 64)
        self.bLocalFP16B = UnsafeMutablePointer<Float16>.allocate(capacity: 2560 * 64)
        self.bAcc2 = UnsafeMutablePointer<Float>.allocate(capacity: 2560 * 64)
        self.bAcc3 = UnsafeMutablePointer<Float>.allocate(capacity: 2560 * 64)
    }

    public func dumpPhaseTiming() {
        guard phaseTimingEnabled else { return }
        let keys = phaseSamples.keys.sorted()
        let parts = keys.map { key -> String in
            let values = (phaseSamples[key] ?? []).sorted()
            let count = values.count
            let median = count > 0 ? values[count / 2] : 0
            let mean = count > 0
                ? values.reduce(0, &+) / UInt64(count) : 0
            return "\(key)=n\(count)/mean\(mean / 1000)us/p50\(median / 1000)us"
        }
        let line = "RINGPHASE " + parts.joined(separator: " ") + "\n"
        FileHandle.standardError.write(Data(line.utf8))
    }

    deinit {
        dumpPhaseTiming()
        close()
        wSendNext?.shutdown()
        wSendPrev?.shutdown()
        wRecvNext?.shutdown()
        bPrev.deallocate()
        bNext.deallocate()
        bOpp.deallocate()
        bLocalFP16.deallocate()
        bAcc0.deallocate()
        bAcc1.deallocate()
        bPrevB.deallocate()
        bNextB.deallocate()
        bOppB.deallocate()
        bLocalFP16B.deallocate()
        bAcc2.deallocate()
        bAcc3.deallocate()
    }

    public func close() {
        closed.withLock { alreadyClosed in
            guard !alreadyClosed else { return }
            // Either close may join a sender. Start both cancellations independently.
            let closing = DispatchGroup()
            DispatchQueue.global(qos: .userInitiated).async(group: closing) { [sockNext] in
                sockNext.close()
            }
            sockPrev.close()
            closing.wait()
            wSendNext?.shutdown()
            wSendPrev?.shutdown()
            wRecvNext?.shutdown()
            alreadyClosed = true
        }
    }

    @inline(__always)
    private func dispatchSendNext(_ work: @escaping @Sendable () -> Void) {
        if let wSendNext {
            wSendNext.async(work)
        } else {
            qSendNext.async {
                AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 2)
                work()
            }
        }
    }

    @inline(__always)
    private func dispatchSendPrev(_ work: @escaping @Sendable () -> Void) {
        if let wSendPrev {
            wSendPrev.async(work)
        } else {
            qSendPrev.async {
                AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 3)
                work()
            }
        }
    }

    @inline(__always)
    private func dispatchRecvNext(_ work: @escaping @Sendable () -> Void) {
        if let wRecvNext {
            wRecvNext.async(work)
        } else {
            qRecvNext.async {
                AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 4)
                work()
            }
        }
    }

    /// Exposes the persistent pinned worker thread IDs `(sendNext, sendPrev, recvNext)` when
    /// `TTDD_RING_PTHREAD_WORKERS != "0"` (or `(0, 0, 0)` when running on GCD fallback).
    public var pinnedWorkerThreadIDs: (sendNext: UInt64, sendPrev: UInt64, recvNext: UInt64) {
        (
            wSendNext?.pinnedThreadID ?? 0,
            wSendPrev?.pinnedThreadID ?? 0,
            wRecvNext?.pinnedThreadID ?? 0
        )
    }

    public func abort() throws {
        if Self.traceEnabled { BidirectionalRingTransport.trace("ABORT injected") }
        // A terminal notice has no collective sequence. The watchdog may be
        // running while a collective on the model thread is allocating its IDs.
        let header = WireFrameHeader(
            messageType: .abort, senderRank: rank, hopIndex: 0, layer: 0xFF,
            payloadLength: 0, sequenceID: 0, clusterDigestPrefix: digestPrefix
        )
        let notices = DispatchGroup()
        let errors = Mutex<[String]>([])
        for channel in [sockNext, sockPrev] {
            DispatchQueue.global(qos: .userInitiated).async(group: notices) {
                do { try channel.sendFrame(header: header, payload: nil) } catch {
                    errors.withLock { $0.append(String(describing: error)) }
                }
            }
        }
        // A notice can be queued behind a send that only close() can release.
        // One grace period covers both notices, regardless of the I/O timeout.
        _ = notices.wait(timeout: .now() + .milliseconds(25))
        close()
        notices.wait()
        try errors.withLock { failures in
            if !failures.isEmpty { throw TransportError.abortFailed(failures.joined(separator: "; ")) }
        }
    }

    public func checkpointBarrier(position: Int) throws {
        guard position >= 0, position <= Int(UInt32.max) else {
            throw TransportError.checkpointMismatch(position)
        }
        var local = UInt32(position).littleEndian
        var gathered = [UInt32](repeating: 0, count: 4)
        try withUnsafeBytes(of: &local) { source in
            try gathered.withUnsafeMutableBytes { output in
                guard let sourceBase = source.baseAddress, let outputBase = output.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try allGather(
                    local: sourceBase, output: outputBase,
                    chunkBytes: 4, layer: 0xFF
                )
            }
        }
        guard gathered.allSatisfy({ UInt32(littleEndian: $0) == position }) else {
            throw TransportError.checkpointMismatch(position)
        }
    }

    private func nextSeq() -> UInt64 {
        let s = sequenceID
        sequenceID &+= 1
        if sequenceID == 0 { sequenceID = 1 }
        return s
    }

    public func performHandshake() throws {
        stripedRelayNegotiated = false
        let advertise = sockNext.supportsNonBlockingInlineSend && sockPrev.supportsNonBlockingInlineSend
        let seq = nextSeq()
        var hdr = WireFrameHeader(
            messageType: .handshake,
            senderRank: rank,
            hopIndex: 0,
            layer: 0xFF,
            flags: advertise ? Self.stripedRelayFlag : 0,
            payloadLength: 32,
            sequenceID: seq,
            clusterDigestPrefix: digestPrefix
        )
        let sendBuf = UnsafeMutableRawPointer.allocate(byteCount: 32, alignment: 8)
        let recvPrevBuf = UnsafeMutableRawPointer.allocate(byteCount: 32, alignment: 8)
        let recvNextBuf = UnsafeMutableRawPointer.allocate(byteCount: 32, alignment: 8)
        defer {
            sendBuf.deallocate()
            recvPrevBuf.deallocate()
            recvNextBuf.deallocate()
        }
        clusterDigest.bytes.copyBytes(to: sendBuf.assumingMemoryBound(to: UInt8.self), count: 32)

        let neighbors = [
            (channel: sockPrev, rank: (rank.rawValue + 3) & 3, buffer: recvPrevBuf),
            (channel: sockNext, rank: (rank.rawValue + 1) & 3, buffer: recvNextBuf)
        ]
        func receiveFlag(_ index: Int, expected: WireFrameHeader) throws -> Bool {
            let neighbor = neighbors[index]
            let received = try neighbor.channel.recvFrame(
                expectedType: .handshake, expectedSequenceID: expected.sequenceID,
                expectedDigestPrefix: digestPrefix, expectedLayer: expected.layer,
                expectedHop: expected.hopIndex, expectedLength: expected.payloadLength,
                payloadBuffer: neighbor.buffer, expectedSenderRank: neighbor.rank
            )
            return received.flags & Self.stripedRelayFlag != 0
        }

        var advertised: [Bool] = []
        if advertise {
            for neighbor in neighbors { try neighbor.channel.sendFrame(header: hdr, payload: sendBuf) }
            for neighbor in neighbors { try neighbor.channel.flushInlineTransfers() }
            advertised = try neighbors.indices.map { try receiveFlag($0, expected: hdr) }
        } else {
            try biExchange(
                hdrNext: hdr, sNext: sendBuf, hdrPrev: hdr, sPrev: sendBuf,
                expectedType: .handshake, seq: seq, expectedLen: 32,
                rPrev: recvPrevBuf, rNext: recvNextBuf
            )
        }
        let dPrev = Data(bytes: recvPrevBuf, count: 32)
        let dNext = Data(bytes: recvNextBuf, count: 32)
        guard dPrev == clusterDigest.bytes, dNext == clusterDigest.bytes else {
            throw TransportError.clusterDigestMismatch
        }
        guard advertise else { return }

        // Old peers ignore hop-zero flags. Exchange votes only across links where
        // both ends advertised, without consuming another collective sequence ID.
        // On a four-rank ring, each neighbor's vote also covers the opposite rank.
        let bothAdvertised = advertised.allSatisfy { $0 }
        hdr.hopIndex = 1
        hdr.flags = bothAdvertised ? Self.stripedRelayFlag : 0
        hdr.payloadLength = 0
        for index in neighbors.indices where advertised[index] {
            try neighbors[index].channel.sendFrame(header: hdr, payload: nil)
        }
        for index in neighbors.indices where advertised[index] {
            try neighbors[index].channel.flushInlineTransfers()
        }
        var unanimous = bothAdvertised
        for index in neighbors.indices where advertised[index] {
            let neighborAgrees = try receiveFlag(index, expected: hdr)
            unanimous = unanimous && neighborAgrees
        }
        stripedRelayNegotiated = unanimous
    }

    private func validatePayloadBytes(_ bytes: Int) throws {
        let capacity = min(maxPayloadBytes, Int(WireFrameHeader.maxPayloadBytes))
        guard bytes >= 0, bytes <= capacity else {
            throw TransportError.bufferCapacityExceeded(required: bytes, capacity: capacity)
        }
    }

    /// Single-pass 8-wide ARM64 NEON (`SIMD8<Float16>` -> `SIMD8<Float>`) 4-rank canonical `((p0 + p1) + (p2 + p3))`
    /// reduction + IEEE-754 finiteness check, eliminating 8 intermediate `bAcc0`/`bAcc1` buffer passes per collective!
    @inline(__always)
    private static func reduceFourFP16ToFP32SIMD(
        p0: UnsafePointer<Float16>,
        p1: UnsafePointer<Float16>,
        p2: UnsafePointer<Float16>,
        p3: UnsafePointer<Float16>,
        out: UnsafeMutablePointer<Float>,
        count: Int
    ) -> Bool {
        let raw0 = UnsafeRawPointer(p0)
        let raw1 = UnsafeRawPointer(p1)
        let raw2 = UnsafeRawPointer(p2)
        let raw3 = UnsafeRawPointer(p3)
        let rawOut = UnsafeMutableRawPointer(out)
        let vecEnd = count & ~7
        let expMask = SIMD8<UInt32>(repeating: 0x7F80_0000)
        var i = 0
        while i < vecEnd {
            let off16 = i &* 2
            let h0 = raw0.loadUnaligned(fromByteOffset: off16, as: SIMD8<Float16>.self)
            let h1 = raw1.loadUnaligned(fromByteOffset: off16, as: SIMD8<Float16>.self)
            let h2 = raw2.loadUnaligned(fromByteOffset: off16, as: SIMD8<Float16>.self)
            let h3 = raw3.loadUnaligned(fromByteOffset: off16, as: SIMD8<Float16>.self)
            let sum = (SIMD8<Float>(h0) + SIMD8<Float>(h1)) + (SIMD8<Float>(h2) + SIMD8<Float>(h3))
            rawOut.storeBytes(of: sum, toByteOffset: i &* 4, as: SIMD8<Float>.self)
            let bits = unsafeBitCast(sum, to: SIMD8<UInt32>.self)
            if any((bits & expMask) .== expMask) {
                return false
            }
            i &+= 8
        }
        while i < count {
            let v = (Float(p0[i]) + Float(p1[i])) + (Float(p2[i]) + Float(p3[i]))
            out[i] = v
            if !v.isFinite { return false }
            i &+= 1
        }
        return true
    }

    /// Two independent inline allreduces interleaved in one two-hop exchange.
    /// This is a batched-transport prototype: each payload stays below the
    /// inline limit, unlike concatenating both payloads into one bulk message.
    /// Whether two same-sized all-reduce payloads fit the inline paired path.
    public static func supportsPairedAllReduce(count: Int) -> Bool {
        guard count > 0, count <= 2560 * 64 else { return false }
        let (fp16Bytes, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<Float16>.size)
        return !overflow && fp16Bytes <= inlinePayloadLimit
    }

    public func allReduceFP32Pair(
        inPlaceA ptrA: UnsafeMutablePointer<Float>,
        inPlaceB ptrB: UnsafeMutablePointer<Float>,
        count: Int,
        layer: UInt8 = 0xFF,
        causalPhaseFlags: UInt8 = CausalEventFlags.ringPhaseAttn
    ) throws {
        guard count > 0 else { throw TransportError.invalidElementCount(count) }
        let (fp16Bytes, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<Float16>.size)
        guard !overflow else {
            throw TransportError.invalidElementCount(count)
        }
        let pairCap = min(Self.inlinePayloadLimit, min(maxPayloadBytes, 2560 * 64 * MemoryLayout<Float16>.size))
        guard fp16Bytes <= pairCap else {
            throw TransportError.bufferCapacityExceeded(
                required: fp16Bytes, capacity: pairCap)
        }
        let width = vImagePixelCount(count)
        var srcA = vImage_Buffer(
            data: ptrA, height: 1, width: width, rowBytes: count * 4)
        var srcB = vImage_Buffer(
            data: ptrB, height: 1, width: width, rowBytes: count * 4)
        var dst16A = vImage_Buffer(
            data: bLocalFP16, height: 1, width: width, rowBytes: fp16Bytes)
        var dst16B = vImage_Buffer(
            data: bLocalFP16B, height: 1, width: width, rowBytes: fp16Bytes)
        vImageConvert_PlanarFtoPlanar16F(&srcA, &dst16A, vImage_Flags(kvImageNoFlags))
        vImageConvert_PlanarFtoPlanar16F(&srcB, &dst16B, vImage_Flags(kvImageNoFlags))
        let seqA0 = nextSeq()
        let seqB0 = nextSeq()
        let seqA1 = nextSeq()
        let seqB1 = nextSeq()
        func header(seq: UInt64, hop: UInt8) -> WireFrameHeader {
            WireFrameHeader(
                messageType: .allReduce, senderRank: rank, hopIndex: hop,
                layer: layer, payloadLength: UInt32(fp16Bytes),
                sequenceID: seq, clusterDigestPrefix: digestPrefix)
        }
        let a0 = UnsafeRawPointer(bLocalFP16)
        let b0 = UnsafeRawPointer(bLocalFP16B)
        for (sock, seqA, seqB) in [
            (sockNext, seqA0, seqB0), (sockPrev, seqA0, seqB0)
        ] {
            try sock.sendFrame(header: header(seq: seqA, hop: 0), payload: a0)
            try sock.sendFrame(header: header(seq: seqB, hop: 0), payload: b0)
        }
        let prev = (rank.rawValue + 3) & 3
        let next = (rank.rawValue + 1) & 3
        _ = try sockPrev.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqA0,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 0, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bPrev, expectedSenderRank: prev)
        _ = try sockPrev.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqB0,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 0, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bPrevB, expectedSenderRank: prev)
        _ = try sockNext.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqA0,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 0, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bNext, expectedSenderRank: next)
        _ = try sockNext.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqB0,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 0, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bNextB, expectedSenderRank: next)
        try sockNext.sendFrame(header: header(seq: seqA1, hop: 1), payload: UnsafeRawPointer(bPrev))
        try sockNext.sendFrame(header: header(seq: seqB1, hop: 1), payload: UnsafeRawPointer(bPrevB))
        _ = try sockPrev.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqA1,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 1, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bOpp, expectedSenderRank: prev)
        _ = try sockPrev.recvFrame(
            expectedType: .allReduce, expectedSequenceID: seqB1,
            expectedDigestPrefix: digestPrefix, expectedLayer: layer,
            expectedHop: 1, expectedLength: UInt32(fp16Bytes),
            payloadBuffer: bOppB, expectedSenderRank: prev)

        func decode(
            self16: UnsafeRawPointer, prev: UnsafeRawPointer,
            prev2: UnsafeRawPointer, next: UnsafeRawPointer,
            out: UnsafeMutablePointer<Float>
        ) throws {
            var srcSelf = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: self16), height: 1,
                width: width, rowBytes: fp16Bytes)
            var srcPrev = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: prev), height: 1,
                width: width, rowBytes: fp16Bytes)
            var srcPrev2 = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: prev2), height: 1,
                width: width, rowBytes: fp16Bytes)
            var srcNext = vImage_Buffer(
                data: UnsafeMutableRawPointer(mutating: next), height: 1,
                width: width, rowBytes: fp16Bytes)
            var d0 = vImage_Buffer(
                data: bAcc0, height: 1, width: width, rowBytes: count * 4)
            var d1 = vImage_Buffer(
                data: bAcc1, height: 1, width: width, rowBytes: count * 4)
            var d2 = vImage_Buffer(
                data: bAcc2, height: 1, width: width, rowBytes: count * 4)
            var d3 = vImage_Buffer(
                data: bAcc3, height: 1, width: width, rowBytes: count * 4)
            vImageConvert_Planar16FtoPlanarF(&srcSelf, &d0, vImage_Flags(kvImageNoFlags))
            vImageConvert_Planar16FtoPlanarF(&srcPrev, &d1, vImage_Flags(kvImageNoFlags))
            vImageConvert_Planar16FtoPlanarF(&srcPrev2, &d2, vImage_Flags(kvImageNoFlags))
            vImageConvert_Planar16FtoPlanarF(&srcNext, &d3, vImage_Flags(kvImageNoFlags))
            let (p0, p1, p2, p3): (UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>)
            let q0 = UnsafePointer(bAcc0)
            let q1 = UnsafePointer(bAcc1)
            let q2 = UnsafePointer(bAcc2)
            let q3 = UnsafePointer(bAcc3)
            switch rank.rawValue {
            case 0: (p0, p1, p2, p3) = (q0, q3, q2, q1)
            case 1: (p0, p1, p2, p3) = (q1, q0, q3, q2)
            case 2: (p0, p1, p2, p3) = (q2, q1, q0, q3)
            default: (p0, p1, p2, p3) = (q3, q2, q1, q0)
            }
            var nonFinite = false
            for i in 0..<count {
                let v = (p0[i] + p1[i]) + (p2[i] + p3[i])
                out[i] = v
                if !v.isFinite { nonFinite = true }
            }
            if nonFinite {
                throw TransportError.ioFailed(
                    operation: "allReduceFP32Pair.nonFinite", errno: EINVAL)
            }
        }
        try decode(
            self16: a0, prev: UnsafeRawPointer(bPrev),
            prev2: UnsafeRawPointer(bNext), next: UnsafeRawPointer(bOpp), out: ptrA)
        try decode(
            self16: b0, prev: UnsafeRawPointer(bPrevB),
            prev2: UnsafeRawPointer(bNextB), next: UnsafeRawPointer(bOppB), out: ptrB)
    }

    /// Unidirectional 3-step rotating allreduce. Each step sends one frame to
    /// the next rank and receives one from the previous rank; the received
    /// value becomes the next step's send value.
    public func allReduceFP32Rotating(
        inPlace ptr: UnsafeMutablePointer<Float>,
        count: Int,
        layer: UInt8 = 0xFF,
        causalPhaseFlags: UInt8 = CausalEventFlags.ringPhaseAttn
    ) throws {
        guard count > 0 else { throw TransportError.invalidElementCount(count) }
        let (byteCount, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        guard !overflow else { throw TransportError.invalidElementCount(count) }
        try validatePayloadBytes(byteCount)
        let lenU32 = UInt32(byteCount)
        var sequenceIDs: [UInt64] = []
        sequenceIDs.reserveCapacity(3)
        for _ in 0..<3 { sequenceIDs.append(nextSeq()) }
        let send0 = UnsafeRawPointer(ptr)
        let recv0 = bPrev
        let send1 = UnsafeRawPointer(bPrev)
        let recv1 = bNext
        let send2 = UnsafeRawPointer(bNext)
        let recv2 = bOpp
        for step in 0..<3 {
            let sendPtr: UnsafeRawPointer
            let recvPtr: UnsafeMutableRawPointer
            switch step {
            case 0: sendPtr = send0; recvPtr = recv0
            case 1: sendPtr = send1; recvPtr = recv1
            default: sendPtr = send2; recvPtr = recv2
            }
            let hdr = WireFrameHeader(
                messageType: .allReduce,
                senderRank: rank,
                hopIndex: UInt8(step),
                layer: layer,
                payloadLength: lenU32,
                sequenceID: sequenceIDs[step],
                clusterDigestPrefix: digestPrefix
            )
            try sockNext.sendFrame(header: hdr, payload: sendPtr)
            _ = try sockPrev.recvFrame(
                expectedType: .allReduce,
                expectedSequenceID: sequenceIDs[step],
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: UInt8(step),
                expectedLength: lenU32,
                payloadBuffer: recvPtr,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
        }
        let pSelf = UnsafePointer(ptr)
        let pPrev = UnsafePointer(bPrev.assumingMemoryBound(to: Float.self))
        let pPrev2 = UnsafePointer(bNext.assumingMemoryBound(to: Float.self))
        let pNext = UnsafePointer(bOpp.assumingMemoryBound(to: Float.self))
        let (p0, p1, p2, p3): (UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>)
        switch rank.rawValue {
        case 0: (p0, p1, p2, p3) = (pSelf, pNext, pPrev2, pPrev)
        case 1: (p0, p1, p2, p3) = (pPrev, pSelf, pNext, pPrev2)
        case 2: (p0, p1, p2, p3) = (pPrev2, pPrev, pSelf, pNext)
        default: (p0, p1, p2, p3) = (pNext, pPrev2, pPrev, pSelf)
        }
        var hasNonFinite = false
        for i in 0..<count {
            let v = (p0[i] + p1[i]) + (p2[i] + p3[i])
            ptr[i] = v
            if !v.isFinite { hasNonFinite = true }
        }
        if hasNonFinite {
            throw TransportError.ioFailed(operation: "allReduceFP32Rotating.nonFinite", errno: EINVAL)
        }
    }

    /// Performs a 2-hop bidirectional all-gather into `(ptr, bPrev, bNext, bOpp)` and reduces
    /// in fixed rank order `((p0 + p1) + (p2 + p3))` so all 4 ranks produce bit-identical FP32.
    public func allReduceFP32(
        inPlace ptr: UnsafeMutablePointer<Float>,
        count: Int,
        layer: UInt8 = 0xFF,
        causalPhaseFlags: UInt8 = CausalEventFlags.ringPhaseAttn
    ) throws {
        let cp = CausalProfiler.shared
        let prof = cp.enabled
        if prof {
            cp.record(op: .ringCollectiveEntry, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer)
        }
        let (byteCount, overflow) = count.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        guard count >= 0, !overflow else { throw TransportError.invalidElementCount(count) }
        if Self.unidirectionalRing, count > 0 {
            try allReduceFP32Rotating(
                inPlace: ptr, count: count, layer: layer,
                causalPhaseFlags: causalPhaseFlags)
            return
        }
        // Fast 1-frame FP16 wire path (`<= 8,800 B` payload = `4,400` FP16 elements per inline L2 frame!).
        // CRITICAL: Any payload `> inlinePayloadLimit` (`8,800 B`) drops out of `WTB4_FLAG_INLINE` nonblocking
        // L2 inline TX into multi-packet `START + DATA + PARITY + FIN` + `malloc` + worker thread wakeups (`3x` slower!),
        // which hit `allReduce(V * 3,072)` at `V >= 2` (`12,288..24,576 B`) and `allReduce(V * 3,840)` at `V >= 2`
        // (`15,360..30,720 B`) across all 68 collectives per MTP v2 verify / `continuous-four` step!
        // Slicing at `maxInlineFP16Elems` (`4,352` elements = `8,704 B <= 8,800 B`) keeps EVERY slice 100% on the
        // nonblocking synchronous L2 `WTB4_FLAG_INLINE` fast path with `0.0`-ULP identical elementwise reduction!
        let maxInlineFP16Elems = (Self.inlinePayloadLimit / MemoryLayout<Float16>.size) & ~63 // 4,352 elems = 8,704 B
        if count > 0
            && (count % 2560 == 0 || Self.useFP16WireAnyCount)
            && count <= 2560 * 64 && !useFP32Wire
        {
            let sliceCap = Self.useFP16WireAnyCount
                ? min(maxInlineFP16Elems, maxPayloadBytes / MemoryLayout<Float16>.size)
                : min(2560 * 64, (min(Self.inlinePayloadLimit, maxPayloadBytes) / (2 * 2560)) * 2560)
            if sliceCap >= 64 && count > sliceCap {
                var offset = 0
                while offset < count {
                    let chunk = min(sliceCap, count - offset)
                    try allReduceFP32(
                        inPlace: ptr.advanced(by: offset), count: chunk,
                        layer: layer, causalPhaseFlags: causalPhaseFlags
                    )
                    offset += chunk
                }
                return
            }
            let fp16Bytes = count * MemoryLayout<Float16>.size
            try validatePayloadBytes(fp16Bytes)
            let pSelfMut = bLocalFP16
            let width = vImagePixelCount(count)
            var srcBuf = vImage_Buffer(data: ptr, height: 1, width: width, rowBytes: count * 4)
            var dst16Buf = vImage_Buffer(data: pSelfMut, height: 1, width: width, rowBytes: fp16Bytes)
            vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dst16Buf, vImage_Flags(kvImageNoFlags))

            let seqUsed = try twoHopGather(
                local: UnsafeRawPointer(pSelfMut), byteCount: fp16Bytes,
                messageType: .allReduce, layer: layer, causalPhaseFlags: causalPhaseFlags
            )
            let pSelf = UnsafeMutableRawPointer(pSelfMut)
            let (p0, p1, p2, p3): (UnsafeMutableRawPointer, UnsafeMutableRawPointer, UnsafeMutableRawPointer, UnsafeMutableRawPointer)
            switch rank.rawValue {
            case 0: (p0, p1, p2, p3) = (pSelf, bNext, bOpp, bPrev)
            case 1: (p0, p1, p2, p3) = (bPrev, pSelf, bNext, bOpp)
            case 2: (p0, p1, p2, p3) = (bOpp, bPrev, pSelf, bNext)
            default: (p0, p1, p2, p3) = (bNext, bOpp, bPrev, pSelf)
            }
            if !Self.reduceFourFP16ToFP32SIMD(
                p0: UnsafeRawPointer(p0).assumingMemoryBound(to: Float16.self),
                p1: UnsafeRawPointer(p1).assumingMemoryBound(to: Float16.self),
                p2: UnsafeRawPointer(p2).assumingMemoryBound(to: Float16.self),
                p3: UnsafeRawPointer(p3).assumingMemoryBound(to: Float16.self),
                out: ptr,
                count: count
            ) {
                throw TransportError.ioFailed(operation: "allReduceFP32.nonFinite", errno: EINVAL)
            }
            if prof {
                let ts = CausalProfiler.nowNanoseconds()
                cp.record(
                    op: .ringReduceDone, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed, timestampNs: ts)
                cp.record(
                    op: .ringCollectiveReturn, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed,
                    timestampNs: ts)
            }
            return
        }
        try validatePayloadBytes(byteCount)
        let seqUsed = try twoHopGather(
            local: ptr, byteCount: byteCount, messageType: .allReduce,
            layer: layer, causalPhaseFlags: causalPhaseFlags
        )

        // Map (self, prev, next, opp) to canonical rank order 0, 1, 2, 3.
        let pSelf = UnsafePointer(ptr)
        let pPrev = bPrev.assumingMemoryBound(to: Float.self)
        let pNext = bNext.assumingMemoryBound(to: Float.self)
        let pOpp = bOpp.assumingMemoryBound(to: Float.self)

        let (p0, p1, p2, p3): (UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>, UnsafePointer<Float>)
        switch rank.rawValue {
        case 0: (p0, p1, p2, p3) = (pSelf, UnsafePointer(pNext), UnsafePointer(pOpp), UnsafePointer(pPrev))
        case 1: (p0, p1, p2, p3) = (UnsafePointer(pPrev), pSelf, UnsafePointer(pNext), UnsafePointer(pOpp))
        case 2: (p0, p1, p2, p3) = (UnsafePointer(pOpp), UnsafePointer(pPrev), pSelf, UnsafePointer(pNext))
        default: (p0, p1, p2, p3) = (UnsafePointer(pNext), UnsafePointer(pOpp), UnsafePointer(pPrev), pSelf)
        }

        var hasNonFinite = false
        for i in 0..<count {
            let v = (p0[i] + p1[i]) + (p2[i] + p3[i])
            ptr[i] = v
            if !v.isFinite { hasNonFinite = true }
        }
        if hasNonFinite {
            throw TransportError.ioFailed(operation: "allReduceFP32.nonFinite", errno: EINVAL)
        }
        if prof {
            let ts = CausalProfiler.nowNanoseconds()
            cp.record(
                op: .ringReduceDone, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed, timestampNs: ts)
            cp.record(
                op: .ringCollectiveReturn, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed, timestampNs: ts
            )
        }
    }

    /// Combined single-exchange FP16-wire `allReduce` (`reduceCount` FP32 elements in-place) + exact-BF16-or-FP32
    /// `allGather` (`shardCount` FP32 elements per rank -> `4 * shardCount` FP32 elements in `gatheredOutPtr`).
    /// When `compressShardToBF16 == true` (for BF16-consumed vectors like `routed_expert_up_proj` fed into `nano_round_bf16_f32`!),
    /// `3,072 * 2 + 768 * 2 = 7,680 B <= 8,800 B` fits inside ONE single inline L2 frame with 0.0-ULP BF16-rounded parity!
    public func allReduceFP32WithGatherFP32(
        inPlace reducePtr: UnsafeMutablePointer<Float>,
        reduceCount: Int,
        localShard localShardPtr: UnsafePointer<Float>,
        shardCount: Int,
        gatheredOut gatheredOutPtr: UnsafeMutablePointer<Float>,
        compressShardToBF16: Bool = false,
        layer: UInt8 = 0xFF,
        causalPhaseFlags: UInt8 = CausalEventFlags.ringPhaseAttn
    ) throws {
        guard reduceCount > 0, shardCount > 0 else {
            throw TransportError.invalidElementCount(min(reduceCount, shardCount))
        }
        let (fp16Bytes, fp16Overflow) = reduceCount.multipliedReportingOverflow(by: MemoryLayout<Float16>.size)
        let shardElemSize = compressShardToBF16 ? MemoryLayout<UInt16>.size : MemoryLayout<Float>.size
        let (shardWireBytes, shardOverflow) = shardCount.multipliedReportingOverflow(by: shardElemSize)
        let (shardFP32Bytes, shardFP32Overflow) = shardCount.multipliedReportingOverflow(by: MemoryLayout<Float>.size)
        let (totalBytes, totalOverflow) = fp16Bytes.addingReportingOverflow(shardWireBytes)
        guard !fp16Overflow, !shardOverflow, !shardFP32Overflow, !totalOverflow else {
            throw TransportError.invalidElementCount(max(reduceCount, shardCount))
        }
        // Fall back to 2 separate sliced inline calls whenever `totalBytes > inlinePayloadLimit` (`8,800 B` — e.g.
        // `V >= 2` MTP verify or `D >= 2` multi-session where `V * 3072 * 2 + V * 192 * 4 = 13,824..27,648 B > 8,800 B`!)
        // so BOTH `allReduceFP32` and `allGather` stay 100% on the nonblocking synchronous `WTB4_FLAG_INLINE` L2 fast path!
        if Self.unidirectionalRing
            || useFP32Wire
            || !(reduceCount % 2560 == 0 || Self.useFP16WireAnyCount)
            || totalBytes > min(Self.inlinePayloadLimit, min(maxPayloadBytes, 2560 * 64 * 2))
        {
            try allReduceFP32(
                inPlace: reducePtr, count: reduceCount, layer: layer, causalPhaseFlags: causalPhaseFlags)
            try allGather(
                local: UnsafeRawPointer(localShardPtr),
                output: UnsafeMutableRawPointer(gatheredOutPtr),
                chunkBytes: shardFP32Bytes,
                layer: layer
            )
            return
        }
        try validatePayloadBytes(totalBytes)
        let cp = CausalProfiler.shared
        let prof = cp.enabled
        if prof {
            cp.record(op: .ringCollectiveEntry, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer)
        }

        let pSelfRaw = UnsafeMutableRawPointer(bLocalFP16)
        let width = vImagePixelCount(reduceCount)
        var srcBuf = vImage_Buffer(data: reducePtr, height: 1, width: width, rowBytes: reduceCount * 4)
        var dst16Buf = vImage_Buffer(data: pSelfRaw, height: 1, width: width, rowBytes: fp16Bytes)
        vImageConvert_PlanarFtoPlanar16F(&srcBuf, &dst16Buf, vImage_Flags(kvImageNoFlags))
        if compressShardToBF16 {
            let dstBF16 = pSelfRaw.advanced(by: fp16Bytes).assumingMemoryBound(to: UInt16.self)
            for i in 0..<shardCount {
                let bits = localShardPtr[i].bitPattern
                let lsb = (bits >> 16) & 1
                dstBF16[i] = UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
            }
        } else {
            memcpy(pSelfRaw.advanced(by: fp16Bytes), localShardPtr, shardWireBytes)
        }

        let seqUsed = try twoHopGather(
            local: UnsafeRawPointer(pSelfRaw), byteCount: totalBytes,
            messageType: .allReduce, layer: layer, causalPhaseFlags: causalPhaseFlags
        )

        let (p0, p1, p2, p3): (
            UnsafeMutableRawPointer, UnsafeMutableRawPointer, UnsafeMutableRawPointer, UnsafeMutableRawPointer
        )
        switch rank.rawValue {
        case 0: (p0, p1, p2, p3) = (pSelfRaw, bNext, bOpp, bPrev)
        case 1: (p0, p1, p2, p3) = (bPrev, pSelfRaw, bNext, bOpp)
        case 2: (p0, p1, p2, p3) = (bOpp, bPrev, pSelfRaw, bNext)
        default: (p0, p1, p2, p3) = (bNext, bOpp, bPrev, pSelfRaw)
        }

        // 1. Single-pass SIMD 4-way FP16->FP32 decode + canonical `((p0 + p1) + (p2 + p3))` + IEEE-754 finiteness check:
        if !Self.reduceFourFP16ToFP32SIMD(
            p0: UnsafeRawPointer(p0).assumingMemoryBound(to: Float16.self),
            p1: UnsafeRawPointer(p1).assumingMemoryBound(to: Float16.self),
            p2: UnsafeRawPointer(p2).assumingMemoryBound(to: Float16.self),
            p3: UnsafeRawPointer(p3).assumingMemoryBound(to: Float16.self),
            out: reducePtr,
            count: reduceCount
        ) {
            throw TransportError.ioFailed(operation: "allReduceFP32WithGatherFP32.nonFinite", errno: EINVAL)
        }

        // 2. Gather shards from ranks 0, 1, 2, 3 into `gatheredOutPtr`:
        if compressShardToBF16 {
            let sources = [p0, p1, p2, p3]
            for r in 0..<4 {
                let sBF16 = UnsafeRawPointer(sources[r]).advanced(by: fp16Bytes).assumingMemoryBound(to: UInt16.self)
                let dstF32 = gatheredOutPtr.advanced(by: r * shardCount)
                for i in 0..<shardCount {
                    dstF32[i] = Float(bitPattern: UInt32(sBF16[i]) << 16)
                }
            }
        } else {
            let outRaw = UnsafeMutableRawPointer(gatheredOutPtr)
            memcpy(outRaw, p0.advanced(by: fp16Bytes), shardWireBytes)
            memcpy(outRaw.advanced(by: shardWireBytes), p1.advanced(by: fp16Bytes), shardWireBytes)
            memcpy(outRaw.advanced(by: 2 * shardWireBytes), p2.advanced(by: fp16Bytes), shardWireBytes)
            memcpy(outRaw.advanced(by: 3 * shardWireBytes), p3.advanced(by: fp16Bytes), shardWireBytes)
        }

        var shardCheck: Float = 0
        vDSP_sve(gatheredOutPtr, 1, &shardCheck, vDSP_Length(4 * shardCount))
        if !shardCheck.isFinite {
            for i in 0..<(4 * shardCount) where !gatheredOutPtr[i].isFinite {
                throw TransportError.ioFailed(operation: "allReduceFP32WithGatherFP32.shardNonFinite", errno: EINVAL)
            }
        }
        if prof {
            let ts = CausalProfiler.nowNanoseconds()
            cp.record(
                op: .ringReduceDone, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed, timestampNs: ts)
            cp.record(
                op: .ringCollectiveReturn, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seqUsed,
                timestampNs: ts)
        }
    }

    /// Plan V4: 1-hop clockwise pipeline shift over TB4Net L2 (`rank -> (rank + 1) % 4`).
    /// Simultaneously sends `byteCount` bytes from `send` to `next` and receives `byteCount` bytes
    /// from `prev` into `recv` in a single 1-hop exchange (~250 us for a 20 KiB residual).
    public func pipelineShift(
        send: UnsafeRawPointer,
        recv: UnsafeMutableRawPointer,
        byteCount: Int,
        layer: UInt8 = 0xFF
    ) throws {
        try validatePayloadBytes(byteCount)
        let seq = nextSeq()
        let hdr = WireFrameHeader(
            messageType: .allReduce,
            senderRank: rank,
            hopIndex: 0,
            layer: layer,
            payloadLength: UInt32(byteCount),
            sequenceID: seq,
            clusterDigestPrefix: digestPrefix
        )
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(send)
        grp.enter()
        dispatchSendNext { [sockNext] in
            do { try sockNext.sendFrame(header: hdr, payload: pSNext.ptr) } catch { errBox.record(error) }
            grp.leave()
        }
        do {
            _ = try sockPrev.recvFrame(
                expectedType: .allReduce,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 0,
                expectedLength: UInt32(byteCount),
                payloadBuffer: recv,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
        } catch {
            errBox.record(error)
        }
        grp.wait()
        try errBox.throwIfPresent()
    }

    /// Open-chain 1-hop pipeline shift (`0->1`, `1->2`, `2->3` ONLY; skips sending empty zeros from `3->0`!).
    public func pipelineShiftOpenChain(
        send: UnsafeRawPointer,
        recv: UnsafeMutableRawPointer,
        byteCount: Int,
        layer: UInt8 = 0xFF
    ) throws {
        try validatePayloadBytes(byteCount)
        let seq = nextSeq()
        let hdr = WireFrameHeader(
            messageType: .allReduce,
            senderRank: rank,
            hopIndex: 0,
            layer: layer,
            payloadLength: UInt32(byteCount),
            sequenceID: seq,
            clusterDigestPrefix: digestPrefix
        )
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(send)
        if rank.rawValue < 3 {
            grp.enter()
            dispatchSendNext { [sockNext] in
                do { try sockNext.sendFrame(header: hdr, payload: pSNext.ptr) } catch { errBox.record(error) }
                grp.leave()
            }
        }
        if rank.rawValue > 0 {
            do {
                _ = try sockPrev.recvFrame(
                    expectedType: .allReduce,
                    expectedSequenceID: seq,
                    expectedDigestPrefix: digestPrefix,
                    expectedLayer: layer,
                    expectedHop: 0,
                    expectedLength: UInt32(byteCount),
                    payloadBuffer: recv,
                    expectedSenderRank: (self.rank.rawValue + 3) & 3
                )
            } catch {
                errBox.record(error)
            }
        }
        grp.wait()
        try errBox.throwIfPresent()
    }

    /// Broadcasts `byteCount` bytes from `root` to all 4 ranks using 2-hop BI exchange.
    public func broadcast(
        root: Rank,
        buffer: UnsafeMutableRawPointer,
        byteCount: Int,
        layer: UInt8 = 0xFF
    ) throws {
        try validatePayloadBytes(byteCount)
        try twoHopGather(local: buffer, byteCount: byteCount, messageType: .broadcast, layer: layer)
        if rank == root { return }
        let src = sourcePointer(forRank: root, selfPtr: buffer)
        memcpy(buffer, src, byteCount)
    }

    /// Fast unidirectional 2-hop broadcast from `root` (3 messages total instead of 12 in `twoHopGather`,
    /// zero bidirectional collision on any link):
    /// - Hop 1: `root` sends to `root+1` (CW) and `root-1` (CCW) in parallel.
    /// - Hop 2: `root+1` forwards to `root+2` (CW).
    public func broadcastFast(
        root: Rank,
        buffer: UnsafeMutableRawPointer,
        byteCount: Int,
        layer: UInt8 = 0xFF
    ) throws {
        try validatePayloadBytes(byteCount)
        let dist = (Int(rank.rawValue) - Int(root.rawValue) + 4) & 3
        let seq1 = nextSeq()
        let seq2 = nextSeq()
        let lenU32 = UInt32(byteCount)
        nonisolated(unsafe) let bufPtr = buffer

        // Hop 1: dist==0 sends CW (to dist==1) & CCW (to dist==3)
        if dist == 0 {
            let hdr = WireFrameHeader(
                messageType: .broadcast,
                senderRank: rank,
                hopIndex: 0,
                layer: layer,
                payloadLength: lenU32,
                sequenceID: seq1,
                clusterDigestPrefix: digestPrefix
            )
            if Self.syncInlineEnabled,
                byteCount <= Self.inlinePayloadLimit,
                sockNext.supportsNonBlockingInlineSend,
                sockPrev.supportsNonBlockingInlineSend
            {
                try sockNext.sendFrame(header: hdr, payload: bufPtr)
                try sockPrev.sendFrame(header: hdr, payload: bufPtr)
            } else {
                let errBox = FirstErrorBox()
                let grp = DispatchGroup()
                let pSend = SendableRawPtr(bufPtr)
                grp.enter()
                dispatchSendNext { [sockNext] in
                    defer { grp.leave() }
                    do { try sockNext.sendFrame(header: hdr, payload: pSend.ptr) } catch { errBox.record(error) }
                }
                grp.enter()
                dispatchSendPrev { [sockPrev] in
                    defer { grp.leave() }
                    do { try sockPrev.sendFrame(header: hdr, payload: pSend.ptr) } catch { errBox.record(error) }
                }
                grp.wait()
                try errBox.throwIfPresent()
            }
        } else if dist == 1 {
            _ = try sockPrev.recvFrame(
                expectedType: .broadcast,
                expectedSequenceID: seq1,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 0,
                expectedLength: lenU32,
                payloadBuffer: bufPtr,
                expectedSenderRank: root.rawValue
            )
        } else if dist == 3 {
            _ = try sockNext.recvFrame(
                expectedType: .broadcast,
                expectedSequenceID: seq1,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 0,
                expectedLength: lenU32,
                payloadBuffer: bufPtr,
                expectedSenderRank: root.rawValue
            )
        }

        // Hop 2: dist==1 forwards CW to dist==2
        if dist == 1 {
            let hdr2 = WireFrameHeader(
                messageType: .broadcast,
                senderRank: rank,
                hopIndex: 1,
                layer: layer,
                payloadLength: lenU32,
                sequenceID: seq2,
                clusterDigestPrefix: digestPrefix
            )
            try sockNext.sendFrame(header: hdr2, payload: bufPtr)
        } else if dist == 2 {
            let sender1 = UInt8((Int(root.rawValue) + 1) & 3)
            _ = try sockPrev.recvFrame(
                expectedType: .broadcast,
                expectedSequenceID: seq2,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 1,
                expectedLength: lenU32,
                payloadBuffer: bufPtr,
                expectedSenderRank: sender1
            )
        }
    }

    /// All-gathers `chunkBytes` from each rank into `output` ordered by rank `0, 1, 2, 3`.
    /// Automatically slices payloads `> inlinePayloadLimit` (`8,800 B`) into `<= 8,800 B` nonblocking
    /// `WTB4_FLAG_INLINE` L2 transfers so multi-token DCP `dcpStage` / `dcpPartial` gathers never fall into
    /// slow multi-packet FEC + `malloc` + worker-wakeup bulk transfers!
    public func allGather(
        local: UnsafeRawPointer,
        output: UnsafeMutableRawPointer,
        chunkBytes: Int,
        layer: UInt8 = 0xFF
    ) throws {
        try validatePayloadBytes(chunkBytes)
        if Self.syncInlineEnabled,
            sliceLargeInlineAllGather,
            chunkBytes > Self.inlinePayloadLimit,
            sockNext.supportsNonBlockingInlineSend,
            sockPrev.supportsNonBlockingInlineSend
        {
            let maxInlineChunk = Self.inlinePayloadLimit & ~63 // 8,768 B per slice
            var byteOffset = 0
            while byteOffset < chunkBytes {
                let sliceBytes = min(maxInlineChunk, chunkBytes - byteOffset)
                _ = try twoHopGather(
                    local: local.advanced(by: byteOffset),
                    byteCount: sliceBytes,
                    messageType: .allGather,
                    layer: layer,
                    causalPhaseFlags: CausalEventFlags.ringPhaseAux
                )
                for r in Rank.allCases {
                    let src = sourcePointer(forRank: r, selfPtr: local.advanced(by: byteOffset))
                    memcpy(
                        output.advanced(by: Int(r.rawValue) * chunkBytes + byteOffset),
                        src,
                        sliceBytes
                    )
                }
                byteOffset += sliceBytes
            }
            return
        }
        let phaseFlags =
            (chunkBytes == 8 && layer == 0xFF)
            ? CausalEventFlags.ringPhaseDecision
            : CausalEventFlags.ringPhaseAux
        let cp = CausalProfiler.shared
        let prof = cp.enabled
        if prof {
            cp.record(op: .ringCollectiveEntry, flags: CausalEventFlags.instant | phaseFlags, layer: layer)
        }
        let seqUsed = try twoHopGather(
            local: local, byteCount: chunkBytes, messageType: .allGather,
            layer: layer, causalPhaseFlags: phaseFlags
        )
        for rank in Rank.allCases {
            let src = sourcePointer(forRank: rank, selfPtr: local)
            memcpy(output.advanced(by: Int(rank.rawValue) * chunkBytes), src, chunkBytes)
        }
        if prof {
            cp.record(op: .ringCollectiveReturn, flags: CausalEventFlags.instant | phaseFlags, layer: layer, auxID: seqUsed)
        }
    }

    /// Runs a 4-link bidirectional ping-pong clock-offset and RTT bound calibration across `(0,1), (1,2), (2,3), (3,0)`.
    /// Each neighbor link executes `warmupRounds + measuredRounds` 16-byte exchanges where the initiator sends
    /// its `t0`, the responder echoes its local `tPeer`, and the initiator records `t2`, yielding
    /// `RTT = t2 - t0` and bounded clock offset `peer - self = tPeer - (t0 + t2)/2 ± RTT/2`.
    public func calibrateClockOffsets(warmupRounds: Int = 8, measuredRounds: Int = 64) throws -> [CausalClockLinkSample] {
        try checkpointBarrier(position: 0x7FFF_0001)
        let total = max(1, warmupRounds + measuredRounds)
        let nextRank = (rank.rawValue + 1) & 3
        let prevRank = (rank.rawValue + 3) & 3
        var results: [CausalClockLinkSample] = []

        // Four directed links in deterministic order so only one pair contends at a time:
        // link 0: 0 <-> 1 (initiator=0 on sockNext, responder=1 on sockPrev)
        // link 1: 1 <-> 2 (initiator=1 on sockNext, responder=2 on sockPrev)
        // link 2: 2 <-> 3 (initiator=2 on sockNext, responder=3 on sockPrev)
        // link 3: 3 <-> 0 (initiator=3 on sockNext, responder=0 on sockPrev)
        let buf = UnsafeMutableRawPointer.allocate(byteCount: 16, alignment: 8)
        defer { buf.deallocate() }

        for link in UInt8(0)..<UInt8(4) {
            let initiator = link
            let responder = (link + 1) & 3
            var rtts: [UInt64] = []
            var offsetsAtMin: Int64 = 0
            var minRtt: UInt64 = UInt64.max
            rtts.reserveCapacity(measuredRounds)

            for round in 0..<total {
                let seqReq = nextSeq()
                let seqResp = nextSeq()
                if rank.rawValue == initiator {
                    let hdrReq = WireFrameHeader(
                        messageType: .allGather, senderRank: rank, hopIndex: 0, layer: 0xFD,
                        payloadLength: 16, sequenceID: seqReq, clusterDigestPrefix: digestPrefix
                    )
                    let t0 = CausalProfiler.nowNanoseconds()
                    buf.storeBytes(of: t0.littleEndian, toByteOffset: 0, as: UInt64.self)
                    buf.storeBytes(of: UInt64(0), toByteOffset: 8, as: UInt64.self)
                    try sockNext.sendFrame(header: hdrReq, payload: buf)
                    _ = try sockNext.recvFrame(
                        expectedType: .allGather, expectedSequenceID: seqResp,
                        expectedDigestPrefix: digestPrefix, expectedLayer: 0xFD,
                        expectedHop: 1, expectedLength: 16, payloadBuffer: buf,
                        expectedSenderRank: responder
                    )
                    let t2 = CausalProfiler.nowNanoseconds()
                    let tPeer = UInt64(littleEndian: buf.load(fromByteOffset: 8, as: UInt64.self))
                    if round >= warmupRounds && t2 >= t0 {
                        let rtt = t2 - t0
                        rtts.append(rtt)
                        let mid = t0 + (rtt / 2)
                        let off = Int64(bitPattern: tPeer) &- Int64(bitPattern: mid)
                        if rtt < minRtt {
                            minRtt = rtt
                            offsetsAtMin = off
                        }
                    }
                } else if rank.rawValue == responder {
                    _ = try sockPrev.recvFrame(
                        expectedType: .allGather, expectedSequenceID: seqReq,
                        expectedDigestPrefix: digestPrefix, expectedLayer: 0xFD,
                        expectedHop: 0, expectedLength: 16, payloadBuffer: buf,
                        expectedSenderRank: initiator
                    )
                    let tPeer = CausalProfiler.nowNanoseconds()
                    buf.storeBytes(of: tPeer.littleEndian, toByteOffset: 8, as: UInt64.self)
                    let hdrResp = WireFrameHeader(
                        messageType: .allGather, senderRank: rank, hopIndex: 1, layer: 0xFD,
                        payloadLength: 16, sequenceID: seqResp, clusterDigestPrefix: digestPrefix
                    )
                    try sockPrev.sendFrame(header: hdrResp, payload: buf)
                }
            }
            if rank.rawValue == initiator, !rtts.isEmpty {
                let sorted = rtts.sorted()
                let med = sorted[sorted.count / 2]
                results.append(
                    CausalClockLinkSample(
                        neighborRank: nextRank,
                        rttMinNs: minRtt,
                        rttMedianNs: med,
                        estimatedPeerMinusSelfNs: offsetsAtMin,
                        halfRttBoundNs: minRtt / 2
                    ))
                CausalProfiler.shared.record(
                    op: .calibrationPing, flags: CausalEventFlags.instant,
                    layer: 0xFD, tokenPos: 0xFFFF_FFFE,
                    auxID: UInt32(truncatingIfNeeded: minRtt), cbID: UInt32(nextRank)
                )
            }
            _ = prevRank
        }
        try checkpointBarrier(position: 0x7FFF_0002)
        return results
    }

    /// Deterministic global greedy argmax over `(logit, token)` with smaller `token` tie-break.
    /// Fails closed when no rank supplies a non-NaN candidate (e.g. all-NaN logits or sentinel `token == UInt32.max`).
    public func globalArgmax(
        localLogit: Float,
        localToken: UInt32
    ) throws -> (logit: Float, token: UInt32) {
        var localPair = (localLogit.bitPattern.littleEndian, localToken.littleEndian)
        var gathered = [UInt8](repeating: 0, count: 32)
        try withUnsafeBytes(of: &localPair) { localRaw in
            try gathered.withUnsafeMutableBytes { outRaw in
                guard let localRawBase = localRaw.baseAddress, let outRawBase = outRaw.baseAddress else {
                    throw TransportError.invalidElementCount(0)
                }
                try allGather(
                    local: localRawBase,
                    output: outRawBase,
                    chunkBytes: 8,
                    layer: 0xFF
                )
            }
        }
        var bestLogit = -Float.infinity
        var bestToken = UInt32.max
        var foundCandidate = false
        gathered.withUnsafeBytes { raw in
            for r in 0..<4 {
                let off = r * 8
                let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                let tok = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self))
                let logit = Float(bitPattern: bits)
                guard !logit.isNaN, tok != UInt32.max else { continue }
                if !foundCandidate || logit > bestLogit || (logit == bestLogit && tok < bestToken) {
                    bestLogit = logit
                    bestToken = tok
                    foundCandidate = true
                }
            }
        }
        guard foundCandidate, bestLogit.isFinite else {
            throw TransportError.ioFailed(operation: "globalArgmax.nonFinite", errno: EINVAL)
        }
        return (bestLogit, bestToken)
    }

    private func sourcePointer(forRank target: Rank, selfPtr: UnsafeRawPointer) -> UnsafeRawPointer {
        let diff = (Int(target.rawValue) - Int(rank.rawValue) + 4) & 3
        switch diff {
        case 0: return selfPtr
        case 1: return UnsafeRawPointer(bNext)
        case 2: return UnsafeRawPointer(bOpp)
        default: return UnsafeRawPointer(bPrev)
        }
    }

    @discardableResult
    private func twoHopGather(
        local: UnsafeRawPointer,
        byteCount: Int,
        messageType: WireMessageType,
        layer: UInt8,
        causalPhaseFlags: UInt8 = CausalEventFlags.ringPhaseAttn
    ) throws -> UInt32 {
        let lenU32 = UInt32(byteCount)
        let seq1 = nextSeq()
        let seq32 = UInt32(truncatingIfNeeded: seq1)
        let cp = CausalProfiler.shared
        let prof = cp.enabled
        if Self.traceEnabled {
            BidirectionalRingTransport.trace("gather type=\(messageType.rawValue) layer=\(layer) seq=\(seq1) bytes=\(byteCount)")
        }
        let hdr1 = WireFrameHeader(
            messageType: messageType,
            senderRank: rank,
            hopIndex: 0,
            layer: layer,
            payloadLength: lenU32,
            sequenceID: seq1,
            clusterDigestPrefix: digestPrefix
        )
        let seq2 = nextSeq()
        let hdr2 = WireFrameHeader(
            messageType: messageType,
            senderRank: rank,
            hopIndex: 1,
            layer: layer,
            payloadLength: lenU32,
            sequenceID: seq2,
            clusterDigestPrefix: digestPrefix
        )
        if Self.syncInlineEnabled,
            byteCount <= Self.inlinePayloadLimit,
            sockNext.supportsNonBlockingInlineSend,
            sockPrev.supportsNonBlockingInlineSend
        {
            let inlineStart = DispatchTime.now().uptimeNanoseconds
            if prof {
                cp.record(op: .ringSendInit, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32)
            }
            let sendGroup = DispatchGroup()
            let sendErrors = FirstErrorBox()
            if Self.parallelInitialSend {
                let payload = SendableRawPtr(local)
                sendGroup.enter()
                dispatchSendNext { [sockNext] in
                    defer { sendGroup.leave() }
                    do {
                        try sockNext.sendFrame(header: hdr1, payload: payload.ptr)
                    } catch { sendErrors.record(error) }
                }
                sendGroup.enter()
                dispatchSendPrev { [sockPrev] in
                    defer { sendGroup.leave() }
                    do {
                        try sockPrev.sendFrame(header: hdr1, payload: payload.ptr)
                    } catch { sendErrors.record(error) }
                }
            } else {
                try sockNext.sendFrame(header: hdr1, payload: local)
                try sockPrev.sendFrame(header: hdr1, payload: local)
            }
            let afterFirstSends = DispatchTime.now().uptimeNanoseconds
            if prof {
                cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.start | causalPhaseFlags, layer: layer, auxID: seq32)
            }
            _ = try sockPrev.recvFrame(
                expectedType: messageType,
                expectedSequenceID: seq1,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 0,
                expectedLength: lenU32,
                payloadBuffer: bPrev,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            let afterRecvPrevHop0 = DispatchTime.now().uptimeNanoseconds
            if Self.parallelInitialSend {
                sendGroup.wait()
                try sendErrors.throwIfPresent()
            }
            if prof {
                let ts = CausalProfiler.nowNanoseconds()
                cp.record(
                    op: .ringHop1RecvPrev, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
                cp.record(
                    op: .ringRelaySend, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            }
            // Pipeline Hop 1 TX immediately once `bPrev` arrives (before waiting on `sockNext` Hop 0 RX)!
            try sockNext.sendFrame(header: hdr2, payload: bPrev)
            let afterRelaySend = DispatchTime.now().uptimeNanoseconds
            _ = try sockNext.recvFrame(
                expectedType: messageType,
                expectedSequenceID: seq1,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 0,
                expectedLength: lenU32,
                payloadBuffer: bNext,
                expectedSenderRank: (self.rank.rawValue + 1) & 3
            )
            let afterRecvNextHop0 = DispatchTime.now().uptimeNanoseconds
            if prof {
                cp.record(op: .ringHop1RecvNext, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32)
            }
            _ = try sockPrev.recvFrame(
                expectedType: messageType,
                expectedSequenceID: seq2,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: layer,
                expectedHop: 1,
                expectedLength: lenU32,
                payloadBuffer: bOpp,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            let afterRecvPrevHop1 = DispatchTime.now().uptimeNanoseconds
            if phaseTimingEnabled {
                let phases: [(String, UInt64)] = [
                    ("send_initial", afterFirstSends - inlineStart),
                    ("recv_prev_hop0", afterRecvPrevHop0 - afterFirstSends),
                    ("relay_send", afterRelaySend - afterRecvPrevHop0),
                    ("recv_next_hop0", afterRecvNextHop0 - afterRelaySend),
                    ("recv_prev_hop1", afterRecvPrevHop1 - afterRecvNextHop0),
                    ("total", afterRecvPrevHop1 - inlineStart),
                ]
                for (name, value) in phases {
                    phaseSamples[name, default: []].append(value)
                }
            }
            if prof {
                let ts = CausalProfiler.nowNanoseconds()
                cp.record(
                    op: .ringHop2Recv, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
                cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.end | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            }
            return seq32
        }
        if prof {
            cp.record(op: .ringSendInit, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32)
            cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.start | causalPhaseFlags, layer: layer, auxID: seq32)
        }
        let isBulk = byteCount > Self.inlinePayloadLimit
        let half = byteCount / 2
        let split =
            stripedRelayNegotiated && isBulk && byteCount.isMultiple(of: 2)
            && half <= Self.inlinePayloadLimit
        let pipelineForward =
            isBulk && !split
            && sockNext.supportsNonBlockingInlineSend && sockPrev.supportsNonBlockingInlineSend
        if split {
            var halfHeader = hdr2
            halfHeader.payloadLength = UInt32(half)
            try splitBiExchange(
                firstHeader: hdr1, secondHeader: halfHeader, local: local, half: half,
                expectedType: messageType
            )
            if prof {
                let ts = CausalProfiler.nowNanoseconds()
                cp.record(
                    op: .ringHop2Recv, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
                cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.end | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            }
            return seq32
        }
        try biExchange(
            hdrNext: hdr1, sNext: local,
            hdrPrev: hdr1, sPrev: local,
            expectedType: messageType, seq: seq1, expectedLen: lenU32,
            rPrev: bPrev, rNext: bNext, forwardHeader: pipelineForward ? hdr2 : nil
        )
        if pipelineForward {
            if prof {
                let ts = CausalProfiler.nowNanoseconds()
                cp.record(
                    op: .ringHop2Recv, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
                cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.end | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            }
            return seq32
        }
        if prof {
            let ts = CausalProfiler.nowNanoseconds()
            cp.record(
                op: .ringHop1RecvPrev, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            cp.record(
                op: .ringHop1RecvNext, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            cp.record(op: .ringRelaySend, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
        }
        try uniExchange(
            hdrNext: hdr2, sNext: bPrev,
            expectedType: messageType, seq: seq2, expectedLen: lenU32,
            rPrev: bOpp
        )
        if prof {
            let ts = CausalProfiler.nowNanoseconds()
            cp.record(op: .ringHop2Recv, flags: CausalEventFlags.instant | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
            cp.record(op: .cpuRingPollWait, flags: CausalEventFlags.end | causalPhaseFlags, layer: layer, auxID: seq32, timestampNs: ts)
        }
        return seq32
    }

    private func splitBiExchange(
        firstHeader: WireFrameHeader,
        secondHeader: WireFrameHeader,
        local: UnsafeRawPointer,
        half: Int,
        expectedType: WireMessageType
    ) throws {
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pLocal = SendableRawPtr(local)
        let pBNext = SendableMutPtr(bNext)
        let pBOpp = SendableMutPtr(bOpp)
        let expectedLength = UInt32(half)

        grp.enter()
        dispatchSendNext { [sockNext] in
            defer { grp.leave() }
            do { try sockNext.sendFrame(header: firstHeader, payload: pLocal.ptr) } catch { errBox.record(error) }
        }
        grp.enter()
        dispatchSendPrev { [sockPrev] in
            defer { grp.leave() }
            do { try sockPrev.sendFrame(header: firstHeader, payload: pLocal.ptr) } catch { errBox.record(error) }
        }
        let sendPrevWorker = wSendPrev
        let sendPrevQueue = qSendPrev
        grp.enter()
        dispatchRecvNext { [sockNext, sockPrev, digestPrefix, pBNext, pBOpp, rank] in
            defer { grp.leave() }
            do {
                _ = try sockNext.recvFrame(
                    expectedType: expectedType, expectedSequenceID: firstHeader.sequenceID,
                    expectedDigestPrefix: digestPrefix, expectedLayer: firstHeader.layer,
                    expectedHop: firstHeader.hopIndex, expectedLength: firstHeader.payloadLength,
                    payloadBuffer: pBNext.ptr, expectedSenderRank: (rank.rawValue + 1) & 3
                )
                let relay = SendableRawPtr(pBNext.ptr.advanced(by: half))
                grp.enter()
                let sendSecondHop: @Sendable () -> Void = { [sockPrev] in
                    defer { grp.leave() }
                    do { try sockPrev.sendFrame(header: secondHeader, payload: relay.ptr) } catch { errBox.record(error) }
                }
                if let sendPrevWorker {
                    sendPrevWorker.async(sendSecondHop)
                } else {
                    sendPrevQueue.async {
                        AppleSiliconThreading.pinCurrentThreadToPCore(affinityTag: 3)
                        sendSecondHop()
                    }
                }
                try errBox.throwIfPresent()
                _ = try sockNext.recvFrame(
                    expectedType: expectedType, expectedSequenceID: secondHeader.sequenceID,
                    expectedDigestPrefix: digestPrefix, expectedLayer: secondHeader.layer,
                    expectedHop: secondHeader.hopIndex, expectedLength: expectedLength,
                    payloadBuffer: pBOpp.ptr.advanced(by: half),
                    expectedSenderRank: (rank.rawValue + 1) & 3
                )
            } catch { errBox.record(error) }
        }

        do {
            _ = try sockPrev.recvFrame(
                expectedType: expectedType, expectedSequenceID: firstHeader.sequenceID,
                expectedDigestPrefix: digestPrefix, expectedLayer: firstHeader.layer,
                expectedHop: firstHeader.hopIndex, expectedLength: firstHeader.payloadLength,
                payloadBuffer: bPrev, expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            let relay = SendableRawPtr(bPrev)
            grp.enter()
            dispatchSendNext { [sockNext] in
                defer { grp.leave() }
                do { try sockNext.sendFrame(header: secondHeader, payload: relay.ptr) } catch { errBox.record(error) }
            }
            try errBox.throwIfPresent()
            _ = try sockPrev.recvFrame(
                expectedType: expectedType, expectedSequenceID: secondHeader.sequenceID,
                expectedDigestPrefix: digestPrefix, expectedLayer: secondHeader.layer,
                expectedHop: secondHeader.hopIndex, expectedLength: expectedLength,
                payloadBuffer: bOpp, expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
        } catch { errBox.record(error) }
        grp.wait()
        try errBox.throwIfPresent()
    }

    private func biExchange(
        hdrNext: WireFrameHeader, sNext: UnsafeRawPointer,
        hdrPrev: WireFrameHeader, sPrev: UnsafeRawPointer,
        expectedType: WireMessageType, seq: UInt64, expectedLen: UInt32,
        rPrev: UnsafeMutableRawPointer, rNext: UnsafeMutableRawPointer,
        forwardHeader: WireFrameHeader? = nil
    ) throws {
        if Self.syncInlineEnabled,
            Int(expectedLen) <= Self.inlinePayloadLimit,
            sockNext.supportsNonBlockingInlineSend,
            sockPrev.supportsNonBlockingInlineSend
        {
            try sockNext.sendFrame(header: hdrNext, payload: sNext)
            try sockPrev.sendFrame(header: hdrPrev, payload: sPrev)
            _ = try sockPrev.recvFrame(
                expectedType: expectedType,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: hdrNext.layer,
                expectedHop: hdrNext.hopIndex,
                expectedLength: expectedLen,
                payloadBuffer: rPrev,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            _ = try sockNext.recvFrame(
                expectedType: expectedType,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: hdrNext.layer,
                expectedHop: hdrNext.hopIndex,
                expectedLength: expectedLen,
                payloadBuffer: rNext,
                expectedSenderRank: (self.rank.rawValue + 1) & 3
            )
            return
        }
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(sNext)
        let pSPrev = SendableRawPtr(sPrev)
        let pRNext = SendableMutPtr(rNext)

        grp.enter()
        dispatchSendNext { [sockNext] in
            do { try sockNext.sendFrame(header: hdrNext, payload: pSNext.ptr) } catch { errBox.record(error) }
            grp.leave()
        }
        grp.enter()
        dispatchSendPrev { [sockPrev] in
            do { try sockPrev.sendFrame(header: hdrPrev, payload: pSPrev.ptr) } catch { errBox.record(error) }
            grp.leave()
        }
        let expectedNextSender = (self.rank.rawValue + 1) & 3
        grp.enter()
        dispatchRecvNext { [sockNext, digestPrefix] in
            do {
                _ = try sockNext.recvFrame(
                    expectedType: expectedType,
                    expectedSequenceID: seq,
                    expectedDigestPrefix: digestPrefix,
                    expectedLayer: hdrNext.layer,
                    expectedHop: hdrNext.hopIndex,
                    expectedLength: expectedLen,
                    payloadBuffer: pRNext.ptr,
                    expectedSenderRank: expectedNextSender
                )
            } catch { errBox.record(error) }
            grp.leave()
        }

        do {
            _ = try sockPrev.recvFrame(
                expectedType: expectedType,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: hdrNext.layer,
                expectedHop: hdrNext.hopIndex,
                expectedLength: expectedLen,
                payloadBuffer: rPrev,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            if let forwardHeader {
                // Both sends use the same serial queue, so the forwarded payload
                // follows this rank's first hop even when its DONE arrives late.
                let forward = SendableRawPtr(rPrev)
                grp.enter()
                dispatchSendNext { [sockNext] in
                    defer { grp.leave() }
                    do {
                        try errBox.throwIfPresent()
                        try sockNext.sendFrame(header: forwardHeader, payload: forward.ptr)
                    } catch { errBox.record(error) }
                }
                try errBox.throwIfPresent()
                _ = try sockPrev.recvFrame(
                    expectedType: expectedType, expectedSequenceID: forwardHeader.sequenceID,
                    expectedDigestPrefix: digestPrefix, expectedLayer: forwardHeader.layer,
                    expectedHop: forwardHeader.hopIndex, expectedLength: expectedLen,
                    payloadBuffer: bOpp, expectedSenderRank: (rank.rawValue + 3) & 3
                )
            }
        } catch {
            errBox.record(error)
        }
        grp.wait()
        try errBox.throwIfPresent()
    }

    private func uniExchange(
        hdrNext: WireFrameHeader, sNext: UnsafeRawPointer,
        expectedType: WireMessageType, seq: UInt64, expectedLen: UInt32,
        rPrev: UnsafeMutableRawPointer
    ) throws {
        if Self.syncInlineEnabled,
            Int(expectedLen) <= Self.inlinePayloadLimit,
            sockNext.supportsNonBlockingInlineSend
        {
            try sockNext.sendFrame(header: hdrNext, payload: sNext)
            _ = try sockPrev.recvFrame(
                expectedType: expectedType,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: hdrNext.layer,
                expectedHop: hdrNext.hopIndex,
                expectedLength: expectedLen,
                payloadBuffer: rPrev,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
            return
        }
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(sNext)

        grp.enter()
        dispatchSendNext { [sockNext] in
            do { try sockNext.sendFrame(header: hdrNext, payload: pSNext.ptr) } catch { errBox.record(error) }
            grp.leave()
        }
        do {
            _ = try sockPrev.recvFrame(
                expectedType: expectedType,
                expectedSequenceID: seq,
                expectedDigestPrefix: digestPrefix,
                expectedLayer: hdrNext.layer,
                expectedHop: hdrNext.hopIndex,
                expectedLength: expectedLen,
                payloadBuffer: rPrev,
                expectedSenderRank: (self.rank.rawValue + 3) & 3
            )
        } catch {
            errBox.record(error)
        }
        grp.wait()
        try errBox.throwIfPresent()
    }
}

private struct SendableRawPtr: @unchecked Sendable {
    let ptr: UnsafeRawPointer
    init(_ ptr: UnsafeRawPointer) { self.ptr = ptr }
}

private struct SendableMutPtr: @unchecked Sendable {
    let ptr: UnsafeMutableRawPointer
    init(_ ptr: UnsafeMutableRawPointer) { self.ptr = ptr }
}

private final class FirstErrorBox: @unchecked Sendable {
    private let lock = NSLock()
    private var first: Error?

    func record(_ error: Error) {
        lock.lock()
        if first == nil { first = error }
        lock.unlock()
    }

    func throwIfPresent() throws {
        lock.lock()
        let e = first
        lock.unlock()
        if let e { throw e }
    }
}
