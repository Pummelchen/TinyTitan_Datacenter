import Foundation
import Core

/// Uniform Bidirectional 2-Hop Ring transport for Plan V3 (M1-3).
///
/// Uses dedicated high-priority `DispatchQueue`s (never Swift cooperative-pool actors)
/// and preallocated 64-byte-aligned scratch buffers for zero per-token allocation.
public final class BidirectionalRingTransport: @unchecked Sendable {
    public static let traceEnabled = ProcessInfo.processInfo.environment["TTDD_RING_TRACE"] != nil
    private static let useFP32Wire = ProcessInfo.processInfo.environment["TTDD_RING_FP32"] == "1"
    public static func trace(_ message: String) {
        FileHandle.standardError.write(Data("RINGTRACE \(message)\n".utf8))
    }

    public let rank: Rank
    public let clusterDigest: Digest
    public let digestPrefix: UInt64
    public let maxPayloadBytes: Int

    private let sockNext: any FrameChannel
    private let sockPrev: any FrameChannel

    private let qSendNext: DispatchQueue
    private let qSendPrev: DispatchQueue
    private let qRecvNext: DispatchQueue

    private let bPrev: UnsafeMutableRawPointer
    private let bNext: UnsafeMutableRawPointer
    private let bOpp: UnsafeMutableRawPointer
    private let bLocalFP16: UnsafeMutablePointer<Float16>
    private var sequenceID: UInt64 = 1

    public init(
        rank: Rank,
        clusterDigest: Digest,
        sockNext: any FrameChannel,
        sockPrev: any FrameChannel,
        maxPayloadBytes: Int
    ) {
        self.rank = rank
        self.clusterDigest = clusterDigest
        self.digestPrefix = WireFrameHeader.digestPrefix(from: clusterDigest)
        self.sockNext = sockNext
        self.sockPrev = sockPrev
        self.maxPayloadBytes = maxPayloadBytes
        self.qSendNext = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).sendNext", qos: .userInteractive)
        self.qSendPrev = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).sendPrev", qos: .userInteractive)
        self.qRecvNext = DispatchQueue(label: "ttdd.ring.r\(rank.rawValue).recvNext", qos: .userInteractive)
        self.bPrev = UnsafeMutableRawPointer.allocate(byteCount: maxPayloadBytes, alignment: 64)
        self.bNext = UnsafeMutableRawPointer.allocate(byteCount: maxPayloadBytes, alignment: 64)
        self.bOpp = UnsafeMutableRawPointer.allocate(byteCount: maxPayloadBytes, alignment: 64)
        self.bLocalFP16 = UnsafeMutablePointer<Float16>.allocate(capacity: 2560 * 32)
    }

    deinit {
        sockNext.close()
        sockPrev.close()
        bPrev.deallocate()
        bNext.deallocate()
        bOpp.deallocate()
        bLocalFP16.deallocate()
    }

    public func close() {
        sockNext.close()
        sockPrev.close()
    }

    public func abort() throws {
        if Self.traceEnabled { BidirectionalRingTransport.trace("ABORT injected (seq=\(sequenceID))") }
        let header = WireFrameHeader(
            messageType: .abort, senderRank: rank, hopIndex: 0, layer: 0xFF,
            payloadLength: 0, sequenceID: nextSeq(), clusterDigestPrefix: digestPrefix
        )
        var errors: [String] = []
        do { try sockNext.sendFrame(header: header, payload: nil) } catch { errors.append("\(error)") }
        do { try sockPrev.sendFrame(header: header, payload: nil) } catch { errors.append("\(error)") }
        guard errors.isEmpty else { throw TransportError.abortFailed(errors.joined(separator: "; ")) }
    }

    public func checkpointBarrier(position: Int) throws {
        guard position >= 0, position <= Int(UInt32.max) else {
            throw TransportError.checkpointMismatch(position)
        }
        var local = UInt32(position).littleEndian
        var gathered = [UInt32](repeating: 0, count: 4)
        try withUnsafeBytes(of: &local) { source in
            try gathered.withUnsafeMutableBytes { output in
                try allGather(
                    local: source.baseAddress!, output: output.baseAddress!,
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
        return s
    }

    public func performHandshake() throws {
        let seq = nextSeq()
        let hdr = WireFrameHeader(
            messageType: .handshake,
            senderRank: rank,
            hopIndex: 0,
            layer: 0xFF,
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

        try biExchange(
            hdrNext: hdr, sNext: sendBuf,
            hdrPrev: hdr, sPrev: sendBuf,
            expectedType: .handshake, seq: seq, expectedLen: 32,
            rPrev: recvPrevBuf, rNext: recvNextBuf
        )
        let dPrev = Data(bytes: recvPrevBuf, count: 32)
        let dNext = Data(bytes: recvNextBuf, count: 32)
        guard dPrev == clusterDigest.bytes, dNext == clusterDigest.bytes else {
            throw TransportError.clusterDigestMismatch
        }
    }

    /// Performs a 2-hop bidirectional all-gather into `(ptr, bPrev, bNext, bOpp)` and reduces
    /// in fixed rank order `((p0 + p1) + (p2 + p3))` so all 4 ranks produce bit-identical FP32.
    public func allReduceFP32(
        inPlace ptr: UnsafeMutablePointer<Float>,
        count: Int,
        layer: UInt8 = 0xFF
    ) throws {
        // Fast 1-frame FP16 wire path for hiddenDim=2560 (5,120 B + 32 B hdr <= 8,832 B -> single L2 inline frame!).
        // Attention outputs are already FP16-rounded and MoE outputs are FP16-rounded right after; verified against exact 5/5 gate.
        if count > 0 && count % 2560 == 0 && count <= 2560 * 32 && !Self.useFP32Wire {
            let fp16Bytes = count * MemoryLayout<Float16>.size
            let pSelfMut = bLocalFP16
            for i in 0..<count { pSelfMut[i] = Float16(ptr[i]) }
            try twoHopGather(local: UnsafeRawPointer(pSelfMut), byteCount: fp16Bytes, messageType: .allReduce, layer: layer)
            let pSelf = UnsafePointer(pSelfMut)
            let pPrev = bPrev.assumingMemoryBound(to: Float16.self)
            let pNext = bNext.assumingMemoryBound(to: Float16.self)
            let pOpp = bOpp.assumingMemoryBound(to: Float16.self)
            let (p0, p1, p2, p3): (UnsafePointer<Float16>, UnsafePointer<Float16>, UnsafePointer<Float16>, UnsafePointer<Float16>)
            switch rank.rawValue {
            case 0: (p0, p1, p2, p3) = (pSelf, UnsafePointer(pNext), UnsafePointer(pOpp), UnsafePointer(pPrev))
            case 1: (p0, p1, p2, p3) = (UnsafePointer(pPrev), pSelf, UnsafePointer(pNext), UnsafePointer(pOpp))
            case 2: (p0, p1, p2, p3) = (UnsafePointer(pOpp), UnsafePointer(pPrev), pSelf, UnsafePointer(pNext))
            default: (p0, p1, p2, p3) = (UnsafePointer(pNext), UnsafePointer(pOpp), UnsafePointer(pPrev), pSelf)
            }
            for i in 0..<count {
                ptr[i] = (Float(p0[i]) + Float(p1[i])) + (Float(p2[i]) + Float(p3[i]))
            }
            return
        }
        let byteCount = count * MemoryLayout<Float>.size
        guard byteCount <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: byteCount, capacity: maxPayloadBytes)
        }
        try twoHopGather(local: ptr, byteCount: byteCount, messageType: .allReduce, layer: layer)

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

        for i in 0..<count {
            ptr[i] = (p0[i] + p1[i]) + (p2[i] + p3[i])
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
        guard byteCount <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: byteCount, capacity: maxPayloadBytes)
        }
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
        qSendNext.async { [sockNext] in
            do { try sockNext.sendFrame(header: hdr, payload: pSNext.ptr) }
            catch { errBox.record(error) }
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
        guard byteCount <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: byteCount, capacity: maxPayloadBytes)
        }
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
            qSendNext.async { [sockNext] in
                do { try sockNext.sendFrame(header: hdr, payload: pSNext.ptr) }
                catch { errBox.record(error) }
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
        guard byteCount <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: byteCount, capacity: maxPayloadBytes)
        }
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
        guard byteCount <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: byteCount, capacity: maxPayloadBytes)
        }
        let dist = (Int(rank.rawValue) - Int(root.rawValue) + 4) & 3
        let seq1 = nextSeq()
        let seq2 = nextSeq()
        let lenU32 = UInt32(byteCount)
        nonisolated(unsafe) let bufPtr = buffer

        // Hop 1: dist==0 sends CW (to dist==1) & CCW (to dist==3) in parallel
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
            let errBox = FirstErrorBox()
            let grp = DispatchGroup()
            let pSend = SendableRawPtr(bufPtr)
            grp.enter()
            qSendNext.async { [sockNext] in
                defer { grp.leave() }
                do { try sockNext.sendFrame(header: hdr, payload: pSend.ptr) } catch { errBox.record(error) }
            }
            grp.enter()
            qSendPrev.async { [sockPrev] in
                defer { grp.leave() }
                do { try sockPrev.sendFrame(header: hdr, payload: pSend.ptr) } catch { errBox.record(error) }
            }
            grp.wait()
            try errBox.throwIfPresent()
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
    public func allGather(
        local: UnsafeRawPointer,
        output: UnsafeMutableRawPointer,
        chunkBytes: Int,
        layer: UInt8 = 0xFF
    ) throws {
        guard chunkBytes <= maxPayloadBytes else {
            throw TransportError.bufferCapacityExceeded(required: chunkBytes, capacity: maxPayloadBytes)
        }
        try twoHopGather(local: local, byteCount: chunkBytes, messageType: .allGather, layer: layer)
        for r in UInt8(0)..<UInt8(4) {
            let src = sourcePointer(forRank: Rank(rawValue: r)!, selfPtr: local)
            memcpy(output.advanced(by: Int(r) * chunkBytes), src, chunkBytes)
        }
    }

    /// Deterministic global greedy argmax over `(logit, token)` with smaller `token` tie-break.
    public func globalArgmax(
        localLogit: Float,
        localToken: UInt32
    ) throws -> (logit: Float, token: UInt32) {
        var localPair = (localLogit.bitPattern.littleEndian, localToken.littleEndian)
        var gathered = [UInt8](repeating: 0, count: 32)
        try withUnsafeBytes(of: &localPair) { localRaw in
            try gathered.withUnsafeMutableBytes { outRaw in
                try allGather(
                    local: localRaw.baseAddress!,
                    output: outRaw.baseAddress!,
                    chunkBytes: 8,
                    layer: 0xFF
                )
            }
        }
        var bestLogit = -Float.infinity
        var bestToken = UInt32.max
        gathered.withUnsafeBytes { raw in
            for r in 0..<4 {
                let off = r * 8
                let bits = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: off, as: UInt32.self))
                let tok = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: off + 4, as: UInt32.self))
                let logit = Float(bitPattern: bits)
                if logit > bestLogit || (logit == bestLogit && tok < bestToken) {
                    bestLogit = logit
                    bestToken = tok
                }
            }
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

    private func twoHopGather(
        local: UnsafeRawPointer,
        byteCount: Int,
        messageType: WireMessageType,
        layer: UInt8
    ) throws {
        let lenU32 = UInt32(byteCount)
        let seq1 = nextSeq()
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
        try biExchange(
            hdrNext: hdr1, sNext: local,
            hdrPrev: hdr1, sPrev: local,
            expectedType: messageType, seq: seq1, expectedLen: lenU32,
            rPrev: bPrev, rNext: bNext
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
        try uniExchange(
            hdrNext: hdr2, sNext: bPrev,
            expectedType: messageType, seq: seq2, expectedLen: lenU32,
            rPrev: bOpp
        )
    }

    private func biExchange(
        hdrNext: WireFrameHeader, sNext: UnsafeRawPointer,
        hdrPrev: WireFrameHeader, sPrev: UnsafeRawPointer,
        expectedType: WireMessageType, seq: UInt64, expectedLen: UInt32,
        rPrev: UnsafeMutableRawPointer, rNext: UnsafeMutableRawPointer
    ) throws {
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(sNext)
        let pSPrev = SendableRawPtr(sPrev)
        let pRNext = SendableMutPtr(rNext)

        grp.enter()
        qSendNext.async { [sockNext] in
            do { try sockNext.sendFrame(header: hdrNext, payload: pSNext.ptr) }
            catch { errBox.record(error) }
            grp.leave()
        }
        grp.enter()
        qSendPrev.async { [sockPrev] in
            do { try sockPrev.sendFrame(header: hdrPrev, payload: pSPrev.ptr) }
            catch { errBox.record(error) }
            grp.leave()
        }
        grp.enter()
        qRecvNext.async { [sockNext, digestPrefix] in
            do {
                _ = try sockNext.recvFrame(
                    expectedType: expectedType,
                    expectedSequenceID: seq,
                    expectedDigestPrefix: digestPrefix,
                    expectedLayer: hdrNext.layer,
                    expectedHop: hdrNext.hopIndex,
                    expectedLength: expectedLen,
                    payloadBuffer: pRNext.ptr,
                    expectedSenderRank: (self.rank.rawValue + 1) & 3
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
        let grp = DispatchGroup()
        let errBox = FirstErrorBox()
        let pSNext = SendableRawPtr(sNext)

        grp.enter()
        qSendNext.async { [sockNext] in
            do { try sockNext.sendFrame(header: hdrNext, payload: pSNext.ptr) }
            catch { errBox.record(error) }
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
