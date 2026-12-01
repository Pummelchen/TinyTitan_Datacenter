import Foundation
import Core

/// Uniform Bidirectional 2-Hop Ring transport for Plan V3 (M1-3).
///
/// Uses dedicated high-priority `DispatchQueue`s (never Swift cooperative-pool actors)
/// and preallocated 64-byte-aligned scratch buffers for zero per-token allocation.
public final class BidirectionalRingTransport: @unchecked Sendable {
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
    private var sequenceID: UInt64 = 1

    private init(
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
    }

    deinit {
        sockNext.close()
        sockPrev.close()
        bPrev.deallocate()
        bNext.deallocate()
        bOpp.deallocate()
    }

    /// Connects to neighbors in `topology` and authenticates the full 32-byte `clusterDigest`.
    public static func connect(
        rank: Rank,
        topology: RingTopology,
        clusterDigest: Digest,
        maxPayloadBytes: Int = 128 * 1024,
        timeoutSeconds: Int = 10
    ) throws -> BidirectionalRingTransport {
        if topology.requiresThunderboltValidation {
            let validated = try RingTopology.validatedProductionThunderbolt(
                rank: rank, port: topology.endpoints(for: rank).connectNextPort
            )
            guard topology == validated else { throw ThunderboltDiscoveryError.topologyMismatch }
        }
        let ep = topology.endpoints(for: rank)
        let grp = DispatchGroup()
        let acceptBox = ResultBox<DirectSocket>()

        grp.enter()
        DispatchQueue.global(qos: .userInteractive).async {
            do {
                let s = try DirectSocket.listenAndAccept(
                    bindIP: ep.bindPrevIP,
                    port: ep.bindPrevPort,
                    timeoutSeconds: timeoutSeconds
                )
                acceptBox.set(.success(s))
            } catch {
                acceptBox.set(.failure(error))
            }
            grp.leave()
        }

        usleep(20_000)
        let sockNext = try DirectSocket.connect(
            remoteIP: ep.connectNextIP,
            port: ep.connectNextPort,
            timeoutSeconds: timeoutSeconds
        )
        grp.wait()
        let sockPrev = try acceptBox.get()

        let transport = BidirectionalRingTransport(
            rank: rank,
            clusterDigest: clusterDigest,
            sockNext: sockNext,
            sockPrev: sockPrev,
            maxPayloadBytes: maxPayloadBytes
        )
        try transport.performHandshake()
        return transport
    }

    public func close() {
        sockNext.close()
        sockPrev.close()
    }

    public func abort() throws {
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

    private func performHandshake() throws {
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

private final class ResultBox<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var result: Result<T, Error>?

    func set(_ value: Result<T, Error>) {
        lock.lock()
        result = value
        lock.unlock()
    }

    func get() throws -> T {
        lock.lock()
        defer { lock.unlock() }
        return try result!.get()
    }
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
