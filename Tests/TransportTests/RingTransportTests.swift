import Foundation
import XCTest
import Core
@testable import Transport

final class RingTransportTests: XCTestCase {
    func testWireFrameHeaderRoundTripsAndRejectsCorruption() throws {
        let digest = Digest.sha256(Data("cluster-v3".utf8))
        let prefix = WireFrameHeader.digestPrefix(from: digest)
        let original = WireFrameHeader(
            messageType: .allReduce,
            senderRank: Rank(rawValue: 2)!,
            hopIndex: 1,
            layer: 17,
            flags: 3,
            payloadLength: 10240,
            sequenceID: 42,
            clusterDigestPrefix: prefix
        )

        var bytes = [UInt8](repeating: 0, count: WireFrameHeader.byteCount)
        bytes.withUnsafeMutableBytes { original.encode(into: $0.baseAddress!) }
        let decoded = try bytes.withUnsafeBytes { try WireFrameHeader.decode(from: $0.baseAddress!) }
        XCTAssertEqual(decoded, original)

        // Corrupt magic
        var badMagic = bytes
        badMagic[0] ^= 0xFF
        XCTAssertThrowsError(try badMagic.withUnsafeBytes { try WireFrameHeader.decode(from: $0.baseAddress!) })

        // Wrong protocol version
        var badVer = bytes
        badVer[4] = 99
        XCTAssertThrowsError(try badVer.withUnsafeBytes { try WireFrameHeader.decode(from: $0.baseAddress!) })

        // Oversized payload
        var huge = bytes
        huge.withUnsafeMutableBytes {
            $0.storeBytes(of: (WireFrameHeader.maxPayloadBytes + 1).littleEndian, toByteOffset: 12, as: UInt32.self)
        }
        XCTAssertThrowsError(try huge.withUnsafeBytes { try WireFrameHeader.decode(from: $0.baseAddress!) })
    }

    func testFourRankLoopbackAllReduceBroadcastAllGatherAndArgmax() throws {
        let digest = Digest.sha256(Data("loopback-ring-v3".utf8))
        let topology = RingTopology.loopback(basePort: 46100)
        let transports = try connectLoopbackCluster(topology: topology, digests: Array(repeating: digest, count: 4))
        defer { transports.forEach { $0.close() } }

        // 1. Bit-identical FP32 2560-element (10 KiB) allReduce across all 4 ranks
        let count = 2560
        let initialVectors: [[Float]] = (0..<4).map { r in
            (0..<count).map { i in Float(r + 1) * 0.137 + Float(i) * 0.0011 * (r % 2 == 0 ? 1.0 : -0.7) }
        }
        let expected: [Float] = (0..<count).map { i in
            (initialVectors[0][i] + initialVectors[1][i]) + (initialVectors[2][i] + initialVectors[3][i])
        }

        let reduced = try runOnAllFour(transports) { r, t in
            var vec = initialVectors[r]
            try vec.withUnsafeMutableBufferPointer { buf in
                try t.allReduceFP32(inPlace: buf.baseAddress!, count: count, layer: 5)
            }
            return vec
        }
        for r in 0..<4 {
            // Bit-identical across all 4 ranks!
            XCTAssertEqual(reduced[r].map(\.bitPattern), expected.map(\.bitPattern), "rank \(r) diverged")
        }

        // 2. Broadcast 10 KiB from rank 2
        let payload = (0..<10240).map { UInt8($0 & 0xFF) }
        let bcast = try runOnAllFour(transports) { r, t in
            var buf = r == 2 ? payload : [UInt8](repeating: 0, count: 10240)
            try buf.withUnsafeMutableBytes { raw in
                try t.broadcast(root: Rank(rawValue: 2)!, buffer: raw.baseAddress!, byteCount: 10240)
            }
            return buf
        }
        for r in 0..<4 {
            XCTAssertEqual(bcast[r], payload)
        }

        // 3. PLE-style 5 KiB allGather (1280 B per rank)
        let gathered = try runOnAllFour(transports) { r, t in
            let local = [UInt8](repeating: UInt8(r + 10), count: 1280)
            var out = [UInt8](repeating: 0, count: 5120)
            try local.withUnsafeBytes { lRaw in
                try out.withUnsafeMutableBytes { oRaw in
                    try t.allGather(local: lRaw.baseAddress!, output: oRaw.baseAddress!, chunkBytes: 1280)
                }
            }
            return out
        }
        for r in 0..<4 {
            for srcRank in 0..<4 {
                let slice = Array(gathered[r][(srcRank * 1280)..<((srcRank + 1) * 1280)])
                XCTAssertEqual(slice, [UInt8](repeating: UInt8(srcRank + 10), count: 1280))
            }
        }

        // 4. Greedy globalArgmax with exact tie-break (smaller token index wins)
        let localPairs: [(Float, UInt32)] = [(3.5, 900), (7.25, 1500), (7.25, 420), (1.0, 12)]
        let argmaxResults = try runOnAllFour(transports) { r, t in
            try t.globalArgmax(localLogit: localPairs[r].0, localToken: localPairs[r].1)
        }
        for r in 0..<4 {
            XCTAssertEqual(argmaxResults[r].logit, 7.25)
            XCTAssertEqual(argmaxResults[r].token, 420)
        }
    }

    func testCheckpointBarrierRequiresSamePositionOnAllFourRanks() throws {
        let digest = Digest.sha256(Data("checkpoint-barrier-v3".utf8))
        let transports = try connectLoopbackCluster(
            topology: RingTopology.loopback(basePort: 46140), digests: Array(repeating: digest, count: 4)
        )
        defer { transports.forEach { $0.close() } }

        XCTAssertNoThrow(try runOnAllFour(transports) { _, transport in
            try transport.checkpointBarrier(position: 32768)
        })
        let mismatches = try runOnAllFour(transports) { rank, transport in
            Result { try transport.checkpointBarrier(position: rank == 2 ? 8 : 7) }
        }
        for (rank, result) in mismatches.enumerated() {
            XCTAssertThrowsError(try result.get()) {
                XCTAssertEqual($0 as? TransportError, .checkpointMismatch(rank == 2 ? 8 : 7))
            }
        }
    }

    func testHandshakeRejectsMismatchedClusterDigest() throws {
        let good = Digest.sha256(Data("good-cluster".utf8))
        let bad = Digest.sha256(Data("bad-cluster".utf8))
        let topology = RingTopology.loopback(basePort: 46120)
        XCTAssertThrowsError(try connectLoopbackCluster(topology: topology, digests: [good, good, bad, good]))
    }

    func testFrameRejectsUnexpectedPeerRank() throws {
        var descriptors = [Int32](repeating: -1, count: 2)
        XCTAssertEqual(descriptors.withUnsafeMutableBufferPointer {
            socketpair(AF_UNIX, SOCK_STREAM, 0, $0.baseAddress!)
        }, 0)
        let sender = DirectSocket(fd: descriptors[0])
        let receiver = DirectSocket(fd: descriptors[1])
        defer { sender.close(); receiver.close() }
        let digest = Digest.sha256(Data("peer-rank".utf8))
        let header = WireFrameHeader(
            messageType: .handshake, senderRank: Rank(rawValue: 2)!, hopIndex: 0,
            layer: 0xFF, payloadLength: 0, sequenceID: 1,
            clusterDigestPrefix: WireFrameHeader.digestPrefix(from: digest)
        )
        try sender.sendFrame(header: header, payload: nil)
        var byte: UInt8 = 0
        XCTAssertThrowsError(try receiver.recvFrame(
            expectedType: .handshake, expectedSequenceID: 1,
            expectedDigestPrefix: WireFrameHeader.digestPrefix(from: digest),
            expectedLength: 0, payloadBuffer: &byte, expectedSenderRank: 1
        )) { XCTAssertEqual($0 as? TransportError, .unexpectedSenderRank(expected: 1, actual: 2)) }
    }

    private func connectLoopbackCluster(
        topology: RingTopology,
        digests: [Digest]
    ) throws -> [BidirectionalRingTransport] {
        let grp = DispatchGroup()
        let box = SyncResultArray<BidirectionalRingTransport>(count: 4)
        for r in 0..<4 {
            grp.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                let res: Result<BidirectionalRingTransport, Error>
                do {
                    let t = try BidirectionalRingTransport.connect(
                        rank: Rank(rawValue: UInt8(r))!,
                        topology: topology,
                        clusterDigest: digests[r],
                        timeoutSeconds: 3
                    )
                    res = .success(t)
                } catch {
                    res = .failure(error)
                }
                box.set(r, res)
                grp.leave()
            }
        }
        grp.wait()
        return try box.getAll()
    }

    private func runOnAllFour<T: Sendable>(
        _ transports: [BidirectionalRingTransport],
        _ body: @escaping @Sendable (Int, BidirectionalRingTransport) throws -> T
    ) throws -> [T] {
        let grp = DispatchGroup()
        let box = SyncResultArray<T>(count: 4)
        for r in 0..<4 {
            let t = transports[r]
            grp.enter()
            DispatchQueue.global(qos: .userInteractive).async {
                box.set(r, Result { try body(r, t) })
                grp.leave()
            }
        }
        grp.wait()
        return try box.getAll()
    }
}

private final class SyncResultArray<T>: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Result<T, Error>?]

    init(count: Int) {
        self.storage = Array(repeating: nil, count: count)
    }

    func set(_ index: Int, _ value: Result<T, Error>) {
        lock.lock()
        storage[index] = value
        lock.unlock()
    }

    func getAll() throws -> [T] {
        lock.lock()
        let copy = storage
        lock.unlock()
        return try copy.map { try $0!.get() }
    }
}
