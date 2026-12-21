import Foundation
import XCTest
import Darwin
import Core
@testable import Transport
import TB4Net

final class RingTransportTests: XCTestCase {
    func testWireFrameHeaderRoundTripsAndRejectsCorruption() throws {
        let digest = Digest.sha256(Data("cluster-v3".utf8))
        let prefix = WireFrameHeader.digestPrefix(from: digest)
        let original = WireFrameHeader(
            messageType: .allReduce,
            senderRank: Rank.two,
            hopIndex: 1,
            layer: 17,
            flags: 3,
            payloadLength: 10240,
            sequenceID: 42,
            clusterDigestPrefix: prefix
        )

        var bytes = [UInt8](repeating: 0, count: WireFrameHeader.byteCount)
        try bytes.withUnsafeMutableBytes { try original.encode(into: XCTUnwrap($0.baseAddress)) }
        let decoded = try bytes.withUnsafeBytes { try WireFrameHeader.decode(from: XCTUnwrap($0.baseAddress)) }
        XCTAssertEqual(decoded, original)

        // Corrupt magic
        var badMagic = bytes
        badMagic[0] ^= 0xFF
        XCTAssertThrowsError(try badMagic.withUnsafeBytes { try WireFrameHeader.decode(from: XCTUnwrap($0.baseAddress)) })

        // Wrong protocol version
        var badVer = bytes
        badVer[4] = 99
        XCTAssertThrowsError(try badVer.withUnsafeBytes { try WireFrameHeader.decode(from: XCTUnwrap($0.baseAddress)) })

        // Oversized payload
        var huge = bytes
        huge.withUnsafeMutableBytes {
            $0.storeBytes(of: (WireFrameHeader.maxPayloadBytes + 1).littleEndian, toByteOffset: 12, as: UInt32.self)
        }
        XCTAssertThrowsError(try huge.withUnsafeBytes { try WireFrameHeader.decode(from: XCTUnwrap($0.baseAddress)) })
    }

    func testFourRankLoopbackAllReduceBroadcastAllGatherAndArgmax() throws {
        let digest = Digest.sha256(Data("loopback-ring-v3".utf8))
        let topology = try ephemeralLoopbackTopology()
        let transports = try connectLoopbackCluster(topology: topology, digests: Array(repeating: digest, count: 4))
        defer { for transport in transports { transport.close() } }

        // 1. Bit-identical FP32 2560-element (10 KiB) allReduce across all 4 ranks
        let count = 2560
        let initialVectors: [[Float]] = (0..<4).map { r in
            (0..<count).map { i in Float(r + 1) * 0.137 + Float(i) * 0.0011 * (r % 2 == 0 ? 1.0 : -0.7) }
        }
        // The production fast path for hidden-vector multiples sends FP16 on the wire.
        // TTDD_RING_FP32=1 selects the exact FP32 wire path; both must reduce identically.
        let fp32Wire = ProcessInfo.processInfo.environment["TTDD_RING_FP32"] == "1"
        let expected: [Float] = (0..<count).map { i in
            let values = (0..<4).map { r in
                let value = initialVectors[r][i]
                return fp32Wire ? value : Float(Float16(value))
            }
            return (values[0] + values[1]) + (values[2] + values[3])
        }

        let reduced = try runOnAllFour(transports) { r, t in
            var vec = initialVectors[r]
            try vec.withUnsafeMutableBufferPointer { buf in
                try t.allReduceFP32(inPlace: XCTUnwrap(buf.baseAddress), count: count, layer: 5)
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
                try t.broadcast(root: Rank.two, buffer: XCTUnwrap(raw.baseAddress), byteCount: 10240)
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
                    try t.allGather(local: XCTUnwrap(lRaw.baseAddress), output: XCTUnwrap(oRaw.baseAddress), chunkBytes: 1280)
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

    func testAllReduceFP32ReducesArbitraryNonVectorCountExactly() throws {
        let digest = Digest.sha256(Data("loopback-ring-fp32-scalar".utf8))
        let transports = try connectLoopbackCluster(
            topology: try ephemeralLoopbackTopology(),
            digests: Array(repeating: digest, count: 4)
        )
        defer { for transport in transports { transport.close() } }

        // A count that is not a hidden-vector multiple stays on the exact FP32 path.
        let count = 1001
        let vectors: [[Float]] = (0..<4).map { rank in
            (0..<count).map { index in
                Float(rank) * 0.03125 + Float(index) * 0.0009765625 * (rank % 2 == 0 ? 1.0 : -0.5)
            }
        }
        let expected: [Float] = (0..<count).map { index in
            (vectors[0][index] + vectors[1][index]) + (vectors[2][index] + vectors[3][index])
        }
        let reduced = try runOnAllFour(transports) { rank, transport in
            var values = vectors[rank]
            try values.withUnsafeMutableBufferPointer { buffer in
                try transport.allReduceFP32(inPlace: XCTUnwrap(buffer.baseAddress), count: count, layer: 6)
            }
            return values
        }
        for rank in 0..<4 {
            XCTAssertEqual(reduced[rank].map(\.bitPattern), expected.map(\.bitPattern), "rank \(rank) diverged")
        }
    }

    func testCheckpointBarrierRequiresSamePositionOnAllFourRanks() throws {
        let digest = Digest.sha256(Data("checkpoint-barrier-v3".utf8))
        let transports = try connectLoopbackCluster(
            topology: try ephemeralLoopbackTopology(), digests: Array(repeating: digest, count: 4)
        )
        defer { for transport in transports { transport.close() } }

        XCTAssertNoThrow(
            try runOnAllFour(transports) { _, transport in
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
        let topology = try ephemeralLoopbackTopology()
        XCTAssertThrowsError(try connectLoopbackCluster(topology: topology, digests: [good, good, bad, good]))
    }

    func testPinnedPthreadWorkersHaveDistinctPersistentThreadsAndReduceBulkPayloads() throws {
        let digest = Digest.sha256(Data("pinned-ring-workers-v1".utf8))
        let transports = try connectLoopbackCluster(
            topology: try ephemeralLoopbackTopology(),
            digests: Array(repeating: digest, count: 4)
        )
        defer { for transport in transports { transport.close() } }

        if BidirectionalRingTransport.pinnedWorkersEnabled {
            for transport in transports {
                let ids = transport.pinnedWorkerThreadIDs
                XCTAssertNotEqual(ids.sendNext, 0)
                XCTAssertNotEqual(ids.sendPrev, 0)
                XCTAssertNotEqual(ids.recvNext, 0)
                XCTAssertEqual(Set([ids.sendNext, ids.sendPrev, ids.recvNext]).count, 3)
            }
        }

        // Exercise bulk (>8,800 B inline limit) two-hop gather across persistent worker pthreads.
        let chunkBytes = 20_480
        let payloads: [Data] = (0..<4).map { r in
            Data((0..<chunkBytes).map { i in UInt8((r * 31 + i * 7) & 0xFF) })
        }
        let gathered = try runOnAllFour(transports) { r, t in
            var out = Data(count: 4 * chunkBytes)
            try payloads[r].withUnsafeBytes { src in
                try out.withUnsafeMutableBytes { dst in
                    try t.allGather(
                        local: XCTUnwrap(src.baseAddress),
                        output: XCTUnwrap(dst.baseAddress),
                        chunkBytes: chunkBytes,
                        layer: 11
                    )
                }
            }
            return out
        }
        let expected = payloads.reduce(Data(), +)
        for r in 0..<4 {
            XCTAssertEqual(gathered[r], expected)
        }
    }

    /// Reserves eight distinct ephemeral loopback ports for one four-rank ring so
    /// parallel test runs never compete for hardcoded ports.
    private func ephemeralLoopbackTopology() throws -> RingTopology {
        var sockets: [Int32] = []
        defer { for descriptor in sockets { Darwin.close(descriptor) } }
        var ports: [UInt16] = []
        for _ in 0..<8 {
            let descriptor = Darwin.socket(AF_INET, SOCK_STREAM, 0)
            guard descriptor >= 0 else {
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            var address = sockaddr_in()
            address.sin_len = UInt8(MemoryLayout<sockaddr_in>.size)
            address.sin_family = sa_family_t(AF_INET)
            address.sin_port = 0
            guard inet_pton(AF_INET, "127.0.0.1", &address.sin_addr) == 1 else {
                Darwin.close(descriptor)
                throw POSIXError(.EINVAL)
            }
            let bindResult = withUnsafePointer(to: &address) { pointer in
                pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
                    Darwin.bind(descriptor, sockaddrPointer, socklen_t(MemoryLayout<sockaddr_in>.size))
                }
            }
            guard bindResult == 0 else {
                Darwin.close(descriptor)
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            var bound = sockaddr_in()
            var boundLength = socklen_t(MemoryLayout<sockaddr_in>.size)
            let nameResult = withUnsafeMutablePointer(to: &bound) { pointer in
                pointer.withMemoryRebound(to: sockaddr.self, capacity: 1) { sockaddrPointer in
                    Darwin.getsockname(descriptor, sockaddrPointer, &boundLength)
                }
            }
            guard nameResult == 0 else {
                Darwin.close(descriptor)
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            ports.append(UInt16(bigEndian: bound.sin_port))
            sockets.append(descriptor)
        }
        let nextPorts = Array(ports[0..<4])
        let previousPorts = Array(ports[4..<8])
        let endpoints = try (0..<4).map { rank -> RankEndpoints in
            let previousRank = (rank + 3) & 3
            return RankEndpoints(
                rank: try XCTUnwrap(Rank(rawValue: UInt8(rank))),
                bindPrevIP: "127.0.0.1",
                bindPrevPort: previousPorts[previousRank],
                bindNextIP: "127.0.0.1",
                bindNextPort: nextPorts[rank],
                connectNextIP: "127.0.0.1",
                connectNextPort: previousPorts[rank]
            )
        }
        return RingTopology(endpoints: endpoints)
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
                    let t = try TB4NetRingConnector.connect(
                        rank: XCTUnwrap(Rank(rawValue: UInt8(r))),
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
        return try copy.map { try XCTUnwrap($0).get() }
    }
}
