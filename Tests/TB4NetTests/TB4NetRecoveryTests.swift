import Darwin
import Foundation
import XCTest
import Core
import Transport
import TB4Net

final class TB4NetRecoveryTests: XCTestCase {
    private static let host = "127.0.0.1"

    func testStatisticsAndCloseDoNotWaitForStalledSendDeadline() throws {
        let channel = try Self.makeChannel(localPort: 0, peerPort: LoopbackTestPeer.unusedPort(), timeout: 5_000)
        defer { channel.close() }
        try channel.injectPacketFault(.sendErrorPersistent, packetIndex: UInt32(EADDRNOTAVAIL))
        let stopped = expectation(description: "send cancelled")
        Thread.detachNewThread {
            let header = WireFrameHeader(
                messageType: .allGather, senderRank: Rank.one, hopIndex: 0,
                layer: 0, payloadLength: 1, sequenceID: 1, clusterDigestPrefix: 0
            )
            do {
                try withUnsafeBytes(of: UInt8(1)) { try channel.sendFrame(header: header, payload: $0.baseAddress) }
                XCTFail("Send unexpectedly completed")
            } catch {
                XCTAssertEqual(error as? TB4NetFrameChannelError, .closed)
            }
            stopped.fulfill()
        }
        let start = ContinuousClock.now
        while channel.statistics.lastPacketsTotal == 0 && start.duration(to: .now) < .seconds(1) {
            usleep(1_000)
        }
        XCTAssertGreaterThan(channel.statistics.lastPacketsTotal, 0)
        channel.close()
        wait(for: [stopped], timeout: 1)
        XCTAssertLessThan(start.duration(to: .now), .seconds(2))
    }

    func testLargeTransferWithoutResponsesHonorsTimeout() throws {
        let rawPeer = try Self.makeWindowPeer()
        defer { withExtendedLifetime(rawPeer) {} }
        let channel = try Self.makeBulkChannel(peerPort: rawPeer.port, timeout: 40)
        defer { channel.close() }
        let stopped = expectation(description: "large send timed out")
        let start = Date()
        Thread.detachNewThread {
            do {
                try Self.sendLargeFrame(
                    channel,
                    payload: [UInt8](repeating: 0xA5, count: 3_000),
                    sequence: 120
                )
                XCTFail("Large send unexpectedly completed")
            } catch {
                XCTAssertEqual(error as? TB4NetFrameChannelError, .timeout)
            }
            stopped.fulfill()
        }
        let finCount = try Self.driveWindowPeer(
            rawPeer,
            channel: channel,
            until: Date().addingTimeInterval(0.2),
            stopAfterFIN: false
        )
        wait(for: [stopped], timeout: 1)
        XCTAssertGreaterThanOrEqual(finCount, 1)
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
    }

    func testCloseInterruptsLargeTransferWindowWait() throws {
        let rawPeer = try Self.makeWindowPeer()
        defer { withExtendedLifetime(rawPeer) {} }
        let channel = try Self.makeBulkChannel(peerPort: rawPeer.port, timeout: 10_000)
        let stopped = expectation(description: "large send cancelled")
        Thread.detachNewThread {
            do {
                try Self.sendLargeFrame(
                    channel,
                    payload: [UInt8](repeating: 0x5A, count: 3_000),
                    sequence: 121
                )
                XCTFail("Large send unexpectedly completed")
            } catch {
                XCTAssertEqual(error as? TB4NetFrameChannelError, .closed)
            }
            stopped.fulfill()
        }
        let finCount = try Self.driveWindowPeer(
            rawPeer,
            channel: channel,
            until: Date().addingTimeInterval(1),
            stopAfterFIN: true
        )
        XCTAssertEqual(finCount, 1)
        channel.close()
        wait(for: [stopped], timeout: 1)
        channel.close()
    }

    func testAbandonedInboundTransferExpiresAndLaterValidSendSucceeds() throws {
        let (receiver, peerPort) = try { () -> (TB4NetFrameChannel, UInt16) in
            let rawPeer = try LoopbackTestPeer()
            let receiver = try Self.makeChannel(localPort: 0, peerPort: rawPeer.port, timeout: 80)
            try Self.sendStart(
                socket: rawPeer.descriptor, destinationPort: receiver.localPort,
                transferID: 77, totalBytes: 128, chunkSize: 64
            )
            var ready = pollfd(fd: rawPeer.descriptor, events: Int16(POLLIN), revents: 0)
            XCTAssertEqual(Darwin.poll(&ready, 1, 200), 1, "abandoned START must reach the receiver")
            return (receiver, rawPeer.port)
        }()
        defer { receiver.close() }
        let receiverPort = receiver.localPort
        usleep(220_000)

        let sender = try Self.makeChannel(localPort: peerPort, peerPort: receiverPort, timeout: 250)
        defer { sender.close() }
        let payload = [UInt8](0..<200).map { UInt8(truncatingIfNeeded: $0 &* 29 &+ 3) }
        let header = WireFrameHeader(
            messageType: .allGather,
            senderRank: Rank.one,
            hopIndex: 0,
            layer: 9,
            payloadLength: UInt32(payload.count),
            sequenceID: 123,
            clusterDigestPrefix: 0x0123_4567_89AB_CDEF
        )
        try payload.withUnsafeBytes { bytes in
            try sender.sendFrame(header: header, payload: bytes.baseAddress)
        }
        var received = [UInt8](repeating: 0xCC, count: payload.count)
        let actual = try received.withUnsafeMutableBytes { bytes in
            try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 123,
                expectedDigestPrefix: header.clusterDigestPrefix,
                expectedLayer: 9,
                expectedHop: 0,
                expectedLength: UInt32(payload.count),
                payloadBuffer: XCTUnwrap(bytes.baseAddress),
                expectedSenderRank: 1
            )
        }
        XCTAssertEqual(actual, header)
        XCTAssertEqual(received, payload)
    }

    func testCloseCompletesWhileConfiguredPeerFloodsDatagrams() throws {
        let rawPeer = try LoopbackTestPeer()
        defer { withExtendedLifetime(rawPeer) {} }
        let channel = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: 0,
            peerHost: Self.host,
            peerPort: rawPeer.port,
            chunkSize: 8_832,
            fecK: 16,
            timeoutMilliseconds: 5_000,
            maxMessageBytes: 4 * 1_024 * 1_024,
            maxQueuedMessages: 1
        )
        try Self.sendStart(
            socket: rawPeer.descriptor, destinationPort: channel.localPort,
            transferID: 5, totalBytes: 4 * 1_024 * 1_024, chunkSize: 8_832
        )
        let floodPacket = Self.rawDataPacket(transferID: 5, chunkSize: 8_832)
        let flooder = try RawFlooder(socket: rawPeer.descriptor, destinationPort: channel.localPort, packet: floodPacket)
        flooder.start(workerCount: 32)
        usleep(50_000)

        let closeGroup = DispatchGroup()
        closeGroup.enter()
        let closer = Thread {
            channel.close()
            closeGroup.leave()
        }
        closer.start()
        let floodedClose = closeGroup.wait(timeout: .now() + 0.5)
        flooder.stop()
        let floodStopped = flooder.wait(timeout: .now() + 1)
        let drainedClose = closeGroup.wait(timeout: .now() + 2)

        XCTAssertEqual(floodedClose, .success, "close remained blocked while datagrams were arriving")
        XCTAssertEqual(floodStopped, .success)
        XCTAssertEqual(drainedClose, .success, "close did not finish after flooding stopped")
        XCTAssertGreaterThan(channel.statistics.duplicatePackets, 0)
    }

    func testZeroTransferStartDoesNotReceiveDone() throws {
        let rawPeer = try LoopbackTestPeer()
        let receiver = try Self.makeChannel(localPort: 0, peerPort: rawPeer.port, timeout: 100)
        defer { receiver.close() }

        try Self.sendStart(
            socket: rawPeer.descriptor, destinationPort: receiver.localPort,
            transferID: 0, totalBytes: 32, chunkSize: 64
        )
        var descriptor = pollfd(fd: rawPeer.descriptor, events: Int16(POLLIN), revents: 0)
        let result = Darwin.poll(&descriptor, 1, 180)
        XCTAssertEqual(receiver.statistics.malformedPackets, 1)
        XCTAssertEqual(result, 0, "zero transfer ID must not receive a control response")
        if result > 0 {
            var packet = [UInt8](repeating: 0, count: 128)
            let count = recv(rawPeer.descriptor, &packet, packet.count, 0)
            XCTFail("Received unexpected \(count)-byte response")
        }
    }

    private static func makeWindowPeer() throws -> LoopbackTestPeer {
        let peer = try LoopbackTestPeer()
        var receiveSpace: Int32 = 65_536
        guard
            setsockopt(
                peer.descriptor,
                SOL_SOCKET,
                SO_RCVBUF,
                &receiveSpace,
                socklen_t(MemoryLayout<Int32>.size)
            ) == 0
        else {
            throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
        }
        return peer
    }

    private static func driveWindowPeer(
        _ peer: LoopbackTestPeer,
        channel: TB4NetFrameChannel,
        until deadline: Date,
        stopAfterFIN: Bool
    ) throws -> Int {
        var readySent = false
        var finCount = 0
        while Date() < deadline && (!stopAfterFIN || finCount == 0) {
            var descriptor = pollfd(fd: peer.descriptor, events: Int16(POLLIN), revents: 0)
            let pollResult = Darwin.poll(&descriptor, 1, 5)
            if pollResult < 0 {
                if errno == EINTR { continue }
                throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
            }
            if pollResult == 0 { continue }
            while true {
                var packet = [UInt8](repeating: 0, count: 9_000)
                let count = recv(peer.descriptor, &packet, packet.count, 0)
                if count < 0 {
                    if errno == EINTR { continue }
                    if errno == EAGAIN || errno == EWOULDBLOCK { break }
                    throw POSIXError(POSIXErrorCode(rawValue: errno) ?? .EIO)
                }
                if count < 32 { continue }
                packet.removeSubrange(Int(count)..<packet.count)
                let transferID = load(at: 4, in: packet)
                let flags = load(at: 20, in: packet)
                if flags == 0x04 && !readySent {
                    try sendReady(
                        socket: peer.descriptor,
                        destinationPort: channel.localPort,
                        transferID: transferID,
                        peerPort: peer.port
                    )
                    readySent = true
                } else if flags == 0x40 && transferID == 1 && load(at: 8, in: packet) == 0 && load(at: 12, in: packet) == 32
                    && load(at: 28, in: packet) == 1
                {
                    finCount += 1
                }
            }
        }
        return finCount
    }

    private static func makeBulkChannel(peerPort: UInt16, timeout: UInt32) throws -> TB4NetFrameChannel {
        try TB4NetFrameChannel(
            localHost: host,
            localPort: 0,
            peerHost: host,
            peerPort: peerPort,
            chunkSize: 64,
            fecK: 4,
            timeoutMilliseconds: timeout,
            maxMessageBytes: 4_096,
            maxQueuedMessages: 2
        )
    }

    private static func sendLargeFrame(
        _ channel: TB4NetFrameChannel,
        payload: [UInt8],
        sequence: UInt64
    ) throws {
        let header = WireFrameHeader(
            messageType: .allGather,
            senderRank: Rank.one,
            hopIndex: 0,
            layer: 0,
            payloadLength: UInt32(payload.count),
            sequenceID: sequence,
            clusterDigestPrefix: 0
        )
        try payload.withUnsafeBytes { bytes in
            try channel.sendFrame(header: header, payload: bytes.baseAddress)
        }
    }

    private static func makeChannel(
        localPort: UInt16,
        peerPort: UInt16,
        timeout: UInt32
    ) throws -> TB4NetFrameChannel {
        try TB4NetFrameChannel(
            localHost: host,
            localPort: localPort,
            peerHost: host,
            peerPort: peerPort,
            chunkSize: 64,
            fecK: 1,
            timeoutMilliseconds: timeout,
            maxMessageBytes: 1_024,
            maxQueuedMessages: 2
        )
    }

    private static func sendReady(
        socket: Int32,
        destinationPort: UInt16,
        transferID: UInt32,
        peerPort: UInt16
    ) throws {
        var packet = [UInt8](repeating: 0, count: 52)
        store(0x3442_5457 as UInt32, at: 0, in: &packet)
        store(transferID, at: 4, in: &packet)
        store(20 as UInt16, at: 18, in: &packet)
        store(0x08 as UInt32, at: 20, in: &packet)
        store(1 as UInt32, at: 32, in: &packet)
        store(peerPort, at: 36, in: &packet)
        store(crc32c(packet), at: 24, in: &packet)
        let destination = try LoopbackTestPeer.address(port: destinationPort)
        let result = packet.withUnsafeBytes { bytes in
            withUnsafePointer(to: destination) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.sendto(
                        socket,
                        bytes.baseAddress,
                        bytes.count,
                        0,
                        $0,
                        socklen_t(destination.sun_len)
                    )
                }
            }
        }
        guard result == packet.count else { throw POSIXError(.EIO) }
    }

    private static func sendStart(
        socket: Int32,
        destinationPort: UInt16,
        transferID: UInt32,
        totalBytes: UInt64,
        chunkSize: UInt32
    ) throws {
        var packet = [UInt8](repeating: 0, count: 88)
        store(0x3442_5457 as UInt32, at: 0, in: &packet)
        store(transferID, at: 4, in: &packet)
        store(UInt16(88 - 32), at: 18, in: &packet)
        store(0x04 as UInt32, at: 20, in: &packet)
        store(totalBytes, at: 32, in: &packet)
        store(chunkSize, at: 40, in: &packet)
        store(1 as UInt32, at: 44, in: &packet)
        store(1 as UInt32, at: 48, in: &packet)
        let checksum = crc32c(packet)
        store(checksum, at: 24, in: &packet)
        let destination = try LoopbackTestPeer.address(port: destinationPort)
        let result = packet.withUnsafeBytes { bytes in
            withUnsafePointer(to: destination) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.sendto(
                        socket, bytes.baseAddress, bytes.count, 0,
                        $0, socklen_t(destination.sun_len)
                    )
                }
            }
        }
        guard result == packet.count else { throw POSIXError(.EIO) }
    }

    private static func rawDataPacket(transferID: UInt32, chunkSize: UInt16) -> [UInt8] {
        var packet = [UInt8](repeating: 0, count: 32)
        packet.append(contentsOf: [UInt8](repeating: 0xA5, count: Int(chunkSize)))
        store(0x3442_5457 as UInt32, at: 0, in: &packet)
        store(transferID, at: 4, in: &packet)
        store(chunkSize, at: 18, in: &packet)
        store(0x01 as UInt32, at: 20, in: &packet)
        store(crc32c(packet), at: 24, in: &packet)
        return packet
    }

    private static func load(at offset: Int, in packet: [UInt8]) -> UInt32 {
        packet.withUnsafeBytes { bytes in
            UInt32(littleEndian: bytes.loadUnaligned(fromByteOffset: offset, as: UInt32.self))
        }
    }

    private static func store(_ value: UInt16, at offset: Int, in packet: inout [UInt8]) {
        withUnsafeBytes(of: value.littleEndian) { packet.replaceSubrange(offset..<(offset + 2), with: $0) }
    }

    private static func store(_ value: UInt32, at offset: Int, in packet: inout [UInt8]) {
        withUnsafeBytes(of: value.littleEndian) { packet.replaceSubrange(offset..<(offset + 4), with: $0) }
    }

    private static func store(_ value: UInt64, at offset: Int, in packet: inout [UInt8]) {
        withUnsafeBytes(of: value.littleEndian) { packet.replaceSubrange(offset..<(offset + 8), with: $0) }
    }

    private static func crc32c(_ bytes: [UInt8]) -> UInt32 {
        var crc = UInt32.max
        for byte in bytes {
            crc ^= UInt32(byte)
            for _ in 0..<8 {
                crc = (crc >> 1) ^ (0x82F6_3B78 & (0 &- (crc & 1)))
            }
        }
        return ~crc
    }
}

private final class RawFlooder: @unchecked Sendable {
    private let socket: Int32
    private let destination: sockaddr_un
    private let packet: [UInt8]
    private let lock = NSLock()
    private let group = DispatchGroup()
    private var stopped = false

    init(socket: Int32, destinationPort: UInt16, packet: [UInt8]) throws {
        self.socket = socket
        self.destination = try LoopbackTestPeer.address(port: destinationPort)
        self.packet = packet
    }

    func start(workerCount: Int) {
        for _ in 0..<workerCount {
            group.enter()
            DispatchQueue.global().async {
                let packet = self.packet
                let destination = self.destination
                while !self.isStopped() {
                    _ = packet.withUnsafeBytes { bytes in
                        withUnsafePointer(to: destination) {
                            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                                Darwin.sendto(
                                    self.socket, bytes.baseAddress, bytes.count, MSG_DONTWAIT,
                                    $0, socklen_t(destination.sun_len)
                                )
                            }
                        }
                    }
                }
                self.group.leave()
            }
        }
    }

    func stop() {
        lock.lock()
        stopped = true
        lock.unlock()
    }

    func wait(timeout: DispatchTime) -> DispatchTimeoutResult {
        group.wait(timeout: timeout)
    }

    private func isStopped() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    deinit {
        stop()
        _ = group.wait(timeout: .now() + 1)
    }
}
