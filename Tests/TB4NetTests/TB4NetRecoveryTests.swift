import Darwin
import Foundation
import XCTest
import Core
import Transport
import TB4Net

final class TB4NetRecoveryTests: XCTestCase {
    private static let host = "127.0.0.1"

    func testAbandonedInboundTransferExpiresAndLaterValidSendSucceeds() throws {
        let receiverPort = try Self.reservePort()
        var peerPort = try Self.reservePort()
        while peerPort == receiverPort { peerPort = try Self.reservePort() }
        let rawPeer = try Self.makeRawSocket(port: peerPort)
        let receiver = try Self.makeChannel(localPort: receiverPort, peerPort: peerPort, timeout: 80)
        defer { receiver.close() }

        try Self.sendStart(
            socket: rawPeer, destinationPort: receiverPort,
            transferID: 77, totalBytes: 128, chunkSize: 64
        )
        usleep(220_000)
        Darwin.close(rawPeer)

        let sender = try Self.makeChannel(localPort: peerPort, peerPort: receiverPort, timeout: 250)
        defer { sender.close() }
        let payload = [UInt8](0..<200).map { UInt8(truncatingIfNeeded: $0 &* 29 &+ 3) }
        let header = WireFrameHeader(
            messageType: .allGather,
            senderRank: Rank(rawValue: 1)!,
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
                payloadBuffer: bytes.baseAddress!,
                expectedSenderRank: 1
            )
        }
        XCTAssertEqual(actual, header)
        XCTAssertEqual(received, payload)
    }

    func testCloseCompletesWhileConfiguredPeerFloodsDatagrams() throws {
        let receiverPort = try Self.reservePort()
        var peerPort = try Self.reservePort()
        while peerPort == receiverPort { peerPort = try Self.reservePort() }
        let rawPeer = try Self.makeRawSocket(port: peerPort)
        let channel = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: receiverPort,
            peerHost: Self.host,
            peerPort: peerPort,
            chunkSize: 8_832,
            fecK: 16,
            timeoutMilliseconds: 5_000,
            maxMessageBytes: 4 * 1_024 * 1_024,
            maxQueuedMessages: 1
        )
        try Self.sendStart(
            socket: rawPeer, destinationPort: receiverPort,
            transferID: 5, totalBytes: 4 * 1_024 * 1_024, chunkSize: 8_832
        )
        let floodPacket = Self.rawDataPacket(transferID: 5, chunkSize: 8_832)
        let flooder = RawFlooder(socket: rawPeer, destinationPort: receiverPort, packet: floodPacket)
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
        flooder.closeSocket()

        XCTAssertEqual(floodedClose, .success, "close remained blocked while datagrams were arriving")
        XCTAssertEqual(floodStopped, .success)
        XCTAssertEqual(drainedClose, .success, "close did not finish after flooding stopped")
        XCTAssertGreaterThan(channel.statistics.duplicatePackets, 0)
    }

    func testZeroTransferStartDoesNotReceiveDone() throws {
        let receiverPort = try Self.reservePort()
        var peerPort = try Self.reservePort()
        while peerPort == receiverPort { peerPort = try Self.reservePort() }
        let rawPeer = try Self.makeRawSocket(port: peerPort)
        defer { Darwin.close(rawPeer) }
        let receiver = try Self.makeChannel(localPort: receiverPort, peerPort: peerPort, timeout: 100)
        defer { receiver.close() }

        try Self.sendStart(
            socket: rawPeer, destinationPort: receiverPort,
            transferID: 0, totalBytes: 32, chunkSize: 64
        )
        var descriptor = pollfd(fd: rawPeer, events: Int16(POLLIN), revents: 0)
        let result = Darwin.poll(&descriptor, 1, 180)
        XCTAssertEqual(result, 0, "zero transfer ID must not receive a control response")
        if result > 0 {
            var packet = [UInt8](repeating: 0, count: 128)
            let count = recv(rawPeer, &packet, packet.count, 0)
            XCTFail("Received unexpected \(count)-byte response")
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

    private static func reservePort() throws -> UInt16 {
        let socket = Darwin.socket(AF_INET, SOCK_DGRAM, 0)
        guard socket >= 0 else { throw POSIXError(.EIO) }
        defer { Darwin.close(socket) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = 0
        guard inet_pton(AF_INET, host, &address.sin_addr) == 1 else { throw POSIXError(.EINVAL) }
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(socket, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard result == 0 else { throw POSIXError(.EIO) }
        var length = socklen_t(MemoryLayout<sockaddr_in>.size)
        guard withUnsafeMutablePointer(to: &address, {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.getsockname(socket, $0, &length)
            }
        }) == 0 else { throw POSIXError(.EIO) }
        return UInt16(bigEndian: address.sin_port)
    }

    private static func makeRawSocket(port: UInt16) throws -> Int32 {
        let socket = Darwin.socket(AF_INET, SOCK_DGRAM, 0)
        guard socket >= 0 else { throw POSIXError(.EIO) }
        var address = sockaddr_in()
        address.sin_family = sa_family_t(AF_INET)
        address.sin_port = port.bigEndian
        guard inet_pton(AF_INET, host, &address.sin_addr) == 1 else {
            Darwin.close(socket)
            throw POSIXError(.EINVAL)
        }
        let result = withUnsafePointer(to: &address) {
            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                Darwin.bind(socket, $0, socklen_t(MemoryLayout<sockaddr_in>.size))
            }
        }
        guard result == 0 else {
            Darwin.close(socket)
            throw POSIXError(.EIO)
        }
        let flags = fcntl(socket, F_GETFL, 0)
        guard flags >= 0, fcntl(socket, F_SETFL, flags | O_NONBLOCK) == 0 else {
            Darwin.close(socket)
            throw POSIXError(.EIO)
        }
        return socket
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
        var destination = sockaddr_in()
        destination.sin_family = sa_family_t(AF_INET)
        destination.sin_port = destinationPort.bigEndian
        guard inet_pton(AF_INET, host, &destination.sin_addr) == 1 else { throw POSIXError(.EINVAL) }
        let result = packet.withUnsafeBytes { bytes in
            withUnsafePointer(to: &destination) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.sendto(
                        socket, bytes.baseAddress, bytes.count, 0,
                        $0, socklen_t(MemoryLayout<sockaddr_in>.size)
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
    private let destinationPort: UInt16
    private let packet: [UInt8]
    private let lock = NSLock()
    private let group = DispatchGroup()
    private var stopped = false
    private var socketClosed = false

    init(socket: Int32, destinationPort: UInt16, packet: [UInt8]) {
        self.socket = socket
        self.destinationPort = destinationPort
        self.packet = packet
    }

    func start(workerCount: Int) {
        for _ in 0..<workerCount {
            group.enter()
            DispatchQueue.global().async {
                let packet = self.packet
                var destination = sockaddr_in()
                destination.sin_family = sa_family_t(AF_INET)
                destination.sin_port = self.destinationPort.bigEndian
                inet_pton(AF_INET, "127.0.0.1", &destination.sin_addr)
                while !self.isStopped() {
                    _ = packet.withUnsafeBytes { bytes in
                        withUnsafePointer(to: &destination) {
                            $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                                Darwin.sendto(
                                    self.socket, bytes.baseAddress, bytes.count, MSG_DONTWAIT,
                                    $0, socklen_t(MemoryLayout<sockaddr_in>.size)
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

    func closeSocket() {
        lock.lock()
        if !socketClosed {
            Darwin.close(socket)
            socketClosed = true
        }
        lock.unlock()
    }

    private func isStopped() -> Bool {
        lock.lock()
        defer { lock.unlock() }
        return stopped
    }

    deinit {
        stop()
        _ = group.wait(timeout: .now() + 1)
        closeSocket()
    }
}
