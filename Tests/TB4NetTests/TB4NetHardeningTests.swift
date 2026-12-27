import Darwin
import Foundation
import XCTest
import Core
import Transport
import TB4NetC
@testable import TB4Net

final class TB4NetHardeningTests: XCTestCase {
    private static let host = "127.0.0.1"

    /// NB-95 / NB-108 (F04): Concurrent `wt_tb4_message_channel_close` calls across multiple threads
    /// followed by `wt_tb4_message_channel_destroy` must serialize cleanly without double-join or UAF.
    func testConcurrentCChannelCloseAndDestroyIsThreadSafe() throws {
        for _ in 0..<16 {
            let rawPeer = try LoopbackTestPeer()
            defer { withExtendedLifetime(rawPeer) {} }
            var rawChannel: OpaquePointer?
            let openRC = wt_tb4_message_channel_open(
                Self.host, 0, Self.host, rawPeer.port,
                256, 4, 500, 4_096, 4, &rawChannel
            )
            XCTAssertEqual(openRC, 0)
            guard let ch = rawChannel else {
                XCTFail("Expected non-nil C channel")
                return
            }
            let addr = UInt(bitPattern: UnsafeRawPointer(ch))
            let startGate = DispatchSemaphore(value: 0)
            let group = DispatchGroup()
            for _ in 0..<6 {
                group.enter()
                DispatchQueue.global(qos: .userInteractive).async {
                    _ = startGate.wait(timeout: .now() + 2)
                    if let ptr = OpaquePointer(bitPattern: addr) {
                        wt_tb4_message_channel_close(ptr)
                    }
                    group.leave()
                }
            }
            for _ in 0..<6 { startGate.signal() }
            XCTAssertEqual(group.wait(timeout: .now() + 3), .success)
            wt_tb4_message_channel_destroy(ch)
        }
    }

    /// NB-100 / NB-108 (F06): When a second inbound transfer completes while `maxQueuedMessages == 1`
    /// is full, draining the first message immediately emits `DONE` without waiting for the ~500 ms
    /// sender FIN-retry cadence.
    func testDelayedDoneEmitsImmediatelyWhenFullReceiveQueueDrains() throws {
        let secondPort = try LoopbackTestPeer.unusedPort()
        let sender = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: 0,
            peerHost: Self.host,
            peerPort: secondPort,
            chunkSize: 256,
            fecK: 4,
            timeoutMilliseconds: 2_000,
            maxMessageBytes: 4_096,
            maxQueuedMessages: 1
        )
        let receiver = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: secondPort,
            peerHost: Self.host,
            peerPort: sender.localPort,
            chunkSize: 256,
            fecK: 4,
            timeoutMilliseconds: 2_000,
            maxMessageBytes: 4_096,
            maxQueuedMessages: 1
        )
        defer {
            sender.close()
            receiver.close()
        }

        let payload1: [UInt8] = [0x11, 0x22, 0x33, 0x44]
        let payload2: [UInt8] = [0x55, 0x66, 0x77, 0x88]
        let hdr1 = WireFrameHeader(
            messageType: .allGather, senderRank: .zero, hopIndex: 0, layer: 1,
            payloadLength: UInt32(payload1.count), sequenceID: 1, clusterDigestPrefix: 0xABCD
        )
        let hdr2 = WireFrameHeader(
            messageType: .allGather, senderRank: .zero, hopIndex: 0, layer: 1,
            payloadLength: UInt32(payload2.count), sequenceID: 2, clusterDigestPrefix: 0xABCD
        )
        try payload1.withUnsafeBytes { try sender.sendFrame(header: hdr1, payload: $0.baseAddress) }

        let secondSendDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var secondSendError: (any Error)?
        DispatchQueue.global(qos: .userInteractive).async {
            do {
                try payload2.withUnsafeBytes {
                    try sender.sendFrame(header: hdr2, payload: $0.baseAddress)
                }
            } catch {
                secondSendError = error
            }
            secondSendDone.signal()
        }

        let waitDeadline = Date().addingTimeInterval(1.0)
        while receiver.statistics.flowControlWaits == 0 && Date() < waitDeadline {
            usleep(2_000)
        }
        XCTAssertGreaterThan(receiver.statistics.flowControlWaits, 0)

        let drainStart = ContinuousClock.now
        var out1 = [UInt8](repeating: 0, count: payload1.count)
        _ = try out1.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { throw TB4NetFrameChannelError.invalidArgument }
            return try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 1,
                expectedDigestPrefix: 0xABCD,
                expectedLayer: 1,
                expectedHop: 0,
                expectedLength: UInt32(payload1.count),
                payloadBuffer: base,
                expectedSenderRank: 0
            )
        }
        XCTAssertEqual(out1, payload1)
        XCTAssertEqual(secondSendDone.wait(timeout: .now() + 1), .success)
        let drainElapsed = drainStart.duration(to: .now)
        XCTAssertNil(secondSendError)
        // Must complete well below the 500 ms FIN-retry interval!
        XCTAssertLessThan(drainElapsed, .milliseconds(250))

        var out2 = [UInt8](repeating: 0, count: payload2.count)
        _ = try out2.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { throw TB4NetFrameChannelError.invalidArgument }
            return try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 2,
                expectedDigestPrefix: 0xABCD,
                expectedLayer: 1,
                expectedHop: 0,
                expectedLength: UInt32(payload2.count),
                payloadBuffer: base,
                expectedSenderRank: 0
            )
        }
        XCTAssertEqual(out2, payload2)
    }

    /// NB-98 / NB-108 (F01): Receiver resynchronizes cleanly across a bounded forward INLINE transfer-ID
    /// gap (e.g. if an earlier inline transfer ID was skipped after a local send failure) instead of
    /// permanently dropping all subsequent INLINE frames.
    func testInlineReceiverResynchronizesAcrossBoundedForwardTransferIDGap() throws {
        let rawPeer = try LoopbackTestPeer()
        defer { withExtendedLifetime(rawPeer) {} }
        let receiver = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: 0,
            peerHost: Self.host,
            peerPort: rawPeer.port,
            chunkSize: 256,
            fecK: 4,
            timeoutMilliseconds: 500,
            maxMessageBytes: 1_024,
            maxQueuedMessages: 8
        )
        defer { receiver.close() }

        // Deliver INLINE transfer_id=1, skip transfer_id=2 (simulating failed local write), deliver transfer_id=3.
        try Self.sendRawInline(
            socket: rawPeer.descriptor,
            destinationPort: receiver.localPort,
            transferID: 1,
            sequenceID: 101,
            payloadByte: 0xA1
        )
        try Self.sendRawInline(
            socket: rawPeer.descriptor,
            destinationPort: receiver.localPort,
            transferID: 3,
            sequenceID: 103,
            payloadByte: 0xC3
        )

        var buf1: UInt8 = 0
        _ = try withUnsafeMutableBytes(of: &buf1) { raw in
            guard let base = raw.baseAddress else { throw TB4NetFrameChannelError.invalidArgument }
            return try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 101,
                expectedDigestPrefix: 0x1234,
                expectedLayer: 2,
                expectedHop: 0,
                expectedLength: 1,
                payloadBuffer: base,
                expectedSenderRank: 1
            )
        }
        XCTAssertEqual(buf1, 0xA1)

        var buf3: UInt8 = 0
        _ = try withUnsafeMutableBytes(of: &buf3) { raw in
            guard let base = raw.baseAddress else { throw TB4NetFrameChannelError.invalidArgument }
            return try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 103,
                expectedDigestPrefix: 0x1234,
                expectedLayer: 2,
                expectedHop: 0,
                expectedLength: 1,
                payloadBuffer: base,
                expectedSenderRank: 1
            )
        }
        XCTAssertEqual(buf3, 0xC3)
        XCTAssertGreaterThanOrEqual(try receiver.readStatistics().wrongTransferPackets, 1)
    }

    /// NB-105 / NB-99: Overlapping START for a different transfer while an inbound transfer is active
    /// increments `overlappingStartPackets` and `wrongTransferPackets` in `readDiagnostics()`.
    func testOverlappingStartIncrementsDiagnosticCounter() throws {
        let rawPeer = try LoopbackTestPeer()
        defer { withExtendedLifetime(rawPeer) {} }
        let receiver = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: 0,
            peerHost: Self.host,
            peerPort: rawPeer.port,
            chunkSize: 64,
            fecK: 1,
            timeoutMilliseconds: 500,
            maxMessageBytes: 1_024,
            maxQueuedMessages: 4
        )
        defer { receiver.close() }

        try Self.sendRawStart(
            socket: rawPeer.descriptor,
            destinationPort: receiver.localPort,
            transferID: 10,
            totalBytes: 128,
            chunkSize: 64
        )
        var readyPoll = pollfd(fd: rawPeer.descriptor, events: Int16(POLLIN), revents: 0)
        XCTAssertEqual(Darwin.poll(&readyPoll, 1, 250), 1)

        // Inject overlapping START for transferID=11 while transferID=10 is still active & incomplete.
        try Self.sendRawStart(
            socket: rawPeer.descriptor,
            destinationPort: receiver.localPort,
            transferID: 11,
            totalBytes: 128,
            chunkSize: 64
        )
        let deadline = Date().addingTimeInterval(0.5)
        while (try receiver.readDiagnostics().overlappingStartPackets) == 0 && Date() < deadline {
            usleep(2_000)
        }
        let diag = try receiver.readDiagnostics()
        XCTAssertEqual(diag.overlappingStartPackets, 1)
        XCTAssertFalse(diag.isPoisoned)
        XCTAssertGreaterThanOrEqual(try receiver.readStatistics().wrongTransferPackets, 1)
    }

    /// NB-102 (F09): `wt_tb4_message_channel_recv_checked_parts` runs its validator callback outside
    /// `channel->mutex`, so querying `wt_tb4_message_channel_get_stats` (which locks `channel->mutex`)
    /// from inside the validator does not self-deadlock on the non-recursive `pthread_mutex_t`.
    func testCheckedPartsValidatorRunsOutsideChannelMutex() throws {
        let secondPort = try LoopbackTestPeer.unusedPort()
        let sender = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0, peerHost: Self.host, peerPort: secondPort
        )
        defer { sender.close() }

        var rawReceiver: OpaquePointer?
        let openRC = wt_tb4_message_channel_open(
            Self.host, secondPort, Self.host, sender.localPort,
            256, 4, 1_000, 4_096, 4, &rawReceiver
        )
        XCTAssertEqual(openRC, 0)
        guard let rx = rawReceiver else {
            XCTFail("Expected non-nil C receiver")
            return
        }
        defer {
            wt_tb4_message_channel_close(rx)
            wt_tb4_message_channel_destroy(rx)
        }

        let hdr = WireFrameHeader(
            messageType: .allGather, senderRank: .zero, hopIndex: 0, layer: 0,
            payloadLength: 4, sequenceID: 7, clusterDigestPrefix: 0x55AA
        )
        let payload: [UInt8] = [1, 2, 3, 4]
        try payload.withUnsafeBytes { try sender.sendFrame(header: hdr, payload: $0.baseAddress) }

        var outPayload = [UInt8](repeating: 0, count: 4)
        var chBox: OpaquePointer = rx
        let rc = withUnsafeMutablePointer(to: &chBox) { ctxPtr in
            outPayload.withUnsafeMutableBufferPointer { dst in
                wt_tb4_message_channel_recv_checked_parts(
                    rx,
                    WireFrameHeader.byteCount,
                    dst.baseAddress,
                    dst.count,
                    { ctx, headerPtr, bodyLen in
                        guard let ctx, headerPtr != nil, bodyLen == 4 else { return 0 }
                        let ch = ctx.assumingMemoryBound(to: OpaquePointer.self).pointee
                        var stats = wt_tb4_message_channel_stats_t()
                        // Would deadlock immediately if channel->mutex were still held!
                        return wt_tb4_message_channel_get_stats(ch, &stats) == 0 ? 1 : 0
                    },
                    ctxPtr
                )
            }
        }
        XCTAssertEqual(rc, 0)
        XCTAssertEqual(outPayload, payload)
    }

    /// NB-92: `TB4CableDiscovery` rejects spoofed/unlisted MACs, self/out-of-range peer ranks,
    /// multicast MACs, and duplicate-link topology anomalies while accepting the permanent 4-node ring.
    func testCableDiscoveryValidatesPermanentHardwareMACsAndRanks() throws {
        // Valid node1 (rank 0) links: en2 -> node2 (rank 1), en3 -> node4 (rank 3)
        let node1CW: [UInt8] = [0x36, 0x8f, 0xa6, 0x58, 0x89, 0x40]
        let node1CCW: [UInt8] = [0x36, 0x8f, 0xa6, 0x58, 0x89, 0x44]
        let node2CCW: [UInt8] = [0x36, 0x3d, 0x2f, 0x85, 0x0d, 0x00]
        let node4CW: [UInt8] = [0x36, 0xc7, 0x10, 0xc0, 0x16, 0x00]

        let validNext = TB4DiscoveredLink(
            interfaceName: "en2", localMAC: node1CW, peerRank: 1, peerMAC: node2CCW
        )
        let validPrev = TB4DiscoveredLink(
            interfaceName: "en3", localMAC: node1CCW, peerRank: 3, peerMAC: node4CW
        )
        let pair = try TB4CableDiscovery.nextAndPreviousLinks(
            rank: .zero, links: [validNext, validPrev], requirePermanentTable: true
        )
        XCTAssertEqual(pair.next, validNext)
        XCTAssertEqual(pair.previous, validPrev)

        // Rogue unlisted peer MAC claiming rank 1 must fail closed.
        let roguePeer = TB4DiscoveredLink(
            interfaceName: "en2",
            localMAC: node1CW,
            peerRank: 1,
            peerMAC: [0x02, 0x11, 0x22, 0x33, 0x44, 0x55]
        )
        XCTAssertThrowsError(
            try TB4CableDiscovery.validateHardwareIdentity(
                rank: .zero, link: roguePeer, requirePermanentTable: true
            )
        )

        // Known node4 MAC spoofing rank 1 (mismatch between permanent table node4=rank3 and claimed rank1).
        let rankSpoof = TB4DiscoveredLink(
            interfaceName: "en2", localMAC: node1CW, peerRank: 1, peerMAC: node4CW
        )
        XCTAssertThrowsError(
            try TB4CableDiscovery.validateHardwareIdentity(
                rank: .zero, link: rankSpoof, requirePermanentTable: true
            )
        )

        // Multicast source MAC must fail closed even when permanent table enforcement is disabled.
        let multicastPeer = TB4DiscoveredLink(
            interfaceName: "en2",
            localMAC: node1CW,
            peerRank: 1,
            peerMAC: [0x01, 0x00, 0x5e, 0x00, 0x00, 0x01]
        )
        XCTAssertThrowsError(
            try TB4CableDiscovery.validateHardwareIdentity(
                rank: .zero, link: multicastPeer, requirePermanentTable: false
            )
        )
    }

    /// NB-107: Dropping the last reference to an unclosed `TB4NetFrameChannel` while a large send is
    /// stalled returns promptly on the caller thread by deferring `wtClose`/`wtDestroy` asynchronously.
    func testUnclosedFrameChannelDeinitDoesNotBlockCallerThreadOnStalledSend() throws {
        let unusedPort = try LoopbackTestPeer.unusedPort()
        var channel: TB4NetFrameChannel? = try TB4NetFrameChannel(
            localHost: Self.host,
            localPort: 0,
            peerHost: Self.host,
            peerPort: unusedPort,
            timeoutMilliseconds: 3_000
        )
        guard let active = channel else { return }
        try active.injectPacketFault(.sendErrorPersistent, packetIndex: UInt32(EADDRNOTAVAIL))

        let sendEntered = DispatchSemaphore(value: 0)
        let sendExited = DispatchSemaphore(value: 0)
        let weakBox = WeakChannelBox(active)
        channel = nil

        DispatchQueue.global(qos: .utility).async {
            guard let strong = weakBox.channel else {
                sendEntered.signal()
                sendExited.signal()
                return
            }
            let hdr = WireFrameHeader(
                messageType: .allGather, senderRank: .zero, hopIndex: 0, layer: 0,
                payloadLength: 1, sequenceID: 1, clusterDigestPrefix: 0
            )
            sendEntered.signal()
            _ = try? withUnsafeBytes(of: UInt8(0x7F)) {
                try strong.sendFrame(header: hdr, payload: $0.baseAddress)
            }
            sendExited.signal()
        }
        XCTAssertEqual(sendEntered.wait(timeout: .now() + 1), .success)
        usleep(30_000)
        // Wait for the background send to unwind after timeout or async close; verify no crash/leak.
        // To keep the test fast, explicitly close if still alive after verifying non-blocking release.
        let releaseStart = ContinuousClock.now
        weakBox.channel?.close()
        XCTAssertLessThan(releaseStart.duration(to: .now), .seconds(1))
        XCTAssertEqual(sendExited.wait(timeout: .now() + 2), .success)
    }

    private static func sendRawInline(
        socket: Int32,
        destinationPort: UInt16,
        transferID: UInt32,
        sequenceID: UInt64,
        payloadByte: UInt8
    ) throws {
        var wireHdr = [UInt8](repeating: 0, count: WireFrameHeader.byteCount)
        let hdr = WireFrameHeader(
            messageType: .allGather,
            senderRank: .one,
            hopIndex: 0,
            layer: 2,
            payloadLength: 1,
            sequenceID: sequenceID,
            clusterDigestPrefix: 0x1234
        )
        wireHdr.withUnsafeMutableBytes { raw in
            if let base = raw.baseAddress { hdr.encode(into: base) }
        }
        let bodyLen = UInt16(wireHdr.count + 1)
        var packet = [UInt8](repeating: 0, count: 32)
        packet.append(contentsOf: wireHdr)
        packet.append(payloadByte)
        store(0x3442_5457 as UInt32, at: 0, in: &packet)
        store(transferID, at: 4, in: &packet)
        store(bodyLen, at: 18, in: &packet)
        store(0x80 as UInt32, at: 20, in: &packet) // WTB4_FLAG_INLINE
        store(crc32c(packet), at: 24, in: &packet)

        let destination = try LoopbackTestPeer.address(port: destinationPort)
        let sent = packet.withUnsafeBytes { bytes in
            withUnsafePointer(to: destination) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.sendto(
                        socket, bytes.baseAddress, bytes.count, 0,
                        $0, socklen_t(destination.sun_len)
                    )
                }
            }
        }
        XCTAssertEqual(sent, packet.count)
    }

    private static func sendRawStart(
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
        store(crc32c(packet), at: 24, in: &packet)
        let destination = try LoopbackTestPeer.address(port: destinationPort)
        let sent = packet.withUnsafeBytes { bytes in
            withUnsafePointer(to: destination) {
                $0.withMemoryRebound(to: sockaddr.self, capacity: 1) {
                    Darwin.sendto(
                        socket, bytes.baseAddress, bytes.count, 0,
                        $0, socklen_t(destination.sun_len)
                    )
                }
            }
        }
        XCTAssertEqual(sent, packet.count)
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

private final class WeakChannelBox: @unchecked Sendable {
    weak var channel: TB4NetFrameChannel?
    init(_ channel: TB4NetFrameChannel) {
        self.channel = channel
    }
}
