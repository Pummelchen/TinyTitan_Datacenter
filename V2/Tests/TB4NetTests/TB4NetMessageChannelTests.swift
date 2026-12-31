import Darwin
import Foundation
import XCTest
import Core
import Transport
import TB4NetC
@testable import TB4Net

@_silgen_name("wt_tb4_message_channel_inline_transfer_is_next")
private func inlineTransferIsNext(_ lastCompletedID: UInt32, _ candidateID: UInt32) -> Int32

final class TB4NetMessageChannelTests: XCTestCase {
    func testInlineTransferRequiresExactNextID() {
        XCTAssertEqual(inlineTransferIsNext(0, 1), 1)
        XCTAssertEqual(inlineTransferIsNext(0, 2), 0)
        XCTAssertEqual(inlineTransferIsNext(41, 42), 1)
        XCTAssertEqual(inlineTransferIsNext(41, 43), 0)
        XCTAssertEqual(inlineTransferIsNext(41, 40), 0)
        XCTAssertEqual(inlineTransferIsNext(UInt32.max, 1), 1)
        XCTAssertEqual(inlineTransferIsNext(UInt32.max, 0), 0)
    }

    func testInlineFlushIsSafeOnIdleLoopbackChannel() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        let first: any FrameChannel = pair.first
        let second: any FrameChannel = pair.second
        XCTAssertNoThrow(try first.flushInlineTransfers())
        XCTAssertNoThrow(try second.flushInlineTransfers())
    }

    func testDefaultReceiverSpinIs2500Microseconds() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        XCTAssertEqual(pair.first.bpfSpinMicroseconds, 2_500)
    }

    func testInlineBurstReceiveCapacityMatchesPool() {
        XCTAssertEqual(TB4NetFrameChannel.defaultMaxQueuedMessages, 32)
    }

    private static let host = "127.0.0.1"

    func testSimultaneousOppositeDirectionSendsPreserveExactFrames() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        let _: any FrameChannel = pair.first
        let _: any FrameChannel = pair.second

        let payloadAB = Self.bytes(1031, salt: 7)
        let payloadBA = Self.bytes(777, salt: 19)
        let headerAB = Self.header(sender: .one, sequence: 41, layer: 8, payloadLength: payloadAB.count)
        let headerBA = Self.header(sender: .two, sequence: 42, layer: 9, payloadLength: payloadBA.count)
        let sends = AsyncResults(count: 2)
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            sends.set(0, Result { try Self.send(pair.first, header: headerAB, payload: payloadAB) })
            group.leave()
        }
        group.enter()
        DispatchQueue.global().async {
            sends.set(1, Result { try Self.send(pair.second, header: headerBA, payload: payloadBA) })
            group.leave()
        }
        XCTAssertEqual(group.wait(timeout: .now() + 3), .success)
        try sends.get()

        let receivedAB = try Self.receive(pair.second, matching: headerAB)
        let receivedBA = try Self.receive(pair.first, matching: headerBA)
        XCTAssertEqual(receivedAB.header, headerAB)
        XCTAssertEqual(receivedAB.payload, payloadAB)
        XCTAssertEqual(receivedBA.header, headerBA)
        XCTAssertEqual(receivedBA.payload, payloadBA)
        XCTAssertEqual(Self.stats(pair.first).messagesSent, 1)
        XCTAssertEqual(Self.stats(pair.first).messagesReceived, 1)
        XCTAssertEqual(Self.stats(pair.second).messagesSent, 1)
        XCTAssertEqual(Self.stats(pair.second).messagesReceived, 1)
    }

    func testSimultaneousLargeTransfersPreserveExactFrames() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        let payloadAB = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 61)
        let payloadBA = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 67)
        let headerAB = Self.header(sender: .one, sequence: 43, layer: 8, payloadLength: payloadAB.count)
        let headerBA = Self.header(sender: .two, sequence: 44, layer: 9, payloadLength: payloadBA.count)
        let sends = AsyncResults(count: 2)
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            sends.set(0, Result { try Self.send(pair.first, header: headerAB, payload: payloadAB) })
            group.leave()
        }
        group.enter()
        DispatchQueue.global().async {
            sends.set(1, Result { try Self.send(pair.second, header: headerBA, payload: payloadBA) })
            group.leave()
        }
        XCTAssertEqual(group.wait(timeout: .now() + 3), .success)
        try sends.get()

        XCTAssertEqual(try Self.receive(pair.second, matching: headerAB).payload, payloadAB)
        XCTAssertEqual(try Self.receive(pair.first, matching: headerBA).payload, payloadBA)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.second).windowCredits, 2)
    }

    func testLateStartReplaysOnlyCurrentWindow() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.second.injectPacketFault(.dropReady, packetIndex: 1)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 71)
        let expected = Self.header(sender: .one, sequence: 45, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
    }

    func testLostFinalDoneIsRetried() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.second.injectPacketFault(.dropDone, packetIndex: 1)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 73)
        let expected = Self.header(sender: .one, sequence: 46, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testWrongFrameSenderIsRejectedBeforePayloadBufferIsChanged() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        let payload: [UInt8] = [0x10, 0x20, 0x30, 0x40]
        let expected = Self.header(sender: .one, sequence: 9, layer: 3, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        let destination = UnsafeMutableRawPointer.allocate(byteCount: payload.count, alignment: 1)
        defer { destination.deallocate() }
        destination.initializeMemory(as: UInt8.self, repeating: 0xCC, count: payload.count)
        XCTAssertThrowsError(
            try pair.second.recvFrame(
                expectedType: XCTUnwrap(WireMessageType(rawValue: expected.messageType)),
                expectedSequenceID: expected.sequenceID,
                expectedDigestPrefix: expected.clusterDigestPrefix,
                expectedLayer: expected.layer,
                expectedHop: expected.hopIndex,
                expectedLength: expected.payloadLength,
                payloadBuffer: destination,
                expectedSenderRank: 2
            )
        ) { error in
            XCTAssertEqual(error as? TransportError, .unexpectedSenderRank(expected: 2, actual: 1))
        }
        XCTAssertEqual(Array(UnsafeRawBufferPointer(start: destination, count: payload.count)), [UInt8](repeating: 0xCC, count: 4))
    }

    func testWrongLayerIsRejectedBeforePayloadBufferIsChanged() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        let payload: [UInt8] = [0x10, 0x20, 0x30, 0x40]
        let sent = Self.header(sender: .one, sequence: 10, layer: 3, payloadLength: payload.count)
        try Self.send(pair.first, header: sent, payload: payload)
        let destination = UnsafeMutableRawPointer.allocate(byteCount: payload.count, alignment: 1)
        defer { destination.deallocate() }
        destination.initializeMemory(as: UInt8.self, repeating: 0xCC, count: payload.count)
        XCTAssertThrowsError(
            try pair.second.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: sent.sequenceID,
                expectedDigestPrefix: sent.clusterDigestPrefix,
                expectedLayer: 4,
                expectedHop: sent.hopIndex,
                expectedLength: sent.payloadLength,
                payloadBuffer: destination,
                expectedSenderRank: 1
            )
        ) { error in
            XCTAssertEqual(error as? TransportError, .unexpectedLayer(expected: 4, actual: 3))
        }
        XCTAssertEqual(
            Array(UnsafeRawBufferPointer(start: destination, count: payload.count)),
            [UInt8](repeating: 0xCC, count: 4)
        )
    }

    func testWrongHopIsRejectedBeforePayloadBufferIsChanged() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        let payload: [UInt8] = [0x10, 0x20, 0x30, 0x40]
        let sent = WireFrameHeader(
            messageType: .allGather,
            senderRank: Rank.one,
            hopIndex: 1,
            layer: 3,
            payloadLength: 4,
            sequenceID: 11,
            clusterDigestPrefix: 0xF0E0_D0C0_B0A0_9080
        )
        try Self.send(pair.first, header: sent, payload: payload)
        let destination = UnsafeMutableRawPointer.allocate(byteCount: payload.count, alignment: 1)
        defer { destination.deallocate() }
        destination.initializeMemory(as: UInt8.self, repeating: 0xCC, count: payload.count)
        XCTAssertThrowsError(
            try pair.second.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: sent.sequenceID,
                expectedDigestPrefix: sent.clusterDigestPrefix,
                expectedLayer: sent.layer,
                expectedHop: 0,
                expectedLength: sent.payloadLength,
                payloadBuffer: destination,
                expectedSenderRank: 1
            )
        ) { error in
            XCTAssertEqual(error as? TransportError, .unexpectedHop(expected: 0, actual: 1))
        }
        XCTAssertEqual(
            Array(UnsafeRawBufferPointer(start: destination, count: payload.count)),
            [UInt8](repeating: 0xCC, count: 4)
        )
    }

    func testLargeLosslessTransferAdvancesBoundedWindows() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        let payload = Self.bytes(80 * 128 + 32, salt: 43)
        let expected = Self.header(sender: .one, sequence: 49, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testWindowStartsOnlyAboveThirtyTwoPackets() throws {
        for packets in [UInt32(32), 33] {
            let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
            defer { pair.close() }
            let payload = Self.bytes(Int(packets) * 128 - WireFrameHeader.byteCount, salt: UInt8(packets))
            let expected = Self.header(
                sender: .one,
                sequence: UInt64(200 + packets),
                layer: 0,
                payloadLength: payload.count
            )
            try Self.send(pair.first, header: expected, payload: payload)

            XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
            XCTAssertEqual(Self.stats(pair.first).lastPacketsTotal, packets)
            XCTAssertEqual(Self.stats(pair.first).windowCredits, packets == 32 ? 0 : 1)
            XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
        }
    }

    func testLossInEachLargeTransferWindowReplaysOnlyMissingPacket() throws {
        for packetIndex in [UInt32(1), 33, 79] {
            let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
            defer { pair.close() }
            try pair.first.injectPacketFault(.dropData, packetIndex: packetIndex)
            try pair.first.injectPacketFault(.dropParity, packetIndex: packetIndex / 4)
            let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: UInt8(packetIndex))
            let expected = Self.header(
                sender: .one,
                sequence: UInt64(100 + packetIndex),
                layer: 0,
                payloadLength: payload.count
            )
            try Self.send(pair.first, header: expected, payload: payload)

            XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
            XCTAssertEqual(Self.stats(pair.first).lastPacketsTotal, 80, "packet \(packetIndex)")
            XCTAssertEqual(Self.stats(pair.first).retransmissions, 1, "packet \(packetIndex)")
            XCTAssertEqual(Self.stats(pair.first).windowCredits, 2, "packet \(packetIndex)")
        }
    }

    func testWindowBoundariesPreserveNonPowerOfTwoFECStripes() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 5, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropData, packetIndex: 30)
        try pair.first.injectPacketFault(.dropParity, packetIndex: 6)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 59)
        let expected = Self.header(sender: .one, sequence: 193, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).lastPacketsTotal, 80)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 1)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
    }

    func testLostWindowFinAndCreditAreRetried() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropFin, packetIndex: 1)
        try pair.second.injectPacketFault(.dropNack, packetIndex: 1)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 51)
        let expected = Self.header(sender: .one, sequence: 190, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testLostWindowLossReportIsRetried() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropData, packetIndex: 33)
        try pair.first.injectPacketFault(.dropParity, packetIndex: 8)
        try pair.second.injectPacketFault(.dropNack, packetIndex: 1)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 53)
        let expected = Self.header(sender: .one, sequence: 191, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 1)
    }

    func testDuplicateWindowCreditIsIdempotent() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        try pair.second.injectPacketFault(.duplicateNack, packetIndex: 1)
        let payload = Self.bytes(80 * 128 - WireFrameHeader.byteCount, salt: 57)
        let expected = Self.header(sender: .one, sequence: 192, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 2)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testReplayWriteFailureReturnsOriginalError() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropData, packetIndex: 1)
        try pair.first.injectPacketFault(.dropParity, packetIndex: 0)
        try pair.first.injectPacketFault(.sendErrorReplay, packetIndex: UInt32(EADDRINUSE))
        let payload = Self.bytes(900, salt: 107)
        let expected = Self.header(sender: .one, sequence: 260, layer: 0, payloadLength: payload.count)
        let start = Date()
        XCTAssertThrowsError(try Self.send(pair.first, header: expected, payload: payload)) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .ioFailed(EADDRINUSE))
        }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
    }

    func testWindowFINIsIssuedWithoutDoneSpinOrCondwaitDelay() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 16 * 1024)
        defer { pair.close() }
        let payload = Self.bytes(33 * 128 - WireFrameHeader.byteCount, salt: 109)
        let expected = Self.header(sender: .one, sequence: 261, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).lastPacketsTotal, 33)
        XCTAssertEqual(Self.stats(pair.first).windowCredits, 1)
        let senderStats = Self.stats(pair.first)
        let receiverStats = Self.stats(pair.second)
        XCTAssertEqual(senderStats.messagesSent, 1)
        XCTAssertEqual(senderStats.retransmissions, 0)
        XCTAssertEqual(senderStats.duplicatePackets, 0)
        XCTAssertEqual(senderStats.flowControlWaits, 0)
        XCTAssertEqual(receiverStats.messagesReceived, 1)
        XCTAssertEqual(receiverStats.lastSHA256OK, true)
    }

    func testSmallDroppedDoneDoesNotAddCondwaitDelay() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.second.injectPacketFault(.dropDone, packetIndex: 1)
        let payload = Self.bytes(900, salt: 113)
        let expected = Self.header(sender: .one, sequence: 262, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        let senderStats = Self.stats(pair.first)
        let receiverStats = Self.stats(pair.second)
        XCTAssertEqual(senderStats.messagesSent, 1)
        XCTAssertEqual(senderStats.retransmissions, 0)
        XCTAssertEqual(senderStats.duplicatePackets, 0)
        XCTAssertEqual(receiverStats.messagesReceived, 1)
        XCTAssertEqual(receiverStats.lastSHA256OK, true)
    }

    func testDoneArrivingBeforeDelayedFinSuppressesWriteError() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.second.injectPacketFault(.delayDone, packetIndex: 50_000)
        try pair.first.injectPacketFault(.delayFin, packetIndex: 100_000)
        try pair.first.injectPacketFault(.sendErrorFin, packetIndex: UInt32(EADDRINUSE))
        let payload = Self.bytes(900, salt: 127)
        let expected = Self.header(sender: .one, sequence: 263, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).lastFinDelayMicroseconds, 0)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testCleanSmallTransferDoesNotEmitEagerFIN() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        let payload = Self.bytes(900, salt: 131)
        let expected = Self.header(sender: .one, sequence: 264, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).lastFinDelayMicroseconds, 0)
    }

    func testLostDataAndParityCauseOnlySelectiveRetransmission() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropData, packetIndex: 1)
        try pair.first.injectPacketFault(.dropParity, packetIndex: 0)
        let payload = Self.bytes(900, salt: 11)
        let expected = Self.header(sender: .one, sequence: 50, layer: 0, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        let actual = try Self.receive(pair.second, matching: expected)
        XCTAssertEqual(actual.payload, payload)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 1)
        XCTAssertEqual(Self.stats(pair.second).lastSHA256OK, true)
    }

    func testTransientSourceAddressLossIsRetriedWithoutDroppingFrame() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.sendError, packetIndex: UInt32(EADDRNOTAVAIL))
        let payload = Self.bytes(700, salt: 12)
        let expected = Self.header(sender: .one, sequence: 51, layer: 1, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).messagesSent, 1)
        XCTAssertEqual(Self.stats(pair.second).messagesReceived, 1)
    }

    func testTransientRouteLossIsRetriedWithoutDroppingFrame() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.sendError, packetIndex: 65)
        let payload = Self.bytes(700, salt: 13)
        let expected = Self.header(sender: .one, sequence: 52, layer: 1, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.first).messagesSent, 1)
        XCTAssertEqual(Self.stats(pair.second).messagesReceived, 1)
    }

    func testPersistentSourceAddressLossHonorsSendTimeout() throws {
        let pair = try Self.makePair(timeoutMilliseconds: 20, maxMessageBytes: 4096)
        defer { pair.close() }
        let persistentLoss = try XCTUnwrap(TB4NetPacketFault(rawValue: 9))
        try pair.first.injectPacketFault(persistentLoss, packetIndex: UInt32(EADDRNOTAVAIL))
        let payload = Self.bytes(700, salt: 14)
        let start = Date()
        XCTAssertThrowsError(
            try Self.send(
                pair.first,
                header: Self.header(sender: .one, sequence: 52, layer: 1, payloadLength: payload.count),
                payload: payload
            )
        ) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .ioFailed(EADDRNOTAVAIL))
        }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
    }

    func testCloseInterruptsPersistentSourceAddressRetry() throws {
        let unusedPort = try LoopbackTestPeer.unusedPort()
        let channel = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0,
            peerHost: Self.host, peerPort: unusedPort,
            timeoutMilliseconds: 10_000
        )
        let persistentLoss = try XCTUnwrap(TB4NetPacketFault(rawValue: 9))
        try channel.injectPacketFault(persistentLoss, packetIndex: UInt32(EADDRNOTAVAIL))
        let pending = AsyncResults(count: 1)
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            pending.set(
                0,
                Result {
                    try Self.send(
                        channel,
                        header: Self.header(sender: .one, sequence: 53, layer: 1, payloadLength: 1),
                        payload: [0xAA]
                    )
                })
            group.leave()
        }
        usleep(20_000)
        channel.close()
        XCTAssertEqual(group.wait(timeout: .now() + 2), .success)
        guard case .failure(let error)? = pending.value(at: 0) else {
            return XCTFail("Persistent source-loss send did not fail on close")
        }
        XCTAssertEqual(error as? TB4NetFrameChannelError, .closed)
        channel.close()
    }

    func testSendErrorOtherThanSourceLossIsNotRetried() throws {
        let pair = try Self.makePair(timeoutMilliseconds: 20, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.sendError, packetIndex: UInt32(EADDRINUSE))
        let payload = Self.bytes(700, salt: 15)
        let start = Date()
        XCTAssertThrowsError(
            try Self.send(
                pair.first,
                header: Self.header(sender: .one, sequence: 54, layer: 1, payloadLength: payload.count),
                payload: payload
            )
        ) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .ioFailed(EADDRINUSE))
        }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
    }

    func testSinglePacketLossIsRecoveredByFECWithoutRetransmission() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.dropData, packetIndex: 1)
        let payload = Self.bytes(700, salt: 13)
        let expected = Self.header(sender: .one, sequence: 51, layer: 1, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.second).fecRecovered, 1)
        XCTAssertEqual(Self.stats(pair.first).retransmissions, 0)
    }

    func testDuplicateAndOutOfOrderDataDeliverOneExactMessage() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, timeoutMilliseconds: 150, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.holdData, packetIndex: 0)
        try pair.first.injectPacketFault(.duplicateData, packetIndex: 1)
        let payload = Self.bytes(800, salt: 17)
        let expected = Self.header(sender: .one, sequence: 52, layer: 2, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertGreaterThanOrEqual(Self.stats(pair.second).duplicatePackets, 1)
        XCTAssertEqual(Self.stats(pair.second).messagesReceived, 1)
        XCTAssertThrowsError(try Self.receive(pair.second, matching: expected)) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .timeout)
        }
    }

    func testWrongTransferPacketIsRejectedAndOriginalBytesStillArrive() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.wrongTransferData, packetIndex: 0)
        let payload = Self.bytes(600, salt: 23)
        let expected = Self.header(sender: .one, sequence: 53, layer: 4, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertEqual(Self.stats(pair.second).wrongTransferPackets, 1)
    }

    func testCorruptAndTruncatedPacketsFailCRCOrLengthChecksBeforeAcceptance() throws {
        let pair = try Self.makePair(chunkSize: 128, fecK: 4, maxMessageBytes: 4096)
        defer { pair.close() }
        try pair.first.injectPacketFault(.corruptData, packetIndex: 0)
        try pair.first.injectPacketFault(.truncateData, packetIndex: 1)
        let payload = Self.bytes(650, salt: 29)
        let expected = Self.header(sender: .one, sequence: 54, layer: 5, payloadLength: payload.count)
        try Self.send(pair.first, header: expected, payload: payload)

        XCTAssertEqual(try Self.receive(pair.second, matching: expected).payload, payload)
        XCTAssertGreaterThanOrEqual(Self.stats(pair.second).malformedPackets, 2)
    }

    func testReceiveQueueBoundBackpressuresSenderUntilSpaceIsAvailable() throws {
        let pair = try Self.makePair(timeoutMilliseconds: 2_000, maxQueuedMessages: 1)
        defer { pair.close() }
        let firstPayload = Self.bytes(200, salt: 31)
        let secondPayload = Self.bytes(220, salt: 37)
        let first = Self.header(sender: .one, sequence: 60, layer: 0, payloadLength: firstPayload.count)
        let second = Self.header(sender: .one, sequence: 61, layer: 0, payloadLength: secondPayload.count)
        try Self.send(pair.first, header: first, payload: firstPayload)

        let pending = AsyncResults(count: 1)
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            pending.set(0, Result { try Self.send(pair.first, header: second, payload: secondPayload) })
            group.leave()
        }
        let deadline = Date().addingTimeInterval(1)
        while Self.stats(pair.second).flowControlWaits == 0 && Date() < deadline {
            usleep(5_000)
        }
        XCTAssertGreaterThan(Self.stats(pair.second).flowControlWaits, 0)
        XCTAssertNil(pending.value(at: 0))
        XCTAssertEqual(try Self.receive(pair.second, matching: first).payload, firstPayload)
        XCTAssertEqual(group.wait(timeout: .now() + 2), .success)
        try pending.get()
        XCTAssertEqual(try Self.receive(pair.second, matching: second).payload, secondPayload)
        XCTAssertEqual(Self.stats(pair.second).queueHighWatermark, 1)
    }

    func testOversizeMessageAndWildcardBindAreRejectedLocally() throws {
        let pair = try Self.makePair(maxMessageBytes: 128)
        defer { pair.close() }
        let payload = Self.bytes(200, salt: 41)
        let tooLarge = Self.header(sender: .one, sequence: 70, layer: 0, payloadLength: payload.count)
        XCTAssertThrowsError(try Self.send(pair.first, header: tooLarge, payload: payload)) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .messageTooLarge)
        }
        XCTAssertThrowsError(
            try TB4NetFrameChannel(
                localHost: "0.0.0.0", localPort: 0,
                peerHost: Self.host, peerPort: pair.second.localPort
            )
        ) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .invalidArgument)
        }
    }

    func testTracePacketKindsCoverDataParityAndControlPackets() throws {
        let symbol = dlsym(dlopen(nil, RTLD_LAZY), "wt_tb4_message_channel_trace_kind")
        guard let symbol else {
            return XCTFail("TB4Net trace packet-kind resolver is unavailable")
        }
        let traceKind = unsafeBitCast(
            symbol,
            to: (@convention(c) (UInt32) -> UnsafePointer<CChar>?).self
        )
        let cases: [(flags: UInt32, expected: String)] = [
            (0x01, "DATA"),
            (0x02, "PARITY"),
            (0x04, "START"),
            (0x08, "READY"),
            (0x10, "NACK"),
            (0x20, "DONE"),
            (0x40, "FIN"),
            (0x80, "INLINE"),
            (0x100, "UNKNOWN")
        ]
        for testCase in cases {
            let actual = try XCTUnwrap(traceKind(testCase.flags))
            XCTAssertEqual(String(cString: actual), testCase.expected)
        }
    }

    func testTraceAddressPresenceChecksLiveInterfaceAddresses() throws {
        let symbol = dlsym(dlopen(nil, RTLD_LAZY), "wt_tb4_message_channel_trace_address_present")
        guard let symbol else {
            return XCTFail("TB4Net trace address-presence probe is unavailable")
        }
        let addressPresent = unsafeBitCast(
            symbol,
            to: (@convention(c) (UnsafePointer<CChar>) -> Int32).self
        )
        XCTAssertEqual(addressPresent("127.0.0.1"), 1)
        XCTAssertEqual(addressPresent("192.0.2.1"), 0)
        XCTAssertEqual(addressPresent("not-an-ip"), -1)
    }

    func testIOErrorMappingUsesCapturedSyscallErrorInsteadOfAmbientErrno() {
        errno = EOWNERDEAD
        XCTAssertEqual(
            TB4NetFrameChannel.mapError(-2, systemError: EADDRINUSE, requiredLength: nil),
            .ioFailed(EADDRINUSE)
        )
    }

    func testDuplicateBindReportsCapturedSyscallError() throws {
        let pair = try Self.makePair()
        defer { pair.close() }
        errno = EOWNERDEAD
        XCTAssertThrowsError(
            try TB4NetFrameChannel(
                localHost: Self.host, localPort: pair.first.localPort,
                peerHost: Self.host, peerPort: pair.second.localPort
            )
        ) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .ioFailed(EADDRINUSE))
        }
        let frame = Self.header(sender: .one, sequence: 17, layer: 0, payloadLength: 1)
        try Self.send(pair.second, header: frame, payload: [0xA7])
        XCTAssertEqual(try Self.receive(pair.first, matching: frame).payload, [0xA7])
    }

    func testZeroPortAllocatesDistinctLocalEndpointIDs() throws {
        let absentPeer = try LoopbackTestPeer.unusedPort()
        let first = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0, peerHost: Self.host, peerPort: absentPeer
        )
        defer { first.close() }
        let second = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0, peerHost: Self.host, peerPort: first.localPort
        )
        defer { second.close() }
        XCTAssertNotEqual(first.localPort, 0)
        XCTAssertNotEqual(second.localPort, 0)
        XCTAssertNotEqual(first.localPort, second.localPort)
    }

    func testReceiveTimeoutReturnsWithoutAMessage() throws {
        let pair = try Self.makePair(timeoutMilliseconds: 60)
        defer { pair.close() }
        let expected = Self.header(sender: .one, sequence: 80, layer: 0, payloadLength: 1)
        let start = Date()
        XCTAssertThrowsError(try Self.receive(pair.second, matching: expected)) {
            XCTAssertEqual($0 as? TB4NetFrameChannelError, .timeout)
        }
        XCTAssertLessThan(Date().timeIntervalSince(start), 1)
    }

    func testCloseUnblocksPendingReceiveAndHandshake() throws {
        let unusedPort = try LoopbackTestPeer.unusedPort()
        let channel = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0,
            peerHost: Self.host, peerPort: unusedPort,
            timeoutMilliseconds: 10_000
        )
        let pending = AsyncResults(count: 2)
        let group = DispatchGroup()
        group.enter()
        DispatchQueue.global().async {
            pending.set(
                0,
                Result {
                    _ = try Self.receive(channel, matching: Self.header(sender: .two, sequence: 90, layer: 0, payloadLength: 1))
                })
            group.leave()
        }
        group.enter()
        DispatchQueue.global().async {
            pending.set(
                1,
                Result {
                    try Self.send(channel, header: Self.header(sender: .one, sequence: 91, layer: 0, payloadLength: 1), payload: [0xAA])
                })
            group.leave()
        }
        usleep(100_000)
        channel.close()
        XCTAssertEqual(group.wait(timeout: .now() + 2), .success)
        for index in 0..<2 {
            guard case .failure(let error)? = pending.value(at: index) else {
                XCTFail("Pending operation \(index) did not fail on close")
                continue
            }
            XCTAssertEqual(error as? TB4NetFrameChannelError, .closed)
        }
        channel.close()
    }

    private static func makePair(
        chunkSize: UInt32 = 256,
        fecK: UInt32 = 4,
        timeoutMilliseconds: UInt32 = 1_000,
        maxMessageBytes: UInt32 = 16 * 1024,
        maxQueuedMessages: UInt32 = 4
    ) throws -> ChannelPair {
        let secondPort = try LoopbackTestPeer.unusedPort()
        let first = try TB4NetFrameChannel(
            localHost: Self.host, localPort: 0,
            peerHost: Self.host, peerPort: secondPort,
            chunkSize: chunkSize, fecK: fecK,
            timeoutMilliseconds: timeoutMilliseconds,
            maxMessageBytes: maxMessageBytes,
            maxQueuedMessages: maxQueuedMessages
        )
        do {
            let second = try TB4NetFrameChannel(
                localHost: Self.host, localPort: secondPort,
                peerHost: Self.host, peerPort: first.localPort,
                chunkSize: chunkSize, fecK: fecK,
                timeoutMilliseconds: timeoutMilliseconds,
                maxMessageBytes: maxMessageBytes,
                maxQueuedMessages: maxQueuedMessages
            )
            return ChannelPair(first: first, second: second)
        } catch {
            first.close()
            throw error
        }
    }

    private static func header(sender: Rank, sequence: UInt64, layer: UInt8, payloadLength: Int) -> WireFrameHeader {
        WireFrameHeader(
            messageType: .allGather,
            senderRank: sender,
            hopIndex: 0,
            layer: layer,
            payloadLength: UInt32(payloadLength),
            sequenceID: sequence,
            clusterDigestPrefix: 0xF0E0_D0C0_B0A0_9080
        )
    }

    private static func bytes(_ count: Int, salt: UInt8) -> [UInt8] {
        (0..<count).map { index in
            UInt8(truncatingIfNeeded: index &* 31 &+ Int(salt) &* 7)
        }
    }

    private static func send(_ channel: TB4NetFrameChannel, header: WireFrameHeader, payload: [UInt8]) throws {
        try payload.withUnsafeBytes { bytes in
            try channel.sendFrame(header: header, payload: bytes.baseAddress)
        }
    }

    private static func receive(
        _ channel: TB4NetFrameChannel,
        matching expected: WireFrameHeader
    ) throws -> (header: WireFrameHeader, payload: [UInt8]) {
        let count = Int(expected.payloadLength)
        let destination = UnsafeMutableRawPointer.allocate(byteCount: max(1, count), alignment: 1)
        defer { destination.deallocate() }
        let actual = try channel.recvFrame(
            expectedType: XCTUnwrap(WireMessageType(rawValue: expected.messageType)),
            expectedSequenceID: expected.sequenceID,
            expectedDigestPrefix: expected.clusterDigestPrefix,
            expectedLayer: expected.layer,
            expectedHop: expected.hopIndex,
            expectedLength: expected.payloadLength,
            payloadBuffer: destination,
            expectedSenderRank: expected.senderRank
        )
        return (actual, Array(UnsafeRawBufferPointer(start: destination, count: count)))
    }

    func testSendPartsRejectsSizeTOverflowWithoutHeapCorruption() throws {
        var ch: OpaquePointer?
        let rcOpen = wt_tb4_message_channel_open(
            "127.0.0.1", 0, "127.0.0.1", 1,
            8832, 4, 500, 4096, 4, &ch
        )
        XCTAssertEqual(rcOpen, 0)
        let sender = try XCTUnwrap(ch)
        defer {
            wt_tb4_message_channel_close(sender)
            wt_tb4_message_channel_destroy(sender)
        }
        let header: [UInt8] = [1, 2, 3, 4]
        let payload: [UInt8] = [5, 6, 7, 8]
        // Choose header_length + payload_length that wraps size_t to 0 (<= max_message_bytes).
        let wrapHeaderLen = header.count
        let wrapPayloadLen: size_t = Int(bitPattern: UInt.max - UInt(wrapHeaderLen) + 1)
        let rc = header.withUnsafeBufferPointer { hBuf in
            payload.withUnsafeBufferPointer { pBuf in
                wt_tb4_message_channel_send_parts(
                    sender, 1, hBuf.baseAddress, wrapHeaderLen, pBuf.baseAddress, wrapPayloadLen
                )
            }
        }
        XCTAssertEqual(rc, -6) // WT_ERR_MESSAGE_TOO_LARGE
    }

    private static func stats(_ channel: TB4NetFrameChannel) -> TB4NetMessageChannelStats {
        channel.statistics
    }
}

private final class AsyncResults: @unchecked Sendable {
    private let lock = NSLock()
    private var results: [Result<Void, Error>?]

    init(count: Int) {
        results = Array(repeating: nil, count: count)
    }

    func set(_ index: Int, _ result: Result<Void, Error>) {
        lock.lock()
        results[index] = result
        lock.unlock()
    }

    func value(at index: Int) -> Result<Void, Error>? {
        lock.lock()
        defer { lock.unlock() }
        return results[index]
    }

    func get() throws {
        for index in results.indices {
            guard let result = value(at: index) else { continue }
            try result.get()
        }
    }
}

private struct ChannelPair {
    let first: TB4NetFrameChannel
    let second: TB4NetFrameChannel

    func close() {
        first.close()
        second.close()
    }
}
