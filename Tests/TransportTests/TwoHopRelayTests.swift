import Foundation
import XCTest
import Core
import Transport

final class TwoHopRelayTests: XCTestCase {
    func testNegotiatedStripeRelaysAndAssemblesDistinctOppositeHalves() throws {
        try checkRelay(bytes: 10_240, expectSplit: true)
        try checkRelay(bytes: 17_600, expectSplit: true)
        try checkRelay(bytes: 17_602, expectSplit: false)
        try checkRelay(bytes: 10_241, expectSplit: false)
        try checkRelay(bytes: 8_800, expectSplit: false)
    }

    func testSplitRelayDoesNotWaitForSlowerFirstHopDirection() throws {
        try checkRelay(bytes: 10_240, nextHopZeroDelayMicroseconds: 200_000, expectSplit: true)
    }

    func testMixedPeersAndMissingHandshakePreserveFullSecondHop() throws {
        try checkRelay(bytes: 10_240, previousAdvertises: false, expectSplit: false)
        try checkRelay(bytes: 10_240, neighborVotesYes: false, expectSplit: false)
        try checkRelay(bytes: 10_240, localSupportsInline: false, expectSplit: false)
        try checkRelay(bytes: 10_240, performHandshake: false, expectSplit: false)
    }

    private func checkRelay(
        bytes: Int, previousAdvertises: Bool = true, neighborVotesYes: Bool = true,
        localSupportsInline: Bool = true, performHandshake: Bool = true,
        nextHopZeroDelayMicroseconds: UInt32 = 0, expectSplit: Bool
    ) throws {
        let rankPayloads = (0..<4).map { rank in
            Data((0..<bytes).map { i in UInt8(truncatingIfNeeded: rank * 17 + (i >> 8) * 7 + i) })
        }
        let digest = Digest.sha256(Data("relay-negotiation".utf8))
        let previous = RelayPeer(rank: 3, advertises: previousAdvertises)
        let next = RelayPeer(rank: 1, advertises: true)
        next.hopZeroDelayMicroseconds = nextHopZeroDelayMicroseconds
        for peer in [previous, next] {
            peer.supportsNonBlockingInlineSend = localSupportsInline
            peer.digest = digest.bytes
            peer.vote = neighborVotesYes
            peer.neighborPayload = rankPayloads[Int(peer.rank)]
            peer.oppositePayload = rankPayloads[2]
        }
        let transport = BidirectionalRingTransport(
            rank: Rank.zero, clusterDigest: digest, sockNext: next,
            sockPrev: previous, maxPayloadBytes: bytes
        )
        if performHandshake { try transport.performHandshake() }
        var result = Data(count: 4 * bytes)
        try rankPayloads[0].withUnsafeBytes { source in
            try result.withUnsafeMutableBytes { destination in
                try transport.allGather(local: XCTUnwrap(source.baseAddress), output: XCTUnwrap(destination.baseAddress), chunkBytes: bytes)
            }
        }
        XCTAssertEqual(result, rankPayloads.reduce(Data(), +))
        if nextHopZeroDelayMicroseconds > 0 {
            let relayTime = try XCTUnwrap(next.hopOneSendNanoseconds)
            let firstHopCompletion = try XCTUnwrap(next.hopZeroCompletionNanoseconds)
            XCTAssertLessThan(relayTime, firstHopCompletion)
        }
        let collectiveSequence: UInt64 = performHandshake ? 2 : 1
        for peer in [previous, next] {
            let sent = peer.sentFrames
            let handshake = sent.filter { $0.header.messageType == WireMessageType.handshake.rawValue }
            let sendsVote = performHandshake && localSupportsInline && peer.advertises
            XCTAssertEqual(handshake.count, performHandshake ? (sendsVote ? 2 : 1) : 0)
            if let first = handshake.first {
                XCTAssertEqual(first.header.flags, localSupportsInline ? 1 : 0)
                XCTAssertEqual(first.body, digest.bytes)
            }
            if sendsVote {
                let vote = try XCTUnwrap(handshake.last)
                XCTAssertEqual(vote.header.hopIndex, 1)
                XCTAssertEqual(vote.header.flags, previousAdvertises ? 1 : 0)
                XCTAssertEqual(vote.header.sequenceID, handshake.first?.header.sequenceID)
                XCTAssertTrue(vote.body.isEmpty)
            }
            let gathers = sent.filter { $0.header.messageType == WireMessageType.allGather.rawValue }
            XCTAssertEqual(gathers.first?.header.sequenceID, collectiveSequence)
            XCTAssertEqual(gathers.first?.body, rankPayloads[0])
            let forwarded = gathers.filter { $0.header.hopIndex == 1 }
            XCTAssertEqual(forwarded.count, expectSplit || peer === next ? 1 : 0)
            if let relay = forwarded.first {
                XCTAssertEqual(relay.header.sequenceID, collectiveSequence + 1)
                if expectSplit {
                    let expected = peer === next ? rankPayloads[3].prefix(bytes / 2) : rankPayloads[1].suffix(bytes / 2)
                    XCTAssertEqual(relay.body, expected)
                } else {
                    XCTAssertEqual(relay.body, rankPayloads[3])
                }
            }
        }
    }
}

private final class RelayPeer: FrameChannel, @unchecked Sendable {
    let rank: UInt8
    let advertises: Bool
    var vote = false
    var supportsNonBlockingInlineSend = true
    var digest = Data()
    var neighborPayload = Data()
    var oppositePayload = Data()
    var hopZeroDelayMicroseconds: UInt32 = 0
    private(set) var hopZeroCompletionNanoseconds: UInt64?
    private(set) var hopOneSendNanoseconds: UInt64?
    // Each direction's sends are serialized by the ring; the test inspects them after the join.
    private(set) var sentFrames: [(header: WireFrameHeader, body: Data)] = []

    init(rank: UInt8, advertises: Bool) {
        self.rank = rank
        self.advertises = advertises
    }

    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        if header.messageType == WireMessageType.allGather.rawValue && header.hopIndex == 1 {
            hopOneSendNanoseconds = DispatchTime.now().uptimeNanoseconds
        }
        let data = payload.map { Data(bytes: $0, count: Int(header.payloadLength)) } ?? Data()
        sentFrames.append((header, data))
    }

    func recvFrame(
        expectedType: WireMessageType, expectedSequenceID: UInt64, expectedDigestPrefix: UInt64,
        expectedLayer: UInt8, expectedHop: UInt8, expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer, expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader {
        XCTAssertEqual(expectedSenderRank, rank)
        if expectedType == .allGather && expectedHop == 0 && hopZeroDelayMicroseconds > 0 {
            usleep(hopZeroDelayMicroseconds)
            hopZeroCompletionNanoseconds = DispatchTime.now().uptimeNanoseconds
        }
        var flags: UInt8 = 0
        let payload: Data
        if expectedType == .handshake {
            XCTAssertTrue(expectedHop == 0 || advertises)
            flags = (expectedHop == 0 ? advertises : vote) ? 1 : 0
            payload = expectedHop == 0 ? digest : Data()
        } else if expectedHop == 0 {
            payload = neighborPayload
        } else if Int(expectedLength) == oppositePayload.count {
            payload = oppositePayload
        } else {
            payload = rank == 3 ? oppositePayload.prefix(Int(expectedLength)) : oppositePayload.suffix(Int(expectedLength))
        }
        XCTAssertEqual(payload.count, Int(expectedLength))
        payload.copyBytes(to: payloadBuffer.assumingMemoryBound(to: UInt8.self), count: payload.count)
        return try WireFrameHeader(
            messageType: expectedType, senderRank: XCTUnwrap(Rank(rawValue: rank)), hopIndex: expectedHop,
            layer: expectedLayer, flags: flags, payloadLength: expectedLength,
            sequenceID: expectedSequenceID, clusterDigestPrefix: expectedDigestPrefix
        )
    }

    func close() {}
}
