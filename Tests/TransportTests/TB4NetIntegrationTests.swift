import Foundation
import XCTest
import Core
import Transport

final class TB4NetIntegrationTests: XCTestCase {
    func testRingTransportCanBeComposedWithNonTCPFrameChannels() throws {
        let next = UnusedFrameChannel()
        let previous = UnusedFrameChannel()
        let transport = BidirectionalRingTransport(
            rank: Rank(rawValue: 0)!,
            clusterDigest: Digest.sha256(Data("tb4net-composition".utf8)),
            sockNext: next,
            sockPrev: previous,
            maxPayloadBytes: 128
        )
        transport.close()
        XCTAssertTrue(next.closed)
        XCTAssertTrue(previous.closed)
    }
}

private final class UnusedFrameChannel: FrameChannel, @unchecked Sendable {
    private let lock = NSLock()
    private var isClosed = false
    var closed: Bool {
        lock.lock()
        defer { lock.unlock() }
        return isClosed
    }

    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        throw TransportError.peerClosed
    }

    func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLayer: UInt8,
        expectedHop: UInt8,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader {
        throw TransportError.peerClosed
    }

    func close() {
        lock.lock()
        isClosed = true
        lock.unlock()
    }
}
