import Foundation
import XCTest
import Core
import Transport

final class TB4NetIntegrationTests: XCTestCase {
    func testCollectivesRejectInvalidLengthsBeforeUsingChannels() throws {
        let transport = BidirectionalRingTransport(
            rank: Rank(rawValue: 0)!, clusterDigest: Digest.sha256(Data()),
            sockNext: UnusedFrameChannel(), sockPrev: UnusedFrameChannel(), maxPayloadBytes: 128
        )
        var vector = [Float](repeating: 1, count: 2560)
        try vector.withUnsafeMutableBufferPointer { buffer in
            let ptr = buffer.baseAddress!
            for count in [-1, Int.max] {
                XCTAssertThrowsError(try transport.allReduceFP32(inPlace: ptr, count: count)) {
                    XCTAssertEqual($0 as? TransportError, .invalidElementCount(count))
                }
            }
            XCTAssertThrowsError(try transport.allReduceFP32(inPlace: ptr, count: buffer.count)) {
                let wireBytes = ProcessInfo.processInfo.environment["TTDD_RING_FP32"] == "1" ? 10_240 : 5_120
                XCTAssertEqual($0 as? TransportError, .bufferCapacityExceeded(required: wireBytes, capacity: 128))
            }
            XCTAssertThrowsError(try transport.allGather(local: ptr, output: ptr, chunkBytes: -1)) {
                XCTAssertEqual($0 as? TransportError, .bufferCapacityExceeded(required: -1, capacity: 128))
            }
        }
        XCTAssertEqual(vector, [Float](repeating: 1, count: 2560))
    }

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
