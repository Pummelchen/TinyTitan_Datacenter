import XCTest
@testable import Transport
import Core

final class TB4NetChannelTests: XCTestCase {
    func testDirectSocketSatisfiesTheFrameChannelContract() throws {
        var descriptors: [Int32] = [0, 0]
        XCTAssertEqual(socketpair(AF_UNIX, SOCK_STREAM, 0, &descriptors), 0)
        let sender = DirectSocket(fd: descriptors[0])
        let receiver: any FrameChannel = DirectSocket(fd: descriptors[1])
        defer {
            sender.close()
            receiver.close()
        }

        let digest = try Digest(bytes: Data(repeating: 0x42, count: 32))
        let expected = WireFrameHeader(
            messageType: .allGather,
            senderRank: Rank(rawValue: 2)!,
            hopIndex: 1,
            layer: 37,
            payloadLength: 4,
            sequenceID: 19,
            clusterDigestPrefix: WireFrameHeader.digestPrefix(from: digest)
        )
        var source = UInt32(0x1234_5678).littleEndian
        try withUnsafeBytes(of: &source) { bytes in
            try sender.sendFrame(header: expected, payload: bytes.baseAddress)
        }
        var received = UInt32(0)
        let actual = try withUnsafeMutableBytes(of: &received) { bytes in
            try receiver.recvFrame(
                expectedType: .allGather,
                expectedSequenceID: 19,
                expectedDigestPrefix: expected.clusterDigestPrefix,
                expectedLength: 4,
                payloadBuffer: bytes.baseAddress!,
                expectedSenderRank: 2
            )
        }
        XCTAssertEqual(actual, expected)
        XCTAssertEqual(UInt32(littleEndian: received), 0x1234_5678)
    }
}
