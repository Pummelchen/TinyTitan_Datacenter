import Foundation
import XCTest
@testable import TB4NetSwift

final class FrameCodecTests: XCTestCase {
    func testCRC32CKnownVector() {
        XCTAssertEqual(CRC32C.compute(Data("123456789".utf8)), 0xE3069283)
    }

    func testHeaderRoundTrip() throws {
        let expected = SwiftL2Frame(
            transferID: 42,
            packetIndex: 7,
            stripeID: 3,
            stripePosition: 2,
            flags: 0x81,
            reserved: 0,
            payload: Data([0, 1, 2, 3, 255])
        )
        let encoded = SwiftL2FrameCodec.encode(expected)
        XCTAssertEqual(encoded.count, 37)
        XCTAssertEqual(try SwiftL2FrameCodec.decode(encoded), expected)
    }

    func testRejectsWrongMagic() {
        var encoded = makeEncodedFrame()
        encoded[0] ^= 0xFF
        XCTAssertThrowsError(try SwiftL2FrameCodec.decode(encoded))
    }

    func testRejectsNonzeroReservedBits() {
        var encoded = makeEncodedFrame()
        encoded[28] = 1
        XCTAssertThrowsError(try SwiftL2FrameCodec.decode(encoded))
    }

    func testRejectsInconsistentPayloadLength() {
        var encoded = makeEncodedFrame()
        encoded[18] = 2
        XCTAssertThrowsError(try SwiftL2FrameCodec.decode(encoded))
    }

    func testRejectsCRCMismatch() {
        var encoded = makeEncodedFrame()
        encoded[32] ^= 0x80
        XCTAssertThrowsError(try SwiftL2FrameCodec.decode(encoded))
    }

    func testAcceptsZeroEthernetPadding() throws {
        var encoded = makeEncodedFrame()
        encoded.append(contentsOf: [0, 0, 0, 0])
        XCTAssertNoThrow(try SwiftL2FrameCodec.decode(encoded))
    }

    func testRejectsNonzeroPadding() {
        var encoded = makeEncodedFrame()
        encoded.append(1)
        XCTAssertThrowsError(try SwiftL2FrameCodec.decode(encoded))
    }

    private func makeEncodedFrame() -> Data {
        SwiftL2FrameCodec.encode(
            SwiftL2Frame(
                transferID: 1,
                packetIndex: 0,
                stripeID: 0,
                stripePosition: 0,
                flags: 1,
                reserved: 0,
                payload: Data([10, 20, 30])
            ))
    }
}
