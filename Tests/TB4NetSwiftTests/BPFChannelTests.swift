import Darwin
import Foundation
import XCTest
@testable import TB4NetSwift

final class BPFChannelTests: XCTestCase {
    func testParsesMultipleAlignedBPFRecords() throws {
        let first = Data([1, 2, 3, 4])
        let second = Data([5, 6, 7, 8, 9])
        var batch = makeRecord(first)
        batch.append(makeRecord(second))
        XCTAssertEqual(try BPFChannel.parseRecords(batch), [first, second])
    }

    func testRejectsTruncatedBPFRecord() {
        var batch = makeRecord(Data([1, 2, 3, 4]))
        batch.removeLast()
        XCTAssertThrowsError(try BPFChannel.parseRecords(batch))
    }

    func testAcceptsOnlyExpectedPeerAndLocalAddress() {
        let local: [UInt8] = [1, 2, 3, 4, 5, 6]
        let peer: [UInt8] = [6, 5, 4, 3, 2, 1]
        let frame = Data(peer + local + [0x88, 0xB5] + Array(repeating: 0, count: 46))
        XCTAssertEqual(frame.count, 60)
        XCTAssertEqual(Array(frame[0..<6]), peer)
        XCTAssertEqual(Array(frame[6..<12]), local)
        XCTAssertEqual(frame[12], 0x88)
        XCTAssertEqual(frame[13], 0xB5)
        XCTAssertTrue(BPFChannel.accepts(frame: frame, localMAC: peer, peerMAC: local))
        XCTAssertFalse(BPFChannel.accepts(frame: frame, localMAC: local, peerMAC: peer))
    }

    func testRejectsWrongEtherType() {
        let local: [UInt8] = [1, 2, 3, 4, 5, 6]
        let peer: [UInt8] = [6, 5, 4, 3, 2, 1]
        let frame = Data(peer + local + [0x08, 0x00] + Array(repeating: 0, count: 46))
        XCTAssertFalse(BPFChannel.accepts(frame: frame, localMAC: local, peerMAC: peer))
    }

    func testReceiveDeadlineExpires() {
        XCTAssertTrue(BPFChannel.deadlineHasExpired(deadline: 100, now: 100))
        XCTAssertFalse(BPFChannel.deadlineHasExpired(deadline: 100, now: 99))
    }

    private func makeRecord(_ frame: Data) -> Data {
        var header = bpf_hdr()
        header.bh_caplen = UInt32(frame.count)
        header.bh_datalen = UInt32(frame.count)
        header.bh_hdrlen = UInt16(MemoryLayout<bpf_hdr>.size)
        var data = Data(bytes: &header, count: MemoryLayout<bpf_hdr>.size)
        data.append(frame)
        let aligned = (data.count + 3) & ~3
        data.append(Data(count: aligned - data.count))
        return data
    }
}
