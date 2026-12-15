import Darwin
import Foundation
import XCTest
@testable import TB4NetSwift

final class BPFChannelTests: XCTestCase {
    func testPermissionFailureSurvivesMissingDevices() throws {
        XCTAssertThrowsError(
            try BPFChannel.openDescriptor(interface: "test") { index in
                (-1, index == 1 ? EACCES : ENOENT)
            }
        ) { error in
            guard case BPFChannelError.openFailed("test", EACCES) = error else {
                return XCTFail("Permission failure lost: \(error)")
            }
        }
        let fd = try BPFChannel.openDescriptor(interface: "test") { index in
            index == 2 ? (7, 0) : (-1, EACCES)
        }
        XCTAssertEqual(fd, 7)
    }

    func testPaddedAndShortWrites() throws {
        try BPFChannel.validateWrite(46, requested: 46)
        try BPFChannel.validateWrite(60, requested: 46)
        XCTAssertThrowsError(try BPFChannel.validateWrite(45, requested: 46))
        XCTAssertThrowsError(try BPFChannel.validateWrite(0, requested: 46))
    }

    func testReceiveDrainsAllMatchingRecordsFromOneReadInOrder() throws {
        let local: [UInt8] = [1, 2, 3, 4, 5, 6]
        let peer: [UInt8] = [6, 5, 4, 3, 2, 1]
        let header = local + peer + [0x88, 0xB5]
        let first = Data(header + Array(repeating: 1, count: 32))
        let second = Data(header + Array(repeating: 2, count: 32))
        let foreign = Data(peer + local + [0x88, 0xB5] + Array(repeating: 0, count: 32))
        let batch = makeRecord(first) + makeRecord(foreign) + makeRecord(second)

        var descriptors: [Int32] = [-1, -1]
        let opened = socketpair(AF_UNIX, SOCK_DGRAM, 0, &descriptors)
        XCTAssertEqual(opened, 0)
        guard opened == 0 else { return }
        let channel = BPFChannel(descriptor: descriptors[0], localMAC: local, peerMAC: peer, etherType: 0x88B5)
        defer {
            channel.close()
            Darwin.close(descriptors[1])
        }
        let written = batch.withUnsafeBytes { Darwin.write(descriptors[1], $0.baseAddress, $0.count) }
        XCTAssertEqual(written, batch.count)
        XCTAssertEqual(try channel.receive(timeoutMilliseconds: 100), first)
        XCTAssertEqual(try channel.receive(timeoutMilliseconds: 0), second)
        XCTAssertThrowsError(try channel.receive(timeoutMilliseconds: 0)) { error in
            guard case BPFChannelError.timeout = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }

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

    func testBroadcastTelemetryModeAcceptsAnySource() {
        let local: [UInt8] = [1, 2, 3, 4, 5, 6]
        let peer: [UInt8] = [6, 5, 4, 3, 2, 1]
        let broadcast = [UInt8](repeating: 0xFF, count: 6)
        let frame = Data(peer + broadcast + [0x88, 0xB6] + Array(repeating: 0, count: 46))
        XCTAssertFalse(
            BPFChannel.accepts(frame: frame, localMAC: local, peerMAC: broadcast, etherType: 0x88B6))
        XCTAssertTrue(
            BPFChannel.accepts(
                frame: frame,
                localMAC: local,
                peerMAC: broadcast,
                etherType: 0x88B6,
                receiveMode: .anySourceToLocalOrBroadcast
            )
        )
        let foreign = Data(peer + [2, 2, 2, 2, 2, 2] + Array(repeating: 0, count: 46))
        XCTAssertFalse(
            BPFChannel.accepts(
                frame: foreign,
                localMAC: local,
                peerMAC: broadcast,
                etherType: 0x88B6,
                receiveMode: .anySourceToLocalOrBroadcast
            )
        )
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
