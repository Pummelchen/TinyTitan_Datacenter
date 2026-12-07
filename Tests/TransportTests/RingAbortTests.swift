import Core
import Foundation
import Transport
import XCTest

final class RingAbortTests: XCTestCase {
    func testWatchdogClosesBothLinksDuringBlockedCollective() {
        let rank = Rank(rawValue: 0)!
        let next = AbortTestChannel(stallBroadcast: true)
        let previous = AbortTestChannel(stallBroadcast: false)
        let ring = BidirectionalRingTransport(
            rank: rank, clusterDigest: Digest.sha256(Data()), sockNext: next,
            sockPrev: previous, maxPayloadBytes: 32
        )
        let collectiveFinished = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            var byte: UInt8 = 42
            do {
                try ring.broadcastFast(root: rank, buffer: &byte, byteCount: 1)
                XCTFail("Expected close to interrupt the broadcast")
            } catch {}
            collectiveFinished.signal()
        }
        XCTAssertEqual(next.started.wait(timeout: .now() + 2), .success)

        let abortFinished = DispatchSemaphore(value: 0)
        DispatchQueue.global().async {
            do {
                try ring.abort()
                XCTFail("Expected the blocked neighbor's notice to fail")
            } catch {
                guard case TransportError.abortFailed = error else {
                    XCTFail("Unexpected error: \(error)")
                    abortFinished.signal()
                    return
                }
            }
            abortFinished.signal()
        }
        let finished = abortFinished.wait(timeout: .now() + 2)
        XCTAssertEqual(finished, .success)
        if finished != .success {
            // Unstick a regression so the test process can still exit.
            next.close()
            previous.close()
            _ = abortFinished.wait(timeout: .now() + 2)
        }
        XCTAssertEqual(collectiveFinished.wait(timeout: .now() + 2), .success)
        XCTAssertEqual(previous.deliveredNotice?.messageType, WireMessageType.abort.rawValue)
        XCTAssertEqual(previous.deliveredNotice?.sequenceID, 0)
        ring.close()
        XCTAssertEqual(next.closeCount, 1)
        XCTAssertEqual(previous.closeCount, 1)
    }
}

private final class AbortTestChannel: FrameChannel, @unchecked Sendable {
    let supportsNonBlockingInlineSend = true
    let started = DispatchSemaphore(value: 0)
    private let sendLock = NSLock()
    private let state = NSCondition()
    private let stallBroadcast: Bool
    private(set) var closeCount = 0
    private(set) var deliveredNotice: WireFrameHeader?

    init(stallBroadcast: Bool) { self.stallBroadcast = stallBroadcast }

    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {
        sendLock.lock()
        defer { sendLock.unlock() }
        state.lock()
        defer { state.unlock() }
        if stallBroadcast && header.messageType == WireMessageType.broadcast.rawValue {
            started.signal()
            while closeCount == 0 { state.wait() }
        }
        guard closeCount == 0 else { throw TransportError.peerClosed }
        if header.messageType == WireMessageType.abort.rawValue { deliveredNotice = header }
    }

    func recvFrame(
        expectedType: WireMessageType, expectedSequenceID: UInt64, expectedDigestPrefix: UInt64,
        expectedLayer: UInt8, expectedHop: UInt8, expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer, expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader {
        throw TransportError.peerClosed
    }

    func close() {
        state.lock()
        closeCount += 1
        state.broadcast()
        state.unlock()
    }
}
