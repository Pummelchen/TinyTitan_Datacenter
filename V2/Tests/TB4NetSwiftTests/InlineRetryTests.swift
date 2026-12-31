import Dispatch
import Synchronization
import XCTest
@testable import TB4NetSwift

final class InlineRetryTests: XCTestCase {
    func testRetransmitsWhileReceiverWaitsForLostFirstWrite() throws {
        let writes = Mutex(0)
        let retry = DispatchSemaphore(value: 0)
        let count = try InlineRetry.exchange(timeoutMilliseconds: 1000) { _ in
            if writes.withLock({
                $0 += 1
                return $0
            }) == 2 {
                retry.signal()
            }
        } receiveAcknowledgement: { budget in
            retry.wait(timeout: .now() + .milliseconds(Int(budget))) == .success
        }
        XCTAssertGreaterThanOrEqual(count, 1)
        XCTAssertEqual(writes.withLock { $0 }, count + 1)
    }

    func testStaleReplyPrecedesMatchingAckAndRetriesStopAfterReturn() throws {
        let expectedID = 17
        let writes = Mutex(0)
        let retry = DispatchSemaphore(value: 0)
        var deliveredStaleReply = false
        let count = try InlineRetry.exchange(timeoutMilliseconds: 1000) { _ in
            let writeNumber = writes.withLock {
                $0 += 1
                return $0
            }
            if writeNumber == 2 { retry.signal() }
        } receiveAcknowledgement: { budget in
            let replyID: Int
            if !deliveredStaleReply {
                deliveredStaleReply = true
                replyID = expectedID - 1
            } else {
                guard retry.wait(timeout: .now() + .milliseconds(Int(budget))) == .success else { return false }
                replyID = expectedID
            }
            return replyID == expectedID
        }
        XCTAssertTrue(deliveredStaleReply)
        XCTAssertGreaterThanOrEqual(count, 1)
        let writesAtReturn = writes.withLock { $0 }
        XCTAssertEqual(writesAtReturn, count + 1)
        // Allow ten retry intervals to elapse after the matching acknowledgement.
        Thread.sleep(forTimeInterval: 0.020)
        XCTAssertEqual(writes.withLock { $0 }, writesAtReturn)
    }

    func testBackgroundWriteErrorPropagatesDuringReceive() {
        let first = Mutex(true)
        let failed = DispatchSemaphore(value: 0)
        XCTAssertThrowsError(
            try InlineRetry.exchange(timeoutMilliseconds: 1000) { _ in
                if first.withLock({
                    let wasFirst = $0
                    $0 = false
                    return wasFirst
                }) {
                    return
                }
                failed.signal()
                throw BPFChannelError.closed
            } receiveAcknowledgement: { budget in
                _ = failed.wait(timeout: .now() + .milliseconds(Int(budget)))
                return false
            }
        ) { error in
            guard case BPFChannelError.closed = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }

    func testUnacknowledgedSendExpires() {
        let silent = DispatchSemaphore(value: 0)
        XCTAssertThrowsError(
            try InlineRetry.exchange(timeoutMilliseconds: 30) { _ in
            } receiveAcknowledgement: { budget in
                _ = silent.wait(timeout: .now() + .milliseconds(Int(budget)))
                throw BPFChannelError.timeout
            }
        ) { error in
            guard case BPFChannelError.timeout = error else { return XCTFail("Unexpected error: \(error)") }
        }
    }
}
