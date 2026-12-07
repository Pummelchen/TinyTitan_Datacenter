import Foundation
import XCTest
@testable import TB4NetSwift

final class InlineReceiveQueueTests: XCTestCase {
    func testRejectsGapThenAcceptsMissingFrameInOrder() {
        var queue = InlineReceiveQueue()
        XCTAssertEqual(queue.enqueue(makeFrame(1)), .enqueued)
        XCTAssertEqual(queue.enqueue(makeFrame(3)), .outOfOrder)
        XCTAssertEqual(queue.enqueue(makeFrame(2)), .enqueued)
        XCTAssertEqual(queue.enqueue(makeFrame(3)), .enqueued)
        XCTAssertEqual(queue.dequeue()?.transferID, 1)
        XCTAssertEqual(queue.dequeue()?.transferID, 2)
        XCTAssertEqual(queue.dequeue()?.transferID, 3)
    }

    func testDuplicateDoesNotAdvanceOrDuplicateDelivery() {
        var queue = InlineReceiveQueue()
        XCTAssertEqual(queue.enqueue(makeFrame(1)), .enqueued)
        XCTAssertEqual(queue.enqueue(makeFrame(1)), .duplicate)
        XCTAssertEqual(queue.count, 1)
        XCTAssertEqual(queue.enqueue(makeFrame(2)), .enqueued)
        XCTAssertEqual(queue.count, 2)
    }

    func testQueueFullRecoversAfterDequeueWithoutReordering() {
        var queue = InlineReceiveQueue(capacity: 2)
        XCTAssertEqual(queue.enqueue(makeFrame(1)), .enqueued)
        XCTAssertEqual(queue.enqueue(makeFrame(2)), .enqueued)
        XCTAssertEqual(queue.enqueue(makeFrame(3)), .queueFull)
        XCTAssertEqual(queue.dequeue()?.transferID, 1)
        XCTAssertEqual(queue.enqueue(makeFrame(3)), .enqueued)
        XCTAssertEqual(queue.dequeue()?.transferID, 2)
        XCTAssertEqual(queue.dequeue()?.transferID, 3)
    }

    func testWraparoundSkipsZero() {
        XCTAssertTrue(InlineReceiveQueue.isNext(lastCompletedID: UInt32.max, candidateID: 1))
        XCTAssertFalse(InlineReceiveQueue.isNext(lastCompletedID: UInt32.max, candidateID: 0))
        XCTAssertFalse(InlineReceiveQueue.isNext(lastCompletedID: 0, candidateID: 0))
    }

    func testDefaultCapacityAccommodatesEntireSenderWindow() {
        var queue = InlineReceiveQueue()
        XCTAssertEqual(InlineReceiveQueue.defaultCapacity, 32)
        for id in 1...16 {
            XCTAssertEqual(queue.enqueue(makeFrame(UInt32(id))), .enqueued)
        }
        XCTAssertEqual(queue.count, 16)
    }

    private func makeFrame(_ id: UInt32) -> SwiftL2Frame {
        SwiftL2Frame(
            transferID: id,
            packetIndex: 0,
            stripeID: 0,
            stripePosition: 0,
            flags: 0x80,
            reserved: 0,
            payload: Data([UInt8(truncatingIfNeeded: id)])
        )
    }
}
