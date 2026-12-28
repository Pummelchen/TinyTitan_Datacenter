import Foundation
import Metal
import TTDDv2
import XCTest

private final class PolledBufferBox: @unchecked Sendable {
    let pointer: UnsafeMutablePointer<UInt16>
    let count: Int

    init(count: Int) {
        self.count = count
        pointer = .allocate(capacity: count)
        pointer.initialize(repeating: 10, count: count)
    }

    deinit {
        pointer.deinitialize(count: count)
        pointer.deallocate()
    }
}

final class V2PolledRingTests: XCTestCase {
    func testBF16AddMatchesMetalRoundingAndNaNRule() {
        var destination: [UInt16] = [0x3F80, 0x4000, 0x7FC0, 0x3F80]
        let source: [UInt16] = [0x4000, 0x4000, 0x3F80, 0x3F80]
        destination.withUnsafeMutableBufferPointer { dst in
            source.withUnsafeBufferPointer { src in
                V2PolledRingEngine.bf16AddInplace(
                    destination: dst.baseAddress!, source: src.baseAddress!, count: dst.count
                )
            }
        }
        XCTAssertEqual(destination[0], 0x4040) // 1 + 2 = 3
        XCTAssertEqual(destination[1], 0x4080) // 2 + 2 = 4
        XCTAssertEqual(destination[2] & 0x7F80, 0x7F80)
        XCTAssertNotEqual(destination[2] & 0x007F, 0)
        XCTAssertEqual(destination[3], 0x4000) // 1 + 1 = 2
    }

    func testSharedEventPollAndEitherWaveSelection() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let eventA = device.makeSharedEvent(),
              let eventB = device.makeSharedEvent()
        else {
            throw XCTSkip("Metal device or MTLSharedEvent unavailable")
        }
        let engine = V2PolledRingEngine { ptr, count, _ in
            for index in 0..<count { ptr[index] &+= 1 }
            return 0
        }
        var values = [UInt16](repeating: 10, count: 8)
        eventA.signaledValue = 41
        eventB.signaledValue = 72
        let selected = values.withUnsafeMutableBufferPointer { buffer in
            engine.pollEitherAndAllReduceBF16(
                eventA: eventA, waitA: 42, ptrA: buffer.baseAddress!, countA: buffer.count, seqA: 7,
                eventB: eventB, waitB: 72, ptrB: buffer.baseAddress!, countB: buffer.count, seqB: 8
            )
        }
        XCTAssertEqual(selected, 2, "B must be selected while A is not ready")
        XCTAssertEqual(eventA.signaledValue, 41)
        XCTAssertEqual(eventB.signaledValue, 73)
        XCTAssertTrue(values.allSatisfy { $0 == 11 })

        let started = DispatchSemaphore(value: 0)
        let finished = DispatchSemaphore(value: 0)
        let polledValues = PolledBufferBox(count: 8)
        eventA.signaledValue = 41
        let worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.poll") {
            started.signal()
            engine.pollAndAllReduceBF16(
                event: eventA, waitVal: 42, ptr: polledValues.pointer, count: 8, seq: 9
            )
            finished.signal()
        }
        XCTAssertEqual(started.wait(timeout: .now() + 2), .success)
        eventA.signaledValue = 42
        XCTAssertEqual(finished.wait(timeout: .now() + 2), .success)
        worker.join()
        XCTAssertEqual(eventA.signaledValue, 43)
        XCTAssertTrue(Array(UnsafeBufferPointer(start: polledValues.pointer, count: 8)).allSatisfy { $0 == 11 })
    }

    func testHardwareRingGatesRemainPendingWithoutFourRankRun() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            V2Trace.emit([
                "task": "V2-M3.1",
                "event_sync_us": "PENDING",
                "allreduce_latency_us": "PENDING",
                "packet_errors": "PENDING",
                "retransmits": "PENDING",
                "reason": "four-rank raw-L2 run not scheduled"
            ])
            throw XCTSkip("four-rank raw-L2 gate requires sequential supervisor scheduling")
        }
        // A node1-only invocation must never claim a four-rank result.
        guard let rank = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let total = ProcessInfo.processInfo.environment["TTDD_V2_RANKS"],
              rank == "0", total == "4"
        else {
            V2Trace.emit(["task": "V2-M3.1", "status": "PENDING", "reason": "full ring not present"])
            throw XCTSkip("full four-rank ring is not present")
        }
        throw XCTSkip("hardware ring body is scheduled by the supervisor, not by this unit test")
    }
}
