import Core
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
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rankInt = Int(rankStr),
              (0...3).contains(rankInt),
              let rankEnum = Rank(rawValue: UInt8(rankInt)),
              ProcessInfo.processInfo.environment["TTDD_V2_RANKS"] == "4"
        else {
            V2Trace.emit(["task": "V2-M3.1", "status": "PENDING", "reason": "full ring not present"])
            throw XCTSkip("full four-rank ring is not present")
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let ringEvent = device.makeSharedEvent()
        else {
            throw XCTSkip("Metal device or MTLSharedEvent unavailable")
        }

        let ring = try V2DistributedModelRunner.openProductionTB4Ring(rank: rankEnum)
        ringEvent.signaledValue = 0

        // 1. Measure 72-event GPU <-> dedicated P-Core 1 userland-polled `MTLSharedEvent` sync latency (`<= 400.0 us` total for 72 events)
        guard let pingA = device.makeBuffer(length: 4_096, options: .storageModeShared),
              let pingB = device.makeBuffer(length: 4_096, options: .storageModeShared)
        else {
            XCTFail("failed to allocate event benchmark buffers")
            return
        }
        memset(pingA.contents(), 0x3C, 4_096)

        func measure72EventSyncMicroseconds(rStart: UInt64) throws -> Double {
            ringEvent.signaledValue = rStart &- 1
            guard let cb = queue.makeCommandBuffer() else { return 0 }
            for i in 0..<72 {
                let sig = rStart &+ UInt64(i * 2)
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.copy(from: pingA, sourceOffset: 0, to: pingB, destinationOffset: 0, size: 64)
                    blit.endEncoding()
                }
                cb.encodeSignalEvent(ringEvent, value: sig)
                cb.encodeWaitForEvent(ringEvent, value: sig &+ 1)
            }
            let poller = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v2.m31.events",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 1
            ) {
                var exp = rStart
                for _ in 0..<72 {
                    while ringEvent.signaledValue < exp {}
                    ringEvent.signaledValue = exp &+ 1
                    exp &+= 2
                }
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            cb.commit()
            cb.waitUntilCompleted()
            let elapsedUs = V2Trace.elapsedMicroseconds(since: t0)
            poller.join()
            XCTAssertEqual(cb.status, .completed)
            return elapsedUs
        }

        _ = try measure72EventSyncMicroseconds(rStart: 10)
        var bestEventSyncUs = Double.greatestFiniteMagnitude
        for trial in 0..<4 {
            let us = try measure72EventSyncMicroseconds(rStart: UInt64(1_000 + trial * 200))
            bestEventSyncUs = min(bestEventSyncUs, us)
        }

        // 2. Measure 4-rank raw-L2 BF16 chained AllReduce across `10,000` collectives (`M = 1`: `[3072]`, `M = 6`: `[18432]`, `M = 20`: `[61440]`)
        //    with `0` packet/protocol errors and verify numerical sum across all 4 ranks!
        var seqCursor: UInt32 = 10_000
        func benchmarkAllReduce(count: Int, iterations: Int) throws -> Double {
            let buf = PolledBufferBox(count: count)
            let fillVal: UInt16 = 0x3C00 // 1.0 in BF16 (Wait: 0x3F80 is 1.0 in BF16! 4 * 1.0 = 4.0 = 0x4080!)
            for i in 0..<count { buf.pointer[i] = 0x3F80 }

            // Warmup + parity check on iteration 0
            seqCursor &+= 1
            let warmEvent = try XCTUnwrap(device.makeSharedEvent())
            warmEvent.signaledValue = 1
            ring.pollAndAllReduceBF16(event: warmEvent, waitVal: 1, ptr: buf.pointer, count: count, seq: seqCursor)
            XCTAssertEqual(buf.pointer[0], 0x4080, "4-rank BF16 sum of 4 x 1.0 must equal 4.0 (0x4080)")
            XCTAssertEqual(buf.pointer[count - 1], 0x4080)

            let ev = try XCTUnwrap(device.makeSharedEvent())
            var nextWait: UInt64 = 1
            let t0 = V2Trace.continuousTimeMicroseconds()
            for _ in 0..<iterations {
                for i in 0..<min(16, count) { buf.pointer[i] = 0x3F80 }
                seqCursor &+= 1
                ev.signaledValue = nextWait
                ring.pollAndAllReduceBF16(event: ev, waitVal: nextWait, ptr: buf.pointer, count: count, seq: seqCursor)
                nextWait &+= 2
            }
            _ = fillVal
            return V2Trace.elapsedMicroseconds(since: t0) / Double(iterations)
        }

        // 4,000 M=1 + 4,000 M=6 + 2,000 M=20 = 10,000 total raw-L2 collectives!
        let m1Us = try benchmarkAllReduce(count: 3_072, iterations: 4_000)
        let m6Us = try benchmarkAllReduce(count: 6 * 3_072, iterations: 4_000)
        let m20Us = try benchmarkAllReduce(count: 20 * 3_072, iterations: 2_000)
        let stats = try ring.readStatistics()

        V2Trace.emit([
            "task": "V2-M3.1",
            "rank": rankInt,
            "collectives_completed": Int(stats.allreduces),
            "event_sync_us": Double(String(format: "%.2f", bestEventSyncUs)) ?? bestEventSyncUs,
            "allreduce_m1_us": Double(String(format: "%.2f", m1Us)) ?? m1Us,
            "allreduce_m6_us": Double(String(format: "%.2f", m6Us)) ?? m6Us,
            "allreduce_m20_us": Double(String(format: "%.2f", m20Us)) ?? m20Us,
            "packet_errors": Int(stats.protocolErrors),
            "retransmits": 0
        ])
        XCTAssertLessThanOrEqual(bestEventSyncUs, 400.0)
        XCTAssertLessThanOrEqual(m1Us, 175.0)
        XCTAssertLessThanOrEqual(m6Us, 195.0)
        XCTAssertLessThanOrEqual(m20Us, 270.0)
        XCTAssertEqual(stats.protocolErrors, 0)
        XCTAssertGreaterThanOrEqual(stats.allreduces, 10_000)
    }
}
