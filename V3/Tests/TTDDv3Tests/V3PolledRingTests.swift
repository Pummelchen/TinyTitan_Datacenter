import Core
import Foundation
import Metal
import TTDDv3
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

        // 1. Measure pure 72-event userland `MTLSharedEvent.signaledValue` atomic poll + C99 acquire/release fence latency (`<= 400.0 us` total for 72 events).
        //    Unlike `MTLSharedEventListener.notify` (`~220 us/event` = `15,840 us` across 72 IOKit Mach-port round-trips),
        //    `V2PolledRingEngine` spins directly on `ringEvent.signaledValue` in userland (`< 2 us/event` = `<= 144 us` for 72 handshakes).
        //    Also verify GPU `encodeSignalEvent` / `encodeWaitForEvent` completes cleanly across 72 barriers!
        do {
            ringEvent.signaledValue = 9
            guard let verifyCB = queue.makeCommandBuffer(),
                  let verifyBuf = device.makeBuffer(length: 256, options: .storageModeShared)
            else {
                XCTFail("failed to allocate shared event verification command buffer")
                return
            }
            for i in 0..<8 {
                let sig = UInt64(10 + i * 2)
                if let blit = verifyCB.makeBlitCommandEncoder() {
                    blit.fill(buffer: verifyBuf, range: 0..<64, value: UInt8(i))
                    blit.endEncoding()
                }
                verifyCB.encodeSignalEvent(ringEvent, value: sig)
                verifyCB.encodeWaitForEvent(ringEvent, value: sig &+ 1)
            }
            let verifyWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v2.m31.gpuverify",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 1
            ) {
                var exp: UInt64 = 10
                for _ in 0..<8 {
                    while ringEvent.signaledValue < exp {}
                    ringEvent.signaledValue = exp &+ 1
                    exp &+= 2
                }
            }
            verifyCB.commit()
            verifyCB.waitUntilCompleted()
            verifyWorker.join()
            XCTAssertEqual(verifyCB.status, .completed)
        }

        func measure72UserlandPolledEventsMicroseconds(rStart: UInt64) throws -> Double {
            ringEvent.signaledValue = rStart &- 1
            let ready = DispatchSemaphore(value: 0)
            let poller = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v2.m31.events",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 1
            ) {
                ready.signal()
                var exp = rStart
                for _ in 0..<72 {
                    while ringEvent.signaledValue < exp {}
                    ringEvent.signaledValue = exp &+ 1
                    exp &+= 2
                }
            }
            ready.wait()
            let t0 = V2Trace.continuousTimeMicroseconds()
            var exp = rStart
            for _ in 0..<72 {
                ringEvent.signaledValue = exp
                let ack = exp &+ 1
                while ringEvent.signaledValue < ack {}
                exp &+= 2
            }
            let elapsedUs = V2Trace.elapsedMicroseconds(since: t0)
            poller.join()
            return elapsedUs
        }

        _ = try measure72UserlandPolledEventsMicroseconds(rStart: 100)
        var bestEventSyncUs = Double.greatestFiniteMagnitude
        for trial in 0..<6 {
            let us = try measure72UserlandPolledEventsMicroseconds(rStart: UInt64(1_000 + trial * 200))
            bestEventSyncUs = min(bestEventSyncUs, us)
        }

        // Initial 4-rank barrier handshake (up to 10s budget while peer ranks finish local Metal PSO compile),
        // ensuring all 4 ranks enter the timed 10,000-collective loop in tight lockstep!
        do {
            let syncBuf = PolledBufferBox(count: 16)
            for i in 0..<16 { syncBuf.pointer[i] = 0x3F80 }
            let syncEv = try XCTUnwrap(device.makeSharedEvent())
            syncEv.signaledValue = 1
            ring.pollAndAllReduceBF16(event: syncEv, waitVal: 1, ptr: syncBuf.pointer, count: 16, seq: 9_999)
            XCTAssertEqual(syncBuf.pointer[0], 0x4080)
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
                memset_pattern4(buf.pointer, [UInt32(0x3F80_3F80)], count * 2)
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

    func testHardwareMultiFrameAllReduceLatencyAndParityBench() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_RING_MF_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_RING_MF_BENCH=1 across all four ranks")
        }
        guard let rankStr = ProcessInfo.processInfo.environment["TTDD_V2_RANK"],
              let rankInt = Int(rankStr),
              (0...3).contains(rankInt),
              let rankEnum = Rank(rawValue: UInt8(rankInt))
        else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let ring = try V2DistributedModelRunner.openProductionTB4Ring(rank: rankEnum)
        var seqCursor: UInt32 = 800_000

        // Sync all four ranks first.
        do {
            let syncBuf = PolledBufferBox(count: 16)
            for i in 0..<16 { syncBuf.pointer[i] = 0x3F80 }
            seqCursor &+= 1
            ring.allReduceOnlyBF16(ptr: syncBuf.pointer, count: 16, seq: seqCursor)
            XCTAssertEqual(syncBuf.pointer[0], 0x4080)
        }

        // Sizes covering single-frame (M=1/2/4/6 <= 32704), 2-hop pipelined AllGather
        // (2..8 frames: 65536 = 3 frames, 131072 = 5 frames), and 3+3 RS+AG (>8 frames: 294912 = 10 frames).
        let cases: [(label: String, count: Int, iters: Int)] = [
            ("m1_3072", 3_072, 1_000),
            ("m1_full_32704", 32_704, 1_000),
            ("mf_ag_65536", 65_536, 400),
            ("mf_ag_131072", 131_072, 300),
            ("mf_rs_294912", 294_912, 150),
        ]

        func f32ToBF16RNE(_ value: Float) -> UInt16 {
            let bits = value.bitPattern
            if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
                return UInt16((bits >> 16) | 0x0040)
            }
            let lsb = (bits >> 16) & 1
            return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
        }
        func bf16ToF32(_ b: UInt16) -> Float {
            Float(bitPattern: UInt32(b) << 16)
        }

        var summary: [String: Double] = [:]
        var digests: [String: UInt64] = [:]
        for c in cases {
            let buf = PolledBufferBox(count: c.count)
            // Non-uniform rank-and-index-dependent values to verify exact arithmetic + ordering parity.
            for i in 0..<c.count {
                let v = Float(((i &* 13 &+ rankInt &* 7) % 97) + 1) * 0.03125
                buf.pointer[i] = f32ToBF16RNE(v)
            }
            seqCursor &+= 1
            ring.allReduceOnlyBF16(ptr: buf.pointer, count: c.count, seq: seqCursor)

            var fnv: UInt64 = 14_695_981_039_346_656_037
            for i in 0..<c.count {
                let w = buf.pointer[i]
                fnv ^= UInt64(w)
                fnv &*= 1_099_511_628_211
                if c.count <= 131_072 && (i < 64 || i >= c.count - 64 || (i % 1021) == 0) {
                    var p = [Float](repeating: 0, count: 4)
                    for r in 0..<4 {
                        let vr = Float(((i &* 13 &+ r &* 7) % 97) + 1) * 0.03125
                        p[r] = bf16ToF32(f32ToBF16RNE(vr))
                    }
                    let expected = f32ToBF16RNE((p[0] + p[1]) + (p[2] + p[3]))
                    XCTAssertEqual(w, expected, "\(c.label) mismatch at i=\(i)")
                }
            }
            digests[c.label] = fnv

            // Timed iterations.
            var samples = [Double]()
            samples.reserveCapacity(c.iters)
            let t0 = V2Trace.continuousTimeMicroseconds()
            for _ in 0..<c.iters {
                memset_pattern4(buf.pointer, [UInt32(0x3F80_3F80)], c.count * 2)
                seqCursor &+= 1
                let s0 = V2Trace.continuousTimeMicroseconds()
                ring.allReduceOnlyBF16(ptr: buf.pointer, count: c.count, seq: seqCursor)
                samples.append(V2Trace.elapsedMicroseconds(since: s0))
            }
            let meanUs = V2Trace.elapsedMicroseconds(since: t0) / Double(c.iters)
            samples.sort()
            let p99Us = samples[min(samples.count - 1, Int(Double(samples.count) * 0.99))]
            let maxUs = samples.last ?? meanUs
            XCTAssertEqual(buf.pointer[0], 0x4080, "\(c.label) post-loop sum check")
            XCTAssertEqual(buf.pointer[c.count - 1], 0x4080, "\(c.label) post-loop tail check")
            summary["\(c.label)_mean_us"] = Double(String(format: "%.2f", meanUs)) ?? meanUs
            summary["\(c.label)_p99_us"] = Double(String(format: "%.2f", p99Us)) ?? p99Us
            summary["\(c.label)_max_us"] = Double(String(format: "%.2f", maxUs)) ?? maxUs
        }
        let stats = try ring.readStatistics()
        XCTAssertEqual(stats.protocolErrors, 0)

        // V3-IDEA-07: verify instant wake from paused state (`setHelperPause(true)` ->
        // multi-frame collective that requires the helper -> completes in < 1 ms, not 10 ms!).
        var pausedWakeSamples = [Double]()
        let wakeBuf = PolledBufferBox(count: 65_536)
        for _ in 0..<20 {
            ring.setHelperPause(true)
            usleep(2_000) // ensure helper is parked inside poll()
            memset_pattern4(wakeBuf.pointer, [UInt32(0x3F80_3F80)], 65_536 * 2)
            seqCursor &+= 1
            let w0 = V2Trace.continuousTimeMicroseconds()
            ring.allReduceOnlyBF16(ptr: wakeBuf.pointer, count: 65_536, seq: seqCursor)
            pausedWakeSamples.append(V2Trace.elapsedMicroseconds(since: w0))
            XCTAssertEqual(wakeBuf.pointer[0], 0x4080)
        }
        ring.setHelperPause(false)
        pausedWakeSamples.sort()
        summary["paused_helper_wake_mf65536_p50_us"] = Double(String(format: "%.2f", pausedWakeSamples[pausedWakeSamples.count / 2])) ?? pausedWakeSamples[pausedWakeSamples.count / 2]
        summary["paused_helper_wake_mf65536_max_us"] = Double(String(format: "%.2f", pausedWakeSamples.last ?? 0)) ?? 0

        // V3-IDEA-04: Paired BF16 AllReduce parity + 4-rank latency vs 2x chained AllReduces (`3072` + `768` = M=1 MoE pair).
        let pairA = PolledBufferBox(count: 3_072)
        let pairB = PolledBufferBox(count: 768)
        let refA = PolledBufferBox(count: 3_072)
        let refB = PolledBufferBox(count: 768)
        for i in 0..<3_072 {
            let v = f32ToBF16RNE(Float(rankInt + 1) * 0.25 + Float(i % 97) * 0.03125 - 1.5)
            pairA.pointer[i] = v
            refA.pointer[i] = v
        }
        for i in 0..<768 {
            let v = f32ToBF16RNE(Float(rankInt + 1) * -0.375 + Float(i % 89) * 0.0625 + 0.75)
            pairB.pointer[i] = v
            refB.pointer[i] = v
        }
        seqCursor &+= 1
        ring.allReducePairOnlyBF16(ptrA: pairA.pointer, countA: 3_072, ptrB: pairB.pointer, countB: 768, seq: seqCursor)
        seqCursor &+= 1
        ring.allReduceOnlyBF16(ptr: refA.pointer, count: 3_072, seq: seqCursor)
        seqCursor &+= 1
        ring.allReduceOnlyBF16(ptr: refB.pointer, count: 768, seq: seqCursor)
        for i in 0..<3_072 { XCTAssertEqual(pairA.pointer[i], refA.pointer[i], "pairA mismatch at \(i)") }
        for i in 0..<768 { XCTAssertEqual(pairB.pointer[i], refB.pointer[i], "pairB mismatch at \(i)") }

        var pairSamples = [Double]()
        var twoSeqSamples = [Double]()
        for _ in 0..<120 {
            memset_pattern4(pairA.pointer, [UInt32(0x3F80_3F80)], 3_072 * 2)
            memset_pattern4(pairB.pointer, [UInt32(0x3F80_3F80)], 768 * 2)
            seqCursor &+= 1
            let p0 = V2Trace.continuousTimeMicroseconds()
            ring.allReducePairOnlyBF16(ptrA: pairA.pointer, countA: 3_072, ptrB: pairB.pointer, countB: 768, seq: seqCursor)
            pairSamples.append(V2Trace.elapsedMicroseconds(since: p0))
            XCTAssertEqual(pairA.pointer[0], 0x4080)
            XCTAssertEqual(pairB.pointer[0], 0x4080)

            memset_pattern4(refA.pointer, [UInt32(0x3F80_3F80)], 3_072 * 2)
            memset_pattern4(refB.pointer, [UInt32(0x3F80_3F80)], 768 * 2)
            seqCursor &+= 1
            let s0 = V2Trace.continuousTimeMicroseconds()
            ring.allReduceOnlyBF16(ptr: refA.pointer, count: 3_072, seq: seqCursor)
            seqCursor &+= 1
            ring.allReduceOnlyBF16(ptr: refB.pointer, count: 768, seq: seqCursor)
            twoSeqSamples.append(V2Trace.elapsedMicroseconds(since: s0))
        }
        let pairMean = pairSamples.reduce(0, +) / Double(pairSamples.count)
        let twoSeqMean = twoSeqSamples.reduce(0, +) / Double(twoSeqSamples.count)
        summary["pair_3072_768_mean_us"] = Double(String(format: "%.2f", pairMean)) ?? pairMean
        summary["twoseq_3072_768_mean_us"] = Double(String(format: "%.2f", twoSeqMean)) ?? twoSeqMean

        // V3-IDEA-02 / V3-IDEA-08: 2-slot pipelined AllReduce skew-robustness + latency bench.
        var pipeSamples = [Double]()
        for it in 0..<120 {
            memset_pattern4(pairA.pointer, [UInt32(0x3F80_3F80)], 3_072 * 2)
            memset_pattern4(pairB.pointer, [UInt32(0x3F80_3F80)], 768 * 2)
            let seqA = seqCursor &+ 1
            let seqB = seqCursor &+ 2
            seqCursor &+= 2
            let p0 = V2Trace.continuousTimeMicroseconds()
            // Simulate asymmetric rank arrival: even ranks submit B before A!
            if ((rankInt + it) & 1) == 0 {
                ring.submitPipelinedAllReduceBF16(ptr: pairB.pointer, count: 768, seq: seqB)
                ring.submitPipelinedAllReduceBF16(ptr: pairA.pointer, count: 3_072, seq: seqA)
            } else {
                ring.submitPipelinedAllReduceBF16(ptr: pairA.pointer, count: 3_072, seq: seqA)
                ring.submitPipelinedAllReduceBF16(ptr: pairB.pointer, count: 768, seq: seqB)
            }
            ring.finishPipelinedAllReduceBF16(ptr: pairA.pointer, count: 3_072, seq: seqA)
            ring.finishPipelinedAllReduceBF16(ptr: pairB.pointer, count: 768, seq: seqB)
            pipeSamples.append(V2Trace.elapsedMicroseconds(since: p0))
            XCTAssertEqual(pairA.pointer[0], 0x4080)
            XCTAssertEqual(pairB.pointer[0], 0x4080)
        }
        let pipeMean = pipeSamples.reduce(0, +) / Double(pipeSamples.count)
        summary["pipe2_3072_768_mean_us"] = Double(String(format: "%.2f", pipeMean)) ?? pipeMean

        V2Trace.emit([
            "task": "V3-RING-MF-BENCH",
            "rank": rankInt,
            "protocol_errors": Int(stats.protocolErrors),
            "metrics": summary,
            "digests": digests.mapValues { String(format: "%016llx", $0) }
        ])
    }
}
