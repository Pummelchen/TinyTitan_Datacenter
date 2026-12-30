import Foundation
import XCTest
import TTDDv3
import Mistral5Nano
import Package

final class V3PerformanceProbeTests: XCTestCase {
    private func promptTokens(rank: Int) throws -> [Int] {
        let src = FileManager.default.homeDirectoryForCurrentUser.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        return try V2TestSupport.canonicalBenchmarkPromptTokens(sourcePackagesRoot: src, rank: rank)
    }

    func testV3K0SingleAndFourSessionProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PROBE"] == "1" else {
            throw XCTSkip("set TTDD_V3_PROBE=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let v2Root = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let srcRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-fast")
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: v2Root,
            rank: rank,
            sourcePackagesDirectory: srcRoot,
            loaderOptions: V2ArtifactLoader.Options(
                verifyDigests: ProcessInfo.processInfo.environment["TTDD_V2_SKIP_SHA256"] != "1",
                enforceProductionFileSizes: true,
                preloadTier2WarmExperts: true
            )
        )
        let prompt = try promptTokens(rank: rank)
        func measure(sessions: Int, warmup: Int, steps: Int, fresh: Bool) throws -> (tok: Double, ms: Double) {
            for s in 0..<sessions { try runner.openSession(s) }
            defer { for s in 0..<sessions { try? runner.closeSession(s) } }
            var cur = [Int](repeating: 1, count: sessions)
            cur[0] = try runner.prefillSession(sessionID: 0, promptTokens: prompt, captureAlignedPrefixCheckpoint: false)
            if sessions > 1 {
                try runner.statePool.forkSessionBatch(from: 0, to: Array(1..<sessions))
                for s in 1..<sessions { cur[s] = cur[0] }
            }
            for _ in 0..<warmup {
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            for _ in 0..<steps {
                cur = try runner.stepDecodeK0(activeSessions: (0..<sessions).map { ($0, cur[$0]) })
            }
            let el = max(1.0, V2Trace.elapsedMicroseconds(since: t0))
            return (Double(sessions * steps) / (el / 1_000_000.0), el / 1_000.0 / Double(steps))
        }
        let env = ProcessInfo.processInfo.environment
        let warm = Int(env["TTDD_V3_PROBE_WARMUP"] ?? "") ?? 8
        let s1Steps = Int(env["TTDD_V3_PROBE_S1_STEPS"] ?? "") ?? 32
        let s4Steps = Int(env["TTDD_V3_PROBE_S4_STEPS"] ?? "") ?? 16
        let s1 = try measure(sessions: 1, warmup: warm, steps: s1Steps, fresh: true)
        let s4 = try measure(sessions: 4, warmup: warm, steps: s4Steps, fresh: false)
        V2Trace.emit([
            "task": "V3-PROBE",
            "rank": rank,
            "s1_tok_s": Double(String(format: "%.2f", s1.tok)) ?? s1.tok,
            "s1_step_ms": Double(String(format: "%.2f", s1.ms)) ?? s1.ms,
            "s4_tok_s": Double(String(format: "%.2f", s4.tok)) ?? s4.tok,
            "s4_step_ms": Double(String(format: "%.2f", s4.ms)) ?? s4.ms
        ])
    }
}

extension V3PerformanceProbeTests {
    func testV3EventLatencyProbe() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_EVENT_BENCH"] == "1" else {
            throw XCTSkip("set TTDD_V3_EVENT_BENCH=1 across all four ranks")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let runner = try V2DistributedModelRunner(
            v2RootDirectory: home.appending(path: "Downloads/TTDD/models/mistral5nano-v2"),
            rank: rank,
            loaderOptions: V2ArtifactLoader.Options(verifyDigests: false, enforceProductionFileSizes: true, preloadTier2WarmExperts: false)
        )
        let device = runner.device
        func bench(_ event: MTLSharedEvent, _ label: String, viaEngine: Bool = false) throws {
            let n = 28
            event.signaledValue = 0
            let ringEngine = runner.ringEngine
            let worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v3.eventbench",
                qos: QOS_CLASS_USER_INTERACTIVE,
                affinityTag: 1
            ) {
                var exp: UInt64 = 1
                for _ in 0..<n {
                    if viaEngine {
                        ringEngine.pollAndResolveEvent(event: event, waitVal: exp, resolve: {})
                    } else {
                        while event.signaledValue < exp {}
                        event.signaledValue = exp &+ 1
                    }
                    exp &+= 2
                }
            }
            guard let cb = runner.queueA.makeCommandBuffer(),
                  let blit = cb.makeBlitCommandEncoder()
            else { throw XCTSkip("cb unavailable") }
            blit.fill(buffer: runner.artifacts.arena.scratchRingBuffer, range: 0..<64, value: 0)
            blit.endEncoding()
            var sig: UInt64 = 1
            for _ in 0..<n {
                cb.encodeSignalEvent(event, value: sig)
                cb.encodeWaitForEvent(event, value: sig &+ 1)
                sig &+= 2
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker.join()
            V2Trace.emit([
                "task": "V3-EVENT-BENCH",
                "rank": rank,
                "label": label,
                "events": n,
                "total_us": t1 - t0,
                "per_event_us": (t1 - t0) / Double(n)
            ])
        }
        if let fresh = device.makeSharedEvent() {
            try bench(fresh, "fresh")
        }
        try bench(runner.slotEventA, "runnerSlot")
        try bench(runner.ringEventA, "runnerRing")
        try bench(runner.slotEventA, "runnerSlotEngine", viaEngine: true)
        try bench(runner.ringEventA, "runnerRingEngine", viaEngine: true)

        func benchRing(_ ptr: UnsafeMutablePointer<UInt16>, count: Int, label: String) throws {
            let iterations = 72
            let ev = device.makeSharedEvent()!
            ev.signaledValue = 0
            var seq: UInt32 = 900_000
            // parity warmup
            ptr[0] = 0x3F80
            ptr[count - 1] = 0x3F80
            ev.signaledValue = 1
            seq &+= 1
            runner.ringEngine.pollAndAllReduceBF16(event: ev, waitVal: 1, ptr: ptr, count: count, seq: seq)
            let parityOK = ptr[0] == 0x4080 && ptr[count - 1] == 0x4080
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<iterations {
                let w = UInt64(i + 2)
                ev.signaledValue = w
                seq &+= 1
                runner.ringEngine.pollAndAllReduceBF16(event: ev, waitVal: w, ptr: ptr, count: count, seq: seq)
            }
            let t1 = V2Trace.continuousTimeMicroseconds()
            V2Trace.emit([
                "task": "V3-RING-BUF-BENCH",
                "rank": rank,
                "label": label,
                "count": count,
                "iterations": iterations,
                "total_us": t1 - t0,
                "per_barrier_us": (t1 - t0) / Double(iterations),
                "parity": parityOK ? 1 : 0
            ])
        }
        let scratchCount = 3_840
        let scratchPtr = runner.artifacts.arena.scratchRingBuffer.contents()
            .advanced(by: 64 * 1024)
            .assumingMemoryBound(to: UInt16.self)
        try benchRing(scratchPtr, count: scratchCount, label: "scratchMTLBuffer")
        let heap = UnsafeMutablePointer<UInt16>.allocate(capacity: scratchCount)
        defer { heap.deallocate() }
        heap.initialize(repeating: 0x3F80, count: scratchCount)
        try benchRing(heap, count: scratchCount, label: "malloc")

        func benchLoadedEvents(withEvents: Bool, label: String) throws {
            let n = 28
            let event = device.makeSharedEvent()!
            event.signaledValue = 0
            var worker: V2ThreadTopology.DedicatedWorkerHandle?
            if withEvents {
                worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                    name: "ttdd.v3.loadedevents",
                    qos: QOS_CLASS_USER_INTERACTIVE,
                    affinityTag: 1
                ) {
                    var exp: UInt64 = 1
                    for _ in 0..<n {
                        while event.signaledValue < exp {}
                        event.signaledValue = exp &+ 1
                        exp &+= 2
                    }
                }
            }
            guard let cb = runner.queueA.makeCommandBuffer() else { throw XCTSkip("cb") }
            let fillLen = 64 * 1024 * 1024
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<n {
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.fill(buffer: runner.artifacts.arena.scratchRingBuffer, range: 0..<fillLen, value: UInt8(i & 1))
                    blit.endEncoding()
                }
                if withEvents {
                    let sig = UInt64(i * 2 + 1)
                    cb.encodeSignalEvent(event, value: sig)
                    cb.encodeWaitForEvent(event, value: sig &+ 1)
                }
            }
            cb.commit()
            cb.waitUntilCompleted()
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker?.join()
            V2Trace.emit([
                "task": "V3-LOADED-EVENT-BENCH",
                "rank": rank,
                "label": label,
                "events": withEvents ? n : 0,
                "total_us": t1 - t0
            ])
        }
        try benchLoadedEvents(withEvents: false, label: "fills_only")
        try benchLoadedEvents(withEvents: true, label: "fills_events")

        func benchFlagWake(mode: String) throws {
            let n = 28
            let scratch = runner.artifacts.arena.scratchRingBuffer
            let fillLen = 64 * 1024 * 1024
            let flagBuf = device.makeBuffer(length: 64, options: .storageModeShared)!
            let flagPtr = flagBuf.contents().assumingMemoryBound(to: UInt8.self)
            memset(flagPtr, 0, 64)
            let ev = device.makeSharedEvent()!
            ev.signaledValue = 0
            var worker: V2ThreadTopology.DedicatedWorkerHandle?
            if mode == "event" || mode == "event_between" {
                worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                    name: "ttdd.v3.flagwake.event",
                    qos: QOS_CLASS_USER_INTERACTIVE,
                    affinityTag: 1
                ) {
                    var exp: UInt64 = 1
                    for _ in 0..<n {
                        while ev.signaledValue < exp {}
                        ev.signaledValue = exp &+ 1
                        exp &+= 2
                    }
                }
            }
            let t0 = V2Trace.continuousTimeMicroseconds()
            for i in 0..<n {
                guard let cb = runner.queueA.makeCommandBuffer() else { throw XCTSkip("cb") }
                if let blit = cb.makeBlitCommandEncoder() {
                    blit.fill(buffer: scratch, range: 0..<fillLen, value: UInt8(i & 1))
                    if mode == "flag" || mode == "flag_wait_event" {
                        blit.fill(buffer: flagBuf, range: 0..<1, value: UInt8(i + 1))
                    }
                    blit.endEncoding()
                }
                if mode == "event" || mode == "event_between" {
                    let sig = UInt64(i * 2 + 1)
                    cb.encodeSignalEvent(ev, value: sig)
                    cb.encodeWaitForEvent(ev, value: sig &+ 1)
                } else if mode == "flag_wait_event" {
                    let sig = UInt64(i * 2 + 2)
                    ev.signaledValue = sig &- 1
                    cb.encodeWaitForEvent(ev, value: sig)
                }
                cb.commit()
                if mode == "flag" {
                    let want = UInt8(i + 1)
                    while flagPtr[0] != want {}
                } else if mode == "flag_wait_event" {
                    let want = UInt8(i + 1)
                    while flagPtr[0] != want {}
                    ev.signaledValue = UInt64(i * 2 + 2)
                    cb.waitUntilCompleted()
                } else if mode == "none" {
                    cb.waitUntilCompleted()
                } else {
                    // event worker acks; wait completion to progress to next iteration
                    cb.waitUntilCompleted()
                }
            }
            let t1 = V2Trace.continuousTimeMicroseconds()
            worker?.join()
            V2Trace.emit([
                "task": "V3-FLAG-WAKE",
                "rank": rank,
                "mode": mode,
                "total_us": t1 - t0
            ])
        }
        try benchFlagWake(mode: "none")
        try benchFlagWake(mode: "flag")
        try benchFlagWake(mode: "flag_wait_event")
        try benchFlagWake(mode: "event")
        try benchFlagWake(mode: "event_between")

    }
}
