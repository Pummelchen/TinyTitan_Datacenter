import Darwin
import Foundation
import Metal
import SQLite3
import TTDDv2
import XCTest

final class V2ZeroSwapTortureTests: XCTestCase {
    func testECoreQoSIsolationAndSQLite4MiBCapUnit() throws {
        // Verify Blizzard E-core queue enforces QOS_CLASS_UTILITY and P-core worker enforces QOS_CLASS_USER_INTERACTIVE
        let eQueue = V2ThreadTopology.spawnECoreFrontendQueue(label: "ttdd.v2.test.ecore")
        let eDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var observedEQoS: qos_class_t = QOS_CLASS_UNSPECIFIED
        V2ThreadTopology.asyncOnECore(eQueue) {
            observedEQoS = qos_class_self()
            eDone.signal()
        }
        eDone.wait()
        XCTAssertEqual(observedEQoS, QOS_CLASS_UTILITY)

        nonisolated(unsafe) var observedPQoS: qos_class_t = QOS_CLASS_UNSPECIFIED
        let pWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.pcore") {
            observedPQoS = qos_class_self()
        }
        pWorker.join()
        XCTAssertEqual(observedPQoS, QOS_CLASS_USER_INTERACTIVE)

        // Verify SQLite 4 MiB cache_size = -4096 and mmap_size = 0 pragmas apply cleanly
        var db: OpaquePointer? = nil
        XCTAssertEqual(sqlite3_open(":memory:", &db), SQLITE_OK)
        defer { if let db { sqlite3_close(db) } }
        try V2ThreadTopology.applyV2SQLiteMemoryCaps(db: db!)
    }

    /// Full 16-session zero-swap torture gate (`V2-M1.4`: `TTDD_V2_SOAK_SECONDS=60` quick / `1800` 30-min full soak).
    func test16SessionZeroSwapTortureAndPCoreJitterGate() throws {
        guard let rawSecs = ProcessInfo.processInfo.environment["TTDD_V2_SOAK_SECONDS"],
              let soakSeconds = Int(rawSecs),
              soakSeconds > 0
        else {
            throw XCTSkip("set TTDD_V2_SOAK_SECONDS=60 (quick) or 1800 (full 30-min soak) with v1 paused to run V2-M1.4")
        }

        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            XCTFail("Metal device unavailable")
            return
        }

        let v2Root = URL(fileURLWithPath: NSHomeDirectory() + "/Downloads/TTDD/models/mistral5nano-v2")
        var nodeDir: URL? = nil
        var nodeLabel = "unknown"
        for r in 0..<4 {
            let cand = v2Root.appendingPathComponent("node\(r + 1)", isDirectory: true)
            if FileManager.default.fileExists(atPath: cand.appendingPathComponent("manifest_v2.json").path) {
                nodeDir = cand
                nodeLabel = "node\(r + 1)"
                break
            }
        }
        guard let nodeDir else {
            throw XCTSkip("manifest_v2.json not found under ~/Downloads/TTDD/models/mistral5nano-v2")
        }

        let manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: nodeDir.appendingPathComponent("manifest_v2.json"))
        )
        let moeBlocks = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]

        let arena = try V2MemoryArena(device: device, commandQueue: queue, v2NodeDirectory: nodeDir)
        let s3Cache = V2S3FIFOExpertCache(moeBlockIndices: moeBlocks, hotExpertSlots: manifest.hotExpertSlots, arena: arena)
        let statePool = V2RadixCoWStatePool(arena: arena)
        let nvmeReader = try V2NVMeReader(fileURL: nodeDir.appendingPathComponent("experts_tail_v2.bin"), bounceWindowSlices: 16)

        // Allocate 60,000 physical KV tokens across 16 sessions (forcing T1 + T2 q4 compaction)
        for s in 0..<16 {
            try statePool.openSession(s)
            let toks = (0..<3_750).map { s * 10_000 + $0 }
            try statePool.appendTokens(sessionID: s, tokens: toks)
        }

        // Measure baseline AFTER startup allocation settles
        let startVM = V2MemoryArena.readFootprintAndSwap()
        var maxFootprint = startVM.physFootprintMiB

        final class SoakControl: @unchecked Sendable {
            private let lock = NSLock()
            private var done = false
            func stop() { lock.lock(); done = true; lock.unlock() }
            var isDone: Bool { lock.lock(); defer { lock.unlock() }; return done }
        }
        let ctrl = SoakControl()

        // 1. Blizzard E-core frontend churn (JSON encoding/decoding + Top-16K dequantization on 4 concurrent utility workers)
        let eQueue = V2ThreadTopology.spawnECoreFrontendQueue(label: "ttdd.v2.soak.ecore")
        let eGroup = DispatchGroup()
        for worker in 0..<4 {
            eGroup.enter()
            V2ThreadTopology.asyncOnECore(eQueue) {
                var scratch = [Float](repeating: 0, count: V2Constants.hiddenSize)
                var iter = worker * 113
                while !ctrl.isDone {
                    let payload: [String: Any] = [
                        "id": "chatcmpl-\(iter)",
                        "choices": [["delta": ["content": "token_\(iter & 1023)"]]]
                    ]
                    _ = try? JSONSerialization.data(withJSONObject: payload)
                    scratch.withUnsafeMutableBufferPointer { buf in
                        arena.dequantizeTop16KEmbedding(tokenID: iter & 16_383, into: buf.baseAddress!)
                    }
                    iter &+= 1
                }
                eGroup.leave()
            }
        }

        // 2. Background NVMe F_NOCACHE + S3-FIFO + KV T1/T2 promotion churn
        let churnWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.soak.dma",
            qos: QOS_CLASS_USER_INITIATED
        ) {
            var step: UInt64 = 10
            var rng: UInt64 = 0x50A4_BEEF_1234
            while !ctrl.isDone {
                step &+= 1
                var reqs: [V2NVMeReader.ReadRequest] = []
                var targets: [(blk: Int, eid: Int)] = []
                reqs.reserveCapacity(8)
                targets.reserveCapacity(8)
                for k in 0..<8 {
                    rng = rng &* 6364136223846793005 &+ 1442695040888963407
                    let ord = Int((rng >> 40) % 28)
                    let eid = Int((rng >> 20) % 512)
                    let sliceIdx = ord * 512 + eid
                    let dst = ((k & 1) == 0 ? nvmeReader.bounceBuffer0 : nvmeReader.bounceBuffer1)
                        .advanced(by: (k / 2) * Hobbit2D32Layout.sliceBytes)
                    reqs.append(
                        V2NVMeReader.ReadRequest(
                            fileOffset: UInt64(sliceIdx) * UInt64(Hobbit2D32Layout.sliceBytes),
                            destination: dst
                        )
                    )
                    targets.append((moeBlocks[ord], eid))
                }
                try? nvmeReader.readBatchLBASorted(reqs)
                for (k, t) in targets.enumerated() {
                    let src = ((k & 1) == 0 ? nvmeReader.bounceBuffer0 : nvmeReader.bounceBuffer1)
                        .advanced(by: (k / 2) * Hobbit2D32Layout.sliceBytes)
                    _ = try? s3Cache.insertColdMiss(
                        blockIdx: t.blk,
                        expertID: t.eid,
                        sliceData: UnsafeRawPointer(src),
                        epoch: step,
                        activeGPUEpoch: step - 1
                    )
                }
                let s = Int(step % 16)
                let pages = Array(statePool.sessionView(s).logicalPageIDs.suffix(8))
                _ = try? statePool.ensurePagesInTier1IOGPU(logicalPageIDs: pages)
            }
        }

        // 3. Dedicated Avalanche P-core simulated barrier jitter monitor (`p99 <= 35 us` gate!)
        nonisolated(unsafe) var barrierJittersUs: [Double] = []
        let pCoreMonitor = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.soak.ring",
            qos: QOS_CLASS_USER_INTERACTIVE
        ) {
            var localJitters: [Double] = []
            localJitters.reserveCapacity(soakSeconds * 2_000)
            let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(soakSeconds) * 1_000_000_000
            while DispatchTime.now().uptimeNanoseconds < deadline {
                // Measure tight 20 us userland spin-barrier wakeup jitter on P-Core while E-cores + NVMe DMA churn
                let t0 = DispatchTime.now().uptimeNanoseconds
                let target = t0 + 20_000 // 20 us simulated ring all-reduce window
                while DispatchTime.now().uptimeNanoseconds < target {
                    // tight userland poll
                }
                let actual = DispatchTime.now().uptimeNanoseconds
                let overshootUs = Double(actual - target) / 1_000.0
                localJitters.append(overshootUs)
                usleep(400) // ~2,200 barriers/sec (~30 tok/s * 72 barriers)
            }
            barrierJittersUs = localJitters
        }

        // Sample footprint every 2 seconds while pCoreMonitor runs
        let endWall = Date().addingTimeInterval(TimeInterval(soakSeconds))
        while Date() < endWall {
            Thread.sleep(forTimeInterval: min(2.0, max(0.1, endWall.timeIntervalSinceNow)))
            let snap = V2MemoryArena.readFootprintAndSwap()
            if snap.physFootprintMiB > maxFootprint {
                maxFootprint = snap.physFootprintMiB
            }
        }

        pCoreMonitor.join()
        ctrl.stop()
        churnWorker.join()
        eGroup.wait()

        let endVM = V2MemoryArena.readFootprintAndSwap()
        let swapoutsDelta = endVM.swapouts >= startVM.swapouts ? (endVM.swapouts - startVM.swapouts) : 0
        let swapinsDelta = endVM.swapins >= startVM.swapins ? (endVM.swapins - startVM.swapins) : 0

        let sortedJitters = barrierJittersUs.sorted()
        let p99JitterUs = sortedJitters.isEmpty
            ? 0.0
            : sortedJitters[min(sortedJitters.count - 1, Int(Double(sortedJitters.count - 1) * 0.99))]

        V2Trace.emit([
            "task": "V2-M1.4",
            "node": nodeLabel,
            "soak_s": soakSeconds,
            "barriers_measured": sortedJitters.count,
            "p99_jitter_us": Double(String(format: "%.2f", p99JitterUs)) ?? p99JitterUs,
            "max_footprint_mib": Double(String(format: "%.2f", maxFootprint)) ?? maxFootprint,
            "swapouts_delta": swapoutsDelta,
            "swapins_delta": swapinsDelta
        ])

        XCTAssertEqual(swapoutsDelta, 0)
        XCTAssertEqual(swapinsDelta, 0)
        XCTAssertLessThanOrEqual(maxFootprint, 5040.0)
        XCTAssertLessThanOrEqual(p99JitterUs, 35.0)
    }
}
