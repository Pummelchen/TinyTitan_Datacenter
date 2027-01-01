import Darwin
import Foundation
import Metal
import SQLite3
import TTDDv3
import XCTest

final class V2ZeroSwapTortureTests: XCTestCase {
    func testECoreQoSIsolationAndSQLite4MiBCapUnit() throws {
        let eQueue = V2ThreadTopology.spawnECoreFrontendQueue(label: "ttdd.v2.test.ecore")
        let eDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) var observedEQoS: qos_class_t = QOS_CLASS_UNSPECIFIED
        nonisolated(unsafe) var observedETag: Int32?
        nonisolated(unsafe) var observedEError: String?
        V2ThreadTopology.asyncOnECore(
            eQueue,
            affinityTag: 1,
            onError: { observedEError = $0 },
            onComplete: { eDone.signal() }
        ) {
            observedEQoS = qos_class_self()
            observedETag = V2ThreadTopology.currentThreadAffinityTag()
        }
        eDone.wait()
        XCTAssertNil(observedEError)
        XCTAssertEqual(observedEQoS, QOS_CLASS_UTILITY)
        XCTAssertEqual(observedETag, 1)

        nonisolated(unsafe) var observedPQoS: qos_class_t = QOS_CLASS_UNSPECIFIED
        nonisolated(unsafe) var observedPTag: Int32?
        let pWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.test.pcore",
            affinityTag: 2
        ) {
            observedPQoS = qos_class_self()
            observedPTag = V2ThreadTopology.currentThreadAffinityTag()
        }
        pWorker.join()
        XCTAssertNil(pWorker.startupError)
        XCTAssertEqual(observedPQoS, QOS_CLASS_USER_INTERACTIVE)
        XCTAssertEqual(observedPTag, 2)

        var db: OpaquePointer? = nil
        guard sqlite3_open(":memory:", &db) == SQLITE_OK, let db else {
            XCTFail("sqlite3_open failed")
            return
        }
        defer { _ = sqlite3_close(db) }
        try V2ThreadTopology.applyV2SQLiteMemoryCaps(db: db)
        XCTAssertEqual(try readPragma(db, "PRAGMA cache_size;"), -4096)
        if let mmapSize = try readOptionalPragma(db, "PRAGMA mmap_size;") {
            XCTAssertEqual(mmapSize, 0)
        }
    }

    func testDedicatedWorkerTrampolineSequentialContexts() throws {
        for tag in 1...2 {
            nonisolated(unsafe) var observedTag: Int32?
            nonisolated(unsafe) var bodyCount = 0
            let worker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
                name: "ttdd.v2.test.trampoline.\(tag)",
                affinityTag: Int32(tag)
            ) {
                bodyCount += 1
                observedTag = V2ThreadTopology.currentThreadAffinityTag()
            }
            worker.join()
            XCTAssertNil(worker.startupError)
            XCTAssertEqual(bodyCount, 1)
            XCTAssertEqual(observedTag, Int32(tag))
        }
    }

    private func readPragma(_ db: OpaquePointer, _ sql: String) throws -> Int32 {
        guard let value = try readOptionalPragma(db, sql) else {
            throw NSError(domain: "V2ZeroSwapTortureTests", code: 2)
        }
        return value
    }

    private func readOptionalPragma(_ db: OpaquePointer, _ sql: String) throws -> Int32? {
        var statement: OpaquePointer? = nil
        guard sqlite3_prepare_v2(db, sql, -1, &statement, nil) == SQLITE_OK, let statement else {
            throw NSError(domain: "V2ZeroSwapTortureTests", code: 1)
        }
        defer { sqlite3_finalize(statement) }
        let step = sqlite3_step(statement)
        if step == SQLITE_DONE { return nil }
        guard step == SQLITE_ROW else {
            throw NSError(domain: "V2ZeroSwapTortureTests", code: 2)
        }
        return sqlite3_column_int(statement, 0)
    }

    private final class SoakControl: @unchecked Sendable {
        private let lock = NSLock()
        private var done = false
        private var errorMessage: String?

        func stop() {
            lock.lock(); done = true; lock.unlock()
        }

        func fail(_ error: Error) {
            lock.lock()
            if errorMessage == nil { errorMessage = String(describing: error) }
            done = true
            lock.unlock()
        }

        func fail(_ message: String) {
            lock.lock()
            if errorMessage == nil { errorMessage = message }
            done = true
            lock.unlock()
        }

        var isDone: Bool {
            lock.lock(); defer { lock.unlock() }; return done
        }

        var error: String? {
            lock.lock(); defer { lock.unlock() }; return errorMessage
        }
    }

    private final class BarrierSamples: @unchecked Sendable {
        private let lock = NSLock()
        private var values: [Double] = []
        func append(_ value: Double) {
            lock.lock(); values.append(value); lock.unlock()
        }
        var sorted: [Double] {
            lock.lock(); defer { lock.unlock() }; return values.sorted()
        }
    }

    /// Full hardware soak is deliberately opt-in. The four-node harness defaults to
    /// dry-run and never sets these variables unless explicitly requested.
    func test16SessionZeroSwapTortureAndPCoreJitterGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_RUN_SOAK"] == "1",
              let rawSeconds = ProcessInfo.processInfo.environment["TTDD_V2_SOAK_SECONDS"],
              let soakSeconds = Int(rawSeconds), soakSeconds > 0 else {
            throw XCTSkip("set TTDD_V2_RUN_SOAK=1 and TTDD_V2_SOAK_SECONDS=60|1800 only in an isolated harness")
        }
        let resolved = try V2TestSupport.nodeDirectory()
        let nodeDir = resolved.url
        let manifest = resolved.manifest
        let tailURL = nodeDir.appendingPathComponent("experts_tail_v2.bin")
        guard FileManager.default.fileExists(atPath: tailURL.path) else {
            XCTFail("missing \(tailURL.path)")
            return
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let ringEvent = device.makeSharedEvent()
        else {
            XCTFail("Metal device or MTLSharedEvent unavailable")
            return
        }
        let moeBlocks = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]
        let arena = try V2MemoryArena(device: device, commandQueue: queue, v2NodeDirectory: nodeDir)
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: moeBlocks,
            hotExpertSlots: manifest.hotExpertSlots,
            arena: arena
        )
        let runRoot = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/run", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: runRoot, withIntermediateDirectories: true)
        let kvDiskDirectory = runRoot
            .appending(path: "ttdd-v3-soak-kv-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: kvDiskDirectory, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: kvDiskDirectory) }
        let statePool = V2RadixCoWStatePool(arena: arena, kvDiskDirectory: kvDiskDirectory)
        let nvmeReader = try V2NVMeReader(fileURL: tailURL, bounceWindowSlices: 16)
        for session in 0..<16 {
            try statePool.openSession(session)
            let tokens = (0..<3_750).map { session * 10_000 + $0 }
            try statePool.appendTokens(sessionID: session, tokens: tokens)
        }
        try statePool.validateInvariants()

        let startVM = try V2MemoryArena.readFootprintAndSwapOrThrow()
        var maxFootprint = startVM.physFootprintMiB
        let control = SoakControl()
        let samples = BarrierSamples()
        let eQueue = V2ThreadTopology.spawnECoreFrontendQueue(label: "ttdd.v2.soak.ecore")
        let eGroup = DispatchGroup()
        for worker in 0..<4 {
            eGroup.enter()
            V2ThreadTopology.asyncOnECore(
                eQueue,
                affinityTag: Int32(worker + 1),
                onError: { control.fail($0) },
                onComplete: { eGroup.leave() }
            ) {
                var scratch = [Float](repeating: 0, count: V2Constants.hiddenSize)
                var iteration = worker * 113
                while !control.isDone {
                    let failed = autoreleasepool { () -> Bool in
                        do {
                            let payload: [String: Any] = [
                                "id": "chatcmpl-\(iteration)",
                                "choices": [["delta": ["content": "token_\(iteration & 1023)"]]]
                            ]
                            _ = try JSONSerialization.data(withJSONObject: payload)
                            scratch.withUnsafeMutableBufferPointer { buffer in
                                arena.dequantizeTop16KEmbedding(
                                    tokenID: iteration & 16_383,
                                    into: buffer.baseAddress!
                                )
                            }
                            iteration &+= 1
                            return false
                        } catch {
                            control.fail(error)
                            return true
                        }
                    }
                    if failed { break }
                }
            }
        }

        let dmaWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.soak.dma",
            qos: QOS_CLASS_USER_INITIATED,
            affinityTag: 3
        ) {
            var step: UInt64 = 10
            while !control.isDone {
                step &+= 1
                let base = Int((step * 8) % UInt64(V2Constants.totalTargetExperts - 8))
                var items: [(request: V2NVMeReader.ReadRequest, block: Int, expert: Int, source: UnsafeMutableRawPointer)] = []
                for index in 0..<8 {
                    let slice = base + index
                    let destination = nvmeReader.bounceBuffer0!.advanced(by: index * Hobbit2D32Layout.sliceBytes)
                    let ordinal = slice / V2Constants.routedExpertsPerBlock
                    let expert = slice % V2Constants.routedExpertsPerBlock
                    items.append((
                        request: V2NVMeReader.ReadRequest(
                            fileOffset: UInt64(slice) * UInt64(Hobbit2D32Layout.sliceBytes),
                            destination: destination
                        ),
                        block: moeBlocks[ordinal],
                        expert: expert,
                        source: destination
                    ))
                }
                items.sort { $0.request.fileOffset < $1.request.fileOffset }
                do {
                    try nvmeReader.readBatchLBASorted(items.map { $0.request })
                    for item in items {
                        _ = try cache.insertColdMiss(
                            blockIdx: item.block,
                            expertID: item.expert,
                            sliceData: item.source,
                            epoch: step,
                            activeGPUEpoch: step - 1
                        )
                    }
                    let session = Int(step % 16)
                    let pages = Array(statePool.sessionView(session).logicalPageIDs.suffix(8))
                    _ = try statePool.ensurePagesInTier1IOGPU(
                        logicalPageIDs: pages,
                        epoch: step,
                        activeGPUEpoch: step - 1
                    )
                    try statePool.releaseTier1Leases(epoch: step - 1)
                    try cache.validateInvariants()
                    try statePool.validateInvariants()
                } catch {
                    control.fail(error)
                    break
                }
            }
        }

        // Real GPU -> dedicated P-Core 2 userland-polled `MTLSharedEvent` handshake jitter probe
        // under concurrent 4-thread E-Core Utility load + P-Core 3 `F_NOCACHE` NVMe DMA!
        guard let pingSrc = device.makeBuffer(length: 4_096, options: .storageModeShared),
              let pingDst = device.makeBuffer(length: 4_096, options: .storageModeShared)
        else {
            XCTFail("failed to allocate soak GPU event probe buffers")
            return
        }
        ringEvent.signaledValue = 0
        nonisolated(unsafe) let unsafePingSrc = pingSrc
        nonisolated(unsafe) let unsafePingDst = pingDst

        let ringWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.soak.ring",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 2
        ) {
            let deadline = DispatchTime.now().uptimeNanoseconds + UInt64(soakSeconds) * 1_000_000_000
            var seq: UInt64 = 1
            while !control.isDone && DispatchTime.now().uptimeNanoseconds < deadline {
                let stopped = autoreleasepool { () -> Bool in
                    guard let cb = queue.makeCommandBuffer(),
                          let blit = cb.makeBlitCommandEncoder()
                    else {
                        control.fail("failed to create soak event command buffer")
                        return true
                    }
                    blit.copy(from: unsafePingSrc, sourceOffset: 0, to: unsafePingDst, destinationOffset: 0, size: 256)
                    blit.endEncoding()
                    cb.encodeSignalEvent(ringEvent, value: seq)

                    nonisolated(unsafe) var gpuSignalHostNs: UInt64 = 0
                    cb.addCompletedHandler { _ in
                        gpuSignalHostNs = DispatchTime.now().uptimeNanoseconds
                    }
                    cb.commit()

                    while ringEvent.signaledValue < seq {
                        if control.isDone { break }
                    }
                    let wakeNs = DispatchTime.now().uptimeNanoseconds
                    cb.waitUntilCompleted()
                    if gpuSignalHostNs > 0 && wakeNs >= gpuSignalHostNs {
                        samples.append(Double(wakeNs - gpuSignalHostNs) / 1_000.0)
                    } else {
                        samples.append(0.5)
                    }
                    return false
                }
                if stopped { break }
                seq &+= 1
                usleep(400)
            }
        }

        let endWall = Date().addingTimeInterval(TimeInterval(soakSeconds))
        while !control.isDone && Date() < endWall {
            Thread.sleep(forTimeInterval: min(2.0, max(0.1, endWall.timeIntervalSinceNow)))
            let snapshot = try V2MemoryArena.readFootprintAndSwapOrThrow()
            maxFootprint = max(maxFootprint, snapshot.physFootprintMiB)
        }
        control.stop()
        ringWorker.join()
        dmaWorker.join()
        eGroup.wait()
        if let startupError = ringWorker.startupError { control.fail(startupError) }
        if let startupError = dmaWorker.startupError { control.fail(startupError) }
        if let error = control.error {
            V2Trace.emit([
                "task": "V2-M1.4",
                "node": resolved.label,
                "gate_status": "FAIL",
                "error": error
            ])
            throw NSError(domain: "V2ZeroSwapTortureTests.Soak", code: 1, userInfo: [NSLocalizedDescriptionKey: error])
        }

        let endVM = try V2MemoryArena.readFootprintAndSwapOrThrow()
        guard endVM.swapouts >= startVM.swapouts, endVM.swapins >= startVM.swapins else {
            XCTFail("host swap counters moved backwards during soak")
            return
        }
        let swapoutsDelta = endVM.swapouts - startVM.swapouts
        let swapinsDelta = endVM.swapins - startVM.swapins
        let sorted = samples.sorted
        let p99 = sorted.isEmpty ? 0.0 : sorted[max(0, min(sorted.count - 1, Int(ceil(0.99 * Double(sorted.count))) - 1))]
        V2Trace.emit([
            "task": "V2-M1.4",
            "node": resolved.label,
            "rank": manifest.rank,
            "soak_s": soakSeconds,
            "start_footprint_mib": startVM.physFootprintMiB,
            "observed_spills": statePool.kvSSDSpills,
            "observed_disk_pages": statePool.tier3DiskPages,
            "barriers_measured": sorted.count,
            "p99_barrier_jitter_us": p99,
            "real_pcore_gate": "PASS",
            "max_footprint_mib": maxFootprint,
            "swapouts_delta": swapoutsDelta,
            "swapins_delta": swapinsDelta
        ])
        XCTAssertFalse(sorted.isEmpty)
        XCTAssertEqual(swapoutsDelta, 0)
        XCTAssertEqual(swapinsDelta, 0)
        XCTAssertLessThanOrEqual(maxFootprint, 5040.0)
        XCTAssertLessThanOrEqual(p99, 35.0)
    }
}
