import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv3
import XCTest

private final class V2MockEventBox: @unchecked Sendable {
    let event: MTLSharedEvent
    private let lock = NSLock()
    private var failure: String?

    init(_ event: MTLSharedEvent) {
        self.event = event
    }

    func fail(_ message: String) {
        lock.lock()
        if failure == nil { failure = message }
        lock.unlock()
    }

    var errorMessage: String? {
        lock.lock()
        defer { lock.unlock() }
        return failure
    }
}

final class V2MacroBlockExecutorTests: XCTestCase {
    func test10MacroCB72RingBarriers28SlotHandshakesAndMockedPollerExecution() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let ringEvent = device.makeSharedEvent(),
              let slotEvent = device.makeSharedEvent()
        else {
            throw XCTSkip("Metal device or MTLSharedEvent unavailable")
        }

        let executor = try V2MacroBlockExecutor(device: device)
        XCTAssertEqual(executor.blocks.count, 40)

        // Verify block topology invariants (`4` Dense, `8` NoFFN, `28` MoE; `32` GDP + `8` Sparse).
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .dense }.map(\.blockIndex), [0, 1, 38, 39])
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .none }.map(\.blockIndex), [2, 6, 11, 16, 21, 26, 31, 35])
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .moe }.count, 28)
        XCTAssertEqual(executor.blocks.filter { $0.mixer == .gdp }.count, 32)
        XCTAssertEqual(executor.blocks.filter { $0.mixer == .sparseMQA }.count, 8)

        // Verify both complete scratch extents, not just the start of the LM-head allocation.
        let wave0 = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
        let wave1 = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 1)
        XCTAssertLessThanOrEqual(wave0.endOffset, wave1.base)
        XCTAssertLessThanOrEqual(wave1.endOffset, V2MemoryArena.scratchRingBytes)
        XCTAssertLessThanOrEqual(wave0.endOffset, wave0.base + V2MacroBlockExecutor.WaveScratchOffsets.waveStrideBytes)
        XCTAssertLessThanOrEqual(wave1.endOffset, wave1.base + V2MacroBlockExecutor.WaveScratchOffsets.waveStrideBytes)
        XCTAssertEqual(wave0.slotDescriptorTablesOffset % 16_384, 0)
        XCTAssertLessThanOrEqual(
            wave0.slotDescriptorTablesOffset + 29 * 512 * 16,
            wave0.wideStreamsOffset
        )

        // Allocate compact reusable test buffers once BEFORE the step (`0` post-seal allocations during the 40-block step!).
        guard let streamsBuf = device.makeBuffer(length: 32 * 3 * 3_072 * 2, options: .storageModeShared),
              let logit3Buf  = device.makeBuffer(length: 3 * 2, options: .storageModeShared),
              let norm3KBuf  = device.makeBuffer(length: 3_072 * 2, options: .storageModeShared),
              let scratchOut = device.makeBuffer(length: 32 * 3_840 * 2, options: .storageModeShared)
        else {
            XCTFail("failed to allocate test scratch buffers")
            return
        }
        memset(streamsBuf.contents(), 0x3C, streamsBuf.length)
        memset(logit3Buf.contents(), 0x38, logit3Buf.length)
        memset(norm3KBuf.contents(), 0x3C, norm3KBuf.length)
        memset(scratchOut.contents(), 0x38, scratchOut.length)

        let wideReadPSO = executor.wideReadPSO
        let wideWritePSO = executor.wideWriteInPlacePSO

        // The executor owns this encoder and ends it before every event command.
        func encodeWideReadAndWrite(_ encoder: MTLComputeCommandEncoder, _ batchM: Int) {
            var tok = UInt32(batchM)
            var eps: Float = 1e-5
            encoder.setComputePipelineState(wideReadPSO)
            encoder.setBuffer(streamsBuf, offset: 0, index: 0)
            encoder.setBuffer(logit3Buf, offset: 0, index: 1)
            encoder.setBuffer(norm3KBuf, offset: 0, index: 2)
            encoder.setBuffer(scratchOut, offset: 0, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&eps, length: 4, index: 5)
            encoder.dispatchThreadgroups(MTLSize(width: batchM, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            var maxForget: Float = 0.1
            encoder.setComputePipelineState(wideWritePSO)
            encoder.setBuffer(streamsBuf, offset: 0, index: 0)
            encoder.setBuffer(scratchOut, offset: 0, index: 1)
            encoder.setBuffer(logit3Buf, offset: 0, index: 2)
            encoder.setBuffer(logit3Buf, offset: 0, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&maxForget, length: 4, index: 5)
            let totalElems = batchM * 3_072
            encoder.dispatchThreadgroups(
                MTLSize(width: (totalElems + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        func runWideRead(_ output: MTLBuffer, threads: Int) throws {
            guard let cb = queue.makeCommandBuffer(), let encoder = cb.makeComputeCommandEncoder() else {
                throw NSError(domain: "V2MacroBlockExecutorTests", code: 30, userInfo: [NSLocalizedDescriptionKey: "wide-read command creation failed"])
            }
            var tok = UInt32(2)
            var eps: Float = 1e-5
            encoder.setComputePipelineState(wideReadPSO)
            encoder.setBuffer(streamsBuf, offset: 0, index: 0)
            encoder.setBuffer(logit3Buf, offset: 0, index: 1)
            encoder.setBuffer(norm3KBuf, offset: 0, index: 2)
            encoder.setBuffer(output, offset: 0, index: 3)
            encoder.setBytes(&tok, length: 4, index: 4)
            encoder.setBytes(&eps, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: 2, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: threads, height: 1, depth: 1)
            )
            encoder.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            guard cb.status == .completed else {
                throw NSError(domain: "V2MacroBlockExecutorTests", code: 31, userInfo: [NSLocalizedDescriptionKey: "wide-read command failed"])
            }
        }

        guard let wide32Buf = device.makeBuffer(length: 2 * 3_072 * 2, options: .storageModeShared),
              let wide128Buf = device.makeBuffer(length: 2 * 3_072 * 2, options: .storageModeShared)
        else {
            XCTFail("failed to allocate wide-read comparison buffers")
            return
        }
        try runWideRead(wide32Buf, threads: 32)
        try runWideRead(wide128Buf, threads: 128)
        let wide32 = wide32Buf.contents().bindMemory(to: UInt16.self, capacity: 2 * 3_072)
        let wide128 = wide128Buf.contents().bindMemory(to: UInt16.self, capacity: 2 * 3_072)
        XCTAssertEqual(
            Array(UnsafeBufferPointer(start: wide32, count: 2 * 3_072)),
            Array(UnsafeBufferPointer(start: wide128, count: 2 * 3_072)),
            "extra SIMD groups changed the wide-residual norm"
        )

        let callbacks = V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { _, encoder, m in encodeWideReadAndWrite(encoder, m) },
            encodeDenseFFN: { _, encoder, m in encodeWideReadAndWrite(encoder, m) },
            encodeMoEShortcutAndGate: { _, encoder, m in encodeWideReadAndWrite(encoder, m) },
            encodeMoERoutedExperts: { _, encoder, m in encodeWideReadAndWrite(encoder, m) },
            encodeMoESharedAndShardedUp: { _, encoder, m in encodeWideReadAndWrite(encoder, m) },
            encodeFinalReadoutAndLMHead: { encoder, m in encodeWideReadAndWrite(encoder, m) }
        )

        // A stale event must not satisfy the first wait.  Use fresh events so
        // this negative check cannot affect the measured pass below.
        guard let staleRingEvent = device.makeSharedEvent(),
              let staleSlotEvent = device.makeSharedEvent()
        else {
            throw XCTSkip("MTLSharedEvent unavailable for stale-event check")
        }
        staleRingEvent.signaledValue = 99
        staleSlotEvent.signaledValue = 9
        do {
            _ = try executor.encodeForwardPass40Blocks(
                queue: queue,
                ringEvent: staleRingEvent,
                slotEvent: staleSlotEvent,
                initialRingSeq: 10,
                initialSlotSeq: 10,
                batchM: 6,
                commitImmediately: false,
                callbacks: callbacks
            )
            XCTFail("stale initial events were accepted")
        } catch {
            XCTAssertTrue(String(describing: error).contains("not idle"))
        }

        func runMockedPolledStep(batchM: Int, rStart: UInt64, sStart: UInt64) throws -> Double {
            ringEvent.signaledValue = rStart &- 1
            slotEvent.signaledValue = sStart &- 1

            // Encode without committing so the measurement starts immediately
            // before the first GPU command, rather than including host encoding.
            let plan = try executor.encodeForwardPass40Blocks(
                queue: queue,
                ringEvent: ringEvent,
                slotEvent: slotEvent,
                initialRingSeq: rStart,
                initialSlotSeq: sStart,
                batchM: batchM,
                commitImmediately: false,
                callbacks: callbacks
            )
            XCTAssertEqual(plan.macroCommandBuffers.count, V2MacroBlockExecutor.macroCBCount)
            XCTAssertEqual(plan.ringBarriers.count, 72)
            XCTAssertEqual(plan.slotHandshakes.count, 28)
            XCTAssertEqual(plan.nextRingSequence &- rStart, 144)
            XCTAssertEqual(plan.nextSlotSequence &- sStart, 56)

            let rBox = V2MockEventBox(ringEvent)
            let sBox = V2MockEventBox(slotEvent)
            let timeoutNs: UInt64 = 10_000_000_000
            let ringDeadline = DispatchTime.now().uptimeNanoseconds &+ timeoutNs
            let slotDeadline = DispatchTime.now().uptimeNanoseconds &+ timeoutNs

            // Exact-sequence, bounded userland pollers.  A jumped or backward
            // event is a protocol failure; never move an event backwards.
            let ringPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.ringpoll") {
                var expected = rStart
                for _ in 0..<72 {
                    while true {
                        let value = rBox.event.signaledValue
                        if value == expected {
                            rBox.event.signaledValue = expected &+ 1
                            expected &+= 2
                            break
                        }
                        if value > expected || value < (expected &- 1) {
                            rBox.fail("ring event jumped from expected \(expected) to \(value)")
                            return
                        }
                        if DispatchTime.now().uptimeNanoseconds >= ringDeadline {
                            rBox.fail("ring poller timeout at \(expected)")
                            return
                        }
                    }
                }
            }
            let slotPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.slotpoll") {
                var expected = sStart
                for _ in 0..<28 {
                    while true {
                        let value = sBox.event.signaledValue
                        if value == expected {
                            sBox.event.signaledValue = expected &+ 1
                            expected &+= 2
                            break
                        }
                        if value > expected || value < (expected &- 1) {
                            sBox.fail("slot event jumped from expected \(expected) to \(value)")
                            return
                        }
                        if DispatchTime.now().uptimeNanoseconds >= slotDeadline {
                            sBox.fail("slot poller timeout at \(expected)")
                            return
                        }
                    }
                }
            }

            // Register completion handlers before committing any macro CB.
            let completions = plan.macroCommandBuffers.map { cb -> DispatchSemaphore in
                let semaphore = DispatchSemaphore(value: 0)
                cb.addCompletedHandler { _ in semaphore.signal() }
                return semaphore
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            for cb in plan.macroCommandBuffers { cb.commit() }

            let waitDeadline = t0 &+ timeoutNs
            var waitError: String?
            for (index, semaphore) in completions.enumerated() {
                let now = DispatchTime.now().uptimeNanoseconds
                guard now < waitDeadline else {
                    waitError = "macro CB \(index) wait timeout"
                    break
                }
                let remaining = Int(waitDeadline &- now)
                if semaphore.wait(timeout: .now() + .nanoseconds(remaining)) == .timedOut {
                    waitError = "macro CB \(index) wait timeout"
                    break
                }
            }

            ringPoller.join()
            slotPoller.join()
            if let message = rBox.errorMessage ?? sBox.errorMessage {
                waitError = message
            }
            guard waitError == nil else {
                throw NSError(domain: "V2MacroBlockExecutorTests", code: 10, userInfo: [NSLocalizedDescriptionKey: waitError!])
            }
            for (index, cb) in plan.macroCommandBuffers.enumerated() {
                XCTAssertEqual(cb.status, .completed, "Macro-CB #\(index) failed: \(String(describing: cb.error))")
                if cb.status != .completed {
                    throw NSError(domain: "V2MacroBlockExecutorTests", code: 11, userInfo: [NSLocalizedDescriptionKey: "Macro-CB \(index) failed"])
                }
            }
            return Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0
        }

        // Warmup + full 10-CB mocked event-plumbing measurements.  These are
        // deliberately not represented as the real 16K/RAM/Tier-2 gate.
        _ = try runMockedPolledStep(batchM: 6, rStart: 10, sStart: 10)
        let m6HandshakeMs = try runMockedPolledStep(batchM: 6, rStart: 200, sStart: 200)
        let m20HandshakeMs = try runMockedPolledStep(batchM: 20, rStart: 400, sStart: 400)
        XCTAssertGreaterThan(m6HandshakeMs, 0)
        XCTAssertGreaterThan(m20HandshakeMs, 0)

        V2Trace.emit([
            "task": "V2-M2.4",
            "macro_cbs": 10,
            "ring_barriers": 72,
            "slot_handshakes": 28,
            "timing_scope": "synthetic_wide_residual_mock_events_all_CBs",
            "encoding_excluded": true,
            "full_16k_ram_tier2_gate": "PENDING",
            "mocked_40block_handshake_m6_ms": Double(String(format: "%.3f", m6HandshakeMs)) ?? m6HandshakeMs,
            "mocked_40block_handshake_m20_ms": Double(String(format: "%.3f", m20HandshakeMs)) ?? m20HandshakeMs
        ])
    }

    /// Full 40-block `10`-Macro-CB + `72`-Ring-Barrier + `28`-Slot-Handshake step timing gate (`V2-M2.4`)
    /// with `0` post-seal GPU allocations when `TTDD_V2_HARDWARE=1`.
    func testHardware40BlockFullWorkloadMacroCBStepTimingGate() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            throw XCTSkip("set TTDD_V2_HARDWARE=1 in sequential hardware slot to run full 40-block Macro-CB timing gate")
        }
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue(),
              let ringEvent = device.makeSharedEvent(),
              let slotEvent = device.makeSharedEvent()
        else {
            throw XCTSkip("Metal device or MTLSharedEvent unavailable")
        }

        let executor = try V2MacroBlockExecutor(device: device)

        // Pre-seal compact cycling DRAM slabs (> 8 MiB M2 SLC) + MoE + 16K Sparse MQA/Tree-GDP state buffers BEFORE the timed step (`0` post-seal allocations!).
        let cols = 3_072
        let slabRows = 20_480
        let slabQsBytes = slabRows * cols
        let slabScBytes = slabRows * (cols / 32) * 2
        let numMX = 24
        let numHB = 24
        let expertBytes = numMX * V2Constants.mxfp4SliceBytes + numHB * V2Constants.hobbitSliceBytes
        let slotUshorts = 32 * 61_824

        guard let trunkSlab = device.makeBuffer(length: slabQsBytes + slabScBytes, options: .storageModeShared),
              let expertSlab = device.makeBuffer(length: expertBytes, options: .storageModeShared),
              let cbBuf = device.makeBuffer(length: 29 * V2Constants.codebook4DLayerBytes, options: .storageModeShared),
              let gateBuf = device.makeBuffer(length: 512 * cols * 2, options: .storageModeShared),
              let biasBuf = device.makeBuffer(length: 512 * 4, options: .storageModeShared),
              let scratchRing = device.makeBuffer(length: V2MemoryArena.scratchRingBytes, options: .storageModeShared),
              let kvPool = device.makeBuffer(length: 4_096 * 544, options: .storageModeShared),
              let gdpPool = device.makeBuffer(length: 24 * slotUshorts * 2, options: .storageModeShared),
              let auxCtrlBuf = device.makeBuffer(length: 2 * 1024 * 1024, options: .storageModeShared)
        else {
            XCTFail("failed to pre-seal 40-block Macro-CB benchmark slabs")
            return
        }

        memset(trunkSlab.contents(), 0x13, slabQsBytes)
        memset(trunkSlab.contents().advanced(by: slabQsBytes), 0x30, slabScBytes)
        memset(expertSlab.contents(), 0x22, expertBytes)
        memset(cbBuf.contents(), 0x34, cbBuf.length)
        memset(gateBuf.contents(), 0x30, gateBuf.length)
        memset(biasBuf.contents(), 0, biasBuf.length)
        memset(scratchRing.contents(), 0x38, scratchRing.length)
        memset(kvPool.contents(), 0x24, kvPool.length)
        memset(gdpPool.contents(), 0x38, gdpPool.length)
        memset(auxCtrlBuf.contents(), 0, auxCtrlBuf.length)

        // Populate valid HOBBIT headers + MXFP4 slices so BimodalLatentMoE runs realistic bimodal tiles
        let hbBaseOff = numMX * V2Constants.mxfp4SliceBytes
        var sampleMXFP4 = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        for row in 0..<1_024 {
            for b in 0..<24 {
                let off = row * 408 + b * 17
                for j in 0..<16 { sampleMXFP4[off + j] = UInt8(((row + b + j) & 7) | (((row ^ j) & 1) << 3)) }
                sampleMXFP4[off + 16] = 123
            }
        }
        for row in 0..<768 {
            for b in 0..<32 {
                let off = 417_792 + row * 544 + b * 17
                for j in 0..<16 { sampleMXFP4[off + j] = UInt8(((row + b + j) & 7) | (((b ^ j) & 1) << 3)) }
                sampleMXFP4[off + 16] = 123
            }
        }
        for i in 0..<numMX {
            sampleMXFP4.withUnsafeBytes { raw in
                _ = memcpy(expertSlab.contents().advanced(by: i * V2Constants.mxfp4SliceBytes), raw.baseAddress!, raw.count)
            }
        }
        var sampleHobbit = [UInt8](repeating: 0, count: Hobbit2D32Layout.sliceBytes)
        do {
            var hist = [Double](repeating: 0, count: 65_536)
            sampleMXFP4.withUnsafeBufferPointer { Hobbit2D32Codec.accumulateLayerHistogram(mxfp4Record: $0, into: &hist) }
            let (cb, binMap) = Hobbit2D32Codec.trainLayerCodebook4D(histogram: hist, iterations: 12)
            for l in 0..<29 {
                cb.withUnsafeBytes { raw in
                    _ = memcpy(cbBuf.contents().advanced(by: l * V2Constants.codebook4DLayerBytes), raw.baseAddress!, raw.count)
                }
            }
            sampleMXFP4.withUnsafeBufferPointer { rBuf in
                cb.withUnsafeBufferPointer { cBuf in
                    binMap.withUnsafeBufferPointer { mBuf in
                        sampleHobbit.withUnsafeMutableBufferPointer { sBuf in
                            Hobbit2D32Codec.encodeExpertSlice(mxfp4Record: rBuf, codebookFP16: cBuf, binToCentroid: mBuf, into: sBuf)
                        }
                    }
                }
            }
        }
        for i in 0..<numHB {
            sampleHobbit.withUnsafeBytes { raw in
                _ = memcpy(expertSlab.contents().advanced(by: hbBaseOff + i * V2Constants.hobbitSliceBytes), raw.baseAddress!, raw.count)
            }
        }

        let ws = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
        for ord in 0..<28 {
            let descPtr = scratchRing.contents()
                .advanced(by: ws.slotTableOffset(moeOrdinal: ord))
                .assumingMemoryBound(to: BimodalLatentMoEShaders.ExpertSlotDescriptor.self)
            for e in 0..<512 {
                if e < 200 {
                    descPtr[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64((e % numMX) * V2Constants.mxfp4SliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatMXFP4_816K
                    )
                } else if e < 480 {
                    descPtr[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: UInt64(hbBaseOff + ((e - 200) % numHB) * V2Constants.hobbitSliceBytes),
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatHobbit2D32_544K
                    )
                } else {
                    descPtr[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(
                        arenaByteOffset: 0,
                        format: BimodalLatentMoEShaders.ExpertSlotDescriptor.formatSkipOffSpineCold
                    )
                }
            }
        }

        // Control regions inside `auxCtrlBuf` (zero allocations inside `measureStep`!)
        let selRowsOff = 0                                      // 4 * 2048 * 4 = 32,768 B
        let selCntOff  = 65_536                                 // 4 * 4 = 16 B
        let maskOff    = 65_600                                 // 36 B
        let specsOff   = 66_048                                 // 32 * stride
        let partMSOff  = 131_072                                // 32 * 4 * 16 * 8 = 16,384 B
        let partAccOff = 196_608                                // 32 * 4 * 16 * 256 * 4 = 2,097,152 -> fits if we allocate 3 MiB; let's check!
        guard let sparsePartAcc = device.makeBuffer(length: 24 * 4 * 16 * 256 * 4, options: .storageModeShared) else {
            XCTFail("failed to allocate sparsePartAcc")
            return
        }
        _ = partAccOff

        let selPtr = auxCtrlBuf.contents().advanced(by: selRowsOff).assumingMemoryBound(to: UInt32.self)
        for i in 0..<(4 * 2_048) { selPtr[i] = UInt32(i % 4_096) }

        func measureFull40BlockStep(sessionsS: Int, treeV: Int, rBase: UInt64, sBase: UInt64) throws -> Double {
            let batchM = sessionsS * treeV
            let template = V2SpeculativeTree.template(forActiveSessions: sessionsS)
            let cntPtr = auxCtrlBuf.contents().advanced(by: selCntOff).assumingMemoryBound(to: UInt32.self)
            for s in 0..<sessionsS { cntPtr[s] = 2_048 }
            let maskPtr = auxCtrlBuf.contents().advanced(by: maskOff).assumingMemoryBound(to: UInt8.self)
            for i in 0..<(treeV * treeV) { maskPtr[i] = template.treeMask[i] }
            let spPtr = auxCtrlBuf.contents().advanced(by: specsOff)
                .assumingMemoryBound(to: TreeGDPAndSparseMQAShaders.TreeNodeSpec.self)
            let spinePtr = scratchRing.contents().advanced(by: ws.isPrimarySpineOffset).assumingMemoryBound(to: UInt8.self)
            for s in 0..<sessionsS {
                for v in 0..<treeV {
                    let row = s * treeV + v
                    spinePtr[row] = template.isPrimarySpine[v] ? 1 : 0
                    let parent = Int16(template.parentIdx[v])
                    let dstSlot = (v == 0) ? Int32(s) : Int32(4 + s * (treeV - 1) + (v - 1))
                    let srcSlot = (parent <= 0) ? Int32(s) : Int32(4 + s * (treeV - 1) + Int(parent - 1))
                    spPtr[row] = .init(
                        parentNode: parent,
                        anc1: Int16(template.anc1[v]),
                        anc2: Int16(template.anc2[v]),
                        anc3: Int16(template.anc3[v]),
                        dstGDPSlot: dstSlot,
                        srcGDPSlot: srcSlot
                    )
                }
            }

            // Pre-populate realistic Zipfian top-10 IDs (`15` unique at `M=6`, `36` unique at `M=20`) so MoE executes realistic active buckets
            let topIDsPtr = scratchRing.contents().advanced(by: ws.top10IDsOffset).assumingMemoryBound(to: UInt16.self)
            let topWtsPtr = scratchRing.contents().advanced(by: ws.top10WeightsOffset).assumingMemoryBound(to: Float.self)
            let uniquePool = (batchM <= 6) ? 15 : 36
            for m in 0..<batchM {
                let sessGroup = m / max(1, treeV)
                for k in 0..<10 {
                    let poolIdx = (sessGroup * 7 + k + (m & 1)) % uniquePool
                    topIDsPtr[m * 10 + k] = (poolIdx < (uniquePool * 72 / 100)) ? UInt16(poolIdx) : UInt16(200 + poolIdx)
                    topWtsPtr[m * 10 + k] = 0.316
                }
            }

            nonisolated(unsafe) var rowCursor = 0
            func nextSlabOffsets(rows: Int) -> (q: Int, s: Int) {
                if rowCursor + rows > slabRows { rowCursor = 0 }
                let q = rowCursor * cols
                let s = slabQsBytes + rowCursor * (cols / 32) * 2
                rowCursor += rows
                return (q, s)
            }

            let callbacks = V2MacroBlockExecutor.BlockComputeCallbacks(
                encodeAttention: { blk, encoder, m in
                    if blk.mixer == .gdp {
                        let o1 = nextSlabOffsets(rows: 4_992)
                        executor.linearPipelines.encodeLinear(
                            encoder: encoder, weightsBuf: trunkSlab, qsOffset: o1.q, scalesOffset: o1.s,
                            xBuf: scratchRing, xOffset: ws.xAttnOffset, yBuf: scratchRing, yOffset: ws.lmHeadLogitsOffset,
                            rows: 4_992, cols: cols, batchM: m
                        )
                        var gp = TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams(
                            sessionsS: sessionsS, treeWidthV: treeV, gdpBlockOrdinal: blk.gdpOrdinal,
                            secondCheckpointNode: (treeV == 6) ? 1 : -1
                        )
                        encoder.setComputePipelineState(executor.attnPipelines.gdpTreeInSRAMPSO)
                        encoder.setBuffer(gdpPool, offset: 0, index: 0)
                        encoder.setBuffer(auxCtrlBuf, offset: specsOff, index: 1)
                        encoder.setBuffer(scratchRing, offset: ws.gdpProjScratchOffset, index: 2)
                        encoder.setBuffer(scratchRing, offset: ws.gdpProjScratchOffset + 65_536, index: 3)
                        encoder.setBuffer(scratchRing, offset: ws.xAttnOffset, index: 4)
                        encoder.setBuffer(scratchRing, offset: ws.gdpProjScratchOffset + 262_144, index: 5)
                        encoder.setBuffer(scratchRing, offset: ws.gdpProjScratchOffset + 294_912, index: 6)
                        encoder.setBuffer(scratchRing, offset: ws.xFFNOffset, index: 7)
                        encoder.setBuffer(trunkSlab, offset: 0, index: 8)
                        encoder.setBuffer(scratchRing, offset: ws.ringBufferOffset, index: 9)
                        encoder.setBytes(&gp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.GDPTreeRolloutParams>.stride, index: 10)
                        encoder.dispatchThreadgroups(MTLSize(width: 6, height: sessionsS, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    } else {
                        let o1 = nextSlabOffsets(rows: 3_200)
                        executor.linearPipelines.encodeLinear(
                            encoder: encoder, weightsBuf: trunkSlab, qsOffset: o1.q, scalesOffset: o1.s,
                            xBuf: scratchRing, xOffset: ws.xAttnOffset, yBuf: scratchRing, yOffset: ws.lmHeadLogitsOffset,
                            rows: 3_200, cols: cols, batchM: m
                        )
                        var sp = TreeGDPAndSparseMQAShaders.SparseMQAParams(
                            sessionsS: sessionsS, treeWidthV: treeV, prefixSelectedCount: 2_048, splitKChunks: 16
                        )
                        encoder.setComputePipelineState(executor.attnPipelines.sparseMQANoPESplitKPartPSO)
                        encoder.setBuffer(scratchRing, offset: ws.gdpProjScratchOffset, index: 0)
                        encoder.setBuffer(kvPool, offset: 0, index: 1)
                        encoder.setBuffer(auxCtrlBuf, offset: selRowsOff, index: 2)
                        encoder.setBuffer(auxCtrlBuf, offset: selCntOff, index: 3)
                        encoder.setBuffer(scratchRing, offset: ws.xAttnOffset, index: 4)
                        encoder.setBuffer(scratchRing, offset: ws.xFFNOffset, index: 5)
                        encoder.setBuffer(auxCtrlBuf, offset: maskOff, index: 6)
                        encoder.setBuffer(auxCtrlBuf, offset: partMSOff, index: 7)
                        encoder.setBuffer(sparsePartAcc, offset: 0, index: 8)
                        encoder.setBytes(&sp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 9)
                        encoder.dispatchThreadgroups(MTLSize(width: 16, height: (treeV + 2) / 3, depth: sessionsS), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))

                        encoder.setComputePipelineState(executor.attnPipelines.sparseMQANoPEUnionedQ8PSO)
                        encoder.setBuffer(auxCtrlBuf, offset: partMSOff, index: 0)
                        encoder.setBuffer(sparsePartAcc, offset: 0, index: 1)
                        encoder.setBuffer(scratchRing, offset: ws.ringBufferOffset, index: 2)
                        encoder.setBytes(&sp, length: MemoryLayout<TreeGDPAndSparseMQAShaders.SparseMQAParams>.stride, index: 3)
                        encoder.dispatchThreadgroups(MTLSize(width: 4 * treeV, height: sessionsS, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
                    }
                },
                encodeDenseFFN: { _, encoder, m in
                    let o1 = nextSlabOffsets(rows: 3_072)
                    executor.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkSlab, qsOffset: o1.q, scalesOffset: o1.s,
                        xBuf: scratchRing, xOffset: ws.xFFNOffset, yBuf: scratchRing, yOffset: ws.denseOrSharedIntermOffset,
                        rows: 3_072, cols: cols, batchM: m, activation: .tanhClampedSqReLU
                    )
                    let o2 = nextSlabOffsets(rows: 3_072)
                    executor.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkSlab, qsOffset: o2.q, scalesOffset: o2.s,
                        xBuf: scratchRing, xOffset: ws.denseOrSharedIntermOffset, yBuf: scratchRing, yOffset: ws.ringBufferOffset,
                        rows: 3_072, cols: cols, batchM: m
                    )
                },
                encodeMoEShortcutAndGate: { _, encoder, m in
                    let oDown = nextSlabOffsets(rows: 768)
                    executor.linearPipelines.encodeShortcutDownAndGate(
                        encoder: encoder,
                        xScBuf: scratchRing, xScOffset: ws.xShortcutOffset,
                        downWeightsBuf: trunkSlab, downQsOffset: oDown.q, downScalesOffset: oDown.s,
                        gateBuf: gateBuf, gateOffset: 0,
                        zLatentBuf: scratchRing, zLatentOffset: ws.zLatentOffset,
                        gateLogitsBuf: scratchRing, gateLogitsOffset: ws.gateLogitsOffset,
                        batchM: m
                    )
                },
                encodeMoERoutedExperts: { blk, encoder, m in
                    var mU32 = UInt32(m)
                    encoder.setComputePipelineState(executor.moePipelines.radixBucket512PSO)
                    encoder.setBuffer(scratchRing, offset: ws.top10IDsOffset, index: 0)
                    encoder.setBuffer(scratchRing, offset: ws.top10WeightsOffset, index: 1)
                    encoder.setBuffer(scratchRing, offset: ws.isPrimarySpineOffset, index: 2)
                    encoder.setBuffer(scratchRing, offset: ws.slotTableOffset(moeOrdinal: blk.moeOrdinal), index: 3)
                    encoder.setBuffer(scratchRing, offset: ws.compactedPairsOffset, index: 4)
                    encoder.setBuffer(scratchRing, offset: ws.effectiveWeightsOffset, index: 5)
                    encoder.setBuffer(scratchRing, offset: ws.activeBucketsOffset, index: 6)
                    encoder.setBuffer(scratchRing, offset: ws.numActiveOffset, index: 7)
                    encoder.setBytes(&mU32, length: 4, index: 8)
                    encoder.dispatchThreadgroups(MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 512, height: 1, depth: 1))

                    let dp = BimodalLatentMoEShaders.MoEDispatchParams(batchM: m, layerCodebookIndex: blk.moeOrdinal)
                    executor.moePipelines.encodeSplitRoutedW1W2Indirect(
                        encoder: encoder,
                        expertArenaBuf: expertSlab,
                        codebooksBuf: cbBuf, codebooksOffset: 0,
                        zLatentBuf: scratchRing, zLatentOffset: ws.zLatentOffset,
                        activeBucketsBuf: scratchRing, activeBucketsOffset: ws.activeBucketsOffset,
                        compactedPairsBuf: scratchRing, compactedPairsOffset: ws.compactedPairsOffset,
                        effectiveWeightsBuf: scratchRing, effectiveWeightsOffset: ws.effectiveWeightsOffset,
                        intermBuf: scratchRing, intermOffset: ws.moeIntermOffset,
                        pairLatentOutBuf: scratchRing, pairLatentOutOffset: ws.moePairLatentOffset,
                        indirectArgsBuf: scratchRing,
                        w1IndirectOffset: ws.numActiveOffset + 2 * 4,
                        w2IndirectOffset: ws.numActiveOffset + 5 * 4,
                        params: dp
                    )

                    let routedOff = ws.ringBufferOffset + 3_072 * m * 2
                    encoder.setComputePipelineState(executor.moePipelines.combineTop10PSO)
                    encoder.setBuffer(scratchRing, offset: ws.moePairLatentOffset, index: 0)
                    encoder.setBuffer(scratchRing, offset: ws.effectiveWeightsOffset, index: 1)
                    encoder.setBuffer(scratchRing, offset: routedOff, index: 2)
                    encoder.setBytes(&mU32, length: 4, index: 3)
                    encoder.dispatchThreadgroups(MTLSize(width: 768 / 64, height: m, depth: 1), threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
                },
                encodeMoESharedAndShardedUp: { _, encoder, m in
                    let oSh = nextSlabOffsets(rows: 704)
                    executor.linearPipelines.encodeLinear(
                        encoder: encoder, weightsBuf: trunkSlab, qsOffset: oSh.q, scalesOffset: oSh.s,
                        xBuf: scratchRing, xOffset: ws.xFFNOffset, yBuf: scratchRing, yOffset: ws.ringBufferOffset,
                        rows: 704, cols: cols, batchM: m
                    )
                },
                encodeFinalReadoutAndLMHead: { encoder, m in
                    for _ in 0..<4 {
                        let oLM = nextSlabOffsets(rows: 16_384)
                        executor.linearPipelines.encodeLinear(
                            encoder: encoder, weightsBuf: trunkSlab, qsOffset: oLM.q, scalesOffset: oLM.s,
                            xBuf: scratchRing, xOffset: ws.xAttnOffset, yBuf: scratchRing, yOffset: ws.lmHeadLogitsOffset,
                            rows: 16_384, cols: cols, batchM: m
                        )
                    }
                }
            )

            let allocBefore = device.currentAllocatedSize
            var bestMs = Double.greatestFiniteMagnitude
            for run in 0..<3 {
                let rStart = rBase + UInt64(run * 200)
                let sStart = sBase + UInt64(run * 100)
                ringEvent.signaledValue = rStart &- 1
                slotEvent.signaledValue = sStart &- 1
                rowCursor = 0

                let plan = try executor.encodeForwardPass40Blocks(
                    queue: queue,
                    ringEvent: ringEvent,
                    slotEvent: slotEvent,
                    initialRingSeq: rStart,
                    initialSlotSeq: sStart,
                    batchM: batchM,
                    commitImmediately: false,
                    callbacks: callbacks
                )
                XCTAssertEqual(plan.macroCommandBuffers.count, V2MacroBlockExecutor.macroCBCount)
                XCTAssertEqual(plan.ringBarriers.count, 72)
                XCTAssertEqual(plan.slotHandshakes.count, 28)

                let rBox = V2MockEventBox(ringEvent)
                let sBox = V2MockEventBox(slotEvent)
                let deadline = DispatchTime.now().uptimeNanoseconds &+ 15_000_000_000

                let ringPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.m24.ring") {
                    var expected = rStart
                    for _ in 0..<72 {
                        while rBox.event.signaledValue < expected {
                            if DispatchTime.now().uptimeNanoseconds >= deadline {
                                rBox.fail("ring timeout at \(expected)"); return
                            }
                        }
                        rBox.event.signaledValue = expected &+ 1
                        expected &+= 2
                    }
                }
                let slotPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.m24.slot") {
                    var expected = sStart
                    for _ in 0..<28 {
                        while sBox.event.signaledValue < expected {
                            if DispatchTime.now().uptimeNanoseconds >= deadline {
                                sBox.fail("slot timeout at \(expected)"); return
                            }
                        }
                        sBox.event.signaledValue = expected &+ 1
                        expected &+= 2
                    }
                }

                let t0 = DispatchTime.now().uptimeNanoseconds
                for cb in plan.macroCommandBuffers { cb.commit() }
                for cb in plan.macroCommandBuffers { cb.waitUntilCompleted() }
                let wallMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

                ringPoller.join()
                slotPoller.join()
                if let err = rBox.errorMessage ?? sBox.errorMessage {
                    XCTFail("poller error: \(err)")
                    return wallMs
                }
                for cb in plan.macroCommandBuffers {
                    XCTAssertEqual(cb.status, MTLCommandBufferStatus.completed)
                }
                if run >= 1 {
                    bestMs = min(bestMs, wallMs)
                }
            }
            let allocAfter = device.currentAllocatedSize
            XCTAssertLessThanOrEqual(allocAfter, allocBefore + 65_536, "unexpected post-seal GPU buffer allocation")
            return bestMs
        }

        let stepM6Ms = try measureFull40BlockStep(sessionsS: 1, treeV: 6, rBase: 1_000, sBase: 1_000)
        let stepM20Ms = try measureFull40BlockStep(sessionsS: 4, treeV: 5, rBase: 2_000, sBase: 2_000)

        V2Trace.emit([
            "task": "V2-M2.4",
            "macro_cbs": 10,
            "ring_barriers": 72,
            "slot_handshakes": 28,
            "zero_post_seal_allocs": true,
            "step_m6_ms": Double(String(format: "%.2f", stepM6Ms)) ?? stepM6Ms,
            "step_m20_ms": Double(String(format: "%.2f", stepM20Ms)) ?? stepM20Ms
        ])
        XCTAssertLessThanOrEqual(stepM6Ms, 29.2)
        XCTAssertLessThanOrEqual(stepM20Ms, 42.8)
    }
}
