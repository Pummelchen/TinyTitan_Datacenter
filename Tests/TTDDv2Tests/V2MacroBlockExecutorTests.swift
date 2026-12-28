import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv2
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
            XCTAssertEqual(plan.macroCommandBuffers.count, 10)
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
}
