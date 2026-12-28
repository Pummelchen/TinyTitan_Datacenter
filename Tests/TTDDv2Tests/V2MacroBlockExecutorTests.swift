import Darwin
import Foundation
import Metal
import MetalBackendV2
import TTDDv2
import XCTest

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

        // Verify block topology invariants (`4` Dense, `8` NoFFN, `28` MoE; `32` GDP + `8` Sparse)
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .dense }.map(\.blockIndex), [0, 1, 38, 39])
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .none }.map(\.blockIndex), [2, 6, 11, 16, 21, 26, 31, 35])
        XCTAssertEqual(executor.blocks.filter { $0.ffn == .moe }.count, 28)
        XCTAssertEqual(executor.blocks.filter { $0.mixer == .gdp }.count, 32)
        XCTAssertEqual(executor.blocks.filter { $0.mixer == .sparseMQA }.count, 8)

        // Verify 2-wave scratch sub-allocator fits inside `107,380,736 B` (`scratchRingBuffer`)
        let wave0 = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 0)
        let wave1 = V2MacroBlockExecutor.WaveScratchOffsets(waveIndex: 1)
        XCTAssertLessThan(wave0.lmHeadLogitsOffset, wave1.base)
        XCTAssertLessThanOrEqual(wave1.base + V2MacroBlockExecutor.WaveScratchOffsets.waveStrideBytes, V2MemoryArena.scratchRingBytes)

        // Allocate compact reusable test buffers once BEFORE the step (`0` post-seal allocations during the 40-block step!)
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

        func encodeWideReadAndWrite(_ cb: MTLCommandBuffer, _ batchM: Int) {
            guard let enc = cb.makeComputeCommandEncoder() else { return }
            var tok = UInt32(batchM)
            var eps: Float = 1e-5
            enc.setComputePipelineState(wideReadPSO)
            enc.setBuffer(streamsBuf, offset: 0, index: 0)
            enc.setBuffer(logit3Buf, offset: 0, index: 1)
            enc.setBuffer(norm3KBuf, offset: 0, index: 2)
            enc.setBuffer(scratchOut, offset: 0, index: 3)
            enc.setBytes(&tok, length: 4, index: 4)
            enc.setBytes(&eps, length: 4, index: 5)
            enc.dispatchThreadgroups(MTLSize(width: batchM, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))

            var maxForget: Float = 0.1
            enc.setComputePipelineState(wideWritePSO)
            enc.setBuffer(streamsBuf, offset: 0, index: 0)
            enc.setBuffer(scratchOut, offset: 0, index: 1)
            enc.setBuffer(logit3Buf, offset: 0, index: 2)
            enc.setBuffer(logit3Buf, offset: 0, index: 3)
            enc.setBytes(&tok, length: 4, index: 4)
            enc.setBytes(&maxForget, length: 4, index: 5)
            let totalElems = batchM * 3_072
            enc.dispatchThreadgroups(
                MTLSize(width: (totalElems + 127) / 128, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            // MANDATORY `V2-M2.4` rule: endEncoding() BEFORE `cb.encodeSignalEvent` / `cb.encodeWaitForEvent`!
            enc.endEncoding()
        }

        let callbacks = V2MacroBlockExecutor.BlockComputeCallbacks(
            encodeAttention: { _, cb, m in encodeWideReadAndWrite(cb, m) },
            encodeDenseFFN: { _, cb, m in encodeWideReadAndWrite(cb, m) },
            encodeMoEShortcutAndGate: { _, cb, m in encodeWideReadAndWrite(cb, m) },
            encodeMoERoutedExperts: { _, cb, m in encodeWideReadAndWrite(cb, m) },
            encodeMoESharedAndShardedUp: { _, cb, m in encodeWideReadAndWrite(cb, m) },
            encodeFinalReadoutAndLMHead: { cb, m in encodeWideReadAndWrite(cb, m) }
        )

        func runMockedPolledStep(batchM: Int, rStart: UInt64, sStart: UInt64) throws -> Double {
            ringEvent.signaledValue = rStart - 1
            slotEvent.signaledValue = sStart - 1

            // Spawn P-Core 1 mocked userland ring poller (72 barriers: waits `rSeq`, immediately signals `rSeq + 1`)
            // and P-Core 2 mocked userland slot resolver (28 handshakes: waits `sSeq`, immediately signals `sSeq + 1`)!
            final class EventBox: @unchecked Sendable {
                let ev: MTLSharedEvent
                init(_ ev: MTLSharedEvent) { self.ev = ev }
            }
            let rBox = EventBox(ringEvent)
            let sBox = EventBox(slotEvent)

            let ringPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.ringpoll") {
                var expected = rStart
                for _ in 0..<72 {
                    while rBox.ev.signaledValue < expected {
                        // tight userland poll (`< 2 us` wakeup!)
                    }
                    rBox.ev.signaledValue = expected &+ 1
                    expected &+= 2
                }
            }
            let slotPoller = try V2ThreadTopology.spawnDedicatedPCoreWorker(name: "ttdd.v2.test.slotpoll") {
                var expected = sStart
                for _ in 0..<28 {
                    while sBox.ev.signaledValue < expected {
                        // tight userland poll (`< 2 us` wakeup!)
                    }
                    sBox.ev.signaledValue = expected &+ 1
                    expected &+= 2
                }
            }

            let t0 = DispatchTime.now().uptimeNanoseconds
            let plan = try executor.encodeForwardPass40Blocks(
                queue: queue,
                ringEvent: ringEvent,
                slotEvent: slotEvent,
                initialRingSeq: rStart,
                initialSlotSeq: sStart,
                batchM: batchM,
                commitImmediately: true,
                callbacks: callbacks
            )

            // Verify exact event counts & monotonic increments!
            XCTAssertEqual(plan.macroCommandBuffers.count, 10)
            XCTAssertEqual(plan.ringBarriers.count, 72)
            XCTAssertEqual(plan.slotHandshakes.count, 28)
            XCTAssertEqual(plan.nextRingSequence - rStart, 144)
            XCTAssertEqual(plan.nextSlotSequence - sStart, 56)

            // Wait ONLY on Macro-CB #10 (`0` mid-pass `waitUntilCompleted()` stalls!)
            plan.macroCommandBuffers[9].waitUntilCompleted()
            let wallMs = Double(DispatchTime.now().uptimeNanoseconds - t0) / 1_000_000.0

            ringPoller.join()
            slotPoller.join()

            for (idx, cb) in plan.macroCommandBuffers.enumerated() {
                XCTAssertEqual(cb.status, .completed, "Macro-CB #\(idx) failed: \(String(describing: cb.error))")
            }
            return wallMs
        }

        // Warmup + measure `M = 6` and `M = 20` 10-Macro-CB + 72-ring + 28-slot handshake overhead!
        _ = try runMockedPolledStep(batchM: 6, rStart: 10, sStart: 10)
        let m6HandshakeMs = try runMockedPolledStep(batchM: 6, rStart: 200, sStart: 200)
        let m20HandshakeMs = try runMockedPolledStep(batchM: 20, rStart: 400, sStart: 400)

        V2Trace.emit([
            "task": "V2-M2.4",
            "macro_cbs": 10,
            "ring_barriers": 72,
            "slot_handshakes": 28,
            "mocked_40block_handshake_m6_ms": Double(String(format: "%.3f", m6HandshakeMs)) ?? m6HandshakeMs,
            "mocked_40block_handshake_m20_ms": Double(String(format: "%.3f", m20HandshakeMs)) ?? m20HandshakeMs
        ])

        XCTAssertLessThanOrEqual(m6HandshakeMs, 29.2)
        XCTAssertLessThanOrEqual(m20HandshakeMs, 42.8)
    }
}
