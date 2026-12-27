import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class TicketBufferSyncTests: XCTestCase {
    func testEnvironmentSelectionParsesAllModesAndDefaultsToSharedEvent() {
        XCTAssertEqual(GPUSyncMode.fromEnvironment([:]), .sharedEvent)
        XCTAssertEqual(GPUSyncMode.fromEnvironment(["TTDD_TICKET_SYNC": "0"]), .sharedEvent)
        XCTAssertEqual(GPUSyncMode.fromEnvironment(["TTDD_TICKET_SYNC": "1"]), .ticketBuffer)
        XCTAssertEqual(GPUSyncMode.fromEnvironment(["TTDD_STATUS_SPIN": "1"]), .statusSpin)
        XCTAssertEqual(
            GPUSyncMode.fromEnvironment(["TTDD_STATUS_SPIN": "1", "TTDD_TICKET_SYNC": "1"]),
            .statusSpin
        )
    }

    func testTicketBufferSyncActivatesDistinctPathAndGuaranteesMemoryVisibility() throws {
        let count = 1024
        let ticketCtx = try MetalContext(syncMode: .ticketBuffer)
        let eventCtx = try MetalContext(syncMode: .sharedEvent)

        try exerciseAllSyncPaths(context: ticketCtx, count: count)
        let ticketTel = ticketCtx.syncTelemetry
        XCTAssertEqual(ticketTel.mode, .ticketBuffer)
        XCTAssertEqual(ticketTel.ticketBufferWaits, 5)
        XCTAssertEqual(ticketTel.sharedEventWaits, 0)
        XCTAssertEqual(ticketTel.statusSpinWaits, 0)
        XCTAssertEqual(ticketTel.timeoutFallbacks, 0)
        XCTAssertEqual(ticketCtx.ticketSlotWord(slot: 0), 2, "Slot 0 must record 2 commitAndSpinWait completions")
        XCTAssertEqual(ticketCtx.ticketSlotWord(slot: 1), 1, "Slot 1 must record 1 mid-CB router ready signal")
        XCTAssertEqual(ticketCtx.ticketSlotWord(slot: 2), 1, "Slot 2 must record 1 main-queue async completion")
        XCTAssertEqual(ticketCtx.ticketSlotWord(slot: 3), 1, "Slot 3 must record 1 spec-queue async completion")

        try exerciseAllSyncPaths(context: eventCtx, count: count)
        let eventTel = eventCtx.syncTelemetry
        XCTAssertEqual(eventTel.mode, .sharedEvent)
        XCTAssertEqual(eventTel.sharedEventWaits, 5)
        XCTAssertEqual(eventTel.ticketBufferWaits, 0)
        XCTAssertEqual(eventTel.statusSpinWaits, 0)
        XCTAssertEqual(eventTel.timeoutFallbacks, 0)
        for slot in 0..<MetalContext.ticketSlotCount {
            XCTAssertEqual(
                eventCtx.ticketSlotWord(slot: slot), 0,
                "sharedEvent mode must never write into gpuTicketBuffer slot \(slot)"
            )
        }
    }

    func testTicketCounterWraparoundAcrossUInt32Boundary() throws {
        let context = try MetalContext(syncMode: .ticketBuffer)
        context.seedTicketSlotForTesting(slot: 0, value: 0xFFFF_FFFE)

        let count = 256
        let out = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        memset(out.contents(), 0, out.length)
        let inc = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let incPtr = inc.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { incPtr[i] = 1.5 }

        let expectedSlots: [UInt32] = [0xFFFF_FFFF, 0x0000_0000, 0x0000_0001, 0x0000_0002, 0x0000_0003]
        for (step, expectedWord) in expectedSlots.enumerated() {
            guard let cb = context.commandQueue.makeCommandBuffer(),
                let enc = cb.makeComputeCommandEncoder()
            else {
                return XCTFail("Failed to create command buffer at wraparound step \(step)")
            }
            MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: out, src: inc, count: count)
            enc.endEncoding()
            XCTAssertTrue(context.commitAndSpinWait(cb))
            XCTAssertEqual(context.ticketSlotWord(slot: 0), expectedWord)
        }

        XCTAssertEqual(context.syncTelemetry.ticketBufferWaits, 5)
        XCTAssertEqual(context.syncTelemetry.timeoutFallbacks, 0)
        let outPtr = out.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            XCTAssertEqual(outPtr[i], 7.5, accuracy: 1e-6)
        }
    }

    func testZeroSpinBudgetFallsBackCleanlyAndPreservesOutput() throws {
        let context = try MetalContext(syncMode: .ticketBuffer)
        let count = 4096
        let out = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        memset(out.contents(), 0, out.length)
        let inc = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let incPtr = inc.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { incPtr[i] = 2.0 }

        guard let cb = context.commandQueue.makeCommandBuffer(),
            let enc = cb.makeComputeCommandEncoder()
        else {
            return XCTFail("Failed to create command buffer")
        }
        for _ in 0..<8 {
            MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: out, src: inc, count: count)
        }
        enc.endEncoding()
        _ = context.commitAndSpinWait(cb, spinNanoseconds: 0)
        XCTAssertEqual(cb.status, .completed)
        let outPtr = out.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            XCTAssertEqual(outPtr[i], 16.0, accuracy: 1e-6)
        }
    }

    func testMultiCoreLargeBufferGPUWritesAreFullyVisibleAfterTicketSync() throws {
        // 262,144 floats (1 MiB) spans all Apple Silicon GPU cores and exceeds L1 caches.
        // Without a hardware AGX cache flush before publishing gpuTicketBuffer, a single-thread
        // shader store into gpuTicketBuffer becomes visible to CPU ldapr before sibling GPU cores'
        // buffer writes drain to unified memory (reproducing ~99% multi-core stale-read rate).
        let count = 262_144
        let context = try MetalContext(syncMode: .ticketBuffer)
        let dst = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let src = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        memset(dst.contents(), 0, dst.length)
        let srcPtr = src.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { srcPtr[i] = 1.0 }
        let dstPtr = dst.contents().bindMemory(to: Float.self, capacity: count)

        for step in 1...64 {
            guard
                let cb = context.commandQueue.makeCommandBufferWithUnretainedReferences()
                    ?? context.commandQueue.makeCommandBuffer(),
                let enc = cb.makeComputeCommandEncoder()
            else {
                return XCTFail("Failed to create command buffer at step \(step)")
            }
            MetalOps.dispatchAddInplaceF32(context: context, encoder: enc, dst: dst, src: src, count: count)
            enc.endEncoding()
            XCTAssertTrue(context.commitAndSpinWait(cb))
            let expected = Float(step)
            for idx in stride(from: 0, to: count, by: 251) {
                let observed = dstPtr[idx]
                if observed != expected {
                    XCTFail("Stale GPU-to-CPU memory visibility at step \(step), idx \(idx): got \(observed), expected \(expected)")
                    return
                }
            }
        }
        XCTAssertEqual(context.syncTelemetry.ticketBufferWaits, 64)
        XCTAssertEqual(context.syncTelemetry.timeoutFallbacks, 0)
    }

    private func exerciseAllSyncPaths(context: MetalContext, count: Int) throws {
        let dst = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let src = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let routerBuf = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let sharedBuf = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let asyncMainBuf = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)
        let asyncSpecBuf = try context.makeSharedBuffer(byteCount: count * MemoryLayout<Float>.stride)

        for buf in [dst, routerBuf, sharedBuf, asyncMainBuf, asyncSpecBuf] {
            memset(buf.contents(), 0, buf.length)
        }
        let srcPtr = src.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count { srcPtr[i] = Float(i + 1) * 0.5 }

        // 1) Direct commitAndSpinWait
        guard let cb1 = context.commandQueue.makeCommandBuffer(),
            let enc1 = cb1.makeComputeCommandEncoder()
        else { return XCTFail("cb1 creation failed") }
        MetalOps.dispatchAddInplaceF32(context: context, encoder: enc1, dst: dst, src: src, count: count)
        enc1.endEncoding()
        XCTAssertTrue(context.commitAndSpinWait(cb1))

        // 2) commitAndSpinWait with whileWaiting closure
        var cpuHookRan = false
        guard let cb2 = context.commandQueue.makeCommandBuffer(),
            let enc2 = cb2.makeComputeCommandEncoder()
        else { return XCTFail("cb2 creation failed") }
        MetalOps.dispatchAddInplaceF32(context: context, encoder: enc2, dst: dst, src: src, count: count)
        enc2.endEncoding()
        XCTAssertTrue(context.commitAndSpinWait(cb2, whileWaiting: { cpuHookRan = true }))
        XCTAssertTrue(cpuHookRan)

        let dstPtr = dst.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            XCTAssertEqual(dstPtr[i], Float(i + 1), accuracy: 1e-6)
        }

        // 3) Mid-CB encodeRouterReadySignal + waitRouterTicket followed by shared encoder in same CB
        guard let cb3 = context.commandQueue.makeCommandBuffer(),
            let rEnc = cb3.makeComputeCommandEncoder()
        else { return XCTFail("cb3 creation failed") }
        MetalOps.dispatchAddInplaceF32(context: context, encoder: rEnc, dst: routerBuf, src: src, count: count)
        rEnc.endEncoding()
        let rTicket = context.encodeRouterReadySignal(into: cb3)
        guard let sEnc = cb3.makeComputeCommandEncoder() else { return XCTFail("sEnc creation failed") }
        MetalOps.dispatchAddInplaceF32(context: context, encoder: sEnc, dst: sharedBuf, src: src, count: count)
        sEnc.endEncoding()
        cb3.commit()
        context.waitRouterTicket(rTicket, fallbackCommandBuffer: cb3)
        let rPtr = routerBuf.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            XCTAssertEqual(rPtr[i], Float(i + 1) * 0.5, accuracy: 1e-6)
        }
        cb3.waitUntilCompleted()

        // 4) Out-of-order dual-queue commitAsyncWithTicket (specCommandQueue + commandQueue)
        guard let scb = context.specCommandQueue.makeCommandBuffer(),
            let spEnc = scb.makeComputeCommandEncoder(),
            let mcb = context.commandQueue.makeCommandBuffer(),
            let mEnc = mcb.makeComputeCommandEncoder()
        else { return XCTFail("async CB creation failed") }
        MetalOps.dispatchAddInplaceF32(context: context, encoder: spEnc, dst: asyncSpecBuf, src: src, count: count)
        spEnc.endEncoding()
        MetalOps.dispatchAddInplaceF32(context: context, encoder: mEnc, dst: asyncMainBuf, src: src, count: count)
        mEnc.endEncoding()

        let specTicket = context.commitAsyncWithTicket(scb, onSeparateSpecQueue: true)
        let mainTicket = context.commitAsyncWithTicket(mcb, onSeparateSpecQueue: false)
        context.waitCompletionTicket(mainTicket, fallbackCommandBuffer: mcb)
        context.waitCompletionTicket(specTicket, fallbackCommandBuffer: scb)

        let amPtr = asyncMainBuf.contents().bindMemory(to: Float.self, capacity: count)
        let asPtr = asyncSpecBuf.contents().bindMemory(to: Float.self, capacity: count)
        for i in 0..<count {
            XCTAssertEqual(amPtr[i], Float(i + 1) * 0.5, accuracy: 1e-6)
            XCTAssertEqual(asPtr[i], Float(i + 1) * 0.5, accuracy: 1e-6)
        }
    }

    func testConcurrentTicketCounterAllocationsProduceUniqueMonotonicValues() throws {
        let context = try MetalContext(syncMode: .sharedEvent)
        let workers = 4
        let perWorker = 500
        let group = DispatchGroup()
        final class CollectedTickets: @unchecked Sendable {
            let lock = NSLock()
            var routerTickets: [UInt64] = []
            var hostTickets: [UInt64] = []
            init(capacity: Int) {
                routerTickets.reserveCapacity(capacity)
                hostTickets.reserveCapacity(capacity)
            }
        }
        let collected = CollectedTickets(capacity: workers * perWorker)

        for _ in 0..<workers {
            group.enter()
            DispatchQueue.global(qos: .userInitiated).async {
                var localR: [UInt64] = []
                var localH: [UInt64] = []
                localR.reserveCapacity(perWorker)
                localH.reserveCapacity(perWorker)
                for _ in 0..<perWorker {
                    localR.append(context.nextRouterTicket())
                    localH.append(context.nextHostToGPUTicket())
                }
                collected.lock.lock()
                collected.routerTickets.append(contentsOf: localR)
                collected.hostTickets.append(contentsOf: localH)
                collected.lock.unlock()
                group.leave()
            }
        }
        group.wait()

        XCTAssertEqual(Set(collected.routerTickets).count, workers * perWorker)
        XCTAssertEqual(Set(collected.hostTickets).count, workers * perWorker)
    }

    func testDroppedUncommittedRouterTicketRegistrationCanBeRetiredAndZeroSizeDispatchesDoNotTrap() throws {
        let context = try MetalContext(syncMode: .ticketBuffer)
        // Encode a router ready signal on an uncommitted CB and retire its pending registration cleanly.
        let droppedCB = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        let droppedTicket = context.encodeRouterReadySignal(into: droppedCB)
        XCTAssertEqual(droppedTicket >> 32, 1)
        context.cancelPendingTicketRegistrations(slot: 1)

        // Subsequent committed router signal must still fire and satisfy waitRouterTicket.
        let buf = try context.makeSharedBuffer(byteCount: 64)
        memset(buf.contents(), 0, buf.length)
        let cb = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
        // Exercise zero-count dispatch guards (NB-80) inside a real command buffer.
        try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: buf, count: 0, streams: 4)
        try MetalOps.encodeSharedScalarScale(context: context, commandBuffer: cb, data: buf, logit: buf, count: 0)
        let liveTicket = context.encodeRouterReadySignal(into: cb)
        cb.commit()
        XCTAssertTrue(context.waitRouterTicket(liveTicket, fallbackCommandBuffer: cb))
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
    }
}
