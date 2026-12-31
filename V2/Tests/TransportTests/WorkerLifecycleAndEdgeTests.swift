import Darwin
import Foundation
import Synchronization
import XCTest
import Core
@testable import Transport
import TB4Net

final class WorkerLifecycleAndEdgeTests: XCTestCase {
    /// NB-94 / NB-97 / NB-108 (F02/F03): Invoking `shutdown()` directly from a closure running on the
    /// `PinnedSerialWorker`'s own `pthread` must never self-deadlock on `pthread_join`.
    func testPinnedSerialWorkerSelfThreadShutdownDoesNotDeadlock() {
        let worker = PinnedSerialWorker(
            label: "ttdd.test.self-shutdown",
            affinityTag: 2,
            spinMicroseconds: 50,
            fallbackPolicy: .dropWhenStopped
        )
        let finished = DispatchSemaphore(value: 0)
        let queued = worker.async {
            worker.shutdown()
            finished.signal()
        }
        XCTAssertTrue(queued)
        XCTAssertEqual(finished.wait(timeout: .now() + 2), .success)
        XCTAssertFalse(worker.isRunning)
        // Under `.dropWhenStopped`, post-shutdown async work is dropped and returns false.
        let postStopExecuted = Mutex(false)
        let postQueued = worker.async {
            postStopExecuted.withLock { $0 = true }
        }
        XCTAssertFalse(postQueued)
        XCTAssertFalse(postStopExecuted.withLock { $0 })
    }

    /// NB-97 / NB-108 (F03): Dropping the final strong reference to `PinnedSerialWorker` from inside a
    /// job executing on that worker's own `pthread` must safely detach and keep `WorkerState`'s
    /// `mutex`/`cond` alive until `runLoop` exits (zero UAF or self-join hang).
    func testPinnedSerialWorkerLastReferenceReleaseOnWorkerThreadIsSafe() {
        for iter in 0..<8 {
            let box = Mutex<PinnedSerialWorker?>(
                PinnedSerialWorker(
                    label: "ttdd.test.last-ref.\(iter)",
                    affinityTag: 3,
                    spinMicroseconds: UInt64.max // also exercises saturating spin-budget overflow guard!
                )
            )
            let releasedOnWorker = DispatchSemaphore(value: 0)
            let workerRef = box.withLock { $0 }
            XCTAssertNotNil(workerRef)
            _ = workerRef?.async {
                // Clear external reference so exiting this closure drops the last PinnedSerialWorker ref.
                box.withLock { $0 = nil }
                releasedOnWorker.signal()
            }
            // Drop local strong reference before signaling/waiting so the worker thread holds the last ref.
            _ = workerRef
            XCTAssertEqual(releasedOnWorker.wait(timeout: .now() + 2), .success)
            usleep(10_000)
        }
    }

    /// NB-25: `MachVMStatsSnapshot.unavailable()` and backward-counter deltas mark `isAvailable == false`
    /// and fail `isZeroSwap` closed (`false`) instead of reporting a false-zero swap pass.
    func testMachVMStatsUnavailableAndCounterRollbackFailZeroSwapClosed() {
        let validBase = MachVMStatsSnapshot(
            pageins: 200, pageouts: 10, swapins: 0, swapouts: 0,
            compressions: 50, decompressions: 20
        )
        XCTAssertTrue(validBase.isAvailable)

        let failedCapture = MachVMStatsSnapshot.unavailable()
        XCTAssertFalse(failedCapture.isAvailable)

        let deltaFromUnavailable = validBase.delta(since: failedCapture)
        XCTAssertFalse(deltaFromUnavailable.isAvailable)
        XCTAssertFalse(deltaFromUnavailable.isZeroSwap)

        let deltaToUnavailable = failedCapture.delta(since: validBase)
        XCTAssertFalse(deltaToUnavailable.isAvailable)
        XCTAssertFalse(deltaToUnavailable.isZeroSwap)

        // Counter rollback (e.g. corrupt/clamped sample) must also mark delta unavailable & fail closed.
        let rolledBack = MachVMStatsSnapshot(
            pageins: 150, pageouts: 10, swapins: 0, swapouts: 0,
            compressions: 50, decompressions: 20
        )
        let rollbackDelta = rolledBack.delta(since: validBase)
        XCTAssertFalse(rollbackDelta.isAvailable)
        XCTAssertFalse(rollbackDelta.isZeroSwap)
    }

    /// NB-96: `BidirectionalRingTransport.globalArgmax` fails closed instead of returning
    /// `(-inf, UInt32.max)` garbage when all 4 ranks supply `NaN` or non-finite candidates,
    /// while selecting finite candidates when only a subset of ranks has `NaN`.
    func testGlobalArgmaxFailsClosedOnAllNaNAndSkipsPartialNaN() throws {
        let allNaNRing = BidirectionalRingTransport(
            rank: .zero,
            clusterDigest: Digest.sha256(Data("argmax-nan".utf8)),
            sockNext: StaticGatherPeer(rank: 1, peerPairs: [1: (.nan, 7), 2: (.nan, 9), 3: (.nan, 11)]),
            sockPrev: StaticGatherPeer(rank: 3, peerPairs: [1: (.nan, 7), 2: (.nan, 9), 3: (.nan, 11)]),
            maxPayloadBytes: 64
        )
        defer { allNaNRing.close() }
        XCTAssertThrowsError(try allNaNRing.globalArgmax(localLogit: .nan, localToken: 3)) { error in
            XCTAssertEqual(
                error as? TransportError,
                .ioFailed(operation: "globalArgmax.nonFinite", errno: EINVAL)
            )
        }

        let partialNaNRing = BidirectionalRingTransport(
            rank: .zero,
            clusterDigest: Digest.sha256(Data("argmax-partial-nan".utf8)),
            sockNext: StaticGatherPeer(rank: 1, peerPairs: [1: (-2.5, 42), 2: (.nan, 1), 3: (-2.5, 19)]),
            sockPrev: StaticGatherPeer(rank: 3, peerPairs: [1: (-2.5, 42), 2: (.nan, 1), 3: (-2.5, 19)]),
            maxPayloadBytes: 64
        )
        defer { partialNaNRing.close() }
        let winner = try partialNaNRing.globalArgmax(localLogit: .nan, localToken: 0)
        XCTAssertEqual(winner.logit, -2.5)
        XCTAssertEqual(winner.token, 19)
    }

    /// NEW-W4-02 / NEW-W4-03: Zero `maxPayloadBytes` init is safe and `allReduceFP32Pair` rejects
    /// counts exceeding `maxPayloadBytes` or `2560 * 64` scratch bounds before touching scratch memory.
    func testZeroPayloadTransportAndPairedAllReduceScratchBounds() throws {
        let zeroTransport = BidirectionalRingTransport(
            rank: .zero,
            clusterDigest: Digest.sha256(Data()),
            sockNext: StaticGatherPeer(rank: 1, peerPairs: [:]),
            sockPrev: StaticGatherPeer(rank: 3, peerPairs: [:]),
            maxPayloadBytes: 0
        )
        defer { zeroTransport.close() }
        XCTAssertFalse(BidirectionalRingTransport.supportsPairedAllReduce(count: 0))
        XCTAssertFalse(BidirectionalRingTransport.supportsPairedAllReduce(count: Int.max))

        let tinyTransport = BidirectionalRingTransport(
            rank: .zero,
            clusterDigest: Digest.sha256(Data()),
            sockNext: StaticGatherPeer(rank: 1, peerPairs: [:]),
            sockPrev: StaticGatherPeer(rank: 3, peerPairs: [:]),
            maxPayloadBytes: 64
        )
        defer { tinyTransport.close() }
        var a = [Float](repeating: 1, count: 64)
        var b = [Float](repeating: 2, count: 64)
        XCTAssertThrowsError(
            try a.withUnsafeMutableBufferPointer { aBuf in
                try b.withUnsafeMutableBufferPointer { bBuf in
                    guard let aBase = aBuf.baseAddress, let bBase = bBuf.baseAddress else { return }
                    try tinyTransport.allReduceFP32Pair(inPlaceA: aBase, inPlaceB: bBase, count: 64)
                }
            }
        ) { error in
            XCTAssertEqual(
                error as? TransportError,
                .bufferCapacityExceeded(required: 128, capacity: 64)
            )
        }
    }
}

private final class StaticGatherPeer: FrameChannel, @unchecked Sendable {
    let supportsNonBlockingInlineSend = true
    private let neighborRank: UInt8
    private let peerPairs: [UInt8: (Float, UInt32)]

    init(rank: UInt8, peerPairs: [UInt8: (Float, UInt32)]) {
        self.neighborRank = rank
        self.peerPairs = peerPairs
    }

    func sendFrame(header: WireFrameHeader, payload: UnsafeRawPointer?) throws {}

    func recvFrame(
        expectedType: WireMessageType,
        expectedSequenceID: UInt64,
        expectedDigestPrefix: UInt64,
        expectedLayer: UInt8,
        expectedHop: UInt8,
        expectedLength: UInt32,
        payloadBuffer: UnsafeMutableRawPointer,
        expectedSenderRank: UInt8?
    ) throws -> WireFrameHeader {
        let sourceRank: UInt8 = expectedHop == 0 ? neighborRank : 2
        let pair = peerPairs[sourceRank] ?? (.nan, UInt32.max)
        payloadBuffer.storeBytes(of: pair.0.bitPattern.littleEndian, toByteOffset: 0, as: UInt32.self)
        payloadBuffer.storeBytes(of: pair.1.littleEndian, toByteOffset: 4, as: UInt32.self)
        guard let sender = Rank(rawValue: expectedSenderRank ?? neighborRank) else {
            throw TransportError.invalidRank(neighborRank)
        }
        return WireFrameHeader(
            messageType: expectedType,
            senderRank: sender,
            hopIndex: expectedHop,
            layer: expectedLayer,
            payloadLength: expectedLength,
            sequenceID: expectedSequenceID,
            clusterDigestPrefix: expectedDigestPrefix
        )
    }

    func close() {}
}
