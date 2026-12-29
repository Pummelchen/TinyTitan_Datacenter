import Foundation
import TTDDv2
import XCTest

private final class FakeLookaheadDMA: V2LookaheadDMA, @unchecked Sendable {
    private(set) var requests: [V2NVMeReader.ReadRequest] = []
    private(set) var batchSizes: [Int] = []

    func performBatchLBASortedRead(_ requests: [V2NVMeReader.ReadRequest]) throws {
        batchSizes.append(requests.count)
        for request in requests {
            memset(request.destination, 0x5A, request.byteCount)
            self.requests.append(request)
        }
    }
}

final class V2LookaheadStreamerTests: XCTestCase {
    private func withGateLayer(
        _ body: (V2LookaheadGateLayer) throws -> Void
    ) throws {
        let weights = UnsafeMutablePointer<UInt16>.allocate(capacity: 512 * 3_072)
        weights.initialize(repeating: 0, count: 512 * 3_072)
        let bias = UnsafeMutablePointer<Float>.allocate(capacity: 512)
        bias.initialize(repeating: 0, count: 512)
        defer {
            weights.deinitialize(count: 512 * 3_072)
            weights.deallocate()
            bias.deinitialize(count: 512)
            bias.deallocate()
        }
        try body(V2LookaheadGateLayer(gateBF16: weights, routerBias: bias))
    }

    private static func projectDescending(_: UnsafePointer<UInt16>, _ rows: Int, _: V2LookaheadGateLayer, _ output: UnsafeMutablePointer<Float>) {
        for row in 0..<rows {
            for expert in 0..<512 {
                output[row * 512 + expert] = Float(512 - expert)
            }
        }
    }

    func testTargetMappingResidencyFilterAndTwoReaderPrefetch() throws {
        try withGateLayer { gate in
            let blocks = [3, 4, 5, 7]
            let cache = V2S3FIFOExpertCache(moeBlockIndices: blocks, hotExpertSlots: [])
            _ = try cache.insertColdMiss(
                blockIdx: 3, expertID: 0, sliceData: nil,
                epoch: 1, activeGPUEpoch: 1
            )
            let dma = FakeLookaheadDMA()
            let streamer = try V2LookaheadStreamer(
                moeBlockIndices: blocks,
                gateLayers: Array(repeating: gate, count: blocks.count),
                cache: cache, dma: dma, dmaWindowSlices: 2,
                project: Self.projectDescending
            )
            let hidden = [UInt16](repeating: 0x3F80, count: 3_072)
            let decision = try hidden.withUnsafeBufferPointer { hiddenBuffer in
                try streamer.planLookahead(
                    currentBlock: 0, hiddenSpineBF16: hiddenBuffer.baseAddress!, spineRowCount: 1
                )
            }
            XCTAssertEqual(decision.targetMoEOrdinal, 0)
            XCTAssertEqual(decision.predictedExpertIDs, Array(0...11))
            XCTAssertEqual(decision.coldExpertIDs, Array(1...11))

            _ = try hidden.withUnsafeBufferPointer { hiddenBuffer in
                try streamer.prefetch(
                    currentBlock: 0, hiddenSpineBF16: hiddenBuffer.baseAddress!, spineRowCount: 1,
                    epoch: 2, activeGPUEpoch: 2
                )
            }
            XCTAssertEqual(dma.requests.count, 11)
            XCTAssertEqual(dma.requests.first?.fileOffset, UInt64(1) * UInt64(Hobbit2D32Layout.sliceBytes))
            let after = try hidden.withUnsafeBufferPointer { hiddenBuffer in
                try streamer.planLookahead(
                    currentBlock: 0, hiddenSpineBF16: hiddenBuffer.baseAddress!, spineRowCount: 1
                )
            }
            XCTAssertTrue(after.coldExpertIDs.isEmpty)
            XCTAssertEqual(streamer.spineColdSkipsValue, 0)
        }
    }

    func testExactResolutionFetchesEverySpineExpertAndSkipsOnlyOffSpine() throws {
        try withGateLayer { gate in
            let cache = V2S3FIFOExpertCache(moeBlockIndices: [3], hotExpertSlots: [])
            _ = try cache.insertColdMiss(
                blockIdx: 3, expertID: 0, sliceData: nil,
                epoch: 1, activeGPUEpoch: 1
            )
            let dma = FakeLookaheadDMA()
            let streamer = try V2LookaheadStreamer(
                moeBlockIndices: [3], gateLayers: [gate], cache: cache,
                dma: dma, dmaWindowSlices: 2, project: Self.projectDescending
            )
            var ids = [UInt16](repeating: 0, count: 20)
            ids[0] = 20; ids[1] = 21
            ids[10] = 20; ids[11] = 22
            let spine: [UInt8] = [1, 0]
            let result = try ids.withUnsafeBufferPointer { idBuffer in
                try spine.withUnsafeBufferPointer { spineBuffer in
                    try streamer.resolveExactSlots(
                        blockIndex: 3, top10IDs: idBuffer.baseAddress!,
                        isPrimarySpine: spineBuffer.baseAddress!, rowCount: 2,
                        epoch: 3, activeGPUEpoch: 3
                    )
                }
            }
            XCTAssertNotEqual(result.descriptors[0].format, 0)
            XCTAssertNotEqual(result.descriptors[20].format, 0)
            XCTAssertNotEqual(result.descriptors[21].format, 0)
            XCTAssertEqual(result.descriptors[22].format, 0)
            XCTAssertEqual(result.spineColdSkips, 0)
            XCTAssertEqual(result.offSpineColdSkips, 1)
            XCTAssertEqual(result.coldDMAReads, 2)
            XCTAssertEqual(dma.batchSizes, [2])
            XCTAssertEqual(
                dma.requests.map(\.fileOffset),
                [UInt64(20) * UInt64(Hobbit2D32Layout.sliceBytes),
                 UInt64(21) * UInt64(Hobbit2D32Layout.sliceBytes)]
            )
        }
    }

    func testTransientPrefillScanBatchesColdSpineReadsWithoutEvictingMain() throws {
        try withGateLayer { gate in
            let cache = V2S3FIFOExpertCache(moeBlockIndices: [3], hotExpertSlots: [], profile: .shifted4160)
            XCTAssertEqual(cache.dynamicTier1SlotCapacity, 611)
            XCTAssertEqual(cache.tier2SlotCapacity, 959)
            _ = try cache.insertColdMiss(
                blockIdx: 3, expertID: 0, sliceData: nil,
                epoch: 1, activeGPUEpoch: 0
            )
            let dma = FakeLookaheadDMA()
            let streamer = try V2LookaheadStreamer(
                moeBlockIndices: [3], gateLayers: [gate], cache: cache,
                dma: dma, dmaWindowSlices: 4, project: Self.projectDescending
            )
            var ids = [UInt16](repeating: 0, count: 10)
            ids[0] = 40; ids[1] = 12; ids[2] = 28; ids[3] = 55; ids[4] = 9
            let spine: [UInt8] = [1]
            let result = try ids.withUnsafeBufferPointer { idBuffer in
                try spine.withUnsafeBufferPointer { spineBuffer in
                    try streamer.resolveExactSlots(
                        blockIndex: 3, top10IDs: idBuffer.baseAddress!,
                        isPrimarySpine: spineBuffer.baseAddress!, rowCount: 1,
                        epoch: 2, activeGPUEpoch: 1,
                        transientPrefillScan: true
                    )
                }
            }
            // 5 cold spine misses sorted by LBA (`9, 12, 28, 40, 55`) in `dmaWindowSlices=4` -> batchSizes `[4, 1]`!
            XCTAssertEqual(dma.batchSizes, [4, 1])
            XCTAssertEqual(
                dma.requests.map(\.fileOffset),
                [9, 12, 28, 40, 55].map { UInt64($0) * UInt64(Hobbit2D32Layout.sliceBytes) }
            )
            for exp in [9, 12, 28, 40, 55] {
                XCTAssertNotEqual(result.descriptors[exp].format, 0)
            }
            try cache.validateInvariants()
        }
    }

    func testSpineColdMissWithoutDMAIsFatalNotSkipped() throws {
        try withGateLayer { gate in
            let cache = V2S3FIFOExpertCache(moeBlockIndices: [3], hotExpertSlots: [])
            let streamer = try V2LookaheadStreamer(
                moeBlockIndices: [3], gateLayers: [gate], cache: cache,
                dma: nil, project: Self.projectDescending
            )
            var ids = [UInt16](repeating: 0, count: 10)
            ids[0] = 20
            let spine: [UInt8] = [1]
            XCTAssertThrowsError(try ids.withUnsafeBufferPointer { idBuffer in
                try spine.withUnsafeBufferPointer { spineBuffer in
                    try streamer.resolveExactSlots(
                        blockIndex: 3, top10IDs: idBuffer.baseAddress!,
                        isPrimarySpine: spineBuffer.baseAddress!, rowCount: 1,
                        epoch: 1, activeGPUEpoch: 1
                    )
                }
            })
            XCTAssertEqual(streamer.spineColdSkipsValue, 0)
        }
    }

    func testRealBNNSBF16ProjectionAndHardwareTimingPending() throws {
        let weights = UnsafeMutablePointer<UInt16>.allocate(capacity: 512 * 3_072)
        weights.initialize(repeating: 0, count: 512 * 3_072)
        let bias = UnsafeMutablePointer<Float>.allocate(capacity: 512)
        bias.initialize(repeating: 0, count: 512)
        bias[5] = 10
        defer {
            weights.deinitialize(count: 512 * 3_072)
            weights.deallocate()
            bias.deinitialize(count: 512)
            bias.deallocate()
        }
        let gate = V2LookaheadGateLayer(gateBF16: weights, routerBias: bias)
        let streamer = try V2LookaheadStreamer(
            moeBlockIndices: [3], gateLayers: [gate], cache: nil, dma: nil
        )
        let hidden = [UInt16](repeating: 0x3F80, count: 3_072)
        let decision = try hidden.withUnsafeBufferPointer { hiddenBuffer in
            try streamer.planLookahead(
                currentBlock: 0, hiddenSpineBF16: hiddenBuffer.baseAddress!, spineRowCount: 1
            )
        }
        XCTAssertTrue(decision.predictedExpertIDs.contains(5))
        V2Trace.emit([
            "task": "V2-M3.2",
            "amx_lookahead_us_per_layer": "PENDING",
            "nvme_concurrent_gib_s": "PENDING",
            "spine_cold_skips": "PENDING",
            "note": "BNNS correctness only; no hardware timing claim"
        ])
    }
}
