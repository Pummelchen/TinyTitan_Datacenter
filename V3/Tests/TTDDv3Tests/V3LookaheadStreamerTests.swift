import Foundation
import Metal
import MetalBackendV2
@testable import TTDDv3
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
            let expectedK = V2LookaheadStreamer.predictedExpertsPerRow
            XCTAssertEqual(decision.predictedExpertIDs, Array(0..<expectedK))
            XCTAssertEqual(decision.coldExpertIDs, Array(1..<expectedK))

            _ = try hidden.withUnsafeBufferPointer { hiddenBuffer in
                try streamer.prefetch(
                    currentBlock: 0, hiddenSpineBF16: hiddenBuffer.baseAddress!, spineRowCount: 1,
                    epoch: 2, activeGPUEpoch: 2
                )
            }
            XCTAssertEqual(dma.requests.count, expectedK - 1)
            XCTAssertEqual(
                dma.requests.first?.fileOffset,
                UInt64(1) * UInt64(V2Constants.hobbitSliceBytes)
            )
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
            if V3ExactMXFP4Runtime.enabled {
                // Exact all-MXFP4 mode resolves every tree row (`requireAllRows = true`).
                XCTAssertNotEqual(result.descriptors[22].format, 0)
                XCTAssertEqual(result.spineColdSkips, 0)
                XCTAssertEqual(result.offSpineColdSkips, 0)
                XCTAssertEqual(result.coldDMAReads, 3)
                XCTAssertEqual(dma.batchSizes, [2, 1])
                XCTAssertEqual(
                    dma.requests.map(\.fileOffset),
                    [20, 21, 22].map { UInt64($0) * UInt64(V2Constants.hobbitSliceBytes) }
                )
            } else {
                XCTAssertEqual(result.descriptors[22].format, 0)
                XCTAssertEqual(result.spineColdSkips, 0)
                XCTAssertEqual(result.offSpineColdSkips, 1)
                XCTAssertEqual(result.coldDMAReads, 2)
                XCTAssertEqual(dma.batchSizes, [2])
                XCTAssertEqual(
                    dma.requests.map(\.fileOffset),
                    [20, 21].map { UInt64($0) * UInt64(V2Constants.hobbitSliceBytes) }
                )
            }
            // V3-IDEA-21: in-place destination must be byte-identical to the full-array path for all top-10 experts.
            let dst = UnsafeMutablePointer<BimodalLatentMoEShaders.ExpertSlotDescriptor>.allocate(capacity: 512)
            defer { dst.deallocate() }
            for e in 0..<512 {
                dst[e] = BimodalLatentMoEShaders.ExpertSlotDescriptor(arenaByteOffset: 0xDEAD, format: 0xFFFF)
            }
            let inPlaceResult = try ids.withUnsafeBufferPointer { idBuffer in
                try spine.withUnsafeBufferPointer { spineBuffer in
                    try streamer.resolveExactSlots(
                        blockIndex: 3, top10IDs: idBuffer.baseAddress!,
                        isPrimarySpine: spineBuffer.baseAddress!, rowCount: 2,
                        epoch: 3, activeGPUEpoch: 3, destination: dst
                    )
                }
            }
            XCTAssertEqual(inPlaceResult.spineColdSkips, result.spineColdSkips)
            XCTAssertEqual(inPlaceResult.offSpineColdSkips, result.offSpineColdSkips)
            XCTAssertEqual(inPlaceResult.coldDMAReads, result.coldDMAReads)
            for e in Set(ids.map { Int($0) }) {
                XCTAssertEqual(dst[e], result.descriptors[e], "descriptor mismatch for expert \(e)")
            }
            XCTAssertEqual(dst[300].format, 0xFFFF, "non-top-10 slot must not be touched")
        }
    }

    func testTransientPrefillScanBatchesColdSpineReadsWithoutEvictingMain() throws {
        try withGateLayer { gate in
            let cache = V2S3FIFOExpertCache(moeBlockIndices: [3], hotExpertSlots: [], profile: .shifted4160)
            let profile = V2MemoryArena.ArenaProfile.shifted4160
            XCTAssertEqual(cache.dynamicTier1SlotCapacity, profile.adaptiveTier1HobbitSlots)
            XCTAssertEqual(cache.tier2SlotCapacity, profile.tier2PosixExpertSlots)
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
                [9, 12, 28, 40, 55].map { UInt64($0) * UInt64(V2Constants.hobbitSliceBytes) }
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
        guard ProcessInfo.processInfo.environment["TTDD_V2_HARDWARE"] == "1" else {
            V2Trace.emit([
                "task": "V2-M3.2",
                "amx_lookahead_us_per_layer": "PENDING",
                "nvme_concurrent_gib_s": "PENDING",
                "spine_cold_skips": "PENDING",
                "note": "BNNS correctness only; set TTDD_V2_HARDWARE=1 for hardware AMX+DMA gate"
            ])
            return
        }

        // Hardware Gate (`V2-M3.2`):
        // 1. Measure real `BNNS` BF16 `planLookahead` (`[4, 3072] x [512, 3072]^T`) on dedicated P-Core 2 (`<= 50.0 us/layer`).
        let resolved = try V2TestSupport.nodeDirectory()
        let moeBlocks = [3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37]
        let gates = Array(repeating: gate, count: moeBlocks.count)
        let tailURL = resolved.url.appendingPathComponent("experts_tail_v2.bin")
        let reader = try V2NVMeReader(fileURL: tailURL, bounceWindowSlices: 32)
        let cache = V2S3FIFOExpertCache(
            moeBlockIndices: moeBlocks,
            hotExpertSlots: resolved.manifest.hotExpertSlots
        )
        let hwStreamer = try V2LookaheadStreamer(
            moeBlockIndices: moeBlocks,
            gateLayers: gates,
            cache: cache,
            dma: reader,
            dmaWindowSlices: 32
        )

        let spine4 = [UInt16](repeating: 0x3C00, count: 4 * 3_072)
        nonisolated(unsafe) var amxUsPerLayer = 0.0
        let amxWorker = try V2ThreadTopology.spawnDedicatedPCoreWorker(
            name: "ttdd.v2.m32.amx",
            qos: QOS_CLASS_USER_INTERACTIVE,
            affinityTag: 2
        ) {
            spine4.withUnsafeBufferPointer { buf in
                for _ in 0..<8 {
                    _ = try? hwStreamer.planLookahead(currentBlock: 0, hiddenSpineBF16: buf.baseAddress!, spineRowCount: 4)
                }
                let iters = 200
                let t0 = V2Trace.continuousTimeMicroseconds()
                for i in 0..<iters {
                    _ = try? hwStreamer.planLookahead(currentBlock: i % 35, hiddenSpineBF16: buf.baseAddress!, spineRowCount: 4)
                }
                amxUsPerLayer = V2Trace.elapsedMicroseconds(since: t0) / Double(iters)
            }
        }
        amxWorker.join()

        // 2. Verify `10/10` exact spine cold-miss resolution (`spine_cold_skips == 0`) + measure concurrent 2-FD NVMe GiB/s under GPU load!
        var top10 = [UInt16](repeating: 0, count: 4 * 10)
        for m in 0..<4 {
            for k in 0..<10 {
                top10[m * 10 + k] = UInt16((400 + m * 13 + k) % 512)
            }
        }
        let spineFlags: [UInt8] = [1, 1, 0, 1]
        let exactRes = try top10.withUnsafeBufferPointer { idBuf in
            try spineFlags.withUnsafeBufferPointer { spBuf in
                try hwStreamer.resolveExactSlots(
                    blockIndex: 3,
                    top10IDs: idBuf.baseAddress!,
                    isPrimarySpine: spBuf.baseAddress!,
                    rowCount: 4,
                    epoch: 10,
                    activeGPUEpoch: 9
                )
            }
        }
        XCTAssertEqual(exactRes.spineColdSkips, 0)
        XCTAssertEqual(hwStreamer.spineColdSkipsValue, 0)

        // 3. Measure concurrent 2-reader `F_NOCACHE` NVMe GiB/s under active Metal 32 MiB copy pressure (`>= 1.15 GiB/s`).
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(device: device)
        let copyFn = try XCTUnwrap(shaderLib.library.makeFunction(name: "v2_copy_bandwidth_probe"))
        let copyPSO = try device.makeComputePipelineState(function: copyFn)
        let copyBytes = 32 * 1024 * 1024
        let srcBuf = try XCTUnwrap(device.makeBuffer(length: copyBytes, options: .storageModeShared))
        let dstBuf = try XCTUnwrap(device.makeBuffer(length: copyBytes, options: .storageModeShared))
        memset(srcBuf.contents(), 0x5A, copyBytes)

        final class StopFlag: @unchecked Sendable {
            private let lock = NSLock()
            private var done = false
            func stop() { lock.lock(); done = true; lock.unlock() }
            var isDone: Bool { lock.lock(); defer { lock.unlock() }; return done }
        }
        let flag = StopFlag()
        let gpuDone = DispatchSemaphore(value: 0)
        nonisolated(unsafe) let unsafeSrcBuf = srcBuf
        nonisolated(unsafe) let unsafeDstBuf = dstBuf
        DispatchQueue.global(qos: .userInitiated).async {
            var countVec4 = UInt32(copyBytes / 16)
            let tg = MTLSize(width: 256, height: 1, depth: 1)
            let grid = MTLSize(width: (Int(countVec4) + 255) / 256, height: 1, depth: 1)
            while !flag.isDone {
                guard let cb = queue.makeCommandBuffer(), let enc = cb.makeComputeCommandEncoder() else { break }
                enc.setComputePipelineState(copyPSO)
                enc.setBuffer(unsafeSrcBuf, offset: 0, index: 0)
                enc.setBuffer(unsafeDstBuf, offset: 0, index: 1)
                enc.setBytes(&countVec4, length: 4, index: 2)
                for _ in 0..<8 { enc.dispatchThreadgroups(grid, threadsPerThreadgroup: tg) }
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
            }
            gpuDone.signal()
        }

        let sliceCount = 1_024
        let sliceBytes = Hobbit2D32Layout.sliceBytes
        // Build clean LBA-sorted 32-slice windows across `1,024` slices (`544 MiB`)
        let tStart = V2Trace.continuousTimeMicroseconds()
        for win in stride(from: 0, to: sliceCount, by: 32) {
            let offsets = (0..<32).map { j -> UInt64 in
                let sl = ((win + j) * 11 + 7) % V2Constants.totalTargetExperts
                return UInt64(sl) * UInt64(sliceBytes)
            }.sorted()
            var reqs: [V2NVMeReader.ReadRequest] = []
            reqs.reserveCapacity(32)
            for (pos, off) in offsets.enumerated() {
                let bounce = (pos & 1) == 0 ? reader.bounceBuffer0! : reader.bounceBuffer1!
                reqs.append(
                    V2NVMeReader.ReadRequest(
                        fileOffset: off,
                        destination: bounce.advanced(by: (pos / 2) * sliceBytes),
                        byteCount: sliceBytes
                    )
                )
            }
            _ = try reader.readBatchLBASorted(reqs)
        }
        let elapsedSec = max(1e-6, V2Trace.elapsedMicroseconds(since: tStart) / 1_000_000.0)
        flag.stop()
        gpuDone.wait()
        let nvmeGiBs = (Double(sliceCount * sliceBytes) / (1024.0 * 1024.0 * 1024.0)) / elapsedSec

        V2Trace.emit([
            "task": "V2-M3.2",
            "rank": resolved.manifest.rank,
            "node": resolved.label,
            "amx_lookahead_us_per_layer": Double(String(format: "%.2f", amxUsPerLayer)) ?? amxUsPerLayer,
            "nvme_concurrent_gib_s": Double(String(format: "%.3f", nvmeGiBs)) ?? nvmeGiBs,
            "spine_cold_skips": hwStreamer.spineColdSkipsValue
        ])
        XCTAssertLessThanOrEqual(amxUsPerLayer, 50.0)
        XCTAssertGreaterThanOrEqual(nvmeGiBs, 1.15)
        XCTAssertEqual(hwStreamer.spineColdSkipsValue, 0)
    }

    func testInFlightPrefetchDemandJoinAvoidsDuplicateDMA() throws {
        try withGateLayer { gate in
            let sliceBytes = V2Constants.hobbitSliceBytes
            let t1 = UnsafeMutableRawPointer.allocate(byteCount: 4 * sliceBytes, alignment: V2Constants.pageSize)
            let t2 = UnsafeMutableRawPointer.allocate(byteCount: 8 * sliceBytes, alignment: V2Constants.pageSize)
            defer {
                t1.deallocate()
                t2.deallocate()
            }
            let cache = V2S3FIFOExpertCache(
                moeBlockIndices: [3],
                hotExpertSlots: [],
                arena: nil,
                profile: nil,
                testingDynamicTier1Base: t1,
                testingPosixTier2Base: t2,
                testingDynamicTier1Capacity: 4,
                testingTier2Capacity: 8
            )
            let reservation = try XCTUnwrap(
                cache.reservePrefetchT1(blockIdx: 3, expertID: 20, pinEpoch: 3, activeGPUEpoch: 3)
            )
            XCTAssertTrue(cache.isPrefetchInflight(blockIdx: 3, expertID: 20))
            let committed = DispatchSemaphore(value: 0)
            let reservationRef = reservation
            let cacheRef = cache
            DispatchQueue.global(qos: .userInitiated).async {
                usleep(20_000)
                cacheRef.commitPrefetchT1(reservationRef)
                committed.signal()
            }
            let dma = FakeLookaheadDMA()
            let streamer = try V2LookaheadStreamer(
                moeBlockIndices: [3], gateLayers: [gate], cache: cache,
                dma: dma, dmaWindowSlices: 2, project: Self.projectDescending
            )
            let ids = [UInt16](repeating: 20, count: 10)
            let spine: [UInt8] = [1]
            let resolved = try ids.withUnsafeBufferPointer { idBuffer in
                try spine.withUnsafeBufferPointer { spineBuffer in
                    try streamer.resolveExactSlots(
                        blockIndex: 3,
                        top10IDs: idBuffer.baseAddress!,
                        isPrimarySpine: spineBuffer.baseAddress!,
                        rowCount: 1,
                        epoch: 3,
                        activeGPUEpoch: 3
                    )
                }
            }
            XCTAssertEqual(committed.wait(timeout: .now() + 1), .success)
            XCTAssertNotEqual(resolved.descriptors[20].format, 0)
            XCTAssertEqual(resolved.coldDMAReads, 0)
            XCTAssertTrue(dma.requests.isEmpty, "demand join must not duplicate an in-flight prefetch read")
            XCTAssertFalse(cache.isPrefetchInflight(blockIdx: 3, expertID: 20))
        }
    }
}
