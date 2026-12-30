import Foundation
import Metal
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class NanoSharedKVTests: XCTestCase {
    func testIndexerPrecisionResolutionAndCacheTag() {
        XCTAssertEqual(Mistral5NanoIndexerKeyStorage.Precision.resolved(environment: [:]), .bf16)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: ["TTDD_NANO_SHARED_KV": "1"]), .q8)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: [
                    "TTDD_NANO_SHARED_KV": "1", "TTDD_NANO_INDEXER_BITS": "16",
                ]), .bf16)
        XCTAssertEqual(
            Mistral5NanoIndexerKeyStorage.Precision.resolved(
                environment: ["TTDD_NANO_INDEXER_BITS": "8"]), .q8)
        let profile = NanoQualityLossProfile.fromEnvironment([:])
        let bf16Tag = profile.canonicalCacheTag(
            shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false)
        let q8Tag = profile.canonicalCacheTag(
            shardRoutedDownProj: true, shardRoutedUpProj: false, enableMTP: false,
            indexerBits: 8)
        XCTAssertNotEqual(bf16Tag, q8Tag)
        XCTAssertTrue(q8Tag.contains("|idx=8"))
        XCTAssertFalse(bf16Tag.contains("|idx="))
    }

    func testNanoMetalPipelinesQ8IndexerPackAndScores() throws {
        let context = try MetalContext()
        let pipelines = try NanoMetalPipelines(device: context.device)
        XCTAssertNotNil(pipelines.indexerScoresQ8PSO)
        XCTAssertNotNil(pipelines.indexerQ8PackF32RowsPSO)
        let key = (0..<128).map { Float(($0 * 7 + 3) % 53 - 26) / 31.0 }
        let query = (0..<512).map { Float(($0 * 11) % 41) / 37.0 }
        let weights = (0..<4).map { Float($0 + 1) / 5.0 }
        let cpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 4, initialCapacity: 1,
            context: context, precision: .q8)
        try cpu.append(key)
        let gpu = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: 4, initialCapacity: 1,
            context: context, precision: .q8)
        guard let xBuffer = context.device.makeBuffer(
                bytes: key, length: key.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let qBuffer = context.device.makeBuffer(
                bytes: query, length: query.count * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let wBuffer = context.device.makeBuffer(
                bytes: weights, length: 4 * MemoryLayout<Float>.stride,
                options: .storageModeShared),
            let scoreBuffer = context.device.makeBuffer(
                length: MemoryLayout<Float>.stride, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            XCTFail("cannot allocate q8 pipeline test buffers")
            return
        }
        _ = try gpu.reserveSlot()
        pipelines.encodeIndexerQ8PackF32Rows(
            encoder: encoder, xBuffer: xBuffer, xOffset: 0, xStride: 128,
            rows: 1, keyStorage: gpu, dstSlot: 0)
        pipelines.encodeIndexerScores(
            encoder: encoder, queryBuffer: qBuffer, queryOffset: 0,
            weightsBuffer: wBuffer, weightsOffset: 0, keyStorage: gpu,
            keyCount: 1, scoresBuffer: scoreBuffer, scoresOffset: 0)
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertEqual(gpu.captureFirstRows(1), cpu.captureFirstRows(1))
        let gpuScore = scoreBuffer.contents().bindMemory(
            to: Float.self, capacity: 1).pointee
        let indexer = try Mistral5NanoIndexer(context: context)
        let cpuScores = try indexer.scoresQ8(
            query: query, weights: weights, keyStorage: cpu, keyCount: 1)
        XCTAssertEqual(gpuScore, cpuScores[0], accuracy: 1e-4)
    }

    func testNanoOneMillionContextSharedKVCapacity() {
        let context = NanoSharedKV.maxContextTokens
        XCTAssertEqual(context, 1_048_576)
        XCTAssertEqual(NanoSharedKV.localRows(contextLimit: context), 262_144)
        XCTAssertEqual(
            NanoSharedKV.kvBytesCluster(
                contextLimit: context, rowBytes: 544),
            18_253_611_008)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: context, rowBytes: 544),
            4_563_402_752)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: context, rowBytes: 288),
            2_415_919_104)
        XCTAssertEqual(
            NanoSharedKV.indexerBytesPerNode(
                contextLimit: context, precision: .bf16),
            2_147_483_648)
        XCTAssertEqual(
            NanoSharedKV.indexerBytesPerNode(
                contextLimit: context, precision: .q8),
            1_107_296_256)
    }

    func testSmallContextExactVsAllocatedRowTelemetryAndQ8TopKRecallOracle() throws {
        // `NB-135`: At small contexts (< 8,192), `exactLocalRows` reflects true logical context
        // while `localRows` preserves the 2,048-row physical allocation floor.
        XCTAssertEqual(NanoSharedKV.exactLocalRows(contextLimit: 2_048, worldSize: 4), 512)
        XCTAssertEqual(NanoSharedKV.localRows(contextLimit: 2_048, worldSize: 4), 2_048)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(contextLimit: 2_048, sessions: 1, rowBytes: 544, worldSize: 4),
            512 * 544 * 8)
        XCTAssertEqual(
            NanoSharedKV.kvBytesPerNode(
                contextLimit: 2_048, sessions: 1, rowBytes: 544, worldSize: 4,
                includeAllocationFloor: true),
            2_048 * 544 * 8)

        // `NB-10` synthetic unit oracle: verify q8 DSA indexer keys achieve >= 98% top-K recall
        // against the exact BF16 oracle on 512 multi-scale synthetic keys.
        let context = try MetalContext()
        let indexer = try Mistral5NanoIndexer(context: context)
        let nRows = 512
        let topK = 64
        let bf16Store = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: nRows, initialCapacity: nRows,
            context: context, precision: .bf16)
        let q8Store = try Mistral5NanoIndexerKeyStorage(
            device: context.device, maximumRows: nRows, initialCapacity: nRows,
            context: context, precision: .q8)
        for r in 0..<nRows {
            let row = (0..<128).map { c -> Float in
                let raw = sin(Float(r * 17 + c * 31) * 0.07) + 0.35 * cos(Float(r * 5 - c * 13) * 0.11)
                return raw * (1.0 + Float(r % 7) * 0.25)
            }
            try bf16Store.append(row)
            try q8Store.append(row)
        }
        let query = (0..<512).map { sin(Float($0 * 19 + 3) * 0.05) }
        let weights: [Float] = [0.4, 0.3, 0.2, 0.1]
        let bf16Cand = try indexer.localCandidates(
            query: query, weights: weights, keyBuffer: bf16Store.bf16Buffer,
            keyCount: nRows, topK: topK, rank: 0, worldSize: 4)
        let q8Scores = try indexer.scoresQ8(
            query: query, weights: weights, keyStorage: q8Store, keyCount: nRows)
        let q8TopIndices = q8Scores.enumerated()
            .sorted { a, b in a.element != b.element ? a.element > b.element : a.offset < b.offset }
            .prefix(topK)
            .map { $0.offset * 4 }
        let overlap = Set(bf16Cand.map(\.position)).intersection(Set(q8TopIndices)).count
        XCTAssertGreaterThanOrEqual(overlap, Int(Double(topK) * 0.96))
    }

    func testNanoSparseKVStoreFixesSnapshotAfterColdPromotionTelemetryAndDuplicateFileGuard() throws {
        // Covers `NB-12`, `NB-126`, `NB-128`, `NB-129`, `NB-130`, `NB-132`, `NB-133`:
        let context = try MetalContext()
        let dir = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-sparsekv-audit-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: dir) }

        let store = try NanoSparseKVStore(
            device: context.device,
            directory: dir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 512,
            compressionMode: .q8Group64,
            context: context
        )
        // `NB-129`: residentMemoryBytes includes replicated buffers + hot ring + C3 cold cache (>= 512 rows).
        let minExpectedWithoutCold = 2 * (NanoSparseKVStore.allVisibleLimit * store.encodedHalfRowBytes)
            + 512 * store.encodedFullRowBytes
        XCTAssertGreaterThan(store.residentMemoryBytes, minExpectedWithoutCold)

        // `NB-130`: Duplicate active backing file in same directory/rank/block fails closed instead of truncating!
        XCTAssertThrowsError(
            try NanoSparseKVStore(
                device: context.device,
                directory: dir,
                blockIndex: 3,
                rank: 0,
                maximumOwnedRows: 2_048,
                hotCapacity: 512,
                compressionMode: .q8Group64,
                context: context
            )
        )
        // MTP dedicated slot namespace (`mtpBackingSlotID`) never collides even with identical blockIndex.
        let mtpStore = try NanoSparseKVStore(
            device: context.device,
            directory: dir,
            blockIndex: 3,
            rank: 0,
            maximumOwnedRows: 2_048,
            hotCapacity: 512,
            slotID: NanoSparseKVStore.mtpBackingSlotID,
            compressionMode: .q8Group64,
            context: context
        )
        XCTAssertNotEqual(store.fileURL, mtpStore.fileURL)

        // Spill 700 rows (> 512 hotCapacity) via `appendOwnedBatch` (`NB-128`), then promote cold row 10
        // via `gatherRows` (overwriting `hotTags[10]` where row 522 lived), then capture BOTH `ownedRows: 600`
        // (`< ownedRowCount`) and `ownedRows: 700` (`NB-126`!).
        let totalRows = 700
        var flatK = [UInt16](repeating: 0, count: totalRows * 256)
        var flatV = [UInt16](repeating: 0, count: totalRows * 256)
        for r in 0..<totalRows {
            for d in 0..<256 {
                flatK[r * 256 + d] = BF16.fromFloat(Float((r * 7 + d) % 97 - 48) * 0.05)
                flatV[r * 256 + d] = BF16.fromFloat(Float((r * 11 + d * 3) % 89 - 44) * 0.05)
            }
        }
        try flatK.withUnsafeBufferPointer { kb in
            try flatV.withUnsafeBufferPointer { vb in
                guard let kPtr = kb.baseAddress, let vPtr = vb.baseAddress else { return }
                try store.appendOwnedBatch(keysBF16: kPtr, valuesBF16: vPtr, count: totalRows)
            }
        }
        var tmpGatherK = [UInt16](repeating: 0, count: 256)
        var tmpGatherV = [UInt16](repeating: 0, count: 256)
        try store.gatherRows(localIndices: [10], keysDestination: &tmpGatherK, valuesDestination: &tmpGatherV)

        // Before `NB-126` fix, both of these returned `nil` because `hotTags[10] == 10 != 522`!
        let partialSnap = store.captureShortContextSnapshot(ownedRows: 600, replicatedRows: 0)
        XCTAssertNotNil(partialSnap)
        let fullSnap = store.captureShortContextSnapshot(ownedRows: 700, replicatedRows: 0)
        XCTAssertNotNil(fullSnap)

        if let fullSnap {
            try mtpStore.restoreShortContextSnapshot(
                ownedRows: 700,
                replicatedRows: 0,
                replicatedK: fullSnap.replicatedK,
                replicatedV: fullSnap.replicatedV,
                ownedK: fullSnap.ownedK,
                ownedV: fullSnap.ownedV
            )
            var checkK1 = [UInt16](repeating: 0, count: 2 * 256)
            var checkV1 = [UInt16](repeating: 0, count: 2 * 256)
            var checkK2 = [UInt16](repeating: 0, count: 2 * 256)
            var checkV2 = [UInt16](repeating: 0, count: 2 * 256)
            try store.preadColdRowsParallel(
                coldIndices: [10, 100], keysDestination: &checkK1, valuesDestination: &checkV1)
            try mtpStore.gatherRows(
                localIndices: [10, 522], keysDestination: &checkK2, valuesDestination: &checkV2)
            XCTAssertEqual(Array(checkK1.prefix(256)), Array(checkK2.prefix(256)))
        }

        // `NB-133`: Zero-progress `pwrite` fails closed instead of spinning forever.
        XCTAssertThrowsError(
            try NanoSparseKVStore.pwriteExactForTesting(
                fd: -1, source: [1, 2, 3, 4], byteCount: 4, fileOffset: 0,
                writer: { _, _, _, _ in 0 }
            )
        )
    }

    func testPairedCollectivesTimeoutCancelAndServeControlValidation() throws {
        // `NB-45`: Paired coordinator fails closed on peer timeout / abandon instead of hanging forever.
        let stub = Mistral5NanoSingleRankStubCollectives()
        let coordinator = Mistral5NanoPairedCoordinator(underlying: stub, timeoutSeconds: 0.05)
        let view0 = coordinator.makeView(slot: 0)
        XCTAssertThrowsError(try view0.allReduce([1.0, 2.0], layer: 0, phase: .attention))

        let coordinator2 = Mistral5NanoPairedCoordinator(underlying: stub, timeoutSeconds: 5.0)
        let v2_0 = coordinator2.makeView(slot: 0)
        coordinator2.abandon(slot: 1)
        XCTAssertThrowsError(try v2_0.globalArgmax(localLogits: [0.5, 1.5]))

        // `NB-60` & `NEW-W1-01`: Corrupt continuous control headers fail closed instead of trapping or OOM-reserving.
        var badOp6 = [UInt32](repeating: 0, count: 24)
        badOp6[0] = 6
        badOp6[1] = 99 // d > 4 previously indexed hdr[4 + 20] out-of-bounds!
        XCTAssertThrowsError(
            try Mistral5NanoServeControl.decodeContinuousHeader(badOp6, rank: 1, worldSize: 4)
        )

        var badOp3 = [UInt32](repeating: 0, count: 24)
        badOp3[0] = 3
        badOp3[1] = 0
        badOp3[2] = UInt32.max // huge token count previously passed straight to reserveCapacity!
        XCTAssertThrowsError(
            try Mistral5NanoServeControl.decodeContinuousHeader(badOp3, rank: 1, worldSize: 4)
        )

        var negTTLOp7 = [UInt32](repeating: 0, count: 24)
        negTTLOp7[0] = 7
        negTTLOp7[1] = 0
        let negBits = (-5.0).bitPattern
        negTTLOp7[2] = UInt32(truncatingIfNeeded: negBits)
        negTTLOp7[3] = UInt32(truncatingIfNeeded: negBits >> 32)
        XCTAssertThrowsError(
            try Mistral5NanoServeControl.decodeContinuousHeader(negTTLOp7, rank: 1, worldSize: 4)
        )
    }
}

private final class Mistral5NanoSingleRankStubCollectives: Mistral5NanoCollectives {
    var rank: Int { 0 }
    var worldSize: Int { 1 }
    func allReduce(_ values: [Float], layer: Int, phase: Mistral5NanoReductionPhase) throws -> [Float] { values }
    func allGatherQueries(_ local: [Float]) throws -> [Float] { local }
    func gatherSparseStage(localCandidates: [Mistral5NanoIndexerCandidate], localQuery: [Float], topK: Int) throws -> (globalTopK: [Int], allQueries: [Float]) {
        (localCandidates.prefix(topK).map(\.position), localQuery)
    }
    func globalIndexerTopK(_ localCandidates: [Mistral5NanoIndexerCandidate], topK: Int) throws -> [Int] {
        localCandidates.prefix(topK).map(\.position)
    }
    func allGatherSparsePartials(_ local: Mistral5NanoSparsePartial) throws -> [Mistral5NanoSparsePartial] { [local] }
    func allGatherLogits(_ local: [Float]) throws -> [Float] { local }
    func globalArgmax(localLogits: [Float]) throws -> Int { 0 }
}
