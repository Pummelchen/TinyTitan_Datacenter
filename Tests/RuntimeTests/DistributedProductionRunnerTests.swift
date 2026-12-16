import Foundation
import XCTest
import Core
import Packer
import Package
import MetalBackend
@testable import Runtime

final class DistributedProductionRunnerTests: XCTestCase {
    func testFullScaleRunnerCheckpointHasSingleBoundedBackendState() throws {
        let fixture = try DistributedBackendFixture(configuration: .fullScale)
        let configuration = fixture.configuration
        let backend = try fixture.makeBackend(cacheCapacity: 2240)
        // KV8 is growable: the state allocates the initial window and grows on
        // demand up to maxSeqLen, so the checkpoint carries the initial size.
        let initialSeq = min(configuration.maxSeqLen, 1024)
        XCTAssertEqual(
            backend.state.qsaKCache[0].length,
            initialSeq * configuration.qsaLocalKVHeads * configuration.qsaHeadDim)
        XCTAssertEqual(
            backend.additionalState.qsaPooledIndexKeys[0].length,
            max(1, initialSeq / configuration.indexerCompressRatio)
                * configuration.indexerHeadDim * 2)
        let transport = SyntheticRunnerTransport()
        let runnerBackend = DistributedProductionRunnerBackend(backend: backend, transport: transport)
        let executor = DistributedLayerExecutor(
            rank: backend.rank, backend: backend, allReduce: transport, cacheCapacity: 2240
        )
        let runner = try DistributedModelRunner(layerExecutor: executor, backend: runnerBackend)

        let checkpoint = try runner.checkpoint()
        let total = checkpoint.backendState.count + checkpoint.layerExecutorState.count

        print("FULL_SCALE_RUNNER_CHECKPOINT_BYTES \(total)")
        XCTAssertLessThanOrEqual(total, 512 * 1024 * 1024)
    }

    func testCheckpointCacheDirectoryIsCanonicalAcrossProcesses() throws {
        let cache = SynchronizedGlobalExpertCache(capacity: 4)
        for expert: UInt16 in [17, 3, 5] {
            _ = cache.access(ExpertKey(layer: 2, expert: expert))
        }
        let bytes = try CanonicalJSON.encode(cache.captureFullState())
        let object = try XCTUnwrap(JSONSerialization.jsonObject(with: bytes) as? [String: Any])
        let entries = try XCTUnwrap(object["keyToSlot"] as? [[String: Any]])
        let ordered = try entries.map { entry in
            try XCTUnwrap((entry["key"] as? [String: Any])?["expert"] as? Int)
        }
        XCTAssertEqual(ordered, [3, 5, 17])
        let golden = #"{"capacity":4,"freeSlots":[3],"hits":0,"keyToSlot":[{"key":{"expert":3,"layer":2},"slot":1},{"key":{"expert":5,"layer":2},"slot":2},{"key":{"expert":17,"layer":2},"slot":0}],"lruOrder":[0,1,2],"misses":3,"slotToKey":[{"expert":17,"layer":2},{"expert":3,"layer":2},{"expert":5,"layer":2},null]}"#
        XCTAssertEqual(String(decoding: bytes, as: UTF8.self), golden)
        XCTAssertEqual(
            Core.Digest.sha256(bytes).hex,
            "6dec55e09d63c617317c11d8db439495b57a506cf1f66f57d3192c83955117e8")
        let decoded = try JSONDecoder().decode(
            SynchronizedGlobalExpertCacheState.self, from: Data(golden.utf8))
        XCTAssertEqual(decoded, cache.captureFullState())
        XCTAssertEqual(try CanonicalJSON.encode(decoded), Data(golden.utf8))
    }

    func testBatchAndScalarPrefillUseTheCheckpointedExpertCache() throws {
        // Keep the production wiring assertion: the batch executor shares the layer
        // executor's checkpointed expert cache.
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let backend = try fixture.makeBackend(cacheCapacity: 32)
        let transport = SyntheticRunnerTransport()
        let executor = DistributedLayerExecutor(
            rank: backend.rank, backend: backend, allReduce: transport, cacheCapacity: 32)
        let runner = try DistributedModelRunner(
            backend: backend, transport: transport, layerExecutor: executor)
        let batch = try XCTUnwrap(runner.batchExecutor)
        XCTAssertTrue(batch.cache === executor.cache)

        // Two-token chunk: the runner must select the batch prefill path.
        let batched = try makePrefillHarness(chunkSize: 2)
        let batchInitial = try batched.runner.checkpoint()
        let batchResults = try batched.runner.prefill(tokens: [1, 2])
        XCTAssertEqual(batchResults.map(\.outputToken), [0, 0])
        XCTAssertEqual(batched.runner.nextPosition, 2)
        XCTAssertEqual(batched.batch.calls, 48)
        XCTAssertEqual(batched.batch.batchSizes, Array(repeating: 2, count: 48))
        XCTAssertEqual(batched.cache.misses, 480)
        XCTAssertEqual(batched.cache.hits, 480)
        let batchCheckpoint = try batched.runner.checkpoint()
        XCTAssertNotEqual(batchCheckpoint.layerExecutorState, batchInitial.layerExecutorState)
        try batched.runner.restore(batchInitial)
        XCTAssertEqual(batched.runner.nextPosition, 0)
        XCTAssertEqual(batched.cache.misses, 0)
        XCTAssertEqual(batched.cache.hits, 0)
        XCTAssertFalse(
            batched.cache.reserve(plan: try RoutePlan(layer: 0, expertIDs: [0])).lookups[0].isHit)

        // One-token chunks: the runner must select the scalar prefill path even when
        // a batch implementation is available.
        let scalar = try makePrefillHarness(chunkSize: 1)
        let scalarInitial = try scalar.runner.checkpoint()
        let scalarResults = try scalar.runner.prefill(tokens: [1, 2])
        XCTAssertEqual(scalarResults.map(\.outputToken), [0, 0])
        XCTAssertEqual(scalar.runner.nextPosition, 2)
        XCTAssertEqual(scalar.batch.calls, 0)
        XCTAssertEqual(scalar.cache.misses, 480)
        XCTAssertEqual(scalar.cache.hits, 480)
        let scalarCheckpoint = try scalar.runner.checkpoint()
        XCTAssertNotEqual(scalarCheckpoint.layerExecutorState, scalarInitial.layerExecutorState)
        try scalar.runner.restore(scalarInitial)
        XCTAssertEqual(scalar.runner.nextPosition, 0)
        XCTAssertEqual(scalar.cache.misses, 0)
        XCTAssertEqual(scalar.cache.hits, 0)
    }

    func testCheckpointRejectsForeignRankSetAtSamePositionAndMissingCertificate() throws {
        let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
        let transport = SyntheticRunnerTransport()
        let runnerBackend = DistributedProductionRunnerBackend(backend: backend, transport: transport)
        let executor = DistributedLayerExecutor(rank: backend.rank, backend: backend, allReduce: transport, cacheCapacity: 32)
        let runner = try DistributedModelRunner(layerExecutor: executor, backend: runnerBackend)
        var saved = try runner.checkpoint()
        XCTAssertNotNil(saved.clusterCheckpointID)
        XCTAssertEqual(try runnerBackend.agreeCheckpoint(saved, restoring: true), saved.clusterCheckpointID)

        // Another rank supplies different state bytes from the same position.
        var calls = 0
        transport.modifyGather = { digests in
            calls += 1
            var result = digests
            if calls == 1 { result[2] = .sha256(Data([42])) }
            return result
        }
        XCTAssertThrowsError(try runnerBackend.agreeCheckpoint(saved, restoring: true)) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .checkpointSetMismatch)
        }
        XCTAssertEqual(calls, 2)
        calls = 0
        transport.modifyGather = { digests in
            calls += 1
            var result = digests
            if calls == 2 { result[1] = .sha256(Data([17])) }
            return result
        }
        XCTAssertThrowsError(try runner.restore(saved)) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .checkpointSetMismatch)
        }
        XCTAssertEqual(runner.phase, .aborted)
        XCTAssertEqual(transport.abortCount, 1)
        transport.modifyGather = nil
        saved.clusterCheckpointID = nil
        XCTAssertThrowsError(try runnerBackend.agreeCheckpoint(saved, restoring: true)) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .checkpointSetMismatch)
        }
    }

    func testProductionRestoreRejectsEveryMissingDescriptorField() throws {
        let fields = ["rank", "cluster", "model", "package", "position", "cache"]
        for component in ["backend", "layer"] {
            for missingField in fields {
                let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
                let transport = SyntheticRunnerTransport()
                let runnerBackend = DistributedProductionRunnerBackend(backend: backend, transport: transport)
                let executor = DistributedLayerExecutor(
                    rank: backend.rank, backend: backend, allReduce: transport, cacheCapacity: 32
                )
                let runner = try DistributedModelRunner(
                    layerExecutor: executor, backend: runnerBackend
                )
                let saved = try runner.checkpoint()
                let descriptor =
                    component == "backend"
                    ? saved.backendDescriptor : saved.layerDescriptor
                let incomplete = DistributedCheckpointDescriptor(
                    rank: missingField == "rank" ? nil : descriptor.rank,
                    clusterIdentity: missingField == "cluster" ? nil : descriptor.clusterIdentity,
                    modelIdentity: missingField == "model" ? nil : descriptor.modelIdentity,
                    packageIdentity: missingField == "package" ? nil : descriptor.packageIdentity,
                    position: missingField == "position" ? nil : descriptor.position,
                    cacheCapacity: missingField == "cache" ? nil : descriptor.cacheCapacity
                )
                var imported = DistributedModelCheckpoint(
                    configuration: saved.configuration,
                    residual: saved.residual,
                    nextPosition: saved.nextPosition,
                    lastOutputToken: saved.lastOutputToken,
                    phase: saved.phase,
                    backendState: saved.backendState,
                    layerExecutorState: saved.layerExecutorState,
                    schemaVersion: saved.schemaVersion,
                    backendDescriptor: component == "backend" ? incomplete : saved.backendDescriptor,
                    layerDescriptor: component == "layer" ? incomplete : saved.layerDescriptor
                )
                imported.clusterCheckpointID = try runnerBackend.agreeCheckpoint(
                    imported, restoring: false
                )

                XCTAssertThrowsError(
                    try runner.restore(imported),
                    "\(component) \(missingField)"
                ) { error in
                    XCTAssertEqual(
                        error as? DistributedModelRunnerError, .incompatibleCheckpoint,
                        "\(component) \(missingField)"
                    )
                }
            }
        }
    }

    func testCheckpointRejectsBackendPositionHistoryMismatch() throws {
        let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
        let runnerBackend = DistributedProductionRunnerBackend(
            backend: backend, transport: SyntheticRunnerTransport()
        )
        var object = try XCTUnwrap(
            PropertyListSerialization.propertyList(
                from: runnerBackend.captureFullState(), options: [], format: nil
            ) as? [String: Any])
        backend.state.currentPosition = 1
        object["backendState"] = try backend.captureFullState()
        let malformed = try PropertyListSerialization.data(
            fromPropertyList: object, format: .binary, options: 0
        )

        XCTAssertThrowsError(try runnerBackend.validateFullState(malformed))
    }

    func testProductionEmbeddingReadsOwnerRowAndBroadcastsFP32() throws {
        let configuration = DistributedModelRunConfiguration(
            maxContextLength: 16, prefillChunkSize: 2, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        )
        let ownerFixture = try DistributedBackendFixture(configuration: .parity, rank: 1)
        let tiles = DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 91)
        try ownerFixture.addQ8(
            named: "model.language_model.embed_tokens.weight", rows: 1, columns: 64,
            tiles: tiles, shape: [8, 64], logicalRange: (3, 1)
        )
        let ownerTransport = SyntheticRunnerTransport()
        let ownerBackend = try DistributedProductionRunnerBackend(
            backend: ownerFixture.makeBackend(), transport: ownerTransport,
            configuration: configuration
        )
        let expectedRow = (0..<64).map { column -> Float16 in
            let group = column / 64
            let base = group * 68
            let scale = DistributedBackendFixture.bf16(tiles, base + 64)
            let bias = DistributedBackendFixture.bf16(tiles, base + 66)
            return Float16(Float(tiles[base + column % 64]) * scale + bias)
        }
        let ownerOutput = try ownerBackend.embedding(token: 3)
        XCTAssertEqual(ownerTransport.broadcastRoots, [Rank.one])
        XCTAssertEqual(ownerTransport.broadcastFP16Inputs, [expectedRow])
        XCTAssertEqual(ownerOutput, (0..<4).flatMap { _ in expectedRow })

        // A non-owner rank has no local row; the broadcast must install the owner
        // payload, not leave the zero-filled local buffer in place.
        let receiverFixture = try DistributedBackendFixture(configuration: .parity, rank: 0)
        let receiverTransport = SyntheticRunnerTransport()
        let receiverRow = (0..<64).map { Float16(Float($0 + 1) * 0.015625) }
        receiverTransport.broadcastFP16Source = receiverRow
        let receiverBackend = try DistributedProductionRunnerBackend(
            backend: receiverFixture.makeBackend(), transport: receiverTransport,
            configuration: configuration
        )
        let receiverOutput = try receiverBackend.embedding(token: 3)
        XCTAssertEqual(receiverTransport.broadcastRoots, [Rank.one])
        XCTAssertEqual(
            receiverTransport.broadcastFP16Inputs,
            [[Float16](repeating: 0, count: 64)])
        XCTAssertEqual(receiverOutput, (0..<4).flatMap { _ in receiverRow })
    }

    func testProductionPLEUsesPreviousTokenHistoryAcrossSteps() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.1.ple"
        try fixture.addQ8(
            named: prefix + ".key_proj.weight", rows: 256, columns: 2560,
            tiles: DistributedBackendFixture.q8(rows: 256, columns: 2560, seed: 51)
        )
        try fixture.addQ8(
            named: prefix + ".value_proj.weight", rows: 64, columns: 2560,
            tiles: DistributedBackendFixture.q8(rows: 64, columns: 2560, seed: 52)
        )
        let norm = (0..<256).map { BF16.fromFloat(0.75 + Float($0 % 7) * 0.03) }
        for name in ["norm_key", "norm_query", "norm_conv"] {
            try fixture.addBF16(named: prefix + "." + name, shape: [256], values: norm)
        }
        try fixture.addBF16(
            named: prefix + ".conv1d", shape: [256, 4],
            values: (0..<1024).map { BF16.fromFloat($0 % 4 == 3 ? 0.2 : 0.01) }
        )
        var table = [[Float16]]()
        for head in 0..<16 {
            let rows: [Float16] = (0..<8).flatMap { row in
                (0..<160).map { Float16(Float(head * 8 + row) * 0.001 + Float($0 % 5) * 0.0001) }
            }
            table.append(rows)
            if head < 4 {
                try fixture.addRaw(
                    named: "ngram_table", shape: [128, 160],
                    data: rows.withUnsafeBytes { Data($0) }, logicalRange: (UInt64(head * 8), 8)
                )
            }
        }
        let transport = SyntheticRunnerTransport()
        let backend = try DistributedProductionRunnerBackend(
            backend: fixture.makeBackend(), transport: transport,
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 16, prefillChunkSize: 2, vocabularySize: 8,
                stoppingTokenIDs: [6, 7]
            )
        )
        let residual = [Float16](repeating: 0.1, count: 256)

        _ = try backend.applyPLE(token: 2, position: 0, residual: residual)
        _ = try backend.applyPLE(token: 3, position: 1, residual: residual)

        let expected = [([], 2), ([2], 3)].map { previous, token in
            DistributedBackendFixture.pleRows(
                token: token, previous: previous, constants: fixture.configuration.pleConstants
            )[0..<4].flatMap { row in
                Array(table[row / 8][(row % 8) * 160..<(row % 8 + 1) * 160])
            }
        }
        XCTAssertEqual(transport.gatherInputs, expected)
    }

    func testProductionFinalDecisionUsesFinalHCAndShardedGlobalArgmax() throws {
        let fixture = try DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.hyper_connection_mixer"
        let wide = 256
        let norm = (0..<wide).map { BF16.fromFloat(0.8 + Float($0 % 5) * 0.02) }
        let down = DistributedBackendFixture.q8(rows: 64, columns: wide, seed: 101)
        let up = DistributedBackendFixture.q8(rows: wide, columns: 64, seed: 102)
        let lmHead = DistributedBackendFixture.q8(rows: 2, columns: 64, seed: 103)
        try fixture.addBF16(named: prefix + ".hc_norm", shape: [UInt64(wide)], values: norm)
        try fixture.addQ8(
            named: prefix + ".input_mix_weight_down.weight", rows: 64, columns: wide,
            tiles: down
        )
        try fixture.addQ8(
            named: prefix + ".input_mix_weight_up.weight", rows: wide, columns: 64,
            tiles: up
        )
        try fixture.addQ8(
            named: "lm_head.weight", rows: 2, columns: 64,
            tiles: lmHead, shape: [8, 64], logicalRange: (0, 2)
        )
        let residual = (0..<wide).map { Float16((Float($0 % 11) - 5) * 0.02) }
        let expectedNormalized = DistributedBackendFixture.groupedNorm(
            residual.map(Float.init), gamma: norm, dim: 64)
        let low = DistributedBackendFixture.q8Project(
            down, rows: 64, columns: wide, input: expectedNormalized)
        let activated = low.map { value -> Float in
            let scaled = Float(Float16(value / 4))
            return Float(Float16(scaled / (1 + exp(-scaled))))
        }
        let mixed = DistributedBackendFixture.q8Project(
            up, rows: wide, columns: 64, input: activated)
        var expectedHidden = [Float](repeating: 0, count: 64)
        for stream in 0..<4 {
            for column in 0..<64 {
                let index = stream * 64 + column
                let gate = Float(Float16(1 / (1 + exp(-mixed[index]))))
                expectedHidden[column] += gate * expectedNormalized[index] / 4
            }
        }
        expectedHidden = expectedHidden.map { Float(Float16($0)) }
        let expectedLogits = DistributedBackendFixture.q8Project(
            lmHead, rows: 2, columns: 64, input: expectedHidden)
        var expectedLocalToken = 0
        for index in expectedLogits.indices where expectedLogits[index] > expectedLogits[expectedLocalToken] {
            expectedLocalToken = index
        }
        let transport = SyntheticRunnerTransport()
        let peerLogit = expectedLogits[expectedLocalToken] + 0.5
        transport.peerArgmax = (logit: peerLogit, token: 7)
        let backend = try DistributedProductionRunnerBackend(
            backend: fixture.makeBackend(), transport: transport,
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 16, prefillChunkSize: 2, vocabularySize: 8,
                stoppingTokenIDs: [6, 7]
            )
        )

        let decision = try backend.finalDecision(residual: residual)

        XCTAssertEqual(transport.localArgmaxLogits.count, 1)
        XCTAssertEqual(transport.localArgmaxLogits[0], expectedLogits[expectedLocalToken], accuracy: 2e-5)
        XCTAssertEqual(transport.localArgmaxTokens, [expectedLocalToken])
        XCTAssertEqual(decision.logit, peerLogit)
        XCTAssertEqual(decision.token, 7)
    }
}

private enum PrefillTestError: Error { case unexpectedBatchCall }

private final class PrefillCacheRunnerBackend: DistributedModelRunnerBackend {
    var anePrefillActive = false
    var aneSharePrefillWarm = false
    private var history: [Int] = []

    func embedding(token: Int) throws -> [Float16] {
        [Float16](repeating: Float16(Float(token % 5 + 1) * 0.01), count: 4 * 2560)
    }

    func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16] {
        history.append(token)
        return residual
    }

    func rewindPLEPreviousTokens(to count: Int) {
        if history.count > count { history.removeLast(history.count - count) }
    }

    func finalDecision(residual: [Float16]) throws -> (logit: Float, token: Int) {
        (1, 0)
    }

    func captureFullState() throws -> Data {
        try JSONEncoder().encode(history)
    }

    func validateFullState(_ data: Data) throws {
        _ = try JSONDecoder().decode([Int].self, from: data)
    }

    func restoreFullState(from data: Data) throws {
        history = try JSONDecoder().decode([Int].self, from: data)
    }

    var requiresCompleteCheckpointIdentity: Bool { false }

    func abort() throws {}
}

private final class PrefillBatchExecutorSpy: DistributedModelBatchExecuting {
    let executor: DistributedLayerExecutor?
    private(set) var calls = 0
    private(set) var batchSizes: [Int] = []

    init(executor: DistributedLayerExecutor?) {
        self.executor = executor
    }

    func executeLayerBatch(
        layer: Int, startPosition: Int, kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]]
    ) throws -> [[Float16]] {
        calls += 1
        batchSizes.append(residuals.count)
        guard let executor else { throw PrefillTestError.unexpectedBatchCall }
        return try residuals.enumerated().map { index, residual in
            try executor.execute(
                layer: layer, position: startPosition + index, kind: kind, residual: residual
            ).residual
        }
    }
}

private func makePrefillHarness(chunkSize: Int) throws -> (
    runner: DistributedModelRunner<PrefillCacheRunnerBackend>,
    cache: SynchronizedGlobalExpertCache,
    batch: PrefillBatchExecutorSpy
) {
    let syntheticBackend = SyntheticDistributedBackend()
    let cache = SynchronizedGlobalExpertCache(capacity: 512)
    let executor = DistributedLayerExecutor(
        rank: Rank.zero, backend: syntheticBackend, allReduce: SyntheticAllReducer(), cache: cache)
    let configuration = DistributedModelRunConfiguration(
        maxContextLength: 16, prefillChunkSize: chunkSize, vocabularySize: 8,
        stoppingTokenIDs: [6, 7])
    let runner = try DistributedModelRunner(
        configuration: configuration, layerExecutor: executor,
        backend: PrefillCacheRunnerBackend())
    let spy = PrefillBatchExecutorSpy(executor: chunkSize > 1 ? executor : nil)
    runner.batchExecutorOverride = spy
    return (runner, cache, spy)
}

private final class SyntheticRunnerTransport: DistributedRunnerTransporting, DistributedFP32AllReducing {
    var broadcastRoots: [Rank] = []
    var broadcastFP16Inputs: [[Float16]] = []
    var broadcastFP16Source: [Float16]?
    var localArgmaxTokens: [Int] = []
    var localArgmaxLogits: [Float] = []
    var peerArgmax: (logit: Float, token: Int)?
    var gatherInputs: [[Float16]] = []

    func broadcastFP32(_ values: inout [Float], root: Rank) throws {
        broadcastRoots.append(root)
        if let broadcastFP16Source { values = broadcastFP16Source.map(Float.init) }
    }

    func broadcastFP16Fast(_ values: inout [Float16], root: Rank) throws {
        broadcastRoots.append(root)
        broadcastFP16Inputs.append(values)
        if let broadcastFP16Source { values = broadcastFP16Source }
    }

    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        gatherInputs.append(local)
        return [Float16](repeating: 0, count: 2560)
    }

    func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int) {
        localArgmaxLogits.append(localLogit)
        localArgmaxTokens.append(localToken)
        if let peerArgmax, peerArgmax.logit > localLogit { return peerArgmax }
        return (localLogit, localToken)
    }

    func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws {}

    var modifyGather: (([Core.Digest]) -> [Core.Digest])?
    func gatherCheckpointDigests(_ digest: Core.Digest) throws -> [Core.Digest] {
        let peers = Array(repeating: digest, count: 4)
        return modifyGather?(peers) ?? peers
    }

    var abortCount = 0
    func abort() throws { abortCount += 1 }
    func checkpointBarrier(position: Int) throws {}
}
