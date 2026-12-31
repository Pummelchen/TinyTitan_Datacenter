import Foundation
import XCTest
import Core
import Package
import Transport
import TB4Net
@testable import Runtime

final class DistributedLayerExecutorTests: XCTestCase {
    func testGDNLayerUsesExactOrderAndTwo2560WideReductions() throws {
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer()
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        let result = try executor.execute(
            layer: 0, position: 7, kind: .gdn,
            residual: [Float16](repeating: 0.25, count: 4 * 2560)
        )

        XCTAssertEqual(
            backend.calls,
            [
                "hcRead.attention", "gdn.0.7", "hcWrite.attention",
                "hcRead.mlp", "router", "routed", "shared", "hcWrite.mlp"
            ])
        XCTAssertEqual(
            result.trace.map(\.step),
            [
                .attentionHCRead, .gdn, .attentionAllReduce, .attentionHCWrite,
                .mlpHCRead, .routerTop10, .cacheResolve, .cacheLoad,
                .routedQ4Partial, .sharedPartial, .moeAllReduce, .mlpHCWrite
            ])
        XCTAssertTrue(result.trace.allSatisfy { $0.outcome == .succeeded })
        XCTAssertEqual(reducer.widths, [2560, 2560])
        XCTAssertEqual(reducer.phases, [.attention, .moe])
        XCTAssertFalse(reducer.validatesFiniteReductionOutput)
        XCTAssertEqual(result.residual.count, 4 * 2560)
        XCTAssertEqual(result.routes.count, 10)
    }

    func testAllReduceFiniteValidationCapabilityDefaultsFalseAndOptInReducerIsTrue() {
        let synthetic = SyntheticAllReducer()
        XCTAssertFalse(synthetic.validatesFiniteReductionOutput)
        let validating = SyntheticAllReducer()
        validating.validatesFiniteReductionOutput = true
        XCTAssertTrue(validating.validatesFiniteReductionOutput)
    }

    func testFiniteValidationSkipBranchHonorsReducerCapability() {
        var values = [Float](repeating: 1, count: 16)
        values[3] = .nan

        let validating = SyntheticAllReducer()
        validating.validatesFiniteReductionOutput = true
        let validatingExecutor = DistributedLayerExecutor(
            rank: Rank.zero, backend: SyntheticDistributedBackend(),
            allReduce: validating, cacheCapacity: 32
        )
        XCTAssertNoThrow(
            try values.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else {
                    return XCTFail("missing finite-validation buffer")
                }
                try validatingExecutor.validateFiniteReductionOutput(
                    base, count: buffer.count, step: .attentionAllReduce)
            })

        let scanning = SyntheticAllReducer()
        let scanningExecutor = DistributedLayerExecutor(
            rank: Rank.zero, backend: SyntheticDistributedBackend(),
            allReduce: scanning, cacheCapacity: 32
        )
        XCTAssertThrowsError(
            try values.withUnsafeMutableBufferPointer { buffer in
                guard let base = buffer.baseAddress else {
                    return XCTFail("missing finite-validation buffer")
                }
                try scanningExecutor.validateFiniteReductionOutput(
                    base, count: buffer.count, step: .attentionAllReduce)
            }
        ) { error in
            XCTAssertEqual(error as? DistributedLayerError, .nonFiniteOutput(.attentionAllReduce))
        }
    }

    func testValidatingReducerMapsCanonicalNonFiniteTransportErrorToStageFailure() throws {
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer { _, _, _ in
            throw TransportError.ioFailed(operation: "allReduceFP32.nonFinite", errno: 0)
        }
        reducer.validatesFiniteReductionOutput = true
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        XCTAssertThrowsError(
            try executor.execute(
                layer: 0, position: 0, kind: .gdn,
                residual: [Float16](repeating: 0, count: 4 * 2560)
            )
        ) { error in
            XCTAssertEqual(error as? DistributedLayerError, .nonFiniteOutput(.attentionAllReduce))
        }
        XCTAssertEqual(executor.lastTrace.last?.step, .attentionAllReduce)
        XCTAssertEqual(executor.lastTrace.last?.outcome, .failed)
    }

    func testFastAuditSnapshotReportsPerLayerMisses() throws {
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: SyntheticDistributedBackend(),
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )
        executor.recordFastAuditLayerMisses(layer: 5, count: 3)
        executor.recordFastAuditLayerMisses(layer: 5, count: 3)
        executor.recordFastAuditLayerMisses(layer: 12, count: 1)

        let snapshot = executor.fastAuditSnapshot(decToks: 2)
        XCTAssertTrue(snapshot.contains("layerMiss=5:6,12:1"), snapshot)
    }

    func testQSALayerUsesLocalQSAStateAtSuppliedPosition() throws {
        let backend = SyntheticDistributedBackend()
        let executor = DistributedLayerExecutor(
            rank: Rank.three, backend: backend,
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )

        _ = try executor.execute(
            layer: 3, position: 19, kind: .qsa,
            residual: [Float16](repeating: 0, count: 4 * 2560)
        )

        XCTAssertEqual(backend.calls.filter { $0.hasPrefix("gdn") || $0.hasPrefix("qsa") }, ["qsa.3.19"])
        XCTAssertFalse(backend.calls.contains("gdn.3.19"))
    }

    func testAllRemoteThenAllLocalRoutesShareCacheAndLoadOnlyMisses() throws {
        let backend = SyntheticDistributedBackend()
        let cache = SynchronizedGlobalExpertCache(capacity: 16)
        let executor = DistributedLayerExecutor(
            rank: Rank.two, backend: backend,
            allReduce: SyntheticAllReducer(), cache: cache
        )
        let residual = [Float16](repeating: 0, count: 4 * 2560)

        let remote = try executor.execute(layer: 5, position: 0, kind: .gdn, residual: residual)
        XCTAssertEqual(backend.loads.count, 1)
        XCTAssertEqual(backend.loads[0].count, 10)
        XCTAssertEqual(backend.loads[0].map { $0.cache.isHit }, Array(repeating: false, count: 10))
        XCTAssertEqual(remote.trace.first { $0.step == .cacheResolve }?.cacheMisses, 10)
        XCTAssertEqual(remote.trace.first { $0.step == .cacheResolve }?.cacheHits, 0)
        XCTAssertEqual(cache.misses, 10)

        backend.loads.removeAll()
        let local = try executor.execute(layer: 5, position: 1, kind: .gdn, residual: residual)
        XCTAssertTrue(backend.loads.isEmpty)
        XCTAssertEqual(local.trace.first { $0.step == .cacheResolve }?.cacheMisses, 0)
        XCTAssertEqual(local.trace.first { $0.step == .cacheResolve }?.cacheHits, 10)
        XCTAssertEqual(cache.hits, 10)
        XCTAssertEqual(backend.routedSlices.count, 2)
        XCTAssertEqual(backend.routedSlices[0].map(\.cache.slotIndex), backend.routedSlices[1].map(\.cache.slotIndex))
    }

    func testFailedCacheLoadRollsBackEverySliceAndRetriesAsMisses() throws {
        enum LoadFailure: Error { case failedOnce }
        let backend = SyntheticDistributedBackend()
        let cache = SynchronizedGlobalExpertCache(capacity: 16)
        backend.loadFailure = LoadFailure.failedOnce
        let executor = DistributedLayerExecutor(
            rank: Rank.two, backend: backend,
            allReduce: SyntheticAllReducer(), cache: cache
        )
        let residual = [Float16](repeating: 0, count: 4 * 2560)

        XCTAssertThrowsError(
            try executor.execute(
                layer: 5, position: 0, kind: .gdn, residual: residual
            )
        ) { error in
            guard case DistributedLayerError.stageFailed(let step, _) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(step, .cacheLoad)
        }
        XCTAssertEqual(cache.snapshot, Array(repeating: nil, count: 16))
        XCTAssertEqual(cache.hits, 0)
        XCTAssertEqual(cache.misses, 0)
        XCTAssertEqual(executor.lastTrace.last?.step, .cacheLoad)
        XCTAssertEqual(executor.lastTrace.last?.outcome, .failed)

        let retry = try executor.execute(layer: 5, position: 1, kind: .gdn, residual: residual)
        XCTAssertEqual(backend.loads.count, 2)
        XCTAssertEqual(retry.trace.first { $0.step == .cacheResolve }?.cacheHits, 0)
        XCTAssertEqual(retry.trace.first { $0.step == .cacheResolve }?.cacheMisses, 10)
        XCTAssertEqual(cache.misses, 10)

        backend.loads.removeAll()
        let committed = try executor.execute(layer: 5, position: 2, kind: .gdn, residual: residual)
        XCTAssertTrue(backend.loads.isEmpty)
        XCTAssertEqual(committed.trace.first { $0.step == .cacheResolve }?.cacheHits, 10)
        XCTAssertEqual(committed.trace.first { $0.step == .cacheResolve }?.cacheMisses, 0)
    }

    func testFailureAfterCacheLoadRollsBackReservationAndRetriesAsMisses() throws {
        enum RoutedFailure: Error { case failedOnce }
        let backend = SyntheticDistributedBackend()
        backend.routedFailure = RoutedFailure.failedOnce
        let cache = SynchronizedGlobalExpertCache(capacity: 16)
        let executor = DistributedLayerExecutor(
            rank: Rank.two, backend: backend,
            allReduce: SyntheticAllReducer(), cache: cache
        )
        let residual = [Float16](repeating: 0, count: 4 * 2560)

        XCTAssertThrowsError(
            try executor.execute(
                layer: 5, position: 0, kind: .gdn, residual: residual
            )
        ) { error in
            guard case DistributedLayerError.stageFailed(let step, _) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(step, .routedQ4Partial)
        }
        XCTAssertEqual(cache.snapshot, Array(repeating: nil, count: 16))
        XCTAssertEqual(cache.hits, 0)
        XCTAssertEqual(cache.misses, 0)

        let retry = try executor.execute(layer: 5, position: 1, kind: .gdn, residual: residual)
        XCTAssertEqual(backend.loads.count, 2)
        XCTAssertEqual(retry.trace.first { $0.step == .cacheResolve }?.cacheHits, 0)
        XCTAssertEqual(retry.trace.first { $0.step == .cacheResolve }?.cacheMisses, 10)
    }

    func testCheckpointRestoreIncludesRecurrentIndexerAndCacheState() throws {
        let backend = SyntheticDistributedBackend()
        let cache = SynchronizedGlobalExpertCache(capacity: 32)
        let executor = DistributedLayerExecutor(
            rank: Rank.two, backend: backend,
            allReduce: SyntheticAllReducer(), cache: cache
        )
        let residual = [Float16](repeating: 0, count: 4 * 2560)

        _ = try executor.execute(layer: 3, position: 4, kind: .qsa, residual: residual)
        _ = try executor.execute(layer: 5, position: 7, kind: .gdn, residual: residual)
        let saved = try executor.captureFullState()
        let savedTrace = executor.lastTrace
        _ = try executor.execute(layer: 3, position: 5, kind: .qsa, residual: residual)
        _ = try executor.execute(layer: 5, position: 8, kind: .gdn, residual: residual)
        XCTAssertEqual(backend.recurrentState, [7, 8])
        XCTAssertEqual(backend.indexerState, [4, 5])
        XCTAssertEqual(cache.hits, 20)

        try executor.restoreFullState(from: saved)
        XCTAssertEqual(backend.recurrentState, [7])
        XCTAssertEqual(backend.indexerState, [4])
        XCTAssertEqual(cache.hits, 0)
        XCTAssertEqual(cache.misses, 20)
        XCTAssertEqual(executor.lastTrace, savedTrace)
        backend.loads.removeAll()

        let replay = try executor.execute(layer: 5, position: 8, kind: .gdn, residual: residual)
        XCTAssertTrue(backend.loads.isEmpty)
        XCTAssertEqual(replay.trace.first { $0.step == .cacheResolve }?.cacheHits, 10)
        XCTAssertEqual(backend.recurrentState, [7, 8])
    }

    func testBackendRestoreFailurePreservesExecutorBackendCacheAndTrace() throws {
        enum RestoreFailure: Error, Equatable { case injectedAfterMutation }
        let backend = SyntheticDistributedBackend()
        let cache = SynchronizedGlobalExpertCache(capacity: 32)
        let executor = DistributedLayerExecutor(
            rank: Rank.two, backend: backend,
            allReduce: SyntheticAllReducer(), cache: cache
        )
        let residual = [Float16](repeating: 0, count: 4 * 2560)
        _ = try executor.execute(layer: 3, position: 4, kind: .qsa, residual: residual)
        let target = try executor.captureFullState()
        _ = try executor.execute(layer: 5, position: 8, kind: .gdn, residual: residual)
        let beforeBackend = try backend.captureFullState()
        let beforeCache = cache.captureFullState()
        let beforeTrace = executor.lastTrace
        backend.restoreFailure = RestoreFailure.injectedAfterMutation

        XCTAssertThrowsError(try executor.restoreFullState(from: target)) {
            XCTAssertEqual($0 as? RestoreFailure, .injectedAfterMutation)
        }
        XCTAssertEqual(try backend.captureFullState(), beforeBackend)
        XCTAssertEqual(cache.captureFullState(), beforeCache)
        XCTAssertEqual(executor.lastTrace, beforeTrace)
    }

    func testRouterUsesNormalizedTop10WithLowerExpertIDTieBreak() throws {
        let backend = SyntheticDistributedBackend()
        backend.logits = [Float](repeating: -50, count: 512)
        for id in 0..<12 { backend.logits[id] = id < 2 ? 4 : Float(12 - id) }
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend,
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )

        let result = try executor.execute(
            layer: 1, position: 0, kind: .gdn,
            residual: [Float16](repeating: 0, count: 4 * 2560)
        )

        let selected = [2, 3, 4, 5, 6, 7, 0, 1, 8, 9]
        XCTAssertEqual(result.routes.map(\.expertID), selected)
        let maximum = Float(4)
        let exponentials = selected.map { exp(backend.logits[$0] - maximum) }
        let denominator = exponentials.reduce(Float(0), +)
        XCTAssertEqual(result.routes.map(\.weight), exponentials.map { Float(Float16($0 / denominator)) })
        XCTAssertEqual(result.routes.map(\.weight).reduce(Float(0), +), 1, accuracy: 0.002)
    }

    func testRoutedQ4ThenSharedPartialsUseRotatedLocalSlicesAndFixedOrder() throws {
        let backend = SyntheticDistributedBackend()
        backend.routed = [Float](repeating: 1.25, count: 2560)
        backend.shared = [Float](repeating: 0.75, count: 2560)
        let executor = DistributedLayerExecutor(
            rank: Rank.three, backend: backend,
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )

        let result = try executor.execute(
            layer: 6, position: 0, kind: .gdn,
            residual: [Float16](repeating: 0, count: 4 * 2560)
        )

        let routeIndex = backend.calls.firstIndex(of: "routed")
        let sharedIndex = backend.calls.firstIndex(of: "shared")
        XCTAssertNotNil(routeIndex)
        XCTAssertEqual(sharedIndex, routeIndex.map { $0 + 1 })
        XCTAssertEqual(result.moeOutput, Array(repeating: 2, count: 2560))
        let layout = SlicedExpertLayout()
        let shared = try layout.sharedSlice(layer: 6, rank: Rank.three)
        XCTAssertEqual(backend.sharedSlices, [shared])
        XCTAssertEqual(
            backend.routedSlices[0].map(\.slice),
            try backend.routedSlices[0].map {
                try layout.routedSlice(layer: 6, expert: UInt16($0.route.expertID), rank: Rank.three)
            })
        for routed in backend.routedSlices[0] {
            XCTAssertTrue(routed.slice.channelCount == 128 || routed.slice.channelCount == 192)
            XCTAssertEqual(routed.slice.channelCount % 64, 0)
            XCTAssertEqual(routed.slice.rank, Rank.three)
        }
    }

    func testFourLoopbackTransportAdaptersReduceDistinctNonassociativeInputs() throws {
        let digest = Digest.sha256(Data("distributed-layer-loopback-v3".utf8))
        let transports = try connectDistributedLoopbackCluster(
            topology: try DistributedLoopbackPortAllocator.topology(),
            digest: digest,
            forceFP32Wire: true
        )
        defer { for transport in transports { transport.close() } }
        let attentionPartials = [
            [Float](repeating: 1e20, count: 2560),
            [Float](repeating: 3, count: 2560),
            [Float](repeating: -1e20, count: 2560),
            [Float](repeating: 5, count: 2560)
        ]
        let moePartials = [
            [Float](repeating: 1e20, count: 2560),
            [Float](repeating: 7, count: 2560),
            [Float](repeating: -1e20, count: 2560),
            [Float](repeating: 11, count: 2560)
        ]
        let backends = (0..<4).map { rank in
            let backend = SyntheticDistributedBackend()
            backend.attention = attentionPartials[rank]
            backend.routed = moePartials[rank]
            backend.shared = [Float](repeating: 0, count: 2560)
            return backend
        }
        let executors = try (0..<4).map { rank in
            try DistributedLayerExecutor(
                rank: XCTUnwrap(Rank(rawValue: UInt8(rank))), backend: backends[rank],
                allReduce: transports[rank], cacheCapacity: 32
            )
        }

        let results = try runDistributedLayer(executors).map { try $0.get() }
        let expectedAttention = (0..<2560).map { column in
            (attentionPartials[0][column] + attentionPartials[1][column])
                + (attentionPartials[2][column] + attentionPartials[3][column])
        }
        let expectedMoE = (0..<2560).map { column in
            (moePartials[0][column] + moePartials[1][column])
                + (moePartials[2][column] + moePartials[3][column])
        }
        XCTAssertEqual(expectedAttention, [Float](repeating: 0, count: 2560))
        XCTAssertNotEqual(expectedAttention, [Float](repeating: 5, count: 2560))
        XCTAssertEqual(expectedMoE, [Float](repeating: 0, count: 2560))
        XCTAssertNotEqual(expectedMoE, [Float](repeating: 11, count: 2560))
        for rank in 0..<4 {
            XCTAssertEqual(results[rank].attentionOutput, expectedAttention, "rank \(rank)")
            XCTAssertEqual(results[rank].moeOutput, expectedMoE, "rank \(rank)")
            XCTAssertEqual(backends[rank].attentionBlocks, [expectedAttention])
            XCTAssertEqual(backends[rank].moeBlocks, [expectedMoE])
        }
    }

    func testRankDivergentMoEOverflowCoordinatesAllReduceFailureTrace() throws {
        let digest = Digest.sha256(Data("distributed-layer-nonfinite-loopback-v3".utf8))
        let transports = try connectDistributedLoopbackCluster(
            topology: try DistributedLoopbackPortAllocator.topology(), digest: digest,
            forceFP32Wire: true
        )
        defer { for transport in transports { transport.close() } }
        let backends = (0..<4).map { _ in SyntheticDistributedBackend() }
        backends[0].routed = [Float](repeating: .greatestFiniteMagnitude, count: 2560)
        backends[0].shared = [Float](repeating: .greatestFiniteMagnitude, count: 2560)
        let executors = try (0..<4).map { rank in
            try DistributedLayerExecutor(
                rank: XCTUnwrap(Rank(rawValue: UInt8(rank))), backend: backends[rank],
                allReduce: transports[rank], cacheCapacity: 32
            )
        }

        let results = try runDistributedLayer(executors)
        for rank in 0..<4 {
            guard case .failure(let error) = results[rank] else {
                XCTFail("Rank \(rank) unexpectedly succeeded")
                continue
            }
            XCTAssertEqual(error as? DistributedLayerError, .nonFiniteOutput(.moeAllReduce), "rank \(rank)")
            XCTAssertEqual(executors[rank].lastTrace.last?.step, .moeAllReduce, "rank \(rank)")
            XCTAssertEqual(executors[rank].lastTrace.last?.outcome, .failed, "rank \(rank)")
            XCTAssertFalse(backends[rank].calls.contains("hcWrite.mlp"), "rank \(rank)")
        }
    }

    func testHCWriteRejectsNonFiniteResidualAtBothPhases() throws {
        for phase in [DistributedHCPhase.attention, .mlp] {
            let backend = SyntheticDistributedBackend()
            backend.nonFiniteHCWrite = phase
            let executor = DistributedLayerExecutor(
                rank: Rank.zero, backend: backend,
                allReduce: SyntheticAllReducer(), cacheCapacity: 32
            )
            let expectedStep: DistributedLayerStep = phase == .attention ? .attentionHCWrite : .mlpHCWrite

            XCTAssertThrowsError(
                try executor.execute(
                    layer: 0, position: 0, kind: .gdn,
                    residual: [Float16](repeating: 0, count: 4 * 2560)
                )
            ) { error in
                XCTAssertEqual(error as? DistributedLayerError, .nonFiniteOutput(expectedStep))
            }
            XCTAssertEqual(executor.lastTrace.last?.step, expectedStep)
            XCTAssertEqual(executor.lastTrace.last?.outcome, .failed)
        }
    }

    func testFailureRecordsFailingStageAndStopsLaterTransitions() throws {
        enum SyntheticFailure: Error { case disconnected }
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer { _, _, phase in
            if phase == .moe { throw SyntheticFailure.disconnected }
        }
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        XCTAssertThrowsError(
            try executor.execute(
                layer: 0, position: 0, kind: .gdn,
                residual: [Float16](repeating: 0, count: 4 * 2560)
            )
        ) { error in
            guard case DistributedLayerError.stageFailed(let step, let reason) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(step, .moeAllReduce)
            XCTAssertTrue(reason.contains("disconnected"))
        }
        XCTAssertFalse(backend.calls.contains("hcWrite.mlp"))
        XCTAssertEqual(executor.lastTrace.last?.step, .moeAllReduce)
        XCTAssertEqual(executor.lastTrace.last?.outcome, .failed)
        XCTAssertEqual(executor.lastTrace.filter { $0.step == .mlpHCWrite }.count, 0)
    }

    func testInvalidShapeFailsBeforeAnyBackendOrStateTransition() throws {
        let backend = SyntheticDistributedBackend()
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend,
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )
        XCTAssertThrowsError(try executor.execute(layer: 0, position: 0, kind: .gdn, residual: [])) { error in
            guard case DistributedLayerError.invalidShape(let step, let expected, let actual) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(step, .attentionHCRead)
            XCTAssertEqual(expected, 4 * 2560)
            XCTAssertEqual(actual, 0)
        }
        XCTAssertTrue(backend.calls.isEmpty)
    }
}

final class SyntheticAllReducer: DistributedFP32AllReducing {
    var widths: [Int] = []
    var phases: [DistributedReductionPhase] = []
    var validatesFiniteReductionOutput = false
    private let body: (inout [Float], UInt8, DistributedReductionPhase) throws -> Void

    init(body: @escaping (inout [Float], UInt8, DistributedReductionPhase) throws -> Void = { _, _, _ in }) {
        self.body = body
    }

    func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws {
        widths.append(values.count)
        phases.append(phase)
        try body(&values, layer, phase)
    }
}

private struct SyntheticDistributedBackendState: Codable {
    var calls: [String]
    var recurrentState: [Float]
    var indexerState: [Float]
    var checkpointPayload: [UInt8]
}

final class SyntheticDistributedBackend: DistributedLayerBackend {
    var recurrentState: [Float] = []
    var indexerState: [Float] = []
    var calls: [String] = []
    var loads: [[DistributedRoutedSlice]] = []
    var routedSlices: [[DistributedRoutedSlice]] = []
    var sharedSlices: [ExpertSlice] = []
    var attentionBlocks: [[Float]] = []
    var moeBlocks: [[Float]] = []
    var logits = (0..<512).map { Float(511 - $0) }
    var attention = [Float](repeating: 1, count: 2560)
    var routed = [Float](repeating: 1, count: 2560)
    var shared = [Float](repeating: 1, count: 2560)
    var loadFailure: (any Error)?
    var routedFailure: (any Error)?
    var restoreFailure: (any Error)?
    var checkpointPayload: [UInt8] = []
    var nonFiniteHCWrite: DistributedHCPhase?
    var failureTrace: [DistributedLayerTraceEntry]? {
        didSet {}
    }

    func hcRead(layer: Int, phase: DistributedHCPhase, residual: [Float16]) throws -> DistributedHCRead {
        calls.append("hcRead.\(phase.rawValue)")
        return DistributedHCRead(input: [Float](repeating: 0.5, count: 2560), normalized: residual.map(Float.init))
    }

    func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        calls.append("gdn.\(layer).\(position)")
        recurrentState.append(Float(position))
        return attention
    }

    func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        calls.append("qsa.\(layer).\(position)")
        indexerState.append(Float(position))
        return [Float](repeating: 1, count: 2560)
    }

    func hcWrite(
        layer: Int, phase: DistributedHCPhase, residual: [Float16],
        normalized: [Float], blockOutput: [Float]
    ) throws -> [Float16] {
        calls.append("hcWrite.\(phase.rawValue)")
        if phase == .attention { attentionBlocks.append(blockOutput) } else { moeBlocks.append(blockOutput) }
        if nonFiniteHCWrite == phase {
            return [Float16](repeating: .nan, count: 4 * 2560)
        }
        return residual
    }

    func routerLogits(layer: Int, input: [Float]) throws -> [Float] {
        calls.append("router")
        return logits
    }

    func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws {
        loads.append(slices)
        if let loadFailure {
            self.loadFailure = nil
            throw loadFailure
        }
    }

    func routedQ4Partial(layer: Int, input: [Float], slices: [DistributedRoutedSlice]) throws -> [Float] {
        calls.append("routed")
        routedSlices.append(slices)
        if let routedFailure {
            self.routedFailure = nil
            throw routedFailure
        }
        return routed
    }

    func sharedPartial(layer: Int, input: [Float], slice: ExpertSlice) throws -> [Float] {
        calls.append("shared")
        sharedSlices.append(slice)
        return shared
    }

    func captureFullState() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(
            SyntheticDistributedBackendState(
                calls: calls, recurrentState: recurrentState, indexerState: indexerState,
                checkpointPayload: checkpointPayload
            ))
    }

    func validateFullState(_ data: Data) throws {
        _ = try JSONDecoder().decode(SyntheticDistributedBackendState.self, from: data)
    }

    func restoreFullState(from data: Data) throws {
        let saved = try JSONDecoder().decode(SyntheticDistributedBackendState.self, from: data)
        calls = saved.calls
        recurrentState = saved.recurrentState
        indexerState = saved.indexerState
        checkpointPayload = saved.checkpointPayload
        if let restoreFailure {
            self.restoreFailure = nil
            throw restoreFailure
        }
    }

    func recordFailure(trace: [DistributedLayerTraceEntry]) {
        failureTrace = trace
    }
}

private func connectDistributedLoopbackCluster(
    topology: RingTopology,
    digest: Digest,
    forceFP32Wire: Bool = false
) throws -> [BidirectionalRingTransport] {
    let group = DispatchGroup()
    let results = SyncTransportResultArray(count: 4)
    for rank in 0..<4 {
        group.enter()
        Thread.detachNewThread {
            results.set(
                rank,
                Result {
                    try BidirectionalRingTransport.connect(
                        rank: XCTUnwrap(Rank(rawValue: UInt8(rank))), topology: topology,
                        clusterDigest: digest, forceFP32Wire: forceFP32Wire
                    )
                })
            group.leave()
        }
    }
    // Each connect is bounded by its transport handshake timeout; wait for the
    // explicit worker completions rather than a second wall-clock deadline.
    group.wait()
    return try results.getAll()
}

private final class SyncTransportResultArray: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Result<BidirectionalRingTransport, Error>?]

    init(count: Int) {
        storage = Array(repeating: nil, count: count)
    }

    func set(_ index: Int, _ value: Result<BidirectionalRingTransport, Error>) {
        lock.lock()
        storage[index] = value
        lock.unlock()
    }

    func getAll() throws -> [BidirectionalRingTransport] {
        lock.lock()
        defer { lock.unlock() }
        return try storage.map { try XCTUnwrap($0).get() }
    }
}

private struct DistributedExecutorBox: @unchecked Sendable {
    let executor: DistributedLayerExecutor
}

private func runDistributedLayer(
    _ executors: [DistributedLayerExecutor]
) throws -> [Result<DistributedLayerResult, Error>] {
    let group = DispatchGroup()
    let results = SyncLayerResultArray(count: executors.count)
    for (rank, executor) in executors.enumerated() {
        let box = DistributedExecutorBox(executor: executor)
        group.enter()
        Thread.detachNewThread {
            results.set(
                rank,
                Result {
                    try box.executor.execute(
                        layer: 0, position: 0, kind: .gdn,
                        residual: [Float16](repeating: 0, count: 4 * 2560)
                    )
                })
            group.leave()
        }
    }
    group.wait()
    return try results.getAll()
}

private final class SyncLayerResultArray: @unchecked Sendable {
    private let lock = NSLock()
    private var storage: [Result<DistributedLayerResult, Error>?]

    init(count: Int) {
        storage = Array(repeating: nil, count: count)
    }

    func set(_ index: Int, _ value: Result<DistributedLayerResult, Error>) {
        lock.lock()
        storage[index] = value
        lock.unlock()
    }

    func getAll() throws -> [Result<DistributedLayerResult, Error>] {
        lock.lock()
        defer { lock.unlock() }
        return try storage.map { try XCTUnwrap($0) }
    }
}
