import Foundation
import XCTest
import Core
import Package
@testable import Runtime

final class DistributedLayerExecutorTests: XCTestCase {
    func testGDNLayerUsesExactOrderAndTwo2560WideReductions() throws {
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer()
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 0)!, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        let result = try executor.execute(
            layer: 0, position: 7, kind: .gdn,
            residual: [Float16](repeating: 0.25, count: 4 * 2560)
        )

        XCTAssertEqual(backend.calls, [
            "hcRead.attention", "gdn.0.7", "hcWrite.attention",
            "hcRead.mlp", "router", "routed", "shared", "hcWrite.mlp",
        ])
        XCTAssertEqual(result.trace.map(\.step), [
            .attentionHCRead, .gdn, .attentionAllReduce, .attentionHCWrite,
            .mlpHCRead, .routerTop10, .cacheResolve, .cacheLoad,
            .routedQ4Partial, .sharedPartial, .moeAllReduce, .mlpHCWrite,
        ])
        XCTAssertTrue(result.trace.allSatisfy { $0.outcome == .succeeded })
        XCTAssertEqual(reducer.widths, [2560, 2560])
        XCTAssertEqual(reducer.phases, [.attention, .moe])
        XCTAssertEqual(result.residual.count, 4 * 2560)
        XCTAssertEqual(result.routes.count, 10)
    }

    func testQSALayerUsesLocalQSAStateAtSuppliedPosition() throws {
        let backend = SyntheticDistributedBackend()
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 3)!, backend: backend,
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
            rank: Rank(rawValue: 2)!, backend: backend,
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

    func testRouterUsesNormalizedTop10WithLowerExpertIDTieBreak() throws {
        let backend = SyntheticDistributedBackend()
        backend.logits = [Float](repeating: -50, count: 512)
        for id in 0..<12 { backend.logits[id] = id < 2 ? 4 : Float(12 - id) }
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 0)!, backend: backend,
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
            rank: Rank(rawValue: 3)!, backend: backend,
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
        let shared = try layout.sharedSlice(layer: 6, rank: Rank(rawValue: 3)!)
        XCTAssertEqual(backend.sharedSlices, [shared])
        XCTAssertEqual(backend.routedSlices[0].map(\.slice), try backend.routedSlices[0].map {
            try layout.routedSlice(layer: 6, expert: UInt16($0.route.expertID), rank: Rank(rawValue: 3)!)
        })
        for routed in backend.routedSlices[0] {
            XCTAssertTrue(routed.slice.channelCount == 128 || routed.slice.channelCount == 192)
            XCTAssertEqual(routed.slice.channelCount % 64, 0)
            XCTAssertEqual(routed.slice.rank, Rank(rawValue: 3)!)
        }
    }

    func testCompositionUsesIndependentFixedRankPairwiseReduction() throws {
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer { values, _, phase in
            let marker: Float = phase == .attention ? 10 : 20
            let partials = (0..<4).map { rank in
                [Float](repeating: marker + Float(rank), count: 2560)
            }
            let expected = (0..<2560).map { column in
                (partials[0][column] + partials[1][column]) + (partials[2][column] + partials[3][column])
            }
            values.withUnsafeMutableBufferPointer { output in
                expected.withUnsafeBufferPointer { input in
                    output.baseAddress!.update(from: input.baseAddress!, count: 2560)
                }
            }
        }
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 1)!, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        _ = try executor.execute(
            layer: 0, position: 0, kind: .gdn,
            residual: [Float16](repeating: 0, count: 4 * 2560)
        )
        XCTAssertEqual(backend.attentionBlocks, [[Float](repeating: 46, count: 2560)])
        XCTAssertEqual(backend.moeBlocks, [[Float](repeating: 86, count: 2560)])
        XCTAssertEqual(reducer.widths, [2560, 2560])
    }

    func testFailureRecordsFailingStageAndStopsLaterTransitions() throws {
        enum SyntheticFailure: Error { case disconnected }
        let backend = SyntheticDistributedBackend()
        let reducer = SyntheticAllReducer { _, _, phase in
            if phase == .moe { throw SyntheticFailure.disconnected }
        }
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 0)!, backend: backend, allReduce: reducer, cacheCapacity: 32
        )

        XCTAssertThrowsError(try executor.execute(
            layer: 0, position: 0, kind: .gdn,
            residual: [Float16](repeating: 0, count: 4 * 2560)
        )) { error in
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
            rank: Rank(rawValue: 0)!, backend: backend,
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

private final class SyntheticAllReducer: DistributedFP32AllReducing {
    var widths: [Int] = []
    var phases: [DistributedReductionPhase] = []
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

private final class SyntheticDistributedBackend: DistributedLayerBackend {
    var calls: [String] = []
    var loads: [[DistributedRoutedSlice]] = []
    var routedSlices: [[DistributedRoutedSlice]] = []
    var sharedSlices: [ExpertSlice] = []
    var attentionBlocks: [[Float]] = []
    var moeBlocks: [[Float]] = []
    var logits = (0..<512).map { Float(511 - $0) }
    var routed = [Float](repeating: 1, count: 2560)
    var shared = [Float](repeating: 1, count: 2560)
    var failureTrace: [DistributedLayerTraceEntry]? {
        didSet { }
    }

    func hcRead(layer: Int, phase: DistributedHCPhase, residual: [Float16]) throws -> DistributedHCRead {
        calls.append("hcRead.\(phase.rawValue)")
        return DistributedHCRead(input: [Float](repeating: 0.5, count: 2560), normalized: residual.map(Float.init))
    }

    func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        calls.append("gdn.\(layer).\(position)")
        return [Float](repeating: 1, count: 2560)
    }

    func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        calls.append("qsa.\(layer).\(position)")
        return [Float](repeating: 1, count: 2560)
    }

    func hcWrite(
        layer: Int, phase: DistributedHCPhase, residual: [Float16],
        normalized: [Float], blockOutput: [Float]
    ) throws -> [Float16] {
        calls.append("hcWrite.\(phase.rawValue)")
        if phase == .attention { attentionBlocks.append(blockOutput) } else { moeBlocks.append(blockOutput) }
        return residual
    }

    func routerLogits(layer: Int, input: [Float]) throws -> [Float] {
        calls.append("router")
        return logits
    }

    func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws {
        loads.append(slices)
    }

    func routedQ4Partial(layer: Int, input: [Float], slices: [DistributedRoutedSlice]) throws -> [Float] {
        calls.append("routed")
        routedSlices.append(slices)
        return routed
    }

    func sharedPartial(layer: Int, input: [Float], slice: ExpertSlice) throws -> [Float] {
        calls.append("shared")
        sharedSlices.append(slice)
        return shared
    }

    func recordFailure(trace: [DistributedLayerTraceEntry]) {
        failureTrace = trace
    }
}
