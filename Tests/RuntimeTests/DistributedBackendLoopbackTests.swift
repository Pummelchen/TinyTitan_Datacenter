import Foundation
import XCTest
import Core
import Package
import Transport
import TB4Net
@testable import Runtime

final class DistributedBackendLoopbackTests: XCTestCase {
    func testFourProductionBackendsExecuteTwoRealCollectivesAndWarmCache() throws {
        let fixtures = try (0..<4).map {
            try DistributedBackendFixture(configuration: .fullGDN, rank: UInt8($0))
        }
        let backends = try fixtures.map { fixture in
            try fixture.addZeroFullGDNTensors()
            return try fixture.makeBackend(cacheCapacity: 16)
        }
        let transports = try Self.connect(basePort: 46320)
        defer { for transport in transports { transport.close() } }
        let coordinated = DistributedCoordinatedTransport(
            transport: transports[0], reconnect: { transports[0] })
        XCTAssertTrue(coordinated.validatesFiniteReductionOutput)
        let caches = (0..<4).map { _ in SynchronizedGlobalExpertCache(capacity: 16) }
        let executors = (0..<4).map {
            DistributedLayerExecutor(rank: fixtures[$0].rank, backend: backends[$0], allReduce: transports[$0], cache: caches[$0])
        }

        let cold = try Self.run(backends: backends, executors: executors, position: 0).map { try $0.get() }
        for execution in cold {
            XCTAssertEqual(execution.result.residual, [Float16](repeating: 0, count: 4 * 2560))
            XCTAssertEqual(execution.result.attentionOutput, [Float](repeating: 0, count: 2560))
            XCTAssertEqual(execution.result.moeOutput, [Float](repeating: 0, count: 2560))
            XCTAssertEqual(execution.result.routes.map(\.expertID), Array(0..<10))
            XCTAssertEqual(
                execution.result.trace.map(\.step),
                [
                    .gdn, .attentionAllReduce, .routerTop10, .cacheResolve,
                    .cacheLoad, .routedQ4Partial, .moeAllReduce, .mlpHCWrite
                ])
            XCTAssertEqual(execution.ledger.filter { $0.resource == .network }.count, 2)
            XCTAssertTrue(execution.ledger.contains { $0.resource == .gpu })
            XCTAssertTrue(execution.ledger.contains { $0.resource == .nvme })
        }
        XCTAssertEqual(caches.map(\.misses), [10, 10, 10, 10])

        let warm = try Self.run(backends: backends, executors: executors, position: 1).map { try $0.get() }
        for execution in warm {
            XCTAssertEqual(execution.result.trace.first { $0.step == .cacheResolve }?.cacheHits, 10)
            XCTAssertFalse(execution.ledger.contains { $0.resource == .nvme })
            XCTAssertEqual(execution.ledger.filter { $0.resource == .network }.count, 2)
        }
        XCTAssertEqual(caches.map(\.hits), [10, 10, 10, 10])
    }

    func testAttentionCollectiveFailureRollsBackRecurrentPosition() throws {
        enum Failure: Error { case disconnected }
        let fixture = try DistributedBackendFixture(configuration: .fullGDN)
        try fixture.addZeroFullGDNTensors()
        let backend = try fixture.makeBackend(cacheCapacity: 16)
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: backend,
            allReduce: DistributedFailingReducer(), cacheCapacity: 16
        )
        XCTAssertThrowsError(
            try backend.execute(
                layer: 0, position: 0, kind: .gdn,
                residual: [Float16](repeating: 0, count: 4 * 2560), executor: executor
            )
        ) { error in
            guard case DistributedLayerError.stageFailed(let step, _) = error else {
                return XCTFail("Unexpected error: \(error)")
            }
            XCTAssertEqual(step, .attentionAllReduce)
        }
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 0)
        XCTAssertEqual(backend.timingLedger.filter { $0.resource == .network }.count, 1)
    }

    private static func connect(basePort: UInt16) throws -> [BidirectionalRingTransport] {
        let group = DispatchGroup()
        let results = DistributedTransportResults()
        for rank in 0..<4 {
            group.enter()
            Thread.detachNewThread {
                results.set(
                    rank,
                    Result {
                        try BidirectionalRingTransport.connect(
                            rank: XCTUnwrap(Rank(rawValue: UInt8(rank))),
                            topology: .loopback(basePort: basePort),
                            clusterDigest: Digest.sha256(Data("distributed-backend-loopback".utf8)),
                            timeoutSeconds: 3
                        )
                    })
                group.leave()
            }
        }
        guard group.wait(timeout: .now() + 15) == .success else {
            throw POSIXError(.ETIMEDOUT)
        }
        return try results.get()
    }

    private static func run(
        backends: [DistributedBackend], executors: [DistributedLayerExecutor], position: Int
    ) throws -> [Result<DistributedBackendExecution, Error>] {
        let group = DispatchGroup()
        let results = DistributedExecutionResults()
        for rank in 0..<4 {
            let box = DistributedExecutionInput(backend: backends[rank], executor: executors[rank], position: position)
            group.enter()
            Thread.detachNewThread {
                results.set(
                    rank,
                    Result {
                        try box.backend.execute(
                            layer: 0, position: box.position, kind: .gdn,
                            residual: [Float16](repeating: 0, count: 4 * 2560), executor: box.executor
                        )
                    })
                group.leave()
            }
        }
        guard group.wait(timeout: .now() + 15) == .success else {
            XCTFail("distributed backend execution timed out")
            return []
        }
        return try results.get()
    }
}

private final class DistributedFailingReducer: DistributedFP32AllReducing {
    enum Failure: Error { case disconnected }
    func allReduceFP32(_ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase) throws {
        throw Failure.disconnected
    }
}

private struct DistributedExecutionInput: @unchecked Sendable {
    let backend: DistributedBackend
    let executor: DistributedLayerExecutor
    let position: Int
}

private final class DistributedTransportResults: @unchecked Sendable {
    private let lock = NSLock()
    private var values = [Result<BidirectionalRingTransport, Error>?](repeating: nil, count: 4)
    func set(_ index: Int, _ value: Result<BidirectionalRingTransport, Error>) {
        lock.lock()
        values[index] = value
        lock.unlock()
    }
    func get() throws -> [BidirectionalRingTransport] {
        lock.lock()
        defer { lock.unlock() }
        return try values.map { try XCTUnwrap($0).get() }
    }
}

private final class DistributedExecutionResults: @unchecked Sendable {
    private let lock = NSLock()
    private var values = [Result<DistributedBackendExecution, Error>?](repeating: nil, count: 4)
    func set(_ index: Int, _ value: Result<DistributedBackendExecution, Error>) {
        lock.lock()
        values[index] = value
        lock.unlock()
    }
    func get() throws -> [Result<DistributedBackendExecution, Error>] {
        lock.lock()
        defer { lock.unlock() }
        return try values.map { try XCTUnwrap($0) }
    }
}

extension DistributedBackendConfiguration {
    static var fullGDN: DistributedBackendConfiguration {
        DistributedBackendConfiguration(
            hiddenDim: 2560, hcStreams: 4, hcLowRank: 320,
            gdnLocalKeyHeads: 4, gdnLocalValueHeads: 12, gdnKeyDim: 128, gdnValueDim: 128,
            qsaLocalQHeads: 6, qsaLocalKVHeads: 1, qsaHeadDim: 256, qsaRotaryDim: 64,
            indexerHeads: 4, indexerHeadDim: 128, indexerBudget: 2048, indexerCompressRatio: 4,
            maxSeqLen: 16, pleHeads: 16, pleHeadDim: 160,
            pleConstants: DistributedPLEConstants(
                eosTokenID: 248044, ngramSize: 3,
                offsets: (0..<16).map { UInt64($0 * 8) }, vocabularySizes: [UInt64](repeating: 8, count: 16),
                layerMultipliers: [1_000_003, 1_000_033, 1_000_037]
            )
        )
    }
}

extension DistributedBackendFixture {
    func addZeroFullGDNTensors() throws {
        let hidden = 2560, wide = 10240, low = 320
        for phase in ["attn_hyper_connection", "mlp_hyper_connection"] {
            let prefix = "model.language_model.layers.0.\(phase)"
            try addBF16(named: prefix + ".hc_norm", shape: [UInt64(wide)], values: [UInt16](repeating: 0, count: wide))
            try addQ8(
                named: prefix + ".input_mix_weight_down.weight", rows: low, columns: wide,
                tiles: [UInt8](repeating: 0, count: low * (wide / 64) * 68))
            try addQ8(
                named: prefix + ".input_mix_weight_up.weight", rows: wide, columns: low,
                tiles: [UInt8](repeating: 0, count: wide * (low / 64) * 68))
            try addQ8(
                named: prefix + ".block_inject_weight.weight", rows: 4, columns: wide,
                tiles: [UInt8](repeating: 0, count: 4 * (wide / 64) * 68))
        }
        let prefix = "model.language_model.layers.0.linear_attn"
        let localQ = 512, localV = 1536
        for (offset, rows) in [
            (Int(rank.rawValue) * localQ, localQ),
            (2048 + Int(rank.rawValue) * localQ, localQ),
            (4096 + Int(rank.rawValue) * localV, localV)
        ] {
            try addRaw(
                named: prefix + ".in_proj_qkv.weight", shape: [10240, 2560],
                data: Data(count: rows * (hidden / 64) * 68),
                logicalRange: (UInt64(offset), UInt64(rows))
            )
            try addRaw(
                named: prefix + ".conv1d.weight", shape: [10240, 4],
                data: Data(count: rows * 4 * 2), logicalRange: (UInt64(offset), UInt64(rows))
            )
        }
        let rankOffset = Int(rank.rawValue)
        try addRaw(
            named: prefix + ".in_proj_z.weight", shape: [6144, 2560], data: Data(count: localV * 40 * 68),
            logicalRange: (UInt64(rankOffset * localV), UInt64(localV)))
        for name in ["in_proj_a.weight", "in_proj_b.weight"] {
            try addRaw(
                named: prefix + "." + name, shape: [48, 2560], data: Data(count: 12 * 40 * 68), logicalRange: (UInt64(rankOffset * 12), 12))
        }
        for name in ["A_log", "dt_bias"] {
            try addRaw(named: prefix + "." + name, shape: [48], data: Data(count: 24), logicalRange: (UInt64(rankOffset * 12), 12))
        }
        try addBF16(named: prefix + ".norm.weight", shape: [128], values: [UInt16](repeating: 0, count: 128))
        try addRaw(
            named: prefix + ".out_proj.weight", shape: [2560, 6144], data: Data(count: 2560 * 24 * 68),
            logicalRange: (UInt64(rankOffset * localV), UInt64(localV)), logicalDimension: 1
        )
        try addQ8(
            named: "model.language_model.layers.0.mlp.gate.weight", rows: 512, columns: 2560,
            tiles: [UInt8](repeating: 0, count: 512 * 40 * 68))
        try addQ8(
            named: "model.language_model.layers.0.mlp.shared_expert_gate.weight", rows: 1, columns: 2560,
            tiles: [UInt8](repeating: 0, count: 40 * 68))
        let layout = SlicedExpertLayout()
        for expert in 0..<10 {
            let slice = try layout.routedSlice(layer: 0, expert: UInt16(expert), rank: rank)
            let channels = Int(slice.channelCount)
            let count = alignedExpertBytes(channels: channels, hidden: hidden, tileBytes: 36)
            try addExpert(layer: 0, expert: expert, slice: slice, record: [UInt8](repeating: 0, count: count))
        }
        let shared = try layout.sharedSlice(layer: 0, rank: rank)
        let sharedBytes = alignedExpertBytes(channels: Int(shared.channelCount), hidden: hidden, tileBytes: 68)
        try addRaw(
            named: "shared.layer.0", shape: [640, 2560], data: Data(count: sharedBytes),
            logicalRange: (UInt64(shared.channelStart), UInt64(shared.channelCount))
        )
    }

    private func alignedExpertBytes(channels: Int, hidden: Int, tileBytes: Int) -> Int {
        let raw = channels * 2 * (hidden / 64) * tileBytes + hidden * (channels / 64) * tileBytes
        return (raw + 16_383) / 16_384 * 16_384
    }
}
