import Foundation
import XCTest
import Core
import Package
import MetalBackend
@testable import Runtime

final class DistributedObservationTests: XCTestCase {
    func testExecutorExposesExactNormalizedParityObservation() throws {
        let backend = ObservationBackend()
        backend.qsaObservation = DistributedQSAObservation(
            scores: [0.25, -1, 3.5], selections: [0, 2, 3]
        )
        let reducer = SyntheticAllReducer { values, _, phase in
            if phase == .attention {
                for index in values.indices { values[index] += 0.75 }
            }
        }
        let executor = DistributedLayerExecutor(
            rank: Rank(rawValue: 0)!, backend: backend, allReduce: reducer, cacheCapacity: 32
        )
        let entry = (0..<(4 * 2560)).map { Float16(Float($0 % 17) * 0.125 - 1) }

        let result = try executor.execute(layer: 3, position: 0, kind: .qsa, residual: entry)
        let observation = try XCTUnwrap(result.observation)

        XCTAssertEqual(observation.layerEntry, entry)
        XCTAssertEqual(observation.attentionHCReadInput, backend.attentionRead.input)
        XCTAssertEqual(observation.attentionOutput, [Float](repeating: 2, count: 2560))
        XCTAssertEqual(observation.attentionResidual, entry.map { $0 + 0.5 })
        XCTAssertEqual(observation.mlpHCReadInput, backend.mlpRead.input)
        XCTAssertEqual(observation.mlpOutput, [Float](repeating: 2.5, count: 2560))
        XCTAssertEqual(observation.finalResidual, observation.attentionResidual.map { $0 - 0.25 })
        XCTAssertEqual(observation.routerLogits, backend.logits)
        XCTAssertEqual(observation.routes, result.routes)
        XCTAssertEqual(observation.qsa, backend.qsaObservation)
        XCTAssertEqual(result.attentionOutput, observation.attentionOutput)
        XCTAssertEqual(result.moeOutput, observation.mlpOutput)
        XCTAssertEqual(result.residual, observation.finalResidual)
        XCTAssertEqual(result.routes.map(\.expertID).prefix(2), [1, 0])
    }

    func testRealQSAObservationReadsScoresAndMetalKeepMask() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.3.self_attn"
        let q = DistributedBackendFixture.q8(rows: 128, columns: 64, seed: 141)
        let k = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 142)
        let v = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 143)
        let out = DistributedBackendFixture.q8(rows: 64, columns: 64, seed: 146)
        let zeroIndexer = [UInt8](repeating: 0, count: 64 * 68)
        try fixture.addRaw(named: prefix + ".q_proj.weight", shape: [512, 64], data: Data(q), logicalRange: (0, 128))
        try fixture.addRaw(named: prefix + ".k_proj.weight", shape: [128, 64], data: Data(k), logicalRange: (0, 64))
        try fixture.addRaw(named: prefix + ".v_proj.weight", shape: [128, 64], data: Data(v), logicalRange: (0, 64))
        try fixture.addQ8(
            named: prefix + ".indexer.index_q_proj.weight", rows: 64, columns: 64, tiles: zeroIndexer
        )
        try fixture.addQ8(
            named: prefix + ".indexer.index_k_proj.weight", rows: 64, columns: 64, tiles: zeroIndexer
        )
        try fixture.addRaw(
            named: prefix + ".o_proj.weight", shape: [64, 256], data: Data(out),
            logicalRange: (0, 64), logicalDimension: 1
        )
        let qNorm = (0..<64).map { BF16.fromFloat(0.7 + Float($0 % 5) * 0.04) }
        let kNorm = (0..<64).map { BF16.fromFloat(0.9 + Float($0 % 3) * 0.03) }
        for (name, values) in [("q_norm", qNorm), ("k_norm", kNorm)] {
            try fixture.addBF16(named: prefix + "." + name, shape: [64], values: values)
        }
        try fixture.addBF16(named: prefix + ".indexer.q_layernorm", shape: [64], values: qNorm)
        try fixture.addBF16(named: prefix + ".indexer.k_layernorm", shape: [64], values: kNorm)
        let backend = try fixture.makeBackend()
        let inputs: [[Float]] = [
            (0..<64).map { Float($0 % 11) * 0.025 - 0.1 },
            (0..<64).map { Float($0 % 7) * -0.035 + 0.15 },
        ]

        for position in 0..<12 {
            _ = try backend.localQSA(layer: 3, position: position, input: inputs[position % 2])
        }

        let observation = try XCTUnwrap(backend.lastQSAObservation)
        XCTAssertEqual(observation.scores, [0, 0, 0])
        XCTAssertEqual(observation.selections, Array(0..<11))
    }

    func testPLEObservationExposesExactComputedRowIDs() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.layers.1.ple"
        try fixture.addQ8(
            named: prefix + ".key_proj.weight", rows: 256, columns: 2560,
            tiles: [UInt8](repeating: 0, count: 256 * 40 * 68)
        )
        try fixture.addQ8(
            named: prefix + ".value_proj.weight", rows: 64, columns: 2560,
            tiles: [UInt8](repeating: 0, count: 64 * 40 * 68)
        )
        for name in ["norm_key", "norm_query", "norm_conv"] {
            try fixture.addBF16(
                named: prefix + "." + name, shape: [256],
                values: [UInt16](repeating: BF16.fromFloat(1), count: 256)
            )
        }
        try fixture.addBF16(
            named: prefix + ".conv1d", shape: [256, 4],
            values: [UInt16](repeating: BF16.fromFloat(0), count: 256 * 4)
        )
        for head in 0..<4 {
            let rows = (0..<(8 * 160)).map { Float16(Float($0 % 13) * 0.001) }
            try fixture.addRaw(
                named: "ngram_table", shape: [128, 160], data: rows.withUnsafeBytes { Data($0) },
                logicalRange: (UInt64(head * 8), 8)
            )
        }
        let backend = try fixture.makeBackend()
        let expected = DistributedBackendFixture.pleRows(
            token: 2, previous: [1], constants: fixture.configuration.pleConstants
        )

        _ = try backend.executePLE(
            token: 2, previousTokens: [1], residual: [Float16](repeating: 0, count: 256),
            transport: ObservationPLEGatherer()
        )

        XCTAssertEqual(expected.count, 16)
        XCTAssertEqual(backend.lastPLEObservation?.rowIDs, expected)
    }
}

private final class ObservationBackend: DistributedLayerBackend, DistributedQSAObserving {
    let attentionRead = DistributedHCRead(
        input: [Float](repeating: 0.375, count: 2560),
        normalized: [Float](repeating: 0.125, count: 4 * 2560)
    )
    let mlpRead = DistributedHCRead(
        input: [Float](repeating: -0.625, count: 2560),
        normalized: [Float](repeating: -0.25, count: 4 * 2560)
    )
    var logits = [Float](repeating: -100, count: 512)
    var qsaObservation: DistributedQSAObservation?

    init() {
        logits[0] = 8032
        logits[1] = 8032.5
    }

    var lastQSAObservation: DistributedQSAObservation? { qsaObservation }

    func hcRead(
        layer: Int, phase: DistributedHCPhase, residual: [Float16]
    ) throws -> DistributedHCRead {
        phase == .attention ? attentionRead : mlpRead
    }

    func localGDN(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        [Float](repeating: 1.25, count: 2560)
    }

    func localQSA(layer: Int, position: Int, input: [Float]) throws -> [Float] {
        [Float](repeating: 1.25, count: 2560)
    }

    func hcWrite(
        layer: Int, phase: DistributedHCPhase, residual: [Float16],
        normalized: [Float], blockOutput: [Float]
    ) throws -> [Float16] {
        residual.map { phase == .attention ? $0 + 0.5 : $0 - 0.25 }
    }

    func routerLogits(layer: Int, input: [Float]) throws -> [Float] { logits }
    func loadExpertSlices(_ slices: [DistributedRoutedSlice]) throws {}

    func routedQ4Partial(
        layer: Int, input: [Float], slices: [DistributedRoutedSlice]
    ) throws -> [Float] {
        [Float](repeating: 2, count: 2560)
    }

    func sharedPartial(layer: Int, input: [Float], slice: ExpertSlice) throws -> [Float] {
        [Float](repeating: 0.5, count: 2560)
    }

    func captureFullState() throws -> Data { Data() }
    func validateFullState(_ data: Data) throws {}
    func restoreFullState(from data: Data) throws {}
}

private final class ObservationPLEGatherer: DistributedPLEAllGathering {
    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        [Float16](repeating: 0, count: local.count * 4)
    }
}
