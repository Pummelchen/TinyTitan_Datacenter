import Foundation
import XCTest
import Core
import Packer
import MetalBackend
@testable import Runtime

final class DistributedProductionRunnerTests: XCTestCase {
    func testFullScaleRunnerCheckpointHasSingleBoundedBackendState() throws {
        let backend = try DistributedBackendFixture(configuration: .fullScale).makeBackend(cacheCapacity: 2240)
        XCTAssertEqual(backend.state.qsaKCache[0].length, 32768 * 256)
        XCTAssertEqual(backend.additionalState.qsaPooledIndexKeys[0].length, 8192 * 128 * 2)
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

    func testCheckpointRejectsBackendPositionHistoryMismatch() throws {
        let backend = try DistributedBackendFixture(configuration: .parity).makeBackend()
        let runnerBackend = DistributedProductionRunnerBackend(
            backend: backend, transport: SyntheticRunnerTransport()
        )
        var object = try PropertyListSerialization.propertyList(
            from: runnerBackend.captureFullState(), options: [], format: nil
        ) as! [String: Any]
        backend.state.currentPosition = 1
        object["backendState"] = try backend.captureFullState()
        let malformed = try PropertyListSerialization.data(
            fromPropertyList: object, format: .binary, options: 0
        )

        XCTAssertThrowsError(try runnerBackend.validateFullState(malformed))
    }

    func testProductionEmbeddingReadsOwnerRowAndBroadcastsFP32() throws {
        let fixture = DistributedBackendFixture(configuration: .parity, rank: 1)
        let tiles = DistributedBackendFixture.q8(rows: 1, columns: 64, seed: 91)
        try fixture.addQ8(
            named: "model.language_model.embed_tokens.weight", rows: 1, columns: 64,
            tiles: tiles, shape: [8, 64], logicalRange: (3, 1)
        )
        let transport = SyntheticRunnerTransport()
        let backend = try DistributedProductionRunnerBackend(
            backend: fixture.makeBackend(), transport: transport,
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 16, prefillChunkSize: 2, vocabularySize: 8,
                stoppingTokenIDs: [6, 7]
            )
        )

        let output = try backend.embedding(token: 3)

        XCTAssertEqual(transport.broadcastRoots, [Rank(rawValue: 1)!])
        XCTAssertEqual(output.count, 256)
        for column in 0..<64 {
            let group = column / 64
            let base = group * 68
            let scale = DistributedBackendFixture.bf16(tiles, base + 64)
            let bias = DistributedBackendFixture.bf16(tiles, base + 66)
            let expected = Float(tiles[base + column % 64]) * scale + bias
            XCTAssertEqual(Float(output[column]), expected, accuracy: 0.001)
        }
    }

    func testProductionPLEUsesPreviousTokenHistoryAcrossSteps() throws {
        let fixture = DistributedBackendFixture(configuration: .parity)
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
        let fixture = DistributedBackendFixture(configuration: .parity)
        let prefix = "model.language_model.hyper_connection_mixer"
        let wide = 256
        let norm = (0..<wide).map { BF16.fromFloat(0.8 + Float($0 % 5) * 0.02) }
        try fixture.addBF16(named: prefix + ".hc_norm", shape: [UInt64(wide)], values: norm)
        try fixture.addQ8(
            named: prefix + ".input_mix_weight_down.weight", rows: 64, columns: wide,
            tiles: DistributedBackendFixture.q8(rows: 64, columns: wide, seed: 101)
        )
        try fixture.addQ8(
            named: prefix + ".input_mix_weight_up.weight", rows: wide, columns: 64,
            tiles: DistributedBackendFixture.q8(rows: wide, columns: 64, seed: 102)
        )
        try fixture.addQ8(
            named: "lm_head.weight", rows: 2, columns: 64,
            tiles: DistributedBackendFixture.q8(rows: 2, columns: 64, seed: 103),
            shape: [8, 64], logicalRange: (0, 2)
        )
        let transport = SyntheticRunnerTransport()
        transport.argmaxResult = (42, 5)
        let backend = try DistributedProductionRunnerBackend(
            backend: fixture.makeBackend(), transport: transport,
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 16, prefillChunkSize: 2, vocabularySize: 8,
                stoppingTokenIDs: [6, 7]
            )
        )

        let decision = try backend.finalDecision(
            residual: (0..<wide).map { Float16((Float($0 % 11) - 5) * 0.02) }
        )

        XCTAssertEqual(decision.logit, 42)
        XCTAssertEqual(decision.token, 5)
        XCTAssertEqual(transport.localArgmaxTokens.count, 1)
        XCTAssertTrue(transport.localArgmaxTokens[0] >= 0 && transport.localArgmaxTokens[0] < 2)
    }
}

private final class SyntheticRunnerTransport: DistributedRunnerTransporting, DistributedFP32AllReducing {
    var broadcastRoots: [Rank] = []
    var localArgmaxTokens: [Int] = []
    var argmaxResult: (logit: Float, token: Int) = (0, 0)
    var gatherInputs: [[Float16]] = []

    func broadcastFP32(_ values: inout [Float], root: Rank) throws {
        broadcastRoots.append(root)
    }

    func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] {
        gatherInputs.append(local)
        return [Float16](repeating: 0, count: 2560)
    }

    func globalArgmax(localLogit: Float, localToken: Int) throws -> (logit: Float, token: Int) {
        localArgmaxTokens.append(localToken)
        return argmaxResult
    }

    func allReduceFP32(
        _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
    ) throws {}

    func abort() throws {}
    func checkpointBarrier(position: Int) throws {}
}
