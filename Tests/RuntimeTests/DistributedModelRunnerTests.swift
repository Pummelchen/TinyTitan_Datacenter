import Foundation
import XCTest
import Core
import Package
@testable import Runtime

final class DistributedModelRunnerTests: XCTestCase {
    func testPrefillRunsAll48LayersInOrderAndHandsStateToDecode() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner(configuration: DistributedModelRunConfiguration(
            maxContextLength: 8, prefillChunkSize: 2, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        ))

        let prefill = try runner.prefill(tokens: [1, 2])
        XCTAssertEqual(prefill.map(\.position), [0, 1])
        XCTAssertEqual(fixture.layer.calls.map(\.layer), Array((0..<48).map { $0 } + (0..<48).map { $0 }))
        XCTAssertEqual(fixture.layer.calls.map(\.position), Array(repeating: 0, count: 48) + Array(repeating: 1, count: 48))
        let qsaLayers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
        XCTAssertEqual(fixture.layer.calls.filter { $0.kind == .qsa }.map(\.layer), qsaLayers + qsaLayers)
        XCTAssertEqual(fixture.state.embeddedTokens, [1])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }, ["1.0", "2.1"])
        XCTAssertEqual(runner.nextPosition, 2)

        let decoded = try runner.decode(token: prefill[0].outputToken)
        XCTAssertEqual(decoded.position, 2)
        XCTAssertEqual(fixture.state.embeddedTokens, [1])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }.last, "1.2")
        XCTAssertEqual(runner.nextPosition, 3)
    }

    func testCapacityAndInputValidationHappenBeforeMutation() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner(configuration: DistributedModelRunConfiguration(
            maxContextLength: 2, prefillChunkSize: 1, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        ))

        XCTAssertThrowsError(try runner.prefill(tokens: [])) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .emptyPrefill)
        }
        XCTAssertThrowsError(try runner.prefill(tokens: [1, 2, 3])) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .contextOverflow)
        }
        XCTAssertThrowsError(try runner.prefill(tokens: [8])) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .invalidToken(8))
        }
        XCTAssertTrue(fixture.state.events.isEmpty)

        _ = try runner.prefill(tokens: [1, 2])
        let checkpoint = try runner.checkpoint()
        XCTAssertThrowsError(try runner.decode(token: 1)) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .contextOverflow)
        }
        let afterRejectedDecode = try runner.checkpoint()
        XCTAssertEqual(afterRejectedDecode.configuration, checkpoint.configuration)
        XCTAssertEqual(afterRejectedDecode.residual, checkpoint.residual)
        XCTAssertEqual(afterRejectedDecode.nextPosition, checkpoint.nextPosition)
        XCTAssertEqual(afterRejectedDecode.lastOutputToken, checkpoint.lastOutputToken)
        XCTAssertEqual(afterRejectedDecode.phase, checkpoint.phase)
        XCTAssertEqual(afterRejectedDecode.backendState, checkpoint.backendState)
    }

    func testInvalidChunkSizeIsRejectedAtConfigurationBoundary() {
        let fixture = SyntheticRunnerFixture()
        XCTAssertThrowsError(try fixture.makeRunner(configuration: DistributedModelRunConfiguration(
            maxContextLength: 8, prefillChunkSize: 0, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        ))) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .invalidChunkSize(0))
        }
    }

    func testCheckpointRestoreRoundTripIncludesBackendAndRecurrentState() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [3])
        let checkpoint = try runner.checkpoint()
        let expected = try runner.decode(token: 4)
        let expectedCheckpoint = try runner.checkpoint()

        try runner.restore(checkpoint)
        XCTAssertEqual(runner.nextPosition, 1)
        XCTAssertEqual(fixture.state.embeddedTokens, [3])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }, ["3.0"])
        let actual = try runner.decode(token: 4)

        XCTAssertEqual(actual, expected)
        XCTAssertEqual(try runner.checkpoint(), expectedCheckpoint)
    }

    func testDecodeFailureRestoresFullStateAndRetryDoesNotDuplicateLayers() throws {
        let fixture = SyntheticRunnerFixture()
        fixture.layer.failure = SyntheticLayerCall(layer: 5, position: 0, kind: .gdn)
        let runner = try fixture.makeRunner()
        let checkpoint = try runner.checkpoint()

        XCTAssertThrowsError(try runner.decode(token: 2))
        XCTAssertEqual(try runner.checkpoint(), checkpoint)
        XCTAssertTrue(fixture.state.events.isEmpty)

        let retry = try runner.decode(token: 2)
        XCTAssertEqual(retry.position, 0)
        XCTAssertEqual(fixture.layer.calls.count, 54)
        XCTAssertEqual(fixture.state.layerUpdates, Array(0..<48))
    }

    func testPrefillFailureRollsBackTheWholeRequest() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        let checkpoint = try runner.checkpoint()
        fixture.layer.failure = SyntheticLayerCall(layer: 47, position: 2, kind: .qsa)

        XCTAssertThrowsError(try runner.prefill(tokens: [2, 3, 4]))
        XCTAssertEqual(try runner.checkpoint(), checkpoint)

        let retry = try runner.prefill(tokens: [2, 3, 4])
        XCTAssertEqual(retry.map(\.position), [1, 2, 3])
        XCTAssertEqual(runner.nextPosition, 4)
    }

    func testBothStoppingTokensFinishRunnerUntilCheckpointRestore() throws {
        for stopToken in [248046, 248044] {
            let fixture = SyntheticRunnerFixture()
            fixture.state.forcedOutputToken = stopToken
            let runner = try fixture.makeRunner()
            let checkpoint = try runner.checkpoint()

            let result = try runner.decode(token: 1)
            XCTAssertEqual(result.outputToken, stopToken)
            XCTAssertTrue(result.shouldStop)
            XCTAssertEqual(runner.phase, .finished)
            XCTAssertThrowsError(try runner.decode(token: 1)) {
                XCTAssertEqual($0 as? DistributedModelRunnerError, .runFinished)
            }

            try runner.restore(checkpoint)
            XCTAssertEqual(runner.phase, .ready)
            XCTAssertTrue(try runner.decode(token: 1).shouldStop)
        }
    }

    func testAbortBlocksFurtherWorkUntilFullStateRestore() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        let checkpoint = try runner.checkpoint()

        try runner.abort()
        XCTAssertEqual(runner.phase, .aborted)
        XCTAssertEqual(fixture.state.abortCount, 1)
        XCTAssertThrowsError(try runner.decode(token: 1)) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .runAborted)
        }
        XCTAssertTrue(fixture.layer.calls.isEmpty)

        try runner.restore(checkpoint)
        XCTAssertEqual(runner.phase, .ready)
        XCTAssertEqual(try runner.decode(token: 1).position, 0)
    }

    func testDefaultRunConfigurationUses32KAndBothRawStopTokens() {
        let configuration = DistributedModelRunConfiguration()
        XCTAssertEqual(configuration.maxContextLength, 32768)
        XCTAssertEqual(configuration.prefillChunkSize, 128)
        XCTAssertEqual(configuration.stoppingTokenIDs, [248046, 248044])
        XCTAssertEqual(DistributedModelRunner<SyntheticRunnerBackend>.all48LayerOrder, Array(0..<48))
    }
}

private struct SyntheticLayerCall: Equatable {
    let layer: Int
    let position: Int
    let kind: Qwen38Geometry.LayerKind
}

private struct SyntheticRunnerSnapshot: Codable, Equatable {
    var events: [String]
    var embeddedTokens: [Int]
    var pleEvents: [String]
    var layerUpdates: [Int]
    var abortCount: Int
    var forcedOutputToken: Int?
}

private final class SyntheticRunnerState {
    var events: [String] = []
    var embeddedTokens: [Int] = []
    var pleTokens: [Int] = []
    var plePositions: [Int] = []
    var pleEvents: [(Int, Int)] = []
    var layerUpdates: [Int] = []
    var abortCount = 0
    var forcedOutputToken: Int?

    func snapshot() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(SyntheticRunnerSnapshot(
            events: events,
            embeddedTokens: embeddedTokens,
            pleEvents: zip(pleTokens, plePositions).map { "\($0).\($1)" },
            layerUpdates: layerUpdates,
            abortCount: abortCount,
            forcedOutputToken: forcedOutputToken
        ))
    }

    func restore(_ data: Data) throws {
        let saved = try JSONDecoder().decode(SyntheticRunnerSnapshot.self, from: data)
        events = saved.events
        embeddedTokens = saved.embeddedTokens
        pleTokens = saved.pleEvents.map { Int($0.split(separator: ".")[0])! }
        plePositions = saved.pleEvents.map { Int($0.split(separator: ".")[1])! }
        pleEvents = Array(zip(pleTokens, plePositions))
        layerUpdates = saved.layerUpdates
        abortCount = saved.abortCount
        forcedOutputToken = saved.forcedOutputToken
    }
}

private enum SyntheticRunnerFailure: Error {
    case injected
}

private final class SyntheticLayerExecutor: DistributedModelLayerExecuting {
    let state: SyntheticRunnerState
    var calls: [SyntheticLayerCall] = []
    var failure: SyntheticLayerCall?

    init(state: SyntheticRunnerState) {
        self.state = state
    }

    func execute(
        layer: Int, position: Int, kind: Qwen38Geometry.LayerKind, residual: [Float16]
    ) throws -> DistributedLayerResult {
        let call = SyntheticLayerCall(layer: layer, position: position, kind: kind)
        calls.append(call)
        state.events.append("layer.\(layer).\(position)")
        state.layerUpdates.append(layer)
        if failure == call {
            failure = nil
            throw SyntheticRunnerFailure.injected
        }
        return DistributedLayerResult(
            residual: residual, attentionOutput: [], moeOutput: [], routes: [], trace: []
        )
    }
}

private final class SyntheticRunnerBackend: DistributedModelRunnerBackend {
    let state: SyntheticRunnerState

    init(state: SyntheticRunnerState) {
        self.state = state
    }

    func embedding(token: Int) throws -> [Float16] {
        state.events.append("embedding.\(token)")
        state.embeddedTokens.append(token)
        return [Float16](repeating: Float16(token), count: 4 * 2560)
    }

    func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16] {
        state.events.append("ple.\(token).\(position)")
        state.pleTokens.append(token)
        state.plePositions.append(position)
        state.pleEvents.append((token, position))
        return residual
    }

    func finalLogits(residual: [Float16]) throws -> [Float] {
        state.events.append("logits")
        let output = state.forcedOutputToken ?? 1
        var logits = [Float](repeating: 0, count: 248320)
        logits[output] = 1
        return logits
    }

    func captureFullState() throws -> Data {
        try state.snapshot()
    }

    func restoreFullState(from data: Data) throws {
        try state.restore(data)
    }

    func abort() throws {
        state.abortCount += 1
    }
}

private final class SyntheticRunnerFixture {
    let state = SyntheticRunnerState()
    lazy var layer = SyntheticLayerExecutor(state: state)
    lazy var backend = SyntheticRunnerBackend(state: state)

    func makeRunner(
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration()
    ) throws -> DistributedModelRunner<SyntheticRunnerBackend> {
        try DistributedModelRunner(
            configuration: configuration, layerExecutor: layer, backend: backend
        )
    }
}
