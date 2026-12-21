import Foundation
import XCTest
import Core
import Package
@testable import Runtime

final class DistributedModelRunnerTests: XCTestCase {
    func testPrefillRunsAll48LayersInOrderAndHandsStateToDecode() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner(
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 8, prefillChunkSize: 2, vocabularySize: 8,
                stoppingTokenIDs: [6, 7]
            ))

        let prefill = try runner.prefill(tokens: [1, 2])
        XCTAssertEqual(prefill.map(\.position), [0, 1])
        XCTAssertEqual(fixture.layer.calls.map(\.layer), Array((0..<48).map { $0 } + (0..<48).map { $0 }))
        XCTAssertEqual(fixture.layer.calls.map(\.position), Array(repeating: 0, count: 48) + Array(repeating: 1, count: 48))
        let qsaLayers = [3, 7, 11, 15, 19, 23, 27, 31, 35, 39, 43, 47]
        XCTAssertEqual(fixture.layer.calls.filter { $0.kind == .qsa }.map(\.layer), qsaLayers + qsaLayers)
        XCTAssertEqual(fixture.state.embeddedTokens, [1, 2])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }, ["1.0", "2.1"])
        XCTAssertEqual(runner.nextPosition, 2)

        let decoded = try runner.decode()
        XCTAssertEqual(decoded.position, 2)
        XCTAssertEqual(fixture.state.embeddedTokens, [1, 2, 1])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }.last, "1.2")
        XCTAssertEqual(runner.nextPosition, 3)
    }

    func testPLERunsAfterLayerZeroAndBeforeLayerOne() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()

        _ = try runner.prefill(tokens: [2])

        let ordered = fixture.state.events.filter {
            $0 == "layer.0.0" || $0 == "layer.1.0" || $0 == "ple.2.0"
        }
        XCTAssertEqual(ordered, ["layer.0.0", "ple.2.0", "layer.1.0"])
    }

    func testPrefillStopsOnlyOnFinalPromptSideStopLogits() throws {
        let fixture = SyntheticRunnerFixture()
        fixture.state.forcedOutputToken = 248044
        let runner = try fixture.makeRunner()

        let results = try runner.prefill(tokens: [2, 3, 4])

        XCTAssertEqual(results.map(\.position), [0, 1, 2])
        XCTAssertEqual(results.map(\.shouldStop), [false, false, true])
        XCTAssertEqual(runner.phase, .finished)
        XCTAssertEqual(runner.nextPosition, 3)
        XCTAssertThrowsError(try runner.decode()) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .runFinished)
        }
        XCTAssertEqual(fixture.state.embeddedTokens, [2, 3, 4])
    }

    func testNonFinalPrefillSegmentDoesNotFinishOnStopToken() throws {
        let fixture = SyntheticRunnerFixture()
        fixture.state.forcedOutputToken = 248044
        let runner = try fixture.makeRunner()

        let prefix = try runner.prefill(tokens: [2, 3], finalizesLastToken: false)
        XCTAssertEqual(prefix.map(\.shouldStop), [false, false])
        XCTAssertEqual(runner.phase, .ready)

        let final = try runner.prefill(tokens: [4])
        XCTAssertEqual(final.map(\.shouldStop), [true])
        XCTAssertEqual(runner.phase, .finished)
    }

    func testDecodeConsumesLastPrefillOutputAtNextPosition() throws {
        let fixture = SyntheticRunnerFixture()
        fixture.state.outputByInput = [2: 4, 3: 5, 4: 6, 5: 7]
        let runner = try fixture.makeRunner()

        let prefill = try runner.prefill(tokens: [2, 3])
        XCTAssertEqual(prefill.map(\.outputToken), [4, 5])
        let decoded = try runner.decode()

        XCTAssertEqual(decoded.position, 2)
        XCTAssertEqual(decoded.outputToken, 7)
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }, ["2.0", "3.1", "5.2"])
        XCTAssertEqual(fixture.layer.calls.suffix(48).map(\.position), Array(repeating: 2, count: 48))
    }

    func testDecodeRequiresAnExistingGeneratedToken() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()

        XCTAssertThrowsError(try runner.decode()) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .missingGeneratedToken)
        }
        XCTAssertTrue(fixture.state.events.isEmpty)
    }

    func testCapacityAndInputValidationHappenBeforeMutation() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner(
            configuration: DistributedModelRunConfiguration(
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
        XCTAssertThrowsError(try runner.decode()) {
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
        XCTAssertThrowsError(
            try fixture.makeRunner(
                configuration: DistributedModelRunConfiguration(
                    maxContextLength: 8, prefillChunkSize: 0, vocabularySize: 8,
                    stoppingTokenIDs: [6, 7]
                ))
        ) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .invalidChunkSize(0))
        }
    }

    func testCheckpointRestoreRoundTripIncludesBackendAndRecurrentState() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [3])
        let checkpoint = try runner.checkpoint()
        let expected = try runner.decode()
        let expectedCheckpoint = try runner.checkpoint()

        try runner.restore(checkpoint)
        XCTAssertEqual(runner.nextPosition, 1)
        XCTAssertEqual(fixture.state.embeddedTokens, [3])
        XCTAssertEqual(fixture.state.pleEvents.map { "\($0).\($1)" }, ["3.0"])
        let actual = try runner.decode()

        XCTAssertEqual(actual, expected)
        XCTAssertEqual(try runner.checkpoint(), expectedCheckpoint)
    }

    func testBackendRestoreFailurePreservesEntirePreRestoreCheckpoint() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        let target = try runner.checkpoint()
        _ = try runner.prefill(tokens: [2])
        let beforeRestore = try runner.checkpoint()
        fixture.backend.restoreFailure = SyntheticRunnerFailure.injected

        XCTAssertThrowsError(try runner.restore(target)) {
            XCTAssertEqual($0 as? SyntheticRunnerFailure, .injected)
        }
        XCTAssertEqual(try runner.checkpoint(), beforeRestore.replacing(phase: .aborted))
    }

    func testDecodeFailureRestoresFullStateAndRetryDoesNotDuplicateLayers() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        let checkpoint = try runner.checkpoint()
        let checkpointEvents = fixture.state.events
        fixture.layer.failure = SyntheticLayerCall(layer: 5, position: 1, kind: .gdn)

        XCTAssertThrowsError(try runner.decode())
        XCTAssertEqual(try runner.checkpoint(), checkpoint)
        XCTAssertEqual(fixture.state.events, checkpointEvents)
        XCTAssertEqual(fixture.layer.recurrentState, Array(0..<48))
        XCTAssertEqual(fixture.layer.cacheState, Array(0..<48))
        XCTAssertEqual(fixture.layer.abortCount, 1)
        XCTAssertEqual(fixture.backend.abortCalls, 1)

        let retry = try runner.decode()
        XCTAssertEqual(retry.position, 1)
        XCTAssertEqual(fixture.layer.calls.count, 102)
        XCTAssertEqual(fixture.state.layerUpdates, Array(0..<48) + Array(0..<48))
        XCTAssertEqual(fixture.layer.recurrentState, Array(0..<48) + Array(0..<48))
        XCTAssertEqual(fixture.layer.cacheState, Array(0..<48) + Array(0..<48))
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
            let runner = try fixture.makeRunner()
            _ = try runner.prefill(tokens: [1])
            let checkpoint = try runner.checkpoint()
            fixture.state.forcedOutputToken = stopToken

            let result = try runner.decode()
            XCTAssertEqual(result.outputToken, stopToken)
            XCTAssertTrue(result.shouldStop)
            XCTAssertEqual(runner.phase, .finished)
            XCTAssertThrowsError(try runner.decode()) {
                XCTAssertEqual($0 as? DistributedModelRunnerError, .runFinished)
            }

            try runner.restore(checkpoint)
            XCTAssertEqual(runner.phase, .ready)
            fixture.state.forcedOutputToken = stopToken
            XCTAssertTrue(try runner.decode().shouldStop)
        }
    }

    func testRestoreUsesCoordinatedPositionBarrierAndAbortsOnBarrierFailure() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        let target = try runner.checkpoint()
        _ = try runner.prefill(tokens: [2])

        try runner.restore(target)
        XCTAssertEqual(fixture.backend.barrierPositions, [1, 1])

        _ = try runner.prefill(tokens: [3])
        fixture.backend.barrierFailureAtCall = 4
        XCTAssertThrowsError(try runner.restore(target))
        XCTAssertEqual(runner.phase, .aborted)
        XCTAssertGreaterThan(fixture.state.abortCount, 0)
    }

    func testAbortTeardownFailureStillBlocksRunner() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        fixture.backend.abortFailure = SyntheticRunnerFailure.injected

        XCTAssertThrowsError(try runner.abort())
        XCTAssertEqual(runner.phase, .aborted)
        XCTAssertThrowsError(try runner.decode()) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .runAborted)
        }
    }

    func testImplicitAbortFailureIsFatalDuringPrefillDecodeAndRestore() throws {
        for operation in ["prefill", "decode", "restore"] {
            let fixture = SyntheticRunnerFixture()
            let runner = try fixture.makeRunner()
            _ = try runner.prefill(tokens: [1])
            let target = try runner.checkpoint()
            fixture.layer.failure = SyntheticLayerCall(layer: 1, position: 1, kind: .gdn)
            fixture.backend.barrierFailureAtCall = 1
            fixture.backend.abortFailure = SyntheticRunnerFailure.injected

            XCTAssertThrowsError(
                try {
                    switch operation {
                    case "prefill": _ = try runner.prefill(tokens: [2])
                    case "decode": _ = try runner.decode()
                    default: try runner.restore(target)
                    }
                }()
            ) {
                guard case DistributedModelRunnerError.abortFailed(let message) = $0 else {
                    return XCTFail("Missing fatal abort failure for \(operation): \($0)")
                }
                XCTAssertTrue(message.contains("original="))
                XCTAssertTrue(message.contains("backend="))
            }
            XCTAssertEqual(runner.phase, .aborted)
            XCTAssertEqual(fixture.backend.abortCalls, 1)
        }
    }

    func testAbortBlocksFurtherWorkUntilFullStateRestore() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        let checkpoint = try runner.checkpoint()

        try runner.abort()
        XCTAssertEqual(runner.phase, .aborted)
        XCTAssertEqual(fixture.state.abortCount, 1)
        XCTAssertEqual(fixture.layer.abortCount, 1)
        XCTAssertThrowsError(try runner.decode()) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .runAborted)
        }
        XCTAssertEqual(fixture.layer.calls.count, 48)

        try runner.restore(checkpoint)
        XCTAssertEqual(runner.phase, .ready)
        XCTAssertEqual(try runner.decode().position, 1)
    }

    func testCheckpointRejectsInvalidPositionResidualTokenAndPhaseBeforeMutation() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [2])
        let valid = try runner.checkpoint()
        let invalidResidual = [Float16](repeating: 0, count: 4 * 2560)
        var nonFiniteResidual = invalidResidual
        nonFiniteResidual[0] = .nan
        let invalid = [
            valid.replacing(nextPosition: -1),
            valid.replacing(nextPosition: runner.configuration.maxContextLength + 1),
            valid.replacing(residual: []),
            valid.replacing(residual: nonFiniteResidual),
            valid.replacing(lastOutputToken: -1),
            valid.replacing(lastOutputToken: runner.configuration.vocabularySize),
            valid.replacing(nextPosition: 0),
            valid.replacing(clearLastOutputToken: true),
            valid.replacing(phase: .finished),
            valid.replacing(nextPosition: 0, clearLastOutputToken: true, phase: .finished)
        ]

        for checkpoint in invalid {
            XCTAssertThrowsError(try runner.restore(checkpoint)) {
                XCTAssertEqual($0 as? DistributedModelRunnerError, .incompatibleCheckpoint)
            }
            XCTAssertEqual(try runner.checkpoint(), valid)
        }
    }

    func testCheckpointRejectsCrossComponentMismatchBeforeMutation() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [2])
        fixture.backend.descriptor = DistributedCheckpointDescriptor(
            rank: 0, clusterIdentity: "cluster", modelIdentity: "model", packageIdentity: "package",
            position: 1, cacheCapacity: 32
        )
        fixture.layer.descriptor = DistributedCheckpointDescriptor(rank: 0, cacheCapacity: 32)
        let valid = try runner.checkpoint()
        let invalid = [
            valid.replacing(schemaVersion: 2),
            valid.replacing(
                backendDescriptor: DistributedCheckpointDescriptor(
                    rank: 0, clusterIdentity: "cluster", modelIdentity: "model", packageIdentity: "package",
                    position: 2, cacheCapacity: 32
                )),
            valid.replacing(backendDescriptor: DistributedCheckpointDescriptor(rank: 1)),
            valid.replacing(backendDescriptor: DistributedCheckpointDescriptor(clusterIdentity: "other")),
            valid.replacing(backendDescriptor: DistributedCheckpointDescriptor(modelIdentity: "other")),
            valid.replacing(backendDescriptor: DistributedCheckpointDescriptor(packageIdentity: "other")),
            valid.replacing(layerDescriptor: DistributedCheckpointDescriptor(rank: 1)),
            valid.replacing(layerDescriptor: DistributedCheckpointDescriptor(cacheCapacity: 16))
        ]

        for checkpoint in invalid {
            XCTAssertThrowsError(try runner.restore(checkpoint)) {
                XCTAssertEqual($0 as? DistributedModelRunnerError, .incompatibleCheckpoint)
            }
            XCTAssertEqual(try runner.checkpoint(), valid)
        }
    }

    func testCheckpointRestoreAllowsEarlierComponentPosition() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        _ = try runner.prefill(tokens: [1])
        fixture.backend.descriptor = DistributedCheckpointDescriptor(position: 1)
        let target = try runner.checkpoint()
        _ = try runner.prefill(tokens: [2])
        fixture.backend.descriptor = DistributedCheckpointDescriptor(position: 2)

        try runner.restore(target)

        XCTAssertEqual(runner.nextPosition, 1)
        XCTAssertEqual(runner.phase, .ready)
    }

    func testCapacityCheckRejectsExhaustedIntMaxContextWithoutOverflow() throws {
        let fixture = SyntheticRunnerFixture()
        let configuration = DistributedModelRunConfiguration(
            maxContextLength: Int.max, prefillChunkSize: 1, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        )
        let runner = try fixture.makeRunner(configuration: configuration)
        let checkpoint = DistributedModelCheckpoint(
            configuration: configuration,
            residual: [Float16](repeating: 0, count: 4 * 2560),
            nextPosition: Int.max,
            lastOutputToken: 1,
            phase: .ready,
            backendState: try fixture.state.snapshot(),
            layerExecutorState: try fixture.layer.captureFullState()
        )
        try runner.restore(checkpoint)

        XCTAssertThrowsError(try runner.decode()) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .contextOverflow)
        }
        XCTAssertEqual(try runner.checkpoint(), checkpoint)
    }

    func testFinalLogitsRequireExactVocabularyWidthAndRetryAfterRollback() throws {
        let fixture = SyntheticRunnerFixture()
        let configuration = DistributedModelRunConfiguration(
            maxContextLength: 8, prefillChunkSize: 1, vocabularySize: 8,
            stoppingTokenIDs: [6, 7]
        )
        let runner = try fixture.makeRunner(configuration: configuration)
        let checkpoint = try runner.checkpoint()
        fixture.backend.logitsOverride = [0, 1]

        XCTAssertThrowsError(try runner.prefill(tokens: [2])) {
            XCTAssertEqual(
                $0 as? DistributedModelRunnerError,
                .invalidLogitsShape(expected: 8, actual: 2)
            )
        }
        XCTAssertEqual(try runner.checkpoint(), checkpoint)

        fixture.backend.logitsOverride = nil
        XCTAssertEqual(try runner.prefill(tokens: [2]).map(\.position), [0])
    }

    func testFinalLogitsRejectNonFiniteValuesAndRetryAfterRollback() throws {
        let fixture = SyntheticRunnerFixture()
        let runner = try fixture.makeRunner()
        let checkpoint = try runner.checkpoint()
        fixture.backend.logitsOverride = [Float](
            repeating: 0, count: runner.configuration.vocabularySize
        )
        fixture.backend.logitsOverride?[3] = .infinity

        XCTAssertThrowsError(try runner.prefill(tokens: [2])) {
            XCTAssertEqual($0 as? DistributedModelRunnerError, .nonFiniteLogits)
        }
        XCTAssertEqual(try runner.checkpoint(), checkpoint)

        fixture.backend.logitsOverride = nil
        XCTAssertEqual(try runner.prefill(tokens: [2]).map(\.position), [0])
    }

    func testRunnerCheckpointDoesNotNestLayerBackendState() throws {
        let layerBackend = SyntheticDistributedBackend()
        layerBackend.checkpointPayload = [UInt8](repeating: 0x5a, count: 1024 * 1024)
        let executor = DistributedLayerExecutor(
            rank: Rank.zero, backend: layerBackend,
            allReduce: SyntheticAllReducer(), cacheCapacity: 32
        )
        let fixture = SyntheticRunnerFixture()
        let runner = try DistributedModelRunner(layerExecutor: executor, backend: fixture.backend)
        _ = try runner.prefill(tokens: [1])

        let checkpoint = try runner.checkpoint()

        XCTAssertLessThan(checkpoint.layerExecutorState.count, layerBackend.checkpointPayload.count)
    }

    func testPrefillResultStorageAt32KHasNoVocabularyLogits() {
        let results = (0..<32768).map {
            DistributedModelStepResult(
                outputToken: $0, position: $0, shouldStop: false
            )
        }

        XCTAssertLessThanOrEqual(MemoryLayout<DistributedModelStepResult>.stride, 24)
        XCTAssertLessThanOrEqual(results.count * MemoryLayout<DistributedModelStepResult>.stride, 1_048_576)
        XCTAssertEqual(results.last?.position, 32767)
    }

    func testDefaultRunConfigurationUses32KAndBothRawStopTokens() {
        let configuration = DistributedModelRunConfiguration()
        XCTAssertEqual(configuration.maxContextLength, 32768)
        XCTAssertEqual(configuration.prefillChunkSize, 128)
        XCTAssertEqual(configuration.stoppingTokenIDs, [248046, 248044])
        XCTAssertEqual(DistributedModelRunner<SyntheticRunnerBackend>.all48LayerOrder, Array(0..<48))
    }

    func testBatchedPrefillMatchesScalarDecisionsAcrossMultipleChunks() throws {
        let configuration = DistributedModelRunConfiguration(
            maxContextLength: 32, prefillChunkSize: 10, vocabularySize: 128,
            stoppingTokenIDs: [127]
        )
        let tokens = Array(1...20)
        let scalarFixture = SyntheticRunnerFixture()
        let batchFixture = SyntheticRunnerFixture()
        for token in tokens {
            scalarFixture.state.outputByInput[token] = token + 20
            batchFixture.state.outputByInput[token] = token + 20
        }
        scalarFixture.state.outputByInput[40] = 60
        batchFixture.state.outputByInput[40] = 60
        let scalar = try scalarFixture.makeRunner(configuration: configuration)
        let batched = try batchFixture.makeRunner(configuration: configuration)
        batched.batchExecutorOverride = SyntheticBatchExecutor(layer: batchFixture.layer)

        let scalarResults = try scalar.prefill(tokens: tokens)
        let batchResults = try batched.prefill(tokens: tokens)

        XCTAssertEqual(scalarResults.map(\.outputToken), Array(21...40))
        XCTAssertEqual(batchResults, scalarResults)
        XCTAssertEqual(batchResults.map(\.position), Array(0..<20))
        XCTAssertEqual(batchFixture.state.events.filter { $0 == "logits" }.count, 20)
        XCTAssertEqual(batched.lastOutputToken, scalar.lastOutputToken)
        XCTAssertEqual(try batched.decode(), try scalar.decode())
    }

    func testBatchedPrefillRollbackRestoresStateAndRetryReturnsActualTokens() throws {
        let fixture = SyntheticRunnerFixture()
        fixture.state.outputByInput = [1: 11, 2: 22, 3: 23, 4: 24]
        let runner = try fixture.makeRunner(
            configuration: DistributedModelRunConfiguration(
                maxContextLength: 8, prefillChunkSize: 3, vocabularySize: 128,
                stoppingTokenIDs: [127]
            ))
        runner.batchExecutorOverride = SyntheticBatchExecutor(layer: fixture.layer)
        _ = try runner.prefill(tokens: [1])
        let saved = try runner.checkpoint()
        fixture.layer.failure = SyntheticLayerCall(layer: 47, position: 3, kind: .qsa)

        XCTAssertThrowsError(try runner.prefill(tokens: [2, 3, 4]))
        XCTAssertEqual(try runner.checkpoint(), saved)

        let retried = try runner.prefill(tokens: [2, 3, 4])
        XCTAssertEqual(retried.map(\.position), [1, 2, 3])
        XCTAssertEqual(retried.map(\.outputToken), [22, 23, 24])
        XCTAssertEqual(runner.nextPosition, 4)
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
    var forcedOutputToken: Int?
}

private final class SyntheticRunnerState {
    var outputByInput: [Int: Int] = [:]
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
        return try encoder.encode(
            SyntheticRunnerSnapshot(
                events: events,
                embeddedTokens: embeddedTokens,
                pleEvents: zip(pleTokens, plePositions).map { "\($0).\($1)" },
                layerUpdates: layerUpdates,
                forcedOutputToken: forcedOutputToken
            ))
    }

    func validate(_ data: Data) throws {
        _ = try JSONDecoder().decode(SyntheticRunnerSnapshot.self, from: data)
    }

    func restore(_ data: Data) throws {
        let saved = try JSONDecoder().decode(SyntheticRunnerSnapshot.self, from: data)
        events = saved.events
        embeddedTokens = saved.embeddedTokens
        pleEvents = try saved.pleEvents.map { event in
            let fields = event.split(separator: ".", omittingEmptySubsequences: false)
            guard fields.count == 2, let token = Int(fields[0]), let position = Int(fields[1]) else {
                throw DecodingError.dataCorrupted(.init(codingPath: [], debugDescription: "Invalid PLE event"))
            }
            return (token, position)
        }
        pleTokens = pleEvents.map(\.0)
        plePositions = pleEvents.map(\.1)
        layerUpdates = saved.layerUpdates
        forcedOutputToken = saved.forcedOutputToken
    }
}

private enum SyntheticRunnerFailure: Error, Equatable {
    case injected
}

private struct SyntheticLayerExecutorState: Codable {
    var recurrentState: [Int]
    var indexerState: [Int]
    var cacheState: [Int]
}

private final class SyntheticLayerExecutor: DistributedModelLayerExecuting {
    var recurrentState: [Int] = []
    var indexerState: [Int] = []
    var cacheState: [Int] = []
    let state: SyntheticRunnerState
    var calls: [SyntheticLayerCall] = []
    var failure: SyntheticLayerCall?
    var descriptor: DistributedCheckpointDescriptor?
    var abortCount = 0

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
        recurrentState.append(layer)
        if kind == .qsa { indexerState.append(position) }
        cacheState.append(layer)
        if failure == call {
            failure = nil
            throw SyntheticRunnerFailure.injected
        }
        return DistributedLayerResult(
            residual: residual, attentionOutput: [], moeOutput: [], routes: [], trace: []
        )
    }
    func checkpointDescriptor() throws -> DistributedCheckpointDescriptor {
        descriptor ?? .unspecified
    }

    func abort() throws { abortCount += 1 }

    func captureFullState() throws -> Data {
        let encoder = JSONEncoder()
        encoder.outputFormatting = .sortedKeys
        return try encoder.encode(
            SyntheticLayerExecutorState(
                recurrentState: recurrentState, indexerState: indexerState, cacheState: cacheState
            ))
    }

    func validateFullState(_ data: Data) throws {
        _ = try JSONDecoder().decode(SyntheticLayerExecutorState.self, from: data)
    }

    func restoreFullState(from data: Data) throws {
        let saved = try JSONDecoder().decode(SyntheticLayerExecutorState.self, from: data)
        recurrentState = saved.recurrentState
        indexerState = saved.indexerState
        cacheState = saved.cacheState
    }
}

private final class SyntheticBatchExecutor: DistributedModelBatchExecuting {
    private let layer: SyntheticLayerExecutor

    init(layer: SyntheticLayerExecutor) {
        self.layer = layer
    }

    func executeLayerBatch(
        layer layerID: Int,
        startPosition: Int,
        kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]]
    ) throws -> [[Float16]] {
        try residuals.enumerated().map { offset, residual in
            try layer.execute(
                layer: layerID, position: startPosition + offset, kind: kind, residual: residual
            ).residual
        }
    }
}

private final class SyntheticRunnerBackend: DistributedModelRunnerBackend {
    var anePrefillActive = false
    var aneSharePrefillWarm = false
    let state: SyntheticRunnerState
    var vocabularySize = 248320
    var logitsOverride: [Float]?
    var restoreFailure: (any Error)?
    var abortFailure: (any Error)?
    var descriptor: DistributedCheckpointDescriptor?
    var barrierPositions: [Int] = []
    var barrierFailureAtCall: Int?
    var abortCalls = 0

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

    func finalDecision(residual: [Float16]) throws -> (logit: Float, token: Int) {
        state.events.append("logits")
        var logits: [Float]
        if let logitsOverride {
            logits = logitsOverride
        } else {
            let input = Int(residual[0])
            let output = state.forcedOutputToken ?? state.outputByInput[input] ?? 1
            logits = [Float](repeating: 0, count: vocabularySize)
            logits[output] = 1
        }
        guard logits.count == vocabularySize else {
            throw DistributedModelRunnerError.invalidLogitsShape(
                expected: vocabularySize, actual: logits.count
            )
        }
        guard logits.allSatisfy(\.isFinite) else {
            throw DistributedModelRunnerError.nonFiniteLogits
        }
        return (1, try UnshardedMath.greedyArgmax(logits))
    }

    func checkpointDescriptor() throws -> DistributedCheckpointDescriptor {
        descriptor ?? .unspecified
    }

    var requiresCompleteCheckpointIdentity: Bool { false }

    func checkpointBarrier(position: Int) throws {
        barrierPositions.append(position)
        if barrierFailureAtCall == barrierPositions.count {
            throw SyntheticRunnerFailure.injected
        }
    }

    func captureFullState() throws -> Data {
        try state.snapshot()
    }

    func validateFullState(_ data: Data) throws {
        try state.validate(data)
    }

    func restoreFullState(from data: Data) throws {
        if let restoreFailure {
            self.restoreFailure = nil
            throw restoreFailure
        }
        try state.restore(data)
    }

    func abort() throws {
        abortCalls += 1
        state.abortCount += 1
        if let abortFailure { throw abortFailure }
    }
}

private final class SyntheticRunnerFixture {
    let state = SyntheticRunnerState()
    lazy var layer = SyntheticLayerExecutor(state: state)
    lazy var backend = SyntheticRunnerBackend(state: state)

    func makeRunner(
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration()
    ) throws -> DistributedModelRunner<SyntheticRunnerBackend> {
        backend.vocabularySize = configuration.vocabularySize
        return try DistributedModelRunner(
            configuration: configuration, layerExecutor: layer, backend: backend
        )
    }
}

private extension DistributedModelCheckpoint {
    func replacing(
        residual: [Float16]? = nil,
        nextPosition: Int? = nil,
        lastOutputToken: Int? = nil,
        clearLastOutputToken: Bool = false,
        phase: DistributedModelRunnerPhase? = nil,
        schemaVersion: Int? = nil,
        backendDescriptor: DistributedCheckpointDescriptor? = nil,
        layerDescriptor: DistributedCheckpointDescriptor? = nil
    ) -> DistributedModelCheckpoint {
        DistributedModelCheckpoint(
            configuration: configuration,
            residual: residual ?? self.residual,
            nextPosition: nextPosition ?? self.nextPosition,
            lastOutputToken: clearLastOutputToken ? nil : (lastOutputToken ?? self.lastOutputToken),
            phase: phase ?? self.phase,
            backendState: backendState,
            layerExecutorState: layerExecutorState,
            schemaVersion: schemaVersion ?? self.schemaVersion,
            backendDescriptor: backendDescriptor ?? self.backendDescriptor,
            layerDescriptor: layerDescriptor ?? self.layerDescriptor
        )
    }
}
