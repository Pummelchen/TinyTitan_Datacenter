import Foundation
import XCTest
@testable import Runtime

final class UnshardedPrefillTests: XCTestCase {
    func testPrefillEmbedsEveryPromptTokenInOrder() throws {
        let weights = ScriptedWeights()
        let runner = UnshardedModelRunner(
            geometry: try UnshardedGeometryTests.validGeometry(), weightStore: weights
        )
        let state = UnshardedSessionState(geometry: runner.geometry)
        var trace = try ReferenceTrace()

        _ = try runner.prefill(tokens: [2, 3, 4], state: state, trace: &trace)

        XCTAssertEqual(weights.embeddingTokens, [2, 3, 4])
    }

    func testTraceRecordsRawGateUpForEveryRouteSlot() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let runner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        let state = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)

        _ = try runner.forward(token: 1, position: 0, state: state, trace: &trace)

        let routes = try XCTUnwrap(trace.layers.first { $0.name == "router.top10" }?.routes)
        for name in ["mlp.routed.gate", "mlp.routed.up"] {
            let entry = try XCTUnwrap(trace.layers.first { $0.name == name })
            XCTAssertEqual(
                entry.values,
                [Float](
                    repeating: 0, count: routes.count * geometry.expertIntermediate))
        }
    }

    func testRaggedPrefillMatchesSequentialResultsTraceStateAndDecodeExactly() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let tokens = [1, 2, 3]
        let sequentialState = UnshardedSessionState(geometry: geometry)
        var sequentialTrace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let sequentialRunner = UnshardedModelRunner(geometry: geometry, weightStore: NonzeroWeights())
        let expected = try tokens.enumerated().map {
            try sequentialRunner.forward(token: $1, position: $0, state: sequentialState, trace: &sequentialTrace)
        }

        let chunkedState = UnshardedSessionState(geometry: geometry)
        var chunkedTrace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let chunkedRunner = UnshardedModelRunner(geometry: geometry, weightStore: NonzeroWeights())
        var consumed = 0
        let actual: [Int] = try chunkedRunner.prefill(
            tokens: tokens, chunkSize: 2, state: chunkedState, trace: &chunkedTrace
        ) { result in
            try self.assertExactResult(result, expected[consumed])
            consumed += 1
        }
        XCTAssertEqual(consumed, expected.count)
        try assertExactTrace(chunkedTrace, sequentialTrace)
        assertExactState(chunkedState, sequentialState)

        let expectedDecode = try sequentialRunner.forward(
            token: 4, position: 3, state: sequentialState, trace: &sequentialTrace
        )
        let actualDecode = try chunkedRunner.forward(
            token: 4, position: 3, state: chunkedState, trace: &chunkedTrace
        )
        try assertExactResult(actualDecode, expectedDecode)
        try assertExactTrace(chunkedTrace, sequentialTrace)
        assertExactState(chunkedState, sequentialState)
        XCTAssertEqual(actual, [7, 7, 7])
    }

    func testContinuationPrefillPreservesExistingNonemptyStateAndTrace() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let initialState = UnshardedSessionState(geometry: geometry)
        var initialTrace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let initialRunner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        _ = try initialRunner.forward(token: 1, position: 0, state: initialState, trace: &initialTrace)

        let expectedState = UnshardedSessionState(geometry: geometry)
        expectedState.restore(initialState.snapshot())
        var expectedTrace = initialTrace
        let expectedRunner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        let expected = try [2, 3, 4].enumerated().map {
            try expectedRunner.forward(token: $1, position: $0 + 1, state: expectedState, trace: &expectedTrace)
        }

        let actualState = UnshardedSessionState(geometry: geometry)
        actualState.restore(initialState.snapshot())
        var actualTrace = initialTrace
        let actualRunner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        var consumed = 0
        let actual: [Int] = try actualRunner.prefill(
            tokens: [2, 3, 4], chunkSize: 1, state: actualState, trace: &actualTrace
        ) { result in
            try self.assertExactResult(result, expected[consumed])
            consumed += 1
        }
        XCTAssertEqual(consumed, expected.count)
        XCTAssertEqual(actual, expected.map(\.outputToken))
        try assertExactTrace(actualTrace, expectedTrace)
        assertExactState(actualState, expectedState)
        XCTAssertEqual(actualTrace.layers.filter { $0.name == "embedding.repeated" }.count, 4)
    }

    func testLatePrefillFailureRollsBackWholeRequestAndSuccessfulRetryMatchesClean() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let initialState = UnshardedSessionState(geometry: geometry)
        var initialTrace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let initialRunner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        _ = try initialRunner.forward(token: 1, position: 0, state: initialState, trace: &initialTrace)
        let savedState = initialState.snapshot()
        let savedTrace = initialTrace

        let failing = LateFailWeights()
        failing.failingName = "model.language_model.layers.3.self_attn.o_proj.weight"
        let runner = UnshardedModelRunner(geometry: geometry, weightStore: failing)
        let state = UnshardedSessionState(geometry: geometry)
        state.restore(savedState)
        var trace = savedTrace
        XCTAssertThrowsError(try runner.prefill(tokens: [2, 3, 4], chunkSize: 3, state: state, trace: &trace))
        XCTAssertEqual(state.nextPosition, 1)
        assertExactState(state, initialState)
        try assertExactTrace(trace, savedTrace)

        failing.didFail = false
        failing.matchingCalls = 0
        XCTAssertThrowsError(try runner.prefill(tokens: [2, 3, 4], chunkSize: 2, state: state, trace: &trace))
        XCTAssertEqual(state.nextPosition, 1)
        assertExactState(state, initialState)
        try assertExactTrace(trace, savedTrace)

        failing.failingName = nil
        let retried = try runner.prefill(tokens: [2, 3, 4], chunkSize: 2, state: state, trace: &trace)
        let cleanState = UnshardedSessionState(geometry: geometry)
        cleanState.restore(savedState)
        var cleanTrace = savedTrace
        let cleanRunner = UnshardedModelRunner(geometry: geometry, weightStore: ScriptedWeights())
        let clean = try cleanRunner.prefill(tokens: [2, 3, 4], chunkSize: 1, state: cleanState, trace: &cleanTrace)
        XCTAssertEqual(retried, clean)
        try assertExactTrace(trace, cleanTrace)
        assertExactState(state, cleanState)
    }

    func testPrefillRejectsInvalidRequestsBeforeMutation() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let runner = UnshardedModelRunner(geometry: geometry)
        let state = UnshardedSessionState(geometry: geometry)
        state.residual[0] = 3
        state.nextPosition = 32767
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        try trace.record(layer: 0, position: 3, name: "existing", values: [2])
        let savedState = state.snapshot()
        let savedTrace = trace
        let invalid: [([Int], Int, UnshardedModelRunnerError)] = [
            ([], 1, .emptyPrefill),
            ([1], 0, .invalidChunkSize(0)),
            ([1], -2, .invalidChunkSize(-2)),
            ([-1], 1, .invalidToken(-1)),
            ([geometry.vocabSize], 1, .invalidToken(geometry.vocabSize)),
            ([1, 2], 1, .contextOverflow)
        ]
        for (tokens, chunkSize, expected) in invalid {
            XCTAssertThrowsError(
                try runner.prefill(
                    tokens: tokens, chunkSize: chunkSize, state: state, trace: &trace
                )
            ) { XCTAssertEqual($0 as? UnshardedModelRunnerError, expected) }
            XCTAssertEqual(state.snapshot(), savedState)
            XCTAssertEqual(trace, savedTrace)
        }
    }

    func testContext32767AcceptsFinalTokenAnd32768RejectsDecodeBeforeMutation() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let state = UnshardedSessionState(geometry: geometry)
        state.nextPosition = 32767
        state.residual[0] = 1
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        let runner = UnshardedModelRunner(geometry: geometry)
        try runner.validatePrefill(tokens: [2], chunkSize: 1, state: state)
        XCTAssertEqual(state.nextPosition, 32767)
        state.nextPosition = 32768
        let savedState = state.snapshot()
        let savedTrace = trace
        XCTAssertThrowsError(try runner.validatePrefill(tokens: [3], chunkSize: 1, state: state)) {
            XCTAssertEqual($0 as? UnshardedModelRunnerError, .contextOverflow)
        }
        XCTAssertThrowsError(try runner.forward(token: 3, position: 32768, state: state, trace: &trace)) {
            XCTAssertEqual($0 as? UnshardedModelRunnerError, .contextOverflow)
        }
        XCTAssertEqual(state.snapshot(), savedState)
        XCTAssertEqual(trace, savedTrace)
        XCTAssertThrowsError(try runner.prefill(tokens: [3], chunkSize: 1, state: state, trace: &trace)) {
            XCTAssertEqual($0 as? UnshardedModelRunnerError, .contextOverflow)
        }
        XCTAssertEqual(state.snapshot(), savedState)
        XCTAssertEqual(trace, savedTrace)
    }

    func testBoundedTraceRetainsSelectedDetailsAndOnlyDiscreteMetadataElsewhere() throws {
        var trace = try ReferenceTrace(policy: .bounded(selectedPositions: [0, 2]))
        let routes = [UnshardedRoute(expertID: 4, weight: 0.5)]
        try trace.record(layer: 0, position: 0, name: "attention.output", values: [1, 2])
        try trace.record(layer: 0, position: 1, name: "attention.output", values: [3, 4])
        try trace.record(layer: 7, position: 1, name: "router.top10", values: [0.5], routes: routes)
        try trace.record(layer: 7, position: 1, name: "qsa.selection", values: [9], qsaSelections: [0, 1])
        try trace.record(layer: 1, position: 1, name: "ple.rows", values: [5], pleRows: 5)
        XCTAssertEqual(trace.layers.count, 4)
        XCTAssertFalse(trace.layers[0].valuesOmitted)
        XCTAssertEqual(trace.layers[1].values, [Float]())
        XCTAssertEqual(trace.layers[1].shape, [1])
        XCTAssertTrue(trace.layers[1].valuesOmitted)
        XCTAssertEqual(trace.layers[1].routes, routes)
        XCTAssertEqual(trace.layers[2].qsaSelections, [0, 1])
        XCTAssertEqual(trace.layers[3].pleRows, 5)
        let decoded = try JSONDecoder().decode(ReferenceTrace.self, from: JSONEncoder().encode(trace))
        XCTAssertEqual(decoded, trace)
        XCTAssertThrowsError(try trace.record(layer: 7, position: 1, name: "router.top10", values: [1])) {
            XCTAssertEqual($0 as? ReferenceTraceError, .duplicateEntry(layer: 7, name: "router.top10"))
        }
        XCTAssertThrowsError(try ReferenceTrace(policy: .bounded(selectedPositions: [-1]))) {
            XCTAssertEqual($0 as? ReferenceTraceError, .invalidSelectedPosition(-1))
        }
    }

    func testTraceDuplicateIndexHandlesManyUniqueEntries() throws {
        var trace = try ReferenceTrace()
        for position in 0..<2_000 {
            try trace.record(layer: 0, position: position, name: "router.top10", values: [1])
        }
        XCTAssertEqual(trace.layers.count, 2_000)
        XCTAssertThrowsError(try trace.record(layer: 0, position: 1_999, name: "router.top10", values: [1]))
    }

    func testBoundedTraceFailsClosedAtEntryLimitForSynthetic32KStream() throws {
        let limits = ReferenceTrace.TraceLimits(
            maxEntries: 64, maxBytes: 1_000_000, maxSelections: 1_000, maxSelectedPositions: 2
        )
        var trace = try ReferenceTrace(policy: .bounded(selectedPositions: [0, 1], limits: limits))
        let routes = [UnshardedRoute(expertID: 0, weight: 1), UnshardedRoute(expertID: 1, weight: 0)]
        XCTAssertThrowsError(
            try {
                for position in 0..<32768 {
                    try trace.record(layer: 0, position: position, name: "router.top10", values: [1, 0], routes: routes)
                }
            }()
        ) { XCTAssertEqual($0 as? ReferenceTraceError, .entryLimitExceeded) }
        XCTAssertEqual(trace.layers.count, 64)
        XCTAssertEqual(trace.usage.entryCount, 64)
        XCTAssertEqual(trace.usage.selectionCount, 128)
        XCTAssertLessThanOrEqual(trace.usage.estimatedBytes, limits.maxBytes)
        XCTAssertEqual(trace.layers.last?.position, 63)
    }

    func testBoundedTraceEnforcesByteAndSelectionLimitsBeforeAppend() throws {
        let byteLimits = ReferenceTrace.TraceLimits(
            maxEntries: 10, maxBytes: 256, maxSelections: 100, maxSelectedPositions: 1
        )
        var byteTrace = try ReferenceTrace(policy: .bounded(selectedPositions: [0], limits: byteLimits))
        XCTAssertThrowsError(
            try byteTrace.record(
                layer: 0, position: 0, name: "attention.output", values: [Float](repeating: 1, count: 256)
            )
        ) { XCTAssertEqual($0 as? ReferenceTraceError, .byteLimitExceeded) }
        XCTAssertTrue(byteTrace.layers.isEmpty)
        XCTAssertEqual(byteTrace.usage, .zero)

        let selectionLimits = ReferenceTrace.TraceLimits(
            maxEntries: 100, maxBytes: 100_000, maxSelections: 6, maxSelectedPositions: 0
        )
        var selectionTrace = try ReferenceTrace(policy: .bounded(selectedPositions: [], limits: selectionLimits))
        let routes = (0..<4).map { UnshardedRoute(expertID: $0, weight: 0.25) }
        try selectionTrace.record(layer: 0, position: 0, name: "router.top10", values: [0.25], routes: routes)
        XCTAssertThrowsError(
            try selectionTrace.record(
                layer: 3, position: 0, name: "qsa.selection", values: [1], qsaSelections: [0, 1, 2]
            )
        ) { XCTAssertEqual($0 as? ReferenceTraceError, .selectionLimitExceeded) }
        XCTAssertEqual(selectionTrace.layers.count, 1)
        XCTAssertEqual(selectionTrace.usage.selectionCount, 4)
        XCTAssertThrowsError(
            try ReferenceTrace(
                policy: .bounded(
                    selectedPositions: [0, 1],
                    limits: ReferenceTrace.TraceLimits(maxEntries: 1, maxBytes: 1, maxSelections: 1, maxSelectedPositions: 1)
                ))
        ) { XCTAssertEqual($0 as? ReferenceTraceError, .selectedPositionLimitExceeded) }
        XCTAssertThrowsError(
            try ReferenceTrace(
                policy: .bounded(
                    selectedPositions: [],
                    limits: ReferenceTrace.TraceLimits(maxEntries: -1, maxBytes: 1, maxSelections: 1, maxSelectedPositions: 1)
                ))
        ) { XCTAssertEqual($0 as? ReferenceTraceError, .invalidLimits) }
    }

    private func assertExactResult(
        _ actual: UnshardedForwardResult, _ expected: UnshardedForwardResult,
        file: StaticString = #filePath, line: UInt = #line
    ) throws {
        XCTAssertEqual(actual.outputToken, expected.outputToken, file: file, line: line)
        XCTAssertEqual(actual.finalLogits.map(\.bitPattern), expected.finalLogits.map(\.bitPattern), file: file, line: line)
    }

    private func assertExactTrace(
        _ actual: ReferenceTrace, _ expected: ReferenceTrace, file: StaticString = #filePath, line: UInt = #line
    ) throws {
        XCTAssertNil(try ReferenceTrace.firstDivergence(expected: expected, actual: actual), file: file, line: line)
        XCTAssertEqual(actual.finalLogits.map(\.bitPattern), expected.finalLogits.map(\.bitPattern), file: file, line: line)
        XCTAssertEqual(actual.layers.count, expected.layers.count, file: file, line: line)
        for (left, right) in zip(actual.layers, expected.layers) {
            XCTAssertEqual(left.values.map(\.bitPattern), right.values.map(\.bitPattern), file: file, line: line)
            XCTAssertEqual(
                left.routes.map { $0.weight.bitPattern }, right.routes.map { $0.weight.bitPattern },
                file: file, line: line
            )
        }
    }

    private func assertExactState(
        _ actual: UnshardedSessionState, _ expected: UnshardedSessionState, file: StaticString = #filePath, line: UInt = #line
    ) {
        let left = actual.snapshot(), right = expected.snapshot()
        XCTAssertEqual(left.nextPosition, right.nextPosition, file: file, line: line)
        XCTAssertEqual(left.pleTokens, right.pleTokens, file: file, line: line)
        XCTAssertEqual(left.residual.map(\.bitPattern), right.residual.map(\.bitPattern), file: file, line: line)
        XCTAssertEqual(left.pleHistory.map { $0.map(\.bitPattern) }, right.pleHistory.map { $0.map(\.bitPattern) }, file: file, line: line)
        XCTAssertEqual(Set(left.gdn.keys), Set(right.gdn.keys), file: file, line: line)
        for layer in left.gdn.keys {
            XCTAssertEqual(
                left.gdn[layer]?.recurrence.map(\.bitPattern), right.gdn[layer]?.recurrence.map(\.bitPattern), file: file, line: line)
            XCTAssertEqual(
                left.gdn[layer]?.convolution.map(\.bitPattern), right.gdn[layer]?.convolution.map(\.bitPattern), file: file, line: line)
        }
        XCTAssertEqual(Set(left.qsa.keys), Set(right.qsa.keys), file: file, line: line)
        for layer in left.qsa.keys {
            XCTAssertEqual(left.qsa[layer]?.keys.map(\.bitPattern), right.qsa[layer]?.keys.map(\.bitPattern), file: file, line: line)
            XCTAssertEqual(left.qsa[layer]?.values.map(\.bitPattern), right.qsa[layer]?.values.map(\.bitPattern), file: file, line: line)
            XCTAssertEqual(
                left.qsa[layer]?.rawCurrentBlock.map { $0.map(\.bitPattern) },
                right.qsa[layer]?.rawCurrentBlock.map { $0.map(\.bitPattern) }, file: file, line: line)
            XCTAssertEqual(
                left.qsa[layer]?.pooledIndexerKeys.map { $0.map(\.bitPattern) },
                right.qsa[layer]?.pooledIndexerKeys.map { $0.map(\.bitPattern) }, file: file, line: line)
            XCTAssertEqual(left.qsa[layer]?.finalizedPositions, right.qsa[layer]?.finalizedPositions, file: file, line: line)
        }
    }
}

final class LateFailWeights: ScriptedWeights {
    var matchingCalls = 0

    override func q8GEMV(named name: String, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        if name == failingName, !didFail {
            matchingCalls += 1
            if matchingCalls == 2 {
                didFail = true
                throw UnshardedOperatorError.missingTensor("injected late: " + name)
            }
            return [Float](repeating: 0, count: rows)
        }
        return try super.q8GEMV(named: name, rows: rows, columns: columns, input: input)
    }
}
