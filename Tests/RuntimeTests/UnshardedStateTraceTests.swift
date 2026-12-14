import Foundation
import XCTest
@testable import Runtime

final class UnshardedStateTraceTests: XCTestCase {
    func testStateStartsZeroedAndRetainsNonzeroRecurrenceAndPLEHistory() throws {
        let state = UnshardedSessionState(geometry: try UnshardedGeometryTests.validGeometry())
        XCTAssertEqual(state.residual, [Float16](repeating: 0, count: 4 * 2560))
        XCTAssertTrue(state.gdnStates.isEmpty)
        XCTAssertTrue(state.qsaStates.isEmpty)
        let gdn = state.gdn(layer: 0)
        XCTAssertEqual(gdn.recurrence, [Float](repeating: 0, count: 48 * 128 * 128))
        XCTAssertEqual(gdn.convolution, [Float16](repeating: 0, count: (16 * 128 * 2 + 48 * 128) * 3))
        gdn.recurrence[17] = 0.75
        XCTAssertEqual(state.gdn(layer: 0).recurrence[17], 0.75)
        for position in 0..<5 {
            try state.appendPLE(token: position, normalized: [Float16](repeating: Float16(position + 1), count: 4 * 2560))
        }
        XCTAssertEqual(state.pleHistory.count, 9)
        XCTAssertEqual(state.pleHistory[4], [Float16](repeating: 1, count: 4 * 2560))
        XCTAssertEqual(state.pleHistory[8], [Float16](repeating: 5, count: 4 * 2560))
        try state.appendPLE(token: state.geometry.eosTokenID, normalized: [Float16](repeating: 6, count: 4 * 2560))
        XCTAssertTrue(state.lastTokenWasEOS)
        XCTAssertEqual(state.pleTokens, [0, 1, 2, 3, 4, state.geometry.eosTokenID])
    }

    func testQSAUsesFP16KVAndEvictsRawKeysOnlyAfterFinalizedPool() throws {
        let state = UnshardedSessionState(geometry: try UnshardedGeometryTests.validGeometry())
        for position in 0..<5 {
            try state.appendQSA(
                layer: 3,
                keys: [Float](repeating: Float(position + 1), count: 2 * 256),
                values: [Float](repeating: Float(position + 2), count: 2 * 256),
                indexerKeys: [Float](repeating: Float(position + 1), count: 128)
            )
            if position < 3 { XCTAssertEqual(state.qsa(layer: 3).rawCurrentBlock.count, position + 1) }
        }
        let qsa = state.qsa(layer: 3)
        XCTAssertEqual(qsa.keys.count, 5 * 2 * 256)
        XCTAssertEqual(qsa.values.count, 5 * 2 * 256)
        XCTAssertEqual(qsa.pooledIndexerKeys.count, 1)
        XCTAssertEqual(qsa.pooledIndexerKeys[0], [Float16](repeating: 2.5, count: 128))
        XCTAssertEqual(qsa.rawCurrentBlock.count, 1)
        XCTAssertEqual(qsa.rawCurrentBlock[0], [Float16](repeating: 5, count: 128))
        XCTAssertEqual(qsa.finalizedPositions, 4)
    }

    func testTraceShapeCheckingAndFirstDivergence() throws {
        var expected = try ReferenceTrace()
        try expected.record(layer: 0, name: "attention.output", values: [1, 2])
        try expected.record(layer: 1, name: "ple.rows", values: [3], qsaSelections: [], pleRows: 16)
        try expected.setFinalLogits(Self.logits([1, 2, 3, 4]))
        var actual = expected
        try actual.setFinalLogits(Self.logits([1, 2, 3, 5]))
        XCTAssertEqual(try ReferenceTrace.firstDivergence(expected: expected, actual: actual), "final.logits[3]: expected 4.0, actual 5.0")
        XCTAssertThrowsError(try actual.record(layer: 0, name: "attention.output", values: [9]))
        var nonFinite = expected
        try nonFinite.setFinalLogits(Self.logits([1, 2, .nan, 4]))
        XCTAssertEqual(
            try ReferenceTrace.firstDivergence(expected: expected, actual: nonFinite),
            "final.logits[2]: expected 3.0, actual nan"
        )
        for tolerance in [Float.nan, .infinity, -1] {
            XCTAssertThrowsError(
                try ReferenceTrace.firstDivergence(
                    expected: expected, actual: actual, tolerance: tolerance
                )
            ) { XCTAssertEqual($0 as? ReferenceTraceError, .invalidTolerance) }
        }
    }

    func testTraceRejectsEmptyMissingLogitsAndWrongVocabulary() throws {
        XCTAssertThrowsError(try ReferenceTrace(vocabSize: 4)) {
            XCTAssertEqual($0 as? ReferenceTraceError, .invalidVocabSize(expected: 248320, actual: 4))
        }
        let empty = try ReferenceTrace()
        XCTAssertThrowsError(try ReferenceTrace.firstDivergence(expected: empty, actual: empty)) {
            XCTAssertEqual($0 as? ReferenceTraceError, .missingFinalLogits)
        }
        var complete = empty
        try complete.setFinalLogits(Self.logits([]))
        XCTAssertThrowsError(try ReferenceTrace.firstDivergence(expected: complete, actual: empty)) {
            XCTAssertEqual($0 as? ReferenceTraceError, .missingFinalLogits)
        }
        XCTAssertEqual(try ReferenceTrace.firstDivergence(expected: complete, actual: complete), nil)
    }

    func testTraceRejectsMalformedDecodedEntryWithoutZipTruncation() throws {
        var expected = try ReferenceTrace()
        try expected.record(layer: 0, name: "attention.output", values: [1, 2])
        try expected.setFinalLogits(Self.logits([]))
        let object: [String: Any] = [
            "vocabSize": 248320,
            "layers": [
                [
                    "layer": 0, "name": "attention.output", "shape": [2], "values": [1],
                    "routes": [], "qsaSelections": [], "pleRows": NSNull()
                ]
            ],
            "finalLogits": Self.logits([])
        ]
        let malformed = try JSONDecoder().decode(ReferenceTrace.self, from: JSONSerialization.data(withJSONObject: object))
        XCTAssertThrowsError(try ReferenceTrace.firstDivergence(expected: expected, actual: malformed)) {
            XCTAssertEqual($0 as? ReferenceTraceError, .invalidEntryShape(layer: 0, name: "attention.output"))
        }
    }

    private static func logits(_ prefix: [Float]) -> [Float] {
        prefix + [Float](repeating: 0, count: 248320 - prefix.count)
    }

    func testCompleteLayerScheduleHasNoExtraNormPlusOne() throws {
        XCTAssertEqual(
            UnshardedLayerExecutor.schedule(layer: 0, kind: .gdn),
            [
                .attentionHCRead, .gdn, .attentionHCWrite, .mlpHCRead,
                .routerTop10, .orderedRoutedSlots, .sigmoidGatedShared, .mlpHCWrite
            ])
        XCTAssertEqual(
            UnshardedLayerExecutor.schedule(layer: 1, kind: .gdn),
            [
                .ple, .attentionHCRead, .gdn, .attentionHCWrite, .mlpHCRead,
                .routerTop10, .orderedRoutedSlots, .sigmoidGatedShared, .mlpHCWrite
            ])
        XCTAssertEqual(
            UnshardedLayerExecutor.schedule(layer: 3, kind: .qsa),
            [
                .attentionHCRead, .qsa, .attentionHCWrite, .mlpHCRead,
                .routerTop10, .orderedRoutedSlots, .sigmoidGatedShared, .mlpHCWrite
            ])
    }
}
