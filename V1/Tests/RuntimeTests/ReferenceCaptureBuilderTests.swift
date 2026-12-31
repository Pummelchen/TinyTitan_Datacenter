import XCTest
@testable import Runtime

final class ReferenceCaptureBuilderTests: XCTestCase {
    func testBuildsNormalizedCaptureFromPositionedTrace() throws {
        var trace = try ReferenceTrace()
        try trace.record(layer: -1, position: 0, name: "embedding.repeated", values: [0.25, -1])
        try trace.record(layer: 1, position: 0, name: "ple.rows", values: [17, 4], pleRows: 2)
        try trace.record(
            layer: 2, position: 0, name: "router.top10", values: [0.75, 0.25],
            routes: [UnshardedRoute(expertID: 7, weight: 0.75), UnshardedRoute(expertID: 3, weight: 0.25)])
        try trace.record(layer: 2, position: 0, name: "router.logits", values: [0.5, -2, 3.25])
        try trace.record(
            layer: 3, position: 0, name: "qsa.selection", values: [3.5, -1], qsaSelections: [0, 2])
        try trace.record(layer: 0, position: 0, name: "gdn.qkv", values: [9])
        try trace.record(layer: 2, position: 0, name: "mlp.routed", values: [9])
        try trace.record(layer: 2, position: 0, name: "mlp.routed.activations", values: [1, 2, 3, 4])
        try trace.record(layer: 2, position: 0, name: "mlp.routed.gate", values: [0.5, -1, 2.5, 3])
        try trace.record(layer: 2, position: 0, name: "mlp.routed.up", values: [4, 5, -6, 7])
        try trace.record(layer: 3, position: 0, name: "qsa.gated", values: [9])
        try trace.record(layer: 1, position: 0, name: "ple.residual", values: [9])
        try trace.record(layer: 48, position: 0, name: "final.mixer", values: [1, 2])
        try trace.setFinalLogits([1, -2] + [Float](repeating: 0, count: ReferenceTrace.requiredVocabSize - 2))

        let capture = try ReferenceCapture(
            trace: trace, promptTokenIDs: [11], generatedTokenIDs: [])
        XCTAssertEqual(capture.promptTokenIDs, [11])
        XCTAssertEqual(capture.generatedTokenIDs, [])
        XCTAssertEqual(capture.positions.count, 1)
        let position = capture.positions[0]
        XCTAssertEqual(position.inputTokenID, 11)
        XCTAssertEqual(position.routes, [2: [7, 3]])
        XCTAssertEqual(position.qsa, [3: [0, 2]])
        XCTAssertEqual(position.ple, PLEParityDecision(inputTokenID: 11, rowIDs: [17, 4]))
        XCTAssertEqual(
            position.tensors.map(\.name),
            [
                "embedding.repeated", "layer2.router.weights", "layer2.router.logits",
                "layer3.qsa.scores", "layer2.mlp.routed.activations", "layer2.mlp.routed.gate",
                "layer2.mlp.routed.up", "final.mixer", "final.logits"
            ])
        XCTAssertEqual(
            position.tensors.map(\.quantity),
            [.fp16, .fp16, .fp32, .qsaScore, .fp16, .fp32, .fp32, .fp16, .logits])
    }

    func testBoundedTraceRetainsExactPLERowsOutsideTensorProbePositions() throws {
        var trace = try ReferenceTrace(policy: .bounded(selectedPositions: [1]))
        try trace.record(layer: 1, position: 0, name: "ple.rows", values: [17, 4], pleRows: 2)
        try trace.setFinalLogits([Float](repeating: 0, count: ReferenceTrace.requiredVocabSize))
        let capture = try ReferenceCapture(trace: trace, promptTokenIDs: [11], generatedTokenIDs: [])
        XCTAssertEqual(capture.positions[0].ple, PLEParityDecision(inputTokenID: 11, rowIDs: [17, 4]))
        XCTAssertTrue(capture.positions[0].tensors.isEmpty)
    }

    func testUsesBoundedPerPositionLogitsWithoutRetainingOtherPositions() throws {
        var trace = try ReferenceTrace(policy: .bounded(selectedPositions: [0, 2]))
        for position in 0...2 {
            try trace.record(layer: -1, position: position, name: "embedding.repeated", values: [1])
            try trace.record(layer: 48, position: position, name: "final.mixer", values: [1])
            try trace.record(layer: 1, position: position, name: "ple.rows", values: [4], pleRows: 1)
        }
        try trace.setFinalLogits([Float](repeating: 9, count: ReferenceTrace.requiredVocabSize))
        let logits = [
            0: [Float](repeating: 1, count: ReferenceTrace.requiredVocabSize),
            2: [Float](repeating: 2, count: ReferenceTrace.requiredVocabSize)
        ]
        let capture = try ReferenceCapture(
            trace: trace, promptTokenIDs: [10, 11, 12], generatedTokenIDs: [],
            logitsByPosition: logits)
        XCTAssertEqual(capture.positions[0].tensors.last?.name, "embedding.repeated")
        XCTAssertFalse(capture.positions[0].tensors.contains(where: { $0.name == "final.logits" }))
        XCTAssertFalse(capture.positions[0].tensors.contains(where: { $0.name == "final.mixer" }))
        XCTAssertFalse(capture.positions[1].tensors.contains(where: { $0.name == "final.logits" }))
        XCTAssertEqual(capture.positions[2].tensors.last?.values[0], 2)
    }

    func testBoundedTraceLimitsDetailsToLayersZeroThroughThree() throws {
        let trace = try ReferenceTrace(policy: .bounded(selectedPositions: [0]))
        XCTAssertTrue(trace.shouldRecordDetail(layer: 3, position: 0, name: "attention.output"))
        XCTAssertFalse(trace.shouldRecordDetail(layer: 4, position: 0, name: "attention.output"))
        XCTAssertTrue(trace.shouldRecordDetail(layer: 47, position: 0, name: "entry"))
        XCTAssertTrue(trace.shouldRecordDetail(layer: 47, position: 0, name: "router.logits"))
        XCTAssertTrue(trace.shouldRecordDetail(layer: 47, position: 0, name: "qsa.selection"))
    }

    func testLargePLERowIDsSurviveBoundedTraceRoundTripAndCompareExactly() throws {
        let policy = ReferenceTrace.RetentionPolicy.bounded(selectedPositions: [])
        var trace = try ReferenceTrace(policy: policy)
        let rows = [5_727_835, 66_434_789, 305_180_972]
        try trace.recordPLERows(layer: 1, position: 0, rows: rows)

        let decoded = try JSONDecoder().decode(ReferenceTrace.self, from: JSONEncoder().encode(trace))
        XCTAssertEqual(decoded.usage, trace.usage)
        XCTAssertEqual(decoded.usage.selectionCount, rows.count)
        let capture = try ReferenceCapture(trace: decoded, promptTokenIDs: [100], generatedTokenIDs: [])
        XCTAssertEqual(capture.positions.first?.ple?.rowIDs, rows.map(UInt32.init))

        var neighbor = try ReferenceTrace(policy: policy)
        try neighbor.recordPLERows(layer: 1, position: 0, rows: [5_727_835, 66_434_788, 305_180_972])
        XCTAssertEqual(trace.layers[0].values, neighbor.layers[0].values)
        let changed = try ReferenceCapture(trace: neighbor, promptTokenIDs: [100], generatedTokenIDs: [])
        XCTAssertNotNil(try ReferenceParityComparator.firstDivergence(expected: capture, actual: changed))
    }

    func testRejectsLegacyPLERowIDsWhereBinary32CouldHaveRoundedAnInteger() throws {
        var trace = try ReferenceTrace()
        try trace.record(layer: 1, position: 0, name: "ple.rows", values: [16_777_216], pleRows: 1)
        XCTAssertThrowsError(try ReferenceCapture(trace: trace, promptTokenIDs: [100], generatedTokenIDs: []))
    }

    func testRejectsNonIntegralAndNegativeDiscreteValues() throws {
        for value in [Float(1.5), -1, Float(UInt32.max) + 1] {
            var trace = try ReferenceTrace()
            try trace.record(layer: 1, position: 0, name: "ple.rows", values: [value], pleRows: 1)
            try trace.setFinalLogits([Float](repeating: 0, count: ReferenceTrace.requiredVocabSize))
            XCTAssertThrowsError(
                try ReferenceCapture(
                    trace: trace, promptTokenIDs: [11], generatedTokenIDs: []))
        }
    }
}
