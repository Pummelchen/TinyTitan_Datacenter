import XCTest
@testable import Runtime

final class ReferenceParityComparatorTests: XCTestCase {
    func testIdenticalCapturePasses() throws {
        let capture = Self.capture()
        XCTAssertNil(try ReferenceParityComparator.firstDivergence(expected: capture, actual: capture))
    }

    func testRelativeAndAbsoluteToleranceIsAppliedPerQuantity() throws {
        let expected = Self.capture()
        var actual = Self.capture()
        actual.positions[0].tensors[0].values[0] = 1.0005
        XCTAssertNil(try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual))
        actual.positions[0].tensors[0].values[0] = 1.02
        XCTAssertEqual(
            try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual),
            "position 1 tensor activation[0]: expected 1.0, actual 1.02"
        )
    }

    func testLogitUsesItsOwnToleranceNotActivationTolerance() throws {
        let expected = Self.capture()
        var actual = Self.capture()
        actual.positions[0].tensors[1].values[0] = 1.006
        XCTAssertNil(try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual))
    }

    func testTokenRouteQSAAndPLEDecisionsAreExact() {
        for mutation in [Mutation.route, .qsa, .ple, .generatedToken] {
            let expected = Self.capture()
            var actual = Self.capture()
            switch mutation {
            case .route: actual.positions[0].routes[2] = [1, 0]
            case .qsa: actual.positions[0].qsa[3] = [4, 5]
            case .ple: actual.positions[0].ple?.rowIDs = [9]
            case .generatedToken: actual.generatedTokenIDs[0] = 999
            }
            XCTAssertNotNil(try? ReferenceParityComparator.firstDivergence(expected: expected, actual: actual))
        }
    }

    func testMissingPositionAndTensorFailClosed() throws {
        let expected = Self.capture()
        var actual = Self.capture()
        actual.positions.removeAll()
        XCTAssertEqual(try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual), "position coverage differs")
        actual = expected
        actual.positions[0].tensors.removeFirst()
        XCTAssertTrue(
            try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual)?.hasPrefix(
                "position 1 tensor coverage differs") == true)
    }

    func testCoverageDiagnosticNamesMissingAndUnexpectedTensors() throws {
        let expected = Self.capture()
        var actual = Self.capture()
        actual.positions[0].tensors[0] = ReferenceTensor(
            name: "unexpected", quantity: .fp16, values: [1, 2])
        let difference = try ReferenceParityComparator.firstDivergence(expected: expected, actual: actual)
        XCTAssertTrue(difference?.contains("missing=[activation]") == true)
        XCTAssertTrue(difference?.contains("unexpected=[unexpected]") == true)
    }

    func testWrongShapeAndNonFiniteValuesFail() throws {
        let expected = Self.capture()
        var wrongShape = Self.capture()
        wrongShape.positions[0].tensors[0].values.append(1)
        XCTAssertTrue(try ReferenceParityComparator.firstDivergence(expected: expected, actual: wrongShape)?.contains("shape") == true)
        var nonFinite = Self.capture()
        nonFinite.positions[0].tensors[0].values[0] = .nan
        XCTAssertThrowsError(try ReferenceParityComparator.firstDivergence(expected: expected, actual: nonFinite))
    }

    func testEmptyCaptureIsNotParityEvidence() throws {
        let empty = ReferenceCapture(promptTokenIDs: [1], generatedTokenIDs: [], positions: [])
        XCTAssertEqual(
            try ReferenceParityComparator.firstDivergence(expected: empty, actual: empty),
            "no positions captured"
        )
    }

    func testCaptureJSONRoundTrips() throws {
        let capture = Self.capture()
        let encoded = try JSONEncoder().encode(capture)
        XCTAssertEqual(try JSONDecoder().decode(ReferenceCapture.self, from: encoded), capture)
    }

    func testInvalidToleranceIsRejected() {
        XCTAssertThrowsError(try ReferenceTolerance(absolute: -.infinity, relative: 1))
        XCTAssertThrowsError(try ReferenceTolerance(absolute: 1, relative: .nan))
    }

    private enum Mutation { case route, qsa, ple, generatedToken }

    private static func capture() -> ReferenceCapture {
        ReferenceCapture(
            promptTokenIDs: [10, 11], generatedTokenIDs: [12],
            positions: [
                ReferencePosition(
                    position: 1, inputTokenID: 11,
                    tensors: [
                        ReferenceTensor(name: "activation", quantity: .fp16, values: [1, 2]),
                        ReferenceTensor(name: "logits", quantity: .logits, values: [1, 3])
                    ],
                    routes: [2: [0, 1]], qsa: [3: [2, 4]],
                    ple: PLEParityDecision(inputTokenID: 11, rowIDs: [4, 8])
                )
            ]
        )
    }
}
