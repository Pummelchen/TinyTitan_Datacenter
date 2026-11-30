import Foundation
import XCTest
@testable import Runtime

final class UnshardedRunnerOptionsTests: XCTestCase {
    func testReferenceOptionsRequireRawInputAndContainedTrace() throws {
        let root = URL(fileURLWithPath: "/Users/node1/Downloads/TTDD", isDirectory: true)
        let options = try ReferenceCommandOptions.parse([
            "--source", "/Users/node1/Downloads/TTDD/models/source",
            "--prompt", "raw prompt", "--trace", "traces/reference.json",
        ], ttddRoot: root)
        XCTAssertEqual(options.prompt, "raw prompt")
        XCTAssertNil(options.tokenIDs)
        XCTAssertEqual(options.traceOutput.path, "/Users/node1/Downloads/TTDD/traces/reference.json")
        XCTAssertThrowsError(try ReferenceCommandOptions.parse(["--source", "x", "--trace", "x"], ttddRoot: root))
        XCTAssertThrowsError(try ReferenceCommandOptions.parse([
            "--source", "x", "--prompt", "x", "--token-ids", "1,2", "--trace", "x",
        ], ttddRoot: root))
        XCTAssertThrowsError(try ReferenceCommandOptions.parse([
            "--source", "x", "--token-ids", "1,2", "--trace", "/tmp/reference.json",
        ], ttddRoot: root)) { XCTAssertEqual($0 as? ReferenceCommandError, .traceOutsideTTDD) }
    }

    func testForwardIsBlockedBeforeStateMutationOrModelExecution() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let runner = UnshardedModelRunner(geometry: geometry)
        let state = UnshardedSessionState(geometry: geometry)
        var trace = ReferenceTrace(vocabSize: geometry.vocabSize)
        XCTAssertThrowsError(try runner.forward(token: 0, position: 0, state: state, trace: &trace)) {
            guard case UnshardedModelRunnerError.blocked(let operators)? = $0 as? UnshardedModelRunnerError else {
                return XCTFail("unexpected error: \($0)")
            }
            XCTAssertEqual(operators, UnshardedModelRunner.missingOperators)
        }
        XCTAssertEqual(state.residual, [Float16](repeating: 0, count: 4 * 2560))
        XCTAssertTrue(state.gdnStates.isEmpty)
        XCTAssertTrue(state.qsaStates.isEmpty)
        XCTAssertTrue(trace.layers.isEmpty)
        XCTAssertTrue(trace.finalLogits.isEmpty)
    }

    func testRunnerDeclaresExactBlockingOperators() {
        let missing = UnshardedModelRunner.missingOperators
        XCTAssertTrue(missing.contains("hcReadProjectionAndDownMix"))
        XCTAssertTrue(missing.contains("qsaProjectionFP16KVAndSparseAttention"))
        XCTAssertTrue(missing.contains("wholeExpertQ4GEMVAndOrderedMoEAccumulation"))
        XCTAssertTrue(missing.contains("finalHCMixerAndLMHeadGEMV"))
    }
}
