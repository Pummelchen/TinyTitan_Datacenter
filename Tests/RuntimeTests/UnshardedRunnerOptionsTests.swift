import Darwin
import Foundation
import XCTest
@testable import Runtime

final class UnshardedRunnerOptionsTests: XCTestCase {
    func testReferenceOptionsRequireRawInputAndContainedTrace() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("ttdd-options-\(UUID().uuidString)", isDirectory: true)
        let root = base.appendingPathComponent("TTDD", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        let options = try ReferenceCommandOptions.parse([
            "--source", "/Users/node1/Downloads/TTDD/models/source",
            "--prompt", "raw prompt", "--trace", "traces/reference.json",
        ], ttddRoot: root)
        XCTAssertEqual(options.prompt, "raw prompt")
        XCTAssertNil(options.tokenIDs)
        XCTAssertEqual(options.traceOutput.path, Self.canonical(root) + "/traces/reference.json")
        var isDirectory: ObjCBool = false
        XCTAssertTrue(FileManager.default.fileExists(atPath: options.traceOutput.deletingLastPathComponent().path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue)
        XCTAssertThrowsError(try ReferenceCommandOptions.parse(["--source", "x", "--trace", "x"], ttddRoot: root))
        XCTAssertThrowsError(try ReferenceCommandOptions.parse([
            "--source", "x", "--prompt", "x", "--token-ids", "1,2", "--trace", "x",
        ], ttddRoot: root))
        XCTAssertThrowsError(try ReferenceCommandOptions.parse([
            "--source", "x", "--token-ids", "1,2", "--trace", "/tmp/reference.json",
        ], ttddRoot: root)) { XCTAssertEqual($0 as? ReferenceCommandError, .traceOutsideTTDD) }
    }


    func testTraceOutputRejectsExistingAndAbsentSymlinkEscapes() throws {
        let base = FileManager.default.temporaryDirectory.appendingPathComponent("ttdd-links-\(UUID().uuidString)", isDirectory: true)
        let root = base.appendingPathComponent("TTDD", isDirectory: true)
        let outside = base.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outside, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: base) }
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("linked-directory"),
            withDestinationURL: outside
        )
        XCTAssertThrowsError(try Self.parse(trace: "linked-directory/new.json", root: root))
        let existing = outside.appendingPathComponent("existing.json")
        try Data("do not modify".utf8).write(to: existing)
        try FileManager.default.createSymbolicLink(
            at: root.appendingPathComponent("linked-file.json"), withDestinationURL: existing
        )
        XCTAssertThrowsError(try Self.parse(trace: "linked-file.json", root: root))
        XCTAssertEqual(try Data(contentsOf: existing), Data("do not modify".utf8))
        try FileManager.default.createDirectory(
            at: root.appendingPathComponent("safe"), withIntermediateDirectories: false
        )
        let regular = root.appendingPathComponent("safe/existing.json")
        try Data("trace".utf8).write(to: regular)
        XCTAssertEqual(try Self.parse(trace: "safe/existing.json", root: root).traceOutput.path, Self.canonical(regular))
    }

    private static func canonical(_ url: URL) -> String {
        let pointer = realpath(url.path, nil)!
        defer { free(pointer) }
        return String(cString: pointer)
    }

    private static func parse(trace: String, root: URL) throws -> ReferenceCommandOptions {
        try ReferenceCommandOptions.parse([
            "--source", "source", "--token-ids", "1", "--trace", trace,
        ], ttddRoot: root)
    }

    func testForwardIsBlockedBeforeStateMutationOrModelExecution() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let runner = UnshardedModelRunner(geometry: geometry)
        let state = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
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
