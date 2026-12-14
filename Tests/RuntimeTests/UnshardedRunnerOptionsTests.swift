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
        let options = try ReferenceCommandOptions.parse(
            [
                "--source", "/Users/node1/Downloads/TTDD/models/source",
                "--prompt", "raw prompt", "--trace", "traces/reference.json"
            ], ttddRoot: root)
        XCTAssertEqual(options.prompt, "raw prompt")
        XCTAssertNil(options.tokenIDs)
        XCTAssertEqual(options.traceOutput.path, try Self.canonical(root) + "/traces/reference.json")
        var isDirectory: ObjCBool = false
        XCTAssertTrue(
            FileManager.default.fileExists(atPath: options.traceOutput.deletingLastPathComponent().path, isDirectory: &isDirectory))
        XCTAssertTrue(isDirectory.boolValue)
        XCTAssertThrowsError(try ReferenceCommandOptions.parse(["--source", "x", "--trace", "x"], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "x", "--prompt", "x", "--token-ids", "1,2", "--trace", "x"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "x", "--token-ids", "1,2", "--trace", "/tmp/reference.json"
                ], ttddRoot: root)
        ) { XCTAssertEqual($0 as? ReferenceCommandError, .traceOutsideTTDD) }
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
        XCTAssertEqual(try Self.parse(trace: "safe/existing.json", root: root).traceOutput.path, try Self.canonical(regular))
    }

    func testBoundedStreamIsAContainedStandaloneOutput() throws {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let base = ["--source", "source", "--token-ids", "100"]
        let args = ["--capture-stream", "captures/output.jsonl", "--trace-mode", "bounded", "--trace-positions", "0"]
        let options = try ReferenceCommandOptions.parse(base + args, ttddRoot: root)
        XCTAssertTrue(options.streamsCapture)
        XCTAssertEqual(options.traceOutput.path, try Self.canonical(root) + "/captures/output.jsonl")
        for conflicting in [["--trace", "trace.json"], ["--capture", "capture.json"]] {
            XCTAssertThrowsError(try ReferenceCommandOptions.parse(base + args + conflicting, ttddRoot: root))
        }
        XCTAssertThrowsError(try ReferenceCommandOptions.parse(base + ["--capture-stream", "out.jsonl"], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                base + ["--capture-stream", "../out.jsonl", "--trace-mode", "bounded"], ttddRoot: root))
    }

    func testReferenceOptionsParseContainedCaptureSidecar() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-capture-options-\(UUID().uuidString)/TTDD", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root.deletingLastPathComponent()) }
        let defaults = try ReferenceCommandOptions.parse(
            [
                "--source", "source", "--token-ids", "1", "--trace", "trace.json"
            ], ttddRoot: root)
        XCTAssertNil(defaults.captureOutput)
        XCTAssertEqual(defaults.maxNewTokens, 0)
        let options = try ReferenceCommandOptions.parse(
            [
                "--source", "source", "--token-ids", "1", "--trace", "trace.json",
                "--capture", "captures/reference.json", "--max-new", "2"
            ], ttddRoot: root)
        XCTAssertEqual(options.maxNewTokens, 2)
        XCTAssertEqual(options.captureOutput?.lastPathComponent, "reference.json")
        XCTAssertTrue(options.captureOutput?.path.hasPrefix(try Self.canonical(root)) == true)
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json",
                    "--capture", "/tmp/reference.json"
                ], ttddRoot: root))
    }

    func testReferenceOptionsParseChunkSizeAndBoundedTraceControls() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-prefill-options-\(UUID().uuidString)/TTDD", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root.deletingLastPathComponent()) }
        let defaults = try ReferenceCommandOptions.parse(
            [
                "--source", "source", "--token-ids", "1", "--trace", "trace.json"
            ], ttddRoot: root)
        XCTAssertEqual(defaults.chunkSize, 128)
        XCTAssertEqual(defaults.tracePolicy, .full)
        let bounded = try ReferenceCommandOptions.parse(
            [
                "--source", "source", "--token-ids", "1,2", "--trace", "bounded.json",
                "--chunk-size", "3", "--trace-mode", "bounded", "--trace-positions", "0,2,5",
                "--trace-max-entries", "7", "--trace-max-bytes", "8192",
                "--trace-max-selections", "32", "--trace-max-selected-positions", "3"
            ], ttddRoot: root)
        XCTAssertEqual(bounded.chunkSize, 3)
        XCTAssertEqual(
            bounded.tracePolicy,
            .bounded(
                selectedPositions: [0, 2, 5],
                limits: ReferenceTrace.TraceLimits(
                    maxEntries: 7, maxBytes: 8192, maxSelections: 32, maxSelectedPositions: 3
                )
            ))
        XCTAssertTrue(bounded.traceOutput.path.hasPrefix(try Self.canonical(root)))
        for chunk in ["0", "-1", "abc"] {
            XCTAssertThrowsError(
                try ReferenceCommandOptions.parse(
                    [
                        "--source", "source", "--token-ids", "1", "--trace", "trace.json", "--chunk-size", chunk
                    ], ttddRoot: root))
        }
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json", "--trace-mode", "unknown"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json",
                    "--trace-mode", "bounded", "--trace-positions", "0,-1"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json", "--trace-positions", "0"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json",
                    "--trace-mode", "bounded", "--trace-positions", "0,1", "--trace-max-selected-positions", "1"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json",
                    "--trace-mode", "bounded", "--trace-max-entries", "-1"
                ], ttddRoot: root))
        XCTAssertThrowsError(
            try ReferenceCommandOptions.parse(
                [
                    "--source", "source", "--token-ids", "1", "--trace", "trace.json", "--trace-max-bytes", "10"
                ], ttddRoot: root))
    }

    private static func canonical(_ url: URL) throws -> String {
        let pointer = try XCTUnwrap(realpath(url.path, nil))
        defer { free(pointer) }
        return String(cString: pointer)
    }

    private static func parse(trace: String, root: URL) throws -> ReferenceCommandOptions {
        try ReferenceCommandOptions.parse(
            [
                "--source", "source", "--token-ids", "1", "--trace", trace
            ], ttddRoot: root)
    }

    func testForwardWithoutWeightsFailsBeforeStateMutation() throws {
        let geometry = try UnshardedGeometryTests.validGeometry()
        let runner = UnshardedModelRunner(geometry: geometry)
        let state = UnshardedSessionState(geometry: geometry)
        var trace = try ReferenceTrace(vocabSize: geometry.vocabSize)
        XCTAssertThrowsError(try runner.forward(token: 0, position: 0, state: state, trace: &trace)) {
            XCTAssertEqual($0 as? UnshardedModelRunnerError, .missingWeightStore)
        }
        XCTAssertEqual(state.residual, [Float16](repeating: 0, count: 4 * 2560))
        XCTAssertTrue(state.gdnStates.isEmpty)
        XCTAssertTrue(state.qsaStates.isEmpty)
        XCTAssertTrue(trace.layers.isEmpty)
        XCTAssertTrue(trace.finalLogits.isEmpty)
        XCTAssertTrue(UnshardedModelRunner.missingOperators.isEmpty)
    }
}
