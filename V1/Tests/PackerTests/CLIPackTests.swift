import Foundation
import XCTest
import Runtime

final class CLIPackTests: XCTestCase {
    func testPackRequiresExplicitSourceAndOutput() throws {
        let result = try runCLI(["pack", "--source", "/missing"])
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stderr.contains("--output"), result.stderr)
    }

    func testPackSucceedsWithStderrProgressAndFailsCleanlyForBadSource() throws {
        let sourceRoot = temporaryURL("cli-source")
        _ = try SSDAITestFixture.packFixture(root: sourceRoot)
        let output = temporaryURL("cli-output")
        defer {
            try? FileManager.default.removeItem(at: sourceRoot)
            try? FileManager.default.removeItem(at: output)
        }

        let success = try runCLI(["pack", "--source", sourceRoot.path, "--output", output.path])
        XCTAssertEqual(success.status, 0, success.stderr)
        XCTAssertTrue(success.stdout.isEmpty, success.stdout)
        XCTAssertTrue(success.stderr.contains("routedExperts"), success.stderr)
        XCTAssertTrue(success.stderr.contains("strictVerification"), success.stderr)
        for node in 1...4 {
            XCTAssertTrue(FileManager.default.fileExists(atPath: output.appendingPathComponent("node\(node)/manifest.json").path))
        }

        let failure = try runCLI(["pack", "--source", "/definitely/missing", "--output", output.path])
        XCTAssertNotEqual(failure.status, 0)
        XCTAssertTrue(failure.stderr.contains("pack failed"), failure.stderr)
    }

    func testMTPOverlayCommandsRequireCompleteOptionsAndFailCleanly() throws {
        for command in ["pack-mtp-overlay", "verify-mtp-overlay"] {
            let missing = try runCLI([command, "--base-packages", "/missing"])
            XCTAssertNotEqual(missing.status, 0)
            XCTAssertTrue(missing.stdout.isEmpty)
            XCTAssertTrue(missing.stderr.contains("failed"), missing.stderr)
        }
        let duplicate = try runCLI([
            "pack-mtp-overlay", "--base-packages", "/a", "--base-packages", "/b",
            "--mtp", "/c", "--output", "/d"
        ])
        XCTAssertNotEqual(duplicate.status, 0)
        XCTAssertTrue(duplicate.stderr.contains("duplicate --base-packages"), duplicate.stderr)
    }

    func testTB4CheckRejectsInvalidRankBeforeDiscovery() throws {
        let result = try runCLI(["tb4-check", "--rank", "invalid"])
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout)
        XCTAssertTrue(result.stderr.lowercased().contains("rank"), result.stderr)
    }

    func testCompareNormalizedCaptureJSON() throws {
        let root = temporaryURL("compare-cli")
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let capture = ReferenceCapture(
            promptTokenIDs: [1], generatedTokenIDs: [2],
            positions: [
                ReferencePosition(
                    position: 0, inputTokenID: 1,
                    tensors: [ReferenceTensor(name: "logits", quantity: .logits, values: [1, 2])],
                    routes: [:], qsa: [:], ple: nil
                )
            ]
        )
        let expected = root.appendingPathComponent("expected.json")
        let actual = root.appendingPathComponent("actual.json")
        try JSONEncoder().encode(capture).write(to: expected)
        try JSONEncoder().encode(capture).write(to: actual)
        let success = try runCLI(["compare", "--expected", expected.path, "--actual", actual.path])
        XCTAssertEqual(success.status, 0, success.stderr)
        XCTAssertTrue(success.stdout.contains("parity passed"), success.stdout)
        var diverged = capture
        diverged.generatedTokenIDs = [3]
        try JSONEncoder().encode(diverged).write(to: actual)
        let failure = try runCLI(["compare", "--expected", expected.path, "--actual", actual.path])
        XCTAssertNotEqual(failure.status, 0)
        XCTAssertTrue(failure.stderr.contains("generated token IDs differ"), failure.stderr)
    }

    private func runCLI(_ arguments: [String]) throws -> (status: Int32, stdout: String, stderr: String) {
        let binary = Bundle(for: Self.self).bundleURL
            .deletingLastPathComponent()
            .appendingPathComponent("ttdd")
        XCTAssertTrue(FileManager.default.fileExists(atPath: binary.path), binary.path)
        let process = Process()
        process.executableURL = binary
        process.arguments = arguments
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        process.waitUntilExit()
        return (
            process.terminationStatus,
            String(decoding: stdout.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self),
            String(decoding: stderr.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        )
    }

    private func temporaryURL(_ label: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-\(label)-\(UUID().uuidString)", isDirectory: true)
    }
}
