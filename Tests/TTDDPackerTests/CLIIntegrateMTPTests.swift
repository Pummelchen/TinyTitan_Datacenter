import Foundation
import XCTest

final class CLIIntegrateMTPTests: XCTestCase {
    func testIntegrateMTPRejectsMissingAndDuplicateOptionsOnStderr() throws {
        let missing = try runCLI(["integrate-mtp", "--base", "/missing"])
        XCTAssertNotEqual(missing.status, 0)
        XCTAssertTrue(missing.stdout.isEmpty, missing.stdout)
        XCTAssertTrue(missing.stderr.contains("integrate-mtp failed"), missing.stderr)
        XCTAssertTrue(missing.stderr.contains("--mtp"), missing.stderr)
        XCTAssertTrue(missing.stderr.contains("--output"), missing.stderr)

        let duplicate = try runCLI([
            "integrate-mtp", "--base", "/a", "--base", "/b", "--mtp", "/m", "--output", "/o",
        ])
        XCTAssertNotEqual(duplicate.status, 0)
        XCTAssertTrue(duplicate.stdout.isEmpty, duplicate.stdout)
        XCTAssertTrue(duplicate.stderr.contains("duplicate --base"), duplicate.stderr)
    }

    func testIntegrateMTPFailureHasCleanStreamsAndNoOutput() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-cli-mtp-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let output = root.appendingPathComponent("output")

        let result = try runCLI([
            "integrate-mtp", "--base", root.appendingPathComponent("missing-base").path,
            "--mtp", root.appendingPathComponent("missing-mtp").path,
            "--output", output.path,
        ])

        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout)
        XCTAssertTrue(result.stderr.hasPrefix("integrate-mtp failed:"), result.stderr)
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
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
}
