import Foundation
import XCTest
import Core
import Package
import Packer

final class CLIVerifyTests: XCTestCase {
    func testVerifyReportsEveryNodeAndCommonClusterDigest() throws {
        let root = try makePackages()
        defer { try? FileManager.default.removeItem(at: root) }
        let manifests = try loadManifests(root: root)

        let result = try runCLI(["verify", "--packages", root.path])

        XCTAssertEqual(result.status, 0, result.stderr)
        XCTAssertTrue(result.stderr.isEmpty, result.stderr)
        let expected =
            try manifests.map { manifest in
                let digest = try XCTUnwrap(manifest.clusterIdentity.nodePackageDigests[manifest.node])
                return "verified \(manifest.node.name) rank=\(manifest.rank.rawValue) package=\(digest.hex)"
            } + ["cluster digest=\(try manifests[0].clusterIdentity.canonicalDigest().hex)"]
        XCTAssertEqual(result.stdout, expected.joined(separator: "\n") + "\n", result.stdout)
    }

    func testVerifyRejectsMissingDuplicateAndUnknownArguments() throws {
        let cases = [
            [],
            ["--packages"],
            ["--packages", "--other"],
            ["--packages", "/tmp/a", "--packages", "/tmp/b"],
            ["--package", "/tmp/a"],
            ["--packages", "/tmp/a", "extra"]
        ]
        for arguments in cases {
            let result = try runCLI(["verify"] + arguments)
            assertCleanFailure(result)
        }
    }

    func testVerifyRejectsMissingPackage() throws {
        try assertVerifyRejects { root in
            try FileManager.default.removeItem(at: root.appendingPathComponent("node3", isDirectory: true))
        }
    }

    func testVerifyRejectsDuplicateManifest() throws {
        try assertVerifyRejects { root in
            let first = root.appendingPathComponent("node1/manifest.json")
            let second = root.appendingPathComponent("node2/manifest.json")
            try Data(contentsOf: first).write(to: second)
        }
    }

    func testVerifyRejectsMalformedManifest() throws {
        try assertVerifyRejects { root in
            try Data("{".utf8).write(to: root.appendingPathComponent("node2/manifest.json"))
        }
    }

    func testVerifyRejectsManifestSymlink() throws {
        try assertVerifyRejects { root in
            let manifest = root.appendingPathComponent("node2/manifest.json")
            try FileManager.default.removeItem(at: manifest)
            try FileManager.default.createSymbolicLink(
                at: manifest,
                withDestinationURL: root.appendingPathComponent("node1/manifest.json")
            )
        }
    }

    func testVerifyRejectsPackageDirectorySymlink() throws {
        try assertVerifyRejects { root in
            let package = root.appendingPathComponent("node2", isDirectory: true)
            let moved = root.appendingPathComponent("node2-real", isDirectory: true)
            try FileManager.default.moveItem(at: package, to: moved)
            try FileManager.default.createSymbolicLink(at: package, withDestinationURL: moved)
        }
    }

    func testVerifyRejectsUnverifiedPackage() throws {
        try assertVerifyRejects { root in
            try updateManifest(root: root, node: 2) { manifest in
                manifest["verificationState"] = "unverified"
            }
        }
    }

    func testVerifyRejectsPayloadTampering() throws {
        try assertVerifyRejects { root in
            let capabilities = root.appendingPathComponent("node2/capabilities.json")
            var data = try Data(contentsOf: capabilities)
            data.append(0x20)
            try data.write(to: capabilities)
        }
    }

    func testVerifyRejectsClusterIdentityMismatch() throws {
        try assertVerifyRejects { root in
            try updateManifest(root: root, node: 2) { manifest in
                var identity = try XCTUnwrap(manifest["clusterIdentity"] as? [String: Any])
                identity["topologyIdentity"] = "tampered-topology"
                manifest["clusterIdentity"] = identity
            }
        }
    }

    private func assertVerifyRejects(_ mutate: (URL) throws -> Void) throws {
        let root = try makePackages()
        defer { try? FileManager.default.removeItem(at: root) }
        try mutate(root)
        let result = try runCLI(["verify", "--packages", root.path])
        assertCleanFailure(result)
    }

    private func assertCleanFailure(
        _ result: (status: Int32, stdout: String, stderr: String),
        file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertNotEqual(result.status, 0, result.stdout, file: file, line: line)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout, file: file, line: line)
        XCTAssertTrue(result.stderr.hasPrefix("verify failed: "), result.stderr, file: file, line: line)
    }

    private func makePackages() throws -> URL {
        let source = temporaryURL("verify-source")
        _ = try SSDAITestFixture.packFixture(root: source)
        let output = temporaryURL("verify-packages")
        do {
            _ = try V3Packer.pack(sourceDirectory: source, outputRootDirectory: output)
            try FileManager.default.removeItem(at: source)
            return output
        } catch {
            try? FileManager.default.removeItem(at: source)
            try? FileManager.default.removeItem(at: output)
            throw error
        }
    }

    private func loadManifests(root: URL) throws -> [NodePackageManifest] {
        try (1...4).map { node in
            try JSONDecoder().decode(
                NodePackageManifest.self,
                from: Data(contentsOf: root.appendingPathComponent("node\(node)/manifest.json"))
            )
        }
    }

    private func updateManifest(
        root: URL,
        node: Int,
        mutate: (inout [String: Any]) throws -> Void
    ) throws {
        let url = root.appendingPathComponent("node\(node)/manifest.json")
        var manifest = try XCTUnwrap(
            try JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any]
        )
        try mutate(&manifest)
        try JSONSerialization.data(withJSONObject: manifest, options: [.sortedKeys]).write(to: url)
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
