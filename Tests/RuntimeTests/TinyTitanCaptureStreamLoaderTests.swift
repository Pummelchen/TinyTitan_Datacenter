import CryptoKit
import Foundation
import XCTest
@testable import Runtime

final class TinyTitanCaptureStreamLoaderTests: XCTestCase {
    func testStreamsVerifiedDecisionsAndProbesOnePositionAtATime() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }

        let reader = try TinyTitanCaptureStreamLoader.open(root: root)
        XCTAssertEqual(reader.header.promptTokenIDs, [10, 11])
        for position in 0...1 {
            let captured = try XCTUnwrap(reader.nextPosition())
            XCTAssertEqual(captured.position, position)
            XCTAssertEqual(captured.inputTokenID, position == 0 ? 10 : 11)
            XCTAssertEqual(captured.routes, [2: [7, 3]])
            XCTAssertEqual(captured.qsa, [3: [0, 2]])
            XCTAssertEqual(captured.ple?.rowIDs, [17, 4])
            XCTAssertTrue(captured.tensors.isEmpty)
        }
        XCTAssertNil(try reader.nextPosition())
        XCTAssertEqual(reader.summary?.generatedTokenIDs, [12])
        XCTAssertEqual(reader.summary?.positionCount, 2)
    }

    func testRejectsArtifactHashMismatchBeforeReturningReader() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data("stale".utf8).write(to: root.appendingPathComponent("capture-run.json"))

        XCTAssertThrowsError(try TinyTitanCaptureStreamLoader.open(root: root)) {
            XCTAssertEqual($0 as? TinyTitanCaptureLoaderError, .invalidArtifact("capture-run.json"))
        }
    }

    func testRejectsRouteQSAMismatchAndPLEMismatch() throws {
        for path in ["pos1/router_layer2.u32", "pos1/qsa_layer3.json", "pos1/ple.json"] {
            let root = try makeValidCapture()
            defer { try? FileManager.default.removeItem(at: root) }
            if path.hasSuffix(".u32") {
                try writeUInt32([3, 7], to: root.appendingPathComponent(path))
            } else if path.contains("qsa") {
                try writeJSON([
                    "layer": 3, "position": 1, "mask": [1, 1, 0],
                    "compact_indices": [0, 2], "compact_count": 2,
                    "scores": [3.5, -1], "tied_blocks": [],
                ], to: root.appendingPathComponent(path))
            } else {
                try writeJSON(
                    ["input_token_id": 11, "row_ids": [4, 17]],
                    to: root.appendingPathComponent(path))
            }
            try rewriteManifest(root: root)

            XCTAssertThrowsError(try TinyTitanCaptureStreamLoader.open(root: root)) {
                XCTAssertEqual($0 as? TinyTitanCaptureLoaderError, .invalidDecision(path))
            }
        }
    }

    func testRejectsRunTokenAndPositionCoverageMismatch() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeJSON([
            "run_id": "stale", "position": 1, "input_token_id": 11,
            "routes": [["layer": 2, "expert_ids": [7, 3]]],
            "qsa": [["layer": 3, "selected_cell_ids": [0, 2]]],
            "ple": ["input_token_id": 11, "row_ids": [17, 4]],
        ], to: root.appendingPathComponent("pos1/decisions.json"))
        try rewriteManifest(root: root)

        XCTAssertThrowsError(try TinyTitanCaptureStreamLoader.open(root: root)) {
            XCTAssertEqual($0 as? TinyTitanCaptureLoaderError, .invalidDecision("pos1/decisions.json"))
        }
    }

    func testRejectsIncompleteTensorProbeCapture() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try Data([0, 0]).write(to: root.appendingPathComponent("pos1/embed.f16"))
        try rewriteManifest(root: root, activationPositions: [1])

        XCTAssertThrowsError(try TinyTitanCaptureStreamLoader.open(root: root)) {
            XCTAssertEqual($0 as? TinyTitanCaptureLoaderError, .invalidArtifact("pos1/token.txt"))
        }
    }

    func testDecisionOnlyPositionsDoNotRequireRedundantProbeFiles() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        for file in ["router_layer2.u32", "qsa_layer3.json", "ple.json"] {
            try FileManager.default.removeItem(at: root.appendingPathComponent("pos0/" + file))
        }
        try rewriteManifest(root: root)
        let position = try XCTUnwrap(TinyTitanCaptureStreamLoader.open(root: root).nextPosition())
        XCTAssertEqual(position.routes, [2: [7, 3]])
        XCTAssertEqual(position.qsa, [3: [0, 2]])
        XCTAssertEqual(position.ple?.rowIDs, [17, 4])
    }


    func testRelativeArtifactPathSurvivesASymlinkedRootSpelling() throws {
        // The failure this guards: `/var` and `/private/var` name the same
        // directory, so counting characters off `root.path` yields a path
        // fragment of the root itself instead of the artifact.
        let base = URL(fileURLWithPath: "/tmp/ttdd-relative-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(
            at: base.appendingPathComponent("pos0"), withIntermediateDirectories: true
        )
        defer { try? FileManager.default.removeItem(at: base) }
        let file = base.appendingPathComponent("pos0/decisions.json")
        try Data("{}".utf8).write(to: file)
        XCTAssertEqual(TinyTitanCapturePath.relative(file, under: base), "pos0/decisions.json")

        let spelledThroughSymlink = URL(fileURLWithPath: "/private" + base.path, isDirectory: true)
        XCTAssertEqual(
            TinyTitanCapturePath.relative(file, under: spelledThroughSymlink),
            "pos0/decisions.json"
        )
        XCTAssertNil(TinyTitanCapturePath.relative(base, under: base))
    }

    func testAcceptsRootReachedThroughASymlink() throws {
        let root = try makeValidCapture()
        let link = root.deletingLastPathComponent()
            .appendingPathComponent("link-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: root)
        defer {
            try? FileManager.default.removeItem(at: link)
            try? FileManager.default.removeItem(at: root)
        }
        let reader = try TinyTitanCaptureStreamLoader.open(root: link)
        XCTAssertEqual(reader.header.promptTokenIDs, [10, 11])
        XCTAssertNotNil(try reader.nextPosition())
    }

    private func makeValidCapture() throws -> URL {
        let base = ProcessInfo.processInfo.environment["TTDD_TEST_ROOT"].map {
            URL(fileURLWithPath: $0, isDirectory: true)
        } ?? FileManager.default.temporaryDirectory
        let root = base.appendingPathComponent(
            "ttdd-capture-stream-loader-tests/\(UUID().uuidString)", isDirectory: true
        )
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        try writeJSON(["run_id": "run-1"], to: root.appendingPathComponent("capture-run.json"))
        for position in 0...1 {
            let token = position == 0 ? 10 : 11
            let directory = root.appendingPathComponent("pos\(position)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try writeJSON([
                "run_id": "run-1", "position": position, "input_token_id": token,
                "routes": [["layer": 2, "expert_ids": [7, 3]]],
                "qsa": [["layer": 3, "selected_cell_ids": [0, 2]]],
                "ple": ["input_token_id": token, "row_ids": [17, 4]],
            ], to: directory.appendingPathComponent("decisions.json"))
            try writeUInt32([7, 3], to: directory.appendingPathComponent("router_layer2.u32"))
            try writeJSON([
                "layer": 3, "position": position, "mask": [1, 0, 1],
                "compact_indices": [0, 2], "compact_count": 2,
                "scores": [3.5, -1], "tied_blocks": [],
            ], to: directory.appendingPathComponent("qsa_layer3.json"))
            try writeJSON(
                ["input_token_id": token, "row_ids": [17, 4]],
                to: directory.appendingPathComponent("ple.json"))
        }
        try rewriteManifest(root: root)
        return root
    }

    private func rewriteManifest(root: URL, activationPositions: [Int] = []) throws {
        try writeJSON([
            "schema_version": 1,
            "prompt_token_ids": [10, 11], "generated_token_ids": [12],
            "generated_token_count": 1, "stop_position": 2,
            "activation_positions": activationPositions,
            "runtime": ["kv_cache_bits": 16],
            "provenance": [
                "engine": "TinyTitan", "source_revision": "fixture", "model_id": "synthetic",
                "model_path": "/fixture/model",
                "source_snapshot_hash": "sha256:" + String(repeating: "a", count: 64),
                "install_manifest_sha256": String(repeating: "b", count: 64),
            ],
            "artifacts": try artifactList(root: root),
        ], to: root.appendingPathComponent("manifest.json"))
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    private func writeUInt32(_ values: [UInt32], to url: URL) throws {
        try values.withUnsafeBytes { Data($0) }.write(to: url)
    }

    private func artifactList(root: URL) throws -> [[String: Any]] {
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(
            at: root, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]))
        var result: [[String: Any]] = []
        for case let url as URL in enumerator {
            guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true,
                  url.lastPathComponent != "manifest.json" else { continue }
            let data = try Data(contentsOf: url)
            result.append([
                "relative_path": try XCTUnwrap(TinyTitanCapturePath.relative(url, under: root)),
                "byte_count": data.count,
                "sha256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined(),
            ])
        }
        return result.sorted {
            ($0["relative_path"] as? String) ?? "" < ($1["relative_path"] as? String) ?? ""
        }
    }
}
