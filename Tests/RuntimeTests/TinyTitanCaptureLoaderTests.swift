import CryptoKit
import Foundation
import XCTest
@testable import Runtime

final class TinyTitanCaptureLoaderTests: XCTestCase {
    func testLoadsFrozenCaptureWithNormalizedTensorsAndExactDecisions() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        let capture = try TinyTitanCaptureLoader.load(root: root)
        let stream = try TinyTitanCaptureStreamLoader.open(root: root)
        for expected in capture.positions { XCTAssertEqual(try stream.nextPosition(), expected) }
        XCTAssertNil(try stream.nextPosition())
        XCTAssertEqual(stream.summary?.generatedTokenIDs, capture.generatedTokenIDs)
        XCTAssertEqual(capture.promptTokenIDs, [10, 11])
        XCTAssertEqual(capture.generatedTokenIDs, [12])
        XCTAssertEqual(capture.positions.count, 2)
        let captured = capture.positions[1]
        XCTAssertEqual(captured.position, 1)
        XCTAssertEqual(captured.inputTokenID, 11)
        XCTAssertEqual(captured.routes, [2: [7, 3]])
        XCTAssertEqual(captured.qsa, [3: [0, 2]])
        XCTAssertEqual(captured.ple, PLEParityDecision(inputTokenID: 11, rowIDs: [17, 4]))
        XCTAssertEqual(
            captured.tensors,
            [
                ReferenceTensor(name: "layer2.entry", quantity: .fp16, values: [9]),
                ReferenceTensor(name: "layer2.mlp.routed.activations", quantity: .fp16, values: [9]),
                ReferenceTensor(name: "embedding.repeated", quantity: .fp16, values: [0.25, -1.5]),
                ReferenceTensor(name: "final.logits", quantity: .logits, values: [1, -2]),
                ReferenceTensor(name: "layer1.ple.key", quantity: .fp16, values: [0.5]),
                ReferenceTensor(name: "layer2.router.weights", quantity: .fp16, values: [0.75, 0.25]),
                ReferenceTensor(
                    name: "layer2.router.logits", quantity: .fp32,
                    values: [0.5, -2, 3.25, 0, 0, 0, 0, 0]),
                ReferenceTensor(name: "layer3.qsa.scores", quantity: .qsaScore, values: [3.5, -1])
            ])
    }

    func testLoadsRawGateUpInRouteSlotOrderForFP32Comparison() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        for (slot, gate, up) in [
            (0, [Float(0.5), -1], [Float(4), 5]),
            (1, [Float(2.5), 3], [Float(-6), 7])
        ] {
            try writeFloat32(
                gate, to: root.appendingPathComponent("pos1/moe_layer2_slot\(slot)_gate.f32"))
            try writeFloat32(
                up, to: root.appendingPathComponent("pos1/moe_layer2_slot\(slot)_up.f32"))
        }
        try rewriteManifest(root: root)

        let capture = try TinyTitanCaptureLoader.load(root: root)
        XCTAssertEqual(
            capture.positions[1].tensors.filter { $0.name.contains("routed.gate") },
            [
                ReferenceTensor(
                    name: "layer2.mlp.routed.gate", quantity: .fp32, values: [0.5, -1, 2.5, 3])
            ])
        XCTAssertEqual(
            capture.positions[1].tensors.filter { $0.name.contains("routed.up") },
            [
                ReferenceTensor(
                    name: "layer2.mlp.routed.up", quantity: .fp32, values: [4, 5, -6, 7])
            ])

        var mismatched = capture
        let gateIndex = try XCTUnwrap(
            mismatched.positions[1].tensors.firstIndex {
                $0.name == "layer2.mlp.routed.gate"
            })
        mismatched.positions[1].tensors[gateIndex].values[2] = 3
        XCTAssertEqual(
            try ReferenceParityComparator.firstDivergence(expected: capture, actual: mismatched),
            "position 1 tensor layer2.mlp.routed.gate[2]: expected 2.5, actual 3.0")
    }

    func testReferenceCaptureInputLoadsTTDirectoryOrNormalizedJSON() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        let expected = try TinyTitanCaptureLoader.load(root: root)
        let json = root.deletingLastPathComponent().appendingPathComponent("normalized.json")
        try JSONEncoder().encode(expected).write(to: json)
        XCTAssertEqual(try ReferenceCaptureInput.load(json), expected)
        XCTAssertEqual(try ReferenceCaptureInput.load(root), expected)
    }

    func testPrefillHeadProbesBelongToFinalPromptPosition() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        let source = root.appendingPathComponent("pos1")
        let target = root.appendingPathComponent("pos0")
        for name in ["embed.f16", "router_layer2.u32", "router_layer2.f16", "router_layer2.f32"] {
            try FileManager.default.copyItem(
                at: source.appendingPathComponent(name), to: target.appendingPathComponent(name))
        }
        try writeJSON(
            [
                "layer": 3, "position": 0, "mask": [1, 0, 1],
                "compact_indices": [0, 2], "compact_count": 2,
                "scores": [3.5, -1], "cut_margin": 4.5, "tied_blocks": []
            ], to: target.appendingPathComponent("qsa_layer3.json"))
        try Data("10\n".utf8).write(to: target.appendingPathComponent("token.txt"))
        try writeJSON(
            ["input_token_id": 10, "row_ids": [17, 4]],
            to: target.appendingPathComponent("ple.json"))
        try writeFloat16([3, -4], to: target.appendingPathComponent("prefill_logits.f16"))
        try FileManager.default.removeItem(at: source.appendingPathComponent("logits.f16"))
        try rewriteManifest(root: root, activationPositions: [0, 1])
        let capture = try TinyTitanCaptureLoader.load(root: root)
        XCTAssertFalse(
            capture.positions[0].tensors.contains(where: {
                $0.name == "final.logits" || $0.name == "final.mixer"
            }))
        XCTAssertEqual(
            capture.positions[1].tensors.first(where: {
                $0.name == "final.logits"
            })?.values, [3, -4])
    }

    func testPrefillHeadDoesNotDuplicateDirectLogits() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try writeFloat16([3, -4], to: root.appendingPathComponent("pos0/prefill_logits.f16"))
        try rewriteManifest(root: root)
        let capture = try TinyTitanCaptureLoader.load(root: root)
        let logits = capture.positions[1].tensors.filter { $0.name == "final.logits" }
        XCTAssertEqual(logits.count, 1)
        XCTAssertEqual(logits[0].values, [1, -2])
    }

    func testRejectsIncompleteExecutedTokenCoverage() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.removeItem(at: root.appendingPathComponent("pos0/decisions.json"))
        try rewriteManifest(root: root)
        XCTAssertThrowsError(try TinyTitanCaptureLoader.load(root: root)) { error in
            XCTAssertEqual(error as? TinyTitanCaptureLoaderError, .invalidDecision("executed token coverage"))
        }
    }

    func testLoadsDecisionPositionsInNumericOrder() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        for position in 0...10 where position != 1 {
            let token = position < 2 ? [10, 11][position] : 12
            let directory = root.appendingPathComponent("pos\(position)")
            try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
            try writeJSON(
                [
                    "run_id": "run-1", "position": position, "input_token_id": token,
                    "routes": [["layer": 2, "expert_ids": [7, 3]]],
                    "qsa": [["layer": 3, "selected_cell_ids": [0, 2]]],
                    "ple": ["input_token_id": token, "row_ids": [17, 4]]
                ], to: directory.appendingPathComponent("decisions.json"))
        }
        try rewriteManifest(
            root: root, promptTokenIDs: [10, 11] + Array(repeating: 12, count: 9),
            generatedTokenIDs: [])
        XCTAssertEqual(
            try TinyTitanCaptureLoader.load(root: root).positions.map(\.position), Array(0...10))
    }

    func testRejectsTokenProbeThatDisagreesWithDecision() throws {
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try replaceFile("pos1/token.txt", root: root, with: Data("12\n".utf8))
        XCTAssertThrowsError(try TinyTitanCaptureLoader.load(root: root)) { error in
            XCTAssertEqual(error as? TinyTitanCaptureLoaderError, .invalidDecision("pos1/token.txt"))
        }
    }

    func testRejectsStaleRunAndArtifactHashMismatch() throws {
        for path in ["pos1/decisions.json", "pos1/embed.f16"] {
            let root = try makeValidCapture()
            defer { try? FileManager.default.removeItem(at: root) }
            if path.hasSuffix("decisions.json") {
                var object = try XCTUnwrap(
                    JSONSerialization.jsonObject(
                        with: Data(contentsOf: root.appendingPathComponent(path))) as? [String: Any])
                object["run_id"] = "stale-run"
                try replaceFile(path, root: root, with: JSONSerialization.data(withJSONObject: object))
            } else {
                try Data([0, 0]).write(to: root.appendingPathComponent(path))
            }
            XCTAssertThrowsError(try TinyTitanCaptureLoader.load(root: root))
        }
    }

    func testRejectsMissingRequiredProbeAndNonFiniteTensor() throws {
        for path in ["pos1/router_layer2.f32", "pos1/qsa_layer3.json", "pos1/ple.json"] {
            let root = try makeValidCapture()
            defer { try? FileManager.default.removeItem(at: root) }
            try FileManager.default.removeItem(at: root.appendingPathComponent(path))
            try rewriteManifest(root: root)
            XCTAssertThrowsError(try TinyTitanCaptureLoader.load(root: root))
        }
        let root = try makeValidCapture()
        defer { try? FileManager.default.removeItem(at: root) }
        try replaceFile("pos1/embed.f16", root: root, with: Data([0, 0x7c, 0, 0]))
        XCTAssertThrowsError(try TinyTitanCaptureLoader.load(root: root))
    }

    private func makeValidCapture() throws -> URL {
        let base =
            ProcessInfo.processInfo.environment["TTDD_TEST_ROOT"].map {
                URL(fileURLWithPath: $0, isDirectory: true)
            } ?? FileManager.default.temporaryDirectory
        let root = base.appendingPathComponent(
            "ttdd-capture-loader-tests/\(UUID().uuidString)", isDirectory: true
        )
        let first = root.appendingPathComponent("pos0")
        let position = root.appendingPathComponent("pos1")
        try FileManager.default.createDirectory(at: position, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: first, withIntermediateDirectories: true)
        try writeJSON(["run_id": "run-1"], to: root.appendingPathComponent("capture-run.json"))
        try writeJSON(
            [
                "run_id": "run-1", "position": 0, "input_token_id": 10,
                "routes": [["layer": 2, "expert_ids": [7, 3]]],
                "qsa": [["layer": 3, "selected_cell_ids": [0, 2]]],
                "ple": ["input_token_id": 10, "row_ids": [17, 4]]
            ], to: first.appendingPathComponent("decisions.json"))
        try writeJSON(
            [
                "run_id": "run-1", "position": 1, "input_token_id": 11,
                "routes": [["layer": 2, "expert_ids": [7, 3]]],
                "qsa": [["layer": 3, "selected_cell_ids": [0, 2]]],
                "ple": ["input_token_id": 11, "row_ids": [17, 4]]
            ], to: position.appendingPathComponent("decisions.json"))
        try Data("11\n".utf8).write(to: position.appendingPathComponent("token.txt"))
        try writeFloat16([0.25, -1.5], to: position.appendingPathComponent("embed.f16"))
        try writeFloat16([1, -2], to: position.appendingPathComponent("logits.f16"))
        try writeFloat16([0.5], to: position.appendingPathComponent("ple_key.f16"))
        try writeFloat16([9], to: position.appendingPathComponent("L2_entry.f16"))
        try writeFloat16([9], to: position.appendingPathComponent("L2_moe_acts.f16"))
        try writeFloat16([9], to: position.appendingPathComponent("ple_query.f16"))
        try writeFloat16([9], to: position.appendingPathComponent("stack_out.f16"))
        try writeUInt32([7, 3], to: position.appendingPathComponent("router_layer2.u32"))
        try writeFloat16([0.75, 0.25], to: position.appendingPathComponent("router_layer2.f16"))
        try writeFloat32(
            [0.5, -2, 3.25, 0, 0, 0, 0, 0],
            to: position.appendingPathComponent("router_layer2.f32"))
        try writeJSON(
            [
                "layer": 3, "position": 1, "mask": [1, 0, 1],
                "compact_indices": [0, 2], "compact_count": 2,
                "scores": [3.5, -1], "cut_margin": 4.5, "tied_blocks": []
            ], to: position.appendingPathComponent("qsa_layer3.json"))
        try writeJSON(
            ["input_token_id": 11, "row_ids": [17, 4]],
            to: position.appendingPathComponent("ple.json"))
        try rewriteManifest(root: root)
        return root
    }

    private func rewriteManifest(
        root: URL, promptTokenIDs: [Int32] = [10, 11], generatedTokenIDs: [Int32] = [12],
        activationPositions: [Int] = [1]
    ) throws {
        let stopPosition =
            generatedTokenIDs.isEmpty
            ? NSNull() : NSNumber(value: promptTokenIDs.count + generatedTokenIDs.count - 1)
        try writeJSON(
            [
                "schema_version": 1,
                "prompt_token_ids": promptTokenIDs, "generated_token_ids": generatedTokenIDs,
                "generated_token_count": generatedTokenIDs.count,
                "stop_reason": "maxTokens", "stop_position": stopPosition,
                "activation_positions": activationPositions,
                "configuration": [
                    "max_new_tokens": 1, "temperature": 0, "top_k": NSNull(), "top_p": 1,
                    "repetition_penalty": 1, "presence_penalty": 0, "seed": 7, "stop_strings": []
                ],
                "runtime": [
                    "context_window": 32768, "prefill_chunk": "1", "kv_cache_bits": 16,
                    "rope_scaling": "none", "thinking_mode": "off", "reasoning_effort": NSNull(),
                    "capture_layer_limit": 47, "capture_all_layers": true,
                    "qsa_budget": 2048, "qsa_gpu_select": "0",
                    "sequential_hc_prefill": true, "capture_byte_budget": 65536
                ],
                "provenance": [
                    "engine": "TinyTitan", "source_revision": "fixture", "model_id": "synthetic",
                    "model_path": "/fixture/model",
                    "source_snapshot_hash": "sha256:" + String(repeating: "a", count: 64),
                    "install_manifest_sha256": String(repeating: "b", count: 64)
                ],
                "artifacts": try artifactList(root: root)
            ], to: root.appendingPathComponent("manifest.json"))
    }

    private func replaceFile(_ path: String, root: URL, with data: Data) throws {
        try data.write(to: root.appendingPathComponent(path))
        try rewriteManifest(root: root)
    }

    private func writeJSON(_ object: Any, to url: URL) throws {
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys]).write(to: url)
    }

    private func writeFloat16(_ values: [Float16], to url: URL) throws {
        try values.withUnsafeBytes { Data($0) }.write(to: url)
    }

    private func writeFloat32(_ values: [Float], to url: URL) throws {
        try values.withUnsafeBytes { Data($0) }.write(to: url)
    }

    private func writeUInt32(_ values: [UInt32], to url: URL) throws {
        try values.withUnsafeBytes { Data($0) }.write(to: url)
    }

    private func artifactList(root: URL) throws -> [[String: Any]] {
        let enumerator = try XCTUnwrap(
            FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey], options: [.skipsHiddenFiles]))
        var result: [[String: Any]] = []
        for case let url as URL in enumerator {
            guard try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true,
                url.lastPathComponent != "manifest.json"
            else { continue }
            let data = try Data(contentsOf: url)
            let relative = try XCTUnwrap(TinyTitanCapturePath.relative(url, under: root))
            result.append([
                "relative_path": relative, "byte_count": data.count,
                "sha256": SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            ])
        }
        return result.sorted {
            ($0["relative_path"] as? String) ?? "" < ($1["relative_path"] as? String) ?? ""
        }
    }
}
