import CryptoKit
import Foundation

public enum TinyTitanCaptureLoaderError: Error, Equatable, Sendable {
    case invalidManifest(String)
    case invalidArtifact(String)
    case invalidDecision(String)
    case invalidTensor(String)
    case unsupportedTensor(String)
}

public enum TinyTitanCaptureLoader {
    private struct Manifest: Decodable {
        let schemaVersion: Int
        let promptTokenIDs: [Int32]
        let generatedTokenIDs: [Int32]
        let generatedTokenCount: Int
        let stopPosition: Int?
        let activationPositions: [Int]
        let runtime: RuntimeConfiguration
        let provenance: Provenance
        let artifacts: [Artifact]

        enum CodingKeys: String, CodingKey {
            case schemaVersion = "schema_version"
            case promptTokenIDs = "prompt_token_ids"
            case generatedTokenIDs = "generated_token_ids"
            case generatedTokenCount = "generated_token_count"
            case stopPosition = "stop_position"
            case activationPositions = "activation_positions"
            case runtime
            case provenance
            case artifacts
        }
    }

    private struct RuntimeConfiguration: Decodable {
        let kvCacheBits: Int
        enum CodingKeys: String, CodingKey { case kvCacheBits = "kv_cache_bits" }
    }

    private struct Provenance: Decodable {
        let engine: String
        let sourceRevision: String
        let modelID: String
        let modelPath: String
        let sourceSnapshotHash: String?
        let installManifestSHA256: String?

        enum CodingKeys: String, CodingKey {
            case engine
            case sourceRevision = "source_revision"
            case modelID = "model_id"
            case modelPath = "model_path"
            case sourceSnapshotHash = "source_snapshot_hash"
            case installManifestSHA256 = "install_manifest_sha256"
        }
    }

    private struct Artifact: Decodable {
        let relativePath: String
        let byteCount: UInt64
        let sha256: String

        enum CodingKeys: String, CodingKey {
            case relativePath = "relative_path"
            case byteCount = "byte_count"
            case sha256
        }
    }

    private struct RunIdentity: Decodable {
        let runID: String
        enum CodingKeys: String, CodingKey { case runID = "run_id" }
    }

    struct Decision: Decodable {
        struct Route: Decodable {
            let layer: Int
            let expertIDs: [UInt32]
            enum CodingKeys: String, CodingKey {
                case layer
                case expertIDs = "expert_ids"
            }
        }
        struct QSA: Decodable {
            let layer: Int
            let selectedCellIDs: [UInt32]
            enum CodingKeys: String, CodingKey {
                case layer
                case selectedCellIDs = "selected_cell_ids"
            }
        }
        struct PLE: Decodable {
            let inputTokenID: Int32
            let rowIDs: [UInt32]
            enum CodingKeys: String, CodingKey {
                case inputTokenID = "input_token_id"
                case rowIDs = "row_ids"
            }
            var normalized: PLEParityDecision {
                PLEParityDecision(inputTokenID: inputTokenID, rowIDs: rowIDs)
            }
        }
        let runID: String
        let position: Int
        let inputTokenID: Int32
        let routes: [Route]
        let qsa: [QSA]
        let ple: PLE?

        enum CodingKeys: String, CodingKey {
            case runID = "run_id"
            case position
            case inputTokenID = "input_token_id"
            case routes
            case qsa
            case ple
        }
    }

    private struct QSAProbe: Decodable {
        let layer: Int
        let position: Int
        let mask: [UInt8]
        let compactIndices: [UInt32]
        let compactCount: Int
        let scores: [Float]
        let tiedBlocks: [[UInt32]]

        enum CodingKeys: String, CodingKey {
            case layer
            case position
            case mask
            case scores
            case compactIndices = "compact_indices"
            case compactCount = "compact_count"
            case tiedBlocks = "tied_blocks"
        }
    }

    public static func load(root: URL) throws -> ReferenceCapture {
        let root = root.standardizedFileURL
        let manifestData = try readBounded(root.appendingPathComponent("manifest.json"), limit: 64 * 1024 * 1024)
        let manifest = try JSONDecoder().decode(Manifest.self, from: manifestData)
        try validate(manifest)
        let artifacts = try verifiedArtifacts(manifest.artifacts, root: root)
        let identityData = try required("capture-run.json", artifacts: artifacts)
        let identity = try JSONDecoder().decode(RunIdentity.self, from: identityData)
        guard !identity.runID.isEmpty else { throw TinyTitanCaptureLoaderError.invalidDecision("empty run ID") }

        let decisionPaths = artifacts.keys.filter { $0.hasPrefix("pos") && $0.hasSuffix("/decisions.json") }
        let numberedPaths = try decisionPaths.map { (try positionNumber(path: $0), $0) }
            .sorted(by: { $0.0 < $1.0 })
        guard !numberedPaths.isEmpty else { throw TinyTitanCaptureLoaderError.invalidDecision("no decisions") }
        var positions: [ReferencePosition] = []
        for (position, path) in numberedPaths {
            let decision = try JSONDecoder().decode(Decision.self, from: required(path, artifacts: artifacts))
            guard decision.runID == identity.runID, decision.position == position,
                decision.inputTokenID >= 0
            else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
            let routes = try keyedLayers(decision.routes.map { ($0.layer, $0.expertIDs) }, path: path)
            let qsa = try keyedLayers(decision.qsa.map { ($0.layer, $0.selectedCellIDs) }, path: path)
            if let ple = decision.ple {
                guard ple.inputTokenID == decision.inputTokenID, !ple.rowIDs.isEmpty
                else { throw TinyTitanCaptureLoaderError.invalidDecision("\(path) PLE") }
            }
            let tensors =
                manifest.activationPositions.contains(position)
                ? try loadTensors(position: position, decision: decision, artifacts: artifacts)
                : []
            positions.append(
                ReferencePosition(
                    position: position, inputTokenID: decision.inputTokenID, tensors: tensors,
                    routes: routes, qsa: qsa, ple: decision.ple?.normalized))
        }
        let expectedTokens = manifest.promptTokenIDs + manifest.generatedTokenIDs.dropLast()
        guard positions.map(\.position) == Array(expectedTokens.indices),
            positions.map(\.inputTokenID) == expectedTokens,
            Set(manifest.activationPositions).isSubset(of: Set(positions.map(\.position)))
        else { throw TinyTitanCaptureLoaderError.invalidDecision("executed token coverage") }
        let finalPrompt = manifest.promptTokenIDs.count - 1
        if manifest.activationPositions.contains(finalPrompt) {
            try appendPrefillHead(to: &positions[finalPrompt].tensors, artifacts: artifacts)
        }
        return ReferenceCapture(
            promptTokenIDs: manifest.promptTokenIDs,
            generatedTokenIDs: manifest.generatedTokenIDs, positions: positions)
    }

    static func appendPrefillHead(to tensors: inout [ReferenceTensor], artifacts: [String: Data]) throws {
        let prefillMixer = artifacts["pos0/final_normed.f16"]
        let prefillLogits = artifacts["pos0/prefill_logits.f16"]
        if let prefillMixer,
            !tensors.contains(where: { $0.name == "final.mixer" })
        {
            let mixer = try floats16(prefillMixer, path: "pos0/final_normed.f16")
            tensors.append(
                ReferenceTensor(
                    name: "final.mixer", quantity: .fp16, values: mixer))
        }
        if let prefillLogits,
            !tensors.contains(where: { $0.name == "final.logits" })
        {
            let logits = try floats16(prefillLogits, path: "pos0/prefill_logits.f16")
            tensors.append(
                ReferenceTensor(
                    name: "final.logits", quantity: .logits, values: logits))
        }
    }

    private static func validate(_ manifest: Manifest) throws {
        let expectedStop =
            manifest.generatedTokenIDs.isEmpty
            ? nil : manifest.promptTokenIDs.count + manifest.generatedTokenIDs.count - 1
        guard manifest.schemaVersion == 1, !manifest.promptTokenIDs.isEmpty,
            manifest.promptTokenIDs.allSatisfy({ $0 >= 0 }),
            manifest.generatedTokenIDs.allSatisfy({ $0 >= 0 }),
            manifest.generatedTokenCount == manifest.generatedTokenIDs.count,
            manifest.stopPosition == expectedStop, manifest.runtime.kvCacheBits == 16,
            manifest.activationPositions == Array(Set(manifest.activationPositions)).sorted(),
            manifest.activationPositions.allSatisfy({ $0 >= 0 }),
            manifest.provenance.engine == "TinyTitan",
            !manifest.provenance.sourceRevision.isEmpty, !manifest.provenance.modelID.isEmpty,
            !manifest.provenance.modelPath.isEmpty,
            isSHA256(manifest.provenance.sourceSnapshotHash?.replacingOccurrences(of: "sha256:", with: "")),
            isSHA256(manifest.provenance.installManifestSHA256)
        else { throw TinyTitanCaptureLoaderError.invalidManifest("inconsistent or non-FP16 capture") }
    }

    private static func verifiedArtifacts(
        _ records: [Artifact], root: URL
    ) throws -> [String: Data] {
        guard !records.isEmpty,
            records.map(\.relativePath) == records.map(\.relativePath).sorted(),
            Set(records.map(\.relativePath)).count == records.count
        else { throw TinyTitanCaptureLoaderError.invalidArtifact("artifact list") }
        var result: [String: Data] = [:]
        for record in records {
            guard safe(record.relativePath), isSHA256(record.sha256)
            else { throw TinyTitanCaptureLoaderError.invalidArtifact(record.relativePath) }
            let url = root.appendingPathComponent(record.relativePath)
            let data = try readBounded(url, limit: 64 * 1024 * 1024)
            let digest = SHA256.hash(data: data).map { String(format: "%02x", $0) }.joined()
            guard data.count == record.byteCount, digest == record.sha256.lowercased()
            else { throw TinyTitanCaptureLoaderError.invalidArtifact(record.relativePath) }
            result[record.relativePath] = data
        }
        let actual = try filePaths(root: root).subtracting(["manifest.json"])
        guard Set(result.keys) == actual
        else { throw TinyTitanCaptureLoaderError.invalidArtifact("artifact coverage differs") }
        return result
    }

    static func loadTensors(
        position: Int, decision: Decision, artifacts: [String: Data]
    ) throws -> [ReferenceTensor] {
        let prefix = "pos\(position)/"
        let tokenPath = prefix + "token.txt"
        guard
            let tokenText = String(
                data: try required(tokenPath, artifacts: artifacts), encoding: .utf8),
            tokenText == "\(decision.inputTokenID)\n"
        else { throw TinyTitanCaptureLoaderError.invalidDecision(tokenPath) }
        let stagePaths = artifacts.keys.filter {
            $0.hasPrefix(prefix) && $0.hasSuffix(".f16")
                && !$0.dropFirst(prefix.count).contains("router_layer")
        }.sorted()
        var tensors: [ReferenceTensor] = try stagePaths.compactMap { path in
            let stage = String(path.dropFirst(prefix.count).dropLast(4))
            if isTTOnlyDiagnostic(stage) { return nil }
            guard let mapped = tensorName(stage) else {
                throw TinyTitanCaptureLoaderError.unsupportedTensor(path)
            }
            return ReferenceTensor(
                name: mapped, quantity: stage == "logits" ? .logits : .fp16,
                values: try floats16(required(path, artifacts: artifacts), path: path))
        }
        for route in decision.routes.sorted(by: { $0.layer < $1.layer }) {
            let base = "\(prefix)router_layer\(route.layer)"
            let ids = try uint32(try required(base + ".u32", artifacts: artifacts), path: base + ".u32")
            guard ids == route.expertIDs else {
                throw TinyTitanCaptureLoaderError.invalidDecision(base + " route mismatch")
            }
            let weights = try floats16(try required(base + ".f16", artifacts: artifacts), path: base + ".f16")
            let logits = try floats32(try required(base + ".f32", artifacts: artifacts), path: base + ".f32")
            guard weights.count == ids.count, route.expertIDs.allSatisfy({ Int($0) < logits.count })
            else { throw TinyTitanCaptureLoaderError.invalidTensor(base) }
            tensors.append(
                ReferenceTensor(
                    name: "layer\(route.layer).router.weights", quantity: .fp16, values: weights))
            tensors.append(
                ReferenceTensor(
                    name: "layer\(route.layer).router.logits", quantity: .fp32, values: logits))
            var rawGate: [Float] = []
            var rawUp: [Float] = []
            var rawWidth: Int?
            for slot in ids.indices {
                let base = "\(prefix)moe_layer\(route.layer)_slot\(slot)"
                let gatePath = base + "_gate.f32"
                let upPath = base + "_up.f32"
                switch (artifacts[gatePath], artifacts[upPath]) {
                case (nil, nil):
                    continue
                case let (gateData?, upData?):
                    let gate = try floats32(gateData, path: gatePath)
                    let up = try floats32(upData, path: upPath)
                    guard !gate.isEmpty, gate.count == up.count,
                        rawWidth == nil || rawWidth == gate.count
                    else { throw TinyTitanCaptureLoaderError.invalidTensor(base) }
                    rawWidth = gate.count
                    rawGate.append(contentsOf: gate)
                    rawUp.append(contentsOf: up)
                default:
                    throw TinyTitanCaptureLoaderError.invalidTensor(base)
                }
            }
            if let rawWidth {
                guard rawGate.count == ids.count * rawWidth, rawUp.count == rawGate.count
                else { throw TinyTitanCaptureLoaderError.invalidTensor(base) }
                tensors.append(
                    ReferenceTensor(
                        name: "layer\(route.layer).mlp.routed.gate", quantity: .fp32, values: rawGate))
                tensors.append(
                    ReferenceTensor(
                        name: "layer\(route.layer).mlp.routed.up", quantity: .fp32, values: rawUp))
            }
        }
        for selection in decision.qsa.sorted(by: { $0.layer < $1.layer }) {
            let path = "\(prefix)qsa_layer\(selection.layer).json"
            let probe = try JSONDecoder().decode(QSAProbe.self, from: try required(path, artifacts: artifacts))
            let expected = probe.mask.enumerated().compactMap { $1 == 1 ? UInt32($0) : nil }
            guard probe.layer == selection.layer, probe.position == position,
                probe.compactCount == probe.compactIndices.count,
                probe.compactIndices == selection.selectedCellIDs,
                probe.compactIndices == expected, probe.mask.allSatisfy({ $0 == 0 || $0 == 1 }),
                probe.scores.allSatisfy(\.isFinite),
                probe.tiedBlocks.flatMap({ $0 }).allSatisfy({ Int($0) < probe.mask.count })
            else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
            tensors.append(
                ReferenceTensor(
                    name: "layer\(selection.layer).qsa.scores", quantity: .qsaScore, values: probe.scores))
        }
        if let ple = decision.ple {
            let path = prefix + "ple.json"
            let probe = try JSONDecoder().decode(Decision.PLE.self, from: try required(path, artifacts: artifacts))
            guard probe.normalized == ple.normalized else {
                throw TinyTitanCaptureLoaderError.invalidDecision(path)
            }
        }
        return tensors
    }

    private static func tensorName(_ stage: String) -> String? {
        if stage == "embed" { return "embedding.repeated" }
        if stage == "mixer_out" { return "final.mixer" }
        if stage == "logits" { return "final.logits" }
        if stage == "ple_embedding" { return "layer1.ple.gather" }
        let pleNames = ["ple_key": "key", "ple_value": "value", "ple_gated": "gated", "ple_conv": "convolution"]
        if let name = pleNames[stage] { return "layer1.ple.\(name)" }
        guard stage.hasPrefix("L"), let separator = stage.firstIndex(of: "_"),
            let layer = Int(stage.dropFirst().prefix(while: { $0.isNumber }))
        else { return nil }
        let suffix = String(stage[stage.index(after: separator)...])
        let names = [
            "entry": "entry", "in": "attention.input", "attn_in": "attention.hc_read",
            "attn_out": "attention.output", "hidden_post_attn": "attention.residual",
            "mlp_in": "mlp.hc_read", "mlp_out": "mlp.output", "post_moe": "mlp.residual",
            "rows_after": "mlp.residual", "after": "output", "moe_acts": "mlp.routed.activations",
            "qpacked": "qsa.query_gate", "kraw": "qsa.current_keys", "vraw": "qsa.current_values",
            "ple_pre": "ple.input"
        ]
        return names[suffix].map { "layer\(layer).\($0)" }
    }

    private static func isTTOnlyDiagnostic(_ stage: String) -> Bool {
        let exact: Set<String> = [
            "stack_out", "prefill_logits", "final_normed", "verify_logits", "ple_key_normed", "ple_query",
            "ple_score", "ple_gate"
        ]
        if exact.contains(stage) { return true }
        let suffixes = ["_kraw", "_vraw", "_after", "_ple_pre"]
        return stage.hasPrefix("L") && suffixes.contains(where: { stage.hasSuffix($0) })
    }

    private static func keyedLayers(
        _ entries: [(Int, [UInt32])], path: String
    ) throws -> [Int: [UInt32]] {
        guard entries.map(\.0) == entries.map(\.0).sorted(), Set(entries.map(\.0)).count == entries.count,
            entries.allSatisfy({ $0.0 >= 0 && !$0.1.isEmpty })
        else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
        return Dictionary(uniqueKeysWithValues: entries)
    }

    private static func positionNumber(path: String) throws -> Int {
        guard let end = path.firstIndex(of: "/"), path.hasPrefix("pos"),
            let value = Int(path.dropFirst(3).prefix(upTo: end)), value >= 0
        else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
        return value
    }

    private static func required(_ path: String, artifacts: [String: Data]) throws -> Data {
        guard let data = artifacts[path] else { throw TinyTitanCaptureLoaderError.invalidArtifact(path) }
        return data
    }

    private static func floats16(_ data: Data, path: String) throws -> [Float] {
        guard data.count % 2 == 0 else { throw TinyTitanCaptureLoaderError.invalidTensor(path) }
        let values = data.withUnsafeBytes { $0.bindMemory(to: Float16.self).map(Float.init) }
        guard values.allSatisfy(\.isFinite) else { throw TinyTitanCaptureLoaderError.invalidTensor(path) }
        return values
    }

    private static func floats32(_ data: Data, path: String) throws -> [Float] {
        guard data.count % 4 == 0 else { throw TinyTitanCaptureLoaderError.invalidTensor(path) }
        let values = data.withUnsafeBytes { $0.bindMemory(to: Float.self).map { $0 } }
        guard values.allSatisfy(\.isFinite) else { throw TinyTitanCaptureLoaderError.invalidTensor(path) }
        return values
    }

    private static func uint32(_ data: Data, path: String) throws -> [UInt32] {
        guard data.count % 4 == 0 else { throw TinyTitanCaptureLoaderError.invalidTensor(path) }
        return data.withUnsafeBytes { $0.bindMemory(to: UInt32.self).map { $0 } }
    }

    private static func readBounded(_ url: URL, limit: Int) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let size = try handle.seekToEnd()
        guard size <= limit
        else { throw TinyTitanCaptureLoaderError.invalidArtifact(url.lastPathComponent) }
        try handle.seek(toOffset: 0)
        return try handle.readToEnd() ?? Data()
    }

    private static func filePaths(root: URL) throws -> Set<String> {
        guard
            let enumerator = FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: [.isRegularFileKey, .isSymbolicLinkKey],
                options: [.skipsHiddenFiles])
        else { throw TinyTitanCaptureLoaderError.invalidArtifact("cannot enumerate capture") }
        var paths: Set<String> = []
        for case let url as URL in enumerator {
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isSymbolicLinkKey])
            guard values.isSymbolicLink != true else {
                throw TinyTitanCaptureLoaderError.invalidArtifact(url.lastPathComponent)
            }
            if values.isRegularFile == true {
                guard let relative = TinyTitanCapturePath.relative(url, under: root) else {
                    throw TinyTitanCaptureLoaderError.invalidArtifact(url.lastPathComponent)
                }
                paths.insert(relative)
            }
        }
        return paths
    }

    private static func safe(_ path: String) -> Bool {
        !path.isEmpty && !path.hasPrefix("/") && !path.split(separator: "/").contains("..")
    }

    private static func isSHA256(_ value: String?) -> Bool {
        guard let value else { return false }
        return value.count == 64 && value.allSatisfy(\.isHexDigit)
    }
}

/// Derives a capture artifact's path relative to its root from canonicalized
/// path components. Counting characters off `root.path.count` breaks whenever
/// the two URL spellings differ (`/var` versus `/private/var`, or a root
/// reached through a symlink), which silently turns the artifact list into
/// garbage. `URL.resolvingSymlinksInPath()` is not enough: Foundation leaves
/// `/var` and `/tmp` unresolved, so this uses `realpath(3)`.
internal enum TinyTitanCapturePath {
    static func relative(_ url: URL, under root: URL) -> String? {
        guard let base = canonicalComponents(root), let parts = canonicalComponents(url),
            parts.count > base.count, Array(parts.prefix(base.count)) == base
        else { return nil }
        return parts.dropFirst(base.count).joined(separator: "/")
    }

    private static func canonicalComponents(_ url: URL) -> [String]? {
        guard url.path.hasPrefix("/") else { return nil }
        guard let resolved = url.path.withCString({ realpath($0, nil) }) else { return nil }
        defer { free(resolved) }
        let path = String(cString: resolved)
        return path.split(separator: "/").map(String.init)
    }
}
