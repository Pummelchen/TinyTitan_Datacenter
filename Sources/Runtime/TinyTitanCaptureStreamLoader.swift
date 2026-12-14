import CryptoKit
import Foundation

public final class TinyTitanCaptureStreamReader: ReferencePositionReading {
    public var header: ReferenceCaptureStreamHeader { reader.header }
    public var summary: ReferenceCaptureStreamSummary? { reader.summary }

    private let reader: ReferenceCaptureStreamReader
    private let temporaryDirectory: URL

    fileprivate init(reader: ReferenceCaptureStreamReader, temporaryDirectory: URL) {
        self.reader = reader
        self.temporaryDirectory = temporaryDirectory
    }

    deinit {
        try? FileManager.default.removeItem(at: temporaryDirectory)
    }

    public func nextPosition() throws -> ReferencePosition? {
        try reader.nextPosition()
    }
}

public enum TinyTitanCaptureStreamLoader {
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

    private typealias Decision = TinyTitanCaptureLoader.Decision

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

    public static func open(
        root: URL, scratchDirectory: URL = FileManager.default.temporaryDirectory,
        limits: ReferenceCaptureStreamLimits = .default
    ) throws -> TinyTitanCaptureStreamReader {
        let root = root.standardizedFileURL
        let manifest = try JSONDecoder().decode(
            Manifest.self,
            from: readBounded(root.appendingPathComponent("manifest.json"), limit: 64 * 1024 * 1024))
        try validate(manifest)
        let artifacts = try verifiedArtifacts(manifest.artifacts, root: root)
        let probes = Set(manifest.activationPositions)
        let tokenCount = manifest.promptTokenIDs.count + max(0, manifest.generatedTokenIDs.count - 1)
        guard probes.allSatisfy({ (0..<tokenCount).contains($0) }) else {
            throw TinyTitanCaptureLoaderError.invalidDecision("executed token coverage")
        }
        let pathsByDirectory = Dictionary(grouping: artifacts.keys) {
            $0.prefix { $0 != "/" }
        }
        let identity = try JSONDecoder().decode(
            RunIdentity.self, from: try required("capture-run.json", artifacts: artifacts, root: root))
        guard !identity.runID.isEmpty else {
            throw TinyTitanCaptureLoaderError.invalidDecision("empty run ID")
        }

        let decisionPaths = artifacts.keys.filter {
            $0.hasPrefix("pos") && $0.hasSuffix("/decisions.json")
        }
        let numberedPaths = try decisionPaths.map { (try positionNumber(path: $0), $0) }
            .sorted(by: { $0.0 < $1.0 })
        guard !numberedPaths.isEmpty else {
            throw TinyTitanCaptureLoaderError.invalidDecision("no decisions")
        }

        let temporaryDirectory =
            scratchDirectory
            .appendingPathComponent("ttdd-capture-stream-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: temporaryDirectory, withIntermediateDirectories: true)
        do {
            let streamURL = temporaryDirectory.appendingPathComponent("capture.jsonl")
            let writer = try ReferenceCaptureStreamWriter(
                url: streamURL, promptTokenIDs: manifest.promptTokenIDs, probePlan: .full, limits: limits)
            for (position, path) in numberedPaths {
                let decision = try JSONDecoder().decode(
                    Decision.self, from: try required(path, artifacts: artifacts, root: root))
                guard decision.runID == identity.runID, decision.position == position,
                    decision.inputTokenID >= 0
                else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
                let routes = try keyedLayers(
                    decision.routes.map { ($0.layer, $0.expertIDs) }, path: path)
                let qsa = try keyedLayers(
                    decision.qsa.map { ($0.layer, $0.selectedCellIDs) }, path: path)
                if let ple = decision.ple {
                    guard ple.inputTokenID == decision.inputTokenID, !ple.rowIDs.isEmpty
                    else { throw TinyTitanCaptureLoaderError.invalidDecision("\(path) PLE") }
                }
                var tensors: [ReferenceTensor] = []
                if probes.contains(position) {
                    var payloads: [String: Data] = [:]
                    let directory = path.prefix { $0 != "/" }
                    var paths = Set(pathsByDirectory[directory] ?? [])
                    let finalPrompt = position == manifest.promptTokenIDs.count - 1
                    if finalPrompt {
                        for head in ["pos0/final_normed.f16", "pos0/prefill_logits.f16"] where artifacts[head] != nil {
                            paths.insert(head)
                        }
                    }
                    var remainingBytes = UInt64(limits.maxLineBytes)
                    for path in paths {
                        guard let artifact = artifacts[path], artifact.byteCount <= remainingBytes else {
                            throw ReferenceCaptureStreamError.oversizedRecord(limit: limits.maxLineBytes)
                        }
                        remainingBytes -= artifact.byteCount
                        payloads[path] = try required(path, artifacts: artifacts, root: root)
                    }
                    tensors = try TinyTitanCaptureLoader.loadTensors(
                        position: position, decision: decision, artifacts: payloads)
                    if finalPrompt { try TinyTitanCaptureLoader.appendPrefillHead(to: &tensors, artifacts: payloads) }
                } else {
                    try validateProbes(position: position, decision: decision, artifacts: artifacts, root: root)
                }
                try writer.append(
                    ReferencePosition(
                        position: position, inputTokenID: decision.inputTokenID, tensors: tensors,
                        routes: routes, qsa: qsa, ple: decision.ple?.normalized))
            }
            _ = try writer.finish(generatedTokenIDs: manifest.generatedTokenIDs)
            let reader = try ReferenceCaptureStreamReader(url: streamURL, limits: limits)
            return TinyTitanCaptureStreamReader(
                reader: reader, temporaryDirectory: temporaryDirectory)
        } catch {
            try? FileManager.default.removeItem(at: temporaryDirectory)
            throw error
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
    ) throws -> [String: Artifact] {
        guard !records.isEmpty,
            records.map(\.relativePath) == records.map(\.relativePath).sorted(),
            Set(records.map(\.relativePath)).count == records.count
        else { throw TinyTitanCaptureLoaderError.invalidArtifact("artifact list") }
        var result: [String: Artifact] = [:]
        for record in records {
            guard safe(record.relativePath), isSHA256(record.sha256)
            else { throw TinyTitanCaptureLoaderError.invalidArtifact(record.relativePath) }
            try verify(record, root: root)
            result[record.relativePath] = record
        }
        let actual = try filePaths(root: root).subtracting(["manifest.json"])
        guard Set(result.keys) == actual
        else { throw TinyTitanCaptureLoaderError.invalidArtifact("artifact coverage differs") }
        return result
    }

    private static func verify(_ record: Artifact, root: URL) throws {
        let url = root.appendingPathComponent(record.relativePath)
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        let size = try handle.seekToEnd()
        guard size <= 64 * 1024 * 1024, size == record.byteCount
        else { throw TinyTitanCaptureLoaderError.invalidArtifact(record.relativePath) }
        try handle.seek(toOffset: 0)
        var hasher = SHA256()
        while true {
            let chunk = try handle.read(upToCount: 1024 * 1024) ?? Data()
            if chunk.isEmpty { break }
            hasher.update(data: chunk)
        }
        let digest = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        guard digest == record.sha256.lowercased()
        else { throw TinyTitanCaptureLoaderError.invalidArtifact(record.relativePath) }
    }

    private static func validateProbes(
        position: Int, decision: Decision, artifacts: [String: Artifact], root: URL
    ) throws {
        let prefix = "pos\(position)/"
        for route in decision.routes {
            let path = "\(prefix)router_layer\(route.layer).u32"
            guard artifacts[path] != nil else { continue }
            let ids = try uint32(try required(path, artifacts: artifacts, root: root), path: path)
            guard ids == route.expertIDs
            else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
        }
        for selection in decision.qsa {
            let path = "\(prefix)qsa_layer\(selection.layer).json"
            guard artifacts[path] != nil else { continue }
            let probe = try JSONDecoder().decode(
                QSAProbe.self, from: try required(path, artifacts: artifacts, root: root))
            let expected = probe.mask.enumerated().compactMap { $1 == 1 ? UInt32($0) : nil }
            guard probe.layer == selection.layer, probe.position == position,
                probe.compactCount == probe.compactIndices.count,
                probe.compactIndices == selection.selectedCellIDs,
                probe.compactIndices == expected, probe.mask.allSatisfy({ $0 == 0 || $0 == 1 }),
                probe.scores.allSatisfy(\.isFinite),
                probe.tiedBlocks.flatMap({ $0 }).allSatisfy({ Int($0) < probe.mask.count })
            else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
        }
        if let ple = decision.ple {
            let path = prefix + "ple.json"
            guard artifacts[path] != nil else { return }
            let probe = try JSONDecoder().decode(
                Decision.PLE.self, from: try required(path, artifacts: artifacts, root: root))
            guard probe.normalized == ple.normalized
            else { throw TinyTitanCaptureLoaderError.invalidDecision(path) }
        }
    }

    private static func keyedLayers(
        _ entries: [(Int, [UInt32])], path: String
    ) throws -> [Int: [UInt32]] {
        guard entries.map(\.0) == entries.map(\.0).sorted(),
            Set(entries.map(\.0)).count == entries.count,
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

    private static func required(
        _ path: String, artifacts: [String: Artifact], root: URL
    ) throws -> Data {
        guard let artifact = artifacts[path] else { throw TinyTitanCaptureLoaderError.invalidArtifact(path) }
        let data = try readBounded(root.appendingPathComponent(path), limit: 64 * 1024 * 1024)
        guard data.count == artifact.byteCount,
            SHA256.hash(data: data).map({ String(format: "%02x", $0) }).joined() == artifact.sha256.lowercased()
        else { throw TinyTitanCaptureLoaderError.invalidArtifact(path) }
        return data
    }

    private static func uint32(_ data: Data, path: String) throws -> [UInt32] {
        guard data.count % 4 == 0 else {
            throw TinyTitanCaptureLoaderError.invalidTensor(path)
        }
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
