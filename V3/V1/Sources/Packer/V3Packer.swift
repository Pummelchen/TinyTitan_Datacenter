import Foundation
import Core
import Package

public enum V3PackerError: Error, Sendable {
    case invalidRankCount(Int)
    case missingExpertTensors(layer: Int, expert: Int)
    case missingTensor(String)
    case invalidSourceGeometry(String)
    case unsupportedTensor(String, String)
    case outputAlreadyExists(String)
    case ioFailed(String)
}

public struct V3PackerConfig: Sendable {
    public let sourceDirectory: URL
    public let outputRootDirectory: URL
    public let sourceDigest: Core.Digest
    public let clusterIdentity: ClusterIdentity
    public let layerCount: Int
    public let expertsPerLayer: Int
    public let hiddenDim: Int
    public let intermediateDim: Int

    public init(
        sourceDirectory: URL,
        outputRootDirectory: URL,
        sourceDigest: Core.Digest,
        clusterIdentity: ClusterIdentity,
        layerCount: Int = 48,
        expertsPerLayer: Int = 512,
        hiddenDim: Int = 2560,
        intermediateDim: Int = 640
    ) {
        self.sourceDirectory = sourceDirectory
        self.outputRootDirectory = outputRootDirectory
        self.sourceDigest = sourceDigest
        self.clusterIdentity = clusterIdentity
        self.layerCount = layerCount
        self.expertsPerLayer = expertsPerLayer
        self.hiddenDim = hiddenDim
        self.intermediateDim = intermediateDim
    }
}

public struct SHA256AuditEntry: Codable, Equatable, Sendable {
    public let utcTimestamp: String
    public let stage: String
    public let relativePath: String
    public let byteSize: UInt64
    public let sha256: String

    public init(utcTimestamp: String, stage: String, relativePath: String, byteSize: UInt64, sha256: String) {
        self.utcTimestamp = utcTimestamp
        self.stage = stage
        self.relativePath = relativePath
        self.byteSize = byteSize
        self.sha256 = sha256
    }
}

public enum V3MTPStatus: String, Codable, Equatable, Sendable {
    case absentUnavailable = "absent_unavailable"
    case presentPacked = "present_packed"
}

public struct V3PackageCapabilities: Codable, Equatable, Sendable {
    public let schemaVersion: Int
    public let mtpStatus: V3MTPStatus
    public let phaseAUsesMTP: Bool
    public let phaseB2Ready: Bool

    public init(mtpStatus: V3MTPStatus) {
        schemaVersion = 1
        self.mtpStatus = mtpStatus
        phaseAUsesMTP = false
        phaseB2Ready = false
    }
}

public struct V3PackProgress: Equatable, Sendable {
    public let stage: String
    public let completed: Int
    public let total: Int

    public init(stage: String, completed: Int, total: Int) {
        self.stage = stage
        self.completed = completed
        self.total = total
    }
}

public enum V3Packer {
    public static func currentUTCTimestamp() -> String {
        ISO8601DateFormatter().string(from: Date())
    }

    public static func appendAuditEntry(_ entry: SHA256AuditEntry, to logURL: URL) throws {
        var line = try CanonicalJSON.encode(entry)
        line.append(0x0A)
        if FileManager.default.fileExists(atPath: logURL.path) {
            let handle = try FileHandle(forWritingTo: logURL)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: line)
        } else {
            try line.write(to: logURL, options: .atomic)
        }
    }

    public static func sha256Digest(ofFile url: URL) throws -> Core.Digest {
        try StreamingFileSHA256.digest(ofFile: url)
    }

    public static func pack(
        sourceDirectory: URL,
        outputRootDirectory: URL,
        topologyIdentity: String = "tb4-ring",
        progress: ((V3PackProgress) throws -> Void)? = nil
    ) throws -> [VerifiedNodePackage] {
        let fm = FileManager.default
        let finalRoots = try (UInt8(0)..<UInt8(4)).map { rawRank in
            outputRootDirectory.appendingPathComponent(try NodeID(name: "node\(Int(rawRank) + 1)").name, isDirectory: true)
        }
        for root in finalRoots where fm.fileExists(atPath: root.path) {
            throw V3PackerError.outputAlreadyExists(root.path)
        }
        let reader = try SSDAIReader(rootDirectory: sourceDirectory)
        let sourceDigest = try reader.verifySource(onFileVerified: { path in
            try progress?(V3PackProgress(stage: "sourceVerification:\(path)", completed: 1, total: 1))
        })
        try validateRequiredInventory(reader)

        try fm.createDirectory(at: outputRootDirectory, withIntermediateDirectories: true)
        let runID = UUID().uuidString
        let stagingRoots = finalRoots.map { finalRoot in
            outputRootDirectory.appendingPathComponent(".\(finalRoot.lastPathComponent).staging-\(runID)", isDirectory: true)
        }
        let writers = try stagingRoots.map { try V3PackageWriter(root: $0) }
        try packRoutedExperts(reader: reader, writers: writers, progress: progress)
        let dense = try V3DensePacker(reader: reader, writers: writers)
        for layer in 0..<reader.manifest.numLayers {
            try dense.packSharedExpert(layer: layer)
            try progress?(V3PackProgress(stage: "sharedExperts", completed: layer + 1, total: reader.manifest.numLayers))
        }
        try dense.packRemainingResident()
        try packPLE(reader: reader, writers: writers)
        try packMetadata(reader: reader, writers: writers)
        for writer in writers { try writer.closeFiles() }
        let packedSourceDigest = try reader.verifySource()
        guard packedSourceDigest == sourceDigest else {
            throw V3PackerError.invalidSourceGeometry("source changed during packing")
        }
        try progress?(V3PackProgress(stage: "payloadHashing", completed: 0, total: 4))

        let hasMTP = reader.tensors.keys.contains { $0.hasPrefix("mtp.") || $0.contains(".mtp.") }
        let capabilities = V3PackageCapabilities(mtpStatus: hasMTP ? .presentPacked : .absentUnavailable)
        let capabilityData = try CanonicalJSON.encode(capabilities)
        let capabilityDigest = Digest.sha256(capabilityData)
        let capabilityPath = try PackagePath(rawValue: "capabilities.json")
        var receipts: [PackageReceipt] = []
        for (index, writer) in writers.enumerated() {
            var fileDigests: [PackagePath: Digest] = [:]
            for path in Set(writer.placements.map(\.payloadPath)).sorted(by: { $0.rawValue < $1.rawValue }) {
                fileDigests[path] = try StreamingFileSHA256.digest(
                    ofFile: stagingRoots[index].appendingPathComponent(path.rawValue)
                )
            }
            fileDigests[capabilityPath] = capabilityDigest
            receipts.append(PackageReceipt(sourceDigest: sourceDigest, fileDigests: fileDigests))
        }
        let placeholderDigests = Dictionary(
            uniqueKeysWithValues: try (UInt8(0)..<UInt8(4)).map {
                (try NodeID(name: "node\(Int($0) + 1)"), Digest.sha256(Data([$0])))
            })
        let provisionalIdentity = try ClusterIdentity(
            protocolVersion: 2,
            packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: reader.manifest.modelID,
            topologyIdentity: topologyIdentity,
            nodePackageDigests: placeholderDigests
        )
        let provisionalManifests = try makeManifests(writers: writers, identity: provisionalIdentity)
        var packageDigests: [NodeID: Digest] = [:]
        for (manifest, receipt) in zip(provisionalManifests, receipts) {
            packageDigests[manifest.node] = try V3PackageIdentity.digest(manifest: manifest, receipt: receipt)
        }
        let identity = try ClusterIdentity(
            protocolVersion: 2,
            packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: reader.manifest.modelID,
            topologyIdentity: topologyIdentity,
            nodePackageDigests: packageDigests
        )
        let manifests = try makeManifests(writers: writers, identity: identity)
        for index in 0..<4 {
            let manifest = manifests[index]
            try manifest.canonicalEncoding().write(to: stagingRoots[index].appendingPathComponent("manifest.json"))
            try CanonicalJSON.encode(receipts[index]).write(to: stagingRoots[index].appendingPathComponent("receipt.json"))
            try capabilityData.write(to: stagingRoots[index].appendingPathComponent("capabilities.json"))
            try appendAuditEntry(
                SHA256AuditEntry(
                    utcTimestamp: currentUTCTimestamp(), stage: "input_source", relativePath: "manifest.json",
                    byteSize: (try fm.attributesOfItem(atPath: sourceDirectory.appendingPathComponent("manifest.json").path)[.size]
                        as? NSNumber)?.uint64Value ?? 0,
                    sha256: sourceDigest.hex
                ),
                to: stagingRoots[index].appendingPathComponent("audit.jsonl")
            )
            try appendAuditEntry(
                SHA256AuditEntry(
                    utcTimestamp: currentUTCTimestamp(),
                    stage: hasMTP ? "capability_mtp_present_packed" : "capability_mtp_absent_unavailable",
                    relativePath: "capabilities.json",
                    byteSize: UInt64(capabilityData.count),
                    sha256: capabilityDigest.hex
                ),
                to: stagingRoots[index].appendingPathComponent("audit.jsonl")
            )
            for (path, digest) in receipts[index].fileDigests.sorted(by: { $0.key.rawValue < $1.key.rawValue }) {
                let attributes = try fm.attributesOfItem(atPath: stagingRoots[index].appendingPathComponent(path.rawValue).path)
                let size = (attributes[.size] as? NSNumber)?.uint64Value ?? 0
                try appendAuditEntry(
                    SHA256AuditEntry(
                        utcTimestamp: currentUTCTimestamp(), stage: "converted_output", relativePath: path.rawValue,
                        byteSize: size, sha256: digest.hex
                    ),
                    to: stagingRoots[index].appendingPathComponent("audit.jsonl")
                )
            }
        }
        try NodePackageManifest.validateCluster(manifests)
        for index in 0..<4 {
            _ = try PackageLoader.loadVerifiedNodePackage(root: stagingRoots[index], clusterManifests: manifests)
            try progress?(V3PackProgress(stage: "strictVerification", completed: index + 1, total: 4))
        }

        var moved: [(staging: URL, final: URL)] = []
        do {
            for index in 0..<4 {
                try fm.moveItem(at: stagingRoots[index], to: finalRoots[index])
                moved.append((stagingRoots[index], finalRoots[index]))
            }
            var published: [VerifiedNodePackage] = []
            for index in 0..<4 {
                try progress?(V3PackProgress(stage: "postPublicationVerification", completed: index + 1, total: 4))
                published.append(try PackageLoader.loadVerifiedNodePackage(root: finalRoots[index], clusterManifests: manifests))
            }
            return published
        } catch {
            var rollbackFailures: [String] = []
            for pair in moved.reversed() {
                do {
                    try fm.moveItem(at: pair.final, to: pair.staging)
                } catch {
                    rollbackFailures.append("\(pair.final.path): \(error)")
                }
            }
            if !rollbackFailures.isEmpty {
                throw V3PackerError.ioFailed(
                    "Publication failed with rollback errors: \(rollbackFailures.joined(separator: "; "))"
                )
            }
            throw error
        }
    }

    private static func makeManifests(
        writers: [V3PackageWriter],
        identity: ClusterIdentity
    ) throws -> [NodePackageManifest] {
        try writers.enumerated().map { index, writer in
            let node = try NodeID(name: "node\(index + 1)")
            return try NodePackageManifest(
                node: node,
                rank: node.rank,
                clusterIdentity: identity,
                verificationState: .verified,
                placements: writer.placements
            )
        }
    }

    public static func writeVerifiedNodePackageMetadata(
        nodeDirectory: URL,
        node: NodeID,
        rank: Rank,
        config: V3PackerConfig,
        placements: [TensorPlacement]
    ) throws -> VerifiedNodePackage {
        var fileDigests: [PackagePath: Core.Digest] = [:]
        var fileSizes: [PackagePath: UInt64] = [:]
        for relPath in Set(placements.map(\.payloadPath)) {
            let result = try PathContainment.withContainedFile(relativePath: relPath, under: nodeDirectory) { fd, _, size in
                (try StreamingFileSHA256.digest(fileDescriptor: fd), size)
            }
            fileDigests[relPath] = result.0
            fileSizes[relPath] = result.1
        }
        let receipt = PackageReceipt(sourceDigest: config.sourceDigest, fileDigests: fileDigests)
        let provisional = try NodePackageManifest(
            formatVersion: NodePackageManifest.currentFormatVersion,
            node: node,
            rank: rank,
            clusterIdentity: config.clusterIdentity,
            verificationState: .verified,
            placements: placements
        )
        try provisional.validatePayloadRanges(fileSizes: fileSizes)
        var packageDigests = config.clusterIdentity.nodePackageDigests
        packageDigests[node] = try V3PackageIdentity.digest(manifest: provisional, receipt: receipt)
        let identity = try ClusterIdentity(
            protocolVersion: config.clusterIdentity.protocolVersion,
            packageFormatVersion: config.clusterIdentity.packageFormatVersion,
            modelIdentity: config.clusterIdentity.modelIdentity,
            topologyIdentity: config.clusterIdentity.topologyIdentity,
            nodePackageDigests: packageDigests
        )
        let manifest = try NodePackageManifest(
            formatVersion: NodePackageManifest.currentFormatVersion,
            node: node,
            rank: rank,
            clusterIdentity: identity,
            verificationState: .verified,
            placements: placements
        )
        try manifest.validatePayloadRanges(fileSizes: fileSizes)
        try manifest.canonicalEncoding().write(to: nodeDirectory.appendingPathComponent("manifest.json"), options: .atomic)
        try CanonicalJSON.encode(receipt).write(to: nodeDirectory.appendingPathComponent("receipt.json"), options: .atomic)
        return try PackageLoader.loadVerifiedNodePackage(root: nodeDirectory)
    }

    private static func validateRequiredInventory(_ reader: SSDAIReader) throws {
        let manifest = reader.manifest
        guard manifest.hiddenSize == 2_560, manifest.intermediateSize == 640,
            manifest.numLayers > 0, manifest.numLayers <= 48,
            manifest.expertsPerLayer > 0, manifest.expertsPerLayer <= 512,
            manifest.quant["routedExpert"]?.weightBits == 4,
            reader.tensors["model.language_model.embed_tokens.weight"] != nil,
            reader.tensors["lm_head.weight"] != nil
        else {
            throw V3PackerError.invalidSourceGeometry(
                "Qwen V3 Phase A requires hidden=2560, intermediate=640, embedding, and LM head"
            )
        }
    }

    private static func packRoutedExperts(
        reader: SSDAIReader,
        writers: [V3PackageWriter],
        progress: ((V3PackProgress) throws -> Void)?
    ) throws {
        let hidden = reader.manifest.hiddenSize
        let intermediate = reader.manifest.intermediateSize
        let total = reader.manifest.numLayers * reader.manifest.expertsPerLayer
        var completed = 0
        for layer in 0..<reader.manifest.numLayers {
            for expert in 0..<reader.manifest.expertsPerLayer {
                let packed = try reader.packedExpert(layer: layer, expert: expert)
                var whole: [String: (weights: Data, scales: Data, biases: Data)] = [:]
                for name in ["gate", "up", "down"] {
                    guard let weight = packed.tensors[name], let scales = packed.tensors["\(name)_scales"],
                        let biases = packed.tensors["\(name)_biases"], weight.bits == 4,
                        weight.dtype == "U32", scales.dtype == "BF16", biases.dtype == "BF16"
                    else { throw V3PackerError.missingExpertTensors(layer: layer, expert: expert) }
                    let expectedShape = name == "down" ? [hidden, intermediate] : [intermediate, hidden]
                    guard weight.shape == expectedShape else {
                        throw V3PackerError.invalidSourceGeometry("routed expert shape mismatch at \(layer)/\(expert)")
                    }
                    whole[name] = (
                        try reader.readPackedExpertTensor(layer: layer, expert: expert, tensor: name),
                        try reader.readPackedExpertTensor(layer: layer, expert: expert, tensor: "\(name)_scales"),
                        try reader.readPackedExpertTensor(layer: layer, expert: expert, tensor: "\(name)_biases")
                    )
                }
                guard let gateSource = whole["gate"], let upSource = whole["up"], let downSource = whole["down"] else {
                    throw V3PackerError.missingExpertTensors(layer: layer, expert: expert)
                }
                let gate = try TilePacker.packQ4Inline(
                    packedWeights: gateSource.weights, scalesBF16: gateSource.scales,
                    biasesBF16: gateSource.biases, rows: intermediate, cols: hidden
                )
                let up = try TilePacker.packQ4Inline(
                    packedWeights: upSource.weights, scalesBF16: upSource.scales,
                    biasesBF16: upSource.biases, rows: intermediate, cols: hidden
                )
                let down = try TilePacker.packQ4Inline(
                    packedWeights: downSource.weights, scalesBF16: downSource.scales,
                    biasesBF16: downSource.biases, rows: hidden, cols: intermediate
                )
                for rank in Rank.allCases {
                    let slice = try SlicedExpertLayout().routedSlice(layer: UInt8(layer), expert: UInt16(expert), rank: rank)
                    let record = try TilePacker.packSlicedExpertRecord(
                        layer: UInt8(layer), expert: UInt16(expert), rank: rank,
                        gateTiles: gate, upTiles: up, downTiles: down, hiddenDim: hidden
                    )
                    try writers[Int(rank.rawValue)].write(
                        record,
                        tensor: "routed.layer.\(layer).expert.\(expert)",
                        shape: [UInt64(intermediate), UInt64(hidden)],
                        logicalRange: (UInt64(slice.channelStart), UInt64(slice.channelCount)),
                        payloadPath: "payloads/routed_experts.bin",
                        owner: rank
                    )
                }
                completed += 1
                try progress?(V3PackProgress(stage: "routedExperts", completed: completed, total: total))
            }
        }
    }

    private static func packPLE(reader: SSDAIReader, writers: [V3PackageWriter]) throws {
        guard let table = reader.ngramTableURL else { throw V3PackerError.missingTensor("ngram_table.bin") }
        let constants = reader.pleConstants
        let rowBytes = try checkedMultiply(UInt64(constants.pleHeadDim), 2, field: "PLE row bytes")
        guard rowBytes > 0, reader.ngramTableBytes % rowBytes == 0 else {
            throw V3PackerError.invalidSourceGeometry("PLE table row alignment")
        }
        let totalRows = reader.ngramTableBytes / rowBytes
        var expectedOffset: UInt64 = 0
        for head in 0..<constants.pleNHeads {
            let start = constants.ngramHeadsOffsets[head]
            let addressable = constants.ngramHeadsVocabSizes[head]
            guard start == expectedOffset, addressable > 0 else {
                throw V3PackerError.invalidSourceGeometry("PLE head ranges are not contiguous")
            }
            expectedOffset = try checkedAdd(expectedOffset, addressable, field: "PLE head coverage")
        }
        guard totalRows >= expectedOffset, totalRows - expectedOffset <= 1_048_576 else {
            throw V3PackerError.invalidSourceGeometry("PLE table size disagrees with head geometry")
        }
        for head in 0..<constants.pleNHeads {
            let rank = try PLEAssignment.owner(ofHead: UInt8(head))
            var rows = constants.ngramHeadsVocabSizes[head]
            if head == constants.pleNHeads - 1 {
                rows = try checkedAdd(rows, totalRows - expectedOffset, field: "PLE padding rows")
            }
            let start = constants.ngramHeadsOffsets[head]
            try writers[Int(rank.rawValue)].copy(
                source: table,
                sourceOffset: try checkedMultiply(start, rowBytes, field: "PLE source offset"),
                byteCount: try checkedMultiply(rows, rowBytes, field: "PLE copy bytes"),
                tensor: "ngram_table",
                shape: [totalRows, UInt64(constants.pleHeadDim)],
                logicalRange: (start, rows),
                payloadPath: "payloads/ple_ngram.bin",
                owner: rank
            )
        }
    }

    private static func packMetadata(reader: SSDAIReader, writers: [V3PackageWriter]) throws {
        let paths = reader.manifest.files.keys.filter {
            $0.hasPrefix("tokenizer/") || $0 == "ple_constants.json"
        }.sorted()
        guard !paths.isEmpty else { throw V3PackerError.invalidSourceGeometry("tokenizer metadata missing") }
        let owner = Rank.zero
        let replicas = Array(V3PackageWriter.allRanks.dropFirst())
        for path in paths {
            let data = try reader.readSourceFile(atRelativePath: path)
            for rank in V3PackageWriter.allRanks {
                try writers[Int(rank.rawValue)].write(
                    data,
                    tensor: "metadata:\(path)",
                    shape: [UInt64(data.count)],
                    logicalRange: nil,
                    payloadPath: "payloads/dense.bin",
                    owner: owner,
                    replicas: replicas
                )
            }
        }
    }

    private static func checkedAdd(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
        let (value, overflow) = lhs.addingReportingOverflow(rhs)
        guard !overflow else { throw V3PackerError.invalidSourceGeometry("overflow in \(field)") }
        return value
    }

    private static func checkedMultiply(_ lhs: UInt64, _ rhs: UInt64, field: String) throws -> UInt64 {
        let (value, overflow) = lhs.multipliedReportingOverflow(by: rhs)
        guard !overflow else { throw V3PackerError.invalidSourceGeometry("overflow in \(field)") }
        return value
    }
}
