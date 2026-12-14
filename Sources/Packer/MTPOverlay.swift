import Darwin
import Foundation
import Core
import Package

public struct MTPOverlayClusterIdentity: Equatable, Sendable {
    public let baseClusterIdentity: ClusterIdentity
    public let mtpSourceDigest: Digest
    public let nodeOverlayDigests: [NodeID: Digest]

    public init(
        baseClusterIdentity: ClusterIdentity,
        mtpSourceDigest: Digest,
        nodeOverlayDigests: [NodeID: Digest]
    ) throws {
        guard nodeOverlayDigests.count == 4,
            Set(nodeOverlayDigests.keys.map(\.rank)) == Set(V3PackageWriter.allRanks)
        else { throw MTPIntegrationError.rejected("MTP overlay identity requires exactly four ranks") }
        self.baseClusterIdentity = baseClusterIdentity
        self.mtpSourceDigest = mtpSourceDigest
        self.nodeOverlayDigests = nodeOverlayDigests
    }
}

extension MTPOverlayClusterIdentity: Codable {
    private struct NodeOverlayDigest: Codable {
        let node: NodeID
        let digest: Digest
    }

    private enum CodingKeys: String, CodingKey {
        case baseClusterIdentity
        case mtpSourceDigest
        case nodeOverlayDigests
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        let entries = try container.decode([NodeOverlayDigest].self, forKey: .nodeOverlayDigests)
        var digests: [NodeID: Digest] = [:]
        for entry in entries {
            guard digests.updateValue(entry.digest, forKey: entry.node) == nil else {
                throw MTPIntegrationError.rejected("duplicate MTP overlay identity node")
            }
        }
        try self.init(
            baseClusterIdentity: container.decode(ClusterIdentity.self, forKey: .baseClusterIdentity),
            mtpSourceDigest: container.decode(Digest.self, forKey: .mtpSourceDigest),
            nodeOverlayDigests: digests
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(baseClusterIdentity, forKey: .baseClusterIdentity)
        try container.encode(mtpSourceDigest, forKey: .mtpSourceDigest)
        let entries = nodeOverlayDigests.sorted { $0.key.rank < $1.key.rank }
            .map { NodeOverlayDigest(node: $0.key, digest: $0.value) }
        try container.encode(entries, forKey: .nodeOverlayDigests)
    }
}

public struct MTPOverlayManifest: Codable, Equatable, Sendable {
    public static let currentFormatVersion: UInt16 = 1

    public let formatVersion: UInt16
    public let node: NodeID
    public let rank: Rank
    public let clusterIdentity: MTPOverlayClusterIdentity
    public let capabilities: V3PackageCapabilities
    public let placements: [TensorPlacement]

    public init(
        node: NodeID,
        rank: Rank,
        clusterIdentity: MTPOverlayClusterIdentity,
        capabilities: V3PackageCapabilities,
        placements: [TensorPlacement]
    ) throws {
        formatVersion = Self.currentFormatVersion
        self.node = node
        self.rank = rank
        self.clusterIdentity = clusterIdentity
        self.capabilities = capabilities
        let decorated = try placements.map { (placement: $0, key: try CanonicalJSON.encode($0)) }
        self.placements = decorated.sorted { $0.key.lexicographicallyPrecedes($1.key) }.map(\.placement)
        try validate()
    }

    public func validate() throws {
        guard formatVersion == Self.currentFormatVersion, node.rank == rank,
            capabilities == V3PackageCapabilities(mtpStatus: .presentPacked),
            placements.count == 31,
            Set(placements.map(\.tensor)).count == placements.count,
            placements.allSatisfy({ $0.tensor.rawValue.hasPrefix("mtp.") })
        else { throw MTPIntegrationError.rejected("invalid, incomplete, or duplicate MTP overlay manifest") }
        _ = try NodePackageManifest(
            node: node, rank: rank, clusterIdentity: clusterIdentity.baseClusterIdentity,
            verificationState: .verified, placements: placements
        )
    }

    public func canonicalEncoding() throws -> Data {
        try CanonicalJSON.encode(self)
    }

    public static func validateCluster(_ manifests: [MTPOverlayManifest]) throws {
        guard manifests.count == 4 else {
            throw MTPIntegrationError.rejected("incomplete MTP overlay cluster: \(manifests.count)/4")
        }
        var ranks = Set<Rank>()
        var identity: MTPOverlayClusterIdentity?
        for manifest in manifests {
            try manifest.validate()
            guard ranks.insert(manifest.rank).inserted else {
                throw MTPIntegrationError.rejected("duplicate MTP overlay rank \(manifest.rank.rawValue)")
            }
            if let identity, identity != manifest.clusterIdentity {
                throw MTPIntegrationError.rejected("MTP overlay cluster identity mismatch")
            }
            identity = manifest.clusterIdentity
        }
        let baseManifests = try manifests.map {
            try NodePackageManifest(
                node: $0.node, rank: $0.rank, clusterIdentity: $0.clusterIdentity.baseClusterIdentity,
                verificationState: .verified, placements: $0.placements
            )
        }
        try NodePackageManifest.validateCluster(baseManifests)
    }
}

public struct VerifiedMTPOverlay: Sendable {
    public let root: URL
    public let manifest: MTPOverlayManifest
    public let receipt: PackageReceipt
    public let resolvedPayloads: [PackagePath: URL]
    public let byteSize: UInt64
}

public enum MTPOverlayPacker {
    public static func pack(
        basePackagesDirectory: URL,
        mtpFile: URL,
        outputRootDirectory: URL
    ) throws -> [VerifiedMTPOverlay] {
        try pack(
            basePackagesDirectory: basePackagesDirectory, mtpFile: mtpFile,
            outputRootDirectory: outputRootDirectory, configuration: .production
        )
    }

    static func pack(
        basePackagesDirectory: URL,
        mtpFile: URL,
        outputRootDirectory: URL,
        configuration: MTPIntegrationConfiguration
    ) throws -> [VerifiedMTPOverlay] {
        let base = try loadBasePackages(root: basePackagesDirectory)
        let mtp = mtpFile.standardizedFileURL
        let output = outputRootDirectory.standardizedFileURL
        let finals = try (UInt8(0)..<UInt8(4)).map {
            output.appendingPathComponent(try NodeID(name: "node\(Int($0) + 1)").name, isDirectory: true)
        }
        for root in finals { try MTPFileIO.requireAbsent(root) }
        try MTPFileIO.requireDirectory(output.deletingLastPathComponent())
        let digest = try StreamingFileSHA256.digest(ofFile: mtp)
        guard digest == configuration.expectedMTPDigest else {
            throw MTPIntegrationError.rejected("MTP SHA-256 mismatch")
        }
        let tensors = try MTPSafetensorsReader.read(url: mtp, expectedShapes: configuration.expectedMTPShapes)
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let runID = UUID().uuidString
        let staging = finals.map { output.appendingPathComponent(".\($0.lastPathComponent).staging-\(runID)") }
        let writers = try staging.map { try V3PackageWriter(root: $0) }
        do {
            let owner = Rank.zero
            let replicas = Array(V3PackageWriter.allRanks.dropFirst())
            for tensor in tensors {
                for rank in V3PackageWriter.allRanks {
                    try writers[Int(rank.rawValue)].copy(
                        source: mtp, sourceOffset: tensor.payloadOffset, byteCount: tensor.byteLength,
                        tensor: tensor.name, shape: tensor.shape.map(UInt64.init),
                        payloadPath: "payloads/mtp.bin", owner: owner, replicas: replicas
                    )
                }
            }
            for writer in writers { try writer.closeFiles() }
            let capabilityData = try CanonicalJSON.encode(V3PackageCapabilities(mtpStatus: .presentPacked))
            let payloadPath = try PackagePath(rawValue: "payloads/mtp.bin")
            let capabilityPath = try PackagePath(rawValue: "capabilities.json")
            let receipts = try staging.map { root in
                PackageReceipt(
                    sourceDigest: digest,
                    fileDigests: [
                        payloadPath: try StreamingFileSHA256.digest(ofFile: root.appendingPathComponent(payloadPath.rawValue)),
                        capabilityPath: Digest.sha256(capabilityData)
                    ])
            }
            let placeholders = Dictionary(
                uniqueKeysWithValues: try (UInt8(0)..<UInt8(4)).map {
                    (try NodeID(name: "node\(Int($0) + 1)"), Digest.sha256(Data([$0])))
                })
            let provisionalIdentity = try MTPOverlayClusterIdentity(
                baseClusterIdentity: base[0].manifest.clusterIdentity,
                mtpSourceDigest: digest, nodeOverlayDigests: placeholders
            )
            let provisional = try makeManifests(writers: writers, identity: provisionalIdentity)
            let packageDigests = Dictionary(
                uniqueKeysWithValues: try zip(provisional, receipts).map {
                    ($0.node, try overlayDigest(manifest: $0, receipt: $1))
                })
            let identity = try MTPOverlayClusterIdentity(
                baseClusterIdentity: base[0].manifest.clusterIdentity,
                mtpSourceDigest: digest, nodeOverlayDigests: packageDigests
            )
            let manifests = try makeManifests(writers: writers, identity: identity)
            for index in 0..<4 {
                try manifests[index].canonicalEncoding().write(to: staging[index].appendingPathComponent("manifest.json"))
                try CanonicalJSON.encode(receipts[index]).write(to: staging[index].appendingPathComponent("receipt.json"))
                try capabilityData.write(to: staging[index].appendingPathComponent("capabilities.json"))
            }
            try MTPOverlayManifest.validateCluster(manifests)
            for index in 0..<4 {
                _ = try PackageLoader.loadVerifiedMTPOverlay(
                    root: staging[index], basePackages: base, clusterManifests: manifests
                )
            }
            for index in 0..<4 {
                if renamex_np(staging[index].path, finals[index].path, UInt32(RENAME_EXCL)) != 0 {
                    throw MTPIntegrationError.ioFailed("MTP overlay publication failed: \(errno)")
                }
            }
            return try (0..<4).map {
                try PackageLoader.loadVerifiedMTPOverlay(
                    root: finals[$0], basePackages: base, clusterManifests: manifests
                )
            }
        } catch {
            for root in staging where FileManager.default.fileExists(atPath: root.path) {
                try? FileManager.default.removeItem(at: root)
            }
            throw error
        }
    }

    public static func loadBasePackages(root: URL) throws -> [VerifiedNodePackage] {
        let manifests = try (1...4).map {
            try JSONDecoder().decode(
                NodePackageManifest.self,
                from: Data(contentsOf: root.appendingPathComponent("node\($0)/manifest.json"))
            )
        }
        try NodePackageManifest.validateCluster(manifests)
        let packages = try (1...4).map {
            try PackageLoader.loadVerifiedNodePackage(
                root: root.appendingPathComponent("node\($0)"), clusterManifests: manifests
            )
        }
        for package in packages {
            let capabilitiesURL = package.root.appendingPathComponent("capabilities.json")
            let capabilities = try JSONDecoder().decode(V3PackageCapabilities.self, from: Data(contentsOf: capabilitiesURL))
            guard capabilities == V3PackageCapabilities(mtpStatus: .absentUnavailable),
                !package.manifest.placements.contains(where: { $0.tensor.rawValue.hasPrefix("mtp.") }),
                package.receipt.sourceDigest == packages[0].receipt.sourceDigest
            else { throw MTPIntegrationError.rejected("base packages are not a uniform MTP-free cluster") }
        }
        return packages
    }

    public static func verify(basePackagesDirectory: URL, overlaysDirectory: URL) throws -> [VerifiedMTPOverlay] {
        let base = try loadBasePackages(root: basePackagesDirectory)
        let manifests = try (1...4).map {
            try JSONDecoder().decode(
                MTPOverlayManifest.self,
                from: Data(contentsOf: overlaysDirectory.appendingPathComponent("node\($0)/manifest.json"))
            )
        }
        try MTPOverlayManifest.validateCluster(manifests)
        return try (1...4).map {
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlaysDirectory.appendingPathComponent("node\($0)"),
                basePackages: base, clusterManifests: manifests
            )
        }
    }

    private static func makeManifests(
        writers: [V3PackageWriter], identity: MTPOverlayClusterIdentity
    ) throws -> [MTPOverlayManifest] {
        try writers.enumerated().map { index, writer in
            let node = try NodeID(name: "node\(index + 1)")
            return try MTPOverlayManifest(
                node: node, rank: node.rank,
                clusterIdentity: identity, capabilities: V3PackageCapabilities(mtpStatus: .presentPacked),
                placements: writer.placements
            )
        }
    }

    fileprivate static func overlayDigest(manifest: MTPOverlayManifest, receipt: PackageReceipt) throws -> Digest {
        struct AuthenticatedManifest: Encodable {
            let formatVersion: UInt16
            let node: NodeID
            let rank: Rank
            let baseClusterIdentity: ClusterIdentity
            let mtpSourceDigest: Digest
            let capabilities: V3PackageCapabilities
            let placements: [TensorPlacement]
        }
        struct AuthenticatedOverlay: Encodable {
            let manifestDigest: Digest
            let receipt: PackageReceipt
        }
        let authenticated = AuthenticatedManifest(
            formatVersion: manifest.formatVersion, node: manifest.node, rank: manifest.rank,
            baseClusterIdentity: manifest.clusterIdentity.baseClusterIdentity,
            mtpSourceDigest: manifest.clusterIdentity.mtpSourceDigest,
            capabilities: manifest.capabilities, placements: manifest.placements
        )
        let manifestDigest = Digest.sha256(
            domain: "TTDD.mtp-overlay-authenticated-manifest.v1", content: try CanonicalJSON.encode(authenticated)
        )
        return Digest.sha256(
            domain: "TTDD.mtp-overlay-identity.v1",
            content: try CanonicalJSON.encode(AuthenticatedOverlay(manifestDigest: manifestDigest, receipt: receipt))
        )
    }
}

extension PackageLoader {
    public static func loadVerifiedMTPOverlay(
        root: URL,
        basePackages: [VerifiedNodePackage],
        clusterManifests: [MTPOverlayManifest]
    ) throws -> VerifiedMTPOverlay {
        guard basePackages.count == 4 else { throw MTPIntegrationError.rejected("incomplete base package cluster") }
        let baseManifests = basePackages.map(\.manifest)
        try NodePackageManifest.validateCluster(baseManifests)
        try MTPOverlayManifest.validateCluster(clusterManifests)
        let manifestURL = try PathContainment.resolveContainedFile(
            relativePath: PackagePath(rawValue: "manifest.json"), under: root
        )
        let receiptURL = try PathContainment.resolveContainedFile(
            relativePath: PackagePath(rawValue: "receipt.json"), under: root
        )
        let decoder = JSONDecoder()
        let manifest = try decoder.decode(MTPOverlayManifest.self, from: Data(contentsOf: manifestURL))
        try manifest.validate()
        guard clusterManifests.contains(manifest),
            manifest.clusterIdentity.baseClusterIdentity == baseManifests[0].clusterIdentity
        else { throw MTPIntegrationError.rejected("MTP overlay is incomplete or bound to the wrong base") }
        let receipt = try decoder.decode(PackageReceipt.self, from: Data(contentsOf: receiptURL))
        guard receipt.sourceDigest == manifest.clusterIdentity.mtpSourceDigest,
            try manifest.clusterIdentity.nodeOverlayDigests[manifest.node]
                == MTPOverlayPacker.overlayDigest(
                    manifest: manifest, receipt: receipt
                )
        else { throw MTPIntegrationError.rejected("MTP overlay identity or source digest mismatch") }
        let expectedPaths: Set<PackagePath> = [
            try PackagePath(rawValue: "payloads/mtp.bin"), try PackagePath(rawValue: "capabilities.json")
        ]
        guard Set(receipt.fileDigests.keys) == expectedPaths,
            Set(manifest.placements.map(\.payloadPath)) == [try PackagePath(rawValue: "payloads/mtp.bin")]
        else { throw MTPIntegrationError.rejected("MTP overlay contains missing or base payload entries") }
        var resolved: [PackagePath: URL] = [:]
        for (path, expected) in receipt.fileDigests {
            let url = try PathContainment.resolveContainedFile(relativePath: path, under: root)
            let actual = try StreamingFileSHA256.digest(ofFile: url)
            guard actual == expected else {
                throw PackerError.payloadDigestMismatch(
                    path: path.rawValue, expected: expected.hex, actual: actual.hex
                )
            }
            if path.rawValue == "payloads/mtp.bin" { resolved[path] = url }
        }
        let capabilities = try decoder.decode(
            V3PackageCapabilities.self,
            from: Data(contentsOf: root.appendingPathComponent("capabilities.json"))
        )
        guard capabilities == manifest.capabilities else {
            throw MTPIntegrationError.rejected("MTP overlay capability mismatch")
        }
        let size = try ["manifest.json", "receipt.json", "capabilities.json", "payloads/mtp.bin"].reduce(UInt64(0)) {
            try $0 + MTPFileIO.requireRegularFile(root.appendingPathComponent($1))
        }
        return VerifiedMTPOverlay(
            root: root, manifest: manifest, receipt: receipt, resolvedPayloads: resolved, byteSize: size
        )
    }
}
