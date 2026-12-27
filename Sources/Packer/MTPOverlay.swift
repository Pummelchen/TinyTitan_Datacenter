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

    public func validatePayloadRanges(fileSizes: [PackagePath: UInt64]) throws {
        let nodeManifest = try NodePackageManifest(
            node: node, rank: rank, clusterIdentity: clusterIdentity.baseClusterIdentity,
            verificationState: .verified, placements: placements
        )
        try nodeManifest.validatePayloadRanges(fileSizes: fileSizes)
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
        let mtpFD = open(mtp.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard mtpFD >= 0 else {
            throw MTPIntegrationError.ioFailed("cannot open MTP source \(mtp.path): \(errno)")
        }
        defer { close(mtpFD) }
        var mtpStatus = stat()
        guard fstat(mtpFD, &mtpStatus) == 0,
            (mtpStatus.st_mode & S_IFMT) == S_IFREG,
            mtpStatus.st_size >= 0
        else {
            throw MTPIntegrationError.rejected("MTP source is not a regular, non-symlink file")
        }
        let mtpByteSize = UInt64(mtpStatus.st_size)
        let digest = try StreamingFileSHA256.digest(
            fileDescriptor: mtpFD, offset: 0, length: mtpByteSize
        )
        guard digest == configuration.expectedMTPDigest else {
            throw MTPIntegrationError.rejected("MTP SHA-256 mismatch")
        }
        let tensors = try MTPSafetensorsReader.read(url: mtp, expectedShapes: configuration.expectedMTPShapes)
        var pathStatus = stat()
        guard lstat(mtp.path, &pathStatus) == 0,
            (pathStatus.st_mode & S_IFMT) == S_IFREG,
            pathStatus.st_dev == mtpStatus.st_dev,
            pathStatus.st_ino == mtpStatus.st_ino,
            pathStatus.st_size == mtpStatus.st_size
        else {
            throw MTPIntegrationError.rejected("MTP source changed during verification")
        }
        let parsedDigest = try StreamingFileSHA256.digest(ofFile: mtp)
        guard parsedDigest == digest else {
            throw MTPIntegrationError.rejected("MTP source changed during header verification")
        }
        try FileManager.default.createDirectory(at: output, withIntermediateDirectories: true)
        let runID = UUID().uuidString
        let staging = finals.map { output.appendingPathComponent(".\($0.lastPathComponent).staging-\(runID)") }
        var published: [Int] = []
        do {
            let writers = try staging.map { try V3PackageWriter(root: $0) }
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
            try verifyCopiedOverlayPayloads(
                sourceFD: mtpFD, writers: writers, stagingRoots: staging, tensors: tensors
            )
            let recheckedDigest = try StreamingFileSHA256.digest(
                fileDescriptor: mtpFD, offset: 0, length: mtpByteSize
            )
            guard recheckedDigest == digest else {
                throw MTPIntegrationError.rejected("MTP source changed while copying")
            }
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
                published.append(index)
            }
            return try (0..<4).map {
                try PackageLoader.loadVerifiedMTPOverlay(
                    root: finals[$0], basePackages: base, clusterManifests: manifests
                )
            }
        } catch {
            let fm = FileManager.default
            var rollbackFailures: [String] = []
            for index in published.reversed() {
                do {
                    try fm.moveItem(at: finals[index], to: staging[index])
                } catch {
                    rollbackFailures.append("\(finals[index].path): \(error)")
                }
            }
            for root in staging where fm.fileExists(atPath: root.path) {
                try? fm.removeItem(at: root)
            }
            if !rollbackFailures.isEmpty {
                throw MTPIntegrationError.ioFailed(
                    "MTP overlay publication failed with rollback errors: \(rollbackFailures.joined(separator: "; "))"
                )
            }
            throw error
        }
    }

    /// Confirms every copied tensor range in every staged overlay equals the bytes
    /// read back from the single descriptor whose SHA-256 matched `expectedMTPDigest`.
    private static func verifyCopiedOverlayPayloads(
        sourceFD: Int32,
        writers: [V3PackageWriter],
        stagingRoots: [URL],
        tensors: [MTPSourceTensor]
    ) throws {
        let tensorsByName = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0) })
        for (index, writer) in writers.enumerated() {
            let payloadURL = stagingRoots[index].appendingPathComponent("payloads/mtp.bin")
            let payloadFD = open(payloadURL.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
            guard payloadFD >= 0 else {
                throw MTPIntegrationError.ioFailed("cannot open staged MTP payload: \(errno)")
            }
            defer { close(payloadFD) }
            var verified = Set<String>()
            for placement in writer.placements {
                let name = placement.tensor.rawValue
                guard let tensor = tensorsByName[name],
                    verified.insert(name).inserted,
                    placement.payloadRange.length >= tensor.byteLength,
                    tensor.byteLength <= UInt64(Int64.max),
                    tensor.payloadOffset <= UInt64(Int64.max) - tensor.byteLength,
                    placement.payloadRange.offset <= UInt64(Int64.max) - tensor.byteLength
                else {
                    throw MTPIntegrationError.rejected(
                        "MTP overlay placement does not match the verified source tensor: \(name)"
                    )
                }
                var compared: UInt64 = 0
                while compared < tensor.byteLength {
                    let chunk = min(UInt64(MTPFileIO.chunkSize), tensor.byteLength - compared)
                    let sourceBytes = try MTPFileIO.readExact(
                        fd: sourceFD,
                        offset: tensor.payloadOffset + compared,
                        length: chunk,
                        label: "verified MTP source tensor \(name)"
                    )
                    let stagedBytes = try MTPFileIO.readExact(
                        fd: payloadFD,
                        offset: placement.payloadRange.offset + compared,
                        length: chunk,
                        label: "staged MTP payload"
                    )
                    guard sourceBytes == stagedBytes else {
                        throw MTPIntegrationError.rejected(
                            "MTP overlay payload no longer matches verified source tensor \(name)"
                        )
                    }
                    compared += chunk
                }
            }
            guard verified.count == tensorsByName.count else {
                throw MTPIntegrationError.rejected("MTP overlay omits a verified source tensor")
            }
        }
    }

    public static func loadBasePackages(root: URL) throws -> [VerifiedNodePackage] {
        let manifests = try (1...4).map { nodeIndex in
            let path = try PackagePath(rawValue: "node\(nodeIndex)/manifest.json")
            return try JSONDecoder().decode(
                NodePackageManifest.self,
                from: MTPOverlayIO.readContainedData(path, under: root).data
            )
        }
        try NodePackageManifest.validateCluster(manifests)
        let packages = try (1...4).map {
            try PackageLoader.loadVerifiedNodePackage(
                root: root.appendingPathComponent("node\($0)"), clusterManifests: manifests
            )
        }
        for package in packages {
            let capabilityPath = try PackagePath(rawValue: "capabilities.json")
            let capabilities = try JSONDecoder().decode(
                V3PackageCapabilities.self,
                from: MTPOverlayIO.readContainedData(capabilityPath, under: package.root).data
            )
            guard capabilities == V3PackageCapabilities(mtpStatus: .absentUnavailable),
                !package.manifest.placements.contains(where: { $0.tensor.rawValue.hasPrefix("mtp.") }),
                package.receipt.sourceDigest == packages[0].receipt.sourceDigest
            else { throw MTPIntegrationError.rejected("base packages are not a uniform MTP-free cluster") }
        }
        return packages
    }

    public static func verify(basePackagesDirectory: URL, overlaysDirectory: URL) throws -> [VerifiedMTPOverlay] {
        let base = try loadBasePackages(root: basePackagesDirectory)
        let manifests = try (1...4).map { nodeIndex in
            let path = try PackagePath(rawValue: "node\(nodeIndex)/manifest.json")
            return try JSONDecoder().decode(
                MTPOverlayManifest.self,
                from: MTPOverlayIO.readContainedData(path, under: overlaysDirectory).data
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
        let manifestPath = try PackagePath(rawValue: "manifest.json")
        let receiptPath = try PackagePath(rawValue: "receipt.json")
        let capabilityPath = try PackagePath(rawValue: "capabilities.json")
        let payloadPath = try PackagePath(rawValue: "payloads/mtp.bin")
        let manifestResult = try MTPOverlayIO.readContainedData(manifestPath, under: root)
        let receiptResult = try MTPOverlayIO.readContainedData(receiptPath, under: root)
        let decoder = JSONDecoder()
        let manifest = try decoder.decode(MTPOverlayManifest.self, from: manifestResult.data)
        try manifest.validate()
        guard clusterManifests.contains(manifest),
            manifest.clusterIdentity.baseClusterIdentity == baseManifests[0].clusterIdentity
        else { throw MTPIntegrationError.rejected("MTP overlay is incomplete or bound to the wrong base") }
        let receipt = try decoder.decode(PackageReceipt.self, from: receiptResult.data)
        guard receipt.sourceDigest == manifest.clusterIdentity.mtpSourceDigest,
            try manifest.clusterIdentity.nodeOverlayDigests[manifest.node]
                == MTPOverlayPacker.overlayDigest(
                    manifest: manifest, receipt: receipt
                )
        else { throw MTPIntegrationError.rejected("MTP overlay identity or source digest mismatch") }
        let expectedPaths: Set<PackagePath> = [payloadPath, capabilityPath]
        guard Set(receipt.fileDigests.keys) == expectedPaths,
            Set(manifest.placements.map(\.payloadPath)) == [payloadPath]
        else { throw MTPIntegrationError.rejected("MTP overlay contains missing or base payload entries") }
        var resolved: [PackagePath: URL] = [:]
        var fileSizes: [PackagePath: UInt64] = [:]
        for (path, expected) in receipt.fileDigests {
            let result = try PathContainment.withContainedFile(relativePath: path, under: root) { fd, url, size in
                (try StreamingFileSHA256.digest(fileDescriptor: fd), url, size)
            }
            let actual = result.0
            guard actual == expected else {
                throw PackerError.payloadDigestMismatch(
                    path: path.rawValue, expected: expected.hex, actual: actual.hex
                )
            }
            fileSizes[path] = result.2
            if path == payloadPath { resolved[path] = result.1 }
        }
        try manifest.validatePayloadRanges(fileSizes: fileSizes)
        let capabilityResult = try MTPOverlayIO.readContainedData(capabilityPath, under: root)
        let capabilities = try decoder.decode(
            V3PackageCapabilities.self,
            from: capabilityResult.data
        )
        guard capabilities == manifest.capabilities else {
            throw MTPIntegrationError.rejected("MTP overlay capability mismatch")
        }
        guard let payloadSize = fileSizes[payloadPath] else {
            throw MTPIntegrationError.rejected("MTP overlay payload is missing from the receipt")
        }
        var size: UInt64 = 0
        for part in [manifestResult.size, receiptResult.size, capabilityResult.size, payloadSize] {
            let (next, overflow) = size.addingReportingOverflow(part)
            guard !overflow else {
                throw MTPIntegrationError.rejected("MTP overlay byte size overflow")
            }
            size = next
        }
        return VerifiedMTPOverlay(
            root: root, manifest: manifest, receipt: receipt, resolvedPayloads: resolved, byteSize: size
        )
    }
}

private enum MTPOverlayIO {
    static let maximumMetadataBytes: UInt64 = 16 * 1024 * 1024

    static func readContainedData(
        _ relativePath: PackagePath,
        under root: URL,
        maximumBytes: UInt64 = maximumMetadataBytes
    ) throws -> (data: Data, size: UInt64) {
        try PathContainment.withContainedFile(relativePath: relativePath, under: root) { fd, _, size in
            guard size <= maximumBytes else {
                throw MTPIntegrationError.rejected(
                    "MTP overlay metadata exceeds size cap (\(size) > \(maximumBytes)): \(relativePath.rawValue)"
                )
            }
            let data = try MTPFileIO.readExact(fd: fd, offset: 0, length: size, label: relativePath.rawValue)
            return (data: data, size: size)
        }
    }
}
