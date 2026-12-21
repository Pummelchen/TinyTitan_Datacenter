import Foundation
import Core

public enum PayloadRangeValidationError: Error, Equatable, Sendable {
    case missingPayloadFile(String)
    case payloadRangeExceedsFile(path: String, offset: UInt64, length: UInt64, fileSize: UInt64)
}

public struct NodePackageManifest: Equatable, Sendable {
    /// Format version 2 corresponds to Plan V3 (4-way group-64 sliced experts + hardened validation).
    public static let currentFormatVersion: UInt16 = 2

    public let formatVersion: UInt16
    public let node: NodeID
    public let rank: Rank
    public let clusterIdentity: ClusterIdentity
    public let verificationState: PackageVerificationState
    public let placements: [TensorPlacement]

    public init(
        formatVersion: UInt16 = NodePackageManifest.currentFormatVersion,
        node: NodeID,
        rank: Rank,
        clusterIdentity: ClusterIdentity,
        verificationState: PackageVerificationState,
        placements: [TensorPlacement]
    ) throws {
        self.formatVersion = formatVersion
        self.node = node
        self.rank = rank
        self.clusterIdentity = clusterIdentity
        self.verificationState = verificationState
        let decorated = try placements.map { (placement: $0, key: try CanonicalJSON.encode($0)) }
        self.placements = decorated.sorted {
            $0.key.lexicographicallyPrecedes($1.key)
        }.map(\.placement)
        try validate()
    }

    public static func synthetic(
        node: NodeID,
        clusterIdentity: ClusterIdentity,
        placements: [TensorPlacement]
    ) throws -> NodePackageManifest {
        try NodePackageManifest(
            node: node,
            rank: node.rank,
            clusterIdentity: clusterIdentity,
            verificationState: .synthetic,
            placements: placements
        )
    }

    public func validate() throws {
        guard node.rank == rank else { throw PackageError.nodeRankMismatch }
        guard formatVersion == clusterIdentity.packageFormatVersion else {
            throw PackageError.formatVersionMismatch(
                manifest: formatVersion,
                cluster: clusterIdentity.packageFormatVersion
            )
        }
        for placement in placements {
            if placement.logicalRange != nil {
                guard placement.logicalDimension >= 0,
                    placement.logicalDimension < placement.shape.dimensions.count
                else { throw PackageError.invalidLogicalDimension(placement.logicalDimension) }
            }
            guard placement.payloadRange.isPayloadAligned else {
                throw PackageError.unalignedPayloadRange(
                    offset: placement.payloadRange.offset,
                    length: placement.payloadRange.length
                )
            }
            guard placement.physicalRanks.contains(rank) else {
                throw PackageError.placementNotPhysicalOnNode(
                    tensor: placement.tensor.rawValue,
                    node: node.name
                )
            }
        }
        let placementsByPath = Dictionary(grouping: placements, by: \.payloadPath)
        for (path, pathPlacements) in placementsByPath {
            let sorted = pathPlacements.map(\.payloadRange).sorted {
                ($0.offset, $0.length) < ($1.offset, $1.length)
            }
            for index in 1..<sorted.count {
                let previous = sorted[index - 1]
                let current = sorted[index]
                if current.offset < previous.end {
                    throw PackageError.overlappingPayloadRange(
                        path: path.rawValue,
                        first: previous,
                        second: current
                    )
                }
            }
        }
    }

    public func canonicalEncoding() throws -> Data {
        try CanonicalJSON.encode(self)
    }

    public func canonicalDigest() throws -> Digest {
        Digest.sha256(domain: "TTDD.node-package-manifest.v1", content: try canonicalEncoding())
    }

    /// Verifies that every placement names a payload present on disk and that its
    /// aligned payload range fits within that file.
    public func validatePayloadRanges(fileSizes: [PackagePath: UInt64]) throws {
        for placement in placements {
            guard let fileSize = fileSizes[placement.payloadPath] else {
                throw PayloadRangeValidationError.missingPayloadFile(placement.payloadPath.rawValue)
            }
            guard placement.payloadRange.end <= fileSize else {
                throw PayloadRangeValidationError.payloadRangeExceedsFile(
                    path: placement.payloadPath.rawValue,
                    offset: placement.payloadRange.offset,
                    length: placement.payloadRange.length,
                    fileSize: fileSize
                )
            }
        }
    }

    public static func validateCluster(_ manifests: [NodePackageManifest]) throws {
        guard manifests.count == 4 else {
            throw PackageError.invalidClusterManifestCount(manifests.count)
        }
        var ranks = Set<Rank>()
        var identity: ClusterIdentity?
        for manifest in manifests {
            try manifest.validate()
            guard ranks.insert(manifest.rank).inserted else {
                throw PackageError.duplicateManifestRank(manifest.rank.rawValue)
            }
            if let identity, identity != manifest.clusterIdentity {
                throw PackageError.clusterIdentityMismatch
            }
            identity = manifest.clusterIdentity
        }

        let allPlacements = manifests.flatMap { manifest in
            manifest.placements.map { (manifest: manifest, placement: $0) }
        }
        let tensorGroups = Dictionary(grouping: allPlacements, by: { $0.placement.tensor })
        for (tensor, entries) in tensorGroups {
            let authoritative = entries.filter { $0.manifest.rank == $0.placement.authoritativeOwner }
            guard !authoritative.isEmpty else {
                throw PackageError.missingAuthoritativeCoverage(tensor.rawValue)
            }
            let wholeTensor = authoritative.filter { $0.placement.logicalRange == nil }
            let ranged = authoritative.compactMap { $0.placement.logicalRange }
            guard wholeTensor.isEmpty || ranged.isEmpty else {
                throw PackageError.mixedLogicalCoverage(tensor.rawValue)
            }
            if !wholeTensor.isEmpty {
                guard wholeTensor.count == 1, authoritative.count == 1 else {
                    throw PackageError.duplicateAuthoritativeCoverage(tensor.rawValue)
                }
            } else {
                let placements = authoritative.map(\.placement)
                guard let first = placements.first else { throw PackageError.missingAuthoritativeCoverage(tensor.rawValue) }
                for placement in placements where placement.shape != first.shape || placement.logicalDimension != first.logicalDimension {
                    throw PackageError.inconsistentLogicalGeometry(tensor.rawValue)
                }
                try validateLogicalCoverage(
                    of: tensor,
                    ranges: ranged,
                    expectedExtent: first.shape.dimensions[first.logicalDimension]
                )
            }

            // A non-owner cannot add a slice by declaring itself a replica.
            let byRange = Dictionary(grouping: authoritative, by: { $0.placement.logicalRange })
            for entry in entries where entry.manifest.rank != entry.placement.authoritativeOwner {
                let owner = byRange[entry.placement.logicalRange]?.first?.placement
                guard owner?.authoritativeOwner == entry.placement.authoritativeOwner,
                    owner?.physicalReplicas.contains(entry.manifest.rank) == true
                else {
                    throw PackageError.mismatchedPhysicalReplica(
                        tensor: tensor.rawValue, rank: entry.manifest.rank.rawValue
                    )
                }
            }

            // Verify every declared physical replica exists on its target node with matching metadata.
            for authEntry in authoritative {
                let auth = authEntry.placement
                for replicaRank in auth.physicalReplicas {
                    let matchingOnRank = entries.filter {
                        $0.manifest.rank == replicaRank && $0.placement.logicalRange == auth.logicalRange
                    }
                    guard let replicaEntry = matchingOnRank.first else {
                        throw PackageError.missingPhysicalReplica(
                            tensor: tensor.rawValue,
                            rank: replicaRank.rawValue
                        )
                    }
                    let replica = replicaEntry.placement
                    guard matchingOnRank.count == 1,
                        replica.shape == auth.shape,
                        replica.logicalDimension == auth.logicalDimension,
                        replica.authoritativeOwner == auth.authoritativeOwner,
                        replica.physicalReplicas == auth.physicalReplicas,
                        replica.consumers == auth.consumers
                    else {
                        throw PackageError.mismatchedPhysicalReplica(
                            tensor: tensor.rawValue,
                            rank: replicaRank.rawValue
                        )
                    }
                }
            }
        }
    }

    private static func validateLogicalCoverage(
        of tensor: TensorID,
        ranges: [ByteRange],
        expectedExtent: UInt64
    ) throws {
        let sorted = ranges.sorted {
            ($0.offset, $0.length) < ($1.offset, $1.length)
        }
        var expectedOffset = UInt64(0)
        for range in sorted {
            if range.offset > expectedOffset {
                throw PackageError.logicalCoverageGap(
                    tensor: tensor.rawValue,
                    expected: expectedOffset,
                    actual: range.offset
                )
            }
            if range.offset < expectedOffset {
                if range.offset == 0 && range.end == expectedOffset {
                    throw PackageError.duplicateAuthoritativeCoverage(tensor.rawValue)
                }
                throw PackageError.logicalCoverageOverlap(tensor.rawValue)
            }
            expectedOffset = range.end
        }
        guard expectedOffset == expectedExtent else {
            throw PackageError.logicalCoverageExtentMismatch(
                tensor: tensor.rawValue,
                expected: expectedExtent,
                actual: expectedOffset
            )
        }
    }
}

extension NodePackageManifest: Codable {
    private enum CodingKeys: String, CodingKey {
        case formatVersion
        case node
        case rank
        case clusterIdentity
        case verificationState
        case placements
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        try self.init(
            formatVersion: container.decode(UInt16.self, forKey: .formatVersion),
            node: container.decode(NodeID.self, forKey: .node),
            rank: container.decode(Rank.self, forKey: .rank),
            clusterIdentity: container.decode(ClusterIdentity.self, forKey: .clusterIdentity),
            verificationState: container.decode(PackageVerificationState.self, forKey: .verificationState),
            placements: container.decode([TensorPlacement].self, forKey: .placements)
        )
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(formatVersion, forKey: .formatVersion)
        try container.encode(node, forKey: .node)
        try container.encode(rank, forKey: .rank)
        try container.encode(clusterIdentity, forKey: .clusterIdentity)
        try container.encode(verificationState, forKey: .verificationState)
        try container.encode(placements, forKey: .placements)
    }
}
