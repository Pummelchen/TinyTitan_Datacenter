import Foundation
import TTDDCore

public struct NodePackageManifest: Equatable, Sendable {
    public static let currentFormatVersion: UInt16 = 1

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
        guard node.rank == rank else { throw TTDDPackageError.nodeRankMismatch }
        guard formatVersion == clusterIdentity.packageFormatVersion else {
            throw TTDDPackageError.formatVersionMismatch(
                manifest: formatVersion,
                cluster: clusterIdentity.packageFormatVersion
            )
        }
        for placement in placements {
            guard placement.payloadRange.isPayloadAligned else {
                throw TTDDPackageError.unalignedPayloadRange(
                    offset: placement.payloadRange.offset,
                    length: placement.payloadRange.length
                )
            }
            guard placement.physicalRanks.contains(rank) else {
                throw TTDDPackageError.placementNotPhysicalOnNode(
                    tensor: placement.tensor.rawValue,
                    node: node.name
                )
            }
        }
    }

    public func canonicalEncoding() throws -> Data {
        try CanonicalJSON.encode(self)
    }

    public func canonicalDigest() throws -> Digest {
        Digest.sha256(domain: "TTDD.node-package-manifest.v1", content: try canonicalEncoding())
    }

    public static func validateCluster(_ manifests: [NodePackageManifest]) throws {
        guard manifests.count == 4 else {
            throw TTDDPackageError.invalidClusterManifestCount(manifests.count)
        }
        var ranks = Set<Rank>()
        var identity: ClusterIdentity?
        for manifest in manifests {
            try manifest.validate()
            guard ranks.insert(manifest.rank).inserted else {
                throw TTDDPackageError.duplicateManifestRank(manifest.rank.rawValue)
            }
            if let identity, identity != manifest.clusterIdentity {
                throw TTDDPackageError.clusterIdentityMismatch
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
                throw TTDDPackageError.missingAuthoritativeCoverage(tensor.rawValue)
            }
            let wholeTensor = authoritative.filter { $0.placement.logicalRange == nil }
            let ranged = authoritative.compactMap { $0.placement.logicalRange }
            guard wholeTensor.isEmpty || ranged.isEmpty else {
                throw TTDDPackageError.mixedLogicalCoverage(tensor.rawValue)
            }
            if !wholeTensor.isEmpty {
                guard wholeTensor.count == 1, authoritative.count == 1 else {
                    throw TTDDPackageError.duplicateAuthoritativeCoverage(tensor.rawValue)
                }
                continue
            }
            try validateLogicalCoverage(of: tensor, ranges: ranged)
        }
    }

    private static func validateLogicalCoverage(of tensor: TensorID, ranges: [ByteRange]) throws {
        let sorted = ranges.sorted {
            ($0.offset, $0.length) < ($1.offset, $1.length)
        }
        var expectedOffset = UInt64(0)
        for range in sorted {
            if range.offset > expectedOffset {
                throw TTDDPackageError.logicalCoverageGap(
                    tensor: tensor.rawValue,
                    expected: expectedOffset,
                    actual: range.offset
                )
            }
            if range.offset < expectedOffset {
                if range.offset == 0 && range.end == expectedOffset {
                    throw TTDDPackageError.duplicateAuthoritativeCoverage(tensor.rawValue)
                }
                throw TTDDPackageError.logicalCoverageOverlap(tensor.rawValue)
            }
            expectedOffset = range.end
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
