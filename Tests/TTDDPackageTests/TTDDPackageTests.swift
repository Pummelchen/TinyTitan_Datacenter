import Foundation
import XCTest
import TTDDCore
@testable import TTDDPackage

final class TTDDPackageTests: XCTestCase {
    func testTensorIDAndShapeHaveValidatedStableCodableForms() throws {
        let tensor = try TensorID(rawValue: "model.layers.0.experts.0")
        XCTAssertEqual(try canonicalEncode(tensor), Data("\"model.layers.0.experts.0\"".utf8))
        XCTAssertThrowsError(try TensorID(rawValue: ""))

        let shape = try TensorShape(dimensions: [2, 3, 4])
        XCTAssertEqual(shape.dimensions, [2, 3, 4])
        XCTAssertEqual(try JSONDecoder().decode(TensorShape.self, from: canonicalEncode(shape)), shape)
        XCTAssertThrowsError(try TensorShape(dimensions: [2, 0, 4]))
        XCTAssertThrowsError(try JSONDecoder().decode(
            TensorShape.self,
            from: Data("{\"dimensions\":[2,0,4]}".utf8)
        ))
    }

    func testByteRangeRejectsOverflowBeforeComputingItsEnd() throws {
        let lastRepresentableEnd = try ByteRange(offset: UInt64.max - 1, length: 1)
        XCTAssertEqual(lastRepresentableEnd.end, UInt64.max)
        XCTAssertEqual(try ByteRange(offset: UInt64.max, length: 0).end, UInt64.max)
        XCTAssertThrowsError(try ByteRange(offset: UInt64.max, length: 1))
        XCTAssertThrowsError(try ByteRange(offset: UInt64.max - 1, length: 2))
        XCTAssertThrowsError(try JSONDecoder().decode(
            ByteRange.self,
            from: Data("{\"length\":1,\"offset\":\(UInt64.max)}".utf8)
        ))
    }

    func testPayloadRangesRequire16KiBAlignmentButLogicalRangesDoNot() throws {
        XCTAssertNoThrow(try makeManifest(placements: [makePlacement(
            logicalRange: ByteRange(offset: 1, length: 127),
            payloadOffset: 16 * 1024,
            payloadLength: 32 * 1024
        )]))
        for (offset, length) in [(UInt64(1), UInt64(16 * 1024)), (UInt64(0), UInt64(1))] {
            XCTAssertThrowsError(try makeManifest(placements: [makePlacement(
                payloadOffset: offset,
                payloadLength: length
            )]))
        }
    }

    func testManifestPathsMustBeContainedRelativePaths() throws {
        for path in ["payload.bin", "tensors/layer-0/expert-1.bin", "a/./b", "a//b"] {
            XCTAssertEqual(try PackagePath(rawValue: path).rawValue, path)
        }
        for path in ["", "/tmp/payload.bin", "../payload.bin", "a/../payload.bin", "a/../../payload.bin"] {
            XCTAssertThrowsError(try PackagePath(rawValue: path), "accepted invalid path: \(path)")
        }
        XCTAssertThrowsError(try JSONDecoder().decode(PackagePath.self, from: Data("\"../escape\"".utf8)))
    }

    func testPlacementSeparatesAuthoritativeOwnerReplicasAndConsumers() throws {
        let placement = try makePlacement(
            owner: rank(0),
            replicas: [rank(1), rank(2)],
            consumers: [rank(1), rank(3)]
        )
        XCTAssertEqual(placement.authoritativeOwner, rank(0))
        XCTAssertEqual(placement.physicalReplicas, [rank(1), rank(2)])
        XCTAssertEqual(placement.consumers, [rank(1), rank(3)])
        XCTAssertEqual(Set(placement.physicalRanks), Set([rank(0), rank(1), rank(2)]))

        let manifest = try makeManifest(nodeIndex: 2, placements: [placement])
        XCTAssertNoThrow(try manifest.validate())
        XCTAssertThrowsError(try makeManifest(nodeIndex: 4, placements: [placement]))
        XCTAssertThrowsError(try makePlacement(replicas: [rank(1), rank(1)]))
        XCTAssertThrowsError(try makePlacement(owner: rank(1), replicas: [rank(1)]))
        XCTAssertThrowsError(try makePlacement(consumers: [rank(1), rank(1)]))
    }

    func testManifestRejectsNodeRankAndFormatVersionDisagreement() throws {
        XCTAssertThrowsError(try makeManifest(nodeIndex: 1, rank: rank(1)))
        XCTAssertThrowsError(try makeManifest(formatVersion: 2))
    }

    func testSyntheticFixturesCannotBeLabeledVerified() throws {
        let manifest = try NodePackageManifest.synthetic(
            node: node(1),
            clusterIdentity: makeIdentity(),
            placements: [makePlacement()]
        )
        XCTAssertEqual(manifest.verificationState, .synthetic)
        XCTAssertNotEqual(manifest.verificationState, .verified)
    }

    func testManifestCanonicalEncodingAndDigestIgnorePlacementOrder() throws {
        let first = try makePlacement(tensor: "tensor-b", logicalRange: ByteRange(offset: 512, length: 512))
        let second = try makePlacement(tensor: "tensor-a", logicalRange: ByteRange(offset: 0, length: 512))
        let forward = try makeManifest(placements: [first, second])
        let reversed = try makeManifest(placements: [second, first])
        XCTAssertEqual(forward, reversed)
        XCTAssertEqual(try forward.canonicalEncoding(), try reversed.canonicalEncoding())
        XCTAssertEqual(try forward.canonicalDigest(), try reversed.canonicalDigest())
        XCTAssertNotEqual(try forward.canonicalDigest(), Digest.sha256(try forward.canonicalEncoding()))
    }

    func testGlobalCoverageAcceptsDisjointCompleteRanges() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 256, length: 256),
            ByteRange(offset: 512, length: 256),
            ByteRange(offset: 768, length: 256),
        ])
        XCTAssertNoThrow(try NodePackageManifest.validateCluster(manifests))
    }

    func testGlobalCoverageRejectsDuplicateAuthoritativeCoverage() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 512, length: 256),
            ByteRange(offset: 768, length: 256),
        ])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))

        let wholeTensorPlacements = try (0..<4).map { index in
            [try makePlacement(tensor: "whole", owner: rank(UInt8(index)))]
        }
        let wholeTensorDuplicates = try makeClusterManifests(placements: wholeTensorPlacements)
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(wholeTensorDuplicates))
    }

    func testGlobalCoverageRejectsGaps() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 512),
            ByteRange(offset: 768, length: 256),
            nil,
            nil,
        ], tensorPrefix: "gapped")
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))
    }

    func testGlobalCoverageRejectsOverlaps() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 768),
            ByteRange(offset: 512, length: 512),
            nil,
            nil,
        ], tensorPrefix: "overlapping")
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))
    }

    func testIntentionalReplicasDoNotCountAsDuplicateAuthority() throws {
        let sharedRange = try ByteRange(offset: 0, length: 1024)
        let authoritative = try makePlacement(
            tensor: "replicated",
            logicalRange: sharedRange,
            owner: rank(0),
            replicas: [rank(1)]
        )
        let replica = try makePlacement(
            tensor: "replicated",
            logicalRange: sharedRange,
            owner: rank(0),
            replicas: [rank(1)]
        )
        let manifests = try makeClusterManifests(placements: [[authoritative], [replica], [], []])
        XCTAssertNoThrow(try NodePackageManifest.validateCluster(manifests))
    }

    func testExpertOwnershipCoversEveryLayerAndExpertExactlyOnce() throws {
        let ownership = ExpertOwnership()
        let ranges = try (0..<4).map { try ownership.authoritativeRange(for: rank(UInt8($0))) }
        XCTAssertEqual(ranges.map(\.lowerBound), [0, 128, 256, 384])
        XCTAssertEqual(ranges.map(\.upperBound), [128, 256, 384, 512])

        for layer in UInt8(0)..<UInt8(48) {
            for expert in UInt16(0)..<UInt16(512) {
                let owner = try ownership.owner(layer: layer, expert: expert)
                XCTAssertEqual(owner, rank(UInt8(expert / 128)))
                XCTAssertEqual(ranges.filter { $0.contains(expert) }.count, 1)
            }
        }
        XCTAssertThrowsError(try ownership.owner(layer: 48, expert: 0))
        XCTAssertThrowsError(try ownership.owner(layer: 0, expert: 512))
    }

    func testPLEAssignsFourOfSixteenHeadsPerRank() throws {
        for head in UInt8(0)..<UInt8(16) {
            XCTAssertEqual(try PLEAssignment.owner(ofHead: head), rank(head / 4))
        }
        for value in UInt8(0)..<UInt8(4) {
            let heads = try PLEAssignment.heads(for: rank(value))
            XCTAssertEqual(heads, (value * 4)..<(value * 4 + 4))
        }
        XCTAssertThrowsError(try PLEAssignment.owner(ofHead: 16))
    }

    func testQSAKVOwnershipUsesTwoPhysicalConsumerNodesPerHead() throws {
        let kv0 = try QSAPlacement.assignment(forKVHead: 0)
        XCTAssertEqual(kv0.queryHeadStart, 0)
        XCTAssertEqual(kv0.queryHeadEnd, 11)
        XCTAssertEqual(kv0.authoritativeOwner, rank(0))
        XCTAssertEqual(kv0.physicalReplicas, [rank(1)])
        XCTAssertEqual(kv0.physicalRanks, [rank(0), rank(1)])
        XCTAssertEqual(kv0.consumers, [rank(0), rank(1)])

        let kv1 = try QSAPlacement.assignment(forKVHead: 1)
        XCTAssertEqual(kv1.queryHeadStart, 12)
        XCTAssertEqual(kv1.queryHeadEnd, 23)
        XCTAssertEqual(kv1.authoritativeOwner, rank(2))
        XCTAssertEqual(kv1.physicalReplicas, [rank(3)])
        XCTAssertEqual(kv1.physicalRanks, [rank(2), rank(3)])
        XCTAssertEqual(kv1.consumers, [rank(2), rank(3)])

        for head in UInt8(0)..<UInt8(24) {
            let assignment = try QSAPlacement.assignment(forQueryHead: head)
            XCTAssertEqual(assignment.kvHead, head < 12 ? 0 : 1)
        }
        XCTAssertThrowsError(try QSAPlacement.assignment(forKVHead: 2))
        XCTAssertThrowsError(try QSAPlacement.assignment(forQueryHead: 24))
    }

    func testRoutePlanPreservesEveryOriginalTopKSlotAndUsesAuthoritativeOwner() throws {
        let experts: [UInt16] = [0, 127, 128, 255, 256, 383, 384, 511, 42, 400]
        let plan = try RoutePlan(layer: 47, expertIDs: experts)
        XCTAssertEqual(plan.slots.map(\.originalTopKSlot), Array(UInt16(0)..<UInt16(10)))
        XCTAssertEqual(plan.slots.map(\.expertID), experts)
        XCTAssertEqual(plan.slots.map(\.authoritativeRank), [
            rank(0), rank(0), rank(1), rank(1), rank(2),
            rank(2), rank(3), rank(3), rank(0), rank(3),
        ])
        XCTAssertThrowsError(try RoutePlan(layer: 48, expertIDs: experts))
        XCTAssertThrowsError(try RoutePlan(layer: 48, expertIDs: []))
        XCTAssertThrowsError(try RoutePlan(layer: 0, expertIDs: [512]))
    }
}

private func rank(_ value: UInt8) -> Rank {
    Rank(rawValue: value)!
}

private func node(_ index: Int) -> NodeID {
    try! NodeID(name: "node\(index)")
}

private func digest(_ value: UInt8) -> Digest {
    try! Digest(bytes: Data(repeating: value, count: 32))
}

private func makeIdentity() throws -> ClusterIdentity {
    try ClusterIdentity(
        protocolVersion: 1,
        packageFormatVersion: 1,
        modelIdentity: "synthetic-model",
        topologyIdentity: "synthetic-ring",
        nodePackageDigests: Dictionary(uniqueKeysWithValues: (1...4).map {
            (node($0), digest(UInt8($0)))
        })
    )
}

private func makePlacement(
    tensor: String = "tensor",
    logicalRange: ByteRange? = nil,
    owner: Rank = rank(0),
    replicas: [Rank] = [],
    consumers: [Rank] = [],
    payloadOffset: UInt64 = 0,
    payloadLength: UInt64 = 16 * 1024
) throws -> TensorPlacement {
    try TensorPlacement(
        tensor: TensorID(rawValue: tensor),
        shape: TensorShape(dimensions: [1]),
        logicalRange: logicalRange,
        payloadPath: PackagePath(rawValue: "payloads/\(tensor).bin"),
        payloadRange: ByteRange(offset: payloadOffset, length: payloadLength),
        authoritativeOwner: owner,
        physicalReplicas: replicas,
        consumers: consumers
    )
}

private func makeManifest(
    nodeIndex: Int = 1,
    rank: Rank? = nil,
    formatVersion: UInt16 = 1,
    placements: [TensorPlacement]? = nil
) throws -> NodePackageManifest {
    let node = node(nodeIndex)
    return try NodePackageManifest(
        formatVersion: formatVersion,
        node: node,
        rank: rank ?? node.rank,
        clusterIdentity: makeIdentity(),
        verificationState: .synthetic,
        placements: try placements ?? [makePlacement(owner: node.rank)]
    )
}

private func makeClusterManifests(
    ranges: [ByteRange?],
    tensorPrefix: String = "covered"
) throws -> [NodePackageManifest] {
    let placements = try ranges.enumerated().map { index, range in
        if let range {
            return [try makePlacement(
                tensor: tensorPrefix,
                logicalRange: range,
                owner: rank(UInt8(index))
            )]
        }
        return []
    }
    return try makeClusterManifests(placements: placements)
}

private func makeClusterManifests(placements: [[TensorPlacement]]) throws -> [NodePackageManifest] {
    let identity = try makeIdentity()
    return try placements.enumerated().map { index, placements in
        try NodePackageManifest.synthetic(
            node: node(index + 1),
            clusterIdentity: identity,
            placements: placements
        )
    }
}

private func canonicalEncode<T: Encodable>(_ value: T) throws -> Data {
    try CanonicalJSON.encode(value)
}
