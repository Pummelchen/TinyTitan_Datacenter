import Foundation
import XCTest
import Core
@testable import Package

final class PackageTests: XCTestCase {
    func testTensorIDAndShapeHaveValidatedStableCodableForms() throws {
        let tensor = try TensorID(rawValue: "model.layers.0.experts.0")
        XCTAssertEqual(try canonicalEncode(tensor), Data("\"model.layers.0.experts.0\"".utf8))
        XCTAssertThrowsError(try TensorID(rawValue: ""))

        let shape = try TensorShape(dimensions: [2, 3, 4])
        XCTAssertEqual(shape.dimensions, [2, 3, 4])
        XCTAssertEqual(try JSONDecoder().decode(TensorShape.self, from: canonicalEncode(shape)), shape)
        XCTAssertThrowsError(try TensorShape(dimensions: [2, 0, 4]))
        XCTAssertThrowsError(
            try JSONDecoder().decode(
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
        XCTAssertThrowsError(
            try JSONDecoder().decode(
                ByteRange.self,
                from: Data("{\"length\":1,\"offset\":\(UInt64.max)}".utf8)
            ))
    }

    func testPayloadRangesRequireNonZero16KiBAlignmentButLogicalRangesDoNot() throws {
        XCTAssertNoThrow(
            try makeManifest(placements: [
                makePlacement(
                    logicalRange: ByteRange(offset: 1, length: 127),
                    payloadOffset: 16 * 1024,
                    payloadLength: 32 * 1024
                )
            ]))
        for (offset, length) in [(UInt64(1), UInt64(16 * 1024)), (UInt64(0), UInt64(1)), (UInt64(0), UInt64(0))] {
            XCTAssertThrowsError(
                try makeManifest(placements: [
                    makePlacement(
                        payloadOffset: offset,
                        payloadLength: length
                    )
                ]))
        }
    }

    func testManifestPathsMustBeCleanContainedRelativePaths() throws {
        for path in ["payload.bin", "tensors/layer-0/expert-1.bin"] {
            XCTAssertEqual(try PackagePath(rawValue: path).rawValue, path)
        }
        for path in [
            "", "/tmp/payload.bin", "../payload.bin", "a/../payload.bin", "a/../../payload.bin",
            "a/./b", "a//b", "dir/", ".", "a\\b", "payload\0.bin"
        ] {
            XCTAssertThrowsError(try PackagePath(rawValue: path), "accepted invalid path: \(path)")
        }
        XCTAssertThrowsError(try JSONDecoder().decode(PackagePath.self, from: Data("\"../escape\"".utf8)))
    }

    func testPlacementSeparatesAuthoritativeOwnerReplicasAndConsumers() throws {
        let placement = try makePlacement(
            owner: Rank.zero,
            replicas: [Rank.one, Rank.two],
            consumers: [Rank.one, Rank.three]
        )
        XCTAssertEqual(placement.authoritativeOwner, Rank.zero)
        XCTAssertEqual(placement.physicalReplicas, [Rank.one, Rank.two])
        XCTAssertEqual(placement.consumers, [Rank.one, Rank.three])
        XCTAssertEqual(Set(placement.physicalRanks), Set([Rank.zero, Rank.one, Rank.two]))

        let manifest = try makeManifest(nodeIndex: 2, placements: [placement])
        XCTAssertNoThrow(try manifest.validate())
        XCTAssertThrowsError(try makeManifest(nodeIndex: 4, placements: [placement]))
        XCTAssertThrowsError(try makePlacement(replicas: [Rank.one, Rank.one]))
        XCTAssertThrowsError(try makePlacement(owner: Rank.one, replicas: [Rank.one]))
        XCTAssertThrowsError(try makePlacement(consumers: [Rank.one, Rank.one]))
    }

    func testManifestRejectsNodeRankFormatVersionAndOverlappingPayloads() throws {
        XCTAssertThrowsError(try makeManifest(nodeIndex: 1, rank: Rank.one))
        XCTAssertThrowsError(try makeManifest(formatVersion: 1))

        let first = try makePlacement(
            tensor: "tensor-a",
            payloadPath: "shared.bin",
            payloadOffset: 0,
            payloadLength: 32 * 1024
        )
        let overlapping = try makePlacement(
            tensor: "tensor-b",
            payloadPath: "shared.bin",
            payloadOffset: 16 * 1024,
            payloadLength: 16 * 1024
        )
        let adjacent = try makePlacement(
            tensor: "tensor-b",
            payloadPath: "shared.bin",
            payloadOffset: 32 * 1024,
            payloadLength: 16 * 1024
        )
        XCTAssertThrowsError(try makeManifest(placements: [first, overlapping]))
        XCTAssertNoThrow(try makeManifest(placements: [first, adjacent]))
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
            ByteRange(offset: 768, length: 256)
        ])
        XCTAssertNoThrow(try NodePackageManifest.validateCluster(manifests))
    }

    func testGlobalCoverageRejectsDuplicateAuthoritativeCoverage() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 512, length: 256),
            ByteRange(offset: 768, length: 256)
        ])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))

        let wholeTensorPlacements = try (0..<4).map { index in
            [try makePlacement(tensor: "whole", owner: rank(UInt8(index)))]
        }
        let wholeTensorDuplicates = try makeClusterManifests(placements: wholeTensorPlacements)
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(wholeTensorDuplicates))
    }

    func testGlobalCoverageRejectsMissingFinalExtent() throws {
        let manifests = try makeClusterManifests(ranges: [
            ByteRange(offset: 0, length: 256),
            ByteRange(offset: 256, length: 256),
            nil,
            nil
        ])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests)) { error in
            XCTAssertEqual(error as? PackageError, .logicalCoverageExtentMismatch(tensor: "covered", expected: 1_024, actual: 512))
        }
    }

    func testGlobalCoverageRejectsGaps() throws {
        let manifests = try makeClusterManifests(
            ranges: [
                ByteRange(offset: 0, length: 512),
                ByteRange(offset: 768, length: 256),
                nil,
                nil
            ], tensorPrefix: "gapped")
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))
    }

    func testGlobalCoverageRejectsOverlaps() throws {
        let manifests = try makeClusterManifests(
            ranges: [
                ByteRange(offset: 0, length: 768),
                ByteRange(offset: 512, length: 512),
                nil,
                nil
            ], tensorPrefix: "overlapping")
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(manifests))
    }

    func testIntentionalReplicasAreValidatedAcrossClusterManifests() throws {
        let sharedRange = try ByteRange(offset: 0, length: 1024)
        let authoritative = try makePlacement(
            tensor: "replicated",
            logicalRange: sharedRange,
            owner: Rank.zero,
            replicas: [Rank.one]
        )
        let replica = try makePlacement(
            tensor: "replicated",
            logicalRange: sharedRange,
            owner: Rank.zero,
            replicas: [Rank.one]
        )
        let manifests = try makeClusterManifests(placements: [[authoritative], [replica], [], []])
        XCTAssertNoThrow(try NodePackageManifest.validateCluster(manifests))

        let undeclared = try makePlacement(
            tensor: "replicated", logicalRange: sharedRange,
            owner: Rank.zero, replicas: [Rank.two]
        )
        let extraReplica = try makeClusterManifests(placements: [[authoritative], [replica], [undeclared], []])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(extraReplica)) { error in
            XCTAssertEqual(error as? PackageError, .mismatchedPhysicalReplica(tensor: "replicated", rank: 2))
        }

        // Missing replica on declared rank 1 must fail.
        let missingReplica = try makeClusterManifests(placements: [[authoritative], [], [], []])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(missingReplica))

        // Mismatched metadata (different consumers) on replica rank 1 must fail.
        let mismatchedReplica = try makePlacement(
            tensor: "replicated",
            logicalRange: sharedRange,
            owner: Rank.zero,
            replicas: [Rank.one],
            consumers: [Rank.one]
        )
        let mismatchedCluster = try makeClusterManifests(placements: [[authoritative], [mismatchedReplica], [], []])
        XCTAssertThrowsError(try NodePackageManifest.validateCluster(mismatchedCluster))
    }

    func testSlicedExpertLayoutCoversExactGroup64BoundariesWithEqualPerNodeBytes() throws {
        let layout = SlicedExpertLayout()
        var totalBytesPerRank = [UInt64](repeating: 0, count: 4)

        for layer in UInt8(0)..<UInt8(48) {
            for expert in UInt16(0)..<UInt16(512) {
                let slices = try layout.routedSlices(layer: layer, expert: expert)
                XCTAssertEqual(slices.count, 4)
                XCTAssertEqual(slices.map(\.rank.rawValue), [0, 1, 2, 3])
                var expectedStart: UInt16 = 0
                for slice in slices {
                    XCTAssertEqual(slice.channelStart, expectedStart)
                    XCTAssertTrue(slice.channelCount == 128 || slice.channelCount == 192)
                    XCTAssertEqual(slice.channelCount % SlicedExpertLayout.quantGroupSize, 0)
                    XCTAssertTrue(slice.alignedRecordBytes.isMultiple(of: 16 * 1024))
                    expectedStart += slice.channelCount
                    totalBytesPerRank[Int(slice.rank.rawValue)] += slice.alignedRecordBytes
                }
                XCTAssertEqual(expectedStart, SlicedExpertLayout.intermediateWidth)
            }
            let shared = try layout.sharedSlices(layer: layer)
            XCTAssertEqual(shared.map(\.channelCount).reduce(0, +), SlicedExpertLayout.intermediateWidth)
        }
        // Every node stores the exact same total routed-expert bytes across the 48 layers.
        XCTAssertEqual(Set(totalBytesPerRank).count, 1)
        XCTAssertThrowsError(try layout.routedSlices(layer: 48, expert: 0))
        XCTAssertThrowsError(try layout.routedSlices(layer: 0, expert: 512))
        XCTAssertThrowsError(try layout.sharedSlices(layer: 48))
    }

    func testPLEAssignsFourOfSixteenHeadsPerRank() throws {
        for head in UInt8(0)..<UInt8(16) {
            XCTAssertEqual(try PLEAssignment.owner(ofHead: head), try rank(head / 4))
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
        XCTAssertEqual(kv0.authoritativeOwner, Rank.zero)
        XCTAssertEqual(kv0.physicalReplicas, [Rank.one])
        XCTAssertEqual(kv0.physicalRanks, [Rank.zero, Rank.one])
        XCTAssertEqual(kv0.consumers, [Rank.zero, Rank.one])

        let kv1 = try QSAPlacement.assignment(forKVHead: 1)
        XCTAssertEqual(kv1.queryHeadStart, 12)
        XCTAssertEqual(kv1.queryHeadEnd, 23)
        XCTAssertEqual(kv1.authoritativeOwner, Rank.two)
        XCTAssertEqual(kv1.physicalReplicas, [Rank.three])
        XCTAssertEqual(kv1.physicalRanks, [Rank.two, Rank.three])
        XCTAssertEqual(kv1.consumers, [Rank.two, Rank.three])

        for head in UInt8(0)..<UInt8(24) {
            let assignment = try QSAPlacement.assignment(forQueryHead: head)
            XCTAssertEqual(assignment.kvHead, head < 12 ? 0 : 1)
        }
        XCTAssertThrowsError(try QSAPlacement.assignment(forKVHead: 2))
        XCTAssertThrowsError(try QSAPlacement.assignment(forQueryHead: 24))
    }

    func testRoutePlanPreservesEveryOriginalTopKSlotAndRejectsDuplicates() throws {
        let experts: [UInt16] = [0, 127, 128, 255, 256, 383, 384, 511, 42, 400]
        let plan = try RoutePlan(layer: 47, expertIDs: experts)
        XCTAssertEqual(plan.slots.map(\.originalTopKSlot), Array(UInt16(0)..<UInt16(10)))
        XCTAssertEqual(plan.slots.map(\.expertID), experts)
        XCTAssertEqual(try JSONDecoder().decode(RoutePlan.self, from: canonicalEncode(plan)), plan)

        XCTAssertThrowsError(try RoutePlan(layer: 48, expertIDs: experts))
        XCTAssertThrowsError(try RoutePlan(layer: 0, expertIDs: []))
        XCTAssertThrowsError(try RoutePlan(layer: 0, expertIDs: [512]))
        XCTAssertThrowsError(try RoutePlan(layer: 0, expertIDs: [10, 20, 10]))
    }

    func testIsWideRoutedSliceMatchesExactOwnershipAcrossAll98304Triples() throws {
        let layout = SlicedExpertLayout()
        var wideCounts = [0, 0, 0, 0]
        var narrowCounts = [0, 0, 0, 0]
        for layer in UInt8(0)..<SlicedExpertLayout.layerCount {
            for expert in UInt16(0)..<SlicedExpertLayout.expertsPerLayer {
                let slices = try layout.routedSlices(layer: layer, expert: expert)
                for rawRank in UInt8(0)..<UInt8(4) {
                    let r = try rank(rawRank)
                    let isWide = SlicedExpertLayout.isWideRoutedSlice(layer: layer, expert: expert, rank: r)
                    XCTAssertEqual(isWide, slices[Int(rawRank)].channelCount == 192)
                    if isWide {
                        wideCounts[Int(rawRank)] += 1
                    } else {
                        narrowCounts[Int(rawRank)] += 1
                    }
                }
            }
        }
        XCTAssertEqual(wideCounts, [12_288, 12_288, 12_288, 12_288])
        XCTAssertEqual(narrowCounts, [12_288, 12_288, 12_288, 12_288])
    }

    func testDualPoolCacheConfigurationReclaimsExactPaddingWithinUniformByteBudget() {
        let narrowStride = Int(SlicedExpertLayout.aligned128ChannelBytes) // 557,056 B (544 KiB)
        let wideStride = Int(SlicedExpertLayout.aligned192ChannelBytes) // 835,584 B (816 KiB)

        let dp3800 = DualPoolCacheConfiguration.forUniformBudgetSlots(3_800)
        XCTAssertEqual(dp3800.narrowCapacity, 2_280)
        XCTAssertEqual(dp3800.wideCapacity, 2_280)
        XCTAssertEqual(dp3800.totalCapacity, 4_560)
        XCTAssertEqual(
            dp3800.narrowCapacity * narrowStride + dp3800.wideCapacity * wideStride,
            3_800 * wideStride
        )

        let dp3700 = DualPoolCacheConfiguration.forUniformBudgetSlots(3_700)
        XCTAssertEqual(dp3700.narrowCapacity, 2_220)
        XCTAssertEqual(dp3700.wideCapacity, 2_220)
        XCTAssertEqual(dp3700.totalCapacity, 4_440)

        let dp2880 = DualPoolCacheConfiguration.forUniformBudgetSlots(2_880)
        XCTAssertEqual(dp2880.narrowCapacity, 1_728)
        XCTAssertEqual(dp2880.wideCapacity, 1_728)
        XCTAssertEqual(dp2880.totalCapacity, 3_456)

        for budget in stride(from: 10, through: 4_000, by: 17) {
            let dp = DualPoolCacheConfiguration.forUniformBudgetSlots(budget)
            let dualBytes =
                Int64(dp.narrowCapacity) * Int64(narrowStride)
                + Int64(dp.wideCapacity) * Int64(wideStride)
            let uniformBytes = Int64(budget) * Int64(wideStride)
            XCTAssertLessThanOrEqual(dualBytes, uniformBytes)
            XCTAssertGreaterThan(dp.totalCapacity, budget)
        }
    }
}

private func rank(_ value: UInt8) throws -> Rank {
    try XCTUnwrap(Rank(rawValue: value))
}

private func node(_ index: Int) throws -> NodeID {
    try NodeID(name: "node\(index)")
}

private func digest(_ value: UInt8) throws -> Digest {
    try Digest(bytes: Data(repeating: value, count: 32))
}

private func makeIdentity() throws -> ClusterIdentity {
    try ClusterIdentity(
        protocolVersion: 1,
        packageFormatVersion: NodePackageManifest.currentFormatVersion,
        modelIdentity: "synthetic-model",
        topologyIdentity: "synthetic-ring",
        nodePackageDigests: Dictionary(
            uniqueKeysWithValues: (1...4).map {
                (try node($0), try digest(UInt8($0)))
            })
    )
}

private func makePlacement(
    tensor: String = "tensor",
    shape: [UInt64] = [1_024],
    logicalRange: ByteRange? = nil,
    owner: Rank = Rank.zero,
    replicas: [Rank] = [],
    consumers: [Rank] = [],
    payloadPath: String? = nil,
    payloadOffset: UInt64 = 0,
    payloadLength: UInt64 = 16 * 1024
) throws -> TensorPlacement {
    try TensorPlacement(
        tensor: TensorID(rawValue: tensor),
        shape: TensorShape(dimensions: shape),
        logicalRange: logicalRange,
        payloadPath: PackagePath(rawValue: payloadPath ?? "payloads/\(tensor).bin"),
        payloadRange: ByteRange(offset: payloadOffset, length: payloadLength),
        authoritativeOwner: owner,
        physicalReplicas: replicas,
        consumers: consumers
    )
}

private func makeManifest(
    nodeIndex: Int = 1,
    rank: Rank? = nil,
    formatVersion: UInt16 = NodePackageManifest.currentFormatVersion,
    placements: [TensorPlacement]? = nil
) throws -> NodePackageManifest {
    let node = try node(nodeIndex)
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
            return [
                try makePlacement(
                    tensor: tensorPrefix,
                    logicalRange: range,
                    owner: rank(UInt8(index))
                )
            ]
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
