import Foundation
import XCTest
import Core
import Package
@testable import Packer

final class PackerTests: XCTestCase {
    func testSlicedExpertRecordBitExactRoundTripAcrossAllFourRanks() throws {
        let K = 2560
        let intermediate = Int(SlicedExpertLayout.intermediateWidth) // 640
        let kGroups = K / 64 // 40
        let cGroups = intermediate / 64 // 10

        func synthTiles(rows: Int, groups: Int, seed: UInt8) -> Data {
            var data = Data(count: rows * groups * TilePacker.q4TileBytes)
            data.withUnsafeMutableBytes { raw in
                let ptr = raw.bindMemory(to: UInt8.self)
                for i in 0..<ptr.count {
                    ptr[i] = UInt8((i &* 31 &+ Int(seed)) & 0xFF)
                }
            }
            return data
        }

        let gate = synthTiles(rows: intermediate, groups: kGroups, seed: 1)
        let up = synthTiles(rows: intermediate, groups: kGroups, seed: 7)
        let down = synthTiles(rows: K, groups: cGroups, seed: 13)

        let records = try (UInt8(0)..<UInt8(4)).map { r in
            try TilePacker.packSlicedExpertRecord(
                layer: 5,
                expert: 42,
                rank: XCTUnwrap(Rank(rawValue: r)),
                gateTiles: gate,
                upTiles: up,
                downTiles: down,
                hiddenDim: K
            )
        }
        // Verify exact 16 KiB-aligned Plan V3 sizes: 557,056 B (128 ch) and 835,584 B (192 ch)
        XCTAssertEqual(Set(records.map(\.count)), Set([557_056, 835_584]))

        // Reconstruct bit-for-bit from the 4 node records
        let rebuilt = try TilePacker.reconstructWholeExpert(layer: 5, expert: 42, rankRecords: records, hiddenDim: K)
        XCTAssertEqual(rebuilt.gateTiles, gate)
        XCTAssertEqual(rebuilt.upTiles, up)
        XCTAssertEqual(rebuilt.downTiles, down)
    }

    func testPackageLoaderEnforcesVerifiedStateReceiptsAndContainment() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-loader-\(UUID().uuidString)", isDirectory: true)
        let payloadsDir = root.appendingPathComponent("payloads", isDirectory: true)
        try FileManager.default.createDirectory(at: payloadsDir, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }

        let payloadData = Data(repeating: 0xAB, count: 16 * 1024)
        let payloadURL = payloadsDir.appendingPathComponent("dense.bin")
        try payloadData.write(to: payloadURL)

        let relPath = try PackagePath(rawValue: "payloads/dense.bin")
        var identity = try ClusterIdentity(
            protocolVersion: 2,
            packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: "qwen38-test",
            topologyIdentity: "tb4-ring",
            nodePackageDigests: Dictionary(
                uniqueKeysWithValues: (1...4).map {
                    (try NodeID(name: "node\($0)"), Digest.sha256(Data("n\($0)".utf8)))
                })
        )
        let placement = try TensorPlacement(
            tensor: TensorID(rawValue: "dense"),
            shape: TensorShape(dimensions: [64]),
            logicalRange: nil,
            payloadPath: relPath,
            payloadRange: ByteRange(offset: 0, length: 16 * 1024),
            authoritativeOwner: Rank.zero,
            physicalReplicas: [],
            consumers: [Rank.zero]
        )
        let receipt = PackageReceipt(
            sourceDigest: Digest.sha256(Data("ssdai-source".utf8)),
            fileDigests: [relPath: Digest.sha256(payloadData)]
        )
        try CanonicalJSON.encode(receipt).write(to: root.appendingPathComponent("receipt.json"))
        let provisional = try NodePackageManifest(
            node: NodeID(name: "node1"),
            rank: Rank.zero,
            clusterIdentity: identity,
            verificationState: .verified,
            placements: [placement]
        )
        var packageDigests = identity.nodePackageDigests
        packageDigests[provisional.node] = try V3PackageIdentity.digest(manifest: provisional, receipt: receipt)
        identity = try ClusterIdentity(
            protocolVersion: identity.protocolVersion,
            packageFormatVersion: identity.packageFormatVersion,
            modelIdentity: identity.modelIdentity,
            topologyIdentity: identity.topologyIdentity,
            nodePackageDigests: packageDigests
        )

        // 1. Verified manifest succeeds
        let verifiedManifest = try NodePackageManifest(
            node: NodeID(name: "node1"),
            rank: Rank.zero,
            clusterIdentity: identity,
            verificationState: .verified,
            placements: [placement]
        )
        try verifiedManifest.canonicalEncoding().write(to: root.appendingPathComponent("manifest.json"))
        let loaded = try PackageLoader.loadVerifiedNodePackage(root: root)
        XCTAssertEqual(loaded.manifest, verifiedManifest)

        // 2. Synthetic manifest must be rejected
        let syntheticManifest = try NodePackageManifest.synthetic(
            node: NodeID(name: "node1"),
            clusterIdentity: identity,
            placements: [placement]
        )
        try syntheticManifest.canonicalEncoding().write(to: root.appendingPathComponent("manifest.json"))
        XCTAssertThrowsError(try PackageLoader.loadVerifiedNodePackage(root: root))

        // 3. Corrupted payload byte must be rejected
        try verifiedManifest.canonicalEncoding().write(to: root.appendingPathComponent("manifest.json"))
        var corrupted = payloadData
        corrupted[100] ^= 0x01
        try corrupted.write(to: payloadURL)
        XCTAssertThrowsError(try PackageLoader.loadVerifiedNodePackage(root: root))

        // 4. Restore payload and verify external package identity / source digest pinning (NB-59)
        try payloadData.write(to: payloadURL)
        let expectedIdentityHex = try V3PackageIdentity.digest(
            manifest: verifiedManifest, receipt: receipt
        ).hex
        _ = try PackageLoader.loadVerifiedNodePackage(
            root: root,
            expectedPackageIdentityHex: expectedIdentityHex,
            expectedSourceDigestHex: receipt.sourceDigest.hex
        )
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedNodePackage(
                root: root,
                expectedPackageIdentityHex: String(repeating: "f", count: 64)
            ))
    }
}
