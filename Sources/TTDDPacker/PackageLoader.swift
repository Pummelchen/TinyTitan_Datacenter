import Foundation
import TTDDCore
import TTDDPackage

public struct PackageReceipt: Codable, Equatable, Sendable {
    public let sourceDigest: Digest
    public let fileDigests: [PackagePath: Digest]

    public init(sourceDigest: Digest, fileDigests: [PackagePath: Digest]) {
        self.sourceDigest = sourceDigest
        self.fileDigests = fileDigests
    }
}

public struct VerifiedNodePackage: Sendable {
    public let root: URL
    public let manifest: NodePackageManifest
    public let receipt: PackageReceipt
    public let resolvedPayloads: [PackagePath: URL]
}

/// Strict production package loader (Plan V3 M3-2).
///
/// Rejects `.synthetic` and `.unverified` manifests, validates symlink-safe containment under `root`,
/// and verifies SHA-256 digests of every referenced payload file against `receipt.json`.
public enum PackageLoader {
    public static func loadVerifiedNodePackage(
        root: URL,
        clusterManifests: [NodePackageManifest]? = nil
    ) throws -> VerifiedNodePackage {
        let manifestRel = try PackagePath(rawValue: "manifest.json")
        let receiptRel = try PackagePath(rawValue: "receipt.json")
        let manifestURL = try PathContainment.resolveContainedFile(relativePath: manifestRel, under: root)
        let receiptURL = try PathContainment.resolveContainedFile(relativePath: receiptRel, under: root)

        let decoder = JSONDecoder()
        let manifest = try decoder.decode(NodePackageManifest.self, from: Data(contentsOf: manifestURL))
        guard manifest.verificationState == .verified else {
            throw TTDDPackerError.unverifiedPackageState(manifest.verificationState)
        }
        try manifest.validate()
        if let clusterManifests {
            try NodePackageManifest.validateCluster(clusterManifests)
        }

        let receipt = try decoder.decode(PackageReceipt.self, from: Data(contentsOf: receiptURL))
        let uniquePaths = Set(manifest.placements.map(\.payloadPath))
        var resolved: [PackagePath: URL] = [:]
        for relPath in uniquePaths {
            let fileURL = try PathContainment.resolveContainedFile(relativePath: relPath, under: root)
            guard let expectedDigest = receipt.fileDigests[relPath] else {
                throw TTDDPackerError.missingReceiptEntry(relPath.rawValue)
            }
            let actualDigest = Digest.sha256(try Data(contentsOf: fileURL))
            guard actualDigest == expectedDigest else {
                throw TTDDPackerError.payloadDigestMismatch(
                    path: relPath.rawValue,
                    expected: expectedDigest.hex,
                    actual: actualDigest.hex
                )
            }
            resolved[relPath] = fileURL
        }

        return VerifiedNodePackage(
            root: root,
            manifest: manifest,
            receipt: receipt,
            resolvedPayloads: resolved
        )
    }
}
