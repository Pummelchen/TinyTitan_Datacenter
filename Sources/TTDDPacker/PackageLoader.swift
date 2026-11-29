import Foundation
import TTDDCore
import TTDDPackage

public struct PackageReceipt: Codable, Equatable, Sendable {
    private struct FileDigest: Codable {
        let path: PackagePath
        let digest: Digest
    }

    public let sourceDigest: Digest
    public let fileDigests: [PackagePath: Digest]

    public init(sourceDigest: Digest, fileDigests: [PackagePath: Digest]) {
        self.sourceDigest = sourceDigest
        self.fileDigests = fileDigests
    }

    private enum CodingKeys: String, CodingKey {
        case sourceDigest
        case fileDigests
    }

    public init(from decoder: Decoder) throws {
        let container = try decoder.container(keyedBy: CodingKeys.self)
        sourceDigest = try container.decode(Digest.self, forKey: .sourceDigest)
        let entries = try container.decode([FileDigest].self, forKey: .fileDigests)
        var digests: [PackagePath: Digest] = [:]
        for entry in entries {
            guard digests.updateValue(entry.digest, forKey: entry.path) == nil else {
                throw TTDDPackerError.duplicateReceiptEntry(entry.path.rawValue)
            }
        }
        fileDigests = digests
    }

    public func encode(to encoder: Encoder) throws {
        var container = encoder.container(keyedBy: CodingKeys.self)
        try container.encode(sourceDigest, forKey: .sourceDigest)
        let entries = fileDigests.sorted { $0.key.rawValue < $1.key.rawValue }
            .map { FileDigest(path: $0.key, digest: $0.value) }
        try container.encode(entries, forKey: .fileDigests)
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
/// and verifies SHA-256 digests of every payload and receipt-listed metadata file against `receipt.json`.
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
        let actualIdentity = try V3PackageIdentity.digest(manifest: manifest, receipt: receipt)
        guard let expectedIdentity = manifest.clusterIdentity.nodePackageDigests[manifest.node],
              expectedIdentity == actualIdentity else {
            throw TTDDPackerError.packageIdentityMismatch(
                node: manifest.node.name,
                expected: manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex ?? "missing",
                actual: actualIdentity.hex
            )
        }
        let uniquePaths = Set(manifest.placements.map(\.payloadPath))
        for path in uniquePaths where receipt.fileDigests[path] == nil {
            throw TTDDPackerError.missingReceiptEntry(path.rawValue)
        }
        var resolved: [PackagePath: URL] = [:]
        for (relPath, expectedDigest) in receipt.fileDigests {
            let fileURL = try PathContainment.resolveContainedFile(relativePath: relPath, under: root)
            let actualDigest = try StreamingFileSHA256.digest(ofFile: fileURL)
            guard actualDigest == expectedDigest else {
                throw TTDDPackerError.payloadDigestMismatch(
                    path: relPath.rawValue,
                    expected: expectedDigest.hex,
                    actual: actualDigest.hex
                )
            }
            if uniquePaths.contains(relPath) { resolved[relPath] = fileURL }
        }

        return VerifiedNodePackage(
            root: root,
            manifest: manifest,
            receipt: receipt,
            resolvedPayloads: resolved
        )
    }
}
