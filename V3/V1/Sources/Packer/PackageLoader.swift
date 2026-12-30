import Darwin
import Foundation
import Core
import Package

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
                throw PackerError.duplicateReceiptEntry(entry.path.rawValue)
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
    public static let maximumManifestBytes: UInt64 = 128 * 1024 * 1024
    public static let maximumReceiptBytes: UInt64 = 16 * 1024 * 1024

    public static func loadVerifiedNodePackage(
        root: URL,
        clusterManifests: [NodePackageManifest]? = nil,
        expectedPackageIdentityHex: String? = ProcessInfo.processInfo.environment["TTDD_EXPECTED_PACKAGE_IDENTITY_SHA256"],
        expectedSourceDigestHex: String? = ProcessInfo.processInfo.environment["TTDD_EXPECTED_SOURCE_DIGEST_SHA256"]
    ) throws -> VerifiedNodePackage {
        let manifestRel = try PackagePath(rawValue: "manifest.json")
        let receiptRel = try PackagePath(rawValue: "receipt.json")
        let manifestResult = try readContainedData(
            manifestRel, under: root, maximumBytes: maximumManifestBytes)
        let receiptResult = try readContainedData(
            receiptRel, under: root, maximumBytes: maximumReceiptBytes)

        let decoder = JSONDecoder()
        let manifest = try decoder.decode(NodePackageManifest.self, from: manifestResult.data)
        guard manifest.verificationState == .verified else {
            throw PackerError.unverifiedPackageState(manifest.verificationState)
        }
        try manifest.validate()
        if let clusterManifests {
            try NodePackageManifest.validateCluster(clusterManifests)
            guard let supplied = clusterManifests.first(where: {
                $0.rank == manifest.rank && $0.node == manifest.node
            }), supplied == manifest else {
                throw PackageError.clusterIdentityMismatch
            }
        }

        let receipt = try decoder.decode(PackageReceipt.self, from: receiptResult.data)
        if let pinnedSource = expectedSourceDigestHex?.trimmingCharacters(in: .whitespacesAndNewlines),
            !pinnedSource.isEmpty
        {
            guard receipt.sourceDigest.hex == pinnedSource.lowercased() else {
                throw PackerError.packageIdentityMismatch(
                    node: manifest.node.name,
                    expected: pinnedSource.lowercased(),
                    actual: receipt.sourceDigest.hex
                )
            }
        }
        let actualIdentity = try V3PackageIdentity.digest(manifest: manifest, receipt: receipt)
        guard let expectedIdentity = manifest.clusterIdentity.nodePackageDigests[manifest.node],
            expectedIdentity == actualIdentity
        else {
            throw PackerError.packageIdentityMismatch(
                node: manifest.node.name,
                expected: manifest.clusterIdentity.nodePackageDigests[manifest.node]?.hex ?? "missing",
                actual: actualIdentity.hex
            )
        }
        if let pinnedIdentity = expectedPackageIdentityHex?.trimmingCharacters(in: .whitespacesAndNewlines),
            !pinnedIdentity.isEmpty
        {
            guard actualIdentity.hex == pinnedIdentity.lowercased() else {
                throw PackerError.packageIdentityMismatch(
                    node: manifest.node.name,
                    expected: pinnedIdentity.lowercased(),
                    actual: actualIdentity.hex
                )
            }
        }
        let uniquePaths = Set(manifest.placements.map(\.payloadPath))
        for path in uniquePaths where receipt.fileDigests[path] == nil {
            throw PackerError.missingReceiptEntry(path.rawValue)
        }
        var resolved: [PackagePath: URL] = [:]
        var fileSizes: [PackagePath: UInt64] = [:]
        for (relPath, expectedDigest) in receipt.fileDigests {
            let result = try PathContainment.withContainedFile(relativePath: relPath, under: root) { fd, url, size in
                (try StreamingFileSHA256.digest(fileDescriptor: fd), size, url)
            }
            let actualDigest = result.0
            guard actualDigest == expectedDigest else {
                throw PackerError.payloadDigestMismatch(
                    path: relPath.rawValue,
                    expected: expectedDigest.hex,
                    actual: actualDigest.hex
                )
            }
            fileSizes[relPath] = result.1
            if uniquePaths.contains(relPath) { resolved[relPath] = result.2 }
        }
        try manifest.validatePayloadRanges(fileSizes: fileSizes)

        return VerifiedNodePackage(
            root: root,
            manifest: manifest,
            receipt: receipt,
            resolvedPayloads: resolved
        )
    }

    private static func readContainedData(
        _ relativePath: PackagePath,
        under root: URL,
        maximumBytes: UInt64
    ) throws -> (data: Data, size: UInt64) {
        try PathContainment.withContainedFile(relativePath: relativePath, under: root) { fd, _, size in
            guard size <= maximumBytes, size <= UInt64(Int.max) else {
                throw V3PackerError.ioFailed("Package metadata exceeds size cap (\(size) > \(maximumBytes)): \(relativePath.rawValue)")
            }
            var data = Data(count: Int(size))
            try data.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var moved = 0
                while moved < raw.count {
                    let count = pread(fd, base.advanced(by: moved), raw.count - moved, off_t(moved))
                    if count < 0, errno == EINTR { continue }
                    guard count > 0 else {
                        throw V3PackerError.ioFailed("Short read for \(relativePath.rawValue)")
                    }
                    moved += count
                }
            }
            return (data: data, size: size)
        }
    }
}
