import Foundation
import CryptoKit
import TTDDCore
import TTDDPackage

public enum V3PackerError: Error, Sendable {
    case invalidRankCount(Int)
    case missingExpertTensors(layer: Int, expert: Int)
    case ioFailed(String)
}

/// Configuration for packing a verified SSDAI source into 4 Plan V3 node packages (M3-2).
public struct V3PackerConfig: Sendable {
    public let sourceDirectory: URL
    public let outputRootDirectory: URL
    public let sourceDigest: TTDDCore.Digest
    public let clusterIdentity: ClusterIdentity
    public let layerCount: Int
    public let expertsPerLayer: Int
    public let hiddenDim: Int
    public let intermediateDim: Int

    public init(
        sourceDirectory: URL,
        outputRootDirectory: URL,
        sourceDigest: TTDDCore.Digest,
        clusterIdentity: ClusterIdentity,
        layerCount: Int = 48,
        expertsPerLayer: Int = 512,
        hiddenDim: Int = 2560,
        intermediateDim: Int = 640
    ) {
        self.sourceDirectory = sourceDirectory
        self.outputRootDirectory = outputRootDirectory
        self.sourceDigest = sourceDigest
        self.clusterIdentity = clusterIdentity
        self.layerCount = layerCount
        self.expertsPerLayer = expertsPerLayer
        self.hiddenDim = hiddenDim
        self.intermediateDim = intermediateDim
    }
}

/// UTC-timestamped SHA-256 audit record for downloaded/source inputs and converted outputs.
public struct SHA256AuditEntry: Codable, Equatable, Sendable {
    public let utcTimestamp: String
    public let stage: String // "input_source" or "converted_output"
    public let relativePath: String
    public let byteSize: UInt64
    public let sha256: String

    public init(utcTimestamp: String, stage: String, relativePath: String, byteSize: UInt64, sha256: String) {
        self.utcTimestamp = utcTimestamp
        self.stage = stage
        self.relativePath = relativePath
        self.byteSize = byteSize
        self.sha256 = sha256
    }
}

/// Packs verified SSDAI tensors into 4× rank-owned Plan V3 node packages with SHA-256 verification.
public enum V3Packer {
    public static func currentUTCTimestamp() -> String {
        ISO8601DateFormatter().string(from: Date())
    }

    public static func appendAuditEntry(_ entry: SHA256AuditEntry, to logURL: URL) throws {
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var line = try encoder.encode(entry)
        line.append(0x0A)
        if FileManager.default.fileExists(atPath: logURL.path) {
            let handle = try FileHandle(forWritingTo: logURL)
            defer { try? handle.close() }
            try handle.seekToEnd()
            try handle.write(contentsOf: line)
        } else {
            try line.write(to: logURL, options: .atomic)
        }
    }

    public static func sha256Digest(ofFile url: URL) throws -> TTDDCore.Digest {
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw V3PackerError.ioFailed("Cannot open \(url.path) for hashing")
        }
        defer { close(fd) }
        var hasher = SHA256()
        var buf = [UInt8](repeating: 0, count: 4 * 1024 * 1024)
        while true {
            let n = read(fd, &buf, buf.count)
            if n < 0 { throw V3PackerError.ioFailed("Read error while hashing \(url.path)") }
            if n == 0 { break }
            buf.withUnsafeBytes { raw in
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: n))
            }
        }
        let hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        return try TTDDCore.Digest(hex: hex)
    }

    /// Writes a single node's verified `manifest.json` and `receipt.json`, then self-verifies via `PackageLoader`.
    public static func writeVerifiedNodePackageMetadata(
        nodeDirectory: URL,
        node: NodeID,
        rank: Rank,
        config: V3PackerConfig,
        placements: [TensorPlacement]
    ) throws -> VerifiedNodePackage {
        var fileDigests: [PackagePath: TTDDCore.Digest] = [:]
        for relPath in Set(placements.map(\.payloadPath)) {
            let url = try PathContainment.resolveContainedFile(relativePath: relPath, under: nodeDirectory)
            fileDigests[relPath] = try sha256Digest(ofFile: url)
        }

        let manifest = try NodePackageManifest(
            formatVersion: NodePackageManifest.currentFormatVersion,
            node: node,
            rank: rank,
            clusterIdentity: config.clusterIdentity,
            verificationState: .verified,
            placements: placements
        )
        let receipt = PackageReceipt(sourceDigest: config.sourceDigest, fileDigests: fileDigests)

        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        try encoder.encode(manifest).write(
            to: nodeDirectory.appendingPathComponent("manifest.json"),
            options: .atomic
        )
        try encoder.encode(receipt).write(
            to: nodeDirectory.appendingPathComponent("receipt.json"),
            options: .atomic
        )

        return try PackageLoader.loadVerifiedNodePackage(root: nodeDirectory)
    }
}
