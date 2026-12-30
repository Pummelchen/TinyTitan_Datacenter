import CryptoKit
import Darwin
import Foundation
import Mistral5Nano
import Package
import TTDDv3

/// Packs homogeneous Variant-G (11-bit) / Variant-E (12-bit) HOBBIT expert slices
/// directly from the source `mistral5nano-fast` MXFP4 expert records.
public enum V3VariantWriter {
    public struct Manifest: Codable, Equatable, Sendable {
        public let schemaVersion: Int
        public let rank: Int
        public let nodeName: String
        public let variant: String
        public let sliceBytes: UInt32
        public let centroidCount: UInt32
        public let codebookLayerBytes: UInt32
        public let expertFile: String
        public let expertBytes: UInt64
        public let expertSHA256: String
        public let directoryFile: String
        public let directoryBytes: UInt64
        public let directorySHA256: String
        public let codebookFile: String
        public let codebookBytes: UInt64
        public let expertSlices: Int
        public let elapsedSeconds: Double
    }

    private final class Hasher {
        let fd: Int32
        private(set) var bytesWritten: UInt64 = 0
        private var sha = SHA256()
        init(_ url: URL) throws {
            let d = open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
            guard d >= 0 else { throw V2PackerError.ioFailure("cannot create \(url.path) (errno=\(errno))") }
            _ = fcntl(d, F_NOCACHE, 1)
            fd = d
        }
        deinit { close(fd) }
        func append(_ ptr: UnsafeRawPointer, count: Int) throws {
            guard count > 0 else { return }
            var done = 0
            while done < count {
                let w = write(fd, ptr.advanced(by: done), count - done)
                guard w > 0 else { throw V2PackerError.ioFailure("variant short write (errno=\(errno))") }
                done += w
            }
            sha.update(bufferPointer: UnsafeRawBufferPointer(start: ptr, count: count))
            bytesWritten += UInt64(count)
        }
        func finish() -> String { sha.finalize().map { String(format: "%02x", $0) }.joined() }
    }

    private static func preadExact(fd: Int32, into ptr: UnsafeMutableRawPointer, count: Int, offset: UInt64) throws {
        var done = 0
        while done < count {
            let r = pread(fd, ptr.advanced(by: done), count - done, off_t(offset + UInt64(done)))
            guard r > 0 else { throw V2PackerError.ioFailure("variant short pread at \(offset + UInt64(done)) errno=\(errno)") }
            done += r
        }
    }

    @discardableResult
    public static func writeVariant(
        sourceModelRoot: URL,
        inputV2RootOrNode: URL,
        outputRoot: URL,
        rank: Int,
        variant: HobbitVariantLayout,
        verifyEverySlice: Bool = false
    ) throws -> Manifest {
        guard (0..<4).contains(rank) else { throw V2PackerError.invalidArguments("rank must be 0..3") }
        guard variant.name != "D" else { throw V2PackerError.invalidArguments("use V3DedupWriter for Variant D") }
        let t0 = V2Trace.continuousTimeMicroseconds()
        let reader = try Mistral5NanoPackageReader(
            rootDirectory: sourceModelRoot,
            rank: rank,
            expectedManifestDigest: nil,
            verifyFileDigests: false
        )
        let geometry = try Mistral5NanoModelGeometry(reader: reader)
        let nodeName = "node\(rank + 1)"
        let srcNodeDir = sourceModelRoot.appendingPathComponent(nodeName, isDirectory: true)
        let srcExpertsURL = srcNodeDir.appendingPathComponent("experts.bin")
        let srcFD = open(srcExpertsURL.path, O_RDONLY)
        guard srcFD >= 0 else { throw V2PackerError.ioFailure("cannot open \(srcExpertsURL.path)") }
        defer { close(srcFD) }
        _ = fcntl(srcFD, F_NOCACHE, 1)

        let inputNode: URL
        if inputV2RootOrNode.lastPathComponent == nodeName {
            inputNode = inputV2RootOrNode
        } else {
            inputNode = inputV2RootOrNode.appendingPathComponent(nodeName, isDirectory: true)
        }
        let v2CodebookURL = inputNode.appendingPathComponent("codebooks4d_v2.bin")
        let v2Codebooks = try Data(contentsOf: v2CodebookURL)
        guard v2Codebooks.count == 29 * V2Constants.codebook4DLayerBytes else {
            throw V2PackerError.validationFailure("invalid V2 codebook file size \(v2Codebooks.count)")
        }

        let outNode = outputRoot.appendingPathComponent(nodeName, isDirectory: true)
        try FileManager.default.createDirectory(at: outNode, withIntermediateDirectories: true)
        let expertWriter = try Hasher(outNode.appendingPathComponent("experts_v3.bin"))
        let codebookWriter = try Hasher(outNode.appendingPathComponent("codebooks4d_v3.bin"))

        var directory: [V3DedupWriter.DirectoryEntry] = []
        directory.reserveCapacity(V2Constants.totalTargetExperts)
        var offset: UInt64 = 0
        let formatCode: UInt8 = variant == .g ? 2 : 3
        var decodedBuffer = [UInt8](repeating: 0, count: V2Constants.mxfp4SliceBytes)
        var checkedSlices = 0

        for (ord, blockIdx) in geometry.moeBlockIndices.enumerated() {
            guard let eb = geometry.routedExpertBlocksByBlock[blockIdx] else {
                throw V2PackerError.validationFailure("missing source expert block \(blockIdx)")
            }
            let (codebookFP16, slices) = try Hobbit2D32Packer.trainAndEncodeBlockExperts(
                expertsFD: srcFD,
                blockFileOffset: eb.offset,
                expertCount: V2Constants.routedExpertsPerBlock,
                histogramStride: 1,
                iterations: 12,
                variant: variant
            )
            guard codebookFP16.count == variant.centroidCount * 4 else {
                throw V2PackerError.validationFailure("variant codebook count mismatch")
            }
            try codebookFP16.withUnsafeBytes { raw in
                try codebookWriter.append(raw.baseAddress!, count: variant.codebookLayerBytes)
            }
            for e in 0..<V2Constants.routedExpertsPerBlock {
                let slice = slices[e]
                guard slice.count == variant.sliceBytes else {
                    throw V2PackerError.validationFailure("variant slice size mismatch")
                }
                if verifyEverySlice && (e % 32 == 0) {
                    try slice.withUnsafeBufferPointer { sBuf in
                        try codebookFP16.withUnsafeBufferPointer { cBuf in
                            let d = try Hobbit2D32Codec.decodeReference(slice: sBuf, codebookFP16: cBuf, verifyCRC: true, variant: variant)
                            try preadExact(fd: srcFD, into: &decodedBuffer, count: V2Constants.mxfp4SliceBytes, offset: eb.offset + UInt64(e * V2Constants.mxfp4SliceBytes))
                            let trueW = try Mistral5NanoMXFP4.decodeRecord(Data(decodedBuffer))
                            var dot = 0.0, na = 0.0, nb = 0.0
                            for i in 0..<trueW.w1.count {
                                let a = Double(trueW.w1[i]), b = Double(d.w1[i])
                                dot += a * b; na += a * a; nb += b * b
                            }
                            for i in 0..<trueW.w2.count {
                                let a = Double(trueW.w2[i]), b = Double(d.w2[i])
                                dot += a * b; na += a * a; nb += b * b
                            }
                            let cos = dot / (na.squareRoot() * nb.squareRoot())
                            guard cos >= 0.96 else {
                                throw V2PackerError.validationFailure("variant \(variant.name) weight cosine \(cos) < 0.96 block \(blockIdx) expert \(e)")
                            }
                            checkedSlices += 1
                        }
                    }
                }
                try slice.withUnsafeBytes { raw in
                    try expertWriter.append(raw.baseAddress!, count: variant.sliceBytes)
                }
                directory.append(
                    V3DedupWriter.DirectoryEntry(
                        key: UInt32(ord * V2Constants.routedExpertsPerBlock + e),
                        moeOrdinal: UInt16(ord),
                        expertID: UInt16(e),
                        format: formatCode,
                        offset: offset,
                        byteCount: UInt32(variant.sliceBytes)
                    )
                )
                offset += UInt64(variant.sliceBytes)
            }
        }
        // Append the unchanged Variant-D MTP codebook (29th layer) for MTP Block-40 reuse.
        let mtpCodebookStart = 28 * V2Constants.codebook4DLayerBytes
        try v2Codebooks.withUnsafeBytes { raw in
            let base = raw.baseAddress!.advanced(by: mtpCodebookStart)
            try codebookWriter.append(base, count: V2Constants.codebook4DLayerBytes)
        }
        let expertSHA = expertWriter.finish()
        let codebookSHA = codebookWriter.finish()
        let expectedBytes = UInt64(V2Constants.totalTargetExperts) * UInt64(variant.sliceBytes)
        let expectedCodebookBytes = UInt64(28 * variant.codebookLayerBytes + V2Constants.codebook4DLayerBytes)
        guard expertWriter.bytesWritten == expectedBytes,
              codebookWriter.bytesWritten == expectedCodebookBytes,
              directory.count == V2Constants.totalTargetExperts
        else {
            throw V2PackerError.validationFailure(
                "variant artifact accounting mismatch: experts=\(expertWriter.bytesWritten)/\(expectedBytes) codebooks=\(codebookWriter.bytesWritten)/\(expectedCodebookBytes)"
            )
        }

        var dirBytes = Data(capacity: directory.count * 24)
        for e in directory {
            var key = e.key.littleEndian
            var ord = e.moeOrdinal.littleEndian
            var eid = e.expertID.littleEndian
            let fmt = e.format
            var reserved: UInt8 = 0
            var off = e.offset.littleEndian
            var bytes = e.byteCount.littleEndian
            withUnsafeBytes(of: &key) { dirBytes.append(contentsOf: $0) }
            withUnsafeBytes(of: &ord) { dirBytes.append(contentsOf: $0) }
            withUnsafeBytes(of: &eid) { dirBytes.append(contentsOf: $0) }
            dirBytes.append(fmt)
            dirBytes.append(reserved)
            withUnsafeBytes(of: &reserved) { dirBytes.append(contentsOf: $0) }
            withUnsafeBytes(of: &reserved) { dirBytes.append(contentsOf: $0) }
            withUnsafeBytes(of: &off) { dirBytes.append(contentsOf: $0) }
            withUnsafeBytes(of: &bytes) { dirBytes.append(contentsOf: $0) }
        }
        let dirURL = outNode.appendingPathComponent("expert_directory_v3.bin")
        try dirBytes.write(to: dirURL, options: .atomic)
        let dirSHA = SHA256.hash(data: dirBytes).map { String(format: "%02x", $0) }.joined()

        let elapsed = V2Trace.elapsedMicroseconds(since: t0) / 1_000_000.0
        let manifest = Manifest(
            schemaVersion: 1,
            rank: rank,
            nodeName: nodeName,
            variant: variant.name,
            sliceBytes: UInt32(variant.sliceBytes),
            centroidCount: UInt32(variant.centroidCount),
            codebookLayerBytes: UInt32(variant.codebookLayerBytes),
            expertFile: "experts_v3.bin",
            expertBytes: expertWriter.bytesWritten,
            expertSHA256: expertSHA,
            directoryFile: "expert_directory_v3.bin",
            directoryBytes: UInt64(dirBytes.count),
            directorySHA256: dirSHA,
            codebookFile: "codebooks4d_v3.bin",
            codebookBytes: codebookWriter.bytesWritten,
            expertSlices: directory.count,
            elapsedSeconds: elapsed
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(manifest).write(to: outNode.appendingPathComponent("manifest_v3.json"), options: .atomic)
        let trace: [String: Any] = [
            "task": "V3-T0.1-variant",
            "rank": rank,
            "variant": variant.name,
            "slice_bytes": variant.sliceBytes,
            "expert_bytes": expertWriter.bytesWritten,
            "codebook_bytes": codebookWriter.bytesWritten,
            "codebook_sha256": codebookSHA,
            "elapsed_s": elapsed,
            "verified_slices": checkedSlices,
            "pack_time_gate": elapsed <= 150.0 ? "PASS" : "FAIL"
        ]
        V2Trace.emit(trace)
        return manifest
    }
}
