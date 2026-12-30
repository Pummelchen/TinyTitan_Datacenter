import CryptoKit
import Darwin
import Foundation
import TTDDv3

/// V3 deduplicated expert artifact writer.
///
/// V2 stored `experts_tail_v2.bin` (all 14,336 HOBBIT slices) plus
/// `experts_hot_v2.bin` (1,472 MXFP4 slices and 1,216 duplicated HOBBIT
/// slices), i.e. `9.214 GiB/node`. V3 stores exactly one canonical record per
/// `(moeOrdinal, expertID, rank)` slice:
///   - MXFP4-hot mode: 1,472 MXFP4 + 12,864 HOBBIT = `8,395,948,032 B`
///   - all-HOBBIT mode: 14,336 HOBBIT = `7,985,954,816 B`
/// and emits a compact directory for O(1) runtime lookup.
public enum V3DedupWriter {
    public struct DirectoryEntry: Codable, Equatable, Sendable {
        public let key: UInt32
        public let moeOrdinal: UInt16
        public let expertID: UInt16
        public let format: UInt8 // 0 = HOBBIT-2D32 544 KiB, 1 = MXFP4 816 KiB
        public let offset: UInt64
        public let byteCount: UInt32
    }

    public struct Manifest: Codable, Equatable, Sendable {
        public let schemaVersion: Int
        public let rank: Int
        public let nodeName: String
        public let allHobbit: Bool
        public let expertFile: String
        public let expertBytes: UInt64
        public let expertSHA256: String
        public let directoryFile: String
        public let directoryBytes: UInt64
        public let directorySHA256: String
        public let mxfp4Slices: Int
        public let hobbitSlices: Int
        public let dedupSavedBytes: Int64
        public let elapsedSeconds: Double
    }

    private final class HashingWriter {
        let fd: Int32
        private(set) var bytesWritten: UInt64 = 0
        private var hasher = SHA256()

        init(url: URL) throws {
            let fd = open(url.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
            guard fd >= 0 else {
                throw V2PackerError.ioFailure("cannot open \(url.path) for writing (errno=\(errno))")
            }
            _ = fcntl(fd, F_NOCACHE, 1)
            self.fd = fd
        }

        deinit { close(fd) }

        func append(_ ptr: UnsafeRawPointer, count: Int) throws {
            guard count > 0 else { return }
            var remaining = count
            var cur = ptr
            while remaining > 0 {
                let w = write(fd, cur, remaining)
                guard w > 0 else {
                    throw V2PackerError.ioFailure("V3 short write (errno=\(errno))")
                }
                cur = cur.advanced(by: w)
                remaining -= w
            }
            hasher.update(bufferPointer: UnsafeRawBufferPointer(start: ptr, count: count))
            bytesWritten += UInt64(count)
        }

        func finish() -> String {
            hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }
    }

    private static func openFNO(path: String) throws -> Int32 {
        let fd = open(path, O_RDONLY)
        guard fd >= 0 else {
            throw V2PackerError.ioFailure("cannot open \(path) (errno=\(errno))")
        }
        guard fcntl(fd, F_NOCACHE, 1) != -1 else {
            let e = errno
            close(fd)
            throw V2PackerError.ioFailure("fcntl(F_NOCACHE) failed on \(path): \(e)")
        }
        return fd
    }

    private static func preadExact(
        fd: Int32,
        into ptr: UnsafeMutableRawPointer,
        count: Int,
        offset: UInt64
    ) throws {
        var done = 0
        while done < count {
            let r = pread(fd, ptr.advanced(by: done), count - done, off_t(offset) + off_t(done))
            guard r > 0 else {
                throw V2PackerError.ioFailure("short V3 pread at \(offset + UInt64(done)) errno=\(errno)")
            }
            done += r
        }
    }

    /// Repacks one V2 node directory into a V3 deduplicated expert file.
    /// `inputRootOrNode` may be `.../mistral5nano-v2` or `.../mistral5nano-v2/nodeN`.
    @discardableResult
    public static func repackV2(
        inputRootOrNode: URL,
        outputRoot: URL,
        rank: Int,
        allHobbit: Bool = false
    ) throws -> Manifest {
        guard (0..<4).contains(rank) else {
            throw V2PackerError.invalidArguments("rank must be 0..3")
        }
        let t0 = V2Trace.continuousTimeMicroseconds()
        let inputNode: URL
        if inputRootOrNode.lastPathComponent == "node\(rank + 1)" {
            inputNode = inputRootOrNode
        } else {
            inputNode = inputRootOrNode.appendingPathComponent("node\(rank + 1)", isDirectory: true)
        }
        let manifestURL = inputNode.appendingPathComponent("manifest_v2.json")
        let v2Manifest = try JSONDecoder().decode(V2NodeManifest.self, from: Data(contentsOf: manifestURL))
        guard v2Manifest.rank == rank, v2Manifest.nodeName == "node\(rank + 1)" else {
            throw V2PackerError.validationFailure("V2 manifest rank/nodeName mismatch for node\(rank + 1)")
        }
        let tailURL = inputNode.appendingPathComponent("experts_tail_v2.bin")
        let hotURL = inputNode.appendingPathComponent("experts_hot_v2.bin")

        var hotMXFP4ByKey: [Int: V2NodeManifest.HotExpertSlotEntry] = [:]
        hotMXFP4ByKey.reserveCapacity(V2Constants.pinnedMXFP4Slots)
        for e in v2Manifest.hotExpertSlots where e.isMXFP4 {
            let key = e.moeOrdinal * V2Constants.routedExpertsPerBlock + Int(e.expertID)
            hotMXFP4ByKey[key] = e
        }
        guard hotMXFP4ByKey.count == V2Constants.pinnedMXFP4Slots else {
            throw V2PackerError.validationFailure(
                "V2 manifest hot MXFP4 slots \(hotMXFP4ByKey.count) != \(V2Constants.pinnedMXFP4Slots)"
            )
        }

        let outNode = outputRoot.appendingPathComponent("node\(rank + 1)", isDirectory: true)
        try FileManager.default.createDirectory(at: outNode, withIntermediateDirectories: true)
        let expertURL = outNode.appendingPathComponent("experts_v3.bin")
        let dirURL = outNode.appendingPathComponent("expert_directory_v3.bin")
        let manifestOutURL = outNode.appendingPathComponent("manifest_v3.json")

        let tailFD = try openFNO(path: tailURL.path)
        defer { close(tailFD) }
        let hotFD = try openFNO(path: hotURL.path)
        defer { close(hotFD) }

        let maxRead = max(V2Constants.mxfp4SliceBytes, V2Constants.hobbitSliceBytes)
        var bounceRaw: UnsafeMutableRawPointer?
        guard posix_memalign(&bounceRaw, V2Constants.pageSize, maxRead) == 0, let bounce = bounceRaw else {
            throw V2PackerError.ioFailure("V3 repack bounce allocation failed")
        }
        defer { free(bounce) }

        let writer = try HashingWriter(url: expertURL)
        var directory: [DirectoryEntry] = []
        directory.reserveCapacity(V2Constants.totalTargetExperts)
        var offset: UInt64 = 0
        var mxfp4Count = 0
        var hobbitCount = 0

        for ord in 0..<V2Constants.moeBlockCount {
            for expert in 0..<V2Constants.routedExpertsPerBlock {
                let key = ord * V2Constants.routedExpertsPerBlock + expert
                if !allHobbit, let hot = hotMXFP4ByKey[key] {
                    try preadExact(fd: hotFD, into: bounce, count: V2Constants.mxfp4SliceBytes, offset: hot.fileOffset)
                    try writer.append(bounce, count: V2Constants.mxfp4SliceBytes)
                    directory.append(
                        DirectoryEntry(
                            key: UInt32(key), moeOrdinal: UInt16(ord), expertID: UInt16(expert),
                            format: 1, offset: offset, byteCount: UInt32(V2Constants.mxfp4SliceBytes)
                        )
                    )
                    offset += UInt64(V2Constants.mxfp4SliceBytes)
                    mxfp4Count += 1
                } else {
                    let srcOff = UInt64(key) * UInt64(V2Constants.hobbitSliceBytes)
                    try preadExact(fd: tailFD, into: bounce, count: V2Constants.hobbitSliceBytes, offset: srcOff)
                    try writer.append(bounce, count: V2Constants.hobbitSliceBytes)
                    directory.append(
                        DirectoryEntry(
                            key: UInt32(key), moeOrdinal: UInt16(ord), expertID: UInt16(expert),
                            format: 0, offset: offset, byteCount: UInt32(V2Constants.hobbitSliceBytes)
                        )
                    )
                    offset += UInt64(V2Constants.hobbitSliceBytes)
                    hobbitCount += 1
                }
            }
        }
        let expertSHA = writer.finish()
        guard directory.count == V2Constants.totalTargetExperts,
              mxfp4Count == (allHobbit ? 0 : V2Constants.pinnedMXFP4Slots),
              hobbitCount == V2Constants.totalTargetExperts - mxfp4Count,
              offset == UInt64(writer.bytesWritten)
        else {
            throw V2PackerError.validationFailure("V3 directory/byte accounting invariant failed")
        }
        let expectedBytes: UInt64 = allHobbit
            ? UInt64(V2Constants.totalTargetExperts) * UInt64(V2Constants.hobbitSliceBytes)
            : 8_395_948_032
        guard writer.bytesWritten == expectedBytes else {
            throw V2PackerError.validationFailure(
                "V3 experts_v3.bin bytes \(writer.bytesWritten) != expected \(expectedBytes)"
            )
        }

        // Compact fixed-width binary directory: 24 bytes per record (little-endian).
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
        try dirBytes.write(to: dirURL, options: .atomic)
        let dirSHA = SHA256.hash(data: dirBytes).map { String(format: "%02x", $0) }.joined()

        let elapsed = V2Trace.elapsedMicroseconds(since: t0) / 1_000_000.0
        let v2TotalBytes = UInt64(V2Constants.totalTargetExperts * V2Constants.hobbitSliceBytes)
            + UInt64(V2Constants.pinnedMXFP4Slots * V2Constants.mxfp4SliceBytes)
            + UInt64(V2Constants.pinnedWarmHobbitSlots * V2Constants.hobbitSliceBytes)
        let manifest = Manifest(
            schemaVersion: 1,
            rank: rank,
            nodeName: "node\(rank + 1)",
            allHobbit: allHobbit,
            expertFile: "experts_v3.bin",
            expertBytes: writer.bytesWritten,
            expertSHA256: expertSHA,
            directoryFile: "expert_directory_v3.bin",
            directoryBytes: UInt64(dirBytes.count),
            directorySHA256: dirSHA,
            mxfp4Slices: mxfp4Count,
            hobbitSlices: hobbitCount,
            dedupSavedBytes: Int64(v2TotalBytes) - Int64(writer.bytesWritten),
            elapsedSeconds: elapsed
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(manifest).write(to: manifestOutURL, options: .atomic)
        V2Trace.emit([
            "task": "V3-T0.1",
            "rank": rank,
            "node": manifest.nodeName,
            "all_hobbit": allHobbit,
            "expert_bytes": writer.bytesWritten,
            "mxfp4_slices": mxfp4Count,
            "hobbit_slices": hobbitCount,
            "saved_bytes": manifest.dedupSavedBytes,
            "elapsed_s": elapsed,
            "pack_time_gate": elapsed <= 150.0 ? "PASS" : "FAIL"
        ])
        guard elapsed <= 150.0 else {
            throw V2PackerError.validationFailure("V3 pack time \(elapsed)s > 150 s/node")
        }
        return manifest
    }
}
