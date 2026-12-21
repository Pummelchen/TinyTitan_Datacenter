import Compression
import Core
import Darwin
import Foundation
import Package

public struct ExpertLZMESHEntry: Sendable {
    public let fileOffset: UInt64
    public let physAlignedBytes: Int
    public let compressedBytes: Int
    public let rawUnpaddedBytes: Int
    public let channelCount: UInt16
}

/// Resolved LZMESH sidecar selection. Prefill-only LZMESH is the default expert
/// path: compressed PlanarZeroScatter + LZMESH during prefill, uncompressed planar
/// during decode. `TTDD_EXPERT_LZMESH=0` opts out and `TTDD_LZMESH_PREFILL_ONLY=0`
/// restores the full-LZMESH decode path.
///
/// An explicitly requested sidecar that cannot be opened fails closed; the default
/// path without sidecars falls back to the package expert store with a notice.
public struct LZMESHSelection: Sendable, Equatable {
    public let enabled: Bool
    public let prefillOnly: Bool
    public let compressedRoot: URL
    public let rawRoot: URL
    public let explicitlyRequested: Bool

    public static func resolve(
        packageRoot: URL,
        rank: Rank,
        env: [String: String] = ProcessInfo.processInfo.environment,
        home: URL = FileManager.default.homeDirectoryForCurrentUser
    ) -> LZMESHSelection {
        let explicitEnable = env["TTDD_EXPERT_LZMESH"] == "1"
        let explicitDisable = env["TTDD_EXPERT_LZMESH"] == "0"
        let explicitDir = env["TTDD_LZMESH_DIR"] != nil || env["TTDD_LZMESH_RAW_DIR"] != nil
        let nodeRoot = home.appending(path: "Downloads/TTDD", directoryHint: .isDirectory)
        // The node sidecar is shared by every package installed under the node
        // root and carries no package digest, so it is only eligible for a
        // package that lives there. Without this an out-of-tree package (a test
        // fixture, or a repack being A/B'd) silently loads experts from the
        // production sidecar and reads the wrong geometry.
        let nodePath = nodeRoot.standardizedFileURL.path
        let packagePath = packageRoot.standardizedFileURL.path
        let packageUnderNode =
            packagePath == nodePath || packagePath.hasPrefix(nodePath + "/")

        func root(_ key: String, _ sidecar: String) -> URL {
            if let value = env[key] {
                return URL(fileURLWithPath: value, isDirectory: true)
            }
            if explicitEnable {
                return packageRoot
            }
            guard packageUnderNode else { return packageRoot }
            return nodeRoot.appending(
                path: "\(sidecar)/rank\(rank.rawValue)", directoryHint: .isDirectory)
        }

        return LZMESHSelection(
            enabled: !explicitDisable && (packageUnderNode || explicitEnable || explicitDir),
            prefillOnly: env["TTDD_LZMESH_PREFILL_ONLY"] != "0",
            compressedRoot: root("TTDD_LZMESH_DIR", "lzmesh"),
            rawRoot: root("TTDD_LZMESH_RAW_DIR", "lzmesh-raw"),
            explicitlyRequested: explicitEnable || explicitDir
        )
    }
}

/// Mode 2 `PlanarZeroScatter + Apple LZMESH` (`0xE05`) routed expert sidecar store (`15.94 -> 14.44 GiB`, `-9.42%`
/// physical 16 KiB NVMe pages). Uses a 2-stage decoupled `F_NOCACHE pread -> parallel LZMESH decode` pipeline
/// inside `NVMeSliceReader` so SSD reads (`Read(b+1)`) overlap continuously with CPU LZMESH decompression (`Decompress(b)`)
/// directly into `expertSlab` with zero scatter pass and `0.0-ULP` bit-exact Q4 parity.
public final class ExpertLZMESHStore: @unchecked Sendable {
    public static let indexFileName = "experts_lzmesh.idx"
    public static let binaryFileName = "experts_lzmesh.bin"
    public static let expectedEntries = 48 * 512

    public let rank: UInt8
    public let reader: NVMeSliceReader
    private let entries: [ExpertLZMESHEntry]

    public init?(
        packageRoot: URL, expectedRank: Rank, rootOverride: URL? = nil,
        label: String = "lzmesh"
    ) {
        // LZMESH artifacts are separate from the verified package: they are a
        // derived, lossless sidecar. TTDD_LZMESH_DIR points at a directory
        // outside the package so repacking never touches the current weights.
        let root =
            rootOverride
            ?? ProcessInfo.processInfo.environment["TTDD_LZMESH_DIR"]
            .map { URL(fileURLWithPath: $0, isDirectory: true) }
            ?? packageRoot
        let idxURL = root.appendingPathComponent(Self.indexFileName)
        let binURL = root.appendingPathComponent(Self.binaryFileName)
        guard FileManager.default.fileExists(atPath: idxURL.path),
            FileManager.default.fileExists(atPath: binURL.path),
            let idxData = try? Data(contentsOf: idxURL),
            idxData.count == 16 + Self.expectedEntries * 24
        else { return nil }

        let parsed: (rank: UInt8, entries: [ExpertLZMESHEntry])? = idxData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return nil }
            let magic = String(bytes: UnsafeBufferPointer(start: base.assumingMemoryBound(to: UInt8.self), count: 8), encoding: .ascii)
            guard magic == "TTLZMSH1" else { return nil }
            let ver = UInt16(littleEndian: base.loadUnaligned(fromByteOffset: 8, as: UInt16.self))
            let r = base.loadUnaligned(fromByteOffset: 10, as: UInt8.self)
            let cnt = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: 12, as: UInt32.self))
            guard ver == 1, r == expectedRank.rawValue, Int(cnt) == Self.expectedEntries else { return nil }
            var list: [ExpertLZMESHEntry] = []
            list.reserveCapacity(Self.expectedEntries)
            for i in 0..<Self.expectedEntries {
                let off = 16 + i * 24
                let fOff = UInt64(littleEndian: base.loadUnaligned(fromByteOffset: off, as: UInt64.self))
                let phys = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off + 8, as: UInt32.self))
                let comp = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off + 12, as: UInt32.self))
                let rawLen = UInt32(littleEndian: base.loadUnaligned(fromByteOffset: off + 16, as: UInt32.self))
                let ch = UInt16(littleEndian: base.loadUnaligned(fromByteOffset: off + 20, as: UInt16.self))
                list.append(
                    ExpertLZMESHEntry(
                        fileOffset: fOff,
                        physAlignedBytes: Int(phys),
                        compressedBytes: Int(comp),
                        rawUnpaddedBytes: Int(rawLen),
                        channelCount: ch
                    ))
            }
            return (r, list)
        }
        guard let parsed else { return nil }
        guard let attributes = try? FileManager.default.attributesOfItem(atPath: binURL.path),
            let sizeNumber = attributes[.size] as? NSNumber
        else { return nil }
        let fileSize = sizeNumber.uint64Value
        let layout = SlicedExpertLayout()
        let maxStagingBytes = 835_584
        for (index, entry) in parsed.entries.enumerated() {
            let layer = UInt8(index / 512)
            let expert = UInt16(index % 512)
            guard let slice = try? layout.routedSlice(
                    layer: layer, expert: expert, rank: expectedRank),
                Int(entry.channelCount) == Int(slice.channelCount),
                entry.physAlignedBytes == Int(slice.alignedRecordBytes),
                entry.physAlignedBytes > 0,
                entry.physAlignedBytes <= maxStagingBytes,
                entry.compressedBytes >= 0,
                entry.compressedBytes <= entry.physAlignedBytes,
                entry.rawUnpaddedBytes > 0,
                entry.fileOffset <= fileSize,
                entry.fileOffset <= UInt64(Int.max),
                UInt64(entry.physAlignedBytes) <= fileSize - entry.fileOffset
            else { return nil }
            let channels = Int(entry.channelCount)
            let expectedRawBytes =
                channels * 2 * (2560 / 64) * 36 + 2560 * (channels / 64) * 36
            guard entry.rawUnpaddedBytes == expectedRawBytes else { return nil }
        }
        let needsLZMESHDecode = parsed.entries.contains { $0.compressedBytes > 0 }
        guard
            let rdr = try? NVMeSliceReader(
                fileURL: binURL,
                workerCount: 4,
                useNoCache: true,
                metalDevice: nil,
                enableLZMESHDecompression: needsLZMESHDecode
            )
        else { return nil }

        self.rank = parsed.rank
        self.entries = parsed.entries
        self.reader = rdr
        FileHandle.standardError.write(
            Data(
                "[lzmesh rank=\(parsed.rank)] PlanarZeroScatter + Apple LZMESH store active (\(Self.expectedEntries) slices, 2-stage async NVMe||Decompress)\n"
                    .utf8
            ))
    }

    @inline(__always)
    public func entry(layer: Int, expert: Int) -> ExpertLZMESHEntry? {
        guard layer >= 0, layer < 48, expert >= 0, expert < 512 else { return nil }
        return entries[layer * 512 + expert]
    }
}
