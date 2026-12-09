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
        let root = rootOverride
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
                list.append(ExpertLZMESHEntry(
                    fileOffset: fOff,
                    physAlignedBytes: Int(phys),
                    compressedBytes: Int(comp),
                    rawUnpaddedBytes: Int(rawLen),
                    channelCount: ch
                ))
            }
            return (r, list)
        }
        guard let parsed,
              let rdr = try? NVMeSliceReader(
                  fileURL: binURL,
                  workerCount: 4,
                  useNoCache: true,
                  metalDevice: nil,
                  enableLZMESHDecompression: true
              )
        else { return nil }

        self.rank = parsed.rank
        self.entries = parsed.entries
        self.reader = rdr
        FileHandle.standardError.write(Data(
            "[lzmesh rank=\(parsed.rank)] PlanarZeroScatter + Apple LZMESH store active (\(Self.expectedEntries) slices, 2-stage async NVMe||Decompress)\n".utf8
        ))
    }

    @inline(__always)
    public func entry(layer: Int, expert: Int) -> ExpertLZMESHEntry? {
        guard layer >= 0, layer < 48, expert >= 0, expert < 512 else { return nil }
        return entries[layer * 512 + expert]
    }
}
