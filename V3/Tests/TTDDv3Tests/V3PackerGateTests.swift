import CryptoKit
import Foundation
import TTDDv3
import TTDDv3Packer
import XCTest

final class V3PackerGateTests: XCTestCase {
    func testV3DedupRepackBytesDirectoryAndSliceParity() throws {
        guard ProcessInfo.processInfo.environment["TTDD_V3_PACK_GATE"] == "1" else {
            throw XCTSkip("set TTDD_V3_PACK_GATE=1 to run V3-T0.1 hardware disk repack gate")
        }
        guard let rank = Int(ProcessInfo.processInfo.environment["TTDD_V2_RANK"] ?? ""), (0...3).contains(rank) else {
            throw XCTSkip("TTDD_V2_RANK required")
        }
        let home = FileManager.default.homeDirectoryForCurrentUser
        let inputRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-v2")
        let outputRoot = home.appending(path: "Downloads/TTDD/models/mistral5nano-v3")
        let allHobbit = ProcessInfo.processInfo.environment["TTDD_V3_PACK_ALL_HOBBIT"] == "1"

        let manifest = try V3DedupWriter.repackV2(
            inputRootOrNode: inputRoot, outputRoot: outputRoot, rank: rank, allHobbit: allHobbit
        )
        let expectedBytes: UInt64 = allHobbit ? 7_985_954_816 : 8_395_948_032
        XCTAssertEqual(manifest.expertBytes, expectedBytes)
        XCTAssertEqual(manifest.directoryBytes, UInt64(14_336 * 24))
        XCTAssertEqual(manifest.mxfp4Slices, allHobbit ? 0 : 1_472)
        XCTAssertEqual(manifest.hobbitSlices, allHobbit ? 14_336 : 12_864)
        XCTAssertLessThanOrEqual(manifest.elapsedSeconds, 150.0)

        let outNode = outputRoot.appendingPathComponent("node\(rank + 1)")
        let v3File = outNode.appendingPathComponent("experts_v3.bin")
        let v2Node = inputRoot.appendingPathComponent("node\(rank + 1)")
        let v2Manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: v2Node.appendingPathComponent("manifest_v2.json"))
        )
        let attrs = try FileManager.default.attributesOfItem(atPath: v3File.path)
        XCTAssertEqual((attrs[.size] as? NSNumber)?.uint64Value, expectedBytes)

        let dirData = try Data(contentsOf: outNode.appendingPathComponent("expert_directory_v3.bin"))
        XCTAssertEqual(dirData.count, 14_336 * 24)
        let dirSHA = SHA256.hash(data: dirData).map { String(format: "%02x", $0) }.joined()
        XCTAssertEqual(dirSHA, manifest.directorySHA256)

        // Verify every directory entry is contiguous, key-ordered, correctly formatted, and
        // byte-compare a deterministic sample of slices against the V2 tail/hot files.
        let hotByKey: [Int: V2NodeManifest.HotExpertSlotEntry] = Dictionary(
            uniqueKeysWithValues: v2Manifest.hotExpertSlots.map {
                ($0.moeOrdinal * 512 + Int($0.expertID), $0)
            }
        )
        let v3FD = open(v3File.path, O_RDONLY)
        let tailFD = open(v2Node.appendingPathComponent("experts_tail_v2.bin").path, O_RDONLY)
        let hotFD = open(v2Node.appendingPathComponent("experts_hot_v2.bin").path, O_RDONLY)
        XCTAssertGreaterThanOrEqual(v3FD, 0)
        XCTAssertGreaterThanOrEqual(tailFD, 0)
        XCTAssertGreaterThanOrEqual(hotFD, 0)
        defer { close(v3FD); close(tailFD); close(hotFD) }

        func readAt(_ fd: Int32, offset: UInt64, count: Int) -> Data {
            var d = Data(count: count)
            d.withUnsafeMutableBytes { raw in
                _ = pread(fd, raw.baseAddress, count, off_t(offset))
            }
            return d
        }

        var expectedOffset: UInt64 = 0
        dirData.withUnsafeBytes { raw in
            for i in 0..<14_336 {
                let base = i * 24
                let key = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: base, as: UInt32.self))
                let ord = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 4, as: UInt16.self))
                let eid = UInt16(littleEndian: raw.loadUnaligned(fromByteOffset: base + 6, as: UInt16.self))
                let fmt = raw.loadUnaligned(fromByteOffset: base + 8, as: UInt8.self)
                let now = raw.loadUnaligned(fromByteOffset: base + 12, as: UInt64.self)
                let bytes = UInt32(littleEndian: raw.loadUnaligned(fromByteOffset: base + 20, as: UInt32.self))
                XCTAssertEqual(Int(key), i)
                XCTAssertEqual(Int(ord), i / 512)
                XCTAssertEqual(Int(eid), i % 512)
                XCTAssertEqual(now, expectedOffset)
                let wantFmt: UInt8 = (!allHobbit && hotByKey[i]?.isMXFP4 == true) ? 1 : 0
                XCTAssertEqual(fmt, wantFmt)
                let wantBytes = wantFmt == 1 ? UInt32(835_584) : UInt32(557_056)
                XCTAssertEqual(bytes, wantBytes)
                if i % 97 == 0 || i < 16 || i >= 14_320 {
                    let v3 = readAt(v3FD, offset: now, count: Int(bytes))
                    let src: Data
                    if wantFmt == 1, let hot = hotByKey[i] {
                        src = readAt(hotFD, offset: hot.fileOffset, count: Int(bytes))
                    } else {
                        src = readAt(tailFD, offset: UInt64(i) * 557_056, count: Int(bytes))
                    }
                    XCTAssertEqual(v3, src, "V3 slice parity mismatch key=\(i) format=\(fmt)")
                }
                expectedOffset += UInt64(bytes)
            }
        }
        XCTAssertEqual(expectedOffset, expectedBytes)
    }
}
