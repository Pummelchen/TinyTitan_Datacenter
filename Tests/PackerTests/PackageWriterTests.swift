import Foundation
import XCTest
import Core
@testable import Packer

final class PackageWriterTests: XCTestCase {
    func testPaddingIsIndependentOfCurrentPayloadOffset() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-writer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = try V3PackageWriter(root: root)
        let owner = Rank.zero
        try writer.write(
            Data([1]), tensor: "first", shape: [1], logicalRange: nil,
            payloadPath: "payloads/dense.bin", owner: owner
        )
        try writer.write(
            Data([2]), tensor: "second", shape: [1], logicalRange: nil,
            payloadPath: "payloads/dense.bin", owner: owner
        )

        XCTAssertEqual(writer.placements.map(\.payloadRange.offset), [0, 16_384])
        XCTAssertEqual(writer.placements.map(\.payloadRange.length), [16_384, 16_384])
        try writer.closeFiles()
    }

    func testCopyRejectsSymlinkSourceFile() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-writer-sym-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = try V3PackageWriter(root: root)
        let realSource = root.appendingPathComponent("real.bin")
        let linkSource = root.appendingPathComponent("link.bin")
        try Data(repeating: 0x5A, count: 64).write(to: realSource)
        try FileManager.default.createSymbolicLink(at: linkSource, withDestinationURL: realSource)
        XCTAssertThrowsError(
            try writer.copy(
                source: linkSource,
                sourceOffset: 0,
                byteCount: 64,
                tensor: "sym",
                shape: [64],
                payloadPath: "payloads/sym.bin",
                owner: .zero
            ))
        try writer.closeFiles()
    }
}
