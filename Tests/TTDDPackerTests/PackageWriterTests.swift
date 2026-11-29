import Foundation
import XCTest
import TTDDCore
@testable import TTDDPacker

final class PackageWriterTests: XCTestCase {
    func testPaddingIsIndependentOfCurrentPayloadOffset() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-writer-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let writer = try V3PackageWriter(root: root)
        let owner = Rank(rawValue: 0)!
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
}
