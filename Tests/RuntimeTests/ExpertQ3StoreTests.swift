import Foundation
import XCTest
@testable import Runtime

final class ExpertQ3StoreTests: XCTestCase {
    func testRejectsManifestEntryWithInvalidGeometry() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-q3-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        try Data().write(to: root.appendingPathComponent(ExpertQ3Store.binaryFileName))

        let manifest = ExpertQ3Manifest(
            rank: 0,
            slotByteStride: ExpertQ3Store.alignedExpertBytesQ3(channels: 192),
            entries: [
                ExpertQ3Entry(
                    layer: 0, expert: 0, channelCount: 128, byteOffset: 0, byteLength: 1)
            ]
        )
        try JSONEncoder().encode(manifest)
            .write(to: root.appendingPathComponent(ExpertQ3Store.manifestFileName))

        XCTAssertNil(ExpertQ3Store(packageRoot: root, metalDevice: nil))
    }
}
