import Foundation
import TTDDv2
import XCTest

final class V2PixtralBridgeTests: XCTestCase {
    private func makeSidecar() throws -> (URL, URL) {
        let directory = FileManager.default.homeDirectoryForCurrentUser
            .appending(path: "Downloads/TTDD/.v2-pixtral-\(UUID().uuidString)", directoryHint: .isDirectory)
        try FileManager.default.createDirectory(at: directory, withIntermediateDirectories: true)
        addTeardownBlock { try? FileManager.default.removeItem(at: directory) }
        let name = "model.visual.test"
        let header = try JSONSerialization.data(withJSONObject: [
            name: ["dtype": "BF16", "shape": [2, 2], "data_offsets": [0, 8]]
        ])
        var length = UInt64(header.count).littleEndian
        var file = Data()
        withUnsafeBytes(of: &length) { file.append(contentsOf: $0) }
        file.append(header)
        file.append(contentsOf: [0, 1, 2, 3, 4, 5, 6, 7])
        let sidecar = directory.appendingPathComponent("vision_weights.safetensors")
        try file.write(to: sidecar)
        return (sidecar, directory)
    }

    func testBoundedRawTilesAndValidation() throws {
        let (sidecar, _) = try makeSidecar()
        let scratch = UnsafeMutableRawPointer.allocate(byteCount: 8, alignment: 16)
        defer { scratch.deallocate() }
        let bridge = try V2PixtralBridge(
            sidecarURL: sidecar, scratchBase: scratch, scratchCapacity: 8)
        XCTAssertEqual(bridge.tensorNames, ["model.visual.test"])
        XCTAssertEqual(bridge.tensorShape(named: "test"), [2, 2])
        XCTAssertEqual(bridge.tensorDType(named: "test"), "BF16")
        XCTAssertEqual(bridge.tensorByteCount(named: "test"), 8)

        let tile = try bridge.withTensorTile(named: "test", offset: 2, byteCount: 4) { raw, offset in
            XCTAssertEqual(offset, 2)
            return Array(raw)
        }
        XCTAssertEqual(tile, [2, 3, 4, 5])
        let whole = try bridge.withTensorTile(named: "test", byteCount: 8) { raw, _ in Array(raw) }
        XCTAssertEqual(whole, [0, 1, 2, 3, 4, 5, 6, 7])

        XCTAssertThrowsError(try bridge.withTensorTile(named: "test", offset: 7, byteCount: 2) { _, _ in })
        XCTAssertThrowsError(try bridge.withTensorTile(named: "missing", byteCount: 1) { _, _ in })
    }

    func testScratchCapacityIsNeverExceeded() throws {
        let (sidecar, _) = try makeSidecar()
        let scratch = UnsafeMutableRawPointer.allocate(byteCount: 4, alignment: 16)
        defer { scratch.deallocate() }
        let bridge = try V2PixtralBridge(
            sidecarURL: sidecar, scratchBase: scratch, scratchCapacity: 4)
        XCTAssertThrowsError(try bridge.withTensorTile(named: "test", byteCount: 8) { _, _ in }) { error in
            guard case V2PixtralBridge.Error.scratchTooSmall(let required, let available) = error else {
                return XCTFail("unexpected error: \(error)")
            }
            XCTAssertEqual(required, 8)
            XCTAssertEqual(available, 4)
        }
    }
}
