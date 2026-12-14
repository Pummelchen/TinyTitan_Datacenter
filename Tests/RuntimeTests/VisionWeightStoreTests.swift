import Foundation
import XCTest

@testable import Runtime

final class VisionWeightStoreTests: XCTestCase {
    private func store(header: String, payload: [UInt8] = [], length: UInt64? = nil) throws -> VisionWeightStore {
        let root = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent().deletingLastPathComponent().deletingLastPathComponent()
        let url = root.appendingPathComponent(".build/vision-\(UUID().uuidString).safetensors")
        var count = (length ?? UInt64(header.utf8.count)).littleEndian
        var data = withUnsafeBytes(of: &count) { Data($0) }
        data.append(contentsOf: header.utf8)
        data.append(contentsOf: payload)
        try data.write(to: url, options: .withoutOverwriting)
        addTeardownBlock { try FileManager.default.removeItem(at: url) }
        return try VisionWeightStore(path: url)
    }

    func testNegativeShapeRejectedAtLoad() {
        let header = #"{"x":{"dtype":"BF16","shape":[-1],"data_offsets":[0,2]}}"#
        XCTAssertThrowsError(try store(header: header, payload: [0, 0]))
    }

    func testInvalidLengthsAndMetadataThrow() {
        XCTAssertThrowsError(try store(header: "{}", length: .max))
        XCTAssertThrowsError(try store(header: "{"))
        for (shape, offsets) in [
            ("1", "-1,1"), ("1", "2,1"), ("1", "0,\(Int.max)"),
            ("\(Int.max),2", "0,2"),
        ] {
            let header = #"{"x":{"dtype":"BF16","shape":[\#(shape)],"data_offsets":[\#(offsets)]}}"#
            XCTAssertThrowsError(try store(header: header, payload: [0, 0]))
        }
    }

    func testElementByteCountCannotWrap() throws {
        let header = #"{"x":{"dtype":"F32","shape":[\#(Int.max)],"data_offsets":[0,0]}}"#
        let weights = try store(header: header)
        XCTAssertThrowsError(try weights.float(named: "x"))
    }

    func testUnalignedValues() throws {
        for (dtype, bytes) in [("BF16", [UInt8(128), 63]), ("F16", [0, 60]), ("F32", [0, 0, 128, 63])] {
            var header = #"{"x":{"dtype":"\#(dtype)","shape":[1],"data_offsets":[0,\#(bytes.count)]}}"#
            if header.utf8.count.isMultiple(of: 2) { header += " " }
            let weights = try store(header: header, payload: bytes)
            XCTAssertEqual(try weights.float(named: "x"), [1])
        }
    }
}
