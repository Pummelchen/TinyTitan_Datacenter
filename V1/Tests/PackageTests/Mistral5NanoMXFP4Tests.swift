import Foundation
import XCTest
@testable import Package

final class Mistral5NanoMXFP4Tests: XCTestCase {
    func testDecodesLowNibbleFirstWithE8M0Scale() throws {
        var bytes = [UInt8](
            repeating: 0, count: Int(Mistral5NanoLayout.expertRecordBytes))
        // w1 first block: scale 2^0, bytes 0xFF (two -6), 0x77 (two 6).
        bytes[0] = 0xFF
        bytes[1] = 0x77
        bytes[16] = 127
        // w2 starts after all 1024 w1 rows; scale 2^0, byte 0x11 (two 0.5).
        let w2Offset = Int(Mistral5NanoLayout.expertW1Bytes)
        bytes[w2Offset] = 0x11
        bytes[w2Offset + 16] = 127

        let decoded = try Mistral5NanoMXFP4.decodeRecord(Data(bytes))
        XCTAssertEqual(decoded.w1.count, 1024 * 768)
        XCTAssertEqual(decoded.w2.count, 768 * 1024)
        XCTAssertEqual(Array(decoded.w1.prefix(4)), [Float(-6), Float(-6), Float(6), Float(6)])
        XCTAssertEqual(Array(decoded.w2.prefix(2)), [Float(0.5), Float(0.5)])
    }

    func testAppliesScaleExponent() throws {
        var bytes = [UInt8](
            repeating: 0, count: Int(Mistral5NanoLayout.expertRecordBytes))
        bytes[0] = 0x77
        bytes[16] = 128 // 2^1
        let decoded = try Mistral5NanoMXFP4.decodeRecord(Data(bytes))
        XCTAssertEqual(Array(decoded.w1.prefix(2)), [Float(12), Float(12)])
    }

    func testRejectsWrongRecordLength() {
        XCTAssertThrowsError(try Mistral5NanoMXFP4.decodeRecord(Data([0, 1, 2])))
    }
}
