import Darwin
import Foundation
import XCTest
@testable import TTDDPacker

final class MTPFileIOTests: XCTestCase {
    func testReadExactRejectsRangeBeyondEOF() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let source = root.appendingPathComponent("source.bin")
        try Data([1, 2, 3, 4]).write(to: source)
        let fd = open(source.path, O_RDONLY | O_NOFOLLOW)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { _ = close(fd) }

        do {
            _ = try MTPFileIO.readExact(fd: fd, offset: 2, length: 3, label: "beyond-eof")
            XCTFail("expected short read")
        } catch {
            XCTAssertTrue("\(error)".contains("short read"), "\(error)")
        }
    }

    func testCopyRangeRejectsRangeBeyondEOFAfterWritingOnlyAvailableBytes() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let source = root.appendingPathComponent("source.bin")
        let destination = root.appendingPathComponent("destination.bin")
        try Data([1, 2, 3, 4]).write(to: source)
        let destinationFD = open(destination.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        XCTAssertGreaterThanOrEqual(destinationFD, 0)
        defer { _ = close(destinationFD) }

        do {
            try MTPFileIO.copyRange(
                source: source,
                sourceOffset: 2,
                destinationFD: destinationFD,
                destinationOffset: 0,
                length: 3
            )
            XCTFail("expected short read")
        } catch {
            XCTAssertTrue("\(error)".contains("short read"), "\(error)")
        }
        XCTAssertEqual(try Data(contentsOf: destination), Data([3, 4]))
    }

    private func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-mtp-io-\(UUID().uuidString)", isDirectory: true)
    }
}
