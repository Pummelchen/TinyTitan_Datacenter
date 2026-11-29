import Foundation
import XCTest
import TTDDCore
import TTDDPackage
@testable import TTDDPacker

final class StreamingVerificationTests: XCTestCase {
    func testStreamingSHA256UsesBoundedChunksAndMatchesWholeContentDigest() throws {
        let root = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-streaming-\(UUID().uuidString)", isDirectory: true)
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        defer { try? FileManager.default.removeItem(at: root) }
        let file = root.appendingPathComponent("payload.bin")
        let data = Data((0...1_024).map { UInt8($0 & 0xFF) })
        try data.write(to: file)

        var reads: [Int] = []
        let digest = try StreamingFileSHA256.digest(
            ofFile: file,
            chunkSize: 256,
            onChunk: { reads.append($0) }
        )

        XCTAssertEqual(digest, Digest.sha256(data))
        XCTAssertEqual(reads, [256, 256, 256, 256, 1])
    }

    func testPackageReceiptCanonicalEncodingSortsFileDigests() throws {
        let zero = String(repeating: "0", count: 64)
        let one = String(repeating: "1", count: 64)
        let receipt = PackageReceipt(
            sourceDigest: try Digest(hex: zero),
            fileDigests: [
                try PackagePath(rawValue: "payloads/z.bin"): try Digest(hex: one),
                try PackagePath(rawValue: "payloads/a.bin"): try Digest(hex: zero),
            ]
        )

        let encoded = try XCTUnwrap(String(data: CanonicalJSON.encode(receipt), encoding: .utf8))
        XCTAssertEqual(
            encoded,
            "{\"fileDigests\":[{\"digest\":\"\(zero)\",\"path\":\"payloads/a.bin\"},"
                + "{\"digest\":\"\(one)\",\"path\":\"payloads/z.bin\"}],\"sourceDigest\":\"\(zero)\"}"
        )
    }

    func testStreamingSHA256RejectsNonPositiveChunkSize() throws {
        let file = FileManager.default.temporaryDirectory.appendingPathComponent(UUID().uuidString)
        try Data([1]).write(to: file)
        defer { try? FileManager.default.removeItem(at: file) }

        XCTAssertThrowsError(try StreamingFileSHA256.digest(ofFile: file, chunkSize: 0))
    }
}
