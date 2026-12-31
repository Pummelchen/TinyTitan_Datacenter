import CryptoKit
import Foundation
import XCTest
import Core
@testable import Packer

final class RealMTPReadDiagnosticTests: XCTestCase {
    func testRealBaseAndConvertedLargestOriginalTensorMatch() throws {
        let root = try realModelRoot()
        let base = try SSDAIReader(
            rootDirectory: root.appendingPathComponent(
                "qwen3.8-flash-next_125B_A6B_4E-8R-16N",
                isDirectory: true
            ))
        let converted = try SSDAIReader(
            rootDirectory: root.appendingPathComponent(
                "qwen3.8-flash-next_125B_A6B_4E-8R-16N-mtp1-bf16",
                isDirectory: true
            ))
        XCTAssertEqual(base.tensors.count, 1_079)
        XCTAssertEqual(converted.tensors.count, 1_110)
        let largestSize = try XCTUnwrap(base.tensors.values.map(\.byteLength).max())
        let largest = try XCTUnwrap(base.tensors["lm_head.weight"])
        XCTAssertEqual(largest.byteLength, largestSize)
        XCTAssertEqual(largest.byteLength, 635_699_200)
        XCTAssertLessThanOrEqual(largest.byteLength, UInt64(Int32.max))
        let convertedEntry = try XCTUnwrap(converted.tensors[largest.name])
        XCTAssertNotEqual(convertedEntry.dataOffset, largest.dataOffset)

        let baseRead = try wholeTensorDigest(reader: base, name: largest.name)
        let convertedRead = try wholeTensorDigest(reader: converted, name: largest.name)
        XCTAssertEqual(baseRead.count, convertedRead.count)
        XCTAssertEqual(baseRead.sha256, convertedRead.sha256)
    }

    func testRealThreeDimensionalRawReadAboveInt32Limit() throws {
        let root = try realModelRoot()
        let converted = try SSDAIReader(
            rootDirectory: root.appendingPathComponent(
                "qwen3.8-flash-next_125B_A6B_4E-8R-16N-mtp1-bf16",
                isDirectory: true
            ))
        let mtpURL = root.appendingPathComponent("qwen3.8-flash-next_mtp/mtp.safetensors")
        let mtp = try MTPSafetensorsReader.read(
            url: mtpURL,
            expectedShapes: MTPIntegrationConfiguration.production.expectedMTPShapes
        )
        let gateUp = "mtp.layers.0.mlp.experts.gate_up_proj"
        let entry = try XCTUnwrap(converted.tensors[gateUp])
        XCTAssertEqual(entry.dtype, "BF16")
        XCTAssertEqual(entry.shape, [512, 1280, 2560])
        XCTAssertEqual(entry.byteLength, 3_355_443_200)
        XCTAssertGreaterThan(entry.byteLength, UInt64(Int32.max))

        let actual = try wholeTensorDigest(reader: converted, name: gateUp)
        let source = try XCTUnwrap(mtp.first(where: { $0.name == gateUp }))
        let expected = try digestRange(
            url: mtpURL,
            offset: source.payloadOffset,
            length: source.byteLength
        )
        XCTAssertEqual(actual.count, Int(source.byteLength))
        XCTAssertEqual(actual.sha256, expected)

        let downName = "mtp.layers.0.mlp.experts.down_proj"
        let down = try XCTUnwrap(converted.tensors[downName])
        let downSource = try XCTUnwrap(mtp.first(where: { $0.name == downName }))
        XCTAssertEqual(down.shape, [512, 2560, 640])
        let tailLength: UInt64 = 4_096
        let tail = try converted.readTensorRange(
            named: downName,
            offset: down.byteLength - tailLength,
            length: tailLength
        )
        let expectedTail = try readRange(
            url: mtpURL,
            offset: downSource.payloadOffset + downSource.byteLength - tailLength,
            length: Int(tailLength)
        )
        XCTAssertEqual(tail, expectedTail)

        let raw = try converted.readTensorBytes(named: gateUp)
        let writeRoot = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-real-raw-write-\(UUID().uuidString)", isDirectory: true)
        defer { try? FileManager.default.removeItem(at: writeRoot) }
        let writer = try V3PackageWriter(root: writeRoot)
        try writer.write(
            raw,
            tensor: gateUp,
            shape: entry.shape.map(UInt64.init),
            logicalRange: nil,
            payloadPath: "payloads/dense.bin",
            owner: Rank.zero
        )
        try writer.closeFiles()
        let writtenURL = writeRoot.appendingPathComponent("payloads/dense.bin")
        XCTAssertEqual(try StreamingFileSHA256.digest(ofFile: writtenURL).hex, actual.sha256)
    }

    private func realModelRoot() throws -> URL {
        guard let path = ProcessInfo.processInfo.environment["TTDD_REAL_MODEL_ROOT"] else {
            throw XCTSkip("Set TTDD_REAL_MODEL_ROOT to the local models directory for real read diagnostics")
        }
        return URL(fileURLWithPath: path, isDirectory: true)
    }

    private func wholeTensorDigest(reader: SSDAIReader, name: String) throws -> (count: Int, sha256: String) {
        let data = try reader.readTensorBytes(named: name)
        return (data.count, Self.hex(SHA256.hash(data: data)))
    }

    private func digestRange(url: URL, offset: UInt64, length: UInt64) throws -> String {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: offset)
        var remaining = length
        var hasher = SHA256()
        while remaining > 0 {
            let count = Int(min(4 * 1024 * 1024, remaining))
            let data = try handle.read(upToCount: count)
            guard let data, data.count == count else { throw NSError(domain: "short real diagnostic read", code: 1) }
            hasher.update(data: data)
            remaining -= UInt64(count)
        }
        return Self.hex(hasher.finalize())
    }

    private func readRange(url: URL, offset: UInt64, length: Int) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: offset)
        return try XCTUnwrap(try handle.read(upToCount: length))
    }

    private static func hex(_ digest: SHA256.Digest) -> String {
        digest.map { String(format: "%02x", $0) }.joined()
    }
}
