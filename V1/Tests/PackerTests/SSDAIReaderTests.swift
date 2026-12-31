import Darwin
import Foundation
import XCTest
@testable import Packer

final class SSDAIReaderTests: XCTestCase {
    func testReadsActualResidentIndexAndPackedExpertLayout() throws {
        let fixture = try SSDAITestFixture.make(root: temporaryRoot())
        defer { try? FileManager.default.removeItem(at: fixture.root) }

        let reader = try SSDAIReader(rootDirectory: fixture.root)
        let tensor = try XCTUnwrap(reader.tensors["small.weight"])
        XCTAssertEqual(tensor.dtype, "U32")
        XCTAssertEqual(tensor.shape, [2, 64])
        XCTAssertEqual(tensor.dataOffset, 16_384)
        XCTAssertEqual(tensor.byteLength, 128)
        XCTAssertEqual(tensor.scaleByteLength, 4)
        XCTAssertEqual(tensor.biasByteLength, 4)
        XCTAssertEqual(try reader.readTensorBytes(named: "small.weight"), fixture.resident[0].payload)
        XCTAssertEqual(try reader.readTensorScaleBytes(named: "small.weight"), fixture.resident[0].scales)
        XCTAssertEqual(try reader.readTensorBiasBytes(named: "small.weight"), fixture.resident[0].biases)

        let expert = try reader.packedExpert(layer: 0, expert: 0)
        XCTAssertEqual(expert.tensors["gate"]?.shape, [64, 64])
        XCTAssertEqual(expert.tensors["down_scales"]?.byteLength, 128)
        XCTAssertEqual(
            try reader.readPackedExpertTensor(layer: 0, expert: 0, tensor: "up"),
            fixture.expertBytes["0.0.up"]
        )
        XCTAssertEqual(reader.manifest.numLayers, 1)
        XCTAssertEqual(reader.manifest.expertsPerLayer, 1)
        XCTAssertEqual(reader.manifest.hiddenSize, 64)
        XCTAssertEqual(reader.manifest.intermediateSize, 64)
    }

    func testReadExactUsesBoundedRequestsForMultiChunkRawData() throws {
        let root = temporaryRoot()
        defer { try? FileManager.default.removeItem(at: root) }
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let file = root.appendingPathComponent("raw.bin")
        let expected = Data((0..<200_000).map { UInt8(truncatingIfNeeded: $0) })
        try expected.write(to: file)
        let fd = open(file.path, O_RDONLY | O_NOFOLLOW)
        XCTAssertGreaterThanOrEqual(fd, 0)
        defer { _ = close(fd) }
        var reads: [Int] = []

        let actual = try SSDAIReader.readExact(
            fd: fd,
            offset: 0,
            length: UInt64(expected.count),
            label: "bounded-raw-read",
            maximumRequestSize: 32_768,
            onRead: { reads.append($0) }
        )

        XCTAssertEqual(actual, expected)
        XCTAssertEqual(reads, [32_768, 32_768, 32_768, 32_768, 32_768, 32_768, 3_392])
        XCTAssertEqual(reads.reduce(0, +), expected.count)
    }

    func testRejectsTruncatedResidentPayloadAtReadTime() throws {
        let fixture = try SSDAITestFixture.make(root: temporaryRoot())
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        let reader = try SSDAIReader(rootDirectory: fixture.root)
        let file = fixture.root.appendingPathComponent("model_weights.bin")
        let handle = try FileHandle(forWritingTo: file)
        try handle.truncate(atOffset: 16_390)
        try handle.close()

        XCTAssertThrowsError(try reader.readTensorBytes(named: "small.weight"))
    }

    func testRejectsOverflowingAndMisalignedResidentEntries() throws {
        for mutation in [Mutation.overflow, .misalignment] {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            let file = fixture.root.appendingPathComponent("model_weights.bin")
            var bytes = try Data(contentsOf: file)
            switch mutation {
            case .overflow:
                replaceUInt64(UInt64.max - 7, at: 24 + 8, in: &bytes)
                replaceUInt64(16, at: 24 + 16, in: &bytes)
            case .misalignment:
                replaceUInt64(16_385, at: 24 + 72 + 8, in: &bytes)
            }
            try bytes.write(to: file)
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root))
        }
    }

    func testRejectsPackedExpertMisalignmentAndManifestGeometryMismatch() throws {
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            try updateJSON(fixture.root.appendingPathComponent("packed_experts/layout.json")) { json in
                json["expertStride"] = 4_096
            }
            try updateJSON(fixture.root.appendingPathComponent("manifest.json")) { json in
                json["expertStride"] = 4_096
            }
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root))
        }
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            try updateJSON(fixture.root.appendingPathComponent("packed_experts/layout.json")) { json in
                json["numLayers"] = 2
            }
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root))
        }
    }

    func testRawExpertOffsetOverflowThrowsCleanly() {
        XCTAssertThrowsError(try SSDAIReader.rawExpertOffset(expertID: 2, stride: UInt64.max))
    }

    func testOverflowingPLEHeadGeometryIsRejectedDuringInitialization() throws {
        let fixture = try SSDAITestFixture.make(root: temporaryRoot())
        defer { try? FileManager.default.removeItem(at: fixture.root) }
        try updateJSON(fixture.root.appendingPathComponent("ple_constants.json")) { json in
            var offsets = json["ngram_heads_offsets"] as? [Any] ?? []
            var sizes = json["ngram_heads_vocab_sizes"] as? [Any] ?? []
            offsets[15] = UInt64.max
            sizes[15] = 2
            json["ngram_heads_offsets"] = offsets
            json["ngram_heads_vocab_sizes"] = sizes
        }
        XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root))
    }

    func testSourceVerificationRejectsBadDigestMissingReceiptAndMovedPath() throws {
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            let reader = try SSDAIReader(rootDirectory: fixture.root)
            var verifiedFiles: [String] = []
            let digest = try reader.verifySource(onFileVerified: { verifiedFiles.append($0) })
            XCTAssertEqual(digest.hex, fixture.manifestDigest)
            XCTAssertEqual(verifiedFiles.count, 10)
            var ngram = try Data(contentsOf: fixture.root.appendingPathComponent("ngram_table.bin"))
            ngram[0] ^= 1
            try ngram.write(to: fixture.root.appendingPathComponent("ngram_table.bin"))
            XCTAssertThrowsError(try reader.verifySource())
        }
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot(), writeReceipt: false)
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root).verifySource())
        }
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            try updateJSON(fixture.root.appendingPathComponent("verified-install.json")) { json in
                json["modelDirectoryPath"] = "/moved/model"
            }
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root).verifySource())
        }
        do {
            let fixture = try SSDAITestFixture.make(root: temporaryRoot())
            defer { try? FileManager.default.removeItem(at: fixture.root) }
            try updateJSON(fixture.root.appendingPathComponent("packed_experts/layout.json")) { json in
                if var layers = json["layers"] as? [[String: Any]], !layers.isEmpty {
                    layers[0]["file"] = ".."
                    json["layers"] = layers
                }
            }
            XCTAssertThrowsError(try SSDAIReader(rootDirectory: fixture.root))
        }
    }

    private enum Mutation { case overflow, misalignment }

    private func temporaryRoot() -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-ssdai-\(UUID().uuidString)", isDirectory: true)
    }

    private func replaceUInt64(_ value: UInt64, at offset: Int, in data: inout Data) {
        withUnsafeBytes(of: value.littleEndian) { data.replaceSubrange(offset..<(offset + 8), with: $0) }
    }

    private func updateJSON(_ url: URL, mutation: (inout [String: Any]) -> Void) throws {
        var json = try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
        mutation(&json)
        try JSONSerialization.data(withJSONObject: json, options: [.sortedKeys]).write(to: url)
    }
}
