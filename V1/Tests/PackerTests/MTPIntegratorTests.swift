import Foundation
import XCTest
import Core
@testable import Packer

final class MTPIntegratorTests: XCTestCase {
    func testIntegratesEveryTensorAndPreservesBothInputs() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        let originalBase = try fileContents(under: test.base)
        let originalMTP = try Data(contentsOf: test.mtp.url)
        let baseReader = try SSDAIReader(rootDirectory: test.base)
        try Data("unrelated payload".utf8).write(to: test.base.appendingPathComponent("unrelated.bin"))

        let result = try MTPIntegrator.integrate(
            baseDirectory: test.base,
            mtpFile: test.mtp.url,
            outputDirectory: test.output,
            configuration: test.configuration
        )

        XCTAssertEqual(result.tensorCount, 33)
        XCTAssertEqual(result.modelID, "qwen3.8-flash-next-8bitrest-mtp1-bf16")
        let reader = try SSDAIReader(rootDirectory: test.output)
        XCTAssertEqual(reader.tensors.count, 33)
        XCTAssertEqual(reader.manifest.modelID, result.modelID)
        XCTAssertEqual(reader.manifest.sourceSnapshotHash, result.sourceRevision)
        _ = try reader.verifySource()
        for tensor in test.mtp.tensors {
            let entry = try XCTUnwrap(reader.tensors[tensor.name])
            XCTAssertEqual(entry.dtype, "BF16")
            XCTAssertEqual(entry.shape, tensor.shape.map(Int.init))
            XCTAssertEqual(try reader.readTensorBytes(named: tensor.name), tensor.payload)
            XCTAssertEqual(entry.scaleOffset, 0)
            XCTAssertEqual(entry.scaleByteLength, 0)
            XCTAssertEqual(entry.biasOffset, 0)
            XCTAssertEqual(entry.biasByteLength, 0)
        }
        XCTAssertEqual(reader.tensors["mtp.layers.0.mlp.experts.gate_up_proj"]?.shape, [2, 3, 4])
        XCTAssertEqual(reader.tensors["mtp.layers.0.mlp.experts.down_proj"]?.shape, [2, 4, 3])
        for original in baseReader.tensors.values {
            XCTAssertEqual(try reader.readTensorBytes(named: original.name), try baseReader.readTensorBytes(named: original.name))
            XCTAssertEqual(try reader.readTensorScaleBytes(named: original.name), try baseReader.readTensorScaleBytes(named: original.name))
            XCTAssertEqual(try reader.readTensorBiasBytes(named: original.name), try baseReader.readTensorBiasBytes(named: original.name))
        }

        let manifest = try jsonObject(at: test.output.appendingPathComponent("manifest.json"))
        let provenance = try XCTUnwrap(manifest["sourceProvenance"] as? [String: Any])
        XCTAssertEqual(provenance["baseManifestSHA256"] as? String, test.baseDigest.hex)
        XCTAssertEqual(provenance["mtpSHA256"] as? String, test.mtp.digest.hex)
        XCTAssertEqual(provenance["baseModelID"] as? String, "synthetic-qwen38")
        XCTAssertEqual(provenance["baseSourceRevision"] as? String, "synthetic-source")
        XCTAssertEqual(provenance["mtpSource"] as? String, "synthetic-test")
        XCTAssertEqual((manifest["quant"] as? [String: Any])?.keys.contains { $0.hasPrefix("mtp.") }, false)
        let receipt = try jsonObject(at: test.output.appendingPathComponent("verified-install.json"))
        XCTAssertEqual(receipt["modelDirectoryPath"] as? String, test.output.path)
        XCTAssertEqual(receipt["sourceRevision"] as? String, result.sourceRevision)
        XCTAssertEqual(receipt["manifestSha256"] as? String, result.manifestSHA256.hex)
        XCTAssertEqual(receipt["verificationTimestamp"] as? String, "2026-11-29T00:00:00Z")

        let outputFiles = try fileContents(under: test.output)
        for (path, bytes) in originalBase where !["manifest.json", "model_weights.bin", "verified-install.json"].contains(path) {
            XCTAssertEqual(outputFiles[path], bytes, path)
        }
        XCTAssertEqual(outputFiles["unrelated.bin"], Data("unrelated payload".utf8))
        for (path, bytes) in try fileContents(under: test.base) {
            if path == "unrelated.bin" {
                XCTAssertEqual(bytes, Data("unrelated payload".utf8))
            } else {
                XCTAssertEqual(bytes, originalBase[path], "base mutated: \(path)")
            }
        }
        XCTAssertEqual(try Data(contentsOf: test.mtp.url), originalMTP)
        _ = try SSDAIReader(rootDirectory: test.base).verifySource()
        try assertNotHardlinked(base: test.base, output: test.output, relativePath: "ngram_table.bin")
        XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.appendingPathComponent(".model_weights.bin.integrating").path))
        try assertRawMTPIndexEntries(output: test.output, tensors: test.mtp.tensors)
    }

    func testGrowsAlignedIndexAndMovesOriginalPayloadWithoutChangingBytes() throws {
        let residents = (0..<200).map {
            SSDAITestTensor.bf16(name: "t\(String(format: "%03d", $0))", shape: [1], seed: UInt8(truncatingIfNeeded: $0))
        }
        let test = try makeCase(resident: residents)
        defer { test.cleanup() }
        let baseReader = try SSDAIReader(rootDirectory: test.base)
        let baseBytes = try Data(contentsOf: test.base.appendingPathComponent("model_weights.bin"))

        _ = try MTPIntegrator.integrate(
            baseDirectory: test.base,
            mtpFile: test.mtp.url,
            outputDirectory: test.output,
            configuration: test.configuration
        )

        let outputBytes = try Data(contentsOf: test.output.appendingPathComponent("model_weights.bin"))
        let baseIndexSize = littleEndianUInt64(baseBytes, at: 0)
        let outputIndexSize = littleEndianUInt64(outputBytes, at: 0)
        XCTAssertEqual(baseIndexSize, 16_384)
        XCTAssertEqual(outputIndexSize, 32_768)
        XCTAssertEqual(littleEndianUInt64(outputBytes, at: 16), 231)
        XCTAssertEqual(outputIndexSize + littleEndianUInt64(outputBytes, at: 8), UInt64(outputBytes.count))
        let outputReader = try SSDAIReader(rootDirectory: test.output)
        for original in baseReader.tensors.values {
            XCTAssertEqual(try outputReader.readTensorBytes(named: original.name), try baseReader.readTensorBytes(named: original.name))
        }
    }

    func testCanonicalOutputRepeatsAtSamePathWithInjectedTimestamp() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        _ = try MTPIntegrator.integrate(
            baseDirectory: test.base, mtpFile: test.mtp.url, outputDirectory: test.output, configuration: test.configuration)
        let first = try fileContents(under: test.output)
        try FileManager.default.removeItem(at: test.output)

        _ = try MTPIntegrator.integrate(
            baseDirectory: test.base, mtpFile: test.mtp.url, outputDirectory: test.output, configuration: test.configuration)

        XCTAssertEqual(try fileContents(under: test.output), first)
    }

    func testRejectsWrongMTPHashWithoutCreatingOutput() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        var configuration = test.configuration
        configuration.expectedMTPDigest = Digest.sha256(Data("wrong".utf8))

        XCTAssertThrowsError(try integrate(test, configuration: configuration))
        XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        _ = try SSDAIReader(rootDirectory: test.base).verifySource()
    }

    func testRejectsWrongBaseIdentityAndGeometry() throws {
        for mutation in 0..<3 {
            let test = try makeCase()
            defer { test.cleanup() }
            var configuration = test.configuration
            if mutation == 0 {
                configuration.expectedBase.modelID = "wrong-model"
            } else if mutation == 1 {
                configuration.expectedBase.hiddenSize = 65
            } else {
                configuration.expectedBase.expertStride += 16_384
            }
            XCTAssertThrowsError(try integrate(test, configuration: configuration))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
    }

    func testRejectsMissingExtraNonMTPAndNonBF16Tensors() throws {
        let original = MTPTestFixture.tensors
        var missing = original
        missing.removeFirst()
        var extra = original
        extra.append(MTPTestTensor(name: "mtp.extra", shape: [1], seed: 99))
        var nonMTP = original
        nonMTP[0] = MTPTestTensor(name: "other.weight", shape: original[0].shape, seed: 1)
        var nonBF16 = original
        nonBF16[0] = MTPTestTensor(name: original[0].name, shape: original[0].shape, dtype: "FP16", seed: 1)

        for tensors in [missing, extra, nonMTP, nonBF16] {
            let test = try makeCase(mtpTensors: tensors)
            defer { test.cleanup() }
            XCTAssertThrowsError(try integrate(test))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
    }

    func testRejectsDuplicateSafetensorsNames() throws {
        let root = temporaryRoot("duplicate")
        let base = root.appendingPathComponent("base")
        let output = root.appendingPathComponent("output")
        let mtpURL = root.appendingPathComponent("mtp.safetensors")
        defer { try? FileManager.default.removeItem(at: root) }
        let baseFixture = try SSDAITestFixture.make(root: base)
        let duplicate = MTPTestFixture.rawHeader([
            MTPTestFixture.descriptor(name: "mtp.fc_hidden.weight"),
            MTPTestFixture.descriptor(name: "mtp.fc_hidden.weight")
        ])
        let mtp = try MTPTestFixture.make(url: mtpURL, rawHeader: duplicate)

        XCTAssertThrowsError(
            try MTPIntegrator.integrate(
                baseDirectory: base,
                mtpFile: mtp.url,
                outputDirectory: output,
                configuration: MTPTestFixture.configuration(digest: mtp.digest, baseTensorCount: baseFixture.resident.count)
            ))
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
    }

    func testCompleteInventoryReachesCheckedShapeOverflow() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        let tensors = MTPTestFixture.tensors
        var cursor = 0
        var expectedShapes: [String: [UInt32]] = [:]
        var descriptors: [String] = []
        for (index, tensor) in tensors.enumerated() {
            let shape = index == 0 ? [UInt32.max, UInt32.max, UInt32.max, UInt32.max] : tensor.shape
            let length = index == 0 ? 0 : tensor.payload.count
            expectedShapes[tensor.name] = shape
            descriptors.append(
                MTPTestFixture.descriptor(
                    name: tensor.name,
                    shape: shape,
                    offsets: "\(cursor),\(cursor + length)"
                ))
            cursor += length
        }
        let mtp = try MTPTestFixture.make(
            url: test.mtp.url,
            rawHeader: MTPTestFixture.rawHeader(descriptors)
        )
        XCTAssertEqual(expectedShapes.count, 31)

        do {
            _ = try MTPSafetensorsReader.read(url: mtp.url, expectedShapes: expectedShapes)
            XCTFail("expected checked shape overflow")
        } catch let MTPIntegrationError.rejected(message) {
            XCTAssertEqual(message, "overflow in MTP shape")
        }
    }

    func testRejectsTruncatedPayload() throws {
        let test = try makeCase(truncateBy: 1)
        defer { test.cleanup() }
        XCTAssertThrowsError(try integrate(test))
        XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
    }

    func testRejectsAppendedDataInUnrelatedOutputFile() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        try Data("original".utf8).write(to: test.base.appendingPathComponent("unrelated.bin"))
        _ = try integrate(test)
        let outputFile = test.output.appendingPathComponent("unrelated.bin")
        let handle = try FileHandle(forWritingTo: outputFile)
        try handle.seekToEnd()
        try handle.write(contentsOf: Data("appended".utf8))
        try handle.close()
        let baseFiles = try MTPFileIO.regularFiles(under: test.base)

        XCTAssertThrowsError(
            try MTPIntegrator.verifyOtherFiles(
                base: test.base,
                output: test.output,
                baseFiles: baseFiles
            ))
    }

    func testRefusesExistingOutputSymlinksAndNonregularInputs() throws {
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            try FileManager.default.createDirectory(at: test.output, withIntermediateDirectories: true)
            try Data("keep".utf8).write(to: test.output.appendingPathComponent("sentinel"))
            XCTAssertThrowsError(try integrate(test))
            XCTAssertEqual(try Data(contentsOf: test.output.appendingPathComponent("sentinel")), Data("keep".utf8))
        }
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            let target = test.root.appendingPathComponent("target")
            try FileManager.default.createDirectory(at: target, withIntermediateDirectories: true)
            try FileManager.default.createSymbolicLink(at: test.output, withDestinationURL: target)
            XCTAssertThrowsError(try integrate(test))
            XCTAssertEqual(try FileManager.default.destinationOfSymbolicLink(atPath: test.output.path), target.path)
        }
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            let actual = test.root.appendingPathComponent("actual.safetensors")
            try FileManager.default.moveItem(at: test.mtp.url, to: actual)
            try FileManager.default.createSymbolicLink(at: test.mtp.url, withDestinationURL: actual)
            XCTAssertThrowsError(try integrate(test))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            try FileManager.default.removeItem(at: test.mtp.url)
            try FileManager.default.createDirectory(at: test.mtp.url, withIntermediateDirectories: true)
            XCTAssertThrowsError(try integrate(test))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            let actual = test.root.appendingPathComponent("actual-base")
            try FileManager.default.moveItem(at: test.base, to: actual)
            try FileManager.default.createSymbolicLink(at: test.base, withDestinationURL: actual)
            XCTAssertThrowsError(try integrate(test))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
        do {
            let test = try makeCase()
            defer { test.cleanup() }
            try FileManager.default.createSymbolicLink(
                at: test.base.appendingPathComponent("tokenizer/link"),
                withDestinationURL: test.base.appendingPathComponent("tokenizer/tokenizer.json")
            )
            XCTAssertThrowsError(try integrate(test))
            XCTAssertFalse(FileManager.default.fileExists(atPath: test.output.path))
        }
    }

    func testSyntheticIntegratedSourcePassesExistingV3Packer() throws {
        let root = temporaryRoot("pack-through")
        defer { try? FileManager.default.removeItem(at: root) }
        let base = root.appendingPathComponent("base")
        let output = root.appendingPathComponent("integrated")
        let fixture = try SSDAITestFixture.packFixture(root: base)
        let mtp = try MTPTestFixture.make(url: root.appendingPathComponent("mtp.safetensors"))
        var configuration = MTPTestFixture.configuration(
            digest: mtp.digest,
            baseTensorCount: fixture.resident.count
        )
        configuration.expectedBase.hiddenSize = 2_560
        configuration.expectedBase.intermediateSize = 640
        configuration.expectedBase.expertStride = 2_768_896

        _ = try MTPIntegrator.integrate(
            baseDirectory: base,
            mtpFile: mtp.url,
            outputDirectory: output,
            configuration: configuration
        )
        let packages = try V3Packer.pack(
            sourceDirectory: output,
            outputRootDirectory: root.appendingPathComponent("packages")
        )

        XCTAssertEqual(packages.count, 4)
        for package in packages {
            let capabilities = try jsonObject(at: package.root.appendingPathComponent("capabilities.json"))
            XCTAssertEqual(capabilities["mtpStatus"] as? String, "present_packed")
            XCTAssertEqual(capabilities["phaseAUsesMTP"] as? Bool, false)
            XCTAssertEqual(capabilities["phaseB2Ready"] as? Bool, false)
        }
    }

    func testOfficialInventoryContainsThirtyOneBF16TensorsAndPackedExpertShapes() {
        let inventory = MTPIntegrationConfiguration.production.expectedMTPShapes
        XCTAssertEqual(inventory.count, 31)
        XCTAssertEqual(inventory["mtp.layers.0.mlp.experts.gate_up_proj"], [512, 1280, 2560])
        XCTAssertEqual(inventory["mtp.layers.0.mlp.experts.down_proj"], [512, 2560, 640])
        XCTAssertEqual(
            MTPIntegrationConfiguration.officialMTPDigest.hex, "fc2df58dee2bfa2d7e3e73c0f0b2b7ef403501d4441886d5bb7c82f1b73f623b")
    }

    private struct TestCase {
        let root: URL
        let base: URL
        let mtp: MTPTestFixture
        let output: URL
        let configuration: MTPIntegrationConfiguration
        let baseDigest: Digest

        func cleanup() {
            try? FileManager.default.removeItem(at: root)
        }
    }

    private func makeCase(
        resident: [SSDAITestTensor]? = nil,
        mtpTensors: [MTPTestTensor] = MTPTestFixture.tensors,
        truncateBy: Int = 0
    ) throws -> TestCase {
        let root = temporaryRoot("case")
        let base = root.appendingPathComponent("base")
        let output = root.appendingPathComponent("output")
        let fixture = try SSDAITestFixture.make(
            root: base,
            resident: resident ?? [
                .quantized(name: "small.weight", rows: 2, columns: 64, bits: 8, seed: 3),
                .bf16(name: "norm", shape: [4], seed: 9)
            ])
        let mtp = try MTPTestFixture.make(
            url: root.appendingPathComponent("mtp.safetensors"),
            tensors: mtpTensors,
            truncateBy: truncateBy
        )
        return TestCase(
            root: root,
            base: base,
            mtp: mtp,
            output: output,
            configuration: MTPTestFixture.configuration(
                digest: mtp.digest,
                baseTensorCount: fixture.resident.count,
                tensors: MTPTestFixture.tensors
            ),
            baseDigest: Digest.sha256(try Data(contentsOf: base.appendingPathComponent("manifest.json")))
        )
    }

    private func integrate(_ test: TestCase, configuration: MTPIntegrationConfiguration? = nil) throws -> MTPIntegrationResult {
        try MTPIntegrator.integrate(
            baseDirectory: test.base,
            mtpFile: test.mtp.url,
            outputDirectory: test.output,
            configuration: configuration ?? test.configuration
        )
    }

    private func temporaryRoot(_ label: String) -> URL {
        FileManager.default.temporaryDirectory.appendingPathComponent("ttdd-mtp-\(label)-\(UUID().uuidString)", isDirectory: true)
    }

    private func jsonObject(at url: URL) throws -> [String: Any] {
        try XCTUnwrap(JSONSerialization.jsonObject(with: Data(contentsOf: url)) as? [String: Any])
    }

    private func fileContents(under root: URL) throws -> [String: Data] {
        var result: [String: Data] = [:]
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(atPath: root.path))
        for case let path as String in enumerator {
            let url = root.appendingPathComponent(path)
            if try url.resourceValues(forKeys: [.isRegularFileKey]).isRegularFile == true {
                result[path] = try Data(contentsOf: url)
            }
        }
        return result
    }

    private func assertNotHardlinked(base: URL, output: URL, relativePath: String) throws {
        var baseStatus = stat()
        var outputStatus = stat()
        XCTAssertEqual(lstat(base.appendingPathComponent(relativePath).path, &baseStatus), 0)
        XCTAssertEqual(lstat(output.appendingPathComponent(relativePath).path, &outputStatus), 0)
        XCTAssertFalse(baseStatus.st_dev == outputStatus.st_dev && baseStatus.st_ino == outputStatus.st_ino)
    }

    private func assertRawMTPIndexEntries(output: URL, tensors: [MTPTestTensor]) throws {
        let data = try Data(contentsOf: output.appendingPathComponent("model_weights.bin"))
        let reader = try SSDAIReader(rootDirectory: output)
        let names = reader.tensors.keys.sorted()
        let indexSize = littleEndianUInt64(data, at: 0)
        for tensor in tensors {
            let position = try XCTUnwrap(names.firstIndex(of: tensor.name))
            let offset = 24 + position * 72
            XCTAssertEqual(data[offset + 6], 1)
            XCTAssertEqual(data[offset + 7], 0)
            let dataOffset = littleEndianUInt64(data, at: offset + 8)
            XCTAssertGreaterThanOrEqual(dataOffset, indexSize)
            XCTAssertEqual(littleEndianUInt64(data, at: offset + 16), UInt64(tensor.payload.count))
            for dimension in 0..<4 {
                let expected = dimension < tensor.shape.count ? tensor.shape[dimension] : 0
                XCTAssertEqual(littleEndianUInt32(data, at: offset + 24 + dimension * 4), expected)
            }
            for scaleOrBias in [40, 48, 56, 64] {
                XCTAssertEqual(littleEndianUInt64(data, at: offset + scaleOrBias), 0)
            }
        }
    }

    private func littleEndianUInt64(_ data: Data, at offset: Int) -> UInt64 {
        (0..<8).reduce(UInt64(0)) { $0 | UInt64(data[offset + $1]) << UInt64($1 * 8) }
    }

    private func littleEndianUInt32(_ data: Data, at offset: Int) -> UInt32 {
        (0..<4).reduce(UInt32(0)) { $0 | UInt32(data[offset + $1]) << UInt32($1 * 8) }
    }
}
