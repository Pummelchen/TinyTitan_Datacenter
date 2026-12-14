import Foundation
import XCTest
import Core
import Package
@testable import Packer

final class V3PackerDriverTests: XCTestCase {
    func testPackRoundTripsEveryFixtureComponentAndIsCanonical() throws {
        let source = try makePackFixture()
        defer { try? FileManager.default.removeItem(at: source.root) }
        let firstRoot = temporaryURL("first")
        let secondRoot = temporaryURL("second")
        defer {
            try? FileManager.default.removeItem(at: firstRoot)
            try? FileManager.default.removeItem(at: secondRoot)
        }

        let first = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: firstRoot)
        let second = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: secondRoot)

        XCTAssertEqual(first.map(\.manifest.rank.rawValue), [0, 1, 2, 3])
        XCTAssertEqual(first.map(\.manifest), second.map(\.manifest))
        XCTAssertEqual(first.map(\.receipt), second.map(\.receipt))
        try NodePackageManifest.validateCluster(first.map(\.manifest))
        for package in first {
            XCTAssertEqual(package.receipt.sourceDigest.hex, source.manifestDigest)
            for placement in package.manifest.placements {
                XCTAssertEqual(placement.payloadRange.offset % 16_384, 0)
                XCTAssertEqual(placement.payloadRange.length % 16_384, 0)
            }
        }
        let files = Set(first.flatMap { $0.manifest.placements.map(\.payloadPath.rawValue) })
        XCTAssertEqual(
            files,
            Set([
                "payloads/dense.bin", "payloads/embed_tokens.bin",
                "payloads/routed_experts.bin", "payloads/ple_ngram.bin"
            ]))
        try assertRoundTrip(source: source, packages: first)
    }

    func testPackFailureLeavesOnlyStagingAndNeverOverwritesFinalPackage() throws {
        enum Stop: Error { case requested }
        let source = try makePackFixture()
        defer { try? FileManager.default.removeItem(at: source.root) }
        let output = temporaryURL("atomic")
        defer { try? FileManager.default.removeItem(at: output) }

        XCTAssertThrowsError(
            try V3Packer.pack(
                sourceDirectory: source.root,
                outputRootDirectory: output,
                progress: { progress in
                    if progress.stage == "routedExperts" { throw Stop.requested }
                }
            ))
        XCTAssertEqual(
            (0..<4).filter { FileManager.default.fileExists(atPath: output.appendingPathComponent("node\($0 + 1)").path) }.count, 0)
        let staging = try FileManager.default.contentsOfDirectory(atPath: output.path).filter { $0.contains(".staging-") }
        XCTAssertEqual(staging.count, 4)
        for name in staging {
            XCTAssertFalse(
                FileManager.default.fileExists(atPath: output.appendingPathComponent(name).appendingPathComponent("manifest.json").path))
        }

        let packages = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output)
        let manifest = try Data(contentsOf: output.appendingPathComponent("node1/manifest.json"))
        XCTAssertThrowsError(try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output))
        XCTAssertEqual(try Data(contentsOf: output.appendingPathComponent("node1/manifest.json")), manifest)
        XCTAssertEqual(packages.count, 4)
    }

    func testPostPublicationVerificationFailureRollsBackEveryFinalRoot() throws {
        enum Stop: Error { case requested }
        let source = try makePackFixture(includeMTP: false)
        defer { try? FileManager.default.removeItem(at: source.root) }
        let output = temporaryURL("post-publication")
        defer { try? FileManager.default.removeItem(at: output) }

        XCTAssertThrowsError(
            try V3Packer.pack(
                sourceDirectory: source.root,
                outputRootDirectory: output,
                progress: { progress in
                    if progress.stage == "postPublicationVerification" { throw Stop.requested }
                }
            ))
        for node in 1...4 {
            XCTAssertFalse(FileManager.default.fileExists(atPath: output.appendingPathComponent("node\(node)").path))
        }
        let staging = try FileManager.default.contentsOfDirectory(atPath: output.path).filter { $0.contains(".staging-") }
        XCTAssertEqual(staging.count, 4)

        let retry = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output)
        XCTAssertEqual(retry.count, 4)
    }

    func testPackWithoutMTPRecordsAbsentAndDoesNotClaimPhaseB2Readiness() throws {
        let source = try makePackFixture(includeMTP: false)
        defer { try? FileManager.default.removeItem(at: source.root) }
        let output = temporaryURL("without-mtp")
        defer { try? FileManager.default.removeItem(at: output) }

        let packages = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output)
        for package in packages {
            let data = try Data(contentsOf: package.root.appendingPathComponent("capabilities.json"))
            let capabilities = try JSONDecoder().decode(V3PackageCapabilities.self, from: data)
            XCTAssertEqual(capabilities.mtpStatus, .absentUnavailable)
            XCTAssertFalse(capabilities.phaseAUsesMTP)
            XCTAssertFalse(capabilities.phaseB2Ready)
            XCTAssertFalse(package.manifest.placements.contains { $0.tensor.rawValue.contains("mtp") })
        }
    }

    func testLoaderRejectsEqualSizeRangeSwapAndTensorRemapping() throws {
        let source = try makePackFixture(includeMTP: false)
        defer { try? FileManager.default.removeItem(at: source.root) }
        let output = temporaryURL("manifest-remap")
        defer { try? FileManager.default.removeItem(at: output) }
        let package = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output)[0]
        let manifestURL = package.root.appendingPathComponent("manifest.json")
        let originalData = try Data(contentsOf: manifestURL)
        let manifest = package.manifest
        let candidates = manifest.placements.enumerated().filter {
            $0.element.tensor.rawValue.hasPrefix("metadata:") && $0.element.payloadRange.length == 16_384
        }
        let first = try XCTUnwrap(candidates.first)
        let second = try XCTUnwrap(candidates.dropFirst().first)

        var rangeSwapped = manifest.placements
        rangeSwapped[first.offset] = try replacing(rangeSwapped[first.offset], payloadRange: second.element.payloadRange)
        rangeSwapped[second.offset] = try replacing(rangeSwapped[second.offset], payloadRange: first.element.payloadRange)
        try write(manifest, placements: rangeSwapped, to: manifestURL)
        XCTAssertThrowsError(try PackageLoader.loadVerifiedNodePackage(root: package.root))

        try originalData.write(to: manifestURL)
        var tensorSwapped = manifest.placements
        tensorSwapped[first.offset] = try replacing(tensorSwapped[first.offset], tensor: second.element.tensor)
        tensorSwapped[second.offset] = try replacing(tensorSwapped[second.offset], tensor: first.element.tensor)
        try write(manifest, placements: tensorSwapped, to: manifestURL)
        XCTAssertThrowsError(try PackageLoader.loadVerifiedNodePackage(root: package.root))
    }

    func testCapabilityMetadataTamperingFailsStrictVerification() throws {
        let source = try makePackFixture(includeMTP: false)
        defer { try? FileManager.default.removeItem(at: source.root) }
        let output = temporaryURL("capability-tamper")
        defer { try? FileManager.default.removeItem(at: output) }
        let packages = try V3Packer.pack(sourceDirectory: source.root, outputRootDirectory: output)
        var data = try Data(contentsOf: packages[0].root.appendingPathComponent("capabilities.json"))
        data.append(0x20)
        try data.write(to: packages[0].root.appendingPathComponent("capabilities.json"))

        XCTAssertThrowsError(try PackageLoader.loadVerifiedNodePackage(root: packages[0].root))
    }

    func testPackRefusesUnverifiedSourceBeforeCreatingPackages() throws {
        let root = temporaryURL("unverified-source")
        _ = try SSDAITestFixture.make(root: root, includeMTP: true, writeReceipt: false)
        defer { try? FileManager.default.removeItem(at: root) }
        let output = temporaryURL("unverified-output")
        defer { try? FileManager.default.removeItem(at: output) }

        XCTAssertThrowsError(try V3Packer.pack(sourceDirectory: root, outputRootDirectory: output))
        XCTAssertFalse(FileManager.default.fileExists(atPath: output.path))
    }

    private func makePackFixture(includeMTP: Bool = true) throws -> SSDAITestFixture {
        try SSDAITestFixture.packFixture(root: temporaryURL("source"), includeMTP: includeMTP)
    }

    private func assertRoundTrip(source: SSDAITestFixture, packages: [VerifiedNodePackage]) throws {
        let reader = try SSDAIReader(rootDirectory: source.root)
        for tensor in source.resident {
            if tensor.name.contains(".shared_expert.") { continue }
            if tensor.dtype == 0 {
                XCTAssertEqual(try reconstructQ8(tensor, packages: packages), tensor.payload, tensor.name)
                XCTAssertEqual(try reconstructQ8Companion(tensor, companion: \.scales, packages: packages), tensor.scales, tensor.name)
                XCTAssertEqual(try reconstructQ8Companion(tensor, companion: \.biases, packages: packages), tensor.biases, tensor.name)
            } else {
                XCTAssertEqual(try reconstructRaw(tensor, packages: packages), tensor.payload, tensor.name)
            }
        }

        for (name, bits) in [("gate", 4), ("up", 4), ("down", 4)] {
            let records = try packages.map { try readFirst(tensor: "routed.layer.0.expert.0", package: $0) }
            let rebuilt = try TilePacker.reconstructWholeExpert(layer: 0, expert: 0, rankRecords: records)
            let whole = bits == 4 ? rebuilt.gateTiles : rebuilt.gateTiles
            let selected = name == "gate" ? whole : (name == "up" ? rebuilt.upTiles : rebuilt.downTiles)
            let unpacked = unpackInline(
                selected, rows: name == "down" ? 2_560 : 640, columns: name == "down" ? 640 : 2_560, tileBytes: 36, packedBytes: 32)
            XCTAssertEqual(unpacked.weights, source.expertBytes["0.0.\(name)"])
            XCTAssertEqual(unpacked.scales, source.expertBytes["0.0.\(name)_scales"])
            XCTAssertEqual(unpacked.biases, source.expertBytes["0.0.\(name)_biases"])
        }
        let sharedRecords = try packages.map { try readFirst(tensor: "shared.layer.0", package: $0) }
        let shared = try TilePacker.reconstructSharedExpert(layer: 0, rankRecords: sharedRecords)
        for (name, tiles) in [("gate_proj", shared.gateTiles), ("up_proj", shared.upTiles), ("down_proj", shared.downTiles)] {
            let sourceName = "model.language_model.layers.0.mlp.shared_expert.\(name).weight"
            let sourceTensor = try XCTUnwrap(source.resident.first { $0.name == sourceName })
            let unpacked = unpackInline(
                tiles, rows: Int(sourceTensor.shape[0]), columns: Int(sourceTensor.shape[1]), tileBytes: 68, packedBytes: 64)
            XCTAssertEqual(unpacked.weights, sourceTensor.payload)
            XCTAssertEqual(unpacked.scales, sourceTensor.scales)
            XCTAssertEqual(unpacked.biases, sourceTensor.biases)
        }

        let ngramPlacements = try authoritativePlacements(tensor: "ngram_table", packages: packages)
        var ngram = Data()
        for (package, placement) in try ngramPlacements.sorted(by: {
            try XCTUnwrap($0.1.logicalRange).offset < XCTUnwrap($1.1.logicalRange).offset
        }) {
            let count = Int(try XCTUnwrap(placement.logicalRange).length) * reader.pleConstants.pleHeadDim * 2
            ngram.append(try read(placement: placement, package: package).prefix(count))
        }
        XCTAssertEqual(ngram, try Data(contentsOf: source.root.appendingPathComponent("ngram_table.bin")))

        for path in [
            "ple_constants.json", "tokenizer/tokenizer.json", "tokenizer/tokenizer_config.json", "tokenizer/config.json",
            "tokenizer/chat_template.jinja"
        ] {
            let (_, placement) = try XCTUnwrap(authoritativePlacements(tensor: "metadata:\(path)", packages: packages).first)
            let expected = try Data(contentsOf: source.root.appendingPathComponent(path))
            XCTAssertEqual(try read(placement: placement, package: packages[0]).prefix(expected.count), expected)
        }
    }

    private func reconstructQ8(_ source: SSDAITestTensor, packages: [VerifiedNodePackage]) throws -> Data {
        try reconstructQ8Companion(source, companion: \.payload, packages: packages)
    }

    private func reconstructQ8Companion(
        _ source: SSDAITestTensor,
        companion: KeyPath<SSDAITestTensor, Data>,
        packages: [VerifiedNodePackage]
    ) throws -> Data {
        let rows = Int(source.shape[0])
        let columns = Int(source.shape[1])
        var result = Data(count: source[keyPath: companion].count)
        for (package, placement) in try authoritativePlacements(tensor: source.name, packages: packages) {
            let range = placement.logicalRange
            let shardRows = range.map { Int($0.length) } ?? rows
            let data = try read(placement: placement, package: package)
            let unpacked = unpackInline(data, rows: shardRows, columns: columns, tileBytes: 68, packedBytes: 64)
            let part: Data
            let unit: Int
            switch companion {
            case \.payload:
                part = unpacked.weights
                unit = columns
            case \.scales:
                part = unpacked.scales
                unit = columns / 64 * 2
            default:
                part = unpacked.biases
                unit = columns / 64 * 2
            }
            let start = Int(range?.offset ?? 0) * unit
            result.replaceSubrange(start..<(start + part.count), with: part)
        }
        return result
    }

    private func reconstructRaw(_ source: SSDAITestTensor, packages: [VerifiedNodePackage]) throws -> Data {
        let (package, placement) = try XCTUnwrap(authoritativePlacements(tensor: source.name, packages: packages).first)
        return try read(placement: placement, package: package).prefix(source.payload.count)
    }

    private func authoritativePlacements(
        tensor: String,
        packages: [VerifiedNodePackage]
    ) throws -> [(VerifiedNodePackage, TensorPlacement)] {
        packages.flatMap { package in
            package.manifest.placements.filter {
                $0.tensor.rawValue == tensor && $0.authoritativeOwner == package.manifest.rank
            }.map { (package, $0) }
        }
    }

    private func readFirst(tensor: String, package: VerifiedNodePackage) throws -> Data {
        let placement = try XCTUnwrap(package.manifest.placements.first { $0.tensor.rawValue == tensor })
        return try read(placement: placement, package: package)
    }

    private func read(placement: TensorPlacement, package: VerifiedNodePackage) throws -> Data {
        let url = try XCTUnwrap(package.resolvedPayloads[placement.payloadPath])
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: placement.payloadRange.offset)
        return try XCTUnwrap(try handle.read(upToCount: Int(placement.payloadRange.length)))
    }

    private func unpackInline(
        _ data: Data,
        rows: Int,
        columns: Int,
        tileBytes: Int,
        packedBytes: Int
    ) -> (weights: Data, scales: Data, biases: Data) {
        let groups = columns / 64
        var weights = Data()
        var scales = Data()
        var biases = Data()
        for index in 0..<(rows * groups) {
            let offset = index * tileBytes
            weights.append(data[offset..<(offset + packedBytes)])
            scales.append(data[(offset + packedBytes)..<(offset + packedBytes + 2)])
            biases.append(data[(offset + packedBytes + 2)..<(offset + packedBytes + 4)])
        }
        return (weights, scales, biases)
    }

    private func replacing(
        _ placement: TensorPlacement,
        tensor: TensorID? = nil,
        payloadRange: ByteRange? = nil
    ) throws -> TensorPlacement {
        try TensorPlacement(
            tensor: tensor ?? placement.tensor,
            shape: placement.shape,
            logicalRange: placement.logicalRange,
            payloadPath: placement.payloadPath,
            payloadRange: payloadRange ?? placement.payloadRange,
            authoritativeOwner: placement.authoritativeOwner,
            physicalReplicas: placement.physicalReplicas,
            consumers: placement.consumers
        )
    }

    private func write(
        _ manifest: NodePackageManifest,
        placements: [TensorPlacement],
        to url: URL
    ) throws {
        let mutated = try NodePackageManifest(
            formatVersion: manifest.formatVersion,
            node: manifest.node,
            rank: manifest.rank,
            clusterIdentity: manifest.clusterIdentity,
            verificationState: manifest.verificationState,
            placements: placements
        )
        try mutated.canonicalEncoding().write(to: url)
    }

    private func temporaryURL(_ label: String) -> URL {
        FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-pack-\(label)-\(UUID().uuidString)", isDirectory: true)
    }
}
