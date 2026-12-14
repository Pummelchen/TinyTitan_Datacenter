import Foundation
import XCTest
import Core
import Package
@testable import Packer

final class MTPOverlayTests: XCTestCase {
    func testPackIsCanonicalMTPOnlyAndRoundTripsEveryOriginalTensor() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        let originalMTP = try Data(contentsOf: test.mtp.url)
        let originalBase = try directoryContents(test.basePackages)

        let first = try pack(test)
        let firstFiles = try directoryContents(test.output)
        try FileManager.default.removeItem(at: test.output)
        let second = try pack(test)

        XCTAssertEqual(first.map(\.manifest), second.map(\.manifest))
        XCTAssertEqual(first.map(\.receipt), second.map(\.receipt))
        let secondFiles = try directoryContents(test.output)
        XCTAssertEqual(Set(secondFiles.keys), Set(firstFiles.keys))
        for path in firstFiles.keys.sorted() {
            XCTAssertEqual(secondFiles[path], firstFiles[path], path)
        }
        XCTAssertEqual(try Data(contentsOf: test.mtp.url), originalMTP)
        XCTAssertEqual(try directoryContents(test.basePackages), originalBase)
        let base = try MTPOverlayPacker.loadBasePackages(root: test.basePackages)
        for (index, overlay) in first.enumerated() {
            XCTAssertEqual(overlay.manifest.rank.rawValue, UInt8(index))
            XCTAssertEqual(overlay.manifest.placements.count, 31)
            XCTAssertEqual(overlay.manifest.clusterIdentity.baseClusterIdentity, base[0].manifest.clusterIdentity)
            XCTAssertEqual(overlay.manifest.clusterIdentity.mtpSourceDigest, test.mtp.digest)
            XCTAssertEqual(overlay.manifest.capabilities.mtpStatus, .presentPacked)
            XCTAssertFalse(overlay.manifest.capabilities.phaseAUsesMTP)
            XCTAssertFalse(overlay.manifest.capabilities.phaseB2Ready)
            XCTAssertEqual(Set(overlay.manifest.placements.map(\.payloadPath.rawValue)), ["payloads/mtp.bin"])
            XCTAssertEqual(Set(overlay.receipt.fileDigests.keys.map(\.rawValue)), ["payloads/mtp.bin", "capabilities.json"])
            XCTAssertFalse(overlay.manifest.placements.contains { !$0.tensor.rawValue.hasPrefix("mtp.") })
            XCTAssertLessThan(overlay.byteSize, 600 * 1024)
            _ = try PackageLoader.loadVerifiedMTPOverlay(
                root: overlay.root, basePackages: base, clusterManifests: first.map(\.manifest)
            )
            for tensor in test.mtp.tensors {
                let placement = try XCTUnwrap(overlay.manifest.placements.first { $0.tensor.rawValue == tensor.name })
                XCTAssertEqual(placement.shape.dimensions, tensor.shape.map(UInt64.init))
                XCTAssertNil(placement.logicalRange)
                XCTAssertEqual(placement.authoritativeOwner, Rank(rawValue: 0))
                XCTAssertEqual(placement.physicalReplicas, [Rank.one, Rank.two, Rank.three])
                let data = try read(
                    overlay.root.appendingPathComponent(placement.payloadPath.rawValue),
                    offset: placement.payloadRange.offset,
                    length: UInt64(tensor.payload.count)
                )
                XCTAssertEqual(data, tensor.payload, tensor.name)
            }
        }
    }

    func testStrictVerificationRejectsWrongBaseAndIncompleteOrDuplicateClusters() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        let overlays = try pack(test)
        let base = try MTPOverlayPacker.loadBasePackages(root: test.basePackages)

        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: base, clusterManifests: Array(overlays.map(\.manifest).dropLast())
            ))
        var duplicate = overlays.map(\.manifest)
        duplicate[3] = duplicate[2]
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: base, clusterManifests: duplicate
            ))

        let otherSource = test.root.appendingPathComponent("other-source")
        _ = try SSDAITestFixture.packFixture(
            root: otherSource,
            extraResident: [
                .bf16(name: "different.weight", shape: [1], seed: 99)
            ])
        let otherBaseRoot = test.root.appendingPathComponent("other-base")
        _ = try V3Packer.pack(sourceDirectory: otherSource, outputRootDirectory: otherBaseRoot)
        let otherBase = try MTPOverlayPacker.loadBasePackages(root: otherBaseRoot)
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: otherBase, clusterManifests: overlays.map(\.manifest)
            ))
    }

    func testStrictVerificationRejectsDuplicateTensorSymlinkAndHashMismatch() throws {
        let test = try makeCase()
        defer { test.cleanup() }
        let overlays = try pack(test)
        let base = try MTPOverlayPacker.loadBasePackages(root: test.basePackages)
        let manifests = overlays.map(\.manifest)

        let payload = overlays[0].root.appendingPathComponent("payloads/mtp.bin")
        let original = try Data(contentsOf: payload)
        var corrupt = original
        corrupt[0] ^= 1
        try corrupt.write(to: payload)
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: base, clusterManifests: manifests
            ))
        try original.write(to: payload)

        let outside = test.root.appendingPathComponent("outside.bin")
        try original.write(to: outside)
        try FileManager.default.removeItem(at: payload)
        try FileManager.default.createSymbolicLink(at: payload, withDestinationURL: outside)
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: base, clusterManifests: manifests
            ))
        try FileManager.default.removeItem(at: payload)
        try original.write(to: payload)

        try writeTamperedManifest(overlays[0].manifest, to: overlays[0].root)
        XCTAssertThrowsError(
            try PackageLoader.loadVerifiedMTPOverlay(
                root: overlays[0].root, basePackages: base, clusterManifests: manifests
            ))
    }

    private struct Case {
        let root: URL
        let basePackages: URL
        let mtp: MTPTestFixture
        let output: URL
        let configuration: MTPIntegrationConfiguration
        func cleanup() { try? FileManager.default.removeItem(at: root) }
    }

    private func makeCase() throws -> Case {
        let root = FileManager.default.temporaryDirectory.appendingPathComponent("ttdd-overlay-\(UUID().uuidString)")
        let source = root.appendingPathComponent("source")
        _ = try SSDAITestFixture.packFixture(root: source)
        let basePackages = root.appendingPathComponent("base")
        _ = try V3Packer.pack(sourceDirectory: source, outputRootDirectory: basePackages)
        let mtp = try MTPTestFixture.make(url: root.appendingPathComponent("mtp.safetensors"))
        return Case(
            root: root, basePackages: basePackages, mtp: mtp,
            output: root.appendingPathComponent("overlays"),
            configuration: MTPTestFixture.configuration(digest: mtp.digest)
        )
    }

    private func pack(_ test: Case) throws -> [VerifiedMTPOverlay] {
        try MTPOverlayPacker.pack(
            basePackagesDirectory: test.basePackages, mtpFile: test.mtp.url,
            outputRootDirectory: test.output, configuration: test.configuration
        )
    }

    private func directoryContents(_ root: URL) throws -> [String: Data] {
        let enumerator = try XCTUnwrap(FileManager.default.enumerator(at: root, includingPropertiesForKeys: nil))
        var result: [String: Data] = [:]
        for case let url as URL in enumerator {
            var directory: ObjCBool = false
            if FileManager.default.fileExists(atPath: url.path, isDirectory: &directory), !directory.boolValue {
                let path = url.standardizedFileURL.path.replacingOccurrences(of: root.standardizedFileURL.path + "/", with: "")
                result[path] = try Data(contentsOf: url)
            }
        }
        return result
    }

    private func read(_ url: URL, offset: UInt64, length: UInt64) throws -> Data {
        let handle = try FileHandle(forReadingFrom: url)
        defer { try? handle.close() }
        try handle.seek(toOffset: offset)
        return try handle.read(upToCount: Int(length)) ?? Data()
    }

    private func writeTamperedManifest(_ manifest: MTPOverlayManifest, to root: URL) throws {
        var object = try XCTUnwrap(JSONSerialization.jsonObject(with: manifest.canonicalEncoding()) as? [String: Any])
        var placements = try XCTUnwrap(object["placements"] as? [[String: Any]])
        placements.append(placements[0])
        object["placements"] = placements
        try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
            .write(to: root.appendingPathComponent("manifest.json"))
    }
}
