import CryptoKit
import Foundation
import XCTest

final class TB4NetImportTests: XCTestCase {
    private struct Provenance: Decodable {
        struct SourceFile: Decodable {
            let path: String
            let sha256: String
        }

        let upstreamRevision: String
        let files: [SourceFile]
    }

    private var repositoryRoot: URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
    }

    /// Source-inventory checks are meaningful only when the checked-out source tree
    /// sits at the compile-time #filePath. Node-side test bundles run without it.
    private func requireSourceCheckout() throws {
        guard
            FileManager.default.fileExists(
                atPath: repositoryRoot.appending(path: "Vendor/TB4Net").path
            )
        else {
            throw XCTSkip("source inventory requires the source checkout")
        }
    }

    func testImportedSourceInventoryIsCompleteAndChecksummed() throws {
        try requireSourceCheckout()
        let vendor = repositoryRoot.appending(path: "Vendor/TB4Net", directoryHint: .isDirectory)
        let required = [
            "README.md", "c99/tb4_ring_router.h", "c99/tb4_bulk.c",
            "c99/wt-tb4-collective.c", "swift/WebTransportTB4BulkShim.c",
            "swift/WebTransportTB4RingTopology.swift", "PROVENANCE.json"
        ]
        for path in required {
            XCTAssertTrue(FileManager.default.fileExists(atPath: vendor.appending(path: path).path), path)
        }
        let data = try Data(contentsOf: vendor.appending(path: "PROVENANCE.json"))
        let provenance = try JSONDecoder().decode(Provenance.self, from: data)
        XCTAssertEqual(provenance.upstreamRevision.count, 40)
        let expected = Set(provenance.files.map(\.path))
        let enumerator = FileManager.default.enumerator(
            at: vendor,
            includingPropertiesForKeys: [.isRegularFileKey]
        )
        var actual = Set<String>()
        guard let enumerator else {
            return XCTFail("Vendor directory is missing")
        }
        for case let url as URL in enumerator {
            let values = try url.resourceValues(forKeys: [.isRegularFileKey])
            guard values.isRegularFile == true else { continue }
            let path = url.path.replacingOccurrences(of: vendor.path + "/", with: "")
            guard path != "PROVENANCE.json", url.lastPathComponent != ".DS_Store" else { continue }
            actual.insert(path)
            XCTAssertFalse(url.pathExtension == "o", "Imported object file: \(path)")
            XCTAssertFalse(url.pathExtension == "a", "Imported static library: \(path)")
            XCTAssertFalse(url.pathExtension == "dylib", "Imported dynamic library: \(path)")
            XCTAssertFalse(path.hasPrefix("build/"), "Imported generated output: \(path)")
        }
        XCTAssertEqual(actual, expected)
        for file in provenance.files {
            XCTAssertEqual(file.sha256.count, 64, file.path)
            XCTAssertTrue(file.sha256.allSatisfy(\.isHexDigit), file.path)
            let bytes = try Data(contentsOf: vendor.appending(path: file.path))
            let digest = SHA256.hash(data: bytes).map { String(format: "%02x", $0) }.joined()
            XCTAssertEqual(digest, file.sha256.lowercased(), "PROVENANCE.json SHA-256 drift for \(file.path)")
        }
    }

    func testManifestExposesNativeTB4NetTargets() throws {
        try requireSourceCheckout()
        let manifest = try String(
            contentsOf: repositoryRoot.appending(path: "Package.swift"), encoding: .utf8
        )
        XCTAssertTrue(manifest.contains(#"name: "TB4NetC""#))
        XCTAssertTrue(manifest.contains(#".target(name: "TB4Net""#))
        XCTAssertTrue(manifest.contains(#"dependencies: ["TB4NetC", "Transport"]"#))
        XCTAssertTrue(manifest.contains(#"cSettings: [.unsafeFlags(["-O2"] + strictC99Flags)]"#))
    }
}
