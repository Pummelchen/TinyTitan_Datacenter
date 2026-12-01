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

    func testImportedSourceInventoryIsCompleteAndChecksummed() throws {
        let vendor = repositoryRoot.appending(path: "Vendor/TB4Net", directoryHint: .isDirectory)
        let required = [
            "README.md", "c99/tb4_ring_router.h", "c99/tb4_bulk.c",
            "c99/wt-tb4-collective.c", "swift/WebTransportTB4BulkShim.c",
            "swift/WebTransportTB4RingTopology.swift", "PROVENANCE.json",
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
            guard path != "PROVENANCE.json" else { continue }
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
        }
    }

    func testManifestExposesNativeTB4NetTargets() throws {
        let manifest = try String(
            contentsOf: repositoryRoot.appending(path: "Package.swift"), encoding: .utf8
        )
        XCTAssertTrue(manifest.contains(#".target(name: "TB4NetC""#))
        XCTAssertTrue(manifest.contains(#".target(name: "TB4Net""#))
        XCTAssertTrue(manifest.contains(#"dependencies: ["TB4NetC", "Transport"]"#))
    }
}
