import Foundation
import XCTest
@testable import TTDDPackage

final class PathContainmentTests: XCTestCase {
    private var tempRoot: URL!
    private var outsideDir: URL!

    override func setUpWithError() throws {
        let base = FileManager.default.temporaryDirectory
            .appendingPathComponent("ttdd-containment-\(UUID().uuidString)", isDirectory: true)
        tempRoot = base.appendingPathComponent("root", isDirectory: true)
        outsideDir = base.appendingPathComponent("outside", isDirectory: true)
        try FileManager.default.createDirectory(at: tempRoot, withIntermediateDirectories: true)
        try FileManager.default.createDirectory(at: outsideDir, withIntermediateDirectories: true)
    }

    override func tearDownWithError() throws {
        if let base = tempRoot?.deletingLastPathComponent() {
            try? FileManager.default.removeItem(at: base)
        }
    }

    func testResolvesContainedNestedRegularFile() throws {
        let dir = tempRoot.appendingPathComponent("payloads/layer0", isDirectory: true)
        try FileManager.default.createDirectory(at: dir, withIntermediateDirectories: true)
        let file = dir.appendingPathComponent("experts.bin")
        try Data([1, 2, 3, 4]).write(to: file)

        let rel = try PackagePath(rawValue: "payloads/layer0/experts.bin")
        let resolved = try PathContainment.resolveContainedFile(relativePath: rel, under: tempRoot)
        XCTAssertEqual(resolved.lastPathComponent, "experts.bin")
        XCTAssertTrue(resolved.path.hasSuffix("/payloads/layer0/experts.bin"))
    }

    func testRejectsSymlinkFileEscapingRoot() throws {
        let secret = outsideDir.appendingPathComponent("secret.bin")
        try Data([9, 9, 9]).write(to: secret)
        let link = tempRoot.appendingPathComponent("escape.bin")
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: secret)

        let rel = try PackagePath(rawValue: "escape.bin")
        XCTAssertThrowsError(try PathContainment.resolveContainedFile(relativePath: rel, under: tempRoot)) { error in
            guard case TTDDPackageError.symlinkNotAllowed = error else {
                return XCTFail("Expected symlinkNotAllowed, got \(error)")
            }
        }
    }

    func testRejectsSymlinkDirectoryComponentEvenInsideRoot() throws {
        let realDir = tempRoot.appendingPathComponent("real", isDirectory: true)
        try FileManager.default.createDirectory(at: realDir, withIntermediateDirectories: true)
        let file = realDir.appendingPathComponent("data.bin")
        try Data([1]).write(to: file)
        let dirLink = tempRoot.appendingPathComponent("alias")
        try FileManager.default.createSymbolicLink(at: dirLink, withDestinationURL: realDir)

        let rel = try PackagePath(rawValue: "alias/data.bin")
        XCTAssertThrowsError(try PathContainment.resolveContainedFile(relativePath: rel, under: tempRoot)) { error in
            guard case TTDDPackageError.symlinkNotAllowed = error else {
                return XCTFail("Expected symlinkNotAllowed, got \(error)")
            }
        }
    }

    func testRejectsMissingFileAndDirectoryLeaf() throws {
        let missing = try PackagePath(rawValue: "does-not-exist.bin")
        XCTAssertThrowsError(try PathContainment.resolveContainedFile(relativePath: missing, under: tempRoot))

        let subdir = tempRoot.appendingPathComponent("subdir", isDirectory: true)
        try FileManager.default.createDirectory(at: subdir, withIntermediateDirectories: true)
        let dirPath = try PackagePath(rawValue: "subdir")
        XCTAssertThrowsError(try PathContainment.resolveContainedFile(relativePath: dirPath, under: tempRoot)) { error in
            guard case TTDDPackageError.notRegularFile = error else {
                return XCTFail("Expected notRegularFile, got \(error)")
            }
        }
    }
}
