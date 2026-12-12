import Core
import Foundation
import XCTest
@testable import Runtime

final class LZMESHSelectionTests: XCTestCase {
    private let packageRoot = URL(
        fileURLWithPath: "/Users/node1/Downloads/TTDD/models/qwen38-flash-next-hybrid",
        isDirectory: true)
    private let outsidePackageRoot = URL(fileURLWithPath: "/tmp/ttdd-package", isDirectory: true)
    private let home = URL(fileURLWithPath: "/Users/node1", isDirectory: true)

    private func resolve(_ env: [String: String], rank: UInt8 = 2) -> LZMESHSelection {
        LZMESHSelection.resolve(
            packageRoot: packageRoot,
            rank: Rank(rawValue: rank)!,
            env: env,
            home: home
        )
    }

    func testDefaultsToPrefillOnlyNodeSidecars() {
        let selection = resolve([:])
        XCTAssertTrue(selection.enabled)
        XCTAssertTrue(selection.prefillOnly)
        XCTAssertFalse(selection.explicitlyRequested)
        XCTAssertTrue(selection.compressedRoot.path.hasPrefix("/Users/node1/Downloads/TTDD/"))
        XCTAssertTrue(selection.compressedRoot.path.hasSuffix("lzmesh/rank2"))
        XCTAssertTrue(selection.rawRoot.path.hasPrefix("/Users/node1/Downloads/TTDD/"))
        XCTAssertTrue(selection.rawRoot.path.hasSuffix("lzmesh-raw/rank2"))
    }

    func testRankSelectsTheNodeSidecarDirectory() {
        XCTAssertTrue(resolve([:], rank: 0).compressedRoot.path.hasSuffix("lzmesh/rank0"))
        XCTAssertTrue(resolve([:], rank: 3).rawRoot.path.hasSuffix("lzmesh-raw/rank3"))
    }

    func testOptOutDisablesLZMESH() {
        let selection = resolve(["TTDD_EXPERT_LZMESH": "0"])
        XCTAssertFalse(selection.enabled)
        XCTAssertFalse(selection.explicitlyRequested)
    }

    func testPrefillOnlyCanBeDisabledForFullLZMESH() {
        let selection = resolve(["TTDD_LZMESH_PREFILL_ONLY": "0"])
        XCTAssertTrue(selection.enabled)
        XCTAssertFalse(selection.prefillOnly)
    }

    func testAPackageOutsideTheNodeRootGetsNoDefaultSidecar() {
        // A test fixture or an out-of-tree repack must not pair with the
        // production sidecar: it was not built for that package.
        let selection = LZMESHSelection.resolve(
            packageRoot: outsidePackageRoot, rank: Rank(rawValue: 0)!,
            env: [:], home: home)
        XCTAssertFalse(selection.enabled)
        XCTAssertFalse(selection.explicitlyRequested)
    }

    func testExplicitEnableStillWorksForAnOutOfTreePackage() {
        let selection = LZMESHSelection.resolve(
            packageRoot: outsidePackageRoot, rank: Rank(rawValue: 0)!,
            env: ["TTDD_EXPERT_LZMESH": "1"], home: home)
        XCTAssertTrue(selection.enabled)
        XCTAssertTrue(selection.explicitlyRequested)
        XCTAssertEqual(selection.compressedRoot.path, outsidePackageRoot.path)
    }

    func testExplicitEnableKeepsTheLegacyPackageRootAndIsStrict() {
        let selection = resolve(["TTDD_EXPERT_LZMESH": "1"])
        XCTAssertTrue(selection.enabled)
        XCTAssertTrue(selection.explicitlyRequested)
        XCTAssertEqual(selection.compressedRoot.path, packageRoot.path)
        XCTAssertEqual(selection.rawRoot.path, packageRoot.path)
    }

    func testExplicitDirectoriesOverrideTheDefaultsAndAreStrict() {
        let selection = resolve([
            "TTDD_LZMESH_DIR": "/tmp/compressed",
            "TTDD_LZMESH_RAW_DIR": "/tmp/raw",
        ])
        XCTAssertTrue(selection.explicitlyRequested)
        XCTAssertEqual(selection.compressedRoot.path, "/tmp/compressed")
        XCTAssertEqual(selection.rawRoot.path, "/tmp/raw")
    }
}
