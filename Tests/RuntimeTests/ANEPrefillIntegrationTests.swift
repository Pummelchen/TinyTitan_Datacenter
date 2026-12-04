import XCTest
import Core
import Package
import Packer
@testable import Runtime

final class ANEPrefillIntegrationTests: XCTestCase {
    func testHCWriteReadRouterBatchMatchesMetalOnQualifiedStages() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
              let artifactsPath = environment["TTDD_ANE_TEST_ARTIFACTS"]
        else { throw XCTSkip("real ANE package paths were not supplied") }
        let packageRoot = URL(fileURLWithPath: packagePath, isDirectory: true)
        let package = try PackageLoader.loadVerifiedNodePackage(root: packageRoot)
        let backend = try DistributedBackend(package: package)
        let layer = 3
        let wide = 4 * 2560
        let residuals: [[Float16]] = (0..<2).map { token in
            (0..<wide).map { index in Float16((index % 97) - 48) * Float16(token + 1) / 128 }
        }
        let normalized: [[Float]] = (0..<2).map { token in
            (0..<wide).map { index in Float((index % 89) - 44) * Float(token + 1) / 256 }
        }
        let blockOutputs: [[Float]] = (0..<2).map { token in
            (0..<2560).map { index in Float((index % 83) - 41) * Float(token + 1) / 512 }
        }
        let expected = try backend.hcWriteReadRouterBatch(
            layer: layer,
            residuals: residuals,
            attnNormalized: normalized,
            attnBlockOutputs: blockOutputs
        )
        let digest = try XCTUnwrap(package.manifest.clusterIdentity.nodePackageDigests[package.manifest.node]?.hex)
        let registry = try await ANEPrefillArtifactIndex.load(
            ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: artifactsPath, isDirectory: true),
                rank: Int(package.manifest.rank.rawValue),
                packageDigest: digest
            ),
            layers: [0, 3]
        )
        XCTAssertEqual(registry.count, 15)
        XCTAssertNotNil(registry.partition(layer: 3, stage: .hcMLPUp))
        XCTAssertEqual(registry.partition(layer: 3, stage: .hcMLPUp)?.descriptor.batchSize, 8)
        XCTAssertEqual(registry.partition(layer: 3, stage: .hcMLPUp)?.descriptor.inputCols, 4096)
        XCTAssertEqual(registry.partition(layer: 3, stage: .moeRouterGate)?.descriptor.inputCols, 5120)
        backend.anePrefillRegistry = registry
        XCTAssertNoThrow(try backend.anePartition(layer: 3, stage: .hcMLPUp, chunkWidth: 2))
        backend.anePrefillActive = false
        let inactive = try backend.hcWriteReadRouterBatch(
            layer: layer,
            residuals: residuals,
            attnNormalized: normalized,
            attnBlockOutputs: blockOutputs
        )
        for index in 0..<2 {
            XCTAssertEqual(inactive[index].0, expected[index].0)
            XCTAssertEqual(inactive[index].1.input, expected[index].1.input)
            XCTAssertEqual(inactive[index].1.normalized, expected[index].1.normalized)
            XCTAssertEqual(inactive[index].2, expected[index].2)
        }

        backend.anePrefillActive = true
        let actual = try backend.hcWriteReadRouterBatch(
            layer: layer,
            residuals: residuals,
            attnNormalized: normalized,
            attnBlockOutputs: blockOutputs
        )
        let tolerance = ReferenceTolerance.fp16
        for index in 0..<2 {
            XCTAssertEqual(actual[index].0, expected[index].0)
            XCTAssertEqual(actual[index].1.normalized, expected[index].1.normalized)
            for (observed, wanted) in zip(actual[index].1.input, expected[index].1.input) {
                let delta = abs(observed - wanted)
                XCTAssertLessThanOrEqual(
                    delta,
                    tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                    "HC input mismatch at \(index)"
                )
            }
            for (observed, wanted) in zip(actual[index].2, expected[index].2) {
                let delta = abs(observed - wanted)
                XCTAssertLessThanOrEqual(
                    delta,
                    tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                    "router logit mismatch at \(index)"
                )
            }
        }
    }

    func testGDNAuxiliaryArtifactsLoadStrictly() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
              let artifactsPath = environment["TTDD_ANE_TEST_GDN_AUX"]
        else { throw XCTSkip("GDN auxiliary artifact paths were not supplied") }
        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let digest = try XCTUnwrap(package.manifest.clusterIdentity.nodePackageDigests[package.manifest.node]?.hex)
        let registry = try await ANEPrefillArtifactIndex.load(
            ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: artifactsPath, isDirectory: true),
                rank: Int(package.manifest.rank.rawValue),
                packageDigest: digest
            ),
            layers: [0]
        )
        XCTAssertEqual(registry.count, 2)
        for stage in [ANEPrefillStage.gdnInProjA, .gdnInProjB] {
            let partition = try XCTUnwrap(registry.partition(layer: 0, stage: stage))
            XCTAssertEqual(partition.descriptor.batchSize, 8)
            XCTAssertEqual(partition.descriptor.inputCols, 5120)
            XCTAssertEqual(partition.descriptor.outputRows, 12)
            XCTAssertEqual(partition.operationNames, ["ios16.linear"])
        }
    }
}
