import XCTest
import Package
import Packer
@testable import Runtime

final class ANESharedExpertIntegrationTests: XCTestCase {
    func testLayerZeroSharedGateAndUpMatchMetalAndFailClosedWithoutPartitions() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
            let artifactsPath = environment["TTDD_ANE_TEST_ARTIFACTS"]
        else { throw XCTSkip("real ANE package paths were not supplied") }

        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let digest = try XCTUnwrap(
            package.manifest.clusterIdentity.nodePackageDigests[package.manifest.node]?.hex
        )
        let registry = try await ANEPrefillArtifactIndex.load(
            ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: artifactsPath, isDirectory: true),
                rank: Int(package.manifest.rank.rawValue),
                packageDigest: digest
            ),
            layers: [0, 3]
        )
        XCTAssertEqual(
            registry.partition(layer: 0, stage: .moeSharedGate)?.descriptor.outputRows, 1
        )
        let sharedSlice = try SlicedExpertLayout().sharedSlice(
            layer: 0, rank: package.manifest.rank
        )
        XCTAssertEqual(
            registry.partition(layer: 0, stage: .moeSharedGateProj)?.descriptor.outputRows,
            Int(sharedSlice.channelCount)
        )
        XCTAssertNil(registry.partition(layer: 0, stage: .moeSharedDown))

        let backend = try DistributedBackend(package: package)
        backend.anePrefillRegistry = registry
        backend.anePrefillActive = false
        XCTAssertEqual(
            registry.partition(layer: 0, stage: .moeSharedUp)?.descriptor.outputRows,
            Int(sharedSlice.channelCount)
        )
        let inputs: [[Float]] = (0..<2).map { token in
            (0..<2560).map { index in
                Float((index % 101) - 50) * Float(token + 1) / 512
            }
        }

        let expected = try backend.sharedBatchPartial(
            layer: 0, inputs: inputs, sharedSlice: sharedSlice
        )

        backend.anePrefillRegistry = ANEPrefillRegistry()
        backend.anePrefillActive = true
        XCTAssertThrowsError(
            try backend.sharedBatchPartial(layer: 0, inputs: inputs, sharedSlice: sharedSlice)
        ) { error in
            XCTAssertEqual(
                error as? DistributedBackendError,
                .anePartitionMissing(layer: 0, stage: ANEPrefillStage.moeSharedGate.rawValue)
            )
        }

        backend.anePrefillRegistry = registry
        XCTAssertNil(try backend.anePartition(layer: 0, stage: .moeSharedDown, chunkWidth: inputs.count))
        let actual = try backend.sharedBatchPartial(
            layer: 0, inputs: inputs, sharedSlice: sharedSlice
        )
        assertClose(actual, expected)

        let gateOnlyRegistry = ANEPrefillRegistry()
        gateOnlyRegistry.register(try XCTUnwrap(registry.partition(layer: 0, stage: .moeSharedGate)))
        backend.anePrefillRegistry = gateOnlyRegistry
        XCTAssertThrowsError(
            try backend.sharedBatchPartial(layer: 0, inputs: inputs, sharedSlice: sharedSlice)
        ) { error in
            XCTAssertEqual(
                error as? DistributedBackendError,
                .anePartitionMissing(layer: 0, stage: ANEPrefillStage.moeSharedUp.rawValue)
            )
        }

        let gateAndUpRegistry = ANEPrefillRegistry()
        gateAndUpRegistry.register(try XCTUnwrap(registry.partition(layer: 0, stage: .moeSharedGate)))
        gateAndUpRegistry.register(try XCTUnwrap(registry.partition(layer: 0, stage: .moeSharedUp)))
        backend.anePrefillRegistry = gateAndUpRegistry
        XCTAssertThrowsError(
            try backend.sharedBatchPartial(layer: 0, inputs: inputs, sharedSlice: sharedSlice)
        ) { error in
            XCTAssertEqual(
                error as? DistributedBackendError,
                .anePartitionMissing(
                    layer: 0, stage: ANEPrefillStage.moeSharedGateProj.rawValue)
            )
        }
    }

    private func assertClose(
        _ actual: [[Float]], _ expected: [[Float]],
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, file: file, line: line)
        let tolerance = ReferenceTolerance.fp16
        for (token, (actualRow, expectedRow)) in zip(actual, expected).enumerated() {
            XCTAssertEqual(actualRow.count, expectedRow.count, file: file, line: line)
            for (index, (observed, wanted)) in zip(actualRow, expectedRow).enumerated() {
                let delta = abs(observed - wanted)
                XCTAssertLessThanOrEqual(
                    delta,
                    tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                    "mismatch at token \(token), column \(index): observed \(observed), expected \(wanted)",
                    file: file, line: line
                )
            }
        }
    }
}
