import XCTest
import Core
import Package
import Packer
@testable import Runtime

final class ANEPrefillIntegrationTests: XCTestCase {
    /// Opt-in physical test for the fused batch HC-up/router offload. Run with
    /// `TTDD_ANE_PREFILL_BATCH=1 TTDD_ANE_PREFILL_EXACT=0` and the package path;
    /// it compares the ANE offload against the all-Metal path for B=2 tokens.
    /// This validates the fused projection boundary before using it in serve.
    func testANEPrefillBatchRouterOffloadMatchesMetal() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TTDD_ANE_PREFILL_BATCH"] == "1",
            environment["TTDD_ANE_PREFILL_EXACT"] == "0",
            let packagePath = environment["TTDD_ANE_TEST_PACKAGE"]
        else {
            throw XCTSkip("set TTDD_ANE_TEST_PACKAGE and enable ANE batch offload")
        }
        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let backend = try DistributedBackend(package: package)
        XCTAssertTrue(backend.hasANEPrefillBatchRouter)
        let batchSize = Int(environment["TTDD_ANE_TEST_BATCH"] ?? "2") ?? 2
        XCTAssertTrue((1...64).contains(batchSize), "TTDD_ANE_TEST_BATCH must be 1...64")
        let requestedLayers = environment["TTDD_ANE_TEST_LAYERS"]?
            .split(separator: ",")
            .compactMap { Int($0) } ?? [0, 3]
        XCTAssertFalse(requestedLayers.isEmpty, "TTDD_ANE_TEST_LAYERS must not be empty")
        for layer in requestedLayers {
            let wide = 4 * 2560
            let residuals: [[Float16]] = (0..<batchSize).map { token in
                (0..<wide).map { index in Float16((index % 97) - 48) * Float16(token + 1) / 128 }
            }
            let normalized: [[Float]] = (0..<batchSize).map { token in
                (0..<wide).map { index in Float((index % 89) - 44) * Float(token + 1) / 256 }
            }
            let blockOutputs: [[Float]] = (0..<batchSize).map { token in
                (0..<2560).map { index in Float((index % 83) - 41) * Float(token + 1) / 512 }
            }
            backend.anePrefillActive = false
            let gpu = try backend.hcWriteReadRouterBatch(
                layer: layer,
                residuals: residuals,
                attnNormalized: normalized,
                attnBlockOutputs: blockOutputs
            )
            backend.anePrefillActive = true
            let ane = try backend.hcWriteReadRouterBatch(
                layer: layer,
                residuals: residuals,
                attnNormalized: normalized,
                attnBlockOutputs: blockOutputs
            )
            let tolerance = ReferenceTolerance.fp16
            XCTAssertEqual(ane.count, gpu.count)
            for token in 0..<batchSize {
                for (observed, wanted) in zip(ane[token].mlpRead.input, gpu[token].mlpRead.input) {
                    let delta = abs(observed - wanted)
                    XCTAssertLessThanOrEqual(
                        delta,
                        tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                        "batch HC input layer \(layer) token \(token)"
                    )
                }
                for (observed, wanted) in zip(ane[token].routerLogits, gpu[token].routerLogits) {
                    let delta = abs(observed - wanted)
                    XCTAssertLessThanOrEqual(
                        delta,
                        tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                        "batch router layer \(layer) token \(token)"
                    )
                }
            }
        }
    }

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
        XCTAssertEqual(registry.count, 16)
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

    func testGDNAttentionHCUpMatchesMetalForTwoStepsAndFailsClosedWithoutStateMutation() async throws {
        let (backend, registry) = try await makeAttentionBackend()
        let residuals = Self.residuals(tokenScale: 96)
        let initial = try backend.captureFullState()
        backend.anePrefillActive = false
        let expected = try (0..<2).map { position in
            try backend.hcReadAndGDN(layer: 0, position: position, residual: residuals[position])
        }
        let expectedState = try backend.captureFullState()

        try backend.restoreFullState(from: initial)
        backend.anePrefillRegistry = registry
        backend.anePrefillActive = false
        let inactive = try (0..<2).map { position in
            try backend.hcReadAndGDN(layer: 0, position: position, residual: residuals[position])
        }
        for step in 0..<2 { assertExact(inactive[step], expected[step], step: step) }
        XCTAssertEqual(try backend.captureFullState(), expectedState)

        try backend.restoreFullState(from: initial)
        let beforeFailure = try backend.captureFullState()
        let residualBefore = backend.floats(backend.state.wideResidual, count: 4 * 2560)
        let normalizedBefore = backend.floats(backend.state.normedWide, count: 4 * 2560)
        let hcOutBefore = backend.floats(backend.scratchHCOut, count: 2560)
        backend.anePrefillRegistry = ANEPrefillRegistry()
        backend.anePrefillActive = true
        XCTAssertThrowsError(try backend.hcReadAndGDN(layer: 0, position: 0, residual: residuals[0])) { error in
            XCTAssertEqual(
                error as? DistributedBackendError,
                .anePartitionMissing(layer: 0, stage: ANEPrefillStage.hcAttnUp.rawValue)
            )
        }
        XCTAssertEqual(try backend.captureFullState(), beforeFailure)
        XCTAssertEqual(backend.floats(backend.state.wideResidual, count: 4 * 2560), residualBefore)
        XCTAssertEqual(backend.floats(backend.state.normedWide, count: 4 * 2560), normalizedBefore)
        XCTAssertEqual(backend.floats(backend.scratchHCOut, count: 2560), hcOutBefore)
        XCTAssertEqual(backend.position(layer: 0, kind: .gdn), 0)

        try backend.restoreFullState(from: initial)
        backend.anePrefillRegistry = registry
        let actual = try (0..<2).map { position in
            try backend.hcReadAndGDN(layer: 0, position: position, residual: residuals[position])
        }
        for step in 0..<2 {
            XCTAssertEqual(actual[step].read.normalized, expected[step].read.normalized)
            assertClose(actual[step].read.input, expected[step].read.input, label: "GDN HC input step \(step)")
            assertClose(actual[step].localOutput, expected[step].localOutput, label: "GDN output step \(step)")
        }
    }

    /// Composed-negative record (2026-12-04, node4): substituting the ANE
    /// hcAttnUp into the Metal QSA path kept every discrete selection exact but
    /// drifted scores beyond the frozen `.qsaScore` tolerance (step 0 score
    /// 131.48254 vs 131.49539; absolute delta 0.0128479 against bound
    /// 0.0022558796). The owner chose the GDN-only attention hybrid, so QSA
    /// layers keep the complete fused Metal HC block and no ANE hcUp
    /// composition exists to qualify on this path.
    func testQSAAttentionHCUpIsMetalByOwnerDecision() throws {
        throw XCTSkip(
            "QSA attention hybrid rejected by owner decision (frozen qsaScore "
                + "tolerance); evidence: benchmark/results/2026-12-04/ane-attention-hybrid.json"
        )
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

    private func makeAttentionBackend() async throws -> (DistributedBackend, ANEPrefillRegistry) {
        let environment = ProcessInfo.processInfo.environment
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
            let artifactsPath = environment["TTDD_ANE_TEST_ARTIFACTS"]
        else { throw XCTSkip("real ANE package paths were not supplied") }
        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let digest = try XCTUnwrap(package.manifest.clusterIdentity.nodePackageDigests[package.manifest.node]?.hex)
        let rank = Int(package.manifest.rank.rawValue)
        let config = try ANEPrefillLoadConfig(
            artifactsRoot: URL(fileURLWithPath: artifactsPath, isDirectory: true),
            rank: rank,
            packageDigest: digest
        )
        let registry = ANEPrefillRegistry()
        for layer in [0, 3] {
            let descriptor = ANEPrefillPartitionDescriptor(
                layer: layer, stage: .hcAttnUp, rank: rank,
                batchSize: 8, inputCols: 4096, outputRows: 10240,
                packageDigest: digest
            )
            let partition = try await ANEPrefillPartition(
                compiledModel: config.compiledModelURL(layer: layer, stage: .hcAttnUp),
                descriptor: descriptor,
                outputFeatureName: "query_gate"
            )
            registry.register(partition)
        }
        XCTAssertEqual(registry.count, 2)
        XCTAssertNotNil(registry.partition(layer: 0, stage: .hcAttnUp))
        XCTAssertNotNil(registry.partition(layer: 3, stage: .hcAttnUp))
        return (try DistributedBackend(package: package), registry)
    }

    private static func residuals(tokenScale: Float) -> [[Float16]] {
        (0..<2).map { token in
            (0..<(4 * 2560)).map { index in
                Float16((index % 97) - 48) * Float16(token + 1) / Float16(tokenScale)
            }
        }
    }

    private func assertExact(
        _ actual: (read: DistributedHCRead, localOutput: [Float]),
        _ expected: (read: DistributedHCRead, localOutput: [Float]),
        step: Int,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.read.input, expected.read.input, "inactive HC input step \(step)", file: file, line: line)
        XCTAssertEqual(
            actual.read.normalized, expected.read.normalized,
            "inactive normalized HC step \(step)", file: file, line: line
        )
        XCTAssertEqual(actual.localOutput, expected.localOutput, "inactive output step \(step)", file: file, line: line)
    }

    private func assertClose(
        _ actual: [Float], _ expected: [Float],
        tolerance: ReferenceTolerance = .fp16,
        label: String,
        file: StaticString = #filePath, line: UInt = #line
    ) {
        XCTAssertEqual(actual.count, expected.count, label, file: file, line: line)
        for (index, (observed, wanted)) in zip(actual, expected).enumerated() {
            let delta = abs(observed - wanted)
            XCTAssertLessThanOrEqual(
                delta,
                tolerance.absolute + tolerance.relative * max(abs(observed), abs(wanted)),
                "\(label) mismatch at \(index): observed \(observed), expected \(wanted)",
                file: file, line: line
            )
        }
    }
}
