import XCTest
import Package
import Packer
@testable import Runtime

final class ANEDecodeSharedBenchTests: XCTestCase {
    func testBatchOneSharedStageGPUAgainstANE() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TTDD_ANE_SHARED_BENCH"] == "1" else {
            throw XCTSkip("TTDD_ANE_SHARED_BENCH was not set")
        }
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
            layers: [0]
        )
        let backend = try DistributedBackend(package: package)
        let sharedSlice = try SlicedExpertLayout().sharedSlice(
            layer: 0, rank: package.manifest.rank
        )
        let inputs: [[Float]] = [
            (0..<2560).map { index in Float((index % 101) - 50) / 512 }
        ]

        backend.anePrefillActive = false
        let gpu = try benchmark(iterations: 100) {
            _ = try backend.sharedBatchPartial(
                layer: 0, inputs: inputs, sharedSlice: sharedSlice,
                useANEOverride: false
            )
        }

        backend.anePrefillRegistry = registry
        backend.anePrefillActive = true
        let aneGateUp = try benchmark(iterations: 100) {
            try backend.prepareSharedANEGateUp(layer: 0, inputs: inputs)
        }
        let aneDown = try benchmark(iterations: 100) {
            _ = try backend.sharedBatchPartialPrepared(
                layer: 0, inputs: inputs, sharedSlice: sharedSlice
            )
        }
        let aneFull = try benchmark(iterations: 100) {
            _ = try backend.sharedBatchPartial(
                layer: 0, inputs: inputs, sharedSlice: sharedSlice,
                useANEOverride: true
            )
        }
        print(String(
            format: "SHARED-DECODE-POC gpu_ms=%.4f ane_gateup_ms=%.4f ane_down_ms=%.4f ane_full_ms=%.4f gpu_x48=%.2f ane_x48=%.2f",
            gpu.median, aneGateUp.median, aneDown.median, aneFull.median,
            gpu.median * 48, aneFull.median * 48
        ))
    }

    private func benchmark(
        iterations: Int, _ body: () throws -> Void
    ) throws -> (median: Double, mean: Double) {
        for _ in 0..<10 { try body() }
        var samples: [Double] = []
        samples.reserveCapacity(iterations)
        for _ in 0..<iterations {
            let start = DispatchTime.now().uptimeNanoseconds
            try body()
            samples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0)
        }
        let ordered = samples.sorted()
        let median = ordered[ordered.count / 2]
        let mean = samples.reduce(0, +) / Double(samples.count)
        return (median, mean)
    }
}
