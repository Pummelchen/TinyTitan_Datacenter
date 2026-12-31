import XCTest
import CoreML
import Metal
import Package
import Packer
@testable import Runtime

private final class UncheckedBackendBox: @unchecked Sendable {
    let backend: DistributedBackend
    init(_ backend: DistributedBackend) { self.backend = backend }
}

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

    func testFusedSingleSharedMatchesGPU() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TTDD_ANE_SHARED_BENCH"] == "1" else {
            throw XCTSkip("TTDD_ANE_SHARED_BENCH was not set")
        }
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
            let fusedPath = environment["TTDD_ANE_FUSED_SHARED_MODEL"]
        else { throw XCTSkip("real package/fused model paths were not supplied") }

        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let backend = try DistributedBackend(package: package)
        let sharedSlice = try SlicedExpertLayout().sharedSlice(
            layer: 0, rank: package.manifest.rank
        )
        let inputs: [[Float]] = [
            (0..<2560).map { index in Float((index % 101) - 50) / 512 }
        ]
        backend.anePrefillActive = false
        let expected = try backend.sharedBatchPartial(
            layer: 0, inputs: inputs, sharedSlice: sharedSlice,
            useANEOverride: false
        )

        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let model = try MLModel(
            contentsOf: URL(fileURLWithPath: fusedPath, isDirectory: true),
            configuration: configuration
        )
        let inputArray = try MLMultiArray(
            shape: [1, NSNumber(value: 2560)], dataType: .float16
        )
        let inputPointer = inputArray.dataPointer.bindMemory(
            to: Float16.self, capacity: inputArray.count
        )
        for (index, value) in inputs[0].enumerated() {
            inputPointer[index] = Float16(value)
        }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "hidden": MLFeatureValue(multiArray: inputArray)
        ])
        let prediction = try await model.prediction(from: provider)
        let fusedOutput = try XCTUnwrap(
            prediction.featureValue(for: "query_gate")?.multiArrayValue
        )
        XCTAssertEqual(fusedOutput.shape, [1, 385])
        let outputPointer = fusedOutput.dataPointer.bindMemory(
            to: Float16.self, capacity: fusedOutput.count
        )

        let scratch = try backend.ensurePrefillBatchScratchBuffers()
        let gate = scratch.expertGate.contents().bindMemory(to: Float.self, capacity: 192)
        let up = scratch.expertUp.contents().bindMemory(to: Float.self, capacity: 192)
        let scalar = scratch.scalar.contents().bindMemory(to: Float.self, capacity: 1)
        for index in 0..<192 { gate[index] = Float(outputPointer[index]) }
        for index in 0..<192 { up[index] = Float(outputPointer[192 + index]) }
        scalar[0] = Float(outputPointer[384])
        let actual = try backend.sharedBatchPartialPrepared(
            layer: 0, inputs: inputs, sharedSlice: sharedSlice
        )

        let tolerance = ReferenceTolerance.fp16
        var maxDiff = 0.0
        var violations = 0
        for (observedRow, wantedRow) in zip(actual, expected) {
            for (observed, wanted) in zip(observedRow, wantedRow) {
                let delta = abs(observed - wanted)
                maxDiff = max(maxDiff, Double(delta))
                let bound = tolerance.absolute
                    + tolerance.relative * max(abs(observed), abs(wanted))
                if delta > bound { violations += 1 }
            }
        }
        print(String(
            format: "FUSED-SHARED-GPU-PARITY max_diff=%.6f violations=%d",
            maxDiff, violations
        ))
    }

    func testFusedSharedOverlapsGPURoutedMoE() async throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TTDD_ANE_SHARED_BENCH"] == "1" else {
            throw XCTSkip("TTDD_ANE_SHARED_BENCH was not set")
        }
        guard let packagePath = environment["TTDD_ANE_TEST_PACKAGE"],
            let fusedPath = environment["TTDD_ANE_FUSED_SHARED_MODEL"]
        else { throw XCTSkip("real package/fused model paths were not supplied") }

        let package = try PackageLoader.loadVerifiedNodePackage(
            root: URL(fileURLWithPath: packagePath, isDirectory: true)
        )
        let rank = package.manifest.rank
        let backend = try DistributedBackend(package: package, cacheCapacity: 16)
        backend.enableExpertRollbackBackups = false
        backend.activeExpertLayer = 0
        let layout = SlicedExpertLayout()
        let sharedSlice = try layout.sharedSlice(layer: 0, rank: rank)
        let input: [Float] = (0..<2560).map { index in Float((index % 101) - 50) / 512 }

        let expertIDs = Array(0..<10).map(UInt16.init)
        let plan = try RoutePlan(layer: 0, expertIDs: expertIDs)
        let cache = SynchronizedGlobalExpertCache(capacity: 16)
        let reservation = cache.reserve(plan: plan)
        var routed: [DistributedRoutedSlice] = []
        for (expertID, lookup) in zip(expertIDs, reservation.lookups) {
            routed.append(DistributedRoutedSlice(
                route: UnshardedRoute(expertID: Int(expertID), weight: 0.1),
                cache: lookup,
                slice: try layout.routedSlice(layer: 0, expert: expertID, rank: rank)
            ))
        }
        try backend.loadExpertSlices(routed)
        cache.commit(reservation)
        let routedSlices = routed

        let configuration = MLModelConfiguration()
        configuration.computeUnits = .cpuAndNeuralEngine
        let model = try MLModel(
            contentsOf: URL(fileURLWithPath: fusedPath, isDirectory: true),
            configuration: configuration
        )
        let inputArray = try MLMultiArray(
            shape: [1, NSNumber(value: 2560)], dataType: .float16
        )
        let inputPointer = inputArray.dataPointer.bindMemory(
            to: Float16.self, capacity: inputArray.count
        )
        for (index, value) in input.enumerated() { inputPointer[index] = Float16(value) }
        let provider = try MLDictionaryFeatureProvider(dictionary: [
            "hidden": MLFeatureValue(multiArray: inputArray)
        ])

        func fusedGateUp() async throws -> MLMultiArray {
            let prediction = try await model.prediction(from: provider)
            return try XCTUnwrap(prediction.featureValue(for: "query_gate")?.multiArrayValue)
        }

        func fusedGateUpValues() async throws -> [Float] {
            let array = try await fusedGateUp()
            let pointer = array.dataPointer.bindMemory(to: Float16.self, capacity: array.count)
            return (0..<array.count).map { Float(pointer[$0]) }
        }

        func sharedDown(fused: MLMultiArray) throws -> [Float] {
            let scratch = try backend.ensurePrefillBatchScratchBuffers()
            let gate = scratch.expertGate.contents().bindMemory(to: Float.self, capacity: 192)
            let up = scratch.expertUp.contents().bindMemory(to: Float.self, capacity: 192)
            let scalar = scratch.scalar.contents().bindMemory(to: Float.self, capacity: 1)
            let pointer = fused.dataPointer.bindMemory(to: Float16.self, capacity: fused.count)
            for i in 0..<192 { gate[i] = Float(pointer[i]) }
            for i in 0..<192 { up[i] = Float(pointer[192 + i]) }
            scalar[0] = Float(pointer[384])
            return try backend.sharedBatchPartialPrepared(
                layer: 0, inputs: [input], sharedSlice: sharedSlice
            )[0]
        }

        // Warm up the separate GPU, ANE, and shared-down paths.
        let baseline = try backend.routedAndSharedPartial(
            layer: 0, input: input, slices: routed, sharedSlice: sharedSlice
        )
        _ = try backend.routedQ4Partial(layer: 0, input: input, slices: routed)
        let box = UncheckedBackendBox(backend)
        for _ in 0..<3 {
            let warm = try await fusedGateUp()
            _ = try sharedDown(fused: warm)
        }

        func measureGpuBaseline(iterations: Int) throws -> Double {
            var samples: [Double] = []
            for _ in 0..<iterations {
                let start = DispatchTime.now().uptimeNanoseconds
                _ = try backend.routedAndSharedPartial(
                    layer: 0, input: input, slices: routed, sharedSlice: sharedSlice
                )
                samples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
            }
            return samples.sorted()[samples.count / 2]
        }

        let gpuBaselineMs = try measureGpuBaseline(iterations: 20)

        // Serial GPU-only routed and shared-down costs.
        var gpuRoutedMs: [Double] = []
        for _ in 0..<20 {
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try backend.routedQ4Partial(layer: 0, input: input, slices: routed)
            gpuRoutedMs.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
        var fusedMs: [Double] = []
        for _ in 0..<20 {
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try await fusedGateUp()
            fusedMs.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
        var sharedDownMs: [Double] = []
        let sampleFused = try await fusedGateUp()
        for _ in 0..<20 {
            let start = DispatchTime.now().uptimeNanoseconds
            _ = try sharedDown(fused: sampleFused)
            sharedDownMs.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }

        // Overlap GPU routed MoE with the ANE shared gate/up/scalar prediction,
        // then run shared SwiGLU/down and add the routed partial.
        var overlapMs: [Double] = []
        var overlapResult: [Float] = []
        for _ in 0..<20 {
            let start = DispatchTime.now().uptimeNanoseconds
            let routedTask = Task.detached { @Sendable in
                try box.backend.routedQ4Partial(layer: 0, input: input, slices: routedSlices)
            }
            let fused = try await fusedGateUp()
            let routedOut = try await routedTask.value
            let sharedOut = try sharedDown(fused: fused)
            overlapResult = zip(routedOut, sharedOut).map(+)
            overlapMs.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
        var maxDiff = 0.0
        for (observed, wanted) in zip(overlapResult, baseline) {
            maxDiff = max(maxDiff, Double(abs(observed - wanted)))
        }

        // Ideal schedule: GPU routed and GPU shared-down stay in one command
        // buffer, which waits on a host event between the two. The CPU runs the
        // fused ANE prediction while the GPU executes routed MoE.
        let event = try XCTUnwrap(backend.context.device.makeSharedEvent())
        var oneCbSamples: [Double] = []
        var oneCbResult: [Float] = []
        for _ in 0..<20 {
            let start = DispatchTime.now().uptimeNanoseconds
            oneCbResult = try await backend.routedAndSharedPartialANEGateUp(
                layer: 0, input: input, slices: routedSlices, sharedSlice: sharedSlice,
                event: event
            ) {
                try await fusedGateUpValues()
            }
            oneCbSamples.append(Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000)
        }
        var oneCbDiff = 0.0
        for (observed, wanted) in zip(oneCbResult, baseline) {
            oneCbDiff = max(oneCbDiff, Double(abs(observed - wanted)))
        }
        print(String(
            format: "OVERLAP-SHARED-POC gpu_baseline_ms=%.4f routed_ms=%.4f ane_ms=%.4f down_ms=%.4f overlap_ms=%.4f parity_max_diff=%.6f one_cb_ane_ms=%.4f one_cb_parity=%.6f",
            gpuBaselineMs, gpuRoutedMs.sorted()[10], fusedMs.sorted()[10],
            sharedDownMs.sorted()[10], overlapMs.sorted()[10], maxDiff,
            oneCbSamples.sorted()[10], oneCbDiff
        ))

        // Interleaved paired A/B: alternates baseline/ANE order and reports each
        // round's paired delta. This is the authoritative comparison.
        var pairedDeltas: [Double] = []
        var pairedBaseline: [Double] = []
        var pairedANE: [Double] = []
        for round in 0..<3 {
            var baseSamples: [Double] = []
            var aneSamples: [Double] = []
            for _ in 0..<10 {
                func measureBaseline() throws -> Double {
                    let start = DispatchTime.now().uptimeNanoseconds
                    _ = try backend.routedAndSharedPartial(
                        layer: 0, input: input, slices: routedSlices, sharedSlice: sharedSlice
                    )
                    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                }
                func measureANE() async throws -> Double {
                    let start = DispatchTime.now().uptimeNanoseconds
                    _ = try await backend.routedAndSharedPartialANEGateUp(
                        layer: 0, input: input, slices: routedSlices, sharedSlice: sharedSlice,
                        event: event
                    ) {
                        try await fusedGateUpValues()
                    }
                    return Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                }
                if round % 2 == 0 {
                    baseSamples.append(try measureBaseline())
                    aneSamples.append(try await measureANE())
                } else {
                    aneSamples.append(try await measureANE())
                    baseSamples.append(try measureBaseline())
                }
            }
            let baseMedian = baseSamples.sorted()[baseSamples.count / 2]
            let aneMedian = aneSamples.sorted()[aneSamples.count / 2]
            pairedBaseline.append(baseMedian)
            pairedANE.append(aneMedian)
            pairedDeltas.append(aneMedian - baseMedian)
        }
        let deltaText = pairedDeltas.map { String(format: "%.4f", $0) }.joined(separator: ",")
        print(String(
            format: "PAIRED-OVERLAP baseline_ms=%@ ane_ms=%@ deltas_ms=%@",
            pairedBaseline.map { String(format: "%.4f", $0) }.joined(separator: ","),
            pairedANE.map { String(format: "%.4f", $0) }.joined(separator: ","),
            deltaText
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
