import Foundation
import XCTest
import Core
import Package
import Runtime

final class CLIRunLayerTests: XCTestCase {
    func testRunLayerRequiresRankLayerAndExpectedCapture() throws {
        let result = try runCLI(["run-layer"])
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty)
        XCTAssertTrue(result.stderr.contains("run-layer"), result.stderr)
        XCTAssertTrue(result.stderr.contains("--rank"), result.stderr)
        XCTAssertTrue(result.stderr.contains("--layer"), result.stderr)
        XCTAssertTrue(result.stderr.contains("--expected"), result.stderr)
    }

    func testRunLayerRejectsInvalidArgumentsBeforeRuntimeAccess() throws {
        let valid = ["run-layer", "--rank", "0", "--layer", "0", "--expected", "/missing"]
        let cases: [([String], String)] = [
            (["run-layer", "--rank"], "--rank"),
            (["run-layer", "--rank", "4", "--layer", "0", "--expected", "/missing"], "--rank"),
            (["run-layer", "--rank", "-1", "--layer", "0", "--expected", "/missing"], "--rank"),
            (["run-layer", "--rank", "0", "--layer", "48", "--expected", "/missing"], "--layer"),
            (["run-layer", "--rank", "0", "--layer", "-1", "--expected", "/missing"], "--layer"),
            (["run-layer", "--rank", "0", "--layer", "0", "--expected"], "--expected"),
            (valid + ["--rank", "1"], "duplicate --rank"),
            (valid + ["--layer", "1"], "duplicate --layer"),
            (valid + ["--expected", "/other"], "duplicate --expected"),
            (valid + ["--packages", "/a", "--packages", "/b"], "duplicate --packages"),
            (valid + ["--capture", "/a", "--capture", "/b"], "duplicate --capture"),
            (valid + ["--unknown", "value"], "--unknown")
        ]
        for (arguments, message) in cases {
            let result = try runCLI(arguments)
            XCTAssertNotEqual(result.status, 0, arguments.joined(separator: " "))
            XCTAssertTrue(result.stdout.isEmpty, result.stdout)
            XCTAssertTrue(result.stderr.contains(message), result.stderr)
            XCTAssertFalse(result.stderr.contains("TB4"), result.stderr)
        }
    }

    func testRunLayerLoadsExpectedCaptureBeforePackageOrNetworkAccess() throws {
        let expected = "/definitely/missing/expected.json"
        let packages = "/definitely/missing/packages"
        let result = try runCLI([
            "run-layer", "--rank", "0", "--layer", "0",
            "--expected", expected, "--packages", packages
        ])
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout)
        XCTAssertTrue(result.stderr.contains(expected), result.stderr)
        XCTAssertFalse(result.stderr.contains(packages), result.stderr)
        XCTAssertFalse(result.stderr.contains("TB4"), result.stderr)
    }

    func testRunLayerAcceptsRoutedActivationsBeforeRuntimeAccess() throws {
        let expected = try writeCapture(tensors: [
            entry(layer: 2),
            ReferenceTensor(name: "layer2.mlp.routed.activations", quantity: .fp16, values: [1])
        ])
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }

        let result = try runSelectedLayer(2, expected: expected)

        XCTAssertNotEqual(result.status, 0)
        XCTAssertFalse(result.stderr.localizedCaseInsensitiveContains("unsupported"), result.stderr)
        XCTAssertTrue(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerRejectsUnsupportedSelectedLayerSurfaceBeforeRuntimeAccess() throws {
        for name in ["layer2.mlp.routed.gate", "layer2.mlp.routed.up"] {
            let expected = try writeCapture(tensors: [
                entry(layer: 2),
                ReferenceTensor(name: name, quantity: .fp32, values: [1])
            ])
            defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
            let result = try runSelectedLayer(2, expected: expected)
            XCTAssertNotEqual(result.status, 0)
            XCTAssertTrue(result.stdout.isEmpty, result.stdout)
            XCTAssertTrue(result.stderr.localizedCaseInsensitiveContains("unsupported"), result.stderr)
            XCTAssertTrue(result.stderr.contains(name), result.stderr)
            XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
        }
    }

    func testRunLayerBlocksUnsupportedPLETensorsBeforeRuntimeAccess() throws {
        for name in [
            "layer1.ple.gather", "layer1.ple.key", "layer1.ple.value",
            "layer1.ple.gated", "layer1.ple.convolution"
        ] {
            let expected = try writeCapture(tensors: [
                entry(layer: 1), ReferenceTensor(name: name, quantity: .fp16, values: [1])
            ])
            defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
            let result = try runSelectedLayer(1, expected: expected)
            XCTAssertNotEqual(result.status, 0)
            XCTAssertTrue(result.stderr.localizedCaseInsensitiveContains("unsupported"), result.stderr)
            XCTAssertTrue(result.stderr.contains(name), result.stderr)
            XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
        }
    }

    func testRunLayerSelectsOnlyRequestedLayerObservations() throws {
        let expected = try writeCapture(
            tensors: [
                entry(layer: 2),
                ReferenceTensor(name: "layer3.mlp.routed.activations", quantity: .fp16, values: [1])
            ], routes: [2: [7], 3: [8]], qsa: [3: [0]],
            ple: PLEParityDecision(
                inputTokenID: 10, rowIDs: [17, 4]
            ))
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let result = try runSelectedLayer(2, expected: expected)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertFalse(result.stderr.localizedCaseInsensitiveContains("unsupported"), result.stderr)
        XCTAssertFalse(result.stderr.contains("layer3.mlp.routed.activations"), result.stderr)
        XCTAssertTrue(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerRequiresEntryResidualForEverySelectedPosition() throws {
        let expected = try writeCapture(tensors: [
            ReferenceTensor(name: "layer2.router.logits", quantity: .fp32, values: [0])
        ])
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let result = try runSelectedLayer(2, expected: expected)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout)
        XCTAssertTrue(result.stderr.contains("layer2.entry"), result.stderr)
        XCTAssertTrue(result.stderr.contains("position 0"), result.stderr)
        XCTAssertTrue(result.stderr.contains("every position"), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerRejectsSparseBoundedCaptureWithExactSequentialInputRequirement() throws {
        let capture = ReferenceCapture(
            promptTokenIDs: [10, 11, 12], generatedTokenIDs: [],
            positions: [
                ReferencePosition(position: 0, inputTokenID: 10, tensors: [entry(layer: 2)], routes: [:], qsa: [:], ple: nil),
                ReferencePosition(position: 2, inputTokenID: 12, tensors: [entry(layer: 2)], routes: [:], qsa: [:], ple: nil)
            ]
        )
        let expected = try writeCapture(capture)
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let result = try runSelectedLayer(2, expected: expected)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stderr.contains("contiguous positions 0..<3"), result.stderr)
        XCTAssertTrue(result.stderr.contains("layer2.entry at every position"), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerRejectsOutOfOrderPositionsBeforeRuntimeAccess() throws {
        let capture = ReferenceCapture(
            promptTokenIDs: [10, 11], generatedTokenIDs: [],
            positions: [
                ReferencePosition(position: 1, inputTokenID: 11, tensors: [entry(layer: 2)], routes: [:], qsa: [:], ple: nil),
                ReferencePosition(position: 0, inputTokenID: 10, tensors: [entry(layer: 2)], routes: [:], qsa: [:], ple: nil)
            ]
        )
        let expected = try writeCapture(capture)
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let result = try runSelectedLayer(2, expected: expected)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stderr.localizedCaseInsensitiveContains("out of order"), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerRejectsContradictoryPLETokenIdentityBeforeRuntimeAccess() throws {
        let expected = try writeCapture(
            tensors: [entry(layer: 1)],
            ple: PLEParityDecision(inputTokenID: 11, rowIDs: [17, 4])
        )
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let result = try runSelectedLayer(1, expected: expected)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stderr.contains("PLE input token"), result.stderr)
        XCTAssertTrue(result.stderr.contains("position 0"), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerDerivesAndValidatesQuantityFromTensorName() throws {
        let cases: [(Int, ReferenceTensor, String)] = [
            (2, ReferenceTensor(name: "layer2.entry", quantity: .fp32, values: entryValues()), "fp16"),
            (2, ReferenceTensor(name: "layer2.router.logits", quantity: .fp16, values: [0]), "fp32"),
            (3, ReferenceTensor(name: "layer3.qsa.scores", quantity: .fp16, values: [0]), "qsaScore")
        ]
        for (layer, tensor, quantity) in cases {
            let expected = try writeCapture(tensors: tensor.name == "layer\(layer).entry" ? [tensor] : [entry(layer: layer), tensor])
            defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
            let result = try runSelectedLayer(layer, expected: expected)
            XCTAssertNotEqual(result.status, 0)
            XCTAssertTrue(result.stderr.contains("quantity"), result.stderr)
            XCTAssertTrue(result.stderr.contains(tensor.name), result.stderr)
            XCTAssertTrue(result.stderr.contains(quantity), result.stderr)
            XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
        }
    }

    func testRunLayerCaptureOutputMustBeContainedUnderTTDD() throws {
        let expected = try writeCapture(tensors: [entry(layer: 2)])
        defer { try? FileManager.default.removeItem(at: expected.deletingLastPathComponent()) }
        let output = "/definitely/outside/actual.json"
        let result = try runSelectedLayer(2, expected: expected, capture: output)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stdout.isEmpty, result.stdout)
        XCTAssertTrue(result.stderr.contains(output), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    func testRunLayerCaptureOutputRejectsSymlinkedParentUnderTTDD() throws {
        let expected = try writeCapture(tensors: [entry(layer: 2)])
        let root = ttddTemporaryURL("symlink")
        let real = root.appendingPathComponent("real", isDirectory: true)
        let link = root.appendingPathComponent("link", isDirectory: true)
        try FileManager.default.createDirectory(at: real, withIntermediateDirectories: true)
        try FileManager.default.createSymbolicLink(at: link, withDestinationURL: real)
        defer {
            try? FileManager.default.removeItem(at: root)
            try? FileManager.default.removeItem(at: expected.deletingLastPathComponent())
        }
        let output = link.appendingPathComponent("actual.json").path
        let result = try runSelectedLayer(2, expected: expected, capture: output)
        XCTAssertNotEqual(result.status, 0)
        XCTAssertTrue(result.stderr.localizedCaseInsensitiveContains("symlink"), result.stderr)
        XCTAssertFalse(result.stderr.contains(missingPackages), result.stderr)
    }

    #if CLI_DIRECT_TESTS
        func testLayerOneEntryRemainsPrePLEWhileAttentionConsumesPostPLE() throws {
            let pre = entryValues()
            let post = pre.map { $0 + 1 }
            let capture = ReferenceCapture(
                promptTokenIDs: [10], generatedTokenIDs: [],
                positions: [
                    ReferencePosition(
                        position: 0, inputTokenID: 10,
                        tensors: [
                            ReferenceTensor(name: "layer1.entry", quantity: .fp16, values: pre),
                            ReferenceTensor(name: "layer1.ple.input", quantity: .fp16, values: pre),
                            ReferenceTensor(name: "layer1.ple.residual", quantity: .fp16, values: post),
                            ReferenceTensor(name: "layer1.attention.hc_read", quantity: .fp16, values: [0.25])
                        ], routes: [:], qsa: [:], ple: nil
                    )
                ]
            )
            let runtime = FakeRunLayerRuntime()
            runtime.pleTransform = { residual in residual.map { $0 + 1 } }
            runtime.attentionRead = [0.25]
            var actual: ReferenceCapture?

            _ = try RunLayerCapture.execute(
                plan: Plan(expected: capture, layer: 1),
                output: ttddTemporaryURL("ple-semantics").appendingPathComponent("actual.json"),
                runtime: runtime,
                writeCapture: { capture, _ in actual = capture }
            )

            XCTAssertEqual(runtime.layerResiduals.map { $0.map(Float.init) }, [post])
            let position = try XCTUnwrap(actual?.positions.first)
            XCTAssertEqual(position.tensors.first { $0.name == "layer1.entry" }?.values, pre)
            XCTAssertEqual(position.tensors.first { $0.name == "layer1.ple.input" }?.values, pre)
            XCTAssertEqual(position.tensors.first { $0.name == "layer1.ple.residual" }?.values, post)
            XCTAssertEqual(position.tensors.first { $0.name == "layer1.attention.hc_read" }?.values, [0.25])
        }

        func testRoutedActivationObservationUsesCanonicalRouteSlotOrder() throws {
            let expected = (0..<6_400).map { Float(Float16(bitPattern: UInt16($0 + 1))) }
            let capture = ReferenceCapture(
                promptTokenIDs: [10], generatedTokenIDs: [],
                positions: [
                    ReferencePosition(
                        position: 0, inputTokenID: 10,
                        tensors: [
                            entry(layer: 2),
                            ReferenceTensor(
                                name: "layer2.mlp.routed.activations", quantity: .fp16, values: expected
                            )
                        ], routes: [:], qsa: [:], ple: nil
                    )
                ]
            )
            let runtime = FakeRunLayerRuntime()
            runtime.routedActivations = expected.map(Float16.init)
            var actual: ReferenceCapture?

            _ = try RunLayerCapture.execute(
                plan: Plan(expected: capture, layer: 2),
                output: ttddTemporaryURL("routed-activations").appendingPathComponent("actual.json"),
                runtime: runtime, writeCapture: { capture, _ in actual = capture }
            )

            XCTAssertEqual(
                actual?.positions.first?.tensors.first {
                    $0.name == "layer2.mlp.routed.activations"
                }?.values, expected)
        }

        func testPLEAndLayerExecutionFailuresAbortAndPreserveOriginalError() throws {
            for layer in [0, 1] {
                let runtime = FakeRunLayerRuntime()
                if layer == 1 { runtime.pleError = TestFailure.execution } else { runtime.executionError = TestFailure.execution }
                let plan = try Plan(
                    expected: ReferenceCapture(
                        promptTokenIDs: [10], generatedTokenIDs: [],
                        positions: [
                            ReferencePosition(
                                position: 0, inputTokenID: 10, tensors: [entry(layer: layer)], routes: [:], qsa: [:], ple: nil
                            )
                        ]
                    ), layer: layer)
                XCTAssertThrowsError(try RunLayerCapture.execute(plan: plan, output: nil, runtime: runtime)) { error in
                    XCTAssertEqual(error as? TestFailure, .execution)
                }
                XCTAssertEqual(runtime.abortCount, 1)
            }
        }

        func testCaptureWriteFailureAbortsAndPreservesOriginalError() throws {
            let runtime = FakeRunLayerRuntime()
            let plan = try Plan(expected: singlePositionCapture(layer: 0), layer: 0)
            let output = ttddTemporaryURL("write-error").appendingPathComponent("actual.json")
            XCTAssertThrowsError(
                try RunLayerCapture.execute(
                    plan: plan, output: output, runtime: runtime,
                    writeCapture: { _, _ in throw TestFailure.write }
                )
            ) { error in
                XCTAssertEqual(error as? TestFailure, .write)
            }
            XCTAssertEqual(runtime.abortCount, 1)
        }

        func testComparatorErrorAbortsAndPreservesOriginalError() throws {
            let runtime = FakeRunLayerRuntime()
            runtime.attentionOutput = [.nan]
            let capture = ReferenceCapture(
                promptTokenIDs: [10], generatedTokenIDs: [],
                positions: [
                    ReferencePosition(
                        position: 0, inputTokenID: 10,
                        tensors: [
                            entry(layer: 0),
                            ReferenceTensor(name: "layer0.attention.output", quantity: .fp16, values: [0])
                        ], routes: [:], qsa: [:], ple: nil
                    )
                ]
            )
            let plan = try Plan(expected: capture, layer: 0)
            XCTAssertThrowsError(try RunLayerCapture.execute(plan: plan, output: nil, runtime: runtime)) { error in
                guard case ReferenceParityError.nonFiniteValue = error else {
                    return XCTFail("unexpected error: \(error)")
                }
            }
            XCTAssertEqual(runtime.abortCount, 1)
        }

        func testAbortFailureRetainsOriginalAndAbortDiagnostics() throws {
            let runtime = FakeRunLayerRuntime()
            runtime.executionError = .execution
            runtime.abortError = .abort
            let plan = try Plan(expected: singlePositionCapture(layer: 0), layer: 0)
            XCTAssertThrowsError(try RunLayerCapture.execute(plan: plan, output: nil, runtime: runtime)) { error in
                let message = String(describing: error)
                XCTAssertTrue(message.contains("execution"), message)
                XCTAssertTrue(message.contains("abort"), message)
            }
            XCTAssertEqual(runtime.abortCount, 1)
        }

        func testBackendInitializationFailureAfterConnectAbortsAndPreservesOriginalError() throws {
            let transport = FakeProductionTransport()
            XCTAssertThrowsError(
                try ProductionRuntime.initializeBackend(
                    transport: transport,
                    operation: { throw TestFailure.execution } as () throws -> Void
                )
            ) { error in
                XCTAssertEqual(error as? TestFailure, .execution)
            }
            XCTAssertEqual(transport.abortCount, 1)
        }

        func testLocalManifestCoverageValidatesLocalRangesWithoutRequiringRemoteCoverage() throws {
            let partial = try manifest(placements: [
                try placement(name: "partial", offset: 0, length: 32, extent: 128)
            ])
            XCTAssertNoThrow(try ProductionRuntime.validateLocalManifestCoverage(partial))
            let outside = try manifest(placements: [
                try placement(name: "outside", offset: 96, length: 64, extent: 128)
            ])
            XCTAssertThrowsError(try ProductionRuntime.validateLocalManifestCoverage(outside))
            let overlap = try manifest(placements: [
                try placement(name: "overlap", offset: 0, length: 64, extent: 128),
                try placement(name: "overlap", offset: 32, length: 64, extent: 128)
            ])
            XCTAssertThrowsError(try ProductionRuntime.validateLocalManifestCoverage(overlap))
        }

    #endif

    private let missingPackages = "/definitely/missing/packages"

    private func runSelectedLayer(
        _ layer: Int, expected: URL, capture: String? = nil
    ) throws -> (status: Int32, stdout: String, stderr: String) {
        var arguments = [
            "run-layer", "--rank", "0", "--layer", String(layer),
            "--expected", expected.path, "--packages", missingPackages
        ]
        if let capture { arguments += ["--capture", capture] }
        return try runCLI(arguments)
    }

    private func entryValues() -> [Float] {
        var values = [Float](repeating: 0, count: 4 * 2560)
        values[0] = 1
        return values
    }

    private func entry(layer: Int) -> ReferenceTensor {
        ReferenceTensor(name: "layer\(layer).entry", quantity: .fp16, values: entryValues())
    }

    private func singlePositionCapture(layer: Int) -> ReferenceCapture {
        ReferenceCapture(
            promptTokenIDs: [10], generatedTokenIDs: [],
            positions: [
                ReferencePosition(
                    position: 0, inputTokenID: 10, tensors: [entry(layer: layer)], routes: [:], qsa: [:], ple: nil
                )
            ]
        )
    }

    private func writeCapture(
        tensors: [ReferenceTensor], routes: [Int: [UInt32]] = [:], qsa: [Int: [UInt32]] = [:],
        ple: PLEParityDecision? = nil
    ) throws -> URL {
        try writeCapture(
            ReferenceCapture(
                promptTokenIDs: [10], generatedTokenIDs: [],
                positions: [
                    ReferencePosition(
                        position: 0, inputTokenID: 10, tensors: tensors,
                        routes: routes, qsa: qsa, ple: ple
                    )
                ]
            ))
    }

    private func writeCapture(_ capture: ReferenceCapture) throws -> URL {
        let root = ttddTemporaryURL("capture")
        try FileManager.default.createDirectory(at: root, withIntermediateDirectories: true)
        let url = root.appendingPathComponent("expected.json")
        try JSONEncoder().encode(capture).write(to: url)
        return url
    }

    private func ttddTemporaryURL(_ label: String) -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Downloads/TTDD/tmp/run-layer-tests-\(label)-\(UUID().uuidString)", isDirectory: true)
    }

    private func manifest(placements: [TensorPlacement]) throws -> NodePackageManifest {
        let nodes = try (0...3).map { try NodeID(name: "node\($0 + 1)") }
        let identity = try ClusterIdentity(
            protocolVersion: 1, packageFormatVersion: NodePackageManifest.currentFormatVersion,
            modelIdentity: "synthetic", topologyIdentity: "synthetic",
            nodePackageDigests: Dictionary(
                uniqueKeysWithValues: nodes.map {
                    ($0, Digest.sha256(Data($0.name.utf8)))
                })
        )
        return try NodePackageManifest.synthetic(
            node: nodes[0], clusterIdentity: identity, placements: placements
        )
    }

    private func placement(
        name: String, offset: UInt64, length: UInt64, extent: UInt64
    ) throws -> TensorPlacement {
        try TensorPlacement(
            tensor: TensorID(rawValue: name),
            shape: TensorShape(dimensions: [extent]),
            logicalRange: ByteRange(offset: offset, length: length),
            logicalDimension: 0,
            payloadPath: PackagePath(rawValue: "\(name)-\(offset).bin"),
            payloadRange: ByteRange(offset: 0, length: 16 * 1024),
            authoritativeOwner: Rank.zero,
            physicalReplicas: [], consumers: [Rank.zero]
        )
    }

    private func runCLI(_ arguments: [String]) throws -> (status: Int32, stdout: String, stderr: String) {
        let binary = Bundle(for: Self.self).bundleURL
            .deletingLastPathComponent()
            .appendingPathComponent("ttdd")
        XCTAssertTrue(FileManager.default.fileExists(atPath: binary.path), binary.path)
        let process = Process()
        process.executableURL = binary
        process.arguments = arguments
        let stdout = Pipe()
        let stderr = Pipe()
        process.standardOutput = stdout
        process.standardError = stderr
        try process.run()
        process.waitUntilExit()
        return (
            process.terminationStatus,
            String(decoding: stdout.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self),
            String(decoding: stderr.fileHandleForReading.readDataToEndOfFile(), as: UTF8.self)
        )
    }
}

#if CLI_DIRECT_TESTS
    private enum TestFailure: Error, Equatable {
        case execution
        case write
        case abort
    }

    private final class FakeProductionTransport: ProductionRuntimeTransporting {
        var abortCount = 0

        func allReduceFP32(
            _ values: inout [Float], layer: UInt8, phase: DistributedReductionPhase
        ) throws {}

        func allGatherPLEFP16(_ local: [Float16]) throws -> [Float16] { local }
        func allGatherRoutedActivationsFP16(_ local: [Float16], layer: UInt8) throws -> [Float16] {
            Array(repeating: local, count: 4).flatMap { $0 }
        }
        func abort() throws { abortCount += 1 }
    }

    private final class FakeRunLayerRuntime: RunLayerRuntime {
        let rank = Rank.zero
        var pleError: TestFailure?
        var executionError: TestFailure?
        var abortError: TestFailure?
        var abortCount = 0
        var pleTransform: ([Float16]) -> [Float16] = { $0 }
        var layerResiduals: [[Float16]] = []
        var attentionRead: [Float] = [0]
        var attentionOutput: [Float] = [0]
        var routedActivations: [Float16]?
        var lastPLEObservation: DistributedPLEObservation?

        func executePLE(
            token: Int, previousTokens: [Int], residual: [Float16]
        ) throws -> [Float16] {
            if let pleError { throw pleError }
            lastPLEObservation = DistributedPLEObservation(rowIDs: [17, 4])
            return pleTransform(residual)
        }

        func executeLayer(
            layer: Int, position: Int, kind: Qwen38Geometry.LayerKind, residual: [Float16]
        ) throws -> DistributedBackendExecution {
            if let executionError { throw executionError }
            layerResiduals.append(residual)
            let hidden = [Float](repeating: 0, count: 2560)
            let observation = DistributedLayerObservation(
                layerEntry: residual,
                attentionHCReadInput: attentionRead,
                attentionOutput: attentionOutput,
                attentionResidual: residual,
                mlpHCReadInput: hidden,
                mlpOutput: hidden,
                finalResidual: residual,
                routes: [], routerLogits: [], qsa: nil,
                routedActivations: routedActivations
            )
            return DistributedBackendExecution(
                result: DistributedLayerResult(
                    residual: residual, attentionOutput: attentionOutput, moeOutput: hidden,
                    routes: [], trace: [], observation: observation
                ), ledger: []
            )
        }

        func abort() throws {
            abortCount += 1
            if let abortError { throw abortError }
        }
    }
#endif
