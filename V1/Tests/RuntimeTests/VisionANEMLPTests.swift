import Foundation
import XCTest
@testable import Runtime

final class VisionANEMLPTests: XCTestCase {
    func testBackendSelectionDefaultsToANEAndMetalOverrideWins() throws {
        let defaultSelection = try VisionMLPBackend.request(environment: [:])
        XCTAssertEqual(defaultSelection.backend, .ane)
        XCTAssertFalse(defaultSelection.explicit)
        let metalSelection = try VisionMLPBackend.request(
            environment: ["TTDD_VISION_BACKEND": "metal"])
        XCTAssertEqual(metalSelection.backend, .metal)
        XCTAssertTrue(metalSelection.explicit)
        let legacyMetal = try VisionMLPBackend.request(
            environment: ["TTDD_VISION_ANE_MLP": "0"])
        XCTAssertEqual(legacyMetal.backend, .metal)
        let explicitANEWins = try VisionMLPBackend.request(
            environment: ["TTDD_VISION_BACKEND": "ane", "TTDD_VISION_ANE_MLP": "0"])
        XCTAssertEqual(explicitANEWins.backend, .ane)
        XCTAssertTrue(explicitANEWins.explicit)
        XCTAssertThrowsError(
            try VisionMLPBackend.request(environment: ["TTDD_VISION_BACKEND": "bogus"]))
    }

    func testDefaultANEFallsBackToMetalWhenModelsAreMissingUnlessExplicit() throws {
        let sidecar = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-no-ane-\(UUID().uuidString)/vision/vision_weights.safetensors")
        let defaultSelection = try VisionANEMLP.fromConfiguration(
            sidecarPath: sidecar, hidden: 1152, layerCount: 27, environment: [:])
        XCTAssertNil(defaultSelection)
        XCTAssertThrowsError(
            try VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: 1152, layerCount: 27,
                environment: ["TTDD_VISION_BACKEND": "ane"]))
    }

    private func makeFakeModelDirectory() throws -> URL {
        let directory = FileManager.default.temporaryDirectory
            .appending(path: "ttdd-fake-ane-\(UUID().uuidString)", directoryHint: .isDirectory)
        for layer in 0..<27 {
            try FileManager.default.createDirectory(
                at: directory.appending(path: "layer_\(layer).mlmodelc"),
                withIntermediateDirectories: true)
        }
        return directory
    }

    func testRowsKnobIsStrictAndExplicitnessIsCarried() throws {
        let directory = try makeFakeModelDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let sidecar = directory.appending(path: "vision_weights.safetensors")
        let base = ["TTDD_VISION_ANE_MODEL_DIR": directory.path]
        XCTAssertEqual(try VisionANEMLP.configuredRows(environment: [:]), 512)
        XCTAssertEqual(
            try VisionANEMLP.configuredRows(environment: ["TTDD_VISION_ANE_ROWS": "256"]), 256)
        for bad in ["abc", "0", "-4", "99999"] {
            XCTAssertThrowsError(
                try VisionANEMLP.configuredRows(environment: ["TTDD_VISION_ANE_ROWS": bad]))
        }
        let implicit = try XCTUnwrap(
            VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: 1152, layerCount: 27, environment: base))
        XCTAssertFalse(implicit.explicit)
        var explicitEnvironment = base
        explicitEnvironment["TTDD_VISION_BACKEND"] = "ane"
        let explicit = try XCTUnwrap(
            VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: 1152, layerCount: 27,
                environment: explicitEnvironment))
        XCTAssertTrue(explicit.explicit)
        // An unparseable rows value falls back to Metal by default but fails
        // an explicit ANE request.
        var badRows = base
        badRows["TTDD_VISION_ANE_ROWS"] = "lots"
        XCTAssertNil(
            try VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: 1152, layerCount: 27, environment: badRows))
        badRows["TTDD_VISION_BACKEND"] = "ane"
        XCTAssertThrowsError(
            try VisionANEMLP.fromConfiguration(
                sidecarPath: sidecar, hidden: 1152, layerCount: 27, environment: badRows))
    }

    func testForwardRejectsActivationsOutsideFP16BeforeLoadingTheModel() throws {
        let directory = try makeFakeModelDirectory()
        defer { try? FileManager.default.removeItem(at: directory) }
        let mlp = try VisionANEMLP(modelDirectory: directory, rows: 512, hidden: 4, layerCount: 27)
        for poison: Float in [70_000, -1e9, .nan, .infinity] {
            XCTAssertThrowsError(
                try mlp.forward([0, 1, poison, 2], tokens: 1, layer: 3)
            ) { error in
                XCTAssertEqual(
                    error as? VisionANEMLPError, .inputNotRepresentable(layer: 3))
            }
        }
    }

    func testModelBindingRejectsWrongLayerRowsOrSidecarAndAcceptsLegacyModels() throws {
        XCTAssertNoThrow(
            try VisionANEMLP.checkBinding(
                metadata: [:], layer: 5, rows: 512, sidecarHeaderSHA256: "ab"))
        XCTAssertNoThrow(
            try VisionANEMLP.checkBinding(
                metadata: [
                    VisionANEMLP.layerMetadataKey: "5",
                    VisionANEMLP.rowsMetadataKey: "512",
                    VisionANEMLP.sidecarMetadataKey: "AB",
                ],
                layer: 5, rows: 512, sidecarHeaderSHA256: "ab"))
        XCTAssertThrowsError(
            try VisionANEMLP.checkBinding(
                metadata: [VisionANEMLP.layerMetadataKey: "6"],
                layer: 5, rows: 512, sidecarHeaderSHA256: nil))
        XCTAssertThrowsError(
            try VisionANEMLP.checkBinding(
                metadata: [VisionANEMLP.rowsMetadataKey: "256"],
                layer: 5, rows: 512, sidecarHeaderSHA256: nil))
        XCTAssertThrowsError(
            try VisionANEMLP.checkBinding(
                metadata: [VisionANEMLP.sidecarMetadataKey: "cd"],
                layer: 5, rows: 512, sidecarHeaderSHA256: "ab"))
    }

    /// Opt-in comparison of the Metal vision tower against the same tower with
    /// its MLP blocks on the ANE. Requires the sidecar and exported B=1
    /// chunk models on the node.
    func testFullTowerMetalVsANEMLPParity() throws {
        let environment = ProcessInfo.processInfo.environment
        guard environment["TTDD_VISION_ANE_PARITY"] == "1" else {
            throw XCTSkip("set TTDD_VISION_ANE_PARITY=1 to run the ANE tower parity test")
        }
        guard let sidecarPath = environment["TTDD_VISION_SIDECAR"], !sidecarPath.isEmpty else {
            throw XCTSkip("TTDD_VISION_SIDECAR is not set")
        }
        let config = Qwen38VisionEncoder.config
        let tokens: Int
        let patches: [Float]
        let positionIndices: [Int32]
        let positionWeights: [Float]
        let positionIDs: [Int32]
        if let imagePath = environment["TTDD_VISION_TEST_IMAGE"], !imagePath.isEmpty {
            let processed = try VisionImage.patches(
                data: try Data(contentsOf: URL(fileURLWithPath: imagePath)),
                config: config)
            tokens = processed.patches.count / config.patchElements
            patches = processed.patches
            let sampler = try VisionPositions.sampler(
                plane: VisionPositions.Plane(
                    height: processed.grid.gridHeight,
                    width: processed.grid.gridWidth, temporal: 1),
                side: config.positionGridSide, merge: config.spatialMergeSize,
                alignCorners: config.positionAlignCorners)
            positionIndices = sampler.indices
            positionWeights = sampler.weights
            positionIDs = sampler.positionIDs
        } else {
            let gridHeight = 32
            let gridWidth = 32
            tokens = gridHeight * gridWidth
            let plane = VisionPositions.Plane(
                height: gridHeight, width: gridWidth, temporal: 1)
            let sampler = try VisionPositions.sampler(
                plane: plane, side: config.positionGridSide,
                merge: config.spatialMergeSize, alignCorners: config.positionAlignCorners)
            positionIndices = sampler.indices
            positionWeights = sampler.weights
            positionIDs = sampler.positionIDs
            var generated = [Float](repeating: 0, count: tokens * config.patchElements)
            for index in generated.indices {
                generated[index] = Float(sin(Double(index) * 0.001)) * 0.5
            }
            patches = generated
        }
        let store = try VisionWeightStore(path: URL(fileURLWithPath: sidecarPath))
        let metal = try VisionTower(
            config: config, store: store, forceMetalMLP: true)
        let ane = try VisionTower(config: config, store: store)
        let metalRows = try metal.forward(
            patches: patches, tokens: tokens,
            positionIndices: positionIndices, positionWeights: positionWeights,
            positionIDs: positionIDs)
        let aneRows = try ane.forward(
            patches: patches, tokens: tokens,
            positionIndices: positionIndices, positionWeights: positionWeights,
            positionIDs: positionIDs)
        XCTAssertEqual(metalRows.count, aneRows.count)
        // A silent per-request Metal fallback would make this a Metal-vs-Metal
        // comparison; the parity run must actually exercise every ANE block.
        XCTAssertEqual(ane.aneFallbackBlocks, 0)
        var maximum: Float = 0
        var sum: Double = 0
        for index in metalRows.indices {
            let difference = abs(metalRows[index] - aneRows[index])
            maximum = max(maximum, difference)
            sum += Double(difference)
        }
        let mean = sum / Double(max(1, metalRows.count))
        print(
            String(
                format: "[VISION-ANE-PARITY] tokens=%d max=%.7f mean=%.7f",
                tokens, maximum, mean))
        XCTAssertTrue(metalRows.allSatisfy(\.isFinite))
        XCTAssertTrue(aneRows.allSatisfy(\.isFinite))
        XCTAssertLessThan(maximum, 0.05)
    }
}
