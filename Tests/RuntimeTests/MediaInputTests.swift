import Foundation
import XCTest
@testable import Runtime

/// The committed `media_test/` corpus is the input contract for multimodal
/// support: twenty-five subjects, each as a photograph, a one-page PDF and a
/// short clip. These tests exercise every file with the same decode,
/// smart-resize, patch and frame-sampling code the server uses. They do not
/// need the text model; the tower test skips when the sidecar is absent.
final class MediaInputTests: XCTestCase {
    private func corpusRoot() -> URL {
        URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("media_test", isDirectory: true)
    }

    private func files(_ directory: String, _ extensionName: String) throws -> [URL] {
        let root = corpusRoot().appendingPathComponent(directory, isDirectory: true)
        let found = try FileManager.default.contentsOfDirectory(
            at: root, includingPropertiesForKeys: nil
        ).filter { $0.pathExtension.lowercased() == extensionName }
        return found.sorted { $0.lastPathComponent < $1.lastPathComponent }
    }

    func testAllCorpusPhotosPreprocess() throws {
        let photos = try files("photos", "jpg")
        XCTAssertEqual(photos.count, 25)
        let config = Qwen38VisionEncoder.config
        for photo in photos {
            let data = try Data(contentsOf: photo)
            let processed = try VisionImage.patches(data: data, config: config)
            XCTAssertGreaterThan(
                processed.grid.mergedTokenCount, 0, photo.lastPathComponent)
            XCTAssertEqual(
                processed.patches.count,
                processed.grid.patchCount * config.patchElements,
                photo.lastPathComponent)
            XCTAssertEqual(
                processed.grid.gridHeight % config.spatialMergeSize, 0,
                photo.lastPathComponent)
            XCTAssertEqual(
                processed.grid.gridWidth % config.spatialMergeSize, 0,
                photo.lastPathComponent)
        }
    }

    func testAllCorpusPDFsRenderAndPreprocess() throws {
        let documents = try files("pdf", "pdf")
        XCTAssertEqual(documents.count, 25)
        let config = Qwen38VisionEncoder.config
        for document in documents {
            let data = try Data(contentsOf: document)
            let pages = try PDFPageRenderer.pageImages(data: data, maxEdge: 512)
            XCTAssertEqual(pages.count, 1, document.lastPathComponent)
            for page in pages {
                let processed = try VisionImage.patches(data: page, config: config)
                XCTAssertGreaterThan(
                    processed.grid.mergedTokenCount, 0, document.lastPathComponent)
            }
        }
    }

    func testAllCorpusVideosSampleAndPreprocess() async throws {
        let clips = try files("videos", "mp4")
        XCTAssertEqual(clips.count, 25)
        let config = Qwen38VisionEncoder.config
        for clip in clips {
            let data = try Data(contentsOf: clip)
            let sampled = try await VideoFrameSampler.sample(video: data)
            XCTAssertGreaterThanOrEqual(
                sampled.frames.count, 4, clip.lastPathComponent)
            XCTAssertEqual(
                sampled.frames.count, sampled.times.count, clip.lastPathComponent)
            let processed = try VideoPreprocessor.patches(
                frames: sampled.frames, config: config)
            XCTAssertGreaterThanOrEqual(processed.gridT, 1, clip.lastPathComponent)
            XCTAssertEqual(
                processed.patches.count,
                processed.gridT * processed.gridH * processed.gridW
                    * config.patchElements,
                clip.lastPathComponent)
        }
    }

    func testVisionTowerEncodesWhenSidecarIsInstalled() throws {
        let packages = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("models/qwen38-flash-next-hybrid", isDirectory: true)
        guard Qwen38VisionEncoder.isAvailable(in: packages) else {
            throw XCTSkip("vision sidecar not installed at \(packages.path)")
        }
        let photo = try XCTUnwrap(try files("photos", "jpg").first)
        let encoded = try Qwen38VisionEncoder.encode(
            image: try Data(contentsOf: photo), packagesRoot: packages)
        XCTAssertGreaterThan(encoded.tokenCount, 0)
        XCTAssertEqual(encoded.hiddenSize, 2_560)
        XCTAssertEqual(encoded.rows.count, encoded.tokenCount * encoded.hiddenSize)
        XCTAssertTrue(encoded.rows.allSatisfy(\.isFinite))
    }

    /// GPU vs CPU oracle on one real photo. Model-gated and opt-in because the
    /// CPU oracle takes tens of seconds.
    func testMetalTowerMatchesCPUOracle() throws {
        guard ProcessInfo.processInfo.environment["TTDD_VISION_PARITY"] == "1" else {
            throw XCTSkip("set TTDD_VISION_PARITY=1 to run the tower oracle")
        }
        let packages = URL(fileURLWithPath: #filePath)
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .deletingLastPathComponent()
            .appendingPathComponent("models/qwen38-flash-next-hybrid", isDirectory: true)
        let sidecar = Qwen38VisionEncoder.sidecar(in: packages)
        guard Qwen38VisionEncoder.isAvailable(in: packages) else {
            throw XCTSkip("vision sidecar not installed at \(sidecar.path)")
        }
        let photo = try XCTUnwrap(
            try files("photos", "jpg").first { $0.lastPathComponent == "cat.jpg" })
        let config = Qwen38VisionEncoder.config
        let processed = try VisionImage.patches(
            data: try Data(contentsOf: photo), config: config)
        let tokens = processed.patches.count / config.patchElements
        let sampler = try VisionPositions.sampler(
            plane: VisionPositions.Plane(
                height: processed.grid.gridHeight,
                width: processed.grid.gridWidth, temporal: 1),
            side: config.positionGridSide, merge: config.spatialMergeSize,
            alignCorners: config.positionAlignCorners)
        let store = try VisionWeightStore(path: sidecar)
        let gpu = try VisionTower(config: config, store: store)
        let gpuRows = try gpu.forward(
            patches: processed.patches, tokens: tokens,
            positionIndices: sampler.indices, positionWeights: sampler.weights,
            positionIDs: sampler.positionIDs)
        let cpu = try VisionTower(config: config, store: store, forceCPU: true)
        let cpuRows = try cpu.forward(
            patches: processed.patches, tokens: tokens,
            positionIndices: sampler.indices, positionWeights: sampler.weights,
            positionIDs: sampler.positionIDs)
        XCTAssertEqual(gpuRows.count, cpuRows.count)
        var maximum: Float = 0
        for index in 0..<gpuRows.count {
            maximum = max(maximum, abs(gpuRows[index] - cpuRows[index]))
        }
        XCTAssertLessThan(maximum, 1e-4, "GPU/CPU tower max |diff| \(maximum)")
    }
}
