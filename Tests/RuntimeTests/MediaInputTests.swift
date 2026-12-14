import Foundation
import ImageIO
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

    func testDecodeEnforcesLongEdgeLimit() throws {
        let photo = try XCTUnwrap(files("photos", "jpg").first)
        let data = try Data(contentsOf: photo)
        for limit in [-1, 0, 8_193] {
            XCTAssertThrowsError(try VisionImage.decode(data, maxPixelSize: limit)) { error in
                guard case VisionTowerError.badGeometry = error else {
                    return XCTFail("Expected invalid geometry for limit \(limit)")
                }
            }
        }
        let decoded = try VisionImage.decode(data, maxPixelSize: 64)
        XCTAssertLessThanOrEqual(max(decoded.width, decoded.height), 64)
        XCTAssertGreaterThan(min(decoded.width, decoded.height), 0)
        XCTAssertEqual(decoded.bytes.count, decoded.width * decoded.height * 3)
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

    func testPDFPageEdgeDefaultsTo1024AndHonoursTheKnob() {
        XCTAssertEqual(PDFPageRenderer.defaultMaxEdge, 1_024)
        XCTAssertEqual(PDFPageRenderer.configuredMaxEdge(environment: [:]), 1_024)
        XCTAssertEqual(
            PDFPageRenderer.configuredMaxEdge(environment: ["TTDD_PDF_PAGE_EDGE": "512"]), 512)
        XCTAssertEqual(
            PDFPageRenderer.configuredMaxEdge(environment: ["TTDD_PDF_PAGE_EDGE": "1536"]), 1_536)
        // Out of range or unparseable values keep the default.
        XCTAssertEqual(
            PDFPageRenderer.configuredMaxEdge(environment: ["TTDD_PDF_PAGE_EDGE": "100"]), 1_024)
        XCTAssertEqual(
            PDFPageRenderer.configuredMaxEdge(environment: ["TTDD_PDF_PAGE_EDGE": "4096"]), 1_024)
        XCTAssertEqual(
            PDFPageRenderer.configuredMaxEdge(environment: ["TTDD_PDF_PAGE_EDGE": "big"]), 1_024)
    }

    func testVideoFramesDecodeAtTwiceTheirShareOfThePixelBudget() {
        let budget = VideoPreprocessor.defaultMaxPixels
        // 768 frames: 1024 px each -> sqrt 32, doubled 64, floored at 256.
        XCTAssertEqual(
            VideoFrameSampler.boundedFrameEdge(maxPixels: budget, frameCount: 768), 256)
        // 4 frames: 196 608 px each -> sqrt ~443.4, doubled ~887.
        XCTAssertEqual(
            VideoFrameSampler.boundedFrameEdge(maxPixels: budget, frameCount: 4), 887)
        // One frame: ~1774, still under the 2048 ceiling.
        XCTAssertEqual(
            VideoFrameSampler.boundedFrameEdge(maxPixels: budget, frameCount: 1), 1_774)
        // A generous budget is capped at 2048, not a 4K bitmap.
        XCTAssertEqual(
            VideoFrameSampler.boundedFrameEdge(maxPixels: budget * 16, frameCount: 1), 2_048)
    }

    func testCorpusPDFRendersAtTheConfiguredEdge() throws {
        let pdfs = try files("pdf", "pdf")
        guard let first = pdfs.first else { throw XCTSkip("no PDF fixtures") }
        let data = try Data(contentsOf: first)
        let pages = try PDFPageRenderer.pageImages(data: data, maxEdge: 1_024)
        XCTAssertEqual(pages.count, 1)
        let source = try XCTUnwrap(CGImageSourceCreateWithData(pages[0] as CFData, nil))
        let width = try XCTUnwrap(
            CGImageSourceCopyPropertiesAtIndex(source, 0, nil)
                .flatMap { ($0 as NSDictionary)[kCGImagePropertyPixelWidth] as? Int })
        let height = try XCTUnwrap(
            CGImageSourceCopyPropertiesAtIndex(source, 0, nil)
                .flatMap { ($0 as NSDictionary)[kCGImagePropertyPixelHeight] as? Int })
        XCTAssertEqual(max(width, height), 1_024)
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
