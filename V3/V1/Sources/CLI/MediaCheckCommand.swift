import Core
import Foundation
import Runtime

/// `ttdd media-check` decodes and preprocesses the multimodal fixture corpus
/// with the same code the server uses, and optionally runs the vision tower.
///
/// It is deliberately independent of the text model: on the 8 GB nodes the
/// tower has to be qualified on its own, and a text decode in the same process
/// would compete for the expert cache. The default is preprocessing only; the
/// tower runs when `--encode` is given and the sidecar is installed.
public enum MediaCheckCommand {
    struct Options {
        var corpus = "media_test"
        var packagesRoot = "models/qwen38-flash-next-hybrid"
        var encode = false
        var requireEncode = false
        var jsonPath: String?
        /// Follows the server default (`TTDD_PDF_PAGE_EDGE`, else 1024).
        var maxEdge = PDFPageRenderer.configuredMaxEdge()
        var shardIndex = 0
        var shardCount = 1
        var parity = false
    }

    enum Kind: String, Codable {
        case image, pdf, video
    }

    struct FileResult: Codable {
        var path: String
        var kind: Kind
        var bytes: Int
        var ok: Bool
        var error: String?
        var width: Int?
        var height: Int?
        var pages: Int?
        var frames: Int?
        var groups: Int?
        var tokenCount: Int?
        var encodedTokenCount: Int?
        var hiddenSize: Int?
        var rowsSHA256: String?
        var parityMaxDiff: Float?
        var preprocessMilliseconds: Double?
        var encodeMilliseconds: Double?
        var footprintBytes: UInt64?
    }

    struct Report: Codable {
        var schemaVersion: Int
        var corpus: String
        var packagesRoot: String
        var sidecar: String?
        var sidecarAvailable: Bool
        var backend: String
        var requestedEncode: Bool
        var encodeAvailable: Bool
        var files: [FileResult]
        var failures: Int
    }

    static let imageExtensions: Set<String> = ["jpg", "jpeg", "png", "heic", "tif", "tiff"]
    static let videoExtensions: Set<String> = ["mp4", "mov", "m4v"]

    public static func run(arguments: [String]) async throws {
        let options = try parse(arguments)
        let corpus = URL(fileURLWithPath: options.corpus, isDirectory: true)
        let packagesRoot = URL(fileURLWithPath: options.packagesRoot, isDirectory: true)
        let sidecar = Qwen38VisionEncoder.sidecar(in: packagesRoot)
        let available = Qwen38VisionEncoder.isAvailable(in: packagesRoot)
        if options.encode && !available {
            throw RunModelCLIError.invalidOptionValue(
                "--encode",
                "vision sidecar not installed at \(sidecar.path); run tools/extract_qwen38_vision.py")
        }

        let files = try discover(corpus)
        guard !files.isEmpty else {
            throw RunModelCLIError.invalidOptionValue(
                "--corpus", "no jpg/jpeg/png/pdf/mp4 files under \(corpus.path)")
        }
        let shard = files.enumerated()
            .filter { $0.offset % options.shardCount == options.shardIndex }
            .map(\.element)

        var results: [FileResult] = []
        results.reserveCapacity(shard.count)
        for file in shard {
            let result = await check(
                file: file, options: options, sidecar: sidecar,
                available: available)
            results.append(result)
            let status = result.ok ? "ok" : "FAIL"
            var detail = ""
            if let tokens = result.encodedTokenCount ?? result.tokenCount {
                detail += " tokens=\(tokens)"
            }
            if let pages = result.pages { detail += " pages=\(pages)" }
            if let frames = result.frames { detail += " frames=\(frames)" }
            if let ms = result.encodeMilliseconds {
                detail += String(format: " encode=%.0fms", ms)
            } else if let ms = result.preprocessMilliseconds {
                detail += String(format: " prep=%.0fms", ms)
            }
            if let footprint = result.footprintBytes {
                detail += String(format: " footprint=%.1fMiB", Double(footprint) / 1_048_576)
            }
            if let error = result.error { detail += " error=\(error)" }
            print("[\(status)] \(result.path)\(detail)")
        }

        let failures = results.filter { !$0.ok }.count
        let report = Report(
            schemaVersion: 1, corpus: corpus.path, packagesRoot: packagesRoot.path,
            sidecar: sidecar.path, sidecarAvailable: available,
            backend: Qwen38VisionEncoder.backend(packagesRoot: packagesRoot),
            requestedEncode: options.encode, encodeAvailable: available,
            files: results, failures: failures)
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
        let data = try encoder.encode(report)
        if let path = options.jsonPath {
            try data.write(to: URL(fileURLWithPath: path), options: .atomic)
        } else {
            print(String(decoding: data, as: UTF8.self))
        }
        print(
            "media-check: \(results.count - failures)/\(results.count) ok, "
                + "sidecar=\(available ? "present" : "missing"), "
                + "backend=\(Qwen38VisionEncoder.backend(packagesRoot: packagesRoot)), "
                + "encode=\(options.encode ? "requested" : "off")")
        if failures > 0 { exit(1) }
        if options.requireEncode && !available { exit(1) }
    }

    private static func discover(_ root: URL) throws -> [URL] {
        let keys: [URLResourceKey] = [.isRegularFileKey]
        guard
            let enumerator = FileManager.default.enumerator(
                at: root, includingPropertiesForKeys: keys,
                options: [.skipsHiddenFiles])
        else {
            throw RunModelCLIError.invalidOptionValue("--corpus", "cannot read \(root.path)")
        }
        var files: [URL] = []
        for case let url as URL in enumerator {
            guard (try? url.resourceValues(forKeys: Set(keys)))?.isRegularFile == true else {
                continue
            }
            let ext = url.pathExtension.lowercased()
            if imageExtensions.contains(ext) || videoExtensions.contains(ext) || ext == "pdf" {
                files.append(url)
            }
        }
        return files.sorted { $0.path < $1.path }
    }

    private static func kind(of url: URL) -> Kind {
        let ext = url.pathExtension.lowercased()
        if ext == "pdf" { return .pdf }
        if videoExtensions.contains(ext) { return .video }
        return .image
    }

    private static func check(
        file: URL, options: Options, sidecar: URL, available: Bool
    ) async -> FileResult {
        let kind = kind(of: file)
        var result = FileResult(
            path: file.path, kind: kind, bytes: 0, ok: false, error: nil)
        do {
            let data = try Data(contentsOf: file)
            result.bytes = data.count
            let start = DispatchTime.now().uptimeNanoseconds
            switch kind {
            case .image:
                let preprocessed = try VisionImage.patches(
                    data: data, config: Qwen38VisionEncoder.config)
                let patch = Qwen38VisionEncoder.config.patchSize
                result.width = preprocessed.grid.gridWidth * patch
                result.height = preprocessed.grid.gridHeight * patch
                result.tokenCount = preprocessed.grid.mergedTokenCount
                result.preprocessMilliseconds =
                    Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                if options.encode && available {
                    let encoded = try Qwen38VisionEncoder.encode(
                        image: data,
                        packagesRoot: URL(
                            fileURLWithPath: options.packagesRoot, isDirectory: true))
                    result.encodedTokenCount = encoded.tokenCount
                    result.hiddenSize = encoded.hiddenSize
                    result.rowsSHA256 = hash(encoded.rows)
                    result.encodeMilliseconds =
                        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                    if options.parity {
                        result.parityMaxDiff = try parityCheck(
                            processed: preprocessed, sidecar: sidecar,
                            config: Qwen38VisionEncoder.config)
                        if let diff = result.parityMaxDiff, diff >= 1e-4 {
                            throw VisionTowerError.badGeometry(
                                "GPU/CPU tower max |diff| \(diff) exceeds 1e-4")
                        }
                    }
                }
            case .pdf:
                let pages = try PDFPageRenderer.pageImages(
                    data: data, maxEdge: options.maxEdge)
                result.pages = pages.count
                var tokens = 0
                for page in pages {
                    tokens += try VisionImage.patches(
                        data: page, config: Qwen38VisionEncoder.config
                    ).grid.mergedTokenCount
                }
                result.tokenCount = tokens
                result.preprocessMilliseconds =
                    Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                if options.encode && available {
                    let encoded = try Qwen38VisionEncoder.encode(
                        pdf: data,
                        packagesRoot: URL(
                            fileURLWithPath: options.packagesRoot, isDirectory: true))
                    result.encodedTokenCount = encoded.reduce(0) { $0 + $1.tokenCount }
                    result.hiddenSize = encoded.first?.hiddenSize
                    result.rowsSHA256 = hash(encoded.flatMap(\.rows))
                    result.encodeMilliseconds =
                        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                }
            case .video:
                let sampled = try await VideoFrameSampler.sample(video: data)
                result.frames = sampled.frames.count
                let preprocessed = try VideoPreprocessor.patches(
                    frames: sampled.frames, config: Qwen38VisionEncoder.config)
                result.groups = preprocessed.gridT
                result.tokenCount =
                    preprocessed.gridT * preprocessed.gridH
                    * preprocessed.gridW / Qwen38VisionEncoder.config.mergeUnit
                result.width = preprocessed.gridW * Qwen38VisionEncoder.config.patchSize
                result.height = preprocessed.gridH * Qwen38VisionEncoder.config.patchSize
                result.preprocessMilliseconds =
                    Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                if options.encode && available {
                    let encoded = try await Qwen38VisionEncoder.encode(
                        video: data,
                        packagesRoot: URL(
                            fileURLWithPath: options.packagesRoot, isDirectory: true))
                    result.encodedTokenCount = encoded.totalTokenCount
                    result.hiddenSize = encoded.hiddenSize
                    result.rowsSHA256 = hash(encoded.rows)
                    result.encodeMilliseconds =
                        Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000
                }
            }
            result.footprintBytes = SessionState.currentPhysicalFootprintBytes()
            result.ok = true
        } catch {
            result.error = "\(error)"
            result.footprintBytes = SessionState.currentPhysicalFootprintBytes()
        }
        return result
    }

    /// Runs the same patches through the GPU tower and the CPU oracle and
    /// returns the maximum absolute difference. Images only; the CPU oracle is
    /// too slow for a multi-frame clip.
    private static func parityCheck(
        processed: (patches: [Float], grid: VisionPreprocessor.PatchGrid),
        sidecar: URL, config: VisionTowerConfig
    ) throws -> Float {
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
        guard gpuRows.count == cpuRows.count else {
            throw VisionTowerError.badGeometry("tower outputs differ in length")
        }
        var maximum: Float = 0
        for index in 0..<gpuRows.count {
            maximum = max(maximum, abs(gpuRows[index] - cpuRows[index]))
        }
        return maximum
    }

    private static func hash(_ rows: [Float]) -> String {
        let data = rows.withUnsafeBytes { Data($0) }
        return Digest.sha256(data).hex
    }

    private static func parse(_ arguments: [String]) throws -> Options {
        var options = Options()
        var index = 0
        while index < arguments.count {
            let argument = arguments[index]
            func value() throws -> String {
                guard index + 1 < arguments.count else {
                    throw RunModelCLIError.invalidOptionValue(argument, "missing value")
                }
                index += 1
                return arguments[index]
            }
            switch argument {
            case "--corpus":
                options.corpus = try value()
            case "--packages":
                options.packagesRoot = try value()
            case "--json":
                options.jsonPath = try value()
            case "--max-edge":
                guard let edge = Int(try value()), edge > 0 else {
                    throw RunModelCLIError.invalidOptionValue(argument, "expected positive integer")
                }
                options.maxEdge = edge
            case "--shard":
                let raw = try value()
                let parts = raw.split(separator: "/")
                guard parts.count == 2, let index = Int(parts[0]),
                    let count = Int(parts[1]), count > 0, index >= 0, index < count
                else {
                    throw RunModelCLIError.invalidOptionValue(
                        argument, "expected <index>/<count>")
                }
                options.shardIndex = index
                options.shardCount = count
            case "--encode":
                options.encode = true
            case "--require-encode":
                options.requireEncode = true
                options.encode = true
            case "--parity":
                options.parity = true
            case "--help", "-h":
                printUsage()
                exit(0)
            default:
                throw RunModelCLIError.invalidOptionValue(argument, "unknown media-check option")
            }
            index += 1
        }
        return options
    }

    static func printUsage() {
        print(
            """
            Usage: ttdd media-check [options]
              --corpus <dir>      Media corpus root (default: media_test)
              --packages <dir>    Package root holding vision/vision_weights.safetensors
              --encode            Run the vision tower (requires the sidecar)
              --require-encode    Fail if the sidecar is missing
              --parity            Compare the GPU tower against the CPU oracle (images)
              --json <path>       Write the JSON report instead of stdout
              --max-edge <px>     PDF render longest edge (default: 1024, or TTDD_PDF_PAGE_EDGE)
              --shard <i>/<n>     Process only every n-th sorted file starting at i
            """)
    }
}
