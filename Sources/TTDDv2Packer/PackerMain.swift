import Darwin
import Foundation
import TTDDv2

@main
struct PackerMain {
    static func main() {
        setvbuf(stdout, nil, _IOLBF, 0)
        do {
            try runCLI(arguments: Array(CommandLine.arguments.dropFirst()))
        } catch {
            fputs("ttdd-pack-v2 error: \(error)\n", stderr)
            Foundation.exit(1)
        }
    }

    private static func runCLI(arguments: [String]) throws {
        var mode: String?
        var modelRoot: String?
        var hotPath: String?
        var outPath: String?
        var rankOverride: Int?

        var i = 0
        while i < arguments.count {
            let arg = arguments[i]
            switch arg {
            case "--mode":
                guard i + 1 < arguments.count else { throw V2PackerError.invalidArguments("missing value for --mode") }
                mode = arguments[i + 1]
                i += 2
            case "--model-root":
                guard i + 1 < arguments.count else { throw V2PackerError.invalidArguments("missing value for --model-root") }
                modelRoot = arguments[i + 1]
                i += 2
            case "--hot":
                guard i + 1 < arguments.count else { throw V2PackerError.invalidArguments("missing value for --hot") }
                hotPath = arguments[i + 1]
                i += 2
            case "--out":
                guard i + 1 < arguments.count else { throw V2PackerError.invalidArguments("missing value for --out") }
                outPath = arguments[i + 1]
                i += 2
            case "--rank":
                guard i + 1 < arguments.count, let r = Int(arguments[i + 1]), (0..<4).contains(r) else {
                    throw V2PackerError.invalidArguments("--rank must be 0..3")
                }
                rankOverride = r
                i += 2
            case "--help", "-h":
                printUsage()
                return
            default:
                throw V2PackerError.invalidArguments("unknown argument '\(arg)'")
            }
        }

        guard let mode else {
            printUsage()
            throw V2PackerError.invalidArguments("--mode <profile-hot|pack> is required")
        }

        switch mode {
        case "profile-hot":
            guard let modelRoot, let outPath else {
                throw V2PackerError.invalidArguments("--mode profile-hot requires --model-root and --out")
            }
            let t0 = Date()
            let res = try ZipfProfiler.runProfile(
                modelRoot: URL(fileURLWithPath: modelRoot),
                calibrationPerDomain: 1_152,
                holdoutPerDomain: 288,
                captureShortcutSampleCount: 256
            )
            let manifest = res.manifest
            let outURL = URL(fileURLWithPath: outPath)
            try FileManager.default.createDirectory(
                at: outURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let encoder = JSONEncoder()
            encoder.outputFormatting = [.prettyPrinted, .sortedKeys]
            let jsonData = try encoder.encode(manifest)
            try jsonData.write(to: outURL, options: .atomic)

            // Also persist the 256 real `x_sc` router input vectors alongside `top96_experts_per_layer.json`
            // (`shortcut_samples_f32.bin`, `28 * 256 * 3072 * 4 = 88.08 MiB`) so `V2-M0.2` can verify
            // routed-latent cosine >= 0.990 directly on real `V2-M0.1` router inputs!
            if res.capturedSampleCount > 0 && res.capturedShortcutSamples.count == V2Constants.moeBlockCount {
                let sampleURL = outURL.deletingLastPathComponent().appendingPathComponent("shortcut_samples_f32.bin")
                let fd = open(sampleURL.path, O_CREAT | O_TRUNC | O_WRONLY, 0o644)
                if fd >= 0 {
                    _ = fcntl(fd, F_NOCACHE, 1)
                    for blockSamples in res.capturedShortcutSamples {
                        blockSamples.withUnsafeBytes { raw in
                            _ = write(fd, raw.baseAddress, raw.count)
                        }
                    }
                    close(fd)
                }
            }

            let elapsed = Date().timeIntervalSince(t0)
            let sumMXFP4 = manifest.layers.reduce(0) { $0 + $1.mxfp4Count }
            let minCov = manifest.layers.map(\.estimatedCoverage).min() ?? 0.0
            let maxCov = manifest.layers.map(\.estimatedCoverage).max() ?? 0.0
            V2Trace.emit([
                "task": "V2-M0.1",
                "layers": manifest.layers.count,
                "hot_per_layer": manifest.hotCountPerLayer,
                "mxfp4_slots": sumMXFP4,
                "calibration_tokens": manifest.calibrationTokens,
                "holdout_tokens": manifest.holdoutTokens,
                "mean_hot96_coverage": Double(String(format: "%.4f", manifest.meanHoldoutCoverage)) ?? manifest.meanHoldoutCoverage,
                "min_layer_coverage": Double(String(format: "%.4f", minCov)) ?? minCov,
                "max_layer_coverage": Double(String(format: "%.4f", maxCov)) ?? maxCov,
                "elapsed_s": Double(String(format: "%.2f", elapsed)) ?? elapsed
            ])
            guard manifest.layers.count == V2Constants.moeBlockCount,
                  sumMXFP4 == V2Constants.pinnedMXFP4Slots,
                  manifest.meanHoldoutCoverage >= 0.72
            else {
                throw V2PackerError.validationFailure(
                    "V2-M0.1 gate failed: layers=\(manifest.layers.count) mxfp4=\(sumMXFP4) mean_hot96_coverage=\(manifest.meanHoldoutCoverage)"
                )
            }

        case "pack":
            guard let modelRoot, let hotPath, let outPath else {
                throw V2PackerError.invalidArguments("--mode pack requires --model-root, --hot, and --out")
            }
            let rank = try rankOverride ?? detectLocalRank(modelRoot: URL(fileURLWithPath: modelRoot))
            try V2ArtifactWriter.packNode(
                modelRoot: URL(fileURLWithPath: modelRoot),
                hotManifestURL: URL(fileURLWithPath: hotPath),
                outputRoot: URL(fileURLWithPath: outPath),
                rank: rank
            )

        default:
            throw V2PackerError.invalidArguments("unsupported --mode '\(mode)' (expected profile-hot or pack)")
        }
    }

    private static func detectLocalRank(modelRoot: URL) throws -> Int {
        var hostBuf = [CChar](repeating: 0, count: 256)
        if gethostname(&hostBuf, hostBuf.count) == 0 {
            let len = hostBuf.firstIndex(of: 0) ?? hostBuf.count
            let bytes = hostBuf.prefix(len).map { UInt8(bitPattern: $0) }
            let host = String(decoding: bytes, as: UTF8.self).lowercased()
            for r in 0..<4 {
                if host.hasPrefix("node\(r + 1)") {
                    return r
                }
            }
        }
        for r in 0..<4 {
            let p = modelRoot.appendingPathComponent("node\(r + 1)/manifest.json").path
            if FileManager.default.fileExists(atPath: p) {
                return r
            }
        }
        throw V2PackerError.invalidArguments("could not detect local rank 0..3; pass --rank <0..3>")
    }

    private static func printUsage() {
        print("""
        Usage:
          ttdd-pack-v2 --mode profile-hot --model-root <mistral5nano-fast> --out <top96_experts_per_layer.json>
          ttdd-pack-v2 --mode pack --model-root <mistral5nano-fast> --hot <top96_experts_per_layer.json> --out <mistral5nano-v2> [--rank 0..3]
        """)
    }
}
