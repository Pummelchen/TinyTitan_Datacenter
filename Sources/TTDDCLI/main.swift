import Foundation
import TTDDCore
import TTDDPackage
import TTDDTransport
import TTDDMetal
import TTDDPacker

/// TTDD Plan V3 local diagnostics and package assembly.
@main
struct TTDDCLI {
    static func main() {
        let args = Array(CommandLine.arguments.dropFirst())
        guard let subcommand = args.first else {
            printUsage()
            return
        }
        switch subcommand {
        case "info":
            let layout = SlicedExpertLayout()
            let sample = (try? layout.routedSlices(layer: 0, expert: 0)) ?? []
            print("TTDD Plan V3 CLI (Swift 6.4)")
            print("  Package format version : \(NodePackageManifest.currentFormatVersion)")
            print("  Wire protocol version  : \(WireFrameHeader.protocolVersion)")
            print("  Expert slice channels  : \(sample.map(\.channelCount))")
            print("  Aligned slice bytes    : \(SlicedExpertLayout.aligned128ChannelBytes) B (128 ch) / \(SlicedExpertLayout.aligned192ChannelBytes) B (192 ch)")
        case "pack":
            do {
                let options = try parsePackOptions(Array(args.dropFirst()))
                let packages = try V3Packer.pack(
                    sourceDirectory: URL(fileURLWithPath: options.source),
                    outputRootDirectory: URL(fileURLWithPath: options.output),
                    progress: { progress in
                        if progress.completed == progress.total || progress.completed == 1
                            || progress.completed % 128 == 0 {
                            fputs("pack \(progress.stage) \(progress.completed)/\(progress.total)\n", stderr)
                        }
                    }
                )
                fputs("pack complete: \(packages.count) verified packages\n", stderr)
            } catch {
                fputs("pack failed: \(error)\n", stderr)
                exit(1)
            }
        case "metal-check":
            do {
                let ctx = try MetalContext()
                let maxGiB = Double(ctx.device.recommendedMaxWorkingSetSize) / 1_073_741_824.0
                print("Metal OK: \(ctx.device.name) (recommendedMaxWorkingSetSize = \(String(format: "%.3f", maxGiB)) GiB)")
            } catch {
                fputs("Metal check failed: \(error)\n", stderr)
                exit(1)
            }
        default:
            printUsage()
            exit(1)
        }
    }

    static func parsePackOptions(_ args: [String]) throws -> (source: String, output: String) {
        var source: String?
        var output: String?
        var index = 0
        while index < args.count {
            let flag = args[index]
            guard flag == "--source" || flag == "--output", index + 1 < args.count else {
                throw V3PackerError.ioFailed("usage: ttdd pack --source <verified-ssdai> --output <local-root>")
            }
            let value = args[index + 1]
            guard !value.isEmpty, !value.hasPrefix("--") else {
                throw V3PackerError.ioFailed("missing value for \(flag)")
            }
            if flag == "--source" {
                guard source == nil else { throw V3PackerError.ioFailed("duplicate --source") }
                source = value
            } else {
                guard output == nil else { throw V3PackerError.ioFailed("duplicate --output") }
                output = value
            }
            index += 2
        }
        guard let source, let output else {
            throw V3PackerError.ioFailed("both --source and --output are required")
        }
        return (source, output)
    }

    static func printUsage() {
        print("""
        Usage: ttdd <command>
          info          Print Plan V3 geometry, format, and protocol versions
          pack          Pack --source <verified-ssdai> into --output <local-root>
          metal-check   Verify Metal device and compile Plan V3 shader pipelines
        """)
    }
}
