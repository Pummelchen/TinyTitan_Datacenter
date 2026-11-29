import Foundation
import TTDDCore
import TTDDPackage
import TTDDTransport
import TTDDMetal

/// TTDD Plan V3 CLI entry point (M5-1).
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

    static func printUsage() {
        print("""
        Usage: ttdd <command>
          info          Print Plan V3 geometry, format, and protocol versions
          metal-check   Verify Metal device and compile Plan V3 shader pipelines
        """)
    }
}
