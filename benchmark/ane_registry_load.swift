import Foundation

@main
enum ANERegistryLoad {
    static func main() async {
        do {
            let args = CommandLine.arguments
            guard args.count == 4, let rank = Int(args[2]) else {
                throw ANEPrefillError.invalidInput
            }
            let config = try ANEPrefillLoadConfig(
                artifactsRoot: URL(fileURLWithPath: args[1], isDirectory: true),
                rank: rank,
                packageDigest: args[3]
            )
            let registry = try await ANEPrefillArtifactIndex.load(config, layers: [0, 3])
            struct Report: Encodable {
                let rank: Int
                let loadedPartitions: Int
            }
            print(String(decoding: try JSONEncoder().encode(Report(rank: rank, loadedPartitions: registry.count)), as: UTF8.self))
            guard registry.count == 15 else { throw ANEPrefillError.invalidModel("partition count") }
        } catch {
            FileHandle.standardError.write(Data("ANE registry load failed: \(error)\n".utf8))
            exit(EXIT_FAILURE)
        }
    }
}
