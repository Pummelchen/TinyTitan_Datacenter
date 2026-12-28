import Foundation
import TTDDv2

enum V2TestSupport {
    static let ttddRoot = NSHomeDirectory() + "/Downloads/TTDD/"

    static func containedURL(_ path: String) throws -> URL {
        let root = URL(fileURLWithPath: ttddRoot, isDirectory: true)
            .resolvingSymlinksInPath().standardizedFileURL
        let candidate = URL(fileURLWithPath: path)
            .resolvingSymlinksInPath().standardizedFileURL
        let rootPath = root.path.hasSuffix("/") ? root.path : root.path + "/"
        guard candidate.path.hasPrefix(rootPath) else {
            throw NSError(
                domain: "V2TestSupport",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "path must remain under ~/Downloads/TTDD: \(path)"]
            )
        }
        return candidate
    }

    static func nodeDirectory() throws -> (url: URL, manifest: V2NodeManifest, label: String) {
        let env = ProcessInfo.processInfo.environment
        let rank = Int(env["TTDD_RANK"] ?? "0") ?? 0
        let requestedURL = env["TTDD_V2_NODE_DIR"].map { URL(fileURLWithPath: $0) }
            ?? URL(fileURLWithPath: ttddRoot + "models/mistral5nano-v2/node\(rank + 1)", isDirectory: true)
        let url = try containedURL(requestedURL.path)
        let manifestURL = url.appendingPathComponent("manifest_v2.json")
        guard FileManager.default.fileExists(atPath: manifestURL.path) else {
            throw NSError(
                domain: "V2TestSupport",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "missing \(manifestURL.path)"]
            )
        }
        let manifest = try JSONDecoder().decode(
            V2NodeManifest.self,
            from: Data(contentsOf: manifestURL)
        )
        if let rawRank = env["TTDD_RANK"], let expectedRank = Int(rawRank) {
            guard manifest.rank == expectedRank else {
                throw NSError(
                    domain: "V2TestSupport",
                    code: 3,
                    userInfo: [NSLocalizedDescriptionKey: "rank mismatch: TTDD_RANK=\(expectedRank), manifest.rank=\(manifest.rank)"]
                )
            }
        }
        return (url, manifest, manifest.nodeName)
    }
}
