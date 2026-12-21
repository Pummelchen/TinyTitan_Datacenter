import Foundation
import Core
import Package

/// Replays recorded prefill routes to provide the true next-layer expert union
/// for the Phase 0 oracle prefetch ceiling. Missing or invalid route data
/// disables prediction; it can never affect the actual routing computation.
internal final class PrefillRouteOracle {
    private let unions: [Int: [Int: [ExpertKey]]]

    init(root: URL, path: String) throws {
        let root = root.standardizedFileURL
        let candidate: URL
        if path.hasPrefix("/") {
            candidate = URL(fileURLWithPath: path).standardizedFileURL
        } else {
            candidate = root.appending(path: path).standardizedFileURL
        }
        guard candidate.path.hasPrefix(root.path + "/") else {
            throw PackageError.escapingPath(candidate.path)
        }
        let file = try PathContainment.resolveContainedOutputFile(candidate, under: root)
        let data = try Data(contentsOf: file)
        let decoder = JSONDecoder()
        var unions: [Int: [Int: [ExpertKey]]] = [:]
        for line in data.split(separator: 0x0A) {
            guard !line.isEmpty else { continue }
            let record = try decoder.decode(PrefillRouteRecord.self, from: Data(line))
            var experts: Set<UInt16> = []
            for token in record.tokens {
                for expertID in token {
                    guard expertID >= 0, expertID < 512 else { continue }
                    experts.insert(UInt16(expertID))
                }
            }
            let keys = experts.sorted().map {
                ExpertKey(layer: UInt8(record.layer), expert: $0)
            }
            unions[record.batchIndex, default: [:]][record.layer] = keys
        }
        self.unions = unions
    }

    func union(batchIndex: Int, layer: Int) -> [ExpertKey] {
        unions[batchIndex]?[layer] ?? []
    }
}
