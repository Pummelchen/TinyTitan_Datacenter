import Foundation
import Core
import Package

internal struct PrefillRouteRecord: Codable, Equatable, Sendable {
    let request: String
    let batchIndex: Int
    let layer: Int
    let startPosition: Int
    let tokens: [[Int]]
    let weights: [[Float]]? = nil
}

/// Buffers rank-0 prefill routing records and writes one JSONL file at the end
/// of the request. The recorder is diagnostic-only and never changes routing or
/// cache residency.
internal final class PrefillRouteRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let outputURL: URL
    private let requestID: String
    private var batchIndex = -1
    private var entries: [PrefillRouteRecord] = []

    /// Returns nil on ranks other than node1, and when the path is not contained
    /// under the supplied TTDD root. The caller gets an error for an invalid path.
    init?(
        root: URL,
        path: String,
        rank: Rank,
        requestID: String = UUID().uuidString
    ) throws {
        guard rank == .zero else { return nil }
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
        self.outputURL = try PathContainment.resolveContainedOutputFile(candidate, under: root)
        self.requestID = requestID
    }

    func record(layer: Int, startPosition: Int, routes: [[UnshardedRoute]]) {
        lock.lock()
        defer { lock.unlock() }
        if layer == 0 {
            batchIndex += 1
        } else if batchIndex < 0 {
            batchIndex = 0
        }
        entries.append(
            PrefillRouteRecord(
                request: requestID,
                batchIndex: batchIndex,
                layer: layer,
                startPosition: startPosition,
                tokens: routes.map { $0.map(\.expertID) },
                weights: routes.map { $0.map(\.weight) }
            ))
    }

    func flush() throws {
        lock.lock()
        let records = entries
        entries.removeAll(keepingCapacity: true)
        lock.unlock()
        guard !records.isEmpty else { return }
        let encoder = JSONEncoder()
        encoder.outputFormatting = [.sortedKeys]
        var data = Data()
        for record in records {
            data.append(try encoder.encode(record))
            data.append(0x0A)
        }
        try data.write(to: outputURL, options: .atomic)
    }
}
