import Foundation
import Core
import Package

internal struct PrefillPredictionRecord: Codable, Equatable, Sendable {
    let batchIndex: Int
    let layer: Int
    let startPosition: Int
    let logits: [[Float]]
}

/// Buffers rank-0 GPU lookahead-predictor logits for offline recall analysis.
internal final class PrefillPredictionRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let outputURL: URL
    private var entries: [PrefillPredictionRecord] = []

    init?(root: URL, path: String, rank: Rank) throws {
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
    }

    func record(batchIndex: Int, layer: Int, startPosition: Int, logits: [[Float]]) {
        lock.lock()
        entries.append(
            PrefillPredictionRecord(
                batchIndex: batchIndex, layer: layer, startPosition: startPosition,
                logits: logits))
        lock.unlock()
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
