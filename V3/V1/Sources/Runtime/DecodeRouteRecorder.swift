import Foundation
import Core
import Package

internal struct DecodeRouteRecord: Codable, Equatable, Sendable {
    let position: Int
    let layers: [[Int]]
}

internal final class DecodeRouteRecorder: @unchecked Sendable {
    private let lock = NSLock()
    private let fileHandle: FileHandle
    private var currentPosition = -1
    private var layers: [[Int]] = []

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
        let output = try PathContainment.resolveContainedOutputFile(candidate, under: root)
        try Data().write(to: output, options: .atomic)
        self.fileHandle = try FileHandle(forWritingTo: output)
    }

    deinit {
        try? fileHandle.close()
    }

    func record(layer: Int, position: Int, routes: [UnshardedRoute]) {
        lock.lock()
        defer { lock.unlock() }
        if layer == 0 {
            currentPosition = position
            layers.removeAll(keepingCapacity: true)
        } else if currentPosition != position {
            currentPosition = position
            layers.removeAll(keepingCapacity: true)
        }
        layers.append(routes.map(\.expertID))
        guard layer == 47 else { return }
        let record = DecodeRouteRecord(position: position, layers: layers)
        guard let data = try? JSONEncoder().encode(record) else { return }
        fileHandle.write(data)
        fileHandle.write(Data([0x0A]))
        _ = try? fileHandle.synchronize()
    }
}

internal final class DecodeRouteOracle {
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
            let record = try decoder.decode(DecodeRouteRecord.self, from: Data(line))
            for (layer, token) in record.layers.enumerated() {
                let experts = token.sorted().map {
                    ExpertKey(layer: UInt8(layer), expert: UInt16($0))
                }
                unions[record.position, default: [:]][layer] = experts
            }
        }
        self.unions = unions
    }

    func union(position: Int, layer: Int) -> [ExpertKey] {
        unions[position]?[layer] ?? []
    }
}
