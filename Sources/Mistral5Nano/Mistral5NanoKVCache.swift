import Foundation

public protocol Mistral5NanoKVCacheStorage: AnyObject {
    var count: Int { get }
    func append(keyBF16: Data, valueBF16: Data) throws
    func readRows(_ indices: [Int]) throws -> (keys: Data, values: Data)
    func reset()
    func snapshotAllRows() throws -> (keys: Data, values: Data)
}

public extension Mistral5NanoKVCacheStorage {
    func snapshotAllRows() throws -> (keys: Data, values: Data) {
        try readRows(Array(0..<count))
    }
}

/// In-memory sparse KV rows. Rows are 256 BF16 key values then 256 BF16 value
/// values.
public final class Mistral5NanoMemoryKVCacheStorage: Mistral5NanoKVCacheStorage {
    private var keys = Data()
    private var values = Data()
    private var rows = 0

    public init() {}

    public var count: Int { rows }

    public func append(keyBF16: Data, valueBF16: Data) throws {
        guard keyBF16.count == 256 * 2, valueBF16.count == 256 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV row must contain 256 BF16 keys and values")
        }
        keys.append(keyBF16)
        values.append(valueBF16)
        rows += 1
    }

    public func readRows(
        _ indices: [Int]
    ) throws -> (keys: Data, values: Data) {
        var outKeys = Data()
        var outValues = Data()
        outKeys.reserveCapacity(indices.count * 256 * 2)
        outValues.reserveCapacity(indices.count * 256 * 2)
        for index in indices {
            guard index >= 0, index < rows else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse KV row \(index) is out of range")
            }
            let offset = index * 256 * 2
            outKeys.append(keys.subdata(in: offset..<(offset + 256 * 2)))
            outValues.append(values.subdata(in: offset..<(offset + 256 * 2)))
        }
        return (outKeys, outValues)
    }

    public func snapshotAllRows() throws -> (keys: Data, values: Data) {
        (keys, values)
    }

    public func restoreAllRows(
        keys: Data, values: Data, rowCount: Int
    ) throws {
        guard rowCount >= 0,
            keys.count == rowCount * 256 * 2,
            values.count == rowCount * 256 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV snapshot has inconsistent row geometry")
        }
        self.keys = keys
        self.values = values
        self.rows = rowCount
    }

    public func reset() {
        keys = Data()
        values = Data()
        rows = 0
    }
}

/// File-backed selected-row sparse KV cache. One 1024-byte record per token
/// holds a 512-byte BF16 key row and a 512-byte BF16 value row.
public final class Mistral5NanoFileKVCacheStorage: Mistral5NanoKVCacheStorage {
    public let url: URL
    public let maximumRows: Int?
    private let handle: FileHandle
    private var rows = 0

    public init(url: URL, maximumRows: Int? = nil) throws {
        self.url = url
        self.maximumRows = maximumRows
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: parent, withIntermediateDirectories: true)
        if !FileManager.default.fileExists(atPath: url.path) {
            guard FileManager.default.createFile(atPath: url.path, contents: nil)
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot create sparse KV cache \(url.path)")
            }
        }
        let handle = try FileHandle(forUpdating: url)
        try handle.truncate(atOffset: 0)
        self.handle = handle
    }

    deinit {
        try? handle.close()
    }

    public var count: Int { rows }

    public func append(keyBF16: Data, valueBF16: Data) throws {
        guard keyBF16.count == 256 * 2, valueBF16.count == 256 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV row must contain 256 BF16 keys and values")
        }
        if let maximumRows, rows >= maximumRows {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV cache reached its row limit")
        }
        try handle.seekToEnd()
        try handle.write(contentsOf: keyBF16)
        try handle.write(contentsOf: valueBF16)
        rows += 1
    }

    public func readRows(
        _ indices: [Int]
    ) throws -> (keys: Data, values: Data) {
        var outKeys = Data()
        var outValues = Data()
        outKeys.reserveCapacity(indices.count * 256 * 2)
        outValues.reserveCapacity(indices.count * 256 * 2)
        var cursor = 0
        while cursor < indices.count {
            let start = indices[cursor]
            guard start >= 0, start < rows else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse KV row \(start) is out of range")
            }
            var end = start
            while cursor + 1 < indices.count, indices[cursor + 1] == end + 1 {
                cursor += 1
                end += 1
            }
            let count = end - start + 1
            try handle.seek(toOffset: UInt64(start) * 1024)
            guard let records = try handle.read(upToCount: count * 1024),
                records.count == count * 1024
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "short sparse KV cache read")
            }
            for row in 0..<count {
                let base = row * 1024
                outKeys.append(records[base..<(base + 256 * 2)])
                outValues.append(records[(base + 256 * 2)..<(base + 1024)])
            }
            cursor += 1
        }
        return (outKeys, outValues)
    }

    public func reset() {
        try? handle.truncate(atOffset: 0)
        rows = 0
    }

    public func setRowsForAudit(_ newRows: Int) throws {
        guard newRows >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "negative audit KV row count")
        }
        if let maximumRows, newRows > maximumRows {
            throw Mistral5NanoMetalError.invalidBuffer(
                "audit KV row count exceeds the per-rank limit")
        }
        try handle.truncate(atOffset: UInt64(newRows) * 1024)
        rows = newRows
    }
}
