import Darwin
import Foundation

public protocol Mistral5NanoKVCacheStorage: AnyObject {
    var count: Int { get }
    func append(keyBF16: Data, valueBF16: Data) throws
    func readRows(_ indices: [Int]) throws -> (keys: Data, values: Data)
    func reset()
    func truncate(to rowCount: Int) throws
    func snapshotAllRows() throws -> (keys: Data, values: Data)
}

public extension Mistral5NanoKVCacheStorage {
    func snapshotAllRows() throws -> (keys: Data, values: Data) {
        try readRows(Array(0..<count))
    }

    func truncate(to rowCount: Int) throws {
        if rowCount == 0 {
            reset()
        } else if rowCount != count {
            throw Mistral5NanoMetalError.invalidBuffer(
                "KV cache storage does not support non-zero truncation to \(rowCount)")
        }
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

    public func truncate(to rowCount: Int) throws {
        guard rowCount >= 0, rowCount <= rows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid memory KV truncate count \(rowCount) (rows=\(rows))")
        }
        let byteLimit = rowCount * 256 * 2
        if keys.count > byteLimit { keys.removeSubrange(byteLimit..<keys.count) }
        if values.count > byteLimit { values.removeSubrange(byteLimit..<values.count) }
        rows = rowCount
    }
}

/// File-backed selected-row sparse KV cache (`NB-131`).
/// One 1024-byte record per token holds a 512-byte BF16 key row and a 512-byte BF16 value row.
/// Uses `F_NOCACHE` `pread`/`pwrite` with a synchronization lock so concurrent readers never race
/// a shared file offset and macOS Unified Buffer Cache is never polluted.
public final class Mistral5NanoFileKVCacheStorage: Mistral5NanoKVCacheStorage {
    public let url: URL
    public let maximumRows: Int?
    private let lock = NSLock()
    private var fd: Int32
    private var rows = 0

    public init(url: URL, maximumRows: Int? = nil) throws {
        self.url = url
        self.maximumRows = maximumRows
        let parent = url.deletingLastPathComponent()
        try FileManager.default.createDirectory(
            at: parent, withIntermediateDirectories: true)
        let opened = Darwin.open(
            url.path,
            O_RDWR | O_CREAT | O_TRUNC,
            S_IRUSR | S_IWUSR
        )
        guard opened >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot open sparse KV cache \(url.path): errno \(errno)")
        }
        _ = Darwin.fcntl(opened, F_NOCACHE, 1)
        self.fd = opened
    }

    deinit {
        lock.lock()
        let activeFD = fd
        fd = -1
        lock.unlock()
        if activeFD >= 0 {
            Darwin.close(activeFD)
        }
    }

    public var count: Int {
        lock.lock()
        let current = rows
        lock.unlock()
        return current
    }

    public func append(keyBF16: Data, valueBF16: Data) throws {
        guard keyBF16.count == 256 * 2, valueBF16.count == 256 * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV row must contain 256 BF16 keys and values")
        }
        var record = Data(capacity: 1024)
        record.append(keyBF16)
        record.append(valueBF16)

        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV cache is closed")
        }
        if let maximumRows, rows >= maximumRows {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse KV cache reached its row limit")
        }
        let targetOffset = off_t(rows) * 1024
        try record.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            var written = 0
            while written < 1024 {
                let n = Darwin.pwrite(fd, base.advanced(by: written), 1024 - written, targetOffset + off_t(written))
                if n < 0 {
                    if errno == EINTR { continue }
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse KV cache pwrite failed: errno \(errno)")
                }
                if n == 0 {
                    throw Mistral5NanoMetalError.invalidBuffer("sparse KV cache zero-length pwrite")
                }
                written += n
            }
        }
        rows += 1
    }

    public func readRows(
        _ indices: [Int]
    ) throws -> (keys: Data, values: Data) {
        if indices.isEmpty { return (Data(), Data()) }
        lock.lock()
        let currentRows = rows
        let activeFD = fd
        lock.unlock()
        guard activeFD >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV cache is closed")
        }
        var outKeys = Data()
        var outValues = Data()
        outKeys.reserveCapacity(indices.count * 256 * 2)
        outValues.reserveCapacity(indices.count * 256 * 2)
        var cursor = 0
        while cursor < indices.count {
            let start = indices[cursor]
            guard start >= 0, start < currentRows else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse KV row \(start) is out of range")
            }
            var end = start
            while cursor + 1 < indices.count {
                let nextIdx = indices[cursor + 1]
                guard nextIdx >= 0, nextIdx < currentRows else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse KV row \(nextIdx) is out of range")
                }
                if nextIdx == end + 1 {
                    cursor += 1
                    end += 1
                } else {
                    break
                }
            }
            let runCount = end - start + 1
            let byteCount = runCount * 1024
            var records = Data(count: byteCount)
            let startOffset = off_t(start) * 1024
            try records.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                var completed = 0
                while completed < byteCount {
                    let n = Darwin.pread(
                        activeFD,
                        base.advanced(by: completed),
                        byteCount - completed,
                        startOffset + off_t(completed)
                    )
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "sparse KV cache pread failed: errno \(errno)")
                    }
                    if n == 0 {
                        throw Mistral5NanoMetalError.invalidBuffer("short sparse KV cache read")
                    }
                    completed += n
                }
            }
            records.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else { return }
                for row in 0..<runCount {
                    let rowBase = base.advanced(by: row * 1024)
                    outKeys.append(rowBase.assumingMemoryBound(to: UInt8.self), count: 512)
                    outValues.append(rowBase.advanced(by: 512).assumingMemoryBound(to: UInt8.self), count: 512)
                }
            }
            cursor += 1
        }
        return (outKeys, outValues)
    }

    public func reset() {
        lock.lock()
        if fd >= 0 {
            _ = Darwin.ftruncate(fd, 0)
        }
        rows = 0
        lock.unlock()
    }

    public func truncate(to rowCount: Int) throws {
        lock.lock()
        defer { lock.unlock() }
        guard rowCount >= 0, rowCount <= rows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid file KV truncate count \(rowCount) (rows=\(rows))")
        }
        if fd >= 0 {
            _ = Darwin.ftruncate(fd, off_t(rowCount) * 1024)
        }
        rows = rowCount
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
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV cache is closed")
        }
        guard Darwin.ftruncate(fd, off_t(newRows) * 1024) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "ftruncate failed for audit KV row count \(newRows): errno \(errno)")
        }
        rows = newRows
    }
}
