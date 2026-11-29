import Darwin
import Foundation

enum MTPFileIO {
    static let chunkSize = 4 * 1024 * 1024

    static func requireDirectory(_ url: URL) throws {
        var status = stat()
        guard lstat(url.path, &status) == 0 else {
            throw MTPIntegrationError.ioFailed("cannot stat directory \(url.path): \(errno)")
        }
        guard status.st_mode & S_IFMT == S_IFDIR else {
            throw MTPIntegrationError.rejected("not a real directory: \(url.path)")
        }
    }

    static func requireRegularFile(_ url: URL) throws -> UInt64 {
        var status = stat()
        guard lstat(url.path, &status) == 0 else {
            throw MTPIntegrationError.ioFailed("cannot stat file \(url.path): \(errno)")
        }
        guard status.st_mode & S_IFMT == S_IFREG else {
            throw MTPIntegrationError.rejected("not a regular, non-symlink file: \(url.path)")
        }
        guard status.st_size >= 0 else { throw MTPIntegrationError.rejected("negative file size: \(url.path)") }
        return UInt64(status.st_size)
    }

    static func requireAbsent(_ url: URL) throws {
        var status = stat()
        if lstat(url.path, &status) == 0 { throw MTPIntegrationError.outputAlreadyExists(url.path) }
        guard errno == ENOENT else { throw MTPIntegrationError.ioFailed("cannot inspect output \(url.path): \(errno)") }
    }

    static func regularFiles(under root: URL) throws -> Set<String> {
        try requireDirectory(root)
        guard let enumerator = FileManager.default.enumerator(atPath: root.path) else {
            throw MTPIntegrationError.ioFailed("cannot enumerate \(root.path)")
        }
        var files: Set<String> = []
        for case let path as String in enumerator {
            let url = root.appendingPathComponent(path)
            let values = try url.resourceValues(forKeys: [.isRegularFileKey, .isDirectoryKey, .isSymbolicLinkKey])
            if values.isSymbolicLink == true {
                throw MTPIntegrationError.rejected("source contains symlink: \(url.path)")
            } else if values.isRegularFile == true {
                files.insert(path)
            } else if values.isDirectory != true {
                throw MTPIntegrationError.rejected("source contains nonregular entry: \(url.path)")
            }
        }
        return files
    }

    static func ensureIndependentFiles(base: URL, output: URL, files: Set<String>) throws {
        for path in files {
            var baseStatus = stat()
            var outputStatus = stat()
            guard lstat(base.appendingPathComponent(path).path, &baseStatus) == 0,
                  lstat(output.appendingPathComponent(path).path, &outputStatus) == 0
            else {
                throw MTPIntegrationError.ioFailed("cannot compare clone identities for \(path): \(errno)")
            }
            guard baseStatus.st_mode & S_IFMT == S_IFREG, outputStatus.st_mode & S_IFMT == S_IFREG else {
                throw MTPIntegrationError.rejected("clone contains nonregular file: \(path)")
            }
            guard baseStatus.st_dev != outputStatus.st_dev || baseStatus.st_ino != outputStatus.st_ino else {
                throw MTPIntegrationError.rejected("clone shares a writable hardlink with base: \(path)")
            }
        }
    }

    static func readExact(fd: Int32, offset: UInt64, length: UInt64, label: String) throws -> Data {
        guard length <= UInt64(Int.max), offset <= UInt64(Int64.max) else {
            throw MTPIntegrationError.rejected("read range too large: \(label)")
        }
        var data = Data(count: Int(length))
        try data.withUnsafeMutableBytes { raw in
            var moved = 0
            while moved < raw.count {
                guard let base = raw.baseAddress else {
                    throw MTPIntegrationError.ioFailed("empty read buffer: \(label)")
                }
                let count = pread(fd, base.advanced(by: moved), raw.count - moved, off_t(offset) + off_t(moved))
                if count < 0, errno == EINTR { continue }
                guard count > 0 else {
                    throw MTPIntegrationError.ioFailed("short read for \(label): \(count == 0 ? 0 : errno)")
                }
                moved += count
            }
        }
        return data
    }

    static func readExact(from url: URL, offset: UInt64, length: UInt64) throws -> Data {
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW)
        guard fd >= 0 else { throw MTPIntegrationError.ioFailed("cannot open \(url.path): \(errno)") }
        defer { close(fd) }
        return try readExact(fd: fd, offset: offset, length: length, label: url.path)
    }

    static func copyRange(
        source: URL,
        sourceOffset: UInt64,
        destinationFD: Int32,
        destinationOffset: UInt64,
        length: UInt64
    ) throws {
        let sourceFD = open(source.path, O_RDONLY | O_NOFOLLOW)
        guard sourceFD >= 0 else { throw MTPIntegrationError.ioFailed("cannot open \(source.path): \(errno)") }
        defer { close(sourceFD) }
        try copyRange(
            sourceFD: sourceFD,
            sourceOffset: sourceOffset,
            destinationFD: destinationFD,
            destinationOffset: destinationOffset,
            length: length,
            label: source.path
        )
    }

    static func copyRange(
        sourceFD: Int32,
        sourceOffset: UInt64,
        destinationFD: Int32,
        destinationOffset: UInt64,
        length: UInt64,
        label: String
    ) throws {
        guard sourceOffset <= UInt64(Int64.max), destinationOffset <= UInt64(Int64.max) else {
            throw MTPIntegrationError.rejected("copy offset exceeds platform range: \(label)")
        }
        var buffer = [UInt8](repeating: 0, count: chunkSize)
        var moved: UInt64 = 0
        while moved < length {
            let count = Int(min(UInt64(chunkSize), length - moved))
            let readCount = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                while true {
                    let result = pread(
                        sourceFD,
                        base,
                        count,
                        off_t(sourceOffset + moved)
                    )
                    if result < 0, errno == EINTR { continue }
                    return result
                }
            }
            guard readCount > 0 else {
                throw MTPIntegrationError.ioFailed("short read for \(label): \(readCount == 0 ? 0 : errno)")
            }
            try buffer.withUnsafeBytes { raw in
                let writtenBytes = UnsafeRawBufferPointer(start: raw.baseAddress, count: readCount)
                try writeAll(
                    fd: destinationFD,
                    buffer: writtenBytes,
                    offset: destinationOffset + moved,
                    label: label
                )
            }
            moved += UInt64(readCount)
        }
    }

    static func rangesEqual(
        _ lhs: URL,
        _ lhsOffset: UInt64,
        _ rhs: URL,
        _ rhsOffset: UInt64,
        length: UInt64
    ) throws -> Bool {
        let lhsFD = open(lhs.path, O_RDONLY | O_NOFOLLOW)
        guard lhsFD >= 0 else { throw MTPIntegrationError.ioFailed("cannot open \(lhs.path): \(errno)") }
        defer { close(lhsFD) }
        let rhsFD = open(rhs.path, O_RDONLY | O_NOFOLLOW)
        guard rhsFD >= 0 else { throw MTPIntegrationError.ioFailed("cannot open \(rhs.path): \(errno)") }
        defer { close(rhsFD) }
        var moved: UInt64 = 0
        while moved < length {
            let count = min(UInt64(chunkSize), length - moved)
            let left = try readExact(fd: lhsFD, offset: lhsOffset + moved, length: count, label: lhs.path)
            let right = try readExact(fd: rhsFD, offset: rhsOffset + moved, length: count, label: rhs.path)
            if left != right { return false }
            moved += count
        }
        return true
    }

    static func atomicWrite(_ data: Data, to destination: URL) throws {
        let temporary = destination.deletingLastPathComponent()
            .appendingPathComponent(".\(destination.lastPathComponent).\(UUID().uuidString).tmp")
        let fd = open(temporary.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW, 0o600)
        guard fd >= 0 else { throw MTPIntegrationError.ioFailed("cannot create \(temporary.path): \(errno)") }
        var isOpen = true
        defer {
            if isOpen { _ = close(fd) }
        }
        do {
            try data.withUnsafeBytes { raw in
                try writeAll(fd: fd, buffer: raw, offset: 0, label: temporary.path)
            }
            if fsync(fd) != 0 { throw MTPIntegrationError.ioFailed("fsync failed for \(temporary.path): \(errno)") }
            let closeResult = close(fd)
            isOpen = false
            if closeResult != 0 { throw MTPIntegrationError.ioFailed("close failed for \(temporary.path): \(errno)") }
            if rename(temporary.path, destination.path) != 0 {
                throw MTPIntegrationError.ioFailed("atomic replace failed for \(destination.path): \(errno)")
            }
        } catch {
            try? FileManager.default.removeItem(at: temporary)
            throw error
        }
    }

    static func writeAll(fd: Int32, buffer: UnsafeRawBufferPointer, offset: UInt64, label: String) throws {
        guard offset <= UInt64(Int64.max) else { throw MTPIntegrationError.rejected("write offset too large: \(label)") }
        var moved = 0
        while moved < buffer.count {
            guard let base = buffer.baseAddress else { throw MTPIntegrationError.ioFailed("empty write buffer: \(label)") }
            let count = pwrite(fd, base.advanced(by: moved), buffer.count - moved, off_t(offset) + off_t(moved))
            if count < 0, errno == EINTR { continue }
            guard count > 0 else { throw MTPIntegrationError.ioFailed("short write for \(label): \(count == 0 ? 0 : errno)") }
            moved += count
        }
    }
}
