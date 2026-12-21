import CryptoKit
import Darwin
import Foundation
import Core

enum StreamingFileSHA256 {
    static let defaultChunkSize = 4 * 1024 * 1024
    static let maximumChunkSize = 4 * 1024 * 1024

    static func digest(
        ofFile url: URL,
        chunkSize: Int = defaultChunkSize,
        onChunk: ((Int) -> Void)? = nil
    ) throws -> Core.Digest {
        guard chunkSize > 0, chunkSize <= maximumChunkSize else {
            throw V3PackerError.ioFailed("Invalid SHA-256 chunk size \(chunkSize)")
        }
        let fd = open(url.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw V3PackerError.ioFailed("Cannot open \(url.path) for hashing")
        }
        defer { close(fd) }
        return try digest(
            fileDescriptor: fd, offset: 0, length: nil, chunkSize: chunkSize, onChunk: onChunk
        )
    }

    /// Hashes an already-validated descriptor so the bytes read are anchored to the
    /// same inode that containment validated.
    static func digest(
        fileDescriptor fd: Int32,
        offset: UInt64 = 0,
        length: UInt64? = nil,
        chunkSize: Int = defaultChunkSize,
        onChunk: ((Int) -> Void)? = nil
    ) throws -> Core.Digest {
        guard chunkSize > 0, chunkSize <= maximumChunkSize else {
            throw V3PackerError.ioFailed("Invalid SHA-256 chunk size \(chunkSize)")
        }
        guard offset <= UInt64(Int64.max) else {
            throw V3PackerError.ioFailed("Invalid SHA-256 offset \(offset)")
        }
        let byteCount: UInt64
        if let length {
            byteCount = length
        } else {
            var status = stat()
            guard fstat(fd, &status) == 0 else {
                throw V3PackerError.ioFailed("Cannot stat hashed descriptor: errno=\(errno)")
            }
            guard (status.st_mode & S_IFMT) == S_IFREG, status.st_size >= 0 else {
                throw V3PackerError.ioFailed("Hashed descriptor is not a regular file")
            }
            byteCount = UInt64(status.st_size)
        }
        guard byteCount <= UInt64(Int64.max) - offset else {
            throw V3PackerError.ioFailed("Invalid SHA-256 read range")
        }
        _ = fcntl(fd, F_NOCACHE, 1)

        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: chunkSize)
        var position = offset
        var remaining = byteCount
        while remaining > 0 {
            let request = Int(min(UInt64(chunkSize), remaining))
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                while true {
                    let result = pread(fd, base, request, off_t(position))
                    if result < 0, errno == EINTR { continue }
                    return result
                }
            }
            if count < 0 {
                throw V3PackerError.ioFailed("Read error while hashing descriptor: \(errno)")
            }
            guard count > 0 else {
                throw V3PackerError.ioFailed("Short read while hashing descriptor at offset \(position)")
            }
            buffer.withUnsafeBytes { raw in
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: count))
            }
            onChunk?(count)
            position += UInt64(count)
            remaining -= UInt64(count)
        }
        return try Core.Digest(bytes: Data(hasher.finalize()))
    }
}
