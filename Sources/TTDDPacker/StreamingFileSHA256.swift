import CryptoKit
import Foundation
import TTDDCore

enum StreamingFileSHA256 {
    static let defaultChunkSize = 4 * 1024 * 1024
    static let maximumChunkSize = 4 * 1024 * 1024

    static func digest(
        ofFile url: URL,
        chunkSize: Int = defaultChunkSize,
        onChunk: ((Int) -> Void)? = nil
    ) throws -> TTDDCore.Digest {
        guard chunkSize > 0, chunkSize <= maximumChunkSize else {
            throw V3PackerError.ioFailed("Invalid SHA-256 chunk size \(chunkSize)")
        }
        let fd = open(url.path, O_RDONLY)
        guard fd >= 0 else {
            throw V3PackerError.ioFailed("Cannot open \(url.path) for hashing")
        }
        defer { close(fd) }

        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: chunkSize)
        while true {
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                while true {
                    let result = read(fd, base, raw.count)
                    if result < 0, errno == EINTR { continue }
                    return result
                }
            }
            if count < 0 {
                throw V3PackerError.ioFailed("Read error while hashing \(url.path): \(errno)")
            }
            if count == 0 { break }
            buffer.withUnsafeBytes { raw in
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: count))
            }
            onChunk?(count)
        }
        return try TTDDCore.Digest(bytes: Data(hasher.finalize()))
    }
}
