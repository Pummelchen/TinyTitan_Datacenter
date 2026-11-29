import Foundation
import CryptoKit
import TTDDPackage

public enum SSDAIReaderError: Error, Sendable {
    case directoryNotFound(String)
    case missingRequiredFile(String)
    case invalidHeader(String)
    case tensorNotFound(String)
    case readFailed(String, Int32)
}

/// Metadata for a single tensor in a safetensors or SSDAI shard file.
public struct SSDAITensorEntry: Sendable, Codable {
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let fileRelativePath: String
    public let dataOffset: UInt64
    public let byteLength: UInt64

    public init(
        name: String,
        dtype: String,
        shape: [Int],
        fileRelativePath: String,
        dataOffset: UInt64,
        byteLength: UInt64
    ) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.fileRelativePath = fileRelativePath
        self.dataOffset = dataOffset
        self.byteLength = byteLength
    }
}

/// Read-only reader for verified TinyTitan SSDAI or safetensors snapshot directories (M3-2).
public final class SSDAIReader: Sendable {
    public let rootURL: URL
    public let tensors: [String: SSDAITensorEntry]
    public let ngramTableURL: URL?
    public let ngramTableBytes: UInt64

    public init(rootDirectory: URL) throws {
        let fm = FileManager.default
        var isDir: ObjCBool = false
        guard fm.fileExists(atPath: rootDirectory.path, isDirectory: &isDir), isDir.boolValue else {
            throw SSDAIReaderError.directoryNotFound(rootDirectory.path)
        }
        self.rootURL = rootDirectory

        // Locate n-gram table if present
        let ngramURL = rootDirectory.appendingPathComponent("ngram_table.bin")
        if fm.fileExists(atPath: ngramURL.path),
           let attrs = try? fm.attributesOfItem(atPath: ngramURL.path),
           let sz = attrs[.size] as? NSNumber {
            self.ngramTableURL = ngramURL
            self.ngramTableBytes = sz.uint64Value
        } else {
            self.ngramTableURL = nil
            self.ngramTableBytes = 0
        }

        // Index all *.safetensors files in rootDirectory
        var map: [String: SSDAITensorEntry] = [:]
        let items = try fm.contentsOfDirectory(atPath: rootDirectory.path).sorted()
        for item in items where item.hasSuffix(".safetensors") {
            let fileURL = rootDirectory.appendingPathComponent(item)
            let entries = try Self.parseSafetensorsHeader(fileURL: fileURL, relativePath: item)
            for e in entries {
                map[e.name] = e
            }
        }
        self.tensors = map
    }

    /// Reads the raw bytes of a tensor using pread without loading the whole shard into RAM.
    public func readTensorBytes(named name: String) throws -> Data {
        guard let entry = tensors[name] else {
            throw SSDAIReaderError.tensorNotFound(name)
        }
        let fileURL = rootURL.appendingPathComponent(entry.fileRelativePath)
        let fd = open(fileURL.path, O_RDONLY)
        guard fd >= 0 else {
            throw SSDAIReaderError.readFailed(fileURL.path, errno)
        }
        defer { close(fd) }

        var data = Data(count: Int(entry.byteLength))
        try data.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            var remaining = Int(entry.byteLength)
            var fileOff = off_t(entry.dataOffset)
            var memOff = 0
            while remaining > 0 {
                let n = pread(fd, base.advanced(by: memOff), remaining, fileOff)
                if n <= 0 {
                    throw SSDAIReaderError.readFailed(name, errno)
                }
                remaining -= n
                memOff += n
                fileOff += off_t(n)
            }
        }
        return data
    }

    private static func parseSafetensorsHeader(
        fileURL: URL,
        relativePath: String
    ) throws -> [SSDAITensorEntry] {
        let fd = open(fileURL.path, O_RDONLY)
        guard fd >= 0 else {
            throw SSDAIReaderError.readFailed(fileURL.path, errno)
        }
        defer { close(fd) }

        var headerLenLE: UInt64 = 0
        let nLen = pread(fd, &headerLenLE, 8, 0)
        guard nLen == 8 else {
            throw SSDAIReaderError.invalidHeader("Failed to read 8-byte header length in \(relativePath)")
        }
        let headerLen = Int(UInt64(littleEndian: headerLenLE))
        guard headerLen > 0 && headerLen < 128 * 1024 * 1024 else {
            throw SSDAIReaderError.invalidHeader("Invalid header length \(headerLen) in \(relativePath)")
        }

        var headerBytes = Data(count: headerLen)
        try headerBytes.withUnsafeMutableBytes { rawBuf in
            guard let base = rawBuf.baseAddress else { return }
            let n = pread(fd, base, headerLen, 8)
            guard n == headerLen else {
                throw SSDAIReaderError.invalidHeader("Truncated header in \(relativePath)")
            }
        }

        guard let obj = try JSONSerialization.jsonObject(with: headerBytes) as? [String: Any] else {
            throw SSDAIReaderError.invalidHeader("Non-dictionary JSON header in \(relativePath)")
        }

        let dataStart = UInt64(8 + headerLen)
        var result: [SSDAITensorEntry] = []
        result.reserveCapacity(obj.count)

        for (name, rawVal) in obj {
            if name == "__metadata__" { continue }
            guard let info = rawVal as? [String: Any],
                  let dtype = info["dtype"] as? String,
                  let shape = info["shape"] as? [Int],
                  let offsets = info["data_offsets"] as? [NSNumber],
                  offsets.count == 2 else {
                continue
            }
            let start = offsets[0].uint64Value
            let end = offsets[1].uint64Value
            guard end >= start else { continue }
            result.append(SSDAITensorEntry(
                name: name,
                dtype: dtype,
                shape: shape,
                fileRelativePath: relativePath,
                dataOffset: dataStart + start,
                byteLength: end - start
            ))
        }
        return result
    }
}
