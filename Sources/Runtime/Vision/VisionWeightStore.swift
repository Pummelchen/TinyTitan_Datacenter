import CryptoKit
import Foundation
import Darwin

/// The BF16/F16/F32 tensors of a vision safetensors sidecar, read through a
/// read-only mapping. The sidecar is a bounded model asset (0.6–0.9 GB), not an
/// arbitrary document; `fstat` bounds the mapping before it is created.
///
/// unchecked-invariant: the mapping is immutable for the store's lifetime, and
/// the only mutable state is `metadata`, populated once during init. Callers
/// read tensors concurrently without mutating the file.
package final class VisionWeightStore: @unchecked Sendable {
    package let path: URL
    /// Lowercase hex SHA-256 of the safetensors JSON header. It names the exact
    /// tensor layout and offsets, so derived artifacts (ANE MLP models) can bind
    /// to the sidecar they were exported from without hashing the whole file.
    package let headerSHA256: String
    private let descriptor: Int32
    private let base: UnsafeMutableRawPointer
    private let length: Int
    private let metadata: [String: TensorInfo]

    private struct TensorInfo: Sendable {
        let dtype: String
        let shape: [Int]
        let elements: Int
        let start: Int
        let end: Int
    }

    package init(path: URL) throws {
        self.path = path
        let fd = open(path.path, O_RDONLY)
        guard fd >= 0 else {
            throw VisionTowerError.io("cannot open \(path.path)")
        }
        var status = stat()
        guard fstat(fd, &status) == 0, status.st_size > 8 else {
            close(fd)
            throw VisionTowerError.io("cannot stat \(path.path)")
        }
        let size = Int(status.st_size)
        guard
            let mapped = mmap(nil, size, PROT_READ, MAP_PRIVATE, fd, 0),
            mapped != MAP_FAILED
        else {
            close(fd)
            throw VisionTowerError.io("cannot map \(path.path)")
        }
        var ownsMapping = false
        defer {
            if !ownsMapping {
                munmap(mapped, size)
                close(fd)
            }
        }
        let lengthWord = mapped.loadUnaligned(as: UInt64.self)
        guard let headerBytes = Int(exactly: UInt64(littleEndian: lengthWord)),
            headerBytes > 0, headerBytes <= size - 8, headerBytes <= 100_000_000
        else {
            throw VisionTowerError.io("invalid safetensors header in \(path.path)")
        }
        let dataStart = 8 + headerBytes
        let headerData = Data(bytes: mapped.advanced(by: 8), count: headerBytes)
        self.headerSHA256 = SHA256.hash(data: headerData)
            .map { String(format: "%02x", $0) }.joined()
        guard let object = try JSONSerialization.jsonObject(with: headerData) as? [String: Any] else {
            throw VisionTowerError.io("safetensors header is not a JSON object")
        }
        var info: [String: TensorInfo] = [:]
        info.reserveCapacity(object.count)
        for (name, value) in object where name != "__metadata__" {
            guard let dict = value as? [String: Any],
                let dtype = dict["dtype"] as? String,
                let shape = dict["shape"] as? [Int],
                let offsets = dict["data_offsets"] as? [Int], offsets.count == 2,
                offsets[0] >= 0, offsets[0] <= offsets[1], offsets[1] <= size - dataStart
            else {
                throw VisionTowerError.io("invalid tensor metadata for \(name)")
            }
            var elements = 1
            for dimension in shape {
                let (product, overflow) = elements.multipliedReportingOverflow(by: dimension)
                guard dimension >= 0, !overflow else {
                    throw VisionTowerError.io("invalid tensor shape for \(name)")
                }
                elements = product
            }
            let start = dataStart + offsets[0]
            let end = dataStart + offsets[1]
            info[name] = TensorInfo(dtype: dtype, shape: shape, elements: elements, start: start, end: end)
        }
        ownsMapping = true
        self.descriptor = fd
        self.base = mapped
        self.length = size
        self.metadata = info
    }

    deinit {
        munmap(base, length)
        close(descriptor)
    }

    package var tensorNames: [String] { metadata.keys.sorted() }

    /// Drops the mapped pages from the resident set. The sidecar is read once
    /// per forward; keeping ~900 MB of clean file-backed pages resident on an
    /// 8 GB node competes with the expert cache. The mapping stays valid and a
    /// later read faults the page back in.
    package func releaseResidentPages() {
        guard length > 0 else { return }
        _ = madvise(base, length, MADV_PAGEOUT)
    }

    package func shape(of name: String) -> [Int]? {
        (metadata[name] ?? metadata["model.visual." + name])?.shape
    }

    /// One tensor as row-major Float32. A name may be given with or without the
    /// checkpoint's `model.visual.` prefix.
    package func float(named name: String) throws -> [Float] {
        guard let info = metadata[name] ?? metadata["model.visual." + name] else {
            throw VisionTowerError.missingTensor(name)
        }
        let elements = info.elements
        let bytes = info.end - info.start
        let source = UnsafeRawPointer(base.advanced(by: info.start))
        func word(at index: Int) -> UInt16 {
            UInt16(littleEndian: source.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self))
        }
        switch info.dtype {
        case "BF16":
            guard bytes % 2 == 0, elements == bytes / 2, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("BF16 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            result.withUnsafeMutableBufferPointer { destination in
                guard let output = destination.baseAddress else { return }
                let outputRaw = UnsafeMutableRawPointer(output)
                var index = 0
                while index + 8 <= elements {
                    let raw = source.loadUnaligned(
                        fromByteOffset: index * 2, as: SIMD8<UInt16>.self)
                    let bits = SIMD8<UInt32>(truncatingIfNeeded: raw) &<< 16
                    let values = unsafeBitCast(bits, to: SIMD8<Float>.self)
                    outputRaw.advanced(by: index * 4).storeBytes(
                        of: values, as: SIMD8<Float>.self)
                    index += 8
                }
                while index < elements {
                    let bits = source.loadUnaligned(
                        fromByteOffset: index * 2, as: UInt16.self)
                    output[index] = Float(
                        bitPattern: UInt32(UInt16(littleEndian: bits)) << 16)
                    index += 1
                }
            }
            return result
        case "F16":
            guard bytes % 2 == 0, elements == bytes / 2, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("F16 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            for index in 0..<elements {
                result[index] = Float(Float16(bitPattern: word(at: index)))
            }
            return result
        case "F32":
            guard bytes % 4 == 0, elements == bytes / 4, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("F32 size mismatch for \(name)")
            }
            var result = [Float](repeating: 0, count: elements)
            result.withUnsafeMutableBytes { target in
                target.copyMemory(from: UnsafeRawBufferPointer(start: source, count: bytes))
            }
            return result
        default:
            throw VisionTowerError.io("unsupported tensor dtype \(info.dtype) for \(name)")
        }
    }
}

package enum VisionTowerError: Error, CustomStringConvertible {
    case io(String)
    case missingTensor(String)
    case badGeometry(String)

    package var description: String {
        switch self {
        case .io(let message): message
        case .missingTensor(let name): "vision sidecar has no tensor \(name)"
        case .badGeometry(let message): "vision geometry: \(message)"
        }
    }
}
