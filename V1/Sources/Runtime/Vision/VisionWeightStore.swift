import CryptoKit
import Darwin
import Foundation

/// The BF16/F16/F32 tensors of a vision safetensors sidecar, streamed on demand
/// via `F_NOCACHE` `pread` from an immutable regular-file descriptor.
///
/// Streaming with `F_NOCACHE` keeps the 3.1 GiB Mistral Pixtral sidecar (and 0.9 GiB
/// Qwen vision sidecar) completely out of macOS Unified Buffer Cache, preventing
/// UBC page-cache pressure from triggering swapouts on 8 GB nodes when rank 0 holds
/// 4.1 GiB of wired `MTLResidencySet` LLM slabs.
///
/// unchecked-invariant: `descriptor` is opened read-only once during `init`, `pread`
/// is position-independent and thread-safe without mutating file offsets, and
/// `metadata` is immutable after `init`.
package final class VisionWeightStore: @unchecked Sendable {
    package let path: URL
    /// Lowercase hex SHA-256 of the safetensors JSON header. It names the exact
    /// tensor layout and offsets, so derived artifacts (ANE MLP models) can bind
    /// to the sidecar they were exported from without hashing the whole file.
    package let headerSHA256: String
    /// Lowercase hex SHA-256 of the entire safetensors file when full-content verification was requested or computed.
    package let fileSHA256: String?
    private let descriptor: Int32
    private let length: Int
    private let metadata: [String: TensorInfo]
    private let scratchLock = NSLock()
    private var floatScratch: [Float] = []
    private var stageScratch: [UInt8] = []

    private struct TensorInfo: Sendable {
        let dtype: String
        let shape: [Int]
        let elements: Int
        let start: Int
        let end: Int
    }

    private static func preadExact(fd: Int32, into dst: UnsafeMutableRawPointer, count: Int, offset: Int) throws {
        var remaining = count
        var cursor = 0
        while remaining > 0 {
            let chunk = min(remaining, 64 * 1024 * 1024)
            let got = Darwin.pread(fd, dst.advanced(by: cursor), chunk, off_t(offset + cursor))
            if got < 0 {
                if errno == EINTR { continue }
                throw VisionTowerError.io("pread failed at offset \(offset + cursor): errno=\(errno)")
            }
            if got == 0 {
                throw VisionTowerError.io("unexpected EOF at offset \(offset + cursor) (wanted \(count) B)")
            }
            cursor += got
            remaining -= got
        }
    }

    package init(
        path: URL,
        expectedHeaderSHA256: String? = ProcessInfo.processInfo.environment["TTDD_VISION_EXPECTED_HEADER_SHA256"],
        expectedFileSHA256: String? = ProcessInfo.processInfo.environment["TTDD_VISION_EXPECTED_SHA256"]
    ) throws {
        self.path = path
        let fd = open(path.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard fd >= 0 else {
            throw VisionTowerError.io("cannot open \(path.path)")
        }
        guard fcntl(fd, F_NOCACHE, 1) != -1 else {
            let errorNumber = errno
            close(fd)
            throw VisionTowerError.io("F_NOCACHE failed for \(path.path): errno=\(errorNumber)")
        }
        var ownsDescriptor = false
        defer {
            if !ownsDescriptor {
                close(fd)
            }
        }
        var status = stat()
        guard fstat(fd, &status) == 0,
            (status.st_mode & S_IFMT) == S_IFREG,
            status.st_size > 8,
            let size = Int(exactly: status.st_size)
        else {
            throw VisionTowerError.io("cannot stat regular file \(path.path)")
        }
        var lengthWord: UInt64 = 0
        try withUnsafeMutableBytes(of: &lengthWord) { raw in
            guard let base = raw.baseAddress else { return }
            try Self.preadExact(fd: fd, into: base, count: 8, offset: 0)
        }
        guard let headerBytes = Int(exactly: UInt64(littleEndian: lengthWord)),
            headerBytes > 0, headerBytes <= size - 8, headerBytes <= 100_000_000
        else {
            throw VisionTowerError.io("invalid safetensors header in \(path.path)")
        }
        let dataStart = 8 + headerBytes
        var headerData = Data(count: headerBytes)
        try headerData.withUnsafeMutableBytes { raw in
            guard let base = raw.baseAddress else { return }
            try Self.preadExact(fd: fd, into: base, count: headerBytes, offset: 8)
        }
        let computedHeaderSHA = SHA256.hash(data: headerData)
            .map { String(format: "%02x", $0) }.joined()
        self.headerSHA256 = computedHeaderSHA
        if let pinHeader = expectedHeaderSHA256?.trimmingCharacters(in: .whitespacesAndNewlines),
            !pinHeader.isEmpty
        {
            guard pinHeader.count == 64, computedHeaderSHA == pinHeader.lowercased() else {
                throw VisionTowerError.io(
                    "vision header SHA-256 mismatch for \(path.path): expected \(pinHeader.lowercased()), got \(computedHeaderSHA)"
                )
            }
        }

        // Resolve optional adjacent sidecar `.sha256` receipt (`<file>.sha256`) or explicit `expectedFileSHA256` pin.
        let sidecarDigestURL = URL(fileURLWithPath: path.path + ".sha256")
        let sidecarPinnedSHA: String?
        if let explicitPin = expectedFileSHA256?.trimmingCharacters(in: .whitespacesAndNewlines), !explicitPin.isEmpty {
            sidecarPinnedSHA = explicitPin.lowercased()
        } else if FileManager.default.fileExists(atPath: sidecarDigestURL.path),
            let rawText = try? String(contentsOf: sidecarDigestURL, encoding: .utf8),
            let firstToken = rawText.split(whereSeparator: { $0.isWhitespace }).first
        {
            sidecarPinnedSHA = String(firstToken).lowercased()
        } else {
            sidecarPinnedSHA = nil
        }

        if let expectedFull = sidecarPinnedSHA {
            guard expectedFull.count == 64 else {
                throw VisionTowerError.io("invalid expected vision sidecar SHA-256 '\(expectedFull)'")
            }
            var hasher = SHA256()
            let chunk = 4 * 1024 * 1024
            let scratchLen = min(chunk, max(1, size))
            var scratch = [UInt8](repeating: 0, count: scratchLen)
            var off = 0
            try scratch.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                while off < size {
                    let len = min(scratchLen, size - off)
                    try Self.preadExact(fd: fd, into: base, count: len, offset: off)
                    hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: len))
                    off += len
                }
            }
            let actualFull = hasher.finalize().map { String(format: "%02x", $0) }.joined()
            guard actualFull == expectedFull else {
                throw VisionTowerError.io(
                    "vision sidecar SHA-256 mismatch for \(path.path): expected \(expectedFull), got \(actualFull)"
                )
            }
            self.fileSHA256 = actualFull
        } else {
            self.fileSHA256 = nil
        }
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
        ownsDescriptor = true
        self.descriptor = fd
        self.length = size
        self.metadata = info
    }

    deinit {
        close(descriptor)
    }

    package var tensorNames: [String] { metadata.keys.sorted() }

    /// No-op compatibility hook: `F_NOCACHE` `pread` never populates resident UBC pages.
    package func releaseResidentPages() {}

    package func shape(of name: String) -> [Int]? {
        (metadata[name] ?? metadata["model.visual." + name])?.shape
    }

    package func rawTensorByteCount(named name: String) -> Int? {
        guard let info = metadata[name] ?? metadata["model.visual." + name] else { return nil }
        return info.end - info.start
    }

    package func rawTensorDType(named name: String) -> String? {
        (metadata[name] ?? metadata["model.visual." + name])?.dtype
    }

    /// Reads a bounded raw tensor range directly into caller-owned storage. No
    /// internal float/stage allocation or permanent Metal buffer is created.
    /// The caller must serialize access to the same destination range.
    package func readRawTensor(
        named name: String,
        into destination: UnsafeMutableRawPointer,
        capacity: Int,
        offset: Int = 0,
        byteCount: Int? = nil
    ) throws -> Int {
        guard let info = metadata[name] ?? metadata["model.visual." + name] else {
            throw VisionTowerError.missingTensor(name)
        }
        let tensorBytes = info.end - info.start
        let count = byteCount ?? (tensorBytes - offset)
        guard offset >= 0, count >= 0, offset <= tensorBytes,
              count <= tensorBytes - offset, capacity >= count
        else {
            throw VisionTowerError.io(
                "raw tensor range out of bounds for \(name): offset=\(offset) count=\(count) tensorBytes=\(tensorBytes) capacity=\(capacity)"
            )
        }
        guard count > 0 else { return 0 }
        var done = 0
        while done < count {
            let chunk = min(4 * 1024 * 1024, count - done)
            try Self.preadExact(
                fd: descriptor,
                into: destination.advanced(by: done),
                count: chunk,
                offset: info.start + offset + done
            )
            done += chunk
        }
        return count
    }

    /// Streams one tensor into a reusable internal `[Float]` scratch buffer without
    /// allocating a fresh ~50 MiB heap array on every GEMM (`NEW-C1-27`).
    package func withFloatPointer<R>(
        named name: String,
        _ body: (UnsafePointer<Float>, Int) throws -> R
    ) throws -> R {
        guard let info = metadata[name] ?? metadata["model.visual." + name] else {
            throw VisionTowerError.missingTensor(name)
        }
        let elements = info.elements
        let bytes = info.end - info.start
        scratchLock.lock()
        defer { scratchLock.unlock() }
        func ensureFloatScratch() {
            if floatScratch.count < max(1, elements) {
                floatScratch = [Float](repeating: 0, count: max(1, elements))
            }
        }
        switch info.dtype {
        case "BF16":
            guard bytes % 2 == 0, elements == bytes / 2, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("BF16 size mismatch for \(name)")
            }
            ensureFloatScratch()
            if elements > 0 {
                let stageElems = min(elements, 2 * 1024 * 1024)
                if stageScratch.count < stageElems * 2 {
                    stageScratch = [UInt8](repeating: 0, count: stageElems * 2)
                }
                try floatScratch.withUnsafeMutableBufferPointer { destination in
                    guard let output = destination.baseAddress else { return }
                    let outputRaw = UnsafeMutableRawPointer(output)
                    try stageScratch.withUnsafeMutableBytes { stageRaw in
                        guard let stageBase = stageRaw.baseAddress else { return }
                        var done = 0
                        while done < elements {
                            let batch = min(stageElems, elements - done)
                            try Self.preadExact(
                                fd: descriptor,
                                into: stageBase,
                                count: batch * 2,
                                offset: info.start + done * 2
                            )
                            let src = UnsafeRawPointer(stageBase)
                            var idx = 0
                            while idx + 8 <= batch {
                                let raw = src.loadUnaligned(
                                    fromByteOffset: idx * 2, as: SIMD8<UInt16>.self)
                                let bits = SIMD8<UInt32>(truncatingIfNeeded: raw) &<< 16
                                let values = unsafeBitCast(bits, to: SIMD8<Float>.self)
                                outputRaw.advanced(by: (done + idx) * 4).storeBytes(
                                    of: values, as: SIMD8<Float>.self)
                                idx += 8
                            }
                            while idx < batch {
                                let bits = src.loadUnaligned(
                                    fromByteOffset: idx * 2, as: UInt16.self)
                                output[done + idx] = Float(
                                    bitPattern: UInt32(UInt16(littleEndian: bits)) << 16)
                                idx += 1
                            }
                            done += batch
                        }
                    }
                }
            }
        case "F16":
            guard bytes % 2 == 0, elements == bytes / 2, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("F16 size mismatch for \(name)")
            }
            ensureFloatScratch()
            if elements > 0 {
                let stageElems = min(elements, 2 * 1024 * 1024)
                if stageScratch.count < stageElems * 2 {
                    stageScratch = [UInt8](repeating: 0, count: stageElems * 2)
                }
                try floatScratch.withUnsafeMutableBufferPointer { destination in
                    guard let output = destination.baseAddress else { return }
                    try stageScratch.withUnsafeMutableBytes { stageRaw in
                        guard let stageBase = stageRaw.baseAddress else { return }
                        let src = UnsafeRawPointer(stageBase)
                        var done = 0
                        while done < elements {
                            let batch = min(stageElems, elements - done)
                            try Self.preadExact(
                                fd: descriptor,
                                into: stageBase,
                                count: batch * 2,
                                offset: info.start + done * 2
                            )
                            for idx in 0..<batch {
                                let word = UInt16(littleEndian: src.loadUnaligned(fromByteOffset: idx * 2, as: UInt16.self))
                                output[done + idx] = Float(Float16(bitPattern: word))
                            }
                            done += batch
                        }
                    }
                }
            }
        case "F32":
            guard bytes % 4 == 0, elements == bytes / 4, elements <= Int.max / MemoryLayout<Float>.stride else {
                throw VisionTowerError.io("F32 size mismatch for \(name)")
            }
            ensureFloatScratch()
            if bytes > 0 {
                try floatScratch.withUnsafeMutableBytes { target in
                    guard let base = target.baseAddress else { return }
                    try Self.preadExact(fd: descriptor, into: base, count: bytes, offset: info.start)
                }
            }
        default:
            throw VisionTowerError.io("unsupported tensor dtype \(info.dtype) for \(name)")
        }
        return try floatScratch.withUnsafeBufferPointer { buf in
            guard let base = buf.baseAddress else {
                throw VisionTowerError.io("empty float scratch buffer")
            }
            return try body(base, elements)
        }
    }

    package func releaseScratch() {
        scratchLock.lock()
        floatScratch.removeAll(keepingCapacity: false)
        stageScratch.removeAll(keepingCapacity: false)
        scratchLock.unlock()
    }

    /// One tensor as row-major Float32, read via `F_NOCACHE` `pread` in a bounded
    /// 4 MiB staging window so peak transient buffer memory stays <= 4 MiB.
    /// A name may be given with or without the checkpoint's `model.visual.` prefix.
    package func float(named name: String) throws -> [Float] {
        try withFloatPointer(named: name) { ptr, count in
            Array(UnsafeBufferPointer(start: ptr, count: count))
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
