import Darwin
import CryptoKit
import Core
import Foundation
import Metal
import MetalBackend
import Package

public struct ExpertQ3Entry: Codable, Equatable, Sendable {
    public let layer: UInt8
    public let expert: UInt16
    public let channelCount: Int
    public let byteOffset: UInt64
    public let byteLength: Int

    public init(layer: UInt8, expert: UInt16, channelCount: Int, byteOffset: UInt64, byteLength: Int) {
        self.layer = layer
        self.expert = expert
        self.channelCount = channelCount
        self.byteOffset = byteOffset
        self.byteLength = byteLength
    }
}

public struct ExpertQ3Manifest: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let rank: UInt8
    public let slotByteStride: Int
    public let entries: [ExpertQ3Entry]
    public let binarySHA256: String?
    public let binaryByteLength: Int?

    public init(
        formatVersion: Int = 1,
        rank: UInt8,
        slotByteStride: Int,
        entries: [ExpertQ3Entry],
        binarySHA256: String? = nil,
        binaryByteLength: Int? = nil
    ) {
        self.formatVersion = formatVersion
        self.rank = rank
        self.slotByteStride = slotByteStride
        self.entries = entries
        self.binarySHA256 = binarySHA256
        self.binaryByteLength = binaryByteLength
    }
}

public enum ExpertQ3StoreError: Error, Sendable {
    case openFailed(String, Int32)
    case readFailed(String)
    case writeFailed(String)
    case invalidManifest
}

/// Plan V4 Stage 2: Group-64 inline Q3 routed expert store (`28 B / 64 weights`, 8 levels, 1.29x smaller than Q4).
/// Streams Q3 expert slices directly from NVMe into `expertSlab` via `MTLIOCommandQueue`.
public final class ExpertQ3Store: @unchecked Sendable {
    public static let manifestFileName = "experts_q3.json"
    public static let binaryFileName = "experts_q3.bin"
    public static let tileBytes = 28

    public let manifest: ExpertQ3Manifest
    public let slotByteStride: Int
    private let lookup: [UInt32: ExpertQ3Entry]
    private let reader: NVMeSliceReader
    private let fileSize: UInt64

    public init?(packageRoot: URL, metalDevice: (any MTLDevice)?) {
        let manifestURL = packageRoot.appendingPathComponent(Self.manifestFileName)
        let binURL = packageRoot.appendingPathComponent(Self.binaryFileName)
        guard let data = try? Data(contentsOf: manifestURL),
            let decoded = try? JSONDecoder().decode(ExpertQ3Manifest.self, from: data),
            decoded.formatVersion == 1,
            let rank = Rank(rawValue: decoded.rank)
        else { return nil }
        let binFD = Darwin.open(binURL.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard binFD >= 0 else { return nil }
        defer { Darwin.close(binFD) }
        var binStatus = stat()
        guard Darwin.fstat(binFD, &binStatus) == 0,
            (binStatus.st_mode & S_IFMT) == S_IFREG,
            binStatus.st_size >= 0
        else { return nil }
        let fileSize = UInt64(binStatus.st_size)
        guard Self.validateBinaryBinding(manifest: decoded, fileSize: fileSize, fd: binFD) else {
            return nil
        }
        let expectedStride = Self.alignedExpertBytesQ3(channels: 192)
        guard decoded.slotByteStride > 0, decoded.slotByteStride == expectedStride,
            decoded.entries.count <= Int(SlicedExpertLayout.layerCount) * Int(SlicedExpertLayout.expertsPerLayer)
        else { return nil }
        let layout = SlicedExpertLayout()
        var seen = Set<UInt32>()
        for entry in decoded.entries {
            let key = (UInt32(entry.layer) << 16) | UInt32(entry.expert)
            guard entry.layer < SlicedExpertLayout.layerCount,
                entry.expert < SlicedExpertLayout.expertsPerLayer,
                entry.channelCount == 128 || entry.channelCount == 192,
                entry.byteLength > 0,
                entry.byteLength == Self.alignedExpertBytesQ3(channels: entry.channelCount),
                entry.byteLength <= decoded.slotByteStride,
                entry.byteOffset <= fileSize,
                entry.byteOffset <= UInt64(Int.max),
                UInt64(entry.byteLength) <= fileSize - entry.byteOffset,
                seen.insert(key).inserted,
                let slice = try? layout.routedSlice(layer: entry.layer, expert: entry.expert, rank: rank),
                Int(slice.channelCount) == entry.channelCount
            else { return nil }
        }
        guard let r = try? NVMeSliceReader(fileURL: binURL, metalDevice: metalDevice) else { return nil }
        self.manifest = decoded
        self.slotByteStride = decoded.slotByteStride
        var map: [UInt32: ExpertQ3Entry] = [:]
        map.reserveCapacity(decoded.entries.count)
        for e in decoded.entries {
            map[(UInt32(e.layer) << 16) | UInt32(e.expert)] = e
        }
        self.lookup = map
        self.reader = r
        self.fileSize = fileSize
    }

    public func entry(layer: UInt8, expert: UInt16) -> ExpertQ3Entry? {
        lookup[(UInt32(layer) << 16) | UInt32(expert)]
    }

    public func loadBatch(into slab: MTLBuffer, requests: [(entry: ExpertQ3Entry, bufferOffset: Int)]) throws {
        if requests.isEmpty { return }
        for request in requests {
            let entry = request.entry
            guard request.bufferOffset >= 0,
                request.bufferOffset <= slab.length,
                entry.channelCount == 128 || entry.channelCount == 192,
                entry.byteLength > 0,
                entry.byteLength == Self.alignedExpertBytesQ3(channels: entry.channelCount),
                entry.byteLength <= slotByteStride,
                entry.byteLength <= slab.length - request.bufferOffset,
                entry.byteOffset <= fileSize,
                entry.byteOffset <= UInt64(Int.max),
                UInt64(entry.byteLength) <= fileSize - entry.byteOffset
            else { throw ExpertQ3StoreError.readFailed("invalid Q3 read bounds") }
        }
        try reader.readIntoMetalBuffer(
            slab,
            requests: requests.map {
                MetalBufferReadRequest(
                    fileOffset: Int($0.entry.byteOffset),
                    byteCount: $0.entry.byteLength,
                    bufferOffset: $0.bufferOffset
                )
            }
        )
    }

    /// Re-quantizes a group-64 Q4 inline tile (36 B) into a group-64 Q3 inline tile (28 B: 24 B packed 3-bit + 2 B BF16 scale + 2 B BF16 bias).
    public static func requantizeQ4TileToQ3(src: UnsafeRawPointer, dst: UnsafeMutableRawPointer) {
        let scaleBits = src.load(fromByteOffset: 32, as: UInt16.self)
        let biasBits = src.load(fromByteOffset: 34, as: UInt16.self)
        let q4Scale = Float(bitPattern: UInt32(scaleBits) << 16)
        let q4Bias = Float(bitPattern: UInt32(biasBits) << 16)

        var vals = [Float](repeating: 0, count: 64)
        var minV = Float.greatestFiniteMagnitude
        var maxV = -Float.greatestFiniteMagnitude
        let bytes = src.assumingMemoryBound(to: UInt8.self)
        for i in 0..<32 {
            let b = bytes[i]
            let w0 = Float(b & 0xF) * q4Scale + q4Bias
            let w1 = Float((b >> 4) & 0xF) * q4Scale + q4Bias
            vals[2 * i] = w0
            vals[2 * i + 1] = w1
            if w0 < minV { minV = w0 }
            if w0 > maxV { maxV = w0 }
            if w1 < minV { minV = w1 }
            if w1 > maxV { maxV = w1 }
        }

        let range = maxV - minV
        let q3Scale = range > 0 ? range / 7.0 : 0.0
        let invScale = q3Scale > 0 ? 1.0 / q3Scale : 0.0
        let outBytes = dst.assumingMemoryBound(to: UInt8.self)
        // Pack 8 weights (3 bits each = 24 bits = 3 bytes) per lane_in_g in 0..<8
        for lane in 0..<8 {
            var packed: UInt32 = 0
            for j in 0..<8 {
                let q = UInt32(max(0, min(7, Int(((vals[lane * 8 + j] - minV) * invScale).rounded(.toNearestOrEven)))))
                packed |= (q << (j * 3))
            }
            outBytes[lane * 3] = UInt8(packed & 0xFF)
            outBytes[lane * 3 + 1] = UInt8((packed >> 8) & 0xFF)
            outBytes[lane * 3 + 2] = UInt8((packed >> 16) & 0xFF)
        }
        let q3ScaleBF16 = UInt16(truncatingIfNeeded: (q3Scale.bitPattern &+ 0x7FFF &+ ((q3Scale.bitPattern >> 16) & 1)) >> 16)
        let q3BiasBF16 = UInt16(truncatingIfNeeded: (minV.bitPattern &+ 0x7FFF &+ ((minV.bitPattern >> 16) & 1)) >> 16)
        dst.storeBytes(of: q3ScaleBF16, toByteOffset: 24, as: UInt16.self)
        dst.storeBytes(of: q3BiasBF16, toByteOffset: 26, as: UInt16.self)
    }

    public static func alignedExpertBytesQ3(channels: Int, hiddenDim: Int = 2560) -> Int {
        let gateUpBytes = 2 * channels * (hiddenDim / 64) * tileBytes
        let downBytes = hiddenDim * (channels / 64) * tileBytes
        let raw = gateUpBytes + downBytes
        return ((raw + 16_383) / 16_384) * 16_384
    }

    /// New manifests bind the binary by length and SHA-256 so a crash between the
    /// binary and manifest renames fails closed instead of loading a mismatched pair.
    private static func validateBinaryBinding(
        manifest: ExpertQ3Manifest,
        fileSize: UInt64,
        fd: Int32
    ) -> Bool {
        switch (manifest.binaryByteLength, manifest.binarySHA256) {
        case (nil, nil):
            // Backward compatibility for manifests written before the binding fields existed.
            return true
        case let (length?, expectedSHA256?):
            guard length >= 0, UInt64(length) == fileSize, expectedSHA256.count == 64 else {
                return false
            }
            guard let actual = sha256Hex(fileDescriptor: fd, byteCount: fileSize) else {
                return false
            }
            return actual == expectedSHA256.lowercased()
        default:
            return false
        }
    }

    private static func sha256Hex(fileDescriptor fd: Int32, byteCount: UInt64) -> String? {
        guard byteCount <= UInt64(Int64.max) else { return nil }
        var hasher = SHA256()
        var buffer = [UInt8](repeating: 0, count: 4 * 1024 * 1024)
        var offset: UInt64 = 0
        while offset < byteCount {
            let request = Int(min(UInt64(buffer.count), byteCount - offset))
            let count = buffer.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                while true {
                    let result = Darwin.pread(fd, base, request, off_t(offset))
                    if result < 0, errno == EINTR { continue }
                    return result
                }
            }
            guard count > 0 else { return nil }
            buffer.withUnsafeBytes { raw in
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: raw.baseAddress, count: count))
            }
            offset += UInt64(count)
        }
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    private static func writeStagedFile(data: Data, to url: URL) throws {
        let fd = Darwin.open(url.path, O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard fd >= 0 else { throw ExpertQ3StoreError.openFailed(url.path, errno) }
        var isOpen = true
        var completed = false
        defer {
            if isOpen { _ = Darwin.close(fd) }
            if !completed { _ = Darwin.unlink(url.path) }
        }
        try data.withUnsafeBytes { raw in
            var written = 0
            while written < raw.count {
                guard let base = raw.baseAddress else {
                    throw ExpertQ3StoreError.writeFailed(url.path)
                }
                let n = Darwin.write(fd, base.advanced(by: written), raw.count - written)
                if n < 0, errno == EINTR { continue }
                guard n > 0 else { throw ExpertQ3StoreError.writeFailed(url.path) }
                written += n
            }
        }
        guard Darwin.fsync(fd) == 0 else {
            throw ExpertQ3StoreError.writeFailed(url.path)
        }
        guard Darwin.close(fd) == 0 else {
            isOpen = false
            throw ExpertQ3StoreError.writeFailed(url.path)
        }
        isOpen = false
        completed = true
    }

    private static func syncDirectory(_ directory: URL) throws {
        let fd = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard fd >= 0 else {
            throw ExpertQ3StoreError.openFailed(directory.path, errno)
        }
        defer { Darwin.close(fd) }
        guard Darwin.fsync(fd) == 0 else {
            throw ExpertQ3StoreError.writeFailed(directory.path)
        }
    }

    public static func quantizePackage(packageRoot: URL) throws -> ExpertQ3Manifest {
        let manifestData = try Data(contentsOf: packageRoot.appendingPathComponent("manifest.json"))
        let nodeManifest = try JSONDecoder().decode(NodePackageManifest.self, from: manifestData)
        let binURL = packageRoot.appendingPathComponent(Self.binaryFileName)
        let manifestURL = packageRoot.appendingPathComponent(Self.manifestFileName)
        let temporaryBinURL = packageRoot.appendingPathComponent(
            ".\(Self.binaryFileName).\(UUID().uuidString).tmp")
        let temporaryManifestURL = packageRoot.appendingPathComponent(
            ".\(Self.manifestFileName).\(UUID().uuidString).tmp")
        let outFd = Darwin.open(
            temporaryBinURL.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard outFd >= 0 else { throw ExpertQ3StoreError.openFailed(temporaryBinURL.path, errno) }
        var outputOpen = true
        var binPublished = false
        var manifestStaged = false
        var manifestPublished = false
        defer {
            if outputOpen { _ = Darwin.close(outFd) }
            if !binPublished { _ = Darwin.unlink(temporaryBinURL.path) }
            if manifestStaged, !manifestPublished { _ = Darwin.unlink(temporaryManifestURL.path) }
        }

        let maxStride = alignedExpertBytesQ3(channels: 192)
        var entries: [ExpertQ3Entry] = []
        var currentOffset: UInt64 = 0
        var hasher = SHA256()
        var openInFds: [String: Int32] = [:]
        var inputSizes: [String: UInt64] = [:]
        defer { for fd in openInFds.values { Darwin.close(fd) } }

        var q4Buf = [UInt8](repeating: 0, count: 835_584)
        var q3Buf = [UInt8](repeating: 0, count: maxStride)

        for p in nodeManifest.placements {
            let name = p.tensor.rawValue
            guard name.hasPrefix("routed.layer.") else { continue }
            let parts = name.split(separator: ".")
            guard parts.count == 5,
                parts[0] == "routed",
                parts[1] == "layer",
                parts[3] == "expert",
                let layer = UInt8(parts[2]),
                let expert = UInt16(parts[4])
            else {
                throw ExpertQ3StoreError.invalidManifest
            }
            guard p.payloadRange.length <= UInt64(Int.max) else {
                throw ExpertQ3StoreError.readFailed(name)
            }
            let q4Len = Int(p.payloadRange.length)
            let channels: Int
            if q4Len == 557_056 {
                channels = 128
            } else if q4Len == 835_584 {
                channels = 192
            } else {
                throw ExpertQ3StoreError.invalidManifest
            }

            let payloadRel = p.payloadPath.rawValue
            let inFd: Int32
            if let existing = openInFds[payloadRel] {
                inFd = existing
            } else {
                let resolved = try PathContainment.resolveContainedFile(
                    relativePath: p.payloadPath, under: packageRoot
                )
                let path = resolved.path
                let fd = Darwin.open(path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
                guard fd >= 0 else { throw ExpertQ3StoreError.openFailed(path, errno) }
                var inputStatus = stat()
                guard Darwin.fstat(fd, &inputStatus) == 0,
                    (inputStatus.st_mode & S_IFMT) == S_IFREG,
                    inputStatus.st_size >= 0
                else {
                    Darwin.close(fd)
                    throw ExpertQ3StoreError.readFailed(path)
                }
                if Darwin.fcntl(fd, F_NOCACHE, 1) == -1 {
                    let err = errno
                    Darwin.close(fd)
                    throw ExpertQ3StoreError.openFailed(path, err)
                }
                openInFds[payloadRel] = fd
                inputSizes[payloadRel] = UInt64(inputStatus.st_size)
                inFd = fd
            }
            guard let inputSize = inputSizes[payloadRel], p.payloadRange.end <= inputSize else {
                throw ExpertQ3StoreError.readFailed(name)
            }

            guard q4Len <= q4Buf.count else { throw ExpertQ3StoreError.readFailed(name) }
            try q4Buf.withUnsafeMutableBytes { raw in
                var done = 0
                while done < q4Len {
                    guard let base = raw.baseAddress else { throw ExpertQ3StoreError.readFailed(name) }
                    let n = Darwin.pread(inFd, base.advanced(by: done), q4Len - done, off_t(p.payloadRange.offset) + off_t(done))
                    if n < 0, errno == EINTR { continue }
                    guard n > 0 else { throw ExpertQ3StoreError.readFailed(name) }
                    done += n
                }
            }

            let q3Len = alignedExpertBytesQ3(channels: channels)
            let numTiles = (2 * channels * (2560 / 64)) + (2560 * (channels / 64))
            try q3Buf.withUnsafeMutableBytes { dstRaw in
                guard let dst = dstRaw.baseAddress, q3Len <= dstRaw.count, numTiles * 28 <= q3Len else {
                    throw ExpertQ3StoreError.writeFailed(name)
                }
                memset(dst, 0, q3Len)
                try q4Buf.withUnsafeBytes { srcRaw in
                    guard let src = srcRaw.baseAddress, numTiles * 36 <= q4Len else {
                        throw ExpertQ3StoreError.readFailed(name)
                    }
                    for t in 0..<numTiles {
                        requantizeQ4TileToQ3(
                            src: src.advanced(by: t * 36),
                            dst: dst.advanced(by: t * 28)
                        )
                    }
                }
            }

            try q3Buf.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else {
                    throw ExpertQ3StoreError.writeFailed(name)
                }
                var written = 0
                while written < q3Len {
                    let n = Darwin.write(outFd, base.advanced(by: written), q3Len - written)
                    if n < 0, errno == EINTR { continue }
                    guard n > 0 else { throw ExpertQ3StoreError.writeFailed(name) }
                    written += n
                }
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: q3Len))
            }

            entries.append(
                ExpertQ3Entry(
                    layer: layer, expert: expert, channelCount: channels,
                    byteOffset: currentOffset, byteLength: q3Len
                ))
            currentOffset += UInt64(q3Len)
        }

        guard Darwin.fsync(outFd) == 0 else {
            throw ExpertQ3StoreError.writeFailed(temporaryBinURL.path)
        }
        guard Darwin.close(outFd) == 0 else {
            throw ExpertQ3StoreError.writeFailed(temporaryBinURL.path)
        }
        outputOpen = false
        guard currentOffset <= UInt64(Int.max) else {
            throw ExpertQ3StoreError.writeFailed(temporaryBinURL.path)
        }
        let binarySHA256 = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        let manifest = ExpertQ3Manifest(
            rank: nodeManifest.rank.rawValue,
            slotByteStride: maxStride,
            entries: entries,
            binarySHA256: binarySHA256,
            binaryByteLength: Int(currentOffset)
        )
        let manifestJSON = try JSONEncoder().encode(manifest)
        try Self.writeStagedFile(data: manifestJSON, to: temporaryManifestURL)
        manifestStaged = true
        guard Darwin.rename(temporaryBinURL.path, binURL.path) == 0 else {
            throw ExpertQ3StoreError.writeFailed(binURL.path)
        }
        binPublished = true
        try Self.syncDirectory(packageRoot)
        guard Darwin.rename(temporaryManifestURL.path, manifestURL.path) == 0 else {
            throw ExpertQ3StoreError.writeFailed(manifestURL.path)
        }
        manifestPublished = true
        try Self.syncDirectory(packageRoot)
        return manifest
    }
}
