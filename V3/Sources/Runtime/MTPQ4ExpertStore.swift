import CryptoKit
import Darwin
import Foundation

public struct MTPQ4ExpertManifest: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let gateUpOffset: UInt64
    public let gateUpExpertBytes: Int
    public let downOffset: UInt64
    public let downExpertBytes: Int
    public let expertCount: Int
    public let binarySHA256: String?
    public let binaryByteLength: UInt64?

    public init(
        formatVersion: Int = 1,
        gateUpOffset: UInt64,
        gateUpExpertBytes: Int,
        downOffset: UInt64,
        downExpertBytes: Int,
        expertCount: Int,
        binarySHA256: String? = nil,
        binaryByteLength: UInt64? = nil
    ) {
        self.formatVersion = formatVersion
        self.gateUpOffset = gateUpOffset
        self.gateUpExpertBytes = gateUpExpertBytes
        self.downOffset = downOffset
        self.downExpertBytes = downExpertBytes
        self.expertCount = expertCount
        self.binarySHA256 = binarySHA256
        self.binaryByteLength = binaryByteLength
    }
}

public enum MTPQ4ExpertStoreError: Error, Sendable {
    case openFailed(String, Int32)
    case readFailed(String, Int32)
    case writeFailed(String, Int32)
    case unsupportedTensor(String)
    case invalidManifest
    case nonFiniteInput
}

/// Group-64 inline Q4 store (`36 B / 64 weights`) for the two 3D MTP routed expert tensors
/// (`gate_up_proj` [512, 1280, 2560] and `down_proj` [512, 2560, 640]).
/// Reduces per-draft SSD I/O from 98.3 MB (BF16) to 27.6 MB (Q4) — 3.56x smaller.
public final class MTPQ4ExpertStore: @unchecked Sendable {
    public static let manifestFileName = "mtp_experts_q4.json"
    public static let binaryFileName = "mtp_experts_q4.bin"
    public static let gateUpTensorName = "mtp.layers.0.mlp.experts.gate_up_proj"
    public static let downTensorName = "mtp.layers.0.mlp.experts.down_proj"

    public let manifest: MTPQ4ExpertManifest
    private let fd: Int32

    public init?(overlayDirectory: URL) {
        let manifestURL = overlayDirectory.appendingPathComponent(Self.manifestFileName)
        let binURL = overlayDirectory.appendingPathComponent(Self.binaryFileName)
        guard FileManager.default.fileExists(atPath: manifestURL.path),
            FileManager.default.fileExists(atPath: binURL.path),
            let data = try? Data(contentsOf: manifestURL),
            let decoded = try? JSONDecoder().decode(MTPQ4ExpertManifest.self, from: data),
            decoded.formatVersion == 1,
            decoded.expertCount > 0,
            decoded.gateUpExpertBytes > 0, decoded.downExpertBytes > 0
        else { return nil }
        let opened = open(binURL.path, O_RDONLY | O_NOFOLLOW | O_CLOEXEC)
        guard opened >= 0 else { return nil }
        var st = stat()
        guard Darwin.fstat(opened, &st) == 0,
            (st.st_mode & S_IFMT) == S_IFREG,
            st.st_size >= 0
        else {
            Darwin.close(opened)
            return nil
        }
        let fileSize = UInt64(st.st_size)
        let (gateTotal, o1) = UInt64(decoded.expertCount).multipliedReportingOverflow(by: UInt64(decoded.gateUpExpertBytes))
        let (downTotal, o2) = UInt64(decoded.expertCount).multipliedReportingOverflow(by: UInt64(decoded.downExpertBytes))
        let (gateEnd, o3) = decoded.gateUpOffset.addingReportingOverflow(gateTotal)
        let (downEnd, o4) = decoded.downOffset.addingReportingOverflow(downTotal)
        let requiredBytes = max(gateEnd, downEnd)
        guard !o1, !o2, !o3, !o4,
            fileSize >= requiredBytes,
            Self.validateBinaryBinding(manifest: decoded, fileSize: fileSize, fd: opened)
        else {
            Darwin.close(opened)
            return nil
        }
        _ = Darwin.fcntl(opened, F_NOCACHE, 1)
        self.manifest = decoded
        self.fd = opened
    }

    deinit {
        close(fd)
    }

    private static func validateBinaryBinding(
        manifest: MTPQ4ExpertManifest,
        fileSize: UInt64,
        fd: Int32
    ) -> Bool {
        switch (manifest.binaryByteLength, manifest.binarySHA256) {
        case (nil, nil):
            // Backward compatibility for manifests written before binding fields existed;
            // still require exact expected file size when offsets are contiguous.
            let expected = manifest.downOffset + UInt64(manifest.expertCount) * UInt64(manifest.downExpertBytes)
            return manifest.gateUpOffset == 0 && fileSize == expected
        case let (length?, expectedSHA256?):
            guard length == fileSize, expectedSHA256.count == 64 else { return false }
            guard let actual = sha256Hex(fileDescriptor: fd, byteCount: fileSize) else { return false }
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

    public func expertByteCount(for tensorName: String) -> Int? {
        switch tensorName {
        case Self.gateUpTensorName: return manifest.gateUpExpertBytes
        case Self.downTensorName: return manifest.downExpertBytes
        default: return nil
        }
    }

    public func readExpert(named tensorName: String, expert: Int, into destination: UnsafeMutableRawPointer) throws {
        guard expert >= 0, expert < manifest.expertCount else {
            throw MTPQ4ExpertStoreError.invalidManifest
        }
        let baseOffset: UInt64
        let byteCount: Int
        switch tensorName {
        case Self.gateUpTensorName:
            let (relative, overflow) = UInt64(expert)
                .multipliedReportingOverflow(by: UInt64(manifest.gateUpExpertBytes))
            let (offset, addOverflow) = manifest.gateUpOffset.addingReportingOverflow(relative)
            guard !overflow, !addOverflow else { throw MTPQ4ExpertStoreError.invalidManifest }
            baseOffset = offset
            byteCount = manifest.gateUpExpertBytes
        case Self.downTensorName:
            let (relative, overflow) = UInt64(expert)
                .multipliedReportingOverflow(by: UInt64(manifest.downExpertBytes))
            let (offset, addOverflow) = manifest.downOffset.addingReportingOverflow(relative)
            guard !overflow, !addOverflow else { throw MTPQ4ExpertStoreError.invalidManifest }
            baseOffset = offset
            byteCount = manifest.downExpertBytes
        default:
            throw MTPQ4ExpertStoreError.unsupportedTensor(tensorName)
        }
        guard byteCount > 0, baseOffset <= UInt64(Int64.max),
            baseOffset <= UInt64(Int64.max) - UInt64(byteCount)
        else {
            throw MTPQ4ExpertStoreError.invalidManifest
        }
        var total = 0
        while total < byteCount {
            let n = pread(fd, destination.advanced(by: total), byteCount - total, off_t(baseOffset) + off_t(total))
            if n < 0 {
                if errno == EINTR { continue }
                throw MTPQ4ExpertStoreError.readFailed(tensorName, errno)
            }
            if n == 0 {
                throw MTPQ4ExpertStoreError.readFailed(tensorName, EIO)
            }
            total += n
        }
    }

    @inline(__always)
    private static func floatToBF16NearestEven(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let rounding = ((bits >> 16) & 1) &+ 0x7FFF
        return UInt16(truncatingIfNeeded: (bits &+ rounding) >> 16)
    }

    /// Quantizes one BF16 `[rows, cols]` matrix (`cols % 64 == 0`) into group-64 inline Q4 tiles
    /// (`36 bytes` per 64 weights: 32 bytes nibble pairs `[lo | hi << 4]` + BF16 scale + BF16 bias),
    /// validating input length and finite weights and using round-to-nearest-even BF16 scale/bias encoding.
    public static func quantizeBF16ToQ4InlineChecked(bf16Bytes: Data, rows: Int, cols: Int) throws -> Data {
        guard rows >= 0, cols > 0, cols % 64 == 0 else {
            throw MTPQ4ExpertStoreError.invalidManifest
        }
        let (elemCount, o1) = rows.multipliedReportingOverflow(by: cols)
        let (requiredBytes, o2) = elemCount.multipliedReportingOverflow(by: 2)
        guard !o1, !o2, bf16Bytes.count >= requiredBytes else {
            throw MTPQ4ExpertStoreError.invalidManifest
        }
        let groupsPerRow = cols / 64
        let outBytes = rows * groupsPerRow * 36
        var out = Data(count: outBytes)
        try bf16Bytes.withUnsafeBytes { rawIn in
            let inU16 = rawIn.bindMemory(to: UInt16.self)
            try out.withUnsafeMutableBytes { rawOut in
                for r in 0..<rows {
                    let rowInBase = r * cols
                    let rowOutBase = r * groupsPerRow * 36
                    for g in 0..<groupsPerRow {
                        let gIn = rowInBase + g * 64
                        var minVal = Float.greatestFiniteMagnitude
                        var maxVal = -Float.greatestFiniteMagnitude
                        var vals = [Float](repeating: 0, count: 64)
                        for j in 0..<64 {
                            let f = Float(bitPattern: UInt32(inU16[gIn + j]) << 16)
                            guard f.isFinite else {
                                throw MTPQ4ExpertStoreError.nonFiniteInput
                            }
                            vals[j] = f
                            if f < minVal { minVal = f }
                            if f > maxVal { maxVal = f }
                        }
                        let scale = (maxVal > minVal) ? (maxVal - minVal) / 15.0 : 0.0
                        let invScale = (scale > 0) ? (1.0 / scale) : 0.0
                        let tileOffset = rowOutBase + g * 36
                        for j in 0..<32 {
                            let q0 = UInt8(min(15, max(0, Int(((vals[j * 2] - minVal) * invScale).rounded(.toNearestOrEven)))))
                            let q1 = UInt8(min(15, max(0, Int(((vals[j * 2 + 1] - minVal) * invScale).rounded(.toNearestOrEven)))))
                            rawOut[tileOffset + j] = q0 | (q1 << 4)
                        }
                        let scaleBF16 = floatToBF16NearestEven(scale)
                        let biasBF16 = floatToBF16NearestEven(minVal)
                        rawOut[tileOffset + 32] = UInt8(scaleBF16 & 0xFF)
                        rawOut[tileOffset + 33] = UInt8(scaleBF16 >> 8)
                        rawOut[tileOffset + 34] = UInt8(biasBF16 & 0xFF)
                        rawOut[tileOffset + 35] = UInt8(biasBF16 >> 8)
                    }
                }
            }
        }
        return out
    }

    public static func quantizeBF16ToQ4Inline(bf16Bytes: Data, rows: Int, cols: Int) -> Data {
        precondition(rows >= 0 && cols > 0 && cols % 64 == 0, "cols must be a positive multiple of 64")
        let (elemCount, o1) = rows.multipliedReportingOverflow(by: cols)
        let (requiredBytes, o2) = elemCount.multipliedReportingOverflow(by: 2)
        precondition(!o1 && !o2 && bf16Bytes.count >= requiredBytes, "bf16Bytes too short for rows*cols*2")
        do {
            return try quantizeBF16ToQ4InlineChecked(bf16Bytes: bf16Bytes, rows: rows, cols: cols)
        } catch {
            preconditionFailure("quantizeBF16ToQ4Inline failed on non-finite or invalid input: \(error)")
        }
    }

    private static func syncDirectory(_ directory: URL) throws {
        let dirFD = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard dirFD >= 0 else {
            throw MTPQ4ExpertStoreError.openFailed(directory.path, errno)
        }
        defer { Darwin.close(dirFD) }
        guard Darwin.fsync(dirFD) == 0 else {
            throw MTPQ4ExpertStoreError.writeFailed(directory.path, errno)
        }
    }

    public static func quantizeOverlay(overlayDirectory: URL) throws -> MTPQ4ExpertManifest {
        let adapter = try MTPBF16TensorAdapter(overlayRoot: overlayDirectory)
        let gateDesc = try adapter.descriptor(named: gateUpTensorName)
        let downDesc = try adapter.descriptor(named: downTensorName)
        let expertCount = gateDesc.shape[0]
        let gateRows = gateDesc.shape[1], gateCols = gateDesc.shape[2]
        let downRows = downDesc.shape[1], downCols = downDesc.shape[2]
        let gateExpertBytes = gateRows * (gateCols / 64) * 36
        let downExpertBytes = downRows * (downCols / 64) * 36

        let binURL = overlayDirectory.appendingPathComponent(binaryFileName)
        let manifestURL = overlayDirectory.appendingPathComponent(manifestFileName)
        let tempBinURL = overlayDirectory.appendingPathComponent(".\(binaryFileName).\(UUID().uuidString).tmp")
        let tempManifestURL = overlayDirectory.appendingPathComponent(".\(manifestFileName).\(UUID().uuidString).tmp")

        let outFD = Darwin.open(tempBinURL.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard outFD >= 0 else {
            throw MTPQ4ExpertStoreError.openFailed(tempBinURL.path, errno)
        }
        var outOpen = true
        var binPublished = false
        var manifestStaged = false
        var manifestPublished = false
        defer {
            if outOpen { _ = Darwin.close(outFD) }
            if !binPublished { _ = Darwin.unlink(tempBinURL.path) }
            if manifestStaged, !manifestPublished { _ = Darwin.unlink(tempManifestURL.path) }
        }

        var hasher = SHA256()
        var totalWrittenBytes: UInt64 = 0

        func writeAll(_ data: Data) throws {
            try data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else {
                    throw MTPQ4ExpertStoreError.writeFailed(tempBinURL.path, EINVAL)
                }
                var written = 0
                while written < data.count {
                    let n = Darwin.write(outFD, base.advanced(by: written), data.count - written)
                    if n < 0 {
                        if errno == EINTR { continue }
                        throw MTPQ4ExpertStoreError.writeFailed(tempBinURL.path, errno)
                    }
                    if n == 0 {
                        throw MTPQ4ExpertStoreError.writeFailed(tempBinURL.path, EIO)
                    }
                    written += n
                }
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: data.count))
                totalWrittenBytes += UInt64(data.count)
            }
        }

        for e in 0..<expertCount {
            let bf16 = try adapter.readExpert(named: gateUpTensorName, expert: e)
            let q4 = try quantizeBF16ToQ4InlineChecked(bf16Bytes: bf16, rows: gateRows, cols: gateCols)
            try writeAll(q4)
        }
        let downOffset = UInt64(expertCount) * UInt64(gateExpertBytes)
        for e in 0..<expertCount {
            let bf16 = try adapter.readExpert(named: downTensorName, expert: e)
            let q4 = try quantizeBF16ToQ4InlineChecked(bf16Bytes: bf16, rows: downRows, cols: downCols)
            try writeAll(q4)
        }

        guard Darwin.fsync(outFD) == 0 else {
            throw MTPQ4ExpertStoreError.writeFailed(tempBinURL.path, errno)
        }
        guard Darwin.close(outFD) == 0 else {
            outOpen = false
            throw MTPQ4ExpertStoreError.writeFailed(tempBinURL.path, errno)
        }
        outOpen = false

        let binarySHA256 = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        let manifest = MTPQ4ExpertManifest(
            gateUpOffset: 0,
            gateUpExpertBytes: gateExpertBytes,
            downOffset: downOffset,
            downExpertBytes: downExpertBytes,
            expertCount: expertCount,
            binarySHA256: binarySHA256,
            binaryByteLength: totalWrittenBytes
        )
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        let manifestData = try enc.encode(manifest)

        let mFD = Darwin.open(tempManifestURL.path, O_CREAT | O_EXCL | O_WRONLY | O_NOFOLLOW | O_CLOEXEC, 0o644)
        guard mFD >= 0 else {
            throw MTPQ4ExpertStoreError.openFailed(tempManifestURL.path, errno)
        }
        manifestStaged = true
        var mOpen = true
        defer { if mOpen { _ = Darwin.close(mFD) } }
        try manifestData.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else {
                throw MTPQ4ExpertStoreError.writeFailed(tempManifestURL.path, EINVAL)
            }
            var written = 0
            while written < manifestData.count {
                let n = Darwin.write(mFD, base.advanced(by: written), manifestData.count - written)
                if n < 0 {
                    if errno == EINTR { continue }
                    throw MTPQ4ExpertStoreError.writeFailed(tempManifestURL.path, errno)
                }
                if n == 0 {
                    throw MTPQ4ExpertStoreError.writeFailed(tempManifestURL.path, EIO)
                }
                written += n
            }
        }
        guard Darwin.fsync(mFD) == 0 else {
            throw MTPQ4ExpertStoreError.writeFailed(tempManifestURL.path, errno)
        }
        guard Darwin.close(mFD) == 0 else {
            mOpen = false
            throw MTPQ4ExpertStoreError.writeFailed(tempManifestURL.path, errno)
        }
        mOpen = false

        guard Darwin.rename(tempBinURL.path, binURL.path) == 0 else {
            throw MTPQ4ExpertStoreError.writeFailed(binURL.path, errno)
        }
        binPublished = true
        try syncDirectory(overlayDirectory)
        guard Darwin.rename(tempManifestURL.path, manifestURL.path) == 0 else {
            throw MTPQ4ExpertStoreError.writeFailed(manifestURL.path, errno)
        }
        manifestPublished = true
        try syncDirectory(overlayDirectory)
        return manifest
    }
}
