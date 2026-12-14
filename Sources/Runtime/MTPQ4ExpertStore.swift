import Foundation
import Darwin

public struct MTPQ4ExpertManifest: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let gateUpOffset: UInt64
    public let gateUpExpertBytes: Int
    public let downOffset: UInt64
    public let downExpertBytes: Int
    public let expertCount: Int

    public init(
        formatVersion: Int = 1,
        gateUpOffset: UInt64,
        gateUpExpertBytes: Int,
        downOffset: UInt64,
        downExpertBytes: Int,
        expertCount: Int
    ) {
        self.formatVersion = formatVersion
        self.gateUpOffset = gateUpOffset
        self.gateUpExpertBytes = gateUpExpertBytes
        self.downOffset = downOffset
        self.downExpertBytes = downExpertBytes
        self.expertCount = expertCount
    }
}

public enum MTPQ4ExpertStoreError: Error, Sendable {
    case openFailed(String, Int32)
    case readFailed(String, Int32)
    case writeFailed(String, Int32)
    case unsupportedTensor(String)
    case invalidManifest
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
        let opened = open(binURL.path, O_RDONLY)
        guard opened >= 0 else { return nil }
        self.manifest = decoded
        self.fd = opened
    }

    deinit {
        close(fd)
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
            if n <= 0 {
                throw MTPQ4ExpertStoreError.readFailed(tensorName, errno)
            }
            total += n
        }
    }

    /// Quantizes one BF16 `[rows, cols]` matrix (`cols % 64 == 0`) into group-64 inline Q4 tiles
    /// (`36 bytes` per 64 weights: 32 bytes nibble pairs `[lo | hi << 4]` + BF16 scale + BF16 bias).
    public static func quantizeBF16ToQ4Inline(bf16Bytes: Data, rows: Int, cols: Int) -> Data {
        precondition(cols % 64 == 0)
        let groupsPerRow = cols / 64
        let outBytes = rows * groupsPerRow * 36
        var out = Data(count: outBytes)
        bf16Bytes.withUnsafeBytes { rawIn in
            let inU16 = rawIn.bindMemory(to: UInt16.self)
            out.withUnsafeMutableBytes { rawOut in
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
                            vals[j] = f
                            if f < minVal { minVal = f }
                            if f > maxVal { maxVal = f }
                        }
                        let scale = (maxVal > minVal) ? (maxVal - minVal) / 15.0 : 0.0
                        let invScale = (scale > 0) ? (1.0 / scale) : 0.0
                        let tileOffset = rowOutBase + g * 36
                        for j in 0..<32 {
                            let q0 = UInt8(min(15, max(0, Int(((vals[j * 2] - minVal) * invScale).rounded()))))
                            let q1 = UInt8(min(15, max(0, Int(((vals[j * 2 + 1] - minVal) * invScale).rounded()))))
                            rawOut[tileOffset + j] = q0 | (q1 << 4)
                        }
                        let scaleBF16 = UInt16(scale.bitPattern >> 16)
                        let biasBF16 = UInt16(minVal.bitPattern >> 16)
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
        let outFD = open(binURL.path, O_CREAT | O_WRONLY | O_TRUNC, 0o644)
        guard outFD >= 0 else {
            throw MTPQ4ExpertStoreError.openFailed(binURL.path, errno)
        }
        defer { close(outFD) }

        func writeAll(_ data: Data) throws {
            try data.withUnsafeBytes { raw in
                var written = 0
                while written < data.count {
                    guard let base = raw.baseAddress else { throw MTPQ4ExpertStoreError.writeFailed(binURL.path, EINVAL) }
                    let n = Darwin.write(outFD, base.advanced(by: written), data.count - written)
                    if n <= 0 { throw MTPQ4ExpertStoreError.writeFailed(binURL.path, errno) }
                    written += n
                }
            }
        }

        for e in 0..<expertCount {
            let bf16 = try adapter.readExpert(named: gateUpTensorName, expert: e)
            let q4 = quantizeBF16ToQ4Inline(bf16Bytes: bf16, rows: gateRows, cols: gateCols)
            try writeAll(q4)
        }
        let downOffset = UInt64(expertCount) * UInt64(gateExpertBytes)
        for e in 0..<expertCount {
            let bf16 = try adapter.readExpert(named: downTensorName, expert: e)
            let q4 = quantizeBF16ToQ4Inline(bf16Bytes: bf16, rows: downRows, cols: downCols)
            try writeAll(q4)
        }

        let manifest = MTPQ4ExpertManifest(
            gateUpOffset: 0,
            gateUpExpertBytes: gateExpertBytes,
            downOffset: downOffset,
            downExpertBytes: downExpertBytes,
            expertCount: expertCount
        )
        let manifestURL = overlayDirectory.appendingPathComponent(manifestFileName)
        let enc = JSONEncoder()
        enc.outputFormatting = [.prettyPrinted, .sortedKeys]
        try enc.encode(manifest).write(to: manifestURL, options: .atomic)
        return manifest
    }
}
