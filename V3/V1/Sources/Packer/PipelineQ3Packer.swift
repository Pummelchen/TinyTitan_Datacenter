import CryptoKit
import Darwin
import Foundation
import Core
import Package

public struct PipelineStageExpertEntry: Codable, Equatable, Sendable {
    public let layer: UInt8
    public let expert: UInt16
    public let byteOffset: UInt64
    public let byteLength: Int

    public init(layer: UInt8, expert: UInt16, byteOffset: UInt64, byteLength: Int) {
        self.layer = layer
        self.expert = expert
        self.byteOffset = byteOffset
        self.byteLength = byteLength
    }
}

public struct PipelineStageDenseEntry: Codable, Equatable, Sendable {
    public let name: String
    public let dtype: String
    public let shape: [Int]
    public let byteOffset: UInt64
    public let byteLength: Int

    public init(name: String, dtype: String, shape: [Int], byteOffset: UInt64, byteLength: Int) {
        self.name = name
        self.dtype = dtype
        self.shape = shape
        self.byteOffset = byteOffset
        self.byteLength = byteLength
    }
}

public struct PipelineStageManifest: Codable, Equatable, Sendable {
    public let formatVersion: Int
    public let stage: Int
    public let layerStart: Int
    public let layerEnd: Int
    public let expertSlotStride: Int
    public let experts: [PipelineStageExpertEntry]
    public let dense: [PipelineStageDenseEntry]
    public let sourceManifestSHA256: String?
    public let expertsSHA256: String?
    public let expertsByteLength: UInt64?
    public let denseSHA256: String?
    public let denseByteLength: UInt64?

    public init(
        formatVersion: Int = 1,
        stage: Int,
        layerStart: Int,
        layerEnd: Int,
        expertSlotStride: Int,
        experts: [PipelineStageExpertEntry],
        dense: [PipelineStageDenseEntry],
        sourceManifestSHA256: String? = nil,
        expertsSHA256: String? = nil,
        expertsByteLength: UInt64? = nil,
        denseSHA256: String? = nil,
        denseByteLength: UInt64? = nil
    ) {
        self.formatVersion = formatVersion
        self.stage = stage
        self.layerStart = layerStart
        self.layerEnd = layerEnd
        self.expertSlotStride = expertSlotStride
        self.experts = experts
        self.dense = dense
        self.sourceManifestSHA256 = sourceManifestSHA256
        self.expertsSHA256 = expertsSHA256
        self.expertsByteLength = expertsByteLength
        self.denseSHA256 = denseSHA256
        self.denseByteLength = denseByteLength
    }
}

/// Plan V4: 12-layer-per-node Pipeline Parallelism packer with 8-level Q3 whole routed experts
/// (`28 B / 64 weights`, `2,162,688 B` / whole 640-channel expert, ~12.67 GiB experts + ~1.2 GiB dense per node).
public enum PipelineQ3Packer {
    public static let expertsFileName = "stage_experts_q3.bin"
    public static let denseFileName = "stage_dense.bin"
    public static let manifestFileName = "stage_manifest.json"
    public static let wholeExpertQ3Stride = 2_162_688 // 16 KiB aligned ((2*640*40 + 2560*10) * 28 = 2,150,400)

    public static func packStage(
        sourceDirectory: URL,
        outputDirectory: URL,
        stage: Int,
        denseOnly: Bool = false,
        verifySource: Bool = true
    ) throws -> PipelineStageManifest {
        guard (0..<4).contains(stage) else {
            throw V3PackerError.invalidRankCount(stage)
        }
        let layerStart = stage * 12
        let layerEnd = layerStart + 12
        let parentDirectory = outputDirectory.deletingLastPathComponent()
        try FileManager.default.createDirectory(at: parentDirectory, withIntermediateDirectories: true)
        let stagingDirectory = parentDirectory.appendingPathComponent(
            ".\(outputDirectory.lastPathComponent).staging-\(UUID().uuidString)")
        try FileManager.default.createDirectory(
            at: stagingDirectory, withIntermediateDirectories: false)
        defer { try? FileManager.default.removeItem(at: stagingDirectory) }

        let reader = try SSDAIReader(rootDirectory: sourceDirectory)
        let verifiedSourceDigest: String?
        if verifySource {
            verifiedSourceDigest = try reader.verifySource().hex
        } else {
            verifiedSourceDigest = nil
        }
        let expertOutput = try StagedFile(directory: stagingDirectory, fileName: expertsFileName)
        let denseOutput = try StagedFile(directory: stagingDirectory, fileName: denseFileName)

        var expertEntries: [PipelineStageExpertEntry] = []
        var expOffset: UInt64 = 0
        if !denseOnly {
            expertEntries.reserveCapacity(12 * 512)
            var q3Record = [UInt8](repeating: 0, count: wholeExpertQ3Stride)

            // 1. Pack 12 layers x 512 whole routed experts (640 channels) into 8-level Q3 inline
            for layer in layerStart..<layerEnd {
                let rowGroups = 2560 / 64
                let rowQ3Bytes = rowGroups * 28
                let dnBase = 1280 * rowQ3Bytes
                let dnGroups = 640 / 64
                let dnRowQ3Bytes = dnGroups * 28

                for exp in 0..<512 {
                    let gW = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "gate")
                    let gS = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "gate_scales")
                    let gB = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "gate_biases")
                    let uW = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "up")
                    let uS = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "up_scales")
                    let uB = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "up_biases")
                    let dW = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "down")
                    let dS = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "down_scales")
                    let dB = try reader.readPackedExpertTensor(layer: layer, expert: exp, tensor: "down_biases")

                    try q3Record.withUnsafeMutableBytes { dst in
                        guard let base = dst.baseAddress else { throw V3PackerError.ioFailed("empty Q3 expert record") }
                        memset(base, 0, wholeExpertQ3Stride)

                        func packRows(
                            _ weights: Data, _ scales: Data, _ biases: Data,
                            rows: Int, groups: Int, offset: Int, stride: Int
                        ) throws {
                            try weights.withUnsafeBytes { w in
                                try scales.withUnsafeBytes { s in
                                    try biases.withUnsafeBytes { b in
                                        let tiles = rows * groups
                                        guard w.count == tiles * 32, s.count == tiles * 2, b.count == tiles * 2,
                                            let wBase = w.baseAddress, let sBase = s.baseAddress, let bBase = b.baseAddress,
                                            offset + (rows - 1) * stride + groups * 28 <= dst.count
                                        else { throw V3PackerError.invalidSourceGeometry("Q3 expert tensor size mismatch") }
                                        for row in 0..<rows {
                                            packQ4RowToQ3(
                                                wSrc: wBase.advanced(by: row * groups * 32),
                                                sSrc: sBase.advanced(by: row * groups * 2),
                                                bSrc: bBase.advanced(by: row * groups * 2),
                                                dst: base.advanced(by: offset + row * stride), groups: groups
                                            )
                                        }
                                    }
                                }
                            }
                        }

                        try packRows(gW, gS, gB, rows: 640, groups: rowGroups, offset: 0, stride: 2 * rowQ3Bytes)
                        try packRows(uW, uS, uB, rows: 640, groups: rowGroups, offset: rowQ3Bytes, stride: 2 * rowQ3Bytes)
                        try packRows(dW, dS, dB, rows: 2560, groups: dnGroups, offset: dnBase, stride: dnRowQ3Bytes)
                    }

                    try expertOutput.write(q3Record)
                    expertEntries.append(
                        PipelineStageExpertEntry(
                            layer: UInt8(layer), expert: UInt16(exp),
                            byteOffset: expOffset, byteLength: wholeExpertQ3Stride
                        ))
                    expOffset += UInt64(wholeExpertQ3Stride)
                }
                print("  stage \(stage): packed layer \(layer) (512 whole Q3 experts)")
            }
        }

        // 2. Pack dense weights for layers in stage (plus embed/PLE on stage 0, mixer/lm_head on stage 3)
        var denseEntries: [PipelineStageDenseEntry] = []
        var denseOffset: UInt64 = 0
        for name in reader.tensors.keys.sorted() {
            guard shouldIncludeDense(name: name, stage: stage, layerStart: layerStart, layerEnd: layerEnd) else { continue }
            guard let info = reader.tensors[name] else { continue }
            let raw: Data
            if info.bits == 8, info.shape.count == 2, info.scaleByteLength > 0, info.biasByteLength > 0 {
                let w = try reader.readTensorBytes(named: name)
                let s = try reader.readTensorScaleBytes(named: name)
                let b = try reader.readTensorBiasBytes(named: name)
                raw = try TilePacker.packQ8Inline(
                    packedWeights: w, scalesBF16: s, biasesBF16: b,
                    rows: info.shape[0], cols: info.shape[1]
                )
            } else {
                raw = try reader.readTensorBytes(named: name)
            }
            try denseOutput.write(raw)
            denseEntries.append(
                PipelineStageDenseEntry(
                    name: name, dtype: info.bits == 8 ? "Q8_INLINE" : info.dtype, shape: info.shape,
                    byteOffset: denseOffset, byteLength: raw.count
                ))
            denseOffset += UInt64(raw.count)
        }

        try expertOutput.seal()
        try denseOutput.seal()

        let manifest = PipelineStageManifest(
            stage: stage, layerStart: layerStart, layerEnd: layerEnd,
            expertSlotStride: wholeExpertQ3Stride,
            experts: expertEntries, dense: denseEntries,
            sourceManifestSHA256: verifiedSourceDigest,
            expertsSHA256: expertOutput.finalizedSHA256Hex,
            expertsByteLength: expOffset,
            denseSHA256: denseOutput.finalizedSHA256Hex,
            denseByteLength: denseOffset
        )
        let data = try JSONEncoder().encode(manifest)
        let manifestOutput = try StagedFile(directory: stagingDirectory, fileName: manifestFileName)
        try manifestOutput.write(data)
        try manifestOutput.seal()
        try expertOutput.publish()
        try denseOutput.publish()
        try manifestOutput.publish()
        try syncDirectory(stagingDirectory)

        // Publish the complete generation as one directory swap. Consumers see
        // either the old bin/manifest set or the new one, never a mixed pair.
        var isDirectory: ObjCBool = false
        let outputExists = FileManager.default.fileExists(
            atPath: outputDirectory.path, isDirectory: &isDirectory)
        if outputExists, !isDirectory.boolValue {
            throw V3PackerError.ioFailed(
                "output path is not a directory: \(outputDirectory.path)")
        }
        if outputExists {
            guard Darwin.renamex_np(
                stagingDirectory.path, outputDirectory.path, UInt32(RENAME_SWAP)) == 0
            else {
                throw V3PackerError.ioFailed(
                    "atomic stage swap failed for \(outputDirectory.path): errno=\(errno)")
            }
            try? FileManager.default.removeItem(at: stagingDirectory)
        } else {
            guard Darwin.rename(stagingDirectory.path, outputDirectory.path) == 0 else {
                throw V3PackerError.ioFailed(
                    "atomic stage publish failed for \(outputDirectory.path): errno=\(errno)")
            }
        }
        try syncDirectory(parentDirectory)
        return manifest
    }

    private final class StagedFile {
        let finalURL: URL
        let temporaryURL: URL
        private let fd: Int32
        private var hasher = SHA256()
        private(set) var finalizedSHA256Hex: String?
        private var isSealed = false
        private var isPublished = false

        init(directory: URL, fileName: String) throws {
            finalURL = directory.appendingPathComponent(fileName)
            temporaryURL = directory.appendingPathComponent(".\(fileName).staging-\(UUID().uuidString)")
            let opened = Darwin.open(
                temporaryURL.path,
                O_WRONLY | O_CREAT | O_EXCL | O_NOFOLLOW | O_CLOEXEC,
                0o644
            )
            fd = opened
            guard opened >= 0 else {
                throw V3PackerError.ioFailed("open \(temporaryURL.path): errno=\(errno)")
            }
        }

        func write(_ bytes: [UInt8]) throws {
            guard !isSealed, !isPublished else {
                throw V3PackerError.ioFailed("staged output is no longer writable: \(temporaryURL.path)")
            }
            try bytes.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else {
                    if bytes.isEmpty { return }
                    throw V3PackerError.ioFailed("missing write buffer")
                }
                var written = 0
                while written < bytes.count {
                    let n = Darwin.write(fd, base.advanced(by: written), bytes.count - written)
                    if n < 0, errno == EINTR { continue }
                    guard n > 0 else {
                        throw V3PackerError.ioFailed("write failed errno=\(errno)")
                    }
                    written += n
                }
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: bytes.count))
            }
        }

        func write(_ data: Data) throws {
            guard !isSealed, !isPublished else {
                throw V3PackerError.ioFailed("staged output is no longer writable: \(temporaryURL.path)")
            }
            try data.withUnsafeBytes { raw in
                guard let base = raw.baseAddress else {
                    if data.isEmpty { return }
                    throw V3PackerError.ioFailed("missing write buffer")
                }
                var written = 0
                while written < data.count {
                    let n = Darwin.write(fd, base.advanced(by: written), data.count - written)
                    if n < 0, errno == EINTR { continue }
                    guard n > 0 else {
                        throw V3PackerError.ioFailed("write failed errno=\(errno)")
                    }
                    written += n
                }
                hasher.update(bufferPointer: UnsafeRawBufferPointer(start: base, count: data.count))
            }
        }

        func seal() throws {
            guard !isPublished, !isSealed else { return }
            guard Darwin.fsync(fd) == 0 else {
                throw V3PackerError.ioFailed("fsync failed for \(temporaryURL.path): errno=\(errno)")
            }
            let closeResult = Darwin.close(fd)
            isSealed = true
            guard closeResult == 0 else {
                throw V3PackerError.ioFailed("close failed for \(temporaryURL.path): errno=\(errno)")
            }
            finalizedSHA256Hex = hasher.finalize().map { String(format: "%02x", $0) }.joined()
        }

        func publish() throws {
            guard isSealed else {
                throw V3PackerError.ioFailed("cannot publish unsealed output: \(finalURL.path)")
            }
            guard !isPublished else { return }
            guard Darwin.rename(temporaryURL.path, finalURL.path) == 0 else {
                throw V3PackerError.ioFailed("atomic replace failed for \(finalURL.path): errno=\(errno)")
            }
            isPublished = true
        }

        deinit {
            if !isSealed { _ = Darwin.close(fd) }
            if !isPublished { _ = Darwin.unlink(temporaryURL.path) }
        }
    }

    private static func syncDirectory(_ directory: URL) throws {
        let fd = Darwin.open(directory.path, O_RDONLY | O_DIRECTORY | O_CLOEXEC)
        guard fd >= 0 else {
            throw V3PackerError.ioFailed("open output directory \(directory.path): errno=\(errno)")
        }
        defer { Darwin.close(fd) }
        guard Darwin.fsync(fd) == 0 else {
            throw V3PackerError.ioFailed("fsync output directory \(directory.path): errno=\(errno)")
        }
    }

    private static func shouldIncludeDense(name: String, stage: Int, layerStart: Int, layerEnd: Int) -> Bool {
        if name.contains(".mlp.experts.") { return false }
        if name.hasPrefix("mtp.") { return false }
        if name.contains("embed_tokens") || name.contains("ngram_table") {
            return stage == 0
        }
        if name.contains("hyper_connection_mixer") || name.contains("lm_head") {
            return stage == 3
        }
        let parts = name.split(separator: ".")
        if let lIdx = parts.firstIndex(of: "layers"), lIdx + 1 < parts.count, let l = Int(parts[lIdx + 1]) {
            return l >= layerStart && l < layerEnd
        }
        return false
    }

    private static func packQ4RowToQ3(
        wSrc: UnsafeRawPointer,
        sSrc: UnsafeRawPointer,
        bSrc: UnsafeRawPointer,
        dst: UnsafeMutableRawPointer,
        groups: Int
    ) {
        var vals = [Float](repeating: 0, count: 64)
        for g in 0..<groups {
            let scaleBits = sSrc.load(fromByteOffset: g * 2, as: UInt16.self)
            let biasBits = bSrc.load(fromByteOffset: g * 2, as: UInt16.self)
            let q4Scale = Float(bitPattern: UInt32(scaleBits) << 16)
            let q4Bias = Float(bitPattern: UInt32(biasBits) << 16)
            let bytes = wSrc.advanced(by: g * 32).assumingMemoryBound(to: UInt8.self)
            var minV = Float.greatestFiniteMagnitude
            var maxV = -Float.greatestFiniteMagnitude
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
            let outTile = dst.advanced(by: g * 28)
            let outBytes = outTile.assumingMemoryBound(to: UInt8.self)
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
            outTile.storeBytes(of: q3ScaleBF16, toByteOffset: 24, as: UInt16.self)
            outTile.storeBytes(of: q3BiasBF16, toByteOffset: 26, as: UInt16.self)
        }
    }

}
