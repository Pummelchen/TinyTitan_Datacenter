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

    public init(
        formatVersion: Int = 1,
        stage: Int,
        layerStart: Int,
        layerEnd: Int,
        expertSlotStride: Int,
        experts: [PipelineStageExpertEntry],
        dense: [PipelineStageDenseEntry]
    ) {
        self.formatVersion = formatVersion
        self.stage = stage
        self.layerStart = layerStart
        self.layerEnd = layerEnd
        self.expertSlotStride = expertSlotStride
        self.experts = experts
        self.dense = dense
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
        denseOnly: Bool = false
    ) throws -> PipelineStageManifest {
        guard (0..<4).contains(stage) else {
            throw V3PackerError.invalidRankCount(stage)
        }
        let layerStart = stage * 12
        let layerEnd = layerStart + 12
        try FileManager.default.createDirectory(at: outputDirectory, withIntermediateDirectories: true)

        let reader = try SSDAIReader(rootDirectory: sourceDirectory)
        let expURL = outputDirectory.appendingPathComponent(expertsFileName)
        let denseURL = outputDirectory.appendingPathComponent(denseFileName)
        let manifestURL = outputDirectory.appendingPathComponent(manifestFileName)

        let expFd = Darwin.open(expURL.path, O_CREAT | O_WRONLY | O_TRUNC, 0o644)
        guard expFd >= 0 else { throw V3PackerError.ioFailed("open \(expURL.path)") }
        defer { Darwin.close(expFd) }

        let denseFd = Darwin.open(denseURL.path, O_CREAT | O_WRONLY | O_TRUNC, 0o644)
        guard denseFd >= 0 else { throw V3PackerError.ioFailed("open \(denseURL.path)") }
        defer { Darwin.close(denseFd) }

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

                q3Record.withUnsafeMutableBytes { dst in
                    memset(dst.baseAddress!, 0, wholeExpertQ3Stride)
                    gW.withUnsafeBytes { gwP in
                        gS.withUnsafeBytes { gsP in
                            gB.withUnsafeBytes { gbP in
                                for r in 0..<640 {
                                    packQ4RowToQ3(
                                        wSrc: gwP.baseAddress!.advanced(by: r * rowGroups * 32),
                                        sSrc: gsP.baseAddress!.advanced(by: r * rowGroups * 2),
                                        bSrc: gbP.baseAddress!.advanced(by: r * rowGroups * 2),
                                        dst: dst.baseAddress!.advanced(by: (2 * r) * rowQ3Bytes),
                                        groups: rowGroups
                                    )
                                }
                            }
                        }
                    }
                    uW.withUnsafeBytes { uwP in
                        uS.withUnsafeBytes { usP in
                            uB.withUnsafeBytes { ubP in
                                for r in 0..<640 {
                                    packQ4RowToQ3(
                                        wSrc: uwP.baseAddress!.advanced(by: r * rowGroups * 32),
                                        sSrc: usP.baseAddress!.advanced(by: r * rowGroups * 2),
                                        bSrc: ubP.baseAddress!.advanced(by: r * rowGroups * 2),
                                        dst: dst.baseAddress!.advanced(by: (2 * r + 1) * rowQ3Bytes),
                                        groups: rowGroups
                                    )
                                }
                            }
                        }
                    }
                    dW.withUnsafeBytes { dwP in
                        dS.withUnsafeBytes { dsP in
                            dB.withUnsafeBytes { dbP in
                                for r in 0..<2560 {
                                    packQ4RowToQ3(
                                        wSrc: dwP.baseAddress!.advanced(by: r * dnGroups * 32),
                                        sSrc: dsP.baseAddress!.advanced(by: r * dnGroups * 2),
                                        bSrc: dbP.baseAddress!.advanced(by: r * dnGroups * 2),
                                        dst: dst.baseAddress!.advanced(by: dnBase + r * dnRowQ3Bytes),
                                        groups: dnGroups
                                    )
                                }
                            }
                        }
                    }
                }

                try writeAll(fd: expFd, data: q3Record)
                expertEntries.append(PipelineStageExpertEntry(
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
            try writeAll(fd: denseFd, data: raw)
            denseEntries.append(PipelineStageDenseEntry(
                name: name, dtype: info.bits == 8 ? "Q8_INLINE" : info.dtype, shape: info.shape,
                byteOffset: denseOffset, byteLength: raw.count
            ))
            denseOffset += UInt64(raw.count)
        }

        let manifest = PipelineStageManifest(
            stage: stage, layerStart: layerStart, layerEnd: layerEnd,
            expertSlotStride: wholeExpertQ3Stride,
            experts: expertEntries, dense: denseEntries
        )
        let data = try JSONEncoder().encode(manifest)
        try data.write(to: manifestURL, options: .atomic)
        return manifest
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
                    let q = UInt32(max(0, min(7, Int(((vals[lane * 8 + j] - minV) * invScale).rounded()))))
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

    private static func writeAll(fd: Int32, data: [UInt8]) throws {
        try data.withUnsafeBytes { raw in
            var written = 0
            while written < data.count {
                let n = Darwin.write(fd, raw.baseAddress!.advanced(by: written), data.count - written)
                guard n > 0 else { throw V3PackerError.ioFailed("write failed errno=\(errno)") }
                written += n
            }
        }
    }

    private static func writeAll(fd: Int32, data: Data) throws {
        try data.withUnsafeBytes { raw in
            var written = 0
            while written < data.count {
                let n = Darwin.write(fd, raw.baseAddress!.advanced(by: written), data.count - written)
                guard n > 0 else { throw V3PackerError.ioFailed("write failed errno=\(errno)") }
                written += n
            }
        }
    }
}
