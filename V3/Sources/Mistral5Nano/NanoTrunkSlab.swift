import Core
import CryptoKit
import Darwin
import Foundation
import Metal
import MetalBackend
import Package
import Runtime

/// Byte range of a BF16/FP32 weight slice inside `NanoTrunkSlab.buffer`.
/// Every offset is 16-byte aligned so Metal GEMV/GEMM and vector kernels bind it directly.
public struct NanoSlabSlice: Equatable, Sendable {
    public let offset: Int
    public let byteCount: Int

    public init(offset: Int, byteCount: Int) {
        self.offset = offset
        self.byteCount = byteCount
    }
}

public struct NanoWideReadHandles: Equatable, Sendable {
    public let readLogit: NanoSlabSlice
    public let normWeight: NanoSlabSlice
}

public struct NanoWideConnectionHandles: Equatable, Sendable {
    public let read: NanoWideReadHandles
    public let writeLogit: NanoSlabSlice
    public let retentionLogit: NanoSlabSlice
}

public struct NanoGDPHandles: Equatable, Sendable {
    /// Fused `[wq | wk | wv | wo_gate | w_decay | w_beta]` (`7,752 x 3,072` BF16).
    public let fusedProjection: NanoSlabSlice
    public let wo: NanoSlabSlice
    public let qConv: NanoSlabSlice
    public let kConv: NanoSlabSlice
    public let vConv: NanoSlabSlice
    public let aLog: NanoSlabSlice
    public let dtBias: NanoSlabSlice
    public let oNorm: NanoSlabSlice
}

public struct NanoSparseHandles: Equatable, Sendable {
    /// Fused `[wq (1024) | wk (256) | wv (256) | indexer.wk (128) | indexer.weights_proj (4)]` (`1,668 x 3,072` BF16).
    public let fusedQKVIndexerKW: NanoSlabSlice
    public let wqOffset: Int
    public let wkOffset: Int
    public let wvOffset: Int
    public let indexerWKOffset: Int
    public let indexerWeightsProjOffset: Int
    public let wo: NanoSlabSlice
    public let qInputNormWeight: NanoSlabSlice
    public let qInputNormBias: NanoSlabSlice
    public let indexerWQB: NanoSlabSlice
    public let kNormWeight: NanoSlabSlice
    public let kNormBias: NanoSlabSlice
}

public struct NanoDenseFFNHandles: Equatable, Sendable {
    public let w1: NanoSlabSlice
    public let w2: NanoSlabSlice
    public let localIntermediateSize: Int
}

public struct NanoMoEFFNHandles: Equatable, Sendable {
    /// Fused `[down (768) | gate (512)]` when replicated (`shardedDownRows == 0`), or `[down_shard (192) | gate (512)]`
    /// when `routed_expert_down_proj` is 4-way row-sharded across TP4 ranks (`shardedDownRows == 192`).
    public let fusedDownGate: NanoSlabSlice
    public let downOffset: Int
    public let gateOffset: Int
    public let shardedDownRows: Int
    /// Pre-converted FP32 router bias (`512 x 4` bytes) inside `trunkSlab`.
    public let routerBiasesF32: NanoSlabSlice
    public let routerBiasesCPU: [Float]
    public let latentNorm: NanoSlabSlice
    public let up: NanoSlabSlice
    /// `768` (`3072 / 4`) when `routed_expert_up_proj` is 4-way row-sharded across TP4 ranks; `0` when replicated (`3072`).
    public let shardedUpRows: Int
    public let sharedW1: NanoSlabSlice
    public let sharedW2: NanoSlabSlice
    public let sharedIntermediateSize: Int
    public let expertBlockIndex: Int
    public let expertFileOffsetBase: UInt64
}

public enum NanoBlockAttentionHandles: Equatable, Sendable {
    case gdp(NanoGDPHandles)
    case sparse(NanoSparseHandles)
}

public enum NanoBlockFFNHandles: Equatable, Sendable {
    case dense(NanoDenseFFNHandles)
    case moe(NanoMoEFFNHandles)
}

public struct NanoBlockHandles: Equatable, Sendable {
    public let block: Int
    public let attentionWide: NanoWideConnectionHandles
    public let ffnWide: NanoWideConnectionHandles?
    public let shortcutWide: NanoWideReadHandles?
    public let attention: NanoBlockAttentionHandles
    public let ffn: NanoBlockFFNHandles?
}

public struct NanoTopLevelHandles: Equatable, Sendable {
    public let lmHead: NanoSlabSlice
    public let lmHeadLocalStart: Int
    public let lmHeadLocalRows: Int
    public let finalNorm: NanoSlabSlice
    public let finalReadLogit: NanoSlabSlice

    public var finalReadLogitAndNorm: NanoWideReadHandles {
        NanoWideReadHandles(readLogit: finalReadLogit, normWeight: finalNorm)
    }
}

/// Optional MTP v2 (`Phase 1B Milestone D0.1`) trunk handles inside `NanoTrunkSlab`:
/// - Row-shards `mtp_linear.weight` (`[3072, 6144]` -> `[768, 6144]` = `9.00 MiB/rank` instead of `36.0 MiB`!)
/// - Row-shards `mtp_layers.0.routed_expert_down_proj.weight` (`[768, 3072]` -> `[192, 3072]` = `1.125 MiB/rank`)
/// - Row-shards `mtp_layers.0.routed_expert_up_proj.weight` (`[3072, 768]` -> `[768, 768]` = `1.125 MiB/rank`)
/// reducing total resident MTP trunk weight footprint to **`~41.8 MiB/node`** inside `NanoTrunkSlab.buffer`!
public struct NanoMTPHandles: Equatable, Sendable {
    public let normE: NanoSlabSlice
    public let normH: NanoSlabSlice
    public let norm: NanoSlabSlice
    /// `[localLinearRows, 6144]` BF16 (`768` rows/rank when TP4-sharded, `3072` when unsharded).
    public let inputLinear: NanoSlabSlice
    public let localLinearRows: Int
    public let attentionNorm: NanoSlabSlice
    public let ffnNorm: NanoSlabSlice
    public let shortcutPreNorm: NanoSlabSlice
    public let attention: NanoSparseHandles
    public let moe: NanoMoEFFNHandles
}

/// Single contiguous `.storageModeShared` `MTLBuffer` holding all resident text-trunk weights
/// for Mistral 5 Nano (~2,331 MiB/node; +41.8 MiB when MTP v2 is enabled), loaded once via `F_NOCACHE` `pread`
/// so `trunk.bin` never pollutes the macOS UBC page cache and zero duplicate `MTLBuffer` copies exist.
/// Excludes `tok_embeddings.weight` (streamed via `NanoEmbeddingStreamer`) and `vision_*`.
public final class NanoTrunkSlab: @unchecked Sendable {
    public let buffer: MTLBuffer
    public let totalBytes: Int
    public let blocks: [NanoBlockHandles]
    public let topLevel: NanoTopLevelHandles
    public let mtp: NanoMTPHandles?
    public let q8TrunkScope: NanoQualityLossProfile.Q8TrunkScope
    public let inlineQ8Offsets: Set<Int>

    @inline(__always)
    public func isInlineQ8Offset(_ offset: Int) -> Bool {
        !inlineQ8Offsets.isEmpty && inlineQ8Offsets.contains(offset)
    }

    public init(
        reader: Mistral5NanoPackageReader,
        geometry: Mistral5NanoModelGeometry,
        device: MTLDevice,
        context: MetalContext? = nil,
        shardRoutedDownProj: Bool = false,
        shardRoutedUpProj: Bool = false,
        loadMTP: Bool = false,
        q8TrunkScope: NanoQualityLossProfile.Q8TrunkScope = .none
    ) throws {
        var planOffset = 0
        var q8Offsets = Set<Int>()
        func align16(_ value: Int) -> Int {
            (value + 15) & ~15
        }
        func reserve(_ bytes: Int) -> NanoSlabSlice {
            planOffset = align16(planOffset)
            let slice = NanoSlabSlice(offset: planOffset, byteCount: bytes)
            planOffset += bytes
            return slice
        }

        struct CopyOp {
            let fileURL: URL
            let fileOffset: UInt64
            let dstOffset: Int
            let length: Int
            let q8Rows: Int
            let q8Cols: Int
        }
        var copyOps: [CopyOp] = []
        copyOps.reserveCapacity(1_100)

        func scheduleTensor(_ name: String, q8MatrixShape: (rows: Int, cols: Int)? = nil) throws -> NanoSlabSlice {
            let loc = try reader.tensorLocation(named: name)
            if let shape = q8MatrixShape,
                shape.cols % 64 == 0,
                loc.length == shape.rows * shape.cols * 2
            {
                let q8Bytes = NanoInlineQ8Quantizer.encodedByteCount(rows: shape.rows, cols: shape.cols)
                let slice = reserve(q8Bytes)
                q8Offsets.insert(slice.offset)
                copyOps.append(
                    CopyOp(
                        fileURL: loc.url,
                        fileOffset: loc.offset,
                        dstOffset: slice.offset,
                        length: loc.length,
                        q8Rows: shape.rows,
                        q8Cols: shape.cols
                    ))
                return slice
            }
            let slice = reserve(loc.length)
            copyOps.append(
                CopyOp(
                    fileURL: loc.url,
                    fileOffset: loc.offset,
                    dstOffset: slice.offset,
                    length: loc.length,
                    q8Rows: 0,
                    q8Cols: 0
                ))
            return slice
        }

        func scheduleConcat(
            _ names: [String],
            quantizeQ8Cols: Int? = nil
        ) throws -> (total: NanoSlabSlice, parts: [NanoSlabSlice]) {
            var totalLen = 0
            var locs: [(url: URL, offset: UInt64, length: Int)] = []
            locs.reserveCapacity(names.count)
            for name in names {
                let loc = try reader.tensorLocation(named: name)
                locs.append((loc.url, loc.offset, loc.length))
                totalLen += loc.length
            }
            if let cols = quantizeQ8Cols,
                cols % 64 == 0,
                locs.allSatisfy({ $0.length % (cols * 2) == 0 })
            {
                planOffset = align16(planOffset)
                let base = planOffset
                var cursor = base
                var parts: [NanoSlabSlice] = []
                parts.reserveCapacity(names.count)
                for loc in locs {
                    let rows = loc.length / (cols * 2)
                    let q8Len = NanoInlineQ8Quantizer.encodedByteCount(rows: rows, cols: cols)
                    let part = NanoSlabSlice(offset: cursor, byteCount: q8Len)
                    parts.append(part)
                    q8Offsets.insert(cursor)
                    copyOps.append(
                        CopyOp(
                            fileURL: loc.url,
                            fileOffset: loc.offset,
                            dstOffset: cursor,
                            length: loc.length,
                            q8Rows: rows,
                            q8Cols: cols
                        ))
                    cursor += q8Len
                }
                planOffset = cursor
                q8Offsets.insert(base)
                return (NanoSlabSlice(offset: base, byteCount: cursor - base), parts)
            }
            planOffset = align16(planOffset)
            let base = planOffset
            var cursor = base
            var parts: [NanoSlabSlice] = []
            parts.reserveCapacity(names.count)
            for loc in locs {
                let part = NanoSlabSlice(offset: cursor, byteCount: loc.length)
                parts.append(part)
                copyOps.append(
                    CopyOp(
                        fileURL: loc.url,
                        fileOffset: loc.offset,
                        dstOffset: cursor,
                        length: loc.length,
                        q8Rows: 0,
                        q8Cols: 0
                    ))
                cursor += loc.length
            }
            planOffset = cursor
            return (NanoSlabSlice(offset: base, byteCount: totalLen), parts)
        }

        let q8FFN = (q8TrunkScope != .none)
        let q8Bulk = (q8TrunkScope == .fullBulkMatrices)
        let hiddenSize = Mistral5NanoModelGeometry.hiddenSize

        struct BiasFixup {
            let dstOffset: Int
            let values: [Float]
        }
        var biasFixups: [BiasFixup] = []

        var blockHandles: [NanoBlockHandles] = []
        blockHandles.reserveCapacity(geometry.blocks.count)

        for block in geometry.blocks {
            let mixerLayer = block.mixerLayer
            let attnPrefix = "layers.\(mixerLayer).attention"
            let attnConn = "layers.\(mixerLayer).attention_connection"
            let attentionWide = NanoWideConnectionHandles(
                read: NanoWideReadHandles(
                    readLogit: try scheduleTensor("\(attnConn).reader.read_logit"),
                    normWeight: try scheduleTensor("layers.\(mixerLayer).attention_norm.weight")
                ),
                writeLogit: try scheduleTensor("\(attnConn).writer.write_logit"),
                retentionLogit: try scheduleTensor("\(attnConn).writer.discount.retention_logit")
            )

            let attention: NanoBlockAttentionHandles
            switch block.mixer {
            case .gdp:
                let fused = try scheduleConcat(
                    [
                        "\(attnPrefix).wq.weight",
                        "\(attnPrefix).wk.weight",
                        "\(attnPrefix).wv.weight",
                        "\(attnPrefix).wo_gate.weight",
                        "\(attnPrefix).w_decay.weight",
                        "\(attnPrefix).w_beta.weight",
                    ],
                    quantizeQ8Cols: q8Bulk ? hiddenSize : nil
                )
                attention = .gdp(
                    NanoGDPHandles(
                        fusedProjection: fused.total,
                        wo: try scheduleTensor(
                            "\(attnPrefix).wo.weight",
                            q8MatrixShape: q8Bulk ? (rows: hiddenSize, cols: 384) : nil
                        ),
                        qConv: try scheduleTensor("\(attnPrefix).q_conv1d.weight"),
                        kConv: try scheduleTensor("\(attnPrefix).k_conv1d.weight"),
                        vConv: try scheduleTensor("\(attnPrefix).v_conv1d.weight"),
                        aLog: try scheduleTensor("\(attnPrefix).decay.A_log"),
                        dtBias: try scheduleTensor("\(attnPrefix).decay.dt_bias"),
                        oNorm: try scheduleTensor("\(attnPrefix).o_norm.weight")
                    ))
            case .sparseMQA:
                let idxPrefix = "\(attnPrefix).indexer"
                let fused = try scheduleConcat(
                    [
                        "\(attnPrefix).wq.weight",
                        "\(attnPrefix).wk.weight",
                        "\(attnPrefix).wv.weight",
                        "\(idxPrefix).wk.weight",
                        "\(idxPrefix).weights_proj.weight",
                    ],
                    quantizeQ8Cols: q8Bulk ? hiddenSize : nil
                )
                attention = .sparse(
                    NanoSparseHandles(
                        fusedQKVIndexerKW: fused.total,
                        wqOffset: fused.parts[0].offset,
                        wkOffset: fused.parts[1].offset,
                        wvOffset: fused.parts[2].offset,
                        indexerWKOffset: fused.parts[3].offset,
                        indexerWeightsProjOffset: fused.parts[4].offset,
                        wo: try scheduleTensor(
                            "\(attnPrefix).wo.weight",
                            q8MatrixShape: q8Bulk ? (rows: hiddenSize, cols: 1_024) : nil
                        ),
                        qInputNormWeight: try scheduleTensor("\(idxPrefix).q_input_norm.weight"),
                        qInputNormBias: try scheduleTensor("\(idxPrefix).q_input_norm.bias"),
                        indexerWQB: try scheduleTensor(
                            "\(idxPrefix).wq_b.weight",
                            q8MatrixShape: q8Bulk ? (rows: 512, cols: hiddenSize) : nil
                        ),
                        kNormWeight: try scheduleTensor("\(idxPrefix).k_norm.weight"),
                        kNormBias: try scheduleTensor("\(idxPrefix).k_norm.bias")
                    ))
            }

            var ffnWide: NanoWideConnectionHandles?
            var shortcutWide: NanoWideReadHandles?
            var ffnHandles: NanoBlockFFNHandles?
            if let ffnLayer = block.ffnLayer {
                let connPrefix = "layers.\(ffnLayer).ffn_connection"
                ffnWide = NanoWideConnectionHandles(
                    read: NanoWideReadHandles(
                        readLogit: try scheduleTensor("\(connPrefix).reader.read_logit"),
                        normWeight: try scheduleTensor("layers.\(ffnLayer).ffn_norm.weight")
                    ),
                    writeLogit: try scheduleTensor("\(connPrefix).writer.write_logit"),
                    retentionLogit: try scheduleTensor("\(connPrefix).writer.discount.retention_logit")
                )
                switch block.ffn {
                case .dense:
                    let localDenseMid = Mistral5NanoModelGeometry.denseFFNIntermediateSize
                        / Mistral5NanoModelGeometry.ranks
                    ffnHandles = .dense(
                        NanoDenseFFNHandles(
                            w1: try scheduleTensor(
                                "layers.\(ffnLayer).ffn.ffn.w1.weight",
                                q8MatrixShape: q8FFN ? (rows: localDenseMid, cols: hiddenSize) : nil
                            ),
                            w2: try scheduleTensor(
                                "layers.\(ffnLayer).ffn.ffn.w2.weight",
                                q8MatrixShape: q8FFN ? (rows: hiddenSize, cols: localDenseMid) : nil
                            ),
                            localIntermediateSize: localDenseMid
                        ))
                case .moe:
                    let hidden = Mistral5NanoModelGeometry.hiddenSize
                    let latent = Mistral5NanoModelGeometry.expertLatentSize
                    let ranks = Mistral5NanoModelGeometry.ranks
                    let fusedSlice: NanoSlabSlice
                    let downOff: Int
                    let gateOff: Int
                    let localDownRows: Int
                    if shardRoutedDownProj && latent % ranks == 0 {
                        let downLoc = try reader.tensorLocation(
                            named: "layers.\(ffnLayer).routed_expert_down_proj.weight")
                        let gateLoc = try reader.tensorLocation(
                            named: "layers.\(ffnLayer).gate.weight")
                        let shardRows = latent / ranks
                        let shardBytes = shardRows * hidden * 2
                        guard downLoc.length == latent * hidden * 2 else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "routed_expert_down_proj has \(downLoc.length) B, expected \(latent * hidden * 2)")
                        }
                        planOffset = align16(planOffset)
                        downOff = planOffset
                        copyOps.append(
                            CopyOp(
                                fileURL: downLoc.url,
                                fileOffset: downLoc.offset + UInt64(reader.rank * shardBytes),
                                dstOffset: downOff,
                                length: shardBytes,
                                q8Rows: 0,
                                q8Cols: 0
                            ))
                        gateOff = downOff + shardBytes
                        copyOps.append(
                            CopyOp(
                                fileURL: gateLoc.url,
                                fileOffset: gateLoc.offset,
                                dstOffset: gateOff,
                                length: gateLoc.length,
                                q8Rows: 0,
                                q8Cols: 0
                            ))
                        planOffset = gateOff + gateLoc.length
                        fusedSlice = NanoSlabSlice(offset: downOff, byteCount: shardBytes + gateLoc.length)
                        localDownRows = shardRows
                    } else {
                        let fusedDG = try scheduleConcat([
                            "layers.\(ffnLayer).routed_expert_down_proj.weight",
                            "layers.\(ffnLayer).gate.weight",
                        ])
                        fusedSlice = fusedDG.total
                        downOff = fusedDG.parts[0].offset
                        gateOff = fusedDG.parts[1].offset
                        localDownRows = 0
                    }
                    let biasBytes = try reader.readTensorBytes(named: "layers.\(ffnLayer).router_biases")
                    let biasFloats = try Self.decodeFloat32Array(
                        biasBytes, expectedCount: Mistral5NanoModelGeometry.routedExperts)
                    let biasSlice = reserve(biasFloats.count * MemoryLayout<Float>.stride)
                    biasFixups.append(BiasFixup(dstOffset: biasSlice.offset, values: biasFloats))

                    guard let expertBlock = geometry.routedExpertBlocksByBlock[block.block] else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "missing routed expert block metadata for block \(block.block)")
                    }
                    let upSlice: NanoSlabSlice
                    let localUpRows: Int
                    if shardRoutedUpProj && hidden % ranks == 0 {
                        let upLoc = try reader.tensorLocation(
                            named: "layers.\(ffnLayer).routed_expert_up_proj.weight")
                        let upShardRows = hidden / ranks
                        let upShardBytes = upShardRows * latent * 2
                        guard upLoc.length == hidden * latent * 2 else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "routed_expert_up_proj has \(upLoc.length) B, expected \(hidden * latent * 2)")
                        }
                        let upStoredBytes = q8Bulk
                            ? NanoInlineQ8Quantizer.encodedByteCount(rows: upShardRows, cols: latent)
                            : upShardBytes
                        upSlice = reserve(upStoredBytes)
                        if q8Bulk { q8Offsets.insert(upSlice.offset) }
                        copyOps.append(
                            CopyOp(
                                fileURL: upLoc.url,
                                fileOffset: upLoc.offset + UInt64(reader.rank * upShardBytes),
                                dstOffset: upSlice.offset,
                                length: upShardBytes,
                                q8Rows: q8Bulk ? upShardRows : 0,
                                q8Cols: q8Bulk ? latent : 0
                            ))
                        localUpRows = upShardRows
                    } else {
                        upSlice = try scheduleTensor(
                            "layers.\(ffnLayer).routed_expert_up_proj.weight",
                            q8MatrixShape: q8Bulk ? (rows: hidden, cols: latent) : nil
                        )
                        localUpRows = 0
                    }
                    let sharedMid = Mistral5NanoModelGeometry.expertHiddenSize / Mistral5NanoModelGeometry.ranks
                    ffnHandles = .moe(
                        NanoMoEFFNHandles(
                            fusedDownGate: fusedSlice,
                            downOffset: downOff,
                            gateOffset: gateOff,
                            shardedDownRows: localDownRows,
                            routerBiasesF32: biasSlice,
                            routerBiasesCPU: biasFloats,
                            latentNorm: try scheduleTensor("layers.\(ffnLayer).routed_expert_norm.weight"),
                            up: upSlice,
                            shardedUpRows: localUpRows,
                            sharedW1: try scheduleTensor(
                                "layers.\(ffnLayer).shared_experts.w1.weight",
                                q8MatrixShape: q8FFN ? (rows: sharedMid, cols: hidden) : nil
                            ),
                            sharedW2: try scheduleTensor(
                                "layers.\(ffnLayer).shared_experts.w2.weight",
                                q8MatrixShape: q8FFN ? (rows: hidden, cols: sharedMid) : nil
                            ),
                            sharedIntermediateSize: sharedMid,
                            expertBlockIndex: expertBlock.index,
                            expertFileOffsetBase: expertBlock.offset
                        ))
                    shortcutWide = NanoWideReadHandles(
                        readLogit: try scheduleTensor("layers.\(ffnLayer).shortcut_moe_reader.read_logit"),
                        normWeight: try scheduleTensor("layers.\(ffnLayer).shortcut_moe_pre_norm.weight")
                    )
                case .none:
                    break
                }
            }

            blockHandles.append(
                NanoBlockHandles(
                    block: block.block,
                    attentionWide: attentionWide,
                    ffnWide: ffnWide,
                    shortcutWide: shortcutWide,
                    attention: attention,
                    ffn: ffnHandles
                ))
        }

        let localRows = Mistral5NanoModelGeometry.vocabularySize / Mistral5NanoModelGeometry.ranks
        let localStart = reader.rank * localRows
        let topHandles = NanoTopLevelHandles(
            lmHead: try scheduleTensor(
                Mistral5NanoGlobalTensorNames.output,
                q8MatrixShape: q8FFN ? (rows: localRows, cols: hiddenSize) : nil
            ),
            lmHeadLocalStart: localStart,
            lmHeadLocalRows: localRows,
            finalNorm: try scheduleTensor(Mistral5NanoGlobalTensorNames.finalNorm),
            finalReadLogit: try scheduleTensor(Mistral5NanoGlobalTensorNames.finalReadLogit)
        )

        var mtpHandles: NanoMTPHandles?
        let hasMTPTensors = !(reader.cluster.skipped?.mtp ?? false)
            && !reader.node.mtpExpertBlocks.isEmpty
            && (try? reader.tensorLocation(named: "mtp_linear.weight")) != nil
        if loadMTP && hasMTPTensors {
            let hidden = Mistral5NanoModelGeometry.hiddenSize
            let latent = Mistral5NanoModelGeometry.expertLatentSize
            let ranks = Mistral5NanoModelGeometry.ranks
            let prefix = "mtp_layers.0"
            let attnPrefix = "\(prefix).attention"
            let idxPrefix = "\(attnPrefix).indexer"

            let normE = try scheduleTensor("mtp_norm_e.weight")
            let normH = try scheduleTensor("mtp_norm_h.weight")
            let normOut = try scheduleTensor("mtp_norm.weight")

            let linLoc = try reader.tensorLocation(named: "mtp_linear.weight")
            let linSlice: NanoSlabSlice
            let localLinRows: Int
            let fullLinBytes = hidden * (2 * hidden) * 2
            if shardRoutedDownProj && hidden % ranks == 0 && linLoc.length == fullLinBytes {
                let rowsPerRank = hidden / ranks // 768
                let shardBytes = rowsPerRank * (2 * hidden) * 2 // 9,437,184 B (9.00 MiB)
                let storedBytes = q8FFN
                    ? NanoInlineQ8Quantizer.encodedByteCount(rows: rowsPerRank, cols: 2 * hidden)
                    : shardBytes
                linSlice = reserve(storedBytes)
                if q8FFN { q8Offsets.insert(linSlice.offset) }
                copyOps.append(
                    CopyOp(
                        fileURL: linLoc.url,
                        fileOffset: linLoc.offset + UInt64(reader.rank * shardBytes),
                        dstOffset: linSlice.offset,
                        length: shardBytes,
                        q8Rows: q8FFN ? rowsPerRank : 0,
                        q8Cols: q8FFN ? (2 * hidden) : 0
                    ))
                localLinRows = rowsPerRank
            } else {
                linSlice = try scheduleTensor(
                    "mtp_linear.weight",
                    q8MatrixShape: q8FFN ? (rows: hidden, cols: 2 * hidden) : nil
                )
                localLinRows = hidden
            }

            let attnNorm = try scheduleTensor("\(prefix).attention_norm.weight")
            let ffnNorm = try scheduleTensor("\(prefix).ffn_norm.weight")
            let shortPreNorm = try scheduleTensor("\(prefix).shortcut_moe_pre_norm.weight")

            let fusedAttn = try scheduleConcat(
                [
                    "\(attnPrefix).wq.weight",
                    "\(attnPrefix).wk.weight",
                    "\(attnPrefix).wv.weight",
                    "\(idxPrefix).wk.weight",
                    "\(idxPrefix).weights_proj.weight",
                ],
                quantizeQ8Cols: q8Bulk ? hidden : nil
            )
            let mtpSparse = NanoSparseHandles(
                fusedQKVIndexerKW: fusedAttn.total,
                wqOffset: fusedAttn.parts[0].offset,
                wkOffset: fusedAttn.parts[1].offset,
                wvOffset: fusedAttn.parts[2].offset,
                indexerWKOffset: fusedAttn.parts[3].offset,
                indexerWeightsProjOffset: fusedAttn.parts[4].offset,
                wo: try scheduleTensor(
                    "\(attnPrefix).wo.weight",
                    q8MatrixShape: q8Bulk ? (rows: hidden, cols: 1_024) : nil
                ),
                qInputNormWeight: try scheduleTensor("\(idxPrefix).q_input_norm.weight"),
                qInputNormBias: try scheduleTensor("\(idxPrefix).q_input_norm.bias"),
                indexerWQB: try scheduleTensor(
                    "\(idxPrefix).wq_b.weight",
                    q8MatrixShape: q8Bulk ? (rows: 512, cols: hidden) : nil
                ),
                kNormWeight: try scheduleTensor("\(idxPrefix).k_norm.weight"),
                kNormBias: try scheduleTensor("\(idxPrefix).k_norm.bias")
            )

            let fusedSlice: NanoSlabSlice
            let downOff: Int
            let gateOff: Int
            let localDownRows: Int
            if shardRoutedDownProj && latent % ranks == 0 {
                let downLoc = try reader.tensorLocation(named: "\(prefix).routed_expert_down_proj.weight")
                let gateLoc = try reader.tensorLocation(named: "\(prefix).gate.weight")
                let shardRows = latent / ranks // 192
                let shardBytes = shardRows * hidden * 2
                planOffset = align16(planOffset)
                downOff = planOffset
                copyOps.append(
                    CopyOp(
                        fileURL: downLoc.url,
                        fileOffset: downLoc.offset + UInt64(reader.rank * shardBytes),
                        dstOffset: downOff,
                        length: shardBytes,
                        q8Rows: 0,
                        q8Cols: 0
                    ))
                gateOff = downOff + shardBytes
                copyOps.append(
                    CopyOp(
                        fileURL: gateLoc.url,
                        fileOffset: gateLoc.offset,
                        dstOffset: gateOff,
                        length: gateLoc.length,
                        q8Rows: 0,
                        q8Cols: 0
                    ))
                planOffset = gateOff + gateLoc.length
                fusedSlice = NanoSlabSlice(offset: downOff, byteCount: shardBytes + gateLoc.length)
                localDownRows = shardRows
            } else {
                let fusedDG = try scheduleConcat([
                    "\(prefix).routed_expert_down_proj.weight",
                    "\(prefix).gate.weight",
                ])
                fusedSlice = fusedDG.total
                downOff = fusedDG.parts[0].offset
                gateOff = fusedDG.parts[1].offset
                localDownRows = 0
            }

            let biasBytes = try reader.readTensorBytes(named: "\(prefix).router_biases")
            let biasFloats = try Self.decodeFloat32Array(
                biasBytes, expectedCount: Mistral5NanoModelGeometry.routedExperts)
            let biasSlice = reserve(biasFloats.count * MemoryLayout<Float>.stride)
            biasFixups.append(BiasFixup(dstOffset: biasSlice.offset, values: biasFloats))

            // Always keep the single `4.50 MiB` `mtp_layers.0.routed_expert_up_proj.weight` replicated so
            // `NanoMTPDraftEngine` never pays an extra `allGatherRaw` ring hop on draft steps!
            let upSlice = try scheduleTensor(
                "\(prefix).routed_expert_up_proj.weight",
                q8MatrixShape: q8Bulk ? (rows: hidden, cols: latent) : nil
            )
            let localUpRows = 0
            let mtpSharedMid = Mistral5NanoModelGeometry.expertHiddenSize / Mistral5NanoModelGeometry.ranks

            let mtpExpBlock = reader.node.mtpExpertBlocks[0]
            let mtpMoE = NanoMoEFFNHandles(
                fusedDownGate: fusedSlice,
                downOffset: downOff,
                gateOffset: gateOff,
                shardedDownRows: localDownRows,
                routerBiasesF32: biasSlice,
                routerBiasesCPU: biasFloats,
                latentNorm: try scheduleTensor("\(prefix).routed_expert_norm.weight"),
                up: upSlice,
                shardedUpRows: localUpRows,
                sharedW1: try scheduleTensor(
                    "\(prefix).shared_experts.w1.weight",
                    q8MatrixShape: q8FFN ? (rows: mtpSharedMid, cols: hidden) : nil
                ),
                sharedW2: try scheduleTensor(
                    "\(prefix).shared_experts.w2.weight",
                    q8MatrixShape: q8FFN ? (rows: hidden, cols: mtpSharedMid) : nil
                ),
                sharedIntermediateSize: mtpSharedMid,
                expertBlockIndex: 255,
                expertFileOffsetBase: mtpExpBlock.offset
            )

            mtpHandles = NanoMTPHandles(
                normE: normE,
                normH: normH,
                norm: normOut,
                inputLinear: linSlice,
                localLinearRows: localLinRows,
                attentionNorm: attnNorm,
                ffnNorm: ffnNorm,
                shortcutPreNorm: shortPreNorm,
                attention: mtpSparse,
                moe: mtpMoE
            )
        }

        let alignedTotal = (max(16, planOffset) + 16_383) & ~16_383
        let slab: MTLBuffer
        if let context {
            slab = try context.makeSharedBuffer(byteCount: alignedTotal, pinResident: false, allowHeap: false)
        } else {
            guard let raw = device.makeBuffer(length: alignedTotal, options: .storageModeShared) else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "cannot allocate Nano trunkSlab (\(alignedTotal) bytes)")
            }
            slab = raw
        }

        // Load every scheduled trunk slice via F_NOCACHE pread sorted by physical file offset.
        let basePtr = slab.contents()
        var keyBuilder = "trunk-v2|\(TTDDCacheKey.fingerprint())|q8=\(q8TrunkScope.rawValue)"
            + "|q8layout=\(NanoInlineQ8Quantizer.layoutVersion)"
            + "|shardD=\(shardRoutedDownProj)|shardU=\(shardRoutedUpProj)"
            + "|mtp=\(loadMTP)|bytes=\(alignedTotal)|ops=\(copyOps.count)"
        for op in copyOps.sorted(by: {
            if $0.fileURL.path != $1.fileURL.path { return $0.fileURL.path < $1.fileURL.path }
            if $0.dstOffset != $1.dstOffset { return $0.dstOffset < $1.dstOffset }
            return $0.fileOffset < $1.fileOffset
        }) {
            keyBuilder += "|\(op.fileURL.path):\(op.fileOffset):\(op.dstOffset):\(op.length):\(op.q8Rows)x\(op.q8Cols)"
        }
        // Repacked/overwritten weight files at the same path must invalidate the key even when
        // bias fixups are unchanged: include source file size + mtime identity.
        let sourcePaths = Set(copyOps.map { $0.fileURL.path }).sorted()
        for path in sourcePaths {
            let attrs = try? FileManager.default.attributesOfItem(atPath: path)
            let size = (attrs?[.size] as? NSNumber)?.int64Value ?? -1
            let mtime = (attrs?[.modificationDate] as? Date)?.timeIntervalSince1970 ?? -1
            keyBuilder += "|src:\(path):\(size):\(mtime)"
        }
        for fix in biasFixups {
            let valueHash = fix.values.withUnsafeBytes { raw -> String in
                guard let base = raw.baseAddress else { return "0" }
                return TTDDCacheKey.sha256Hex(Data(bytes: base, count: raw.count))
            }
            keyBuilder += "|bf:\(fix.dstOffset):\(valueHash)"
        }
        let trunkCacheKey = TTDDCacheKey.sha256Hex(keyBuilder)
        let trunkCache = TTDDCacheStore.shared
        var loadedTrunkFromCache = false
        if let cachedURL = trunkCache.fetchFile(.quantizedWeights, key: trunkCacheKey) {
            if Self.readFileIntoPointer(url: cachedURL, destination: basePtr, byteCount: alignedTotal) {
                trunkCache.recordHit(.quantizedWeights)
                loadedTrunkFromCache = true
            } else {
                trunkCache.discard(.quantizedWeights, key: trunkCacheKey)
                trunkCache.recordMiss(.quantizedWeights)
            }
        } else {
            trunkCache.recordMiss(.quantizedWeights)
        }
        if !loadedTrunkFromCache {
            var fdsByPath: [String: Int32] = [:]
            defer {
                for fd in fdsByPath.values {
                    Darwin.close(fd)
                }
            }
            let sortedOps = copyOps.sorted {
                if $0.fileURL.path != $1.fileURL.path { return $0.fileURL.path < $1.fileURL.path }
                return $0.fileOffset < $1.fileOffset
            }
            let maxQ8SourceBytes = sortedOps.reduce(0) { max($0, $1.q8Rows > 0 ? $1.length : 0) }
            let q8ReadScratch: UnsafeMutableRawPointer? = maxQ8SourceBytes > 0
                ? UnsafeMutableRawPointer.allocate(byteCount: maxQ8SourceBytes, alignment: 16_384)
                : nil
            defer {
                q8ReadScratch?.deallocate()
            }
            for op in sortedOps {
                let path = op.fileURL.path
                let fd: Int32
                if let existing = fdsByPath[path] {
                    fd = existing
                } else {
                    let opened = Darwin.open(path, O_RDONLY)
                    guard opened >= 0 else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "failed to open trunk file \(path): errno \(errno)")
                    }
                    _ = Darwin.fcntl(opened, F_NOCACHE, 1)
                    fdsByPath[path] = opened
                    fd = opened
                }
                if op.q8Rows > 0, let scratch = q8ReadScratch {
                    try Self.preadExact(
                        fd: fd,
                        destination: scratch,
                        byteCount: op.length,
                        fileOffset: op.fileOffset
                    )
                    NanoInlineQ8Quantizer.quantizeBF16Matrix(
                        bf16Source: UnsafeRawPointer(scratch),
                        rows: op.q8Rows,
                        cols: op.q8Cols,
                        into: basePtr.advanced(by: op.dstOffset)
                    )
                } else {
                    try Self.preadExact(
                        fd: fd,
                        destination: basePtr.advanced(by: op.dstOffset),
                        byteCount: op.length,
                        fileOffset: op.fileOffset
                    )
                }
            }

            for fix in biasFixups {
                fix.values.withUnsafeBytes { raw in
                    guard let src = raw.baseAddress, !raw.isEmpty else { return }
                    memcpy(basePtr.advanced(by: fix.dstOffset), src, raw.count)
                }
            }
            if trunkCache.enabled, trunkCache.operational {
                let tmpURL = trunkCache.temporaryBlobURL()
                let headerBytes = Self.trunkHeaderBytes
                if Self.writePointerToFile(
                    source: basePtr, byteCount: alignedTotal, url: tmpURL)
                {
                    let registered = trunkCache.registerFile(
                        .quantizedWeights, key: trunkCacheKey, fileURL: tmpURL,
                        bytes: Int64(headerBytes + alignedTotal), ttlSeconds: 30 * 24 * 3600)
                    if !registered {
                        try? FileManager.default.removeItem(at: tmpURL)
                    }
                } else {
                    try? FileManager.default.removeItem(at: tmpURL)
                }
            }
        }

        self.buffer = slab
        self.totalBytes = alignedTotal
        self.blocks = blockHandles
        self.topLevel = topHandles
        self.mtp = mtpHandles
        self.q8TrunkScope = q8TrunkScope
        self.inlineQ8Offsets = q8Offsets
    }

    private static func decodeFloat32Array(_ data: Data, expectedCount: Int) throws -> [Float] {
        guard data.count == expectedCount * 4 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router_biases has \(data.count) bytes, expected \(expectedCount * 4)")
        }
        return data.withUnsafeBytes { raw in
            (0..<expectedCount).map { idx in
                let bits = raw.loadUnaligned(fromByteOffset: idx * 4, as: UInt32.self)
                return Float(bitPattern: UInt32(littleEndian: bits))
            }
        }
    }

    private static let trunkHeaderBytes = 48
    private static let trunkMagic: [UInt8] = Array("TTDDTRK1".utf8)

    private static func readFileIntoPointer(
        url: URL, destination: UnsafeMutableRawPointer, byteCount: Int
    ) -> Bool {
        let fd = Darwin.open(url.path, O_RDONLY)
        guard fd >= 0 else { return false }
        defer { Darwin.close(fd) }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        var st = stat()
        guard Darwin.fstat(fd, &st) == 0,
            Int64(st.st_size) == Int64(trunkHeaderBytes + byteCount)
        else { return false }
        var header = [UInt8](repeating: 0, count: trunkHeaderBytes)
        var headerRead = 0
        while headerRead < trunkHeaderBytes {
            let n = header.withUnsafeMutableBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.pread(
                    fd, base.advanced(by: headerRead), trunkHeaderBytes - headerRead,
                    off_t(headerRead))
            }
            if n < 0 {
                if errno == EINTR { continue }
                return false
            }
            if n == 0 { return false }
            headerRead += n
        }
        guard Array(header.prefix(8)) == trunkMagic else { return false }
        var declaredLength: UInt64 = 0
        for i in 0..<8 {
            declaredLength |= UInt64(header[8 + i]) << UInt64(8 * i)
        }
        guard declaredLength == UInt64(byteCount) else { return false }
        let expectedDigest = Data(header[16..<48])
        guard Darwin.lseek(fd, off_t(trunkHeaderBytes), SEEK_SET) == off_t(trunkHeaderBytes)
        else { return false }
        var hasher = SHA256()
        var completed = 0
        let chunk = 8 * 1024 * 1024
        while completed < byteCount {
            let request = min(chunk, byteCount - completed)
            let n = Darwin.read(
                fd, destination.advanced(by: completed), request)
            if n < 0 {
                if errno == EINTR { continue }
                return false
            }
            if n == 0 { return false }
            hasher.update(
                data: Data(
                    bytesNoCopy: destination.advanced(by: completed),
                    count: n, deallocator: .none))
            completed += n
        }
        return Data(hasher.finalize()) == expectedDigest
    }

    private static func writePointerToFile(
        source: UnsafeRawPointer, byteCount: Int, url: URL
    ) -> Bool {
        let fd = Darwin.open(
            url.path, O_WRONLY | O_CREAT | O_EXCL, S_IRUSR | S_IWUSR)
        guard fd >= 0 else { return false }
        var ok = true
        defer {
            Darwin.close(fd)
            if !ok { _ = Darwin.unlink(url.path) }
        }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        var placeholder = [UInt8](repeating: 0, count: trunkHeaderBytes)
        var headerWritten = 0
        while headerWritten < trunkHeaderBytes {
            let n = placeholder.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.write(
                    fd, base.advanced(by: headerWritten), trunkHeaderBytes - headerWritten)
            }
            if n < 0 {
                if errno == EINTR { continue }
                ok = false
                return false
            }
            if n == 0 {
                ok = false
                return false
            }
            headerWritten += n
        }
        var hasher = SHA256()
        var written = 0
        let chunk = 8 * 1024 * 1024
        while written < byteCount {
            let request = min(chunk, byteCount - written)
            let n = Darwin.write(
                fd, source.advanced(by: written), request)
            if n < 0 {
                if errno == EINTR { continue }
                ok = false
                return false
            }
            if n == 0 {
                ok = false
                return false
            }
            hasher.update(
                data: Data(
                    bytesNoCopy: UnsafeMutableRawPointer(mutating: source.advanced(by: written)),
                    count: n, deallocator: .none))
            written += n
        }
        let digest = Data(hasher.finalize())
        placeholder.replaceSubrange(0..<8, with: trunkMagic)
        var lengthLE = UInt64(byteCount).littleEndian
        withUnsafeBytes(of: &lengthLE) { raw in
            for i in 0..<8 { placeholder[8 + i] = raw[i] }
        }
        for i in 0..<32 { placeholder[16 + i] = digest[i] }
        guard Darwin.lseek(fd, 0, SEEK_SET) == 0 else {
            ok = false
            return false
        }
        var rewritten = 0
        while rewritten < trunkHeaderBytes {
            let n = placeholder.withUnsafeBytes { raw -> Int in
                guard let base = raw.baseAddress else { return -1 }
                return Darwin.write(
                    fd, base.advanced(by: rewritten), trunkHeaderBytes - rewritten)
            }
            if n < 0 {
                if errno == EINTR { continue }
                ok = false
                return false
            }
            if n == 0 {
                ok = false
                return false
            }
            rewritten += n
        }
        ok = Darwin.fsync(fd) == 0
        return ok
    }

    fileprivate static func preadExact(
        fd: Int32,
        destination: UnsafeMutableRawPointer,
        byteCount: Int,
        fileOffset: UInt64
    ) throws {
        var completed = 0
        while completed < byteCount {
            let n = Darwin.pread(
                fd,
                destination.advanced(by: completed),
                byteCount - completed,
                off_t(fileOffset) + off_t(completed)
            )
            if n < 0 {
                if errno == EINTR { continue }
                throw Mistral5NanoMetalError.invalidBuffer(
                    "F_NOCACHE trunk pread failed at offset \(fileOffset): errno \(errno)")
            }
            if n == 0 { break }
            completed += n
        }
        guard completed == byteCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "short trunk pread at offset \(fileOffset): expected \(byteCount), got \(completed)")
        }
    }
}

/// Qwen-style `F_NOCACHE` `pread` vocab-parallel embedding streamer with a synchronized
/// direct-mapped 1,024-row BF16 RAM cache (`~6 MiB`), saving `378 MiB/node` vs keeping
/// `tok_embeddings.weight` resident.
public final class NanoEmbeddingStreamer: @unchecked Sendable {
    private static let cacheSlots = 1_024
    private let lock = NSLock()
    private var fd: Int32
    private let baseOffset: UInt64
    private let localStart: Int
    private let localRows: Int
    private let totalVocabularyRows: Int
    private let hiddenSize: Int
    private let rowBytes: Int
    private var cacheKeys: [Int]
    private var cacheBF16: [UInt16]

    public init(reader: Mistral5NanoPackageReader) throws {
        let loc = try reader.tensorLocation(named: Mistral5NanoGlobalTensorNames.embedding)
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let totalVocab = Mistral5NanoModelGeometry.vocabularySize
        let localRows = totalVocab / Mistral5NanoModelGeometry.ranks
        guard loc.length == localRows * hidden * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "tok_embeddings shard has \(loc.length) bytes, expected \(localRows * hidden * 2)")
        }
        let fd = Darwin.open(loc.url.path, O_RDONLY)
        guard fd >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "failed to open \(loc.url.path) for embedding streamer: errno \(errno)")
        }
        _ = Darwin.fcntl(fd, F_NOCACHE, 1)
        self.fd = fd
        self.baseOffset = loc.offset
        self.localStart = reader.rank * localRows
        self.localRows = localRows
        self.totalVocabularyRows = totalVocab
        self.hiddenSize = hidden
        self.rowBytes = hidden * 2
        self.cacheKeys = [Int](repeating: -1, count: Self.cacheSlots)
        self.cacheBF16 = [UInt16](repeating: 0, count: Self.cacheSlots * hidden)
    }

    deinit {
        close()
    }

    /// Synchronously closes the underlying `tok_embeddings` file descriptor after any in-flight
    /// `writeLocalEmbedding` completes (`NB-79`).
    public func close() {
        lock.lock()
        let activeFD = fd
        fd = -1
        lock.unlock()
        if activeFD >= 0 {
            Darwin.close(activeFD)
        }
    }

    /// Writes `hiddenSize` FP32 local embedding values for `token` into `destination`
    /// (zeros when `token` belongs to another rank's vocabulary shard; throws if `token` is out
    /// of `[0, totalVocabularyRows)`).
    public func writeLocalEmbedding(
        token: Int,
        into destination: UnsafeMutablePointer<Float>
    ) throws {
        guard token >= 0, token < totalVocabularyRows else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "token id \(token) out of vocabulary range 0..<\(totalVocabularyRows)")
        }
        guard token >= localStart, token < localStart + localRows else {
            memset(destination, 0, hiddenSize * MemoryLayout<Float>.stride)
            return
        }
        let localRow = token - localStart
        let slot = localRow & (Self.cacheSlots - 1)
        let slotBase = slot * hiddenSize
        lock.lock()
        defer { lock.unlock() }
        guard fd >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("NanoEmbeddingStreamer is closed")
        }
        if cacheKeys[slot] != localRow {
            let activeFD = fd
            let fileOffset = baseOffset + UInt64(localRow) * UInt64(rowBytes)
            try cacheBF16.withUnsafeMutableBytes { raw in
                guard let base = raw.baseAddress else { return }
                try NanoTrunkSlab.preadExact(
                    fd: activeFD,
                    destination: base.advanced(by: slotBase * 2),
                    byteCount: rowBytes,
                    fileOffset: fileOffset
                )
            }
            cacheKeys[slot] = localRow
        }
        for col in 0..<hiddenSize {
            destination[col] = BF16.toFloat(cacheBF16[slotBase + col])
        }
    }
}
