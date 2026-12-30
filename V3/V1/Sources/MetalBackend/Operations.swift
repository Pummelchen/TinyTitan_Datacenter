import Foundation
import Metal

/// Descriptor matching `FusedSliceDesc` in `MetalShaders` (32 bytes, 8-byte aligned).
public struct FusedSliceDescriptor: Sendable {
    public var gateUpByteOffset: UInt64
    public var downByteOffset: UInt64
    public var channelCount: UInt32
    public var hiddenOffset: UInt32
    public var routingWeight: Float
    public var pad: UInt32 = 0

    public init(
        gateUpByteOffset: UInt64,
        downByteOffset: UInt64,
        channelCount: UInt32,
        hiddenOffset: UInt32,
        routingWeight: Float,
        pad: UInt32 = 0
    ) {
        self.gateUpByteOffset = gateUpByteOffset
        self.downByteOffset = downByteOffset
        self.channelCount = channelCount
        self.hiddenOffset = hiddenOffset
        self.routingWeight = routingWeight
        self.pad = pad
    }
}

/// BF16 conversion helpers for packing Plan V3 inline group-64 tiles.
public enum BF16 {
    @inline(__always)
    public static func fromFloat(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let rounding = ((bits >> 16) & 1) &+ 0x7FFF
        return UInt16(truncatingIfNeeded: (bits &+ rounding) >> 16)
    }

    @inline(__always)
    public static func toFloat(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }
}

/// High-level encoders for Plan V3 Metal kernels (M2-1, M2-2, M2-3).
public enum MetalOps {
    public static func encodeInlineQ8GEMV(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        tiles: MTLBuffer,
        tilesOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int,
        roundFP16Rows: Int = 0
    ) throws {
        precondition(K % 64 == 0, "K must be a multiple of 64")
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var mU = UInt32(M)
        var kU = UInt32(K)
        var rU = UInt32(max(0, roundFP16Rows))
        let useK320 = MetalContext.useQ8K320SRAM && K == 320 && M >= 1024
        let useReg4 = !useK320 && MetalContext.useQ8Reg4Row && M >= 1024
        let use4Row = !useK320 && !useReg4 && MetalContext.useQ8SRAM4Row && M >= 512 && K <= 2560
        let pso =
            useK320
            ? context.gemvQ8InlineK320SRAMPSO
            : (useReg4 ? context.gemvQ8InlineReg4PSO : (use4Row ? context.gemvQ8Inline4RowPSO : context.gemvQ8InlinePSO))
        enc.setComputePipelineState(pso)
        enc.setBuffer(tiles, offset: tilesOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&rU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (useK320 || useReg4 || use4Row) ? (M + 15) / 16 : (M + 7) / 8, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeFusedSlicedMoE(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        slab: MTLBuffer,
        descriptors: MTLBuffer,
        numSlots: Int,
        maxChannelCount: Int,
        x: MTLBuffer,
        hidden: MTLBuffer,
        outVec: MTLBuffer,
        hiddenDim K: Int = 2560,
        expertBits: Int = 4,
        planarQ4: Bool = false
    ) throws {
        precondition(K % 64 == 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var slotsU = UInt32(numSlots)
        var kU = UInt32(K)

        // Pass 1: Fused gate+up+SwiGLU across all active slots in one 2D grid
        let use4RowSXH = expertBits == 4 && K <= 2560 && (planarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = expertBits == 4 && !use4RowSXH && (planarQ4 || MetalContext.useMoE2Row)
        let gateUpPSO: MTLComputePipelineState =
            switch expertBits {
            case 2: context.moeFusedGateUpSwiGLUQ2PSO
            case 3: context.moeFusedGateUpSwiGLUQ3PSO
            default:
                planarQ4
                    ? (use4RowSXH ? context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO : context.moeFusedGateUpSwiGLU2RowPlanarPSO)
                    : (use4RowSXH
                        ? context.moeFusedGateUpSwiGLU4RowSXHPSO
                        : (use2Row ? context.moeFusedGateUpSwiGLU2RowPSO : context.moeFusedGateUpSwiGLUPSO))
            }
        enc.setComputePipelineState(gateUpPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        let guWidth = use4RowSXH ? (maxChannelCount + 15) / 16 : (use2Row ? (maxChannelCount + 7) / 8 : (maxChannelCount + 3) / 4)
        enc.dispatchThreadgroups(
            MTLSize(width: guWidth, height: numSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // Pass 2: Fused down_proj + canonical top-k weighted accumulation
        let useDownSRAM = expertBits == 4 && numSlots <= 10 && (planarQ4 ? MetalContext.usePlanarMoESRAM : MetalContext.useMoEDownSRAM)
        let downPSO: MTLComputePipelineState =
            switch expertBits {
            case 2: context.moeFusedDownAccumQ2PSO
            case 3: context.moeFusedDownAccumQ3PSO
            default:
                planarQ4
                    ? (useDownSRAM ? context.moeFusedDownAccumPlanarSRAMPSO : context.moeFusedDownAccumPlanarPSO)
                    : (useDownSRAM ? context.moeFusedDownAccumSRAMPSO : context.moeFusedDownAccumPSO)
            }
        enc.setComputePipelineState(downPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: 0, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(outVec, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        let downRowsPerTG = expertBits == 4 ? 16 : 4
        enc.dispatchThreadgroups(
            MTLSize(width: (K + downRowsPerTG - 1) / downRowsPerTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNPerHeadNorm(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        y: MTLBuffer,
        yOffset: Int = 0,
        z: MTLBuffer,
        zOffset: Int = 0,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        vHeads: Int = 12,
        headDim: Int = 128,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hvU = UInt32(vHeads)
        var dvU = UInt32(headDim)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setBytes(&roundFlag, length: 4, index: 7)
        enc.setComputePipelineState(context.gdnGatedNormPSO)
        enc.setBuffer(y, offset: yOffset, index: 0)
        enc.setBuffer(z, offset: zOffset, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        enc.setBytes(&hvU, length: 4, index: 4)
        enc.setBytes(&dvU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: vHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeHCGroupedRMSNorm(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        wide: MTLBuffer,
        wideOffset: Int = 0,
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        hiddenDim D: Int = 2560,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        var epsF = eps
        enc.setComputePipelineState(context.hcGroupedRMSNormPSO)
        enc.setBuffer(wide, offset: wideOffset, index: 0)
        enc.setBuffer(gammaBF16, offset: 0, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&epsF, length: 4, index: 4)
        enc.setBytes(&roundFlag, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeHCWriteInject(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        wide: MTLBuffer,
        blockOut: MTLBuffer,
        inject: MTLBuffer,
        hiddenDim D: Int = 2560
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        enc.setComputePipelineState(context.hcWriteInjectPSO)
        enc.setBuffer(wide, offset: 0, index: 0)
        enc.setBuffer(blockOut, offset: 0, index: 1)
        enc.setBuffer(inject, offset: 0, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: 4 * D, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNConvDecode(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer,
        xOffset: Int = 0,
        state: MTLBuffer,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        channels: Int,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var cU = UInt32(channels)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setBytes(&roundFlag, length: 4, index: 5)
        enc.setComputePipelineState(context.gdnConvDecodePSO)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(state, offset: 0, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        enc.setBytes(&cU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: channels, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, max(1, channels)), height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNDeltaDecode(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        q: MTLBuffer,
        qOffset: Int = 0,
        k: MTLBuffer,
        kOffset: Int = 0,
        v: MTLBuffer,
        vOffset: Int = 0,
        decay: MTLBuffer,
        decayOffset: Int = 0,
        beta: MTLBuffer,
        betaOffset: Int = 0,
        state: MTLBuffer,
        y: MTLBuffer,
        yOffset: Int = 0,
        localHeads H: Int,
        keyDim Dk: Int = 128,
        valueDim Dv: Int = 128,
        qkRepeat: Int = 1
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hU = UInt32(H)
        var dkU = UInt32(Dk)
        var dvU = UInt32(Dv)
        var repU = UInt32(qkRepeat)
        if MetalContext.useGDNVec4 && Dk == 128 && Dv == 128 && (qOffset & 15) == 0 && (kOffset & 15) == 0 && (vOffset & 15) == 0
            && (yOffset & 15) == 0
        {
            enc.setComputePipelineState(context.gdnDeltaDecodeVec4PSO)
            enc.setBuffer(q, offset: qOffset, index: 0)
            enc.setBuffer(k, offset: kOffset, index: 1)
            enc.setBuffer(v, offset: vOffset, index: 2)
            enc.setBuffer(decay, offset: decayOffset, index: 3)
            enc.setBuffer(beta, offset: betaOffset, index: 4)
            enc.setBuffer(state, offset: 0, index: 5)
            enc.setBuffer(y, offset: yOffset, index: 6)
            enc.setBytes(&hU, length: 4, index: 7)
            enc.setBytes(&repU, length: 4, index: 8)
            enc.dispatchThreadgroups(
                MTLSize(width: (H + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            enc.endEncoding()
            return
        }
        enc.setComputePipelineState(
            MetalContext.useGDNNoSRAM ? context.gdnDeltaDecodeNoSRAMPSO : context.gdnDeltaDecodePSO
        )
        enc.setBuffer(q, offset: qOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(decay, offset: decayOffset, index: 3)
        enc.setBuffer(beta, offset: betaOffset, index: 4)
        enc.setBuffer(state, offset: 0, index: 5)
        enc.setBuffer(y, offset: yOffset, index: 6)
        enc.setBytes(&hU, length: 4, index: 7)
        enc.setBytes(&dkU, length: 4, index: 8)
        enc.setBytes(&dvU, length: 4, index: 9)
        enc.setBytes(&repU, length: 4, index: 10)
        enc.dispatchThreads(
            MTLSize(width: Dv, height: H, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(32, max(1, Dv)), height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNPrepQKDecayBeta(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer,
        convOutOffset: Int = 0,
        a: MTLBuffer,
        aOffset: Int = 0,
        b: MTLBuffer,
        bOffset: Int = 0,
        aLogBF16: MTLBuffer,
        dtBiasBF16: MTLBuffer,
        decay: MTLBuffer,
        decayOffset: Int = 0,
        beta: MTLBuffer,
        betaOffset: Int = 0,
        keyHeads: Int,
        valueHeads: Int,
        keyDim: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var kU = UInt32(keyHeads)
        var vU = UInt32(valueHeads)
        var dkU = UInt32(keyDim)
        let threads = max(2 * keyHeads, valueHeads)
        enc.setComputePipelineState(context.gdnPrepQKDecayBetaPSO)
        enc.setBuffer(convOut, offset: convOutOffset, index: 0)
        enc.setBuffer(a, offset: aOffset, index: 1)
        enc.setBuffer(b, offset: bOffset, index: 2)
        enc.setBuffer(aLogBF16, offset: 0, index: 3)
        enc.setBuffer(dtBiasBF16, offset: 0, index: 4)
        enc.setBuffer(decay, offset: decayOffset, index: 5)
        enc.setBuffer(beta, offset: betaOffset, index: 6)
        enc.setBytes(&kU, length: 4, index: 7)
        enc.setBytes(&vU, length: 4, index: 8)
        enc.setBytes(&dkU, length: 4, index: 9)
        enc.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, threads), 32), height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSANormRoPEAndKV8Write(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        queryGate: MTLBuffer,
        queryGateOffset: Int = 0,
        k: MTLBuffer,
        kOffset: Int = 0,
        v: MTLBuffer,
        vOffset: Int = 0,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        kCache: MTLBuffer,
        kScales: MTLBuffer,
        kBiases: MTLBuffer,
        vCache: MTLBuffer,
        vScales: MTLBuffer,
        vBiases: MTLBuffer,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        rotaryDim: Int,
        position pos: Int,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) throws {
        precondition(headDim > 0 && headDim <= 256 && rotaryDim >= 0 && rotaryDim <= headDim && rotaryDim % 2 == 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hqU = UInt32(Hq)
        var hkvU = UInt32(Hkv)
        var hdU = UInt32(headDim)
        var rdU = UInt32(rotaryDim)
        var posU = UInt32(pos)
        var thetaF = ropeTheta
        var epsF = eps
        enc.setComputePipelineState(context.qsaNormRoPEAndKV8WritePSO)
        enc.setBuffer(queryGate, offset: queryGateOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBuffer(kCache, offset: 0, index: 5)
        enc.setBuffer(kScales, offset: 0, index: 6)
        enc.setBuffer(kBiases, offset: 0, index: 7)
        enc.setBuffer(vCache, offset: 0, index: 8)
        enc.setBuffer(vScales, offset: 0, index: 9)
        enc.setBuffer(vBiases, offset: 0, index: 10)
        enc.setBytes(&hqU, length: 4, index: 11)
        enc.setBytes(&hkvU, length: 4, index: 12)
        enc.setBytes(&hdU, length: 4, index: 13)
        enc.setBytes(&rdU, length: 4, index: 14)
        enc.setBytes(&posU, length: 4, index: 15)
        enc.setBytes(&thetaF, length: 4, index: 16)
        enc.setBytes(&epsF, length: 4, index: 17)
        enc.dispatchThreadgroups(
            MTLSize(width: Hq + Hkv, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSAIndexerPoolScore(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        qIdx: MTLBuffer,
        rawKeys: MTLBuffer,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        scores: MTLBuffer,
        seqLen: Int,
        position: Int,
        numHeads H: Int = 4,
        headDim: Int = 128,
        blockRatio: Int = 4,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) throws {
        precondition(seqLen > 0 && H > 0 && headDim > 0 && headDim <= 128 && H * headDim <= 512 && headDim % 2 == 0 && blockRatio > 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var seqU = UInt32(seqLen)
        var posU = UInt32(position)
        var headsU = UInt32(H)
        var dimU = UInt32(headDim)
        var ratioU = UInt32(blockRatio)
        var thetaF = ropeTheta
        var epsF = eps
        enc.setComputePipelineState(context.qsaIndexerPoolScorePSO)
        enc.setBuffer(qIdx, offset: 0, index: 0)
        enc.setBuffer(rawKeys, offset: 0, index: 1)
        enc.setBuffer(qNormBF16, offset: 0, index: 2)
        enc.setBuffer(kNormBF16, offset: 0, index: 3)
        enc.setBuffer(scores, offset: 0, index: 4)
        enc.setBytes(&seqU, length: 4, index: 5)
        enc.setBytes(&posU, length: 4, index: 6)
        enc.setBytes(&headsU, length: 4, index: 7)
        enc.setBytes(&dimU, length: 4, index: 8)
        enc.setBytes(&ratioU, length: 4, index: 9)
        enc.setBytes(&thetaF, length: 4, index: 10)
        enc.setBytes(&epsF, length: 4, index: 11)
        let blocks = (seqLen + blockRatio - 1) / blockRatio
        enc.dispatchThreadgroups(
            MTLSize(width: blocks, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSAIndexerPooledScore(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        qIdx: MTLBuffer,
        qIdxOffset: Int = 0,
        pooledKeys: MTLBuffer,
        rawCurrentKeys: MTLBuffer,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        scores: MTLBuffer,
        scoresOffset: Int = 0,
        finalizedBlocks: Int,
        rawCount: Int,
        position: Int,
        numHeads H: Int = 4,
        headDim: Int = 128,
        blockRatio: Int = 4,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) throws {
        precondition(finalizedBlocks >= 0 && rawCount >= 0 && rawCount < blockRatio)
        precondition(finalizedBlocks + rawCount > 0 && H > 0 && headDim > 0 && headDim <= 128)
        precondition(H * headDim <= 512 && headDim % 2 == 0 && blockRatio > 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var finalizedU = UInt32(finalizedBlocks), rawU = UInt32(rawCount), posU = UInt32(position)
        var headsU = UInt32(H), dimU = UInt32(headDim), ratioU = UInt32(blockRatio)
        var thetaF = ropeTheta, epsF = eps
        enc.setComputePipelineState(context.qsaIndexerPooledScorePSO)
        enc.setBuffer(qIdx, offset: qIdxOffset, index: 0)
        enc.setBuffer(pooledKeys, offset: 0, index: 1)
        enc.setBuffer(rawCurrentKeys, offset: 0, index: 2)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBuffer(scores, offset: scoresOffset, index: 5)
        enc.setBytes(&finalizedU, length: 4, index: 6)
        enc.setBytes(&rawU, length: 4, index: 7)
        enc.setBytes(&posU, length: 4, index: 8)
        enc.setBytes(&headsU, length: 4, index: 9)
        enc.setBytes(&dimU, length: 4, index: 10)
        enc.setBytes(&ratioU, length: 4, index: 11)
        enc.setBytes(&thetaF, length: 4, index: 12)
        enc.setBytes(&epsF, length: 4, index: 13)
        let totalBlocks = finalizedBlocks + (rawCount > 0 ? 1 : 0)
        enc.dispatchThreadgroups(
            MTLSize(width: (totalBlocks + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSAIndexerSelect(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        scores: MTLBuffer,
        scoresOffset: Int = 0,
        keep: MTLBuffer,
        keepOffset: Int = 0,
        visibleKeys: Int,
        budget: Int = 2048,
        blockRatio: Int = 4
    ) throws {
        precondition(visibleKeys > 0 && budget > 0 && blockRatio > 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var visibleU = UInt32(visibleKeys)
        var ratioU = UInt32(blockRatio)
        var widthU = UInt32(budget + blockRatio - 1)
        enc.setComputePipelineState(context.qsaIndexerSelectPSO)
        enc.setBuffer(scores, offset: scoresOffset, index: 0)
        enc.setBuffer(keep, offset: keepOffset, index: 1)
        enc.setBytes(&visibleU, length: 4, index: 2)
        enc.setBytes(&ratioU, length: 4, index: 3)
        enc.setBytes(&widthU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSASparseAttentionDecode(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        queryGate: MTLBuffer,
        queryGateOffset: Int = 0,
        kCache: MTLBuffer,
        kScales: MTLBuffer,
        kBiases: MTLBuffer,
        vCache: MTLBuffer,
        vScales: MTLBuffer,
        vBiases: MTLBuffer,
        keep: MTLBuffer,
        keepOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        visibleKeys: Int,
        keepAll: Bool = false
    ) throws {
        precondition(headDim > 0 && headDim <= 256 && visibleKeys > 0)
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        dispatchQSASparseAttentionDecode(
            context: context,
            encoder: enc,
            queryGate: queryGate,
            queryGateOffset: queryGateOffset,
            kCache: kCache,
            kScales: kScales,
            kBiases: kBiases,
            vCache: vCache,
            vScales: vScales,
            vBiases: vBiases,
            keep: keep,
            keepOffset: keepOffset,
            out: out,
            outOffset: outOffset,
            numQHeads: Hq,
            numKVHeads: Hkv,
            headDim: headDim,
            visibleKeys: visibleKeys,
            keepAll: keepAll
        )
        enc.endEncoding()
    }

    public static func encodeHCSiLUScaleFP16(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        data: MTLBuffer,
        count: Int,
        streams: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var countU = UInt32(count)
        var invS = Float(1.0 / Double(streams))
        enc.setComputePipelineState(context.hcSiLUScaleFP16PSO)
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBytes(&countU, length: 4, index: 1)
        enc.setBytes(&invS, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, count), 64), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeHCReadMixFP16(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        normalized: MTLBuffer,
        normalizedOffset: Int = 0,
        mixed: MTLBuffer,
        mixedOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        hiddenDim D: Int,
        streams: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var sU = UInt32(streams)
        enc.setComputePipelineState(context.hcReadMixFP16PSO)
        enc.setBuffer(normalized, offset: normalizedOffset, index: 0)
        enc.setBuffer(mixed, offset: mixedOffset, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, D), 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeHCWriteInjectLogits(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        wide: MTLBuffer,
        wideOffset: Int = 0,
        blockOut: MTLBuffer,
        blockOutOffset: Int = 0,
        logits: MTLBuffer,
        logitsOffset: Int = 0,
        hiddenDim D: Int,
        streams: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var sU = UInt32(streams)
        let total = D * streams
        enc.setComputePipelineState(context.hcWriteInjectLogitsPSO)
        enc.setBuffer(wide, offset: wideOffset, index: 0)
        enc.setBuffer(blockOut, offset: blockOutOffset, index: 1)
        enc.setBuffer(logits, offset: logitsOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, total), 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeSharedSwiGLUFP16(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        gate: MTLBuffer,
        up: MTLBuffer,
        out: MTLBuffer,
        count: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedSwiGLUFP16PSO)
        enc.setBuffer(gate, offset: 0, index: 0)
        enc.setBuffer(up, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&nU, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeSharedScalarScale(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        data: MTLBuffer,
        dataOffset: Int = 0,
        logit: MTLBuffer,
        logitOffset: Int = 0,
        count: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedScalarScalePSO)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(logit, offset: logitOffset, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeRoundFP16Inplace(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        buffer: MTLBuffer,
        count: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.roundFP16InplacePSO)
        enc.setBuffer(buffer, offset: 0, index: 0)
        enc.setBytes(&nU, length: 4, index: 1)
        let tg = min(256, max(1, count))
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeAddRoundFP16(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        a: MTLBuffer,
        b: MTLBuffer,
        out: MTLBuffer,
        count: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.addRoundFP16PSO)
        enc.setBuffer(a, offset: 0, index: 0)
        enc.setBuffer(b, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&nU, length: 4, index: 3)
        let tg = min(256, max(1, count))
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeInlineQ4GEMV(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        tiles: MTLBuffer,
        tilesOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int
    ) throws {
        precondition(K % 64 == 0, "K must be a multiple of 64")
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var mU = UInt32(M)
        var kU = UInt32(K)
        enc.setComputePipelineState(context.gemvQ4InlinePSO)
        enc.setBuffer(tiles, offset: tilesOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: (M + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeBF16GEMV(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int,
        roundFP16Rows: Int = 0
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        dispatchBF16GEMV(
            context: context, encoder: enc, weights: weights, weightsOffset: weightsOffset,
            x: x, xOffset: xOffset, y: y, yOffset: yOffset,
            rows: M, cols: K, roundFP16Rows: roundFP16Rows
        )
        enc.endEncoding()
    }

    // MARK: - Concurrent Single-Encoder Batch Helpers (Plan V4 50+ tok/s)

    public static func encodeHCGroupedRMSNormBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        wide: MTLBuffer,
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int = 2560,
        streams S: Int = 4,
        batchSize B: Int,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        let wBytes = D * S * 4
        enc.setComputePipelineState(context.hcGroupedRMSNormPSO)
        enc.setBuffer(gammaBF16, offset: 0, index: 1)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&epsF, length: 4, index: 4)
        enc.setBytes(&roundFlag, length: 4, index: 5)
        for b in 0..<B {
            enc.setBuffer(wide, offset: b * wBytes, index: 0)
            enc.setBuffer(out, offset: b * wBytes, index: 2)
            enc.dispatchThreadgroups(
                MTLSize(width: S, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeHCReadMixFP16Batch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        normalized: MTLBuffer,
        mixed: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int,
        streams S: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var sU = UInt32(S)
        let wBytes = D * S * 4
        let dBytes = D * 4
        enc.setComputePipelineState(context.hcReadMixFP16PSO)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        for b in 0..<B {
            enc.setBuffer(normalized, offset: b * wBytes, index: 0)
            enc.setBuffer(mixed, offset: b * wBytes, index: 1)
            enc.setBuffer(out, offset: b * dBytes, index: 2)
            enc.dispatchThreads(
                MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, D), 256), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeHCWriteInjectLogitsBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        wide: MTLBuffer,
        blockOut: MTLBuffer,
        logits: MTLBuffer,
        hiddenDim D: Int,
        streams S: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var sU = UInt32(S)
        let total = D * S
        let wBytes = total * 4
        let dBytes = D * 4
        let sBytes = S * 4
        enc.setComputePipelineState(context.hcWriteInjectLogitsPSO)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        for b in 0..<B {
            enc.setBuffer(wide, offset: b * wBytes, index: 0)
            enc.setBuffer(blockOut, offset: b * dBytes, index: 1)
            enc.setBuffer(logits, offset: b * sBytes, index: 2)
            enc.dispatchThreads(
                MTLSize(width: total, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, total), 256), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeGDNConvDecodeBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        x: MTLBuffer,
        states: [MTLBuffer],
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        channels: Int,
        roundToFP16: Bool = true
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var cU = UInt32(channels)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        let stride = channels * 4
        enc.setComputePipelineState(context.gdnConvDecodePSO)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBytes(&cU, length: 4, index: 4)
        enc.setBytes(&roundFlag, length: 4, index: 5)
        for b in 0..<states.count {
            enc.setBuffer(x, offset: b * stride, index: 0)
            enc.setBuffer(states[b], offset: 0, index: 1)
            enc.setBuffer(out, offset: b * stride, index: 3)
            enc.dispatchThreads(
                MTLSize(width: channels, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, max(1, channels)), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeGDNPrepQKDecayBetaBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer,
        a: MTLBuffer,
        b: MTLBuffer,
        aLogBF16: MTLBuffer,
        dtBiasBF16: MTLBuffer,
        decay: MTLBuffer,
        beta: MTLBuffer,
        qkvCount: Int,
        keyHeads: Int,
        valueHeads: Int,
        keyDim: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var kU = UInt32(keyHeads)
        var vU = UInt32(valueHeads)
        var dkU = UInt32(keyDim)
        let threads = max(2 * keyHeads, valueHeads)
        enc.setComputePipelineState(context.gdnPrepQKDecayBetaPSO)
        enc.setBuffer(aLogBF16, offset: 0, index: 3)
        enc.setBuffer(dtBiasBF16, offset: 0, index: 4)
        enc.setBytes(&kU, length: 4, index: 7)
        enc.setBytes(&vU, length: 4, index: 8)
        enc.setBytes(&dkU, length: 4, index: 9)
        for idx in 0..<B {
            enc.setBuffer(convOut, offset: idx * qkvCount * 4, index: 0)
            enc.setBuffer(a, offset: idx * valueHeads * 4, index: 1)
            enc.setBuffer(b, offset: idx * valueHeads * 4, index: 2)
            enc.setBuffer(decay, offset: idx * valueHeads * 4, index: 5)
            enc.setBuffer(beta, offset: idx * valueHeads * 4, index: 6)
            enc.dispatchThreads(
                MTLSize(width: threads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, threads), 32), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeGDNDeltaDecodeBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer,
        qkvCount: Int,
        localQ: Int,
        decay: MTLBuffer,
        beta: MTLBuffer,
        states: [MTLBuffer],
        y: MTLBuffer,
        localHeads H: Int,
        keyDim Dk: Int = 128,
        valueDim Dv: Int = 128,
        qkRepeat: Int = 3
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hU = UInt32(H)
        var dkU = UInt32(Dk)
        var dvU = UInt32(Dv)
        var repU = UInt32(qkRepeat)
        let localV = H * Dv
        enc.setComputePipelineState(
            MetalContext.useGDNNoSRAM ? context.gdnDeltaDecodeNoSRAMPSO : context.gdnDeltaDecodePSO
        )
        enc.setBytes(&hU, length: 4, index: 7)
        enc.setBytes(&dkU, length: 4, index: 8)
        enc.setBytes(&dvU, length: 4, index: 9)
        enc.setBytes(&repU, length: 4, index: 10)
        for b in 0..<states.count {
            let qkvOff = b * qkvCount * 4
            let hOff = b * H * 4
            let vOff = b * localV * 4
            enc.setBuffer(convOut, offset: qkvOff, index: 0)
            enc.setBuffer(convOut, offset: qkvOff + localQ * 4, index: 1)
            enc.setBuffer(convOut, offset: qkvOff + localQ * 2 * 4, index: 2)
            enc.setBuffer(decay, offset: hOff, index: 3)
            enc.setBuffer(beta, offset: hOff, index: 4)
            enc.setBuffer(states[b], offset: 0, index: 5)
            enc.setBuffer(y, offset: vOff, index: 6)
            enc.dispatchThreads(
                MTLSize(width: Dv, height: H, depth: 1), threadsPerThreadgroup: MTLSize(width: min(32, max(1, Dv)), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeGDNPerHeadNormBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        y: MTLBuffer,
        z: MTLBuffer,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        vHeads: Int,
        headDim: Int,
        batchSize B: Int,
        eps: Float = 1e-6,
        roundToFP16: Bool = true
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hvU = UInt32(vHeads)
        var dvU = UInt32(headDim)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        let vBytes = vHeads * headDim * 4
        enc.setComputePipelineState(context.gdnGatedNormPSO)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBytes(&hvU, length: 4, index: 4)
        enc.setBytes(&dvU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        enc.setBytes(&roundFlag, length: 4, index: 7)
        for b in 0..<B {
            enc.setBuffer(y, offset: b * vBytes, index: 0)
            enc.setBuffer(z, offset: b * vBytes, index: 1)
            enc.setBuffer(out, offset: b * vBytes, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: vHeads, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeSharedScalarScaleBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        data: MTLBuffer,
        logit: MTLBuffer,
        count: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        let dBytes = count * 4
        enc.setComputePipelineState(context.sharedScalarScalePSO)
        enc.setBytes(&nU, length: 4, index: 2)
        for b in 0..<B {
            enc.setBuffer(data, offset: b * dBytes, index: 0)
            enc.setBuffer(logit, offset: b * 4, index: 1)
            enc.dispatchThreads(
                MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeQSANormRoPEAndKV8WriteBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        queryGate: MTLBuffer,
        k: MTLBuffer,
        v: MTLBuffer,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        kCaches: [MTLBuffer],
        kScales: [MTLBuffer],
        kBiases: [MTLBuffer],
        vCaches: [MTLBuffer],
        vScales: [MTLBuffer],
        vBiases: [MTLBuffer],
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        rotaryDim: Int,
        positions: [Int],
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hqU = UInt32(Hq)
        var hkvU = UInt32(Hkv)
        var hdU = UInt32(headDim)
        var rdU = UInt32(rotaryDim)
        var thetaF = ropeTheta
        var epsF = eps
        let qBytes = Hq * 2 * headDim * 4
        let kvBytes = Hkv * headDim * 4
        enc.setComputePipelineState(context.qsaNormRoPEAndKV8WritePSO)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBytes(&hqU, length: 4, index: 11)
        enc.setBytes(&hkvU, length: 4, index: 12)
        enc.setBytes(&hdU, length: 4, index: 13)
        enc.setBytes(&rdU, length: 4, index: 14)
        enc.setBytes(&thetaF, length: 4, index: 16)
        enc.setBytes(&epsF, length: 4, index: 17)
        for b in 0..<positions.count {
            var posU = UInt32(positions[b])
            enc.setBuffer(queryGate, offset: b * qBytes, index: 0)
            enc.setBuffer(k, offset: b * kvBytes, index: 1)
            enc.setBuffer(v, offset: b * kvBytes, index: 2)
            enc.setBuffer(kCaches[b], offset: 0, index: 5)
            enc.setBuffer(kScales[b], offset: 0, index: 6)
            enc.setBuffer(kBiases[b], offset: 0, index: 7)
            enc.setBuffer(vCaches[b], offset: 0, index: 8)
            enc.setBuffer(vScales[b], offset: 0, index: 9)
            enc.setBuffer(vBiases[b], offset: 0, index: 10)
            enc.setBytes(&posU, length: 4, index: 15)
            enc.dispatchThreadgroups(
                MTLSize(width: Hq + Hkv, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        }
        enc.endEncoding()
    }

    public static func encodeQSAIndexerAndAttentionBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        qIdx: MTLBuffer,
        iqBytes: Int,
        pooledKeys: [MTLBuffer],
        rawCurrentKeys: [MTLBuffer],
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        scores: MTLBuffer,
        scoreStride: Int,
        keep: MTLBuffer,
        keepStride: Int,
        queryGate: MTLBuffer,
        qBytes: Int,
        kCaches: [MTLBuffer],
        kScales: [MTLBuffer],
        kBiases: [MTLBuffer],
        vCaches: [MTLBuffer],
        vScales: [MTLBuffer],
        vBiases: [MTLBuffer],
        out: MTLBuffer,
        outBytes: Int,
        positions: [Int],
        indexerHeads H: Int,
        indexerHeadDim: Int,
        blockRatio: Int,
        budget: Int,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) throws {
        // 1. Concurrent Indexer Score across all B tokens
        do {
            guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
                throw MetalBackendError.encoderCreationFailed
            }
            var headsU = UInt32(H), dimU = UInt32(indexerHeadDim), ratioU = UInt32(blockRatio)
            var thetaF = ropeTheta, epsF = eps
            enc.setComputePipelineState(context.qsaIndexerPooledScorePSO)
            enc.setBuffer(qNormBF16, offset: 0, index: 3)
            enc.setBuffer(kNormBF16, offset: 0, index: 4)
            enc.setBytes(&headsU, length: 4, index: 9)
            enc.setBytes(&dimU, length: 4, index: 10)
            enc.setBytes(&ratioU, length: 4, index: 11)
            enc.setBytes(&thetaF, length: 4, index: 12)
            enc.setBytes(&epsF, length: 4, index: 13)
            for b in 0..<positions.count {
                let pos = positions[b]
                let visible = pos + 1
                let finalized = visible / blockRatio
                let rawCount = visible % blockRatio
                var finU = UInt32(finalized), rawU = UInt32(rawCount), posU = UInt32(pos)
                enc.setBuffer(qIdx, offset: b * iqBytes, index: 0)
                enc.setBuffer(pooledKeys[b], offset: 0, index: 1)
                enc.setBuffer(rawCurrentKeys[b], offset: 0, index: 2)
                enc.setBuffer(scores, offset: b * scoreStride, index: 5)
                enc.setBytes(&finU, length: 4, index: 6)
                enc.setBytes(&rawU, length: 4, index: 7)
                enc.setBytes(&posU, length: 4, index: 8)
                let totalBlocks = finalized + (rawCount > 0 ? 1 : 0)
                enc.dispatchThreadgroups(
                    MTLSize(width: (totalBlocks + 63) / 64, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
            }
            enc.endEncoding()
        }
        // 2. Concurrent Indexer Select across all B tokens
        do {
            guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
                throw MetalBackendError.encoderCreationFailed
            }
            var ratioU = UInt32(blockRatio)
            var widthU = UInt32(budget + blockRatio - 1)
            enc.setComputePipelineState(context.qsaIndexerSelectPSO)
            enc.setBytes(&ratioU, length: 4, index: 3)
            enc.setBytes(&widthU, length: 4, index: 4)
            for b in 0..<positions.count {
                var visibleU = UInt32(positions[b] + 1)
                enc.setBuffer(scores, offset: b * scoreStride, index: 0)
                enc.setBuffer(keep, offset: b * keepStride, index: 1)
                enc.setBytes(&visibleU, length: 4, index: 2)
                enc.dispatchThreadgroups(
                    MTLSize(width: 1, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.endEncoding()
        }
        // 3. Concurrent Sparse Attention across all B tokens
        do {
            guard let enc = context.makeDecodeComputeEncoder(commandBuffer, concurrent: true) else {
                throw MetalBackendError.encoderCreationFailed
            }
            var hqU = UInt32(Hq), hkvU = UInt32(Hkv), hdU = UInt32(headDim)
            var flagsU: UInt32 =
                MetalContext.useQSA8WayDecode && headDim == 256 ? 2 : 0
            enc.setComputePipelineState(context.qsaSparseAttentionDecodePSO)
            enc.setBytes(&hqU, length: 4, index: 9)
            enc.setBytes(&hkvU, length: 4, index: 10)
            enc.setBytes(&hdU, length: 4, index: 11)
            for b in 0..<positions.count {
                var visibleU = UInt32(positions[b] + 1)
                enc.setBuffer(queryGate, offset: b * qBytes, index: 0)
                enc.setBuffer(kCaches[b], offset: 0, index: 1)
                enc.setBuffer(kScales[b], offset: 0, index: 2)
                enc.setBuffer(kBiases[b], offset: 0, index: 3)
                enc.setBuffer(vCaches[b], offset: 0, index: 4)
                enc.setBuffer(vScales[b], offset: 0, index: 5)
                enc.setBuffer(vBiases[b], offset: 0, index: 6)
                enc.setBuffer(keep, offset: b * keepStride, index: 7)
                enc.setBuffer(out, offset: b * outBytes, index: 8)
                enc.setBytes(&visibleU, length: 4, index: 12)
                enc.setBytes(&flagsU, length: 4, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: Hq, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
            }
            enc.endEncoding()
        }
    }

    public static func encodeArgmaxRows(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        logits: MTLBuffer,
        outIds: MTLBuffer,
        vocabSize V: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var vU = UInt32(V)
        enc.setComputePipelineState(context.argmaxRowsPSO)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(outIds, offset: 0, index: 1)
        enc.setBytes(&vU, length: 4, index: 2)
        enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeArgmaxRowsPair(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        logits: MTLBuffer,
        outPairs: MTLBuffer,
        shardVocabSize V: Int,
        idOffset: Int,
        batchSize B: Int
    ) throws {
        guard let enc = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var vU = UInt32(V)
        var offU = UInt32(idOffset)
        enc.setComputePipelineState(context.argmaxRowsPairPSO)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(outPairs, offset: 0, index: 1)
        enc.setBytes(&vU, length: 4, index: 2)
        enc.setBytes(&offU, length: 4, index: 3)
        enc.dispatchThreadgroups(MTLSize(width: B, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1))
        enc.endEncoding()
    }

    // MARK: - Single-Encoder Serial Decode Dispatches (Zero Subpass-TearDown Overhead)

    public struct Q8PlusBF16TailParams {
        public var m_q8: UInt32
        public var m_bf0: UInt32
        public var m_bf1: UInt32
        public var k: UInt32
        public var y_off_q8: UInt32
        public var y_off_bf0: UInt32
        public var y_off_bf1: UInt32
        public var round_q8: UInt32
        public var round_bf0: UInt32
        public var round_bf1: UInt32
        public var q8_tgs: UInt32
        public var bf0_tgs: UInt32
        public var use_sxh: UInt32
    }

    public static func dispatchBF16GEMV(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        weights: MTLBuffer,
        weightsOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int,
        roundFP16Rows: Int = 0,
        xIsExactFP16: Bool = false
    ) {
        guard M > 0 else { return }
        var mU = UInt32(M)
        var kU = UInt32(K)
        var rU = UInt32(max(0, roundFP16Rows))
        let useSmallM = MetalContext.useBF16SmallM && M <= 8 && K >= 256
        let useSXH2Row =
            !useSmallM && MetalContext.useBF16SXH2Row && xIsExactFP16
            && M >= 256 && M <= 1024 && K >= 256 && K <= 2560
            && (K & 3) == 0 && (weightsOffset & 7) == 0 && (xOffset & 15) == 0
        let pso: MTLComputePipelineState
        if useSmallM {
            pso = context.gemvBF16SmallMPSO
        } else if useSXH2Row {
            pso = context.gemvBF16SXH2RowPSO
        } else {
            pso = context.gemvBF16PSO
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&rU, length: 4, index: 5)
        if useSmallM {
            enc.dispatchThreadgroups(
                MTLSize(width: M, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        } else if useSXH2Row {
            enc.dispatchThreadgroups(
                MTLSize(width: (M + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            enc.dispatchThreadgroups(
                MTLSize(width: (M + 15) / 16, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    public static func dispatchInlineQ8PlusBF16TailGEMV(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        tiles: MTLBuffer,
        tilesOffset: Int = 0,
        q8Rows: Int,
        q8YOffsetElements: Int = 0,
        roundQ8Rows: Int = 0,
        bf0: MTLBuffer,
        bf0Offset: Int = 0,
        bf0Rows: Int,
        bf0YOffsetElements: Int,
        roundBF0Rows: Int = 0,
        bf1: MTLBuffer? = nil,
        bf1Offset: Int = 0,
        bf1Rows: Int = 0,
        bf1YOffsetElements: Int = 0,
        roundBF1Rows: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        cols K: Int,
        xIsExactFP16: Bool = false
    ) {
        precondition(K > 0 && K % 64 == 0, "K must be a positive multiple of 64")
        let useK320Q8 = K == 320 && q8Rows >= 1024
        let useSXHQ8 = !useK320Q8 && MetalContext.useFusedTailSXH && xIsExactFP16 && K <= 2560 && q8Rows >= 128 && (xOffset & 15) == 0
        let q8TGs = (useK320Q8 || useSXHQ8) ? ((q8Rows + 15) / 16) : ((q8Rows + 7) / 8)
        let bf0TGs = (bf0Rows + 15) / 16
        let bf1TGs = (bf1Rows + 15) / 16
        let totalTGs = q8TGs + bf0TGs + bf1TGs
        guard totalTGs > 0 else { return }
        var params = Q8PlusBF16TailParams(
            m_q8: UInt32(q8Rows),
            m_bf0: UInt32(bf0Rows),
            m_bf1: UInt32(bf1Rows),
            k: UInt32(K),
            y_off_q8: UInt32(q8YOffsetElements),
            y_off_bf0: UInt32(bf0YOffsetElements),
            y_off_bf1: UInt32(bf1YOffsetElements),
            round_q8: UInt32(max(0, roundQ8Rows)),
            round_bf0: UInt32(max(0, roundBF0Rows)),
            round_bf1: UInt32(max(0, roundBF1Rows)),
            q8_tgs: UInt32(q8TGs),
            bf0_tgs: UInt32(bf0TGs),
            use_sxh: useSXHQ8 ? 1 : 0
        )
        enc.setComputePipelineState(context.gemvQ8InlineBF16TailPSO)
        enc.setBuffer(tiles, offset: tilesOffset, index: 0)
        enc.setBuffer(bf0, offset: bf0Offset, index: 1)
        enc.setBuffer(bf1 ?? bf0, offset: bf1 != nil ? bf1Offset : bf0Offset, index: 2)
        enc.setBuffer(x, offset: xOffset, index: 3)
        enc.setBuffer(y, offset: yOffset, index: 4)
        enc.setBytes(&params, length: MemoryLayout<Q8PlusBF16TailParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: totalTGs, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchInlineQ8GEMV(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        tiles: MTLBuffer,
        tilesOffset: Int = 0,
        x: MTLBuffer,
        xOffset: Int = 0,
        y: MTLBuffer,
        yOffset: Int = 0,
        rows M: Int,
        cols K: Int,
        roundFP16Rows: Int = 0,
        hcSiLUStreams: Int = 0,
        xIsExactFP16: Bool = false
    ) {
        var mU = UInt32(M)
        var kU = UInt32(K)
        let fuseSiLU = hcSiLUStreams > 0 && MetalContext.useFusedHCSiLU && !MetalContext.useQ8SRAM4Row
        var rU: UInt32 = fuseSiLU ? (0x80000000 | UInt32(hcSiLUStreams)) : UInt32(max(0, roundFP16Rows))
        let useSmallM = MetalContext.useQ8SmallM && M > 0 && M <= 4
        let useK320 = !useSmallM && !fuseSiLU && MetalContext.useQ8K320SRAM && K == 320 && M >= 1024
        let useK1536 = !useSmallM && !useK320 && !fuseSiLU && MetalContext.useQ8K1536SRAM && K <= 1536 && M >= 512 && (xOffset & 15) == 0
        let useSXH = !useSmallM && !useK320 && !useK1536 && !fuseSiLU && xIsExactFP16 && K <= 2560 && M >= MetalContext.q8SXHMinRows
        let useReg4 =
            !useSmallM && !useK320 && !useK1536 && !useSXH
            && ((MetalContext.useQ8Reg4Row && M >= 1024)
                || (MetalContext.useQ8K10240Reg4 && K >= 10_240 && M >= 320))
        let use4Row =
            !useSmallM && !useK320 && !useK1536 && !useSXH && !fuseSiLU && !useReg4 && MetalContext.useQ8SRAM4Row && M >= 512 && K <= 2560
        let use1RowWideK =
            !useSmallM && !useK320 && !useK1536 && !useSXH && !useReg4 && !use4Row && MetalContext.useQ81RowWideK && K >= 10_240 && M <= 512
        let pso: MTLComputePipelineState
        if useSmallM {
            pso = context.gemvQ8InlineSmallMPSO
        } else if useK320 {
            pso = context.gemvQ8InlineK320SRAMPSO
        } else if useK1536 {
            pso = context.gemvQ8InlineK1536SRAMPSO
        } else if useSXH {
            pso = context.gemvQ8InlineSXH4RowPSO
        } else if useReg4 {
            pso = context.gemvQ8InlineReg4PSO
        } else if use4Row {
            pso = context.gemvQ8Inline4RowPSO
        } else if use1RowWideK {
            pso = context.gemvQ8Inline1RowPSO
        } else {
            pso = context.gemvQ8InlinePSO
        }
        enc.setComputePipelineState(pso)
        enc.setBuffer(tiles, offset: tilesOffset, index: 0)
        enc.setBuffer(x, offset: xOffset, index: 1)
        enc.setBuffer(y, offset: yOffset, index: 2)
        enc.setBytes(&mU, length: 4, index: 3)
        enc.setBytes(&kU, length: 4, index: 4)
        enc.setBytes(&rU, length: 4, index: 5)
        if useSmallM {
            enc.dispatchThreadgroups(
                MTLSize(width: M, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
        } else if use1RowWideK {
            enc.dispatchThreadgroups(
                MTLSize(width: (M + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            enc.dispatchThreadgroups(
                MTLSize(width: (useK320 || useK1536 || useSXH || useReg4 || use4Row) ? (M + 15) / 16 : (M + 7) / 8, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
    }

    public static func dispatchHCGroupedRMSNorm(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        wide: MTLBuffer,
        wideOffset: Int = 0,
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        hiddenDim D: Int = 2560,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) {
        var dU = UInt32(D)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        var epsF = eps
        enc.setComputePipelineState(context.hcGroupedRMSNormPSO)
        enc.setBuffer(wide, offset: wideOffset, index: 0)
        enc.setBuffer(gammaBF16, offset: 0, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&epsF, length: 4, index: 4)
        enc.setBytes(&roundFlag, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchHCSiLUScaleFP16(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        data: MTLBuffer,
        count: Int,
        streams: Int
    ) {
        var countU = UInt32(count)
        var invS = Float(1.0 / Double(streams))
        enc.setComputePipelineState(context.hcSiLUScaleFP16PSO)
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBytes(&countU, length: 4, index: 1)
        enc.setBytes(&invS, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, count), 64), height: 1, depth: 1)
        )
    }

    public static func dispatchHCReadMixFP16(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        normalized: MTLBuffer,
        normalizedOffset: Int = 0,
        mixed: MTLBuffer,
        mixedOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        hiddenDim D: Int,
        streams: Int
    ) {
        var dU = UInt32(D)
        var sU = UInt32(streams)
        enc.setComputePipelineState(context.hcReadMixFP16PSO)
        enc.setBuffer(normalized, offset: normalizedOffset, index: 0)
        enc.setBuffer(mixed, offset: mixedOffset, index: 1)
        enc.setBuffer(out, offset: outOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: D, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, D), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchHCWriteInjectAndRMSNorm(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        wide: MTLBuffer,
        blockOut: MTLBuffer,
        blockOutOffset: Int = 0,
        logits: MTLBuffer,
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int = 2560,
        streams: Int = 4,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) {
        var dU = UInt32(D)
        var sU = UInt32(streams)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setComputePipelineState(context.hcWriteInjectAndRMSNormPSO)
        enc.setBuffer(wide, offset: 0, index: 0)
        enc.setBuffer(blockOut, offset: blockOutOffset, index: 1)
        enc.setBuffer(logits, offset: 0, index: 2)
        enc.setBuffer(gammaBF16, offset: 0, index: 3)
        enc.setBuffer(out, offset: 0, index: 4)
        enc.setBytes(&dU, length: 4, index: 5)
        enc.setBytes(&sU, length: 4, index: 6)
        enc.setBytes(&epsF, length: 4, index: 7)
        enc.setBytes(&roundFlag, length: 4, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: streams, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchHCWriteInjectLogits(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        wide: MTLBuffer,
        wideOffset: Int = 0,
        blockOut: MTLBuffer,
        blockOutOffset: Int = 0,
        logits: MTLBuffer,
        logitsOffset: Int = 0,
        hiddenDim D: Int,
        streams: Int
    ) {
        var dU = UInt32(D)
        var sU = UInt32(streams)
        let total = D * streams
        enc.setComputePipelineState(context.hcWriteInjectLogitsPSO)
        enc.setBuffer(wide, offset: wideOffset, index: 0)
        enc.setBuffer(blockOut, offset: blockOutOffset, index: 1)
        enc.setBuffer(logits, offset: logitsOffset, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&sU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: total, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, total), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchGDNConvDecode(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        state: MTLBuffer,
        weightBF16: MTLBuffer,
        weightOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        channels: Int,
        roundToFP16: Bool = false
    ) {
        var cU = UInt32(channels)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setComputePipelineState(context.gdnConvDecodePSO)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(state, offset: 0, index: 1)
        enc.setBuffer(weightBF16, offset: weightOffset, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        enc.setBytes(&cU, length: 4, index: 4)
        enc.setBytes(&roundFlag, length: 4, index: 5)
        enc.dispatchThreads(
            MTLSize(width: channels, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, max(1, channels)), height: 1, depth: 1)
        )
    }

    public static func dispatchGDNPrepQKDecayBeta(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        convOut: MTLBuffer,
        convOutOffset: Int = 0,
        a: MTLBuffer,
        aOffset: Int = 0,
        b: MTLBuffer,
        bOffset: Int = 0,
        aLogBF16: MTLBuffer,
        dtBiasBF16: MTLBuffer,
        decay: MTLBuffer,
        decayOffset: Int = 0,
        beta: MTLBuffer,
        betaOffset: Int = 0,
        keyHeads: Int,
        valueHeads: Int,
        keyDim: Int
    ) {
        var kU = UInt32(keyHeads)
        var vU = UInt32(valueHeads)
        var dkU = UInt32(keyDim)
        let threads = max(2 * keyHeads, valueHeads)
        enc.setComputePipelineState(context.gdnPrepQKDecayBetaPSO)
        enc.setBuffer(convOut, offset: convOutOffset, index: 0)
        enc.setBuffer(a, offset: aOffset, index: 1)
        enc.setBuffer(b, offset: bOffset, index: 2)
        enc.setBuffer(aLogBF16, offset: 0, index: 3)
        enc.setBuffer(dtBiasBF16, offset: 0, index: 4)
        enc.setBuffer(decay, offset: decayOffset, index: 5)
        enc.setBuffer(beta, offset: betaOffset, index: 6)
        enc.setBytes(&kU, length: 4, index: 7)
        enc.setBytes(&vU, length: 4, index: 8)
        enc.setBytes(&dkU, length: 4, index: 9)
        enc.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, threads), 32), height: 1, depth: 1)
        )
    }

    public static func dispatchGDNDeltaDecode(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        q: MTLBuffer,
        qOffset: Int = 0,
        k: MTLBuffer,
        kOffset: Int = 0,
        v: MTLBuffer,
        vOffset: Int = 0,
        decay: MTLBuffer,
        decayOffset: Int = 0,
        beta: MTLBuffer,
        betaOffset: Int = 0,
        state: MTLBuffer,
        y: MTLBuffer,
        yOffset: Int = 0,
        localHeads H: Int,
        keyDim Dk: Int = 128,
        valueDim Dv: Int = 128,
        qkRepeat: Int = 1
    ) {
        var hU = UInt32(H)
        var dkU = UInt32(Dk)
        var dvU = UInt32(Dv)
        var repU = UInt32(qkRepeat)
        if MetalContext.useGDNVec4 && Dk == 128 && Dv == 128 && (qOffset & 15) == 0 && (kOffset & 15) == 0 && (vOffset & 15) == 0
            && (yOffset & 15) == 0
        {
            enc.setComputePipelineState(context.gdnDeltaDecodeVec4PSO)
            enc.setBuffer(q, offset: qOffset, index: 0)
            enc.setBuffer(k, offset: kOffset, index: 1)
            enc.setBuffer(v, offset: vOffset, index: 2)
            enc.setBuffer(decay, offset: decayOffset, index: 3)
            enc.setBuffer(beta, offset: betaOffset, index: 4)
            enc.setBuffer(state, offset: 0, index: 5)
            enc.setBuffer(y, offset: yOffset, index: 6)
            enc.setBytes(&hU, length: 4, index: 7)
            enc.setBytes(&repU, length: 4, index: 8)
            enc.dispatchThreadgroups(
                MTLSize(width: (H + 3) / 4, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        enc.setComputePipelineState(
            MetalContext.useGDNNoSRAM ? context.gdnDeltaDecodeNoSRAMPSO : context.gdnDeltaDecodePSO
        )
        enc.setBuffer(q, offset: qOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(decay, offset: decayOffset, index: 3)
        enc.setBuffer(beta, offset: betaOffset, index: 4)
        enc.setBuffer(state, offset: 0, index: 5)
        enc.setBuffer(y, offset: yOffset, index: 6)
        enc.setBytes(&hU, length: 4, index: 7)
        enc.setBytes(&dkU, length: 4, index: 8)
        enc.setBytes(&dvU, length: 4, index: 9)
        enc.setBytes(&repU, length: 4, index: 10)
        enc.dispatchThreads(
            MTLSize(width: Dv, height: H, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(32, max(1, Dv)), height: 1, depth: 1)
        )
    }

    public static func dispatchGDNPerHeadNorm(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        y: MTLBuffer,
        yOffset: Int = 0,
        z: MTLBuffer,
        zOffset: Int = 0,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        outOffset: Int = 0,
        vHeads: Int = 12,
        headDim: Int = 128,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) {
        var hvU = UInt32(vHeads)
        var dvU = UInt32(headDim)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setComputePipelineState(context.gdnGatedNormPSO)
        enc.setBuffer(y, offset: yOffset, index: 0)
        enc.setBuffer(z, offset: zOffset, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(out, offset: outOffset, index: 3)
        enc.setBytes(&hvU, length: 4, index: 4)
        enc.setBytes(&dvU, length: 4, index: 5)
        enc.setBytes(&epsF, length: 4, index: 6)
        enc.setBytes(&roundFlag, length: 4, index: 7)
        enc.dispatchThreadgroups(
            MTLSize(width: vHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchRoundFP16Inplace(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        buffer: MTLBuffer,
        offset: Int = 0,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.roundFP16InplacePSO)
        enc.setBuffer(buffer, offset: offset, index: 0)
        enc.setBytes(&nU, length: 4, index: 1)
        let tg = min(256, max(1, count))
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1)
        )
    }

    public static func dispatchQSAIKCopyFP16(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        src: MTLBuffer,
        srcOffset: Int,
        dst: MTLBuffer,
        dstOffset: Int,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.qsaIKCopyFP16PSO)
        enc.setBuffer(src, offset: srcOffset, index: 0)
        enc.setBuffer(dst, offset: dstOffset, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        let tg = min(256, max(1, count))
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: tg, height: 1, depth: 1)
        )
    }

    public static func dispatchQSANormRoPEAndKV8Write(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        queryGate: MTLBuffer,
        queryGateOffset: Int = 0,
        k: MTLBuffer,
        kOffset: Int = 0,
        v: MTLBuffer,
        vOffset: Int = 0,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        kCache: MTLBuffer,
        kScales: MTLBuffer,
        kBiases: MTLBuffer,
        vCache: MTLBuffer,
        vScales: MTLBuffer,
        vBiases: MTLBuffer,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        rotaryDim: Int,
        position pos: Int,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) {
        var hqU = UInt32(Hq)
        var hkvU = UInt32(Hkv)
        var hdU = UInt32(headDim)
        var rdU = UInt32(rotaryDim)
        var posU = UInt32(pos)
        var thetaF = ropeTheta
        var epsF = eps
        enc.setComputePipelineState(context.qsaNormRoPEAndKV8WritePSO)
        enc.setBuffer(queryGate, offset: queryGateOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBuffer(kCache, offset: 0, index: 5)
        enc.setBuffer(kScales, offset: 0, index: 6)
        enc.setBuffer(kBiases, offset: 0, index: 7)
        enc.setBuffer(vCache, offset: 0, index: 8)
        enc.setBuffer(vScales, offset: 0, index: 9)
        enc.setBuffer(vBiases, offset: 0, index: 10)
        enc.setBytes(&hqU, length: 4, index: 11)
        enc.setBytes(&hkvU, length: 4, index: 12)
        enc.setBytes(&hdU, length: 4, index: 13)
        enc.setBytes(&rdU, length: 4, index: 14)
        enc.setBytes(&posU, length: 4, index: 15)
        enc.setBytes(&thetaF, length: 4, index: 16)
        enc.setBytes(&epsF, length: 4, index: 17)
        enc.dispatchThreadgroups(
            MTLSize(width: Hq + Hkv, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchQSAIndexerPooledScore(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        qIdx: MTLBuffer,
        qIdxOffset: Int = 0,
        pooledKeys: MTLBuffer,
        rawCurrentKeys: MTLBuffer,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        scores: MTLBuffer,
        scoresOffset: Int = 0,
        finalizedBlocks: Int,
        rawCount: Int,
        position: Int,
        numHeads H: Int = 4,
        headDim: Int = 128,
        blockRatio: Int = 4,
        ropeTheta: Float = 10_000_000.0,
        eps: Float = 1e-6
    ) {
        var finalizedU = UInt32(finalizedBlocks), rawU = UInt32(rawCount), posU = UInt32(position)
        var headsU = UInt32(H), dimU = UInt32(headDim), ratioU = UInt32(blockRatio)
        var thetaF = ropeTheta, epsF = eps
        enc.setComputePipelineState(context.qsaIndexerPooledScorePSO)
        enc.setBuffer(qIdx, offset: qIdxOffset, index: 0)
        enc.setBuffer(pooledKeys, offset: 0, index: 1)
        enc.setBuffer(rawCurrentKeys, offset: 0, index: 2)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBuffer(scores, offset: scoresOffset, index: 5)
        enc.setBytes(&finalizedU, length: 4, index: 6)
        enc.setBytes(&rawU, length: 4, index: 7)
        enc.setBytes(&posU, length: 4, index: 8)
        enc.setBytes(&headsU, length: 4, index: 9)
        enc.setBytes(&dimU, length: 4, index: 10)
        enc.setBytes(&ratioU, length: 4, index: 11)
        enc.setBytes(&thetaF, length: 4, index: 12)
        enc.setBytes(&epsF, length: 4, index: 13)
        let totalBlocks = finalizedBlocks + (rawCount > 0 ? 1 : 0)
        enc.dispatchThreadgroups(
            MTLSize(width: (totalBlocks + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
        )
    }

    public static func dispatchQSAIndexerSelect(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        scores: MTLBuffer,
        scoresOffset: Int = 0,
        keep: MTLBuffer,
        keepOffset: Int = 0,
        visibleKeys: Int,
        budget: Int = 2048,
        blockRatio: Int = 4
    ) {
        var visibleU = UInt32(visibleKeys)
        var ratioU = UInt32(blockRatio)
        var widthU = UInt32(budget + blockRatio - 1)
        enc.setComputePipelineState(context.qsaIndexerSelectPSO)
        enc.setBuffer(scores, offset: scoresOffset, index: 0)
        enc.setBuffer(keep, offset: keepOffset, index: 1)
        enc.setBytes(&visibleU, length: 4, index: 2)
        enc.setBytes(&ratioU, length: 4, index: 3)
        enc.setBytes(&widthU, length: 4, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchQSASparseAttentionDecode(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        queryGate: MTLBuffer,
        queryGateOffset: Int = 0,
        kCache: MTLBuffer,
        kScales: MTLBuffer,
        kBiases: MTLBuffer,
        vCache: MTLBuffer,
        vScales: MTLBuffer,
        vBiases: MTLBuffer,
        keep: MTLBuffer,
        keepOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        visibleKeys: Int,
        keepAll: Bool = false
    ) {
        var hqU = UInt32(Hq)
        var hkvU = UInt32(Hkv)
        var hdU = UInt32(headDim)
        var visibleU = UInt32(visibleKeys)
        if keepAll && headDim == 256 && MetalContext.useQSAVTileDecode {
            enc.setComputePipelineState(context.qsaSparseAttentionDecodeVTilePSO)
            enc.setBuffer(queryGate, offset: queryGateOffset, index: 0)
            enc.setBuffer(kCache, offset: 0, index: 1)
            enc.setBuffer(kScales, offset: 0, index: 2)
            enc.setBuffer(kBiases, offset: 0, index: 3)
            enc.setBuffer(vCache, offset: 0, index: 4)
            enc.setBuffer(vScales, offset: 0, index: 5)
            enc.setBuffer(vBiases, offset: 0, index: 6)
            enc.setBuffer(out, offset: outOffset, index: 7)
            enc.setBytes(&hqU, length: 4, index: 8)
            enc.setBytes(&hkvU, length: 4, index: 9)
            enc.setBytes(&visibleU, length: 4, index: 10)
            enc.dispatchThreadgroups(
                MTLSize(width: 4, height: Hq, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
            return
        }
        var flagsU =
            (keepAll ? UInt32(1) : UInt32(0))
            | (MetalContext.useQSA8WayDecode && headDim == 256 ? UInt32(2) : UInt32(0))
        enc.setComputePipelineState(context.qsaSparseAttentionDecodePSO)
        enc.setBuffer(queryGate, offset: queryGateOffset, index: 0)
        enc.setBuffer(kCache, offset: 0, index: 1)
        enc.setBuffer(kScales, offset: 0, index: 2)
        enc.setBuffer(kBiases, offset: 0, index: 3)
        enc.setBuffer(vCache, offset: 0, index: 4)
        enc.setBuffer(vScales, offset: 0, index: 5)
        enc.setBuffer(vBiases, offset: 0, index: 6)
        enc.setBuffer(keep, offset: keepOffset, index: 7)
        enc.setBuffer(out, offset: outOffset, index: 8)
        enc.setBytes(&hqU, length: 4, index: 9)
        enc.setBytes(&hkvU, length: 4, index: 10)
        enc.setBytes(&hdU, length: 4, index: 11)
        enc.setBytes(&visibleU, length: 4, index: 12)
        enc.setBytes(&flagsU, length: 4, index: 13)
        enc.dispatchThreadgroups(
            MTLSize(width: Hq, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchFusedSlicedMoE(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        slab: MTLBuffer,
        descriptors: MTLBuffer,
        descriptorsOffset: Int = 0,
        numSlots: Int,
        maxChannelCount: Int,
        x: MTLBuffer,
        hidden: MTLBuffer,
        outVec: MTLBuffer,
        hiddenDim K: Int = 2560,
        expertBits: Int = 4,
        planarQ4: Bool = false
    ) {
        var slotsU = UInt32(numSlots)
        var kU = UInt32(K)
        let use4RowSXH = expertBits == 4 && K <= 2560 && (planarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = expertBits == 4 && !use4RowSXH && (planarQ4 || MetalContext.useMoE2Row)
        let gateUpPSO: MTLComputePipelineState =
            switch expertBits {
            case 2: context.moeFusedGateUpSwiGLUQ2PSO
            case 3: context.moeFusedGateUpSwiGLUQ3PSO
            default:
                planarQ4
                    ? (use4RowSXH ? context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO : context.moeFusedGateUpSwiGLU2RowPlanarPSO)
                    : (use4RowSXH
                        ? context.moeFusedGateUpSwiGLU4RowSXHPSO
                        : (use2Row ? context.moeFusedGateUpSwiGLU2RowPSO : context.moeFusedGateUpSwiGLUPSO))
            }
        enc.setComputePipelineState(gateUpPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        let guWidth = use4RowSXH ? (maxChannelCount + 15) / 16 : (use2Row ? (maxChannelCount + 7) / 8 : (maxChannelCount + 3) / 4)
        enc.dispatchThreadgroups(
            MTLSize(width: guWidth, height: numSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        let useDownSRAM = expertBits == 4 && numSlots <= 10 && (planarQ4 ? MetalContext.usePlanarMoESRAM : MetalContext.useMoEDownSRAM)
        let downPSO: MTLComputePipelineState =
            switch expertBits {
            case 2: context.moeFusedDownAccumQ2PSO
            case 3: context.moeFusedDownAccumQ3PSO
            default:
                planarQ4
                    ? (useDownSRAM ? context.moeFusedDownAccumPlanarSRAMPSO : context.moeFusedDownAccumPlanarPSO)
                    : (useDownSRAM ? context.moeFusedDownAccumSRAMPSO : context.moeFusedDownAccumPSO)
            }
        enc.setComputePipelineState(downPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(outVec, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        let downRowsPerTG = expertBits == 4 ? 16 : 4
        enc.dispatchThreadgroups(
            MTLSize(width: (K + downRowsPerTG - 1) / downRowsPerTG, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchPerSlotSlicedMoEQ4(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        slab: MTLBuffer,
        descriptors: MTLBuffer,
        descriptorsOffset: Int = 0,
        numSlots: Int,
        maxChannelCount: Int,
        x: MTLBuffer,
        hidden: MTLBuffer,
        perSlotOut: MTLBuffer,
        hiddenDim K: Int = 2560,
        planarQ4: Bool = false
    ) {
        guard numSlots > 0 else { return }
        var slotsU = UInt32(numSlots)
        var kU = UInt32(K)
        let use4RowSXH = K <= 2560 && (planarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = !use4RowSXH && (planarQ4 || MetalContext.useMoE2Row)
        enc.setComputePipelineState(
            planarQ4
                ? (use4RowSXH ? context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO : context.moeFusedGateUpSwiGLU2RowPlanarPSO)
                : (use4RowSXH
                    ? context.moeFusedGateUpSwiGLU4RowSXHPSO
                    : (use2Row ? context.moeFusedGateUpSwiGLU2RowPSO : context.moeFusedGateUpSwiGLUPSO))
        )
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        let guWidth = use4RowSXH ? (maxChannelCount + 15) / 16 : (use2Row ? (maxChannelCount + 7) / 8 : (maxChannelCount + 3) / 4)
        enc.dispatchThreadgroups(
            MTLSize(width: guWidth, height: numSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        let usePerSlotSRAM = planarQ4 ? MetalContext.usePlanarMoESRAM : MetalContext.useMoEDownSRAM
        enc.setComputePipelineState(
            planarQ4
                ? (usePerSlotSRAM ? context.moePerSlotDownQ4PlanarSRAMPSO : context.moePerSlotDownQ4PlanarPSO)
                : (usePerSlotSRAM ? context.moePerSlotDownQ4SRAMPSO : context.moePerSlotDownQ4PSO)
        )
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(perSlotOut, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 15) / 16, height: numSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchCanonicalMoEReduceShared(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        perSlotOut: MTLBuffer,
        sharedDown: MTLBuffer,
        outVec: MTLBuffer,
        routingWeights: [Float],
        totalSlots: Int,
        outDim: Int = 2560
    ) {
        var totalU = UInt32(totalSlots)
        var dimU = UInt32(outDim)
        enc.setComputePipelineState(context.moeCanonicalReduceSharedPSO)
        enc.setBuffer(perSlotOut, offset: 0, index: 0)
        enc.setBuffer(sharedDown, offset: 0, index: 1)
        enc.setBuffer(outVec, offset: 0, index: 2)
        enc.setBytes(routingWeights, length: routingWeights.count * MemoryLayout<Float>.stride, index: 3)
        enc.setBytes(&totalU, length: 4, index: 4)
        enc.setBytes(&dimU, length: 4, index: 5)
        enc.dispatchThreads(
            MTLSize(width: outDim, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, max(1, outDim)), height: 1, depth: 1)
        )
    }

    public static func dispatchSharedSwiGLUFP16(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        gate: MTLBuffer,
        gateOffset: Int = 0,
        up: MTLBuffer,
        upOffset: Int = 0,
        out: MTLBuffer,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedSwiGLUFP16PSO)
        enc.setBuffer(gate, offset: gateOffset, index: 0)
        enc.setBuffer(up, offset: upOffset, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&nU, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchSharedScalarScale(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        data: MTLBuffer,
        dataOffset: Int = 0,
        logit: MTLBuffer,
        logitOffset: Int = 0,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedScalarScalePSO)
        enc.setBuffer(data, offset: dataOffset, index: 0)
        enc.setBuffer(logit, offset: logitOffset, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchAddInplaceF32(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        dst: MTLBuffer,
        dstOffset: Int = 0,
        src: MTLBuffer,
        srcOffset: Int = 0,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.addInplaceF32PSO)
        enc.setBuffer(dst, offset: dstOffset, index: 0)
        enc.setBuffer(src, offset: srcOffset, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchSharedScaleAddInplaceF32(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        dst: MTLBuffer,
        sharedDown: MTLBuffer,
        logit: MTLBuffer,
        logitOffset: Int = 0,
        count: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedScaleAddInplaceF32PSO)
        enc.setBuffer(dst, offset: 0, index: 0)
        enc.setBuffer(sharedDown, offset: 0, index: 1)
        enc.setBuffer(logit, offset: logitOffset, index: 2)
        enc.setBytes(&nU, length: 4, index: 3)
        enc.dispatchThreads(
            MTLSize(width: count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(max(1, count), 256), height: 1, depth: 1)
        )
    }

    public static func dispatchArgmaxRowsPair(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        logits: MTLBuffer,
        outPairs: MTLBuffer,
        shardVocabSize V: Int,
        idOffset: Int,
        batchSize B: Int
    ) {
        var vU = UInt32(V)
        var offU = UInt32(idOffset)
        enc.setComputePipelineState(context.argmaxRowsPairPSO)
        enc.setBuffer(logits, offset: 0, index: 0)
        enc.setBuffer(outPairs, offset: 0, index: 1)
        enc.setBytes(&vU, length: 4, index: 2)
        enc.setBytes(&offU, length: 4, index: 3)
        enc.dispatchThreadgroups(
            MTLSize(width: B, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchHCUpAndReadMixQ8(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        tiles: MTLBuffer,
        x: MTLBuffer,
        normalized: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int = 2560,
        streams: Int = 4,
        lowRank K: Int = 320
    ) {
        var dU = UInt32(D)
        var sU = UInt32(streams)
        var kU = UInt32(K)
        enc.setComputePipelineState(context.hcUpAndReadMixQ8K64PSO)
        enc.setBuffer(tiles, offset: 0, index: 0)
        enc.setBuffer(x, offset: 0, index: 1)
        enc.setBuffer(normalized, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setBytes(&dU, length: 4, index: 4)
        enc.setBytes(&sU, length: 4, index: 5)
        enc.setBytes(&kU, length: 4, index: 6)
        enc.dispatchThreadgroups(
            MTLSize(width: (D + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchWriteU64Ticket(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        ticketBuffer: MTLBuffer,
        offset: Int = 0,
        ticket: UInt64
    ) {
        var val = ticket
        enc.setComputePipelineState(context.writeU64TicketPSO)
        enc.setBuffer(ticketBuffer, offset: offset, index: 0)
        enc.setBytes(&val, length: 8, index: 1)
        enc.dispatchThreads(
            MTLSize(width: 1, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
        )
    }

    public static func dispatchGDNConvAndPrepDecode(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        x: MTLBuffer,
        xOffset: Int = 0,
        state: MTLBuffer,
        weightBF16: MTLBuffer,
        convOut: MTLBuffer,
        a: MTLBuffer,
        aOffset: Int = 0,
        b: MTLBuffer,
        bOffset: Int = 0,
        aLogBF16: MTLBuffer,
        dtBiasBF16: MTLBuffer,
        decay: MTLBuffer,
        beta: MTLBuffer,
        channels: Int,
        keyHeads: Int,
        valueHeads: Int
    ) {
        var cU = UInt32(channels)
        var kU = UInt32(keyHeads)
        var vU = UInt32(valueHeads)
        enc.setComputePipelineState(context.gdnConvAndPrepDecodePSO)
        enc.setBuffer(x, offset: xOffset, index: 0)
        enc.setBuffer(state, offset: 0, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(convOut, offset: 0, index: 3)
        enc.setBuffer(a, offset: aOffset, index: 4)
        enc.setBuffer(b, offset: bOffset, index: 5)
        enc.setBuffer(aLogBF16, offset: 0, index: 6)
        enc.setBuffer(dtBiasBF16, offset: 0, index: 7)
        enc.setBuffer(decay, offset: 0, index: 8)
        enc.setBuffer(beta, offset: 0, index: 9)
        enc.setBytes(&cU, length: 4, index: 10)
        enc.setBytes(&kU, length: 4, index: 11)
        enc.setBytes(&vU, length: 4, index: 12)
        enc.dispatchThreadgroups(
            MTLSize(width: (channels + 127) / 128, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchPLEExactDecodeFP16(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        wide: MTLBuffer,
        pleOut: MTLBuffer,
        normKeyBF16: MTLBuffer,
        normQueryBF16: MTLBuffer,
        normConvBF16: MTLBuffer,
        convWeightBF16: MTLBuffer,
        history: MTLBuffer,
        nextHistory: MTLBuffer,
        hiddenDim D: Int = 2560,
        streams S: Int = 4
    ) {
        var dU = UInt32(D)
        var sU = UInt32(S)
        enc.setComputePipelineState(context.pleExactDecodeFP16PSO)
        enc.setBuffer(wide, offset: 0, index: 0)
        enc.setBuffer(pleOut, offset: 0, index: 1)
        enc.setBuffer(normKeyBF16, offset: 0, index: 2)
        enc.setBuffer(normQueryBF16, offset: 0, index: 3)
        enc.setBuffer(normConvBF16, offset: 0, index: 4)
        enc.setBuffer(convWeightBF16, offset: 0, index: 5)
        enc.setBuffer(history, offset: 0, index: 6)
        enc.setBuffer(nextHistory, offset: 0, index: 7)
        enc.setBytes(&dU, length: 4, index: 8)
        enc.setBytes(&sU, length: 4, index: 9)
        enc.dispatchThreadgroups(
            MTLSize(width: S, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchHCSpecLookaheadRMSNorm(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        wide: MTLBuffer,
        partial: MTLBuffer,
        logits: MTLBuffer,
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int = 2560,
        streams S: Int = 4,
        eps: Float = 1e-6,
        alpha: Float
    ) {
        var dU = UInt32(D)
        var sU = UInt32(S)
        var epsF = eps
        var alphaF = alpha
        enc.setComputePipelineState(context.hcSpecLookaheadRMSNormPSO)
        enc.setBuffer(wide, offset: 0, index: 0)
        enc.setBuffer(partial, offset: 0, index: 1)
        enc.setBuffer(logits, offset: 0, index: 2)
        enc.setBuffer(gammaBF16, offset: 0, index: 3)
        enc.setBuffer(out, offset: 0, index: 4)
        enc.setBytes(&dU, length: 4, index: 5)
        enc.setBytes(&sU, length: 4, index: 6)
        enc.setBytes(&epsF, length: 4, index: 7)
        enc.setBytes(&alphaF, length: 4, index: 8)
        enc.dispatchThreadgroups(
            MTLSize(width: S, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchMoEPartialEstimateForSpec(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        descriptors: MTLBuffer,
        descriptorsOffset: Int = 0,
        perSlotOut: MTLBuffer,
        sharedDown: MTLBuffer,
        estOut: MTLBuffer,
        numResBuf: MTLBuffer,
        numResOffset: Int = 0,
        hitPartialOut: MTLBuffer,
        outDim: Int = 2560
    ) {
        var dimU = UInt32(outDim)
        enc.setComputePipelineState(context.moePartialEstimateForSpecPSO)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 0)
        enc.setBuffer(perSlotOut, offset: 0, index: 1)
        enc.setBuffer(sharedDown, offset: 0, index: 2)
        enc.setBuffer(estOut, offset: 0, index: 3)
        enc.setBuffer(numResBuf, offset: numResOffset, index: 4)
        enc.setBuffer(hitPartialOut, offset: 0, index: 5)
        enc.setBytes(&dimU, length: 4, index: 6)
        enc.dispatchThreads(
            MTLSize(width: outDim, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, max(1, outDim)), height: 1, depth: 1)
        )
    }

    /// Indirect-dispatch Hit-path Fused10 MoE (`numSlots == 10`) using `dispatchThreadgroups(indirectBuffer:)`.
    /// When `indirectBuf` holds `(0, 0, 0)` (on a Miss layer), AGX skips both dispatches in ~0 ns!
    public static func dispatchFusedSlicedMoEIndirect(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        slab: MTLBuffer,
        descriptors: MTLBuffer,
        descriptorsOffset: Int,
        numSlotsBuf: MTLBuffer,
        numSlotsOffset: Int,
        indirectBuf: MTLBuffer,
        gateUpIndirectOffset: Int,
        downIndirectOffset: Int,
        x: MTLBuffer,
        hidden: MTLBuffer,
        outVec: MTLBuffer,
        hiddenDim K: Int = 2560,
        planarQ4: Bool
    ) {
        var slotsMaxU: UInt32 = 10
        var kU = UInt32(K)
        let use4RowSXH = K <= 2560 && (planarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = !use4RowSXH && (planarQ4 || MetalContext.useMoE2Row)
        let gateUpPSO: MTLComputePipelineState =
            planarQ4
            ? (use4RowSXH ? context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO : context.moeFusedGateUpSwiGLU2RowPlanarPSO)
            : (use4RowSXH
                ? context.moeFusedGateUpSwiGLU4RowSXHPSO
                : (use2Row ? context.moeFusedGateUpSwiGLU2RowPSO : context.moeFusedGateUpSwiGLUPSO))
        enc.setComputePipelineState(gateUpPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsMaxU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: gateUpIndirectOffset,
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        let downPSO = planarQ4 ? context.moeFusedDownAccumPlanarDynPSO : context.moeFusedDownAccumDynPSO
        enc.setComputePipelineState(downPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(outVec, offset: 0, index: 3)
        enc.setBuffer(numSlotsBuf, offset: numSlotsOffset, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: downIndirectOffset,
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    /// Indirect-dispatch Per-Slot Q4 MoE (`Wave 1` resident or `Wave 2` missing experts) for Mega-CB decode.
    /// `tg_id.y < gridHeight` bounds active slots automatically when `slotsMaxU = 10`!
    public static func dispatchPerSlotSlicedMoEQ4Indirect(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        slab: MTLBuffer,
        descriptors: MTLBuffer,
        descriptorsOffset: Int,
        indirectBuf: MTLBuffer,
        gateUpIndirectOffset: Int,
        downIndirectOffset: Int,
        x: MTLBuffer,
        hidden: MTLBuffer,
        perSlotOut: MTLBuffer,
        hiddenDim K: Int = 2560,
        planarQ4: Bool
    ) {
        var slotsMaxU: UInt32 = 10
        var kU = UInt32(K)
        let use4RowSXH = K <= 2560 && (planarQ4 ? MetalContext.usePlanarMoE4RowSXH : MetalContext.useMoE4RowSXH)
        let use2Row = !use4RowSXH && (planarQ4 || MetalContext.useMoE2Row)
        enc.setComputePipelineState(
            planarQ4
                ? (use4RowSXH ? context.moeFusedGateUpSwiGLU4RowSXHPlanarPSO : context.moeFusedGateUpSwiGLU2RowPlanarPSO)
                : (use4RowSXH
                    ? context.moeFusedGateUpSwiGLU4RowSXHPSO
                    : (use2Row ? context.moeFusedGateUpSwiGLU2RowPSO : context.moeFusedGateUpSwiGLUPSO))
        )
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsMaxU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: gateUpIndirectOffset,
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        let usePerSlotSRAM = planarQ4 ? MetalContext.usePlanarMoESRAM : MetalContext.useMoEDownSRAM
        enc.setComputePipelineState(
            planarQ4
                ? (usePerSlotSRAM ? context.moePerSlotDownQ4PlanarSRAMPSO : context.moePerSlotDownQ4PlanarPSO)
                : (usePerSlotSRAM ? context.moePerSlotDownQ4SRAMPSO : context.moePerSlotDownQ4PSO)
        )
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: descriptorsOffset, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(perSlotOut, offset: 0, index: 3)
        enc.setBytes(&slotsMaxU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: downIndirectOffset,
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
    }

    public static func dispatchCanonicalMoEReduceSharedIndirect(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        perSlotOut: MTLBuffer,
        sharedDown: MTLBuffer,
        outVec: MTLBuffer,
        weightsBuf: MTLBuffer,
        weightsOffset: Int,
        slotsBuf: MTLBuffer,
        slotsOffset: Int,
        indirectBuf: MTLBuffer,
        indirectOffset: Int,
        outDim: Int = 2560
    ) {
        var dimU = UInt32(outDim)
        enc.setComputePipelineState(context.moeCanonicalReduceSharedDynPSO)
        enc.setBuffer(perSlotOut, offset: 0, index: 0)
        enc.setBuffer(sharedDown, offset: 0, index: 1)
        enc.setBuffer(outVec, offset: 0, index: 2)
        enc.setBuffer(weightsBuf, offset: weightsOffset, index: 3)
        enc.setBuffer(slotsBuf, offset: slotsOffset, index: 4)
        enc.setBytes(&dimU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: indirectOffset,
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

    public static func dispatchAddInplaceF32Indirect(
        context: MetalContext,
        encoder enc: MTLComputeCommandEncoder,
        dst: MTLBuffer,
        src: MTLBuffer,
        count: Int,
        indirectBuf: MTLBuffer,
        indirectOffset: Int
    ) {
        var nU = UInt32(count)
        enc.setComputePipelineState(context.addInplaceF32PSO)
        enc.setBuffer(dst, offset: 0, index: 0)
        enc.setBuffer(src, offset: 0, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        enc.dispatchThreadgroups(
            indirectBuffer: indirectBuf,
            indirectBufferOffset: indirectOffset,
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
    }

}
