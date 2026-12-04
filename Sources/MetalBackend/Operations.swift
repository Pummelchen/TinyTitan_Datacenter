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
        routingWeight: Float
    ) {
        self.gateUpByteOffset = gateUpByteOffset
        self.downByteOffset = downByteOffset
        self.channelCount = channelCount
        self.hiddenOffset = hiddenOffset
        self.routingWeight = routingWeight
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
        cols K: Int
    ) throws {
        precondition(K % 64 == 0, "K must be a multiple of 64")
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var mU = UInt32(M)
        var kU = UInt32(K)
        enc.setComputePipelineState(context.gemvQ8InlinePSO)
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
        expertBits: Int = 4
    ) throws {
        precondition(K % 64 == 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var slotsU = UInt32(numSlots)
        var kU = UInt32(K)

        // Pass 1: Fused gate+up+SwiGLU across all active slots in one 2D grid
        let gateUpPSO: MTLComputePipelineState = switch expertBits {
        case 2: context.moeFusedGateUpSwiGLUQ2PSO
        case 3: context.moeFusedGateUpSwiGLUQ3PSO
        default: context.moeFusedGateUpSwiGLUPSO
        }
        enc.setComputePipelineState(gateUpPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: 0, index: 1)
        enc.setBuffer(x, offset: 0, index: 2)
        enc.setBuffer(hidden, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (maxChannelCount + 3) / 4, height: numSlots, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )

        // Pass 2: Fused down_proj + canonical top-k weighted accumulation
        let downPSO: MTLComputePipelineState = switch expertBits {
        case 2: context.moeFusedDownAccumQ2PSO
        case 3: context.moeFusedDownAccumQ3PSO
        default: context.moeFusedDownAccumPSO
        }
        enc.setComputePipelineState(downPSO)
        enc.setBuffer(slab, offset: 0, index: 0)
        enc.setBuffer(descriptors, offset: 0, index: 1)
        enc.setBuffer(hidden, offset: 0, index: 2)
        enc.setBuffer(outVec, offset: 0, index: 3)
        enc.setBytes(&slotsU, length: 4, index: 4)
        enc.setBytes(&kU, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (K + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNPerHeadNorm(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        y: MTLBuffer,
        z: MTLBuffer,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        vHeads: Int = 12,
        headDim: Int = 128,
        eps: Float = 1e-6,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hvU = UInt32(vHeads)
        var dvU = UInt32(headDim)
        var epsF = eps
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setBytes(&roundFlag, length: 4, index: 7)
        enc.setComputePipelineState(context.gdnGatedNormPSO)
        enc.setBuffer(y, offset: 0, index: 0)
        enc.setBuffer(z, offset: 0, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        state: MTLBuffer,
        weightBF16: MTLBuffer,
        out: MTLBuffer,
        channels: Int,
        roundToFP16: Bool = false
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var cU = UInt32(channels)
        var roundFlag: UInt32 = roundToFP16 ? 1 : 0
        enc.setBytes(&roundFlag, length: 4, index: 5)
        enc.setComputePipelineState(context.gdnConvDecodePSO)
        enc.setBuffer(x, offset: 0, index: 0)
        enc.setBuffer(state, offset: 0, index: 1)
        enc.setBuffer(weightBF16, offset: 0, index: 2)
        enc.setBuffer(out, offset: 0, index: 3)
        enc.setBytes(&cU, length: 4, index: 4)
        enc.dispatchThreads(
            MTLSize(width: channels, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(256, channels), height: 1, depth: 1)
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
        beta: MTLBuffer,
        state: MTLBuffer,
        y: MTLBuffer,
        localHeads H: Int,
        keyDim Dk: Int = 128,
        valueDim Dv: Int = 128,
        qkRepeat: Int = 1
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hU = UInt32(H)
        var dkU = UInt32(Dk)
        var dvU = UInt32(Dv)
        var repU = UInt32(qkRepeat)
        enc.setComputePipelineState(context.gdnDeltaDecodePSO)
        enc.setBuffer(q, offset: qOffset, index: 0)
        enc.setBuffer(k, offset: kOffset, index: 1)
        enc.setBuffer(v, offset: vOffset, index: 2)
        enc.setBuffer(decay, offset: 0, index: 3)
        enc.setBuffer(beta, offset: 0, index: 4)
        enc.setBuffer(state, offset: 0, index: 5)
        enc.setBuffer(y, offset: 0, index: 6)
        enc.setBytes(&hU, length: 4, index: 7)
        enc.setBytes(&dkU, length: 4, index: 8)
        enc.setBytes(&dvU, length: 4, index: 9)
        enc.setBytes(&repU, length: 4, index: 10)
        enc.dispatchThreads(
            MTLSize(width: Dv, height: H, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(64, Dv), height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeGDNPrepQKDecayBeta(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        convOut: MTLBuffer,
        a: MTLBuffer,
        b: MTLBuffer,
        aLogBF16: MTLBuffer,
        dtBiasBF16: MTLBuffer,
        decay: MTLBuffer,
        beta: MTLBuffer,
        keyHeads: Int,
        valueHeads: Int,
        keyDim: Int
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var kU = UInt32(keyHeads)
        var vU = UInt32(valueHeads)
        var dkU = UInt32(keyDim)
        let threads = max(2 * keyHeads, valueHeads)
        enc.setComputePipelineState(context.gdnPrepQKDecayBetaPSO)
        enc.setBuffer(convOut, offset: 0, index: 0)
        enc.setBuffer(a, offset: 0, index: 1)
        enc.setBuffer(b, offset: 0, index: 2)
        enc.setBuffer(aLogBF16, offset: 0, index: 3)
        enc.setBuffer(dtBiasBF16, offset: 0, index: 4)
        enc.setBuffer(decay, offset: 0, index: 5)
        enc.setBuffer(beta, offset: 0, index: 6)
        enc.setBytes(&kU, length: 4, index: 7)
        enc.setBytes(&vU, length: 4, index: 8)
        enc.setBytes(&dkU, length: 4, index: 9)
        enc.dispatchThreads(
            MTLSize(width: threads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: min(threads, 32), height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSANormRoPEAndKV8Write(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        queryGate: MTLBuffer,
        k: MTLBuffer,
        v: MTLBuffer,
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        enc.setBuffer(queryGate, offset: 0, index: 0)
        enc.setBuffer(k, offset: 0, index: 1)
        enc.setBuffer(v, offset: 0, index: 2)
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        pooledKeys: MTLBuffer,
        rawCurrentKeys: MTLBuffer,
        qNormBF16: MTLBuffer,
        kNormBF16: MTLBuffer,
        scores: MTLBuffer,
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var finalizedU = UInt32(finalizedBlocks), rawU = UInt32(rawCount), posU = UInt32(position)
        var headsU = UInt32(H), dimU = UInt32(headDim), ratioU = UInt32(blockRatio)
        var thetaF = ropeTheta, epsF = eps
        enc.setComputePipelineState(context.qsaIndexerPooledScorePSO)
        enc.setBuffer(qIdx, offset: 0, index: 0)
        enc.setBuffer(pooledKeys, offset: 0, index: 1)
        enc.setBuffer(rawCurrentKeys, offset: 0, index: 2)
        enc.setBuffer(qNormBF16, offset: 0, index: 3)
        enc.setBuffer(kNormBF16, offset: 0, index: 4)
        enc.setBuffer(scores, offset: 0, index: 5)
        enc.setBytes(&finalizedU, length: 4, index: 6)
        enc.setBytes(&rawU, length: 4, index: 7)
        enc.setBytes(&posU, length: 4, index: 8)
        enc.setBytes(&headsU, length: 4, index: 9)
        enc.setBytes(&dimU, length: 4, index: 10)
        enc.setBytes(&ratioU, length: 4, index: 11)
        enc.setBytes(&thetaF, length: 4, index: 12)
        enc.setBytes(&epsF, length: 4, index: 13)
        enc.dispatchThreadgroups(
            MTLSize(width: finalizedBlocks + (rawCount > 0 ? 1 : 0), height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1)
        )
        enc.endEncoding()
    }

    public static func encodeQSAIndexerSelect(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        scores: MTLBuffer,
        keep: MTLBuffer,
        visibleKeys: Int,
        budget: Int = 2048,
        blockRatio: Int = 4
    ) throws {
        precondition(visibleKeys > 0 && budget > 0 && blockRatio > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var visibleU = UInt32(visibleKeys)
        var ratioU = UInt32(blockRatio)
        var widthU = UInt32(budget + blockRatio - 1)
        enc.setComputePipelineState(context.qsaIndexerSelectPSO)
        enc.setBuffer(scores, offset: 0, index: 0)
        enc.setBuffer(keep, offset: 0, index: 1)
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
        kCache: MTLBuffer,
        kScales: MTLBuffer,
        kBiases: MTLBuffer,
        vCache: MTLBuffer,
        vScales: MTLBuffer,
        vBiases: MTLBuffer,
        keep: MTLBuffer,
        out: MTLBuffer,
        numQHeads Hq: Int,
        numKVHeads Hkv: Int,
        headDim: Int,
        visibleKeys: Int
    ) throws {
        precondition(headDim > 0 && headDim <= 256 && visibleKeys > 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hqU = UInt32(Hq)
        var hkvU = UInt32(Hkv)
        var hdU = UInt32(headDim)
        var visibleU = UInt32(visibleKeys)
        enc.setComputePipelineState(context.qsaSparseAttentionDecodePSO)
        enc.setBuffer(queryGate, offset: 0, index: 0)
        enc.setBuffer(kCache, offset: 0, index: 1)
        enc.setBuffer(kScales, offset: 0, index: 2)
        enc.setBuffer(kBiases, offset: 0, index: 3)
        enc.setBuffer(vCache, offset: 0, index: 4)
        enc.setBuffer(vScales, offset: 0, index: 5)
        enc.setBuffer(vBiases, offset: 0, index: 6)
        enc.setBuffer(keep, offset: 0, index: 7)
        enc.setBuffer(out, offset: 0, index: 8)
        enc.setBytes(&hqU, length: 4, index: 9)
        enc.setBytes(&hkvU, length: 4, index: 10)
        enc.setBytes(&hdU, length: 4, index: 11)
        enc.setBytes(&visibleU, length: 4, index: 12)
        enc.dispatchThreadgroups(
            MTLSize(width: Hq, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1)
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var countU = UInt32(count)
        var invS = Float(1.0 / Double(streams))
        enc.setComputePipelineState(context.hcSiLUScaleFP16PSO)
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBytes(&countU, length: 4, index: 1)
        enc.setBytes(&invS, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(count, 64), height: 1, depth: 1))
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        enc.dispatchThreads(MTLSize(width: D, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(D, 256), height: 1, depth: 1))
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        enc.dispatchThreads(MTLSize(width: total, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(total, 256), height: 1, depth: 1))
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedSwiGLUFP16PSO)
        enc.setBuffer(gate, offset: 0, index: 0)
        enc.setBuffer(up, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&nU, length: 4, index: 3)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(count, 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeSharedScalarScale(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        data: MTLBuffer,
        logit: MTLBuffer,
        count: Int
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var nU = UInt32(count)
        enc.setComputePipelineState(context.sharedScalarScalePSO)
        enc.setBuffer(data, offset: 0, index: 0)
        enc.setBuffer(logit, offset: 0, index: 1)
        enc.setBytes(&nU, length: 4, index: 2)
        enc.dispatchThreads(MTLSize(width: count, height: 1, depth: 1), threadsPerThreadgroup: MTLSize(width: min(count, 256), height: 1, depth: 1))
        enc.endEncoding()
    }

    public static func encodeRoundFP16Inplace(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        buffer: MTLBuffer,
        count: Int
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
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
        cols K: Int
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var mU = UInt32(M)
        var kU = UInt32(K)
        enc.setComputePipelineState(context.gemvBF16PSO)
        enc.setBuffer(weights, offset: weightsOffset, index: 0)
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

}
