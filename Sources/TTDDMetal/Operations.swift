import Foundation
import Metal

/// Descriptor matching `FusedSliceDesc` in `TTDDMetalShaders` (32 bytes, 8-byte aligned).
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
public enum TTDDMetalOps {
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
        hiddenDim K: Int = 2560
    ) throws {
        precondition(K % 64 == 0)
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var slotsU = UInt32(numSlots)
        var kU = UInt32(K)

        // Pass 1: Fused gate+up+SwiGLU across all active slots in one 2D grid
        enc.setComputePipelineState(context.moeFusedGateUpSwiGLUPSO)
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
        enc.setComputePipelineState(context.moeFusedDownAccumPSO)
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
        eps: Float = 1e-6
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var hvU = UInt32(vHeads)
        var dvU = UInt32(headDim)
        var epsF = eps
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
        gammaBF16: MTLBuffer,
        out: MTLBuffer,
        hiddenDim D: Int = 2560,
        eps: Float = 1e-6
    ) throws {
        guard let enc = commandBuffer.makeComputeCommandEncoder() else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dU = UInt32(D)
        var epsF = eps
        enc.setComputePipelineState(context.hcGroupedRMSNormPSO)
        enc.setBuffer(wide, offset: 0, index: 0)
        enc.setBuffer(gammaBF16, offset: 0, index: 1)
        enc.setBuffer(out, offset: 0, index: 2)
        enc.setBytes(&dU, length: 4, index: 3)
        enc.setBytes(&epsF, length: 4, index: 4)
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
}
