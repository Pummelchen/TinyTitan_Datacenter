import Foundation
import Metal

extension MetalOps {
    public static func encodeInlineQ8GEMM(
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
        tokenCount N: Int
    ) throws {
        guard M > 0, M <= Int(UInt32.max), K > 0, K % 64 == 0, K <= Int(UInt32.max),
            N > 0, N <= Int(UInt32.max)
        else { throw MetalBackendError.invalidShape("Q8 GEMM dimensions") }
        let tileBytes = try PrefillValidation.product(M, K / 64, 68, label: "Q8 GEMM tiles")
        let inputBytes = try PrefillValidation.product(N, K, 4, label: "Q8 GEMM input")
        let outputBytes = try PrefillValidation.product(N, M, 4, label: "Q8 GEMM output")
        try PrefillValidation.buffer(tiles, offset: tilesOffset, byteCount: tileBytes, alignment: 4, label: "Q8 GEMM tiles")
        try PrefillValidation.buffer(x, offset: xOffset, byteCount: inputBytes, alignment: 16, label: "Q8 GEMM input")
        try PrefillValidation.buffer(y, offset: yOffset, byteCount: outputBytes, alignment: 4, label: "Q8 GEMM output")

        guard let encoder = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var rows = UInt32(M)
        var columns = UInt32(K)
        var tokens = UInt32(N)
        if N > 4 {
            encoder.setComputePipelineState(context.gemmQ8InlineB16PSO)
            encoder.setBuffer(tiles, offset: tilesOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rows, length: 4, index: 3)
            encoder.setBytes(&columns, length: 4, index: 4)
            encoder.setBytes(&tokens, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 3) / 4, height: (N + 7) / 8, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        } else {
            encoder.setComputePipelineState(context.gemmQ8InlinePSO)
            encoder.setBuffer(tiles, offset: tilesOffset, index: 0)
            encoder.setBuffer(x, offset: xOffset, index: 1)
            encoder.setBuffer(y, offset: yOffset, index: 2)
            encoder.setBytes(&rows, length: 4, index: 3)
            encoder.setBytes(&columns, length: 4, index: 4)
            encoder.setBytes(&tokens, length: 4, index: 5)
            encoder.dispatchThreadgroups(
                MTLSize(width: (M + 7) / 8, height: (N + 3) / 4, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }
        encoder.endEncoding()
    }

    public static func encodeBF16GEMM(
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
        tokenCount N: Int
    ) throws {
        guard M > 0, M <= Int(UInt32.max), K > 0, K % 4 == 0, K <= Int(UInt32.max),
            N > 0, N <= Int(UInt32.max)
        else { throw MetalBackendError.invalidShape("BF16 GEMM dimensions") }
        let weightBytes = try PrefillValidation.product(M, K, 2, label: "BF16 GEMM weights")
        let inputBytes = try PrefillValidation.product(N, K, 4, label: "BF16 GEMM input")
        let outputBytes = try PrefillValidation.product(N, M, 4, label: "BF16 GEMM output")
        try PrefillValidation.buffer(weights, offset: weightsOffset, byteCount: weightBytes, alignment: 4, label: "BF16 GEMM weights")
        try PrefillValidation.buffer(x, offset: xOffset, byteCount: inputBytes, alignment: 16, label: "BF16 GEMM input")
        try PrefillValidation.buffer(y, offset: yOffset, byteCount: outputBytes, alignment: 4, label: "BF16 GEMM output")

        guard let encoder = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var rows = UInt32(M)
        var columns = UInt32(K)
        var tokens = UInt32(N)
        encoder.setComputePipelineState(context.gemmBF16PSO)
        encoder.setBuffer(weights, offset: weightsOffset, index: 0)
        encoder.setBuffer(x, offset: xOffset, index: 1)
        encoder.setBuffer(y, offset: yOffset, index: 2)
        encoder.setBytes(&rows, length: 4, index: 3)
        encoder.setBytes(&columns, length: 4, index: 4)
        encoder.setBytes(&tokens, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: (M + 3) / 4, height: (N + 7) / 8, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }
}

extension MetalOps {
    public static func encodeSlicedQ4ExpertBatch(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        slab: MTLBuffer,
        slabOffset: Int = 0,
        batch: PrefillExpertBatchBuffers,
        x: MTLBuffer,
        xOffset: Int = 0,
        out: MTLBuffer,
        outOffset: Int = 0,
        hiddenDim K: Int,
        planarQ4: Bool = false
    ) throws {
        let plan = batch.plan
        guard slabOffset >= 0, slabOffset % 4 == 0 else {
            throw MetalBackendError.invalidShape("Q4 slab offset")
        }
        guard K > 0, K % 64 == 0, K <= Int(UInt32.max) else {
            throw MetalBackendError.invalidShape("Q4 expert batch hidden dimension")
        }
        let inputBytes = try PrefillValidation.product(plan.tokenCount, K, 4, label: "Q4 expert input")
        let outputBytes = try PrefillValidation.product(plan.tokenCount, K, 4, label: "Q4 expert output")
        let hiddenBytes = try PrefillValidation.product(plan.hiddenElementCount, 4, label: "Q4 expert hidden")
        try PrefillValidation.buffer(x, offset: xOffset, byteCount: inputBytes, alignment: 16, label: "Q4 expert input")
        try PrefillValidation.buffer(out, offset: outOffset, byteCount: outputBytes, alignment: 4, label: "Q4 expert output")
        try PrefillValidation.buffer(batch.hidden, offset: 0, byteCount: hiddenBytes, alignment: 4, label: "Q4 expert hidden")
        try PrefillValidation.buffer(batch.slices, offset: 0, byteCount: plan.slices.count * 24, alignment: 4, label: "Q4 slices")
        try PrefillValidation.buffer(
            batch.expertHitOffsets, offset: 0, byteCount: plan.expertHitOffsets.count * 4, alignment: 4, label: "Q4 expert offsets")
        try PrefillValidation.buffer(batch.hits, offset: 0, byteCount: plan.hits.count * 16, alignment: 4, label: "Q4 hits")
        try PrefillValidation.buffer(
            batch.tokenRouteOffsets, offset: 0, byteCount: plan.tokenRouteOffsets.count * 4, alignment: 4, label: "Q4 token offsets")
        try PrefillValidation.buffer(
            batch.tokenRoutes, offset: 0, byteCount: plan.tokenRoutes.count * 16, alignment: 4, label: "Q4 token routes")

        for descriptor in plan.slices {
            let gateUpOffset = try PrefillValidation.offset(slabOffset, descriptor.gateUpByteOffset, label: "Q4 gate/up offset")
            if planarQ4 {
                let nt = 2 * Int(descriptor.channelCount) * (K / 64) + K * (Int(descriptor.channelCount) / 64)
                let totalPlanarBytes = try PrefillValidation.product(nt, 36, label: "Q4 planar slab")
                try PrefillValidation.buffer(slab, offset: gateUpOffset, byteCount: totalPlanarBytes, alignment: 4, label: "Q4 planar slab")
            } else {
                let gateUpBytes = try PrefillValidation.product(
                    Int(descriptor.channelCount), 2, K / 64, 36, label: "Q4 gate/up slab"
                )
                let downBytes = try PrefillValidation.product(
                    K, Int(descriptor.channelCount) / 64, 36, label: "Q4 down slab"
                )
                let downOffset = try PrefillValidation.offset(slabOffset, descriptor.downByteOffset, label: "Q4 down offset")
                try PrefillValidation.buffer(slab, offset: gateUpOffset, byteCount: gateUpBytes, alignment: 4, label: "Q4 gate/up slab")
                try PrefillValidation.buffer(slab, offset: downOffset, byteCount: downBytes, alignment: 4, label: "Q4 down slab")
            }
        }

        guard let encoder = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var columns = UInt32(K)
        if !plan.slices.isEmpty {
            encoder.setComputePipelineState(planarQ4 ? context.prefillQ4GateUpPlanarPSO : context.prefillQ4GateUpPSO)
            encoder.setBuffer(slab, offset: slabOffset, index: 0)
            encoder.setBuffer(batch.slices, offset: 0, index: 1)
            encoder.setBuffer(x, offset: xOffset, index: 2)
            encoder.setBuffer(batch.hidden, offset: 0, index: 3)
            encoder.setBuffer(batch.expertHitOffsets, offset: 0, index: 4)
            encoder.setBuffer(batch.hits, offset: 0, index: 5)
            encoder.setBytes(&columns, length: 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (plan.maxChannelCount + 3) / 4, height: plan.slices.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )
        }

        if plan.tokenCount >= 4 && !plan.slices.isEmpty {
            encoder.setComputePipelineState(planarQ4 ? context.prefillQ4DownByExpertPlanarPSO : context.prefillQ4DownByExpertPSO)
            encoder.setBuffer(slab, offset: slabOffset, index: 0)
            encoder.setBuffer(batch.slices, offset: 0, index: 1)
            encoder.setBuffer(batch.hidden, offset: 0, index: 2)
            encoder.setBuffer(batch.hitOut, offset: 0, index: 3)
            encoder.setBuffer(batch.expertHitOffsets, offset: 0, index: 4)
            encoder.setBuffer(batch.hits, offset: 0, index: 5)
            encoder.setBytes(&columns, length: 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (K + 3) / 4, height: plan.slices.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
            )

            encoder.setComputePipelineState(context.prefillQ4DownReducePSO)
            encoder.setBuffer(batch.hitOut, offset: 0, index: 0)
            encoder.setBuffer(out, offset: outOffset, index: 1)
            encoder.setBuffer(batch.tokenRouteOffsets, offset: 0, index: 2)
            encoder.setBuffer(batch.tokenRoutes, offset: 0, index: 3)
            encoder.setBytes(&columns, length: 4, index: 4)
            encoder.dispatchThreads(
                MTLSize(width: K, height: plan.tokenCount, depth: 1),
                threadsPerThreadgroup: MTLSize(width: min(256, max(1, K)), height: 1, depth: 1)
            )
            encoder.endEncoding()
            return
        }

        encoder.setComputePipelineState(planarQ4 ? context.prefillQ4DownPlanarPSO : context.prefillQ4DownPSO)
        encoder.setBuffer(slab, offset: slabOffset, index: 0)
        encoder.setBuffer(batch.slices, offset: 0, index: 1)
        encoder.setBuffer(batch.hidden, offset: 0, index: 2)
        encoder.setBuffer(out, offset: outOffset, index: 3)
        encoder.setBuffer(batch.tokenRouteOffsets, offset: 0, index: 4)
        encoder.setBuffer(batch.tokenRoutes, offset: 0, index: 5)
        encoder.setBytes(&columns, length: 4, index: 6)
        encoder.dispatchThreadgroups(
            MTLSize(width: (K + 3) / 4, height: plan.tokenCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        encoder.endEncoding()
    }
}

enum PrefillValidation {
    static func sum(_ a: Int, _ b: Int, label: String) throws -> Int {
        let result = a.addingReportingOverflow(b)
        guard !result.overflow else { throw MetalBackendError.invalidShape("\(label) overflow") }
        return result.partialValue
    }

    static func offset(_ base: Int, _ relative: UInt64, label: String) throws -> Int {
        guard relative <= UInt64(Int.max) else { throw MetalBackendError.invalidShape("\(label) overflow") }
        return try sum(base, Int(relative), label: label)
    }

    static func product(_ values: Int..., label: String) throws -> Int {
        var result = 1
        for value in values {
            let product = result.multipliedReportingOverflow(by: value)
            guard !product.overflow else { throw MetalBackendError.invalidShape("\(label) overflow") }
            result = product.partialValue
        }
        return result
    }

    static func buffer(
        _ buffer: MTLBuffer,
        offset: Int,
        byteCount: Int,
        alignment: Int,
        label: String
    ) throws {
        guard offset >= 0, offset % alignment == 0, byteCount >= 0,
            offset <= buffer.length, byteCount <= buffer.length - offset
        else { throw MetalBackendError.invalidShape("\(label) buffer range") }
    }
}
