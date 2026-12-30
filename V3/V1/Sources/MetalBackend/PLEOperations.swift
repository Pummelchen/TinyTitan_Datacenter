import Foundation
import Metal
import os

/// Per-rank PLE 9-row causal convolution state.
///
/// Confinement & synchronization contract:
/// - In production decode, a single rank thread mutates `PLEConvolutionState` only after prior GPU
///   work consuming `history`/`nextHistory` has completed.
/// - `lock` serializes `reset()`, `append(_:)`, and `advance()` so CPU state inspection/rollback
///   cannot race buffer-index flips.
public final class PLEConvolutionState {
    public static let historyRows = 9
    public static let kernelSize = 4
    public static let dilation = 3

    public let channels: Int
    private var buffers: [MTLBuffer]
    private var index = 0
    private var lock = os_unfair_lock()

    public var history: MTLBuffer {
        os_unfair_lock_lock(&lock)
        let b = buffers[index]
        os_unfair_lock_unlock(&lock)
        return b
    }

    public var nextHistory: MTLBuffer {
        os_unfair_lock_lock(&lock)
        let b = buffers[1 - index]
        os_unfair_lock_unlock(&lock)
        return b
    }

    public init(context: MetalContext, channels: Int = 4 * 2560) throws {
        precondition(channels > 0)
        self.channels = channels
        buffers = try (0..<2).map { _ in
            try context.makeSharedBuffer(byteCount: Self.historyRows * channels * MemoryLayout<Float>.stride)
        }
        reset()
    }

    public func reset() {
        os_unfair_lock_lock(&lock)
        for buffer in buffers { memset(buffer.contents(), 0, buffer.length) }
        index = 0
        os_unfair_lock_unlock(&lock)
    }

    public func append(_ normalized: [Float16]) {
        precondition(normalized.count == channels)
        os_unfair_lock_lock(&lock)
        let curBuf = buffers[index]
        let nextBuf = buffers[1 - index]
        let pointer = nextBuf.contents().bindMemory(to: Float.self, capacity: Self.historyRows * channels)
        let previous = curBuf.contents().bindMemory(to: Float.self, capacity: Self.historyRows * channels)
        for row in 0..<(Self.historyRows - 1) {
            for channel in 0..<channels { pointer[row * channels + channel] = previous[(row + 1) * channels + channel] }
        }
        for channel in 0..<channels { pointer[(Self.historyRows - 1) * channels + channel] = Float(normalized[channel]) }
        index = 1 - index
        os_unfair_lock_unlock(&lock)
    }

    public func advance() {
        os_unfair_lock_lock(&lock)
        index = 1 - index
        os_unfair_lock_unlock(&lock)
    }
}

extension MetalOps {
    /// Standalone reference PLE encoder (used by `PLEKernelTests`).
    /// Allocates transient scratch buffers with `pinResident: false` so repeated invocations
    /// never leak permanent allocations into `MetalContext.residencySet`.
    public static func encodePLEBlock(
        context: MetalContext,
        commandBuffer: MTLCommandBuffer,
        gatheredFP16: MTLBuffer,
        keyProjectionTiles: MTLBuffer,
        valueProjectionTiles: MTLBuffer,
        normKeyBF16: MTLBuffer,
        normQueryBF16: MTLBuffer,
        normConvBF16: MTLBuffer,
        convWeightBF16: MTLBuffer,
        wide: MTLBuffer,
        state: PLEConvolutionState,
        hiddenDim D: Int = 2560,
        streamCount S: Int = 4,
        eps: Float = 1e-6
    ) throws {
        let embeddingDim = 16 * 160
        let channels = S * D
        precondition(S == 4 && state.channels == channels)
        let embedding = try context.makeSharedBuffer(byteCount: embeddingDim * 4, pinResident: false, allowHeap: false)
        let key = try context.makeSharedBuffer(byteCount: channels * 4, pinResident: false, allowHeap: false)
        let value = try context.makeSharedBuffer(byteCount: D * 4, pinResident: false, allowHeap: false)
        let keyNormed = try context.makeSharedBuffer(byteCount: channels * 4, pinResident: false, allowHeap: false)
        let queryNormed = try context.makeSharedBuffer(byteCount: channels * 4, pinResident: false, allowHeap: false)
        let gated = try context.makeSharedBuffer(byteCount: channels * 4, pinResident: false, allowHeap: false)
        let normalized = try context.makeSharedBuffer(byteCount: channels * 4, pinResident: false, allowHeap: false)

        guard let convert = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var embedCount = UInt32(embeddingDim)
        convert.setComputePipelineState(context.pleFP16ToFloatPSO)
        convert.setBuffer(gatheredFP16, offset: 0, index: 0)
        convert.setBuffer(embedding, offset: 0, index: 1)
        convert.setBytes(&embedCount, length: 4, index: 2)
        convert.dispatchThreads(
            MTLSize(width: embeddingDim, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        convert.endEncoding()

        try encodeInlineQ8GEMV(
            context: context, commandBuffer: commandBuffer,
            tiles: keyProjectionTiles, x: embedding, y: key,
            rows: channels, cols: embeddingDim
        )
        try encodeInlineQ8GEMV(
            context: context, commandBuffer: commandBuffer,
            tiles: valueProjectionTiles, x: embedding, y: value,
            rows: D, cols: embeddingDim
        )
        try encodeHCGroupedRMSNorm(
            context: context, commandBuffer: commandBuffer,
            wide: key, gammaBF16: normKeyBF16, out: keyNormed,
            hiddenDim: D, eps: eps
        )
        try encodeHCGroupedRMSNorm(
            context: context, commandBuffer: commandBuffer,
            wide: wide, gammaBF16: normQueryBF16, out: queryNormed,
            hiddenDim: D, eps: eps
        )

        guard let gateEncoder = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var dimU = UInt32(D)
        var streamsU = UInt32(S)
        gateEncoder.setComputePipelineState(context.pleGateValuePSO)
        gateEncoder.setBuffer(keyNormed, offset: 0, index: 0)
        gateEncoder.setBuffer(queryNormed, offset: 0, index: 1)
        gateEncoder.setBuffer(value, offset: 0, index: 2)
        gateEncoder.setBuffer(gated, offset: 0, index: 3)
        gateEncoder.setBytes(&dimU, length: 4, index: 4)
        gateEncoder.setBytes(&streamsU, length: 4, index: 5)
        gateEncoder.dispatchThreads(
            MTLSize(width: S, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: S, height: 1, depth: 1)
        )
        gateEncoder.endEncoding()

        try encodeHCGroupedRMSNorm(
            context: context, commandBuffer: commandBuffer,
            wide: gated, gammaBF16: normConvBF16, out: normalized,
            hiddenDim: D, eps: eps
        )
        guard let convEncoder = context.makeDecodeComputeEncoder(commandBuffer) else {
            throw MetalBackendError.encoderCreationFailed
        }
        var channelsU = UInt32(channels)
        convEncoder.setComputePipelineState(context.pleConvResidualPSO)
        convEncoder.setBuffer(state.history, offset: 0, index: 0)
        convEncoder.setBuffer(normalized, offset: 0, index: 1)
        convEncoder.setBuffer(gated, offset: 0, index: 2)
        convEncoder.setBuffer(convWeightBF16, offset: 0, index: 3)
        convEncoder.setBuffer(wide, offset: 0, index: 4)
        convEncoder.setBuffer(state.nextHistory, offset: 0, index: 5)
        convEncoder.setBytes(&channelsU, length: 4, index: 6)
        convEncoder.dispatchThreads(
            MTLSize(width: channels, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
        )
        convEncoder.endEncoding()
        state.advance()
    }
}
