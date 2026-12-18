import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoSparseAttentionWeights: Sendable {
    public let wq: Data
    public let wk: Data
    public let wv: Data
    public let wo: Data

    public init(wq: Data, wk: Data, wv: Data, wo: Data) {
        self.wq = wq
        self.wk = wk
        self.wv = wv
        self.wo = wo
    }
}

public struct Mistral5NanoSparseProjection: Sendable {
    public let query: [Float]
    public let key: [Float]
    public let value: [Float]
}

public struct Mistral5NanoSparsePartial: Sendable {
    /// [4 * 256] normalized output over the local selected rows.
    public let attended: [Float]
    /// [4] log-sum-exp of the local selected scores.
    public let lse: [Float]
}

/// Sparse MQA attention over selected cached rows. `appendAndAttend` appends
/// the current BF16 K/V rows, attends the supplied selected positions, and
/// returns the local `o_proj` hidden partial.
public final class Mistral5NanoSparseAttention {
    private let context: MetalContext
    private let linear: Mistral5NanoBF16LinearKernel
    private let scorePipeline: MTLComputePipelineState
    private let softmaxPipeline: MTLComputePipelineState
    private let outputPipeline: MTLComputePipelineState
    private var keyCache = Data()
    private var valueCache = Data()
    private var tokenCount = 0

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let library: MTLLibrary
        do {
            library = try resolved.device.makeLibrary(
                source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        self.context = resolved
        self.linear = try Mistral5NanoBF16LinearKernel(context: resolved)
        self.scorePipeline = try Self.makePipeline(
            resolved.device, library, "sparse_scores")
        self.softmaxPipeline = try Self.makePipeline(
            resolved.device, library, "sparse_softmax")
        self.outputPipeline = try Self.makePipeline(
            resolved.device, library, "sparse_output")
    }

    public var cachedTokenCount: Int {
        tokenCount
    }

    public func reset() {
        keyCache = Data()
        valueCache = Data()
        tokenCount = 0
    }

    public func appendAndAttend(
        input: [Float], topKIndices: [Int],
        weights: Mistral5NanoSparseAttentionWeights
    ) throws -> [Float] {
        let projection = try project(input: input, weights: weights)
        try appendKeyValue(key: projection.key, value: projection.value)
        guard !topKIndices.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention selection is empty")
        }
        let partial = try partialAttention(
            query: projection.query, localIndices: topKIndices)
        return try applyOutputProjection(
            attended: partial.attended, weights: weights)
    }

    public func project(
        input: [Float], weights: Mistral5NanoSparseAttentionWeights
    ) throws -> Mistral5NanoSparseProjection {
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        guard input.count == hidden else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention input must be 3072")
        }
        let q = roundToBF16(try linear.gemv(
            weights: weights.wq, input: input, rows: 1024, columns: hidden))
        let k = roundToBF16(try linear.gemv(
            weights: weights.wk, input: input, rows: 256, columns: hidden))
        let v = roundToBF16(try linear.gemv(
            weights: weights.wv, input: input, rows: 256, columns: hidden))
        return Mistral5NanoSparseProjection(query: q, key: k, value: v)
    }

    public func appendKeyValue(
        key: [Float], value: [Float]
    ) throws {
        guard key.count == 256, value.count == 256 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV row must have 256 values")
        }
        let k = roundToBF16(key)
        let v = roundToBF16(value)
        appendBF16(k, to: &keyCache)
        appendBF16(v, to: &valueCache)
        tokenCount += 1
    }

    public func partialAttention(
        query: [Float], localIndices: [Int]
    ) throws -> Mistral5NanoSparsePartial {
        try partialAttention(
            query: query, localIndices: localIndices, headCount: 4)
    }

    public func partialAttention(
        query: [Float], localIndices: [Int], headCount: Int
    ) throws -> Mistral5NanoSparsePartial {
        guard headCount > 0, query.count == headCount * 256 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse query must have headCount * 256 values")
        }
        if localIndices.isEmpty {
            return Mistral5NanoSparsePartial(
                attended: [Float](repeating: 0, count: headCount * 256),
                lse: [Float](repeating: -Float.infinity, count: headCount))
        }
        for index in localIndices {
            guard index >= 0, index < tokenCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse attention index \(index) is out of range")
            }
        }
        guard keyCache.count == tokenCount * 256 * 2,
            valueCache.count == tokenCount * 256 * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse KV cache size mismatch")
        }

        let count = localIndices.count
        guard count <= 2048 else {
            throw Mistral5NanoMetalError.invalidBuffer("sparse attention selection exceeds 2048")
        }
        let qBuffer = makeBuffer(query)
        let keyBuffer = makeBuffer(keyCache)
        let valueBuffer = makeBuffer(valueCache)
        let indicesBuffer = makeBuffer(localIndices.map { Int32($0) })
        guard let scoresBuffer = context.device.makeBuffer(
            length: headCount * count * 4, options: .storageModeShared),
            let lseBuffer = context.device.makeBuffer(
                length: headCount * 4, options: .storageModeShared),
            let outputBuffer = context.device.makeBuffer(
                length: headCount * 256 * 4, options: .storageModeShared),
            let command = context.commandQueue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate sparse attention buffers")
        }
        var countValue = UInt32(count)
        var headCountValue = UInt32(headCount)
        var scale = Float(1.0 / 256.0).squareRoot()
        encoder.setComputePipelineState(scorePipeline)
        encoder.setBuffer(qBuffer, offset: 0, index: 0)
        encoder.setBuffer(keyBuffer, offset: 0, index: 1)
        encoder.setBuffer(indicesBuffer, offset: 0, index: 2)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 3)
        encoder.setBytes(&countValue, length: 4, index: 4)
        encoder.setBytes(&scale, length: 4, index: 5)
        encoder.setBytes(&headCountValue, length: 4, index: 6)
        encoder.dispatchThreads(
            MTLSize(width: headCount * count, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))

        encoder.setComputePipelineState(softmaxPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBytes(&countValue, length: 4, index: 1)
        encoder.setBuffer(lseBuffer, offset: 0, index: 2)
        encoder.setBytes(&headCountValue, length: 4, index: 3)
        encoder.dispatchThreads(
            MTLSize(width: headCount, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: headCount, height: 1, depth: 1))

        encoder.setComputePipelineState(outputPipeline)
        encoder.setBuffer(scoresBuffer, offset: 0, index: 0)
        encoder.setBuffer(valueBuffer, offset: 0, index: 1)
        encoder.setBuffer(indicesBuffer, offset: 0, index: 2)
        encoder.setBuffer(outputBuffer, offset: 0, index: 3)
        encoder.setBytes(&countValue, length: 4, index: 4)
        encoder.setBytes(&headCountValue, length: 4, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: 256, height: headCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "sparse attention command failed")
        }
        let pointer = outputBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount * 256)
        let lsePointer = lseBuffer.contents().bindMemory(
            to: Float.self, capacity: headCount)
        return Mistral5NanoSparsePartial(
            attended: Array(UnsafeBufferPointer(
                start: pointer, count: headCount * 256)),
            lse: Array(UnsafeBufferPointer(start: lsePointer, count: headCount)))
    }

    public func applyOutputProjection(
        attended: [Float], weights: Mistral5NanoSparseAttentionWeights
    ) throws -> [Float] {
        guard attended.count == 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse attention output must have 1024 values")
        }
        let rounded = roundToBF16(attended)
        return try linear.gemv(
            weights: weights.wo, input: rounded,
            rows: Mistral5NanoModelGeometry.hiddenSize, columns: 1024)
    }

    private static func makePipeline(
        _ device: MTLDevice, _ library: MTLLibrary, _ name: String
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw Mistral5NanoMetalError.missingFunction(name)
        }
        return try device.makeComputePipelineState(function: function)
    }

    private func roundToBF16(_ values: [Float]) -> [Float] {
        values.map { BF16.toFloat(BF16.fromFloat($0)) }
    }

    private func appendBF16(_ values: [Float], to data: inout Data) {
        let bits = values.map { BF16.fromFloat($0) }
        bits.withUnsafeBytes { data.append(contentsOf: $0) }
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private func makeBuffer(_ values: [Int32]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            context.device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        kernel void sparse_scores(
            device const float* q [[buffer(0)]],
            device const ushort* keys [[buffer(1)]],
            device const int* indices [[buffer(2)]],
            device float* scores [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant float& scale [[buffer(5)]],
            constant uint& heads [[buffer(6)]],
            uint gid [[thread_position_in_grid]])
        {
            if (gid >= heads * count) return;
            const uint head = gid / count;
            const uint pos = gid % count;
            const int keyIndex = indices[pos];
            if (keyIndex < 0) {
                scores[gid] = -INFINITY;
                return;
            }
            const uint qBase = head * 256u;
            const uint kBase = uint(keyIndex) * 256u;
            float dot = 0.0f;
            for (uint d = 0u; d < 256u; ++d) {
                dot = fma(q[qBase + d], bf16_value(keys[kBase + d]), dot);
            }
            scores[gid] = dot * scale;
        }

        kernel void sparse_softmax(
            device float* scores [[buffer(0)]],
            constant uint& count [[buffer(1)]],
            device float* lse [[buffer(2)]],
            constant uint& heads [[buffer(3)]],
            uint head [[thread_position_in_grid]])
        {
            if (head >= heads) return;
            const uint base = head * count;
            float maximum = -INFINITY;
            for (uint pos = 0u; pos < count; ++pos) {
                maximum = max(maximum, scores[base + pos]);
            }
            float sum = 0.0f;
            for (uint pos = 0u; pos < count; ++pos) {
                float value = exp(scores[base + pos] - maximum);
                scores[base + pos] = value;
                sum += value;
            }
            lse[head] = maximum + log(sum);
            for (uint pos = 0u; pos < count; ++pos) {
                scores[base + pos] /= sum;
            }
        }

        kernel void sparse_output(
            device const float* weights [[buffer(0)]],
            device const ushort* values [[buffer(1)]],
            device const int* indices [[buffer(2)]],
            device float* output [[buffer(3)]],
            constant uint& count [[buffer(4)]],
            constant uint& heads [[buffer(5)]],
            uint2 gid [[thread_position_in_grid]])
        {
            const uint head = gid.y;
            const uint d = gid.x;
            if (head >= heads || d >= 256u) return;
            float acc = 0.0f;
            for (uint pos = 0u; pos < count; ++pos) {
                int index = indices[pos];
                if (index < 0) continue;
                acc = fma(
                    weights[head * count + pos],
                    bf16_value(values[uint(index) * 256u + d]), acc);
            }
            output[head * 256u + d] = acc;
        }
        """
}
