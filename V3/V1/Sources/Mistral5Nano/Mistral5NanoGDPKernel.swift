import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoGDPPrepOutput: Equatable, Sendable {
    /// [local key heads * 128], normalized and scaled for the last Householder read.
    public let query: [Float]
    /// [householder, local key heads, 128], update-major.
    public let keys: [Float]
    /// [householder, local value heads, 64], update-major.
    public let values: [Float]
    /// [householder, local value heads], exp(log decay) for the first update,
    /// 1 for the remaining Householder updates.
    public let decay: [Float]
    /// [householder, local value heads], sigmoid(beta logits).
    public let beta: [Float]
}

/// GDP decode preparation and gated output norm kernels.
public final class Mistral5NanoGDPKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let metalContext: MetalContext
    private let normQPipeline: MTLComputePipelineState
    private let normKPipeline: MTLComputePipelineState
    private let reorderVPipeline: MTLComputePipelineState
    private let gatesPipeline: MTLComputePipelineState
    private let gatedNormPipeline: MTLComputePipelineState
    private var scratch: [String: MTLBuffer] = [:]

    public init(context: MetalContext? = nil) throws {
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        let device = resolved.device
        let queue = resolved.commandQueue
        let library: MTLLibrary
        do {
            library = try device.makeLibrary(source: Self.shaderSource, options: nil)
        } catch {
            throw Mistral5NanoMetalError.shaderCompilation("\(error)")
        }
        self.device = device
        self.queue = queue
        self.metalContext = resolved
        self.normQPipeline = try Self.makePipeline(device, library, "gdp_norm_q")
        self.normKPipeline = try Self.makePipeline(device, library, "gdp_norm_k")
        self.reorderVPipeline = try Self.makePipeline(device, library, "gdp_reorder_v")
        self.gatesPipeline = try Self.makePipeline(device, library, "gdp_gates")
        self.gatedNormPipeline = try Self.makePipeline(device, library, "gdp_gated_norm64")
    }

    public func prepare(
        qConv: [Float], kConv: [Float], vConv: [Float],
        decayLogits: [Float], betaLogits: [Float],
        aLogBF16: Data, dtBiasBF16: Data
    ) throws -> Mistral5NanoGDPPrepOutput {
        let keyHeads = Mistral5NanoModelGeometry.gdpQKHeads / Mistral5NanoModelGeometry.ranks
        let valueHeads = Mistral5NanoModelGeometry.gdpVHeads / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        guard qConv.count == keyHeads * keyDim,
            kConv.count == keyHeads * householders * keyDim,
            vConv.count == valueHeads * householders * valueDim,
            decayLogits.count == valueHeads,
            betaLogits.count == valueHeads * householders,
            aLogBF16.count == valueHeads * 2,
            dtBiasBF16.count == valueHeads * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid GDP preparation inputs")
        }
        let qConvBuffer = makeBuffer(qConv)
        let kConvBuffer = makeBuffer(kConv)
        let vConvBuffer = makeBuffer(vConv)
        let decayLogitBuffer = makeBuffer(decayLogits)
        let betaLogitBuffer = makeBuffer(betaLogits)
        let aLogBuffer = makeBuffer(aLogBF16)
        let dtBiasBuffer = makeBuffer(dtBiasBF16)
        guard let queryBuffer = device.makeBuffer(
            length: qConv.count * 4, options: .storageModeShared),
            let keysBuffer = device.makeBuffer(
                length: kConv.count * 4, options: .storageModeShared),
            let valuesBuffer = device.makeBuffer(
                length: vConv.count * 4, options: .storageModeShared),
            let decayBuffer = device.makeBuffer(
                length: valueHeads * householders * 4, options: .storageModeShared),
            let betaBuffer = device.makeBuffer(
                length: valueHeads * householders * 4, options: .storageModeShared),
            let command = queue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate GDP prep buffers")
        }
        encoder.setComputePipelineState(normQPipeline)
        encoder.setBuffer(qConvBuffer, offset: 0, index: 0)
        encoder.setBuffer(queryBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: keyHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(normKPipeline)
        encoder.setBuffer(kConvBuffer, offset: 0, index: 0)
        encoder.setBuffer(keysBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: keyHeads * householders, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(reorderVPipeline)
        encoder.setBuffer(vConvBuffer, offset: 0, index: 0)
        encoder.setBuffer(valuesBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: valueHeads * householders, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(gatesPipeline)
        encoder.setBuffer(decayLogitBuffer, offset: 0, index: 0)
        encoder.setBuffer(betaLogitBuffer, offset: 0, index: 1)
        encoder.setBuffer(aLogBuffer, offset: 0, index: 2)
        encoder.setBuffer(dtBiasBuffer, offset: 0, index: 3)
        encoder.setBuffer(decayBuffer, offset: 0, index: 4)
        encoder.setBuffer(betaBuffer, offset: 0, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: valueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP prep command failed")
        }
        return Mistral5NanoGDPPrepOutput(
            query: readFloats(queryBuffer, count: qConv.count),
            keys: readFloats(keysBuffer, count: kConv.count),
            values: readFloats(valuesBuffer, count: vConv.count),
            decay: readFloats(decayBuffer, count: valueHeads * householders),
            beta: readFloats(betaBuffer, count: valueHeads * householders))
    }

    public func prepareAndDelta(
        qConv: [Float], kConv: [Float], vConv: [Float],
        decayLogits: [Float], betaLogits: [Float],
        aLogBF16: Data, dtBiasBF16: Data,
        state: MTLBuffer
    ) throws -> [Float] {
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP prepare/delta command")
        }
        let yBuffer = try encodePrepareAndDelta(
            qConv: makeBuffer(qConv), kConv: makeBuffer(kConv),
            vConv: makeBuffer(vConv),
            decayLogits: makeBuffer(decayLogits),
            betaLogits: makeBuffer(betaLogits),
            aLogBF16: aLogBF16, dtBiasBF16: dtBiasBF16,
            state: state, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP delta command failed")
        }
        return readFloats(yBuffer, count: Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
            * Mistral5NanoModelGeometry.gdpVHeadDim)
    }

    public func encodePrepareAndDelta(
        qConv: MTLBuffer, kConv: MTLBuffer, vConv: MTLBuffer,
        decayLogits: MTLBuffer, betaLogits: MTLBuffer,
        aLogBF16: Data, dtBiasBF16: Data,
        state: MTLBuffer, command: MTLCommandBuffer,
        qOffset: Int = 0, kOffset: Int = 0, vOffset: Int = 0,
        decayOffset: Int = 0, betaOffset: Int = 0
    ) throws -> MTLBuffer {
        let keyHeads = Mistral5NanoModelGeometry.gdpQKHeads
            / Mistral5NanoModelGeometry.ranks
        let valueHeads = Mistral5NanoModelGeometry.gdpVHeads
            / Mistral5NanoModelGeometry.ranks
        let keyDim = Mistral5NanoModelGeometry.gdpQKHeadDim
        let valueDim = Mistral5NanoModelGeometry.gdpVHeadDim
        let householders = Mistral5NanoModelGeometry.gdpHouseholderCount
        guard keyHeads == valueHeads,
            qConv.length >= keyHeads * keyDim * MemoryLayout<Float>.stride,
            kConv.length
                >= keyHeads * householders * keyDim * MemoryLayout<Float>.stride,
            vConv.length
                >= valueHeads * householders * valueDim * MemoryLayout<Float>.stride,
            decayLogits.length >= valueHeads * MemoryLayout<Float>.stride,
            betaLogits.length
                >= valueHeads * householders * MemoryLayout<Float>.stride,
            aLogBF16.count == valueHeads * 2,
            dtBiasBF16.count == valueHeads * 2,
            state.length
                >= keyHeads * keyDim * valueDim * MemoryLayout<Float>.stride
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid GDP prepare/delta inputs")
        }
        let aLogBuffer = try scratchData("prepare.aLog", data: aLogBF16)
        let dtBiasBuffer = try scratchData("prepare.dtBias", data: dtBiasBF16)
        let queryBuffer = try scratchBuffer(
            "prepare.query", length: keyHeads * keyDim * 4)
        let keysBuffer = try scratchBuffer(
            "prepare.keys",
            length: keyHeads * householders * keyDim * 4)
        let valuesBuffer = try scratchBuffer(
            "prepare.values",
            length: valueHeads * householders * valueDim * 4)
        let decayBuffer = try scratchBuffer(
            "prepare.decay", length: valueHeads * householders * 4)
        let betaBuffer = try scratchBuffer(
            "prepare.beta", length: valueHeads * householders * 4)
        let zeroQueryBuffer = try scratchBuffer(
            "prepare.zeroQuery", length: valueHeads * keyDim * 4)
        let yBuffer = try scratchBuffer(
            "prepare.y", length: valueHeads * valueDim * 4)
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP prepare/delta buffers")
        }
        memset(zeroQueryBuffer.contents(), 0, zeroQueryBuffer.length)
        encoder.setComputePipelineState(normQPipeline)
        encoder.setBuffer(qConv, offset: qOffset, index: 0)
        encoder.setBuffer(queryBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: keyHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(normKPipeline)
        encoder.setBuffer(kConv, offset: kOffset, index: 0)
        encoder.setBuffer(keysBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: keyHeads * householders, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(reorderVPipeline)
        encoder.setBuffer(vConv, offset: vOffset, index: 0)
        encoder.setBuffer(valuesBuffer, offset: 0, index: 1)
        encoder.dispatchThreads(
            MTLSize(width: valueHeads * householders, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))

        encoder.setComputePipelineState(gatesPipeline)
        encoder.setBuffer(decayLogits, offset: decayOffset, index: 0)
        encoder.setBuffer(betaLogits, offset: betaOffset, index: 1)
        encoder.setBuffer(aLogBuffer, offset: 0, index: 2)
        encoder.setBuffer(dtBiasBuffer, offset: 0, index: 3)
        encoder.setBuffer(decayBuffer, offset: 0, index: 4)
        encoder.setBuffer(betaBuffer, offset: 0, index: 5)
        encoder.dispatchThreads(
            MTLSize(width: valueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()

        for update in 0..<householders {
            do {
                try MetalOps.encodeGDNDeltaDecode(
                    context: metalContext, commandBuffer: command,
                    q: update == householders - 1
                        ? queryBuffer : zeroQueryBuffer,
                    k: keysBuffer, kOffset: update * valueHeads * keyDim * 4,
                    v: valuesBuffer,
                    vOffset: update * valueHeads * valueDim * 4,
                    decay: decayBuffer,
                    decayOffset: update * valueHeads * 4,
                    beta: betaBuffer,
                    betaOffset: update * valueHeads * 4,
                    state: state, y: yBuffer,
                    localHeads: valueHeads, keyDim: keyDim,
                    valueDim: valueDim, qkRepeat: 1)
            } catch {
                throw Mistral5NanoMetalError.commandFailed("\(error)")
            }
        }
        return yBuffer
    }

    public func gatedNorm(
        y: [Float], gate: [Float], weightBF16: Data, eps: Float
    ) throws -> [Float] {
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP norm command")
        }
        let outputBuffer = try encodeGatedNorm(
            y: y, gate: gate, weightBF16: weightBF16, eps: eps,
            command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "GDP norm command failed")
        }
        return readFloats(outputBuffer, count: y.count)
    }

    public func encodeGatedNorm(
        y: [Float], gate: [Float], weightBF16: Data, eps: Float,
        command: MTLCommandBuffer
    ) throws -> MTLBuffer {
        let valueHeads = Mistral5NanoModelGeometry.gdpVHeads / Mistral5NanoModelGeometry.ranks
        let headDim = Mistral5NanoModelGeometry.gdpVHeadDim
        guard y.count == valueHeads * headDim,
            gate.count == valueHeads * headDim,
            weightBF16.count == valueHeads * headDim * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid GDP gated norm inputs")
        }
        let yBuffer = makeBuffer(y)
        let gateBuffer = makeBuffer(gate)
        return try encodeGatedNorm(
            yBuffer: yBuffer, gateBuffer: gateBuffer,
            weightBF16: weightBF16, eps: eps, command: command)
    }

    public func encodeGatedNorm(
        yBuffer: MTLBuffer, gateBuffer: MTLBuffer,
        weightBF16: Data, eps: Float, command: MTLCommandBuffer,
        gateOffset: Int = 0, outputBuffer: MTLBuffer? = nil
    ) throws -> MTLBuffer {
        let valueHeads = Mistral5NanoModelGeometry.gdpVHeads / Mistral5NanoModelGeometry.ranks
        let headDim = Mistral5NanoModelGeometry.gdpVHeadDim
        guard yBuffer.length >= valueHeads * headDim * MemoryLayout<Float>.stride,
            gateBuffer.length >= valueHeads * headDim * MemoryLayout<Float>.stride,
            weightBF16.count == valueHeads * headDim * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid GDP gated norm buffers")
        }
        let weightBuffer = try scratchData("norm.weight", data: weightBF16)
        let outputBuffer = try outputBuffer ?? scratchBuffer(
            "norm.output", length: valueHeads * headDim * 4)
        guard outputBuffer.length >= valueHeads * headDim * 4 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "GDP norm output buffer is too small")
        }
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate GDP norm buffers")
        }
        var epsValue = eps
        encoder.setComputePipelineState(gatedNormPipeline)
        encoder.setBuffer(yBuffer, offset: 0, index: 0)
        encoder.setBuffer(gateBuffer, offset: gateOffset, index: 1)
        encoder.setBuffer(weightBuffer, offset: 0, index: 2)
        encoder.setBuffer(outputBuffer, offset: 0, index: 3)
        encoder.setBytes(&epsValue, length: 4, index: 4)
        encoder.dispatchThreads(
            MTLSize(width: valueHeads, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 1, height: 1, depth: 1))
        encoder.endEncoding()
        return outputBuffer
    }

    private static func makePipeline(
        _ device: MTLDevice, _ library: MTLLibrary, _ name: String
    ) throws -> MTLComputePipelineState {
        guard let function = library.makeFunction(name: name) else {
            throw Mistral5NanoMetalError.missingFunction(name)
        }
        return try device.makeComputePipelineState(function: function)
    }

    private func makeBuffer(_ data: Data) -> MTLBuffer {
        data.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private func makeBuffer(_ values: [Float]) -> MTLBuffer {
        values.withUnsafeBytes { raw in
            device.makeBuffer(
                bytes: raw.baseAddress!, length: raw.count, options: .storageModeShared)!
        }
    }

    private func scratchBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let buffer = scratch[key], buffer.length >= length {
            return buffer
        }
        guard let buffer = device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate GDP scratch")
        }
        scratch[key] = buffer
        return buffer
    }

    private func scratchData(_ key: String, data: Data) throws -> MTLBuffer {
        let buffer = try scratchBuffer(key, length: data.count)
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, data.count > 0 else { return }
            memcpy(buffer.contents(), base, data.count)
        }
        return buffer
    }

    private func readFloats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private static let shaderSource = """
        #include <metal_stdlib>
        using namespace metal;

        inline float bf16_value(ushort bits) {
            return as_type<float>(uint(bits) << 16);
        }

        inline ushort bf16_round(float value) {
            uint bits = as_type<uint>(value);
            uint lsb = (bits >> 16) & 1u;
            return ushort((bits + 0x7FFFu + lsb) >> 16);
        }

        inline float silu_value(float value) {
            return value / (1.0f + exp(-value));
        }

        kernel void gdp_norm_q(
            device const float* q [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint head [[thread_position_in_grid]])
        {
            const uint base = head * 128u;
            float sum = 0.0f;
            for (uint d = 0u; d < 128u; ++d) {
                float value = q[base + d];
                sum = fma(value, value, sum);
            }
            float scale = rsqrt(sum + 1e-6f) * rsqrt(128.0f);
            for (uint d = 0u; d < 128u; ++d) {
                out[base + d] = q[base + d] * scale;
            }
        }

        kernel void gdp_norm_k(
            device const float* k [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint index [[thread_position_in_grid]])
        {
            const uint head = index / 3u;
            const uint householder = index % 3u;
            const uint sourceBase = index * 128u;
            const uint targetBase = (householder * 6u + head) * 128u;
            float sum = 0.0f;
            for (uint d = 0u; d < 128u; ++d) {
                float value = k[sourceBase + d];
                sum = fma(value, value, sum);
            }
            float scale = rsqrt(sum + 1e-6f);
            for (uint d = 0u; d < 128u; ++d) {
                out[targetBase + d] = k[sourceBase + d] * scale;
            }
        }

        kernel void gdp_reorder_v(
            device const float* v [[buffer(0)]],
            device float* out [[buffer(1)]],
            uint index [[thread_position_in_grid]])
        {
            const uint valueHead = index / 3u;
            const uint householder = index % 3u;
            const uint sourceBase = index * 64u;
            const uint targetBase = (householder * 6u + valueHead) * 64u;
            for (uint d = 0u; d < 64u; ++d) {
                out[targetBase + d] = v[sourceBase + d];
            }
        }

        kernel void gdp_gates(
            device const float* decayLogits [[buffer(0)]],
            device const float* betaLogits [[buffer(1)]],
            device const ushort* aLog [[buffer(2)]],
            device const ushort* dtBias [[buffer(3)]],
            device float* decay [[buffer(4)]],
            device float* beta [[buffer(5)]],
            uint head [[thread_position_in_grid]])
        {
            float a = bf16_value(aLog[head]);
            float x = decayLogits[head] + bf16_value(dtBias[head]);
            float softplus = x > 20.0f ? x : log(1.0f + exp(x));
            float g = -exp(a) * softplus;
            decay[head] = exp(g);
            decay[6u + head] = 1.0f;
            decay[12u + head] = 1.0f;
            for (uint t = 0u; t < 3u; ++t) {
                beta[t * 6u + head] = 1.0f / (1.0f + exp(-betaLogits[head * 3u + t]));
            }
        }

        kernel void gdp_gated_norm64(
            device const float* y [[buffer(0)]],
            device const float* gate [[buffer(1)]],
            device const ushort* weight [[buffer(2)]],
            device float* out [[buffer(3)]],
            constant float& eps [[buffer(4)]],
            uint head [[thread_position_in_grid]])
        {
            const uint base = head * 64u;
            float values[64];
            float sum = 0.0f;
            for (uint d = 0u; d < 64u; ++d) {
                float value = y[base + d] * silu_value(gate[base + d]);
                values[d] = value;
                sum = fma(value, value, sum);
            }
            float inv = rsqrt(sum / 64.0f + eps);
            for (uint d = 0u; d < 64u; ++d) {
                float normed = values[d] * inv * bf16_value(weight[base + d]);
                out[base + d] = bf16_value(bf16_round(normed));
            }
        }
        """
}
