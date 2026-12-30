import Foundation
import Metal
import MetalBackend
import Package

/// BF16 three-stream wide residual: write/retention update and read+RMSNorm.
public final class Mistral5NanoWideResidualKernel {
    private let device: MTLDevice
    private let queue: MTLCommandQueue
    private let readPipeline: MTLComputePipelineState
    private let writePipeline: MTLComputePipelineState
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
        guard let readFunction = library.makeFunction(name: "wide_read_norm_bf16"),
            let writeFunction = library.makeFunction(name: "wide_write_bf16")
        else {
            throw Mistral5NanoMetalError.missingFunction("wide residual function")
        }
        self.device = device
        self.queue = queue
        self.readPipeline = try device.makeComputePipelineState(function: readFunction)
        self.writePipeline = try device.makeComputePipelineState(function: writeFunction)
    }

    public func read(
        streams: Data, readLogit: Data, normWeight: Data, eps: Float
    ) throws -> Data {
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate wide read command")
        }
        let outputBuffer = try encodeRead(
            streams: streams, readLogit: readLogit,
            normWeight: normWeight, eps: eps, command: command)
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "wide read command failed")
        }
        let width = Mistral5NanoModelGeometry.hiddenSize
        let tokenWidth = Mistral5NanoModelGeometry.wideResidualStreams * width
        guard streams.count % (tokenWidth * 2) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide streams have invalid byte count")
        }
        let tokens = streams.count / (tokenWidth * 2)
        return Data(bytes: outputBuffer.contents(), count: tokens * width * 2)
    }

    public func encodeRead(
        streams: Data, readLogit: Data, normWeight: Data, eps: Float,
        command: MTLCommandBuffer, scratchSuffix: String = "single"
    ) throws -> MTLBuffer {
        let width = Mistral5NanoModelGeometry.hiddenSize
        let streamCount = Mistral5NanoModelGeometry.wideResidualStreams
        let tokenWidth = streamCount * width
        guard streams.count % (tokenWidth * 2) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide streams have invalid byte count")
        }
        let tokens = streams.count / (tokenWidth * 2)
        guard tokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("wide streams are empty")
        }
        guard readLogit.count == streamCount * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide read logit must have \(streamCount) BF16 values")
        }
        guard normWeight.count == width * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide norm weight must have \(width) BF16 values")
        }
        let streamsBuffer = try scratchBuffer(
            "read.streams", length: streams.count)
        let logitBuffer = try scratchBuffer(
            "read.logit.\(scratchSuffix)", length: readLogit.count)
        let weightBuffer = try scratchBuffer(
            "read.weight.\(scratchSuffix)", length: normWeight.count)
        upload(streams, into: streamsBuffer)
        upload(readLogit, into: logitBuffer)
        upload(normWeight, into: weightBuffer)
        let outputBuffer = try scratchBuffer(
            "read.output.\(scratchSuffix)", length: tokens * width * 2)
        guard let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate wide read buffers")
        }
        var tokensValue = UInt32(tokens)
        var epsValue = eps
        encoder.setComputePipelineState(readPipeline)
        encoder.setBuffer(streamsBuffer, offset: 0, index: 0)
        encoder.setBuffer(logitBuffer, offset: 0, index: 1)
        encoder.setBuffer(weightBuffer, offset: 0, index: 2)
        encoder.setBuffer(outputBuffer, offset: 0, index: 3)
        encoder.setBytes(&tokensValue, length: 4, index: 4)
        encoder.setBytes(&epsValue, length: 4, index: 5)
        encoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        encoder.endEncoding()
        return outputBuffer
    }

    public func readBatch(
        streams: Data,
        requests: [(readLogit: Data, normWeight: Data)],
        eps: Float
    ) throws -> [Data] {
        guard !requests.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide read batch is empty")
        }
        guard let command = queue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate wide read batch command")
        }
        var outputs: [MTLBuffer] = []
        outputs.reserveCapacity(requests.count)
        for (index, request) in requests.enumerated() {
            outputs.append(try encodeRead(
                streams: streams, readLogit: request.readLogit,
                normWeight: request.normWeight, eps: eps,
                command: command, scratchSuffix: "batch.\(index)"))
        }
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "wide read batch command failed")
        }
        return outputs.map {
            Data(bytes: $0.contents(), count: $0.length)
        }
    }

    public func write(
        streams: Data, update: Data,
        writeLogit: Data, retentionLogit: Data, maxForget: Float
    ) throws -> Data {
        let width = Mistral5NanoModelGeometry.hiddenSize
        let streamCount = Mistral5NanoModelGeometry.wideResidualStreams
        let tokenWidth = streamCount * width
        guard streams.count % (tokenWidth * 2) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide streams have invalid byte count")
        }
        let tokens = streams.count / (tokenWidth * 2)
        guard tokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("wide streams are empty")
        }
        guard update.count == tokens * width * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide update must have \(tokens * width) BF16 values")
        }
        guard writeLogit.count == streamCount * 2,
            retentionLogit.count == streamCount * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide write/retention logit must have \(streamCount) BF16 values")
        }
        let streamsBuffer = try scratchBuffer(
            "write.streams", length: streams.count)
        let updateBuffer = try scratchBuffer(
            "write.update", length: update.count)
        let writeBuffer = try scratchBuffer(
            "write.logit", length: writeLogit.count)
        let retentionBuffer = try scratchBuffer(
            "write.retention", length: retentionLogit.count)
        upload(streams, into: streamsBuffer)
        upload(update, into: updateBuffer)
        upload(writeLogit, into: writeBuffer)
        upload(retentionLogit, into: retentionBuffer)
        let outputBuffer = try scratchBuffer(
            "write.output", length: streams.count)
        guard let command = queue.makeCommandBuffer(),
            let encoder = command.makeComputeCommandEncoder()
        else {
            throw Mistral5NanoMetalError.invalidBuffer("cannot allocate wide write buffers")
        }
        var tokensValue = UInt32(tokens)
        var maxForgetValue = maxForget
        encoder.setComputePipelineState(writePipeline)
        encoder.setBuffer(streamsBuffer, offset: 0, index: 0)
        encoder.setBuffer(updateBuffer, offset: 0, index: 1)
        encoder.setBuffer(writeBuffer, offset: 0, index: 2)
        encoder.setBuffer(retentionBuffer, offset: 0, index: 3)
        encoder.setBuffer(outputBuffer, offset: 0, index: 4)
        encoder.setBytes(&tokensValue, length: 4, index: 5)
        encoder.setBytes(&maxForgetValue, length: 4, index: 6)
        let total = tokens * width
        encoder.dispatchThreadgroups(
            MTLSize(width: (total + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        encoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription ?? "wide write command failed")
        }
        return Data(bytes: outputBuffer.contents(), count: streams.count)
    }

    public func writeAndRead(
        streams: Data, update: Data,
        writeLogit: Data, retentionLogit: Data,
        readLogit: Data, normWeight: Data, eps: Float, maxForget: Float
    ) throws -> (streams: Data, normed: Data) {
        let width = Mistral5NanoModelGeometry.hiddenSize
        let streamCount = Mistral5NanoModelGeometry.wideResidualStreams
        let tokenWidth = streamCount * width
        guard streams.count % (tokenWidth * 2) == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide streams have invalid byte count")
        }
        let tokens = streams.count / (tokenWidth * 2)
        guard tokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("wide streams are empty")
        }
        guard update.count == tokens * width * 2 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide update must have \(tokens * width) BF16 values")
        }
        guard writeLogit.count == streamCount * 2,
            retentionLogit.count == streamCount * 2,
            readLogit.count == streamCount * 2,
            normWeight.count == width * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "wide write/read metadata has invalid byte count")
        }
        let streamsBuffer = try scratchBuffer(
            "writeRead.streams", length: streams.count)
        let updateBuffer = try scratchBuffer(
            "writeRead.update", length: update.count)
        let writeBuffer = try scratchBuffer(
            "writeRead.logit", length: writeLogit.count)
        let retentionBuffer = try scratchBuffer(
            "writeRead.retention", length: retentionLogit.count)
        let readLogitBuffer = try scratchBuffer(
            "writeRead.readLogit", length: readLogit.count)
        let normWeightBuffer = try scratchBuffer(
            "writeRead.weight", length: normWeight.count)
        upload(streams, into: streamsBuffer)
        upload(update, into: updateBuffer)
        upload(writeLogit, into: writeBuffer)
        upload(retentionLogit, into: retentionBuffer)
        upload(readLogit, into: readLogitBuffer)
        upload(normWeight, into: normWeightBuffer)
        let newStreamsBuffer = try scratchBuffer(
            "writeRead.output", length: streams.count)
        let normedBuffer = try scratchBuffer(
            "writeRead.normed", length: tokens * width * 2)
        guard
            let command = queue.makeCommandBuffer()
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate fused wide write/read buffers")
        }
        var tokensValue = UInt32(tokens)
        var maxForgetValue = maxForget
        guard let writeEncoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create wide write encoder")
        }
        writeEncoder.setComputePipelineState(writePipeline)
        writeEncoder.setBuffer(streamsBuffer, offset: 0, index: 0)
        writeEncoder.setBuffer(updateBuffer, offset: 0, index: 1)
        writeEncoder.setBuffer(writeBuffer, offset: 0, index: 2)
        writeEncoder.setBuffer(retentionBuffer, offset: 0, index: 3)
        writeEncoder.setBuffer(newStreamsBuffer, offset: 0, index: 4)
        writeEncoder.setBytes(&tokensValue, length: 4, index: 5)
        writeEncoder.setBytes(&maxForgetValue, length: 4, index: 6)
        let total = tokens * width
        writeEncoder.dispatchThreadgroups(
            MTLSize(width: (total + 63) / 64, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 64, height: 1, depth: 1))
        writeEncoder.endEncoding()
        var epsValue = eps
        guard let readEncoder = command.makeComputeCommandEncoder() else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot create wide read encoder")
        }
        readEncoder.setComputePipelineState(readPipeline)
        readEncoder.setBuffer(newStreamsBuffer, offset: 0, index: 0)
        readEncoder.setBuffer(readLogitBuffer, offset: 0, index: 1)
        readEncoder.setBuffer(normWeightBuffer, offset: 0, index: 2)
        readEncoder.setBuffer(normedBuffer, offset: 0, index: 3)
        readEncoder.setBytes(&tokensValue, length: 4, index: 4)
        readEncoder.setBytes(&epsValue, length: 4, index: 5)
        readEncoder.dispatchThreadgroups(
            MTLSize(width: tokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1))
        readEncoder.endEncoding()
        command.commit()
        command.waitUntilCompleted()
        guard command.status == .completed else {
            throw Mistral5NanoMetalError.commandFailed(
                command.error?.localizedDescription
                    ?? "fused wide write/read command failed")
        }
        return (
            Data(bytes: newStreamsBuffer.contents(), count: newStreamsBuffer.length),
            Data(bytes: normedBuffer.contents(), count: normedBuffer.length)
        )
    }

    private func scratchBuffer(_ key: String, length: Int) throws -> MTLBuffer {
        if let buffer = scratch[key], buffer.length >= length {
            return buffer
        }
        guard let buffer = device.makeBuffer(
            length: max(16, length), options: .storageModeShared)
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "cannot allocate wide residual scratch")
        }
        scratch[key] = buffer
        return buffer
    }

    private func upload(_ data: Data, into buffer: MTLBuffer) {
        data.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, data.count > 0 else { return }
            memcpy(buffer.contents(), base, data.count)
        }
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

        kernel void wide_read_norm_bf16(
            device const ushort* streams [[buffer(0)]],
            device const ushort* readLogit [[buffer(1)]],
            device const ushort* normWeight [[buffer(2)]],
            device ushort* output [[buffer(3)]],
            constant uint& tokens [[buffer(4)]],
            constant float& eps [[buffer(5)]],
            uint token [[threadgroup_position_in_grid]],
            uint lane [[thread_index_in_threadgroup]])
        {
            if (token >= tokens) return;
            float factors[3];
            for (uint stream = 0u; stream < 3u; ++stream) {
                float logit = bf16_value(readLogit[stream]);
                float factor = 1.0f / (1.0f + exp(-logit));
                factors[stream] = bf16_value(bf16_round(factor));
            }
            const uint base = token * 3u * 3072u;
            float sum = 0.0f;
            for (uint column = lane; column < 3072u; column += 32u) {
                float mix = 0.0f;
                for (uint stream = 0u; stream < 3u; ++stream) {
                    mix = fma(
                        factors[stream],
                        bf16_value(streams[base + stream * 3072u + column]),
                        mix);
                }
                float rounded = bf16_value(bf16_round(mix));
                sum = fma(rounded, rounded, sum);
            }
            sum = simd_sum(sum);
            float inverse = rsqrt(sum / 3072.0f + eps);
            for (uint column = lane; column < 3072u; column += 32u) {
                float mix = 0.0f;
                for (uint stream = 0u; stream < 3u; ++stream) {
                    mix = fma(
                        factors[stream],
                        bf16_value(streams[base + stream * 3072u + column]),
                        mix);
                }
                float rounded = bf16_value(bf16_round(mix));
                float weight = bf16_value(normWeight[column]);
                output[token * 3072u + column] =
                    bf16_round(rounded * inverse * weight);
            }
        }

        kernel void wide_write_bf16(
            device const ushort* streams [[buffer(0)]],
            device const ushort* update [[buffer(1)]],
            device const ushort* writeLogit [[buffer(2)]],
            device const ushort* retentionLogit [[buffer(3)]],
            device ushort* output [[buffer(4)]],
            constant uint& tokens [[buffer(5)]],
            constant float& maxForget [[buffer(6)]],
            uint index [[thread_position_in_grid]])
        {
            if (index >= tokens * 3072u) return;
            const uint column = index % 3072u;
            const uint token = index / 3072u;
            const float updateValue = bf16_value(update[index]);
            const uint base = token * 3u * 3072u;
            for (uint stream = 0u; stream < 3u; ++stream) {
                float writeLogitValue = bf16_value(writeLogit[stream]);
                float write = bf16_value(bf16_round(
                    2.0f / (1.0f + exp(-writeLogitValue))));
                float retentionLogitValue = bf16_value(retentionLogit[stream]);
                float retention = bf16_value(bf16_round(
                    1.0f - maxForget / (1.0f + exp(retentionLogitValue))));
                float old = bf16_value(streams[base + stream * 3072u + column]);
                float updated = fma(updateValue, write, old * retention);
                output[base + stream * 3072u + column] = bf16_round(updated);
            }
        }
        """
}
