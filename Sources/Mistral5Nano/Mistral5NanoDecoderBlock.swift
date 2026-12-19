import Foundation
import Darwin
import MetalBackend
import Package

public struct Mistral5NanoWideReadWeights: Sendable {
    public let readLogit: Data
    public let normWeight: Data

    public init(readLogit: Data, normWeight: Data) {
        self.readLogit = readLogit
        self.normWeight = normWeight
    }
}

public struct Mistral5NanoWideConnectionWeights: Sendable {
    public let read: Mistral5NanoWideReadWeights
    public let writeLogit: Data
    public let retentionLogit: Data

    public init(
        read: Mistral5NanoWideReadWeights, writeLogit: Data, retentionLogit: Data
    ) {
        self.read = read
        self.writeLogit = writeLogit
        self.retentionLogit = retentionLogit
    }
}

/// Decoder-block wide-residual orchestration.
///
/// The callbacks must return a complete update (already all-reduced across the
/// four ranks). The block itself performs no collective communication.
public final class Mistral5NanoDecoderBlock {
    private let wide: Mistral5NanoWideResidualKernel
    private let useCPUWide: Bool

    public init(context: MetalContext? = nil) throws {
        self.wide = try Mistral5NanoWideResidualKernel(context: context)
        self.useCPUWide = ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_WIDE_CPU"] != "0"
    }

    public func readInputs(
        streams: Data,
        attention: Mistral5NanoWideConnectionWeights,
        shortcut: Mistral5NanoWideReadWeights? = nil
    ) throws -> (mixer: [Float], shortcut: [Float]?) {
        if useCPUWide {
            let mixer = cpuRead(
                streams: streams, readLogit: attention.read.readLogit,
                normWeight: attention.read.normWeight,
                eps: Float(Mistral5NanoModelGeometry.rmsNormEps))
            let shortcutInput: [Float]?
            if let shortcut {
                shortcutInput = cpuRead(
                    streams: streams, readLogit: shortcut.readLogit,
                    normWeight: shortcut.normWeight,
                    eps: Float(Mistral5NanoModelGeometry.rmsNormEps))
            } else {
                shortcutInput = nil
            }
            return (mixer, shortcutInput)
        }
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        if let shortcut {
            let reads = try wide.readBatch(
                streams: streams,
                requests: [
                    (attention.read.readLogit, attention.read.normWeight),
                    (shortcut.readLogit, shortcut.normWeight),
                ], eps: eps)
            return (decode(reads[0]), decode(reads[1]))
        }
        let mixer = decode(try wide.read(
            streams: streams, readLogit: attention.read.readLogit,
            normWeight: attention.read.normWeight, eps: eps))
        return (mixer, nil)
    }

    public func writeAttentionAndReadFFN(
        streams: Data, update: [Float],
        attention: Mistral5NanoWideConnectionWeights,
        ffn: Mistral5NanoWideConnectionWeights
    ) throws -> (streams: Data, normed: [Float]) {
        if useCPUWide {
            let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
            let newStreams = cpuWrite(
                streams: streams, update: update,
                writeLogit: attention.writeLogit,
                retentionLogit: attention.retentionLogit,
                maxForget: maxForget)
            let normed = cpuRead(
                streams: newStreams, readLogit: ffn.read.readLogit,
                normWeight: ffn.read.normWeight,
                eps: Float(Mistral5NanoModelGeometry.rmsNormEps))
            return (newStreams, normed)
        }
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let after = try wide.writeAndRead(
            streams: streams, update: encode(update),
            writeLogit: attention.writeLogit,
            retentionLogit: attention.retentionLogit,
            readLogit: ffn.read.readLogit,
            normWeight: ffn.read.normWeight,
            eps: eps, maxForget: maxForget)
        return (after.streams, decode(after.normed))
    }

    public func writeUpdate(
        streams: Data, update: [Float],
        connection: Mistral5NanoWideConnectionWeights
    ) throws -> Data {
        if useCPUWide {
            return cpuWrite(
                streams: streams, update: update,
                writeLogit: connection.writeLogit,
                retentionLogit: connection.retentionLogit,
                maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
        }
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        return try wide.write(
            streams: streams, update: encode(update),
            writeLogit: connection.writeLogit,
            retentionLogit: connection.retentionLogit,
            maxForget: maxForget)
    }

    public func forward(
        streams: Data,
        attention: Mistral5NanoWideConnectionWeights,
        ffn: Mistral5NanoWideConnectionWeights? = nil,
        shortcut: Mistral5NanoWideReadWeights? = nil,
        attentionUpdate: ([Float], [Float]?) throws -> [Float],
        ffnUpdate: (([Float], [Float]?) throws -> [Float])? = nil
    ) throws -> Data {
        guard streams.count
            == Mistral5NanoModelGeometry.wideResidualStreams
                * Mistral5NanoModelGeometry.hiddenSize * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "decoder block forward currently accepts one token")
        }
        if ffn != nil, ffnUpdate == nil {
            throw Mistral5NanoMetalError.invalidBuffer(
                "FFN connection requires an FFN update callback")
        }
        let inputs = try readInputs(
            streams: streams, attention: attention, shortcut: shortcut)
        let attentionUpdateValues = try attentionUpdate(
            inputs.mixer, inputs.shortcut)
        guard let ffn, let ffnUpdate else {
            return try writeUpdate(
                streams: streams, update: attentionUpdateValues,
                connection: attention)
        }

        let afterAttention = try writeAttentionAndReadFFN(
            streams: streams, update: attentionUpdateValues,
            attention: attention, ffn: ffn)
        let ffnUpdateValues = try ffnUpdate(
            afterAttention.normed, inputs.shortcut)
        return try writeUpdate(
            streams: afterAttention.streams,
            update: ffnUpdateValues, connection: ffn)
    }

    /// Multi-token decoder-block forward. The wide-residual kernels already
    /// support multiple tokens; callbacks receive flat token-major attention /
    /// FFN inputs and return flat outputs.
    public func forwardBatch(
        streams: Data,
        attention: Mistral5NanoWideConnectionWeights,
        ffn: Mistral5NanoWideConnectionWeights? = nil,
        shortcut: Mistral5NanoWideReadWeights? = nil,
        attentionUpdate: ([Float], [Float]?) throws -> [Float],
        ffnUpdate: (([Float], [Float]?) throws -> [Float])? = nil
    ) throws -> Data {
        let tokens = streams.count
            / (Mistral5NanoModelGeometry.wideResidualStreams
                * Mistral5NanoModelGeometry.hiddenSize * 2)
        guard tokens > 0,
            streams.count
                == tokens * Mistral5NanoModelGeometry.wideResidualStreams
                    * Mistral5NanoModelGeometry.hiddenSize * 2
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "decoder block batch streams have invalid size")
        }
        if ffn != nil, ffnUpdate == nil {
            throw Mistral5NanoMetalError.invalidBuffer(
                "FFN connection requires an FFN update callback")
        }
        let inputs = try readInputs(
            streams: streams, attention: attention, shortcut: shortcut)
        let attentionUpdateValues = try attentionUpdate(
            inputs.mixer, inputs.shortcut)
        guard let ffn, let ffnUpdate else {
            return try writeUpdate(
                streams: streams, update: attentionUpdateValues,
                connection: attention)
        }
        let afterAttention = try writeAttentionAndReadFFN(
            streams: streams, update: attentionUpdateValues,
            attention: attention, ffn: ffn)
        let ffnUpdateValues = try ffnUpdate(
            afterAttention.normed, inputs.shortcut)
        return try writeUpdate(
            streams: afterAttention.streams,
            update: ffnUpdateValues, connection: ffn)
    }

    private func encode(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func decode(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            BF16.toFloat(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }

    private func cpuRead(
        streams: Data, readLogit: Data, normWeight: Data, eps: Float
    ) -> [Float] {
        let width = Mistral5NanoModelGeometry.hiddenSize
        let streamCount = Mistral5NanoModelGeometry.wideResidualStreams
        let tokens = streams.count / (streamCount * width * 2)
        let streamBits = [UInt16](unsafeUninitializedCapacity: tokens * streamCount * width) {
            buffer, count in
            streams.withUnsafeBytes { raw in
                for index in 0..<(tokens * streamCount * width) {
                    buffer[index] = raw.loadUnaligned(
                        fromByteOffset: index * 2, as: UInt16.self)
                }
            }
            count = tokens * streamCount * width
        }
        let logits = (0..<streamCount).map { stream in
            readLogit.withUnsafeBytes { raw in
                bf16Value(raw.loadUnaligned(
                    fromByteOffset: stream * 2, as: UInt16.self))
            }
        }
        let weights = [Float](unsafeUninitializedCapacity: width) { buffer, count in
            normWeight.withUnsafeBytes { raw in
                for index in 0..<width {
                    buffer[index] = bf16Value(raw.loadUnaligned(
                        fromByteOffset: index * 2, as: UInt16.self))
                }
            }
            count = width
        }
        var output = [Float](repeating: 0, count: tokens * width)
        let inverseWidth = 1.0 / Float(width)
        var factors = [Float](repeating: 0, count: streamCount)
        for stream in 0..<streamCount {
            factors[stream] = bf16Round(1.0 / (1.0 + expf(-logits[stream])))
        }
        for token in 0..<tokens {
            let base = token * streamCount * width
            var laneSums = [Float](repeating: 0, count: 32)
            for column in 0..<width {
                var mix: Float = 0
                for stream in 0..<streamCount {
                    mix = fmaf(
                        factors[stream],
                        bf16Value(streamBits[base + stream * width + column]),
                        mix)
                }
                let rounded = bf16Round(mix)
                laneSums[column & 31] = fmaf(
                    rounded, rounded, laneSums[column & 31])
            }
            var sum = laneSums
            for offset in [16, 8, 4, 2, 1] {
                for lane in 0..<offset {
                    sum[lane] += sum[lane + offset]
                }
            }
            let inverse = 1.0 / sqrtf(sum[0] * inverseWidth + eps)
            let outputBase = token * width
            for column in 0..<width {
                var mix: Float = 0
                for stream in 0..<streamCount {
                    mix = fmaf(
                        factors[stream],
                        bf16Value(streamBits[base + stream * width + column]),
                        mix)
                }
                let rounded = bf16Round(mix)
                output[outputBase + column] = bf16Round(
                    rounded * inverse * weights[column])
            }
        }
        return output
    }

    private func cpuWrite(
        streams: Data, update: [Float], writeLogit: Data,
        retentionLogit: Data, maxForget: Float
    ) -> Data {
        let width = Mistral5NanoModelGeometry.hiddenSize
        let streamCount = Mistral5NanoModelGeometry.wideResidualStreams
        let tokens = streams.count / (streamCount * width * 2)
        let streamBits = [UInt16](unsafeUninitializedCapacity: tokens * streamCount * width) {
            buffer, count in
            streams.withUnsafeBytes { raw in
                for index in 0..<(tokens * streamCount * width) {
                    buffer[index] = raw.loadUnaligned(
                        fromByteOffset: index * 2, as: UInt16.self)
                }
            }
            count = tokens * streamCount * width
        }
        var output = [UInt16](repeating: 0, count: tokens * streamCount * width)
        var writeFactors = [Float](repeating: 0, count: streamCount)
        var retentionFactors = [Float](repeating: 0, count: streamCount)
        for stream in 0..<streamCount {
            let writeValue = writeLogit.withUnsafeBytes { raw in
                bf16Value(raw.loadUnaligned(
                    fromByteOffset: stream * 2, as: UInt16.self))
            }
            let retentionValue = retentionLogit.withUnsafeBytes { raw in
                bf16Value(raw.loadUnaligned(
                    fromByteOffset: stream * 2, as: UInt16.self))
            }
            writeFactors[stream] = bf16Round(
                2.0 / (1.0 + expf(-writeValue)))
            retentionFactors[stream] = bf16Round(
                1.0 - maxForget / (1.0 + expf(retentionValue)))
        }
        for token in 0..<tokens {
            let base = token * streamCount * width
            for stream in 0..<streamCount {
                let streamBase = base + stream * width
                for column in 0..<width {
                    let old = bf16Value(
                        streamBits[streamBase + column])
                    let updateValue = bf16Value(
                        bf16Bits(update[token * width + column]))
                    let updated = fmaf(
                        updateValue,
                        writeFactors[stream],
                        old * retentionFactors[stream])
                    output[streamBase + column] = bf16Bits(updated)
                }
            }
        }
        return output.withUnsafeBytes { Data($0) }
    }

    private func bf16Value(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    private func bf16Bits(_ value: Float) -> UInt16 {
        let bits = value.bitPattern
        let lsb = (bits >> 16) & 1
        return UInt16((bits &+ 0x7FFF &+ lsb) >> 16)
    }

    private func bf16Round(_ value: Float) -> Float {
        bf16Value(bf16Bits(value))
    }
}
