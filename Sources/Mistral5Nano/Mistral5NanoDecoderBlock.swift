import Foundation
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

    public init(context: MetalContext? = nil) throws {
        self.wide = try Mistral5NanoWideResidualKernel(context: context)
    }

    public func readInputs(
        streams: Data,
        attention: Mistral5NanoWideConnectionWeights,
        shortcut: Mistral5NanoWideReadWeights? = nil
    ) throws -> (mixer: [Float], shortcut: [Float]?) {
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
        streams: Data,
        update: [Float],
        attention: Mistral5NanoWideConnectionWeights,
        ffn: Mistral5NanoWideConnectionWeights
    ) throws -> (streams: Data, normed: [Float]) {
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
        streams: Data,
        update: [Float],
        connection: Mistral5NanoWideConnectionWeights
    ) throws -> Data {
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
}
