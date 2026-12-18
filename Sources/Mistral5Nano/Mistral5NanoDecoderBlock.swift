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
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

        let mixerInput: [Float]
        let shortcutInput: [Float]?
        if let shortcut {
            let reads = try wide.readBatch(
                streams: streams,
                requests: [
                    (attention.read.readLogit, attention.read.normWeight),
                    (shortcut.readLogit, shortcut.normWeight),
                ], eps: eps)
            mixerInput = decode(reads[0])
            shortcutInput = decode(reads[1])
        } else {
            mixerInput = decode(try wide.read(
                streams: streams, readLogit: attention.read.readLogit,
                normWeight: attention.read.normWeight, eps: eps))
            shortcutInput = nil
        }

        let attentionUpdateValues = try attentionUpdate(mixerInput, shortcutInput)
        let attentionUpdateData = encode(attentionUpdateValues)
        guard let ffn, let ffnUpdate else {
            return try wide.write(
                streams: streams, update: attentionUpdateData,
                writeLogit: attention.writeLogit,
                retentionLogit: attention.retentionLogit,
                maxForget: maxForget)
        }

        let afterAttention = try wide.writeAndRead(
            streams: streams, update: attentionUpdateData,
            writeLogit: attention.writeLogit,
            retentionLogit: attention.retentionLogit,
            readLogit: ffn.read.readLogit,
            normWeight: ffn.read.normWeight,
            eps: eps, maxForget: maxForget)
        let ffnInput = decode(afterAttention.normed)
        let ffnUpdateValues = try ffnUpdate(ffnInput, shortcutInput)
        return try wide.write(
            streams: afterAttention.streams,
            update: encode(ffnUpdateValues),
            writeLogit: ffn.writeLogit,
            retentionLogit: ffn.retentionLogit,
            maxForget: maxForget)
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
