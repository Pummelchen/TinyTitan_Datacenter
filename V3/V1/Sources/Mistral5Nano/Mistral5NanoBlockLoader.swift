import Foundation
import Package

public struct Mistral5NanoBlockWideWeights: Sendable {
    public let attention: Mistral5NanoWideConnectionWeights
    public let ffn: Mistral5NanoWideConnectionWeights?
    public let shortcut: Mistral5NanoWideReadWeights?
}

public enum Mistral5NanoBlockAttentionWeights: Sendable {
    case gdp(Mistral5NanoGDPAttentionWeights)
    case sparse(Mistral5NanoSparseMQAWeights)
}

public enum Mistral5NanoBlockFFNWeights: Sendable {
    case dense(Mistral5NanoClampedFFNWeights)
    case moe(Mistral5NanoMoEFFNWeights)
}

public struct Mistral5NanoLoadedBlockWeights: Sendable {
    public let block: Int
    public let wide: Mistral5NanoBlockWideWeights
    public let attention: Mistral5NanoBlockAttentionWeights
    public let ffn: Mistral5NanoBlockFFNWeights?
}

/// Loads one decoder block from the split-package tensor names.
public final class Mistral5NanoBlockLoader {
    public typealias TensorSource = (String) throws -> Data

    private let tensorAt: TensorSource

    public init(tensorAt: @escaping TensorSource) {
        self.tensorAt = tensorAt
    }

    public convenience init(reader: Mistral5NanoPackageReader) {
        self.init(tensorAt: { name in
            try reader.readTensorBytes(named: name)
        })
    }

    public func load(
        block: Mistral5NanoModelGeometry.Block
    ) throws -> Mistral5NanoLoadedBlockWeights {
        let mixerLayer = block.mixerLayer
        let attentionPrefix = "layers.\(mixerLayer).attention"
        let attentionConnectionPrefix = "layers.\(mixerLayer).attention_connection"
        let attentionWide = Mistral5NanoWideConnectionWeights(
            read: Mistral5NanoWideReadWeights(
                readLogit: try tensorAt("\(attentionConnectionPrefix).reader.read_logit"),
                normWeight: try tensorAt("layers.\(mixerLayer).attention_norm.weight")),
            writeLogit: try tensorAt("\(attentionConnectionPrefix).writer.write_logit"),
            retentionLogit: try tensorAt(
                "\(attentionConnectionPrefix).writer.discount.retention_logit"))

        let attention: Mistral5NanoBlockAttentionWeights
        switch block.mixer {
        case .gdp:
            attention = .gdp(Mistral5NanoGDPAttentionWeights(
                wq: try tensorAt("\(attentionPrefix).wq.weight"),
                wk: try tensorAt("\(attentionPrefix).wk.weight"),
                wv: try tensorAt("\(attentionPrefix).wv.weight"),
                wo: try tensorAt("\(attentionPrefix).wo.weight"),
                woGate: try tensorAt("\(attentionPrefix).wo_gate.weight"),
                qConv: try tensorAt("\(attentionPrefix).q_conv1d.weight"),
                kConv: try tensorAt("\(attentionPrefix).k_conv1d.weight"),
                vConv: try tensorAt("\(attentionPrefix).v_conv1d.weight"),
                wBeta: try tensorAt("\(attentionPrefix).w_beta.weight"),
                wDecay: try tensorAt("\(attentionPrefix).w_decay.weight"),
                aLog: try tensorAt("\(attentionPrefix).decay.A_log"),
                dtBias: try tensorAt("\(attentionPrefix).decay.dt_bias"),
                oNorm: try tensorAt("\(attentionPrefix).o_norm.weight")))
        case .sparseMQA:
            let indexerPrefix = "\(attentionPrefix).indexer"
            let sparseAttention = Mistral5NanoSparseAttentionWeights(
                wq: try tensorAt("\(attentionPrefix).wq.weight"),
                wk: try tensorAt("\(attentionPrefix).wk.weight"),
                wv: try tensorAt("\(attentionPrefix).wv.weight"),
                wo: try tensorAt("\(attentionPrefix).wo.weight"))
            let indexer = Mistral5NanoIndexerWeights(
                qInputNormWeight: try tensorAt("\(indexerPrefix).q_input_norm.weight"),
                qInputNormBias: try tensorAt("\(indexerPrefix).q_input_norm.bias"),
                wqB: try tensorAt("\(indexerPrefix).wq_b.weight"),
                wk: try tensorAt("\(indexerPrefix).wk.weight"),
                kNormWeight: try tensorAt("\(indexerPrefix).k_norm.weight"),
                kNormBias: try tensorAt("\(indexerPrefix).k_norm.bias"),
                weightsProj: try tensorAt("\(indexerPrefix).weights_proj.weight"))
            attention = .sparse(Mistral5NanoSparseMQAWeights(
                attention: sparseAttention, indexer: indexer))
        }

        var ffnWide: Mistral5NanoWideConnectionWeights?
        var shortcutWide: Mistral5NanoWideReadWeights?
        var ffn: Mistral5NanoBlockFFNWeights?
        if let ffnLayer = block.ffnLayer {
            let connectionPrefix = "layers.\(ffnLayer).ffn_connection"
            ffnWide = Mistral5NanoWideConnectionWeights(
                read: Mistral5NanoWideReadWeights(
                    readLogit: try tensorAt("\(connectionPrefix).reader.read_logit"),
                    normWeight: try tensorAt("layers.\(ffnLayer).ffn_norm.weight")),
                writeLogit: try tensorAt("\(connectionPrefix).writer.write_logit"),
                retentionLogit: try tensorAt(
                    "\(connectionPrefix).writer.discount.retention_logit"))
            switch block.ffn {
            case .dense:
                ffn = .dense(Mistral5NanoClampedFFNWeights(
                    w1: try tensorAt("layers.\(ffnLayer).ffn.ffn.w1.weight"),
                    w2: try tensorAt("layers.\(ffnLayer).ffn.ffn.w2.weight"),
                    localIntermediateSize:
                        Mistral5NanoModelGeometry.denseFFNIntermediateSize
                        / Mistral5NanoModelGeometry.ranks))
            case .moe:
                let routerBiases = try float32Values(
                    tensorAt("layers.\(ffnLayer).router_biases"))
                let routed = Mistral5NanoRoutedMoEWeights(
                    gate: try tensorAt("layers.\(ffnLayer).gate.weight"),
                    routerBiases: routerBiases,
                    down: try tensorAt(
                        "layers.\(ffnLayer).routed_expert_down_proj.weight"),
                    latentNorm: try tensorAt(
                        "layers.\(ffnLayer).routed_expert_norm.weight"),
                    up: try tensorAt(
                        "layers.\(ffnLayer).routed_expert_up_proj.weight"))
                let shared = Mistral5NanoClampedFFNWeights(
                    w1: try tensorAt("layers.\(ffnLayer).shared_experts.w1.weight"),
                    w2: try tensorAt("layers.\(ffnLayer).shared_experts.w2.weight"),
                    localIntermediateSize:
                        Mistral5NanoModelGeometry.expertHiddenSize
                        / Mistral5NanoModelGeometry.ranks)
                ffn = .moe(Mistral5NanoMoEFFNWeights(
                    routed: routed, shared: shared))
                shortcutWide = Mistral5NanoWideReadWeights(
                    readLogit: try tensorAt(
                        "layers.\(ffnLayer).shortcut_moe_reader.read_logit"),
                    normWeight: try tensorAt(
                        "layers.\(ffnLayer).shortcut_moe_pre_norm.weight"))
            case .none:
                break
            }
        }
        return Mistral5NanoLoadedBlockWeights(
            block: block.block, wide: Mistral5NanoBlockWideWeights(
                attention: attentionWide, ffn: ffnWide, shortcut: shortcutWide),
            attention: attention, ffn: ffn)
    }

    private func float32Values(_ data: Data) throws -> [Float] {
        guard data.count % 4 == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("F32 tensor byte count is not a multiple of 4")
        }
        return (0..<(data.count / 4)).map { index in
            let bits = data.withUnsafeBytes { raw in
                raw.loadUnaligned(fromByteOffset: index * 4, as: UInt32.self)
            }
            return Float(bitPattern: UInt32(littleEndian: bits))
        }
    }
}
