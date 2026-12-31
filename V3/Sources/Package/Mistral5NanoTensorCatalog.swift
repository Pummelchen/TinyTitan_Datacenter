import Foundation

public enum Mistral5NanoGlobalTensorNames {
    public static let embedding = "tok_embeddings.weight"
    public static let output = "output.weight"
    public static let finalNorm = "norm.weight"
    public static let finalReadLogit = "wide_residual_readout.read_logit"
}

public struct Mistral5NanoBlockTensorNames: Equatable, Sendable {
    public let block: Int
    public let mixer: Mistral5NanoModelGeometry.Mixer
    public let ffn: Mistral5NanoModelGeometry.FFN
    public let mixerLayer: Int
    public let ffnLayer: Int?
    public let attention: [String]
    public let attentionNorm: String
    public let attentionConnection: [String]
    public let ffnWeights: [String]
    public let ffnNorm: String?
    public let ffnConnection: [String]
    public let moe: [String]
    public let shortcut: [String]

    public var requiredTensors: [String] {
        attention + [attentionNorm] + attentionConnection + ffnWeights
            + (ffnNorm.map { [$0] } ?? []) + ffnConnection + moe + shortcut
    }
}

/// Source-checkpoint tensor names required to execute the 40 decoder blocks.
public enum Mistral5NanoTensorCatalog {
    public static func globalNames() -> [String] {
        [
            Mistral5NanoGlobalTensorNames.embedding,
            Mistral5NanoGlobalTensorNames.output,
            Mistral5NanoGlobalTensorNames.finalNorm,
            Mistral5NanoGlobalTensorNames.finalReadLogit,
        ]
    }

    public static func blockNames(
        for block: Mistral5NanoModelGeometry.Block
    ) -> Mistral5NanoBlockTensorNames {
        let mixerPrefix = "layers.\(block.mixerLayer).attention"
        let attention: [String]
        switch block.mixer {
        case .gdp:
            attention = [
                "\(mixerPrefix).wq.weight",
                "\(mixerPrefix).wk.weight",
                "\(mixerPrefix).wv.weight",
                "\(mixerPrefix).wo.weight",
                "\(mixerPrefix).wo_gate.weight",
                "\(mixerPrefix).q_conv1d.weight",
                "\(mixerPrefix).k_conv1d.weight",
                "\(mixerPrefix).v_conv1d.weight",
                "\(mixerPrefix).w_beta.weight",
                "\(mixerPrefix).w_decay.weight",
                "\(mixerPrefix).decay.A_log",
                "\(mixerPrefix).decay.dt_bias",
                "\(mixerPrefix).o_norm.weight",
            ]
        case .sparseMQA:
            attention = [
                "\(mixerPrefix).wq.weight",
                "\(mixerPrefix).wk.weight",
                "\(mixerPrefix).wv.weight",
                "\(mixerPrefix).wo.weight",
                "\(mixerPrefix).indexer.wq_b.weight",
                "\(mixerPrefix).indexer.wk.weight",
                "\(mixerPrefix).indexer.weights_proj.weight",
                "\(mixerPrefix).indexer.q_input_norm.weight",
                "\(mixerPrefix).indexer.q_input_norm.bias",
                "\(mixerPrefix).indexer.k_norm.weight",
                "\(mixerPrefix).indexer.k_norm.bias",
            ]
        }
        let attentionNorm = "layers.\(block.mixerLayer).attention_norm.weight"
        let connectionPrefix = "layers.\(block.mixerLayer).attention_connection"
        let attentionConnection = [
            "\(connectionPrefix).reader.read_logit",
            "\(connectionPrefix).writer.write_logit",
            "\(connectionPrefix).writer.discount.retention_logit",
        ]

        var ffnWeights: [String] = []
        var ffnNorm: String?
        var ffnConnection: [String] = []
        var moe: [String] = []
        var shortcut: [String] = []
        if let ffnLayer = block.ffnLayer {
            switch block.ffn {
            case .dense:
                ffnWeights = [
                    "layers.\(ffnLayer).ffn.ffn.w1.weight",
                    "layers.\(ffnLayer).ffn.ffn.w2.weight",
                ]
            case .moe:
                moe = [
                    "layers.\(ffnLayer).gate.weight",
                    "layers.\(ffnLayer).router_biases",
                    "layers.\(ffnLayer).routed_expert_down_proj.weight",
                    "layers.\(ffnLayer).routed_expert_norm.weight",
                    "layers.\(ffnLayer).routed_expert_up_proj.weight",
                    "layers.\(ffnLayer).shared_experts.w1.weight",
                    "layers.\(ffnLayer).shared_experts.w2.weight",
                ]
                shortcut = [
                    "layers.\(ffnLayer).shortcut_moe_pre_norm.weight",
                    "layers.\(ffnLayer).shortcut_moe_reader.read_logit",
                ]
            case .none:
                break
            }
            ffnNorm = "layers.\(ffnLayer).ffn_norm.weight"
            let ffnConnectionPrefix = "layers.\(ffnLayer).ffn_connection"
            ffnConnection = [
                "\(ffnConnectionPrefix).reader.read_logit",
                "\(ffnConnectionPrefix).writer.write_logit",
                "\(ffnConnectionPrefix).writer.discount.retention_logit",
            ]
        }
        return Mistral5NanoBlockTensorNames(
            block: block.block,
            mixer: block.mixer,
            ffn: block.ffn,
            mixerLayer: block.mixerLayer,
            ffnLayer: block.ffnLayer,
            attention: attention,
            attentionNorm: attentionNorm,
            attentionConnection: attentionConnection,
            ffnWeights: ffnWeights,
            ffnNorm: ffnNorm,
            ffnConnection: ffnConnection,
            moe: moe,
            shortcut: shortcut)
    }

    public static func allRequiredNames(
        geometry: Mistral5NanoModelGeometry
    ) -> [String] {
        globalNames() + geometry.blocks.flatMap {
            blockNames(for: $0).requiredTensors
        }
    }

    public static func validate(
        geometry: Mistral5NanoModelGeometry,
        tensorShards: [String: Mistral5NanoTensorShard]
    ) throws {
        let missing = allRequiredNames(geometry: geometry).filter {
            tensorShards[$0] == nil
        }
        guard missing.isEmpty else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "missing Mistral tensor names: \(missing.joined(separator: ", "))")
        }
    }
}
