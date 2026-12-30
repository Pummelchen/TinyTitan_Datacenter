import Foundation
import Core

public enum MTPIntegrationError: Error, Sendable, CustomStringConvertible {
    case rejected(String)
    case outputAlreadyExists(String)
    case ioFailed(String)

    public var description: String {
        switch self {
        case .rejected(let message): message
        case .outputAlreadyExists(let path): "output already exists: \(path)"
        case .ioFailed(let message): message
        }
    }
}

public struct MTPIntegrationResult: Sendable {
    public let outputDirectory: URL
    public let modelID: String
    public let sourceRevision: String
    public let tensorCount: Int
    public let manifestSHA256: Core.Digest
}

struct MTPBaseExpectation: Sendable {
    var modelID: String
    var family: String
    var numLayers: Int
    var expertsPerLayer: Int
    var hiddenSize: Int
    var intermediateSize: Int
    var expertStride: UInt64
    var vocabSize: Int
    var numHeads: Int
    var numKVHeads: Int
    var fullHeadDim: Int
    var linearNumKHeads: Int
    var linearNumVHeads: Int
    var linearKeyHeadDim: Int
    var linearValueHeadDim: Int
    var residentTensorCount: Int
}

struct MTPIntegrationConfiguration: Sendable {
    var expectedMTPDigest: Core.Digest
    var expectedBase: MTPBaseExpectation
    var expectedMTPShapes: [String: [UInt32]]
    var mtpSource: String
    var verificationTimestamp: String?

    static let officialMTPDigest = Core.Digest(
        sha256Words: (
            0xfc2df58dee2bfa2d, 0x7e3e73c0f0b2b7ef, 0x403501d4441886d5, 0xbb7c82f1b73f623b
        ))

    static let production = MTPIntegrationConfiguration(
        expectedMTPDigest: officialMTPDigest,
        expectedBase: MTPBaseExpectation(
            modelID: "qwen3.8-flash-next-8bitrest",
            family: "qwen38flash",
            numLayers: 48,
            expertsPerLayer: 512,
            hiddenSize: 2_560,
            intermediateSize: 640,
            expertStride: 2_768_896,
            vocabSize: 248_320,
            numHeads: 24,
            numKVHeads: 2,
            fullHeadDim: 256,
            linearNumKHeads: 16,
            linearNumVHeads: 48,
            linearKeyHeadDim: 128,
            linearValueHeadDim: 128,
            residentTensorCount: 1_079
        ),
        expectedMTPShapes: [
            "mtp.fc_embedding.weight": [2560, 2560],
            "mtp.fc_hidden.weight": [2560, 2560],
            "mtp.hyper_connection_mixer.hc_norm.weight": [10240],
            "mtp.hyper_connection_mixer.input_mix_weight_down.weight": [320, 10240],
            "mtp.hyper_connection_mixer.input_mix_weight_up.weight": [10240, 320],
            "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight": [4, 10240],
            "mtp.layers.0.attn_hyper_connection.hc_norm.weight": [10240],
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight": [320, 10240],
            "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight": [10240, 320],
            "mtp.layers.0.mlp.experts.down_proj": [512, 2560, 640],
            "mtp.layers.0.mlp.experts.gate_up_proj": [512, 1280, 2560],
            "mtp.layers.0.mlp.gate.weight": [512, 2560],
            "mtp.layers.0.mlp.shared_expert.down_proj.weight": [2560, 640],
            "mtp.layers.0.mlp.shared_expert.gate_proj.weight": [640, 2560],
            "mtp.layers.0.mlp.shared_expert.up_proj.weight": [640, 2560],
            "mtp.layers.0.mlp.shared_expert_gate.weight": [1, 2560],
            "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight": [4, 10240],
            "mtp.layers.0.mlp_hyper_connection.hc_norm.weight": [10240],
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight": [320, 10240],
            "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight": [10240, 320],
            "mtp.layers.0.self_attn.indexer.index_qk_proj.weight": [640, 2560],
            "mtp.layers.0.self_attn.indexer.k_layernorm.weight": [128],
            "mtp.layers.0.self_attn.indexer.q_layernorm.weight": [128],
            "mtp.layers.0.self_attn.k_norm.weight": [256],
            "mtp.layers.0.self_attn.k_proj.weight": [512, 2560],
            "mtp.layers.0.self_attn.o_proj.weight": [2560, 6144],
            "mtp.layers.0.self_attn.q_norm.weight": [256],
            "mtp.layers.0.self_attn.q_proj.weight": [12288, 2560],
            "mtp.layers.0.self_attn.v_proj.weight": [512, 2560],
            "mtp.pre_fc_norm_embedding.weight": [2560],
            "mtp.pre_fc_norm_hidden.weight": [10240]
        ],
        mtpSource: "Qwen/Qwen3.8-Flash-Next",
        verificationTimestamp: nil
    )
}
