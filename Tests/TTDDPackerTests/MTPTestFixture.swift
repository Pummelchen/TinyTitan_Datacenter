import Foundation
import TTDDCore
@testable import TTDDPacker

struct MTPTestTensor {
    let name: String
    let shape: [UInt32]
    let dtype: String
    let payload: Data

    init(name: String, shape: [UInt32], dtype: String = "BF16", seed: UInt8) {
        self.name = name
        self.shape = shape
        self.dtype = dtype
        let count = shape.reduce(1) { $0 * Int($1) } * 2
        payload = Data((0..<count).map { UInt8(truncatingIfNeeded: $0 &* 37 &+ Int(seed)) })
    }
}

struct MTPTestFixture {
    let url: URL
    let tensors: [MTPTestTensor]
    let digest: TTDDCore.Digest

    static let names = [
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.hyper_connection_mixer.hc_norm.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.attn_hyper_connection.hc_norm.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.mlp.experts.down_proj",
        "mtp.layers.0.mlp.experts.gate_up_proj",
        "mtp.layers.0.mlp.gate.weight",
        "mtp.layers.0.mlp.shared_expert.down_proj.weight",
        "mtp.layers.0.mlp.shared_expert.gate_proj.weight",
        "mtp.layers.0.mlp.shared_expert.up_proj.weight",
        "mtp.layers.0.mlp.shared_expert_gate.weight",
        "mtp.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "mtp.layers.0.mlp_hyper_connection.hc_norm.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "mtp.layers.0.self_attn.indexer.k_layernorm.weight",
        "mtp.layers.0.self_attn.indexer.q_layernorm.weight",
        "mtp.layers.0.self_attn.k_norm.weight",
        "mtp.layers.0.self_attn.k_proj.weight",
        "mtp.layers.0.self_attn.o_proj.weight",
        "mtp.layers.0.self_attn.q_norm.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.v_proj.weight",
        "mtp.pre_fc_norm_embedding.weight",
        "mtp.pre_fc_norm_hidden.weight",
    ]

    static var tensors: [MTPTestTensor] {
        names.enumerated().map { index, name in
            let shape: [UInt32]
            switch name {
            case "mtp.layers.0.mlp.experts.gate_up_proj": shape = [2, 3, 4]
            case "mtp.layers.0.mlp.experts.down_proj": shape = [2, 4, 3]
            case "mtp.pre_fc_norm_hidden.weight": shape = [4]
            default: shape = [2, 2]
            }
            return MTPTestTensor(name: name, shape: shape, seed: UInt8(index + 1))
        }
    }

    static func make(
        url: URL,
        tensors: [MTPTestTensor] = tensors,
        rawHeader: String? = nil,
        truncateBy: Int = 0
    ) throws -> MTPTestFixture {
        let header: Data
        if let rawHeader {
            header = Data(rawHeader.utf8)
        } else {
            var cursor = 0
            var object: [String: Any] = ["__metadata__": ["format": "pt", "source": "synthetic"]]
            for tensor in tensors {
                let end = cursor + tensor.payload.count
                object[tensor.name] = [
                    "dtype": tensor.dtype,
                    "shape": tensor.shape,
                    "data_offsets": [cursor, end],
                ]
                cursor = end
            }
            header = try JSONSerialization.data(withJSONObject: object, options: [.sortedKeys])
        }
        var file = Data()
        withUnsafeBytes(of: UInt64(header.count).littleEndian) { file.append(contentsOf: $0) }
        file.append(header)
        for tensor in tensors { file.append(tensor.payload) }
        if truncateBy > 0 { file.removeLast(truncateBy) }
        try file.write(to: url)
        return MTPTestFixture(url: url, tensors: tensors, digest: TTDDCore.Digest.sha256(file))
    }

    static func configuration(
        digest: TTDDCore.Digest,
        baseTensorCount: Int = 2,
        tensors: [MTPTestTensor] = tensors
    ) -> MTPIntegrationConfiguration {
        var configuration = MTPIntegrationConfiguration.production
        configuration.expectedMTPDigest = digest
        configuration.expectedBase = MTPBaseExpectation(
            modelID: "synthetic-qwen38",
            family: "qwen38flash",
            numLayers: 1,
            expertsPerLayer: 1,
            hiddenSize: 64,
            intermediateSize: 64,
            expertStride: 16_384,
            vocabSize: 16,
            numHeads: 24,
            numKVHeads: 2,
            fullHeadDim: 256,
            linearNumKHeads: 16,
            linearNumVHeads: 48,
            linearKeyHeadDim: 128,
            linearValueHeadDim: 128,
            residentTensorCount: baseTensorCount
        )
        configuration.expectedMTPShapes = Dictionary(uniqueKeysWithValues: tensors.map { ($0.name, $0.shape) })
        configuration.mtpSource = "synthetic-test"
        configuration.verificationTimestamp = "2026-11-29T00:00:00Z"
        return configuration
    }

    static func rawHeader(_ entries: [String]) -> String {
        "{" + entries.joined(separator: ",") + "}"
    }

    static func descriptor(
        name: String,
        shape: [UInt32] = [2, 2],
        dtype: String = "BF16",
        offsets: String = "0,8"
    ) -> String {
        let dimensions = shape.map(String.init).joined(separator: ",")
        return "\"\(name)\":{\"dtype\":\"\(dtype)\",\"shape\":[\(dimensions)],\"data_offsets\":[\(offsets)]}"
    }
}
