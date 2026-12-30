import Foundation

/// Validated source-side Mistral 5 Nano configuration.
///
/// The runtime uses the stricter `fast` split package for weights, but it must
/// still agree with the official source `params.json` on geometry, routing,
/// DSA sharing, and quantization semantics.
public struct Mistral5NanoModelParams: Decodable, Equatable, Sendable {
    public struct MoE: Decodable, Equatable, Sendable {
        public let expertParallel: Int
        public let expertModelParallel: Int
        public let routeEveryN: Int
        public let firstKDenseReplace: Int
        public let numExperts: Int
        public let numExpertsPerTok: Int
        public let numExpertGroups: Int
        public let numExpertGroupsPerTok: Int
        public let routedScale: Double
        public let expertHiddenDim: Int
        public let numSharedExperts: Int
        public let expertLatentDim: Int
        public let expertLatentRmsNorm: Bool
        public let shortcutMoePos1: Bool
        public let expertsFakeQuant: String
        public let renormStrategy: String
        public let useLoadBalancingBias: Bool
        public let routerBiasSpace: String
    }

    public struct GDP: Decodable, Equatable, Sendable {
        public struct Decay: Decodable, Equatable, Sendable {
            public let activation: String
            public let lowerBound: Double?
        }

        public let nQkHeads: Int
        public let nVHeads: Int
        public let qkHeadDim: Int
        public let vHeadDim: Int
        public let convKernelSize: Int
        public let outputGate: String
        public let decay: Decay
        public let numHouseholder: Int
    }

    public struct DSA: Decodable, Equatable, Sendable {
        public let topk: Int
        public let nHeads: Int
        public let headDim: Int
        public let ropeHeadDim: Int
        public let matchNope: Bool
        public let ssmaxScaling: Bool
        public let normEps: Double
        public let sharing: String
        public let fp8Indexer: Bool
        public let fp8KvCache: Bool
    }

    public struct Residual: Decodable, Equatable, Sendable {
        public struct Retention: Decodable, Equatable, Sendable {
            public let initial: Double
            public let maxForget: Double

            private enum CodingKeys: String, CodingKey {
                case initial = "init"
                case maxForget = "maxForget"
            }
        }

        public struct WideResidual: Decodable, Equatable, Sendable {
            public let numResiduals: Int
            public let wideEmbedding: Bool
            public let writeInitScale: Double
            public let retention: Retention
        }

        public let residualDiscount: Double?
        public let wideResidual: WideResidual
    }

    public struct VisionEncoder: Decodable, Equatable, Sendable {
        public let imageTokenId: Int
        public let imageBreakTokenId: Int
        public let imageEndTokenId: Int
        public let intermediateSize: Int
        public let numHiddenLayers: Int
        public let numAttentionHeads: Int
        public let mmProjectorId: String
        public let spatialMergeSize: Int
        public let hiddenSize: Int
        public let numChannels: Int
        public let imageSize: Int
        public let maxImageSize: Int
        public let patchSize: Int
        public let ropeTheta: Double
        public let addPreMmProjectorLayerNorm: Bool
        public let adapterBias: Bool
        public let projectorGeluTanhApproximate: Bool
    }

    public struct MTP: Decodable, Equatable, Sendable {
        public let nLayers: Int
        public let depth: Int
        public let isMoe: Bool
    }

    public struct Quantization: Decodable, Equatable, Sendable {
        public let qschemeAct: String
        public let qformatWeight: String
        public let qdynamicAct: Bool
        public let qschemeWeight: String
        public let useUe8M0ForQscales: Bool
        public let blockSizeOut: Int
        public let blockSizeIn: Int
        public let quantizeKvA: Bool
        public let qformatAct: String
        public let quantizeAttnProjections: Bool
        public let quantizeIndexerQProjection: Bool
    }

    public let dim: Int
    public let nLayers: Int
    public let headDim: Int
    public let hiddenDim: Int
    public let nHeads: Int
    public let nKvHeads: Int
    public let vocabSize: Int
    public let maxPositionEmbeddings: Int
    public let ropeTheta: Double
    public let normEps: Double
    public let ffnType: String
    public let squaredReluTanhClampScale: Double
    public let tiedEmbeddings: Bool
    public let unembLogitsInFp32: Bool
    public let hybridLayerPattern: String
    public let moe: MoE
    public let gdp: GDP
    public let dsa: DSA
    public let residual: Residual
    public let visionEncoder: VisionEncoder
    public let mtp: MTP?
    public let quantization: Quantization?

    public init(data: Data) throws {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        do {
            self = try decoder.decode(Self.self, from: data)
        } catch {
            throw Mistral5NanoPackageError.invalidManifest(
                "params.json decode failed: \(error)")
        }
        try validateConstants()
    }

    public init(reader: Mistral5NanoPackageReader) throws {
        let data = try reader.readMetadataFile(named: "params.json")
        let params = try Self(data: data)
        try params.validate(cluster: reader.cluster)
        self = params
    }

    public func validate(cluster: Mistral5NanoClusterManifest) throws {
        var failures: [String] = []
        let blocks = cluster.architecture.blocks
        let reconstructed = blocks.map { block -> String in
            var value = block.mixer == "sparse" ? "*" : "M"
            if block.ffn == "moe" {
                value += "E"
            } else if block.ffn == "dense" {
                value += "-"
            }
            return value
        }.joined()
        if reconstructed != hybridLayerPattern {
            failures.append(
                "hybrid_layer_pattern differs from the split cluster geometry")
        }
        if hybridLayerPattern.count != nLayers {
            failures.append("hybrid_layer_pattern length != n_layers")
        }
        let sharing = dsa.sharing.split(
            separator: ",", omittingEmptySubsequences: false
        ).map(String.init)
        if sharing.count != nLayers {
            failures.append("dsa.sharing length != n_layers")
        } else {
            var expected = Array(repeating: "off", count: nLayers)
            for block in blocks where block.mixer == "sparse" {
                guard let first = block.sublayers.first, first >= 0, first < nLayers else {
                    failures.append("sparse block \(block.block) has invalid or missing sublayer")
                    continue
                }
                expected[first] = "full"
            }
            if sharing != expected {
                failures.append("dsa.sharing differs from the sparse indexer map")
            }
        }
        guard failures.isEmpty else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "params.json mismatch: \(failures.joined(separator: "; "))")
        }
    }

    private func validateConstants() throws {
        var failures: [String] = []
        func check(_ condition: Bool, _ name: String) {
            if !condition { failures.append(name) }
        }
        func close(_ lhs: Double, _ rhs: Double) -> Bool {
            abs(lhs - rhs) <= 1e-12
        }

        check(dim == 3072, "dim")
        check(nLayers == 72, "n_layers")
        check(headDim == 256, "head_dim")
        check(hiddenDim == 12_288, "hidden_dim")
        check(nHeads == 16, "n_heads")
        check(nKvHeads == 1, "n_kv_heads")
        check(vocabSize == 262_144, "vocab_size")
        check(maxPositionEmbeddings == 1_048_576, "max_position_embeddings")
        check(close(ropeTheta, 10_000), "rope_theta")
        check(close(normEps, 1e-5), "norm_eps")
        check(ffnType == "squared_relu", "ffn_type")
        check(close(squaredReluTanhClampScale, 16), "squared_relu_tanh_clamp_scale")
        check(!tiedEmbeddings, "tied_embeddings")
        check(unembLogitsInFp32, "unemb_logits_in_fp32")
        check(hybridLayerPattern.count == 72, "hybrid_layer_pattern")
        check(
            hybridLayerPattern.allSatisfy { "M*-E".contains($0) },
            "hybrid_layer_pattern alphabet")

        check(moe.expertParallel == 1, "moe.expert_parallel")
        check(moe.expertModelParallel == 1, "moe.expert_model_parallel")
        check(moe.routeEveryN == 1, "moe.route_every_n")
        check(moe.firstKDenseReplace == 0, "moe.first_k_dense_replace")
        check(moe.numExperts == 512, "moe.num_experts")
        check(moe.numExpertsPerTok == 10, "moe.num_experts_per_tok")
        check(moe.numExpertGroups == 1, "moe.num_expert_groups")
        check(moe.numExpertGroupsPerTok == 1, "moe.num_expert_groups_per_tok")
        check(close(moe.routedScale, 3.16), "moe.routed_scale")
        check(moe.expertHiddenDim == 4096, "moe.expert_hidden_dim")
        check(moe.numSharedExperts == 1, "moe.num_shared_experts")
        check(moe.expertLatentDim == 768, "moe.expert_latent_dim")
        check(moe.expertLatentRmsNorm, "moe.expert_latent_rms_norm")
        check(moe.shortcutMoePos1, "moe.shortcut_moe_pos1")
        check(moe.expertsFakeQuant == "mxfp4", "moe.experts_fake_quant")
        check(moe.renormStrategy == "NORMALIZED_SIGMOID", "moe.renorm_strategy")
        check(moe.useLoadBalancingBias, "moe.use_load_balancing_bias")
        check(moe.routerBiasSpace == "score", "moe.router_bias_space")

        check(gdp.nQkHeads == 24, "gdp.n_qk_heads")
        check(gdp.nVHeads == 24, "gdp.n_v_heads")
        check(gdp.qkHeadDim == 128, "gdp.qk_head_dim")
        check(gdp.vHeadDim == 64, "gdp.v_head_dim")
        check(gdp.convKernelSize == 4, "gdp.conv_kernel_size")
        check(gdp.outputGate == "mamba2", "gdp.output_gate")
        check(gdp.decay.activation == "softplus", "gdp.decay.activation")
        check(gdp.decay.lowerBound == nil, "gdp.decay.lower_bound")
        check(gdp.numHouseholder == 3, "gdp.num_householder")

        check(dsa.topk == 2048, "dsa.topk")
        check(dsa.nHeads == 4, "dsa.n_heads")
        check(dsa.headDim == 128, "dsa.head_dim")
        check(dsa.ropeHeadDim == 0, "dsa.rope_head_dim")
        check(dsa.matchNope, "dsa.match_nope")
        check(!dsa.ssmaxScaling, "dsa.ssmax_scaling")
        check(close(dsa.normEps, 1e-6), "dsa.norm_eps")
        check(dsa.fp8Indexer, "dsa.fp8_indexer")
        check(dsa.fp8KvCache, "dsa.fp8_kv_cache")

        check(residual.wideResidual.numResiduals == 3, "residual.wide_residual.num_residuals")
        check(!residual.wideResidual.wideEmbedding, "residual.wide_residual.wide_embedding")
        check(close(residual.wideResidual.writeInitScale, 0.01), "residual.write_init_scale")
        check(close(residual.wideResidual.retention.initial, 0.999), "residual.retention.init")
        check(close(residual.wideResidual.retention.maxForget, 0.1), "residual.retention.max_forget")

        check(visionEncoder.imageTokenId == 10, "vision.image_token_id")
        check(visionEncoder.imageBreakTokenId == 12, "vision.image_break_token_id")
        check(visionEncoder.imageEndTokenId == 13, "vision.image_end_token_id")
        check(visionEncoder.intermediateSize == 6144, "vision.intermediate_size")
        check(visionEncoder.numHiddenLayers == 30, "vision.num_hidden_layers")
        check(visionEncoder.numAttentionHeads == 16, "vision.num_attention_heads")
        check(visionEncoder.mmProjectorId == "patch_merge", "vision.mm_projector_id")
        check(visionEncoder.spatialMergeSize == 2, "vision.spatial_merge_size")
        check(visionEncoder.hiddenSize == 2048, "vision.hidden_size")
        check(visionEncoder.numChannels == 3, "vision.num_channels")
        check(visionEncoder.imageSize == 1540, "vision.image_size")
        check(visionEncoder.maxImageSize == 1540, "vision.max_image_size")
        check(visionEncoder.patchSize == 14, "vision.patch_size")
        check(close(visionEncoder.ropeTheta, 10_000), "vision.rope_theta")
        check(visionEncoder.addPreMmProjectorLayerNorm, "vision.add_pre_mm_projector_layer_norm")
        check(!visionEncoder.adapterBias, "vision.adapter_bias")
        check(visionEncoder.projectorGeluTanhApproximate, "vision.projector_gelu_tanh_approximate")

        if let mtp {
            check(mtp.nLayers == 1, "mtp.n_layers")
            check(mtp.depth == 3, "mtp.depth")
            check(mtp.isMoe, "mtp.is_moe")
        }
        if let quantization {
            check(quantization.qschemeAct == "BLOCK", "quantization.qscheme_act")
            check(quantization.qformatWeight == "fp8_e4m3", "quantization.qformat_weight")
            check(quantization.qdynamicAct, "quantization.qdynamic_act")
            check(quantization.qschemeWeight == "BLOCK", "quantization.qscheme_weight")
            check(quantization.useUe8M0ForQscales, "quantization.use_ue8m0_for_qscales")
            check(quantization.blockSizeOut == 1, "quantization.block_size_out")
            check(quantization.blockSizeIn == 32, "quantization.block_size_in")
            check(!quantization.quantizeKvA, "quantization.quantize_kv_a")
            check(quantization.qformatAct == "fp8_e4m3", "quantization.qformat_act")
            check(quantization.quantizeAttnProjections, "quantization.quantize_attn_projections")
            check(quantization.quantizeIndexerQProjection, "quantization.quantize_indexer_q_projection")
        }
        guard failures.isEmpty else {
            throw Mistral5NanoPackageError.invalidGeometry(
                "params.json constants differ: \(failures.joined(separator: ", "))")
        }
    }
}
