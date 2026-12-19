import Foundation
import Metal
import MetalBackend
import Package

/// Typed view of the checkpoint's depth-3 sequential MTP head. The MTP layer
/// is one SparseMQA + shortcut-latent-MoE block, plus the Eagle input
/// projection and megatron input/output norms.
public struct Mistral5NanoMTPWeights: Sendable {
    public let inputLinear: Data          // [3072, 6144] BF16
    public let normE: Data                // [3072] BF16
    public let normH: Data                // [3072] BF16
    public let norm: Data                 // [3072] BF16
    public let attentionNorm: Data        // [3072] BF16
    public let ffnNorm: Data              // [3072] BF16
    public let shortcutMoEPreNorm: Data   // [3072] BF16
    public let attention: Mistral5NanoSparseMQAWeights
    public let moe: Mistral5NanoMoEFFNWeights
}

public final class Mistral5NanoMTPLoader {
    private let tensorAt: (String) throws -> Data

    public init(reader: Mistral5NanoPackageReader) {
        self.tensorAt = { try reader.readTensorBytes(named: $0) }
    }

    public func load() throws -> Mistral5NanoMTPWeights {
        let prefix = "mtp_layers.0"
        let attentionPrefix = "\(prefix).attention"
        let indexerPrefix = "\(attentionPrefix).indexer"
        let attention = Mistral5NanoSparseMQAWeights(
            attention: Mistral5NanoSparseAttentionWeights(
                wq: try tensorAt("\(attentionPrefix).wq.weight"),
                wk: try tensorAt("\(attentionPrefix).wk.weight"),
                wv: try tensorAt("\(attentionPrefix).wv.weight"),
                wo: try tensorAt("\(attentionPrefix).wo.weight")),
            indexer: Mistral5NanoIndexerWeights(
                qInputNormWeight: try tensorAt("\(indexerPrefix).q_input_norm.weight"),
                qInputNormBias: try tensorAt("\(indexerPrefix).q_input_norm.bias"),
                wqB: try tensorAt("\(indexerPrefix).wq_b.weight"),
                wk: try tensorAt("\(indexerPrefix).wk.weight"),
                kNormWeight: try tensorAt("\(indexerPrefix).k_norm.weight"),
                kNormBias: try tensorAt("\(indexerPrefix).k_norm.bias"),
                weightsProj: try tensorAt("\(indexerPrefix).weights_proj.weight")))
        let routerBiases = try float32Values(
            try tensorAt("\(prefix).router_biases"))
        let routed = Mistral5NanoRoutedMoEWeights(
            gate: try tensorAt("\(prefix).gate.weight"),
            routerBiases: routerBiases,
            down: try tensorAt("\(prefix).routed_expert_down_proj.weight"),
            latentNorm: try tensorAt("\(prefix).routed_expert_norm.weight"),
            up: try tensorAt("\(prefix).routed_expert_up_proj.weight"))
        let shared = Mistral5NanoClampedFFNWeights(
            w1: try tensorAt("\(prefix).shared_experts.w1.weight"),
            w2: try tensorAt("\(prefix).shared_experts.w2.weight"),
            localIntermediateSize:
                Mistral5NanoModelGeometry.expertHiddenSize
                / Mistral5NanoModelGeometry.ranks)
        return Mistral5NanoMTPWeights(
            inputLinear: try tensorAt("mtp_linear.weight"),
            normE: try tensorAt("mtp_norm_e.weight"),
            normH: try tensorAt("mtp_norm_h.weight"),
            norm: try tensorAt("mtp_norm.weight"),
            attentionNorm: try tensorAt("\(prefix).attention_norm.weight"),
            ffnNorm: try tensorAt("\(prefix).ffn_norm.weight"),
            shortcutMoEPreNorm: try tensorAt(
                "\(prefix).shortcut_moe_pre_norm.weight"),
            attention: attention,
            moe: Mistral5NanoMoEFFNWeights(routed: routed, shared: shared))
    }

    private func float32Values(_ data: Data) throws -> [Float] {
        guard data.count % MemoryLayout<Float>.stride == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "router bias data is not float32 aligned")
        }
        return data.withUnsafeBytes { raw in
            (0..<(data.count / 4)).map {
                raw.loadUnaligned(fromByteOffset: $0 * 4, as: Float.self)
            }
        }
    }
}

/// Eagle input projection: normE(embedding) || normH(hidden) -> mtp_linear.
public final class Mistral5NanoMTPInputProjection {
    private let norm: Mistral5NanoRMSNormKernel
    private let linear: Mistral5NanoBF16LinearKernel
    private let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

    public init(context: MetalContext? = nil) throws {
        self.norm = try Mistral5NanoRMSNormKernel(context: context)
        self.linear = try Mistral5NanoBF16LinearKernel(context: context)
    }

    public func project(
        embedding: [Float], hidden: [Float], weights: Mistral5NanoMTPWeights
    ) throws -> [Float] {
        guard embedding.count == Mistral5NanoModelGeometry.hiddenSize,
            hidden.count == Mistral5NanoModelGeometry.hiddenSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "MTP inputs must each have 3072 elements")
        }
        let normedEmbedding = try norm.norm(
            input: embedding, weightBF16: weights.normE, eps: eps)
        let normedHidden = try norm.norm(
            input: hidden, weightBF16: weights.normH, eps: eps)
        let projected = try linear.gemv(
            weights: weights.inputLinear,
            input: normedEmbedding + normedHidden,
            rows: Mistral5NanoModelGeometry.hiddenSize,
            columns: 2 * Mistral5NanoModelGeometry.hiddenSize)
        return projected
    }
}

public struct Mistral5NanoMTPBlockSnapshot: Sendable {
    public let sparse: Mistral5NanoSparseMQADCPAllVisibleSnapshot
    public let nextPosition: Int
}

/// One depth step of the MTP decoder: Eagle input projection, SparseMQA,
/// pre-attention shortcut latent MoE, and the megatron output norm.
public final class Mistral5NanoMTPBlock {
    private let context: MetalContext
    private let projection: Mistral5NanoMTPInputProjection
    private let norm: Mistral5NanoRMSNormKernel
    private let sparseAttention: Mistral5NanoSparseMQADCP
    private let moeFFN: Mistral5NanoMoEFFN
    private var nextPosition = 0
    private let topK = 2048
    private let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

    public init(
        rank: Int, worldSize: Int = Mistral5NanoModelGeometry.ranks,
        context: MetalContext? = nil
    ) throws {
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.projection = try Mistral5NanoMTPInputProjection(context: resolved)
        self.norm = try Mistral5NanoRMSNormKernel(context: resolved)
        self.sparseAttention = try Mistral5NanoSparseMQADCP(
            rank: rank, worldSize: worldSize, context: resolved)
        self.moeFFN = try Mistral5NanoMoEFFN(context: resolved)
    }

    public func reset() {
        nextPosition = 0
        sparseAttention.reset()
    }

    /// Short-context (<2048) all-visible snapshot. It snapshots the replicated
    /// MTP KV and position counters; the DCP-local shadow cache/indexer is not
    /// restored, so this is for iterative draft rollback in the all-visible
    /// regime only.
    public func snapshotAllVisibleState() throws -> Mistral5NanoMTPBlockSnapshot {
        Mistral5NanoMTPBlockSnapshot(
            sparse: try sparseAttention.snapshotAllVisibleState(),
            nextPosition: nextPosition)
    }

    public func restoreAllVisibleState(
        _ snapshot: Mistral5NanoMTPBlockSnapshot
    ) throws {
        try sparseAttention.restoreAllVisibleState(snapshot.sparse)
        nextPosition = snapshot.nextPosition
    }

    public func forward(
        embedding: [Float], hidden: [Float], position: Int,
        weights: Mistral5NanoMTPWeights,
        collectives: Mistral5NanoCollectives,
        expertRecordAt: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> [Float] {
        guard position == nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "MTP positions must be processed sequentially")
        }
        nextPosition += 1
        let x = try projection.project(
            embedding: embedding, hidden: hidden, weights: weights)
        let routedInput = try norm.norm(
            input: x, weightBF16: weights.shortcutMoEPreNorm, eps: eps)
        let down = try moeFFN.startDown(
            weights: weights.moe, shortcut: routedInput)
        let routing = try moeFFN.routing(
            weights: weights.moe, shortcut: routedInput)
        let prefetch = Mistral5NanoExpertPrefetch()
        prefetch.start(ids: routing.expertIDs, recordAt: expertRecordAt)
        let experts = moeFFN.startRoutedExperts(
            weights: weights.moe, routing: routing,
            records: { try prefetch.wait() }, down: down)
        let normedAttention = try norm.norm(
            input: x, weightBF16: weights.attentionNorm, eps: eps)
        let stage = try sparseAttention.stage(
            input: normedAttention, position: position, topK: topK,
            weights: weights.attention,
            allVisible: position + 1 <= topK)
        let attended: [Float]
        if position + 1 <= topK,
            sparseAttention.replicatedReady(for: position + 1)
        {
            let partial = try sparseAttention.finalizeAllVisible(stage: stage)
            attended = partial.attended
        } else {
            let global: [Int]
            let queries: [Float]
            if position + 1 <= topK {
                global = Array(0...position)
                queries = try collectives.allGatherQueries(stage.attentionQuery)
            } else {
                let gathered = try collectives.gatherSparseStage(
                    localCandidates: stage.candidates,
                    localQuery: stage.attentionQuery, topK: topK)
                global = gathered.globalTopK
                queries = gathered.allQueries
            }
            let partial = try sparseAttention.finalize(
                stage: stage, globalTopK: global, allQueries: queries)
            let partials = try collectives.allGatherSparsePartials(partial)
            attended = try Mistral5NanoLSECombine.combine(
                outputs: partials.map(\.attended),
                lseValues: partials.map(\.lse), headDim: 256)
        }
        let localAttention = try sparseAttention.applyLocalOutputProjection(
            attended: attended, weights: weights.attention)
        let attentionOut = try collectives.allReduce(
            localAttention, layer: 254, phase: .attention)
        let residualPost = zip(x, attentionOut).map { $0 + $1 }
        let normedFFN = try norm.norm(
            input: residualPost, weightBF16: weights.ffnNorm, eps: eps)
        let moeOut = try moeFFN.forwardCombined(
            ffnInput: normedFFN, shortcut: routedInput,
            weights: weights.moe, routing: routing, experts: experts,
            allReduce: {
                try collectives.allReduce($0, layer: 253, phase: .ffn)
            })
        let output = zip(residualPost, moeOut).map { $0 + $1 }
        return try norm.norm(
            input: output, weightBF16: weights.norm, eps: eps)
    }
}
