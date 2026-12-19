import Foundation
import MetalBackend
import Package

/// Four-position shared-sequence decoder block using the batch4 GDP/sparse-MQA,
/// dense-FFN, and local-MoE stages. Reductions use two exact paired allreduces.
public final class Mistral5NanoBatch4BlockExecutor {
    public let block: Mistral5NanoModelGeometry.Block
    public let rank: Int
    public let worldSize: Int

    private let decoder: Mistral5NanoDecoderBlock
    private let gdpAttention: Mistral5NanoGDPAttention?
    private let sparseAttention: Mistral5NanoSparseMQADCP?
    private let denseFFN: Mistral5NanoClampedFFNBatch4?
    private let moeFFN: Mistral5NanoMoEFFN?
    private let moeFFNBatch: Mistral5NanoMoEFFNBatch4?

    public init(
        block: Mistral5NanoModelGeometry.Block,
        rank: Int, worldSize: Int = Mistral5NanoModelGeometry.ranks,
        context: MetalContext? = nil, kvCacheDirectory: URL? = nil
    ) throws {
        self.block = block
        self.rank = rank
        self.worldSize = worldSize
        let resolved = try context ?? MetalContext()
        self.decoder = try Mistral5NanoDecoderBlock(context: resolved)
        if case .gdp = block.mixer {
            self.gdpAttention = try Mistral5NanoGDPAttention(context: resolved)
            self.sparseAttention = nil
        } else {
            self.gdpAttention = nil
            var storage: (any Mistral5NanoKVCacheStorage)?
            if let kvCacheDirectory {
                storage = try Mistral5NanoFileKVCacheStorage(
                    url: kvCacheDirectory.appendingPathComponent(
                        "block-\(block.block).kv"),
                    maximumRows:
                        Mistral5NanoModelGeometry.contextLength / worldSize)
            }
            self.sparseAttention = try Mistral5NanoSparseMQADCP(
                rank: rank, worldSize: worldSize, context: resolved,
                kvStorage: storage)
        }
        switch block.ffn {
        case .dense:
            self.denseFFN = try Mistral5NanoClampedFFNBatch4(context: resolved)
            self.moeFFN = nil
            self.moeFFNBatch = nil
        case .moe:
            self.denseFFN = nil
            self.moeFFN = try Mistral5NanoMoEFFN(context: resolved)
            self.moeFFNBatch = try Mistral5NanoMoEFFNBatch4(context: resolved)
        case .none:
            self.denseFFN = nil
            self.moeFFN = nil
            self.moeFFNBatch = nil
        }
    }

    public func reset() {
        gdpAttention?.resetState()
        sparseAttention?.reset()
    }

    private func reduce4(
        _ values: [[Float]], layer: Int, phase: Mistral5NanoReductionPhase,
        collectives: Mistral5NanoCollectives
    ) throws -> [[Float]] {
        let first = try collectives.allReducePair(
            values[0], values[1], layer: layer, phase: phase)
        let second = try collectives.allReducePair(
            values[2], values[3], layer: layer, phase: phase)
        return [first.first, first.second, second.first, second.second]
    }

    public func forward(
        streams: Data, position: Int,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        recordA: @escaping Mistral5NanoExpertRecordProvider,
        recordB: @escaping Mistral5NanoExpertRecordProvider,
        recordC: @escaping Mistral5NanoExpertRecordProvider,
        recordD: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> Data {
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch4 block weights or collectives do not match")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, _ in
            guard input.count == 4 * hidden else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch4 attention input must contain four tokens")
            }
            let inputs = (0..<4).map {
                Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
            }
            let outputs: [[Float]]
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                outputs = try gdpAttention.decodeBatch4(
                    inputs: inputs, weights: attentionWeights)
            case .sparse(let attentionWeights):
                guard let sparseAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let partials = try sparseAttention.forwardBatchAllVisible4(
                    inputs: inputs, position: position,
                    weights: attentionWeights)
                outputs = try partials.map {
                    try sparseAttention.applyLocalOutputProjection(
                        attended: $0.attended, weights: attentionWeights)
                }
            }
            let reduced = try reduce4(
                outputs, layer: block.block, phase: .attention,
                collectives: collectives)
            return reduced.flatMap { $0 }
        }
        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                guard input.count == 4 * hidden else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "batch4 FFN input must contain four tokens")
                }
                let ffnInputs = (0..<4).map {
                    Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFN else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense batch4 block")
                    }
                    let local = try denseFFN.forward(
                        inputs: ffnInputs, weights: denseWeights)
                    let reduced = try reduce4(
                        local, layer: block.block, phase: .ffn,
                        collectives: collectives)
                    return reduced.flatMap { $0 }
                case .moe(let moeWeights):
                    guard let moeFFN, let moeFFNBatch, let shortcut,
                        shortcut.count == 4 * hidden
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch4 MoE requires four shortcut inputs")
                    }
                    let shortcuts = (0..<4).map {
                        Array(shortcut[($0 * hidden)..<(($0 + 1) * hidden)])
                    }
                    let local = try moeFFNBatch.local(
                        ffnInputs: ffnInputs, shortcuts: shortcuts,
                        weights: moeWeights,
                        recordA: recordA, recordB: recordB,
                        recordC: recordC, recordD: recordD)
                    let combined = (0..<4).map {
                        local.routedLatent[$0] + local.sharedHidden[$0]
                    }
                    let reduced = try reduce4(
                        combined, layer: block.block, phase: .ffn,
                        collectives: collectives)
                    let latentCount = local.routedLatent[0].count
                    var outputs: [[Float]] = []
                    for token in 0..<4 {
                        let routedLatent = Array(reduced[token][0..<latentCount])
                        let shared = Array(reduced[token][latentCount...])
                        outputs.append(try moeFFN.finish(
                            routedLatentReduced: routedLatent,
                            sharedHidden: shared, weights: moeWeights))
                    }
                    return outputs.flatMap { $0 }
                }
            }
        } else {
            ffnUpdate = nil
        }
        return try decoder.forwardBatch(
            streams: streams,
            attention: weights.wide.attention,
            ffn: weights.wide.ffn,
            shortcut: weights.wide.shortcut,
            attentionUpdate: attentionUpdate,
            ffnUpdate: ffnUpdate)
    }
}
