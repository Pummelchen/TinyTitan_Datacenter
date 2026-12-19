import Foundation
import MetalBackend
import Package

public struct Mistral5NanoBatch4BlockSnapshot: Sendable {
    public let gdp: Mistral5NanoGDPStateSnapshot?
    public let sparse: Mistral5NanoSparseMQADCPAllVisibleSnapshot?
}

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
    private let denseFFNSingle: Mistral5NanoClampedFFN?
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
            self.denseFFNSingle = try Mistral5NanoClampedFFN(context: resolved)
            self.moeFFN = nil
            self.moeFFNBatch = nil
        case .moe:
            self.denseFFN = nil
            self.denseFFNSingle = nil
            self.moeFFN = try Mistral5NanoMoEFFN(context: resolved)
            self.moeFFNBatch = try Mistral5NanoMoEFFNBatch4(context: resolved)
        case .none:
            self.denseFFN = nil
            self.denseFFNSingle = nil
            self.moeFFN = nil
            self.moeFFNBatch = nil
        }
    }

    public func reset() {
        gdpAttention?.resetState()
        sparseAttention?.reset()
    }

    public func snapshotState() throws -> Mistral5NanoBatch4BlockSnapshot {
        Mistral5NanoBatch4BlockSnapshot(
            gdp: gdpAttention?.snapshotState(),
            sparse: try sparseAttention?.snapshotAllVisibleState())
    }

    public func restoreState(
        _ snapshot: Mistral5NanoBatch4BlockSnapshot
    ) throws {
        if let gdp = snapshot.gdp, let gdpAttention {
            try gdpAttention.restoreState(gdp)
        }
        if let sparse = snapshot.sparse, let sparseAttention {
            try sparseAttention.restoreAllVisibleState(sparse)
        }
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
        let prefetchA = Mistral5NanoExpertPrefetch()
        let prefetchB = Mistral5NanoExpertPrefetch()
        let prefetchC = Mistral5NanoExpertPrefetch()
        let prefetchD = Mistral5NanoExpertPrefetch()
        var preparedMoE: Mistral5NanoBatch4MoEPrepared?
        var pendingMoE: Mistral5NanoBatch4PendingExperts?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, _ in
            guard input.count == 4 * hidden else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch4 attention input must contain four tokens")
            }
            let inputs = (0..<4).map {
                Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
            }
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFNBatch, shortcut.count == 4 * hidden
            {
                let shortcuts = (0..<4).map {
                    Array(shortcut[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                let prepared = try moeFFNBatch.prepare(
                    shortcuts: shortcuts, weights: moeWeights)
                prefetchA.start(
                    ids: prepared.routing[0].expertIDs, recordAt: recordA)
                prefetchB.start(
                    ids: prepared.routing[1].expertIDs, recordAt: recordB)
                prefetchC.start(
                    ids: prepared.routing[2].expertIDs, recordAt: recordC)
                prefetchD.start(
                    ids: prepared.routing[3].expertIDs, recordAt: recordD)
                preparedMoE = prepared
                pendingMoE = moeFFNBatch.startRoutedExperts(
                    prepared: prepared,
                    recordA: { [prefetchA] in {
                        try prefetchA.wait()
                    } },
                    recordB: { [prefetchB] in {
                        try prefetchB.wait()
                    } },
                    recordC: { [prefetchC] in {
                        try prefetchC.wait()
                    } },
                    recordD: { [prefetchD] in {
                        try prefetchD.wait()
                    } })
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
                    guard let prepared = preparedMoE, let pending = pendingMoE else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch4 MoE expert work was not prepared")
                    }
                    let local = try moeFFNBatch.localWithPending(
                        ffnInputs: ffnInputs, weights: moeWeights,
                        prepared: prepared, pending: pending)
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

    /// Single-token prefix step on the same stateful attention caches used by
    /// the batch4 path.
    public func forwardSingle(
        streams: Data, position: Int,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        recordAt: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> Data {
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "single batch4 block weights or collectives do not match")
        }
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, _ in
            let local: [Float]
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                local = try gdpAttention.decode(
                    input: input, weights: attentionWeights)
            case .sparse(let attentionWeights):
                guard let sparseAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let stage = try sparseAttention.stage(
                    input: input, position: position, topK: 2048,
                    weights: attentionWeights,
                    allVisible: position + 1 <= 2048)
                guard position + 1 <= 2048 else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "batch4 single prefix requires all-visible context")
                }
                let partial = try sparseAttention.finalizeAllVisible(stage: stage)
                local = try sparseAttention.applyLocalOutputProjection(
                    attended: partial.attended, weights: attentionWeights)
            }
            return try collectives.allReduce(
                local, layer: block.block, phase: .attention)
        }
        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFNSingle else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense batch4 block")
                    }
                    let local = try denseFFNSingle.forward(
                        input: input, weights: denseWeights)
                    return try collectives.allReduce(
                        local, layer: block.block, phase: .ffn)
                case .moe(let moeWeights):
                    guard let moeFFN, let shortcut else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch4 single MoE requires a shortcut")
                    }
                    let local = try moeFFN.local(
                        ffnInput: input, shortcut: shortcut,
                        weights: moeWeights, recordAt: recordAt)
                    let combined = local.routedLatent + local.sharedHidden
                    let reduced = try collectives.allReduce(
                        combined, layer: block.block, phase: .ffn)
                    let latentCount = local.routedLatent.count
                    return try moeFFN.finish(
                        routedLatentReduced: Array(reduced[0..<latentCount]),
                        sharedHidden: Array(reduced[latentCount...]),
                        weights: moeWeights)
                }
            }
        } else {
            ffnUpdate = nil
        }
        return try decoder.forward(
            streams: streams,
            attention: weights.wide.attention,
            ffn: weights.wide.ffn,
            shortcut: weights.wide.shortcut,
            attentionUpdate: attentionUpdate,
            ffnUpdate: ffnUpdate)
    }
}
