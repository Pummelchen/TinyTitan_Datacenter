import Foundation
import MetalBackend
import Package

public struct Mistral5NanoBatch2BlockSnapshot: Sendable {
    public let gdp: Mistral5NanoGDPStateSnapshot?
    public let sparse: Mistral5NanoSparseMQADCPAllVisibleSnapshot?
}

/// Two-position shared-sequence decoder block using the batch2 GDP/sparse-MQA,
/// dense-FFN and local-MoE kernels. The exact paired allreduce is used for
/// both attention and FFN reductions.
public final class Mistral5NanoBatch2BlockExecutor {
    public let block: Mistral5NanoModelGeometry.Block
    public let rank: Int
    public let worldSize: Int

    private let decoder: Mistral5NanoDecoderBlock
    private let gdpAttention: Mistral5NanoGDPAttention?
    private let sparseAttention: Mistral5NanoSparseMQADCP?
    private let denseFFN: Mistral5NanoClampedFFNBatch2?
    private let denseFFNSingle: Mistral5NanoClampedFFN?
    private let moeFFN: Mistral5NanoMoEFFN?
    private let moeFFNBatch: Mistral5NanoMoEFFNBatch2?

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
            self.denseFFN = try Mistral5NanoClampedFFNBatch2(context: resolved)
            self.denseFFNSingle = try Mistral5NanoClampedFFN(context: resolved)
            self.moeFFN = nil
            self.moeFFNBatch = nil
        case .moe:
            self.denseFFN = nil
            self.denseFFNSingle = nil
            self.moeFFN = try Mistral5NanoMoEFFN(context: resolved)
            self.moeFFNBatch = try Mistral5NanoMoEFFNBatch2(context: resolved)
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

    public func snapshotState() throws -> Mistral5NanoBatch2BlockSnapshot {
        Mistral5NanoBatch2BlockSnapshot(
            gdp: gdpAttention?.snapshotState(),
            sparse: try sparseAttention?.snapshotAllVisibleState())
    }

    public func restoreState(
        _ snapshot: Mistral5NanoBatch2BlockSnapshot
    ) throws {
        if let gdp = snapshot.gdp, let gdpAttention {
            try gdpAttention.restoreState(gdp)
        }
        if let sparse = snapshot.sparse, let sparseAttention {
            try sparseAttention.restoreAllVisibleState(sparse)
        }
    }

    public func forward(
        streams: Data, position: Int,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        recordAtA: @escaping Mistral5NanoExpertRecordProvider,
        recordAtB: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> Data {
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch2 block weights or collectives do not match")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let blockStart = Date()
        let trace = Mistral5NanoDecodeTrace.shared
        let prefetchUnion = Mistral5NanoExpertPrefetch()
        var preparedMoE: Mistral5NanoBatch2MoEPrepared?
        var pendingMoE: Mistral5NanoBatch2PendingExperts?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, shortcut in
            let attentionStart = Date()
            guard input.count == 2 * hidden else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch2 attention input must contain two tokens")
            }
            let inputA = Array(input[0..<hidden])
            let inputB = Array(input[hidden..<(2 * hidden)])
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFNBatch, shortcut.count == 2 * hidden
            {
                let prepareStart = Date()
                let shortcutA = Array(shortcut[0..<hidden])
                let shortcutB = Array(shortcut[hidden..<(2 * hidden)])
                let prepared = try moeFFNBatch.prepare(
                    weights: moeWeights, shortcutA: shortcutA,
                    shortcutB: shortcutB)
                let idsA = prepared.routingA.expertIDs
                let idsB = prepared.routingB.expertIDs
                let unionIds = Array(Set(idsA + idsB))
                prefetchUnion.start(ids: unionIds, recordAt: recordAtA)
                preparedMoE = prepared
                let unionWait: () throws -> [Data] = { [prefetchUnion] in
                    try prefetchUnion.wait()
                }
                func records(for ids: [Int]) throws -> [Data] {
                    let records = try unionWait()
                    var map = [Int: Data]()
                    map.reserveCapacity(unionIds.count)
                    for (id, record) in zip(unionIds, records) {
                        map[id] = record
                    }
                    return try ids.map { id in
                        guard let record = map[id] else {
                            throw Mistral5NanoMetalError.invalidBuffer(
                                "union expert prefetch omitted expert \(id)")
                        }
                        return record
                    }
                }
                pendingMoE = moeFFNBatch.startRoutedExperts(
                    prepared: prepared,
                    recordsA: { try records(for: idsA) },
                    recordsB: { try records(for: idsB) })
                trace.record("batch2.moe_prepare", position: position, since: prepareStart)
            }
            let mixerStart = Date()
            let localA: [Float]
            let localB: [Float]
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                let pair = try gdpAttention.decodeBatch2(
                    inputA: inputA, inputB: inputB, weights: attentionWeights)
                localA = pair.a
                localB = pair.b
            case .sparse(let attentionWeights):
                guard let sparseAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let partials = try sparseAttention.forwardBatchAllVisible(
                    inputA: inputA, inputB: inputB, position: position,
                    weights: attentionWeights)
                localA = try sparseAttention.applyLocalOutputProjection(
                    attended: partials.a.attended, weights: attentionWeights)
                localB = try sparseAttention.applyLocalOutputProjection(
                    attended: partials.b.attended, weights: attentionWeights)
            }
            trace.record("batch2.mixer", position: position, since: mixerStart)
            let attentionReduceStart = Date()
            let reduced = try collectives.allReducePair(
                localA, localB, layer: block.block, phase: .attention)
            trace.record("batch2.attn_reduce", position: position,
                since: attentionReduceStart)
            trace.record("batch2.attention", position: position,
                since: attentionStart)
            return reduced.first + reduced.second
        }
        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                guard input.count == 2 * hidden else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "batch2 FFN input must contain two tokens")
                }
                let inputA = Array(input[0..<hidden])
                let inputB = Array(input[hidden..<(2 * hidden)])
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFN else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense block")
                    }
                    let local = try denseFFN.forward(
                        inputA: inputA, inputB: inputB, weights: denseWeights)
                    let reduced = try collectives.allReducePair(
                        local.a, local.b, layer: block.block, phase: .ffn)
                    return reduced.first + reduced.second
                case .moe(let moeWeights):
                    guard let moeFFN, let moeFFNBatch, let shortcut,
                        shortcut.count == 2 * hidden
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch2 MoE requires two shortcut inputs")
                    }
                    guard let prepared = preparedMoE, let pending = pendingMoE else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch2 MoE expert work was not prepared")
                    }
                    let localStart = Date()
                    let local = try moeFFNBatch.localWithPending(
                        ffnInputA: inputA, ffnInputB: inputB,
                        weights: moeWeights, prepared: prepared,
                        pending: pending)
                    trace.record("batch2.ffn_local", position: position, since: localStart)
                    let combinedA = local.routedLatentA + local.sharedHiddenA
                    let combinedB = local.routedLatentB + local.sharedHiddenB
                    let reduced = try collectives.allReducePair(
                        combinedA, combinedB, layer: block.block, phase: .ffn)
                    let latentCount = local.routedLatentA.count
                    let routedLatentA = Array(reduced.first[0..<latentCount])
                    let sharedA = Array(reduced.first[latentCount...])
                    let routedLatentB = Array(reduced.second[0..<latentCount])
                    let sharedB = Array(reduced.second[latentCount...])
                    let outA = try moeFFN.finish(
                        routedLatentReduced: routedLatentA,
                        sharedHidden: sharedA, weights: moeWeights)
                    trace.record("batch2.ffn_reduce_finish", position: position,
                        since: localStart)
                    let outB = try moeFFN.finish(
                        routedLatentReduced: routedLatentB,
                        sharedHidden: sharedB, weights: moeWeights)
                    return outA + outB
                }
            }
        } else {
            ffnUpdate = nil
        }
        let result = try decoder.forwardBatch(
            streams: streams,
            attention: weights.wide.attention,
            ffn: weights.wide.ffn,
            shortcut: weights.wide.shortcut,
            attentionUpdate: attentionUpdate,
            ffnUpdate: ffnUpdate)
        trace.record("batch2.block", position: position, since: blockStart)
        return result
    }

    /// Single-token prefix step on the same stateful attention caches used by
    /// the batch2 path. Used to build prefix state before verification.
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
                "single batch2 block weights or collectives do not match")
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
                        "batch2 single prefix requires all-visible context")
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
                            "dense weights loaded into a non-dense batch2 block")
                    }
                    let local = try denseFFNSingle.forward(
                        input: input, weights: denseWeights)
                    return try collectives.allReduce(
                        local, layer: block.block, phase: .ffn)
                case .moe(let moeWeights):
                    guard let moeFFN, let shortcut else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch2 single MoE requires a shortcut")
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
