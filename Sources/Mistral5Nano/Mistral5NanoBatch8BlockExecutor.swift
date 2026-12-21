import Foundation
import MetalBackend
import Package

/// Cross-token union expert prefetch with per-token readiness. Each unique
/// expert record is read once; a token's routed computation starts as soon as
/// its ten experts are available rather than waiting for the whole union.
final class Mistral5NanoUnionExpertPrefetch: @unchecked Sendable {
    private struct ProviderBox: @unchecked Sendable {
        let call: (Int) throws -> Data
    }

    private let condition = NSCondition()
    private let ids: [Int]
    private let slots: [Int: Int]
    private var values: [Data?]
    private var failure: Error?

    init(
        ids: [Int], recordAt: @escaping (Int) throws -> Data, workerLimit: Int
    ) {
        self.ids = ids
        var index: [Int: Int] = [:]
        for (slot, id) in ids.enumerated() { index[id] = slot }
        self.slots = index
        self.values = [Data?](repeating: nil, count: ids.count)
        let semaphore = DispatchSemaphore(value: max(1, workerLimit))
        let provider = ProviderBox(call: recordAt)
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            DispatchQueue.concurrentPerform(iterations: ids.count) { slot in
                semaphore.wait()
                defer { semaphore.signal() }
                do {
                    let data = try provider.call(ids[slot])
                    condition.lock()
                    values[slot] = data
                    condition.broadcast()
                    condition.unlock()
                } catch {
                    condition.lock()
                    if failure == nil { failure = error }
                    condition.broadcast()
                    condition.unlock()
                }
            }
        }
    }

    func records(for requested: [Int]) throws -> [Data] {
        var result: [Data] = []
        result.reserveCapacity(requested.count)
        for id in requested {
            guard let slot = slots[id] else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "union expert prefetch missing expert \(id)")
            }
            condition.lock()
            while values[slot] == nil && failure == nil {
                condition.wait()
            }
            let error = failure
            let value = values[slot]
            condition.unlock()
            if let error { throw error }
            guard let value else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "union expert prefetch returned no record")
            }
            result.append(value)
        }
        return result
    }
}

public struct Mistral5NanoBatch8BlockSnapshot: Sendable {
    public let gdp: Mistral5NanoGDPStateSnapshot?
    public let sparse: Mistral5NanoSparseMQADCPAllVisibleSnapshot?
}

/// Eight-position shared-sequence decoder block using the batch8 GDP/sparse,
/// dense-FFN, and local-MoE stages. Reductions use four exact paired allreduces.
public final class Mistral5NanoBatch8BlockExecutor {
    public let block: Mistral5NanoModelGeometry.Block
    public let rank: Int
    public let worldSize: Int

    private let decoder: Mistral5NanoDecoderBlock
    private let gdpAttentions: [Mistral5NanoGDPAttention]?
    private let sparseAttentions: [Mistral5NanoSparseMQADCP]?
    private let sequenceCount: Int
    private let denseFFN: Mistral5NanoClampedFFNBatch8?
    private let denseFFNSingle: Mistral5NanoClampedFFN?
    private let moeFFN: Mistral5NanoMoEFFN?
    private let moeFFNBatch: Mistral5NanoMoEFFNBatch8?

    public init(
        block: Mistral5NanoModelGeometry.Block,
        rank: Int, worldSize: Int = Mistral5NanoModelGeometry.ranks,
        sequenceCount: Int = 1,
        context: MetalContext? = nil, kvCacheDirectory: URL? = nil
    ) throws {
        guard sequenceCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block sequenceCount must be positive")
        }
        self.block = block
        self.rank = rank
        self.worldSize = worldSize
        self.sequenceCount = sequenceCount
        let resolved = try context ?? MetalContext()
        self.decoder = try Mistral5NanoDecoderBlock(context: resolved)
        if case .gdp = block.mixer {
            let weightCache = Mistral5NanoGDPWeightCache()
            self.gdpAttentions = try (0..<sequenceCount).map { _ in
                try Mistral5NanoGDPAttention(
                    context: resolved, weightCache: weightCache)
            }
            self.sparseAttentions = nil
        } else {
            self.gdpAttentions = nil
            let weightCache = Mistral5NanoSparseWeightCache()
            self.sparseAttentions = try (0..<sequenceCount).map { sequence in
                var storage: (any Mistral5NanoKVCacheStorage)?
                if let kvCacheDirectory {
                    let name = sequenceCount == 1
                        ? "block-\(block.block).kv"
                        : "block-\(block.block)-seq\(sequence).kv"
                    storage = try Mistral5NanoFileKVCacheStorage(
                        url: kvCacheDirectory.appendingPathComponent(name),
                        maximumRows:
                            Mistral5NanoModelGeometry.contextLength / worldSize)
                }
                return try Mistral5NanoSparseMQADCP(
                    rank: rank, worldSize: worldSize, context: resolved,
                    kvStorage: storage, weightCache: weightCache)
            }
        }
        switch block.ffn {
        case .dense:
            self.denseFFN = try Mistral5NanoClampedFFNBatch8(context: resolved)
            self.denseFFNSingle = try Mistral5NanoClampedFFN(context: resolved)
            self.moeFFN = nil
            self.moeFFNBatch = nil
        case .moe:
            self.denseFFN = nil
            self.denseFFNSingle = nil
            self.moeFFN = try Mistral5NanoMoEFFN(context: resolved)
            self.moeFFNBatch = try Mistral5NanoMoEFFNBatch8(context: resolved)
        case .none:
            self.denseFFN = nil
            self.denseFFNSingle = nil
            self.moeFFN = nil
            self.moeFFNBatch = nil
        }
    }

    public func reset() {
        gdpAttentions?.forEach { $0.resetState() }
        sparseAttentions?.forEach { $0.reset() }
    }

    public func snapshotState(
        sequence: Int = 0
    ) throws -> Mistral5NanoBatch8BlockSnapshot {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block snapshot sequence out of range")
        }
        return Mistral5NanoBatch8BlockSnapshot(
            gdp: gdpAttentions?[sequence].snapshotState(),
            sparse: try sparseAttentions?[sequence].snapshotAllVisibleState())
    }

    public func restoreState(
        _ snapshot: Mistral5NanoBatch8BlockSnapshot, sequence: Int = 0
    ) throws {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block restore sequence out of range")
        }
        if let gdp = snapshot.gdp, let gdpAttentions {
            try gdpAttentions[sequence].restoreState(gdp)
        }
        if let sparse = snapshot.sparse, let sparseAttentions {
            try sparseAttentions[sequence].restoreAllVisibleState(sparse)
        }
    }

    public func snapshotFullState(
        sequence: Int = 0
    ) throws -> Mistral5NanoBlockStateSnapshot {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block snapshot sequence out of range")
        }
        return Mistral5NanoBlockStateSnapshot(
            gdp: gdpAttentions?[sequence].snapshotState(),
            sparse: try sparseAttentions?[sequence].snapshotFullState())
    }

    public func restoreFullState(
        _ snapshot: Mistral5NanoBlockStateSnapshot, sequence: Int = 0
    ) throws {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block restore sequence out of range")
        }
        if let gdp = snapshot.gdp {
            guard let gdpAttentions else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "GDP snapshot restored into a non-GDP batch8 block")
            }
            try gdpAttentions[sequence].restoreState(gdp)
        }
        if let sparse = snapshot.sparse {
            guard let sparseAttentions else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse snapshot restored into a non-sparse batch8 block")
            }
            try sparseAttentions[sequence].restoreFullState(sparse)
        }
    }

    private func reduce8(
        _ values: [[Float]], layer: Int, phase: Mistral5NanoReductionPhase,
        collectives: Mistral5NanoCollectives
    ) throws -> [[Float]] {
        var result: [[Float]] = []
        result.reserveCapacity(8)
        for pair in 0..<4 {
            let reduced = try collectives.allReducePair(
                values[pair * 2], values[pair * 2 + 1],
                layer: layer, phase: phase)
            result.append(reduced.first)
            result.append(reduced.second)
        }
        return result
    }

    public func forward(
        streams: Data, position: Int, sequence: Int = 0,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        records: [Mistral5NanoExpertRecordProvider]
    ) throws -> Data {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block sequence out of range")
        }
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block weights or collectives do not match")
        }
        guard records.count == 8 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block requires eight expert record providers")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        var prefetches: [Mistral5NanoExpertPrefetch] = []
        for _ in 0..<8 { prefetches.append(Mistral5NanoExpertPrefetch()) }
        let unionExperts = ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_EXPERT_UNION"] == "1"
        let serialExpertReads = ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_SERIAL_EXPERT_READS"] == "1"
        var preparedMoE: Mistral5NanoBatch8MoEPrepared?
        var pendingMoE: Mistral5NanoBatch8PendingExperts?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, shortcut in
            guard input.count == 8 * hidden else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch8 attention input must contain eight tokens")
            }
            let inputs = (0..<8).map {
                Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
            }
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFNBatch, shortcut.count == 8 * hidden
            {
                let shortcuts = (0..<8).map {
                    Array(shortcut[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                let prepared = try moeFFNBatch.prepare(
                    shortcuts: shortcuts, weights: moeWeights)
                preparedMoE = prepared
                var recordClosures: [() throws -> [Data]] = []
                if unionExperts {
                    var uniqueIDs = Set<Int>()
                    for routing in prepared.routing {
                        uniqueIDs.formUnion(routing.expertIDs)
                    }
                    let orderedIDs = uniqueIDs.sorted()
                    let unionWorkerLimit = Int(
                        ProcessInfo.processInfo.environment[
                            "MISTRAL5NANO_UNION_WORKERS"] ?? "8") ?? 8
                    let unionPrefetch = Mistral5NanoUnionExpertPrefetch(
                        ids: orderedIDs, recordAt: { try records[0]($0) },
                        workerLimit: unionWorkerLimit)
                    for token in 0..<8 {
                        let tokenRouting = prepared.routing[token]
                        recordClosures.append {
                            try unionPrefetch.records(
                                for: tokenRouting.expertIDs)
                        }
                    }
                } else if serialExpertReads {
                    for token in 0..<8 {
                        let prefetch = prefetches[token]
                        let provider = records[token]
                        let ids = prepared.routing[token].expertIDs
                        recordClosures.append {
                            prefetch.start(ids: ids, recordAt: provider)
                            return try prefetch.wait()
                        }
                    }
                } else {
                    for token in 0..<8 {
                        prefetches[token].start(
                            ids: prepared.routing[token].expertIDs,
                            recordAt: records[token])
                    }
                    for token in 0..<8 {
                        let prefetch = prefetches[token]
                        recordClosures.append { try prefetch.wait() }
                    }
                }
                pendingMoE = moeFFNBatch.startRoutedExperts(
                    prepared: prepared, records: recordClosures)
            }
            let outputs: [[Float]]
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttentions else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                outputs = try gdpAttentions[sequence].decodeBatch8(
                    inputs: inputs, weights: attentionWeights)
            case .sparse(let attentionWeights):
                guard let sparseAttentions else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                if position + 8 <= 2048 {
                    let partials = try sparseAttentions[sequence]
                        .forwardBatchAllVisible8(
                            inputs: inputs, position: position,
                            weights: attentionWeights)
                    outputs = try partials.map {
                        try sparseAttentions[sequence]
                            .applyLocalOutputProjection(
                                attended: $0.attended, weights: attentionWeights)
                    }
                } else {
                    // Long context: the batch8 attention kernel supports only
                    // all-visible positions. Advance the eight sequential
                    // positions through the DCP path, while retaining the
                    // batch-8 FFN/MoE and expert-union work in this block.
                    var longOutputs: [[Float]] = []
                    longOutputs.reserveCapacity(8)
                    for offset in 0..<8 {
                        let currentPosition = position + offset
                        let stage = try sparseAttentions[sequence].stage(
                            input: inputs[offset], position: currentPosition,
                            topK: 2048, weights: attentionWeights,
                            allVisible: currentPosition + 1 <= 2048)
                        let local: [Float]
                        if currentPosition + 1 <= 2048,
                            sparseAttentions[sequence].replicatedReady(
                                for: currentPosition + 1)
                        {
                            let partial = try sparseAttentions[sequence]
                                .finalizeAllVisible(stage: stage)
                            local = try sparseAttentions[sequence]
                                .applyLocalOutputProjection(
                                    attended: partial.attended,
                                    weights: attentionWeights)
                        } else {
                            let gathered = try collectives.gatherSparseStage(
                                localCandidates: stage.candidates,
                                localQuery: stage.attentionQuery, topK: 2048)
                            let partial = try sparseAttentions[sequence]
                                .finalize(
                                    stage: stage,
                                    globalTopK: gathered.globalTopK,
                                    allQueries: gathered.allQueries)
                            let partials = try collectives
                                .allGatherSparsePartials(partial)
                            let combined = try Mistral5NanoLSECombine.combine(
                                outputs: partials.map(\.attended),
                                lseValues: partials.map(\.lse),
                                headDim: 256)
                            local = try sparseAttentions[sequence]
                                .applyOutputProjection(
                                    attended: combined,
                                    weights: attentionWeights)
                        }
                        longOutputs.append(local)
                    }
                    outputs = longOutputs
                }
            }
            return try reduce8(
                outputs, layer: block.block, phase: .attention,
                collectives: collectives).flatMap { $0 }
        }
        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                guard input.count == 8 * hidden else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "batch8 FFN input must contain eight tokens")
                }
                let ffnInputs = (0..<8).map {
                    Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFN else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense batch8 block")
                    }
                    let local = try denseFFN.forward(
                        inputs: ffnInputs, weights: denseWeights)
                    return try reduce8(
                        local, layer: block.block, phase: .ffn,
                        collectives: collectives).flatMap { $0 }
                case .moe(let moeWeights):
                    guard let moeFFN, let moeFFNBatch, let shortcut,
                        shortcut.count == 8 * hidden
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 MoE requires eight shortcut inputs")
                    }
                    guard let prepared = preparedMoE, let pending = pendingMoE else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 MoE expert work was not prepared")
                    }
                    let local = try moeFFNBatch.localWithPending(
                        ffnInputs: ffnInputs, weights: moeWeights,
                        prepared: prepared, pending: pending)
                    let combined = (0..<8).map {
                        local.routedLatent[$0] + local.sharedHidden[$0]
                    }
                    let reduced = try reduce8(
                        combined, layer: block.block, phase: .ffn,
                        collectives: collectives)
                    let latentCount = local.routedLatent[0].count
                    var outputs: [[Float]] = []
                    for token in 0..<8 {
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

    public func forwardIndependentOneToken(
        streams: [Data], positions: [Int],
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        records: [Mistral5NanoExpertRecordProvider]
    ) throws -> [Data] {
        guard streams.count == 8, positions.count == 8 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 independent block requires eight streams and positions")
        }
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block weights or collectives do not match")
        }
        guard records.count == 8 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block requires eight expert record providers")
        }
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let combinedStreams = streams.reduce(into: Data()) {
            $0.append($1)
        }
        var prefetches: [Mistral5NanoExpertPrefetch] = []
        for _ in 0..<8 { prefetches.append(Mistral5NanoExpertPrefetch()) }
        let unionExperts = ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_EXPERT_UNION"] == "1"
        let serialExpertReads = ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_SERIAL_EXPERT_READS"] == "1"
        var preparedMoE: Mistral5NanoBatch8MoEPrepared?
        var pendingMoE: Mistral5NanoBatch8PendingExperts?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, shortcut in
            guard input.count == 8 * hidden else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch8 independent attention input must contain eight tokens")
            }
            let inputs = (0..<8).map {
                Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
            }
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFNBatch, shortcut.count == 8 * hidden
            {
                let shortcuts = (0..<8).map {
                    Array(shortcut[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                let prepared = try moeFFNBatch.prepare(
                    shortcuts: shortcuts, weights: moeWeights)
                preparedMoE = prepared
                var recordClosures: [() throws -> [Data]] = []
                if unionExperts {
                    var uniqueIDs = Set<Int>()
                    for routing in prepared.routing {
                        uniqueIDs.formUnion(routing.expertIDs)
                    }
                    let orderedIDs = uniqueIDs.sorted()
                    let unionWorkerLimit = Int(
                        ProcessInfo.processInfo.environment[
                            "MISTRAL5NANO_UNION_WORKERS"] ?? "8") ?? 8
                    let unionPrefetch = Mistral5NanoUnionExpertPrefetch(
                        ids: orderedIDs, recordAt: { try records[0]($0) },
                        workerLimit: unionWorkerLimit)
                    for token in 0..<8 {
                        let tokenRouting = prepared.routing[token]
                        recordClosures.append {
                            try unionPrefetch.records(
                                for: tokenRouting.expertIDs)
                        }
                    }
                } else if serialExpertReads {
                    for token in 0..<8 {
                        let prefetch = prefetches[token]
                        let provider = records[token]
                        let ids = prepared.routing[token].expertIDs
                        recordClosures.append {
                            prefetch.start(ids: ids, recordAt: provider)
                            return try prefetch.wait()
                        }
                    }
                } else {
                    for token in 0..<8 {
                        prefetches[token].start(
                            ids: prepared.routing[token].expertIDs,
                            recordAt: records[token])
                    }
                    for token in 0..<8 {
                        let prefetch = prefetches[token]
                        recordClosures.append { try prefetch.wait() }
                    }
                }
                pendingMoE = moeFFNBatch.startRoutedExperts(
                    prepared: prepared, records: recordClosures)
            }
            var outputs: [[Float]] = []
            outputs.reserveCapacity(8)
            for token in 0..<8 {
                let local: [Float]
                switch weights.attention {
                case .gdp(let attentionWeights):
                    guard let gdpAttentions else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "GDP weights loaded into a non-GDP block")
                    }
                    local = try gdpAttentions[token].decode(
                        input: inputs[token], weights: attentionWeights)
                case .sparse(let attentionWeights):
                    guard let sparseAttentions else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "sparse weights loaded into a non-sparse block")
                    }
                    let position = positions[token]
                    guard position + 1 <= 2048 else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 independent decode requires all-visible context")
                    }
                    let stage = try sparseAttentions[token].stage(
                        input: inputs[token], position: position, topK: 2048,
                        weights: attentionWeights, allVisible: true)
                    let partial = try sparseAttentions[token]
                        .finalizeAllVisible(stage: stage)
                    local = try sparseAttentions[token]
                        .applyLocalOutputProjection(
                            attended: partial.attended,
                            weights: attentionWeights)
                }
                outputs.append(local)
            }
            return try reduce8(
                outputs, layer: block.block, phase: .attention,
                collectives: collectives).flatMap { $0 }
        }
        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                guard input.count == 8 * hidden else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "batch8 FFN input must contain eight tokens")
                }
                let ffnInputs = (0..<8).map {
                    Array(input[($0 * hidden)..<(($0 + 1) * hidden)])
                }
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFN else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense batch8 block")
                    }
                    let local = try denseFFN.forward(
                        inputs: ffnInputs, weights: denseWeights)
                    return try reduce8(
                        local, layer: block.block, phase: .ffn,
                        collectives: collectives).flatMap { $0 }
                case .moe(let moeWeights):
                    guard let moeFFN, let moeFFNBatch, let shortcut,
                        shortcut.count == 8 * hidden
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 MoE requires eight shortcut inputs")
                    }
                    guard let prepared = preparedMoE, let pending = pendingMoE else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 MoE expert work was not prepared")
                    }
                    let local = try moeFFNBatch.localWithPending(
                        ffnInputs: ffnInputs, weights: moeWeights,
                        prepared: prepared, pending: pending)
                    let combined = (0..<8).map {
                        local.routedLatent[$0] + local.sharedHidden[$0]
                    }
                    let reduced = try reduce8(
                        combined, layer: block.block, phase: .ffn,
                        collectives: collectives)
                    let latentCount = local.routedLatent[0].count
                    var outputs: [[Float]] = []
                    for token in 0..<8 {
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
        let combined = try decoder.forwardBatch(
            streams: combinedStreams,
            attention: weights.wide.attention,
            ffn: weights.wide.ffn,
            shortcut: weights.wide.shortcut,
            attentionUpdate: attentionUpdate,
            ffnUpdate: ffnUpdate)
        guard combined.count % 8 == 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 independent residual stream size is not divisible by eight")
        }
        let streamBytes = combined.count / 8
        return (0..<8).map {
            Data(combined[($0 * streamBytes)..<(($0 + 1) * streamBytes)])
        }
    }

    public func forwardSingle(
        streams: Data, position: Int, sequence: Int = 0,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        recordAt: @escaping Mistral5NanoExpertRecordProvider
    ) throws -> Data {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch8 block single sequence out of range")
        }
        guard weights.block == block.block,
            collectives.rank == rank, collectives.worldSize == worldSize
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "single batch8 block weights or collectives do not match")
        }
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, _ in
            let local: [Float]
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttentions else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                local = try gdpAttentions[sequence].decode(
                    input: input, weights: attentionWeights)
            case .sparse(let attentionWeights):
                guard let sparseAttentions else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let stage = try sparseAttentions[sequence].stage(
                    input: input, position: position, topK: 2048,
                    weights: attentionWeights,
                    allVisible: position + 1 <= 2048)
                if position + 1 <= 2048,
                    sparseAttentions[sequence].replicatedReady(
                        for: position + 1)
                {
                    let partial = try sparseAttentions[sequence]
                        .finalizeAllVisible(stage: stage)
                    local = try sparseAttentions[sequence]
                        .applyLocalOutputProjection(
                            attended: partial.attended,
                            weights: attentionWeights)
                } else {
                    let gathered = try collectives.gatherSparseStage(
                        localCandidates: stage.candidates,
                        localQuery: stage.attentionQuery, topK: 2048)
                    let partial = try sparseAttentions[sequence].finalize(
                        stage: stage, globalTopK: gathered.globalTopK,
                        allQueries: gathered.allQueries)
                    let partials = try collectives.allGatherSparsePartials(partial)
                    let combined = try Mistral5NanoLSECombine.combine(
                        outputs: partials.map(\.attended),
                        lseValues: partials.map(\.lse), headDim: 256)
                    local = try sparseAttentions[sequence].applyOutputProjection(
                        attended: combined, weights: attentionWeights)
                }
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
                            "dense weights loaded into a non-dense batch8 block")
                    }
                    let local = try denseFFNSingle.forward(
                        input: input, weights: denseWeights)
                    return try collectives.allReduce(
                        local, layer: block.block, phase: .ffn)
                case .moe(let moeWeights):
                    guard let moeFFN, let shortcut else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "batch8 single MoE requires a shortcut")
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
