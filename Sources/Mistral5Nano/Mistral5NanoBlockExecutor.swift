import Foundation
import MetalBackend
import Package

/// Persistent per-rank state and execution for one decoder block.
///
/// Attention state (GDP conv/recurrent buffers or sparse KV/indexer caches)
/// survives across tokens. FFN and wide-residual kernels are stateless.
public final class Mistral5NanoBlockExecutor {
    public let block: Mistral5NanoModelGeometry.Block
    public let rank: Int
    public let worldSize: Int
    public let topK: Int

    private let decoder: Mistral5NanoDecoderBlock
    private let gdpAttention: Mistral5NanoGDPAttention?
    private let sparseAttention: Mistral5NanoSparseMQADCP?
    private let denseFFN: Mistral5NanoClampedFFN?
    private let moeFFN: Mistral5NanoMoEFFN?

    public init(
        block: Mistral5NanoModelGeometry.Block,
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize,
        topK: Int = 2048,
        context: MetalContext? = nil,
        kvCacheDirectory: URL? = nil
    ) throws {
        guard rank >= 0, rank < worldSize, topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "invalid block executor rank or top-k")
        }
        self.block = block
        self.rank = rank
        self.worldSize = worldSize
        self.topK = topK
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.decoder = try Mistral5NanoDecoderBlock(context: resolvedContext)
        switch block.mixer {
        case .gdp:
            self.gdpAttention = try Mistral5NanoGDPAttention(context: resolvedContext)
            self.sparseAttention = nil
        case .sparseMQA:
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
                rank: rank, worldSize: worldSize, context: resolvedContext,
                kvStorage: storage)
        }
        switch block.ffn {
        case .dense:
            self.denseFFN = try Mistral5NanoClampedFFN(context: resolvedContext)
            self.moeFFN = nil
        case .moe:
            self.denseFFN = nil
            self.moeFFN = try Mistral5NanoMoEFFN(context: resolvedContext)
        case .none:
            self.denseFFN = nil
            self.moeFFN = nil
        }
    }

    public func reset() {
        gdpAttention?.resetState()
        sparseAttention?.reset()
    }

    public func seedContextForAudit(position: Int) throws {
        try sparseAttention?.seedContextForAudit(position: position)
    }

    public func forward(
        streams: Data, position: Int,
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        expertRecordAt: @escaping Mistral5NanoExpertRecordProvider = { _ in
            throw Mistral5NanoMetalError.invalidBuffer(
                "MoE expert record provider was not supplied")
        }
    ) throws -> Data {
        guard weights.block == block.block else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "loaded block \(weights.block) does not match executor \(block.block)")
        }
        guard collectives.rank == rank, collectives.worldSize == worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "collective rank/world does not match block executor")
        }
        let layer = block.block
        let prefetch = Mistral5NanoExpertPrefetch()
        var moePrepared: (
            routing: Mistral5NanoRouterResult,
            prefetch: Mistral5NanoExpertPrefetch
        )?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, shortcut in
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFN = self.moeFFN
            {
                let routing = try moeFFN.routing(
                    weights: moeWeights, shortcut: shortcut)
                prefetch.start(ids: routing.expertIDs, recordAt: expertRecordAt)
                moePrepared = (routing, prefetch)
            }
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttention = self.gdpAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                let local = try gdpAttention.decode(
                    input: input, weights: attentionWeights)
                return try collectives.allReduce(
                    local, layer: layer, phase: .attention)
            case .sparse(let attentionWeights):
                guard let sparseAttention = self.sparseAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let stage = try sparseAttention.stage(
                    input: input, position: position, topK: self.topK,
                    weights: attentionWeights,
                    allVisible: position + 1 <= self.topK)
                let global: [Int]
                let queries: [Float]
                if position + 1 <= self.topK {
                    global = Array(0...position)
                    queries = try collectives.allGatherQueries(
                        stage.attentionQuery)
                } else {
                    let gathered = try collectives.gatherSparseStage(
                        localCandidates: stage.candidates,
                        localQuery: stage.attentionQuery, topK: self.topK)
                    global = gathered.globalTopK
                    queries = gathered.allQueries
                }
                let partial = try sparseAttention.finalize(
                    stage: stage, globalTopK: global, allQueries: queries)
                let partials = try collectives.allGatherSparsePartials(partial)
                let combined = try Mistral5NanoLSECombine.combine(
                    outputs: partials.map(\.attended),
                    lseValues: partials.map(\.lse), headDim: 256)
                let local = try sparseAttention.applyOutputProjection(
                    attended: combined, weights: attentionWeights)
                return try collectives.allReduce(
                    local, layer: layer, phase: .attention)
            }
        }

        let ffnUpdate: (([Float], [Float]?) throws -> [Float])?
        if let ffnWeights = weights.ffn {
            ffnUpdate = { [self] input, shortcut in
                switch ffnWeights {
                case .dense(let denseWeights):
                    guard let denseFFN = self.denseFFN else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "dense weights loaded into a non-dense block")
                    }
                    let local = try denseFFN.forward(
                        input: input, weights: denseWeights)
                    return try collectives.allReduce(
                        local, layer: layer, phase: .ffn)
                case .moe(let moeWeights):
                    guard let moeFFN = self.moeFFN, let shortcut,
                        let prepared = moePrepared
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "MoE block requires a prepared shortcut input")
                    }
                    return try moeFFN.forwardCombined(
                        ffnInput: input, shortcut: shortcut,
                        weights: moeWeights,
                        routing: prepared.routing,
                        records: { try prepared.prefetch.wait() },
                        allReduce: {
                            try collectives.allReduce(
                                $0, layer: layer, phase: .ffn)
                        })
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

    public func forwardBatch(
        streams: [Data], positions: [Int],
        weights: Mistral5NanoLoadedBlockWeights,
        collectives: Mistral5NanoCollectives,
        expertRecordAt: @escaping Mistral5NanoExpertRecordProvider = { _ in
            throw Mistral5NanoMetalError.invalidBuffer(
                "MoE expert record provider was not supplied")
        }
    ) throws -> [Data] {
        guard weights.block == block.block else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "loaded block \(weights.block) does not match executor \(block.block)")
        }
        guard collectives.rank == rank, collectives.worldSize == worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "collective rank/world does not match block executor")
        }
        guard !streams.isEmpty, streams.count == positions.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch streams and positions must be nonempty and equal")
        }
        let count = streams.count
        let layer = block.block
        let hidden = Mistral5NanoModelGeometry.hiddenSize
        let latent = Mistral5NanoModelGeometry.expertLatentSize
        var mixerInputs: [[Float]] = []
        var shortcutInputs: [[Float]?] = []
        mixerInputs.reserveCapacity(count)
        shortcutInputs.reserveCapacity(count)
        for index in 0..<count {
            let inputs = try decoder.readInputs(
                streams: streams[index], attention: weights.wide.attention,
                shortcut: weights.wide.shortcut)
            mixerInputs.append(inputs.mixer)
            shortcutInputs.append(inputs.shortcut)
        }

        var attentionUpdates: [[Float]] = []
        attentionUpdates.reserveCapacity(count)
        switch weights.attention {
        case .gdp(let attentionWeights):
            guard let gdpAttention else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "GDP weights loaded into a non-GDP block")
            }
            var flattened: [Float] = []
            flattened.reserveCapacity(count * hidden)
            for index in 0..<count {
                let local = try gdpAttention.decode(
                    input: mixerInputs[index], weights: attentionWeights)
                flattened.append(contentsOf: local)
            }
            let reduced = try collectives.allReduce(
                flattened, layer: layer, phase: .attention)
            guard reduced.count == flattened.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched GDP attention reduction changed the payload size")
            }
            for index in 0..<count {
                let base = index * hidden
                attentionUpdates.append(
                    Array(reduced[base..<(base + hidden)]))
            }
        case .sparse(let attentionWeights):
            guard let sparseAttention else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse weights loaded into a non-sparse block")
            }
            for index in 0..<count {
                let position = positions[index]
                let stage = try sparseAttention.stage(
                    input: mixerInputs[index], position: position,
                    topK: topK, weights: attentionWeights,
                    allVisible: position + 1 <= topK)
                let global: [Int]
                let queries: [Float]
                if position + 1 <= topK {
                    global = Array(0...position)
                    queries = try collectives.allGatherQueries(
                        stage.attentionQuery)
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
                let combined = try Mistral5NanoLSECombine.combine(
                    outputs: partials.map(\.attended),
                    lseValues: partials.map(\.lse), headDim: 256)
                let local = try sparseAttention.applyOutputProjection(
                    attended: combined, weights: attentionWeights)
                attentionUpdates.append(
                    try collectives.allReduce(
                        local, layer: layer, phase: .attention))
            }
        }

        guard let ffnWeights = weights.ffn else {
            var outputs: [Data] = []
            outputs.reserveCapacity(count)
            for index in 0..<count {
                outputs.append(
                    try decoder.writeUpdate(
                        streams: streams[index],
                        update: attentionUpdates[index],
                        connection: weights.wide.attention))
            }
            return outputs
        }
        guard let ffnWide = weights.wide.ffn else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "FFN weights require an FFN wide connection")
        }
        var afterAttentionStreams: [Data] = []
        afterAttentionStreams.reserveCapacity(count)
        switch ffnWeights {
        case .dense(let denseWeights):
            guard let denseFFN else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "dense weights loaded into a non-dense block")
            }
            var locals: [[Float]] = []
            locals.reserveCapacity(count)
            for index in 0..<count {
                let after = try decoder.writeAttentionAndReadFFN(
                    streams: streams[index], update: attentionUpdates[index],
                    attention: weights.wide.attention, ffn: ffnWide)
                afterAttentionStreams.append(after.streams)
                locals.append(
                    try denseFFN.forward(
                        input: after.normed, weights: denseWeights))
            }
            let flattened = locals.flatMap { $0 }
            let reduced = try collectives.allReduce(
                flattened, layer: layer, phase: .ffn)
            guard reduced.count == flattened.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched dense FFN reduction changed the payload size")
            }
            var outputs: [Data] = []
            outputs.reserveCapacity(count)
            for index in 0..<count {
                let base = index * hidden
                outputs.append(
                    try decoder.writeUpdate(
                        streams: afterAttentionStreams[index],
                        update: Array(reduced[base..<(base + hidden)]),
                        connection: ffnWide))
            }
            return outputs
        case .moe(let moeWeights):
            guard let moeFFN else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "MoE weights loaded into a non-MoE block")
            }
            var ffnInputs: [[Float]] = []
            var ffnShortcuts: [[Float]] = []
            var routings: [Mistral5NanoRouterResult] = []
            var uniqueIDs: [Int] = []
            var seen = Set<Int>()
            ffnInputs.reserveCapacity(count)
            ffnShortcuts.reserveCapacity(count)
            routings.reserveCapacity(count)
            for index in 0..<count {
                guard let shortcut = shortcutInputs[index] else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "MoE block requires a shortcut input")
                }
                let after = try decoder.writeAttentionAndReadFFN(
                    streams: streams[index], update: attentionUpdates[index],
                    attention: weights.wide.attention, ffn: ffnWide)
                afterAttentionStreams.append(after.streams)
                ffnInputs.append(after.normed)
                ffnShortcuts.append(shortcut)
                let routing = try moeFFN.routing(
                    weights: moeWeights, shortcut: shortcut)
                routings.append(routing)
                for expert in routing.expertIDs where seen.insert(expert).inserted {
                    uniqueIDs.append(expert)
                }
            }
            let prefetch = Mistral5NanoExpertPrefetch(workerLimit: 4)
            prefetch.start(ids: uniqueIDs, recordAt: expertRecordAt)
            let uniqueRecords = try prefetch.wait()
            var recordsByExpert: [Int: Data] = [:]
            recordsByExpert.reserveCapacity(uniqueIDs.count)
            for (expert, record) in zip(uniqueIDs, uniqueRecords) {
                recordsByExpert[expert] = record
            }
            let combinedCount = latent + hidden
            var flattened: [Float] = []
            flattened.reserveCapacity(count * combinedCount)
            for index in 0..<count {
                let records = routings[index].expertIDs.map { expert in
                    recordsByExpert[expert]!
                }
                let local = try moeFFN.local(
                    ffnInput: ffnInputs[index],
                    shortcut: ffnShortcuts[index],
                    weights: moeWeights, routing: routings[index],
                    records: records)
                flattened.append(contentsOf: local.routedLatent)
                flattened.append(contentsOf: local.sharedHidden)
            }
            let reduced = try collectives.allReduce(
                flattened, layer: layer, phase: .ffn)
            guard reduced.count == flattened.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched MoE reduction changed the payload size")
            }
            var outputs: [Data] = []
            outputs.reserveCapacity(count)
            for index in 0..<count {
                let base = index * combinedCount
                let routed = Array(reduced[base..<(base + latent)])
                let shared = Array(
                    reduced[(base + latent)..<(base + combinedCount)])
                let update = try moeFFN.finish(
                    routedLatentReduced: routed, sharedHidden: shared,
                    weights: moeWeights)
                outputs.append(
                    try decoder.writeUpdate(
                        streams: afterAttentionStreams[index],
                        update: update, connection: ffnWide))
            }
            return outputs
        }
    }
}

private final class Mistral5NanoExpertPrefetch: @unchecked Sendable {
    private struct Box<T>: @unchecked Sendable {
        let value: T
    }

    private final class ReadResults: @unchecked Sendable {
        let lock = NSLock()
        var values: [Data?]
        var failure: Error?

        init(count: Int) {
            values = [Data?](repeating: nil, count: count)
        }

        func store(_ index: Int, _ data: Data) {
            lock.lock()
            values[index] = data
            lock.unlock()
        }

        func fail(_ error: Error) {
            lock.lock()
            if failure == nil {
                failure = error
            }
            lock.unlock()
        }
    }

    private let group = DispatchGroup()
    private let lock = NSLock()
    private let workerLimit: Int
    private var failure: Error?
    private var records: [Data]?

    init(workerLimit: Int? = nil) {
        let configured = workerLimit ?? Int(
            ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_PREFETCH_WORKERS"] ?? "4") ?? 4
        self.workerLimit = max(1, configured)
    }

    func start(
        ids: [Int], recordAt: @escaping (Int) throws -> Data
    ) {
        group.enter()
        let box = Box(value: recordAt)
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            defer { group.leave() }
            let results = ReadResults(count: ids.count)
            let workers = DispatchSemaphore(value: workerLimit)
            DispatchQueue.concurrentPerform(iterations: ids.count) { index in
                workers.wait()
                defer { workers.signal() }
                do {
                    let data = try box.value(ids[index])
                    results.store(index, data)
                } catch {
                    results.fail(error)
                }
            }
            results.lock.lock()
            let failure = results.failure
            let values = results.values
            results.lock.unlock()
            if let failure {
                lock.lock()
                self.failure = failure
                lock.unlock()
            } else if values.contains(where: { $0 == nil }) {
                lock.lock()
                self.failure = Mistral5NanoMetalError.invalidBuffer(
                    "expert prefetch omitted a record")
                lock.unlock()
            } else {
                lock.lock()
                records = values.compactMap { $0 }
                lock.unlock()
            }
        }
    }

    func wait() throws -> [Data] {
        group.wait()
        lock.lock()
        let error = failure
        let values = records
        lock.unlock()
        if let error {
            throw error
        }
        guard let values else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "expert prefetch did not produce records")
        }
        return values
    }
}
