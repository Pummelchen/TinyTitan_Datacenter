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

    public func snapshotFullState() throws -> Mistral5NanoBlockStateSnapshot {
        let gdp = gdpAttention?.snapshotState()
        let sparse = try sparseAttention?.snapshotFullState()
        return Mistral5NanoBlockStateSnapshot(gdp: gdp, sparse: sparse)
    }

    public func restoreFullState(
        _ snapshot: Mistral5NanoBlockStateSnapshot
    ) throws {
        if let gdp = snapshot.gdp {
            guard let gdpAttention else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "GDP snapshot restored into a non-GDP block")
            }
            try gdpAttention.restoreState(gdp)
        }
        if let sparse = snapshot.sparse {
            guard let sparseAttention else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sparse snapshot restored into a non-sparse block")
            }
            try sparseAttention.restoreFullState(sparse)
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
        let blockStart = Date()
        let trace = Mistral5NanoDecodeTrace.shared
        let prefetch = Mistral5NanoExpertPrefetch()
        var moePrepared: (
            routing: Mistral5NanoRouterResult,
            prefetch: Mistral5NanoExpertPrefetch,
            experts: Mistral5NanoPendingExperts?
        )?
        let attentionUpdate: ([Float], [Float]?) throws -> [Float] = {
            [self] input, shortcut in
            if let shortcut,
                case .moe(let moeWeights) = weights.ffn,
                let moeFFN = self.moeFFN
            {
                let down = try moeFFN.startDown(
                    weights: moeWeights, shortcut: shortcut)
                let routeStart = Date()
                let routing = try moeFFN.routing(
                    weights: moeWeights, shortcut: shortcut)
                trace.record("block.route", position: position, since: routeStart)
                if ProcessInfo.processInfo.environment[
                    "MISTRAL5NANO_ROUTE_TRACE"] == "1"
                {
                    let ids = routing.expertIDs.map(String.init).joined(separator: ",")
                    FileHandle.standardError.write(Data(
                        "MISTRAL_ROUTE pos=\(position) block=\(layer) ids=\(ids)\n".utf8))
                }
                let fetchStart = Date()
                prefetch.start(ids: routing.expertIDs, recordAt: expertRecordAt)
                let experts = moeFFN.startRoutedExperts(
                    weights: moeWeights, routing: routing,
                    records: {
                        let records = try prefetch.wait()
                        trace.record(
                            "block.fetch_wait", position: position,
                            since: fetchStart)
                        return records
                    }, down: down, tracePosition: position)
                moePrepared = (routing, prefetch, experts)
            }
            let local: [Float]
            let mixerStart = Date()
            switch weights.attention {
            case .gdp(let attentionWeights):
                guard let gdpAttention = self.gdpAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "GDP weights loaded into a non-GDP block")
                }
                local = try gdpAttention.decode(
                    input: input, weights: attentionWeights)
            case .sparse(let attentionWeights):
                guard let sparseAttention = self.sparseAttention else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "sparse weights loaded into a non-sparse block")
                }
                let stage = try sparseAttention.stage(
                    input: input, position: position, topK: self.topK,
                    weights: attentionWeights,
                    allVisible: position + 1 <= self.topK)
                if position + 1 <= self.topK,
                    sparseAttention.replicatedReady(for: position + 1)
                {
                    let partial = try sparseAttention.finalizeAllVisible(
                        stage: stage)
                    local = try sparseAttention.applyLocalOutputProjection(
                        attended: partial.attended, weights: attentionWeights)
                } else {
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
                    local = try sparseAttention.applyOutputProjection(
                        attended: combined, weights: attentionWeights)
                }
            }
            trace.record("block.mixer", position: position, since: mixerStart)
            let attentionAllReduceStart = Date()
            let reduced = try collectives.allReduce(
                local, layer: layer, phase: .attention)
            trace.record(
                "block.allreduce_attn", position: position,
                since: attentionAllReduceStart)
            return reduced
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
                    let denseStart = Date()
                    let local = try denseFFN.forward(
                        input: input, weights: denseWeights)
                    let allReduceStart = Date()
                    let reduced = try collectives.allReduce(
                        local, layer: layer, phase: .ffn)
                    trace.record(
                        "block.allreduce_ffn", position: position,
                        since: allReduceStart)
                    trace.record("block.ffn", position: position, since: denseStart)
                    return reduced
                case .moe(let moeWeights):
                    guard let moeFFN = self.moeFFN, let shortcut,
                        let prepared = moePrepared,
                        let experts = prepared.experts
                    else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "MoE block requires a prepared shortcut input")
                    }
                    let ffnStart = Date()
                    let result = try moeFFN.forwardCombined(
                        ffnInput: input, shortcut: shortcut,
                        weights: moeWeights,
                        routing: prepared.routing,
                        experts: experts,
                        allReduce: {
                            let allReduceStart = Date()
                            let reduced = try collectives.allReduce(
                                $0, layer: layer, phase: .ffn)
                            trace.record(
                                "block.allreduce_ffn", position: position,
                                since: allReduceStart)
                            return reduced
                        })
                    trace.record("block.ffn", position: position, since: ffnStart)
                    return result
                }
            }
        } else {
            ffnUpdate = nil
        }

        let result = try decoder.forward(
            streams: streams,
            attention: weights.wide.attention,
            ffn: weights.wide.ffn,
            shortcut: weights.wide.shortcut,
            attentionUpdate: attentionUpdate,
            ffnUpdate: ffnUpdate)
        trace.record("block.total", position: position, since: blockStart)
        return result
    }
}

final class Mistral5NanoExpertPrefetch: @unchecked Sendable {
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
    private var failure: Error?
    private var records: [Data]?

    func start(
        ids: [Int], recordAt: @escaping (Int) throws -> Data,
        workerLimitOverride: Int? = nil
    ) {
        group.enter()
        let box = Box(value: recordAt)
        DispatchQueue.global(qos: .userInitiated).async { [self] in
            defer { group.leave() }
            let results = ReadResults(count: ids.count)
            let configuredWorkerLimit = workerLimitOverride ?? Int(
                ProcessInfo.processInfo.environment[
                    "MISTRAL5NANO_PREFETCH_WORKERS"] ?? "8") ?? 8
            let workerLimit = max(1, configuredWorkerLimit)
            let workers = DispatchSemaphore(value: workerLimit)
            let sorted = ProcessInfo.processInfo.environment[
                "MISTRAL5NANO_SORTED_EXPERT_READS"] != "0"
            let order: [Int]
            if sorted {
                order = ids.indices.sorted { ids[$0] < ids[$1] }
            } else {
                order = Array(ids.indices)
            }
            DispatchQueue.concurrentPerform(iterations: ids.count) { slot in
                workers.wait()
                defer { workers.signal() }
                let index = order[slot]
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
