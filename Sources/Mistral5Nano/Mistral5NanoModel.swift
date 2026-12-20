import Foundation
import MetalBackend
import Package

public struct Mistral5NanoTopLevelWeights: Sendable {
    public let embedding: Mistral5NanoEmbeddingWeights
    public let lmHead: Mistral5NanoLMHeadWeights
    public let finalNorm: Data
    public let finalReadLogit: Data

    public init(
        embedding: Mistral5NanoEmbeddingWeights,
        lmHead: Mistral5NanoLMHeadWeights,
        finalNorm: Data, finalReadLogit: Data
    ) {
        self.embedding = embedding
        self.lmHead = lmHead
        self.finalNorm = finalNorm
        self.finalReadLogit = finalReadLogit
    }
}

public final class Mistral5NanoModelLoader {
    private let reader: Mistral5NanoPackageReader
    private let blockLoader: Mistral5NanoBlockLoader

    public init(reader: Mistral5NanoPackageReader) {
        self.reader = reader
        self.blockLoader = Mistral5NanoBlockLoader(reader: reader)
    }

    public func loadTopLevel(rank: Int) throws -> Mistral5NanoTopLevelWeights {
        guard rank >= 0, rank < Mistral5NanoModelGeometry.ranks else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid model rank")
        }
        let localRows = Mistral5NanoModelGeometry.vocabularySize
            / Mistral5NanoModelGeometry.ranks
        let localStart = rank * localRows
        return Mistral5NanoTopLevelWeights(
            embedding: Mistral5NanoEmbeddingWeights(
                weightBF16: try reader.readTensorBytes(
                    named: Mistral5NanoGlobalTensorNames.embedding),
                localStart: localStart, localRows: localRows),
            lmHead: Mistral5NanoLMHeadWeights(
                weightBF16: try reader.readTensorBytes(
                    named: Mistral5NanoGlobalTensorNames.output),
                localStart: localStart, localRows: localRows),
            finalNorm: try reader.readTensorBytes(
                named: Mistral5NanoGlobalTensorNames.finalNorm),
            finalReadLogit: try reader.readTensorBytes(
                named: Mistral5NanoGlobalTensorNames.finalReadLogit))
    }

    public func loadAllBlocks(
        geometry: Mistral5NanoModelGeometry
    ) throws -> [Mistral5NanoLoadedBlockWeights] {
        try geometry.blocks.map { try blockLoader.load(block: $0) }
    }

    public func makeExpertCache(
        capacityPerBlock: Int = 16
    ) -> Mistral5NanoExpertRecordCache {
        Mistral5NanoExpertRecordCache(
            reader: reader, kind: .routed,
            capacityPerBlock: capacityPerBlock)
    }
}

/// Full token forward across a block list. Tests may use a reduced block list;
/// production uses all 40 blocks from the geometry with all weights loaded.
public final class Mistral5NanoModel {
    public let rank: Int
    public let worldSize: Int
    public let blocks: [Mistral5NanoModelGeometry.Block]
    public private(set) var processedTokens = 0

    private let weights: [Mistral5NanoLoadedBlockWeights]
    private let topLevel: Mistral5NanoTopLevelWeights
    private let collectives: Mistral5NanoCollectives
    private let executors: [Mistral5NanoBlockExecutor]
    private let finalReadout: Mistral5NanoFinalReadout
    private let lmHead: Mistral5NanoLMHead
    private let context: MetalContext
    private let embeddingBatchTokens: Int
    private let contextLimit: Int
    private let expertRecordAt: (Int, Int) throws -> Data

    public init(
        blocks: [Mistral5NanoModelGeometry.Block],
        weights: [Mistral5NanoLoadedBlockWeights],
        topLevel: Mistral5NanoTopLevelWeights,
        collectives: Mistral5NanoCollectives,
        context: MetalContext? = nil,
        kvCacheDirectory: URL? = nil,
        embeddingBatchTokens: Int = 64,
        contextLimit: Int = Mistral5NanoModelGeometry.contextLength,
        expertRecordAt: @escaping (Int, Int) throws -> Data = { _, _ in
            throw Mistral5NanoMetalError.invalidBuffer(
                "MoE expert record provider was not supplied")
        }
    ) throws {
        guard !blocks.isEmpty, blocks.count == weights.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "blocks and block weights must be nonempty and matched")
        }
        guard embeddingBatchTokens > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "embedding batch size must be positive")
        }
        guard contextLimit > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "context limit must be positive")
        }
        for (block, weight) in zip(blocks, weights) {
            guard block.block == weight.block else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "block \(block.block) has weights for block \(weight.block)")
            }
        }
        self.rank = collectives.rank
        self.worldSize = collectives.worldSize
        self.blocks = blocks
        self.weights = weights
        self.topLevel = topLevel
        self.collectives = collectives
        self.embeddingBatchTokens = embeddingBatchTokens
        self.contextLimit = contextLimit
        self.expertRecordAt = expertRecordAt
        let resolvedContext: MetalContext
        if let context {
            resolvedContext = context
        } else {
            resolvedContext = try MetalContext()
        }
        self.context = resolvedContext
        self.executors = try blocks.map { block in
            try Mistral5NanoBlockExecutor(
                block: block, rank: collectives.rank,
                worldSize: collectives.worldSize, context: resolvedContext,
                kvCacheDirectory: kvCacheDirectory)
        }
        self.finalReadout = try Mistral5NanoFinalReadout(
            context: resolvedContext)
        self.lmHead = try Mistral5NanoLMHead(context: resolvedContext)
    }

    public func reset() {
        processedTokens = 0
        for executor in executors { executor.reset() }
    }

    /// Restore a prompt state produced by the batch-prefill executor. Token
    /// count and every block's GDP/sparse KV/indexer state must match.
    public func importBlockStates(
        _ states: [Mistral5NanoBlockStateSnapshot], processedTokens: Int
    ) throws {
        guard states.count == executors.count, processedTokens >= 0,
            processedTokens <= contextLimit
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "imported block state does not match the model")
        }
        for (executor, state) in zip(executors, states) {
            try executor.restoreFullState(state)
        }
        self.processedTokens = processedTokens
    }

    public func seedContextForAudit(position: Int) throws {
        guard position >= 0, position < contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "audit context position exceeds the model limit")
        }
        for executor in executors {
            try executor.seedContextForAudit(position: position)
        }
        processedTokens = position
    }

    public func forward(token: Int) throws -> [Float] {
        let streams = try advanceStreams(token: token)
        return try outputLogits(streams: streams)
    }

    private func advanceStreams(token: Int) throws -> Data {
        let localEmbedding = try Mistral5NanoEmbedding.localEmbedding(
            token: token, weights: topLevel.embedding)
        let embedding = try collectives.allReduce(
            localEmbedding, layer: 0xFF, phase: .attention)
        return try advanceStreams(embedding: embedding)
    }

    private func advanceStreams(embedding: [Float]) throws -> Data {
        guard embedding.count == Mistral5NanoModelGeometry.hiddenSize else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "embedding must have 3072 elements")
        }
        guard processedTokens < contextLimit else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "model context length exceeded")
        }
        let embeddingBits = embedding.map { BF16.fromFloat($0) }
        let embeddingBF16 = embeddingBits.withUnsafeBytes { Data($0) }
        var streams = try Mistral5NanoResidualInitialization.initialStreams(
            embeddingBF16: embeddingBF16)
        let position = processedTokens
        for (index, block) in blocks.enumerated() {
            let recordProvider: (Int) throws -> Data = { expert in
                try self.expertRecordAt(block.block, expert)
            }
            streams = try executors[index].forward(
                streams: streams, position: position, weights: weights[index],
                collectives: collectives, expertRecordAt: recordProvider)
        }
        processedTokens += 1
        return streams
    }

    private func prefillStreams(
        tokens: [Int], onToken: ((Int) -> Void)? = nil
    ) throws -> Data {
        let batchTokens = embeddingBatchTokens
        guard tokens.count
            <= contextLimit - processedTokens
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill exceeds model context length")
        }
        var streams = Data()
        var start = 0
        while start < tokens.count {
            let end = min(start + batchTokens, tokens.count)
            let count = end - start
            var local = [Float]()
            local.reserveCapacity(
                count * Mistral5NanoModelGeometry.hiddenSize)
            for token in tokens[start..<end] {
                local.append(contentsOf: try Mistral5NanoEmbedding.localEmbedding(
                    token: token, weights: topLevel.embedding))
            }
            let embeddings = try collectives.allReduce(
                local, layer: 0xFF, phase: .attention)
            guard embeddings.count == local.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched embedding all-reduce changed payload size")
            }
            for offset in 0..<count {
                let base = offset * Mistral5NanoModelGeometry.hiddenSize
                let embedding = Array(
                    embeddings[base..<(base + Mistral5NanoModelGeometry.hiddenSize)])
                streams = try advanceStreams(embedding: embedding)
                onToken?(start + offset + 1)
            }
            start = end
        }
        return streams
    }

    private func outputLogits(streams: Data) throws -> [Float] {
        let localLogits = try localLogits(streams: streams)
        return try collectives.allGatherLogits(localLogits)
    }

    private func localLogits(streams: Data) throws -> [Float] {
        let command = try lmHead.makeCommandBuffer()
        let hiddenBuffer = try finalReadout.encodeRead(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm, command: command)
        let logitsBuffer = try lmHead.encodeLocalLogits(
            hiddenBuffer: hiddenBuffer, weights: topLevel.lmHead,
            command: command)
        try Mistral5NanoCommandWait.commitAndSpin(
            command, context: context,
            failure: "final logits command failed")
        let count = topLevel.lmHead.localRows
        let pointer = logitsBuffer.contents().bindMemory(
            to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    /// Target hidden state at the next position (before LM head) for the MTP
    /// draft head. Returns the final-normalized hidden state and the sampled
    /// next token.
    public func forwardLocalLogits(token: Int) throws -> [Float] {
        let streams = try advanceStreams(token: token)
        return try localLogits(streams: streams)
    }

    public func forwardGreedyWithHidden(
        token: Int
    ) throws -> (token: Int, hidden: [Float]) {
        let streams = try advanceStreams(token: token)
        let local = try localLogits(streams: streams)
        let next = try collectives.globalArgmax(localLogits: local)
        let hidden = try finalReadout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        return (next, hidden)
    }

    /// Prefill while retaining the target final hidden state for every prompt
    /// position. Returns the first greedy token and hidden states for the prompt
    /// positions in order.
    public func prefillWithHiddens(
        tokens: [Int]
    ) throws -> (token: Int, hiddens: [[Float]]) {
        let batchTokens = embeddingBatchTokens
        guard tokens.count <= contextLimit - processedTokens else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill exceeds model context length")
        }
        var streams = Data()
        var hiddens: [[Float]] = []
        hiddens.reserveCapacity(tokens.count)
        var start = 0
        while start < tokens.count {
            let end = min(start + batchTokens, tokens.count)
            let count = end - start
            var local = [Float]()
            local.reserveCapacity(count * Mistral5NanoModelGeometry.hiddenSize)
            for token in tokens[start..<end] {
                local.append(contentsOf: try Mistral5NanoEmbedding.localEmbedding(
                    token: token, weights: topLevel.embedding))
            }
            let embeddings = try collectives.allReduce(
                local, layer: 0xFF, phase: .attention)
            guard embeddings.count == local.count else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batched embedding all-reduce changed payload size")
            }
            for offset in 0..<count {
                let base = offset * Mistral5NanoModelGeometry.hiddenSize
                let embedding = Array(
                    embeddings[base..<(base + Mistral5NanoModelGeometry.hiddenSize)])
                streams = try advanceStreams(embedding: embedding)
                hiddens.append(try finalReadout.read(
                    streams: streams, readLogit: topLevel.finalReadLogit,
                    normWeight: topLevel.finalNorm))
            }
            start = end
        }
        let local = try localLogits(streams: streams)
        let first = try collectives.globalArgmax(localLogits: local)
        return (first, hiddens)
    }

    /// Full target embedding for one token, after the distributed embedding
    /// reduction. Used by the MTP draft head, which shares target embeddings.
    public func fullEmbeddingForToken(_ token: Int) throws -> [Float] {
        let local = try Mistral5NanoEmbedding.localEmbedding(
            token: token, weights: topLevel.embedding)
        return try collectives.allReduce(local, layer: 252, phase: .attention)
    }

    /// Batch-2 prototypes need the final streams without the per-model logits
    /// path; the shared LM head consumes both streams together.
    public func prefillStreamsForBatch(tokens: [Int]) throws -> Data {
        try prefillStreams(tokens: tokens)
    }

    public func advanceStreamsForBatch(token: Int) throws -> Data {
        try advanceStreams(token: token)
    }

    public func argmaxLogits(_ localLogits: [Float]) throws -> Int {
        try collectives.globalArgmax(localLogits: localLogits)
    }

    public func forwardGreedy(token: Int) throws -> Int {
        let streams = try advanceStreams(token: token)
        let local = try localLogits(streams: streams)
        return try collectives.globalArgmax(localLogits: local)
    }

    public func prefillGreedy(tokens: [Int]) throws -> Int {
        guard !tokens.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "prefill requires at least one token")
        }
        let streams = try prefillStreams(tokens: tokens)
        let local = try localLogits(streams: streams)
        return try collectives.globalArgmax(localLogits: local)
    }

    public func prefill(
        tokens: [Int], onToken: ((Int) -> Void)? = nil
    ) throws -> [Float] {
        guard !tokens.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("prefill requires at least one token")
        }
        let streams = try prefillStreams(tokens: tokens, onToken: onToken)
        let logits = try outputLogits(streams: streams)
        return logits
    }

    public func generate(
        promptTokens: [Int], maxNewTokens: Int, eosID: Int? = nil
    ) throws -> [Int] {
        guard !promptTokens.isEmpty, maxNewTokens >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "generation requires a nonempty prompt and nonnegative token budget")
        }
        var generated: [Int] = []
        generated.reserveCapacity(maxNewTokens)
        var token = try prefillGreedy(tokens: promptTokens)
        for index in 0..<maxNewTokens {
            generated.append(token)
            if token == eosID { break }
            if index + 1 < maxNewTokens {
                token = try forwardGreedy(token: token)
            }
        }
        return generated
    }
}
