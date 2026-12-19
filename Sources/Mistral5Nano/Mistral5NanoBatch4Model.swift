import Foundation
import MetalBackend
import Package

public struct Mistral5NanoBatch4ModelSnapshot: Sendable {
    public let processedTokens: Int
    public let blocks: [Mistral5NanoBatch4BlockSnapshot]
}

/// Four-position shared-sequence model forward. State is separate from the
/// single-token model; both use the same loaded weights.
public final class Mistral5NanoBatch4Model {
    public let rank: Int
    public let worldSize: Int
    public private(set) var processedTokens = 0

    private let weights: [Mistral5NanoLoadedBlockWeights]
    private let topLevel: Mistral5NanoTopLevelWeights
    private let collectives: Mistral5NanoCollectives
    private let executors: [Mistral5NanoBatch4BlockExecutor]
    private let finalReadout: Mistral5NanoFinalReadout
    private let lmHead: Mistral5NanoLMHead
    private let context: MetalContext
    private let expertRecordAt: (Int, Int) throws -> Data

    public init(
        blocks: [Mistral5NanoModelGeometry.Block],
        weights: [Mistral5NanoLoadedBlockWeights],
        topLevel: Mistral5NanoTopLevelWeights,
        collectives: Mistral5NanoCollectives,
        context: MetalContext? = nil,
        kvCacheDirectory: URL? = nil,
        expertRecordAt: @escaping (Int, Int) throws -> Data = { _, _ in
            throw Mistral5NanoMetalError.invalidBuffer(
                "MoE expert record provider was not supplied")
        }
    ) throws {
        guard !blocks.isEmpty, blocks.count == weights.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "blocks and block weights must be nonempty and matched")
        }
        for (block, weight) in zip(blocks, weights) {
            guard block.block == weight.block else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "block \(block.block) has weights for block \(weight.block)")
            }
        }
        self.rank = collectives.rank
        self.worldSize = collectives.worldSize
        self.weights = weights
        self.topLevel = topLevel
        self.collectives = collectives
        self.expertRecordAt = expertRecordAt
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.executors = try blocks.map { block in
            try Mistral5NanoBatch4BlockExecutor(
                block: block, rank: collectives.rank,
                worldSize: collectives.worldSize, context: resolved,
                kvCacheDirectory: kvCacheDirectory)
        }
        self.finalReadout = try Mistral5NanoFinalReadout(context: resolved)
        self.lmHead = try Mistral5NanoLMHead(context: resolved)
    }

    public func reset() {
        processedTokens = 0
        for executor in executors { executor.reset() }
    }

    public func snapshotState() throws -> Mistral5NanoBatch4ModelSnapshot {
        Mistral5NanoBatch4ModelSnapshot(
            processedTokens: processedTokens,
            blocks: try executors.map { try $0.snapshotState() })
    }

    public func restoreState(
        _ snapshot: Mistral5NanoBatch4ModelSnapshot
    ) throws {
        guard snapshot.blocks.count == executors.count else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch4 model snapshot block count mismatch")
        }
        for (executor, state) in zip(executors, snapshot.blocks) {
            try executor.restoreState(state)
        }
        processedTokens = snapshot.processedTokens
    }

    /// Single-token prefix step on the batch4 model state, producing local
    /// LM-head logits and final hidden state.
    public func forwardSingleTokenWithHidden(
        token: Int
    ) throws -> (logits: [Float], hidden: [Float]) {
        guard processedTokens + 1 <= Mistral5NanoModelGeometry.contextLength else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch4 model context length exceeded")
        }
        let local = try Mistral5NanoEmbedding.localEmbedding(
            token: token, weights: topLevel.embedding)
        let embedding = try collectives.allReduce(
            local, layer: 0xFF, phase: .attention)
        let bf16 = embedding.map { BF16.fromFloat($0) }
            .withUnsafeBytes { Data($0) }
        var streams = try Mistral5NanoResidualInitialization.initialStreams(
            embeddingBF16: bf16)
        let position = processedTokens
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            streams = try executor.forwardSingle(
                streams: streams, position: position,
                weights: weights[index], collectives: collectives,
                recordAt: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                })
        }
        processedTokens += 1
        let hidden = try finalReadout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let logits = try lmHead.localLogits(
            hidden: hidden, weights: topLevel.lmHead)
        return (logits, hidden)
    }

    public func forwardSingleToken(token: Int) throws -> [Float] {
        try forwardSingleTokenWithHidden(token: token).logits
    }

    public func fullEmbeddingForToken(_ token: Int) throws -> [Float] {
        let local = try Mistral5NanoEmbedding.localEmbedding(
            token: token, weights: topLevel.embedding)
        return try collectives.allReduce(
            local, layer: 252, phase: .attention)
    }

    /// Four-token forward starting at `processedTokens`; returns local LM-head
    /// logits and final hidden states for each position.
    public func forwardFourTokens(
        _ tokens: [Int]
    ) throws -> (logits: [[Float]], hidden: [[Float]]) {
        guard tokens.count == 4,
            processedTokens + 4 <= Mistral5NanoModelGeometry.contextLength
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch-4 model forward requires four tokens in context")
        }
        let locals = try tokens.map {
            try Mistral5NanoEmbedding.localEmbedding(
                token: $0, weights: topLevel.embedding)
        }
        let first = try collectives.allReducePair(
            locals[0], locals[1], layer: 0xFF, phase: .attention)
        let second = try collectives.allReducePair(
            locals[2], locals[3], layer: 0xFF, phase: .attention)
        let embeddings = [first.first, first.second, second.first, second.second]
        func bf16Data(_ values: [Float]) -> Data {
            values.map { BF16.fromFloat($0) }.withUnsafeBytes { Data($0) }
        }
        var streams = Data()
        for embedding in embeddings {
            streams.append(try Mistral5NanoResidualInitialization.initialStreams(
                embeddingBF16: bf16Data(embedding)))
        }
        let position = processedTokens
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            streams = try executor.forward(
                streams: streams, position: position,
                weights: weights[index], collectives: collectives,
                recordA: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                },
                recordB: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                },
                recordC: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                },
                recordD: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                })
        }
        processedTokens += 4
        let hidden = try finalReadout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let width = Mistral5NanoModelGeometry.hiddenSize
        let hiddenStates = (0..<4).map {
            Array(hidden[($0 * width)..<(($0 + 1) * width)])
        }
        let logits = try hiddenStates.map {
            try lmHead.localLogits(hidden: $0, weights: topLevel.lmHead)
        }
        return (logits, hiddenStates)
    }
}
