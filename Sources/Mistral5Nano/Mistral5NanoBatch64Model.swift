import Foundation
import MetalBackend
import Package

/// Target-only 64-position shared-sequence model built from batch8 block
/// kernels. Blocks are processed block-major: all eight 8-token chunks pass
/// through one block before the next block. A shared per-block expert cache
/// (supplied by the caller) lets the chunks reuse expert records.
public final class Mistral5NanoBatch64Model {
    public let rank: Int
    public let worldSize: Int
    public private(set) var processedTokens = 0

    private let weights: [Mistral5NanoLoadedBlockWeights]
    private let topLevel: Mistral5NanoTopLevelWeights
    private let collectives: Mistral5NanoCollectives
    private let executors: [Mistral5NanoBatch8BlockExecutor]
    private let finalReadout: Mistral5NanoFinalReadout
    private let lmHead: Mistral5NanoLMHead
    private let context: MetalContext
    private let expertRecordAt: (Int, Int) throws -> Data
    private let resetExpertCache: (() -> Void)?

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
        },
        resetExpertCache: (() -> Void)? = nil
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
        self.resetExpertCache = resetExpertCache
        let resolved = try context ?? MetalContext()
        self.context = resolved
        self.executors = try blocks.map { block in
            try Mistral5NanoBatch8BlockExecutor(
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

    public func forwardSingleTokenWithHidden(
        token: Int
    ) throws -> (logits: [Float], hidden: [Float]) {
        guard processedTokens + 1 <= Mistral5NanoModelGeometry.contextLength else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 model context length exceeded")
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

    public func fullEmbeddingForToken(_ token: Int) throws -> [Float] {
        let local = try Mistral5NanoEmbedding.localEmbedding(
            token: token, weights: topLevel.embedding)
        return try collectives.allReduce(
            local, layer: 252, phase: .attention)
    }

    /// Process exactly 64 tokens block-major. The caller supplies `expertRecordAt`
    /// backed by a cache large enough for the union of the 64 positions in one
    /// block; `resetExpertCache` is invoked at each block boundary.
    public func forwardSixtyFourTokens(
        _ tokens: [Int]
    ) throws -> (logits: [[Float]], hidden: [[Float]]) {
        guard tokens.count == 64,
            processedTokens + 64 <= Mistral5NanoModelGeometry.contextLength
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 model forward requires 64 tokens in context")
        }
        let locals = try tokens.map {
            try Mistral5NanoEmbedding.localEmbedding(
                token: $0, weights: topLevel.embedding)
        }
        var embeddings: [[Float]] = []
        for pair in 0..<32 {
            let reduced = try collectives.allReducePair(
                locals[pair * 2], locals[pair * 2 + 1],
                layer: 0xFF, phase: .attention)
            embeddings.append(reduced.first)
            embeddings.append(reduced.second)
        }
        func bf16Data(_ values: [Float]) -> Data {
            values.map { BF16.fromFloat($0) }.withUnsafeBytes { Data($0) }
        }
        var chunkStreams: [Data] = []
        for chunk in 0..<8 {
            var streams = Data()
            for offset in 0..<8 {
                streams.append(
                    try Mistral5NanoResidualInitialization.initialStreams(
                        embeddingBF16: bf16Data(embeddings[chunk * 8 + offset])))
            }
            chunkStreams.append(streams)
        }
        let basePosition = processedTokens
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            let record: Mistral5NanoExpertRecordProvider = { expert in
                try self.expertRecordAt(blockIndex, expert)
            }
            for chunk in 0..<8 {
                chunkStreams[chunk] = try executor.forward(
                    streams: chunkStreams[chunk],
                    position: basePosition + chunk * 8,
                    weights: weights[index], collectives: collectives,
                    records: Array(repeating: record, count: 8))
            }
            resetExpertCache?()
        }
        processedTokens += 64
        let streams = chunkStreams.reduce(into: Data()) { result, chunk in
            result.append(chunk)
        }
        let hidden = try finalReadout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let width = Mistral5NanoModelGeometry.hiddenSize
        var hiddenStates: [[Float]] = []
        hiddenStates.reserveCapacity(64)
        for position in 0..<64 {
            hiddenStates.append(
                Array(hidden[(position * width)..<((position + 1) * width)]))
        }
        var logits: [[Float]] = []
        logits.reserveCapacity(64)
        for state in hiddenStates {
            logits.append(try lmHead.localLogits(
                hidden: state, weights: topLevel.lmHead))
        }
        return (logits, hiddenStates)
    }
}
