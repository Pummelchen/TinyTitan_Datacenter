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
    public let sequenceCount: Int
    public private(set) var processedTokens = 0
    public private(set) var processedTokensBySequence: [Int]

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
        sequenceCount: Int = 1,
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
        guard sequenceCount > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 sequenceCount must be positive")
        }
        self.sequenceCount = sequenceCount
        self.processedTokensBySequence = [Int](
            repeating: 0, count: sequenceCount)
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
                worldSize: collectives.worldSize,
                sequenceCount: sequenceCount,
                context: resolved,
                kvCacheDirectory: kvCacheDirectory)
        }
        self.finalReadout = try Mistral5NanoFinalReadout(context: resolved)
        self.lmHead = try Mistral5NanoLMHead(context: resolved)
    }

    public func reset() {
        processedTokens = 0
        processedTokensBySequence = [Int](
            repeating: 0, count: sequenceCount)
        for executor in executors { executor.reset() }
    }

    public func forwardSingleTokenWithHidden(
        token: Int, sequence: Int = 0
    ) throws -> (logits: [Float], hidden: [Float]) {
        guard sequence >= 0, sequence < sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 sequence out of range")
        }
        let sequencePosition = processedTokensBySequence[sequence]
        guard sequencePosition + 1 <= Mistral5NanoModelGeometry.contextLength else {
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
        let position = sequencePosition
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            streams = try executor.forwardSingle(
                streams: streams, position: position, sequence: sequence,
                weights: weights[index], collectives: collectives,
                recordAt: { expert in
                    try self.expertRecordAt(blockIndex, expert)
                })
            resetExpertCache?()
        }
        processedTokensBySequence[sequence] += 1
        processedTokens = processedTokensBySequence.reduce(0, +)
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
        guard sequenceCount == 1, tokens.count == 64,
            processedTokensBySequence[0] + 64
                <= Mistral5NanoModelGeometry.contextLength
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
        let basePosition = processedTokensBySequence[0]
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            let record: Mistral5NanoExpertRecordProvider = { expert in
                try self.expertRecordAt(blockIndex, expert)
            }
            for chunk in 0..<8 {
                chunkStreams[chunk] = try executor.forward(
                    streams: chunkStreams[chunk],
                    position: basePosition + chunk * 8,
                    sequence: 0,
                    weights: weights[index], collectives: collectives,
                    records: Array(repeating: record, count: 8))
            }
            resetExpertCache?()
        }
        processedTokensBySequence[0] += 64
        processedTokens = processedTokensBySequence.reduce(0, +)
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

    /// Process independent sequences whose token counts are multiples of
    /// eight. Each sequence uses its own attention state; the shared expert
    /// cache is cleared at each block boundary. Total positions must be 64.
    public func forwardBatchedSequences(
        _ sequences: [[Int]]
    ) throws -> (logits: [[Float]], hidden: [[Float]]) {
        guard sequences.count == sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 sequence count mismatch")
        }
        let totalTokens = sequences.reduce(0) { $0 + $1.count }
        guard totalTokens == 64,
            sequences.allSatisfy({ $0.count > 0 && $0.count % 8 == 0 })
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 serving requires 64 total positions in multiples of 8")
        }
        var chunksPerSequence: [Int] = []
        for sequence in sequences {
            let chunks = sequence.count / 8
            chunksPerSequence.append(chunks)
            guard processedTokensBySequence[
                chunksPerSequence.count - 1] + sequence.count
                <= Mistral5NanoModelGeometry.contextLength
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch64 serving context length exceeded")
            }
        }
        let allTokens = sequences.flatMap { $0 }
        let locals = try allTokens.map {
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
        var sequenceStreams: [[Data]] = (0..<sequenceCount).map { _ in [] }
        var tokenOffset = 0
        for sequence in 0..<sequenceCount {
            for _ in 0..<chunksPerSequence[sequence] {
                var streams = Data()
                for _ in 0..<8 {
                    streams.append(
                        try Mistral5NanoResidualInitialization.initialStreams(
                            embeddingBF16: bf16Data(embeddings[tokenOffset])))
                    tokenOffset += 1
                }
                sequenceStreams[sequence].append(streams)
            }
        }
        let basePositions = processedTokensBySequence
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            let record: Mistral5NanoExpertRecordProvider = { expert in
                try self.expertRecordAt(blockIndex, expert)
            }
            for sequence in 0..<sequenceCount {
                for chunk in 0..<chunksPerSequence[sequence] {
                    let position =
                        basePositions[sequence] + chunk * 8
                    sequenceStreams[sequence][chunk] =
                        try executor.forward(
                            streams: sequenceStreams[sequence][chunk],
                            position: position, sequence: sequence,
                            weights: weights[index],
                            collectives: collectives,
                            records: Array(repeating: record, count: 8))
                }
            }
            resetExpertCache?()
        }
        for sequence in 0..<sequenceCount {
            processedTokensBySequence[sequence] +=
                sequences[sequence].count
        }
        processedTokens = processedTokensBySequence.reduce(0, +)
        let streams = sequenceStreams.flatMap { $0 }
            .reduce(into: Data()) { result, chunk in result.append(chunk) }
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

    /// Export the complete sequence-0 state after batched prompt prefill so
    /// another executor can decode from it without recomputing the prompt.
    public func exportSingleSequenceState() throws -> [Mistral5NanoBlockStateSnapshot] {
        guard sequenceCount == 1 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "state export requires a single-sequence batch model")
        }
        return try executors.map { try $0.snapshotFullState(sequence: 0) }
    }

    /// Process a multiple of eight known prompt positions block-major, using
    /// the shared expert cache across the whole chunk, and return only the
    /// last position's local logits. This is the prefill counterpart of
    /// `forwardSixtyFourTokens`; the caller must provide a cache large enough
    /// for the block's routed-expert union.
    public func forwardPromptPositions(
        _ tokens: [Int]
    ) throws -> [Float] {
        guard sequenceCount == 1, !tokens.isEmpty,
            tokens.count % 8 == 0,
            processedTokensBySequence[0] + tokens.count
                <= Mistral5NanoModelGeometry.contextLength
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch prefill requires a positive multiple of eight tokens in context")
        }
        let locals = try tokens.map {
            try Mistral5NanoEmbedding.localEmbedding(
                token: $0, weights: topLevel.embedding)
        }
        var embeddings: [[Float]] = []
        embeddings.reserveCapacity(tokens.count)
        for pair in 0..<(tokens.count / 2) {
            let reduced = try collectives.allReducePair(
                locals[pair * 2], locals[pair * 2 + 1],
                layer: 0xFF, phase: .attention)
            embeddings.append(reduced.first)
            embeddings.append(reduced.second)
        }
        func bf16Data(_ values: [Float]) -> Data {
            values.map { BF16.fromFloat($0) }.withUnsafeBytes { Data($0) }
        }
        let chunkCount = tokens.count / 8
        var chunkStreams: [Data] = []
        chunkStreams.reserveCapacity(chunkCount)
        for chunk in 0..<chunkCount {
            var streams = Data()
            for offset in 0..<8 {
                streams.append(
                    try Mistral5NanoResidualInitialization.initialStreams(
                        embeddingBF16: bf16Data(embeddings[chunk * 8 + offset])))
            }
            chunkStreams.append(streams)
        }
        let basePosition = processedTokensBySequence[0]
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            let record: Mistral5NanoExpertRecordProvider = { expert in
                try self.expertRecordAt(blockIndex, expert)
            }
            for chunk in 0..<chunkCount {
                chunkStreams[chunk] = try executor.forward(
                    streams: chunkStreams[chunk],
                    position: basePosition + chunk * 8,
                    sequence: 0,
                    weights: weights[index], collectives: collectives,
                    records: Array(repeating: record, count: 8))
            }
            resetExpertCache?()
        }
        processedTokensBySequence[0] += tokens.count
        processedTokens = processedTokensBySequence.reduce(0, +)
        let hidden = try finalReadout.read(
            streams: chunkStreams[chunkCount - 1],
            readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let width = Mistral5NanoModelGeometry.hiddenSize
        let last = Array(hidden[(7 * width)..<(8 * width)])
        return try lmHead.localLogits(
            hidden: last, weights: topLevel.lmHead)
    }

    /// Prefill an arbitrary prompt for one independent sequence. Returns the
    /// final position's logits and hidden state. This is the request-ingress
    /// path for batched serving; it uses per-sequence attention state and can
    /// be called for each active sequence.
    public func prefill(
        sequence: Int, tokens: [Int]
    ) throws -> (logits: [Float], hidden: [Float]) {
        guard sequence >= 0, sequence < sequenceCount, !tokens.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 prefill requires an active sequence and nonempty tokens")
        }
        var last: (logits: [Float], hidden: [Float])?
        for token in tokens {
            last = try forwardSingleTokenWithHidden(
                token: token, sequence: sequence)
        }
        guard let last else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 prefill produced no result")
        }
        return last
    }

    /// Advance every active sequence by exactly one token. Attention/GDP/sparse
    /// state is per sequence; FFN/MoE weights are shared. This is the real
    /// one-token-per-sequence serving decode path. It currently uses the
    /// single-token attention path per sequence, with a shared expert cache.
    public func forwardIndependentTokens(
        _ tokens: [Int]
    ) throws -> (logits: [[Float]], hidden: [[Float]]) {
        guard tokens.count == sequenceCount else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "batch64 independent decode requires one token per sequence")
        }
        for sequence in 0..<sequenceCount {
            guard processedTokensBySequence[sequence] + 1
                <= Mistral5NanoModelGeometry.contextLength
            else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "batch64 independent decode context length exceeded")
            }
        }
        let locals = try tokens.map {
            try Mistral5NanoEmbedding.localEmbedding(
                token: $0, weights: topLevel.embedding)
        }
        var embeddings: [[Float]] = []
        var pair = 0
        while pair < sequenceCount {
            if pair + 1 < sequenceCount {
                let reduced = try collectives.allReducePair(
                    locals[pair], locals[pair + 1],
                    layer: 0xFF, phase: .attention)
                embeddings.append(reduced.first)
                embeddings.append(reduced.second)
            } else {
                embeddings.append(
                    try collectives.allReduce(
                        locals[pair], layer: 0xFF, phase: .attention))
            }
            pair += 2
        }
        func bf16Data(_ values: [Float]) -> Data {
            values.map { BF16.fromFloat($0) }.withUnsafeBytes { Data($0) }
        }
        var streamsBySequence: [Data] = []
        streamsBySequence.reserveCapacity(sequenceCount)
        for embedding in embeddings {
            streamsBySequence.append(
                try Mistral5NanoResidualInitialization.initialStreams(
                    embeddingBF16: bf16Data(embedding)))
        }
        let basePositions = processedTokensBySequence
        for (index, executor) in executors.enumerated() {
            let blockIndex = executor.block.block
            let record: Mistral5NanoExpertRecordProvider = { expert in
                try self.expertRecordAt(blockIndex, expert)
            }
            streamsBySequence = try executor.forwardIndependentOneToken(
                streams: streamsBySequence, positions: basePositions,
                weights: weights[index], collectives: collectives,
                records: Array(repeating: record, count: sequenceCount))
            resetExpertCache?()
        }
        for sequence in 0..<sequenceCount {
            processedTokensBySequence[sequence] += 1
        }
        processedTokens = processedTokensBySequence.reduce(0, +)
        let streams = streamsBySequence.reduce(into: Data()) { result, value in
            result.append(value)
        }
        let hidden = try finalReadout.read(
            streams: streams, readLogit: topLevel.finalReadLogit,
            normWeight: topLevel.finalNorm)
        let width = Mistral5NanoModelGeometry.hiddenSize
        var hiddenStates: [[Float]] = []
        hiddenStates.reserveCapacity(sequenceCount)
        for sequence in 0..<sequenceCount {
            hiddenStates.append(
                Array(hidden[(sequence * width)..<((sequence + 1) * width)]))
        }
        var logits: [[Float]] = []
        logits.reserveCapacity(sequenceCount)
        for state in hiddenStates {
            logits.append(try lmHead.localLogits(
                hidden: state, weights: topLevel.lmHead))
        }
        return (logits, hiddenStates)
    }
}
