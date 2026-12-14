import Foundation

public enum MTPError: Error, Equatable, Sendable {
    case invalidShape(String)
    case nonFiniteInput(String)
    case staleState(expected: Int, actual: Int)
    case invalidTransaction(String)
}

enum MTPBF16 {
    static func round(_ value: Float) -> Float {
        Float(Float16(value))
    }

    static func rounded(_ values: [Float], count: Int? = nil, _ name: String) throws -> [Float] {
        if let count {
            guard values.count == count else { throw MTPError.invalidShape(name) }
        }
        guard values.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput(name) }
        let result = values.map(round)
        guard result.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput(name) }
        return result
    }

    static func normalize(_ input: [Float], weight: [Float]) throws -> [Float] {
        guard !input.isEmpty, input.count == weight.count else {
            throw MTPError.invalidShape("MTP RMS norm")
        }
        guard input.allSatisfy(\.isFinite), weight.allSatisfy(\.isFinite) else {
            throw MTPError.nonFiniteInput("MTP RMS norm")
        }
        let scale = 1 / sqrt(input.reduce(Float.zero) { $0 + $1 * $1 } / Float(input.count) + 1e-6)
        return try rounded(input.indices.map { input[$0] * scale * weight[$0] }, "MTP RMS norm")
    }

    static func greedyArgmax(_ logits: [Float]) throws -> Int {
        guard !logits.isEmpty else { throw MTPError.invalidShape("MTP logits") }
        guard logits.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput("MTP logits") }
        var best = 0
        for index in logits.indices.dropFirst() where logits[index] > logits[best] { best = index }
        return best
    }

    static func projected(
        _ values: [Float], count: Int? = nil, _ name: String,
        precision: MTPProjectionPrecision
    ) throws -> [Float] {
        if precision == .fp16 { return try rounded(values, count: count, name) }
        if let count, values.count != count { throw MTPError.invalidShape(name) }
        guard values.allSatisfy(\.isFinite) else { throw MTPError.nonFiniteInput(name) }
        return values
    }
}

public enum MTPProjectionPrecision: Sendable {
    case fp16
    case fp32
}

public struct MTPRoute: Equatable, Sendable {
    public let expertID: Int
    public let weight: Float

    public init(expertID: Int, weight: Float) {
        self.expertID = expertID
        self.weight = weight
    }
}

public enum MTPRouter {
    public static func select(logits: [Float], topK: Int) throws -> [MTPRoute] {
        guard !logits.isEmpty, logits.allSatisfy(\.isFinite), topK > 0, topK <= logits.count
        else { throw MTPError.invalidShape("MTP router logits") }
        let selected = logits.indices.sorted {
            if logits[$0] != logits[$1] { return logits[$0] > logits[$1] }
            return $0 < $1
        }.prefix(topK)
        let maximum = logits[selected[selected.startIndex]]
        let probabilities = selected.map { exp(logits[$0] - maximum) }
        let selectedTotal = probabilities.reduce(Float.zero, +)
        guard selectedTotal.isFinite, selectedTotal > 0 else {
            throw MTPError.nonFiniteInput("MTP router selection")
        }
        return selected.indices.map { index in
            MTPRoute(
                expertID: selected[index],
                weight: Float(Float16(probabilities[index] / selectedTotal))
            )
        }
    }
}

public enum MTPMoE {
    public static func activate(gate: Float, up: Float) -> Float {
        Float(Float16(gate / (1 + exp(-gate)) * up))
    }

    public static func reduce(downs: [[Float]], weights: [Float], column: Int) throws -> Float {
        guard downs.count == weights.count, column >= 0,
            downs.allSatisfy({ column < $0.count }), weights.allSatisfy(\.isFinite)
        else { throw MTPError.invalidShape("MTP routed reduction") }
        var total = Float.zero
        for (down, weight) in zip(downs, weights) {
            total = fma(down[column], Float(Float16(weight)), total)
        }
        return Float(Float16(total))
    }
}

public struct MTPPreFCOutput: Equatable, Sendable {
    public let normalizedHidden: [Float]
    public let residual: [Float]
}

public enum MTPPreFC {
    public static let hiddenWidth = 10_240
    public static let hiddenDim = 2_560
    public static let streams = 4

    public static func combine(
        hidden: [Float], embedding: [Float], hiddenNorm: [Float], embeddingNorm: [Float],
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float],
        branchSink: ((String, [Float]) -> Void)? = nil
    ) throws -> MTPPreFCOutput {
        guard hidden.count == hiddenWidth, hiddenNorm.count == hiddenWidth,
            embedding.count == hiddenDim, embeddingNorm.count == hiddenDim
        else { throw MTPError.invalidShape("MTP pre-FC") }
        let embedding = embedding.map { Float(Float16($0)) }
        var normalizedHidden = [Float](repeating: 0, count: hiddenWidth)
        for stream in 0..<streams {
            let base = stream * hiddenDim
            let slice = Array(hidden[base..<(base + hiddenDim)])
            let weight = Array(hiddenNorm[base..<(base + hiddenDim)])
            normalizedHidden.replaceSubrange(
                base..<(base + hiddenDim),
                with: try MTPBF16.normalize(slice, weight: weight)
            )
        }
        let normalizedEmbedding = try MTPBF16.normalize(embedding, weight: embeddingNorm)
        let projectedEmbedding = try MTPBF16.rounded(
            fcEmbedding(normalizedEmbedding), count: hiddenDim, "MTP fc_embedding"
        )
        branchSink?("normalized_embedding", normalizedEmbedding)
        branchSink?("projected_embedding", projectedEmbedding)
        let collapsed = try MTPBF16.rounded(
            (0..<hiddenDim).map { column in
                var sum = Float.zero
                for stream in 0..<streams { sum += normalizedHidden[stream * hiddenDim + column] }
                return sum / Float(streams)
            }, count: hiddenDim, "MTP hidden mean")
        let projectedHidden = try MTPBF16.rounded(
            fcHidden(collapsed), count: hiddenDim, "MTP fc_hidden"
        )
        branchSink?("collapsed", collapsed)
        branchSink?("projected_hidden", projectedHidden)
        let fused = try MTPBF16.rounded(
            projectedHidden.indices.map { projectedHidden[$0] + projectedEmbedding[$0] },
            count: hiddenDim, "MTP pre-FC fusion"
        )
        let residual = (0..<streams).flatMap { _ in fused }
        return MTPPreFCOutput(normalizedHidden: normalizedHidden, residual: residual)
    }
}

public struct MTPHCRead: Equatable, Sendable {
    public let input: [Float]
    public let normalized: [Float]

    public init(input: [Float], normalized: [Float]) {
        self.input = input
        self.normalized = normalized
    }
}

enum MTPHyperConnectionMixer {
    static func read(
        residual: [Float], norm: [Float], hiddenDim: Int, streams: Int, lowRank: Int,
        down: ([Float]) throws -> [Float], up: ([Float]) throws -> [Float]
    ) throws -> MTPHCRead {
        let wide = hiddenDim * streams
        guard hiddenDim > 0, streams > 0, lowRank > 0,
            residual.count == wide, norm.count == wide
        else { throw MTPError.invalidShape("MTP mixer HC read") }
        var normalized = [Float](repeating: 0, count: wide)
        for stream in 0..<streams {
            let base = stream * hiddenDim
            let input = Array(residual[base..<(base + hiddenDim)])
            let weight = Array(norm[base..<(base + hiddenDim)])
            normalized.replaceSubrange(
                base..<(base + hiddenDim), with: try MTPBF16.normalize(input, weight: weight)
            )
        }
        let low = try MTPBF16.rounded(down(normalized), count: lowRank, "MTP mixer HC down")
        let activated = low.map { value -> Float in
            let scaled = value / Float(streams)
            return MTPBF16.round(scaled / (1 + exp(-scaled)))
        }
        let mixed = try MTPBF16.rounded(up(activated), count: wide, "MTP mixer HC up")
        var input = [Float](repeating: 0, count: hiddenDim)
        for stream in 0..<streams {
            for column in 0..<hiddenDim {
                let index = stream * hiddenDim + column
                let gate = MTPBF16.round(1 / (1 + exp(-mixed[index])))
                input[column] += gate * normalized[index]
            }
        }
        input = input.map { $0 / Float(streams) }
        return MTPHCRead(input: try MTPBF16.rounded(input, count: hiddenDim, "MTP HC read"), normalized: normalized)
    }

    static func write(
        residual: [Float], normalized: [Float], blockOutput: [Float],
        hiddenDim: Int, streams: Int, inject: ([Float]) throws -> [Float]
    ) throws -> [Float] {
        let wide = hiddenDim * streams
        guard hiddenDim > 0, streams > 0,
            residual.count == wide, normalized.count == wide, blockOutput.count == hiddenDim
        else { throw MTPError.invalidShape("MTP HC write") }
        _ = try MTPBF16.rounded(residual, count: wide, "MTP HC write residual")
        _ = try MTPBF16.rounded(normalized, count: wide, "MTP HC write normalized")
        let block = try MTPBF16.rounded(blockOutput, count: hiddenDim, "MTP HC write block")
        let projection = try MTPBF16.rounded(inject(normalized), count: streams, "MTP HC inject")
        var output = [Float](repeating: 0, count: wide)
        for stream in 0..<streams {
            let gate = MTPBF16.round(2 / (1 + exp(-projection[stream] / Float(streams))))
            for column in 0..<hiddenDim {
                let index = stream * hiddenDim + column
                output[index] = MTPBF16.round(residual[index] + block[column] * gate)
            }
        }
        return try MTPBF16.rounded(output, count: wide, "MTP HC write")
    }
}

public final class MTPDraftQSAState {
    public private(set) var keys: [Float] = []
    public private(set) var values: [Float] = []
    public private(set) var indexerKeys: [Float] = []

    public init() {}

    public func append(keys: [Float], values: [Float], indexerKeys: [Float]) throws {
        guard !keys.isEmpty, keys.count == values.count, !indexerKeys.isEmpty else {
            throw MTPError.invalidShape("MTP QSA append")
        }
        let roundedKeys = try MTPBF16.rounded(keys, "MTP QSA keys")
        let roundedValues = try MTPBF16.rounded(values, "MTP QSA values")
        let roundedIndexerKeys = try MTPBF16.rounded(indexerKeys, "MTP QSA indexer keys")
        self.keys.append(contentsOf: roundedKeys)
        self.values.append(contentsOf: roundedValues)
        self.indexerKeys.append(contentsOf: roundedIndexerKeys)
    }

    fileprivate func restore(_ other: MTPDraftQSAState) {
        keys = other.keys
        values = other.values
        indexerKeys = other.indexerKeys
    }

    fileprivate func copy() -> MTPDraftQSAState {
        let result = MTPDraftQSAState()
        result.keys = keys
        result.values = values
        result.indexerKeys = indexerKeys
        return result
    }
}

struct MTPQSAGeometry {
    let heads: Int
    let kvHeads: Int
    let headDim: Int
    let indexerHeads: Int
    let indexerDim: Int
    let rotaryDim: Int
    let budget: Int
    let compressRatio: Int
    let theta: Double
}

enum MTPDraftQSA {
    static func run(
        queryGate: [Float], keys: [Float], values: [Float], indexQuery: [Float], indexKey: [Float],
        queryNorm: [Float], keyNorm: [Float], indexQueryNorm: [Float], indexKeyNorm: [Float],
        position: Int, state: MTPDraftQSAState, geometry: MTPQSAGeometry
    ) throws -> [Float] {
        let qh = geometry.heads, kvh = geometry.kvHeads, dim = geometry.headDim
        let ih = geometry.indexerHeads, idim = geometry.indexerDim
        guard qh > 0, kvh > 0, dim > 0, ih > 0, idim > 0,
            geometry.rotaryDim > 0, geometry.rotaryDim <= dim, geometry.rotaryDim % 2 == 0,
            geometry.compressRatio > 0, geometry.budget > 0, position >= 0,
            queryGate.count == qh * 2 * dim, keys.count == kvh * dim, values.count == keys.count,
            indexQuery.count == ih * idim, indexKey.count == idim,
            queryNorm.count == dim, keyNorm.count == dim,
            indexQueryNorm.count == idim, indexKeyNorm.count == idim,
            state.keys.count == position * kvh * dim,
            state.values.count == state.keys.count,
            state.indexerKeys.count == position * idim
        else { throw MTPError.invalidShape("MTP QSA") }
        let checkpoint = state.copy()
        do {
            var queries = try MTPBF16.rounded(queryGate, "MTP QSA query/gate")
            let currentValues = try MTPBF16.rounded(values, "MTP QSA values")
            let currentIndexKey = try MTPBF16.rounded(indexKey, "MTP QSA index key")
            var currentKeys = try MTPBF16.rounded(keys, "MTP QSA keys")
            var indexQueries = try MTPBF16.rounded(indexQuery, "MTP QSA index query")
            for head in 0..<qh {
                try normalizeRoPE(
                    &queries, base: head * 2 * dim, dim: dim, rotary: geometry.rotaryDim,
                    weight: queryNorm, position: position, theta: geometry.theta
                )
            }
            for head in 0..<kvh {
                try normalizeRoPE(
                    &currentKeys, base: head * dim, dim: dim, rotary: geometry.rotaryDim,
                    weight: keyNorm, position: position, theta: geometry.theta
                )
            }
            for head in 0..<ih {
                try normalizeRoPE(
                    &indexQueries, base: head * idim, dim: idim, rotary: idim,
                    weight: indexQueryNorm, position: position, theta: geometry.theta
                )
            }
            try state.append(keys: currentKeys, values: currentValues, indexerKeys: currentIndexKey)
            let visible = position + 1
            let blockCount = (visible + geometry.compressRatio - 1) / geometry.compressRatio
            var pooled: [[Float]] = []
            pooled.reserveCapacity(blockCount)
            for block in 0..<blockCount {
                let first = block * geometry.compressRatio
                let end = min(first + geometry.compressRatio, visible)
                var mean = [Float](repeating: 0, count: idim)
                for cell in first..<end {
                    for column in 0..<idim {
                        mean[column] += state.indexerKeys[cell * idim + column]
                    }
                }
                var key = try MTPBF16.rounded(mean.map { $0 / Float(end - first) }, "MTP QSA pooled key")
                try normalizeRoPE(
                    &key, base: 0, dim: idim, rotary: idim, weight: indexKeyNorm,
                    position: first, theta: geometry.theta
                )
                pooled.append(key)
            }
            var scores = [Float](repeating: 0, count: blockCount)
            for block in 0..<blockCount {
                var score = Float.zero
                for head in 0..<ih {
                    var dot = Float.zero
                    for column in 0..<idim {
                        dot += indexQueries[head * idim + column] * pooled[block][column]
                    }
                    score += max(0, dot)
                }
                guard score.isFinite else { throw MTPError.nonFiniteInput("MTP QSA index score") }
                scores[block] = score
            }
            let selections = select(scores: scores, visible: visible, geometry: geometry)
            var output = [Float](repeating: 0, count: qh * dim)
            for head in 0..<qh {
                let kvHead = head * kvh / qh
                let queryBase = head * 2 * dim
                var logits = [Float](repeating: 0, count: selections.count)
                for (slot, cell) in selections.enumerated() {
                    var dot = Float.zero
                    for column in 0..<dim {
                        dot += queries[queryBase + column] * state.keys[(cell * kvh + kvHead) * dim + column]
                    }
                    logits[slot] = dot / sqrt(Float(dim))
                }
                guard let maximum = logits.max(), maximum.isFinite else {
                    throw MTPError.nonFiniteInput("MTP QSA logits")
                }
                let weights = logits.map { exp($0 - maximum) }
                let denominator = weights.reduce(0, +)
                guard denominator.isFinite, denominator > 0 else {
                    throw MTPError.nonFiniteInput("MTP QSA softmax")
                }
                for column in 0..<dim {
                    var attention = Float.zero
                    for (slot, cell) in selections.enumerated() {
                        attention +=
                            weights[slot] / denominator
                            * state.values[(cell * kvh + kvHead) * dim + column]
                    }
                    let gate = 1 / (1 + exp(-queries[queryBase + dim + column]))
                    output[head * dim + column] = MTPBF16.round(attention * gate)
                }
            }
            return try MTPBF16.rounded(output, "MTP QSA output")
        } catch {
            state.restore(checkpoint)
            throw error
        }
    }

    private static func normalizeRoPE(
        _ values: inout [Float], base: Int, dim: Int, rotary: Int,
        weight: [Float], position: Int, theta: Double
    ) throws {
        let normalized = try MTPBF16.normalize(
            Array(values[base..<(base + dim)]), weight: weight
        )
        values.replaceSubrange(base..<(base + dim), with: normalized)
        for pair in 0..<(rotary / 2) {
            let angle = Float(position) * Float(pow(theta, -2.0 * Double(pair) / Double(rotary)))
            let cosine = cos(angle), sine = sin(angle)
            let lower = values[base + pair], upper = values[base + rotary / 2 + pair]
            values[base + pair] = MTPBF16.round(lower * cosine - upper * sine)
            values[base + rotary / 2 + pair] = MTPBF16.round(lower * sine + upper * cosine)
        }
    }

    private static func select(scores: [Float], visible: Int, geometry: MTPQSAGeometry) -> [Int] {
        let width = geometry.budget + geometry.compressRatio - 1
        guard visible > width else { return Array(0..<visible) }
        let ratio = geometry.compressRatio
        let complete = visible / ratio * ratio
        var keep = [Bool](repeating: false, count: visible)
        for cell in complete..<visible { keep[cell] = true }
        var remaining = width - (visible - complete)
        let ranked = scores.prefix(complete / ratio).indices.sorted {
            if scores[$0] != scores[$1] { return scores[$0] > scores[$1] }
            return $0 < $1
        }
        for block in ranked where remaining > 0 {
            let take = min(ratio, remaining)
            for offset in 0..<take { keep[block * ratio + offset] = true }
            remaining -= take
        }
        return keep.indices.filter { keep[$0] }
    }
}

public final class MTPDraftState {
    public let qsa = MTPDraftQSAState()
    public private(set) var residual = [Float](repeating: 0, count: MTPPreFC.hiddenWidth)
    public private(set) var multiHidden: [Float] = []
    public private(set) var sampleHidden: [Float] = []
    public private(set) var vocabularySize = 0
    public private(set) var nextPosition = 0
    public private(set) var revision = 0

    public init() {}

    fileprivate func apply(result: MTPDraftResult) {
        apply(residual: result.residual, multiHidden: result.multiHidden)
        sampleHidden = result.sampleHidden
        vocabularySize = result.logits.count
    }

    fileprivate func apply(residual: [Float], multiHidden: [Float]) {
        self.residual = residual
        self.multiHidden = multiHidden
        nextPosition += 1
        revision += 1
    }

    public func restore(_ snapshot: MTPDraftStateSnapshot, advanceRevision: Bool = true) {
        residual = snapshot.residual
        multiHidden = snapshot.multiHidden
        sampleHidden = snapshot.sampleHidden
        vocabularySize = snapshot.vocabularySize
        nextPosition = snapshot.nextPosition
        qsa.restore(snapshot.qsa)
        if advanceRevision { revision += 1 }
    }
}

public struct MTPDraftStateSnapshot {
    let residual: [Float]
    let multiHidden: [Float]
    let sampleHidden: [Float]
    let vocabularySize: Int
    let nextPosition: Int
    let revision: Int
    let qsa: MTPDraftQSAState

    public init(state: MTPDraftState) {
        residual = state.residual
        multiHidden = state.multiHidden
        sampleHidden = state.sampleHidden
        vocabularySize = state.vocabularySize
        nextPosition = state.nextPosition
        revision = state.revision
        qsa = state.qsa.copy()
    }
}

public struct MTPDraftLayerOperations {
    let mixerRead: ([Float]) throws -> MTPHCRead
    let attentionRead: ([Float]) throws -> MTPHCRead
    let qsa: ([Float], Int, MTPDraftQSAState) throws -> [Float]
    let attentionWrite: ([Float], [Float], [Float]) throws -> [Float]
    let mlpRead: ([Float]) throws -> MTPHCRead
    let moe: ([Float]) throws -> [Float]
    let mlpWrite: ([Float], [Float], [Float]) throws -> [Float]
    let lmHead: ([Float]) throws -> [Float]

    public init(
        mixerRead: @escaping ([Float]) throws -> MTPHCRead,
        attentionRead: @escaping ([Float]) throws -> MTPHCRead,
        qsa: @escaping ([Float], Int, MTPDraftQSAState) throws -> [Float],
        attentionWrite: @escaping ([Float], [Float], [Float]) throws -> [Float],
        mlpRead: @escaping ([Float]) throws -> MTPHCRead,
        moe: @escaping ([Float]) throws -> [Float],
        mlpWrite: @escaping ([Float], [Float], [Float]) throws -> [Float],
        lmHead: @escaping ([Float]) throws -> [Float]
    ) {
        self.mixerRead = mixerRead
        self.attentionRead = attentionRead
        self.qsa = qsa
        self.attentionWrite = attentionWrite
        self.mlpRead = mlpRead
        self.moe = moe
        self.mlpWrite = mlpWrite
        self.lmHead = lmHead
    }
}

public struct MTPDraftResult: Equatable, Sendable {
    public let residual: [Float]
    public let multiHidden: [Float]
    public let sampleHidden: [Float]
    public let logits: [Float]
    public let token: Int
}

public enum MTPDraftExecutor {
    private struct LayerResult {
        let residual: [Float]
        let multiHidden: [Float]
    }

    public static func run(
        hidden: [Float], embedding: [Float], hiddenNorm: [Float], embeddingNorm: [Float],
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float],
        operations: MTPDraftLayerOperations, state: MTPDraftState,
        stageSink: ((String, [Float]) -> Void)? = nil
    ) throws -> MTPDraftResult {
        let snapshot = MTPDraftStateSnapshot(state: state)
        do {
            let layer = try executeLayer(
                hidden: hidden, embedding: embedding, hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
                fcHidden: fcHidden, fcEmbedding: fcEmbedding, operations: operations, state: state,
                stageSink: stageSink
            )
            let mixed = try operations.mixerRead(layer.residual)
            try require(mixed.normalized.count == MTPPreFC.hiddenWidth, "MTP mixer HC norm")
            let sampleHidden = try MTPBF16.rounded(
                mixed.input, count: MTPPreFC.hiddenDim, "MTP mixer HC input"
            )
            stageSink?("mixer_input", mixed.input)
            stageSink?("mixer_normalized", mixed.normalized)
            let logits = try operations.lmHead(sampleHidden)
            let token = try MTPBF16.greedyArgmax(logits)
            let result = MTPDraftResult(
                residual: layer.residual, multiHidden: layer.multiHidden, sampleHidden: sampleHidden,
                logits: logits, token: token
            )
            state.apply(result: result)
            return result
        } catch {
            state.restore(snapshot)
            throw error
        }
    }

    public static func commit(
        hidden: [Float], embedding: [Float], hiddenNorm: [Float], embeddingNorm: [Float],
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float],
        operations: MTPDraftLayerOperations, state: MTPDraftState,
        stageSink: ((String, [Float]) -> Void)? = nil
    ) throws {
        let snapshot = MTPDraftStateSnapshot(state: state)
        do {
            let layer = try executeLayer(
                hidden: hidden, embedding: embedding, hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
                fcHidden: fcHidden, fcEmbedding: fcEmbedding, operations: operations, state: state,
                stageSink: stageSink
            )
            state.apply(residual: layer.residual, multiHidden: layer.multiHidden)
        } catch {
            state.restore(snapshot)
            throw error
        }
    }

    private static func executeLayer(
        hidden: [Float], embedding: [Float], hiddenNorm: [Float], embeddingNorm: [Float],
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float],
        operations: MTPDraftLayerOperations, state: MTPDraftState,
        stageSink: ((String, [Float]) -> Void)?
    ) throws -> LayerResult {
        stageSink?("target_hidden", hidden)
        stageSink?("draft_embedding", embedding)
        let combined = try MTPPreFC.combine(
            hidden: hidden, embedding: embedding, hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
            fcHidden: fcHidden, fcEmbedding: fcEmbedding, branchSink: stageSink
        )
        stageSink?("prefc_fused", combined.residual)
        let attention = try operations.attentionRead(combined.residual)
        try require(attention.input.count == MTPPreFC.hiddenDim, "MTP attention HC input")
        try require(attention.normalized.count == MTPPreFC.hiddenWidth, "MTP attention HC norm")
        stageSink?("attention_input", attention.input)
        stageSink?("attention_normalized", attention.normalized)
        let qsa = try MTPBF16.rounded(
            operations.qsa(attention.input, state.nextPosition, state.qsa),
            count: MTPPreFC.hiddenDim, "MTP QSA"
        )
        stageSink?("attention_output", qsa)
        let attentionResidual = try MTPBF16.rounded(
            operations.attentionWrite(combined.residual, attention.normalized, qsa),
            count: MTPPreFC.hiddenWidth, "MTP attention HC write"
        )
        let mlp = try operations.mlpRead(attentionResidual)
        try require(mlp.input.count == MTPPreFC.hiddenDim, "MTP MLP HC input")
        try require(mlp.normalized.count == MTPPreFC.hiddenWidth, "MTP MLP HC norm")
        stageSink?("mlp_input", mlp.input)
        stageSink?("mlp_normalized", mlp.normalized)
        let multiHidden = try MTPBF16.rounded(
            operations.moe(mlp.input), count: MTPPreFC.hiddenDim, "MTP MoE"
        )
        stageSink?("moe_output", multiHidden)
        let residual = try MTPBF16.rounded(
            operations.mlpWrite(attentionResidual, mlp.normalized, multiHidden),
            count: MTPPreFC.hiddenWidth, "MTP MLP HC write"
        )
        stageSink?("draft_residual", residual)
        return LayerResult(residual: residual, multiHidden: multiHidden)
    }

    private static func require(_ condition: Bool, _ name: String) throws {
        guard condition else { throw MTPError.invalidShape(name) }
    }
}
