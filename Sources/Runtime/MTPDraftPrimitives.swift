import Foundation

public enum MTPError: Error, Equatable, Sendable {
    case invalidShape(String)
    case staleState(expected: Int, actual: Int)
    case invalidTransaction(String)
}

enum MTPBF16 {
    static func round(_ value: Float) -> Float {
        let bits = value.bitPattern
        let rounded = (bits &+ 0x7FFF &+ ((bits >> 16) & 1)) & 0xFFFF_0000
        return Float(bitPattern: rounded)
    }

    static func normalize(_ input: [Float], weight: [Float]) -> [Float] {
        let scale = 1 / sqrt(input.reduce(Float.zero) { $0 + $1 * $1 } / Float(input.count) + 1e-6)
        return input.indices.map { round(input[$0] * scale * weight[$0]) }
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
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float]
    ) throws -> MTPPreFCOutput {
        guard hidden.count == hiddenWidth, hiddenNorm.count == hiddenWidth,
              embedding.count == hiddenDim, embeddingNorm.count == hiddenDim
        else { throw MTPError.invalidShape("MTP pre-FC") }
        let normalizedHidden = MTPBF16.normalize(hidden, weight: hiddenNorm)
        let normalizedEmbedding = MTPBF16.normalize(embedding, weight: embeddingNorm)
        let projectedEmbedding = try fcEmbedding(normalizedEmbedding).map(MTPBF16.round)
        guard projectedEmbedding.count == hiddenDim else {
            throw MTPError.invalidShape("MTP fc_embedding")
        }
        var residual = [Float](repeating: 0, count: hiddenWidth)
        for stream in 0..<streams {
            let base = stream * hiddenDim
            let input = Array(normalizedHidden[base..<(base + hiddenDim)])
            let projected = try fcHidden(input).map(MTPBF16.round)
            guard projected.count == hiddenDim else { throw MTPError.invalidShape("MTP fc_hidden") }
            for column in 0..<hiddenDim {
                residual[base + column] = MTPBF16.round(projected[column] + projectedEmbedding[column])
            }
        }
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
            normalized.replaceSubrange(base..<(base + hiddenDim), with: MTPBF16.normalize(input, weight: weight))
        }
        let low = try down(normalized).map(MTPBF16.round)
        guard low.count == lowRank else { throw MTPError.invalidShape("MTP mixer HC down") }
        let activated = low.map { value -> Float in
            let scaled = value / Float(streams)
            return MTPBF16.round(scaled / (1 + exp(-scaled)))
        }
        let mixed = try up(activated).map(MTPBF16.round)
        guard mixed.count == wide else { throw MTPError.invalidShape("MTP mixer HC up") }
        var input = [Float](repeating: 0, count: hiddenDim)
        for stream in 0..<streams {
            for column in 0..<hiddenDim {
                let index = stream * hiddenDim + column
                let gate = MTPBF16.round(1 / (1 + exp(-mixed[index])))
                input[column] += gate * normalized[index] / Float(streams)
            }
        }
        return MTPHCRead(input: input.map(MTPBF16.round), normalized: normalized)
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
        self.keys.append(contentsOf: keys.map(MTPBF16.round))
        self.values.append(contentsOf: values.map(MTPBF16.round))
        self.indexerKeys.append(contentsOf: indexerKeys.map(MTPBF16.round))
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

public final class MTPDraftState {
    public let qsa = MTPDraftQSAState()
    public private(set) var residual = [Float](repeating: 0, count: MTPPreFC.hiddenWidth)
    public private(set) var multiHidden: [Float] = []
    public private(set) var sampleHidden: [Float] = []
    public private(set) var nextPosition = 0
    public private(set) var revision = 0

    public init() {}

    fileprivate func apply(result: MTPDraftResult) {
        residual = result.residual
        multiHidden = result.multiHidden
        sampleHidden = result.sampleHidden
        nextPosition += 1
        revision += 1
    }

    func restore(_ snapshot: MTPDraftStateSnapshot) {
        residual = snapshot.residual
        multiHidden = snapshot.multiHidden
        sampleHidden = snapshot.sampleHidden
        nextPosition = snapshot.nextPosition
        qsa.restore(snapshot.qsa)
        revision += 1
    }
}

struct MTPDraftStateSnapshot {
    let residual: [Float]
    let multiHidden: [Float]
    let sampleHidden: [Float]
    let nextPosition: Int
    let revision: Int
    let qsa: MTPDraftQSAState

    init(state: MTPDraftState) {
        residual = state.residual
        multiHidden = state.multiHidden
        sampleHidden = state.sampleHidden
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
    let sampleNorm: ([Float], [Float]) throws -> [Float]
    let lmHead: ([Float]) throws -> [Float]

    public init(
        mixerRead: @escaping ([Float]) throws -> MTPHCRead,
        attentionRead: @escaping ([Float]) throws -> MTPHCRead,
        qsa: @escaping ([Float], Int, MTPDraftQSAState) throws -> [Float],
        attentionWrite: @escaping ([Float], [Float], [Float]) throws -> [Float],
        mlpRead: @escaping ([Float]) throws -> MTPHCRead,
        moe: @escaping ([Float]) throws -> [Float],
        mlpWrite: @escaping ([Float], [Float], [Float]) throws -> [Float],
        sampleNorm: @escaping ([Float], [Float]) throws -> [Float],
        lmHead: @escaping ([Float]) throws -> [Float]
    ) {
        self.mixerRead = mixerRead
        self.attentionRead = attentionRead
        self.qsa = qsa
        self.attentionWrite = attentionWrite
        self.mlpRead = mlpRead
        self.moe = moe
        self.mlpWrite = mlpWrite
        self.sampleNorm = sampleNorm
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
    public static func run(
        hidden: [Float], embedding: [Float], hiddenNorm: [Float], embeddingNorm: [Float],
        fcHidden: ([Float]) throws -> [Float], fcEmbedding: ([Float]) throws -> [Float],
        operations: MTPDraftLayerOperations, state: MTPDraftState
    ) throws -> MTPDraftResult {
        let snapshot = MTPDraftStateSnapshot(state: state)
        do {
            let combined = try MTPPreFC.combine(
                hidden: hidden, embedding: embedding, hiddenNorm: hiddenNorm, embeddingNorm: embeddingNorm,
                fcHidden: fcHidden, fcEmbedding: fcEmbedding
            )
            let mixed = try operations.mixerRead(combined.residual)
            try require(mixed.input.count == MTPPreFC.hiddenDim, "MTP mixer HC input")
            try require(mixed.normalized.count == MTPPreFC.hiddenWidth, "MTP mixer HC norm")
            let attention = try operations.attentionRead(mixed.input)
            try require(attention.input.count == MTPPreFC.hiddenDim, "MTP attention HC input")
            try require(attention.normalized.count == MTPPreFC.hiddenWidth, "MTP attention HC norm")
            let qsa = try operations.qsa(attention.input, state.nextPosition, state.qsa).map(MTPBF16.round)
            try require(qsa.count == MTPPreFC.hiddenDim, "MTP QSA")
            let attentionResidual = try operations.attentionWrite(
                combined.residual, attention.normalized, qsa
            ).map(MTPBF16.round)
            try require(attentionResidual.count == MTPPreFC.hiddenWidth, "MTP attention HC write")
            let mlp = try operations.mlpRead(attentionResidual)
            try require(mlp.input.count == MTPPreFC.hiddenDim, "MTP MLP HC input")
            try require(mlp.normalized.count == MTPPreFC.hiddenWidth, "MTP MLP HC norm")
            let multiHidden = try operations.moe(mlp.input).map(MTPBF16.round)
            try require(multiHidden.count == MTPPreFC.hiddenDim, "MTP MoE")
            let residual = try operations.mlpWrite(attentionResidual, mlp.normalized, multiHidden).map(MTPBF16.round)
            try require(residual.count == MTPPreFC.hiddenWidth, "MTP MLP HC write")
            let sampleHidden = try operations.sampleNorm(multiHidden, residual).map(MTPBF16.round)
            try require(sampleHidden.count == MTPPreFC.hiddenDim, "MTP sample norm")
            let logits = try operations.lmHead(sampleHidden)
            let token = try UnshardedMath.greedyArgmax(logits)
            let result = MTPDraftResult(
                residual: residual, multiHidden: multiHidden, sampleHidden: sampleHidden,
                logits: logits, token: token
            )
            state.apply(result: result)
            return result
        } catch {
            state.restore(snapshot)
            throw error
        }
    }

    private static func require(_ condition: Bool, _ name: String) throws {
        guard condition else { throw MTPError.invalidShape(name) }
    }
}
