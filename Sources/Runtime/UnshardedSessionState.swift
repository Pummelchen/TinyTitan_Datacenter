import Foundation

public enum UnshardedStateError: Error, Equatable, Sendable {
    case invalidLayer(Int)
    case invalidShape(String)
}

struct UnshardedGDNStateSnapshot: Equatable {
    let recurrence: [Float]
    let convolution: [Float16]
}

struct UnshardedQSAStateSnapshot: Equatable {
    let keys: [Float16]
    let values: [Float16]
    let rawCurrentBlock: [[Float16]]
    let pooledIndexerKeys: [[Float16]]
    let finalizedPositions: Int
}

struct UnshardedSessionStateSnapshot: Equatable {
    let residual: [Float16]
    let pleHistory: [[Float16]]
    let pleTokens: [Int]
    let nextPosition: Int
    let gdn: [Int: UnshardedGDNStateSnapshot]
    let qsa: [Int: UnshardedQSAStateSnapshot]
}

public final class UnshardedGDNState {
    public var recurrence: [Float]
    public var convolution: [Float16]

    init(geometry: Qwen38Geometry) {
        recurrence = [Float](repeating: 0, count: geometry.gdnValueHeads * geometry.gdnKeyDim * geometry.gdnValueDim)
        let channels = geometry.gdnKeyHeads * geometry.gdnKeyDim * 2 + geometry.gdnValueHeads * geometry.gdnValueDim
        convolution = [Float16](repeating: 0, count: channels * (geometry.gdnConvKernelSize - 1))
    }
}

public final class UnshardedQSAState {
    public var keys: [Float16] = []
    public var values: [Float16] = []
    public var rawCurrentBlock: [[Float16]] = []
    public var pooledIndexerKeys: [[Float16]] = []
    public internal(set) var finalizedPositions = 0

    fileprivate func finalize(geometry: Qwen38Geometry) {
        let ratio = geometry.indexerCompressRatio
        guard rawCurrentBlock.count == ratio else { return }
        let pooled = (0..<geometry.indexerHeadDim).map { dimension in
            let mean = rawCurrentBlock.reduce(Float.zero) { $0 + Float($1[dimension]) } / Float(ratio)
            return Float16(mean)
        }
        pooledIndexerKeys.append(pooled)
        rawCurrentBlock.removeAll(keepingCapacity: true)
        finalizedPositions += ratio
    }
}

public final class UnshardedSessionState {
    public let geometry: Qwen38Geometry
    public var residual: [Float16]
    public private(set) var pleHistory: [[Float16]]
    public private(set) var pleTokens: [Int] = []
    public internal(set) var nextPosition = 0
    public var lastTokenWasEOS: Bool { pleTokens.last == geometry.eosTokenID }
    private var gdnStorage: [Int: UnshardedGDNState] = [:]
    private var qsaStorage: [Int: UnshardedQSAState] = [:]

    public var gdnStates: [Int: UnshardedGDNState] { gdnStorage }
    public var qsaStates: [Int: UnshardedQSAState] { qsaStorage }

    public init(geometry: Qwen38Geometry) {
        self.geometry = geometry
        residual = [Float16](repeating: 0, count: geometry.hcStreams * geometry.hiddenDim)
        pleHistory = [[Float16]](
            repeating: [Float16](repeating: 0, count: geometry.hcStreams * geometry.hiddenDim),
            count: 9
        )
    }

    public func gdn(layer: Int) -> UnshardedGDNState {
        precondition(geometry.gdnLayers.contains(layer))
        if let existing = gdnStorage[layer] { return existing }
        let state = UnshardedGDNState(geometry: geometry)
        gdnStorage[layer] = state
        return state
    }

    public func qsa(layer: Int) -> UnshardedQSAState {
        precondition(geometry.qsaLayers.contains(layer))
        if let existing = qsaStorage[layer] { return existing }
        let state = UnshardedQSAState()
        qsaStorage[layer] = state
        return state
    }

    public func appendQSA(layer: Int, keys: [Float], values: [Float], indexerKeys: [Float]) throws {
        guard geometry.qsaLayers.contains(layer) else { throw UnshardedStateError.invalidLayer(layer) }
        guard keys.count == geometry.qsaKVHeads * geometry.qsaHeadDim,
              values.count == keys.count,
              indexerKeys.count == geometry.indexerHeadDim
        else { throw UnshardedStateError.invalidShape("QSA layer \(layer)") }
        let state = qsa(layer: layer)
        state.keys.append(contentsOf: keys.map { Float16($0) })
        state.values.append(contentsOf: values.map { Float16($0) })
        state.rawCurrentBlock.append(indexerKeys.map { Float16($0) })
        state.finalize(geometry: geometry)
    }

    public func appendPLE(token: Int, normalized: [Float16]) throws {
        guard normalized.count == geometry.hcStreams * geometry.hiddenDim else {
            throw UnshardedStateError.invalidShape("PLE normalized row")
        }
        pleTokens.append(token)
        pleHistory.removeFirst()
        pleHistory.append(normalized)
    }

    func snapshot() -> UnshardedSessionStateSnapshot {
        UnshardedSessionStateSnapshot(
            residual: residual, pleHistory: pleHistory, pleTokens: pleTokens, nextPosition: nextPosition,
            gdn: gdnStorage.mapValues { UnshardedGDNStateSnapshot(recurrence: $0.recurrence, convolution: $0.convolution) },
            qsa: qsaStorage.mapValues {
                UnshardedQSAStateSnapshot(
                    keys: $0.keys, values: $0.values, rawCurrentBlock: $0.rawCurrentBlock,
                    pooledIndexerKeys: $0.pooledIndexerKeys, finalizedPositions: $0.finalizedPositions
                )
            }
        )
    }

    func restore(_ snapshot: UnshardedSessionStateSnapshot) {
        residual = snapshot.residual
        pleHistory = snapshot.pleHistory
        pleTokens = snapshot.pleTokens
        nextPosition = snapshot.nextPosition
        gdnStorage = snapshot.gdn.mapValues { saved in
            let state = UnshardedGDNState(geometry: geometry)
            state.recurrence = saved.recurrence
            state.convolution = saved.convolution
            return state
        }
        qsaStorage = snapshot.qsa.mapValues { saved in
            let state = UnshardedQSAState()
            state.keys = saved.keys
            state.values = saved.values
            state.rawCurrentBlock = saved.rawCurrentBlock
            state.pooledIndexerKeys = saved.pooledIndexerKeys
            state.finalizedPositions = saved.finalizedPositions
            return state
        }
    }
}
