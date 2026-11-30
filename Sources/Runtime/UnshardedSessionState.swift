import Foundation

public enum UnshardedStateError: Error, Equatable, Sendable {
    case invalidLayer(Int)
    case invalidShape(String)
}

public final class UnshardedGDNState {
    public var recurrence: [Float]
    public var convolution: [Float]

    init(geometry: Qwen38Geometry) {
        recurrence = [Float](repeating: 0, count: geometry.gdnValueHeads * geometry.gdnKeyDim * geometry.gdnValueDim)
        let channels = geometry.gdnKeyHeads * geometry.gdnKeyDim * 2 + geometry.gdnValueHeads * geometry.gdnValueDim
        convolution = [Float](repeating: 0, count: channels * (geometry.gdnConvKernelSize - 1))
    }
}

public final class UnshardedQSAState {
    public var keys: [Float16] = []
    public var values: [Float16] = []
    public var rawCurrentBlock: [[Float]] = []
    public var pooledIndexerKeys: [[Float]] = []
    public private(set) var finalizedPositions = 0

    fileprivate func finalize(geometry: Qwen38Geometry) {
        let ratio = geometry.indexerCompressRatio
        guard rawCurrentBlock.count == ratio else { return }
        let pooled = (0..<geometry.indexerHeadDim).map { dimension in
            rawCurrentBlock.reduce(Float.zero) { $0 + $1[dimension] } / Float(ratio)
        }
        pooledIndexerKeys.append(pooled)
        rawCurrentBlock.removeAll(keepingCapacity: true)
        finalizedPositions += ratio
    }
}

public final class UnshardedSessionState {
    public let geometry: Qwen38Geometry
    public var residual: [Float16]
    public private(set) var pleHistory: [[Float]]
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
        pleHistory = [[Float]](
            repeating: [Float](repeating: 0, count: geometry.hcStreams * geometry.hiddenDim),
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
        state.keys.append(contentsOf: keys.map(Float16.init))
        state.values.append(contentsOf: values.map(Float16.init))
        state.rawCurrentBlock.append(indexerKeys)
        state.finalize(geometry: geometry)
    }

    public func appendPLE(token: Int, normalized: [Float]) throws {
        guard normalized.count == geometry.hcStreams * geometry.hiddenDim else {
            throw UnshardedStateError.invalidShape("PLE normalized row")
        }
        pleTokens.append(token)
        pleHistory.removeFirst()
        pleHistory.append(normalized)
    }
}
