import Foundation
import Core

private struct DistributedProductionBackendState: Codable {
    let previousTokens: [Int]
    let backendState: Data
}

public final class DistributedProductionRunnerBackend: DistributedModelRunnerBackend {
    private let backend: DistributedBackend
    private let transport: any DistributedRunnerTransporting
    private let configuration: DistributedModelRunConfiguration
    private var previousTokens: [Int] = []

    public init(
        backend: DistributedBackend, transport: any DistributedRunnerTransporting,
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration()
    ) {
        self.backend = backend
        self.transport = transport
        self.configuration = configuration
    }

    public func embedding(token: Int) throws -> [Float16] {
        guard token >= 0, token < configuration.vocabularySize, configuration.vocabularySize % 4 == 0 else {
            throw DistributedModelRunnerError.invalidToken(token)
        }
        var values = try backend.embeddingRow(
            token: token, vocabularySize: configuration.vocabularySize
        )
        let shardSize = configuration.vocabularySize / 4
        guard let root = Rank(rawValue: UInt8(token / shardSize)) else {
            throw DistributedModelRunnerError.invalidToken(token)
        }
        let hiddenDim = backend.configuration.hiddenDim
        if values.isEmpty { values = [Float](repeating: 0, count: hiddenDim) }
        try transport.broadcastFP32(&values, root: root)
        guard values.count == hiddenDim, values.allSatisfy(\.isFinite) else {
            throw DistributedBackendError.invalidShape("broadcast embedding")
        }
        return (0..<backend.configuration.hcStreams).flatMap { _ in values.map(Float16.init) }
    }

    public func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16] {
        let output = try backend.executePLE(
            token: token, previousTokens: previousTokens, residual: residual, transport: transport
        )
        previousTokens.append(token)
        return output
    }

    public func finalDecision(residual: [Float16]) throws -> (logit: Float, token: Int) {
        try backend.finalDecision(
            residual: residual, vocabularySize: configuration.vocabularySize, transport: transport
        )
    }

    public func captureFullState() throws -> Data {
        let encoder = PropertyListEncoder()
        encoder.outputFormat = .binary
        return try encoder.encode(DistributedProductionBackendState(
            previousTokens: previousTokens, backendState: try backend.captureFullState()
        ))
    }

    public func validateFullState(_ data: Data) throws {
        let saved = try PropertyListDecoder().decode(DistributedProductionBackendState.self, from: data)
        guard saved.previousTokens.count <= configuration.maxContextLength,
              saved.previousTokens.allSatisfy({ $0 >= 0 && $0 < configuration.vocabularySize })
        else { throw DistributedBackendError.invalidShape("previous-token history") }
        let backendDescriptor = try backend.checkpointDescriptor(for: saved.backendState)
        guard backendDescriptor.position == saved.previousTokens.count else {
            throw DistributedBackendError.invalidShape("backend/history position")
        }
    }

    public func restoreFullState(from data: Data) throws {
        try validateFullState(data)
        let saved = try PropertyListDecoder().decode(DistributedProductionBackendState.self, from: data)
        try backend.restoreFullState(from: saved.backendState)
        previousTokens = saved.previousTokens
    }

    public func checkpointDescriptor() throws -> DistributedCheckpointDescriptor {
        var descriptor = try backend.checkpointDescriptor()
        descriptor = DistributedCheckpointDescriptor(
            rank: descriptor.rank, clusterIdentity: descriptor.clusterIdentity,
            modelIdentity: descriptor.modelIdentity, packageIdentity: descriptor.packageIdentity,
            position: previousTokens.count, cacheCapacity: descriptor.cacheCapacity
        )
        return descriptor
    }

    public func checkpointBarrier(position: Int) throws {
        try transport.checkpointBarrier(position: position)
    }

    public func abort() throws { try transport.abort() }
}

extension DistributedModelRunner where Backend == DistributedProductionRunnerBackend {
    public convenience init(
        backend: DistributedBackend, transport: DistributedCoordinatedTransport,
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration()
    ) throws {
        let descriptor = try backend.checkpointDescriptor()
        let layerExecutor = DistributedLayerExecutor(
            rank: backend.rank, backend: backend, allReduce: transport,
            cacheCapacity: descriptor.cacheCapacity ?? 0
        )
        let runnerBackend = DistributedProductionRunnerBackend(
            backend: backend, transport: transport, configuration: configuration
        )
        try self.init(configuration: configuration, layerExecutor: layerExecutor, backend: runnerBackend)
    }
}
