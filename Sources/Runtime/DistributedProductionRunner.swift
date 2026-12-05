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

    public func rewindPLEPreviousTokens(to count: Int) {
        if previousTokens.count > count {
            previousTokens.removeLast(previousTokens.count - count)
        }
    }

    public func finalDecision(residual: [Float16]) throws -> (logit: Float, token: Int) {
        try backend.finalDecision(
            residual: residual, vocabularySize: configuration.vocabularySize, transport: transport
        )
    }

    internal var underlyingBackend: DistributedBackend { backend }

    internal func finalDecisionFromGPU(
        pendingMLPWriteLayer: Int, pendingMOEOutput: [Float]
    ) throws -> (logit: Float, token: Int) {
        try backend.finalDecisionFromGPU(
            pendingMLPWriteLayer: pendingMLPWriteLayer,
            pendingMOEOutput: pendingMOEOutput,
            vocabularySize: configuration.vocabularySize,
            transport: transport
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

    public var requiresCompleteCheckpointIdentity: Bool { true }

    public func normalizingLayerCheckpointDescriptor(
        _ descriptor: DistributedCheckpointDescriptor
    ) throws -> DistributedCheckpointDescriptor {
        let identity = try checkpointDescriptor()
        return DistributedCheckpointDescriptor(
            rank: descriptor.rank, clusterIdentity: identity.clusterIdentity,
            modelIdentity: identity.modelIdentity, packageIdentity: identity.packageIdentity,
            position: identity.position, cacheCapacity: descriptor.cacheCapacity
        )
    }

    public func agreeCheckpoint(_ checkpoint: DistributedModelCheckpoint, restoring: Bool) throws -> Core.Digest? {
        // Sharded KV/GDN state differs by rank. Bind the four member hashes in ring rank order.
        struct Member: Encodable {
            let backend: Core.Digest
            let executor: Core.Digest
            let backendDescriptor: DistributedCheckpointDescriptor
            let layerDescriptor: DistributedCheckpointDescriptor
        }
        let member = Member(
            backend: .sha256(checkpoint.backendState), executor: .sha256(checkpoint.layerExecutorState),
            backendDescriptor: checkpoint.backendDescriptor, layerDescriptor: checkpoint.layerDescriptor
        )
        let local = Core.Digest.sha256(domain: "ttdd.checkpoint.member.v1", content: try CanonicalJSON.encode(member))
        let members = try transport.gatherCheckpointDigests(local)

        // The ranks must also agree on shared token history, residual, and synchronized cache.
        struct History: Decodable { let previousTokens: [Int] }
        struct Cache: Decodable { let cacheState: SynchronizedGlobalExpertCacheState }
        struct Shared: Encodable {
            let schema: Int
            let configuration: DistributedModelRunConfiguration
            let position: Int
            let token: Int?
            let phase: DistributedModelRunnerPhase
            let residual: Core.Digest
            let history: [Int]
            let cache: SynchronizedGlobalExpertCacheState
        }
        let shared = Shared(
            schema: checkpoint.schemaVersion, configuration: checkpoint.configuration,
            position: checkpoint.nextPosition, token: checkpoint.lastOutputToken, phase: checkpoint.phase,
            residual: checkpoint.residual.withUnsafeBytes { .sha256(Data($0)) },
            history: try PropertyListDecoder().decode(History.self, from: checkpoint.backendState).previousTokens,
            cache: try JSONDecoder().decode(Cache.self, from: checkpoint.layerExecutorState).cacheState
        )
        var setBytes = try CanonicalJSON.encode(shared)
        for digest in members { setBytes.append(digest.bytes) }
        let identity = Core.Digest.sha256(domain: "ttdd.checkpoint.set.v1", content: setBytes)

        // The same collective sequence runs even when a peer presents the wrong set.
        var voteBytes = identity.bytes
        voteBytes.append(restoring ? 1 : 0)
        if let certificate = checkpoint.clusterCheckpointID { voteBytes.append(certificate.bytes) }
        let vote = Core.Digest.sha256(domain: "ttdd.checkpoint.vote.v1", content: voteBytes)
        let votes = try transport.gatherCheckpointDigests(vote)
        guard members.count == 4, votes.count == 4, votes.allSatisfy({ $0 == vote }),
              !restoring || checkpoint.clusterCheckpointID == identity
        else { throw DistributedModelRunnerError.checkpointSetMismatch }
        return identity
    }

    public func checkpointBarrier(position: Int) throws {
        try transport.checkpointBarrier(position: position)
    }

    public func abort() throws { try transport.abort() }

    public var anePrefillActive: Bool {
        get { backend.anePrefillActive }
        set { backend.anePrefillActive = newValue }
    }
}

extension DistributedModelRunner where Backend == DistributedProductionRunnerBackend {
    public convenience init(
        backend: DistributedBackend,
        transport: any DistributedRunnerTransporting & DistributedFP32AllReducing,
        layerExecutor: DistributedLayerExecutor,
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration()
    ) throws {
        let runnerBackend = DistributedProductionRunnerBackend(
            backend: backend, transport: transport, configuration: configuration
        )
        try self.init(configuration: configuration, layerExecutor: layerExecutor, backend: runnerBackend)
        batchExecutor = DistributedBatchExecutor(backend: backend, allReduce: transport, cache: layerExecutor.cache)
    }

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
