import Foundation

public enum DistributedModelRunnerError: Error, Equatable, Sendable {
    case emptyPrefill
    case invalidToken(Int)
    case contextOverflow
    case invalidChunkSize(Int)
    case invalidMaxContextLength(Int)
    case invalidVocabularySize(Int)
    case invalidStoppingToken(Int)
    case invalidResidualShape(expected: Int, actual: Int)
    case runFinished
    case runAborted
    case incompatibleCheckpoint
    case rollbackFailed(String)
}

public struct DistributedModelRunConfiguration: Equatable, Codable, Sendable {
    public let maxContextLength: Int
    public let prefillChunkSize: Int
    public let vocabularySize: Int
    public let stoppingTokenIDs: [Int]

    public init(
        maxContextLength: Int = 32768,
        prefillChunkSize: Int = 128,
        vocabularySize: Int = 248320,
        stoppingTokenIDs: [Int] = [248046, 248044]
    ) {
        self.maxContextLength = maxContextLength
        self.prefillChunkSize = prefillChunkSize
        self.vocabularySize = vocabularySize
        self.stoppingTokenIDs = stoppingTokenIDs
    }
}

public enum DistributedModelRunnerPhase: String, Codable, Sendable {
    case ready
    case finished
    case aborted
}

public struct DistributedModelStepResult: Equatable, Sendable {
    public let outputToken: Int
    public let finalLogits: [Float]
    public let position: Int
    public let shouldStop: Bool

    public init(outputToken: Int, finalLogits: [Float], position: Int, shouldStop: Bool) {
        self.outputToken = outputToken
        self.finalLogits = finalLogits
        self.position = position
        self.shouldStop = shouldStop
    }
}

public struct DistributedModelCheckpoint: Equatable, Codable, Sendable {
    public let configuration: DistributedModelRunConfiguration
    public let residual: [Float16]
    public let nextPosition: Int
    public let lastOutputToken: Int?
    public let phase: DistributedModelRunnerPhase
    public let backendState: Data

    public init(
        configuration: DistributedModelRunConfiguration,
        residual: [Float16],
        nextPosition: Int,
        lastOutputToken: Int?,
        phase: DistributedModelRunnerPhase,
        backendState: Data
    ) {
        self.configuration = configuration
        self.residual = residual
        self.nextPosition = nextPosition
        self.lastOutputToken = lastOutputToken
        self.phase = phase
        self.backendState = backendState
    }
}

public protocol DistributedModelLayerExecuting {
    func execute(
        layer: Int,
        position: Int,
        kind: Qwen38Geometry.LayerKind,
        residual: [Float16]
    ) throws -> DistributedLayerResult
}

extension DistributedLayerExecutor: DistributedModelLayerExecuting {}

public protocol DistributedModelRunnerBackend: AnyObject {
    func embedding(token: Int) throws -> [Float16]
    func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16]
    func finalLogits(residual: [Float16]) throws -> [Float]
    func captureFullState() throws -> Data
    func restoreFullState(from data: Data) throws
    func abort() throws
}

public final class DistributedModelRunner<Backend: DistributedModelRunnerBackend> {
    public static var all48LayerOrder: [Int] { Array(0..<48) }
    public static var all48LayerKinds: [Qwen38Geometry.LayerKind] {
        Array(repeating: [Qwen38Geometry.LayerKind.gdn, .gdn, .gdn, .qsa], count: 12).flatMap { $0 }
    }

    public let configuration: DistributedModelRunConfiguration
    public private(set) var residual: [Float16]
    public private(set) var nextPosition = 0
    public private(set) var lastOutputToken: Int?
    public private(set) var phase: DistributedModelRunnerPhase = .ready

    private let layerExecutor: any DistributedModelLayerExecuting
    private let backend: Backend

    public init(
        configuration: DistributedModelRunConfiguration = DistributedModelRunConfiguration(),
        layerExecutor: any DistributedModelLayerExecuting,
        backend: Backend
    ) throws {
        guard configuration.maxContextLength > 0 else {
            throw DistributedModelRunnerError.invalidMaxContextLength(configuration.maxContextLength)
        }
        guard configuration.prefillChunkSize > 0 else {
            throw DistributedModelRunnerError.invalidChunkSize(configuration.prefillChunkSize)
        }
        guard configuration.vocabularySize > 0 else {
            throw DistributedModelRunnerError.invalidVocabularySize(configuration.vocabularySize)
        }
        for token in configuration.stoppingTokenIDs {
            guard token >= 0, token < configuration.vocabularySize else {
                throw DistributedModelRunnerError.invalidStoppingToken(token)
            }
        }
        self.configuration = configuration
        self.layerExecutor = layerExecutor
        self.backend = backend
        residual = [Float16](repeating: 0, count: 4 * 2560)
    }

    public func prefill(tokens: [Int]) throws -> [DistributedModelStepResult] {
        try validateAvailable()
        guard !tokens.isEmpty else { throw DistributedModelRunnerError.emptyPrefill }
        try validateCapacity(tokenCount: tokens.count)
        for token in tokens { try validateToken(token) }
        let saved = try checkpoint()
        do {
            var results: [DistributedModelStepResult] = []
            results.reserveCapacity(tokens.count)
            for start in stride(from: 0, to: tokens.count, by: configuration.prefillChunkSize) {
                let end = min(start + configuration.prefillChunkSize, tokens.count)
                for token in tokens[start..<end] {
                    let result = try performForward(token: token)
                    results.append(result)
                    if result.shouldStop { return results }
                }
            }
            return results
        } catch {
            try rollback(to: saved, originalError: error)
            throw error
        }
    }

    public func decode(token: Int) throws -> DistributedModelStepResult {
        try validateAvailable()
        try validateCapacity(tokenCount: 1)
        try validateToken(token)
        let saved = try checkpoint()
        do {
            return try performForward(token: token)
        } catch {
            try rollback(to: saved, originalError: error)
            throw error
        }
    }

    public func checkpoint() throws -> DistributedModelCheckpoint {
        DistributedModelCheckpoint(
            configuration: configuration,
            residual: residual,
            nextPosition: nextPosition,
            lastOutputToken: lastOutputToken,
            phase: phase,
            backendState: try backend.captureFullState()
        )
    }

    public func restore(_ checkpoint: DistributedModelCheckpoint) throws {
        guard checkpoint.configuration == configuration else {
            throw DistributedModelRunnerError.incompatibleCheckpoint
        }
        try backend.restoreFullState(from: checkpoint.backendState)
        residual = checkpoint.residual
        nextPosition = checkpoint.nextPosition
        lastOutputToken = checkpoint.lastOutputToken
        phase = checkpoint.phase
    }

    public func abort() throws {
        try backend.abort()
        phase = .aborted
    }

    private func performForward(token: Int) throws -> DistributedModelStepResult {
        let position = nextPosition
        if position == 0 {
            residual = try backend.embedding(token: token)
            try validateResidual(residual)
        }
        residual = try backend.applyPLE(token: token, position: position, residual: residual)
        try validateResidual(residual)
        for layer in Self.all48LayerOrder {
            let result = try layerExecutor.execute(
                layer: layer,
                position: position,
                kind: Self.all48LayerKinds[layer],
                residual: residual
            )
            residual = result.residual
            try validateResidual(residual)
        }
        let logits = try backend.finalLogits(residual: residual)
        let outputToken = try UnshardedMath.greedyArgmax(logits)
        nextPosition += 1
        lastOutputToken = outputToken
        let shouldStop = configuration.stoppingTokenIDs.contains(outputToken)
        if shouldStop { phase = .finished }
        return DistributedModelStepResult(
            outputToken: outputToken,
            finalLogits: logits,
            position: position,
            shouldStop: shouldStop
        )
    }

    private func validateAvailable() throws {
        switch phase {
        case .ready:
            return
        case .finished:
            throw DistributedModelRunnerError.runFinished
        case .aborted:
            throw DistributedModelRunnerError.runAborted
        }
    }

    private func validateCapacity(tokenCount: Int) throws {
        guard tokenCount <= configuration.maxContextLength - nextPosition else {
            throw DistributedModelRunnerError.contextOverflow
        }
    }

    private func validateToken(_ token: Int) throws {
        guard token >= 0, token < configuration.vocabularySize else {
            throw DistributedModelRunnerError.invalidToken(token)
        }
    }

    private func validateResidual(_ values: [Float16]) throws {
        guard values.count == 4 * 2560 else {
            throw DistributedModelRunnerError.invalidResidualShape(expected: 4 * 2560, actual: values.count)
        }
    }

    private func rollback(to saved: DistributedModelCheckpoint, originalError: any Error) throws {
        do {
            try restore(saved)
        } catch {
            throw DistributedModelRunnerError.rollbackFailed(
                "original=\(originalError); rollback=\(error)"
            )
        }
    }
}
