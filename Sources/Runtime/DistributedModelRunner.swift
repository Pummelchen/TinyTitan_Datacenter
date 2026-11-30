import Foundation

public enum DistributedModelRunnerError: Error, Equatable, Sendable {
    case emptyPrefill
    case missingGeneratedToken
    case invalidToken(Int)
    case contextOverflow
    case invalidChunkSize(Int)
    case invalidMaxContextLength(Int)
    case invalidVocabularySize(Int)
    case invalidStoppingToken(Int)
    case invalidResidualShape(expected: Int, actual: Int)
    case nonFiniteResidual
    case invalidLogitsShape(expected: Int, actual: Int)
    case nonFiniteLogits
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
    public let position: Int
    public let shouldStop: Bool

    public init(outputToken: Int, position: Int, shouldStop: Bool) {
        self.outputToken = outputToken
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
    public let layerExecutorState: Data

    public init(
        configuration: DistributedModelRunConfiguration,
        residual: [Float16],
        nextPosition: Int,
        lastOutputToken: Int?,
        phase: DistributedModelRunnerPhase,
        backendState: Data,
        layerExecutorState: Data
    ) {
        self.configuration = configuration
        self.residual = residual
        self.nextPosition = nextPosition
        self.lastOutputToken = lastOutputToken
        self.phase = phase
        self.backendState = backendState
        self.layerExecutorState = layerExecutorState
    }
}

public protocol DistributedModelLayerExecuting {
    func execute(
        layer: Int,
        position: Int,
        kind: Qwen38Geometry.LayerKind,
        residual: [Float16]
    ) throws -> DistributedLayerResult
    func captureFullState() throws -> Data
    func validateFullState(_ data: Data) throws
    func restoreFullState(from data: Data) throws
    func captureCheckpointState() throws -> Data
    func validateCheckpointState(_ data: Data) throws
    func restoreCheckpointState(from data: Data) throws
}

extension DistributedModelLayerExecuting {
    func captureCheckpointState() throws -> Data { try captureFullState() }
    func validateCheckpointState(_ data: Data) throws { try validateFullState(data) }
    func restoreCheckpointState(from data: Data) throws { try restoreFullState(from: data) }
}

extension DistributedLayerExecutor: DistributedModelLayerExecuting {}

public protocol DistributedModelRunnerBackend: AnyObject {
    func embedding(token: Int) throws -> [Float16]
    func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16]
    func finalLogits(residual: [Float16]) throws -> [Float]
    func captureFullState() throws -> Data
    func validateFullState(_ data: Data) throws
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
                for index in start..<end {
                    let result = try performForward(
                        token: tokens[index], isDecode: false,
                        isFinalPrefillToken: index == tokens.count - 1
                    )
                    results.append(result)
                }
            }
            return results
        } catch {
            try rollback(to: saved, originalError: error)
            throw error
        }
    }

    public func decode() throws -> DistributedModelStepResult {
        try validateAvailable()
        guard let token = lastOutputToken else {
            throw DistributedModelRunnerError.missingGeneratedToken
        }
        try validateCapacity(tokenCount: 1)
        try validateToken(token)
        let saved = try checkpoint()
        do {
            return try performForward(token: token, isDecode: true)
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
            backendState: try backend.captureFullState(),
            layerExecutorState: try layerExecutor.captureCheckpointState()
        )
    }

    public func restore(_ checkpoint: DistributedModelCheckpoint) throws {
        try validateCheckpoint(checkpoint)
        try layerExecutor.validateCheckpointState(checkpoint.layerExecutorState)
        try backend.validateFullState(checkpoint.backendState)
        let savedLayerExecutorState = try layerExecutor.captureCheckpointState()
        let savedBackendState = try backend.captureFullState()
        do {
            try layerExecutor.restoreCheckpointState(from: checkpoint.layerExecutorState)
            try backend.restoreFullState(from: checkpoint.backendState)
        } catch {
            var rollbackErrors: [String] = []
            do { try layerExecutor.restoreCheckpointState(from: savedLayerExecutorState) } catch {
                rollbackErrors.append("layerExecutor=\(error)")
            }
            do { try backend.restoreFullState(from: savedBackendState) } catch {
                rollbackErrors.append("backend=\(error)")
            }
            guard rollbackErrors.isEmpty else {
                throw DistributedModelRunnerError.rollbackFailed(
                    "original=\(error); rollback=\(rollbackErrors.joined(separator: "; "))"
                )
            }
            throw error
        }
        residual = checkpoint.residual
        nextPosition = checkpoint.nextPosition
        lastOutputToken = checkpoint.lastOutputToken
        phase = checkpoint.phase
    }

    public func abort() throws {
        try backend.abort()
        phase = .aborted
    }

    private func performForward(
        token: Int, isDecode: Bool, isFinalPrefillToken: Bool = false
    ) throws -> DistributedModelStepResult {
        let position = nextPosition
        residual = try backend.embedding(token: token)
        try validateResidual(residual)
        for layer in Self.all48LayerOrder {
            if layer == 1 {
                residual = try backend.applyPLE(token: token, position: position, residual: residual)
                try validateResidual(residual)
            }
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
        try validateLogits(logits)
        let outputToken = try UnshardedMath.greedyArgmax(logits)
        nextPosition += 1
        lastOutputToken = outputToken
        let shouldStop = (isDecode || isFinalPrefillToken)
            && configuration.stoppingTokenIDs.contains(outputToken)
        if shouldStop { phase = .finished }
        return DistributedModelStepResult(
            outputToken: outputToken,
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

    private func validateCheckpoint(_ checkpoint: DistributedModelCheckpoint) throws {
        guard checkpoint.configuration == configuration,
              checkpoint.nextPosition >= 0,
              checkpoint.nextPosition <= configuration.maxContextLength,
              checkpoint.residual.count == 4 * 2560,
              checkpoint.residual.allSatisfy(\.isFinite),
              (checkpoint.nextPosition == 0) == (checkpoint.lastOutputToken == nil)
        else {
            throw DistributedModelRunnerError.incompatibleCheckpoint
        }
        if let token = checkpoint.lastOutputToken {
            guard token >= 0, token < configuration.vocabularySize else {
                throw DistributedModelRunnerError.incompatibleCheckpoint
            }
        }
        if checkpoint.phase == .finished {
            guard let token = checkpoint.lastOutputToken,
                  configuration.stoppingTokenIDs.contains(token)
            else {
                throw DistributedModelRunnerError.incompatibleCheckpoint
            }
        }
    }

    private func validateCapacity(tokenCount: Int) throws {
        guard tokenCount >= 0,
              nextPosition >= 0,
              nextPosition <= configuration.maxContextLength
        else {
            throw DistributedModelRunnerError.contextOverflow
        }
        let (endPosition, overflow) = nextPosition.addingReportingOverflow(tokenCount)
        guard !overflow, endPosition <= configuration.maxContextLength else {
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
        guard values.allSatisfy(\.isFinite) else {
            throw DistributedModelRunnerError.nonFiniteResidual
        }
    }

    private func validateLogits(_ logits: [Float]) throws {
        guard logits.count == configuration.vocabularySize else {
            throw DistributedModelRunnerError.invalidLogitsShape(
                expected: configuration.vocabularySize, actual: logits.count
            )
        }
        guard logits.allSatisfy(\.isFinite) else {
            throw DistributedModelRunnerError.nonFiniteLogits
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
