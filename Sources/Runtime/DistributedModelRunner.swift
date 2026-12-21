import Foundation
import Metal
import Core
import Transport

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
    case checkpointSetMismatch
    case incompatibleCheckpoint
    case rollbackFailed(String)
    case abortFailed(String)
}

public struct DistributedModelRunConfiguration: Equatable, Codable, Sendable {
    public let maxContextLength: Int
    public let prefillChunkSize: Int
    public let vocabularySize: Int
    public let stoppingTokenIDs: [Int]
    public let perTokenRollbackCheckpoint: Bool
    public let skipNonTerminalPrefillDecisions: Bool

    public init(
        maxContextLength: Int = 32768,
        prefillChunkSize: Int = 128,
        vocabularySize: Int = 248320,
        stoppingTokenIDs: [Int] = [248046, 248044],
        perTokenRollbackCheckpoint: Bool = true,
        skipNonTerminalPrefillDecisions: Bool = false
    ) {
        self.maxContextLength = maxContextLength
        self.prefillChunkSize = prefillChunkSize
        self.vocabularySize = vocabularySize
        self.stoppingTokenIDs = stoppingTokenIDs
        self.perTokenRollbackCheckpoint = perTokenRollbackCheckpoint
        self.skipNonTerminalPrefillDecisions = skipNonTerminalPrefillDecisions
    }

    public init(from decoder: Decoder) throws {
        let c = try decoder.container(keyedBy: CodingKeys.self)
        self.maxContextLength = try c.decode(Int.self, forKey: .maxContextLength)
        self.prefillChunkSize = try c.decode(Int.self, forKey: .prefillChunkSize)
        self.vocabularySize = try c.decode(Int.self, forKey: .vocabularySize)
        self.stoppingTokenIDs = try c.decode([Int].self, forKey: .stoppingTokenIDs)
        self.perTokenRollbackCheckpoint = try c.decodeIfPresent(Bool.self, forKey: .perTokenRollbackCheckpoint) ?? true
        self.skipNonTerminalPrefillDecisions = try c.decodeIfPresent(Bool.self, forKey: .skipNonTerminalPrefillDecisions) ?? false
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

public struct DistributedCheckpointDescriptor: Equatable, Codable, Sendable {
    public let rank: UInt8?
    public let clusterIdentity: String?
    public let modelIdentity: String?
    public let packageIdentity: String?
    public let position: Int?
    public let cacheCapacity: Int?

    public init(
        rank: UInt8? = nil, clusterIdentity: String? = nil, modelIdentity: String? = nil,
        packageIdentity: String? = nil, position: Int? = nil, cacheCapacity: Int? = nil
    ) {
        self.rank = rank
        self.clusterIdentity = clusterIdentity
        self.modelIdentity = modelIdentity
        self.packageIdentity = packageIdentity
        self.position = position
        self.cacheCapacity = cacheCapacity
    }

    public static let unspecified = DistributedCheckpointDescriptor()
}

public struct DistributedModelCheckpoint: Equatable, Codable, Sendable {
    public let configuration: DistributedModelRunConfiguration
    public let residual: [Float16]
    public let nextPosition: Int
    public let lastOutputToken: Int?
    public let phase: DistributedModelRunnerPhase
    public let backendState: Data
    public let layerExecutorState: Data
    public internal(set) var clusterCheckpointID: Core.Digest?
    public let schemaVersion: Int
    public let backendDescriptor: DistributedCheckpointDescriptor
    public let layerDescriptor: DistributedCheckpointDescriptor

    public init(
        configuration: DistributedModelRunConfiguration,
        residual: [Float16],
        nextPosition: Int,
        lastOutputToken: Int?,
        phase: DistributedModelRunnerPhase,
        backendState: Data,
        layerExecutorState: Data,
        schemaVersion: Int = 1,
        backendDescriptor: DistributedCheckpointDescriptor = .unspecified,
        layerDescriptor: DistributedCheckpointDescriptor = .unspecified
    ) {
        self.configuration = configuration
        self.residual = residual
        self.nextPosition = nextPosition
        self.lastOutputToken = lastOutputToken
        self.phase = phase
        self.backendState = backendState
        self.layerExecutorState = layerExecutorState
        self.schemaVersion = schemaVersion
        self.backendDescriptor = backendDescriptor
        self.layerDescriptor = layerDescriptor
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
    func checkpointDescriptor() throws -> DistributedCheckpointDescriptor
    func abort() throws
}

extension DistributedModelLayerExecuting {
    public func captureCheckpointState() throws -> Data { try captureFullState() }
    public func validateCheckpointState(_ data: Data) throws { try validateFullState(data) }
    public func restoreCheckpointState(from data: Data) throws { try restoreFullState(from: data) }
    public func checkpointDescriptor() throws -> DistributedCheckpointDescriptor { .unspecified }
    public func abort() throws {}
}

extension DistributedLayerExecutor: DistributedModelLayerExecuting {}

protocol DistributedModelBatchExecuting {
    func executeLayerBatch(
        layer: Int,
        startPosition: Int,
        kind: Qwen38Geometry.LayerKind,
        residuals: [[Float16]]
    ) throws -> [[Float16]]
}

extension DistributedBatchExecutor: DistributedModelBatchExecuting {}

public protocol DistributedModelRunnerBackend: AnyObject {
    func embedding(token: Int) throws -> [Float16]
    func applyPLE(token: Int, position: Int, residual: [Float16]) throws -> [Float16]
    func rewindPLEPreviousTokens(to count: Int)
    func finalDecision(residual: [Float16]) throws -> (logit: Float, token: Int)
    func captureFullState() throws -> Data
    func validateFullState(_ data: Data) throws
    func restoreFullState(from data: Data) throws
    func checkpointDescriptor() throws -> DistributedCheckpointDescriptor
    var requiresCompleteCheckpointIdentity: Bool { get }
    func normalizingLayerCheckpointDescriptor(
        _ descriptor: DistributedCheckpointDescriptor
    ) throws -> DistributedCheckpointDescriptor
    func agreeCheckpoint(_ checkpoint: DistributedModelCheckpoint, restoring: Bool) throws -> Core.Digest?
    func checkpointBarrier(position: Int) throws
    func abort() throws
    var anePrefillActive: Bool { get set }
    var aneShareColdStartEnabled: Bool { get }
    var aneSharePrefillWarm: Bool { get set }
}

extension DistributedModelRunnerBackend {
    public func rewindPLEPreviousTokens(to count: Int) {}
    public func checkpointDescriptor() throws -> DistributedCheckpointDescriptor { .unspecified }
    public var requiresCompleteCheckpointIdentity: Bool { true }
    public func normalizingLayerCheckpointDescriptor(
        _ descriptor: DistributedCheckpointDescriptor
    ) throws -> DistributedCheckpointDescriptor { descriptor }
    public func agreeCheckpoint(_ checkpoint: DistributedModelCheckpoint, restoring: Bool) throws -> Core.Digest? {
        guard checkpoint.clusterCheckpointID == nil else { throw DistributedModelRunnerError.checkpointSetMismatch }
        return nil
    }
    public func checkpointBarrier(position: Int) throws {}
    public var aneShareColdStartEnabled: Bool { false }
}

public final class DistributedModelRunner<Backend: DistributedModelRunnerBackend> {
    public static var all48LayerOrder: [Int] { Array(0..<48) }
    public static var all48LayerKinds: [Qwen38Geometry.LayerKind] {
        Array(repeating: [Qwen38Geometry.LayerKind.gdn, .gdn, .gdn, .qsa], count: 12).flatMap { $0 }
    }

    public let configuration: DistributedModelRunConfiguration
    private var _residual: [Float16]
    private var gpuResidualDirty = false
    public var residual: [Float16] {
        get {
            if gpuResidualDirty {
                if let prodBackend = backend as? DistributedProductionRunnerBackend {
                    _residual = prodBackend.underlyingBackend.readResidualFromGPU()
                }
                gpuResidualDirty = false
            }
            return _residual
        }
        set {
            _residual = newValue
            gpuResidualDirty = false
        }
    }
    public private(set) var speculativeCommitResidual: [Float16]?
    public private(set) var nextPosition = 0
    public private(set) var lastOutputToken: Int?
    public private(set) var phase: DistributedModelRunnerPhase = .ready

    private let layerExecutor: any DistributedModelLayerExecuting
    private let backend: Backend
    public var batchExecutor: DistributedBatchExecutor?
    var batchExecutorOverride: (any DistributedModelBatchExecuting)?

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
        _residual = [Float16](repeating: 0, count: 4 * 2560)
    }

    public func setPrefixCachePosition(_ position: Int) {
        self.nextPosition = position
    }

    public func prefill(
        tokens: [Int],
        mediaEmbeddings: [Int: [Float16]] = [:],
        onPromptHidden: ((_ tokenIndex: Int, _ residual: [Float16]) throws -> Void)? = nil,
        onProgress: (() -> Void)? = nil,
        onPrefillProgress: ((Int) -> Void)? = nil,
        finalizesLastToken: Bool = true
    ) throws -> [DistributedModelStepResult] {
        speculativeCommitResidual = nil
        try validateAvailable()
        guard !tokens.isEmpty else { throw DistributedModelRunnerError.emptyPrefill }
        try validateCapacity(tokenCount: tokens.count)
        for token in tokens { try validateToken(token) }
        let coldGPUFirst = !backend.aneSharePrefillWarm && backend.aneShareColdStartEnabled
        backend.anePrefillActive = !coldGPUFirst
        defer { backend.anePrefillActive = false }
        let saved = configuration.perTokenRollbackCheckpoint ? try checkpoint() : nil
        do {
            var results: [DistributedModelStepResult] = []
            results.reserveCapacity(tokens.count)
            for start in stride(from: 0, to: tokens.count, by: configuration.prefillChunkSize) {
                onProgress?()
                onPrefillProgress?(start)
                let end = min(start + configuration.prefillChunkSize, tokens.count)
                let batch = batchExecutorOverride ?? batchExecutor
                if BidirectionalRingTransport.traceEnabled {
                    BidirectionalRingTransport.trace(
                        "prefill chunk \(start)..<\(end) mode=\(batch != nil && end - start > 1 ? "batch" : "single")")
                }
                if let batch, end - start > 1 {
                    let subBatch = max(
                        1,
                        min(DistributedBackend.maxBatchTokens, Int(ProcessInfo.processInfo.environment["TTDD_PREFILL_BATCH"] ?? "64") ?? 64)
                    )
                    let omcpEnabled = ProcessInfo.processInfo.environment["TTDD_OMCP_PREFILL"] != "0"
                    let omcpWindow =
                        omcpEnabled
                        ? max(subBatch, min(1024, Int(ProcessInfo.processInfo.environment["TTDD_OMCP_WINDOW"] ?? "512") ?? 512))
                        : subBatch
                    var cursor = start
                    while cursor < end {
                        let chunkEnd = min(cursor + omcpWindow, end)
                        let chunkTokens = Array(tokens[cursor..<chunkEnd])
                        let startPos = nextPosition
                        var residuals: [[Float16]] = []
                        residuals.reserveCapacity(chunkTokens.count)
                        for (i, tok) in chunkTokens.enumerated() {
                            let r: [Float16]
                            if let mediaEmb = mediaEmbeddings[cursor + i] {
                                r = (0..<4).flatMap { _ in mediaEmb }
                            } else {
                                r = try backend.embedding(token: tok)
                            }
                            try validateResidual(r)
                            residuals.append(r)
                        }
                        for layer in Self.all48LayerOrder {
                            if layer == 1 {
                                for i in 0..<chunkTokens.count {
                                    residuals[i] = try backend.applyPLE(
                                        token: chunkTokens[i], position: startPos + i, residual: residuals[i]
                                    )
                                    try validateResidual(residuals[i])
                                }
                            }
                            if chunkTokens.count <= subBatch {
                                residuals = try batch.executeLayerBatch(
                                    layer: layer,
                                    startPosition: startPos,
                                    kind: Self.all48LayerKinds[layer],
                                    residuals: residuals
                                )
                            } else {
                                // Norn Operator-Major Chunked Prefill (OMCP): execute all sub-batches for `layer`
                                // back-to-back while `layer`'s Q4 experts stay hot in `expertSlab`!
                                var sub = 0
                                while sub < chunkTokens.count {
                                    let subEnd = min(sub + subBatch, chunkTokens.count)
                                    let outSlice = try batch.executeLayerBatch(
                                        layer: layer,
                                        startPosition: startPos + sub,
                                        kind: Self.all48LayerKinds[layer],
                                        residuals: Array(residuals[sub..<subEnd])
                                    )
                                    for j in 0..<outSlice.count {
                                        residuals[sub + j] = outSlice[j]
                                    }
                                    sub = subEnd
                                }
                            }
                        }
                        residual = residuals[residuals.count - 1]
                        for i in 0..<chunkTokens.count {
                            try validateResidual(residuals[i])
                            let isLast = (cursor + i) == tokens.count - 1
                            let outputToken: Int
                            if !isLast && configuration.skipNonTerminalPrefillDecisions {
                                outputToken = 0
                            } else {
                                let decision = try backend.finalDecision(residual: residuals[i])
                                guard decision.logit.isFinite else { throw DistributedModelRunnerError.nonFiniteLogits }
                                outputToken = decision.token
                                try validateToken(outputToken)
                            }
                            nextPosition += 1
                            lastOutputToken = outputToken
                            if !isLast {
                                try onPromptHidden?(cursor + i, residuals[i])
                            }
                            let shouldStop =
                                finalizesLastToken && isLast
                                && configuration.stoppingTokenIDs.contains(outputToken)
                            if shouldStop { phase = .finished }
                            results.append(
                                DistributedModelStepResult(
                                    outputToken: outputToken, position: startPos + i, shouldStop: shouldStop
                                ))
                        }
                        cursor = chunkEnd
                    }
                } else {
                    for index in start..<end {
                        let result = try performForward(
                            token: tokens[index], isDecode: false,
                            isFinalPrefillToken:
                                finalizesLastToken && index == tokens.count - 1,
                            overrideEmbedding: mediaEmbeddings[index]
                        )
                        if index < tokens.count - 1 {
                            try onPromptHidden?(index, residual)
                        }
                        results.append(result)
                    }
                }
            }
            try batchExecutor?.flushPrefillRouteRecord()
            try batchExecutor?.flushPrefillPredictionDump()
            if coldGPUFirst {
                backend.aneSharePrefillWarm = true
            }
            return results
        } catch {
            try failOperation(error, rollbackTo: saved)
        }
    }

    public func decode() throws -> DistributedModelStepResult {
        speculativeCommitResidual = nil
        try validateAvailable()
        guard let token = lastOutputToken else {
            throw DistributedModelRunnerError.missingGeneratedToken
        }
        try validateCapacity(tokenCount: 1)
        try validateToken(token)
        let saved = configuration.perTokenRollbackCheckpoint ? try checkpoint() : nil
        do {
            return try performForward(token: token, isDecode: true)
        } catch {
            try failOperation(error, rollbackTo: saved)
        }
    }

    /// Verifies `draftTokens` (`K >= 1`) in a single batched 48-layer pass via `batchExecutor`.
    /// Lossless greedy verification: emits all matching draft tokens plus the next target token
    /// (up to `K + 1` tokens), rolling back to the exact accepted prefix on any mismatch.
    public func verifySpeculative(draftTokens: [Int]) throws -> [DistributedModelStepResult] {
        speculativeCommitResidual = nil
        try validateAvailable()
        guard !draftTokens.isEmpty else { return [try decode()] }
        guard let currentToken = lastOutputToken else {
            throw DistributedModelRunnerError.missingGeneratedToken
        }
        guard let batch = batchExecutor else {
            return [try decode()]
        }
        let maxRemaining = configuration.maxContextLength - nextPosition
        let clampedDraft = Array(draftTokens.prefix(max(0, min(draftTokens.count, maxRemaining - 1))))
        guard !clampedDraft.isEmpty else { return [try decode()] }
        for tok in clampedDraft { try validateToken(tok) }

        let inputTokens = [currentToken] + clampedDraft
        // Capture the complete runner state, not just the transient speculative
        // positions: a verification failure may have touched caches, QSA KV
        // state, PLE history and layer-executor state before it was detected.
        let fullSnapshot = try captureLocalCheckpoint()
        let lightSnapshot = batch.backend.captureSpeculativeSnapshot()
        do {
            let startPos = nextPosition
            var residuals: [[Float16]] = []
            residuals.reserveCapacity(inputTokens.count)
            for tok in inputTokens {
                let r = try backend.embedding(token: tok)
                try validateResidual(r)
                residuals.append(r)
            }
            // Capture per-token GDN (zero-alloc preallocated pool), QSA raw index key, and PLE states
            // for indices 0..<(inputTokens.count - 1) so a mismatch rolls back in O(1) memcpy with zero heap churn.
            let snapshotSlots = inputTokens.count - 1
            try batch.backend.ensureGDNSnapshotSlots(snapshotSlots)
            var qsaRawSnapshots: [[(Int, Data)]] = Array(
                repeating: [], count: snapshotSlots
            )
            var pleStepSnapshots: [Data] = []
            pleStepSnapshots.reserveCapacity(snapshotSlots)

            for layer in Self.all48LayerOrder {
                if layer == 1 {
                    for i in 0..<inputTokens.count {
                        residuals[i] = try backend.applyPLE(
                            token: inputTokens[i], position: startPos + i, residual: residuals[i]
                        )
                        try validateResidual(residuals[i])
                        if i < snapshotSlots {
                            pleStepSnapshots.append(batch.backend.capturePLEHistory())
                        }
                    }
                }
                residuals = try batch.executeLayerBatch(
                    layer: layer,
                    startPosition: startPos,
                    kind: Self.all48LayerKinds[layer],
                    residuals: residuals,
                    onGDNStepComplete: { tokenIdx in
                        if tokenIdx < snapshotSlots {
                            batch.backend.captureGDNLayerStateInPlace(layer: layer, slot: tokenIdx)
                        }
                    },
                    onQSAStepComplete: { tokenIdx in
                        if tokenIdx < snapshotSlots {
                            qsaRawSnapshots[tokenIdx].append(
                                (layer, batch.backend.captureQSARawIndexKeys(layer: layer))
                            )
                        }
                    }
                )
            }

            var acceptedResults: [DistributedModelStepResult] = []
            acceptedResults.reserveCapacity(inputTokens.count)
            var mismatchIndex: Int?
            var hitStop = false
            for i in 0..<inputTokens.count {
                try validateResidual(residuals[i])
                let decision = try backend.finalDecision(residual: residuals[i])
                guard decision.logit.isFinite else { throw DistributedModelRunnerError.nonFiniteLogits }
                let targetToken = decision.token
                try validateToken(targetToken)
                let shouldStop = configuration.stoppingTokenIDs.contains(targetToken)
                acceptedResults.append(
                    DistributedModelStepResult(
                        outputToken: targetToken, position: startPos + i, shouldStop: shouldStop
                    ))
                if shouldStop {
                    hitStop = true
                    if i < inputTokens.count - 1 { mismatchIndex = i }
                    break
                }
                if i < clampedDraft.count && targetToken != clampedDraft[i] {
                    mismatchIndex = i
                    break
                }
            }

            if let mismatch = mismatchIndex {
                // O(1) zero-replay rollback: restore GDN + QSA raw index keys + PLE state from token `mismatch`
                // and rewind QSA/current position (rejected tail KV entries are overwritten).
                batch.backend.restoreAllGDNLayerStatesInPlace(slot: mismatch)
                for (layer, rawData) in qsaRawSnapshots[mismatch] {
                    batch.backend.restoreQSARawIndexKeys(layer: layer, data: rawData)
                }
                if mismatch < pleStepSnapshots.count {
                    batch.backend.restorePLEHistory(pleStepSnapshots[mismatch])
                }
                let acceptedEnd = startPos + mismatch + 1
                backend.rewindPLEPreviousTokens(to: acceptedEnd)
                batch.backend.setSpeculativePositions(
                    currentPosition: acceptedEnd, qsaPosition: acceptedEnd
                )
                residual = residuals[mismatch]
            } else {
                speculativeCommitResidual = Self.acceptedSpeculativeResidual(
                    residuals: residuals, acceptedResultCount: acceptedResults.count
                )
                residual = residuals[residuals.count - 1]
            }

            nextPosition = startPos + acceptedResults.count
            lastOutputToken = acceptedResults.last?.outputToken
            if hitStop { phase = .finished }
            return acceptedResults
        } catch {
            let originalError = error
            do {
                try abort()
            } catch {
                throw DistributedModelRunnerError.abortFailed(
                    "original=\(originalError); abort=\(error)")
            }
            do {
                try applyRestore(fullSnapshot)
            } catch {
                batch.backend.restoreSpeculativeSnapshot(lightSnapshot)
                throw DistributedModelRunnerError.rollbackFailed(
                    "original=\(originalError); rollback=\(error)")
            }
            throw originalError
        }
    }

    static func acceptedSpeculativeResidual(
        residuals: [[Float16]], acceptedResultCount: Int
    ) -> [Float16]? {
        guard residuals.count >= 2, acceptedResultCount == residuals.count else { return nil }
        return residuals[residuals.count - 2]
    }

    public func checkpoint() throws -> DistributedModelCheckpoint {
        var checkpoint = try captureLocalCheckpoint()
        checkpoint.clusterCheckpointID = try backend.agreeCheckpoint(checkpoint, restoring: false)
        return checkpoint
    }

    private func captureLocalCheckpoint() throws -> DistributedModelCheckpoint {
        DistributedModelCheckpoint(
            configuration: configuration,
            residual: residual,
            nextPosition: nextPosition,
            lastOutputToken: lastOutputToken,
            phase: phase,
            backendState: try backend.captureFullState(),
            layerExecutorState: try layerExecutor.captureCheckpointState(),
            backendDescriptor: try backend.checkpointDescriptor(),
            layerDescriptor: try backend.normalizingLayerCheckpointDescriptor(
                layerExecutor.checkpointDescriptor()
            )
        )
    }

    public func restore(_ checkpoint: DistributedModelCheckpoint) throws {
        let current = try captureLocalCheckpoint()
        var installed = false
        do {
            _ = try backend.agreeCheckpoint(checkpoint, restoring: true)
            try backend.checkpointBarrier(position: checkpoint.nextPosition)
            try applyRestore(checkpoint)
            installed = true
            try backend.checkpointBarrier(position: checkpoint.nextPosition)
        } catch {
            let originalError = error
            // applyRestore is transactional. Only a failed final barrier needs a second restore.
            if installed {
                do { try applyRestore(current) } catch {
                    try failOperation(
                        DistributedModelRunnerError.rollbackFailed(
                            "original=\(originalError); rollback=\(error)"
                        ), rollbackTo: nil)
                }
            }
            if checkpoint.clusterCheckpointID == nil,
                case DistributedModelRunnerError.incompatibleCheckpoint = originalError
            {
                throw originalError
            }
            try failOperation(originalError, rollbackTo: nil)
        }
    }

    private func applyRestore(_ checkpoint: DistributedModelCheckpoint) throws {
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
        speculativeCommitResidual = nil
        nextPosition = checkpoint.nextPosition
        lastOutputToken = checkpoint.lastOutputToken
        phase = checkpoint.phase
    }

    public func abort() throws {
        phase = .aborted
        var errors: [String] = []
        do { try layerExecutor.abort() } catch { errors.append("layerExecutor=\(error)") }
        do { try backend.abort() } catch { errors.append("backend=\(error)") }
        guard errors.isEmpty else {
            throw DistributedModelRunnerError.abortFailed(errors.joined(separator: "; "))
        }
    }

    private func performForward(
        token: Int, isDecode: Bool, isFinalPrefillToken: Bool = false,
        overrideEmbedding: [Float16]? = nil
    ) throws -> DistributedModelStepResult {
        let position = nextPosition
        let decision: (logit: Float, token: Int)
        if isDecode,
            overrideEmbedding == nil,
            let prodBackend = backend as? DistributedProductionRunnerBackend,
            let concreteExec = layerExecutor as? DistributedLayerExecutor,
            !concreteExec.isObservingRoutedActivations
        {
            try prodBackend.loadEmbeddingToGPU(token: token)
            let moe0Buf = try concreteExec.executeDecodeGPUBuffer(
                layer: 0, position: position, kind: Self.all48LayerKinds[0],
                pendingMLPWriteLayer: nil, pendingMOEBuf: nil
            )
            try prodBackend.applyPLEOnGPU(token: token, layer0MOEBuf: moe0Buf)
            var prevLayer: Int? = nil
            var prevMOEBuf: MTLBuffer? = nil
            for layer in 1..<Self.all48LayerOrder.count {
                let moeBuf = try concreteExec.executeDecodeGPUBuffer(
                    layer: layer, position: position, kind: Self.all48LayerKinds[layer],
                    pendingMLPWriteLayer: prevLayer, pendingMOEBuf: prevMOEBuf
                )
                prevLayer = layer
                prevMOEBuf = moeBuf
            }
            guard let prevLayer, let prevMOEBuf else { throw DistributedModelRunnerError.missingGeneratedToken }
            decision = try prodBackend.finalDecisionFromGPUBuffer(
                pendingMLPWriteLayer: prevLayer, pendingMOEBuf: prevMOEBuf
            )
            gpuResidualDirty = true
        } else {
            if let mediaEmb = overrideEmbedding {
                residual = (0..<4).flatMap { _ in mediaEmb }
            } else {
                residual = try backend.embedding(token: token)
            }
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
            decision = try backend.finalDecision(residual: residual)
        }
        guard decision.logit.isFinite else { throw DistributedModelRunnerError.nonFiniteLogits }
        let outputToken = decision.token
        try validateToken(outputToken)
        nextPosition += 1
        lastOutputToken = outputToken
        let shouldStop =
            (isDecode || isFinalPrefillToken)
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
        guard checkpoint.schemaVersion == 1 else { throw DistributedModelRunnerError.incompatibleCheckpoint }
        let currentBackend = try backend.checkpointDescriptor()
        let currentLayer = try backend.normalizingLayerCheckpointDescriptor(
            layerExecutor.checkpointDescriptor()
        )
        let requiresCompleteIdentity = backend.requiresCompleteCheckpointIdentity
        guard
            Self.matches(
                checkpoint.backendDescriptor, currentBackend, requiringCompleteIdentity: requiresCompleteIdentity
            ),
            Self.matches(
                checkpoint.layerDescriptor, currentLayer, requiringCompleteIdentity: requiresCompleteIdentity
            )
        else { throw DistributedModelRunnerError.incompatibleCheckpoint }
        for position in [checkpoint.backendDescriptor.position, checkpoint.layerDescriptor.position] {
            if let position {
                guard position == checkpoint.nextPosition else {
                    throw DistributedModelRunnerError.incompatibleCheckpoint
                }
            }
        }
        let backend = checkpoint.backendDescriptor
        let layer = checkpoint.layerDescriptor
        if requiresCompleteIdentity {
            guard backend == layer else { throw DistributedModelRunnerError.incompatibleCheckpoint }
        } else {
            guard Self.sharedMatch(backend.rank, layer.rank),
                Self.sharedMatch(backend.clusterIdentity, layer.clusterIdentity),
                Self.sharedMatch(backend.modelIdentity, layer.modelIdentity),
                Self.sharedMatch(backend.packageIdentity, layer.packageIdentity),
                Self.sharedMatch(backend.position, layer.position),
                Self.sharedMatch(backend.cacheCapacity, layer.cacheCapacity)
            else { throw DistributedModelRunnerError.incompatibleCheckpoint }
        }
    }

    private static func matches(
        _ saved: DistributedCheckpointDescriptor,
        _ current: DistributedCheckpointDescriptor,
        requiringCompleteIdentity: Bool
    ) -> Bool {
        if requiringCompleteIdentity {
            guard isComplete(saved), isComplete(current) else { return false }
            return saved.rank == current.rank && saved.clusterIdentity == current.clusterIdentity
                && saved.modelIdentity == current.modelIdentity && saved.packageIdentity == current.packageIdentity
                && saved.cacheCapacity == current.cacheCapacity
        }
        return sharedMatch(saved.rank, current.rank) && sharedMatch(saved.clusterIdentity, current.clusterIdentity)
            && sharedMatch(saved.modelIdentity, current.modelIdentity) && sharedMatch(saved.packageIdentity, current.packageIdentity)
            && sharedMatch(saved.cacheCapacity, current.cacheCapacity)
    }

    private static func isComplete(_ descriptor: DistributedCheckpointDescriptor) -> Bool {
        descriptor.rank != nil && descriptor.clusterIdentity != nil && descriptor.modelIdentity != nil && descriptor.packageIdentity != nil
            && descriptor.position != nil && descriptor.cacheCapacity != nil
    }

    private static func sharedMatch<T: Equatable>(_ lhs: T?, _ rhs: T?) -> Bool {
        lhs == nil || rhs == nil || lhs == rhs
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

    private func failOperation(_ original: any Error, rollbackTo saved: DistributedModelCheckpoint?) throws -> Never {
        do { try abort() } catch {
            throw DistributedModelRunnerError.abortFailed("original=\(original); abort=\(error)")
        }
        if let saved { try rollback(to: saved, originalError: original) }
        throw original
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
