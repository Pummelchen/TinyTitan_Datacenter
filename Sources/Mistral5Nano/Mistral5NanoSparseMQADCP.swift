import Foundation
import Metal
import MetalBackend
import Package

public struct Mistral5NanoSparseMQADCPStage: Sendable {
    public let position: Int
    public let attentionQuery: [Float]
    public let candidates: [Mistral5NanoIndexerCandidate]
}

public struct Mistral5NanoSparseMQADCPAllVisibleSnapshot: Sendable {
    public let keys: Data
    public let values: Data
    public let rowCount: Int
    public let nextPosition: Int
    public let localKeyCount: Int
}

/// Complete rank-local sparse state for transferring a prompt between the
/// batch-prefill and single-token-decoder executors.
public struct Mistral5NanoSparseMQADCPFullSnapshot: Sendable {
    public let localKeys: Data
    public let localValues: Data
    public let localRowCount: Int
    public let replicatedKeys: Data
    public let replicatedValues: Data
    public let replicatedRowCount: Int
    public let indexerKeys: Data
    public let indexerCount: Int
    public let nextPosition: Int
    public let localKeyCount: Int
}

/// Rank-local sparse-MQA state for the token-interleaved DCP layout.
///
/// `stage` must be called for every global position on every rank. Only the
/// owning rank (`position % world == rank`) appends the indexer key and K/V
/// row. Each rank returns its local indexer candidates; the caller merges them
/// across ranks, then calls `finalize` with the merged global top-k.
public final class Mistral5NanoSparseMQADCP {
    private let context: MetalContext
    public let rank: Int
    public let worldSize: Int
    private let indexer: Mistral5NanoIndexer
    private let attention: Mistral5NanoSparseAttention
    private let indexerKeys: Mistral5NanoIndexerKeyStorage
    private let replicatedAttention: Mistral5NanoSparseAttention
    private let commandQueue: MTLCommandQueue
    private let bf16Round: Mistral5NanoBF16RoundKernel
    private var localKeyCount = 0
    private var nextPosition = 0

    public init(
        rank: Int, worldSize: Int = Mistral5NanoDCP.worldSize,
        context: MetalContext? = nil,
        kvStorage: (any Mistral5NanoKVCacheStorage)? = nil,
        maxIndexerRows: Int? = nil,
        weightCache: Mistral5NanoSparseWeightCache? = nil
    ) throws {
        guard rank >= 0, rank < worldSize else {
            throw Mistral5NanoMetalError.invalidBuffer("invalid DCP rank")
        }
        let resolved: MetalContext
        if let context {
            resolved = context
        } else {
            resolved = try MetalContext()
        }
        self.context = resolved
        self.rank = rank
        self.worldSize = worldSize
        self.indexer = try Mistral5NanoIndexer(context: resolved)
        self.attention = try Mistral5NanoSparseAttention(
            context: resolved, kvStorage: kvStorage,
            weightCache: weightCache)
        self.indexerKeys = try Mistral5NanoIndexerKeyStorage(
            device: resolved.device,
            maximumRows: maxIndexerRows
                ?? (Mistral5NanoModelGeometry.contextLength / worldSize),
            initialCapacity: 1024)
        self.replicatedAttention = try Mistral5NanoSparseAttention(
            context: resolved, kvStorage: Mistral5NanoMemoryKVCacheStorage(),
            weightCache: weightCache)
        self.commandQueue = resolved.commandQueue
        self.bf16Round = try Mistral5NanoBF16RoundKernel(context: resolved)
    }

    public func snapshotAllVisibleState() throws -> Mistral5NanoSparseMQADCPAllVisibleSnapshot {
        let snapshot = try replicatedAttention.snapshotAllRows()
        return Mistral5NanoSparseMQADCPAllVisibleSnapshot(
            keys: snapshot.keys, values: snapshot.values,
            rowCount: snapshot.rowCount, nextPosition: nextPosition,
            localKeyCount: localKeyCount)
    }

    public func restoreAllVisibleState(
        _ snapshot: Mistral5NanoSparseMQADCPAllVisibleSnapshot
    ) throws {
        try replicatedAttention.restoreAllRows(
            keys: snapshot.keys, values: snapshot.values,
            rowCount: snapshot.rowCount)
        nextPosition = snapshot.nextPosition
        localKeyCount = snapshot.localKeyCount
    }

    public func snapshotFullState() throws -> Mistral5NanoSparseMQADCPFullSnapshot {
        let local = try attention.snapshotAllRows()
        let replicated = try replicatedAttention.snapshotAllRows()
        let keys = indexerKeys.snapshotRows()
        return Mistral5NanoSparseMQADCPFullSnapshot(
            localKeys: local.keys, localValues: local.values,
            localRowCount: local.rowCount,
            replicatedKeys: replicated.keys, replicatedValues: replicated.values,
            replicatedRowCount: replicated.rowCount,
            indexerKeys: keys.data, indexerCount: keys.count,
            nextPosition: nextPosition, localKeyCount: localKeyCount)
    }

    public func restoreFullState(
        _ snapshot: Mistral5NanoSparseMQADCPFullSnapshot
    ) throws {
        guard snapshot.localRowCount == snapshot.localKeyCount,
            snapshot.nextPosition >= snapshot.localRowCount
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "inconsistent sparse full-state snapshot")
        }
        try attention.restoreAllRows(
            keys: snapshot.localKeys, values: snapshot.localValues,
            rowCount: snapshot.localRowCount)
        try replicatedAttention.restoreAllRows(
            keys: snapshot.replicatedKeys, values: snapshot.replicatedValues,
            rowCount: snapshot.replicatedRowCount)
        try indexerKeys.restoreRows(
            snapshot.indexerKeys, count: snapshot.indexerCount)
        nextPosition = snapshot.nextPosition
        localKeyCount = snapshot.localKeyCount
    }

    public func reset() {
        indexerKeys.reset()
        localKeyCount = 0
        nextPosition = 0
        attention.reset()
        replicatedAttention.reset()
    }

    public func seedContextForAudit(position: Int) throws {
        guard position >= 0,
            position < Mistral5NanoModelGeometry.contextLength
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "audit context position is out of range")
        }
        let ownedRows = position > rank
            ? (position - 1 - rank) / worldSize + 1
            : 0
        while indexerKeys.count < ownedRows {
            _ = try indexerKeys.reserveSlot()
        }
        indexerKeys.clearAllRows()
        localKeyCount = ownedRows
        nextPosition = position
        try attention.setRowsForAudit(ownedRows)
    }

    /// Short-context all-visible batch-2 forward. q/k/v projections are
    /// batched across both positions; key packing, KV append, and the
    /// per-position partial attention remain sequential so position 0 is
    /// finalized before position 1 is appended (causal KV order).
    public func forwardBatchAllVisible(
        inputA: [Float], inputB: [Float], position: Int,
        weights: Mistral5NanoSparseMQAWeights
    ) throws -> (
        a: Mistral5NanoSparsePartial,
        b: Mistral5NanoSparsePartial
    ) {
        guard position == nextPosition,
            position + 2 <= 2048
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-2 requires sequential all-visible positions")
        }
        guard let projectionCommand = commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create sparse batch-2 projection command")
        }
        let projections = try attention.encodeProjectBatch2(
            inputA: inputA, inputB: inputB,
            weights: weights.attention, command: projectionCommand)
        try Mistral5NanoCommandWait.commitAndSpin(
            projectionCommand, context: context,
            failure: "sparse batch-2 projection failed")
        let first = attention.finalizeProjection(
            query: projections.a.query, key: projections.a.key,
            value: projections.a.value)
        let second = attention.finalizeProjection(
            query: projections.b.query, key: projections.b.key,
            value: projections.b.value)
        let savedNextPosition = nextPosition
        let savedLocalKeyCount = localKeyCount
        let savedIndexerCount = indexerKeys.count
        let savedLocalRows = attention.cachedTokenCount
        let savedReplicatedRows = replicatedAttention.cachedTokenCount
        func rollbackBatch() {
            nextPosition = savedNextPosition
            localKeyCount = savedLocalKeyCount
            try? indexerKeys.rewind(to: savedIndexerCount)
            try? attention.truncateRowsOnFailure(to: savedLocalRows)
            try? replicatedAttention.truncateRowsOnFailure(to: savedReplicatedRows)
        }
        do {
            var partials: [Mistral5NanoSparsePartial] = []
            for (offset, input, projection) in [
                (0, inputA, first), (1, inputB, second),
            ] {
                let currentPosition = position + offset
                let owns = Mistral5NanoDCP.owns(
                    position: currentPosition, rank: rank, worldSize: worldSize)
                if owns {
                    let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                        of: currentPosition, worldSize: worldSize)
                    guard expectedLocalIndex == localKeyCount else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "DCP local index sequence is inconsistent")
                    }
                    guard let keyCommand = commandQueue.makeCommandBuffer() else {
                        throw Mistral5NanoMetalError.commandFailed(
                            "cannot create sparse batch-2 key command")
                    }
                    let keyBuffer = try indexer.encodeKey(
                        hidden: input, weights: weights.indexer,
                        command: keyCommand)
                    let row = try indexerKeys.reserveSlot()
                    if indexerKeys.precision == .q8 {
                        try indexer.encodePackQ8(
                            input: keyBuffer, keyStorage: indexerKeys,
                            row: row, command: keyCommand)
                    } else {
                        try bf16Round.encodePack(
                            input: keyBuffer, output: indexerKeys.keysBuffer,
                            outputOffset: row * 128 * 2, count: 128,
                            command: keyCommand)
                    }
                    try Mistral5NanoCommandWait.commitAndSpin(
                        keyCommand, context: context,
                        failure: "sparse batch-2 key command failed")
                    try attention.appendKeyValue(
                        key: projection.key, value: projection.value)
                    localKeyCount += 1
                }
                try replicatedAttention.appendKeyValue(
                    key: projection.key, value: projection.value)
                let stage = Mistral5NanoSparseMQADCPStage(
                    position: currentPosition,
                    attentionQuery: projection.query, candidates: [])
                partials.append(try finalizeAllVisible(stage: stage))
                nextPosition += 1
            }
            return (partials[0], partials[1])
        } catch {
            rollbackBatch()
            throw error
        }
    }

    /// Short-context all-visible batch-4 forward. q/k/v projections are
    /// batched across four positions; key packing, KV append, and attention
    /// finalization remain sequential in token order.
    public func forwardBatchAllVisible4(
        inputs: [[Float]], position: Int,
        weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Mistral5NanoSparsePartial] {
        guard inputs.count == 4, position == nextPosition,
            position + 4 <= 2048
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-4 requires sequential all-visible positions")
        }
        guard let projectionCommand = commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create sparse batch-4 projection command")
        }
        let projections = try attention.encodeProjectBatch4(
            inputs: inputs, weights: weights.attention,
            command: projectionCommand)
        try Mistral5NanoCommandWait.commitAndSpin(
            projectionCommand, context: context,
            failure: "sparse batch-4 projection failed")
        let finalized = projections.map { projection in
            attention.finalizeProjection(
                query: projection.query, key: projection.key,
                value: projection.value)
        }
        let savedNextPosition = nextPosition
        let savedLocalKeyCount = localKeyCount
        let savedIndexerCount = indexerKeys.count
        let savedLocalRows = attention.cachedTokenCount
        let savedReplicatedRows = replicatedAttention.cachedTokenCount
        func rollbackBatch() {
            nextPosition = savedNextPosition
            localKeyCount = savedLocalKeyCount
            try? indexerKeys.rewind(to: savedIndexerCount)
            try? attention.truncateRowsOnFailure(to: savedLocalRows)
            try? replicatedAttention.truncateRowsOnFailure(to: savedReplicatedRows)
        }
        do {
            var partials: [Mistral5NanoSparsePartial] = []
            for offset in 0..<4 {
                let currentPosition = position + offset
                let input = inputs[offset]
                let projection = finalized[offset]
                let owns = Mistral5NanoDCP.owns(
                    position: currentPosition, rank: rank, worldSize: worldSize)
                if owns {
                    let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                        of: currentPosition, worldSize: worldSize)
                    guard expectedLocalIndex == localKeyCount else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "DCP local index sequence is inconsistent")
                    }
                    guard let keyCommand = commandQueue.makeCommandBuffer() else {
                        throw Mistral5NanoMetalError.commandFailed(
                            "cannot create sparse batch-4 key command")
                    }
                    let keyBuffer = try indexer.encodeKey(
                        hidden: input, weights: weights.indexer,
                        command: keyCommand)
                    let row = try indexerKeys.reserveSlot()
                    if indexerKeys.precision == .q8 {
                        try indexer.encodePackQ8(
                            input: keyBuffer, keyStorage: indexerKeys,
                            row: row, command: keyCommand)
                    } else {
                        try bf16Round.encodePack(
                            input: keyBuffer, output: indexerKeys.keysBuffer,
                            outputOffset: row * 128 * 2, count: 128,
                            command: keyCommand)
                    }
                    try Mistral5NanoCommandWait.commitAndSpin(
                        keyCommand, context: context,
                        failure: "sparse batch-4 key command failed")
                    try attention.appendKeyValue(
                        key: projection.key, value: projection.value)
                    localKeyCount += 1
                }
                try replicatedAttention.appendKeyValue(
                    key: projection.key, value: projection.value)
                let stage = Mistral5NanoSparseMQADCPStage(
                    position: currentPosition,
                    attentionQuery: finalized[offset].query, candidates: [])
                partials.append(try finalizeAllVisible(stage: stage))
                nextPosition += 1
            }
            return partials
        } catch {
            rollbackBatch()
            throw error
        }
    }

    public func forwardBatchAllVisible8(
        inputs: [[Float]], position: Int,
        weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Mistral5NanoSparsePartial] {
        guard inputs.count == 8, position == nextPosition,
            position + 8 <= 2048
        else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sparse batch-8 requires sequential all-visible positions")
        }
        guard let projectionCommand = commandQueue.makeCommandBuffer() else {
            throw Mistral5NanoMetalError.commandFailed(
                "cannot create sparse batch-8 projection command")
        }
        let projections = try attention.encodeProjectBatch8(
            inputs: inputs, weights: weights.attention,
            command: projectionCommand)
        try Mistral5NanoCommandWait.commitAndSpin(
            projectionCommand, context: context,
            failure: "sparse batch-8 projection failed")
        let finalized = projections.map { projection in
            attention.finalizeProjection(
                query: projection.query, key: projection.key,
                value: projection.value)
        }
        let savedNextPosition = nextPosition
        let savedLocalKeyCount = localKeyCount
        let savedIndexerCount = indexerKeys.count
        let savedLocalRows = attention.cachedTokenCount
        let savedReplicatedRows = replicatedAttention.cachedTokenCount
        func rollbackBatch() {
            nextPosition = savedNextPosition
            localKeyCount = savedLocalKeyCount
            try? indexerKeys.rewind(to: savedIndexerCount)
            try? attention.truncateRowsOnFailure(to: savedLocalRows)
            try? replicatedAttention.truncateRowsOnFailure(to: savedReplicatedRows)
        }
        do {
            var partials: [Mistral5NanoSparsePartial] = []
            for offset in 0..<8 {
                let currentPosition = position + offset
                let input = inputs[offset]
                let projection = finalized[offset]
                let owns = Mistral5NanoDCP.owns(
                    position: currentPosition, rank: rank, worldSize: worldSize)
                if owns {
                    let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                        of: currentPosition, worldSize: worldSize)
                    guard expectedLocalIndex == localKeyCount else {
                        throw Mistral5NanoMetalError.invalidBuffer(
                            "DCP local index sequence is inconsistent")
                    }
                    guard let keyCommand = commandQueue.makeCommandBuffer() else {
                        throw Mistral5NanoMetalError.commandFailed(
                            "cannot create sparse batch-8 key command")
                    }
                    let keyBuffer = try indexer.encodeKey(
                        hidden: input, weights: weights.indexer,
                        command: keyCommand)
                    let row = try indexerKeys.reserveSlot()
                    if indexerKeys.precision == .q8 {
                        try indexer.encodePackQ8(
                            input: keyBuffer, keyStorage: indexerKeys,
                            row: row, command: keyCommand)
                    } else {
                        try bf16Round.encodePack(
                            input: keyBuffer, output: indexerKeys.keysBuffer,
                            outputOffset: row * 128 * 2, count: 128,
                            command: keyCommand)
                    }
                    try Mistral5NanoCommandWait.commitAndSpin(
                        keyCommand, context: context,
                        failure: "sparse batch-8 key command failed")
                    try attention.appendKeyValue(
                        key: projection.key, value: projection.value)
                    localKeyCount += 1
                }
                try replicatedAttention.appendKeyValue(
                    key: projection.key, value: projection.value)
                let stage = Mistral5NanoSparseMQADCPStage(
                    position: currentPosition,
                    attentionQuery: projection.query, candidates: [])
                partials.append(try finalizeAllVisible(stage: stage))
                nextPosition += 1
            }
            return partials
        } catch {
            rollbackBatch()
            throw error
        }
    }

    public func stage(
        input: [Float], position: Int, topK: Int,
        weights: Mistral5NanoSparseMQAWeights,
        allVisible: Bool = false
    ) throws -> Mistral5NanoSparseMQADCPStage {
        guard position == nextPosition else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP sparse-MQA positions must be processed sequentially")
        }
        guard topK > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer("DCP sparse-MQA top-k must be positive")
        }
        let owns = Mistral5NanoDCP.owns(
            position: position, rank: rank, worldSize: worldSize)
        if owns {
            let expectedLocalIndex = Mistral5NanoDCP.localIndex(
                of: position, worldSize: worldSize)
            guard expectedLocalIndex == localKeyCount else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "DCP local index sequence is inconsistent")
            }
        }
        let savedIndexerCount = indexerKeys.count
        let savedLocalRows = attention.cachedTokenCount
        let savedReplicatedRows = replicatedAttention.cachedTokenCount
        do {
            guard let command = commandQueue.makeCommandBuffer() else {
                throw Mistral5NanoMetalError.commandFailed(
                    "cannot create sparse stage command")
            }
            let projectionBuffers = try attention.encodeProject(
                input: input, weights: weights.attention, command: command)
            let preparedBuffers = allVisible
                ? nil
                : try indexer.encodePrepare(
                    hidden: input, weights: weights.indexer, command: command)
            var keyBuffer: MTLBuffer?
            if owns {
                if let preparedKey = preparedBuffers?.key {
                    keyBuffer = preparedKey
                } else {
                    keyBuffer = try indexer.encodeKey(
                        hidden: input, weights: weights.indexer, command: command)
                }
                guard let keyBuffer else {
                    throw Mistral5NanoMetalError.invalidBuffer(
                        "missing indexer key buffer for owned sparse stage")
                }
                let row = try indexerKeys.reserveSlot()
                if indexerKeys.precision == .q8 {
                    try indexer.encodePackQ8(
                        input: keyBuffer, keyStorage: indexerKeys,
                        row: row, command: command)
                } else {
                    try bf16Round.encodePack(
                        input: keyBuffer, output: indexerKeys.keysBuffer,
                        outputOffset: row * 128 * 2, count: 128, command: command)
                }
            }
            let candidateBuffers: (scores: MTLBuffer, keep: MTLBuffer)?
            if let preparedBuffers, indexerKeys.count != 0 {
                if indexerKeys.precision == .q8 {
                    candidateBuffers = try indexer.encodeCandidatesQ8(
                        query: preparedBuffers.query,
                        weights: preparedBuffers.weights,
                        keyStorage: indexerKeys,
                        keyCount: indexerKeys.count, topK: topK,
                        command: command)
                } else {
                    candidateBuffers = try indexer.encodeCandidates(
                        query: preparedBuffers.query,
                        weights: preparedBuffers.weights,
                        keyBuffer: indexerKeys.keysBuffer,
                        keyCount: indexerKeys.count, topK: topK, command: command)
                }
            } else {
                candidateBuffers = nil
            }
            try Mistral5NanoCommandWait.commitAndSpin(
                command, context: context,
                failure: "sparse stage command failed")
            let projection = attention.finalizeProjection(
                query: projectionBuffers.query,
                key: projectionBuffers.key,
                value: projectionBuffers.value)
            if owns {
                try attention.appendKeyValue(
                    key: projection.key, value: projection.value)
            }
            if allVisible, position + 1 <= topK {
                try replicatedAttention.appendKeyValue(
                    key: projection.key, value: projection.value)
            }
            let candidates: [Mistral5NanoIndexerCandidate]
            if let candidateBuffers {
                candidates = try indexer.readCandidates(
                    scores: candidateBuffers.scores, keep: candidateBuffers.keep,
                    keyCount: indexerKeys.count, topK: topK,
                    rank: rank, worldSize: worldSize)
            } else {
                candidates = []
            }
            // Commit sequence cursors ONLY after all GPU commands, KV writes, and candidate reads succeed (`NB-90`).
            if owns {
                localKeyCount += 1
            }
            nextPosition += 1
            return Mistral5NanoSparseMQADCPStage(
                position: position, attentionQuery: projection.query,
                candidates: candidates)
        } catch {
            try? indexerKeys.rewind(to: savedIndexerCount)
            try? attention.truncateRowsOnFailure(to: savedLocalRows)
            try? replicatedAttention.truncateRowsOnFailure(to: savedReplicatedRows)
            throw error
        }
    }

    public func finalize(
        stage: Mistral5NanoSparseMQADCPStage,
        globalTopK: [Int], allQueries: [Float]
    ) throws -> Mistral5NanoSparsePartial {
        guard allQueries.count == worldSize * 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP query gather must contain all rank query heads")
        }
        let localIndices = Mistral5NanoDCP.localize(
            globalTopK, rank: rank, worldSize: worldSize)
        return try attention.partialAttention(
            query: allQueries, localIndices: localIndices,
            headCount: worldSize * 4)
    }

    public func replicatedReady(for rows: Int) -> Bool {
        replicatedAttention.cachedTokenCount == rows
    }

    public func finalizeAllVisible(
        stage: Mistral5NanoSparseMQADCPStage
    ) throws -> Mistral5NanoSparsePartial {
        let rows = replicatedAttention.cachedTokenCount
        guard rows == stage.position + 1, rows > 0, rows <= 2048 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "replicated sparse KV is not ready for all-visible attention")
        }
        if ProcessInfo.processInfo.environment[
            "MISTRAL5NANO_ALLVISIBLE_FAST"] == "1"
        {
            return try replicatedAttention.partialAttentionAll(
                query: stage.attentionQuery, headCount: 4)
        }
        return try replicatedAttention.partialAttention(
            query: stage.attentionQuery,
            localIndices: Array(0..<rows), headCount: 4)
    }

    public func applyLocalOutputProjection(
        attended: [Float], weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Float] {
        guard attended.count == 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "local sparse attention output must have 1024 values")
        }
        return try attention.applyOutputProjection(
            attended: attended, weights: weights.attention)
    }

    public func applyOutputProjection(
        attended: [Float], weights: Mistral5NanoSparseMQAWeights
    ) throws -> [Float] {
        guard attended.count == worldSize * 1024 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "DCP attention output must contain all rank heads")
        }
        let start = rank * 1024
        return try attention.applyOutputProjection(
            attended: Array(attended[start..<(start + 1024)]),
            weights: weights.attention)
    }

}
