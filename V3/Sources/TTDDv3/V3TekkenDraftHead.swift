import Darwin
import Foundation

/// Geometry and host-side contracts for the symmetric Tekken draft head (`V2-M4.1`).
///
/// This file deliberately does not claim a Metal kernel or a measured latency. It provides the
/// exact embedding/shortlist/catch-up/KV layouts used by the V2 engine and fails closed when a
/// caller requests an unsupported rare-token or buffer operation.
public enum V2TekkenDraftHead {
    public static let worldSize = 4
    public static let vocabularySize = 262_144
    public static let rankVocabularySize = 65_536
    public static let hiddenSize = 3_072
    /// Q8_G32 row: 3,072 int8 weights + 192 bytes of FP16 group scales.
    public static let q8G32RowBytes = 3_264
    public static let symmetricEmbeddingRows = 16_384
    public static let symmetricEmbeddingBytes = symmetricEmbeddingRows * q8G32RowBytes
    /// The draft-LM-head prefix is distinct from the symmetric embedding cache. The task card's
    /// rank-0 draft prefix is 12,288 rows; all special/control IDs below 1,000 remain included.
    public static let rank0DraftPrefixRows = 12_288
    public static let peerDraftPrefixRows = 4_096
    public static let activeVocabularyRowsPerSession = 512
    public static let draftTopK = 8
    public static let mtpLinearShardColumns = 1_536
    public static let ringOperationsPerHop = 4
    public static let maxCatchUpTokensPerSession = 4
    public static let maxContextTokens = 1_048_576

    public static func draftPrefixRows(rank: Int) throws -> Int {
        guard (0..<worldSize).contains(rank) else {
            throw V2TekkenDraftHeadError.invalidRank(rank)
        }
        return rank == 0 ? rank0DraftPrefixRows : peerDraftPrefixRows
    }

    /// Strict symmetric lookup. Tokens outside the replicated top-16K cache fail closed instead
    /// of silently turning into an owner-ring/NVMe fallback.
    public static func locateEmbedding(
        tokenID: Int,
        rank: Int,
        ownerShardResident _: Bool = false
    ) throws -> V2DraftEmbeddingPlan {
        try embeddingPlan(
            tokenID: tokenID,
            rank: rank,
            ownerShardResident: false,
            allowShardedFallback: false
        )
    }

    /// Explicit opt-in to the sharded fallback. The returned plan is always marked as requiring
    /// a fallback through `requiresShardedFallback`, and `isZeroEmbeddingIO` is always false;
    /// callers must not use this method for a zero-I/O qualification claim.
    public static func locateShardedEmbeddingFallback(
        tokenID: Int,
        rank: Int,
        ownerShardResident: Bool = false
    ) throws -> V2DraftEmbeddingPlan {
        guard tokenID >= symmetricEmbeddingRows else {
            throw V2TekkenDraftHeadError.invalidShard(
                "sharded fallback requires a token outside the replicated top-16K cache"
            )
        }
        return try embeddingPlan(
            tokenID: tokenID,
            rank: rank,
            ownerShardResident: ownerShardResident,
            allowShardedFallback: true
        )
    }

    private static func embeddingPlan(
        tokenID: Int,
        rank: Int,
        ownerShardResident: Bool,
        allowShardedFallback: Bool
    ) throws -> V2DraftEmbeddingPlan {
        guard (0..<worldSize).contains(rank) else {
            throw V2TekkenDraftHeadError.invalidRank(rank)
        }
        guard (0..<vocabularySize).contains(tokenID) else {
            throw V2TekkenDraftHeadError.invalidToken(tokenID)
        }
        if tokenID < symmetricEmbeddingRows {
            return V2DraftEmbeddingPlan(
                tokenID: tokenID,
                rank: rank,
                location: .replicatedTop16K(offsetBytes: tokenID * q8G32RowBytes),
                embeddingRingOps: 0,
                nvmeReads: 0
            )
        }
        guard allowShardedFallback else {
            throw V2TekkenDraftHeadError.fullVocabularyFallbackRequired(tokenID)
        }
        let owner = tokenID / rankVocabularySize
        let localRow = tokenID % rankVocabularySize
        let remote = owner != rank
        return V2DraftEmbeddingPlan(
            tokenID: tokenID,
            rank: rank,
            location: remote
                ? .remoteRankShard(ownerRank: owner, offsetBytes: localRow * q8G32RowBytes)
                : .localRankShard(offsetBytes: localRow * q8G32RowBytes),
            embeddingRingOps: remote ? 1 : 0,
            // This is a cluster-wide fetch count. A remote request still needs one ring broadcast;
            // residency only removes the owner's NVMe read, never that broadcast.
            nvmeReads: ownerShardResident ? 0 : 1
        )
    }

    // MARK: - Distributed sparse draft logits

    /// Merges rank-local sparse logits. Duplicate global token IDs are rejected rather than
    /// silently choosing one shard's value.
    public static func topK(
        shards: [V2DraftLogitShard],
        k: Int = draftTopK
    ) throws -> [V2DraftCandidateLogit] {
        guard k > 0 else { throw V2TekkenDraftHeadError.invalidShard("top-k must be positive") }
        let candidates = try validatedCandidates(shards)
        let finite = candidates.filter { !$0.logit.isNaN && $0.logit != -Double.infinity }
        guard !finite.isEmpty else { throw V2TekkenDraftHeadError.invalidShard("no usable logits") }
        let sorted = finite.sorted { lhs, rhs in
            if lhs.logit != rhs.logit { return lhs.logit > rhs.logit }
            return lhs.tokenID < rhs.tokenID
        }
        return Array(sorted.prefix(k)).map {
            V2DraftCandidateLogit(tokenID: $0.tokenID, logit: Float($0.logit))
        }
    }

    /// Global log-sum-exp over the supplied sparse candidate set. The caller must include every
    /// candidate that belongs to the proposal; top-8 alone is not sufficient for residual `q`.
    public static func logSumExp(shards: [V2DraftLogitShard]) throws -> Double {
        let candidates = try validatedCandidates(shards)
        if candidates.contains(where: { $0.logit == Double.infinity }) {
            return Double.infinity
        }
        let finite = candidates.filter { $0.logit.isFinite }
        guard let maximum = finite.map(\.logit).max() else {
            throw V2TekkenDraftHeadError.invalidShard("no finite logits")
        }
        var sum = 0.0
        for candidate in finite {
            sum += exp(candidate.logit - maximum)
        }
        guard sum > 0, sum.isFinite else {
            throw V2TekkenDraftHeadError.invalidShard("invalid log-sum-exp mass")
        }
        return maximum + log(sum)
    }

    /// Exact temperature/min-p distribution over the supplied candidate set. Tokens outside the
    /// set have probability zero. This is the proposal representation required by residual sampling.
    public static func normalizedCandidates(
        shards: [V2DraftLogitShard],
        temperature: Float,
        minP: Float = 0
    ) throws -> [V2DraftCandidateProbability] {
        guard temperature.isFinite, temperature > 0 else {
            throw V2TekkenDraftHeadError.invalidSampling("temperature must be finite and positive")
        }
        guard minP.isFinite, minP >= 0, minP <= 1 else {
            throw V2TekkenDraftHeadError.invalidSampling("min_p must be in [0,1]")
        }
        let candidates = try validatedCandidates(shards)
        let infinite = candidates.filter { $0.logit == Double.infinity }
        if !infinite.isEmpty {
            let probability = 1.0 / Double(infinite.count)
            return infinite.map {
                V2DraftCandidateProbability(tokenID: $0.tokenID, probability: probability)
            }.sorted { $0.tokenID < $1.tokenID }
        }
        let finite = candidates.filter { $0.logit.isFinite }
        guard let maximum = finite.map(\.logit).max() else {
            throw V2TekkenDraftHeadError.invalidSampling("no finite logits")
        }
        let inverseTemperature = 1.0 / Double(temperature)
        var weighted: [(tokenID: Int, weight: Double)] = []
        var maximumWeight = 0.0
        for candidate in finite {
            let weight = exp((candidate.logit - maximum) * inverseTemperature)
            guard weight.isFinite, weight > 0 else { continue }
            weighted.append((candidate.tokenID, weight))
            maximumWeight = max(maximumWeight, weight)
        }
        guard maximumWeight > 0 else {
            throw V2TekkenDraftHeadError.invalidSampling("no positive proposal mass")
        }
        let threshold = maximumWeight * Double(minP)
        var kept = weighted.filter { $0.weight >= threshold }
        guard !kept.isEmpty else {
            throw V2TekkenDraftHeadError.invalidSampling("min_p emptied the proposal")
        }
        var total = 0.0
        for item in kept {
            total += item.weight
        }
        guard total > 0, total.isFinite else {
            throw V2TekkenDraftHeadError.invalidSampling("invalid proposal mass")
        }
        kept.sort { $0.tokenID < $1.tokenID }
        return kept.map {
            V2DraftCandidateProbability(tokenID: $0.tokenID, probability: $0.weight / total)
        }
    }

    /// Computes a complete, normalized proposal from all 262,144 logits.
    ///
    /// This is deliberately stricter than `materializeDistribution(candidates:)`: a sparse
    /// top-k/LSE result is not a full-vocabulary proposal. Every logit must be present and
    /// finite; use `grammarMask` for disallowed tokens rather than encoding them as infinities.
    /// The normalization is delegated to the same distribution implementation used by
    /// `V2TreeRejectionSampler`, so the returned vector can be supplied as an explicit proposal
    /// row for residual updates.
    public static func fullVocabularyDistribution(
        logits: [Float],
        temperature: Float = 1,
        minP: Float = 0,
        grammarMask: [Bool]? = nil
    ) throws -> [Float] {
        guard logits.count == vocabularySize else {
            throw V2TekkenDraftHeadError.invalidLogitCount(
                expected: vocabularySize,
                actual: logits.count
            )
        }
        guard temperature.isFinite, temperature > 0 else {
            throw V2TekkenDraftHeadError.invalidSampling(
                "full-vocabulary temperature must be finite and positive"
            )
        }
        guard minP.isFinite, minP >= 0, minP <= 1 else {
            throw V2TekkenDraftHeadError.invalidSampling(
                "full-vocabulary min_p must be in [0,1]"
            )
        }
        if let grammarMask {
            guard grammarMask.count == vocabularySize else {
                throw V2TekkenDraftHeadError.invalidGrammarMaskCount(
                    expected: vocabularySize,
                    actual: grammarMask.count
                )
            }
        }
        for (index, value) in logits.enumerated() where !value.isFinite {
            throw V2TekkenDraftHeadError.invalidLogitValue(index: index)
        }

        return try V2TreeRejectionSampler.normalizedDistribution(
            logits: logits,
            parameters: V2SamplingParameters(
                temperature: temperature,
                minP: minP,
                grammarMask: grammarMask
            )
        )
    }

    /// Computes a full proposal from complete rank-sharded logits.
    ///
    /// Sparse top-k/LSE shards are rejected with `incompleteLogits`; no missing mass is inferred.
    /// `validatedCandidates` also rejects duplicate, out-of-range, and malformed shard entries.
    public static func fullVocabularyDistribution(
        shards: [V2DraftLogitShard],
        temperature: Float = 1,
        minP: Float = 0,
        grammarMask: [Bool]? = nil
    ) throws -> [Float] {
        let candidates = try validatedCandidates(shards)
        guard candidates.count == vocabularySize else {
            throw V2TekkenDraftHeadError.incompleteLogits(
                expected: vocabularySize,
                actual: candidates.count
            )
        }
        var logits = [Float](repeating: 0, count: vocabularySize)
        for candidate in candidates {
            logits[candidate.tokenID] = Float(candidate.logit)
        }
        return try fullVocabularyDistribution(
            logits: logits,
            temperature: temperature,
            minP: minP,
            grammarMask: grammarMask
        )
    }

    /// Materializes a sparse proposal into the full vocabulary vector consumed by
    /// `V2TreeRejectionSampler`. This is an explicit sparse materialization fallback, not a claim
    /// that top-8+LSE carries enough information for a full-vocabulary residual update. Use
    /// `fullVocabularyDistribution` when a complete normalized proposal is required.
    public static func materializeDistribution(
        candidates: [V2DraftCandidateProbability],
        vocabularySize: Int = vocabularySize
    ) throws -> [Float] {
        guard vocabularySize > 0 else { throw V2TekkenDraftHeadError.invalidShard("empty vocabulary") }
        var out = [Float](repeating: 0, count: vocabularySize)
        var seen = Set<Int>()
        var total = 0.0
        for candidate in candidates {
            guard (0..<vocabularySize).contains(candidate.tokenID) else {
                throw V2TekkenDraftHeadError.invalidToken(candidate.tokenID)
            }
            guard seen.insert(candidate.tokenID).inserted else {
                throw V2TekkenDraftHeadError.duplicateToken(candidate.tokenID)
            }
            guard candidate.probability.isFinite, candidate.probability >= 0 else {
                throw V2TekkenDraftHeadError.invalidSampling("invalid candidate probability")
            }
            out[candidate.tokenID] = Float(candidate.probability)
            total += candidate.probability
        }
        guard total > 0, total.isFinite else {
            throw V2TekkenDraftHeadError.invalidSampling("empty candidate distribution")
        }
        return out
    }

    private static func validatedCandidates(
        _ shards: [V2DraftLogitShard]
    ) throws -> [(tokenID: Int, logit: Double)] {
        guard !shards.isEmpty else { throw V2TekkenDraftHeadError.invalidShard("no shards") }
        var result: [(tokenID: Int, logit: Double)] = []
        var seen = Set<Int>()
        for shard in shards {
            guard (0..<worldSize).contains(shard.rank) else {
                throw V2TekkenDraftHeadError.invalidRank(shard.rank)
            }
            guard shard.tokenIDs.count == shard.logits.count else {
                throw V2TekkenDraftHeadError.invalidShard("token/logit count mismatch")
            }
            for (index, tokenID) in shard.tokenIDs.enumerated() {
                guard (0..<vocabularySize).contains(tokenID) else {
                    throw V2TekkenDraftHeadError.invalidToken(tokenID)
                }
                guard seen.insert(tokenID).inserted else {
                    throw V2TekkenDraftHeadError.duplicateToken(tokenID)
                }
                result.append((tokenID, Double(shard.logits[index])))
            }
        }
        guard !result.isEmpty else { throw V2TekkenDraftHeadError.invalidShard("empty logits") }
        return result
    }
}

public enum V2TekkenDraftHeadError: Error, Equatable, CustomStringConvertible, Sendable {
    case invalidToken(Int)
    case fullVocabularyFallbackRequired(Int)
    case invalidRank(Int)
    case invalidShard(String)
    case invalidLogitCount(expected: Int, actual: Int)
    case incompleteLogits(expected: Int, actual: Int)
    case invalidGrammarMaskCount(expected: Int, actual: Int)
    case invalidLogitValue(index: Int)
    case duplicateToken(Int)
    case invalidSampling(String)
    case invalidCatchUp(String)
    case invalidSession(Int)
    case invalidPosition(Int)
    case invalidNode(Int)
    case invalidBuffer
    case invalidCapacity

    public var description: String {
        switch self {
        case .invalidToken(let token): return "invalid Tekken token \(token)"
        case .fullVocabularyFallbackRequired(let token):
            return "full-vocabulary embedding fallback required for token \(token); strict lookup refused it"
        case .invalidRank(let rank): return "invalid draft rank \(rank)"
        case .invalidShard(let message): return "invalid draft shard: \(message)"
        case .invalidLogitCount(let expected, let actual):
            return "full-vocabulary logits require \(expected) entries; received \(actual)"
        case .incompleteLogits(let expected, let actual):
            return "incomplete full-vocabulary logits: expected \(expected) unique entries; received \(actual)"
        case .invalidGrammarMaskCount(let expected, let actual):
            return "grammar mask requires \(expected) entries; received \(actual)"
        case .invalidLogitValue(let index):
            return "full-vocabulary logit at index \(index) is NaN or infinite"
        case .duplicateToken(let token): return "duplicate draft token \(token)"
        case .invalidSampling(let message): return "invalid draft sampling: \(message)"
        case .invalidCatchUp(let message): return "invalid Eagle catch-up: \(message)"
        case .invalidSession(let session): return "invalid MTP session \(session)"
        case .invalidPosition(let position): return "invalid MTP position \(position)"
        case .invalidNode(let node): return "invalid speculative tree node \(node)"
        case .invalidBuffer: return "invalid or missing MTP buffer"
        case .invalidCapacity: return "MTP buffer capacity exceeded"
        }
    }
}

public struct V2DraftEmbeddingPlan: Equatable, Sendable {
    public enum Location: Equatable, Sendable {
        case replicatedTop16K(offsetBytes: Int)
        case localRankShard(offsetBytes: Int)
        case remoteRankShard(ownerRank: Int, offsetBytes: Int)
    }

    public let tokenID: Int
    public let rank: Int
    public let location: Location
    public let embeddingRingOps: Int
    public let nvmeReads: Int

    public var isZeroEmbeddingIO: Bool {
        // An explicitly sharded plan is never a zero-I/O qualification result, even when a
        // resident local shard happens to make both counters zero.
        !requiresShardedFallback && embeddingRingOps == 0 && nvmeReads == 0
    }

    public var requiresShardedFallback: Bool {
        if case .replicatedTop16K(_) = location { return false }
        return true
    }
}

public struct V2DraftLogitShard: Sendable {
    public let rank: Int
    public let tokenIDs: [Int]
    public let logits: [Float]

    public init(rank: Int, tokenIDs: [Int], logits: [Float]) throws {
        guard (0..<V2TekkenDraftHead.worldSize).contains(rank) else {
            throw V2TekkenDraftHeadError.invalidRank(rank)
        }
        guard tokenIDs.count == logits.count else {
            throw V2TekkenDraftHeadError.invalidShard("token/logit count mismatch")
        }
        for token in tokenIDs where !(0..<V2TekkenDraftHead.vocabularySize).contains(token) {
            throw V2TekkenDraftHeadError.invalidToken(token)
        }
        self.rank = rank
        self.tokenIDs = tokenIDs
        self.logits = logits
    }
}

public struct V2DraftCandidateLogit: Equatable, Sendable {
    public let tokenID: Int
    public let logit: Float
}

public struct V2DraftCandidateProbability: Equatable, Sendable {
    public let tokenID: Int
    public let probability: Double
}

// MARK: - Eagle catch-up and sliding-sink MTP KV

public struct V2EagleCatchUpPair: Equatable, Sendable {
    public let token: Int
    /// Index into the target verification's final-hidden rows, not a raw residual stream.
    public let targetHiddenNode: Int
    public let position: Int
    public let committedSlot: Int
}

public struct V2EagleCatchUpBatch: Equatable, Sendable {
    public let sessionID: Int
    public let pairs: [V2EagleCatchUpPair]
    public let committedPositionBefore: Int
    public let committedPositionAfter: Int

    public var rowCount: Int { pairs.count }
    /// Only this row emits draft logits after the batched Hop-1 catch-up.
    public var frontierPairIndex: Int { pairs.count - 1 }
}

public enum V2EagleCatchUp {
    /// Builds `(acceptedToken, targetFinalHidden)` pairs. For a result with `d` accepted drafts,
    /// `acceptedTokens = [d1...dd, bonus]` and `committedContextNodes = [root...lastAccepted]`;
    /// these have the same `d+1` length and are paired in that order.
    public static func makeBatch(
        sessionID: Int,
        committedPosition: Int,
        result: V2TreeVerifyResult
    ) throws -> V2EagleCatchUpBatch {
        guard (0..<V2RadixCoWStatePool.maxSessions).contains(sessionID) else {
            throw V2TekkenDraftHeadError.invalidSession(sessionID)
        }
        guard committedPosition >= 0,
              committedPosition < V2TekkenDraftHead.maxContextTokens else {
            throw V2TekkenDraftHeadError.invalidPosition(committedPosition)
        }
        guard result.isConsistent,
              result.acceptedCount >= 1,
              result.acceptedCount <= V2TekkenDraftHead.maxCatchUpTokensPerSession,
              result.acceptedTokens.count == result.acceptedCount,
              result.committedContextNodes.count == result.acceptedCount else {
            throw V2TekkenDraftHeadError.invalidCatchUp("token/hidden row count mismatch")
        }
        guard committedPosition + result.acceptedCount <= V2TekkenDraftHead.maxContextTokens else {
            throw V2TekkenDraftHeadError.invalidCatchUp("context limit exceeded")
        }
        var pairs: [V2EagleCatchUpPair] = []
        pairs.reserveCapacity(result.acceptedCount)
        for index in 0..<result.acceptedCount {
            let position = committedPosition + index
            pairs.append(V2EagleCatchUpPair(
                token: result.acceptedTokens[index],
                targetHiddenNode: result.committedContextNodes[index],
                position: position,
                committedSlot: V2RadixCoWStatePool.mtpCommittedSlot(forPosition: position)
            ))
        }
        return V2EagleCatchUpBatch(
            sessionID: sessionID,
            pairs: pairs,
            committedPositionBefore: committedPosition,
            committedPositionAfter: committedPosition + result.acceptedCount
        )
    }
}

/// Bounded MTP Block-40 KV/indexer storage. `base` points at the start of the MTP pool (not at
/// `stateAndKVBuffer`): 16 sessions × (64 sink + 192 circular + 5 speculative) × 676 bytes.
public final class V2SlidingSinkMTPKV: @unchecked Sendable {
    public static let sessionCount = V2RadixCoWStatePool.maxSessions
    public static let committedSlotsPerSession = V2RadixCoWStatePool.mtpCommittedSlotsPerSession
    public static let scratchSlotsPerSession = V2RadixCoWStatePool.mtpScratchTailSlotsPerSession
    public static let slotsPerSession = V2RadixCoWStatePool.mtpTotalSlotsPerSession
    public static let slotBytes = V2RadixCoWStatePool.mtpSlotBytes
    public static let totalBytes = sessionCount * slotsPerSession * slotBytes

    private let base: UnsafeMutableRawPointer?
    private let byteCount: Int
    private var committedPositions: [Int]
    private var lock = NSLock()

    /// `base == nil` creates a metadata-only layout object. Row writes require a real buffer.
    public init(base: UnsafeMutableRawPointer? = nil, byteCount: Int = 0) {
        precondition(base == nil ? byteCount == 0 : byteCount >= Self.totalBytes)
        self.base = base
        self.byteCount = byteCount
        self.committedPositions = [Int](repeating: 0, count: Self.sessionCount)
    }

    public func committedPosition(sessionID: Int) throws -> Int {
        try validateSession(sessionID)
        lock.lock()
        defer { lock.unlock() }
        return committedPositions[sessionID]
    }

    public static func committedSlot(forPosition position: Int) -> Int {
        V2RadixCoWStatePool.mtpCommittedSlot(forPosition: position)
    }

    public static func speculativeSlot(forNode node: Int) throws -> Int {
        guard node > 0, node <= scratchSlotsPerSession else {
            throw V2TekkenDraftHeadError.invalidNode(node)
        }
        return committedSlotsPerSession + node - 1
    }

    public func byteOffset(sessionID: Int, slot: Int) throws -> Int {
        try validateSession(sessionID)
        guard (0..<Self.slotsPerSession).contains(slot) else {
            throw V2TekkenDraftHeadError.invalidCapacity
        }
        return (sessionID * Self.slotsPerSession + slot) * Self.slotBytes
    }

    @discardableResult
    public func writeCommittedRow(
        sessionID: Int,
        position: Int,
        source: UnsafeRawPointer?
    ) throws -> Int {
        guard let source else { throw V2TekkenDraftHeadError.invalidBuffer }
        lock.lock()
        defer { lock.unlock() }
        try validateSessionLocked(sessionID)
        guard position == committedPositions[sessionID] else {
            throw V2TekkenDraftHeadError.invalidPosition(position)
        }
        guard position < V2TekkenDraftHead.maxContextTokens else {
            throw V2TekkenDraftHeadError.invalidPosition(position)
        }
        return try writeCommittedRowLocked(
            sessionID: sessionID,
            position: position,
            source: source
        )
    }

    /// Writes one batched Hop-1 catch-up. All rows go to committed slots; speculative scratch is
    /// never touched. Validation is completed before the first copy or position update.
    @discardableResult
    public func writeCommittedBatch(
        sessionID: Int,
        batch: V2EagleCatchUpBatch,
        sourceRows: UnsafeRawPointer?
    ) throws -> [Int] {
        guard let sourceRows else { throw V2TekkenDraftHeadError.invalidBuffer }
        lock.lock()
        defer { lock.unlock() }
        try validateSessionLocked(sessionID)
        guard batch.sessionID == sessionID,
              batch.rowCount >= 1,
              batch.rowCount <= V2TekkenDraftHead.maxCatchUpTokensPerSession,
              batch.committedPositionBefore == committedPositions[sessionID],
              batch.committedPositionAfter == batch.committedPositionBefore + batch.rowCount,
              batch.committedPositionAfter <= V2TekkenDraftHead.maxContextTokens else {
            throw V2TekkenDraftHeadError.invalidCatchUp("batch does not match session cursor")
        }
        for (index, pair) in batch.pairs.enumerated() {
            guard pair.position == batch.committedPositionBefore + index,
                  pair.committedSlot == Self.committedSlot(forPosition: pair.position) else {
                throw V2TekkenDraftHeadError.invalidCatchUp("non-contiguous catch-up pair")
            }
        }
        var slots: [Int] = []
        slots.reserveCapacity(batch.rowCount)
        for (index, pair) in batch.pairs.enumerated() {
            let source = sourceRows.advanced(by: index * Self.slotBytes)
            slots.append(try writeCommittedRowLocked(
                sessionID: sessionID,
                position: pair.position,
                source: source
            ))
        }
        return slots
    }

    /// Speculative rows use only the per-session five-slot ancestor-masked scratch tail and never
    /// advance the committed cursor.
    @discardableResult
    public func writeSpeculativeRow(
        sessionID: Int,
        node: Int,
        source: UnsafeRawPointer?
    ) throws -> Int {
        guard let source else { throw V2TekkenDraftHeadError.invalidBuffer }
        try validateSession(sessionID)
        let slot = try Self.speculativeSlot(forNode: node)
        lock.lock()
        defer { lock.unlock() }
        let offset = try byteOffsetUnlocked(sessionID: sessionID, slot: slot)
        guard let base else { throw V2TekkenDraftHeadError.invalidBuffer }
        memcpy(base.advanced(by: offset), source, Self.slotBytes)
        return slot
    }

    private func writeCommittedRowLocked(
        sessionID: Int,
        position: Int,
        source: UnsafeRawPointer
    ) throws -> Int {
        let slot = Self.committedSlot(forPosition: position)
        let offset = try byteOffsetUnlocked(sessionID: sessionID, slot: slot)
        guard let base else { throw V2TekkenDraftHeadError.invalidBuffer }
        memcpy(base.advanced(by: offset), source, Self.slotBytes)
        committedPositions[sessionID] = position + 1
        return slot
    }

    private func byteOffsetUnlocked(sessionID: Int, slot: Int) throws -> Int {
        guard (0..<Self.slotsPerSession).contains(slot) else {
            throw V2TekkenDraftHeadError.invalidCapacity
        }
        let offset = (sessionID * Self.slotsPerSession + slot) * Self.slotBytes
        guard offset >= 0, offset + Self.slotBytes <= byteCount else {
            throw V2TekkenDraftHeadError.invalidCapacity
        }
        return offset
    }

    private func validateSession(_ sessionID: Int) throws {
        guard (0..<Self.sessionCount).contains(sessionID) else {
            throw V2TekkenDraftHeadError.invalidSession(sessionID)
        }
    }

    private func validateSessionLocked(_ sessionID: Int) throws {
        try validateSession(sessionID)
    }
}
