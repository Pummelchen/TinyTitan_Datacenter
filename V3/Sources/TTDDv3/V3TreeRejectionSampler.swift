import Darwin
import Foundation

/// Synchronized, rank-identical PRNG (`SplitMix64`) used by the tree rejection sampler (`V2-M4.3`).
///
/// Every rank seeds one instance with the same explicit `UInt64` session seed, so
/// `nextFloat01()` returns the exact same bit-identical `Float32` on Ranks `0..3`
/// without a single random number crossing the raw-L2 ring.
public struct V2SplitMix64: Equatable, Sendable {
    public var state: UInt64

    public init(seed: UInt64) {
        self.state = seed
    }

    @inline(__always)
    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    /// Uniform `Float32` in `[0, 1)` built from exactly 24 random bits (exact on every rank).
    @inline(__always)
    public mutating func nextFloat01() -> Float {
        Float(next() >> 40) * 0x1.0p-24
    }
}

/// Sampling controls for a session (`temperature == 0` selects greedy verification).
public struct V2SamplingParameters: Equatable, Sendable {
    public var temperature: Float
    public var minP: Float
    /// Optional XGrammar bitmask (`true` = token allowed). Length must equal the vocabulary.
    public var grammarMask: [Bool]?

    public init(temperature: Float, minP: Float = 0, grammarMask: [Bool]? = nil) {
        self.temperature = temperature
        self.minP = minP
        self.grammarMask = grammarMask
    }

    public var isGreedy: Bool { temperature == 0 }
}

public enum V2TreeSamplingError: Error, Equatable, CustomStringConvertible, Sendable {
    case invalidTree
    case invalidDraftTokenCount(expected: Int, actual: Int)
    case invalidLogitsCount(expected: Int, actual: Int)
    case emptyVocabulary(node: Int)
    case vocabularySizeMismatch(node: Int, expected: Int, actual: Int)
    case grammarMaskSizeMismatch(expected: Int, actual: Int)
    case invalidTemperature(Float)
    case invalidMinP(Float)
    case invalidDraftToken(node: Int, token: Int, vocabularySize: Int)
    case noAllowedToken(node: Int)
    case invalidProposalDistribution(node: Int, expected: Int, actual: Int)
    case invalidProposalMass(node: Int)
    case invalidProbabilityVector(node: Int)
    case missingDraftDistribution(node: Int)
    case zeroDraftProbabilityAfterConditioning(node: Int)
    case zeroResidualMass
    case invalidVerifyResult
    case invalidScratchGDPSlot(index: Int, available: Int)
    case invalidTailPageCapacity
    case invalidKVByteCount(Int)

    public var description: String {
        switch self {
        case .invalidTree:
            return "tree template failed graph validation"
        case .invalidDraftTokenCount(let expected, let actual):
            return "draft token count \(actual) does not match tree width \(expected)"
        case .invalidLogitsCount(let expected, let actual):
            return "logit row count \(actual) does not match tree width \(expected)"
        case .emptyVocabulary(let node):
            return "node \(node) has an empty vocabulary"
        case .vocabularySizeMismatch(let node, let expected, let actual):
            return "node \(node) vocabulary length \(actual) does not match \(expected)"
        case .grammarMaskSizeMismatch(let expected, let actual):
            return "grammar mask length \(actual) does not match vocabulary \(expected)"
        case .invalidTemperature(let value):
            return "invalid temperature \(value)"
        case .invalidMinP(let value):
            return "invalid min_p \(value)"
        case .invalidDraftToken(let node, let token, let vocabularySize):
            return "draft token \(token) at node \(node) is outside 0..<\(vocabularySize)"
        case .noAllowedToken(let node):
            return "no finite allowed token remains at node \(node)"
        case .invalidProposalDistribution(let node, let expected, let actual):
            return "proposal distribution at node \(node) has length \(actual), expected \(expected)"
        case .invalidProposalMass(let node):
            return "proposal distribution at node \(node) has invalid or non-positive mass"
        case .invalidProbabilityVector(let node):
            return "probability vector at node \(node) contains a negative or non-finite value"
        case .missingDraftDistribution(let node):
            return "missing stochastic draft distribution for child node \(node)"
        case .zeroDraftProbabilityAfterConditioning(let node):
            return "draft conditioning emptied the proposal distribution for node \(node)"
        case .zeroResidualMass:
            return "residual target distribution has zero mass"
        case .invalidVerifyResult:
            return "tree verification result has inconsistent token/KV context"
        case .invalidScratchGDPSlot(let index, let available):
            return "scratch GDP slot index \(index) is outside 0..<\(available)"
        case .invalidTailPageCapacity:
            return "tail page capacity cannot hold the accepted tokens"
        case .invalidKVByteCount(let count):
            return "KV compaction returned invalid byte count \(count)"
        }
    }
}

/// Result of verifying one probabilistic tree step (`V2-M4.3`).
///
/// `acceptedTokens` are the newly emitted tokens (`acceptedDraftTokens + bonusToken`).
/// `committedContextTokens` are the input tokens whose target KV/GDP state is retained:
/// `[currentBonus/root] + acceptedDraftTokens`. The final bonus/correction is intentionally
/// not in that context; it is paired with the last retained target hidden state by the next
/// Eagle catch-up batch. This distinction is required for zero-replay commit correctness.
public struct V2TreeVerifyResult: Equatable, Sendable {
    public let treeWidthV: Int
    /// Accepted non-root nodes along the committed path, ordered root-to-leaf (e.g. `[1, 3]`).
    public let acceptedNodes: [Int]
    /// Drafted tokens accepted along that path (excludes the root token and final bonus/correction).
    public let acceptedDraftTokens: [Int]
    /// Final output token: sampled from residual mass on a correction or from the leaf target on a bonus.
    public let bonusToken: Int
    /// Emitted token sequence `acceptedDraftTokens + [bonusToken]`, `1...4` tokens (`V2-M4.1` `t_acc`).
    public let acceptedTokens: [Int]
    /// Tree nodes whose target KV rows were computed for the committed path: `[0] + acceptedNodes`.
    public let committedContextNodes: [Int]
    /// Token IDs for `committedContextNodes` (root token followed by accepted draft tokens).
    public let committedContextTokens: [Int]
    /// `acceptedTokens.count` (`depth + 1`, `1...4` for `V = 6`, `1...3` for `V = 5`).
    public let acceptedCount: Int
    /// Last accepted tree node, or `0` when only the root/correction token was emitted.
    public let lastAcceptedNode: Int
    /// `true` when verification stopped on an internal-node mismatch/rejection.
    public let isCorrection: Bool
    /// PRNG state after this verification step (identical on all 4 ranks).
    public let rngStateAfter: UInt64

    public init(
        treeWidthV: Int,
        acceptedNodes: [Int],
        acceptedDraftTokens: [Int],
        bonusToken: Int,
        committedContextTokens: [Int],
        isCorrection: Bool,
        rngStateAfter: UInt64
    ) {
        self.treeWidthV = treeWidthV
        self.acceptedNodes = acceptedNodes
        self.acceptedDraftTokens = acceptedDraftTokens
        self.bonusToken = bonusToken
        self.acceptedTokens = acceptedDraftTokens + [bonusToken]
        self.committedContextNodes = [0] + acceptedNodes
        self.committedContextTokens = committedContextTokens
        self.acceptedCount = acceptedDraftTokens.count + 1
        self.lastAcceptedNode = acceptedNodes.last ?? 0
        self.isCorrection = isCorrection
        self.rngStateAfter = rngStateAfter
    }

    /// Internal consistency contract shared by commit, Eagle catch-up, and direct KV compaction.
    var isConsistent: Bool {
        guard treeWidthV > 0,
              acceptedDraftTokens.count == acceptedNodes.count,
              committedContextNodes == [0] + acceptedNodes,
              committedContextTokens.count == committedContextNodes.count,
              committedContextTokens.dropFirst().elementsEqual(acceptedDraftTokens),
              acceptedTokens == acceptedDraftTokens + [bonusToken],
              acceptedCount == acceptedTokens.count,
              acceptedCount >= 1,
              acceptedCount <= treeWidthV,
              lastAcceptedNode == (acceptedNodes.last ?? 0),
              bonusToken >= 0,
              committedContextTokens.allSatisfy({ $0 >= 0 }),
              acceptedDraftTokens.allSatisfy({ $0 >= 0 })
        else {
            return false
        }
        var previous = 0
        for node in acceptedNodes {
            guard node > previous, node < treeWidthV else { return false }
            previous = node
        }
        return true
    }
}

/// Immutable, per-step prepared distributions for one tree verification.
///
/// Built once from logits + grammar mask (`O(V × vocab)`), then consumed by
/// `V2TreeRejectionSampler.verify(_:)` without touching the raw-L2 ring.
public struct V2PreparedTreeVerification: Sendable {
    public let tree: V2TreeTemplate
    public let draftTokens: [Int]
    public let vocabularySize: Int
    public let isGreedy: Bool
    /// Greedy `argmax` with grammar mask applied, per node (empty when stochastic).
    public let greedyArgmax: [Int]

    let targetProbabilities: [[Float]]
    let proposalProbabilities: [Int: [Float]]

    public var nodeCount: Int { tree.treeWidthV }
}

/// 4-rank deterministic tree rejection sampler with multi-branch residual updates (`V2-M4.3`).
public struct V2TreeRejectionSampler: Sendable {
    public var rng: V2SplitMix64

    public init(seed: UInt64) {
        self.rng = V2SplitMix64(seed: seed)
    }

    public init(rng: V2SplitMix64) {
        self.rng = rng
    }

    // MARK: - Public distribution helpers

    /// Applies temperature scaling, XGrammar masking and `min_p` threshold, then renormalizes.
    /// Greedy mode returns a one-hot distribution using the same masked, lower-index argmax rule.
    public static func normalizedDistribution(
        logits: [Float],
        parameters: V2SamplingParameters
    ) throws -> [Float] {
        try validate(parameters: parameters, vocabularySize: logits.count)
        if parameters.isGreedy {
            let selected = try greedyArgmax(logits: logits, mask: parameters.grammarMask, node: 0)
            var out = [Float](repeating: 0, count: logits.count)
            out[selected] = 1
            return out
        }
        return try makeDistribution(
            logits: logits,
            temperature: parameters.temperature,
            minP: parameters.minP,
            mask: parameters.grammarMask
        )
    }

    /// Renormalizes `distribution` after removing `excludingTokens` (top-2 without-replacement conditioning).
    public static func conditionedWithoutReplacement(
        _ distribution: [Float],
        excludingTokens: [Int]
    ) throws -> [Float] {
        try validateProbabilityVector(distribution, node: -1)
        var out = distribution
        for token in excludingTokens {
            guard out.indices.contains(token) else {
                throw V2TreeSamplingError.invalidDraftToken(
                    node: -1, token: token, vocabularySize: out.count
                )
            }
            out[token] = 0
        }
        var total: Double = 0
        for value in out {
            total += Double(value)
        }
        guard total > 0, total.isFinite else {
            throw V2TreeSamplingError.noAllowedToken(node: -1)
        }
        let inv = 1.0 / total
        for i in out.indices {
            out[i] = Float(Double(out[i]) * inv)
        }
        return out
    }

    /// Samples one token index from a normalized distribution using the synchronized PRNG.
    public mutating func sampleToken(from distribution: [Float]) throws -> Int {
        try Self.validateProbabilityVector(distribution, node: -1)
        var total: Double = 0
        for value in distribution {
            total += Double(value)
        }
        guard total > 0, total.isFinite else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        let target = Double(rng.nextFloat01()) * total
        var cumulative: Double = 0
        var lastPositive = -1
        for i in distribution.indices {
            let weight = Double(distribution[i])
            guard weight > 0 else { continue }
            lastPositive = i
            cumulative += weight
            if target < cumulative {
                return i
            }
        }
        guard lastPositive >= 0 else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        return lastPositive
    }

    // MARK: - Preparation

    /// Prepares immutable target/proposal distributions for one verification step.
    ///
    /// - `targetLogits`: `V` rows of `[vocab]` target logits (one per tree node).
    /// - `draftLogits`: optional `V` rows of `[vocab]` draft logits. Required for stochastic
    ///   verification unless explicit `proposalDistributions` are supplied for every child node.
    /// - `proposalDistributions`: optional explicit normalized proposal `q_j` keyed by child node.
    ///   Explicit rows must already include any without-replacement conditioning.
    ///
    /// Stochastic losslessness requires each non-root draft token to be sampled from its proposal
    /// distribution (without replacement among siblings). Supplying an arbitrary deterministic token
    /// with a non-degenerate `q` does not define a lossless stochastic verification step.
    public static func prepare(
        tree: V2TreeTemplate,
        draftTokens: [Int],
        targetLogits: [[Float]],
        draftLogits: [[Float]]? = nil,
        proposalDistributions: [Int: [Float]]? = nil,
        parameters: V2SamplingParameters
    ) throws -> V2PreparedTreeVerification {
        guard V2SpeculativeTree.validate(tree) else {
            throw V2TreeSamplingError.invalidTree
        }
        let treeWidth = tree.treeWidthV
        guard draftTokens.count == treeWidth else {
            throw V2TreeSamplingError.invalidDraftTokenCount(expected: treeWidth, actual: draftTokens.count)
        }
        guard targetLogits.count == treeWidth else {
            throw V2TreeSamplingError.invalidLogitsCount(expected: treeWidth, actual: targetLogits.count)
        }
        guard let firstRow = targetLogits.first, !firstRow.isEmpty else {
            throw V2TreeSamplingError.emptyVocabulary(node: 0)
        }
        let vocabSize = firstRow.count
        for node in 0..<treeWidth {
            guard targetLogits[node].count == vocabSize else {
                throw V2TreeSamplingError.vocabularySizeMismatch(
                    node: node, expected: vocabSize, actual: targetLogits[node].count
                )
            }
            let token = draftTokens[node]
            guard (0..<vocabSize).contains(token) else {
                throw V2TreeSamplingError.invalidDraftToken(
                    node: node, token: token, vocabularySize: vocabSize
                )
            }
        }
        for parent in 0..<treeWidth {
            let siblings = tree.children(of: parent).map { draftTokens[$0] }
            guard Set(siblings).count == siblings.count else {
                throw V2TreeSamplingError.invalidTree
            }
        }
        try validate(parameters: parameters, vocabularySize: vocabSize)

        if parameters.isGreedy {
            var argmax = [Int](repeating: -1, count: treeWidth)
            for node in 0..<treeWidth {
                argmax[node] = try greedyArgmax(
                    logits: targetLogits[node],
                    mask: parameters.grammarMask,
                    node: node
                )
            }
            return V2PreparedTreeVerification(
                tree: tree,
                draftTokens: draftTokens,
                vocabularySize: vocabSize,
                isGreedy: true,
                greedyArgmax: argmax,
                targetProbabilities: [],
                proposalProbabilities: [:]
            )
        }

        var targetProbabilities: [[Float]] = []
        targetProbabilities.reserveCapacity(treeWidth)
        var distWeights = [Double](repeating: 0, count: vocabSize)
        var distTouched: [Int] = []
        for node in 0..<treeWidth {
            targetProbabilities.append(
                try makeDistribution(
                    logits: targetLogits[node],
                    temperature: parameters.temperature,
                    minP: parameters.minP,
                    mask: parameters.grammarMask,
                    weights: &distWeights,
                    touched: &distTouched
                )
            )
        }

        if let draftLogits {
            guard draftLogits.count == treeWidth else {
                throw V2TreeSamplingError.invalidLogitsCount(expected: treeWidth, actual: draftLogits.count)
            }
            for node in 0..<treeWidth {
                guard draftLogits[node].count == vocabSize else {
                    throw V2TreeSamplingError.vocabularySizeMismatch(
                        node: node, expected: vocabSize, actual: draftLogits[node].count
                    )
                }
            }
        }

        var draftBaseByParent: [Int: [Float]] = [:]
        var proposals: [Int: [Float]] = [:]
        for child in 1..<treeWidth {
            let token = draftTokens[child]
            if let explicit = proposalDistributions?[child] {
                guard explicit.count == vocabSize else {
                    throw V2TreeSamplingError.invalidProposalDistribution(
                        node: child, expected: vocabSize, actual: explicit.count
                    )
                }
                let normalized = try normalizeProposal(explicit, node: child)
                guard normalized[token] > 0 else {
                    throw V2TreeSamplingError.zeroDraftProbabilityAfterConditioning(node: child)
                }
                proposals[child] = normalized
                continue
            }
            guard let draftLogits else {
                throw V2TreeSamplingError.missingDraftDistribution(node: child)
            }
            let parent = tree.parentIdx[child]
            let base: [Float]
            if let cached = draftBaseByParent[parent] {
                base = cached
            } else {
                let computed = try makeDistribution(
                    logits: draftLogits[parent],
                    temperature: parameters.temperature,
                    minP: parameters.minP,
                    mask: parameters.grammarMask,
                    weights: &distWeights,
                    touched: &distTouched
                )
                draftBaseByParent[parent] = computed
                base = computed
            }
            let earlierSiblings = tree.children(of: parent).filter { $0 < child }
            let proposal: [Float]
            if earlierSiblings.isEmpty {
                proposal = base
            } else {
                let excluded = earlierSiblings.map { draftTokens[$0] }
                do {
                    proposal = try conditionedWithoutReplacement(base, excludingTokens: excluded)
                } catch {
                    throw V2TreeSamplingError.zeroDraftProbabilityAfterConditioning(node: child)
                }
            }
            guard proposal[token] > 0 else {
                throw V2TreeSamplingError.zeroDraftProbabilityAfterConditioning(node: child)
            }
            proposals[child] = proposal
        }

        return V2PreparedTreeVerification(
            tree: tree,
            draftTokens: draftTokens,
            vocabularySize: vocabSize,
            isGreedy: false,
            greedyArgmax: [],
            targetProbabilities: targetProbabilities,
            proposalProbabilities: proposals
        )
    }

    /// Convenience wrapper that prepares and verifies one step in a single call.
    public mutating func verify(
        tree: V2TreeTemplate,
        draftTokens: [Int],
        targetLogits: [[Float]],
        draftLogits: [[Float]]? = nil,
        proposalDistributions: [Int: [Float]]? = nil,
        parameters: V2SamplingParameters
    ) throws -> V2TreeVerifyResult {
        let prepared = try Self.prepare(
            tree: tree,
            draftTokens: draftTokens,
            targetLogits: targetLogits,
            draftLogits: draftLogits,
            proposalDistributions: proposalDistributions,
            parameters: parameters
        )
        return try verify(prepared)
    }

    // MARK: - Verification

    public mutating func verify(_ prepared: V2PreparedTreeVerification) throws -> V2TreeVerifyResult {
        if prepared.isGreedy {
            return verifyGreedy(prepared)
        } else {
            return try verifyStochastic(prepared)
        }
    }

    private func verifyGreedy(_ prepared: V2PreparedTreeVerification) -> V2TreeVerifyResult {
        let tree = prepared.tree
        var current = 0
        var acceptedNodes: [Int] = []
        var acceptedDraftTokens: [Int] = []

        while true {
            let children = tree.children(of: current)
            if children.isEmpty {
                return makeResult(
                    prepared: prepared,
                    acceptedNodes: acceptedNodes,
                    acceptedDraftTokens: acceptedDraftTokens,
                    bonusToken: prepared.greedyArgmax[current],
                    isCorrection: false
                )
            }
            let targetToken = prepared.greedyArgmax[current]
            if let match = children.first(where: { prepared.draftTokens[$0] == targetToken }) {
                acceptedNodes.append(match)
                acceptedDraftTokens.append(prepared.draftTokens[match])
                current = match
                continue
            }
            return makeResult(
                prepared: prepared,
                acceptedNodes: acceptedNodes,
                acceptedDraftTokens: acceptedDraftTokens,
                bonusToken: targetToken,
                isCorrection: true
            )
        }
    }

    private mutating func verifyStochastic(
        _ prepared: V2PreparedTreeVerification
    ) throws -> V2TreeVerifyResult {
        let tree = prepared.tree
        var current = 0
        var acceptedNodes: [Int] = []
        var acceptedDraftTokens: [Int] = []

        while true {
            let children = tree.children(of: current)
            if children.isEmpty {
                let bonus = try sampleToken(from: prepared.targetProbabilities[current])
                return makeResult(
                    prepared: prepared,
                    acceptedNodes: acceptedNodes,
                    acceptedDraftTokens: acceptedDraftTokens,
                    bonusToken: bonus,
                    isCorrection: false
                )
            }

            var residual: [Float]?
            var acceptedChild: Int?
            for child in children {
                guard let q = prepared.proposalProbabilities[child] else {
                    throw V2TreeSamplingError.missingDraftDistribution(node: child)
                }
                let pCurrent = residual ?? prepared.targetProbabilities[current]
                let token = prepared.draftTokens[child]
                guard q[token] > 0 else {
                    throw V2TreeSamplingError.zeroDraftProbabilityAfterConditioning(node: child)
                }
                let u = Double(rng.nextFloat01())
                let py = Double(pCurrent[token])
                let qy = max(Double(q[token]), 1e-12)
                let alpha = min(1.0, py / qy)
                if u < alpha {
                    acceptedNodes.append(child)
                    acceptedDraftTokens.append(token)
                    current = child
                    acceptedChild = child
                    break
                }
                if child == children.last {
                    // Streaming residual sampling is bit-identical to
                    // `residualDistribution` + `sampleToken` but skips the 1 MiB
                    // dense residual allocation and validation passes.
                    let correction = try sampleResidualToken(target: pCurrent, proposal: q, childNode: child)
                    return makeResult(
                        prepared: prepared,
                        acceptedNodes: acceptedNodes,
                        acceptedDraftTokens: acceptedDraftTokens,
                        bonusToken: correction,
                        isCorrection: true
                    )
                }
                residual = try Self.residualDistribution(
                    target: pCurrent,
                    proposal: q,
                    childNode: child
                )
            }
            if acceptedChild != nil {
                continue
            }
            guard let finalResidual = residual else {
                throw V2TreeSamplingError.zeroResidualMass
            }
            let correction = try sampleToken(from: finalResidual)
            return makeResult(
                prepared: prepared,
                acceptedNodes: acceptedNodes,
                acceptedDraftTokens: acceptedDraftTokens,
                bonusToken: correction,
                isCorrection: true
            )
        }
    }

    /// Bit-identical equivalent of `residualDistribution(target:proposal:)`
    /// followed by `sampleToken(from:)`, computed without allocating or
    /// normalizing a dense `[Float]` residual vector (`V3-IDEA-53`).
    private mutating func sampleResidualToken(
        target: [Float],
        proposal: [Float],
        childNode: Int
    ) throws -> Int {
        guard target.count == proposal.count else {
            throw V2TreeSamplingError.invalidProposalDistribution(
                node: childNode, expected: target.count, actual: proposal.count
            )
        }
        var total = 0.0
        for i in target.indices {
            let diff = Double(target[i]) - Double(proposal[i])
            if diff > 0 { total += diff }
        }
        guard total > 0, total.isFinite else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        let inv = 1.0 / total
        var total2 = 0.0
        for i in target.indices {
            let diff = Double(target[i]) - Double(proposal[i])
            if diff > 0 {
                let w = Float(Double(Float(diff)) * inv)
                if w > 0 { total2 += Double(w) }
            }
        }
        guard total2 > 0, total2.isFinite else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        let draw = Double(rng.nextFloat01()) * total2
        var cumulative = 0.0
        var lastPositive = -1
        for i in target.indices {
            let diff = Double(target[i]) - Double(proposal[i])
            if diff > 0 {
                let w = Float(Double(Float(diff)) * inv)
                if w > 0 {
                    lastPositive = i
                    cumulative += Double(w)
                    if draw < cumulative { return i }
                }
            }
        }
        guard lastPositive >= 0 else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        return lastPositive
    }

    private func makeResult(
        prepared: V2PreparedTreeVerification,
        acceptedNodes: [Int],
        acceptedDraftTokens: [Int],
        bonusToken: Int,
        isCorrection: Bool
    ) -> V2TreeVerifyResult {
        V2TreeVerifyResult(
            treeWidthV: prepared.tree.treeWidthV,
            acceptedNodes: acceptedNodes,
            acceptedDraftTokens: acceptedDraftTokens,
            bonusToken: bonusToken,
            committedContextTokens: [prepared.draftTokens[0]] + acceptedDraftTokens,
            isCorrection: isCorrection,
            rngStateAfter: rng.state
        )
    }

    // MARK: - Distribution Math

    private static func validate(parameters: V2SamplingParameters, vocabularySize: Int) throws {
        guard parameters.temperature.isFinite, parameters.temperature >= 0 else {
            throw V2TreeSamplingError.invalidTemperature(parameters.temperature)
        }
        guard parameters.minP.isFinite, parameters.minP >= 0, parameters.minP <= 1 else {
            throw V2TreeSamplingError.invalidMinP(parameters.minP)
        }
        if let mask = parameters.grammarMask, mask.count != vocabularySize {
            throw V2TreeSamplingError.grammarMaskSizeMismatch(
                expected: vocabularySize, actual: mask.count
            )
        }
    }

    private static func greedyArgmax(
        logits: [Float],
        mask: [Bool]?,
        node: Int
    ) throws -> Int {
        var bestIndex = -1
        var bestValue = -Float.infinity
        for i in logits.indices {
            if let mask, !mask[i] { continue }
            let value = logits[i]
            guard !value.isNaN, value != -Float.infinity else { continue }
            if bestIndex < 0 || value > bestValue {
                bestValue = value
                bestIndex = i
            }
        }
        guard bestIndex >= 0 else {
            throw V2TreeSamplingError.noAllowedToken(node: node)
        }
        return bestIndex
    }

    private static func makeDistribution(
        logits: [Float],
        temperature: Float,
        minP: Float,
        mask: [Bool]?
    ) throws -> [Float] {
        var weights = [Double](repeating: 0, count: logits.count)
        var touched: [Int] = []
        return try makeDistribution(
            logits: logits,
            temperature: temperature,
            minP: minP,
            mask: mask,
            weights: &weights,
            touched: &touched
        )
    }

    private static let minPPruneEnabled: Bool =
        ProcessInfo.processInfo.environment["TTDD_V3_SAMPLER_PRUNE"] != "0"

    private static func makeDistribution(
        logits: [Float],
        temperature: Float,
        minP: Float,
        mask: [Bool]?,
        weights: inout [Double],
        touched: inout [Int]
    ) throws -> [Float] {
        precondition(temperature > 0 && temperature.isFinite)
        for idx in touched { weights[idx] = 0 }
        touched.removeAll(keepingCapacity: true)
        var out = [Float](repeating: 0, count: logits.count)
        var infiniteIndices: [Int] = []
        var maximum = -Float.infinity
        for i in logits.indices {
            if let mask, !mask[i] { continue }
            let value = logits[i]
            if value == Float.infinity {
                infiniteIndices.append(i)
            } else if value.isFinite && value > maximum {
                maximum = value
            }
        }
        if !infiniteIndices.isEmpty {
            let probability = Float(1.0 / Double(infiniteIndices.count))
            for index in infiniteIndices {
                out[index] = probability
            }
            return out
        }
        guard maximum.isFinite else {
            throw V2TreeSamplingError.noAllowedToken(node: -1)
        }

        var maxWeight = 0.0
        let invTemperature = 1.0 / Double(temperature)
        // `min_p` pruning equivalence: for `maximum` (weight `exp(0)=1`) every
        // token with `v < maximum + T*log(minP)` has `weight < minP` and is
        // zeroed by the `minP` threshold below, so skip its expensive `exp()`.
        // A `1e-4` logit safety margin keeps borderline values on the exact path.
        let pruneLogit: Double
        if Self.minPPruneEnabled && minP > 0 {
            pruneLogit = Double(maximum) + Double(temperature) * log(Double(minP)) - 1e-4
        } else {
            pruneLogit = -Double.infinity
        }
        for i in logits.indices {
            if let mask, !mask[i] { continue }
            let value = logits[i]
            guard value.isFinite else { continue }
            let dv = Double(value)
            if dv < pruneLogit { continue }
            let weight = exp((dv - Double(maximum)) * invTemperature)
            guard weight.isFinite, weight > 0 else { continue }
            weights[i] = weight
            touched.append(i)
            if weight > maxWeight { maxWeight = weight }
        }
        guard maxWeight > 0 else {
            throw V2TreeSamplingError.noAllowedToken(node: -1)
        }

        let threshold = maxWeight * Double(minP)
        var keptTotal = 0.0
        for i in touched {
            if weights[i] < threshold {
                weights[i] = 0
            } else {
                keptTotal += weights[i]
            }
        }
        guard keptTotal > 0, keptTotal.isFinite else {
            throw V2TreeSamplingError.noAllowedToken(node: -1)
        }

        let invTotal = 1.0 / keptTotal
        for i in touched where weights[i] > 0 {
            out[i] = Float(weights[i] * invTotal)
        }
        return out
    }

    private static func validateProbabilityVector(_ values: [Float], node: Int) throws {
        for value in values where !value.isFinite || value < 0 {
            throw V2TreeSamplingError.invalidProbabilityVector(node: node)
        }
    }

    private static func normalizeProposal(_ proposal: [Float], node: Int) throws -> [Float] {
        var total = 0.0
        for value in proposal {
            guard value.isFinite, value >= 0 else {
                throw V2TreeSamplingError.invalidProbabilityVector(node: node)
            }
            total += Double(value)
        }
        guard total > 0, total.isFinite else {
            throw V2TreeSamplingError.invalidProposalMass(node: node)
        }
        var out = [Float](repeating: 0, count: proposal.count)
        let inv = 1.0 / total
        for i in proposal.indices {
            out[i] = Float(Double(proposal[i]) * inv)
        }
        return out
    }

    static func residualDistribution(
        target: [Float],
        proposal: [Float],
        childNode: Int
    ) throws -> [Float] {
        guard target.count == proposal.count else {
            throw V2TreeSamplingError.invalidProposalDistribution(
                node: childNode, expected: target.count, actual: proposal.count
            )
        }
        try validateProbabilityVector(target, node: childNode)
        try validateProbabilityVector(proposal, node: childNode)
        var out = [Float](repeating: 0, count: target.count)
        var total = 0.0
        for i in target.indices {
            // Do the subtraction in Double: Float subtraction can erase a small but
            // distribution-significant residual before normalization.
            let diff = Double(target[i]) - Double(proposal[i])
            if diff > 0 {
                out[i] = Float(diff)
                total += diff
            }
        }
        guard total > 0, total.isFinite else {
            throw V2TreeSamplingError.zeroResidualMass
        }
        let inv = 1.0 / total
        for i in out.indices where out[i] > 0 {
            out[i] = Float(Double(out[i]) * inv)
        }
        return out
    }
}

// MARK: - O(1) State Commit (Tree-GDP Slot Swap, Conv1D History, CoW Tail KV Compaction)

public struct V2TreeCommitTelemetry: Equatable, Sendable {
    public let acceptedCount: Int
    public let gdpSlotSwapped: Bool
    public let spineGDPSlotBefore: Int
    public let spineGDPSlotAfter: Int
    public let conv1DHistoryAfter: [Int]
    public let tailTokenPositionBefore: Int
    public let tailTokenPositionAfter: Int
    public let kvBytesCopied: Int
    public let elapsedNanoseconds: UInt64
}

/// Per-session `O(1)` commit state for tree verification (`V2-M4.3`):
/// - swaps the active Tree-GDP spine slot with the last accepted node's scratch slot (no `3.77 MiB` copy),
/// - updates the 3-tap `conv1d` history ring with the committed input tokens,
/// - advances the CoW tail position and optionally compacts the accepted path KV/indexer rows.
///
/// The class is serialized with an `NSRecursiveLock`. A compaction closure may call
/// `compactAcceptedKVRows` on the same instance; nested copies are counted once. Do not re-enter
/// `commit` from the closure. The closure receives the verified result, never a forged pointer.
public final class V2TreeCommitState: @unchecked Sendable {
    public static let conv1DHistoryTaps: Int = 3
    public static let defaultTailPageTokens: Int = 64

    public let sessionID: Int
    public private(set) var spineGDPSlot: Int
    /// Scratch GDP slots indexed by `node - 1` (`0..<V-1`).
    public private(set) var scratchGDPSlots: [Int]
    /// Newest-first 3-tap `conv1d` token history.
    public private(set) var conv1DHistory: [Int]
    /// Number of target input tokens whose KV/GDP state has been committed.
    public private(set) var committedTokenCount: Int
    /// Number of newly emitted tokens (accepted drafts plus the final bonus/correction).
    public private(set) var emittedTokenCount: Int
    public private(set) var tailTokenPosition: Int
    public private(set) var tailPageTokens: Int
    public private(set) var gdpSlotSwaps: UInt64
    public private(set) var kvBytesCopiedTotal: UInt64

    private var lock = NSRecursiveLock()
    private var compactionCallbackDepth = 0
    private var compactionCallbackBytes = 0

    public init(
        sessionID: Int,
        spineGDPSlot: Int? = nil,
        scratchGDPSlots: [Int],
        initialHistory: [Int] = [],
        initialTokenPosition: Int = 0,
        tailPageTokens: Int = V2TreeCommitState.defaultTailPageTokens
    ) {
        precondition(sessionID >= 0)
        precondition(tailPageTokens > 0)
        precondition(initialTokenPosition >= 0)
        self.sessionID = sessionID
        self.spineGDPSlot = spineGDPSlot ?? sessionID
        self.scratchGDPSlots = scratchGDPSlots
        // Histories are newest-first, so retain the prefix, not the suffix.
        self.conv1DHistory = Array(initialHistory.prefix(Self.conv1DHistoryTaps))
        self.committedTokenCount = initialTokenPosition
        self.emittedTokenCount = 0
        self.tailTokenPosition = initialTokenPosition
        self.tailPageTokens = tailPageTokens
        self.gdpSlotSwaps = 0
        self.kvBytesCopiedTotal = 0
    }

    @inline(__always)
    public func scratchSlotIndex(forNode node: Int) -> Int? {
        guard node > 0, node <= scratchGDPSlots.count else { return nil }
        return node - 1
    }

    /// O(1) metadata commit: GDP spine/scratch swap, conv1d history update and CoW tail advance.
    ///
    /// If `compactKVRows` is supplied, it is called once with the verified result before any
    /// metadata is changed. It must perform the requested KV copy and return its byte count.
    /// The result's `committedContextTokens`, not `acceptedTokens`, drive conv history because
    /// the final bonus/correction has not yet been processed by the target model.
    @discardableResult
    public func commit(
        _ result: V2TreeVerifyResult,
        compactKVRows: ((V2TreeVerifyResult) throws -> Int)? = nil
    ) throws -> V2TreeCommitTelemetry {
        let started = DispatchTime.now().uptimeNanoseconds
        lock.lock()
        defer { lock.unlock() }
        try validateResult(result)
        guard compactionCallbackDepth == 0 else {
            throw V2TreeSamplingError.invalidVerifyResult
        }
        if compactKVRows != nil {
            compactionCallbackDepth = 1
            compactionCallbackBytes = 0
        }
        defer {
            compactionCallbackDepth = 0
            compactionCallbackBytes = 0
        }

        let bytesCopied = try compactKVRows?(result) ?? 0
        if compactKVRows != nil,
           compactionCallbackBytes > 0,
           bytesCopied != compactionCallbackBytes {
            throw V2TreeSamplingError.invalidKVByteCount(bytesCopied)
        }
        guard bytesCopied >= 0, bytesCopied <= V2TreeKVCompactor.maxBytesCopied else {
            throw V2TreeSamplingError.invalidKVByteCount(bytesCopied)
        }

        let slotBefore = spineGDPSlot
        var swapped = false
        if result.lastAcceptedNode != 0 {
            let scratchIndex = result.lastAcceptedNode - 1
            guard scratchGDPSlots.indices.contains(scratchIndex) else {
                throw V2TreeSamplingError.invalidScratchGDPSlot(
                    index: scratchIndex, available: scratchGDPSlots.count
                )
            }
            let scratchSlot = scratchGDPSlots[scratchIndex]
            scratchGDPSlots[scratchIndex] = spineGDPSlot
            spineGDPSlot = scratchSlot
            swapped = true
            gdpSlotSwaps &+= 1
        }

        // Only root + accepted draft inputs are present in the retained target state.
        for token in result.committedContextTokens {
            conv1DHistory.insert(token, at: 0)
            if conv1DHistory.count > Self.conv1DHistoryTaps {
                conv1DHistory.removeLast(conv1DHistory.count - Self.conv1DHistoryTaps)
            }
        }

        let positionBefore = tailTokenPosition
        let committedAdvance = result.committedContextTokens.count
        tailTokenPosition += committedAdvance
        committedTokenCount += committedAdvance
        emittedTokenCount += result.acceptedTokens.count
        kvBytesCopiedTotal &+= UInt64(bytesCopied)
        let elapsed = DispatchTime.now().uptimeNanoseconds - started
        return V2TreeCommitTelemetry(
            acceptedCount: result.acceptedCount,
            gdpSlotSwapped: swapped,
            spineGDPSlotBefore: slotBefore,
            spineGDPSlotAfter: spineGDPSlot,
            conv1DHistoryAfter: conv1DHistory,
            tailTokenPositionBefore: positionBefore,
            tailTokenPositionAfter: tailTokenPosition,
            kvBytesCopied: bytesCopied,
            elapsedNanoseconds: elapsed
        )
    }

    /// Compacts the `1...4` accepted path rows (`[0] + acceptedNodes`) of Sparse MQA KV + FP8 Indexer
    /// (`8` layers × `676 B` = `5,408 B` per token) into contiguous positions in the session tail CoW page.
    ///
    /// A bounded temporary buffer makes overlapping source/destination ranges safe. No target-state
    /// metadata is changed by this method; call `commit` separately or use its safe closure overload.
    @discardableResult
    public func compactAcceptedKVRows(
        result: V2TreeVerifyResult,
        sourceNodeRows: UnsafeRawPointer?,
        sourceNodeStrideBytes: Int = V2TreeKVCompactor.nodeRowBytes,
        destinationTailPage: UnsafeMutableRawPointer?,
        destinationTokenOffset: Int = 0,
        pageCapacityTokens: Int = V2TreeCommitState.defaultTailPageTokens
    ) throws -> Int {
        lock.lock()
        defer { lock.unlock() }
        try validateResult(result)
        let copied = try V2TreeKVCompactor.copyAcceptedRows(
            result: result,
            sourceNodeRows: sourceNodeRows,
            sourceNodeStrideBytes: sourceNodeStrideBytes,
            destinationTailPage: destinationTailPage,
            destinationTokenOffset: destinationTokenOffset,
            pageCapacityTokens: pageCapacityTokens
        )
        if compactionCallbackDepth > 0 {
            compactionCallbackBytes += copied
        } else {
            kvBytesCopiedTotal &+= UInt64(copied)
        }
        return copied
    }

    private func validateResult(_ result: V2TreeVerifyResult) throws {
        guard result.treeWidthV > 0,
              result.treeWidthV - 1 <= scratchGDPSlots.count,
              spineGDPSlot >= 0,
              Set(scratchGDPSlots).count == scratchGDPSlots.count,
              scratchGDPSlots.allSatisfy({ $0 >= 0 })
        else {
            throw V2TreeSamplingError.invalidVerifyResult
        }
        guard result.acceptedDraftTokens.count == result.acceptedNodes.count,
              result.committedContextNodes == [0] + result.acceptedNodes,
              result.committedContextTokens.count == result.committedContextNodes.count,
              result.committedContextTokens.dropFirst().elementsEqual(result.acceptedDraftTokens),
              result.acceptedTokens == result.acceptedDraftTokens + [result.bonusToken],
              result.acceptedCount == result.acceptedTokens.count,
              result.acceptedCount >= 1,
              result.acceptedCount <= result.treeWidthV,
              result.lastAcceptedNode == (result.acceptedNodes.last ?? 0),
              result.bonusToken >= 0,
              result.committedContextTokens.allSatisfy({ $0 >= 0 }),
              result.acceptedDraftTokens.allSatisfy({ $0 >= 0 })
        else {
            throw V2TreeSamplingError.invalidVerifyResult
        }
        var previous = 0
        for node in result.acceptedNodes {
            guard node > previous, node < result.treeWidthV else {
                throw V2TreeSamplingError.invalidVerifyResult
            }
            previous = node
        }
        if result.lastAcceptedNode != 0 {
            let index = result.lastAcceptedNode - 1
            guard scratchGDPSlots.indices.contains(index) else {
                throw V2TreeSamplingError.invalidScratchGDPSlot(
                    index: index, available: scratchGDPSlots.count
                )
            }
        }
    }
}

/// Fixed geometry for accepted-path KV + Indexer compaction (`V2-M1.3` / `V2-M4.3`).
public enum V2TreeKVCompactor {
    public static let sparseLayerCount: Int = 8
    public static let kvRowBytes: Int = 544
    public static let indexerRowBytes: Int = 132
    public static let combinedRowBytes: Int = kvRowBytes + indexerRowBytes // 676 B
    public static let nodeRowBytes: Int = sparseLayerCount * combinedRowBytes // 5,408 B
    public static let maxAcceptedCount: Int = 4
    public static let maxBytesCopied: Int = maxAcceptedCount * nodeRowBytes // 21,632 B

    /// Copy accepted rows through a bounded temporary buffer. This is safe even when the source
    /// and destination overlap, and all validation happens before the first write.
    public static func copyAcceptedRows(
        result: V2TreeVerifyResult,
        sourceNodeRows: UnsafeRawPointer?,
        sourceNodeStrideBytes: Int = nodeRowBytes,
        destinationTailPage: UnsafeMutableRawPointer?,
        destinationTokenOffset: Int = 0,
        pageCapacityTokens: Int = V2TreeCommitState.defaultTailPageTokens
    ) throws -> Int {
        guard let sourceNodeRows, let destinationTailPage else {
            throw V2TreeSamplingError.invalidTailPageCapacity
        }
        let pathNodes = result.committedContextNodes
        guard result.isConsistent,
              result.acceptedCount <= maxAcceptedCount,
              pathNodes.count == result.acceptedCount,
              pageCapacityTokens > 0,
              destinationTokenOffset >= 0,
              destinationTokenOffset <= pageCapacityTokens,
              pathNodes.count <= pageCapacityTokens - destinationTokenOffset,
              sourceNodeStrideBytes >= nodeRowBytes
        else {
            throw V2TreeSamplingError.invalidTailPageCapacity
        }
        for node in pathNodes where node < 0 || node >= result.treeWidthV {
            throw V2TreeSamplingError.invalidVerifyResult
        }
        let rowBytes = nodeRowBytes
        let totalBytes = pathNodes.count * rowBytes
        guard totalBytes <= maxBytesCopied else {
            throw V2TreeSamplingError.invalidTailPageCapacity
        }
        withUnsafeTemporaryAllocation(of: UInt8.self, capacity: totalBytes) { temporary in
            guard let temporaryBase = temporary.baseAddress else { return }
            // Stage every source row before writing any destination row.
            for (slot, node) in pathNodes.enumerated() {
                let source = sourceNodeRows.advanced(by: node * sourceNodeStrideBytes)
                memcpy(temporaryBase.advanced(by: slot * rowBytes), source, rowBytes)
            }
            for slot in pathNodes.indices {
                let destination = destinationTailPage.advanced(
                    by: (destinationTokenOffset + slot) * rowBytes
                )
                memcpy(destination, temporaryBase.advanced(by: slot * rowBytes), rowBytes)
            }
        }
        return totalBytes
    }
}
