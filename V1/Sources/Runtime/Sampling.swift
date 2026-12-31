import Foundation

/// How a token is chosen from the sharded LM head.
///
/// `temperature <= 0` is greedy — the shard-reduced argmax, which is the
/// qualified path and what every benchmark and the frozen gate measure. A
/// positive temperature turns on sampling: each rank contributes its local
/// top-k candidates, the ring all-gathers them, and every rank runs the same
/// filter and the same uniform draw, so all four ranks pick the same token.
public struct SamplingConfiguration: Equatable, Sendable {
    /// `0` disables sampling.
    public var temperature: Float
    /// Nucleus threshold in `(0, 1]`; `1` keeps the whole candidate set.
    public var topP: Float
    /// Candidates kept before the nucleus filter; `0` keeps the gathered set.
    public var topK: Int
    /// Drop candidates whose probability is below `minP × the peak`; `0` keeps all.
    public var minP: Float
    /// Additive penalty for tokens already seen; `0` disables it.
    public var presencePenalty: Float
    /// Multiplicative penalty for tokens already seen; `1` disables it.
    public var repetitionPenalty: Float
    /// Additive penalty per occurrence of a token already seen; `0` disables it.
    public var frequencyPenalty: Float
    /// Per-token additive bias applied before sampling (OpenAI `logit_bias`).
    public var logitBias: [Int: Float]
    /// Record the chosen token's log probability (needs the log-sum-exp reduction).
    public var captureLogprobs: Bool
    /// How many alternatives to record per token.
    public var topLogprobs: Int
    /// Seed for the per-token uniform draw.
    public var seed: UInt64

    public init(
        temperature: Float = 0, topP: Float = 1, topK: Int = 0,
        minP: Float = 0, presencePenalty: Float = 0, repetitionPenalty: Float = 1,
        frequencyPenalty: Float = 0, logitBias: [Int: Float] = [:],
        captureLogprobs: Bool = false, topLogprobs: Int = 0, seed: UInt64 = 0
    ) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.minP = minP
        self.presencePenalty = presencePenalty
        self.repetitionPenalty = repetitionPenalty
        self.frequencyPenalty = frequencyPenalty
        self.logitBias = logitBias
        self.captureLogprobs = captureLogprobs
        self.topLogprobs = topLogprobs
        self.seed = seed
    }

    public static let greedy = SamplingConfiguration()

    /// Penalties make the decision non-trivial even at temperature 0, so they
    /// keep the sampler on; with the card defaults this is exactly the old
    /// argmax path.
    public var appliesPenalties: Bool {
        presencePenalty != 0 || repetitionPenalty != 1 || frequencyPenalty != 0
            || !logitBias.isEmpty
    }

    public var isGreedy: Bool {
        !(temperature > 0) && minP <= 0 && !appliesPenalties
    }

    /// Candidates each rank contributes to the all-gather (`<= maxCandidates` = 64).
    /// Note: distributed `topK` across 4 vocabulary shards is exact up to `maxCandidates` (`64`),
    /// and merges up to `4 * maxCandidates` (`256`) gathered candidates when `topK > 64`.
    public var effectiveLocalTopK: Int {
        let requested = topK > 0 ? topK : Self.defaultCandidates
        return min(max(requested, 1), Self.maxCandidates)
    }

    public var exceedsGuaranteedExactDistributedTopK: Bool {
        topK > Self.maxCandidates
    }

    /// The all-gather payload is `4 ranks × k × 8 B`; keep it bounded.
    public static let maxCandidates = 64
    public static let defaultCandidates = 20
}

public struct SamplingCandidate: Equatable, Sendable {
    public var logit: Float
    public var token: UInt32

    public init(logit: Float, token: UInt32) {
        self.logit = logit
        self.token = token
    }
}

public enum TokenSampler {
    /// CTRL-style multiplicative and OpenAI-style additive penalty for one logit.
    public static func penalize(
        _ logit: Float, seen: Bool, configuration: SamplingConfiguration,
        occurrences: Int = 0, token: Int? = nil
    ) -> Float {
        var value = logit
        if seen {
            if configuration.repetitionPenalty != 1 {
                let r = configuration.repetitionPenalty
                value = value > 0 ? value / r : value * r
            }
            if configuration.presencePenalty != 0 {
                value -= configuration.presencePenalty
            }
            if configuration.frequencyPenalty != 0 {
                value -= configuration.frequencyPenalty * Float(occurrences)
            }
        }
        if let token, let bias = configuration.logitBias[token] {
            value += bias
        }
        return value
    }

    /// The `k` largest logits of one rank's shard, with absolute token ids.
    ///
    /// Bounded insertion: the shard is ~62 K logits and `k` is at most 64, so
    /// this is one pass plus a short insert.
    public static func localTopK(
        logits: UnsafePointer<Float>, count: Int, idOffset: Int, k: Int
    ) -> [SamplingCandidate] {
        guard count > 0, k > 0 else { return [] }
        let cap = min(k, count)
        var best: [SamplingCandidate] = []
        best.reserveCapacity(cap)
        var threshold = -Float.infinity
        for index in 0..<count {
            let logit = logits[index]
            if best.count == cap {
                // Fast reject for 99.9% of shard vocabulary: NaN and `<= threshold` both evaluate false!
                guard logit > threshold && logit != .infinity else { continue }
            } else {
                guard logit.isFinite else { continue }
            }
            let candidate = SamplingCandidate(logit: logit, token: UInt32(idOffset + index))
            var insertAt = best.count
            while insertAt > 0, best[insertAt - 1].logit < logit {
                insertAt -= 1
            }
            if best.count < cap {
                best.insert(candidate, at: insertAt)
            } else if insertAt < cap {
                for shift in stride(from: cap - 1, through: insertAt + 1, by: -1) {
                    best[shift] = best[shift - 1]
                }
                best[insertAt] = candidate
            }
            if best.count == cap {
                threshold = best[cap - 1].logit
            }
        }
        return best
    }

    /// Merge per-rank candidates into the global top-k, deterministically.
    public static func merge(
        _ candidates: [SamplingCandidate], k: Int
    ) -> [SamplingCandidate] {
        let sorted = candidates.sorted {
            $0.logit == $1.logit ? $0.token < $1.token : $0.logit > $1.logit
        }
        guard k > 0, sorted.count > k else { return sorted }
        return Array(sorted.prefix(k))
    }

    /// Pick one token. `draw` is a per-token counter so a seeded request is
    /// reproducible and every rank agrees.
    public static func pick(
        _ candidates: [SamplingCandidate],
        configuration: SamplingConfiguration,
        draw: UInt64
    ) -> SamplingCandidate? {
        let finite = candidates.filter { $0.logit.isFinite }
        guard !finite.isEmpty else { return nil }
        let ordered = merge(finite, k: configuration.topK > 0 ? configuration.topK : finite.count)
        guard let first = ordered.first else { return nil }
        if !(configuration.temperature > 0) || configuration.isGreedy || ordered.count == 1 {
            return first
        }
        let temperature = Double(configuration.temperature)
        let maxLogit = Double(first.logit)
        var weights = ordered.map { exp((Double($0.logit) - maxLogit) / temperature) }
        let total = weights.reduce(0, +)
        guard total.isFinite, total > 0 else { return first }
        weights = weights.map { $0 / total }

        // Nucleus: keep the shortest prefix whose mass reaches `topP`.
        let topP = Double(min(max(configuration.topP, 0), 1))
        var kept = 0
        var cumulative = 0.0
        for weight in weights {
            cumulative += weight
            kept += 1
            if cumulative >= topP { break }
        }
        let prefixCount = max(kept, 1)
        var candidatesPool = Array(ordered.prefix(prefixCount))
        var pool = Array(weights.prefix(prefixCount))
        var poolTotal = pool.reduce(0, +)
        guard poolTotal.isFinite, poolTotal > 0 else { return first }
        pool = pool.map { $0 / poolTotal }

        // min-p: drop everything below `min_p × the peak`, keeping at least one.
        if configuration.minP > 0, let peak = pool.max() {
            let floor = Double(configuration.minP) * peak
            let keptIndices = pool.indices.filter { pool[$0] >= floor }
            if keptIndices.isEmpty == false, keptIndices.count < pool.count {
                candidatesPool = keptIndices.map { candidatesPool[$0] }
                pool = keptIndices.map { pool[$0] }
                poolTotal = pool.reduce(0, +)
                guard poolTotal.isFinite, poolTotal > 0 else { return first }
                pool = pool.map { $0 / poolTotal }
            }
        }

        let uniform = Self.uniform(seed: configuration.seed, draw: draw)
        var threshold = uniform
        for (index, weight) in pool.enumerated() {
            threshold -= weight
            if threshold < 0 { return candidatesPool[index] }
        }
        return candidatesPool[pool.count - 1]
    }

    /// SplitMix64 → `[0, 1)`. Stateless in `draw`, so a seeded request is
    /// reproducible and all ranks compute the same value.
    public static func uniform(seed: UInt64, draw: UInt64) -> Double {
        var z = seed &+ 0x9E37_79B9_7F4A_7C15 &* (draw &+ 1)
        z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
        z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
        z = z ^ (z >> 31)
        return Double(z >> 11) * (1.0 / 9_007_199_254_740_992.0)
    }
}
