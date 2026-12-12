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
    /// Seed for the per-token uniform draw.
    public var seed: UInt64

    public init(temperature: Float = 0, topP: Float = 1, topK: Int = 0, seed: UInt64 = 0) {
        self.temperature = temperature
        self.topP = topP
        self.topK = topK
        self.seed = seed
    }

    public static let greedy = SamplingConfiguration()

    public var isGreedy: Bool { !(temperature > 0) }

    /// Candidates each rank contributes to the all-gather.
    public var effectiveLocalTopK: Int {
        let requested = topK > 0 ? topK : Self.defaultCandidates
        return min(max(requested, 1), Self.maxCandidates)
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
    /// The `k` largest logits of one rank's shard, with absolute token ids.
    ///
    /// Bounded insertion: the shard is ~62 K logits and `k` is at most 64, so
    /// this is one pass plus a short insert.
    public static func localTopK(
        logits: UnsafePointer<Float>, count: Int, idOffset: Int, k: Int
    ) -> [SamplingCandidate] {
        guard count > 0, k > 0 else { return [] }
        var best: [SamplingCandidate] = []
        best.reserveCapacity(min(k, count))
        for index in 0..<count {
            let logit = logits[index]
            guard logit.isFinite else { continue }
            let token = UInt32(idOffset + index)
            if best.count == k, let last = best.last, logit <= last.logit { continue }
            let candidate = SamplingCandidate(logit: logit, token: token)
            var insertAt = best.count
            while insertAt > 0, best[insertAt - 1].logit < logit {
                insertAt -= 1
            }
            best.insert(candidate, at: insertAt)
            if best.count > k { best.removeLast() }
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
        if configuration.isGreedy || ordered.count == 1 {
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
        var pool = Array(weights.prefix(max(kept, 1)))
        let poolTotal = pool.reduce(0, +)
        guard poolTotal.isFinite, poolTotal > 0 else { return first }
        pool = pool.map { $0 / poolTotal }

        let uniform = Self.uniform(seed: configuration.seed, draw: draw)
        var threshold = uniform
        for (index, weight) in pool.enumerated() {
            threshold -= weight
            if threshold < 0 { return ordered[index] }
        }
        return ordered[pool.count - 1]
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
