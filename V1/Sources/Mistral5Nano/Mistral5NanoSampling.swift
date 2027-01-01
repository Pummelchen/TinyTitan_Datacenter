import Foundation

/// Canonical Mistral 5 Nano (NemoChonk) serving policy.
///
/// Mistral jointly pretrained and RL-tuned Nano around temperature 1.0,
/// top_p 1.0 and min_p 0.005 at every reasoning effort level.  Keep
/// top_p = 1.0 and top_k disabled so min_p alone trims the noisy tail, and
/// keep presence/repetition/frequency penalties off so valid SIMD/ASM
/// register names, loop unrolling and repetitive SQL identifiers are not
/// penalised into bugs.  Default reasoning effort remains `low`. The only
/// supported Mistral 5 Nano modes are the native `low` / `high` / `max` ladder;
/// `high` is for adversarial audits and `max` is the deepest mode.
public enum Mistral5NanoSamplingPolicy {
    public static let temperature: Float = 1.0
    public static let topP: Float = 1.0
    public static let topK: Int? = nil
    public static let minP: Float = 0.005
    public static let repetitionPenalty: Float = 1.0
    public static let presencePenalty: Float = 0.0
    public static let frequencyPenalty: Float = 0.0
    public static let defaultReasoningEffort = "low"
    public static let auditReasoningEffort = "high"
    public static let maxReasoningEffort = "max"
    /// Supported and advertised native modes for the URL API.
    public static let canonicalReasoningEfforts = ["low", "high", "max"]
    public static let supportedReasoningEfforts = ["low", "high", "max"]
}

public enum Mistral5NanoSampler {
    /// Apply a vocabulary-wide grammar bitmask to logits. `tokenOffset` is the
    /// global token ID of `logits[0]` (nonzero for a rank-local logit shard).
    public static func applyMask(
        _ maskWords: [UInt32], to logits: inout [Float], tokenOffset: Int = 0
    ) {
        for index in logits.indices {
            let token = tokenOffset + index
            let wordIndex = token >> 5
            let allowed =
                wordIndex < maskWords.count
                && (maskWords[wordIndex] & (UInt32(1) << UInt32(token & 31))) != 0
            if !allowed { logits[index] = -.infinity }
        }
    }

    /// Compute the chosen token's log probability and optional top alternatives
    /// from a full-vocabulary logit vector. Returns nil when the chosen token
    /// has no finite logit.
    public static func logprobs(
        logits: [Float], for token: Int, topK: Int
    ) -> (logprob: Double, top: [(token: Int, logprob: Double)])? {
        guard logits.indices.contains(token), logits[token].isFinite else {
            return nil
        }
        var maximum = -Float.infinity
        for value in logits where value.isFinite && value > maximum {
            maximum = value
        }
        guard maximum.isFinite else { return nil }
        var sum = 0.0
        for value in logits where value.isFinite {
            sum += exp(Double(value - maximum))
        }
        guard sum.isFinite, sum > 0 else { return nil }
        let denominator = Double(maximum) + log(sum)
        let chosen = Double(logits[token]) - denominator
        var top: [(token: Int, logprob: Double)] = []
        if topK > 0 {
            var indexed: [(token: Int, value: Float)] = []
            indexed.reserveCapacity(logits.count)
            for (index, value) in logits.enumerated() where value.isFinite {
                indexed.append((index, value))
            }
            indexed.sort { lhs, rhs in
                if lhs.value != rhs.value { return lhs.value > rhs.value }
                return lhs.token < rhs.token
            }
            let limit = min(topK, indexed.count)
            top = indexed[0..<limit].map { entry in
                (entry.token, Double(entry.value) - denominator)
            }
        }
        return (chosen, top)
    }
    /// Deterministic greedy argmax. NaN is treated as negative infinity and
    /// equal logits choose the lower token id.
    public static func greedy(logits: [Float]) throws -> Int {
        guard !logits.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer("sampling requires nonempty logits")
        }
        var bestIndex = 0
        var bestValue = logits[0].isNaN ? -Float.infinity : logits[0]
        for index in 1..<logits.count {
            let value = logits[index].isNaN ? -Float.infinity : logits[index]
            if value > bestValue {
                bestValue = value
                bestIndex = index
            }
        }
        guard bestValue.isFinite else {
            throw Mistral5NanoMetalError.invalidBuffer("sampling found no finite logits")
        }
        return bestIndex
    }

    public static func sample(
        logits: [Float], temperature: Float, topK: Int? = Mistral5NanoSamplingPolicy.topK,
        topP: Float = Mistral5NanoSamplingPolicy.topP,
        minP: Float = Mistral5NanoSamplingPolicy.minP, seed: UInt64
    ) throws -> Int {
        guard !logits.isEmpty, temperature.isFinite, temperature >= 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "temperature must be finite and nonnegative")
        }
        if temperature == 0 {
            return try greedy(logits: logits)
        }
        if let topK, topK <= 0 {
            throw Mistral5NanoMetalError.invalidBuffer(
                "top-k sampling requires a positive budget")
        }
        guard topP.isFinite, topP > 0, topP <= 1 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "top-p sampling requires a threshold in (0, 1]")
        }
        guard minP.isFinite, minP >= 0, minP <= 1 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "min-p sampling requires a threshold in [0, 1]")
        }
        let values = logits.map { $0.isNaN ? -Float.infinity : $0 }
        // Fixed serving uses top_p=1, top_k=nil and min_p>0. In that case the
        // min-p filter is a logit threshold against the maximum; avoid the
        // full-vocabulary exp and its temporary arrays, which are otherwise
        // paid on every decode token. The arithmetic for retained elements
        // is unchanged and the order is retained.
        if topK == nil, topP == 1, minP > 0 {
            var maximum = -Float.infinity
            for value in values where value.isFinite && value > maximum {
                maximum = value
            }
            guard maximum.isFinite else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sampling found no finite logits")
            }
            let logMinP = log(Double(minP))
            let cutoff = Double(maximum)
                + Double(temperature) * logMinP - 1e-4
            let threshold = Float(minP)
            var keptIndices: [Int] = []
            var keptWeights: [Float] = []
            keptIndices.reserveCapacity(256)
            keptWeights.reserveCapacity(256)
            var total: Double = 0
            for index in values.indices {
                let value = values[index]
                guard value.isFinite, Double(value) >= cutoff else { continue }
                let weight = Float(exp(
                    Double((value - maximum) / temperature)))
                guard weight >= threshold else { continue }
                keptIndices.append(index)
                keptWeights.append(weight)
                total += Double(weight)
            }
            guard total.isFinite, total > 0 else {
                throw Mistral5NanoMetalError.invalidBuffer(
                    "sampling produced an invalid probability total")
            }
            var rng = SplitMix64(seed: seed)
            var target = rng.nextUnit() * total
            for (position, index) in keptIndices.enumerated() {
                target -= Double(keptWeights[position])
                if target <= 0 { return index }
            }
            return keptIndices[keptIndices.count - 1]
        }
        var indices = Array(values.indices).filter { values[$0].isFinite }
        guard !indices.isEmpty else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sampling found no finite logits")
        }
        if topK != nil || topP < 1 {
            indices.sort { lhs, rhs in
                if values[lhs] != values[rhs] {
                    return values[lhs] > values[rhs]
                }
                return lhs < rhs
            }
        }
        if let topK {
            indices = Array(indices.prefix(topK))
        }
        let maximum = indices.map { values[$0] }.max() ?? -Float.infinity
        var weights: [Float] = []
        weights.reserveCapacity(indices.count)
        var total: Double = 0
        for index in indices {
            let weight = Float(exp(
                Double((values[index] - maximum) / temperature)))
            weights.append(weight)
            total += Double(weight)
        }
        guard total.isFinite, total > 0 else {
            throw Mistral5NanoMetalError.invalidBuffer(
                "sampling produced an invalid probability total")
        }
        if topP < 1 {
            var keptIndices: [Int] = []
            var keptWeights: [Float] = []
            var cumulative = 0.0
            for (position, index) in indices.enumerated() {
                keptIndices.append(index)
                keptWeights.append(weights[position])
                cumulative += Double(weights[position]) / total
                if cumulative >= Double(topP) { break }
            }
            indices = keptIndices
            weights = keptWeights
            total = weights.reduce(0.0) { $0 + Double($1) }
        }
        if minP > 0, let maxWeight = weights.max() {
            let threshold = maxWeight * minP
            var keptIndices: [Int] = []
            var keptWeights: [Float] = []
            for (position, index) in indices.enumerated()
                where weights[position] >= threshold
            {
                keptIndices.append(index)
                keptWeights.append(weights[position])
            }
            if !keptIndices.isEmpty {
                indices = keptIndices
                weights = keptWeights
                total = weights.reduce(0.0) { $0 + Double($1) }
            }
        }
        var rng = SplitMix64(seed: seed)
        var target = rng.nextUnit() * total
        for (position, index) in indices.enumerated() {
            target -= Double(weights[position])
            if target <= 0 {
                return index
            }
        }
        return indices[indices.count - 1]
    }
}

public struct NanoSplitMix64: Sendable {
    public var state: UInt64

    public init(seed: UInt64) {
        state = seed
    }

    public mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    public mutating func nextUnit() -> Double {
        Double(next() >> 11) * 0x1.0p-53
    }
}

private typealias SplitMix64 = NanoSplitMix64
