import Foundation

public enum Mistral5NanoSampler {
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
        logits: [Float], temperature: Float, topK: Int? = nil,
        topP: Float = 1, minP: Float = 0, seed: UInt64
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
        return indices.last!
    }
}

private struct SplitMix64 {
    var state: UInt64

    init(seed: UInt64) {
        state = seed
    }

    mutating func next() -> UInt64 {
        state &+= 0x9E37_79B9_7F4A_7C15
        var value = state
        value = (value ^ (value >> 30)) &* 0xBF58_476D_1CE4_E5B9
        value = (value ^ (value >> 27)) &* 0x94D0_49BB_1331_11EB
        return value ^ (value >> 31)
    }

    mutating func nextUnit() -> Double {
        Double(next() >> 11) * 0x1.0p-53
    }
}
