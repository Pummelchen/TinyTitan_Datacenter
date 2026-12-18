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
}
