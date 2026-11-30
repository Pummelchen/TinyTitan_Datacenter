import Foundation

public enum UnshardedMathError: Error, Equatable, Sendable {
    case invalidShape
    case nonFiniteInput
    case nonFiniteLogits
}

public struct UnshardedRoute: Equatable, Codable, Sendable {
    public let expertID: Int
    public let weight: Float

    public init(expertID: Int, weight: Float) {
        self.expertID = expertID
        self.weight = weight
    }
}

public enum UnshardedMath {
    public static func route(logits: [Float], topK: Int = 10) throws -> [UnshardedRoute] {
        guard logits.count >= topK, topK > 0 else { throw UnshardedMathError.invalidShape }
        guard logits.allSatisfy(\.isFinite) else { throw UnshardedMathError.nonFiniteInput }
        let selected = logits.indices.sorted {
            if logits[$0] != logits[$1] { return logits[$0] > logits[$1] }
            return $0 < $1
        }.prefix(topK)
        var maximum = logits[selected[selected.startIndex]]
        for index in selected.dropFirst() { maximum = max(maximum, logits[index]) }
        var denominator: Float = 0
        var weights: [Float] = []
        for index in selected {
            let weight = exp(logits[index] - maximum)
            weights.append(weight)
            denominator += weight
        }
        guard denominator.isFinite, denominator > 0 else { throw UnshardedMathError.nonFiniteLogits }
        return zip(selected, weights).map {
            UnshardedRoute(expertID: $0, weight: Float(Float16($1 / denominator)))
        }
    }

    public static func greedyArgmax(_ logits: [Float]) throws -> Int {
        guard !logits.isEmpty else { throw UnshardedMathError.invalidShape }
        guard logits.allSatisfy({ !$0.isNaN }) else { throw UnshardedMathError.nonFiniteInput }
        var best = 0
        for index in logits.indices.dropFirst() where logits[index] > logits[best] { best = index }
        return best
    }

    public static func addShared(routed: [Float], shared: [Float], gateLogit: Float) -> [Float] {
        precondition(routed.count == shared.count)
        let gate = 1 / (1 + exp(-gateLogit))
        return routed.indices.map { Float(Float16(routed[$0] + shared[$0] * gate)) }
    }
}
