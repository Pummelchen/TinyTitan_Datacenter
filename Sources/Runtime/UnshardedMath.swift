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

    static func q8GEMVRaw(tiles: Data, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        try q8GEMV(tiles: tiles, rows: rows, columns: columns, input: input, roundOutput: false)
    }

    static func q8GEMV(tiles: Data, rows: Int, columns: Int, input: [Float]) throws -> [Float] {
        try q8GEMV(tiles: tiles, rows: rows, columns: columns, input: input, roundOutput: true)
    }

    private static func q8GEMV(
        tiles: Data, rows: Int, columns: Int, input: [Float], roundOutput: Bool
    ) throws -> [Float] {
        let groups = columns / 64
        guard rows >= 0, columns > 0, columns % 64 == 0, input.count == columns,
              tiles.count == rows * groups * 68
        else { throw UnshardedMathError.invalidShape }
        let rounded = input.map { Float(Float16($0)) }
        return try (0..<rows).map { row in
            var lanes = [Float](repeating: 0, count: 32)
            for group in 0..<groups {
                let base = (row * groups + group) * 68
                let scale = try bf16(tiles, at: base + 64)
                let bias = try bf16(tiles, at: base + 66)
                if scale == 0 && bias == 0 { continue }
                for lane in 0..<32 {
                    let column = group * 64 + lane * 2
                    let x0 = rounded[column], x1 = rounded[column + 1]
                    let dot = Float(tiles[base + lane * 2]) * x0
                        + Float(tiles[base + lane * 2 + 1]) * x1
                    lanes[lane] = fma(bias, x0 + x1, fma(scale, dot, lanes[lane]))
                }
            }
            var stride = 16
            while stride > 0 {
                for lane in 0..<stride { lanes[lane] += lanes[lane + stride] }
                stride /= 2
            }
            return roundOutput ? Float(Float16(lanes[0])) : lanes[0]
        }
    }

    private static func bf16(_ data: Data, at offset: Int) throws -> Float {
        guard offset >= 0, offset + 2 <= data.count else { throw UnshardedMathError.invalidShape }
        let bits = UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }

    public static func addShared(routed: [Float], shared: [Float], gateLogit: Float) -> [Float] {
        precondition(routed.count == shared.count)
        let gate = 1 / (1 + exp(-gateLogit))
        return routed.indices.map { Float(Float16(routed[$0] + shared[$0] * gate)) }
    }
}
