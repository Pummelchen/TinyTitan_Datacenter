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
        if topK <= 16 {
            return try logits.withUnsafeBufferPointer { buf in
                guard let base = buf.baseAddress else { throw UnshardedMathError.invalidShape }
                return try routeFromPointer(base, count: buf.count, topK: topK)
            }
        }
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

    public static func routeFromPointer(
        _ logits: UnsafePointer<Float>, count: Int, topK: Int = 10
    ) throws -> [UnshardedRoute] {
        guard count >= topK, topK > 0, topK <= 16 else { throw UnshardedMathError.invalidShape }
        var bestIdx = (0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0)
        var bestVal = (
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity
        )
        try withUnsafeMutablePointer(to: &bestIdx) { idxTuplePtr in
            try withUnsafeMutablePointer(to: &bestVal) { valTuplePtr in
                let idxPtr = UnsafeMutableRawPointer(idxTuplePtr).assumingMemoryBound(to: Int.self)
                let valPtr = UnsafeMutableRawPointer(valTuplePtr).assumingMemoryBound(to: Float.self)
                var filled = 0
                for i in 0..<count {
                    let v = logits[i]
                    guard v.isFinite else { throw UnshardedMathError.nonFiniteInput }
                    if filled < topK {
                        var pos = filled
                        while pos > 0 && v > valPtr[pos - 1] {
                            valPtr[pos] = valPtr[pos - 1]
                            idxPtr[pos] = idxPtr[pos - 1]
                            pos -= 1
                        }
                        valPtr[pos] = v
                        idxPtr[pos] = i
                        filled += 1
                    } else if v > valPtr[topK - 1] {
                        var pos = topK - 1
                        while pos > 0 && v > valPtr[pos - 1] {
                            valPtr[pos] = valPtr[pos - 1]
                            idxPtr[pos] = idxPtr[pos - 1]
                            pos -= 1
                        }
                        valPtr[pos] = v
                        idxPtr[pos] = i
                    }
                }
            }
        }
        return try withUnsafePointer(to: &bestIdx) { idxTuplePtr in
            try withUnsafePointer(to: &bestVal) { valTuplePtr in
                let idxPtr = UnsafeRawPointer(idxTuplePtr).assumingMemoryBound(to: Int.self)
                let valPtr = UnsafeRawPointer(valTuplePtr).assumingMemoryBound(to: Float.self)
                let maximum = valPtr[0]
                var denominator: Float = 0
                var expWeights = (
                    Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0),
                    Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0), Float(0)
                )
                return try withUnsafeMutablePointer(to: &expWeights) { wTuplePtr in
                    let wPtr = UnsafeMutableRawPointer(wTuplePtr).assumingMemoryBound(to: Float.self)
                    for k in 0..<topK {
                        let w = exp(valPtr[k] - maximum)
                        wPtr[k] = w
                        denominator += w
                    }
                    guard denominator.isFinite, denominator > 0 else { throw UnshardedMathError.nonFiniteLogits }
                    return [UnshardedRoute](unsafeUninitializedCapacity: topK) { out, outCount in
                        for k in 0..<topK {
                            out[k] = UnshardedRoute(
                                expertID: idxPtr[k],
                                weight: Float(Float16(wPtr[k] / denominator))
                            )
                        }
                        outCount = topK
                    }
                }
            }
        }
    }

    public static let maxTopExpertCandidates = 32

    /// Selects up to `topK` (`1...32`) finite top expert IDs in descending logit order without heap allocation.
    /// Preconditions: `topK <= maxTopExpertCandidates` (`32`).
    public static func topExpertIDsFromPointer(
        _ logits: UnsafePointer<Float>, count: Int, topK: Int, into out: inout [Int]
    ) {
        precondition(
            topK <= Self.maxTopExpertCandidates,
            "topExpertIDsFromPointer supports topK <= \(Self.maxTopExpertCandidates), got \(topK)"
        )
        out.removeAll(keepingCapacity: true)
        let k = min(max(0, topK), min(Self.maxTopExpertCandidates, count))
        guard k > 0 else { return }
        var bestIdx = (
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0
        )
        var bestVal = (
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity,
            -Float.infinity, -Float.infinity, -Float.infinity, -Float.infinity
        )
        var filled = 0
        withUnsafeMutablePointer(to: &bestIdx) { idxTuplePtr in
            withUnsafeMutablePointer(to: &bestVal) { valTuplePtr in
                let idxPtr = UnsafeMutableRawPointer(idxTuplePtr).assumingMemoryBound(to: Int.self)
                let valPtr = UnsafeMutableRawPointer(valTuplePtr).assumingMemoryBound(to: Float.self)
                for i in 0..<count {
                    let v = logits[i]
                    if !v.isFinite { continue }
                    if filled < k {
                        var pos = filled
                        while pos > 0 && v > valPtr[pos - 1] {
                            valPtr[pos] = valPtr[pos - 1]
                            idxPtr[pos] = idxPtr[pos - 1]
                            pos -= 1
                        }
                        valPtr[pos] = v
                        idxPtr[pos] = i
                        filled += 1
                    } else if v > valPtr[k - 1] {
                        var pos = k - 1
                        while pos > 0 && v > valPtr[pos - 1] {
                            valPtr[pos] = valPtr[pos - 1]
                            idxPtr[pos] = idxPtr[pos - 1]
                            pos -= 1
                        }
                        valPtr[pos] = v
                        idxPtr[pos] = i
                    }
                }
            }
        }
        withUnsafePointer(to: &bestIdx) { idxTuplePtr in
            let idxPtr = UnsafeRawPointer(idxTuplePtr).assumingMemoryBound(to: Int.self)
            for j in 0..<filled {
                out.append(idxPtr[j])
            }
        }
    }

    public static func greedyArgmax(_ logits: [Float]) throws -> Int {
        guard !logits.isEmpty else { throw UnshardedMathError.invalidShape }
        guard logits.allSatisfy({ !$0.isNaN && $0 != .infinity }) else {
            throw UnshardedMathError.nonFiniteInput
        }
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
                    let dot =
                        Float(tiles[base + lane * 2]) * x0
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
