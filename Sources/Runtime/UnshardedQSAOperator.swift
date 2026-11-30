import Foundation

extension UnshardedOperators {
    static func qsa(
        queryGate: [Float], keys: [Float], values: [Float], indexQuery: [Float], indexKey: [Float],
        queryNorm: [Float], keyNorm: [Float], indexQueryNorm: [Float], indexKeyNorm: [Float],
        layer: Int, position: Int, state: UnshardedSessionState, geometry: Qwen38Geometry
    ) throws -> UnshardedQSAOutput {
        let qh = geometry.qsaHeads, kvh = geometry.qsaKVHeads, dim = geometry.qsaHeadDim
        let ih = geometry.indexerHeads, idim = geometry.indexerHeadDim
        guard queryGate.count == qh * 2 * dim, keys.count == kvh * dim, values.count == keys.count,
              indexQuery.count == ih * idim, indexKey.count == idim,
              queryNorm.count == dim, keyNorm.count == dim,
              indexQueryNorm.count == idim, indexKeyNorm.count == idim,
              position >= 0
        else { throw UnshardedOperatorError.invalidShape("QSA layer \(layer)") }
        let queryGate = queryGate.map { Float(Float16($0)) }
        let values = values.map { Float(Float16($0)) }
        let indexQuery = indexQuery.map { Float(Float16($0)) }
        let indexKey = indexKey.map { Float(Float16($0)) }
        var queries = queryGate
        for head in 0..<qh {
            normalizeRoPE(
                &queries, base: head * 2 * dim, dim: dim, rotary: geometry.qsaRotaryDim,
                weight: queryNorm, position: position, theta: geometry.ropeTheta
            )
        }
        var currentKeys = keys.map { Float(Float16($0)) }
        for head in 0..<kvh {
            normalizeRoPE(
                &currentKeys, base: head * dim, dim: dim, rotary: geometry.qsaRotaryDim,
                weight: keyNorm, position: position, theta: geometry.ropeTheta
            )
        }
        try state.appendQSA(layer: layer, keys: currentKeys, values: values, indexerKeys: indexKey)
        let cache = state.qsa(layer: layer)
        var indexQueries = indexQuery
        for head in 0..<ih {
            normalizeRoPE(
                &indexQueries, base: head * idim, dim: idim, rotary: idim,
                weight: indexQueryNorm, position: position, theta: geometry.ropeTheta
            )
        }
        let pooled = cache.pooledIndexerKeys + (cache.rawCurrentBlock.isEmpty ? [] : [mean(cache.rawCurrentBlock, dim: idim)])
        var scores = [Float](repeating: 0, count: pooled.count)
        for block in pooled.indices {
            var key = pooled[block].map(Float.init)
            normalizeRoPE(
                &key, base: 0, dim: idim, rotary: idim, weight: indexKeyNorm,
                position: block * geometry.indexerCompressRatio, theta: geometry.ropeTheta
            )
            var score: Float = 0
            for head in 0..<ih {
                var dot: Float = 0
                for column in 0..<idim { dot += indexQueries[head * idim + column] * key[column] }
                score += max(0, dot)
            }
            scores[block] = score
        }
        let visible = position + 1
        guard visible == cache.keys.count / (kvh * dim), scores.count == (visible + 3) / 4 else {
            throw UnshardedOperatorError.invalidShape("QSA history layer \(layer)")
        }
        let selections = select(scores: scores, visible: visible, geometry: geometry)
        var output = [Float](repeating: 0, count: qh * dim)
        for head in 0..<qh {
            let kvHead = head * kvh / qh
            let queryBase = head * 2 * dim
            var logits = [Float](repeating: 0, count: selections.count)
            for (slot, cell) in selections.enumerated() {
                var dot: Float = 0
                for column in 0..<dim {
                    let key = Float(cache.keys[(cell * kvh + kvHead) * dim + column])
                    dot += queries[queryBase + column] * key
                }
                logits[slot] = dot / sqrt(Float(dim))
            }
            let maximum = logits.max() ?? 0
            let weights = logits.map { exp($0 - maximum) }
            let denominator = weights.reduce(0, +)
            for column in 0..<dim {
                var attention: Float = 0
                for (slot, cell) in selections.enumerated() {
                    let value = Float(cache.values[(cell * kvh + kvHead) * dim + column])
                    attention += weights[slot] / denominator * value
                }
                let gate = 1 / (1 + exp(-queryGate[queryBase + dim + column]))
                output[head * dim + column] = Float(Float16(attention * gate))
            }
        }
        return UnshardedQSAOutput(output: output, normalizedKeys: currentKeys, scores: scores, selections: selections)
    }

    private static func normalizeRoPE(
        _ values: inout [Float], base: Int, dim: Int, rotary: Int,
        weight: [Float], position: Int, theta: Double
    ) {
        var sum: Float = 0
        for column in 0..<dim {
            let value = values[base + column]
            sum += value * value
        }
        let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
        for column in 0..<dim {
            values[base + column] = Float(Float16(values[base + column] * scale * weight[column]))
        }
        for pair in 0..<(rotary / 2) {
            let angle = Float(position) * Float(pow(theta, -2.0 * Double(pair) / Double(rotary)))
            let cosine = cos(angle), sine = sin(angle)
            let lower = values[base + pair], upper = values[base + rotary / 2 + pair]
            values[base + pair] = Float(Float16(lower * cosine - upper * sine))
            values[base + rotary / 2 + pair] = Float(Float16(lower * sine + upper * cosine))
        }
    }

    private static func mean(_ rows: [[Float16]], dim: Int) -> [Float16] {
        (0..<dim).map { column in
            Float16(rows.reduce(Float(0)) { $0 + Float($1[column]) } / Float(rows.count))
        }
    }

    static func select(scores: [Float], visible: Int, geometry: Qwen38Geometry) -> [Int] {
        let width = geometry.indexerBudget + geometry.indexerCompressRatio - 1
        guard visible > width else { return Array(0..<visible) }
        let ratio = geometry.indexerCompressRatio
        let complete = visible / ratio * ratio
        var keep = [Bool](repeating: false, count: visible)
        for cell in complete..<visible { keep[cell] = true }
        var remaining = width - (visible - complete)
        let ranked = scores.prefix(complete / ratio).indices.sorted {
            if scores[$0] != scores[$1] { return scores[$0] > scores[$1] }
            return $0 < $1
        }
        for block in ranked where remaining > 0 {
            let take = min(ratio, remaining)
            for offset in 0..<take { keep[block * ratio + offset] = true }
            remaining -= take
        }
        return keep.indices.filter { keep[$0] }
    }
}
