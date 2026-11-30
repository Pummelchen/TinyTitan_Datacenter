import Foundation

extension UnshardedOperators {
    static func ple(
        residual: [Float16], history: [[Float16]], key: [Float], value: [Float],
        normKey: [Float], normQuery: [Float], normConv: [Float], convolutionWeight: [Float],
        geometry: Qwen38Geometry
    ) throws -> UnshardedPLEOutput {
        let dim = geometry.hiddenDim, streams = geometry.hcStreams, wide = dim * streams
        guard residual.count == wide, key.count == wide, value.count == dim,
              normKey.count == wide, normQuery.count == wide, normConv.count == wide,
              convolutionWeight.count == wide * geometry.pleConvKernelSize,
              history.count == 9, history.allSatisfy({ $0.count == wide })
        else { throw UnshardedOperatorError.invalidShape("PLE") }
        let key = key.map { Float(Float16($0)) }
        let value = value.map { Float(Float16($0)) }
        let keyNormed = groupedNorm(key, weight: normKey, dim: dim, streams: streams)
        let queryNormed = groupedNorm(residual.map(Float.init), weight: normQuery, dim: dim, streams: streams)
        var gated = [Float](repeating: 0, count: wide)
        for stream in 0..<streams {
            var dot: Float = 0
            for column in 0..<dim {
                let index = stream * dim + column
                dot += keyNormed[index] * queryNormed[index]
            }
            let score = Float(Float16(dot / sqrt(Float(dim))))
            let root = sqrt(max(abs(score), 1e-6))
            let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
            for column in 0..<dim { gated[stream * dim + column] = Float(Float16(value[column] * gate)) }
        }
        let normalized = groupedNorm(gated, weight: normConv, dim: dim, streams: streams)
        var output = residual
        var convolution = [Float](repeating: 0, count: wide)
        for channel in 0..<wide {
            var value = convolutionWeight[channel * 4] * Float(history[0][channel])
            value += convolutionWeight[channel * 4 + 1] * Float(history[3][channel])
            value += convolutionWeight[channel * 4 + 2] * Float(history[6][channel])
            value += convolutionWeight[channel * 4 + 3] * normalized[channel]
            let activated = Float16(value / (1 + exp(-value)))
            convolution[channel] = Float(activated)
            let gatedAddition = Float16(Float(residual[channel]) + gated[channel])
            output[channel] = Float16(Float(gatedAddition) + Float(activated))
        }
        return UnshardedPLEOutput(residual: output, gated: gated, normalized: normalized, convolution: convolution)
    }
}
