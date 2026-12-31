import Foundation

public enum UnshardedOperatorError: Error, Equatable, Sendable {
    case invalidShape(String)
    case missingTensor(String)
}

struct UnshardedHCReadOutput {
    let input: [Float]
    let normalized: [Float]
}

struct UnshardedGDNOutput {
    let convolution: [Float]
    let recurrenceOutput: [Float]
    let output: [Float]
    let decay: [Float]
    let beta: [Float]
}

struct UnshardedQSAOutput {
    let output: [Float]
    let normalizedKeys: [Float]
    let scores: [Float]
    let selections: [Int]
}

struct UnshardedPLEOutput {
    let residual: [Float16]
    let gated: [Float]
    let normalized: [Float]
    let convolution: [Float]
}

enum UnshardedOperators {
    static func hcRead(
        residual: [Float16], norm: [Float], hiddenDim: Int, streams: Int, lowRank: Int,
        down: ([Float]) throws -> [Float], up: ([Float]) throws -> [Float]
    ) throws -> UnshardedHCReadOutput {
        let wide = hiddenDim * streams
        guard residual.count == wide, norm.count == wide, hiddenDim > 0, streams > 0, lowRank > 0 else {
            throw UnshardedOperatorError.invalidShape("HC read")
        }
        let normalized = groupedNorm(residual.map(Float.init), weight: norm, dim: hiddenDim, streams: streams)
        let low = try down(normalized)
        guard low.count == lowRank else { throw UnshardedOperatorError.invalidShape("HC down") }
        let activated = low.map { value -> Float in
            let scaled = value / Float(streams)
            return Float(Float16(scaled / (1 + exp(-scaled))))
        }
        let mixed = try up(activated)
        guard mixed.count == wide else { throw UnshardedOperatorError.invalidShape("HC up") }
        var input = [Float](repeating: 0, count: hiddenDim)
        for stream in 0..<streams {
            for column in 0..<hiddenDim {
                let index = stream * hiddenDim + column
                let gate = Float(Float16(1 / (1 + exp(-mixed[index]))))
                input[column] += gate * normalized[index] / Float(streams)
            }
        }
        return UnshardedHCReadOutput(input: input.map { Float(Float16($0)) }, normalized: normalized)
    }

    static func hcWrite(
        residual: [Float16], normalized: [Float], blockOutput: [Float], hiddenDim: Int, streams: Int,
        inject: ([Float]) throws -> [Float]
    ) throws -> [Float16] {
        let wide = hiddenDim * streams
        guard residual.count == wide, normalized.count == wide, blockOutput.count == hiddenDim else {
            throw UnshardedOperatorError.invalidShape("HC write")
        }
        let projection = try inject(normalized)
        guard projection.count == streams else { throw UnshardedOperatorError.invalidShape("HC inject") }
        var output = residual
        for stream in 0..<streams {
            let gate = Float(Float16(2 / (1 + exp(-projection[stream] / Float(streams)))))
            for column in 0..<hiddenDim {
                let index = stream * hiddenDim + column
                output[index] = Float16(Float(residual[index]) + blockOutput[column] * gate)
            }
        }
        return output
    }

    static func groupedNorm(_ input: [Float], weight: [Float], dim: Int, streams: Int) -> [Float] {
        precondition(input.count == dim * streams && weight.count == input.count)
        var output = [Float](repeating: 0, count: input.count)
        for stream in 0..<streams {
            let base = stream * dim
            var sum: Float = 0
            for column in 0..<dim {
                let value = input[base + column]
                sum += value * value
            }
            let scale = 1 / sqrt(sum / Float(dim) + 1e-6)
            for column in 0..<dim {
                let index = base + column
                output[index] = Float(Float16(input[index] * scale * weight[index]))
            }
        }
        return output
    }

    static func bf16(_ data: Data, at offset: Int) -> Float {
        let bits = UInt16(data[offset]) | UInt16(data[offset + 1]) << 8
        return Float(bitPattern: UInt32(bits) << 16)
    }
}
