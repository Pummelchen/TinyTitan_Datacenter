import Foundation

struct UnshardedRoutedExpertResult {
    let contribution: [Float]
    let gate: [Float]
    let up: [Float]
    let activations: [Float]
}

extension UnshardedOperators {
    static func routedExpert(
        input: [Float], expert: UnshardedRawExpert, route: UnshardedRoute, geometry: Qwen38Geometry
    ) throws -> [Float] {
        try routedExpertDetailed(
            input: input, expert: expert, route: route, geometry: geometry
        ).contribution
    }

    static func routedExpertDetailed(
        input: [Float], expert: UnshardedRawExpert, route: UnshardedRoute, geometry: Qwen38Geometry
    ) throws -> UnshardedRoutedExpertResult {
        let input = input.map { Float(Float16($0)) }
        guard input.count == geometry.hiddenDim, route.expertID == expert.expert else {
            throw UnshardedOperatorError.invalidShape("routed expert input or identity")
        }
        let gate = try q4GEMV(
            tensors: expert.tensors, stem: "gate", rows: geometry.expertIntermediate,
            columns: geometry.hiddenDim, input: input, roundOutput: false
        )
        let up = try q4GEMV(
            tensors: expert.tensors, stem: "up", rows: geometry.expertIntermediate,
            columns: geometry.hiddenDim, input: input, roundOutput: false
        )
        let hidden = gate.indices.map { Float(Float16(gate[$0] / (1 + exp(-gate[$0])) * up[$0])) }
        let down = try q4GEMV(
            tensors: expert.tensors, stem: "down", rows: geometry.hiddenDim,
            columns: geometry.expertIntermediate, input: hidden, roundOutput: false
        )
        return UnshardedRoutedExpertResult(
            contribution: down.map { $0 * route.weight }, gate: gate, up: up, activations: hidden)
    }

    private static func q4GEMV(
        tensors: [String: Data], stem: String, rows: Int, columns: Int, input: [Float], roundOutput: Bool
    ) throws -> [Float] {
        guard input.count == columns, columns.isMultiple(of: 64),
            let weights = tensors[stem], let scales = tensors["\(stem)_scales"],
            let biases = tensors["\(stem)_biases"]
        else { throw UnshardedOperatorError.missingTensor(stem) }
        let groups = columns / 64
        guard weights.count == rows * columns / 2,
            scales.count == rows * groups * 2, biases.count == scales.count
        else { throw UnshardedOperatorError.invalidShape("Q4 \(stem)") }
        var output = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            var total: Float = 0
            for group in 0..<groups {
                let affine = (row * groups + group) * 2
                let scale = bf16(scales, at: affine), bias = bf16(biases, at: affine)
                if scale == 0 && bias == 0 { continue }
                for lane in 0..<64 {
                    let column = group * 64 + lane
                    let byte = weights[(row * columns + column) / 2]
                    let code = column.isMultiple(of: 2) ? byte & 0x0F : byte >> 4
                    total += (Float(code) * scale + bias) * input[column]
                }
            }
            output[row] = roundOutput ? Float(Float16(total)) : total
        }
        return output
    }
}
