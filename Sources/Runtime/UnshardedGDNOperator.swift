import Foundation

extension UnshardedOperators {
    static func gdn(
        qkv: [Float], z: [Float], a: [Float], b: [Float], convolutionWeight: [Float],
        aLog: [Float], dtBias: [Float], normWeight: [Float],
        state: UnshardedGDNState, geometry: Qwen38Geometry
    ) throws -> UnshardedGDNOutput {
        let qkv = qkv.map { Float(Float16($0)) }
        let z = z.map { Float(Float16($0)) }
        let a = a.map { Float(Float16($0)) }
        let b = b.map { Float(Float16($0)) }
        let hk = geometry.gdnKeyHeads, hv = geometry.gdnValueHeads
        let dk = geometry.gdnKeyDim, dv = geometry.gdnValueDim
        let channels = hk * dk * 2 + hv * dv
        guard qkv.count == channels, z.count == hv * dv, a.count == hv, b.count == hv,
              convolutionWeight.count == channels * geometry.gdnConvKernelSize,
              aLog.count == hv, dtBias.count == hv, normWeight.count == dv,
              state.convolution.count == channels * (geometry.gdnConvKernelSize - 1),
              state.recurrence.count == hv * dk * dv
        else { throw UnshardedOperatorError.invalidShape("GDN") }

        var convolved = [Float](repeating: 0, count: channels)
        for channel in 0..<channels {
            let stateBase = channel * 3, weightBase = channel * 4
            var value = Float(state.convolution[stateBase]) * convolutionWeight[weightBase]
            value += Float(state.convolution[stateBase + 1]) * convolutionWeight[weightBase + 1]
            value += Float(state.convolution[stateBase + 2]) * convolutionWeight[weightBase + 2]
            value += qkv[channel] * convolutionWeight[weightBase + 3]
            convolved[channel] = Float(Float16(value / (1 + exp(-value))))
            state.convolution[stateBase] = state.convolution[stateBase + 1]
            state.convolution[stateBase + 1] = state.convolution[stateBase + 2]
            state.convolution[stateBase + 2] = Float16(qkv[channel])
        }
        for head in 0..<hk {
            for query in [true, false] {
                let base = query ? head * dk : hk * dk + head * dk
                var sum: Float = 0
                for column in 0..<dk {
                    let value = convolved[base + column]
                    sum += value * value
                }
                let rms = 1 / sqrt(sum / Float(dk) + 1e-6)
                let deltaScale = query ? 1 / Float(dk) : 1 / sqrt(Float(dk))
                for column in 0..<dk {
                    convolved[base + column] = Float(Float16(convolved[base + column] * rms * deltaScale))
                }
            }
        }

        var readout = [Float](repeating: 0, count: hv * dv)
        var decays = [Float](repeating: 0, count: hv)
        var betas = [Float](repeating: 0, count: hv)
        for head in 0..<hv {
            let keyHead = head / (hv / hk)
            let qBase = keyHead * dk, kBase = hk * dk + keyHead * dk, vBase = 2 * hk * dk + head * dv
            let x = a[head] + dtBias[head]
            let softplus = x > 20 ? x : log(1 + exp(x))
            let decay = exp(-exp(aLog[head]) * softplus)
            let beta = 1 / (1 + exp(-b[head]))
            decays[head] = decay
            betas[head] = beta
            for valueColumn in 0..<dv {
                var prediction: Float = 0
                for keyColumn in 0..<dk {
                    let index = (head * dk + keyColumn) * dv + valueColumn
                    state.recurrence[index] *= decay
                    prediction += state.recurrence[index] * convolved[kBase + keyColumn]
                }
                let delta = (convolved[vBase + valueColumn] - prediction) * beta
                var output: Float = 0
                for keyColumn in 0..<dk {
                    let index = (head * dk + keyColumn) * dv + valueColumn
                    state.recurrence[index] += convolved[kBase + keyColumn] * delta
                    output += state.recurrence[index] * convolved[qBase + keyColumn]
                }
                readout[head * dv + valueColumn] = Float(Float16(output))
            }
        }
        var output = [Float](repeating: 0, count: hv * dv)
        for head in 0..<hv {
            var sum: Float = 0
            for column in 0..<dv {
                let value = readout[head * dv + column]
                sum += value * value
            }
            let scale = 1 / sqrt(sum / Float(dv) + 1e-6) / sqrt(Float(dv))
            for column in 0..<dv {
                let index = head * dv + column
                let value = readout[index] * scale * normWeight[column] / (1 + exp(-z[index]))
                output[index] = Float(Float16(value))
            }
        }
        return UnshardedGDNOutput(
            convolution: convolved, recurrenceOutput: readout, output: output, decay: decays, beta: betas
        )
    }
}
