import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoGDPAttentionTests: XCTestCase {
    func testGDPDecodeMatchesCPUReference() throws {
        let attention: Mistral5NanoGDPAttention
        do {
            attention = try Mistral5NanoGDPAttention()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }

        let wq = makeWeight(rows: 768, columns: 3072, seed: 1)
        let wk = makeWeight(rows: 2304, columns: 3072, seed: 2)
        let wv = makeWeight(rows: 1152, columns: 3072, seed: 3)
        let wo = makeWeight(rows: 3072, columns: 384, seed: 4)
        let woGate = makeWeight(rows: 384, columns: 3072, seed: 5)
        let qConv = makeWeight(rows: 768, columns: 4, seed: 6)
        let kConv = makeWeight(rows: 2304, columns: 4, seed: 7)
        let vConv = makeWeight(rows: 1152, columns: 4, seed: 8)
        let wBeta = makeWeight(rows: 18, columns: 3072, seed: 9)
        let wDecay = makeWeight(rows: 6, columns: 3072, seed: 10)
        let oNorm = makeWeight(rows: 1, columns: 384, seed: 11, base: 1.0)
        let aLog = bf16Values([-0.4, -0.1, 0.2, 0.5, -0.7, 0.3])
        let dtBias = bf16Values([0.2, -0.5, 0.1, 0.4, -0.2, 0.6])
        let weights = Mistral5NanoGDPAttentionWeights(
            wq: wq.data, wk: wk.data, wv: wv.data,
            wo: wo.data, woGate: woGate.data,
            qConv: qConv.data, kConv: kConv.data, vConv: vConv.data,
            wBeta: wBeta.data, wDecay: wDecay.data,
            aLog: aLog, dtBias: dtBias, oNorm: oNorm.data)
        let input = makeValues(
            count: 3072, multiplier: 29, modulus: 103, divisor: 51, offset: 51)
        let gpu = try attention.decode(input: input, weights: weights)
        var cpuState = CPUState()
        let cpu = cpuDecode(
            input: input, wq: wq, wk: wk, wv: wv, wo: wo, woGate: woGate,
            qConv: qConv, kConv: kConv, vConv: vConv,
            wBeta: wBeta, wDecay: wDecay, aLog: aLog, dtBias: dtBias,
            oNorm: oNorm, state: &cpuState)
        XCTAssertEqual(gpu.count, 3072)
        for index in 0..<3072 {
            XCTAssertEqual(
                gpu[index], cpu[index],
                accuracy: max(2e-4, abs(cpu[index]) * 3e-4),
                "output \(index)")
        }
    }

    func testGDPMultiTokenMatchesStatefulCPUReference() throws {
        let attention = try Mistral5NanoGDPAttention()
        let wq = makeWeight(rows: 768, columns: 3072, seed: 1)
        let wk = makeWeight(rows: 2304, columns: 3072, seed: 2)
        let wv = makeWeight(rows: 1152, columns: 3072, seed: 3)
        let wo = makeWeight(rows: 3072, columns: 384, seed: 4)
        let woGate = makeWeight(rows: 384, columns: 3072, seed: 5)
        let qConv = makeWeight(rows: 768, columns: 4, seed: 6)
        let kConv = makeWeight(rows: 2304, columns: 4, seed: 7)
        let vConv = makeWeight(rows: 1152, columns: 4, seed: 8)
        let wBeta = makeWeight(rows: 18, columns: 3072, seed: 9)
        let wDecay = makeWeight(rows: 6, columns: 3072, seed: 10)
        let oNorm = makeWeight(rows: 1, columns: 384, seed: 11, base: 1.0)
        let aLog = bf16Values([-0.4, -0.1, 0.2, 0.5, -0.7, 0.3])
        let dtBias = bf16Values([0.2, -0.5, 0.1, 0.4, -0.2, 0.6])
        let weights = Mistral5NanoGDPAttentionWeights(
            wq: wq.data, wk: wk.data, wv: wv.data,
            wo: wo.data, woGate: woGate.data,
            qConv: qConv.data, kConv: kConv.data, vConv: vConv.data,
            wBeta: wBeta.data, wDecay: wDecay.data,
            aLog: aLog, dtBias: dtBias, oNorm: oNorm.data)
        var cpuState = CPUState()
        for token in 0..<3 {
            let input = makeValues(
                count: 3072, multiplier: 29 + token * 2,
                modulus: 103, divisor: 51, offset: 51)
            let gpu = try attention.decode(input: input, weights: weights)
            let cpu = cpuDecode(
                input: input, wq: wq, wk: wk, wv: wv, wo: wo,
                woGate: woGate, qConv: qConv, kConv: kConv, vConv: vConv,
                wBeta: wBeta, wDecay: wDecay, aLog: aLog, dtBias: dtBias,
                oNorm: oNorm, state: &cpuState)
            for index in 0..<3072 {
                XCTAssertEqual(
                    gpu[index], cpu[index],
                    accuracy: max(2e-4, abs(cpu[index]) * 3e-4),
                    "token \(token) output \(index)")
            }
        }
    }

    private struct Weight {
        let data: Data
        let bits: [UInt16]
    }

    private struct CPUState {
        var qConv = [Float](repeating: 0, count: 768 * 3)
        var kConv = [Float](repeating: 0, count: 2304 * 3)
        var vConv = [Float](repeating: 0, count: 1152 * 3)
        var recurrent = [Float](repeating: 0, count: 6 * 128 * 64)
    }

    private func makeWeight(
        rows: Int, columns: Int, seed: Int, base: Float = 0
    ) -> Weight {
        var bits = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<bits.count {
            let integer = (index * (53 + seed * 4) + seed * 29) % 2001 - 1000
            bits[index] = BF16.fromFloat(base + Float(integer) / 100_000.0)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return Weight(data: data, bits: bits)
    }

    private func bf16Values(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func cpuDecode(
        input: [Float], wq: Weight, wk: Weight, wv: Weight,
        wo: Weight, woGate: Weight, qConv: Weight, kConv: Weight,
        vConv: Weight, wBeta: Weight, wDecay: Weight,
        aLog: Data, dtBias: Data, oNorm: Weight,
        state: inout CPUState
    ) -> [Float] {
        let qProjection = cpuGEMV(wq.bits, rows: 768, columns: 3072, input: input)
        let kProjection = cpuGEMV(wk.bits, rows: 2304, columns: 3072, input: input)
        let vProjection = cpuGEMV(wv.bits, rows: 1152, columns: 3072, input: input)
        let gate = cpuGEMV(woGate.bits, rows: 384, columns: 3072, input: input)
        let decayLogits = cpuGEMV(wDecay.bits, rows: 6, columns: 3072, input: input)
        let betaLogits = cpuGEMV(wBeta.bits, rows: 18, columns: 3072, input: input)
        let qConvOut = cpuConvStateful(
            qProjection, qConv, channels: 768, state: &state.qConv)
        let kConvOut = cpuConvStateful(
            kProjection, kConv, channels: 2304, state: &state.kConv)
        let vConvOut = cpuConvStateful(
            vProjection, vConv, channels: 1152, state: &state.vConv)

        var qNorm = [Float](repeating: 0, count: 768)
        for head in 0..<6 {
            let base = head * 128
            let sum = (0..<128).reduce(Float(0)) { $0 + qConvOut[base + $1] * qConvOut[base + $1] }
            let scale = (1.0 / (sum + 1e-6).squareRoot()) * (1.0 / 128.0).squareRoot()
            for d in 0..<128 { qNorm[base + d] = qConvOut[base + d] * scale }
        }
        var keys = [Float](repeating: 0, count: 2304)
        var values = [Float](repeating: 0, count: 1152)
        for head in 0..<6 {
            for t in 0..<3 {
                let source = (head * 3 + t) * 128
                let target = (t * 6 + head) * 128
                let sum = (0..<128).reduce(Float(0)) {
                    $0 + kConvOut[source + $1] * kConvOut[source + $1]
                }
                let scale = 1.0 / (sum + 1e-6).squareRoot()
                for d in 0..<128 { keys[target + d] = kConvOut[source + d] * scale }
                let vSource = (head * 3 + t) * 64
                let vTarget = (t * 6 + head) * 64
                for d in 0..<64 { values[vTarget + d] = vConvOut[vSource + d] }
            }
        }
        let aValues = floatValues(aLog)
        let dtValues = floatValues(dtBias)
        var decay = [Float](repeating: 1, count: 18)
        var beta = [Float](repeating: 0, count: 18)
        for head in 0..<6 {
            let x = decayLogits[head] + dtValues[head]
            let softplus = x > 20 ? x : log(1 + exp(x))
            let g = -exp(aValues[head]) * softplus
            decay[head] = exp(g)
            for t in 0..<3 {
                beta[t * 6 + head] = 1.0 / (1.0 + exp(-betaLogits[head * 3 + t]))
            }
        }

        var y = [Float](repeating: 0, count: 384)
        for t in 0..<3 {
            for head in 0..<6 {
                let qBase = head * 128
                let kBase = (t * 6 + head) * 128
                let vBase = (t * 6 + head) * 64
                let g = decay[t * 6 + head]
                let b = beta[t * 6 + head]
                for j in 0..<64 {
                    var pred: Float = 0
                    for k in 0..<128 {
                        pred += state.recurrent[
                            head * 128 * 64 + k * 64 + j] * g * keys[kBase + k]
                    }
                    let delta = (values[vBase + j] - pred) * b
                    var out: Float = 0
                    for k in 0..<128 {
                        let index = head * 128 * 64 + k * 64 + j
                        let updated = state.recurrent[index] * g
                            + keys[kBase + k] * delta
                        state.recurrent[index] = updated
                        if t == 2 {
                            out += updated * qNorm[qBase + k]
                        }
                    }
                    if t == 2 { y[head * 64 + j] = out }
                }
            }
        }
        var normalized = [Float](repeating: 0, count: 384)
        for head in 0..<6 {
            let base = head * 64
            var x = [Float](repeating: 0, count: 64)
            var sum: Float = 0
            for d in 0..<64 {
                let gateValue = gate[base + d] / (1.0 + exp(-gate[base + d]))
                x[d] = y[base + d] * gateValue
                sum += x[d] * x[d]
            }
            let inv = 1.0 / (sum / 64.0 + 1e-5).squareRoot()
            for d in 0..<64 {
                let value = x[d] * inv * BF16.toFloat(oNorm.bits[base + d])
                normalized[base + d] = BF16.toFloat(BF16.fromFloat(value))
            }
        }
        return cpuGEMV(wo.bits, rows: 3072, columns: 384, input: normalized)
    }

    private func cpuConvStateful(
        _ input: [Float], _ weight: Weight, channels: Int,
        state: inout [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: channels)
        for channel in 0..<channels {
            let stateBase = channel * 3
            let weightBase = channel * 4
            let s0 = state[stateBase]
            let s1 = state[stateBase + 1]
            let s2 = state[stateBase + 2]
            let x = input[channel]
            let acc = s0 * BF16.toFloat(weight.bits[weightBase])
                + s1 * BF16.toFloat(weight.bits[weightBase + 1])
                + s2 * BF16.toFloat(weight.bits[weightBase + 2])
                + x * BF16.toFloat(weight.bits[weightBase + 3])
            state[stateBase] = s1
            state[stateBase + 1] = s2
            state[stateBase + 2] = x
            output[channel] = acc / (1.0 + exp(-acc))
        }
        return output
    }

    private func cpuGEMV(
        _ weights: [UInt16], rows: Int, columns: Int, input: [Float]
    ) -> [Float] {
        var output = [Float](repeating: 0, count: rows)
        for row in 0..<rows {
            let base = row * columns
            var acc: Float = 0
            for column in 0..<columns {
                acc += BF16.toFloat(weights[base + column]) * input[column]
            }
            output[row] = acc
        }
        return output
    }

    private func makeValues(
        count: Int, multiplier: Int, modulus: Int, divisor: Float, offset: Int
    ) -> [Float] {
        (0..<count).map { index in
            let integer = (index * multiplier) % modulus - offset
            return Float(integer) / divisor
        }
    }

    private func floatValues(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            BF16.toFloat(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }
}
