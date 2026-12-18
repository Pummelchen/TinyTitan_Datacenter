import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoGDPKernelTests: XCTestCase {
    func testGDPPreparationMatchesCPUReference() throws {
        let kernel: Mistral5NanoGDPKernel
        do {
            kernel = try Mistral5NanoGDPKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let q = makeValues(
            count: 6 * 128, multiplier: 17, modulus: 211, divisor: 31,
            offset: 105)
        let k = makeValues(
            count: 6 * 3 * 128, multiplier: 19, modulus: 223, divisor: 29,
            offset: 111)
        let v = makeValues(
            count: 6 * 3 * 64, multiplier: 23, modulus: 199, divisor: 37,
            offset: 99)
        let decayLogits: [Float] = [-0.4, 0.1, 0.7, -1.2, 0.3, 1.4]
        let betaLogits = (0..<18).map { index in
            Float(((index * 7) % 37) - 18) / 9.0
        }
        let aLog = bf16Data([-0.3, 0.2, 0.5, -0.7, 0.9, 0.1])
        let dtBias = bf16Data([0.2, -0.4, 0.1, 0.6, -0.2, 0.3])

        let gpu = try kernel.prepare(
            qConv: q, kConv: k, vConv: v,
            decayLogits: decayLogits, betaLogits: betaLogits,
            aLogBF16: aLog, dtBiasBF16: dtBias)

        for head in 0..<6 {
            let base = head * 128
            let sum = (0..<128).reduce(Float(0)) { $0 + q[base + $1] * q[base + $1] }
            let scale = (1.0 / (sum / 128.0 + 1e-6).squareRoot()) * (1.0 / 128.0)
            for d in 0..<128 {
                XCTAssertEqual(
                    gpu.query[base + d], q[base + d] * scale,
                    accuracy: max(1e-6, abs(gpu.query[base + d]) * 2e-5),
                    "q head \(head) d \(d)")
            }
        }
        for head in 0..<6 {
            for t in 0..<3 {
                let sourceBase = (head * 3 + t) * 128
                let targetBase = (t * 6 + head) * 128
                let sum = (0..<128).reduce(Float(0)) {
                    $0 + k[sourceBase + $1] * k[sourceBase + $1]
                }
                let scale = (1.0 / (sum / 128.0 + 1e-6).squareRoot())
                    * (1.0 / 128.0).squareRoot()
                for d in 0..<128 {
                    XCTAssertEqual(
                        gpu.keys[targetBase + d], k[sourceBase + d] * scale,
                        accuracy: max(1e-6, abs(gpu.keys[targetBase + d]) * 2e-5),
                        "k head \(head) t \(t) d \(d)")
                }
            }
        }
        for head in 0..<6 {
            for t in 0..<3 {
                let sourceBase = (head * 3 + t) * 64
                let targetBase = (t * 6 + head) * 64
                for d in 0..<64 {
                    XCTAssertEqual(gpu.values[targetBase + d], v[sourceBase + d])
                }
            }
        }
        let aValues = floatValues(aLog)
        let dtValues = floatValues(dtBias)
        for head in 0..<6 {
            let x = decayLogits[head] + dtValues[head]
            let softplus = x > 20 ? x : log(1 + exp(x))
            let g = -exp(aValues[head]) * softplus
            XCTAssertEqual(gpu.decay[head], exp(g), accuracy: 1e-6)
            XCTAssertEqual(gpu.decay[6 + head], 1)
            XCTAssertEqual(gpu.decay[12 + head], 1)
            for t in 0..<3 {
                let expected = 1.0 / (1.0 + exp(-betaLogits[head * 3 + t]))
                XCTAssertEqual(gpu.beta[t * 6 + head], expected, accuracy: 1e-6)
            }
        }
    }

    func testGatedNormMatchesCPUReference() throws {
        let kernel: Mistral5NanoGDPKernel
        do {
            kernel = try Mistral5NanoGDPKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let y = makeValues(
            count: 6 * 64, multiplier: 13, modulus: 97, divisor: 13,
            offset: 48)
        let gate = makeValues(
            count: 6 * 64, multiplier: 11, modulus: 83, divisor: 17,
            offset: 41)
        let weightValues = makeValues(
            count: 6 * 64, multiplier: 5, modulus: 13, divisor: 100,
            offset: 6, base: 1.0)
        let weightBits = weightValues.map { BF16.fromFloat($0) }
        let weightData = weightBits.withUnsafeBytes { Data($0) }
        let eps: Float = 1e-5
        let gpu = try kernel.gatedNorm(
            y: y, gate: gate, weightBF16: weightData, eps: eps)
        for head in 0..<6 {
            let base = head * 64
            var values = [Float](repeating: 0, count: 64)
            var sum: Float = 0
            for d in 0..<64 {
                let gateValue = gate[base + d] / (1.0 + exp(-gate[base + d]))
                let value = y[base + d] * gateValue
                values[d] = value
                sum += value * value
            }
            let inv = 1.0 / (sum / 64.0 + eps).squareRoot()
            for d in 0..<64 {
                let expected = BF16.toFloat(BF16.fromFloat(
                    values[d] * inv * BF16.toFloat(weightBits[base + d])))
                XCTAssertEqual(
                    gpu[base + d], expected,
                    accuracy: max(2e-5, abs(expected) * 2e-5),
                    "head \(head) d \(d)")
            }
        }
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func makeValues(
        count: Int, multiplier: Int, modulus: Int, divisor: Float,
        offset: Int = 0, base: Float = 0
    ) -> [Float] {
        (0..<count).map { index in
            let integer = (index * multiplier) % modulus - offset
            return base + Float(integer) / divisor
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
