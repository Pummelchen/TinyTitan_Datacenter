import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoWideResidualTests: XCTestCase {
    func testWideReadWriteMatchesCPUReference() throws {
        let kernel: Mistral5NanoWideResidualKernel
        do {
            kernel = try Mistral5NanoWideResidualKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let width = 3072
        let streams = bf16Data((0..<(3 * width)).map { index in
            Float(((index * 31) % 211) - 105) / 31.0
        })
        let update = bf16Data((0..<width).map { index in
            Float(((index * 17) % 151) - 75) / 17.0
        })
        let readLogit = bf16Data([-0.7, 0.2, 0.9])
        let writeLogit = bf16Data([-0.4, 0.5, 1.1])
        let retentionLogit = bf16Data([-0.9, 0.1, 0.8])
        let normWeight = bf16Data((0..<width).map { index in
            1.0 + Float(((index * 7) % 19) - 9) / 100.0
        })

        let gpuWritten = try kernel.write(
            streams: streams, update: update,
            writeLogit: writeLogit, retentionLogit: retentionLogit,
            maxForget: 0.1)
        let expectedWritten = cpuWrite(
            streams: streams, update: update,
            writeLogit: writeLogit, retentionLogit: retentionLogit,
            maxForget: 0.1)
        assertBF16Equal(gpuWritten, expectedWritten, tolerance: 0)

        let gpuNormalized = try kernel.read(
            streams: gpuWritten, readLogit: readLogit,
            normWeight: normWeight, eps: 1e-5)
        let expectedNormalized = cpuRead(
            streams: expectedWritten, readLogit: readLogit,
            normWeight: normWeight, eps: 1e-5)
        // The GPU uses fused multiply-add and rsqrt; one BF16 ULP is expected
        // in a few RMSNorm output elements.
        assertBF16Equal(gpuNormalized, expectedNormalized, tolerance: 0.01)

        let combined = try kernel.writeAndRead(
            streams: streams, update: update,
            writeLogit: writeLogit, retentionLogit: retentionLogit,
            readLogit: readLogit, normWeight: normWeight,
            eps: 1e-5, maxForget: 0.1)
        XCTAssertEqual(combined.streams, gpuWritten)
        XCTAssertEqual(combined.normed, gpuNormalized)
    }


    func testCPUWideResidualMatchesGPUWithinRounding() throws {
        let block: Mistral5NanoDecoderBlock
        let reference: Mistral5NanoWideResidualKernel
        do {
            block = try Mistral5NanoDecoderBlock()
            reference = try Mistral5NanoWideResidualKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let streams = bf16Data((0..<(3 * 3072)).map { index in
            let integer = (index * 31) % 211 - 105
            return Float(integer) / 31.0
        })
        let attention = Mistral5NanoWideConnectionWeights(
            read: Mistral5NanoWideReadWeights(
                readLogit: bf16Data([0.4, -0.2, 0.7]),
                normWeight: bf16Data((0..<3072).map { index in
                    1.0 + Float((index * 7) % 19 - 9) / 100.0
                })),
            writeLogit: bf16Data([-0.4, 0.5, 1.1]),
            retentionLogit: bf16Data([-0.9, 0.1, 0.8]))
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)
        let expected = floatValues(try reference.read(
            streams: streams, readLogit: attention.read.readLogit,
            normWeight: attention.read.normWeight, eps: eps))
        let observed = try block.readInputs(
            streams: streams, attention: attention).mixer
        var differences = 0
        var maximum: Float = 0
        for index in expected.indices where expected[index] != observed[index] {
            differences += 1
            maximum = max(maximum, abs(expected[index] - observed[index]))
        }
        print("MISTRAL_WIDE_CPU_DIFF count=\(differences) max=\(maximum)")
        let updateValues = (0..<3072).map { index in
            Float(((index * 17) % 151) - 75) / 17.0
        }
        let expectedWrite = try reference.write(
            streams: streams, update: bf16Values(updateValues),
            writeLogit: attention.writeLogit,
            retentionLogit: attention.retentionLogit,
            maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
        let observedWrite = try block.writeUpdate(
            streams: streams, update: updateValues, connection: attention)
        var writeDifferences = 0
        if expectedWrite.count == observedWrite.count {
            expectedWrite.withUnsafeBytes { expectedRaw in
                observedWrite.withUnsafeBytes { observedRaw in
                    for index in 0..<expectedWrite.count
                    where expectedRaw[index] != observedRaw[index] {
                        writeDifferences += 1
                    }
                }
            }
        }
        print("MISTRAL_WIDE_CPU_WRITE_DIFF bytes=\(writeDifferences) counts=\(expectedWrite.count)/\(observedWrite.count)")
        XCTAssertEqual(expectedWrite, observedWrite)
        XCTAssertLessThanOrEqual(differences, 32)
        XCTAssertLessThan(maximum, 0.01)
    }

    private func bf16Values(_ values: [Float]) -> Data {
        bf16Data(values)
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func assertBF16Equal(
        _ lhs: Data, _ rhs: Data, tolerance: Float, file: StaticString = #filePath,
        line: UInt = #line
    ) {
        XCTAssertEqual(lhs.count, rhs.count, file: file, line: line)
        for index in 0..<(lhs.count / 2) {
            let a = BF16.toFloat(lhs.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
            let b = BF16.toFloat(rhs.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
            XCTAssertEqual(a, b, accuracy: max(tolerance, abs(b) * tolerance),
                           "element \(index)", file: file, line: line)
        }
    }

    private func cpuWrite(
        streams: Data, update: Data, writeLogit: Data,
        retentionLogit: Data, maxForget: Float
    ) -> Data {
        var output = [Float](repeating: 0, count: 3 * 3072)
        let updateValues = floatValues(update)
        let writeLogits = floatValues(writeLogit)
        let retentionLogits = floatValues(retentionLogit)
        let inputs = floatValues(streams)
        for stream in 0..<3 {
            let write = BF16.toFloat(BF16.fromFloat(
                2.0 * sigmoid(writeLogits[stream])))
            let retention = BF16.toFloat(BF16.fromFloat(
                1.0 - maxForget * sigmoid(-retentionLogits[stream])))
            for column in 0..<3072 {
                let old = inputs[stream * 3072 + column]
                let updated = updateValues[column] * write + old * retention
                output[stream * 3072 + column] =
                    BF16.toFloat(BF16.fromFloat(updated))
            }
        }
        return bf16Data(output)
    }

    private func cpuRead(
        streams: Data, readLogit: Data, normWeight: Data, eps: Float
    ) -> Data {
        let inputs = floatValues(streams)
        let logits = floatValues(readLogit)
        let weights = floatValues(normWeight)
        var factors: [Float] = []
        for stream in 0..<3 {
            factors.append(BF16.toFloat(BF16.fromFloat(sigmoid(logits[stream]))))
        }
        var mix = [Float](repeating: 0, count: 3072)
        for column in 0..<3072 {
            var value: Float = 0
            for stream in 0..<3 {
                value += factors[stream] * inputs[stream * 3072 + column]
            }
            mix[column] = BF16.toFloat(BF16.fromFloat(value))
        }
        let mean = mix.reduce(Float(0)) { $0 + $1 * $1 } / Float(3072)
        let inverse = 1.0 / (mean + eps).squareRoot()
        var normalized = [Float](repeating: 0, count: 3072)
        for column in 0..<3072 {
            let value = mix[column] * inverse * weights[column]
            normalized[column] = BF16.toFloat(BF16.fromFloat(value))
        }
        return bf16Data(normalized)
    }

    private func floatValues(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            BF16.toFloat(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }

    private func sigmoid(_ value: Float) -> Float {
        1.0 / (1.0 + exp(-value))
    }
}
