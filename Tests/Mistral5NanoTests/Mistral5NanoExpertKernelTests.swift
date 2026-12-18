import Foundation
import XCTest
@testable import Mistral5Nano
@testable import Package

final class Mistral5NanoExpertKernelTests: XCTestCase {
    func testExpertKernelMatchesCPUReference() throws {
        let kernel: Mistral5NanoExpertKernel
        do {
            kernel = try Mistral5NanoExpertKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }

        let record = makeRecord()
        let input = (0..<768).map { index in
            Float((index * 17) % 101 - 50) / 50.0
        }
        let gpu = try kernel.forward(record: record, input: input)
        let cpu = cpuForward(record: record, input: input)
        XCTAssertEqual(gpu.count, 768)
        for index in 0..<768 {
            let allowed = max(1e-4, abs(cpu[index]) * 2e-4)
            XCTAssertEqual(gpu[index], cpu[index], accuracy: allowed, "row \(index)")
        }
    }

    func testRejectsWrongInputLength() throws {
        let kernel: Mistral5NanoExpertKernel
        do {
            kernel = try Mistral5NanoExpertKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        XCTAssertThrowsError(try kernel.forward(record: Data(), input: [0]))
    }

    private func makeRecord() -> Data {
        var bytes = [UInt8](
            repeating: 0, count: Int(Mistral5NanoLayout.expertRecordBytes))
        var state: UInt64 = 0x5DEECE66D
        func next() -> UInt64 {
            state = state &* 6364136223846793005 &+ 1442695040888963407
            return state
        }
        let w1Bytes = Int(Mistral5NanoLayout.expertW1Bytes)
        for row in 0..<1024 {
            for block in 0..<24 {
                let offset = row * 24 * 17 + block * 17
                for index in 0..<16 {
                    bytes[offset + index] = UInt8(truncatingIfNeeded: next() >> 32)
                }
                bytes[offset + 16] = 120 // 2^-7
            }
        }
        for row in 0..<768 {
            for block in 0..<32 {
                let offset = w1Bytes + row * 32 * 17 + block * 17
                for index in 0..<16 {
                    bytes[offset + index] = UInt8(truncatingIfNeeded: next() >> 32)
                }
                bytes[offset + 16] = 120
            }
        }
        return Data(bytes)
    }

    private func cpuForward(record: Data, input: [Float]) -> [Float] {
        let weights = try! Mistral5NanoMXFP4.decodeRecord(record)
        var intermediate = [Float](
            repeating: 0, count: Mistral5NanoExpertWeights.w1Rows)
        for row in 0..<Mistral5NanoExpertWeights.w1Rows {
            let base = row * Mistral5NanoExpertWeights.w1Columns
            var acc: Float = 0
            for column in 0..<Mistral5NanoExpertWeights.w1Columns {
                acc += weights.w1[base + column] * input[column]
            }
            let clamped: Float = 16.0 * tanh(acc / 16.0)
            let relu = max(0, clamped)
            intermediate[row] = relu * relu
        }
        var output = [Float](repeating: 0, count: Mistral5NanoExpertWeights.w2Rows)
        for row in 0..<Mistral5NanoExpertWeights.w2Rows {
            let base = row * Mistral5NanoExpertWeights.w2Columns
            var acc: Float = 0
            for column in 0..<Mistral5NanoExpertWeights.w2Columns {
                acc += weights.w2[base + column] * intermediate[column]
            }
            output[row] = acc
        }
        return output
    }
}
