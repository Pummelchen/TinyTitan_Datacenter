import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoMoEFFNTests: XCTestCase {
    func testMoEFFNReductionAndFinish() throws {
        let moe: Mistral5NanoMoEFFN
        do {
            moe = try Mistral5NanoMoEFFN()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let gate = makeWeights(rows: 512, columns: 3072, seed: 1)
        let down = makeWeights(rows: 768, columns: 3072, seed: 2)
        let up = makeWeights(rows: 3072, columns: 768, seed: 3)
        let latentNorm = makeWeights(rows: 1, columns: 768, seed: 4)
        let biases = (0..<512).map { index in
            Float((index * 13) % 101 - 50) / 10_000.0
        }
        let w1 = makeWeights(rows: 1024, columns: 3072, seed: 5)
        let w2 = makeWeights(rows: 3072, columns: 1024, seed: 6)
        let weights = Mistral5NanoMoEFFNWeights(
            routed: Mistral5NanoRoutedMoEWeights(
                gate: gate.data, routerBiases: biases,
                down: down.data, latentNorm: latentNorm.data, up: up.data),
            shared: Mistral5NanoClampedFFNWeights(
                w1: w1.data, w2: w2.data, localIntermediateSize: 1024))
        let ffnInput = makeValues(
            count: 3072, multiplier: 29, modulus: 103, divisor: 51, offset: 51)
        let shortcut = makeValues(
            count: 3072, multiplier: 17, modulus: 97, divisor: 47, offset: 48)
        var cachedRecords: [Int: Data] = [:]
        let provider: Mistral5NanoExpertRecordProvider = { id in
            if let existing = cachedRecords[id] { return existing }
            let record = self.makeRecord(seed: UInt64(id) &* 0x9E3779B97F4A7C15)
            cachedRecords[id] = record
            return record
        }

        let local = try moe.local(
            ffnInput: ffnInput, shortcut: shortcut,
            weights: weights, recordAt: provider)
        XCTAssertEqual(local.routing.expertIDs.count, 10)
        XCTAssertEqual(local.routedLatent.count, 768)
        XCTAssertEqual(local.sharedHidden.count, 3072)

        let expected = try moe.finish(
            routedLatentReduced: local.routedLatent,
            sharedHidden: local.sharedHidden, weights: weights)
        var latentCalls = 0
        var hiddenCalls = 0
        let gpu = try moe.forward(
            ffnInput: ffnInput, shortcut: shortcut,
            weights: weights, recordAt: provider,
            allReduceLatent: { value in
                latentCalls += 1
                return value
            },
            allReduceHidden: { value in
                hiddenCalls += 1
                return value
            })
        XCTAssertEqual(latentCalls, 1)
        XCTAssertEqual(hiddenCalls, 1)
        XCTAssertEqual(gpu, expected)
        XCTAssertEqual(
            try moe.forwardCombined(
                ffnInput: ffnInput, shortcut: shortcut,
                weights: weights, recordAt: provider,
                allReduce: { $0 }),
            expected)

        let scaled = try moe.forward(
            ffnInput: ffnInput, shortcut: shortcut,
            weights: weights, recordAt: provider,
            allReduceLatent: { value in value.map { $0 * 2 } },
            allReduceHidden: { value in value.map { $0 * 3 } })
        let scaledExpected = try moe.finish(
            routedLatentReduced: local.routedLatent.map { $0 * 2 },
            sharedHidden: local.sharedHidden.map { $0 * 3 },
            weights: weights)
        XCTAssertEqual(scaled, scaledExpected)
    }

    private struct Weight {
        let data: Data
        let bits: [UInt16]
    }

    private func makeWeights(rows: Int, columns: Int, seed: Int) -> Weight {
        var bits = [UInt16](repeating: 0, count: rows * columns)
        for index in 0..<bits.count {
            let integer = (index * (61 + seed * 2) + seed * 17) % 2001 - 1000
            bits[index] = BF16.fromFloat(Float(integer) / 100_000.0)
        }
        let data = bits.withUnsafeBytes { Data($0) }
        return Weight(data: data, bits: bits)
    }

    private func makeValues(
        count: Int, multiplier: Int, modulus: Int, divisor: Float, offset: Int
    ) -> [Float] {
        (0..<count).map { index in
            let integer = (index * multiplier) % modulus - offset
            return Float(integer) / divisor
        }
    }

    private func makeRecord(seed: UInt64) -> Data {
        var bytes = [UInt8](
            repeating: 0, count: Int(Mistral5NanoLayout.expertRecordBytes))
        var state = seed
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
                bytes[offset + 16] = 120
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
}
