import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoTopLevelTests: XCTestCase {
    func testLocalEmbeddingAndInitialStreams() throws {
        let hidden = 3072
        var rowValues = [Float](repeating: 0, count: 4 * hidden)
        for index in 0..<rowValues.count {
            let integer = (index * 31 + 7) % 2001 - 1000
            rowValues[index] = Float(integer) / 100_000.0
        }
        let weightBits = rowValues.map { BF16.fromFloat($0) }
        let weights = Mistral5NanoEmbeddingWeights(
            weightBF16: weightBits.withUnsafeBytes { Data($0) },
            localStart: 8, localRows: 4)
        let local = try Mistral5NanoEmbedding.localEmbedding(
            token: 9, weights: weights)
        XCTAssertEqual(local.count, hidden)
        for column in 0..<hidden {
            XCTAssertEqual(
                local[column],
                BF16.toFloat(weightBits[hidden + column]))
        }
        let outside = try Mistral5NanoEmbedding.localEmbedding(
            token: 7, weights: weights)
        XCTAssertEqual(outside, [Float](repeating: 0, count: hidden))
        XCTAssertThrowsError(
            try Mistral5NanoEmbedding.localEmbedding(token: -1, weights: weights)
        )
        XCTAssertThrowsError(
            try Mistral5NanoEmbedding.localEmbedding(
                token: Mistral5NanoModelGeometry.vocabularySize, weights: weights)
        )

        let rowBits = Array(weightBits[hidden * 2..<(hidden * 3)])
        let embeddingData = rowBits.withUnsafeBytes { Data($0) }
        let streams = try Mistral5NanoResidualInitialization.initialStreams(
            embeddingBF16: embeddingData)
        XCTAssertEqual(streams.count, 3 * hidden * 2)
        for stream in 0..<3 {
            XCTAssertEqual(
                Data(streams[stream * hidden * 2..<(stream + 1) * hidden * 2]),
                embeddingData)
        }
    }

    func testLocalLMHeadLogits() throws {
        let head: Mistral5NanoLMHead
        do {
            head = try Mistral5NanoLMHead()
        } catch MetalBackendError.noMetalDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let hidden = 3072
        let rows = 4
        var weightBits = [UInt16](repeating: 0, count: rows * hidden)
        for index in 0..<weightBits.count {
            let integer = (index * 37 + 11) % 2001 - 1000
            weightBits[index] = BF16.fromFloat(Float(integer) / 100_000.0)
        }
        let hiddenValues = (0..<hidden).map { index in
            let integer = (index * 29) % 103 - 51
            return Float(integer) / 51.0
        }
        let weights = Mistral5NanoLMHeadWeights(
            weightBF16: weightBits.withUnsafeBytes { Data($0) },
            localStart: 0, localRows: rows)
        let gpu = try head.localLogits(hidden: hiddenValues, weights: weights)
        for row in 0..<rows {
            var expected: Float = 0
            let base = row * hidden
            for column in 0..<hidden {
                expected += BF16.toFloat(weightBits[base + column])
                    * hiddenValues[column]
            }
            XCTAssertEqual(
                gpu[row], expected,
                accuracy: max(2e-4, abs(expected) * 3e-4), "row \(row)")
        }
    }

    func testFinalReadout() throws {
        let readout: Mistral5NanoFinalReadout
        do {
            readout = try Mistral5NanoFinalReadout()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let hidden = 3072
        let streams = bf16Data((0..<(3 * hidden)).map { index in
            let integer = (index * 23) % 151 - 75
            return Float(integer) / 23.0
        })
        let logit = bf16Data([0.2, -0.5, 0.8])
        let weight = bf16Data((0..<hidden).map { index in
            1.0 + Float((index * 7) % 19 - 9) / 100.0
        })
        let output = try readout.read(
            streams: streams, readLogit: logit, normWeight: weight)
        XCTAssertEqual(output.count, hidden)
        XCTAssertTrue(output.allSatisfy { $0.isFinite })
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }
}
