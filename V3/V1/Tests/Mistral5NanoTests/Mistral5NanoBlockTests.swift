import Foundation
import XCTest
@testable import Mistral5Nano
@testable import MetalBackend
@testable import Package

final class Mistral5NanoBlockTests: XCTestCase {
    func testMoEBlockOrderingMatchesDirectWideResidualCalls() throws {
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
        let attention = connection(seed: 1)
        let ffn = connection(seed: 2)
        let shortcut = Mistral5NanoWideReadWeights(
            readLogit: bf16Data([0.4, -0.2, 0.7]),
            normWeight: normWeight(seed: 3))
        let attentionUpdateValues = fixedUpdate(seed: 4)
        let ffnUpdateValues = fixedUpdate(seed: 5)
        let maxForget = Float(Mistral5NanoModelGeometry.wideResidualMaxForget)
        let eps = Float(Mistral5NanoModelGeometry.rmsNormEps)

        let expectedMixer = decode(try reference.read(
            streams: streams, readLogit: attention.read.readLogit,
            normWeight: attention.read.normWeight, eps: eps))
        let expectedShortcut = decode(try reference.read(
            streams: streams, readLogit: shortcut.readLogit,
            normWeight: shortcut.normWeight, eps: eps))
        let afterAttention = try reference.writeAndRead(
            streams: streams, update: bf16Data(attentionUpdateValues),
            writeLogit: attention.writeLogit,
            retentionLogit: attention.retentionLogit,
            readLogit: ffn.read.readLogit,
            normWeight: ffn.read.normWeight,
            eps: eps, maxForget: maxForget)
        let expectedFFNInput = decode(afterAttention.normed)
        let expectedFinal = try reference.write(
            streams: afterAttention.streams,
            update: bf16Data(ffnUpdateValues),
            writeLogit: ffn.writeLogit,
            retentionLogit: ffn.retentionLogit,
            maxForget: maxForget)

        var observedAttentionInput: [Float] = []
        var observedAttentionShortcut: [Float] = []
        var observedFFNInput: [Float] = []
        var observedFFNShortcut: [Float] = []
        let final = try block.forward(
            streams: streams,
            attention: attention,
            ffn: ffn,
            shortcut: shortcut,
            attentionUpdate: { mixer, shortcutValue in
                observedAttentionInput = mixer
                observedAttentionShortcut = shortcutValue ?? []
                return attentionUpdateValues
            },
            ffnUpdate: { input, shortcutValue in
                observedFFNInput = input
                observedFFNShortcut = shortcutValue ?? []
                return ffnUpdateValues
            })

        XCTAssertEqual(observedAttentionInput, expectedMixer)
        XCTAssertEqual(observedAttentionShortcut, expectedShortcut)
        XCTAssertEqual(observedFFNInput, expectedFFNInput)
        XCTAssertEqual(observedFFNShortcut, expectedShortcut)
        XCTAssertEqual(final, expectedFinal)
    }

    func testBlockWithoutFFNOnlyWritesAttentionUpdate() throws {
        let block: Mistral5NanoDecoderBlock
        let reference: Mistral5NanoWideResidualKernel
        do {
            block = try Mistral5NanoDecoderBlock()
            reference = try Mistral5NanoWideResidualKernel()
        } catch Mistral5NanoMetalError.noDevice {
            throw XCTSkip("Metal device unavailable")
        }
        let streams = bf16Data((0..<(3 * 3072)).map { index in
            let integer = (index * 17) % 151 - 75
            return Float(integer) / 17.0
        })
        let attention = connection(seed: 9)
        let update = fixedUpdate(seed: 10)
        let expected = try reference.write(
            streams: streams, update: bf16Data(update),
            writeLogit: attention.writeLogit,
            retentionLogit: attention.retentionLogit,
            maxForget: Float(Mistral5NanoModelGeometry.wideResidualMaxForget))
        let final = try block.forward(
            streams: streams, attention: attention,
            attentionUpdate: { _, _ in update })
        XCTAssertEqual(final, expected)
    }

    private func connection(seed: Int) -> Mistral5NanoWideConnectionWeights {
        Mistral5NanoWideConnectionWeights(
            read: Mistral5NanoWideReadWeights(
                readLogit: bf16Data([
                    Float(seed) / 10.0, -Float(seed) / 7.0, 0.3,
                ]),
                normWeight: normWeight(seed: seed + 10)),
            writeLogit: bf16Data([
                -Float(seed) / 8.0, 0.5, Float(seed) / 6.0,
            ]),
            retentionLogit: bf16Data([
                0.2, -Float(seed) / 9.0, 0.7,
            ]))
    }

    private func normWeight(seed: Int) -> Data {
        bf16Data((0..<3072).map { index in
            1.0 + Float((index * 7 + seed) % 19 - 9) / 100.0
        })
    }

    private func fixedUpdate(seed: Int) -> [Float] {
        (0..<3072).map { index in
            let integer = (index * 13 + seed * 17) % 97 - 48
            return Float(integer) / 23.0
        }
    }

    private func bf16Data(_ values: [Float]) -> Data {
        let bits = values.map { BF16.fromFloat($0) }
        return bits.withUnsafeBytes { Data($0) }
    }

    private func decode(_ data: Data) -> [Float] {
        (0..<(data.count / 2)).map { index in
            BF16.toFloat(data.withUnsafeBytes {
                $0.loadUnaligned(fromByteOffset: index * 2, as: UInt16.self)
            })
        }
    }
}
