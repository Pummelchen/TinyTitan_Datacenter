import Foundation
import TTDDv3
import XCTest

final class V2ANERelayoutTests: XCTestCase {
    private func bf16(_ value: Float) -> UInt16 {
        UInt16(UInt32(value.bitPattern) >> 16)
    }

    private func smallResult() throws -> V2ANERelayout.RelayoutResult {
        let values = [
            bf16(1), bf16(2), bf16(-1),
            bf16(0.5), bf16(3), bf16(-2),
        ]
        return try V2ANERelayout.relayout(
            tokenMajor: values,
            channels: 3,
            validTokens: 2,
            sourceStrides: [3, 1]
        )
    }

    func testKnownMatrixTransposeAndFP16Conversion() throws {
        let result = try smallResult()
        XCTAssertEqual(result.sourceShape, [2, 3])
        XCTAssertEqual(result.sourceStrides, [3, 1])
        XCTAssertEqual(result.layout.shape, [1, 3, 1, 512])
        XCTAssertEqual(result.layout.strides, [1_536, 512, 512, 1])
        XCTAssertEqual(result.layout.elementCount, 1_536)
        XCTAssertEqual(result.layout.byteCount, 3_072)
        XCTAssertEqual(result.layout.allocationBytes, 16_384)
        XCTAssertEqual(try result.layout.surfacePairAllocationBytes(), 32_768)
        XCTAssertEqual(Array(result.layout.validTokenMask.prefix(2)), [true, true])
        XCTAssertTrue(result.layout.validTokenMask.dropFirst(2).allSatisfy { !$0 })

        let expected: [[UInt16]] = [
            [0x3C00, 0x3800], // channel 0: 1.0, 0.5
            [0x4000, 0x4200], // channel 1: 2.0, 3.0
            [0xBC00, 0xC000], // channel 2: -1.0, -2.0
        ]
        for channel in 0..<3 {
            for token in 0..<2 {
                XCTAssertEqual(
                    result.values[channel * 512 + token],
                    expected[channel][token],
                    "channel=\(channel) token=\(token)"
                )
            }
            for token in 2..<512 {
                XCTAssertEqual(result.values[channel * 512 + token], 0)
            }
        }
    }

    func test512TokenShapeAndTailMask() throws {
        let channels = 2
        let values = (0..<(512 * channels)).map { index in
            bf16(Float((index % 31) + 1) / 4)
        }
        let result = try V2ANERelayout.relayout(
            tokenMajor: values,
            channels: channels,
            validTokens: 512,
            sourceStrides: [channels, 1]
        )
        XCTAssertEqual(result.values.count, 1_024)
        XCTAssertTrue(result.layout.validTokenMask.allSatisfy { $0 })
        for token in [0, 1, 511] {
            for channel in 0..<channels {
                let source = values[token * channels + channel]
                let expected = Float16(Float(bitPattern: UInt32(source) << 16)).bitPattern
                XCTAssertEqual(result.values[channel * 512 + token], expected)
            }
        }

        let tail = try V2ANERelayout.relayout(
            tokenMajor: Array(values.prefix(6)),
            channels: channels,
            validTokens: 3,
            sourceStrides: [channels, 1]
        )
        XCTAssertEqual(tail.layout.validTokenMask.count, 512)
        XCTAssertEqual(Array(tail.layout.validTokenMask.prefix(3)), [true, true, true])
        XCTAssertTrue(tail.layout.validTokenMask.dropFirst(3).allSatisfy { !$0 })
        for channel in 0..<channels {
            for token in 3..<512 {
                XCTAssertEqual(tail.values[channel * 512 + token], 0)
            }
        }
    }

    func testInvalidShapesStridesAndOverflowFailClosed() throws {
        XCTAssertThrowsError(try V2ANERelayout.relayout(
            tokenMajor: [], shape: [2, 3, 1], strides: [3, 1], validTokens: 2
        )) { XCTAssertEqual($0 as? V2ANERelayout.Error, .invalidShape("expected [validTokens, channels], got [2, 3, 1]")) }
        XCTAssertThrowsError(try V2ANERelayout.relayout(
            tokenMajor: Array(repeating: 0, count: 6),
            shape: [2, 3], strides: [1, 3], validTokens: 2
        )) { XCTAssertEqual($0 as? V2ANERelayout.Error, .unsupportedLayout("expected contiguous token-major strides [3, 1], got [1, 3]")) }
        XCTAssertThrowsError(try V2ANERelayout.relayout(
            tokenMajor: [], channels: Int.max, validTokens: 1, sourceStrides: [Int.max, 1]
        )) { XCTAssertEqual($0 as? V2ANERelayout.Error, .sizeOverflow) }
        XCTAssertThrowsError(try V2ANERelayout.relayout(
            tokenMajor: [], channels: 2, validTokens: 0, sourceStrides: [2, 1]
        )) { XCTAssertEqual($0 as? V2ANERelayout.Error, .invalidValidTokens(0)) }
    }

    func testIOSurfaceBackingOwnershipAndRelease() throws {
        let result = try smallResult()
        do {
            var pair: V2ANISurfacePair? = try V2ANISurfacePair(layout: result.layout)
            weak let weakPair = pair
            try pair?.writeInput(result)
            let readBack = try pair?.readInput()
            XCTAssertEqual(readBack, result.values)
            XCTAssertNotNil(pair?.inputFeatureProvider)
            XCTAssertNotNil(pair?.outputBackings)
            pair?.release()
            XCTAssertEqual(pair?.isReleased, true)
            pair = nil
            XCTAssertNil(weakPair)
        } catch let error as V2ANERelayout.Error {
            if case .backingUnavailable(_) = error {
                throw XCTSkip("IOSurface/CoreML backing unavailable: \(error)")
            }
            XCTFail("unexpected backing error: \(error)")
        } catch {
            XCTFail("unexpected backing error: \(error)")
        }
    }

    func testPointerRelayoutMatchesArrayRelayout() throws {
        let channels = 5
        let validTokens = 7
        let values = (0..<(channels * validTokens)).map { index in
            bf16(Float((index % 17) - 8) / 4)
        }
        let arrayResult = try V2ANERelayout.relayout(
            tokenMajor: values,
            channels: channels,
            validTokens: validTokens,
            sourceStrides: [channels, 1]
        )
        let pointerResult = try values.withUnsafeBufferPointer { buffer in
            try V2ANERelayout.relayout(
                tokenMajorPointer: buffer.baseAddress!,
                channels: channels,
                validTokens: validTokens
            )
        }
        XCTAssertEqual(pointerResult, arrayResult)
    }
}
