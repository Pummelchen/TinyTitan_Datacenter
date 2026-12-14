import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class PLEKernelTests: XCTestCase {
    private var context: MetalContext?

    override func setUpWithError() throws {
        context = try MetalContext()
    }

    func testFullPLECompositionAndNineRowStateMatchIndependentCPUOracle() throws {
        let ctx = try XCTUnwrap(context)
        let dim = 2560
        let streams = 4
        let embedDim = 16 * 160
        let wideCount = dim * streams
        var rng = SplitMix64(seed: 0xB1E)
        let keyTiles = Self.makeQ8Tiles(rows: wideCount, columns: embedDim, rng: &rng)
        let valueTiles = Self.makeQ8Tiles(rows: dim, columns: embedDim, rng: &rng)
        let normKey = (0..<wideCount).map { BF16.fromFloat(0.6 + Float($0 % 11) * 0.07) }
        let normQuery = (0..<wideCount).map { BF16.fromFloat(0.8 + Float($0 % 7) * 0.05) }
        let normConv = (0..<wideCount).map { BF16.fromFloat(0.5 + Float($0 % 13) * 0.04) }
        let conv = (0..<(wideCount * 4)).map { BF16.fromFloat((Float($0 % 9) - 4) * 0.08) }
        var expectedWide = (0..<wideCount).map { _ in (rng.nextUnit() - 0.5) * 1.4 }
        var expectedHistory = (0..<9).map { _ in
            (0..<wideCount).map { _ in (rng.nextUnit() - 0.5) * 0.8 }
        }
        let state = try PLEConvolutionState(context: ctx)
        try copy(expectedHistory.flatMap { $0.map(Float.init) }, to: state.history)
        let keyB = try buffer(keyTiles)
        let valueB = try buffer(valueTiles)
        let normKeyB = try buffer(normKey)
        let normQueryB = try buffer(normQuery)
        let normConvB = try buffer(normConv)
        let convB = try buffer(conv)
        let wideB = try buffer(expectedWide.map(Float.init))

        for token in 0..<2 {
            let rows = (0..<16).map { _ in
                (0..<160).map { _ in Float16((rng.nextUnit() - 0.5) * 2) }
            }
            let embedding = rows.flatMap { $0 }.map { Double(Float($0)) }
            let key = Self.project(tiles: keyTiles, rows: wideCount, columns: embedDim, input: embedding)
            let value = Self.project(tiles: valueTiles, rows: dim, columns: embedDim, input: embedding)
            let keyNormed = Self.groupedNorm(key, gamma: normKey, dim: dim, streams: streams)
            let query = Self.groupedNorm(expectedWide, gamma: normQuery, dim: dim, streams: streams)
            var gated = [Double](repeating: 0, count: wideCount)
            for stream in 0..<streams {
                let score =
                    (0..<dim).reduce(0.0) {
                        $0 + keyNormed[stream * dim + $1] * query[stream * dim + $1]
                    } / sqrt(Double(dim))
                let root = sqrt(max(abs(score), 1e-6))
                let gate = 1 / (1 + exp(-(score < 0 ? -root : root)))
                for d in 0..<dim { gated[stream * dim + d] = value[d] * gate }
            }
            let normalized = Self.groupedNorm(gated, gamma: normConv, dim: dim, streams: streams)
            let window = expectedHistory + [normalized]
            var nextWide = expectedWide
            for channel in 0..<wideCount {
                let convolution = (0..<4).reduce(0.0) {
                    $0 + Self.bfloat(conv[channel * 4 + $1]) * window[$1 * 3][channel]
                }
                nextWide[channel] += gated[channel] + convolution / (1 + exp(-convolution))
            }
            expectedWide = nextWide
            expectedHistory = Array(window.dropFirst())

            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodePLEBlock(
                context: ctx, commandBuffer: cb,
                gatheredFP16: try buffer(rows.flatMap { $0 }),
                keyProjectionTiles: keyB, valueProjectionTiles: valueB,
                normKeyBF16: normKeyB, normQueryBF16: normQueryB, normConvBF16: normConvB,
                convWeightBF16: convB, wide: wideB, state: state
            )
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            let actualWide = try floats(wideB, count: wideCount)
            let actualHistory = try floats(state.history, count: 9 * wideCount)
            for i in 0..<wideCount {
                XCTAssertEqual(Double(actualWide[i]), expectedWide[i], accuracy: 5e-4, "token=\(token), channel=\(i)")
            }
            for row in 0..<9 {
                for channel in 0..<wideCount {
                    XCTAssertEqual(
                        Double(actualHistory[row * wideCount + channel]),
                        expectedHistory[row][channel],
                        accuracy: 5e-4,
                        "token=\(token), history=\(row), channel=\(channel)"
                    )
                }
            }
        }
    }

    private static func makeQ8Tiles(
        rows: Int, columns: Int, rng: inout SplitMix64
    ) -> [UInt8] {
        var tiles = [UInt8](repeating: 0, count: rows * (columns / 64) * 68)
        for row in 0..<rows {
            for group in 0..<(columns / 64) {
                let tile = (row * (columns / 64) + group) * 68
                let scale = BF16.fromFloat(0.0007 + Float((row + group) % 5) * 0.0001)
                let bias = BF16.fromFloat((Float((row + group) % 7) - 3) * 0.0002)
                for d in 0..<64 { tiles[tile + d] = UInt8(rng.next() & 0xFF) }
                tiles[tile + 64] = UInt8(scale & 0xFF)
                tiles[tile + 65] = UInt8(scale >> 8)
                tiles[tile + 66] = UInt8(bias & 0xFF)
                tiles[tile + 67] = UInt8(bias >> 8)
            }
        }
        return tiles
    }

    private static func project(
        tiles: [UInt8], rows: Int, columns: Int, input: [Double]
    ) -> [Double] {
        let groups = columns / 64
        return (0..<rows).map { row in
            var total = 0.0
            for group in 0..<groups {
                let tile = (row * groups + group) * 68
                let scale = bfloat(UInt16(tiles[tile + 64]) | UInt16(tiles[tile + 65]) << 8)
                let bias = bfloat(UInt16(tiles[tile + 66]) | UInt16(tiles[tile + 67]) << 8)
                for d in 0..<64 {
                    total += (Double(tiles[tile + d]) * scale + bias) * input[group * 64 + d]
                }
            }
            return total
        }
    }

    private static func groupedNorm(
        _ input: [Double], gamma: [UInt16], dim: Int, streams: Int
    ) -> [Double] {
        (0..<streams).flatMap { stream in
            let base = stream * dim
            let sum = (0..<dim).reduce(0.0) { $0 + input[base + $1] * input[base + $1] }
            let inv = 1 / sqrt(sum / Double(dim) + 1e-6)
            return (0..<dim).map { input[base + $0] * inv * bfloat(gamma[base + $0]) }
        }
    }

    private static func bfloat(_ bits: UInt16) -> Double {
        Double(Float(bitPattern: UInt32(bits) << 16))
    }

    private func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        let ctx = try XCTUnwrap(context)
        let result = try ctx.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
        try values.withUnsafeBytes { _ = try memcpy(result.contents(), XCTUnwrap($0.baseAddress), $0.count) }
        return result
    }

    private func copy<T>(_ values: [T], to buffer: MTLBuffer) throws {
        try values.withUnsafeBytes { _ = try memcpy(buffer.contents(), XCTUnwrap($0.baseAddress), $0.count) }
    }

    private func floats(_ buffer: MTLBuffer, count: Int) throws -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
