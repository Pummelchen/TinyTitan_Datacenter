import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class RoutedHotExpertBenchmarkTests: XCTestCase {
    func testSingleExpertB8GateUpAndFullExpertBenchmark() throws {
        guard ProcessInfo.processInfo.environment["TTDD_ROUTED_HOT_BENCHMARK"] == "1" else {
            throw XCTSkip("set TTDD_ROUTED_HOT_BENCHMARK=1 to run the feasibility timing")
        }
        let context = try MetalContext()
        var rng = SplitMix64(seed: 0x51A7E)
        let tokens = 8
        let channels = Int(
            ProcessInfo.processInfo.environment["TTDD_ROUTED_HOT_CHANNELS"] ?? "192"
        ) ?? 192
        let hidden = 2_560
        let gate = Self.makeQ4Matrix(rows: channels, columns: hidden, rng: &rng)
        let up = Self.makeQ4Matrix(rows: channels, columns: hidden, rng: &rng)
        let down = Self.makeQ4Matrix(rows: hidden, columns: channels, rng: &rng)
        let rowBytes = hidden / 64 * 36
        var slab: [UInt8] = []
        slab.reserveCapacity(channels * 2 * rowBytes + down.count)
        for row in 0..<channels {
            slab.append(contentsOf: gate[(row * rowBytes)..<((row + 1) * rowBytes)])
            slab.append(contentsOf: up[(row * rowBytes)..<((row + 1) * rowBytes)])
        }
        let gateUpBytes = slab.count
        slab.append(contentsOf: down)

        let routes = (0..<tokens).map { _ in
            [PrefillExpertRoute(expertID: 1, routingWeight: 1)]
        }
        let plan = try PrefillExpertBatchPlan(
            tokenRoutes: routes,
            availableSlices: [
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: 0,
                    downByteOffset: UInt64(gateUpBytes),
                    expertID: 1,
                    channelCount: UInt32(channels))
            ])
        let batch = try PrefillExpertBatchBuffers(
            context: context, plan: plan, hiddenDim: hidden)
        let input = (0..<(tokens * hidden)).map { index in
            Float((index % 31) - 15) * 0.015625
        }
        let slabBuffer = try Self.buffer(slab, context: context)
        let inputBuffer = try Self.buffer(input, context: context)
        let outputBuffer = try Self.buffer(
            [Float](repeating: 0, count: tokens * hidden), context: context)

        func gateUpOnly() throws {
            let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            guard let encoder = context.makeDecodeComputeEncoder(command) else {
                throw MetalBackendError.encoderCreationFailed
            }
            var columns = UInt32(hidden)
            encoder.setComputePipelineState(context.prefillQ4GateUpPSO)
            encoder.setBuffer(slabBuffer, offset: 0, index: 0)
            encoder.setBuffer(batch.slices, offset: 0, index: 1)
            encoder.setBuffer(inputBuffer, offset: 0, index: 2)
            encoder.setBuffer(batch.hidden, offset: 0, index: 3)
            encoder.setBuffer(batch.expertHitOffsets, offset: 0, index: 4)
            encoder.setBuffer(batch.hits, offset: 0, index: 5)
            encoder.setBytes(&columns, length: 4, index: 6)
            encoder.dispatchThreadgroups(
                MTLSize(width: (plan.maxChannelCount + 3) / 4, height: plan.slices.count, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1))
            encoder.endEncoding()
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }

        func fullExpert() throws {
            let command = try XCTUnwrap(context.commandQueue.makeCommandBuffer())
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: context,
                commandBuffer: command,
                slab: slabBuffer,
                batch: batch,
                x: inputBuffer,
                out: outputBuffer,
                hiddenDim: hidden)
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }

        try gateUpOnly()
        try fullExpert()
        for _ in 0..<10 {
            try gateUpOnly()
            try fullExpert()
        }
        let iterations = 100
        var gateUpSamples: [Double] = []
        var fullSamples: [Double] = []
        gateUpSamples.reserveCapacity(iterations)
        fullSamples.reserveCapacity(iterations)
        for _ in 0..<iterations {
            var start = DispatchTime.now().uptimeNanoseconds
            try gateUpOnly()
            gateUpSamples.append(
                Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0)
            start = DispatchTime.now().uptimeNanoseconds
            try fullExpert()
            fullSamples.append(
                Double(DispatchTime.now().uptimeNanoseconds - start) / 1_000_000.0)
        }

        let report: [String: Any] = [
            "tokens": tokens,
            "channels": channels,
            "hidden": hidden,
            "iterations": iterations,
            "gateUpOnlyMedianMs": Self.median(gateUpSamples),
            "gateUpOnlyMeanMs": gateUpSamples.reduce(0, +) / Double(iterations),
            "fullExpertMedianMs": Self.median(fullSamples),
            "fullExpertMeanMs": fullSamples.reduce(0, +) / Double(iterations),
        ]
        let data = try JSONSerialization.data(withJSONObject: report, options: [.sortedKeys])
        print(String(decoding: data, as: UTF8.self))
    }

    private static func median(_ values: [Double]) -> Double {
        let ordered = values.sorted()
        return ordered[ordered.count / 2]
    }

    private static func makeQ4Matrix(
        rows: Int, columns: Int, rng: inout SplitMix64
    ) -> [UInt8] {
        let groups = columns / 64
        var tiles = [UInt8](repeating: 0, count: rows * groups * 36)
        for row in 0..<rows {
            for group in 0..<groups {
                let base = (row * groups + group) * 36
                let scale = BF16.fromFloat(Float(0.001 + rng.nextUnit() * 0.009))
                let bias = BF16.fromFloat(Float((rng.nextUnit() - 0.5) * 0.04))
                for word in 0..<8 {
                    var packed = UInt32(0)
                    for lane in 0..<8 {
                        packed |= UInt32(rng.next() & 0xF) << UInt32(lane * 4)
                    }
                    for byte in 0..<4 {
                        tiles[base + word * 4 + byte] = UInt8((packed >> UInt32(byte * 8)) & 0xFF)
                    }
                }
                tiles[base + 32] = UInt8(scale & 0xFF)
                tiles[base + 33] = UInt8(scale >> 8)
                tiles[base + 34] = UInt8(bias & 0xFF)
                tiles[base + 35] = UInt8(bias >> 8)
            }
        }
        return tiles
    }

    private static func buffer<T>(
        _ values: [T], context: MetalContext
    ) throws -> MTLBuffer {
        let result = try context.makeSharedBuffer(
            byteCount: values.count * MemoryLayout<T>.stride)
        values.withUnsafeBytes { raw in
            guard let base = raw.baseAddress else { return }
            memcpy(result.contents(), base, raw.count)
        }
        return result
    }
}
