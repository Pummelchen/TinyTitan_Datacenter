import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class PrefillGEMMTests: XCTestCase {
    private var context: MetalContext?

    override func setUpWithError() throws {
        context = try MetalContext()
    }

    func testInlineQ8GEMMShortAndRaggedChunksMatchFP64Oracle() throws {
        let ctx = try XCTUnwrap(context)
        var rng = SplitMix64(seed: 0x8A)
        let rows = 7
        let columns = 128
        let tiles = Self.makeQ8Tiles(rows: rows, columns: columns, rng: &rng)
        let maximumBatch = 9
        let input = (0..<(maximumBatch * columns)).map { _ in
            Float(rng.nextUnit() - 0.5) * 1.7
        }
        let tilePadding = 20
        let inputPadding = 32
        let outputPadding = 28
        let tileB = try Self.buffer(tiles, context: ctx, paddingBefore: tilePadding)
        let inputB = try Self.buffer(input, context: ctx, paddingBefore: inputPadding)

        for batch in [1, 2, 3, 5, 8, 9] {
            let outputB = try Self.buffer(
                [Float](repeating: -91, count: batch * rows),
                context: ctx,
                paddingBefore: outputPadding
            )
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: tileB, tilesOffset: tilePadding,
                x: inputB, xOffset: inputPadding,
                y: outputB, yOffset: outputPadding,
                rows: rows, cols: columns, tokenCount: batch
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)

            let actual = Self.floats(
                outputB, count: batch * rows, offset: outputPadding
            )
            let expected = Self.q8Oracle(
                tiles: tiles, input: input, rows: rows, columns: columns, batch: batch
            )
            var maximumError = 0.0
            for index in expected.indices {
                let error = abs(Double(actual[index]) - expected[index])
                maximumError = max(maximumError, error)
                XCTAssertEqual(
                    Double(actual[index]), expected[index], accuracy: 3e-4,
                    "batch=\(batch), index=\(index)"
                )
            }
            print("Q8_ORACLE_MAX_ABS batch=\(batch) error=\(maximumError)")
        }
    }

    func testInlineQ8GEMMAdjacent2051And2052InputRowsMatchOracle() throws {
        let ctx = try XCTUnwrap(context)
        var rng = SplitMix64(seed: 0x2051)
        let rows = 5
        let columns = 64
        let residentTokens = 2053
        let tiles = Self.makeQ8Tiles(rows: rows, columns: columns, rng: &rng)
        let input = (0..<(residentTokens * columns)).map { _ in
            Float(rng.nextUnit() - 0.5)
        }
        let tileB = try Self.buffer(tiles, context: ctx)
        let inputB = try Self.buffer(input, context: ctx)

        for position in [2051, 2052] {
            let outputB = try Self.buffer([Float](repeating: 0, count: rows), context: ctx)
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: tileB,
                x: inputB, xOffset: position * columns * MemoryLayout<Float>.stride,
                y: outputB,
                rows: rows, cols: columns, tokenCount: 1
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let actual = Self.floats(outputB, count: rows)
            let expected = Self.q8Oracle(
                tiles: tiles,
                input: Array(input[(position * columns)..<((position + 1) * columns)]),
                rows: rows, columns: columns, batch: 1
            )
            for row in 0..<rows {
                XCTAssertEqual(Double(actual[row]), expected[row], accuracy: 2e-4)
            }
        }
    }

    func testInlineQ8GEMMIsBitwiseDeterministic() throws {
        let ctx = try XCTUnwrap(context)
        var rng = SplitMix64(seed: 0xD37E)
        let rows = 19
        let columns = 192
        let batch = 6
        let tiles = Self.makeQ8Tiles(rows: rows, columns: columns, rng: &rng)
        let input = (0..<(batch * columns)).map { _ in Float(rng.nextUnit() - 0.5) * 3 }
        let output = try Self.buffer([Float](repeating: 0, count: batch * rows), context: ctx)

        for _ in 0..<2 {
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: try Self.buffer(tiles, context: ctx),
                x: try Self.buffer(input, context: ctx),
                y: output, rows: rows, cols: columns, tokenCount: batch
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let first = Self.floats(output, count: batch * rows)

            let secondCommand = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: secondCommand,
                tiles: try Self.buffer(tiles, context: ctx),
                x: try Self.buffer(input, context: ctx),
                y: output, rows: rows, cols: columns, tokenCount: batch
            )
            secondCommand.commit()
            secondCommand.waitUntilCompleted()
            XCTAssertEqual(secondCommand.status, .completed)
            XCTAssertEqual(Self.floats(output, count: batch * rows), first)
        }
    }

    func testInlineQ8GEMMRejectsInvalidShapesAndShortBuffers() throws {
        let ctx = try XCTUnwrap(context)
        let tiles = try ctx.makeSharedBuffer(byteCount: 68)
        let input = try ctx.makeSharedBuffer(byteCount: 64 * 4)
        let output = try ctx.makeSharedBuffer(byteCount: 4)
        let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())

        for (rows, columns, batch) in [(0, 64, 1), (1, 0, 1), (1, 65, 1), (1, 64, 0), (-1, 64, 1)] {
            XCTAssertThrowsError(
                try MetalOps.encodeInlineQ8GEMM(
                    context: ctx, commandBuffer: command,
                    tiles: tiles, x: input, y: output,
                    rows: rows, cols: columns, tokenCount: batch
                )
            ) { error in
                guard case MetalBackendError.invalidShape = error else {
                    return XCTFail("unexpected error: \(error)")
                }
            }
        }
        XCTAssertThrowsError(
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: tiles, x: input, y: output,
                rows: 2, cols: 64, tokenCount: 1
            ))
        XCTAssertThrowsError(
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: tiles, x: input, xOffset: 1, y: output,
                rows: 1, cols: 64, tokenCount: 1
            ))
        XCTAssertThrowsError(
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command,
                tiles: tiles, x: input, y: output, yOffset: 3,
                rows: 1, cols: 64, tokenCount: 1
            ))
    }

    func testSlicedQ4ExpertUnionDeduplicatesAndBoundsHiddenStorage() throws {
        let routes = [
            [PrefillExpertRoute(expertID: 7, routingWeight: 0.5), PrefillExpertRoute(expertID: 99, routingWeight: 0.25)],
            [PrefillExpertRoute(expertID: 7, routingWeight: 0.75), PrefillExpertRoute(expertID: 3, routingWeight: 0.5)],
            [PrefillExpertRoute(expertID: 3, routingWeight: 0.25), PrefillExpertRoute(expertID: 7, routingWeight: 0.5)]
        ]
        let available = [
            PrefillExpertSliceDescriptor(gateUpByteOffset: 0, downByteOffset: 0, expertID: 3, channelCount: 192),
            PrefillExpertSliceDescriptor(gateUpByteOffset: 0, downByteOffset: 0, expertID: 7, channelCount: 128)
        ]
        let plan = try PrefillExpertBatchPlan(tokenRoutes: routes, availableSlices: available)

        XCTAssertEqual(plan.tokenCount, 3)
        XCTAssertEqual(plan.slices.map(\.expertID), [7, 3])
        XCTAssertEqual(plan.maxChannelCount, 192)
        XCTAssertEqual(plan.hits.count, 5)
        XCTAssertEqual(plan.hiddenElementCount, 3 * 128 + 2 * 192)
        XCTAssertEqual(plan.expertHitOffsets, [0, 3, 5])
        XCTAssertEqual(plan.tokenRouteOffsets, [0, 2, 4, 6])
        XCTAssertEqual(plan.tokenRoutes[1].expertIndex, UInt32.max)
        XCTAssertEqual(plan.tokenRoutes[1].hiddenOffset, UInt32.max)
        XCTAssertEqual(MemoryLayout<PrefillExpertSliceDescriptor>.stride, 24)
        XCTAssertEqual(MemoryLayout<PrefillExpertHit>.stride, 16)
        XCTAssertEqual(MemoryLayout<PrefillTokenRouteDescriptor>.stride, 16)
    }

    func testSlicedQ4ExpertBatchShortRaggedChunksMatchFP64Oracle() throws {
        let ctx = try XCTUnwrap(context)
        var rng = SplitMix64(seed: 0x414)
        let columns = 128
        let routes = [
            [PrefillExpertRoute(expertID: 7, routingWeight: 0.5), PrefillExpertRoute(expertID: 99, routingWeight: 9)],
            [PrefillExpertRoute(expertID: 7, routingWeight: 0.75), PrefillExpertRoute(expertID: 3, routingWeight: 0.5)],
            [],
            [PrefillExpertRoute(expertID: 3, routingWeight: 0.25), PrefillExpertRoute(expertID: 7, routingWeight: 0.5)],
            [PrefillExpertRoute(expertID: 99, routingWeight: 8)]
        ]
        let specifications = [(UInt32(7), 128), (UInt32(3), 192)]
        var slab: [UInt8] = []
        var available: [PrefillExpertSliceDescriptor] = []
        for (expertID, channels) in specifications {
            let gate = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
            let up = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
            let down = Self.makeQ4Matrix(rows: columns, columns: channels, rng: &rng)
            let gateUpOffset = slab.count
            let rowBytes = columns / 64 * 36
            for row in 0..<channels {
                slab.append(contentsOf: gate[(row * rowBytes)..<((row + 1) * rowBytes)])
                slab.append(contentsOf: up[(row * rowBytes)..<((row + 1) * rowBytes)])
            }
            let downOffset = slab.count
            slab.append(contentsOf: down)
            available.append(
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: UInt64(gateUpOffset), downByteOffset: UInt64(downOffset),
                    expertID: expertID, channelCount: UInt32(channels)
                ))
        }
        let slabB = try Self.buffer(slab, context: ctx)

        for batch in 1...routes.count {
            let tokenRoutes = Array(routes.prefix(batch))
            let input = (0..<(batch * columns)).map { _ in Float(rng.nextUnit() - 0.5) * 0.8 }
            let plan = try PrefillExpertBatchPlan(tokenRoutes: tokenRoutes, availableSlices: available)
            let batchB = try PrefillExpertBatchBuffers(context: ctx, plan: plan)
            let outputB = try Self.buffer(
                [Float](repeating: -17, count: batch * columns), context: ctx
            )
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command,
                slab: slabB, batch: batchB,
                x: try Self.buffer(input, context: ctx), out: outputB,
                hiddenDim: columns
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)

            let actual = Self.floats(outputB, count: batch * columns)
            let expected = Self.q4Oracle(
                slab: slab, slices: available, tokenRoutes: tokenRoutes,
                input: input, columns: columns
            )
            var maximumError = 0.0
            for index in expected.indices {
                let error = abs(Double(actual[index]) - expected[index])
                maximumError = max(maximumError, error)
                XCTAssertEqual(
                    Double(actual[index]), expected[index], accuracy: 5e-4,
                    "batch=\(batch), index=\(index)")
            }
            print("Q4_ORACLE_MAX_ABS batch=\(batch) error=\(maximumError)")
        }
    }

    func testSlicedQ4ExpertBatchAllMissesWriteZero() throws {
        let ctx = try XCTUnwrap(context)
        let routes = [[PrefillExpertRoute(expertID: 44, routingWeight: 1)]]
        let plan = try PrefillExpertBatchPlan(tokenRoutes: routes, availableSlices: [])
        XCTAssertEqual(plan.hiddenElementCount, 0)
        let batch = try PrefillExpertBatchBuffers(context: ctx, plan: plan)
        let output = try Self.buffer([Float](repeating: 8, count: 64), context: ctx)
        let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeSlicedQ4ExpertBatch(
            context: ctx, commandBuffer: command,
            slab: try Self.buffer([UInt8](repeating: 0, count: 16), context: ctx),
            batch: batch,
            x: try Self.buffer([Float](repeating: 1, count: 64), context: ctx),
            out: output, hiddenDim: 64
        )
        command.commit()
        command.waitUntilCompleted()
        XCTAssertEqual(command.status, .completed)
        XCTAssertEqual(Self.floats(output, count: 64), [Float](repeating: 0, count: 64))
    }

    func testExpertBatchBuffersRejectPlanExceedingCapacity() throws {
        let ctx = try XCTUnwrap(context)
        let batch = try PrefillExpertBatchBuffers(
            context: ctx, maxTokens: 1, maxTopK: 1, maxChannels: 128, hiddenDim: 64)
        let slice = PrefillExpertSliceDescriptor(
            gateUpByteOffset: 0, downByteOffset: 0, expertID: 1, channelCount: 128)
        let plan = try PrefillExpertBatchPlan(
            tokenRoutes: [
                [PrefillExpertRoute(expertID: 1, routingWeight: 1)],
                [PrefillExpertRoute(expertID: 1, routingWeight: 1)]
            ],
            availableSlices: [slice]
        )
        XCTAssertThrowsError(try batch.update(plan: plan))
    }

    func testSlicedQ4ExpertBatchIsBitwiseDeterministicInTokenRouteOrder() throws {
        let ctx = try XCTUnwrap(context)
        var rng = SplitMix64(seed: 0xDE7)
        let columns = 64
        let channels = 192
        let gate = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
        let up = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
        let down = Self.makeQ4Matrix(rows: columns, columns: channels, rng: &rng)
        var slab: [UInt8] = []
        for row in 0..<channels {
            slab.append(contentsOf: gate[(row * 36)..<((row + 1) * 36)])
            slab.append(contentsOf: up[(row * 36)..<((row + 1) * 36)])
        }
        let downOffset = slab.count
        slab.append(contentsOf: down)
        let descriptors = [
            PrefillExpertSliceDescriptor(
                gateUpByteOffset: 0, downByteOffset: UInt64(downOffset), expertID: 1, channelCount: 192
            )
        ]
        let routes = [
            [PrefillExpertRoute(expertID: 1, routingWeight: 0.25)],
            [PrefillExpertRoute(expertID: 1, routingWeight: 0.75)]
        ]
        let plan = try PrefillExpertBatchPlan(tokenRoutes: routes, availableSlices: descriptors)
        let batch = try PrefillExpertBatchBuffers(context: ctx, plan: plan)
        let input = (0..<(2 * columns)).map { _ in Float(rng.nextUnit() - 0.5) }
        let slabB = try Self.buffer(slab, context: ctx)
        let inputB = try Self.buffer(input, context: ctx)
        let output = try Self.buffer([Float](repeating: 0, count: 2 * columns), context: ctx)
        var first: [Float] = []
        for iteration in 0..<2 {
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command, slab: slabB, batch: batch,
                x: inputB, out: output, hiddenDim: columns
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
            let current = Self.floats(output, count: 2 * columns)
            if iteration == 0 { first = current } else { XCTAssertEqual(current, first) }
        }
    }

    func testSlicedQ4ExpertBatchRejectsInvalidPlansAndBufferRanges() throws {
        let ctx = try XCTUnwrap(context)
        let duplicate = [
            PrefillExpertRoute(expertID: 1, routingWeight: 0.5),
            PrefillExpertRoute(expertID: 1, routingWeight: 0.25)
        ]
        let descriptor = PrefillExpertSliceDescriptor(
            gateUpByteOffset: 0, downByteOffset: 0, expertID: 1, channelCount: 128
        )
        XCTAssertThrowsError(try PrefillExpertBatchPlan(tokenRoutes: [duplicate], availableSlices: [descriptor]))
        XCTAssertThrowsError(try PrefillExpertBatchPlan(tokenRoutes: [], availableSlices: [descriptor]))
        XCTAssertThrowsError(try PrefillExpertBatchPlan(tokenRoutes: [[]], availableSlices: [descriptor, descriptor]))
        XCTAssertThrowsError(
            try PrefillExpertBatchPlan(
                tokenRoutes: [[PrefillExpertRoute(expertID: 1, routingWeight: 1)]],
                availableSlices: [
                    PrefillExpertSliceDescriptor(
                        gateUpByteOffset: 0, downByteOffset: 0, expertID: 1, channelCount: 64
                    )
                ]
            ))

        let plan = try PrefillExpertBatchPlan(
            tokenRoutes: [[PrefillExpertRoute(expertID: 1, routingWeight: 1)]],
            availableSlices: [descriptor]
        )
        let batch = try PrefillExpertBatchBuffers(context: ctx, plan: plan)
        let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        XCTAssertThrowsError(
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command,
                slab: try ctx.makeSharedBuffer(byteCount: 16), batch: batch,
                x: try Self.buffer([Float](repeating: 0, count: 64), context: ctx),
                out: try Self.buffer([Float](repeating: 0, count: 64), context: ctx), hiddenDim: 64
            ))
        XCTAssertThrowsError(
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command,
                slab: try ctx.makeSharedBuffer(byteCount: 64 * 1024), batch: batch,
                x: try Self.buffer([Float](repeating: 0, count: 32), context: ctx),
                out: try Self.buffer([Float](repeating: 0, count: 64), context: ctx), hiddenDim: 64
            ))
        XCTAssertThrowsError(
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command,
                slab: try ctx.makeSharedBuffer(byteCount: 64 * 1024), batch: batch,
                x: try Self.buffer([Float](repeating: 0, count: 65), context: ctx),
                out: try Self.buffer([Float](repeating: 0, count: 64), context: ctx), hiddenDim: 65
            ))
        let shiftedPlan = try PrefillExpertBatchPlan(
            tokenRoutes: [[PrefillExpertRoute(expertID: 1, routingWeight: 1)]],
            availableSlices: [
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: 4, downByteOffset: 4, expertID: 1, channelCount: 128
                )
            ]
        )
        XCTAssertThrowsError(
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command,
                slab: try ctx.makeSharedBuffer(byteCount: 64 * 1024), slabOffset: -4,
                batch: try PrefillExpertBatchBuffers(context: ctx, plan: shiftedPlan),
                x: try Self.buffer([Float](repeating: 0, count: 64), context: ctx),
                out: try Self.buffer([Float](repeating: 0, count: 64), context: ctx), hiddenDim: 64
            ))
    }

    func testInlineQ8GEMMPairedDecodeBenchmark() throws {
        let ctx = try XCTUnwrap(context)
        guard ProcessInfo.processInfo.environment["TTDD_PREFILL_BENCHMARK"] == "1" else {
            throw XCTSkip("set TTDD_PREFILL_BENCHMARK=1 to run performance evidence")
        }
        var rng = SplitMix64(seed: 0xBE4C)
        let batch = 128
        let rows = 256
        let columns = 2560
        let tiles = Self.makeQ8Tiles(rows: rows, columns: columns, rng: &rng)
        let input = (0..<(batch * columns)).map { _ in Float(rng.nextUnit() - 0.5) }
        let tilesB = try Self.buffer(tiles, context: ctx)
        let inputB = try Self.buffer(input, context: ctx)
        let decodeOut = try Self.buffer([Float](repeating: 0, count: batch * rows), context: ctx)
        let batchOut = try Self.buffer([Float](repeating: 0, count: batch * rows), context: ctx)

        func decode() throws {
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            for token in 0..<batch {
                try MetalOps.encodeInlineQ8GEMV(
                    context: ctx, commandBuffer: command, tiles: tilesB,
                    x: inputB, xOffset: token * columns * 4,
                    y: decodeOut, yOffset: token * rows * 4,
                    rows: rows, cols: columns
                )
            }
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }
        func batched() throws {
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeInlineQ8GEMM(
                context: ctx, commandBuffer: command, tiles: tilesB,
                x: inputB, y: batchOut, rows: rows, cols: columns, tokenCount: batch
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }
        try decode()
        try batched()
        XCTAssertEqual(Self.floats(decodeOut, count: batch * rows), Self.floats(batchOut, count: batch * rows))

        for round in 0..<7 {
            var decodeNS: UInt64 = 0
            var batchNS: UInt64 = 0
            if round % 2 == 0 {
                var start = DispatchTime.now().uptimeNanoseconds
                try decode()
                decodeNS = DispatchTime.now().uptimeNanoseconds - start
                start = DispatchTime.now().uptimeNanoseconds
                try batched()
                batchNS = DispatchTime.now().uptimeNanoseconds - start
            } else {
                var start = DispatchTime.now().uptimeNanoseconds
                try batched()
                batchNS = DispatchTime.now().uptimeNanoseconds - start
                start = DispatchTime.now().uptimeNanoseconds
                try decode()
                decodeNS = DispatchTime.now().uptimeNanoseconds - start
            }
            XCTAssertEqual(Self.floats(decodeOut, count: batch * rows), Self.floats(batchOut, count: batch * rows))
            print(
                "Q8_BENCH round=\(round) tokens=\(batch) rows=\(rows) K=\(columns) decode_ms=\(Double(decodeNS) / 1e6) batch_ms=\(Double(batchNS) / 1e6) speedup=\(Double(decodeNS) / Double(batchNS)) bit_exact=true"
            )
        }
    }

    func testSlicedQ4ExpertBatchPairedDecodeBenchmark() throws {
        let ctx = try XCTUnwrap(context)
        guard ProcessInfo.processInfo.environment["TTDD_PREFILL_BENCHMARK"] == "1" else {
            throw XCTSkip("set TTDD_PREFILL_BENCHMARK=1 to run performance evidence")
        }
        var rng = SplitMix64(seed: 0x4BEE)
        let tokenCount = 32
        let columns = 2560
        let expertCount = 10
        var slab: [UInt8] = []
        var slices: [PrefillExpertSliceDescriptor] = []
        var decodeDescriptors: [FusedSliceDescriptor] = []
        let weights = (0..<expertCount).map { Float(0.03 + Double($0) * 0.005) }
        for expert in 0..<expertCount {
            let channels = expert % 2 == 0 ? 128 : 192
            let gate = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
            let up = Self.makeQ4Matrix(rows: channels, columns: columns, rng: &rng)
            let down = Self.makeQ4Matrix(rows: columns, columns: channels, rng: &rng)
            let gateUpOffset = slab.count
            let rowBytes = columns / 64 * 36
            for row in 0..<channels {
                slab.append(contentsOf: gate[(row * rowBytes)..<((row + 1) * rowBytes)])
                slab.append(contentsOf: up[(row * rowBytes)..<((row + 1) * rowBytes)])
            }
            let downOffset = slab.count
            slab.append(contentsOf: down)
            slices.append(
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: UInt64(gateUpOffset), downByteOffset: UInt64(downOffset),
                    expertID: UInt32(expert), channelCount: UInt32(channels)
                ))
            decodeDescriptors.append(
                FusedSliceDescriptor(
                    gateUpByteOffset: UInt64(gateUpOffset), downByteOffset: UInt64(downOffset),
                    channelCount: UInt32(channels),
                    hiddenOffset: UInt32(decodeDescriptors.reduce(0) { $0 + Int($1.channelCount) }),
                    routingWeight: weights[expert]
                ))
        }
        let routes = (0..<tokenCount).map { _ in
            (0..<expertCount).map { PrefillExpertRoute(expertID: UInt32($0), routingWeight: weights[$0]) }
        }
        let plan = try PrefillExpertBatchPlan(tokenRoutes: routes, availableSlices: slices)
        let batch = try PrefillExpertBatchBuffers(context: ctx, plan: plan)
        let input = (0..<(tokenCount * columns)).map { _ in Float(rng.nextUnit() - 0.5) * 0.2 }
        let slabB = try Self.buffer(slab, context: ctx)
        let inputB = try Self.buffer(input, context: ctx)
        let descriptorsB = try Self.buffer(decodeDescriptors, context: ctx)
        let decodeInputs = try (0..<tokenCount).map { token in
            try Self.buffer(Array(input[(token * columns)..<((token + 1) * columns)]), context: ctx)
        }
        let decodeOutputs = try (0..<tokenCount).map { _ in
            try Self.buffer([Float](repeating: 0, count: columns), context: ctx)
        }
        let decodeHidden = try ctx.makeSharedBuffer(
            byteCount: decodeDescriptors.reduce(0) { $0 + Int($1.channelCount) } * 4
        )
        let batchOut = try Self.buffer([Float](repeating: 0, count: tokenCount * columns), context: ctx)

        func decode() throws {
            for token in 0..<tokenCount {
                let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
                try MetalOps.encodeFusedSlicedMoE(
                    context: ctx, commandBuffer: command, slab: slabB, descriptors: descriptorsB,
                    numSlots: expertCount, maxChannelCount: 192,
                    x: decodeInputs[token], hidden: decodeHidden, outVec: decodeOutputs[token],
                    hiddenDim: columns
                )
                command.commit()
                command.waitUntilCompleted()
                XCTAssertEqual(command.status, .completed)
            }
        }
        func batched() throws {
            let command = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: ctx, commandBuffer: command, slab: slabB, batch: batch,
                x: inputB, out: batchOut, hiddenDim: columns
            )
            command.commit()
            command.waitUntilCompleted()
            XCTAssertEqual(command.status, .completed)
        }
        func assertEqualOutputs() {
            let decodeValues = decodeOutputs.flatMap { Self.floats($0, count: columns) }
            XCTAssertEqual(decodeValues, Self.floats(batchOut, count: tokenCount * columns))
        }
        try decode()
        try batched()
        assertEqualOutputs()

        for round in 0..<7 {
            var decodeNS: UInt64 = 0
            var batchNS: UInt64 = 0
            if round % 2 == 0 {
                var start = DispatchTime.now().uptimeNanoseconds
                try decode()
                decodeNS = DispatchTime.now().uptimeNanoseconds - start
                start = DispatchTime.now().uptimeNanoseconds
                try batched()
                batchNS = DispatchTime.now().uptimeNanoseconds - start
            } else {
                var start = DispatchTime.now().uptimeNanoseconds
                try batched()
                batchNS = DispatchTime.now().uptimeNanoseconds - start
                start = DispatchTime.now().uptimeNanoseconds
                try decode()
                decodeNS = DispatchTime.now().uptimeNanoseconds - start
            }
            assertEqualOutputs()
            print(
                "Q4_BENCH round=\(round) tokens=\(tokenCount) union=\(plan.slices.count) hits=\(plan.hits.count) hidden_bytes=\(plan.hiddenElementCount * 4) decode_ms=\(Double(decodeNS) / 1e6) batch_ms=\(Double(batchNS) / 1e6) speedup=\(Double(decodeNS) / Double(batchNS)) bit_exact=true"
            )
        }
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
                    for lane in 0..<8 { packed |= UInt32(rng.next() & 0xF) << UInt32(lane * 4) }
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

    private static func q4Oracle(
        slab: [UInt8],
        slices: [PrefillExpertSliceDescriptor],
        tokenRoutes: [[PrefillExpertRoute]],
        input: [Float],
        columns: Int
    ) -> [Double] {
        func weight(base: Int, lane: Int) -> Double {
            let wordBase = base + lane / 8 * 4
            let word =
                UInt32(slab[wordBase]) | UInt32(slab[wordBase + 1]) << 8
                | UInt32(slab[wordBase + 2]) << 16 | UInt32(slab[wordBase + 3]) << 24
            let quantized = (word >> UInt32(lane % 8 * 4)) & 0xF
            let scaleBits = UInt16(slab[base + 32]) | UInt16(slab[base + 33]) << 8
            let biasBits = UInt16(slab[base + 34]) | UInt16(slab[base + 35]) << 8
            return Double(quantized) * Double(BF16.toFloat(scaleBits)) + Double(BF16.toFloat(biasBits))
        }

        var output = [Double](repeating: 0, count: tokenRoutes.count * columns)
        for (token, routes) in tokenRoutes.enumerated() {
            for route in routes {
                guard let slice = slices.first(where: { $0.expertID == route.expertID }) else { continue }
                let channels = Int(slice.channelCount)
                let inputGroups = columns / 64
                let rowBytes = inputGroups * 36
                var hidden = [Double](repeating: 0, count: channels)
                for channel in 0..<channels {
                    var gate = 0.0
                    var up = 0.0
                    let gateRow = Int(slice.gateUpByteOffset) + channel * 2 * rowBytes
                    let upRow = gateRow + rowBytes
                    for group in 0..<inputGroups {
                        for lane in 0..<64 {
                            let x = Double(input[token * columns + group * 64 + lane])
                            gate += weight(base: gateRow + group * 36, lane: lane) * x
                            up += weight(base: upRow + group * 36, lane: lane) * x
                        }
                    }
                    hidden[channel] = gate / (1 + exp(-gate)) * up
                }
                let downGroups = channels / 64
                for column in 0..<columns {
                    var down = 0.0
                    let row = Int(slice.downByteOffset) + column * downGroups * 36
                    for group in 0..<downGroups {
                        for lane in 0..<64 {
                            down +=
                                weight(base: row + group * 36, lane: lane)
                                * hidden[group * 64 + lane]
                        }
                    }
                    output[token * columns + column] += Double(route.routingWeight) * down
                }
            }
        }
        return output
    }

    private static func makeQ8Tiles(
        rows: Int, columns: Int, rng: inout SplitMix64
    ) -> [UInt8] {
        let groups = columns / 64
        var tiles = [UInt8](repeating: 0, count: rows * groups * 68)
        for row in 0..<rows {
            for group in 0..<groups {
                let base = (row * groups + group) * 68
                let scale = BF16.fromFloat(Float(0.002 + rng.nextUnit() * 0.025))
                let bias = BF16.fromFloat(Float((rng.nextUnit() - 0.5) * 0.12))
                for index in 0..<64 { tiles[base + index] = UInt8(rng.next() & 0xFF) }
                tiles[base + 64] = UInt8(scale & 0xFF)
                tiles[base + 65] = UInt8(scale >> 8)
                tiles[base + 66] = UInt8(bias & 0xFF)
                tiles[base + 67] = UInt8(bias >> 8)
            }
        }
        return tiles
    }

    private static func q8Oracle(
        tiles: [UInt8], input: [Float], rows: Int, columns: Int, batch: Int
    ) -> [Double] {
        let groups = columns / 64
        var output = [Double](repeating: 0, count: batch * rows)
        for token in 0..<batch {
            for row in 0..<rows {
                var total = 0.0
                for group in 0..<groups {
                    let base = (row * groups + group) * 68
                    let scaleBits = UInt16(tiles[base + 64]) | UInt16(tiles[base + 65]) << 8
                    let biasBits = UInt16(tiles[base + 66]) | UInt16(tiles[base + 67]) << 8
                    let scale = Double(BF16.toFloat(scaleBits))
                    let bias = Double(BF16.toFloat(biasBits))
                    for lane in 0..<64 {
                        let weight = Double(tiles[base + lane]) * scale + bias
                        total += weight * Double(input[token * columns + group * 64 + lane])
                    }
                }
                output[token * rows + row] = total
            }
        }
        return output
    }

    private static func buffer<T>(
        _ values: [T], context: MetalContext, paddingBefore: Int = 0
    ) throws -> MTLBuffer {
        let result = try context.makeSharedBuffer(
            byteCount: paddingBefore + values.count * MemoryLayout<T>.stride
        )
        try values.withUnsafeBytes {
            _ = try memcpy(result.contents() + paddingBefore, XCTUnwrap($0.baseAddress), $0.count)
        }
        return result
    }

    private static func floats(_ buffer: MTLBuffer, count: Int, offset: Int = 0) -> [Float] {
        let pointer = (buffer.contents() + offset).bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
