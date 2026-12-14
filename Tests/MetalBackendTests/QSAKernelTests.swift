import Foundation
import Metal
import XCTest
@testable import MetalBackend

final class QSAKernelTests: XCTestCase {
    private var context: MetalContext?

    override func setUpWithError() throws {
        context = try MetalContext()
    }

    func testWeightedNormNeoXRoPEKV8AndOutputGateMatchCPUOracle() throws {
        let ctx = try XCTUnwrap(context)
        let heads = 2
        let kvHeads = 1
        let dim = 256
        let rotary = 64
        let positions = [0, 3]
        let cacheRows = try XCTUnwrap(positions.max()) + 1
        let groups = dim / 64
        var rng = SplitMix64(seed: 0xA11CE)
        let qNorm = (0..<dim).map { BF16.fromFloat(0.4 + Float($0 % 7) * 0.17) }
        let kNorm = (0..<dim).map { BF16.fromFloat(0.6 + Float($0 % 5) * 0.13) }
        let qNormB = try buffer(qNorm)
        let kNormB = try buffer(kNorm)
        let kCache = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * dim)
        let vCache = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * dim)
        let kScales = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * groups * 2)
        let kBiases = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * groups * 2)
        let vScales = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * groups * 2)
        let vBiases = try ctx.makeSharedBuffer(byteCount: cacheRows * kvHeads * groups * 2)
        var referenceQueries: [[Double]] = []
        var referenceKeys: [[Double]] = []
        var referenceValues: [[Double]] = []
        var finalGates: [Double] = []
        var finalQueryGateBuffer: MTLBuffer?

        for position in positions {
            let queryGate = (0..<(heads * 2 * dim)).map { _ in Float(rng.nextUnit() - 0.5) * 3 }
            let keys = (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 3 }
            let values = (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 2 }
            let queries = (0..<heads).map { Array(queryGate[$0 * 2 * dim..<($0 * 2 + 1) * dim]) }
            let expectedQ = Self.normRoPE(queries, weights: qNorm, position: position, rotary: rotary)
            let expectedK = Self.normRoPE([keys], weights: kNorm, position: position, rotary: rotary)[0]
            referenceQueries.append(contentsOf: expectedQ)
            referenceKeys.append(expectedK)
            referenceValues.append(values.map(Double.init))
            if position == positions.last {
                finalGates = (0..<heads).flatMap { h in
                    queryGate[((h * 2 + 1) * dim)..<((h * 2 + 2) * dim)].map(Double.init)
                }
            }

            let qgB = try buffer(queryGate)
            finalQueryGateBuffer = qgB
            let kB = try buffer(keys)
            let vB = try buffer(values)
            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeQSANormRoPEAndKV8Write(
                context: ctx, commandBuffer: cb,
                queryGate: qgB, k: kB, v: vB,
                qNormBF16: qNormB, kNormBF16: kNormB,
                kCache: kCache, kScales: kScales, kBiases: kBiases,
                vCache: vCache, vScales: vScales, vBiases: vBiases,
                numQHeads: heads, numKVHeads: kvHeads,
                headDim: dim, rotaryDim: rotary, position: position
            )
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            let actualQ = floats(qgB, count: heads * 2 * dim)
            let actualK = floats(kB, count: dim)
            for d in 0..<dim {
                XCTAssertEqual(Double(actualK[d]), expectedK[d], accuracy: 2e-5)
            }
            let expectedKQuant = try Self.affine(expectedK.map(Float.init), groups: groups)
            let actualKQ = kCache.contents().bindMemory(to: UInt8.self, capacity: cacheRows * dim)
            let actualKS = Self.halves(kScales, count: cacheRows * groups)
            let actualKB = Self.halves(kBiases, count: cacheRows * groups)
            let expectedVQuant = try Self.affine(values, groups: groups)
            let actualVQ = vCache.contents().bindMemory(to: UInt8.self, capacity: cacheRows * dim)
            let actualVS = Self.halves(vScales, count: cacheRows * groups)
            let actualVB = Self.halves(vBiases, count: cacheRows * groups)
            for d in 0..<dim {
                let group = d / 64
                let decodedK =
                    Float(actualKQ[position * dim + d]) * Float(actualKS[position * groups + group])
                    + Float(actualKB[position * groups + group])
                let expectedDecodedK =
                    Float(expectedKQuant.q[d]) * Float(expectedKQuant.scale[group])
                    + Float(expectedKQuant.bias[group])
                XCTAssertEqual(decodedK, expectedDecodedK, accuracy: 0.02)
                let decodedV =
                    Float(actualVQ[position * dim + d]) * Float(actualVS[position * groups + group])
                    + Float(actualVB[position * groups + group])
                let expectedDecodedV =
                    Float(expectedVQuant.q[d]) * Float(expectedVQuant.scale[group])
                    + Float(expectedVQuant.bias[group])
                XCTAssertEqual(decodedV, expectedDecodedV, accuracy: 0.02)
            }
            for h in 0..<heads {
                for d in 0..<dim {
                    XCTAssertEqual(Double(actualQ[h * 2 * dim + d]), expectedQ[h][d], accuracy: 2e-5)
                    XCTAssertEqual(actualQ[(h * 2 + 1) * dim + d], queryGate[(h * 2 + 1) * dim + d])
                }
            }
        }

        let keep: [UInt8] = (0..<cacheRows).map { positions.contains($0) ? 1 : 0 }
        let keepB = try buffer(keep)
        let outB = try ctx.makeSharedBuffer(byteCount: heads * dim * 4)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSASparseAttentionDecode(
            context: ctx, commandBuffer: cb,
            queryGate: try XCTUnwrap(finalQueryGateBuffer),
            kCache: kCache, kScales: kScales, kBiases: kBiases,
            vCache: vCache, vScales: vScales, vBiases: vBiases,
            keep: keepB, out: outB,
            numQHeads: heads, numKVHeads: kvHeads,
            headDim: dim, visibleKeys: cacheRows
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let actualOut = floats(outB, count: heads * dim)
        let quantizedKeys = try referenceKeys.map { try Self.affine($0.map(Float.init), groups: groups) }
        let quantizedValues = try referenceValues.map { try Self.affine($0.map(Float.init), groups: groups) }
        for h in 0..<heads {
            let query = Array(referenceQueries.suffix(heads))[h]
            let scores = positions.indices.map { t in
                let dot = (0..<dim).reduce(0.0) { partial, d in
                    let key =
                        Double(quantizedKeys[t].q[d]) * Double(Float(quantizedKeys[t].scale[d / 64]))
                        + Double(Float(quantizedKeys[t].bias[d / 64]))
                    return partial + query[d] * key
                }
                return dot / sqrt(Double(dim))
            }
            let maximum = try XCTUnwrap(scores.max())
            let weights = scores.map { exp($0 - maximum) }
            let denominator = weights.reduce(0, +)
            for d in 0..<dim {
                let attention = positions.indices.reduce(0.0) { partial, t in
                    let value =
                        Double(quantizedValues[t].q[d]) * Double(Float(quantizedValues[t].scale[d / 64]))
                        + Double(Float(quantizedValues[t].bias[d / 64]))
                    return partial + weights[t] / denominator * value
                }
                let expected = attention / (1 + exp(-finalGates[h * dim + d]))
                XCTAssertEqual(Double(actualOut[h * dim + d]), expected, accuracy: 0.025)
            }
        }
    }

    func testSparseAttentionSingleLiteralKVRow() throws {
        let ctx = try XCTUnwrap(context)
        let dim = 64
        let queryGate = [Float](repeating: 0.5, count: dim) + [Float](repeating: 0, count: dim)
        let outB = try ctx.makeSharedBuffer(byteCount: dim * 4)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSASparseAttentionDecode(
            context: ctx, commandBuffer: cb,
            queryGate: try buffer(queryGate),
            kCache: try buffer([UInt8](repeating: 0, count: dim)),
            kScales: try buffer([Float16](repeating: 1, count: 1)),
            kBiases: try buffer([Float16](repeating: 0, count: 1)),
            vCache: try buffer([UInt8](repeating: 255, count: dim)),
            vScales: try buffer([Float16](repeating: 1.0 / 255.0, count: 1)),
            vBiases: try buffer([Float16](repeating: 0, count: 1)),
            keep: try buffer([UInt8(1)]), out: outB,
            numQHeads: 1, numKVHeads: 1, headDim: dim, visibleKeys: 1
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let expected = Float(Float16(1.0 / 255.0)) * 255 * 0.5
        for value in floats(outB, count: dim) {
            XCTAssertEqual(value, expected, accuracy: 1e-6)
        }
    }

    func testSparseAttentionTwoLiteralRowsUsesNormalizedSoftmax() throws {
        let ctx = try XCTUnwrap(context)
        let dim = 64
        let queryGate = [Float](repeating: 1, count: dim) + [Float](repeating: 0, count: dim)
        let keyScale = Float16(0.05 / 255)
        let firstValueScale = Float16(2.0 / 255)
        let secondValueScale = Float16(4.0 / 255)
        let outB = try ctx.makeSharedBuffer(byteCount: dim * 4)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSASparseAttentionDecode(
            context: ctx, commandBuffer: cb,
            queryGate: try buffer(queryGate),
            kCache: try buffer([UInt8](repeating: 0, count: dim) + [UInt8](repeating: 255, count: dim)),
            kScales: try buffer([Float16(0), keyScale]),
            kBiases: try buffer([Float16](repeating: 0, count: 2)),
            vCache: try buffer([UInt8](repeating: 255, count: 2 * dim)),
            vScales: try buffer([firstValueScale, secondValueScale]),
            vBiases: try buffer([Float16](repeating: 0, count: 2)),
            keep: try buffer([UInt8](repeating: 1, count: 2)), out: outB,
            numQHeads: 1, numKVHeads: 1, headDim: dim, visibleKeys: 2
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let firstScore = 0.0
        let secondScore = Double(Float(keyScale) * 255) * Double(dim) / sqrt(Double(dim))
        let firstWeight = exp(firstScore - secondScore)
        let expected =
            (firstWeight * Double(Float(firstValueScale) * 255) + Double(Float(secondValueScale) * 255))
            / (firstWeight + 1) * 0.5
        for value in floats(outB, count: dim) {
            XCTAssertEqual(Double(value), expected, accuracy: 1e-5)
        }
    }

    func testAffineKV8HandlesNegativeConstantZeroScaleAndPartialGroups() throws {
        let ctx = try XCTUnwrap(context)
        let dim = 70
        let groups = 2
        var keys = (0..<dim).map { Float($0 % 17) * 0.31 - 2.4 }
        var values = (0..<dim).map { Float($0 % 9) * -0.27 + 0.8 }
        for d in 64..<70 {
            keys[d] = 3.25
            values[d] = -4.5
        }
        let ones = [UInt16](repeating: BF16.fromFloat(1), count: dim)
        let normalizedKeys = Self.normRoPE([keys], weights: ones, position: 0, rotary: 0)[0].map(Float.init)
        let expectedK = try Self.affine(normalizedKeys, groups: groups)
        let expectedV = try Self.affine(values, groups: groups)
        let qg = [Float](repeating: 0, count: 2 * dim)
        let kCache = try ctx.makeSharedBuffer(byteCount: dim)
        let vCache = try ctx.makeSharedBuffer(byteCount: dim)
        let kScales = try ctx.makeSharedBuffer(byteCount: groups * 2)
        let kBiases = try ctx.makeSharedBuffer(byteCount: groups * 2)
        let vScales = try ctx.makeSharedBuffer(byteCount: groups * 2)
        let vBiases = try ctx.makeSharedBuffer(byteCount: groups * 2)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSANormRoPEAndKV8Write(
            context: ctx, commandBuffer: cb,
            queryGate: try buffer(qg), k: try buffer(keys), v: try buffer(values),
            qNormBF16: try buffer(ones), kNormBF16: try buffer(ones),
            kCache: kCache, kScales: kScales, kBiases: kBiases,
            vCache: vCache, vScales: vScales, vBiases: vBiases,
            numQHeads: 1, numKVHeads: 1,
            headDim: dim, rotaryDim: 0, position: 0
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        try Self.assertAffine(
            cache: kCache, scales: kScales, biases: kBiases,
            source: normalizedKeys, expected: expectedK
        )
        try Self.assertAffine(
            cache: vCache, scales: vScales, biases: vBiases,
            source: values, expected: expectedV
        )
        XCTAssertEqual(Self.halves(kScales, count: groups)[1], 0)
        XCTAssertEqual(Self.halves(vScales, count: groups)[1], 0)
    }

    func testIndexerPoolsRawKeysAndSumsFourIndependentReLUHeads() throws {
        let ctx = try XCTUnwrap(context)
        let count = 10
        let heads = 4
        let dim = 128
        let ratio = 4
        var rng = SplitMix64(seed: 0x1D3E)
        let raw = (0..<(count * dim)).map { _ in Float(rng.nextUnit() - 0.5) * 4 }
        let query = (0..<(heads * dim)).map { _ in Float(rng.nextUnit() - 0.5) * 3 }
        let qNorm = (0..<dim).map { BF16.fromFloat(0.5 + Float($0 % 9) * 0.11) }
        let kNorm = (0..<dim).map { BF16.fromFloat(0.7 + Float($0 % 6) * 0.09) }
        let blocks = (count + ratio - 1) / ratio
        let scoresB = try ctx.makeSharedBuffer(byteCount: blocks * 4)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSAIndexerPoolScore(
            context: ctx, commandBuffer: cb,
            qIdx: try buffer(query), rawKeys: try buffer(raw),
            qNormBF16: try buffer(qNorm), kNormBF16: try buffer(kNorm),
            scores: scoresB, seqLen: count, position: count - 1,
            numHeads: heads, headDim: dim, blockRatio: ratio
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let expectedQ = Self.normRoPE(
            (0..<heads).map { Array(query[$0 * dim..<($0 + 1) * dim]) },
            weights: qNorm, position: count - 1, rotary: dim
        )
        var pooled: [[Float]] = []
        for block in 0..<blocks {
            let first = block * ratio
            let last = min(first + ratio, count)
            pooled.append(
                (0..<dim).map { d in
                    (first..<last).reduce(0.0) { $0 + raw[$1 * dim + d] } / Float(last - first)
                })
        }
        let expectedScores = (0..<blocks).map { block in
            let key = Self.normRoPE([pooled[block]], weights: kNorm, position: block * ratio, rotary: dim)[0]
            return expectedQ.reduce(0.0) { total, head in
                let dot = (0..<dim).reduce(0.0) { $0 + head[$1] * key[$1] }
                return total + max(0, dot)
            }
        }
        let actual = floats(scoresB, count: blocks)
        for block in 0..<blocks {
            XCTAssertEqual(Double(actual[block]), expectedScores[block], accuracy: 2e-4)
        }
    }

    func testFinalizedPooledAndRaggedIndexerBlocksMatchLongContextSelectionReference() throws {
        let ctx = try XCTUnwrap(context)
        let finalized = 514
        let rawCount = 3
        let visible = finalized * 4 + rawCount
        let heads = 4
        let dim = 128
        let pooled = (0..<(finalized * dim)).map {
            Float16((Float(($0 * 17) % 31) - 15) * 0.015)
        }
        let raw = (0..<(rawCount * dim)).map {
            Float16((Float(($0 * 13) % 23) - 11) * 0.02)
        }
        let query = (0..<(heads * dim)).map { Float16((Float(($0 * 7) % 19) - 9) * 0.025) }
        let ones = [UInt16](repeating: BF16.fromFloat(1), count: dim)
        let blockCount = finalized + 1
        let scoresB = try ctx.makeSharedBuffer(byteCount: blockCount * 4)
        let keepB = try ctx.makeSharedBuffer(byteCount: visible)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSAIndexerPooledScore(
            context: ctx, commandBuffer: cb,
            qIdx: try buffer(query), pooledKeys: try buffer(pooled), rawCurrentKeys: try buffer(raw),
            qNormBF16: try buffer(ones), kNormBF16: try buffer(ones), scores: scoresB,
            finalizedBlocks: finalized, rawCount: rawCount, position: visible - 1,
            numHeads: heads, headDim: dim, blockRatio: 4
        )
        try MetalOps.encodeQSAIndexerSelect(
            context: ctx, commandBuffer: cb,
            scores: scoresB, keep: keepB, visibleKeys: visible, budget: 2_048, blockRatio: 4
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let expectedQuery = Self.fixedFP16IndexNormRoPE(
            query, heads: heads, dim: dim, position: visible - 1
        )
        var current = [Float16](repeating: 0, count: dim)
        for d in 0..<dim {
            current[d] = Float16((0..<rawCount).reduce(Float(0)) { $0 + Float(raw[$1 * dim + d]) } / Float(rawCount))
        }
        let expectedScores = (0..<blockCount).map { block -> Float in
            let key = block < finalized ? Array(pooled[(block * dim)..<((block + 1) * dim)]) : current
            let normed = Self.fixedFP16IndexNormRoPE(key, heads: 1, dim: dim, position: block * 4)[0]
            return expectedQuery.reduce(Float(0)) { total, head in
                var dot: Float = 0
                for d in 0..<dim { dot += head[d] * normed[d] }
                return total + max(0, dot)
            }
        }
        let actualScores = floats(scoresB, count: blockCount)
        for block in 0..<blockCount {
            XCTAssertEqual(actualScores[block], expectedScores[block], accuracy: 0.01, "block \(block)")
        }
        var expectedKeep = [UInt8](repeating: 0, count: visible)
        for cell in (visible / 4 * 4)..<visible { expectedKeep[cell] = 1 }
        let ranked = (0..<finalized).sorted {
            if expectedScores[$0] != expectedScores[$1] { return expectedScores[$0] > expectedScores[$1] }
            return $0 < $1
        }
        for block in ranked.prefix(512) {
            for offset in 0..<4 { expectedKeep[block * 4 + offset] = 1 }
        }
        let actualKeep = Array(
            UnsafeBufferPointer(
                start: keepB.contents().bindMemory(to: UInt8.self, capacity: visible), count: visible
            ))
        XCTAssertEqual(actualKeep, expectedKeep)
        XCTAssertEqual(actualKeep.reduce(0) { $0 + Int($1) }, 2_051)
    }

    private static func fixedFP16IndexNormRoPE(
        _ values: [Float16], heads: Int, dim: Int, position: Int
    ) -> [[Float]] {
        (0..<heads).map { head in
            let input = Array(values[(head * dim)..<((head + 1) * dim)]).map(Float.init)
            let sum = input.reduce(Float(0)) { $0 + $1 * $1 }
            var result = input.map { Float(Float16($0 / sqrt(sum / Float(dim) + 1e-6))) }
            for pair in 0..<(dim / 2) {
                let angle = Float(position) * Float(pow(10_000_000.0, -2.0 * Double(pair) / Double(dim)))
                let lower = result[pair], upper = result[pair + dim / 2]
                result[pair] = Float(Float16(lower * cos(angle) - upper * sin(angle)))
                result[pair + dim / 2] = Float(Float16(lower * sin(angle) + upper * cos(angle)))
            }
            return result
        }
    }

    func testIndexerSelectionMatchesDenseBoundaryTiesPartialBudgetAndRaggedTail() throws {
        let ctx = try XCTUnwrap(context)
        for visible in [2051, 2052, 2055] {
            let blocks = (visible + 3) / 4
            let scoresB = try buffer([Float](repeating: 2, count: blocks))
            let keepB = try ctx.makeSharedBuffer(byteCount: visible)
            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeQSAIndexerSelect(
                context: ctx, commandBuffer: cb,
                scores: scoresB, keep: keepB,
                visibleKeys: visible, budget: 2048, blockRatio: 4
            )
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)
            let pointer = keepB.contents().bindMemory(to: UInt8.self, capacity: visible)
            let keep = Array(UnsafeBufferPointer(start: pointer, count: visible))
            var expected = [UInt8](repeating: 0, count: visible)
            if visible <= 2051 {
                expected = [UInt8](repeating: 1, count: visible)
            } else {
                let complete = visible / 4 * 4
                for d in complete..<visible { expected[d] = 1 }
                var remaining = 2051 - (visible - complete)
                for block in 0..<(complete / 4) {
                    if remaining <= 0 { break }
                    let take = min(4, remaining)
                    for d in 0..<take { expected[block * 4 + d] = 1 }
                    remaining -= take
                }
            }
            XCTAssertEqual(keep, expected, "visible=\(visible)")
            XCTAssertEqual(keep.reduce(0) { $0 + Int($1) }, 2051)
        }
    }

    func testIndexerSelectionRanksDistinctScoresDescending() throws {
        let ctx = try XCTUnwrap(context)
        let visible = 2055
        let blockCount = (visible + 3) / 4
        let scores = (0..<blockCount).map { Float(($0 * 37) % blockCount) }
        let scoresB = try buffer(scores)
        let keepB = try ctx.makeSharedBuffer(byteCount: visible)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSAIndexerSelect(
            context: ctx, commandBuffer: cb,
            scores: scoresB, keep: keepB,
            visibleKeys: visible, budget: 2048, blockRatio: 4
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)
        let keep = Array(
            UnsafeBufferPointer(
                start: keepB.contents().bindMemory(to: UInt8.self, capacity: visible), count: visible
            ))
        var expected = [UInt8](repeating: 0, count: visible)
        for index in (visible / 4 * 4)..<visible { expected[index] = 1 }
        let ranked = (0..<(visible / 4)).sorted {
            if scores[$0] != scores[$1] { return scores[$0] > scores[$1] }
            return $0 < $1
        }
        var remaining = 2048
        for block in ranked where remaining > 0 {
            let take = min(4, remaining)
            for offset in 0..<take { expected[block * 4 + offset] = 1 }
            remaining -= take
        }
        XCTAssertEqual(keep, expected)
        XCTAssertNotEqual(scores, scores.sorted())
    }

    func testQSAVTileDecodeMatchesBaseKernelZeroULP() throws {
        let ctx = try XCTUnwrap(context)
        let hq = 6
        let hkv = 1
        let dim = 256
        let groups = 4
        let maxVisible = 600
        var rng = SplitMix64(seed: 0x51A0_2026)
        let queryGate = (0..<(hq * 2 * dim)).map { _ in Float(rng.nextUnit() - 0.5) * 2.4 }
        let kCacheBytes = (0..<(maxVisible * hkv * dim)).map { _ in UInt8(rng.next() & 0xFF) }
        let vCacheBytes = (0..<(maxVisible * hkv * dim)).map { _ in UInt8(rng.next() & 0xFF) }
        let kScales = (0..<(maxVisible * hkv * groups)).map { _ in Float16(0.005 + Float(rng.nextUnit()) * 0.04) }
        let kBiases = (0..<(maxVisible * hkv * groups)).map { _ in Float16(Float(rng.nextUnit() - 0.5) * 1.5) }
        let vScales = (0..<(maxVisible * hkv * groups)).map { _ in Float16(0.005 + Float(rng.nextUnit()) * 0.04) }
        let vBiases = (0..<(maxVisible * hkv * groups)).map { _ in Float16(Float(rng.nextUnit() - 0.5) * 1.5) }
        let keepOnes = [UInt8](repeating: 1, count: maxVisible)

        let qgB = try buffer(queryGate)
        let kCacheB = try buffer(kCacheBytes)
        let vCacheB = try buffer(vCacheBytes)
        let kScalesB = try buffer(kScales)
        let kBiasesB = try buffer(kBiases)
        let vScalesB = try buffer(vScales)
        let vBiasesB = try buffer(vBiases)
        let keepB = try buffer(keepOnes)
        let outRefB = try ctx.makeSharedBuffer(byteCount: hq * dim * 4)
        let outVTileB = try ctx.makeSharedBuffer(byteCount: hq * dim * 4)

        for visible in [1, 7, 12, 64, 129, 320, 576] {
            memset(outRefB.contents(), 0, hq * dim * 4)
            memset(outVTileB.contents(), 0, hq * dim * 4)
            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            do {
                let enc = try XCTUnwrap(cb.makeComputeCommandEncoder())
                var hqU = UInt32(hq)
                var hkvU = UInt32(hkv)
                var hdU = UInt32(dim)
                var visU = UInt32(visible)
                var flagsU = UInt32(1) // keepAll=true, 8way=false (base 2-sg reduction)
                enc.setComputePipelineState(ctx.qsaSparseAttentionDecodePSO)
                enc.setBuffer(qgB, offset: 0, index: 0)
                enc.setBuffer(kCacheB, offset: 0, index: 1)
                enc.setBuffer(kScalesB, offset: 0, index: 2)
                enc.setBuffer(kBiasesB, offset: 0, index: 3)
                enc.setBuffer(vCacheB, offset: 0, index: 4)
                enc.setBuffer(vScalesB, offset: 0, index: 5)
                enc.setBuffer(vBiasesB, offset: 0, index: 6)
                enc.setBuffer(keepB, offset: 0, index: 7)
                enc.setBuffer(outRefB, offset: 0, index: 8)
                enc.setBytes(&hqU, length: 4, index: 9)
                enc.setBytes(&hkvU, length: 4, index: 10)
                enc.setBytes(&hdU, length: 4, index: 11)
                enc.setBytes(&visU, length: 4, index: 12)
                enc.setBytes(&flagsU, length: 4, index: 13)
                enc.dispatchThreadgroups(
                    MTLSize(width: hq, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 256, height: 1, depth: 1)
                )

                enc.setComputePipelineState(ctx.qsaSparseAttentionDecodeVTilePSO)
                enc.setBuffer(qgB, offset: 0, index: 0)
                enc.setBuffer(kCacheB, offset: 0, index: 1)
                enc.setBuffer(kScalesB, offset: 0, index: 2)
                enc.setBuffer(kBiasesB, offset: 0, index: 3)
                enc.setBuffer(vCacheB, offset: 0, index: 4)
                enc.setBuffer(vScalesB, offset: 0, index: 5)
                enc.setBuffer(vBiasesB, offset: 0, index: 6)
                enc.setBuffer(outVTileB, offset: 0, index: 7)
                enc.setBytes(&hqU, length: 4, index: 8)
                enc.setBytes(&hkvU, length: 4, index: 9)
                enc.setBytes(&visU, length: 4, index: 10)
                enc.dispatchThreadgroups(
                    MTLSize(width: 4, height: hq, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
                )
                enc.endEncoding()
            }
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let refBits = Array(
                UnsafeBufferPointer(
                    start: outRefB.contents().bindMemory(to: UInt32.self, capacity: hq * dim),
                    count: hq * dim
                ))
            let vtileBits = Array(
                UnsafeBufferPointer(
                    start: outVTileB.contents().bindMemory(to: UInt32.self, capacity: hq * dim),
                    count: hq * dim
                ))
            XCTAssertEqual(vtileBits, refBits, "0-ULP mismatch at visible=\(visible)")
        }
    }
    private static func normRoPE(
        _ heads: [[Float]], weights: [UInt16], position: Int, rotary: Int
    ) -> [[Double]] {
        heads.map { head in
            let sum = head.reduce(0.0) { $0 + Double($1) * Double($1) }
            let inv = 1.0 / sqrt(sum / Double(head.count) + 1e-6)
            var result = head.indices.map { Double(head[$0]) * inv * Double(BF16.toFloat(weights[$0])) }
            for pair in 0..<(rotary / 2) {
                let angle = Double(position) * pow(10_000_000.0, -2.0 * Double(pair) / Double(rotary))
                let lower = result[pair]
                let upper = result[pair + rotary / 2]
                result[pair] = lower * cos(angle) - upper * sin(angle)
                result[pair + rotary / 2] = lower * sin(angle) + upper * cos(angle)
            }
            return result
        }
    }

    private static func affine(_ source: [Float], groups: Int) throws -> (q: [UInt8], scale: [Float16], bias: [Float16]) {
        var q = [UInt8](repeating: 0, count: source.count)
        var scales = [Float16](repeating: 0, count: groups)
        var biases = [Float16](repeating: 0, count: groups)
        for group in 0..<groups {
            let first = group * 64
            let last = min(first + 64, source.count)
            let lo = try XCTUnwrap(source[first..<last].min())
            let hi = try XCTUnwrap(source[first..<last].max())
            let scale = Float16(hi > lo ? (hi - lo) / 255 : 0)
            let bias = Float16(lo)
            scales[group] = scale
            biases[group] = bias
            if scale > 0 {
                for d in first..<last {
                    let value = (Double(source[d]) - Double(Float(bias))) / Double(Float(scale))
                    q[group * 64 + d - first] = UInt8(min(255, max(0, value.rounded(.toNearestOrEven))))
                }
            }
        }
        return (q, scales, biases)
    }

    private static func assertAffine(
        cache: MTLBuffer, scales: MTLBuffer, biases: MTLBuffer,
        source: [Float], expected: (q: [UInt8], scale: [Float16], bias: [Float16])
    ) throws {
        let q = cache.contents().bindMemory(to: UInt8.self, capacity: source.count)
        let s = halves(scales, count: expected.scale.count)
        let b = halves(biases, count: expected.bias.count)
        for group in expected.scale.indices {
            XCTAssertEqual(s[group], expected.scale[group])
            XCTAssertEqual(b[group], expected.bias[group])
        }
        for d in source.indices {
            XCTAssertEqual(q[d], expected.q[d])
            let decoded = Float(q[d]) * Float(s[d / 64]) + Float(b[d / 64])
            XCTAssertEqual(decoded, source[d], accuracy: max(0.02, Float(s[d / 64]) * 0.51))
        }
    }

    private func buffer<T>(_ values: [T]) throws -> MTLBuffer {
        let ctx = try XCTUnwrap(context)
        let result = try ctx.makeSharedBuffer(byteCount: values.count * MemoryLayout<T>.stride)
        try values.withUnsafeBytes { _ = try memcpy(result.contents(), XCTUnwrap($0.baseAddress), $0.count) }
        return result
    }

    private func floats(_ buffer: MTLBuffer, count: Int) -> [Float] {
        let pointer = buffer.contents().bindMemory(to: Float.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }

    private static func halves(_ buffer: MTLBuffer, count: Int) -> [Float16] {
        let pointer = buffer.contents().bindMemory(to: Float16.self, capacity: count)
        return Array(UnsafeBufferPointer(start: pointer, count: count))
    }
}
