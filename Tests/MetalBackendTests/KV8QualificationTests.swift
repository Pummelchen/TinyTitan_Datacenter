import Foundation
import Metal
import XCTest
@testable import MetalBackend

/// M2-3.f Separate TTDD KV8 Qualification Suite.
/// Proves affine group-64 KV8 reconstruction accuracy, FP16-vs-KV8 attention parity,
/// downstream argmax token agreement with no near-tie inversions, and 32K memory budget compliance.
final class KV8QualificationTests: XCTestCase {
    private var context: MetalContext?

    override func setUpWithError() throws {
        context = try MetalContext()
    }

    func testAffineKV8ReconstructionAccuracyAcrossDistributions() throws {
        let ctx = try XCTUnwrap(context)
        let dim = 256
        let groups = dim / 64
        let heads = 1
        let kvHeads = 1
        let rotary = 64
        let qNorm = (0..<dim).map { _ in BF16.fromFloat(1.0) }
        let kNorm = (0..<dim).map { _ in BF16.fromFloat(1.0) }
        let qNormB = try makeBuffer(qNorm)
        let kNormB = try makeBuffer(kNorm)

        var rng = SplitMix64(seed: 0x2026_1202)
        let distributions: [(String, [Float])] = [
            ("standard_normal", (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 4.0 }),
            ("outlier_heavy", (0..<dim).map { i in i % 37 == 0 ? Float(i % 2 == 0 ? 48.0 : -45.0) : Float(rng.nextUnit() - 0.5) * 1.5 }),
            ("all_zeros", [Float](repeating: 0, count: dim)),
            ("negative_constant", [Float](repeating: -7.25, count: dim)),
            ("near_zero", (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 1e-3 })
        ]

        let kCache = try ctx.makeSharedBuffer(byteCount: distributions.count * dim)
        let vCache = try ctx.makeSharedBuffer(byteCount: distributions.count * dim)
        let kScales = try ctx.makeSharedBuffer(byteCount: distributions.count * groups * 2)
        let kBiases = try ctx.makeSharedBuffer(byteCount: distributions.count * groups * 2)
        let vScales = try ctx.makeSharedBuffer(byteCount: distributions.count * groups * 2)
        let vBiases = try ctx.makeSharedBuffer(byteCount: distributions.count * groups * 2)

        for (pos, (label, values)) in distributions.enumerated() {
            let qg = [Float](repeating: 0.25, count: heads * 2 * dim)
            let qgB = try makeBuffer(qg)
            let kB = try makeBuffer(values)
            let vB = try makeBuffer(values)
            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeQSANormRoPEAndKV8Write(
                context: ctx, commandBuffer: cb,
                queryGate: qgB, k: kB, v: vB,
                qNormBF16: qNormB, kNormBF16: kNormB,
                kCache: kCache, kScales: kScales, kBiases: kBiases,
                vCache: vCache, vScales: vScales, vBiases: vBiases,
                numQHeads: heads, numKVHeads: kvHeads,
                headDim: dim, rotaryDim: rotary, position: pos
            )
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed, "KV8 write failed for \(label)")

            let vQ = vCache.contents().bindMemory(to: UInt8.self, capacity: distributions.count * dim)
            let vS = vScales.contents().bindMemory(to: Float16.self, capacity: distributions.count * groups)
            let vBia = vBiases.contents().bindMemory(to: Float16.self, capacity: distributions.count * groups)

            for g in 0..<groups {
                let scale = Float(vS[pos * groups + g])
                let bias = Float(vBia[pos * groups + g])
                XCTAssertTrue(scale.isFinite && bias.isFinite, "Non-finite scale/bias for \(label)")
                let tolerance = max(abs(scale) * 0.55 + 2e-3, 1e-3)
                for j in 0..<64 {
                    let d = g * 64 + j
                    let reconstructed = Float(vQ[pos * dim + d]) * scale + bias
                    XCTAssertTrue(reconstructed.isFinite, "Non-finite reconstructed value for \(label)")
                    XCTAssertEqual(
                        reconstructed, values[d], accuracy: tolerance,
                        "KV8 reconstruction drift for \(label) at d=\(d)"
                    )
                }
            }
        }
    }

    func testKV8vsFP16AttentionParityAndTokenAgreement() throws {
        let ctx = try XCTUnwrap(context)
        // Production 1/4-rank QSA shard geometry: 6 Q heads, 1 KV head, 256 headDim, 64 rotaryDim.
        let heads = 6
        let kvHeads = 1
        let dim = 256
        let rotary = 64
        let groups = dim / 64
        let seqLen = 64

        var rng = SplitMix64(seed: 0xC0FFEE)
        let qNorm = (0..<dim).map { BF16.fromFloat(0.75 + Float($0 % 9) * 0.05) }
        let kNorm = (0..<dim).map { BF16.fromFloat(0.80 + Float($0 % 7) * 0.04) }
        let qNormB = try makeBuffer(qNorm)
        let kNormB = try makeBuffer(kNorm)

        let kCache = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * dim)
        let vCache = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * dim)
        let kScales = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * groups * 2)
        let kBiases = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * groups * 2)
        let vScales = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * groups * 2)
        let vBiases = try ctx.makeSharedBuffer(byteCount: seqLen * kvHeads * groups * 2)

        var refKeys: [[Double]] = []
        var refValues: [[Double]] = []
        var finalQ: [[Double]] = []
        var finalGates: [[Double]] = []
        var finalQGBuf: MTLBuffer?

        for pos in 0..<seqLen {
            let qg = (0..<(heads * 2 * dim)).map { _ in Float(rng.nextUnit() - 0.5) * 2.5 }
            let k = (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 2.5 }
            let v = (0..<dim).map { _ in Float(rng.nextUnit() - 0.5) * 2.0 }

            let qgB = try makeBuffer(qg)
            let kB = try makeBuffer(k)
            let vB = try makeBuffer(v)
            let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
            try MetalOps.encodeQSANormRoPEAndKV8Write(
                context: ctx, commandBuffer: cb,
                queryGate: qgB, k: kB, v: vB,
                qNormBF16: qNormB, kNormBF16: kNormB,
                kCache: kCache, kScales: kScales, kBiases: kBiases,
                vCache: vCache, vScales: vScales, vBiases: vBiases,
                numQHeads: heads, numKVHeads: kvHeads,
                headDim: dim, rotaryDim: rotary, position: pos
            )
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            // Capture post-norm/RoPE reference K and FP16-rounded V
            let kPtr = kB.contents().bindMemory(to: Float.self, capacity: dim)
            refKeys.append((0..<dim).map { Double(kPtr[$0]) })
            refValues.append(v.map { Double(Float16($0)) })

            if pos == seqLen - 1 {
                finalQGBuf = qgB
                let qPtr = qgB.contents().bindMemory(to: Float.self, capacity: heads * 2 * dim)
                for h in 0..<heads {
                    let qBase = h * 2 * dim
                    let gBase = (h * 2 + 1) * dim
                    finalQ.append((0..<dim).map { Double(qPtr[qBase + $0]) })
                    finalGates.append((0..<dim).map { Double(qPtr[gBase + $0]) })
                }
            }
        }

        // Run GPU KV8 sparse attention selecting all seqLen positions
        let keepBuf = try makeBuffer([UInt8](repeating: 1, count: seqLen))
        let outBuf = try ctx.makeSharedBuffer(byteCount: heads * dim * 4)
        let cb = try XCTUnwrap(ctx.commandQueue.makeCommandBuffer())
        try MetalOps.encodeQSASparseAttentionDecode(
            context: ctx, commandBuffer: cb,
            queryGate: XCTUnwrap(finalQGBuf),
            kCache: kCache, kScales: kScales, kBiases: kBiases,
            vCache: vCache, vScales: vScales, vBiases: vBiases,
            keep: keepBuf,
            out: outBuf,
            numQHeads: heads, numKVHeads: kvHeads, headDim: dim,
            visibleKeys: seqLen
        )
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        // Independent FP64 reference attention over exact (unquantized) K/V
        let invSqrtD = 1.0 / sqrt(Double(dim))
        var refOut = [Double](repeating: 0, count: heads * dim)
        for h in 0..<heads {
            var scores = [Double](repeating: 0, count: seqLen)
            var maxScore = -Double.infinity
            for t in 0..<seqLen {
                var dot = 0.0
                for d in 0..<dim { dot += finalQ[h][d] * refKeys[t][d] }
                scores[t] = dot * invSqrtD
                if scores[t] > maxScore { maxScore = scores[t] }
            }
            var weights = [Double](repeating: 0, count: seqLen)
            var sumW = 0.0
            for t in 0..<seqLen {
                let w = exp(scores[t] - maxScore)
                weights[t] = w
                sumW += w
            }
            for d in 0..<dim {
                var acc = 0.0
                for t in 0..<seqLen { acc += (weights[t] / sumW) * refValues[t][d] }
                let gate = 1.0 / (1.0 + exp(-finalGates[h][d]))
                refOut[h * dim + d] = acc * gate
            }
        }

        let kv8Ptr = outBuf.contents().bindMemory(to: Float.self, capacity: heads * dim)
        var maxAbsErr = 0.0
        var dotProd = 0.0
        var normRef = 0.0
        var normKV8 = 0.0
        for i in 0..<(heads * dim) {
            let a = refOut[i]
            let b = Double(kv8Ptr[i])
            maxAbsErr = max(maxAbsErr, abs(a - b))
            dotProd += a * b
            normRef += a * a
            normKV8 += b * b
        }
        let cosine = dotProd / (sqrt(normRef) * sqrt(normKV8))
        XCTAssertGreaterThan(cosine, 0.9999, "KV8 attention cosine similarity too low: \(cosine)")
        XCTAssertLessThan(maxAbsErr, 1.5e-2, "KV8 attention max abs error too high: \(maxAbsErr)")

        // Verify downstream argmax token agreement across 32 deterministic vocabulary projections
        let vocab = 32
        var refLogits = [Double](repeating: 0, count: vocab)
        var kv8Logits = [Double](repeating: 0, count: vocab)
        for v in 0..<vocab {
            var rSum = 0.0
            var kSum = 0.0
            for i in 0..<(heads * dim) {
                let w = (rng.nextUnit() - 0.5) * 0.5
                rSum += refOut[i] * w
                kSum += Double(kv8Ptr[i]) * w
            }
            refLogits[v] = rSum
            kv8Logits[v] = kSum
        }
        let refBest = try XCTUnwrap(refLogits.indices.max(by: { refLogits[$0] < refLogits[$1] }))
        let kv8Best = try XCTUnwrap(kv8Logits.indices.max(by: { kv8Logits[$0] < kv8Logits[$1] }))
        XCTAssertEqual(kv8Best, refBest, "KV8 downstream argmax token disagreed with FP16 reference")
    }

    func testKV832KMemoryFootprintWithinSessionBudget() throws {
        let ctx = try XCTUnwrap(context)
        // 12 QSA layers, 32,768 positions, 1 local KV head/rank (2 global / 2 or 4-way), 256 headDim, K+V
        let qsaLayers = 12
        let maxContext = 32_768
        let localKVHeads = 1
        let headDim = 256
        let groups = headDim / 64

        let fp16BytesPerLayer = maxContext * localKVHeads * headDim * 2 * 2 // K + V in FP16
        let kv8DataBytesPerLayer = maxContext * localKVHeads * headDim * 2 // K + V in UInt8
        let kv8MetaBytesPerLayer = maxContext * localKVHeads * groups * 2 * 2 * 2 // scale+bias FP16 for K+V
        let kv8BytesPerLayer = kv8DataBytesPerLayer + kv8MetaBytesPerLayer

        let totalFP16Bytes = qsaLayers * fp16BytesPerLayer
        let totalKV8Bytes = qsaLayers * kv8BytesPerLayer
        let savingsRatio = 1.0 - Double(totalKV8Bytes) / Double(totalFP16Bytes)

        XCTAssertEqual(totalFP16Bytes, 12 * 32_768 * 256 * 4)
        XCTAssertEqual(totalKV8Bytes, 12 * 32_768 * 256 * 2 + 12 * 32_768 * 4 * 8)
        XCTAssertGreaterThan(savingsRatio, 0.46, "KV8 must save >46% vs FP16")
        XCTAssertLessThan(totalKV8Bytes, 256 * 1024 * 1024, "32K KV8 must fit within 256 MiB/node SessionState budget")

        // Verify live 32K single-layer Metal KV8 buffer allocation succeeds cleanly
        // with the complete production per-layer geometry: K and V caches plus
        // per-cache scale and bias buffers at the full 32K sequence length.
        let dataBytesPerCache = maxContext * localKVHeads * headDim
        let metadataBytesPerCache = maxContext * localKVHeads * groups * 2
        XCTAssertEqual(2 * dataBytesPerCache, kv8DataBytesPerLayer)
        XCTAssertEqual(4 * metadataBytesPerCache, kv8MetaBytesPerLayer)
        let kBuf = try ctx.makeSharedBuffer(byteCount: dataBytesPerCache)
        let vBuf = try ctx.makeSharedBuffer(byteCount: dataBytesPerCache)
        let kScales = try ctx.makeSharedBuffer(byteCount: metadataBytesPerCache)
        let kBiases = try ctx.makeSharedBuffer(byteCount: metadataBytesPerCache)
        let vScales = try ctx.makeSharedBuffer(byteCount: metadataBytesPerCache)
        let vBiases = try ctx.makeSharedBuffer(byteCount: metadataBytesPerCache)
        XCTAssertEqual(kBuf.length, dataBytesPerCache)
        XCTAssertEqual(vBuf.length, dataBytesPerCache)
        XCTAssertEqual(kScales.length, metadataBytesPerCache)
        XCTAssertEqual(kBiases.length, metadataBytesPerCache)
        XCTAssertEqual(vScales.length, metadataBytesPerCache)
        XCTAssertEqual(vBiases.length, metadataBytesPerCache)
        XCTAssertEqual(kBuf.length + vBuf.length, kv8DataBytesPerLayer)
        XCTAssertEqual(
            kScales.length + kBiases.length + vScales.length + vBiases.length,
            kv8MetaBytesPerLayer
        )
    }

    private func makeBuffer<T>(_ values: [T]) throws -> MTLBuffer {
        let ctx = try XCTUnwrap(context)
        let byteCount = max(1, values.count * MemoryLayout<T>.stride)
        let buf = try ctx.makeSharedBuffer(byteCount: byteCount)
        _ = try values.withUnsafeBytes { raw in
            try memcpy(buf.contents(), XCTUnwrap(raw.baseAddress), values.count * MemoryLayout<T>.stride)
        }
        return buf
    }
}
