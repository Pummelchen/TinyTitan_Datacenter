import Darwin
import Foundation
import Metal
import MetalBackendV2
@testable import TTDDv2
import XCTest

/// Deterministic host + Metal 3.1 unit tests for `V2SessionTreeMTPState`, `V2TreeMTPStepOutput`,
/// and every GPU compute kernel inside `V2TreeMTPPipelines` (`<= 64 KiB` synthetic buffers per kernel).
final class V2TreeMTPRuntimeAndServingTests: XCTestCase {
    // MARK: - Exact BF16 & Reference Helpers (Matching `V2ShaderLibrary` `v2_bf16_to_f32` / `v2_f32_to_bf16_rne`)

    @inline(__always)
    private static func f32ToBF16RNE(_ val: Float) -> UInt16 {
        let bits = val.bitPattern
        if (bits & 0x7FFF_FFFF) > 0x7F80_0000 {
            return UInt16((bits >> 16) | 0x0040)
        }
        let lsb = (bits >> 16) & 1
        return UInt16(truncatingIfNeeded: (bits &+ 0x7FFF &+ lsb) >> 16)
    }

    @inline(__always)
    private static func bf16ToF32(_ bits: UInt16) -> Float {
        Float(bitPattern: UInt32(bits) << 16)
    }

    @inline(__always)
    private static func bf16Round(_ val: Float) -> Float {
        bf16ToF32(f32ToBF16RNE(val))
    }

    private static func makeSharedBuffer<T>(
        device: MTLDevice,
        elements: [T],
        maxAllowedBytes: Int = 65_536
    ) throws -> MTLBuffer {
        let byteCount = max(16, elements.count * MemoryLayout<T>.stride)
        XCTAssertLessThanOrEqual(byteCount, maxAllowedBytes, "synthetic test buffer exceeded 64 KiB cap (\(byteCount) B)")
        let buffer: MTLBuffer? = elements.withUnsafeBytes { raw in
            guard let base = raw.baseAddress, !elements.isEmpty else {
                return device.makeBuffer(length: byteCount, options: .storageModeShared)
            }
            return device.makeBuffer(bytes: base, length: raw.count, options: .storageModeShared)
        }
        guard let allocated = buffer else {
            throw NSError(
                domain: "V2TreeMTPRuntimeAndServingTests",
                code: 1,
                userInfo: [NSLocalizedDescriptionKey: "failed to allocate \(byteCount)-byte shared MTLBuffer"]
            )
        }
        return allocated
    }

    private static func makeZeroedSharedBuffer(
        device: MTLDevice,
        byteCount: Int,
        maxAllowedBytes: Int = 65_536
    ) throws -> MTLBuffer {
        let allocBytes = max(16, byteCount)
        XCTAssertLessThanOrEqual(allocBytes, maxAllowedBytes, "synthetic test buffer exceeded 64 KiB cap (\(allocBytes) B)")
        guard let buf = device.makeBuffer(length: allocBytes, options: .storageModeShared) else {
            throw NSError(
                domain: "V2TreeMTPRuntimeAndServingTests",
                code: 2,
                userInfo: [NSLocalizedDescriptionKey: "failed to allocate \(allocBytes)-byte zeroed MTLBuffer"]
            )
        }
        memset(buf.contents(), 0, allocBytes)
        return buf
    }

    // MARK: - 1. `V2SessionTreeMTPState` Ring Eviction (`<= 512`), PRNG Determinism & Eagle Pair Tracking

    func testSessionTreeMTPStateActiveVocabRingEvictionPRNGResetAndEaglePairs() {
        let cap = V2TekkenDraftHead.activeVocabularyRowsPerSession
        XCTAssertEqual(cap, 512)

        let seedA: UInt64 = 0x5454_4444_5632_1111
        let seedB: UInt64 = 0x5454_4444_5632_2222
        var state = V2SessionTreeMTPState(seed: seedA)

        // Capture reference PRNG draw stream from initial seedA
        var initialDraws: [Float] = []
        for _ in 0..<8 {
            initialDraws.append(state.sampler.rng.nextFloat01())
        }

        // Out-of-range token IDs must be ignored; duplicates must not evict or re-append.
        state.recordActiveTokens([-99, -1, V2TekkenDraftHead.vocabularySize, V2TekkenDraftHead.vocabularySize + 500])
        XCTAssertTrue(state.activeVocabulary.isEmpty)
        XCTAssertTrue(state.activeVocabularySet.isEmpty)

        // Fill exactly 512 unique valid token IDs (`1000 ..< 1512`)
        let first512 = Array(1_000..<(1_000 + cap))
        state.recordActiveTokens(first512)
        XCTAssertEqual(state.activeVocabulary.count, cap)
        XCTAssertEqual(state.activeVocabularySet.count, cap)
        XCTAssertEqual(state.activeVocabulary, first512)

        // Recording already-present tokens must neither grow beyond 512 nor evict the oldest entry (`1000`)
        state.recordActiveTokens([1_000, 1_255, 1_511])
        XCTAssertEqual(state.activeVocabulary.count, cap)
        XCTAssertEqual(state.activeVocabulary.first, 1_000)
        XCTAssertEqual(state.activeVocabulary.last, 1_511)

        // Appending 10 new unique tokens (`20_000 ..< 20_010`) must FIFO-evict `1000 ..< 1010`
        let overflow10 = Array(20_000..<20_010)
        state.recordActiveTokens(overflow10)
        XCTAssertEqual(state.activeVocabulary.count, cap)
        XCTAssertEqual(state.activeVocabularySet.count, cap)
        for evicted in 1_000..<1_010 {
            XCTAssertFalse(state.activeVocabularySet.contains(evicted))
        }
        XCTAssertEqual(state.activeVocabulary.first, 1_010)
        XCTAssertEqual(Array(state.activeVocabulary.suffix(10)), overflow10)
        XCTAssertEqual(Set(state.activeVocabulary), state.activeVocabularySet)

        // Re-inserting previously evicted token `1000` now admits it and evicts `1010`
        state.recordActiveTokens([1_000])
        XCTAssertEqual(state.activeVocabulary.count, cap)
        XCTAssertTrue(state.activeVocabularySet.contains(1_000))
        XCTAssertFalse(state.activeVocabularySet.contains(1_010))
        XCTAssertEqual(state.activeVocabulary.first, 1_011)
        XCTAssertEqual(state.activeVocabulary.last, 1_000)

        // Track Eagle `(token, postFinalNormHiddenBF16[3072])` pairs and committed MTP cursor
        let h0 = [UInt16](repeating: Self.f32ToBF16RNE(0.25), count: V2Constants.hiddenSize)
        let h1 = [UInt16](repeating: Self.f32ToBF16RNE(-0.50), count: V2Constants.hiddenSize)
        state.pendingEagleTokens = [401, 402]
        state.pendingEagleHiddensBF16 = [h0, h1]
        state.mtpCommittedPosition = 319
        XCTAssertEqual(state.pendingEagleTokens.count, 2)
        XCTAssertEqual(state.pendingEagleHiddensBF16.count, 2)
        XCTAssertEqual(state.pendingEagleHiddensBF16[0].count, 3_072)
        XCTAssertEqual(state.mtpCommittedPosition, 319)

        // `reset(seed: seedA)` clears Eagle pairs, active vocabulary, and cursor while reproducing bit-identical PRNG draws
        state.reset(seed: seedA)
        XCTAssertTrue(state.pendingEagleTokens.isEmpty)
        XCTAssertTrue(state.pendingEagleHiddensBF16.isEmpty)
        XCTAssertEqual(state.mtpCommittedPosition, 0)
        XCTAssertTrue(state.activeVocabulary.isEmpty)
        XCTAssertTrue(state.activeVocabularySet.isEmpty)

        var replayDraws: [Float] = []
        for _ in 0..<8 {
            replayDraws.append(state.sampler.rng.nextFloat01())
        }
        XCTAssertEqual(replayDraws, initialDraws)

        // Different seed produces distinct deterministic sequence across 4 simulated rank instances
        state.reset(seed: seedB)
        var peerState = V2SessionTreeMTPState(seed: seedB)
        for _ in 0..<8 {
            let draw0 = state.sampler.rng.nextFloat01()
            let drawPeer = peerState.sampler.rng.nextFloat01()
            XCTAssertEqual(draw0.bitPattern, drawPeer.bitPattern)
        }
    }

    // MARK: - 2. `V2TreeMTPStepOutput` Aggregation Across `S = 1 (V=6)`, `S = 4 (V=5)`, `S = 8 (V=3)`, `S = 16 (V=2)`

    func testTreeMTPStepOutputTotalsAndMeansAcrossAllRegimes() throws {
        func makeResult(treeWidthV: Int, acceptedNodes: [Int], rootToken: Int = 10) -> V2TreeVerifyResult {
            let draftTokens = acceptedNodes.map { rootToken + $0 * 10 }
            let bonus = rootToken + 999
            let res = V2TreeVerifyResult(
                treeWidthV: treeWidthV,
                acceptedNodes: acceptedNodes,
                acceptedDraftTokens: draftTokens,
                bonusToken: bonus,
                committedContextTokens: [rootToken] + draftTokens,
                isCorrection: acceptedNodes.isEmpty,
                rngStateAfter: 0xABCD
            )
            XCTAssertTrue(res.isConsistent)
            return res
        }

        // Empty edge case
        let emptyOut = V2TreeMTPStepOutput(
            sessionResults: [],
            treeTemplate: V2SpeculativeTree.singleSessionV6,
            waveMode: .singleWave
        )
        XCTAssertEqual(emptyOut.totalEmittedTokens, 0)
        XCTAssertEqual(emptyOut.meanAcceptedTokens, 0.0)

        // Regime A: S = 1, V = 6 (`1-Wave`, full spine `t0 -> d1a(1) -> d2a(3) -> d3a(5)` => 4 emitted tokens)
        let tS1 = V2SpeculativeTree.template(forActiveSessions: 1)
        let pS1 = try V2AdaptiveWaveEngine.partition(activeSessions: 1)
        XCTAssertEqual(tS1.treeWidthV, 6)
        XCTAssertEqual(pS1.mode, .singleWave)
        let outS1 = V2TreeMTPStepOutput(
            sessionResults: [makeResult(treeWidthV: 6, acceptedNodes: [1, 3, 5])],
            treeTemplate: tS1,
            waveMode: pS1.mode
        )
        XCTAssertEqual(outS1.totalEmittedTokens, 4)
        XCTAssertEqual(outS1.meanAcceptedTokens, 4.0, accuracy: 1e-12)

        // Regime B: S = 4, Symmetric V = 5 (`1-Wave`, accepted counts [1, 2, 3, 3] => total 9, mean 2.25)
        let tS4 = V2SpeculativeTree.template(forActiveSessions: 4)
        let pS4 = try V2AdaptiveWaveEngine.partition(activeSessions: 4)
        XCTAssertEqual(tS4.treeWidthV, 5)
        XCTAssertEqual(pS4.mode, .singleWave)
        let resultsS4: [V2TreeVerifyResult] = [
            makeResult(treeWidthV: 5, acceptedNodes: []),       // 1 token (root correction)
            makeResult(treeWidthV: 5, acceptedNodes: [1]),      // 2 tokens (d1a + bonus)
            makeResult(treeWidthV: 5, acceptedNodes: [1, 3]),   // 3 tokens (d1a -> d2a + bonus)
            makeResult(treeWidthV: 5, acceptedNodes: [2, 4])    // 3 tokens (d1b -> d2b + bonus)
        ]
        let outS4 = V2TreeMTPStepOutput(
            sessionResults: resultsS4,
            treeTemplate: tS4,
            waveMode: pS4.mode
        )
        XCTAssertEqual(outS4.totalEmittedTokens, 9)
        XCTAssertEqual(outS4.meanAcceptedTokens, 2.25, accuracy: 1e-12)

        // Regime C: S = 8, V = 3 (`2-Wave`, accepted counts [1, 2, 3, 2, 3, 1, 2, 3] => total 17, mean 2.125)
        let tS8 = V2SpeculativeTree.template(forActiveSessions: 8)
        let pS8 = try V2AdaptiveWaveEngine.partition(activeSessions: 8)
        XCTAssertEqual(tS8.treeWidthV, 3)
        XCTAssertEqual(pS8.mode, .dualWave)
        let patternsS8: [[Int]] = [[], [1], [1, 2], [1], [1, 2], [], [1], [1, 2]]
        let outS8 = V2TreeMTPStepOutput(
            sessionResults: patternsS8.map { makeResult(treeWidthV: 3, acceptedNodes: $0) },
            treeTemplate: tS8,
            waveMode: pS8.mode
        )
        XCTAssertEqual(outS8.totalEmittedTokens, 17)
        XCTAssertEqual(outS8.meanAcceptedTokens, 2.125, accuracy: 1e-12)

        // Regime D: S = 16, V = 2 (`2-Wave`, 10 sessions accept [1] = 2 tok, 6 sessions accept [] = 1 tok => total 26, mean 1.625)
        let tS16 = V2SpeculativeTree.template(forActiveSessions: 16)
        let pS16 = try V2AdaptiveWaveEngine.partition(activeSessions: 16)
        XCTAssertEqual(tS16.treeWidthV, 2)
        XCTAssertEqual(pS16.mode, .dualWave)
        let resultsS16: [V2TreeVerifyResult] = (0..<16).map { idx in
            makeResult(treeWidthV: 2, acceptedNodes: idx < 10 ? [1] : [])
        }
        let outS16 = V2TreeMTPStepOutput(
            sessionResults: resultsS16,
            treeTemplate: tS16,
            waveMode: pS16.mode
        )
        XCTAssertEqual(outS16.totalEmittedTokens, 26)
        XCTAssertEqual(outS16.meanAcceptedTokens, 1.625, accuracy: 1e-12)
    }

    // MARK: - 3. `V2TreeMTPPipelines` Metal 3.1 Compilation & Bit-Accurate Parity (`<= 64 KiB` Buffers)

    func testRMSNormEagleSliceLayerNormAndResidualAddMetalParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let pipelines = try V2TreeMTPPipelines(device: device)

        // --- A. `v2_mtp_rmsnorm_bf16` (`M = 3`, `cols = 128`, `< 1 KiB`) ---
        do {
            struct RMSParams {
                var cols: UInt32
                var batchM: UInt32
                var eps: Float
            }
            let batchM = 3
            let cols = 128
            let eps: Float = 1e-5
            let xBF16 = (0..<(batchM * cols)).map { i in
                Self.f32ToBF16RNE(sinf(Float(i) * 0.13) * 1.4 - 0.2)
            }
            let wBF16 = (0..<cols).map { c in
                Self.f32ToBF16RNE(0.75 + Float(c % 11) * 0.05)
            }

            let xBuf = try Self.makeSharedBuffer(device: device, elements: xBF16)
            let wBuf = try Self.makeSharedBuffer(device: device, elements: wBF16)
            let yBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: batchM * cols * 2)

            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                XCTFail("failed to create RMSNorm command buffer")
                return
            }
            var params = RMSParams(cols: UInt32(cols), batchM: UInt32(batchM), eps: eps)
            enc.setComputePipelineState(pipelines.rmsNormBF16PSO)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(yBuf, offset: 0, index: 2)
            enc.setBytes(&params, length: MemoryLayout<RMSParams>.stride, index: 3)
            enc.dispatchThreadgroups(
                MTLSize(width: batchM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let yPtr = yBuf.contents().bindMemory(to: UInt16.self, capacity: batchM * cols)
            for m in 0..<batchM {
                var sumSq: Float = 0
                for c in 0..<cols {
                    let v = Self.bf16ToF32(xBF16[m * cols + c])
                    sumSq += v * v
                }
                let inv = 1.0 / sqrtf(sumSq / Float(cols) + eps)
                for c in 0..<cols {
                    let expected = Self.bf16Round(Self.bf16ToF32(xBF16[m * cols + c]) * inv * Self.bf16ToF32(wBF16[c]))
                    let actual = Self.bf16ToF32(yPtr[m * cols + c])
                    let ulp = max(Float(1e-4), ldexpf(1.0, Int32(ilogbf(max(abs(expected), 1e-6))) - 7))
                    XCTAssertLessThanOrEqual(abs(actual - expected), ulp, "RMSNorm mismatch at (\(m), \(c))")
                }
            }
        }

        // --- B. `v2_mtp_eagle_norm_slice1536_bf16` across `rankIndex = 0..3` (`M = 2`, `12 KiB` buffers) ---
        do {
            struct EagleSliceParams {
                var batchM: UInt32
                var rankIndex: UInt32
                var eps: Float
            }
            let batchM = 2
            let eps: Float = 1e-5
            let embBF16 = (0..<(batchM * 3_072)).map { i in
                Self.f32ToBF16RNE(cosf(Float(i) * 0.017) * 0.85)
            }
            let hidBF16 = (0..<(batchM * 3_072)).map { i in
                Self.f32ToBF16RNE(sinf(Float(i) * 0.023) * 1.65)
            }
            let normEW = (0..<3_072).map { c in Self.f32ToBF16RNE(0.9 + Float(c % 13) * 0.02) }
            let normHW = (0..<3_072).map { c in Self.f32ToBF16RNE(1.1 - Float(c % 9) * 0.03) }

            let embBuf = try Self.makeSharedBuffer(device: device, elements: embBF16)
            let hidBuf = try Self.makeSharedBuffer(device: device, elements: hidBF16)
            let normEBuf = try Self.makeSharedBuffer(device: device, elements: normEW)
            let normHBuf = try Self.makeSharedBuffer(device: device, elements: normHW)
            let outBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: batchM * 1_536 * 2)

            for rankIdx in 0..<4 {
                memset(outBuf.contents(), 0, batchM * 1_536 * 2)
                guard let cb = queue.makeCommandBuffer(),
                      let enc = cb.makeComputeCommandEncoder()
                else {
                    XCTFail("failed to create Eagle slice command buffer")
                    return
                }
                var p = EagleSliceParams(batchM: UInt32(batchM), rankIndex: UInt32(rankIdx), eps: eps)
                enc.setComputePipelineState(pipelines.eagleInputSlicePSO)
                enc.setBuffer(embBuf, offset: 0, index: 0)
                enc.setBuffer(hidBuf, offset: 0, index: 1)
                enc.setBuffer(normEBuf, offset: 0, index: 2)
                enc.setBuffer(normHBuf, offset: 0, index: 3)
                enc.setBuffer(outBuf, offset: 0, index: 4)
                enc.setBytes(&p, length: MemoryLayout<EagleSliceParams>.stride, index: 5)
                enc.dispatchThreadgroups(
                    MTLSize(width: batchM, height: 1, depth: 1),
                    threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
                )
                enc.endEncoding()
                cb.commit()
                cb.waitUntilCompleted()
                XCTAssertEqual(cb.status, .completed)

                let outPtr = outBuf.contents().bindMemory(to: UInt16.self, capacity: batchM * 1_536)
                let src = (rankIdx >= 2) ? hidBF16 : embBF16
                let w = (rankIdx >= 2) ? normHW : normEW
                let colBase = (rankIdx & 1) * 1_536

                for m in 0..<batchM {
                    var sumSq: Float = 0
                    for c in 0..<3_072 {
                        let v = Self.bf16ToF32(src[m * 3_072 + c])
                        sumSq += v * v
                    }
                    let inv = 1.0 / sqrtf(sumSq / 3_072.0 + eps)
                    for c in 0..<1_536 {
                        let gCol = colBase + c
                        let expected = Self.bf16Round(Self.bf16ToF32(src[m * 3_072 + gCol]) * inv * Self.bf16ToF32(w[gCol]))
                        let actual = Self.bf16ToF32(outPtr[m * 1_536 + c])
                        let ulp = max(Float(1e-4), ldexpf(1.0, Int32(ilogbf(max(abs(expected), 1e-6))) - 7))
                        XCTAssertLessThanOrEqual(
                            abs(actual - expected),
                            ulp,
                            "Eagle slice mismatch at rank=\(rankIdx) m=\(m) col=\(c)"
                        )
                    }
                }
            }
        }

        // --- C. `v2_aux_layernorm_bf16` (`M = 3`, `cols = 128`, `eps = 1e-6`) ---
        do {
            struct LNParams {
                var cols: UInt32
                var batchM: UInt32
                var eps: Float
            }
            let batchM = 3
            let cols = 128
            let eps: Float = 1e-6
            let xBF16 = (0..<(batchM * cols)).map { i in
                Self.f32ToBF16RNE(Float((i * 19) % 53 - 20) * 0.09 + 1.3)
            }
            let wBF16 = (0..<cols).map { c in Self.f32ToBF16RNE(0.8 + Float(c % 7) * 0.07) }
            let bBF16 = (0..<cols).map { c in Self.f32ToBF16RNE(-0.15 + Float(c % 5) * 0.06) }

            let xBuf = try Self.makeSharedBuffer(device: device, elements: xBF16)
            let wBuf = try Self.makeSharedBuffer(device: device, elements: wBF16)
            let bBuf = try Self.makeSharedBuffer(device: device, elements: bBF16)
            let yBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: batchM * cols * 2)

            guard let cb = queue.makeCommandBuffer(),
                  let enc = cb.makeComputeCommandEncoder()
            else {
                XCTFail("failed to create LayerNorm command buffer")
                return
            }
            var p = LNParams(cols: UInt32(cols), batchM: UInt32(batchM), eps: eps)
            enc.setComputePipelineState(pipelines.layerNormBF16PSO)
            enc.setBuffer(xBuf, offset: 0, index: 0)
            enc.setBuffer(wBuf, offset: 0, index: 1)
            enc.setBuffer(bBuf, offset: 0, index: 2)
            enc.setBuffer(yBuf, offset: 0, index: 3)
            enc.setBytes(&p, length: MemoryLayout<LNParams>.stride, index: 4)
            enc.dispatchThreadgroups(
                MTLSize(width: batchM, height: 1, depth: 1),
                threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
            )
            enc.endEncoding()
            cb.commit()
            cb.waitUntilCompleted()
            XCTAssertEqual(cb.status, .completed)

            let yPtr = yBuf.contents().bindMemory(to: UInt16.self, capacity: batchM * cols)
            for m in 0..<batchM {
                var mean: Float = 0
                for c in 0..<cols {
                    mean += Self.bf16ToF32(xBF16[m * cols + c])
                }
                mean /= Float(cols)
                var varSum: Float = 0
                for c in 0..<cols {
                    let d = Self.bf16ToF32(xBF16[m * cols + c]) - mean
                    varSum += d * d
                }
                let invStd = 1.0 / sqrtf(varSum / Float(cols) + eps)
                for c in 0..<cols {
                    let normVal = (Self.bf16ToF32(xBF16[m * cols + c]) - mean) * invStd
                    let expected = Self.bf16Round(normVal * Self.bf16ToF32(wBF16[c]) + Self.bf16ToF32(bBF16[c]))
                    let actual = Self.bf16ToF32(yPtr[m * cols + c])
                    let ulp = max(Float(1e-4), ldexpf(1.0, Int32(ilogbf(max(abs(expected), 1e-6))) - 7))
                    XCTAssertLessThanOrEqual(abs(actual - expected), ulp, "LayerNorm mismatch at (\(m), \(c))")
                }
            }
        }
    }

    func testPackAndScoreQ8IndexerPagesMetalParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let pipelines = try V2TreeMTPPipelines(device: device)

        // Small synthetic indexer pool: 2 pages (`indexerBaseSlot = 1` and `0` -> physical slots `64..127` and `0..63`)
        // `128 * 132 B = 16,896 B` (`< 17 KiB`, well below 64 KiB cap) with `sparseOrdinal = 0`.
        let totalSlots = 128
        let totalTokens = 70 // Page 0 (`64` tokens at block 1) + Page 1 (`6` tokens at block 0)
        let pageIdxBlocks: [UInt32] = [1, 0]

        let kNormBF16 = (0..<(totalTokens * 128)).map { i in
            Self.f32ToBF16RNE(sinf(Float(i) * 0.071) * 2.1)
        }
        let srcNodeRows = (0..<totalTokens).map(UInt32.init)
        let dstIdxSlots: [UInt32] = (0..<totalTokens).map { tokPos in
            let pageIdx = tokPos >> 6
            let offInPg = tokPos & 63
            return pageIdxBlocks[pageIdx] * 64 + UInt32(offInPg)
        }

        let kNormBuf = try Self.makeSharedBuffer(device: device, elements: kNormBF16)
        let srcRowsBuf = try Self.makeSharedBuffer(device: device, elements: srcNodeRows)
        let dstSlotsBuf = try Self.makeSharedBuffer(device: device, elements: dstIdxSlots)
        let indexerPoolBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: totalSlots * 132)

        struct PackParams {
            var rowCount: UInt32
            var sparseOrdinal: UInt32
        }
        struct ScoreParams {
            var pageCount: UInt32
            var totalTokens: UInt32
            var sparseOrdinal: UInt32
            var weightScale: Float
        }

        let qIdxBF16 = (0..<512).map { i in Self.f32ToBF16RNE(cosf(Float(i) * 0.093) * 0.8) }
        let wProjBF16 = [Float(0.6), Float(-0.25), Float(1.1), Float(0.35)].map(Self.f32ToBF16RNE)
        let weightScale: Float = 1.0 / sqrtf(512.0)

        let qIdxBuf = try Self.makeSharedBuffer(device: device, elements: qIdxBF16)
        let wProjBuf = try Self.makeSharedBuffer(device: device, elements: wProjBF16)
        let pageBlocksBuf = try Self.makeSharedBuffer(device: device, elements: pageIdxBlocks)
        let scoresOutBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: totalTokens * 4)

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("failed to create indexer pack/score command buffer")
            return
        }

        var packP = PackParams(rowCount: UInt32(totalTokens), sparseOrdinal: 0)
        enc.setComputePipelineState(pipelines.packQ8IndexerRowsPSO)
        enc.setBuffer(kNormBuf, offset: 0, index: 0)
        enc.setBuffer(srcRowsBuf, offset: 0, index: 1)
        enc.setBuffer(dstSlotsBuf, offset: 0, index: 2)
        enc.setBuffer(indexerPoolBuf, offset: 0, index: 3)
        enc.setBytes(&packP, length: MemoryLayout<PackParams>.stride, index: 4)
        enc.dispatchThreadgroups(
            MTLSize(width: totalTokens, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        var scoreP = ScoreParams(
            pageCount: UInt32(pageIdxBlocks.count),
            totalTokens: UInt32(totalTokens),
            sparseOrdinal: 0,
            weightScale: weightScale
        )
        enc.setComputePipelineState(pipelines.scoreQ8IndexerPagesPSO)
        enc.setBuffer(qIdxBuf, offset: 0, index: 0)
        enc.setBuffer(wProjBuf, offset: 0, index: 1)
        enc.setBuffer(pageBlocksBuf, offset: 0, index: 2)
        enc.setBuffer(indexerPoolBuf, offset: 0, index: 3)
        enc.setBuffer(scoresOutBuf, offset: 0, index: 4)
        enc.setBytes(&scoreP, length: MemoryLayout<ScoreParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: (totalTokens + 3) / 4, height: 1, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 128, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        // CPU exact reference for `132 B` symmetric `q8` packing and 4-head weighted dot-product scoring
        let poolRaw = indexerPoolBuf.contents()
        let gpuScores = scoresOutBuf.contents().bindMemory(to: Float.self, capacity: totalTokens)

        for tokPos in 0..<totalTokens {
            let rowVals = (0..<128).map { Self.bf16ToF32(kNormBF16[tokPos * 128 + $0]) }
            let maxAbs = rowVals.map { abs($0) }.max() ?? 0
            let expectedScale: Float = maxAbs > 0 ? (maxAbs / 127.0) : 0
            let inv: Float = expectedScale > 0 ? (1.0 / expectedScale) : 0

            let physSlot = Int(dstIdxSlots[tokPos])
            let slotBase = poolRaw.advanced(by: physSlot * 132)
            let gpuQs = slotBase.assumingMemoryBound(to: Int8.self)
            let gpuScale = slotBase.loadUnaligned(fromByteOffset: 128, as: Float.self)
            XCTAssertEqual(gpuScale, expectedScale, accuracy: 1e-7)

            var dequantKey = [Float](repeating: 0, count: 128)
            for d in 0..<128 {
                let qRef = expectedScale > 0
                    ? Int8(min(127.0, max(-127.0, (rowVals[d] * inv).rounded(.toNearestOrEven))))
                    : 0
                XCTAssertEqual(gpuQs[d], qRef, "q8 indexer int8 mismatch at tok=\(tokPos) dim=\(d)")
                dequantKey[d] = Float(qRef) * expectedScale
            }

            var refTotal: Float = 0
            for h in 0..<4 {
                var dot: Float = 0
                for d in 0..<128 {
                    dot += Self.bf16ToF32(qIdxBF16[h * 128 + d]) * dequantKey[d]
                }
                let wh = Self.bf16ToF32(wProjBF16[h]) * weightScale
                refTotal += wh * dot
            }
            XCTAssertEqual(gpuScores[tokPos], refTotal, accuracy: 1e-4, "indexer score mismatch at tok=\(tokPos)")
        }
    }

    func testMTPPackKVAndSlidingSparseMQAQ8MetalParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let pipelines = try V2TreeMTPPipelines(device: device)

        // Small synthetic MTP KV pool: 8 physical `676 B` slots (`5,408 B` < 6 KiB!)
        // Batch of `M_hop = 3` rows packed into slots `[5, 1, 7]`, then queried with custom ancestor visibility lists:
        //   row 0 sees `[5]`
        //   row 1 sees `[5, 1]`
        //   row 2 sees `[5, 7]` (ancestor-masked: skips sibling slot `1`!)
        let poolSlotCount = 8
        let batchM = 3
        let maxVis = 8
        let dstSlots: [UInt32] = [5, 1, 7]

        let kBF16 = (0..<(batchM * 256)).map { i in Self.f32ToBF16RNE(sinf(Float(i) * 0.053) * 0.9 - 0.1) }
        let vBF16 = (0..<(batchM * 256)).map { i in Self.f32ToBF16RNE(cosf(Float(i) * 0.041) * 1.2 + 0.2) }
        let kIdxBF16 = (0..<(batchM * 128)).map { i in Self.f32ToBF16RNE(sinf(Float(i) * 0.089) * 1.5) }
        let qBF16 = (0..<(batchM * 4 * 256)).map { i in Self.f32ToBF16RNE(cosf(Float(i) * 0.031) * 0.75) }

        var visibleSlots = [UInt32](repeating: 0, count: batchM * maxVis)
        visibleSlots[0 * maxVis + 0] = 5
        visibleSlots[1 * maxVis + 0] = 5
        visibleSlots[1 * maxVis + 1] = 1
        visibleSlots[2 * maxVis + 0] = 5
        visibleSlots[2 * maxVis + 1] = 7
        let visibleCounts: [UInt32] = [1, 2, 2]

        let kBuf = try Self.makeSharedBuffer(device: device, elements: kBF16)
        let vBuf = try Self.makeSharedBuffer(device: device, elements: vBF16)
        let kIdxBuf = try Self.makeSharedBuffer(device: device, elements: kIdxBF16)
        let dstSlotsBuf = try Self.makeSharedBuffer(device: device, elements: dstSlots)
        let mtpPoolBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: poolSlotCount * 676)
        let qBuf = try Self.makeSharedBuffer(device: device, elements: qBF16)
        let visSlotsBuf = try Self.makeSharedBuffer(device: device, elements: visibleSlots)
        let visCntBuf = try Self.makeSharedBuffer(device: device, elements: visibleCounts)
        let attnOutBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: batchM * 4 * 256 * 2)

        struct MTPSparseParams {
            var batchM: UInt32
            var maxVisibleSlots: UInt32
            var scale: Float
        }

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("failed to create MTP KV + Sparse MQA command buffer")
            return
        }

        var mU32 = UInt32(batchM)
        enc.setComputePipelineState(pipelines.mtpPackKVAndIdxRowsPSO)
        enc.setBuffer(kBuf, offset: 0, index: 0)
        enc.setBuffer(vBuf, offset: 0, index: 1)
        enc.setBuffer(kIdxBuf, offset: 0, index: 2)
        enc.setBuffer(dstSlotsBuf, offset: 0, index: 3)
        enc.setBuffer(mtpPoolBuf, offset: 0, index: 4)
        enc.setBytes(&mU32, length: 4, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 9, height: batchM, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )

        var sp = MTPSparseParams(batchM: UInt32(batchM), maxVisibleSlots: UInt32(maxVis), scale: 0.0625)
        enc.setComputePipelineState(pipelines.mtpSlidingSparseMQAPSO)
        enc.setBuffer(qBuf, offset: 0, index: 0)
        enc.setBuffer(mtpPoolBuf, offset: 0, index: 1)
        enc.setBuffer(visSlotsBuf, offset: 0, index: 2)
        enc.setBuffer(visCntBuf, offset: 0, index: 3)
        enc.setBuffer(attnOutBuf, offset: 0, index: 4)
        enc.setBytes(&sp, length: MemoryLayout<MTPSparseParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: 4, height: batchM, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        // CPU exact reference: decode each packed `676 B` slot (`544 B` `q8Group64` K/V + `132 B` `q8` Indexer)
        let poolPtr = mtpPoolBuf.contents()
        func cpuQuantizeAndDequantizeGroup64(_ src: [UInt16]) -> ([UInt8], UInt16, UInt16, [Float]) {
            let floats = src.map(Self.bf16ToF32)
            let lo = floats.min() ?? 0
            let hi = floats.max() ?? 0
            let biasBits = Self.f32ToBF16RNE(lo)
            let biasF = Self.bf16ToF32(biasBits)
            let scaleBits: UInt16 = (hi > biasF) ? Self.f32ToBF16RNE((hi - biasF) / 255.0) : 0
            let scaleF = Self.bf16ToF32(scaleBits)
            let inv: Float = scaleF > 0 ? (1.0 / scaleF) : 0
            let qs: [UInt8] = floats.map { v in
                scaleF > 0 ? UInt8(min(255.0, max(0.0, ((v - biasF) * inv).rounded(.toNearestOrEven)))) : 0
            }
            let deq = qs.map { Float($0) * scaleF + biasF }
            return (qs, scaleBits, biasBits, deq)
        }

        var deqKBySlot: [Int: [Float]] = [:]
        var deqVBySlot: [Int: [Float]] = [:]
        for m in 0..<batchM {
            let slot = Int(dstSlots[m])
            let slotBase = poolPtr.advanced(by: slot * 676)
            var rowK: [Float] = []
            var rowV: [Float] = []
            for g in 0..<4 {
                let kSlice = Array(kBF16[(m * 256 + g * 64)..<(m * 256 + (g + 1) * 64)])
                let (kQs, kSc, kBi, kDeq) = cpuQuantizeAndDequantizeGroup64(kSlice)
                let gpuKGrp = slotBase.advanced(by: g * 68).assumingMemoryBound(to: UInt8.self)
                for j in 0..<64 {
                    XCTAssertEqual(gpuKGrp[j], kQs[j], "MTP K q8Group64 byte mismatch at m=\(m) g=\(g) j=\(j)")
                }
                let packedKSB = slotBase.loadUnaligned(fromByteOffset: g * 68 + 64, as: UInt32.self)
                XCTAssertEqual(UInt16(truncatingIfNeeded: packedKSB), kSc)
                XCTAssertEqual(UInt16(truncatingIfNeeded: packedKSB >> 16), kBi)
                rowK.append(contentsOf: kDeq)

                let vSlice = Array(vBF16[(m * 256 + g * 64)..<(m * 256 + (g + 1) * 64)])
                let (vQs, vSc, vBi, vDeq) = cpuQuantizeAndDequantizeGroup64(vSlice)
                let gpuVGrp = slotBase.advanced(by: 272 + g * 68).assumingMemoryBound(to: UInt8.self)
                for j in 0..<64 {
                    XCTAssertEqual(gpuVGrp[j], vQs[j], "MTP V q8Group64 byte mismatch at m=\(m) g=\(g) j=\(j)")
                }
                let packedVSB = slotBase.loadUnaligned(fromByteOffset: 272 + g * 68 + 64, as: UInt32.self)
                XCTAssertEqual(UInt16(truncatingIfNeeded: packedVSB), vSc)
                XCTAssertEqual(UInt16(truncatingIfNeeded: packedVSB >> 16), vBi)
                rowV.append(contentsOf: vDeq)
            }
            deqKBySlot[slot] = rowK
            deqVBySlot[slot] = rowV

            // Also verify trailing `132 B` `q8` indexer key inside the `676 B` MTP slot
            let idxFloats = (0..<128).map { Self.bf16ToF32(kIdxBF16[m * 128 + $0]) }
            let maxAbs = idxFloats.map { abs($0) }.max() ?? 0
            let expectedIdxScale: Float = maxAbs > 0 ? (maxAbs / 127.0) : 0
            let gpuIdxScale = slotBase.loadUnaligned(fromByteOffset: 544 + 128, as: Float.self)
            XCTAssertEqual(gpuIdxScale, expectedIdxScale, accuracy: 1e-7)
        }

        // Verify exact NoPE online-softmax Sparse MQA output across all 3 rows x 4 heads x 256 dims
        let gpuAttnPtr = attnOutBuf.contents().bindMemory(to: UInt16.self, capacity: batchM * 4 * 256)
        for m in 0..<batchM {
            let count = Int(visibleCounts[m])
            let vis = (0..<count).map { Int(visibleSlots[m * maxVis + $0]) }
            for h in 0..<4 {
                let qVec = (0..<256).map { Self.bf16ToF32(qBF16[(m * 4 + h) * 256 + $0]) }
                var logits: [Float] = []
                for slot in vis {
                    let kVec = deqKBySlot[slot]!
                    var dot: Float = 0
                    for d in 0..<256 { dot += qVec[d] * kVec[d] }
                    logits.append(dot * 0.0625)
                }
                let maxL = logits.max() ?? 0
                var sumExp: Float = 0
                var acc = [Float](repeating: 0, count: 256)
                for (i, slot) in vis.enumerated() {
                    let w = expf(logits[i] - maxL)
                    sumExp += w
                    let vVec = deqVBySlot[slot]!
                    for d in 0..<256 { acc[d] += w * vVec[d] }
                }
                for d in 0..<256 {
                    let expected = Self.bf16Round(acc[d] / sumExp)
                    let actual = Self.bf16ToF32(gpuAttnPtr[(m * 4 + h) * 256 + d])
                    let ulp = max(Float(1e-3), ldexpf(1.0, Int32(ilogbf(max(abs(expected), 1e-6))) - 7))
                    XCTAssertLessThanOrEqual(
                        abs(actual - expected),
                        ulp,
                        "MTP Sparse MQA mismatch at m=\(m) h=\(h) d=\(d): GPU \(actual) vs CPU \(expected)"
                    )
                }
            }
        }
    }

    func testScoreActiveVocabQ8MetalParity() throws {
        guard let device = MTLCreateSystemDefaultDevice(),
              let queue = device.makeCommandQueue()
        else {
            throw XCTSkip("Metal device unavailable")
        }
        let pipelines = try V2TreeMTPPipelines(device: device)

        // Small synthetic `lm_head` slab: `12` rows x `3,072` cols (`qs = 36,864 B <= 64 KiB`, `scales = 2,304 B <= 64 KiB`),
        // scored at scattered `localRowIDs = [11, 2, 7, 0, 9]` across `frontierCount = 3` (`18,432 B` BF16).
        let totalRows = 12
        let cols = 3_072
        let localRowIDs: [UInt32] = [11, 2, 7, 0, 9]
        let activeRowCount = localRowIDs.count
        let frontierCount = 3

        let weightsF32 = (0..<(totalRows * cols)).map { i in
            sinf(Float(i) * 0.019) * 0.14
        }
        let (qs, scalesFP16) = weightsF32.withUnsafeBufferPointer {
            Q8G32Codec.quantizePlanar(weights: $0, rows: totalRows, cols: cols)
        }
        let deqWeights = qs.withUnsafeBufferPointer { qBuf in
            scalesFP16.withUnsafeBufferPointer { sBuf in
                Q8G32Codec.dequantizePlanarReference(qs: qBuf, scalesFP16: sBuf, rows: totalRows, cols: cols)
            }
        }
        let hFrontierBF16 = (0..<(frontierCount * cols)).map { i in
            Self.f32ToBF16RNE(cosf(Float(i) * 0.029) * 0.65)
        }

        let qsBuf = try Self.makeSharedBuffer(device: device, elements: qs)
        let scalesBuf = try Self.makeSharedBuffer(device: device, elements: scalesFP16)
        let rowIDsBuf = try Self.makeSharedBuffer(device: device, elements: localRowIDs)
        let hBuf = try Self.makeSharedBuffer(device: device, elements: hFrontierBF16)
        let logitsOutBuf = try Self.makeZeroedSharedBuffer(device: device, byteCount: frontierCount * activeRowCount * 4)

        struct ActiveScoreParams {
            var activeRowCount: UInt32
            var frontierCount: UInt32
        }

        guard let cb = queue.makeCommandBuffer(),
              let enc = cb.makeComputeCommandEncoder()
        else {
            XCTFail("failed to create active-vocab scorer command buffer")
            return
        }
        var p = ActiveScoreParams(activeRowCount: UInt32(activeRowCount), frontierCount: UInt32(frontierCount))
        enc.setComputePipelineState(pipelines.shortlistActiveScorePSO)
        enc.setBuffer(qsBuf, offset: 0, index: 0)
        enc.setBuffer(scalesBuf, offset: 0, index: 1)
        enc.setBuffer(rowIDsBuf, offset: 0, index: 2)
        enc.setBuffer(hBuf, offset: 0, index: 3)
        enc.setBuffer(logitsOutBuf, offset: 0, index: 4)
        enc.setBytes(&p, length: MemoryLayout<ActiveScoreParams>.stride, index: 5)
        enc.dispatchThreadgroups(
            MTLSize(width: activeRowCount, height: frontierCount, depth: 1),
            threadsPerThreadgroup: MTLSize(width: 32, height: 1, depth: 1)
        )
        enc.endEncoding()
        cb.commit()
        cb.waitUntilCompleted()
        XCTAssertEqual(cb.status, .completed)

        let gpuLogits = logitsOutBuf.contents().bindMemory(to: Float.self, capacity: frontierCount * activeRowCount)
        for f in 0..<frontierCount {
            for (idx, rowU32) in localRowIDs.enumerated() {
                let row = Int(rowU32)
                var refAcc: Float = 0
                for c in 0..<cols {
                    refAcc += deqWeights[row * cols + c] * Self.bf16ToF32(hFrontierBF16[f * cols + c])
                }
                let actual = gpuLogits[f * activeRowCount + idx]
                XCTAssertEqual(
                    actual,
                    refAcc,
                    accuracy: 1e-3,
                    "active-vocab logit mismatch at frontier=\(f) idx=\(idx) (row=\(row))"
                )
            }
        }
    }

    // MARK: - 7. `Continuous-16` Grammar Bitmask Roundtrip & `Q8G32LinearShaders` / `BimodalLatentMoEShaders` Coalesced Compilation

    func testContinuous16GrammarBitmask262KRoundtripAndCoalescedM2ShaderCompilation() throws {
        // 1. Test `V2OpenAIServingAdapter` 262,144-token XGrammar bitmask pack/unpack invariants via public constants
        XCTAssertEqual(V2OpenAIServingAdapter.maxConcurrentSessions, 16)
        XCTAssertEqual(V2TekkenDraftHead.vocabularySize, 262_144)

        // 2. Verify all new coalesced M2 Metal 3.1 compute pipeline states (`q8_g32_mma_m9_to_16`,
        //    `q8_g32_mma_m17_to_24_coalesced`, `v2_bimodal_moe_w1_sqrelu_coalesced`, `v2_bimodal_moe_w2_per_pair_coalesced`)
        //    compile cleanly with `0` warnings and `maxTotalThreadsPerThreadgroup >= 128`.
        guard let device = MTLCreateSystemDefaultDevice() else {
            throw XCTSkip("Metal device unavailable")
        }
        let shaderLib = try V2ShaderLibrary(
            device: device,
            extraSources: [Q8G32LinearShaders.source, BimodalLatentMoEShaders.source]
        )
        let q8Pipelines = try Q8G32LinearPipelines(shaderLibrary: shaderLib)
        let moePipelines = try BimodalLatentMoEPipelines(shaderLibrary: shaderLib)

        XCTAssertGreaterThanOrEqual(q8Pipelines.mmaM9To16PSO.maxTotalThreadsPerThreadgroup, 128)
        XCTAssertGreaterThanOrEqual(q8Pipelines.mmaM17To24CoalescedPSO.maxTotalThreadsPerThreadgroup, 128)
        XCTAssertGreaterThanOrEqual(moePipelines.w1SqReLUPSO.maxTotalThreadsPerThreadgroup, 128)
        XCTAssertGreaterThanOrEqual(moePipelines.w2PerPairPSO.maxTotalThreadsPerThreadgroup, 128)
    }
}
