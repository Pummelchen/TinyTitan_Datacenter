import Darwin
import Foundation
import Metal
import Core
import MetalBackend

/// Preallocated scratch buffers for batched micro-batch execution (`B` tokens simultaneously) on one pipeline stage.
public final class PipelineStageBatchScratch: @unchecked Sendable {
    public let batchSize: Int
    public let maxSeqLen: Int

    let wideBuf: MTLBuffer
    let normedWideBuf: MTLBuffer
    let hcDownBuf: MTLBuffer
    let hcMixedBuf: MTLBuffer
    let hcOutBuf: MTLBuffer
    let hcLogitsBuf: MTLBuffer
    let blockOutBuf: MTLBuffer
    let routerOutBuf: MTLBuffer
    let moeOutBuf: MTLBuffer
    let sharedGateBuf: MTLBuffer
    let sharedUpBuf: MTLBuffer
    let sharedScalarBuf: MTLBuffer
    let sharedHiddenBuf: MTLBuffer
    let sharedDownBuf: MTLBuffer

    // GDN batched scratch
    let gdnQKVBuf: MTLBuffer
    let gdnConvOutBuf: MTLBuffer
    let gdnZBuf: MTLBuffer
    let gdnABuf: MTLBuffer
    let gdnBBuf: MTLBuffer
    let gdnDecayBuf: MTLBuffer
    let gdnBetaBuf: MTLBuffer
    let gdnYBuf: MTLBuffer
    let gdnGatedBuf: MTLBuffer

    // QSA batched scratch
    let qsaQBuf: MTLBuffer
    let qsaKBuf: MTLBuffer
    let qsaVBuf: MTLBuffer
    let qsaIQBuf: MTLBuffer
    let qsaIKBuf: MTLBuffer
    let qsaQIdxFP16Buf: MTLBuffer
    /// Per-token snapshot of the raw indexer ring as it exists at that token's
    /// position. The batch indexer kernel reads `rawCurrentKeys[b]`, so tokens
    /// sharing a stream (sequential prompt tokens) must not observe a ring that
    /// later tokens in the same batch have already overwritten.
    let qsaRawSnapshotBuffers: [MTLBuffer]
    let qsaScoresBuf: MTLBuffer
    let qsaKeepBuf: MTLBuffer
    let qsaAttnBuf: MTLBuffer
    let qsaScoreStride: Int
    let qsaKeepStride: Int

    // 4-way sharded LM Head scratch (62,080 rows = 161 MiB per node!)
    let lmHeadXBuf: MTLBuffer
    let lmHeadYBuf: MTLBuffer
    let lmHeadPairsBuf: MTLBuffer
    // Reusable MoE batch buffers (zero per-layer MTLBuffer allocs)
    let expertBatchBuffers: PrefillExpertBatchBuffers
    // Cached Stage 0 PLE BF16 weights
    struct PLEWeights {
        let key: [Float]
        let query: [Float]
        let conv: [Float]
        let convWeights: [Float]
    }
    var pleWeights: PLEWeights?

    public init(context: MetalContext, stage: Int, batchSize B: Int, maxSeqLen: Int) throws {
        self.batchSize = B
        self.maxSeqLen = maxSeqLen
        let D = PipelineStageFullEngine.hiddenDim
        let W = PipelineStageFullEngine.wideDim
        let R = PipelineStageFullEngine.hcLowRank
        let S = PipelineStageFullEngine.hcStreams

        self.wideBuf = try context.makeSharedBuffer(byteCount: B * W * 4)
        self.normedWideBuf = try context.makeSharedBuffer(byteCount: B * W * 4)
        self.hcDownBuf = try context.makeSharedBuffer(byteCount: B * R * 4)
        self.hcMixedBuf = try context.makeSharedBuffer(byteCount: B * W * 4)
        self.hcOutBuf = try context.makeSharedBuffer(byteCount: B * D * 4)
        self.hcLogitsBuf = try context.makeSharedBuffer(byteCount: B * S * 4)
        self.blockOutBuf = try context.makeSharedBuffer(byteCount: B * D * 4)
        self.routerOutBuf = try context.makeSharedBuffer(byteCount: B * 512 * 4)
        self.moeOutBuf = try context.makeSharedBuffer(byteCount: B * D * 4)
        self.sharedGateBuf = try context.makeSharedBuffer(byteCount: B * 640 * 4)
        self.sharedUpBuf = try context.makeSharedBuffer(byteCount: B * 640 * 4)
        self.sharedScalarBuf = try context.makeSharedBuffer(byteCount: B * 4)
        self.sharedHiddenBuf = try context.makeSharedBuffer(byteCount: B * 640 * 4)
        self.sharedDownBuf = try context.makeSharedBuffer(byteCount: B * D * 4)

        let qkvCount =
            PipelineStageFullEngine.gdnKeyHeads * PipelineStageFullEngine.gdnKeyDim * 2
            + PipelineStageFullEngine.gdnValueHeads * PipelineStageFullEngine.gdnValueDim
        let vCount = PipelineStageFullEngine.gdnValueHeads * PipelineStageFullEngine.gdnValueDim
        let vHeads = PipelineStageFullEngine.gdnValueHeads
        self.gdnQKVBuf = try context.makeSharedBuffer(byteCount: B * qkvCount * 4)
        self.gdnConvOutBuf = try context.makeSharedBuffer(byteCount: B * qkvCount * 4)
        self.gdnZBuf = try context.makeSharedBuffer(byteCount: B * vCount * 4)
        self.gdnABuf = try context.makeSharedBuffer(byteCount: B * vHeads * 4)
        self.gdnBBuf = try context.makeSharedBuffer(byteCount: B * vHeads * 4)
        self.gdnDecayBuf = try context.makeSharedBuffer(byteCount: B * vHeads * 4)
        self.gdnBetaBuf = try context.makeSharedBuffer(byteCount: B * vHeads * 4)
        self.gdnYBuf = try context.makeSharedBuffer(byteCount: B * vCount * 4)
        self.gdnGatedBuf = try context.makeSharedBuffer(byteCount: B * vCount * 4)

        let qRows = PipelineStageFullEngine.qsaQHeads * 2 * PipelineStageFullEngine.qsaHeadDim
        let kvRows = PipelineStageFullEngine.qsaKVHeads * PipelineStageFullEngine.qsaHeadDim
        let iqRows = PipelineStageFullEngine.indexerHeads * PipelineStageFullEngine.indexerHeadDim
        let ikRows = PipelineStageFullEngine.indexerHeadDim
        let scoreStride = ((maxSeqLen / PipelineStageFullEngine.indexerCompressRatio + 4) * 4 + 15) & ~15
        let keepStride = (maxSeqLen + 15) & ~15
        self.qsaScoreStride = scoreStride
        self.qsaKeepStride = keepStride
        self.qsaQBuf = try context.makeSharedBuffer(byteCount: B * qRows * 4)
        self.qsaKBuf = try context.makeSharedBuffer(byteCount: B * kvRows * 4)
        self.qsaVBuf = try context.makeSharedBuffer(byteCount: B * kvRows * 4)
        self.qsaIQBuf = try context.makeSharedBuffer(byteCount: B * iqRows * 4)
        self.qsaIKBuf = try context.makeSharedBuffer(byteCount: B * ikRows * 4)
        self.qsaQIdxFP16Buf = try context.makeSharedBuffer(byteCount: B * iqRows * 2)
        let rawIndexBytes = PipelineStageFullEngine.indexerCompressRatio * PipelineStageFullEngine.indexerHeadDim * 2
        self.qsaRawSnapshotBuffers = try (0..<B).map { _ in
            try context.makeSharedBuffer(byteCount: rawIndexBytes)
        }
        self.qsaScoresBuf = try context.makeSharedBuffer(byteCount: B * scoreStride)
        self.qsaKeepBuf = try context.makeSharedBuffer(byteCount: B * keepStride)
        self.qsaAttnBuf = try context.makeSharedBuffer(
            byteCount: B * PipelineStageFullEngine.qsaQHeads * PipelineStageFullEngine.qsaHeadDim * 4)

        self.lmHeadXBuf = try context.makeSharedBuffer(byteCount: B * D * 4)
        self.lmHeadYBuf = try context.makeSharedBuffer(byteCount: B * (PipelineStageFullEngine.vocabSize / 4) * 4)
        self.lmHeadPairsBuf = try context.makeSharedBuffer(byteCount: B * 8)
        self.expertBatchBuffers = try PrefillExpertBatchBuffers(context: context, maxTokens: B, maxTopK: 10, maxChannels: 640, hiddenDim: D)
    }
}

extension PipelineStageFullEngine {
    /// Executes an entire micro-batch of `B` tokens across all 12 layers of this stage using:
    /// - `encodeInlineQ8GEMM(..., tokenCount: B)` for all dense Q8 projections (1× weight read for all `B` tokens!)
    /// - `encodeSlicedQ4ExpertBatch(...)` with deduplicated exact-Q4 640-ch experts and 1× MTLIO miss batch per layer!
    /// - Preserves 100% exact Q4/Q8/BF16 quality, exact `d0180ff9` GDN decay, and exact `eba753fa` FP16 boundaries.
    /// Runs only the 12 transformer layers of this stage (leaving Stage 3's `scratch.wideBuf` ready for `finalDecisionBatchInPlace`
    /// so Stage 3 can overlap GPU `lm_head` with TB4Net L2 `pipelineShiftOpenChain`!).
    public func executeStageBatchLayersOnly(
        scratch: PipelineStageBatchScratch,
        streamIndices: [Int],
        tokens: [Int],
        positions: [Int],
        incomingResiduals: [[Float16]],
        gatheredPLEs: [[Float16]]?
    ) throws -> [[Float16]] {
        let B = streamIndices.count
        precondition(B == scratch.batchSize && B > 0)
        let W = Self.wideDim
        let wPtr = scratch.wideBuf.contents().bindMemory(to: Float.self, capacity: B * W)
        if stage == 0 {
            for b in 0..<B {
                let row = try embed(token: tokens[b])
                let base = b * W
                for i in 0..<W { wPtr[base + i] = Float(row[i]) }
            }
        } else {
            for b in 0..<B {
                let row = incomingResiduals[b]
                let base = b * W
                for i in 0..<W { wPtr[base + i] = Float(row[i]) }
            }
        }

        for layer in layerRange {
            if layer == 1, let ples = gatheredPLEs {
                try applyPLEBatchInPlace(scratch: scratch, streamIndices: streamIndices, gatheredPLEs: ples)
            }
            try executeLayerBatchInPlace(
                scratch: scratch,
                streamIndices: streamIndices,
                layer: layer,
                positions: positions
            )
        }

        for b in 0..<B {
            if stage == 0 {
                streams[streamIndices[b]].previousTokens.append(tokens[b])
            }
            streams[streamIndices[b]].position = positions[b] + 1
        }

        if stage == 3 {
            return []
        }

        var outResiduals: [[Float16]] = []
        outResiduals.reserveCapacity(B)
        for b in 0..<B {
            let base = b * W
            var row = [Float16](repeating: 0, count: W)
            for i in 0..<W {
                let v = Float16(wPtr[base + i])
                if !v.isFinite { throw PipelineFullEngineError.nonFiniteResidual(layer: layerRange.upperBound - 1) }
                row[i] = v
            }
            outResiduals.append(row)
        }
        return outResiduals
    }

    public func executeStageBatch(
        scratch: PipelineStageBatchScratch,
        streamIndices: [Int],
        tokens: [Int],
        positions: [Int],
        incomingResiduals: [[Float16]],
        gatheredPLEs: [[Float16]]?
    ) throws -> (residuals: [[Float16]], nextTokens: [Int]?) {
        let B = streamIndices.count
        precondition(B == scratch.batchSize && B > 0)
        let W = Self.wideDim
        let wPtr = scratch.wideBuf.contents().bindMemory(to: Float.self, capacity: B * W)
        if stage == 0 {
            for b in 0..<B {
                let row = try embed(token: tokens[b])
                let base = b * W
                for i in 0..<W { wPtr[base + i] = Float(row[i]) }
            }
        } else {
            for b in 0..<B {
                let row = incomingResiduals[b]
                let base = b * W
                for i in 0..<W { wPtr[base + i] = Float(row[i]) }
            }
        }

        for layer in layerRange {
            if layer == 1, let ples = gatheredPLEs {
                try applyPLEBatchInPlace(scratch: scratch, streamIndices: streamIndices, gatheredPLEs: ples)
            }
            try executeLayerBatchInPlace(
                scratch: scratch,
                streamIndices: streamIndices,
                layer: layer,
                positions: positions
            )
        }

        for b in 0..<B {
            if stage == 0 {
                streams[streamIndices[b]].previousTokens.append(tokens[b])
            }
            streams[streamIndices[b]].position = positions[b] + 1
        }

        if stage == 3 {
            let nextToks = try finalDecisionBatchInPlace(scratch: scratch, batchSize: B)
            let empty = [[Float16]](repeating: [Float16](repeating: 0, count: W), count: B)
            return (empty, nextToks)
        }

        var outResiduals: [[Float16]] = []
        outResiduals.reserveCapacity(B)
        for b in 0..<B {
            let base = b * W
            var row = [Float16](repeating: 0, count: W)
            for i in 0..<W {
                let v = Float16(wPtr[base + i])
                if !v.isFinite { throw PipelineFullEngineError.nonFiniteResidual(layer: layerRange.upperBound - 1) }
                row[i] = v
            }
            outResiduals.append(row)
        }
        return (outResiduals, nil)
    }

    /// Ping-pong 2-half stage execution: splits `B` tokens into `halfA` (`B/2`) and `halfB` (`B/2`) and overlaps
    /// GPU `CB1` of one half with `MTLIOCommandQueue` NVMe expert loads of the other half on every layer!
    public func executeStageBatchLayersOnlyPingPong(
        scratchFull: PipelineStageBatchScratch,
        scratchA: PipelineStageBatchScratch,
        scratchB: PipelineStageBatchScratch,
        streamIndices: [Int],
        tokens: [Int],
        positions: [Int],
        incomingResiduals: [[Float16]],
        gatheredPLEs: [[Float16]]?
    ) throws -> [[Float16]] {
        let B = streamIndices.count
        let half = B / 2
        precondition(B % 2 == 0 && half == scratchA.batchSize && half == scratchB.batchSize)
        let W = Self.wideDim
        let sA = Array(streamIndices[0..<half])
        let sB = Array(streamIndices[half..<B])
        let pA = Array(positions[0..<half])
        let pB = Array(positions[half..<B])
        let pleA: [[Float16]]? = gatheredPLEs.map { Array($0[0..<half]) }
        let pleB: [[Float16]]? = gatheredPLEs.map { Array($0[half..<B]) }

        let wPtrA = scratchA.wideBuf.contents().bindMemory(to: Float.self, capacity: half * W)
        let wPtrB = scratchB.wideBuf.contents().bindMemory(to: Float.self, capacity: half * W)
        if stage == 0 {
            for b in 0..<half {
                let rowA = try embed(token: tokens[b])
                let rowB = try embed(token: tokens[half + b])
                let base = b * W
                for i in 0..<W {
                    wPtrA[base + i] = Float(rowA[i])
                    wPtrB[base + i] = Float(rowB[i])
                }
            }
        } else {
            for b in 0..<half {
                let rowA = incomingResiduals[b]
                let rowB = incomingResiduals[half + b]
                let base = b * W
                for i in 0..<W {
                    wPtrA[base + i] = Float(rowA[i])
                    wPtrB[base + i] = Float(rowB[i])
                }
            }
        }

        let firstLayer = layerRange.lowerBound
        let lastLayer = layerRange.upperBound - 1
        var waitA = try executeLayerPhase1AndStartIO(scratch: scratchA, streamIndices: sA, layer: firstLayer, positions: pA, resetPin: true)
        for layer in layerRange {
            if layer == 1, let pB_ple = pleB {
                try applyPLEBatchInPlace(scratch: scratchB, streamIndices: sB, gatheredPLEs: pB_ple)
            }
            // GPU runs CB1(B, layer) while NVMe streams A's misses for `layer`!
            let waitB = try executeLayerPhase1AndStartIO(scratch: scratchB, streamIndices: sB, layer: layer, positions: pB, resetPin: false)
            // GPU runs CB3(A, layer) while NVMe streams B's misses for `layer`!
            try executeLayerPhase2MoE(
                scratch: scratchA, batchSize: half, layer: layer, ioWaitVal: waitA,
                waitForCompletion: (layer == lastLayer || (stage == 0 && layer == 0)))
            if layer + 1 < layerRange.upperBound {
                if layer + 1 == 1, let pA_ple = pleA {
                    try applyPLEBatchInPlace(scratch: scratchA, streamIndices: sA, gatheredPLEs: pA_ple)
                }
                // GPU runs CB1(A, layer+1) while NVMe is still streaming/finishing B's misses!
                // Reset pin generation on layer+1 so pinned slots never accumulate across layers, but
                // B(layer)'s phase 2 has not been encoded yet. Re-pin B's experts at the new generation
                // before A's misses can evict them. They are guaranteed present, so this resolve is
                // all-hits and starts no NVMe I/O.
                let carryoverExpertIDs = scratchB.expertBatchBuffers.plan.slices.map { Int($0.expertID) }
                waitA = try executeLayerPhase1AndStartIO(
                    scratch: scratchA, streamIndices: sA, layer: layer + 1, positions: pA, resetPin: true,
                    carryoverLayer: layer, carryoverExpertIDs: carryoverExpertIDs)
            }
            try executeLayerPhase2MoE(
                scratch: scratchB, batchSize: half, layer: layer, ioWaitVal: waitB,
                waitForCompletion: (layer == lastLayer || (stage == 0 && layer == 0)))
        }

        for b in 0..<B {
            if stage == 0 {
                streams[streamIndices[b]].previousTokens.append(tokens[b])
            }
            streams[streamIndices[b]].position = positions[b] + 1
        }

        if stage == 3 {
            // Assemble full B rows into scratchFull.wideBuf for computeStage3MixerHidden
            let halfBytes = half * W * 4
            memcpy(scratchFull.wideBuf.contents(), scratchA.wideBuf.contents(), halfBytes)
            memcpy(scratchFull.wideBuf.contents().advanced(by: halfBytes), scratchB.wideBuf.contents(), halfBytes)
            return []
        }

        var outResiduals: [[Float16]] = []
        outResiduals.reserveCapacity(B)
        for b in 0..<half {
            let base = b * W
            var row = [Float16](repeating: 0, count: W)
            for i in 0..<W {
                let v = Float16(wPtrA[base + i])
                if !v.isFinite { throw PipelineFullEngineError.nonFiniteResidual(layer: lastLayer) }
                row[i] = v
            }
            outResiduals.append(row)
        }
        for b in 0..<half {
            let base = b * W
            var row = [Float16](repeating: 0, count: W)
            for i in 0..<W {
                let v = Float16(wPtrB[base + i])
                if !v.isFinite { throw PipelineFullEngineError.nonFiniteResidual(layer: lastLayer) }
                row[i] = v
            }
            outResiduals.append(row)
        }
        return outResiduals
    }

    private func executeLayerBatchInPlace(
        scratch: PipelineStageBatchScratch,
        streamIndices: [Int],
        layer: Int,
        positions: [Int]
    ) throws {
        let ioWaitVal = try executeLayerPhase1AndStartIO(
            scratch: scratch, streamIndices: streamIndices, layer: layer, positions: positions, resetPin: true)
        try executeLayerPhase2MoE(
            scratch: scratch, batchSize: streamIndices.count, layer: layer, ioWaitVal: ioWaitVal,
            waitForCompletion: (layer == layerRange.upperBound - 1 || (stage == 0 && layer == 0)))
    }

    private func executeLayerPhase1AndStartIO(
        scratch: PipelineStageBatchScratch,
        streamIndices: [Int],
        layer: Int,
        positions: [Int],
        resetPin: Bool,
        carryoverLayer: Int? = nil,
        carryoverExpertIDs: [Int] = []
    ) throws -> UInt64? {
        let B = streamIndices.count
        let D = Self.hiddenDim
        let W = Self.wideDim
        let R = Self.hcLowRank
        let S = Self.hcStreams

        let isQSA = (layer + 1) % 4 == 0
        let localIdx = layer - layerRange.lowerBound
        let qsaIdx = localIdx / 4
        let gdnIdx = localIdx - (localIdx + 1) / 4

        let attnHCPrefix = "model.language_model.layers.\(layer).attn_hyper_connection"
        let mlpHCPrefix = "model.language_model.layers.\(layer).mlp_hyper_connection"
        let attnNorm = try denseBuffer(named: "\(attnHCPrefix).hc_norm")
        let attnDown = try denseBuffer(named: "\(attnHCPrefix).input_mix_weight_down.weight")
        let attnUp = try denseBuffer(named: "\(attnHCPrefix).input_mix_weight_up.weight")
        let attnInject = try denseBuffer(named: "\(attnHCPrefix).block_inject_weight.weight")

        let mlpNorm = try denseBuffer(named: "\(mlpHCPrefix).hc_norm")
        let mlpDown = try denseBuffer(named: "\(mlpHCPrefix).input_mix_weight_down.weight")
        let mlpUp = try denseBuffer(named: "\(mlpHCPrefix).input_mix_weight_up.weight")
        let routerBuf = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.gate.weight")

        if !isQSA {
            let p = "model.language_model.layers.\(layer).linear_attn"
            let qkvW = try denseBuffer(named: "\(p).in_proj_qkv.weight")
            let zW = try denseBuffer(named: "\(p).in_proj_z.weight")
            let aW = try denseBuffer(named: "\(p).in_proj_a.weight")
            let bW = try denseBuffer(named: "\(p).in_proj_b.weight")
            let convW = try denseBuffer(named: "\(p).conv1d.weight")
            let aLogW = try denseBuffer(named: "\(p).A_log")
            let dtBiasW = try denseBuffer(named: "\(p).dt_bias")
            let gdnNormW = try denseBuffer(named: "\(p).norm.weight")
            let outProjW = try denseBuffer(named: "\(p).out_proj.weight")

            let localQ = Self.gdnKeyHeads * Self.gdnKeyDim
            let localV = Self.gdnValueHeads * Self.gdnValueDim
            let qkvCount = localQ * 2 + localV
            let repeatFactor = Self.gdnValueHeads / Self.gdnKeyHeads
            let hasDuplicateStream = Set(streamIndices).count != streamIndices.count

            // Fused Single-CB GDN: Attn HC Read + QKV/Z/A/B + Conv + PrepQK + Delta + PerHeadNorm + OutProj + Attn HC Write + MLP HC Read + Router!
            let convStates = streamIndices.map { streams[$0].gdnConvStates[gdnIdx] }
            let recStates = streamIndices.map { streams[$0].gdnRecurrentStates[gdnIdx] }
            let tCB1 = DispatchTime.now().uptimeNanoseconds
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: attnNorm, out: scratch.normedWideBuf,
                    hiddenDim: D, streams: S, batchSize: B, roundToFP16: true)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnDown, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                    tokenCount: B)
                try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnUp, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                    tokenCount: B)
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf,
                    out: scratch.hcOutBuf, hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: qkvW, x: scratch.hcOutBuf, y: scratch.gdnQKVBuf, rows: qkvCount, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: zW, x: scratch.hcOutBuf, y: scratch.gdnZBuf, rows: localV, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: aW, x: scratch.hcOutBuf, y: scratch.gdnABuf, rows: Self.gdnValueHeads,
                    cols: D, tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: bW, x: scratch.hcOutBuf, y: scratch.gdnBBuf, rows: Self.gdnValueHeads,
                    cols: D, tokenCount: B)
                if hasDuplicateStream {
                    // Sequential prompt tokens share one conv state MTLBuffer. Encode each token as its
                    // own serial compute encoder in batch order so token b+1 observes token b's state,
                    // rather than the concurrent batch encoder racing on the shared state.
                    for b in 0..<B {
                        try MetalOps.encodeGDNConvDecode(
                            context: context, commandBuffer: cb,
                            x: scratch.gdnQKVBuf, xOffset: b * qkvCount * 4,
                            state: convStates[b], weightBF16: convW,
                            out: scratch.gdnConvOutBuf, outOffset: b * qkvCount * 4,
                            channels: qkvCount, roundToFP16: true)
                    }
                } else {
                    try MetalOps.encodeGDNConvDecodeBatch(
                        context: context, commandBuffer: cb, x: scratch.gdnQKVBuf, states: convStates, weightBF16: convW,
                        out: scratch.gdnConvOutBuf, channels: qkvCount, roundToFP16: true)
                }
                try MetalOps.encodeGDNPrepQKDecayBetaBatch(
                    context: context, commandBuffer: cb, convOut: scratch.gdnConvOutBuf, a: scratch.gdnABuf, b: scratch.gdnBBuf,
                    aLogBF16: aLogW, dtBiasBF16: dtBiasW, decay: scratch.gdnDecayBuf, beta: scratch.gdnBetaBuf, qkvCount: qkvCount,
                    keyHeads: Self.gdnKeyHeads, valueHeads: Self.gdnValueHeads, keyDim: Self.gdnKeyDim, batchSize: B)
                if hasDuplicateStream {
                    // Same ordering requirement for the recurrent state: serialize per-stream tokens.
                    for b in 0..<B {
                        let qkvOffset = b * qkvCount * 4
                        let headOffset = b * Self.gdnValueHeads * 4
                        try MetalOps.encodeGDNDeltaDecode(
                            context: context, commandBuffer: cb,
                            q: scratch.gdnConvOutBuf, qOffset: qkvOffset,
                            k: scratch.gdnConvOutBuf, kOffset: qkvOffset + localQ * 4,
                            v: scratch.gdnConvOutBuf, vOffset: qkvOffset + localQ * 2 * 4,
                            decay: scratch.gdnDecayBuf, decayOffset: headOffset,
                            beta: scratch.gdnBetaBuf, betaOffset: headOffset,
                            state: recStates[b], y: scratch.gdnYBuf, yOffset: b * localV * 4,
                            localHeads: Self.gdnValueHeads, keyDim: Self.gdnKeyDim,
                            valueDim: Self.gdnValueDim, qkRepeat: repeatFactor)
                    }
                } else {
                    try MetalOps.encodeGDNDeltaDecodeBatch(
                        context: context, commandBuffer: cb, convOut: scratch.gdnConvOutBuf, qkvCount: qkvCount, localQ: localQ,
                        decay: scratch.gdnDecayBuf, beta: scratch.gdnBetaBuf, states: recStates, y: scratch.gdnYBuf,
                        localHeads: Self.gdnValueHeads, keyDim: Self.gdnKeyDim, valueDim: Self.gdnValueDim, qkRepeat: repeatFactor)
                }
                try MetalOps.encodeGDNPerHeadNormBatch(
                    context: context, commandBuffer: cb, y: scratch.gdnYBuf, z: scratch.gdnZBuf, weightBF16: gdnNormW,
                    out: scratch.gdnGatedBuf, vHeads: Self.gdnValueHeads, headDim: Self.gdnValueDim, batchSize: B, roundToFP16: true)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: outProjW, x: scratch.gdnGatedBuf, y: scratch.blockOutBuf, rows: D,
                    cols: localV, tokenCount: B)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.blockOutBuf, count: B * D)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnInject, x: scratch.normedWideBuf, y: scratch.hcLogitsBuf, rows: S,
                    cols: W, tokenCount: B)
                try MetalOps.encodeHCWriteInjectLogitsBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, blockOut: scratch.blockOutBuf, logits: scratch.hcLogitsBuf,
                    hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: mlpNorm, out: scratch.normedWideBuf,
                    hiddenDim: D, streams: S, batchSize: B, roundToFP16: false)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: mlpDown, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                    tokenCount: B)
                try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: mlpUp, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                    tokenCount: B)
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf,
                    out: scratch.hcOutBuf, hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: routerBuf, x: scratch.hcOutBuf, y: scratch.routerOutBuf, rows: 512, cols: D,
                    tokenCount: B)
                cb.commit()
                cb.waitUntilCompleted()
            }
            cb1Nanoseconds &+= DispatchTime.now().uptimeNanoseconds - tCB1
        } else {
            // QSA Layer Batched
            let p = "model.language_model.layers.\(layer).self_attn"
            let qW = try denseBuffer(named: "\(p).q_proj.weight")
            let kW = try denseBuffer(named: "\(p).k_proj.weight")
            let vW = try denseBuffer(named: "\(p).v_proj.weight")
            let iqW = try denseBuffer(named: "\(p).indexer.index_q_proj.weight")
            let ikW = try denseBuffer(named: "\(p).indexer.index_k_proj.weight")
            let qNorm = try denseBuffer(named: "\(p).q_norm")
            let kNorm = try denseBuffer(named: "\(p).k_norm")
            let iqNorm = try denseBuffer(named: "\(p).indexer.q_layernorm")
            let ikNorm = try denseBuffer(named: "\(p).indexer.k_layernorm")
            let oProjW = try denseBuffer(named: "\(p).o_proj.weight")

            let qRows = Self.qsaQHeads * 2 * Self.qsaHeadDim
            let kvRows = Self.qsaKVHeads * Self.qsaHeadDim
            let iqRows = Self.indexerHeads * Self.indexerHeadDim
            let ikRows = Self.indexerHeadDim
            let oCols = Self.qsaQHeads * Self.qsaHeadDim

            // CB 1: Batched Attn HC Read + Batched Q/K/V/IQ/IK GEMM + per-token NormRoPE/KV8
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: attnNorm, out: scratch.normedWideBuf,
                    hiddenDim: D, streams: S, batchSize: B, roundToFP16: true)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnDown, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                    tokenCount: B)
                try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnUp, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                    tokenCount: B)
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf,
                    out: scratch.hcOutBuf, hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: qW, x: scratch.hcOutBuf, y: scratch.qsaQBuf, rows: qRows, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: kW, x: scratch.hcOutBuf, y: scratch.qsaKBuf, rows: kvRows, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: vW, x: scratch.hcOutBuf, y: scratch.qsaVBuf, rows: kvRows, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: iqW, x: scratch.hcOutBuf, y: scratch.qsaIQBuf, rows: iqRows, cols: D,
                    tokenCount: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: ikW, x: scratch.hcOutBuf, y: scratch.qsaIKBuf, rows: ikRows, cols: D,
                    tokenCount: B)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.qsaQBuf, count: B * qRows)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.qsaKBuf, count: B * kvRows)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.qsaVBuf, count: B * kvRows)
                for (idx, sIdx) in streamIndices.enumerated() {
                    try streams[sIdx].ensureSeqCapacity(positions[idx] + 1, context: context)
                }
                let kCaches = streamIndices.map { streams[$0].qsaKCache[qsaIdx] }
                let kScales = streamIndices.map { streams[$0].qsaKScales[qsaIdx] }
                let kBiases = streamIndices.map { streams[$0].qsaKBiases[qsaIdx] }
                let vCaches = streamIndices.map { streams[$0].qsaVCache[qsaIdx] }
                let vScales = streamIndices.map { streams[$0].qsaVScales[qsaIdx] }
                let vBiases = streamIndices.map { streams[$0].qsaVBiases[qsaIdx] }
                try MetalOps.encodeQSANormRoPEAndKV8WriteBatch(
                    context: context, commandBuffer: cb,
                    queryGate: scratch.qsaQBuf, k: scratch.qsaKBuf, v: scratch.qsaVBuf,
                    qNormBF16: qNorm, kNormBF16: kNorm,
                    kCaches: kCaches, kScales: kScales, kBiases: kBiases,
                    vCaches: vCaches, vScales: vScales, vBiases: vBiases,
                    numQHeads: Self.qsaQHeads, numKVHeads: Self.qsaKVHeads,
                    headDim: Self.qsaHeadDim, rotaryDim: Self.qsaRotaryDim, positions: positions
                )
                cb.commit()
                cb.waitUntilCompleted()
            }

            // Update raw/pooled index keys for each stream
            let iqPtr = scratch.qsaIQBuf.contents().bindMemory(to: Float.self, capacity: B * iqRows)
            let qIdxDst = scratch.qsaQIdxFP16Buf.contents().bindMemory(to: Float16.self, capacity: B * iqRows)
            for i in 0..<(B * iqRows) { qIdxDst[i] = Float16(iqPtr[i]) }
            let ikPtr = scratch.qsaIKBuf.contents().bindMemory(to: Float.self, capacity: B * ikRows)
            for b in 0..<B {
                let st = streams[streamIndices[b]]
                let pos = positions[b]
                let rawBuf = st.qsaRawIndexKeys[qsaIdx]
                let rawDst = rawBuf.contents().advanced(by: (pos % Self.indexerCompressRatio) * Self.indexerHeadDim * 2)
                    .bindMemory(to: Float16.self, capacity: ikRows)
                for i in 0..<ikRows { rawDst[i] = Float16(ikPtr[b * ikRows + i]) }
                let visible = pos + 1
                let finalized = visible / Self.indexerCompressRatio
                let rawCount = visible % Self.indexerCompressRatio
                if rawCount == 0 {
                    let rawAll = rawBuf.contents().bindMemory(to: Float16.self, capacity: Self.indexerCompressRatio * Self.indexerHeadDim)
                    let pooledDst = st.qsaPooledIndexKeys[qsaIdx].contents()
                        .advanced(by: (finalized - 1) * Self.indexerHeadDim * 2)
                        .bindMemory(to: Float16.self, capacity: Self.indexerHeadDim)
                    for col in 0..<Self.indexerHeadDim {
                        var sum: Float = 0
                        for r in 0..<Self.indexerCompressRatio { sum += Float(rawAll[r * Self.indexerHeadDim + col]) }
                        pooledDst[col] = Float16(sum / Float(Self.indexerCompressRatio))
                    }
                }
                guard scratch.qsaRawSnapshotBuffers[b].length >= rawBuf.length else {
                    throw PipelineFullEngineError.invalidShape("QSA raw indexer snapshot buffer is too small")
                }
                memcpy(scratch.qsaRawSnapshotBuffers[b].contents(), rawBuf.contents(), rawBuf.length)
            }

            // CB 2: Per-token Indexer + SparseAttn + Batched O_proj GEMM + Attn HC Write + MLP HC Read + Router GEMM
            try autoreleasepool {
                guard let cb = context.commandQueue.makeCommandBuffer() else {
                    throw PipelineFullEngineError.commandBufferFailed
                }
                for (idx, sIdx) in streamIndices.enumerated() {
                    try streams[sIdx].ensureSeqCapacity(positions[idx] + 1, context: context)
                }
                let kCaches = streamIndices.map { streams[$0].qsaKCache[qsaIdx] }
                let kScales = streamIndices.map { streams[$0].qsaKScales[qsaIdx] }
                let kBiases = streamIndices.map { streams[$0].qsaKBiases[qsaIdx] }
                let vCaches = streamIndices.map { streams[$0].qsaVCache[qsaIdx] }
                let vScales = streamIndices.map { streams[$0].qsaVScales[qsaIdx] }
                let vBiases = streamIndices.map { streams[$0].qsaVBiases[qsaIdx] }
                let pooledKeys = streamIndices.map { streams[$0].qsaPooledIndexKeys[qsaIdx] }
                let rawKeys = scratch.qsaRawSnapshotBuffers
                try MetalOps.encodeQSAIndexerAndAttentionBatch(
                    context: context, commandBuffer: cb,
                    qIdx: scratch.qsaQIdxFP16Buf, iqBytes: iqRows * 2,
                    pooledKeys: pooledKeys, rawCurrentKeys: rawKeys,
                    qNormBF16: iqNorm, kNormBF16: ikNorm,
                    scores: scratch.qsaScoresBuf, scoreStride: scratch.qsaScoreStride,
                    keep: scratch.qsaKeepBuf, keepStride: scratch.qsaKeepStride,
                    queryGate: scratch.qsaQBuf, qBytes: qRows * 4,
                    kCaches: kCaches, kScales: kScales, kBiases: kBiases,
                    vCaches: vCaches, vScales: vScales, vBiases: vBiases,
                    out: scratch.qsaAttnBuf, outBytes: oCols * 4,
                    positions: positions,
                    indexerHeads: Self.indexerHeads, indexerHeadDim: Self.indexerHeadDim,
                    blockRatio: Self.indexerCompressRatio, budget: Self.indexerBudget,
                    numQHeads: Self.qsaQHeads, numKVHeads: Self.qsaKVHeads, headDim: Self.qsaHeadDim
                )
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: oProjW, x: scratch.qsaAttnBuf, y: scratch.blockOutBuf, rows: D, cols: oCols,
                    tokenCount: B)
                try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.blockOutBuf, count: B * D)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: attnInject, x: scratch.normedWideBuf, y: scratch.hcLogitsBuf, rows: S,
                    cols: W, tokenCount: B)
                try MetalOps.encodeHCWriteInjectLogitsBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, blockOut: scratch.blockOutBuf, logits: scratch.hcLogitsBuf,
                    hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeHCGroupedRMSNormBatch(
                    context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: mlpNorm, out: scratch.normedWideBuf,
                    hiddenDim: D, streams: S, batchSize: B, roundToFP16: false)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: mlpDown, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                    tokenCount: B)
                try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: mlpUp, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                    tokenCount: B)
                try MetalOps.encodeHCReadMixFP16Batch(
                    context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf,
                    out: scratch.hcOutBuf, hiddenDim: D, streams: S, batchSize: B)
                try MetalOps.encodeInlineQ8GEMM(
                    context: context, commandBuffer: cb, tiles: routerBuf, x: scratch.hcOutBuf, y: scratch.routerOutBuf, rows: 512, cols: D,
                    tokenCount: B)
                cb.commit()
                cb.waitUntilCompleted()
            }
        }

        // 2. Overlap Shared Expert GPU compute WITH CPU routing + NVMe MTLIO exact-Q4 expert miss loading!
        let sharedGateW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.gate_proj.weight")
        let sharedUpW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.up_proj.weight")
        let sharedDownW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert.down_proj.weight")
        let sharedScalarW = try denseBuffer(named: "model.language_model.layers.\(layer).mlp.shared_expert_gate.weight")

        guard let sharedCB = context.commandQueue.makeCommandBuffer() else {
            throw PipelineFullEngineError.commandBufferFailed
        }
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: sharedCB, tiles: sharedGateW, x: scratch.hcOutBuf, y: scratch.sharedGateBuf, rows: 640,
            cols: D, tokenCount: B)
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: sharedCB, tiles: sharedUpW, x: scratch.hcOutBuf, y: scratch.sharedUpBuf, rows: 640, cols: D,
            tokenCount: B)
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: sharedCB, tiles: sharedScalarW, x: scratch.hcOutBuf, y: scratch.sharedScalarBuf, rows: 1,
            cols: D, tokenCount: B)
        try MetalOps.encodeSharedSwiGLUFP16(
            context: context, commandBuffer: sharedCB, gate: scratch.sharedGateBuf, up: scratch.sharedUpBuf, out: scratch.sharedHiddenBuf,
            count: B * 640)
        try MetalOps.encodeInlineQ8GEMM(
            context: context, commandBuffer: sharedCB, tiles: sharedDownW, x: scratch.sharedHiddenBuf, y: scratch.sharedDownBuf, rows: D,
            cols: 640, tokenCount: B)
        try MetalOps.encodeSharedScalarScaleBatch(
            context: context, commandBuffer: sharedCB, data: scratch.sharedDownBuf, logit: scratch.sharedScalarBuf, count: D, batchSize: B)
        sharedCB.commit() // Runs on GPU IN PARALLEL with CPU routing + NVMe MTLIO below!

        let logitsPtr = scratch.routerOutBuf.contents().bindMemory(to: Float.self, capacity: B * 512)
        var tokenRoutes: [[PrefillExpertRoute]] = []
        tokenRoutes.reserveCapacity(B)
        var uniqueExperts: [Int] = []
        var uniqueSet: Set<Int> = []
        for b in 0..<B {
            let rowLogits = Array(UnsafeBufferPointer(start: logitsPtr.advanced(by: b * 512), count: 512))
            let routes = try UnshardedMath.route(logits: rowLogits, topK: 10)
            tokenRoutes.append(routes.map { PrefillExpertRoute(expertID: UInt32($0.expertID), routingWeight: $0.weight) })
            for r in routes where uniqueSet.insert(r.expertID).inserted {
                uniqueExperts.append(r.expertID)
            }
        }
        var carryoverPinConsumed = false
        if resetPin, !carryoverExpertIDs.isEmpty {
            guard let carryLayer = carryoverLayer else {
                throw PipelineFullEngineError.invalidShape("expert pin carry-over requires a layer")
            }
            let carried = try resolveAndLoadExpertsAsync(
                layer: UInt8(carryLayer), expertIDs: carryoverExpertIDs, resetPin: true)
            guard carried.waitEventValue == nil else {
                throw PipelineFullEngineError.invalidShape(
                    "expert pin carry-over on layer \(carryLayer) unexpectedly required NVMe I/O")
            }
            carryoverPinConsumed = true
        }
        let (slots, ioWaitVal) = try resolveAndLoadExpertsAsync(
            layer: UInt8(layer), expertIDs: uniqueExperts, resetPin: resetPin && !carryoverPinConsumed)
        let gateUpBytes = UInt64(640 * 2 * (D / 64) * 36)
        var availableSlices: [PrefillExpertSliceDescriptor] = []
        availableSlices.reserveCapacity(uniqueExperts.count)
        for (idx, eid) in uniqueExperts.enumerated() {
            let base = UInt64(slots[idx] * expertSlotStride)
            availableSlices.append(
                PrefillExpertSliceDescriptor(
                    gateUpByteOffset: base,
                    downByteOffset: base + gateUpBytes,
                    expertID: UInt32(eid),
                    channelCount: 640
                ))
        }
        let plan = try PrefillExpertBatchPlan(tokenRoutes: tokenRoutes, availableSlices: availableSlices)
        try scratch.expertBatchBuffers.update(plan: plan)
        return ioWaitVal
    }

    private func executeLayerPhase2MoE(
        scratch: PipelineStageBatchScratch,
        batchSize B: Int,
        layer: Int,
        ioWaitVal: UInt64?,
        waitForCompletion: Bool
    ) throws {
        let D = Self.hiddenDim
        let W = Self.wideDim
        let S = Self.hcStreams
        if let ioWaitVal {
            try waitForAsyncExpertIO(ioWaitVal)
        }
        let mlpInject = try denseBuffer(named: "model.language_model.layers.\(layer).mlp_hyper_connection.block_inject_weight.weight")
        let batchBuffers = scratch.expertBatchBuffers

        // 3. CB 3: Deduplicated Batched Exact-Q4 MoE + Fused Sum + MLP HC Write (hardware MTLSharedEvent wait on Metal I/O!)
        let tCB3 = DispatchTime.now().uptimeNanoseconds
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            if let waitVal = ioWaitVal, let ev = ioEvent {
                cb.encodeWaitForEvent(ev, value: waitVal)
            }
            try MetalOps.encodeSlicedQ4ExpertBatch(
                context: context, commandBuffer: cb,
                slab: expertSlab, batch: batchBuffers,
                x: scratch.hcOutBuf, out: scratch.moeOutBuf,
                hiddenDim: D
            )
            // Fused CB 3+4: sum routed + shared (FP16), round wide & normedWide to FP16, MLP HC Write, round exit wide to FP16!
            try MetalOps.encodeAddRoundFP16(
                context: context, commandBuffer: cb, a: scratch.moeOutBuf, b: scratch.sharedDownBuf, out: scratch.blockOutBuf, count: B * D)
            try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.wideBuf, count: B * W)
            try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.normedWideBuf, count: B * W)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: mlpInject, x: scratch.normedWideBuf, y: scratch.hcLogitsBuf, rows: S, cols: W,
                tokenCount: B)
            try MetalOps.encodeHCWriteInjectLogitsBatch(
                context: context, commandBuffer: cb, wide: scratch.wideBuf, blockOut: scratch.blockOutBuf, logits: scratch.hcLogitsBuf,
                hiddenDim: D, streams: S, batchSize: B)
            try MetalOps.encodeRoundFP16Inplace(context: context, commandBuffer: cb, buffer: scratch.wideBuf, count: B * W)
            cb.commit()
            if waitForCompletion {
                cb.waitUntilCompleted()
            }
        }
        cb3Nanoseconds &+= DispatchTime.now().uptimeNanoseconds - tCB3
    }

    /// Stage 3: Batched `hyper_connection_mixer` + Batched `lm_head` directly from GPU-resident `scratch.wideBuf`.
    public func finalDecisionBatchInPlace(
        scratch: PipelineStageBatchScratch,
        batchSize B: Int
    ) throws -> [Int] {
        let D = Self.hiddenDim
        let W = Self.wideDim
        let R = Self.hcLowRank
        let S = Self.hcStreams
        let V = Self.vocabSize

        let prefix = "model.language_model.hyper_connection_mixer"
        let normBuf = try denseBuffer(named: "\(prefix).hc_norm")
        let downBuf = try denseBuffer(named: "\(prefix).input_mix_weight_down.weight")
        let upBuf = try denseBuffer(named: "\(prefix).input_mix_weight_up.weight")
        let lmHeadBuf = try denseBuffer(named: "lm_head.weight")
        let requiredLogitsBytes = B * V * MemoryLayout<Float>.stride
        let logitsBuffer: MTLBuffer
        if scratch.lmHeadYBuf.length >= requiredLogitsBytes {
            logitsBuffer = scratch.lmHeadYBuf
        } else {
            logitsBuffer = try context.makeSharedBuffer(byteCount: requiredLogitsBytes)
        }

        let tLM = DispatchTime.now().uptimeNanoseconds
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeHCGroupedRMSNormBatch(
                context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: normBuf, out: scratch.normedWideBuf, hiddenDim: D,
                streams: S, batchSize: B, roundToFP16: true)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: downBuf, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                tokenCount: B)
            try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: upBuf, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                tokenCount: B)
            try MetalOps.encodeHCReadMixFP16Batch(
                context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf, out: scratch.lmHeadXBuf,
                hiddenDim: D, streams: S, batchSize: B)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: lmHeadBuf, x: scratch.lmHeadXBuf, y: logitsBuffer, rows: V, cols: D,
                tokenCount: B)
            try MetalOps.encodeArgmaxRows(
                context: context, commandBuffer: cb, logits: logitsBuffer, outIds: scratch.sharedScalarBuf, vocabSize: V, batchSize: B
            )
            cb.commit()
            cb.waitUntilCompleted()
        }
        lmHeadNanoseconds &+= DispatchTime.now().uptimeNanoseconds - tLM

        let outPtr = scratch.sharedScalarBuf.contents().bindMemory(to: UInt32.self, capacity: B)
        return (0..<B).map { Int(outPtr[$0]) }
    }

    /// Stage 3: Runs ONLY `hyper_connection_mixer` on GPU-resident `scratch.wideBuf` → returns `B * 2560` FP16 hidden vectors (`100 KiB`)
    /// so all 4 nodes can compute their 1/4 shard of `lm_head.weight` (`62,080` rows = `161 MiB`) IN PARALLEL (`4×` faster, `-483 MiB` RAM on node4!).
    public func computeStage3MixerHidden(
        scratch: PipelineStageBatchScratch,
        batchSize B: Int
    ) throws -> [Float16] {
        let D = Self.hiddenDim
        let W = Self.wideDim
        let R = Self.hcLowRank
        let S = Self.hcStreams
        let prefix = "model.language_model.hyper_connection_mixer"
        let normBuf = try denseBuffer(named: "\(prefix).hc_norm")
        let downBuf = try denseBuffer(named: "\(prefix).input_mix_weight_down.weight")
        let upBuf = try denseBuffer(named: "\(prefix).input_mix_weight_up.weight")

        let tLM = DispatchTime.now().uptimeNanoseconds
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeHCGroupedRMSNormBatch(
                context: context, commandBuffer: cb, wide: scratch.wideBuf, gammaBF16: normBuf, out: scratch.normedWideBuf, hiddenDim: D,
                streams: S, batchSize: B, roundToFP16: true)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: downBuf, x: scratch.normedWideBuf, y: scratch.hcDownBuf, rows: R, cols: W,
                tokenCount: B)
            try MetalOps.encodeHCSiLUScaleFP16(context: context, commandBuffer: cb, data: scratch.hcDownBuf, count: B * R, streams: S)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: upBuf, x: scratch.hcDownBuf, y: scratch.hcMixedBuf, rows: W, cols: R,
                tokenCount: B)
            try MetalOps.encodeHCReadMixFP16Batch(
                context: context, commandBuffer: cb, normalized: scratch.normedWideBuf, mixed: scratch.hcMixedBuf, out: scratch.lmHeadXBuf,
                hiddenDim: D, streams: S, batchSize: B)
            cb.commit()
            cb.waitUntilCompleted()
        }
        lmHeadNanoseconds &+= DispatchTime.now().uptimeNanoseconds - tLM

        let xPtr = scratch.lmHeadXBuf.contents().bindMemory(to: Float.self, capacity: B * D)
        return (0..<(B * D)).map { Float16(xPtr[$0]) }
    }

    /// All 4 stages: Computes this node's 1/4 shard of `lm_head.weight` (`62,080` rows) + GPU argmax pair `(Float, UInt32)` for all `B` tokens!
    public func computeShardedLMHeadArgmax(
        scratch: PipelineStageBatchScratch,
        hiddenFP16: [Float16],
        batchSize B: Int
    ) throws -> [(logit: Float, token: UInt32)] {
        let D = Self.hiddenDim
        let shardV = Self.vocabSize / 4
        let idOffset = stage * shardV
        let lmShard = try shardedLMHeadBuffer()

        let xPtr = scratch.lmHeadXBuf.contents().bindMemory(to: Float.self, capacity: B * D)
        for i in 0..<(B * D) { xPtr[i] = Float(hiddenFP16[i]) }

        let tLM = DispatchTime.now().uptimeNanoseconds
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: lmShard, x: scratch.lmHeadXBuf, y: scratch.lmHeadYBuf, rows: shardV, cols: D,
                tokenCount: B)
            try MetalOps.encodeArgmaxRowsPair(
                context: context, commandBuffer: cb, logits: scratch.lmHeadYBuf, outPairs: scratch.lmHeadPairsBuf, shardVocabSize: shardV,
                idOffset: idOffset, batchSize: B)
            cb.commit()
            cb.waitUntilCompleted()
        }
        lmHeadNanoseconds &+= DispatchTime.now().uptimeNanoseconds - tLM

        let rawPtr = scratch.lmHeadPairsBuf.contents()
        var res: [(logit: Float, token: UInt32)] = []
        res.reserveCapacity(B)
        for b in 0..<B {
            let val = rawPtr.load(fromByteOffset: b * 8, as: Float.self)
            let idx = rawPtr.load(fromByteOffset: b * 8 + 4, as: UInt32.self)
            res.append((val, idx))
        }
        return res
    }

    /// Stage 0: Batched Layer-1 PLE — reads `key_proj` and `value_proj` ONCE for all B tokens via `encodeInlineQ8GEMM`!
    private func applyPLEBatchInPlace(
        scratch: PipelineStageBatchScratch,
        streamIndices: [Int],
        gatheredPLEs: [[Float16]]
    ) throws {
        guard stage == 0 else { return }
        let B = streamIndices.count
        let D = Self.hiddenDim
        let W = Self.wideDim
        let S = Self.hcStreams
        let prefix = "model.language_model.layers.1.ple"
        let keyBuf = try denseBuffer(named: "\(prefix).key_proj.weight")
        let valBuf = try denseBuffer(named: "\(prefix).value_proj.weight")

        func loadBF16(_ name: String) throws -> [Float] {
            let buf = try denseBuffer(named: name)
            let count = buf.length / 2
            let ptr = buf.contents().bindMemory(to: UInt16.self, capacity: count)
            return (0..<count).map { BF16.toFloat(ptr[$0]) }
        }
        let weights: PipelineStageBatchScratch.PLEWeights
        if let cached = scratch.pleWeights {
            weights = cached
        } else {
            weights = try PipelineStageBatchScratch.PLEWeights(
                key: loadBF16("\(prefix).norm_key"),
                query: loadBF16("\(prefix).norm_query"),
                conv: loadBF16("\(prefix).norm_conv"),
                convWeights: loadBF16("\(prefix).conv1d")
            )
            scratch.pleWeights = weights
        }
        let normKey = weights.key
        let normQuery = weights.query
        let normConv = weights.conv
        let convW = weights.convWeights

        let inPtr = scratch.hcOutBuf.contents().bindMemory(to: Float.self, capacity: B * D)
        for b in 0..<B {
            let ple = gatheredPLEs[b]
            let base = b * D
            for i in 0..<D { inPtr[base + i] = Float(ple[i]) }
        }
        try autoreleasepool {
            guard let cb = context.commandQueue.makeCommandBuffer() else {
                throw PipelineFullEngineError.commandBufferFailed
            }
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: keyBuf, x: scratch.hcOutBuf, y: scratch.hcMixedBuf, rows: W, cols: D,
                tokenCount: B)
            try MetalOps.encodeInlineQ8GEMM(
                context: context, commandBuffer: cb, tiles: valBuf, x: scratch.hcOutBuf, y: scratch.blockOutBuf, rows: D, cols: D,
                tokenCount: B)
            cb.commit()
            cb.waitUntilCompleted()
        }

        let keyPtr = scratch.hcMixedBuf.contents().bindMemory(to: Float.self, capacity: B * W)
        let valPtr = scratch.blockOutBuf.contents().bindMemory(to: Float.self, capacity: B * D)
        let wPtr = scratch.wideBuf.contents().bindMemory(to: Float.self, capacity: B * W)
        let eps: Float = 1e-6

        var keyNormed = [Float](repeating: 0, count: W)
        var queryNormed = [Float](repeating: 0, count: W)
        var gated = [Float](repeating: 0, count: W)
        var normalized = [Float](repeating: 0, count: W)
        var normFP16 = [Float16](repeating: 0, count: W)

        for b in 0..<B {
            guard let pleHist = streams[streamIndices[b]].pleHistory else { continue }
            let histPtr = pleHist.history.contents().bindMemory(to: Float.self, capacity: 9 * W)
            let wBase = b * W
            let vBase = b * D
            for s in 0..<S {
                let sOff = s * D
                var kSq: Float = 0
                var qSq: Float = 0
                for c in 0..<D {
                    let kv = keyPtr[wBase + sOff + c]
                    let qv = wPtr[wBase + sOff + c]
                    kSq += kv * kv
                    qSq += qv * qv
                }
                let kInv = 1.0 / sqrt(kSq / Float(D) + eps)
                let qInv = 1.0 / sqrt(qSq / Float(D) + eps)
                var dot: Float = 0
                for c in 0..<D {
                    let idx = sOff + c
                    let kn = Float(Float16(keyPtr[wBase + idx] * kInv * normKey[idx]))
                    let qn = Float(Float16(wPtr[wBase + idx] * qInv * normQuery[idx]))
                    keyNormed[idx] = kn
                    queryNormed[idx] = qn
                    dot += kn * qn
                }
                let score = Float(Float16(dot / sqrt(Float(D))))
                let root = sqrt(max(abs(score), 1e-6))
                let gate = Float(Float16(1 / (1 + exp(-(score < 0 ? -root : root)))))
                var gSq: Float = 0
                for c in 0..<D {
                    let gv = Float(Float16(valPtr[vBase + c] * gate))
                    gated[sOff + c] = gv
                    gSq += gv * gv
                }
                let gInv = 1.0 / sqrt(gSq / Float(D) + eps)
                for c in 0..<D {
                    let idx = sOff + c
                    let nv = Float(Float16(gated[idx] * gInv * normConv[idx]))
                    normalized[idx] = nv
                    normFP16[idx] = Float16(nv)
                }
            }
            for ch in 0..<W {
                var acc = convW[ch * 4] * Float(Float16(histPtr[0 * W + ch]))
                acc += convW[ch * 4 + 1] * Float(Float16(histPtr[3 * W + ch]))
                acc += convW[ch * 4 + 2] * Float(Float16(histPtr[6 * W + ch]))
                acc += convW[ch * 4 + 3] * normalized[ch]
                let activated = Float16(acc / (1 + exp(-acc)))
                let first = Float16(wPtr[wBase + ch] + gated[ch])
                wPtr[wBase + ch] = Float(Float16(Float(first) + Float(activated)))
            }
            pleHist.append(normFP16)
        }
    }
}
